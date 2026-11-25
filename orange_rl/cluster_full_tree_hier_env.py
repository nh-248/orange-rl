#!/usr/bin/env python3
"""
cluster_full_tree_hier_env.py

HIGH-LEVEL sequencing env for the hierarchical harvester (the PhD contribution).

Two-layer, options/SMDP-style hierarchy:
  - LOW level (FROZEN, loaded from a checkpoint, NOT trained here): a MaskedDQN
    that, given ONE target fruit, selects a pre-grasp pose (12 poses + skip) to
    reach it. Trained by run_fulltree_diagnostic.py.
  - HIGH level (trained against THIS env): given the SET of remaining fruit,
    choose WHICH fruit to target next -- Discrete(N_MAX), masked. Each action is
    an OPTION ("harvest fruit i"), executed by rolling out the frozen low-level
    policy until that fruit is picked / skipped(deferred) / abandoned.

WHERE LAMBDA BECOMES LEARNED:
The high-level observation exposes, per fruit, position + reachability (cheap
proxy) + occlusion (nearest woody distance) + alive-flag. The high-level DDQN
learns how to weight these to choose the next fruit, replacing the hand-set
score = dist - LAMBDA*occlusion from the Phase-2a heuristic study.

HOW IT REUSES THE EXISTING ENV:
Inherits ClusterFullTreeSeqBiasEnv for the WORLD (spawn/IK/execute/teardown) and
for _nearest_woody_dist. Target selection is TAKEN OVER by the high level:
_select_next_target is neutralised (sets target_idx=None) so the base env never
auto-advances -- the high level sets the target each option, and the option ends
when the base env's own step() resolves/skips the fruit (which, via our neutral
_select_next_target, leaves target_idx=None -> loop exits).

HIGH-LEVEL DEFERRAL (defer-and-return, and loop safety) -- revised 2026-10-04:
GEOMETRIC blocking is computed exactly every decision (_access): permanently
unreachable fruit (no workspace + IK + wood-clear approach) are never selectable;
fruit blocked only by other fruit become selectable the moment their blockers are
picked. Only non-geometric failures (plan_fail / contact) are deferred, revived when
the arm moves or the scene changes, and capped. The observation exposes permanent vs
current accessibility, blocker / unlock counts, last failure and retries left.
All of it runs on _known_fruit() (perfect sensor now; perception overrides it).

OBJECTIVE (2026-11-05, ledger R51): average reward = orchard throughput (fruit per hour), with a
LEAVE action (index N_MAX_FRUIT, legal whenever a fruit is). Reward per transition
PICK_REWARD * (picks - RHO * dt), no discount. The previous SMDP discount is kept as the
"discounted" ablation. See the OBJECTIVE constants.

NOTE: low-level code paths must call self._pose_masks() (the 13-dim pose mask);
in this class self.action_masks() is the HIGH-level mask (fruit slots + LEAVE) and
self.fruit_mask() the fruit slots alone.
"""
import numpy as np
import gymnasium as gym
import torch

from orange_rl.cluster_full_tree_seqbias_env import ClusterFullTreeSeqBiasEnv
from orange_rl.cluster_foliage_env import ClusterFoliageEnv
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv


class ClusterFullTreeHierEnv(ClusterFullTreeSeqBiasEnv):

    N_MAX_FRUIT   = 20      # raised 15->20 for the denser-canopy study condition (must match
                            # MAX_TOTAL_FRUIT). Padded high-level obs slots + action-space size.
    HL_FEATURES   = 16      # per slot (alive flag MUST stay LAST -- SetDQNPolicy reads it):
                            #  0-2  x, y, z
                            #  3    reach_sphere (radial reach proxy from the base)
                            #  4    wood_clear_frac: approaches (IK + workspace) clear of
                            #       PERMANENT obstacles (trunk/scaffolds/laterals)
                            #  5    free_now_frac: approaches ALSO clear of other fruit
                            #  6    n_blockers: fewest fruit blocking any one approach
                            #       (0 = accessible now)
                            #  7    n_unlocks: fruit that picking THIS one frees at once
                            #       (its keystone value for occlusion-aware ordering)
                            #  8    woody openness (distance to wood)
                            #  9-10 last failure one-hot: plan_fail / contact
                            #  11   retries_left in [0,1] (1 = fresh, 0 = about to abandon)
                            #  12   dist_to_tool (from the CURRENT gripper position)
                            #  13   ll_forecast: the frozen pose selector's OWN forecast for this
                            #       fruit from the current arm posture = its best Q over the poses
                            #       still available, / PICK_REWARD (lower -> upper feedback, R53)
                            #  14   last attempt DROPPED by the pose selector (v4 chose not to try:
                            #       not worth its time; R58) -- the third last-failure flag, kept
                            #       here so slots 0-13 keep their positions
                            #  15   alive (known, un-picked, reachable, not abandoned)
    HL_DIST_INDEX = 12      # slot index of dist_to_tool (the residual prior reads it)
    GLOBAL_FEATURES = 9     # appended once: tool0 xyz (3) + joint angles (6) = ARM STATE
                            # (nearest-first always had tool0; the learner now does too)
    # LOWER -> UPPER FEEDBACK (2026-11-05, user decision; ledger R53; ROBUSTNESS_PLAN O13/E11):
    # before each choice the sequencer sees, per fruit, what the level below expects to achieve on
    # it from where the arm is now. Without it the sequencer learns the pose selector's competence
    # only from the outcomes of fruit it happened to try. One batched forward pass of the frozen
    # pose selector per decision; its per-pose mask uses the reachability census's IK answers (the
    # live 12-pose IK sweep per fruit would cost seconds per decision) plus the live workspace,
    # corridor and failed-pose tests, so "poses still available" is the selector's own mask up to
    # the IK seed. False = the feature is 0 (the E11 ablation: same network shape, no feedback).
    LL_FORECAST = True
    # Joint-travel input (2026-11-19, user: "yes go ahead on all 3"): the pose selector's observation
    # gets 12 more inputs, per pose how far the joints must move to reach it from the current posture
    # (pose_rules.goal_distance: the sum of |q_goal - q_now| after the full-turn normalisation, the
    # exact quantity the 'shortest' rule ranks by), in units of pi rad, capped at TRAVEL_CAP; an illegal
    # pose or one without a valid IK goal gets the cap. Without it the selector would have to learn the
    # arm's inverse kinematics to know what the shortest rule computes. Only for selectors trained with
    # it (meta travel_input; run_hier_experiments.make_env switches it on); off = the 28-dim observation
    # every earlier selector has. Order of the extra inputs: travel (12), then the camera's hidden-corridor
    # share (12, perception env, LL_HIDDEN_INPUT). Costs one IK solve + validity check per LEGAL pose
    # each time the observation is built (wall time only: no robot time is charged, as for the shortest rule).
    LL_TRAVEL_INPUT = False
    TRAVEL_CAP = 3.0
    OPTION_BUDGET = 8      # max low-level primitive steps per option (safety cap)
    HL_MAX_STEPS  = 60      # max high-level decisions per episode (safety cap; R58: was 30 -- never
                            # reached so far (env-v5 max 19), but cluster trees carry more fruit)

    # ── BLOCKERS vs FAILURES (revised 2026-10-04) ──
    # GEOMETRIC blocking is handled exactly, from geometry, every decision (_access):
    #   permanently unreachable (no approach that is in the workspace, IK-feasible and
    #     clear of WOOD) -> never selectable; same test as the census, so these fruit
    #     are also outside the clearance-per-reachable denominator.
    #   blocked only by FRUIT -> selectable as soon as one approach has all its blocking
    #     fruit picked (exact defer-and-return; no radius proxy).
    # Only failures geometry cannot predict are deferred + capped (low level tags them):
    #   plan_fail -> revive once the planning problem changed: ARM MOVED or a pick
    #                changed the SCENE (with the basket, every attempt starts from the
    #                same deposit pose); failed-pose memory is cleared then too. A low-
    #                level "blocked" (live IK disagreeing with the cached IK) counts here.
    #   contact   -> as plan_fail, stricter cap.
    # A fruit is abandoned (resolved) when either type reaches its cap.
    OUTCOMES  = ("plan_fail", "contact", "dropped")
    OUTCOME_SLOTS = {"plan_fail": 9, "contact": 10, "dropped": 14}   # obs slot of each last-failure flag
    # 'dropped' (R58): the v4 pose selector declined the fruit although a pose was available. Revived
    # like a plan failure (arm moved / scene changed) and capped like one (3), so no new free parameter.
    CAPS      = {"plan_fail": 3, "contact": 2, "dropped": 3}
    PICK_REWARD   = 10.0    # reward per fruit picked in an option

    # ── OBJECTIVE (2026-11-05, user decision; ledger R51) ──
    # "average_reward" (DEFAULT since env-v6): the learner maximises ORCHARD THROUGHPUT, fruit per
    # hour = picks / (time on the tree + travel time tau to the next tree). Trees are independent,
    # so (renewal-reward theorem) the long-run rate is maximised by maximising, on every tree,
    #     PICK_REWARD * (picks - RHO * seconds on the tree)
    # with RHO = the best achievable rate (fruit per SECOND, set by the runner; Dinkelbach: start
    # at the best rule's rate, re-set to the learner's own rate and fine-tune once). Per transition
    #     reward = PICK_REWARD * (picks in it - RHO * dt),   no discount (info["discount"] = 1).
    # tau is paid once per tree whatever the policy does, so it does not appear in the reward; it
    # enters through RHO only. The robot gets a LEAVE action (index N_MAX_FRUIT): it is legal
    # whenever a fruit is, ends the episode (terminal), and costs its decision time plus, fruit to
    # fruit, the move to the park pose (the arm is stowed before the platform moves). With
    # RHO None (rule evaluations) the time cost is 0: rules never choose LEAVE.
    # "discounted": the previous SMDP objective below (ablation only; positive-only rewards
    # PICK_REWARD * gamma^(dt/T0)); LEAVE then pays 0.
    OBJECTIVE    = "average_reward"
    RHO          = None     # orchard rate rho in fruit per SECOND (None = no time cost)
    LEAVE_ACTION = True     # action index N_MAX_FRUIT = "leave this tree"
    # END-OF-TREE STOW (2026-11-05, ledger R52): the platform cannot drive with the arm in the
    # canopy, so under fruit to fruit EVERY tree ends with the arm moved to park: on LEAVE (above)
    # and also when nothing is selectable any more, for rules and learner alike (before, a tree
    # that ran out of choices ended with the arm wherever it was; the learner's LEAVE paid the
    # move, the rules did not). Basket: the arm is parked after every deposit (no move).
    END_STOW = True
    _END_STOW_IN_STEP = True    # the perception env stows after its final look instead

    # ── SMDP TIME DISCOUNT (2026-10-02; replaces flat per-decision gamma) ──
    # (OBJECTIVE "discounted" only since 2026-11-05)
    # Bellman target per option: R + gamma^(dt/T0) * max Q(s',.), dt = option duration
    # in SECONDS = sum of the primitive steps' info["dt"]. The time model itself
    # (SMDP_GAMMA, SMDP_T0, T_DECISION, REAL_TRAJ_SCALE, T_GRASP_RELEASE,
    # T_DEPOSIT_FALLBACK, _primitive_dt) lives in ClusterFullTreeEnv since 2026-10-06,
    # so both levels run on the same clock. Rewards stay POSITIVE-ONLY (no per-second
    # cost) so a late pick is still worth taking -> time is prioritised without
    # incentivising abandonment of reachable fruit.
    # PER-TREE TIME BUDGET (s, modelled real-robot time): the platform moves on along
    # the row, so what counts is how much is harvested within the budget. None = no
    # limit (needed to record full clearance-over-time curves for calibration). Set it
    # so the best heuristic clears ~75-85% of reachable fruit within it (calibrated by
    # run_hier_eval_only.py). Hitting it TRUNCATES the episode (a time-out, so the TD
    # target still bootstraps -- the learner optimises discounted throughput).
    # Under OBJECTIVE "average_reward" the robot decides when to leave, and TIME_BUDGET is only a
    # SAFETY CAP (set well above any sensible dwell; still a bootstrapping time-out).
    TIME_BUDGET = None

    def __init__(self, n_oranges=5, cluster_radius=0.12, use_ik_mask=True,
                 with_foliage=True, low_level_model=None, reachability='proxy'):
        # occlusion_lambda is irrelevant here (target selection is neutralised),
        # pass 0.0 to satisfy the parent signature.
        super().__init__(n_oranges=n_oranges, cluster_radius=cluster_radius,
                         use_ik_mask=use_ik_mask, with_foliage=with_foliage,
                         occlusion_lambda=0.0)
        self._ll_model = low_level_model      # frozen MaskedDQN (loaded by the runner)
        self._reach_mode = reachability       # 'proxy' (cheap) or 'ik' (accurate/slow)
        self.max_steps = 200                  # raise base primitive cap for multi-fruit episodes

        # ── high-level spaces (override the inherited low-level ones) ──
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.N_MAX_FRUIT * self.HL_FEATURES + self.GLOBAL_FEATURES,),
            dtype=np.float32)
        self.action_space = gym.spaces.Discrete(self.N_MAX_FRUIT + int(bool(self.LEAVE_ACTION)))

        self._left_tree = False        # the LEAVE action was taken (episode over)
        self._hl_steps = 0
        self._ep_time = 0.0            # modelled real-robot seconds this episode
        self._pick_log = []            # (modelled time of pick completion, fruit index)
        self._access_key, self._access_cache = None, None

    # ── neutralise base target selection: the HIGH level chooses targets ──
    def _select_next_target(self):
        # Never auto-advance. After the base step() resolves/skips the current
        # fruit and calls this, target_idx becomes None -> the option loop exits
        # and control returns to the high level.
        self.target_idx = None

    # ── lifecycle ────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        # ClusterFullTreeEnv.reset spawns the tree + runs the reachable-from-home
        # census, then (via base reset) calls our neutral _select_next_target,
        # leaving target_idx=None so the high level makes the first choice.
        _obs, info = ClusterFullTreeSeqBiasEnv.reset(self, seed=seed, options=options)
        self._hl_steps = 0
        self._left_tree = False
        self._park_moves = []          # moves to park this tree (start posture, seconds; R52)
        self._ep_time = 0.0            # modelled real-robot seconds elapsed this episode
        self._pick_log = []
        self._access_key, self._access_cache = None, None
        return self._get_observation(), info

    # ── objective: reward and discount of one transition (see OBJECTIVE) ──
    def _average_reward(self):
        return self.OBJECTIVE == "average_reward"

    def _time_cost(self, dt):
        """Reward charged for dt seconds: PICK_REWARD * RHO * dt (average reward with RHO set),
        else 0."""
        if not self._average_reward() or self.RHO is None:
            return 0.0
        return self.PICK_REWARD * float(self.RHO) * float(dt)

    def _transition_discount(self, dt):
        """1 under the average-reward objective; gamma^(dt/T0) under the discounted one."""
        if self._average_reward():
            return 1.0
        return float(self.SMDP_GAMMA ** (dt / self.SMDP_T0))

    def _option_reward(self, n_picked, dt):
        if self._average_reward():
            return self.PICK_REWARD * n_picked - self._time_cost(dt)
        # the pick lands at the END of the option -> discounted by the option duration
        return self.PICK_REWARD * n_picked * self._transition_discount(dt)

    def _is_leave(self, idx):
        return bool(self.LEAVE_ACTION) and int(idx) == self.N_MAX_FRUIT

    def _stow_at_end(self, info):
        """END_STOW (R52): fruit to fruit, the tree is over and the arm is not parked -> move it
        to park. The seconds go into this transition (dt, ep_time, discount) and the option log's
        escape time, as for the final look; pick times are unchanged. Returns the seconds."""
        if not self.END_STOW or self.TOPOLOGY != "direct" or self._at_park():
            return 0.0
        extra = float(self._escape_to_park(stat="end_stow"))
        self._ep_time += extra
        dt = float(info.get("dt", 0.0)) + extra
        info.update(dt=dt, ep_time=self._ep_time, discount=self._transition_discount(dt),
                    end_stow_s=extra)
        self._option_escape_dt = float(getattr(self, "_option_escape_dt", 0.0)) + extra
        return extra

    def _leave_tree(self):
        """The LEAVE option: stow the arm at the park pose (fruit to fruit; with the basket the
        arm is already there after a deposit) and end the episode. Returns its seconds."""
        dt = float(self.T_DECISION) + float(self._escape_to_park(stat="leave"))
        self._left_tree = True
        return dt

    def _out_of_time(self, dt):
        """True if this transition reaches the per-tree time budget (if one is set)."""
        return self.TIME_BUDGET is not None and self._ep_time + dt >= self.TIME_BUDGET

    # ── what the robot KNOWS, and what is geometrically accessible ──
    def _known_fruit(self):
        """Indices of the un-picked fruit the robot KNOWS about. PERFECT SENSOR for
        now (all ground-truth fruit). The perception env overrides only this method
        (detected tracks), and everything downstream -- accessibility, blockers,
        observation, mask -- then runs on what the camera saw."""
        return [i for i, o in enumerate(self.oranges[:self.N_MAX_FRUIT]) if not o["picked"]]

    def _approach_blockers(self, i, pose, known):
        """Known fruit (other than i) that block the approach pose -> fruit i: the gripper
        envelope (R56, gripper_model: body box + finger slabs, swept along the straight-in move)
        or, with GRIPPER_ENVELOPE False, the old tube from the stand-off point to the centre.
        orange_position must be fruit i."""
        js = [j for j in known if j != i]
        hit = self._fruit_blocks(pose, self.oranges[i]["pos"], [self.oranges[j]["pos"] for j in js])
        return {j for j, h in zip(js, hit) if h}

    def _access(self):
        """Per known fruit: its approaches that are workspace-valid, IK-feasible (IK
        cached by the reset census) and clear of WOOD, each with the set of known fruit
        blocking it. Derived: n_wood (permanent accessibility), n_free (accessible now),
        n_blockers (fewest fruit to remove), n_unlocks (fruit that picking this one
        frees immediately). Pure geometry; cached until the scene or known set changes."""
        known = self._known_fruit()
        key = (self._scene_version, tuple(known))
        if key == self._access_key:
            return self._access_cache
        saved_t, saved_p = self.target_idx, self.orange_position
        acc = {}
        for i in known:
            o = self.oranges[i]
            self.target_idx, self.orange_position = i, o["pos"].astype(np.float32)
            ik = o.get("ik_mask")
            approaches = []
            for k in range(self.N_POSES):
                if ik is not None and not ik[k]:
                    continue
                pose = self._get_candidate_pose(k)
                if not (self._pose_in_workspace(pose)
                        and self._corridor_clear(pose, include_fruit=False)):
                    continue
                approaches.append(self._approach_blockers(i, pose, known))
            n_free = sum(1 for bl in approaches if not bl)
            acc[i] = dict(approaches=approaches, n_wood=len(approaches), n_free=n_free,
                          n_blockers=0 if n_free or not approaches
                          else min(len(bl) for bl in approaches), n_unlocks=0)
            if approaches and not n_free:
                o["was_fruit_blocked"] = True      # -> 'unlocked picks' metric
        self.target_idx, self.orange_position = saved_t, saved_p
        for i, a in acc.items():                   # keystone value: single-blocker approaches
            if a["n_wood"] and not a["n_free"]:
                for j in {next(iter(bl)) for bl in a["approaches"] if len(bl) == 1}:
                    if j in acc:
                        acc[j]["n_unlocks"] += 1
        self._access_key, self._access_cache = key, acc
        return acc

    def _reachable(self, o):
        """Census flag (set at reset): workspace + IK + wood-clear approach exists."""
        return bool(o.get("reachable_from_home", True))

    # ── SMDP time model (_primitive_dt: see ClusterFullTreeEnv) ──
    def _smdp_info(self, dt, tau):
        """Per-transition info consumed by SMDPMaskedReplayBuffer: the option's time
        discount and the NEXT state's high-level action mask (masked DDQN target)."""
        self._ep_time += dt
        reach = [o for o in self.oranges if o.get("reachable_from_home", False)]
        return {"tau": max(tau, 1), "dt": dt,
                "discount": self._transition_discount(dt),
                "action_mask": self.action_masks().copy(),
                "ep_time": self._ep_time,
                # reachable fruit picked so far / reachable on this tree (training log)
                "reach_picked": sum(1 for o in reach if o["picked"]),
                "n_reach": len(reach)}

    # ── HIGH-LEVEL observation: N_MAX slots x HL_FEATURES (layout in the class
    #    constants) + GLOBAL arm block [tool0 xyz, 6 joints] ──
    def _get_observation(self):
        obs = np.zeros((self.N_MAX_FRUIT, self.HL_FEATURES), dtype=np.float32)
        tool = np.asarray(self._get_tool0_position(), dtype=np.float32)
        acc = self._access()
        n = float(self.N_POSES)
        shown = [i for i in self._known_fruit()
                 if not self.oranges[i]["resolved"] and self._reachable(self.oranges[i]) and i in acc]
        forecast = self._ll_forecasts(shown)
        for i in self._known_fruit():
            o = self.oranges[i]
            # slots stay ZERO for fruit that can never matter: permanently unreachable
            # or abandoned (keeps them out of the network's pooled context too)
            if o["resolved"] or not self._reachable(o) or i not in acc:
                continue
            a = acc[i]
            pos = np.asarray(o["pos"], dtype=np.float32)
            obs[i, 0:3] = pos
            obs[i, 3]   = self._fruit_reachability(pos)      # radial reach-sphere proxy
            obs[i, 4]   = a["n_wood"] / n                    # permanent accessibility
            obs[i, 5]   = a["n_free"] / n                    # accessible right now
            obs[i, 6]   = float(a["n_blockers"])             # fruit to remove first
            obs[i, 7]   = float(a["n_unlocks"])              # fruit it frees (keystone)
            obs[i, 8]   = self._occlusion_feature(pos)       # woody openness
            out = o.get("hl_outcome")                        # WHY the last attempt failed
            for name, slot in self.OUTCOME_SLOTS.items():    # plan_fail 9, contact 10, dropped 14
                obs[i, slot] = 1.0 if out == name else 0.0
            obs[i, 11]  = self._retries_left(o)              # 0 = about to be abandoned
            obs[i, 12]  = float(np.linalg.norm(pos - tool))  # distance from CURRENT gripper
            obs[i, 13]  = forecast.get(i, 0.0)               # the pose selector's forecast (R53)
            obs[i, 15]  = 1.0                                # alive -- LAST
        glob = np.concatenate([tool, np.asarray(self._get_joint_angles(), dtype=np.float32)])
        return np.concatenate([obs.reshape(-1), glob]).astype(np.float32)

    # ── lower -> upper feedback: the pose selector's forecast per fruit (R53) ──
    def _ll_pose_mask_for(self, i):
        """The pose selector's 13-dim mask for fruit i from the CURRENT arm posture, with the
        census IK answers instead of a live IK sweep, the live workspace / corridor tests, and the
        failed-pose memory applied READ-ONLY (nothing in the env changes)."""
        o = self.oranges[i]
        saved = (self.target_idx, self.orange_position,
                 getattr(self, "_cached_ik_mask", None), getattr(self, "_mask_config", None))
        try:
            self.target_idx, self.orange_position = i, np.asarray(o["pos"], dtype=np.float32)
            ik = o.get("ik_mask")
            if self.use_ik_mask:
                self._cached_ik_mask = (np.asarray(ik, dtype=bool).copy() if ik is not None
                                        else np.ones(self.N_POSES, dtype=bool))
                self._mask_config = np.array(self._joint_positions, dtype=np.float64).copy()
            m = np.asarray(self._pose_masks(apply_failed=False), dtype=bool).copy()
        finally:
            (self.target_idx, self.orange_position, self._cached_ik_mask, self._mask_config) = saved
        fcfg = o.get("failed_cfg")
        if (fcfg is not None and np.allclose(self._joint_positions, fcfg, atol=1e-3)
                and o.get("failed_version") == self._scene_version):
            for k in o.get("failed_poses", ()):
                m[int(k)] = False
        # skip ("drop") as the pose selector has it: always legal for v4 (LL_FREE_SKIP, R54), else
        # only when no pose is (audit 2026-11-07: the forecast ignored the free skip)
        m[self.N_POSES] = True if getattr(self, "LL_FREE_SKIP", False) else not m[:self.N_POSES].any()
        return m

    def _ll_obs_for(self, i, pose_mask):
        """The pose selector's 28-dim observation for fruit i (same layout as
        ClusterFullTreeEnv._get_observation: target, joints, per-pose feasibility, nearest-2
        offsets, remaining fraction), built without touching the env's state."""
        tgt = np.asarray(self.oranges[i]["pos"], dtype=np.float32)
        joints = np.asarray(self._get_joint_angles(), dtype=np.float32)
        feas = np.asarray(pose_mask[:self.N_POSES], dtype=np.float32)
        others = [o for j, o in enumerate(self.oranges)
                  if j != i and not o["picked"] and not o.get("unknown")]
        others.sort(key=lambda o: np.linalg.norm(o["pos"] - tgt))
        neigh = np.zeros(6, dtype=np.float32)
        for k, o in enumerate(others[:2]):
            neigh[k * 3:(k + 1) * 3] = (o["pos"] - tgt).astype(np.float32)
        rem = np.float32(sum(1 for o in self.oranges if not o["picked"] and not o.get("unknown"))
                         / float(self.MAX_TOTAL_FRUIT))
        obs = np.concatenate([tgt, joints, feas, neigh, [rem]]).astype(np.float32)
        if not self.LL_TRAVEL_INPUT:
            return obs
        return np.concatenate([obs, self._ll_travel(i, pose_mask)]).astype(np.float32)

    def _ll_travel(self, i, pose_mask):
        """The 12 joint-travel inputs for fruit i (see LL_TRAVEL_INPUT): pose_rules.goal_distance of
        every pose legal in pose_mask, / pi, capped; the cap for the rest. Restores the target."""
        from orange_rl.pose_rules import goal_distance
        out = np.full(self.N_POSES, self.TRAVEL_CAP, dtype=np.float32)
        legal = np.flatnonzero(np.asarray(pose_mask[:self.N_POSES], dtype=bool))
        if i is None or not len(legal):
            return out
        saved = (self.target_idx, self.orange_position)
        try:
            self.target_idx = i
            self.orange_position = np.asarray(self.oranges[i]["pos"], dtype=np.float32)
            for k in legal:
                d = goal_distance(self, int(k))
                if np.isfinite(d):
                    out[k] = min(d / np.pi, self.TRAVEL_CAP)
        finally:
            self.target_idx, self.orange_position = saved
        return out

    def _ll_forecasts(self, idxs):
        """{fruit: forecast} = the frozen pose selector's best Q over its legal actions for each
        fruit, / PICK_REWARD (one batched forward pass). {} when switched off or no model."""
        if not self.LL_FORECAST or getattr(self, "_ll_model", None) is None or not idxs:
            return {}
        # cached per decision state (the observation is built more than once per step)
        key = (self._scene_version, bool(getattr(self, "LL_FREE_SKIP", False)), tuple(idxs),
               np.asarray(self._joint_positions, np.float32).tobytes(),
               tuple((tuple(sorted(self.oranges[i].get("failed_poses") or ())),
                      None if self.oranges[i].get("failed_cfg") is None else
                      np.asarray(self.oranges[i]["failed_cfg"], np.float32).tobytes(),
                      self.oranges[i].get("failed_version"), np.asarray(self.oranges[i]["pos"]).tobytes(),
                      None if self.oranges[i].get("ik_mask") is None else
                      np.asarray(self.oranges[i]["ik_mask"], bool).tobytes()) for i in idxs))
        if key == getattr(self, "_forecast_key", None):
            return dict(self._forecast_cache)
        masks = [self._ll_pose_mask_for(i) for i in idxs]
        obs = np.stack([self._ll_obs_for(i, m) for i, m in zip(idxs, masks)])
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self._ll_model.device)
        with torch.no_grad():
            q = self._ll_model.q_net(obs_t).cpu().numpy()
        q[~np.stack(masks)] = -np.inf
        best = q.max(axis=1)
        out = {i: float(v / self.PICK_REWARD) if np.isfinite(v) else 0.0 for i, v in zip(idxs, best)}
        self._forecast_key, self._forecast_cache = key, dict(out)
        return out

    def _retries_left(self, o):
        """Fraction of the tightest per-type retry budget still unused (1 = fresh)."""
        n = o.get("n_fail") or {}
        return float(min((self.CAPS[t] - n.get(t, 0)) / self.CAPS[t] for t in self.OUTCOMES))

    def _fruit_reachability(self, pos):
        """Cheap geometric reachability proxy in [0,1]: 1 = comfortably inside the
        arm's reach sphere, 0 = at/beyond the edge. Swappable for a true IK-count via
        reachability='ik' (accurate but ~12 IK calls/fruit/decision -- slow)."""
        d = float(np.linalg.norm(pos))
        if self._reach_mode == 'ik':
            return self._fruit_reachability_ik(pos)
        reach_max = float(getattr(self, "REACH_MAX", 0.85))
        reach_min = 0.15
        return float(np.clip((reach_max - d) / (reach_max - reach_min), 0.0, 1.0))

    def _fruit_reachability_ik(self, pos):
        """Accurate reachability: fraction of the 12 poses that are IK-feasible for
        this fruit from the CURRENT arm config. Expensive; opt-in only."""
        saved_t, saved_p = self.target_idx, self.orange_position
        # temporarily target this fruit to reuse the inherited IK sweep
        idx = next((i for i, o in enumerate(self.oranges)
                    if np.allclose(o["pos"], pos)), None)
        if idx is None:
            return 0.0
        self.target_idx = idx
        self.orange_position = np.asarray(pos, dtype=np.float32)
        mask = self._compute_ik_feasibility_mask()
        self.target_idx, self.orange_position = saved_t, saved_p
        return float(np.sum(mask)) / float(self.N_POSES)

    def _occlusion_feature(self, pos):
        """Normalised openness in ~[0,1]: larger = further from trunk/primaries =
        LESS occluded. Uses the inherited _nearest_woody_dist (the same quantity
        the Phase-2a LAMBDA heuristic scored)."""
        w = self._nearest_woody_dist(np.asarray(pos, dtype=np.float32))
        if not np.isfinite(w):
            return 1.0
        return float(np.clip(w / 0.5, 0.0, 1.0))

    # ── HIGH-LEVEL action mask: which slots are selectable NOW (+ LEAVE) ──
    def action_masks(self):
        """fruit_mask() plus, with LEAVE_ACTION, the LEAVE entry (index N_MAX_FRUIT): legal
        whenever a fruit is. So "nothing legal" still means "the episode is over", and a rule
        that only looks at fruit sees the same choices as before."""
        m = self.fruit_mask()
        return np.append(m, m.any()) if self.LEAVE_ACTION else m

    def fruit_mask(self):
        """A slot i is legal iff its fruit is known, un-picked, not abandoned, AND
          - reachable (census: some workspace + IK + wood-clear approach exists;
            otherwise never selectable -- wood doesn't move, the base is fixed),
          - accessible NOW (some such approach has no blocking fruit; a fruit blocked
            only by fruit becomes legal the moment its blockers are picked), and
          - if its last attempt failed (plan_fail/contact), the planning problem has
            changed since: arm moved OR any pick changed the scene.
        If nothing is legal, the episode ends (_hl_cleared). After LEAVE nothing is legal."""
        mask = np.zeros(self.N_MAX_FRUIT, dtype=bool)
        if getattr(self, "_left_tree", False):
            return mask
        acc = self._access()
        for i in self._known_fruit():
            o = self.oranges[i]
            if o["resolved"] or not self._reachable(o) or i not in acc:
                continue
            if acc[i]["n_free"] == 0:
                continue                         # blocked (by fruit, or no wood-clear approach)
            if o.get("hl_outcome") in self.OUTCOMES:
                cfg = o.get("revive_cfg")
                moved = cfg is None or not np.allclose(self._joint_positions, cfg, atol=1e-3)
                if not (moved or self._scene_version > o.get("revive_version", -1)):
                    continue
            mask[i] = True
        return mask

    # ── frozen low-level policy: masked-greedy pose selection ──
    def _ll_obs_now(self):
        """The pose selector's observation for the CURRENT target (28-dim; + the joint-travel input
        when LL_TRAVEL_INPUT is set; the perception env then appends the hidden-corridor input when
        LL_HIDDEN_INPUT is set, L1p)."""
        obs = ClusterFullTreeEnv._get_observation(self)
        if not self.LL_TRAVEL_INPUT:
            return obs
        return np.concatenate([obs, self._ll_travel(self.target_idx, self._pose_masks())]).astype(np.float32)

    def _ll_predict(self, ll_obs, ll_mask):
        rule = getattr(self, '_pose_rule', None)    # heuristic pose rule (pose_rules.py, L1-RQ1h);
        if rule is not None:                        # None = the frozen pose selector (default)
            return int(rule(ll_obs, ll_mask))
        obs_t = torch.as_tensor(ll_obs, dtype=torch.float32,
                                device=self._ll_model.device).unsqueeze(0)
        with torch.no_grad():
            q = self._ll_model.q_net(obs_t).cpu().numpy()[0]
        q[~np.asarray(ll_mask, dtype=bool)] = -1e9
        return int(np.argmax(q))

    # ── HIGH-LEVEL step: execute the option "harvest fruit `action`" ──
    def step(self, action):
        self._hl_steps += 1
        idx = int(action)
        self._option_primitives, self._option_escape_dt = [], 0.0   # option log (see below)

        # LEAVE this tree (OBJECTIVE docs): legal whenever a fruit is; terminal.
        if self._is_leave(idx) and self.action_masks()[idx]:
            dt = self._leave_tree()
            self._option_escape_dt = dt - float(self.T_DECISION)    # the stow move (option log)
            return (self._get_observation(), -self._time_cost(dt), True, False,
                    {"outcome": "leave", **self._smdp_info(dt, 0)})

        # Guard: illegal (masked) / empty slot -> no-op option, small penalty, continue.
        if idx >= len(self.oranges) or not self.action_masks()[idx]:
            terminated = self._hl_cleared()
            truncated = self._hl_steps >= self.HL_MAX_STEPS or self._out_of_time(self.T_DECISION)
            return (self._get_observation(), -0.1 - self._time_cost(self.T_DECISION), terminated,
                    truncated, {"outcome": "illegal", **self._smdp_info(self.T_DECISION, 0)})

        # set the option's target and prime the low-level IK mask
        self.target_idx = idx
        self.orange_position = self.oranges[idx]["pos"].astype(np.float32)
        if self.use_ik_mask:
            self._cached_ik_mask = self._compute_ik_feasibility_mask()

        picked_before = sum(1 for o in self.oranges if o["picked"])

        # roll out the frozen low level until this fruit resolves/skips/abandons,
        # or the option budget is exhausted. super().step() uses our neutral
        # _select_next_target, so on resolve/skip target_idx becomes None -> exit.
        # tau = option DURATION in low-level steps (for the gamma^tau SMDP correction).
        tau = 0
        dt = 0.0                                                 # option duration (s)
        # the low-level decisions of this option, for the passive option log
        # (option_logger.py; read after step(), never used by the env itself)
        self._option_primitives = []
        for _ in range(self.OPTION_BUDGET):
            ll_obs = self._ll_obs_now()                          # 28-dim low-level obs (+ L1p input)
            ll_mask = self._pose_masks()                         # 13-dim low-level mask
            pose_action = self._ll_predict(ll_obs, ll_mask)
            # one primitive step; ClusterFullTreeEnv.step reports its duration
            _o, _r, _t, _tr, p_info = ClusterFullTreeSeqBiasEnv.step(self, pose_action)
            dt += p_info["dt"]
            tau += 1
            # time components behind ll_dt (raw, before the real-speed rescaling), so the
            # time model can be re-scored offline: see _primitive_dt
            ex = getattr(self, "_last_exec", None) or {}
            dep = getattr(self, "_last_deposit", None) or {}
            self._option_primitives.append(dict(
                ll_obs=np.asarray(ll_obs, np.float32), ll_mask=np.asarray(ll_mask, bool),
                ll_action=int(pose_action), ll_reward=float(_r), ll_dt=float(p_info["dt"]),
                ll_discount=float(p_info.get("discount", np.nan)),
                ll_next_mask=np.asarray(p_info.get("action_mask", np.ones(len(ll_mask), bool)), bool),
                ll_end=self.target_idx is None,
                ll_planned=bool(ex.get("planned", False)),
                ll_plan_s=float(ex.get("plan_s", 0.0)),
                ll_exec_s=float(ex.get("exec_s", np.nan)), ll_traj_s=float(ex.get("traj_s", np.nan)),
                ll_dep_plan_s=float(dep.get("plan_s", np.nan)), ll_dep_traj_s=float(dep.get("traj_s", np.nan)),
                ll_dep_vel=float(dep.get("vel", np.nan)), ll_retreat_s=float(dep.get("retreat_s", np.nan)),
                ll_deposit=bool(dep)))
            if self.target_idx is None:                          # fruit resolved or skipped
                break

        picked_after = sum(1 for o in self.oranges if o["picked"])
        escape_dt = 0.0
        # R59: no escape after a DROP -- the pose selector declined the fruit without trying, so the
        # arm never left its posture; the escape exists to re-plan from a clear posture after a FAILED try
        dropped = (self.oranges[idx].get("last_outcome") == "dropped" and bool(self._option_primitives)
                   and self._option_primitives[-1]["ll_action"] == self.N_POSES)
        moved = any(np.isfinite(p["ll_exec_s"]) and p["ll_exec_s"] > 0 for p in self._option_primitives)
        if picked_after == picked_before and not (dropped and not moved):
            escape_dt = self._escape_to_park()    # TOPOLOGY "direct" only (else 0)
            dt += escape_dt
        self._option_escape_dt = float(escape_dt)  # for the option log
        # average reward: picks minus RHO x the option's seconds; discounted: the pick lands at
        # the END of the option -> discounted by its duration (see OBJECTIVE)
        reward = self._option_reward(picked_after - picked_before, dt)

        # FAILURE BOOKKEEPING (non-geometric failures only; geometry is in _access).
        o = self.oranges[idx]
        if picked_after > picked_before:
            outcome = "picked"
            self._pick_log.append((self._ep_time + dt, idx))    # completes at end of option
        else:
            if self.target_idx is not None:
                # option budget ran out without the low level resolving the fruit
                self._defer_target("plan_fail")
                self.target_idx = None
            outcome = o.get("last_outcome") or "plan_fail"
            if outcome not in self.OUTCOMES:
                # low level found no pose although the cached geometry said accessible
                # (live IK from the current arm pose disagreeing) -> transient
                outcome = "plan_fail"
            n = o.setdefault("n_fail", {t: 0 for t in self.OUTCOMES})
            n[outcome] += 1
            o["hl_outcome"] = outcome
            o["revive_version"] = self._scene_version
            o["revive_cfg"] = np.array(self._joint_positions, dtype=np.float32).copy()
            if n[outcome] >= self.CAPS[outcome]:
                o["resolved"] = True             # abandon: per-type retry budget spent

        terminated = self._hl_cleared()
        truncated = self._hl_steps >= self.HL_MAX_STEPS or self._out_of_time(dt)
        # tau = option length in low-level steps (diagnostic); dt = option duration in
        # modelled seconds -> info["discount"] = gamma^(dt/T0) drives the SMDP target.
        # unlocked_picks: picked fruit that were blocked only by fruit at some point
        # (sequencing resolved the occlusion); retry_picks: picked after a failed attempt.
        info = {"outcome": outcome,
                "unlocked_picks": sum(1 for q in self.oranges
                                      if q["picked"] and q.get("was_fruit_blocked")),
                "retry_picks": sum(1 for q in self.oranges
                                   if q["picked"] and q.get("was_deferred")),
                **self._smdp_info(dt, tau)}
        if terminated and self._END_STOW_IN_STEP:     # the tree is over: stow the arm (R52)
            reward -= self._time_cost(self._stow_at_end(info))
        return self._get_observation(), reward, terminated, truncated, info

    def _hl_cleared(self):
        """Episode ends when nothing is selectable: every remaining fruit is picked,
        abandoned, unreachable, fruit-blocked by fruit that can't be picked, or
        deferred with no change left that could revive it."""
        return not np.any(self.action_masks())
