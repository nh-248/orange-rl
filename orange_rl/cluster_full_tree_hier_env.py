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

NOTE: low-level code paths must call self._pose_masks() (the 13-dim pose mask);
in this class self.action_masks() is the HIGH-level fruit mask.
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
    HL_FEATURES   = 14      # per slot (alive flag MUST stay LAST -- SetDQNPolicy reads it):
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
                            #  13   alive (known, un-picked, reachable, not abandoned)
    GLOBAL_FEATURES = 9     # appended once: tool0 xyz (3) + joint angles (6) = ARM STATE
                            # (nearest-first always had tool0; the learner now does too)
    OPTION_BUDGET = 8       # max low-level primitive steps per option (safety cap)
    HL_MAX_STEPS  = 30      # max high-level decisions per episode (safety cap)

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
    OUTCOMES  = ("plan_fail", "contact")
    CAPS      = {"plan_fail": 3, "contact": 2}
    PICK_REWARD   = 10.0    # reward per fruit picked in an option, discounted by the
                            # option's duration (see SMDP time discount below)

    # ── SMDP TIME DISCOUNT (2026-10-02; replaces flat per-decision gamma) ──
    # Bellman target per option: R + gamma^(dt/T0) * max Q(s',.), dt = option duration
    # in SECONDS (Sutton, Precup & Singh 1999, continuous-time form). Primitive-step
    # count is the wrong clock: a masked skip takes ~0 s, a plan+pick tens of seconds.
    # Objective ~= discounted throughput. Rewards stay POSITIVE-ONLY (no per-second
    # cost) so a late pick is still worth taking -> time is prioritised without
    # incentivising abandonment of reachable fruit.
    SMDP_GAMMA      = 0.95  # discount per SMDP_T0 seconds -> value halves after ~135 s
    SMDP_T0         = 10.0  # seconds
    T_DECISION      = 0.5   # per low-level decision: feasibility sweep / compute
                            # (measured masking overhead ~0.42 s)
    REAL_TRAJ_SCALE = 5.0   # sim plans at velocity scaling 0.5, real picker runs at 0.1
                            # -> real trajectories ~5x longer (velocity-limited approx.)
    T_GRASP_RELEASE = 4.0   # gripper close + open around a pick (real picker's sleeps alone
                            # = 3.5 s). CALIBRATE on the real rig.
    # PER-TREE TIME BUDGET (s, modelled real-robot time): the platform moves on along
    # the row, so what counts is how much is harvested within the budget. None = no
    # limit (needed to record full clearance-over-time curves for calibration). Set it
    # so the best heuristic clears ~75-85% of reachable fruit within it (calibrated by
    # run_hier_eval_only.py). Hitting it TRUNCATES the episode (a time-out, so the TD
    # target still bootstraps -- the learner optimises discounted throughput).
    TIME_BUDGET = None
    T_DEPOSIT_FALLBACK = 4.0  # carry-to-basket time if no deposit move was recorded
                              # (deposit disabled); otherwise the MEASURED carry move is
                              # used: planning time + planned duration rescaled to the
                              # real velocity scaling (see ClusterFullTreeEnv.DEPOSIT_VEL)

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
        self.action_space = gym.spaces.Discrete(self.N_MAX_FRUIT)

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
        self._ep_time = 0.0            # modelled real-robot seconds elapsed this episode
        self._pick_log = []
        self._access_key, self._access_cache = None, None
        return self._get_observation(), info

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
        """Known fruit (other than i) inside the approach corridor pose -> fruit i (from
        the stand-off point with TWO_STAGE; orange_position must be fruit i)."""
        a = (self._standoff_point(pose) if self.TWO_STAGE
             else np.asarray(pose[:3], dtype=np.float32))
        b = np.asarray(self.oranges[i]["pos"], dtype=np.float32)
        r = self.WRIST_RADIUS + self.ORANGE_RADIUS
        return {j for j in known if j != i and
                self._seg_point_dist(a, b, self.oranges[j]["pos"]) < r}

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

    # ── SMDP time model ──
    def _primitive_dt(self, picked):
        """Modelled real-robot seconds for ONE low-level step, from the timing that
        _execute_approach recorded in self._last_exec (None if no plan was attempted,
        e.g. a masked skip or a pre-motion infeasible pose)."""
        dt = self.T_DECISION
        ex = getattr(self, "_last_exec", None)
        if ex is not None and ex.get("planned"):
            dt += float(ex.get("plan_s", 0.0))
            # motion actually EXECUTED (two-stage: includes the stand-off move even if
            # the straight-in move then failed); single-stage: only on success
            moved = ex.get("exec_s", ex.get("traj_s", 0.0) if picked else 0.0)
            dt += float(moved) * self.REAL_TRAJ_SCALE
        if picked:
            dep = getattr(self, "_last_deposit", None)       # set by _after_pick
            if dep is not None:
                dt += float(dep["plan_s"]) + \
                    float(dep["traj_s"]) * float(dep["vel"]) / self.REAL_VEL_SCALE + \
                    float(dep.get("retreat_s", 0.0)) * self.REAL_TRAJ_SCALE
            else:
                dt += self.T_DEPOSIT_FALLBACK
            dt += self.T_GRASP_RELEASE
        return dt

    def _smdp_info(self, dt, tau):
        """Per-transition info consumed by SMDPMaskedReplayBuffer: the option's time
        discount and the NEXT state's high-level action mask (masked DDQN target)."""
        self._ep_time += dt
        return {"tau": max(tau, 1), "dt": dt,
                "discount": float(self.SMDP_GAMMA ** (dt / self.SMDP_T0)),
                "action_mask": self.action_masks().copy(),
                "ep_time": self._ep_time}

    # ── HIGH-LEVEL observation: N_MAX slots x HL_FEATURES (layout in the class
    #    constants) + GLOBAL arm block [tool0 xyz, 6 joints] ──
    def _get_observation(self):
        obs = np.zeros((self.N_MAX_FRUIT, self.HL_FEATURES), dtype=np.float32)
        tool = np.asarray(self._get_tool0_position(), dtype=np.float32)
        acc = self._access()
        n = float(self.N_POSES)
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
            for k, name in enumerate(self.OUTCOMES):
                obs[i, 9 + k] = 1.0 if out == name else 0.0
            obs[i, 11]  = self._retries_left(o)              # 0 = about to be abandoned
            obs[i, 12]  = float(np.linalg.norm(pos - tool))  # distance from CURRENT gripper
            obs[i, 13]  = 1.0                                # alive -- LAST
        glob = np.concatenate([tool, np.asarray(self._get_joint_angles(), dtype=np.float32)])
        return np.concatenate([obs.reshape(-1), glob]).astype(np.float32)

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

    # ── HIGH-LEVEL action mask: which slots are selectable NOW ──
    def action_masks(self):
        """A slot i is legal iff its fruit is known, un-picked, not abandoned, AND
          - reachable (census: some workspace + IK + wood-clear approach exists;
            otherwise never selectable -- wood doesn't move, the base is fixed),
          - accessible NOW (some such approach has no blocking fruit; a fruit blocked
            only by fruit becomes legal the moment its blockers are picked), and
          - if its last attempt failed (plan_fail/contact), the planning problem has
            changed since: arm moved OR any pick changed the scene.
        If nothing is legal, the episode ends (_hl_cleared)."""
        mask = np.zeros(self.N_MAX_FRUIT, dtype=bool)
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
    def _ll_predict(self, ll_obs, ll_mask):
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

        # Guard: illegal (masked) / empty slot -> no-op option, small penalty, continue.
        if idx >= len(self.oranges) or not self.action_masks()[idx]:
            terminated = self._hl_cleared()
            truncated = self._hl_steps >= self.HL_MAX_STEPS or self._out_of_time(self.T_DECISION)
            return (self._get_observation(), -0.1, terminated, truncated,
                    {"outcome": "illegal", **self._smdp_info(self.T_DECISION, 0)})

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
        for _ in range(self.OPTION_BUDGET):
            ll_obs = ClusterFullTreeEnv._get_observation(self)   # 28-dim low-level obs
            ll_mask = self._pose_masks()                         # 13-dim low-level mask
            pose_action = self._ll_predict(ll_obs, ll_mask)
            self._last_exec = None                               # set by _execute_approach
            self._last_deposit = None                            # set by _after_pick
            n_before = sum(1 for o in self.oranges if o["picked"])
            ClusterFullTreeSeqBiasEnv.step(self, pose_action)    # one primitive step
            dt += self._primitive_dt(
                sum(1 for o in self.oranges if o["picked"]) > n_before)
            tau += 1
            if self.target_idx is None:                          # fruit resolved or skipped
                break

        picked_after = sum(1 for o in self.oranges if o["picked"])
        # the pick lands at the END of the option -> discount it by the option duration
        reward = self.PICK_REWARD * (picked_after - picked_before) * \
            float(self.SMDP_GAMMA ** (dt / self.SMDP_T0))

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
        return self._get_observation(), reward, terminated, truncated, info

    def _hl_cleared(self):
        """Episode ends when nothing is selectable: every remaining fruit is picked,
        abandoned, unreachable, fruit-blocked by fruit that can't be picked, or
        deferred with no change left that could revive it."""
        return not np.any(self.action_masks())
