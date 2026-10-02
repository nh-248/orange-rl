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

HIGH-LEVEL DEFERRAL (defer-and-return, and loop safety) -- revised 2026-10-02:
Every failed option is tagged by the low level with WHY it ended (blocked /
plan_fail / contact). The high-level mask applies a per-type revival rule (blocked:
a nearby pick; plan_fail/contact: arm moved or scene changed) and per-type caps, and
the observation exposes the last outcome + retries left. Previously any pick
anywhere revived every deferred fruit under one DEFER_CAP.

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
                            #  4    corridor_frac (geometric occlusion "sight")
                            #  5    woody_occlusion (openness)
                            #  6    was_deferred (attempt memory)
                            #  7    last_true_feasibility (REAL IK+corridor fraction when
                            #       last targeted; -1 never tried) = low->high feedback
                            #  8-10 last outcome one-hot: blocked / plan_fail / contact
                            #       (all 0 = never failed) -> WHY the last attempt ended
                            #  11   retries_left in [0,1] (1 = fresh, 0 = about to abandon)
                            #  12   dist_to_tool (from the CURRENT gripper position)
                            #  13   alive (present on tree, not picked)
    GLOBAL_FEATURES = 9     # appended once: tool0 xyz (3) + joint angles (6) = ARM STATE
                            # (nearest-first always had tool0; the learner now does too)
    OPTION_BUDGET = 8       # max low-level primitive steps per option (safety cap)
    HL_MAX_STEPS  = 30      # max high-level decisions per episode (safety cap)

    # ── FAILURE-TYPE HANDLING (2026-10-02; replaces one DEFER_CAP for everything) ──
    # Each failed option is tagged by the low level (_defer_target) and handled per type:
    #   blocked   -> no feasible pose: revive only after a LOCAL change (a pick within
    #                R_LOCAL of the fruit -- its occluder may be gone). Unreachable back
    #                fruit therefore stop being retried for nothing.
    #   plan_fail -> revive once the planning problem changed: ARM MOVED or a pick
    #                changed the SCENE (with the basket, every attempt starts from the
    #                same deposit pose); failed-pose memory is cleared then too.
    #   contact   -> as plan_fail, stricter cap.
    # A fruit is abandoned (resolved) when ANY type reaches its cap.
    OUTCOMES  = ("blocked", "plan_fail", "contact")
    CAPS      = {"blocked": 3, "plan_fail": 3, "contact": 2}
    R_LOCAL   = 0.25        # m; "nearby" for blocked-fruit revival (covers the approach
                            # corridor, where occluding fruit sit)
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

        self._pick_events = []         # (scene_version, pos) of each pick -> local revival
        self._hl_steps = 0
        self._defer_return_count = 0   # fruit unreachable-at-start but picked later
        self._ep_time = 0.0            # modelled real-robot seconds this episode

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
        self._defer_return_count = 0
        self._ep_time = 0.0            # modelled real-robot seconds elapsed this episode
        self._pick_events = []
        return self._get_observation(), info

    # ── SMDP time model ──
    def _primitive_dt(self, picked):
        """Modelled real-robot seconds for ONE low-level step, from the timing that
        _execute_approach recorded in self._last_exec (None if no plan was attempted,
        e.g. a masked skip or a pre-motion infeasible pose)."""
        dt = self.T_DECISION
        ex = getattr(self, "_last_exec", None)
        if ex is not None and ex.get("planned"):
            dt += float(ex.get("plan_s", 0.0))
            if picked:
                dt += float(ex.get("traj_s", 0.0)) * self.REAL_TRAJ_SCALE
        if picked:
            dep = getattr(self, "_last_deposit", None)       # set by _after_pick
            if dep is not None:
                dt += float(dep["plan_s"]) + \
                    float(dep["traj_s"]) * float(dep["vel"]) / self.REAL_VEL_SCALE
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
        for i, o in enumerate(self.oranges[:self.N_MAX_FRUIT]):
            if o["picked"]:
                continue                      # empty/dead slot -> zeros
            pos = np.asarray(o["pos"], dtype=np.float32)
            obs[i, 0:3] = pos
            obs[i, 3]   = self._fruit_reachability(pos)      # radial reach-sphere proxy
            obs[i, 4]   = self._fruit_corridor_frac(i)       # SIGHT: occlusion signal
            obs[i, 5]   = self._occlusion_feature(pos)       # woody distance
            obs[i, 6]   = 1.0 if o.get("was_deferred") else 0.0   # attempt memory
            obs[i, 7]   = float(o.get("last_true_feasibility", -1.0))  # low->high feedback
            out = o.get("hl_outcome")                        # WHY the last attempt failed
            for k, name in enumerate(self.OUTCOMES):
                obs[i, 8 + k] = 1.0 if out == name else 0.0
            obs[i, 11]  = self._retries_left(o)              # 0 = about to be abandoned
            obs[i, 12]  = float(np.linalg.norm(pos - tool))  # distance from CURRENT gripper
            obs[i, 13]  = 1.0                 # alive (present on tree, not picked) -- LAST
        glob = np.concatenate([tool, np.asarray(self._get_joint_angles(), dtype=np.float32)])
        return np.concatenate([obs.reshape(-1), glob]).astype(np.float32)

    def _retries_left(self, o):
        """Fraction of the tightest per-type retry budget still unused (1 = fresh)."""
        n = o.get("n_fail") or {}
        return float(min((self.CAPS[t] - n.get(t, 0)) / self.CAPS[t] for t in self.OUTCOMES))

    def _fruit_corridor_frac(self, i):
        """SIGHT feature: fraction of the 12 candidate poses whose approach corridor
        is clear for fruit i (branches + sibling oranges). Cheap -- pure geometry,
        no IK. This is what lets the sequencer distinguish an OPEN fruit from a
        corridor-OCCLUDED one (the reach-sphere proxy cannot). Temporarily targets
        fruit i so _corridor_clear/_get_candidate_pose use the right frame."""
        saved_t, saved_p = self.target_idx, self.orange_position
        self.target_idx = i
        self.orange_position = self.oranges[i]["pos"].astype(np.float32)
        n_clear = sum(1 for k in range(self.N_POSES)
                      if self._corridor_clear(self._get_candidate_pose(k)))
        self.target_idx, self.orange_position = saved_t, saved_p
        return n_clear / float(self.N_POSES)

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
        """A slot i is legal iff its fruit is present (not picked), not abandoned (not
        resolved), and -- if its last attempt failed -- the REVIVAL RULE for that
        failure type is met (see FAILURE-TYPE HANDLING):
          blocked            -> a pick happened within R_LOCAL of it since it failed
          plan_fail/contact  -> the arm moved OR any pick changed the scene since
        This is what enables defer-and-return while preventing pointless retries. If
        nothing is legal, the episode ends (_hl_cleared)."""
        mask = np.zeros(self.N_MAX_FRUIT, dtype=bool)
        for i, o in enumerate(self.oranges[:self.N_MAX_FRUIT]):
            if o["picked"] or o["resolved"]:
                continue
            out = o.get("hl_outcome")
            if out is None:
                mask[i] = True
            elif out == "blocked":
                v, p = o.get("revive_version", -1), np.asarray(o["pos"], dtype=np.float32)
                mask[i] = any(ver > v and np.linalg.norm(q - p) < self.R_LOCAL
                              for ver, q in self._pick_events)
            else:
                # plan_fail/contact: the planning problem must have changed -- arm moved
                # OR a pick changed the scene (with the basket every attempt starts
                # from the same deposit pose, so arm motion alone can't revive it)
                cfg = o.get("revive_cfg")
                moved = cfg is None or not np.allclose(self._joint_positions, cfg, atol=1e-3)
                mask[i] = moved or self._scene_version > o.get("revive_version", -1)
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

        # Guard: illegal / empty slot -> no-op option, small penalty, continue.
        if idx >= len(self.oranges) or self.oranges[idx]["picked"] \
                or self.oranges[idx]["resolved"]:
            terminated = self._hl_cleared()
            truncated = self._hl_steps >= self.HL_MAX_STEPS
            return (self._get_observation(), -0.1, terminated, truncated,
                    {"outcome": "illegal", **self._smdp_info(self.T_DECISION, 0)})

        # set the option's target and prime the low-level IK mask
        self.target_idx = idx
        self.orange_position = self.oranges[idx]["pos"].astype(np.float32)
        if self.use_ik_mask:
            self._cached_ik_mask = self._compute_ik_feasibility_mask()

        # LOW->HIGH FEEDBACK: record the REAL feasibility (IK + corridor) the low
        # level sees for this fruit right now, so the sequencer learns from actual
        # attempts (the strong two-way signal, beyond geometric corridor_frac).
        # (true geometric feasibility -> exclude the failed-pose memory)
        ll_mask0 = self._pose_masks(apply_failed=False)
        self.oranges[idx]["last_true_feasibility"] = \
            float(np.mean(np.asarray(ll_mask0[:self.N_POSES], dtype=np.float32)))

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

        # FAILURE-TYPE BOOKKEEPING (replaces the single DEFER_CAP).
        o = self.oranges[idx]
        if picked_after > picked_before:
            outcome = "picked"
            self._pick_events.append((self._scene_version, np.asarray(o["pos"]).copy()))
        else:
            if self.target_idx is not None:
                # option budget ran out without the low level resolving the fruit
                self._defer_target("plan_fail")
                self.target_idx = None
            outcome = o.get("last_outcome") or "plan_fail"
            n = o.setdefault("n_fail", {t: 0 for t in self.OUTCOMES})
            n[outcome] += 1
            o["hl_outcome"] = outcome
            o["revive_version"] = self._scene_version
            if outcome != "blocked":
                o["revive_cfg"] = np.array(self._joint_positions, dtype=np.float32).copy()
            if n[outcome] >= self.CAPS[outcome]:
                o["resolved"] = True             # abandon: per-type retry budget spent

        terminated = self._hl_cleared()
        truncated = self._hl_steps >= self.HL_MAX_STEPS
        if terminated or truncated:
            # defer-and-return = fruit that were skipped/deferred at some point AND
            # ultimately picked (episode-dynamic; reachable_from_home is pinned ~100%
            # by the spawn gate, so it can't measure this -- see was_deferred).
            self._defer_return_count = sum(
                1 for o in self.oranges
                if o["picked"] and o.get("was_deferred", False))
        # tau = option length in low-level steps (diagnostic); dt = option duration in
        # modelled seconds -> info["discount"] = gamma^(dt/T0) drives the SMDP target.
        info = {"defer_return": self._defer_return_count, "outcome": outcome,
                **self._smdp_info(dt, tau)}
        return self._get_observation(), reward, terminated, truncated, info

    def _hl_cleared(self):
        """Episode ends when no live (selectable) fruit remain -- everything is
        either picked or permanently abandoned, or all remaining are deferred with
        no pick able to revive them (mask all-False)."""
        return not np.any(self.action_masks())
