"""order_c1_env.py -- the camera ORDER LEARNER's environment under the contact-aware objective C1, with the
forecast switch and the forecast log (agri-ws-17, 2026-12-11; POST-CHAIN QUEUE, user 2026-12-09; v2 after R150).

"Inherit then change in our own class": the camera env, the order-level env and the contact class are unchanged.
    class ClusterFullTreeOrderC1Env(ForecastModeMixin, DiscountedC1Mixin, ContactAwareMixin, ClusterFullTreePerceptionEnv)

POSE LEVEL (R150, user 2026-12-11): the C1 selector EXECUTES the poses (argmax Q on the live mask, deterministic given
its observation); shortest is the ABLATION (env._pose_rule = shortest, env._pose_rule_name = 'shortest').

IK IS STOCHASTIC (finding 2026-12-11): the IK feasibility sweep and the IK goals differ between calls at the same state,
so the observation the selector acts on, and the pose it (or shortest) takes, are a draw. Every forecast below that
depends on the live state is therefore computed on LIVE EXECUTION REPLAYS (_fc_live: target = the fruit, a fresh IK
sweep, the live pose masks, the selector's observation from them; everything restored), FORECAST_K independent replays
per shown fruit and decision state (K by the pre-set reliability rule, R150), and averaged.

FORECAST_MODE (what the order learner reads in slot feature 13, R53):
  live  the selector's OWN value: max_a Q(o_live, a) / PICK_REWARD, the mean over K live replays (R150: the forecast is
        the actor's value). The default for the selector-executed order learner.
  best  R53's census value: max Q on the census observation / PICK_REWARD (kept: the Q10 fallback).
  rule  (a') the shortest ablation only: Q(o_live, shortest's pose on it) / PICK_REWARD, one live replay (draw 1).
  off   no forecast (feature 0) = the E11 ablation.

FORECAST LOG v2 (passive; never read by the env): percept["forecast_log"], one entry per decision:
  k, chosen fruit ("leave" for LEAVE), mode, K, the executing policy ("selector" / "shortest"), and per shown fruit
  [census best, a_rule (draw 1; None unless shortest executes), n_legal, shortest travel (rad), shortest pose (draw 1;
   -1 unless shortest executes), live best (mean of K), live argmax pose (draw 1), census argmax pose, live best draw 1,
   [all K live draws' max Q / 10]] (agri-ws-54: so reliability is re-estimable from the real logs);
  percept forecast_compute_s / forecast_computes: the forecast's wall time (cost report);
  for a fruit decision also: pred_pose (the executing policy's pose on draw 1), pose_draw2 (the same on one MORE
  independent replay of the chosen fruit: the self-agreement R_self), and after the option: outcome, picked,
  contact_cost, dt (the option's), ll_dt (the primitives' own seconds), escape_dt, end_stow_s, first_pose (executed),
  exec_match (pred_pose == first_pose) and self_match (pred_pose == pose_draw2). forecast_check.py scores it.
"""
import numpy as np
import torch

from orange_rl.contact_aware import ContactAwareMixin
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv

FORECAST_MODES = ("live", "best", "rule", "off")
FORECAST_LOG_VERSION = 2
ROW = dict(best=0, rule=1, n_legal=2, short=3, rule_pose=4, live=5, live_pose=6, census_pose=7, live_d1=8, live_draws=9)


class ForecastModeMixin:
    """See the module docstring. Put it FIRST in the bases."""
    FORECAST_MODE = "best"
    FORECAST_K = 1
    FORECAST_LOG = True
    _pose_rule_name = None            # 'shortest' with _pose_rule = the ablation; None = the selector executes

    # ── the decision state ──
    def _fc_shown(self):
        """The fruit the observation shows (the same list as ClusterFullTreeHierEnv._get_observation)."""
        acc = self._access()
        return [i for i in self._known_fruit()
                if not self.oranges[i]["resolved"] and self._reachable(self.oranges[i]) and i in acc]

    def _fc_state_key(self, idxs):
        """The decision state the rows depend on (as the parent's forecast cache)."""
        return (self._scene_version, bool(getattr(self, "LL_FREE_SKIP", False)), tuple(idxs), int(self.FORECAST_K),
                np.asarray(self._joint_positions, np.float32).tobytes(),
                tuple((tuple(sorted(self.oranges[i].get("failed_poses") or ())),
                       None if self.oranges[i].get("failed_cfg") is None else
                       np.asarray(self.oranges[i]["failed_cfg"], np.float32).tobytes(),
                       self.oranges[i].get("failed_version"), np.asarray(self.oranges[i]["pos"]).tobytes(),
                       None if self.oranges[i].get("ik_mask") is None else
                       np.asarray(self.oranges[i]["ik_mask"], bool).tobytes()) for i in idxs))

    def _fc_rows(self, idxs):
        """{fruit: row (see ROW)}, cached per decision state; shared by the forecast and the log."""
        if getattr(self, "_ll_model", None) is None or not idxs:
            return {}
        key = self._fc_state_key(idxs)
        if key == getattr(self, "_fc_rows_key", None):
            return {i: list(v) for i, v in self._fc_rows_cache.items()}
        out = self._fc_rows_compute(idxs)
        self._fc_rows_key, self._fc_rows_cache = key, {i: list(v) for i, v in out.items()}
        return out

    # ── one live execution replay ──
    def _fc_live(self, i, with_exec=False):
        """(selector observation, pose mask) for fruit i exactly as ClusterFullTreeHierEnv.step would build them now:
        target = i, a fresh IK feasibility sweep, the live pose masks. Restores the target, the IK-mask cache and fruit
        i's failed-pose memory (which _pose_masks may reset).
        with_exec=True: (obs, mask, exec_pose), where exec_pose = shortest's pose on this draw, computed INSIDE the
        replay (target = i) when shortest executes, else None (the selector's pose needs Q: _fc_exec_pose). Fix
        2026-12-17: shortest's pose used to be computed after the restore, i.e. against the env's CURRENT target (None at
        reset -> TypeError in smoke_vs_d; the previous target mid-episode -> a wrong rule pose). Never ran in a result."""
        o = self.oranges[i]
        saved = (self.target_idx, self.orange_position, getattr(self, "_cached_ik_mask", None),
                 getattr(self, "_mask_config", None))
        mem = {k: (set(o[k]) if k == "failed_poses" and o.get(k) is not None else o.get(k))
               for k in ("failed_poses", "failed_cfg") if k in o}
        try:
            self.target_idx, self.orange_position = i, np.asarray(o["pos"], dtype=np.float32)
            if self.use_ik_mask:
                self._cached_ik_mask = self._compute_ik_feasibility_mask()
            obs = np.asarray(self._ll_obs_now(), dtype=np.float32)
            m = np.asarray(self._pose_masks(), dtype=bool)
            ex = (int(self._pose_rule(obs, m)) if with_exec and self._pose_rule_name == "shortest" else None)
        finally:
            (self.target_idx, self.orange_position, self._cached_ik_mask, self._mask_config) = saved
            for k in ("failed_poses", "failed_cfg"):
                if k in mem:
                    o[k] = mem[k]
                else:
                    o.pop(k, None)
        return (obs, m, ex) if with_exec else (obs, m)

    def _fc_q(self, obs):
        with torch.no_grad():
            return self._ll_model.q_net(torch.as_tensor(np.asarray(obs), dtype=torch.float32,
                                                        device=self._ll_model.device)).cpu().numpy()

    def _fc_exec_pose(self, obs, m, q):
        """The SELECTOR's pose on one observation (its masked argmax). Shortest's pose is computed inside _fc_live
        (with_exec=True), where the target is the replayed fruit; calling it here would use the restored target."""
        if self._pose_rule_name == "shortest":
            raise RuntimeError("shortest's pose must come from _fc_live(i, with_exec=True) (inside the replay)")
        return int(np.argmax(np.where(m, q, -np.inf)))

    def _fc_rows_compute(self, idxs):
        rule = self._pose_rule_name
        if rule not in (None, "shortest"):
            raise ValueError(f"the executing pose rule must be the selector (None) or 'shortest', not {rule!r}")
        if rule == "shortest" and getattr(self, "_pose_rule", None) is None:
            raise ValueError("_pose_rule_name is 'shortest' but no executing rule is set (env._pose_rule)")
        import time as _time
        t0 = _time.time()
        n, K = self.N_POSES, max(1, int(self.FORECAST_K))
        # census path (R53's 'best', the (b) candidates)
        masks = [np.asarray(self._ll_pose_mask_for(i), dtype=bool) for i in idxs]
        obs = np.stack([self._ll_obs_for(i, m) for i, m in zip(idxs, masks)])
        want = 28 + (n if self.LL_TRAVEL_INPUT else 0) + (n if getattr(self, "LL_HIDDEN_INPUT", False) else 0)
        assert obs.shape[1] == want, f"selector observation {obs.shape[1]} != 28 + travel + hidden = {want}"
        q = self._fc_q(obs)
        # live path: K independent execution replays per fruit, one batched forward pass
        live = [[self._fc_live(i, with_exec=(k == 0)) for k in range(K)] for i in idxs]   # draw 1 also: the rule pose
        ql = self._fc_q(np.stack([d[0] for draws in live for d in draws])).reshape(len(idxs), K, -1)
        out = {}
        for r, (i, m) in enumerate(zip(idxs, masks)):
            qq = np.where(m, q[r], -np.inf)
            best = float(qq.max()) if np.isfinite(qq.max()) else np.nan
            legal = np.flatnonzero(m[:n])
            trav = obs[r, 28:28 + n] if self.LL_TRAVEL_INPUT else np.full(n, np.nan)
            short = float(np.min(trav[legal]) * np.pi) if len(legal) and self.LL_TRAVEL_INPUT else np.nan
            lv = []
            for k, d in enumerate(live[r]):
                ml = d[1]
                qm = np.where(ml, ql[r, k], -np.inf)
                lv.append(float(qm.max()) if np.isfinite(qm.max()) else np.nan)
            o1, m1, e1 = live[r][0]
            live_pose = int(np.argmax(np.where(m1, ql[r, 0], -np.inf)))
            if rule == "shortest":
                rp = int(e1)                                      # computed inside the replay (fix 2026-12-17)
                rq = float(ql[r, 0, rp]) if m1[rp] else np.nan
            else:
                rp, rq = -1, np.nan
            lmean = float(np.nanmean(lv)) if np.isfinite(lv).any() else np.nan
            out[i] = [best / self.PICK_REWARD, rq / self.PICK_REWARD, int(len(legal)), short, rp,
                      lmean / self.PICK_REWARD, live_pose, int(np.argmax(qq)), lv[0] / self.PICK_REWARD,
                      [None if not np.isfinite(x) else x / self.PICK_REWARD for x in lv]]
        pc = getattr(self, "percept", None)
        if pc is not None:                                        # wall time of the forecast (cost report)
            pc["forecast_compute_s"] = float(pc.get("forecast_compute_s", 0.0)) + (_time.time() - t0)
            pc["forecast_computes"] = int(pc.get("forecast_computes", 0)) + 1
        return out

    def _ll_forecasts(self, idxs):
        mode = self.FORECAST_MODE
        if mode not in FORECAST_MODES:
            raise ValueError(f"FORECAST_MODE {mode!r}: choose from {FORECAST_MODES}")
        if mode == "rule" and self._pose_rule_name != "shortest":
            raise ValueError("FORECAST_MODE 'rule' is the shortest ablation's forecast: shortest must execute")
        if mode == "off" or not self.LL_FORECAST or getattr(self, "_ll_model", None) is None or not idxs:
            return {}
        rows = self._fc_rows(idxs)                                # ONE set of sweeps per decision state
        col = ROW[mode]
        return {i: (0.0 if not np.isfinite(v[col]) else float(v[col])) for i, v in rows.items()}

    # ── the forecast log ──
    def step(self, action):
        pc = getattr(self, "percept", None)
        rec = None
        if self.FORECAST_LOG and pc is not None:
            idx = int(action)
            leave = self._is_leave(idx)
            if leave or (idx < len(self.oranges) and self.action_masks()[idx]):
                shown = self._fc_shown()
                rows = self._fc_rows(shown) if getattr(self, "_ll_model", None) is not None else {}
                rec = dict(k=int(getattr(self, "_hl_steps", 0)), chosen=("leave" if leave else idx),
                           mode=self.FORECAST_MODE, K=int(self.FORECAST_K),
                           executing=("shortest" if self._pose_rule_name == "shortest" else "selector"),
                           fruit={str(i): [None if (isinstance(x, float) and not np.isfinite(x)) else x for x in v]
                                  for i, v in rows.items()})        # row[9] = the K live draws' max Q / 10
                row = rows.get(idx) if not leave else None
                if row is not None:                               # one MORE independent replay: R_self
                    o2, m2, e2 = self._fc_live(idx, with_exec=True)
                    rec["pred_pose"] = int(row[ROW["rule_pose"]] if rec["executing"] == "shortest"
                                           else row[ROW["live_pose"]])
                    rec["pose_draw2"] = (int(e2) if rec["executing"] == "shortest"
                                         else self._fc_exec_pose(o2, m2, self._fc_q(o2[None])[0]))
        obs, reward, terminated, truncated, info = super().step(action)
        if rec is not None:
            prims = getattr(self, "_option_primitives", None) or []
            first = int(prims[0]["ll_action"]) if prims else None
            rec.update(outcome=info.get("outcome"), picked=int(info.get("outcome") == "picked"),
                       contact_cost=float(info.get("contact_cost", 0.0)), dt=float(info.get("dt", 0.0)),
                       ll_dt=float(sum(float(p.get("ll_dt", 0.0)) for p in prims)),
                       escape_dt=float(getattr(self, "_option_escape_dt", 0.0) or 0.0),
                       end_stow_s=float(info.get("end_stow_s", 0.0)), first_pose=first,
                       exec_match=(None if first is None or "pred_pose" not in rec else bool(rec["pred_pose"] == first)),
                       self_match=(None if "pred_pose" not in rec else bool(rec["pred_pose"] == rec["pose_draw2"])))
            rec["rule_pose_match"] = rec["exec_match"]                # v1 name, kept for forecast_check
            pc.setdefault("forecast_log", []).append(rec)
            pc["forecast_log_version"] = FORECAST_LOG_VERSION
        return obs, reward, terminated, truncated, info


class DiscountedC1Mixin:
    """The γ learner's reward under C1 (Q5, user 2026-12-09): 10 * (picks - contact cost) * gamma^(dt / T0), LEAVE 0.
    The parent pays 10 * picks * gamma^(dt/T0) under the discounted objective and the contact mixin subtracts
    10 * cost undiscounted; this discounts the cost by the same factor. A no-op under the average-reward objective
    (the main learner's reward is the contact class's, unchanged). Put it AFTER ForecastModeMixin and BEFORE the
    contact mixin."""

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if not self._average_reward() and "contact_cost" in info:
            # the pick was paid at gamma^(dt/T0) BEFORE the end stow; _stow_at_end later overwrites info["discount"]
            # with the stow-inclusive value, so the cost is discounted with the pick's own factor
            disc = self._transition_discount(float(info.get("dt", 0.0)) - float(info.get("end_stow_s", 0.0)))
            reward = float(reward) + float(self.PICK_REWARD) * float(info["contact_cost"]) * (1.0 - disc)
        return obs, reward, terminated, truncated, info


class ClusterFullTreeOrderC1Env(ForecastModeMixin, DiscountedC1Mixin, ContactAwareMixin, ClusterFullTreePerceptionEnv):
    """[camera] order level under C1 with the forecast switch + log. ENV_REVISION and OBJECTIVE_REVISION as the
    contact class (the world and the reward are the contact class's; only the forecast input may differ; under the
    discounted objective the contact cost is discounted with the pick)."""
