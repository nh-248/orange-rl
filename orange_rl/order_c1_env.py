"""order_c1_env.py -- the camera ORDER LEARNER's environment under the contact-aware objective C1, with the
forecast switch and the forecast log (agri-ws-17, 2026-12-11; POST-CHAIN QUEUE step 4, user 2026-12-09).

"Inherit then change in our own class": the camera env, the order-level env and the contact class are unchanged.
    class ClusterFullTreeOrderC1Env(ForecastModeMixin, ContactAwareMixin, ClusterFullTreePerceptionEnv)

FORECAST_MODE (what the order learner reads in slot feature 13, R53):
  best  the pose selector's best Q over its legal actions / PICK_REWARD (= R53's value; computed from the SAME sweep
        as the log, so one IK sweep per decision state and the logged value is exactly the value fed to the learner);
  rule  (a') the pose selector's Q for the pose the EXECUTING rule will use / PICK_REWARD (user 2026-12-09), computed
        EXACTLY as execution does it (_fc_exec_rule): target = the fruit, a fresh IK feasibility sweep, the live pose
        masks, the selector's observation built from them, the executing rule's own choice on it, Q of that
        observation at that pose. (First version, 2026-12-11: the pose read from the census-based travel inputs
        matched the executed pose in only 78% of a smoke's attempts: census vs live IK masks, and capped travel.)
        Only 'shortest' as the executing rule. Costs one IK sweep + the rule's distances per shown fruit per
        decision state (cached). The forecast log records, per attempt, whether the pose (a') was read at equals
        the first pose actually executed. With no executing rule (the selector chooses), 'rule' = 'best'.
  off   no forecast (feature 0) = the E11 ablation.

FORECAST LOG (passive; never read by the env): percept["forecast_log"], one entry per fruit decision:
  k, chosen fruit, mode, and per shown fruit [best, rule, n_legal, shortest travel (rad), rule pose]; after the
  option: outcome, picked (0/1), contact_cost (fruit, C1), dt (s; the option's, incl. a failure's escape and the end
  stow), ll_dt (the primitives' own seconds, as the selector's reward saw them), escape_dt, end_stow_s, the first
  executed pose and whether it equals the derived rule pose. LEAVE decisions are logged with chosen = "leave". forecast_check.py scores it.
"""
import numpy as np
import torch

from orange_rl.contact_aware import ContactAwareMixin
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv

FORECAST_MODES = ("best", "rule", "off")
FORECAST_LOG_VERSION = 1


class ForecastModeMixin:
    """See the module docstring. Put it FIRST in the bases."""
    FORECAST_MODE = "best"
    FORECAST_LOG = True
    _pose_rule_name = None            # set by the runner with _pose_rule ('shortest'); None = the selector executes

    # ── the forecast ──
    def _fc_shown(self):
        """The fruit the observation shows (the same list as ClusterFullTreeHierEnv._get_observation)."""
        acc = self._access()
        return [i for i in self._known_fruit()
                if not self.oranges[i]["resolved"] and self._reachable(self.oranges[i]) and i in acc]

    def _fc_state_key(self, idxs):
        """The decision state the rows depend on (as the parent's forecast cache)."""
        return (self._scene_version, bool(getattr(self, "LL_FREE_SKIP", False)), tuple(idxs),
                np.asarray(self._joint_positions, np.float32).tobytes(),
                tuple((tuple(sorted(self.oranges[i].get("failed_poses") or ())),
                       None if self.oranges[i].get("failed_cfg") is None else
                       np.asarray(self.oranges[i]["failed_cfg"], np.float32).tobytes(),
                       self.oranges[i].get("failed_version"), np.asarray(self.oranges[i]["pos"]).tobytes(),
                       None if self.oranges[i].get("ik_mask") is None else
                       np.asarray(self.oranges[i]["ik_mask"], bool).tobytes()) for i in idxs))

    def _fc_rows(self, idxs):
        """{fruit: [best, rule, n_legal, shortest travel rad, rule pose]} from one batched forward pass (cached per
        decision state, shared by the 'rule' forecast and the log)."""
        if getattr(self, "_ll_model", None) is None or not idxs:
            return {}
        key = self._fc_state_key(idxs)
        if key == getattr(self, "_fc_rows_key", None):
            return {i: list(v) for i, v in self._fc_rows_cache.items()}
        out = self._fc_rows_compute(idxs)
        self._fc_rows_key, self._fc_rows_cache = key, {i: list(v) for i, v in out.items()}
        return out

    def _fc_exec_rule(self, i):
        """(pose, selector observation, pose mask) for fruit i EXACTLY as execution would produce them at this state
        (ClusterFullTreeHierEnv.step: target = i, a fresh IK feasibility sweep, the live pose masks, the selector's
        observation, the executing rule). Everything it touches is restored: the target, the IK-mask cache and fruit
        i's failed-pose memory (which _pose_masks may reset)."""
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
            a = int(self._pose_rule(obs, m))
        finally:
            (self.target_idx, self.orange_position, self._cached_ik_mask, self._mask_config) = saved
            for k in ("failed_poses", "failed_cfg"):
                if k in mem:
                    o[k] = mem[k]
                else:
                    o.pop(k, None)
        return a, obs, m

    def _fc_rows_compute(self, idxs):
        rule = self._pose_rule_name
        if rule not in (None, "shortest"):
            raise ValueError(f"FORECAST_MODE 'rule' supports the executing rule 'shortest' only, not {rule!r}")
        if rule == "shortest" and not self.LL_TRAVEL_INPUT:
            raise ValueError("the 'rule' forecast reads the selector's joint-travel inputs: LL_TRAVEL_INPUT is off")
        n = self.N_POSES
        masks = [self._ll_pose_mask_for(i) for i in idxs]
        obs = np.stack([self._ll_obs_for(i, m) for i, m in zip(idxs, masks)])
        want = 28 + (n if self.LL_TRAVEL_INPUT else 0) + (n if getattr(self, "LL_HIDDEN_INPUT", False) else 0)
        assert obs.shape[1] == want, f"selector observation {obs.shape[1]} != 28 + travel + hidden = {want}"
        with torch.no_grad():
            q = self._ll_model.q_net(torch.as_tensor(obs, dtype=torch.float32,
                                                     device=self._ll_model.device)).cpu().numpy()
        exe = {}
        if rule is not None:                                       # (a') as execution: one batched forward pass
            if getattr(self, "_pose_rule", None) is None:
                raise ValueError("FORECAST_MODE 'rule' needs the executing rule (env._pose_rule)")
            rows_e = [self._fc_exec_rule(i) for i in idxs]
            with torch.no_grad():
                qe = self._ll_model.q_net(torch.as_tensor(np.stack([x[1] for x in rows_e]), dtype=torch.float32,
                                                          device=self._ll_model.device)).cpu().numpy()
            exe = {i: (a, qe[r], m) for r, (i, (a, _o, m)) in enumerate(zip(idxs, rows_e))}
        out = {}
        for r, (i, m) in enumerate(zip(idxs, masks)):
            m = np.asarray(m, dtype=bool)
            qq = np.where(m, q[r], -np.inf)
            best = float(qq.max()) if np.isfinite(qq.max()) else np.nan
            legal = np.flatnonzero(m[:n])
            trav = obs[r, 28:28 + n] if self.LL_TRAVEL_INPUT else np.full(n, np.nan)
            if rule is None:
                a = int(np.argmax(qq))
                rq = float(q[r, a]) if m[a] else np.nan
            else:
                a, qa, me = exe[i]
                rq = float(qa[a]) if me[a] else np.nan
            short = float(np.min(trav[legal]) * np.pi) if len(legal) and self.LL_TRAVEL_INPUT else np.nan
            out[i] = [best / self.PICK_REWARD, rq / self.PICK_REWARD, int(len(legal)), short, a]
        return out

    def _ll_forecasts(self, idxs):
        mode = self.FORECAST_MODE
        if mode not in FORECAST_MODES:
            raise ValueError(f"FORECAST_MODE {mode!r}: choose from {FORECAST_MODES}")
        if mode == "off" or not self.LL_FORECAST or getattr(self, "_ll_model", None) is None or not idxs:
            return {}
        rows = self._fc_rows(idxs)                                # ONE sweep per decision state, shared with the log
        col = 0 if mode == "best" else 1                          # best = R53's value: masked max Q / PICK_REWARD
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
                           mode=self.FORECAST_MODE, rule=self._pose_rule_name,
                           fruit={str(i): [None if not np.isfinite(x) else float(x) for x in v[:4]] + [int(v[4])]
                                  for i, v in rows.items()})
        obs, reward, terminated, truncated, info = super().step(action)
        if rec is not None:
            prims = getattr(self, "_option_primitives", None) or []
            first = int(prims[0]["ll_action"]) if prims else None
            row = rec["fruit"].get(str(rec["chosen"])) if rec["chosen"] != "leave" else None
            rec.update(outcome=info.get("outcome"), picked=int(info.get("outcome") == "picked"),
                       contact_cost=float(info.get("contact_cost", 0.0)), dt=float(info.get("dt", 0.0)),
                       ll_dt=float(sum(float(p.get("ll_dt", 0.0)) for p in prims)),       # the attempt as the
                       escape_dt=float(getattr(self, "_option_escape_dt", 0.0) or 0.0),  # selector saw it;
                       end_stow_s=float(info.get("end_stow_s", 0.0)),                   # option-level extras
                       first_pose=first, rule_pose_match=(None if row is None or first is None else bool(row[4] == first)))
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
