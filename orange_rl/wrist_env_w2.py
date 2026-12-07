"""wrist_env_w2.py -- WRIST CAMERA, sub-revision W2: looks along the APPROACH (agri-ws-e1, 2026-12-07; user
2026-12-07: "A now, B later": the wrist camera looks along the approach but does not react within the attempt;
stopping before a contact is a separate later arm, W3).

ClusterFullTreeWristEnvW2 = ClusterFullTreeWristEnv (W1, unchanged) + two changes, both about WHERE the wrist camera
looks; nothing about what it sees or what the robot decides:
  1. LOOKS ALONG THE APPROACH. env-v6 executes the approach as ONE MoveGroup plan + execute
     (cluster_orange_approach_env._execute_approach -> _move_group_result), which W1's look hooks (_move_to_joints,
     _execute_joint_path, _cartesian_execute) do not cover. W2 takes the looks along it AFTER the attempt's own
     checks (contacts, grasp envelope, position miss) have run, at the same rate as every other move (look_hz, end
     included). So the looks cannot change the attempt itself (that would be W3); they update the fruit / wood map
     and the planning scene before the next move is planned, as for every other move.
     - A contact attempt: the real arm stops at t_stop (contact_stop_log; the simulated arm ran the whole path), so the
       looks are taken along the approach only up to t_stop.
     - No step-away is started by these looks: the arm is at the grasp (or back at the start after a contact), and a
       step-away there would move it before the grasp. A map change is reported at the next look instead (W1's
       _wrist_dirty mechanism), and the next move's own looks may start the step-away as in W1.
     - A failed approach (MoveGroup error) gets no approach looks (nothing was executed along a known path).
     - LIMIT: W2 covers the single-stage approach only (env-v6, TWO_STAGE False). With TWO_STAGE on, W2 adds nothing:
       the stand-off move (_move_to_joints) and the straight-in (_cartesian_execute) are looked along by W1's own
       hooks, without W2's truncation at t_stop or its no-step-away-before-the-grasp rule.
  2. NO LOOKS ALONG THE SIMULATED CONTACT REVERSE. The simulated arm is retraced along the WHOLE approach path,
     positions the real arm never reached (it stops at t_stop and comes back the same way). The real reverse passes
     through the same poses as the approach up to t_stop, which change 1 already looked from, so nothing is lost.
Counters: percept wrist_approach_looks (+ W1's wrist_looks / wrist_move_looks / wrist_map_changes / wrist_step_aways).
Labels: WRIST_REVISION "W2" (class attribute; runners write it into META wrist_camera.wrist_revision)."""
import numpy as np

from orange_rl.cluster_full_tree_wrist_env import ClusterFullTreeWristEnv


def _until(P, T, t_end):
    """The part of the timed path (P, T; T from 0) up to t_end, the point at t_end interpolated."""
    P = np.asarray(P, dtype=float).reshape(-1, 6)
    T = np.asarray(T, dtype=float).reshape(-1)
    if t_end >= T[-1]:
        return P, T
    if t_end <= T[0]:
        return P[:1], T[:1]
    k = int(np.searchsorted(T, t_end, side="right"))
    a = (t_end - T[k - 1]) / max(T[k] - T[k - 1], 1e-12)
    return np.vstack([P[:k], P[k - 1] + a * (P[k] - P[k - 1])]), np.append(T[:k], t_end)


class ClusterFullTreeWristEnvW2(ClusterFullTreeWristEnv):
    WRIST_REVISION = "W2"
    WRIST_LOOKS_ALONG_APPROACH = True

    def _execute_approach(self, pose):
        out = super()._execute_approach(pose)
        if not (self.WRIST_LOOKS_ALONG_APPROACH and self.WRIST_LOOKS_ALONG_MOVES
                and getattr(self, "_wrist_live", False)) or getattr(self, "TWO_STAGE", False):
            return out
        ex = getattr(self, "_last_exec", None) or {}
        P, T = ex.get("path"), ex.get("path_t")
        if ex.get("error_code") != 1 or not P or not T or len(P) != len(T):
            return out
        if ex.get("contact_t") is not None:                 # the real arm stopped there
            P, T = _until(P, T, float(ex["contact_t"]))
        self._wrist_counters()
        self.percept.setdefault("wrist_approach_looks", 0)
        n0 = self.percept["wrist_move_looks"]
        nested = self._wrist_in_step_away
        self._wrist_in_step_away = True                     # no step-away before the grasp: report at the next look
        try:
            self._after_move(True, P, T)
        finally:
            self._wrist_in_step_away = nested
        self.percept["wrist_approach_looks"] += self.percept["wrist_move_looks"] - n0
        return out

    def _contact_stop(self, *a, **k):
        self._wrist_skip_move_looks = True                  # the simulated reverse: no looks (see 2.)
        try:
            return super()._contact_stop(*a, **k)
        finally:
            self._wrist_skip_move_looks = False

    def _after_move(self, ok, points, times):
        if getattr(self, "_wrist_skip_move_looks", False):
            return
        return super()._after_move(ok, points, times)

