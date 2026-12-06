"""contact_aware.py -- the CONTACT-AWARE objective, objective revision C1 (agri-ws-e1, 2026-12-06).

User decisions 2026-12-06 (DEPLOYMENT_METRICS.md, LITERATURE_CONTACT_WEIGHTS.md, ROBUSTNESS_PLAN):
  - "contact-awareness should have been included in the first place"; throughput AND contact frequency / severity
    are both measures of success;
  - "Yes, one new class": the contact-aware reward and the new logging live in a NEW class; the camera env
    (cluster_full_tree_perception_env.py) stays byte-identical, so every [camera] result stays reproducible;
  - weights FROZEN (fruit lost per event): firm fruit contact 0.30 (the held fruit's firm contacts included),
    wood contact 0.125 (an assumption: no literature value), brush 0.025. Low / high sets are evaluation
    sensitivity only.

OBJECTIVE (marketable fruit per hour, average reward as R51 / R54, one currency at both levels):
    reward = PICK_REWARD * (picks - cost - RHO * dt),   cost = sum_e w_e * n_e  (fruit units)
  with n_e the contact EVENTS of that transition, counted from the env's own event logs exactly as the
  evaluation metric counts them (env6-R137/analysis/contact_rescore_v2.py, R144):
    firm  = percept contact_log entries with firm=True (approach path, grasp envelope AND the held fruit on the
            carry, which the camera env already logs there) + carry_wood_contacts (the held fruit hits unseen wood)
    wood  = percept wood_contact_log entries where 'approach' or 'envelope' (gripper / arm on unseen wood)
    brush = percept contact_log entries with firm=False
  RHO, wherever it is learned or set, is the MARKETABLE rate ((picks - cost) per second).
  - Sequencer: the option's reward from the camera env, minus PICK_REWARD * the option's cost (everything in the
    option: primitives, escape, final look, end stow). info["contact_cost"], info["contact_events"].
  - Pose selector: each primitive gets its own cost (events between its pose choice and the next one; the
    option's events after its last primitive go to the last primitive, as its time does) in
    _option_primitives[j]["contact_cost"]; train_pose_selector_contact.py folds it into the reward.
  - Per tree: percept["contact_cost"] (fruit), percept["objective_revision"].

LOGGING (no effect on any decision, time or random draw):
  - contact_log entries made while the held fruit is carried get src="carry" (the camera env logs them as
    "path"); done by wrapping _after_pick and _backed, nothing copied;
  - percept["motion_log"]: one entry per executed motion: executor, success, duration (s; REAL_TRAJ_SCALE = 1),
    joint path length (rad, six joints summed), largest single-joint travel, tool0 path length (m), peak joint
    and tool0 speed between trajectory points. Errors are counted (motion_log_errors), never raised. The log is
    switched on when this tree's percept exists (in _first_look_green, the first thing _init_perception does
    after building it) and off at reset, so a previous tree's saved record is never extended.
    MOTION LOG v2 (2026-12-06, after the C1 smokes; logging only, the reward and every decision unchanged):
      * the three executors: /execute_trajectory joint paths (_execute_joint_path: retraces, back-outs, the
        contact reverse), Cartesian paths (_cartesian_execute: retreat, carry-down, step-away, back-outs) and
        EVERY executed MoveGroup goal (_move_group_result, plan_only goals excluded: the oracle / pose-rule probes
        do not move the arm). v1 logged MoveGroup only through _move_to_joints and so missed the APPROACH, which
        env-v6 (TWO_STAGE False) executes as one MoveGroup plan + execute;
      * role = where the motion happened (nested with "/"): approach, carry (everything after the grasp:
        retreat, carry to the basket / release), recovery (carry recovery), carry_down, backout, park_<stat>
        (escape, final_look, end_stow, leave), step_away, contact_reverse_sim; "" = none of these;
      * a contact attempt: the simulated arm runs the WHOLE approach (fruit and wood are visual only) and is
        retraced along all of it, but the real arm stops at t_stop (contact_stop_log) and comes back the same
        way. The attempt's approach entries get to_stop (metrics up to t_stop) and the retrace entries
        sim_only = True. motion_totals() gives the real-robot totals (to_stop counted twice, out and back;
        sim_only entries left out).

VERSIONING: ENV_REVISION unchanged (the robot, the tree and every check are the camera env's); results carry
OBJECTIVE_REVISION "C1" (in META and percept) and their own folders / names (runners: *_contact). A change to the
weights or the event definitions bumps C; a change to shared env code bumps ENV_REVISION as always."""
import numpy as np

from orange_rl import vision_model as vm
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv

OBJECTIVE_REVISION = "C1"
MOTION_LOG_VERSION = 2                                          # logging only (see the module docstring)
CONTACT_WEIGHTS = dict(firm=0.30, wood=0.125, brush=0.025)      # fruit per event (user 2026-12-06, frozen)
SENSITIVITY_WEIGHTS = dict(low=dict(firm=0.10, wood=0.05, brush=0.0),
                           high=dict(firm=0.50, wood=0.20, brush=0.05))   # evaluation only


def contact_events(percept):
    """(firm, wood, brush) event counts of a percept dict (one tree, or the tree so far)."""
    p = percept or {}
    cl, wl = p.get("contact_log") or [], p.get("wood_contact_log") or []
    firm = sum(1 for x in cl if x.get("firm")) + int(p.get("carry_wood_contacts", 0))
    wood = sum(1 for x in wl if x.get("where") in ("approach", "envelope"))
    brush = sum(1 for x in cl if not x.get("firm"))
    return firm, wood, brush


def contact_cost(events, weights=None):
    """Fruit lost to the events (firm, wood, brush) at `weights` (default: the frozen C1 weights)."""
    w = CONTACT_WEIGHTS if weights is None else weights
    f, d, b = events
    return float(w["firm"] * f + w["wood"] * d + w["brush"] * b)


def objective_meta():
    return dict(objective_revision=OBJECTIVE_REVISION, contact_weights=dict(CONTACT_WEIGHTS),
                motion_log_version=MOTION_LOG_VERSION,
                metric="marketable fruit/h = (picks - cost) * 3600 / sum(T + tau)",
                events="firm = contact_log firm + carry_wood_contacts; wood = wood_contact_log approach/envelope; "
                       "brush = contact_log not firm")


def _path_metrics(P, T):
    """dur_s, joint_rad, joint_max_rad, tool_m, peak_joint_rad_s, peak_tool_m_s of a joint path P (K, 6) with
    times T (K,). Raises on malformed input."""
    P = np.asarray(P, dtype=float).reshape(-1, 6)
    T = np.asarray(T, dtype=float).reshape(-1)
    if len(P) == 0 or len(T) != len(P):
        raise ValueError("points / times mismatch")
    dq = np.abs(np.diff(P, axis=0))
    dt = np.diff(T)
    tool = np.array([vm.ur5e_tool0(q)[0] for q in P])
    dx = np.linalg.norm(np.diff(tool, axis=0), axis=1)
    good = dt > 1e-6
    return dict(dur_s=round(float(T[-1] - T[0]), 3), joint_rad=round(float(dq.sum()), 4),
                joint_max_rad=round(float(dq.sum(axis=0).max()) if len(dq) else 0.0, 4),
                tool_m=round(float(dx.sum()), 4),
                peak_joint_rad_s=round(float((dq[good].max(axis=1) / dt[good]).max()) if good.any() else 0.0, 3),
                peak_tool_m_s=round(float((dx[good] / dt[good]).max()) if good.any() else 0.0, 3))


def _truncate(P, T, t_end):
    """The part of the path (P, T) up to time t_end (from its first point), with the point at t_end
    interpolated. None if t_end is at or before the start."""
    P = np.asarray(P, dtype=float).reshape(-1, 6)
    T = np.asarray(T, dtype=float).reshape(-1) - float(T[0])
    if t_end <= 0.0:
        return None
    if t_end >= T[-1]:
        return P, T
    k = int(np.searchsorted(T, t_end, side="right"))          # T[k-1] <= t_end < T[k]
    a = (t_end - T[k - 1]) / max(T[k] - T[k - 1], 1e-12)
    q = P[k - 1] + a * (P[k] - P[k - 1])
    return np.vstack([P[:k], q]), np.append(T[:k], t_end)


def motion_totals(percept):
    """Real-robot motion totals of one tree from its motion_log (v2): successful entries only; a contact
    attempt's approach counts its to_stop part twice (out, then back the same way); sim_only entries (the
    simulator's retrace of the whole path) are left out. Returns dict(n, n_failed, dur_s, joint_rad, tool_m,
    peak_joint_rad_s, peak_tool_m_s); None for a v1 log (no approach motions in it)."""
    p = percept or {}
    if int(p.get("motion_log_version", 1)) < 2:
        return None
    out = dict(n=0, n_failed=0, dur_s=0.0, joint_rad=0.0, tool_m=0.0, peak_joint_rad_s=0.0, peak_tool_m_s=0.0)
    for m in p.get("motion_log") or []:
        if m.get("sim_only"):
            continue
        if not m.get("ok"):
            out["n_failed"] += 1
            continue
        src, k = (m["to_stop"], 2.0) if m.get("to_stop") is not None else (m, 1.0)
        out["n"] += 1
        for f in ("dur_s", "joint_rad", "tool_m"):
            out[f] += k * float(src[f])
        for f in ("peak_joint_rad_s", "peak_tool_m_s"):
            out[f] = max(out[f], float(src[f]))
    return out


class ContactAwareMixin:
    """See the module docstring. Put it FIRST in the bases: class X(ContactAwareMixin, <camera env class>)."""
    CONTACT_AWARE = True
    OBJECTIVE_REVISION = OBJECTIVE_REVISION
    CONTACT_WEIGHTS = CONTACT_WEIGHTS

    # ── lifecycle ──
    def reset(self, seed=None, options=None):
        self._motion_live = False                       # the previous tree's percept may be in a saved record
        self._in_carry = False
        self._motion_roles, self._motion_attempt = [], None
        return super().reset(seed=seed, options=options)

    def _first_look_green(self):
        """Called by _init_perception right after it builds this tree's percept: add the new keys, switch on."""
        pc = getattr(self, "percept", None)
        if pc is not None:
            pc.update(motion_log=[], motion_log_errors=0, contact_cost=0.0,
                      objective_revision=self.OBJECTIVE_REVISION, motion_log_version=MOTION_LOG_VERSION)
            self._motion_live = True
        return super()._first_look_green()

    # ── the objective ──
    def _contact_cost_now(self):
        return contact_cost(contact_events(getattr(self, "percept", None)), self.CONTACT_WEIGHTS)

    def _ll_predict(self, ll_obs, ll_mask):
        marks = getattr(self, "_contact_marks", None)
        if marks is not None:
            marks.append(self._contact_cost_now())      # the cost so far, at each pose choice
        return super()._ll_predict(ll_obs, ll_mask)

    def step(self, action):
        ev0 = contact_events(getattr(self, "percept", None))
        c0 = contact_cost(ev0, self.CONTACT_WEIGHTS)
        self._contact_marks = []
        try:
            obs, reward, terminated, truncated, info = super().step(action)
        finally:
            marks, self._contact_marks = self._contact_marks, None
        ev1 = contact_events(getattr(self, "percept", None))
        c1 = contact_cost(ev1, self.CONTACT_WEIGHTS)
        cost = c1 - c0
        reward = float(reward) - float(self.PICK_REWARD) * cost
        prims = getattr(self, "_option_primitives", None) or []
        if prims:                                       # pose choice j's cost: up to the next pose choice
            ends = list(marks[1:len(prims)]) + [c1]     # (the last one: to the option's end)
            starts = [c0] + list(marks[1:len(prims)])
            for p, a, b in zip(prims, starts, ends):
                p["contact_cost"] = float(b - a)
        info = dict(info, contact_cost=float(cost),
                    contact_events=tuple(int(b - a) for a, b in zip(ev0, ev1)))
        pc = getattr(self, "percept", None)
        if pc is not None:
            pc["contact_cost"] = float(pc.get("contact_cost", 0.0)) + float(cost)
        return obs, reward, terminated, truncated, info

    # ── logging: the held fruit's contacts ──
    def _after_pick(self):
        self._in_carry = True
        try:
            return self._in_role("carry", super()._after_pick)
        finally:
            self._in_carry = False

    def _backed(self, i, o, near, depth, src, detected):
        if getattr(self, "_in_carry", False) and src == "path":
            src = "carry"
        return super()._backed(i, o, near, depth, src, detected)

    # ── logging (v2): where a motion happens (role) ──
    def _in_role(self, role, fn, *a, **k):
        roles = getattr(self, "_motion_roles", None)
        if roles is None:
            roles = self._motion_roles = []
        roles.append(role)
        try:
            return fn(*a, **k)
        finally:
            roles.pop()

    def _execute_approach(self, pose):
        self._motion_attempt = []                       # this attempt's approach entries (contact truncation)
        try:
            return self._in_role("approach", super()._execute_approach, pose)
        finally:
            self._motion_attempt = None

    def _recover_carry(self, *a, **k):
        return self._in_role("recovery", super()._recover_carry, *a, **k)

    def _validated_descent(self, *a, **k):
        return self._in_role("carry_down", super()._validated_descent, *a, **k)

    def _escape_backout(self, *a, **k):
        return self._in_role("backout", super()._escape_backout, *a, **k)

    def _escape_to_park(self, stat="escape"):
        return self._in_role(f"park_{stat}", super()._escape_to_park, stat=stat)

    def _step_away(self, *a, **k):
        return self._in_role("step_away", super()._step_away, *a, **k)

    def _contact_stop(self, *a, **k):
        """The real arm stops at t_stop and comes back: the attempt's approach entries get to_stop; the
        simulator's retrace of the whole path (logged inside) is sim_only."""
        pc = getattr(self, "percept", None)
        n_stop = len((pc or {}).get("contact_stop_log") or [])
        n_log = len((pc or {}).get("motion_log") or [])
        out = self._in_role("contact_reverse_sim", super()._contact_stop, *a, **k)
        if pc is None or not getattr(self, "_motion_live", False):
            return out
        for m in (pc.get("motion_log") or [])[n_log:]:
            m["sim_only"] = True
        stops = pc.get("contact_stop_log") or []
        att = getattr(self, "_motion_attempt", None)
        if len(stops) > n_stop and att:
            t_stop, t0 = float(stops[-1]["t_stop"]), 0.0
            try:
                for m, P, T in att:                     # the attempt's motions in order, one time line
                    cut = _truncate(P, T, t_stop - t0)
                    m["to_stop"] = (dict(dur_s=0.0, joint_rad=0.0, joint_max_rad=0.0, tool_m=0.0,
                                         peak_joint_rad_s=0.0, peak_tool_m_s=0.0)
                                    if cut is None else _path_metrics(*cut))
                    m["t_stop"] = round(t_stop - t0, 3)
                    t0 += float(T[-1]) - float(T[0])
            except Exception:
                pc["motion_log_errors"] = int(pc.get("motion_log_errors", 0)) + 1
        return out

    # ── logging: one entry per executed motion ──
    def _execute_joint_path(self, points, t_from_start):
        ok = super()._execute_joint_path(points, t_from_start)
        self._log_motion("joint_path", ok, points, t_from_start)
        return ok

    def _cartesian_execute(self, res, traj_s):
        ok = super()._cartesian_execute(res, traj_s)
        self._log_motion("cartesian", ok, *self._jt_points(
            getattr(getattr(res, "solution", None), "joint_trajectory", None)))
        return ok

    def _move_group_result(self, goal, *a, **k):
        """Every EXECUTED MoveGroup goal (the approach, _move_to_joints); plan_only goals do not move the arm."""
        out = super()._move_group_result(goal, *a, **k)
        if bool(getattr(getattr(goal, "planning_options", None), "plan_only", False)):
            return out
        r = out[0] if isinstance(out, tuple) else out
        if r is not None:
            code = getattr(getattr(r, "error_code", None), "val", None)
            jt = getattr(getattr(r, "planned_trajectory", None), "joint_trajectory", None)
            self._log_motion("move_group", code == 1, *self._jt_points(jt),
                             code=None if code is None else int(code))
        return out

    def _jt_points(self, jt):
        """(points (K, 6) in JOINT_NAMES order, times (K,)) of a JointTrajectory, or (None, None)."""
        if jt is None or not getattr(jt, "points", None):
            return None, None
        try:
            order = [list(jt.joint_names).index(n) for n in self.JOINT_NAMES]
            P = [[float(p.positions[k]) for k in order] for p in jt.points]
            T = [float(p.time_from_start.sec) + 1e-9 * float(p.time_from_start.nanosec) for p in jt.points]
        except (ValueError, AttributeError, IndexError):
            return None, None
        return P, T

    def _log_motion(self, kind, ok, points, times, code=None):
        if not getattr(self, "_motion_live", False) or points is None or times is None:
            return
        pc = getattr(self, "percept", None)
        if pc is None:
            return
        try:
            P = np.asarray(points, dtype=float).reshape(-1, 6)
            T = np.asarray(times, dtype=float).reshape(-1)
            met = _path_metrics(P, T)
            roles = list(getattr(self, "_motion_roles", None) or [])
            m = dict(kind=kind, ok=bool(ok), n=int(len(P)), **met, role="/".join(roles))
            if code is not None:
                m["code"] = int(code)
            pc.setdefault("motion_log", []).append(m)
            att = getattr(self, "_motion_attempt", None)
            if att is not None and roles == ["approach"]:
                att.append((m, P, T))
        except Exception:
            pc["motion_log_errors"] = int(pc.get("motion_log_errors", 0)) + 1


class ClusterFullTreeContactEnv(ContactAwareMixin, ClusterFullTreePerceptionEnv):
    """[camera] world (6-R137, unchanged) under the contact-aware objective C1."""
    CONDITION = "contact_aware"
