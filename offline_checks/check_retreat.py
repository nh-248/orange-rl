"""Offline check of the post-grasp retreat and carry recovery (2026-10-20, revised 2026-10-23 after
the first env-v5 run): after a pick the gripper backs straight out along the approach line by
RETREAT_DIST. The path is planned without collision checking but EXECUTED ONLY IF MoveIt finds the
whole arm valid at every waypoint after the first RETREAT_FREE; otherwise it is skipped and the
carry starts at the grasp pose (env-v4). Its time is charged only when it runs. A failed carry
triggers a validated back-out and one retry. The corridor (masks, census) is the env-v4 one.
RETREAT_DIST = 0 and RECOVERY_DISTS = () change nothing."""
import sys, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

show("env-v5: retreat ON at 6 cm, first 2 cm not validated, recovery on",
     CFE.RETREAT_DIST == 0.06 and CFE.RETREAT_FREE == 0.02 and len(CFE.RECOVERY_DISTS) > 0)
e = object.__new__(CFE)
e.APPROACH_ROLL, e.APPROACH_VEL, e.DEPOSIT_VEL, e.TWO_STAGE = "fingers_horizontal", 0.5, 1.0, False
e.DEPOSIT_ENABLED, e._deposit_joints = True, np.zeros(6)
e.spawn_stats = {}
e._spawn_stat = lambda k, n=1: e.spawn_stats.__setitem__(k, e.spawn_stats.get(k, 0) + n)
e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(warn=lambda m: None))
fruit, pose = np.array([0.3, 0.6, 0.8]), np.array([0.3, 0.45, 0.8])     # approach along +y
e.orange_position = fruit
q = e._get_approach_orientation(pose); e._last_approach_quat = q
tool = np.array([0.3, 0.55, 0.8]); e._get_tool0_position = lambda: tool

calls = []
PATH = [[float(i)] * 6 for i in range(7)]            # 7 waypoints = 6 cm at 1 cm steps
bad = set()                                           # waypoint indices MoveIt calls invalid
def plan(xyz, quat, vel, avoid_collisions=True):
    calls.append(("plan", np.asarray(xyz), quat, avoid_collisions)); return "RES", 0.05, 0.8, PATH
def execute(res, traj_s):
    calls.append(("exec",)); return True
checked = []
def valid(s):
    checked.append(int(s[0])); return int(s[0]) not in bad
carry_ok = [True]
def joints(j, vel=1.0):
    calls.append(("carry",)); return carry_ok.pop(0) if carry_ok else True, 0.1, 3.0
e._cartesian_plan, e._cartesian_execute, e._goal_config_valid, e._move_to_joints = plan, execute, valid, joints

e.RETREAT_DIST, e.RETREAT_FREE, e.CART_MAX_STEP, e.RECOVERY_DISTS = 0.06, 0.02, 0.01, (0.04, 0.08)
e._after_pick()
show(f"valid path: plan -> check -> execute -> carry ({[c[0] for c in calls]})",
     [c[0] for c in calls] == ["plan", "exec", "carry"])
show(f"retreat target = gripper - 6 cm along the approach line: {np.round(calls[0][1], 3)} (approach was +y)",
     np.allclose(calls[0][1], tool - np.array([0, 0.06, 0]), atol=1e-6))
show("planned with the same orientation and without collision checking (it starts where MoveIt refuses)",
     calls[0][2] == q and calls[0][3] is False)
show(f"whole arm checked at every waypoint after the first 2 cm (checked {checked})", checked == [3, 4, 5, 6])
show(f"its time is charged (retreat_s {e._last_deposit['retreat_s']}) and counted retreat_ok",
     e._last_deposit["retreat_s"] == 0.8 and e.spawn_stats.get("retreat_ok") == 1)
show("the executed back-out path is kept for the perception env's contact check", e._last_cart_path == PATH)
e.REAL_TRAJ_SCALE, e.REAL_VEL_SCALE, e.T_DECISION, e.T_GRASP_RELEASE = 1.0, 1.0, 0.0, 0.0
e._last_exec = None
dt_with = e._primitive_dt(True)
show(f"_primitive_dt includes it ({dt_with:.2f} s = carry planning 0.1 + retreat planning 0.05 + carry 3.0 + retreat 0.8)",
     np.isclose(dt_with, 3.95))

calls.clear(); checked.clear(); bad.add(5)
e._after_pick()
show(f"wrist in a branch at 5 cm -> retreat NOT executed, carry from the grasp pose ({[c[0] for c in calls]})",
     [c[0] for c in calls] == ["plan", "carry"] and e._last_deposit["retreat_s"] == 0.0
     and e.spawn_stats.get("retreat_skipped") == 1 and e._last_cart_path is None)
calls.clear(); checked.clear(); bad.clear(); bad.add(1)
e._after_pick()
show("a contact within the first 2 cm (own fruit) does not block the retreat",
     [c[0] for c in calls] == ["plan", "exec", "carry"])

calls.clear(); bad.clear(); e._cartesian_plan = lambda *a, **k: (calls.append(("plan",)), (None, 0.05, 0.0, None))[1]
e._after_pick()
show("no path found -> carry still runs, no retreat time, counted retreat_failed",
     [c[0] for c in calls] == ["plan", "carry"] and e._last_deposit["retreat_s"] == 0.0
     and e.spawn_stats.get("retreat_failed") == 1)

# carry recovery
e._cartesian_plan = plan
calls.clear(); carry_ok[:] = [False, True]; e.RETREAT_DIST = 0.0
e._after_pick()
show(f"no recorded approach path: failed carry -> validated back-out -> carry retried once ({[c[0] for c in calls]})",
     [c[0] for c in calls] == ["carry", "plan", "exec", "carry"] and e._last_deposit["ok"]
     and e.spawn_stats.get("recovery_backout") == 1)
show(f"recovery time charged: both carry plannings + back-out planning ({e._last_deposit['plan_s']:.2f} s), back-out motion "
     f"({e._last_deposit['retreat_s']} s)", np.isclose(e._last_deposit["plan_s"], 0.25) and e._last_deposit["retreat_s"] == 0.8)
calls.clear(); carry_ok[:] = [False]; bad.update({3, 4, 5, 6})
e._after_pick()
show("no valid back-out at any distance -> no retry, counted recovery_failed (env-v4 behaviour)",
     [c[0] for c in calls] == ["carry", "plan", "plan"] and not e._last_deposit["ok"]
     and e.spawn_stats.get("recovery_failed") == 1)
bad.clear()

# partial retrace of the approach path (2026-10-23): stuck arms were self-collisions in folded
# postures, which only undoing the approach's joint motion unfolds
DEP = np.zeros(6)
APP = [[0.1 * k] * 6 for k in range(11)]               # approach: deposit (k=0) -> fruit (k=10)
APP_T = [0.5 * k for k in range(11)]
e._deposit_joints = DEP
e.RETRACE_MARGIN, e.RETRACE_MAX_JUMP = 2, 1.0
folded = {10, 9, 8}                                    # last waypoints in self-collision
def valid_wp(qs):
    k = int(round(qs[0] / 0.1)); return k not in folded
executed = []
def exec_path(points, t):
    executed.append((points, t)); e._joint_positions = list(points[-1]); calls.append(("retrace",)); return True
e._goal_config_valid, e._execute_joint_path = valid_wp, exec_path
e._settle = lambda sec: None
e._moveit_joint_state = lambda: np.asarray(e._joint_positions, dtype=float)
e._approach_path = (APP, APP_T)
e._joint_positions = APP[10]
calls.clear(); carry_ok[:] = [False, True]
e._after_pick()
pts, tt = executed[-1]
show(f"failed carry -> PARTIAL retrace back to the first 2 clear waypoints (to k=6), then a normal carry ({[c[0] for c in calls]})",
     [c[0] for c in calls] == ["carry", "retrace", "carry"] and np.allclose(pts[-1], APP[6])
     and e._last_deposit["ok"] and e.spawn_stats.get("recovery_retrace") == 1)
show(f"the retrace starts at the current state and reuses the approach's timing reversed (times {np.round(tt, 2).tolist()})",
     np.allclose(pts[0], APP[10]) and np.allclose(np.diff(tt)[1:], 0.5))
show(f"retrace motion charged as retreat time (approach speed) ({e._last_deposit['retreat_s']} s)",
     np.isclose(e._last_deposit["retreat_s"], tt[-1]))
calls.clear(); executed.clear(); carry_ok[:] = [False, False]; e._joint_positions = APP[10]
e._after_pick()
show(f"carry fails again -> FULL retrace to the approach start = deposit pose: carry done by the retrace ({[c[0] for c in calls]})",
     [c[0] for c in calls] == ["carry", "retrace", "carry", "retrace"] and np.allclose(e._joint_positions, DEP)
     and e._last_deposit["ok"] and e._last_deposit["traj_s"] == 0.0 and e.spawn_stats.get("recovery_full_retrace") == 1)
calls.clear(); executed.clear(); carry_ok[:] = [False, True]; folded = set(range(11)) - {0}
e._joint_positions = APP[10]
e._after_pick()
show("no clear waypoint before the start -> the partial retrace goes all the way back (= carry)",
     [c[0] for c in calls] == ["carry", "retrace"] and np.allclose(e._joint_positions, DEP) and e._last_deposit["ok"])
folded = {10, 9, 8}
tries = []
def exec_reject_once(points, t):
    tries.append(points[0]); 
    if len(tries) == 1:
        return False                                   # "start point deviates" -> CONTROL_FAILED
    e._joint_positions = list(points[-1]); calls.append(("retrace",)); return True
e._execute_joint_path = exec_reject_once
calls.clear(); carry_ok[:] = [False, True]; e._joint_positions = APP[10]
e._after_pick()
show("a retrace rejected once (start deviation) is retried from the refreshed state and then succeeds",
     len(tries) == 2 and [c[0] for c in calls] == ["carry", "retrace", "carry"] and e._last_deposit["ok"])
src3 = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_env.py').read()
show("the retrace settles first and starts at MoveIt's own current state (/get_planning_scene ROBOT_STATE)",
     "self._settle(self.EXEC_SETTLE_S)" in src3 and "PlanningSceneComponents.ROBOT_STATE" in src3)
e._execute_joint_path = exec_path
calls.clear(); carry_ok[:] = [False]; e._joint_positions = [x + 0.5 for x in APP[10]]   # 3 rad away
e._after_pick()
show("arm far from its approach path (carry aborted part-way) -> no retrace, back-out fallback instead",
     [c[0] for c in calls] == ["carry", "plan", "exec", "carry"])
e._approach_path = None; e._goal_config_valid = valid
calls.clear(); carry_ok[:] = [False]; e.RECOVERY_DISTS = ()
e._after_pick()
show("RETREAT_DIST = 0 and RECOVERY_DISTS = (): carry only (env-v4 behaviour)", [c[0] for c in calls] == ["carry"])

# masks and census are the env-v4 ones (no corridor extension any more)
c = object.__new__(CFE)
c.orange_position, c.TWO_STAGE, c.CORRIDOR_SKIP_OWN_BRANCHES, c.target_idx = fruit, False, False, None
c.primary_branches, c.trunk = [], None
flange = fruit - np.array([0, 0.204, 0])
yb = flange[1] - (c.WRIST_RADIUS + c.FEEDER_RADIUS + 0.02)
c.branches = [dict(name="lat", base=np.array([0.1, yb, 0.8]), tip=np.array([0.5, yb, 0.8]))]
c.RETREAT_DIST = 0.06
show("corridor ignores RETREAT_DIST (a lateral just behind the flange does not mask the pose)",
     c._corridor_clear(flange, include_fruit=False))
c.APPROACH_FRAME, c.APPROACH_ROLL, c.GRIPPER_LEN, c.GRASP_INSET, c.N_POSES, c.WOOD_MARGIN = \
    "world", "fingers_horizontal", 0.144, 0.02, 12, 0.01
show(f"census signature is the env-v4 one ({c._census_signature()})", c._census_signature().endswith("|wood0.01"))

src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_perception_env.py').read()
show("perception env checks retreat + carry paths for contacts with undetected fruit",
     '(getattr(self, "_last_cart_path", None) or [])' in src)
src2 = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_orange_approach_env.py').read()
show("each approach records its orientation for the retreat", "self._last_approach_quat = (qx, qy, qz, qw)" in src2)
show("each successful approach records its joint path and waypoint times for the retrace (reset per approach)",
     'self._approach_path = (self._last_exec.get("path"), self._last_exec.get("path_t"))' in src2
     and "self._approach_path = None" in src2 and 'self._last_exec["path_t"]' in src2)
print("\nALL CHECKS PASSED")
