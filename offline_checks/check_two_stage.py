"""Offline check of the two-stage approach (stand-off pose + straight Cartesian move):
geometry (stand-off point, workspace, corridor), execution control flow and timing, the
retreat before the carry to the basket, and the high-level time model. Real env code;
only MoveIt/Gazebo calls are stubbed."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv

P = lambda *v: np.array(v, dtype=np.float32)

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

e = object.__new__(ClusterFullTreeHierEnv)
e.oranges = [dict(name="T", pos=P(0.0, 0.55, 0.60), picked=False, resolved=False,
                  parent_primary=None, parent_feeder=None)]
e.target_idx, e.orange_position = 0, e.oranges[0]["pos"]
e.trunk, e.primary_branches, e.branches = None, [], []
e.TWO_STAGE = True

# 1. stand-off point: 0.15 m further from the fruit, on the same line
pre = P(0.0, 0.35, 0.60)                         # pre-grasp flange 0.20 m in front of the fruit
st = e._standoff_point(pre)
show(f"stand-off = pre-grasp moved 0.15 m back along the approach line (got {np.round(st, 3)})",
     np.allclose(st, [0.0, 0.20, 0.60], atol=1e-6))

# 2. workspace: the stand-off must be reachable too
show("approach from the robot side: pre-grasp + stand-off in reach -> accepted",
     e._pose_in_workspace(pre))
e.orange_position = P(0.0, 0.45, 0.50)           # a nearer fruit, approached from BEHIND:
far_pre = P(0.0, 0.65, 0.50)                     # pre-grasp 0.73 m from the shoulder (in reach)
show("approach from behind: pre-grasp in reach but its stand-off is not -> rejected "
     f"(pre {np.linalg.norm(far_pre - e.SHOULDER_POS):.2f} m, stand-off "
     f"{np.linalg.norm(e._standoff_point(far_pre) - e.SHOULDER_POS):.2f} m from the shoulder)",
     not e._pose_in_workspace(far_pre))
e.TWO_STAGE = False
show("...the same approach is accepted with the single-stage approach", e._pose_in_workspace(far_pre))
e.TWO_STAGE = True
e.orange_position = e.oranges[0]["pos"]

# 3. corridor starts at the stand-off: a branch between stand-off and pre-grasp blocks it
e.branches = [dict(name="L1", base=P(-0.2, 0.28, 0.60), tip=P(0.2, 0.28, 0.60))]
show("branch between stand-off and pre-grasp blocks the two-stage corridor",
     not e._corridor_clear(pre, include_fruit=False))
e.TWO_STAGE = False; _ret, e.RETREAT_DIST = e.RETREAT_DIST, 0.0   # env-v5 retreat extension tested in check_retreat
show("...but not the single-stage corridor (which starts at the pre-grasp)",
     e._corridor_clear(pre, include_fruit=False))
e.RETREAT_DIST = _ret
e.TWO_STAGE = True
e.branches = []

# 4. execution control flow + timing (MoveIt stubbed)
calls = []
e._get_approach_orientation = lambda pose: (0.0, 0.0, 0.0, 1.0)
e._solve_ik_seeded = lambda pose, *q, **k: np.zeros(6)
e._goal_config_valid = lambda sol: True
def move_to(j, vel=1.0):
    calls.append(("plan", vel)); return True, 0.8, 3.0
e._move_to_joints = move_to
cart = {"ok": True}
def cart_move(xyz, quat, vel):
    calls.append(("cart", np.asarray(xyz, dtype=float))); return cart["ok"], 0.1, 1.0
e._cartesian_move = cart_move
ok, coll = e._execute_approach(pre)
show(f"success: free-space plan to the stand-off, then Cartesian into the pre-grasp "
     f"(calls {calls})", ok and calls[0][0] == "plan" and calls[1][0] == "cart" and np.allclose(calls[1][1], [0.0, 0.35, 0.6]))
show(f"timing: plan 0.8 + 0.1 s, executed motion 3.0 + 1.0 s (got {e._last_exec})",
     abs(e._last_exec["plan_s"] - 0.9) < 1e-9 and abs(e._last_exec["exec_s"] - 4.0) < 1e-9)
cart["ok"] = False
ok, _ = e._execute_approach(pre)
show(f"Cartesian fails: attempt fails, but the stand-off move still counts as executed "
     f"motion (exec_s {e._last_exec['exec_s']})", not ok and abs(e._last_exec["exec_s"] - 3.0) < 1e-9)
e._solve_ik_seeded = lambda pose, *q, **k: None
ok, _ = e._execute_approach(pre)
show("stand-off IK fails: plan failure, nothing planned or executed",
     not ok and not e._last_exec["planned"] and e._last_exec["exec_s"] == 0.0)
e._solve_ik_seeded = lambda pose, *q, **k: np.zeros(6)

# 5. retreat before the carry to the basket
cart["ok"], calls[:] = True, []
e._execute_approach(pre)                         # sets the stand-off to retreat to
e.DEPOSIT_ENABLED, e._deposit_joints = True, np.full(6, 0.7)
calls[:] = []
e._after_pick()
show(f"after the pick: Cartesian retreat to the stand-off, then plan to the basket (calls {calls})",
     calls[0][0] == "cart" and np.allclose(calls[0][1], [0.0, 0.2, 0.6]) and calls[1][0] == "plan")
show(f"deposit timing includes the retreat (got {e._last_deposit})",
     abs(e._last_deposit["retreat_s"] - 1.0) < 1e-9 and abs(e._last_deposit["plan_s"] - 0.9) < 1e-9)

# 6. high-level time model
e._last_exec = {"planned": True, "plan_s": 0.9, "traj_s": 4.0, "exec_s": 4.0}
dt = e._primitive_dt(picked=True)
exp = (e.T_DECISION + 0.9 + 4.0 * e.REAL_TRAJ_SCALE
       + 0.9 + 3.0 * e.DEPOSIT_VEL / e.REAL_VEL_SCALE + 1.0 * e.REAL_TRAJ_SCALE + e.T_GRASP_RELEASE)
show(f"picked step dt = decision + plans + motion x5 + carry x10 + retreat x5 + grasp = {exp:.1f} s "
     f"(got {dt:.1f})", abs(dt - exp) < 1e-9)
e._last_exec = {"planned": True, "plan_s": 0.9, "traj_s": 3.0, "exec_s": 3.0}
dt = e._primitive_dt(picked=False)
show(f"failed step still pays for the executed stand-off move: {e.T_DECISION + 0.9 + 15.0:.1f} s "
     f"(got {dt:.1f})", abs(dt - (e.T_DECISION + 0.9 + 3.0 * e.REAL_TRAJ_SCALE)) < 1e-9)
print("\nALL CHECKS PASSED")
