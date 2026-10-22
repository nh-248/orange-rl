"""Offline check of the post-grasp retreat (2026-10-20, results ledger R25): after a pick the
gripper backs straight out along the approach line by RETREAT_DIST, without collision checking,
before the carry is planned; its time is charged; a failed retreat still lets the carry run;
RETREAT_DIST = 0 changes nothing; the perception env also checks the retreat path for contacts."""
import sys, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

show("default OFF until env-v5 (v7i and v7 both train in env-v4)", CFE.RETREAT_DIST == 0.0)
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
def cart(xyz, quat, vel, avoid_collisions=True):
    calls.append(("cart", np.asarray(xyz), quat, avoid_collisions)); return True, 0.05, 0.8
def joints(j, vel=1.0):
    calls.append(("carry",)); return True, 0.1, 3.0
e._cartesian_move, e._move_to_joints = cart, joints

e.RETREAT_DIST = 0.06
e._after_pick()
show(f"retreat runs BEFORE the carry ({[c[0] for c in calls]})", [c[0] for c in calls] == ["cart", "carry"])
show(f"retreat target = gripper - 6 cm along the approach line: {np.round(calls[0][1], 3)} (approach was +y)",
     np.allclose(calls[0][1], tool - np.array([0, 0.06, 0]), atol=1e-6))
show("same orientation, and executed without collision checking (it starts where MoveIt would refuse)",
     calls[0][2] == q and calls[0][3] is False)
show(f"its time is charged in the carry record (retreat_s {e._last_deposit['retreat_s']}) and counted",
     e._last_deposit["retreat_s"] == 0.8 and e.spawn_stats.get("retreat_ok") == 1)
e.REAL_TRAJ_SCALE, e.REAL_VEL_SCALE, e.T_DECISION, e.T_GRASP_RELEASE = 1.0, 1.0, 0.0, 0.0
e._last_exec = None
dt_with = e._primitive_dt(True)
show(f"_primitive_dt includes it ({dt_with:.2f} s = planning 0.1 + retreat planning 0.05 + carry 3.0 + retreat 0.8)", np.isclose(dt_with, 3.95))

calls.clear(); e._cartesian_move = lambda *a, **k: (calls.append(("cart",)), (False, 0.05, 0.0))[1]
e._after_pick()
show("a failed retreat still lets the carry run, and charges no retreat time",
     [c[0] for c in calls] == ["cart", "carry"] and e._last_deposit["retreat_s"] == 0.0
     and e.spawn_stats.get("retreat_failed") == 1)

calls.clear(); e._cartesian_move = cart; e.RETREAT_DIST = 0.0
e._after_pick()
show("RETREAT_DIST = 0: no retreat, carry only (env-v4 behaviour)", [c[0] for c in calls] == ["carry"])

# corridor covers the retreat (2026-10-22): a lateral just behind the flange, on the approach line
c = object.__new__(CFE)
c.orange_position, c.TWO_STAGE, c.CORRIDOR_SKIP_OWN_BRANCHES, c.target_idx = fruit, False, False, None
c.primary_branches, c.trunk = [], None
flange = fruit - np.array([0, 0.204, 0])                    # flange 20.4 cm back along -y
behind = c.WRIST_RADIUS + c.FEEDER_RADIUS + 0.02           # just outside the env-v4 corridor
yb = flange[1] - behind
c.branches = [dict(name="lat", base=np.array([0.1, yb, 0.8]), tip=np.array([0.5, yb, 0.8]))]
c.RETREAT_DIST = 0.0
show("RETREAT_DIST = 0: corridor unchanged (lateral 2 cm beyond the clearance behind the flange is clear)",
     c._corridor_clear(flange, include_fruit=False))
c.RETREAT_DIST = 0.06
show("RETREAT_DIST = 0.06: the same lateral now blocks the pose (the retreat would pass it unchecked)",
     not c._corridor_clear(flange, include_fruit=False))
c.branches = [dict(name="lat", base=np.array([0.1, flange[1] - 0.06 - behind, 0.8]),
                   tip=np.array([0.5, flange[1] - 0.06 - behind, 0.8]))]
show("a lateral beyond the retreat end + clearance stays clear", c._corridor_clear(flange, include_fruit=False))
c.APPROACH_FRAME, c.APPROACH_ROLL, c.GRIPPER_LEN, c.GRASP_INSET, c.N_POSES, c.WOOD_MARGIN = \
    "world", "fingers_horizontal", 0.144, 0.02, 12, 0.01
c.RETREAT_DIST = 0.0
sig0 = c._census_signature()
c.RETREAT_DIST = 0.06
show(f"census signature unchanged at 0 ({sig0}), '|ret0.06' added in env-v5",
     sig0.endswith("|wood0.01") and c._census_signature() == sig0 + "|ret0.06")

src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_perception_env.py').read()
show("perception env checks retreat + carry paths for contacts with undetected fruit",
     '(getattr(self, "_last_cart_path", None) or [])' in src)
src2 = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_orange_approach_env.py').read()
show("each approach records its orientation for the retreat", "self._last_approach_quat = (qx, qy, qz, qw)" in src2)
print("\nALL CHECKS PASSED")
