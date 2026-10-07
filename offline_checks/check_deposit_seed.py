"""Offline check of the deposit-configuration fix (2026-10-07; final form: FIXED DEPOSIT_JOINTS). Bug: the deposit pose was
solved once per process, seeded from the joint RECORD, which right after start-up can still
be the initial zeros (homing never processed joint states). MoveIt then returned a
reach-around solution (pan -2.53, lift 4.32) that blocked every tree and failed every carry,
so v2 seed 0 trained on flat-cluster fallbacks. Real env code; MoveIt stubbed with the two
solutions actually returned by the live /compute_ik on 2026-10-07."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import types
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

HOME_SOL = [0.04, -1.18, 1.19, 1.56, 1.57, 1.61]        # live IK, seeded from home
ZERO_SOL = [-2.53, 4.32, -1.19, -4.70, -1.57, -4.11]    # live IK, seeded from all-zeros
logs = []
e = object.__new__(ClusterFullTreeEnv)
e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
    info=lambda m: logs.append(("info", m)), warn=lambda m: logs.append(("warn", m)),
    error=lambda m: logs.append(("error", m))))
e._joint_positions = np.zeros(6, dtype=np.float32)       # stale record right after start-up
e.DEPOSIT_ENABLED = True
seeds_used = []
def fake_ik(pose, *q, seed_joints=None, **k):
    seed = e._joint_positions if seed_joints is None else seed_joints
    seeds_used.append(np.asarray(seed, dtype=float))
    return list(HOME_SOL if np.allclose(seed, e.HOME_JOINTS, atol=0.05) else ZERO_SOL)
e._solve_ik_seeded = fake_ik
e._goal_config_valid = lambda q: True

# 1. deposit = the FIXED DEPOSIT_JOINTS; IK is not used at all (it returned the reach-around
#    for 10 of 12 calls even seeded from home)
ik_calls = []
e._solve_ik_seeded = lambda *a, **k: (ik_calls.append(1), list(ZERO_SOL))[1]
e._deposit_joints = None
e._solve_deposit_joints()
show(f"deposit configuration = fixed DEPOSIT_JOINTS, no IK call (got {np.round(e._deposit_joints, 3)}, "
     f"IK calls {len(ik_calls)})", np.allclose(e._deposit_joints, e.DEPOSIT_JOINTS)
     and not ik_calls and e.DEPOSIT_ENABLED
     and any(l[0] == "info" and "deposit configuration" in l[1] for l in logs))

# 1b. independent check of the six numbers: UR5e DH forward kinematics (base_link = DH base
#     rotated 180 deg about z) must put tool0 at DEPOSIT_TOOL0, pointing straight down
def ur5e_fk(q):
    d = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]; a = [0, -0.425, -0.3922, 0, 0, 0]
    al = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
    T = np.eye(4)
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(al[i]), np.sin(al[i])
        T = T @ np.array([[ct, -st * ca, st * sa, a[i] * ct], [st, ct * ca, -ct * sa, a[i] * st],
                          [0, sa, ca, d[i]], [0, 0, 0, 1]])
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ T
T = ur5e_fk(e.DEPOSIT_JOINTS)
show(f"DH forward kinematics of DEPOSIT_JOINTS: tool0 at {np.round(T[:3, 3], 4)} = DEPOSIT_TOOL0 "
     f"{e.DEPOSIT_TOOL0}, tool z pointing down", np.allclose(T[:3, 3], e.DEPOSIT_TOOL0, atol=2e-3)
     and np.allclose(T[:3, 2], [0, 0, -1], atol=1e-2))

# 2. a reach-around configuration is refused loudly (what the bug produced)
saved = e.DEPOSIT_JOINTS
e.DEPOSIT_JOINTS = np.array(ZERO_SOL)
e._deposit_joints, e.DEPOSIT_ENABLED = None, True
e._solve_deposit_joints()
show("a reach-around deposit configuration is rejected: deposit DISABLED + error logged "
     "(instead of silently rejecting every tree)",
     e._deposit_joints is None and e.DEPOSIT_ENABLED is False
     and any(l[0] == "error" and "unusable" in l[1] for l in logs))
e.DEPOSIT_JOINTS, e.DEPOSIT_ENABLED = saved, True

# 3. an in-collision deposit configuration is refused too
e._goal_config_valid = lambda q: False
e._deposit_joints = None
e._solve_deposit_joints()
show("a deposit configuration in collision is rejected", e._deposit_joints is None
     and e.DEPOSIT_ENABLED is False)
e.DEPOSIT_ENABLED, e._goal_config_valid = True, (lambda q: True)
e._solve_ik_seeded = fake_ik

# 4. census: first IK seed is HOME, second the deposit configuration
e._deposit_joints = np.array(e.DEPOSIT_JOINTS)
e.N_POSES = 12
e._get_candidate_pose = lambda k: np.array([0.3, 0.5, 0.6], np.float32)
e._pose_in_workspace = lambda p: True
e._get_approach_orientation = lambda p: (0.0, 0.0, 0.0, 1.0)
census_seeds = []
def census_ik(pose, *q, seed_joints=None, **k):
    census_seeds.append(None if seed_joints is None else np.asarray(seed_joints, float))
    return None                                         # force both seeds to be tried
e._solve_ik_seeded = census_ik
e._census_ik_mask()
show("census seeds: HOME first, deposit second (never the joint record)",
     census_seeds[0] is not None and np.allclose(census_seeds[0], e.HOME_JOINTS)
     and np.allclose(census_seeds[1], e.DEPOSIT_JOINTS) and all(s is not None for s in census_seeds))

# 5. homing now processes joint states until the record is at home
ClusterOrangeApproachEnv._hard_reset_to_home = lambda self: None     # publish + sleep stub
e._joint_positions = np.zeros(6, dtype=np.float32)
calls = {"n": 0}
def spin():
    calls["n"] += 1
    if calls["n"] == 3:                                  # joint state arrives on the 3rd spin
        e._joint_positions = e.HOME_JOINTS.astype(np.float32).copy()
e._spin_once = spin
e._hard_reset_to_home()
show(f"after homing the record is at home (spun {calls['n']}x until the joint state arrived)",
     np.allclose(e._joint_positions, e.HOME_JOINTS, atol=0.02) and calls["n"] == 3)

# 6. both solve sites use the helper (no direct deposit IK left)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_env.py').read()
show("both deposit solve sites (reset + spawn) call _solve_deposit_joints",
     src.count("self._solve_deposit_joints()") == 2
     and "self._deposit_joints = self._solve_ik_seeded(" not in src)
print("\nALL CHECKS PASSED")
