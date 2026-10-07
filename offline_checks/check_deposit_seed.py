"""Offline check of the deposit-IK seeding fix (2026-10-07). Bug: the deposit pose was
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

# 1. deposit IK is seeded from HOME even though the record is still all-zeros
e._deposit_joints = None
e._solve_deposit_joints()
show(f"deposit IK seeded from HOME, not the stale zero record (seed {seeds_used[-1]})",
     np.allclose(seeds_used[-1], e.HOME_JOINTS))
show(f"-> the normal configuration is kept: {np.round(e._deposit_joints, 2)}",
     np.allclose(e._deposit_joints, HOME_SOL) and e.DEPOSIT_ENABLED
     and any(l[0] == "info" and "deposit configuration" in l[1] for l in logs))

# 2. the reach-around solution is refused loudly (it is what the bug produced)
e._solve_ik_seeded = lambda *a, **k: list(ZERO_SOL)
e._deposit_joints, e.DEPOSIT_ENABLED = None, True
e._solve_deposit_joints()
show("a reach-around deposit solution is rejected: deposit DISABLED + error logged "
     "(instead of silently rejecting every tree)",
     e._deposit_joints is None and e.DEPOSIT_ENABLED is False
     and any(l[0] == "error" and "unusable" in l[1] for l in logs))
e.DEPOSIT_ENABLED = True
e._solve_ik_seeded = fake_ik

# 3. an in-collision deposit configuration is refused too
e._goal_config_valid = lambda q: False
e._deposit_joints = None
e._solve_deposit_joints()
show("a deposit configuration in collision is rejected", e._deposit_joints is None
     and e.DEPOSIT_ENABLED is False)
e.DEPOSIT_ENABLED, e._goal_config_valid = True, (lambda q: True)

# 4. census: first IK seed is HOME, second the deposit configuration
e._deposit_joints = np.array(HOME_SOL)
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
     and np.allclose(census_seeds[1], HOME_SOL) and all(s is not None for s in census_seeds))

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
