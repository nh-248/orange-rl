"""Offline check of the 2026-10-11 changes: (a) CLOSEST IK GOAL -- full-turn normalisation +
closest-of-N sampling for the approach goal; (b) the corridor now counts the target's OWN
scaffold and lateral. Real env code; MoveIt stubbed."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import types
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

P = lambda *v: np.array(v, dtype=np.float32)
TWO_PI = 2 * np.pi

def ur5e_fk(q):
    d = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]; a = [0, -0.425, -0.3922, 0, 0, 0]
    al = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
    T = np.eye(4)
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(al[i]), np.sin(al[i])
        T = T @ np.array([[ct, -st * ca, st * sa, a[i] * ct], [st, ct * ca, -ct * sa, a[i] * st],
                          [0, sa, ca, d[i]], [0, 0, 0, 1]])
    return T

e = object.__new__(ClusterFullTreeEnv)
e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
    info=lambda m: None, warn=lambda m: None, error=lambda m: None))
DEP = np.array(e.DEPOSIT_JOINTS)
e._joint_positions = DEP.astype(np.float32)

# ── (a) full-turn normalisation ──
# the current posture with wrist 1 and wrist 3 reported one full turn away
wrapped = DEP + np.array([0.0, 0.0, 0.0, TWO_PI, 0.0, TWO_PI])
near = e._nearest_equivalent(wrapped, DEP)
show(f"full-turn shift: {np.round(wrapped, 2)} -> {np.round(near, 2)}; distance to the "
     f"current posture {np.abs(wrapped - DEP).sum():.1f} -> {np.abs(near - DEP).sum():.1f} rad",
     np.allclose(near, DEP) and np.abs(wrapped - DEP).sum() > 12)
show("...it is the SAME physical posture (UR5e forward kinematics identical)",
     np.allclose(ur5e_fk(wrapped), ur5e_fk(near), atol=1e-9))
# live IK answer of 2026-10-07 (reach-around reported with pan and wrist 1 a turn away)
live = np.array([3.75, -1.49, -1.75, 4.81, 1.57, -0.96])
near = e._nearest_equivalent(live, DEP)
show(f"live reach-around answer: {np.abs(live - DEP).sum():.1f} -> {np.abs(near - DEP).sum():.1f} rad "
     f"(pan {live[0]:.2f} -> {near[0]:.2f}, wrist 1 {live[3]:.2f} -> {near[3]:.2f}); still far -> "
     f"needs the sampling too", np.abs(near - DEP).sum() < np.abs(live - DEP).sum() - 6
     and np.allclose(ur5e_fk(live), ur5e_fk(near), atol=1e-9))
show("...every joint differs by exactly 0 or one full turn, and stays within its limits",
     np.allclose(np.round((near - live) / TWO_PI), (near - live) / TWO_PI)
     and np.all(np.abs(near) <= e.JOINT_LIMITS + 1e-6))
# a wrist-FLIPPED posture (live IK, 10-07) is a different posture: no shift brings it close
flipped = np.array([0.0369, -1.1778, 1.1918, -4.7264, -4.7124, -4.6755])
show(f"a wrist-flipped posture stays ~pi away in three joints ({np.abs(e._nearest_equivalent(flipped, DEP) - DEP).sum():.1f} rad): "
     f"the shift never pretends two different postures are the same",
     np.abs(e._nearest_equivalent(flipped, DEP) - DEP).sum() > 9)
q = np.array([0.0, -1.5, -3.0, -1.5, -1.5, 0.0]); ref = np.array([0.0, -1.5, 3.0, -1.5, -1.5, 0.0])
show("the elbow is never shifted past +-pi (its limit), even if that would be closer",
     e._nearest_equivalent(q, ref)[2] == -3.0)
q = np.array([6.0, 0, 0, 0, 0, 0.0]); ref = np.array([6.2, 0, 0, 0, 0, 0.0])
show("a joint already closest is left alone; no shift beyond +-2 pi",
     np.allclose(e._nearest_equivalent(q, ref), q)
     and abs(e._nearest_equivalent(np.array([-6.0, 0, 0, 0, 0, 0.0]), ref)[0]) <= TWO_PI)

# ── (a) closest-of-N sampling ──
FAR1 = [-2.53, 4.32, -1.19, -4.70, -1.57, -4.11]          # reach-around (live IK, 10-07)
FAR2 = [3.0, -0.3, -2.4, 2.9, 1.2, 2.5]
NEAR = (DEP + np.array([0.3, 0.2, -0.3, 0.2, 0.1, 0.2])).tolist()
calls = []
def ik_seq(seq):
    it = iter(seq)
    def f(pose, qx, qy, qz, qw, timeout_sec=1.0, log_debug=True, seed_joints=None):
        calls.append((timeout_sec, log_debug))
        return next(it, None)
    return f
pose, quat = P(0.3, 0.4, 0.6), (0.0, 0.0, 0.0, 1.0)

calls.clear(); e._solve_ik_seeded = ik_seq([NEAR])
sol = e._solve_approach_ik(pose, *quat)
show(f"first IK answer already near -> ONE call, no extra cost (calls {len(calls)})",
     len(calls) == 1 and np.allclose(sol, NEAR) and e._last_ik["calls"] == 1)

calls.clear(); e._solve_ik_seeded = ik_seq([FAR1, FAR2, None, NEAR, FAR1])
sol = e._solve_approach_ik(pose, *quat)
show(f"far, far, no-solution, near -> keeps the near one and stops (calls {len(calls)}, "
     f"single call would have given {e._last_ik['first_dist']:.1f} rad, used "
     f"{e._last_ik['best_dist']:.1f} rad)", len(calls) == 4 and np.allclose(sol, NEAR)
     and e._last_ik["first_dist"] > 10 and e._last_ik["best_dist"] < e.IK_GOAL_NEAR
     and e._last_ik["solutions"] == 3)
show("extra IK calls use a short timeout and no debug logging",
     calls[0] == (0.6, True) and all(c == (0.1, False) for c in calls[1:]))

calls.clear(); e._solve_ik_seeded = ik_seq([FAR1] * 50)
sol = e._solve_approach_ik(pose, *quat)
show(f"only far answers -> at most IK_GOAL_SAMPLES = {e.IK_GOAL_SAMPLES} calls, returns the "
     f"closest equivalent (calls {len(calls)})", len(calls) == e.IK_GOAL_SAMPLES
     and np.allclose(sol, e._nearest_equivalent(FAR1, DEP)))

calls.clear(); e._solve_ik_seeded = ik_seq([None, NEAR])
show("first IK call finds nothing -> no goal, no further calls (as before)",
     e._solve_approach_ik(pose, *quat) is None and len(calls) == 1 and e._last_ik is None)

calls.clear(); e.IK_GOAL_BUDGET_S = 0.0; e._solve_ik_seeded = ik_seq([FAR1, NEAR])
sol = e._solve_approach_ik(pose, *quat)
show("time budget spent -> stops sampling, still returns the first (shifted) answer",
     len(calls) == 1 and np.allclose(sol, e._nearest_equivalent(FAR1, DEP)))
del e.IK_GOAL_BUDGET_S

# ── (b) corridor counts the target's OWN lateral and scaffold ──
e.TWO_STAGE = False
e.trunk, e.primary_branches = None, []
fruit = P(0.0, 0.55, 0.60)
e.oranges = [dict(name="T", pos=fruit, picked=False, resolved=False,
                  parent_primary="S1", parent_feeder="L1")]
e.target_idx, e.orange_position = 0, fruit
e._current_orange = lambda: e.oranges[0]
# own lateral runs along x, 7 cm above the fruit centre (fruit hangs below it)
e.branches = [dict(name="L1", base=P(-0.15, 0.55, 0.67), tip=P(0.15, 0.55, 0.67))]
level = P(0.0, 0.35, 0.60)            # flange level with the fruit, robot side
above = P(0.0, 0.40, 0.75)            # flange above the lateral, coming down through it
show("own lateral: a LEVEL approach under it stays clear",
     e._corridor_clear(level, include_fruit=False))
show("own lateral: an approach from ABOVE that crosses it is now rejected",
     not e._corridor_clear(above, include_fruit=False))
e.CORRIDOR_SKIP_OWN_BRANCHES = True
show("...and was accepted under the old rule (CORRIDOR_SKIP_OWN_BRANCHES = True)",
     e._corridor_clear(above, include_fruit=False))
del e.CORRIDOR_SKIP_OWN_BRANCHES
# own scaffold crossing the corridor
e.branches = []
e.primary_branches = [dict(name="S1", pos=P(0.0, 0.45, 0.60), axis=P(1.0, 0.0, 0.0), length=0.4)]
show("own scaffold across the corridor: rejected now",
     not e._corridor_clear(level, include_fruit=False))
e.CORRIDOR_SKIP_OWN_BRANCHES = True
show("...accepted under the old rule", e._corridor_clear(level, include_fruit=False))
del e.CORRIDOR_SKIP_OWN_BRANCHES
e.primary_branches = [dict(name="S1", pos=P(0.0, 0.72, 0.75), axis=P(1.0, 0.0, 0.0), length=0.4)]
show("own scaffold 17 cm behind and above the fruit (typical): approach still clear",
     e._corridor_clear(level, include_fruit=False))
print("\nALL CHECKS PASSED")
