"""Offline checks for planner_benchmark.py's pure helpers (no ROS/MoveIt needed)."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl.planner_benchmark import (dense_path, path_length, quat_z_axis, clearance,
                                         arm_capsules, summarize, seg_seg_dist)

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

# dense path: no joint moves more than `step` between consecutive states, endpoints kept
wps = [[0, 0, 0, 0, 0, 0], [0.5, -0.2, 0, 0, 0, 0], [0.5, -0.2, 1.0, 0, 0, 0]]
d = dense_path(wps, 0.05)
steps = np.max(np.abs(np.diff(np.asarray(d), axis=0)), axis=1)
show(f"dense_path: max joint step {steps.max():.3f} <= 0.05 rad, endpoints kept ({len(d)} states)",
     steps.max() <= 0.05 + 1e-9 and np.allclose(d[0], wps[0]) and np.allclose(d[-1], wps[-1]))
show("path_length = 0.5385 + 1.0", abs(path_length(wps) - (np.hypot(0.5, 0.2) + 1.0)) < 1e-9)

# gripper axis from quaternion
show("identity quaternion -> tool z = +z", np.allclose(quat_z_axis(0, 0, 0, 1), [0, 0, 1]))
show("180 deg about x -> tool z = -z (pointing down)", np.allclose(quat_z_axis(1, 0, 0, 0), [0, 0, -1]))

# clearance: a vertical capsule r=0.05 at x=0 vs a vertical branch r=0.01 at x=0.20 -> 0.14 m
cap = [(np.array([0, 0, 0.]), np.array([0, 0, 1.]), 0.05)]
wood = [(np.array([0.2, 0, 0.]), np.array([0.2, 0, 1.]), 0.01)]
show(f"clearance to branch = 0.20 - 0.05 - 0.01 = 0.14 (got {clearance(cap, wood, []):.3f})",
     abs(clearance(cap, wood, []) - 0.14) < 1e-6)
fruit = [(np.array([0.1, 0, 0.5]), 0.04)]
show(f"clearance to fruit = 0.10 - 0.05 - 0.04 = 0.01 (got {clearance(cap, wood, fruit):.3f})",
     abs(clearance(cap, wood, fruit) - 0.01) < 1e-6)
show("penetration reads negative", clearance(cap, [(np.array([0.03, 0, 0.]), np.array([0.03, 0, 1.]), 0.01)], []) < 0)
links = [np.array([0.1 * k, 0, 0.5]) for k in range(6)]          # frames along x
quats = [(0, 0, 0, 1)] * 5 + [(1, 0, 0, 0)]                       # link z = +z; tool z = -z
caps = arm_capsules(links, quats, 0.144)
show("arm_capsules: 8 capsules (upper arm, 2 knuckles, forearm, wrist chain, gripper)",
     len(caps) == 8)
show("upper-arm tube offset 0.138 m along the upper-arm z (real UR5e geometry)",
     np.allclose(caps[0][0], links[0] + [0, 0, 0.138]) and np.allclose(caps[0][1], links[1] + [0, 0, 0.138]))
show("gripper capsule points down 0.144 m from tool0",
     np.allclose(caps[-1][1], links[-1] + [0, 0, -0.144]))

# ranking: A fast but collides (ineligible), C low clearance (ineligible), B clean -> top
def rows(pl, n, ok, plan, traj, coll, clr):
    return [dict(planner=pl, time_limit=4.0, tree=0, problem=k, success=k < ok,
                 error_code=1 if k < ok else 99999, plan_s=plan, traj_real_s=traj,
                 path_len=1.0, collides=coll, clearance=clr) for k in range(n)]
R = rows("A", 10, 10, 0.5, 10.0, True, 0.05) + rows("B", 10, 8, 1.0, 12.0, False, 0.04) + \
    rows("C", 10, 10, 0.4, 9.0, False, 0.002)
s = summarize(R, min_clearance=0.01, gate_clearance=True)
show(f"ranking (clearance gated): B recommended (E = 1.0/0.8 + 12 = 13.25 s); A, C ineligible "
     f"(got {[(x['planner'], x['eligible'], round(x['expected_s'], 2)) for x in s]})",
     s[0]["planner"] == "B" and s[0]["eligible"] and abs(s[0]["expected_s"] - 13.25) < 1e-9
     and not any(x["eligible"] for x in s[1:]))
s2 = {x["planner"]: x for x in summarize(R, min_clearance=0.01)}
show("default (clearance advisory): C eligible, A still out (collides)",
     s2["C"]["eligible"] and not s2["A"]["eligible"])
show("solvable-subset success: B solved 8 of the 10 solvable problems -> 80%; timeouts 20%",
     abs(s2["B"]["success_solvable"] - 0.8) < 1e-9 and abs(s2["B"]["fail_timeout"] - 0.2) < 1e-9)
print("\nALL CHECKS PASSED")
