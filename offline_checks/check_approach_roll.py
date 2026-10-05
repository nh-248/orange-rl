"""Offline check of the APPROACH_ROLL='fingers_horizontal' orientation (no ROS)."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

def axes(q):
    x, y, z, w = q
    return (np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]),
            np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)]),
            np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]))

e = object.__new__(ClusterFullTreeEnv)
e.orange_position = np.array([0.0, 0.55, 0.6], dtype=np.float32)
fruit = e.orange_position.astype(float)
pose_at = lambda az, dz=0.0: fruit + 0.204 * np.array([np.cos(az), np.sin(az), 0]) + [0, 0, dz]

robot_side = pose_at(-np.pi / 2)                 # pre-grasp on the robot side (approach +y)
e.APPROACH_ROLL = "min_rotation"
q_min = e._get_approach_orientation(robot_side)
e.APPROACH_ROLL = "fingers_horizontal"
q_hor = e._get_approach_orientation(robot_side)
show(f"robot-side approach: identical to today and to the real picker (-0.7071,0,0,0.7071) "
     f"(got {np.round(q_hor, 4)})",
     np.allclose(q_hor, q_min, atol=1e-6) and np.allclose(q_hor, [-0.7071068, 0, 0, 0.7071068], atol=1e-6))

ok_dir = ok_hor = ok_rh = True
for az in np.deg2rad(np.arange(0, 360, 15)):
    for dz in (0.0, 0.10, -0.10):
        p = pose_at(az, dz)
        x, y, z = axes(e._get_approach_orientation(p))
        d = (fruit - p) / np.linalg.norm(fruit - p)
        ok_dir &= np.allclose(z, d, atol=1e-6)
        ok_hor &= abs(x[2]) < 1e-6
        ok_rh &= np.allclose(np.cross(x, y), z, atol=1e-6)
show("all 72 approaches: gripper points at the fruit", ok_dir)
show("all 72 approaches: finger axis (tool x) horizontal", ok_hor)
show("all 72 approaches: valid right-handed rotation", ok_rh)

steps = []
for az in np.deg2rad(np.arange(0, 361, 1)):
    q = np.array(e._get_approach_orientation(pose_at(az)))
    steps.append(q)
jumps = [min(np.linalg.norm(a - b), np.linalg.norm(a + b)) for a, b in zip(steps[:-1], steps[1:])]
show(f"roll changes smoothly with direction (largest change per 1 deg: {max(jumps):.4f})", max(jumps) < 0.02)

e.APPROACH_ROLL = "min_rotation"
x_side, _, _ = axes(e._get_approach_orientation(pose_at(np.pi)))     # approach along +x
show(f"(the problem being fixed) min_rotation, side approach: finger axis vertical "
     f"(tool x z-component {x_side[2]:+.2f})", abs(abs(x_side[2]) - 1) < 1e-6)
print("\nALL CHECKS PASSED")
