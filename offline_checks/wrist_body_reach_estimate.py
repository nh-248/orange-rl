"""OFFLINE ESTIMATE (agri-ws-e1, 2026-12-04, branch wrist-camera): how much reach does the wrist camera's BODY cost?
Offline trees (sample_tree_distribution.make_env, validation seeds by default), no MoveIt: for every fruit and each of
its 12 candidate grasp poses that the CURRENT geometric rule accepts (in the workspace and corridor-clear: the
gripper-only test the census runs before IK), place the camera body (config/wrist_camera.yaml body_size / body_centre,
in tool0, orientation from the env's own fingers_horizontal rule) at the grasp pose and test it against the wood
(axis sampled every 5 mm, radius + WOOD_MARGIN) and the other fruit (radius + the camera env's FRUIT_MARGIN).
Reported: poses lost, fruit that lose ALL their accepted poses. NOT included (stated): IK and the MoveIt path to the
pose (only the final pose is tested), the arm itself. The simulator census with the attached body is the real measure.
Usage: wrist_body_reach_estimate.py [first_seed n_trees]   (default 9000 30)"""
import os
import sys

ROOT = os.environ.get('ORANGE_RL_SRC', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('ORANGE_RL_WRIST_RIG', os.path.join(ROOT, 'config', 'wrist_camera.yaml'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'offline_checks'))
import numpy as np
from orange_rl import vision_model as vm          # this repository's package first (the helper below adds src)
from orange_rl import wrist_camera as wcam
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PE
from sample_tree_distribution import make_env
import orange_rl
assert os.path.realpath(orange_rl.__file__).startswith(os.path.realpath(ROOT)), orange_rl.__file__


def quat_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_dist(points, o, R, lo, hi):
    loc = (points - o) @ R
    return np.linalg.norm(loc - np.clip(loc, lo, hi), axis=1)


first, n = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (9000, 30)
m = wcam.wrist_mount()
c, h = np.asarray(m['body_centre'], float), np.asarray(m['body_size'], float) / 2
LO, HI = c - h, c + h
WM, FM, FR = float(PE.WOOD_MARGIN), float(PE.FRUIT_MARGIN), float(PE.ORANGE_RADIUS)
tot_pose = lost_pose = tot_fruit = lost_fruit = 0
by_cause = dict(wood=0, fruit=0)
for seed in range(first, first + n):
    e = make_env(seed)
    e._spawn_cluster()
    g = vm.tree_geometry(e)
    p0, p1, r = g['wood']
    pts, rad = [], []
    for a, b, rr in zip(p0, p1, r):
        k = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.005)) + 1)
        pts.append(a + (b - a) * np.linspace(0, 1, k)[:, None]); rad.append(np.full(k, rr))
    pts, rad = np.concatenate(pts), np.concatenate(rad)
    F = g['fruit']
    for i, pos in enumerate(F):
        e.orange_position = np.asarray(pos, dtype=np.float32)
        ok_poses = cam_ok = 0
        for k in range(e.N_POSES):
            pose = e._get_candidate_pose(k)
            if not e._pose_in_workspace(pose) or not e._corridor_clear(pose):
                continue
            ok_poses += 1
            R = quat_R(*e._get_approach_orientation(pose))
            o = np.asarray(pose[:3], float)
            hit_w = bool(np.any(box_dist(pts, o, R, LO, HI) < rad + WM))
            others = np.delete(F, i, axis=0)
            hit_f = bool(len(others) and np.any(box_dist(others, o, R, LO, HI) < FR + FM))
            by_cause['wood'] += int(hit_w); by_cause['fruit'] += int(hit_f and not hit_w)
            cam_ok += int(not (hit_w or hit_f))
        if ok_poses:
            tot_fruit += 1; tot_pose += ok_poses; lost_pose += ok_poses - cam_ok
            lost_fruit += int(cam_ok == 0)
print(f"[wrist camera body] offline trees {first}-{first + n - 1}: body {tuple(m['body_size'])} m at "
      f"{tuple(m['body_centre'])} in tool0")
print(f"  grasp poses accepted by the gripper-only rule: {tot_pose} on {tot_fruit} fruit")
print(f"  poses the camera body would block: {lost_pose} ({100.0 * lost_pose / max(tot_pose, 1):.1f}%; "
      f"wood {by_cause['wood']}, other fruit {by_cause['fruit']})")
print(f"  fruit losing ALL their accepted poses: {lost_fruit} of {tot_fruit} ({100.0 * lost_fruit / max(tot_fruit, 1):.1f}%)")
print("  (final pose only; no IK, no path, no arm: an estimate, the simulator census is the real measure)")
