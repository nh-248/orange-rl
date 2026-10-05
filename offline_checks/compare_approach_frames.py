"""Offline (no Gazebo) comparison of approach-direction frames for the 12 candidate poses.

Today the 4 approach azimuths are FIXED in the robot base frame (+x, +y, -x, -y) for every
fruit, so for a fruit on one side of the canopy some approaches come from the trunk side,
through the canopy. This compares, on sampled trees, three ways to pick the 4 azimuths
(each x 3 heights = 12 candidates, same distances/geometry as the env):
  world   : 0, 90, 180, 270 deg in the base frame (current)
  outward : a fan centred on the direction from the trunk axis through the fruit
  out+bot : a fan centred halfway between 'outward' and 'from the fruit toward the robot'
Fan offsets: -67.5, -22.5, +22.5, +67.5 deg (135 deg wide).

Per variant, over fruit within the arm's reach sphere:
  inside  : candidates whose pre-grasp lies CLOSER to the trunk axis than the fruit
            (i.e. the gripper would come at it from inside the canopy)
  usable  : candidates in the workspace with an approach corridor clear of wood
  free    : usable and also clear of other fruit
GEOMETRY ONLY: whether MoveIt can actually PLAN to them needs Gazebo (planner benchmark).

    python3 compare_approach_frames.py [--trees 200]
"""
import argparse
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from sample_tree_distribution import make_env, SHOULDER, UR5E_REACH

FAN = np.deg2rad([-67.5, -22.5, 22.5, 67.5])
DZS = (0.0, 0.10, -0.10)          # same three heights as the env (level, +10 cm, -10 cm)
APPROACH_DIST = 0.22              # same ring radius as ClusterOrangeApproachEnv


def candidates(e, fruit, azims):
    """Pre-grasp FLANGE poses with the env's geometry (ring point at APPROACH_DIST, gripper
    tip at fruit surface + inset, flange GRIPPER_LEN behind it)."""
    out = []
    for dz in DZS:                # env order: 4 azimuths at z, then z+0.10, then z-0.10
        for a in azims:
            base = fruit + np.array([APPROACH_DIST * np.cos(a), APPROACH_DIST * np.sin(a), dz])
            d = fruit - base
            d /= np.linalg.norm(d)
            grip = fruit - d * (e.ORANGE_RADIUS + e.GRASP_INSET)
            out.append((grip - d * e.GRIPPER_LEN).astype(np.float32))
    return out


def azims_for(variant, fruit, trunk_xy):
    out_dir = np.arctan2(fruit[1] - trunk_xy[1], fruit[0] - trunk_xy[0])
    if variant == "world":
        return np.deg2rad([0, 90, 180, 270])
    if variant == "outward":
        return out_dir + FAN
    to_robot = np.arctan2(-fruit[1], -fruit[0])
    mid = np.arctan2(np.sin(out_dir) + np.sin(to_robot), np.cos(out_dir) + np.cos(to_robot))
    return mid + FAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=200)
    a = ap.parse_args()
    variants = ["world", "outward", "out+bot"]
    st = {v: dict(cand=0, inside=0, usable=0, free=0, fruit=0, f_usable=0, f_free=0,
                  f_usable_outside=0) for v in variants}
    checked = False
    for seed in range(a.trees):
        e = make_env(seed)
        e._spawn_cluster()
        if e.trunk is None:
            continue
        txy = np.asarray(e.trunk["base"][:2], dtype=float)
        for i, o in enumerate(e.oranges):
            fruit = np.asarray(o["pos"], dtype=float)
            if np.linalg.norm(fruit - SHOULDER) > UR5E_REACH:
                continue
            e.target_idx, e.orange_position = i, o["pos"].astype(np.float32)
            if not checked:       # every variant must reproduce the env's own geometry
                for frame, var in (("world", "world"), ("outward", "outward"), ("outbot", "out+bot")):
                    e.APPROACH_FRAME = frame
                    env_c = [e._get_candidate_pose(k) for k in range(12)]
                    mine = candidates(e, fruit, azims_for(var, fruit, txy))
                    assert all(np.allclose(x, y, atol=1e-5) for x, y in zip(env_c, mine)), \
                        f"candidate geometry ({frame}) does not match the env"
                e.APPROACH_FRAME = "world"
                checked = True
            r_fruit = np.linalg.norm(fruit[:2] - txy)
            for v in variants:
                s = st[v]
                s["fruit"] += 1
                any_u = any_f = any_uo = False
                for pose in candidates(e, fruit, azims_for(v, fruit, txy)):
                    s["cand"] += 1
                    inside = np.linalg.norm(pose[:2] - txy) < r_fruit
                    s["inside"] += inside
                    usable = e._pose_in_workspace(pose) and e._corridor_clear(pose, include_fruit=False)
                    if usable:
                        s["usable"] += 1
                        any_u = True
                        any_uo |= not inside
                        if e._corridor_clear(pose, include_fruit=True):
                            s["free"] += 1
                            any_f = True
                s["f_usable"] += any_u
                s["f_free"] += any_f
                s["f_usable_outside"] += any_uo
        e.target_idx = e.orange_position = None

    print(f"in-reach fruit evaluated: {st['world']['fruit']} (trees: {a.trees}); "
          f"candidate geometry check vs env: {'OK' if checked else 'not run'}")
    print(f"{'variant':<10}{'from inside canopy':>20}{'usable cands':>14}{'usable/fruit':>14}"
          f"{'fruit w/ >=1 usable':>21}{'...from outside':>17}{'fruit w/ >=1 free':>19}")
    for v in variants:
        s = st[v]
        print(f"{v:<10}{100 * s['inside'] / s['cand']:>19.0f}%{100 * s['usable'] / s['cand']:>13.0f}%"
              f"{s['usable'] / s['fruit']:>14.2f}{100 * s['f_usable'] / s['fruit']:>20.0f}%"
              f"{100 * s['f_usable_outside'] / s['fruit']:>16.0f}%{100 * s['f_free'] / s['fruit']:>18.0f}%")
    print("GEOMETRY ONLY -- plannability (the real target) needs the Gazebo planner benchmark.")


if __name__ == "__main__":
    main()
