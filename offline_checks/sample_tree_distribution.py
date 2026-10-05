"""Offline (no Gazebo) sampler for the full-tree geometry.

Runs the REAL ClusterFullTreeEnv spawn code (_spawn_cluster and the branch/fruit
placement) with only the Gazebo/MoveIt calls stubbed, over many random trees, and
reports the distribution of what an episode looks like. Use it to (1) check a tree
change before spending Gazebo time, and (2) bracket a measured real tree: the real
tree's numbers should fall inside these distributions.

    python3 sample_tree_distribution.py [--trees 300] [--png out.png]

Reachability here is GEOMETRIC ONLY (no IK): a fruit counts as "pose-feasible" if
some candidate pose passes the low-level workspace box + the corridor check.
"""
import argparse, sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

SHOULDER = np.array([0.0, 0.0, 0.163])
UR5E_REACH = 0.85


class _Log:
    def warn(self, *a, **k): pass
    info = error = warn


class _Node:
    def get_logger(self): return _Log()


def make_env(seed):
    e = object.__new__(ClusterFullTreeEnv)
    e.with_foliage, e.np_random, e._branch_uid = True, np.random.default_rng(seed), 0
    e.trunk, e.primary_branches, e.branches, e.oranges = None, [], [], []
    e._node, e.target_idx, e.orange_position, e.N_POSES = _Node(), None, None, 12
    e.BRANCH_LENGTH, e.BRANCH_RADIUS = 0.26, 0.010
    e.DEPOSIT_ENABLED = False          # no MoveIt offline: skip deposit IK / validity check
    e.attempts = 0
    def teardown():
        e.attempts += 1
        e.trunk, e.primary_branches, e.branches, e.oranges = None, [], [], []
    e._teardown_previous = teardown
    for n in ("_spawn_trunk", "_spawn_primary", "_spawn_branch", "_spawn_orange",
              "_home_state_valid"):
        setattr(e, n, lambda *a, **k: True)
    for n in ("_spin_once", "_update_planning_scene"):
        setattr(e, n, lambda *a, **k: None)
    return e


def box_ok(e, pose):
    """The low-level workspace pre-filter (first stage of _pose_masks)."""
    return e._pose_in_workspace(pose)


def old_box_ok(e, pose):
    """The pre-2026-10-04 axis-aligned box, kept for comparison."""
    return not (pose[0] < 0.1 or pose[0] > e.REACH_MAX or pose[1] < -0.6 or pose[1] > 0.6
                or pose[2] < 0.27 or pose[2] > e.REACH_MAX)


def fruit_stats(e):
    rows = []
    for i, o in enumerate(e.oranges):
        e.target_idx, e.orange_position = i, o["pos"].astype(np.float32)
        poses = [e._get_candidate_pose(k) for k in range(12)]
        box = [box_ok(e, p) for p in poses]
        wood = [e._corridor_clear(p, include_fruit=False) for p in poses]
        full = [e._corridor_clear(p, include_fruit=True) for p in poses]
        rows.append(dict(
            pos=o["pos"], front=o["pos"][1] < e.trunk["base"][1],
            in_reach=np.linalg.norm(o["pos"] - SHOULDER) <= UR5E_REACH,
            n_box=sum(box),
            wood_ok=any(b and w for b, w in zip(box, wood)),         # census-like
            wood_ok_oldbox=any(old_box_ok(e, p) and w for p, w in zip(poses, wood)),
            full_ok=any(b and f for b, f in zip(box, full))))         # action-time-like
    e.target_idx = e.orange_position = None
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--png", default="")
    a = ap.parse_args()

    trees, fruit = [], []
    for s in range(a.trees):
        e = make_env(s)
        e._spawn_cluster()
        if e.trunk is None:
            continue
        laterals_with_fruit = {o["parent_feeder"] for o in e.oranges}
        trees.append(dict(n_fruit=len(e.oranges), n_prim=len(e.primary_branches),
                          n_lat=len(e.branches), attempts=e.attempts,
                          bare=len(e.branches) - len(laterals_with_fruit), env=e))
        fruit += fruit_stats(e)

    T = {k: np.array([t[k] for t in trees]) for k in ("n_fruit", "n_prim", "n_lat", "attempts", "bare")}
    F = {k: np.array([f[k] for f in fruit]) for k in fruit[0] if k != "pos"}
    P = np.array([f["pos"] for f in fruit])
    pct = lambda m: f"{100 * np.mean(m):.0f}%"
    print(f"trees sampled: {len(trees)}   fruit: {len(fruit)}")
    print(f"fruit/tree      mean {T['n_fruit'].mean():.1f}  min {T['n_fruit'].min()}  "
          f"max {T['n_fruit'].max()}  (=20 in {pct(T['n_fruit'] == 20)} of trees)")
    print(f"scaffolds/tree  mean {T['n_prim'].mean():.1f}   laterals/tree mean {T['n_lat'].mean():.1f}  "
          f"-> rigid objects/tree ~{1 + T['n_prim'].mean() + T['n_lat'].mean():.0f}")
    print(f"bare laterals/tree mean {T['bare'].mean():.2f}   layout attempts/tree mean {T['attempts'].mean():.2f}")
    print(f"fruit height z  {np.percentile(P[:, 2], 5):.2f}-{np.percentile(P[:, 2], 95):.2f} m (5-95%)")
    print(f"front half (robot side of trunk): {pct(F['front'])}")
    print(f"within UR5e reach sphere (0.85 m from shoulder): {pct(F['in_reach'])}")
    print("--- geometric pose-feasibility (no IK) ---")
    left, right = P[:, 0] < -0.12, P[:, 0] > 0.12
    for key, name in (("wood_ok_oldbox", "OLD axis box"), ("wood_ok", "NEW reach-sphere filter")):
        print(f"wood-clear pose, {name:>24}: {pct(F[key])} of all fruit, "
              f"{pct(F[key][F['in_reach']])} of in-reach | left {pct(F[key][left])} "
              f"right {pct(F[key][right])}")
    print(f"pose clear of wood AND fruit (action-time-like): {pct(F['full_ok'])}")
    print(f"blocked ONLY by other fruit (sequencing can unlock): "
          f"{pct(F['wood_ok'] & ~F['full_ok'])} of all fruit")

    if a.png:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(15, 9))
        for k, t in enumerate(trees[:6]):
            ax = fig.add_subplot(2, 3, k + 1, projection="3d")
            e = t["env"]
            seg = lambda p0, p1, c, w: ax.plot(*zip(p0, p1), color=c, lw=w)
            seg(e.trunk["base"], e.trunk["top"], "saddlebrown", 5)
            for p in e.primary_branches:
                seg(p["insertion"], p["insertion"] + p["axis"] * p["length"], "sienna", 3)
            for b in e.branches:
                seg(b["base"], b["tip"], "peru", 1.5)
            fp = np.array([o["pos"] for o in e.oranges])
            if len(fp):
                ax.scatter(*fp.T, s=60, c="orange", edgecolors="k")
            ax.scatter([0], [0], [0], marker="s", s=80, c="tab:blue")       # robot base
            ax.set_xlim(-0.6, 0.6); ax.set_ylim(0.1, 1.3); ax.set_zlim(0, 1.3)
            ax.set_box_aspect((1.2, 1.2, 1.3))
            ax.view_init(elev=15, azim=-90)                                  # from the robot
            ax.set_title(f"tree {k}: {t['n_fruit']} fruit, {t['n_prim']} scaffolds")
            ax.set_xlabel("x"); ax.set_ylabel("y (fwd)"); ax.set_zlabel("z")
        plt.tight_layout(); plt.savefig(a.png, dpi=80)
        print(f"saved {a.png}")


if __name__ == "__main__":
    main()
