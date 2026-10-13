"""Offline camera-placement study for the GLOBAL camera (no Gazebo, geometry only).

For many candidate camera positions and tilts: what share of the arm-reachable fruit on the
simulated trees does the camera SEE at the start, with NO foliage (fruit, wood and the arm
itself as the only occluders)? This is the best case; foliage comes on top.

A fruit counts as SEEN if (a) it lies inside the field of view with a margin of its own
angular size, (b) it is 0.2-3.0 m away (the detection node's depth window), and (c) at least
half of 9 sample rays to its disc are unobstructed by wood, other fruit and the arm parked
at the deposit pose (observation is taken there, after each carry).

"Reachable" here = the geometric proxy: a workspace-valid, wood-clear approach exists (no IK).

Field of view: 55 x 42.6 deg (D435i colour at 640x480 with fx ~ 615 px -- PROVISIONAL, read
the real intrinsics); 'portrait' = the camera rotated 90 deg about its optical axis.

    python3 camera_placement_study.py [--trees 150]
"""
import argparse
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from sample_tree_distribution import make_env

HFOV, VFOV = np.deg2rad(55.0), np.deg2rad(42.6)
DEPTH = (0.2, 3.0)
R_FRUIT = 0.04
ARM_R = 0.07
SHOULDER = np.array([0.0, 0.0, 0.163])


def seg_seg_dist(c, s, p0, p1):
    """Min distance between segments [c, s_i] (n rays from one origin) and [p0_j, p1_j]
    (m obstacles). Returns (n, m). Vectorised form of the standard clamped solution."""
    d1 = (s - c)[:, None, :]                          # (n,1,3)
    d2 = (p1 - p0)[None, :, :]                        # (1,m,3)
    r = (c - p0)[None, :, :]                          # (1,m,3)
    a = np.sum(d1 * d1, -1); e = np.sum(d2 * d2, -1); f = np.sum(d2 * r, -1)
    b = np.sum(d1 * d2, -1); cc = np.sum(d1 * r, -1)
    den = a * e - b * b
    with np.errstate(divide='ignore', invalid='ignore'):
        sN = np.where(den > 1e-12, np.clip((b * f - cc * e) / den, 0.0, 1.0), 0.0)
        tN = np.clip((b * sN + f) / np.maximum(e, 1e-12), 0.0, 1.0)
        sN = np.clip((b * tN - cc) / np.maximum(a, 1e-12), 0.0, 1.0)
    diff = (c + d1 * sN[..., None]) - (p0[None] + d2 * tN[..., None])
    return np.linalg.norm(diff, axis=-1)


def ur5e_skeleton(q):
    """Joint-frame origins of the UR5e in base_link (DH; base_link = DH base turned 180 deg
    about z) + the gripper tip. Capsule centre-lines for the arm-in-the-way test."""
    d = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]; a = [0, -0.425, -0.3922, 0, 0, 0]
    al = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
    T = np.diag([-1.0, -1.0, 1.0, 1.0]); pts = [np.zeros(3)]
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(al[i]), np.sin(al[i])
        T = T @ np.array([[ct, -st * ca, st * sa, a[i] * ct], [st, ct * ca, -ct * sa, a[i] * st],
                          [0, sa, ca, d[i]], [0, 0, 0, 1]])
        pts.append(T[:3, 3].copy())
    pts.append(pts[-1] + T[:3, 2] * 0.144)            # gripper
    return np.array(pts)


# ── PROTOTYPE foliage (2026-10-13; parameters NOT calibrated -- see docs/FOLIAGE_PROPOSAL.md) ──
LEAF_R = 0.03            # leaf as a flat disc of this radius (~28 cm2)
LEAF_OFFSET = (0.02, 0.10)   # distance of a leaf centre from its branch axis (m)
LEAF_UP_BIAS = 1.0       # 0 = leaves all around the branch; larger = mostly above it
LEAF_TILT_SD = np.deg2rad(35.0)   # spread of the leaf normal around vertical


def add_foliage(tree, per_metre, seed, around_fruit=0, up_bias=None, offset=None,
                fruit_shell=(0.055, 0.12)):
    """Leaf discs. (1) BRANCH leaves: around every lateral (and, at half density, the outer
    half of every scaffold), `per_metre` per metre, at a distance `offset` from the axis,
    biased to the upper side by `up_bias` (0 = all around). (2) TWIG leaves: `around_fruit`
    leaves in a shell `fruit_shell` (m from the fruit centre) around every fruit, in random
    directions and orientations -- the leafy twigs a real fruit sits among, which the branch
    skeleton does not have. Deterministic per tree. Stores centres 'lc' and normals 'ln'."""
    rng = np.random.default_rng(1_000_003 * (seed + 1))
    cs, ns = [], []
    up = np.array([0.0, 0.0, 1.0])
    up_bias = LEAF_UP_BIAS if up_bias is None else up_bias
    offset = LEAF_OFFSET if offset is None else offset
    for p in tree["pos"]:
        for _ in range(int(around_fruit)):
            d = rng.normal(size=3); d /= np.linalg.norm(d)
            cs.append(p + d * rng.uniform(*fruit_shell))
            n = rng.normal(size=3); ns.append(n / np.linalg.norm(n))
    for (p0, p1, kind) in tree["branches"]:
        axis = p1 - p0; length = np.linalg.norm(axis); axis = axis / length
        lo, dens = (0.05, per_metre) if kind == "lateral" else (0.5, per_metre * 0.5)
        up_perp = up - axis * (up @ axis)
        up_perp = up_perp / np.linalg.norm(up_perp) if np.linalg.norm(up_perp) > 1e-6 else np.array([1.0, 0, 0])
        for _ in range(int(round(dens * length * (1.0 - lo)))):
            q = rng.normal(size=3); q -= axis * (q @ axis); q /= np.linalg.norm(q)
            d = q + up_bias * up_perp; d /= np.linalg.norm(d)
            cs.append(p0 + axis * length * rng.uniform(lo, 1.0) + d * rng.uniform(*offset))
            tilt = abs(rng.normal(0.0, LEAF_TILT_SD)); az = rng.uniform(0, 2 * np.pi)
            ns.append(np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)]))
    tree["lc"] = np.array(cs).reshape(-1, 3); tree["ln"] = np.array(ns).reshape(-1, 3)
    return len(cs)


def leaves_block(c, S, lc, ln):
    """(n,) bool: does the segment camera c -> sample S_i cross any leaf disc?"""
    if len(lc) == 0:
        return np.zeros(len(S), dtype=bool)
    d = (S - c)[:, None, :]                                  # (n,1,3)
    den = np.sum(d * ln[None], -1)                           # (n,L)
    num = np.sum((lc - c)[None] * ln[None], -1)              # (1,L)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(np.abs(den) > 1e-9, num / den, np.inf)
    hit = c + d * t[..., None]
    inside = np.linalg.norm(hit - lc[None], axis=-1) < LEAF_R
    return ((t > 0.0) & (t < 1.0) & inside).any(1)


def camera_axes(c, aim):
    f = aim - c; f = f / np.linalg.norm(f)
    right = np.cross(f, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
    down = np.cross(f, right)
    return f, right, down


def build_trees(n):
    trees = []
    for seed in range(n):
        e = make_env(seed); e._spawn_cluster()
        wood0, wood1, woodr = [], [], []
        if e.trunk is not None:
            wood0.append(e.trunk["base"]); wood1.append(e.trunk["top"]); woodr.append(e.trunk["radius"])
        for p in e.primary_branches:
            h = p["length"] / 2.0
            wood0.append(p["pos"] - p["axis"] * h); wood1.append(p["pos"] + p["axis"] * h); woodr.append(e.PRIMARY_RADIUS)
        for b in e.branches:
            if "base" in b:
                wood0.append(b["base"]); wood1.append(b["tip"]); woodr.append(e.FEEDER_RADIUS)
        pos = np.array([o["pos"] for o in e.oranges], dtype=float)
        usable = []
        for i, o in enumerate(e.oranges):
            e.target_idx, e.orange_position = i, o["pos"].astype(np.float32)
            usable.append(any(e._pose_in_workspace(e._get_candidate_pose(k))
                              and e._corridor_clear(e._get_candidate_pose(k), include_fruit=False)
                              for k in range(12)))
        branches = ([(np.asarray(p["pos"] - p["axis"] * p["length"] / 2, float),
                      np.asarray(p["pos"] + p["axis"] * p["length"] / 2, float), "scaffold")
                     for p in e.primary_branches]
                    + [(np.asarray(b["base"], float), np.asarray(b["tip"], float), "lateral")
                       for b in e.branches if "base" in b])
        trees.append(dict(pos=pos, usable=np.array(usable), w0=np.array(wood0, float),
                          w1=np.array(wood1, float), wr=np.array(woodr, float), seed=seed,
                          branches=branches, lc=np.zeros((0, 3)), ln=np.zeros((0, 3))))
    return trees


def seen_mask(tree, c, aim, arm, portrait=False):
    """Per fruit: (in_fov, visible_fraction) from camera c aimed at `aim`."""
    f, right, down = camera_axes(c, aim)
    hf, vf = (VFOV, HFOV) if portrait else (HFOV, VFOV)
    pos = tree["pos"]; v = pos - c
    zc = v @ f; xc = v @ right; yc = v @ down
    ang_r = np.arctan2(R_FRUIT, np.maximum(zc, 1e-6))             # fruit's angular radius
    in_fov = ((zc > DEPTH[0]) & (zc < DEPTH[1])
              & (np.abs(np.arctan2(xc, zc)) < hf / 2 - ang_r)
              & (np.abs(np.arctan2(yc, zc)) < vf / 2 - ang_r))
    frac = np.zeros(len(pos))
    ring = [(0.0, 0.0)] + [(0.6 * np.cos(t), 0.6 * np.sin(t)) for t in np.arange(8) * np.pi / 4]
    for i in np.where(in_fov)[0]:
        d = v[i] / np.linalg.norm(v[i])
        u = np.cross(d, [0.0, 0.0, 1.0]); u /= np.linalg.norm(u); w = np.cross(d, u)
        # sample points on the fruit's near face (disc facing the camera)
        S = np.array([pos[i] - d * R_FRUIT * 0.8 + (a * u + b * w) * R_FRUIT for a, b in ring])
        blocked = np.zeros(len(S), dtype=bool)
        if len(tree["w0"]):
            blocked |= (seg_seg_dist(c, S, tree["w0"], tree["w1"]) < tree["wr"][None, :]).any(1)
        others = np.delete(pos, i, axis=0)
        if len(others):                                           # other fruit: point-segment
            blocked |= (seg_seg_dist(c, S, others, others) < R_FRUIT).any(1)
        blocked |= (seg_seg_dist(c, S, arm[:-1], arm[1:]) < ARM_R).any(1)
        blocked |= leaves_block(c, S, tree["lc"], tree["ln"])
        frac[i] = 1.0 - blocked.mean()
    return in_fov, frac


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trees", type=int, default=150)
    args = ap.parse_args()
    from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as E
    arm = ur5e_skeleton(E.DEPOSIT_JOINTS)
    trees = build_trees(args.trees)
    allpos = np.vstack([t["pos"][t["usable"]] for t in trees])
    centre = allpos.mean(0)
    n_use = sum(int(t["usable"].sum()) for t in trees)
    print(f"{len(trees)} trees, {n_use} reachable fruit ({n_use / len(trees):.1f} per tree); their centroid "
          f"{np.round(centre, 2)}, x {allpos[:, 0].min():.2f}..{allpos[:, 0].max():.2f}, "
          f"y {allpos[:, 1].min():.2f}..{allpos[:, 1].max():.2f}, z {allpos[:, 2].min():.2f}..{allpos[:, 2].max():.2f}")
    print(f"arm at the deposit pose: elbow {np.round(arm[2], 2)}, wrist {np.round(arm[4], 2)}, gripper tip {np.round(arm[-1], 2)}")

    def score(c, aim, portrait=False):
        fov = seen = half = 0
        for t in trees:
            in_fov, frac = seen_mask(t, c, aim, arm, portrait)
            u = t["usable"]
            fov += int((in_fov & u).sum()); seen += int(((frac >= 0.5) & u).sum()); half += int(((frac > 0) & u).sum())
        return fov / n_use, seen / n_use, half / n_use

    # 1. the current placement (37 deg up from (0, 0.30, 0.055))
    cur = np.array([0.0, 0.30, 0.055]); aim_cur = cur + np.array([0.0, np.cos(np.deg2rad(37)), np.sin(np.deg2rad(37))])
    f, s, h = score(cur, aim_cur)
    print(f"\nCURRENT placement (0.00, 0.30, 0.055), tilt 37 deg up: in view {100 * f:.0f}%, "
          f"seen (>= half visible) {100 * s:.0f}%, partly visible {100 * h:.0f}%")
    f, s, h = score(cur, aim_cur, portrait=True)
    print(f"  same, camera turned to portrait: in view {100 * f:.0f}%, seen {100 * s:.0f}%")

    # 2. candidates: position grid x aim height, landscape and portrait
    cands = []
    for x in (0.0, -0.35, -0.6, 0.6):
        for y in (-0.5, -0.25, 0.0, 0.15, 0.30):
            for z in (0.055, 0.15, 0.6, 0.9, 1.2, 1.5):
                cands.append(np.array([x, y, z]))
    rows = []
    for c in cands:
        in_ws = np.linalg.norm(c - SHOULDER) < 0.95 and c[2] > 0.22      # where the arm moves
        best = None
        for za in (0.45, 0.55, 0.65, 0.75, 0.85):
            for portrait in (False, True):
                aim = np.array([centre[0], centre[1], za])
                f, s, h = score(c, aim, portrait)
                if best is None or s > best[1]:
                    tilt = np.rad2deg(np.arcsin((aim - c)[2] / np.linalg.norm(aim - c)))
                    pan = np.rad2deg(np.arctan2(-(aim - c)[0], (aim - c)[1]))
                    best = (f, s, h, tilt, pan, portrait)
        rows.append((c, in_ws, *best))
    rows.sort(key=lambda r: -r[3])
    print("\nBest tilt per position, sorted by share SEEN (no foliage). 'arm zone' = inside the arm's "
          "working volume (would obstruct motion).")
    print(f"{'position (x, y, z)':>22} {'tilt':>6} {'pan':>6} {'format':>9} {'in view':>8} {'seen':>6} {'partly':>7}  note")
    for c, in_ws, f, s, h, tilt, pan, portrait in rows[:16]:
        print(f"  ({c[0]:+.2f}, {c[1]:+.2f}, {c[2]:.3f}) {tilt:+6.0f} {pan:+6.0f} {'portrait' if portrait else 'landscape':>9} "
              f"{100 * f:7.0f}% {100 * s:5.0f}% {100 * h:6.0f}%  {'arm zone' if in_ws else ''}")
    ok = [r for r in rows if not r[1]]
    print("\nBest positions OUTSIDE the arm zone:")
    for c, in_ws, f, s, h, tilt, pan, portrait in ok[:8]:
        print(f"  ({c[0]:+.2f}, {c[1]:+.2f}, {c[2]:.3f}) tilt {tilt:+.0f} deg, pan {pan:+.0f} deg, "
              f"{'portrait' if portrait else 'landscape'}: in view {100 * f:.0f}%, seen {100 * s:.0f}%")

    # 3. why fruit are missed at the current placement
    out = wood = fruit_b = armb = 0
    for t in trees:
        in_fov, frac = seen_mask(t, cur, aim_cur, arm)
        u = t["usable"]; out += int((~in_fov & u).sum())
        miss = in_fov & u & (frac < 0.5)
        for i in np.where(miss)[0]:
            v = t["pos"][i] - cur; d = v / np.linalg.norm(v); S = (t["pos"][i] - d * R_FRUIT * 0.8)[None]
            bw = len(t["w0"]) and (seg_seg_dist(cur, S, t["w0"], t["w1"]) < t["wr"][None]).any()
            others = np.delete(t["pos"], i, axis=0)
            bf = len(others) and (seg_seg_dist(cur, S, others, others) < R_FRUIT).any()
            ba = (seg_seg_dist(cur, S, arm[:-1], arm[1:]) < ARM_R).any()
            wood += bool(bw); fruit_b += bool(bf and not bw); armb += bool(ba and not bw and not bf)
    print(f"\nCURRENT placement, reachable fruit not seen: outside the field of view {100 * out / n_use:.0f}%; "
          f"centre ray blocked by wood {100 * wood / n_use:.0f}%, by another fruit {100 * fruit_b / n_use:.0f}%, "
          f"by the arm at the basket {100 * armb / n_use:.0f}%")


if __name__ == "__main__":
    main()
