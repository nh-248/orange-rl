#!/usr/bin/env python3
"""Two offline realism checks (user, 2026-11-15), geometry only, no simulator, 6-R79 trees.

A. FALL PATH (fruit to fruit). The simulator releases each fruit RETREAT_DIST (6 cm) back along the
   approach line, inside the canopy, and counts it as landed in the catch net; nothing checks the fall.
   For each usable (fruit, pose), the release point p = fruit centre - RETREAT_DIST * u (u = approach
   direction); the fruit falls straight down from p to the net's real top (0.20 m). Blocked = the falling
   fruit's sphere meets wood (trunk, scaffolds, laterals) or another fruit still on the tree, or p is
   outside the net footprint (it misses the net). Fruit still on the tree: a random pick order per tree
   (fruit picked earlier are gone); bounds reported: wood only / every other fruit present.
   PRE-SET RULE (user agreed, 2026-11-15): blocked share >= 10% of releases (weighted by how often the
   arm uses each pose, fruit-to-fruit nearest-first V2 pose usage) -> fruit to fruit needs a drop step.
   Also reported: the drop height (fruit bottom at release -> net top), and the basket's.

B. STEMS. The stem (pedicel, 1-5 cm, FRUIT_PEDICEL_RANGE) is only a number in the simulator: it places
   the fruit below its branch, but has no geometry. Stem = vertical segment from the fruit top up to the
   branch surface, radius 2 mm. A pose CUTS a stem if the gripper envelope (gripper_model, the same boxes
   the env uses for the grasp) including the straight approach from the stand-off (0.15 m) comes within
   the stem radius of any point of it: the target's own stem or a neighbour's.
   PRE-SET RULE (user agreed): >= 5% of the poses the arm uses (weighted by V1 / V2 nearest-first pose
   usage, per cycle) cut a stem -> stems become geometry.
"""
import sys, os, csv, json, time
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import numpy as np
from sample_tree_distribution import make_env
from orange_rl import vision_model as vm
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE
from orange_rl.gripper_model import envelope_distance

R = float(CFE.ORANGE_RADIUS)
RETREAT = float(CFE.RETREAT_DIST)
NET_X, NET_Y, NET_TOP = CFE.CATCH_NET_X, CFE.CATCH_NET_Y, float(CFE.CATCH_NET_TOP)
STEM_R = 0.002
STANDOFF = float(CFE.STANDOFF_DIST)
KW = dict(tip_offset=R + float(CFE.GRASP_INSET), length=float(CFE.GRIPPER_LEN), standoff=STANDOFF)
FALL_RULE, STEM_RULE = 0.10, 0.05
RES = os.path.expanduser('~/agri_ws/experiment_results/env6-R61')
OUT = os.path.expanduser('~/agri_ws/experiment_results/env6-R79/drop_and_stem_check.json')


def pose_weights(path):
    """share of picks per pose index for nearest-first (V1 / V2 pose usage csv)"""
    for row in csv.DictReader(open(path)):
        if row['arm'] == 'nearest':
            w = np.array([float(row[f'share_p{k}'] or 0) for k in range(12)])
            return w / w.sum()


W_BASKET = pose_weights(f'{RES}/eval_v6/pose_usage_v6.csv')
W_DIRECT = pose_weights(f'{RES}/eval_v6_direct/pose_usage_v6_direct.csv')


def seg_point_dist(a, b, p):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(a + t[..., None] * ab - p, axis=-1) if p.ndim > 1 else np.linalg.norm(a + t * ab - p)


def fall_blocked(p, wood, others):
    """falling sphere (radius R) from p straight down to the net top: (hits wood, hits fruit, misses net)"""
    a, b = p.copy(), np.array([p[0], p[1], NET_TOP + R])
    miss = not (NET_X[0] <= p[0] <= NET_X[1] and NET_Y[0] <= p[1] <= NET_Y[1])
    if b[2] >= a[2]:
        return False, False, miss
    hw = False
    if wood is not None and len(wood[0]):
        d = vm.seg_seg_dist(a, np.array([b]), wood[0], wood[1])[0]          # (M,)
        hw = bool((d < np.asarray(wood[2]) + R).any())
    hf = False
    if len(others):
        hf = bool((seg_point_dist(a, b, np.asarray(others)) < 2 * R).any())
    return hw, hf, miss


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    out = {}
    for label, seeds in (('validation trees 9000-9029', range(9000, 9030)), ('trees 0-149', range(150))):
        fall = []            # (weight, wood, fruit_random, fruit_all, miss, drop_h)
        stem = {'basket': [], 'direct': []}   # (weight, own, neighbour)
        n_fruit = 0
        for s in seeds:
            e = make_env(s); e._spawn_cluster()
            g = vm.tree_geometry(e)
            fruit = np.array([o['pos'] for o in e.oranges], float)
            stems = [float(o.get('stem', 0.03)) for o in e.oranges]
            order = rng.permutation(len(fruit))
            rank = np.empty(len(fruit), int); rank[order] = np.arange(len(fruit))
            for i, o in enumerate(e.oranges):
                e.target_idx, e.orange_position = i, o['pos'].astype(np.float32)
                poses = []
                for k in range(12):
                    pz = e._get_candidate_pose(k)
                    if e._pose_in_workspace(pz) and e._corridor_clear(pz, include_fruit=True):
                        poses.append((k, pz))
                if not poses:
                    continue
                n_fruit += 1
                c = fruit[i]
                still = [j for j in range(len(fruit)) if j != i and rank[j] > rank[i]]     # picked later
                allo = [j for j in range(len(fruit)) if j != i]
                for k, pz in poses:
                    u = c - np.asarray(pz[:3], float); u /= np.linalg.norm(u)
                    p = c - RETREAT * u
                    hw, hf_r, miss = fall_blocked(p, g['wood'], fruit[still])
                    _, hf_a, _ = fall_blocked(p, g['wood'], fruit[allo])
                    drop_h = p[2] - R - NET_TOP
                    fall.append((W_DIRECT[k], hw, hf_r, hf_a, miss, drop_h))
                    # stems: own + neighbours, sampled points along each stem
                    pts, own = [], []
                    for j in range(len(fruit)):
                        top = fruit[j] + np.array([0, 0, R])
                        for f in np.linspace(0, 1, 6):
                            pts.append(top + np.array([0, 0, f * stems[j]])); own.append(j == i)
                    d = envelope_distance(c, u, np.array(pts), R, **KW)
                    hit = d < STEM_R
                    own = np.array(own)
                    for cyc, w in (('basket', W_BASKET), ('direct', W_DIRECT)):
                        stem[cyc].append((w[k], bool(hit[own].any()), bool(hit[~own].any())))
        F = np.array(fall, dtype=float)
        wsum = F[:, 0].sum()
        wmean = lambda col: float((F[:, 0] * col).sum() / wsum)
        blocked_r = np.maximum.reduce([F[:, 1], F[:, 2], F[:, 4]])
        blocked_a = np.maximum.reduce([F[:, 1], F[:, 3], F[:, 4]])
        blocked_w = np.maximum(F[:, 1], F[:, 4])
        res = dict(fruit=n_fruit, releases=len(F),
                   blocked_random=wmean(blocked_r), blocked_wood_only=wmean(blocked_w), blocked_all_fruit=wmean(blocked_a),
                   wood=wmean(F[:, 1]), fruit_random=wmean(F[:, 2]), miss_net=wmean(F[:, 4]),
                   drop_h_median=float(np.median(F[:, 5])), drop_h_p10=float(np.percentile(F[:, 5], 10)),
                   drop_h_p90=float(np.percentile(F[:, 5], 90)))
        res['fall_decision'] = 'DROP STEP NEEDED' if res['blocked_random'] >= FALL_RULE else 'keep (simplification noted)'
        for cyc in ('basket', 'direct'):
            S = np.array(stem[cyc], float)
            ws = S[:, 0].sum()
            res[f'stem_{cyc}'] = dict(any=float((S[:, 0] * np.maximum(S[:, 1], S[:, 2])).sum() / ws),
                                      own=float((S[:, 0] * S[:, 1]).sum() / ws), neighbour=float((S[:, 0] * S[:, 2]).sum() / ws))
        res['stem_decision'] = ('MODEL STEMS' if max(res['stem_basket']['any'], res['stem_direct']['any']) >= STEM_RULE
                                else 'keep stems as a number')
        out[label] = res
        print(f"\n== {label}: {n_fruit} usable fruit, {len(F)} (fruit, pose) releases  [{time.time() - t0:.0f} s]")
        print(f"A. FALL (fruit to fruit, weighted by V2 pose use): blocked {100 * res['blocked_random']:.1f}% "
              f"(wood {100 * res['wood']:.1f}%, a fruit still on the tree {100 * res['fruit_random']:.1f}%, misses the net "
              f"{100 * res['miss_net']:.1f}%); bounds: wood + net only {100 * res['blocked_wood_only']:.1f}%, every other fruit "
              f"present {100 * res['blocked_all_fruit']:.1f}%  -> {res['fall_decision']} (rule >= {100 * FALL_RULE:.0f}%)")
        print(f"   drop height fruit bottom -> net top: median {100 * res['drop_h_median']:.0f} cm "
              f"(10th-90th pct {100 * res['drop_h_p10']:.0f}-{100 * res['drop_h_p90']:.0f} cm)")
        for cyc in ('basket', 'direct'):
            st = res[f'stem_{cyc}']
            print(f"B. STEMS [{cyc}] (weighted by its pose use): a pose cuts a stem {100 * st['any']:.1f}% "
                  f"(own stem {100 * st['own']:.1f}%, a neighbour's {100 * st['neighbour']:.1f}%)")
        print(f"   -> {res['stem_decision']} (rule >= {100 * STEM_RULE:.0f}%)")
    # basket drop, from the fixed deposit pose
    tool_z = float(CFE.DEPOSIT_TOOL0[2])
    centre = tool_z - (float(CFE.GRIPPER_LEN) + R + float(CFE.GRASP_INSET))   # as _get_candidate_pose: centre = flange + dir*(len + r + inset)
    bottom = centre - R
    out['basket_drop'] = dict(tool0_z=tool_z, fruit_bottom_z=bottom, to_floor=bottom, to_rim=bottom - 0.20)
    print(f"\nBASKET: deposit tool0 at z {tool_z:.2f} m -> held fruit bottom ~{100 * bottom:.0f} cm above the desk; "
          f"drop to the empty basket floor ~{100 * bottom:.0f} cm, {100 * (bottom - 0.20):.0f} cm above the rim (rim 0.20 m)")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, 'w'), indent=1)
    print(f'saved {OUT}; {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
