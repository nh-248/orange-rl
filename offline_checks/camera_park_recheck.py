#!/usr/bin/env python3
"""V2b (user, 2026-11-15): re-check the global camera mount and the park pose with the
CORRECTED arm model (R49: the parked upper arm hides 11-16% of the visible fruit; the mount
R32 was chosen with the old skeleton) and the catch net of revision 6-R79 (real top 0.20 m).
Geometry only, no simulator. Same model as the perception env (_observe): vision_model
foliage, 9-ray visible share, detection curve, arm = ur5e_skeleton as capsules.

PRE-SET RULE (written before any number was computed):
  primary metric = expected detected share of usable fruit at the FIRST look (arm at park =
  DEPOSIT_JOINTS; also every basket look), arm radius ARM_VIEW_RADIUS 0.07 m (the simulator's),
  catch net opaque at its real top. Tilt / pan tuned on trees 1000-1039, scored on 0-149.
  A candidate mount is ADOPTED only if all hold:
   (a) +3.0 points or more over the current mount, paired 95% bootstrap CI over trees above 0;
   (b) camera >= 0.20 m from the arm's centre-line at park, home and every sampled working
       posture (post-pick postures + straight paths to park), and outside the net footprint;
   (c) median camera-to-fruit distance <= 1.25 x the current mount's (D435i depth error ~ d^2).
  Otherwise the current position stays; a tilt / pan re-tune alone is adopted on the same 3-point
  rule. Park-pose variants are REPORTED ONLY (changing park / deposit changes every
  full-knowledge result); the user decides on them.
Usage: python3 camera_park_recheck.py [--quick]   (log: experiment_results/env6-R61/v2b_camera_park_recheck.log)
"""
import sys, time, json, itertools, os
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import numpy as np
from sample_tree_distribution import make_env
from orange_rl import vision_model as vm
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PE

QUICK = '--quick' in sys.argv
R_FRUIT = float(CFE.ORANGE_RADIUS)
ARM_R_SIM, ARM_R_REAL = float(PE.ARM_VIEW_RADIUS), 0.054
NET_X, NET_Y, NET_TOP = (-0.75, 0.75), (0.25, 1.25), 0.20          # 6-R79, real top (peer, 2026-11-15)
PARK = np.array(CFE.DEPOSIT_JOINTS, float)
HOME = np.array(CFE.HOME_JOINTS, float)
CUR = vm.camera_mount()
CUR_POS = np.array(CUR['position'], float)
FOV = (CUR['hfov_deg'], CUR['vfov_deg'])
MIN_CLEAR, GAIN_PTS, DIST_RATIO = 0.20, 3.0, 1.25
OUT = os.path.expanduser('~/agri_ws/experiment_results/env6-R61/v2b_camera_park_recheck.json')


def seg_box(c, s, lo, hi):
    """(K,) bool: segment c -> s[k] passes through the axis-aligned box [lo, hi]."""
    d = s - c
    t0, t1 = np.zeros(len(s)), np.ones(len(s))
    for ax in range(3):
        with np.errstate(divide='ignore', invalid='ignore'):
            a = (lo[ax] - c[ax]) / d[:, ax]
            b = (hi[ax] - c[ax]) / d[:, ax]
        par = np.abs(d[:, ax]) < 1e-12
        inside = (c[ax] >= lo[ax]) & (c[ax] <= hi[ax])
        mn, mx = np.minimum(a, b), np.maximum(a, b)
        mn = np.where(par, np.where(inside, -np.inf, np.inf), mn)
        mx = np.where(par, np.where(inside, np.inf, -np.inf), mx)
        t0, t1 = np.maximum(t0, mn), np.minimum(t1, mx)
    return t0 <= t1


NET_LO, NET_HI = np.array([NET_X[0], NET_Y[0], -0.01]), np.array([NET_X[1], NET_Y[1], NET_TOP])


def visible(c, fruit, wood, fol, arm, arm_r, net=True):
    """vision_model.GlobalCamera.visibility without the field-of-view cut, plus the net."""
    n = len(fruit)
    frac = np.zeros(n)
    ring = [(0.0, 0.0)] + [(0.6 * np.cos(a), 0.6 * np.sin(a)) for a in np.arange(8) * np.pi / 4]
    for i in range(n):
        d = vm._unit(fruit[i] - c)
        u = vm._unit(np.cross(d, vm.UP)) if abs(d @ vm.UP) < 0.999 else np.array([1.0, 0, 0])
        w = np.cross(d, u)
        s = np.array([fruit[i] - d * R_FRUIT * 0.8 + (a * u + b * w) * R_FRUIT for a, b in ring])
        bl = np.zeros(len(s), bool)
        if wood is not None and len(wood[0]):
            bl |= (vm.seg_seg_dist(c, s, wood[0], wood[1]) < np.asarray(wood[2])[None]).any(1)
        others = fruit[np.arange(n) != i]
        if len(others):
            bl |= (vm.seg_seg_dist(c, s, others, others) < R_FRUIT).any(1)
        if arm is not None:
            bl |= (vm.seg_seg_dist(c, s, arm[:-1], arm[1:]) < arm_r).any(1)
        if net:
            bl |= seg_box(c, s, NET_LO, NET_HI)
        bl |= vm.leaves_block(c, s, fol)
        frac[i] = 1.0 - bl.mean()
    return frac


def tree(seed):
    e = make_env(seed); e._spawn_cluster()
    g = vm.tree_geometry(e)
    usable = []
    for i, o in enumerate(e.oranges):
        e.target_idx, e.orange_position = i, o["pos"].astype(np.float32)
        usable.append(any(e._pose_in_workspace(e._get_candidate_pose(k))
                          and e._corridor_clear(e._get_candidate_pose(k), include_fruit=False)
                          for k in range(12)))
    fol = vm.generate_foliage(g["laterals"], g["scaffolds"], g["fruit"], R_FRUIT, seed, vm.FoliageParams())
    return dict(fruit=np.asarray(g["fruit"], float), wood=g["wood"], fol=fol, usable=np.array(usable, bool))


def cam(pos, tilt, pan):
    return vm.GlobalCamera(pos, tilt, pan, hfov_deg=FOV[0], vfov_deg=FOV[1])


def per_tree_det(trees, fr, c):
    """per tree: (expected detected among usable, usable count)"""
    out = []
    for t, f in zip(trees, fr):
        u = t["usable"]
        inv = c.in_view(t["fruit"], R_FRUIT) & u
        p = vm.detection_probability(np.where(inv, f, 0.0))
        out.append((p[u].sum(), u.sum()))
    return np.array(out)


def share(pt):
    return 100 * pt[:, 0].sum() / max(pt[:, 1].sum(), 1)


def orientations():
    for tilt in range(15, 66, 5):
        for pan in range(-75, 16, 5):
            yield tilt, pan


def best_orient(pos, trees, fr):
    return max(orientations(), key=lambda o: share(per_tree_det(trees, fr, cam(pos, *o))))


def paired(a, b, n=2000, seed=0):
    """ratio-of-sums share difference a - b (points), 95% bootstrap over trees"""
    rng = np.random.default_rng(seed)
    d0 = share(a) - share(b)
    k = len(a); ds = []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        ds.append(share(a[idx]) - share(b[idx]))
    return d0, np.percentile(ds, 2.5), np.percentile(ds, 97.5)


def arm_postures():
    """working postures: post-pick states of the direct demonstrations (env-v5 v8d, the only
    logged joint states; reach postures are similar), their approach starts, straight paths
    to park, plus park and home."""
    d = np.load(os.path.expanduser('~/agri_ws/experiment_results/demos_nearest_v8d.npz'))
    pk = d['rew'] > 0
    qe = d['next_obs'][pk, 283:289].astype(float)
    qs = d['obs'][pk, 283:289].astype(float)
    Q = [PARK, HOME] + list(qe) + list(qs)
    for f in (0.25, 0.5, 0.75):
        Q += list(qe + f * (PARK - qe))
    return np.array(Q)


def clearance(pos, sk_list):
    p = np.asarray(pos, float)[None]
    return min(float(vm.seg_seg_dist(p, p, sk[:-1], sk[1:]).min()) for sk in sk_list)


def in_net_footprint(pos):
    return NET_X[0] <= pos[0] <= NET_X[1] and NET_Y[0] <= pos[1] <= NET_Y[1] and pos[2] <= NET_TOP + 0.05


def main():
    t0 = time.time()
    tune = [tree(s) for s in range(1000, 1040 if not QUICK else 1010)]
    test = [tree(s) for s in range(150 if not QUICK else 30)]
    print(f"V2b: trees built in {time.time() - t0:.0f} s; usable fruit tune {sum(t['usable'].sum() for t in tune)}, "
          f"test {sum(t['usable'].sum() for t in test)}; fruit radius {R_FRUIT}; arm radius sim {ARM_R_SIM} / real {ARM_R_REAL}; "
          f"net top {NET_TOP} m; current mount {CUR}", flush=True)
    sk_park, sk_home = vm.ur5e_skeleton(PARK), vm.ur5e_skeleton(HOME)
    Q = arm_postures()
    sks = [vm.ur5e_skeleton(q) for q in Q]
    print(f"arm postures for the clearance check: {len(Q)}", flush=True)

    cands = {'current': tuple(CUR_POS)}
    for r, ang, z in itertools.product((0.45, 0.60, 0.75, 0.90), (-20, 0, 20, 35), (0.07, 0.25, 0.45)):
        a = np.deg2rad(ang)
        cands[f'r{r:.2f} {ang:+d}deg z{z:.2f}'] = (-r * np.cos(a), -r * np.sin(a), z)
    if QUICK:
        cands = dict(list(cands.items())[:4])
    rows = {}
    for name, pos in cands.items():
        t1 = time.time()
        pos = np.array(pos, float)
        fr_tune = [visible(pos, t["fruit"], t["wood"], t["fol"], sk_park, ARM_R_SIM) for t in tune]
        o = best_orient(pos, tune, fr_tune)
        c = cam(pos, *o)
        fr = [visible(pos, t["fruit"], t["wood"], t["fol"], sk_park, ARM_R_SIM) for t in test]
        pt = per_tree_det(test, fr, c)
        dist = np.median(np.concatenate([np.linalg.norm(t["fruit"][t["usable"]] - pos, axis=1) for t in test]))
        cl = clearance(pos, sks)
        rows[name] = dict(pos=pos.tolist(), tilt=o[0], pan=o[1], det=share(pt), pt=pt.tolist(),
                          dist=float(dist), clear=cl, net_fp=in_net_footprint(pos), fr=fr)
        print(f"{name:22s} pos ({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:.2f}) tilt {o[0]:2d} pan {o[1]:+3d} | "
              f"detected {share(pt):5.1f}% | median dist {dist:.2f} m | arm clearance {cl:.2f} m"
              f"{' IN NET FOOTPRINT' if in_net_footprint(pos) else ''} [{time.time() - t1:.0f} s]", flush=True)

    cur = rows['current']; cur_pt = np.array(cur['pt'])
    # current position with its R32 orientation, for the record
    c_r32 = cam(CUR_POS, CUR['tilt_deg'], CUR['pan_deg'])
    pt_r32 = per_tree_det(test, cur['fr'], c_r32)
    print(f"\ncurrent mount as configured (tilt {CUR['tilt_deg']:.0f}, pan {CUR['pan_deg']:.0f}): {share(pt_r32):.1f}%; "
          f"re-tuned (tilt {cur['tilt']}, pan {cur['pan']}): {cur['det']:.1f}%")
    d, lo, hi = paired(cur_pt, pt_r32)
    retune = d >= GAIN_PTS and lo > 0
    print(f"  re-tune alone: {d:+.1f} ({lo:+.1f} to {hi:+.1f}) -> "
          + ('ADOPT re-tune' if retune else 'keep the configured tilt / pan'))
    if not retune:                     # report the current mount as it is configured from here on
        rows['current'].update(tilt=CUR['tilt_deg'], pan=CUR['pan_deg'], det=share(pt_r32), pt=pt_r32.tolist())
        cur_pt = pt_r32

    print('\nPRE-SET RULE vs the current mount as configured (gain >= 3 points with CI > 0, clearance >= 0.20 m, '
          'outside the net, median distance <= 1.25 x current):')
    ok = []
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]['det']):
        d, lo, hi = paired(np.array(r['pt']), pt_r32)
        r.update(gain=d, lo=lo, hi=hi)
        passes = (d >= GAIN_PTS and lo > 0, r['clear'] >= MIN_CLEAR and not r['net_fp'],
                  r['dist'] <= DIST_RATIO * cur['dist'])
        r['passes'] = passes
        if all(passes) and name != 'current':
            ok.append(name)
        print(f"  {name:22s} {r['det']:5.1f}%  {d:+5.1f} ({lo:+.1f} to {hi:+.1f})  gain {'Y' if passes[0] else 'n'} "
              f"clear {'Y' if passes[1] else 'n'} ({r['clear']:.2f}) dist {'Y' if passes[2] else 'n'} ({r['dist']:.2f})")
    win = max(ok, key=lambda k: rows[k]['det']) if ok else None
    print('\nDECISION (pre-set): ' + (f"MOVE the camera to {win} {tuple(round(v, 3) for v in rows[win]['pos'])}, "
                                     f"tilt {rows[win]['tilt']}, pan {rows[win]['pan']}" if win else
                                     'KEEP the current position (no candidate passes all three tests)'))

    # arm effect at park (no arm vs arm, both radii) and the net's effect, for the current mount and the winner
    show = ['current'] + ([win] if win else [])
    print('\nWHAT THE ARM AND THE NET COST (test trees, detected share of usable fruit):')
    for name in show:
        r = rows[name]; pos = np.array(r['pos']); c = cam(pos, r['tilt'], r['pan'])
        res = {}
        for lab, arm, ar, net in (('no arm, no net', None, 0, False), ('no arm, net', None, 0, True),
                                  ('arm at park r 0.054 (real), net', sk_park, ARM_R_REAL, True),
                                  ('arm at park r 0.07 (sim), net', sk_park, ARM_R_SIM, True),
                                  ('arm at home r 0.07, net', sk_home, ARM_R_SIM, True)):
            fr = r['fr'] if (arm is sk_park and ar == ARM_R_SIM and net) else \
                [visible(pos, t["fruit"], t["wood"], t["fol"], arm, ar, net) for t in test]
            res[lab] = share(per_tree_det(test, fr, c))
        r['costs'] = res
        print(f"  {name}: " + ' | '.join(f'{k} {v:.1f}%' for k, v in res.items()))

    # park-pose variants (REPORT ONLY): shoulder pan turned, and home
    print('\nPARK-POSE VARIANTS (report only; changing park / deposit changes every full-knowledge result):')
    for name in show:
        r = rows[name]; pos = np.array(r['pos']); c = cam(pos, r['tilt'], r['pan'])
        base = r['det']
        for dpan in (-30, -15, 15, 30):
            q = PARK.copy(); q[0] += np.deg2rad(dpan)
            sk = vm.ur5e_skeleton(q)
            fr = [visible(pos, t["fruit"], t["wood"], t["fol"], sk, ARM_R_SIM) for t in test]
            pt = per_tree_det(test, fr, c)
            d, lo, hi = paired(pt, np.array(r['pt']))
            print(f"  {name}: park with shoulder pan {dpan:+d} deg: {share(pt):.1f}% ({d:+.1f}, {lo:+.1f} to {hi:+.1f}) "
                  f"vs park {base:.1f}%")

    # in-canopy postures under fruit to fruit (looks after each pick): hidden by the arm, current vs winner
    print('\nUNDER FRUIT TO FRUIT, looks after a pick (arm in the canopy; 120 post-pick postures x 25 test trees):')
    d = np.load(os.path.expanduser('~/agri_ws/experiment_results/demos_nearest_v8d.npz'))
    qe = d['next_obs'][d['rew'] > 0, 283:289].astype(float)
    idx = np.random.default_rng(0).choice(len(qe), min(120, len(qe)), replace=False)
    sub = test[:25]
    for name in show:
        r = rows[name]; pos = np.array(r['pos']); c = cam(pos, r['tilt'], r['pan'])
        base = share(per_tree_det(sub, [visible(pos, t["fruit"], t["wood"], t["fol"], None, 0) for t in sub], c))
        vals = []
        for i in idx[: (120 if not QUICK else 6)]:
            sk = vm.ur5e_skeleton(qe[i])
            vals.append(share(per_tree_det(sub, [visible(pos, t["fruit"], t["wood"], t["fol"], sk, ARM_R_SIM) for t in sub], c)))
        r['in_canopy'] = dict(no_arm=base, mean=float(np.mean(vals)), p10=float(np.percentile(vals, 10)))
        print(f"  {name}: detected without the arm {base:.1f}%, with the arm in the canopy mean {np.mean(vals):.1f}% "
              f"(10th pct {np.percentile(vals, 10):.1f}%)")

    for r in rows.values():
        r.pop('fr', None)
    json.dump(dict(rule=dict(gain_pts=GAIN_PTS, min_clear=MIN_CLEAR, dist_ratio=DIST_RATIO), current=CUR,
                   configured_det=share(pt_r32), decision=win, rows=rows, quick=QUICK),
              open(OUT if not QUICK else OUT.replace('.json', '_quick.json'), 'w'), indent=1, default=float)
    print(f'\nsaved {OUT if not QUICK else OUT.replace(".json", "_quick.json")}; total {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
