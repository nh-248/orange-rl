#!/usr/bin/env python3
"""V2b extension (user, 2026-11-15: "i need the position that is going to give me the most
encompassing view"). R80's best mount (-0.90, 0.00, 0.07) sat on the edge of its grid, so the
search is widened (radius to 1.5 m, bearings every 10 deg, heights 0.07-0.25 m) with the same
model, trees, tuning and tests as camera_park_recheck.py.

PRE-SET RULE (before any number of this extension):
  "most encompassing" = the most usable fruit DETECTED at the first look (arm at park), which is
  what the robot can act on, AND the whole usable canopy in the frame: in-view share of usable
  fruit >= 95%. Same tests as R80: arm clearance >= 0.20 m, outside the net, median camera-fruit
  distance <= 1.25 x the current mount's (D435i depth error ~ d^2). Among the candidates that
  pass, the highest detected share wins; if it is within 1.0 point of R80's winner, R80's winner
  stays (the closer, already-checked spot)."""
import sys, os, json, itertools, time
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import numpy as np
import camera_park_recheck as C

OUT = os.path.expanduser('~/agri_ws/experiment_results/env6-R61/v2b_camera_park_extend.json')
R80_WIN = (-0.90, 0.0, 0.07)
IN_VIEW_MIN, TIE_PTS = 95.0, 1.0


def in_view_share(trees, c):
    n = v = 0
    for t in trees:
        u = t['usable']
        v += (c.in_view(t['fruit'], C.R_FRUIT) & u).sum(); n += u.sum()
    return 100 * v / max(n, 1)


def main():
    t0 = time.time()
    tune = [C.tree(s) for s in range(1000, 1040)]
    test = [C.tree(s) for s in range(150)]
    sk_park = C.vm.ur5e_skeleton(C.PARK)
    sks = [C.vm.ur5e_skeleton(q) for q in C.arm_postures()]
    cands = {'current': tuple(C.CUR_POS), 'R80 winner': R80_WIN}
    for r, ang, z in itertools.product((0.80, 0.90, 1.00, 1.10, 1.20, 1.35, 1.50),
                                       (-10, 0, 10, 20), (0.07, 0.15, 0.25)):
        a = np.deg2rad(ang)
        cands[f'r{r:.2f} {ang:+d}deg z{z:.2f}'] = (-r * np.cos(a), -r * np.sin(a), z)
    rows = {}
    for name, pos in cands.items():
        pos = np.array(pos, float)
        fr_tune = [C.visible(pos, t['fruit'], t['wood'], t['fol'], sk_park, C.ARM_R_SIM) for t in tune]
        o = (C.CUR['tilt_deg'], C.CUR['pan_deg']) if name == 'current' else C.best_orient(pos, tune, fr_tune)
        c = C.cam(pos, *o)
        fr = [C.visible(pos, t['fruit'], t['wood'], t['fol'], sk_park, C.ARM_R_SIM) for t in test]
        pt = C.per_tree_det(test, fr, c)
        dist = float(np.median(np.concatenate([np.linalg.norm(t['fruit'][t['usable']] - pos, axis=1) for t in test])))
        rows[name] = dict(pos=pos.tolist(), tilt=o[0], pan=o[1], det=C.share(pt), pt=pt,
                          inview=in_view_share(test, c), dist=dist, clear=C.clearance(pos, sks),
                          net_fp=C.in_net_footprint(pos))
        r = rows[name]
        print(f"{name:22s} ({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:.2f}) tilt {o[0]:2.0f} pan {o[1]:+3.0f} | detected {r['det']:5.1f}% "
              f"| in view {r['inview']:5.1f}% | dist {dist:.2f} m | clearance {r['clear']:.2f} m", flush=True)
    cur = rows['current']
    print(f"\nPRE-SET RULE: in view >= {IN_VIEW_MIN:.0f}%, clearance >= {C.MIN_CLEAR} m, outside the net, "
          f"median distance <= {C.DIST_RATIO} x {cur['dist']:.2f} = {C.DIST_RATIO * cur['dist']:.2f} m; then the most detected")
    ok = []
    for name, r in sorted(rows.items(), key=lambda kv: -kv[1]['det']):
        d, lo, hi = C.paired(r['pt'], cur['pt'])
        p = (r['inview'] >= IN_VIEW_MIN, r['clear'] >= C.MIN_CLEAR and not r['net_fp'], r['dist'] <= C.DIST_RATIO * cur['dist'])
        r.update(gain=d, lo=lo, hi=hi, passes=p)
        if all(p) and name != 'current':
            ok.append(name)
        print(f"  {name:22s} {r['det']:5.1f}% {d:+5.1f} ({lo:+.1f} to {hi:+.1f}) view {'Y' if p[0] else 'n'} ({r['inview']:.0f}%) "
              f"clear {'Y' if p[1] else 'n'} ({r['clear']:.2f}) dist {'Y' if p[2] else 'n'} ({r['dist']:.2f})")
    best = max(ok, key=lambda k: rows[k]['det']) if ok else None
    w = rows['R80 winner']
    if best and best != 'R80 winner':
        d, lo, hi = C.paired(rows[best]['pt'], w['pt'])
        keep = d < TIE_PTS
        print(f"\nbest passing: {best} {rows[best]['det']:.1f}% vs R80 winner {w['det']:.1f}%: {d:+.1f} ({lo:+.1f} to {hi:+.1f})")
        best = 'R80 winner' if keep else best
    print('DECISION (pre-set): ' + (f"{best}: {tuple(round(v, 3) for v in rows[best]['pos'])}, tilt {rows[best]['tilt']}, "
                                    f"pan {rows[best]['pan']}, detected {rows[best]['det']:.1f}%, in view {rows[best]['inview']:.0f}%"
                                    if best else 'no candidate passes'))
    for r in rows.values():
        r['pt'] = np.asarray(r['pt']).tolist()
    json.dump(dict(rule=dict(in_view_min=IN_VIEW_MIN, tie_pts=TIE_PTS, min_clear=C.MIN_CLEAR, dist_ratio=C.DIST_RATIO),
                   decision=best, rows=rows), open(OUT, 'w'), indent=1, default=float)
    print(f'saved {OUT}; {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
