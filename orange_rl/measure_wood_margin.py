#!/usr/bin/env python3
"""
measure_wood_margin.py -- what a clearance margin around the WOOD (trunk, scaffolds, laterals)
in MoveIt costs in reachability, before committing to it (2026-10-19, results ledger R21).

For each validation tree (reset seeds 9000-9029) the tree is built ONCE with no margin, then the
reachability census is re-run on that same tree with every margin (the wood is re-added to
MoveIt inflated; the tree itself, Gazebo and the fruit stay unchanged). Reported per margin:
  reachable fruit (census: some pose IK-feasible in MoveIt's scene and wood-clear corridor),
  IK-feasible approach poses (sum over fruit),
  trees whose HOME pose would be in collision with the margin (the generator would then
  reject that layout).
Needs Gazebo + MoveIt running. About 30-40 min for 30 trees x 3 margins.

    python3 measure_wood_margin.py [--margins 0,0.005,0.01] [--trees 30]
"""
import os
import sys
import json
import time

import numpy as np
import rclpy

from orange_rl.run_hier_experiments import make_env, load_low_level, LOW_LEVEL_CKPT, EVAL_SEED_BASE, OUT_DIR

MARGINS = ([float(v) for v in sys.argv[sys.argv.index('--margins') + 1].split(',')]
           if '--margins' in sys.argv else [0.0, 0.005, 0.01])
N_TREES = int(sys.argv[sys.argv.index('--trees') + 1]) if '--trees' in sys.argv else 30
OUT = os.path.join(OUT_DIR, 'wood_margin_study.json')


def census(u, margin):
    u.WOOD_MARGIN = margin
    u._update_planning_scene()                 # wood re-added (same ids -> replaced), inflated
    time.sleep(0.5)
    u._census_reachable_from_home()
    reach = sum(1 for o in u.oranges if o.get("reachable_from_home", False))
    poses = int(sum(int(np.sum(o.get("ik_mask", []))) for o in u.oranges))
    home_ok = bool(u._home_state_valid())
    return dict(reachable=reach, ik_poses=poses, home_ok=home_ok,
                reach_ids=[i for i, o in enumerate(u.oranges) if o.get("reachable_from_home", False)])


def main():
    if not rclpy.ok():
        rclpy.init()
    env = make_env(0, load_low_level(LOW_LEVEL_CKPT))
    u = env.unwrapped
    u.CENSUS_CACHE = None                      # always a fresh census
    res = {}
    if os.path.exists(OUT):
        res = json.load(open(OUT)).get('trees', {})
    for k in range(N_TREES):
        seed = EVAL_SEED_BASE + k
        if str(seed) in res and all(f'{m:g}' in res[str(seed)] for m in MARGINS):
            continue
        u.WOOD_MARGIN = 0.0
        env.reset(seed=seed)
        row = dict(n_fruit=len(u.oranges))
        for m in MARGINS:
            row[f'{m:g}'] = census(u, m)
        u.WOOD_MARGIN = 0.0
        u._update_planning_scene()
        res[str(seed)] = row
        json.dump({'margins': MARGINS, 'trees': res}, open(OUT, 'w'), indent=1)
        print(f'tree {seed}: fruit {row["n_fruit"]}  ' + '  '.join(
            f'margin {m * 100:g} cm: reachable {row[f"{m:g}"]["reachable"]}, poses {row[f"{m:g}"]["ik_poses"]}'
            f'{"" if row[f"{m:g}"]["home_ok"] else ", HOME IN COLLISION"}' for m in MARGINS), flush=True)

    print('\n===== WOOD MARGIN: cost in reachability (same trees, census re-run per margin) =====')
    base = f'{MARGINS[0]:g}'
    tr = [res[str(EVAL_SEED_BASE + k)] for k in range(N_TREES) if str(EVAL_SEED_BASE + k) in res]
    R0 = sum(t[base]['reachable'] for t in tr)
    P0 = sum(t[base]['ik_poses'] for t in tr)
    for m in MARGINS:
        key = f'{m:g}'
        R = sum(t[key]['reachable'] for t in tr)
        P = sum(t[key]['ik_poses'] for t in tr)
        lost = sum(len(set(t[base]['reach_ids']) - set(t[key]['reach_ids'])) for t in tr)
        home_bad = sum(1 for t in tr if not t[key]['home_ok'])
        print(f'margin {m * 100:4.1f} cm: reachable {R} / {R0} ({100 * R / max(R0, 1):.1f}%), fruit lost {lost}, '
              f'IK-feasible poses {P} / {P0} ({100 * P / max(P0, 1):.1f}%), trees with home pose in collision {home_bad}')
    print(f'{len(tr)} trees -> {OUT}')
    env.close()


if __name__ == '__main__':
    main()
