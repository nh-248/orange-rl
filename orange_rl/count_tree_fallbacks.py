#!/usr/bin/env python3
"""
count_tree_fallbacks.py -- how often does the tree generator give up and spawn the FLAT
CLUSTER (no tree) instead of a botanical tree? Resets only: no training, no picking.

After MAX_TREE_ATTEMPTS (8) rejected layouts, ClusterFullTreeEnv._spawn_cluster falls back
to the old flat cluster for that episode. This script resets the SAME env the low-level
trainer uses on given seeds and reports, per seed, whether it fell back, plus WHY layouts
were rejected (home-pose collision, deposit pose blocked, no fruit, none in reach, trunk).

A tree depends only on the reset seed (the generator uses only the env's seeded RNG), so
--seeds 9000-9029 reproduces the trainer's 30 held-out EVAL trees (EVAL_SEED_BASE 9000).
Caveat: MoveIt's validity answers are deterministic, but the deposit IK is solved once per
session, so a borderline 'deposit blocked' verdict could differ between sessions.

  --seeds 9000-9029     explicit seeds (range a-b and/or comma list), one reset each
  --consecutive 50      N resets in a row WITHOUT reseeding after --start-seed (default 0):
                        reproduces the start of a training run's tree sequence -> rate
                        estimate for training episodes
  --apply-to FILE.json  recompute a trainer results JSON (results_lowlevel_v2.json) on REAL
                        trees only, using this run's per-seed flags (needs --seeds matching
                        the eval seeds, i.e. 9000-9029 for 30 eval trees)

Launch (Gazebo + MoveIt as for training; nothing else using them):
  python3 count_tree_fallbacks.py --seeds 9000-9029 \
      --apply-to ~/agri_ws/experiment_results/results_lowlevel_v2.json
  python3 count_tree_fallbacks.py --consecutive 50
"""
import argparse
import csv
import json
import os
import time

import numpy as np

OUT_DIR = os.path.expanduser('~/agri_ws/experiment_results')


def parse_seeds(text):
    seeds = []
    for part in text.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            seeds.extend(range(int(a), int(b) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def apply_to_results(path, flags):
    """Real-tree-only numbers for a trainer results JSON, from per-seed fallback flags
    (flags[i] belongs to eval episode i)."""
    rows = json.load(open(os.path.expanduser(path)))
    for r in rows:
        cl, re_, ts = (r.get('per_episode_cleared'), r.get('per_episode_reachable'),
                       r.get('per_episode_time_s'))
        if not (cl and re_ and ts) or len(cl) != len(flags):
            print(f'  [apply-to] row seed={r.get("seed")}: per-episode lists missing or '
                  f'{len(cl or [])} episodes vs {len(flags)} seeds -> skipped')
            continue
        tr = [i for i, f in enumerate(flags) if not f]
        # reachable fruit that were picked (older result files lack the list: cap at the
        # reachable count, since a tree can also yield a fruit the census called unreachable)
        cr = r.get('per_episode_cleared_reachable') or [min(c, n) for c, n in zip(cl, re_)]
        reach = [cr[i] / re_[i] for i in tr if re_[i] > 0]
        t = sum(ts[i] for i in tr)
        print(f'  [apply-to] {r.get("model")} seed={r.get("seed")}: '
              f'{len(flags) - len(tr)}/{len(flags)} eval trees were fallbacks')
        print(f'      all eval trees : reachable {100 * r["mean_episode_reachable_clearance"]:.0f}%  '
              f'time/tree {r["ep_time_s_mean"]:.0f} s  picks/min {r["picks_per_min"]:.2f}')
        print(f'      real trees only: reachable {100 * np.mean(reach) if reach else 0:.0f}%  '
              f'time/tree {np.mean([ts[i] for i in tr]) if tr else 0:.0f} s  '
              f'picks/min {60.0 * sum(cl[i] for i in tr) / t if t else 0:.2f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--consecutive', type=int, default=0)
    ap.add_argument('--start-seed', type=int, default=0)
    ap.add_argument('--apply-to', default=None)
    args = ap.parse_args()
    if not args.seeds and not args.consecutive:
        ap.error('give --seeds and/or --consecutive')

    import rclpy
    from orange_rl.cluster_full_tree_seqbias_env import ClusterFullTreeSeqBiasEnv
    rclpy.init()
    env = ClusterFullTreeSeqBiasEnv(use_ik_mask=True, with_foliage=True, occlusion_lambda=0.0)

    rows = []

    def one(label, seed):
        t0 = time.time()
        env.reset(seed=seed)
        fb = bool(getattr(env, 'tree_fallback', False))
        n = len(env.oranges)
        n_reach = sum(1 for o in env.oranges if o.get('reachable_from_home', False))
        rows.append(dict(mode=label, seed='' if seed is None else seed, fallback=int(fb),
                         attempts=int(getattr(env, 'tree_attempts', 0)), fruit=n,
                         reachable=n_reach, reset_s=round(time.time() - t0, 1)))
        print(f'  {label} seed={rows[-1]["seed"]!s:>5}: '
              f'{"FALLBACK (flat cluster)" if fb else "tree"}  attempts={rows[-1]["attempts"]}  '
              f'fruit={n}  reachable={n_reach}  ({rows[-1]["reset_s"]} s)')

    flags = []
    if args.seeds:
        seeds = parse_seeds(args.seeds)
        print(f'=== {len(seeds)} seeded resets ===')
        for s in seeds:
            one('seeded', s)
            flags.append(bool(rows[-1]['fallback']))
    if args.consecutive:
        print(f'=== {args.consecutive} consecutive resets after seed {args.start_seed} '
              f'(training-like sequence) ===')
        one('consecutive', args.start_seed)
        for _ in range(args.consecutive - 1):
            one('consecutive', None)

    print('\n===== SUMMARY =====')
    for label in ('seeded', 'consecutive'):
        sub = [r for r in rows if r['mode'] == label]
        if sub:
            k = sum(r['fallback'] for r in sub)
            print(f'{label:>12}: {k}/{len(sub)} fallbacks ({100 * k / len(sub):.0f}%)'
                  + (f'  -> seeds {[r["seed"] for r in sub if r["fallback"]]}' if k else ''))
    print(f'layout rejections (all resets): {getattr(env, "spawn_stats", {})}')

    tag = time.strftime('%Y%m%d_%H%M')
    path = os.path.join(OUT_DIR, f'tree_fallbacks_{tag}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'[saved] {path}')

    if args.apply_to and flags:
        apply_to_results(args.apply_to, flags)

    env.close()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
