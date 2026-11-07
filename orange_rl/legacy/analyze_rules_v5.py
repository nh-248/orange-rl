#!/usr/bin/env python3
"""
analyze_rules_v5.py -- results ledger R28: the 7 ordering rules in env-v5 (validated post-grasp
retreat + carry recovery) on the 30 validation trees (2026-10-23).

Reads experiment_results/eval_v5/ (eval_baselines_partial_v5.json, health_per_tree.csv,
pose_usage_v5.csv) and experiment_results/eval_v4/ for the env-v4 comparison (same trees, same
census, so identical reachable sets). Prints:
  1. budget calibration: when nearest-first reaches 75 / 80 / 85% of reachable fruit;
  2. every rule paired against nearest-first at 214 s and at the calibrated budget (95% bootstrap,
     20,000 resamples), no-limit clearance, failed options, time per pick;
  3. each rule in env-v5 against itself in env-v4 (cost of the retreat), paired;
  4. retreat / recovery / stuck-tree counts from the health log (LAST row per arm and tree, so
     the trees of an aborted attempt are not counted twice);
  5. run-to-run noise: trees that ran twice under the same rule (aborted attempt + rerun);
  6. pose usage per rule (sides, heights, top poses).
Writes experiment_results/eval_v5/analysis_r28.json.

    python3 analyze_rules_v5.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np

R = os.path.expanduser('~/agri_ws/experiment_results')
V5, V4 = os.path.join(R, 'eval_v5'), os.path.join(R, 'eval_v4')
RULES = ['nearest', 'quickest', 'easiest', 'lam0.5', 'lam1.0', 'keystone', 'random']
N_BOOT = 20000


def clear(c, t):
    return sum(x <= t for x in c['reach_times']) / c['n_reach']


def boot(d, rng):
    b = rng.choice(d, (N_BOOT, len(d))).mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def budget_at(curves, frac):
    for t in np.arange(100.0, 500.0, 1.0):
        if np.mean([clear(c, t) for c in curves]) >= frac:
            return float(t)
    return float('nan')


def main():
    rng = np.random.default_rng(0)
    a5 = json.load(open(os.path.join(V5, 'eval_baselines_partial_v5.json')))['arms']
    a4 = json.load(open(os.path.join(V4, 'eval_baselines_partial_v4.json')))['arms']
    per5 = {a: {c['seed']: c for c in a5[a]['curves'] if c['n_reach']} for a in RULES if a in a5}
    per4 = {a: {c['seed']: c for c in a4[a]['curves'] if c['n_reach']} for a in RULES if a in a4}
    out = {}

    near = list(per5['nearest'].values())
    cal = {f: budget_at(near, f) for f in (0.75, 0.80, 0.85)}
    T_new = cal[0.80]
    print(f"1. BUDGET: nearest-first reaches 75 / 80 / 85% at {cal[0.75]:.0f} / {cal[0.80]:.0f} / {cal[0.85]:.0f} s "
          f"(env-v4: {budget_at(list(per4['nearest'].values()), 0.75):.0f} / "
          f"{budget_at(list(per4['nearest'].values()), 0.80):.0f} / {budget_at(list(per4['nearest'].values()), 0.85):.0f} s)")
    out['budget'] = dict(cal={str(k): v for k, v in cal.items()}, proposed=T_new)

    print(f"\n2. RULES vs nearest-first (env-v5), at 214 s and at {T_new:.0f} s")
    print(f"{'rule':9s} {'@214':>6s} {'vs nearest':>22s} | {'@' + str(int(T_new)):>6s} {'vs nearest':>22s} | "
          f"{'no limit':>8s} {'failed':>7s} {'s/pick':>6s}")
    rows = []
    for a in RULES:
        cs = per5[a]
        seeds = sorted(set(cs) & set(per5['nearest']))
        r = dict(rule=a)
        line = f"{a:9s}"
        for T in (214.0, T_new):
            m = np.array([clear(cs[s], T) for s in seeds])
            d = 100 * (m - np.array([clear(per5['nearest'][s], T) for s in seeds]))
            lo, hi = boot(d, rng) if a != 'nearest' else (0.0, 0.0)
            sig = '*' if (lo > 0 or hi < 0) else ' '
            r[f'clear_{int(T)}'] = 100 * m.mean()
            r[f'diff_{int(T)}'] = (d.mean(), lo, hi)
            line += f" {100 * m.mean():5.1f}% {d.mean():+5.1f} ({lo:+5.1f}..{hi:+5.1f}){sig} |"
        unl = 100 * np.mean([len(cs[s]['reach_times']) / cs[s]['n_reach'] for s in seeds])
        oc = a5[a].get('outcome_frac') or {}
        fail = 100 * (1 - oc.get('picked', 1.0))
        spp = sum(cs[s]['ep_time'] for s in seeds) / max(sum(len(cs[s]['all_times']) for s in seeds), 1)
        r.update(unlimited=unl, failed_options=fail, s_per_pick=spp)
        rows.append(r)
        print(line + f" {unl:7.1f}% {fail:6.1f}% {spp:6.1f}")
    out['rules'] = rows

    print("\n3. COST OF THE RETREAT: each rule env-v5 - env-v4 (paired, same trees and reachable sets)")
    cost = []
    for a in RULES:
        if a not in per4:
            continue
        seeds = sorted(set(per5[a]) & set(per4[a]))
        d = np.array([100 * (clear(per5[a][s], 214.0) - clear(per4[a][s], 214.0)) for s in seeds])
        lo, hi = boot(d, rng)
        pk5 = sum(len(per5[a][s]['all_times']) for s in seeds)
        pk4 = sum(len(per4[a][s]['all_times']) for s in seeds)
        cost.append(dict(rule=a, diff_214=(d.mean(), lo, hi), picks_v5=pk5, picks_v4=pk4))
        print(f"   {a:9s} @214 {d.mean():+5.1f} ({lo:+.1f}..{hi:+.1f})   picks (no limit) v5 {pk5} / v4 {pk4}")
    out['retreat_cost'] = cost

    # 4. health: last row per (arm, tree); rows of an aborted attempt come first
    last, dup = {}, defaultdict(list)
    for r in csv.DictReader(open(os.path.join(V5, 'health_per_tree.csv'))):
        key = (r['arm'], int(r['seed']))
        if key in last:
            dup[key].append(last[key])
        last[key] = r
    tot = Counter()
    stuck = []
    for (arm, seed), r in sorted(last.items()):
        c = json.loads(r['counters'])
        tot.update({k: v for k, v in c.items() if isinstance(v, (int, float))})
        if c.get('recovery_failed') or int(r['failed_plans']) >= 7:
            stuck.append((arm, seed, int(r['failed_plans']), c.get('recovery_failed', 0)))
    picks = tot['deposit_ok'] + tot['deposit_failed']
    keys = ['retreat_ok', 'retreat_skipped', 'retreat_failed', 'recovery_ok', 'recovery_failed',
            'deposit_ok', 'deposit_failed']
    print(f"\n4. HEALTH over {len(last)} tree runs (last row per arm and tree):")
    print("   " + ", ".join(f"{k} {tot[k]}" for k in keys))
    if picks:
        print(f"   retreat executed {100 * tot['retreat_ok'] / picks:.0f}% / skipped as unsafe "
              f"{100 * tot['retreat_skipped'] / picks:.0f}% / no path {100 * tot['retreat_failed'] / picks:.0f}% of carries")
    print(f"   trees with a stuck arm (recovery failed or >= 7 failed plans): {len(stuck)}  {stuck}")
    out['health'] = dict(totals={k: tot[k] for k in keys}, stuck=stuck, tree_runs=len(last))

    # 5. run-to-run noise from trees that ran twice under the same rule
    pairs = [(k, float(v[0]['clear_budget']), float(last[k]['clear_budget']),
              int(v[0]['picked']), int(last[k]['picked'])) for k, v in dup.items()]
    if pairs:
        d = np.array([100 * (b - a) for _, a, b, _, _ in pairs])
        same_picks = sum(p1 == p2 for *_, p1, p2 in pairs)
        print(f"\n5. RUN-TO-RUN NOISE: {len(pairs)} trees ran twice ({pairs[0][0][0]}), same code, two sessions:")
        print(f"   per-tree clearance at 214 s: mean difference {d.mean():+.1f}, mean |difference| {np.abs(d).mean():.1f} "
              f"points, SD {d.std(ddof=1):.1f}; same number of fruit picked on {same_picks} of {len(pairs)} trees")
        out['noise'] = dict(n=len(pairs), mean_diff=float(d.mean()), mean_abs=float(np.abs(d).mean()),
                            sd=float(d.std(ddof=1)), same_picks=same_picks)

    print("\n6. POSE USAGE (% of the pose selector's decisions)")
    pu = list(csv.DictReader(open(os.path.join(V5, 'pose_usage_v5.csv'))))
    names = [f"p{k}" for k in range(12)] + ["skip"]
    for r in pu:
        top = sorted(((float(r[f'share_{n}']), n) for n in names), reverse=True)[:3]
        print(f"   {r['arm']:9s} sides: robot {r['side_-y (robot)']}%, +x {r['side_+x']}%, -x {r['side_-x']}%, "
              f"far {r['side_+y (far)']}% | heights: below {r['height_below']}%, above {r['height_above']}%, "
              f"level {r['height_level']}% | top {', '.join(f'{n} {s:.0f}%' for s, n in top)}")
    out['poses'] = pu
    json.dump(out, open(os.path.join(V5, 'analysis_r28.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
