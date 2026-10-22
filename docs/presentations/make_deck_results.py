#!/usr/bin/env python3
"""Collect the current env-v4 evaluation results for the supervisor deck (2026-10-22).

Reads experiment_results/eval_v4/eval_baselines_partial_v4.json (rules + every evaluated model)
and writes deck_results.json next to this script: for each FINISHED model (30 trees) its
clearance within 214 s and paired difference from nearest-first with a 95% bootstrap interval
(20,000 resamples over trees), plus which models are still pending. build_supervisor_deck.js
reads it, so rebuilding the deck after more models finish updates the results slide.

    python3 make_deck_results.py
"""
import json
import os

import numpy as np

SRC = os.path.expanduser('~/agri_ws/experiment_results/eval_v4/eval_baselines_partial_v4.json')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'deck_results.json')
T = 214.0
# the models of the eval_v7 run, in display order
PLAN = [
    ('hier_v7i_snap_seed0_step0.zip', 'v7i step 0 (pure imitation)'),
    ('hier_v7i_snap_seed0_step500.zip', 'v7i step 500'),
    ('hier_v7i_snap_seed0_step1000.zip', 'v7i step 1,000'),
    ('hier_v7i_snap_seed0_step1500.zip', 'v7i step 1,500'),
    ('hier_v7i_snap_seed0_step2000.zip', 'v7i step 2,000'),
    ('hier_v7i_seed0.zip', 'v7i best (= step 2,500)'),
    ('hier_v7i_final_seed0.zip', 'v7i end of training'),
    ('hier_v7_snap_seed0_step500.zip', 'v7 step 500'),
    ('hier_v7_snap_seed0_step1000.zip', 'v7 step 1,000'),
    ('hier_v7_snap_seed0_step1500.zip', 'v7 step 1,500'),
    ('hier_v7_snap_seed0_step2000.zip', 'v7 step 2,000'),
    ('hier_v7_seed0.zip', 'v7 best (= step 2,500)'),
    ('hier_v7_final_seed0.zip', 'v7 end of training'),
]


def clear(c):
    return sum(t <= T for t in c['reach_times']) / c['n_reach']


def main():
    arms = json.load(open(SRC))['arms']
    near = {c['seed']: clear(c) for c in arms['nearest']['curves'] if c['n_reach']}
    by_file = {k.split(':')[1]: v for k, v in arms.items() if k.startswith('model:')}
    rng = np.random.default_rng(0)
    rows = []
    for fname, label in PLAN:
        v = by_file.get(fname)
        if v is None or len(v['curves']) < 30:
            rows.append(dict(label=label, done=False, trees=0 if v is None else len(v['curves'])))
            continue
        cs = [c for c in v['curves'] if c['n_reach']]
        m = np.array([clear(c) for c in cs])
        n = np.array([near[c['seed']] for c in cs])
        d = 100 * (m - n)
        b = [rng.choice(d, len(d)).mean() for _ in range(20000)]
        rows.append(dict(label=label, done=True, clear=round(100 * m.mean(), 1), diff=round(d.mean(), 1),
                         lo=round(float(np.percentile(b, 2.5)), 1), hi=round(float(np.percentile(b, 97.5)), 1),
                         better=int((d > 0).sum()), worse=int((d < 0).sum()), equal=int((d == 0).sum())))
    nearest = round(100 * np.mean(list(near.values())), 1)
    out = dict(nearest=nearest, n_done=sum(r['done'] for r in rows), n_total=len(rows), rows=rows,
               source=SRC, budget_s=T)
    json.dump(out, open(OUT, 'w'), indent=1)
    print(f'{out["n_done"]} of {out["n_total"]} models finished -> {OUT}')
    for r in rows:
        if r['done']:
            print(f"  {r['label']:30s} {r['clear']:5.1f}%  {r['diff']:+5.1f} ({r['lo']:+.1f} to {r['hi']:+.1f})")


if __name__ == '__main__':
    main()
