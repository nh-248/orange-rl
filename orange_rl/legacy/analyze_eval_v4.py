#!/usr/bin/env python3
"""
analyze_eval_v4.py -- results ledger R26: every arm of the env-v4 evaluation (7 rules, v7i and
v7 snapshots) on the 30 validation trees, paired against nearest-first (2026-10-23).

Reads experiment_results/eval_v4/eval_baselines_partial_v4.json and health_per_tree.csv.
Per arm: clearance within 214 s (headline), paired difference from nearest-first with a 95%
bootstrap interval over trees (20,000 resamples), trees better / worse / equal, clearance with
no time limit, failed-option share, mean time to 80%. Robustness: the same difference without
the trees where EITHER arm had a SEVERE simulator fault on that tree (>= 20 failed plans or
>= 50% of options failed, from the per-tree health log). Also v7i - v7 at matching snapshots,
and a figure of clearance against training snapshot (docs/presentations/snapshot_curve.png).

    python3 analyze_eval_v4.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import csv
import json
import os

import numpy as np

D = os.path.expanduser('~/agri_ws/experiment_results/eval_v4')
FIG = os.path.expanduser('~/agri_ws/src/orange_rl/docs/presentations/snapshot_curve')
T = 214.0
N_BOOT = 20000
SEVERE_PLANS, SEVERE_FRAC = 20, 0.5


def short(arm):
    if not arm.startswith('model:'):
        return arm
    f = arm.split(':')[1].replace('hier_', '').replace('.zip', '')
    f = f.replace('_snap', '').replace('_seed0', '').replace('_step', ' @')
    return {'v7i': 'v7i best (@2500)', 'v7i_final': 'v7i end', 'v7': 'v7 best (@2500)',
            'v7_final': 'v7 end'}.get(f, f)


def clear(c, t=T):
    return sum(x <= t for x in c['reach_times']) / c['n_reach']


def boot(d, rng):
    b = rng.choice(d, (N_BOOT, len(d))).mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    arms = json.load(open(os.path.join(D, 'eval_baselines_partial_v4.json')))['arms']
    severe = {}
    for r in csv.DictReader(open(os.path.join(D, 'health_per_tree.csv'))):
        if int(r['failed_plans']) >= SEVERE_PLANS or float(r['failed_option_frac']) >= SEVERE_FRAC:
            severe.setdefault(r['arm'], set()).add(int(r['seed']))
    per = {a: {c['seed']: c for c in v['curves'] if c['n_reach']} for a, v in arms.items()}
    near = per['nearest']
    rng = np.random.default_rng(0)
    rows = []
    print(f"severe trees (>= {SEVERE_PLANS} failed plans or >= {SEVERE_FRAC:.0%} options failed):")
    for a, s in severe.items():
        print(f"   {short(a):18s} {sorted(s)}")
    print(f"\n{'arm':18s} {'CLEAR@214':>9s} {'vs nearest (95%)':>22s} {'b/w/e':>8s} | "
          f"{'without severe trees':>28s} | {'no limit':>8s} {'failed opt':>10s} {'t80 s':>6s}")
    for a in arms:
        cs = per[a]
        seeds = sorted(set(cs) & set(near))
        m = np.array([clear(cs[s]) for s in seeds])
        d = 100 * (m - np.array([clear(near[s]) for s in seeds]))
        bad = severe.get(a, set()) | severe.get('nearest', set())
        keep = [i for i, s in enumerate(seeds) if s not in bad]
        lo, hi = boot(d, rng) if a != 'nearest' else (0.0, 0.0)
        lo2, hi2 = boot(d[keep], rng) if a != 'nearest' else (0.0, 0.0)
        unl = 100 * np.mean([len(cs[s]['reach_times']) / cs[s]['n_reach'] for s in seeds])
        oc = arms[a].get('outcome_frac') or {}
        fail = 100 * (1 - oc.get('picked', 1.0)) if oc else float('nan')
        r = dict(arm=a, name=short(a), clear=100 * m.mean(), diff=d.mean(), lo=lo, hi=hi,
                 b=int((d > 0).sum()), w=int((d < 0).sum()), e=int((d == 0).sum()),
                 diff_clean=d[keep].mean(), lo_c=lo2, hi_c=hi2, n_clean=len(keep),
                 unlimited=unl, failed=fail, t80=arms[a].get('t80_mean', float('nan')))
        rows.append(r)
        sig = '*' if (lo > 0 or hi < 0) else ' '
        sig2 = '*' if (lo2 > 0 or hi2 < 0) else ' '
        print(f"{r['name']:18s} {r['clear']:8.1f}% {r['diff']:+6.1f} ({lo:+5.1f}..{hi:+5.1f}){sig} "
              f"{r['b']:2d}/{r['w']:2d}/{r['e']:2d} | {r['diff_clean']:+6.1f} ({lo2:+5.1f}..{hi2:+5.1f}){sig2} n={len(keep):2d} | "
              f"{unl:7.1f}% {fail:9.1f}% {r['t80']:6.0f}")

    print("\nv7i - v7 at matching snapshots (paired):")
    pairs = [('500', 'step500'), ('1,000', 'step1000'), ('1,500', 'step1500'), ('2,000', 'step2000'),
             ('best (2,500)', None), ('end', 'final')]
    key = {}
    for a in arms:
        if a.startswith('model:'):
            f = a.split(':')[1]
            key[f] = a
    gap = []
    for lab, tag in pairs:
        if tag is None:
            fa, fb = 'hier_v7i_seed0.zip', 'hier_v7_seed0.zip'
        elif tag == 'final':
            fa, fb = 'hier_v7i_final_seed0.zip', 'hier_v7_final_seed0.zip'
        else:
            fa, fb = f'hier_v7i_snap_seed0_{tag}.zip', f'hier_v7_snap_seed0_{tag}.zip'
        A, B = per[key[fa]], per[key[fb]]
        seeds = sorted(set(A) & set(B))
        d = np.array([100 * (clear(A[s]) - clear(B[s])) for s in seeds])
        lo, hi = boot(d, rng)
        bad = severe.get(key[fa], set()) | severe.get(key[fb], set())
        dk = np.array([100 * (clear(A[s]) - clear(B[s])) for s in seeds if s not in bad])
        lo2, hi2 = boot(dk, rng)
        gap.append((lab, d.mean(), lo, hi))
        print(f"   {lab:13s} {d.mean():+5.1f} ({lo:+.1f}..{hi:+.1f}){'*' if lo > 0 or hi < 0 else ' '}   "
              f"without severe trees {dk.mean():+5.1f} ({lo2:+.1f}..{hi2:+.1f}){'*' if lo2 > 0 or hi2 < 0 else ' '} n={len(dk)}")

    # pooled: mean over the 6 snapshot comparisons, per tree (a summary, not independent)
    json.dump(dict(rows=rows, gap=gap, severe={k: sorted(v) for k, v in severe.items()}),
              open(os.path.join(D, 'analysis_r26.json'), 'w'), indent=1)
    figure(rows)


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = {r['name']: r for r in rows}
    steps = [0, 500, 1000, 1500, 2000, 2500]
    INK, DARK, MID, ORANGE, GRID, MUTED = "#1B2A24", "#1F4E3D", "#2E7D5B", "#E8812A", "#DDE4E0", "#6B7A72"
    fig, ax = plt.subplots(figsize=(12.3, 4.6))
    near = by['nearest']['clear']
    ax.axhline(near, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(-80, near + 0.35, f"nearest-first {near:.1f}%", va="bottom", ha="left", fontsize=10, color=MUTED)
    for lab, prefix, col, mk in [("v7i (imitation start)", "v7i", MID, "o"), ("v7 (from scratch)", "v7", ORANGE, "s")]:
        xs, ys, lo, hi = [], [], [], []
        for s in steps:
            name = f"{prefix} @{s}" if s < 2500 else f"{prefix} best (@2500)"
            if name not in by:
                continue
            r = by[name]
            xs.append(s); ys.append(r['clear'])
            lo.append(near + r['lo']); hi.append(near + r['hi'])
        ax.fill_between(xs, lo, hi, color=col, alpha=0.12, lw=0, zorder=1)
        ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=7, zorder=3, label=lab)
        ax.text(xs[-1] + 40, ys[-1] + (0.6 if prefix == "v7i" else -0.6), lab, color=col, fontsize=10,
                va="center", fontweight="bold")
    ax.set_xlim(-100, 3150); ax.set_xticks(steps)
    ax.set_xticklabels(["0\n(imitation only)" if s == 0 else f"{s:,}" for s in steps])
    ax.set_xlabel("training decisions (snapshot)", fontsize=10, color="#4A5550")
    ax.set_ylabel("reachable fruit picked within 214 s (%)", fontsize=10, color="#4A5550")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors="#4A5550", labelsize=9.5)
    fig.text(0.01, 0.01, "30 validation trees, env-v4, one training seed each. Shaded: 95% bootstrap interval of the paired "
             "difference from nearest-first; where it covers the dashed line, the model is tied with nearest-first.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG + ".png", dpi=300, facecolor="white")
    fig.savefig(FIG + ".pdf", facecolor="white")


if __name__ == '__main__':
    main()
