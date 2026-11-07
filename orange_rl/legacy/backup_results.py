#!/usr/bin/env python3
"""
backup_results.py

Archives everything from this round of cluster-environment experiments
into a single timestamped folder, so nothing is lost when starting a
fresh chat / continuing later:

    ~/agri_ws/experiment_results_archive/<timestamp>/
        results.json
        results.csv
        plots/                  (PNGs from plot_results.py)
        cluster_orange_approach_env.py   (the exact env version used)
        run_experiments.py              (the exact config used)
        SUMMARY.md                      (auto-generated text summary)

Usage:
    python3 backup_results.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import os
import json
import shutil
from datetime import datetime

HOME = os.path.expanduser('~')
SRC_RESULTS = os.path.join(HOME, 'agri_ws/experiment_results')
SRC_ENV = os.path.join(HOME, 'agri_ws/src/orange_rl/orange_rl/cluster_orange_approach_env.py')
SRC_RUNNER = os.path.join(HOME, 'agri_ws/src/orange_rl/orange_rl/legacy/run_experiments.py')
ARCHIVE_ROOT = os.path.join(HOME, 'agri_ws/experiment_results_archive')


def write_summary(results, out_path):
    lines = []
    lines.append(f'# Experiment Results Snapshot — {datetime.now().isoformat()}\n')
    lines.append(f'Total completed (condition, seed) cells: {len(results)}\n')

    by_cond = {}
    for r in results:
        by_cond.setdefault(r['condition'], []).append(r)

    lines.append('\n## Per-condition averages\n')
    lines.append('| Condition | n_seeds | cleared (mean±std) | ep_len | mask_overhead(s) | train(min) |')
    lines.append('|---|---|---|---|---|---|')
    for cond, cells in sorted(by_cond.items()):
        cleared = [c['oranges_cleared_mean'] for c in cells]
        cleared_std = [c['oranges_cleared_std'] for c in cells]
        ep_len = [c['ep_len_mean'] for c in cells]
        overhead = [c['masking_overhead_s_mean'] for c in cells]
        train_s = [c['train_seconds'] for c in cells]
        n = len(cells)
        lines.append(
            f'| {cond} | {n} | {sum(cleared)/n:.2f}±{sum(cleared_std)/n:.2f} | '
            f'{sum(ep_len)/n:.2f} | {sum(overhead)/n:.2f} | {(sum(train_s)/n)/60:.1f} |'
        )

    lines.append('\n## Per-seed detail\n')
    lines.append('| Condition | Seed | Gamma | Cleared | Ep_len | Succ | Skip | Coll | Mask OH(s) | Train(min) |')
    lines.append('|---|---|---|---|---|---|---|---|---|---|')
    for r in results:
        lines.append(
            f'| {r["condition"]} | {r["seed"]} | {r["gamma"]} | '
            f'{r["oranges_cleared_mean"]:.2f}±{r["oranges_cleared_std"]:.2f} | '
            f'{r["ep_len_mean"]:.2f} | {r["successes"]} | {r["skips"]} | '
            f'{r["collisions"]} | {r["masking_overhead_s_mean"]:.2f} | '
            f'{r["train_seconds"]/60:.1f} |'
        )

    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))


def main():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    dest = os.path.join(ARCHIVE_ROOT, timestamp)
    os.makedirs(dest, exist_ok=True)

    # ── Copy results.json / results.csv ─────────────────────────
    copied = []
    for fname in ('results.json', 'results.csv'):
        src = os.path.join(SRC_RESULTS, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dest, fname))
            copied.append(fname)

    # ── Copy plots/ directory if it exists ──────────────────────
    plots_src = os.path.join(SRC_RESULTS, 'plots')
    if os.path.isdir(plots_src):
        shutil.copytree(plots_src, os.path.join(dest, 'plots'))
        copied.append('plots/')

    # ── Copy the exact code versions used ───────────────────────
    for src in (SRC_ENV, SRC_RUNNER):
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dest, os.path.basename(src)))
            copied.append(os.path.basename(src))

    # ── Write a human-readable summary ──────────────────────────
    results_path = os.path.join(SRC_RESULTS, 'results.json')
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
        write_summary(results, os.path.join(dest, 'SUMMARY.md'))
        copied.append('SUMMARY.md')

    print(f'Backup complete: {dest}')
    print('Copied:')
    for c in copied:
        print(f'  - {c}')
    if not copied:
        print('  (nothing found to copy -- check paths at top of script)')


if __name__ == '__main__':
    main()
