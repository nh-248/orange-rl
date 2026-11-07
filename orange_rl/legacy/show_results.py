#!/usr/bin/env python3
"""
show_results.py

Reads ~/agri_ws/experiment_results/results.json (written incrementally by
run_experiments.py) and prints a clean, paper-ready comparison table.
Safe to run at ANY time, even while run_experiments.py is still running
in another terminal -- it just shows whatever cells have completed so far.

Usage:
    python3 show_results.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import os
import json

RESULTS_PATH = os.path.expanduser('~/agri_ws/experiment_results/results.json')


def load_results():
    if not os.path.exists(RESULTS_PATH):
        print(f'No results file found yet at {RESULTS_PATH}')
        print('(run_experiments.py saves after every completed cell -- '
              'check back once the first cell finishes)')
        return []
    with open(RESULTS_PATH) as f:
        return json.load(f)


def fmt_row(label, cells):
    if not cells:
        return f'{label:<22} | {"no data yet":<40}'
    cleared = [c['oranges_cleared_mean'] for c in cells]
    cleared_std = [c['oranges_cleared_std'] for c in cells]
    ep_len = [c['ep_len_mean'] for c in cells]
    overhead = [c['masking_overhead_s_mean'] for c in cells]
    train_s = [c['train_seconds'] for c in cells]
    n = len(cells)

    avg_cleared = sum(cleared) / n
    avg_ep_len = sum(ep_len) / n
    avg_overhead = sum(overhead) / n
    avg_train_min = (sum(train_s) / n) / 60.0

    return (f'{label:<22} | n_seeds={n:<2} | '
            f'cleared={avg_cleared:5.2f} | '
            f'ep_len={avg_ep_len:5.2f} | '
            f'mask_overhead={avg_overhead:5.2f}s | '
            f'avg_train={avg_train_min:7.1f} min')


def main():
    results = load_results()
    if not results:
        return

    print(f'\nLoaded {len(results)} completed (condition, seed) cells from:')
    print(f'  {RESULTS_PATH}\n')

    # ── Group by condition label ──────────────────────────────────
    by_condition = {}
    for r in results:
        by_condition.setdefault(r['condition'], []).append(r)

    print('=' * 90)
    print('CORE 1: MASKED vs UNMASKED  (gamma=0.95)')
    print('=' * 90)
    print(fmt_row('masked', by_condition.get('masked', [])))
    print(fmt_row('unmasked', by_condition.get('unmasked', [])))

    print()
    print('=' * 90)
    print('CORE 2: GAMMA CONTRAST  (masked)')
    print('=' * 90)
    for label, cells in sorted(by_condition.items()):
        if label.startswith('gamma_'):
            print(fmt_row(label, cells))

    print()
    print('=' * 90)
    print('PER-SEED DETAIL')
    print('=' * 90)
    for r in results:
        print(f'  {r["condition"]:<10} seed={r["seed"]} gamma={r["gamma"]:<5} '
              f'cleared={r["oranges_cleared_mean"]:.2f}±{r["oranges_cleared_std"]:.2f} '
              f'ep_len={r["ep_len_mean"]:.2f} '
              f'succ={r["successes"]} skip={r["skips"]} coll={r["collisions"]} '
              f'mask_overhead={r["masking_overhead_s_mean"]:.2f}s '
              f'train={r["train_seconds"]/60:.1f}min')

    print()
    expected_core = 4 + 4  # 2 conditions x 2 seeds + 2 gammas x 2 seeds (rescoped)
    print(f'Progress: {len(results)} cells completed '
          f'(expect {expected_core} for rescoped CORE 1+2)')


if __name__ == '__main__':
    main()
