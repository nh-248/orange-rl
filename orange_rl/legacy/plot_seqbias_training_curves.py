#!/usr/bin/env python3
"""
plot_seqbias_training_curves.py

Reads TensorBoard event logs already written by run_seqbias_experiments.py
and produces an aggregated training-curve figure (mean +/- std across
seeds, per lambda condition) -- NOT a raw 50-lines-tangled TensorBoard
screenshot.

READ-ONLY / SAFE TO RUN ANYTIME:
Only reads existing .tfevents files from disk and writes a plot. Does NOT
touch ROS/Gazebo/MoveIt in any way -- safe to run concurrently with
run_seqbias_experiments.py, including while it's mid-run. TensorBoard's
event-file format is designed to be read while still being written to
(that's how live monitoring works), so there is no risk of interference
or corruption either direction.

TWO LOG LAYOUTS HANDLED:
  1. NEW per-run folders (tb_lambda{L}_g{G}_s{S}/) -- created by cells
     run AFTER the tensorboard_log edit. Directly mapped from the folder
     name -- no ambiguity.
  2. OLD shared folder (tb/DQN_1, tb/DQN_2, ...) -- created by cells run
     BEFORE the edit. These carry NO metadata linking run number to
     (lambda, seed); SB3 just numbers them in training-start order. This
     script matches them CHRONOLOGICALLY against completed rows in
     results_seqbias_lambda_sweep.csv. If the run-folder count and CSV
     row count don't match exactly (e.g. a cell is still in progress),
     it REFUSES to guess and skips old-layout matching entirely, rather
     than risk mislabeling a curve.

USAGE:
    python3 plot_seqbias_training_curves.py

Produces: seqbias_training_curves.png in ~/agri_ws/experiment_results/
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import os
import glob
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')   # no display needed -- safe in a plain terminal / over SSH
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

OUT_DIR = os.path.expanduser('~/agri_ws/experiment_results')
OLD_TB_DIR = os.path.join(OUT_DIR, 'tb')          # shared folder, pre-edit runs
CSV_PATH = os.path.join(OUT_DIR, 'results_seqbias_lambda_sweep.csv')
TAG = 'rollout/ep_rew_mean'
OUT_FIG = os.path.join(OUT_DIR, 'seqbias_training_curves.png')


def load_scalar(run_dir, tag=TAG):
    """Returns (steps, values) for one TensorBoard run directory, or
    (None, None) if the tag isn't present (e.g. run too short so far)."""
    try:
        ea = EventAccumulator(run_dir)
        ea.Reload()
        if tag not in ea.Tags().get('scalars', []):
            return None, None
        events = ea.Scalars(tag)
        steps = np.array([e.step for e in events])
        values = np.array([e.value for e in events])
        return steps, values
    except Exception as e:
        print(f'  [warn] could not read {run_dir}: {e}')
        return None, None


def find_new_layout_runs():
    """NEW per-run folders: tb_lambda{L}_g{G}_s{S}/. Returns
    {lambda_value: [(seed, run_dir), ...]}."""
    groups = {}
    pattern = os.path.join(OUT_DIR, 'tb_lambda*_g*_s*')
    for run_dir in sorted(glob.glob(pattern)):
        base = os.path.basename(run_dir)
        try:
            parts = base.replace('tb_lambda', '').split('_g')
            lam = float(parts[0])
            seed = int(parts[1].split('_s')[1])
        except Exception:
            print(f'  [skip] could not parse run folder name: {base}')
            continue
        groups.setdefault(lam, []).append((seed, run_dir))
    return groups


def find_old_layout_runs():
    """OLD shared folder: tb/DQN_1, tb/DQN_2, ... matched CHRONOLOGICALLY
    against completed CSV rows. Refuses to guess if counts don't match."""
    if not os.path.isdir(OLD_TB_DIR) or not os.path.exists(CSV_PATH):
        return {}

    run_dirs = sorted(
        glob.glob(os.path.join(OLD_TB_DIR, 'DQN_*')),
        key=lambda p: os.path.getctime(p)
    )
    with open(CSV_PATH, newline='') as f:
        rows = list(csv.DictReader(f))

    if len(run_dirs) != len(rows):
        print(f'  [warn] {len(run_dirs)} old-layout run folders vs '
              f'{len(rows)} CSV rows -- counts do not match '
              f'(a cell may still be mid-run). Skipping OLD-layout '
              f'matching entirely rather than guessing.')
        return {}

    groups = {}
    for row, run_dir in zip(rows, run_dirs):
        try:
            lam = float(row['occlusion_lambda'])
            seed = int(row['seed'])
        except (KeyError, ValueError):
            continue
        groups.setdefault(lam, []).append((seed, run_dir))
        print(f'  [matched, best-effort] {os.path.basename(run_dir)} -> '
              f'lambda={lam} seed={seed} '
              f'(spot-check against that row\'s train_seconds if unsure)')
    return groups


def merge_groups(a, b):
    for lam, entries in b.items():
        a.setdefault(lam, []).extend(entries)
    return a


def aggregate_and_plot(groups):
    if not groups:
        print('No runs found to plot.')
        return

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.viridis(np.linspace(0, 0.9, max(len(groups), 1)))

    for color, (lam, entries) in zip(colors, sorted(groups.items())):
        curves = []
        for seed, run_dir in entries:
            steps, values = load_scalar(run_dir)
            if steps is None or len(steps) < 2:
                print(f'  [skip] no usable "{TAG}" data in {run_dir}')
                continue
            curves.append((steps, values))

        if not curves:
            print(f'  [skip] lambda={lam}: no usable runs')
            continue

        min_step = max(c[0].min() for c in curves)
        max_step = min(c[0].max() for c in curves)
        if max_step <= min_step:
            print(f'  [skip] lambda={lam}: curves do not overlap in step range')
            continue
        grid = np.linspace(min_step, max_step, 200)

        interpolated = np.stack([
            np.interp(grid, steps, values) for steps, values in curves
        ])
        mean = interpolated.mean(axis=0)
        std = interpolated.std(axis=0)

        ax.plot(grid, mean, label=f'lambda={lam} (n={len(curves)} seeds)', color=color)
        ax.fill_between(grid, mean - std, mean + std, color=color, alpha=0.15)

    ax.set_xlabel('Training timestep')
    ax.set_ylabel(TAG)
    ax.set_title('Occlusion-lambda sweep: training reward (mean +/- std across seeds)')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150)
    print(f'\n[saved] {OUT_FIG}')


def main():
    print('Scanning for NEW-layout (per-run-folder) TensorBoard logs...')
    new_groups = find_new_layout_runs()
    for lam, entries in sorted(new_groups.items()):
        print(f'  lambda={lam}: {len(entries)} run(s) found '
              f'(seeds: {sorted(s for s, _ in entries)})')

    print('\nScanning for OLD-layout (shared-folder) TensorBoard logs...')
    old_groups = find_old_layout_runs()

    groups = merge_groups(new_groups, old_groups)
    if not groups:
        print('\nNo TensorBoard runs found under either layout. Nothing to plot yet.')
        return

    print('\nAggregating and plotting...')
    aggregate_and_plot(groups)


if __name__ == '__main__':
    main()
