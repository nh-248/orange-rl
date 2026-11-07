#!/usr/bin/env python3
"""Figure 2 for the full-tree occlusion-lambda ablation.

Reads the TensorBoard logs in tb_fulltree_seqbias/ and plots the training
learning curve (rollout/ep_rew_mean vs timesteps) aggregated across seeds:
one mean line + shaded std band per lambda. This shows the LEARNING DYNAMICS
and the variance-reduction story (bands get tighter as lambda increases).

Handles the restart artifacts: several cells have duplicate run dirs
(lambda{L}_seed{S}_1, _2). For each (lambda, seed) we keep the LONGEST series
(the completed run, not a stalled partial).

Run directly (no build / no ROS needed):
    python3 ~/agri_ws/src/orange_rl/orange_rl/legacy/plot_fulltree_training_curves.py
Optional: pass a scalar tag (default rollout/ep_rew_mean):
    python3 ...plot_fulltree_training_curves.py rollout/ep_len_mean
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import glob
import os
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RESULTS = os.path.expanduser("~/agri_ws/experiment_results")
TB_ROOT = os.path.join(RESULTS, "tb_fulltree_seqbias")
TAG = sys.argv[1] if len(sys.argv) > 1 else "rollout/ep_rew_mean"
OUT = os.path.join(RESULTS, "fig2_training_curves.png")

DIR_RE = re.compile(r"lambda([0-9.]+)_seed([0-9]+)")


def load_series(event_file, tag):
    """Return (steps, values) numpy arrays for `tag`, or None if absent."""
    ea = EventAccumulator(event_file)
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return None
    events = ea.Scalars(tag)
    steps = np.array([e.step for e in events], dtype=float)
    vals = np.array([e.value for e in events], dtype=float)
    return steps, vals


def main():
    # group run dirs by (lambda, seed); for each, keep the longest event series
    best = {}  # (lam, seed) -> (steps, vals)
    for d in sorted(glob.glob(os.path.join(TB_ROOT, "lambda*_seed*"))):
        m = DIR_RE.search(os.path.basename(d))
        if not m:
            continue
        lam, seed = float(m.group(1)), int(m.group(2))
        for ev in glob.glob(os.path.join(d, "events.out.tfevents*")):
            s = load_series(ev, TAG)
            if s is None or len(s[0]) == 0:
                continue
            key = (lam, seed)
            # keep the run that reached the FURTHEST timestep (the completed
            # run, not a stalled partial that logged densely then died).
            if key not in best or s[0][-1] > best[key][0][-1]:
                best[key] = s

    lambdas = sorted({k[0] for k in best})
    if not lambdas:
        print("no series found for tag", TAG)
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(lambdas)))

    for lam, c in zip(lambdas, colors):
        series = [best[k] for k in best if k[0] == lam]
        # common timestep grid = intersection range, resampled
        max_start = max(s[0][0] for s in series)
        min_end = min(s[0][-1] for s in series)
        grid = np.linspace(max_start, min_end, 100)
        stacked = np.array([np.interp(grid, s[0], s[1]) for s in series])
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0)
        ax.plot(grid, mean, color=c, linewidth=2,
                label=f"$\\lambda$={lam:g}  (n={len(series)})")
        ax.fill_between(grid, mean - std, mean + std, color=c, alpha=0.2)

    ax.set_xlabel("Training timesteps")
    ax.set_ylabel(TAG)
    ax.set_title("Full-tree training curves by occlusion-bias $\\lambda$\n"
                 "(mean line, $\\pm$std band across seeds)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT, "| tag:", TAG)


if __name__ == "__main__":
    main()
