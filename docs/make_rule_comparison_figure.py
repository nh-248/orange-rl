#!/usr/bin/env python3
"""Figure: fruit-order rules with full knowledge (results ledger R14).
Left: share of reachable fruit picked over time, one small panel per rule, each against
nearest-first. Right: paired per-tree difference from nearest-first within the time budget,
with 95% bootstrap intervals.
    python3 make_rule_comparison_figure.py [eval_curves.json]
Writes fig_rule_comparison.pdf (vector) and .png (300 dpi).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/agri_ws/experiment_results/eval_curves.json")
# one accent hue for "this rule" (validated categorical slot 1), neutrals for the rest
ACCENT, REF, INK, MUTED, GRID, SURFACE = "#2a78d6", "#52514e", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
NAMES = {"quickest": "Quickest-first", "lam0.5": "Occlusion-weighted, λ = 0.5",
         "keystone": "Keystone-first", "lam1.0": "Occlusion-weighted, λ = 1.0",
         "easiest": "Easiest-first", "random": "Random order (floor)"}
T_MAX = 330.0

d = json.load(open(SRC))
T = float(d["budget_s"])
curves = d["curves"]
grid = np.arange(0.0, T_MAX + 1.0, 2.0)


def mean_curve(arm):
    cs = [c for c in curves[arm] if c["n_reach"]]
    return 100.0 * np.mean([[sum(1 for t in c["reach_times"] if t <= g) / c["n_reach"] for g in grid]
                            for c in cs], axis=0)


def at_budget(arm):
    return np.array([sum(1 for t in c["reach_times"] if t <= T) / c["n_reach"]
                     for c in curves[arm] if c["n_reach"]])


near = at_budget("nearest")
rng = np.random.default_rng(0)
stats = {}
for arm in NAMES:
    diff = 100.0 * (at_budget(arm) - near)
    boot = [rng.choice(diff, len(diff)).mean() for _ in range(20000)]
    stats[arm] = (diff.mean(), *np.percentile(boot, [2.5, 97.5]), 100.0 * at_budget(arm).mean())
order = sorted(NAMES, key=lambda a: -stats[a][0])           # best -> worst

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GRID,
                     "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelcolor": MUTED, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})
fig = plt.figure(figsize=(7.8, 4.9))
gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.3], wspace=0.17, hspace=0.42,
                      left=0.065, right=0.985, top=0.80, bottom=0.115)
near_curve = mean_curve("nearest")

for k, arm in enumerate(order):
    ax = fig.add_subplot(gs[k // 3, k % 3])
    ax.axvline(T, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.plot(grid, near_curve, color=REF, lw=1.3, zorder=2, solid_capstyle="round")
    ax.plot(grid, mean_curve(arm), color=ACCENT, lw=2.0, zorder=3, solid_capstyle="round")
    ax.set_xlim(0, T_MAX); ax.set_ylim(0, 100)
    ax.set_xticks([0, 100, 200, 300]); ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=7)
    if k % 3:
        ax.set_yticklabels([])
    if k // 3 == 0:
        ax.set_xticklabels([])
    ax.set_title(NAMES[arm], fontsize=8, color=INK, loc="left", pad=4)
    ax.text(0.04, 0.93, f"{stats[arm][3]:.1f}% at {T:.0f} s", transform=ax.transAxes, ha="left",
            va="top", fontsize=7.5, color=INK)
fig.text(0.012, 0.46, "Reachable fruit picked (%)", rotation=90, va="center", ha="center",
         fontsize=8, color=MUTED)
fig.text(0.375, 0.025, "Time on the tree (s, modelled real-robot time)", ha="center", fontsize=8, color=MUTED)

# paired differences with intervals
ax = fig.add_subplot(gs[:, 3])
ys = np.arange(len(order))[::-1]
ax.axvline(0, color=REF, lw=1.3, zorder=1)
for y, arm in zip(ys, order):
    m, lo, hi, _ = stats[arm]
    ax.plot([lo, hi], [y, y], color=ACCENT, lw=2.0, solid_capstyle="round", zorder=2)
    ax.plot([m], [y], "o", color=ACCENT, ms=6.5, mec=SURFACE, mew=1.2, zorder=3)
    # rule name above its interval (inside the panel: tick labels would overlap the
    # neighbouring small panels), value at the right edge
    ax.text(-17.0, y + 0.20, NAMES[arm].replace(" (floor)", "").replace("-weighted", ""),
            ha="left", va="bottom",
            fontsize=7.5, color=INK)
    ax.text(6.3, y, f"{m:+.1f}", ha="right", va="center", fontsize=7.5, color=INK)
ax.set_yticks([])
ax.set_ylim(-0.6, len(order) - 0.25); ax.set_xlim(-17.5, 6.5); ax.set_xticks([-15, -10, -5, 0])
ax.grid(axis="x", color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=0, labelsize=7)
ax.set_xlabel("Percentage points", fontsize=8)
ax.set_title(f"Difference from nearest-first\nwithin {T:.0f} s (95% interval)", fontsize=8, color=INK,
             loc="left", pad=4)

fig.text(0.065, 0.955, "Picking order matters, and nearest-first is the rule to beat",
         fontsize=10.5, color=INK, fontweight="bold", ha="left")
fig.text(0.065, 0.915, f"30 held-out trees, ground-truth scene, same pose selector under every rule. "
         f"Nearest-first: {100 * near.mean():.1f}% within {T:.0f} s.",
         fontsize=8, color=MUTED, ha="left")
fig.legend(handles=[Line2D([0], [0], color=ACCENT, lw=2.0, label="this rule"),
                    Line2D([0], [0], color=REF, lw=1.3, label="nearest-first"),
                    Line2D([0], [0], color=MUTED, lw=0.8, ls=(0, (3, 2)), label=f"time budget ({T:.0f} s)")],
           loc="upper left", bbox_to_anchor=(0.058, 0.895), ncol=3, frameon=False, fontsize=7.5,
           handlelength=2.2, columnspacing=1.6, labelcolor=INK)

out = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(out, "fig_rule_comparison.pdf"))
fig.savefig(os.path.join(out, "fig_rule_comparison.png"), dpi=300)
print("wrote fig_rule_comparison.pdf / .png;", {a: tuple(round(float(v), 1) for v in stats[a]) for a in order})
