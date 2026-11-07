#!/usr/bin/env python3
"""
plot_planner_benchmark.py -- one-figure comparison of the OMPL planners from a
planner_benchmark CSV (small multiples, planners in the same order in every panel:
eligible first, then by expected seconds per pick).

  python3 plot_planner_benchmark.py [path/to/planner_benchmark_<tag>.csv] [--min-clearance 0.01]

With no path, the newest planner_benchmark_*.csv in experiment_results/env<ENV_REVISION>/ is used.
Writes <csv>.png next to the CSV.

Encoding: blue = eligible (0 dense-recheck collisions and 10th-percentile transit
clearance >= threshold); grey + hatch + "x" label = ineligible (grey is deliberate
de-emphasis, so identity never relies on colour alone).
"""
import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from orange_rl.planner_benchmark import summarize

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ELIGIBLE, INELIGIBLE = "#2a78d6", "#8a8985"


def load(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append(dict(
                tree=int(r["tree"]), problem=int(r["problem"]), error_code=int(r["error_code"]),
                planner=r["planner"], time_limit=float(r["time_limit"]),
                success=r["success"] == "True", collides=r["collides"] == "True",
                plan_s=float(r["plan_s"]), traj_real_s=float(r["traj_real_s"]),
                path_len=float(r["path_len"]), clearance=float(r["clearance"]),
                **({"inside": r["inside"] == "True"} if "inside" in r else {})))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--min-clearance", type=float, default=0.01)
    ap.add_argument("--gate-clearance", action="store_true",
                    help="clearance p10 also gates eligibility (as in planner_benchmark.py)")
    a = ap.parse_args()
    # R62: default = newest CSV in the current revision's folder; the old (flat-folder) CSVs by path
    from orange_rl import paths as _paths
    found = glob.glob(os.path.join(_paths.results_root(), "planner_benchmark_*.csv"))
    if not a.csv and not found:
        raise SystemExit(f"no planner_benchmark_*.csv in {_paths.results_root()}; give the CSV path "
                         f"(older benchmarks are in the flat ~/agri_ws/experiment_results/)")
    path = a.csv or max(found, key=os.path.getmtime)
    rows = load(path)
    summ = summarize(rows, a.min_clearance, a.gate_clearance)
    multi_t = len({s["time_limit"] for s in summ}) > 1
    keys = [(s["planner"], s["time_limit"]) for s in summ][::-1]      # best at the top
    S = {(s["planner"], s["time_limit"]): s for s in summ}
    label = lambda k: (k[0].replace("kConfigDefault", "") + (f" ({k[1]:g}s)" if multi_t else "")
                       + ("" if S[k]["eligible"] else "  ✗"))
    colour = lambda k: ELIGIBLE if S[k]["eligible"] else INELIGIBLE
    hatch = lambda k: None if S[k]["eligible"] else "///"
    y = np.arange(len(keys))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "text.color": INK})
    fig, axes = plt.subplots(2, 3, figsize=(13, 0.42 * len(keys) * 2 + 2.6), sharey=True,
                             facecolor=SURFACE)

    def style(ax, title, xlabel):
        ax.set_facecolor(SURFACE)
        ax.set_title(title, loc="left", fontsize=10, color=INK, pad=6)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color=GRID, linewidth=0.8, linestyle="-")
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

    def bars(ax, values, fmt, title, xlabel):
        for yi, k in zip(y, keys):
            v = values(k)
            if not np.isfinite(v):
                ax.text(0, yi, " n/a", va="center", color=INK2, fontsize=8)
                continue
            ax.barh(yi, v, height=0.55, color=colour(k), hatch=hatch(k),
                    edgecolor=SURFACE, linewidth=0.8)
            ax.text(v, yi, " " + fmt(v), va="center", color=INK2, fontsize=8)
        style(ax, title, xlabel)

    def boxes(ax, values, title, xlabel):
        data = [values(k) for k in keys]
        pos = [yi for yi, d in zip(y, data) if len(d)]
        bp = ax.boxplot([d for d in data if len(d)], positions=pos, vert=False, widths=0.5,
                        patch_artist=True, showfliers=True,
                        medianprops=dict(color=INK, linewidth=1.5),
                        whiskerprops=dict(color=INK2), capprops=dict(color=INK2),
                        flierprops=dict(marker="o", markersize=3, markerfacecolor=INK2,
                                        markeredgecolor="none", alpha=0.6))
        for patch, yi in zip(bp["boxes"], pos):
            k = keys[list(y).index(yi)]
            patch.set(facecolor=colour(k), alpha=0.35 if S[k]["eligible"] else 0.25,
                      hatch=hatch(k), edgecolor=colour(k))
        style(ax, title, xlabel)

    bars(axes[0, 0], lambda k: 100 * S[k]["success"], lambda v: f"{v:.0f}%",
         "Plan success rate", "% of calls")
    bars(axes[0, 1], lambda k: 100 * S[k]["collision_rate"], lambda v: f"{v:.0f}%",
         "Collisions (dense recheck)", "% of successful paths")
    bars(axes[0, 2], lambda k: S[k]["expected_s"], lambda v: f"{v:.1f} s",
         "Expected time per successful move", "s (planning/success + real-speed motion)")
    boxes(axes[1, 0], lambda k: [r["plan_s"] for r in rows if (r["planner"], r["time_limit"]) == k],
          "Planning time per call", "s (failures included)")
    boxes(axes[1, 1], lambda k: [r["traj_real_s"] for r in rows
                                 if (r["planner"], r["time_limit"]) == k and r["success"]],
          "Motion duration (real speed)", "s, successful paths")
    boxes(axes[1, 2], lambda k: [100 * r["clearance"] for r in rows
                                 if (r["planner"], r["time_limit"]) == k and r["success"]
                                 and np.isfinite(r["clearance"])],
          "Transit clearance to tree", "cm (last 10% of path excluded)")
    axes[1, 2].axvline(100 * a.min_clearance, color=INK2, linewidth=1)
    axes[1, 2].text(100 * a.min_clearance, -0.45, f" threshold {100 * a.min_clearance:g} cm",
                    color=INK2, fontsize=8, va="bottom")
    for ax in axes[:, 0]:
        ax.set_yticks(y)
        ax.set_yticklabels([label(k) for k in keys])

    fig.suptitle(f"OMPL planner benchmark — {len(rows)} planning calls on the harvesting "
                 f"problems", x=0.01, ha="left", fontsize=12, color=INK)
    from matplotlib.patches import Patch
    elig = (f"eligible: 0 collisions, clearance p10 ≥ {100 * a.min_clearance:g} cm"
            if a.gate_clearance else "eligible: 0 collisions (clearance advisory)")
    fig.legend(handles=[Patch(facecolor=ELIGIBLE, label=elig),
                        Patch(facecolor=INELIGIBLE, hatch="///", edgecolor=SURFACE,
                              label="ineligible (✗)")],
               loc="upper right", frameon=False, ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.splitext(path)[0] + ".png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"saved {out}")
    best = next((s for s in summ if s["eligible"]), None)
    print("recommended PLANNER_ID:", best["planner"] if best else "none eligible -- inspect the figure")


if __name__ == "__main__":
    main()
