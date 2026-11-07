#!/usr/bin/env python3
"""Figure 1 for the full-tree occlusion-lambda ablation.

Reads the per-lambda summary CSV (results_fulltree_seqbias_by_lambda.csv) and
plots overall clearance and reachable clearance vs lambda, with std error bars
across seeds. This is the RESULT figure: does occlusion-biased sequencing help,
and where is the sweet spot?

Run directly (no build / no ROS needed):
    python3 ~/agri_ws/src/orange_rl/orange_rl/legacy/plot_fulltree_clearance_vs_lambda.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import os
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = os.path.expanduser("~/agri_ws/experiment_results")
SUMMARY = os.path.join(RESULTS, "results_fulltree_seqbias_by_lambda.csv")
OUT = os.path.join(RESULTS, "fig1_clearance_vs_lambda.png")


def main():
    df = pd.read_csv(SUMMARY).sort_values("occlusion_lambda")
    lam = df["occlusion_lambda"].to_numpy()

    fig, ax = plt.subplots(figsize=(7, 5))

    # convert fractions -> percentages for the axis
    ax.errorbar(
        lam, df["clearance_mean"] * 100, yerr=df["clearance_std"] * 100,
        marker="o", capsize=5, linewidth=2, label="Overall clearance",
    )
    ax.errorbar(
        lam, df["reachable_clearance_mean"] * 100,
        yerr=df["reachable_clearance_std"] * 100,
        marker="s", capsize=5, linewidth=2, label="Reachable clearance",
    )

    ax.set_xlabel(r"Occlusion bias  $\lambda$")
    ax.set_ylabel("Cluster clearance (%)")
    ax.set_title("Full-tree harvesting: clearance vs occlusion-bias $\\lambda$\n"
                 "(mean $\\pm$ std over 3 seeds, paired eval trees)")
    ax.set_xticks(lam)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # annotate each point with its value
    for x, y in zip(lam, df["clearance_mean"] * 100):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    for x, y in zip(lam, df["reachable_clearance_mean"] * 100):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
