#!/usr/bin/env python3
"""Deck figure: OMPL planner comparison (results ledger R11, PROVISIONAL, env-v1).
Reads the post-fix benchmark (collision-check resolution 0.001, 2026-10-05 15:27: 4 planners,
3 trees, 22 planning calls each, 4 s limit) and draws three panels in the deck's colours:
plan success, planning time per call, expected time per successful move.
Writes planner_comparison.png (300 dpi) and .pdf.
    python3 make_planner_figure.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = os.path.expanduser("~/agri_ws/experiment_results/planner_benchmark_20261005_1527_summary.json")
INK, DARK, MID, GREY, GRID = "#1B2A24", "#1F4E3D", "#2E7D5B", "#B9C6BF", "#DDE4E0"
NAMES = {"RRTConnectkConfigDefault": "RRTConnect", "ESTkConfigDefault": "EST",
         "BKPIECEkConfigDefault": "BKPIECE", "RRTstarkConfigDefault": "RRT*"}

rows = json.load(open(SRC))["summary"]
rows.sort(key=lambda r: r["expected_s"])
labels = [NAMES[r["planner"]] for r in rows]
colors = [MID if lab == "RRTConnect" else GREY for lab in labels]
panels = [("Plan success", [100 * r["success"] for r in rows], "% of planning calls", "{:.0f}%"),
          ("Planning time per call", [r["plan_s_all"] for r in rows], "s (failures included)", "{:.2f} s"),
          ("Time per successful move", [r["expected_s"] for r in rows],
           "s (planning + motion at real speed)", "{:.1f} s")]

fig, axes = plt.subplots(1, 3, figsize=(12.3, 3.6))
for ax, (title, vals, xlabel, fmt) in zip(axes, panels):
    y = range(len(vals))[::-1]
    ax.barh(list(y), vals, color=colors, height=0.6, zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals) * 0.02, yi, fmt.format(v), va="center", fontsize=10, color=INK)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=11, color=INK)
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_title(title, fontsize=12, color=DARK, fontweight="bold", loc="left")
    ax.set_xlabel(xlabel, fontsize=9.5, color="#4A5550")
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(axis="x", labelsize=9, colors="#4A5550"); ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
fig.text(0.01, 0.01, "3 trees, 22 planning calls per planner, 4 s limit, collision-check resolution 0.001; "
         "no colliding paths for any planner on dense re-check. Plan-only benchmark (results ledger R11, "
         "provisional),\nmeasured before the later IK and scene fixes.", fontsize=8.5, color="#6B7A72")
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig("planner_comparison.png", dpi=300, facecolor="white")
fig.savefig("planner_comparison.pdf", facecolor="white")
