#!/usr/bin/env python3
"""Deck/thesis figure: action and observation spaces of both levels, taken from the code
(cluster_full_tree_hier_env._get_observation / action_masks, cluster_full_tree_env
._get_observation, cluster_foliage_env._pose_masks). Writes spaces_figure.png (300 dpi) and .pdf.
    python3 make_spaces_figure.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, DARK, MID, LIGHT, MUTED = "#1B2A24", "#1F4E3D", "#2E7D5B", "#EEF3EF", "#6B7A72"
W, H = 12.3, 6.9
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
LH = 0.215                                   # line height (inches)

LEVELS = [
    dict(x=0.1, w=6.05, color=DARK, title="High level: which fruit next  (sequencer)",
         decides="one action = the option \"harvest fruit i\": the low level\n"
                 "works on fruit i until it is picked, skipped or its\n"
                 "attempts fail; the option lasts dt seconds",
         action="Discrete(20)\none slot per fruit (at most 20 per tree)",
         mask=["known, not picked, not abandoned",
               "reachable: a workspace + IK + wood-clear approach exists",
               "accessible now: ≥ 1 approach not blocked by other fruit",
               "after a failure: only once the arm or the scene has changed"],
         obs_title="Observation: 289 = 20 fruit × 14 features + 9 global",
         obs=[("0–2", "fruit position (x, y, z)"), ("3", "reach proxy (1 = well inside reach)"),
              ("4", "wood-clear approaches / 12 (permanent)"), ("5", "approaches free right now / 12"),
              ("6", "fruit blocking it"), ("7", "fruit it would free (if picked)"),
              ("8", "openness: distance to the nearest wood"), ("9–10", "last attempt failed: plan fail / contact"),
              ("11", "retry budget left"), ("12", "distance from the gripper now"),
              ("13", "alive flag (slot in use)"), ("+9", "global: gripper position (3), joint angles (6)")],
         note="Empty and unreachable slots are all zeros. The Deep Sets network applies the same\n"
              "weights to every slot, so fruit order in the vector does not matter."),
    dict(x=6.25, w=5.95, color=MID, title="Low level: how to approach it  (pose selector)",
         decides="one action = one approach attempt on the chosen fruit\n(plan, move, grasp, carry to the basket)",
         action="Discrete(13)\n12 approach poses (4 directions × 3 heights) + skip",
         mask=["pose: inside the workspace", "pose: IK solution exists",
               "pose: wood-clear corridor to the fruit",
               "pose: not already failed (same arm pose and scene)",
               "skip: legal only when no pose is"],
         obs_title="Observation: 28",
         obs=[("0–2", "target fruit position (x, y, z)"), ("3–8", "joint angles (6)"),
              ("9–20", "feasibility of each of the 12 poses (0 / 1)"),
              ("21–26", "offsets to the 2 nearest other fruit (2 × 3)"),
              ("27", "fraction of fruit still hanging")],
         note="Trained first (masked Double DQN), then frozen while the sequencer trains."),
]

TOP = H - 0.12
for L in LEVELS:
    x, w, c = L["x"], L["w"], L["color"]
    ax.add_patch(FancyBboxPatch((x, 0.1), w, TOP - 0.1, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=LIGHT, ec="none", zorder=1))
    ax.add_patch(FancyBboxPatch((x, TOP - 0.5), w, 0.5, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=c, ec="none", zorder=2))
    ax.text(x + 0.2, TOP - 0.25, L["title"], fontsize=13, fontweight="bold", color="white", va="center", zorder=3)
    lx, cx = x + 0.2, x + 1.3                # label column, content column
    y = TOP - 0.78

    def row(label, lines, y, bold_first=False):
        ax.text(lx, y, label, fontsize=10.5, fontweight="bold", color=c, va="top", zorder=3)
        for i, t in enumerate(lines):
            ax.text(cx, y - i * LH, t, fontsize=10, color=INK, va="top", zorder=3,
                    fontweight="bold" if (bold_first and i == 0) else "normal")
        return y - len(lines) * LH - 0.12

    y = row("Decides", L["decides"].split("\n"), y)
    y = row("Actions", L["action"].split("\n"), y, bold_first=True)
    y = row("Mask", L["mask"], y)
    ax.text(lx, y, "Observation", fontsize=10.5, fontweight="bold", color=c, va="top", zorder=3)
    ax.text(cx, y, L["obs_title"].split(": ", 1)[1], fontsize=10, fontweight="bold", color=INK, va="top", zorder=3)
    y -= LH + 0.06
    for idx, desc in L["obs"]:
        ax.text(cx, y, idx, fontsize=9.5, color=MUTED, va="top", zorder=3, family="monospace")
        ax.text(cx + 0.62, y, desc, fontsize=10, color=INK, va="top", zorder=3)
        y -= LH
    ax.text(lx, 0.22, L["note"], fontsize=9, color=MUTED, va="bottom", style="italic", zorder=3, linespacing=1.3)

fig.savefig("spaces_figure.png", dpi=300, facecolor="white")
fig.savefig("spaces_figure.pdf", facecolor="white")
