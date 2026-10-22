#!/usr/bin/env python3
"""Landscape block diagram of the full pipeline for the supervisor deck ("The full pipeline"
slide), in the deck's colours. The decision loop runs clockwise: top row = perception and
high level, right column = high level -> low level, bottom row = execution and outcome, left
column = back to the fruit map for the next decision. Training panel on the right.
Writes pipeline_diagram.png (300 dpi, 12.3 x 5.5 in = the slide's content area) and .pdf.
    python3 make_pipeline_diagram.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, DARK, MID, LIGHT = "#1B2A24", "#1F4E3D", "#2E7D5B", "#EEF3EF"
ORANGE, ORANGE_BG, MUTED = "#E8812A", "#FDF1E6", "#6B7A72"
BW, BH = 1.66, 1.0                      # box size (inches)
CX = [0.85, 2.8, 4.75, 6.7, 8.65]          # column centres
TOP, MIDY, BOT = 4.45, 2.8, 1.15        # row centres

fig = plt.figure(figsize=(12.3, 5.5))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 12.3); ax.set_ylim(0, 5.5); ax.axis("off")


def box(xc, yc, title, body, fill=LIGHT, fg=INK, w=BW, h=BH, edge=None):
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.09",
                                fc=fill, ec=edge or "none", lw=1.0, zorder=2))
    ax.text(xc, yc + 0.24, title, fontsize=11, fontweight="bold", color=fg if fill != LIGHT else DARK,
            ha="center", va="center", zorder=3)
    ax.text(xc, yc - 0.15, body, fontsize=8.6, color=fg, ha="center", va="center", linespacing=1.25, zorder=3)
    return dict(l=(xc - w / 2, yc), r=(xc + w / 2, yc), t=(xc, yc + h / 2), b=(xc, yc - h / 2))


def arrow(p0, p1, color=DARK, dashed=False):
    ax.annotate("", xy=p1, xytext=p0, zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=0, shrinkB=0,
                                ls=(0, (4, 3)) if dashed else "-", mutation_scale=13))


def path(points, color=DARK, dashed=False):
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=color, lw=1.4, ls=(0, (4, 3)) if dashed else "-", zorder=4, solid_capstyle="butt")
    arrow(points[-2], points[-1], color=color, dashed=dashed)


def gap(a, b):          # horizontal arrow between neighbouring boxes, small clearance at both ends
    s = 1 if b[0] > a[0] else -1
    arrow((a[0] + s * 0.04, a[1]), (b[0] - s * 0.04, b[1]))


# ── decision loop ──
tree = box(CX[0], TOP, "Tree + scene", "Gazebo tree, basket;\nMoveIt planning scene")
fmap = box(CX[1], TOP, "Fruit map", "perfect sensor now;\ncamera model later")
state = box(CX[2], TOP, "State", "20 fruit × 14 features\n+ arm state")
fmask = box(CX[3], TOP, "Fruit mask", "known, reachable,\nnot blocked, retries left")
hl = box(CX[4], TOP, "Sequencer (HL)", "Deep Sets Double DQN:\none value per fruit", fill=DARK, fg="white")
pmask = box(CX[4], MIDY, "Pose mask", "12 poses: workspace →\nIK → corridor → memory")
ll = box(CX[4], BOT, "Pose selector (LL)", "masked Double DQN,\nfrozen: pose k or skip", fill=MID, fg="white")
motion = box(CX[3], BOT, "MoveIt motion", "IK goal → RRTConnect →\napproach, grasp, carry")
outc = box(CX[2], BOT, "Outcome + time", "picked / failed / contact;\ndt from the time model")
upd = box(CX[1], BOT, "Scene update", "picked fruit removed;\nfruit behind it freed")

for a, b in [(tree, fmap), (fmap, state), (state, fmask), (fmask, hl)]:
    gap(a["r"], b["l"])
for a, b in [(ll, motion), (motion, outc), (outc, upd)]:
    gap(a["l"], b["r"])
arrow((hl["b"][0], hl["b"][1] - 0.04), (pmask["t"][0], pmask["t"][1] + 0.04))
ax.text(CX[4] + 0.1, (TOP + MIDY) / 2, "fruit i", fontsize=9, color=MUTED, style="italic", ha="left", va="center")
arrow((pmask["b"][0], pmask["b"][1] - 0.04), (ll["t"][0], ll["t"][1] + 0.04))
arrow((upd["t"][0], upd["t"][1] + 0.04), (fmap["b"][0], fmap["b"][1] - 0.04))
ax.text(CX[1] - 0.1, MIDY, "next\ndecision", fontsize=9, color=MUTED, style="italic", ha="right", va="center",
        linespacing=1.2)
ax.text((CX[2] + CX[3]) / 2, MIDY, "one loop per fruit, until the tree is cleared\nor the 214 s budget is used",
        fontsize=10, color=MUTED, style="italic", ha="center", va="center", linespacing=1.35)

# ── training panel ──
PX0, PX1, PY0, PY1 = 9.78, 12.27, 0.38, 5.42
ax.add_patch(FancyBboxPatch((PX0, PY0), PX1 - PX0, PY1 - PY0, boxstyle="round,pad=0,rounding_size=0.12",
                            fc=ORANGE_BG, ec=ORANGE, lw=1.2, ls=(0, (4, 3)), zorder=1))
ax.text(PX0 + 0.15, PY1 - 0.12, "Training only", fontsize=11.5, fontweight="bold", color=ORANGE,
        ha="left", va="top", zorder=3)
TX, TW = (PX0 + PX1) / 2, 2.25
dqn = box(TX, TOP, "Double DQN update", "masked target;\nDQfD margin (imitation runs)",
          fill="white", w=TW, edge="#F0C9A6")
rep = box(TX, MIDY - 0.1, "Replay memory", "state, fruit, reward, next state,\nd, next mask (+ demonstrations)",
          fill="white", w=TW, edge="#F0C9A6")
rew = box(TX, BOT, "Reward + discount", "10 per pick\nd = 0.95^(dt / 10 s)", fill="white", w=TW, edge="#F0C9A6")
arrow((rew["t"][0], rew["t"][1] + 0.03), (rep["b"][0], rep["b"][1] - 0.03), color=ORANGE)
arrow((rep["t"][0], rep["t"][1] + 0.03), (dqn["b"][0], dqn["b"][1] - 0.03), color=ORANGE)
arrow((dqn["l"][0] - 0.03, TOP), (hl["r"][0] + 0.04, TOP), color=ORANGE, dashed=True)
path([(outc["b"][0], outc["b"][1] - 0.04), (outc["b"][0], 0.2), (TX, 0.2), (rew["b"][0], rew["b"][1] - 0.03)],
     color=ORANGE, dashed=True)
ax.text((CX[3] + CX[4]) / 2, 0.2, "reward, dt", fontsize=9, color=MUTED, style="italic", ha="center",
        va="center", bbox=dict(fc="white", ec="none", pad=1.0), zorder=5)

fig.savefig("pipeline_diagram.png", dpi=300, facecolor="white")
fig.savefig("pipeline_diagram.pdf", facecolor="white")
