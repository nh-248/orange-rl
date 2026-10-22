#!/usr/bin/env python3
"""Block diagram of the thesis CONTRIBUTION only: the decision layer between perception and
motion planning (which fruit next, which approach pose), and how it is trained. Existing tools
(detection, MoveIt) are shown grey and dashed as the inputs and outputs it is wired to.
Same style as make_framework_diagram.py. Writes contribution_block_diagram.pdf / .png (300 dpi).
    python3 make_contribution_diagram.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED = "#222222", "#555555"
GROUPS = {"tool": ("#F2F2F2", "#9A9A9A"), "mine": ("#FFFFFF", "#444444"),
          "hl": ("#FBF1DC", "#C9A24B"), "ll": ("#E6F4EA", "#6FA982"), "learn": ("#F7ECF5", "#B07AA8")}
LEARN = "#8A5A84"
FS = 9.0

fig, ax = plt.subplots(figsize=(13.0, 8.0))
ax.set_xlim(0, 16.5); ax.set_ylim(-0.2, 9.8); ax.axis("off")


def group(x0, y0, x1, y1, key, title, dashed=False, align="left", lw=1.0):
    fill, edge = GROUPS[key]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.16",
                                fc=fill, ec=edge, lw=lw, ls="--" if dashed else "-", zorder=1))
    tx = x0 + 0.16 if align == "left" else x1 - 0.16
    ax.text(tx, y1 - 0.12, title, fontsize=FS - 0.3, color=INK, va="top", ha=align,
            fontweight="bold", zorder=3)


def box(xc, yc, w, h, title, body, bold=False, tool=False):
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="#F2F2F2" if tool else "white", ec="#8A8A8A" if tool else INK,
                                lw=1.8 if bold else 1.0, ls="--" if tool else "-", zorder=2))
    n = body.count("\n") + 1
    ax.text(xc, yc + n * 0.185 / 2 + 0.1, title, fontsize=FS, color=INK, ha="center",
            va="center", fontweight="bold", zorder=3)
    ax.text(xc, yc - 0.1, body, fontsize=FS - 0.8, color=MUTED if tool else INK, ha="center",
            va="center", linespacing=1.22, zorder=3)
    return (xc, yc, w, h)


def arrow(p0, p1, color=INK, dashed=False):
    ax.annotate("", xy=p1, xytext=p0, zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.15, shrinkA=0, shrinkB=0,
                                ls="--" if dashed else "-", mutation_scale=12))


def path(points, color=INK, dashed=False):
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=color, lw=1.15, ls="--" if dashed else "-", zorder=4, solid_capstyle="butt")
    arrow(points[-2], points[-1], color=color, dashed=dashed)


def label(x, y, s, ha="center", rot=0):
    ax.text(x, y, s, fontsize=FS - 1.0, color=MUTED, ha=ha, va="center", rotation=rot, zorder=5,
            bbox=dict(fc="white", ec="none", pad=0.6))


L = lambda b: (b[0] - b[2] / 2, b[1])
R = lambda b: (b[0] + b[2] / 2, b[1])
T = lambda b: (b[0], b[1] + b[3] / 2)
B = lambda b: (b[0], b[1] - b[3] / 2)

# ── groups ──
group(3.55, 2.45, 12.35, 9.05, "mine", "THIS THESIS: the decision layer", align="right", lw=1.6)
group(3.8, 5.75, 12.1, 8.55, "hl", "High level: which fruit next  (sequencing)", align="right")
group(3.8, 2.7, 12.1, 5.45, "ll", "Low level: how to approach it  (pre-grasp pose selection)", align="right")
group(3.55, -0.1, 15.95, 2.15, "learn", "How it is trained  (simulation only)", dashed=True)

# ── existing tools (inputs and outputs) ──
det = box(1.75, 7.0, 2.9, 1.3, "Fruit detection", "YOLO, fixed global camera\n→ fruit positions\n(exact in simulation)", tool=True)
mvs = box(1.75, 4.05, 2.9, 1.3, "MoveIt services", "IK solver,\ncollision checking", tool=True)
mot = box(14.35, 4.05, 2.8, 1.3, "MoveIt motion", "plan (RRTConnect), execute,\ngrasp, carry to basket", tool=True)

# ── high level ──
hs = box(5.55, 7.0, 3.0, 1.55, "Fruit set state",
         "per fruit (14): position, free\napproaches, blockers, fruit it\nwould free, failure history\n+ arm state (9)")
hm = box(8.3, 7.0, 2.2, 1.3, "Fruit mask", "not picked, reachable,\nnot blocked,\nretries left")
hq = box(10.75, 7.0, 2.4, 1.55, "Sequencer", "Deep Sets Double DQN\none Q-value per fruit,\nany number of fruit\n→ option: fruit i",
         bold=True)

# ── low level ──
lc = box(5.55, 4.05, 3.0, 1.3, "12 candidate poses", "4 directions × 3 heights\naround fruit i")
lm = box(8.3, 4.05, 2.2, 1.3, "Pose mask", "workspace → IK →\nwood corridor →\nfailed-pose memory")
lq = box(10.75, 4.05, 2.4, 1.3, "Pose selector", "masked Double DQN\n(pre-trained, frozen)\n→ pose k, or skip",
         bold=True)

# ── outcome / time model ──
oc = box(14.35, 7.0, 2.8, 1.3, "Outcome and duration", "picked / failed / blocked\ndt from the real-robot\ncycle-time model")

# ── learning ──
p1 = box(5.85, 0.9, 3.9, 1.5, "Imitation start (DQfD-style)",
         "pretrain on nearest-first demos:\nTD loss + large-margin loss;\ndemos kept in replay")
p2 = box(9.75, 0.9, 3.4, 1.5, "Masked Double DQN target",
         "bootstrap only from fruit that\nare legal in the next state")
p3 = box(13.75, 0.9, 3.7, 1.5, "SMDP time discount",
         "reward 10 per pick\nfuture value × 0.95^(dt / 10 s)\n(seconds, not decisions)")

# ── main flow ──
arrow(R(det), L(hs))
arrow(R(hs), L(hm)); arrow(R(hm), L(hq))
path([B(hq), (hq[0], 5.6), (4.6, 5.6), (4.6, lc[1] + lc[3] / 2)]); label(8.3, 5.6, "fruit i")
arrow(R(lc), L(lm)); arrow(R(lq), L(mot)); label(12.6, 4.3, "pose k")
arrow(R(lm), L(lq))
path([R(mvs), (3.3, 4.05), (3.3, 3.0), (lm[0], 3.0), B(lm)], color="#8A8A8A", dashed=True)
label(5.55, 3.0, "IK + collision queries")
arrow(T(mot), B(oc))
path([T(oc), (oc[0], 9.4), (4.6, 9.4), (4.6, hs[1] + hs[3] / 2)])
label(9.4, 9.4, "next decision: picked fruit leaves the scene (frees fruit behind it); failure history updated")

# ── training links ──
path([R(oc), (16.2, oc[1]), (16.2, 1.65), (p3[0] + p3[2] / 2, 1.65)], color=LEARN, dashed=True)
label(16.2, 3.0, "reward, dt", rot=90)
path([(12.75, 2.15), (12.75, 6.4), (hq[0] + hq[2] / 2, 6.4)], color=LEARN, dashed=True)
label(12.75, 5.3, "trains", rot=90)

# ── legend ──
ax.add_patch(FancyBboxPatch((0.35, 8.75), 0.5, 0.3, boxstyle="round,pad=0,rounding_size=0.06",
                            fc="#F2F2F2", ec="#8A8A8A", ls="--", zorder=2))
ax.text(0.98, 8.9, "existing tool (used)", fontsize=FS - 1.0, color=MUTED, va="center")
ax.add_patch(FancyBboxPatch((0.35, 8.25), 0.5, 0.3, boxstyle="round,pad=0,rounding_size=0.06",
                            fc="white", ec=INK, zorder=2))
ax.text(0.98, 8.4, "this thesis", fontsize=FS - 1.0, color=INK, va="center")

fig.savefig("contribution_block_diagram.pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig("contribution_block_diagram.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
