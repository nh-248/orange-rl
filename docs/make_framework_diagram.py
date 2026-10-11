#!/usr/bin/env python3
"""Block diagram of the hierarchical harvesting framework and its sequence of operation.
Writes framework_block_diagram.pdf (vector, for the thesis) and .png (300 dpi).
    python3 make_framework_diagram.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

INK, MUTED = "#222222", "#555555"
GROUPS = {"world": ("#F2F2F2", "#9A9A9A"), "perc": ("#E8F0FA", "#7A9CC6"),
          "hl": ("#FBF1DC", "#C9A24B"), "ll": ("#E6F4EA", "#6FA982"),
          "motion": ("#F2F2F2", "#9A9A9A"), "learn": ("#F7ECF5", "#B07AA8")}
LEARN = "#8A5A84"
XC, W = 3.65, 5.4            # main column centre and box width
XL, WL = 8.93, 3.0           # learning column
FS, LH = 8.2, 0.19           # font size, line height (data units)

fig, ax = plt.subplots(figsize=(8.0, 11.6))
ax.set_xlim(0, 10.7); ax.set_ylim(-1.0, 14.5); ax.axis("off")


def group(x0, y0, x1, y1, key, title, dashed=False, align="right"):
    fill, edge = GROUPS[key]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.16",
                                fc=fill, ec=edge, lw=1.0, ls="--" if dashed else "-", zorder=1))
    tx = x1 - 0.16 if align == "right" else x0 + 0.16
    ax.text(tx, y1 - 0.12, title, fontsize=FS - 0.7, color=INK, va="top", ha=align,
            fontweight="bold", zorder=3)


def box(xc, yc, w, h, title, body="", bold=False):
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="white", ec=INK, lw=1.7 if bold else 1.0, zorder=2))
    if body:
        n = body.count("\n") + 1
        ax.text(xc, yc + n * 0.17 / 2 + 0.09, title, fontsize=FS, color=INK, ha="center",
                va="center", fontweight="bold", zorder=3)
        ax.text(xc, yc - 0.09, body, fontsize=FS - 0.7, color=INK, ha="center", va="center",
                linespacing=1.22, zorder=3)
    else:
        ax.text(xc, yc, title, fontsize=FS - 0.3, color=INK, ha="center", va="center", zorder=3)
    return (xc, yc, w, h)


def arrow(p0, p1, color=INK, dashed=False):
    ax.annotate("", xy=p1, xytext=p0, zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, shrinkA=0, shrinkB=0,
                                ls="--" if dashed else "-", mutation_scale=11))


def path(points, color=INK, dashed=True):
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=color, lw=1.1, ls="--" if dashed else "-", zorder=4, solid_capstyle="butt")
    arrow(points[-2], points[-1], color=color, dashed=dashed)


def down(a, b):
    arrow((a[0], a[1] - a[3] / 2), (b[0], b[1] + b[3] / 2))


# ── groups (drawn first) ──
GX0, GX1 = 0.75, 6.55
group(GX0, 13.2, GX1, 14.35, "world", "Tree and scene  (Gazebo + MoveIt)")
group(GX0, 10.25, GX1, 13.0, "perc", "Perception")
group(GX0, 7.5, GX1, 10.05, "hl", "High level: which fruit next")
group(GX0, 4.9, GX1, 7.3, "ll", "Low level: which approach pose")
group(GX0, 3.4, GX1, 4.7, "motion", "Motion execution  (MoveIt)")
group(7.25, 1.85, 10.6, 10.05, "learn", "Learning  (training only)", dashed=True)

# ── main column ──
tree = box(XC, 13.58, W, 0.5, "Citrus tree on the platform; basket beside the robot")
fmap = box(XC, 12.2, W, 0.8, "1   Fruit map",
           "known fruit and obstacles\n(perfect sensor now; camera-based later)")
state = box(XC, 10.9, W, 1.0, "2   State construction",
            "per fruit: position, usable approaches, blocking fruit,\nfruit it would free, failure history\n"
            "global: gripper position, joint angles")
hlmask = box(XC, 9.2, W, 0.8, "3   Fruit mask",
             "selectable = known, not picked, reachable,\nnot blocked, retry budget left")
hl = box(XC, 8.08, W, 0.82, "4   Sequencer",
         "Double DQN with a set network (Deep Sets)\none value per fruit  →  option: harvest fruit i", bold=True)
llmask = box(XC, 6.45, W, 0.8, "5   Pose mask over 12 approaches",
             "4 directions × 3 heights;  workspace → IK →\ncollision corridor → failed-pose memory")
ll = box(XC, 5.4, W, 0.8, "6   Pose selector",
         "masked Double DQN, frozen while the sequencer trains\napproach pose k, or skip", bold=True)
motion = box(XC, 3.88, W, 0.8, "7   Approach, grasp and carry",
             "IK goal (nearest posture) → plan (RRTConnect) → move\ngrasp → carry to the basket → release")
outcome = box(XC, 2.65, W, 0.8, "8   Outcome and elapsed time",
              "picked / plan failed / blocked\ntime dt from the cycle-time model")
update = box(XC, 1.5, W, 0.8, "9   Update the scene",
             "remove the picked fruit;\nfruit behind it become accessible")
# decision (diamond)
dy, dw, dh = 0.2, 2.7, 0.62
ax.add_patch(Polygon([(XC - dw, dy), (XC, dy + dh), (XC + dw, dy), (XC, dy - dh)], closed=True,
                     fc="white", ec=INK, lw=1.0, zorder=2))
ax.text(XC, dy + 0.17, "10   Tree finished?", fontsize=FS, color=INK, ha="center", va="center",
        fontweight="bold", zorder=3)
ax.text(XC, dy - 0.14, "no selectable fruit left,\nor time budget reached", fontsize=FS - 0.9, color=INK,
        ha="center", va="center", linespacing=1.15, zorder=3)
ax.text(XC, -0.83, "Per-tree results: fruit cleared per reachable fruit,\n"
        "clearance within the time budget, time per pick", fontsize=FS - 0.5, color=INK,
        ha="center", va="center", linespacing=1.25)

for a, b in [(tree, fmap), (fmap, state), (state, hlmask), (hlmask, hl), (hl, llmask), (llmask, ll),
             (ll, motion), (motion, outcome), (outcome, update)]:
    down(a, b)
arrow((XC, update[1] - update[3] / 2), (XC, dy + dh))
arrow((XC, dy - dh), (XC, -0.6))
ax.text(XC + 0.1, -0.5, "yes", fontsize=FS - 1.0, color=MUTED, ha="left", va="center")
ax.text(XC + 0.1, 2.08, "fruit i resolved", fontsize=FS - 1.0, color=MUTED, ha="left", va="center")

# ── feedback loops along the margins ──
xr = 6.95                                   # right loop: outcome -> pose mask
path([(XC + W / 2, outcome[1] + 0.2), (xr, outcome[1] + 0.2), (xr, llmask[1]), (XC + W / 2, llmask[1])])
ax.text(xr - 0.06, 4.75, "not resolved: try another pose", fontsize=FS - 1.0, color=MUTED,
        rotation=90, ha="right", va="center")
xl = 0.35                                   # left loop: decision -> fruit map
path([(XC - dw, dy), (xl, dy), (xl, fmap[1]), (XC - W / 2, fmap[1])])
ax.text(xl - 0.06, 6.3, "no: observe again and choose the next fruit", fontsize=FS - 1.0, color=MUTED,
        rotation=90, ha="right", va="center")

# ── learning column ──
la = box(XL, 2.6, WL, 1.2, "A   Reward and discount",
         "after each option:\nreward = 10 per pick × d\nfuture value × d\nd = 0.95^(dt / 10 s)")
lb = box(XL, 5.3, WL, 1.0, "B   Replay buffer",
         "state, fruit i, reward,\nnext state, discount,\nnext-state fruit mask")
lc = box(XL, 8.08, WL, 1.0, "C   Double DQN update",
         "target takes the best\nLEGAL next fruit;\nupdates the sequencer")
arrow((XC + W / 2, outcome[1] - 0.15), (XL - WL / 2, outcome[1] - 0.15), color=LEARN, dashed=True)
arrow((XL, la[1] + la[3] / 2), (XL, lb[1] - lb[3] / 2), color=LEARN, dashed=True)
arrow((XL, lb[1] + lb[3] / 2), (XL, lc[1] - lc[3] / 2), color=LEARN, dashed=True)
arrow((XL - WL / 2, lc[1]), (XC + W / 2, hl[1]), color=LEARN, dashed=True)

fig.savefig("framework_block_diagram.pdf", bbox_inches="tight", pad_inches=0.08)
fig.savefig("framework_block_diagram.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
print("wrote framework_block_diagram.pdf / .png")
