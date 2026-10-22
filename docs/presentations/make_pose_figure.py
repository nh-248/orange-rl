#!/usr/bin/env python3
"""Deck/thesis figure: the low level's 12 approach poses around one orange, drawn to scale
from the code (cluster_orange_approach_env._get_candidate_pose, cluster_foliage_env grasp
offset, cluster_full_tree_env APPROACH_FRAME='world', APPROACH_ROLL='fingers_horizontal'):
  - 4 directions fixed in the robot frame: the gripper sits on the +x, +y, -x or -y side
    (pose index k % 4 = 0, 1, 2, 3);
  - 3 heights: level (poses 0-3), 0.10 m above (4-7), 0.10 m below (8-11), each relative to a
    reference point 0.22 m out horizontally -> 24.4 deg down- or up-looking;
  - the gripper axis points at the fruit centre; the tip stops 2 cm short of the surface
    (fruit radius 4 cm, flange-to-tip 14.4 cm); fingers kept horizontal.
Writes pose_figure.png (300 dpi) and .pdf.
    python3 make_pose_figure.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyArrowPatch

INK, DARK, MUTED, GRID = "#1B2A24", "#1F4E3D", "#6B7A72", "#DDE4E0"
ORANGE = "#F28C28"
H_COL = {"level": "#2E7D5B", "above": "#E8812A", "below": "#4F6A8A"}
R_FRUIT, INSET, GRIP_LEN, REF_D, DZ = 0.04, 0.02, 0.144, 0.22, 0.10
TIP = R_FRUIT + INSET                     # tip distance from the fruit centre
FLANGE = TIP + GRIP_LEN


def gripper(ax, u, color, side_view=False, alpha=1.0):
    """Parallel gripper pointing along u (unit, gripper -> fruit) with its tip TIP from the
    fruit centre (origin). Top view: two fingers side by side (they close horizontally).
    Side view: the fingers overlap (they close into the page) -> one block."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    p = np.array([-u[1], u[0]])
    at = lambda d, w: -u * d + p * w
    f_len, body_w = 0.045, 0.022
    palm_w = 0.009 if side_view else 0.034
    palm = TIP + f_len
    body = [at(palm + 0.012, -body_w / 2), at(FLANGE, -body_w / 2), at(FLANGE, body_w / 2), at(palm + 0.012, body_w / 2)]
    ax.add_patch(Polygon(body, closed=True, fc=color, ec="none", alpha=alpha, zorder=3))
    pal = [at(palm, -palm_w), at(palm + 0.012, -palm_w), at(palm + 0.012, palm_w), at(palm, palm_w)]
    ax.add_patch(Polygon(pal, closed=True, fc=color, ec="none", alpha=alpha, zorder=3))
    offs = [0.0] if side_view else [-palm_w + 0.005, palm_w - 0.005]
    fw = 0.014 if side_view else 0.008
    for o in offs:
        fing = [at(TIP, o - fw / 2), at(palm, o - fw / 2), at(palm, o + fw / 2), at(TIP, o + fw / 2)]
        ax.add_patch(Polygon(fing, closed=True, fc=color, ec="none", alpha=alpha, zorder=3))
    ax.add_patch(Circle(tuple(-u * FLANGE), 0.011, fc="white", ec=color, lw=1.6, alpha=alpha, zorder=4))


def fruit(ax):
    ax.add_patch(Circle((0, 0), R_FRUIT, fc=ORANGE, ec="#C76A12", lw=1.0, zorder=5))


def frame(ax, lim):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.axis("off")


fig = plt.figure(figsize=(12.3, 6.0))
axT = fig.add_axes([0.0, 0.13, 0.47, 0.8])
axS = fig.add_axes([0.5, 0.13, 0.47, 0.8])

# ── top view: 4 directions ──
frame(axT, 0.37)
axT.set_title("Top view: 4 approach directions (fixed in the robot frame)", fontsize=12.5, color=DARK,
              fontweight="bold", loc="left")
for k, (ang, lab) in enumerate([(0, "+x side"), (90, "+y side\n(far side, away from the robot)"),
                                (180, "−x side"), (270, "−y side\n(robot side)")]):
    a = np.deg2rad(ang)
    out = np.array([np.cos(a), np.sin(a)])
    gripper(axT, -out, H_COL["level"])
    idx = f"poses {k} · {k + 4} · {k + 8}"
    d = FLANGE + 0.03
    ha = {0: "left", 90: "center", 180: "right", 270: "center"}[ang]
    va = {0: "center", 90: "bottom", 180: "center", 270: "top"}[ang]
    px, py = out * d
    if ang in (0, 180):
        axT.text(px, py + 0.02, lab, ha=ha, va="bottom", fontsize=10, color=INK)
        axT.text(px, py - 0.005, idx, ha=ha, va="top", fontsize=10, color=MUTED)
    else:
        txt = f"{lab}\n{idx}" if ang == 90 else f"{idx}\n{lab}"
        axT.text(px, py, txt, ha=ha, va=va, fontsize=10, color=INK, linespacing=1.3)
fruit(axT)
# axes glyph + robot direction
ox, oy = -0.35, -0.35
axT.add_patch(FancyArrowPatch((ox, oy), (ox + 0.07, oy), arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.2))
axT.add_patch(FancyArrowPatch((ox, oy), (ox, oy + 0.07), arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.2))
axT.text(ox + 0.075, oy, "x", fontsize=10, color=MUTED, va="center")
axT.text(ox, oy + 0.075, "y", fontsize=10, color=MUTED, ha="center")
axT.text(0.36, -0.35, "robot base: toward −y\ntree trunk: toward +y", fontsize=9, color=MUTED, ha="right", va="bottom",
         style="italic", linespacing=1.3)

# ── side view: 3 heights (robot-side direction, poses 3 / 7 / 11) ──
frame(axS, 0.33)
axS.set_title("Side view: 3 heights per direction (here the robot side)", fontsize=12.5, color=DARK,
              fontweight="bold", loc="left")
for key, dz, k in [("level", 0.0, 3), ("above", DZ, 7), ("below", -DZ, 11)]:
    ref = np.array([-REF_D, dz])
    gripper(axS, -ref, H_COL[key], side_view=True)
    axS.plot([ref[0], 0], [ref[1], 0], color=H_COL[key], lw=0.9, ls=(0, (3, 3)), zorder=2)
    axS.add_patch(Circle(tuple(ref), 0.006, fc=H_COL[key], ec="none", zorder=4))
    name = {"level": "level", "above": "0.10 m above", "below": "0.10 m below"}[key]
    tilt = {"level": "horizontal", "above": "looks down 24°", "below": "looks up 24°"}[key]
    u = ref / np.linalg.norm(ref)
    lx, ly = u * (FLANGE + 0.03)
    axS.text(lx - 0.005, ly, f"pose {k}: {name}\n({tilt})", ha="right", va="center", fontsize=10,
             color=H_COL[key], fontweight="bold", linespacing=1.25)
fruit(axS)
# dimensions
axS.annotate("", xy=(-REF_D, -0.215), xytext=(0, -0.215),
             arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.9))
axS.text(-REF_D / 2, -0.225, "0.22 m (reference ring that sets the direction)", fontsize=9, color=MUTED,
         ha="center", va="top")
axS.annotate("", xy=(0.075, DZ), xytext=(0.075, 0), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.9))
axS.annotate("", xy=(0.075, -DZ), xytext=(0.075, 0), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.9))
axS.text(0.085, DZ / 2, "0.10 m", fontsize=9, color=MUTED, va="center")
axS.text(0.085, -DZ / 2, "0.10 m", fontsize=9, color=MUTED, va="center")
axS.text(0.31, -0.31, "y →  (toward the tree)\nz ↑", fontsize=9, color=MUTED, ha="right", va="bottom",
         style="italic", linespacing=1.3)

# ── legend / footnote ──
for i, (key, lab) in enumerate([("level", "level: poses 0–3"), ("above", "above: poses 4–7"),
                                 ("below", "below: poses 8–11")]):
    x0 = 0.03 + i * 0.17
    fig.patches.append(matplotlib.patches.Rectangle((x0, 0.075), 0.018, 0.03, transform=fig.transFigure,
                                                    fc=H_COL[key], ec="none"))
    fig.text(x0 + 0.024, 0.09, lab, fontsize=10.5, color=INK, va="center")
fig.text(0.55, 0.09, "pose 12 = skip (legal only when no pose is feasible)", fontsize=10.5, color=INK, va="center")
fig.text(0.03, 0.012, "12 poses = 4 directions × 3 heights. The gripper axis always points at the fruit centre; fingers "
         "stay horizontal; tip 2 cm short of the surface (fruit r = 4 cm, gripper 14.4 cm).\nA pose is offered only if "
         "it passes: workspace → IK → wood-clear corridor → not already failed for this fruit.", fontsize=9, color=MUTED)

fig.savefig("pose_figure.png", dpi=300, facecolor="white")
fig.savefig("pose_figure.pdf", facecolor="white")
