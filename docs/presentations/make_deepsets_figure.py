#!/usr/bin/env python3
"""Deck/thesis figure: the Deep Sets Q-network of the high level, from set_policy.SetQNetwork
(net_arch [128], 20 slots x 14 features + 9 global, prior off):
    e_i = phi(x_i)                        phi: 14 -> 128 -> 128, ReLU, shared over fruit
    c   = [mean_alive(e), max_alive(e), g]  128 + 128 + 9 = 265
    q_i = rho([e_i, c])                   rho: 393 -> 128 -> 1, ReLU, shared over fruit
Then the action mask and argmax pick the next fruit. 68,993 parameters.
Writes deepsets_figure.png (300 dpi) and .pdf.
    python3 make_deepsets_figure.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

INK, DARK, MID, LIGHT, MUTED = "#1B2A24", "#1F4E3D", "#2E7D5B", "#EEF3EF", "#6B7A72"
ORANGE, ORANGE_BG, GREYED = "#E8812A", "#FDF1E6", "#B9C6BF"
W, H = 12.3, 6.2
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def rbox(x0, y0, w, h, fc, ec="none", lw=1.0, ls="-", r=0.08, z=2):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(p0, p1, color=DARK, ls="-", lw=1.3):
    ax.annotate("", xy=p1, xytext=p0, zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=11))


def line(xs, ys, color=DARK, ls="-", lw=1.3):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=3, solid_capstyle="butt")


def vec(x0, yc, n, color, w=0.42, h=0.2):
    for k in range(n):
        ax.add_patch(plt.Rectangle((x0 + k * w / n, yc - h / 2), w / n * 0.82, h, fc=color, ec="none", zorder=3))


# rows: (label, alive)
ROWS = [("fruit 1", True, 4.05), ("fruit 2", True, 3.3), ("fruit 3", True, 2.55), ("empty slot", False, 1.45)]
XS0, XS1 = 0.3, 1.85          # input slot
XP0, XP1 = 2.2, 3.35          # phi
XE = 3.6                      # embedding glyph
XG = 4.35                     # gather bus
XC = 7.95                     # concat node / broadcast bus
XR0, XR1 = 8.3, 9.45          # rho
XQ = 9.75                     # q value
POOL = (3.95, 4.75, 3.85, 0.95)   # x0, y0, w, h

# ── pooling band and arm state ──
x0, y0, pw, ph = POOL
rbox(x0, y0, pw, ph, ORANGE_BG, ORANGE, lw=1.2)
ax.text(x0 + pw / 2, y0 + ph - 0.16, "Pool over the alive fruit", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=ORANGE, zorder=5)
ax.text(x0 + pw / 2, y0 + 0.33, "c = [ mean(e),  max(e),  g ]", ha="center", va="center", fontsize=11.5,
        color=INK, zorder=5, family="DejaVu Sans Mono")
ax.text(x0 + pw / 2, y0 + 0.1, "128 + 128 + 9 = 265", ha="center", va="center", fontsize=9, color=MUTED, zorder=5)
rbox(0.3, 4.95, 2.6, 0.62, LIGHT)
ax.text(1.6, 5.38, "arm state  g  (9)", ha="center", va="center", fontsize=10.5, fontweight="bold", color=DARK, zorder=5)
ax.text(1.6, 5.13, "gripper position + 6 joint angles", ha="center", va="center", fontsize=9, color=INK, zorder=5)
arrow((2.9, 5.26), (x0, 5.26))

# ── shared-weight brackets ──
for xa, xb, txt in [(XP0, XP1, "φ: same weights\nfor every fruit"), (XR0, XR1, "ρ: same weights\nfor every fruit")]:
    yb = 4.45
    line([xa, xa, xb, xb], [yb - 0.06, yb, yb, yb - 0.06], color=MUTED, lw=0.9)
    if xa == XP0:
        ax.text((xa + xb) / 2, yb + 0.06, txt, ha="center", va="bottom", fontsize=9, color=MUTED, linespacing=1.2)
    else:
        ax.text((xa + xb) / 2, yb + 0.06, txt, ha="center", va="bottom", fontsize=9, color=MUTED, linespacing=1.2)

# ── per-fruit rows ──
alive_y = [y for _, a, y in ROWS if a]
for lab, alive, y in ROWS:
    col = MID if alive else GREYED
    tcol = INK if alive else MUTED
    ls = "-" if alive else (0, (3, 3))
    rbox(XS0, y - 0.28, XS1 - XS0, 0.56, LIGHT if alive else "white", ec="none" if alive else GREYED, ls=ls)
    ax.text((XS0 + XS1) / 2, y + 0.09, lab, ha="center", va="center", fontsize=10.5, fontweight="bold", color=tcol, zorder=5)
    ax.text((XS0 + XS1) / 2, y - 0.14, "x (14 features)" if alive else "alive flag = 0", ha="center", va="center",
            fontsize=9, color=tcol, zorder=5)
    arrow((XS1, y), (XP0, y), color=col)
    rbox(XP0, y - 0.25, XP1 - XP0, 0.5, col)
    ax.text((XP0 + XP1) / 2, y + 0.07, "φ", ha="center", va="center", fontsize=13, fontweight="bold", color="white", zorder=5)
    ax.text((XP0 + XP1) / 2, y - 0.14, "14→128→128", ha="center", va="center", fontsize=8, color="white", zorder=5)
    line([XP1, XE], [y, y], color=col)
    vec(XE, y, 8, col)
    ax.text(XE + 0.21, y - 0.22, "e (128)", ha="center", va="top", fontsize=8.5, color=tcol)
    # to the concat node (passes under the pooling band)
    line([XE + 0.42, XC], [y, y], color=col, ls=ls)
    ax.add_patch(Circle((XG, y), 0.045, fc=col, ec="none", zorder=5))
    ax.add_patch(Circle((XC, y), 0.11, fc="white", ec=col, lw=1.3, zorder=5))
    ax.text(XC, y, "+", ha="center", va="center", fontsize=10, color=col, zorder=6, fontweight="bold")
    arrow((XC + 0.11, y), (XR0, y), color=col)
    rbox(XR0, y - 0.25, XR1 - XR0, 0.5, col)
    ax.text((XR0 + XR1) / 2, y + 0.07, "ρ", ha="center", va="center", fontsize=13, fontweight="bold", color="white", zorder=5)
    ax.text((XR0 + XR1) / 2, y - 0.14, "393→128→1", ha="center", va="center", fontsize=8, color="white", zorder=5)
    arrow((XR1, y), (XQ, y), color=col)
    ax.text(XQ + 0.05, y, "Q(s, " + ("i" if alive else "·") + ")", ha="left", va="center", fontsize=10.5,
            color=tcol, fontweight="bold" if alive else "normal")
ax.text((XS0 + XS1) / 2, 2.0, "⋮  up to 20 slots", ha="center", va="center", fontsize=10, color=MUTED)
ax.text((XR0 + XR1) / 2, 2.0, "⋮", ha="center", va="center", fontsize=12, color=MUTED)

# gather bus (alive rows only) -> pool; the empty slot is excluded
line([XG, XG], [min(alive_y), POOL[1]], color=MID)
arrow((XG, max(alive_y)), (XG, POOL[1]), color=MID)
ax.text(XG + 0.08, (ROWS[2][2] + ROWS[3][2]) / 2 + 0.05, "empty slot left\nout of the pool", fontsize=8.5,
        color=MUTED, va="center", style="italic", linespacing=1.2)
ax.text(XG - 0.08, 4.5, "every e", fontsize=8.5, color=MUTED, ha="right", va="center", style="italic")
# broadcast bus: c to every row's concat node
line([POOL[0] + POOL[2], XC, XC], [5.22, 5.22, min(y for *_, y in ROWS) + 0.11], color=ORANGE)
ax.text(XC - 0.1, 4.6, "c to every fruit", fontsize=8.5, color=ORANGE, ha="right", va="center", style="italic")
ax.text(XC - 0.15, 3.3 + 0.22, "[e, c] (393)", fontsize=8.5, color=MUTED, ha="right", va="bottom")

# ── output: mask and argmax ──
rbox(10.75, 1.15, 1.45, 3.2, DARK)
ax.text(11.475, 3.95, "Q(s, ·)", ha="center", va="center", fontsize=11.5, fontweight="bold", color="white", zorder=5)
ax.text(11.475, 3.67, "20 values", ha="center", va="center", fontsize=9, color="#DDE4E0", zorder=5)
ax.text(11.475, 2.9, "mask out\nillegal fruit", ha="center", va="center", fontsize=10, color="white", zorder=5,
        linespacing=1.25)
ax.text(11.475, 2.35, "↓", ha="center", va="center", fontsize=13, color="white", zorder=5)
ax.text(11.475, 1.8, "argmax\n= next fruit", ha="center", va="center", fontsize=10.5, fontweight="bold",
        color="white", zorder=5, linespacing=1.25)
for _, alive, y in ROWS:
    arrow((XQ + 0.78, y), (10.75, y), color=MID if alive else GREYED, ls="-" if alive else (0, (3, 3)))

# ── footer: properties ──
props = [("Permutation-equivariant", "reorder the fruit and the Q-values\nreorder the same way"),
         ("Any number of fruit", "up to 20 slots; empty slots are left\nout of the pool and masked"),
         ("Each fruit sees the others", "the context c lets one fruit's value\ndepend on the rest of the tree"),
         ("Small", "68,993 parameters; same architecture\nfor the online and target networks")]
for k, (h, t) in enumerate(props):
    xk = 0.3 + k * 3.0
    rbox(xk, 0.12, 2.88, 0.85, LIGHT)
    ax.text(xk + 0.15, 0.78, h, fontsize=10, fontweight="bold", color=DARK, va="center", zorder=5)
    ax.text(xk + 0.15, 0.4, t, fontsize=8.8, color=INK, va="center", zorder=5, linespacing=1.25)

fig.savefig("deepsets_figure.png", dpi=300, facecolor="white")
fig.savefig("deepsets_figure.pdf", facecolor="white")
