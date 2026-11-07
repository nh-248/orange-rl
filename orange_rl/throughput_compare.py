#!/usr/bin/env python3
"""
throughput_compare.py -- fruit per hour of two policies over the travel-time sweep tau 0-180 s,
paired by tree, with the tau ranges where one is significantly better and any tau at which the
ranking flips (R52). Typical use: the two cycle designs, basket vs fruit to fruit, each with its
best rule, on the same validation trees (the census is shared, so trees pair by seed).

  python3 throughput_compare.py \
      --a ~/agri_ws/experiment_results/env6-R59/eval_v6_direct/eval_curves_v6_direct.json:nearest:cap_nominal \
      --b ~/agri_ws/experiment_results/env6-R59/eval_v6/eval_curves_v6.json:nearest:cap_nominal \
      --name-a "fruit to fruit" --name-b basket --out ~/agri_ws/experiment_results/env6-R59/throughput

Each side is FILE:ARM:RULE (RULE from throughput.RULES; 'until_done' = as run, for learned
models and the online leave arms). Early leaves are charged the move to park with a stow model
fitted to that file's own measured park moves. Writes <out>/<a>_vs_<b>.csv / .png / .pdf and
prints one sentence for the results text. --select-a / --select-b FILE choose the dwell cap on
other records (validation trees) instead of in-sample.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orange_rl import throughput as TP   # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"       # categorical slots 1-2 (validated default palette)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(spec):
    path, arm, rule = spec.rsplit(":", 2)
    d = json.load(open(os.path.expanduser(path)))
    curves = d["curves"]
    if arm not in curves:
        raise SystemExit(f"{arm} not in {path} (arms: {', '.join(curves)})")
    allc = [c for cv in curves.values() for c in cv]
    return curves[arm], rule, TP.fit_stow(allc), path, arm


def pair_by_seed(a, b):
    sa, sb = {c["seed"]: c for c in a}, {c["seed"]: c for c in b}
    common = sorted(set(sa) & set(sb))
    return [sa[s] for s in common], [sb[s] for s in common], len(set(sa) ^ set(sb))


def plot(taus, fa, fb, d, lo, hi, name_a, name_b, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True,
                                   gridspec_kw=dict(height_ratios=[3, 2], hspace=0.12))
    for ax in (ax1, ax2):
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=9)
    ax1.plot(taus, fa, color=BLUE, lw=2, label=name_a)
    ax1.plot(taus, fb, color=ORANGE, lw=2, label=name_b)
    for f, c, n in ((fa, BLUE, name_a), (fb, ORANGE, name_b)):     # direct labels at the right end
        ax1.annotate(n, (taus[-1], f[-1]), xytext=(4, 0), textcoords="offset points",
                     va="center", fontsize=9, color=INK)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")
    ax1.set_ylabel("fruit per hour", color=INK, fontsize=10)
    ax2.fill_between(taus, lo, hi, color=BLUE, alpha=0.18, lw=0, label="95% bootstrap interval")
    ax2.plot(taus, d, color=BLUE, lw=2, label=f"{name_a} − {name_b}")
    ax2.axhline(0, color=INK2, lw=1)
    ax2.legend(frameon=False, fontsize=9, loc="upper right")
    ax2.set_ylabel("difference (fruit/h)", color=INK, fontsize=10)
    ax2.set_xlabel("travel time to the next tree, τ (s)", color=INK, fontsize=10)
    ax1.set_xlim(taus[0], taus[-1] * 1.12)
    fig.savefig(stem + ".png", dpi=200, bbox_inches="tight"); fig.savefig(stem + ".pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--name-a", default="A"); ap.add_argument("--name-b", default="B")
    ap.add_argument("--select-a"); ap.add_argument("--select-b")
    ap.add_argument("--out", default="."); ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    ca, ra, sta, pa, arm_a = load(args.a)
    cb, rb, stb, pb, arm_b = load(args.b)
    ca, cb, dropped = pair_by_seed(ca, cb)
    sel = lambda f, arm: None if not f else load(f"{f}:{arm}:until_done")[0]   # other trees: unpaired
    A = TP.Arm(ca, ra, sta, sel(args.select_a, arm_a))
    B = TP.Arm(cb, rb, stb, sel(args.select_b, arm_b))
    taus = TP.TAU_SWEEP
    fa, fb = A.curve(taus)[0], B.curve(taus)[0]
    d, lo, hi = TP.paired_bootstrap(A, B, taus, n=args.n_boot)
    sentence = TP.describe(args.name_a, args.name_b, taus, d, lo, hi)
    os.makedirs(os.path.expanduser(args.out), exist_ok=True)
    tag = f"{args.name_a}_vs_{args.name_b}".replace(" ", "-")
    stem = os.path.join(os.path.expanduser(args.out), tag)
    with open(stem + ".csv", "w") as fh:
        fh.write("tau_s,fph_a,fph_b,diff,lo95,hi95\n")
        for row in zip(taus, fa, fb, d, lo, hi):
            fh.write(",".join(f"{v:.3f}" for v in row) + "\n")
    plot(taus, fa, fb, d, lo, hi, args.name_a, args.name_b, stem)
    k = int(np.argmin(np.abs(taus - TP.NOMINAL_TAU)))
    print(f"A = {arm_a}:{ra} ({pa}); B = {arm_b}:{rb} ({pb}); {len(ca)} paired trees"
          + (f" ({dropped} unpaired dropped)" if dropped else ""))
    print(f"stow model A: {sta}; B: {stb}")
    if A.in_sample or B.in_sample:
        print("NOTE: dwell cap chosen IN-SAMPLE (pass --select-a/--select-b validation records for the final tables)")
    print(f"at tau {TP.NOMINAL_TAU:.0f} s: {args.name_a} {fa[k]:.1f} /h, {args.name_b} {fb[k]:.1f} /h, "
          f"difference {d[k]:+.1f} ({lo[k]:+.1f} to {hi[k]:+.1f})")
    print("SWEEP: " + sentence)
    print(f"wrote {stem}.csv / .png / .pdf")


if __name__ == "__main__":
    main()
