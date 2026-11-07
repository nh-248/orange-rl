#!/usr/bin/env python3
"""
extend_check.py -- the pre-set EXTEND RULE for a high-level training run (2026-11-05, user decision;
ledger R55): after the base run (5,000 decisions), is training still improving? If so, resume the
seed to 10,000 decisions (run_hier_experiments.py <same flags> --extend --steps 10000).

  python3 extend_check.py --prefix hier_v9if --seed 0

Rule (fixed before any env-v6 training): fruit per hour (tau = 30 s, ratio of sums) over the
training episodes that ended in the LAST 1,000 decisions vs the 1,000 before. EXTEND if a bootstrap
over episodes (2,000 resamples, each window resampled on its own) puts the last window above the
previous one with probability >= 0.8; otherwise STOP. Exploration is at its floor (0.05) in both
windows, so they are comparable. Source: episodes_<prefix>_seed<N>.csv, written by SequencerLogger;
episodes replayed after a Gazebo-wedge resume are counted once (the replayed copy is kept).
"""
import argparse
import os
import sys

import numpy as np

TAU = 30.0
WINDOW = 1000
P_EXTEND = 0.8


def load(path):
    rows = []
    with open(path) as fh:
        next(fh)
        for line in fh:
            d, p, t, left, o = line.strip().split(",")
            rows.append((int(d), float(p), float(t), int(o)))
    # a resume restarts the decision counter at the checkpoint: drop the earlier copies of the
    # episodes that were replayed (those that ended after the restart point)
    out = []
    for r in rows:
        if out and r[0] < out[-1][0]:
            start = r[0] - r[3]
            out = [x for x in out if x[0] <= start]
        out.append(r)
    return out


def fph(rows):
    return 3600.0 * sum(r[1] for r in rows) / sum(r[2] + TAU for r in rows) if rows else float("nan")


def decide(rows, window=WINDOW, n_boot=2000, seed=0):
    end = rows[-1][0]
    last = [r for r in rows if end - window < r[0] <= end]
    prev = [r for r in rows if end - 2 * window < r[0] <= end - window]
    if len(last) < 5 or len(prev) < 5:
        return dict(decision="STOP", reason="too few episodes in a window", end=end)
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(n_boot):
        a = [last[i] for i in rng.integers(0, len(last), len(last))]
        b = [prev[i] for i in rng.integers(0, len(prev), len(prev))]
        wins += fph(a) > fph(b)
    p = wins / n_boot
    return dict(decision="EXTEND" if p >= P_EXTEND else "STOP", p_rising=p, end=end,
                fph_last=fph(last), fph_prev=fph(prev), n_last=len(last), n_prev=len(prev))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", required=True); ap.add_argument("--seed", type=int, default=0)
    from orange_rl.paths import results_root      # R60: the current revision's results folder
    ap.add_argument("--dir", default=results_root())
    a = ap.parse_args()
    path = os.path.join(a.dir, f"episodes_{a.prefix}_seed{a.seed}.csv")
    if not os.path.exists(path):
        sys.exit(f"no episode log {path} (runs from R55 on write it)")
    rows = load(path)
    r = decide(rows)
    print(f"{a.prefix} seed {a.seed}: {len(rows)} training episodes up to decision {r['end']}")
    for k in range(0, r["end"], 500):                 # the trend, for the record
        w = [x for x in rows if k < x[0] <= k + 500]
        if w:
            print(f"  decisions {k + 1:>5}-{k + 500:<5} fruit/h {fph(w):6.1f}  ({len(w)} episodes)")
    if "p_rising" in r:
        print(f"last {WINDOW} decisions {r['fph_last']:.1f} /h ({r['n_last']} episodes) vs previous "
              f"{r['fph_prev']:.1f} /h ({r['n_prev']}); P(rising) = {r['p_rising']:.2f} (extend if >= {P_EXTEND})")
    print(f"DECISION: {r['decision']}" + (f" ({r['reason']})" if "reason" in r else "")
          + (f" -> rerun the same command with --extend --steps {2 * r['end']}" if r["decision"] == "EXTEND" else ""))


if __name__ == "__main__":
    main()
