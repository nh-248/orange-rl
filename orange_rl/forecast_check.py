#!/usr/bin/env python3
"""forecast_check.py -- how often the order learner's per-fruit FORECAST was right (user 2026-12-09: "we need to add a
section in our code to score the percentage of times this was correct"; agri-ws-17, 2026-12-11).

Reads an evaluation's curves file (run with order_c1_env.ClusterFullTreeOrderC1Env, percept["forecast_log"]) and
scores, per arm, every forecast version on the SAME attempts:
  a_live   the selector's max Q on live replays / 10 (the actor's own value; R150, log v2)
  a_best   (a)  the pose selector's best Q on the census observation / 10 (R53)
  a_rule   (a') its Q for shortest's pose / 10 (the shortest ablation only)
  b_legal  (b)  candidate: the number of legal poses           (more = easier)
  b_short  (b)  candidate: minus the shortest joint travel (rad) (shorter = easier)
Realized gain of an attempt (fruit): r = picked - contact cost - rho * dt, rho = the pose selector's own learned
marketable rate (its meta), so r is in the units of Q / 10.
Scores (95% percentile bootstrap over TREES, 20,000 resamples, seed 0; ratios of sums on each resample):
  ranking accuracy  over all pairs of attempts within the same tree whose realized gains differ: the share where the
                    higher forecast had the higher gain (forecast ties count 1/2). 50% = a coin flip.
  pays accuracy     (forecast > 0) == (r > 0) for a_best / a_rule, with the base rate P(r > 0) and the balanced
                    accuracy beside it (b_* have no zero point: not scored).
  calibration       five forecast-quantile bins: mean forecast, mean realized gain, n.
  rule-pose match   share of attempts whose first executed pose = the pose a_rule was read at.
The Q10 use rule is NOT applied here (it is frozen separately); this module only measures.
Usage: python3 -m orange_rl.forecast_check <eval_curves.json> [--arm NAME] [--rho FRUIT_PER_H] [--boot 20000]"""
import argparse
import json
import os

import numpy as np

VERSIONS = ("a_live", "a_best", "a_rule", "b_legal", "b_short")


def attempts(curves, rho_s):
    """[(tree, {version: forecast}, r, rule_pose_match)] for every fruit decision with a log entry."""
    out = []
    for e in curves:
        for rec in (e.get("percept") or {}).get("forecast_log") or []:
            if rec.get("chosen") == "leave":
                continue
            row = (rec.get("fruit") or {}).get(str(rec["chosen"]))
            if row is None:
                continue
            best, rule, n_legal, short = row[:4]
            f = dict(a_best=best, a_rule=rule, b_legal=float(n_legal),
                     b_short=(None if short is None else -float(short)),
                     a_live=(row[5] if len(row) > 5 else None))           # log v2 (selector executes, R150)
            r = float(rec["picked"]) - float(rec.get("contact_cost", 0.0)) - rho_s * float(rec["dt"])
            out.append((int(e["seed"]), f, r, (rec.get("exec_match", rec.get("rule_pose_match")),
                                               rec.get("self_match"))))
    return out


def per_tree_counts(att, v):
    """{tree: (concordant + ties/2, pairs, pays correct, pays n, pays positives, true-positive, true-negative)}"""
    by = {}
    for t, f, r, _ in att:
        if f.get(v) is not None:
            by.setdefault(t, []).append((float(f[v]), r))
    out = {}
    for t, xs in by.items():
        c = p = 0.0
        for a in range(len(xs)):
            for b in range(a + 1, len(xs)):
                (fa, ra), (fb, rb) = xs[a], xs[b]
                if ra == rb:
                    continue
                p += 1
                c += 0.5 if fa == fb else float((fa > fb) == (ra > rb))
        yes = [(fa > 0, ra > 0) for fa, ra in xs]
        out[t] = (c, p, sum(a == b for a, b in yes), len(yes), sum(b for _, b in yes),
                  sum(a and b for a, b in yes), sum((not a) and (not b) for a, b in yes))
    return out


def summarise(cnt, trees, idx):
    M = np.array([cnt.get(t, (0, 0, 0, 0, 0, 0, 0)) for t in trees], float)

    def stat(m):
        c, p, ok, n, pos, tp, tn = m.sum(axis=0)
        neg = n - pos
        bal = 0.5 * (tp / pos + tn / neg) if pos and neg else np.nan
        return np.array([c / p if p else np.nan, ok / n if n else np.nan, pos / n if n else np.nan, bal, p, n])

    point = stat(M)
    boot = np.array([stat(M[i]) for i in idx])
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return point, lo, hi


def calibration(att, v, bins=5):
    xs = np.array([(f[v], r) for _, f, r, _ in att if f.get(v) is not None], float)
    if len(xs) < bins:
        return []
    edges = np.quantile(xs[:, 0], np.linspace(0, 1, bins + 1))
    rows = []
    for k in range(bins):
        m = (xs[:, 0] >= edges[k]) & ((xs[:, 0] <= edges[k + 1]) if k == bins - 1 else (xs[:, 0] < edges[k + 1]))
        if m.any():
            rows.append((float(xs[m, 0].mean()), float(xs[m, 1].mean()), int(m.sum())))
    return rows


def selector_rho(meta, curves_path=None):
    """The pose selector's learned rho from its meta. META['low_level'] holds the file NAME only (the evaluator writes
    os.path.basename), so it is also looked up in the revision folder of the curves file (<rev>/eval_*/x.json)."""
    ll = (meta or {}).get("low_level")
    if not ll:
        return None, None
    stems = [ll[:-4] if ll.endswith(".zip") else ll]
    if curves_path and not os.path.isabs(stems[0]):
        stems.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(curves_path))), stems[0]))
    for cand in (st + "_meta.json" for st in stems):
        if os.path.exists(cand):
            m = json.load(open(cand))
            if m.get("rho_fruit_per_h") is not None:
                return float(m["rho_fruit_per_h"]), cand
    return None, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("curves")
    ap.add_argument("--arm", default=None)
    ap.add_argument("--rho", type=float, default=None, help="fruit per hour; default: the pose selector's meta rho")
    ap.add_argument("--boot", type=int, default=20000)
    a = ap.parse_args(argv)
    D = json.load(open(a.curves))
    meta = D.get("meta") or {}
    rho, src = (a.rho, "--rho") if a.rho is not None else selector_rho(meta, a.curves)
    if rho is None:
        raise SystemExit("no rho: give --rho (fruit per hour) or run with a pose selector whose meta has rho_fruit_per_h")
    print(f"== forecast check: {a.curves}\n   env {meta.get('env_revision')}, objective "
          f"{(meta.get('objective') or {}).get('objective_revision')}, rho {rho:.1f} fruit/h ({src})")
    results = {}
    for arm, curves in D["curves"].items():
        if a.arm and arm != a.arm:
            continue
        att = attempts(curves, rho / 3600.0)
        if not att:
            print(f"  {arm}: no forecast log")
            continue
        trees = sorted({e["seed"] for e in curves})
        idx = np.random.default_rng(0).integers(0, len(trees), (a.boot, len(trees)))
        match = [m[0] for *_, m in att if m[0] is not None]
        selfm = [m[1] for *_, m in att if m[1] is not None]
        print(f"  {arm}: {len(att)} attempts on {len(trees)} trees; replay-vs-execution pose match "
              f"{(100.0 * np.mean(match)) if match else float('nan'):.1f}% of {len(match)}; replay-vs-replay "
              f"{(100.0 * np.mean(selfm)) if selfm else float('nan'):.1f}% of {len(selfm)} (IK noise: these two should agree)")
        results[arm] = {}
        for v in VERSIONS:
            pt, lo, hi = summarise(per_tree_counts(att, v), trees, idx)
            line = (f"    {v:8s} ranking accuracy {100 * pt[0]:5.1f}% ({100 * lo[0]:.1f} to {100 * hi[0]:.1f}; "
                    f"{int(pt[4])} pairs)")
            if v.startswith("a_") and pt[5]:
                line += (f" | pays accuracy {100 * pt[1]:5.1f}% ({100 * lo[1]:.1f} to {100 * hi[1]:.1f}), base rate "
                         f"{100 * pt[2]:.1f}%, balanced {100 * pt[3]:.1f}%")
            print(line)
            cal = calibration(att, v)
            print("             calibration (mean forecast -> mean realized gain, n): "
                  + "; ".join(f"{f:+.2f} -> {r:+.2f} ({n})" for f, r, n in cal))
            results[arm][v] = dict(ranking=pt[0], ranking_lo=lo[0], ranking_hi=hi[0], pairs=int(pt[4]),
                                   pays=pt[1], pays_lo=lo[1], pays_hi=hi[1], base_rate=pt[2], balanced=pt[3],
                                   calibration=cal)
    return results


if __name__ == "__main__":
    main()
