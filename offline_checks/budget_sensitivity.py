#!/usr/bin/env python3
"""Threshold-free re-analysis of R40/R41 [direct] and R28/R30/R39 [basket].

Per tree: clearance (share of reachable fruit picked) at budgets T, and the area under the
clearance-over-time curve, AUC = mean clearance over T = 0, 5, ..., 300 s. Paired by tree,
95% percentile bootstrap over trees (20,000 resamples). Reads the saved eval records only.
"""
import json
import os
import numpy as np

R = os.path.expanduser("~/agri_ws/experiment_results")
TS = np.arange(0, 301, 5)
N_BOOT = 20_000


def arms(path):
    return json.load(open(os.path.join(R, path)))["arms"]


def per_tree(A, arm, f):
    out = {}
    for c in A[arm]["curves"]:
        if c["n_reach"]:
            out[c["seed"]] = f(np.asarray(c["reach_times"], float), c["n_reach"])
    return out


def clr_at(T):
    return lambda rt, n: (rt <= T).sum() / n


def auc(rt, n):
    return float(np.mean([(rt <= T).sum() / n for T in TS]))


def diff(x, y, rng):
    s = sorted(set(x) & set(y))
    d = np.array([x[k] - y[k] for k in s]) * 100
    bs = rng.choice(d, (N_BOOT, len(d))).mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(d)


def fmt(t):
    return "%+.1f (%+.1f to %+.1f), n=%d" % t


def main():
    rng = np.random.default_rng(0)
    D = arms("eval_v5_direct/eval_baselines_partial_v5_direct.json")
    models = [k for k in D if k.startswith("model:")]
    print("[direct] lam1.0 - nearest / - quickest (replicate) by budget")
    for T in (120, 140, 161, 180, 200, 243, 300):
        f = clr_at(T)
        l, n, q = (per_tree(D, a, f) for a in ("lam1.0", "nearest", "quickest"))
        print(" T=%3d s  vs nearest %s | vs quickest %s" % (T, fmt(diff(l, n, rng)), fmt(diff(l, q, rng))))
    n, q = per_tree(D, "nearest", auc), per_tree(D, "quickest", auc)
    pool = {k: (n[k] + q[k]) / 2 for k in n}
    print("[direct] AUC(0-300 s) vs pooled nearest+quickest")
    for a in ["lam1.0", "lam0.5", "keystone", "easiest", "tsp", "random", "quickest"] + models:
        print("  %-12s %s" % (a.split(":")[1][:12] if a.startswith("model:") else a,
                              fmt(diff(per_tree(D, a, auc), pool, rng))))
    L = [per_tree(D, m, auc) for m in models]
    lmean = {k: np.mean([x[k] for x in L]) for k in L[0]}
    print("  lam1.0 - learned (mean of 3 models) %s" % fmt(diff(per_tree(D, "lam1.0", auc), lmean, rng)))
    B = arms("eval_v5/eval_baselines_partial_v5.json")
    nb = per_tree(B, "nearest", auc)
    print("[basket] AUC(0-300 s) vs nearest")
    for a in B:
        if a != "nearest":
            print("  %-40s %s" % (a[:40], fmt(diff(per_tree(B, a, auc), nb, rng))))


if __name__ == "__main__":
    main()
