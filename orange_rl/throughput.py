#!/usr/bin/env python3
"""
throughput.py -- the PRIMARY metric (2026-11-05, user decision; ledger R51): orchard throughput in
fruit per hour, with clearance at the same operating point reported beside it.

    fruit per hour = 3600 * (sum of picks over the trees) / (sum of (time on the tree + tau))

tau = travel time from one base station (one sim tree) to the next: drive, stop and settle,
localise, ready the arm. A modelling parameter (the lab rig has no platform), so results are
given over TAU_GRID with NOMINAL_TAU as the headline; a measured tau can be plugged in later
without re-running anything. Ratio of sums, not mean of per-tree rates: over many trees the
long-run rate is E[picks] / E[time + tau] (renewal-reward theorem).

LEAVING RULES. Every evaluation record holds the whole run of a policy on a tree (pick times,
episode end, and per decision its time and how many legal / never-failed fruit there were). A
fixed-order rule that leaves earlier just stops its run sooner, so its leaving variants are read
off the same record, with no new simulation:
  until_done  stay until nothing is selectable (a learned policy: until it leaves). As run.
  cap         leave at a fixed dwell T on every tree (T = cap_T).
  best_cap    the cap T* that maximises fruit per hour, CHOSEN on a selection set of trees
              (validation trees) and SCORED on the evaluation set; with one set it is in-sample
              (optimistic, flagged).
  no_fresh    leave at the first decision at which every selectable fruit has already failed
              at least once (observable; targets the failed retries after the last pick, R47).
  oracle      leave at the last pick (not a policy: upper bound of what leaving can gain).
Leaving early under fruit to fruit would also need the arm stowed at park; the rule variants do
not charge that move (a few seconds), the learned LEAVE does -> a small bias in favour of the
rules (conservative for the learner).
"""
import numpy as np

TAU_GRID = (0.0, 15.0, 30.0, 60.0, 120.0, 180.0)
NOMINAL_TAU = 30.0        # s; autonomous platform moving to the next tree (R51)
RULES = ("until_done", "best_cap", "no_fresh", "oracle")


def tree_outcome(c, rule, T=None):
    """(picks, seconds on the tree, reachable picks) of one tree record under a leaving rule."""
    times = sorted(float(t) for t in c["all_times"])
    reach = sorted(float(t) for t in c.get("reach_times", []))
    end = float(c["ep_time"])
    if rule == "until_done":
        t_leave = end
    elif rule == "cap":
        t_leave = min(float(T), end)
    elif rule == "oracle":
        t_leave = times[-1] if times else 0.0
    elif rule == "no_fresh":
        t_leave = end
        for t, n_legal, n_fresh in zip(c.get("dec_t", []), c.get("dec_legal", []), c.get("dec_fresh", [])):
            if n_legal > 0 and n_fresh == 0:
                t_leave = float(t)
                break
    else:
        raise ValueError(rule)
    return (sum(t <= t_leave + 1e-9 for t in times), t_leave,
            sum(t <= t_leave + 1e-9 for t in reach))


def has_decisions(curves):
    return all("dec_t" in c for c in curves)


def fph(curves, rule, tau, T=None):
    """Fruit per hour of a set of tree records under `rule` (cap needs T)."""
    if not curves:
        return float("nan")
    out = [tree_outcome(c, rule, T) for c in curves]
    den = sum(o[1] + float(tau) for o in out)
    return 3600.0 * sum(o[0] for o in out) / den if den > 0 else float("nan")


def clearance(curves, rule, T=None):
    """Mean per-REACHABLE clearance at the same operating point (trees with reachable fruit)."""
    v = [tree_outcome(c, rule, T)[2] / c["n_reach"] for c in curves if c["n_reach"]]
    return float(np.mean(v)) if v else float("nan")


def best_cap(curves, tau, step=1.0):
    """The dwell cap T* (s) that maximises fruit per hour on `curves`; a cap at or beyond the
    longest episode equals until_done. Candidate caps: every pick time (the rate can only peak
    right after a pick) plus the longest episode."""
    if not curves:
        return 0.0
    picks = np.sort(np.array([float(t) for c in curves for t in c["all_times"]], dtype=float))
    ends = np.array([float(c["ep_time"]) for c in curves], dtype=float)
    cands = np.unique(np.append(picks, ends.max()))
    n_picks = np.searchsorted(picks, cands + 1e-9, side="right")          # picks by T, all trees
    t_tot = np.minimum(cands[:, None], ends[None, :]).sum(axis=1) + float(tau) * len(ends)
    rate = np.where(t_tot > 0, n_picks / np.maximum(t_tot, 1e-12), 0.0)
    return float(cands[int(np.argmax(rate))])


def score(curves, rule, tau, select=None):
    """(fruit per hour, clearance per reachable, T or None, in_sample) of `rule` on `curves`.
    best_cap chooses T* on `select` (default: the same trees -> in_sample True)."""
    if rule == "best_cap":
        sel = curves if select is None else select
        T = best_cap(sel, tau)
        return fph(curves, "cap", tau, T), clearance(curves, "cap", T), T, select is None
    return fph(curves, rule, tau), clearance(curves, rule), None, False


def paired_bootstrap(curves_a, rule_a, curves_b, rule_b, tau, n=1000, seed=0):
    """Fruit per hour of A minus B on the SAME trees (records paired by index), 95% bootstrap
    over trees; a best_cap rule re-chooses its T* in every resample (as R48). Returns
    (difference, low, high)."""
    assert len(curves_a) == len(curves_b), "paired records needed (same trees)"
    rng = np.random.default_rng(seed)
    f = lambda ca, ra: score(ca, ra, tau)[0]
    d0 = f(curves_a, rule_a) - f(curves_b, rule_b)
    m = len(curves_a)
    bs = []
    for _ in range(n):
        ix = rng.integers(0, m, size=m)
        bs.append(f([curves_a[i] for i in ix], rule_a) - f([curves_b[i] for i in ix], rule_b))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d0), float(lo), float(hi)
