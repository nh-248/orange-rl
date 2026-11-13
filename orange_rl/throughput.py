#!/usr/bin/env python3
"""
throughput.py -- the PRIMARY metric (2026-11-05, user decisions; ledger R51, R52): orchard
throughput in fruit per hour, with clearance at the same operating point reported beside it.

    fruit per hour = 3600 * (sum of picks over the trees) / (sum of (time on the tree + tau))

tau = travel time from one base station (one sim tree) to the next: drive, stop and settle,
localise, ready the arm. A modelling parameter (the lab rig has no platform), so results are
swept over tau = 0 .. 180 s (headline NOMINAL_TAU = 30 s) and reported with any tau at which a
ranking flips; a measured tau can be plugged in later without re-running anything. Ratio of sums,
not mean of per-tree rates: the long-run rate is E[picks] / E[time + tau] (renewal-reward).
The thesis models a STOP-AND-GO platform with ONE arm that decides itself when to leave (R51/R52).

LEAVING RULES (R52). A record holds the whole run of a policy on a tree: pick times, episode end,
and per decision its time, the arm posture and how many selectable / never-failed fruit there
were. A rule that leaves earlier stops its run at a DECISION POINT (an option is never cut short,
exactly as the learner's LEAVE and the online rules run_hier_experiments.with_leave), so its
leaving variants are read off the same record:
  until_done   stay until nothing is selectable (a learned policy: until it leaves). As run.
  cap          leave at the first decision at or after dwell T.
  cap_nominal  cap with T* chosen ONCE at NOMINAL_TAU and kept at every tau: MATCHED TUNING with
               the learner, which is trained at NOMINAL_TAU only (the headline comparison).
  best_cap     cap with T* re-chosen at EVERY tau: a reference (what a rule could do if re-tuned
               to each platform), not the like-for-like comparison.
  no_fresh     leave at the first decision at which every selectable fruit has already failed.
  oracle       leave at the decision right after the last pick (a bound, not a policy).
  slower       (2026-11-13, user: "leave when slower than the orchard rate") the marginal value
               theorem as a giving-up time: leave at the first decision (with something still
               selectable) at which no fruit has been picked for G = m * 3600 / rho seconds, rho =
               THIS arm's own fruit/h when it stays until done, at the same tau (so nothing is
               tuned; m = 1 is the rule, slower_x<m> the sensitivity: m < 1 strict, m > 1 tolerant).
               A tree whose picks come slower than the orchard average is left for the next one.
T* is chosen on a SELECTION set of trees (validation) and scored on the evaluation set; with one
set it is in-sample (optimistic; flagged by score()).

STOW (R52). The platform cannot drive with the arm in the canopy. Since R52 every fruit-to-fruit
tree in the simulator ends with the arm moved to park (rules and learner; the learner's LEAVE
too), so until_done is exact. An early leave read off a record is charged the move to park from
the arm's posture at that decision, from a fit of seconds vs largest joint displacement to the
moves to park measured in the same run (fit_stow). Basket: the arm is parked at every decision
(charge 0). Records from before R52 have no postures: no charge (flagged by fit_stow -> None).
"""
import numpy as np

TAU_GRID = (0.0, 15.0, 30.0, 60.0, 120.0, 180.0)
TAU_SWEEP = np.arange(0.0, 181.0, 1.0)
NOMINAL_TAU = 30.0        # s; autonomous platform moving to the next tree (R51)
PARK_TOL = 0.05           # rad; = ClusterFullTreeEnv.ESCAPE_TOL (arm counts as parked)
RULES = ("until_done", "cap_nominal", "best_cap", "no_fresh", "slower", "oracle")
SLOWER_MULTS = (0.5, 1.0, 1.5, 2.0, 3.0)    # sensitivity of the slower rule (report only)
PARAM_FREE_RULES = ("slower",)            # rules whose threshold follows from the arm itself


# ── stow model ──────────────────────────────────────────────────────────────
class StowModel:
    """Seconds to move the arm to park from posture q: 0 if parked, else a + b * max|q - park|."""
    def __init__(self, a, b, n):
        self.a, self.b, self.n = float(a), float(b), int(n)

    def __call__(self, q, park):
        if q is None or park is None:
            return 0.0
        d = float(np.max(np.abs(np.asarray(q, float) - np.asarray(park, float))))
        return 0.0 if d <= PARK_TOL else self.a + self.b * d

    def __repr__(self):
        return f"StowModel({self.a:.2f} s + {self.b:.2f} s/rad x max joint move; n={self.n})"


def fit_stow(curves):
    """Least-squares fit of the measured successful moves to park (escapes, end-of-tree stows,
    leaves, final looks) of these records: seconds = a + b * max|q - park| (a, b >= 0).
    None if there are no measured moves (basket, or records from before R52)."""
    x, y = [], []
    for c in curves:
        park = c.get("park_q")
        for m in c.get("park_moves") or []:
            if m.get("ok", True) and park is not None and m.get("q") is not None:
                x.append(float(np.max(np.abs(np.asarray(m["q"], float) - np.asarray(park, float)))))
                y.append(float(m["s"]))
    if not x:
        return None
    x, y = np.array(x), np.array(y)
    if len(x) < 5 or np.ptp(x) < 1e-6:
        return StowModel(float(np.median(y)), 0.0, len(x))
    b, a = np.polyfit(x, y, 1)
    if b < 0:
        return StowModel(float(np.mean(y)), 0.0, len(x))
    return StowModel(max(a, 0.0), b, len(x))


# ── one tree under a leaving rule ───────────────────────────────────────────
def _leave_at(c, k, stow):
    """(picks, seconds, reachable picks) when leaving at decision k (+ the stow move)."""
    t = float(c["dec_t"][k])
    extra = 0.0
    if stow is not None and c.get("dec_q"):
        extra = stow(c["dec_q"][k], c.get("park_q"))
    return (sum(1 for p in c["all_times"] if p <= t + 1e-9), t + extra,
            sum(1 for p in c.get("reach_times", []) if p <= t + 1e-9))


def _until_done(c):
    return len(c["all_times"]), float(c["ep_time"]), len(c.get("reach_times", []))


def tree_outcome(c, rule, T=None, stow=None):
    """(picks, seconds on the tree, reachable picks) of one record under a leaving rule.
    rule: until_done / cap (needs T) / no_fresh / slower (needs T = giving-up time) / oracle."""
    dec = c.get("dec_t")
    if rule == "until_done":
        return _until_done(c)
    if rule == "cap":
        if dec is None:                              # records before R51: leave exactly at T
            times, reach = c["all_times"], c.get("reach_times", [])
            t = min(float(T), float(c["ep_time"]))
            return (sum(p <= t + 1e-9 for p in times), t, sum(p <= t + 1e-9 for p in reach))
        for k, t in enumerate(dec):
            if t >= float(T) - 1e-9:
                return _leave_at(c, k, stow)
        return _until_done(c)
    if rule == "no_fresh":
        for k, (n_legal, n_fresh) in enumerate(zip(c.get("dec_legal", []), c.get("dec_fresh", []))):
            if n_legal > 0 and n_fresh == 0:
                return _leave_at(c, k, stow)
        return _until_done(c)
    if rule == "slower":                         # T = giving-up time G (s)
        if dec is None:
            return _until_done(c)
        times = sorted(c["all_times"])
        legal = c.get("dec_legal") or [1] * len(dec)
        for k, t in enumerate(dec):
            last = max([p for p in times if p <= t + 1e-9], default=0.0)
            if legal[k] > 0 and t - last >= float(T) - 1e-9:
                return _leave_at(c, k, stow)
        return _until_done(c)
    if rule == "oracle":
        times = sorted(c["all_times"])
        if dec is None:
            return len(times), (times[-1] if times else 0.0), len(c.get("reach_times", []))
        if not times:
            return _leave_at(c, 0, stow) if dec else _until_done(c)
        for k, t in enumerate(dec):
            if t >= times[-1] - 1e-9:
                return _leave_at(c, k, stow)
        return _until_done(c)
    raise ValueError(rule)


def fph(curves, rule, tau, T=None, stow=None):
    """Fruit per hour of a set of records under until_done / cap (T) / no_fresh / oracle."""
    if not curves:
        return float("nan")
    out = [tree_outcome(c, rule, T, stow) for c in curves]
    den = sum(o[1] + float(tau) for o in out)
    return 3600.0 * sum(o[0] for o in out) / den if den > 0 else float("nan")


def clearance(curves, rule, T=None, stow=None):
    """Mean per-REACHABLE clearance at the same operating point (trees with reachable fruit)."""
    v = [tree_outcome(c, rule, T, stow)[2] / c["n_reach"] for c in curves if c["n_reach"]]
    return float(np.mean(v)) if v else float("nan")


def has_decisions(curves):
    return all("dec_t" in c for c in curves)


# ── per-tree arrays (vectorised sweeps and bootstraps) ──────────────────────
def per_tree(curves, rule, T=None, stow=None):
    """Arrays over trees: picks P, seconds S, reachable picks R, reachable fruit N."""
    out = np.array([tree_outcome(c, rule, T, stow) for c in curves], dtype=float).reshape(-1, 3)
    n = np.array([c["n_reach"] for c in curves], dtype=float)
    return out[:, 0], out[:, 1], out[:, 2], n


def cap_table(curves, stow=None):
    """For every candidate cap T (each decision time, plus 'never'): per-tree P, S, R as (K, m)
    matrices. The rate can only peak at a decision time, so these are all the caps that matter."""
    cands = sorted({float(t) for c in curves for t in (c.get("dec_t") or c["all_times"])}) + [np.inf]
    rows = [per_tree(curves, "cap", T, stow)[:3] for T in cands]
    P = np.array([r[0] for r in rows]); S = np.array([r[1] for r in rows]); R = np.array([r[2] for r in rows])
    return np.array(cands), P, S, R


def _fph(P, S, tau, idx=None):
    """3600 * sum P / (sum S + m * tau); tau scalar or array; idx = tree indices (bootstrap)."""
    if idx is not None:
        P, S = P[..., idx], S[..., idx]
    m = P.shape[-1]
    p, s = P.sum(axis=-1), S.sum(axis=-1)
    tau = np.asarray(tau, dtype=float)
    den = s[..., None] + m * tau if np.ndim(tau) else s + m * tau
    num = p[..., None] if np.ndim(tau) else p
    return np.where(den > 0, 3600.0 * num / np.maximum(den, 1e-12), np.nan)


def _clear(R, N, idx=None):
    if idx is not None:
        R, N = R[..., idx], N[idx]
    ok = N > 0
    return np.mean(R[..., ok] / N[ok], axis=-1) if ok.any() else np.nan


def best_cap(curves, tau, stow=None, table=None):
    """The cap T* (s; inf = never cap) that maximises fruit per hour on `curves` at `tau`."""
    cands, P, S, _ = table if table is not None else cap_table(curves, stow)
    return float(cands[int(np.nanargmax(_fph(P, S, float(tau))))])


class Arm:
    """One policy's records under one leaving rule, ready for sweeps and paired bootstraps.
    select = records on which T* is chosen (default: the same records -> in_sample)."""
    def __init__(self, curves, rule, stow=None, select=None, nominal_tau=NOMINAL_TAU):
        self.curves, self.rule, self.stow, self.nominal = curves, rule, stow, float(nominal_tau)
        self.in_sample = select is None and rule in ("cap_nominal", "best_cap")
        self.N = np.array([c["n_reach"] for c in curves], dtype=float)
        self.mult = None
        if rule == "slower" or rule.startswith("slower_x"):
            self.mult = 1.0 if rule == "slower" else float(rule[len("slower_x"):])
            self.P0, self.S0, self.R0, _ = per_tree(curves, "until_done", stow=stow)   # its rho
            self._g_cache = {}
            return
        if rule in ("cap_nominal", "best_cap"):
            self.table = cap_table(curves, stow)
            self.sel_table = self.table if select is None else cap_table(select, stow)
        else:
            self.P, self.S, self.R, _ = per_tree(curves, rule, stow=stow)

    def _T_index(self, tau, idx=None):
        cands, P, S, _ = self.sel_table
        sel_idx = idx if self.sel_table is self.table else None   # separate selection set: fixed
        return int(np.nanargmax(_fph(P, S, float(tau), sel_idx)))

    def giving_up(self, tau, idx=None):
        """G (s) of the slower rule at tau: m * 3600 / (this arm's until-done fruit/h)."""
        rho = float(_fph(self.P0, self.S0, float(tau), idx))
        return self.mult * 3600.0 / rho if rho > 0 else np.inf

    def _slower_at(self, G):
        key = round(float(G), 3)
        if key not in self._g_cache:
            self._g_cache[key] = per_tree(self.curves, "slower", T=G, stow=self.stow)[:3]
        return self._g_cache[key]

    def curve(self, taus, idx=None):
        """(fruit per hour per tau, clearance per tau, T per tau or None)."""
        taus = np.asarray(taus, dtype=float)
        if self.mult is not None:                   # slower: G follows rho at every tau
            f, c, G = [], [], []
            for t in taus:
                g = self.giving_up(t, idx)
                P, S, R = self._slower_at(g)
                f.append(_fph(P, S, t, idx)); c.append(_clear(R, self.N, idx)); G.append(g)
            return np.array(f, dtype=float), np.array(c, dtype=float), np.array(G, dtype=float)
        if self.rule == "cap_nominal":
            k = self._T_index(self.nominal, idx)
            cands, P, S, R = self.table
            return _fph(P[k], S[k], taus, idx), np.full(len(taus), _clear(R[k], self.N, idx)), \
                np.full(len(taus), cands[k])
        if self.rule == "best_cap":
            cands, P, S, R = self.table
            ks = [self._T_index(t, idx) for t in taus]
            f = np.array([_fph(P[k], S[k], t, idx) for k, t in zip(ks, taus)])
            return f, np.array([_clear(R[k], self.N, idx) for k in ks]), cands[ks]
        return _fph(self.P, self.S, taus, idx), np.full(len(taus), _clear(self.R, self.N, idx)), None

    def at(self, tau):
        """Per-tree arrays (picks P, seconds S, reachable picks R) at this arm's operating point
        at `tau` (the cap chosen as in curve())."""
        if self.mult is not None:
            return self._slower_at(self.giving_up(tau))
        if self.rule in ("cap_nominal", "best_cap"):
            k = self._T_index(self.nominal if self.rule == "cap_nominal" else tau)
            _, P, S, R = self.table
            return P[k], S[k], R[k]
        return self.P, self.S, self.R


# ── spread (2026-11-13, user: "do we have data on standard deviation of our results?") ──
# The headline fruit/h is a RATIO OF SUMS over trees (sum picks / sum (time + tau)); its
# uncertainty is the bootstrap interval. The SDs below describe how much single trees vary:
# per-tree fruit/h = 3600 * picks_i / (time_i + tau), per-tree reachable clearance, and the SD of
# the per-tree PAIRED difference (what the paired bootstrap's width comes from).
def tree_rates(P, S, tau):
    return 3600.0 * np.asarray(P, float) / np.maximum(np.asarray(S, float) + float(tau), 1e-12)


def spread(arm, tau):
    """dict: per-tree fruit/h mean and SD (ddof 1), per-tree reachable clearance mean and SD."""
    P, S, R = arm.at(tau)
    f = tree_rates(P, S, tau)
    ok = arm.N > 0
    c = R[ok] / arm.N[ok]
    sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
    return dict(n=int(len(f)), fph_tree_mean=float(np.mean(f)), fph_tree_sd=sd(f),
                clearance_mean=float(np.mean(c)) if len(c) else float("nan"), clearance_sd=sd(c))


def paired_sd(arm_a, arm_b, tau):
    """SD (ddof 1) over trees of the per-tree fruit/h difference A - B (same trees)."""
    assert len(arm_a.curves) == len(arm_b.curves), "paired records needed (same trees)"
    Pa, Sa, _ = arm_a.at(tau)
    Pb, Sb, _ = arm_b.at(tau)
    d = tree_rates(Pa, Sa, tau) - tree_rates(Pb, Sb, tau)
    return float(np.std(d, ddof=1)) if len(d) > 1 else float("nan")


def score(curves, rule, tau, select=None, stow=None, nominal_tau=NOMINAL_TAU):
    """(fruit per hour, clearance per reachable, T or None, in_sample) of `rule` at `tau`."""
    a = Arm(curves, rule, stow, select, nominal_tau)
    f, c, T = a.curve([tau])
    return float(f[0]), float(c[0]), (None if T is None else float(T[0])), a.in_sample


def paired_bootstrap(arm_a, arm_b, taus, n=1000, seed=0):
    """Fruit per hour of A minus B on the SAME trees (records paired by index), per tau, with a
    95% bootstrap over trees; caps are re-chosen in every resample (as R48) unless chosen on a
    separate selection set. Returns arrays (difference, low, high) over taus."""
    assert len(arm_a.curves) == len(arm_b.curves), "paired records needed (same trees)"
    taus = np.asarray(taus, dtype=float)
    rng = np.random.default_rng(seed)
    d0 = arm_a.curve(taus)[0] - arm_b.curve(taus)[0]
    m = len(arm_a.curves)
    bs = np.empty((n, len(taus)))
    for i in range(n):
        ix = rng.integers(0, m, size=m)
        bs[i] = arm_a.curve(taus, ix)[0] - arm_b.curve(taus, ix)[0]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return d0, lo, hi


def crossovers(taus, d, lo, hi):
    """Where a paired difference changes sign, and the tau ranges where it is significant.
    Returns dict(sign_changes=[tau...], above=[(t0, t1)...], below=[(t0, t1)...])."""
    taus = np.asarray(taus, dtype=float)
    def runs(mask):
        out, start = [], None
        for t, m in zip(taus, mask):
            if m and start is None:
                start = t
            if not m and start is not None:
                out.append((float(start), float(prev))); start = None
            prev = t
        if start is not None:
            out.append((float(start), float(taus[-1])))
        return out
    s = np.sign(np.nan_to_num(d))
    changes = [float(0.5 * (taus[i] + taus[i + 1])) for i in range(len(taus) - 1)
               if s[i] != 0 and s[i + 1] != 0 and s[i] != s[i + 1]]
    return dict(sign_changes=changes, above=runs(lo > 0), below=runs(hi < 0))


def describe(name_a, name_b, taus, d, lo, hi):
    """One plain sentence on where A beats B over the sweep."""
    cx = crossovers(taus, d, lo, hi)
    t0, t1 = float(taus[0]), float(taus[-1])
    parts = []
    for a, b in cx["above"]:
        parts.append(f"{name_a} > {name_b} (95% CI above 0) for tau {a:.0f}-{b:.0f} s")
    for a, b in cx["below"]:
        parts.append(f"{name_a} < {name_b} (95% CI below 0) for tau {a:.0f}-{b:.0f} s")
    if not parts:
        parts.append(f"no significant difference for any tau {t0:.0f}-{t1:.0f} s")
    if cx["sign_changes"]:
        parts.append("the mean difference changes sign at tau " + ", ".join(f"{t:.0f}" for t in cx["sign_changes"]) + " s")
    else:
        parts.append("the mean difference keeps its sign over the whole sweep")
    return "; ".join(parts)
