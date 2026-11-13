#!/usr/bin/env python3
"""
switching_analysis.py -- would a policy that ADAPTS TO THE TREE beat one fixed policy?
CAMERA KNOWLEDGE ONLY (2026-11-13, user: "start coding this ... but only under camera-knowledge
only environments, my hypothesis is that it's redundant in full-knowledge environments"; ledger
R74 measured ~0 under full knowledge).

Idea under test: at the FIRST camera look the robot can tell roughly how hard a tree is (how much is
hidden). If the best policy differs between easy and hard trees, a policy chosen by that first look
beats the best single policy. Measured offline from the evaluation records of a camera run
(run_hier_eval_only.py --perception, e.g. V3 rules_v6dpt / V4 rules_v6pt): nothing is re-run.

Candidate policies = every recorded order rule x every leaving rule (throughput.RULES; a leaving rule
with a dwell cap uses the cap chosen on the training folds): e.g. nearest+until_done,
lam1.0+no_fresh, quickest+slower ("tolerant" = stays longer, "strict" = leaves sooner). The retry
caps per fruit are NOT included: they change the run and cannot be read off a record.

First-look features (per tree, from the record's 'percept'):
  hidden_share   1 - detected_at_start / n_fruit   TRUE share hidden at the first look: what a perfect
                 occlusion estimate would give (upper bound; the robot cannot count hidden fruit)
  detected       fruit detected at the first look   (observable)
  leaves         leaves in the camera model           (observable proxy for foliage density)
  leaves_per_det leaves / max(detected, 1)            (observable: foliage per visible fruit)

Analysis, at the headline travel time tau (30 s), fruit/h = ratio of sums as everywhere (R51):
  1. best single policy; per-tree hindsight best (an upper bound, inflated by noise: R74).
  2. for each feature: K-fold cross-validated switch (K = 5, REPS repetitions). In each training
     fold: the median of the feature splits trees into two groups; the best policy per group and
     the best single policy are chosen on the training trees; both are then scored on the held-out
     fold. Gain = switch - single on the same held-out trees, paired; 95% bootstrap over trees per
     repetition, median bounds over repetitions.
  3. per group (median split on all trees): the ranking of the policies, to see whether it flips.
PRE-SET RULE (user decision 2026-11-13): building an adaptive / conditioned policy is worth it only
if, for an OBSERVABLE feature, the cross-validated gain's 95% interval is above 0. hidden_share is
reported as the bound for a perfect occlusion estimate, not as a basis for the decision.

Refuses full-knowledge records (no 'percept' or no camera META) and records of another environment
revision (provenance, R59) unless --cross-version (e.g. a code smoke test on env-v5 records, never
quoted).

    python3 -m orange_rl.switching_analysis <eval_curves_*perception*.json> [--tau 30] [--reps 50]
        [--exclude random] [--out <json>]
"""
import argparse
import json
import os
import sys

import numpy as np

from orange_rl import throughput as TP
from orange_rl import provenance as _prov

FEATURES = ('hidden_share', 'detected', 'leaves', 'leaves_per_det')
OBSERVABLE = ('detected', 'leaves', 'leaves_per_det')


def feature(c, name):
    p = c.get('percept') or {}
    n, d, lv = float(p.get('n_fruit', c.get('n_spawn', 0)) or 0), float(p.get('detected_at_start', 0)), float(p.get('leaves', 0))
    if name == 'hidden_share':
        return 1.0 - d / n if n > 0 else np.nan
    if name == 'detected':
        return d
    if name == 'leaves':
        return lv
    if name == 'leaves_per_det':
        return lv / max(d, 1.0)
    raise ValueError(name)


def load_camera_curves(path, cross_version=False):
    """{rule: records} of a CAMERA run; refuses full-knowledge records and other revisions."""
    d = json.load(open(path))
    curves, meta = d.get('curves', {}), d.get('meta') or {}
    if not curves:
        raise SystemExit(f'[switching] no records in {path}')
    full = [a for a, cv in curves.items() if not all('percept' in c for c in cv)]
    camera_meta = bool(meta.get('contact_rule') or meta.get('camera_mount') or 'perception' in os.path.basename(path))
    if full or not camera_meta:
        raise SystemExit(f'[switching] {os.path.basename(path)} is not a camera-knowledge run '
                         f'(arms without camera records: {full or "-"}; camera META: {camera_meta}). '
                         f'This analysis is for camera knowledge only (user decision 2026-11-13; '
                         f'full knowledge: ledger R74).')
    why = _prov.mismatch(meta.get('env_revision'))
    if why and not cross_version:
        raise SystemExit(f'[switching] {os.path.basename(path)}: {why}. Refused so environments are '
                         f'not mixed; --cross-version only for a code smoke test (never quoted).')
    return curves, why


def policy_arrays(curves, rules, leave_rules, stow, tau, select_idx=None):
    """{(rule, leave): (P, S)} per-tree picks and seconds at tau. Dwell caps (cap_nominal) are chosen
    on select_idx (the training trees) only."""
    out = {}
    for r in rules:
        cv = curves[r]
        for lr in leave_rules:
            if lr == 'no_fresh' and not TP.has_decisions(cv):
                continue
            if lr == 'cap_nominal':
                cands, P, S, _ = TP.cap_table(cv, stow)
                ix = select_idx if select_idx is not None else np.arange(len(cv))
                k = int(np.nanargmax(TP._fph(P, S, float(tau), ix)))
                out[(r, lr)] = (P[k], S[k])
            elif lr in getattr(TP, 'PARAM_FREE_RULES', ()):
                P, S, _ = TP.Arm(cv, lr, stow).at(tau)
                out[(r, lr)] = (P, S)
            else:
                P, S, _, _ = TP.per_tree(cv, lr, stow=stow)
                out[(r, lr)] = (P, S)
    return out


def rate(P, S, tau, idx):
    idx = np.asarray(idx)
    return 3600.0 * P[idx].sum() / (S[idx] + tau).sum() if len(idx) else np.nan


def best_policy(pol, tau, idx):
    return max(pol, key=lambda k: rate(pol[k][0], pol[k][1], tau, idx))


def analyse(curves, tau=30.0, reps=50, k_folds=5, exclude=('random',), seed=0):
    rules = [r for r in curves if r not in set(exclude)]
    n = len(curves[rules[0]])
    assert all(len(curves[r]) == n for r in rules), 'every rule must have the same trees'
    stow = TP.fit_stow([c for r in rules for c in curves[r]])
    leave_rules = [lr for lr in TP.RULES if lr not in ('best_cap', 'oracle')]
    pol_all = policy_arrays(curves, rules, leave_rules, stow, tau)
    all_idx = np.arange(n)
    best = best_policy(pol_all, tau, all_idx)
    single = rate(*pol_all[best], tau, all_idx)
    per_tree = {k: 3600.0 * v[0] / (v[1] + tau) for k, v in pol_all.items()}
    hind = [max(per_tree, key=lambda k: per_tree[k][i]) for i in range(n)]
    Ph = np.array([pol_all[hind[i]][0][i] for i in range(n)]); Sh = np.array([pol_all[hind[i]][1][i] for i in range(n)])
    res = dict(tau=tau, n_trees=n, policies=[f'{a}+{b}' for a, b in pol_all], best_single=f'{best[0]}+{best[1]}',
               best_single_fph=single, hindsight_fph=rate(Ph, Sh, tau, all_idx), features={})
    ref = curves[rules[0]]
    rng = np.random.default_rng(seed)
    for fname in FEATURES:
        x = np.array([feature(c, fname) for c in ref], dtype=float)
        if not np.isfinite(x).all() or np.ptp(x) == 0:
            res['features'][fname] = dict(skipped='feature missing or constant')
            continue
        gains, los, his = [], [], []
        for _ in range(reps):
            folds = np.array_split(rng.permutation(n), k_folds)
            sw_P, sw_S, si_P, si_S = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
            for f in folds:
                tr = np.setdiff1d(all_idx, f)
                pol = policy_arrays(curves, rules, leave_rules, stow, tau, select_idx=tr)
                thr = np.median(x[tr])
                b_single = best_policy(pol, tau, tr)
                for side in (x <= thr, x > thr):
                    tr_side = tr[side[tr]]
                    b = best_policy(pol, tau, tr_side if len(tr_side) else tr)
                    for i in f[side[f]]:
                        sw_P[i], sw_S[i] = pol[b][0][i], pol[b][1][i]
                for i in f:
                    si_P[i], si_S[i] = pol[b_single][0][i], pol[b_single][1][i]
            g = rate(sw_P, sw_S, tau, all_idx) - rate(si_P, si_S, tau, all_idx)
            bs = []
            for _b in range(400):
                ix = rng.integers(0, n, n)
                bs.append(rate(sw_P, sw_S, tau, ix) - rate(si_P, si_S, tau, ix))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            gains.append(g); los.append(lo); his.append(hi)
        thr = np.median(x)
        groups = {}
        for name, side in (('low', x <= thr), ('high', x > thr)):
            idx = all_idx[side]
            rk = sorted(pol_all, key=lambda k: -rate(pol_all[k][0], pol_all[k][1], tau, idx))
            groups[name] = dict(n=int(len(idx)), threshold=float(thr),
                                top=[(f'{a}+{b}', float(rate(pol_all[(a, b)][0], pol_all[(a, b)][1], tau, idx))) for a, b in rk[:3]])
        res['features'][fname] = dict(observable=fname in OBSERVABLE, gain_mean=float(np.mean(gains)),
                                      ci_lo_median=float(np.median(los)), ci_hi_median=float(np.median(his)),
                                      groups=groups)
    obs_ok = [f for f, v in res['features'].items()
              if v.get('observable') and v.get('ci_lo_median', -1) > 0]
    res['pre_set_rule'] = ('WORTH BUILDING: observable feature(s) ' + ', '.join(obs_ok) + ' give a cross-validated gain above 0'
                           if obs_ok else 'NOT WORTH BUILDING: no observable first-look feature gives a cross-validated gain above 0')
    return res


def report(res, label=''):
    print(f"\n===== ADAPTIVE POLICY BY FIRST-LOOK DIFFICULTY [camera] {label} (tau {res['tau']:.0f} s, {res['n_trees']} trees, "
          f"{len(res['policies'])} policies = order rule x leaving rule) =====")
    print(f"  best single policy {res['best_single']}: {res['best_single_fph']:.1f} fruit/h; "
          f"hindsight best per tree: {res['hindsight_fph']:.1f} (upper bound, inflated by noise, R74)")
    for f, v in res['features'].items():
        if 'skipped' in v:
            print(f'  {f:>15}: skipped ({v["skipped"]})'); continue
        g = v['groups']
        print(f"  {f:>15} ({'observable' if v['observable'] else 'perfect-estimate bound'}): cross-validated gain "
              f"{v['gain_mean']:+.1f} fruit/h (95% {v['ci_lo_median']:+.1f} to {v['ci_hi_median']:+.1f}); "
              f"best on low {g['low']['top'][0][0]} vs high {g['high']['top'][0][0]} (split at {g['low']['threshold']:.2f})")
    print(f"  PRE-SET RULE: {res['pre_set_rule']}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('curves')
    ap.add_argument('--tau', type=float, default=30.0)
    ap.add_argument('--reps', type=int, default=50)
    ap.add_argument('--exclude', default='random')
    ap.add_argument('--out')
    ap.add_argument('--cross-version', action='store_true')
    a = ap.parse_args(argv)
    curves, why = load_camera_curves(a.curves, a.cross_version)
    res = analyse(curves, a.tau, a.reps, exclude=tuple(x for x in a.exclude.split(',') if x))
    res['source'], res['cross_version'] = os.path.abspath(a.curves), why
    report(res, '(CROSS-VERSION SMOKE, not a result)' if why else '')
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.curves)), 'switching_analysis.json')
    json.dump(res, open(out, 'w'), indent=1, default=str)
    print(f'-> {out}')
    return res


if __name__ == '__main__':
    main()
