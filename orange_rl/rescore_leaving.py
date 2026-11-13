#!/usr/bin/env python3
"""
rescore_leaving.py -- every leaving rule, read off an evaluation's saved records (2026-11-13, user:
add "leave when slower than the orchard rate" and re-score V1/V2, "analysing from all angles").

For each order rule of the run: until done, cap_nominal (dwell cap chosen once at tau 30 s), no_fresh,
slower (giving-up time 3600/rho, rho = the rule's own until-done rate; sensitivity m = 0.5-3), and the
oracle bound. Reported at tau 30 s: fruit/h (ratio of sums), reachable clearance, the giving-up time,
the paired difference against until done with a 95% bootstrap over trees, how many trees were left
early; and for nearest-first and the best rule the slower - until-done difference over tau 0-180 s.
Nothing is re-run. Works for full-knowledge and camera runs (the knowledge level is printed).

    python3 -m orange_rl.rescore_leaving <eval_curves_*.json> [--out <json>]
"""
import argparse
import json
import os

import numpy as np

from orange_rl import throughput as TP
from orange_rl import provenance as _prov

TAU = 30.0


def left_early(arm, tau):
    """Trees on which the rule left before until done."""
    P, S, _ = arm.at(tau)
    return int(np.sum(S < np.array([float(c['ep_time']) for c in arm.curves]) - 1e-6))


def rescore(curves, n_boot=2000):
    stow = TP.fit_stow([c for cv in curves.values() for c in cv])
    out = {}
    for rule, cv in curves.items():
        if not TP.has_decisions(cv):
            continue
        ud = TP.Arm(cv, 'until_done', stow)
        rows = {}
        names = ['until_done', 'cap_nominal', 'no_fresh'] + \
                ['slower' if m == 1.0 else f'slower_x{m:g}' for m in TP.SLOWER_MULTS] + ['oracle']
        for lr in names:
            a = ud if lr == 'until_done' else TP.Arm(cv, lr, stow)
            f, c, T = a.curve([TAU])
            row = dict(fph=float(f[0]), clearance=float(c[0]), T=None if T is None else float(T[0]),
                       left_early=left_early(a, TAU) if lr != 'until_done' else 0)
            if lr != 'until_done':
                d, lo, hi = TP.paired_bootstrap(a, ud, [TAU], n=n_boot)
                row.update(d=float(d[0]), lo=float(lo[0]), hi=float(hi[0]))
            rows[lr] = row
        out[rule] = rows
    return out, stow


def sweep(curves, rule, stow, n=500):
    a = TP.Arm(curves[rule], 'slower', stow)
    d, lo, hi = TP.paired_bootstrap(a, TP.Arm(curves[rule], 'until_done', stow), TP.TAU_SWEEP, n=n)
    return dict(tau=TP.TAU_SWEEP.tolist(), d=d.tolist(), lo=lo.tolist(), hi=hi.tolist(),
                text=TP.describe(f'{rule} slower', 'until done', TP.TAU_SWEEP, d, lo, hi))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('curves')
    ap.add_argument('--out')
    ap.add_argument('--cross-version', action='store_true')
    a = ap.parse_args(argv)
    d = json.load(open(a.curves))
    meta, curves = d.get('meta') or {}, d['curves']
    why = _prov.mismatch(meta.get('env_revision'))
    if why and not a.cross_version:
        raise SystemExit(f'[rescore] {why}; --cross-version to read it anyway')
    camera = all('percept' in c for cv in curves.values() for c in cv)
    knowledge = '[camera]' if camera else '[full knowledge]'
    cycle = '[direct]' if meta.get('topology') == 'direct' or 'direct' in os.path.basename(a.curves) else '[basket]'
    res, stow = rescore(curves)
    print(f'\n===== LEAVING RULES re-scored from the records: {cycle} {knowledge} {os.path.basename(a.curves)}, '
          f'tau {TAU:.0f} s, paired vs until done (95% bootstrap over trees) =====')
    for rule, rows in res.items():
        print(f'  {rule}:')
        for lr, r in rows.items():
            extra = '' if lr == 'until_done' else f"  {r['d']:+6.1f} ({r['lo']:+.1f} to {r['hi']:+.1f}), left early on {r['left_early']} trees"
            T = '' if r['T'] is None or not np.isfinite(r['T']) else (f"  G {r['T']:.0f} s" if lr.startswith('slower') else f"  T* {r['T']:.0f} s")
            print(f"    {lr:>12}: {r['fph']:6.1f} fruit/h, clearance {100 * r['clearance']:4.1f}%{T}{extra}")
    best = max(res, key=lambda k: res[k]['cap_nominal']['fph'])
    sweeps = {r: sweep(curves, r, stow) for r in dict.fromkeys(['nearest', best]) if r in res}
    for r, s in sweeps.items():
        print(f'  over tau 0-180 s: {s["text"]}')
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.curves)), 'leaving_rescore.json')
    json.dump(dict(source=os.path.abspath(a.curves), cycle=cycle, knowledge=knowledge, tau=TAU,
                   env_revision=meta.get('env_revision'), rules=res, sweeps=sweeps), open(out, 'w'), indent=1)
    print(f'-> {out}')


if __name__ == '__main__':
    main()
