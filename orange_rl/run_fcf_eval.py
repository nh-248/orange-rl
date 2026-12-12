#!/usr/bin/env python3
"""run_fcf_eval.py -- the COUNTERFACTUAL FORECAST TEST F-CF (user's idea 2026-12-09, "running different tests on the
same tree"; agreed as a DESCRIPTIVE check beside the Q10 gate; agri-ws-17, 2026-12-11).

In simulation the same moment can be repeated: env.reset(seed) rebuilds the identical tree, camera view and arm start.
At decision --at-decision D of each tree (1 = the first; D > 1: reset, then D-1 nearest-first decisions, the prefix)
every fruit the order level could choose is attempted from that state, one reset (+ prefix) per candidate, with the
executing pose level: the C1 selector (R150) or --pose-rule shortest (the ablation). Each attempt's realized gain
r = picked - contact cost - rho * dt is logged beside its forecasts (live = the selector's own value, a_best, a_rule,
(b) n_legal / shortest travel), computed at that state (order_c1_env rows, log v2), and nearest-first's choice there.
IK is stochastic (2026-12-11): an attempt is ONE draw, so every --repeat-every-th tree (default 2) is attempted twice
(the repeat ceiling). Each replayed state is compared with the first (the same prefix actions and the state
signature); an attempt from a different state is flagged and left out of the scores; attempt variation is expected.

  --determinism K   the determinism smoke instead: on K trees, nearest-first for 3 decisions, twice from reset;
                    the state signatures after each decision are compared (later decisions only if they agree).
  --score FILE      scores a finished run (no simulator): within-decision ranking accuracy (pairs of candidates of the
                    same tree whose mean realized gains differ), top-1 (the highest-forecast candidate had the highest
                    gain; chance = mean 1/n), regret (best candidate's gain - the forecast's top pick's), the same for
                    nearest-first's pick, and the repeat ceiling (rep 0 vs rep 1 ranking). 95% bootstrap over trees.
Same flags as run_order_contact_eval.py (--perception [--direct] [--pose-rule shortest] --low-level <C1 END>
--forecast live --trees N [--at-decision D] [--repeat-every 2]). Output: <its results folder>/fcf_d<D>.json (resumes)."""
import json
import os
import sys

import numpy as np

SCORE = sys.argv[sys.argv.index('--score') + 1] if '--score' in sys.argv else None


def signature(u):
    """The decision state: arm joints, the known fruit (position, picked). NOT the planning-scene version, which is a
    session counter (the first determinism smoke, 2026-12-11, compared it and failed every tree)."""
    q = [float(v) for v in np.asarray(u._joint_positions, float)]
    fruit = sorted([[float(x) for x in np.asarray(o["pos"], float)] + [float(bool(o.get("picked")))]
                    for o in u.oranges if not o.get("unknown")])
    return [q, fruit]


JOINT_TOL, POS_TOL = 0.01, 0.002          # rad, m (the arm settles with small physical jitter)


def state_diff(a, b):
    """(same, max joint diff rad, max fruit position diff m, same known-fruit count and picked flags)."""
    qa, qb = np.asarray(a[0]), np.asarray(b[0])
    dq = float(np.max(np.abs(qa - qb))) if qa.shape == qb.shape else float('inf')
    fa, fb = np.asarray(a[1]).reshape(-1, 4), np.asarray(b[1]).reshape(-1, 4)
    same_set = fa.shape == fb.shape and bool(np.all(fa[:, 3] == fb[:, 3])) if fa.shape == fb.shape else False
    dp = float(np.max(np.abs(fa[:, :3] - fb[:, :3]))) if same_set and len(fa) else (0.0 if same_set else float('inf'))
    return bool(same_set and dq <= JOINT_TOL and dp <= POS_TOL), dq, dp, same_set


def run():
    if '--forecast' not in sys.argv:
        sys.argv += ['--forecast', 'live']
    from orange_rl import run_order_contact_eval as ROE
    from orange_rl import forecast_check as FC
    EV = ROE.install()
    import orange_rl.run_hier_experiments as RH
    det = int(sys.argv[sys.argv.index('--determinism') + 1]) if '--determinism' in sys.argv else 0
    rep_every = int(sys.argv[sys.argv.index('--repeat-every') + 1]) if '--repeat-every' in sys.argv else 2
    at = int(sys.argv[sys.argv.index('--at-decision') + 1]) if '--at-decision' in sys.argv else 1
    import rclpy
    if not rclpy.ok():
        rclpy.init()
    ll = RH.load_low_level(RH.LOW_LEVEL_CKPT)
    env = RH.make_env(0, ll)
    u = env.unwrapped
    from orange_rl.pose_rules import make_pose_rule
    if EV.POSE_RULE == 'shortest':                        # the ablation
        u._pose_rule, _ = make_pose_rule('shortest', env, topology=EV.CONDITION)
        u._pose_rule_name = 'shortest'
    elif EV.POSE_RULE == 'learned':                       # R150: the C1 selector executes
        u._pose_rule, u._pose_rule_name = None, None
    else:
        raise SystemExit('F-CF runs with the C1 selector executing (R150) or --pose-rule shortest (the ablation)')
    u.TIME_BUDGET = None
    u.CENSUS_CACHE = os.path.join(RH.OUT_DIR, f'census_cache_eval{EV._V}{EV._CENSUS_TAG}.json')   # same census
    rho, src = FC.selector_rho(dict(low_level=RH.LOW_LEVEL_CKPT))
    os.makedirs(EV.RUN_DIR, exist_ok=True)
    path = os.path.join(EV.RUN_DIR, 'fcf_determinism.json' if det else f'fcf_d{at}.json')
    have = json.load(open(path)) if os.path.exists(path) else dict(meta=dict(EV.META, rho_fruit_per_h=rho,
                                                                                 rho_from=src), trees=[])
    done = {t['seed'] for t in have['trees']}
    seeds = [RH.EVAL_SEED_BASE + k for k in range(det or EV.N_TREES)]
    for k, s in enumerate(seeds):
        if s in done:
            continue
        if det:                                           # determinism smoke: 3 nearest-first decisions, twice
            runs = []
            for _ in range(2):
                env.reset(seed=s)
                sig = [signature(u)]
                for _d in range(3):
                    m = u.action_masks()
                    if not np.any(m[:u.N_MAX_FRUIT]):
                        break
                    env.step(RH._nearest_first(env, m))
                    sig.append(signature(u))
                runs.append(sig)
            diffs = [state_diff(a, b) for a, b in zip(*runs)]
            same = [d[0] for d in diffs]
            have['trees'].append(dict(seed=s, same_after_decision=same, n=[len(r) for r in runs],
                                      max_joint_diff=[d[1] for d in diffs], max_pos_diff=[d[2] for d in diffs],
                                      same_fruit_set=[d[3] for d in diffs]))
            print(f'[F-CF determinism] tree {s}: same state after reset / decisions 1-3: {same}; max joint diff '
                  f'{[round(d[1], 4) for d in diffs]} rad, max fruit diff {[round(d[2], 4) for d in diffs]} m, '
                  f'same known fruit / picked {[d[3] for d in diffs]}', flush=True)
        else:
            def to_decision():
                """Reset, then nearest-first for at-1 decisions (the prefix); returns its actions."""
                env.reset(seed=s)
                acts = []
                for _d in range(at - 1):
                    m = np.asarray(u.action_masks(), bool)
                    if not m[:u.N_MAX_FRUIT].any():
                        return None
                    a = int(RH._nearest_first(env, m))
                    _o, _r, te, tr, _i = env.step(a)
                    acts.append(a)
                    if te or tr:
                        return None
                return acts
            prefix = to_decision()
            if prefix is None:
                have['trees'].append(dict(seed=s, at_decision=at, skipped='tree over before the decision'))
                continue
            sig0 = signature(u)
            mask = np.asarray(u.action_masks(), bool)
            cands = [int(i) for i in np.flatnonzero(mask[:u.N_MAX_FRUIT])]
            rows = u._fc_rows(u._fc_shown())
            nearest = int(RH._nearest_first(env, mask)) if cands else None
            rec = dict(seed=s, at_decision=at, prefix=prefix, candidates=cands, nearest=nearest,
                       rows={str(i): [None if (isinstance(x, float) and not np.isfinite(x)) else x for x in rows[i]]
                             for i in cands if i in rows}, attempts=[])
            reps = 2 if (k % rep_every == 0) else 1
            for rep in range(reps):
                for c in cands:
                    tries = 0
                    while True:                           # the prefix is itself stochastic (IK): rejection sampling,
                        tries += 1                        # up to 3 tries until the state matches (agri-ws-54)
                        p2 = to_decision()
                        same = p2 == prefix and state_diff(signature(u), sig0)[0]
                        if same or tries >= (3 if at > 1 else 1):
                            break
                    if not np.asarray(u.action_masks(), bool)[c]:
                        rec['attempts'].append(dict(fruit=c, rep=rep, same_state=same, legal=False, tries=tries))
                        continue
                    _o, _r, _t, _tr, info = env.step(c)
                    prims = getattr(u, '_option_primitives', None) or []
                    rec['attempts'].append(dict(fruit=c, rep=rep, same_state=same, legal=True, tries=tries,
                                                outcome=info.get('outcome'), picked=int(info.get('outcome') == 'picked'),
                                                contact_cost=float(info.get('contact_cost', 0.0)),
                                                dt=float(info.get('dt', 0.0)),
                                                first_pose=(int(prims[0]['ll_action']) if prims else None)))
            have['trees'].append(rec)
            print(f'[F-CF] tree {s}: {len(cands)} candidates x {reps}; attempts '
                  f'{sum(1 for a in rec["attempts"] if a.get("legal"))}, same state '
                  f'{sum(1 for a in rec["attempts"] if a.get("same_state"))}/{len(rec["attempts"])}', flush=True)
        with open(path + '.tmp', 'w') as fh:
            json.dump(have, fh, default=float)
        os.replace(path + '.tmp', path)
    print(f'F-CF saved to {path}', flush=True)
    env.close()


def score(path, n_boot=20000):
    D = json.load(open(path))
    rho_s = float(D['meta']['rho_fruit_per_h']) / 3600.0
    versions = ('a_live', 'a_best', 'a_rule', 'b_legal', 'b_short')
    trees = []
    for t in D['trees']:
        att = [a for a in t['attempts'] if a.get('legal') and a.get('same_state')]
        gains = {}
        for a in att:
            gains.setdefault((a['fruit'], a['rep']), a['picked'] - a['contact_cost'] - rho_s * a['dt'])
        fr = sorted({f for f, _ in gains})
        if len(fr) < 2:
            continue
        mean = {f: np.mean([g for (ff, _), g in gains.items() if ff == f]) for f in fr}
        rows = t['rows']
        fc = {v: {} for v in versions}
        for f in fr:
            r = rows.get(str(f))
            if r is None:
                continue
            fc['a_best'][f], fc['a_rule'][f], fc['b_legal'][f] = r[0], r[1], float(r[2])
            fc['b_short'][f] = None if r[3] is None else -float(r[3])
            fc['a_live'][f] = r[5] if len(r) > 5 else None          # log v2: the selector's live value (R150)
        rep1 = {f: g for (f, rp), g in gains.items() if rp == 1}
        rep0 = {f: g for (f, rp), g in gains.items() if rp == 0}
        trees.append(dict(fr=fr, mean=mean, fc=fc, nearest=t.get('nearest'), rep0=rep0, rep1=rep1))

    def conc(xs, ys, keys):
        c = p = 0.0
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                i, j = keys[a], keys[b]
                if ys[i] == ys[j] or xs.get(i) is None or xs.get(j) is None:
                    continue
                p += 1
                c += 0.5 if xs[i] == xs[j] else float((xs[i] > xs[j]) == (ys[i] > ys[j]))
        return c, p

    def per_tree(t, v):
        keys = [f for f in t['fr'] if t['fc'][v].get(f) is not None]
        c, p = conc(t['fc'][v], t['mean'], keys)
        if not keys:
            return c, p, 0.0, 0.0, 0.0, 0.0
        best_r = max(t['mean'][f] for f in t['fr'])
        top = max(keys, key=lambda f: t['fc'][v][f])
        top1 = float(t['mean'][top] == best_r)
        return c, p, top1, 1.0 / len(t['fr']), best_r - t['mean'][top], 1.0

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(trees), (n_boot, len(trees))) if trees else None
    print(f'== F-CF score: {path}\n   {len(trees)} trees with >= 2 same-state candidates; rho {D["meta"]["rho_fruit_per_h"]:.1f} fruit/h')

    def report(name, M):
        M = np.asarray(M, float)
        def stat(m):
            c, p, top1, chance, reg, n = m.sum(axis=0)
            return np.array([c / p if p else np.nan, top1 / n, chance / n, reg / n])
        pt = stat(M)
        b = np.array([stat(M[i]) for i in idx])
        lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
        print(f'  {name:9s} ranking {100 * pt[0]:5.1f}% ({100 * lo[0]:.1f} to {100 * hi[0]:.1f}) | top-1 {100 * pt[1]:5.1f}% '
              f'(chance {100 * pt[2]:.1f}%) | regret {pt[3]:.3f} fruit ({lo[3]:.3f} to {hi[3]:.3f})')
        return pt
    out = {v: report(v, [per_tree(t, v) for t in trees]) for v in versions}
    near = []
    for t in trees:
        if t['nearest'] in t['mean']:
            best_r = max(t['mean'].values())
            near.append((0.0, 0.0, float(t['mean'][t['nearest']] == best_r), 1.0 / len(t['fr']),
                         best_r - t['mean'][t['nearest']], 1.0))
        else:
            near.append((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    out['nearest'] = report('nearest', near)
    rp = [conc(t['rep0'], t['rep1'], [f for f in t['rep0'] if f in t['rep1']]) + (0.0, 0.0, 0.0, 0.0)
          for t in trees if t['rep1']]
    if rp:
        idx_keep = idx
        idx = rng.integers(0, len(rp), (n_boot, len(rp)))
        print('  repeat ceiling (rep 0 vs rep 1 realized gains, same candidates):')
        out['repeat'] = report('repeat', [list(x[:2]) + [0.0, 0.0, 0.0, 1.0] for x in rp])
        idx = idx_keep
    return out


if __name__ == '__main__':
    if SCORE:
        score(SCORE)
    else:
        from orange_rl.run_contact_eval import _check_installed_package
        _check_installed_package()
        run()
