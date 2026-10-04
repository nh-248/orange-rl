#!/usr/bin/env python3
"""
run_hier_eval_only.py

Evaluate trained hierarchical sequencers against the heuristic baselines on the
SAME fixed held-out trees (decoupled from training so the two never share one
Gazebo churn budget). Baselines are seed-independent and run once: nearest-first,
lambda-occlusion, keystone-first (frees the most fruit-blocked fruit). Learned runs
per seed. Models must match the CURRENT obs layout (289-dim, SetDQNPolicy) -- the
v1-v3 models do not.

Reports clearance per REACHABLE fruit (headline), per TOTAL fruit, front-180,
unlocked picks (once fruit-blocked, then picked), retry picks, options/episode,
modelled time per episode, picks per minute, and what options were spent on.

Run (Gazebo + MoveIt up):
  python3 run_hier_eval_only.py
"""
import os
import json
import numpy as np
import rclpy
import statistics as st

from orange_rl.masked_dqn import SequencerDDQN
from orange_rl.run_hier_experiments import (
    evaluate, _masked_greedy, _nearest_first, _lambda_heuristic, _keystone_first,
    make_env, load_low_level, LOW_LEVEL_CKPT, EVAL_EPISODES, LAMBDA_EVAL, OUT_DIR,
    SEEDS, MODEL_PREFIX, SMOKE, TIME_BUDGET_S, BUDGET_TARGET,
    clearance_at, calibrate_budget,
)
# NOTE: run with --smoke to evaluate the smoke model on 3 episodes per arm (the
# imported run_hier_experiments reads --smoke from sys.argv too).


def _show(tag, r):
    print(f"  {tag:>10}: per-reachable {100*r['reachable_clearance']:.1f}%  "
          f"per-total {100*r['clearance']:.1f}%  "
          f"front-180 {100*r['front_clearance']:.1f}%  "
          f"unlocked {r['unlocked_picks_mean']:.2f}  retry {r['retry_picks_mean']:.2f}  "
          f"options/ep {r['option_len_mean']:.2f}  "
          f"time/ep {r.get('ep_time_mean', 0.0):.0f}s  "
          f"picks/min {r.get('picks_per_min', 0.0):.2f}")
    print(f"  {'':>10}  time to reach X% of reachable (mean over the episodes that got there "
          f"| share that got there): " + "  ".join(
              f"{x}%: {r[f't{x}_mean']:.0f} s | {100 * r[f'reached{x}_frac']:.0f}%"
              for x in (50, 80, 90)))
    of = r.get('outcome_frac')
    if of:
        print(f"  {'':>10}  options spent on: " +
              "  ".join(f"{k} {100 * v:.0f}%" for k, v in of.items()))


def main():
    if not rclpy.ok():
        rclpy.init()
    ll_model = load_low_level(LOW_LEVEL_CKPT)
    # ONE env for everything: evaluate() resets on FIXED eval seeds (EVAL_SEED_BASE),
    # so the make_env seed is irrelevant -- all arms see the same held-out trees.
    env = make_env(0, ll_model)
    # evaluate WITHOUT a time budget so every arm's full clearance-over-time curve is
    # recorded; clearance within any budget T is then read off the curves
    env.unwrapped.TIME_BUDGET = None

    # ---- baselines: SEED-INDEPENDENT (same frozen low level, same trees) -> eval ONCE ----
    print('\n===== BASELINES (evaluated once; seed-independent) =====')
    base = {}
    base['nearest'] = evaluate(env, EVAL_EPISODES, lambda e, o, m: _nearest_first(e, m))
    _show('nearest', base['nearest'])
    for lam in LAMBDA_EVAL:
        base[f'lam{lam}'] = evaluate(
            env, EVAL_EPISODES, lambda e, o, m, _l=lam: _lambda_heuristic(e, m, _l))
        _show(f'lam{lam}', base[f'lam{lam}'])
    base['keystone'] = evaluate(env, EVAL_EPISODES, lambda e, o, m: _keystone_first(e, m))
    _show('keystone', base['keystone'])

    # ---- TIME-BUDGET CALIBRATION from the heuristics' curves ----
    heur = {arm: r['curves'] for arm, r in base.items()}
    cal = {t: calibrate_budget(heur, t) for t in (0.75, BUDGET_TARGET, 0.85)}
    fmt = lambda v: 'never reached' if v is None else f'{v:.0f} s'
    print('\n===== TIME-BUDGET CALIBRATION (best heuristic, per-reachable clearance) =====')
    for t, v in cal.items():
        print(f'  best heuristic reaches {100 * t:.0f}% of reachable by: {fmt(v)}')
    T = TIME_BUDGET_S if TIME_BUDGET_S is not None else cal[BUDGET_TARGET]
    src = 'TIME_BUDGET_S (configured)' if TIME_BUDGET_S is not None else 'calibrated now'
    print(f'  budget used for the comparison below: {fmt(T)} [{src}]')
    if TIME_BUDGET_S is None and T is not None:
        print(f'  -> to train with this budget, set TIME_BUDGET_S = {T:.0f} in run_hier_experiments.py')
    if SMOKE:
        print('  (smoke: 3 episodes per arm -- calibration NOT meaningful, plumbing check only)')

    # ---- learned: PER SEED (each seed is a different trained sequencer) ----
    learned = {'clearance': [], 'front': [], 'reachable': [], 'unlock': [], 'opt': [],
               'ppm': [], 't80': [], 'clearT': []}
    learned_curves = {}
    for seed in SEEDS:
        ckpt = os.path.join(OUT_DIR, f'{MODEL_PREFIX}_seed{seed}.zip')
        if not os.path.exists(ckpt):
            print(f'[skip] no model for seed {seed}: {ckpt}')
            continue
        model = SequencerDDQN.load(ckpt, device='auto')
        if model.observation_space.shape != env.observation_space.shape:
            # e.g. the v1-v3 models (180-dim obs) vs the current 289-dim layout
            print(f'[skip] {ckpt}: trained on obs {model.observation_space.shape}, env is '
                  f'{env.observation_space.shape} (obsolete model)')
            continue
        r = evaluate(env, EVAL_EPISODES, lambda e, o, m: _masked_greedy(model, o, m))
        print(f'\n===== LEARNED seed={seed} =====')
        _show(f'learned{seed}', r)
        learned['clearance'].append(r['clearance']); learned['front'].append(r['front_clearance'])
        learned['reachable'].append(r['reachable_clearance']); learned['unlock'].append(r['unlocked_picks_mean'])
        learned['opt'].append(r['option_len_mean'])
        learned['ppm'].append(r['picks_per_min']); learned['t80'].append(r['t80_mean'])
        learned['clearT'].append(clearance_at(r['curves'], T) if T is not None else np.nan)
        learned_curves[f'learned{seed}'] = r['curves']
    env.close()

    cT = lambda r: (clearance_at(r['curves'], T) if T is not None else np.nan)
    hdr_T = f"CLEAR@{T:.0f}s" if T is not None else "CLEAR@T"
    print('\n============================= SUMMARY (learned = mean +/- std over seeds) =============================')
    print(f"{'ARM':>10} {hdr_T:>14} {'PER-REACHABLE':>15} {'PER-TOTAL':>11} {'FRONT-180':>10} "
          f"{'picks/min':>10} {'t80 (s)':>8} {'unlock':>7} {'opts/ep':>8}")
    if learned['clearance']:
        f = lambda k, s=100: f"{s*st.mean(learned[k]):5.1f}+/-{s*st.pstdev(learned[k]):.1f}"
        print(f"{'learned':>10} {f('clearT'):>14} {f('reachable'):>15} {100*st.mean(learned['clearance']):>10.1f}% "
              f"{100*st.mean(learned['front']):>9.1f}% {f('ppm', 1):>10} {st.mean(learned['t80']):>8.0f} "
              f"{st.mean(learned['unlock']):>7.2f} {st.mean(learned['opt']):>8.2f}")
    for arm, r in base.items():
        print(f"{arm:>10} {100*cT(r):>13.1f}% {100*r['reachable_clearance']:>14.1f}% "
              f"{100*r['clearance']:>10.1f}% {100*r['front_clearance']:>9.1f}% "
              f"{r['picks_per_min']:>10.2f} {r['t80_mean']:>8.0f} {r['unlocked_picks_mean']:>7.2f} "
              f"{r['option_len_mean']:>8.2f}")
    print('========================================================================================================')
    print(f'{hdr_T} (per-reachable clearance within the time budget) is the comparison metric; '
          f'PER-REACHABLE = unlimited time. Compare learned vs EVERY heuristic arm.')

    # save all curves for plotting / re-calibration
    out = os.path.join(OUT_DIR, f"eval_curves{'_smoke' if SMOKE else ''}.json")
    with open(out, 'w') as fh:
        json.dump({'budget_s': T, 'calibration': cal,
                   'curves': {**heur, **learned_curves}}, fh)
    print(f'curves saved to {out}')


if __name__ == '__main__':
    main()
