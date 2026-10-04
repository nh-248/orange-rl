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
import numpy as np
import rclpy
import statistics as st

from orange_rl.masked_dqn import SequencerDDQN
from orange_rl.run_hier_experiments import (
    evaluate, _masked_greedy, _nearest_first, _lambda_heuristic, _keystone_first,
    make_env, load_low_level, LOW_LEVEL_CKPT, EVAL_EPISODES, LAMBDA_EVAL, OUT_DIR,
    SEEDS, MODEL_PREFIX,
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

    # ---- learned: PER SEED (each seed is a different trained sequencer) ----
    learned = {'clearance': [], 'front': [], 'reachable': [], 'unlock': [], 'opt': []}
    for seed in SEEDS:
        ckpt = os.path.join(OUT_DIR, f'{MODEL_PREFIX}_seed{seed}.zip')
        if not os.path.exists(ckpt):
            print(f'[skip] no model for seed {seed}: {ckpt}')
            continue
        model = SequencerDDQN.load(ckpt, device='auto')
        r = evaluate(env, EVAL_EPISODES, lambda e, o, m: _masked_greedy(model, o, m))
        print(f'\n===== LEARNED seed={seed} =====')
        _show(f'learned{seed}', r)
        learned['clearance'].append(r['clearance']); learned['front'].append(r['front_clearance'])
        learned['reachable'].append(r['reachable_clearance']); learned['unlock'].append(r['unlocked_picks_mean'])
        learned['opt'].append(r['option_len_mean'])
    env.close()

    print('\n==================== SUMMARY (learned = mean +/- std over seeds) ====================')
    print(f"{'ARM':>10} {'PER-REACHABLE':>16} {'PER-TOTAL':>16} {'FRONT-180':>16} {'unlock':>8} {'opts/ep':>8}")
    if learned['clearance']:
        f = lambda k: f"{100*st.mean(learned[k]):5.1f}%+/-{100*st.pstdev(learned[k]):.1f}"
        print(f"{'learned':>10} {f('reachable'):>16} {f('clearance'):>16} {f('front'):>16} "
              f"{st.mean(learned['unlock']):>8.2f} {st.mean(learned['opt']):>8.2f}")
    for arm, r in base.items():
        print(f"{arm:>10} {100*r['reachable_clearance']:>15.1f}% {100*r['clearance']:>15.1f}% "
              f"{100*r['front_clearance']:>15.1f}% {r['unlocked_picks_mean']:>8.2f} {r['option_len_mean']:>8.2f}")
    print('====================================================================================')
    print('PER-REACHABLE is the headline (system efficiency); compare learned vs EVERY '
          'heuristic arm, not just nearest.')


if __name__ == '__main__':
    main()
