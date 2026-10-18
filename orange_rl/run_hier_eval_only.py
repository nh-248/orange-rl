#!/usr/bin/env python3
"""
run_hier_eval_only.py

Evaluate trained hierarchical sequencers against the heuristic baselines on the
SAME fixed held-out trees (decoupled from training so the two never share one
Gazebo churn budget). Baselines are seed-independent and run once:
  nearest   nearest fruit to the gripper
  quickest  nearest fruit to the deposit pose (where every attempt starts)
  easiest   most free approaches right now (least occluded), ties nearest
  lam0.5/1  distance minus lambda x distance from wood (occlusion-weighted)
  keystone  frees the most fruit-blocked fruit, ties nearest
  random    a random selectable fruit (FLOOR: no rule; not used for calibration)
Each finished baseline is saved at once (eval_baselines_partial.json) and reused on a
rerun, so a Gazebo wedge loses only the arm in progress; --fresh ignores the saved ones.

  --trees N   number of held-out trees (default 30; reset seeds 9000 .. 9000+N-1). Trees
              already evaluated for an arm are REUSED and only the missing ones are run,
              then pooled. The FINAL learned-versus-rules table uses --trees 90 (decided
              2026-10-13, before any learned result was seen). Pooling is valid only with
              the same code, the same low level and the same time budget for every batch.
Learned runs per seed. Models must match the CURRENT obs layout (SetDQNPolicy).

Reports clearance per REACHABLE fruit (headline), per TOTAL fruit, front-180,
unlocked picks (once fruit-blocked, then picked), retry picks, options/episode,
modelled time per episode, picks per minute, and what options were spent on.

Run (Gazebo + MoveIt up):
  python3 run_hier_eval_only.py
"""
import os
import sys
import json
import numpy as np
import rclpy
import statistics as st

from orange_rl.masked_dqn import SequencerDDQN
from orange_rl.run_hier_experiments import (
    evaluate, aggregate, _masked_greedy, _nearest_first, _lambda_heuristic, _keystone_first,
    _quickest_first, _easiest_first, _random_order,
    make_env, load_low_level, LOW_LEVEL_CKPT, EVAL_EPISODES, LAMBDA_EVAL, OUT_DIR,
    SEEDS, MODEL_PREFIX, SMOKE, TIME_BUDGET_S, BUDGET_TARGET, PERCEPTION,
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
    pc = r.get('percept')
    if pc:
        print(f"  {'':>10}  camera: {100 * pc['detected_at_start_frac']:.0f}% of all fruit detected at "
              f"the start; of the reachable fruit {100 * pc['reach_detected_frac']:.0f}% detected by the "
              f"end, {100 * pc['reach_never_detected_frac']:.0f}% never | per tree: contacts "
              f"{pc['contacts_per_tree']:.2f} (+{pc['carry_contacts_per_tree']:.2f} on the carry), "
              f"misses {pc['misses_per_tree']:.2f}, leaves {pc['leaves_per_tree']:.0f}")


# --perception: everything below runs under partial knowledge (separate result files).
# --models PREFIX: evaluate the sequencers saved as PREFIX_seed<N>.zip instead of the
#   default for this mode (e.g. --perception --models hier_v5 = trained with full knowledge,
#   tested under perception).
_TAG = ('_perception' if PERCEPTION else '') + ('_smoke' if SMOKE else '')
MODELS = sys.argv[sys.argv.index('--models') + 1] if '--models' in sys.argv else MODEL_PREFIX
# --snapshots: also evaluate the training snapshots <MODELS>_snap_seed<N>_step<S>.zip of every
#   finished seed (choose the training length on the validation trees); --snapshot-steps
#   1500,2000 restricts them.
# --also PREFIX[,PREFIX]: add the best and end-of-training models of other finished runs as
#   rows (e.g. --prior --also hier_v5: v6r next to v5); their results are normally reused.
SNAPSHOTS = '--snapshots' in sys.argv
SNAP_STEPS = (set(int(v) for v in sys.argv[sys.argv.index('--snapshot-steps') + 1].split(','))
              if '--snapshot-steps' in sys.argv else None)
ALSO = (sys.argv[sys.argv.index('--also') + 1].split(',') if '--also' in sys.argv else [])


def finished_seeds(prefix):
    """Seeds whose training COMPLETED (a row in results_<prefix>.csv). A seed still in
    training already has a <prefix>_seed<N>.zip (the best model so far, written during
    training) and must not be evaluated as if it were finished."""
    path = os.path.join(OUT_DIR, f'results_{prefix}.csv')
    if not os.path.exists(path):
        return set()
    import csv
    with open(path) as fh:
        return {int(r['seed']) for r in csv.DictReader(fh)}
# EVAL_VERSION 2 (2026-10-18, results ledger R20): start-state rejections are retried in the
# env, so results before and after are not comparable. v2 results go to their own files; the
# v1 files (eval_baselines_partial*.json, eval_curves*.json) stay untouched on disk.
# EVAL_VERSION 3 (2026-10-18 evening): laterals in MoveIt at their true length (R20). v2
# was halted; its partial file is kept as a record of the bug.
EVAL_VERSION = 3
_V = f'_v{EVAL_VERSION}'
PARTIAL = os.path.join(OUT_DIR, f"eval_baselines_partial{_V}{_TAG}.json")
N_TREES = EVAL_EPISODES
if '--trees' in sys.argv and not SMOKE:
    N_TREES = int(sys.argv[sys.argv.index('--trees') + 1])
META = {'low_level': os.path.basename(LOW_LEVEL_CKPT), 'eval_version': EVAL_VERSION}
FLOOR_ARMS = ('random',)          # reported, but never the 'best heuristic' for calibration


def load_partial():
    """Per-tree records of the baseline arms from earlier runs with the SAME low level
    ({arm: [record per tree, in seed order]}); {} otherwise or with --fresh."""
    if '--fresh' in sys.argv or not os.path.exists(PARTIAL):
        return {}
    try:
        d = json.load(open(PARTIAL))
    except Exception:
        return {}
    if any(d.get('meta', {}).get(k) != v for k, v in META.items()):
        return {}
    return {arm: r['curves'] for arm, r in d.get('arms', {}).items()}


def _model_key(ckpt):
    """Results of a learned model are reused only for exactly that file (name + mtime)."""
    return f'model:{os.path.basename(ckpt)}:{int(os.path.getmtime(ckpt))}'


def run_arm(env, name, chooser, have):
    """Evaluate `chooser` on the trees this arm does not have yet (have = its records so
    far, trees 0 .. len(have)-1), pool, and return the summary over the first N_TREES."""
    done = len(have.get(name, []))
    if done < N_TREES:
        if done:
            print(f'  [{name}: reusing trees 0-{done - 1}, running {done}-{N_TREES - 1}]')
        new = evaluate(env, N_TREES - done, chooser, first=done)['curves']
        have[name] = have.get(name, []) + new
        with open(PARTIAL, 'w') as fh:                  # finished arm -> safe on disk
            json.dump({'meta': META, 'arms': {a: aggregate(c) for a, c in have.items()}}, fh)
    return aggregate(have[name][:N_TREES])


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
    # same reachable set and per-pose IK answers for EVERY arm and every later run
    env.unwrapped.CENSUS_CACHE = os.path.join(OUT_DIR, f'census_cache_eval{_V}.json')

    # ---- baselines: SEED-INDEPENDENT (same frozen low level, same trees) -> eval ONCE ----
    print(f'\n===== BASELINES (evaluated once; seed-independent; low level '
          f'{META["low_level"]}, {N_TREES} trees, '
          f'{"PARTIAL KNOWLEDGE (global camera)" if PERCEPTION else "full knowledge"}) =====')
    have = load_partial()
    if have:
        print(f'  [records on disk: ' + ', '.join(f'{a} {len(c)} trees' for a, c in have.items()) + ']')
    base = {}
    rng = np.random.default_rng(12345)
    arms = [('nearest', lambda e, o, m: _nearest_first(e, m)),
            ('quickest', lambda e, o, m: _quickest_first(e, m)),
            ('easiest', lambda e, o, m: _easiest_first(e, m))]
    arms += [(f'lam{lam}', lambda e, o, m, _l=lam: _lambda_heuristic(e, m, _l))
             for lam in LAMBDA_EVAL]
    arms += [('keystone', lambda e, o, m: _keystone_first(e, m)),
             ('random', lambda e, o, m: _random_order(e, m, rng))]
    for name, chooser in arms:
        base[name] = run_arm(env, name, chooser, have)
        _show(name, base[name])

    # ---- TIME-BUDGET CALIBRATION from the heuristics' curves (floor arms excluded) ----
    heur = {arm: r['curves'] for arm, r in base.items()}
    rules = {arm: cv for arm, cv in heur.items() if arm not in FLOOR_ARMS}
    cal = {t: calibrate_budget(rules, t) for t in (0.75, BUDGET_TARGET, 0.85)}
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
    done_seeds = finished_seeds(MODELS)
    learned = {'clearance': [], 'front': [], 'reachable': [], 'unlock': [], 'opt': [],
               'ppm': [], 't80': [], 'clearT': []}
    learned_curves = {}
    for seed in SEEDS:
        if seed not in done_seeds:
            print(f'[skip] seed {seed}: training not finished (no row in results_{MODELS}.csv)')
            continue
        ckpt = os.path.join(OUT_DIR, f'{MODELS}_seed{seed}.zip')
        if not os.path.exists(ckpt):
            print(f'[skip] no model for seed {seed}: {ckpt}')
            continue
        model = SequencerDDQN.load(ckpt, device='auto')
        if model.observation_space.shape != env.observation_space.shape:
            # e.g. the v1-v3 models (180-dim obs) vs the current 289-dim layout
            print(f'[skip] {ckpt}: trained on obs {model.observation_space.shape}, env is '
                  f'{env.observation_space.shape} (obsolete model)')
            continue
        # saved per finished model (keyed by file name + modification time), like the rules
        r = run_arm(env, _model_key(ckpt), lambda e, o, m: _masked_greedy(model, o, m), have)
        print(f'\n===== LEARNED seed={seed} =====')
        _show(f'learned{seed}', r)
        learned['clearance'].append(r['clearance']); learned['front'].append(r['front_clearance'])
        learned['reachable'].append(r['reachable_clearance']); learned['unlock'].append(r['unlocked_picks_mean'])
        learned['opt'].append(r['option_len_mean'])
        learned['ppm'].append(r['picks_per_min']); learned['t80'].append(r['t80_mean'])
        learned['clearT'].append(clearance_at(r['curves'], T) if T is not None else np.nan)
        learned_curves[f'learned{seed}'] = r['curves']
    # ---- end-of-training models (reported as extra rows; not in the learned mean) ----
    finals = {}
    for seed in SEEDS:
        if seed not in done_seeds:
            print(f'[skip] seed {seed}: training not finished (no row in results_{MODELS}.csv)')
            continue
        ckpt = os.path.join(OUT_DIR, f'{MODELS}_final_seed{seed}.zip')
        if not os.path.exists(ckpt):
            continue
        model = SequencerDDQN.load(ckpt, device='auto')
        if model.observation_space.shape != env.observation_space.shape:
            continue
        r = run_arm(env, _model_key(ckpt), lambda e, o, m: _masked_greedy(model, o, m), have)
        print(f'\n===== LEARNED (end of training) seed={seed} =====')
        _show(f'final{seed}', r)
        finals[f'final{seed}'] = r
        learned_curves[f'final{seed}'] = r['curves']
    # ---- training snapshots (--snapshots) and other runs (--also) as extra rows ----
    import glob, re
    extra = []
    if SNAPSHOTS:
        for seed in sorted(done_seeds & set(SEEDS)):
            snaps = []
            for f in glob.glob(os.path.join(OUT_DIR, f'{MODELS}_snap_seed{seed}_step*.zip')):
                step = int(re.search(r'_step(\d+)\.zip$', f).group(1))
                if SNAP_STEPS is None or step in SNAP_STEPS:
                    snaps.append((step, f))
            extra += [(f's{seed}@{step}', f) for step, f in sorted(snaps)]
    for prefix in ALSO:
        for seed in sorted(finished_seeds(prefix) & set(SEEDS)):
            for tag, name in (('best', f'{prefix}_seed{seed}.zip'), ('final', f'{prefix}_final_seed{seed}.zip')):
                f = os.path.join(OUT_DIR, name)
                if os.path.exists(f):
                    extra.append((f'{prefix.replace("hier_", "")}{tag[0]}{seed}', f))
    for arm, ckpt in extra:
        model = SequencerDDQN.load(ckpt, device='auto')
        if model.observation_space.shape != env.observation_space.shape:
            print(f'[skip] {ckpt}: obsolete observation layout')
            continue
        r = run_arm(env, _model_key(ckpt), lambda e, o, m: _masked_greedy(model, o, m), have)
        print(f'\n===== {arm}  ({os.path.basename(ckpt)}) =====')
        _show(arm, r)
        finals[arm] = r
        learned_curves[arm] = r['curves']
    stats = dict(getattr(env.unwrapped, "spawn_stats", {}))
    env.close()
    print(f'\nenv stats this session (trees, fallbacks, layout rejections, carries): {stats}')
    if stats.get('fallbacks'):
        print(f'  WARNING: {stats["fallbacks"]} episode(s) fell back to the flat cluster -- '
              f'those are not trees; check before using these numbers')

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
    for arm, r in {**finals, **base}.items():
        print(f"{arm:>10} {100*cT(r):>13.1f}% {100*r['reachable_clearance']:>14.1f}% "
              f"{100*r['clearance']:>10.1f}% {100*r['front_clearance']:>9.1f}% "
              f"{r['picks_per_min']:>10.2f} {r['t80_mean']:>8.0f} {r['unlocked_picks_mean']:>7.2f} "
              f"{r['option_len_mean']:>8.2f}")
    print('========================================================================================================')
    print(f'{N_TREES} held-out trees (reset seeds 9000-{9000 + N_TREES - 1}).')
    print(f'{hdr_T} (per-reachable clearance within the time budget) is the comparison metric; '
          f'PER-REACHABLE = unlimited time. Compare learned vs EVERY heuristic arm.')

    # paired per-tree difference from nearest-first within the budget (95% bootstrap, as the
    # results ledger): every learned row
    if T is not None and 'nearest' in heur:
        def per_tree(curves):
            return np.array([sum(t <= T for t in c['reach_times']) / c['n_reach']
                             for c in curves if c['n_reach']])
        near = per_tree(heur['nearest'])
        rng = np.random.default_rng(0)
        print(f'\npaired difference from nearest within {T:.0f} s (points, 95% bootstrap over trees):')
        for arm, curves in learned_curves.items():
            d = 100.0 * (per_tree(curves) - near)
            if len(d) != len(near):
                continue
            b = [rng.choice(d, len(d)).mean() for _ in range(20000)]
            lo, hi = np.percentile(b, [2.5, 97.5])
            print(f"  {arm:>12}: {d.mean():+5.1f} ({lo:+.1f} to {hi:+.1f})   trees better/worse/equal "
                  f"{(d > 0).sum()}/{(d < 0).sum()}/{(d == 0).sum()}")

    # save all curves for plotting / re-calibration
    out = os.path.join(OUT_DIR, f"eval_curves{_V}{_TAG}.json")
    with open(out, 'w') as fh:
        json.dump({'budget_s': T, 'calibration': cal,
                   'curves': {**heur, **learned_curves}}, fh)
    print(f'curves saved to {out}')


if __name__ == '__main__':
    main()
