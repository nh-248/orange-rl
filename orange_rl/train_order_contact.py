#!/usr/bin/env python3
"""train_order_contact.py -- the camera ORDER LEARNER under the contact-aware objective C1 (agri-ws-17, 2026-12-11;
POST-CHAIN QUEUE, user 2026-12-09 "you have the permission for all this"). It IS run_hier_experiments.main() (same
learner, recipe and flags: --collect-demos 150, then --imitation --free-finetune --seeds 0 --steps 5000; --smoke),
with that file UNCHANGED, configured here for this process only:
  - env class: order_c1_env.ClusterFullTreeOrderC1Env (the [camera] world + the C1 reward + the forecast switch/log);
  - POSE LEVEL (R150, user 2026-12-11): the C1 selector (--low-level, its END model) EXECUTES the poses and supplies
    the forecast (--forecast live, its own value on K live replays, --forecast-k K); --pose-level shortest = the
    ablation (shortest executes, --forecast rule);
  - --forecast best | rule | off (required): what the order learner reads in slot 13 (Q10 decides which, per cycle);
  - network: the COUNT FIX (set_policy.SetDQNPolicyCount);
  - average reward (R51) with rho = lam1.0's MARKETABLE rate and the safety cap = 2 x nearest-first's longest episode
    on 9000-9029, both from the fresh calibration run under the same pose level (c1_order_constants.py; R150
    condition 2); demonstrator leaving rule 'never' (pre-set rule on the C1 rules runs);
  - DEMONSTRATIONS store picked - contact cost as "picked" (so recompute_rewards keeps the cost) and contact_cost;
    one file per cycle and forecast mode (the observation holds the forecast), shared by every objective;
  - --discounted --gamma G (Rule B, the γ learner; Q5 agreed 2026-12-09): reward 10 * (picks - cost) * G^(dt/10 s)
    (order_c1_env.DiscountedC1Mixin), LEAVE 0, the SAME safety cap as the time limit, no rho; the demonstrations'
    rewards are recomputed for G from the stored picks, dt and end stow (the pick and cost discounted to the option's
    end before the stow, the bootstrap over the whole dt; as the env). Not launched by the 2026-12-09 go (code only).
  - names: <run_hier_experiments prefix>_cnt_fc<mode>[_g<G>]_contact (models, snapshots, results, TensorBoard);
    option logs v6/<cycle>_perception_touch_contact/; a settings sidecar <prefix>_c1_meta.json.
Only --perception (the camera). Usage:
  python3 train_order_contact.py --perception [--direct] --low-level <C1 selector END> --forecast rule --collect-demos 150
  python3 train_order_contact.py --perception [--direct] --low-level <...> --forecast rule --imitation --free-finetune --seeds 0 --steps 5000"""
import hashlib
import json
import os
import sys

if '--perception' not in sys.argv:
    raise SystemExit('the C1 order learner is defined under the camera only: add --perception')
if '--forecast' not in sys.argv:
    raise SystemExit('--forecast best | rule | off is required (Q10 decides which, per cycle)')
FORECAST = sys.argv[sys.argv.index('--forecast') + 1]
K = int(sys.argv[sys.argv.index('--forecast-k') + 1]) if '--forecast-k' in sys.argv else 1
POSE_LEVEL = sys.argv[sys.argv.index('--pose-level') + 1] if '--pose-level' in sys.argv else 'selector'
if POSE_LEVEL not in ('selector', 'shortest'):
    raise SystemExit('--pose-level selector | shortest (R150: the selector; shortest = the ablation)')
# R150's logic (agri-ws-54 review): the forecast describes the actor that executes. Selector -> live / best / off;
# shortest -> rule / off. A mismatched pair only with --allow-mismatched-forecast (an explicit ablation choice).
_ok = dict(selector=('live', 'best', 'off'), shortest=('rule', 'off'))[POSE_LEVEL]
if FORECAST not in _ok and '--allow-mismatched-forecast' not in sys.argv:
    raise SystemExit(f'--pose-level {POSE_LEVEL} with --forecast {FORECAST}: the forecast would describe another actor '
                     f'than the one executing (R150); allowed: {_ok} (or --allow-mismatched-forecast)')
GAMMA = float(sys.argv[sys.argv.index('--gamma') + 1]) if '--gamma' in sys.argv else None
if (GAMMA is None) != ('--discounted' not in sys.argv):
    raise SystemExit('--discounted and --gamma G go together (the γ learner, Rule B)')
if '--low-level' not in sys.argv:
    raise SystemExit('--low-level <the C1 pose selector END model> is required (it supplies the forecast)')

import numpy as np                                                         # noqa: E402

import orange_rl.run_hier_experiments as RH                                # noqa: E402 (reads the command line)
from orange_rl import order_c1_env as OC                                   # noqa: E402
from orange_rl import contact_aware as CA                                  # noqa: E402
from orange_rl.set_policy import SetDQNPolicyCount                         # noqa: E402

if FORECAST not in OC.FORECAST_MODES:
    raise SystemExit(f'--forecast {FORECAST!r}: choose from {OC.FORECAST_MODES}')

CYCLE = 'direct' if RH.DIRECT else 'basket'
# rho and the cap (R150 condition 2): from the FRESH calibration run under THIS pose level, written by the frozen
# env6-R137/analysis/c1_order_constants.py (rho = lam1.0's marketable fruit/h on 120 trees, a TRAINING PARAMETER;
# cap = 2 x nearest-first's longest episode on 9000-9029). The shortest ablation reads its own file (_short).
CONST_FILE = os.path.join(RH.OUT_DIR, 'analysis', f'c1_order_constants_{CYCLE[0]}'
                          + ('_short' if POSE_LEVEL == 'shortest' else '') + '.json')
if os.path.exists(CONST_FILE):
    _c = json.load(open(CONST_FILE))
    C1_RHO, C1_CAP = {CYCLE: float(_c['rho_fruit_per_h'])}, {CYCLE: int(_c['time_cap_s'])}
elif RH.SMOKE:                                      # a smoke before the calibration run: the shortest-run values
    C1_RHO, C1_CAP = dict(basket=124.8, direct=156.6), dict(basket=363, direct=218)
else:
    raise SystemExit(f'{CONST_FILE} missing: run the calibration (o1_cal) and c1_order_constants.py first')


def _sfx():
    return (f'_cnt_fc{FORECAST}_k{K}_pl{"sel" if POSE_LEVEL == "selector" else "short"}'
            + (f'_g{GAMMA:g}' if GAMMA is not None else '') + '_contact')


def install():
    """Configure run_hier_experiments for this process; returns the module."""
    import orange_rl.cluster_full_tree_perception_env as PM
    import orange_rl.option_logger as OL
    import orange_rl.imitation as IM
    PM.ClusterFullTreePerceptionEnv = OC.ClusterFullTreeOrderC1Env
    OC.ClusterFullTreeOrderC1Env.FORECAST_MODE = FORECAST
    OC.ClusterFullTreeOrderC1Env.FORECAST_K = K
    if not getattr(OL.condition_name, '_contact', False):
        _cn = OL.condition_name

        def condition_name(*a, **k):
            return _cn(*a, **k) + '_contact'
        condition_name._contact = True
        OL.condition_name = condition_name
    RH.SetDQNPolicy = SetDQNPolicyCount                                   # the count fix
    RH.RHO_FRUIT_PER_H, RH.TIME_CAP_S, RH.DEMO_LEAVE_RULE = C1_RHO[CYCLE], C1_CAP[CYCLE], 'never'
    if GAMMA is not None:
        RH.TIME_BUDGET_S, RH.FIXED_GAMMA = C1_CAP[CYCLE], GAMMA            # the same cap as the time limit
    sfx = _sfx()
    if not RH.MODEL_PREFIX.endswith('_contact'):
        RH.MODEL_PREFIX += sfx
        RH.CSV_NAME, RH.JSON_NAME = f'results_{RH.MODEL_PREFIX}.csv', f'results_{RH.MODEL_PREFIX}.json'
        RH.TB_DIR = os.path.join(RH.OUT_DIR, f'tb_{RH.MODEL_PREFIX}')
    # one demonstration file per cycle and forecast mode, shared by every objective (rewards recomputed at load)
    RH.DEMO_FILE = os.path.join(RH.OUT_DIR, 'demos_nearest_v9' + ('d' if RH.DIRECT else '') + 'pt'
                                + f'_pl{"sel" if POSE_LEVEL == "selector" else "short"}_fc{FORECAST}_k{K}_contact'
                                + ('_smoke' if RH.SMOKE else '') + '.npz')
    _make_env = RH.make_env

    def make_env(seed, ll_model, perception=None):
        env = _make_env(seed, ll_model, perception)
        u = env.unwrapped
        if POSE_LEVEL == 'shortest':                                       # the ablation (R150)
            from orange_rl.pose_rules import make_pose_rule
            u._pose_rule, _ = make_pose_rule('shortest', env, topology=CYCLE)
            u._pose_rule_name = 'shortest'
        else:                                                              # R150: the C1 selector executes
            u._pose_rule, u._pose_rule_name = None, None
        if GAMMA is not None:
            u.SMDP_GAMMA = GAMMA                                           # per SMDP_T0 = 10 s
        return env
    RH.make_env = make_env
    IM.collect_demos = _collect_c1(IM)                                 # C1 picks in the demonstrations
    _load = IM.load_demos

    def load_demos(path):
        d = _load(path)
        if GAMMA is not None and 'picked' in d and 'dt' in d:              # the γ learner: rewards for G
            t0 = float(OC.ClusterFullTreeOrderC1Env.SMDP_T0)
            dt = np.asarray(d['dt'], np.float64)
            stow = np.asarray(d['end_stow_s'], np.float64) if 'end_stow_s' in d else np.zeros_like(dt)
            # as the env: the pick and its cost land at the option's end BEFORE the end stow; the bootstrap
            # discount covers the whole transition (stow included)
            d['rew'] = (u_pick() * np.asarray(d['picked'], np.float64) * GAMMA ** ((dt - stow) / t0)).astype(np.float32)
            d['disc'] = (GAMMA ** (dt / t0)).astype(np.float32)
        return d
    IM.load_demos = load_demos
    meta = dict(objective=CA.objective_meta(), forecast_mode=FORECAST, forecast_k=K, pose_level=POSE_LEVEL,
                constants_file=(CONST_FILE if os.path.exists(CONST_FILE) else 'SMOKE: shortest-run values'),
                constants_sha256=(hashlib.sha256(open(CONST_FILE, 'rb').read()).hexdigest()
                                  if os.path.exists(CONST_FILE) else None),
                low_level=RH.LOW_LEVEL_CKPT, network='SetDQNPolicyCount', cycle=CYCLE,
                rho_fruit_per_h=(None if GAMMA is not None else C1_RHO[CYCLE]), rho_is='marketable fruit per hour',
                time_cap_s=C1_CAP[CYCLE], demo_leave_rule='never', demo_file=RH.DEMO_FILE,
                objective_kind=('discounted' if GAMMA is not None else 'average_reward'), gamma_per_10s=GAMMA,
                forecast_log_version=OC.FORECAST_LOG_VERSION)
    os.makedirs(RH.OUT_DIR, exist_ok=True)
    with open(os.path.join(RH.OUT_DIR, f'{RH.MODEL_PREFIX}_c1_meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    print(f'[C1 order learner] {CYCLE}, forecast {FORECAST} (K {K}), pose level {POSE_LEVEL}, count network, '
          + (f'discounted gamma {GAMMA:g} per 10 s' if GAMMA is not None else f'rho {C1_RHO[CYCLE]} marketable fruit/h')
          + f', cap {C1_CAP[CYCLE]} s; models {RH.MODEL_PREFIX}*, demos {os.path.basename(RH.DEMO_FILE)}', flush=True)
    return RH


def u_pick():
    return float(OC.ClusterFullTreeOrderC1Env.PICK_REWARD)


def _collect_c1(IM):
    """IM.collect_demos, with "picked" = 1{outcome == picked} - the decision's contact cost (C1) and the cost stored
    as "contact_cost". Same resume / append behaviour; the file holds C1 picks from its first tree."""
    import numpy as _np
    keys = tuple(IM.DEMO_KEYS) + ('contact_cost', 'end_stow_s')
    load0 = IM.load_demos                     # the ORIGINAL loader (captured before install() patches it)

    def collect_demos(env, chooser, seeds, path, log=print):
        have = load0(path) if os.path.exists(path) else None
        if have is not None and not all(k in have for k in keys):
            raise SystemExit(f'{path} lacks {keys}: not a C1 demonstration file')
        done = set(have['seed'].tolist()) if have is not None else set()
        rec = {k: (list(have[k]) if have is not None else []) for k in keys + ('seed',)}
        for s in seeds:
            if s in done:
                continue
            st0 = dict(getattr(env.unwrapped, 'spawn_stats', {}))         # health of THIS tree = delta
            obs, _ = env.reset(seed=int(s))
            n, tot = 0, 0.0
            while True:
                mask = _np.asarray(env.unwrapped.action_masks(), dtype=bool).copy()
                if not mask.any():
                    break
                a = int(chooser(env, mask))
                nxt, r, term, trunc, info = env.step(a)
                cost = float(info.get('contact_cost', 0.0))
                for k, v in (('obs', obs), ('act', a), ('rew', r), ('next_obs', nxt), ('terminated', term),
                             ('truncated', trunc), ('disc', info.get('discount', _np.nan)), ('mask', mask),
                             ('next_mask', _np.asarray(info['action_mask'], dtype=bool)),
                             ('dt', float(info.get('dt', _np.nan))),
                             ('picked', float(info.get('outcome') == 'picked') - cost),
                             ('contact_cost', cost), ('end_stow_s', float(info.get('end_stow_s', 0.0))), ('seed', s)):
                    rec[k].append(_np.asarray(v).copy() if isinstance(v, _np.ndarray) else v)
                obs, n, tot = nxt, n + 1, tot + r
                if term or trunc:
                    break
            _np.savez_compressed(path, **{k: _np.asarray(v) for k, v in rec.items()})
            st1 = dict(getattr(env.unwrapped, 'spawn_stats', {}))
            hd = {k: st1.get(k, 0) - st0.get(k, 0) for k in st1
                  if k.startswith(('retreat', 'recovery', 'deposit_failed', 'plan_fail_code'))
                  and st1.get(k, 0) != st0.get(k, 0)}
            log(f'[demos C1] seed {s}: {n} decisions, reward {tot:.1f} (total {len(rec["act"])})'
                + (f'  health {hd}' if hd else ''))
        return load0(path)
    return collect_demos


if __name__ == '__main__':
    from orange_rl.run_contact_eval import _check_installed_package
    _check_installed_package()
    install().main()
