#!/usr/bin/env python3
"""run_order_contact_eval.py -- evaluate the camera ORDER LEVEL under C1 with the forecast switch and the forecast log
(agri-ws-17, 2026-12-11; POST-CHAIN QUEUE). It IS run_contact_eval.install() (C1: folders *_contact, META objective,
the camera census) with the env class pointed at order_c1_env.ClusterFullTreeOrderC1Env for THIS process only, so
every decision is logged with the forecasts of every shown fruit (percept forecast_log; forecast_check.py scores it).
  --forecast live | best | rule | off (required): what a LEARNED arm reads in slot 13 (R150: live, K replays via
                                 --forecast-k K; rule = the shortest ablation only) (rule arms ignore the forecast; their
                                 logs hold both versions either way). Results folder eval_v6<tag>_order_fc<mode>[_<models>]_contact/.
  --pose-rule shortest           the ABLATION (R150); without it the C1 selector (--low-level) executes the poses.
  --low-level <C1 selector>      supplies the forecast (and, without --pose-rule, executes the poses).
  --extra-trees                  the 60 new trees 9400-9459 (Rules B / C use 9000-9059 + these); own folder (_x)
  --models <prefix>              the learned order models (e.g. hier_v9ifdpt_cnt_fcrule_contact), as run_hier_eval_only.
Same census as the [camera] / C1 runs: reachable sets match R146-R149 on the same trees.
Usage: run_order_contact_eval.py --perception [--direct] --pose-rule shortest --low-level <C1 END> --forecast rule
       --trees 60 --arms nearest,lam1.0 [...]"""
import json
import os
import sys

if '--forecast' not in sys.argv:
    raise SystemExit('--forecast best | rule | off is required')
FORECAST = sys.argv[sys.argv.index('--forecast') + 1]
K = int(sys.argv[sys.argv.index('--forecast-k') + 1]) if '--forecast-k' in sys.argv else 1


def install():
    from orange_rl import order_c1_env as OC
    from orange_rl import run_contact_eval as RC
    import orange_rl.pose_rules as PR
    if FORECAST not in OC.FORECAST_MODES:
        raise SystemExit(f'--forecast {FORECAST!r}: choose from {OC.FORECAST_MODES}')
    RC.install_class()                                           # the contact class + *_contact option logs ...
    import orange_rl.cluster_full_tree_perception_env as PM
    PM.ClusterFullTreePerceptionEnv = OC.ClusterFullTreeOrderC1Env   # ... then this class on top of it
    OC.ClusterFullTreeOrderC1Env.FORECAST_MODE = FORECAST
    OC.ClusterFullTreeOrderC1Env.FORECAST_K = K
    _mk = PR.make_pose_rule

    def make_pose_rule(name, env, *a, **k):
        act, info = _mk(name, env, *a, **k)
        getattr(env, 'unwrapped', env)._pose_rule_name = name     # (a') needs the executing rule's name
        return act, info
    PR.make_pose_rule = make_pose_rule
    EV = RC.install()                                            # C1 tags, META objective (idempotent class swap)
    PM.ClusterFullTreePerceptionEnv = OC.ClusterFullTreeOrderC1Env
    models = sys.argv[sys.argv.index('--models') + 1] if '--models' in sys.argv else None
    # --extra-trees (user 2026-12-09, Rules B / C: 120 trees = 9000-9059 + 9400-9459): the 60 NEW validation-like trees
    # 9400-9459 (never used: training 50000+, validation 9000-9099, test 9100-9189 + 9300-9359, selection 9200-9299).
    # The shared evaluator's tree-set guard runs at its import with the default base 9000 and is not changed; this
    # wrapper then moves the reset seeds (run_hier_experiments.evaluate reads EVAL_SEED_BASE at call time).
    extra = '--extra-trees' in sys.argv
    if extra:
        if EV.TEST_TREES or EV.SELECTION_TREES or EV.N_TREES > 60:
            raise SystemExit('--extra-trees: up to 60 trees 9400-9459, not with --test / --selection-trees')
        import orange_rl.run_hier_experiments as RH
        RH.EVAL_SEED_BASE = EV.EVAL_SEED_BASE = 9400
    # the shared evaluator's folder tag has no model name: two learners (main, γ, E11) evaluated with the same flags
    # would share a folder and overwrite each other's curves, so the --models prefix goes into this wrapper's tag
    tag = f'_order_fc{FORECAST}_k{K}' + (f'_{models}' if models else '') + ('_x' if extra else '') + '_contact'
    if not EV._TAG.endswith(tag):
        EV._TAG = EV._TAG[:-len('_contact')] + tag
        EV.RUN_DIR = os.path.join(EV.OUT_DIR, f"eval{EV._V}{EV._TAG}")
        EV.PARTIAL = os.path.join(EV.RUN_DIR, f"eval_baselines_partial{EV._V}{EV._TAG}.json")
        EV.POSE_CSV = os.path.join(EV.RUN_DIR, f"pose_usage{EV._V}{EV._TAG}.csv")
        EV.META['order_c1'] = dict(forecast_mode=FORECAST, forecast_k=K, forecast_log_version=OC.FORECAST_LOG_VERSION,
                                   env_class='ClusterFullTreeOrderC1Env',
                                   models=models)        # ties the evaluated learned models to their training
        if extra:
            EV.META['trees'] = 'extra 9400-9459'
        # (2026-12-15, o1_val_d held: `--arms learned` alone crashed the shared evaluator's time-budget calibration,
        # which needs rule arms) a learned-only run has no rule arm to calibrate a budget on: the budget is reported
        # as not calibrated (the shared code already handles None); the shared evaluator is unchanged
        if EV.ARMS is not None and all(a == 'learned' for a in EV.ARMS):
            _cb = EV.calibrate_budget
            EV.calibrate_budget = lambda curves_by_arm, target: _cb(curves_by_arm, target) if curves_by_arm else None
        # the learned arms' safety cap = the order learner's TRAINING cap (the frozen constants file), not the shared
        # module's 6-R88 value it imported (232 s fruit to fruit; it never bound in o1_sel_d: longest episode 183 s)
        cf = os.path.join(EV.OUT_DIR, 'analysis', f'c1_order_constants_{"d" if EV.DIRECT else "b"}'
                          + ('_short' if EV.POSE_RULE == 'shortest' else '') + '.json')
        if not os.path.exists(cf) and EV.POSE_RULE == 'shortest':
            # the shortest ablation, EVALUATION-only (2026-12-15): the order learner TRAINED with the selector (its
            # cap) evaluated with shortest executing; no _short calibration exists, so the learner's own training cap
            cf = os.path.join(EV.OUT_DIR, 'analysis', f'c1_order_constants_{"d" if EV.DIRECT else "b"}.json')
        if os.path.exists(cf):
            EV.TIME_CAP_S = int(json.load(open(cf))['time_cap_s'])
            EV.META['order_c1']['time_cap_s'] = EV.TIME_CAP_S
        EV.META = json.loads(json.dumps(EV.META))
        print(f'[order C1] forecast {FORECAST}; forecast log on; results -> {EV.RUN_DIR}', flush=True)
    return EV


if __name__ == '__main__':
    from orange_rl.run_contact_eval import _check_installed_package
    _check_installed_package()
    install().main()
