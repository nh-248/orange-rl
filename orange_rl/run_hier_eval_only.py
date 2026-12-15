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

PRIMARY METRIC since 2026-11-05 (ledger R51): fruit per hour over a range of travel times tau
between trees, each rule with its leaving variants (throughput.py), learned policies as run,
clearance per reachable fruit at the same operating point beside it; plus the values the trainer
needs (rho, safety cap, the demonstrator's leaving rule). Also reports, as before,
clearance per REACHABLE fruit, per TOTAL fruit, front-180,
unlocked picks (once fruit-blocked, then picked), retry picks, options/episode,
modelled time per episode, picks per minute, and what options were spent on.

Run (Gazebo + MoveIt up):
  python3 run_hier_eval_only.py

  --pose-rule R   which POSE rule executes inside every option (2026-11-10, L1-RQ1h): learned
                  (default, the frozen pose selector) | random | shortest | fixed (pose_rules.py).
                  A non-default rule writes to its own folder (eval_v6..._pose<R>/) and META, so
                  records are never mixed. The low-level forecast in the learned sequencer's
                  input (R53) still comes from the learned selector; only the executed pose
                  changes. The trainer settings printed by such a run are NOT for training.

  --no-carry-down  (S1, 2026-11-17; fruit to fruit only) release without the R85 straight
                  descent: drops go straight onto the catching surface below, even above 30 cm
                  (still counted release_high_drop). Own folder (..._nocarrydown/) and META key
                  carry_down False; a sensitivity run of the drop rule, NOT for training.

  --selection-trees  (2026-11-23) the SELECTION trees, reset seeds 9200 .. 9200+N-1 (--trees N,
                  default 30): used only to choose which saved sequencer model is reported, so that
                  choice is not made on the validation trees. Own folder (..._sel/) and META key
                  trees 'selection'. Typical: --arms nearest,learned --snapshots --snapshot-steps
                  1000,2000,3000,4000,5000 (nearest-first as the reference on the same trees).
                  Refused with --test. Every tree set is guarded against running into another
                  (validation 9000-9099, test 9100-9189, selection 9200-9299).
"""
import os
import sys
import json
import time
import numpy as np
import rclpy
import statistics as st


def _check_installed_package():
    """These scripts run from the source tree but import the package `orange_rl` from the colcon
    install tree (PYTHONPATH). A stale install silently runs old code: found 2026-10-23, when an
    env-v5 run would have executed env-v4 code while writing to the v5 folders. Refuse to start
    if any installed module differs from its source file."""
    import filecmp
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.find_spec('orange_rl')
    if spec is None or not spec.submodule_search_locations:
        return
    inst = list(spec.submodule_search_locations)[0]
    if os.path.exists(inst) and os.path.samefile(inst, here):
        return
    stale = [f for f in sorted(os.listdir(here)) if f.endswith('.py')
             and os.path.exists(os.path.join(inst, f))
             and not filecmp.cmp(os.path.join(here, f), os.path.join(inst, f), shallow=False)]
    if stale:
        raise SystemExit(f'[stale install] the installed orange_rl differs from the source in: '
                         f'{", ".join(stale)}\n  run:  cd ~/agri_ws && colcon build --packages-select '
                         f'orange_rl && source install/setup.bash')


_check_installed_package()

from orange_rl.masked_dqn import SequencerDDQN
from orange_rl.run_hier_experiments import (
    evaluate, aggregate, _masked_greedy, _nearest_first, _lambda_heuristic, _keystone_first,
    _quickest_first, _easiest_first, _random_order,
    make_env, load_low_level, LOW_LEVEL_CKPT, EVAL_EPISODES, LAMBDA_EVAL, OUT_DIR,
    SEEDS, MODEL_PREFIX, SMOKE, TIME_BUDGET_S, BUDGET_TARGET, PERCEPTION, TOUCH,
    clearance_at, calibrate_budget, DIRECT, _tsp_first,
    DISCOUNTED, TIME_CAP_S, NOMINAL_TAU_S, with_leave, TEST_TREES, EVAL_SEED_BASE,
    SELECTION_TREES,
)
from orange_rl import throughput as TP
import orange_rl.run_hier_experiments as _rh_mod
_rh_mod.EVAL_ONLY = True          # R124: --policies-from is allowed here (evaluation), never in the trainer
# NOTE: run with --smoke to evaluate the smoke model on 3 episodes per arm (the
# imported run_hier_experiments reads --smoke from sys.argv too).


def _show(tag, r):
    print(f"  {tag:>10}: per-reachable {100*r['reachable_clearance']:.1f}%  "
          f"per-total {100*r['clearance']:.1f}%  "
          f"front-180 {100*r['front_clearance']:.1f}%  "
          f"unlocked {r['unlocked_picks_mean']:.2f}  retry {r['retry_picks_mean']:.2f}  "
          f"options/ep {r['option_len_mean']:.2f}  "
          f"time/ep {r.get('ep_time_mean', 0.0):.0f}s  "
          f"picks/min {r.get('picks_per_min', 0.0):.2f}  "
          f"fruit/h as run (tau {NOMINAL_TAU_S:.0f} s) {r.get('fph_as_run', float('nan')):.1f}"
          + (f"  left {100 * r['left_frac']:.0f}% of trees" if r.get('left_frac', 0) == r.get('left_frac', 0)
             and r.get('left_frac', 0) else ""))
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
        if pc.get('brushes_per_tree') is not None and pc['brushes_per_tree'] == pc['brushes_per_tree']:
            print(f"  {'':>10}  bruising risk: brushes {pc['brushes_per_tree']:.2f} per tree, "
                  f"{100 * pc['brushed_fruit_frac']:.0f}% of fruit brushed at least once, "
                  f"{100 * pc['brushed_then_picked_frac']:.0f}% of PICKED fruit brushed before the pick, "
                  f"median depth {100 * pc['brush_depth_median_m']:.1f} cm | firm contacts that "
                  f"discovered a fruit {pc['touch_discovered_per_tree']:.2f} per tree")


# --perception: everything below runs under partial knowledge (separate result files).
# --models PREFIX: evaluate the sequencers saved as PREFIX_seed<N>.zip instead of the
#   default for this mode (e.g. --perception --models hier_v5 = trained with full knowledge,
#   tested under perception).
# Q17 (2026-11-04): perception results under the touch-discovery rule get their own folders
# (eval_v5_perception_touch/, eval_v5_direct_perception_touch/); the old-rule folders are never
# reused or overwritten (--old-contact-rule writes there, as before)
# --arms a,b (2026-11-10, L1-RQ1p / L1p): run only these sequencing rules (and no learned sequencer
# unless 'learned' is listed); own folder, so the summary files of a full run are never overwritten
ARMS = (sys.argv[sys.argv.index('--arms') + 1].split(',') if '--arms' in sys.argv else None)
# --low-level PATH (run_hier_experiments) with a pose selector other than this condition's default
# (e.g. the camera-trained one, L1p): own folder too
_LL_DEFAULT = os.path.join(OUT_DIR, 'lowlevel_v4' + ('d' if DIRECT else '') + '_lambda0.0_seed0_selected')
_LL_TAG = ('' if os.path.abspath(LOW_LEVEL_CKPT).rstrip('/') in (_LL_DEFAULT, _LL_DEFAULT + '.zip')
           else '_ll' + os.path.basename(LOW_LEVEL_CKPT).replace('.zip', '').replace('lowlevel_', '')
           .replace('_lambda0.0', '').replace('_seed0', '').replace('_selected', ''))   # seed >0 stays in
# --pose-rule (2026-11-10, L1-RQ1h): the pose rule inside every option; non-default = own folder
from orange_rl.pose_rules import POSE_RULES as _POSE_RULES
POSE_RULE = sys.argv[sys.argv.index('--pose-rule') + 1] if '--pose-rule' in sys.argv else 'learned'
# N9p (2026-11-27): --pose-rule oracle = the pose oracle under the CAMERA (pose_rules.make_camera_oracle;
# [oracle], eval only, NOT a policy). Under full knowledge the oracle is N9 (run_fulltree_diagnostic.py).
if POSE_RULE == 'oracle' and not PERCEPTION:
    raise SystemExit('--pose-rule oracle is the CAMERA pose oracle (N9p): add --perception. The full-knowledge '
                     'oracle (N9) is run_fulltree_diagnostic.py --baseline oracle')
if POSE_RULE not in _POSE_RULES and POSE_RULE != 'oracle':
    raise SystemExit(f'--pose-rule {POSE_RULE!r}: choose from {", ".join(_POSE_RULES)} (+ oracle with --perception)')
# --no-carry-down (S1, 2026-11-17): the drop-rule sensitivity run; fruit to fruit only, own folder
NO_CARRY_DOWN = '--no-carry-down' in sys.argv
if NO_CARRY_DOWN and not DIRECT:
    raise SystemExit('--no-carry-down is a fruit-to-fruit sensitivity run: add --direct '
                     '(the basket cycle has no carry-down)')
_TAG = (('_perception' + ('_touch' if TOUCH else '')) if PERCEPTION else '') \
    + ('_direct' if DIRECT else '') + ('' if POSE_RULE == 'learned' else f'_pose{POSE_RULE}') + _LL_TAG \
    + ('_nocarrydown' if NO_CARRY_DOWN else '') \
    + ('' if ARMS is None else '_arms' + '-'.join(ARMS)) \
    + ('_test' if TEST_TREES else '') + ('_sel' if SELECTION_TREES else '') + ('_smoke' if SMOKE else '')
# --select-from PATH (R58): the VALIDATION run's eval_curves json; the rules' dwell caps T* (and the
# online leave arm's T*) are chosen on those records, so the test-tree scores are out of sample
SELECT_FROM = sys.argv[sys.argv.index('--select-from') + 1] if '--select-from' in sys.argv else None
if TEST_TREES and SELECT_FROM is None and not SMOKE:
    raise SystemExit('--test needs --select-from <validation eval_curves json>: the dwell caps must be '
                     'chosen on the validation trees, not on the test trees')
# the reachability census does not depend on the topology -> --direct SHARES the basket census
# cache (same reachable fruit per tree, so basket and direct results are paired by tree)
_CENSUS_TAG = ('_perception' if PERCEPTION else '') + ('_smoke' if SMOKE else '')
MODELS = sys.argv[sys.argv.index('--models') + 1] if '--models' in sys.argv else MODEL_PREFIX
# --snapshots: also evaluate the training snapshots <MODELS>_snap_seed<N>_step<S>.zip of every
#   finished seed (choose the training length on the validation trees); --snapshot-steps
#   1500,2000 restricts them.
# --also PREFIX[,PREFIX]: add the best and end-of-training models of other finished runs as
#   rows (e.g. --prior --also hier_v5: v6r next to v5); their results are normally reused.
SNAPSHOTS = '--snapshots' in sys.argv
SNAPSHOTS_ONLY = '--snapshots-only' in sys.argv   # opt-in (2026-12-15, the shortest ablation): skip the best + END models, evaluate only the --snapshots rows
SNAP_STEPS = (set(int(v) for v in sys.argv[sys.argv.index('--snapshot-steps') + 1].split(','))
              if '--snapshot-steps' in sys.argv else None)
ALSO = (sys.argv[sys.argv.index('--also') + 1].split(',') if '--also' in sys.argv else [])
if ARMS is not None and 'learned' not in ARMS:    # --arms without 'learned': rules only
    SEEDS, ALSO, SNAPSHOTS = [], [], False


# Keep the two topologies apart (user, 2026-11-01: basket and fruit-to-fruit must never be
# conflated; both are thesis conditions). A sequencer's topology is in its name: the 'd' in
# the suffix letters (hier_v8ifd, hier_v8idp, ...) = trained fruit to fruit. Evaluating a
# model under the OTHER topology is refused unless --cross-topology is given on purpose.
def _model_topology(prefix):
    """'direct' / 'basket' from a sequencer prefix; None if the name is not of the
    hier_v<N><letters> / hier_smoke<letters> form."""
    import re
    m = re.match(r'^hier_(?:v\d+|smoke)([a-z]*)$', prefix)
    return None if m is None else ('direct' if 'd' in m.group(1) else 'basket')


CONDITION = 'direct' if DIRECT else 'basket'
for _p in [MODELS] + ALSO:
    # Q17: a perception model trained under one contact rule is not evaluated under the other
    import re as _re
    _m = _re.match(r'^hier_(?:v\d+|smoke)([a-z]*)$', _p)
    if PERCEPTION and _m and 'p' in _m.group(1) and (('t' in _m.group(1)) != TOUCH) \
            and '--cross-contact-rule' not in sys.argv:
        raise SystemExit(f'[contact rule] {_p} was trained under the '
                         f'{"touch" if "t" in _m.group(1) else "old"} contact rule but this evaluation '
                         f'uses the {"touch" if TOUCH else "old"} rule. Refused; add --cross-contact-rule '
                         f'if this cross-rule test is intended.')
    _t = _model_topology(_p)
    if _t is not None and _t != CONDITION and '--cross-topology' not in sys.argv:
        raise SystemExit(f'[topology] {_p} was trained under "{_t}" but this evaluation runs '
                         f'under "{CONDITION}". Refused so the two conditions are not mixed; '
                         f'add --cross-topology if this cross-condition test is intended.')


def finished_seeds(prefix):
    """Seeds whose training COMPLETED (a row in results_<prefix>.csv). A seed still in
    training already has a <prefix>_seed<N>.zip (the best model so far, written during
    training) and must not be evaluated as if it were finished."""
    path = os.path.join(OUT_DIR, f'results_{prefix}.csv')
    if not os.path.exists(path):
        return set()
    import csv
    from orange_rl.run_hier_experiments import policy_revision_ok
    out = set()
    with open(path) as fh:
        for r in csv.DictReader(fh):
            # R124: a seed trained in ANOTHER recorded revision is evaluated only under --policies-from (refused
            # otherwise); a row with no revision recorded behaves as before this check (warned)
            rev = r.get('env_revision') or None
            if rev is None:
                print(f'[env revision] {prefix} seed {r["seed"]}: no revision recorded in results_{prefix}.csv')
            else:
                policy_revision_ok(rev, f'{prefix} seed {r["seed"]}')
            out.add(int(r['seed']))
    return out
# EVAL_VERSION 2 (2026-10-18, results ledger R20): start-state rejections are retried in the
# env, so results before and after are not comparable. v2 results go to their own files; the
# v1 files (eval_baselines_partial*.json, eval_curves*.json) stay untouched on disk.
# EVAL_VERSION 3 (2026-10-18 evening): laterals in MoveIt at their true length (R20). v2
# was halted; its partial file is kept as a record of the bug.
# EVAL_VERSION 4 (2026-10-19): 1 cm clearance around the wood in MoveIt (WOOD_MARGIN,
# results ledger R23). v3 files stay as they are.
# EVAL_VERSION 5 (2026-10-23): post-grasp retreat 6 cm, and the corridor check covers it
# (RETREAT_DIST) -- the final environment. v4 files (R24, R26) stay as they are.
# EVAL_VERSION 6 (2026-11-04): env-v6, 65 mm fruit (ORANGE_RADIUS 0.0325; env-v5 and earlier 80 mm).
# New census, budgets, demos and models; nothing from v5 is reused (folders, META, names).
EVAL_VERSION = 6
_V = f'_v{EVAL_VERSION}'
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as _CFTE
assert _CFTE.ENV_VERSION == EVAL_VERSION, \
    f'env version {_CFTE.ENV_VERSION} != EVAL_VERSION {EVAL_VERSION}: bump both together'
# model prefix generation -> environment version it was trained in (hier_v8* = env-v5, 80 mm;
# hier_v9* = env-v6, 65 mm). A model of another version is refused (--cross-version overrides).
_MODEL_ENV = {8: 5, 9: 6}
for _p in [MODELS] + ALSO:
    _mv = __import__('re').match(r'^hier_v(\d+)', _p)
    # R59: an UNKNOWN generation (e.g. hier_v6r, env-v4 era) is refused too, not only a known other one
    if _mv and _MODEL_ENV.get(int(_mv.group(1))) != EVAL_VERSION \
            and '--cross-version' not in sys.argv:
        raise SystemExit(f'[env version] {_p} was trained in env-v{_MODEL_ENV.get(int(_mv.group(1)), "?")} but this '
                         f'evaluation runs env-v{EVAL_VERSION}. Refused so the environments are not mixed; '
                         f'add --cross-version if this cross-version test is intended.')
# Everything one evaluation writes goes to its OWN folder (2026-10-18): per-tree results,
# curves, the per-tree health log, MoveIt-log counts per arm, alerts and a TensorBoard log.
RUN_DIR = os.path.join(OUT_DIR, f"eval{_V}{_TAG}")
PARTIAL = os.path.join(RUN_DIR, f"eval_baselines_partial{_V}{_TAG}.json")
N_TREES = 90 if TEST_TREES else EVAL_EPISODES   # test trees 9100-9189 (decided 2026-10-13: 90)
if '--trees' in sys.argv and not SMOKE:
    N_TREES = int(sys.argv[sys.argv.index('--trees') + 1])
# the three held-out tree sets must never overlap (--selection-trees, 2026-11-23): validation
# 9000-9099, test 9100-9189, selection 9200-9299
_SET_END = 9_190 if TEST_TREES else (9_300 if SELECTION_TREES else 9_100)
if not SMOKE and EVAL_SEED_BASE + N_TREES > _SET_END:
    raise SystemExit(f'--trees {N_TREES} from reset seed {EVAL_SEED_BASE} runs past {_SET_END - 1} into '
                     f'another tree set (validation 9000-9099, test 9100-9189, selection 9200-9299)')
from orange_rl import provenance as _prov
# env_revision (R59): records of another env-v6 DEFINITION are never reused (load_partial compares META)
META = {'low_level': os.path.basename(LOW_LEVEL_CKPT), 'eval_version': EVAL_VERSION,
        'env_revision': _prov.current()}
if DIRECT:   # only when direct: basket records (written without the key) stay valid
    META['topology'] = 'direct'
if TEST_TREES:   # only on the test trees: validation records (written without the key) stay valid
    META['trees'] = 'test'
if SELECTION_TREES:   # only on the selection trees: validation and test records stay valid
    META['trees'] = 'selection'
if '--policies-from' in sys.argv:   # R124: policies trained in an earlier revision, EVALUATED here
    META['policies_from'] = sys.argv[sys.argv.index('--policies-from') + 1]
if '--ll-revision' in sys.argv:   # 6-R119: a full-knowledge selector from an identical full-knowledge revision
    META['low_level_revision'] = sys.argv[sys.argv.index('--ll-revision') + 1]
if POSE_RULE != 'learned':   # only for a heuristic pose rule: learned-pose records stay valid
    META['pose_rule'] = POSE_RULE
if NO_CARRY_DOWN:   # only for S1: default records (written without the key) stay valid
    META['carry_down'] = False
if TOUCH:    # only under the touch rule: old-rule records (written without the key) stay valid
    META['contact_rule'] = 'severity'   # Q17: brush vs firm contact, firm contacts discover
if PERCEPTION:                                  # which camera mount these results were made with
    from orange_rl.vision_model import camera_mount as _camera_mount
    META['camera_mount'] = _camera_mount()
    print(f"[perception] global camera from {META['camera_mount']['source']}: position "
          f"{META['camera_mount']['position']}, tilt {META['camera_mount']['tilt_deg']}, "
          f"pan {META['camera_mount']['pan_deg']}", flush=True)
# compare META with a saved file AFTER the same JSON round trip (tuple vs list): without this a
# restart discarded every finished arm (found 2026-10-26: rules_v5p re-ran nearest-first)
META = json.loads(json.dumps(META))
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
    # basket records were written without the key: absent = basket. Never reuse records of
    # the other topology (they live in different folders; this is the second safeguard).
    if d.get('meta', {}).get('topology', 'basket') != CONDITION:
        return {}
    return {arm: r['curves'] for arm, r in d.get('arms', {}).items()}


def _same_weights(a, b):
    """True if two saved sequencers have identical network weights."""
    import torch
    pa = SequencerDDQN.load(a, device='cpu').policy.state_dict()
    pb = SequencerDDQN.load(b, device='cpu').policy.state_dict()
    return pa.keys() == pb.keys() and all(torch.equal(pa[k], pb[k]) for k in pa)


def _forecast_greedy(env, obs, mask):
    """FORECAST-GREEDY order rule (agreed trial 2026-12-13, ROBUSTNESS_PLAN; opt-in only, --arms fgreedy): the legal
    fruit with the highest forecast in the observation (slot feature 13, ll_forecast: what the order learner reads;
    the env's FORECAST_MODE decides which forecast, e.g. 'live' K = 3 for the C1 order learner, R150); ties -> the
    nearest to the gripper. Like every rule it never chooses LEAVE (the same leaving as nearest-first)."""
    u = env.unwrapped
    n, f = int(u.N_MAX_FRUIT), int(u.HL_FEATURES)
    slots = np.asarray(obs[:n * f], dtype=float).reshape(n, f)
    legal = _rh_mod._legal_fruit(env, mask)
    tool = u._get_tool0_position()
    return int(max(legal, key=lambda i: (slots[i, 13], -float(np.linalg.norm(u.oranges[i]['pos'] - tool)))))


def _model_key(ckpt):
    """Results of a learned model are reused only for exactly that file (name + mtime)."""
    return f'model:{os.path.basename(ckpt)}:{int(os.path.getmtime(ckpt))}'


class Health:
    """Per-tree and per-arm health of an evaluation (after the lateral bug, results ledger
    R20): anything that looks like an infrastructure failure rather than a policy outcome is
    logged, sent to TensorBoard and raised as an ALERT, so a new failure mode is seen during
    the run, not afterwards.
      per tree (env counters, record['health']): failed plans by MoveIt code, start-state
        rejections / retries / give-ups, failed carries, flat-cluster fallback, failed-option
        share, clearance within the budget, wall time;
      per arm (MoveIt's own log): executions, start-state deviation rejections,
        start-states-in-collision."""
    TREE_ALERTS = dict(failed_plans=3, deposit_failed=2, failed_option_frac=0.5)
    ARM_ALERT_REJECT_RATE = 0.02

    def __init__(self, run_dir):
        os.makedirs(run_dir, exist_ok=True)
        self.dir, self.arm, self.n = run_dir, None, 0
        self.csv = os.path.join(run_dir, 'health_per_tree.csv')
        self.arm_csv = os.path.join(run_dir, 'health_moveit_per_arm.csv')
        self.alerts = os.path.join(run_dir, 'health_alerts.txt')
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(os.path.join(run_dir, 'tb'))
        except Exception as e:                       # never let logging stop an evaluation
            print(f'[health] TensorBoard unavailable ({e}); CSV logs only')
            self.tb = None
        self._mg0 = self._moveit_counts()

    @staticmethod
    def _moveit_counts():
        import glob
        logs = glob.glob(os.path.expanduser('~/.ros/log/move_group_*.log'))
        if not logs:
            return None
        f = max(logs, key=os.path.getmtime)
        try:
            txt = open(f, errors='ignore').read()
        except OSError:
            return None
        return dict(file=f, executions=txt.count('Validating trajectory'),
                    rejections=txt.count('deviates from current robot state'),
                    start_in_collision=txt.count('Start state appears to be in collision'))

    def _alert(self, msg):
        print(f'[HEALTH ALERT] {msg}')
        with open(self.alerts, 'a') as fh:
            fh.write(time.strftime('%Y-%m-%d %H:%M:%S ') + msg + '\n')

    def start_arm(self, arm):
        self.arm, self._mg0 = arm, self._moveit_counts()

    def tree(self, rec):
        h = rec.get('health', {})
        failed_plans = sum(v for k, v in h.items() if k.startswith('plan_fail_code_'))
        fo = rec['outcomes']['plan_fail'] / max(rec['options'], 1) if 'outcomes' in rec else 0.0
        clear = (sum(t <= TIME_BUDGET_S for t in rec['reach_times']) / rec['n_reach']
                 if rec['n_reach'] and TIME_BUDGET_S else float('nan'))
        row = dict(arm=self.arm, seed=rec['seed'], n_reach=rec['n_reach'], picked=len(rec['all_times']),
                   clear_budget=round(clear, 3), failed_plans=failed_plans,
                   start_rejected=h.get('exec_start_rejected', 0),
                   retry_ok=h.get('exec_start_retry_ok', 0), retry_gave_up=h.get('exec_start_retry_gave_up', 0),
                   deposit_failed=h.get('deposit_failed', 0), tree_fallback=h.get('tree_fallback', 0),
                   failed_option_frac=round(fo, 3), wall_s=h.get('wall_s', 0),
                   counters=json.dumps({k: v for k, v in h.items() if k not in ('wall_s',)}))
        new = not os.path.exists(self.csv)
        import csv
        with open(self.csv, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.n += 1
        if self.tb is not None:
            for k in ('clear_budget', 'failed_plans', 'start_rejected', 'retry_gave_up', 'deposit_failed',
                      'failed_option_frac', 'wall_s'):
                self.tb.add_scalar(f'{self.arm}/{k}', row[k], rec['seed'] - EVAL_SEED_BASE)
                self.tb.add_scalar(f'all_trees/{k}', row[k], self.n)
            self.tb.flush()
        bad = []
        if failed_plans >= self.TREE_ALERTS['failed_plans']:
            bad.append(f'{failed_plans} failed plans {json.loads(row["counters"])}')
        if row['retry_gave_up']:
            bad.append(f'{row["retry_gave_up"]} start-state rejection(s) not resolved by retrying')
        if row['deposit_failed'] >= self.TREE_ALERTS['deposit_failed']:
            bad.append(f'{row["deposit_failed"]} failed carries')
        if row['tree_fallback']:
            bad.append('flat-cluster FALLBACK (not a tree)')
        if h.get('census_deadlock_fruit'):              # R58: fruit blocked by fruit forever, given IK
            bad.append(f"{h['census_deadlock_fruit']} reachable fruit can never be freed (census deadlock)")
        if fo >= self.TREE_ALERTS['failed_option_frac'] and rec.get('options', 0) >= 4:
            bad.append(f'{100 * fo:.0f}% of options failed')
        if bad:
            self._alert(f'{self.arm} tree {rec["seed"]}: ' + '; '.join(bad))

    def end_arm(self):
        m1 = self._moveit_counts()
        if not (self._mg0 and m1) or m1['file'] != self._mg0['file']:
            return
        d = {k: m1[k] - self._mg0[k] for k in ('executions', 'rejections', 'start_in_collision')}
        rate = d['rejections'] / max(d['executions'], 1)
        new = not os.path.exists(self.arm_csv)
        with open(self.arm_csv, 'a') as fh:
            if new:
                fh.write('arm,executions,start_rejections,start_in_collision,rejection_rate\n')
            fh.write(f"{self.arm},{d['executions']},{d['rejections']},{d['start_in_collision']},{rate:.4f}\n")
        if self.tb is not None:
            self.tb.add_text('moveit_per_arm', f"{self.arm}: {d}", self.n)
            self.tb.flush()
        print(f'  [health] {self.arm}: MoveIt executions {d["executions"]}, start rejections '
              f'{d["rejections"]} ({100 * rate:.1f}%), start states in collision {d["start_in_collision"]}')
        if d['start_in_collision'] or rate > self.ARM_ALERT_REJECT_RATE:
            self._alert(f'{self.arm}: MoveIt log shows {d["rejections"]} start rejections '
                        f'({100 * rate:.1f}% of {d["executions"]}) and {d["start_in_collision"]} start states '
                        f'in collision -- check ~/.ros/log/move_group_*.log')


HEALTH = None


POSE_CSV = os.path.join(RUN_DIR, f"pose_usage{_V}{_TAG}.csv")
POSE_NAMES = [f"p{k}" for k in range(12)] + ["skip"]
SIDES = ("+x", "+y (far)", "-x", "-y (robot)")
HEIGHTS = ("level", "above", "below")


def pose_usage_rows(have):
    """LOW-LEVEL POSE USAGE per arm (2026-10-23, user request), over the arm's first N_TREES
    trees: % of the pose selector's decisions per action (poses 0-11 + skip), the same grouped
    by side (k % 4) and by height (k // 4), picks per pose and success % per pose. Pose k: side
    k % 4 = +x, +y (far side), -x, -y (robot side) of the fruit; height k // 4 = level, 10 cm
    above, 10 cm below (docs/presentations/pose_figure.png). Only records with pose data
    (evaluations from 2026-10-23 on)."""
    rows = []
    for arm, cs in have.items():
        ps = [c["poses"] for c in cs[:N_TREES] if "poses" in c]
        if not ps:
            continue
        ch = np.sum([p["chosen"] for p in ps], axis=0)
        pk = np.sum([p["picked"] for p in ps], axis=0)
        n = int(ch.sum())
        pct = lambda v: round(100.0 * float(v) / max(n, 1), 1)
        row = dict(arm=arm, trees=len(ps), decisions=n, picks=int(pk.sum()))
        for k, nm in enumerate(POSE_NAMES):
            row[f"share_{nm}"] = pct(ch[k])
        for j, nm in enumerate(SIDES):
            row[f"side_{nm}"] = pct(sum(ch[k] for k in range(12) if k % 4 == j))
        for j, nm in enumerate(HEIGHTS):
            row[f"height_{nm}"] = pct(sum(ch[k] for k in range(12) if k // 4 == j))
        for k, nm in enumerate(POSE_NAMES[:12]):
            row[f"picks_{nm}"] = int(pk[k])
            row[f"success_{nm}"] = round(100.0 * pk[k] / ch[k], 1) if ch[k] else ""
        rows.append(row)
    return rows


def write_pose_usage(have, arm=None):
    import csv
    rows = pose_usage_rows(have)
    if not rows:
        return
    with open(POSE_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["arm"] == arm:
            print(f"  [poses] {arm}: {r['decisions']} decisions; "
                  + "  ".join(f"{nm} {r['share_' + nm]:.0f}%" for nm in POSE_NAMES)
                  + f"  | level {r['height_level']:.0f}% above {r['height_above']:.0f}% below {r['height_below']:.0f}%")


def run_arm(env, name, chooser, have):
    """Evaluate `chooser` on the trees this arm does not have yet (have = its records so
    far, trees 0 .. len(have)-1), pool, and return the summary over the first N_TREES."""
    done = len(have.get(name, []))
    if done < N_TREES:
        if done:
            print(f'  [{name}: reusing trees 0-{done - 1}, running {done}-{N_TREES - 1}]')
        if HEALTH is not None:
            HEALTH.start_arm(name)
        from orange_rl.option_logger import set_log_arm
        set_log_arm(env, name)                          # option log folder for this arm (passive)
        new = evaluate(env, N_TREES - done, chooser, first=done)['curves']
        if HEALTH is not None:
            HEALTH.end_arm()
        have[name] = have.get(name, []) + new
        with open(PARTIAL, 'w') as fh:                  # finished arm -> safe on disk
            json.dump({'meta': META, 'arms': {a: aggregate(c) for a, c in have.items()}}, fh)
        write_pose_usage(have, arm=name)                # pose_usage_v<N>.csv, every arm so far
    return aggregate(have[name][:N_TREES])


def _require_revision(ckpt):
    """R59: a saved sequencer (best, final, snapshot) must come from a seed trained in THIS env
    definition: its seed's sidecar <prefix>_seed<N>_env.json (written when training started)."""
    import re
    m = re.match(r'^(.*?)_(?:final_|snap_)?seed(\d+)', os.path.basename(ckpt))
    stem = os.path.join(os.path.dirname(ckpt), f'{m.group(1)}_seed{m.group(2)}') if m else ckpt
    # R124 (user 2026-11-29 "Re-evaluate, don't retrain"): a seed of the revision named by --policies-from is
    # EVALUATED here (policy_revision_ok: evaluation only, listed in env_revision.POLICIES_VALID_FROM)
    rev = (_prov.read(stem) or {}).get('env_revision')
    if rev is not None and _prov.mismatch(rev) is not None and _rh_mod.POLICIES_FROM is not None \
            and rev == _rh_mod.POLICIES_FROM:
        _rh_mod.policy_revision_ok(rev, f'model {os.path.basename(ckpt)}')
        return False
    return _prov.require(stem, f'model {os.path.basename(ckpt)}') is None


def _compatible(model, env, ckpt):
    """A saved sequencer must match the env's observation layout AND action space (R51: the
    LEAVE action makes it N_MAX_FRUIT + 1; earlier models have N_MAX_FRUIT actions), and (R59) come
    from this env definition."""
    _require_revision(ckpt)
    if model.observation_space.shape != env.observation_space.shape:
        print(f'[skip] {ckpt}: trained on obs {model.observation_space.shape}, env is '
              f'{env.observation_space.shape} (obsolete model)')
        return False
    n_model = getattr(getattr(model, 'action_space', None), 'n', None)
    n_env = getattr(getattr(env, 'action_space', None), 'n', None)
    if None not in (n_model, n_env) and n_model != n_env:
        print(f'[skip] {ckpt}: {n_model} actions, env has {n_env} '
              f'(a model from before the LEAVE action, R51)')
        return False
    return True


def _select_curves():
    """{arm: validation records} from --select-from (None without it)."""
    if SELECT_FROM is None:
        return None
    d = json.load(open(os.path.expanduser(SELECT_FROM)))
    _prov.require((d.get('meta') or {}).get('env_revision'), f'--select-from {os.path.basename(SELECT_FROM)}',
                  is_revision=True)        # R59: the validation records of THIS env definition
    return d.get('curves', {})


def throughput_report(rules, learned_curves, leave_arms=None):
    """PRIMARY METRIC (R51, R52): fruit per hour by travel time tau, clearance per reachable at
    the same operating point; rules with their leaving variants (throughput.py), learned models as
    run. Headline comparisons use MATCHED TUNING (cap_nominal: the rules' dwell cap chosen once at
    NOMINAL_TAU, like the learner). Sweeps tau 0-180 s against nearest-first and reports where a
    ranking flips. Also the trainer's settings, and the online-vs-offline check of the leaving
    rules (--leave-arms). Returns a dict (saved with the curves)."""
    out = dict(tau_grid=list(TP.TAU_GRID), nominal_tau=NOMINAL_TAU_S, rows={}, sweeps={})
    stow = TP.fit_stow([c for cv in list(rules.values()) + list(learned_curves.values()) for c in cv])
    out['stow_model'] = None if stow is None else dict(a=stow.a, b=stow.b, n=stow.n)
    print(f'\n===== THROUGHPUT: fruit per hour (primary metric, R51/R52) | clearance per reachable at '
          f'that operating point =====')
    print('  leaving rules (decision points only, like the learner): until_done = stay until nothing is '
          'selectable; cap_nominal = leave at the first decision after the dwell T* chosen ONCE at '
          f'tau {NOMINAL_TAU_S:.0f} s (matched with the learner: HEADLINE); best_cap = T* re-chosen at every '
          'tau (reference only); no_fresh = leave once every selectable fruit has failed; slower = leave '
          'once no fruit has been picked for 3600/rho s, rho = the arm\'s own until-done rate (marginal '
          'value theorem; T column = that giving-up time); oracle = leave '
          'right after the last pick (bound). T* is IN-SAMPLE on these trees unless --select-from (choose it on validation '
          'trees for the final tables). learned = as run.')
    print(f'  early leaves are charged the move to park: {stow if stow is not None else "no measured park moves (basket, or records before R52): charge 0"}')
    print(f"  {'arm':>12} {'rule':>11} " + " ".join(f"{'tau ' + str(int(t)) + ' s':>17}" for t in TP.TAU_GRID))
    arms = {}
    sel = _select_curves()
    if sel is not None:
        print(f'  dwell caps T* chosen on the VALIDATION records ({os.path.basename(SELECT_FROM)}): out of sample')
    def line(arm, curves, rule):
        a = TP.Arm(curves, rule, stow, select=(sel.get(arm) if sel and rule in ('cap_nominal', 'best_cap') else None))
        arms[(arm, rule)] = a
        f, c, T = a.curve(TP.TAU_GRID)
        out['rows'][f'{arm}:{rule}'] = {str(int(t)): dict(fph=float(f[i]), clearance=float(c[i]),
                                                          T=None if T is None else float(T[i]))
                                        for i, t in enumerate(TP.TAU_GRID)}
        cells = [f"{f[i]:6.1f} | {100 * c[i]:4.0f}%" + (f" T{T[i]:.0f}" if T is not None and np.isfinite(T[i])
                                                     else (" T- " if T is not None else "     "))
                 for i in range(len(TP.TAU_GRID))]
        print(f"  {arm:>12} {rule:>11} " + " ".join(f"{x:>17}" for x in cells))
    dec = {a: TP.has_decisions(cv) for a, cv in rules.items()}
    for arm, curves in rules.items():
        for rule in TP.RULES:
            if rule in ('no_fresh', 'slower') and not dec[arm]:
                continue
            line(arm, curves, rule)
    for arm, curves in (leave_arms or {}).items():         # online leaving rules, as run
        line(arm, curves, 'until_done')
    for arm, curves in learned_curves.items():
        line(arm, curves, 'until_done')
    if any(not v for v in dec.values()):
        print('  (no_fresh missing for arms whose records predate the decision log, R51)')
    tau = NOMINAL_TAU_S
    # ---- per-tree spread at the headline tau (SD over trees; the CIs above/below are bootstraps) ----
    print(f'\n  PER-TREE SPREAD at tau {tau:.0f} s (SD over trees, ddof 1; the headline fruit/h is the ratio '
          f'of sums, the per-tree mean differs from it):')
    out['spread'] = {}
    for (arm, rule), a in arms.items():
        sp = TP.spread(a, tau)
        out['spread'][f'{arm}:{rule}'] = sp
        print(f"  {arm:>12} {rule:>11}  fruit/h per tree {sp['fph_tree_mean']:6.1f} ± {sp['fph_tree_sd']:5.1f}   "
              f"reachable clearance {100 * sp['clearance_mean']:4.0f}% ± {100 * sp['clearance_sd']:3.0f}   (n {sp['n']})")
    # ---- leave when slower than the orchard rate (2026-11-13): sensitivity and paired vs until done ----
    if any(dec.values()):
        print(f'\n  LEAVE WHEN SLOWER THAN THE ORCHARD RATE at tau {tau:.0f} s: giving-up time G = m x 3600/rho '
              f'(rho = the arm\'s own until-done rate), paired vs until done, 95% bootstrap over trees:')
        out['slower'] = {}
        for arm, curves in rules.items():
            if not dec[arm]:
                continue
            cells = []
            for m in TP.SLOWER_MULTS:
                a = TP.Arm(curves, 'slower' if m == 1.0 else f'slower_x{m:g}', stow)
                f, c, G = a.curve([tau])
                d, lo, hi = TP.paired_bootstrap(a, arms[(arm, 'until_done')], [tau], n=500)
                out['slower'][f'{arm}:m{m:g}'] = dict(fph=float(f[0]), clearance=float(c[0]), G=float(G[0]),
                                                      d=float(d[0]), lo=float(lo[0]), hi=float(hi[0]))
                cells.append(f'm {m:g}: {f[0]:6.1f} ({d[0]:+5.1f}, {lo[0]:+.1f} to {hi[0]:+.1f}) G{G[0]:.0f}s {100 * c[0]:.0f}%')
            print(f'  {arm:>12}  ' + ' | '.join(cells))
        if 'nearest' in rules and dec['nearest']:
            a1 = TP.Arm(rules['nearest'], 'slower', stow)
            d, lo, hi = TP.paired_bootstrap(a1, arms[('nearest', 'until_done')], TP.TAU_SWEEP, n=500)
            out['sweeps']['nearest:slower - until_done'] = dict(tau=TP.TAU_SWEEP.tolist(), d=d.tolist(),
                                                                lo=lo.tolist(), hi=hi.tolist())
            print('  nearest slower - until done over tau 0-180 s: '
                  + TP.describe('slower', 'until done', TP.TAU_SWEEP, d, lo, hi))
    if 'nearest' not in rules:
        return out
    near = arms[('nearest', 'cap_nominal')]
    # ---- sweeps against nearest-first (matched tuning), where does the ranking flip? ----
    print(f'\n  SWEEP tau 0-180 s, paired against nearest-first (cap_nominal), 95% bootstrap over trees:')
    pairs = [(f'{a}:cap_nominal', arms[(a, 'cap_nominal')]) for a in rules if a != 'nearest']
    pairs += [(f'{a}:as run', arms[(a, 'until_done')]) for a in learned_curves]
    pairs += [(f'{a}:as run', arms[(a, 'until_done')]) for a in (leave_arms or {})]
    for name, a in pairs:
        if len(a.curves) != len(near.curves):
            continue
        d, lo, hi = TP.paired_bootstrap(a, near, TP.TAU_SWEEP, n=500)
        out['sweeps'][name] = dict(tau=TP.TAU_SWEEP.tolist(), d=d.tolist(), lo=lo.tolist(), hi=hi.tolist())
        k = int(np.argmin(np.abs(TP.TAU_SWEEP - tau)))
        psd = TP.paired_sd(a, near, tau)
        out['sweeps'][name]['paired_sd_at_nominal'] = psd
        print(f'  {name:>22} - nearest: {d[k]:+6.1f} ({lo[k]:+.1f} to {hi[k]:+.1f}; per-tree SD {psd:.1f}) '
              f'at {tau:.0f} s; ' + TP.describe(name, 'nearest', TP.TAU_SWEEP, d, lo, hi))
    # ---- the trainer's settings (set them BEFORE demonstrations / training) ----
    cands = [a for a in rules if a not in FLOOR_ARMS]
    rate = {a: arms[(a, 'cap_nominal')].curve([tau])[0][0] for a in cands}
    best = max(rate, key=rate.get)
    cap = 2.0 * max(float(c['ep_time']) for c in rules['nearest'])
    sfx = '_DIRECT' if DIRECT else ''
    print(f'\n===== SETTINGS FOR THE AVERAGE-REWARD TRAINER (R51; from the rules only) =====')
    if POSE_RULE != 'learned':
        print(f'  [pose rule {POSE_RULE}] NOT FOR TRAINING: these come from a heuristic pose rule; '
              f'take the settings from the learned-pose run')
    if NO_CARRY_DOWN:
        print('  [no carry-down] NOT FOR TRAINING: drop-rule sensitivity run (S1); '
              'take the settings from the default run')
    print(f'  RHO_FRUIT_PER_H{sfx} = {rate[best]:.1f}   (best rule {best}, cap_nominal, tau {tau:.0f} s)')
    print(f'  TIME_CAP_S{sfx} = {cap:.0f}   (2 x nearest-first\'s longest episode)')
    rule = None
    if dec['nearest']:
        d, lo, hi = TP.paired_bootstrap(arms[('nearest', 'no_fresh')], arms[('nearest', 'until_done')], [tau])
        rule = 'no_fresh' if lo[0] > 0 else 'never'
        print(f"  DEMO_LEAVE_RULE{sfx} = '{rule}'   (nearest no_fresh - until_done: {d[0]:+.1f} /h, "
              f"95% {lo[0]:+.1f} to {hi[0]:+.1f}; pre-set rule: no_fresh only if the interval is above 0)")
    else:
        print(f'  DEMO_LEAVE_RULE{sfx}: needs nearest-first records with the decision log (R51)')
    T_nom = near.curve([tau])[2][0]
    print(f'  (for --leave-arms: nearest-first cap_nominal T* = {T_nom:.0f} s)')
    out['settings'] = dict(rho_fruit_per_h=float(rate[best]), rho_from=best, time_cap_s=cap,
                           demo_leave_rule=rule, nearest_cap_T=float(T_nom))
    # ---- online leaving rules vs their offline reading (R52 validation) ----
    for arm, curves in (leave_arms or {}).items():
        base, rl = arm.split('+')[0], ('no_fresh' if 'no_fresh' in arm else 'cap_nominal')
        if (base, rl) not in arms:
            continue
        on = arms[(arm, 'until_done')].curve([tau])[0][0]
        off = arms[(base, rl)].curve([tau])[0][0]
        ok = abs(on - off) <= LEAVE_CHECK_TOL * off
        print(f'  [leave check] {arm} online {on:.1f} /h vs offline {base}:{rl} {off:.1f} /h '
              f'({100 * (on - off) / off:+.1f}%; pre-set tolerance {100 * LEAVE_CHECK_TOL:.0f}%) -> '
              + ('offline reading ACCEPTED' if ok else 'MISMATCH: report the online arm for this rule'))
        out.setdefault('leave_check', {})[arm] = dict(online=float(on), offline=float(off), ok=bool(ok))
    return out


# R52 pre-set rule: the offline reading of the leaving rules is accepted if each online leave arm
# is within this fraction of it at the nominal tau (execution noise between two runs of the SAME
# rule is a few percent, R40); otherwise the online arms are the ones reported.
LEAVE_CHECK_TOL = 0.05
# --leave-arms: also run nearest-first with its leaving rules ONLINE (needs the nearest-first
# records first: T* = its cap_nominal at the nominal tau). Validates the offline reading (R52).
LEAVE_ARMS = '--leave-arms' in sys.argv
# --leave-slower (with --leave-arms, 2026-11-13): also run nearest-first with the 'slower' leaving rule
# online (giving-up time 3600/rho from nearest-first's own until-done rate at tau 30 s)
LEAVE_SLOWER = '--leave-slower' in sys.argv


def main():
    global HEALTH
    from orange_rl import paths as _paths
    _paths.log_run()                        # R60: results folder (+ MANIFEST.md) and RUNS.log
    if not rclpy.ok():
        rclpy.init()
    os.makedirs(RUN_DIR, exist_ok=True)
    HEALTH = Health(RUN_DIR)
    import orange_rl.run_hier_experiments as _rh
    _rh.EVAL_TREE_HOOK = HEALTH.tree                  # per-tree health log + TensorBoard
    print(f'[eval] everything from this run goes to {RUN_DIR} '
          f'(TensorBoard: tensorboard --logdir {os.path.join(RUN_DIR, "tb")})')
    ll_model = load_low_level(LOW_LEVEL_CKPT)
    # ONE env for everything: evaluate() resets on FIXED eval seeds (EVAL_SEED_BASE),
    # so the make_env seed is irrelevant -- all arms see the same held-out trees.
    env = make_env(0, ll_model)
    if POSE_RULE == 'oracle':       # N9p: the camera pose oracle; its per-decision log goes into each record
        from orange_rl.pose_rules import make_camera_oracle
        _act, _info = make_camera_oracle(env)
        env.unwrapped._pose_rule = _act
        _seen = [0]
        _health_hook = _rh.EVAL_TREE_HOOK

        def _oracle_hook(rec):
            rec['oracle_decisions'] = list(_info['decisions'][_seen[0]:])
            _seen[0] = len(_info['decisions'])
            _health_hook(rec)
        _rh.EVAL_TREE_HOOK = _oracle_hook
        print('[pose oracle] [oracle] N9p under the CAMERA, NOT a policy: every legal pose is planned (plan only) '
              'and scored against the truth (hidden fruit, detected fruit surfaces, unseen wood, backed fruit); '
              f'firm contacts are not eligible; the selector {META["low_level"]} is only queried', flush=True)
    elif POSE_RULE != 'learned':    # L1-RQ1h: a heuristic pose rule executes inside every option
        from orange_rl.pose_rules import make_pose_rule
        _act, _info = make_pose_rule(POSE_RULE, env, topology=CONDITION)
        env.unwrapped._pose_rule = _act
        print(f'[pose rule] {POSE_RULE} executes the poses (not {META["low_level"]}): {_info}', flush=True)
    if NO_CARRY_DOWN:               # S1: release without the straight descent
        env.unwrapped.CARRY_DOWN = False
        print('[no carry-down] S1: fruit released where the retreat ends (no descent), NOT for training',
              flush=True)
    # evaluate WITHOUT a time budget so every arm's full clearance-over-time curve is
    # recorded; clearance within any budget T is then read off the curves
    env.unwrapped.TIME_BUDGET = None
    # same reachable set and per-pose IK answers for EVERY arm and every later run
    # own census file per variant (_TAG: perception / smoke): a variant with a different scene
    # (e.g. the perception env's fruit clearance) must never overwrite the full-knowledge cache
    env.unwrapped.CENSUS_CACHE = os.path.join(OUT_DIR, f'census_cache_eval{_V}{_CENSUS_TAG}.json')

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
    if DIRECT:   # routing baseline: only meaningful when the arm travels fruit to fruit
        arms += [('tsp', lambda e, o, m: _tsp_first(e, m))]
    if ARMS is not None and 'fgreedy' in ARMS:   # opt-in only (agreed trial 2026-12-13): no existing run changes
        arms += [('fgreedy', lambda e, o, m: _forecast_greedy(e, o, m))]
    if ARMS is not None:          # --arms: only the listed rules ('learned' = the sequencers below)
        unknown = [a for a in ARMS if a != 'learned' and a not in {n for n, _ in arms}]
        if unknown:
            raise SystemExit(f'--arms: unknown rule(s) {unknown}; choose from {[n for n, _ in arms]} or learned')
        arms = [(n, c) for n, c in arms if n in ARMS]
    for name, chooser in arms:
        base[name] = run_arm(env, name, chooser, have)
        _show(name, base[name])
    # ---- online leaving rules (R52, --leave-arms): validate the offline reading ----
    leave_res = {}
    if LEAVE_ARMS and 'nearest' in base:
        stow = TP.fit_stow(base['nearest']['curves'])
        sel = _select_curves()           # R58: on the test trees, T* comes from the validation run
        T_nom = TP.Arm(base['nearest']['curves'], 'cap_nominal', stow,
                       select=(sel or {}).get('nearest')).curve([NOMINAL_TAU_S])[2][0]
        near_fn = lambda e, m: _nearest_first(e, m)
        larms = [('nearest+no_fresh', with_leave(near_fn, 'no_fresh'))]
        if np.isfinite(T_nom):
            larms.append((f'nearest+cap{T_nom:.0f}', with_leave(near_fn, 'cap', T_nom)))
        if LEAVE_SLOWER:     # 2026-11-13: the slower rule online, G from nearest-first's own rate
            G = TP.Arm(base['nearest']['curves'], 'slower', stow).giving_up(NOMINAL_TAU_S)
            if np.isfinite(G):
                larms.append((f'nearest+slower{G:.0f}', with_leave(near_fn, 'slower', G)))
        for name, ch in larms:
            leave_res[name] = run_arm(env, name, lambda e, o, m, _c=ch: _c(e, m), have)
            _show(name, leave_res[name])

    # ---- TIME-BUDGET CALIBRATION from the heuristics' curves (floor arms excluded) ----
    heur = {arm: r['curves'] for arm, r in base.items()}
    rules = {arm: cv for arm, cv in heur.items() if arm not in FLOOR_ARMS}
    cal = {t: calibrate_budget(rules, t) for t in (0.75, BUDGET_TARGET, 0.85)}
    fmt = lambda v: 'never reached' if v is None else f'{v:.0f} s'
    print('\n===== TIME-BUDGET CALIBRATION (best heuristic, per-reachable clearance) =====')
    if not DISCOUNTED:
        print('  (secondary since R51: clearance within a fixed budget, for comparison with the env-v5 '
              'results and the --discounted ablation; the primary metric is the THROUGHPUT table)')
    for t, v in cal.items():
        print(f'  best heuristic reaches {100 * t:.0f}% of reachable by: {fmt(v)}')
    T = TIME_BUDGET_S if TIME_BUDGET_S is not None else cal[BUDGET_TARGET]
    src = 'TIME_BUDGET_S (configured)' if TIME_BUDGET_S is not None else 'calibrated now'
    print(f'  budget used for the comparison below: {fmt(T)} [{src}]')
    if TIME_BUDGET_S is None and T is not None:
        print(f'  -> for the --discounted ablation, set TIME_BUDGET_S{"_DIRECT" if DIRECT else ""} = {T:.0f} '
              f'in run_hier_experiments.py')
    if SMOKE:
        print('  (smoke: 3 episodes per arm -- calibration NOT meaningful, plumbing check only)')

    # ---- learned: PER SEED (each seed is a different trained sequencer) ----
    # R51: a learned average-reward policy decides itself when to leave; it runs under the same
    # safety cap as in training (rules above: no limit; the cap never binds them, 2 x their longest)
    if not DISCOUNTED:
        env.unwrapped.TIME_BUDGET = TIME_CAP_S
    done_seeds = finished_seeds(MODELS)
    learned = {'clearance': [], 'front': [], 'reachable': [], 'unlock': [], 'opt': [],
               'ppm': [], 't80': [], 'clearT': []}
    learned_curves = {}
    for seed in SEEDS:
        if SNAPSHOTS_ONLY: break
        if seed not in done_seeds:
            print(f'[skip] seed {seed}: training not finished (no row in results_{MODELS}.csv)')
            continue
        ckpt = os.path.join(OUT_DIR, f'{MODELS}_seed{seed}.zip')
        if not os.path.exists(ckpt):
            print(f'[skip] no model for seed {seed}: {ckpt}')
            continue
        model = SequencerDDQN.load(ckpt, device='auto')
        if not _compatible(model, env, ckpt):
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
        if SNAPSHOTS_ONLY: break
        if seed not in done_seeds:
            print(f'[skip] seed {seed}: training not finished (no row in results_{MODELS}.csv)')
            continue
        ckpt = os.path.join(OUT_DIR, f'{MODELS}_final_seed{seed}.zip')
        if not os.path.exists(ckpt):
            continue
        best_ckpt = os.path.join(OUT_DIR, f'{MODELS}_seed{seed}.zip')
        if os.path.exists(best_ckpt) and _same_weights(ckpt, best_ckpt):
            # the best model WAS the last one (training reward still rising at the end):
            # evaluating the same weights twice would only cost time
            print(f'[skip] end-of-training model of seed {seed} has the same weights as its best model')
            continue
        model = SequencerDDQN.load(ckpt, device='auto')
        if not _compatible(model, env, ckpt):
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
        if not _compatible(model, env, ckpt):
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
    print(f'{N_TREES} held-out {"TEST" if TEST_TREES else ("SELECTION" if SELECTION_TREES else "validation")} trees (reset seeds '
          f'{EVAL_SEED_BASE}-{EVAL_SEED_BASE + N_TREES - 1}).')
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

    # PRIMARY METRIC (R51): fruit per hour by travel time, rules with their leaving variants
    thr = throughput_report(heur, learned_curves, {a: r['curves'] for a, r in leave_res.items()})

    # save all curves for plotting / re-calibration
    out = os.path.join(RUN_DIR, f"eval_curves{_V}{_TAG}.json")
    with open(out, 'w') as fh:
        json.dump({'meta': META, 'budget_s': T, 'calibration': cal, 'throughput': thr,
                   'curves': {**heur, **learned_curves, **{a: r['curves'] for a, r in leave_res.items()}}}, fh)
    print(f'curves saved to {out}')
    n_alerts = sum(1 for _ in open(HEALTH.alerts)) if os.path.exists(HEALTH.alerts) else 0
    print(f'health: {HEALTH.n} trees logged to {HEALTH.csv}; MoveIt counts per arm in '
          f'{HEALTH.arm_csv}; {n_alerts} ALERT(S)' + (f' -> read {HEALTH.alerts}' if n_alerts else ''))


if __name__ == '__main__':
    main()
