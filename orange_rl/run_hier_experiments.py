#!/usr/bin/env python3
"""
run_hier_experiments.py

DECOUPLED training of the HIGH-LEVEL sequencer (the PhD contribution), on top of
a FROZEN low-level pose policy.

  low level  : loaded from a run_fulltree_diagnostic checkpoint (default seed 1,
               the strongest baseline) -- FROZEN, never trained here.
  high level : SequencerDDQN trained against ClusterFullTreeHierEnv. Its action is
               'target fruit i' (an option), executed by rolling out the frozen
               low level until that fruit resolves.

For each seed we TRAIN the sequencer, then EVALUATE it on fixed held-out trees and
-- on the SAME trees, same frozen low level -- also evaluate a NEAREST-FIRST
baseline. That head-to-head (learned sequencer vs nearest-first) under identical
occlusion is the headline comparison. (lambda-heuristic can be added as a third
arm later; it is the auto-selector in ClusterFullTreeSeqBiasEnv.)

Launch order (Gazebo + MoveIt up):
  T3: python3 run_hier_experiments.py --smoke   # ~2 min end-to-end plumbing check
      python3 run_hier_experiments.py           # real run
"""
import os
import sys
import csv
import json
import time
import numpy as np
import rclpy
import torch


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

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CallbackList
from orange_rl.training_callbacks import ResumeCheckpoint, SaveBestModel, SequencerLogger

from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv
from orange_rl.masked_dqn import MaskedDQN, SequencerDDQN, SequencerDQfD, SMDPMaskedReplayBuffer
from orange_rl.set_policy import SetDQNPolicy

SMOKE = '--smoke' in sys.argv
# --perception: train / evaluate under PARTIAL KNOWLEDGE from the global camera
# (ClusterFullTreePerceptionEnv: foliage, detections, reported positions, contacts, misses).
# Same observation layout, action space, time budget and held-out trees as full knowledge,
# so a sequencer trained either way can be evaluated either way.
PERCEPTION = '--perception' in sys.argv
# Q17 contact rule (2026-11-04): under perception a FIRM contact fails the attempt AND discovers
# the touched fruit; a shallow BRUSH (depth <= the fruit's stem length) has no effect but is
# counted (bruising risk). See ClusterFullTreePerceptionEnv.CONTACT_RULE.
# Own names ('t' suffix, '_touch' folders) so nothing made under the OLD rule (R34-R37:
# hier_v8ip, demos_nearest_v8p.npz, eval_v5_perception/) is resumed, reused or overwritten.
# --old-contact-rule reproduces the old rule with the old names.
TOUCH = PERCEPTION and '--old-contact-rule' not in sys.argv
if PERCEPTION:                                  # the camera mount in use (config/rig.yaml)
    from orange_rl.vision_model import camera_mount as _camera_mount
    _cm = _camera_mount()
    print(f"[perception] global camera from {_cm['source']}: position {_cm['position']}, "
          f"tilt {_cm['tilt_deg']}, pan {_cm['pan_deg']}", flush=True)
# --prior: RESIDUAL NEAREST-FIRST PRIOR (2026-10-14, after R17). Q = network - PRIOR_WEIGHT *
# distance(gripper, fruit): an untrained sequencer is greedy nearest-first and learns its
# departures from it. Everything else (reward, budget, exploration, steps, network) as v5,
# so v5 is the from-scratch comparison. Own names (hier_v6r*), never mixed with v5.
PRIOR = '--prior' in sys.argv
# PRIOR_WEIGHT, set from the time model BEFORE any training (not tuned on results):
#  - one pick delayed by one option (median pick 34 s, R14) loses
#    PICK_REWARD * (1 - 0.95**(34/10)) = 1.6 in Q;
#  - the median gap between the two fruit nearest the basket on the validation trees is
#    0.063 m (census cache, 30 trees);
#  - that gap is made worth a QUARTER of one delayed pick: 0.4 / 0.063 m = 6.3 -> 6.0 per m.
# Departing from nearest-first to a fruit 0.56 m further (the median nearest-to-farthest
# spread) then needs a learned advantage of ~3.4, about two delayed picks.
PRIOR_WEIGHT = 6.0
# --imitation: start from nearest-first by IMITATION (imitation.py, DQfD-style; user decision
# 2026-10-18): pretrain on nearest-first demonstrations (TD + margin loss), keep the demos in
# the replay memory, then fine-tune as usual. Every parameter stays learnable.
# --collect-demos N: only collect N nearest-first demonstration trees (training seeds
# DEMO_SEED_BASE.., never the validation 9000-9029 or test 9100-9189 trees) and exit.
IMITATION = '--imitation' in sys.argv
COLLECT_DEMOS = int(sys.argv[sys.argv.index('--collect-demos') + 1]) if '--collect-demos' in sys.argv else 0
DEMO_SEED_BASE = 50_000
# margin: DQfD's 0.8 for rewards of size 1, scaled to our PICK_REWARD of 10
IMITATION_PRETRAIN = dict(steps=6000, batch_size=32, margin=0.8 * ClusterFullTreeHierEnv.PICK_REWARD,
                          lam=1.0, target_every=500)
# a pretrained sequencer is already competent: exploring from fully random (1.0) would fill
# the memory with random-order experience, so it starts at 0.2 (decays to 0.05 as usual)
IMITATION_EXPLORATION_START = 0.2
IMITATION_LEARNING_STARTS = 0      # R56 (PINNED for backtracking): was HYPERPARAMS' 200
assert not (PRIOR and IMITATION), "--prior and --imitation are alternatives"
# --free-finetune (with --imitation; 2026-10-31, ledger R38): imitation is used ONLY to
# initialise. Same pretraining, the demos still go into the replay memory as ordinary
# transitions, but fine-tuning is plain masked Double DQN WITHOUT the DQfD margin loss, so
# nothing holds the policy to nearest-first (DQfD-anchored v8i/v8ip agree 97-99% with it).
FREE_FINETUNE = '--free-finetune' in sys.argv
assert IMITATION or not FREE_FINETUNE, "--free-finetune needs --imitation"
# --direct (2026-10-31, docs/FRUIT_TO_FRUIT_PLAN.md): FRUIT-TO-FRUIT topology. After the validated
# retreat the fruit is released in place and the next approach starts from there (no carry);
# after a failed option the arm returns to the park pose. Same trees, census, low level, time
# model and rules (+ the tsp baseline) as the basket topology, so results are paired by tree.
DIRECT = '--direct' in sys.argv
# OBJECTIVE (2026-11-05, user decision; ledger R51): AVERAGE REWARD = orchard throughput (fruit per
# hour) with a LEAVE action, reward 10 * (picks - RHO * seconds), no discount; the time budget is
# only a safety cap. --discounted = the previous SMDP objective (gamma^(dt/T0), positive-only
# rewards, budget-truncated), kept as an ablation only; its models carry a 'g' in their name.
DISCOUNTED = '--discounted' in sys.argv
OBJECTIVE = 'discounted' if DISCOUNTED else 'average_reward'

# ─────────────────────────── CONFIG ───────────────────────────
SEEDS            = ([int(v) for v in sys.argv[sys.argv.index('--seeds') + 1].split(',')]
                    if '--seeds' in sys.argv else [0, 1, 2])   # --seeds 0  /  --seeds 1,2
FIXED_GAMMA      = 0.95
# R55 (2026-11-05, user decision): 5,000 decisions per seed by default (was 3,000; the env-v5
# runs used 2,500-3,000 ~ 150 trees, little for DQN). Gazebo wedges are handled by the
# supervisor + checkpoint resume. EXTEND RULE (pre-set): after 5,000, resume to 10,000 with
# --extend --steps 10000 if extend_check.py says training fruit/h is still rising.
TOTAL_TIMESTEPS  = (int(sys.argv[sys.argv.index('--steps') + 1]) if '--steps' in sys.argv
                    else 5_000)  # --steps N overrides
EXTEND = '--extend' in sys.argv   # resume FINISHED seeds from their kept end checkpoint to --steps
                                # 3k: fits before the ~3344-step Gazebo wedge at 20 fruit
                                # (5k can't finish a seed; denser env leaks memory ~3x faster).
                                # Restart Gazebo per seed. For a true 5k, add checkpoint-resume.
EVAL_EPISODES    = 30
# --test (R58, review item e): the TEST trees 9100-9189 instead of the validation trees 9000-9029.
# Everything chosen from data (rho, dwell caps T*, snapshots, the demo leaving rule) is chosen on the
# validation trees; the final tables score on the test trees (run_hier_eval_only.py --test
# --select-from <validation eval_curves json>).
TEST_TREES       = '--test' in sys.argv
# --selection-trees (2026-11-23, user: "it's important to identify the 'best' model and when I reach
# it"): trees used ONLY to choose which saved sequencer model (snapshot) is "the learned sequencer",
# so that choice is not made on the validation trees it is then reported on. Reset seeds from 9200
# (--trees N, default 30), apart from training (50000+), validation (9000-9099) and test (9100-9189).
SELECTION_TREES  = '--selection-trees' in sys.argv
if TEST_TREES and SELECTION_TREES:
    raise SystemExit('--test and --selection-trees are different tree sets: give one of them')
EVAL_SEED_BASE   = 9_100 if TEST_TREES else (9_200 if SELECTION_TREES else 9_000)   # fixed held-out trees -> paired comparison
REACHABILITY     = 'proxy'      # 'proxy' (cheap) or 'ik' (accurate/slow)
LAMBDA_EVAL      = [0.5, 1.0]    # heuristic-baseline arms (score = dist - lam*occlusion),
                                 # EVAL-ONLY on the frozen low level (nearest-first == lam=0)

# R60 (user: never combine environment versions): every output of this pipeline goes to the results
# folder of the CURRENT environment revision, experiment_results/env<ENV_REVISION>/ (paths.py); older
# results stay in the flat experiment_results/. Created when a run starts, not on import.
from orange_rl import paths as _paths
OUT_DIR = _paths.results_root()
# FROZEN LOW LEVEL = v3 seed 0 (2026-10-12): the first pose selector trained on the fixed
# env (run_fulltree_diagnostic.py; best-by-rollout-reward model). Eval on 30 held-out
# trees: 97% of reachable fruit, 42 s per pick, plan success 95%.
LOW_LEVEL_CKPT = os.path.join(OUT_DIR, 'lowlevel_v3_lambda0.0_seed0')
# FROZEN LOW LEVEL from env-v6 on = v4 (2026-11-05, user decision; ledger R54): retrained in env-v6
# with the SAME currency as the sequencer (10 * (pick - rho * dt), return per attempt, free skip),
# ONE PER CYCLE DESIGN: lowlevel_v4 (basket starts) / lowlevel_v4d (fruit-to-fruit starts).
# Its <model>_meta.json says how to run it (free skip, learned rho). --low-level PATH overrides
# (e.g. the v3 checkpoint above, on purpose).
# R58: the trainer evaluates its best AND end-of-training selector and copies the one with the higher
# fruit per hour on the validation trees to <stem>_selected (+ _meta.json): that is the one used
LOW_LEVEL_CKPT = os.path.join(OUT_DIR, 'lowlevel_v4' + ('d' if DIRECT else '') + '_lambda0.0_seed0_selected')
if '--low-level' in sys.argv:
    LOW_LEVEL_CKPT = os.path.expanduser(sys.argv[sys.argv.index('--low-level') + 1])


def low_level_meta(path=None):
    """The pose selector's <model>_meta.json ({} for models before v4: legacy reward, restricted
    skip). Read by make_env so the frozen selector runs exactly as it was trained."""
    p = (path or LOW_LEVEL_CKPT) + '_meta.json'
    return json.load(open(p)) if os.path.exists(p) else {}
# v5 = first high-level runs on the fixed env (deposit pose, closest IK goal, planning-
# scene purge, corridor counting own branches) with low level v3. NEW names so nothing
# obsolete is picked up: hier_sequencer_seed*.zip (Sept, buggy env) would otherwise be
# evaluated as 'learned', and an old results CSV would mark seeds as already trained.
CSV_NAME  = 'results_hier_v5.csv'
JSON_NAME = 'results_hier_v5.json'
TB_DIR = os.path.join(OUT_DIR, 'tb_hier_v5')

HYPERPARAMS = dict(
    learning_rate=1e-3,
    batch_size=32,
    # R55: holds the demonstrations + a 10,000-decision run, so the demos are never evicted
    # (was 5,000 for runs of <= 3,000 decisions)
    buffer_size=20_000,
    learning_starts=200,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    # R55 (user decision): more learning per simulated decision and a fresher target --
    # replay ratio 4 (4 gradient steps after EVERY decision; was 4 every 4 = 1 per decision)
    # and the target network synced every 100 decisions (was 500 = ~5 syncs per run, review h)
    target_update_interval=100,
    train_freq=1,
    gradient_steps=4,
    # 2026-10-02 learner fixes: SMDP time discount + masked next-state target
    # (SMDPMaskedReplayBuffer) and a shared per-fruit Deep Sets Q-network
    # (SetDQNPolicy; slot layout filled in from the env in make_policy_kwargs).
    replay_buffer_class=SMDPMaskedReplayBuffer,
    verbose=0,
)
SET_HIDDEN = 128


def make_policy_kwargs(env):
    """Slot layout for SetDQNPolicy, read from the env so obs/network can't drift."""
    u = env.unwrapped
    kw = dict(n_slots=u.N_MAX_FRUIT, slot_features=u.HL_FEATURES,
              alive_index=u.HL_FEATURES - 1,     # alive flag is the LAST slot feature
              net_arch=[SET_HIDDEN])
    if PRIOR:
        kw.update(prior_weight=PRIOR_WEIGHT, prior_index=u.HL_DIST_INDEX)
    return kw

# v7 = models trained in the FINAL environment: lateral-geometry fix (2026-10-18, results
# ledger R20) + 1 cm wood clearance in MoveIt (2026-10-19, R23).
# hier_v5 (from scratch) and hier_v6r (residual prior) were trained in the old env; reach them
# with --models / --also. Suffixes: 'r' residual prior, 'i' imitation, 'p' under perception.
# v8 = env-v5 (2026-10-23: post-grasp retreat + its corridor). NEW names so nothing trained in
# env-v4 (hier_v7*, demos_nearest_v7.npz) is resumed, re-used or overwritten.
# v9 = env-v6 (2026-11-04: 65 mm fruit). NEW names so nothing made at 80 mm (env-v5: hier_v8*,
# demos_nearest_v8*.npz) is resumed, re-used or overwritten.
_v = ('hier_v9' + ('r' if PRIOR else '') + ('i' if IMITATION else '') + ('f' if FREE_FINETUNE else '')
      + ('g' if DISCOUNTED else '')
      + ('d' if DIRECT else '') + ('p' if PERCEPTION else '') + ('t' if TOUCH else ''))
MODEL_PREFIX = _v                         # saved models: <prefix>_seed<N>.zip
CSV_NAME, JSON_NAME = f'results_{_v}.csv', f'results_{_v}.json'
TB_DIR = os.path.join(OUT_DIR, f'tb_{_v}')
# collected in env-v5 (--collect-demos); own file under perception (2026-10-27): the full-knowledge
# file would otherwise be RESUMED (its seeds count as done) and nothing new would be recorded
# --direct: own files too (demos_nearest_v8d.npz / demos_nearest_v8dp.npz)
# R51: demonstrations store dt and picks, so one file serves any rho (rewards recomputed at load);
# the discounted ablation keeps its own file ('g'), and so does each demonstrator leaving rule
DEMO_FILE = None                          # set below, once DEMO_LEAVE_RULE is known

# PER-TREE TIME BUDGET (modelled seconds). None until calibrated: run
# run_hier_eval_only.py (baselines, no budget) -> it prints the budget at which the
# best heuristic clears 75/80/85% of reachable fruit -> put the 80% value here.
# CALIBRATED 2026-10-13 (run_hier_eval_only.py, low level v3 seed 0, 30 held-out trees):
# the best rule (nearest-first) reaches 75 / 80 / 85% of reachable fruit at 191 / 214 /
# 242 s. Fixed BEFORE any learned result was seen. Recalibrate if the low level changes.
# RE-CALIBRATED 2026-10-23 for env-v5 (results ledger R28; user agreed): the 6 cm post-grasp
# retreat adds ~1.9 s per pick, so nearest-first reaches 75 / 80 / 85% at 217 / 243 / 265 s
# (env-v4: 196 / 217 / 235 s). Same rule (nearest-first's 80% point), set from the rules only,
# before any env-v5 training. env-v4 results (R24, R26) stay at 214 s.
# env-v6 (2026-11-04): 65 mm fruit change reachability, corridors and contacts, so the env-v5
# budgets (basket 243 s, R28; direct 161 s, R40) do not carry over. None until nearest-first's
# 80% point is read from the env-v6 rules runs (same rule as before, set from the rules only).
TIME_BUDGET_S = 106.0                     # 6-R88: V1 rules_v6, 2026-11-17 (R92); 6-R61: 108.0 (R69); env-v5: 243.0
BUDGET_TARGET = 0.80                      # calibration target (user: best heuristic 75-85%)
# --direct has its OWN budget, set by the same rule (nearest-first's 80% point) from the direct
# rules run, BEFORE any direct demos or training. None = not calibrated yet: the evaluator then
# calibrates on the fly, and the trainer refuses to collect demos or train (see main()).
TIME_BUDGET_S_DIRECT = 73.0    # 6-R88: V2 re-run rules_v6d_llft (fine-tuned selector), 2026-11-18 (R98); 6-R61: 79.0 (R70); env-v5: 161.0 (R40)
if DIRECT:
    TIME_BUDGET_S = TIME_BUDGET_S_DIRECT
# (TIME_BUDGET_S above is used by the --discounted ablation only since R51.)

# ── AVERAGE-REWARD settings (R51). All set from the RULES runs (V1 basket / V2 direct, validation
# trees 9000-9029) BEFORE any demonstrations or training; run_hier_eval_only.py prints each value.
# NOMINAL_TAU_S: travel time to the next tree for the headline and for RHO (sweep: throughput.TAU_GRID).
NOMINAL_TAU_S = 30.0
# RHO (fruit per HOUR): Dinkelbach step 1 = the best rule's fruit per hour at NOMINAL_TAU_S with its
# best dwell cap (max over the rules, random excluded). After training, step 2: set it to the
# learned policy's own fruit per hour and fine-tune once (own model name).
# env-v6 (6-R61), set from the rules before any demos or training: basket V1 (R69, quickest),
# direct V2 (R70, lam1.0); both pass the pre-set rho check against the pose selectors (< 25%).
# 6-R88 (R92 / R95): basket from V1 (lam1.0), passes the rho check (8.1%). Direct: the check failed with
# the R90 selector (25.6%, R95); after the pre-set fine-tune (lowlevel_v4d_ft, user's choice 2026-11-18)
# the V2 re-run gives tsp 203.2 vs rho 207.3, gap -2.0%: PASS (R98). Direct training uses the FINE-TUNED
# selector: pass --low-level <OUT_DIR>/lowlevel_v4d_ft_lambda0.0_seed0_selected.
RHO_FRUIT_PER_H = 170.2   # 6-R88 (R92); 6-R61: 181.5 (R69)
RHO_FRUIT_PER_H_DIRECT = 203.2   # 6-R88 (R98, tsp, fine-tuned selector); 6-R61: 223.9 (R70)
# SAFETY CAP (s): 2 x the longest nearest-first episode without a limit. Never binds a sensible
# policy; stops a pathological one. A time-out (bootstraps), like the old budget.
TIME_CAP_S = 399           # 6-R88 (R92); 6-R61: 307 (R69)
TIME_CAP_S_DIRECT = 232    # 6-R88 (R98); 6-R61: 252 (R70)
# DEMONSTRATOR'S LEAVING RULE for imitation: 'never' (nearest-first stays until nothing is
# selectable) or 'no_fresh' (nearest-first, leaving once every selectable fruit has failed before).
# PRE-SET RULE: 'no_fresh' only if, on the rules' validation records at NOMINAL_TAU_S, it beats
# 'never' in fruit per hour with the paired 95% bootstrap interval above 0; else 'never'.
DEMO_LEAVE_RULE = 'never'          # 6-R88 (R92): no_fresh +0.0 /h (CI +0.0 to +0.1), not above 0; 6-R61 (R69) never
DEMO_LEAVE_RULE_DIRECT = 'never'   # 6-R88 (R98): no_fresh -3.5 /h (CI -7.3 to -0.5), not above 0; 6-R61 (R70) never
if DIRECT:
    RHO_FRUIT_PER_H, TIME_CAP_S, DEMO_LEAVE_RULE = RHO_FRUIT_PER_H_DIRECT, TIME_CAP_S_DIRECT, DEMO_LEAVE_RULE_DIRECT
DEMO_FILE = os.path.join(OUT_DIR, 'demos_nearest_v9' + ('g' if DISCOUNTED else '') + ('d' if DIRECT else '')
                         + ('p' if PERCEPTION else '') + ('t' if TOUCH else '')
                         + ('_leave-nofresh' if (not DISCOUNTED and DEMO_LEAVE_RULE == 'no_fresh') else '')
                         + '.npz')


def clearance_at(curves, T):
    """Mean per-REACHABLE clearance achieved by modelled time T, over episodes that had
    reachable fruit (from the recorded pick times; no re-run needed for any T)."""
    vals = [sum(1 for t in c["reach_times"] if t <= T) / c["n_reach"]
            for c in curves if c["n_reach"]]
    return float(np.mean(vals)) if vals else 0.0


def time_to_frac(c, frac):
    """Modelled time at which an episode reached `frac` of its reachable fruit (NaN if never)."""
    k = int(np.ceil(frac * c["n_reach"]))
    return float(c["reach_times"][k - 1]) if c["n_reach"] and len(c["reach_times"]) >= k else np.nan


def calibrate_budget(curves_by_arm, target):
    """Smallest T (1 s grid) at which the BEST arm's mean per-reachable clearance reaches
    `target`. None if no arm ever reaches it."""
    t_max = max((t for cv in curves_by_arm.values() for c in cv for t in c["reach_times"]),
                default=0.0)
    for T in np.arange(0.0, t_max + 1.0, 1.0):
        if max(clearance_at(cv, T) for cv in curves_by_arm.values()) >= target:
            return float(T)
    return None

if SMOKE:
    SEEDS = [0]
    TOTAL_TIMESTEPS = 60
    EVAL_EPISODES = 3
    HYPERPARAMS['learning_starts'] = 20   # so gradient updates ACTUALLY fire in smoke
    _p = (('r' if PRIOR else '') + ('i' if IMITATION else '') + ('f' if FREE_FINETUNE else '')
          + ('g' if DISCOUNTED else '') + ('d' if DIRECT else '') + ('p' if PERCEPTION else '') + ('t' if TOUCH else ''))
    CSV_NAME = f'results_hier_smoke{_p}.csv'   # isolate smoke -> never poisons the real run's resume
    JSON_NAME = f'results_hier_smoke{_p}.json'
    TB_DIR = os.path.join(OUT_DIR, f'tb_hier_smoke{_p}')
    MODEL_PREFIX = f'hier_smoke{_p}'      # never overwrite real models
    print('### SMOKE: 1 seed, 60 high-level steps, learning_starts=20, 3 eval episodes ###')



def load_low_level(path):
    for cand in (path, path + '.zip'):
        if os.path.exists(cand):
            print(f'[low-level] loading frozen policy: {cand}')
            return MaskedDQN.load(cand, device='auto')
    raise FileNotFoundError(f'no low-level checkpoint at {path} (or .zip)')


# --ll-revision REV (6-R119, agri-ws-e1 review): accept a pose selector made in revision REV, and nothing
# else from another revision (--cross-version would switch off every R59 check). Only if REV is listed in
# env_revision.FULL_KNOWLEDGE_SAME_AS (its full-knowledge definition is the current one) and the selector
# was trained under FULL knowledge (no perception / hidden input in its meta). Recorded in the META.
LL_REVISION = sys.argv[sys.argv.index('--ll-revision') + 1] if '--ll-revision' in sys.argv else None
# --policies-from REV (R124, user 2026-11-29 "Re-evaluate, don't retrain"): EVALUATE policies trained in
# revision REV (env_revision.POLICIES_VALID_FROM) in the current revision. Evaluation only: EVAL_ONLY is
# set by run_hier_eval_only.py; the trainer refuses it.
POLICIES_FROM = sys.argv[sys.argv.index('--policies-from') + 1] if '--policies-from' in sys.argv else None
EVAL_ONLY = False


def policy_revision_ok(rev, what):
    """True if `rev` (a policy's training revision) may be EVALUATED here under --policies-from; False if it
    is the current revision; SystemExit if refused."""
    from orange_rl import env_revision as _er
    if rev == _er.ENV_REVISION:
        return False
    if POLICIES_FROM is None or rev != POLICIES_FROM:
        raise SystemExit(f'[env revision] {what}: made in {rev}, current {_er.ENV_REVISION}'
                         f'{"" if POLICIES_FROM is None else f"; --policies-from is {POLICIES_FROM}"}')
    if POLICIES_FROM not in getattr(_er, 'POLICIES_VALID_FROM', ()):
        raise SystemExit(f'[--policies-from] {POLICIES_FROM} is not in env_revision.POLICIES_VALID_FROM')
    if not EVAL_ONLY:
        raise SystemExit('[--policies-from] is for EVALUATION only (run_hier_eval_only.py), never training or resuming')
    print(f'[--policies-from] {what} from {rev} EVALUATED in {_er.ENV_REVISION} (env_revision.POLICIES_VALID_FROM)',
          flush=True)
    return True


def _ll_revision_ok(meta):
    """True if --ll-revision allows this selector's (different) revision; SystemExit if it is misused."""
    from orange_rl import env_revision as _er
    rev = (meta or {}).get('env_revision')
    if LL_REVISION is None or rev == _er.ENV_REVISION:
        return False
    if rev != LL_REVISION:
        raise SystemExit(f'[--ll-revision] the selector was made in {rev}, not {LL_REVISION}')
    if LL_REVISION not in getattr(_er, 'FULL_KNOWLEDGE_SAME_AS', ()):
        raise SystemExit(f'[--ll-revision] {LL_REVISION} is not listed in env_revision.FULL_KNOWLEDGE_SAME_AS '
                         f'(its full-knowledge definition is not known to equal {_er.ENV_REVISION})')
    if meta.get('perception') or meta.get('hidden_input') or meta.get('travel_input'):
        raise SystemExit('[--ll-revision] only a pose selector trained under FULL knowledge may cross revisions')
    print(f'[--ll-revision] pose selector from {rev} accepted: its full-knowledge definition equals '
          f'{_er.ENV_REVISION} (env_revision.FULL_KNOWLEDGE_SAME_AS)', flush=True)
    return True


def make_env(seed, ll_model, perception=None):
    perception = PERCEPTION if perception is None else perception
    if perception:
        from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as Env
    else:
        Env = ClusterFullTreeHierEnv
    meta = low_level_meta()                  # R54: run the pose selector as it was trained
    from orange_rl import provenance         # R59: trained in THIS env definition -- checked
    _what = f'pose selector {os.path.basename(LOW_LEVEL_CKPT)}'
    if POLICIES_FROM is not None and meta.get('env_revision') == POLICIES_FROM:
        if meta.get('perception') or meta.get('hidden_input'):
            raise SystemExit('[--policies-from] only pose selectors trained under FULL knowledge')
        policy_revision_ok(meta.get('env_revision'), _what)
    elif not _ll_revision_ok(meta):
        provenance.require(meta.get('env_revision'), _what, is_revision=True)   # before ROS / Gazebo
    env = Env(
        use_ik_mask=True, with_foliage=True,
        low_level_model=ll_model, reachability=REACHABILITY)
    env.TOPOLOGY = 'direct' if DIRECT else 'basket'
    env.LL_FREE_SKIP = bool(meta.get('free_skip', False))
    if meta and meta.get('topology') not in (None, env.TOPOLOGY) and '--cross-topology' not in sys.argv:
        raise SystemExit(f'[low level] {os.path.basename(LOW_LEVEL_CKPT)} was trained for '
                         f'{meta.get("topology")} but this run is {env.TOPOLOGY} (--cross-topology to force)')
    env.OBJECTIVE = OBJECTIVE                # R51: average reward (default) or the discounted ablation
    if DISCOUNTED:
        env.TIME_BUDGET = TIME_BUDGET_S      # per-tree time budget (None = no limit)
    else:
        env.TIME_BUDGET = TIME_CAP_S         # safety cap only (the robot decides when to leave)
        env.RHO = None if RHO_FRUIT_PER_H is None else RHO_FRUIT_PER_H / 3600.0   # fruit per second
    if meta.get('hidden_input'):             # L1p: a pose selector trained with the hidden-corridor input
        if not perception:
            raise SystemExit(f'[low level] {os.path.basename(LOW_LEVEL_CKPT)} was trained under the camera with '
                             f'the hidden-corridor input; it runs only with --perception')
        env.LL_HIDDEN_INPUT = True
    if meta.get('travel_input'):             # 2026-11-19: a pose selector trained with the joint-travel input
        env.LL_TRAVEL_INPUT = True
    if meta.get('obs_dim') is not None:      # the selector must see exactly the inputs it was trained on
        want = 28 + 12 * bool(meta.get('travel_input')) + 12 * bool(meta.get('hidden_input'))
        if int(meta['obs_dim']) != want:
            raise SystemExit(f'[low level] {os.path.basename(LOW_LEVEL_CKPT)}: meta obs_dim {meta["obs_dim"]} '
                             f'but its input flags give {want}')
    if perception:                           # Q17 contact rule (see TOUCH above)
        env.CONTACT_RULE = 'severity' if TOUCH else 'old'
        env.TOUCH_DISCOVERY = TOUCH
    # passive per-option / per-pose-decision log (option_logger.py; ROBUSTNESS_PLAN E2/E7b/E9a).
    # Own folder per condition, never mixed; changes no action, observation or result.
    if os.environ.get('ORANGE_RL_OPTION_LOG', '1') != '0':
        from orange_rl.option_logger import OptionLogWrapper, condition_name
        env = OptionLogWrapper(env, f'v{env.ENV_VERSION}/' + condition_name(env.TOPOLOGY, perception, SMOKE,
                                                   touch=bool(perception and TOUCH)),
                               arm='demos' if COLLECT_DEMOS else 'train')
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def _masked_greedy(model, obs, mask):
    obs_t = torch.as_tensor(obs, dtype=torch.float32,
                            device=model.device).unsqueeze(0)
    with torch.no_grad():
        q = model.q_net(obs_t).cpu().numpy()[0]
    q[~np.asarray(mask, dtype=bool)] = -1e9
    return int(np.argmax(q))


def _legal_fruit(env, mask):
    """Indices of the selectable FRUIT. The mask may carry the LEAVE entry at index N_MAX_FRUIT
    (R51); the rules choose among fruit only and never leave."""
    m = np.asarray(mask, dtype=bool)
    return np.where(m[:int(getattr(env.unwrapped, "N_MAX_FRUIT", len(m)))])[0]


def _n_fresh(env, legal):
    """Selectable fruit that have never failed (no plan_fail / contact yet)."""
    fruit = getattr(env.unwrapped, "oranges", None)
    if fruit is None:
        return len(legal)
    return sum(1 for i in legal if i < len(fruit) and not sum((fruit[i].get("n_fail") or {}).values()))


# ── LEAVING RULES (R52): a rule decides WHICH fruit; a leaving rule decides WHEN to stop. ──
# Applied at decision points only (an option is never cut short), exactly as the learner's LEAVE:
#   cap       leave at the first decision at or after dwell T seconds (T chosen beforehand)
#   no_fresh  leave once every selectable fruit has already failed at least once
# The same rules are read off the no-limit records offline (throughput.py, same decision points);
# online arms (run_hier_eval_only.py --leave-arms) validate that offline reading.
LEAVE_RULES = ("cap", "no_fresh")


def _leave_now(env, mask, rule, T=None, state=None):
    """True if leaving rule `rule` says LEAVE at this decision. 'slower' (2026-11-13, the marginal
    value theorem as a giving-up time): T = G seconds without a pick; state = the wrapper's memory
    of the last pick time (the env does not keep one)."""
    u = env.unwrapped
    legal = _legal_fruit(env, mask)
    if not len(legal) or not getattr(u, "LEAVE_ACTION", False):
        return False
    if rule == "cap":
        return float(getattr(u, "_ep_time", 0.0)) >= float(T)
    if rule == "no_fresh":
        return _n_fresh(env, legal) == 0
    if rule == "slower":
        t = float(getattr(u, "_ep_time", 0.0))
        n = sum(1 for o in u.oranges if o.get("picked"))
        st = state if state is not None else {}
        if t < st.get("t", -1.0) or "n" not in st:       # a new tree
            st.update(n=n, last=0.0)
        if n > st["n"]:                                   # picked during the last option: its end
            st.update(n=n, last=t)
        st["t"] = t
        return t - st["last"] >= float(T)
    raise ValueError(rule)


def with_leave(chooser, rule, T=None):
    """chooser(env, mask) -> fruit, wrapped with a leaving rule: returns the LEAVE index
    (N_MAX_FRUIT) when the rule says so, else the rule's fruit."""
    state = {}
    def choose(env, mask):
        if _leave_now(env, mask, rule, T, state):
            return int(env.unwrapped.N_MAX_FRUIT)
        return chooser(env, mask)
    return choose


def _nearest_leave_no_fresh(env, mask):
    """Demonstrator with a leaving rule (R51, DEMO_LEAVE_RULE 'no_fresh'): nearest-first, but
    LEAVE once every selectable fruit has failed at least once."""
    return with_leave(_nearest_first, "no_fresh")(env, mask)


def _nearest_first(env, mask):
    legal = _legal_fruit(env, mask)
    tool0 = env.unwrapped._get_tool0_position()
    dists = [np.linalg.norm(env.unwrapped.oranges[i]["pos"] - tool0) for i in legal]
    return int(legal[int(np.argmin(dists))])


def _lambda_heuristic(env, mask, lam):
    """Occlusion-biased ordering: pick the legal fruit minimizing
    score = dist(tool0, fruit) - lam * nearest_woody_dist(fruit). lam=0 reduces to
    nearest-first. EVAL-ONLY -- no learning; the hand-tuned baseline the learned
    sequencer must beat."""
    u = env.unwrapped
    legal = _legal_fruit(env, mask)
    tool0 = u._get_tool0_position()
    best_i, best_score = int(legal[0]), np.inf
    for i in legal:
        pos = u.oranges[i]["pos"]
        dist = float(np.linalg.norm(pos - tool0))
        woody = u._nearest_woody_dist(pos)
        occ = 0.0 if not np.isfinite(woody) else lam * float(woody)
        score = dist - occ
        if score < best_score:
            best_score, best_i = score, int(i)
    return best_i


def _keystone_first(env, mask):
    """Occlusion-aware hand-written rule: pick the legal fruit that FREES the most
    fruit-blocked fruit (n_unlocks from the env's exact blocker geometry), ties broken
    nearest-first. The obvious heuristic for 'clear the occluder first'; EVAL-ONLY."""
    u = env.unwrapped
    acc = u._access()
    legal = _legal_fruit(env, mask)
    tool0 = u._get_tool0_position()
    return int(min(legal, key=lambda i: (-acc[i]["n_unlocks"] if i in acc else 0,
                                         float(np.linalg.norm(u.oranges[i]["pos"] - tool0)))))


def _random_order(env, mask, rng):
    """FLOOR: a uniformly random selectable fruit (the fruit mask alone, no rule). Shows
    how much any ordering rule gains over no rule at all. EVAL-ONLY."""
    return int(rng.choice(_legal_fruit(env, mask)))


def _quickest_first(env, mask):
    """Shortest-expected-pick first: every attempt starts at the DEPOSIT pose above the
    basket, so the approach motion grows with the fruit's distance from there (not from
    wherever the gripper happens to be). Ties -> more free approaches. With a fixed time
    budget and independent pick times, shortest-first maximises the number picked, so this
    is the scheduling baseline; expected to be close to nearest-first, which uses the
    current gripper position (= the deposit pose after every successful pick). EVAL-ONLY."""
    u = env.unwrapped
    acc = u._access()
    # the next attempt starts at the deposit pose (basket) or where the arm is (direct)
    start = (np.asarray(u.DEPOSIT_TOOL0, dtype=np.float32) if u.TOPOLOGY == 'basket'
             else np.asarray(u._get_tool0_position(), dtype=np.float32))
    legal = _legal_fruit(env, mask)
    return int(min(legal, key=lambda i: (float(np.linalg.norm(u.oranges[i]["pos"] - start)),
                                         -(acc[i]["n_free"] if i in acc else 0))))


def _easiest_first(env, mask):
    """Least-occluded first: the selectable fruit with the MOST free approaches right now
    (most ways in = least occluded, most likely to succeed at the first attempt), ties ->
    nearest. Same family as the occlusion-plus-travel ranking with re-ranking after every
    attempt used by hand-written harvest schedulers (see docs/LITERATURE_NOTES.md).
    EVAL-ONLY."""
    u = env.unwrapped
    acc = u._access()
    tool0 = u._get_tool0_position()
    legal = _legal_fruit(env, mask)
    return int(min(legal, key=lambda i: (-(acc[i]["n_free"] if i in acc else 0),
                                         float(np.linalg.norm(u.oranges[i]["pos"] - tool0)))))


def _open_tsp_order(start, pts, exact_max=10):
    """Shortest OPEN path from `start` through every point of `pts` (Cartesian distances), as
    a list of indices into pts. Exact (Held-Karp dynamic programming) for up to `exact_max`
    points; nearest-neighbour + 2-opt above that."""
    from itertools import combinations
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    n = len(pts)
    if n <= 1:
        return list(range(n))
    d0 = np.linalg.norm(pts - np.asarray(start, dtype=float), axis=1)
    D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    if n <= exact_max:
        INF = float('inf')
        cost = {(1 << j, j): (d0[j], -1) for j in range(n)}   # (subset, last) -> (cost, prev)
        for size in range(2, n + 1):
            for subset in (sum(1 << k for k in c) for c in combinations(range(n), size)):
                for j in range(n):
                    if not subset & (1 << j):
                        continue
                    prev_set = subset & ~(1 << j)
                    best = (INF, -1)
                    for k in range(n):
                        if prev_set & (1 << k) and (prev_set, k) in cost:
                            c = cost[(prev_set, k)][0] + D[k, j]
                            if c < best[0]:
                                best = (c, k)
                    cost[(subset, j)] = best
        full = (1 << n) - 1
        j = min(range(n), key=lambda q: cost[(full, q)][0])
        order, subset = [], full
        while j != -1:
            order.append(j)
            j, subset = cost[(subset, j)][1], subset & ~(1 << j)
        return order[::-1]
    order, left, cur = [], set(range(n)), None          # nearest neighbour ...
    while left:
        j = min(left, key=lambda q: d0[q] if cur is None else D[cur, q])
        order.append(j); left.discard(j); cur = j
    def length(o):
        return d0[o[0]] + sum(D[o[i], o[i + 1]] for i in range(len(o) - 1))
    improved = True                                      # ... + 2-opt
    while improved:
        improved = False
        for i in range(len(order) - 1):
            for k in range(i + 1, len(order)):
                cand = order[:i] + order[i:k + 1][::-1] + order[k + 1:]
                if length(cand) < length(order) - 1e-12:
                    order, improved = cand, True
    return order


def _tsp_first(env, mask):
    """ROUTING baseline (the literature's method, e.g. Kurtser & Edan 2020): plan the shortest
    open tour from the CURRENT gripper position through every selectable fruit and take its
    first fruit; re-planned after every attempt (as the fruit and the arm change). Meaningful
    under TOPOLOGY 'direct' (with a basket return after every pick it reduces to nearest-first).
    EVAL-ONLY."""
    u = env.unwrapped
    legal = _legal_fruit(env, mask)
    order = _open_tsp_order(u._get_tool0_position(), [u.oranges[i]["pos"] for i in legal])
    return int(legal[order[0]])


# Called after every evaluated tree with its record (run_hier_eval_only.py sets it for the
# per-tree health log / TensorBoard). None = no hook.
EVAL_TREE_HOOK = None


POSE_NAMES = [f"p{k}" for k in range(12)] + ["skip"]   # low-level actions 0-11 + 12 (skip)


def _pose_tally(u):
    """The env's CUMULATIVE low-level pose counters (cluster_foliage_env step): how often each
    action was chosen and how often it ended in a pick, 13 entries (poses 0-11 + skip).
    Pose k: side k % 4 (+x, +y, -x, -y of the fruit), height k // 4 (level, 10 cm above,
    10 cm below); see docs/presentations/pose_figure.png."""
    n = int(getattr(u, "N_POSES", 12)) + 1
    c, s = getattr(u, "_pose_counts", None), getattr(u, "_pose_success", None)
    return (np.array(c, dtype=np.int64) if c is not None else np.zeros(n, dtype=np.int64),
            np.array(s, dtype=np.int64) if s is not None else np.zeros(n, dtype=np.int64))


def evaluate(env, n_episodes, chooser, first=0):
    """chooser(env, obs, mask) -> action. Runs the held-out trees with reset seeds
    EVAL_SEED_BASE + first ... + first + n_episodes - 1 and returns aggregate(curves): the
    summary metrics plus 'curves', one record per tree holding EVERYTHING the summary is
    computed from. Two batches of trees are therefore combined by concatenating their
    curves and calling aggregate() again (run_hier_eval_only.py --trees)."""
    curves = []
    for ep in range(first, first + n_episodes):
        u = env.unwrapped
        stats0 = dict(getattr(u, "spawn_stats", {}))      # per-tree health = delta of these
        pc0, ps0 = _pose_tally(u)                          # per-tree pose usage = delta
        t_wall = time.time()
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)
        n_spawn = len(u.oranges)
        n_reach = sum(1 for o in u.oranges if o.get("reachable_from_home", False))
        n_front = sum(1 for o in u.oranges if o.get("is_front", True))
        done = False
        taus, outcomes = [], []
        dec_t, dec_legal, dec_fresh = [], [], []   # per decision (R51): leaving rules read offline
        dec_q = []                                 # arm posture per decision (R52): stow estimate
        while not done:
            mask = u.action_masks()
            if not np.any(mask):
                break
            legal = _legal_fruit(env, mask)
            dec_t.append(float(getattr(u, "_ep_time", 0.0)))
            dec_legal.append(int(len(legal)))
            dec_fresh.append(int(_n_fresh(env, legal)))
            q = getattr(u, "_joint_positions", None)
            dec_q.append([round(float(v), 4) for v in q] if q is not None else None)
            action = chooser(env, obs, mask)
            obs, _r, term, trunc, _info = env.step(action)
            taus.append(int(_info.get("tau", 1)))
            outcomes.append(_info.get("outcome", "unknown"))
            done = term or trunc
        log = getattr(u, "_pick_log", [])
        curves.append(dict(
            seed=EVAL_SEED_BASE + ep,
            n_reach=n_reach, n_spawn=n_spawn, n_front=n_front,
            ep_time=float(getattr(u, "_ep_time", 0.0)),      # modelled real-robot seconds
            reach_times=sorted(float(t) for t, i in log
                               if u.oranges[i].get("reachable_from_home", False)),
            all_times=sorted(float(t) for t, _ in log),
            picked_front=sum(1 for o in u.oranges if o["picked"] and o.get("is_front", True)),
            # sequencing metrics: fruit once blocked only by other fruit and then picked
            # (occlusion resolved by order), and fruit picked after a failed attempt
            unlocked=sum(1 for o in u.oranges if o["picked"] and o.get("was_fruit_blocked", False)),
            retried=sum(1 for o in u.oranges if o["picked"] and o.get("was_deferred", False)),
            options=len(outcomes), taus=taus,
            outcomes={k: outcomes.count(k) for k in ("picked", "plan_fail", "contact", "dropped")},
            # R51: decision log (time, selectable fruit, of those never failed) and whether the
            # policy LEFT the tree (vs nothing selectable / safety cap)
            dec_t=dec_t, dec_legal=dec_legal, dec_fresh=dec_fresh,
            left=int("leave" in outcomes),
            # R52: postures + this tree's moves to park (start posture, seconds) -> stow-time fit
            dec_q=dec_q, park_moves=list(getattr(u, "_park_moves", None) or []),
            park_q=([round(float(v), 4) for v in u._deposit_joints]
                    if getattr(u, "_deposit_joints", None) is not None else None),
            topology=str(getattr(u, "TOPOLOGY", "basket"))))
        # HEALTH of this tree (2026-10-18, after the lateral bug): what the env counted during
        # it (failed plans by MoveIt code, start-state rejections and retries, failed carries,
        # layout rejections) and whether the tree fell back to the flat cluster
        stats1 = dict(getattr(u, "spawn_stats", {}))
        curves[-1]["health"] = dict({k: stats1.get(k, 0) - stats0.get(k, 0) for k in stats1
                                     if stats1.get(k, 0) != stats0.get(k, 0)},
                                    tree_fallback=int(bool(getattr(u, "tree_fallback", False))),
                                    wall_s=round(time.time() - t_wall, 1))
        # LOW-LEVEL POSE USAGE of this tree (2026-10-23): decisions per action, picks per action
        pc1, ps1 = _pose_tally(u)
        curves[-1]["poses"] = dict(chosen=(pc1 - pc0).tolist(), picked=(ps1 - ps0).tolist())
        if EVAL_TREE_HOOK is not None:
            EVAL_TREE_HOOK(curves[-1])
        pc = getattr(u, "percept", None)             # perception env only
        if pc is not None:
            reach = [o for o in u.oranges if o.get("reachable_from_home", False)]
            curves[-1]["percept"] = dict(
                pc, n_fruit=n_spawn,
                reach_detected=sum(1 for o in reach if not o.get("unknown")),
                reach_never_detected=sum(1 for o in reach if o.get("unknown")),
                # bruising risk (Q17 severity rule): fruit brushed at least once, and of those
                # the ones that were then harvested (the bruised fruit that reach the bin)
                n_picked=sum(1 for o in u.oranges if o["picked"]),
                brushed_fruit=sum(1 for o in u.oranges if o.get("brushes", 0) > 0),
                brushed_then_picked=sum(1 for o in u.oranges
                                        if o.get("brushes", 0) > 0 and o["picked"]))
    return aggregate(curves)


def aggregate(curves):
    """Summary metrics from per-tree records (see evaluate). Records written before
    2026-10-13 hold only n_reach / n_spawn / ep_time / reach_times / all_times; metrics that
    need other fields are then computed over the records that have them (NaN if none)."""
    def col(f):
        v = np.array([f(c) for c in curves], dtype=float)
        return v
    def nmean(v):
        return float(np.nanmean(v)) if np.any(~np.isnan(v)) else float("nan")
    picked = col(lambda c: len(c["all_times"]))
    n_spawn = col(lambda c: c["n_spawn"])
    clear = np.where(n_spawn > 0, picked / np.maximum(n_spawn, 1), 0.0)
    # an episode with no reachable (front) fruit says nothing about the system -> excluded
    reach = col(lambda c: len(c["reach_times"]) / c["n_reach"] if c["n_reach"] else np.nan)
    front = col(lambda c: c["picked_front"] / c["n_front"]
                if c.get("n_front") and "picked_front" in c else np.nan)
    ep_t = col(lambda c: c["ep_time"])
    ppm = np.where(ep_t > 0, 60.0 * picked / np.maximum(ep_t, 1e-9), 0.0)
    taus = [t for c in curves for t in c.get("taus", [])]
    tot = {k: sum(c["outcomes"].get(k, 0) for c in curves if "outcomes" in c)
           for k in ("picked", "plan_fail", "contact", "dropped")}
    n_opt = sum(c["options"] for c in curves if "options" in c)
    pose_recs = [c["poses"] for c in curves if "poses" in c]     # records since 2026-10-23
    from orange_rl.throughput import fph as _fph, NOMINAL_TAU as _TAU
    return dict(
        # PRIMARY metric (R51): fruit per hour AS RUN (until nothing selectable, or until the policy
        # left) at the nominal travel time; the rules' leaving variants: throughput.py / eval summary
        fph_as_run=_fph(curves, "until_done", _TAU) if curves else float("nan"),
        left_frac=nmean(col(lambda c: c.get("left", np.nan))),
        pose_chosen=(np.sum([p["chosen"] for p in pose_recs], axis=0).tolist() if pose_recs else None),
        pose_picked=(np.sum([p["picked"] for p in pose_recs], axis=0).tolist() if pose_recs else None),
        n_trees=len(curves),
        clearance=float(np.mean(clear)), clearance_std=float(np.std(clear)),
        # HEADLINE metric: clearance per REACHABLE fruit (census definition: IK + no
        # permanent wood in the way; fruit occluders don't count). 'clearance' above
        # = clearance per TOTAL fruit (good-to-know).
        reachable_clearance=nmean(reach) if np.any(~np.isnan(reach)) else 0.0,
        front_clearance=nmean(front),
        unlocked_picks_mean=nmean(col(lambda c: c.get("unlocked", np.nan))),
        retry_picks_mean=nmean(col(lambda c: c.get("retried", np.nan))),
        option_len_mean=nmean(col(lambda c: c.get("options", np.nan))),
        fully_cleared_frac=float(np.mean((n_spawn > 0) & (picked == n_spawn))),
        tau_mean=float(np.mean(taus)) if taus else 1.0,
        tau_std=float(np.std(taus)) if taus else 0.0,
        tau_min=int(np.min(taus)) if taus else 1,
        tau_max=int(np.max(taus)) if taus else 1,
        ep_time_mean=float(np.mean(ep_t)) if len(ep_t) else 0.0,
        picks_per_min=float(np.mean(ppm)) if len(ppm) else 0.0,
        # CYCLE-TIME metrics: when did each episode reach 50/80/90% of its reachable
        # fruit (mean over episodes that got there) and how often it got there at all
        **{f"t{int(f * 100)}_mean": (float(np.nanmean(v)) if np.any(~np.isnan(v)) else np.nan)
           for f in (0.5, 0.8, 0.9)
           for v in [np.array([time_to_frac(c, f) for c in curves if c["n_reach"]])]},
        # share of episodes that reached each level (each tXX mean covers only those)
        **{f"reached{int(f * 100)}_frac": (float(np.mean([not np.isnan(time_to_frac(c, f))
                                                          for c in curves if c["n_reach"]]))
                                           if any(c["n_reach"] for c in curves) else 0.0)
           for f in (0.5, 0.8, 0.9)},
        curves=curves,
        # what the options were spent on (answers "what are the extra options?")
        outcome_frac={k: tot[k] / max(n_opt, 1) for k in tot},
        # perception env: what the camera gave the system, and what went wrong because of it
        percept=_percept_summary(curves),
    )


def _percept_summary(curves):
    pc = [c["percept"] for c in curves if "percept" in c]
    if not pc:
        return None
    n_reach = sum(c["n_reach"] for c in curves if "percept" in c)
    return dict(
        trees=len(pc),
        leaves_per_tree=float(np.mean([p["leaves"] for p in pc])),
        detected_at_start_frac=float(np.sum([p["detected_at_start"] for p in pc])
                                     / max(np.sum([p["n_fruit"] for p in pc]), 1)),
        reach_detected_frac=float(np.sum([p["reach_detected"] for p in pc]) / max(n_reach, 1)),
        reach_never_detected_frac=float(np.sum([p["reach_never_detected"] for p in pc]) / max(n_reach, 1)),
        contacts_per_tree=float(np.mean([p["contacts"] for p in pc])),
        carry_contacts_per_tree=float(np.mean([p["carry_contacts"] for p in pc])),
        misses_per_tree=float(np.mean([p["misses"] for p in pc])),
        # Q17 severity rule (records from before 2026-11-04 lack these -> NaN)
        brushes_per_tree=_mean_key(pc, "brushes"),
        brushed_fruit_frac=_ratio_key(pc, "brushed_fruit", "n_fruit"),
        brushed_then_picked_frac=_ratio_key(pc, "brushed_then_picked", "n_picked"),
        brush_depth_median_m=(float(np.median(sum((p.get("brush_depths") or [] for p in pc), [])))
                              if any(p.get("brush_depths") for p in pc) else float("nan")),
        touch_discovered_per_tree=_mean_key(pc, "touch_discovered"),
        # N11 hidden wood / N12 backed fruit (6-R119; older records -> NaN)
        wood_known_at_start_frac=_ratio_key(pc, "wood_known_at_start", "wood_segments"),
        wood_contacts_per_tree=_mean_key(pc, "wood_contacts"),
        carry_wood_contacts_per_tree=_mean_key(pc, "carry_wood_contacts"),
        wood_touch_discovered_per_tree=_mean_key(pc, "wood_touch_discovered"),
        known_wood_proxy_hits_per_tree=_mean_key(pc, "known_wood_proxy_hits"),
        backed_contacts_per_tree=_mean_key(pc, "backed_contacts"),
        green_share_mean=_mean_key([p for p in pc if p.get("green_share") is not None], "green_share"),   # N8
    )


def _mean_key(pc, k):
    v = [p[k] for p in pc if k in p]
    return float(np.mean(v)) if v else float("nan")


def _ratio_key(pc, num, den):
    have = [p for p in pc if num in p and den in p]
    return (float(np.sum([p[num] for p in have]) / max(np.sum([p[den] for p in have]), 1))
            if have else float("nan"))


def load_completed():
    """Seeds with a finished-training row of THIS environment revision (R59: a row from another
    env definition does not count as done -- that seed is trained afresh, with a warning)."""
    from orange_rl import provenance
    path = os.path.join(OUT_DIR, CSV_NAME)
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                if provenance.mismatch(row.get('env_revision') or None) is None:
                    done.add(int(row['seed']))
                else:
                    print(f"[env revision] {CSV_NAME}: seed {row['seed']} was trained in another env "
                          f"definition ({row.get('env_revision') or 'none recorded'}); not counted as done")
    return done


def append_row(row):
    path = os.path.join(OUT_DIR, CSV_NAME)
    exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


SAVE_FREQ = 250   # checkpoint + snapshot every N high-level steps (Gazebo wedge recovery;
                  # 2026-10-19: 250, not 500, so the stopping point can be chosen finely on
                  # the validation trees -- early stopping, user decision)


# ResumeCheckpoint / SaveBestModel live in training_callbacks.py (shared with the
# low-level trainer run_fulltree_diagnostic.py).


def main():
    """TRAIN ONLY (checkpoint-resumable). Evaluation is decoupled into
    run_hier_eval_only.py so training and eval never share a Gazebo churn budget --
    critical because the memory-wedge is driven by episode-reset count."""
    _paths.log_run()                        # R60: results folder (+ MANIFEST.md) and RUNS.log
    os.makedirs(TB_DIR, exist_ok=True)
    if not rclpy.ok():
        rclpy.init()
    cond = "direct" if DIRECT else "basket"
    sfx = "_DIRECT" if DIRECT else ""
    if DISCOUNTED and TIME_BUDGET_S is None:   # the discounted ablation keeps the old budget rule
        raise SystemExit(f'[{cond}] the env-v6 time budget is not calibrated yet: run the rules '
                         f'(run_hier_eval_only.py{" --direct" if DIRECT else ""}) and set TIME_BUDGET_S{sfx} '
                         f'to nearest-first\'s 80% point before collecting demonstrations or training')
    if not DISCOUNTED:                         # R51: rho, the safety cap and the demo leaving rule
        missing = [n for n, v in ((f'RHO_FRUIT_PER_H{sfx}', RHO_FRUIT_PER_H), (f'TIME_CAP_S{sfx}', TIME_CAP_S),
                                  (f'DEMO_LEAVE_RULE{sfx}', DEMO_LEAVE_RULE)) if v is None]
        if missing:
            raise SystemExit(f'[{cond}] not set yet: {", ".join(missing)}. Run the rules '
                             f'(run_hier_eval_only.py{" --direct" if DIRECT else ""}); it prints each value '
                             f'(rho = the best rule\'s fruit per hour at {NOMINAL_TAU_S:.0f} s, cap = 2 x '
                             f'nearest-first\'s longest episode, demo rule by the pre-set rule). Set them '
                             f'before collecting demonstrations or training.')
        assert DEMO_LEAVE_RULE in ('never', 'no_fresh'), DEMO_LEAVE_RULE
    ll_model = load_low_level(LOW_LEVEL_CKPT)
    if COLLECT_DEMOS:
        from orange_rl.imitation import collect_demos
        from orange_rl import provenance
        if os.path.exists(DEMO_FILE):        # R59: only append to demonstrations of THIS env definition
            provenance.require(DEMO_FILE[:-4], f'demonstrations {os.path.basename(DEMO_FILE)}')
        else:
            provenance.stamp(DEMO_FILE[:-4], low_level=os.path.basename(LOW_LEVEL_CKPT))
        env = make_env(DEMO_SEED_BASE, ll_model)
        chooser = _nearest_leave_no_fresh if (not DISCOUNTED and DEMO_LEAVE_RULE == 'no_fresh') \
            else _nearest_first
        d = collect_demos(env, chooser, range(DEMO_SEED_BASE, DEMO_SEED_BASE + COLLECT_DEMOS),
                          DEMO_FILE)
        print(f'DEMOS DONE: {len(d["act"])} nearest-first decisions on {len(set(d["seed"].tolist()))} '
              f'training trees -> {DEMO_FILE}')
        env.close()
        return
    # seeds with a final train-marker row; a smoke run ALWAYS trains fresh (an old smoke
    # CSV would otherwise mark seed 0 done and silently skip training)
    done = set() if SMOKE else load_completed()

    for seed in SEEDS:
        if seed in done and not EXTEND:
            print(f'[skip -- already trained] seed={seed}')
            continue
        if EXTEND and seed not in done:
            print(f'[skip -- --extend only continues FINISHED seeds] seed={seed}')
            continue
        final_stem = os.path.join(OUT_DIR, f'{MODEL_PREFIX}_seed{seed}')
        ckpt_stem  = os.path.join(OUT_DIR, f'{MODEL_PREFIX}_ckpt_seed{seed}')
        buf_stem   = os.path.join(OUT_DIR, f'{MODEL_PREFIX}_ckpt_seed{seed}_buffer')
        if SMOKE:   # fresh: drop any previous smoke model / checkpoint / best-reward sidecar
            for p in (final_stem + '.zip', final_stem + '_bestreward.txt',
                      ckpt_stem + '.zip', buf_stem + '.pkl'):
                if os.path.exists(p):
                    os.remove(p)
        ckpt_file, buf_file = ckpt_stem + '.zip', buf_stem + '.pkl'

        np.random.seed(seed)
        torch.manual_seed(seed)
        env = make_env(seed, ll_model)
        # ResumeCheckpoint -> wedge recovery (latest). SaveBestModel -> keep the PEAK
        # (final_stem), since rollout reward peaks ~mid-training then regresses.
        # snapshots every SAVE_FREQ decisions (kept): the training length is chosen on the
        # validation trees (v5 seed 0: the decision-2,004 model beat decision 3,000 by +2.1)
        snap_stem = os.path.join(OUT_DIR, f'{MODEL_PREFIX}_snap_seed{seed}')
        cb = CallbackList([ResumeCheckpoint(ckpt_stem, buf_stem, save_freq=SAVE_FREQ,
                                            snapshot_stem=snap_stem),
                           SaveBestModel(final_stem, check_freq=SAVE_FREQ),
                           SequencerLogger(pose_log=os.path.join(
                               OUT_DIR, f'pose_usage_{MODEL_PREFIX}_seed{seed}.json'),
                               episode_csv=os.path.join(   # R55: per-episode log -> extend_check.py
                                   OUT_DIR, f'episodes_{MODEL_PREFIX}_seed{seed}.csv'))])
                           # TensorBoard: hl/* (clearance in budget, ...), ll_pose/* (pose shares)
        t0 = time.time()

        if EXTEND and not os.path.exists(ckpt_file):
            raise SystemExit(f'--extend: no kept end checkpoint {ckpt_file} (seeds finished before R55 '
                             f'deleted theirs)')
        from orange_rl import provenance
        if os.path.exists(ckpt_file):        # R59: never resume a checkpoint of another env definition
            provenance.require(final_stem, f'checkpoint {os.path.basename(ckpt_file)}')
        else:                                # fresh: record this seed's env definition (models + snapshots)
            provenance.stamp(final_stem, prefix=MODEL_PREFIX, seed=seed, objective=OBJECTIVE,
                             low_level=os.path.basename(LOW_LEVEL_CKPT), obs_dim=int(env.observation_space.shape[0]),
                             n_actions=int(env.action_space.n))
        if os.path.exists(ckpt_file):
            # imitation runs fine-tune with DQfD's margin loss on the demos (SequencerDQfD);
            # n_demos / demo_masks are restored with the model, the demos with the buffer.
            # --free-finetune: plain SequencerDDQN (demos are ordinary replay transitions)
            Algo = SequencerDQfD if (IMITATION and not FREE_FINETUNE) else SequencerDDQN
            model = Algo.load(ckpt_stem, env=env, tensorboard_log=TB_DIR)
            if os.path.exists(buf_file):
                try:
                    model.load_replay_buffer(buf_stem)
                except Exception as e:
                    print(f'  (replay buffer not restored: {e})')
            remaining = max(0, TOTAL_TIMESTEPS - model.num_timesteps)
            print(f'===== RESUME seed={seed} at {model.num_timesteps}/'
                  f'{TOTAL_TIMESTEPS} ({remaining} left) =====')
            if remaining > 0:
                model.learn(total_timesteps=remaining, reset_num_timesteps=False,
                            tb_log_name=f'seed{seed}', callback=cb)
        else:
            print(f'===== TRAIN seed={seed} (fresh) =====')
            # gamma here is only the FALLBACK for transitions without info["discount"]; the hier
            # env supplies 1 per option (average reward, R51) or gamma^(dt/T0) (--discounted).
            hp = dict(HYPERPARAMS)
            if IMITATION:
                hp['exploration_initial_eps'] = IMITATION_EXPLORATION_START
                # R56 (user decision 2026-11-05; PINNED, may be reverted): no fully random warm-up
                # for an imitation start. learning_starts exists to fill the memory before the first
                # update and to explore; here ~1,000 demonstrations are in the memory before the
                # first decision, and 200 uniformly random decisions would undo the documented 0.2
                # exploration start. Runs from scratch keep learning_starts = 200.
                hp['learning_starts'] = IMITATION_LEARNING_STARTS
            Algo = SequencerDQfD if (IMITATION and not FREE_FINETUNE) else SequencerDDQN
            model = Algo(SetDQNPolicy, env, gamma=FIXED_GAMMA, seed=seed,
                         tensorboard_log=TB_DIR, policy_kwargs=make_policy_kwargs(env), **hp)
            if IMITATION:
                from orange_rl.imitation import load_demos, dqfd_pretrain, demos_into_buffer
                if not os.path.exists(DEMO_FILE):
                    raise FileNotFoundError(f'{DEMO_FILE}: run with --collect-demos N first')
                from orange_rl import provenance
                provenance.require(DEMO_FILE[:-4], f'demonstrations {os.path.basename(DEMO_FILE)}')   # R59
                demos = load_demos(DEMO_FILE)
                u = env.unwrapped
                if not DISCOUNTED:   # R51: rewards for THIS rho (demos store dt and picks)
                    from orange_rl.imitation import recompute_rewards
                    demos = recompute_rewards(demos, u.RHO, u.PICK_REWARD)
                st = dqfd_pretrain(model, demos, seed=seed, subset_rule=(u.HL_FEATURES, u.HL_DIST_INDEX),
                                   **IMITATION_PRETRAIN)
                n_in = demos_into_buffer(model, demos)
                if not FREE_FINETUNE:
                    # DQfD phase 2: the margin loss stays on for the demos during fine-tuning,
                    # same margin and weight as pretraining
                    model.n_demos, model.demo_masks = n_in, demos["mask"].astype(bool)
                    model.demo_margin = IMITATION_PRETRAIN['margin']
                    model.demo_lambda = IMITATION_PRETRAIN['lam']
                print(f'[imitation] pretrained on {st["transitions"]} demonstrations: agreement with '
                      f'nearest-first {st["agreement_before"]:.2f} -> {st["agreement_after"]:.2f}; '
                      f'{n_in} demos kept in the replay memory'
                      + (' as ordinary transitions; fine-tuning WITHOUT the margin loss (--free-finetune)'
                         if FREE_FINETUNE else ''))
                with open(os.path.join(OUT_DIR, f'{MODEL_PREFIX}_pretrain_seed{seed}.json'), 'w') as fh:
                    json.dump(st, fh, indent=1)
                model.save(os.path.join(OUT_DIR, f'{MODEL_PREFIX}_snap_seed{seed}_step0.zip'))
            model.learn(total_timesteps=TOTAL_TIMESTEPS,
                        tb_log_name=f'seed{seed}', callback=cb)
        train_s = time.time() - t0

        # SaveBestModel already wrote the PEAK model to final_stem during training.
        # Only fall back to the final model if it somehow never fired (very short run).
        if not os.path.exists(final_stem + '.zip'):
            model.save(final_stem)
        # ALSO keep the END-OF-TRAINING model: 'best by training reward' is partly tree
        # luck (low-level v3: best and final were indistinguishable), so both are evaluated
        model.save(os.path.join(OUT_DIR, f'{MODEL_PREFIX}_final_seed{seed}.zip'))
        # R55: the end checkpoint, its replay buffer and the best-reward sidecar are KEPT, so the
        # seed can be extended (--extend --steps N) exactly where it stopped
        model.save(ckpt_file)
        model.save_replay_buffer(buf_file)
        from orange_rl import provenance
        append_row({'seed': seed, 'train_seconds': round(train_s, 1),
                    'decisions': int(model.num_timesteps), 'env_revision': provenance.current()})
        env.close()
        print(f'[seed {seed}] TRAINED in {train_s/60:.1f} min -> {final_stem}.zip')

    print('\nALL TRAINING DONE. Now evaluate on a FRESH Gazebo:\n'
          '  python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py')


if __name__ == '__main__':
    main()
