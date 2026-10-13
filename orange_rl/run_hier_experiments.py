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

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CallbackList
from orange_rl.training_callbacks import ResumeCheckpoint, SaveBestModel, SequencerLogger

from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv
from orange_rl.masked_dqn import MaskedDQN, SequencerDDQN, SMDPMaskedReplayBuffer
from orange_rl.set_policy import SetDQNPolicy

SMOKE = '--smoke' in sys.argv

# ─────────────────────────── CONFIG ───────────────────────────
SEEDS            = [0, 1, 2]
FIXED_GAMMA      = 0.95
TOTAL_TIMESTEPS  = 3_000        # 3k: fits before the ~3344-step Gazebo wedge at 20 fruit
                                # (5k can't finish a seed; denser env leaks memory ~3x faster).
                                # Restart Gazebo per seed. For a true 5k, add checkpoint-resume.
EVAL_EPISODES    = 30
EVAL_SEED_BASE   = 9_000        # fixed held-out trees -> paired comparison
REACHABILITY     = 'proxy'      # 'proxy' (cheap) or 'ik' (accurate/slow)
LAMBDA_EVAL      = [0.5, 1.0]    # heuristic-baseline arms (score = dist - lam*occlusion),
                                 # EVAL-ONLY on the frozen low level (nearest-first == lam=0)

OUT_DIR = os.path.expanduser('~/agri_ws/experiment_results')
# FROZEN LOW LEVEL = v3 seed 0 (2026-10-12): the first pose selector trained on the fixed
# env (run_fulltree_diagnostic.py; best-by-rollout-reward model). Eval on 30 held-out
# trees: 97% of reachable fruit, 42 s per pick, plan success 95%.
LOW_LEVEL_CKPT = os.path.join(OUT_DIR, 'lowlevel_v3_lambda0.0_seed0')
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
    buffer_size=5_000,
    learning_starts=200,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    target_update_interval=500,
    train_freq=4,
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
    return dict(n_slots=u.N_MAX_FRUIT, slot_features=u.HL_FEATURES,
                alive_index=u.HL_FEATURES - 1,   # alive flag is the LAST slot feature
                net_arch=[SET_HIDDEN])

MODEL_PREFIX = 'hier_v5'                  # saved models: <prefix>_seed<N>.zip

# PER-TREE TIME BUDGET (modelled seconds). None until calibrated: run
# run_hier_eval_only.py (baselines, no budget) -> it prints the budget at which the
# best heuristic clears 75/80/85% of reachable fruit -> put the 80% value here.
# CALIBRATED 2026-10-13 (run_hier_eval_only.py, low level v3 seed 0, 30 held-out trees):
# the best rule (nearest-first) reaches 75 / 80 / 85% of reachable fruit at 191 / 214 /
# 242 s. Fixed BEFORE any learned result was seen. Recalibrate if the low level changes.
TIME_BUDGET_S = 214.0
BUDGET_TARGET = 0.80                      # calibration target (user: best heuristic 75-85%)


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
    CSV_NAME = 'results_hier_smoke.csv'   # isolate smoke -> never poisons the real run's resume
    JSON_NAME = 'results_hier_smoke.json'
    TB_DIR = os.path.join(OUT_DIR, 'tb_hier_smoke')
    MODEL_PREFIX = 'hier_smoke'           # never overwrite real hier_sequencer_* models
    print('### SMOKE: 1 seed, 60 high-level steps, learning_starts=20, 3 eval episodes ###')

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TB_DIR, exist_ok=True)


def load_low_level(path):
    for cand in (path, path + '.zip'):
        if os.path.exists(cand):
            print(f'[low-level] loading frozen policy: {cand}')
            return MaskedDQN.load(cand, device='auto')
    raise FileNotFoundError(f'no low-level checkpoint at {path} (or .zip)')


def make_env(seed, ll_model):
    env = ClusterFullTreeHierEnv(
        use_ik_mask=True, with_foliage=True,
        low_level_model=ll_model, reachability=REACHABILITY)
    env.TIME_BUDGET = TIME_BUDGET_S          # per-tree time budget (None = no limit)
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


def _nearest_first(env, mask):
    legal = np.where(mask)[0]
    tool0 = env.unwrapped._get_tool0_position()
    dists = [np.linalg.norm(env.unwrapped.oranges[i]["pos"] - tool0) for i in legal]
    return int(legal[int(np.argmin(dists))])


def _lambda_heuristic(env, mask, lam):
    """Occlusion-biased ordering: pick the legal fruit minimizing
    score = dist(tool0, fruit) - lam * nearest_woody_dist(fruit). lam=0 reduces to
    nearest-first. EVAL-ONLY -- no learning; the hand-tuned baseline the learned
    sequencer must beat."""
    u = env.unwrapped
    legal = np.where(mask)[0]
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
    legal = np.where(mask)[0]
    tool0 = u._get_tool0_position()
    return int(min(legal, key=lambda i: (-acc[i]["n_unlocks"] if i in acc else 0,
                                         float(np.linalg.norm(u.oranges[i]["pos"] - tool0)))))


def _random_order(env, mask, rng):
    """FLOOR: a uniformly random selectable fruit (the fruit mask alone, no rule). Shows
    how much any ordering rule gains over no rule at all. EVAL-ONLY."""
    return int(rng.choice(np.where(mask)[0]))


def _quickest_first(env, mask):
    """Shortest-expected-pick first: every attempt starts at the DEPOSIT pose above the
    basket, so the approach motion grows with the fruit's distance from there (not from
    wherever the gripper happens to be). Ties -> more free approaches. With a fixed time
    budget and independent pick times, shortest-first maximises the number picked, so this
    is the scheduling baseline; expected to be close to nearest-first, which uses the
    current gripper position (= the deposit pose after every successful pick). EVAL-ONLY."""
    u = env.unwrapped
    acc = u._access()
    start = np.asarray(u.DEPOSIT_TOOL0, dtype=np.float32)
    legal = np.where(mask)[0]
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
    legal = np.where(mask)[0]
    return int(min(legal, key=lambda i: (-(acc[i]["n_free"] if i in acc else 0),
                                         float(np.linalg.norm(u.oranges[i]["pos"] - tool0)))))


def evaluate(env, n_episodes, chooser):
    """chooser(env, obs, mask) -> action. Returns size-normalized metrics on the
    fixed held-out trees."""
    clear, reach_clear, opt_lens, front_clear = [], [], [], []
    unlocked, retried = [], []   # picks of once-fruit-blocked fruit / picks after a failure
    taus = []            # option lengths (low-level steps per high-level option)
    ep_times, ppm = [], []   # modelled episode seconds, picks per minute (SMDP time model)
    outcomes = []            # per-option outcome: picked / plan_fail / contact
    curves = []              # per episode: reachable pick times -> clearance over time
    fully = 0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)
        u = env.unwrapped
        n_spawn = len(u.oranges)
        n_reach = sum(1 for o in u.oranges if o.get("reachable_from_home", False))
        n_front = sum(1 for o in u.oranges if o.get("is_front", True))
        done = False
        steps = 0
        while not done:
            mask = u.action_masks()
            if not np.any(mask):
                break
            action = chooser(env, obs, mask)
            obs, _r, term, trunc, _info = env.step(action)
            taus.append(_info.get("tau", 1))
            outcomes.append(_info.get("outcome", "unknown"))
            steps += 1
            done = term or trunc
        picked = sum(1 for o in u.oranges if o["picked"])
        t_ep = float(getattr(u, "_ep_time", 0.0))      # modelled real-robot seconds
        ep_times.append(t_ep)
        ppm.append(60.0 * picked / t_ep if t_ep > 0 else 0.0)
        log = getattr(u, "_pick_log", [])
        curves.append(dict(
            n_reach=n_reach, n_spawn=n_spawn, ep_time=t_ep,
            reach_times=sorted(float(t) for t, i in log
                               if u.oranges[i].get("reachable_from_home", False)),
            all_times=sorted(float(t) for t, _ in log)))
        picked_reach = sum(1 for o in u.oranges
                           if o["picked"] and o.get("reachable_from_home", False))
        # sequencing metrics: fruit once blocked only by other fruit and then picked
        # (occlusion resolved by order), and fruit picked after a failed attempt
        unlocked.append(sum(1 for o in u.oranges
                            if o["picked"] and o.get("was_fruit_blocked", False)))
        retried.append(sum(1 for o in u.oranges
                           if o["picked"] and o.get("was_deferred", False)))
        picked_front = sum(1 for o in u.oranges
                           if o["picked"] and o.get("is_front", True))
        clear.append(picked / n_spawn if n_spawn else 0.0)
        # an episode with no reachable (front) fruit says nothing about the system
        # -> excluded from that average (NaN), not scored as 0%
        reach_clear.append(picked_reach / n_reach if n_reach else np.nan)
        front_clear.append(picked_front / n_front if n_front else np.nan)
        opt_lens.append(steps)
        if n_spawn and picked == n_spawn:
            fully += 1
    return dict(
        clearance=float(np.mean(clear)), clearance_std=float(np.std(clear)),
        # HEADLINE metric: clearance per REACHABLE fruit (census definition: IK + no
        # permanent wood in the way; fruit occluders don't count). 'clearance' above
        # = clearance per TOTAL fruit (good-to-know).
        reachable_clearance=float(np.nanmean(reach_clear)) if np.any(~np.isnan(reach_clear)) else 0.0,
        front_clearance=float(np.nanmean(front_clear)) if np.any(~np.isnan(front_clear)) else 0.0,
        unlocked_picks_mean=float(np.mean(unlocked)),
        retry_picks_mean=float(np.mean(retried)),
        option_len_mean=float(np.mean(opt_lens)),
        fully_cleared_frac=fully / n_episodes,
        tau_mean=float(np.mean(taus)) if taus else 1.0,
        tau_std=float(np.std(taus)) if taus else 0.0,
        tau_min=int(np.min(taus)) if taus else 1,
        tau_max=int(np.max(taus)) if taus else 1,
        ep_time_mean=float(np.mean(ep_times)) if ep_times else 0.0,
        picks_per_min=float(np.mean(ppm)) if ppm else 0.0,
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
        outcome_frac={k: outcomes.count(k) / max(len(outcomes), 1)
                      for k in ("picked", "plan_fail", "contact")},
    )


def load_completed():
    path = os.path.join(OUT_DIR, CSV_NAME)
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                done.add(int(row['seed']))
    return done


def append_row(row):
    path = os.path.join(OUT_DIR, CSV_NAME)
    exists = os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


SAVE_FREQ = 500   # checkpoint every N high-level steps (to survive a Gazebo wedge)


# ResumeCheckpoint / SaveBestModel live in training_callbacks.py (shared with the
# low-level trainer run_fulltree_diagnostic.py).


def main():
    """TRAIN ONLY (checkpoint-resumable). Evaluation is decoupled into
    run_hier_eval_only.py so training and eval never share a Gazebo churn budget --
    critical because the memory-wedge is driven by episode-reset count."""
    if not rclpy.ok():
        rclpy.init()
    ll_model = load_low_level(LOW_LEVEL_CKPT)
    # seeds with a final train-marker row; a smoke run ALWAYS trains fresh (an old smoke
    # CSV would otherwise mark seed 0 done and silently skip training)
    done = set() if SMOKE else load_completed()

    for seed in SEEDS:
        if seed in done:
            print(f'[skip -- already trained] seed={seed}')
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
        cb = CallbackList([ResumeCheckpoint(ckpt_stem, buf_stem, save_freq=SAVE_FREQ),
                           SaveBestModel(final_stem, check_freq=SAVE_FREQ),
                           SequencerLogger()])    # TensorBoard: hl/* (clearance in budget, ...)
        t0 = time.time()

        if os.path.exists(ckpt_file):
            model = SequencerDDQN.load(ckpt_stem, env=env, tensorboard_log=TB_DIR)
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
            # gamma here is only the FALLBACK for transitions without info["discount"];
            # the hier env supplies gamma^(dt/T0) per option (SMDP time discount).
            model = SequencerDDQN(SetDQNPolicy, env, gamma=FIXED_GAMMA, seed=seed,
                                  tensorboard_log=TB_DIR,
                                  policy_kwargs=make_policy_kwargs(env), **HYPERPARAMS)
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
        for p in (ckpt_file, buf_file,               # seed done -> drop its checkpoint
                  final_stem + '_bestreward.txt'):   #  ... and the best-reward sidecar
            if os.path.exists(p):
                os.remove(p)
        append_row({'seed': seed, 'train_seconds': round(train_s, 1)})
        env.close()
        print(f'[seed {seed}] TRAINED in {train_s/60:.1f} min -> {final_stem}.zip')

    print('\nALL TRAINING DONE. Now evaluate on a FRESH Gazebo:\n'
          '  python3 ~/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py')


if __name__ == '__main__':
    main()
