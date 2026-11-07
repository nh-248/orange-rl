#!/usr/bin/env python3
"""
run_experiments.py

One script for the whole week of trials. Runs experiments in PRIORITY
ORDER so that if you run out of time, the most important results are
already on disk:

  CORE (always runs):
    1. Masked vs Unmasked ablation, over SEEDS
    2. gamma = 0.0 vs gamma = 0.95 contrast, over SEEDS

  OPTIONAL (only if RUN_FULL_SWEEP = True):
    3. Full gamma sweep [0.0, 0.5, 0.9, 0.99, 1.0], over SEEDS

  SMOKE (python3 run_experiments.py --smoke):
    1 masked cell, 300 steps, 5 eval episodes -- to MEASURE wall-clock
    before committing the week.

Results are saved after EVERY cell to results.json / results_baseline_n5_r012.csv.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 run_experiments.py          (full)
      python3 run_experiments.py --smoke  (one short cell)
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import os
import sys
import csv
import json
import time
import numpy as np
import rclpy
import torch

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv
from orange_rl.masked_dqn import MaskedDQN

SMOKE = '--smoke' in sys.argv

# ─────────────────────────── CONFIG ───────────────────────────
SEEDS              = [0, 1, 2, 3, 4]      # bump to [0,1,2,3,4] if time allows
TOTAL_TIMESTEPS    = 1_000          # per training run
EVAL_EPISODES      = 30             # per trained model
N_ORANGES          = 5
CLUSTER_RADIUS     = 0.12

RUN_FULL_SWEEP     = False          # flip True only if there are spare cycles
GAMMA_CONTRAST     = [0.0, 0.95]
GAMMA_FULL_SWEEP   = [0.0, 0.5, 0.9, 0.99, 1.0]

# DQN hyperparameters (shared across all conditions for fair comparison)
HYPERPARAMS = dict(
    learning_rate=1e-3,
    batch_size=32,
    buffer_size=2_000,
    learning_starts=200,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[128, 128]),
    tensorboard_log=os.path.expanduser('~/agri_ws/experiment_results/tb'),
    verbose=0,
)

OUT_DIR = os.path.expanduser('~/agri_ws/experiment_results')
os.makedirs(OUT_DIR, exist_ok=True)

# Smoke mode override: ONE short cell, just to measure wall-clock.
if SMOKE:
    SEEDS = [0]
    TOTAL_TIMESTEPS = 300
    EVAL_EPISODES = 5
    RUN_FULL_SWEEP = False
    print('### SMOKE MODE: 1 seed, 300 steps, 5 eval episodes ###')


# ─────────────────────── helper: one run ──────────────────────
def set_global_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(seed, use_ik_mask):
    env = ClusterOrangeApproachEnv(n_oranges=N_ORANGES, cluster_radius=CLUSTER_RADIUS,
                                   use_ik_mask=use_ik_mask)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def evaluate(model, env, masked, n_episodes):
    """Run n_episodes greedily and return per-episode metrics."""
    cleared, ep_lens, overheads = [], [], []
    successes = skips = collisions = 0

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            if masked:
                masks = env.unwrapped.action_masks()
                obs_t = torch.as_tensor(obs).float().unsqueeze(0)
                with torch.no_grad():
                    q = model.policy.q_net(obs_t).numpy()[0]
                q[~masks] = -1e9
                action = int(np.argmax(q))
            else:
                action, _ = model.predict(obs, deterministic=True)
                action = int(action)

            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            if reward >= 9.0:
                successes += 1
            elif info.get("skipped"):
                skips += 1
            elif reward <= -9.0:
                collisions += 1
            done = terminated or truncated

        n_picked = sum(1 for o in env.unwrapped.oranges if o["picked"])
        cleared.append(n_picked)
        ep_lens.append(steps)
        overheads.append(env.unwrapped.get_episode_masking_overhead())

    return dict(
        oranges_cleared_mean=float(np.mean(cleared)),
        oranges_cleared_std=float(np.std(cleared)),
        ep_len_mean=float(np.mean(ep_lens)),
        successes=successes,
        skips=skips,
        collisions=collisions,
        masking_overhead_s_mean=float(np.mean(overheads)),
        per_episode_cleared=cleared,
    )


def train_and_eval(condition_name, masked, gamma, seed):
    """One full (condition, seed) cell: fresh env+model, train, evaluate."""
    print(f'\n=== {condition_name} | gamma={gamma} | seed={seed} ===')
    set_global_seeds(seed)
    env = make_env(seed, use_ik_mask=masked)

    ModelClass = MaskedDQN if masked else DQN
    model = ModelClass("MlpPolicy", env, gamma=gamma, seed=seed, **HYPERPARAMS)

    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    train_s = time.time() - t0
    
    model.save(os.path.join(OUT_DIR, f'checkpoint_{condition_name}_gamma{gamma}_seed{seed}'))

    #metrics = evaluate(model, env, masked=masked, n_episodes=EVAL_EPISODES)
    

    metrics = evaluate(model, env, masked=masked, n_episodes=EVAL_EPISODES)
    metrics.update(condition=condition_name, masked=masked, gamma=gamma,
                   seed=seed, train_seconds=train_s)
    env.close()

    print(f'    cleared={metrics["oranges_cleared_mean"]:.2f}'
          f'±{metrics["oranges_cleared_std"]:.2f} '
          f'ep_len={metrics["ep_len_mean"]:.2f} '
          f'mask_overhead={metrics["masking_overhead_s_mean"]:.2f}s '
          f'train={train_s:.0f}s')
    return metrics


def save(results):
    with open(os.path.join(OUT_DIR, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    keys = ['condition', 'masked', 'gamma', 'seed', 'oranges_cleared_mean',
            'oranges_cleared_std', 'ep_len_mean', 'successes', 'skips',
            'collisions', 'masking_overhead_s_mean', 'train_seconds']
    with open(os.path.join(OUT_DIR, 'results_baseline_n5_r012.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f'\n[saved] {OUT_DIR}/results.json and results_baseline_n5_r012.csv  ({len(results)} rows)')
    
#----------------------------------------------
CSV_NAME = 'results_baseline_n5_r012.csv'


def load_completed_cells():
    """Set of (condition, gamma, seed) already in the CSV, so a resumed run
    skips cells that finished before an interruption."""
    import os, csv
    done = set()
    path = os.path.join(OUT_DIR, CSV_NAME)
    if not os.path.exists(path):
        return done
    try:
        with open(path, newline='') as f:
            for r in csv.DictReader(f):
                try:
                    done.add((r['condition'], float(r['gamma']), int(r['seed'])))
                except (KeyError, ValueError):
                    continue
    except Exception as e:
        print(f'  [resume] could not read existing CSV ({e}); starting fresh')
    return done


def load_existing_rows():
    """Load already-completed rows back into `results` so save() rewrites the
    full set (this harness rewrites the CSV from the in-memory list)."""
    import os, csv
    path = os.path.join(OUT_DIR, CSV_NAME)
    rows = []
    if not os.path.exists(path):
        return rows
    try:
        with open(path, newline='') as f:
            for r in csv.DictReader(f):
                rows.append(dict(r))
    except Exception:
        pass
    return rows


def run_or_skip(done, results, condition_name, masked, gamma, seed):
    """Run one cell unless already completed. Appends to `results` and saves."""
    key = (condition_name, float(gamma), int(seed))
    if key in done:
        print(f'  [skip — already done] {condition_name} gamma={gamma} seed={seed}')
        return False
    row = train_and_eval(condition_name, masked=masked, gamma=gamma, seed=seed)
    results.append(row)
    save(results)
    return True    


# ─────────────────────────── main ─────────────────────────────
def main():
    rclpy.init()
    results=[]
    done = load_completed_cells()
    results = load_existing_rows()          # keep prior cells (save() rewrites all)
    if done:
        print(f'[resume] {len(done)} cell(s) already completed — will skip them.')

    grand_t0 = time.time()

    # ---- EXPERIMENT 1 (CORE): masked vs unmasked, fixed gamma=0.95 ----
    print('\n########## CORE 1: MASKED vs UNMASKED ##########')
    for seed in SEEDS:
        run_or_skip(done, results, 'masked',   True,  0.95, seed)
        if SMOKE:
            break
        run_or_skip(done, results, 'unmasked', False, 0.95, seed)

    # ---- EXPERIMENT 2 (CORE): gamma contrast, masked ----
    if not SMOKE:
        print('\n########## CORE 2: gamma=0.0 vs gamma=0.95 ##########')
        for gamma in GAMMA_CONTRAST:
            for seed in SEEDS:
                run_or_skip(done, results, f'gamma_{gamma}', True, gamma, seed)

    # ---- EXPERIMENT 3 (OPTIONAL): full gamma sweep ----
    if RUN_FULL_SWEEP:
        print('\n########## OPTIONAL: FULL gamma SWEEP ##########')
        for gamma in GAMMA_FULL_SWEEP:
            if gamma in GAMMA_CONTRAST:
                continue
            for seed in SEEDS:
                run_or_skip(done, results, f'gamma_{gamma}', True, gamma, seed)

    save(results)
    print(f'\nALL DONE in {(time.time()-grand_t0)/60:.1f} min. '
          f'{len(results)} (condition,seed) cells.')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
