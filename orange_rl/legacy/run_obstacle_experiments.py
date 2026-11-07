#!/usr/bin/env python3
"""
run_obstacle_experiments.py

Obstacle experiment — SEPARATE from run_experiments.py so the validated
baseline harness is untouched. Runs the cluster env WITH a branch
obstacle (ClusterObstacleEnv), over 5 seeds.

HEADLINE COMPARISON: gamma=0.0 vs gamma=0.95, WITH obstacle.
This tests the key hypothesis: does occlusion make foresight (and hence
the DQN over a myopic classifier) start to matter for CLEARING, given
that in the obstacle-free baseline gamma had no measurable effect?

Also runs masked vs unmasked WITH obstacle, to confirm masking still
helps (and likely helps more) under occlusion.

Saves to a SEPARATE results file so it can't clobber the baseline:
  ~/agri_ws/experiment_results/results_obstacle_n5_r012.csv (+ .json)

Launch order (relaunch Gazebo + MoveIt FRESH before a long run):
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 run_obstacle_experiments.py           (full)
      python3 run_obstacle_experiments.py --smoke   (one short cell)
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

from orange_rl.legacy.cluster_obstacle_env import ClusterObstacleEnv
from orange_rl.masked_dqn import MaskedDQN

SMOKE = '--smoke' in sys.argv

# ─────────────────────────── CONFIG ───────────────────────────
SEEDS              = [0, 1, 2, 3, 4]
TOTAL_TIMESTEPS    = 1_000
EVAL_EPISODES      = 30
N_ORANGES          = 5
CLUSTER_RADIUS     = 0.12
N_OBSTACLES        = 1              # one branch (density-scaling is future work)

GAMMA_CONTRAST     = [0.0, 0.95]

HYPERPARAMS = dict(
    learning_rate=1e-3,
    batch_size=32,
    buffer_size=2_000,
    learning_starts=200,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[128, 128]),
    tensorboard_log=os.path.expanduser('~/agri_ws/experiment_results/tb_obstacle'),
    verbose=0,
)

OUT_DIR = os.path.expanduser('~/agri_ws/experiment_results')
os.makedirs(OUT_DIR, exist_ok=True)
CSV_PATH  = os.path.join(OUT_DIR, 'results_obstacle_n5_r012.csv')
JSON_PATH = os.path.join(OUT_DIR, 'results_obstacle_n5_r012.json')

if SMOKE:
    SEEDS = [0]
    TOTAL_TIMESTEPS = 300
    EVAL_EPISODES = 5
    print('### SMOKE MODE (obstacle): 1 seed, 300 steps, 5 eval episodes ###')


def set_global_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(seed, use_ik_mask):
    env = ClusterObstacleEnv(n_oranges=N_ORANGES, cluster_radius=CLUSTER_RADIUS,
                             use_ik_mask=use_ik_mask, with_obstacle=True,
                             n_obstacles=N_OBSTACLES)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def evaluate(model, env, masked, n_episodes):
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
        successes=successes, skips=skips, collisions=collisions,
        masking_overhead_s_mean=float(np.mean(overheads)),
        per_episode_cleared=cleared,
    )


def train_and_eval(condition_name, masked, gamma, seed):
    print(f'\n=== {condition_name} | gamma={gamma} | seed={seed} | OBSTACLE ===')
    set_global_seeds(seed)
    env = make_env(seed, use_ik_mask=masked)
    ModelClass = MaskedDQN if masked else DQN
    model = ModelClass("MlpPolicy", env, gamma=gamma, seed=seed, **HYPERPARAMS)
    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    train_s = time.time() - t0
    metrics = evaluate(model, env, masked=masked, n_episodes=EVAL_EPISODES)
    metrics.update(condition=condition_name, masked=masked, gamma=gamma,
                   seed=seed, train_seconds=train_s, obstacle=True)
    env.close()
    print(f'    cleared={metrics["oranges_cleared_mean"]:.2f}'
          f'±{metrics["oranges_cleared_std"]:.2f} '
          f'ep_len={metrics["ep_len_mean"]:.2f} '
          f'mask_overhead={metrics["masking_overhead_s_mean"]:.2f}s '
          f'train={train_s:.0f}s')
    return metrics


def save(results):
    with open(JSON_PATH, 'w') as f:
        json.dump(results, f, indent=2)
    keys = ['condition', 'masked', 'gamma', 'seed', 'obstacle',
            'oranges_cleared_mean', 'oranges_cleared_std', 'ep_len_mean',
            'successes', 'skips', 'collisions', 'masking_overhead_s_mean',
            'train_seconds']
    with open(CSV_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f'\n[saved] {CSV_PATH}  ({len(results)} rows)')

CSV_NAME = 'results_obstacle_n5_r012.csv'


def load_completed_cells():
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
        print(f'  [resume] could not read CSV ({e}); starting fresh')
    return done


def load_existing_rows():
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
    key = (condition_name, float(gamma), int(seed))
    if key in done:
        print(f'  [skip — already done] {condition_name} gamma={gamma} seed={seed}')
        return False
    row = train_and_eval(condition_name, masked=masked, gamma=gamma, seed=seed)
    results.append(row)
    save(results)
    return True

def main():
    rclpy.init()
    done = load_completed_cells()
    results = load_existing_rows()
    if done:
        print(f'[resume] {len(done)} cell(s) already completed — will skip them.')
    grand_t0 = time.time()

    # ---- HEADLINE: gamma contrast WITH obstacle (masked) ----
    print('\n########## OBSTACLE — gamma=0.0 vs gamma=0.95 (masked) ##########')
    for gamma in GAMMA_CONTRAST:
        for seed in SEEDS:
            run_or_skip(done, results, f'obs_gamma_{gamma}', True, gamma, seed)
        if SMOKE:
            break

    # ---- SECONDARY: masked vs unmasked WITH obstacle (gamma=0.95) ----
    if not SMOKE:
        print('\n########## OBSTACLE — masked vs unmasked ##########')
        for seed in SEEDS:
            run_or_skip(done, results, 'obs_masked',   True,  0.95, seed)
            run_or_skip(done, results, 'obs_unmasked', False, 0.95, seed)

    save(results)
    print(f'\nALL DONE in {(time.time()-grand_t0)/60:.1f} min. '
          f'{len(results)} (condition,seed) cells.')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
