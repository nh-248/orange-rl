#!/usr/bin/env python3
"""
run_foliage_experiments.py

Full foliage experiment (self-contained; 22-dim obs, corridor-aware mask,
overhead feeder branches, obstacle-aware state). Writes to results_foliage_run2.csv
— a SEPARATE file, so it cannot clobber baseline/obstacle results.

Mirrors run_obstacle_experiments.py EXACTLY in model construction and
hyperparameters (MaskedDQN for masked, DQN for unmasked; same HYPERPARAMS),
so foliage results are methodologically consistent with the other runs.
Adds foliage-only pose-selection logging (ring-mapped) for the approach
figure.

Conditions (20 cells):
  gamma sweep : gamma in {0.0, 0.95}, masked, x5 seeds   = 10
  masking     : {masked, unmasked}, gamma=0.95, x5 seeds = 10

Crash-resilient: writes results after EVERY cell.
Run inside tmux. Gazebo + MoveIt up. Sleep masked.
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import os
import csv
import json
import time
import numpy as np

import torch
from stable_baselines3 import DQN
from orange_rl.masked_dqn import MaskedDQN
from orange_rl.cluster_foliage_env import ClusterFoliageEnv, RING_OF

# ── config (mirrors obstacle harness) ────────────────────────────
SEEDS           = [0, 1, 2, 3, 4]
TOTAL_TIMESTEPS = 1_000
EVAL_EPISODES   = 30
GAMMA_CONTRAST  = [0.0, 0.95]
N_ORANGES       = 5
CLUSTER_RADIUS  = 0.12

OUT_DIR  = os.path.expanduser('~/agri_ws/experiment_results')
CSV_PATH = os.path.join(OUT_DIR, 'results_foliage_run2.csv')

HYPERPARAMS = dict(
    learning_rate=1e-3,
    batch_size=32,
    buffer_size=2_000,
    learning_starts=200,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[128, 128]),
    tensorboard_log=os.path.expanduser('~/agri_ws/experiment_results/tb_foliage'),
    verbose=0,
)

CSV_KEYS = [
    'condition', 'masked', 'gamma', 'seed', 'foliage',
    'oranges_cleared_mean', 'oranges_cleared_std', 'ep_len_mean',
    'successes', 'skips', 'collisions', 'masking_overhead_s_mean',
    'train_seconds',
    'pose_counts', 'pose_success', 'pose_mean_steps',
    'ring_equatorial_chosen', 'ring_upper_chosen', 'ring_lower_chosen',
]


def make_env(masked, seed):
    env = ClusterFoliageEnv(n_oranges=N_ORANGES, cluster_radius=CLUSTER_RADIUS,
                            use_ik_mask=masked, with_foliage=True)
    env.reset(seed=seed)
    return env


def evaluate(model, env, masked, n_episodes):
    raw = env.unwrapped if hasattr(env, 'unwrapped') else env
    raw.reset_pose_counts()                       # eval-only pose distribution
    cleared, ep_lens, overheads = [], [], []
    successes = skips = collisions = 0
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            if masked:
                masks = raw.action_masks()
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
            elif isinstance(info, dict) and info.get("skipped"):
                skips += 1
            elif reward <= -9.0:
                collisions += 1
            done = terminated or truncated
        cleared.append(sum(1 for o in raw.oranges if o["picked"]))
        ep_lens.append(steps)
        overheads.append(raw.get_episode_masking_overhead())
    counts, succ, mean_steps = raw.get_pose_selection_counts()
    rings = raw.get_ring_summary()
    return dict(
        oranges_cleared_mean=float(np.mean(cleared)),
        oranges_cleared_std=float(np.std(cleared)),
        ep_len_mean=float(np.mean(ep_lens)),
        successes=int(successes), skips=int(skips), collisions=int(collisions),
        masking_overhead_s_mean=float(np.mean(overheads)) if overheads else 0.0,
        pose_counts=json.dumps(counts.tolist()),
        pose_success=json.dumps(succ.tolist()),
        pose_mean_steps=json.dumps([round(x, 2) for x in mean_steps.tolist()]),
        ring_equatorial_chosen=rings['equatorial'][0],
        ring_upper_chosen=rings['upper'][0],
        ring_lower_chosen=rings['lower'][0],
    )


def train_and_eval(condition_name, masked, gamma, seed):
    print(f'\n=== {condition_name} | gamma={gamma} | seed={seed} | FOLIAGE ===')
    env = make_env(masked, seed)
    ModelClass = MaskedDQN if masked else DQN
    model = ModelClass("MlpPolicy", env, gamma=gamma, seed=seed, **HYPERPARAMS)
    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    train_seconds = time.time() - t0
    model.save(os.path.join(OUT_DIR, f'checkpoint_{condition_name}_gamma{gamma}_seed{seed}'))   # <-- add this
    metrics = evaluate(model, env, masked=masked, n_episodes=EVAL_EPISODES)
    metrics.update(condition=condition_name, masked=masked, gamma=gamma,
                   seed=seed, foliage=True, train_seconds=round(train_seconds, 1))
    print(f'    cleared={metrics["oranges_cleared_mean"]:.2f}'
          f'±{metrics["oranges_cleared_std"]:.2f} '
          f'ep_len={metrics["ep_len_mean"]:.1f} '
          f'mask_overhead={metrics["masking_overhead_s_mean"]:.2f}s '
          f'rings[eq/up/lo]={metrics["ring_equatorial_chosen"]}/'
          f'{metrics["ring_upper_chosen"]}/{metrics["ring_lower_chosen"]}')
    try:
        env.close()
    except Exception:
        pass
    return metrics


def save_row(row):
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_KEYS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f'  [saved] {CSV_PATH}')


def load_completed_cells():
    """Return a set of (condition, gamma, seed) tuples already in the CSV,
    so a resumed run skips cells that finished before an interruption.
    Robust to a missing or partially-written file."""
    done = set()
    if not os.path.exists(CSV_PATH):
        return done
    try:
        with open(CSV_PATH, newline='') as f:
            for r in csv.DictReader(f):
                try:
                    done.add((r['condition'], float(r['gamma']), int(r['seed'])))
                except (KeyError, ValueError):
                    continue  # skip any malformed/partial row
    except Exception as e:
        print(f'  [resume] could not read existing CSV ({e}); starting fresh')
    return done


def run_or_skip(done, condition_name, masked, gamma, seed):
    """Run one cell unless it's already completed (resume support)."""
    key = (condition_name, float(gamma), int(seed))
    if key in done:
        print(f'  [skip — already done] {condition_name} gamma={gamma} seed={seed}')
        return None
    row = train_and_eval(condition_name, masked=masked, gamma=gamma, seed=seed)
    save_row(row)
    return row


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    done = load_completed_cells()
    if done:
        print(f'[resume] {len(done)} cell(s) already completed — will skip them.')
    ran = 0

    # ---- HEADLINE: gamma contrast WITH foliage (masked) ----
    print('\n########## FOLIAGE — gamma=0.0 vs gamma=0.95 (masked) ##########')
    for gamma in GAMMA_CONTRAST:
        for seed in SEEDS:
            if run_or_skip(done, f'fol_gamma_{gamma}', True, gamma, seed):
                ran += 1

    # ---- SECONDARY: masked vs unmasked WITH foliage (gamma=0.95) ----
    print('\n########## FOLIAGE — masked vs unmasked (gamma=0.95) ##########')
    for seed in SEEDS:
        if run_or_skip(done, 'fol_masked', True, 0.95, seed):
            ran += 1
    for seed in SEEDS:
        if run_or_skip(done, 'fol_unmasked', False, 0.95, seed):
            ran += 1

    print(f'\nALL DONE. Ran {ran} new cell(s) this session -> {CSV_PATH}')


if __name__ == '__main__':
    main()
