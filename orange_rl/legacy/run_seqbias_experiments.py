#!/usr/bin/env python3
"""
run_seqbias_experiments.py

Phase 2a ablation: sweeps occlusion_lambda (the sequencing-bias weight in
ClusterFoliageSeqBiasEnv) across seeds, with masking and gamma held fixed
at their already-validated values (use_ik_mask=True, gamma=0.95) -- so any
difference observed is attributable to LAMBDA alone, isolating the effect
of occlusion-aware sequencing from the effects already characterized in
the masking/gamma ablations.

Mirrors run_experiments.py's structure deliberately: same resume-on-
restart logic, same per-cell-save behaviour, same CSV write pattern --
so this harness behaves identically to the one you already trust, just
pointed at a different sweep axis. run_experiments.py, the base env, and
the foliage env are NOT touched by this script.

  CORE (always runs):
    LAMBDA sweep [0.0, 0.25, 0.5, 1.0], over SEEDS, masked=True, gamma=0.95
    (LAMBDA=0.0 is the built-in sanity/control cell -- should reproduce
    your existing masked-foliage results at gamma=0.95 closely, since it's
    an exact no-op override of nearest-first selection.)

  SMOKE (python3 run_seqbias_experiments.py --smoke):
    1 seed, 1 lambda value, 300 steps, 5 eval episodes -- measure
    wall-clock before committing the full sweep.

Results are saved after EVERY cell to results_seqbias.json /
results_seqbias_lambda_sweep.csv, in ~/agri_ws/experiment_results/
(same directory as your existing results, different filename).

Launch order (identical to run_experiments.py):
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true launch_servo:=false
  T3: python3 run_seqbias_experiments.py          (full)
      python3 run_seqbias_experiments.py --smoke  (one short cell)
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

from stable_baselines3.common.monitor import Monitor

from orange_rl.legacy.cluster_foliage_seqbias_env import ClusterFoliageSeqBiasEnv
from orange_rl.masked_dqn import MaskedDQN

SMOKE = '--smoke' in sys.argv

# ─────────────────────────── CONFIG ───────────────────────────
SEEDS               = [0, 1, 2, 3, 4]
LAMBDA_VALUES        = [0.0, 0.25, 0.5, 1.0]   # 0.0 = built-in control cell
FIXED_GAMMA          = 0.95     # already-validated value; not swept here
TOTAL_TIMESTEPS      = 1_000    # matches run_experiments.py
EVAL_EPISODES        = 30       # matches run_experiments.py
N_ORANGES            = 5
CLUSTER_RADIUS       = 0.12

# DQN hyperparameters -- identical to run_experiments.py, for direct
# comparability against your existing masked/foliage results
HYPERPARAMS = dict(
    learning_rate=1e-3,
    batch_size=32,
    buffer_size=2_000,
    learning_starts=200,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[128, 128]),
#    tensorboard_log=os.path.expanduser('~/agri_ws/experiment_results/tb'),
    verbose=0,
)

OUT_DIR = os.path.expanduser('~/agri_ws/experiment_results')
os.makedirs(OUT_DIR, exist_ok=True)
CSV_NAME = 'results_seqbias_lambda_sweep.csv'

if SMOKE:
    SEEDS = [0]
    LAMBDA_VALUES = [0.5]
    TOTAL_TIMESTEPS = 300
    EVAL_EPISODES = 5
    print('### SMOKE MODE: 1 seed, lambda=0.5, 300 steps, 5 eval episodes ###')


# ─────────────────────── helper: one run ──────────────────────
def set_global_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(seed, occlusion_lambda):
    env = ClusterFoliageSeqBiasEnv(
        n_oranges=N_ORANGES, cluster_radius=CLUSTER_RADIUS,
        use_ik_mask=True, with_foliage=True,
        occlusion_lambda=occlusion_lambda,
    )
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def evaluate(model, env, n_episodes):
    """Run n_episodes greedily (masked exploitation) and return
    per-episode metrics. Masking is always on in this sweep, so this
    mirrors the `masked=True` branch of run_experiments.py's evaluate()."""
    cleared, ep_lens, overheads = [], [], []
    successes = skips = collisions = 0

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            masks = env.unwrapped.action_masks()
            obs_t = torch.as_tensor(obs).float().unsqueeze(0)
            with torch.no_grad():
                q = model.policy.q_net(obs_t).numpy()[0]
            q[~masks] = -1e9
            action = int(np.argmax(q))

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


def train_and_eval(occlusion_lambda, seed):
    """One full (lambda, seed) cell: fresh env+model, train, evaluate."""
    print(f'\n=== lambda={occlusion_lambda} | gamma={FIXED_GAMMA} | seed={seed} ===')
    set_global_seeds(seed)
    env = make_env(seed, occlusion_lambda=occlusion_lambda)

    tb_path = os.path.join(OUT_DIR, f'tb_lambda{occlusion_lambda}_g{FIXED_GAMMA}_s{seed}')
    model = MaskedDQN("MlpPolicy", env, gamma=FIXED_GAMMA, seed=seed,
                       tensorboard_log=tb_path, **HYPERPARAMS)

    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    train_s = time.time() - t0

    metrics = evaluate(model, env, n_episodes=EVAL_EPISODES)
    metrics.update(occlusion_lambda=occlusion_lambda, gamma=FIXED_GAMMA,
                    seed=seed, train_seconds=train_s)
    env.close()

    print(f'    cleared={metrics["oranges_cleared_mean"]:.2f}'
          f'±{metrics["oranges_cleared_std"]:.2f} '
          f'ep_len={metrics["ep_len_mean"]:.2f} '
          f'mask_overhead={metrics["masking_overhead_s_mean"]:.2f}s '
          f'train={train_s:.0f}s')
    return metrics


def save(results):
    with open(os.path.join(OUT_DIR, 'results_seqbias.json'), 'w') as f:
        json.dump(results, f, indent=2)
    keys = ['occlusion_lambda', 'gamma', 'seed', 'oranges_cleared_mean',
             'oranges_cleared_std', 'ep_len_mean', 'successes', 'skips',
             'collisions', 'masking_overhead_s_mean', 'train_seconds']
    with open(os.path.join(OUT_DIR, CSV_NAME), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f'\n[saved] {OUT_DIR}/results_seqbias.json and {CSV_NAME}  ({len(results)} rows)')


# ─────────────────── resume support (same pattern as run_experiments.py) ───────────────────
def load_completed_cells():
    """Set of (occlusion_lambda, seed) already in the CSV, so a resumed
    run skips cells that finished before an interruption."""
    done = set()
    path = os.path.join(OUT_DIR, CSV_NAME)
    if not os.path.exists(path):
        return done
    try:
        with open(path, newline='') as f:
            for r in csv.DictReader(f):
                try:
                    done.add((float(r['occlusion_lambda']), int(r['seed'])))
                except (KeyError, ValueError):
                    continue
    except Exception as e:
        print(f'  [resume] could not read existing CSV ({e}); starting fresh')
    return done


def load_existing_rows():
    """Load already-completed rows back into `results` so save() rewrites
    the full set (this harness rewrites the CSV from the in-memory list,
    same as run_experiments.py)."""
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


def run_or_skip(done, results, occlusion_lambda, seed):
    """Run one cell unless already completed. Appends to `results` and saves."""
    key = (float(occlusion_lambda), int(seed))
    if key in done:
        print(f'  [skip — already done] lambda={occlusion_lambda} seed={seed}')
        return False
    row = train_and_eval(occlusion_lambda, seed)
    results.append(row)
    save(results)
    return True


# ─────────────────────────── main ─────────────────────────────
def main():
    rclpy.init()
    done = load_completed_cells()
    results = load_existing_rows()
    if done:
        print(f'[resume] {len(done)} cell(s) already completed — will skip them.')

    grand_t0 = time.time()

    print('\n########## PHASE 2a: OCCLUSION-LAMBDA SWEEP ##########')
    for occlusion_lambda in LAMBDA_VALUES:
        for seed in SEEDS:
            run_or_skip(done, results, occlusion_lambda, seed)
            if SMOKE:
                break
        if SMOKE:
            break

    save(results)
    print(f'\nALL DONE in {(time.time()-grand_t0)/60:.1f} min. '
          f'{len(results)} (lambda,seed) cells.')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
