#!/usr/bin/env python3
"""
run_fulltree_seqbias_experiments.py

Phase 2a ablation for the FULL-TREE env: sweeps occlusion_lambda (the
sequencing-bias weight in ClusterFullTreeSeqBiasEnv) across seeds, with
masking and gamma held fixed at their validated values (use_ik_mask=True,
gamma=0.95) -- so any difference observed is attributable to LAMBDA alone.
This is the cheap heuristic pre-test of "does occlusion-aware sequencing
help on the botanical tree?" BEFORE building the learned sequencer
(hierarchical-DQN layer 1).

Mirrors run_seqbias_experiments.py (the foliage version) deliberately:
same resume-on-restart logic, same per-cell save, same CSV pattern -- just
pointed at ClusterFullTreeSeqBiasEnv and different output filenames. The
base full-tree env and the foliage runner are NOT touched.

WHAT'S DIFFERENT FROM THE FOLIAGE RUNNER:
  - Env: ClusterFullTreeSeqBiasEnv (trunk -> primaries -> feeders -> fruit;
    occlusion proxy = distance to trunk + primaries, see that class).
  - Metric: the tree's orange COUNT varies per episode (unlike foliage's
    fixed 5), so we report a normalized CLEARANCE RATE (total picked / total
    spawned) alongside the raw cleared count. The rate is the headline number
    for comparing LAMBDA cells fairly.

  CORE (always runs):
    LAMBDA sweep [0.0, 0.25, 0.5, 1.0], over SEEDS, masked=True, gamma=0.95
    (LAMBDA=0.0 is the control cell -- an exact no-op override of the base
    full-tree nearest-first selection.)

  SMOKE (python3 run_fulltree_seqbias_experiments.py --smoke):
    1 seed, 1 lambda, 300 steps, 5 eval episodes -- measure wall-clock first.
    (Full-tree resets are slower + retry-on-zero, so time the smoke cell
    before committing the full sweep.)

  QUICK (python3 run_fulltree_seqbias_experiments.py --quick):
    3 seeds x lambda [0.0, 0.5, 1.0] = 9 cells, full 2000 steps -- control +
    two bias levels, sized to fit ~one overnight run. A strict subset of the
    full grid (same results CSV), so a later full run resumes past these cells.

Results saved after EVERY cell to results_fulltree_seqbias.json /
results_fulltree_seqbias_lambda_sweep.csv in ~/agri_ws/experiment_results/.

Launch order (identical to run_seqbias_experiments.py):
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true launch_servo:=false
  T3: python3 run_fulltree_seqbias_experiments.py          (full, 20 cells)
      python3 run_fulltree_seqbias_experiments.py --quick  (9-cell overnight grid)
      python3 run_fulltree_seqbias_experiments.py --smoke  (one short timing cell)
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

from orange_rl.cluster_full_tree_seqbias_env import ClusterFullTreeSeqBiasEnv
from orange_rl.masked_dqn import MaskedDQN

SMOKE = '--smoke' in sys.argv
QUICK = '--quick' in sys.argv   # trimmed grid: 3 seeds x 3 lambda = 9 cells (~one night)

# ─────────────────────────── CONFIG ───────────────────────────
SEEDS               = [0, 1, 2, 3, 4]
LAMBDA_VALUES        = [0.0, 0.25, 0.5, 1.0]   # 0.0 = built-in control cell
FIXED_GAMMA          = 0.95     # already-validated value; not swept here
TOTAL_TIMESTEPS      = 2_000    # raised from 1000 -- 1k underfit per the TensorBoard
                                # curves. Still modest for DQN; raise further if needed.
EVAL_EPISODES        = 30
N_ORANGES            = 5        # only used by the with_foliage=False fallback path;
CLUSTER_RADIUS       = 0.12     # ignored in tree mode (orange count is DERIVED)
EVAL_SEED_BASE       = 9_000    # eval episodes use FIXED seeds (EVAL_SEED_BASE+ep) so
                                # EVERY (lambda, seed) cell is graded on the SAME held-out
                                # clusters -> a paired comparison. lambda only changes the
                                # pick ORDER, not which tree spawns, so the clusters match
                                # exactly and cluster-difficulty noise cancels between cells.

# DQN hyperparameters -- identical to run_seqbias_experiments.py for
# direct comparability against the foliage sweep
HYPERPARAMS = dict(
    learning_rate=1e-3,
    batch_size=32,
    buffer_size=2_000,
    learning_starts=200,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=0,
)

OUT_DIR = os.path.expanduser('~/agri_ws/experiment_results')
os.makedirs(OUT_DIR, exist_ok=True)
CSV_NAME = 'results_fulltree_seqbias_lambda_sweep.csv'
JSON_NAME = 'results_fulltree_seqbias.json'

# Dedicated TensorBoard dir for THIS sweep ONLY, kept separate from every other
# experiment's logs. Point `tensorboard --logdir` HERE and you'll see just these
# runs -- not the ~50 old DQN runs that used to pile onto one graph. Each cell
# writes a cleanly-named run (lambda{L}_seed{S}), so in TensorBoard's run selector
# you can tick exactly ONE to view it in isolation (or a few to compare λ curves).
TB_DIR = os.path.join(OUT_DIR, 'tb_fulltree_seqbias')
os.makedirs(TB_DIR, exist_ok=True)

if SMOKE:
    SEEDS = [0]
    LAMBDA_VALUES = [0.5]
    TOTAL_TIMESTEPS = 300
    EVAL_EPISODES = 5
    print('### SMOKE MODE: 1 seed, lambda=0.5, 300 steps, 5 eval episodes ###')
elif QUICK:
    # Trimmed grid: control + two bias levels x 3 seeds = 9 cells, full 2000
    # timesteps. Sized to fit ~one night. A strict subset of the full grid that
    # writes to the SAME results CSV, so a later full run resumes and skips
    # these 9 cells (no wasted work).
    SEEDS = [0, 1, 2]
    LAMBDA_VALUES = [0.0, 0.5, 1.0]
    print('### QUICK MODE: 3 seeds x lambda[0.0, 0.5, 1.0] = 9 cells '
          '(2000 steps each) ###')


# ─────────────────────── helper: one run ──────────────────────
def set_global_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(seed, occlusion_lambda):
    env = ClusterFullTreeSeqBiasEnv(
        n_oranges=N_ORANGES, cluster_radius=CLUSTER_RADIUS,
        use_ik_mask=True, with_foliage=True,
        occlusion_lambda=occlusion_lambda,
    )
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def evaluate(model, env, n_episodes):
    """Run n_episodes greedily (masked exploitation) on FIXED-seed clusters and
    return size-normalized metrics. Cluster size varies per episode, so the
    headline is the per-episode CLEARANCE % (each cluster weighted equally),
    with std; plus fully-cleared fraction, average episode length, and per-
    episode skip/collision rates."""
    cleared, spawned, ep_lens, overheads = [], [], [], []
    reachable, cleared_reachable = [], []
    fully = 0
    successes = skips = collisions = 0

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)   # FIXED held-out clusters
        n_spawn = len(env.unwrapped.oranges)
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
        proxy = getattr(env.unwrapped, "REACH_PROXY", 0.85)
        n_reach = sum(1 for o in env.unwrapped.oranges
                      if np.linalg.norm(o["pos"]) <= proxy)
        n_pick_reach = sum(1 for o in env.unwrapped.oranges
                           if o["picked"] and np.linalg.norm(o["pos"]) <= proxy)
        cleared.append(n_picked)
        spawned.append(n_spawn)
        reachable.append(n_reach)
        cleared_reachable.append(n_pick_reach)
        ep_lens.append(steps)
        overheads.append(env.unwrapped.get_episode_masking_overhead())
        if n_spawn > 0 and n_picked == n_spawn:
            fully += 1

    total_spawn = sum(spawned)
    clearance_rate = (sum(cleared) / total_spawn) if total_spawn else 0.0
    # per-episode clearance rates over episodes that actually had fruit
    ep_rates = [c / s for c, s in zip(cleared, spawned) if s > 0]
    n_valid = len(ep_rates)
    # REACHABLE clearance: of the in-reach fruit, how many were picked. This is
    # the POLICY-QUALITY metric -- overall clearance is capped by the reachable
    # fraction (unreachable fruit can never be picked), so it saturates; this one
    # has full 0-1 headroom for training / lambda to move.
    total_reach = sum(reachable)
    reachable_clearance = (sum(cleared_reachable) / total_reach) if total_reach else 0.0
    reach_ep_rates = [cr / r for cr, r in zip(cleared_reachable, reachable) if r > 0]
    return dict(
        # HEADLINE: per-cluster clearance %, each cluster weighted equally
        mean_episode_clearance=float(np.mean(ep_rates)) if ep_rates else 0.0,
        std_episode_clearance=float(np.std(ep_rates)) if ep_rates else 0.0,
        clearance_rate=float(clearance_rate),          # size-weighted (pooled) alt
        # REACHABLE clearance (policy metric -- has headroom)
        mean_episode_reachable_clearance=float(np.mean(reach_ep_rates)) if reach_ep_rates else 0.0,
        reachable_clearance=float(reachable_clearance),
        oranges_reachable_mean=float(np.mean(reachable)) if reachable else 0.0,
        fully_cleared_frac=float(fully / n_valid) if n_valid else 0.0,
        ep_len_mean=float(np.mean(ep_lens)),
        ep_len_std=float(np.std(ep_lens)),
        skips_per_episode=float(skips / n_episodes),
        collisions_per_episode=float(collisions / n_episodes),
        oranges_cleared_mean=float(np.mean(cleared)),
        oranges_spawned_mean=float(np.mean(spawned)),
        successes=successes,
        skips=skips,
        collisions=collisions,
        masking_overhead_s_mean=float(np.mean(overheads)),
        per_episode_cleared=cleared,
        per_episode_spawned=spawned,
    )


def train_and_eval(occlusion_lambda, seed):
    """One full (lambda, seed) cell: fresh env+model, train, evaluate."""
    print(f'\n=== lambda={occlusion_lambda} | gamma={FIXED_GAMMA} | seed={seed} ===')
    set_global_seeds(seed)
    env = make_env(seed, occlusion_lambda=occlusion_lambda)

    # One cleanly-named run directory per cell under the dedicated TB_DIR, so
    # each cell is its OWN TensorBoard run (tick one to isolate it). SB3 appends
    # a "_1" suffix, giving e.g. TB_DIR/lambda0.0_seed0_1.
    run_name = f'lambda{occlusion_lambda}_seed{seed}'
    model = MaskedDQN("MlpPolicy", env, gamma=FIXED_GAMMA, seed=seed,
                       tensorboard_log=TB_DIR, **HYPERPARAMS)

    t0 = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, tb_log_name=run_name)
    train_s = time.time() - t0

    metrics = evaluate(model, env, n_episodes=EVAL_EPISODES)
    metrics.update(occlusion_lambda=occlusion_lambda, gamma=FIXED_GAMMA,
                    seed=seed, train_seconds=train_s)
    env.close()

    print(f'    clearance={100*metrics["mean_episode_clearance"]:.0f}%'
          f'±{100*metrics["std_episode_clearance"]:.0f} '
          f'reachable={100*metrics["mean_episode_reachable_clearance"]:.0f}% '
          f'fully={100*metrics["fully_cleared_frac"]:.0f}% '
          f'ep_len={metrics["ep_len_mean"]:.1f} '
          f'skips/ep={metrics["skips_per_episode"]:.1f} '
          f'coll/ep={metrics["collisions_per_episode"]:.2f} train={train_s:.0f}s')
    return metrics


def save(results):
    with open(os.path.join(OUT_DIR, JSON_NAME), 'w') as f:
        json.dump(results, f, indent=2)
    keys = ['occlusion_lambda', 'gamma', 'seed',
             'mean_episode_clearance', 'std_episode_clearance', 'clearance_rate',
             'mean_episode_reachable_clearance', 'reachable_clearance',
             'fully_cleared_frac', 'ep_len_mean', 'ep_len_std',
             'skips_per_episode', 'collisions_per_episode',
             'oranges_cleared_mean', 'oranges_spawned_mean', 'oranges_reachable_mean',
             'masking_overhead_s_mean', 'train_seconds']
    with open(os.path.join(OUT_DIR, CSV_NAME), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f'\n[saved] {OUT_DIR}/{JSON_NAME} and {CSV_NAME}  ({len(results)} rows)')


# ─────────────────── resume support (same pattern as run_seqbias_experiments.py) ───────────────────
def load_completed_cells():
    """Set of (occlusion_lambda, seed) already in the CSV, so a resumed run
    skips cells that finished before an interruption."""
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
    """Load completed rows back into `results` so save() rewrites the full set."""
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


def summarize_by_lambda(results):
    """Aggregate the per-(lambda,seed) rows into the per-LAMBDA table you'd put
    in the thesis: mean +/- std ACROSS SEEDS of the headline metrics. Prints it
    and saves results_fulltree_seqbias_by_lambda.csv."""
    from collections import defaultdict
    by = defaultdict(list)
    for r in results:
        try:
            by[float(r['occlusion_lambda'])].append(r)
        except (KeyError, ValueError):
            continue

    def agg(rows, key):
        vals = [float(x[key]) for x in rows if key in x and x[key] not in ('', None)]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (0.0, 0.0)

    print('\n===== PER-LAMBDA SUMMARY (mean +/- std across seeds) =====')
    print(f'{"lambda":>7} {"overall %":>15} {"reachable %":>16} {"ep_len":>8} '
          f'{"skips/ep":>9} {"n":>3}')
    rows_out = []
    for lam in sorted(by):
        rows = by[lam]
        cl_m, cl_s = agg(rows, 'mean_episode_clearance')
        rc_m, rc_s = agg(rows, 'mean_episode_reachable_clearance')
        fu_m, _    = agg(rows, 'fully_cleared_frac')
        el_m, _    = agg(rows, 'ep_len_mean')
        sk_m, _    = agg(rows, 'skips_per_episode')
        co_m, _    = agg(rows, 'collisions_per_episode')
        print(f'{lam:>7.2f} {100*cl_m:>6.1f} +/-{100*cl_s:>4.1f}   '
              f'{100*rc_m:>6.1f} +/-{100*rc_s:>4.1f}   '
              f'{el_m:>8.1f} {sk_m:>9.2f} {len(rows):>3}')
        rows_out.append(dict(
            occlusion_lambda=lam, n_seeds=len(rows),
            clearance_mean=cl_m, clearance_std=cl_s,
            reachable_clearance_mean=rc_m, reachable_clearance_std=rc_s,
            fully_cleared_mean=fu_m, ep_len_mean=el_m,
            skips_per_episode_mean=sk_m, collisions_per_episode_mean=co_m))

    path = os.path.join(OUT_DIR, 'results_fulltree_seqbias_by_lambda.csv')
    with open(path, 'w', newline='') as f:
        keys = ['occlusion_lambda', 'n_seeds', 'clearance_mean', 'clearance_std',
                'reachable_clearance_mean', 'reachable_clearance_std',
                'fully_cleared_mean', 'ep_len_mean', 'skips_per_episode_mean',
                'collisions_per_episode_mean']
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    print(f'[saved] per-lambda summary -> {path}')


# ─────────────────────────── main ─────────────────────────────
def main():
    rclpy.init()
    done = load_completed_cells()
    results = load_existing_rows()
    if done:
        print(f'[resume] {len(done)} cell(s) already completed — will skip them.')

    print(f'[tensorboard] logs for THIS sweep only -> {TB_DIR}')
    print(f'[tensorboard]   all runs (tick one to isolate): tensorboard --logdir {TB_DIR}')
    print(f'[tensorboard]   a single run:                   '
          f'tensorboard --logdir {TB_DIR}/lambda0.0_seed0_1')

    grand_t0 = time.time()

    print('\n##### PHASE 2a (FULL TREE): OCCLUSION-LAMBDA SWEEP #####')
    for occlusion_lambda in LAMBDA_VALUES:
        for seed in SEEDS:
            run_or_skip(done, results, occlusion_lambda, seed)
            if SMOKE:
                break
        if SMOKE:
            break

    save(results)
    summarize_by_lambda(results)
    print(f'\nALL DONE in {(time.time()-grand_t0)/60:.1f} min. '
          f'{len(results)} (lambda,seed) cells.')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
