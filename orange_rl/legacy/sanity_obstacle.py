#!/usr/bin/env python3
"""
sanity_obstacle.py

Quick validation of ClusterObstacleEnv BEFORE committing a long run.
Steps the obstacle env with masked-random actions (no training) for a
few episodes and reports, per episode:
  - whether the branch obstacle placed successfully (and how many)
  - the feasible-pose count (should be reduced vs open cluster)
  - whether the cluster still clears (picks succeed, not walled off)
  - reset time (watch the 40-try placement loop isn't too slow)

If clusters clear in a few steps with a branch present, and reset isn't
pathologically slow, the env is safe to run through run_experiments.py.

Launch order (Gazebo + MoveIt must be up):
  python3 sanity_obstacle.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import time
import numpy as np
import rclpy
from orange_rl.legacy.cluster_obstacle_env import ClusterObstacleEnv

N_EPISODES = 3
MAX_STEPS  = 40


def main():
    rclpy.init()
    print('Initialising ClusterObstacleEnv (with_obstacle=True, n_obstacles=1)...')
    env = ClusterObstacleEnv(n_oranges=5, cluster_radius=0.12,
                             use_ik_mask=True, with_obstacle=True, n_obstacles=1)
    print('Env ready.\n')

    for ep in range(N_EPISODES):
        t0 = time.time()
        obs, _ = env.reset()
        reset_t = time.time() - t0

        n_branches = len(env.obstacles)
        masks = env.action_masks()
        feasible = int(np.sum(masks[:env.N_POSES]))

        print(f'=== Episode {ep+1}/{N_EPISODES} ===')
        print(f'  reset time      : {reset_t:.1f}s')
        print(f'  branches placed : {n_branches}')
        print(f'  feasible poses  : {feasible}/{env.N_POSES} (branch should reduce this)')

        picked = 0
        for step in range(MAX_STEPS):
            masks = env.action_masks()
            legal = np.flatnonzero(masks[:env.N_POSES])
            if len(legal) == 0:
                action = env.N_POSES  # skip
            else:
                action = int(env.np_random.choice(legal))
            obs, reward, term, trunc, info = env.step(action)
            if reward >= 9.0:
                picked += 1
            if term or trunc:
                break

        cleared = sum(1 for o in env.oranges if o["picked"])
        print(f'  steps taken     : {step+1}')
        print(f'  oranges cleared : {cleared}/4')
        print(f'  collisions      : {"YES (BAD)" if any(reward <= -9.0 for _ in [reward]) else "none observed"}')
        print()

    env.close()
    rclpy.shutdown()
    print('Sanity check done. If branches placed, feasible-pose count was '
          'reduced, clusters still cleared, and reset was fast (< ~15s), '
          'the env is safe to run through run_experiments.py.')


if __name__ == '__main__':
    main()
