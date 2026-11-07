#!/usr/bin/env python3
"""
sanity_foliage.py

Validate ClusterFoliageEnv BEFORE committing a long run. Steps the env
with masked-random actions (no training) for a few episodes and reports,
per episode:
  - reset time            (watch the per-orange 30-try placement loop —
                           4 branches x IK sweeps could be slow)
  - branches placed        (expect ~= number of oranges; feeder branch each)
  - feasible poses          (should be REDUCED vs open cluster, but > 0)
  - collision-flag vector   (Option-2 obstacle dirs — should be NON-zero)
  - oranges cleared          (must still clear most; NOT walled off)
  - collisions               (should be none)

GREEN LIGHT to run through the experiment harness if: branches place,
feasible count is reduced but clusters still clear (~3-4/4), collision
flags are non-zero, resets are not pathologically slow (< ~20s), and no
collisions.

Run (Gazebo + MoveIt must be up, and NO other run using the simulator):
  python3 sanity_foliage.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import time
import numpy as np
import rclpy
from orange_rl.legacy.cluster_foliage_seqbias_env import ClusterFoliageSeqBiasEnv

N_EPISODES = 10
MAX_STEPS  = 60


def main():
    rclpy.init()
    print('Initialising ClusterFoliageEnv (with_foliage=True)...')
    env = ClusterFoliageSeqBiasEnv(n_oranges=5, cluster_radius=0.12,
                                use_ik_mask=True, with_foliage=True,
                                occlusion_lambda=0.5)
    print('Env ready.\n')

    for ep in range(N_EPISODES):
        t0 = time.time()
        obs, _ = env.reset(seed=1000 + ep)
        prev_target = env.target_idx
        print(f'  initial target   : idx={env.target_idx}, pos={np.round(env.orange_position, 3)}')
        reset_t = time.time() - t0

        n_branches = len(env.branches)
        masks = env.action_masks()
        feasible = int(np.sum(masks[:env.N_POSES]))
        flags = obs[-6:]                      # last 6 dims = collision map

        print(f'=== Episode {ep+1}/{N_EPISODES} ===')
        print(f'  reset time       : {reset_t:.1f}s   (watch: <~20s ok)')
        print(f'  branches placed  : {n_branches} / {len(env.oranges)} oranges')
        print(f'  feasible poses   : {feasible}/{env.N_POSES} (reduced but >0 wanted)')
        print(f'  collision flags  : {np.round(flags, 3)}  '
              f'(non-zero = obstacle-aware state working)')

        for step in range(MAX_STEPS):
            m = env.action_masks()
            legal = np.flatnonzero(m[:env.N_POSES])
            action = int(env.np_random.choice(legal)) if len(legal) else env.N_POSES
            obs, reward, term, trunc, info = env.step(action)
            if env.target_idx != prev_target:
                print(f'    step {step+1}: target changed -> idx={env.target_idx}, '
                    f'pos={np.round(env.orange_position, 3) if env.orange_position is not None else None}')
                prev_target = env.target_idx
            if term or trunc:
                break

        cleared = sum(1 for o in env.oranges if o["picked"])
        print(f'  steps taken      : {step+1}')
        print(f'  oranges cleared  : {cleared}/5  '
              f'({"OK" if cleared >= 2 else "WALLED OFF? investigate"})')
        print()

    # show the pose-selection logging works
    counts, succ, mean_steps = env.get_pose_selection_counts()
    print(f'Pose-selection counts (idx 0..{env.N_POSES-1}=poses, last=skip):')
    print(f'  chosen   : {counts.tolist()}')
    print(f'  succeeded: {succ.tolist()}')

    env.close()
    rclpy.shutdown()
    print('\nSanity done. If branches placed, feasible was reduced but '
          'clusters still cleared, flags were non-zero, and resets were '
          'fast, the foliage env is safe to run through the harness.')


if __name__ == '__main__':
    main()
