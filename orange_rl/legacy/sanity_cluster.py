#!/usr/bin/env python3
"""
sanity_cluster.py
Validates ClusterOrangeApproachEnv before any real training:
  1. Cluster spawns the requested number of oranges, genuinely
     clustered (not spread across the whole workspace).
  2. tool0_pos (via TF) is sane — within workspace bounds, not
     stuck at a fallback value every single step.
  3. Nearest-by-distance selection actually picks the closest
     remaining orange to tool0, not just the first unpicked one.
  4. Joint state varies WITHIN an episode (carried over between
     picks), confirming the core MDP mechanic.
  5. 4-strike give-up logic fires correctly and the episode
     continues rather than terminating early.
  6. Episode terminates exactly when the cluster is cleared
     (or max_steps is hit).

Run this with Gazebo + MoveIt2 already up, AFTER the previous
single-orange training run has fully finished (shared simulation).
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
import numpy as np
from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv


def main():
    rclpy.init()
    env = ClusterOrangeApproachEnv(n_oranges=5, cluster_radius=0.12)

    for ep in range(3):
        print(f'\n========== EPISODE {ep+1} ==========')
        obs, _ = env.reset()

        # ── Check 1: cluster spawned correctly, genuinely clustered ──
        positions = [o["pos"] for o in env.oranges]
        print(f'Spawned {len(positions)} oranges:')
        for i, p in enumerate(positions):
            print(f'  orange_{i}: {p}')
        if len(positions) >= 2:
            pairwise = [np.linalg.norm(positions[i] - positions[j])
                        for i in range(len(positions))
                        for j in range(i+1, len(positions))]
            print(f'  pairwise distances: min={min(pairwise):.3f}, '
                  f'max={max(pairwise):.3f}  (expect all < ~{2*env.CLUSTER_RADIUS:.2f})')

        terminated = False
        truncated = False
        step_n = 0

        while not terminated and not truncated:
            step_n += 1

            tool0_pos = env._get_tool0_position()
            unpicked = [i for i, o in enumerate(env.oranges) if not o["picked"]]
            dists = {i: float(np.linalg.norm(env.oranges[i]["pos"] - tool0_pos))
                      for i in unpicked}

            print(f'\n  -- step {step_n} --')
            print(f'  tool0_pos = {tool0_pos}')
            print(f'  unpicked oranges + distance from tool0: {dists}')
            print(f'  env selected target_idx = {env.target_idx} '
                  f'(should be argmin of the above)')
            if dists:
                expected = min(dists, key=dists.get)
                ok = (expected == env.target_idx)
                print(f'  nearest-by-distance check: '
                      f'{"PASS" if ok else "FAIL"} '
                      f'(expected {expected}, got {env.target_idx})')

            print(f'  joints BEFORE action: {env._get_joint_angles()}')
            print(f'  consecutive_failures: {env._consecutive_failures}')

            # Always try action 10 (Lo-180), the historically preferred pose,
            # to keep this check simple and comparable across episodes.
            action = 10
            obs, reward, terminated, truncated, info = env.step(action)

            print(f'  action={action} -> reward={reward:.2f}, '
                  f'terminated={terminated}, truncated={truncated}, '
                  f'consec_fail={env._consecutive_failures}')
            print(f'  joints AFTER action:  {env._get_joint_angles()}')
            print(f'  cluster remaining: '
                  f'{sum(1 for o in env.oranges if not o["picked"])}/{len(env.oranges)}')

        print(f'\nEpisode {ep+1} ended after {step_n} steps. '
              f'terminated={terminated}, truncated={truncated}')
        print(f'Final pick status: '
              f'{[o["picked"] for o in env.oranges]}')

    env.close()
    rclpy.shutdown()
    print('\nSanity check complete')


if __name__ == '__main__':
    main()
