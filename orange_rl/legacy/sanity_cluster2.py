#!/usr/bin/env python3
"""
sanity_cluster2.py
Re-validates ClusterOrangeApproachEnv after the resolved-flag fix.
Uses a RANDOM legal action each step (not a fixed action), so the
agent actually has a chance to succeed on varied orange positions,
and the resolved-flag fix can be observed making real progress
(target advancing after both picks and give-ups).
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
import numpy as np
from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv


def main():
    rclpy.init()
    env = ClusterOrangeApproachEnv(n_oranges=4, cluster_radius=0.18)

    for ep in range(2):
        print(f'\n========== EPISODE {ep+1} ==========')
        obs, _ = env.reset()
        terminated = False
        truncated = False
        step_n = 0

        while not terminated and not truncated:
            step_n += 1
            masks = env.action_masks()
            pose_feasible = np.flatnonzero(masks[:12])
            if pose_feasible.size:
                action = int(np.random.choice(pose_feasible)) # only attempt reachable poses
            else:
                action = 12  # skip ONLY when no pose is feasible

            tool0_before = env._get_tool0_position()
            target_before = env.target_idx

            obs, reward, terminated, truncated, info = env.step(action)

            tool0_after = env._get_tool0_position()
            moved = not np.allclose(tool0_before, tool0_after, atol=1e-4)

            print(f'step {step_n}: action={action}, target_idx {target_before}->{env.target_idx}, '
                  f'reward={reward:.2f}, moved={moved}, '
                  f'resolved={[o["resolved"] for o in env.oranges]}, '
                  f'picked={[o["picked"] for o in env.oranges]}')

        print(f'Episode {ep+1} ended after {step_n} steps. '
              f'terminated={terminated}, truncated={truncated}')
        print(f'Final picked: {[o["picked"] for o in env.oranges]}')
        print(f'Final resolved: {[o["resolved"] for o in env.oranges]}')

    env.close()
    rclpy.shutdown()
    print('\nSanity check 2 complete')


if __name__ == '__main__':
    main()
