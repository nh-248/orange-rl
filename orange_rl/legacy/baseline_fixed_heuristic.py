#!/usr/bin/env python3
"""
baseline_fixed_heuristic.py
No-learning baseline: always selects action 10 (Lo-180 degrees),
the action the trained DQN consistently preferred in obstacle-free
training. Run in the obstacle environment to test whether a static
rule can handle per-episode obstacle variability.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 baseline_fixed_heuristic.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
import numpy as np
from orange_rl.legacy.obstacle_approach_env import ObstacleOrangeApproachEnv

NUM_EPISODES = 50
FIXED_ACTION = 10  # Lo-180 degrees

ACTION_TO_AZIMUTH = {
    0: 0, 1: 90, 2: 180, 3: 270,
    4: 0, 5: 90, 6: 180, 7: 270,
    8: 0, 9: 90, 10: 180, 11: 270,
}


def main():
    rclpy.init()

    print('Initialising ObstacleOrangeApproachEnv...')
    env = ObstacleOrangeApproachEnv()
    print('Environment ready')
    print(f'Running {NUM_EPISODES} episodes, always selecting action {FIXED_ACTION} (Lo-180)...')
    print()

    rewards = []
    episode_lengths = []
    successes = 0
    infeasible = 0
    planning_failures = 0
    blocked_attempts = 0
    azimuth_was_blocked_count = 0

    for ep in range(NUM_EPISODES):
        obs, _ = env.reset()
        blocked_az = env.obstacle_azimuth
        was_blocked_this_ep = (ACTION_TO_AZIMUTH[FIXED_ACTION] == blocked_az)
        if was_blocked_this_ep:
            azimuth_was_blocked_count += 1

        episode_reward = 0
        episode_steps = 0
        terminated = False
        truncated = False

        while not terminated and not truncated:
            action = FIXED_ACTION  # never adapts, regardless of state
            if was_blocked_this_ep:
                blocked_attempts += 1

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_steps += 1

            if terminated and reward > 9.0:
                successes += 1
            if reward == -1.0:
                infeasible += 1
            if reward == -0.1:
                planning_failures += 1

        rewards.append(episode_reward)
        episode_lengths.append(episode_steps)

        if (ep + 1) % 10 == 0:
            print(f'Episode {ep+1:3d}/{NUM_EPISODES} | '
                  f'reward={episode_reward:6.2f} | steps={episode_steps} | '
                  f'azimuth blocked: {blocked_az} | '
                  f'successes so far: {successes}/{ep+1}')

    print()
    print('=' * 60)
    print('FIXED-HEURISTIC BASELINE RESULTS (always action 10, Lo-180)')
    print('=' * 60)
    print(f'Episodes run:                {NUM_EPISODES}')
    print(f'Success rate:                {successes/NUM_EPISODES*100:.1f}%  ({successes}/{NUM_EPISODES})')
    print(f'Mean reward:                 {np.mean(rewards):.3f} ± {np.std(rewards):.3f}')
    print(f'Mean episode length:         {np.mean(episode_lengths):.3f} ± {np.std(episode_lengths):.3f}')
    print(f'Infeasible attempts:         {infeasible}')
    print(f'Planning failures:           {planning_failures}')
    print(f'Episodes where 180° blocked: {azimuth_was_blocked_count}/{NUM_EPISODES} '
          f'(~{azimuth_was_blocked_count/NUM_EPISODES*100:.0f}%)')
    print('=' * 60)

    env.close()
    rclpy.shutdown()
    print('Fixed-heuristic baseline complete')


if __name__ == '__main__':
    main()

