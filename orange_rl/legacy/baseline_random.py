#!/usr/bin/env python3
"""
baseline_random.py
Runs a random policy baseline for comparison against trained DQN.
Records success rate, mean reward, mean episode length.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 baseline_random.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
import numpy as np
from orange_rl.legacy.orange_approach_env import OrangeApproachEnv


NUM_EPISODES = 50   # number of random episodes to run


def main():
    rclpy.init()

    print('Initialising OrangeApproachEnv...')
    env = OrangeApproachEnv()
    print('Environment ready')
    print(f'Running {NUM_EPISODES} episodes with random policy...')
    print()

    # ── Metrics tracking ─────────────────────────────────────────
    rewards = []
    episode_lengths = []
    successes = 0
    skips = 0
    infeasible = 0
    collisions = 0
    planning_failures = 0

    for ep in range(NUM_EPISODES):
        obs, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        terminated = False
        truncated = False

        while not terminated and not truncated:
            # Get legal actions from mask
            masks = env.action_masks()
            legal_actions = np.where(masks)[0]

            # Random action from legal actions only
            action = int(np.random.choice(legal_actions))

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_steps += 1

            # Categorise outcome
            if terminated:
                if reward > 9.0:
                    successes += 1
                elif reward == -0.5:
                    skips += 1
                elif reward == -10.0:
                    collisions += 1
            if reward == -1.0:
                infeasible += 1
            if reward == -0.1:
                planning_failures += 1

        rewards.append(episode_reward)
        episode_lengths.append(episode_steps)

        # Print progress every 10 episodes
        if (ep + 1) % 10 == 0:
            print(f'Episode {ep+1:3d}/{NUM_EPISODES} | '
                  f'reward={episode_reward:6.2f} | '
                  f'steps={episode_steps} | '
                  f'successes so far: {successes}/{ep+1}')

    # ── Results ──────────────────────────────────────────────────
    print()
    print('=' * 55)
    print('RANDOM POLICY BASELINE RESULTS')
    print('=' * 55)
    print(f'Episodes run:          {NUM_EPISODES}')
    print(f'Success rate:          {successes/NUM_EPISODES*100:.1f}%  ({successes}/{NUM_EPISODES})')
    print(f'Mean episode reward:   {np.mean(rewards):.3f} ± {np.std(rewards):.3f}')
    print(f'Mean episode length:   {np.mean(episode_lengths):.3f} ± {np.std(episode_lengths):.3f}')
    print(f'Skips:                 {skips}')
    print(f'Collisions:            {collisions}')
    print(f'Infeasible poses:      {infeasible}')
    print(f'Planning failures:     {planning_failures}')
    print()
    print('COMPARISON TABLE')
    print('-' * 55)
    print(f'{"Metric":<30} {"Random":>10} {"DQN (Trial 2)":>13}')
    print('-' * 55)
    print(f'{"Success rate":<30} {successes/NUM_EPISODES*100:>9.1f}% {"100.0%":>13}')
    print(f'{"Mean reward":<30} {np.mean(rewards):>10.3f} {"9.900":>13}')
    print(f'{"Mean episode length":<30} {np.mean(episode_lengths):>10.3f} {"1.000":>13}')
    print('=' * 55)

    env.close()
    rclpy.shutdown()
    print('Baseline evaluation complete')


if __name__ == '__main__':
    main()

