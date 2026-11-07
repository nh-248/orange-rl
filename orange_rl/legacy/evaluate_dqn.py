#!/usr/bin/env python3
"""
evaluate_dqn.py
Evaluates the trained DQN model for 50 episodes.
Produces clean evaluation metrics comparable to baseline_random.py.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 evaluate_dqn.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
import numpy as np
import torch
from orange_rl.legacy.orange_approach_env import OrangeApproachEnv
from orange_rl.masked_dqn import MaskedDQN

MODEL_PATH = '/home/eue/orange_dqn_trial2_models/orange_dqn_final.zip'
NUM_EPISODES = 50


def main():
    rclpy.init()

    print('Initialising OrangeApproachEnv...')
    env = OrangeApproachEnv()
    print('Environment ready')

    print('Loading trained DQN model...')
    model = MaskedDQN.load(MODEL_PATH, env=env)
    print('Model loaded')
    print(f'Running {NUM_EPISODES} evaluation episodes...')
    print()

    # ── Metrics tracking ─────────────────────────────────────────
    rewards = []
    episode_lengths = []
    successes = 0
    skips = 0
    infeasible = 0
    collisions = 0
    planning_failures = 0
    actions_taken = []

    for ep in range(NUM_EPISODES):
        obs, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        terminated = False
        truncated = False

        while not terminated and not truncated:
            # Get action masks
            masks = env.action_masks()

            # Exploit trained policy
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                q_values = model.policy.q_net(obs_tensor).detach().numpy()[0]
            q_values[~masks] = -1e9
            action = int(np.argmax(q_values))
            actions_taken.append(action)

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

        if (ep + 1) % 10 == 0:
            print(f'Episode {ep+1:3d}/{NUM_EPISODES} | '
                  f'reward={episode_reward:6.2f} | '
                  f'steps={episode_steps} | '
                  f'successes so far: {successes}/{ep+1}')

    # ── Action distribution ───────────────────────────────────────
    action_counts = np.bincount(actions_taken, minlength=13)
    ring_labels = ['Eq-0°','Eq-90°','Eq-180°','Eq-270°',
                   'Up-0°','Up-90°','Up-180°','Up-270°',
                   'Lo-0°','Lo-90°','Lo-180°','Lo-270°','Skip']

    # ── Results ──────────────────────────────────────────────────
    print()
    print('=' * 60)
    print('TRAINED DQN EVALUATION RESULTS')
    print('=' * 60)
    print(f'Episodes run:          {NUM_EPISODES}')
    print(f'Success rate:          {successes/NUM_EPISODES*100:.1f}%  ({successes}/{NUM_EPISODES})')
    print(f'Mean episode reward:   {np.mean(rewards):.3f} ± {np.std(rewards):.3f}')
    print(f'Mean episode length:   {np.mean(episode_lengths):.3f} ± {np.std(episode_lengths):.3f}')
    print(f'Skips:                 {skips}')
    print(f'Collisions:            {collisions}')
    print(f'Infeasible poses:      {infeasible}')
    print(f'Planning failures:     {planning_failures}')
    print()
    print('ACTION DISTRIBUTION (what the DQN prefers):')
    print('-' * 60)
    for i, (label, count) in enumerate(zip(ring_labels, action_counts)):
        bar = '█' * count
        print(f'  Action {i:2d} ({label:>10}): {count:3d} {bar}')
    print()
    print('FINAL COMPARISON TABLE')
    print('-' * 60)
    print(f'{"Metric":<30} {"Random":>10} {"Trained DQN":>12}')
    print('-' * 60)
    print(f'{"Success rate":<30} {"90.0%":>10} {successes/NUM_EPISODES*100:>11.1f}%')
    print(f'{"Mean reward":<30} {"8.632":>10} {np.mean(rewards):>12.3f}')
    print(f'{"Mean ep length":<30} {"1.240":>10} {np.mean(episode_lengths):>12.3f}')
    print(f'{"Skips":<30} {"5":>10} {skips:>12}')
    print(f'{"Infeasible attempts":<30} {"10":>10} {infeasible:>12}')
    print(f'{"Planning failures":<30} {"2":>10} {planning_failures:>12}')
    print('=' * 60)

    env.close()
    rclpy.shutdown()
    print('Evaluation complete')


if __name__ == '__main__':
    main()
