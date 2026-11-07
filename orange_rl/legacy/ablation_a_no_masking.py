#!/usr/bin/env python3
"""
ablation_a_no_masking.py
Ablation A: Standard DQN (no action masking) vs MaskedDQN.
Trains standard DQN for 1000 timesteps and records convergence.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 ablation_a_no_masking.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
import os
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from orange_rl.legacy.orange_approach_env import OrangeApproachEnv

TOTAL_TIMESTEPS   = 1_000
LEARNING_RATE     = 1e-3
BATCH_SIZE        = 32
BUFFER_SIZE       = 1_000
LEARNING_STARTS   = 200
EXPLORATION_FRACTION = 0.3
EXPLORATION_FINAL    = 0.05
LOG_DIR  = '/tmp/ablation_a_logs/'
SAVE_DIR = '/tmp/ablation_a_models/'


def main():
    rclpy.init()
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_DIR, exist_ok=True)

    print('Ablation A: Standard DQN — no action masking')
    print('Initialising OrangeApproachEnv...')
    env = OrangeApproachEnv()
    env = Monitor(env, LOG_DIR)
    print('Environment ready')

    # Standard SB3 DQN — no masking
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        buffer_size=BUFFER_SIZE,
        learning_starts=LEARNING_STARTS,
        exploration_fraction=EXPLORATION_FRACTION,
        exploration_final_eps=EXPLORATION_FINAL,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1,
        tensorboard_log=LOG_DIR,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50,
        save_path=SAVE_DIR,
        name_prefix='ablation_a'
    )

    print(f'Training standard DQN for {TOTAL_TIMESTEPS} timesteps...')
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoint_callback
    )

    save_path = os.path.join(SAVE_DIR, 'ablation_a_final')
    model.save(save_path)
    print(f'Model saved to {save_path}')

    # ── Evaluation ────────────────────────────────────────────────
    print('\nRunning 50 evaluation episodes...')
    rewards = []
    episode_lengths = []
    successes = 0
    infeasible = 0
    planning_failures = 0

    for ep in range(50):
        obs, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        terminated = False
        truncated = False

        while not terminated and not truncated:
            # No masking — raw DQN prediction
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            episode_reward += reward
            episode_steps += 1
            if reward > 9.0 and terminated:
                successes += 1
            if reward == -1.0:
                infeasible += 1
            if reward == -0.1:
                planning_failures += 1

        rewards.append(episode_reward)
        episode_lengths.append(episode_steps)

        if (ep + 1) % 10 == 0:
            print(f'Episode {ep+1:3d}/50 | '
                  f'reward={episode_reward:6.2f} | '
                  f'steps={episode_steps} | '
                  f'successes: {successes}/{ep+1}')

    print()
    print('=' * 55)
    print('ABLATION A RESULTS — Standard DQN (no masking)')
    print('=' * 55)
    print(f'Success rate:         {successes/50*100:.1f}%  ({successes}/50)')
    print(f'Mean reward:          {np.mean(rewards):.3f} ± {np.std(rewards):.3f}')
    print(f'Mean episode length:  {np.mean(episode_lengths):.3f} ± {np.std(episode_lengths):.3f}')
    print(f'Infeasible attempts:  {infeasible}')
    print(f'Planning failures:    {planning_failures}')
    print()
    print('COMPARISON TABLE')
    print('-' * 55)
    print(f'{"Metric":<28} {"No masking":>12} {"MaskedDQN":>12}')
    print('  (1000 timesteps, no eval)  (Trial 1, 1000 timesteps)')
    print('-' * 55)
    print(f'{"Final ep_rew_mean":<28} {"see logs":>12} {"9.870":>12}')
    print(f'{"Final ep_len_mean":<28} {"see logs":>12} {"1.130":>12}')
    print(f'{"Eval success rate":<28} {successes/50*100:>11.1f}% {"n/a":>12}')
    print(f'{"Eval mean reward":<28} {np.mean(rewards):>12.3f} {"n/a":>12}')
    print(f'{"Eval mean ep length":<28} {np.mean(episode_lengths):>12.3f} {"n/a":>12}')
    print('=' * 55)          # ← add this line back

    env.close()
    rclpy.shutdown()
    print('Ablation A complete')


if __name__ == '__main__':
    main()
