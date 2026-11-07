#!/usr/bin/env python3
"""
train_dqn.py
Training script for the OrangeApproachEnv DQN agent.
Requires Gazebo and MoveIt2 to be running.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 train_dqn.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
import os
import torch
import numpy as np
from stable_baselines3.common.monitor import Monitor
from orange_rl.legacy.orange_approach_env import OrangeApproachEnv
from orange_rl.masked_dqn import MaskedDQN



# ── Training configuration ────────────────────────────────────────
TOTAL_TIMESTEPS = 5_000      # start small — increase to 100k+ later
LEARNING_RATE   = 1e-3
BATCH_SIZE      = 32
BUFFER_SIZE     = 5_000       # replay buffer size
LEARNING_STARTS = 200         # steps before training begins
EXPLORATION_FRACTION = 0.3   # fraction of training spent exploring
EXPLORATION_FINAL    = 0.05  # minimum exploration rate
LOG_DIR  = '/tmp/orange_dqn_logs/'
SAVE_DIR = '/tmp/orange_dqn_models/'


def main():
    # ── Initialise ROS2 ───────────────────────────────────────────
    rclpy.init()

    # ── Create directories ────────────────────────────────────────
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ── Create environment ────────────────────────────────────────
    print('Initialising OrangeApproachEnv...')
    env = OrangeApproachEnv()
    env = Monitor(env, LOG_DIR)  # wraps env to log episode rewards
    print('Environment ready')

    # ── Create MaskedDQN model ────────────────────────────────────
    model = MaskedDQN(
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

    print(f'Starting training for {TOTAL_TIMESTEPS} timesteps...')
    print('Watch Gazebo — robot will explore approach poses randomly at first')
    print('Reward should increase over time as agent learns best approach angles')
    print()

    # ── Train ─────────────────────────────────────────────────────
    from stable_baselines3.common.callbacks import CheckpointCallback

    checkpoint_callback = CheckpointCallback(
        save_freq=50,           # save every 50 timesteps
        save_path=SAVE_DIR,
        name_prefix='orange_dqn'
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoint_callback
    )

    # ── Save model ────────────────────────────────────────────────
    save_path = os.path.join(SAVE_DIR, 'orange_dqn_final')
    model.save(save_path)
    print(f'\nModel saved to {save_path}')

    # ── Quick evaluation ──────────────────────────────────────────
    print('\nRunning 3 evaluation episodes...')
    for ep in range(3):
        obs, _ = env.reset()
        total_reward = 0
        for step in range(50):
            masks = env.unwrapped.action_masks()
            # Manual masked predict
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                q_values = model.policy.q_net(obs_tensor).detach().numpy()[0]
            q_values[~masks] = -1e9
            action = int(np.argmax(q_values))

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break

        print(f'Episode {ep+1}: total_reward={total_reward:.2f}, '
              f'action={action}, steps={step+1}')

    env.close()
    rclpy.shutdown()
    print('Training complete')


if __name__ == '__main__':
    main()
