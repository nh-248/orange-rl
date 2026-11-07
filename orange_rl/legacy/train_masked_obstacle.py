#!/usr/bin/env python3
"""
train_masked_obstacle.py
Ablation: MaskedDQN trained in the obstacle-augmented environment.
A randomised branch obstacle blocks one of four azimuths each episode.
Action masking should prevent the agent from ever attempting actions
in the blocked azimuth, since they are excluded before selection.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 train_masked_obstacle.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
import os
import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from orange_rl.legacy.obstacle_approach_env import ObstacleOrangeApproachEnv
from orange_rl.masked_dqn import MaskedDQN

TOTAL_TIMESTEPS      = 1_000
LEARNING_RATE        = 1e-3
BATCH_SIZE           = 32
BUFFER_SIZE          = 1_000
LEARNING_STARTS      = 200
EXPLORATION_FRACTION = 0.3
EXPLORATION_FINAL    = 0.05
LOG_DIR  = '/tmp/obstacle_masked_logs/'
SAVE_DIR = '/tmp/obstacle_masked_models/'

# Maps action index -> azimuth, for tracking blocked-azimuth attempts
ACTION_TO_AZIMUTH = {
    0: 0, 1: 90, 2: 180, 3: 270,
    4: 0, 5: 90, 6: 180, 7: 270,
    8: 0, 9: 90, 10: 180, 11: 270,
}


def main():
    rclpy.init()
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_DIR, exist_ok=True)

    print('Training: MaskedDQN + obstacle environment')
    print('Initialising ObstacleOrangeApproachEnv...')
    env = ObstacleOrangeApproachEnv()
    env = Monitor(env, LOG_DIR)
    print('Environment ready')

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

    checkpoint_callback = CheckpointCallback(
        save_freq=50,
        save_path=SAVE_DIR,
        name_prefix='obstacle_masked'
    )

    print(f'Training for {TOTAL_TIMESTEPS} timesteps...')
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=checkpoint_callback)

    save_path = os.path.join(SAVE_DIR, 'obstacle_masked_final')
    model.save(save_path)
    print(f'Model saved to {save_path}')

    # ── Evaluation ────────────────────────────────────────────────
    print('\nRunning 50 evaluation episodes...')
    rewards = []
    episode_lengths = []
    successes = 0
    infeasible = 0
    collisions = 0
    planning_failures = 0
    blocked_azimuth_attempts = 0   # should remain 0 if masking works
    total_actions_taken = 0

    for ep in range(50):
        obs, _ = env.reset()
        episode_reward = 0
        episode_steps = 0
        terminated = False
        truncated = False
        blocked_az = env.unwrapped.obstacle_azimuth

        while not terminated and not truncated:
            masks = env.unwrapped.action_masks()
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                q_values = model.policy.q_net(obs_tensor).detach().numpy()[0]
            q_values[~masks] = -1e9
            action = int(np.argmax(q_values))
            total_actions_taken += 1

            if action in ACTION_TO_AZIMUTH and ACTION_TO_AZIMUTH[action] == blocked_az:
                blocked_azimuth_attempts += 1

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_steps += 1

            if terminated and reward > 9.0:
                successes += 1
            if reward == -10.0:
                collisions += 1
            if reward == -1.0:
                infeasible += 1
            if reward == -0.1:
                planning_failures += 1

        rewards.append(episode_reward)
        episode_lengths.append(episode_steps)

        if (ep + 1) % 10 == 0:
            print(f'Episode {ep+1:3d}/50 | reward={episode_reward:6.2f} | '
                  f'steps={episode_steps} | successes: {successes}/{ep+1}')

    print()
    print('=' * 60)
    print('MASKED + OBSTACLE — EVALUATION RESULTS')
    print('=' * 60)
    print(f'Success rate:               {successes/50*100:.1f}%  ({successes}/50)')
    print(f'Mean reward:                {np.mean(rewards):.3f} ± {np.std(rewards):.3f}')
    print(f'Mean episode length:        {np.mean(episode_lengths):.3f} ± {np.std(episode_lengths):.3f}')
    print(f'Collisions:                 {collisions}')
    print(f'Infeasible attempts:        {infeasible}')
    print(f'Planning failures:          {planning_failures}')
    print(f'Blocked-azimuth attempts:   {blocked_azimuth_attempts} / {total_actions_taken} actions taken')
    print('=' * 60)

    env.close()
    rclpy.shutdown()
    print('Masked + obstacle training complete')


if __name__ == '__main__':
    main()
