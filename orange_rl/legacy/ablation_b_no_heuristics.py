#!/usr/bin/env python3
"""
ablation_b_no_heuristics.py
Ablation B: MaskedDQN with random Cartesian poses vs geometric 3-ring poses.
Replaces structured geometric action space with random poses within workspace.

Launch order:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true
  T3: python3 ablation_b_no_heuristics.py
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
import os
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from orange_rl.legacy.orange_approach_env import OrangeApproachEnv
from orange_rl.masked_dqn import MaskedDQN

TOTAL_TIMESTEPS      = 1_000
LEARNING_RATE        = 1e-3
BATCH_SIZE           = 32
BUFFER_SIZE          = 1_000
LEARNING_STARTS      = 200
EXPLORATION_FRACTION = 0.3
EXPLORATION_FINAL    = 0.05
LOG_DIR  = '/tmp/ablation_b_logs/'
SAVE_DIR = '/tmp/ablation_b_models/'


class RandomPoseEnv(OrangeApproachEnv):
    """
    OrangeApproachEnv with geometric 3-ring poses replaced by
    random Cartesian poses within workspace bounds.
    All other components identical — isolates heuristic contribution.
    """

    def _get_candidate_pose(self, action_index):
        """
        Replace structured 3-ring geometry with random poses.
        Poses sampled uniformly within workspace bounds.
        Action 12 (skip) handled by parent class.
        """
        if action_index == self.N_POSES:
            return None

        # Random pose within workspace bounds
        # Use fixed seed per action_index per episode for reproducibility
        rng = np.random.RandomState(
            int(action_index * 1000 + np.sum(self.orange_position * 100))
        )

        pose_x = rng.uniform(0.25, 0.85)
        pose_y = rng.uniform(-0.60, 0.60)
        pose_z = rng.uniform(0.15, 0.85)

        return np.array([pose_x, pose_y, pose_z])


def main():
    rclpy.init()
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(SAVE_DIR, exist_ok=True)

    print('Ablation B: MaskedDQN with random poses (no geometric heuristics)')
    print('Initialising RandomPoseEnv...')
    env = RandomPoseEnv()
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
        name_prefix='ablation_b'
    )

    print(f'Training for {TOTAL_TIMESTEPS} timesteps...')
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoint_callback
    )

    save_path = os.path.join(SAVE_DIR, 'ablation_b_final')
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
            masks = env.unwrapped.action_masks()
            import torch
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                q_values = model.policy.q_net(obs_tensor).detach().numpy()[0]
            q_values[~masks] = -1e9
            action = int(np.argmax(q_values))

            obs, reward, terminated, truncated, info = env.step(action)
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
    print('ABLATION B RESULTS — Random poses (no heuristics)')
    print('=' * 55)
    print(f'Success rate:         {successes/50*100:.1f}%  ({successes}/50)')
    print(f'Mean reward:          {np.mean(rewards):.3f} ± {np.std(rewards):.3f}')
    print(f'Mean episode length:  {np.mean(episode_lengths):.3f} ± {np.std(episode_lengths):.3f}')
    print(f'Infeasible attempts:  {infeasible}')
    print(f'Planning failures:    {planning_failures}')
    print()
    print('COMPARISON TABLE  (both at 1000 timesteps training budget)')
    print('-' * 55)
    print(f'{"Metric":<28} {"No heuristics":>14} {"Full system (Trial 1)":>22}')
    print('-' * 55)
    print(f'{"Final ep_rew_mean":<28} {"see TB logs":>14} {"9.870":>22}')
    print(f'{"Final ep_len_mean":<28} {"see TB logs":>14} {"1.130":>22}')
    print(f'{"Eval success rate":<28} {successes/50*100:>13.1f}% {"n/a":>22}')
    print(f'{"Eval mean reward":<28} {np.mean(rewards):>14.3f} {"n/a":>22}')
    print(f'{"Eval mean ep length":<28} {np.mean(episode_lengths):>14.3f} {"n/a":>22}')
    print(f'{"Infeasible attempts":<28} {infeasible:>14} {"n/a":>22}')
    print('=' * 55)

    env.close()
    rclpy.shutdown()
    print('Ablation B complete')


if __name__ == '__main__':
    main()

