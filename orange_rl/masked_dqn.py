import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import DQN


class MaskedDQN(DQN):
    """
    DOUBLE DQN with training-time action masking.

    - Masking (see _sample_action): during exploration only legal actions are
      sampled; during exploitation illegal-action Q-values are set to -inf.
    - Double DQN (see train): the TD target selects the next action with the
      ONLINE net and evaluates it with the TARGET net, removing the single-DQN
      max-operator overestimation bias. SB3's stock DQN is single-DQN; this
      override is what makes it genuinely Double DQN.

    NOTE: the Double-DQN target does not mask illegal actions in the NEXT state
    (the replay buffer stores no masks) -- same as SB3's single-DQN target. That
    is a further refinement (store masks in the buffer) if it proves to matter.
    """

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # Get current action masks from environment
        if hasattr(self.env, 'env_method'):
            masks = self.env.env_method('action_masks')[0]
        else:
            masks = self.env.action_masks()
        masks = np.array(masks, dtype=bool)

        if self.num_timesteps < learning_starts or \
           np.random.random() < self.exploration_rate:
            # Exploration — bias toward PICK poses over skip, so the agent
            # discovers picking pays before committing to skipping. Skip is
            # action index N_POSES (the last action); poses are 0..N_POSES-1.
            legal_actions = np.where(masks)[0]
            n_poses = masks.shape[0] - 1          # skip is the final action
            legal_poses = legal_actions[legal_actions < n_poses]
            skip_legal = n_poses in legal_actions
            if len(legal_poses) > 0 and np.random.random() < 0.9:
                # 90%: explore a pick pose
                action = np.array([np.random.choice(legal_poses)])
            elif skip_legal:
                # 10%: explore skip
                action = np.array([n_poses])
            else:
                # no legal poses this step -> fall back to any legal action
                action = np.array([np.random.choice(legal_actions)])
        else:
            # Exploitation — mask Q-values and take best legal action
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(
                    self._last_obs
                ).to(self.device)
                q_values = self.q_net(obs_tensor).cpu().numpy()[0]
                q_values[~masks] = -1e9
                action = np.array([np.argmax(q_values)])

        return action, action

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        """Double-DQN training step. Faithful to SB3 2.3.0 DQN.train() EXCEPT the
        TD target: instead of max over the target net (single DQN), the next
        action is chosen by the ONLINE net (argmax) and evaluated by the TARGET
        net. Everything else (Huber loss, grad clipping, LR schedule; the target
        network polyak update still happens in _on_step) is unchanged."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(
                batch_size, env=self._vec_normalize_env)

            with torch.no_grad():
                # DOUBLE DQN: online net SELECTS the next action, target net EVALUATES it
                next_actions = self.q_net(
                    replay_data.next_observations).argmax(dim=1, keepdim=True)
                next_q_values = self.q_net_target(
                    replay_data.next_observations).gather(1, next_actions)
                # 1-step TD target
                target_q_values = replay_data.rewards + \
                    (1 - replay_data.dones) * self.gamma * next_q_values

            # current Q(s,a) for the actions actually taken
            current_q_values = self.q_net(replay_data.observations)
            current_q_values = torch.gather(
                current_q_values, dim=1, index=replay_data.actions.long())

            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


class SequencerDDQN(MaskedDQN):
    """High-level sequencer variant of MaskedDQN.

    Inherits the Double-DQN target (train) and masked-greedy exploitation, but
    replaces the low-level's pose/skip-biased exploration with UNIFORM sampling
    over the legal (unmasked) actions -- correct for the sequencer, whose actions
    are 'target fruit i' with no skip and no pose structure to bias toward.
    """

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if hasattr(self.env, 'env_method'):
            masks = self.env.env_method('action_masks')[0]
        else:
            masks = self.env.action_masks()
        masks = np.array(masks, dtype=bool)

        if self.num_timesteps < learning_starts or \
           np.random.random() < self.exploration_rate:
            legal = np.where(masks)[0]
            action = np.array([np.random.choice(legal)]) if len(legal) \
                else np.array([0])
        else:
            with torch.no_grad():
                obs_tensor = torch.as_tensor(
                    self._last_obs, dtype=torch.float32,
                    device=self.device)
                q_values = self.q_net(obs_tensor).cpu().numpy()[0]
                q_values[~masks] = -1e9
                action = np.array([int(np.argmax(q_values))])
        return action, action
