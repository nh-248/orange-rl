from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer


class SMDPReplayBufferSamples(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor
    rewards: torch.Tensor
    discounts: torch.Tensor    # per-transition gamma^(dt/T0); NaN -> use model.gamma
    next_masks: torch.Tensor   # legal actions in the NEXT state (bool)


class RhoReward:
    """Picklable reward for the v4 pose selector (R54): pick_reward * (picked - rho * dt), rho in
    fruit per second, updated in place while rho is learned (the replay buffer is pickled at
    every checkpoint, so this cannot be a lambda)."""
    def __init__(self, rho, pick_reward=10.0):
        self.rho, self.pick_reward = float(rho), float(pick_reward)

    def __call__(self, picked, dt):
        return self.pick_reward * (np.asarray(picked, dtype=np.float64) - self.rho * np.asarray(dt, dtype=np.float64))


class SMDPMaskedReplayBuffer(ReplayBuffer):
    """ReplayBuffer that ALSO stores, per transition, (a) the SMDP time discount
    info["discount"] and (b) the next state's action mask info["action_mask"].

    (a) lets the TD target use gamma^(dt/T0) for temporally-extended options instead
        of one flat gamma per decision (Sutton, Precup & Singh 1999).
    (b) lets the Double-DQN target take its argmax over LEGAL next actions only.
        Without it, the online net can select an empty/picked/deferred slot whose
        Q-value was never trained (illegal actions are never taken) and bootstrap
        from it -- a likely source of the peak-then-regress training curves.

    Back-compatible: an env that provides neither key gets discount=NaN (-> flat
    model.gamma) and an all-True mask (-> original unmasked target).

    (c) R54: it also stores info["picked"] and info["dt"]. If `reward_fn(picked, dt)` is set
        (the v4 pose selector, whose orchard rate rho is learned during training), the rewards
        of a sampled batch are RECOMPUTED with the current rho, so old transitions are not
        scored at an out-of-date exchange rate. Unset (None) = the stored rewards, as before."""

    reward_fn = None

    def __init__(self, buffer_size, observation_space, action_space, *args, **kwargs):
        super().__init__(buffer_size, observation_space, action_space, *args, **kwargs)
        self.n_actions = int(action_space.n)
        self.discounts = np.full((self.buffer_size, self.n_envs), np.nan, dtype=np.float32)
        self.next_masks = np.ones((self.buffer_size, self.n_envs, self.n_actions), dtype=bool)
        self.picked = np.full((self.buffer_size, self.n_envs), np.nan, dtype=np.float32)
        self.dts = np.full((self.buffer_size, self.n_envs), np.nan, dtype=np.float32)

    def add(self, obs, next_obs, action, reward, done, infos):
        # record at the CURRENT self.pos, before super().add() advances it
        self.discounts[self.pos] = np.array(
            [info.get("discount", np.nan) for info in infos], dtype=np.float32)
        self.next_masks[self.pos] = np.array(
            [np.asarray(info.get("action_mask", np.ones(self.n_actions, dtype=bool)),
                        dtype=bool) for info in infos])
        self.picked[self.pos] = np.array([info.get("picked", np.nan) for info in infos], dtype=np.float32)
        self.dts[self.pos] = np.array([info.get("dt", np.nan) for info in infos], dtype=np.float32)
        super().add(obs, next_obs, action, reward, done, infos)

    def _get_samples(self, batch_inds, env=None):
        # Mirrors SB3 2.3.0 ReplayBuffer._get_samples, plus discounts/next_masks
        # gathered with the SAME env_indices.
        env_indices = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))
        if self.optimize_memory_usage:
            next_obs = self._normalize_obs(
                self.observations[(batch_inds + 1) % self.buffer_size, env_indices, :], env)
        else:
            next_obs = self._normalize_obs(self.next_observations[batch_inds, env_indices, :], env)
        rewards = self.rewards[batch_inds, env_indices].reshape(-1, 1)
        if self.reward_fn is not None:                 # R54: re-score at the current rho
            p = self.picked[batch_inds, env_indices].reshape(-1, 1)
            d = self.dts[batch_inds, env_indices].reshape(-1, 1)
            ok = ~(np.isnan(p) | np.isnan(d))
            rewards = np.where(ok, self.reward_fn(np.nan_to_num(p), np.nan_to_num(d)), rewards).astype(np.float32)
        data = (
            self._normalize_obs(self.observations[batch_inds, env_indices, :], env),
            self.actions[batch_inds, env_indices, :],
            next_obs,
            (self.dones[batch_inds, env_indices]
             * (1 - self.timeouts[batch_inds, env_indices])).reshape(-1, 1),
            self._normalize_reward(rewards, env),
            self.discounts[batch_inds, env_indices].reshape(-1, 1),
            self.next_masks[batch_inds, env_indices, :],
        )
        return SMDPReplayBufferSamples(*tuple(map(self.to_torch, data)))


class MaskedDQN(DQN):
    """
    DOUBLE DQN with training-time action masking.

    - Masking (see _sample_action): during exploration only legal actions are
      sampled; during exploitation illegal-action Q-values are set to -inf.
    - Double DQN (see train): the TD target selects the next action with the
      ONLINE net and evaluates it with the TARGET net, removing the single-DQN
      max-operator overestimation bias. SB3's stock DQN is single-DQN; this
      override is what makes it genuinely Double DQN.

    With SMDPMaskedReplayBuffer (replay_buffer_class=...), the target additionally
    (a) masks illegal NEXT-state actions in the argmax and (b) uses the per-transition
    SMDP discount gamma^(dt/T0). With SB3's default ReplayBuffer it falls back to the
    original unmasked, flat-gamma target (e.g. for the already-trained low level).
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
            target_q_values = self._ddqn_target(replay_data)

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

    def _ddqn_target(self, replay_data):
        """Masked, SMDP-discounted Double-DQN target for a replay batch (shared by train()
        and SequencerDQfD.train())."""
        with torch.no_grad():
            # DOUBLE DQN: online net SELECTS the next action, target net EVALUATES it
            next_q_online = self.q_net(replay_data.next_observations)
            next_masks = getattr(replay_data, "next_masks", None)
            if next_masks is not None:
                # MASKED target: select only among LEGAL next actions
                next_masks = next_masks.bool()
                next_q_online = next_q_online.masked_fill(~next_masks, -1e9)
            next_actions = next_q_online.argmax(dim=1, keepdim=True)
            next_q_values = self.q_net_target(
                replay_data.next_observations).gather(1, next_actions)
            if next_masks is not None:
                # no legal next action (episode over) -> bootstrap value 0
                next_q_values = next_q_values * next_masks.any(dim=1, keepdim=True)
            # SMDP discount: gamma^(dt/T0) per transition when the env provides it
            discounts = getattr(replay_data, "discounts", None)
            if discounts is None:
                gamma = self.gamma
            else:
                gamma = torch.where(torch.isnan(discounts),
                                    torch.full_like(discounts, self.gamma), discounts)
            target_q_values = replay_data.rewards + \
                (1 - replay_data.dones) * gamma * next_q_values
        return target_q_values


class SequencerDDQN(MaskedDQN):
    """High-level sequencer variant of MaskedDQN.

    Inherits the Double-DQN target (train) and masked-greedy exploitation, but
    replaces the low-level's pose/skip-biased exploration with UNIFORM sampling
    over the legal (unmasked) actions -- correct for the sequencer, whose actions
    are 'target fruit i' with no skip and no pose structure to bias toward.

    LEAVE (2026-11-05, ledger R51): when the network has a leave action (the last one), an
    exploratory move leaves with probability LEAVE_EXPLORE_SHARE and otherwise picks a uniform
    legal fruit. Uniform over fruit + leave would end ~1 in 6 exploratory moves' trees early
    (5-6 legal fruit) and starve the late-tree states of data; Q(leave) is a terminal value and
    needs few samples. Set before any result (like the low level's 10% skip share).
    """
    LEAVE_EXPLORE_SHARE = 0.05

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if hasattr(self.env, 'env_method'):
            masks = self.env.env_method('action_masks')[0]
        else:
            masks = self.env.action_masks()
        masks = np.array(masks, dtype=bool)

        if self.num_timesteps < learning_starts or \
           np.random.random() < self.exploration_rate:
            legal = np.where(masks)[0]
            if getattr(self.q_net, 'has_leave', False) and len(legal):
                leave = masks.shape[0] - 1
                fruit = legal[legal != leave]
                go = masks[leave] and (len(fruit) == 0 or np.random.random() < self.LEAVE_EXPLORE_SHARE)
                action = np.array([leave]) if go else np.array([np.random.choice(fruit)])
            else:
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


class SequencerDQfD(SequencerDDQN):
    """SequencerDDQN + DQfD's second phase (Hester et al., AAAI 2018), 2026-10-19.

    The demonstrations sit at the START of the replay memory (indices 0 .. n_demos-1, put there
    by imitation.demos_into_buffer before training; the 5,000 memory is never full in a run, so
    they are never overwritten). Every fine-tuning batch gets the usual masked Double-DQN TD
    loss on ALL samples PLUS, on the demonstration samples in it, the same large-margin loss as
    in pretraining:  J = J_TD + lam * (1/B) * sum over demo samples of
                         [ max_{legal a} (Q(s,a) + l(a_E,a)) - Q(s,a_E) ].
    Summed over the batch and divided by the batch size, as in DQfD (the supervised loss is zero
    for the agent's own data), so its pull weakens as the agent's own experience fills the
    memory. Same margin and weight as pretraining (DQfD uses one weight in both phases).
    Sampling is uniform (DQfD used prioritised replay with a demonstration bonus)."""

    n_demos = 0              # demonstrations at replay indices 0 .. n_demos-1
    demo_masks = None        # (n_demos, A) legal actions in each demonstration state
    demo_margin = 8.0
    demo_lambda = 1.0

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        rb = self.replay_buffer
        if not self.n_demos or self.demo_masks is None:
            return super().train(gradient_steps, batch_size)
        if rb.full:                                  # demos overwritten: plain DDQN from here
            self.n_demos = 0
            return super().train(gradient_steps, batch_size)
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        masks = torch.as_tensor(np.asarray(self.demo_masks, dtype=bool), device=self.device)
        losses, margins, demo_frac = [], [], []
        for _ in range(gradient_steps):
            inds = np.random.randint(0, rb.pos, size=batch_size)
            data = rb._get_samples(inds, env=self._vec_normalize_env)
            target = self._ddqn_target(data)
            q_all = self.q_net(data.observations)
            act = data.actions.long()
            loss = F.smooth_l1_loss(q_all.gather(1, act), target)
            is_demo = inds < self.n_demos
            marg = torch.zeros((), device=self.device)
            if is_demo.any():
                sel = torch.as_tensor(np.where(is_demo)[0], device=self.device)
                qd, ad = q_all[sel], act[sel]
                md = masks[torch.as_tensor(inds[is_demo], device=self.device)]
                l = torch.full_like(qd, float(self.demo_margin)).scatter(1, ad, 0.0)
                best = (qd + l).masked_fill(~md, -1e9).max(1, keepdim=True).values
                marg = (best - qd.gather(1, ad)).sum() / batch_size
                loss = loss + self.demo_lambda * marg
            losses.append(loss.item()); margins.append(float(marg)); demo_frac.append(is_demo.mean())
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))
        self.logger.record("train/demo_margin_loss", np.mean(margins))
        self.logger.record("train/demo_fraction", np.mean(demo_frac))
