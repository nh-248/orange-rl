"""End-to-end check that the v4 pose selector's objective (R54) LEARNS to drop a fruit that is not
worth its time. Toy tree (no simulator): each fruit is 'easy' (pose 0 works 90% of the time in
10 s) or 'hard' (every pose works 10% of the time and takes 30 s). At rho = 160 fruit/h an easy
attempt is worth 10 * (0.9 - rho * 10) = +4.6, a hard one 10 * (0.1 - rho * 30) = -12.3, and a
drop (skip) 10 * (0 - rho * 0.5) = -0.2. Same MaskedDQN (pose-biased exploration),
SMDPMaskedReplayBuffer + RhoReward and per-attempt discount (0 at the attempt's end) as the
trainer."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
import torch as th
import gymnasium as gym
from orange_rl.masked_dqn import MaskedDQN, SMDPMaskedReplayBuffer, RhoReward

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

RHO = 160.0 / 3600.0
NP = 4                                   # poses + skip (last)


class ToyFruit(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)    # [hard flag, fruit left / 10]
    action_space = gym.spaces.Discrete(NP + 1)
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.queue = list(self.np_random.random(10) < 0.4)           # True = hard
        return self._obs(), {}
    def _obs(self):
        return np.array([float(self.queue[0]) if self.queue else 0.0, len(self.queue) / 10], np.float32)
    def action_masks(self):
        return np.ones(NP + 1, bool)                                  # free skip: always legal
    def step(self, a):
        hard = self.queue[0]
        if a == NP:
            dt, picked, end = 0.5, 0, True
        else:
            ok = self.np_random.random() < (0.1 if hard else (0.9 if a == 0 else 0.1))
            dt, picked = (30.0 if hard else 10.0), int(ok)
            end = bool(ok) or self.np_random.random() < 0.3            # a failure may end the attempt
        if end:
            self.queue.pop(0)
        term = not self.queue
        r = float(RhoReward(RHO)(picked, dt))
        return self._obs(), r, term, False, dict(picked=picked, dt=dt, attempt_end=end,
                                                 discount=0.0 if end else 1.0,
                                                 action_mask=self.action_masks())


th.manual_seed(0); np.random.seed(0)
env = ToyFruit()
model = MaskedDQN("MlpPolicy", env, gamma=0.95, seed=0, learning_rate=1e-3, batch_size=32, buffer_size=20_000,
                  learning_starts=200, exploration_fraction=0.3, exploration_final_eps=0.05,
                  target_update_interval=500, train_freq=4, gradient_steps=4,
                  replay_buffer_class=SMDPMaskedReplayBuffer, policy_kwargs=dict(net_arch=[64, 64]))
model.replay_buffer.reward_fn = RhoReward(RHO)
model.learn(total_timesteps=8_000)
with th.no_grad():
    q_easy = model.q_net(th.tensor([[0.0, 0.5]])).numpy()[0]
    q_hard = model.q_net(th.tensor([[1.0, 0.5]])).numpy()[0]
print(f"Q easy fruit: {np.round(q_easy, 1)}   Q hard fruit: {np.round(q_hard, 1)}")
show("easy fruit: the learner attempts it with the good pose (argmax = pose 0)", int(np.argmax(q_easy)) == 0)
show("hard fruit: the learner DROPS it (argmax = skip), as the shared currency says it should",
     int(np.argmax(q_hard)) == NP)
q_exact = 10 * (0.9 - RHO * 10) / (1 - 0.1 * 0.7)   # +4.56 per try, a failed try retried w.p. 0.7
show(f"its values are in the shared units: Q(easy, pose 0) near the analytic {q_exact:.1f} per attempt "
     "(no bootstrap past the attempt), Q(skip) near -0.2",
     abs(q_easy[0] - q_exact) < 1.5 and abs(q_hard[NP] + 0.2) < 1.0)
print("ALL PASS")
