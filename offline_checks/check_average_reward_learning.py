"""End-to-end check that the average-reward learner LEARNS the leaving decision (2026-11-05, R51).
Toy tree (no simulator): fruit are either quick (20 s per pick) or slow (300 s). At rho = 100 fruit
per hour a quick pick is worth 10 * (1 - rho * 20) = +4.4 and a slow one 10 * (1 - rho * 300) = -73,
so the throughput-optimal policy picks every quick fruit, then LEAVES instead of picking the slow
ones. The same SequencerDDQN + SetDQNPolicy (leave head) + SMDPMaskedReplayBuffer as the trainer,
average-reward transitions (discount 1)."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
import torch as th
import gymnasium as gym
from orange_rl.set_policy import SetDQNPolicy
from orange_rl.masked_dqn import SequencerDDQN, SMDPMaskedReplayBuffer

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

N, F, G = 8, 4, 2               # slots, features (x, slow flag, pad, alive), global
RHO = 100.0 / 3600.0
QUICK, SLOW = 20.0, 300.0


class ToyTree(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (N * F + G,), np.float32)
    action_space = gym.spaces.Discrete(N + 1)                      # + LEAVE
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        k = int(rng.integers(3, N + 1))
        self.alive = np.zeros(N, bool); self.alive[:k] = True
        self.slow = np.zeros(N, bool); self.slow[:k] = rng.random(k) < 0.5
        self.x = rng.uniform(0, 1, N)
        return self._obs(), {}
    def _obs(self):
        s = np.zeros((N, F), np.float32)
        s[:, 0], s[:, 1], s[:, F - 1] = self.x, self.slow, self.alive
        s[~self.alive] = 0.0
        return np.concatenate([s.reshape(-1), np.zeros(G)]).astype(np.float32)
    def action_masks(self):
        return np.append(self.alive, self.alive.any())
    @property
    def unwrapped(self):
        return self
    def step(self, a):
        if a == N:                                                 # LEAVE
            dt = 0.5; self.alive[:] = False
            return self._obs(), -10 * RHO * dt, True, False, dict(discount=1.0, action_mask=self.action_masks(),
                                                                  outcome="leave")
        dt = SLOW if self.slow[a] else QUICK
        self.alive[a] = False
        term = not self.alive.any()
        return self._obs(), 10.0 * (1 - RHO * dt), term, False, dict(discount=1.0, action_mask=self.action_masks(),
                                                                     outcome="picked")


th.manual_seed(0); np.random.seed(0)
env = ToyTree()
model = SequencerDDQN(SetDQNPolicy, env, gamma=0.95, seed=0, learning_rate=1e-3, batch_size=32,
                      buffer_size=20_000, learning_starts=200, exploration_fraction=0.3,
                      exploration_final_eps=0.05, target_update_interval=500, train_freq=4, gradient_steps=4,
                      replay_buffer_class=SMDPMaskedReplayBuffer,
                      policy_kwargs=dict(n_slots=N, slot_features=F, alive_index=F - 1, net_arch=[64]))
model.learn(total_timesteps=12_000)


def run(policy, n=300, seed=10_000):
    picks = time = 0.0; ok = 0
    for s in range(seed, seed + n):
        o, _ = env.reset(seed=s)
        quick0 = int((env.alive & ~env.slow).sum())
        got_quick = 0
        while env.action_masks().any():
            a = policy(o, env.action_masks())
            was_quick = a < N and not env.slow[a]
            o, r, term, trunc, info = env.step(a)
            got_quick += int(was_quick)
            picks += int(a < N); time += 0.5 if a == N else (QUICK if was_quick else SLOW)
            if term or trunc:
                break
        ok += int(got_quick == quick0)
    return 3600 * picks / (time + 30 * n), ok / n


def greedy(o, m):
    with th.no_grad():
        q = model.q_net(th.as_tensor(o[None])).numpy()[0]
    q[~m] = -1e9
    return int(np.argmax(q))


def stay_until_done(o, m):                                         # a rule that never leaves
    return int(np.where(m[:N])[0][0])


def oracle(o, m):                                                  # quick fruit, then leave
    quick = np.where(m[:N] & ~env.slow)[0]
    return int(quick[0]) if len(quick) else N


f_l, ok_l = run(greedy)
f_s, _ = run(stay_until_done)
f_o, _ = run(oracle)
print(f"fruit per hour (tau 30 s): learned {f_l:.1f}, stay-until-done {f_s:.1f}, oracle {f_o:.1f}")
show(f"the learner picks every quick fruit before leaving on {100 * ok_l:.0f}% of trees (first run: 95%)", ok_l >= 0.90)
show("the learner's throughput is near the oracle's (within 5%) and well above never leaving",
     f_l >= 0.95 * f_o and f_l > 1.5 * f_s)
print("ALL PASS")
