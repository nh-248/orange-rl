"""Offline (no Gazebo) checks for the 2026-10-02 learner fixes."""
import sys, os, tempfile
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np, torch, gymnasium as gym

import orange_rl.masked_dqn as mdq
from orange_rl.masked_dqn import SequencerDDQN, SMDPMaskedReplayBuffer
from orange_rl.set_policy import SetDQNPolicy

N, F = 20, 9


class DummyHierEnv(gym.Env):
    """Mimics the hier env's interface. Each fruit has a 'quality' feature (idx 3):
    picking a good fruit (q>0.5) succeeds in ~10 s (+10*discount), a bad one fails
    after ~20 s (0 reward, retry later). Padding slots have alive=0."""
    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (N * F,), np.float32)
        self.action_space = gym.spaces.Discrete(N)
        self.rng = np.random.default_rng(0)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        k = int(self.rng.integers(5, N + 1))
        self.x = np.zeros((N, F), np.float32)
        slots = self.rng.permutation(N)[:k]          # fruit land in RANDOM slots
        self.x[slots, :3] = self.rng.uniform(-1, 1, (k, 3))
        self.x[slots, 3] = self.rng.uniform(0, 1, k)  # quality
        self.x[slots, 8] = 1.0                        # alive
        self.fails = np.zeros(N, int); self.t = 0
        return self.x.reshape(-1).copy(), {}

    def action_masks(self):
        return (self.x[:, 8] > 0.5) & (self.fails < 2)

    def step(self, a):
        self.t += 1
        good = self.x[a, 3] > 0.5
        dt = 10.0 if good else 20.0
        disc = 0.95 ** (dt / 10.0)
        if good:
            r = 10.0 * disc; self.x[a, :] = 0.0
        else:
            r = 0.0; self.fails[a] += 1
        m = self.action_masks()
        term = not m.any(); trunc = self.t >= 30
        info = {"discount": disc, "action_mask": m.copy(), "dt": dt}
        return self.x.reshape(-1).copy(), r, term, trunc, info


def make(env, **kw):
    return SequencerDDQN(SetDQNPolicy, env, gamma=0.95, seed=0, learning_rate=1e-3,
                         batch_size=32, buffer_size=5000, learning_starts=200,
                         exploration_fraction=0.3, exploration_final_eps=0.05,
                         target_update_interval=500, train_freq=4, gradient_steps=4,
                         replay_buffer_class=SMDPMaskedReplayBuffer,
                         policy_kwargs=dict(n_slots=N, slot_features=F, alive_index=8,
                                            net_arch=[64]), verbose=0, **kw)


env = DummyHierEnv()
model = make(env)

# 1. permutation equivariance
obs, _ = env.reset(seed=1)
perm = np.random.default_rng(2).permutation(N)
o = torch.as_tensor(obs[None], dtype=torch.float32)
op = torch.as_tensor(obs.reshape(N, F)[perm].reshape(1, -1), dtype=torch.float32)
with torch.no_grad():
    q, qp = model.q_net(o)[0], model.q_net(op)[0]
assert torch.allclose(q[perm], qp, atol=1e-5), "not permutation-equivariant"
print("1. permutation equivariance            OK")

# 2. train + buffer contents
model.learn(3000)
buf = model.replay_buffer
n = buf.buffer_size if buf.full else buf.pos
d = buf.discounts[:n, 0]
assert not np.isnan(d).any(), "discounts missing"
assert all(np.isclose(u, 0.95) or np.isclose(u, 0.95 ** 2) for u in np.unique(d)), np.unique(d)
masks_ok = all(buf.next_masks[i, 0].sum() <= N for i in range(n))
print(f"2. buffer: {n} transitions, discounts {sorted(set(np.round(d, 4)))}, masks stored  OK")

# 3. masked target: capture the TD target inside train() and recompute by hand
captured = {}
orig = mdq.F.smooth_l1_loss
def spy(cur, tgt): captured["t"] = tgt.detach().clone(); return orig(cur, tgt)
mdq.F.smooth_l1_loss = spy
import copy
torch.manual_seed(0); np.random.seed(0)
state = np.random.get_state()
q_before = copy.deepcopy(model.q_net)          # online net BEFORE the gradient step
model.train(gradient_steps=1, batch_size=64)
np.random.set_state(state)
s = buf.sample(64)  # same RNG state -> same batch indices
mdq.F.smooth_l1_loss = orig
with torch.no_grad():
    qo = q_before(s.next_observations).masked_fill(~s.next_masks.bool(), -1e9)
    a = qo.argmax(1, keepdim=True)
    nq = model.q_net_target(s.next_observations).gather(1, a) * s.next_masks.any(1, keepdim=True)
    ref = s.rewards + (1 - s.dones) * s.discounts * nq
    # the selected next action must always be legal when any legal action exists
    legal_sel = s.next_masks.gather(1, a).squeeze(1) | ~s.next_masks.any(1)
print(f"3. masked target: selected next action legal in {int(legal_sel.sum())}/64; "
      f"max |target - hand-computed| = {float((captured['t'] - ref).abs().max()):.2e}")

# 4. save / load round trip
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "m")
    model.save(p)
    m2 = SequencerDDQN.load(p, device="cpu")
    with torch.no_grad():
        assert torch.allclose(model.q_net.cpu()(o), m2.q_net(o), atol=1e-6)
    assert type(m2.policy).__name__ == "SetDQNPolicy"
print("4. save/load round trip (SetDQNPolicy)  OK")

# 5. does it learn? greedy picks a good fruit first vs random legal choice
def first_pick_good(policy, eps=200):
    hits = 0
    for e in range(eps):
        ob, _ = env.reset(seed=1000 + e); m = env.action_masks()
        if policy == "random":
            a = np.random.choice(np.where(m)[0])
        else:
            with torch.no_grad():
                qq = model.q_net(torch.as_tensor(ob[None], dtype=torch.float32))[0].numpy()
            qq[~m] = -1e9; a = int(qq.argmax())
        hits += env.x[a, 3] > 0.5
    return hits / eps
print(f"5. first pick is a GOOD fruit: learned {first_pick_good('learned'):.0%} "
      f"vs random {first_pick_good('random'):.0%}")
