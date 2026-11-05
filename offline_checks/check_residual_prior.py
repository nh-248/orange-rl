"""Offline check of the residual nearest-first prior (2026-10-14):
Q = network - PRIOR_WEIGHT * dist_to_tool. An untrained sequencer must be greedy
nearest-first, the prior must reach every Q-value (online, target, acting, eval), it must
survive save/load, and v5 models (no prior) must behave exactly as before."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.argv.append('--prior')                      # trainer module reads its switches at import
import os, tempfile, types
import numpy as np
import torch as th
import gymnasium as gym

import orange_rl.run_hier_experiments as rh
from orange_rl.set_policy import SetDQNPolicy, SetQNetwork
from orange_rl.masked_dqn import SequencerDDQN, SMDPMaskedReplayBuffer
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as H

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

N, F, G, DI = H.N_MAX_FRUIT, H.HL_FEATURES, H.GLOBAL_FEATURES, H.HL_DIST_INDEX

class SetEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (N * F + G,), np.float32)
    action_space = gym.spaces.Discrete(N)
    def __init__(self):
        self.rng = np.random.default_rng(0)
    def _obs(self):
        o = np.zeros((N, F), np.float32); k = self.rng.integers(2, 8)
        o[:k] = self.rng.uniform(0, 1, (k, F)); o[:k, F - 1] = 1.0
        self.mask = np.zeros(N, bool); self.mask[:k] = True
        return np.concatenate([o.reshape(-1), self.rng.normal(size=G)]).astype(np.float32)
    def action_masks(self):
        return self.mask
    def reset(self, seed=None, options=None):
        return self._obs(), {}
    def step(self, a):
        return self._obs(), 1.0, bool(self.rng.random() < 0.2), False, \
            {"discount": 0.9, "action_mask": self.mask.copy()}

# 1. trainer switch and names
show(f"--prior -> its own names: {rh.MODEL_PREFIX}, {rh.CSV_NAME}, {os.path.basename(rh.TB_DIR)}",
     rh.MODEL_PREFIX == 'hier_v9r' and rh.CSV_NAME == 'results_hier_v9r.csv'
     and rh.TB_DIR.endswith('tb_hier_v9r'))   # v9 = env-v6 (2026-11-04)
stub = types.SimpleNamespace(unwrapped=types.SimpleNamespace(N_MAX_FRUIT=N, HL_FEATURES=F,
                                                             HL_DIST_INDEX=DI))
kw = rh.make_policy_kwargs(stub)
show(f"policy gets prior_weight={kw.get('prior_weight')} on feature {kw.get('prior_index')} "
     f"(dist_to_tool); alive flag still last", kw.get('prior_weight') == 6.0 and kw.get('prior_index') == 12
     and kw['alive_index'] == F - 1)
show("hyperparameters other than the prior: the current recipe (exploration 0.3, network [128]; since R55 "
     "5,000 decisions and a 20,000 memory, checked in check_training_recipe.py)",
     rh.HYPERPARAMS['exploration_fraction'] == 0.3 and rh.TOTAL_TIMESTEPS == 5000
     and rh.HYPERPARAMS['buffer_size'] == 20_000 and kw['net_arch'] == [128])

# 2. the prior is exactly an additive fixed term
env = SetEnv()
base_kw = dict(n_slots=N, slot_features=F, alive_index=F - 1, net_arch=[128])
th.manual_seed(0); m0 = SequencerDDQN(SetDQNPolicy, env, policy_kwargs=base_kw, learning_starts=10,
                                      replay_buffer_class=SMDPMaskedReplayBuffer, seed=0)
m1 = SequencerDDQN(SetDQNPolicy, env, policy_kwargs={**base_kw, 'prior_weight': 6.0, 'prior_index': DI},
                   learning_starts=10, replay_buffer_class=SMDPMaskedReplayBuffer, seed=0)
m1.policy.load_state_dict(m0.policy.state_dict())
obs = th.as_tensor(np.stack([env._obs() for _ in range(64)]))
q0, q1 = m0.q_net(obs), m1.q_net(obs)
dist = obs[:, :N * F].reshape(64, N, F)[:, :, DI]
show("Q_prior = Q_network - 6.0 * dist_to_tool, exactly (same weights)",
     th.allclose(q1, q0 - 6.0 * dist, atol=1e-5))
show("the prior adds NO parameters (it is fixed, not learned)",
     sum(p.numel() for p in m0.policy.parameters()) == sum(p.numel() for p in m1.policy.parameters()))
show("target net carries the same prior (so the Double-DQN target uses it too)",
     m1.q_net_target.prior_weight == 6.0 and m1.q_net_target.prior_index == DI)

# 3. untrained = nearest-first (head output ~0); with default init: how often already
with th.no_grad():
    for p in m1.q_net.head[-1].parameters():
        p.zero_()
agree = 0
for _ in range(500):
    o = env._obs(); mk = env.mask
    q = rh._masked_greedy(m1, o, mk)
    d = o[:N * F].reshape(N, F)[:, DI]
    agree += q == int(np.where(mk)[0][np.argmin(d[mk])])
show(f"head output zero -> greedy == nearest by dist feature on {agree}/500 states", agree == 500)
m2 = SequencerDDQN(SetDQNPolicy, env, policy_kwargs={**base_kw, 'prior_weight': 6.0, 'prior_index': DI},
                   seed=3, replay_buffer_class=SMDPMaskedReplayBuffer)
agree2 = sum(rh._masked_greedy(m2, (o := env._obs()), env.mask) ==
             int(np.where(env.mask)[0][np.argmin(o[:N * F].reshape(N, F)[:, DI][env.mask])])
             for _ in range(500))
print(f"      (default random init, uniform random features: greedy == nearest on {agree2}/500 states)")

# 4. on the REAL high-level observation, argmin of the prior == the real nearest-first rule
h = object.__new__(H)
rng = np.random.default_rng(1)
tool = np.array([0.45, 0.15, 0.45])
h.N_POSES = 12
h.oranges = [dict(pos=rng.uniform([-0.6, 0.2, 0.3], [0.6, 1.0, 1.1]).astype(np.float32),
                  picked=False, resolved=False) for _ in range(12)]
h._get_tool0_position = lambda: tool
h._get_joint_angles = lambda: np.zeros(6)
h._known_fruit = lambda: list(range(len(h.oranges)))
h._reachable = lambda o: True
h._access = lambda: {i: dict(n_wood=6, n_free=4, n_blockers=0, n_unlocks=0) for i in range(len(h.oranges))}
h._fruit_reachability = lambda p: 0.5
h._occlusion_feature = lambda p: 0.5
h._retries_left = lambda o: 1.0
real = types.SimpleNamespace(unwrapped=h)
ok = 0
for trial in range(50):
    for o in h.oranges:
        o["pos"] = rng.uniform([-0.6, 0.2, 0.3], [0.6, 1.0, 1.1]).astype(np.float32)
    mk = rng.random(12) < 0.6; mk[rng.integers(12)] = True
    ob = h._get_observation()
    ok += rh._masked_greedy(m1, ob, np.pad(mk, (0, N - 12))) == rh._nearest_first(real, mk)
show(f"real observation + real nearest-first rule: untrained prior sequencer agrees {ok}/50", ok == 50)

# 5. a DDQN update runs with the prior, and save/load keeps it; a v5-style model has none
m1.learn(200)
d = tempfile.mkdtemp()
m1.save(os.path.join(d, 'r.zip')); m0.save(os.path.join(d, 'v5.zip'))
l1, l0 = SequencerDDQN.load(os.path.join(d, 'r.zip')), SequencerDDQN.load(os.path.join(d, 'v5.zip'))
show("training steps run with the prior (Double-DQN target, masks, SMDP discounts)", m1.num_timesteps == 200)
show("save -> load keeps prior_weight 6.0 on online and target nets",
     l1.q_net.prior_weight == 6.0 and l1.q_net_target.prior_weight == 6.0)
show("a model saved without a prior (like hier_v5) loads with prior 0 and identical outputs",
     l0.q_net.prior_weight == 0.0 and th.allclose(l0.q_net(obs), m0.q_net(obs), atol=1e-6))

print("\nALL CHECKS PASSED")
