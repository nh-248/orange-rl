"""Offline check of the COUNT FIX (set_policy.SetQNetworkCount / SetDQNPolicyCount; decided 2026-12-07,
ROBUSTNESS_PLAN "SEQUENCER NETWORK"; agri-ws-17, 2026-12-11). No ROS, no simulator.
  1. NOTHING EXISTING CHANGED: set_policy.py at this tree starts with the file as it was before the count fix,
     byte for byte (the new classes are appended), and a saved 6-R124 order-learner model gives the same Q-values
     under this tree's code as under the pre-fix code (separate processes).
  2. EQUIVARIANT: permuting the fruit slots permutes the per-fruit Q-values; LEAVE is unchanged.
  3. PADDING: values in dead (not alive, masked) slots change no alive fruit's Q-value and not LEAVE.
  4. THE COUNT MATTERS ONLY IN THE NEW CLASS: 2 vs 6 identical alive fruit have the same mean and max, so the
     old network gives the same LEAVE and per-fruit values for both; the count network does not.
  5. SB3 save / load round trip keeps the class and the outputs; head / LEAVE input widths = 2h + 1 + G (+ h).
Usage: python3 offline_checks/check_set_count.py"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch as th                                                  # noqa: E402
import gymnasium as gym                                             # noqa: E402
from stable_baselines3 import DQN                                   # noqa: E402
from orange_rl.set_policy import SetDQNPolicy, SetDQNPolicyCount, SetQNetworkCount   # noqa: E402

N, F, ALIVE = 20, 16, 15
FAILS = []


def show(msg, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {msg}")
    if not ok:
        FAILS.append(msg)


# 1a. byte prefix against the pre-fix file: the newest commit whose set_policy.py has no count class
def git(*a):
    return subprocess.run(['git', '-C', HERE, *a], capture_output=True, text=True).stdout


base, pre = None, ''
for h in git('log', '--format=%H', '--', 'orange_rl/set_policy.py').split():
    txt = git('show', f'{h}:orange_rl/set_policy.py')
    if 'class SetQNetworkCount' not in txt:
        base, pre = h, txt
        break
now = open(os.path.join(HERE, 'orange_rl/set_policy.py')).read()
show(f'set_policy.py starts with the pre-fix file (commit {str(base)[:7]}) byte for byte ({len(pre)} bytes; '
     f'new classes appended)', len(pre) > 1000 and now.startswith(pre))

# 1b. a saved 6-R124 model: same Q under this tree's code and the pre-fix code
MODEL = '/home/eue/agri_ws/experiment_results/env6-R124/hier_v9ifd_final_seed0.zip'
PROBE = r'''
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from stable_baselines3 import DQN
m = DQN.load(sys.argv[2], device="cpu")
d = m.observation_space.shape[0]
x = np.random.default_rng(7).normal(size=(8, d)).astype(np.float32)
import torch as th
with th.no_grad():
    q = m.q_net(th.as_tensor(x)).numpy()
print(type(m.q_net).__name__, repr(q.round(6).tolist()))
'''
if os.path.exists(MODEL):
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(['git', '-C', HERE, 'worktree', 'add', '-q', '--detach', f'{td}/pre', base], check=True)
        try:
            outs = [subprocess.run([sys.executable, '-c', PROBE, root, MODEL], capture_output=True, text=True)
                    for root in (HERE, f'{td}/pre')]
        finally:
            subprocess.run(['git', '-C', HERE, 'worktree', 'remove', '--force', f'{td}/pre'])
    o0, o1 = (o.stdout.strip() for o in outs)
    show(f'saved 6-R124 model ({os.path.basename(MODEL)}): identical Q-values under this code and the pre-fix code '
         f'({o0[:40]}...)', bool(o0) and o0 == o1 and o0.startswith('SetQNetwork '))
    if not o0 or o0 != o1:
        print(outs[0].stderr[-800:], outs[1].stderr[-800:])
else:
    show(f'saved 6-R124 model present for the identity check ({MODEL})', False)

# a small env-shaped model for 2-5 (16 slot features, alive last, LEAVE action)
obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(N * F,), dtype=np.float32)
act_space = gym.spaces.Discrete(N + 1)


class Dummy(gym.Env):
    observation_space, action_space = obs_space, act_space

    def reset(self, seed=None, options=None):
        return np.zeros(N * F, np.float32), {}

    def step(self, a):
        return np.zeros(N * F, np.float32), 0.0, True, False, {}


kw = dict(n_slots=N, slot_features=F, alive_index=ALIVE, net_arch=[32])
th.manual_seed(0)
old = DQN(SetDQNPolicy, Dummy(), policy_kwargs=kw, seed=0, device='cpu', learning_starts=10 ** 9, buffer_size=100)
new = DQN(SetDQNPolicyCount, Dummy(), policy_kwargs=kw, seed=0, device='cpu', learning_starts=10 ** 9, buffer_size=100)
qo, qn = old.q_net, new.q_net
show('the count policy builds SetQNetworkCount (online and target)',
     isinstance(qn, SetQNetworkCount) and isinstance(new.q_net_target, SetQNetworkCount)
     and not isinstance(qo, SetQNetworkCount))
show('head input = h + 2h + 1 + G, LEAVE input = 2h + 1 + G (old: without the + 1)',
     qn.head[0].in_features == 32 + 64 + 1 and qn.leave_head[0].in_features == 64 + 1
     and qo.head[0].in_features == 32 + 64 and qo.leave_head[0].in_features == 64)


def make(n_alive, rng, same=False):
    s = rng.normal(size=(N, F)).astype(np.float32)
    if same:
        s[:] = s[0]
    s[:, ALIVE] = 0.0
    s[:n_alive, ALIVE] = 1.0
    return s


def q(net, s):
    with th.no_grad():
        return net(th.as_tensor(s.reshape(1, -1))).numpy()[0]


rng = np.random.default_rng(1)
ok_perm, ok_pad = True, True
for net in (qo, qn):
    for _ in range(5):
        s = make(7, rng)
        perm = rng.permutation(N)
        a, b = q(net, s), q(net, s[perm])
        ok_perm &= np.allclose(a[:N][perm], b[:N], atol=1e-5) and np.isclose(a[N], b[N], atol=1e-5)
        s2 = s.copy()
        s2[7:, :ALIVE] = rng.normal(size=(N - 7, ALIVE))          # junk in dead slots
        c = q(net, s2)
        live = np.r_[np.arange(7), N]                              # the alive fruit + LEAVE
        ok_pad &= np.allclose(a[live], c[live], atol=1e-5)
show('2. permuting the slots permutes the per-fruit Q and leaves LEAVE unchanged (old and new, 5 random states)',
     ok_perm)
show('3. junk in dead (masked) slots changes no alive fruit\'s Q and not LEAVE (old and new)', ok_pad)

base_s = make(2, np.random.default_rng(3), same=True)
more = base_s.copy()
more[:6, ALIVE] = 1.0                                               # 6 identical alive fruit instead of 2
lo, ln = q(qo, base_s), q(qo, more)
no, nn_ = q(qn, base_s), q(qn, more)
show(f'4a. old network: 2 vs 6 identical fruit give the same LEAVE ({lo[N]:+.5f} vs {ln[N]:+.5f}) and fruit value',
     np.isclose(lo[N], ln[N], atol=1e-6) and np.isclose(lo[0], ln[0], atol=1e-6))
show(f'4b. count network: 2 vs 6 identical fruit give different LEAVE ({no[N]:+.5f} vs {nn_[N]:+.5f}) and fruit value',
     abs(no[N] - nn_[N]) > 1e-5 and abs(no[0] - nn_[0]) > 1e-5)

with tempfile.TemporaryDirectory() as td:
    new.save(f'{td}/m')
    back = DQN.load(f'{td}/m', device='cpu')
    s = make(9, rng)
    show('5. save / load keeps SetQNetworkCount and the outputs',
         isinstance(back.q_net, SetQNetworkCount) and np.allclose(q(back.q_net, s), q(qn, s), atol=1e-6))

print('ALL PASS' if not FAILS else f'{len(FAILS)} FAILED')
sys.exit(1 if FAILS else 0)
