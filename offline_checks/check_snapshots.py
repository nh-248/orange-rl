"""Offline check of the training snapshots (2026-10-14): ResumeCheckpoint keeps a copy of
the model at every checkpoint, named by its true step, also across a resume."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import os, tempfile
import numpy as np
import gymnasium as gym
from stable_baselines3 import DQN
from orange_rl.training_callbacks import ResumeCheckpoint

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

class E(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (3,), np.float32)
    action_space = gym.spaces.Discrete(2)
    def reset(self, seed=None, options=None):
        self.t = 0; return np.zeros(3, np.float32), {}
    def step(self, a):
        self.t += 1; return np.zeros(3, np.float32), 1.0, self.t >= 7, False, {}

d = tempfile.mkdtemp()
ck, bf, sn = (os.path.join(d, x) for x in ('ckpt', 'buf', 'snap_seed0'))
m = DQN('MlpPolicy', E(), learning_starts=10, buffer_size=500, verbose=0)
m.learn(120, callback=ResumeCheckpoint(ck, bf, save_freq=50, snapshot_stem=sn))
show(f"snapshots at every checkpoint: {sorted(os.listdir(d))}",
     all(os.path.exists(f'{sn}_step{n}.zip') for n in (50, 100)) and os.path.exists(ck + '.zip'))
m2 = DQN.load(ck + '.zip', env=E())
m2.learn(110, reset_num_timesteps=False, callback=ResumeCheckpoint(ck, bf, save_freq=50, snapshot_stem=sn))
show("after a resume the names use the TRUE step (150, 200), not the calls since resuming",
     os.path.exists(f'{sn}_step150.zip') and os.path.exists(f'{sn}_step200.zip'))
show("a snapshot loads as a normal model", DQN.load(f'{sn}_step150.zip').num_timesteps == 150)
before = set(os.listdir(d))
m.learn(60, callback=ResumeCheckpoint(ck + 'x', bf + 'x', save_freq=50))
show("without snapshot_stem nothing extra is written (low-level trainer unchanged)",
     {f for f in set(os.listdir(d)) - before if 'snap' in f} == set())
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py').read()
show("high-level trainer passes snapshot_stem <prefix>_snap_seed<N>",
     "snapshot_stem=snap_stem" in src and "_snap_seed{seed}'" in src)
print("\nALL CHECKS PASSED")
