#!/usr/bin/env python3
"""check_option_logger.py -- the passive option log (2026-11-04) records exactly what the agent saw
and changes nothing. Fake env with a known script; no ROS, no Gazebo."""
import os
import shutil
import sys
import tempfile

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from orange_rl import option_logger as ol  # noqa: E402

ok = True


def check(cond, msg):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + msg)
    ok &= bool(cond)


class FakeHier(gym.Env):
    """3 fruit; picking fruit i takes 10*(i+1) s; fruit 1 fails once (plan_fail) with an escape."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (289,), np.float32)
    action_space = gym.spaces.Discrete(20)

    def reset(self, seed=None, options=None):
        self.oranges = [dict(pos=np.array([0.1 * i, 0.5, 0.8], np.float32), picked=False) for i in range(3)]
        self._ep_time, self.fail1 = 0.0, True
        self._option_primitives, self._option_escape_dt = [], 0.0
        return self._obs(), {}

    def _obs(self):
        o = np.zeros(289, np.float32); o[:3] = [q['picked'] for q in self.oranges]; o[-1] = self._ep_time
        return o

    def _get_observation(self):
        return self._obs()

    def action_masks(self):
        m = np.zeros(20, bool); m[:3] = [not q['picked'] for q in self.oranges]; return m

    def step(self, a):
        a = int(a)
        fail = a == 1 and self.fail1
        self._option_primitives = [dict(ll_obs=np.full(28, a, np.float32), ll_mask=np.ones(13, bool), ll_action=11,
                                        ll_reward=0.0 if fail else 10.0, ll_dt=10.0 * (a + 1), ll_discount=0.9,
                                        ll_next_mask=np.ones(13, bool), ll_end=True, ll_planned=True,
                                        ll_plan_s=0.1, ll_exec_s=2.0, ll_traj_s=2.0, ll_dep_plan_s=np.nan,
                                        ll_dep_traj_s=np.nan, ll_dep_vel=np.nan, ll_retreat_s=np.nan,
                                        ll_deposit=False)]
        self._option_escape_dt = 5.0 if fail else 0.0
        dt = 10.0 * (a + 1) + self._option_escape_dt
        if fail:
            self.fail1 = False
        else:
            self.oranges[a]['picked'] = True
        self._ep_time += dt
        term = not self.action_masks().any()
        return self._obs(), (0.0 if fail else 10.0), term, False, dict(
            dt=dt, tau=1, outcome='plan_fail' if fail else 'picked', action_mask=self.action_masks())


root = tempfile.mkdtemp(prefix='optlog_')
try:
    raw = FakeHier()
    env = Monitor(ol.OptionLogWrapper(raw, ol.condition_name('direct', True), root=root, run='t', arm='train'))
    ref = FakeHier()                                   # the same script without the logger
    seen, ret, ref_ret = [], [], []
    for seed, arm in ((9000, 'nearest'), (9001, 'nearest'), (9000, 'lam1.0')):
        check(ol.set_log_arm(env, arm), f'set_log_arm finds the logger through Monitor ({arm})')
        obs, _ = env.reset(seed=seed); r_obs, _ = ref.reset(seed=seed)
        for a in (1, 1, 0, 2):
            seen.append(obs.copy())
            obs, r, te, tr, info = env.step(a)
            ro, rr, rte, rtr, rinfo = ref.step(a)
            ret.append((obs.copy(), r, te, tr)); ref_ret.append((ro, rr, rte, rtr))
            if te:
                break
    env.reset(seed=9002)                               # flushes the last tree; empty trees are not written
    check(all(np.array_equal(a[0], b[0]) and a[1:] == b[1:] for a, b in zip(ret, ref_ret)),
          'passive: every step returns exactly what the env without the logger returns')
    base = os.path.join(root, 'direct_perception', 't')
    check(sorted(os.listdir(base)) == ['lam1.0', 'nearest'], 'one folder per arm, under its condition')
    files = sorted(os.listdir(os.path.join(base, 'nearest')))
    check(len(files) == 2 and all(f.startswith('ep_900') for f in files), f'one file per tree ({files})')
    z = np.load(os.path.join(base, 'nearest', [f for f in files if f.startswith('ep_9000')][0]))
    check(list(z['action']) == [1, 1, 0, 2] and list(z['picked']) == [0, 1, 1, 1],
          'actions and picks in order (first attempt on fruit 1 failed)')
    check(list(z['outcome']) == ['plan_fail', 'picked', 'picked', 'picked'], 'outcomes recorded')
    check(np.array_equal(z['obs'][0], seen[0]) and np.array_equal(z['obs'][1], z['next_obs'][0]),
          'obs = what the agent saw before its choice; next_obs = the following obs')
    check(np.allclose(z['dt'], [25, 20, 10, 30]) and np.allclose(z['escape_dt'], [5, 0, 0, 0]),
          'option durations incl. the escape after the failed option')
    check(np.allclose(z['t0'], [0, 25, 45, 55]), 'modelled start time of every option')
    check(z['mask'][0][:3].all() and not z['next_mask'][-1].any(), 'masks before and after')
    check(len(z['ll_k']) == 4 and list(z['ll_k']) == [0, 1, 2, 3] and z['ll_obs'].shape == (4, 28),
          'one low-level row per pose decision, linked to its option')
    check(np.allclose(z['ll_plan_s'], 0.1) and np.isnan(z['ll_dep_plan_s']).all(),
          'time components stored (NaN where there was no carry)')
    check(np.allclose(z['pos_true'][0], [0.1, 0.5, 0.8]), 'the chosen fruit position')
    # a restart re-runs a tree: the loader keeps the last file per (arm, seed)
    ol.DEFAULT_ROOT, old_root = root, ol.DEFAULT_ROOT
    env2 = Monitor(ol.OptionLogWrapper(FakeHier(), ol.condition_name('direct', True), root=root, run='t', arm='nearest'))
    env2.reset(seed=9000); env2.step(0); env2.close()
    trees = ol.load_option_logs('direct_perception/t/nearest')
    ol.DEFAULT_ROOT = old_root
    by_seed = {int(t['seed'][0]): len(t['action']) for t in trees}
    check(by_seed == {9000: 1, 9001: 4}, f'duplicate tree after a restart -> the later file wins ({by_seed})')
    # robustness: a broken env attribute does not break the run
    class Broken(FakeHier):                            # breaks only what the LOGGER reads
        def step(self, a):
            out = super().step(a)
            self._option_primitives = 5                # not a list -> the logger's loop fails
            return out
    eb = ol.OptionLogWrapper(Broken(), 'basket', root=root, run='t2')
    eb.reset(seed=1)
    try:
        out = eb.step(0)
        check(out[1] == 10.0, 'a logging error is reported and skipped; the step result is unchanged')
    except Exception as e:
        check(False, f'a logging error must not break the step ({e})')
    check(ol.condition_name('basket', False) == 'basket' and ol.condition_name('direct', False, True) == 'direct_smoke',
          'condition names keep basket / direct / perception / smoke apart')
finally:
    shutil.rmtree(root, ignore_errors=True)
print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
