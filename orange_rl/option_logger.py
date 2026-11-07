#!/usr/bin/env python3
"""
option_logger.py -- passive record of every option (high level) and every pose decision inside
it (low level), for later offline work (2026-11-04, ROBUSTNESS_PLAN: E2 fast surrogate
simulator, E7b off-policy low-level updates, E9a learned cost model).

PASSIVE: it never changes an action, an observation, a reward or a result. It is a gym
wrapper on the OUTSIDE of the env (inside Monitor), so it sees exactly what the learner and the
rules see: for perception runs, the observation and mask AFTER the post-option look.

Files (one per tree, written when the next tree starts and at exit, so a power cut loses at
most the current tree):
    <root>/<condition>/<run>/<arm>/ep_<reset seed>_<unix ms>.npz
condition = basket | direct (+ _perception[_touch]) (+ _smoke): the conditions are never mixed
(_touch = the Q17 contact rule, a contact also discovers the touched fruit).
run = $SUPERVISE_RUN (set by scripts/supervise.sh) or <script>_<start time>.
arm = the rule / model being evaluated ("train" and "demos" for training and demonstrations).
A supervisor restart re-runs unfinished trees, so a tree can appear twice: load_option_logs()
keeps the LAST file per (arm, seed).

Per option (prefix none): seed, k (decision index), t0 (modelled s at the start), obs, mask,
action, reward, next_obs, next_mask, terminated, truncated, dt, tau, picked (0/1), outcome,
pos_true, pos_known (the chosen fruit's true and believed position), escape_dt (fruit to fruit:
time of the return to the park pose after a failed option, included in dt), contacts / misses /
known, brushes, brushed_fruit, touch_discovered (perception runs: cumulative counters for the
tree after the option; -1 otherwise).
Per pose decision (prefix ll_): ll_k (its option's k), ll_obs, ll_mask, ll_action, ll_reward,
ll_dt, ll_discount, ll_next_mask, ll_end (the option ended after this decision). The next low-
level observation is the following row's ll_obs within the same tree. Time components behind
ll_dt, RAW sim values before any real-speed rescaling (re-score the time model offline):
ll_planned, ll_plan_s, ll_exec_s, ll_traj_s (approach), ll_deposit, ll_dep_plan_s, ll_dep_traj_s,
ll_dep_vel, ll_retreat_s (retreat + carry/release after a pick; NaN when there was none).
Switch off with ORANGE_RL_OPTION_LOG=0.
"""
import atexit
import glob
import os
import sys
import time

import gymnasium as gym
import numpy as np

def default_root():
    """R60: option logs live in the results folder of the current environment revision."""
    if DEFAULT_ROOT:                               # set explicitly (e.g. by a check)
        return DEFAULT_ROOT
    from orange_rl.paths import results_root
    return os.path.join(results_root(), 'option_logs')


DEFAULT_ROOT = None            # resolved by default_root() (kept for callers that pass root=)


def condition_name(topology, perception, smoke=False, touch=False):
    return (('direct' if topology == 'direct' else 'basket')
            + (('_perception' + ('_touch' if touch else '')) if perception else '')
            + ('_smoke' if smoke else ''))


def default_run_name():
    return os.environ.get('SUPERVISE_RUN') or (
        os.path.splitext(os.path.basename(sys.argv[0] or 'python'))[0] + time.strftime('_%Y%m%d-%H%M%S'))


class OptionLogWrapper(gym.Wrapper):
    def __init__(self, env, condition, root=None, run=None, arm='untagged'):
        root = root or default_root()
        super().__init__(env)
        self.dir = os.path.join(root, condition, run or default_run_name())
        self.arm = arm
        self._ep, self._seed, self._last_obs = None, None, None
        atexit.register(self.flush)

    # ── episode boundaries ──
    def reset(self, **kw):
        self.flush()
        out = self.env.reset(**kw)
        self._seed = kw.get('seed')
        self._ep = dict(opt=[], ll=[])
        self._last_obs = np.asarray(out[0], np.float32)  # what the agent sees for its first choice
        return out

    def step(self, action):
        u = self.env.unwrapped
        rec = None
        if self._ep is not None:
            try:
                idx = int(action)
                o = u.oranges[idx] if idx < len(u.oranges) else {}
                rec = dict(seed=-1 if self._seed is None else int(self._seed), k=len(self._ep['opt']),
                           t0=float(getattr(u, '_ep_time', 0.0)),
                           obs=(self._last_obs if self._last_obs is not None
                                else np.asarray(u._get_observation(), np.float32)),
                           mask=np.asarray(u.action_masks(), bool), action=idx,
                           n_picked0=sum(1 for q in u.oranges if q.get('picked')),
                           pos_true=np.asarray(o.get('true_pos', o.get('pos', np.full(3, np.nan))), np.float32),
                           pos_known=np.asarray(o.get('pos', np.full(3, np.nan)), np.float32))
            except Exception as e:                      # never let logging break a run
                print(f'[option log] skipped a record: {e}')
        obs, r, term, trunc, info = self.env.step(action)
        self._last_obs = np.asarray(obs, np.float32)
        if rec is not None:
            try:
                n1 = sum(1 for q in u.oranges if q.get('picked'))
                rec.update(reward=float(r), next_obs=np.asarray(obs, np.float32),
                           next_mask=np.asarray(info.get('action_mask', np.zeros_like(rec['mask'])), bool),
                           terminated=bool(term), truncated=bool(trunc), dt=float(info.get('dt', np.nan)),
                           tau=int(info.get('tau', 0)), picked=int(n1 > rec.pop('n_picked0')),
                           outcome=str(info.get('outcome', '')),
                           escape_dt=float(getattr(u, '_option_escape_dt', 0.0)),
                           # perception counters after the option (cumulative per tree; -1 = n/a)
                           contacts=int(info.get('contacts', -1)), misses=int(info.get('misses', -1)),
                           known=int(info.get('known', -1)),
                           brushes=int(info.get('brushes', -1)),            # bruising risk (Q17)
                           brushed_fruit=int(info.get('brushed_fruit', -1)),
                           brushed_then_picked=int(info.get('brushed_then_picked', -1)),
                           touch_discovered=int(info.get('touch_discovered', -1)))
                self._ep['opt'].append(rec)
                for p in getattr(u, '_option_primitives', None) or []:
                    self._ep['ll'].append(dict(p, ll_k=rec['k']))
            except Exception as e:
                print(f'[option log] skipped a record: {e}')
        return obs, r, term, trunc, info

    # ── writing ──
    def flush(self):
        ep, self._ep = self._ep, None
        if not ep or not ep['opt']:
            return
        try:
            d = os.path.join(self.dir, self.arm)
            os.makedirs(d, exist_ok=True)
            out = {}
            try:                                       # R59: env definition of this log
                from orange_rl.provenance import current
                out['env_revision'] = np.asarray(current())
            except Exception:
                pass
            for key in ep['opt'][0]:
                out[key] = np.asarray([x[key] for x in ep['opt']])
            if ep['ll']:
                for key in ep['ll'][0]:
                    out[key] = np.asarray([x[key] for x in ep['ll']])
            seed = -1 if self._seed is None else int(self._seed)
            path = os.path.join(d, f'ep_{seed}_{int(time.time() * 1000)}.npz')
            np.savez_compressed(path + '.tmp.npz', **out)
            os.replace(path + '.tmp.npz', path)         # never a half-written file
        except Exception as e:
            print(f'[option log] could not write a tree: {e}')

    def close(self):
        self.flush()
        return self.env.close()


def set_log_arm(env, arm):
    """Tag the following trees with `arm` (walks the wrapper chain; no-op without a logger)."""
    e = env
    while e is not None:
        if isinstance(e, OptionLogWrapper):
            e.flush()
            e.arm = arm
            return True
        e = getattr(e, 'env', None)
    return False


def load_option_logs(pattern):
    """All trees matching `pattern` (a glob under the root, e.g. 'direct/*/nearest'), the last
    file per (arm folder, seed). Returns a list of dicts (one per tree) with 'arm' and 'run'."""
    files = sorted(glob.glob(os.path.join(default_root(), pattern, 'ep_*.npz')))
    last = {}
    for f in files:
        arm_dir = os.path.dirname(f)
        seed = os.path.basename(f).split('_')[1]
        last[(arm_dir, seed)] = f                       # sorted by name -> later time wins per seed
    out = []
    for (arm_dir, _), f in sorted(last.items()):
        with np.load(f, allow_pickle=False) as z:
            rec = {k: z[k] for k in z.files}
        rec['arm'] = os.path.basename(arm_dir)
        rec['run'] = os.path.basename(os.path.dirname(arm_dir))
        out.append(rec)
    return out
