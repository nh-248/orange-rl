#!/usr/bin/env python3
"""
training_callbacks.py -- SB3 callbacks shared by the low-level (run_fulltree_diagnostic.py)
and high-level (run_hier_experiments.py) trainers.

  ResumeCheckpoint : overwrite ONE per-seed checkpoint (model + replay buffer) every
                     save_freq steps -> a Gazebo wedge mid-run is recoverable (relaunch,
                     rerun, training continues with reset_num_timesteps=False).
  SaveBestModel    : keep the model with the best recent rollout mean reward (DQN reward
                     tends to peak then regress) -> the saved model is the peak, not the
                     final one. A sidecar file keeps 'best' across a resume.
"""
import json
import os

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class ResumeCheckpoint(BaseCallback):
    """Overwrite ONE per-seed checkpoint (model + replay buffer) every save_freq steps,
    so a Gazebo wedge mid-seed is recoverable: relaunch Gazebo, rerun, and training
    CONTINUES from here (reset_num_timesteps=False). One fixed file per seed.
    snapshot_stem (optional, 2026-10-14): ALSO keep a copy of the model at every checkpoint,
    named by its step (<stem>_step<N>.zip, model only, ~1 MB), so the training length can be
    chosen afterwards by evaluating the snapshots on the validation trees."""
    def __init__(self, model_stem, buffer_stem, save_freq=500, snapshot_stem=None):
        super().__init__()
        self.model_stem = model_stem
        self.buffer_stem = buffer_stem
        self.save_freq = save_freq
        self.snapshot_stem = snapshot_stem

    def _on_step(self):
        if self.n_calls % self.save_freq == 0:
            # explicit extensions: SB3 adds .zip/.pkl only if the name has no suffix, and
            # a stem like 'lowlevel_v2_lambda0.0_seed0' has one ('.0_seed0')
            self.model.save(self.model_stem + '.zip')
            self.model.save_replay_buffer(self.buffer_stem + '.pkl')
            if self.snapshot_stem:
                self.model.save(f'{self.snapshot_stem}_step{self.model.num_timesteps}.zip')
        return True


class HarvestTimeLogger(BaseCallback):
    """Logs the HARVEST metrics per training episode to TensorBoard ('harvest/...'),
    averaged over the episodes between two log dumps: modelled real-robot seconds
    (sum of info["dt"]), picks, picks/min and pose-attempt success. The reward curve
    alone does not show time -- these are what the SMDP objective optimises. Also
    harvest/flat_fallback_frac: share of episodes that got the flat cluster, not a tree.
    ik/*: per planned approach, joint distance of the IK goal from the current posture
    (all / successes / failures) and plan success -- is failure driven by distant goals?
    Low-level env only (a pick = reward >= 9; a skip = info["skipped"])."""
    def __init__(self):
        super().__init__()
        self._t = self._picks = self._attempts = None

    def _on_training_start(self):
        n = self.training_env.num_envs
        self._t, self._picks, self._attempts = [0.0] * n, [0] * n, [0] * n

    def _on_step(self):
        for i, (info, r, done) in enumerate(zip(self.locals["infos"], self.locals["rewards"],
                                                self.locals["dones"])):
            self._t[i] += float(info.get("dt", 0.0))
            if "ik_goal_dist" in info:              # IK-goal diagnostic, per planned attempt
                ok = bool(info.get("plan_ok"))
                self.logger.record_mean("ik/goal_dist", info["ik_goal_dist"])
                self.logger.record_mean("ik/plan_success", float(ok))
                self.logger.record_mean("ik/goal_dist_success" if ok else "ik/goal_dist_fail",
                                        info["ik_goal_dist"])
            if not info.get("skipped"):
                self._attempts[i] += 1
                # the env's own pick flag (R55: under the v4 reward a pick earns 10*(1 - rho*dt),
                # so 'reward >= 9' would miss it); envs without the flag: as before
                if info.get("picked", r >= 9.0):
                    self._picks[i] += 1
            if done:
                t, p, a = self._t[i], self._picks[i], self._attempts[i]
                self.logger.record_mean("harvest/ep_time_s", t)
                self.logger.record_mean("harvest/picks_per_ep", p)
                # 1 if this episode got the flat-cluster fallback instead of a tree
                self.logger.record_mean("harvest/flat_fallback_frac",
                                        float(info.get("tree_fallback", False)))
                if t > 0:
                    self.logger.record_mean("harvest/picks_per_min", 60.0 * p / t)
                if a > 0:
                    self.logger.record_mean("harvest/pose_success", p / a)
                self._t[i], self._picks[i], self._attempts[i] = 0.0, 0, 0
        return True


class SequencerLogger(BaseCallback):
    """HIGH-LEVEL training log ('hl/...' in TensorBoard), one value per finished training
    episode, averaged between log dumps:
      hl/reach_clearance   share of the tree's reachable fruit picked when the episode
                           ended (with a time budget: clearance WITHIN the budget)
      hl/picks_per_ep, hl/options_per_ep, hl/failed_option_frac, hl/ep_time_s,
      hl/unlocked_picks    picks of fruit that had been blocked by another fruit
      hl/fruit_per_hour    picks * 3600 / (episode seconds + NOMINAL_TAU) (R51; per-episode
                           rate, so only a training trend; the metric is a ratio of sums)
      hl/left_tree         1 if the episode ended by the LEAVE action (R51)
    (failed_option_frac counts failed options only; LEAVE is not an option that can fail)
    Training episodes include exploration and change tree every time; the comparison
    with the rules is made on the fixed held-out trees (run_hier_eval_only.py).

    LOW-LEVEL POSE USAGE (2026-10-23): ll_pose/share_p0 .. share_p11, share_skip = % of the
    frozen pose selector's decisions per action in the episode (averaged between dumps), and,
    if `pose_log` is given, a JSON with the running totals over the whole training (chosen
    and picked per action). Totals continue across a resume; decisions replayed after a
    crash (since the last checkpoint) are counted twice, a small overcount."""
    NAMES = [f"p{k}" for k in range(12)] + ["skip"]

    def __init__(self, pose_log=None, verbose=0, episode_csv=None):
        super().__init__(verbose)
        self.pose_log = pose_log
        self.episode_csv = episode_csv     # R55: one row per training episode (extend_check.py)

    def _pose_envs(self):
        envs = getattr(self.training_env, "envs", None)       # DummyVecEnv
        return [e.unwrapped for e in envs] if envs else []

    @staticmethod
    def _tally(u):
        c, s = getattr(u, "_pose_counts", None), getattr(u, "_pose_success", None)
        if c is None or s is None:
            return None
        return np.array(c, dtype=np.int64), np.array(s, dtype=np.int64)

    def _on_training_start(self):
        n = self.training_env.num_envs
        self._opts, self._picks, self._leaves = [0] * n, [0] * n, [0] * n
        self._last = [self._tally(u) for u in self._pose_envs()]
        self._st = [dict(getattr(u, "spawn_stats", {})) for u in self._pose_envs()]
        self._tot_c = np.zeros(len(self.NAMES), dtype=np.int64)
        self._tot_s = np.zeros(len(self.NAMES), dtype=np.int64)
        if self.pose_log and os.path.exists(self.pose_log):
            try:
                d = json.load(open(self.pose_log))
                self._tot_c += np.array(d["chosen"], dtype=np.int64)
                self._tot_s += np.array(d["picked"], dtype=np.int64)
            except (OSError, ValueError, KeyError):
                pass

    def _log_health(self, i):
        """env/* per training episode (2026-10-24): post-grasp retreats executed / skipped /
        failed, carry recoveries by kind and failed carries, from the env's counters."""
        envs = self._pose_envs()
        if i >= len(envs) or i >= len(self._st):
            return
        now = dict(getattr(envs[i], "spawn_stats", {}))
        for k in ("retreat_ok", "retreat_skipped", "retreat_failed", "recovery_retrace",
                  "recovery_full_retrace", "recovery_backout", "recovery_failed", "deposit_failed"):
            self.logger.record_mean(f"env/{k}", float(now.get(k, 0) - self._st[i].get(k, 0)))
        self._st[i] = now

    def _log_poses(self, i):
        envs = self._pose_envs()
        if i >= len(envs) or i >= len(self._last) or self._last[i] is None:
            return
        now = self._tally(envs[i])
        dc, ds = now[0] - self._last[i][0], now[1] - self._last[i][1]
        self._last[i] = now
        if len(dc) != len(self.NAMES) or dc.sum() <= 0:
            return
        for k, name in enumerate(self.NAMES):
            self.logger.record_mean(f"ll_pose/share_{name}", 100.0 * dc[k] / dc.sum())
        self._tot_c += dc
        self._tot_s += ds
        if self.pose_log:
            with open(self.pose_log, "w") as fh:
                json.dump(dict(names=self.NAMES, chosen=self._tot_c.tolist(), picked=self._tot_s.tolist(),
                               share_pct=[round(100.0 * v / max(int(self._tot_c.sum()), 1), 2)
                                          for v in self._tot_c]), fh, indent=1)

    def _on_step(self):
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            self._opts[i] += 1
            self._picks[i] += int(info.get("outcome") == "picked")
            self._leaves[i] += int(info.get("outcome") == "leave")
            if done:
                o, p, lv = self._opts[i] - self._leaves[i], self._picks[i], self._leaves[i]
                t = float(info.get("ep_time", 0.0))
                from orange_rl.throughput import NOMINAL_TAU
                self.logger.record_mean("hl/picks_per_ep", p)
                self.logger.record_mean("hl/options_per_ep", o)
                self.logger.record_mean("hl/failed_option_frac", (o - p) / max(o, 1))
                self.logger.record_mean("hl/ep_time_s", t)
                self.logger.record_mean("hl/fruit_per_hour", 3600.0 * p / (t + NOMINAL_TAU))
                self.logger.record_mean("hl/left_tree", float(lv > 0))
                if self.episode_csv:              # appended, so it continues across a resume
                    new = not os.path.exists(self.episode_csv)
                    with open(self.episode_csv, "a") as fh:
                        if new:
                            fh.write("decision,picks,ep_time_s,left,options\n")
                        fh.write(f"{int(self.model.num_timesteps)},{p},{t:.2f},{int(lv > 0)},{o}\n")
                self.logger.record_mean("hl/unlocked_picks", float(info.get("unlocked_picks", 0)))
                if info.get("n_reach"):
                    self.logger.record_mean("hl/reach_clearance",
                                            info["reach_picked"] / info["n_reach"])
                self._log_poses(i)
                self._log_health(i)
                self._opts[i], self._picks[i], self._leaves[i] = 0, 0, 0
        return True


class SaveBestModel(BaseCallback):
    """Early-stopping-style save-best: every `check_freq` steps, read the recent rollout
    mean reward (self.model.ep_info_buffer) and overwrite `best_stem` whenever it
    improves. Captures the mid-training PEAK instead of the (often degraded) final model.
    Proxy metric is the training reward (exploration ~0.05 by then, so close to greedy);
    a true greedy eval mid-training isn't possible on a single shared Gazebo. Writes the
    best reward to a sidecar so 'best' survives a resume-after-wedge."""
    def __init__(self, best_stem, check_freq=500):
        super().__init__()
        self.best_stem = best_stem
        self.check_freq = check_freq
        self._sidecar = best_stem + '_bestreward.txt'
        self.best = -1e18
        if os.path.exists(self._sidecar):
            try:
                self.best = float(open(self._sidecar).read().strip())
            except Exception:
                pass

    def _on_step(self):
        if self.n_calls % self.check_freq == 0 and len(self.model.ep_info_buffer) > 0:
            mean_r = float(np.mean([e['r'] for e in self.model.ep_info_buffer]))
            if mean_r > self.best:
                self.best = mean_r
                self.model.save(self.best_stem + '.zip')   # explicit: see ResumeCheckpoint
                with open(self._sidecar, 'w') as f:
                    f.write(str(self.best))
        return True
