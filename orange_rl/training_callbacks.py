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
                if r >= 9.0:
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
    Training episodes include exploration and change tree every time; the comparison
    with the rules is made on the fixed held-out trees (run_hier_eval_only.py)."""
    def _on_training_start(self):
        n = self.training_env.num_envs
        self._opts, self._picks = [0] * n, [0] * n

    def _on_step(self):
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            self._opts[i] += 1
            self._picks[i] += int(info.get("outcome") == "picked")
            if done:
                o, p = self._opts[i], self._picks[i]
                self.logger.record_mean("hl/picks_per_ep", p)
                self.logger.record_mean("hl/options_per_ep", o)
                self.logger.record_mean("hl/failed_option_frac", (o - p) / o)
                self.logger.record_mean("hl/ep_time_s", float(info.get("ep_time", 0.0)))
                self.logger.record_mean("hl/unlocked_picks", float(info.get("unlocked_picks", 0)))
                if info.get("n_reach"):
                    self.logger.record_mean("hl/reach_clearance",
                                            info["reach_picked"] / info["n_reach"])
                self._opts[i], self._picks[i] = 0, 0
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
