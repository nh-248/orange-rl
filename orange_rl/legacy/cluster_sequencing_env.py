#!/usr/bin/env python3
"""
cluster_sequencing_env.py

High-level SEQUENCING environment for the hierarchical harvester.

DESIGN
------
The low-level pose-selection policy (your existing, already-validated
MaskedDQN) is FROZEN here -- not retrained. Only a new, small high-level
network is trained against this environment. This deliberately avoids
the harder, more failure-prone problem of training both networks jointly,
and lets the low-level policy keep exactly the behaviour your paper
already validated.

One high-level "step" = choose WHICH remaining fruit to target next.
Internally, the frozen low-level policy then runs its OWN step loop
(masked greedy argmax, exactly as in evaluate()) until that fruit is
resolved -- picked, abandoned, or the episode truncates/terminates
around it. The intermediate low-level rewards are SUMMED and returned
as the high-level transition's reward.

WHY THIS IS SMDP-CORRECT ON THE REWARD SIDE:
The summed low-level reward across tau low-level steps IS the correct
return to associate with a high-level "option" of duration tau -- no
separate reward-shaping needed, it falls directly out of the rollout
loop. `info["tau"]` reports the option's duration.

WHAT THIS DOES NOT YET HANDLE (IMPORTANT):
Standard SB3 DQN applies a single flat `gamma` per environment step when
constructing its Bellman target. Here, each high-level "step" spans a
VARIABLE tau of real (low-level) time -- so the correct discount on the
bootstrapped term is gamma**tau, not flat gamma (Sutton, Precup & Singh,
1999, options framework / SMDP discounting). This env correctly reports
`tau` in `info`, but SB3's own DQN training loop does not know to use
it. A small subclass of MaskedDQN that overrides target computation to
use `self.gamma ** info["tau"]` (instead of `self.gamma`) is still
needed before the discount-factor experiments on this system are valid.
Reward-only training (e.g. checking that clearance/efficiency improve
at all before touching gamma-sensitivity) IS already valid with this
env as-is; gamma-comparison experiments are NOT, until that subclass
exists.

OCCLUSION GRADE:
Real, IK-feasibility-based grade per remaining fruit -- not the cheap
geometric proxy used in Phase 2a. Cost: one _compute_ik_feasibility_mask()
sweep (12 IK calls, ~0.03-0.06s per your own sanity logs) PER remaining
fruit being graded, so up to ~5x that per high-level decision -- cheap
relative to motion execution time (5-15s), per your own logged numbers.

FIXED-SIZE OBSERVATION (no RNN/deep-sets needed):
N_ORANGES is capped at 5 for this study, so a padded fixed-size slot
representation is used -- NOT a variable-length architecture. Resolved
fruit slots are zeroed and flagged inactive, matching the same masking
pattern already used for infeasible poses. Deep-sets/attention would
only become necessary if N genuinely varies scene-to-scene (the future
full-tree work, PIN1) -- not needed here.

USAGE:
    low_level_model = MaskedDQN.load("path/to/validated_masked_dqn")
    low_level_model.policy.set_training_mode(False)   # freeze, eval mode
    env = ClusterSequencingEnv(low_level_model)
    hi_model = MaskedDQN("MlpPolicy", env, ...)        # trains ONLY the
                                                        # high-level policy
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import gymnasium as gym
import numpy as np
import torch

from orange_rl.cluster_foliage_env import ClusterFoliageEnv


# ═══════════════════════════════════════════════════════════════════
# Low-level substrate: same as ClusterFoliageEnv, but target selection
# can be externally forced by the high-level wrapper instead of always
# nearest-first. Falls back to nearest-first if no target is forced
# (e.g. transiently, or if used standalone without the wrapper).
# ═══════════════════════════════════════════════════════════════════
class ClusterFoliageExternalTargetEnv(ClusterFoliageEnv):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._forced_target_idx = None

    def _select_next_target(self):
        if (self._forced_target_idx is not None and
                0 <= self._forced_target_idx < len(self.oranges) and
                not self.oranges[self._forced_target_idx]["resolved"]):
            self.target_idx = self._forced_target_idx
            self.orange_position = self.oranges[self.target_idx]["pos"].astype(np.float32)
            if self.use_ik_mask:
                self._cached_ik_mask = self._compute_ik_feasibility_mask()
        else:
            super()._select_next_target()


# ═══════════════════════════════════════════════════════════════════
# High-level sequencing environment
# ═══════════════════════════════════════════════════════════════════
class ClusterSequencingEnv(gym.Env):

    def __init__(self, low_level_model, n_oranges=5, cluster_radius=0.12,
                 use_ik_mask=True, with_foliage=True):
        super().__init__()
        self.low_level_model = low_level_model  # frozen SB3 model, eval mode expected
        self.N_ORANGES = n_oranges

        self.inner = ClusterFoliageExternalTargetEnv(
            n_oranges=n_oranges, cluster_radius=cluster_radius,
            use_ik_mask=use_ik_mask, with_foliage=with_foliage,
        )

        self.action_space = gym.spaces.Discrete(self.N_ORANGES)
        # joints(6) + N_ORANGES x [rel_xyz(3), occlusion_grade(1), active_flag(1)]
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(6 + self.N_ORANGES * 5,), dtype=np.float32,
        )

        self._last_tau = 0

    # ── real, IK-based occlusion grade for one candidate fruit ───
    def _grade_fruit(self, idx):
        """Temporarily points the inner env's target at fruit `idx`,
        runs a real IK-feasibility sweep, then invalidates the cache
        (so the NEXT real action_masks() call for the actual chosen
        target recomputes fresh, rather than reusing this grading
        sweep's cached mask for the wrong fruit)."""
        env = self.inner
        saved_pos = env.orange_position
        env.orange_position = env.oranges[idx]["pos"].astype(np.float32)
        mask = env._compute_ik_feasibility_mask()
        env.orange_position = saved_pos
        env._mask_config = None  # force recompute next real use
        legal = int(np.sum(mask[:env.N_POSES]))
        return 1.0 - (legal / env.N_POSES)

    def _build_obs(self):
        env = self.inner
        joints = env._get_joint_angles()
        slots = np.zeros(self.N_ORANGES * 5, dtype=np.float32)
        tool0 = env._get_tool0_position()
        for i, o in enumerate(env.oranges[:self.N_ORANGES]):
            base = i * 5
            if o["resolved"]:
                continue  # leave zeroed + inactive
            rel = (o["pos"] - tool0).astype(np.float32)
            grade = self._grade_fruit(i)
            slots[base:base + 3] = rel
            slots[base + 3] = grade
            slots[base + 4] = 1.0  # active flag
        return np.concatenate([joints, slots]).astype(np.float32)

    def action_masks(self):
        """Legal high-level actions = remaining (unresolved) fruit slots."""
        m = np.zeros(self.N_ORANGES, dtype=bool)
        for i, o in enumerate(self.inner.oranges[:self.N_ORANGES]):
            m[i] = not o["resolved"]
        return m

    # ── lifecycle ─────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        self.inner.reset(seed=seed, options=options)
        self._last_tau = 0
        return self._build_obs(), {}

    def step(self, action):
        """action: index of the fruit slot to target next. Runs the
        FROZEN low-level policy until that fruit resolves, summing
        reward. Returns the SMDP-style meta-transition; info['tau']
        carries the option duration for use by an SMDP-aware training
        loop (see module docstring -- not yet consumed by plain SB3)."""
        env = self.inner
        idx = int(action)
        if idx >= len(env.oranges) or env.oranges[idx]["resolved"]:
            # Illegal-action guard. Shouldn't fire if the training loop
            # respects action_masks(), but fail safely rather than crash.
            return self._build_obs(), -5.0, False, False, {"illegal_action": True, "tau": 0}

        env._forced_target_idx = idx
        env._select_next_target()
        target_was = idx

        total_reward = 0.0
        tau = 0
        terminated = truncated = False

        while True:
            obs = env._get_observation()
            masks = env.action_masks()
            obs_t = torch.as_tensor(obs).float().unsqueeze(0)
            with torch.no_grad():
                q = self.low_level_model.policy.q_net(obs_t).numpy()[0]
            q[~masks] = -1e9
            low_action = int(np.argmax(q))

            _, reward, terminated, truncated, info = env.step(low_action)
            total_reward += reward
            tau += 1

            fruit_resolved = env.oranges[target_was]["resolved"]
            if fruit_resolved or terminated or truncated:
                break
            # Safety: if internal logic ever advances target_idx away
            # from target_was without resolving it, re-force it back.
            if env.target_idx != target_was and not fruit_resolved:
                env._forced_target_idx = target_was
                env._select_next_target()

        self._last_tau = tau
        env._forced_target_idx = None
        return self._build_obs(), total_reward, terminated, truncated, {"tau": tau}

    def close(self):
        self.inner.close()
