#!/usr/bin/env python3
"""
run_fulltree_diagnostic.py -- LOW-LEVEL trainer (which of the 12 approach poses).

Trains the low-level MaskedDQN on the botanical full tree (ClusterFullTreeSeqBiasEnv,
target fruit chosen nearest-first, occlusion_lambda=0), then evaluates it greedily on
FIXED held-out trees. The trained model is what the hierarchical env runs, frozen,
inside every high-level option (run_hier_experiments.py -> LOW_LEVEL_CKPT).

LOW LEVEL v4 (2026-11-05, user decision; ledger R54) -- ONE CURRENCY AT BOTH LEVELS: the pose
selector is retrained so that it scores time like the sequencer (R51):
  - reward per primitive = 10 * (pick - rho * dt), dt = the primitive's modelled seconds; no
    contact or terminal penalties (time is the only cost; contacts / bruising are reported);
  - its return is per ATTEMPT (its option): the TD target does not bootstrap past the primitive
    that ends the attempt (picked, dropped, deferred, abandoned) -> Q(s, pose) = expected
    10 * (pick - rho * seconds until the attempt ends), the same units as the sequencer's value;
  - skip ("drop this fruit") is always legal (LL_FREE_SKIP): it earns nothing and costs its
    decision time, so the selector drops a fruit exactly when its expected pick is not worth
    its time at the orchard rate -- the top-down "drop" signal, in the shared currency;
  - rho is LEARNED during training from the selector's own measured rate (fruit per hour over
    the last RHO_WINDOW trees, travel time NOMINAL_TAU), starting at RHO0; the replay buffer
    re-scores every sampled transition at the current rho (RhoReward); rho is frozen for eval
    and saved in <model>_meta.json, which the high level reads;
  - ONE POSE SELECTOR PER CYCLE DESIGN: --direct trains it from fruit-to-fruit starts (after a
    pick the next attempt starts in the canopy; after a failed attempt the arm escapes to park,
    as in the hierarchical env), names lowlevel_v4d_*; basket = lowlevel_v4_*. (Covers the
    ROBUSTNESS_PLAN E7 question: the direct selector is trained on in-canopy starts.)
  - env-v6 (65 mm fruit, 60% arm speed); trained from scratch (PyTorch default init), as v3.
  --legacy reproduces v3 (old reward, SMDP discount, restricted skip, names lowlevel_v3).

LOW LEVEL v3 (2026-10-07) = v2 below + the deposit-IK seeding fix. The v2 seed-0 run
(lowlevel_v2_*) is INVALID: its deposit configuration was a reach-around IK solution (seeded
from a stale all-zero joint record), so nearly every episode was a flat-cluster fallback and
every carry to the basket failed. Kept on disk as a record; never resume from it.

LOW LEVEL v2 (2026-10-06) -- retrained on the CURRENT env, matching the high level:
  - SMDP TIME DISCOUNT: every primitive step reports its modelled real-robot duration
    (ClusterFullTreeEnv.step -> info["dt"]); the TD target uses gamma^(dt/T0) instead of
    one flat gamma per decision, so a slow plan/carry or a failed plan costs future value
    -> the low level learns which pose is QUICK, not only which one works.
  - MASKED DDQN TARGET: SMDPMaskedReplayBuffer stores the next state's pose mask; the
    target's argmax runs over legal poses only (never bootstraps from untrained Q-values).
  - Observation: 'fruit remaining' input normalised to [0, 1] (was the raw count 0-20).
  - Env changes since v1 (lowlevel_diagnostic_*): basket/deposit start pose, RRTConnect +
    finer collision checking, approach roll fingers_horizontal, symmetric workspace,
    failed-pose memory, defer-not-abandon. The v1 model was trained on none of these.
  - Checkpoint-resume (Gazebo wedge) + save-best, as in the high-level trainer.
  - Eval: REACHABLE = the env's IK census (reachable_from_home), not a 0.85 m sphere;
    plus modelled time per tree, picks/min and time-discounted picks.

Outputs (~/agri_ws/experiment_results):
  lowlevel_v3_lambda0.0_seed{S}.zip        best model (by rollout reward) -> use this
  lowlevel_v3_lambda0.0_seed{S}_final.zip  model at the end of training
  results_lowlevel_v3.csv / .json          one row per (lambda, seed), written after eval
  tb_lowlevel_v3/                          TensorBoard (tensorboard --logdir <that dir>)

Resume: rerun the same command. Finished seeds (row in the CSV) are skipped; an
unfinished seed continues from its checkpoint (saved every SAVE_FREQ steps).

Launch:
  T1: ros2 launch orange_rl ur5e_gazebo.launch.py
  T2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true launch_servo:=false
  T3: python3 run_fulltree_diagnostic.py --smoke        (300 steps, 3 eval trees; always fresh)
      python3 run_fulltree_diagnostic.py --seeds 0      (one seed)
      python3 run_fulltree_diagnostic.py                (SEEDS below)
  Eval only (no training; same 30 held-out trees; -> results_lowlevel_baselines.csv):
      python3 run_fulltree_diagnostic.py --baseline random          (random legal pose)
      python3 run_fulltree_diagnostic.py --baseline random --episodes 15   (shorter)
      python3 run_fulltree_diagnostic.py --baseline shortest        (legal pose with the shortest joint move)
      python3 run_fulltree_diagnostic.py --baseline fixed           (fixed pose preference, fitted on the
                                                                     random-pose run of the same condition)
      python3 run_fulltree_diagnostic.py --baseline oracle          (N9 headroom bound, NOT deployable: plans every
                                                                     legal pose, executes the cheapest; probes off the clock)
      ... --occlusion-lambda 1.0   any eval-only run with the lam1.0 fruit order instead of nearest-first
                                   (L1-RQ1o; '_lam1' in the result name). Heuristics: pose_rules.py
      python3 run_fulltree_diagnostic.py --eval-model ~/agri_ws/experiment_results/lowlevel_v3_lambda0.0_seed0_final.zip
  Fine-tune (rho check, ROBUSTNESS_PLAN low-level paragraph; R95, user 2026-11-17):
      python3 run_fulltree_diagnostic.py --direct --seeds 0 --finetune-from <selected .zip> --rho-fixed 207.3
      starts from the given pose selector's weights, trains --finetune-steps (default 1,000) primitives
      with rho FIXED at --rho-fixed (the best rule's fruit/h), exploration kept at its final 0.05,
      fresh replay buffer; names <prefix>_ft_* (e.g. lowlevel_v4d_ft_lambda0.0_seed0_selected); then
      the same evaluation and best-vs-final selection (R58) as a normal training run.
"""
import os
import sys
import csv
import json
import time
import numpy as np
import rclpy
import torch

def _check_installed_package():
    """As run_hier_experiments (2026-10-23): these scripts run from the source tree but import the
    package from the colcon install tree. Refuse to start if any installed module differs from its
    source file (R59: this trainer had no such guard)."""
    import filecmp
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.find_spec('orange_rl')
    if spec is None or not spec.submodule_search_locations:
        return
    inst = list(spec.submodule_search_locations)[0]
    if os.path.exists(inst) and os.path.samefile(inst, here):
        return
    stale = [f for f in sorted(os.listdir(here)) if f.endswith('.py')
             and os.path.exists(os.path.join(inst, f))
             and not filecmp.cmp(os.path.join(here, f), os.path.join(inst, f), shallow=False)]
    if stale:
        raise SystemExit(f'[stale install] the installed orange_rl differs from the source in: '
                         f'{", ".join(stale)}\n  run:  cd ~/agri_ws && colcon build --packages-select '
                         f'orange_rl && source install/setup.bash')


_check_installed_package()

from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor

from orange_rl.cluster_full_tree_seqbias_env import ClusterFullTreeSeqBiasEnv
from orange_rl.masked_dqn import MaskedDQN, SMDPMaskedReplayBuffer, RhoReward
import gymnasium as gym
from orange_rl.training_callbacks import ResumeCheckpoint, SaveBestModel, HarvestTimeLogger

SMOKE = '--smoke' in sys.argv


def _arg(name, default):
    """--name value (comma-separated list for --seeds)."""
    if name in sys.argv:
        i = sys.argv.index(name)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


# ─────────────────────────── CONFIG ───────────────────────────
SEEDS            = [int(s) for s in _arg('--seeds', '0,1,2').split(',')]
LAMBDA_VALUES    = [0.0]    # target selection nearest-first (lambda=0) during LL training
LEGACY           = '--legacy' in sys.argv      # v3 reward and skip rule (see the docstring)
DIRECT           = '--direct' in sys.argv      # fruit-to-fruit starts (own pose selector, 'd')
# v4 (R54): rho is learned; RHO0 = provisional start, the invalid env-v6 basket run's nearest-first
# rate at tau 30 s (164 /h, R50 records: deadlocked trees, so only a starting point)
RHO0_FRUIT_PER_H = 160.0
NOMINAL_TAU      = 30.0     # s, as the sequencer (throughput.NOMINAL_TAU)
RHO_WINDOW       = 30       # trees in the rolling rate estimate
RHO_MIN_TREES    = 10       # rho stays at RHO0 until this many training trees finished
FIXED_GAMMA      = 0.95     # FALLBACK only: transitions carry gamma^(dt/T0) in info["discount"]
TOTAL_TIMESTEPS  = 5_000
SAVE_FREQ        = 500      # checkpoint + save-best check every N steps
EVAL_EPISODES    = int(_arg('--episodes', '30'))   # held-out eval trees
N_ORANGES        = 5        # only used by the with_foliage=False fallback path;
CLUSTER_RADIUS   = 0.12     # ignored in tree mode (orange count is DERIVED)
EVAL_LAMBDA      = float(_arg('--occlusion-lambda', 0.0))   # eval-only fruit order (L1-RQ1o): 0 = nearest-first
TEST_TREES       = '--test' in sys.argv      # R58: eval-only on the TEST trees 9100-... (RQ1 final)
EVAL_SEED_BASE   = 9_100 if TEST_TREES else 9_000    # eval trees use FIXED seeds (EVAL_SEED_BASE+ep) -> every cell
                            # is graded on the SAME held-out trees (paired comparison)

HYPERPARAMS = dict(
    learning_rate=1e-3,
    batch_size=32,
    buffer_size=5_000,            # holds the whole run
    learning_starts=200,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    target_update_interval=500,   # ~10 target refreshes over a 5k run
    train_freq=4,
    gradient_steps=4,
    policy_kwargs=dict(net_arch=[128, 128]),
    replay_buffer_class=SMDPMaskedReplayBuffer,   # SMDP discount + masked DDQN target
    verbose=0,
)

# R60: the current pipeline writes to the results folder of the CURRENT environment revision
# (paths.py); --legacy (v3 reproduction) keeps the flat experiment_results/. Created at run start.
from orange_rl import paths as _paths
OUT_DIR = _paths.BASE if LEGACY else _paths.results_root()
MODEL_PREFIX = 'lowlevel_v3' if LEGACY else ('lowlevel_v4' + ('d' if DIRECT else ''))
assert not (LEGACY and DIRECT), "--legacy reproduces v3 (basket only)"
CSV_NAME     = f'results_{MODEL_PREFIX}.csv'
JSON_NAME    = f'results_{MODEL_PREFIX}.json'
TB_DIR       = os.path.join(OUT_DIR, f'tb_{MODEL_PREFIX}')

# --finetune-from / --rho-fixed (R95, user 2026-11-17: "agree with option 1, lets fine-tune"): the pre-set
# rho check's fine-tune -- start from a trained selector, rho FIXED at the rules' value, own names
FINETUNE_FROM = _arg('--finetune-from', None)
RHO_FIXED = float(_arg('--rho-fixed', 'nan'))
FINETUNE = FINETUNE_FROM is not None
if FINETUNE or '--rho-fixed' in sys.argv:
    if not (FINETUNE and np.isfinite(RHO_FIXED) and RHO_FIXED > 0):
        raise SystemExit('--finetune-from PATH and --rho-fixed FRUIT_PER_H go together')
    if LEGACY or SMOKE:
        raise SystemExit('--finetune-from is a v4 fine-tune: not with --legacy or --smoke')
    FINETUNE_FROM = os.path.expanduser(FINETUNE_FROM)
    if not FINETUNE_FROM.endswith('.zip'):
        FINETUNE_FROM += '.zip'
    MODEL_PREFIX += '_ft'
    CSV_NAME, JSON_NAME = f'results_{MODEL_PREFIX}.csv', f'results_{MODEL_PREFIX}.json'
    TB_DIR = os.path.join(OUT_DIR, f'tb_{MODEL_PREFIX}')
    TOTAL_TIMESTEPS = int(_arg('--finetune-steps', '1000'))
    SAVE_FREQ = 250
FT_META = (dict(finetuned_from=os.path.basename(FINETUNE_FROM), rho_fixed_fruit_per_h=RHO_FIXED,
                finetune_steps=TOTAL_TIMESTEPS) if FINETUNE else {})

if SMOKE:
    SEEDS = [0]
    TOTAL_TIMESTEPS = 300
    SAVE_FREQ = 100
    EVAL_EPISODES = 3
    MODEL_PREFIX = 'lowlevel_smoke' + ('' if LEGACY else ('_v4d' if DIRECT else '_v4'))
    CSV_NAME, JSON_NAME = f'results_{MODEL_PREFIX}.csv', f'results_{MODEL_PREFIX}.json'
    TB_DIR = os.path.join(OUT_DIR, f'tb_{MODEL_PREFIX}')
    print('### SMOKE MODE: seed 0, lambda=0.0, 300 steps, 3 eval trees (fresh) ###')


# ─────────────────────── helpers ──────────────────────
def set_global_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


class AlignedLowLevel(gym.Wrapper):
    """The v4 pose selector's objective (R54; see the docstring). Wraps the low-level env INSIDE
    Monitor (so the logged rollout reward is the aligned one):
      reward   = 10 * (picked - rho * dt)            (rho in fruit per second)
      discount = 0 at the primitive that ends the attempt, else 1 (return per attempt)
      fruit to fruit: after an attempt that ends WITHOUT a pick the arm escapes to park (its time
      is added to that primitive), and the tree ends with the arm stowed (END_STOW, R52), as in
      the hierarchical env.
    rho: rolling fruit per hour over the last RHO_WINDOW finished trees (+ NOMINAL_TAU each),
    from RHO0 until RHO_MIN_TREES trees finished; frozen=True keeps it fixed (evaluation)."""

    def __init__(self, env, rho0_per_h=RHO0_FRUIT_PER_H):
        super().__init__(env)
        u = env.unwrapped
        u.LL_FREE_SKIP = True
        self.reward_fn = RhoReward(rho0_per_h / 3600.0, pick_reward=10.0)
        self.frozen, self.trees = False, []          # (picks, seconds) per finished tree
        self._picks = self._time = 0.0
        self._moved = False                          # did the current attempt move the arm (R59)

    @property
    def rho_per_h(self):
        return 3600.0 * self.reward_fn.rho

    def reset(self, **kw):
        self._picks = self._time = 0.0
        self._moved = False
        return self.env.reset(**kw)

    def step(self, action):
        obs, _r, term, trunc, info = self.env.step(action)
        u = self.env.unwrapped
        dt = float(info.get("dt", 0.0))
        if getattr(u, "TOPOLOGY", "basket") == "direct":
            moved = self._moved or bool(info.get("moved"))
            self._moved = False if info.get("attempt_end") else moved
            # R59: no escape when the attempt moved nothing (a drop, or plan failures only)... the arm
            # is where it was; the escape is for re-planning from a clear posture after a MOVE
            if info.get("attempt_end") and not info.get("picked") and not (info.get("dropped") and not moved) \
                    and not (term or trunc):
                esc = float(u._escape_to_park())                   # as the hierarchical env
                dt += esc
                if esc > 0.0:
                    # the arm moved: the observation and the next pose mask the env returned were
                    # computed BEFORE the move; the next decision (and its masked TD target) must
                    # see the arm at park (found in the 2026-11-07 audit)
                    obs = u._get_observation()
                    info["action_mask"] = (u._pose_masks().copy()
                                           if u.target_idx is not None and u.orange_position is not None
                                           else np.ones(u.N_POSES + 1, dtype=bool))
            if term or trunc:
                dt += float(u._escape_to_park(stat="end_stow"))     # the tree ends parked
        info["dt"] = dt
        picked = float(info.get("picked", 0))
        reward = float(self.reward_fn(picked, dt))
        info["discount"] = 0.0 if info.get("attempt_end") else 1.0
        info["rho_per_h"] = self.rho_per_h
        self._picks += picked; self._time += dt
        if term or trunc:
            self.trees.append((self._picks, self._time))
            if not self.frozen and len(self.trees) >= RHO_MIN_TREES:
                w = self.trees[-RHO_WINDOW:]
                self.reward_fn.rho = sum(p for p, _ in w) / sum(t + NOMINAL_TAU for _, t in w)
        return obs, reward, term, trunc, info


def aligned_wrapper(env):
    """AlignedLowLevel with this run's rho: learned from RHO0, or FIXED (frozen) when fine-tuning."""
    if FINETUNE:
        a = AlignedLowLevel(env, rho0_per_h=RHO_FIXED)
        a.frozen = True                  # R95: rho fixed at the rules' value for the whole fine-tune
        return a
    return AlignedLowLevel(env)


def prepare_finetune(model):
    """A loaded selector continues as trained: exploration stays at its final epsilon (a fresh
    schedule would restart at 1.0); returns that epsilon."""
    from stable_baselines3.common.utils import get_linear_fn
    eps = float(model.exploration_final_eps)
    model.exploration_initial_eps = eps
    model.exploration_schedule = get_linear_fn(eps, eps, 1.0)
    return eps


def make_env(seed, occlusion_lambda):
    env = ClusterFullTreeSeqBiasEnv(
        n_oranges=N_ORANGES, cluster_radius=CLUSTER_RADIUS,
        use_ik_mask=True, with_foliage=True,
        occlusion_lambda=occlusion_lambda,
    )
    env.TOPOLOGY = 'direct' if DIRECT else 'basket'
    if not LEGACY:
        env = aligned_wrapper(env)
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def aligned(env):
    """The AlignedLowLevel wrapper inside Monitor (None under --legacy)."""
    e = env
    while e is not None:
        if isinstance(e, AlignedLowLevel):
            return e
        e = getattr(e, "env", None)
    return None


def write_meta(stem, env, extra=None):
    """<stem>_meta.json: what the high level needs to run this pose selector the way it was
    trained (objective, free skip, topology, the learned rho)."""
    a = aligned(env)
    meta = dict(model=os.path.basename(stem), objective='legacy' if a is None else 'average_reward',
                free_skip=a is not None, topology='direct' if DIRECT else 'basket',
                rho_fruit_per_h=None if a is None else a.rho_per_h, rho0_fruit_per_h=RHO0_FRUIT_PER_H,
                nominal_tau=NOMINAL_TAU, rho_window=RHO_WINDOW, env_version=int(
                    getattr(env.unwrapped, 'ENV_VERSION', 0)),
                env_revision=str(getattr(env.unwrapped, 'ENV_REVISION', '')) or None,   # R59
                **FT_META, **(extra or {}))
    with open(stem + '_meta.json', 'w') as fh:
        json.dump(meta, fh, indent=1)
    return meta


def greedy_policy(model):
    """act(obs, mask) for a trained MaskedDQN: argmax Q over legal poses."""
    def act(obs, masks):
        obs_t = torch.as_tensor(obs, device=model.device).float().unsqueeze(0)
        with torch.no_grad():
            q = model.policy.q_net(obs_t).cpu().numpy()[0]
        q[~masks] = -1e9
        return int(np.argmax(q))
    return act


def random_policy(seed=12345):
    """act(obs, mask): uniformly random LEGAL POSE (the mask alone, no learning); skip only when
    no pose is legal (R54: with the v4 free skip, skip is always legal and must not be drawn
    as if it were a pose -- the RQ1 baseline is 'a random feasible pose')."""
    rng = np.random.default_rng(seed)
    def act(obs, masks):
        m = np.asarray(masks, dtype=bool)
        poses = np.flatnonzero(m[:-1])
        return int(rng.choice(poses)) if len(poses) else int(len(m) - 1)
    return act


def evaluate(act, env, n_episodes):
    """Rollouts of policy act(obs, mask) on FIXED-seed trees. Headline: per-tree REACHABLE
    clearance (census-reachable fruit picked), modelled time per tree and the
    time-discounted pick count sum_k gamma^(t_k/T0) (what the SMDP objective rewards)."""
    u = env.unwrapped
    if hasattr(u, "reset_pose_counts"):                # pose usage of THIS evaluation only
        u.reset_pose_counts()
    # same reachable set for every policy evaluated on these seeded trees (shared with the
    # high-level evaluation); the census IK is otherwise slightly different run to run
    # R54: the cache of the CURRENT environment version (was hard-coded to env-v5's file, so an
    # env-v6 evaluation would have read/written the 80 mm census)
    u.CENSUS_CACHE = os.path.join(OUT_DIR, f'census_cache_eval_v{getattr(u, "ENV_VERSION", 5)}.json')
    gamma, t0_s = u.SMDP_GAMMA, u.SMDP_T0
    cleared, spawned, reachable, cleared_reachable = [], [], [], []
    ep_lens, ep_times, disc_picks, overheads, fallback = [], [], [], [], []
    fully = 0
    successes = skips = collisions = plan_fails = attempts = 0
    planned = []          # IK-goal diagnostic: one dict per approach that reached the planner
    ik_failed = 0         # approaches whose live IK found no goal at all

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=EVAL_SEED_BASE + ep)   # FIXED held-out trees
        n_spawn = len(u.oranges)
        fallback.append(bool(getattr(u, "tree_fallback", False)))   # flat cluster, no tree
        done, steps, t, dp = False, 0, 0.0, 0.0
        while not done:
            masks = u.action_masks()                   # low-level pose mask
            action = act(obs, masks)

            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            t += float(info.get("dt", 0.0))
            if "ik_goal_dist" in info:
                planned.append(dict(dist=round(info["ik_goal_dist"], 3),
                                    maxj=round(info["ik_goal_maxjoint"], 3),
                                    ok=bool(info["plan_ok"]), plan_s=round(info["plan_s"], 2),
                                    traj_s=round(info["traj_s"], 2),
                                    first=round(info.get("ik_first_dist", info["ik_goal_dist"]), 3),
                                    calls=int(info.get("ik_calls", 1)),
                                    code=info.get("plan_code")))
            ik_failed += int(bool(info.get("ik_failed")))
            if info.get("skipped"):
                skips += 1
            else:
                attempts += 1
                # outcome from the env's flags (R54: under the v4 reward a pick earns
                # 10 * (1 - rho * dt), so the old 'reward >= 9' test would miss picks)
                if info.get("picked", reward >= 9.0):
                    successes += 1
                    dp += gamma ** (t / t0_s)          # pick completes at the end of the step
                elif info.get("collision", reward <= -9.0):
                    collisions += 1
                else:
                    plan_fails += 1
            done = terminated or truncated

        n_picked = sum(1 for o in u.oranges if o["picked"])
        reach = [o for o in u.oranges if o.get("reachable_from_home", False)]
        cleared.append(n_picked)
        spawned.append(n_spawn)
        reachable.append(len(reach))
        cleared_reachable.append(sum(1 for o in reach if o["picked"]))
        ep_lens.append(steps)
        ep_times.append(t)
        disc_picks.append(dp)
        overheads.append(u.get_episode_masking_overhead())
        if reach and all(o["picked"] for o in reach):
            fully += 1
        print(f'    eval tree {ep + 1}/{n_episodes}: picked {n_picked}/{n_spawn} '
              f'(reachable {cleared_reachable[-1]}/{len(reach)}) in {t:.0f} s modelled'
              + ('  [FLAT-CLUSTER FALLBACK, not a tree]' if fallback[-1] else ''))

    def m(x):
        return float(np.mean(x)) if x else 0.0

    def med(x):
        return float(np.median(x)) if x else 0.0
    if planned:
        print(ik_distance_table(planned, ik_failed))

    # REAL TREES ONLY (episodes that did not fall back to the flat cluster)
    tr = [i for i in range(n_episodes) if not fallback[i]]
    tr_reach = [cleared_reachable[i] / reachable[i] for i in tr if reachable[i] > 0]
    tr_time = sum(ep_times[i] for i in tr)
    ep_rates = [c / s for c, s in zip(cleared, spawned) if s > 0]
    reach_rates = [cr / r for cr, r in zip(cleared_reachable, reachable) if r > 0]
    n_reach_eps = len(reach_rates)
    return dict(
        mean_episode_reachable_clearance=m(reach_rates),       # HEADLINE (policy quality)
        std_episode_reachable_clearance=float(np.std(reach_rates)) if reach_rates else 0.0,
        reachable_clearance=(sum(cleared_reachable) / sum(reachable)) if sum(reachable) else 0.0,
        mean_episode_clearance=m(ep_rates),                    # capped by reachability
        std_episode_clearance=float(np.std(ep_rates)) if ep_rates else 0.0,
        fully_cleared_reachable_frac=(fully / n_reach_eps) if n_reach_eps else 0.0,
        ep_time_s_mean=m(ep_times),                            # modelled real-robot s/tree
        cleared_per_episode=[int(v) for v in cleared],          # R54: fruit per hour
        ep_times_per_episode=[float(v) for v in ep_times],
        fallback_trees=int(sum(fallback)),                     # eval episodes w/o a tree
        trees_only_reachable_clearance=m(tr_reach),
        trees_only_ep_time_s_mean=m([ep_times[i] for i in tr]),
        trees_only_picks_per_min=(60.0 * sum(cleared[i] for i in tr) / tr_time) if tr_time else 0.0,
        picks_per_min=(60.0 * sum(cleared) / sum(ep_times)) if sum(ep_times) else 0.0,
        time_discounted_picks_mean=m(disc_picks),
        pose_success_rate=(successes / attempts) if attempts else 0.0,
        ep_len_mean=m(ep_lens),
        ep_len_std=float(np.std(ep_lens)) if ep_lens else 0.0,
        skips_per_episode=skips / n_episodes,
        plan_fails_per_episode=plan_fails / n_episodes,
        collisions_per_episode=collisions / n_episodes,
        oranges_cleared_mean=m(cleared),
        oranges_spawned_mean=m(spawned),
        oranges_reachable_mean=m(reachable),
        masking_overhead_s_mean=m(overheads),
        per_episode_cleared=cleared,
        per_episode_spawned=spawned,
        per_episode_reachable=reachable,
        per_episode_cleared_reachable=cleared_reachable,
        per_episode_time_s=[round(x, 1) for x in ep_times],
        per_episode_fallback=fallback,
        planned_attempts=len(planned),
        planned_success_rate=m([p["ok"] for p in planned]),
        ik_failed_attempts=ik_failed,
        goal_dist_median=med([p["dist"] for p in planned]),
        goal_dist_median_success=med([p["dist"] for p in planned if p["ok"]]),
        goal_dist_median_fail=med([p["dist"] for p in planned if not p["ok"]]),
        goal_dist_first_median=med([p["first"] for p in planned]),
        goal_far_share=m([p["dist"] > 10 for p in planned]),
        goal_far_share_first=m([p["first"] > 10 for p in planned]),
        ik_calls_median=med([p["calls"] for p in planned]),
        planned_detail=planned,
        # LOW-LEVEL POSE USAGE (2026-10-23): decisions and picks per action (poses 0-11 + skip;
        # pose k: side k % 4 = +x, +y, -x, -y of the fruit, height k // 4 = level, above, below)
        pose_chosen=[int(v) for v in getattr(u, "_pose_counts", [])],
        pose_picked=[int(v) for v in getattr(u, "_pose_success", [])],
    )


GOAL_DIST_BINS = (0.0, 3.0, 6.0, 10.0, 1e9)   # rad, sum over the 6 joints


def ik_distance_table(planned, ik_failed=0):
    """Plan success + motion time by IK-goal distance: if success falls (and motion grows)
    with distance, plan failures are driven by distant IK branches, not the chosen pose."""
    first = [p.get("first", p["dist"]) for p in planned]
    used = [p["dist"] for p in planned]
    lines = [f'    IK-goal diagnostic: {len(planned)} planned approaches, {ik_failed} with no IK '
             f'goal | goal distance = sum |q_goal - q_now| over 6 joints',
             f'      closest-IK goal: a single IK call would have given median '
             f'{np.median(first):.1f} rad ({100 * np.mean(np.array(first) > 10):.0f}% beyond 10 rad); '
             f'used: median {np.median(used):.1f} rad ({100 * np.mean(np.array(used) > 10):.0f}% '
             f'beyond 10 rad); median IK calls {np.median([p.get("calls", 1) for p in planned]):.0f}',
             f'      {"distance (rad)":>15} {"n":>5} {"plan ok":>8} {"median motion s":>16} '
             f'{"median plan s":>14} {"max-joint >pi":>14}']
    for lo, hi in zip(GOAL_DIST_BINS[:-1], GOAL_DIST_BINS[1:]):
        b = [p for p in planned if lo <= p["dist"] < hi]
        if not b:
            continue
        ok = [p for p in b if p["ok"]]
        lab = f'{lo:.0f}-{hi:.0f}' if hi < 1e8 else f'>{lo:.0f}'
        lines.append(f'      {lab:>15} {len(b):>5} {100 * len(ok) / len(b):>7.0f}% '
                     f'{np.median([p["traj_s"] for p in ok]) if ok else 0:>16.1f} '
                     f'{np.median([p["plan_s"] for p in b]):>14.1f} '
                     f'{100 * np.mean([p["maxj"] > np.pi for p in b]):>13.0f}%')
    return '\n'.join(lines)


def fph_of(m):
    """Fruit per hour (tau NOMINAL_TAU, ratio of sums) of an evaluation's per-tree lists."""
    return 3600.0 * sum(m.get('cleared_per_episode', [])) / max(
        sum(t + NOMINAL_TAU for t in m.get('ep_times_per_episode', [])), 1e-9)


def fph_tree_sd(m):
    """SD over trees (ddof 1) of per-tree fruit per hour 3600 * picks_i / (time_i + tau)
    (2026-11-13, user: report standard deviations; the headline fph_of is the ratio of sums)."""
    r = [3600.0 * c / (t + NOMINAL_TAU) for c, t in zip(m.get('cleared_per_episode', []),
                                                        m.get('ep_times_per_episode', []))]
    return float(np.std(r, ddof=1)) if len(r) > 1 else float('nan')


def same_weights(a, b):
    """True if two saved models have identical network weights (or one file is missing)."""
    if not (os.path.exists(a) and os.path.exists(b)):
        return True
    pa = MaskedDQN.load(a, device='cpu').policy.state_dict()
    pb = MaskedDQN.load(b, device='cpu').policy.state_dict()
    return pa.keys() == pb.keys() and all(torch.equal(pa[k], pb[k]) for k in pa)


def link_rho(model, env):
    """v4: the replay buffer re-scores sampled transitions with the wrapper's CURRENT rho. On a
    resume the buffer's saved RhoReward (last rho) is kept and handed to the wrapper."""
    a = aligned(env)
    if a is None:
        return
    rb = model.replay_buffer
    if isinstance(getattr(rb, 'reward_fn', None), RhoReward):
        a.reward_fn = rb.reward_fn
    else:
        rb.reward_fn = a.reward_fn


from stable_baselines3.common.callbacks import BaseCallback   # noqa: E402


class RhoLogger(BaseCallback):
    """TensorBoard ll/rho_fruit_per_h: the v4 pose selector's learned orchard rate."""
    def _on_step(self):
        infos = self.locals.get("infos") or []
        if infos and "rho_per_h" in infos[0]:
            self.logger.record("ll/rho_fruit_per_h", float(infos[0]["rho_per_h"]))
        return True


def train_and_eval(occlusion_lambda, seed):
    """One (lambda, seed) cell: train (resuming from a checkpoint if one exists), keep the
    best and final models, evaluate the best one. The checkpoint is deleted only after
    the CSV row is written, so a wedge during eval resumes straight into eval."""
    run_name = f'lambda{occlusion_lambda}_seed{seed}'
    best_stem  = os.path.join(OUT_DIR, f'{MODEL_PREFIX}_{run_name}')
    final_stem = best_stem + '_final'
    ckpt_stem  = os.path.join(OUT_DIR, f'{MODEL_PREFIX}_ckpt_{run_name}')
    buf_stem   = ckpt_stem + '_buffer'
    ckpt_file, buf_file = ckpt_stem + '.zip', buf_stem + '.pkl'
    sidecar = best_stem + '_bestreward.txt'
    if SMOKE:   # fresh every time
        for p in (best_stem + '.zip', final_stem + '.zip', sidecar, ckpt_file, buf_file):
            if os.path.exists(p):
                os.remove(p)

    print(f'\n=== {MODEL_PREFIX} | lambda={occlusion_lambda} | seed={seed} ===')
    set_global_seeds(seed)
    env = make_env(seed, occlusion_lambda=occlusion_lambda)
    cb = CallbackList([ResumeCheckpoint(ckpt_stem, buf_stem, save_freq=SAVE_FREQ),
                       SaveBestModel(best_stem, check_freq=SAVE_FREQ),
                       HarvestTimeLogger(),       # TensorBoard: harvest/ep_time_s, picks_per_min, ...
                       RhoLogger()])              # v4: ll/rho_fruit_per_h (the learned rate)

    t0 = time.time()
    from orange_rl import provenance
    if os.path.exists(ckpt_file):        # R59: never resume a checkpoint of another env definition
        provenance.require(best_stem, f'checkpoint {os.path.basename(ckpt_file)}')
    else:
        provenance.stamp(best_stem, prefix=MODEL_PREFIX, seed=seed, legacy=LEGACY, direct=DIRECT)
    if os.path.exists(ckpt_file):
        model = MaskedDQN.load(ckpt_file, env=env, tensorboard_log=TB_DIR)
        if os.path.exists(buf_file):
            try:
                model.load_replay_buffer(buf_file)
            except Exception as e:
                print(f'  (replay buffer not restored: {e})')
        remaining = max(0, TOTAL_TIMESTEPS - model.num_timesteps)
        print(f'  RESUME at {model.num_timesteps}/{TOTAL_TIMESTEPS} ({remaining} left)')
        link_rho(model, env)
        if remaining > 0:
            model.learn(total_timesteps=remaining, reset_num_timesteps=False,
                        tb_log_name=run_name, callback=cb)
    elif FINETUNE:                       # R95: start from the trained selector, rho fixed
        src_meta = FINETUNE_FROM[:-4] + '_meta.json'
        provenance.require((json.load(open(src_meta)) if os.path.exists(src_meta) else {}).get('env_revision'),
                           f'pose selector {os.path.basename(FINETUNE_FROM)}', is_revision=True)
        model = MaskedDQN.load(FINETUNE_FROM, env=env, tensorboard_log=TB_DIR)
        eps = prepare_finetune(model)
        link_rho(model, env)
        print(f'  FINE-TUNE from {os.path.basename(FINETUNE_FROM)}: {TOTAL_TIMESTEPS} primitives, rho fixed at '
              f'{aligned(env).rho_per_h:.1f} fruit/h, exploration {eps:.2f}, fresh replay buffer '
              f'(learning starts after {model.learning_starts})')
        model.learn(total_timesteps=TOTAL_TIMESTEPS, tb_log_name=run_name, callback=cb)
    else:
        model = MaskedDQN("MlpPolicy", env, gamma=FIXED_GAMMA, seed=seed,
                          tensorboard_log=TB_DIR, **HYPERPARAMS)
        link_rho(model, env)
        model.learn(total_timesteps=TOTAL_TIMESTEPS, tb_log_name=run_name, callback=cb)
    train_s = time.time() - t0
    # explicit .zip everywhere: SB3 appends it only to names WITHOUT a suffix, and
    # 'lambda0.0_seed0' has one ('.0_seed0') -> files were saved without an extension
    model.save(final_stem + '.zip')
    model.save(ckpt_file)            # num_timesteps == TOTAL -> a rerun goes straight to eval
    a = aligned(env)
    if a is not None:                # v4: freeze the learned rho for evaluation, record it
        a.frozen = True
        if FINETUNE:
            print(f'  rho FIXED at {a.rho_per_h:.1f} fruit/h for the fine-tune (R95)')
        else:
            print(f'  learned orchard rate rho = {a.rho_per_h:.1f} fruit/h (start {RHO0_FRUIT_PER_H:.0f}; '
                  f'last {min(len(a.trees), RHO_WINDOW)} training trees, tau {NOMINAL_TAU:.0f} s)')
    for stem in (best_stem, final_stem):
        write_meta(stem, env)

    # evaluate the BEST model (SaveBestModel); fall back to the final one
    if os.path.exists(best_stem + '.zip'):
        eval_model, evaluated = MaskedDQN.load(best_stem + '.zip', env=env), 'best'
    else:
        model.save(best_stem + '.zip')
        eval_model, evaluated = model, 'final'
    print(f'  trained {train_s / 60:.1f} min this session; evaluating the {evaluated} model '
          f'on {EVAL_EPISODES} held-out trees')
    metrics = evaluate(greedy_policy(eval_model), env, n_episodes=EVAL_EPISODES)
    if a is not None:                # v4: fruit per hour on the held-out trees (tau NOMINAL_TAU)
        metrics['fruit_per_hour'] = fph_of(metrics)
        metrics['rho_fruit_per_h'] = a.rho_per_h
        print(f'    fruit per hour (tau {NOMINAL_TAU:.0f} s) {metrics["fruit_per_hour"]:.1f} '
              f'(per-tree SD {fph_tree_sd(metrics):.1f}); learned rho {a.rho_per_h:.1f}')
        # R58 (audit item 4): 'best' is the highest TRAINING reward, but rho moved during training,
        # so rewards from different points were scored at different exchange rates. Evaluate the
        # end-of-training model too and keep the one with the higher fruit per hour on these
        # validation trees (tie -> final) as <stem>_selected, which the high level loads.
        chosen, cm = best_stem if evaluated == 'best' else final_stem, metrics
        if evaluated == 'best' and not same_weights(best_stem + '.zip', final_stem + '.zip'):
            print(f'  evaluating the end-of-training model too (rho moved during training)')
            fm = evaluate(greedy_policy(MaskedDQN.load(final_stem + '.zip', env=env)), env,
                          n_episodes=EVAL_EPISODES)
            fm['fruit_per_hour'] = fph_of(fm)
            print(f'    best {metrics["fruit_per_hour"]:.1f} vs final {fm["fruit_per_hour"]:.1f} fruit/h')
            metrics['final_fruit_per_hour'] = fm['fruit_per_hour']
            if fm['fruit_per_hour'] >= metrics['fruit_per_hour']:
                chosen, cm = final_stem, dict(fm, rho_fruit_per_h=a.rho_per_h,
                                              best_fruit_per_hour=metrics['fruit_per_hour'])
        import shutil
        sel_stem = best_stem + '_selected'
        shutil.copyfile(chosen + '.zip', sel_stem + '.zip')
        write_meta(sel_stem, env, extra=dict(selected_from=os.path.basename(chosen),
                                             fruit_per_hour_validation=cm['fruit_per_hour']))
        evaluated = 'final' if chosen == final_stem else 'best'
        metrics = cm
        print(f'  SELECTED: the {evaluated} model -> {os.path.basename(sel_stem)}.zip (+ _meta.json)')
    metrics['env_revision'] = str(getattr(env.unwrapped, 'ENV_REVISION', ''))   # R59
    metrics.update(occlusion_lambda=occlusion_lambda, seed=seed, model=MODEL_PREFIX,
                   evaluated=evaluated, gamma_fallback=FIXED_GAMMA,
                   smdp_gamma=env.unwrapped.SMDP_GAMMA, smdp_t0=env.unwrapped.SMDP_T0,
                   total_timesteps=TOTAL_TIMESTEPS, train_seconds=train_s, **FT_META)
    env.close()

    print(f'    reachable={100 * metrics["mean_episode_reachable_clearance"]:.0f}%'
          f'±{100 * metrics["std_episode_reachable_clearance"]:.0f} '
          f'overall={100 * metrics["mean_episode_clearance"]:.0f}% '
          f'time/tree={metrics["ep_time_s_mean"]:.0f}s '
          f'picks/min={metrics["picks_per_min"]:.2f} '
          f'pose-success={100 * metrics["pose_success_rate"]:.0f}% '
          f'skips/ep={metrics["skips_per_episode"]:.1f} '
          f'coll/ep={metrics["collisions_per_episode"]:.2f}')
    print(f'    flat-cluster fallbacks: {metrics["fallback_trees"]}/{EVAL_EPISODES} eval trees; '
          f'real trees only: reachable={100 * metrics["trees_only_reachable_clearance"]:.0f}% '
          f'time/tree={metrics["trees_only_ep_time_s_mean"]:.0f}s '
          f'picks/min={metrics["trees_only_picks_per_min"]:.2f}')
    stats = dict(getattr(env.unwrapped, "spawn_stats", {}))
    metrics["spawn_stats_session"] = stats                  # JSON only (train + eval)
    if stats:
        print(f'    env stats this session (train+eval; trees, fallbacks, layout rejections, '
              f'carries to the basket): {stats}')
    return metrics, (ckpt_file, buf_file, sidecar)


CSV_KEYS = ['model', 'occlusion_lambda', 'seed', 'evaluated',
            'fruit_per_hour', 'sd_tree_fruit_per_hour',
            'mean_episode_reachable_clearance', 'std_episode_reachable_clearance',
            'reachable_clearance', 'mean_episode_clearance', 'std_episode_clearance',
            'fully_cleared_reachable_frac', 'ep_time_s_mean', 'picks_per_min',
            'fallback_trees', 'trees_only_reachable_clearance', 'trees_only_ep_time_s_mean',
            'trees_only_picks_per_min', 'planned_attempts', 'planned_success_rate',
            'ik_failed_attempts', 'goal_dist_median', 'goal_dist_median_success',
            'goal_dist_median_fail', 'goal_dist_first_median', 'goal_far_share',
            'goal_far_share_first', 'ik_calls_median',
            'time_discounted_picks_mean', 'pose_success_rate', 'ep_len_mean', 'ep_len_std',
            'skips_per_episode', 'plan_fails_per_episode', 'collisions_per_episode',
            'oranges_cleared_mean', 'oranges_spawned_mean', 'oranges_reachable_mean',
            'masking_overhead_s_mean', 'smdp_gamma', 'smdp_t0', 'total_timesteps',
            'train_seconds']


def save(results):
    for r in results:            # both metrics on every row (2026-11-13): fruit/h + its per-tree SD
        if isinstance(r, dict) and r.get('cleared_per_episode'):
            r.setdefault('fruit_per_hour', fph_of(r))
            r['sd_tree_fruit_per_hour'] = fph_tree_sd(r)
    with open(os.path.join(OUT_DIR, JSON_NAME), 'w') as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUT_DIR, CSV_NAME), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_KEYS, extrasaction='ignore')
        w.writeheader()
        for r in results:
            w.writerow(r)
    print(f'\n[saved] {OUT_DIR}/{JSON_NAME} and {CSV_NAME}  ({len(results)} rows)')


def load_existing_rows():
    """Completed rows (from the JSON, which keeps the per-episode lists; CSV fallback)."""
    jp, cp = os.path.join(OUT_DIR, JSON_NAME), os.path.join(OUT_DIR, CSV_NAME)
    try:
        if os.path.exists(jp):
            with open(jp) as f:
                return list(json.load(f))
        if os.path.exists(cp):
            with open(cp, newline='') as f:
                return [dict(r) for r in csv.DictReader(f)]
    except Exception as e:
        print(f'  [resume] could not read previous results ({e}); starting fresh')
    return []


def summarize(results):
    """Mean +/- std ACROSS SEEDS per lambda."""
    from collections import defaultdict
    by = defaultdict(list)
    for r in results:
        by[float(r['occlusion_lambda'])].append(r)

    def agg(rows, key):
        vals = [float(x[key]) for x in rows if x.get(key) not in ('', None)]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (0.0, 0.0)

    print('\n===== SUMMARY (mean +/- std across seeds) =====')
    print(f'{"lambda":>7} {"reachable %":>16} {"time/tree s":>12} {"picks/min":>10} '
          f'{"pose ok %":>10} {"n":>3}')
    for lam in sorted(by):
        rows = by[lam]
        rc_m, rc_s = agg(rows, 'mean_episode_reachable_clearance')
        tt_m, _ = agg(rows, 'ep_time_s_mean')
        pm_m, _ = agg(rows, 'picks_per_min')
        ps_m, _ = agg(rows, 'pose_success_rate')
        print(f'{lam:>7.2f} {100 * rc_m:>7.1f} +/-{100 * rc_s:>4.1f} {tt_m:>12.0f} '
              f'{pm_m:>10.2f} {100 * ps_m:>10.0f} {len(rows):>3}')


# ─────────────────── eval-only: baselines / other checkpoints ───────────────────
BASELINE_CSV, BASELINE_JSON = 'results_lowlevel_baselines.csv', 'results_lowlevel_baselines.json'


def eval_only(kind, model_path):
    """Evaluate WITHOUT training on the same EVAL_EPISODES held-out trees as the trainer:
    kind='random' (uniformly random legal pose) or a saved model (model_path). Rows go to
    results_lowlevel_baselines.csv/.json (the training results file is untouched). The
    per-tree fallback flags are then used to recompute the training results JSON on REAL
    trees only (that run's own eval predates the fallback tracking)."""
    rclpy.init()
    env = make_env(EVAL_SEED_BASE, occlusion_lambda=EVAL_LAMBDA)
    a = aligned(env)
    if a is not None:
        a.frozen = True                  # rho only scores, never steers; keep it fixed
    # fruit ORDER of this evaluation (L1-RQ1o): nearest-first unless --occlusion-lambda is given
    lam_tag = '' if EVAL_LAMBDA == 0.0 else f'_lam{EVAL_LAMBDA:g}'
    rule_info = None
    if kind == 'random':
        act, name = random_policy(), ('random_legal_pose' + ('_direct' if DIRECT else '') + ('_v4env' if a else '')
                                      + lam_tag + ('_test' if TEST_TREES else ''))
    elif kind in ('shortest', 'fixed', 'oracle'):  # heuristic pose rules (pose_rules.py, L1-RQ1h); oracle = N9 bound
        from orange_rl.pose_rules import make_pose_rule
        act, rule_info = make_pose_rule(kind, env, topology='direct' if DIRECT else 'basket')
        name = (f'{kind}_pose' + ('_direct' if DIRECT else '') + ('_v4env' if a else '')
                + lam_tag + ('_test' if TEST_TREES else ''))
        if kind == 'fixed':
            print(f'[pose rule fixed] preference order {rule_info["order"]} (from {rule_info.get("source")})')
        if kind == 'oracle':
            print('[pose oracle] N9 headroom bound, NOT a deployable rule: every legal pose is planned (plan only) '
                  'before each attempt, the cheapest is executed; the probes are not charged to the tree time')
    else:
        path = os.path.expanduser(model_path)
        from orange_rl import provenance   # R59: a pose selector of THIS env definition (its meta)
        stem = path[:-4] if path.endswith('.zip') else path
        mp = stem + '_meta.json'
        provenance.require((json.load(open(mp)) if os.path.exists(mp) else {}).get('env_revision'),
                           f'pose selector {os.path.basename(path)}', is_revision=True)
        act, name = greedy_policy(MaskedDQN.load(path, env=env)), os.path.basename(path) + lam_tag + ('_test' if TEST_TREES else '')
    print(f'=== EVAL ONLY: {name} on {EVAL_EPISODES} held-out trees (seeds '
          f'{EVAL_SEED_BASE}-{EVAL_SEED_BASE + EVAL_EPISODES - 1}) ===')
    t0 = time.time()
    m = evaluate(act, env, n_episodes=EVAL_EPISODES)
    m.update(model=name, occlusion_lambda=EVAL_LAMBDA, seed='', evaluated='eval-only', pose_rule=rule_info,
             smdp_gamma=env.unwrapped.SMDP_GAMMA, smdp_t0=env.unwrapped.SMDP_T0,
             total_timesteps='', train_seconds=0.0, eval_seconds=time.time() - t0,
             spawn_stats_session=dict(getattr(env.unwrapped, "spawn_stats", {})))
    env.close()
    print(f'    reachable={100 * m["mean_episode_reachable_clearance"]:.0f}% '
          f'time/tree={m["ep_time_s_mean"]:.0f}s picks/min={m["picks_per_min"]:.2f} '
          f'pose-success={100 * m["pose_success_rate"]:.0f}%')
    print(f'    flat-cluster fallbacks: {m["fallback_trees"]}/{EVAL_EPISODES}; real trees only: '
          f'reachable={100 * m["trees_only_reachable_clearance"]:.0f}% '
          f'time/tree={m["trees_only_ep_time_s_mean"]:.0f}s '
          f'picks/min={m["trees_only_picks_per_min"]:.2f}')

    jp = os.path.join(OUT_DIR, BASELINE_JSON)
    rows = json.load(open(jp)) if os.path.exists(jp) else []
    rows.append(m)
    with open(jp, 'w') as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(OUT_DIR, BASELINE_CSV), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_KEYS + ['eval_seconds'], extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'[saved] {OUT_DIR}/{BASELINE_CSV} ({len(rows)} rows)')

    v2 = os.path.join(OUT_DIR, JSON_NAME)
    if os.path.exists(v2):
        from orange_rl.count_tree_fallbacks import apply_to_results
        print(f'\n=== trained low level ({JSON_NAME}) on the same trees ===')
        apply_to_results(v2, m["per_episode_fallback"])
    rclpy.shutdown()


# ─────────────────────────── main ─────────────────────────────
def main():
    if not LEGACY:
        _paths.log_run()                  # R60: results folder (+ MANIFEST.md) and RUNS.log
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TB_DIR, exist_ok=True)
    if '--baseline' in sys.argv or '--eval-model' in sys.argv:
        kind = _arg('--baseline', None)
        if kind not in (None, 'random', 'shortest', 'fixed', 'oracle'):
            sys.exit('--baseline supports: random, shortest, fixed, oracle (pose_rules.py)')
        return eval_only(kind if kind else 'model', _arg('--eval-model', None))
    rclpy.init()
    results = [] if SMOKE else load_existing_rows()
    from orange_rl import provenance
    # R59: a finished row of another env definition does not count as done
    done = {(float(r['occlusion_lambda']), int(r['seed'])) for r in results
            if provenance.mismatch(r.get('env_revision') or None) is None}
    if done:
        print(f'[resume] {len(done)} cell(s) already completed -- will skip them.')
    print(f'[tensorboard] tensorboard --logdir {TB_DIR}')
    print('[tensorboard]   rollout/* = reward & episode length; harvest/* = modelled time, '
          'picks/min, pose success (the SMDP objective)')

    grand_t0 = time.time()
    for occlusion_lambda in LAMBDA_VALUES:
        for seed in SEEDS:
            if (float(occlusion_lambda), int(seed)) in done:
                print(f'  [skip -- already done] lambda={occlusion_lambda} seed={seed}')
                continue
            row, leftovers = train_and_eval(occlusion_lambda, seed)
            results.append(row)
            save(results)
            for p in leftovers:                 # cell finished -> drop checkpoint + sidecar
                if os.path.exists(p):
                    os.remove(p)

    summarize(results)
    print(f'\nALL DONE in {(time.time() - grand_t0) / 60:.1f} min. {len(results)} cell(s).')
    print(f'Point the high level at the new model: run_hier_experiments.py LOW_LEVEL_CKPT = '
          f'"{MODEL_PREFIX}_lambda0.0_seed<S>"')
    rclpy.shutdown()


if __name__ == '__main__':
    main()
