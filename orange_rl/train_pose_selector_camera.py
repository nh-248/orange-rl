#!/usr/bin/env python3
"""
train_pose_selector_camera.py -- L1p (2026-11-10, user: "is training redundant because we're in a
full-knowledge environment?"; ROBUSTNESS_PLAN L1p, queue #13b): a pose selector TRAINED UNDER THE
CAMERA.

WHY A SEPARATE TRAINER. The full-knowledge selectors (run_fulltree_diagnostic.py) train in the
low-level env, where every fruit is known. Here the selector must live through what only exists
under partial knowledge: fruit the camera has not seen, firm contacts with them (a failed attempt,
the fruit discovered by touch), brushes (bruising risk), the camera's look after every attempt.
All of that is in the perception env, which is a HIGH-level env (one step = one fruit). So this
trainer drives the perception env exactly as the rule evaluation does -- nearest-first chooses the
fruit, the pose rule inside every option chooses the pose (cluster_full_tree_hier_env._ll_predict,
the hook the heuristic pose rules use) -- and the LEARNER is that pose rule. Training world =
evaluation world (same looks, contact rule, retries, escapes, end stow, final look).

WHAT IS THE SAME AS THE FULL-KNOWLEDGE SELECTORS (R54): MaskedDQN with the masked Double-DQN target,
the same hyperparameters (imported from run_fulltree_diagnostic), 5,000 primitives, epsilon
1.0 -> 0.05 over 30%, exploration 90% legal pose / 10% drop, the free drop, reward
10 * (pick - rho * dt) per primitive with the return per attempt (discount 0 at the primitive that
ends the option), rho learned from the selector's own fruit per hour (rolling 30 trees + 30 s, from
160 /h until 10 trees), save-best on the training reward every 500 steps, then best vs final on the
30 validation trees, the better (fruit per hour) kept as <stem>_selected (R58).
The time of an option that is not inside a primitive (fruit to fruit: the escape after a failed
attempt, the final look from park, the end-of-tree stow) is charged to the option's last primitive,
as AlignedLowLevel does.

WHAT IS NEW: (1) the camera; (2) LL_HIDDEN_INPUT: 12 more inputs, per pose the share of its
corridor the camera cannot see (pose_visibility.py); --no-hidden-input trains without them (the
gated ablation). (2b) LL_TRAVEL_INPUT (2026-11-19, user: "yes go ahead on all 3"): 12 more inputs,
per pose the joint travel the 'shortest' rule ranks by (cluster_full_tree_hier_env._ll_travel), ON in
every arm (A, B, C) so the hidden-input contrast stays clean; --no-travel-input trains without them
(-> ..._notrav; optional ablation). (3) snapshots every 1,000 steps (passive; for the R65 question of whether more
training helps).

Run (Gazebo + MoveIt up; under scripts/supervise.sh for restarts, resumes from the last checkpoint):
  python3 train_pose_selector_camera.py --seeds 0                  [basket]  -> lowlevel_v4pt
  python3 train_pose_selector_camera.py --direct --seeds 0         [direct]  -> lowlevel_v4dpt
  ... --no-hidden-input                       control B: camera, no hidden input -> ..._nohid
  ... --no-camera                             control A: same world, FULL knowledge -> lowlevel_v4h / v4dh
      (A is selected best-vs-final in its own training world, full knowledge, as lowlevel_v4 was;
       every arm is COMPARED under the camera with run_hier_eval_only.py --perception --arms nearest)
  ... --no-travel-input                       without the joint-travel input -> ..._notrav (any arm)
  ... --smoke                                                      300 steps, 3 eval trees, fresh
"""
import json
import os
import shutil
import sys
import time

# --no-camera (L1p control A, 2026-11-10): the SAME trainer and world (hierarchical env, nearest-first)
# under FULL knowledge, no hidden input -> separates the training world from the camera experience
CAMERA = '--no-camera' not in sys.argv
if CAMERA and '--perception' not in sys.argv:   # run_hier_experiments reads its flags at import
    sys.argv.append('--perception')
if not CAMERA and '--perception' in sys.argv:
    raise SystemExit('--no-camera and --perception contradict each other')

import numpy as np                                                       # noqa: E402
import gymnasium as gym                                                  # noqa: E402
import torch                                                             # noqa: E402

import orange_rl.run_hier_experiments as RH                              # noqa: E402
from orange_rl import run_fulltree_diagnostic as FK                      # noqa: E402  (settings)
from orange_rl.masked_dqn import MaskedDQN, RhoReward                    # noqa: E402
from orange_rl import paths as _paths, provenance                        # noqa: E402


def _arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


DIRECT = RH.DIRECT
SMOKE = '--smoke' in sys.argv
HIDDEN = CAMERA and '--no-hidden-input' not in sys.argv     # no camera -> no hidden-corridor input
TRAVEL = '--no-travel-input' not in sys.argv                # joint-travel input, every arm (2026-11-19)
SEEDS = [int(v) for v in str(_arg('--seeds', '0')).split(',')]
TOTAL = 300 if SMOKE else FK.TOTAL_TIMESTEPS
SAVE_FREQ = 100 if SMOKE else FK.SAVE_FREQ
SNAP_FREQ = 1000
EVAL_TREES = 3 if SMOKE else 30
TRAIN_SEED_BASE = 60_000          # training trees (validation 9000-9029, test 9100-9189 never used)
HP = dict(FK.HYPERPARAMS)
N_POSES = 12
OBS_DIM = 28 + (N_POSES if TRAVEL else 0) + (N_POSES if HIDDEN else 0)

OUT_DIR = _paths.results_root()
# names: pt = trained under the camera (severity contact rule), h = trained in the hierarchical world with
# full knowledge (control A); _nohid = camera without the hidden-corridor input (control B);
# _notrav = without the joint-travel input (2026-11-19)
PREFIX = ('lowlevel_smoke_v4' if SMOKE else 'lowlevel_v4') + ('d' if DIRECT else '') + ('pt' if CAMERA else 'h') \
    + ('_nohid' if CAMERA and not HIDDEN else '') + ('' if TRAVEL else '_notrav')
TB_DIR = os.path.join(OUT_DIR, f'tb_{PREFIX}')


class _Spaces(gym.Env):
    """Spaces only (MaskedDQN needs an env to build its networks and buffer); never stepped."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
    action_space = gym.spaces.Discrete(N_POSES + 1)

    def reset(self, seed=None, options=None):
        return np.zeros(OBS_DIM, np.float32), {}

    def step(self, a):
        raise RuntimeError('never stepped')


def epsilon(t):
    """SB3's linear schedule as in the full-knowledge trainer: 1.0 -> final over the first 30%."""
    frac = HP['exploration_fraction'] * TOTAL
    return float(max(HP['exploration_final_eps'], 1.0 - (1.0 - HP['exploration_final_eps']) * t / frac))


class LearnerRule:
    """The pose rule the perception env calls before every primitive: epsilon-greedy over the
    LEGAL actions (exploration as MaskedDQN._sample_action), greedy when `greedy`."""

    def __init__(self, model, t0=0, greedy=False, seed=0):
        self.model, self.t, self.greedy = model, int(t0), greedy
        self.rng = np.random.default_rng(seed + 7919 * t0)

    def __call__(self, obs, mask):
        m = np.asarray(mask, dtype=bool)
        if not self.greedy:
            self.t += 1
            if self.t <= HP['learning_starts'] or self.rng.random() < epsilon(self.t):
                legal = np.flatnonzero(m)
                poses = legal[legal < N_POSES]
                if len(poses) and self.rng.random() < 0.9:
                    return int(self.rng.choice(poses))
                if m[N_POSES]:
                    return N_POSES
                return int(self.rng.choice(legal))
        with torch.no_grad():
            q = self.model.q_net(torch.as_tensor(np.asarray(obs, np.float32)[None],
                                                 device=self.model.device)).cpu().numpy()[0]
        q[~m] = -1e9
        return int(np.argmax(q))


def option_transitions(prims, option_dt, picked, reward_fn):
    """The primitive transitions of one option, as the replay buffer stores them. The option's
    time outside its primitives (escape, final look, end stow) goes to its LAST primitive; the
    last primitive ends the attempt (done, discount 0) and carries the pick."""
    out = []
    n = len(prims)
    extra = max(0.0, float(option_dt) - sum(float(p['ll_dt']) for p in prims))
    for j, p in enumerate(prims):
        last = j == n - 1
        dt = float(p['ll_dt']) + (extra if last else 0.0)
        pk = float(picked) if last else 0.0
        nxt = prims[j]['ll_obs'] if last else prims[j + 1]['ll_obs']
        nmask = np.ones(N_POSES + 1, bool) if last else np.asarray(prims[j + 1]['ll_mask'], bool)
        info = dict(discount=0.0 if last else 1.0, action_mask=nmask, picked=pk, dt=dt)
        out.append((np.asarray(p['ll_obs'], np.float32), np.asarray(nxt, np.float32), int(p['ll_action']),
                    float(reward_fn(pk, dt)), bool(last), info))
    return out


def _own_ll_meta(path=None):
    """6-R137 (2026-12-04, N5): RH.make_env reads a FROZEN selector's meta only to gate and configure the env. Here
    the LEARNER is the pose rule (no frozen selector is loaded; make_env below sets every low-level switch itself),
    but the default file (lowlevel_v4[d] ..._selected, made in 6-R88) was still read and, in a newer revision,
    refused. So the env is configured from THIS trainer's own settings, stamped with the current revision. No other
    selector is read or used; the revision gate for everything this trainer saves or resumes is unchanged."""
    return dict(env_revision=provenance.current(), topology='direct' if DIRECT else 'basket', free_skip=True,
                perception=CAMERA, hidden_input=HIDDEN, travel_input=TRAVEL, obs_dim=OBS_DIM)


RH.low_level_meta = _own_ll_meta                    # make_env (RH) reads this name at call time


def make_env(seed):
    env = RH.make_env(seed, None, perception=CAMERA)  # nearest-first world, as the rule evaluation
    u = env.unwrapped
    u.LL_HIDDEN_INPUT = HIDDEN
    u.LL_TRAVEL_INPUT = TRAVEL
    u.LL_FORECAST = False                           # the high level is a rule here: no forecast
    u.LL_FREE_SKIP = True                           # v4: drop always legal (R54)
    return env


def run_tree(env, rule, seed):
    """One tree, nearest-first. Returns (options [(prims, dt, picked)], picks, seconds, percept)."""
    u = env.unwrapped
    env.reset(seed=seed)
    opts, done = [], False
    while not done:
        mask = u.action_masks()
        if not np.any(mask):
            break
        a = RH._nearest_first(env, mask)
        _o, _r, term, trunc, info = env.step(a)
        prims = list(getattr(u, '_option_primitives', None) or [])
        if prims:
            opts.append((prims, float(info.get('dt', 0.0)), int(info.get('outcome') == 'picked')))
        done = term or trunc
    picks = sum(1 for o in u.oranges if o['picked'])
    return opts, picks, float(getattr(u, '_ep_time', 0.0)), dict(getattr(u, 'percept', {}) or {})


def meta_for(stem, rho_fn, extra=None):
    m = dict(model=os.path.basename(stem), objective='average_reward', free_skip=True,
             topology='direct' if DIRECT else 'basket', perception=CAMERA,
             contact_rule='severity' if CAMERA else None, hidden_input=HIDDEN, travel_input=TRAVEL, obs_dim=OBS_DIM,
             trained_with=('nearest-first under the camera (L1p)' if CAMERA else
                           'nearest-first in the hierarchical env, full knowledge (L1p control A)'),
             rho_fruit_per_h=3600.0 * rho_fn.rho, rho0_fruit_per_h=FK.RHO0_FRUIT_PER_H,
             nominal_tau=FK.NOMINAL_TAU, rho_window=FK.RHO_WINDOW, env_version=6,
             env_revision=provenance.current(), **(extra or {}))
    with open(stem + '_meta.json', 'w') as fh:
        json.dump(m, fh, indent=1)
    return m


def train(seed):
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.utils import polyak_update
    run = f'lambda0.0_seed{seed}'
    best, final = os.path.join(OUT_DIR, f'{PREFIX}_{run}'), os.path.join(OUT_DIR, f'{PREFIX}_{run}_final')
    ckpt = os.path.join(OUT_DIR, f'{PREFIX}_ckpt_{run}')
    state_f = ckpt + '_state.json'
    if SMOKE:
        for f in os.listdir(OUT_DIR):
            if f.startswith(PREFIX + '_'):
                os.remove(os.path.join(OUT_DIR, f))
    env = make_env(seed)
    u = env.unwrapped
    dummy = _Spaces()
    if os.path.exists(ckpt + '.zip'):
        provenance.require(best, f'checkpoint {os.path.basename(ckpt)}')
        model = MaskedDQN.load(ckpt + '.zip', env=dummy)
        model.load_replay_buffer(ckpt + '_buffer.pkl')
        st = json.load(open(state_f))
        print(f'  RESUME at {st["t"]}/{TOTAL} (tree {st["k"]})', flush=True)
    else:
        provenance.stamp(best, prefix=PREFIX, seed=seed, direct=DIRECT, perception=CAMERA, hidden_input=HIDDEN,
                         travel_input=TRAVEL)
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = MaskedDQN('MlpPolicy', dummy, gamma=FK.FIXED_GAMMA, seed=seed,
                          **{k: v for k, v in HP.items() if k != 'verbose'}, verbose=0)
        model.replay_buffer.reward_fn = RhoReward(FK.RHO0_FRUIT_PER_H / 3600.0, pick_reward=10.0)
        st = dict(t=0, k=0, trees=[], ep_rewards=[], best=-1e18)
    rho_fn = model.replay_buffer.reward_fn
    model.set_logger(configure(os.path.join(TB_DIR, run), ['tensorboard']))
    rule = LearnerRule(model, t0=st['t'], seed=seed)
    u._pose_rule = rule
    from orange_rl.option_logger import set_log_arm
    set_log_arm(env, 'train')
    t_wall = time.time()
    while st['t'] < TOTAL:
        t0 = st['t']
        opts, picks, secs, pc = run_tree(env, rule, TRAIN_SEED_BASE + 10_000 * seed + st['k'])
        ep_r = 0.0
        for prims, dt, picked in opts:
            for (o, no, a, r, d, info) in option_transitions(prims, dt, picked, rho_fn):
                model.replay_buffer.add(o[None], no[None], np.array([a]), np.array([r]),
                                        np.array([d]), [info])
                ep_r += r
                st['t'] += 1
                t = st['t']
                model.num_timesteps = t
                model._current_progress_remaining = max(0.0, 1.0 - t / TOTAL)
                if t > HP['learning_starts'] and t % HP['train_freq'] == 0:
                    model.train(gradient_steps=HP['gradient_steps'], batch_size=HP['batch_size'])
                if t % HP['target_update_interval'] == 0:
                    polyak_update(model.q_net.parameters(), model.q_net_target.parameters(), 1.0)
                if t % SNAP_FREQ == 0 and not SMOKE:
                    model.save(f'{best}_snap_step{t}.zip')
        rule.t = st['t']                              # the rule counted the same primitives
        st['k'] += 1
        st['trees'].append([picks, secs])
        st['ep_rewards'] = (st['ep_rewards'] + [ep_r])[-100:]
        if len(st['trees']) >= FK.RHO_MIN_TREES:     # rho = own fruit per second (R54)
            w = st['trees'][-FK.RHO_WINDOW:]
            rho_fn.rho = sum(p for p, _ in w) / sum(s + FK.NOMINAL_TAU for _, s in w)
        lg = model.logger
        for key, val in (('rollout/ep_rew_mean', float(np.mean(st['ep_rewards']))),
                         ('rollout/exploration_rate', epsilon(st['t'])),
                         ('harvest/picks_per_ep', picks), ('harvest/ep_time_s', secs),
                         ('harvest/picks_per_min', 60.0 * picks / max(secs, 1e-9)),
                         ('ll/rho_fruit_per_h', 3600.0 * rho_fn.rho),
                         ('percept/contacts', pc.get('contacts', 0)), ('percept/brushes', pc.get('brushes', 0)),
                         ('percept/touch_discovered', pc.get('touch_discovered', 0)),
                         ('percept/misses', pc.get('misses', 0))):
            lg.record(key, val)
        lg.dump(step=st['t'])
        print(f'  tree {st["k"]}: steps {st["t"]}/{TOTAL}  picks {picks}  {secs:.0f} s  '
              f'contacts {pc.get("contacts", 0)}  brushes {pc.get("brushes", 0)}  eps {epsilon(st["t"]):.2f}  '
              f'rho {3600.0 * rho_fn.rho:.1f}/h  ({(time.time() - t_wall) / 60:.0f} min)', flush=True)
        # save-best (training reward, as SaveBestModel) and checkpoint, at each SAVE_FREQ crossing
        if st['t'] // SAVE_FREQ > t0 // SAVE_FREQ or st['t'] >= TOTAL:
            mean_r = float(np.mean(st['ep_rewards']))
            if mean_r > st['best']:
                st['best'] = mean_r
                model.save(best + '.zip')
            model.save(ckpt + '.zip')
            model.save_replay_buffer(ckpt + '_buffer.pkl')
            with open(state_f + '.tmp', 'w') as fh:
                json.dump(st, fh)
            os.replace(state_f + '.tmp', state_f)
    model.save(final + '.zip')
    for stem in (best, final):
        meta_for(stem, rho_fn)
    return env, best, final, rho_fn


def evaluate_model(env, stem):
    """Greedy, rho frozen (it only scores), nearest-first, on the validation trees: the rule
    evaluation's own evaluate() (same per-tree records as every other arm)."""
    from orange_rl.option_logger import set_log_arm
    u = env.unwrapped
    model = MaskedDQN.load(stem + '.zip', device='auto')
    u._pose_rule = LearnerRule(model, greedy=True)
    set_log_arm(env, 'eval_' + os.path.basename(stem))
    r = RH.evaluate(env, EVAL_TREES, lambda e, o, m: RH._nearest_first(e, m))
    return r


def main():
    import rclpy
    _paths.log_run()
    if not rclpy.ok():
        rclpy.init()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'=== L1p {PREFIX}: pose selector trained {"under the camera" if CAMERA else "with FULL knowledge"} in '
          f'the hierarchical world ({"direct" if DIRECT else "basket"}, hidden-corridor input '
          f'{"ON" if HIDDEN else "OFF"}, joint-travel input {"ON" if TRAVEL else "OFF"}, obs {OBS_DIM}), '
          f'{TOTAL} primitives ===', flush=True)
    for seed in SEEDS:
        res_f = os.path.join(OUT_DIR, f'results_{PREFIX}_seed{seed}.json')
        if os.path.exists(res_f) and not SMOKE:
            print(f'  seed {seed} done ({res_f}); skipping')
            continue
        t0 = time.time()
        env, best, final, rho_fn = train(seed)
        train_s = time.time() - t0
        print(f'  learned orchard rate rho = {3600.0 * rho_fn.rho:.1f} fruit/h; evaluating best and final '
              f'on {EVAL_TREES} validation trees', flush=True)
        rb = evaluate_model(env, best)
        rf = evaluate_model(env, final) if os.path.exists(final + '.zip') else rb
        print(f'    best {rb["fph_as_run"]:.1f} vs final {rf["fph_as_run"]:.1f} fruit/h', flush=True)
        chosen, rc = (final, rf) if rf['fph_as_run'] >= rb['fph_as_run'] else (best, rb)
        sel = os.path.join(OUT_DIR, f'{PREFIX}_lambda0.0_seed{seed}_selected')
        shutil.copyfile(chosen + '.zip', sel + '.zip')
        meta_for(sel, rho_fn, extra=dict(selected_from=os.path.basename(chosen),
                                         fruit_per_hour_validation=rc['fph_as_run']))
        print(f'  SELECTED: {os.path.basename(chosen)} -> {os.path.basename(sel)}.zip (+ _meta.json)', flush=True)
        with open(res_f + '.tmp', 'w') as fh:
            json.dump(dict(prefix=PREFIX, seed=seed, train_seconds=train_s, rho_fruit_per_h=3600.0 * rho_fn.rho,
                           selected=os.path.basename(chosen), env_revision=provenance.current(),
                           best=rb, final=rf), fh, default=float)
        os.replace(res_f + '.tmp', res_f)
        env.close()


if __name__ == '__main__':
    main()
