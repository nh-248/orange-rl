"""Offline check of the low-level v2 changes (2026-10-06): normalised 'fruit remaining'
input, the SMDP time info that every primitive step now reports (dt, discount, next-state
pose mask), the high level reusing it, and the low-level trainer config (SMDP buffer,
masked target, v2 output names). Real env/learner code; only MoveIt/Gazebo are stubbed."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
import gymnasium as gym
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv
from orange_rl.masked_dqn import MaskedDQN, SMDPMaskedReplayBuffer

P = lambda *v: np.array(v, dtype=np.float32)

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

# ── a ClusterFullTreeEnv with MoveIt/Gazebo stubbed ──
e = object.__new__(ClusterFullTreeEnv)
e.oranges = [dict(name=f"o{i}", pos=P(0.1 * i, 0.55, 0.60), picked=False, resolved=False)
             for i in range(5)]
e.target_idx, e.orange_position = 0, e.oranges[0]["pos"]
e.use_ik_mask, e.N_POSES = True, 12
e._pose_counts = np.zeros(13, dtype=int); e._pose_success = np.zeros(12, dtype=int)
e._pose_steps_sum = np.zeros(12, dtype=int)
e.step_count, e.max_steps = 0, 200
e._consecutive_failures = e._consecutive_skips = 0
e._scene_version, e._joint_positions = 0, np.zeros(6, dtype=np.float32)
e.DEPOSIT_ENABLED, e._deposit_joints = True, np.zeros(6)
MASK = np.array([True] * 3 + [False] * 9 + [False])
e._pose_masks = lambda apply_failed=True: MASK.copy()
e._get_joint_angles = lambda: np.zeros(6, dtype=np.float32)
e._current_orange = lambda: e.oranges[e.target_idx] if e.target_idx is not None else None
e._is_pose_feasible = lambda pose: True
e._delete_entity = lambda name: None
e._update_planning_scene = e._spin_once = lambda: None
e._cluster_cleared = lambda: all(o["resolved"] for o in e.oranges)
e._terminal_unpicked_penalty = lambda: 0.0
def next_target():
    live = [i for i, o in enumerate(e.oranges) if not o["resolved"]]
    e.target_idx = live[0] if live else None
    e.orange_position = e.oranges[e.target_idx]["pos"] if live else None
e._select_next_target = next_target
outcome = {"ok": True}
def execute(pose):
    e._last_exec = {"planned": True, "plan_s": 0.6, "traj_s": 2.0}
    return outcome["ok"], False
e._execute_approach = execute
def after_pick():
    e._last_deposit = {"ok": True, "plan_s": 0.3, "traj_s": 1.0, "vel": 1.0, "retreat_s": 0.0}
e._after_pick = after_pick

# 1. normalised remaining-fruit input
obs = e._get_observation()
show(f"obs is 28-dim, 'remaining' = 5 / MAX_TOTAL_FRUIT {e.MAX_TOTAL_FRUIT} = "
     f"{5 / e.MAX_TOTAL_FRUIT:.2f} (got {obs[-1]:.2f})",
     obs.shape == (28,) and abs(obs[-1] - 5 / e.MAX_TOTAL_FRUIT) < 1e-6)

# 2. a successful pick reports its modelled duration, discount and the next mask
obs, r, term, trunc, info = e.step(0)
exp = e.T_DECISION + 0.6 + 2.0 * e.REAL_TRAJ_SCALE + 0.3 + 1.0 * 1.0 / e.REAL_VEL_SCALE \
    + e.T_GRASP_RELEASE
show(f"pick: reward unchanged (10), dt = decision + plan + motion x5 + carry x10 + grasp "
     f"= {exp:.1f} s (got {info['dt']:.1f})", r == 10.0 and abs(info["dt"] - exp) < 1e-9)
show(f"pick: discount = 0.95^(dt/10) = {0.95 ** (exp / 10):.3f} (got {info['discount']:.3f})",
     abs(info["discount"] - 0.95 ** (exp / 10)) < 1e-9)
show("pick: info carries the NEXT state's 13-dim pose mask",
     info["action_mask"].shape == (13,) and np.array_equal(info["action_mask"], MASK))
show(f"pick: obs 'remaining' drops to 4/20 (got {obs[-1]:.2f})", abs(obs[-1] - 0.2) < 1e-6)

# 3. a failed plan: no motion, no carry -> short dt, discount close to 1
outcome["ok"] = False
_, r, _, _, info = e.step(1)
show(f"plan failure: dt = decision + plan = {e.T_DECISION + 0.6:.1f} s, no motion "
     f"(got {info['dt']:.1f}), reward -0.1", abs(info["dt"] - (e.T_DECISION + 0.6)) < 1e-9
     and r == -0.1)
outcome["ok"] = True

# 4. a stale timing record is never reused: a skip right after a plan costs only T_DECISION
_, r, _, _, info = e.step(12)
show(f"skip after a failed plan: dt = {e.T_DECISION} s (stale _last_exec cleared; got "
     f"{info['dt']:.2f})", info.get("skipped") and abs(info["dt"] - e.T_DECISION) < 1e-9)

# 5. last fruit picked -> no target: all-ones fallback mask, terminated
for o in e.oranges:
    o["resolved"] = o["picked"] = True
e.oranges[-1]["resolved"] = e.oranges[-1]["picked"] = False
e.target_idx, e.orange_position = 4, e.oranges[4]["pos"]
_, _, term, _, info = e.step(0)
show("clearing the tree: terminated, mask falls back to all-ones (unused: done)",
     term and info["action_mask"].all())

# 6. the high level inherits the same clock
show("high level inherits the time model (same constants, same _primitive_dt)",
     ClusterFullTreeHierEnv._primitive_dt is ClusterFullTreeEnv._primitive_dt
     and ClusterFullTreeHierEnv.SMDP_GAMMA == ClusterFullTreeEnv.SMDP_GAMMA
     and ClusterFullTreeHierEnv.T_DECISION == ClusterFullTreeEnv.T_DECISION
     and "TIME_BUDGET" in ClusterFullTreeHierEnv.__dict__)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_hier_env.py').read()
show("high-level option loop sums the primitive steps' info['dt']",
     'dt += p_info["dt"]' in src and 'self._primitive_dt(' not in src)

# 7. trainer config: SMDP buffer + masked target, v2 names (AST: no ROS import needed)
import ast
tsrc = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_fulltree_diagnostic.py').read()
tree = ast.parse(tsrc)
consts = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign)
          for t in n.targets if isinstance(t, ast.Name)}
hp = {k.arg for k in consts["HYPERPARAMS"].keywords}
show("trainer: replay_buffer_class=SMDPMaskedReplayBuffer in HYPERPARAMS",
     "replay_buffer_class" in hp and "SMDPMaskedReplayBuffer" in tsrc)
show("trainer: v2 output names (old results_diagnostic_10k.csv no longer skips every seed)",
     ast.literal_eval(consts["CSV_NAME"]) == "results_lowlevel_v2.csv"
     and ast.literal_eval(consts["MODEL_PREFIX"]) == "lowlevel_v2")
show("trainer: reachable = IK census flag, not the 0.85 m sphere",
     'reachable_from_home' in tsrc and 'REACH_PROXY' not in tsrc)
show("trainer: checkpoint-resume + save-best callbacks",
     'ResumeCheckpoint(' in tsrc and 'SaveBestModel(' in tsrc)

# 8. learner end to end on a tiny fake low-level env: discounts + masks reach the buffer
class FakeLL(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (28,), np.float32)
    action_space = gym.spaces.Discrete(13)
    def reset(self, seed=None, options=None):
        super().reset(seed=seed); self.t = 0
        return np.zeros(28, np.float32), {}
    def action_masks(self):
        return MASK.copy()
    def step(self, a):
        self.t += 1
        return (np.full(28, self.t / 10, np.float32), float(a == 0), self.t >= 10, False,
                {"dt": 2.0 + a, "discount": 0.95 ** ((2.0 + a) / 10), "action_mask": MASK.copy()})
m = MaskedDQN("MlpPolicy", FakeLL(), gamma=0.95, learning_starts=20, buffer_size=500,
              train_freq=4, gradient_steps=1, replay_buffer_class=SMDPMaskedReplayBuffer,
              policy_kwargs=dict(net_arch=[16]), verbose=0, seed=0)
m.learn(120)
rb = m.replay_buffer
n = rb.pos
acts = rb.actions[:n, 0, 0].astype(int)
show(f"learner: only legal poses taken during training (actions {sorted(set(acts))})",
     set(acts) <= {0, 1, 2})
show("learner: buffer stores per-transition time discounts (no NaN fallback)",
     not np.isnan(rb.discounts[:n]).any()
     and np.allclose(rb.discounts[:n, 0], 0.95 ** ((2.0 + acts) / 10)))
show("learner: buffer stores the 13-dim next-state masks",
     rb.next_masks.shape[-1] == 13 and np.array_equal(rb.next_masks[0, 0], MASK))

# 9. checkpoint files keep their extensions even for dotted stems (smoke-run bug 2026-10-06:
#    'lambda0.0_seed0' looked like suffix '.0_seed0' to SB3 -> saved without .zip/.pkl ->
#    resume and best-model lookup silently failed)
import os, tempfile
from orange_rl.training_callbacks import ResumeCheckpoint, SaveBestModel
d = tempfile.mkdtemp()
stem = os.path.join(d, 'lowlevel_v2_ckpt_lambda0.0_seed0')
best = os.path.join(d, 'lowlevel_v2_lambda0.0_seed0')
m.learn(40, reset_num_timesteps=False,
        callback=[ResumeCheckpoint(stem, stem + '_buffer', save_freq=20),
                  SaveBestModel(best, check_freq=20)])
show(f"dotted stems: checkpoint + buffer + best saved as .zip/.pkl (dir: {sorted(os.listdir(d))})",
     os.path.exists(stem + '.zip') and os.path.exists(stem + '_buffer.pkl')
     and os.path.exists(best + '.zip'))
m2 = MaskedDQN.load(stem + '.zip', env=FakeLL())
m2.load_replay_buffer(stem + '_buffer.pkl')
show(f"resume: reloaded at step {m2.num_timesteps} with its SMDP buffer "
     f"({type(m2.replay_buffer).__name__}, {m2.replay_buffer.pos} transitions)",
     m2.num_timesteps > 0 and isinstance(m2.replay_buffer, SMDPMaskedReplayBuffer))
tsrc = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_fulltree_diagnostic.py').read()
show("trainer: no save/load on a bare stem", all(x not in tsrc for x in
     ('.save(final_stem)', '.save(best_stem)', '.save(ckpt_stem)', '.load(ckpt_stem',
      '.load(best_stem,', 'load_replay_buffer(buf_stem)')))

# 10. TensorBoard harvest metrics from the training episodes
import glob
from orange_rl.training_callbacks import HarvestTimeLogger
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
tb = tempfile.mkdtemp()
m3 = MaskedDQN("MlpPolicy", FakeLL(), learning_starts=20, buffer_size=500,
               replay_buffer_class=SMDPMaskedReplayBuffer, policy_kwargs=dict(net_arch=[16]),
               tensorboard_log=tb, verbose=0, seed=0)
m3.learn(100, tb_log_name='lambda0.0_seed0', callback=HarvestTimeLogger())
ea = EventAccumulator(glob.glob(os.path.join(tb, 'lambda0.0_seed0_1', '*'))[0]); ea.Reload()
tags = ea.Tags()['scalars']
want = {'harvest/ep_time_s', 'harvest/picks_per_ep', 'harvest/picks_per_min',
        'harvest/pose_success', 'rollout/ep_rew_mean'}
show(f"TensorBoard: harvest/* logged next to rollout/* (tags {sorted(t for t in tags if '/' in t)})",
     want <= set(tags))
ep_t = ea.Scalars('harvest/ep_time_s')[-1].value
show(f"TensorBoard: episode time = sum of info dt over 10 steps, in [20, 50] s (got {ep_t:.1f})",
     20.0 <= ep_t <= 50.0)
print("\nALL CHECKS PASSED")
