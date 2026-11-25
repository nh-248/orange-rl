#!/usr/bin/env python3
"""check_camera_pose_selector.py -- L1p (2026-11-10): the pose selector trained under the camera.
(1) the hidden-corridor input (pose_visibility.py): geometry, what blocks the view, no truth leak;
(2) the perception env appends it only when LL_HIDDEN_INPUT is set (also for the forecast);
(3) the trainer: epsilon schedule, exploration over legal actions only, greedy masking, option ->
    primitive transitions (time outside primitives to the last one, return per attempt), and the
    MaskedDQN plumbing (buffer, train, target sync, save / load, rho persisted);
(4) the rule evaluator: --low-level and --arms get their own folders; --arms skips learned models.
Real code; ROS, Gazebo and MoveIt not needed. Imports the code next to this check (worktree-safe)."""
import json
import os
import subprocess
import sys
import tempfile
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from orange_rl import pose_visibility as PV  # noqa: E402
from orange_rl import vision_model as vm  # noqa: E402

ok_all = True


def show(msg, cond):
    global ok_all
    print(('PASS  ' if cond else 'FAIL  ') + msg)
    ok_all &= bool(cond)


# ── (1) the hidden-corridor input ──
tgt = np.array([0.6, 0.0, 0.5])
pts = PV.corridor_points(tgt, [1.0, 0.0, 0.0], 0.0325)
d_axis = np.linalg.norm(pts[0] - tgt)
show(f"corridor: {len(pts)} points ({PV.N_AXIS} along the approach x (1 + {PV.N_RING} ring)); starts 1 cm off the "
     f"fruit surface ({d_axis:.4f} m from the centre), ends {PV.CORRIDOR_LEN} m further back on the approach side",
     len(pts) == PV.N_AXIS * (1 + PV.N_RING) and abs(d_axis - 0.0425) < 1e-9
     and abs((tgt - pts[-(PV.N_RING + 1)])[0] - (0.0425 + PV.CORRIDOR_LEN)) < 1e-9
     and np.all(pts[:, 0] <= tgt[0]))
ring = pts[1:PV.N_RING + 1] - pts[0]
show("corridor: ring points at the gripper's half-width around the axis, perpendicular to it",
     np.allclose(np.linalg.norm(ring, axis=1), PV.RING_R) and np.allclose(ring[:, 0], 0.0))

cam = vm.GlobalCamera(position=[0.6, -1.2, 0.5], tilt_deg=0.0, pan_deg=0.0, hfov_deg=69.4, vfov_deg=42.5)
clear = np.array([[0.6, 0.0, 0.5]])
show("visible: a point in front of the camera with nothing in between", not PV.hidden_mask(cam, clear)[0])
show("hidden: a point outside the field of view", PV.hidden_mask(cam, [[3.0, 0.0, 0.5]])[0])
show("hidden: a point beyond the depth window", PV.hidden_mask(cam, [[0.6, 2.5, 0.5]])[0])
leaf = vm.Foliage(centre=np.array([[0.6, -0.5, 0.5]]), normal=np.array([[0.0, 1.0, 0.0]]),
                  major=np.array([[1.0, 0.0, 0.0]]), a=0.05, b=0.025)
show("hidden: the sight line crosses a leaf", PV.hidden_mask(cam, clear, foliage=leaf)[0])
wood = (np.array([[0.5, -0.4, 0.5]]), np.array([[0.7, -0.4, 0.5]]), np.array([0.03]))
show("hidden: the sight line crosses a branch", PV.hidden_mask(cam, clear, wood=wood)[0])
show("hidden: the sight line crosses a DETECTED fruit",
     PV.hidden_mask(cam, clear, blockers=[[0.6, -0.3, 0.5]], blocker_radius=0.0325)[0])


def stub_env(fruit, unknown, foliage=None):
    """Perception-like env: azimuths 0/90/180/270 deg, heights 0/+0.1/-0.1, 22 cm out."""
    u = types.SimpleNamespace()
    u.N_POSES, u.ORANGE_RADIUS = 12, 0.0325
    u._camera, u._foliage, u._wood = cam, foliage, None
    u.oranges = [dict(pos=np.array(p, np.float32), picked=False, unknown=k) for p, k in zip(fruit, unknown)]
    u.target_idx, u.orange_position = None, None

    def cand(k):
        az = np.deg2rad([0.0, 90.0, 180.0, 270.0])[k % 4]
        dz = (0.0, 0.10, -0.10)[k // 4]
        return np.asarray(u.orange_position, float) + np.array([0.22 * np.cos(az), 0.22 * np.sin(az), dz])
    u._get_candidate_pose = cand
    return u


u = stub_env([[0.6, 0.0, 0.5]], [False])
h0 = PV.hidden_corridor_share(u, 0)
show(f"only the fruit itself in the way: camera-side poses fully visible (az 270: {h0[3]:.2f}), far-side poses "
     f"partly hidden BEHIND the fruit (az 90: {h0[1]:.2f}; a fruit hiding there would be invisible)",
     h0.shape == (12,) and h0[3] == 0.0 and h0[7] == 0.0 and h0[11] == 0.0 and 0.0 < h0[1] < 0.5)
big = vm.Foliage(centre=np.array([[0.6, 0.12, 0.5]]), normal=np.array([[0.0, 1.0, 0.0]]),
                 major=np.array([[1.0, 0.0, 0.0]]), a=0.6, b=0.6)     # a sheet of leaves 12 cm behind the fruit
u = stub_env([[0.6, 0.0, 0.5]], [False], foliage=big)
h = PV.hidden_corridor_share(u, 0)
show(f"a leaf sheet behind the fruit hides MORE of the far-side corridors (az 90: {h0[1]:.2f} -> {h[1]:.2f}) and "
     f"nothing on the camera side (az 270: {h[3]:.2f})",
     h[1] > h0[1] + 0.3 and h[5] > h0[5] + 0.3 and h[9] > h0[9] + 0.3 and h[3] == 0.0)
show("restores the target after computing", u.target_idx is None and u.orange_position is None)
u = stub_env([[0.6, 0.0, 0.5], [0.6, -0.15, 0.5]], [False, True])
h_unk = PV.hidden_corridor_share(u, 0)
show("NO TRUTH LEAK: an UNDETECTED fruit in front of the corridor changes nothing (it is not known)",
     np.allclose(h_unk, h0))
u = stub_env([[0.6, 0.0, 0.5], [0.6, -0.15, 0.5]], [False, False])
h_det = PV.hidden_corridor_share(u, 0)
show(f"... a DETECTED fruit there does hide part of the camera-side corridor (az 270: {h_det[3]:.2f})",
     h_det[3] > h0[3])
u = stub_env([[0.6, 0.0, 0.5]], [False]); u._camera = None
show("no camera model -> zeros (never fails)", np.all(PV.hidden_corridor_share(u, 0) == 0.0))

# ── (2) the perception env appends it only with LL_HIDDEN_INPUT ──
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE  # noqa: E402
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as P  # noqa: E402
orig = CFE._get_observation
CFE._get_observation = lambda self: np.arange(28, dtype=np.float32)
try:
    e = object.__new__(P)
    e.__dict__.update(stub_env([[0.6, 0.0, 0.5]], [False], foliage=big).__dict__)
    e.target_idx, e.orange_position = 0, np.array([0.6, 0.0, 0.5], np.float32)
    o28 = e._ll_obs_now()
    e.LL_HIDDEN_INPUT = True
    o40 = e._ll_obs_now()
    show("perception env: 28 inputs by default; 40 with LL_HIDDEN_INPUT (the 12 hidden shares appended)",
         o28.shape == (28,) and o40.shape == (40,) and np.allclose(o40[:28], o28)
         and np.allclose(o40[28:], PV.hidden_corridor_share(e, 0)))
finally:
    CFE._get_observation = orig
hsrc = open(os.path.join(ROOT, 'orange_rl/cluster_full_tree_hier_env.py')).read()
psrc = open(os.path.join(ROOT, 'orange_rl/cluster_full_tree_perception_env.py')).read()
show("the option loop builds the pose selector's input through _ll_obs_now (so the hook is used)",
     'll_obs = self._ll_obs_now()' in hsrc and 'LL_HIDDEN_INPUT = False' in psrc
     and 'def _ll_obs_for(self, i, pose_mask):\n        obs = super()._ll_obs_for(i, pose_mask)' in psrc)

# ── (3) the trainer ──
sys.argv = [sys.argv[0], '--seeds', '0']
import orange_rl.train_pose_selector_camera as T  # noqa: E402
show(f"trainer: same settings as the full-knowledge selectors ({T.TOTAL} primitives, save every {T.SAVE_FREQ}, "
     f"rho from {T.FK.RHO0_FRUIT_PER_H:.0f} /h), obs {T.OBS_DIM}, name {T.PREFIX}, camera on",
     T.TOTAL == 5000 and T.SAVE_FREQ == 500 and T.OBS_DIM == 52 and T.PREFIX == 'lowlevel_v4pt'
     and T.RH.PERCEPTION and T.HP == T.FK.HYPERPARAMS)
show(f"epsilon: 1.0 at 0, {T.epsilon(750):.3f} at 750, 0.05 from 1,500 (SB3's linear schedule)",
     T.epsilon(0) == 1.0 and abs(T.epsilon(750) - 0.525) < 1e-9 and abs(T.epsilon(1500) - 0.05) < 1e-9 and T.epsilon(4000) == 0.05)
show("training trees never overlap the validation (9000-9029) or test (9100-9189) trees",
     T.TRAIN_SEED_BASE >= 10_000)


class FakeQ:
    device = 'cpu'

    def q_net(self, x):
        import torch
        q = torch.zeros((1, 13)); q[0, 9] = 5.0; q[0, 4] = 2.0
        return q


m = np.zeros(13, bool); m[[1, 4, 12]] = True
r = T.LearnerRule(FakeQ(), t0=0, seed=1)
acts = [r(np.zeros(40), m) for _ in range(400)]
show(f"exploring: only legal actions ({sorted(set(acts))}), poses ~90% ({np.mean([a < 12 for a in acts]):.2f}), "
     f"the primitive counter advances ({r.t})",
     set(acts) <= {1, 4, 12} and 0.84 < np.mean([a < 12 for a in acts]) < 0.96 and r.t == 400)
g = T.LearnerRule(FakeQ(), greedy=True)
show("greedy: masked argmax (pose 4; the illegal pose 9 with the highest Q is never taken); no counting",
     g(np.zeros(40), m) == 4 and g.t == 0)

from orange_rl.masked_dqn import RhoReward  # noqa: E402
rf = RhoReward(180.0 / 3600.0)
prims = [dict(ll_obs=np.full(40, 1.0), ll_mask=m, ll_action=4, ll_dt=3.0),
         dict(ll_obs=np.full(40, 2.0), ll_mask=m, ll_action=1, ll_dt=5.0)]
tr = T.option_transitions(prims, 12.0, 1, rf)
(o0, n0, a0, r0, d0, i0), (o1, n1, a1, r1, d1, i1) = tr
show("option -> primitives: the first chains to the second (next obs / next mask), not terminal, discount 1, no pick",
     np.all(n0 == 2.0) and not d0 and i0['discount'] == 1.0 and i0['picked'] == 0.0
     and np.array_equal(i0['action_mask'], m) and abs(r0 - 10 * (0 - 0.05 * 3.0)) < 1e-9)
show("... the last ends the attempt (done, discount 0), carries the pick and the option's extra 4 s "
     "(escape / final look / stow): reward 10 * (1 - rho * 9 s)",
     d1 and i1['discount'] == 0.0 and i1['picked'] == 1.0 and abs(i1['dt'] - 9.0) < 1e-9
     and abs(r1 - 10 * (1 - 0.05 * 9.0)) < 1e-9)

# MaskedDQN plumbing on the spaces env: buffer, train, target sync, save / load, rho persisted
import torch  # noqa: E402
from stable_baselines3.common.utils import polyak_update  # noqa: E402
from orange_rl.masked_dqn import MaskedDQN  # noqa: E402
model = MaskedDQN('MlpPolicy', T._Spaces(), gamma=T.FK.FIXED_GAMMA, seed=0,
                  **{k: v for k, v in T.HP.items() if k != 'verbose'}, verbose=0)
model.replay_buffer.reward_fn = RhoReward(160.0 / 3600.0)
d = tempfile.mkdtemp()
from stable_baselines3.common.logger import configure  # noqa: E402
model.set_logger(configure(d, []))
rng = np.random.default_rng(0)
for k in range(64):
    for (o, no, a, rr, dd, info) in T.option_transitions(
            [dict(ll_obs=rng.normal(size=T.OBS_DIM), ll_mask=m, ll_action=int(rng.choice([1, 4, 12])), ll_dt=2.0)],
            4.0, int(k % 2), model.replay_buffer.reward_fn):
        model.replay_buffer.add(o[None], no[None], np.array([a]), np.array([rr]), np.array([dd]), [info])
w0 = [p.detach().clone() for p in model.q_net.parameters()]
model.num_timesteps = 64
model._current_progress_remaining = 0.5
model.train(gradient_steps=4, batch_size=32)
moved = any(not torch.equal(a, b) for a, b in zip(w0, model.q_net.parameters()))
polyak_update(model.q_net.parameters(), model.q_net_target.parameters(), 1.0)
synced = all(torch.equal(a, b) for a, b in zip(model.q_net.parameters(), model.q_net_target.parameters()))
show("MaskedDQN on the spaces env: transitions stored, 4 gradient steps change the net, target sync copies it",
     model.replay_buffer.size() == 64 and moved and synced)
model.replay_buffer.reward_fn.rho = 190.0 / 3600.0
model.save(os.path.join(d, 'm.zip')); model.save_replay_buffer(os.path.join(d, 'b.pkl'))
m2 = MaskedDQN.load(os.path.join(d, 'm.zip'), env=T._Spaces())
m2.load_replay_buffer(os.path.join(d, 'b.pkl'))
show("checkpoint: model + buffer reload; the learned rho survives (it lives in the buffer's reward)",
     m2.replay_buffer.size() == 64 and abs(3600 * m2.replay_buffer.reward_fn.rho - 190.0) < 1e-9
     and all(torch.equal(a, b) for a, b in zip(model.q_net.parameters(), m2.q_net.parameters())))
tsrc = open(os.path.join(ROOT, 'orange_rl/train_pose_selector_camera.py')).read()
show("trainer: nearest-first chooses the fruit; the learner is the env's pose rule; hidden input from the flag",
     'RH._nearest_first(env, mask)' in tsrc and 'u._pose_rule = rule' in tsrc and 'u.LL_HIDDEN_INPUT = HIDDEN' in tsrc
     and "u.LL_FREE_SKIP = True" in tsrc)
show("trainer: checkpoint + state every 500 steps (resume after a restart), snapshots every 1,000, best vs final "
     "on the validation trees -> _selected with a meta saying camera + hidden input",
     "model.save_replay_buffer(ckpt + '_buffer.pkl')" in tsrc and '_snap_step' in tsrc
     and "hidden_input=HIDDEN, travel_input=TRAVEL, obs_dim=OBS_DIM" in tsrc and "_selected')" in tsrc)

# ── (4) the rule evaluator: own folders for --low-level and --arms ──
base = tempfile.mkdtemp()
env = dict(os.environ, ORANGE_RL_RESULTS=base, PYTHONPATH=ROOT + ':' + os.environ.get('PYTHONPATH', ''))


def ev(argv):
    c = (f"import sys; sys.argv=['x']+{argv!r}; sys.path.insert(0, {ROOT!r}); "
         "import orange_rl.run_hier_eval_only as v; print(v.RUN_DIR); print(v.SEEDS); print(v.ARMS)")
    r = subprocess.run([sys.executable, '-c', c], capture_output=True, text=True, env=env, timeout=300)
    return (r.stdout.strip().splitlines() or [r.stderr[-300:]])


from orange_rl.env_revision import ENV_REVISION  # noqa: E402
root = os.path.join(base, f'env{ENV_REVISION}')
o = ev(['--perception'])
show("default run: unchanged folder (eval_v6_perception_touch), learned seeds kept",
     o[-3].endswith('/eval_v6_perception_touch') and o[-2] != '[]' and o[-1] == 'None')
o = ev(['--perception', '--low-level', os.path.join(root, 'lowlevel_v4pt_lambda0.0_seed0_selected')])
show(f"--low-level <camera-trained>: own folder ({os.path.basename(o[-3])})",
     o[-3].endswith('/eval_v6_perception_touch_llv4pt'))
o = ev(['--perception', '--arms', 'nearest'])
show(f"--arms nearest: own folder ({os.path.basename(o[-3])}), no learned sequencers",
     o[-3].endswith('_armsnearest') and o[-2] == '[]')
o = ev(['--perception', '--arms', 'nearest,learned'])
show("--arms nearest,learned: the learned sequencers stay in", o[-2] != '[]')
rsrc = open(os.path.join(ROOT, 'orange_rl/run_hier_experiments.py')).read()
show("make_env: a selector whose meta says hidden_input switches the input on, and refuses without the camera",
     "if meta.get('hidden_input'):" in rsrc and 'env.LL_HIDDEN_INPUT = True' in rsrc and 'runs only with --perception' in rsrc)
# ── (5) the controls of the pre-set rule (2026-11-10): B = camera without the input, A = no camera ──
def tr(argv):
    c = (f"import sys; sys.argv=['x']+{argv!r}; sys.path.insert(0, {ROOT!r}); "
         "import orange_rl.train_pose_selector_camera as T; print(T.PREFIX, T.OBS_DIM, T.RH.PERCEPTION, T.HIDDEN, T.CAMERA)")
    r = subprocess.run([sys.executable, '-c', c], capture_output=True, text=True, env=env, timeout=300)
    return (r.stdout.strip().splitlines() or [''])[-1], r.returncode, r.stderr[-400:]
o, _, _ = tr(['--seeds', '0'])
show(f"C (main arm; + joint-travel input since 2026-11-19, check_travel_input.py): {o}", o == 'lowlevel_v4pt 52 True True True')
o, _, _ = tr(['--no-hidden-input'])
show(f"B (camera, no hidden input): {o}", o == 'lowlevel_v4pt_nohid 40 True False True')
o, _, _ = tr(['--no-camera'])
show(f"A (same world, FULL knowledge, no input): {o}", o == 'lowlevel_v4h 40 False False False')
o, _, _ = tr(['--no-camera', '--direct'])
show(f"A, fruit to fruit: {o}", o == 'lowlevel_v4dh 40 False False False')
o, rc, err = tr(['--no-camera', '--perception'])
show("--no-camera with --perception is refused", rc != 0 and 'contradict' in err)
o = ev(['--perception', '--low-level', os.path.join(root, 'lowlevel_v4pt_lambda0.0_seed1_selected')])
show(f"a seed-1 selector keeps its seed in the folder name ({os.path.basename(o[-3])})",
     o[-3].endswith('/eval_v6_perception_touch_llv4pt_seed1'))
o = ev(['--perception', '--low-level', os.path.join(root, 'lowlevel_v4h_lambda0.0_seed0_selected')])
show(f"control A evaluated under the camera: own folder ({os.path.basename(o[-3])})",
     o[-3].endswith('/eval_v6_perception_touch_llv4h'))
print('\nALL CHECKS PASSED' if ok_all else '\nSOME CHECKS FAILED')
sys.exit(0 if ok_all else 1)
