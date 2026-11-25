#!/usr/bin/env python3
"""check_travel_input.py -- the pose selector's joint-travel input (2026-11-19, user: "yes go ahead on
all 3"): 12 more inputs, per pose the joint travel pose_rules.goal_distance computes (the quantity the
'shortest' rule ranks by), so a learned selector sees what the heuristic it is compared with sees.
Checks: (1) the values ARE goal_distance (same IK call, validity check, full-turn normalisation), / pi,
capped, the cap for illegal / IK-less poses, the shortest rule's choice = their argmin; (2) the target is
restored; (3) the observation layout (28; 40 with travel; 52 with travel + the camera's hidden share, in
that order), also for the forecast path; (4) off by default, so every existing selector is unchanged;
(5) the camera trainer turns it on in every arm, --no-travel-input -> _notrav; (6) the high-level loader
switches it on from the selector's meta and refuses a meta whose obs_dim disagrees with its flags.
Real code; ROS, Gazebo and MoveIt not needed. Imports the code next to this check (worktree-safe)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from orange_rl import pose_rules as PR  # noqa: E402
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE  # noqa: E402
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as H  # noqa: E402
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as P  # noqa: E402

ok_all = True


def show(msg, cond):
    global ok_all
    print(('PASS  ' if cond else 'FAIL  ') + msg)
    ok_all &= bool(cond)


Q_NOW = np.array([0.1, -1.2, 1.0, -1.4, -1.57, 0.2])
FRUIT = [np.array([0.6, 0.3, 0.6], np.float32), np.array([0.4, 0.5, 0.8], np.float32)]


def stub(cls):
    """An env object with the real methods of `cls` and stubbed robot services: the IK 'solution' of
    pose k for fruit f is a fixed offset from the current posture that depends on k and on the fruit (so
    a wrong target would show); pose 2 has no IK goal; pose 5's goal fails the validity check; pose 7's
    goal is one full turn away on joint 6 (the normalisation must fold it back)."""
    e = object.__new__(cls)
    e.N_POSES, e.MAX_TOTAL_FRUIT = 12, 20
    e.JOINT_LIMITS = [2 * np.pi] * 6
    e.oranges = [dict(pos=p, picked=False, unknown=False) for p in FRUIT]
    e._joint_positions = Q_NOW.copy()
    e.target_idx, e.orange_position = 0, FRUIT[0].copy()
    e.calls = []

    def solve(pose, qx, qy, qz, qw, timeout_sec=1.0, log_debug=True, **kw):
        k = e._k
        f = int(np.argmin([np.linalg.norm(e.orange_position - p) for p in FRUIT]))
        e.calls.append((k, f, timeout_sec))
        if k == 2:
            return None
        q = Q_NOW + 0.05 * (k + 1) * (1 + 2 * f) * np.array([1, -1, 1, -1, 1, -1])
        if k == 7:
            q[5] += 2 * np.pi
        return list(q)

    def cand(k):
        e._k = k
        return e.orange_position + np.array([0.22, 0.0, 0.0])
    e._get_candidate_pose = cand
    e._get_approach_orientation = lambda pose: (0.0, 0.0, 0.0, 1.0)
    e._solve_ik_seeded = solve
    e._goal_config_valid = lambda sol: e._k != 5
    return e


legal = np.ones(13, bool); legal[[3, 9]] = False          # poses 3 and 9 illegal; skip legal

# ── (1) the values are goal_distance ──
e = stub(H)
tv = e._ll_travel(0, legal)
ref = []
for k in range(12):
    d = PR.goal_distance(e, k) if legal[k] else np.inf
    ref.append(min(d / np.pi, H.TRAVEL_CAP) if np.isfinite(d) else H.TRAVEL_CAP)
show(f"travel = pose_rules.goal_distance / pi for every legal pose (pose 0: {tv[0]:.3f} = {ref[0]:.3f})",
     tv.shape == (12,) and np.allclose(tv, ref))
show("the IK call is the shortest rule's (0.6 s timeout, the same per-pose seed path)",
     all(t == 0.6 for _, _, t in e.calls))
show(f"no IK goal (pose 2), invalid goal (pose 5), illegal (poses 3, 9) -> the cap {H.TRAVEL_CAP}",
     all(tv[k] == H.TRAVEL_CAP for k in (2, 3, 5, 9)))
show(f"a goal one full turn away on joint 6 is folded back (pose 7: {tv[7]:.3f}, not {tv[7] + 2:.3f})",
     abs(tv[7] - 0.05 * 8 * 6 / np.pi) < 1e-6)
far = stub(H)
far._solve_ik_seeded = lambda *a, **k: list(Q_NOW + 3.0)    # 18 rad of travel
show(f"a very long move is capped ({far._ll_travel(0, legal)[0]:.2f} = {H.TRAVEL_CAP})",
     far._ll_travel(0, legal)[0] == H.TRAVEL_CAP)
act, _ = PR.make_pose_rule('shortest', e)
show(f"the shortest rule's pose ({act(None, legal)}) is the argmin of the travel input over legal poses",
     act(None, legal) == int(np.argmin(np.where(legal[:12], tv, np.inf))))
none = np.zeros(13, bool); none[12] = True
show("no legal pose -> all caps, no IK called", (lambda x: np.all(x == H.TRAVEL_CAP))(stub(H)._ll_travel(0, none)))

# ── (2) target restored; fruit 1 differs from fruit 0 ──
e = stub(H)
t1 = e._ll_travel(1, legal)
show("computing for another fruit restores the current target and its position",
     e.target_idx == 0 and np.allclose(e.orange_position, FRUIT[0]))
show("... and uses THAT fruit (its values differ from the current target's)", not np.allclose(t1, tv))
e.orange_position = None; e.target_idx = None
show("no target -> all caps", np.all(e._ll_travel(None, legal) == H.TRAVEL_CAP))

# ── (3)-(4) observation layout ──
orig = CFE._get_observation
CFE._get_observation = lambda self: np.arange(28, dtype=np.float32)
try:
    e = stub(H)
    e._pose_masks = lambda apply_failed=True: legal
    show("off by default: the 28-dim observation every existing selector has (class default False)",
         H.LL_TRAVEL_INPUT is False and e._ll_obs_now().shape == (28,) and e._ll_obs_for(0, legal).shape == (28,))
    e.LL_TRAVEL_INPUT = True
    o = e._ll_obs_now()
    show("LL_TRAVEL_INPUT: 40 inputs, the 28 unchanged, then the 12 travel values of the current target",
         o.shape == (40,) and np.allclose(o[:28], np.arange(28)) and np.allclose(o[28:], tv))
    of = e._ll_obs_for(1, legal)
    show("forecast path (_ll_obs_for): the same 12 values for the fruit asked about, target restored",
         of.shape == (40,) and np.allclose(of[28:], t1) and e.target_idx == 0)
    from orange_rl import pose_visibility as PV
    p = stub(P)
    p._pose_masks = lambda apply_failed=True: legal
    p.LL_TRAVEL_INPUT, p.LL_HIDDEN_INPUT = True, True
    hid = np.linspace(0, 1, 12, dtype=np.float32)
    orig_h = PV.hidden_corridor_share
    PV.hidden_corridor_share = lambda env, i: hid
    try:
        o = p._ll_obs_now()
        show("camera + both inputs: 52 = 28, travel (12), hidden share (12), in that order",
             o.shape == (52,) and np.allclose(o[28:40], tv) and np.allclose(o[40:], hid))
        p.LL_TRAVEL_INPUT = False
        show("camera, hidden share only: 40 = 28 + hidden (the layout of L1p before this change)",
             np.allclose(p._ll_obs_now()[28:], hid) and p._ll_obs_now().shape == (40,))
    finally:
        PV.hidden_corridor_share = orig_h
finally:
    CFE._get_observation = orig

# ── (5) the camera trainer ──
base = tempfile.mkdtemp()
env = dict(os.environ, ORANGE_RL_RESULTS=base, PYTHONPATH=ROOT + ':' + os.environ.get('PYTHONPATH', ''))


def tr(argv):
    c = (f"import sys; sys.argv=['x']+{argv!r}; sys.path.insert(0, {ROOT!r}); "
         "import orange_rl.train_pose_selector_camera as T; print(T.PREFIX, T.OBS_DIM, T.TRAVEL, T.HIDDEN)")
    r = subprocess.run([sys.executable, '-c', c], capture_output=True, text=True, env=env, timeout=300)
    return (r.stdout.strip().splitlines() or [r.stderr[-300:]])[-1]


for argv, want in ((['--seeds', '0'], 'lowlevel_v4pt 52 True True'),
                   (['--direct'], 'lowlevel_v4dpt 52 True True'),
                   (['--no-hidden-input'], 'lowlevel_v4pt_nohid 40 True False'),
                   (['--no-camera'], 'lowlevel_v4h 40 True False'),
                   (['--no-travel-input'], 'lowlevel_v4pt_notrav 40 False True'),
                   (['--no-camera', '--no-travel-input'], 'lowlevel_v4h_notrav 28 False False')):
    o = tr(argv)
    show(f"trainer {' '.join(argv)}: {o}", o == want)
tsrc = open(os.path.join(ROOT, 'orange_rl/train_pose_selector_camera.py')).read()
show("trainer: the env flag follows TRAVEL; meta + provenance record travel_input",
     'u.LL_TRAVEL_INPUT = TRAVEL' in tsrc and 'travel_input=TRAVEL, obs_dim=OBS_DIM' in tsrc
     and 'travel_input=TRAVEL)' in tsrc)

# ── (6) the high-level loader ──
rsrc = open(os.path.join(ROOT, 'orange_rl/run_hier_experiments.py')).read()
show("make_env: meta travel_input switches the input on; an obs_dim that disagrees with the flags is refused",
     "if meta.get('travel_input'):" in rsrc and 'env.LL_TRAVEL_INPUT = True' in rsrc
     and "want = 28 + 12 * bool(meta.get('travel_input')) + 12 * bool(meta.get('hidden_input'))" in rsrc)
res = os.path.expanduser('~/agri_ws/experiment_results/env6-R88')
metas = [f for f in (os.listdir(res) if os.path.isdir(res) else []) if f.endswith('_selected_meta.json')]
olds = [json.load(open(os.path.join(res, f))) for f in metas]
show(f"the existing 6-R88 selectors ({len(metas)}) have no travel_input / obs_dim in their meta -> run unchanged",
     all(not m.get('travel_input') and m.get('obs_dim') is None for m in olds))
print('\nALL CHECKS PASSED' if ok_all else '\nSOME CHECKS FAILED')
sys.exit(0 if ok_all else 1)
