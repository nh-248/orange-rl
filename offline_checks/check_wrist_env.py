"""Offline check of the wrist-camera env class (agri-ws-e1, 2026-12-04, branch wrist-camera). Real env code on offline
trees (sample_tree_distribution.make_env pattern: no ROS / Gazebo / MoveIt; MoveIt-facing calls stubbed).
  1. NO OLDER FILE CHANGED: against master, the branch only ADDS files (user: "make no changes to the older
     environments").
  2. A wrist look swaps the camera in and back, keeps the global camera's 'looks' count, counts its own.
  3. The first look (global + wrist at HOME) and looks along moves change the fruit map only through the parent's own
     look code; the global camera's result on its own is unchanged (same tree, same detector).
  4. Looks along a move: one per 1/look_hz of robot time + the end; a failed move: one look at the actual state; a map
     change updates the planning scene; inside a step-away no nested step-away (reported at the next look instead).
  5. Time of a step-away found at the final look / end stow is charged to that transition (_flush_pending).
  6. Trajectory points are read in JOINT_NAMES order whatever the message's order.
  7. The camera body is attached to tool0 in MoveIt with the configured size and place.
  8. INFO / COST: wall time per wrist look on these trees (single thread), and what the wrist camera adds to the first
     map at HOME and along a HOME -> park move.
Usage: ORANGE_RL_SRC (default this repository); run with ROS sourced."""
import os
import subprocess
import sys
import time
import types

ROOT = os.environ.get('ORANGE_RL_SRC', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('ORANGE_RL_WRIST_RIG', os.path.join(ROOT, 'config', 'wrist_camera.yaml'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'offline_checks'))
import numpy as np
from orange_rl import wrist_camera as wcam
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PE
from orange_rl.cluster_full_tree_wrist_env import ClusterFullTreeWristEnv as WE

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


# ── 1. only new files ──
base = subprocess.run(['git', 'merge-base', 'master', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
r = subprocess.run(['git', 'diff', '--name-status', base, '--', '.'], cwd=ROOT, capture_output=True, text=True)
rows = [l.split('\t') for l in r.stdout.strip().splitlines() if l.strip()]
changed = [f for s, *f in rows if s != 'A']
show(f"branch vs its master base {base[:7]}: {len(rows)} files, all ADDED, no existing file changed ({changed or 'none changed'})",
     r.returncode == 0 and rows and not changed)

# ── offline env ──
HOME = np.array([0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0])
PARK = np.array([0.0369, -1.6532, 1.7463, -1.6639, -1.5708, -1.5339])


class _Node:
    def get_logger(self):
        return types.SimpleNamespace(warn=lambda m: None, info=lambda m: None, error=lambda m: None,
                                     debug=lambda m: None)


def make(cls, seed):
    e = object.__new__(cls)
    e.with_foliage, e.np_random, e._branch_uid = True, np.random.default_rng(seed), 0
    e.trunk, e.primary_branches, e.branches, e.oranges = None, [], [], []
    e._node, e.target_idx, e.orange_position, e.N_POSES = _Node(), None, None, 12
    e.BRANCH_LENGTH, e.BRANCH_RADIUS = 0.26, 0.010
    e.DEPOSIT_ENABLED, e.attempts = False, 0

    def teardown():
        e.attempts += 1
        e.trunk, e.primary_branches, e.branches, e.oranges = None, [], [], []
    e._teardown_previous = teardown
    for n in ("_spawn_trunk", "_spawn_primary", "_spawn_branch", "_spawn_orange", "_home_state_valid"):
        setattr(e, n, lambda *a, **k: True)
    for n in ("_spin_once", "_show_foliage_in_gazebo"):
        setattr(e, n, lambda *a, **k: None)
    e.scene_updates = 0

    def scene():
        e.scene_updates += 1
    e._update_planning_scene = scene
    e._camera = None
    e._scene_version = 0
    e._joint_positions = HOME.copy()
    e._spawn_cluster()
    return e


def first_map(cls, seed):
    e = make(cls, seed)
    e._init_perception()
    return e


SEEDS = [9000, 9003, 9006, 9011, 9020]
# ── 2. a wrist look swaps the camera and back ──
w = first_map(WE, SEEDS[0])
cam0, looks0 = w._camera, w.percept['looks']
n0 = w.percept['wrist_looks']
w._wrist_look(HOME)
show("a wrist look restores the global camera and its 'looks' count, and counts itself",
     w._camera is cam0 and w.percept['looks'] == looks0 and w.percept['wrist_looks'] == n0 + 1
     and isinstance(cam0, type(PE.__dict__.get('_camera', cam0))) and not isinstance(w._camera, wcam.PoseCamera))

# ── 3. the global camera's own first map is unchanged; the wrist adds to it ──
same, gain = True, []
for s in SEEDS:
    p, w = first_map(PE, s), first_map(WE, s)
    gp = {i for i, o in enumerate(p.oranges) if not o['unknown']}
    gw = {i for i, o in enumerate(w.oranges) if not o['unknown']}
    same &= gp <= gw
    gain.append((s, len(p.oranges), len(gp), len(gw)))
show("first map at HOME: every fruit the global camera detects is also in the wrist env's map (global look unchanged)",
     same)
for s, n, a, b in gain:
    print(f"INFO  tree {s}: {n} fruit; first map at HOME, global camera {a}, global + wrist {b}")

# ── 4. looks along a move ──
w = first_map(WE, SEEDS[0])
T = np.array([0.0, 1.0, 2.0, 3.0])
P = np.array([HOME + (PARK - HOME) * f for f in (0.0, 0.3, 0.7, 1.0)])
calls = []
w._step_away = lambda charge="approach", touched=(): calls.append(charge) or 0.0
k0, s0 = w.percept['wrist_move_looks'], w.scene_updates
w._after_move(True, P, T)
n_exp = len(wcam.path_samples(P, T, w._wrist.mount['look_hz']))
show(f"a 3 s move at {w._wrist.mount['look_hz']:.0f} Hz: {w.percept['wrist_move_looks'] - k0} looks (expected {n_exp})",
     w.percept['wrist_move_looks'] - k0 == n_exp == 15)
k0 = w.percept['wrist_move_looks']
w._after_move(False, P, T)
show("a failed move: one look, at the actual joint state", w.percept['wrist_move_looks'] - k0 == 1)
# force a map change: forget every fruit, then look along the move
w2 = first_map(WE, SEEDS[1])
for o in w2.oranges:
    o['unknown'], o['seen_frac'] = True, 0.0
calls2 = []
w2._step_away = lambda charge="approach", touched=(): calls2.append(charge) or 0.0
s0 = w2.scene_updates
w2._after_move(True, P, T)
show("a map change during a move updates the planning scene and runs the step-away check once ('return' time)",
     w2.scene_updates == s0 + 1 and calls2 == ['return'])
calls2.clear(); w2._wrist_in_step_away = True; w2._wrist_dirty = False
s0 = w2.scene_updates
w2._wrist_look = lambda q: True                         # force a map change (the first pass mapped the wood too)
w2._after_move(True, P, T)
del w2._wrist_look
show("inside a step-away move: the map is updated, no nested step-away, the change is reported at the next look",
     calls2 == [] and w2.scene_updates == s0 + 1 and w2._wrist_dirty is True and w2._observe() is True
     and w2._wrist_dirty is False)
w2._wrist_in_step_away = False
# the step-away pending time
w3 = first_map(WE, SEEDS[2])
for o in w3.oranges:
    o['unknown'], o['seen_frac'] = True, 0.0
w3._step_away = lambda charge="approach", touched=(): 1.25
w3._step_away_pending_s = 0.5
w3._after_move(True, P, T)
show("a step-away found during a move adds its seconds to the decision's pending time (0.5 + 1.25)",
     abs(w3._step_away_pending_s - 1.75) < 1e-12 and w3.percept['wrist_step_aways'] == 1)

# ── 5. final look / end stow ──
w3._ep_time, w3._option_escape_dt = 10.0, 0.0
info = dict(dt=4.0)
w3._step_away_pending_s = 2.0
x = w3._flush_pending(info)
show("pending step-away time is charged to the transition (dt 4 -> 6, ep_time 10 -> 12) and cleared",
     x == 2.0 and info['dt'] == 6.0 and w3._ep_time == 12.0 and w3._step_away_pending_s == 0.0)

# ── 6. trajectory points in JOINT_NAMES order ──
order = list(reversed(WE.JOINT_NAMES))
pt = lambda q, t: types.SimpleNamespace(positions=list(q), time_from_start=types.SimpleNamespace(sec=int(t), nanosec=int((t % 1) * 1e9)))
jt = types.SimpleNamespace(joint_names=order, points=[pt(list(reversed(range(6))), 0.0), pt(list(reversed(range(6, 12))), 1.5)])
Pp, Tt = w._traj_points(jt)
show("trajectory points re-ordered to JOINT_NAMES, times from time_from_start",
     np.allclose(Pp[0], range(6)) and np.allclose(Pp[1], range(6, 12)) and np.allclose(Tt, [0.0, 1.5]))

# ── 7. the camera body in MoveIt ──
sent = []
w._scene_pub = types.SimpleNamespace(publish=lambda m: sent.append(m))
saved = PE._update_planning_scene
PE._update_planning_scene = lambda self: None          # the parent's own publish is not under test here
try:
    del w._update_planning_scene                       # use the class method (mine) on this instance
    WE._update_planning_scene(w)
finally:
    PE._update_planning_scene = saved
a = sent[-1].robot_state.attached_collision_objects[0] if sent else None
m = w._wrist.mount
show("camera body attached to tool0 in MoveIt: box of body_size at body_centre, is_diff scene",
     a is not None and sent[-1].is_diff and a.link_name == 'tool0' and a.object.id == 'wrist_camera'
     and np.allclose(list(a.object.primitives[0].dimensions), m['body_size'])
     and np.allclose([a.object.primitive_poses[0].position.x, a.object.primitive_poses[0].position.y,
                      a.object.primitive_poses[0].position.z], m['body_centre']))

# ── 8. cost ──
tt, nlook, inview = [], 0, []
for s in SEEDS:
    w = first_map(WE, s)
    path = wcam.path_samples(np.array([HOME, PARK, HOME]), np.array([0.0, 4.0, 8.0]), 5.0)
    for q in path:
        t0 = time.perf_counter(); w._wrist_look(q); tt.append(time.perf_counter() - t0)
        c = w._wrist.at(q)
        inview.append(int(c.in_view(np.array([o['true_pos'] for o in w.oranges]), w.ORANGE_RADIUS).sum()))
tt = np.array(tt) * 1000
print(f"INFO  COST: {len(tt)} wrist looks on {len(SEEDS)} trees (foliage on, single thread): mean {tt.mean():.1f} ms, "
      f"median {np.median(tt):.1f}, 95th pct {np.percentile(tt, 95):.1f}, max {tt.max():.1f}; fruit in view per look: "
      f"mean {np.mean(inview):.1f}, max {max(inview)}")
print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
