#!/usr/bin/env python3
"""check_touch_discovery.py -- Q17 contact rule (2026-11-04, user decision): a contact with an
undetected fruit is a failed attempt AND discovers the touched fruit. Real env code (perception
env), MoveIt/Gazebo stubbed; same stubbing as check_perception_env.py."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import types
import numpy as np
from moveit_msgs.msg import CollisionObject
from orange_rl import vision_model as vm
import orange_rl.cluster_orange_approach_env as base
from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PEnv
from sample_tree_distribution import make_env

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


P = lambda *v: np.array(v, dtype=np.float32)
base.time.sleep = lambda s: None
world = {}


def publish(scene):
    for obj in scene.world.collision_objects:
        if obj.operation == CollisionObject.REMOVE:
            world.pop(obj.id, None)
        else:
            pp = obj.primitive_poses[0].position
            world[obj.id] = np.array([pp.x, pp.y, pp.z])


def perception_env(seed):
    src = make_env(seed); src._spawn_cluster()
    e = object.__new__(PEnv)
    for k in ("trunk", "primary_branches", "branches", "oranges", "np_random", "with_foliage"):
        setattr(e, k, getattr(src, k))
    e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        info=lambda m: None, warn=lambda m: None, error=lambda m: None))
    e.N_POSES, e.use_ik_mask, e.TWO_STAGE = 12, False, False
    e._joint_positions = np.array(ClusterFullTreeEnv.HOME_JOINTS, dtype=np.float32)
    e._scene_version, e._access_key, e._access_cache = 0, None, None
    e.target_idx = e.orange_position = None
    e._reach_mode = 'proxy'
    e._scene_pub = types.SimpleNamespace(publish=publish)
    e._update_planning_scene = lambda: ClusterOrangeApproachEnv._update_planning_scene(e)
    e._get_tool0_position = lambda: P(0.45, 0.15, 0.45)
    e._get_joint_angles = lambda: e._joint_positions.copy()
    for o in e.oranges:
        o["reachable_from_home"] = True
    return e


show("the touch rule is ON by default (Q17), with a PROVISIONAL touch error",
     PEnv.TOUCH_DISCOVERY is True and 0.005 <= PEnv.TOUCH_POS_SIGMA <= 0.03)

# ── a sampled tree: fixed touch errors per tree ──
e = perception_env(3); e._init_perception()
e2 = perception_env(3); e2._init_perception()
show(f"touch errors fixed per tree (same tree -> same errors), {len(e._touch_err)} fruit, RMS "
     f"{100 * np.sqrt((e._touch_err ** 2).sum(1).mean()):.1f} cm",
     np.allclose(e._touch_err, e2._touch_err) and e._touch_err.shape == (len(e.oranges), 3))
show("counter present and zero at the start", e.percept["touch_discovered"] == 0)

# ── a contact on the approach ──
m = perception_env(0)
m.FOLIAGE = vm.FoliageParams(leaves_per_fruit=0, min_leaves=0, fruit_shoot_leaves=(0, 0))
m.trunk, m.primary_branches, m.branches = None, [], []
q_start = np.array(ClusterFullTreeEnv.DEPOSIT_JOINTS, float)
q_goal = q_start + np.array([0.9, 0.2, -0.3, 0.1, 0.0, 0.0])
tip_mid = vm.ur5e_skeleton((q_start + q_goal) / 2)[-1]
tip_end = vm.ur5e_skeleton(q_goal)[-1]
mk = lambda name, pos: dict(name=name, pos=pos.copy(), picked=False, resolved=False,
                            reachable_from_home=True, parent_primary=None, parent_feeder=None)
m.oranges = [mk("orange_0", (tip_end + np.array([0, 0.10, 0])).astype(np.float32)),   # target
             mk("orange_1", tip_mid.astype(np.float32)),                              # hidden, on the way
             mk("orange_2", P(-0.6, 0.9, 0.9))]                                       # hidden, far away
for o in m.oranges:
    o["true_pos"], o["unknown"], o["seen_frac"], o["missed"] = o["pos"].copy(), True, 0.0, False
m.oranges[0]["unknown"] = False; m.oranges[0]["seen_frac"] = 1.0
m.percept = dict(looks=0, detected=1, detected_at_start=1, contacts=0, carry_contacts=0, misses=0,
                 touch_discovered=0, leaves=0)
m._touch_err = np.array([[0, 0, 0], [0.01, -0.02, 0.005], [0, 0, 0]], np.float32)
m.target_idx = 0
m._mask_config = "something"


def fake_exec(self, pose):
    self._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, error_code=1,
                           path=[q_start.tolist(), q_goal.tolist()])
    return True, False


real_exec = ClusterFullTreeEnv._execute_approach
ClusterFullTreeEnv._execute_approach = fake_exec
world.clear(); v0 = m._scene_version
ok, coll = m._execute_approach(None)
o1 = m.oranges[1]
show("a contact with a hidden fruit is still a FAILED attempt (contact), its motion time charged",
     (ok, coll) == (False, True) and m.percept["contacts"] == 1 and m._last_exec["exec_s"] == 3.0)
show("... AND the touched fruit is now KNOWN, flagged as found by touch",
     not o1["unknown"] and o1.get("touch_discovered") and m.percept["touch_discovered"] == 1
     and m.percept["detected"] == 2)
show("its believed position = true position + its fixed touch error (not the truth)",
     np.allclose(o1["pos"], o1["true_pos"] + m._touch_err[1]) and not np.allclose(o1["pos"], o1["true_pos"]))
show("the untouched hidden fruit stays unknown", m.oranges[2]["unknown"])
show("the planning problem changed (scene version, caches cleared) and the fruit is in MoveIt's scene "
     "now, at its believed position",
     m._scene_version == v0 + 1 and m._access_key is None and m._mask_config is None
     and any(np.allclose(p, o1["pos"], atol=1e-4) for p in world.values()))
show("decision-side accessibility will be recomputed at the touch estimate (dec_stale)", o1["dec_stale"])
ok2, coll2 = m._execute_approach(None)
show("the same path again: no second contact with a fruit that is now known (it is an obstacle, the "
     "planner would route around it; here the stub replays the path)",
     m.percept["contacts"] == 1 and m.percept["touch_discovered"] == 1)
# a camera look that sees it replaces the touch estimate
o1["seen_frac"] = 0.0
m._wood = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)); m._foliage = None
m._camera = vm.GlobalCamera.aimed_at(o1["true_pos"] + np.array([0.0, -1.0, 0.0]), o1["true_pos"])
m._detector = vm.FruitDetector(3, 0); m._detector._u[:] = 0.0          # this look detects everything visible
m._joint_positions = np.array(ClusterFullTreeEnv.HOME_JOINTS, dtype=np.float32)
before = o1["pos"].copy()
m._observe()
show("a later camera detection replaces the touch estimate with the camera's (closer to the truth)",
     not np.allclose(o1["pos"], before) and o1["seen_frac"] > 0
     and np.linalg.norm(o1["pos"] - o1["true_pos"]) < np.linalg.norm(before - o1["true_pos"]))

# old rule reproduces the old behaviour
m3 = object.__new__(PEnv); m3.__dict__.update({k: v for k, v in m.__dict__.items()})
m3.TOUCH_DISCOVERY = False
m3.oranges = [dict(o) for o in m.oranges]; m3.oranges[2]["unknown"] = True
m3.percept = dict(m.percept)
show("old rule (TOUCH_DISCOVERY False): nothing is discovered", m3._discover_by_touch([2]) == 0
     and m3.oranges[2]["unknown"])
ClusterFullTreeEnv._execute_approach = real_exec

# ── a contact on the carry / retreat after a pick ──
m.oranges[2]["unknown"] = True
m.oranges[2]["true_pos"] = m.oranges[2]["pos"] = tip_mid.astype(np.float32) + P(0.0, 0.0, 0.01)
real_after = ClusterFullTreeEnv._after_pick


def fake_carry(self):
    self._last_move_path = [q_goal.tolist(), q_start.tolist()]


ClusterFullTreeEnv._after_pick = fake_carry
n0 = m.percept["touch_discovered"]
m._after_pick()
ClusterFullTreeEnv._after_pick = real_after
show("a fruit touched on the carry is counted, the pick stands, and the fruit is discovered",
     m.percept["carry_contacts"] == 1 and not m.oranges[2]["unknown"] and m.percept["touch_discovered"] == n0 + 1)

# ── the step tail reports the counter ──
import inspect
src = inspect.getsource(PEnv.step)
show("step() reports touch_discovered in info", "touch_discovered=" in src)
show("discovery happens inside the motion, before step()'s post-option look and final look",
     "_discover_by_touch" in inspect.getsource(PEnv._execute_approach)
     and "_discover_by_touch" in inspect.getsource(PEnv._after_pick)
     and "_discover_by_touch" not in src)

print('\nALL CHECKS PASSED' if ok_all else '\nSOME CHECKS FAILED')
sys.exit(0 if ok_all else 1)
