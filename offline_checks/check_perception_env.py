"""Offline check of the perception environment (2026-10-13): what is TRUE vs what is KNOWN,
the fruit map, the planner's scene, contacts with undetected fruit, misses from position
error, and the look after every option. Real env code on real sampled trees; MoveIt/Gazebo
stubbed. The live reset path still needs a Gazebo smoke run."""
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
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PEnv
from sample_tree_distribution import make_env

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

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
    """A perception env carrying an offline-generated tree."""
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
        o["reachable_from_home"] = True       # the census (IK) is not run offline
    return e

# ── 1. reset-time perception on a real sampled tree ──
world.clear()
e = perception_env(3)
truth = np.array([o["pos"] for o in e.oranges]).copy()
e._init_perception()
known = [i for i, o in enumerate(e.oranges) if not o["unknown"]]
unknown = [i for i, o in enumerate(e.oranges) if o["unknown"]]
show(f"tree with {len(truth)} fruit and {e.percept['leaves']} leaves: {len(known)} detected at the "
     f"first look, {len(unknown)} not", 0 < len(known) < len(truth)
     and e.percept["detected"] == len(known) == e.percept["detected_at_start"])
show("the truth is kept separately and is untouched",
     np.allclose(np.array([o["true_pos"] for o in e.oranges]), truth))
err = np.array([np.linalg.norm(e.oranges[i]["pos"] - truth[i]) for i in known])
show(f"detected fruit carry a REPORTED position: error {1000 * err.mean():.1f} mm on average, "
     f"max {1000 * err.max():.1f} mm (not the truth, not far off)", 0.0 < err.mean() < 0.03 and err.max() < 0.06)
show("the fruit map (_known_fruit) is exactly the detected fruit", e._known_fruit() == known)
e2 = perception_env(3); e2._init_perception()
show("same tree -> same leaves, same detections, same reported positions",
     [o["unknown"] for o in e2.oranges] == [o["unknown"] for o in e.oranges]
     and all(np.allclose(a["pos"], b["pos"]) for a, b in zip(e.oranges, e2.oranges)))

# ── 2. the planner's scene holds only detected fruit, at their reported positions ──
ids = sorted(int(k.split("_")[-1]) for k in world if k.startswith("col_orange_"))
show(f"planning scene: fruit objects for the {len(ids)} detected fruit only",
     ids == sorted(int(e.oranges[i]["name"].split("_")[-1]) for i in known))
i0 = known[0]
show("...placed at the reported position, not the true one",
     np.allclose(world[f"col_{e.oranges[i0]['name']}"], e.oranges[i0]["pos"], atol=1e-6)
     and not np.allclose(world[f"col_{e.oranges[i0]['name']}"], truth[i0], atol=1e-6))

# ── 3. high level: undetected fruit are not selectable and not in the observation ──
# (on tree 3 the detected fruit happen to be out of the arm's reach -- seeing a fruit is
#  not the same as reaching it -- so take the first tree where a detected fruit is reachable)
for seed in range(3, 40):
    e = perception_env(seed); e._init_perception()
    known = [i for i, o in enumerate(e.oranges) if not o["unknown"]]
    unknown = [i for i, o in enumerate(e.oranges) if o["unknown"]]
    if e.action_masks().any() and unknown:
        break
print(f"      (using tree {seed}: {len(known)} detected, {len(unknown)} not)")
mask = e.action_masks(); F_ = e.HL_FEATURES
obs = e._get_observation().reshape(-1)[:20 * F_].reshape(20, F_)
show("undetected fruit: mask False and an all-zero observation slot",
     not mask[unknown].any() and np.allclose(obs[unknown], 0.0))
show(f"detected fruit can be selectable ({int(mask.sum())} of {len(known)} right now) and their "
     f"slot shows the REPORTED position", mask[known].any()
     and all(np.allclose(obs[i, 0:3], e.oranges[i]["pos"]) for i in known if obs[i, F_ - 1] == 1.0))

# ── 4. corridor and low-level observation use only what is known ──
c = perception_env(0)
c.FOLIAGE = vm.FoliageParams(leaves_per_fruit=0, min_leaves=0, fruit_shoot_leaves=(0, 0))
c.trunk, c.primary_branches, c.branches = None, [], []
mk = lambda name, pos: dict(name=name, pos=pos.copy(), picked=False, resolved=False,
                            reachable_from_home=True, parent_primary=None, parent_feeder=None)
c.oranges = [mk("orange_0", P(0.0, 0.55, 0.60)), mk("orange_1", P(0.0, 0.45, 0.60))]
for o in c.oranges:
    o["true_pos"], o["unknown"], o["seen_frac"], o["missed"] = o["pos"].copy(), True, 0.0, False
c.oranges[0]["unknown"] = False
c.target_idx, c.orange_position = 0, c.oranges[0]["pos"]
c._current_orange = lambda: c.oranges[c.target_idx]
pre = P(0.0, 0.35, 0.60)                              # approach passes through fruit 1
show("an UNDETECTED fruit in the approach corridor does not block it (the system cannot know)",
     c._corridor_clear(pre, include_fruit=True))
c.oranges[1]["unknown"] = False
show("...once it is detected, it blocks the corridor", not c._corridor_clear(pre, include_fruit=True))
c.oranges[1]["unknown"] = True
c._pose_masks = lambda apply_failed=True: np.ones(13, dtype=bool); c.use_ik_mask = True
ll = ClusterFullTreeEnv._get_observation(c)
show(f"low-level observation: no neighbour offsets and 'remaining' = 1/20 with one known fruit "
     f"(got {ll[-1]:.2f})", np.allclose(ll[21:27], 0.0) and abs(ll[-1] - 1 / 20) < 1e-6)

# ── 5. looking again: picking the fruit in front reveals the one behind ──
world.clear()
v = perception_env(0)
v.FOLIAGE = vm.FoliageParams(leaves_per_fruit=0, min_leaves=0, fruit_shoot_leaves=(0, 0))
v.trunk, v.primary_branches, v.branches = None, [], []
cam = vm.GlobalCamera()
far = cam.c + cam.forward * 1.3
v.oranges = [mk("orange_0", far.astype(np.float32)),
             mk("orange_1", (cam.c + cam.forward * 1.2).astype(np.float32))]   # 10 cm in front
v._init_perception()
# fix the detector's per-fruit draws so the test does not depend on the 3% of fully
# visible fruit the detector misses by design; then look again from scratch
v._detector._u[:] = 0.5
for o in v.oranges:
    o["unknown"], o["seen_frac"], o["pos"] = True, 0.0, o["true_pos"].copy()
v._observe()
show("a fruit directly behind another is not detected at first",
     v.oranges[0]["unknown"] and not v.oranges[1]["unknown"])
ver = v._scene_version
show("another look with nothing changed changes nothing (decide once per view)",
     v._observe() is False and v.oranges[0]["unknown"] and v._scene_version == ver)
v.oranges[1]["picked"] = True
show("after the front fruit is picked, the next look detects the one behind; the scene version advances",
     v._observe() is True and not v.oranges[0]["unknown"] and v._scene_version == ver + 1)

# ── 6. what really happens when the arm moves: contact and miss ──
m = perception_env(0)
m.TOUCH_DISCOVERY = False      # this section tests the contact itself (old rule); the Q17 touch
                               # discovery is tested in check_touch_discovery.py
m.FOLIAGE = vm.FoliageParams(leaves_per_fruit=0, min_leaves=0, fruit_shoot_leaves=(0, 0))
m.trunk, m.primary_branches, m.branches = None, [], []
q_start = np.array(ClusterFullTreeEnv.DEPOSIT_JOINTS, float)
q_goal = q_start + np.array([0.9, 0.2, -0.3, 0.1, 0.0, 0.0])
tip_mid = vm.ur5e_skeleton((q_start + q_goal) / 2)[-1]      # where the gripper passes
tip_end = vm.ur5e_skeleton(q_goal)[-1]
m.oranges = [mk("orange_0", (tip_end + np.array([0, 0.10, 0])).astype(np.float32)),   # target
             mk("orange_1", tip_mid.astype(np.float32)),                              # on the way
             mk("orange_2", P(-0.6, 0.9, 0.9))]                                       # far away
for o in m.oranges:
    o["true_pos"], o["unknown"], o["seen_frac"], o["missed"] = o["pos"].copy(), False, 1.0, False
m.percept = dict(looks=0, detected=3, detected_at_start=3, contacts=0, carry_contacts=0, misses=0, leaves=0)
m.target_idx = 0
def fake_exec(self, pose):
    self._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, error_code=1,
                           path=[q_start.tolist(), q_goal.tolist()])
    return True, False
real_exec = ClusterFullTreeEnv._execute_approach
ClusterFullTreeEnv._execute_approach = fake_exec
show("all fruit known, estimate exact -> the approach succeeds as usual",
     m._execute_approach(None) == (True, False) and m.percept["contacts"] == 0)
m.oranges[1]["unknown"] = True
ok, coll = m._execute_approach(None)
show(f"an UNDETECTED fruit on the executed path -> the attempt ends as a contact, its motion time is "
     f"charged (contacts {m.percept['contacts']}, exec_s {m._last_exec['exec_s']})",
     (ok, coll) == (False, True) and m.percept["contacts"] == 1 and abs(m._last_exec["exec_s"] - 2 * m._last_exec["contact_t"]) < 1e-9 and 0 < m._last_exec["contact_t"] <= 3.0
     and m._last_contact == [1])
m.oranges[1]["unknown"] = False; m.oranges[2]["unknown"] = True
show("an undetected fruit far from the path causes no contact", m._execute_approach(None) == (True, False))
m.oranges[0]["pos"] = m.oranges[0]["true_pos"] + P(0.02, 0.0, 0.0)
show(f"reported position 2 cm off (within GRASP_TOL {m.GRASP_TOL} m) -> still a pick",
     m._execute_approach(None) == (True, False) and m.percept["misses"] == 0)
m.oranges[0]["pos"] = m.oranges[0]["true_pos"] + P(0.04, 0.0, 0.0)
ok, coll = m._execute_approach(None)
show("reported position 4 cm off -> a MISS: nothing grasped, the fruit is marked",
     (ok, coll) == (False, False) and m.percept["misses"] == 1 and m.oranges[0]["missed"])
dt_miss = m._primitive_dt(picked=False)
show(f"a miss costs decision + planning + the executed motion + the grasp ({dt_miss:.1f} s)",
     abs(dt_miss - (m.T_DECISION + 0.5 + 3.0 * m.REAL_TRAJ_SCALE + m.T_GRASP_RELEASE)) < 1e-9)
pm = m._pose_masks()
show("a missed fruit offers no pose again, only 'skip' -> the option ends", pm[12] and not pm[:12].any())
ClusterFullTreeEnv._execute_approach = real_exec
# carry to the basket
m.oranges[0]["missed"] = False
m.oranges[1]["unknown"] = True
ClusterFullTreeEnv._after_pick_real = ClusterFullTreeEnv._after_pick
def fake_carry(self):
    self._last_move_path = [q_goal.tolist(), q_start.tolist()]
ClusterFullTreeEnv._after_pick = fake_carry
m._after_pick()
show("an undetected fruit touched on the carry is counted separately; the pick stands",
     m.percept["carry_contacts"] == 1 and m.percept["contacts"] == 1)
ClusterFullTreeEnv._after_pick = ClusterFullTreeEnv._after_pick_real

# ── 7. one step = option, then look, then refresh ──
s = perception_env(seed); s._init_perception()
known = [i for i, o in enumerate(s.oranges) if not o["unknown"]]
hid = [i for i, o in enumerate(s.oranges) if o["unknown"]]
real_step = ClusterFullTreeHierEnv.step
def fake_step(self, action):
    for i in hid:                                      # pretend the view of them opened up
        self._detector._u[i] = 0.0
        self.oranges[i]["true_pos"] = (self._camera.c + self._camera.forward * (1.0 + 0.05 * i)
                                       + self._camera.right * (0.12 * (i % 5) - 0.24)).astype(np.float32)
    self._foliage = None
    self._wood = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))
    self.oranges[int(action)]["missed"] = True
    return (np.zeros(20 * PEnv.HL_FEATURES + 9, np.float32), 0.0, True, False,
            {"outcome": "plan_fail", "action_mask": np.zeros(20, bool)})
ClusterFullTreeHierEnv.step = fake_step
a = s._known_fruit()[0]
obs, r, term, trunc, info = s.step(a)
ClusterFullTreeHierEnv.step = real_step
show(f"after the option the env looks again: fruit map {len(known)} -> {info['known']}",
     info["known"] > len(known))
show("the mask and the observation returned are the REFRESHED ones (newly detected fruit appear)",
     info["action_mask"].shape == (s.N_MAX_FRUIT + int(s.LEAVE_ACTION),) and obs.shape == (20 * s.HL_FEATURES + 9,) and np.any(obs != 0.0)
     and np.array_equal(info["action_mask"], s.action_masks()))
show("'terminated' is recomputed after the look (the parent said True; fruit are selectable now)",
     term == (not s.action_masks().any()) and (info["action_mask"].any() == (not term)))
show("the missed fruit is given up (resolved) and not selectable",
     s.oranges[a]["resolved"] and not info["action_mask"][a])
show("info reports known / contacts / misses / undetected reachable",
     all(k in info for k in ("known", "contacts", "carry_contacts", "misses", "undetected_reachable")))

# ── 8. Gazebo side ──
import inspect
src = inspect.getsource(PEnv._spawn_orange)
show("fruit are spawned visual-only in this env (no collision element)",
     "<visual" in src and "<collision" not in src)
camq = vm.GlobalCamera()
qx, qy, qz, qw = ClusterFullTreeEnv._quat_from_axes(camq.forward, -camq.right, -camq.down)
x_axis = np.array([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qz * qw), 2 * (qx * qz - qy * qw)])
show("camera marker: the box's x axis (and its blue stick) points along the viewing direction",
     np.allclose(x_axis, camq.forward, atol=1e-6))
print("\nALL CHECKS PASSED")
