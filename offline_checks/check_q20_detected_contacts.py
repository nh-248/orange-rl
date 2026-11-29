#!/usr/bin/env python3
"""check_q20_detected_contacts.py -- Q20 (user, 2026-11-15): the severity rule also applies to
DETECTED fruit at their TRUE positions; depth = only the part the camera's position error causes.
Real perception-env code, MoveIt/Gazebo stubbed (as check_touch_discovery.py)."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import types
import numpy as np
from orange_rl import vision_model as vm
import orange_rl.cluster_orange_approach_env as base
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PEnv
from orange_rl.gripper_model import envelope_distance

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


base.time.sleep = lambda s: None
P = lambda v: np.asarray(v, dtype=np.float32)
q_start = np.array(ClusterFullTreeEnv.DEPOSIT_JOINTS, float)
q_goal = q_start + np.array([0.9, 0.2, -0.3, 0.1, 0.0, 0.0])
PATH = [q_start.tolist(), q_goal.tolist()]
tip_mid = vm.ur5e_skeleton((q_start + q_goal) / 2)[-1]
tip_end = vm.ur5e_skeleton(q_goal)[-1]
C = PEnv.CONTACT_CLEARANCE
STEM = PEnv.FIRM_DEPTH_DEFAULT
FAR = np.array([-0.6, 0.9, 0.9])


def at_clearance(dist_fn, p0, direction, target):
    """point p0 + s*direction (s >= 0) whose dist_fn equals target (bisection)"""
    lo, hi = 0.0, 0.5
    for _ in range(60):
        s = (lo + hi) / 2
        (lo, hi) = (s, hi) if dist_fn(p0 + s * direction) < target else (lo, s)
    return p0 + (lo + hi) / 2 * direction


def path_d(p):
    return float(vm.path_min_dist(PATH, [p])[0])


def env(fruit):
    """fruit: list of (true_pos, reported_pos or None = undetected); fruit 0 is the target."""
    m = object.__new__(PEnv)
    m._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        info=lambda s: None, warn=lambda s: None, error=lambda s: None))
    m.N_POSES, m.use_ik_mask, m.TWO_STAGE = 12, False, False
    m._scene_version, m._access_key, m._mask_config = 0, None, None
    m._update_planning_scene = lambda: None
    m.oranges = []
    for k, (t, r) in enumerate(fruit):
        o = dict(name=f"orange_{k}", picked=False, resolved=False, reachable_from_home=True,
                 true_pos=P(t), pos=P(t if r is None else r), unknown=r is None,
                 seen_frac=0.0 if r is None else 1.0, missed=False)
        m.oranges.append(o)
    m.percept = dict(looks=0, detected=sum(1 for o in m.oranges if not o["unknown"]), detected_at_start=0,
                     contacts=0, carry_contacts=0, misses=0, touch_discovered=0, brushes=0,
                     contacts_detected=0, brushes_detected=0, carry_contacts_detected=0, leaves=0)
    m._touch_err = np.zeros((len(fruit), 3), np.float32)
    m.target_idx, m.orange_position = 0, P(fruit[0][0])
    m.GRIPPER_ENVELOPE = False          # path checks first; the envelope is tested on its own below
    return m


def fake_exec(self, pose):
    self._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, error_code=1, path=PATH)
    return True, False


ClusterFullTreeEnv._execute_approach = fake_exec
target = tip_end + np.array([0, 0.10, 0])
side = np.cross(tip_mid - vm.ur5e_skeleton(q_start)[-1], [0, 0, 1.0]); side /= np.linalg.norm(side)

show("Q20 is ON by default", PEnv.DETECTED_CONTACTS is True)

# 1. a detected fruit ON the path, reported exactly at its true position -> the planner knew it -> no contact
m = env([(target, target), (tip_mid, tip_mid)])
ok, coll = m._execute_approach(None)
show("a perfectly detected fruit on the path: no contact, no brush (depth = error part only)",
     (ok, coll) == (True, False) and m.percept["contacts"] == 0 and m.percept["brushes"] == 0)

# 2. detected fruit truly on the path but reported 20 cm to the side -> firm contact
m = env([(target, target), (tip_mid, tip_mid + 0.20 * side)])
ok, coll = m._execute_approach(None)
o1 = m.oranges[1]
show("detected fruit truly on the path, reported 20 cm away: FIRM contact, attempt fails, time charged",
     (ok, coll) == (False, True) and m.percept["contacts"] == 1 and m.percept["contacts_detected"] == 1
     and abs(m._last_exec["exec_s"] - 2 * m._last_exec["contact_t"]) < 1e-9 and 0 < m._last_exec["contact_t"] <= 3.0 and m._last_contact == [1])
show("... it stays known at its camera estimate (no touch discovery, estimate unchanged)",
     not o1["unknown"] and not o1.get("touch_discovered") and np.allclose(o1["pos"], tip_mid + 0.20 * side, atol=1e-6)
     and m.percept["touch_discovered"] == 0)

# 3. a brush: true surface reached by less than the stem, reported position clear
p_brush = at_clearance(path_d, tip_mid, side, C - 0.5 * STEM)
m = env([(target, target), (p_brush, p_brush + 0.20 * side)])
ok, coll = m._execute_approach(None)
show(f"depth {100 * 0.5 * STEM:.1f} cm <= stem {100 * STEM:.0f} cm: BRUSH, counted, the attempt goes on",
     (ok, coll) == (True, False) and m.percept["brushes"] == 1 and m.percept["brushes_detected"] == 1
     and m.percept["contacts"] == 0 and m.oranges[1]["brushes"] == 1
     and abs(m.oranges[1]["brush_max"] - 0.5 * STEM) < 1e-3)

# 4. only the error part counts: reported 1 cm closer to the path than the truth -> no contact
p_true = at_clearance(path_d, tip_mid, side, C - 0.5 * STEM)
p_rep = at_clearance(path_d, tip_mid, side, C - 1.5 * STEM)
m = env([(target, target), (p_true, p_rep)])
ok, coll = m._execute_approach(None)
show("true fruit FURTHER from the arm than its estimate: no contact (the planner allowed for more)",
     (ok, coll) == (True, False) and m.percept["brushes"] == 0 and m.percept["contacts"] == 0)

# 5. the target is never its own contact
m = env([(tip_mid, tip_mid + 0.20 * side)])
ok, coll = m._execute_approach(None)
show("the target itself is excluded", m.percept["contacts"] == 0 and m.percept["brushes"] == 0)

# 6. switch off -> previous behaviour
m = env([(target, target), (tip_mid, tip_mid + 0.20 * side)])
m.DETECTED_CONTACTS = False
ok, coll = m._execute_approach(None)
show("DETECTED_CONTACTS False: detected fruit never count (previous behaviour)",
     (ok, coll) == (True, False) and m.percept["contacts"] == 0)

# 7. undetected fruit: unchanged rule (contact + touch discovery)
m = env([(target, target), (tip_mid, None)])
ok, coll = m._execute_approach(None)
show("undetected fruit on the path: unchanged (firm contact, discovered by touch, not counted as detected)",
     (ok, coll) == (False, True) and m.percept["touch_discovered"] == 1 and m.percept["contacts_detected"] == 0)

# 8. picked fruit never count
m = env([(target, target), (tip_mid, tip_mid + 0.20 * side)])
m.oranges[1]["picked"] = True
ok, coll = m._execute_approach(None)
show("picked fruit are excluded", m.percept["contacts"] == 0)

# 9. the grasp envelope against a detected neighbour
m = env([(target, target)])
T = np.asarray(target, float); approach = np.array([0.0, 1.0, 0.0]); pose = (T - 0.1 * approach).tolist() + [0, 0, 0, 1]
R = m.ORANGE_RADIUS
kw = dict(tip_offset=R + m.GRASP_INSET, length=m.GRIPPER_LEN, standoff=0.0)
env_d = lambda p: float(envelope_distance(T, approach, [p], R, **kw)[0])
lat = np.array([1.0, 0.0, 0.0])
p_firm = at_clearance(env_d, T + 0.04 * lat, lat, R - 1.5 * STEM)   # outward from the finger (distance 0 there)
m.oranges.append(dict(name="orange_1", picked=False, resolved=False, reachable_from_home=True,
                      true_pos=P(p_firm), pos=P(p_firm + 0.25 * lat), unknown=False, seen_frac=1.0, missed=False))
m._touch_err = np.zeros((2, 3), np.float32)
firm, brush = m._classify_envelope_detected(pose, m._detected_fruit(exclude=0))
show(f"grasp envelope: detected neighbour truly {100 * 1.5 * STEM:.0f} cm inside the envelope, reported clear -> firm",
     firm == [1] and brush == [])
m.oranges[1]["pos"] = P(p_firm)
firm, brush = m._classify_envelope_detected(pose, m._detected_fruit(exclude=0))
show("... reported exactly where it is: no contact", firm == [] and brush == [])

# 10. the counters reach the option log / evaluation
m = env([(target, target)])
info = m._percept_info({})
show("percept info carries contacts_detected / brushes_detected / carry_contacts_detected",
     all(k in info for k in ("contacts_detected", "brushes_detected", "carry_contacts_detected")))

print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
