#!/usr/bin/env python3
"""check_step_away.py -- the stuck-arm fix (R134 / R135, user decision 2026-12-03, at gate 1), CAMERA env.
After the planner's fruit map changes (a touch, a look, the first look), if it puts the CURRENT state in
collision with MAPPED FRUIT, tool0 makes one short straight step directly away from them (STEP_AWAY_DISTS),
those fruit exempt only along that step; the end state must be fully valid; nothing moves unless the whole
step passes. Wood / non-fruit objects are never exempt.

Reproduces tree 9006 (cam_rules_d, random, 6-R124): the arm's recorded stuck joint state (park_moves of
that tree), a hidden fruit hanging against the gripper box (the earlier 1.5 cm brush), mapped by touch at
true position + a touch error towards the gripper. MoveIt is replaced by a geometric stand-in with the SAME
geometry the planner uses for the gripper (the 0.090 x 0.071 x 0.144 m box on tool0, vision_model.ur5e_tool0,
checked against the URDF chain) and the mapped fruit spheres (ORANGE_RADIUS + FRUIT_MARGIN). A plan is
refused when its start state is in collision, as MoveIt did 82 times on that tree.
  1. without the fix: the state is in collision, every plan (escape to park) is refused -> stuck (as 9006);
  2. with the fix: one step, end state valid, the move to park is then accepted; distance, direction, time;
  3. a deeper overlap needs a longer step (the next distance), within the cap;
  4. a known (earlier) fruit where the step would go: no distance passes -> nothing moves, step_away_failed,
     planning time charged; the arm stays as before;
  5. not this case -> untouched: collision with WOOD (never exempt); a state that is not in collision; the
     flag off; the offline stub node. A fruit mapped EARLIER (camera estimate) in contact IS stepped from;
  6. time goes to the attempt (_last_exec) or, after a carry, to the deposit (_last_deposit);
  7. _state_contacts reads MoveIt's GetStateValidity response (valid + contacts) correctly;
  8. after a LOOK (tree 9054's case: a detected fruit mapped at the camera estimate overlapping the arm, the
     true fruit clear): the same step, counted 'detected', its time charged to that transition (dt, ep_time,
     discount, average-reward time cost); a look that maps nothing new checks nothing;
  9. the first look's step is charged to the first decision (also a LEAVE);
 10. a step needing a large joint motion (near the singular HOME pose) is rejected (STEP_AWAY_MAX_JOINT);
 11. wood mapped by touch that leaves the arm in collision is counted (step_away_other), never stepped from.
Real env code; MoveIt / Gazebo stubbed."""
import os
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np
from rclpy.node import Node
from orange_rl import vision_model as vm
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PEnv

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


R_FRUIT = PEnv.ORANGE_RADIUS
R_MAP = PEnv.ORANGE_RADIUS + PEnv.FRUIT_MARGIN            # the planner's sphere for a known fruit
Q_9006 = np.array([0.05721927434206009, -2.3258888721466064, 2.5411081314086914, -1.6608184576034546,
                   0.4302041828632355, -1.7083871364593506])   # random, tree 9006: the stuck state (park_moves)
PARK = np.array(PEnv.DEPOSIT_JOINTS, float)


class FakeNode(Node):            # passes the "real simulator" test without ROS
    def __init__(self):
        pass

    def get_logger(self):
        return types.SimpleNamespace(info=lambda s: None, warn=lambda s: None, error=lambda s: None)


# ── geometric MoveIt stand-in ──
def contacts_at(m, q):
    """(valid, [(body_1, body_2, point)]): the gripper box against every mapped fruit and the wood spheres."""
    o, R = vm.ur5e_tool0(np.asarray(q, float))
    out = []
    objs = [(f"col_{f['name']}", np.asarray(f["pos"], float), R_MAP) for f in m.oranges
            if not f["picked"] and not f.get("unknown")] + list(m._fake_wood)
    for name, c, r in objs:
        p, d = vm._box_closest(c[None], o, R)
        if d[0] < r:
            out.append((name, "gripper", p[0]))
    return not out, out


def ik_line(q0, x_goal, R_goal, step=0.01):
    """Joint waypoints for a straight tool0 line (orientation held), damped least squares per waypoint."""
    o0, _ = vm.ur5e_tool0(q0)
    n = max(1, int(np.ceil(np.linalg.norm(x_goal - o0) / step)))
    path, q = [np.asarray(q0, float)], np.asarray(q0, float).copy()
    for k in range(1, n + 1):
        x_k = o0 + (x_goal - o0) * k / n
        for _ in range(50):
            o, R = vm.ur5e_tool0(q)
            e_rot = 0.5 * (np.cross(R[:, 0], R_goal[:, 0]) + np.cross(R[:, 1], R_goal[:, 1]) + np.cross(R[:, 2], R_goal[:, 2]))
            e = np.concatenate([x_k - o, e_rot])
            if np.linalg.norm(e) < 1e-7:
                break
            J = np.zeros((6, 6))
            for j in range(6):
                dq = np.zeros(6); dq[j] = 1e-6
                o2, R2 = vm.ur5e_tool0(q + dq)
                J[:3, j] = (o2 - o) / 1e-6
                dR = (R2 - R) / 1e-6
                J[3:, j] = 0.5 * (np.cross(R[:, 0], dR[:, 0]) + np.cross(R[:, 1], dR[:, 1]) + np.cross(R[:, 2], dR[:, 2]))
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-8 * np.eye(6), e)
        path.append(q.copy())
    return path


def quat_to_R(qt):
    x, y, z, w = qt
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def env(q, fruit, wood=(), node=True):
    """fruit: list of (true_pos, mapped_pos or None (= hidden), name)."""
    m = object.__new__(PEnv)
    m._node = object.__new__(FakeNode) if node else types.SimpleNamespace(
        get_logger=lambda: types.SimpleNamespace(info=lambda s: None, warn=lambda s: None, error=lambda s: None))
    m._joint_positions = np.asarray(q, float).copy()
    m._scene_version, m._access_key, m._mask_config = 0, None, None
    m.stats = {}
    m._spawn_stat = lambda k, n=1: m.stats.__setitem__(k, m.stats.get(k, 0) + n)
    m._update_planning_scene = lambda: None
    m.oranges = [dict(name=f"orange_{k}", picked=False, true_pos=np.asarray(t, np.float32),
                      pos=np.asarray(t if r is None else r, np.float32), unknown=r is None, missed=False, stem=0.03)
                 for k, (t, r) in enumerate(fruit)]
    m._touch_err = np.zeros((len(fruit), 3), np.float32)
    m._fake_wood = [(f"col_wseg_{k}", np.asarray(c, float), r) for k, (c, r) in enumerate(wood)]
    m.percept = dict(touch_discovered=0, detected=0)
    m._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, exec_s=2.0)
    m._last_deposit = dict(plan_s=0.4, traj_s=2.0, vel=0.6, retreat_s=1.0)
    m.moves = []
    m._state_contacts = lambda qq: contacts_at(m, qq)
    m._state_validity_client = object()        # present (the stand-in answers through _state_contacts)

    def cplan(xyz, quat, vel, avoid_collisions=True):
        assert avoid_collisions is False, "the step is planned without MoveIt's collision check, then checked"
        path = ik_line(m._joint_positions, np.asarray(xyz, float), quat_to_R(quat))
        return "res", 0.05, 0.4 * np.linalg.norm(np.asarray(xyz) - vm.ur5e_tool0(m._joint_positions)[0]) / 0.04, \
            [p.tolist() for p in path]
    m._cartesian_plan = cplan

    def cexec(res, traj_s):
        m.moves.append(traj_s)
        return True
    m._cartesian_execute = cexec
    return m


def run_exec(m):
    """_cartesian_execute moves the arm: the stand-in sets the joints to the step's end."""
    orig = m._cartesian_plan
    last = {}

    def cplan(*a, **k):
        r = orig(*a, **k)
        last["path"] = r[3]
        return r

    def cexec(res, traj_s):
        m.moves.append(traj_s)
        m._joint_positions = np.asarray(last["path"][-1], float)
        return True
    m._cartesian_plan, m._cartesian_execute = cplan, cexec


def plan_to_park_ok(m):
    """MoveIt refuses a plan whose START state is in collision ("Start state appears to be in collision" ->
    path invalid at index 0); here a plan is accepted iff the start state is valid."""
    return contacts_at(m, m._joint_positions)[0]


def against_gripper(q, depth, side=(1.0, 0.0, 0.0), z=0.10):
    """A fruit centre whose sphere of radius R_FRUIT reaches `depth` m into the gripper box's side at height z."""
    o, R = vm.ur5e_tool0(q)
    s = np.asarray(side, float)
    face = np.where(s > 0, vm.GRIPPER_BOX_HI, np.where(s < 0, vm.GRIPPER_BOX_LO, 0.0))
    loc = np.array([face[0] if s[0] else 0.0, face[1] if s[1] else 0.0, z])
    return o + R @ (loc + s * (R_FRUIT - depth))


o9, R9 = vm.ur5e_tool0(Q_9006)
print(f"tree 9006 stuck state: tool0 at {np.round(o9, 3)} m (inside the canopy; park tool0 at "
      f"{np.round(vm.ur5e_tool0(PARK)[0], 3)})")
# the hidden fruit: 1.5 cm into the gripper side (the earlier brush); mapped with a 5 mm touch error towards it
true11 = against_gripper(Q_9006, 0.015)
err = -(R9 @ np.array([1.0, 0, 0])) * 0.005
FRUIT = [(true11 + R9 @ [0.5, 0, 0], None), (true11, None)]       # fruit 0 far away (unrelated), 1 = "fruit 11"

# 1. without the fix
m = env(Q_9006, FRUIT)
m.STEP_AWAY = False
m._touch_err[1] = err
m._discover_by_touch([1])
v, cs = contacts_at(m, m._joint_positions)
show(f"(1) without the fix: after mapping, the state is in collision ({[(a, b) for a, b, _ in cs]}) and the move to park "
     f"is refused -> the arm is stuck (as tree 9006)", not v and not plan_to_park_ok(m) and not m.stats)

# 2. with the fix
m = env(Q_9006, FRUIT)
run_exec(m)
m._touch_err[1] = err
ex0 = dict(m._last_exec)
m._discover_by_touch([1])
lg = m.percept.get("step_away_log", [{}])[-1]
o_new, R_new = vm.ur5e_tool0(m._joint_positions)
moved = o_new - o9
c_map = np.asarray(m.oranges[1]["pos"], float)
d_before = float(vm._box_closest(c_map[None], o9, R9)[1][0])
d_after = float(vm._box_closest(c_map[None], o_new, R_new)[1][0])
show(f"(2) with the fix: one step of {lg.get('dist')} m (tool0 moved {100 * np.linalg.norm(moved):.1f} cm; the mapped fruit's "
     f"distance to the gripper box {100 * d_before:.2f} -> {100 * d_after:.2f} cm, sphere {100 * R_MAP:.2f} cm, i.e. straight away; "
     f"orientation change {np.degrees(np.arccos(np.clip((np.trace(R9.T @ R_new) - 1) / 2, -1, 1))):.2f} deg); "
     f"the end state is valid and the move to park is now accepted",
     lg.get("ok") is True and m.stats == {"step_away_touch_ok": 1} and plan_to_park_ok(m) and lg["fruit"] == [1]
     and lg["links"] == ["gripper"] and abs(np.linalg.norm(moved) - lg["dist"]) < 2e-3
     and d_after - d_before > 0.95 * lg["dist"] and d_after >= R_MAP
     and np.allclose(R9, R_new, atol=1e-4) and len(m.moves) == 1)
show(f"... time charged to the attempt: plan_s +{m._last_exec['plan_s'] - ex0['plan_s']:.3f} s, "
     f"exec_s +{m._last_exec['exec_s'] - ex0['exec_s']:.3f} s (the step's trajectory); the deposit is untouched",
     abs(m._last_exec["exec_s"] - ex0["exec_s"] - lg["traj_s"]) < 1e-3 and m._last_exec["plan_s"] > ex0["plan_s"]
     and m._last_deposit["retreat_s"] == 1.0)

# 3. a deeper overlap: 3 cm into the box, error 1 cm towards it -> the 2 cm step is not enough
deep = against_gripper(Q_9006, 0.03)
m = env(Q_9006, [(deep + R9 @ [0.5, 0, 0], None), (deep, None)])
run_exec(m)
m._touch_err[1] = -(R9 @ np.array([1.0, 0, 0])) * 0.01
m._discover_by_touch([1])
lg = m.percept["step_away_log"][-1]
inside = float(vm._box_closest(np.asarray(m.oranges[1]["pos"], float)[None], o9, R9)[1][0]) == 0.0
show(f"(3) deeper overlap (mapped centre {'INSIDE' if inside else 'outside'} the gripper box): the step escalates to "
     f"{lg['dist']} m (first that clears; cap {PEnv.STEP_AWAY_DISTS[-1]} m), move to park accepted",
     lg["ok"] is True and lg["dist"] > PEnv.STEP_AWAY_DISTS[0] and plan_to_park_ok(m) and inside)

# 4. a KNOWN fruit (detected earlier) right where the step goes: no distance passes -> nothing moves
c_map = true11 + err
u = PEnv._step_away_dir(Q_9006, c_map, [], True)        # the env's own step direction
blocker = None
for off in np.linspace(0.0, 0.08, 81):                 # a fruit that blocks every step distance (and not the start)
    cand = o9 + u * (PEnv.STEP_AWAY_DISTS[-1] + off)
    mm = env(Q_9006, [(cand, cand), (true11, None)])
    if contacts_at(mm, Q_9006)[0]:
        blocker = cand
        break
m = env(Q_9006, [(blocker, blocker), (true11, None)])
run_exec(m)
m._touch_err[1] = err
ex0 = dict(m._last_exec)
q_before = m._joint_positions.copy()
m._discover_by_touch([1])
lg = m.percept["step_away_log"][-1]
show(f"(4) a known fruit where the step would go: no step passes ({PEnv.STEP_AWAY_DISTS} m) -> nothing moves, "
     f"step_away_failed, only planning time charged (+{m._last_exec['plan_s'] - ex0['plan_s']:.2f} s); the state stays as before",
     lg["ok"] is False and m.stats == {"step_away_touch_failed": 1} and not m.moves
     and np.allclose(q_before, m._joint_positions) and m._last_exec["exec_s"] == ex0["exec_s"]
     and m._last_exec["plan_s"] > ex0["plan_s"])

# 5. not this case
far = true11 + R9 @ [0.5, 0, 0]
m = env(Q_9006, [(far, None)], wood=[(true11, 0.02)])
run_exec(m)
m._discover_by_touch([0])
show("(5a) in collision with WOOD (never exempt), the touched fruit elsewhere: no step, step_away_other, nothing moves",
     m.stats == {"step_away_other": 1} and not m.moves and m.percept["step_away_log"][-1]["ok"] is None)
m = env(Q_9006, [(true11, true11), (far, None)])          # fruit 0 mapped EARLIER is the one in contact
run_exec(m)
m._discover_by_touch([1])
show("(5b) in collision with a fruit mapped EARLIER (a camera estimate), the touched one elsewhere: the step "
     "is made, counted as 'detected'", m.stats == {"step_away_detected_ok": 1} and len(m.moves) == 1
     and plan_to_park_ok(m) and m.percept["step_away_log"][-1]["kind"] == "detected")
m = env(PARK, [(far, None)])
run_exec(m)
m._discover_by_touch([0])
show("(5c) the state is not in collision (the usual case): nothing happens, nothing counted",
     not m.stats and not m.moves and "step_away_log" not in m.percept)
m = env(Q_9006, FRUIT)
run_exec(m)
m.STEP_AWAY = False
m._discover_by_touch([1])
show("(5d) flag off (STEP_AWAY False): the old behaviour (mapped, no step)", not m.stats and not m.moves and not m.oranges[1]["unknown"])
m = env(Q_9006, FRUIT, node=False)
run_exec(m)
m._discover_by_touch([1])
show("(5e) offline stub node: nothing moves", not m.stats and not m.moves and not m.oranges[1]["unknown"])
m = env(Q_9006, FRUIT)
run_exec(m)
del m._joint_positions
m._discover_by_touch([1])
show("(5f) no joint record / no validity service (other offline stubs): nothing happens",
     not m.stats and not m.moves and not m.oranges[1]["unknown"])

# 6. after a carry: the time goes to the deposit
m = env(Q_9006, FRUIT)
run_exec(m)
m._touch_err[1] = err
ex0, dep0 = dict(m._last_exec), dict(m._last_deposit)
m._discover_by_touch([1], charge="deposit")
show(f"(6) touch on the carry: the step's time goes to the deposit (retreat_s +{m._last_deposit['retreat_s'] - dep0['retreat_s']:.3f} s, "
     f"plan_s +{m._last_deposit['plan_s'] - dep0['plan_s']:.3f} s), not to the attempt",
     m.stats == {"step_away_touch_ok": 1} and m._last_exec == ex0 and m._last_deposit["retreat_s"] > dep0["retreat_s"])

# 8. after a LOOK (tree 9054's case: a detected fruit mapped at the camera estimate overlapping the arm)
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as HEnv
est = against_gripper(Q_9006, 0.01)                         # the camera estimate, 1 cm into the gripper box


def look_env(outcome="picked", seen=True):
    m = env(Q_9006, [(est + R9 @ [0.006, 0, 0], None)])     # true fruit 6 mm further out: no overlap on truth
    run_exec(m)
    m._ep_time, m._option_escape_dt = 10.0, 0.0
    m._time_cost = lambda dt: 2.0 * dt
    m._transition_discount = lambda dt: 0.99 ** dt
    m._get_observation = lambda: "obs"
    m.action_masks = lambda: np.ones(3, bool)
    m._hl_cleared = lambda: False
    m._percept_info = lambda info: info
    m._final_look_from_park = lambda info: False
    m.FINAL_LOOK_FROM_PARK = False

    def observe():
        if not seen:
            return False
        m.oranges[0]["unknown"] = False
        m.oranges[0]["pos"] = est.astype(np.float32)
        return True
    m._observe = observe
    return m


HEnv.step = lambda self, a: ("obs", 1.0, False, False, dict(dt=5.0, ep_time=10.0, outcome="picked"))
m = look_env()
contacts_before = None
_, rew, _, _, info = PEnv.step(m, 0)
lg = m.percept["step_away_log"][-1]
sec = 0.05 * (PEnv.STEP_AWAY_DISTS.index(lg["dist"]) + 1) + lg["traj_s"]
show(f"(8) a look maps a detected fruit overlapping the gripper (true position clear): step of {lg['dist']} m, "
     f"'detected'; its {sec:.2f} s go to this transition: dt 5.0 -> {info['dt']:.2f}, ep_time 10 -> {m._ep_time:.2f}, "
     f"reward 1.0 -> {rew:.2f} (average-reward time cost), discount recomputed",
     m.stats == {"step_away_detected_ok": 1} and abs(info["dt"] - 5.0 - sec) < 1e-6 and abs(m._ep_time - 10.0 - sec) < 1e-6
     and abs(rew - (1.0 - 2.0 * sec)) < 1e-6 and abs(info["discount"] - 0.99 ** info["dt"]) < 1e-12
     and abs(m._option_escape_dt - sec) < 1e-6 and plan_to_park_ok(m))
m = look_env(seen=False)
_, rew, _, _, info = PEnv.step(m, 0)
show("(8b) a look that maps nothing new: no validity check, nothing charged", not m.stats and info["dt"] == 5.0 and rew == 1.0)
# 9. the first look (reset): the step's time waits for the first decision; also on LEAVE
m = look_env(seen=False)
m.oranges[0]["unknown"], m.oranges[0]["pos"] = False, est.astype(np.float32)
m._step_away_pending_s = m._step_away(charge="return")
pend = m._step_away_pending_s
_, rew, _, _, info = PEnv.step(m, 0)
show(f"(9) first look: the step ({pend:.2f} s) is charged to the first decision's transition (dt 5.0 -> {info['dt']:.2f})",
     pend > 0 and abs(info["dt"] - 5.0 - pend) < 1e-6 and m._step_away_pending_s == 0.0 and abs(rew - (1.0 - 2 * pend)) < 1e-6)
m = look_env(seen=False)
m._step_away_pending_s = 0.7
HEnv.step = lambda self, a: ("obs", 0.0, True, False, dict(dt=1.0, ep_time=10.0, outcome="leave"))
_, rew, _, _, info = PEnv.step(m, 0)
show("(9b) ... also when the first decision is LEAVE", abs(info["dt"] - 1.7) < 1e-9 and abs(rew + 1.4) < 1e-9
     and m._step_away_pending_s == 0.0)

# 10. the joint guard: at the upright HOME pose (every tree's start; singular) a tool0 step swings the arm
HOME = np.array(PEnv.HOME_JOINTS, float)
oh, Rh = vm.ur5e_tool0(HOME)
res10 = []
for side in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]):
    for z in (0.03, 0.07, 0.11):
        f = against_gripper(HOME, 0.01, side=side, z=z)
        m = env(HOME, [(f, f), (f + Rh @ [0.5, 0, 0], None)])
        run_exec(m)
        m._discover_by_touch([1])
        lg = m.percept["step_away_log"][-1]
        res10.append((lg["max_joint"], lg["ok"], len(m.moves)))
big = [r for r in res10 if r[0] > PEnv.STEP_AWAY_MAX_JOINT and not r[1]]
bad = [r for r in res10 if r[1] and r[0] > PEnv.STEP_AWAY_MAX_JOINT]
show(f"(10) the singular HOME pose, a fruit against each gripper side: {len(big)} of {len(res10)} positions would need a "
     f"joint motion above {PEnv.STEP_AWAY_MAX_JOINT} rad (the IK stand-in diverges at the singularity, so no physical "
     f"size is meaningful) -> rejected, nothing moved; "
     f"{sum(r[1] for r in res10)} stepped with a short arm motion; no executed step exceeds the guard",
     len(big) > 0 and not bad and all(r[2] == 0 for r in big))
m = env(Q_9006, FRUIT)
run_exec(m)
m._touch_err[1] = err
m._discover_by_touch([1])
lg = m.percept["step_away_log"][-1]
show(f"(10b) ... while tree 9006's in-canopy step stays a short arm motion (max joint change {lg['max_joint']} rad)",
     lg["ok"] is True and lg["max_joint"] <= PEnv.STEP_AWAY_MAX_JOINT)

# 11. wood felt by touch (N11) leaves the arm in collision with the new wood: counted only (never exempt)
m = env(Q_9006, [(far, None)], wood=[(true11, 0.02)])
run_exec(m)
m._wseg = dict(known=np.zeros(1, bool))
m._wood_changed = lambda: None
m._discover_wood([0])
show("(11) wood mapped by touch, arm in collision with it: step_away_other counted, nothing moves (wood never exempt)",
     m.stats == {"step_away_other": 1} and not m.moves and m.percept["step_away_log"][-1]["others"])

# 7. the real _state_contacts against a stub of MoveIt's service
pt = types.SimpleNamespace(x=0.1, y=0.2, z=0.3)
resp = types.SimpleNamespace(valid=False, contacts=[types.SimpleNamespace(contact_body_1="col_orange_11",
                                                                          contact_body_2="gripper", position=pt)])
sent = {}


class Fut:
    def result(self):
        return resp


class Client:
    def wait_for_service(self, timeout_sec):
        return True

    def call_async(self, req):
        sent["req"] = req
        return Fut()


import orange_rl.cluster_full_tree_perception_env as pe
pe.rclpy.spin_until_future_complete = lambda node, fut, timeout_sec=None: None
m = object.__new__(PEnv)
m._node, m._state_validity_client = object.__new__(FakeNode), Client()
v, cs = PEnv._state_contacts(m, Q_9006)
r = sent["req"]
show("(7) _state_contacts: request = the joint state with is_diff (attached gripper kept); response -> "
     "(valid, [(body_1, body_2, position)])",
     v is False and cs[0][:2] == ("col_orange_11", "gripper") and np.allclose(cs[0][2], [0.1, 0.2, 0.3])
     and r.robot_state.is_diff and list(r.robot_state.joint_state.position) == [float(x) for x in Q_9006]
     and r.group_name == "ur_manipulator")
Rq = PEnv._quat_from_R(R9)
show("(7b) _quat_from_R round-trips tool0's rotation", np.allclose(quat_to_R(Rq), R9, atol=1e-9))

print("ALL PASS" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
