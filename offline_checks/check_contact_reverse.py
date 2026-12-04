#!/usr/bin/env python3
"""check_contact_reverse.py -- R120 / revision 6-R124 (user 2026-11-29: "Reverse out, then map"), CAMERA env.
After a FIRM contact on the approach the arm is reversed along its executed path to the attempt's start
BEFORE the touched object enters the planner's map (before: it entered with the arm against it, so every
next plan failed, "start state in collision"). Time charged = motion up to the FIRST contact + the same back.
  1. first-contact time: the first re-sampled configuration at which the object is touched (exact on a
     path whose contact point is known), not the path's end;
  2. order: reverse first, THEN the object is mapped (hidden fruit, unseen wood, detected fruit Q20,
     grasp envelope); the reverse is never scored for contacts;
  3. time: exec_s = 2 x first-contact time; a grasp-envelope contact stops at the end of the straight-in;
  4. REVERSE_AFTER_CONTACT False = the old behaviour (full traj_s, no reverse);
  5. offline (stub node) nothing moves; the full-knowledge modules are untouched (check_hidden_wood_backed).
Real code, MoveIt/Gazebo stubbed."""
import os
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np
from rclpy.node import Node
from orange_rl import vision_model as vm
import orange_rl.cluster_orange_approach_env as base
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PEnv

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


base.time.sleep = lambda s: None
R = PEnv.ORANGE_RADIUS
C = PEnv.CONTACT_CLEARANCE
q0 = np.array(ClusterFullTreeEnv.DEPOSIT_JOINTS, float)
q1 = q0 + np.array([0.9, 0.2, -0.3, 0.1, 0.0, 0.0])
N = 11
PATH = [(q0 + (q1 - q0) * k / (N - 1)).tolist() for k in range(N)]       # 11 waypoints
PATH_T = list(np.linspace(0.0, 3.0, N))                                    # 3 s
FAR = np.array([-0.6, 0.9, 0.9])


class FakeNode(Node):            # passes the "real simulator" test without ROS
    def __init__(self):
        pass

    def get_logger(self):
        return types.SimpleNamespace(info=lambda s: None, warn=lambda s: None, error=lambda s: None)


events = []


def env(fruit, wood=None, online=True):
    m = object.__new__(PEnv)
    m._node = object.__new__(FakeNode) if online else types.SimpleNamespace(
        get_logger=lambda: types.SimpleNamespace(info=lambda s: None, warn=lambda s: None, error=lambda s: None))
    m.N_POSES, m.use_ik_mask, m.TWO_STAGE, m.GRIPPER_ENVELOPE = 12, False, False, False
    m._scene_version, m._access_key, m._mask_config = 0, None, None
    m._update_planning_scene = lambda: events.append("map")
    m._spawn_stat = lambda k, n=1: None
    m.oranges = [dict(name=f"orange_{k}", picked=False, true_pos=np.asarray(t, np.float32),
                      pos=np.asarray(t if r is None else r, np.float32), unknown=r is None, missed=False, stem=0.01)
                 for k, (t, r) in enumerate(fruit)]
    if wood:
        m._wood = (np.array([w[0] for w in wood], float), np.array([w[1] for w in wood], float),
                   np.array([w[2] for w in wood], float))
        m._wseg = vm.wood_segments(m._wood, [f"feeder_{k}" for k in range(len(wood))], [2] * len(wood))
        m._wseg["known"] = np.zeros(len(m._wseg["r"]), bool)
    else:
        m._wood, m._wseg = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)), None
    m.percept = dict(contacts=0, carry_contacts=0, wood_contacts=0, carry_wood_contacts=0, wood_touch_discovered=0,
                     known_wood_proxy_hits=0, wood_contact_log=[], wood_known=0, backed_contacts=0, contact_log=[],
                     brushes=0, contacts_detected=0, brushes_detected=0, carry_contacts_detected=0, misses=0,
                     touch_discovered=0, detected=1, grasp_contacts=0)
    m._touch_err = np.zeros((len(fruit), 3), np.float32)
    m.target_idx, m.orange_position = 0, np.asarray(fruit[0][0], np.float32)

    def retrace(path, times, partial):
        events.append(("reverse", len(path), round(float(times[-1]), 6), partial))
        return True, float(times[-1]), True
    m._retrace_once = retrace
    return m


def fake_exec(self, pose):
    self._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, error_code=1, path=PATH, path_t=PATH_T)
    return True, False


ClusterFullTreeEnv._execute_approach = fake_exec
# a hidden fruit beside the arm at waypoint 6 (t = 1.8 s), 4 cm inside the proxy (firm: stem 1 cm)
arm6 = vm.ur5e_skeleton(np.asarray(PATH[6]))[5]
side = np.cross(arm6 - vm.ur5e_skeleton(np.asarray(PATH[5]))[5], [0, 0, 1.0]); side /= np.linalg.norm(side)
hid = arm6 + side * (C - 0.04)
# an independent depth profile along the executed path (fine re-sampling, the env's own depth rule)
def profile(c, steps=400):
    qs = [(q0 + (q1 - q0) * j / steps).tolist() for j in range(steps + 1)]
    ts = np.linspace(0.0, 3.0, steps + 1)
    m_ = env([(FAR, FAR)])
    return ts, np.array([float(m_._fruit_depths([q, q], [c])[0][0]) for q in qs])
ts, dp = profile(hid)
t_touch_ref = ts[np.argmax(dp > 0)]
stem_mid = 0.5 * (dp[dp > 0].min() + dp.max())       # a stem the depth crosses mid-path
t_firm_ref = ts[np.argmax(dp > stem_mid)]
# the env scans every <= 0.025 rad: here ceil(0.09 / 0.025) = 4 configurations per 0.3 s waypoint step
STEP_T = 0.3 / int(np.ceil(np.max(np.abs(q1 - q0)) / (N - 1) / 0.025))
m = env([(FAR, FAR), (hid, None)])
m.oranges[1]["stem"] = float(stem_mid)
events.clear()
ok, coll = m._execute_approach(None)
ex = m._last_exec
lg = m.percept["contact_stop_log"][0]
show(f"(a) free-hanging fruit, stem {100 * stem_mid:.1f} cm: first touch {lg['t_first_touch']:.3f} s, the stop where the depth "
     f"first exceeds the stem {lg['t_stop']:.3f} s (independent profile: {t_touch_ref:.3f} / {t_firm_ref:.3f} s), later than the touch",
     (ok, coll) == (False, True) and lg["t_stop"] > lg["t_first_touch"]
     and 0 <= lg["t_first_touch"] - t_touch_ref <= STEP_T + 1e-3 and 0 <= lg["t_stop"] - t_firm_ref <= STEP_T + 1e-3)
show(f"... exec_s = 2 x t_stop = {ex['exec_s']:.3f} s (to the stop + back), not the full 3 s; logged with traj_s 3.0",
     abs(ex["exec_s"] - 2 * lg["t_stop"]) < 1e-9 and lg["traj_s"] == 3.0 and lg["charged_s"] == round(ex["exec_s"], 3))
t_first = lg["t_stop"]
show(f"order: reverse along the whole executed path FIRST, then the fruit is mapped ({events})",
     events and events[0][0] == "reverse" and events[0][1] == N and events[0][3] is False and "map" in events[1:]
     and not m.oranges[1]["unknown"] and m.percept["contact_reverse_ok"] == 1)
show("the reverse is not scored for contacts (one contact counted)", m.percept["contacts"] == 1)
# (b) backed fruit: the same fruit, wood just behind it along the push at the stop region -> firm earlier
k_mid = int(np.argmax(dp > 0)) + 5
q_mid = (q0 + (q1 - q0) * k_mid / 400).tolist()
_, near_mid = env([(FAR, FAR)])._fruit_depths([q_mid, q_mid], [hid])
u_push = (hid - near_mid[0]) / np.linalg.norm(hid - near_mid[0])
perp = np.cross(u_push, [0, 0, 1.0]); perp /= np.linalg.norm(perp)
gap = 0.002
wmid = hid + u_push * (R + 0.01 + gap)
m = env([(FAR, FAR), (hid, None)], wood=[(wmid - perp * 0.1, wmid + perp * 0.1, 0.01)])
m._wseg["known"][:] = True                                 # known wood: only the fruit contact counts
m.oranges[1]["stem"] = float(stem_mid)
events.clear()
ok, coll = m._execute_approach(None)
lgb = m.percept["contact_stop_log"][0]
show(f"(b) backed fruit (wood {1000 * gap:.0f} mm behind): stops where the depth exceeds the backing gap, t_stop {lgb['t_stop']:.3f} s, "
     f"before the free-hanging stem crossing ({t_firm_ref:.3f} s), not before the first touch",
     (ok, coll) == (False, True) and lgb["t_first_touch"] <= lgb["t_stop"] < t_firm_ref)
# (c) a brush that never exceeds the stem: no stop, no reverse
m = env([(FAR, FAR), (hid, None)])
m.oranges[1]["stem"] = float(dp.max() + 0.005)
events.clear()
ok, coll = m._execute_approach(None)
show("(c) a brush that never exceeds the stem: no contact, no stop, no reverse (the attempt goes on)",
     (ok, coll) == (True, False) and not any(isinstance(e, tuple) for e in events)
     and not m.percept.get("contact_stop_log") and m.percept["brushes"] == 1)
# unseen wood
lat = (arm6 + side * 0.04 - [0, 0, 0.05], arm6 + side * 0.04 + [0, 0, 0.05], 0.01)
m = env([(FAR, FAR)], wood=[lat])
events.clear()
ok, coll = m._execute_approach(None)
show(f"unseen wood (rigid): stops at the FIRST touch, reverse first, then mapped; exec_s = 2 x {m._last_exec['contact_t']:.3f} s",
     (ok, coll) == (False, True) and events[0][0] == "reverse" and "map" in events[1:] and m._wseg["known"].any()
     and abs(m._last_exec["exec_s"] - 2 * m._last_exec["contact_t"]) < 1e-9 and m._last_exec["contact_t"] < 3.0)
# (d) the EARLIEST firm contact wins: a fruit firm early, unseen wood touched only later -> stop at the fruit,
#     the wood is NOT mapped; (e) contacts after the stop never happen: a brush later on the path is not counted
m_ = env([(FAR, FAR)])
late_q = np.asarray(PATH[9]); late_arm = vm.ur5e_skeleton(late_q)[5]
side9 = np.cross(late_arm - vm.ur5e_skeleton(np.asarray(PATH[8]))[5], [0, 0, 1.0]); side9 /= np.linalg.norm(side9)
late_wood = (late_arm + side9 * 0.04 - [0, 0, 0.05], late_arm + side9 * 0.04 + [0, 0, 0.05], 0.01)
m = env([(FAR, FAR), (hid, None)], wood=[late_wood])
m.oranges[1]["stem"] = float(stem_mid)
t_w = m._first_time(PATH, PATH_T, lambda q: bool((m._wood_hits([q, q]) > 0).any()))
events.clear()
ok, coll = m._execute_approach(None)
lgd = m.percept["contact_stop_log"][0]
show(f"(d) fruit firm at {lgd['t_stop']:.3f} s, unseen wood first touched only at {t_w:.3f} s: the stop is the fruit's, the wood "
     f"is NOT mapped and not counted", (ok, coll) == (False, True) and t_w > lgd["t_stop"] and lgd["kind"] == "fruit"
     and not m._wseg["known"].any() and m.percept["wood_contacts"] == 0 and not m.oranges[1]["unknown"])
# a fruit that is only BRUSHED (max depth < its 3 cm stem) and first touched well after the fruit's stop
late_fruit = None
for off in np.linspace(0.03, 0.25, 221):
    for sgn in (1.0, -1.0):
        c = late_arm + sgn * side9 * off
        tsp, dpp = profile(c)
        if 0.002 < dpp.max() < 0.025 and (dpp > 0).any() and tsp[np.argmax(dpp > 0)] > 1.0:
            late_fruit = c
            break
    if late_fruit is not None:
        break
assert late_fruit is not None, "no late-brush position found" 
m = env([(FAR, FAR), (hid, None), (late_fruit, None)])
m.oranges[1]["stem"] = float(stem_mid)
m.oranges[2]["stem"] = 0.03
ok, coll = m._execute_approach(None)
m2 = env([(FAR, FAR), (late_fruit, None)])
m2.oranges[1]["stem"] = 0.03
ok2, coll2 = m2._execute_approach(None)
show("(e) a brush AFTER the stop is not counted (the arm never got there); without the earlier stop it IS a brush",
     (ok, coll) == (False, True) and m.percept["brushes"] == 0 and m.oranges[2].get("brushes", 0) == 0
     and (ok2, coll2) == (True, False) and m2.percept["brushes"] == 1)

# detected fruit (Q20): its true surface on the path, reported 20 cm away
m = env([(FAR, FAR), (hid, hid + 0.20 * side)])
events.clear()
ok, coll = m._execute_approach(None)
show("detected-fruit (Q20) contact: reversed out too, time to the first contact",
     (ok, coll) == (False, True) and events and events[0][0] == "reverse" and m._last_exec["contact_t"] < 3.0)
# grasp envelope: the contact is at the end of the straight-in
from orange_rl.gripper_model import envelope_distance
o, Rt = vm.ur5e_tool0(np.asarray(PATH[-1]))
cT = o + Rt[:, 2] * (PEnv.GRIPPER_LEN + R + PEnv.GRASP_INSET)
from orange_rl.gripper_model import approach_frame
bes = cT + approach_frame(Rt[:, 2])[0] * (2 * R + 0.001)    # beside the target along the envelope's closing axis
STILL = [PATH[-1]] * N                                     # the arm held at the grasp (no path contact)
def fake_exec_still(self, pose):
    self._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, error_code=1, path=STILL, path_t=PATH_T)
    return True, False
ClusterFullTreeEnv._execute_approach = fake_exec_still
m = env([(cT, cT), (bes, None)])
m.GRIPPER_ENVELOPE, m.STANDOFF_DIST = True, 0.0
m.oranges[1]["stem"] = 0.001                               # any finger contact is firm
events.clear()
ok, coll = m._execute_approach(np.concatenate([o, [0, 0, 0, 1.0]]))
ClusterFullTreeEnv._execute_approach = fake_exec
show("grasp-envelope contact: stops at the end of the straight-in (exec_s = 2 x 3 s), reversed, then mapped",
     (ok, coll) == (False, True) and abs(m._last_exec["contact_t"] - 3.0) < 1e-9 and events[0][0] == "reverse")
# the switch
m = env([(FAR, FAR), (hid, None)])
m.REVERSE_AFTER_CONTACT = False
events.clear()
ok, coll = m._execute_approach(None)
show("REVERSE_AFTER_CONTACT False: the old behaviour (full 3 s charged, no reverse)",
     (ok, coll) == (False, True) and m._last_exec["exec_s"] == 3.0 and not any(isinstance(e, tuple) for e in events))
# offline: nothing moves
m = env([(FAR, FAR), (hid, None)], online=False)
events.clear()
ok, coll = m._execute_approach(None)
show("offline (stub node): the time rule applies, nothing is moved",
     (ok, coll) == (False, True) and not any(isinstance(e, tuple) for e in events) and m._last_exec["contact_t"] < 3.0)
show("on by default", PEnv.REVERSE_AFTER_CONTACT is True)
from orange_rl.env_revision import ENV_REVISION, FULL_KNOWLEDGE_SAME_AS, POLICIES_VALID_FROM
show(f"revision {ENV_REVISION}; full-knowledge-identical {FULL_KNOWLEDGE_SAME_AS}; policies evaluable from {POLICIES_VALID_FROM}",
     ((ENV_REVISION == "6-R124" and FULL_KNOWLEDGE_SAME_AS == ()) or (ENV_REVISION == "6-R137" and FULL_KNOWLEDGE_SAME_AS == ("6-R124",)))
     and POLICIES_VALID_FROM == ("6-R88",))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
