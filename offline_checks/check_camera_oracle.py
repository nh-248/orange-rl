#!/usr/bin/env python3
"""check_camera_oracle.py -- N9p, the pose oracle under the CAMERA ([oracle], eval only), 6-R119.
  1. probe_contacts scores a PROBED path against the truth with the env's rules and changes nothing:
     hidden fruit (firm / brush), detected fruit (Q20 depth), unseen wood (N11, firm), known wood (none),
     the straight-in segment, backed fruit (N12).
  2. make_camera_oracle: the cheapest ELIGIBLE pose (no firm contact) is chosen; a cheaper pose with a firm
     contact is skipped; no eligible probe -> the shortest rule (fallback flagged); every decision is
     logged with costs, eligibility, contacts, the shortest rule's and the selector's choice (query only).
  3. the evaluator accepts --pose-rule oracle only with --perception; N9 (full knowledge) is unchanged.
MoveIt stubbed (as check_q20_detected_contacts.py)."""
import os
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'offline_checks'))
import numpy as np
import torch
from orange_rl import vision_model as vm
from orange_rl import pose_rules as pr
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
PATH = [q0.tolist(), q1.tolist()]
tip_mid = vm.ur5e_skeleton((q0 + q1) / 2)[5]      # on the arm behind the gripper (the proxy part)
side = np.cross(tip_mid - vm.ur5e_skeleton(q0)[5], [0, 0, 1.0]); side /= np.linalg.norm(side)
FAR = np.array([-0.6, 0.9, 0.9])


def at_clear(target):
    lo, hi = 0.0, 0.5
    for _ in range(60):
        s = (lo + hi) / 2
        lo, hi = (s, hi) if vm.arm_scan(PATH, [tip_mid + s * side])['d_arm'][0] < target else (lo, s)
    return tip_mid + (lo + hi) / 2 * side


def env(fruit, wood=None, wood_known=False):
    m = object.__new__(PEnv)
    m._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        info=lambda s: None, warn=lambda s: None, error=lambda s: None))
    m.N_POSES, m.use_ik_mask, m.TWO_STAGE, m.GRIPPER_ENVELOPE = 12, False, False, False
    m._scene_version, m._access_key, m._mask_config = 0, None, None
    m._update_planning_scene = lambda: None
    m.oranges = [dict(name=f"orange_{k}", picked=False, true_pos=np.asarray(t, np.float32),
                      pos=np.asarray(t if r is None else r, np.float32), unknown=r is None, missed=False, stem=0.03)
                 for k, (t, r) in enumerate(fruit)]
    if wood:
        m._wood = (np.array([w[0] for w in wood], float), np.array([w[1] for w in wood], float),
                   np.array([w[2] for w in wood], float))
        m._wseg = vm.wood_segments(m._wood, [f"feeder_{k}" for k in range(len(wood))], [2] * len(wood))
        m._wseg["known"] = np.full(len(m._wseg["r"]), wood_known)
    else:
        m._wood, m._wseg = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)), None
    m.percept = dict(contacts=0, brushes=0, backed_contacts=0, contact_log=[], wood_contacts=0)
    m.target_idx, m.orange_position = 0, np.asarray(fruit[0][0], np.float32)
    return m


# 1. probe_contacts
deep, shallow = at_clear(C - 0.04), at_clear(C - 0.01)
m = env([(FAR, FAR), (deep, None), (shallow, None)])
before = (dict(m.percept), [dict(o) for o in m.oranges])
pc = m.probe_contacts(PATH, None, None)
show("hidden fruit 4 cm into the path (> stem 3 cm) -> firm; 1 cm -> brush",
     [r[2] for r in pc["firm"]] == [1] and [r[2] for r in pc["brush"]] == [2] and pc["firm"][0][0] == "path")
show("probe_contacts changes nothing (counters, logs, fruit)",
     m.percept == before[0] and all(o.get("brushes") is None and o.get("unknown") == b.get("unknown")
                                    for o, b in zip(m.oranges, before[1])))
m = env([(FAR, FAR), (deep, None)])
pc = m.probe_contacts(None, PATH, None)
show("the straight-in segment is scored too (as the executed attempt, 6-R119)", [r[2] for r in pc["firm"]] == [1])
m = env([(FAR, FAR), (shallow, shallow + 0.2 * side)])
pc = m.probe_contacts(PATH, None, None)
show("detected fruit reported 20 cm away, truly 1 cm into the path -> Q20 brush (error part 1 cm)",
     [r[1] for r in pc["brush"]] == ["detected_fruit"] and not pc["firm"])
lat = (tip_mid - [0, 0, 0.05], tip_mid + [0, 0, 0.05], 0.01)
m = env([(FAR, FAR)], wood=[lat], wood_known=False)
pc = m.probe_contacts(PATH, None, None)
show("unseen wood on the path -> firm (N11)", pc["firm"] and all(r[1] == "unseen_wood" for r in pc["firm"]))
m = env([(FAR, FAR)], wood=[lat], wood_known=True)
show("known wood -> no contact (the planner plans around it)", not m.probe_contacts(PATH, None, None)["firm"])
near = vm.arm_scan(PATH, [shallow])['near_arm']; u = (shallow - near[0]) / np.linalg.norm(shallow - near[0])
perp = np.cross(u, [0, 0, 1.0]); perp /= np.linalg.norm(perp)
mid = shallow + u * (R + 0.01 + 0.004)
m = env([(FAR, FAR), (shallow, None)], wood=[(mid - perp * 0.1, mid + perp * 0.1, 0.01)], wood_known=True)
pc = m.probe_contacts(PATH, None, None)
show("1 cm push with wood 4 mm behind -> backed -> firm (N12), kind marked _backed",
     [r[1] for r in pc["firm"]] == ["hidden_fruit_backed"])

# probe == executed: the same scene, the probe's firm set vs what the executed attempt does
def fake_exec(self, pose):
    self._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, error_code=1, path=PATH)
    self._last_cart_path = None
    return True, False
ClusterFullTreeEnv._execute_approach = fake_exec
agree = 0
cases = [[(FAR, FAR), (deep, None)], [(FAR, FAR), (shallow, None)], [(FAR, FAR), (shallow, shallow + 0.2 * side)],
         [(FAR, FAR), (at_clear(C - 0.04), at_clear(C - 0.04) + 0.2 * side)], [(FAR, FAR)]]
for cs in cases:
    for wd in (None, [lat]):
        m = env(cs, wood=wd, wood_known=False)
        pcx = m.probe_contacts(PATH, None, None)
        m2 = env(cs, wood=wd, wood_known=False)
        ok, coll = m2._execute_approach(None)
        agree += (bool(pcx["firm"]) == (coll is True))
show(f"probe == executed attempt on {2 * len(cases)} scenes (firm contact <-> the attempt ends as a contact): {agree} agree",
     agree == 2 * len(cases))

# 2. the oracle's choice
class Q(torch.nn.Module):
    def forward(self, x):
        return torch.arange(13, dtype=torch.float32).unsqueeze(0).repeat(x.shape[0], 1)   # prefers high indices
m = env([(FAR, FAR), (deep, None)])
m._ll_model = types.SimpleNamespace(q_net=Q(), device="cpu")
m._get_candidate_pose = lambda i: np.array([0.4, 0.1 * i, 0.8, 0, 0, 0, 1.0])
m._joint_positions = q0.tolist()
costs = {2: 3.0, 5: 1.0, 7: 2.0}
paths = {2: [q0.tolist(), q0.tolist()], 5: PATH, 7: [q0.tolist(), q0.tolist()]}     # pose 5 sweeps the hidden fruit
pr.plan_only_probe = lambda u, i: (costs[i], 0.5, costs[i] - 0.5, True, paths[i], q0.tolist())
pr.straight_in_path = lambda u, i, q: None
pr.goal_distance = lambda u, i: {2: 0.1, 5: 0.5, 7: 0.3}[i]
act, info = pr.make_camera_oracle(m)
mask = np.zeros(13, bool); mask[[2, 5, 7]] = True
a = act(np.zeros(28, np.float32), mask)
d = info["decisions"][0]
show("the cheapest pose (5) sweeps a hidden fruit -> not eligible; the cheapest ELIGIBLE (7) is chosen",
     a == 7 and d["eligible"] == [True, False, True] and d["oracle"] == 7 and not d["fallback"])
show("the decision log holds costs, contacts, the shortest rule's choice (2) and the selector's (7, query only)",
     d["cost_s"] == [3.0, 1.0, 2.0] and d["shortest"] == 2 and d["selector"] == 7 and d["firm"][1]
     and d["legal"] == [2, 5, 7] and m.percept["contacts"] == 0)
paths = {2: PATH, 5: PATH, 7: PATH}
a = act(np.zeros(28, np.float32), mask)
show("no eligible probe -> the shortest rule's pose, flagged as a fallback",
     a == 2 and info["decisions"][1]["fallback"])
mask0 = np.zeros(13, bool); mask0[12] = True
show("no legal pose -> skip", act(np.zeros(28, np.float32), mask0) == 12)
try:
    pr.make_camera_oracle(types.SimpleNamespace(unwrapped=object()))
    refused = False
except SystemExit:
    refused = True
show("make_camera_oracle refuses an env without the camera's contact model", refused)

# 3. evaluator wiring
src = open(os.path.join(REPO, 'orange_rl/run_hier_eval_only.py')).read()
show("run_hier_eval_only: --pose-rule oracle only with --perception; records carry oracle_decisions",
     "if POSE_RULE == 'oracle' and not PERCEPTION:" in src and "rec['oracle_decisions']" in src
     and "make_camera_oracle(env)" in src)
show("N9's full-knowledge oracle and the other rules are untouched (ORACLE_RULES, POSE_RULES)",
     pr.POSE_RULES == ('learned', 'random', 'shortest', 'fixed') and pr.ORACLE_RULES == ('oracle',))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
