#!/usr/bin/env python3
"""check_hidden_wood_backed.py -- N11 (hidden wood) + N12 (backed fruit), revision 6-R119, CAMERA env only.

  A. the full-knowledge code path is unchanged: every full-knowledge env module is byte-identical to
     git HEAD~ (the commit before this patch) or to HEAD when run before the commit; every function
     that existed in vision_model.py is unchanged (AST); tree_geometry's old keys are identical.
  B. N11 with ALL wood known reproduces the truth exactly (corridor, woody distance) on real trees;
     with less known, only wood-blocked poses open up; the truth census at reset sees all wood.
  C. N11 contacts: unseen wood on the executed path (stand-off move or straight-in) = FIRM contact,
     time charged, the touched segments become known and decisions are re-checked; known wood is
     never a contact (counted by the proxy check); carry contacts counted, the pick stands.
  D. N11 sensing, scene and Gazebo: looks mark seen segments deterministically; MoveIt gets the known
     segments in one diff; wood spawns without collision only in this env.
  E. N12 (b'): free-hanging / wood behind / gap beyond the push / free neighbour / wood-backed neighbour /
     glancing neighbour (centre line); undetected path, detected (Q20) path and grasp envelope; logged.
  F. revision bumped once to 6-R119; 6-R88 artefacts are refused without --cross-version.
Real code, MoveIt/Gazebo stubbed (as check_q20_detected_contacts.py)."""
import ast
import os
import subprocess
import sys
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'offline_checks'))
import numpy as np
from orange_rl import vision_model as vm
import orange_rl.cluster_orange_approach_env as base
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PEnv, _VisualOnlySpawn
from orange_rl.env_revision import ENV_REVISION
from orange_rl import provenance

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


base.time.sleep = lambda s: None
R = PEnv.ORANGE_RADIUS

# ───────────── A. the full-knowledge path is unchanged ─────────────
def git_show(rev, path):
    r = subprocess.run(['git', '-C', REPO, 'show', f'{rev}:{path}'], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def base_rev():
    """The commit before N11 + N12: the parent of the commit that introduced 6-R119, or HEAD if the
    patch is not committed yet."""
    # the OLDEST commit that changed the string's count = the one that introduced it (a later commit, 6-R124, removed it)
    r = subprocess.run(['git', '-C', REPO, 'log', '--reverse', '--format=%H', '-S', 'ENV_REVISION = "6-R119"', '--',
                        'orange_rl/env_revision.py'], capture_output=True, text=True)
    h = (r.stdout.split() or [''])[0]
    return f'{h}~' if r.returncode == 0 and h else 'HEAD'


REF = base_rev()
FK = ['cluster_orange_approach_env.py', 'cluster_foliage_env.py', 'cluster_full_tree_env.py',
      'cluster_full_tree_seqbias_env.py', 'cluster_full_tree_hier_env.py']
# the 6-R119 claim: at the commit that introduced 6-R119, the full-knowledge modules were byte-identical to the
# 6-R88 base (later revisions, e.g. R124's safety net, change them on purpose and say so)
H119 = REF[:-1] if REF.endswith('~') else None
same = []
for f in FK:
    old = git_show(REF, f'orange_rl/{f}')
    new_ = git_show(H119, f'orange_rl/{f}') if H119 else open(os.path.join(REPO, 'orange_rl', f)).read()
    same.append(old is not None and old == new_)
show(f"6-R119: full-knowledge env modules byte-identical to the 6-R88 base {REF} ({', '.join(FK)})", all(same))

old_vm = git_show(REF, 'orange_rl/vision_model.py')
new_vm = open(os.path.join(REPO, 'orange_rl/vision_model.py')).read()
def funcs(src):
    t = ast.parse(src)
    out = {}
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = ast.dump(n) if isinstance(n, ast.FunctionDef) else None
    return out
fo, fn = funcs(old_vm), funcs(new_vm)
changed = [k for k, v in fo.items() if v is not None and fn.get(k) != v and k != 'tree_geometry']
show(f"vision_model: every pre-existing function unchanged except tree_geometry (additive keys) -> {changed or 'none'}",
     not changed)
# GlobalCamera: the old methods unchanged (new methods only added)
def methods(src, cls):
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.ClassDef) and n.name == cls:
            return {m.name: ast.dump(m) for m in n.body if isinstance(m, ast.FunctionDef)}
    return {}
mo, mn = methods(old_vm, 'GlobalCamera'), methods(new_vm, 'GlobalCamera')
show("vision_model.GlobalCamera: pre-existing methods unchanged", all(mn.get(k) == v for k, v in mo.items()))
old_pr = git_show(REF, 'orange_rl/pose_rules.py')
po, pn = funcs(old_pr or ''), funcs(open(os.path.join(REPO, 'orange_rl/pose_rules.py')).read())
show("pose_rules: every pre-existing function unchanged (the full-knowledge rules and N9's oracle)",
     old_pr is not None and all(pn.get(k) == v for k, v in po.items() if v is not None))
old_gm = git_show(REF, 'orange_rl/gripper_model.py')
go, gn = funcs(old_gm or ''), funcs(open(os.path.join(REPO, 'orange_rl/gripper_model.py')).read())
show("gripper_model: every function unchanged (docstring only)",
     old_gm is not None and go == gn)

from sample_tree_distribution import make_env
trees = []
for sd in (9000, 9001, 9002, 9003, 9004):
    e = make_env(sd); e._spawn_cluster(); trees.append(e)
g_ok = True
for e in trees:
    g = vm.tree_geometry(e)
    exp_p0 = ([p["pos"] - p["axis"] * p["length"] / 2 for p in e.primary_branches]
              + [b["base"] for b in e.branches if "base" in b] + [e.trunk["base"]])
    g_ok &= np.allclose(g["wood"][0], np.array(exp_p0, float)) and len(g["wood_names"]) == len(g["wood"][2])
show("tree_geometry: old keys as before (scaffolds, laterals, trunk order); names / kinds added in the same order", g_ok)


# ───────────── helpers: a perception env on a real offline tree ─────────────
def penv(e, known=None):
    """The offline tree `e` as a perception env with hidden wood; known: None = all, or a bool array."""
    m = e
    m.__class__ = PEnv
    m._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        info=lambda s: None, warn=lambda s: None, error=lambda s: None))
    g = vm.tree_geometry(m)
    m._wood = g["wood"]
    m._wseg = vm.wood_segments(g["wood"], g["wood_names"], g["wood_kind"])
    m._wseg["known"] = np.ones(len(m._wseg["r"]), bool) if known is None else known
    m._scene_version, m._access_key, m._mask_config = 0, None, None
    m.percept = dict(contacts=0, carry_contacts=0, brushes=0, wood_contacts=0, carry_wood_contacts=0,
                     wood_touch_discovered=0, known_wood_proxy_hits=0, wood_contact_log=[], wood_known=0,
                     backed_contacts=0, contact_log=[], touch_discovered=0, detected=0,
                     contacts_detected=0, brushes_detected=0, carry_contacts_detected=0, misses=0)
    for o in m.oranges:
        o.setdefault("true_pos", np.asarray(o["pos"], np.float32).copy())
        o.setdefault("unknown", False)
    return m


# ───────────── B. all wood known == the truth; less known opens only wood-blocked poses ─────────────
n_cmp = n_diff = n_wd = 0
opened = blocked_extra = 0
for e in trees:
    m = penv(e)
    for i, o in enumerate(m.oranges):
        m.target_idx, m.orange_position = i, np.asarray(o["pos"], np.float32)
        for k in range(12):
            pose = m._get_candidate_pose(k)
            for inc in (False, True):
                a = ClusterFullTreeEnv._corridor_clear(m, pose, include_fruit=inc)
                b = PEnv._corridor_clear(m, pose, include_fruit=inc)
                n_cmp += 1; n_diff += (a != b)
        wd0 = ClusterFullTreeHierEnv._nearest_woody_dist(m, o["pos"])
        wd1 = PEnv._nearest_woody_dist(m, o["pos"])
        n_wd += abs(wd0 - wd1) > 1e-5
    # half the segments unknown: never MORE blocked, and some poses open
    rng = np.random.default_rng(0)
    m._wseg["known"] = rng.uniform(size=len(m._wseg["r"])) < 0.5
    for i, o in enumerate(m.oranges):
        m.target_idx, m.orange_position = i, np.asarray(o["pos"], np.float32)
        for k in range(12):
            pose = m._get_candidate_pose(k)
            a = ClusterFullTreeEnv._corridor_clear(m, pose, include_fruit=False)
            b = PEnv._corridor_clear(m, pose, include_fruit=False)
            opened += (b and not a); blocked_extra += (a and not b)
show(f"all wood known: corridor check identical to the truth on 5 trees ({n_cmp} pose checks, {n_diff} differ)", n_diff == 0)
show(f"all wood known: woody distance identical to the truth ({n_wd} differ)", n_wd == 0)
show(f"half the wood unknown: {opened} poses open up, none newly blocked ({blocked_extra})", opened > 0 and blocked_extra == 0)
m = penv(trees[0]); m._wseg = None
show("before _init_perception (the truth census at reset): _wseg is None -> the parent's truth check",
     not m._hidden_wood_on())
src = open(os.path.join(REPO, 'orange_rl/cluster_full_tree_perception_env.py')).read()
show("reset() clears _wseg BEFORE super().reset() (the truth census sees all wood)",
     src.index('self._wseg = None                             # N11') < src.index('_obs, info = super().reset('))

# segments cover each cylinder exactly
m = penv(trees[1])
w = m._wseg
cov = all(abs(sum(np.linalg.norm(w["p1"][w["elem"] == k] - w["p0"][w["elem"] == k], axis=1))
              - np.linalg.norm(m._wood[1][k] - m._wood[0][k])) < 1e-9 for k in range(len(m._wood[2])))
show(f"segments cover every cylinder exactly, at most {vm.WOOD_SEG_LEN * 100:.0f} cm each",
     cov and np.all(np.linalg.norm(w["p1"] - w["p0"], axis=1) <= vm.WOOD_SEG_LEN + 1e-9))

# ───────────── C. contacts with unseen wood ─────────────
q0 = np.array(ClusterFullTreeEnv.DEPOSIT_JOINTS, float)
q1 = q0 + np.array([0.9, 0.2, -0.3, 0.1, 0.0, 0.0])
PATH = [q0.tolist(), q1.tolist()]
tip_mid = vm.ur5e_skeleton((q0 + q1) / 2)[5]      # a point on the arm BEHIND the gripper (forearm end): the proxy part


def wood_env(seg_known, offset):
    """A stub perception env with ONE wood cylinder through the path at distance `offset` from the
    arm's centre-line (a 10 cm vertical lateral at the mid-path tip), no fruit except a far target."""
    m = object.__new__(PEnv)
    m._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        info=lambda s: None, warn=lambda s: None, error=lambda s: None))
    m.N_POSES, m.use_ik_mask, m.TWO_STAGE, m.GRIPPER_ENVELOPE = 12, False, False, False
    m._scene_version, m._access_key, m._mask_config = 0, None, None
    m._update_planning_scene = lambda: None
    far = np.array([-0.6, 0.9, 0.9], np.float32)
    m.oranges = [dict(name="orange_0", picked=False, true_pos=far, pos=far, unknown=False, missed=False),
                 dict(name="orange_1", picked=False, true_pos=far + 0.3, pos=far + 0.3, unknown=False, missed=False)]
    side = np.cross(tip_mid - vm.ur5e_skeleton(q0)[5], [0, 0, 1.0]); side /= np.linalg.norm(side)
    lo, hi = 0.0, 0.5
    target_d = offset
    for _ in range(60):
        s = (lo + hi) / 2
        c = tip_mid + s * side
        dd = vm.arm_scan_segs(PATH, [c - [0, 0, 0.05]], [c + [0, 0, 0.05]])[0][0]
        lo, hi = (s, hi) if dd < target_d else (lo, s)
    c = tip_mid + (lo + hi) / 2 * side
    m._wood = (np.array([c - [0, 0, 0.05]]), np.array([c + [0, 0, 0.05]]), np.array([0.01]))
    m._wseg = vm.wood_segments(m._wood, ["feeder_x"], [2])
    m._wseg["known"] = np.full(len(m._wseg["r"]), seg_known)
    m.percept = dict(contacts=0, carry_contacts=0, wood_contacts=0, carry_wood_contacts=0, wood_touch_discovered=0,
                     known_wood_proxy_hits=0, wood_contact_log=[], wood_known=0, backed_contacts=0, contact_log=[],
                     brushes=0, contacts_detected=0, brushes_detected=0, carry_contacts_detected=0, misses=0,
                     touch_discovered=0, detected=2)
    m._touch_err = np.zeros((2, 3), np.float32)
    m.target_idx, m.orange_position = 0, far
    return m


def fake_exec(self, pose):
    self._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, error_code=1, path=PATH)
    return True, False


ClusterFullTreeEnv._execute_approach = fake_exec
thr = PEnv.WOOD_ARM_CLEARANCE + 0.01
m = wood_env(False, thr - 0.01)
m.oranges[1]["dec_stale"] = False
ok, coll = m._execute_approach(None)
show("unseen wood 1 cm inside the arm proxy on the path: FIRM contact, attempt fails, time charged",
     (ok, coll) == (False, True) and m.percept["wood_contacts"] == 1 and m.percept["contacts"] == 1
     and abs(m._last_exec["exec_s"] - 2 * m._last_exec["contact_t"]) < 1e-9 and 0 < m._last_exec["contact_t"] <= 3.0)
show("... the touched segments become known, the scene version moves, decisions are re-checked",
     m._wseg["known"].any() and m.percept["wood_touch_discovered"] >= 1 and m._scene_version >= 1
     and m.oranges[1]["dec_stale"] is True and m.percept["wood_contact_log"][0]["where"] == "approach")
m = wood_env(False, thr + 0.01)
ok, coll = m._execute_approach(None)
show("unseen wood 1 cm outside the proxy: no contact", (ok, coll) == (True, False) and m.percept["wood_contacts"] == 0)
m = wood_env(True, thr - 0.01)
ok, coll = m._execute_approach(None)
show("KNOWN wood inside the proxy: never a contact (the planner knew it); counted by the proxy check",
     (ok, coll) == (True, False) and m.percept["wood_contacts"] == 0 and m.percept["known_wood_proxy_hits"] >= 1)
m = wood_env(False, thr - 0.01)
m.HIDDEN_WOOD = False
ok, coll = m._execute_approach(None)
show("HIDDEN_WOOD False: no wood contacts (stage 1: all wood known)", (ok, coll) == (True, False))
# straight-in path counts too
def fake_exec_cart(self, pose):
    self._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, error_code=1, path=[q0.tolist()])
    self._last_cart_path = PATH
    return True, False
ClusterFullTreeEnv._execute_approach = fake_exec_cart
m = wood_env(False, thr - 0.01)
ok, coll = m._execute_approach(None)
show("unseen wood on the STRAIGHT-IN (Cartesian) part: FIRM contact", (ok, coll) == (False, True))
ClusterFullTreeEnv._execute_approach = fake_exec
# a stale straight-in path from an earlier attempt is not reused
m = wood_env(False, thr - 0.01)
m._last_cart_path = PATH
def fake_exec_none(self, pose):
    self._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, error_code=1, path=[q0.tolist(), q0.tolist()])
    return True, False
ClusterFullTreeEnv._execute_approach = fake_exec_none
ok, coll = m._execute_approach(None)
show("an earlier attempt's straight-in path is cleared first (no stale contact)", (ok, coll) == (True, False))
ClusterFullTreeEnv._execute_approach = fake_exec
# carry: counted, the pick stands
m = wood_env(False, thr - 0.01)
ClusterFullTreeHierEnv._after_pick = lambda self: setattr(self, "_last_move_path", PATH)
m._after_pick()
show("unseen wood on the carry: counted (carry_wood_contacts), segment known, the pick stands",
     m.percept["carry_wood_contacts"] == 1 and m.percept["carry_contacts"] == 1 and m._wseg["known"].any())

# ───────────── D. sensing, scene, Gazebo ─────────────
e = trees[2]
m = penv(e, known=None)
m._wseg["known"][:] = False
fol = vm.generate_foliage(*(lambda g: (g["laterals"], g["scaffolds"], g["fruit"]))(vm.tree_geometry(m)), R, 2)
m._foliage, m._camera = fol, vm.GlobalCamera()
m._detector = vm.FruitDetector(len(m.oranges), 2)
m._joint_positions = list(ClusterFullTreeEnv.HOME_JOINTS)
for o in m.oranges:
    o.update(unknown=True, seen_frac=0.0, picked=False)
m.percept.update(looks=0)
ch = m._observe()
k1 = m._wseg["known"].copy()
m._observe()
show(f"a look marks the seen segments ({k1.sum()} of {len(k1)}) and the map changed", ch and 0 < k1.sum() < len(k1))
show("looking again at the same view changes nothing (deterministic)", (m._wseg["known"] == k1).all())

class Pub:
    def __init__(self): self.msgs = []
    def publish(self, s): self.msgs.append(s)
m._scene_pub = Pub()
m._wood_whole_removed = False
m._publish_known_wood()
m._publish_known_wood()
ms = m._scene_pub.msgs
rem = [o.id for o in ms[0].world.collision_objects if o.operation == o.REMOVE]
add = [o.id for o in ms[0].world.collision_objects if o.operation == o.ADD]
add2 = [o.id for o in ms[1].world.collision_objects if o.operation == o.ADD]
rem2 = [o.id for o in ms[1].world.collision_objects if o.operation == o.REMOVE]
n_whole = len([b for b in m.branches if "base" in b]) + len(m.primary_branches) + 1
show(f"MoveIt: one diff removes the {n_whole} whole wood cylinders (first time only) and adds the {k1.sum()} known segments",
     len(rem) == n_whole and len(add) == k1.sum() and len(rem2) == 0 and len(add2) == k1.sum()
     and all(i.startswith("col_wseg_") for i in add) and "col_trunk" in rem)
show("teardown purges segment objects (SCENE_TREE_PREFIXES has col_wseg_)", "col_wseg_" in PEnv.SCENE_TREE_PREFIXES
     and "col_wseg_" not in ClusterFullTreeEnv.SCENE_TREE_PREFIXES)
calls = []
fake = types.SimpleNamespace(call_async=lambda req: calls.append(req.xml), wait_for_service=lambda **k: True)
env = types.SimpleNamespace(_strip_collision=True)
sp = _VisualOnlySpawn(fake, env)
req = types.SimpleNamespace(xml="<model><link><visual name='v'>x</visual><collision name='collision'>\n<geometry/>\n</collision></link></model>")
sp.call_async(req); env._strip_collision = False
req2 = types.SimpleNamespace(xml="<collision name='c'>y</collision>"); sp.call_async(req2)
show("Gazebo: wood spawned here has no <collision> (visual only); other spawns untouched",
     "<collision" not in calls[0] and "<visual" in calls[0] and "<collision" in calls[1] and sp.wait_for_service())

# ───────────── E. N12 backed fruit ─────────────
STEM = 0.03


def fruit_env(fruit, wood=None):
    """fruit: [(true_pos, reported or None)], fruit 0 = target far away. wood: list of (p0, p1, r)."""
    m = object.__new__(PEnv)
    m._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        info=lambda s: None, warn=lambda s: None, error=lambda s: None))
    m.N_POSES, m.use_ik_mask, m.TWO_STAGE, m.GRIPPER_ENVELOPE = 12, False, False, False
    m._scene_version, m._access_key, m._mask_config = 0, None, None
    m._update_planning_scene = lambda: None
    m.oranges = [dict(name=f"orange_{k}", picked=False, true_pos=np.asarray(t, np.float32),
                      pos=np.asarray(t if r is None else r, np.float32), unknown=r is None,
                      seen_frac=0.0 if r is None else 1.0, missed=False, stem=STEM) for k, (t, r) in enumerate(fruit)]
    if wood:
        m._wood = (np.array([w[0] for w in wood], float), np.array([w[1] for w in wood], float),
                   np.array([w[2] for w in wood], float))
    else:
        m._wood = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0))
    m._wseg = None
    m.percept = dict(contacts=0, carry_contacts=0, brushes=0, backed_contacts=0, contact_log=[], misses=0,
                     touch_discovered=0, detected=0, contacts_detected=0, brushes_detected=0,
                     carry_contacts_detected=0)
    m._touch_err = np.zeros((len(fruit), 3), np.float32)
    m.target_idx, m.orange_position = 0, np.asarray(fruit[0][0], np.float32)
    return m


C = PEnv.CONTACT_CLEARANCE
side = np.cross(tip_mid - vm.ur5e_skeleton(q0)[5], [0, 0, 1.0]); side /= np.linalg.norm(side)
def at_clear(target):
    lo, hi = 0.0, 0.5
    for _ in range(60):
        s = (lo + hi) / 2
        lo, hi = (s, hi) if vm.arm_scan(PATH, [tip_mid + s * side])['d_arm'][0] < target else (lo, s)
    return tip_mid + (lo + hi) / 2 * side
FAR = [-0.6, 0.9, 0.9]
dep = 0.01                                    # shallow push: a brush if free-hanging (stem 3 cm)
A = at_clear(C - dep)
near = vm.arm_scan(PATH, [A])['near_arm']; u = (A - near[0]) / np.linalg.norm(A - near[0])
perp = np.cross(u, [0, 0, 1.0]); perp /= np.linalg.norm(perp)
def lateral_behind(c, gap):
    """a 20 cm wood cylinder (r 1 cm) across the push, its surface `gap` behind the sphere at c"""
    mid = c + u * (R + 0.01 + gap)
    return (mid - perp * 0.1, mid + perp * 0.1, 0.01)

cases = []
m = fruit_env([(FAR, FAR), (A, None)])
f, b = m._classify_contacts(PATH, m._unknown_fruit())
cases.append(("free-hanging, 1 cm push, nothing behind: BRUSH", f == [] and b == [1] and not m.percept["contact_log"][0]["backed"]))
m = fruit_env([(FAR, FAR), (A, None)], [lateral_behind(A, 0.005)])
f, b = m._classify_contacts(PATH, m._unknown_fruit())
lg = m.percept["contact_log"][0]
cases.append(("wood 0.5 cm behind, 1 cm push: BACKED -> FIRM (via wood, gap logged)",
              f == [1] and lg["backed"] and lg["via"] == "wood" and abs(lg["gap_wood"] - 0.005) < 0.0015))
m = fruit_env([(FAR, FAR), (A, None)], [lateral_behind(A, 0.02)])
f, b = m._classify_contacts(PATH, m._unknown_fruit())
cases.append(("wood 2 cm behind, 1 cm push: gap beyond the push -> BRUSH", f == [] and b == [1]))
Bc = A + u * (2 * R + 0.004)                  # neighbour 4 mm behind A along the push
m = fruit_env([(FAR, FAR), (A, None), (Bc, Bc)])
f, b = m._classify_contacts(PATH, [x for x in m._unknown_fruit()])
lg = m.percept["contact_log"][0]
cases.append(("free-hanging neighbour 4 mm behind: NOT backed (it swings away) -> BRUSH",
              f == [] and b == [1] and lg["gap_fruit"] is not None and not lg["backed"]))
m = fruit_env([(FAR, FAR), (A, None), (Bc, Bc)], [lateral_behind(Bc, 0.003)])
f, b = m._classify_contacts(PATH, m._unknown_fruit())
lg = m.percept["contact_log"][0]
cases.append(("neighbour 4 mm behind, wood 3 mm behind IT (< 1 cm - 4 mm): BACKED via the fruit -> FIRM",
              f == [1] and lg["via"] == "fruit" and lg["neighbour"] == 2))
m = fruit_env([(FAR, FAR), (A, None), (Bc, Bc)], [lateral_behind(Bc, 0.008)])
f, b = m._classify_contacts(PATH, m._unknown_fruit())
cases.append(("neighbour 4 mm behind, wood 8 mm behind it (> 6 mm left): not backed -> BRUSH", f == [] and b == [1]))
# glancing: B off to the side so the A->B centre line leaves A's push line; wood straight behind B along u
off = 2 * R * 0.9
Bg = A + u * np.sqrt(max((2 * R + 0.002) ** 2 - off ** 2, 0)) + perp * off
mid = Bg + u * (R + 0.01 + 0.003)
wood_u = (mid - np.cross(u, perp) * 0.1, mid + np.cross(u, perp) * 0.1, 0.01)
m = fruit_env([(FAR, FAR), (A, None), (Bg, Bg)], [wood_u])
f, b = m._classify_contacts(PATH, m._unknown_fruit())
lg = m.percept["contact_log"][0]
v = Bg - (A + (lg["gap_fruit"] or 0) * u); v /= np.linalg.norm(v)
hit_along_v, _ = vm.first_hit_along(Bg, v, dep - (lg["gap_fruit"] or 0), m._wood, R)
cases.append(("glancing neighbour: B moves along the centre line, not A's push -> decided by that line",
              lg["gap_fruit"] is not None and lg["backed"] == (hit_along_v < dep - lg["gap_fruit"])))
for msg, c in cases:
    show("N12 " + msg, c)
# detected fruit (Q20) path and the grasp envelope use the same rule
pr = A + 0.20 * side
m = fruit_env([(FAR, FAR), (A, pr)], [lateral_behind(A, 0.005)])
f, b = m._classify_detected(PATH, m._detected_fruit(exclude=0))
show("N12 Q20 detected fruit: backed by wood -> FIRM (a brush without the wood)",
     f == [1] and m.percept["contact_log"][0]["detected"] is True)
m = fruit_env([(FAR, FAR), (A, pr)])
f, b = m._classify_detected(PATH, m._detected_fruit(exclude=0))
show("N12 Q20 detected fruit, nothing behind: BRUSH (unchanged)", f == [] and b == [1])
m = fruit_env([(FAR, FAR), (A, None)], [lateral_behind(A, 0.005)])
m.BACKED_FRUIT = False
f, b = m._classify_contacts(PATH, m._unknown_fruit())
show("BACKED_FRUIT False: the free-hanging rule everywhere (previous behaviour)", f == [] and b == [1])
# envelope: push-from points lie on the gripper axis
m = fruit_env([(FAR, FAR), (A, None)])
m.ORANGE_RADIUS, m.GRASP_INSET, m.GRIPPER_LEN, m.STANDOFF_DIST = R, 0.02, 0.144, 0.0
tgt = np.array([0.5, 0.5, 0.8]); ua = np.array([1.0, 0, 0])
pts = m._envelope_push_from(tgt, ua, [tgt + [0, 0.05, 0], tgt + [-0.1, 0.05, 0]])
show("N12 envelope contacts are pushed from the gripper axis (closest axis point)",
     np.allclose(pts[0], tgt) and np.allclose(pts[1], tgt - [0.1, 0, 0]))
lg = fruit_env([(FAR, FAR), (A, None)], [lateral_behind(A, 0.005)])
lg._classify_contacts(PATH, lg._unknown_fruit())
keys = {"src", "fruit", "detected", "depth", "stem", "backed", "via", "gap_wood", "gap_fruit", "neighbour", "gap_chain", "firm"}
import json
show("every contact is logged with depth and gaps, JSON-serialisable", set(lg.percept["contact_log"][0]) == keys
     and json.dumps(lg.percept["contact_log"]) is not None)

# ───────────── G. the unified contact geometry (6-R119, user 2026-11-27 "Unify now") ─────────────
def level_grasp_q():
    """A joint vector whose tool0 z (approach) and x (closing axis) are both horizontal, as
    APPROACH_ROLL fingers_horizontal gives for a horizontal approach: grid search."""
    best = None
    for a in np.linspace(-np.pi, np.pi, 25):
        for b in np.linspace(-np.pi, np.pi, 25):
            for c in np.linspace(-np.pi, np.pi, 49):
                q = np.array([0.3, -1.4, 1.6, a, b, c])
                o, Rt = vm.ur5e_tool0(q)
                e = abs(Rt[2, 2]) + abs(Rt[2, 0])
                if best is None or e < best[0]:
                    best = (e, q)
    return best[1]


qg = level_grasp_q()
o, Rt = vm.ur5e_tool0(qg)
X, Y, Z = Rt[:, 0], Rt[:, 1], Rt[:, 2]
show(f"test grasp configuration: approach and closing axis horizontal (|z_z| + |x_z| = {abs(Z[2]) + abs(X[2]):.3f})",
     abs(Z[2]) + abs(X[2]) < 0.15)
INSET, GL = PEnv.GRASP_INSET, PEnv.GRIPPER_LEN
cT = o + Z * (GL + R + INSET)                         # the target's centre at the grasp
STAND = [qg.tolist(), qg.tolist()]                     # the arm AT the grasp (a static path)


def grasp_env(fruit=(), wood=()):
    m = object.__new__(PEnv)
    m._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        info=lambda s: None, warn=lambda s: None, error=lambda s: None))
    m.N_POSES, m.use_ik_mask, m.TWO_STAGE, m.GRIPPER_ENVELOPE = 12, False, False, True
    m.STANDOFF_DIST = 0.0
    m._scene_version, m._access_key, m._mask_config = 0, None, None
    m._update_planning_scene = lambda: None
    m.oranges = [dict(name="orange_0", picked=False, true_pos=cT.astype(np.float32), pos=cT.astype(np.float32),
                      unknown=False, missed=False, stem=0.01)]
    for k, (c, stem) in enumerate(fruit):
        m.oranges.append(dict(name=f"orange_{k + 1}", picked=False, true_pos=np.asarray(c, np.float32),
                              pos=np.asarray(c, np.float32), unknown=True, missed=False, stem=stem))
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
    m._touch_err = np.zeros((len(m.oranges), 3), np.float32)
    m.target_idx, m.orange_position = 0, cT.astype(np.float32)
    return m


pose = np.concatenate([o, [0, 0, 0, 1.0]])            # flange (tool0) at the grasp; only pose[:3] is read
FEED_R = 0.010
# (i) the target's own feeder: stem 1.0 cm above it, running along the approach, unseen. It reaches back
#     15 cm (a fruit hangs at 0.5-1.0 of a 15-30 cm lateral, so at most 15 cm from its base); tool0 is
#     GRIPPER_LEN + R + GRASP_INSET = 19.7 cm behind the centre, so the wrist never reaches it. (A feeder
#     reaching the wrist would be scored by the 5 cm proxy; the UR5e wrist-3 collision mesh is 3.8-4.4 cm.)
stem = 0.010
fa = cT + Y * (FEED_R + stem + R)
feeder = (fa - Z * 0.15, fa + Z * 0.08, FEED_R)
m = grasp_env(wood=[feeder])
dep = np.maximum(m._wood_hits(STAND), m._wood_envelope_hits(pose))
old_rule = vm.path_min_dist_segs(STAND, [feeder[0]], [feeder[1]])[0] < PEnv.WOOD_ARM_CLEARANCE + FEED_R
show(f"(i) own feeder 1.0 cm above the target, along the approach, unseen: NO wood contact (max depth "
     f"{1000 * dep.max():+.1f} mm; the old tip proxy would have fired: {bool(old_rule)})", dep.max() <= 0 and old_rule)
# (ii) a touching hidden neighbour straight above the target
up = cT + Y * (2 * R + 0.001)
m = grasp_env(fruit=[(up, 0.03)])
dp, _ = m._fruit_depths(STAND, [up])
f_env, b_env = m._classify_envelope(pose, m._unknown_fruit())
show(f"(ii) touching hidden neighbour straight above: no contact (box / arm depth {1000 * dp[0]:+.1f} mm, envelope {f_env + b_env})",
     dp[0] <= 0 and not f_env and not b_env)
# (iii) a touching hidden neighbour beside the target along the closing axis -> a finger contact
bes = cT + X * (2 * R + 0.001)
m = grasp_env(fruit=[(bes, 0.03)])
f_env, b_env = m._classify_envelope(pose, m._unknown_fruit())
show(f"(iii) touching hidden neighbour beside it along the closing axis: finger contact (firm {f_env}, brush {b_env})",
     (f_env + b_env) == [1])
# the gripper box itself: a hidden fruit straight in front of tool0, inside the box's reach
sgn = max((1.0, -1.0), key=lambda g: vm.arm_scan(STAND, [o + Z * 0.07 + g * X * (0.045 + R - 0.005)])["d_arm"][0])
inbox = o + Z * 0.07 + sgn * X * (0.045 + R - 0.005)  # 5 mm into the box's side (the side away from the forearm)
m = grasp_env(fruit=[(inbox, 0.03)])
dp, nr = m._fruit_depths(STAND, [inbox])
show(f"a hidden fruit 5 mm into the gripper box's side: depth {1000 * dp[0]:.1f} mm from the BOX (not the proxy)",
     abs(dp[0] - 0.005) < 1e-3 and np.linalg.norm(nr[0] - (o + Z * 0.07 + sgn * X * 0.045)) < 2e-3)
# the arm behind the gripper still uses the proxy: a fruit beside wrist 1 at the grasp
sk = vm.ur5e_skeleton(qg)
w1 = sk[6] + np.cross(sk[6] - sk[5], Z) / max(np.linalg.norm(np.cross(sk[6] - sk[5], Z)), 1e-9) * (PEnv.CONTACT_CLEARANCE - 0.01)
m = grasp_env(fruit=[(w1, 0.03)])
dp, _ = m._fruit_depths(STAND, [w1])
show(f"a hidden fruit beside wrist 1 (1 cm inside the proxy): depth {1000 * dp[0]:.1f} mm from the arm proxy", dp[0] > 0.008)
# the straight-in is scored for fruit too (6-R119; before only the stand-off move)
def fake_exec_si(self, pose_):
    self._last_exec = dict(planned=True, plan_s=0.5, traj_s=3.0, error_code=1, path=[qg.tolist()])
    self._last_cart_path = STAND
    return True, False
ClusterFullTreeEnv._execute_approach = fake_exec_si
deep = o + Z * 0.07 + sgn * X * (0.045 + R - 0.04)    # 4 cm into the box: deeper than its stem -> firm
m = grasp_env(fruit=[(deep, 0.03)])
m.GRIPPER_ENVELOPE = False
ok, coll = m._execute_approach(pose)
show("a hidden fruit hit by the gripper on the STRAIGHT-IN: firm contact (scored on stand-off + straight-in now)",
     (ok, coll) == (False, True) and m.percept["contacts"] == 1)
ClusterFullTreeEnv._execute_approach = fake_exec
# the HELD fruit on the carry
held = cT
nb = held + Y * (2 * R - 0.01)                        # a hidden fruit 1 cm into the held fruit, above it
m = grasp_env(fruit=[(nb, 0.03)])
m.oranges[0]["picked"] = True
m._held_idx = 0
dp, nr = m._fruit_depths(STAND, [nb], held=True)
dp0, _ = m._fruit_depths(STAND, [nb], held=False)
show(f"carry: a hidden fruit 1 cm into the HELD fruit: depth {1000 * dp[0]:.1f} mm (without the held fruit "
     f"{1000 * dp0[0]:+.1f} mm), pushed from the held fruit's centre",
     abs(dp[0] - 0.01) < 1.5e-3 and dp0[0] <= 0 and np.linalg.norm(nr[0] - held) < 2e-3)
# the held fruit starts at its TRUE centre (agri-ws-e1): the tool went to the REPORTED position (12 mm off,
# toward a touching hidden neighbour 2 mm away); the fingers close on the real fruit
err = 0.012
true_c = cT - X * err                                  # the tool aimed at cT = reported = true + 12 mm along X
nbr = true_c + X * (2 * R + 0.002)                     # touching cluster neighbour, 2 mm gap, hidden
m = grasp_env(fruit=[(nbr, 0.01)])
m.oranges[0]["true_pos"] = true_c.astype(np.float32)
m.oranges[0]["picked"] = True
m._held_idx = 0
d_true, _ = m._fruit_depths(STAND, [nbr], held=True)
nominal = vm.held_scan(STAND, [nbr], [0.0, 0.0, GL + R + INSET])[0][0]
ClusterFullTreeHierEnv._after_pick = lambda self: (setattr(self, "_last_move_path", STAND), setattr(self, "_last_cart_path", None))
m._after_pick()
show(f"held fruit at its TRUE centre: reported 12 mm off toward a hidden neighbour 2 mm away -> no carry contact, "
     f"no discovery (depth {1000 * d_true[0]:+.1f} mm; the nominal centre would give {1000 * (2 * R - nominal):+.1f} mm)",
     d_true[0] <= 0 and m.percept["carry_contacts"] == 0 and m.oranges[1]["unknown"] and m.percept["brushes"] == 0
     and 2 * R - nominal > 0.009)
m = grasp_env(fruit=[(nbr, 0.01)])
m.oranges[0]["true_pos"] = true_c.astype(np.float32)
show("... the offset is the true centre in tool0's frame at the grasp config",
     (lambda off: np.allclose(o + Rt @ off, true_c, atol=1e-9))((setattr(m, "_held_idx", 0), m._held_offset(STAND))[1]))
lw = (held + Y * (R + FEED_R - 0.003) - X * 0.1, held + Y * (R + FEED_R - 0.003) + X * 0.1, FEED_R)
m = grasp_env(wood=[lw])
m.oranges[0]["picked"] = True
ClusterFullTreeHierEnv._after_pick = lambda self: (setattr(self, "_last_move_path", STAND), setattr(self, "_last_cart_path", None))
m._after_pick()
show("carry: unseen wood 3 mm into the HELD fruit: a carry wood contact, the pick stands",
     m.percept["carry_wood_contacts"] == 1 and m._wseg["known"].any())
m = grasp_env(wood=[lw])
show("... and not counted without the held fruit (approach geometry: the box ends before it)",
     m._wood_hits(STAND).max() <= 0)

# ───────────── F. revision + provenance ─────────────
show(f"ENV_REVISION is 6-R119 or later (6-R121, R120; bumped from 6-R88): {ENV_REVISION}", ENV_REVISION in ("6-R119", "6-R121", "6-R124", "6-R137")
     and 'ENV_REVISION = "6-R88"' in (git_show(REF, 'orange_rl/env_revision.py') or ''))
argv = sys.argv[:]
sys.argv = [a for a in sys.argv if a != '--cross-version']
try:
    provenance.require("6-R88", "a 6-R88 artefact", is_revision=True)
    refused = False
except SystemExit:
    refused = True
sys.argv = argv + ['--cross-version']
why = provenance.require("6-R88", "a 6-R88 artefact", is_revision=True)
sys.argv = argv
show("a 6-R88 artefact is refused without --cross-version, allowed (with the reason) with it", refused and why)

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
