"""Offline check of fruit CLUSTERS and the GRIPPER ENVELOPE (2026-11-05, user decision; ledger
R56): touching fruit are allowed and common; fruit-fruit blocking uses the gripper's body box +
finger slabs instead of a 5 cm tube to the target's centre; the generator never leaves fruit that
can only be picked if another one is gone first AND vice versa (deadlock guard); the perception
env counts the grasp's envelope against hidden fruit; imitation runs start learning at once."""
import sys, io, contextlib, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import numpy as np
from orange_rl import gripper_model as gm
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as C
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as PE

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

R = C.ORANGE_RADIUS
TIP, L, SO = R + C.GRASP_INSET, C.GRIPPER_LEN, C.STANDOFF_DIST
A = np.zeros(3)
u = np.array([0.0, 1.0, 0.0])                        # horizontal approach along +y
x, y = gm.approach_frame(u)
show(f"approach frame: closing axis x horizontal ({np.round(x, 3)}), y = u x x ({np.round(y, 3)})",
     abs(x[2]) < 1e-9 and abs(x @ u) < 1e-9 and np.isclose(np.linalg.norm(y), 1))
gap = 2 * R + 0.004                                   # a touching neighbour (4 mm between surfaces)
cases = {"in front (on the approach side)": -u, "beside, along the closing axis": x,
         "above / below (fingers close sideways)": np.array([0, 0, 1.0]), "behind": u}
blk = {k: bool(gm.envelope_blocked(A, u, [A + gap * v], R, R, TIP, L, SO)[0]) for k, v in cases.items()}
show(f"touching neighbour: {blk}",
     blk["in front (on the approach side)"] and blk["beside, along the closing axis"]
     and not blk["above / below (fingers close sideways)"] and not blk["behind"])
show("a point inside the finger slab is at distance 0",
     gm.envelope_distance(A, u, [A + x * (R + gm.FINGER_GAP + gm.FINGER_HALF_T)], R, TIP, L, SO)[0] == 0.0)
far = gm.envelope_blocked(A, u, [A + np.array([0.0, 0.0, 0.2])], R, R, TIP, L, SO)[0]
show("a fruit 20 cm above the target never blocks", not far)

# the env's two rules side by side
e = object.__new__(C)
e.ORANGE_RADIUS, e.TWO_STAGE, e.WRIST_RADIUS, e.FRUIT_MARGIN = R, True, C.WRIST_RADIUS, 0.0
pose = A - u * (TIP + L)                              # flange at the grasp
e._standoff_point = lambda p: np.asarray(p[:3], np.float32) - u.astype(np.float32) * SO
neigh = [A + gap * v for v in cases.values()]
e.GRIPPER_ENVELOPE = False
old = e._fruit_blocks(pose, A, neigh)
e.GRIPPER_ENVELOPE = True
new = e._fruit_blocks(pose, A, neigh)
show(f"old tube rule: a touching neighbour blocks from EVERY side {old.tolist()}; envelope: only front + "
     f"closing axis {new.tolist()}", old.all() and new.tolist() == [True, True, False, False])

# the generator: clusters, no interpenetration, no deadlock; the old generator is unchanged when off
from sample_tree_distribution import make_env
fr, cl, touch, dead = [], 0, 0, 0
for seed in range(9000, 9020):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        t = make_env(seed); t.spawn_stats = {}; t._spawn_cluster()
    p = np.array([o["pos"] for o in t.oranges]); fr.append(len(p))
    cl += sum(1 for o in t.oranges if o.get("cluster"))
    d = np.linalg.norm(p[:, None] - p[None], axis=2) + np.eye(len(p)) * 9
    assert d.min() >= C.FRUIT_TOUCH_SEP - 1e-6
    touch += int((d < 2 * R + 0.011).sum() // 2)
    alive = [i for i in range(len(p)) if t._wood_clear_poses(p[i])]
    ch = True
    while ch and alive:
        ch = False
        for k in list(alive):
            if any(not np.any(t._fruit_blocks(z, p[k], [p[j] for j in alive if j != k])) for z in t._wood_clear_poses(p[k])):
                alive.remove(k); ch = True
    dead += int(bool(alive))
show(f"20 validation trees: {np.mean(fr):.1f} fruit per tree (max {max(fr)} <= {C.MAX_TOTAL_FRUIT}), "
     f"{100 * cl / sum(fr):.0f}% in clusters, {touch / 20:.1f} touching pairs per tree, no interpenetration",
     cl / sum(fr) > 0.2 and touch > 0 and max(fr) <= C.MAX_TOTAL_FRUIT)
show(f"... and every tree can be cleared of its reachable fruit in some order (deadlocked trees: {dead})", dead == 0)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    t = make_env(9000); t.GRIPPER_ENVELOPE = False; t.spawn_stats = {}; t._spawn_cluster()
p = np.array([o["pos"] for o in t.oranges]); d = np.linalg.norm(p[:, None] - p[None], axis=2) + np.eye(len(p)) * 9
show("GRIPPER_ENVELOPE False: no clusters and the old 8.25 cm spacing (the pre-R56 generator)",
     not any(o.get("cluster") for o in t.oranges) and d.min() >= C.FRUIT_MIN_SEP - 1e-6)
show("census key carries '|clusters' (no pre-cluster census cache is reused)",
     "|clusters" in C._census_signature(make_env(9001)) and "|clusters" not in C._census_signature(t))

# the high level's blockers follow the same rule
import inspect
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as H
show("high-level blockers (n_blockers / n_unlocks / mask) use the same envelope as the pose mask",
     "self._fruit_blocks(pose," in inspect.getsource(H._approach_blockers)
     and "self._fruit_blocks(pose, b, others)" in inspect.getsource(C._corridor_clear))

# perception: the grasp envelope against hidden fruit
pe = object.__new__(PE)
pe.ORANGE_RADIUS, pe.GRASP_INSET, pe.GRIPPER_LEN, pe.STANDOFF_DIST, pe.TWO_STAGE = R, C.GRASP_INSET, L, SO, True
pe.CONTACT_RULE, pe.FIRM_DEPTH_DEFAULT, pe.percept = "severity", 0.02, {}
pe.orange_position = A.astype(np.float32)
hid = [(0, dict(true_pos=A + x * (2 * R + 0.001), stem=0.01)),     # beside, deep in the finger's path
       (1, dict(true_pos=A + np.array([0, 0, 2 * R + 0.004]), stem=0.03)),   # above: untouched
       (2, dict(true_pos=A + x * (2 * R + 0.008), stem=0.03))]      # beside, only grazed (5 mm in)
firm, brush = pe._classify_envelope(pose, hid)
show(f"grasp vs hidden cluster fruit: beside (finger reaches {1000 * (R - gm.envelope_distance(A, u, [hid[0][1]['true_pos']], R, TIP, L, SO)[0]):.0f} mm in > stem 10 mm) "
     f"-> FIRM {firm}; grazed -> brush {brush}; above -> nothing",
     firm == [0] and brush == [2] and pe.percept.get("brushes") == 1)
src = inspect.getsource(PE._execute_approach)
show("the perception env checks the grasp envelope after the path, and a firm one ends the attempt as a "
     "contact that discovers the fruit", "_classify_envelope(pose, unk)" in src and "grasp_contacts" in src)

# learning_starts 0 for imitation runs (pinned)
rsrc = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py').read()
show("imitation runs: learning_starts 0 (no random warm-up; PINNED), runs from scratch keep 200",
     "IMITATION_LEARNING_STARTS = 0" in rsrc and "hp['learning_starts'] = IMITATION_LEARNING_STARTS" in rsrc
     and "learning_starts=200," in rsrc)
print("ALL PASS")
