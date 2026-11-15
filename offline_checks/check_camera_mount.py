"""Offline check of the global-camera mount (2026-10-15, R18; moved 2026-11-15, R80: 1.0 m left of the base,
15 cm up), 16:9 view, a MoveIt obstacle in the perception env only."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import numpy as np
from orange_rl import vision_model as vm
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE
from orange_rl.cluster_full_tree_hier_env import ClusterFullTreeHierEnv as H
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as P

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

c = vm.GlobalCamera()
show(f"mount {tuple(c.c)}: {np.hypot(*c.c[:2]):.2f} m from the base on the left (x<0), 10 deg in front of -x, "
     f"low (R80, 6-R79; was 0.6 m left-behind, R18)",
     abs(np.hypot(*c.c[:2]) - 1.0) < 0.01 and c.c[0] < 0 and 0 < c.c[1] < 0.25 and c.c[2] <= 0.2)
show("16:9 view 69.4 x 42.5 deg", np.isclose(np.rad2deg(c.hfov), 69.4) and np.isclose(np.rad2deg(c.vfov), 42.5))
show("one fixed camera per env (no pose change during an episode: _init_perception keeps it)",
     "if getattr(self, \"_camera\", None) is None" in open(
         '/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_perception_env.py').read())

# obstacle only in the perception env
show("camera obstacle ON in the perception env, OFF in the full-knowledge env (v5/v6r unchanged)",
     P.CAMERA_IN_SCENE and not H.CAMERA_IN_SCENE and not CFE.CAMERA_IN_SCENE)
pub = []
e = object.__new__(P)
e._scene_pub = type("Pub", (), {"publish": lambda self, m: pub.append(m)})()
e._add_camera_to_scene()
o = pub[0].world.collision_objects[0]
pp, dims = o.primitive_poses[0].position, list(o.primitives[0].dimensions)
show(f"MoveIt box 'col_camera' {dims} at ({pp.x:.2f}, {pp.y:.2f}, {pp.z:.3f}), standing on the floor",
     o.id == "col_camera" and np.allclose([pp.x, pp.y], c.c[:2]) and np.isclose(pp.z, dims[2] / 2)
     and dims[2] >= c.c[2] + 0.0125)
show("not removed by the per-tree scene purge (not a tree prefix)",
     not o.id.startswith(CFE.SCENE_TREE_PREFIXES))

# clear of the arm at home and at the deposit pose, and of the tree
lo, hi = np.array([pp.x, pp.y, 0]) - np.array(dims) / 2, np.array([pp.x, pp.y, 0]) + np.array([dims[0] / 2, dims[1] / 2, dims[2]])
def box_dist(pts):
    return np.linalg.norm(np.maximum(np.maximum(lo - pts, 0), pts - hi), axis=1)
for name, q in (("home", CFE.HOME_JOINTS), ("deposit", CFE.DEPOSIT_JOINTS)):
    sk = vm.ur5e_skeleton(np.array(q, float))
    pts = np.concatenate([np.linspace(a, b, 20) for a, b in zip(sk[:-1], sk[1:])])
    show(f"arm at {name}: centre-line {box_dist(pts).min():.2f} m from the camera box (> 0.10)",
         box_dist(pts).min() > 0.10)
from sample_tree_distribution import make_env
worst = 9.0
for s in range(100):
    t = make_env(s); t._spawn_cluster()
    g = vm.tree_geometry(t)
    pts = np.concatenate([np.linspace(a, b, 30) for a, b in zip(g["wood"][0], g["wood"][1])] + [g["fruit"]])
    worst = min(worst, box_dist(pts).min())
show(f"100 sampled trees: nearest wood or fruit {worst:.2f} m from the camera box (> 0.15)", worst > 0.15)
print("\nALL CHECKS PASSED")
