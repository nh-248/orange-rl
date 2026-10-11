"""Offline check of the planning-scene purge (2026-10-11). Bug: fruit collision objects are
named by index and were only overwritten/removed for indices in the CURRENT tree, so when a
smaller tree followed a bigger one, the old tree's un-picked high-index fruit stayed in MoveIt
as invisible obstacles (found live: 13-fruit tree with col_orange_13..16 still present).
Real env code; MoveIt's scene is simulated by a dict that applies the published diffs."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import types
import numpy as np
from moveit_msgs.msg import CollisionObject
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

# ── a fake MoveIt world: applies the diffs the env publishes ──
world = {"col_basket": 1, "ground_plane": 1, "col_trunk": 1}
def publish(scene):
    for obj in scene.world.collision_objects:
        if obj.operation == CollisionObject.REMOVE:
            world.pop(obj.id, None)
        else:
            world[obj.id] = 1

e = object.__new__(ClusterFullTreeEnv)
e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
    info=lambda m: None, warn=lambda m: None, error=lambda m: None))
e._scene_pub = types.SimpleNamespace(publish=publish)
e._scene_object_ids = lambda: list(world)          # what /get_planning_scene would return
import orange_rl.cluster_orange_approach_env as base
base.time.sleep = lambda s: None

def tree(n):
    e.oranges = [dict(name=f"orange_{i}", pos=np.array([0.3, 0.5, 0.6], np.float32),
                      picked=False, resolved=False) for i in range(n)]
    ClusterOrangeApproachEnv._update_planning_scene(e)     # real code: ADD un-picked fruit

# 1. reproduce the bug with the OLD teardown (no purge): 17-fruit tree, then a 13-fruit tree
tree(17)
tree(13)
stale = sorted(k for k in world if k.startswith("col_orange_") and int(k.split("_")[-1]) >= 13)
show(f"old behaviour reproduced: after 17 -> 13 fruit, MoveIt still holds {stale}",
     stale == [f"col_orange_{i}" for i in (13, 14, 15, 16)])

# 2. the purge removes every fruit object (and leftover tree parts), nothing else
world.update({"col_feeder_519": 1, "col_primary_518": 1})   # e.g. a missed removal
n = e._purge_scene_objects()
show(f"purge removes all fruit + leftover lateral/scaffold objects ({n} removed); basket, "
     f"ground and trunk untouched (left: {sorted(world)})",
     n == 19 and sorted(world) == ["col_basket", "col_trunk", "ground_plane"]
     and e.spawn_stats["scene_objects_purged"] == 19)

# 3. with the purge in the teardown sequence: 17 -> 13 leaves exactly 13 fruit objects
tree(17); e._purge_scene_objects(); tree(13)
fruit = sorted(int(k.split("_")[-1]) for k in world if k.startswith("col_orange_"))
show(f"with the purge between trees: 17 -> 13 fruit leaves exactly the 13 current ones ({fruit})",
     fruit == list(range(13)))

# 4. picked fruit are still removed during the episode (unchanged behaviour)
e.oranges[2]["picked"] = e.oranges[7]["picked"] = True
ClusterOrangeApproachEnv._update_planning_scene(e)
show("picked fruit leave the scene as before", "col_orange_2" not in world
     and "col_orange_7" not in world and "col_orange_3" in world)

# 5. empty scene -> nothing published; service unavailable -> blind removal of every index
world.clear(); world.update({"col_basket": 1})
show("nothing to purge -> returns 0", e._purge_scene_objects() == 0)
world.update({f"col_orange_{i}": 1 for i in (0, 5, 19, 31)})
e._scene_object_ids = lambda: None                 # /get_planning_scene unavailable
e.oranges = [dict(name="orange_0")]
e._purge_scene_objects()
show(f"service unavailable: removes every possible fruit index blindly (left: {sorted(world)})",
     sorted(world) == ["col_basket"])

# 6. the teardown calls it
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_env.py').read()
td = src[src.index("def _teardown_previous"):src.index("SCENE_TREE_PREFIXES")]
show("_teardown_previous calls _purge_scene_objects after deleting the old tree",
     "self._purge_scene_objects()" in td
     and td.index("self._delete_trunk()") < td.index("self._purge_scene_objects()"))
print("\nALL CHECKS PASSED")
