"""Offline check of the evaluation-only census cache (2026-10-12). The reachability census
is geometry plus IK calls with random restarts, so the reachable count of the SAME tree
differed by one fruit on 2 of 30 trees between two runs. With CENSUS_CACHE set, the per-pose
IK answers of each seeded tree are stored once and reused, so every policy and every later
run is judged on the same reachable set. Real env code; IK replaced by a random stub."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import io, contextlib, json, os, tempfile, types
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

P = lambda *v: np.array(v, dtype=np.float32)

def make_env(positions, rng_seed):
    e = object.__new__(ClusterFullTreeEnv)
    e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(warn=lambda m: None))
    e.N_POSES, e.use_ik_mask, e.trunk, e.tree_fallback = 12, True, None, False
    e.target_idx = e.orange_position = None
    e.oranges = [dict(pos=p, picked=False) for p in positions]
    e._get_candidate_pose = lambda k: P(0.3, 0.4, 0.6)
    e._pose_in_workspace = lambda pose: True
    e._corridor_clear = lambda pose, include_fruit=True: True
    rng = np.random.default_rng(rng_seed)
    e.ik_calls = 0
    def census_ik():                       # 'IK': each pose solvable with probability 0.15
        e.ik_calls += 1
        return rng.random(12) < 0.15, 0
    e._census_ik_mask = census_ik
    return e

TREE = [P(0.1 * i, 0.5, 0.6) for i in range(8)]
snap = lambda e: ([o["reachable_from_home"] for o in e.oranges],
                  [o["ik_mask"].tolist() for o in e.oranges])

# 1. without the cache the census of the same tree varies run to run (the observed problem)
a, b = make_env(TREE, 1), make_env(TREE, 2)
a._reset_seed = b._reset_seed = 9000
a._census_reachable_from_home(); b._census_reachable_from_home()
show(f"cache off: two runs on the same tree disagree (reachable {sum(snap(a)[0])} vs {sum(snap(b)[0])} of 8)",
     snap(a) != snap(b))

# 2. with the cache: first run stores, later runs reuse -> identical, and no IK is called
path = os.path.join(tempfile.mkdtemp(), "census.json")
a, b = make_env(TREE, 1), make_env(TREE, 2)
a.CENSUS_CACHE = b.CENSUS_CACHE = path
a._reset_seed = b._reset_seed = 9000
a._census_reachable_from_home(); b._census_reachable_from_home()
show(f"cache on: the second run reuses the first run's IK answers -> identical reachable set "
     f"({sum(snap(a)[0])} of 8) and per-pose masks; IK calls {a.ik_calls} then {b.ik_calls}",
     snap(a) == snap(b) and a.ik_calls == 8 and b.ik_calls == 0)
show("the cache file holds the tree under its seed, with its fruit positions",
     list(json.load(open(path))["trees"]) == ["9000"]
     and len(json.load(open(path))["trees"]["9000"]["pos"]) == 8)

# 3. a different tree under the same seed (generator changed) is NOT reused
c = make_env([P(0.1 * i, 0.55, 0.6) for i in range(8)], 3)
c.CENSUS_CACHE, c._reset_seed = path, 9000
c._census_reachable_from_home()
show("same seed but different fruit positions -> recomputed, not reused", c.ik_calls == 8)

# 4. unseeded resets (training) never use or write the cache
d = make_env(TREE, 4); d.CENSUS_CACHE, d._reset_seed = path, None
before = open(path).read()
d._census_reachable_from_home()
show("unseeded reset: IK computed as usual, cache untouched",
     d.ik_calls == 8 and open(path).read() == before)

# 5. a change of approach geometry invalidates the whole cache
f = make_env([P(0.1 * i, 0.55, 0.6) for i in range(8)], 5)
f.CENSUS_CACHE, f._reset_seed = path, 9000
f.APPROACH_ROLL = "min_rotation"
f._census_reachable_from_home()
show("different approach roll -> stored answers ignored", f.ik_calls == 8)

# 6. a flat-cluster fallback episode is never cached
g = make_env(TREE, 6); g.CENSUS_CACHE, g._reset_seed, g.tree_fallback = path, 9001, True
g._census_reachable_from_home()
show("fallback episode: not stored", "9001" not in json.load(open(path))["trees"])

# 7. default is OFF
show("CENSUS_CACHE is None by default (training and sanity runs unchanged)",
     ClusterFullTreeEnv.CENSUS_CACHE is None)

# 8. reporting fix: 'real trees only' reachable clearance can no longer exceed 100%
from orange_rl.count_tree_fallbacks import apply_to_results
rp = os.path.join(tempfile.mkdtemp(), "r.json")
json.dump([dict(model="m", seed=0, mean_episode_reachable_clearance=1.0, ep_time_s_mean=100.0,
                picks_per_min=2.0, per_episode_cleared=[8, 4], per_episode_reachable=[7, 4],
                per_episode_time_s=[100.0, 100.0])], open(rp, "w"))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    apply_to_results(rp, [False, False])
show("a tree with 8 picked but 7 reachable counts as 100%, not 114% (was the '99%' quirk)",
     "real trees only: reachable 100%" in buf.getvalue())
print("\nALL CHECKS PASSED")
