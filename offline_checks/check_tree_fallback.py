"""Offline check of the flat-cluster fallback tracking (2026-10-07): the real
ClusterFullTreeEnv._spawn_cluster with Gazebo/MoveIt stubbed -- per-episode flag, attempt
count, rejection reasons, step info, the trainer's real-tree-only eval numbers and the
counting script's --apply-to."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import io, json, os, tempfile, contextlib, types
import numpy as np
import orange_rl.cluster_full_tree_env as cfe
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

e = object.__new__(ClusterFullTreeEnv)
e.with_foliage = True
e.np_random = np.random.default_rng(0)
e.DEPOSIT_ENABLED, e._deposit_joints = True, np.zeros(6)
e.branches, e.primary_branches, e.oranges = [], [], []
e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(warn=lambda m: None))
e._teardown_previous = lambda: (e.branches.clear(), e.primary_branches.clear(), e.oranges.clear())
e._place_trunk = lambda: True
e._place_primary_branch = lambda p, n, ph: None          # no wood needed for this check
e._update_planning_scene = lambda: None
flat = {"n": 0}
def flat_cluster(self):
    flat["n"] += 1
    self.oranges = [dict(pos=np.array([0.5, 0.0, 0.6], np.float32))]
cfe.ClusterOrangeApproachEnv._spawn_cluster = flat_cluster   # the fallback

def spawn(home_ok, deposit_ok, fruit, trunk_ok=True):
    """home_ok/deposit_ok: callables(attempt) -> bool; fruit: per attempt orange count."""
    k = {"a": 0}
    def place_trunk():
        k["a"] += 1
        return trunk_ok
    e._place_trunk = place_trunk
    e._home_state_valid = lambda: home_ok(k["a"])
    e._goal_config_valid = lambda j: deposit_ok(k["a"])
    def add_fruit():
        e.oranges[:] = [dict(pos=np.array([0.4, 0.2, 0.6], np.float32))] * fruit(k["a"])
    e._update_planning_scene = add_fruit
    e._spawn_cluster()

# 1. a tree accepted on attempt 3 (home collision, then deposit blocked)
spawn(home_ok=lambda a: a != 1, deposit_ok=lambda a: a != 2, fruit=lambda a: 4)
show(f"tree on attempt 3: tree_fallback False, tree_attempts 3 (got {e.tree_fallback}, "
     f"{e.tree_attempts})", e.tree_fallback is False and e.tree_attempts == 3)
show(f"rejections counted by reason: {e.spawn_stats}",
     e.spawn_stats == {"episodes": 1, "reject_home_collision": 1,
                       "reject_deposit_blocked": 1, "trees": 1})

# 2. every attempt collides at home -> flat-cluster fallback
spawn(home_ok=lambda a: False, deposit_ok=lambda a: True, fruit=lambda a: 4)
show(f"8 home collisions -> FALLBACK: flag set, flat cluster spawned (attempts "
     f"{e.tree_attempts}, flat spawns {flat['n']})",
     e.tree_fallback is True and e.tree_attempts == 8 and flat["n"] == 1)
show(f"counters: fallbacks 1, home collisions 1+8 (got {e.spawn_stats})",
     e.spawn_stats["fallbacks"] == 1 and e.spawn_stats["reject_home_collision"] == 9
     and e.spawn_stats["episodes"] == 2)

# 3. next episode is a tree again -> flag reset
spawn(home_ok=lambda a: True, deposit_ok=lambda a: True, fruit=lambda a: 3)
show("the flag is per EPISODE: reset to False on the next successful tree",
     e.tree_fallback is False and e.spawn_stats["trees"] == 2)

# 4. other rejection reasons are counted too
spawn(home_ok=lambda a: True, deposit_ok=lambda a: True, fruit=lambda a: 0 if a < 3 else 2)
show(f"zero-fruit layouts counted (got {e.spawn_stats.get('reject_zero_fruit')})",
     e.spawn_stats.get("reject_zero_fruit") == 2)
spawn(home_ok=lambda a: True, deposit_ok=lambda a: True, fruit=lambda a: 2, trunk_ok=False)
show(f"trunk failures counted, 8 of them -> fallback (got {e.spawn_stats.get('reject_trunk')})",
     e.spawn_stats.get("reject_trunk") == 8 and e.tree_fallback is True)

# 5. step info carries the flag (for the TensorBoard fraction)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_env.py').read()
show("step() and reset() report info['tree_fallback']",
     src.count('info["tree_fallback"] = bool(getattr(self, "tree_fallback", False))') == 2)
cb = open('/home/eue/agri_ws/src/orange_rl/orange_rl/training_callbacks.py').read()
show("TensorBoard: harvest/flat_fallback_frac logged per training episode",
     'harvest/flat_fallback_frac' in cb)

# 6. trainer eval: real-tree-only numbers exclude fallback episodes
import ast
tsrc = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_fulltree_diagnostic.py').read()
show("trainer CSV has fallback_trees + trees_only_* columns",
     all(k in tsrc for k in ("'fallback_trees'", "'trees_only_reachable_clearance'",
                             "'trees_only_ep_time_s_mean'", "'trees_only_picks_per_min'")))

# 7. counting script --apply-to on a fake results JSON
from orange_rl.count_tree_fallbacks import apply_to_results, parse_seeds
show("seed parser: '9000-9002,9010' -> 4 seeds", parse_seeds('9000-9002,9010') == [9000, 9001, 9002, 9010])
row = dict(model="lowlevel_v2", seed=0, mean_episode_reachable_clearance=0.9,
           ep_time_s_mean=150.0, picks_per_min=2.0,
           per_episode_cleared=[4, 5, 6], per_episode_reachable=[4, 5, 6],
           per_episode_time_s=[100.0, 200.0, 50.0])
path = os.path.join(tempfile.mkdtemp(), 'r.json')
json.dump([row], open(path, 'w'))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    apply_to_results(path, [False, False, True])
out = buf.getvalue()
show("apply-to: 1/3 fallbacks; real trees only = mean time (100+200)/2 = 150 s, "
     "picks/min 60*9/300 = 1.80", "1/3 eval trees were fallbacks" in out
     and "time/tree 150 s" in out and "picks/min 1.80" in out.split("real trees only")[1])
print("\nALL CHECKS PASSED")
