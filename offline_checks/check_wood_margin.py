"""Offline check of WOOD_MARGIN (2026-10-19, results ledger R21): MoveIt gets trunk, scaffolds and
laterals inflated by the margin (radius + m, length + 2m), fruit unchanged; the env's own geometry
(corridor, census proxy, Gazebo) stays the true size; margin 0 = exactly as before; snapshots
every 250 decisions."""
import sys, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl/offline_checks')
import numpy as np
from sample_tree_distribution import make_env
import orange_rl.cluster_foliage_env as cfol
import orange_rl.cluster_full_tree_env as cfe
import orange_rl.cluster_orange_approach_env as coa
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

for mod in (cfol, cfe, coa):
    mod.time = types.SimpleNamespace(sleep=lambda s: None, time=__import__('time').time)
e = make_env(3); e._spawn_cluster()
def scene(margin):
    e.WOOD_MARGIN = margin
    sent = []
    e._scene_pub = types.SimpleNamespace(publish=lambda m: sent.extend(m.world.collision_objects))
    e._add_basket_to_scene = lambda: None
    CFE._update_planning_scene(e)
    return {o.id: list(o.primitives[0].dimensions) for o in sent if o.operation == o.ADD and o.primitives}
s0, s1 = scene(0.0), scene(0.01)
lat = [k for k in s0 if k.startswith("col_feeder_")]; prim = [k for k in s0 if k.startswith("col_primary_")]
fruit = [k for k in s0 if k.startswith("col_orange")]
show(f"{len(lat)} laterals: radius +1 cm and length +2 cm in MoveIt",
     all(np.isclose(s1[k][1], s0[k][1] + 0.01) and np.isclose(s1[k][0], s0[k][0] + 0.02) for k in lat))
show(f"{len(prim)} scaffolds and the trunk inflated the same way",
     all(np.isclose(s1[k][1], s0[k][1] + 0.01) and np.isclose(s1[k][0], s0[k][0] + 0.02) for k in prim)
     and np.isclose(s1["col_trunk"][1], s0["col_trunk"][1] + 0.01))
show(f"{len(fruit)} fruit unchanged (margin is for wood only)", all(s1[k] == s0[k] for k in fruit))
show("env's own lateral geometry is the true size again afterwards (corridor/census/Gazebo unaffected)",
     all("radius" in b and np.isclose(b["radius"], e.FEEDER_RADIUS) and 0.15 <= b["length"] <= 0.30 for b in e.branches))
e.WOOD_MARGIN = 0.0
x = object.__new__(CFE); x.N_POSES = 12; x.WOOD_MARGIN = 0.0; x.RETREAT_DIST = 0.0   # margin only (env-v5 adds |ret, check_retreat)
sig0 = x._census_signature(); x.WOOD_MARGIN = 0.005; sig1 = x._census_signature()
show(f"census cache signature: margin 0 unchanged ({sig0.split('|')[-1]}), margin 0.5 cm separate ({sig1.split('|')[-1]})",
     "|lat2" in sig0 and "wood" not in sig0 and sig1.endswith("|wood0.005"))
show("default margin is the user's 1 cm (final environment, evaluation v4 / training v7)", CFE.WOOD_MARGIN == 0.01)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_experiments.py').read()
show("snapshots/checkpoints every 250 decisions", "SAVE_FREQ = 250" in src)
print("\nALL CHECKS PASSED")
