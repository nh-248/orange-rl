"""Offline check of the fruit clearance (2026-10-25; decision rule, results ledger R29): 0 in the
full-knowledge env (env-v5 unchanged), 0.005 m in the perception env; applied to the MoveIt fruit
spheres and the corridor check; the census signature and cache file keep the variants apart."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
sys.argv = [sys.argv[0]]
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as CFE
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv as CPE

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

show("full knowledge: no fruit clearance (env-v5 unchanged); perception: 0.5 cm",
     CFE.FRUIT_MARGIN == 0.0 and CPE.FRUIT_MARGIN == 0.005)
def sig(cls):
    x = object.__new__(cls)
    x.APPROACH_FRAME, x.APPROACH_ROLL, x.GRIPPER_LEN, x.GRASP_INSET, x.N_POSES, x.TWO_STAGE = \
        "world", "fingers_horizontal", 0.144, 0.02, 12, False
    return x._census_signature()
show(f"census signatures differ: full '{sig(CFE).split('|')[-1]}', perception '{sig(CPE).split('|')[-1]}'",
     sig(CFE).endswith("|wood0.01") and sig(CPE).endswith("|wood0.01|fruit0.005"))
c = object.__new__(CPE)
fruit = np.array([0.3, 0.6, 0.8]); other = np.array([0.3 + 0.05 + CPE.ORANGE_RADIUS + 0.003, 0.5, 0.8])   # env-v6: radius from the env
c.orange_position, c.TWO_STAGE, c.CORRIDOR_SKIP_OWN_BRANCHES, c.target_idx = fruit, False, False, None
c.GRIPPER_ENVELOPE = False   # this geometry tests the margin on the old tube rule; the envelope adds the
                             # same margin to the neighbour's radius (gripper_model.envelope_blocked, R56)
c.primary_branches, c.trunk, c.branches = [], None, []
c.oranges = [dict(pos=fruit, picked=False), dict(pos=other, picked=False)]
c._current_orange = lambda: c.oranges[0]
pose = np.array([0.3, 0.396, 0.8])
c.FRUIT_MARGIN = 0.0
clear0 = c._corridor_clear(pose)
c.FRUIT_MARGIN = 0.005
show("corridor: a neighbour 3 mm outside the old clearance passes at 0, is blocked with 0.5 cm",
     clear0 and not c._corridor_clear(pose))
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_orange_approach_env.py').read()
show("MoveIt fruit spheres get the clearance (radius from the env since env-v6)",
     'shape.dimensions = [float(self.ORANGE_RADIUS) + float(getattr(self, "FRUIT_MARGIN", 0.0))]' in src)
src2 = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py').read()
show("own census file per variant (perception never overwrites the full-knowledge cache; the "
     "topology does not change the census, so --direct shares it, 2026-10-31)",
     "f'census_cache_eval{_V}{_CENSUS_TAG}.json'" in src2
     and "('_perception' if PERCEPTION else '')" in src2.split("_CENSUS_TAG = ")[1].split("\n")[0])
print("\nALL CHECKS PASSED")
