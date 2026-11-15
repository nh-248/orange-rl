"""Offline check of the catch net in the environment (env revision 6-R79, 2026-11-15; user: "yes add the
catch net, need a fully realistic system"; ledger R76 -> R79): geometry, the scene builder adds it in
both cycles, and the robot's fixed poses and the fruit stay clear of it."""
import sys, inspect
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as C
from orange_rl.env_revision import ENV_REVISION
from orange_rl.vision_model import ur5e_skeleton

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

e = object.__new__(C)
(c, s) = e.catch_net_box()
top = C.CATCH_NET_TOP + C.CATCH_NET_MARGIN
show(f"revision {ENV_REVISION} (bumped for the net, R79)", ENV_REVISION == "6-R79")
show(f"net on by default; real top {C.CATCH_NET_TOP} m + margin {C.CATCH_NET_MARGIN} m -> MoveIt box from z 0 to {top:.2f} m",
     C.CATCH_NET and np.isclose(c[2] - s[2] / 2, 0.0) and np.isclose(c[2] + s[2] / 2, 0.25))
show(f"footprint x {C.CATCH_NET_X}, y {C.CATCH_NET_Y}: in front of the robot base (column radius {C.ROBOT_COLUMN_RADIUS} m)",
     np.isclose(c[0] - s[0] / 2, C.CATCH_NET_X[0]) and np.isclose(c[1] + s[1] / 2, C.CATCH_NET_Y[1])
     and C.CATCH_NET_Y[0] > C.ROBOT_COLUMN_RADIUS)
src = inspect.getsource(C._update_planning_scene)
show("the planning scene adds it (every reset and scene refresh), for basket and fruit to fruit alike",
     "self._add_catch_net_to_scene()" in src and "TOPOLOGY" not in src.split("_add_catch_net_to_scene")[0].split("_add_basket_to_scene")[-1])
dep = C.DEPOSIT_TOOL0
show(f"the deposit pose (tool0 {tuple(dep)}) is outside the net box (y < {C.CATCH_NET_Y[0]} or z > {top:.2f})",
     dep[1] < C.CATCH_NET_Y[0] or dep[2] > top)
def lowest_over_net(q):
    pts = ur5e_skeleton(np.asarray(q, float))[2:]
    zs = [p[2] for a, b in zip(pts[:-1], pts[1:]) for t in np.linspace(0, 1, 11) for p in [a + (b - a) * t]
          if C.CATCH_NET_X[0] <= p[0] <= C.CATCH_NET_X[1] and C.CATCH_NET_Y[0] <= p[1] <= C.CATCH_NET_Y[1]]
    return min(zs) if zs else np.inf
for name, q in (("home", C.HOME_JOINTS), ("deposit / park", C.DEPOSIT_JOINTS)):
    lo = lowest_over_net(q)
    show(f"{name} posture: arm centre-line over the net area lowest {lo:.3f} m (above the box top {top:.2f} m + 4.5 cm tube)",
         lo > top + 0.045)
import json
v = json.load(open('/home/eue/agri_ws/experiment_results/env6-R61/census_cache_eval_v6.json'))['trees']
z = np.array([p[2] for t in v.values() for p in t['pos']])
show(f"no fruit of the 30 validation trees hangs inside the net box (lowest fruit {z.min():.2f} m)", z.min() - 0.0325 > top)
print("ALL PASS")
