"""Offline check of the catch net (and its low apron, R85) in the environment (env revision 6-R79, 2026-11-15; user: "yes add the
catch net, need a fully realistic system"; ledger R76 -> R79): geometry, the scene builder adds it in
both cycles, and the robot's fixed poses and the fruit stay clear of it."""
import sys, inspect
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repo next to this check (worktree-safe)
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
show(f"revision {ENV_REVISION} (net R79, release + stepped net R85, gripper-aware validity R88; R119 = N11 + N12, camera only)", ENV_REVISION in ("6-R119", "6-R121", "6-R124", "6-R137"))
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

# the low apron (R85; user: "the stepped padded net")
boxes = e.catch_apron_boxes()
atop = C.CATCH_APRON_TOP + C.CATCH_NET_MARGIN
bx0 = C.BASKET_CENTER[0] - C.BASKET_SIZE[0] / 2; bx1 = C.BASKET_CENTER[0] + C.BASKET_SIZE[0] / 2
show(f"apron: {len(boxes)} MoveIt boxes, y {C.CATCH_APRON_Y}, real top {C.CATCH_APRON_TOP} m -> MoveIt top {atop:.2f} m, "
     f"cut out around the basket (x {bx0:.2f}-{bx1:.2f} + {C.CATCH_APRON_GAP} m)",
     len(boxes) == 2 and all(np.isclose(c[2] + sz[2] / 2, atop) and np.isclose(c[1] - sz[1] / 2, C.CATCH_APRON_Y[0])
                             for c, sz in boxes)
     and all(c[0] + sz[0] / 2 <= bx0 - C.CATCH_APRON_GAP + 1e-6 or c[0] - sz[0] / 2 >= bx1 + C.CATCH_APRON_GAP - 1e-6
             for c, sz in boxes))
src2 = inspect.getsource(C._add_catch_net_to_scene)
show("the scene adds the apron boxes with the main net (ids catch_net_apron_<k>)",
     'catch_net_apron_' in src2 and 'self.catch_apron_boxes()' in src2)
show("catch_surface: net 0.20 under the main net, apron 0.05 in front of it, basket floor 0.0 over the basket, "
     "None (a miss) next to the robot or outside",
     e.catch_surface(0.0, 0.6) == ('net', 0.20) and e.catch_surface(-0.3, 0.15) == ('apron', 0.05)
     and e.catch_surface(0.45, 0.15) == ('basket', 0.0) and e.catch_surface(0.0, 0.05) is None
     and e.catch_surface(0.9, 0.6) is None)
def lowest_over(q, x0, x1, y0, y1):
    pts = ur5e_skeleton(np.asarray(q, float))[2:]
    zs = [p[2] for a, b in zip(pts[:-1], pts[1:]) for t in np.linspace(0, 1, 11) for p in [a + (b - a) * t]
          if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]
    return min(zs) if zs else np.inf
for name, q in (("home", C.HOME_JOINTS), ("deposit / park", C.DEPOSIT_JOINTS)):
    lo = min(lowest_over(q, c[0] - sz[0] / 2, c[0] + sz[0] / 2, c[1] - sz[1] / 2, c[1] + sz[1] / 2) for c, sz in boxes)
    show(f"{name} posture: arm centre-line over the apron lowest {lo:.3f} m (> MoveIt top {atop:.2f} m + 4.5 cm tube)",
         lo > atop + 0.045)
cs = [e.catch_surface(p[0], p[1]) for t in v.values() for p, ik in zip(t['pos'], t['ik']) if any(ik)]
miss = np.mean([c is None for c in cs]); on = {k: np.mean([c is not None and c[0] == k for c in cs]) for k in ('net', 'apron', 'basket')}
show(f"reachable fruit of the 30 validation trees above a catching surface: net {100 * on['net']:.0f}%, apron "
     f"{100 * on['apron']:.0f}%, basket {100 * on['basket']:.0f}%, none {100 * miss:.1f}% (R82: ~2.6% with the edge at y 0.10)",
     miss < 0.06)
print("ALL PASS")
