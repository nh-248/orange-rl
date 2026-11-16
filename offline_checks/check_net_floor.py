"""Offline check of the catch-net study's geometry (2026-11-13, user: find the height the arm never
goes below; ledger R73): the net stand-in box, and the lowest arm point along a joint path."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl import measure_net_floor as M
from orange_rl.vision_model import ur5e_skeleton

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

(c, s) = M.net_box(0.20)
show(f"net stand-in at 20 cm: box from the desk top (z 0) to 0.20 m, centre {tuple(round(v, 3) for v in c)}, size {s}",
     np.isclose(c[2] - s[2] / 2, 0.0) and np.isclose(c[2] + s[2] / 2, 0.20)
     and np.isclose(c[1] - s[1] / 2, M.NET_Y0) and np.isclose(c[1] + s[1] / 2, M.NET_Y1))
show(f"the box starts {M.NET_Y0} m in front of the robot: clear of the base column (radius 0.15 m)", M.NET_Y0 > 0.15)
home = [0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0]          # arm straight up: never over the net area low
low = [1.1309, -0.7937, 0.551, -2.4334, 1.9689, 0.1923]  # a logged in-canopy posture (V2)
show(f"arm straight up: lowest point over the net area = {M.path_lowest([home]):.3f} (inf or high)",
     M.path_lowest([home]) > 0.5)
pts = ur5e_skeleton(np.array(low))[2:]
ref = min(p[2] for a, b in zip(pts[:-1], pts[1:]) for t in np.linspace(0, 1, 6)
          for p in [a + (b - a) * t] if p[1] >= M.NET_Y0)
show(f"in-canopy posture: lowest point {M.path_lowest([low]):.3f} m = the skeleton's own minimum over y >= {M.NET_Y0}",
     np.isclose(M.path_lowest([low]), ref))
show("a path's lowest point is never above either end's (interpolation can only add lower points)",
     M.path_lowest([home, low]) <= min(M.path_lowest([home]), M.path_lowest([low])) + 1e-9)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/measure_net_floor.py').read()
show("study: fresh census per height, plan-only (nothing moves), the net is always removed after each tree",
     "u.CENSUS_CACHE = None" in src and "goal.planning_options.plan_only = True" in src
     and "finally:\n            _publish_net(u, 0.0, add=False)" in src and "_clear_env_net(u)" in src)
show("configuration keys: heights as text, 'env' = the environment's own stepped net (--env-net, R86)",
     M.key(0.2) == '0.2' and M.key('env') == 'env' and 'apron' in M.label('env'))
show("the lowest-point split covers the apron strip (y 0.10-0.25) separately from the net area",
     M.path_lowest([low], y0=M.APRON_Y[0], y1=M.APRON_Y[1]) >= 0 and M.APRON_Y == (0.10, 0.25))
show("the study builds the full-tree env itself and needs no pose selector (2026-11-15 fix: it failed in a "
     "revision without a trained selector)",
     "env = ClusterFullTreeEnv(use_ik_mask=True, with_foliage=True)" in src and "load_low_level(" not in src)
print("ALL PASS")
