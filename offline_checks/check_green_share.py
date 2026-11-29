#!/usr/bin/env python3
"""check_green_share.py -- N8 (user 2026-11-18: "grade the tree overall in difficulty level ... how much
'green' is there in front of it"), 6-R119: green_share = leaf pixels / crown pixels at the first look.
  1. synthetic scenes: a wall of leaves in front of a branch -> ~1; no leaves -> 0; the arm is not crown;
     background (nothing hit, or beyond the depth window) is not crown.
  2. the ray grid is the D435i colour image (848 x 480, every 8 px), inside the camera's field of view.
  3. real offline trees: values in (0, 1), deterministic, ~0.5 s per tree.
  4. output only: _first_look_green writes percept keys and nothing else; no decision reads them.
Real code, no ROS services."""
import ast
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'offline_checks'))
import numpy as np
from orange_rl import vision_model as vm

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


cam = vm.GlobalCamera(position=(0.0, 0.0, 0.5), tilt_deg=0.0, pan_deg=0.0)       # looks along +y
R = 0.0325
# a vertical trunk 1 m ahead, a big fruit beside it
wood = (np.array([[0.0, 1.0, 0.0]]), np.array([[0.0, 1.0, 1.0]]), np.array([0.05]))
fruit = np.array([[0.15, 1.0, 0.5]])
g0 = cam.green_share(wood, None, fruit, R)
show(f"no leaves: green share 0 (crown rays {g0['crown_rays']}: wood {g0['wood_rays']}, fruit {g0['fruit_rays']})",
     g0["green_share"] == 0.0 and g0["crown_rays"] > 0 and g0["wood_rays"] > 0 and g0["fruit_rays"] > 0)
# a dense grid of leaves 0.5 m ahead covering the whole view
xs, zs = np.meshgrid(np.arange(-1.0, 1.01, 0.05), np.arange(-0.5, 1.51, 0.03))
n = xs.size
fol = vm.Foliage(centre=np.stack([xs.ravel(), np.full(n, 0.6), zs.ravel()], 1),
                 normal=np.tile([0.0, 1.0, 0.0], (n, 1)), major=np.tile([1.0, 0.0, 0.0], (n, 1)), a=0.05, b=0.025)
g1 = cam.green_share(wood, fol, fruit, R)
show(f"a wall of leaves in front: green share {g1['green_share']:.2f} (> 0.95)", g1["green_share"] > 0.95)
arm = np.array([[0.0, 0.3, 0.3], [0.0, 0.3, 0.5]])                               # a short link 0.3 m ahead, lower half
g2 = cam.green_share(wood, None, fruit, R, arm=arm, arm_radius=0.07)
show(f"the arm in front is not crown ({g2['arm_rays']} arm rays; crown {g2['crown_rays']} < {g0['crown_rays']})",
     g2["arm_rays"] > 0 and g2["crown_rays"] < g0["crown_rays"] and g2["green_share"] == 0.0)
far = (np.array([[0.0, 4.0, 0.0]]), np.array([[0.0, 4.0, 1.0]]), np.array([0.05]))
g3 = cam.green_share(far, None, None, R)
show("wood beyond the depth window (4 m > 3 m) is background: no crown, share undefined (nan)",
     g3["crown_rays"] == 0 and np.isnan(g3["green_share"]))
show(f"ray grid = D435i colour image {vm.GlobalCamera.IMAGE_WH} every 8 px -> {g0['rays']} rays",
     vm.GlobalCamera.IMAGE_WH == (848, 480) and g0["rays"] == 106 * 60)
# every ray inside the field of view
c2 = vm.GlobalCamera()
W, H = c2.IMAGE_WH
u = np.array([4, W - 4]); v = np.array([4, H - 4])
x = np.tan(c2.hfov / 2) * (2 * u / W - 1); y = np.tan(c2.vfov / 2) * (2 * v / H - 1)
corner = c2.c + 2.0 * (c2.forward + x[1] * c2.right + y[1] * c2.down)
show("corner pixel rays fall inside the field of view", c2.in_view(corner[None])[0])

from sample_tree_distribution import make_env
vals, t0 = [], time.time()
for sd in (9000, 9001, 9002, 9003, 9004, 9005):
    e = make_env(sd); e._spawn_cluster()
    g = vm.tree_geometry(e)
    fo = vm.generate_foliage(g["laterals"], g["scaffolds"], g["fruit"], R, sd)
    arm = vm.ur5e_skeleton(np.array(e.HOME_JOINTS, float))
    a = vm.GlobalCamera().green_share(g["wood"], fo, g["fruit"], R, arm=arm)
    b = vm.GlobalCamera().green_share(g["wood"], fo, g["fruit"], R, arm=arm)
    vals.append((a["green_share"], a == b))
dt = (time.time() - t0) / 12
show(f"6 real trees: green share {', '.join(f'{v:.2f}' for v, _ in vals)} in (0, 1), deterministic, {dt:.2f} s per call",
     all(0 < v < 1 and same for v, same in vals) and dt < 3)

src = open(os.path.join(REPO, 'orange_rl/cluster_full_tree_perception_env.py')).read()
fn = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == '_first_look_green'][0]
writes = [t for n in ast.walk(fn) if isinstance(n, (ast.Assign, ast.AugAssign)) for t in
          (n.targets if isinstance(n, ast.Assign) else [n.target])]
attrs = [w for w in writes if isinstance(w, ast.Attribute)]
calls = {n.func.attr for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
show("_first_look_green assigns no attribute and only updates percept (output only)",
     not attrs and 'update' in calls and 'percept' in ast.dump(fn))
reads = [l for l in src.splitlines() if 'green_share' in l and 'percept' in l and 'update' not in l
         and not l.strip().startswith('#')]
show("no decision code reads green_share", not reads)

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
