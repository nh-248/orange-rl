#!/usr/bin/env python3
"""check_foliage_gazebo.py -- the leaves drawn in Gazebo are the camera model's leaves (2026-11-03).

vision_model.foliage_sdf() turns the camera model's Foliage into one static, visual-only Gazebo
model. This check parses that SDF, rebuilds every leaf outline from its <pose> (SDF roll-pitch-
yaw) and <polyline>, and compares it with the ellipse the camera model tests rays against.
Offline: no ROS, no Gazebo.
"""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from orange_rl import vision_model as vm  # noqa: E402

ok = True


def check(cond, msg):
    global ok
    print(('PASS  ' if cond else 'FAIL  ') + msg)
    ok &= bool(cond)


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


# a small synthetic tree: three laterals, two scaffolds, four fruit
lat = [(np.array([0.1, 0.5, 0.6]), np.array([0.3, 0.7, 0.8])),
       (np.array([-0.2, 0.6, 0.7]), np.array([-0.4, 0.8, 0.9])),
       (np.array([0.0, 0.7, 0.9]), np.array([0.1, 0.9, 1.1]))]
scaff = [(np.array([0.0, 0.6, 0.3]), np.array([0.1, 0.6, 0.7])),
         (np.array([0.0, 0.6, 0.3]), np.array([-0.1, 0.65, 0.75]))]
fruit = np.array([[0.25, 0.65, 0.72], [-0.35, 0.75, 0.82], [0.05, 0.85, 1.0], [0.2, 0.55, 0.65]])
fol = vm.generate_foliage(lat, scaff, fruit, 0.04, seed=11)
n_pts, thick = 10, 0.001
sdf = vm.foliage_sdf(fol, n_points=n_pts, thickness=thick)
root = ET.fromstring(sdf)
model = root.find('model')
vis = model.findall('./link/visual')

check(len(fol) > 50, f'synthetic tree has a realistic number of leaves ({len(fol)})')
check(len(vis) == len(fol), f'one Gazebo visual per camera-model leaf ({len(vis)} = {len(fol)})')
check(model.find('static').text == 'true', 'the foliage model is static')
check(not root.findall('.//collision'), 'no <collision> anywhere: leaves never touch the arm')
check(all(v.find('geometry/polyline') is not None for v in vis), 'every leaf is a polyline (thin extruded ellipse)')

# rebuild each outline in the world and compare with the camera model's ellipse
err_out, err_plane, err_centre = 0.0, 0.0, 0.0
th = np.arange(n_pts) * 2 * np.pi / n_pts
for k, v in enumerate(vis):
    pose = np.array([float(t) for t in v.find('pose').text.split()])
    R = rot_rpy(*pose[3:])
    pts2 = np.array([[float(t) for t in p.text.split()] for p in v.findall('geometry/polyline/point')])
    h = float(v.find('geometry/polyline/height').text)
    mid = np.c_[pts2, np.full(len(pts2), h / 2)]            # mid-thickness of the extrusion
    world = pose[:3] + mid @ R.T
    expect = (fol.centre[k] + np.outer(fol.a * np.cos(th), fol.major[k])
              + np.outer(fol.b * np.sin(th), fol.minor[k]))
    err_out = max(err_out, np.abs(world - expect).max())
    err_plane = max(err_plane, np.abs((world - fol.centre[k]) @ fol.normal[k]).max())
    err_centre = max(err_centre, np.linalg.norm(world.mean(0) - fol.centre[k]))
check(err_out < 1e-4, f'every drawn outline lies on the camera-model ellipse (max error {err_out*1e3:.3f} mm)')
check(err_plane < 1e-4, f'every drawn leaf lies in the camera-model leaf plane (max {err_plane*1e3:.3f} mm)')
check(err_centre < 1e-4, f'every drawn leaf is centred on the camera-model leaf (max {err_centre*1e3:.3f} mm)')

# a ray that the camera model says is blocked by a leaf passes through the drawn leaf
cam = np.array([0.0, 0.0, 0.5])
k = 0
target = fol.centre[k] + (fol.centre[k] - cam) * 0.2            # just behind leaf 0, on the same line
check(bool(vm.leaves_block(cam, target[None], fol)[0]), 'camera ray through a leaf centre is blocked by the model')
print(f'\nSDF size {len(sdf)/1024:.0f} KB for {len(fol)} leaves')
print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
sys.exit(0 if ok else 1)
