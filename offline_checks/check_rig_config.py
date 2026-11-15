"""Offline check of the configurable camera mount (2026-10-25, user request): the global camera is
read from config/rig.yaml (or $ORANGE_RL_RIG) whenever a GlobalCamera is built with default
arguments; missing file -> the adopted mount (R18); explicit arguments still win; the MoveIt camera
box follows the file."""
import os, sys, tempfile
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
from orange_rl import vision_model as vm

def show(msg, cond):
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    assert cond

m = vm.camera_mount()
show(f"config/rig.yaml read ({m['source']}): position {m['position']}, tilt {m['tilt_deg']}, pan {m['pan_deg']}",
     m['source'].endswith('config/rig.yaml') and m['position'] == (-0.985, 0.174, 0.15)
     and m['tilt_deg'] == 30.0 and m['pan_deg'] == -65.0)          # R80 mount (6-R79)
tmp = os.path.join(tempfile.mkdtemp(), 'rig.yaml')
open(tmp, 'w').write("global_camera:\n  position: [0.0, -0.7, 0.07]\n  tilt_deg: 30\n  pan_deg: 0\n")
os.environ['ORANGE_RL_RIG'] = tmp
c = vm.GlobalCamera()
show("ORANGE_RL_RIG -> a different mount without touching code (behind the robot, tilt 30, no pan)",
     np.allclose(c.c, [0.0, -0.7, 0.07]) and c.tilt_deg == 30 and c.pan_deg == 0
     and np.allclose(c.forward, [0.0, np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))]))
show("field of view not in the file -> default 69.4 x 42.5", np.isclose(np.rad2deg(c.hfov), 69.4))
c2 = vm.GlobalCamera((1.0, 2.0, 3.0), 10, 5)
show("explicit arguments still override the file", np.allclose(c2.c, [1, 2, 3]) and c2.tilt_deg == 10)
os.environ['ORANGE_RL_RIG'] = os.path.join(tempfile.mkdtemp(), 'missing.yaml')
show("missing file -> fallback to the adopted mount (R80)", vm.camera_mount()['source'] == 'fallback'
     and vm.camera_mount()['position'] == (-0.985, 0.174, 0.15))
del os.environ['ORANGE_RL_RIG']
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_env.py').read()
show("the MoveIt camera box uses the current rig file", "MOUNT_POSITION = camera_mount()['position']" in src)
src2 = open('/home/eue/agri_ws/src/orange_rl/orange_rl/run_hier_eval_only.py').read()
show("perception evaluations store the mount in their results (META camera_mount)", "META['camera_mount'] = _camera_mount()" in src2)
print("\nALL CHECKS PASSED")
