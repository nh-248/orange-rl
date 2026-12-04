#!/usr/bin/env python3
"""check_validity_gripper.py -- R88 (user, 2026-11-16): every /check_state_validity request keeps the
planning scene's attached gripper (robot_state.is_diff True). Before 6-R88 the requests carried only the
joint state with is_diff False, so MoveIt dropped the attached gripper and every check was blind to it
(R87; confirmed live: 2 of 9 logged rejected postures are invalid only with is_diff True, gripper vs upper
arm). Real env code, the service stubbed: the request each check sends is captured."""
import sys, types
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import numpy as np
import orange_rl.cluster_full_tree_env as M
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as E
from orange_rl.env_revision import ENV_REVISION

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


sent = []


class Client:
    def wait_for_service(self, timeout_sec=None):
        return True

    def call_async(self, req):
        sent.append(req)
        f = types.SimpleNamespace(result=lambda: types.SimpleNamespace(valid=True, contacts=[]))
        return f


M.rclpy = types.SimpleNamespace(spin_until_future_complete=lambda *a, **k: None, ok=lambda: True)
e = object.__new__(E)
e._state_validity_client = Client()
e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(warn=lambda m: None, info=lambda m: None))

show(f"revision {ENV_REVISION}: the gripper-aware check from 6-R88 on (6-R119 = N11 + N12, camera only)", ENV_REVISION in ("6-R88", "6-R119", "6-R121", "6-R124", "6-R137"))
q = [0.2556, -1.3185, 2.5226, -3.9064, 1.3385, -0.1077]
e._goal_config_valid(q)
r = sent[-1]
show("_goal_config_valid: is_diff True (keeps the attached gripper), joints overridden",
     r.robot_state.is_diff is True and list(r.robot_state.joint_state.position) == q
     and list(r.robot_state.joint_state.name) == list(E.JOINT_NAMES))
show("... and it does not send its own attached objects (the scene's gripper is kept as is)",
     len(r.robot_state.attached_collision_objects) == 0)
e._home_state_valid()
r = sent[-1]
show("_home_state_valid: is_diff True as well", r.robot_state.is_diff is True)
src = open('/home/eue/agri_ws/src/orange_rl/orange_rl/cluster_full_tree_env.py').read()
n_req = src.count("GetStateValidity.Request()")
show(f"every GetStateValidity request in the env sets is_diff True ({n_req} requests)",
     src.count("req.robot_state.is_diff = True") >= n_req and n_req >= 2)
import glob
others = [f for f in glob.glob('/home/eue/agri_ws/src/orange_rl/orange_rl/*.py')
          if 'GetStateValidity.Request()' in open(f).read() and not f.endswith('cluster_full_tree_env.py')]
show(f"no other module builds its own validity request ({others or 'none'})", not others)

print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
