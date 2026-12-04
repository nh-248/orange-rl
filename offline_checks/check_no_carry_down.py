#!/usr/bin/env python3
"""check_no_carry_down.py -- S1 (user, 2026-11-17): the drop-rule sensitivity switch. CARRY_DOWN True
(default) = the R85 release, unchanged; False (set only by run_hier_eval_only.py --no-carry-down) =
release where the retreat ends, straight onto the surface below, no descent planned or charged, high
drops still counted; nothing below -> still carried to the basket. Real env code, MoveIt stubbed.
ORANGE_RL_SRC overrides the source tree (used to test the patch before it is applied)."""
import os, sys, types
SRC = os.environ.get('ORANGE_RL_SRC', '/home/eue/agri_ws/src/orange_rl')
sys.path.insert(0, SRC)
import numpy as np
import orange_rl.cluster_full_tree_env as M
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as E
from orange_rl.env_revision import ENV_REVISION

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


DOWN = (1.0, 0.0, 0.0, 0.0)
OFF = E.GRIPPER_LEN + E.ORANGE_RADIUS + E.GRASP_INSET


def env(fruit_xyz, carry_down=None):
    e = object.__new__(E)
    if carry_down is not None:
        e.CARRY_DOWN = carry_down
    e.TOPOLOGY = "direct"
    e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        info=lambda m: None, warn=lambda m: None, error=lambda m: None))
    e.stats = {}
    e._spawn_stat = lambda k: e.stats.__setitem__(k, e.stats.get(k, 0) + 1)
    e._last_approach_quat = DOWN
    e.tool = np.array(fruit_xyz, float) + np.array([0, 0, OFF])
    e._get_tool0_position = lambda: e.tool.copy()
    e._deposit_joints = np.array(E.DEPOSIT_JOINTS, float)
    e.DEPOSIT_ENABLED = True
    e.descents = []

    def plan(xyz, q, vel, avoid_collisions=True):
        dz = float(e.tool[2] - xyz[2]); e.descents.append(round(dz, 4))
        return ({"dz": dz}, 0.2, 1.5, [np.zeros(6), np.ones(6)])
    e._cartesian_plan = plan
    e._goal_config_valid = lambda s: True

    def execute(res, traj_s):
        e.tool = e.tool - np.array([0, 0, res["dz"]]); return True
    e._cartesian_execute = execute
    e._move_to_joints = lambda q, vel=None: (True, 0.4, 3.0)
    e._post_grasp_retreat = lambda: (True, 0.1, 1.0)
    e.TWO_STAGE = False
    return e


show(f"revision {ENV_REVISION}: the switch is off by default, no bump of its own (6-R88; 6-R119 = N11 + N12, camera only)", ENV_REVISION in ("6-R88", "6-R119", "6-R121", "6-R124", "6-R137"))
show("CARRY_DOWN defaults to True (the R85 rule)", E.CARRY_DOWN is True)

z = E.CATCH_NET_TOP + E.ORANGE_RADIUS + 0.45
e = env([0.0, 0.6, z]); p, t, rel = e._release_direct()
show("default: over the net, drop 0.45 m -> descent 0.16 m, charged (as check_release_direct)",
     abs(rel["descent"] - 0.16) < 1e-6 and t == 1.5 and e.stats.get("release_carry_down") == 1)

e = env([0.0, 0.6, z], carry_down=False); p, t, rel = e._release_direct()
show("CARRY_DOWN False: drop 0.45 m released in place, nothing planned or charged",
     rel["descent"] == 0 and abs(rel["drop"] - 0.45) < 1e-6 and p == 0 and t == 0 and e.descents == [])
show("... counted release_high_drop and release_on_net, no carry-down counters",
     e.stats.get("release_high_drop") == 1 and e.stats.get("release_on_net") == 1
     and "release_carry_down" not in e.stats and "release_carry_down_failed" not in e.stats)

z = E.CATCH_NET_TOP + E.ORANGE_RADIUS + 0.25
e = env([0.0, 0.6, z], carry_down=False); p, t, rel = e._release_direct()
show("CARRY_DOWN False, drop 0.25 m: same as default (no high drop)",
     rel["descent"] == 0 and "release_high_drop" not in e.stats)

e = env([0.0, 0.05, 0.6], carry_down=False); p, t, rel = e._release_direct()
show("CARRY_DOWN False, nothing below: still carried to the basket",
     rel["to_basket"] is True and e.stats.get("release_to_basket") == 1)

z = E.CATCH_NET_TOP + E.ORANGE_RADIUS + 0.45
e = env([0.0, 0.6, z], carry_down=False); E._after_pick(e)
show("_after_pick, CARRY_DOWN False: retreat time only (1.0 s), plan 0.1 s",
     abs(e._last_deposit["retreat_s"] - 1.0) < 1e-9 and abs(e._last_deposit["plan_s"] - 0.1) < 1e-9)

src = open(os.path.join(SRC, 'orange_rl', 'run_hier_eval_only.py')).read()
show("eval script: --no-carry-down refused without --direct",
     "if NO_CARRY_DOWN and not DIRECT:" in src)
show("eval script: own folder tag _nocarrydown and META carry_down False (default records stay valid)",
     "('_nocarrydown' if NO_CARRY_DOWN else '')" in src and "META['carry_down'] = False" in src)
show("eval script: sets env.unwrapped.CARRY_DOWN = False and flags the run NOT FOR TRAINING",
     "env.unwrapped.CARRY_DOWN = False" in src and "[no carry-down] NOT FOR TRAINING" in src)
others = [f for f in os.listdir(os.path.join(SRC, 'orange_rl')) if f.endswith('.py')
          and 'CARRY_DOWN = False' in open(os.path.join(SRC, 'orange_rl', f)).read()
          and f != 'run_hier_eval_only.py']
show(f"nothing else turns the carry-down off ({others or 'none'})", not others)

print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
