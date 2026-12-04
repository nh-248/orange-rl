#!/usr/bin/env python3
"""check_release_direct.py -- R85 (user, 2026-11-15): releasing the fruit. Fruit to fruit: drop <= 0.30 m
onto the catching surface below (net 0.20 / apron 0.05 / basket floor 0.0, real tops); carry down first
(validated straight descent, full then half), or carry to the basket when nothing is below; basket
cycle unchanged. Real env code, MoveIt stubbed."""
import sys
sys.path.insert(0, '/home/eue/agri_ws/src/orange_rl')
import types
import numpy as np
from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv as E
from orange_rl.env_revision import ENV_REVISION

ok_all = True


def show(msg, cond):
    global ok_all
    print(f"{'PASS' if cond else 'FAIL'}  {msg}")
    ok_all &= bool(cond)


DOWN = (1.0, 0.0, 0.0, 0.0)            # tool z pointing down
OFF = E.GRIPPER_LEN + E.ORANGE_RADIUS + E.GRASP_INSET


def env(fruit_xyz, valid=lambda dz: True, carry_ok=True, topology="direct"):
    e = object.__new__(E)
    e.TOPOLOGY = topology
    e._node = types.SimpleNamespace(get_logger=lambda: types.SimpleNamespace(
        info=lambda m: None, warn=lambda m: None, error=lambda m: None))
    e.stats = {}
    e._spawn_stat = lambda k: e.stats.__setitem__(k, e.stats.get(k, 0) + 1)
    e._last_approach_quat = DOWN
    e.tool = np.array(fruit_xyz, float) + np.array([0, 0, OFF])     # tool0 above the fruit (gripper down)
    e._get_tool0_position = lambda: e.tool.copy()
    e._deposit_joints = np.array(E.DEPOSIT_JOINTS, float)
    e.DEPOSIT_ENABLED = True
    e.descents = []

    def plan(xyz, q, vel, avoid_collisions=True):
        dz = float(e.tool[2] - xyz[2])
        e.descents.append(round(dz, 4))
        return ({"dz": dz}, 0.2, 1.5, [np.zeros(6), np.ones(6)])
    e._cartesian_plan = plan
    e._goal_config_valid = lambda s: valid(e.descents[-1])

    def execute(res, traj_s):
        e.tool = e.tool - np.array([0, 0, res["dz"]])
        return True
    e._cartesian_execute = execute
    e._move_to_joints = lambda q, vel=None: (carry_ok, 0.4, 3.0)
    e._post_grasp_retreat = lambda: (True, 0.1, 1.0)
    e.TWO_STAGE = False
    return e


show(f"revision {ENV_REVISION} (R85 release; then 6-R88; current 6-R119 = N11 + N12, camera only); MAX_DROP 0.30 m", ENV_REVISION in ("6-R85", "6-R88", "6-R119", "6-R121", "6-R124", "6-R137") and E.MAX_DROP == 0.30)

# held fruit geometry
e = env([0.0, 0.6, 0.70])
c, q = e._held_fruit_centre()
show("held fruit centre = tool0 + tool z * (gripper length + radius + inset) (gripper down -> below the flange)",
     np.allclose(c, [0.0, 0.6, 0.70], atol=1e-6))

# 1. over the net, drop already <= 0.30
z = E.CATCH_NET_TOP + E.ORANGE_RADIUS + 0.25
e = env([0.0, 0.6, z]); p, t, rel = e._release_direct()
show("over the net, drop 0.25 m: released in place, no descent",
     rel["surface"] == "net" and abs(rel["drop"] - 0.25) < 1e-6 and rel["descent"] == 0 and p == 0 and t == 0
     and e.stats.get("release_on_net") == 1 and "release_high_drop" not in e.stats)

# 2. over the net, drop 0.45 -> full descent to 0.29
z = E.CATCH_NET_TOP + E.ORANGE_RADIUS + 0.45
e = env([0.0, 0.6, z]); p, t, rel = e._release_direct()
show("over the net, drop 0.45 m: straight descent of 0.16 m (to 0.29 m), time charged",
     abs(rel["descent"] - 0.16) < 1e-6 and abs(rel["drop"] - 0.29) < 1e-6 and t == 1.5 and abs(p - 0.2) < 1e-9
     and e.stats.get("release_carry_down") == 1 and "release_high_drop" not in e.stats)

# 3. full descent invalid, half valid -> high drop counted
e = env([0.0, 0.6, z], valid=lambda dz: dz < 0.1); p, t, rel = e._release_direct()
show("full descent blocked, half (0.08 m) valid: drop 0.37 m, counted as a high drop",
     abs(rel["descent"] - 0.08) < 1e-6 and abs(rel["drop"] - 0.37) < 1e-6 and e.descents == [0.16, 0.08]
     and e.stats.get("release_high_drop") == 1 and abs(p - 0.4) < 1e-9)

# 4. both blocked
e = env([0.0, 0.6, z], valid=lambda dz: False); p, t, rel = e._release_direct()
show("both descents blocked: released from where it is (0.45 m), carry_down_failed + high drop",
     rel["descent"] == 0 and abs(rel["drop"] - 0.45) < 1e-6 and t == 0
     and e.stats.get("release_carry_down_failed") == 1 and e.stats.get("release_high_drop") == 1)

# 5. over the apron (lower surface)
ax = -0.4
z = E.CATCH_APRON_TOP + E.ORANGE_RADIUS + 0.35
e = env([ax, 0.15, z]); p, t, rel = e._release_direct()
show("over the apron (real top 0.05 m), drop 0.35 m: descent 0.06 m, released on the apron",
     rel["surface"] == "apron" and abs(rel["descent"] - 0.06) < 1e-6 and e.stats.get("release_on_apron") == 1)

# 6. over the basket footprint (fruit to fruit)
bc = E.BASKET_CENTER
e = env([bc[0], bc[1], 0.45]); p, t, rel = e._release_direct()
show("over the basket's footprint: lands in the basket, drop measured to its floor",
     rel["surface"] == "basket" and e.stats.get("release_on_basket") == 1)

# 7. nothing below -> carry to the basket
e = env([0.0, 0.05, 0.6]); p, t, rel = e._release_direct()
show("no catching surface below (y 0.05 m, in front of the base): carried to the basket",
     rel["to_basket"] is True and rel["c_traj"] == 3.0 and e.stats.get("release_to_basket") == 1)
e = env([0.0, 0.05, 0.6], carry_ok=False); p, t, rel = e._release_direct()
show("... carry fails: counted release_to_basket_failed (as the basket cycle's failed delivery)",
     rel["to_basket"] is False and e.stats.get("release_to_basket_failed") == 1)

# 8. _after_pick: time ends up in _last_deposit and _primitive_dt
z = E.CATCH_NET_TOP + E.ORANGE_RADIUS + 0.45
e = env([0.0, 0.6, z]); E._after_pick(e)
dep = e._last_deposit
show("_after_pick (direct): retreat 1.0 s + descent 1.5 s in retreat_s, plans 0.1 + 0.2 s, no carry",
     abs(dep["retreat_s"] - 2.5) < 1e-9 and abs(dep["plan_s"] - 0.3) < 1e-9 and dep["traj_s"] == 0.0
     and dep["release"]["surface"] == "net" and e.stats.get("release_in_place") == 1)
e = env([0.0, 0.05, 0.6]); E._after_pick(e)
dep = e._last_deposit
show("_after_pick (direct), nothing below: the carry is charged like the basket's (traj_s at DEPOSIT_VEL)",
     dep["traj_s"] == 3.0 and abs(dep["plan_s"] - 0.5) < 1e-9 and dep["ok"] is True and "release_in_place" not in e.stats)

# 9. basket cycle unchanged
e = env([0.0, 0.6, 0.8], topology="basket"); e.RECOVERY_DISTS = ()
E._after_pick(e)
show("basket cycle: carried to the deposit pose as before, no release logic",
     e.stats.get("deposit_ok") == 1 and "release" not in e._last_deposit and not e.descents)

# 10. the basket already complies: fruit bottom at the deposit pose
bottom = E.DEPOSIT_TOOL0[2] - OFF - E.ORANGE_RADIUS
floor = E.BASKET_CENTER[2] - E.BASKET_SIZE[2] / 2
show(f"basket: held fruit bottom {100 * bottom:.1f} cm, {100 * (bottom - floor):.1f} cm above the empty floor (<= 30)",
     bottom - floor <= E.MAX_DROP)

print("\nALL PASS" if ok_all else "\nSOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
