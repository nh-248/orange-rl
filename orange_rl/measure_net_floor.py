#!/usr/bin/env python3
"""
measure_net_floor.py -- what a catch net under the canopy costs in reachability, and how low the
arm's planned motions go (2026-11-13, user: "there must be a height where the arm doesn't go
below, we need to figure it out"; results ledger R73 -> this study).

R73 found that the ELBOW, not the gripper, sets the limit: with MoveIt's only floor at the desk top,
the elbow folds down to 4 cm above the desk in front of the robot. A net under the canopy must
therefore be a collision object in MoveIt, and the planner then keeps the arm above it. This study
measures the cost BEFORE any environment change (pattern of measure_wood_margin.py, R23):

For each validation tree (reset seeds 9000-9029, same trees as V1/V2), built once, and for each net
height h (top of the net above the desk top = robot base plane):
  * a solid box from the desk top up to h is added to MoveIt's planning scene under the canopy
    (x in NET_X, y from NET_Y0 to NET_Y1: in front of the robot, clear of its base), standing in for
    the net (the arm can never pass under a net anyway). Gazebo, the tree and the fruit are unchanged.
  * the reachability census is re-run (IK with collision checking against the scene, wood-clear
    corridor): reachable fruit, IK-feasible approach poses;
  * PLAN-ONLY check (nothing moves): for each fruit reachable at that height, its first feasible
    pose's IK goal is planned from the start posture with the shared planner settings; recorded:
    plan success, and the LOWEST point of the arm (centre-line, vision_model.ur5e_skeleton, sampled
    along every link) along the planned path, in front of the robot (y >= NET_Y0).
h = 0 means no net (today's scene). Results: <results folder>/net_floor_study.json, per tree and
height; summary printed at the end. The planning scene is restored (net removed) after every tree.

Needs Gazebo + MoveIt (run under scripts/supervise.sh). About 1.5-2 h for 30 trees x 5 heights.
Measurement only: no environment default changes, so no ENV_REVISION bump. A net adopted from this
study WILL change the environment (a new collision object) and then needs a revision bump.

    python3 measure_net_floor.py [--heights 0,0.10,0.15,0.20,0.25] [--trees 30] [--no-plans]
    python3 measure_net_floor.py --env-net   # R86: bare desk vs the environment's OWN stepped net
                                             # (main net + low apron, R85); -> net_floor_study_envnet.json
"""
import os
import sys
import json
import time

import numpy as np

ENV_NET = '--env-net' in sys.argv          # R86: bare desk vs the env's OWN stepped net (R85)
HEIGHTS = ([0.0, 'env'] if ENV_NET else
           [float(v) for v in sys.argv[sys.argv.index('--heights') + 1].split(',')]
           if '--heights' in sys.argv else [0.0, 0.10, 0.15, 0.20, 0.25])
APRON_Y = (0.10, 0.25)         # the apron strip, for the lowest-point split under --env-net


def key(h):
    """Result key of a configuration: the height as text, or 'env' (the env's own net)."""
    return h if isinstance(h, str) else f'{h:g}'


def label(h):
    return 'env net (main, real top 20 cm + apron, real top 5 cm)' if h == 'env' else f'net top {100 * h:4.0f} cm'
N_TREES = int(sys.argv[sys.argv.index('--trees') + 1]) if '--trees' in sys.argv else 30
PLANS = '--no-plans' not in sys.argv
NET_ID = 'catch_net_study'
NET_X = (-0.75, 0.75)          # m, sideways extent (reachable fruit x -0.59..0.60, R73 census)
NET_Y0, NET_Y1 = 0.25, 1.25    # m, from in front of the robot base to behind the trunk (y 0.70-0.80)


def net_box(h):
    """(centre xyz, size xyz) of the net stand-in: a box from the desk top (z = 0) up to h."""
    cx, cy = 0.5 * (NET_X[0] + NET_X[1]), 0.5 * (NET_Y0 + NET_Y1)
    return (cx, cy, 0.5 * h), (NET_X[1] - NET_X[0], NET_Y1 - NET_Y0, h)


def path_lowest(path, y0=NET_Y0, step=0.05, y1=np.inf):
    """Lowest z of the arm's centre-line (shoulder knuckle onward) along a joint path, over the
    region in front of the robot (y0 <= y < y1); inf if the path never reaches that region."""
    from orange_rl.vision_model import ur5e_skeleton
    best = np.inf
    pts = [np.asarray(q, dtype=float) for q in path]
    for q0, q1 in zip(pts[:-1], pts[1:]) if len(pts) > 1 else [(pts[0], pts[0])]:
        n = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / step)))
        for k in range(n + 1):
            s = ur5e_skeleton(q0 + (q1 - q0) * k / n)[2:]
            for a, b in zip(s[:-1], s[1:]):
                for t in np.linspace(0.0, 1.0, 6):
                    p = a + (b - a) * t
                    if y0 <= p[1] < y1 and p[2] < best:
                        best = float(p[2])
    return best


def _publish_net(u, h, add=True, obj_id=NET_ID):
    from moveit_msgs.msg import PlanningScene, CollisionObject
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose
    scene = PlanningScene(); scene.is_diff = True
    obj = CollisionObject(); obj.header.frame_id = 'base_link'; obj.id = obj_id
    if add and h > 0:
        (cx, cy, cz), (sx, sy, sz) = net_box(h)
        shape = SolidPrimitive(); shape.type = SolidPrimitive.BOX; shape.dimensions = [sx, sy, sz]
        p = Pose(); p.position.x, p.position.y, p.position.z = cx, cy, cz; p.orientation.w = 1.0
        obj.primitives.append(shape); obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
    else:
        obj.operation = CollisionObject.REMOVE
    scene.world.collision_objects.append(obj)
    u._scene_pub.publish(scene)
    time.sleep(0.5)


def _plan_only(u, joints):
    """Plan (do not execute) a joint goal with the env's planner settings: (ok, path or None)."""
    from moveit_msgs.action import MoveGroup
    from moveit_msgs.msg import Constraints, JointConstraint
    goal = MoveGroup.Goal()
    goal.request.group_name = 'ur_manipulator'
    goal.request.planner_id = u.PLANNER_ID
    goal.request.num_planning_attempts = u.PLANNING_ATTEMPTS
    goal.request.allowed_planning_time = u.PLANNING_TIME
    goal.request.max_velocity_scaling_factor = 1.0
    goal.request.max_acceleration_scaling_factor = 1.0
    goal.planning_options.plan_only = True
    cs = Constraints()
    for name, q in zip(u.JOINT_NAMES, joints):
        jc = JointConstraint(); jc.joint_name, jc.position = name, float(q)
        jc.tolerance_above = jc.tolerance_below = 0.05; jc.weight = 1.0
        cs.joint_constraints.append(jc)
    goal.request.goal_constraints.append(cs)
    result, _ = u._move_group_result(goal)
    if result is None or result.error_code.val != 1:
        return False, None
    jt = result.planned_trajectory.joint_trajectory
    order = [list(jt.joint_names).index(n) for n in u.JOINT_NAMES]
    return True, [[float(p.positions[k]) for k in order] for p in jt.points]


def _clear_env_net(u):
    """Remove the environment's own net and apron boxes (ids of cluster_full_tree_env)."""
    for obj_id in ['catch_net'] + [f'catch_net_apron_{k}' for k in range(4)]:
        _publish_net(u, 0.0, add=False, obj_id=obj_id)


def measure(u, h):
    if h == 'env':                               # the environment's own stepped net (R85)
        u._add_catch_net_to_scene()
        time.sleep(0.5)
    else:
        _publish_net(u, h, add=True)
    u._census_reachable_from_home()
    reach = [i for i, o in enumerate(u.oranges) if o.get('reachable_from_home', False)]
    row = dict(reachable=len(reach), reach_ids=reach,
               ik_poses=int(sum(int(np.sum(o.get('ik_mask', []))) for o in u.oranges)),
               home_ok=bool(u._home_state_valid()))
    if PLANS:
        ok, lows, lows_apron = 0, [], []
        saved = (u.target_idx, u.orange_position)
        for i in reach:
            o = u.oranges[i]
            u.target_idx, u.orange_position = i, o['pos'].astype(np.float32)
            k = (o.get('_census_poses') or [None])[0]
            if k is None:
                continue
            pose = u._get_candidate_pose(k)
            qx, qy, qz, qw = u._get_approach_orientation(pose)
            sol = u._solve_ik_seeded(pose, qx, qy, qz, qw, timeout_sec=0.6, log_debug=False)
            if sol is None:
                continue
            good, path = _plan_only(u, sol)
            ok += int(good)
            if good and path:
                lows.append(path_lowest(path))
                lows_apron.append(path_lowest(path, y0=APRON_Y[0], y1=APRON_Y[1]))
        u.target_idx, u.orange_position = saved
        row.update(plans=len(reach), plans_ok=ok, path_lowest=[float(v) for v in lows],
                   path_lowest_apron=[float(v) for v in lows_apron])
    if h == 'env':
        _clear_env_net(u)
    return row


def summarize(res, trees):
    base = key(HEIGHTS[0])
    tr = [res[str(s)] for s in trees if str(s) in res]
    R0 = sum(t[base]['reachable'] for t in tr) or 1
    print('\n===== CATCH NET: cost in reachability and planned arm height (same trees, census re-run '
          'per net configuration; [full knowledge], both cycles share the census) =====')
    out = {}
    for h in HEIGHTS:
        k = key(h)
        R = sum(t[k]['reachable'] for t in tr)
        lost = sum(len(set(t[base]['reach_ids']) - set(t[k]['reach_ids'])) for t in tr)
        line = (f'{label(h)}: reachable {R} / {R0} ({100 * R / R0:.1f}%), lost {lost}, '
                f'home pose in collision on {sum(not t[k]["home_ok"] for t in tr)} trees')
        if PLANS:
            P = sum(t[k].get('plans', 0) for t in tr); OK = sum(t[k].get('plans_ok', 0) for t in tr)
            lows = np.array([v for t in tr for v in t[k].get('path_lowest', []) if np.isfinite(v)])
            la = np.array([v for t in tr for v in t[k].get('path_lowest_apron', []) if np.isfinite(v)])
            line += (f'; plan-only success {OK}/{P} ({100 * OK / max(P, 1):.0f}%)' +
                     (f'; lowest arm point over the net area: min {lows.min():.3f} m, 1st pct '
                      f'{np.percentile(lows, 1):.3f} m' if len(lows) else '') +
                     (f'; over the apron strip y {APRON_Y[0]}-{APRON_Y[1]}: min {la.min():.3f} m'
                      if len(la) else ''))
        print(line)
        out[k] = dict(reachable=R, lost=lost)
    print(f'{len(tr)} trees')
    return out


def main():
    import rclpy
    from orange_rl import paths as _paths
    # the study needs NO pose selector (census + plan-only), so it builds the full-tree env itself (as
    # planner_benchmark.py): same generator, same seeds -> the same trees as every evaluation. Until
    # 2026-11-15 it went through make_env + load_low_level, which fails in a revision whose pose
    # selector is not trained yet (6-R85 before N1).
    from orange_rl.run_hier_experiments import EVAL_SEED_BASE, OUT_DIR
    from orange_rl.cluster_full_tree_env import ClusterFullTreeEnv
    _paths.log_run()
    out_file = os.path.join(OUT_DIR, 'net_floor_study_envnet.json' if ENV_NET else 'net_floor_study.json')
    if not rclpy.ok():
        rclpy.init()
    env = ClusterFullTreeEnv(use_ik_mask=True, with_foliage=True)
    u = env.unwrapped
    u.CENSUS_CACHE = None                      # always a fresh census
    # from 6-R79 the env has its own catch net (R79): the study measures from a bare desk, so the
    # built-in net is switched off and removed; h = 0 is then "no net" as in R76
    u.CATCH_NET = False                        # (also turns the apron off: added together)
    _clear_env_net(u)
    res = json.load(open(out_file)).get('trees', {}) if os.path.exists(out_file) else {}
    trees = [EVAL_SEED_BASE + k for k in range(N_TREES)]
    meta = dict(heights=HEIGHTS, env_net=ENV_NET, net_x=NET_X, net_y=(NET_Y0, NET_Y1), plans=PLANS,
                env_revision=str(getattr(u, 'ENV_REVISION', '')))
    for seed in trees:
        if str(seed) in res and all(key(h) in res[str(seed)] for h in HEIGHTS):
            continue
        _publish_net(u, 0.0, add=False)
        env.reset(seed=seed)
        row = dict(n_fruit=len(u.oranges))
        try:
            for h in HEIGHTS:
                row[key(h)] = measure(u, h)
        finally:
            _publish_net(u, 0.0, add=False)     # always restore the study's bare desk
            _clear_env_net(u)
        res[str(seed)] = row
        json.dump({'meta': meta, 'trees': res}, open(out_file, 'w'), indent=1)
        print(f'tree {seed}: fruit {row["n_fruit"]}  ' + '  '.join(
            f'{key(h)}: reach {row[key(h)]["reachable"]}'
            + (f', plans {row[key(h)].get("plans_ok", 0)}/{row[key(h)].get("plans", 0)}' if PLANS else '')
            for h in HEIGHTS), flush=True)
    summ = summarize(res, trees)
    json.dump({'meta': meta, 'trees': res, 'summary': summ}, open(out_file, 'w'), indent=1)
    print(f'-> {out_file}')
    env.close()


if __name__ == '__main__':
    main()
