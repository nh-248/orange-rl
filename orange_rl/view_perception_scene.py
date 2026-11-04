#!/usr/bin/env python3
"""
view_perception_scene.py -- look at the perception scene in the Gazebo GUI (2026-11-04).

Builds ONE tree exactly as a perception run does (tree, census, leaves, camera, detector) and
adds VISUAL-ONLY markers so the setting can be checked by eye:
  - the camera's field of view as a wireframe pyramid (69.4 x 42.5 deg, out to --cone-depth m),
  - a ring marker around every fruit, coloured by what the camera model concluded:
        green   = detected (known to the robot; stays known once detected)
        yellow  = in view, NOT detected, mostly hidden (visible share < 0.5: leaves / wood /
                  other fruit / the arm block most of the 9 rays from the camera)
        magenta = in view, NOT detected although mostly visible (visible share >= 0.5): the
                  detector's per-fruit draw missed it (detection-probability curve, PROVISIONAL)
        red     = outside the field of view or the depth window
    plus a small white dot above fruit that are reachable (census).
Prints the same per-fruit table (in view, visible share, detected, reachable).

With --picks N it then harvests N fruit nearest-first, pausing --pause s after each pick and
recolouring the markers, so you can watch fruit behind a picked fruit become visible.
Nothing here changes any result: markers have no collision and are not in MoveIt.

Run (no other job using the simulator):
  terminal 1: ros2 launch orange_rl ur5e_gazebo.launch.py gui:=true
  terminal 2: ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true launch_servo:=false launch_rviz:=false
  terminal 3: python3 ~/agri_ws/src/orange_rl/orange_rl/view_perception_scene.py --seed 9000 [--direct] [--picks 3]
Ctrl+C to quit (the markers are removed).
"""
import argparse
import time

import numpy as np
from gazebo_msgs.srv import SpawnEntity

from orange_rl import vision_model as vm
from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=9000, help='tree (reset seed); validation trees are 9000-9029')
ap.add_argument('--direct', action='store_true', help='fruit-to-fruit topology (default: basket)')
ap.add_argument('--picks', type=int, default=0, help='harvest this many fruit nearest-first, recolouring after each')
ap.add_argument('--pause', type=float, default=8.0, help='seconds to wait after each pick')
ap.add_argument('--cone-depth', type=float, default=1.6, help='length of the drawn field-of-view pyramid (m)')
args = ap.parse_args()

COL = {'det': '0.1 0.85 0.2 1', 'hidden': '1 0.85 0 1', 'missed': '0.9 0.1 0.9 1', 'out': '0.9 0.1 0.1 1',
       'reach': '1 1 1 1'}


def _spawn(env, name, sdf, pos=(0.0, 0.0, 0.0)):
    env._delete_entity(name)
    if not env._spawn_service_ready():
        return False
    req = SpawnEntity.Request()
    req.name, req.xml = name, sdf
    req.initial_pose.position.x, req.initial_pose.position.y, req.initial_pose.position.z = (float(v) for v in pos)
    req.initial_pose.orientation.w = 1.0
    res = env._spawn_reply(env._spawn_client.call_async(req))
    return res is not None and res.success


def _segment_visual(k, p0, p1, colour, radius=0.003):
    """A thin cylinder from p0 to p1 (world frame), as an SDF <visual>."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    z = d / L
    x = vm._unit(np.cross(z, [0, 0, 1])) if abs(z[2]) < 0.999 else np.array([1.0, 0, 0])
    y = np.cross(z, x)
    r, p, yw = vm._rpy_from_axes(x, y, z)
    c = (p0 + p1) / 2
    return (f"<visual name='e{k}'><pose>{c[0]:.4f} {c[1]:.4f} {c[2]:.4f} {r:.4f} {p:.4f} {yw:.4f}</pose>"
            f"<cast_shadows>false</cast_shadows><geometry><cylinder><radius>{radius}</radius>"
            f"<length>{L:.4f}</length></cylinder></geometry><material><ambient>{colour}</ambient>"
            f"<diffuse>{colour}</diffuse><emissive>{colour}</emissive></material></visual>")


def spawn_view_cone(env, cam, depth):
    """Wireframe pyramid of the camera's field of view (4 edges + the far rectangle + the
    near rectangle at the 0.2 m depth limit)."""
    def corners(z):
        tx, ty = np.tan(cam.hfov / 2), np.tan(cam.vfov / 2)
        return [cam.c + z * (cam.forward + sx * tx * cam.right + sy * ty * cam.down)
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    far, near = corners(depth), corners(cam.depth[0])
    segs = [(cam.c, f) for f in far] + [(far[i], far[(i + 1) % 4]) for i in range(4)] \
        + [(near[i], near[(i + 1) % 4]) for i in range(4)]
    vis = "".join(_segment_visual(k, a, b, '0.1 0.5 1 1') for k, (a, b) in enumerate(segs))
    sdf = (f"<sdf version='1.6'><model name='camera_view_cone'><static>true</static>"
           f"<link name='link'>{vis}</link></model></sdf>")
    return _spawn(env, 'camera_view_cone', sdf)


def fruit_state(env):
    u = env
    truth = np.array([o['true_pos'] for o in u.oranges], dtype=float)
    alive = np.array([not o['picked'] for o in u.oranges])
    arm = vm.ur5e_skeleton(np.asarray(u._joint_positions, dtype=float))
    inv, frac = u._camera.visibility(truth, u.ORANGE_RADIUS, wood=u._wood, foliage=u._foliage,
                                     arm=arm, arm_radius=u.ARM_VIEW_RADIUS, alive=alive)
    return truth, alive, inv, frac


def spawn_markers(env):
    truth, alive, inv, frac = fruit_state(env)
    vis = []
    print(f"\n{'fruit':>5} {'in view':>7} {'visible':>7} {'detected':>8} {'reachable':>9}  marker"
          f"   (visible = share of 9 camera rays reaching the fruit unblocked, from geometry)")
    for i, o in enumerate(env.oranges):
        if not alive[i]:
            continue
        det = not o['unknown']
        key = 'det' if det else ('out' if not inv[i] else ('missed' if frac[i] >= 0.5 else 'hidden'))
        c = truth[i]
        # a flat ring (torus approximated by a thin cylinder shell = two discs would hide the fruit;
        # use a thin, slightly larger cylinder band around the fruit's equator)
        vis.append(f"<visual name='m{i}'><pose>{c[0]:.4f} {c[1]:.4f} {c[2]:.4f} 0 0 0</pose>"
                   f"<cast_shadows>false</cast_shadows><geometry><cylinder><radius>0.052</radius>"
                   f"<length>0.012</length></cylinder></geometry><material><ambient>{COL[key]}</ambient>"
                   f"<diffuse>{COL[key]}</diffuse><emissive>{COL[key]}</emissive></material></visual>")
        reach = bool(o.get('reachable_from_home', False))
        if reach:
            vis.append(f"<visual name='r{i}'><pose>{c[0]:.4f} {c[1]:.4f} {c[2] + 0.07:.4f} 0 0 0</pose>"
                       f"<geometry><sphere><radius>0.008</radius></sphere></geometry><material>"
                       f"<ambient>{COL['reach']}</ambient><diffuse>{COL['reach']}</diffuse>"
                       f"<emissive>{COL['reach']}</emissive></material></visual>")
        print(f"{i:>5} {'yes' if inv[i] else 'no':>7} {frac[i]:>7.2f} {'yes' if det else 'no':>8} "
              f"{'yes' if reach else 'no':>9}  {dict(det='green', hidden='yellow', missed='magenta', out='red')[key]}")
    sdf = (f"<sdf version='1.6'><model name='fruit_markers'><static>true</static>"
           f"<link name='link'>{''.join(vis)}</link></model></sdf>")
    _spawn(env, 'fruit_markers', sdf)
    n_alive = int(alive.sum())
    print(f"alive {n_alive}: detected {sum(1 for i, o in enumerate(env.oranges) if alive[i] and not o['unknown'])}, "
          f"in view but hidden {int(sum(inv[i] and env.oranges[i]['unknown'] for i in range(len(alive)) if alive[i]))}, "
          f"out of view {int(sum((not inv[i]) for i in range(len(alive)) if alive[i]))}; leaves {len(env._foliage)}; "
          f"contacts with undetected fruit so far {env.percept['contacts']}, misses {env.percept['misses']}")


def main():
    from orange_rl.run_hier_experiments import load_low_level, LOW_LEVEL_CKPT, _nearest_first
    ll = load_low_level(LOW_LEVEL_CKPT) if args.picks else None
    env = ClusterFullTreePerceptionEnv(use_ik_mask=True, with_foliage=True, low_level_model=ll)
    env.TOPOLOGY = 'direct' if args.direct else 'basket'
    env.TIME_BUDGET = None
    env.reset(seed=args.seed)
    cam = env._camera
    print(f"tree {args.seed} [{env.TOPOLOGY}]  camera at {np.round(cam.c, 3)}  tilt {cam.tilt_deg} pan {cam.pan_deg}  "
          f"fov {np.rad2deg(cam.hfov):.1f} x {np.rad2deg(cam.vfov):.1f} deg  depth {cam.depth} m  "
          f"(source {vm.camera_mount()['source']})")
    spawn_view_cone(env, cam, args.cone_depth)
    spawn_markers(env)

    class _Wrap:                                     # _nearest_first expects env.unwrapped
        unwrapped = env
    for k in range(args.picks):
        mask = env.action_masks()
        if not mask.any():
            print('\nnothing left to pick'); break
        a = _nearest_first(_Wrap, mask)
        _o, _r, term, trunc, info = env.step(a)
        print(f"\n--- pick {k + 1}: fruit {a} -> {info.get('outcome')}  (t = {info.get('ep_time', 0):.0f} s modelled)")
        spawn_markers(env)
        if term or trunc:
            break
        time.sleep(args.pause)
    print('\nScene held for inspection in the Gazebo window. Ctrl+C to quit.')
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        for n in ('fruit_markers', 'camera_view_cone'):
            env._delete_entity(n)


if __name__ == '__main__':
    main()
