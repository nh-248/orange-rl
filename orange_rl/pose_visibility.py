#!/usr/bin/env python3
"""
pose_visibility.py -- per approach pose, how much of the gripper's corridor the camera cannot see
(2026-11-10, ROBUSTNESS_PLAN L1p: a pose selector trained under the camera).

Under partial knowledge an undetected fruit can only be where the camera has not seen. The share
of a pose's corridor that is hidden from the camera is therefore the information a pose selector
needs to avoid firm contacts with hidden fruit (failed attempt) and brushes (bruising risk). The
feasibility mask does not use it: it plans around DETECTED fruit only.

Corridor of pose k (the same geometry as the approach): the line from the fruit's surface back
along the approach direction over CORRIDOR_LEN (gripper length + stand-off + wrist), sampled at
N_AXIS points, each with N_RING points on a ring of radius RING_R around the axis (the gripper's
half-width; CONTACT_CLEARANCE - fruit radius). A point is HIDDEN when it is outside the camera's
field of view or depth window, or the sight line to it crosses a leaf, the wood or a DETECTED
fruit. Only what the robot knows is used (leaves = what the depth image shows, wood = known in
stage 1, detected fruit); the positions of undetected fruit are never read.

Simplification (stated): visibility is computed from the camera with the arm out of view (the
view the basket looks have, and the final look from park under fruit to fruit), so it is fixed
per tree and fruit estimate and cached. Looks with the arm in the canopy see less; that extra
hidden space is not in this input.
"""
import numpy as np

from orange_rl import vision_model as vm

N_AXIS = 6
N_RING = 4
RING_R = 0.05            # m, the gripper's half-width (CONTACT_CLEARANCE - ORANGE_RADIUS)
CORRIDOR_LEN = 0.26      # m from the fruit surface back along the approach (gripper 0.144 + stand-off + wrist)


def corridor_points(target, direction, fruit_radius, n_axis=N_AXIS, n_ring=N_RING,
                    ring_r=RING_R, length=CORRIDOR_LEN):
    """(n_axis * (1 + n_ring), 3) sample points of the corridor ending at the fruit's surface.
    direction = unit vector of the approach (stand-off -> fruit)."""
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-9)
    a = np.cross(d, [0.0, 0.0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(d, [1.0, 0.0, 0.0])
    a = a / np.linalg.norm(a)
    b = np.cross(d, a)
    start = np.asarray(target, float) - d * (fruit_radius + 0.01)
    pts = []
    for s in np.linspace(0.0, length, n_axis):
        c = start - d * s
        pts.append(c)
        for k in range(n_ring):
            ang = 2.0 * np.pi * k / n_ring
            pts.append(c + ring_r * (np.cos(ang) * a + np.sin(ang) * b))
    return np.asarray(pts)


def hidden_mask(camera, points, wood=None, foliage=None, blockers=None, blocker_radius=0.0):
    """(N,) bool: the camera cannot see each point (out of view / depth, or the sight line
    crosses a leaf, a branch or a blocker sphere)."""
    pts = np.atleast_2d(np.asarray(points, float))
    hidden = ~camera.in_view(pts, 0.0)
    vis = np.where(~hidden)[0]
    if len(vis):
        s = pts[vis]
        blocked = np.zeros(len(s), dtype=bool)
        if wood is not None and len(wood[0]):
            blocked |= (vm.seg_seg_dist(camera.c, s, wood[0], wood[1]) < np.asarray(wood[2])[None]).any(1)
        if blockers is not None and len(blockers):
            b = np.asarray(blockers, float).reshape(-1, 3)
            blocked |= (vm.seg_seg_dist(camera.c, s, b, b) < blocker_radius).any(1)
        blocked |= vm.leaves_block(camera.c, s, foliage)
        hidden[vis] = blocked
    return hidden


def hidden_corridor_share(env, i):
    """(N_POSES,) float32 in [0, 1]: per approach pose of fruit i (at its BELIEVED position), the
    share of the corridor the camera cannot see. Reads only what the robot knows. Cached per
    tree / fruit estimate / set of detected fruit. Zeros when the env has no camera model."""
    u = getattr(env, 'unwrapped', env)
    n = int(getattr(u, 'N_POSES', 12))
    cam, fol, wood = getattr(u, '_camera', None), getattr(u, '_foliage', None), getattr(u, '_wood', None)
    if cam is None or i is None or i >= len(u.oranges):
        return np.zeros(n, np.float32)
    o = u.oranges[i]
    known = [j for j, q in enumerate(u.oranges) if not q.get('picked') and not q.get('unknown')]
    key = (id(fol), i, np.asarray(o['pos'], np.float32).tobytes(), tuple(known))
    cache = u.__dict__.setdefault('_hidden_corridor_cache', {})
    if key in cache:
        return cache[key].copy()
    saved = (u.target_idx, u.orange_position)
    try:
        u.target_idx, u.orange_position = i, np.asarray(o['pos'], dtype=np.float32)
        tgt = np.asarray(o['pos'], float)
        blockers = [np.asarray(u.oranges[j]['pos'], float) for j in known]
        out = np.zeros(n, np.float32)
        r = float(getattr(u, 'ORANGE_RADIUS', 0.0325))
        for k in range(n):
            pose = np.asarray(u._get_candidate_pose(k), float)
            d = tgt - pose[:3]
            if np.linalg.norm(d) < 1e-9:
                continue
            pts = corridor_points(tgt, d, r)
            out[k] = float(hidden_mask(cam, pts, wood=wood, foliage=fol, blockers=blockers,
                                       blocker_radius=r).mean())
    finally:
        u.target_idx, u.orange_position = saved
    if len(cache) > 5000:
        cache.clear()
    cache[key] = out.copy()
    return out
