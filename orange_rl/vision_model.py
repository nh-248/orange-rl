#!/usr/bin/env python3
"""
vision_model.py -- GEOMETRIC sensor model for the global camera (no rendering, no ROS).

Three parts, all plain numpy so they run offline and inside the env:

  1. FOLIAGE   generate_foliage(): leaves as flat ELLIPSES on short shoots, arranged
               alternately along each shoot -- on the laterals, on the outer scaffolds and
               at every fruit (a fruit hangs at the end of a leafy shoot). Deterministic
               per tree seed. Leaves block the CAMERA only; they are not obstacles for the
               arm or the planner (user decision 2026-10-13).
  2. CAMERA    GlobalCamera: position, tilt/pan, field of view, depth window; visibility()
               gives, per fruit, whether it is in view and what share of it is unobstructed
               by leaves, wood, other fruit and the arm.
  3. DETECTION FruitDetector: "decide once per view" (option B, user decision 2026-10-13).
               The scene is still, so a look at an unchanged view gives the same answer every
               time; a fruit that is missed stays missed until its visible share changes.

DEFAULTS ARE PROVISIONAL. Leaf size and leaf count come from published sweet-orange figures
(docs/FOLIAGE_PROPOSAL.md); shoot geometry, the detection curve and the position noise are
placeholders until the user's tree and detector are measured. The camera pose is the mount
chosen from the placement study (low, left side).
"""
from dataclasses import dataclass, field

import os

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


# ───────────────────────────── geometry helpers ─────────────────────────────
def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _perp(axis, rng):
    """Random unit vector perpendicular to `axis`."""
    while True:
        q = rng.normal(size=3)
        q = q - axis * (q @ axis)
        if np.linalg.norm(q) > 1e-6:
            return _unit(q)


def seg_seg_dist(c, s, p0, p1):
    """Min distance between segments [c, s_i] (n rays from ONE origin c) and [p0_j, p1_j]
    (m obstacles; p0 == p1 gives a point). Returns (n, m)."""
    s = np.atleast_2d(s); p0 = np.atleast_2d(p0); p1 = np.atleast_2d(p1)
    d1 = (s - c)[:, None, :]
    d2 = (p1 - p0)[None, :, :]
    r = (c - p0)[None, :, :]
    a = np.sum(d1 * d1, -1); e = np.sum(d2 * d2, -1); f = np.sum(d2 * r, -1)
    b = np.sum(d1 * d2, -1); cc = np.sum(d1 * r, -1)
    den = a * e - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        sn = np.where(den > 1e-12, np.clip((b * f - cc * e) / den, 0.0, 1.0), 0.0)
        tn = np.clip((b * sn + f) / np.maximum(e, 1e-12), 0.0, 1.0)
        sn = np.clip((b * tn - cc) / np.maximum(a, 1e-12), 0.0, 1.0)
    diff = (c + d1 * sn[..., None]) - (p0[None] + d2 * tn[..., None])
    return np.linalg.norm(diff, axis=-1)


# ───────────────────────────────── foliage ──────────────────────────────────
@dataclass
class FoliageParams:
    """Leaf and shoot geometry. PROVISIONAL defaults (see module docstring)."""
    leaf_length: float = 0.10          # m; sweet orange ~0.08-0.12 (cultivar descriptions)
    leaf_width: float = 0.05           # m; ~0.046-0.064
    leaves_per_fruit: float = 35.0     # whole-tree leaf count = this x number of fruit
                                       # (30-40 leaves per fruit reported as adequate)
    min_leaves: int = 150              # floor for trees with very few fruit
    fruit_shoot_leaves: tuple = (3, 6)     # leaves on the leafy shoot each fruit hangs from
    fruit_shoot_length: tuple = (0.06, 0.12)
    shoot_length: tuple = (0.08, 0.18)     # vegetative shoots on laterals / outer scaffolds
    leaf_spacing: float = 0.025        # m between successive leaves along a shoot
    petiole: float = 0.012             # m from the shoot to the start of the blade
    leaf_angle_deg: tuple = (40.0, 75.0)   # angle between the leaf's long axis and its shoot
    scaffold_share: float = 0.25       # share of vegetative shoots on the outer scaffolds
    fruit_clear: float = 0.015         # no leaf CENTRE closer than fruit radius + this


@dataclass
class Foliage:
    centre: np.ndarray                 # (L, 3)
    normal: np.ndarray                 # (L, 3) unit normal of the leaf plane
    major: np.ndarray                  # (L, 3) unit vector along the leaf's long axis
    a: float                           # semi-major axis (m)
    b: float                           # semi-minor axis (m)
    kind: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # 0 veg, 1 fruit shoot

    def __len__(self):
        return len(self.centre)

    @property
    def minor(self):
        return np.cross(self.normal, self.major)


def _leaves_on_shoot(base, direction, length, n, p, rng, out, kind):
    """n leaves alternately along a shoot, each on a short petiole, the blade angled away
    from the shoot and facing roughly upward."""
    side = _perp(direction, rng)
    n = max(1, int(n))
    for k in range(n):
        t = length * (k + 0.6) / (n + 0.2)
        # alternate sides, with some spiral, as on a real shoot
        ang = np.pi * k + rng.normal(0.0, 0.5)
        radial = _unit(np.cos(ang) * side + np.sin(ang) * np.cross(direction, side))
        tilt = np.deg2rad(rng.uniform(*p.leaf_angle_deg))
        major = _unit(np.cos(tilt) * direction + np.sin(tilt) * radial)
        major = _unit(major - 0.25 * UP)                       # blades droop a little
        centre = base + direction * t + major * (p.petiole + p.leaf_length / 2.0)
        normal = np.cross(major, np.cross(UP, major))          # face up as far as possible
        if np.linalg.norm(normal) < 1e-6:                      # blade exactly vertical
            normal = _perp(major, rng)
        normal = _unit(_unit(normal) + 0.35 * rng.normal(size=3))
        normal = _unit(normal - major * (normal @ major))      # keep it perpendicular
        out.append((centre, normal, major, kind))


def generate_foliage(laterals, scaffolds, fruit, fruit_radius, seed, params=None):
    """Leaves for one tree. laterals / scaffolds: lists of (p0, p1) branch axes; fruit:
    (N, 3) fruit centres. Returns a Foliage. Same inputs + seed -> same leaves."""
    p = params or FoliageParams()
    rng = np.random.default_rng(1_000_003 * (int(seed) + 1))
    fruit = np.asarray(fruit, dtype=float).reshape(-1, 3)
    out = []

    # 1. the leafy shoot every fruit hangs from: it ends at the fruit's stem end
    for c in fruit:
        stem = c + UP * fruit_radius
        az, el = rng.uniform(0, 2 * np.pi), np.deg2rad(rng.uniform(10.0, 70.0))
        back = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        length = rng.uniform(*p.fruit_shoot_length)
        n = int(rng.integers(p.fruit_shoot_leaves[0], p.fruit_shoot_leaves[1] + 1))
        if n > 0:      # shoot runs from `stem + back*length` down to the stem end
            _leaves_on_shoot(stem + back * length, -back, length, n, p, rng, out, kind=1)

    # 2. vegetative shoots until the whole-tree leaf count is reached
    target = max(p.min_leaves, int(round(p.leaves_per_fruit * len(fruit))))
    branches = ([(np.asarray(a, float), np.asarray(b, float), 0.05) for a, b in laterals]
                + [(np.asarray(a, float), np.asarray(b, float), 0.5) for a, b in scaffolds])
    if branches:
        lens = np.array([np.linalg.norm(b - a) * (1.0 - lo) for a, b, lo in branches])
        w = lens.copy()
        n_lat = len(laterals)
        if n_lat and len(scaffolds):
            w[:n_lat] *= (1.0 - p.scaffold_share) / max(lens[:n_lat].sum(), 1e-9)
            w[n_lat:] *= p.scaffold_share / max(lens[n_lat:].sum(), 1e-9)
        w = w / w.sum()
        guard = 0
        while len(out) < target and guard < 20 * target:
            guard += 1
            a, b, lo = branches[int(rng.choice(len(branches), p=w))]
            axis = _unit(b - a)
            base = a + (b - a) * rng.uniform(lo, 1.0)
            # shoots grow outward and somewhat upward from the branch
            d = _unit(_perp(axis, rng) + 0.5 * UP + 0.3 * axis)
            length = rng.uniform(*p.shoot_length)
            _leaves_on_shoot(base, d, length, int(length / p.leaf_spacing), p, rng, out, kind=0)

    # 3. a leaf centre may not sit inside (or right against) a fruit: push it out radially
    keep = []
    lim = fruit_radius + p.fruit_clear
    for centre, normal, major, kind in out:
        for _ in range(3):
            if len(fruit) == 0:
                break
            dist = np.linalg.norm(fruit - centre, axis=1)
            j = int(np.argmin(dist))
            if dist[j] >= lim:
                break
            away = _unit(centre - fruit[j]) if dist[j] > 1e-9 else UP
            centre = fruit[j] + away * (lim + 1e-6)
        # between two close fruit a push can land against the neighbour: drop that leaf
        if len(fruit) == 0 or np.min(np.linalg.norm(fruit - centre, axis=1)) >= lim:
            keep.append((centre, normal, major, kind))
    if not keep:
        z = np.zeros((0, 3))
        return Foliage(z, z, z, p.leaf_length / 2, p.leaf_width / 2, np.zeros(0, dtype=int))
    c, n, m, k = zip(*keep)
    return Foliage(np.array(c), np.array(n), np.array(m), p.leaf_length / 2, p.leaf_width / 2,
                   np.array(k, dtype=int))


def leaves_block(c, s, fol):
    """(n,) bool: does the segment camera c -> point s_i pass through any leaf ellipse?"""
    s = np.atleast_2d(s)
    if fol is None or len(fol) == 0:
        return np.zeros(len(s), dtype=bool)
    d = (s - c)[:, None, :]                                     # (n, 1, 3)
    den = np.sum(d * fol.normal[None], -1)                      # (n, L)
    num = np.sum((fol.centre - c) * fol.normal, -1)[None]       # (1, L)
    ok = np.abs(den) > 1e-9                                     # ray not parallel to the leaf
    t = np.where(ok, num / np.where(ok, den, 1.0), -1.0)        # -1 -> never counts as a hit
    rel = (c + d * t[..., None]) - fol.centre[None]             # hit point relative to leaf
    u = np.sum(rel * fol.major[None], -1) / fol.a
    v = np.sum(rel * fol.minor[None], -1) / fol.b
    return ((t > 1e-6) & (t < 1.0 - 1e-6) & ((u * u + v * v) < 1.0)).any(1)


def _rpy_from_axes(x, y, z):
    """SDF roll/pitch/yaw (R = Rz(yaw) Ry(pitch) Rx(roll)) of the rotation with columns x, y, z."""
    m = np.column_stack([x, y, z])
    return (float(np.arctan2(m[2, 1], m[2, 2])),
            float(np.arcsin(np.clip(-m[2, 0], -1.0, 1.0))),
            float(np.arctan2(m[1, 0], m[0, 0])))


def leaf_outline(a, b, n_points=10):
    """(n, 2) ellipse outline in the leaf's own plane (x = long axis, y = short axis)."""
    th = np.arange(n_points) * 2 * np.pi / n_points
    return np.stack([a * np.cos(th), b * np.sin(th)], axis=1)


def foliage_sdf(fol, name="foliage", n_points=10, thickness=0.001):
    """SDF of ONE static Gazebo model that draws every leaf of `fol` (2026-11-03, user request:
    the leaves should exist in the simulated scene as they will on the real tree). Each leaf is
    a thin extruded ellipse (polyline) placed with the SAME centre, normal and long axis that
    the camera model uses, so what Gazebo shows is exactly what blocks the camera's view.
    VISUAL ONLY: no <collision> element, so leaves never touch the arm and are not in the
    planning scene. Model frame = world = base_link (as for the fruit). Spawn at the origin."""
    pts = leaf_outline(fol.a, fol.b, n_points)
    poly = "".join(f"<point>{x:.5f} {y:.5f}</point>" for x, y in pts)
    mat = ("<material><ambient>0.13 0.42 0.12 1</ambient>"
           "<diffuse>0.13 0.42 0.12 1</diffuse></material>")
    vis = []
    for k in range(len(fol)):
        x_ax, z_ax = fol.major[k], fol.normal[k]
        y_ax = np.cross(z_ax, x_ax)
        r, p, yw = _rpy_from_axes(x_ax, y_ax, z_ax)
        c = fol.centre[k] - z_ax * (thickness / 2)      # polyline extrudes 0 -> +z: centre it
        vis.append(f"<visual name='leaf{k}'><pose>{c[0]:.5f} {c[1]:.5f} {c[2]:.5f} "
                   f"{r:.5f} {p:.5f} {yw:.5f}</pose><cast_shadows>false</cast_shadows>"
                   f"<geometry><polyline>{poly}<height>{thickness}</height></polyline>"
                   f"</geometry>{mat}</visual>")
    return (f"<sdf version='1.6'><model name='{name}'><static>true</static>"
            f"<link name='link'>{''.join(vis)}</link></model></sdf>")


# ────────────────────────────────── camera ──────────────────────────────────
# Mount (user decision 2026-10-15, results ledger R18): FIXED relative to the robot base
# (never moved during operation), on the ground 0.6 m from the base on the LEFT-BEHIND side
# (away from the basket), on a bracket with a fixed tilt AND a fixed sideways angle (pan),
# with the D435i colour stream at 16:9 (848x480). 76% of reachable fruit detected at the
# default foliage, median 1.02 m to the fruit. Coordinates in base_link (optical centre).
# Before 2026-10-15 (R15/R16 and the perception smoke run): (-0.90, -0.30, 0.10), tilt 25,
# pan -50, 640x480 (55 x 42.6 deg).
# CONFIGURABLE since 2026-10-25 (user request: the rig may change): the mount is read from
# config/rig.yaml (or the file named by ORANGE_RL_RIG) every time a GlobalCamera is built with
# default arguments. The values below are only the fallback when no file is found.
RIG_FILE_DEFAULT = os.path.expanduser('~/agri_ws/src/orange_rl/config/rig.yaml')
_FALLBACK_MOUNT = dict(position=(-0.985, 0.174, 0.15), tilt_deg=30.0, pan_deg=-65.0,   # R80 (6-R79); was (-0.57, -0.19, 0.07), 35, -30
                       hfov_deg=69.4, vfov_deg=42.5)


def camera_mount(path=None):
    """The global camera's mount and field of view: dict(position, tilt_deg, pan_deg, hfov_deg,
    vfov_deg, source). Read from `path`, else $ORANGE_RL_RIG, else config/rig.yaml; missing keys
    (or a missing file) fall back to the adopted mount (R18)."""
    path = path or os.environ.get('ORANGE_RL_RIG') or RIG_FILE_DEFAULT
    m = dict(_FALLBACK_MOUNT, source='fallback')
    try:
        import yaml
        with open(path) as fh:
            gc = (yaml.safe_load(fh) or {}).get('global_camera', {}) or {}
        for k in ('tilt_deg', 'pan_deg', 'hfov_deg', 'vfov_deg'):
            if k in gc:
                m[k] = float(gc[k])
        if 'position' in gc:
            m['position'] = tuple(float(v) for v in gc['position'])
        m['source'] = path
    except (OSError, ImportError):
        pass
    return m


_M = camera_mount()
MOUNT_POSITION = _M['position']        # values at import (kept for older code and checks)
MOUNT_TILT_DEG = _M['tilt_deg']        # above horizontal
MOUNT_PAN_DEG = _M['pan_deg']          # from +y (toward the tree), negative = turned toward +x
# D435i colour stream at 848x480 (16:9: the full sensor width; 640x480 crops it to 55 deg)
# -- PROVISIONAL: read the real intrinsics (HFOV = 2 atan(width / 2 fx))
HFOV_DEG, VFOV_DEG = _M['hfov_deg'], _M['vfov_deg']
DEPTH_RANGE = (0.2, 3.0)       # m, as accepted by the real detection node


class GlobalCamera:
    """Pinhole camera with a rectangular field of view. tilt: degrees above horizontal;
    pan: degrees about +z measured from +y, positive toward -x (so the left-side mount,
    which must turn toward +x to face the tree, has a negative pan)."""

    def __init__(self, position=None, tilt_deg=None, pan_deg=None,
                 hfov_deg=None, vfov_deg=None, depth_range=DEPTH_RANGE):
        # arguments left at None come from the CURRENT rig file (camera_mount())
        if any(v is None for v in (position, tilt_deg, pan_deg, hfov_deg, vfov_deg)):  # arrays allowed
            m = camera_mount()
            position = m['position'] if position is None else position
            tilt_deg = m['tilt_deg'] if tilt_deg is None else tilt_deg
            pan_deg = m['pan_deg'] if pan_deg is None else pan_deg
            hfov_deg = m['hfov_deg'] if hfov_deg is None else hfov_deg
            vfov_deg = m['vfov_deg'] if vfov_deg is None else vfov_deg
        self.tilt_deg, self.pan_deg = float(tilt_deg), float(pan_deg)
        self.c = np.asarray(position, dtype=float)
        t, a = np.deg2rad(tilt_deg), np.deg2rad(pan_deg)
        self.forward = np.array([-np.sin(a) * np.cos(t), np.cos(a) * np.cos(t), np.sin(t)])
        self.right = _unit(np.cross(self.forward, UP))
        self.down = np.cross(self.forward, self.right)
        self.hfov, self.vfov = np.deg2rad(hfov_deg), np.deg2rad(vfov_deg)
        self.depth = depth_range

    @classmethod
    def aimed_at(cls, position, target, **kw):
        d = np.asarray(target, float) - np.asarray(position, float)
        tilt = np.rad2deg(np.arcsin(d[2] / np.linalg.norm(d)))
        pan = np.rad2deg(np.arctan2(-d[0], d[1]))
        return cls(position, tilt, pan, **kw)

    def in_view(self, pts, radius=0.0):
        """(N,) bool: inside the field of view (by a margin of the object's own angular
        radius) and inside the depth window."""
        v = np.atleast_2d(pts) - self.c
        z = v @ self.forward; x = v @ self.right; y = v @ self.down
        ang = np.arctan2(radius, np.maximum(z, 1e-6))
        return ((z > self.depth[0]) & (z < self.depth[1])
                & (np.abs(np.arctan2(x, z)) < self.hfov / 2 - ang)
                & (np.abs(np.arctan2(y, z)) < self.vfov / 2 - ang))

    def visibility(self, fruit, fruit_radius, wood=None, foliage=None, arm=None, arm_radius=0.07,
                   alive=None):
        """Per fruit: (in_view, visible_fraction). visible_fraction = share of 9 rays to the
        fruit's camera-facing disc that reach it without crossing a leaf, a branch
        (wood = (p0 (M,3), p1 (M,3), radius (M,))), another LIVE fruit, or the arm
        (arm = (K,3) polyline). alive: (N,) bool, fruit still on the tree (default all)."""
        fruit = np.asarray(fruit, dtype=float).reshape(-1, 3)
        n = len(fruit)
        alive = np.ones(n, dtype=bool) if alive is None else np.asarray(alive, dtype=bool)
        inv = self.in_view(fruit, fruit_radius) & alive
        frac = np.zeros(n)
        ring = [(0.0, 0.0)] + [(0.6 * np.cos(a), 0.6 * np.sin(a)) for a in np.arange(8) * np.pi / 4]
        for i in np.where(inv)[0]:
            d = _unit(fruit[i] - self.c)
            u = _unit(np.cross(d, UP)) if abs(d @ UP) < 0.999 else np.array([1.0, 0.0, 0.0])
            w = np.cross(d, u)
            s = np.array([fruit[i] - d * fruit_radius * 0.8 + (a * u + b * w) * fruit_radius
                          for a, b in ring])
            blocked = np.zeros(len(s), dtype=bool)
            if wood is not None and len(wood[0]):
                blocked |= (seg_seg_dist(self.c, s, wood[0], wood[1]) < np.asarray(wood[2])[None]).any(1)
            others = fruit[alive & (np.arange(n) != i)]
            if len(others):
                blocked |= (seg_seg_dist(self.c, s, others, others) < fruit_radius).any(1)
            if arm is not None and len(arm) > 1:
                blocked |= (seg_seg_dist(self.c, s, arm[:-1], arm[1:]) < arm_radius).any(1)
            blocked |= leaves_block(self.c, s, foliage)
            frac[i] = 1.0 - blocked.mean()
        return inv, frac


# ───────────────────────────────── detection ────────────────────────────────
# Probability that the detector reports a fruit, by its visible share. PROVISIONAL shape
# (clear fruit ~97%, half-hidden ~70%, mostly hidden rarely); to be replaced by the curve
# measured on tagged photos from the real mount.
DETECTION_CURVE = ((0.0, 0.0), (0.2, 0.05), (0.5, 0.70), (0.8, 0.95), (1.0, 0.97))


def detection_probability(visible, curve=DETECTION_CURVE):
    xs, ys = zip(*curve)
    return np.interp(visible, xs, ys)


class FruitDetector:
    """Option B: decide once per view. Every fruit gets ONE random number for the episode;
    it is detected iff that number is below the detection probability of its current visible
    share. Looking again at an unchanged view therefore changes nothing; a fruit is newly
    detected only when its visible share rises (e.g. a fruit in front of it is picked).
    Its reported position = true position + an error that is likewise fixed per view."""

    def __init__(self, n_fruit, seed, curve=DETECTION_CURVE, noise_clear=0.004, noise_hidden=0.012):
        rng = np.random.default_rng(7_000_003 * (int(seed) + 1))
        self._u = rng.uniform(size=n_fruit)                  # detection draw, fixed
        self._dir = rng.normal(size=(n_fruit, 3))            # error direction x size, fixed
        self.curve = curve
        self.noise_clear, self.noise_hidden = noise_clear, noise_hidden   # m (1 sigma per axis)

    def detected(self, visible):
        """(N,) bool for the given visible shares."""
        return self._u < detection_probability(np.asarray(visible, dtype=float), self.curve)

    def position(self, true_pos, visible):
        """Reported positions (N, 3): larger error for partly hidden fruit."""
        v = np.clip(np.asarray(visible, dtype=float), 0.0, 1.0)[:, None]
        sigma = self.noise_hidden + (self.noise_clear - self.noise_hidden) * v
        return np.asarray(true_pos, dtype=float) + self._dir * sigma


# ───────────────────────── helper: geometry from an env ─────────────────────
def tree_geometry(env):
    """Branch axes and wood cylinders of a (live or offline) ClusterFullTreeEnv."""
    scaff = [(np.asarray(p["pos"] - p["axis"] * p["length"] / 2, float),
              np.asarray(p["pos"] + p["axis"] * p["length"] / 2, float))
             for p in getattr(env, "primary_branches", [])]
    lat = [(np.asarray(b["base"], float), np.asarray(b["tip"], float))
           for b in getattr(env, "branches", []) if "base" in b]
    p0 = [a for a, _ in scaff] + [a for a, _ in lat]
    p1 = [b for _, b in scaff] + [b for _, b in lat]
    r = [env.PRIMARY_RADIUS] * len(scaff) + [env.FEEDER_RADIUS] * len(lat)
    trunk = getattr(env, "trunk", None)
    if trunk is not None:
        p0.append(np.asarray(trunk["base"], float)); p1.append(np.asarray(trunk["top"], float))
        r.append(float(trunk["radius"]))
    wood = (np.array(p0, float).reshape(-1, 3), np.array(p1, float).reshape(-1, 3), np.array(r, float))
    fruit = np.array([o["pos"] for o in env.oranges], dtype=float).reshape(-1, 3)
    return dict(laterals=lat, scaffolds=scaff, wood=wood, fruit=fruit)


# ───────────────────── arm skeleton (for occlusion and contact) ─────────────
GRIPPER_LEN = 0.144


# UR5e tube offsets along the joint axes of shoulder lift / elbow / wrist 1 (ur_description
# config/ur5e/physical_parameters.yaml): the upper-arm tube runs 0.138 m off the DH line, the
# forearm tube 0.007 m; the wrist-1 joint is at d4 = 0.1333 m (= 0.138 - 0.131 + 0.1263).
SHOULDER_OFFSET, ELBOW_OFFSET = 0.138, 0.007


def ur5e_skeleton(q):
    """(10, 3) centre-line polyline of the UR5e + gripper in base_link, through the real link
    tubes (2026-11-04, review item b; before, the line ran through the DH joint origins, which
    put the upper arm 13.8 cm off the real tube):
      base -> shoulder -> shoulder knuckle -> upper-arm tube -> elbow knuckle -> forearm tube
      -> wrist-1 knuckle -> wrist 2 -> wrist 3 (tool0) -> gripper tip (GRIPPER_LEN along tool z).
    DH parameters; base_link = DH base turned 180 deg about z. Used as capsules for 'is the
    arm in the camera's way' and 'did the arm touch a fruit it did not know about'. The last
    point is the gripper tip, as before."""
    d = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
    a = [0, -0.425, -0.3922, 0, 0, 0]
    al = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
    t = np.diag([-1.0, -1.0, 1.0, 1.0])
    frames = [t]
    for i in range(6):
        ct, st, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(al[i]), np.sin(al[i])
        t = t @ np.array([[ct, -st * ca, st * sa, a[i] * ct], [st, ct * ca, -ct * sa, a[i] * st],
                          [0, sa, ca, d[i]], [0, 0, 0, 1]])
        frames.append(t)
    o = [f[:3, 3] for f in frames]                 # DH origins 0..6
    z = frames[1][:3, 2]                           # shoulder-lift axis (= elbow, wrist-1 axes)
    pts = [o[0], o[1],
           o[1] + z * SHOULDER_OFFSET, o[2] + z * SHOULDER_OFFSET,     # upper-arm tube
           o[2] + z * ELBOW_OFFSET, o[3] + z * ELBOW_OFFSET,           # forearm tube
           o[4], o[5], o[6],                                           # wrist 1, 2, 3 (tool0)
           o[6] + frames[6][:3, 2] * GRIPPER_LEN]                      # gripper tip
    return np.array(pts, dtype=float)


def path_min_dist(path, points, max_step=0.05):
    """(K,) smallest distance from each of `points` to the arm's centre-line anywhere along a
    joint path (list of 6-vectors), re-sampled so no joint moves more than max_step rad between
    checks. inf where there is no path or no points."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    best = np.full(len(points), np.inf)
    if len(points) == 0 or not path:
        return best
    path = [np.asarray(q, dtype=float) for q in path]
    for q0, q1 in zip(path[:-1], path[1:]) if len(path) > 1 else [(path[0], path[0])]:
        n = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / max_step)))
        for k in range(n + 1):
            sk = ur5e_skeleton(q0 + (q1 - q0) * k / n)
            for p0, p1 in zip(sk[:-1], sk[1:]):
                ab = p1 - p0
                t = np.clip(((points - p0) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
                best = np.minimum(best, np.linalg.norm(points - (p0 + t[:, None] * ab), axis=1))
    return best


def path_touches(path, points, clearance, max_step=0.05):
    """Indices of `points` (K, 3) that come closer than `clearance` to the arm's
    centre-line anywhere along a joint path (list of 6-vectors). The path is re-sampled
    so that no joint moves more than max_step rad between checks."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) == 0 or not path:
        return []
    hit = np.zeros(len(points), dtype=bool)
    path = [np.asarray(q, dtype=float) for q in path]
    for q0, q1 in zip(path[:-1], path[1:]) if len(path) > 1 else [(path[0], path[0])]:
        n = max(1, int(np.ceil(np.max(np.abs(q1 - q0)) / max_step)))
        for k in range(n + 1):
            sk = ur5e_skeleton(q0 + (q1 - q0) * k / n)
            # distance from every point to every arm segment
            for p0, p1 in zip(sk[:-1], sk[1:]):
                ab = p1 - p0
                t = np.clip(((points - p0) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
                hit |= np.linalg.norm(points - (p0 + t[:, None] * ab), axis=1) < clearance
    return [int(i) for i in np.where(hit)[0]]
