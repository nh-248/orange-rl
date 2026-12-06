"""wrist_camera.py -- the WRIST camera (agri-ws-e1, 2026-12-04, branch wrist-camera). Pure geometry, no ROS.

User decisions (2026-12-04):
  - global + wrist camera (the global D435i builds the first fruit map; the wrist camera adds to it);
  - the wrist camera has the D435i's view cone (69.4 x 42.5 deg) and depth window (0.2-3.0 m);
  - mounted on top of wrist 3, beside the gripper, EXACTLY PARALLEL to it (looking along the approach);
  - the fruit map is updated along every executed move (fixed robot-time steps) and at every stop;
  - NO change to the older environments or shared modules: this module and the env class in
    cluster_full_tree_wrist_env.py are new; vision_model / rig.yaml / the existing envs are untouched.

FRAMES. The camera's optical frame (ROS: z forward, x image right, y image down) is fixed to tool0 by a
URDF fixed joint (xyz + roll-pitch-yaw, fixed axes, R = Rz Ry Rx), read from config/wrist_camera.yaml.
The same numbers go into the robot description for the real TF tree (urdf/ur5e_2fg7_wristcam.urdf.xacro);
offline_checks/check_wrist_camera.py checks both against URDF forward kinematics.

SELF-OCCLUSION. From the wrist, the gripper is in the picture. The global camera's arm model (a 7 cm
capsule round the skeleton, gripper included) would swallow a camera 5 cm off the tool axis, so the wrist
camera instead uses: the skeleton up to wrist 2 as capsules (behind the camera), and the OnRobot 2FG7 as
boxes in tool0 measured from OnRobot's CAD meshes (src/onrobot_2fg7/meshes, fingers fully open = joint 0;
profiled from points sampled over every triangle, not vertices only, which miss large flat faces):
  coupling   z 0.000-0.040:  x +-0.0355, y +-0.0355
  flare      z 0.040-0.055:  x +-0.0421, y +-0.0331
  body       z 0.055-0.1172: x +-0.0450, y +-0.0300
  finger     z 0.1172-0.125: |x| 0.0223-0.0415, y +-0.0137   (each side: the root)
             z 0.125-0.1622: |x| 0.0365-0.0415, y +-0.0160   (each side: the thin finger)
Between the fingers (|x| < 0.0365 beyond the root) the camera sees through, as on the real gripper.
The camera body itself (a D435i box) is a collision object, not an occluder of its own view.

NOT MODELLED (stated): depth noise growing with distance (the detector's position error depends on the
visible share only, as for the global camera); motion blur; the camera body in the GLOBAL camera's view."""
import os

import numpy as np

from orange_rl import vision_model as vm

# WRIST SUB-REVISION (user 2026-12-05, "Yes, add W1 tag"): wrist results are stamped with the env revision (6-R137
# when this was written) AND this tag, written into every run's META.wrist_camera. A change to the WRIST condition
# only (this module, cluster_full_tree_wrist_env.py, config/wrist_camera.yaml, run_wrist_eval.py) bumps it (W2, ...);
# a change to shared code bumps ENV_REVISION as before. Records of different W versions are never reused or pooled.
#   W1 (2026-12-05): global + wrist camera (D435i cone, parallel, on top of wrist 3), looks along every move at
#      5 Hz, the 2FG7 as boxes from OnRobot's meshes, the camera body attached in MoveIt (branch wrist-camera d4ab25e).
WRIST_REVISION = "W1"

WRIST_RIG_DEFAULT = os.path.expanduser('~/agri_ws/src/orange_rl/config/wrist_camera.yaml')
_FALLBACK = dict(parent='tool0', xyz=(0.0, -0.053, 0.025), rpy_deg=(0.0, 0.0, 0.0),
                 hfov_deg=69.4, vfov_deg=42.5, depth_range=(0.2, 3.0),
                 body_size=(0.090, 0.025, 0.025), body_centre=(0.0, -0.053, 0.0125), look_hz=5.0)

# the 2FG7 in tool0 (m), fingers open; (lo, hi) per box -- see the module docstring
GRIPPER_2FG7_BOXES = [
    (np.array([-0.0355, -0.0355, 0.000]), np.array([0.0355, 0.0355, 0.040])),     # coupling
    (np.array([-0.0421, -0.0331, 0.040]), np.array([0.0421, 0.0331, 0.055])),     # flare
    (np.array([-0.0450, -0.0300, 0.055]), np.array([0.0450, 0.0300, 0.1172])),    # body
    (np.array([0.0223, -0.0137, 0.1172]), np.array([0.0415, 0.0137, 0.125])),     # finger roots
    (np.array([-0.0415, -0.0137, 0.1172]), np.array([-0.0223, 0.0137, 0.125])),
    (np.array([0.0365, -0.0160, 0.125]), np.array([0.0415, 0.0160, 0.1622])),     # thin fingers
    (np.array([-0.0415, -0.0160, 0.125]), np.array([-0.0365, 0.0160, 0.1622])),
]
GRIPPER_BODY_BOXES, GRIPPER_FINGER_BOXES = GRIPPER_2FG7_BOXES[:3], GRIPPER_2FG7_BOXES[3:]
SKELETON_KEEP = 8          # ur5e_skeleton points 0..7 (base .. wrist 2): the arm behind the camera


def wrist_mount(path=None):
    """dict(parent, xyz, rpy_deg, hfov_deg, vfov_deg, depth_range, body_size, body_centre, look_hz, source)
    from `path`, else $ORANGE_RL_WRIST_RIG, else config/wrist_camera.yaml; missing keys fall back."""
    path = path or os.environ.get('ORANGE_RL_WRIST_RIG') or WRIST_RIG_DEFAULT
    m = dict(_FALLBACK, source='fallback')
    try:
        import yaml
        with open(path) as fh:
            wc = (yaml.safe_load(fh) or {}).get('wrist_camera', {}) or {}
        for k in ('hfov_deg', 'vfov_deg', 'look_hz'):
            if k in wc:
                m[k] = float(wc[k])
        for k in ('xyz', 'rpy_deg', 'depth_range', 'body_size', 'body_centre'):
            if k in wc:
                m[k] = tuple(float(v) for v in wc[k])
        if 'parent' in wc:
            m['parent'] = str(wc['parent'])
        if wc:
            m['source'] = path
    except (OSError, ImportError):
        pass
    return m


def rpy_matrix(rpy):
    """URDF roll-pitch-yaw (radians, fixed axes) -> rotation matrix Rz(yaw) Ry(pitch) Rx(roll)."""
    a, b, c = (float(v) for v in rpy)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def segs_hit_boxes(c, S, boxes):
    """(N,) bool: does the segment c -> S[i] cross any oriented box? boxes = [(origin, R, lo, hi)] with
    lo / hi in the box frame (columns of R = its axes in base_link). Slab test on t in [0, 1]."""
    S = np.atleast_2d(S)
    hit = np.zeros(len(S), dtype=bool)
    for o, R, lo, hi in boxes:
        a = (np.asarray(c, float) - o) @ R
        d = (S - o) @ R - a
        t0, t1 = np.zeros(len(S)), np.ones(len(S))
        for k in range(3):
            dk = d[:, k]
            par = np.abs(dk) < 1e-15
            with np.errstate(divide='ignore', invalid='ignore'):
                ta = np.where(par, -np.inf, (lo[k] - a[k]) / np.where(par, 1.0, dk))
                tb = np.where(par, np.inf, (hi[k] - a[k]) / np.where(par, 1.0, dk))
            inside = lo[k] <= a[k] <= hi[k]
            lo_t = np.where(par, -np.inf if inside else np.inf, np.minimum(ta, tb))
            hi_t = np.where(par, np.inf if inside else -np.inf, np.maximum(ta, tb))
            t0, t1 = np.maximum(t0, lo_t), np.minimum(t1, hi_t)
        hit |= t0 <= t1
    return hit


class PoseCamera(vm.GlobalCamera):
    """A camera at any pose: optical centre c (3,) and optical-frame rotation R (3, 3) in base_link
    (columns = image right, image down, forward). GlobalCamera's field of view, depth window and ray model
    (its methods read only c, forward, right, down, hfov, vfov, depth). Optional extra occluders:
    `boxes` [(origin, R, lo, hi)] and `arm_override` (a polyline used INSTEAD of the arm passed in)."""

    def __init__(self, c, R, hfov_deg, vfov_deg, depth_range=vm.DEPTH_RANGE, boxes=(), arm_override=None):
        R = np.asarray(R, dtype=float)
        self.c = np.asarray(c, dtype=float).copy()
        self.right, self.down, self.forward = R[:, 0].copy(), R[:, 1].copy(), R[:, 2].copy()
        self.hfov, self.vfov = np.deg2rad(hfov_deg), np.deg2rad(vfov_deg)
        self.depth = tuple(float(v) for v in depth_range)
        self.boxes = list(boxes)
        self.arm_override = arm_override
        f = self.forward                                   # for logs only (GlobalCamera's convention)
        self.tilt_deg = float(np.rad2deg(np.arcsin(np.clip(f[2], -1.0, 1.0))))
        self.pan_deg = float(np.rad2deg(np.arctan2(-f[0], f[1])))

    def _arm(self, arm):
        return self.arm_override if self.arm_override is not None else arm

    def visibility(self, fruit, fruit_radius, wood=None, foliage=None, arm=None, arm_radius=0.07,
                   alive=None):
        """GlobalCamera.visibility (same 9 rays per fruit, same blockers) + the boxes."""
        arm = self._arm(arm)
        if not self.boxes:
            return super().visibility(fruit, fruit_radius, wood=wood, foliage=foliage, arm=arm,
                                      arm_radius=arm_radius, alive=alive)
        fruit = np.asarray(fruit, dtype=float).reshape(-1, 3)
        n = len(fruit)
        alive = np.ones(n, dtype=bool) if alive is None else np.asarray(alive, dtype=bool)
        inv = self.in_view(fruit, fruit_radius) & alive
        frac = np.zeros(n)
        ring = [(0.0, 0.0)] + [(0.6 * np.cos(a), 0.6 * np.sin(a)) for a in np.arange(8) * np.pi / 4]
        for i in np.where(inv)[0]:
            d = vm._unit(fruit[i] - self.c)
            u = vm._unit(np.cross(d, vm.UP)) if abs(d @ vm.UP) < 0.999 else np.array([1.0, 0.0, 0.0])
            w = np.cross(d, u)
            s = np.array([fruit[i] - d * fruit_radius * 0.8 + (a * u + b * w) * fruit_radius
                          for a, b in ring])
            blocked = np.zeros(len(s), dtype=bool)
            if wood is not None and len(wood[0]):
                blocked |= (vm.seg_seg_dist(self.c, s, wood[0], wood[1]) < np.asarray(wood[2])[None]).any(1)
            others = fruit[alive & (np.arange(n) != i)]
            if len(others):
                blocked |= (vm.seg_seg_dist(self.c, s, others, others) < fruit_radius).any(1)
            if arm is not None and len(arm) > 1:
                blocked |= (vm.seg_seg_dist(self.c, s, arm[:-1], arm[1:]) < arm_radius).any(1)
            blocked |= vm.leaves_block(self.c, s, foliage)
            blocked |= segs_hit_boxes(self.c, s, self.boxes)
            frac[i] = 1.0 - blocked.mean()
        return inv, frac

    def wood_visibility(self, segs, wood, foliage=None, fruit=None, fruit_radius=0.0, alive=None,
                        arm=None, arm_radius=0.07):
        """GlobalCamera.wood_visibility (N11) + the boxes."""
        arm = self._arm(arm)
        if not self.boxes:
            return super().wood_visibility(segs, wood, foliage=foliage, fruit=fruit, fruit_radius=fruit_radius,
                                           alive=alive, arm=arm, arm_radius=arm_radius)
        S = len(segs["r"])
        frac = np.zeros(S)
        if S == 0:
            return frac
        T = np.asarray(self.WOOD_RAY_T, float)
        pts = (segs["p0"][:, None, :] + (segs["p1"] - segs["p0"])[:, None, :] * T[None, :, None]).reshape(-1, 3)
        rr = np.repeat(segs["r"], len(T)); el = np.repeat(segs["elem"], len(T))
        d = pts - self.c
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        s = pts - d * (0.8 * rr)[:, None]
        blocked = ~self.in_view(s, 0.0)
        if wood is not None and len(wood[0]):
            hitw = vm.seg_seg_dist(self.c, s, wood[0], wood[1]) < np.asarray(wood[2])[None]
            hitw[np.arange(len(s)), el] = False
            blocked |= hitw.any(1)
        if fruit is not None and len(fruit):
            f = np.asarray(fruit, float).reshape(-1, 3)
            if alive is not None:
                f = f[np.asarray(alive, dtype=bool)]
            if len(f):
                blocked |= (vm.seg_seg_dist(self.c, s, f, f) < fruit_radius).any(1)
        if arm is not None and len(arm) > 1:
            blocked |= (vm.seg_seg_dist(self.c, s, arm[:-1], arm[1:]) < arm_radius).any(1)
        blocked |= vm.leaves_block(self.c, s, foliage)
        blocked |= segs_hit_boxes(self.c, s, self.boxes)
        return 1.0 - blocked.reshape(S, len(T)).mean(1)


class WristCamera:
    """The camera fixed to tool0. pose(q) -> (centre, R) of its optical frame in base_link; at(q) -> a
    PoseCamera there that sees round the 2FG7 (boxes) and the arm behind it (skeleton to wrist 2)."""

    def __init__(self, mount=None):
        m = wrist_mount() if mount is None else dict(mount)
        if m['parent'] != 'tool0':
            raise ValueError(f"wrist camera parent {m['parent']!r}: only tool0 is modelled")
        self.mount = m
        self.t = np.asarray(m['xyz'], dtype=float)
        self.R = rpy_matrix(np.deg2rad(m['rpy_deg']))

    def pose(self, q):
        o, Rt = vm.ur5e_tool0(np.asarray(q, dtype=float))
        return o + Rt @ self.t, Rt @ self.R

    def gripper_boxes(self, q):
        o, Rt = vm.ur5e_tool0(np.asarray(q, dtype=float))
        return [(o, Rt, lo, hi) for lo, hi in GRIPPER_2FG7_BOXES]

    def body_box(self, q):
        """The camera body as (origin, R, lo, hi) in base_link (a collision object, not an occluder)."""
        o, Rt = vm.ur5e_tool0(np.asarray(q, dtype=float))
        c, h = np.asarray(self.mount['body_centre'], float), np.asarray(self.mount['body_size'], float) / 2
        return (o, Rt, c - h, c + h)

    def at(self, q):
        c, R = self.pose(q)
        arm = vm.ur5e_skeleton(np.asarray(q, dtype=float))[:SKELETON_KEEP]
        return PoseCamera(c, R, self.mount['hfov_deg'], self.mount['vfov_deg'], self.mount['depth_range'],
                          boxes=self.gripper_boxes(q), arm_override=arm)


def path_samples(points, times, hz):
    """Joint states along a timed path at fixed robot-time steps 1/hz (start excluded, end included),
    linear in joint space between the trajectory's points. points (K, 6), times (K,) increasing."""
    P = np.asarray(points, float).reshape(-1, 6)
    t = np.asarray(times, float).reshape(-1)
    if len(P) == 0:
        return np.zeros((0, 6))
    if len(P) == 1 or t[-1] <= 0.0 or hz <= 0.0:
        return P[-1:].copy()
    ts = np.arange(1.0 / hz, t[-1], 1.0 / hz)
    ts = np.append(ts, t[-1])
    return np.stack([np.interp(ts, t, P[:, j]) for j in range(6)], axis=1)
