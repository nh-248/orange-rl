"""cluster_full_tree_wrist_env.py -- the camera environment WITH A WRIST CAMERA (agri-ws-e1, 2026-12-04, branch
wrist-camera). A subclass of ClusterFullTreePerceptionEnv; the older environments are NOT changed (user 2026-12-04:
"make no changes to the older environments ... inherit then change in our own class").

What it adds (user decisions 2026-12-04; geometry in wrist_camera.py, transform in config/wrist_camera.yaml):
  1. EVERY LOOK the global camera takes (first look, after each decision, final look) is followed by a look from the
     wrist camera at the arm's current joint state. Same detector, same fruit map, same N11 wood map: a fruit or a
     wood segment the wrist camera sees better than before gets its better estimate, exactly as for the global camera.
  2. LOOKS ALONG EVERY EXECUTED MOVE: after each move (joint goal, joint path, Cartesian path) the wrist camera looks
     at fixed robot-time steps along the executed trajectory (look_hz, default 5 per second; the end included). A move
     that failed part-way gets one look at the arm's actual state instead. Map changes found during a move update the
     planning scene before the next move is planned (as the real robot's map would), and if the arm's own state is
     now in collision with a newly mapped fruit, the 6-R137 step-away runs (its time charged to the decision).
  3. THE CAMERA BODY IS A COLLISION OBJECT: a box attached to tool0 in MoveIt (D435i, config body_size/body_centre),
     next to the attached gripper box, so plans, validity checks and the census see it.
Looks cost no robot time (the camera streams while the arm moves). The detector draws once per fruit and tree, so
more looks do not add chances: a fruit is newly detected only when its visible share rises.

NOT YET (stated): the camera body in the numpy contact scoring of hidden objects (the gripper box only, as the parent);
the camera body in the global camera's view; depth noise growing with distance; a runner flag to select this class."""
import numpy as np

from orange_rl.cluster_full_tree_perception_env import ClusterFullTreePerceptionEnv
from orange_rl import wrist_camera as wcam


class ClusterFullTreeWristEnv(ClusterFullTreePerceptionEnv):
    WRIST_CAMERA = True
    WRIST_LOOKS_ALONG_MOVES = True
    WRIST_BODY_IN_SCENE = True
    CONDITION = "wrist_camera"          # the results label [wrist camera] (kept apart from [camera])

    # ── setup ─────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        self._wrist_live = False        # no wrist looks while the tree is built / the arm goes home
        return super().reset(seed=seed, options=options)

    def _init_perception(self):
        if getattr(self, "_wrist", None) is None:
            self._wrist = wcam.WristCamera()
        self._wrist_live = True
        self._wrist_dirty = False       # a look during a step-away changed the map: report at the next look
        self._wrist_in_step_away = False
        self._wrist_last_mg = None
        super()._init_perception()      # its first look calls self._observe(): global + wrist

    def _wrist_counters(self):
        for k in ("wrist_looks", "wrist_move_looks", "wrist_map_changes", "wrist_step_aways"):
            self.percept.setdefault(k, 0)
        self.percept.setdefault("wrist_look_s", 0.0)    # wall seconds spent in wrist looks (compute cost)

    # ── looking ───────────────────────────────────────────────────
    def _wrist_look(self, q):
        """One wrist-camera look with the arm at joint state q: the parent's look (detector, fruit map, N11 wood)
        with the wrist camera in place of the global one. Returns True if the map changed."""
        if not getattr(self, "_wrist_live", False) or not self.oranges or getattr(self, "_detector", None) is None:
            return False
        import time
        t0 = time.perf_counter()
        self._wrist_counters()
        saved_cam, saved_looks = self._camera, self.percept.get("looks", 0)
        self._camera = self._wrist.at(np.asarray(q, dtype=float))
        try:
            changed = ClusterFullTreePerceptionEnv._observe(self)
        finally:
            self._camera = saved_cam
            self.percept["looks"] = saved_looks          # "looks" stays the global camera's count
        self.percept["wrist_looks"] += 1
        self.percept["wrist_map_changes"] += int(bool(changed))
        self.percept["wrist_look_s"] += time.perf_counter() - t0
        return bool(changed)

    def _observe(self):
        """The global camera's look (unchanged), then the wrist camera's at the current joint state."""
        changed = super()._observe()
        if self._wrist_live and getattr(self, "_joint_positions", None) is not None:
            changed |= self._wrist_look(self._joint_positions)
        if getattr(self, "_wrist_dirty", False):
            self._wrist_dirty, changed = False, True
        return changed

    def _after_move(self, ok, points, times):
        """Looks along an executed move (see 2. in the module docstring)."""
        if not (self.WRIST_LOOKS_ALONG_MOVES and getattr(self, "_wrist_live", False)):
            return
        self._wrist_counters()
        if ok and points is not None and len(points):
            qs = wcam.path_samples(points, times, float(self._wrist.mount.get("look_hz", 5.0)))
        elif getattr(self, "_joint_positions", None) is not None:
            qs = [np.asarray(self._joint_positions, dtype=float)]
        else:
            return
        changed = False
        for q in qs:
            changed |= self._wrist_look(q)
            self.percept["wrist_move_looks"] += 1
        if not changed:
            return
        self._update_planning_scene()
        if self._wrist_in_step_away:        # inside a step-away move: no nested step-away; report at the next look
            self._wrist_dirty = True
            return
        self._wrist_in_step_away = True
        try:
            extra = float(self._step_away(charge="return"))
        finally:
            self._wrist_in_step_away = False
        if extra > 0.0:
            self.percept["wrist_step_aways"] += 1
            self._step_away_pending_s = float(getattr(self, "_step_away_pending_s", 0.0)) + extra

    def _step_away(self, charge="approach", touched=()):
        """The parent's step-away; its own motion is looked along without starting another step-away."""
        nested = self._wrist_in_step_away if hasattr(self, "_wrist_in_step_away") else False
        self._wrist_in_step_away = True
        try:
            return super()._step_away(charge=charge, touched=touched)
        finally:
            self._wrist_in_step_away = nested

    # ── the three ways a move is executed (parent code unchanged; the look follows it) ──
    def _execute_joint_path(self, points, t_from_start):
        ok = super()._execute_joint_path(points, t_from_start)
        self._after_move(ok, points, t_from_start)
        return ok

    def _cartesian_execute(self, res, traj_s):
        ok = super()._cartesian_execute(res, traj_s)
        P, T = self._traj_points(getattr(getattr(res, "solution", None), "joint_trajectory", None))
        self._after_move(ok, P, T)
        return ok

    def _move_group_result(self, goal, *a, **k):
        out = super()._move_group_result(goal, *a, **k)
        self._wrist_last_mg = out[0] if isinstance(out, tuple) else out
        return out

    def _move_to_joints(self, joints, vel=1.0):
        self._wrist_last_mg = None
        out = super()._move_to_joints(joints, vel)
        r = self._wrist_last_mg
        if r is not None:
            P, T = self._traj_points(getattr(getattr(r, "planned_trajectory", None), "joint_trajectory", None))
            self._after_move(bool(out[0]), P, T)
        return out

    def _traj_points(self, jt):
        """(points (K, 6) in JOINT_NAMES order, times (K,)) of a JointTrajectory, or (None, None)."""
        if jt is None or not getattr(jt, "points", None):
            return None, None
        try:
            order = [list(jt.joint_names).index(n) for n in self.JOINT_NAMES]
        except ValueError:
            return None, None
        P = np.array([[float(p.positions[k]) for k in order] for p in jt.points])
        T = np.array([float(p.time_from_start.sec) + 1e-9 * float(p.time_from_start.nanosec) for p in jt.points])
        return P, T

    # ── time of a step-away found during the final look / end stow goes to that transition ──
    def _final_look_from_park(self, info):
        made = super()._final_look_from_park(info)
        if made:
            self._flush_pending(info)
        return made

    def _stow_at_end(self, info):
        s = float(super()._stow_at_end(info))
        return s + self._flush_pending(info)

    def _flush_pending(self, info):
        x = float(getattr(self, "_step_away_pending_s", 0.0))
        self._step_away_pending_s = 0.0
        return self._charge_transition(info, x) if x > 0.0 else 0.0

    # ── the camera body in MoveIt ────────────────────────────────
    def _update_planning_scene(self):
        super()._update_planning_scene()
        if not self.WRIST_BODY_IN_SCENE or getattr(self, "_scene_pub", None) is None:
            return
        import time
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
        from shape_msgs.msg import SolidPrimitive
        m = self._wrist.mount if getattr(self, "_wrist", None) is not None else wcam.wrist_mount()
        scene = PlanningScene()
        scene.is_diff = True
        a = AttachedCollisionObject()
        a.link_name = "tool0"
        a.object.header.frame_id = "tool0"
        a.object.id = "wrist_camera"
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = [float(v) for v in m["body_size"]]
        p = Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in m["body_centre"])
        p.orientation.w = 1.0
        a.object.primitives.append(box)
        a.object.primitive_poses.append(p)
        a.object.operation = CollisionObject.ADD
        a.touch_links = ["wrist_3_link", "flange", "tool0"]
        scene.robot_state.attached_collision_objects.append(a)
        self._scene_pub.publish(scene)
        time.sleep(0.05)
