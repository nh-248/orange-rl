#!/usr/bin/env python3
"""
cluster_full_tree_env.py  (v2 -- botanically-structured rewrite)

Full-tree environment with a genuine bottom-up hierarchy:

    trunk -> 2-4 PRIMARY branches -> 1 FEEDER branch per primary -> 2-3
    fruit spawned directly at each feeder branch's tip

This replaces the v1 design, which spawned oranges independently of
branch geometry and floated branches near them -- producing visibly
disconnected fruit (see project history). Here, fruit placement is a
DIRECT CONSEQUENCE of feeder-branch tip position, not a separate random
process, which structurally guarantees every orange is attached to
something.

PLATFORM / COORDINATE OFFSET:
The physical UR5e sits on a 0.6m platform. This is NOT modelled as a
physical object in Gazebo -- it is purely a coordinate offset: the real
tree's true ground sits at z = -0.6 relative to the robot base frame
(z=0), not z=0. TRUNK_HEIGHT_RANGE is specified in REAL, ground-measured
metres (capped at the user's stated 1.5m real tree height), then placed
starting at that offset. All existing reach/workspace logic
(_is_in_workspace, REACH_MAX, etc.) is UNCHANGED and correct as-is,
since those are already relative to the robot's own base.

WHY ORANGE COUNT IS DERIVED, NOT SET:
Total oranges = sum of (2 or 3) fruit per feeder branch, and feeder
branch count = number of primary branches that placed successfully
(v1: exactly one feeder per primary). This is a deliberate simplification
of "several secondary branches per primary" from the target hierarchy --
collapsing the secondary/feeder distinction into one level keeps total
collision-object count bounded (roughly 2x n_primary branches + trunk,
not 15-25+), which matters directly for reset time and per-step corridor-
check cost. Extend to multiple feeders per primary later once this
version is validated, if denser clusters are wanted.

WHY THE OBSERVATION VECTOR IS UNCHANGED (still 22-dim):
Nearest-2 branch vectors in _get_collision_map() consider FEEDER
branches only (the ones locally relevant to a fruit's immediate
approach), not primary branches or the trunk -- consistent with the
project's existing philosophy that reachability is handled through
MASKING (both the IK-feasibility sweep and _corridor_clear, both
extended below to include primary branches and the trunk), not raw
observed state. This is a deliberate choice, not an oversight; revisit
only if found empirically insufficient.

KNOWN SIMPLIFICATIONS (flagged, not hidden):
  - Primary branches are not checked against each other for mutual
    overlap. Rare visual overlap is possible; low priority given the
    focus is reachability, not visual fidelity.
  - Exactly one feeder branch per primary in this version (see above).
  - Trunk is perfectly vertical, no lean.
  - All ranges below are estimates -- verify against your real tree
    before trusting results that depend on them.
"""
import time
import numpy as np
import rclpy
from gazebo_msgs.srv import SpawnEntity, GetModelList
from moveit_msgs.msg import PlanningScene, CollisionObject, Constraints, JointConstraint
from moveit_msgs.action import MoveGroup
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive

from orange_rl.cluster_foliage_env import ClusterFoliageEnv
from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv
from moveit_msgs.srv import GetStateValidity


class ClusterFullTreeEnv(ClusterFoliageEnv):

    # ── observation (overrides foliage's 22) ────────────────────────
    # Replaces foliage's 6 always-zero "collision flags" with the REAL 12-pose
    # IK/corridor feasibility of the current target, so the Q-net can SEE which
    # candidate poses actually work instead of reconstructing IK from
    # target_xyz+joints. Layout: target_xyz(3) + joints(6) + pose_feasibility(12)
    # + nearest-2 offsets(6) + remaining(1) = 28. Foliage env is untouched.
    OBS_DIM = 28

    # ── platform / trunk (VERIFY against your real tree) ────────────
    # IMPORTANT: Gazebo's own physics ground_plane sits at the SAME z=0
    # as the robot's base_link -- no platform gap is actually modelled
    # in this simulated world. So the trunk base must stay at z=0 (same
    # floor as everything else in this codebase), NOT offset downward --
    # an earlier version offset it to -0.6 to represent the real-world
    # platform gap, which caused the trunk to spawn PARTIALLY BELOW
    # Gazebo's actual physics floor (visibly punching through the
    # ground). Fixed by keeping the trunk at z=0 and instead treating
    # TRUNK_HEIGHT_RANGE as ONLY the above-platform portion of a real
    # tree -- nothing below the platform surface is reachable by the
    # arm or relevant to the task anyway.
    TRUNK_GROUND_OFFSET = 0.0
    # User requires trunk height >= 0.9m in sim (a genuine FLOOR, not a
    # ceiling). Combined with the 0.6m platform, this implies real tree
    # heights of at least 0.9+0.6=1.5m -- i.e. this now assumes real
    # trees run close to the stated 1.5m ceiling, relaxing the earlier
    # 1.0-1.5m range assumption. Revisit if real trees purchased end up
    # shorter than ~1.5m.
    TRUNK_HEIGHT_RANGE  = (1.2, 1.4)      # TALL -- clearly taller than the UR5e. The
                                          # fruit canopy is kept LOW on it (see
                                          # PRIMARY_SCAFFOLD_BAND) so the upper trunk is
                                          # bare, like a real citrus tree: a tall trunk
                                          # does NOT push fruit out of reach.
    TRUNK_RADIUS_RANGE  = (0.03, 0.05)    # narrowed -- 0.04-0.08 looked too thick in practice
    # Tree stands DIRECTLY IN FRONT of the robot along +y (the robot's own
    # forward/reach axis in this sim -- confirmed against Gazebo). x is a small
    # LATERAL jitter that keeps the trunk centred ahead of the base; y is the
    # FORWARD distance, kept FAR (~0.72-0.82 m) so the trunk sits past the
    # arm's immediate swing zone. The primaries then fan back TOWARD the robot
    # (see CENTER in _place_primary_branch) so feeder tips + fruit land
    # ~0.45-0.6 m out, inside the ~0.95 m reach sphere. (Replaces the earlier
    # hand-swapped x/y ranges, which left the two axes ambiguous.)
    TRUNK_BASE_X_RANGE  = (-0.08, 0.08)    # lateral jitter, centred ahead of base
    TRUNK_BASE_Y_RANGE  = (0.70, 0.80)     # forward distance along +y -- a small tree in
                                           # front of the arm. Moved ~5cm closer (was 0.75-0.85)
                                           # so more of the natural all-around canopy falls in
                                           # reach -> more reachable branches/fruit -> heavier
                                           # occlusion, WITHOUT narrowing the branch fan. Small
                                           # move to keep IK re-positioning comfortable.
                                           # Occlusion (branches in the way), not reach, is
                                           # the intended challenge.

    # ── robot self-collision exclusion (CRITICAL) ────────────────
    # No part of the tree (trunk, primary, or feeder) may be placed
    # closer than this to the robot's own base/reach column -- without
    # this, nothing prevented a branch from spawning directly through
    # the arm itself (the exact bug reported). This is a STATIC,
    # generous conservative cylinder around the robot's base (x=0,y=0),
    # NOT a substitute for MoveIt's own real-time collision-aware
    # planning (which still governs actual motion safety) -- it exists
    # purely to stop obviously-bad STATIC placements at spawn time,
    # before any motion is even attempted.
    ROBOT_COLUMN_RADIUS = 0.15
    ROBOT_COLUMN_BASE   = np.array([0.0, 0.0, -0.1], dtype=np.float32)
    ROBOT_COLUMN_TOP    = np.array([0.0, 0.0, 1.2], dtype=np.float32)

    # ── collection basket + deposit (2026-10-02) ─────────────────
    # Mirrors the real rig: the 2FG7 holds one fruit, so every pick ends with a
    # carry to the basket, and the NEXT attempt starts from the deposit pose.
    # Placement: on the platform at the robot's side, BEHIND the global camera's
    # plane (camera at y=0.30 looks +y) -> basket and arm-at-deposit stay out of
    # view; ~0.5 m from the shoulder. Mirror x if the other side is free.
    # Size: 0.32 x 0.26 floor holds 4x3 fruit (8 cm) per layer, 2 layers in 0.20 m
    # -> ~24 laid flat, 20+ dropped randomly (>= MAX_TOTAL_FRUIT; ~8.4 L of fruit at
    # 64% random packing vs 16.6 L volume). In sim picked fruit are deleted, so the
    # basket is geometry + deposit target; capacity matters on the real rig.
    BASKET_CENTER    = np.array([0.45, 0.15, 0.10], dtype=np.float32)   # box centre
    BASKET_SIZE      = np.array([0.32, 0.26, 0.20], dtype=np.float32)   # x, y, height
    BASKET_CLEARANCE = 0.05     # no tree part may spawn within this of the basket
    # tool0 above the basket centre, gripper pointing DOWN (180 deg about x). Height:
    # rim 0.20 + ~0.14 gripper (real picker offset) + 0.04 held-fruit radius + ~0.07
    # margin. VERIFY against the real gripper length.
    DEPOSIT_TOOL0    = np.array([0.45, 0.15, 0.45], dtype=np.float32)
    DEPOSIT_QUAT     = (1.0, 0.0, 0.0, 0.0)
    DEPOSIT_ENABLED  = True
    DEPOSIT_VEL      = 1.0      # SIM-ONLY speed-up of the carry move; the modelled time
                                # rescales its planned duration to REAL_VEL_SCALE
    REAL_VEL_SCALE   = 0.1      # real picker's max_velocity_scaling_factor

    # ── primary (scaffold) branches ──────────────────────────────
    N_PRIMARY_RANGE        = (2, 3)         # "2-3 at most" per direct feedback
    PRIMARY_SCAFFOLD_BAND  = (0.40, 0.68)   # fraction of trunk height where primaries emerge
                                            # (~0.48-0.95 m absolute -- a WIDE spread from a
                                            # low reachable band up to near the reach limit).
                                            # NOTE: the high end is mostly UNREACHABLE, so
                                            # expect fewer reachable fruit + more reach-retries
                                            # (slower resets); canopy-HEIGHT knob for comparisons.
    PRIMARY_LENGTH_RANGE   = (0.38, 0.55)
    PRIMARY_RADIUS         = 0.020          # thicker than feeder branches
    PRIMARY_TILT_RANGE_DEG = (50.0, 72.0)   # from vertical -- reach back toward the robot
                                            # without shooting the fruit-bearing tips up
                                            # out of the reach sphere

    # ── feeder branches (fruit-bearing) ──────────────────────────
    FEEDERS_PER_PRIMARY_RANGE = (1, 2)      # feeders per primary (was fixed at 1) -- the
                                            # main lever for orange count / real clusters:
                                            # 1-2 fruit-bearing twigs per scaffold branch,
                                            # attached at different points along it.
    FEEDER_ATTACH_FRAC_RANGE = (0.6, 1.0)   # along the primary's length, near its tip
    FEEDER_LENGTH_RANGE      = (0.10, 0.18) # SHORT twigs -- clearly shorter than the
                                            # 0.38-0.55 m primaries (were too long/grape-like)
    FEEDER_RADIUS            = 0.008
    FEEDER_EXTRA_DROOP_DEG   = (30.0, 50.0) # additional downward droop beyond the primary's own tilt

    # ── reachability guarantee (NOT a spawn filter) ──────────────
    # The feeder reach GATE was REMOVED: it confined fruit to the single most-
    # forward branch (unrealistic -- fruit dangling in open space, no occlusion).
    # Feeders now place on ALL front branches (subject only to the robot-column
    # + above-ground checks), so fruit is distributed with real branch occlusion.
    # To keep every episode clearable we instead require at least ONE orange
    # within this practical reach radius (see the retry in _spawn_cluster); with
    # the close, low canopy ~97% of trees already qualify, so it rarely triggers.
    REACH_PROXY = 0.85

    # ── fruit ─────────────────────────────────────────────────────
    FRUIT_SUBCLUSTER_RADIUS = 0.07          # MODERATE densify (heavy-occlusion study): tighter
                                            # than 0.09 for more fruit-fruit occlusion, but not
                                            # 0.06 (which broke spawning). Paired with front-loaded
                                            # primaries so feeder tips stay in reach -> denser fruit
                                            # SURVIVES the spawn gates this time. VERIFY via sanity.
    FRUIT_PER_FEEDER_RANGE  = (3, 4)        # denser clusters of 3-4 (heavy-occlusion study)
    MAX_TOTAL_FRUIT         = 20            # raised 15->20: denser-canopy study condition
                                           # (must match N_MAX_FRUIT obs/action slots). Denser
                                           # tree -> more fruit-fruit occlusion -> order may
                                           # matter more. (Physical rig stays ~15; this is a
                                           # denser SIM study condition, not the rig.)

    def __init__(self, n_oranges=5, cluster_radius=0.12, use_ik_mask=True,
                 with_foliage=True):
        # n_oranges/cluster_radius kept only for the with_foliage=False
        # fallback path (plain scattered cluster, no tree at all).
        super().__init__(n_oranges=n_oranges, cluster_radius=cluster_radius,
                          use_ik_mask=use_ik_mask, with_foliage=with_foliage,
                          n_branches=None)
        self.trunk = None
        self.primary_branches = []
        self._basket_spawned = False   # Gazebo basket model: spawned ONCE per process
        self._deposit_joints = None    # cached IK solution for the deposit pose
        self._last_deposit = None      # timing of the last carry-to-basket move
        # Monotonic counter for UNIQUE tree-entity names. Trunk/primary/feeder
        # names never repeat across the whole process, so a respawn can never
        # collide with a not-yet-deleted leftover -- this eliminates the
        # orphaned floating-branch race regardless of delete/spawn timing or
        # whether /get_model_list is loaded. (Oranges keep simple stable names:
        # they're deleted with a long natural settle before respawn and their
        # planning-scene objects self-heal by stable ID.)
        self._branch_uid = 0
        # self.branches (inherited attribute) holds FEEDER branches here --
        # reused deliberately so _get_collision_map / _corridor_clear /
        # _add_branch_to_scene / _spawn_branch all work unchanged.

        # Real MoveIt collision check for the robot's HOME pose against
        # whatever tree layout gets placed -- see _home_state_valid().
        # The ROBOT_COLUMN_RADIUS cylinder check (used during individual
        # branch placement) is a cheap geometric pre-filter, but it only
        # protects a column near the BASE -- it does not know where the
        # arm's home-pose elbow/wrist actually sit (offset from the
        # base), which is what this service call catches instead.
        self._state_validity_client = self._node.create_client(
            GetStateValidity, '/check_state_validity')

        # Verified-teardown support: /get_model_list (from libgazebo_ros_state.so)
        # lets us BLOCK until Gazebo has actually removed the previous episode's
        # entities before respawning -- see _wait_until_deleted. Availability is
        # probed once, lazily, and cached; if the state plugin isn't loaded we
        # fall back to a fixed settle instead of polling.
        self._model_list_client = self._node.create_client(
            GetModelList, '/get_model_list')
        self._model_list_available = None

        # Clear any tree/fruit entities left behind by a PREVIOUS run (e.g. a
        # Ctrl-C'd sanity test that never reached close()), so you don't have
        # to restart Gazebo between runs to get a clean world.
        self._sweep_orphan_tree_entities()

    # ── lifecycle ────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        # Deliberately do NOT null self.trunk / self.primary_branches here.
        # The previous episode's trunk + primaries must survive into
        # _spawn_cluster(), whose delete-before-rebuild block removes the real
        # Gazebo entities and planning-scene objects using each tracker's
        # CURRENT contents. Clearing them here made _delete_trunk() /
        # _delete_primaries() no-ops, leaking stale geometry every episode --
        # the name-colliding respawns then failed silently, producing the
        # detached branches / floating fruit. (First episode is safe: __init__
        # already sets both to None/[].)
        # Runs the normal ClusterOrangeApproachEnv reset chain, which itself
        # calls our OVERRIDDEN _spawn_cluster() at the right point, then
        # _select_next_target(), then _update_planning_scene().
        obs, info = ClusterOrangeApproachEnv.reset(self, seed=seed, options=options)
        self._census_reachable_from_home()
        self._ensure_basket()
        if self.DEPOSIT_ENABLED and self._deposit_joints is None:
            # solved ONCE, seeded from HOME (reset just homed the arm) -> deterministic
            self._deposit_joints = self._solve_ik_seeded(
                self.DEPOSIT_TOOL0, *self.DEPOSIT_QUAT, timeout_sec=1.0, log_debug=False)
            if self._deposit_joints is None:
                self._node.get_logger().error(
                    'deposit pose IK FAILED -> deposit DISABLED (arm will stay at pick '
                    'poses). Check DEPOSIT_TOOL0 / basket placement.')
                self.DEPOSIT_ENABLED = False
        return obs, info

    # ── collection basket + deposit ───────────────────────────────
    def _ensure_basket(self):
        """Spawn the static basket model in Gazebo once (it survives episode
        cleanup: the sweep only deletes trunk_/primary_/feeder_/orange_ names).
        Visual = open-top box (floor + 4 walls); collision = solid box."""
        if self._basket_spawned:
            return
        sx, sy, sz = (float(v) for v in self.BASKET_SIZE)
        t = 0.01                                           # wall thickness
        panels = [  # (x, y, z offset from centre, size x, y, z)
            (0, 0, -sz / 2 + t / 2, sx, sy, t),
            (sx / 2 - t / 2, 0, 0, t, sy, sz), (-sx / 2 + t / 2, 0, 0, t, sy, sz),
            (0, sy / 2 - t / 2, 0, sx, t, sz), (0, -sy / 2 + t / 2, 0, sx, t, sz)]
        visuals = "".join(
            f"<visual name='v{k}'><pose>{x} {y} {z} 0 0 0</pose>"
            f"<geometry><box><size>{a} {b} {c}</size></box></geometry>"
            f"<material><ambient>0.55 0.40 0.20 1</ambient>"
            f"<diffuse>0.55 0.40 0.20 1</diffuse></material></visual>"
            for k, (x, y, z, a, b, c) in enumerate(panels))
        sdf = (f"<sdf version='1.6'><model name='deposit_basket'><static>true</static>"
               f"<link name='link'>{visuals}<collision name='collision'><geometry><box>"
               f"<size>{sx} {sy} {sz}</size></box></geometry></collision></link>"
               f"</model></sdf>")
        if not self._spawn_client.wait_for_service(timeout_sec=5.0):
            self._node.get_logger().error('spawn_entity unavailable (basket)')
            return
        req = SpawnEntity.Request()
        req.name, req.xml = 'deposit_basket', sdf
        (req.initial_pose.position.x, req.initial_pose.position.y,
         req.initial_pose.position.z) = (float(v) for v in self.BASKET_CENTER)
        req.initial_pose.orientation.w = 1.0
        future = self._spawn_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        res = future.result()
        # 'already exists' = left over from an earlier run on the same Gazebo -> fine
        if res is not None and (res.success or 'exist' in res.status_message.lower()):
            self._basket_spawned = True
        else:
            self._node.get_logger().error(
                f'basket spawn failed: {None if res is None else res.status_message}')

    def _add_basket_to_scene(self):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = "col_basket"
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.BOX
        shape.dimensions = [float(v) for v in self.BASKET_SIZE]
        p = Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in self.BASKET_CENTER)
        p.orientation.w = 1.0
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.05)

    def _clears_basket(self, p0, p1, obstacle_radius):
        """True if segment p0-p1 stays >= obstacle_radius + BASKET_CLEARANCE from the
        basket box (sampled along the segment; exact enough for spawn gating)."""
        half = self.BASKET_SIZE / 2.0
        p0, p1 = np.asarray(p0, np.float32), np.asarray(p1, np.float32)
        for s in np.linspace(0.0, 1.0, 11):
            q = p0 + s * (p1 - p0)
            d = float(np.linalg.norm(np.maximum(np.abs(q - self.BASKET_CENTER) - half, 0.0)))
            if d < obstacle_radius + self.BASKET_CLEARANCE:
                return False
        return True

    def _after_pick(self):
        """Carry the fruit to the basket: move to the cached deposit configuration, so
        the next attempt starts there (as on the real rig). Timing is recorded in
        self._last_deposit for the high-level SMDP time model."""
        self._last_deposit = None
        if not self.DEPOSIT_ENABLED or getattr(self, "_deposit_joints", None) is None:
            return
        ok, plan_s, traj_s = self._move_to_joints(self._deposit_joints, vel=self.DEPOSIT_VEL)
        self._last_deposit = {"ok": ok, "plan_s": plan_s, "traj_s": traj_s,
                              "vel": self.DEPOSIT_VEL}
        if not ok:
            self._node.get_logger().warn('deposit move failed -> arm stays at pick pose')

    def _move_to_joints(self, joints, vel=1.0):
        """Plan + execute a joint-space goal with the shared planner settings.
        Returns (success, planning_time_s, planned_trajectory_duration_s)."""
        goal = MoveGroup.Goal()
        goal.request.group_name = "ur_manipulator"
        goal.request.planner_id = self.PLANNER_ID
        goal.request.num_planning_attempts = self.PLANNING_ATTEMPTS
        goal.request.allowed_planning_time = self.PLANNING_TIME
        goal.request.max_velocity_scaling_factor = float(vel)
        goal.request.max_acceleration_scaling_factor = float(vel)
        cs = Constraints()
        for name, q in zip(self.JOINT_NAMES, joints):
            jc = JointConstraint()
            jc.joint_name, jc.position = name, float(q)
            jc.tolerance_above = jc.tolerance_below = 0.05
            jc.weight = 1.0
            cs.joint_constraints.append(jc)
        goal.request.goal_constraints.append(cs)
        t0 = time.time()
        future = self._move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=15.0)
        gh = future.result()
        if gh is None or not gh.accepted:
            return False, time.time() - t0, 0.0
        rf = gh.get_result_async()
        rclpy.spin_until_future_complete(self._node, rf, timeout_sec=20.0)
        if rf.result() is None:
            return False, time.time() - t0, 0.0
        result = rf.result().result
        plan_s = float(getattr(result, "planning_time", 0.0) or (time.time() - t0))
        traj_s = 0.0
        try:
            pts = result.planned_trajectory.joint_trajectory.points
            if pts:
                tfs = pts[-1].time_from_start
                traj_s = float(tfs.sec) + 1e-9 * float(tfs.nanosec)
        except AttributeError:
            pass
        return result.error_code.val == 1, plan_s, traj_s

    # ── observation (28-dim; see OBS_DIM note above) ─────────────────
    def _get_observation(self):
        """Full-tree observation. Identical to foliage EXCEPT the 6 always-zero
        'collision flags' are replaced by the 12-dim per-pose feasibility of the
        CURRENT target -- self._cached_ik_mask, already computed by the live
        action mask, so this is free. 1.0 = that candidate pose is IK+corridor
        feasible right now, 0.0 = not. Because the 12 poses are 4 azimuths x 3
        heights, this directly tells the agent which SIDES/HEIGHTS of the fruit
        are blocked -- real spatial awareness grounded in IK, not a stub.
          [target_xyz(3), joints(6), pose_feasibility(12), nearest-2 offsets(6), remaining(1)]
        """
        tgt = (np.asarray(self.orange_position, dtype=np.float32)
               if self.orange_position is not None else np.zeros(3, dtype=np.float32))
        joints = self._get_joint_angles()

        # per-pose feasibility of the current target (poses only, not the skip bit)
        if self.target_idx is not None and self.use_ik_mask:
            # _pose_masks, NOT action_masks: inside the hierarchical env action_masks()
            # is the HIGH-level fruit mask (bug until 2026-10-02: the frozen low level
            # received fruit-slot legality here instead of per-pose feasibility).
            feas = self._pose_masks()[:self.N_POSES].astype(np.float32)
        else:
            feas = np.zeros(self.N_POSES, dtype=np.float32)

        # nearest-2 remaining oranges as relative offsets (as in foliage)
        neigh = np.zeros(6, dtype=np.float32)
        if self.orange_position is not None:
            others = [o for o in self.oranges
                      if not o["picked"] and o is not self._current_orange()]
            others.sort(key=lambda o: np.linalg.norm(o["pos"] - tgt))
            for i, o in enumerate(others[:2]):
                neigh[i * 3:(i + 1) * 3] = (o["pos"] - tgt).astype(np.float32)

        n_remaining = np.float32(sum(1 for o in self.oranges if not o["picked"]))
        return np.concatenate(
            [tgt, joints, feas, neigh, [n_remaining]]).astype(np.float32)

    def close(self):
        # Full reverse-order teardown so NOTHING is left in the world when the
        # process ends. Previously only the trunk was deleted here (primaries
        # never were), so stray primary branches survived into the NEXT run --
        # a fresh env has no Python record of the old process's entities, so it
        # could never clean them up. That was the residual-branches-across-runs
        # bug. _teardown_previous also removes feeders + fruit; the subsequent
        # super().close() calls are then harmless no-ops.
        self._teardown_previous()
        super().close()

    # ── authoritative teardown (kills the delete/respawn race) ────
    def _teardown_previous(self):
        """Delete the previous episode's/attempt's geometry in strict
        reverse-dependency order -- fruit -> feeders -> primaries -> trunk --
        then AUTHORITATIVELY sweep the world and BLOCK until it is genuinely
        clear before any respawn.

        The tracked deletes (below) also clear the planning-scene objects. But
        tracked deletes alone are NOT enough: entity names are STABLE across
        episodes, so if a respawn ever races a not-yet-finished delete, the
        colliding spawn is rejected and its old entity is left behind -- and
        because the Python trackers were already cleared, that entity is now
        UNTRACKED and nothing would ever delete it (the trunk-churn / floating-
        branch glitch). The /get_model_list sweep fixes that class of bug for
        good: it removes ANY trunk/primary_*/feeder_*/orange_* still present,
        tracked or not, then the barrier waits until none remain. First-episode
        trackers are empty and the world is clean, so this is cheap then."""
        tracked = ([o["name"] for o in self.oranges]
                   + [b["name"] for b in self.branches]
                   + [pb["name"] for pb in self.primary_branches]
                   + ([self.trunk["name"]] if self.trunk is not None else []))
        self._delete_cluster()     # fruit   (Gazebo; scene self-heals by stable ID)
        self._delete_branches()    # feeders (Gazebo + planning scene)
        self._delete_primaries()   # primaries (Gazebo + planning scene)
        self._delete_trunk()       # trunk   (Gazebo + planning scene)
        stray = self._list_present_tree_entities()   # untracked orphans, if any
        for name in stray:
            self._delete_entity(name)
        if stray:
            self._node.get_logger().warn(
                f'teardown: swept {len(stray)} untracked orphan entities '
                f'(raced respawn?): {stray}')
        # Barrier on the union. If /get_model_list is unavailable, `stray` is []
        # and the barrier falls back to a fixed settle on the tracked names.
        self._wait_until_deleted(list(set(tracked) | set(stray)))

    def _wait_until_deleted(self, names, timeout=2.0):
        """Block until Gazebo reports none of `names` remain in the world.
        Uses /get_model_list (from libgazebo_ros_state.so) when available,
        polling briefly and returning the instant everything is gone. If the
        state plugin isn't loaded, falls back to a SINGLE short fixed settle
        (never a timeout-wait), so resets don't stall. The hard `timeout`
        ceiling is only ever reached when something is genuinely still stuck --
        exactly when waiting beats building on top of stale geometry."""
        names = [n for n in names if n]
        if not names:
            return
        if self._model_list_available is None:   # one-time capability probe
            self._model_list_available = self._model_list_client.wait_for_service(
                timeout_sec=2.0)
            if not self._model_list_available:
                self._node.get_logger().warn(
                    '/get_model_list unavailable -- load libgazebo_ros_state.so '
                    'for verified teardown; using fixed-settle fallback')
        if not self._model_list_available:
            time.sleep(0.6)
            return
        deadline = time.time() + timeout
        remaining = set(names)
        while time.time() < deadline:
            req = GetModelList.Request()
            future = self._model_list_client.call_async(req)
            rclpy.spin_until_future_complete(self._node, future, timeout_sec=1.0)
            res = future.result()
            if res is not None and res.success:
                present = set(res.model_names)
                remaining = {n for n in names if n in present}
                if not remaining:
                    return
            time.sleep(0.1)
        self._node.get_logger().warn(
            f'teardown barrier: {sorted(remaining)} still present after '
            f'{timeout:.1f}s -- proceeding anyway')

    def _list_present_tree_entities(self):
        """Names of all tree/fruit models CURRENTLY in Gazebo (trunk,
        primary_*, feeder_*, orange_*) via /get_model_list; the robot + ground
        never match. Returns [] if the state plugin isn't loaded (probed once,
        cached) -- callers then fall back to tracked-only behaviour."""
        if self._model_list_available is None:   # one-time capability probe
            self._model_list_available = self._model_list_client.wait_for_service(
                timeout_sec=2.0)
            if not self._model_list_available:
                self._node.get_logger().warn(
                    '/get_model_list unavailable -- load libgazebo_ros_state.so '
                    'for authoritative teardown; using tracked-only deletes')
        if not self._model_list_available:
            return []
        req = GetModelList.Request()
        future = self._model_list_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=3.0)
        res = future.result()
        if res is None or not res.success:
            return []
        return [m for m in res.model_names
                if m == "trunk" or m.startswith("trunk_")
                or m.startswith("primary_") or m.startswith("feeder_")
                or m.startswith("orange_")]

    def _sweep_orphan_tree_entities(self):
        """Startup sweep: delete tree/fruit entities left in Gazebo by a
        PREVIOUS process (a fresh env has no Python record of them, so without
        this they linger until Gazebo is restarted). Same machinery as the
        per-episode teardown sweep."""
        stray = self._list_present_tree_entities()
        for name in stray:
            self._delete_entity(name)
        if stray:
            self._node.get_logger().warn(
                f'startup sweep: removed {len(stray)} orphan tree entities '
                f'from a previous run: {stray}')
            self._wait_until_deleted(stray)

    # ── FULL OVERRIDE: bottom-up tree + fruit generation ──────────
    def _spawn_cluster(self):
        if not self.with_foliage:
            self._teardown_previous()
            ClusterOrangeApproachEnv._spawn_cluster(self)
            return

        MAX_TREE_ATTEMPTS = 8
        for tree_attempt in range(MAX_TREE_ATTEMPTS):
            # Tear down everything from the PREVIOUS attempt (or previous
            # episode, on the first iteration) in strict reverse-dependency
            # order, and BLOCK until Gazebo confirms it is all gone, before
            # building anything new. See _teardown_previous -- this is what
            # stops a same-named respawn from landing on top of a not-yet-
            # removed entity, the race that produced the orphaned, floating
            # branches reported.
            self._teardown_previous()

            if not self._place_trunk():
                continue   # trunk itself failed placement -- retry whole tree

            n_primary = int(self.np_random.integers(
                self.N_PRIMARY_RANGE[0], self.N_PRIMARY_RANGE[1] + 1))

            for p in range(n_primary):
                primary = self._place_primary_branch(p)
                if primary is None:
                    continue
                self.primary_branches.append(primary)

                # Multiple feeders per primary. Each attaches at a different
                # point/azimuth along the same primary (see _place_feeder_branch),
                # so they spread out into a real cluster instead of one twig.
                # A feeder that can't be placed (column/reach) is just skipped.
                n_feeders = int(self.np_random.integers(
                    self.FEEDERS_PER_PRIMARY_RANGE[0],
                    self.FEEDERS_PER_PRIMARY_RANGE[1] + 1))
                for _f in range(n_feeders):
                    feeder = self._place_feeder_branch(primary, len(self.branches))
                    if feeder is None:
                        continue
                    self.branches.append(feeder)

                    n_fruit = int(self.np_random.integers(
                        self.FRUIT_PER_FEEDER_RANGE[0], self.FRUIT_PER_FEEDER_RANGE[1] + 1))
                    self._spawn_feeder_fruit(feeder, n_fruit)

            self._update_planning_scene()

            if not self._home_state_valid():
                self._node.get_logger().warn(
                    f'tree attempt {tree_attempt + 1}/{MAX_TREE_ATTEMPTS}: home pose '
                    f'in collision with the placed tree -- regenerating whole layout')
                continue

            # RETRY-ON-ZERO: a home-safe layout that nonetheless bore no fruit
            # (every feeder failed its column/reach placement) is treated as a
            # failed attempt and regenerated, not returned as an empty episode.
            # Together with the guaranteed fruit-at-tip in _spawn_feeder_fruit,
            # this drives the zero-orange rate to near zero.
            if len(self.oranges) == 0:
                self._node.get_logger().warn(
                    f'tree attempt {tree_attempt + 1}/{MAX_TREE_ATTEMPTS}: layout '
                    f'bore ZERO oranges -- regenerating whole layout')
                continue

            # GUARANTEE >=1 REACHABLE orange: with the reach gate removed, fruit
            # can spawn anywhere on the front branches, including out of reach.
            # Require at least one orange within REACH_PROXY so the episode is
            # clearable (else the arm can only skip). Cheap geometric proxy; the
            # close+low canopy means this rarely rejects.
            n_reachable = sum(1 for o in self.oranges
                              if np.linalg.norm(o["pos"]) <= self.REACH_PROXY)
            if n_reachable == 0:
                self._node.get_logger().warn(
                    f'tree attempt {tree_attempt + 1}/{MAX_TREE_ATTEMPTS}: no orange '
                    f'within reach ({self.REACH_PROXY:.2f} m) -- regenerating layout')
                continue

            self.N_ORANGES = len(self.oranges)   # bookkeeping only -- DERIVED
            return

        # All attempts exhausted -- tear down the last attempt's geometry
        # (verified) before falling back.
        self._node.get_logger().warn(
            f'full-tree spawn: no home-pose-safe layout found in '
            f'{MAX_TREE_ATTEMPTS} attempts -- falling back to flat cluster this episode')
        self._teardown_previous()
        ClusterOrangeApproachEnv._spawn_cluster(self)

    def _home_state_valid(self):
        """Ask MoveIt directly (via /check_state_validity) whether the
        robot's HOME joint configuration -- where every episode starts
        and returns to -- is in collision with whatever is CURRENTLY in
        the planning scene. This uses MoveIt's own real collision
        geometry for the robot, rather than approximating where its
        links are, which is what the earlier ROBOT_COLUMN_RADIUS cylinder
        check could not do correctly for a home pose offset from the
        base."""
        if not self._state_validity_client.wait_for_service(timeout_sec=3.0):
            self._node.get_logger().warn(
                '/check_state_validity unavailable -- skipping home-pose '
                'validity check this attempt (relying on the geometric '
                'ROBOT_COLUMN_RADIUS check only)')
            return True
        req = GetStateValidity.Request()
        req.group_name = "ur_manipulator"
        req.robot_state.joint_state.name = list(self.JOINT_NAMES)
        req.robot_state.joint_state.position = [0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0]
        future = self._state_validity_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        res = future.result()
        if res is None:
            self._node.get_logger().warn(
                '/check_state_validity call failed -- assuming valid this attempt')
            return True
        return bool(res.valid)
        
    def _goal_config_valid(self, joint_solution):
        """Ask MoveIt (via /check_state_validity) whether the WHOLE ARM,
        placed at `joint_solution` (a candidate pose's IK solution), is
        collision-free against the current planning scene. Catches goal
        configurations where the gripper reaches the fruit but the elbow/
        forearm/wrist intersects a branch or the trunk -- exactly the
        goal-in-collision plan-fails the straight-line corridor check
        cannot see. Returns True if valid (safe to attempt)."""
        if not self._state_validity_client.wait_for_service(timeout_sec=1.0):
            return True   # service down -> don't reject; fall back to planner
        req = GetStateValidity.Request()
        req.group_name = "ur_manipulator"
        req.robot_state.joint_state.name = list(self.JOINT_NAMES)
        req.robot_state.joint_state.position = [float(q) for q in joint_solution]
        future = self._state_validity_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=2.0)
        res = future.result()
        if res is None:
            return True   # call failed -> don't reject; let the planner decide
        return bool(res.valid)    

    # ── trunk ─────────────────────────────────────────────────────
    def _place_trunk(self):
        height = float(self.np_random.uniform(*self.TRUNK_HEIGHT_RANGE))
        radius = float(self.np_random.uniform(*self.TRUNK_RADIUS_RANGE))

        for attempt in range(40):
            base_x = float(self.np_random.uniform(*self.TRUNK_BASE_X_RANGE))
            base_y = float(self.np_random.uniform(*self.TRUNK_BASE_Y_RANGE))
            base = np.array([base_x, base_y, self.TRUNK_GROUND_OFFSET], dtype=np.float32)
            top = base + np.array([0.0, 0.0, height], dtype=np.float32)

            if not self._clears_robot_column(base, top, radius):
                continue

            name = f"trunk_{self._branch_uid}"
            self._branch_uid += 1
            if self._spawn_trunk(name, base, height, radius):
                self.trunk = dict(base=base, top=top, radius=radius,
                                  height=height, name=name)
                return True
            return False   # spawn service itself failed -- not a placement issue

        self._node.get_logger().warn(
            'trunk: no placement clearing the robot column in 40 tries')
        return False

    def _spawn_trunk(self, name, base, height, radius):
        sdf = f"""
        <sdf version='1.6'>
          <model name='{name}'>
            <static>true</static>
            <link name='link'>
              <visual name='visual'>
                <geometry><cylinder>
                  <radius>{radius}</radius><length>{height}</length>
                </cylinder></geometry>
                <material>
                  <ambient>0.25 0.15 0.08 1</ambient>
                  <diffuse>0.25 0.15 0.08 1</diffuse>
                </material>
              </visual>
              <collision name='collision'>
                <geometry><cylinder>
                  <radius>{radius}</radius><length>{height}</length>
                </cylinder></geometry>
              </collision>
            </link>
          </model>
        </sdf>"""
        if not self._spawn_client.wait_for_service(timeout_sec=5.0):
            self._node.get_logger().error('spawn_entity service unavailable (trunk)')
            return False
        req = SpawnEntity.Request()
        req.name = name
        req.xml = sdf
        req.initial_pose.position.x = float(base[0])
        req.initial_pose.position.y = float(base[1])
        req.initial_pose.position.z = float(base[2] + height / 2.0)  # SDF cylinder centered
        req.initial_pose.orientation.w = 1.0
        future = self._spawn_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        res = future.result()
        if res is None:
            self._node.get_logger().error(
                f'spawn call timed out / returned no result for {name}')
            return False
        if not res.success:
            self._node.get_logger().error(
                f'spawn of {name} rejected by Gazebo: {res.status_message}')
            return False
        return True

    def _delete_trunk(self):
        if self.trunk is not None:
            self._delete_entity(self.trunk["name"])
            self._remove_trunk_from_scene()
        self.trunk = None

    def _add_trunk_to_scene(self):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = "col_trunk"
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.CYLINDER
        shape.dimensions = [self.trunk["height"], self.trunk["radius"]]
        p = Pose()
        p.position.x = float(self.trunk["base"][0])
        p.position.y = float(self.trunk["base"][1])
        p.position.z = float(self.trunk["base"][2] + self.trunk["height"] / 2.0)
        p.orientation.w = 1.0
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.15)

    def _remove_trunk_from_scene(self):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = "col_trunk"
        obj.operation = CollisionObject.REMOVE
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.1)

    @staticmethod
    def _quat_for_axis(axis):
        """Quaternion rotating local +Z (a cylinder's default long axis)
        to point along the given (normalized) direction vector. Used
        instead of hand-deriving tilt/azimuth quaternions separately from
        position math -- guarantees the RENDERED cylinder always points
        exactly where the position/tip calculations assume it does. This
        fixes a real bug: feeder branches previously used a position
        computed from a downward-pointing axis, but an orientation
        (_tilt_quat) that always pointed upward regardless -- the two
        disagreed, so the rendered branch appeared disconnected/floating."""
        z = np.array([0.0, 0.0, 1.0])
        axis = axis / (np.linalg.norm(axis) + 1e-9)
        dot = float(np.dot(z, axis))
        if dot > 0.999999:
            return (0.0, 0.0, 0.0, 1.0)
        if dot < -0.999999:
            return (1.0, 0.0, 0.0, 0.0)   # 180 degrees, arbitrary perpendicular axis
        cross = np.cross(z, axis)
        s = np.sqrt((1.0 + dot) * 2.0)
        invs = 1.0 / s
        return (float(cross[0] * invs), float(cross[1] * invs),
                float(cross[2] * invs), float(s * 0.5))

    def _clears_robot_column(self, p0, p1, obstacle_radius):
        """True if segment p0-p1 (a candidate trunk/primary/feeder span)
        stays clear of the robot's own base/reach column by at least
        ROBOT_COLUMN_RADIUS + the obstacle's own radius. p0==p1 works
        too (degenerate segment = a point, e.g. for fruit)."""
        d = self._seg_seg_dist(p0, p1, self.ROBOT_COLUMN_BASE, self.ROBOT_COLUMN_TOP)
        if d < (self.ROBOT_COLUMN_RADIUS + obstacle_radius):
            return False
        # ...and of the collection basket (same spawn-time gate, 2026-10-02)
        return self._clears_basket(p0, p1, obstacle_radius)

    # ── primary (scaffold) branches ──────────────────────────────
    def _place_primary_branch(self, idx):
        trunk = self.trunk
        n_primary_hint = max(self.N_PRIMARY_RANGE[1], 1)
        length = float(self.np_random.uniform(*self.PRIMARY_LENGTH_RANGE))

        for attempt in range(40):
            frac = self.np_random.uniform(*self.PRIMARY_SCAFFOLD_BAND)
            insertion_z = trunk["base"][2] + frac * trunk["height"]

            # Spread primaries evenly across a fan rather than using fully
            # random azimuths (avoids them all bunching on one side); jitter
            # is re-sampled each attempt, so a rejected placement gets a
            # genuinely different candidate on retry, not a re-check of the same.
            #
            # CENTER = -pi/2 points the fan along -y, i.e. back TOWARD the robot
            # at the origin (the trunk stands out ahead at +y). This is what
            # pulls the feeder tips -- and therefore the fruit -- into the arm's
            # reach cone (~0.45-0.6 m out) instead of stranding them out at the
            # trunk's ~0.75 m distance. Keep CENTER consistent with
            # TRUNK_BASE_*_RANGE: if the trunk's forward axis ever changes,
            # re-point CENTER to face the robot.
            spread = np.deg2rad(140)              # half-fan width (+/-70 deg => 140 deg cone).changed from 70 to 140 to span most of the tree
                                                 # Concentrates primaries into the front cone
                                                 # so 2-3 branches bear reachable fruit rather
                                                 # than spraying it to the unreachable sides.
            CENTER = -np.pi / 2                   # face the robot (trunk is at +y)
            if n_primary_hint > 1:
                base_azim = CENTER - spread + (2 * spread) * (idx / (n_primary_hint - 1))
            else:
                base_azim = CENTER
            azim = base_azim + self.np_random.uniform(-np.deg2rad(25), np.deg2rad(25))

            insertion_xy = trunk["base"][:2] + trunk["radius"] * np.array(
                [np.cos(azim), np.sin(azim)])
            insertion = np.array([insertion_xy[0], insertion_xy[1], insertion_z],
                                  dtype=np.float32)

            tilt = np.deg2rad(self.np_random.uniform(*self.PRIMARY_TILT_RANGE_DEG))
            axis = np.array([np.sin(tilt) * np.cos(azim),
                              np.sin(tilt) * np.sin(azim),
                              np.cos(tilt)], dtype=np.float32)   # upward/outward reach
            axis = axis / (np.linalg.norm(axis) + 1e-9)
            pos = insertion + axis * (length / 2.0)   # cylinder CENTRE
            tip = insertion + axis * length

            if not self._clears_robot_column(insertion, tip, self.PRIMARY_RADIUS):
                continue

            quat = self._quat_for_axis(axis)   # orientation derived directly from axis
            name = f"primary_{self._branch_uid}"
            self._branch_uid += 1
            if not self._spawn_primary(name, pos, quat, length):
                return None
            self._spin_once()
            return dict(name=name, pos=pos, quat=quat, axis=axis,
                        insertion=insertion, length=length)

        self._node.get_logger().warn(
            f'primary_{idx}: no placement clearing the robot column in 40 tries')
        return None

    def _spawn_primary(self, name, pos, quat, length):
        sdf = f"""
        <sdf version='1.6'>
          <model name='{name}'>
            <static>true</static>
            <link name='link'>
              <visual name='visual'>
                <geometry><cylinder>
                  <radius>{self.PRIMARY_RADIUS}</radius><length>{length}</length>
                </cylinder></geometry>
                <material>
                  <ambient>0.30 0.19 0.10 1</ambient>
                  <diffuse>0.30 0.19 0.10 1</diffuse>
                </material>
              </visual>
              <collision name='collision'>
                <geometry><cylinder>
                  <radius>{self.PRIMARY_RADIUS}</radius><length>{length}</length>
                </cylinder></geometry>
              </collision>
            </link>
          </model>
        </sdf>"""
        if not self._spawn_client.wait_for_service(timeout_sec=5.0):
            self._node.get_logger().error('spawn_entity service unavailable (primary)')
            return False
        req = SpawnEntity.Request()
        req.name = name
        req.xml = sdf
        req.initial_pose.position.x, req.initial_pose.position.y, \
            req.initial_pose.position.z = map(float, pos)
        req.initial_pose.orientation.x, req.initial_pose.orientation.y, \
            req.initial_pose.orientation.z, req.initial_pose.orientation.w = map(float, quat)
        future = self._spawn_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        res = future.result()
        if res is None:
            self._node.get_logger().error(
                f'spawn call timed out / returned no result for {name}')
            return False
        if not res.success:
            self._node.get_logger().error(
                f'spawn of {name} rejected by Gazebo: {res.status_message}')
            return False
        return True

    def _add_primary_to_scene(self, primary):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = f"col_{primary['name']}"
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.CYLINDER
        shape.dimensions = [primary["length"], self.PRIMARY_RADIUS]
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, primary["pos"])
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = \
            map(float, primary["quat"])
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.15)

    def _remove_primary_from_scene(self, primary):
        scene = PlanningScene(); scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = f"col_{primary['name']}"
        obj.operation = CollisionObject.REMOVE
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.1)

    def _delete_primaries(self):
        """Delete all currently-tracked primary branches from Gazebo AND
        the planning scene, using their CURRENT names/entries -- must be
        called BEFORE self.primary_branches is overwritten, or these
        entities become permanently orphaned (never deleted, but also no
        longer tracked in Python), which is the root cause of the
        floating/disconnected geometry reported: primaries and feeders
        were previously never deleted between resets or retries at all,
        only the Python list was reset, silently leaving every prior
        episode's/attempt's branches behind in the simulation."""
        for pb in self.primary_branches:
            self._delete_entity(pb["name"])
            self._remove_primary_from_scene(pb)
        self.primary_branches = []

    # ── feeder branches (reuse existing branch machinery: same
    #    _spawn_branch/_add_branch_to_scene helpers, temporarily
    #    pointed at feeder-scale dimensions) ──────────────────────
    def _place_feeder_branch(self, primary, idx):
        length = float(self.np_random.uniform(*self.FEEDER_LENGTH_RANGE))

        for attempt in range(40):
            frac = self.np_random.uniform(*self.FEEDER_ATTACH_FRAC_RANGE)
            attach = primary["insertion"] + primary["axis"] * (primary["length"] * frac)

            # quat is derived DIRECTLY from axis via _quat_for_axis (same
            # general-purpose helper used for primary branches) --
            # guarantees the rendered cylinder and the position/tip math
            # can never disagree, regardless of tilt angle.
            extra_droop = np.deg2rad(self.np_random.uniform(*self.FEEDER_EXTRA_DROOP_DEG))
            feeder_tilt = np.deg2rad(90.0) + extra_droop   # >90 deg -> genuinely downward
            azim = np.arctan2(primary["axis"][1], primary["axis"][0])
            azim += self.np_random.uniform(-np.deg2rad(20), np.deg2rad(20))

            axis = np.array([np.sin(feeder_tilt) * np.cos(azim),
                              np.sin(feeder_tilt) * np.sin(azim),
                              np.cos(feeder_tilt)], dtype=np.float32)  # cos(>90) < 0 naturally
            axis = axis / (np.linalg.norm(axis) + 1e-9)
            pos = attach + axis * (length / 2.0)
            tip = attach + axis * length

            if not self._clears_robot_column(attach, tip, self.FEEDER_RADIUS):
                continue

            # (Reach gate REMOVED. Feeders place on ALL front branches so fruit
            # is distributed with real branch occlusion, not confined to the one
            # most-forward branch. The feeder tip only needs to clear the robot
            # column; whether the resulting fruit is reachable is left to the IK
            # mask at action time, and the _spawn_cluster retry guarantees >=1
            # orange lands within REACH_PROXY so the episode is still clearable.)

            quat = self._quat_for_axis(axis)
            name = f"feeder_{self._branch_uid}"
            self._branch_uid += 1
            # Temporarily point BRANCH_LENGTH/BRANCH_RADIUS at feeder sizing
            # so the INHERITED _spawn_branch/_add_branch_to_scene (foliage-
            # era helpers) produce a correctly-sized feeder cylinder without
            # duplicating that spawn code a third time.
            orig_len, orig_rad = self.BRANCH_LENGTH, self.BRANCH_RADIUS
            self.BRANCH_LENGTH, self.BRANCH_RADIUS = length, self.FEEDER_RADIUS
            try:
                spawned = self._spawn_branch(name, pos, quat)
            finally:
                self.BRANCH_LENGTH, self.BRANCH_RADIUS = orig_len, orig_rad
            if not spawned:
                return None
            self._spin_once()
            return dict(name=name, pos=pos, quat=quat, axis=axis, tip=tip,
                        length=length, primary_name=primary["name"])

        self._node.get_logger().warn(
            f'feeder_{idx}: no placement clearing the robot column in 40 tries')
        return None

    # ── fruit: spawned directly at each feeder tip ──────────────
    def _spawn_feeder_fruit(self, feeder, n_fruit):
        placed = 0
        attempts = 0
        while placed < n_fruit and attempts < 100:
            attempts += 1
            if attempts == 1:
                # GUARANTEE: the first fruit hangs EXACTLY at the feeder tip
                # (which already passed the reach/column gate), so a placed
                # feeder almost always bears >=1 orange. Later attempts use
                # random offsets: horizontal symmetric; vertical biased so fruit
                # hangs AT OR BELOW the tip (gravity), not above it.
                offset = np.zeros(3, dtype=np.float32)
            else:
                offset_xy = self.np_random.uniform(
                    -self.FRUIT_SUBCLUSTER_RADIUS, self.FRUIT_SUBCLUSTER_RADIUS, size=2)
                offset_z = self.np_random.uniform(-self.FRUIT_SUBCLUSTER_RADIUS, 0.0)
                offset = np.array([offset_xy[0], offset_xy[1], offset_z], dtype=np.float32)
            pos = (feeder["tip"] + offset).astype(np.float32)

            if len(self.oranges) >= self.MAX_TOTAL_FRUIT:
                return   # global cap (matches the high-level 15-slot obs/action space)

            d = np.sqrt(pos[0]**2 + pos[1]**2 + pos[2]**2)#aug24
            '''
            if not self._is_in_workspace(pos) or pos[2] < 0.25:
                continue
            '''
            if d < 0.15 or d > 1.40 or pos[2] < 0.3:   # allow a larger out-of-reach shell (was 1.20)
                continue                                # -> far/back feeders also bear (unreachable)
                                                        # fruit, so a realistic tree has fruit on ALL
                                                        # branches; census marks them unreachable and
                                                        # the defer-cap abandons them.
            if any(np.linalg.norm(pos - o["pos"]) < 0.10 for o in self.oranges):
                continue
            if self.trunk is not None and self._seg_point_dist(
                    self.trunk["base"], self.trunk["top"], pos) < (
                    self.trunk["radius"] + self.ORANGE_RADIUS + self.OVERLAP_MARGIN):
                continue
            if not self._clears_robot_column(pos, pos, self.ORANGE_RADIUS):
                continue

            name = f"orange_{len(self.oranges)}"
            if self._spawn_orange(name, pos):
                self.oranges.append({"name": name, "pos": pos,
                                      "picked": False, "resolved": False,
                                      "deferred_at": None,
                                      "was_deferred": False,   # ever deferred -> defer-and-return metric
                                      "defer_count": 0,        # # high-level retries -> defer-cap
                                      "last_true_feasibility": -1.0,  # low->high feedback (-1 = never tried)
                                      "reachable_from_home": False,
                                      "parent_primary": feeder.get("primary_name")})
                placed += 1

        if placed < n_fruit:
            self._node.get_logger().warn(
                f'{feeder["name"]}: placed only {placed}/{n_fruit} fruit '
                f'(feeder tip {np.round(feeder["tip"], 2)}) -- remaining fruit '
                f'rejected by the workspace/z/trunk/robot-column gates; the '
                f'feeder tip may be out of reach (tree too far or too high) '
                f'for this layout')

    # ── scene assembly: oranges+gripper (base) + feeder+ground
    #    (inherited, reusing self.branches=feeder) + primary + trunk ──
    def _update_planning_scene(self):
        super()._update_planning_scene()   # oranges+gripper, feeder branches, ground
        for primary in self.primary_branches:
            self._add_primary_to_scene(primary)
        if self.trunk is not None:
            self._add_trunk_to_scene()
        self._add_basket_to_scene()        # collection basket (static)

    # ── corridor check: TRUNK + PRIMARY branches (the occlusion signal) ──
    def _corridor_clear(self, pose):
        # The straight pre-grasp -> fruit approach must clear the TRUNK and every
        # PRIMARY (scaffold) branch. RESTORED (was trunk-only) now that fruit is
        # genuinely distributed on multiple branches: a fruit behind a primary
        # reads as low-feasibility, forcing the arm to approach from a clear
        # angle -- exactly the real-world branch occlusion the sequencing must
        # navigate, and the whole point of the redesign. FEEDERS and sibling
        # oranges are deliberately NOT checked (every fruit sits on its own
        # feeder tip, so that check is non-discriminative and self-walls); MoveIt
        # still avoids them at plan time. If feasible poses collapse to ~0 again,
        # relax WRIST_RADIUS or drop back to trunk-only.
        if self.orange_position is None:
            return True
        a = np.asarray(pose[:3], dtype=np.float32)
        b = np.asarray(self.orange_position, dtype=np.float32)
        # A fruit is NOT occluded by the primary it hangs from -- skip its own
        # parent primary, else every fruit's own scaffold branch walls it and
        # feasible poses collapse to ~0. Occlusion then comes only from OTHER
        # primaries (the real signal).
        own_primary = None
        if self.target_idx is not None and 0 <= self.target_idx < len(self.oranges):
            own_primary = self.oranges[self.target_idx].get("parent_primary")
        for primary in self.primary_branches:
            if primary["name"] == own_primary:
                continue
            half = primary["length"] / 2.0
            p0 = primary["pos"] - primary["axis"] * half
            p1 = primary["pos"] + primary["axis"] * half
            if self._seg_seg_dist(a, b, p0, p1) < (self.WRIST_RADIUS + self.PRIMARY_RADIUS):
                return False
        if self.trunk is not None:
            if self._seg_seg_dist(a, b, self.trunk["base"], self.trunk["top"]) < (
                    self.WRIST_RADIUS + self.trunk["radius"]):
                return False
        # NEW: sibling oranges are real obstacles MoveIt sees -- check them too
        # (not the target itself). Catches poses blocked by neighboring fruit.
        cur = self._current_orange()
        for o in self.oranges:
            if o["picked"] or o is cur:
                continue
            if self._seg_point_dist(a, b, o["pos"]) < (self.WRIST_RADIUS + self.ORANGE_RADIUS):
                return False
        return True

    def _census_reachable_from_home(self):
        """Full-tree override: reachable_from_home must match ACTION-TIME feasibility
        (IK **and** corridor), not IK alone. The base census was IK-only, so a fruit
        occluded by a primary / trunk / sibling-orange (valid IK but blocked
        corridor) was wrongly marked reachable -> reachable-from-home read ~100%
        and defer_return (picked AND NOT reachable_from_home) read 0 BY
        CONSTRUCTION, making defer-and-return unmeasurable. Adding the corridor
        check makes fruit-occluded fruit correctly count as unreachable-from-home."""
        # tag each fruit FRONT vs BACK: front = on the robot's side of the trunk
        # (fruit.y < trunk.y), i.e. the accessible robot-facing 180 deg. Used for the
        # front-180 clearance metric (the real accessible-side number) vs overall.
        trunk_y = self.trunk["base"][1] if self.trunk is not None else 0.0
        for o in self.oranges:
            o["is_front"] = bool(o["pos"][1] < trunk_y)
        if not self.use_ik_mask:
            for o in self.oranges:
                o["reachable_from_home"] = True
            return
        saved_target, saved_pos = self.target_idx, self.orange_position
        for i, o in enumerate(self.oranges):
            self.target_idx = i
            self.orange_position = o["pos"].astype(np.float32)
            mask = self._compute_ik_feasibility_mask()
            # match action-time feasibility: also require a clear approach corridor
            for k in range(self.N_POSES):
                if mask[k] and not self._corridor_clear(self._get_candidate_pose(k)):
                    mask[k] = False
            o["reachable_from_home"] = bool(np.any(mask[:self.N_POSES]))
        self.target_idx, self.orange_position = saved_target, saved_pos
        self._mask_config = None   # invalidate cache -> next real mask recomputes
