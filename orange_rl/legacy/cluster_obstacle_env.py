#!/usr/bin/env python3
"""
cluster_obstacle_env.py

Obstacle-augmented version of the cluster MDP env. Subclasses
ClusterOrangeApproachEnv so ALL validated logic (MDP, seeded IK,
reachability-aware masking, nearest-target selection, the
use_ik_mask guard) is inherited unchanged. This file ONLY adds a
branch obstacle. The baseline env is not modified.

DESIGN (per discussion):
- The obstacle is handled by the EXISTING reachability mask. We do NOT
  hand-code which azimuths it blocks. Because IK runs with
  avoid_collisions=True, a pose blocked by the branch fails IK and is
  masked automatically, per target. So the branch is "just another
  collision object" and the inherited mask does the rest. This is the
  cleaner, stronger story: reachability-aware masking handles foliage
  with no obstacle-specific masking code.

- Placement is VALIDATED, not blind. The branch is anchored between the
  robot base and the nearest-to-base orange (physically realistic), then
  reject-and-resampled until it (a) does not overlap any orange and
  (b) actually REDUCES the feasible-pose count for the affected orange
  into a target band (genuine-but-survivable obstruction). A branch that
  obstructs nothing, or that walls off an orange entirely, is rejected.

- n_obstacles defaults to 1 (correct first-run choice) but is a
  parameter, so density can be scaled later with no code change.

Toggle obstacle on/off via with_obstacle so the SAME class can serve the
"obstacle vs no-obstacle" comparison if desired.
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import time
import numpy as np
import rclpy
from gazebo_msgs.srv import SpawnEntity, DeleteEntity
from moveit_msgs.msg import PlanningScene, CollisionObject
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive

from orange_rl.cluster_orange_approach_env import ClusterOrangeApproachEnv


class ClusterObstacleEnv(ClusterOrangeApproachEnv):

    # Branch geometry (realistic thin branch)
    OBSTACLE_RADIUS = 0.012      # ~2.4 cm diameter
    OBSTACLE_HEIGHT = 0.30
    OBSTACLE_DIST   = 0.22       # standoff from the anchor orange (approach corridor)

    # Placement-validation bands
    MIN_CLEAR_FROM_ORANGE = 0.07   # branch must be >= this from every orange centre
    FEASIBLE_BAND = (3, 10)        # branch must leave anchor orange with N feasible
                                   # poses in [lo, hi]: some blocked, but not walled off

    def __init__(self, n_oranges=4, cluster_radius=0.18, use_ik_mask=True,
                 with_obstacle=True, n_obstacles=1):
        super().__init__(n_oranges=n_oranges, cluster_radius=cluster_radius,
                         use_ik_mask=use_ik_mask)
        self.with_obstacle = with_obstacle
        self.n_obstacles = n_obstacles
        self.obstacles = []          # list of {name, pos}

    # ── Episode lifecycle ────────────────────────────────────────
    def reset(self, seed=None, options=None):
        # Parent reset spawns the cluster, picks the first target, builds
        # the scene, and (if use_ik_mask) computes the first mask.
        obs, info = super().reset(seed=seed, options=options)

        if not self.with_obstacle:
            return obs, info

        self._delete_obstacles()
        placed = self._place_obstacles()
        if placed:
            # Rebuild scene WITH the branch(es), then recompute the mask so
            # the very first decision already reflects the obstacle.
            self._update_planning_scene()
            if self.use_ik_mask:
                self._cached_ik_mask = self._compute_ik_feasibility_mask()
            self._spin_once()
            obs = self._get_observation()
        return obs, info

    # ── Validated placement ──────────────────────────────────────
    def _place_obstacles(self):
        """Anchor a branch between base and the nearest-to-base orange,
        reject-and-resample until it is clear of all oranges AND actually
        reduces the anchor orange's feasible-pose count into FEASIBLE_BAND.
        Returns True if at least one obstacle was placed."""
        self.obstacles = []
        if not self.oranges:
            return False

        # nearest-to-base orange = realistic anchor (branch between robot and fruit)
        base = np.zeros(3, dtype=np.float32)
        unresolved = [o for o in self.oranges if not o["resolved"]]
        if not unresolved:
            return False
        anchor = min(unresolved, key=lambda o: np.linalg.norm(o["pos"] - base))

        lo, hi = self.FEASIBLE_BAND
        for k in range(self.n_obstacles):
            placed_this = False
            for attempt in range(40):
                pos = self._sample_obstacle_pos(anchor["pos"])
                if pos is None:
                    continue
                if not self._clear_of_oranges(pos):
                    continue
                # provisional spawn so IK sees it, then check it bites
                name = f"branch_{k}"
                if not self._spawn_obstacle(name, pos):
                    continue
                self._add_obstacle_to_scene(name, pos)
                self._spin_once()
                # temporarily target the anchor to measure its feasibility
                feas = self._count_feasible_for(anchor)
                if lo <= feas <= hi:
                    self.obstacles.append({"name": name, "pos": pos})
                    placed_this = True
                    break
                else:
                    # didn't obstruct usefully (or walled off) -> remove, retry
                    self._delete_entity(name)
                    self._remove_obstacle_from_scene(name)
                    self._spin_once()
            if not placed_this:
                self._node.get_logger().warn(
                    f'branch_{k}: no valid placement found in 40 tries; skipping')
        return len(self.obstacles) > 0

    def _sample_obstacle_pos(self, anchor_pos):
        """A point near the approach corridor of the anchor orange: at the
        standoff distance, at a random azimuth, jittered in height."""
        ang = self.np_random.uniform(0, 2 * np.pi)
        pos = np.array([
            anchor_pos[0] + self.OBSTACLE_DIST * np.cos(ang),
            anchor_pos[1] + self.OBSTACLE_DIST * np.sin(ang),
            anchor_pos[2] + self.np_random.uniform(-0.04, 0.04),
        ], dtype=np.float32)
        if not self._is_in_workspace(pos) or pos[2] < 0.25:
            return None
        return pos

    def _clear_of_oranges(self, pos):
        return all(np.linalg.norm(pos - o["pos"]) >= self.MIN_CLEAR_FROM_ORANGE
                   for o in self.oranges)

    def _count_feasible_for(self, orange):
        """Feasible-pose count for a specific orange from the current arm
        configuration. Temporarily points orange_position at it, reusing
        the inherited per-pose IK check, then restores the real target."""
        saved = self.orange_position
        self.orange_position = orange["pos"].astype(np.float32)
        feasible = 0
        for i in range(self.N_POSES):
            pose = self._get_candidate_pose(i)
            qx, qy, qz, qw = self._get_approach_orientation(pose)
            if self._solve_ik_seeded(pose, qx, qy, qz, qw,
                                     timeout_sec=0.6, log_debug=False) is not None:
                feasible += 1
        self.orange_position = saved
        return feasible

    # ── Scene + Gazebo for the branch ────────────────────────────
    def _add_obstacle_to_scene(self, name, pos):
        scene = PlanningScene()
        scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = f"col_{name}"
        shape = SolidPrimitive()
        shape.type = SolidPrimitive.CYLINDER
        shape.dimensions = [self.OBSTACLE_HEIGHT, self.OBSTACLE_RADIUS]
        p = Pose()
        p.position.x, p.position.y, p.position.z = map(float, pos)
        p.orientation.w = 1.0
        obj.primitives.append(shape)
        obj.primitive_poses.append(p)
        obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.2)

    def _remove_obstacle_from_scene(self, name):
        scene = PlanningScene()
        scene.is_diff = True
        obj = CollisionObject()
        obj.header.frame_id = "base_link"
        obj.id = f"col_{name}"
        obj.operation = CollisionObject.REMOVE
        scene.world.collision_objects.append(obj)
        self._scene_pub.publish(scene)
        time.sleep(0.1)

    def _spawn_obstacle(self, name, pos):
        sdf = f"""
        <sdf version='1.6'>
          <model name='{name}'>
            <static>true</static>
            <link name='link'>
              <visual name='visual'>
                <geometry><cylinder>
                  <radius>{self.OBSTACLE_RADIUS}</radius>
                  <length>{self.OBSTACLE_HEIGHT}</length>
                </cylinder></geometry>
                <material>
                  <ambient>0.36 0.25 0.16 1</ambient>
                  <diffuse>0.36 0.25 0.16 1</diffuse>
                </material>
              </visual>
              <collision name='collision'>
                <geometry><cylinder>
                  <radius>{self.OBSTACLE_RADIUS}</radius>
                  <length>{self.OBSTACLE_HEIGHT}</length>
                </cylinder></geometry>
              </collision>
            </link>
          </model>
        </sdf>"""
        if not self._spawn_client.wait_for_service(timeout_sec=5.0):
            self._node.get_logger().error('spawn_entity service unavailable')
            return False
        req = SpawnEntity.Request()
        req.name = name
        req.xml = sdf
        req.initial_pose.position.x = float(pos[0])
        req.initial_pose.position.y = float(pos[1])
        req.initial_pose.position.z = float(pos[2])
        req.initial_pose.orientation.w = 1.0
        future = self._spawn_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        return future.result() is not None

    def _delete_obstacles(self):
        for o in self.obstacles:
            self._delete_entity(o["name"])
            self._remove_obstacle_from_scene(o["name"])
        self.obstacles = []

    # ── Keep the branch in the scene on every rebuild ────────────
    def _update_planning_scene(self):
        # Parent adds remaining oranges (target excluded) + gripper.
        super()._update_planning_scene()
        # Re-add the branch(es) so they survive the parent's scene rebuild.
        for o in self.obstacles:
            self._add_obstacle_to_scene(o["name"], o["pos"])

    def close(self):
        self._delete_obstacles()
        super().close()
