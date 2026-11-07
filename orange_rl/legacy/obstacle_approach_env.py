#!/usr/bin/env python3
"""
obstacle_approach_env.py
Extends OrangeApproachEnv with a randomised cylindrical obstacle
blocking one of the four candidate azimuth directions each episode.
Used to test action masking under genuine collision risk, as opposed
to the obstacle-free baseline where infeasible poses only incur a
soft penalty without real consequence.
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import time
import rclpy
import numpy as np
import gymnasium as gym
from moveit_msgs.msg import PlanningScene, CollisionObject
from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive

from orange_rl.legacy.orange_approach_env import OrangeApproachEnv


class ObstacleOrangeApproachEnv(OrangeApproachEnv):

    # Which 3 actions (one per ring) sit at each blocked azimuth
    AZIMUTH_TO_ACTIONS = {
        0:   [0, 4, 8],
        90:  [1, 5, 9],
        180: [2, 6, 10],
        270: [3, 7, 11],
    }
    # Maps azimuth to collision_flags index: [+x,-x,+y,-y,+z,-z]
    AZIMUTH_TO_FLAG_INDEX = {0: 0, 180: 1, 90: 2, 270: 3}

    OBSTACLE_RADIUS = 0.012  #~2.4cm diameter — realistic branch thickness
    OBSTACLE_HEIGHT = 0.30   # spans lower ring to upper ring with margin
    OBSTACLE_DIST   = 0.22   # same as approach standoff distance

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self.step_count = 0

        self.orange_position = np.array([
            self.np_random.uniform(0.40, 0.7),
            self.np_random.uniform(-0.3, 0.3),
            self.np_random.uniform(0.3, 0.8),
        ], dtype=np.float32)

        while not self._is_in_workspace(self.orange_position):
            self.orange_position = np.array([
                self.np_random.uniform(0.4, 0.7),
                self.np_random.uniform(-0.3, 0.3),
                self.np_random.uniform(0.3, 0.8),
            ], dtype=np.float32)

        # Randomly choose which azimuth is blocked this episode
        self.obstacle_azimuth = int(self.np_random.choice([0, 90, 180, 270]))
        angle_rad = np.radians(self.obstacle_azimuth)
        self.obstacle_position = np.array([
            self.orange_position[0] + self.OBSTACLE_DIST * np.cos(angle_rad),
            self.orange_position[1] + self.OBSTACLE_DIST * np.sin(angle_rad),
            self.orange_position[2],
        ], dtype=np.float32)

        self._delete_orange()
        self._delete_obstacle_gazebo()
        self._hard_reset_to_home()
        self._spawn_orange()
        self._spawn_obstacle_gazebo()
        self._update_planning_scene()
        time.sleep(1.0)
        self._spin_once()

        obs = self._get_observation()
        return obs, {}

    def _update_planning_scene(self):
        """Parent adds orange + gripper; this adds the branch obstacle."""
        super()._update_planning_scene()

        scene = PlanningScene()
        scene.is_diff = True

        obstacle_obj = CollisionObject()
        obstacle_obj.header.frame_id = "base_link"
        obstacle_obj.id = "branch_obstacle"

        obstacle_shape = SolidPrimitive()
        obstacle_shape.type = SolidPrimitive.CYLINDER
        obstacle_shape.dimensions = [self.OBSTACLE_HEIGHT, self.OBSTACLE_RADIUS]

        obstacle_pose = Pose()
        obstacle_pose.position.x = float(self.obstacle_position[0])
        obstacle_pose.position.y = float(self.obstacle_position[1])
        obstacle_pose.position.z = float(self.obstacle_position[2])
        obstacle_pose.orientation.w = 1.0

        obstacle_obj.primitives.append(obstacle_shape)
        obstacle_obj.primitive_poses.append(obstacle_pose)
        obstacle_obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(obstacle_obj)

        self._scene_pub.publish(scene)
        time.sleep(0.3)
        
    def _spawn_obstacle_gazebo(self):
        """Spawn the branch obstacle as a visible Gazebo entity,
        matching the position used in the MoveIt2 planning scene."""
        sdf = f"""
        <sdf version='1.6'>
          <model name='branch_obstacle'>
            <static>true</static>
            <link name='link'>
              <visual name='visual'>
                <geometry>
                  <cylinder>
                    <radius>{self.OBSTACLE_RADIUS}</radius>
                    <length>{self.OBSTACLE_HEIGHT}</length>
                  </cylinder>
                </geometry>
                <material>
                  <ambient>0.36 0.25 0.16 1</ambient>
                  <diffuse>0.36 0.25 0.16 1</diffuse>
                </material>
              </visual>
              <collision name='collision'>
                <geometry>
                  <cylinder>
                    <radius>{self.OBSTACLE_RADIUS}</radius>
                    <length>{self.OBSTACLE_HEIGHT}</length>
                  </cylinder>
                </geometry>
              </collision>
            </link>
          </model>
        </sdf>
        """
        from gazebo_msgs.srv import SpawnEntity
        client = self._spawn_client
        if not client.wait_for_service(timeout_sec=5.0):
            self._node.get_logger().error('spawn_entity service not available')
            return False

        request = SpawnEntity.Request()
        request.name = 'branch_obstacle'
        request.xml = sdf
        request.initial_pose.position.x = float(self.obstacle_position[0])
        request.initial_pose.position.y = float(self.obstacle_position[1])
        request.initial_pose.position.z = float(self.obstacle_position[2])
        request.initial_pose.orientation.w = 1.0

        future = client.call_async(request)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        return future.result() is not None

    def _delete_obstacle_gazebo(self):
        """Delete the branch obstacle Gazebo entity between episodes."""
        from gazebo_msgs.srv import DeleteEntity
        client = self._delete_client
        if not client.wait_for_service(timeout_sec=5.0):
            return False

        request = DeleteEntity.Request()
        request.name = 'branch_obstacle'

        future = client.call_async(request)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        return True    

    def _get_collision_map(self):
        """Real collision flags reflecting this episode's blocked azimuth."""
        flags = np.zeros(6, dtype=np.float32)
        idx = self.AZIMUTH_TO_FLAG_INDEX[self.obstacle_azimuth]
        flags[idx] = 1.0
        return flags

    def action_masks(self):
        """Parent's workspace-bound mask, plus obstacle-azimuth masking."""
        masks = super().action_masks()
        for i in self.AZIMUTH_TO_ACTIONS[self.obstacle_azimuth]:
            masks[i] = False
        masks[self.N_POSES] = True  # skip always legal
        return masks
