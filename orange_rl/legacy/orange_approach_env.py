import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import gymnasium as gym
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from gazebo_msgs.srv import SpawnEntity, DeleteEntity
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    Constraints, PositionConstraint, OrientationConstraint, JointConstraint,
    PlanningScene, CollisionObject, AttachedCollisionObject
)
#from moveit_msgs.msg import RobotState
#from sensor_msgs.msg import JointState as SensorJointState
from moveit_msgs.srv import GetPositionIK
from moveit_msgs.msg import PositionIKRequest, RobotState
from geometry_msgs.msg import PoseStamped, Pose
from shape_msgs.msg import SolidPrimitive
from rclpy.action import ActionClient

from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

import time


class OrangeApproachEnv(gym.Env):

    # Joint name order from UR5e
    JOINT_NAMES = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    ]

    def __init__(self):
        super().__init__()

        # ── Action space ─────────────────────────────────────────
        self.N_POSES = 12
        self.action_space = gym.spaces.Discrete(self.N_POSES + 1)  # +1 for skip

        # ── Observation space ────────────────────────────────────
        # 3 (orange xyz) + 6 (joint angles) + 6 (collision flags) = 15
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(15,),
            dtype=np.float32
        )

        # ── Internal state ───────────────────────────────────────
        self.orange_position = None
        self.step_count = 0
        self.max_steps = 50
        self._consecutive_failures = 0

        # ── ROS2 node for topic subscriptions ────────────────────
        if not rclpy.ok():
            rclpy.init()

        self._node = rclpy.create_node('orange_approach_env')

        # Latest joint positions — updated by callback
        self._joint_positions = np.zeros(6, dtype=np.float32)

        self._joint_sub = self._node.create_subscription(
            JointState,
            '/joint_states',
            self._joint_callback,
            10
        )
        
        # MoveIt2 action client
        self._move_client = ActionClient(
            self._node, MoveGroup, '/move_action'
        )
        self._ik_client = self._node.create_client(GetPositionIK, '/compute_ik')
        self._scene_pub = self._node.create_publisher(
            PlanningScene, '/planning_scene', 10
        )
        self._spawn_client = self._node.create_client(SpawnEntity, '/spawn_entity')
        self._delete_client = self._node.create_client(DeleteEntity, '/delete_entity')
        self._joint_traj_pub = self._node.create_publisher(
            JointTrajectory,
            '/joint_trajectory_controller/joint_trajectory',
            10
        )
        self._node.get_logger().info('Waiting for MoveIt2...')
        self._move_client.wait_for_server()
        self._node.get_logger().info('MoveIt2 connected')

        self._node.get_logger().info('OrangeApproachEnv: ROS2 node ready')

    def _joint_callback(self, msg):
        """Update joint positions from /joint_states topic."""
        for i, name in enumerate(self.JOINT_NAMES):
            if name in msg.name:
                idx = msg.name.index(name)
                self._joint_positions[i] = msg.position[idx]

    def _spin_once(self):
        """Process pending ROS2 callbacks."""
        rclpy.spin_once(self._node, timeout_sec=0.1)

    # ────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        """
        Called at the start of every episode.
        Spawns orange at a new random position, resets step count.
        """
        super().reset(seed=seed)

        self.step_count = 0

        # Ground truth orange position — used directly during training
        self.orange_position = np.array([
            self.np_random.uniform(0.40, 0.7),   # x — avoids base vicinity
            self.np_random.uniform(-0.3, 0.3),   # y — realistic lateral range
            self.np_random.uniform(0.3, 0.8),   # z — sphere check filters extremes above ground, changed from 0.2
        ], dtype=np.float32)
        
         # Regenerate if outside reachable workspace sphere
        while not self._is_in_workspace(self.orange_position):
            self.orange_position = np.array([
                self.np_random.uniform(0.4, 0.7),
                self.np_random.uniform(-0.3, 0.3),
                self.np_random.uniform(0.3, 0.8),
            ], dtype=np.float32)

        self._delete_orange()           # remove old orange first
        self._consecutive_failures = 0
        if not getattr(self, '_has_initialized', False):
            self._hard_reset_to_home()  # only force home on the very first episode
            self._has_initialized = True
        else:
            time.sleep(1.0)              # let any in-flight arm motion settle
        # Otherwise: arm stays wherever the previous episode left it
        self._spawn_orange()            # spawn new orange
        self._update_planning_scene()   # add new orange to scene
        time.sleep(1.0)          # let Gazebo physics settle   
        # Spin once to get fresh joint states
        self._spin_once()
        obs = self._get_observation()
        return obs, {}

    # ────────────────────────────────────────────────────────────
    def step(self, action):
        """
        Agent picks action (0-12).
        0-11: approach poses, 12: skip orange
        """
        self.step_count += 1

        # Handle skip action first — no movement attempted
        if action == self.N_POSES: # action 12
            reward = -0.5
            terminated = True
            return self._get_observation(), reward, terminated, False, {"skipped": True}

        # Convert action integer → Cartesian pre-grasp pose
        target_pose = self._get_candidate_pose(action)

        # Check IK feasibility before attempting motion
        if not self._is_pose_feasible(target_pose):
            reward = -1.0
            terminated = False
            self._consecutive_failures += 1
            if self._consecutive_failures >= 3:
                self._hard_reset_to_home()
                self._consecutive_failures = 0
                self._spin_once()
                truncated = True
                return self._get_observation(), reward, terminated, truncated, {}
            truncated = self.step_count >= self.max_steps
            return self._get_observation(), reward, terminated, truncated, {}

        # Execute approach via MoveIt2
        
        success, collision = self._execute_approach(target_pose)

        # Compute reward
        if collision:
            reward = -10.0
            terminated = True
        elif success:
            reward = 10.0 - (0.1 * self.step_count)
            terminated = True
            self._consecutive_failures = 0
        else:
            reward = -0.1
            terminated = False
            self._consecutive_failures += 1
            if self._consecutive_failures >= 3:
                self._hard_reset_to_home()
                self._consecutive_failures = 0
                self._spin_once()
                truncated = True
                obs = self._get_observation()
                return obs, reward, terminated, truncated, {}

        # Wait for robot to fully settle before next action
        #time.sleep(2.0)
        # Spin to get updated joint states after motion
        self._spin_once()

        truncated = self.step_count >= self.max_steps
        obs = self._get_observation()
        return obs, reward, terminated, truncated, {}

    # ────────────────────────────────────────────────────────────
    def _get_observation(self):
        """
        Build the 15-element state vector:
        [orange_x, orange_y, orange_z,
         j0, j1, j2, j3, j4, j5,
         col+x, col-x, col+y, col-y, col+z, col-z]
        """
        orange_xyz = self.orange_position           # 3 values — ground truth
        joint_angles = self._get_joint_angles()     # 6 values — from /joint_states
        collision_flags = self._get_collision_map() # 6 values — placeholder

        return np.concatenate([
            orange_xyz,
            joint_angles,
            collision_flags
        ]).astype(np.float32)

    # ────────────────────────────────────────────────────────────
    def _get_candidate_pose(self, action_index):
        """
        12 pre-grasp poses in three rings of 4 around the orange.
        Actions 0-3:   equatorial ring  (z = orange_z)
        Actions 4-7:   upper ring       (z = orange_z + 0.10)
        Actions 8-11:  lower ring       (z = orange_z - 0.10)
        All poses at 22cm standoff from orange surface.
        """
        approach_dist = 0.22
        poses_per_ring = 4
        angle_step = 2 * np.pi / poses_per_ring

        if action_index < 4:
            # Equatorial ring
            angle = angle_step * action_index
            pose_z = self.orange_position[2]
        elif action_index < 8:
            # Upper ring
            angle = angle_step * (action_index - 4)
            pose_z = self.orange_position[2] + 0.10
        else:
            # Lower ring
            angle = angle_step * (action_index - 8)
            pose_z = self.orange_position[2] - 0.10

        pose_x = self.orange_position[0] + approach_dist * np.cos(angle)
        pose_y = self.orange_position[1] + approach_dist * np.sin(angle)

        return np.array([pose_x, pose_y, pose_z])
        
        
    # ────────────────────────────────────────────────────────────  
    
    def _get_approach_orientation(self, pose):
        """
        Compute gripper orientation so it points from approach pose
        toward the orange center. Returns (qx, qy, qz, qw).
        """
        direction = self.orange_position - pose
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            return 0.0, 0.0, 0.0, 1.0
        direction = direction / norm

        z_axis = np.array([0.0, 0.0, 1.0])#changed from -1.0 to 1.0
        axis = np.cross(z_axis, direction)
        axis_norm = np.linalg.norm(axis)

        if axis_norm < 1e-6:
            if np.dot(z_axis, direction) > 0:
                return 0.0, 0.0, 0.0, 1.0
            else:
                return 1.0, 0.0, 0.0, 0.0

        axis = axis / axis_norm
        angle = np.arccos(np.clip(np.dot(z_axis, direction), -1.0, 1.0))
        s = np.sin(angle / 2)
        return (float(axis[0]*s), float(axis[1]*s),
                float(axis[2]*s), float(np.cos(angle/2)))
    
     # ──────────────────────────────────────────────────────────── 
        
    def _spawn_orange(self):
        """Spawn an orange sphere in Gazebo at self.orange_position."""
    
        # SDF description of a sphere — orange coloured, 4cm radius
        sdf = """
        <sdf version='1.6'>
          <model name='orange'>
            <static>true</static>
            <link name='link'>
              <visual name='visual'>
                <geometry>
                  <sphere><radius>0.04</radius></sphere>
                </geometry>
                <material>
                  <ambient>1 0.5 0 1</ambient>
                  <diffuse>1 0.5 0 1</diffuse>
                </material>
              </visual>
              <collision name='collision'>
                <geometry>
                  <sphere><radius>0.04</radius></sphere>
                </geometry>
              </collision>
            </link>
          </model>
        </sdf>
        """

        client = self._spawn_client
        if not client.wait_for_service(timeout_sec=5.0):
            self._node.get_logger().error('spawn_entity service not available')
            return False

        request = SpawnEntity.Request()
        request.name = 'orange'
        request.xml = sdf
        request.initial_pose.position.x = float(self.orange_position[0])
        request.initial_pose.position.y = float(self.orange_position[1])
        request.initial_pose.position.z = float(self.orange_position[2])
        request.initial_pose.orientation.w = 1.0

        future = client.call_async(request)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)

        if future.result() is not None:
            self._node.get_logger().info(
                f'Orange spawned at '
                f'({self.orange_position[0]:.2f}, '
                f'{self.orange_position[1]:.2f}, '
                f'{self.orange_position[2]:.2f})'
            )
            return True
        else:
            self._node.get_logger().error('Failed to spawn orange')
            return False

    def _delete_orange(self):
        """Delete the orange from Gazebo between episodes."""
        client = self._delete_client
        if not client.wait_for_service(timeout_sec=5.0):
            return False

        request = DeleteEntity.Request()
        request.name = 'orange'

        future = client.call_async(request)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=5.0)
        return True    
        
    # ────────────────────────────────────────────────────────────
        
    def _update_planning_scene(self):
        """
        Add orange as collision object and gripper as attached
        collision object in MoveIt2 planning scene.
        Gripper represented as box — does not affect IK.
        """

        time.sleep(0.2)

        scene = PlanningScene()
        scene.is_diff = True

        # ── Orange collision object ───────────────────────────────
        orange_obj = CollisionObject()
        orange_obj.header.frame_id = "base_link"
        orange_obj.id = "orange_target"

        orange_shape = SolidPrimitive()
        orange_shape.type = SolidPrimitive.SPHERE
        orange_shape.dimensions = [0.04]

        orange_pose = Pose()
        orange_pose.position.x = float(self.orange_position[0])
        orange_pose.position.y = float(self.orange_position[1])
        orange_pose.position.z = float(self.orange_position[2])
        orange_pose.orientation.w = 1.0

        orange_obj.primitives.append(orange_shape)
        orange_obj.primitive_poses.append(orange_pose)
        orange_obj.operation = CollisionObject.ADD
        scene.world.collision_objects.append(orange_obj)

        # ── Gripper as attached collision object on tool0 ─────────
        gripper_obj = AttachedCollisionObject()
        gripper_obj.link_name = "tool0"
        gripper_obj.object.header.frame_id = "tool0"
        gripper_obj.object.id = "gripper"

        gripper_shape = SolidPrimitive()
        gripper_shape.type = SolidPrimitive.BOX
        gripper_shape.dimensions = [0.09, 0.071, 0.144] #from universal robots website # width, depth, length

        gripper_pose = Pose()
        gripper_pose.position.z = 0.072 # half gripper length along tool0 z-axis
        gripper_pose.orientation.w = 1.0

        gripper_obj.object.primitives.append(gripper_shape)
        gripper_obj.object.primitive_poses.append(gripper_pose)
        gripper_obj.object.operation = CollisionObject.ADD
        gripper_obj.touch_links = ["wrist_3_link", "flange", "tool0"]

        scene.robot_state.attached_collision_objects.append(gripper_obj)

        self._scene_pub.publish(scene)
        time.sleep(0.5)

    # ────────────────────────────────────────────────────────────
    
    def _hard_reset_to_home(self):
        """
        Bypass MoveIt2 — publish directly to joint trajectory controller.
        Always works regardless of robot configuration.
        Used between training episodes only — not part of harvest pipeline.
        """
        time.sleep(0.3)

        msg = JointTrajectory()
        msg.joint_names = [
            'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
            'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
        ]
        point = JointTrajectoryPoint()
        point.positions = [0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0]
        point.time_from_start = Duration(sec=3)
        msg.points.append(point)
        self._joint_traj_pub.publish(msg)
        time.sleep(4.0)
    
    # ────────────────────────────────────────────────────────────
    def _get_joint_angles(self):
        """Read current joint positions from /joint_states."""
        return self._joint_positions.copy()
        
    def _is_in_workspace(self, pos):
        """
        UR5e reachable workspace check.
        Dexterous workspace: ~850mm
        Extended reach: ~1000mm (reduced orientation control)
        Using 0.95m as practical limit with orientation constraints.
        """
        distance = np.sqrt(pos[0]**2 + pos[1]**2 + pos[2]**2)
        return 0.15 < distance < 0.95    

    def _get_collision_map(self):
        """
        6 axis-aligned collision flags around end effector.
        [+x, -x, +y, -y, +z, -z] — 0.0=clear, 1.0=blocked
        TODO: implement via MoveIt2 planning scene queries
        """
        return np.zeros(6, dtype=np.float32)
        
    def action_masks(self) -> np.ndarray:
        """
        Return boolean mask of legal actions.
        An action is illegal if its target pose is outside
        the workspace or clearly infeasible.
        For now all actions are legal — collision flags will
        refine this in Month 3.
        """
        masks = np.ones(self.N_POSES + 1, dtype=bool)

        # Mask poses whose target position is outside workspace bounds
        for i in range(self.N_POSES):
            pose = self._get_candidate_pose(i)
            # Workspace bounds check
            if pose[0] < 0.1 or pose[0] > 0.85:
                masks[i] = False
            if pose[1] < -0.6 or pose[1] > 0.6:
                masks[i] = False
            if pose[2] < 0.15:           # ← reject poses too close to ground
                masks[i] = False
            if pose[2] > 0.85:
                masks[i] = False

        # Always allow skip action
        masks[self.N_POSES] = True

        return masks    

    def _is_pose_feasible(self, pose):
        """
        Basic workspace bounds check for approach pose.
        Full IK check via MoveIt2 service — TODO Month 3.
        """
        distance = np.sqrt(pose[0]**2 + pose[1]**2 + pose[2]**2)
        if not (0.15 < distance < 0.95):
            return False
        if pose[2] < 0.15:   # too close to ground
            return False
        return True
        
        
    def _solve_ik_seeded(self, pose, qx, qy, qz, qw):
        """Query /compute_ik seeded from current joints, biasing toward
        the nearest IK solution and avoiding base-spin."""
        if not self._ik_client.wait_for_service(timeout_sec=2.0):
            self._node.get_logger().warn('/compute_ik unavailable')
            return None

        req = GetPositionIK.Request()
        ik = PositionIKRequest()
        ik.group_name = "ur_manipulator"
        ik.ik_link_name = "tool0"
        ik.avoid_collisions = True
        ik.timeout = Duration(sec=1)

        seed = RobotState()
        seed.joint_state.name = list(self.JOINT_NAMES)
        seed.joint_state.position = [float(v) for v in self._joint_positions]
        ik.robot_state = seed

        ps = PoseStamped()
        ps.header.frame_id = "base_link"
        ps.header.stamp = self._node.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, pose)
        ps.pose.orientation.x, ps.pose.orientation.y = qx, qy
        ps.pose.orientation.z, ps.pose.orientation.w = qz, qw
        ik.pose_stamped = ps

        req.ik_request = ik
        future = self._ik_client.call_async(req)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=3.0)
        res = future.result()
        if res is None or res.error_code.val != 1:
            return None

        name_to_pos = dict(zip(res.solution.joint_state.name,
                               res.solution.joint_state.position))
        try:
            return [float(name_to_pos[n]) for n in self.JOINT_NAMES]
        except KeyError:
            return None    
            
    def _execute_approach(self, pose):
        """Send pre-grasp pose to MoveIt2 via seeded-IK joint goal."""
        qx, qy, qz, qw = self._get_approach_orientation(pose)

        joint_solution = self._solve_ik_seeded(pose, qx, qy, qz, qw)
        if joint_solution is None:
            return False, False

        goal = MoveGroup.Goal()
        goal.request.group_name = "ur_manipulator"
        goal.request.planner_id = "ESTkConfigDefault"
        goal.request.num_planning_attempts = 3
        goal.request.allowed_planning_time = 5.0
        goal.request.max_velocity_scaling_factor = 0.5
        goal.request.max_acceleration_scaling_factor = 0.5

        jc_set = Constraints()
        for name, q in zip(self.JOINT_NAMES, joint_solution):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = q
            jc.tolerance_above = 0.01
            jc.tolerance_below = 0.01
            jc.weight = 1.0
            jc_set.joint_constraints.append(jc)
        goal.request.goal_constraints.append(jc_set)

        future = self._move_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=15.0)
        gh = future.result()
        if gh is None or not gh.accepted:
            return False, False

        rf = gh.get_result_async()
        rclpy.spin_until_future_complete(self._node, rf, timeout_sec=20.0)
        if rf.result() is None:
            return False, False
        result = rf.result().result

        if result.error_code.val == 1:
            return True, False
        elif result.error_code.val == -12:
            return False, True
        else:
            return False, False

    def close(self):
        """Clean up ROS2 node on environment close."""
        self._node.destroy_node()
