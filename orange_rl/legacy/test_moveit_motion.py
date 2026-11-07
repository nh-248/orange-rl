#!/usr/bin/env python3
"""
Test script: send a single pose goal to MoveIt2 programmatically.
This is the pattern OrangeApproachEnv._execute_approach() will use.
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    Constraints, PositionConstraint, OrientationConstraint
)
from geometry_msgs.msg import PoseStamped, Pose
from shape_msgs.msg import SolidPrimitive
import time


class MoveItTestNode(Node):

    def __init__(self):
        super().__init__('moveit_test_node')
        self.action_client = ActionClient(
            self, MoveGroup, '/move_action'
        )
        self.get_logger().info('Waiting for MoveGroup action server...')
        self.action_client.wait_for_server()
        self.get_logger().info('Connected!')

    def move_to_pose(self, x, y, z):
        """Send a Cartesian pose goal to MoveIt2."""

        goal = MoveGroup.Goal()
        goal.request.group_name = "ur_manipulator"
        goal.request.planner_id = "RRTConnectkConfigDefault"
        goal.request.num_planning_attempts = 10
        goal.request.allowed_planning_time = 10.0
        goal.request.max_velocity_scaling_factor = 0.3
        goal.request.max_acceleration_scaling_factor = 0.3

        # Define target pose
        target = Pose()
        target.position.x = x
        target.position.y = y
        target.position.z = z
        target.orientation.x = -0.7071
        target.orientation.y = 0.0
        target.orientation.z = 0.0
        target.orientation.w = 0.7071

        # Workspace bounds
        goal.request.workspace_parameters.header.frame_id = "base_link"
        goal.request.workspace_parameters.min_corner.x = -1.0
        goal.request.workspace_parameters.min_corner.y = -1.0
        goal.request.workspace_parameters.min_corner.z = -1.0
        goal.request.workspace_parameters.max_corner.x = 1.0
        goal.request.workspace_parameters.max_corner.y = 1.0
        goal.request.workspace_parameters.max_corner.z = 1.0

        # Position constraint
        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = "base_link"
        pose_stamped.header.stamp = self.get_clock().now().to_msg()
        pose_stamped.pose = target

        pos_constraint = PositionConstraint()
        pos_constraint.header = pose_stamped.header
        pos_constraint.link_name = "tool0"
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = [0.05, 0.05, 0.05]
        pos_constraint.constraint_region.primitives.append(box)
        pos_constraint.constraint_region.primitive_poses.append(target)
        pos_constraint.weight = 1.0

        # Orientation constraint
        ori_constraint = OrientationConstraint()
        ori_constraint.header = pose_stamped.header
        ori_constraint.link_name = "tool0"
        ori_constraint.orientation = target.orientation
        ori_constraint.absolute_x_axis_tolerance = 0.5
        ori_constraint.absolute_y_axis_tolerance = 0.5
        ori_constraint.absolute_z_axis_tolerance = 0.5
        ori_constraint.weight = 1.0

        constraints = Constraints()
        constraints.position_constraints.append(pos_constraint)
        constraints.orientation_constraints.append(ori_constraint)
        goal.request.goal_constraints.append(constraints)

        self.get_logger().info(f'Sending goal: x={x:.3f} y={y:.3f} z={z:.3f}')

        future = self.action_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()

        if not goal_handle.accepted:
            self.get_logger().error('Goal rejected!')
            return False

        self.get_logger().info('Goal accepted, executing...')
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result

        if result.error_code.val == 1:
            self.get_logger().info('Motion successful!')
            return True, False   # success=True, collision=False

        elif result.error_code.val == -12:
            self.get_logger().warn('Collision detected!')
            return False, True   # success=False, collision=True

        else:
            self.get_logger().error(
            f'Motion failed, error code: {result.error_code.val}'
            )
            return False, False  # failed but not collision


def main():
    rclpy.init()
    node = MoveItTestNode()

    # Test pose — 40cm in front of robot, 50cm up
    # Adjust these values if the pose is unreachable
    success, collision = node.move_to_pose(x=2.0, y=0.0, z=0.5)
    print(f'Success: {success} | Collision: {collision}')

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
