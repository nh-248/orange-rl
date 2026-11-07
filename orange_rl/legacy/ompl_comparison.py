#!/usr/bin/env python3
"""
OMPL Planner Comparison Harness
Compares RRTConnect, RRTstar, LBKPIECE, TRRT, PRM across fixed test poses.
Records: planning time, execution time, path length, success rate.
"""
import orange_rl.legacy  # noqa: F401  obsolete-results code: refuses unless ORANGE_RL_ALLOW_LEGACY=1 (legacy/__init__.py)
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (
    Constraints, PositionConstraint, OrientationConstraint, JointConstraint, PlanningScene, CollisionObject
)
from geometry_msgs.msg import PoseStamped, Pose
from shape_msgs.msg import SolidPrimitive
from sensor_msgs.msg import JointState
import time
import json
import numpy as np
from datetime import datetime


# ── Planners to compare ───────────────────────────────────────────────────────
PLANNERS = [
    "RRTConnectkConfigDefault",
    "RRTstarkConfigDefault",
    "LBKPIECEkConfigDefault",
    "TRRTkConfigDefault",
    "PRMstarkConfigDefault",
    "ESTkConfigDefault",
]

# ── Fixed test poses (x, y, z in base_link frame) ────────────────────────────
TEST_POSES = [
    (0.4,  0.0,  0.5),   # orange directly in front, mid height
    (0.3,  0.2,  0.4),   # orange front-left, lower
    (0.3, -0.2,  0.4),   # orange front-right, lower
    (0.4,  0.0,  0.3),   # orange directly in front, low
    (0.2,  0.3,  0.5),   # orange to the left, mid height
    (0.5,  0.0,  0.4),   # orange further in front, mid
]

# ── Trials per planner per pose ───────────────────────────────────────────────
N_TRIALS = 3   # increase to 30+ for final thesis evaluation


class OmplHarness(Node):

    def __init__(self):
        super().__init__('ompl_harness')
        self.action_client = ActionClient(
            self, MoveGroup, '/move_action'
        )
        self.get_logger().info('Waiting for MoveGroup action server...')
        self.action_client.wait_for_server()
        self.get_logger().info('Connected — starting comparison')
        self._setup_planning_scene()        # ← ADD THIS LINE

        self.latest_joint_positions = None
        self.joint_trajectory = []

        self.joint_sub = self.create_subscription(
            JointState, '/joint_states',
            self._joint_callback, 10
        )

    def _joint_callback(self, msg):
        self.latest_joint_positions = list(msg.position)
        
    def _setup_planning_scene(self):
        """Add floor as collision object to prevent below-ground paths."""
        from moveit_msgs.msg import PlanningScene, CollisionObject
        from moveit_msgs.srv import ApplyPlanningScene
        import geometry_msgs.msg as gm

        scene_pub = self.create_publisher(
            PlanningScene, '/planning_scene', 10
        )
        time.sleep(0.5)

        floor = CollisionObject()
        floor.header.frame_id = "base_link"
        floor.id = "floor"

        floor_shape = SolidPrimitive()
        floor_shape.type = SolidPrimitive.BOX
        floor_shape.dimensions = [3.0, 3.0, 0.01]

        floor_pose = Pose()
        floor_pose.position.z = -0.05  # just below robot base
        floor_pose.orientation.w = 1.0

        floor.primitives.append(floor_shape)
        floor.primitive_poses.append(floor_pose)
        floor.operation = CollisionObject.ADD

        scene = PlanningScene()
        scene.world.collision_objects.append(floor)
        scene.is_diff = True
        scene_pub.publish(scene)

        self.get_logger().info('Planning scene: floor added')
        time.sleep(0.5)    

    def _build_goal(self, x, y, z, planner_id):
        """Build a MoveGroup goal for a given pose and planner."""
        goal = MoveGroup.Goal()
        goal.request.group_name = "ur_manipulator"
        goal.request.planner_id = planner_id
        goal.request.num_planning_attempts = 5
        goal.request.allowed_planning_time = 15.0
        goal.request.max_velocity_scaling_factor = 0.5
        goal.request.max_acceleration_scaling_factor = 0.5
        # Add this:
        goal.request.workspace_parameters.header.stamp = \
        self.get_clock().now().to_msg()

        target = Pose()
        target.position.x = x
        target.position.y = y
        target.position.z = z
        target.orientation.x = -0.7071
        target.orientation.y = 0.0
        target.orientation.z = 0.0
        target.orientation.w = 0.7071

        goal.request.workspace_parameters.header.frame_id = "base_link"
        goal.request.workspace_parameters.min_corner.x = -1.0
        goal.request.workspace_parameters.min_corner.y = -1.0
        goal.request.workspace_parameters.min_corner.z = -1.0
        goal.request.workspace_parameters.max_corner.x = 1.0
        goal.request.workspace_parameters.max_corner.y = 1.0
        goal.request.workspace_parameters.max_corner.z = 1.0

        pose_stamped = PoseStamped()
        pose_stamped.header.frame_id = "base_link"
        pose_stamped.header.stamp = self.get_clock().now().to_msg()
        pose_stamped.pose = target

        pos_c = PositionConstraint()
        pos_c.header = pose_stamped.header
        pos_c.link_name = "tool0"
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = [0.05, 0.05, 0.05]
        pos_c.constraint_region.primitives.append(box)
        pos_c.constraint_region.primitive_poses.append(target)
        pos_c.weight = 1.0

        ori_c = OrientationConstraint()
        ori_c.header = pose_stamped.header
        ori_c.link_name = "tool0"
        ori_c.orientation = target.orientation
        ori_c.absolute_x_axis_tolerance = 0.5
        ori_c.absolute_y_axis_tolerance = 0.5
        ori_c.absolute_z_axis_tolerance = 0.5
        ori_c.weight = 1.0

        constraints = Constraints()
        constraints.position_constraints.append(pos_c)
        constraints.orientation_constraints.append(ori_c)
        goal.request.goal_constraints.append(constraints)

        return goal

    def _return_home(self):
        """Move robot back to home position between trials."""
        home_goal = MoveGroup.Goal()
        home_goal.request.group_name = "ur_manipulator"
        home_goal.request.planner_id = "RRTConnectkConfigDefault"
        home_goal.request.num_planning_attempts = 5
        home_goal.request.allowed_planning_time = 10.0
        home_goal.request.max_velocity_scaling_factor = 0.8
        home_goal.request.max_acceleration_scaling_factor = 0.8

        joint_names = [
            "shoulder_pan_joint", "shoulder_lift_joint",
            "elbow_joint", "wrist_1_joint",
            "wrist_2_joint", "wrist_3_joint"
        ]
        home_positions = [0.0, -1.5707, 0.0, -1.5707, 0.0, 0.0]

        home_constraints = Constraints()
        for name, pos in zip(joint_names, home_positions):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = pos
            jc.tolerance_above = 0.15
            jc.tolerance_below = 0.15
            jc.weight = 1.0
            home_constraints.joint_constraints.append(jc)

        home_goal.request.goal_constraints.append(home_constraints)

        future = self.action_client.send_goal_async(home_goal)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()

        if not goal_handle.accepted:
            self.get_logger().warn('Home reset: goal rejected')
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result

        if result.error_code.val != 1:
            self.get_logger().warn(
                f'Home reset failed — error code: {result.error_code.val}'
            )
            return False

        self.get_logger().info('Home reset: success')
        return True

    def run_trial(self, x, y, z, planner_id):
        """Run one trial. Returns dict of metrics or None if failed."""
        goal = self._build_goal(x, y, z, planner_id)

        self.joint_trajectory = []
        if self.latest_joint_positions:
            self.joint_trajectory.append(list(self.latest_joint_positions))

        t_start = time.time()

        future = self.action_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()

        if not goal_handle.accepted:
            return None

        t_accepted = time.time()

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result

        t_end = time.time()

        if result.error_code.val != 1:
            self.get_logger().warn(
                f'    ✗ Error code: {result.error_code.val}'
            )
            return None

        # Extract planning time from result or fall back to timing estimate
        try:
            planning_time = float(result.planning_time)
            if planning_time < 0.001:
                raise ValueError("planning_time too small")
        except (AttributeError, ValueError):
            planning_time = t_accepted - t_start

        execution_time = (t_end - t_start) - planning_time
        total_time = t_end - t_start

        if self.latest_joint_positions:
            self.joint_trajectory.append(list(self.latest_joint_positions))

        # Path length: sum of joint displacement
        path_length = 0.0
        if len(self.joint_trajectory) >= 2:
            for i in range(1, len(self.joint_trajectory)):
                diff = np.array(self.joint_trajectory[i]) - \
                       np.array(self.joint_trajectory[i - 1])
                path_length += float(np.sum(np.abs(diff)))

        return {
            "planning_time": planning_time,
            "execution_time": execution_time,
            "total_time": total_time,
            "path_length": path_length,
        }

    def run_comparison(self):
        """Main loop — all planners × all poses × N_TRIALS."""
        results = {}

        for planner in PLANNERS:
            self.get_logger().info(f'\n{"="*50}')
            self.get_logger().info(f'Testing planner: {planner}')
            self.get_logger().info(f'{"="*50}')

            results[planner] = {
                "trials": [],
                "successes": 0,
                "failures": 0,
            }

            trial_number = 0
            for pose_idx, (x, y, z) in enumerate(TEST_POSES):
                for trial in range(N_TRIALS):
                    trial_number += 1
                    
                    if not (planner == PLANNERS[0] and trial_number == 1):
                        home_ok = self._return_home()
                        if not home_ok:
                            self.get_logger().warn('Skipping — home reset failed')
                            results[planner]["failures"] += 1
                            continue
                        time.sleep(2.0)

                    # Skip home reset on very first trial — already there
                    if trial_number > 1:
                        home_ok = self._return_home()
                        if not home_ok:
                            self.get_logger().warn(
                                'Skipping trial — home reset failed'
                            )
                            results[planner]["failures"] += 1
                            continue
                        time.sleep(0.5)

                    metrics = self.run_trial(x, y, z, planner)

                    if metrics is not None:
                        metrics["pose"] = (x, y, z)
                        metrics["pose_idx"] = pose_idx
                        results[planner]["trials"].append(metrics)
                        results[planner]["successes"] += 1
                        self.get_logger().info(
                            f'    ✓ plan={metrics["planning_time"]:.3f}s '
                            f'exec={metrics["execution_time"]:.3f}s '
                            f'path={metrics["path_length"]:.4f}rad'
                        )
                    else:
                        results[planner]["failures"] += 1
                        self.get_logger().warn('    ✗ Failed')

        return results

    def print_summary(self, results):
        """Print comparison table to terminal."""
        print(f'\n{"="*70}')
        print(f'{"OMPL PLANNER COMPARISON RESULTS":^70}')
        print(f'{"="*70}')
        print(f'{"Planner":<35} {"Success%":>8} '
              f'{"Plan(s)":>8} {"Exec(s)":>8} {"Path(rad)":>10}')
        print(f'{"-"*70}')

        for planner, data in results.items():
            trials = data["trials"]
            total = data["successes"] + data["failures"]
            success_rate = (data["successes"] / total * 100) if total > 0 else 0

            if trials:
                mean_plan = np.mean([t["planning_time"] for t in trials])
                mean_exec = np.mean([t["execution_time"] for t in trials])
                mean_path = np.mean([t["path_length"] for t in trials])
            else:
                mean_plan = mean_exec = mean_path = 0.0

            short_name = planner.replace("kConfigDefault", "")
            print(f'{short_name:<35} {success_rate:>7.1f}% '
                  f'{mean_plan:>8.3f} {mean_exec:>8.3f} '
                  f'{mean_path:>10.4f}')

        print(f'{"="*70}')
        print(f'Trials per planner: '
              f'{len(TEST_POSES)} poses × {N_TRIALS} trials = '
              f'{len(TEST_POSES) * N_TRIALS} total')


def main():
    rclpy.init()
    node = OmplHarness()

    # Let joint states settle
    for _ in range(10):
        rclpy.spin_once(node, timeout_sec=0.1)

    results = node.run_comparison()
    node.print_summary(results)

    # Save to JSON for later analysis
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'/tmp/ompl_results_{timestamp}.json'

    json_results = {}
    for planner, data in results.items():
        json_results[planner] = {
            "successes": data["successes"],
            "failures": data["failures"],
            "trials": [
                {**t, "pose": list(t["pose"])}
                for t in data["trials"]
            ]
        }

    with open(filename, 'w') as f:
        json.dump(json_results, f, indent=2)

    node.get_logger().info(f'Results saved to {filename}')

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
