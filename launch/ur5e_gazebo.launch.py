from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, ExecuteProcess,
    RegisterEventHandler
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import (
    Command, FindExecutable,
    LaunchConfiguration, PathJoinSubstitution
)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():

    # ── Arguments ─────────────────────────────────────────────
    declared_arguments = [
        DeclareLaunchArgument(
            "ur_type", default_value="ur5e",
            description="UR robot type"
        ),
        DeclareLaunchArgument(
            "use_sim_time", default_value="true",
            description="Use simulation clock"
        ),
        DeclareLaunchArgument(
            "gui", default_value="true",
            description="Launch the Gazebo GUI (gzclient). gui:=false runs a "
                        "headless gzserver only -- much lighter on RAM for long "
                        "unattended training. You can still watch any time by "
                        "running `gzclient` in another terminal."
        ),
    ]

    ur_type = LaunchConfiguration("ur_type")
    use_sim_time = LaunchConfiguration("use_sim_time")
    gui = LaunchConfiguration("gui")

    # ── Controller config path ─────────────────────────────────
    controller_config = PathJoinSubstitution([
        FindPackageShare("orange_rl"),
        "config", "gazebo_controllers.yaml"
    ])

    # ── Robot description ──────────────────────────────────────
    robot_description_content = Command([
        PathJoinSubstitution([FindExecutable(name="xacro")]),
        " ",
        PathJoinSubstitution([
            FindPackageShare("ur_description"),
            "urdf", "ur.urdf.xacro"
        ]),
        " ur_type:=", ur_type,
        " name:=ur",
        " use_fake_hardware:=false",
        " sim_gazebo:=true",
        " simulation_controllers:=", controller_config,
    ])
    robot_description = {"robot_description": robot_description_content}

    # ── robot_state_publisher ──────────────────────────────────
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[robot_description, {"use_sim_time": use_sim_time}],
    )

    # ── Gazebo ─────────────────────────────────────────────────
    # gui:=true  -> `gazebo`   (gzserver engine + gzclient window)
    # gui:=false -> `gzserver` only, HEADLESS. Far lighter on RAM for long
    #   unattended runs. Watch any time with `gzclient` in another terminal --
    #   it attaches to the running gzserver and detaches on close.
    # NOTE: libgazebo_ros_state.so (/get_model_list) is a WORLD plugin, not a
    # system plugin -- it CANNOT be loaded with `-s`. The env no longer needs it.
    _gz_plugins = ["-s", "libgazebo_ros_init.so", "-s", "libgazebo_ros_factory.so"]
    gazebo_gui = ExecuteProcess(
        condition=IfCondition(gui),
        cmd=["gazebo", "--verbose"] + _gz_plugins,
        output="screen",
    )
    gazebo_headless = ExecuteProcess(
        condition=UnlessCondition(gui),
        cmd=["gzserver", "--verbose"] + _gz_plugins,
        output="screen",
    )

    # ── Spawn robot ────────────────────────────────────────────
    spawn_robot = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        arguments=[
            "-topic", "robot_description",
            "-entity", "ur5e",
            "-x", "0.0",
            "-y", "0.0",
            "-z", "0.05",
        ],
        output="screen",
    )

    # ── Controllers ────────────────────────────────────────────
    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager", "/controller_manager"
        ],
    )

    joint_trajectory_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_trajectory_controller",
            "--controller-manager", "/controller_manager"
        ],
    )

    # Start controllers sequentially after robot spawns
    start_jsb = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=spawn_robot,
            on_exit=[joint_state_broadcaster_spawner],
        )
    )

    start_jtc = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[joint_trajectory_controller_spawner],
        )
    )

    return LaunchDescription(declared_arguments + [
        gazebo_gui,
        gazebo_headless,
        robot_state_publisher,
        spawn_robot,
        start_jsb,
        start_jtc,
    ])
