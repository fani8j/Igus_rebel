from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import (
    Command,
    FindExecutable,
    LaunchConfiguration,
    PathJoinSubstitution,
    PythonExpression,
)
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from ament_index_python.packages import get_package_share_directory
import os


def _gripper_setup(context):
    """Start the JXC gripper node (/jxc_gripper_node) next to the real driver."""
    mode = LaunchConfiguration("run_gripper").perform(context).strip().lower()
    hw = LaunchConfiguration("hardware_protocol").perform(context).strip()
    if mode == "auto":
        mode = "true" if hw == "rebel" else "false"
    if mode != "true":
        return []
    gripper_launch = os.path.join(
        get_package_share_directory("rebel_gripper_io"), "launch", "jxc_gripper.launch.py")
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gripper_launch),
        launch_arguments={
            "arm": "",
            "init_on_start": LaunchConfiguration("gripper_init_on_start").perform(context),
        }.items())]


KNIFE_TCP_XYZ = {"left": "-0.042069 -0.089590 0.104551", "right": "-0.046600 -0.092300 0.103500"}
RIGHT_ARM_ROBOT_IP = "192.168.3.12"


def resolve_knife_tcp_arm(knife_tcp_arm, robot_ip):
    """auto -> right for the right arm's controller (192.168.3.12), else left; left/right as given."""
    if knife_tcp_arm == "auto":
        return "right" if robot_ip.strip() == RIGHT_ARM_ROBOT_IP else "left"
    return knife_tcp_arm


def _knife_tcp_setup(context):
    """Log the resolved knife TCP once (the xacro gets the same resolution through knife_tcp_arm_resolved)."""
    arm = resolve_knife_tcp_arm(LaunchConfiguration("knife_tcp_arm").perform(context),
                                LaunchConfiguration("robot_ip").perform(context))
    return [LogInfo(msg=f"[INFO] knife TCP: knife_tcp_arm={arm} ({LaunchConfiguration('knife_tcp_arm').perform(context)}, "
                        f"robot_ip={LaunchConfiguration('robot_ip').perform(context)}) -> "
                        f"{KNIFE_TCP_XYZ[arm]} m in igus_tool0 (applies to tool_variant knife_c)")]


def generate_launch_description():
    run_gripper_arg = DeclareLaunchArgument(
        "run_gripper",
        default_value="auto",
        choices=["auto", "true", "false"],
        description="Start the JXC gripper node (rebel_gripper_io, /jxc_gripper_node) with the "
                    "driver. auto = only with hardware_protocol:=rebel. Do not start "
                    "jxc_gripper.launch.py by hand next to run_gripper:=true (duplicate node).",
    )
    gripper_init_arg = DeclareLaunchArgument(
        "gripper_init_on_start",
        default_value="true",
        choices=["true", "false"],
        description="Gripper node parameter init_on_start: servo on / home at start if not "
                    "already done",
    )
    hardware_protocol_arg = DeclareLaunchArgument(
        "hardware_protocol",
        default_value="rebel",
        choices=["mock_hardware", "gazebo", "isaac_topic", "rebel"],
        description="Which hardware protocol or mock hardware should be used",
    )
    move_joint_vel_arg = DeclareLaunchArgument(
        "move_joint_max_velocity_percent",
        default_value="25",
        description="CRI MoveJoint velocity cap in percent (driver default 25, hard cap 100); raise only "
                    "for supervised real-arm tests",
    )
    robot_ip_arg = DeclareLaunchArgument(
        "robot_ip",
        default_value="192.168.3.11",
        description="CRI controller IPv4 address (192.168.3.11 wired LAN, 192.168.50.133 Wi-Fi)",
    )

    jog_velocity_scale_arg = DeclareLaunchArgument(
        "jog_velocity_scale",
        default_value="1.65",
        description="Joint jog scale: jog [%] = scale * velocity [deg/s]. 1.65 since 2026-10-31 (real left arm: "
                    "the robot moves 0.600 deg/s per jog %, exact scale 1.667, 10-100 %; the C++ fallback "
                    "when the parameter is absent stays 2.0). controller.yaml gains assume this scale.",
    )

    knife_tcp_arm_arg = DeclareLaunchArgument(
        "knife_tcp_arm",
        default_value="auto",
        choices=["auto", "left", "right"],
        description="Whose calibrated knife TCP the driver URDF carries (xacro arg knife_tcp_arm; tool_variant "
                    "knife_c only). auto = right when robot_ip is 192.168.3.12, else left. move_group.launch.py "
                    "must get the same arm (its guard compares the two).",
    )
    knife_tcp_arm_resolved = PythonExpression([
        "('right' if '", LaunchConfiguration("robot_ip"), "'.strip() == '", RIGHT_ARM_ROBOT_IP,
        "' else 'left') if '", LaunchConfiguration("knife_tcp_arm"), "' == 'auto' else '",
        LaunchConfiguration("knife_tcp_arm"), "'",
    ])

    tool_variant_arg = DeclareLaunchArgument(
        "tool_variant",
        default_value="knife_c",
        choices=["knife_c", "xeg32_knife_v1"],
        description="Tool model on link6 (xacro arg tool_variant): knife_c = variant-C knife "
                    "holder (default), xeg32_knife_v1 = previous XEG-32 gripper + old knife. "
                    "Must match the move_group launch.",
    )
    mock_move_joint_arg = DeclareLaunchArgument(
        "mock_move_joint",
        default_value="false",
        choices=["true", "false"],
        description="mock_hardware only: serve the move_joint action with a mock (streams "
        "positions through an inactive forward_command_controller). Ignored for other "
        "hardware_protocol values; the real driver serves the action itself.",
    )

    igus_rebel_pkg = get_package_share_directory("igus_rebel")
    igus_rebel_desc_pkg = get_package_share_directory("igus_rebel_description")

    controller_config_path = PathJoinSubstitution(
        [
            igus_rebel_pkg,
            "config",
            PythonExpression(
                [
                    "'controller.yaml' if '",
                    LaunchConfiguration("hardware_protocol"),
                    "' == 'rebel' else 'controller_mock.yaml'",
                ]
            ),
        ]
    )

    robot_description_file = os.path.join(
        igus_rebel_desc_pkg,
        "urdf",
        "igus_rebel_xeg32_wrapper.urdf.xacro",
    )

    robot_description = {"robot_description": ParameterValue(
        Command(
            [
                FindExecutable(name="xacro"),
                " ",
                robot_description_file,
                " hardware_protocol:=",
                LaunchConfiguration("hardware_protocol"),
                " robot_ip:=",
                LaunchConfiguration("robot_ip"),
                " jog_velocity_scale:=",
                LaunchConfiguration("jog_velocity_scale"),
                " tool_variant:=",
                LaunchConfiguration("tool_variant"),
                " knife_tcp_arm:=",
                knife_tcp_arm_resolved,
                " move_joint_max_velocity_percent:=",
                LaunchConfiguration("move_joint_max_velocity_percent"),
            ]
        ),
        value_type=str,
    )}

    ros2_control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[
            robot_description,
            controller_config_path],
        output="both",
    )

    robot_state_pub_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[robot_description],
        output="both",
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"],
        output="both",
    )

    robot_trajectory_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "rebel_arm_trajectory_controller",
            "--controller-manager",
            "/controller_manager",
        ],
        output="both",
    )

    # Two spawners calling load_controller concurrently fail at random on hosts
    # without RT scheduling (either controller can be the one that fails). Start
    # the trajectory spawner only after the broadcaster spawner has exited.
    # Ported from github.com/ccjameslai/compal_robot commit efecba2.
    delayed_robot_trajectory_controller_spawner = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[robot_trajectory_controller_spawner],
        )
    )

    use_mock_move_joint = IfCondition(
        PythonExpression([
            "'", LaunchConfiguration("mock_move_joint"), "' == 'true' and '",
            LaunchConfiguration("hardware_protocol"), "' == 'mock_hardware'",
        ])
    )

    mock_move_joint_server = Node(
        package="igus_rebel",
        executable="mock_move_joint_server",
        # Same node name as the real driver's plugin node, so the action is /igus_rebel/move_joint.
        name="igus_rebel",
        output="both",
        condition=use_mock_move_joint,
    )

    mock_move_joint_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "mock_move_joint_controller",
            "--controller-manager",
            "/controller_manager",
            "--inactive",
        ],
        output="both",
        condition=use_mock_move_joint,
    )

    # Same one-at-a-time rule as above: after the trajectory spawner exited.
    delayed_mock_move_joint_controller_spawner = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=robot_trajectory_controller_spawner,
            on_exit=[mock_move_joint_controller_spawner],
        )
    )

    return LaunchDescription([
        hardware_protocol_arg,
        robot_ip_arg,
        jog_velocity_scale_arg,
        move_joint_vel_arg,
        tool_variant_arg,
        knife_tcp_arm_arg,
        mock_move_joint_arg,
        run_gripper_arg,
        gripper_init_arg,
        OpaqueFunction(function=_knife_tcp_setup),
        ros2_control_node,
        robot_state_pub_node,
        joint_state_broadcaster_spawner,
        delayed_robot_trajectory_controller_spawner,
        mock_move_joint_server,
        delayed_mock_move_joint_controller_spawner,
        OpaqueFunction(function=_gripper_setup),
    ])
