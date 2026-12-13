"""LEFT ReBeL alone in the dual cell: move_group + box_h_cut_executor + camera pole + table + parked right arm.

Run by path (no colcon package needed):

  source /opt/ros/humble/setup.bash
  source install/setup.bash   # the main install has the executor with the left cut gate trim since 2026-11-13
  export ROS_DOMAIN_ID=<id> ROS_LOCALHOST_ONLY=<1 for mock>
  ros2 launch tools/left_arm_single/left_arm.launch.py hardware_protocol:=mock_hardware

The driver is NOT started here (same as tools/right_arm_single/right_arm.launch.py): run
`ros2 launch igus_rebel rebel.launch.py hardware_protocol:=rebel robot_ip:=192.168.3.11` in another terminal
(mock: hardware_protocol:=mock_hardware).

Compared with the plain single-arm move_group.launch.py (which it does not include):
  * move_group AND the executor are built from the same blade_collision model (the dual per-arm planner's model);
    the executor gets the dual cell's LEFT parameters: igus_rebel_moveit_config/config/box_h_cut_executor.yaml, then
    dual_cut_bringup/config/arm_left_executor_overrides.yaml, then the blade-collision launch-owned values, merged by
    the SAME function the dual per-arm planner uses (per_arm_planning.launch.py load_executor_parameters, imported
    from its source file). execution_enabled and debug_motion_execution_enabled are false at start; plan_export_only is
    not set. 
  * static TF base_link -> camera_link = the calibration's camera_link pose (the left base IS the calibration's world,
    so no inversion); camera_link -> camera_color_optical_frame only in mock (camera_optical_tf:=auto), on the real
    cell the camera driver supplies it. Do NOT run box_perception with publish_calibration on the real cell.
  * `right_arm_parked`: the right arm at the SRDF home pose (all joints 0) as a padded box at arm_right_base.
  * `table`: the cell table as a collision box (src/dual_cut_bringup/scripts/table_collision.py, same arguments as
    per_arm_planning.launch.py: padding 10 mm, base_link exempt through an ACM entry).
"""

import importlib.util
import os
import sys
from pathlib import Path

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_param_builder import load_yaml
from launch_ros.actions import Node

HERE = Path(os.path.realpath(__file__)).parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import left_geometry as lg  # noqa: E402

PACKAGE = "igus_rebel_moveit_config"
DESCRIPTION = "igus_rebel_description"
IS_HUMBLE = os.environ.get("ROS_DISTRO") == "humble"
PER_ARM = REPO / "src" / "dual_cut_bringup" / "launch" / "per_arm_planning.launch.py"
LEFT_OVERRIDES = REPO / "src" / "dual_cut_bringup" / "config" / "arm_left_executor_overrides.yaml"
TABLE_SCRIPT = REPO / "src" / "dual_cut_bringup" / "scripts" / "table_collision.py"
REQUIRED_EXECUTOR_STRINGS = (b"left_debug_stop_at_approach", b"carton_contact_links")


def load_per_arm_module():
    """per_arm_planning.launch.py as a module (it defines the helpers; nothing runs at import)."""
    spec = importlib.util.spec_from_file_location("dual_per_arm_planning", PER_ARM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _setup(context):
    per_arm = load_per_arm_module()
    calibration_file = os.path.expanduser(LaunchConfiguration("calibration_file").perform(context)) \
        or str(lg.DEFAULT_CALIBRATION)
    hardware = LaunchConfiguration("hardware_protocol").perform(context)
    tool_variant = LaunchConfiguration("tool_variant").perform(context)
    blade = LaunchConfiguration("blade_collision").perform(context).strip().lower()
    use_blade = blade == "true"
    use_sim_time = LaunchConfiguration("use_sim_time")
    config_share = get_package_share_directory(PACKAGE)
    desc_share = get_package_share_directory(DESCRIPTION)

    executor = Path(get_package_prefix(PACKAGE)) / "lib" / PACKAGE / "box_h_cut_executor"
    real = executor.resolve()
    data = real.read_bytes()
    for needle in REQUIRED_EXECUTOR_STRINGS:
        if needle not in data:
            raise RuntimeError(f"box_h_cut_executor {real} is too old (no {needle.decode()}). Rebuild "
                               "igus_rebel_moveit_config into the main install, then: source install/setup.bash")

    executor_config = os.path.join(config_share, "config", "box_h_cut_executor.yaml")
    overrides = LaunchConfiguration("executor_overrides").perform(context).strip() or str(LEFT_OVERRIDES)
    # Same merge as the dual per-arm planner: YAML, then overrides, calibration-derived values, blade values;
    # execution_enabled and debug_motion_execution_enabled forced false (an overrides file with true is refused).
    executor_params = per_arm.load_executor_parameters(executor_config, overrides, "left", calibration_file, use_blade)
    assert executor_params["execution_enabled"] is False and executor_params["debug_motion_execution_enabled"] is False

    calibration = lg.rs.load_calibration(calibration_file)
    xyz, q = lg.camera_in_left_base(calibration)
    actions = [
        LogInfo(msg=f"[left_arm] executor binary: {real}"),
        LogInfo(msg=f"[left_arm] executor parameters: {executor_config} + {overrides} (blade_collision={blade}); "
                    f"execution_enabled={executor_params['execution_enabled']} "
                    f"debug_motion_execution_enabled={executor_params['debug_motion_execution_enabled']} "
                    f"left_cut_inward_m={executor_params.get('left_cut_inward_m')} "
                    f"cut_clearance_m={executor_params.get('cut_clearance_m')} "
                    f"left_lateral_standoff_m={executor_params.get('left_lateral_standoff_m')}"),
        LogInfo(msg=f"[left_arm] calibration {calibration_file} (source: {calibration['source']}); camera_link in "
                    f"base_link xyz={[round(v, 4) for v in xyz]} quat={[round(v, 5) for v in q]}"),
    ]
    publish_camera = LaunchConfiguration("publish_camera_tf").perform(context).lower() == "true"
    optical = LaunchConfiguration("camera_optical_tf").perform(context).lower()
    publish_optical = optical == "true" or (optical == "auto" and hardware == "mock_hardware")
    if publish_camera:
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="left_camera_link_tf",
            arguments=["--x", repr(xyz[0]), "--y", repr(xyz[1]), "--z", repr(xyz[2]),
                       "--qx", repr(q[0]), "--qy", repr(q[1]), "--qz", repr(q[2]), "--qw", repr(q[3]),
                       "--frame-id", "base_link", "--child-frame-id", "camera_link"]))
    if publish_optical:
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="left_camera_optical_tf",
            arguments=["--x", "0", "--y", "0", "--z", "0",
                       "--qx", "-0.5", "--qy", "0.5", "--qz", "-0.5", "--qw", "0.5",
                       "--frame-id", "camera_link", "--child-frame-id", "camera_color_optical_frame"]))
    actions.append(ExecuteProcess(
        cmd=[sys.executable, str(HERE / "right_arm_parked.py"),
             "--calibration-file", calibration_file, "--tool-variant", tool_variant,
             "--padding", LaunchConfiguration("right_arm_padding").perform(context)],
        output="screen", name="right_arm_parked"))
    if LaunchConfiguration("table_in_scene").perform(context).lower() == "true":
        actions.append(ExecuteProcess(
            cmd=[sys.executable, str(TABLE_SCRIPT), "--ros-args",
                 "-p", "arm:=left", "-p", f"calibration_file:={calibration_file}",
                 "-p", "output_frame_id:=base_link",
                 "-p", f"table_size:={float(LaunchConfiguration('table_size').perform(context))}",
                 "-p", f"table_thickness:={float(LaunchConfiguration('table_thickness').perform(context))}",
                 "-p", f"table_base_setback:={float(LaunchConfiguration('table_base_setback').perform(context))}",
                 "-p", f"padding_m:={float(LaunchConfiguration('table_padding_m').perform(context))}"],
            output="screen", name="table_collision"))

    # move_group (with the controllers, so ExecuteTaskSolution / execute_trajectory work), RViz and the camera pole.
    # NOT the plain move_group.launch.py: its move_group has no blade box, and the executor takes its ACM and scene
    # from move_group, so both must be built from the same blade_collision model (the dual per-arm planner does the same).
    moveit_args = executor_moveit_args(per_arm, context, config_share, desc_share, tool_variant, use_blade)
    actions.append(Node(package="moveit_ros_move_group", executable="move_group",
                        parameters=[{"use_sim_time": use_sim_time}, moveit_args], output="screen"))
    actions.append(Node(package=PACKAGE, executable="camera_pole_collision.py",
                        parameters=[{"use_sim_time": use_sim_time}], output="screen"))
    actions.append(Node(
        condition=IfCondition(LaunchConfiguration("use_gui")), package="rviz2", executable="rviz2",
        output={"both": "log"}, arguments=["-d", LaunchConfiguration("rviz_config")],
        parameters=[{k: moveit_args[k] for k in ("robot_description", "robot_description_semantic",
                                                 "robot_description_kinematics", "robot_description_planning")}]))
    if LaunchConfiguration("run_teleop").perform(context).lower() == "true":
        actions.extend(teleop_actions(context, moveit_args, use_sim_time))
    if LaunchConfiguration("run_executor").perform(context).lower() == "true":
        executor_node = Node(
            package=PACKAGE, executable="box_h_cut_executor",
            parameters=[executor_params, {"use_sim_time": use_sim_time}, moveit_args],
            additional_env={"FASTDDS_BUILTIN_TRANSPORTS": "UDPv4"}, output="screen")
        actions.append(TimerAction(period=float(LaunchConfiguration("box_h_cut_start_delay").perform(context)),
                                   actions=[executor_node]))
    return actions


# rebel_servo_relay (same wiring as src/dual_teleop/launch/dual_teleop.launch.py): pass-through smoothing plugin in Servo,
# trajectories go Servo -> relay -> JTC. Bounds of relay_max_lead_rad / relay_lead_time_s are dual_teleop's.
SERVO_PASS_THROUGH_PLUGIN = "rebel_servo_relay::PassThroughFilterPlugin"
RELAY_INPUT_TOPIC = "/servo_node/trajectory_out"
MAX_RELAY_MAX_LEAD_RAD = 0.15
MAX_RELAY_LEAD_TIME_S = 1.0


def relay_lead_args(context):
    """(max_lead_rad, lead_time_s) from the launch arguments; RuntimeError instead of clamping."""
    out = []
    for name, lo_excl, hi in (("relay_max_lead_rad", True, MAX_RELAY_MAX_LEAD_RAD),
                              ("relay_lead_time_s", False, MAX_RELAY_LEAD_TIME_S)):
        raw = LaunchConfiguration(name).perform(context)
        try:
            val = float(raw)
        except ValueError:
            val = float("nan")
        if not ((val > 0.0 if lo_excl else val >= 0.0) and val <= hi):  # also rejects NaN
            raise RuntimeError(f"{name}:={raw!r} is invalid: it must be a number in "
                               f"{'(0' if lo_excl else '[0'}, {hi}]. Refusing to start instead of clamping.")
        out.append(val)
    return out


TELEOP_HELP = """[left_arm] KEYBOARD TELEOP (MoveIt Servo) is up on this stack. Start the keyboard node in ANOTHER terminal (it needs a TTY),
  same ROS_DOMAIN_ID / ROS_LOCALHOST_ONLY as this launch:
      source /opt/ros/humble/setup.bash; source <ws>/install/setup.bash
      ros2 run igus_rebel_moveit_config rebel_servo_teleop_keyboard
  Keys (command frame starts as base_link: 'w' = base_link, 'e' = tool tip xeg32_tool_tip; 't' = Cartesian twist, 'j' = joint jog):
      arrows  UP/DOWN = +x/-x, LEFT/RIGHT = -y/+y;   ';' = +z, '.' = -z;   's' = stop;   i/k roll, n/m pitch, u/o yaw (press 'e' first)
      '-' / '=' slower / faster (x1.25 per press);  1..6 joint jog, 'r' reverses the joint direction;  'q' or Ctrl-C quits.
  Default speeds are LOW: 0.0167 m/s Cartesian (a tap moves ~5 mm), 0.15 rad/s rotation, 0.1 rad/s joint (max 0.10 m/s, 0.5, 0.4).
  Servo speed relay (servo_relay:=true, the default): Servo's output goes through a pass-through smoothing plugin and the
  rebel_servo_relay node (/trajectory_relay) before the JTC. The arm now reaches the commanded speed, about 3x faster than
  before at the same keyboard setting (the direct wiring realised ~1/3); a default tap is still ~5 mm. On a key release the
  arm stops where it is instead of going past and coming back. servo_relay:=false = the old direct Servo -> JTC wiring.
  A held key stops ~0.12 s after release. Teleop must be IDLE (no key held) during `left_cut.py execute` / `retract`: Servo and
  the executor / MoveIt execute both command the same JTC (rebel_arm_trajectory_controller); do not mix them."""


def teleop_actions(context, moveit_args, use_sim_time):
    """Opt-in run_teleop: servo_node + start_servo.py on the SAME model / semantic / kinematics / limits as this launch's
    move_group (it takes the cell scene -- carton, camera pole, right_arm_parked, table -- from move_group's monitored
    planning scene), Servo parameters from servo.yaml as igus_rebel_moveit_config/launch/move_group.launch.py does."""
    config_share = get_package_share_directory(PACKAGE)
    servo_context = load_yaml(Path(config_share) / "config" / "servo.yaml")
    if IS_HUMBLE:
        # Same translation as move_group.launch.py (Humble's Servo renamed / dropped parameters).
        joint_limit_margins = servo_context.pop("joint_limit_margins", [0.1])
        servo_context["joint_limit_margin"] = joint_limit_margins[0]
        servo_context.pop("use_smoothing", None)
        servo_context.pop("check_octomap_collisions", None)
        servo_context["planning_frame"] = "base_link"
        servo_context["ee_frame_name"] = "xeg32_tool_tip"
        servo_context["robot_link_command_frame"] = "base_link"
        servo_context["use_gazebo"] = False
    # servo.yaml has check_collisions false (operator decision 2026-09-30: the generic Servo scene went stale) and it stays
    # the default here. Mock 2026-11-25: with check_collisions TRUE Servo does not move at all at the approach pose (carton
    # closer than scene_collision_proximity_threshold 20 mm) nor at the cut start (blade inside the carton): the use case of
    # this teleop. `teleop_collision_check:=true` turns it on for jogging far from the carton.
    if LaunchConfiguration("teleop_collision_check").perform(context).lower() == "true":
        servo_context["check_collisions"] = True
    libexec = os.path.join(get_package_prefix("moveit_servo"), "lib", "moveit_servo")
    executable = "servo_node" if os.path.exists(os.path.join(libexec, "servo_node")) else "servo_node_main"
    servo_relay_arg = LaunchConfiguration("servo_relay").perform(context).strip().lower()
    if servo_relay_arg not in ("true", "false"):
        raise RuntimeError(f"servo_relay:={servo_relay_arg!r} is invalid: it must be 'true' or 'false'. "
                           "Refusing to start instead of guessing.")
    servo_relay = servo_relay_arg == "true"
    relay_max_lead, relay_lead_time = relay_lead_args(context)
    relay_nodes = []
    if servo_relay:
        # Servo -> relay -> JTC. The pass-through plugin keeps Servo's output velocity equal to the commanded one (the
        # default Butterworth filter would remove ~25 % of it). The JTC topic is servo.yaml's, made absolute.
        jtc_topic = "/" + str(servo_context["command_out_topic"]).lstrip("/")
        servo_context["command_out_topic"] = RELAY_INPUT_TOPIC
        servo_context["smoothing_filter_plugin_name"] = SERVO_PASS_THROUGH_PLUGIN
        relay_nodes.append(Node(
            package="rebel_servo_relay", executable="servo_trajectory_relay", name="trajectory_relay",
            parameters=[{
                "input_topic": RELAY_INPUT_TOPIC, "output_topic": jtc_topic, "joint_states_topic": "/joint_states",
                "publish_period_s": float(servo_context["publish_period"]),
                "max_lead_rad": relay_max_lead, "lead_time_s": relay_lead_time,
                # rebel.launch.py's robot_state_publisher holds the single-arm URDF (joint limits)
                "robot_description_node": "/robot_state_publisher",
            }],
            output="screen"))
    servo_args = {k: moveit_args[k] for k in ("robot_description", "robot_description_semantic",
                                              "robot_description_kinematics", "robot_description_planning")}
    return [
        LogInfo(msg=TELEOP_HELP + f"\n  Servo: planning_frame base_link, ee_frame xeg32_tool_tip, check_collisions="
                                  f"{servo_context.get('check_collisions')}, joint_limit_margin "
                                  f"{servo_context.get('joint_limit_margin')}, servo_relay={servo_relay}"),
        Node(package="moveit_servo", executable=executable,
             parameters=[{"use_sim_time": use_sim_time}, {"moveit_servo": servo_context},
                         {"planning_group_name": "igus_rebel_arm"}, servo_args], output="screen"),
        *relay_nodes,
        Node(package=PACKAGE, executable="start_servo.py", output="screen"),
    ]


def executor_moveit_args(per_arm, context, config_share, desc_share, tool_variant, use_blade):
    """The executor's moveit parameters: same dict as the single-arm launch, model with the blade box when
    use_blade (as the dual per-arm planner builds it)."""
    def cfg(name):
        return load_yaml(Path(config_share) / "config" / name)

    robot_description = Command([
        FindExecutable(name="xacro"), " ",
        os.path.join(desc_share, "urdf", "igus_rebel_xeg32_wrapper.urdf.xacro"),
        " hardware_protocol:=mock_hardware", " tool_variant:=", tool_variant,
        " blade_collision:=", "true" if use_blade else "false"]).perform(context)
    semantic = (Path(config_share) / "config" / "igus_rebel2.srdf").read_text()
    if use_blade:
        semantic = per_arm.with_blade_disable_pairs(
            semantic, (Path(config_share) / "config" / per_arm.BLADE_SRDF_FRAGMENT).read_text())
    ompl_context = cfg("ompl_planning.yaml")
    ompl_pipeline = ompl_context["move_group"]
    if IS_HUMBLE:
        per_arm.to_humble_pipeline(ompl_pipeline, per_arm.HUMBLE_OMPL_REQUEST_ADAPTERS)
    executor_ompl = dict(ompl_pipeline)
    executor_ompl["planner_configs"] = ompl_context["planner_configs"]
    executor_ompl["igus_rebel_arm"] = ompl_context["igus_rebel_arm"]
    chomp = cfg("chomp_planning.yaml")
    pilz = cfg("pilz_industrial_motion_planner_planning.yaml")
    if IS_HUMBLE:
        per_arm.to_humble_pipeline(chomp, per_arm.HUMBLE_CHOMP_REQUEST_ADAPTERS)
        per_arm.to_humble_pipeline(pilz, per_arm.HUMBLE_PILZ_REQUEST_ADAPTERS)
    args = {
        "robot_description": robot_description,
        "robot_description_semantic": semantic,
        "robot_description_kinematics": cfg("kinematics.yaml"),
        "robot_description_planning": cfg("joint_limits.yaml"),
        "moveit_simple_controller_manager": cfg("moveit_controllers.yaml"),
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "publish_planning_scene": True, "publish_geometry_updates": True, "publish_state_updates": True,
        "publish_transforms_updates": False, "publish_planning_scene_hz": 2.0,
        "trajectory_execution.allowed_execution_duration_scaling": 1.2,
        "trajectory_execution.allowed_goal_duration_margin": 0.5,
        "trajectory_execution.allowed_start_tolerance": 0.02,
        "trajectory_execution.execution_duration_monitoring": False,
        "capabilities": "move_group/ExecuteTaskSolutionCapability",
        "planning_pipelines": ["ompl", "chomp", "pilz_industrial_motion_planner"],
        "default_planning_pipeline": "ompl",
        "ompl": executor_ompl, "chomp": chomp, "pilz_industrial_motion_planner": pilz,
    }
    if not IS_HUMBLE:
        args["publish_robot_description"] = True
        args["publish_robot_description_semantic"] = True
    return args


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("hardware_protocol", default_value="mock_hardware",
                              choices=["mock_hardware", "rebel"],
                              description="Must match the driver launch (rebel.launch.py)"),
        DeclareLaunchArgument("tool_variant", default_value="knife_c", choices=["knife_c", "xeg32_knife_v1"]),
        DeclareLaunchArgument("use_gui", default_value="true"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("calibration_file", default_value=str(lg.DEFAULT_CALIBRATION)),
        DeclareLaunchArgument("executor_overrides", default_value="",
                              description=f"empty = {LEFT_OVERRIDES}"),
        DeclareLaunchArgument("blade_collision", default_value="true", choices=["true", "false"],
                              description="executor model with the knife_c_blade box, as the dual per-arm planner"),
        DeclareLaunchArgument("run_teleop", default_value="false",
                              description="opt-in: MoveIt Servo (servo_node + start_servo.py) for keyboard jogging; "
                                          "the keyboard node is started by the operator in another terminal"),
        DeclareLaunchArgument("servo_relay", default_value="true", choices=["true", "false"],
                              description="run_teleop: true = pass-through Servo smoothing + rebel_servo_relay between "
                                          "Servo and the JTC (arm moves at the commanded speed, no overshoot on release); "
                                          "false = old direct Servo -> JTC wiring (~1/3 of the commanded speed)"),
        DeclareLaunchArgument("relay_max_lead_rad", default_value="0.05",
                              description="servo_relay: bound on |reference - measured| in rad, in (0, 0.15]"),
        DeclareLaunchArgument("relay_lead_time_s", default_value="0.2",
                              description="servo_relay: lead per rad/s of joint velocity in s, in [0, 1]"),
        DeclareLaunchArgument("teleop_collision_check", default_value="false",
                              description="Servo collision checking against move_group's scene (servo.yaml: false). ON stops "
                                          "all jogging near / inside the carton (mock-verified)"),
        DeclareLaunchArgument("publish_camera_tf", default_value="true",
                              description="publish base_link -> camera_link (calibration camera_link, left base frame)"),
        DeclareLaunchArgument("camera_optical_tf", default_value="auto",
                              description="camera_link -> camera_color_optical_frame: auto = only in mock "
                                          "(the camera driver supplies it on the real cell)"),
        DeclareLaunchArgument("right_arm_padding", default_value="0.05"),
        DeclareLaunchArgument("table_in_scene", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("table_size", default_value="0.65"),
        DeclareLaunchArgument("table_thickness", default_value="0.04"),
        DeclareLaunchArgument("table_base_setback", default_value="0.110"),
        DeclareLaunchArgument("table_padding_m", default_value="0.010"),
        DeclareLaunchArgument("rviz_config", default_value=os.path.join(
            get_package_share_directory(PACKAGE), "launch", "moveit.rviz")),
        DeclareLaunchArgument("run_executor", default_value="true"),
        DeclareLaunchArgument("box_h_cut_start_delay", default_value="3.0"),
        OpaqueFunction(function=_setup),
    ])
