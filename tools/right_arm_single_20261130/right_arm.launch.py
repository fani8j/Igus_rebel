"""RIGHT ReBeL alone in the dual cell: move_group + box_h_cut_executor + camera pole + table + parked left arm.

Run by path (no colcon package needed):

  source /opt/ros/humble/setup.bash
  source install/setup.bash        # the MAIN install: its executor has left_debug_stop_at_cut_start / left_entry_mode
  export ROS_DOMAIN_ID=<id> ROS_LOCALHOST_ONLY=<1 for mock>
  ros2 launch tools/right_arm_single_20261130/right_arm.launch.py hardware_protocol:=mock_hardware

The driver is NOT started here: run `ros2 launch igus_rebel rebel.launch.py hardware_protocol:=rebel
robot_ip:=192.168.3.12` in another terminal (mock: hardware_protocol:=mock_hardware).

Mirror of tools/left_arm_single_frozen_20261125e/left_arm.launch.py (its model / teleop helpers are imported from
there), for the right arm:
  * executor parameters = box_h_cut_executor.yaml + dual_cut_bringup/config/arm_right_executor_overrides.yaml, merged by
    the SAME function the dual per-arm planner uses (per_arm_planning.launch.py load_executor_parameters), with the
    blade-collision values. The three snapshot-frame parameters of the dual planner (snapshot_frame_mode fixed_transform,
    snapshot_frame_id, snapshot_relabel) and plan_export_only are DROPPED: the executor refuses them without
    plan_export_only (no execute service), so this stack converts the snapshot itself (right_snapshot.py, called by
    right_cut.py plan) into the right base frame with the same 180 degree relabel; the executor then runs its
    left_only / middle_only code on a snapshot already in its frame. Every other right-arm setting (cut depth, corner
    margin, cut clearance, middle cut tilt, ...) is the dual stack's. execution_enabled and
    debug_motion_execution_enabled are false at start.
  * static TF base_link -> camera_link = B_right^-1 * T_world_camera_link (dual_arm_calibration.yaml); camera_link ->
    camera_color_optical_frame only in mock (camera_optical_tf:=auto). Do NOT run box_perception with
    publish_calibration on the real cell: it publishes the camera TF in the LEFT base frame.
  * `left_arm_parked`: the left arm at the SRDF home pose (all joints 0) as a padded box (left_arm_parked.py).
  * `table`: the cell table as a collision box in the right base frame (src/dual_cut_bringup/scripts/table_collision.py,
    arm:=right, padding 10 mm), as the left launch.
  * blade_collision (default true): move_group AND the executor use the model with the knife_c_blade box.
  * run_teleop:=true (opt-in): MoveIt Servo for keyboard jogging, as the left launch.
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
from launch_ros.actions import Node

HERE = Path(os.path.realpath(__file__)).parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import parked_arm  # noqa: E402,F401
import right_snapshot as rs  # noqa: E402

PACKAGE = "igus_rebel_moveit_config"
LEFT_LAUNCH = REPO / "tools" / "left_arm_single_frozen_20261125e" / "left_arm.launch.py"
PER_ARM = REPO / "src" / "dual_cut_bringup" / "launch" / "per_arm_planning.launch.py"
RIGHT_OVERRIDES = REPO / "src" / "dual_cut_bringup" / "config" / "arm_right_executor_overrides.yaml"
TABLE_SCRIPT = REPO / "src" / "dual_cut_bringup" / "scripts" / "table_collision.py"
REQUIRED_EXECUTOR_STRINGS = (b"left_debug_stop_at_cut_start", b"left_entry_mode", b"left_debug_stop_at_approach",
                             b"carton_contact_links")
# Dual-planner-only parameters (snapshot frame handled by the executor itself / export-only executor): see the module doc.
DROPPED_DUAL_PARAMETERS = ("plan_export_only", "snapshot_frame_mode", "snapshot_frame_id", "snapshot_relabel",
                           "snapshot_planning_base_xyz", "snapshot_planning_base_rpy")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def right_single_executor_parameters(per_arm, executor_config, overrides_file, calibration_file, use_blade):
    """The dual right-arm executor parameters minus the snapshot-frame ones (this stack converts the snapshot)."""
    params = per_arm.load_executor_parameters(str(executor_config), str(overrides_file), None, str(calibration_file),
                                              use_blade)
    for name in DROPPED_DUAL_PARAMETERS:
        params.pop(name, None)
    if params["execution_enabled"] is not False or params["debug_motion_execution_enabled"] is not False:
        raise RuntimeError("the executor parameters must start with execution_enabled and "
                           "debug_motion_execution_enabled false")
    return params


def check_executor_binary(real):
    data = Path(real).read_bytes()
    for needle in REQUIRED_EXECUTOR_STRINGS:
        if needle not in data:
            raise RuntimeError(f"box_h_cut_executor {real} is too old (no {needle.decode()}). Rebuild "
                               "igus_rebel_moveit_config into the main install, then: source install/setup.bash")


def _setup(context):
    ll = _load(LEFT_LAUNCH, "left_arm_launch_for_right")
    per_arm = ll.load_per_arm_module()
    calibration_file = os.path.expanduser(LaunchConfiguration("calibration_file").perform(context)) \
        or str(rs.DEFAULT_CALIBRATION)
    hardware = LaunchConfiguration("hardware_protocol").perform(context)
    tool_variant = LaunchConfiguration("tool_variant").perform(context)
    blade = LaunchConfiguration("blade_collision").perform(context).strip().lower()
    use_blade = blade == "true"
    use_sim_time = LaunchConfiguration("use_sim_time")
    config_share = get_package_share_directory(PACKAGE)
    desc_share = get_package_share_directory("igus_rebel_description")

    real = (Path(get_package_prefix(PACKAGE)) / "lib" / PACKAGE / "box_h_cut_executor").resolve()
    check_executor_binary(real)

    executor_config = os.path.join(config_share, "config", "box_h_cut_executor.yaml")
    overrides = LaunchConfiguration("executor_overrides").perform(context).strip() or str(RIGHT_OVERRIDES)
    executor_params = right_single_executor_parameters(per_arm, executor_config, overrides, calibration_file, use_blade)

    calibration = rs.load_calibration(calibration_file)
    xyz, q = rs.camera_in_right_base(calibration)
    actions = [
        LogInfo(msg=f"[right_arm] executor binary: {real}"),
        LogInfo(msg=f"[right_arm] executor parameters: {executor_config} + {overrides} (blade_collision={blade}, "
                    f"snapshot-frame parameters dropped: the snapshot is converted by right_cut.py); "
                    f"execution_enabled={executor_params['execution_enabled']} "
                    f"debug_motion_execution_enabled={executor_params['debug_motion_execution_enabled']} "
                    f"left_cut_inward_m={executor_params.get('left_cut_inward_m')} "
                    f"cut_clearance_m={executor_params.get('cut_clearance_m')} "
                    f"left_cut_corner_margin_m={executor_params.get('left_cut_corner_margin_m')} "
                    f"left_lateral_standoff_m={executor_params.get('left_lateral_standoff_m')}"),
        LogInfo(msg=f"[right_arm] calibration {calibration_file} (source: {calibration['source']}); camera_link in "
                    f"right base_link xyz={[round(v, 4) for v in xyz]} quat={[round(v, 5) for v in q]}"),
    ]
    publish_camera = LaunchConfiguration("publish_camera_tf").perform(context).lower() == "true"
    optical = LaunchConfiguration("camera_optical_tf").perform(context).lower()
    publish_optical = optical == "true" or (optical == "auto" and hardware == "mock_hardware")
    if publish_camera:
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="right_camera_link_tf",
            arguments=["--x", repr(xyz[0]), "--y", repr(xyz[1]), "--z", repr(xyz[2]),
                       "--qx", repr(q[0]), "--qy", repr(q[1]), "--qz", repr(q[2]), "--qw", repr(q[3]),
                       "--frame-id", "base_link", "--child-frame-id", "camera_link"]))
    if publish_optical:
        actions.append(Node(
            package="tf2_ros", executable="static_transform_publisher", name="right_camera_optical_tf",
            arguments=["--x", "0", "--y", "0", "--z", "0",
                       "--qx", "-0.5", "--qy", "0.5", "--qz", "-0.5", "--qw", "0.5",
                       "--frame-id", "camera_link", "--child-frame-id", "camera_color_optical_frame"]))
    actions.append(ExecuteProcess(
        cmd=[sys.executable, str(HERE / "left_arm_parked.py"),
             "--calibration-file", calibration_file, "--tool-variant", tool_variant,
             "--padding", LaunchConfiguration("left_arm_padding").perform(context)],
        output="screen", name="left_arm_parked"))
    if LaunchConfiguration("table_in_scene").perform(context).lower() == "true":
        actions.append(ExecuteProcess(
            cmd=[sys.executable, str(TABLE_SCRIPT), "--ros-args",
                 "-p", "arm:=right", "-p", f"calibration_file:={calibration_file}",
                 "-p", "output_frame_id:=base_link",
                 "-p", f"table_size:={float(LaunchConfiguration('table_size').perform(context))}",
                 "-p", f"table_thickness:={float(LaunchConfiguration('table_thickness').perform(context))}",
                 "-p", f"table_base_setback:={float(LaunchConfiguration('table_base_setback').perform(context))}",
                 "-p", f"padding_m:={float(LaunchConfiguration('table_padding_m').perform(context))}"],
            output="screen", name="table_collision"))

    moveit_args = ll.executor_moveit_args(per_arm, context, config_share, desc_share, tool_variant, use_blade)
    # 2026-12-11: the RIGHT arm's own knife TCP (wrapper xacro arg knife_tcp_arm:=right, pivot 2026-12-09 + curved
    # blade). The frozen left helper builds the model without it (= the LEFT TCP), so rebuild it here; move_group,
    # RViz, teleop and the executor all take it from moveit_args. rebel.launch.py robot_ip:=192.168.3.12 picks the
    # same TCP for the driver (knife_tcp_arm auto).
    knife_tcp_arm = LaunchConfiguration("knife_tcp_arm").perform(context)
    moveit_args["robot_description"] = Command([
        FindExecutable(name="xacro"), " ",
        os.path.join(desc_share, "urdf", "igus_rebel_xeg32_wrapper.urdf.xacro"),
        " hardware_protocol:=mock_hardware", " tool_variant:=", tool_variant,
        " blade_collision:=", "true" if use_blade else "false", " knife_tcp_arm:=", knife_tcp_arm]).perform(context)
    actions.append(LogInfo(msg=f"[right_arm] knife TCP: knife_tcp_arm={knife_tcp_arm}"))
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
        actions.extend(ll.teleop_actions(context, moveit_args, use_sim_time))
    if LaunchConfiguration("run_executor").perform(context).lower() == "true":
        executor_node = Node(
            package=PACKAGE, executable="box_h_cut_executor",
            parameters=[executor_params, {"use_sim_time": use_sim_time}, moveit_args],
            additional_env={"FASTDDS_BUILTIN_TRANSPORTS": "UDPv4"}, output="screen")
        actions.append(TimerAction(period=float(LaunchConfiguration("box_h_cut_start_delay").perform(context)),
                                   actions=[executor_node]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("hardware_protocol", default_value="mock_hardware",
                              choices=["mock_hardware", "rebel"],
                              description="Must match the driver launch (rebel.launch.py)"),
        DeclareLaunchArgument("tool_variant", default_value="knife_c", choices=["knife_c", "xeg32_knife_v1"]),
        DeclareLaunchArgument("knife_tcp_arm", default_value="right", choices=["right", "left"],
                              description="Whose calibrated knife TCP the planning model uses (right = this arm's "
                                          "own, 2026-12-11; left = the old behaviour)"),
        DeclareLaunchArgument("use_gui", default_value="true"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("calibration_file", default_value=str(rs.DEFAULT_CALIBRATION)),
        DeclareLaunchArgument("executor_overrides", default_value="", description=f"empty = {RIGHT_OVERRIDES}"),
        DeclareLaunchArgument("blade_collision", default_value="true", choices=["true", "false"],
                              description="executor model with the knife_c_blade box, as the dual per-arm planner"),
        DeclareLaunchArgument("run_teleop", default_value="false",
                              description="opt-in: MoveIt Servo (servo_node + start_servo.py) for keyboard jogging; "
                                          "the keyboard node is started by the operator in another terminal"),
        DeclareLaunchArgument("servo_relay", default_value="true", choices=["true", "false"],
                              description="run_teleop: true = pass-through Servo smoothing + rebel_servo_relay between "
                                          "Servo and the JTC (arm moves at the commanded speed); false = old direct wiring"),
        DeclareLaunchArgument("relay_max_lead_rad", default_value="0.05",
                              description="servo_relay: bound on |reference - measured| in rad, in (0, 0.15]"),
        DeclareLaunchArgument("relay_lead_time_s", default_value="0.2",
                              description="servo_relay: lead per rad/s of joint velocity in s, in [0, 1]"),
        DeclareLaunchArgument("teleop_collision_check", default_value="false",
                              description="Servo collision checking against move_group's scene (servo.yaml: false)"),
        DeclareLaunchArgument("publish_camera_tf", default_value="true",
                              description="publish base_link -> camera_link (right frame)"),
        DeclareLaunchArgument("camera_optical_tf", default_value="auto",
                              description="camera_link -> camera_color_optical_frame: auto = only in mock "
                                          "(the camera driver supplies it on the real cell)"),
        DeclareLaunchArgument("left_arm_padding", default_value="0.05"),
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
