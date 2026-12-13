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
    if LaunchConfiguration("run_executor").perform(context).lower() == "true":
        executor_node = Node(
            package=PACKAGE, executable="box_h_cut_executor",
            parameters=[executor_params, {"use_sim_time": use_sim_time}, moveit_args],
            additional_env={"FASTDDS_BUILTIN_TRANSPORTS": "UDPv4"}, output="screen")
        actions.append(TimerAction(period=float(LaunchConfiguration("box_h_cut_start_delay").perform(context)),
                                   actions=[executor_node]))
    return actions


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
