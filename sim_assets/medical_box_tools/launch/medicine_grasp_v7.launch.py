"""MoveIt - medicine grasp, suction tool v7 (left tool joint tilted 40 deg): plan-only MoveIt + ros2_control (mock) bring-up for tools/moveit_sample_pick.py.
NEW launch file (this worktree).  Same node set / arguments as the installed rebel_medicine_grasp_moveit_config/launch/medicine_grasp.launch.py (copied opaque function), with two differences:
  * robot_description is read from the `urdf_file` argument (default /home/farhan/.cache_medicine_scratch/medicine_v7.urdf, made by tools/v7_reach_check.py make_urdf = the robot with the suction tool v7 meshes
    (file:// URIs into cad/medical_box_tooling_v1/suction_tool_v7) and the 40 deg bend inside the link / TCP frames; the plan data/plans/topdown_T2_v7_single130_parallel_safe_S60.json uses exactly this model.
    NOTE: tools/angled_suction_study.py make_urdf(40) (v5 tool geometry tilted 40 deg) is NOT the same model: its TCP lands 41 mm higher at the press pose).  That URDF has no <ros2_control> block, so the block of the
    xacro-built (installed) description is spliced in for ros2_control_node; geometry / links are those of the file.
  * add_medicine_shelf defaults to false (the sample-pick script puts the real stocked cabinet into the scene).
SRDF, kinematics, limits, OMPL/Pilz, controllers: the installed rebel_medicine_grasp_moveit_config (symlinks into the main repo; not modified).  hardware_protocol: mock_hardware | isaac_topic only;
allow_trajectory_execution default false (plan-only, move_group gets no controller manager).

  export ROS_DOMAIN_ID=174 ROS_LOCALHOST_ONLY=1
  source /opt/ros/humble/setup.bash; source /home/farhan/igus_rebel_ros2/install/setup.bash; source /home/farhan/.cache_medicine_scratch/install/setup.bash
  nice -n 19 ros2 launch <this dir>/medicine_grasp_v7.launch.py hardware_protocol:=mock_hardware
"""
import os
import re
import subprocess
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_param_builder import load_yaml
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

DESC_PKG = "rebel_medicine_grasp_description"
PKG = "rebel_medicine_grasp_moveit_config"
CONTROLLERS = ("gantry_trajectory_controller", "arm_left_trajectory_controller", "arm_right_trajectory_controller", "right_gripper_controller")


def opaque_func(context, *args, **kwargs):
    cfg = Path(get_package_share_directory(PKG)) / "config"
    desc = Path(get_package_share_directory(DESC_PKG))
    hardware_protocol = LaunchConfiguration("hardware_protocol").perform(context)
    if hardware_protocol not in ("mock_hardware", "isaac_topic"):
        raise RuntimeError("hardware_protocol must be mock_hardware or isaac_topic (no real-hardware option), got %r" % hardware_protocol)
    use_sim_time = {"use_sim_time": LaunchConfiguration("use_sim_time")}
    allow_exec = LaunchConfiguration("allow_trajectory_execution").perform(context).lower() in ("true", "1")

    # subprocess with an argument list (not launch's Command, which shlex-splits one string): install paths may contain spaces (external drive scratch workspace)
    xacro_cmd = ["xacro", str(desc / "urdf" / "rebel_medicine_grasp.urdf.xacro"),
                 "hardware_protocol:=" + hardware_protocol,
                 "initial_positions_file:=" + str(cfg / "initial_positions.yaml")]
    xacro_urdf = subprocess.run(xacro_cmd, check=True, capture_output=True, text=True).stdout
    urdf_file = Path(LaunchConfiguration("urdf_file").perform(context))
    if not urdf_file.is_file():
        raise RuntimeError("urdf_file not found: %s (make it with tools/angled_suction_study.py make_urdf(40))" % urdf_file)
    urdf = urdf_file.read_text()
    if "<ros2_control" not in urdf:                # the scratch angled URDFs were expanded without the ros2_control block: splice in the one of the installed xacro
        m = re.search(r"<ros2_control\b.*?</ros2_control>", xacro_urdf, re.S)
        if m is None:
            raise RuntimeError("no <ros2_control> block in the xacro output")
        k = urdf.rindex("</robot>")
        urdf = urdf[:k] + m.group(0) + "\n" + urdf[k:]
    robot_description = {"robot_description": urdf}
    robot_description_semantic = {"robot_description_semantic": (cfg / "rebel_medicine_grasp.srdf").read_text()}

    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", output="both",
               parameters=[robot_description, use_sim_time])
    control = Node(package="controller_manager", executable="ros2_control_node", output="both",
                   parameters=[robot_description, str(cfg / "ros2_controllers.yaml"), use_sim_time])

    def spawner(name):
        return Node(package="controller_manager", executable="spawner", output="both",
                    arguments=[name, "--controller-manager", "/controller_manager"])

    # Concurrent spawners calling load_controller fail at random on hosts without RT scheduling: run them strictly one after the other.
    chain = [spawner("joint_state_broadcaster")] + [spawner(n) for n in CONTROLLERS]
    handlers = [RegisterEventHandler(OnProcessExit(target_action=chain[i], on_exit=[chain[i + 1]])) for i in range(len(chain) - 1)]

    # ---- move_group (Humble parameter layout) ----
    kinematics = load_yaml(cfg / "kinematics.yaml")
    joint_limits = load_yaml(cfg / "joint_limits.yaml")
    joint_limits.update(load_yaml(cfg / "pilz_cartesian_limits.yaml"))          # cartesian_limits for Pilz LIN/CIRC
    ompl = load_yaml(cfg / "ompl_planning.yaml")
    pilz = load_yaml(cfg / "pilz_planning.yaml")
    controllers = load_yaml(cfg / "moveit_controllers.yaml")
    trajectory_execution = controllers.pop("trajectory_execution")
    moveit_args = {
        **robot_description,
        **robot_description_semantic,
        "robot_description_kinematics": kinematics,
        "robot_description_planning": joint_limits,
        "planning_pipelines": ["ompl", "pilz_industrial_motion_planner"],
        "default_planning_pipeline": "ompl",
        "ompl": ompl,
        "pilz_industrial_motion_planner": pilz,
        "trajectory_execution": trajectory_execution,
        "allow_trajectory_execution": allow_exec,        # plan-only unless explicitly enabled
        "moveit_manage_controllers": False,
        "publish_planning_scene": True,
        "publish_geometry_updates": True,
        "publish_state_updates": True,
        "publish_transforms_updates": True,
        "publish_planning_scene_hz": 2.0,
    }
    if allow_exec:
        moveit_args["moveit_simple_controller_manager"] = controllers
        moveit_args["moveit_controller_manager"] = "moveit_simple_controller_manager/MoveItSimpleControllerManager"
    # else: plan-only.  Besides allow_trajectory_execution:=false, move_group is given NO controller manager / controller list, so even a stray
    # /execute_trajectory goal could not reach a controller (belt and braces; Humble's /execute_trajectory action server exists regardless).
    move_group = Node(package="moveit_ros_move_group", executable="move_group", output="screen",
                      parameters=[use_sim_time, moveit_args], condition=IfCondition(LaunchConfiguration("run_move_group")))

    scene = Node(package=PKG, executable="add_medicine_shelf.py", name="add_medicine_shelf", output="screen",
                 parameters=[use_sim_time, {"scene_file": LaunchConfiguration("scene_file"),
                                            "pull_out": ParameterValue(LaunchConfiguration("pull_out"), value_type=float)}],
                 condition=IfCondition(LaunchConfiguration("add_medicine_shelf")))
    banner = LogInfo(msg="MoveIt - medicine grasp: hardware_protocol=%s, allow_trajectory_execution=%s (%s); left = suction tool v7 = URDF %s (TCP arm_left_suction_tcp), "
                         "right = LEHF20K2-48 gripper (TCP arm_right_gripper_tcp)" % (hardware_protocol, allow_exec, "EXECUTION ENABLED" if allow_exec else "plan-only", urdf_file))

    rviz = Node(package="rviz2", executable="rviz2", output="log", arguments=["-d", LaunchConfiguration("rviz_config")],
                parameters=[robot_description, robot_description_semantic, {"robot_description_kinematics": kinematics},
                            {"robot_description_planning": joint_limits}, use_sim_time],
                condition=IfCondition(LaunchConfiguration("use_rviz")))

    return [banner, rsp, control, chain[0], *handlers, move_group, scene, rviz]


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory(PKG), "config")
    return LaunchDescription([
        DeclareLaunchArgument("hardware_protocol", default_value="mock_hardware", choices=["mock_hardware", "isaac_topic"],
                              description="mock_components/GenericSystem, or topic_based_ros2_control talking to Isaac Sim "
                                          "(/dual_arm/isaac_joint_commands, /dual_arm/isaac_joint_states). No real-hardware option."),
        DeclareLaunchArgument("urdf_file", default_value="/home/farhan/.cache_medicine_scratch/medicine_v7.urdf",
                              description="robot URDF (default: medicine_v7.urdf = the model of the S60 plan)"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("allow_trajectory_execution", default_value="false",
                              description="false = plan-only: move_group loads no controller manager and cannot execute. "
                                          "true also needs the controllers (mock or Isaac) running."),
        DeclareLaunchArgument("run_move_group", default_value="true"),
        DeclareLaunchArgument("use_rviz", default_value="false"),
        DeclareLaunchArgument("rviz_config", default_value=os.path.join(cfg, "rebel_medicine_grasp.rviz")),
        DeclareLaunchArgument("add_medicine_shelf", default_value="false",
                              description="add the shelf, plinth and packed cartons (config/medicine_shelf_scene.yaml) to the planning scene"),
        DeclareLaunchArgument("scene_file", default_value=os.path.join(cfg, "medicine_shelf_scene.yaml")),
        DeclareLaunchArgument("pull_out", default_value="0.0",
                              description="pull the target carton this far (m) out of the shelf toward the robot (0.100 = the handoff state)"),
        OpaqueFunction(function=opaque_func),
    ])
