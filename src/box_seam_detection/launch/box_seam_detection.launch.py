"""Launch the box_seam_detection DetectBox node (never the camera driver: start rebel_cameras separately)
and, by default, the passive side-cut probe (side_cut_vision) next to it.

Real cell (cameras in ROS domain 11), from a domain-11 shell:

  ros2 launch box_seam_detection box_seam_detection.launch.py                         # detector + probe
  ros2 launch box_seam_detection box_seam_detection.launch.py run_side_cut_probe:=false   # detector alone

The detector runs in THIS launch's domain (the camera domain). The probe needs the robot domain (TF, joint
states, coordinator status) and reads the cameras through a second context:
  robot_domain_id:=auto   (default) 12 when this launch's domain is 11, otherwise `same`
  robot_domain_id:=same   the probe runs in this domain, camera_domain_id -1 (mock / single-arm: one domain)
  robot_domain_id:=<0..232>   the probe runs in that domain, cameras read from this launch's domain
robot_localhost_only:=0|1 sets the probe's ROS_LOCALHOST_ONLY (default: inherited). The environment change is
scoped to the probe (GroupAction); the detector node's environment is untouched.
Single-arm left stack (air pass, probe-corrected cut): probe_setup:=left_single, started in the stack's domain
(its scripts call this detector's action from there; robot_domain_id auto = same in this setup).
Probe options: probe_arms, probe_left_blade_tip (default: the probe launch's own, the calibrated left blade
tip; '' = URDF TCP), probe_live_rate_hz. A second probe in the robot domain exits by itself (single-instance guard).
If side_cut_vision is not installed the detector still starts (the probe is skipped with a log line).
"""

import os
from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, SetEnvironmentVariable)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

REAL_CAMERA_DOMAIN = 11
REAL_ROBOT_DOMAIN = 12
MAX_DOMAIN = 232          # Fast DDS


def own_domain():
    value = os.environ.get("ROS_DOMAIN_ID", "").strip() or "0"
    try:
        return int(value)
    except ValueError:
        raise RuntimeError(f"ROS_DOMAIN_ID must be an integer, got {value!r}")


def resolve_domains(robot_domain_id, own):
    """-> (robot_domain or None, camera_domain_id for the probe). None = the probe runs in this domain (same)."""
    value = str(robot_domain_id).strip().lower()
    if value in ("", "auto"):
        value = str(REAL_ROBOT_DOMAIN) if own == REAL_CAMERA_DOMAIN else "same"
    if value == "same":
        return None, -1
    if not value.isdigit() or not 0 <= int(value) <= MAX_DOMAIN:
        raise RuntimeError(f"robot_domain_id must be auto, same or 0..{MAX_DOMAIN}, got {robot_domain_id!r}")
    robot = int(value)
    if robot == own:
        return None, -1
    return robot, own


def side_cut_probe_actions(context):
    cfg = lambda name: LaunchConfiguration(name).perform(context).strip()   # noqa: E731
    mode = cfg("run_side_cut_probe").lower()
    if mode not in ("true", "false"):
        raise RuntimeError(f"run_side_cut_probe must be true or false, got {mode!r}")
    if mode == "false":
        return []
    localhost = cfg("robot_localhost_only")
    if localhost not in ("", "0", "1"):
        raise RuntimeError(f"robot_localhost_only must be 0, 1 or empty (inherit), got {localhost!r}")
    own = own_domain()
    setup = cfg("probe_setup").lower()
    if setup not in ("dual", "left_single"):
        raise RuntimeError(f"probe_setup must be dual or left_single, got {setup!r}")
    rd = cfg("robot_domain_id")
    if setup == "left_single" and rd.strip().lower() in ("", "auto"):
        rd = "same"     # the single-arm scripts call this detector's action from the robot stack's domain: one domain
    robot, camera = resolve_domains(rd, own)
    try:
        probe_launch = Path(get_package_share_directory("side_cut_vision")) / "launch" / "side_cut_probe.launch.py"
    except PackageNotFoundError:
        return [LogInfo(msg="side-cut probe: package side_cut_vision not found (source its install setup.bash); "
                            "probe not started, detector only")]
    probe_args = {"camera_domain_id": str(camera), "arms": cfg("probe_arms")}
    if setup == "left_single":
        # tools/left_arm_single: base_link world, unprefixed joints, no coordinator (measure always), and the out dir
        # air_pass_analyse.py / probe_shift.py read by default
        probe_args.update({"arms": "left", "always_live": "true", "world_frame": "base_link", "arm_prefix": "",
                           "out_dir": os.path.expanduser("~/left_arm_single_probe")})
    if cfg("probe_left_blade_tip") != "__default__":
        probe_args["left_blade_tip"] = cfg("probe_left_blade_tip")
    if cfg("probe_live_rate_hz"):
        probe_args["live_rate_hz"] = cfg("probe_live_rate_hz")
    where = f"setup {setup}, " + (f"robot domain {robot}, cameras read from domain {camera}" if robot is not None
             else f"same domain {own}, cameras in the same domain")
    actions = [LogInfo(msg=f"side-cut probe: {where}")]
    if robot is not None:
        actions.append(SetEnvironmentVariable("ROS_DOMAIN_ID", str(robot)))
    if localhost:
        actions.append(SetEnvironmentVariable("ROS_LOCALHOST_ONLY", localhost))
    actions.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(str(probe_launch)),
                                            launch_arguments=probe_args.items()))
    return [GroupAction(actions)]     # scoped: the environment change does not leak to the detector


def generate_launch_description():
    default_cfg = str(Path(get_package_share_directory("box_seam_detection")) / "config" / "box_seam_detection.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=default_cfg, description="parameter YAML"),
        DeclareLaunchArgument("capture_source", default_value="node", description="node | recorder"),
        DeclareLaunchArgument("snapshot_path", default_value="/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json"),
        DeclareLaunchArgument("output_root", default_value="/home/farhan/Igus_rebel/outputs/rgbd_captures"),
        DeclareLaunchArgument("warm_daemon", default_value="true", description="ensure the SAM3 daemon at start"),
        DeclareLaunchArgument("run_side_cut_probe", default_value="true", choices=["true", "false"],
                              description="also start the passive side-cut probe (side_cut_vision)"),
        DeclareLaunchArgument("robot_domain_id", default_value="auto",
                              description="probe's robot domain: auto (12 if this domain is 11, else same) | same | 0..232"),
        DeclareLaunchArgument("robot_localhost_only", default_value="",
                              description="probe's ROS_LOCALHOST_ONLY (0|1); empty = inherit"),
        DeclareLaunchArgument("probe_arms", default_value="left,right"),
        DeclareLaunchArgument("probe_setup", default_value="dual", choices=["dual", "left_single"],
                              description="dual = the dual stack (coordinator-gated); left_single = tools/left_arm_single "
                                          "(arms left, always live, world base_link, no joint prefix, out ~/left_arm_single_probe)"),
        DeclareLaunchArgument("probe_left_blade_tip", default_value="__default__",
                              description="'__default__' = the probe launch's default (calibrated left blade tip); "
                                          "'' = URDF TCP; else a side_cut_blade_tip/v1 YAML"),
        DeclareLaunchArgument("probe_live_rate_hz", default_value="",
                              description="empty = the probe launch's default"),
        Node(
            package="box_seam_detection",
            executable="box_seam_detector_node",
            name="box_seam_detector",
            output="screen",
            additional_env={"OPENBLAS_NUM_THREADS": "1", "AUTOLABEL_V2_BLAS_PINNED": "1"},
            parameters=[
                LaunchConfiguration("params_file"),
                {
                    "capture_source": LaunchConfiguration("capture_source"),
                    "snapshot_path": LaunchConfiguration("snapshot_path"),
                    "output_root": LaunchConfiguration("output_root"),
                    "warm_daemon": LaunchConfiguration("warm_daemon"),
                },
            ],
        ),
        OpaqueFunction(function=side_cut_probe_actions),
    ])
