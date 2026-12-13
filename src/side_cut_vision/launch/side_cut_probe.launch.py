"""Launch the passive side-cut probe. It adds ONE process (nice 10) and changes nothing else.

  ros2 launch side_cut_vision side_cut_probe.launch.py camera_domain_id:=11

left_blade_tip defaults to the calibrated left blade apex (LEFT_BLADE_TIP) when that file exists; pass
left_blade_tip:='' to measure from the URDF TCP instead. right_blade_tip defaults to '' (URDF TCP).

camera_domain_id is REQUIRED (no default): the real-cell cameras run in domain 11 while the probe runs in
the robot environment (ROS_DOMAIN_ID of the shell, 12 on the real cell). Use -1 only in a mock where
robot and cameras share one domain.

Single-arm left stack (tools/left_arm_single, base_link world, unprefixed joints, measuring also while no
coordinator runs): always_live:=true world_frame:=base_link arm_prefix:='' arms:=left (the box detector launch's
probe_setup:=left_single sets exactly these plus out_dir ~/left_arm_single_probe).
"""
import os

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration as LC

LEFT_CALIB = '/home/farhan/igus_rebel_ros2/scan_results/wrist_handeye_20261013_112818/result.yaml'
LEFT_BLADE_TIP = ('/home/farhan/igus_rebel_ros2/scan_results/side_cut_camera_align_20261021/'
                  'blade_tip_contact_20261115/left_blade_tip.yaml')
SNAPSHOT = '/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json'


def generate_launch_description():
    exe = os.path.join(get_package_prefix('side_cut_vision'), 'lib', 'side_cut_vision', 'side_cut_probe')
    args = [
        DeclareLaunchArgument('camera_domain_id', description='ROS domain of the cameras (REQUIRED; 11 on the real cell)'),
        DeclareLaunchArgument('arms', default_value='left,right'),
        DeclareLaunchArgument('left_calib', default_value=LEFT_CALIB),
        DeclareLaunchArgument('right_calib', default_value='',
                              description='empty = seed from the left calibration (UNCALIBRATED, flagged everywhere)'),
        DeclareLaunchArgument('left_blade_tip', default_value=LEFT_BLADE_TIP if os.path.exists(LEFT_BLADE_TIP) else '',
                              description='side_cut_blade_tip/v1 YAML (real blade apex); default = the calibrated '
                                          'left blade tip when that file exists; empty = URDF TCP'),
        DeclareLaunchArgument('right_blade_tip', default_value=''),
        DeclareLaunchArgument('snapshot_file', default_value=SNAPSHOT),
        DeclareLaunchArgument('out_dir', default_value='', description="empty = cut_recorder's default out dir"),
        DeclareLaunchArgument('live_rate_hz', default_value='10.0'),
        DeclareLaunchArgument('overlay_rate_hz', default_value='5.0'),
        DeclareLaunchArgument('overlay_context', default_value='robot'),
        # raw (default) or the driver's compressed topics: color/image_raw/compressed (JPEG q95) and
        # depth/image_raw/compressedDepth (lossless 16-bit PNG); same numbers on 779 real frames (2026-11-17)
        DeclareLaunchArgument('color_topic', default_value='color/image_raw'),
        DeclareLaunchArgument('depth_topic', default_value='depth/image_raw'),
        DeclareLaunchArgument('always_live', default_value='false', choices=['true', 'false'],
                              description='also measure while no coordinator run is live (single-arm stack)'),
        DeclareLaunchArgument('world_frame', default_value='world', description='base_link on the single-arm stack'),
        DeclareLaunchArgument('arm_prefix', default_value='__default__',
                              description="__default__ = the probe's own (arm_left_ / arm_right_); '' = unprefixed (single-arm)"),
    ]
    cmd = ['nice', '-n', '10', exe,
           '--camera-domain-id', LC('camera_domain_id'), '--arms', LC('arms'),
           '--left-calib', LC('left_calib'), '--right-calib', LC('right_calib'),
           '--left-blade-tip', LC('left_blade_tip'), '--right-blade-tip', LC('right_blade_tip'),
           '--snapshot-file', LC('snapshot_file'), '--live-rate-hz', LC('live_rate_hz'), '--overlay-rate-hz', LC('overlay_rate_hz'),
           '--overlay-context', LC('overlay_context'),
           '--color-topic', LC('color_topic'), '--depth-topic', LC('depth_topic')]
    cmd += ['--out-dir', LC('out_dir'), '--world-frame', LC('world_frame')]

    def process(context):
        extra = []
        if LC('always_live').perform(context) == 'true':
            extra.append('--always-live')
        prefix = LC('arm_prefix').perform(context)
        if prefix != '__default__':
            extra += ['--arm-prefix', prefix]
        return [ExecuteProcess(cmd=cmd + extra, output='screen', name='side_cut_probe')]

    return LaunchDescription(args + [OpaqueFunction(function=process)])
