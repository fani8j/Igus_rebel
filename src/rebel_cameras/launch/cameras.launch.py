"""All cell cameras in one launch.

    /camera/...                    Gemini 336, static scene camera (config/scene_camera.yaml)
    /arm_left/wrist_camera/...     Gemini 305, left arm knife      (config/wrist_camera.yaml)
    /arm_left/gripper_camera/...   USB camera, left gripper        (config/left_gripper_camera.yaml)
    /arm_right/wrist_camera/...    Gemini 305, right arm knife     (config/right_wrist_camera.yaml)
    /arm_right/gripper_camera/...  USB camera, right gripper       (config/right_gripper_camera.yaml)

    ros2 launch rebel_cameras cameras.launch.py                       # scene + grippers
    ros2 launch rebel_cameras cameras.launch.py wrist:=true right_wrist:=true
    ros2 launch rebel_cameras cameras.launch.py wrist:=true right_wrist:=true orbbec_fps:=30

The wrist 305s are off by default (2026-10-26: not needed now, and with the
336, a 305 and both gripper cameras on one hub the 336 dropped off USB every
~20 s; scene + grippers alone ran stable).

The Logitech C930e knife webcam is no longer started here (removed 2026-10-20);
run `ros2 launch knife_camera knife_camera.launch.py` separately if needed.

Topics are grouped per arm, but TF frame names still come from each config's
camera_name (wrist_camera_*, right_wrist_camera_*), so the left-arm hand-eye
(link6 -> wrist_camera_link) is unchanged. The gripper cameras publish only
image_raw/compressed (camera JPEG passthrough) and camera_info. Each runs under
scripts/gripper_camera_supervisor.py, which waits for an unplugged camera and
restarts usb_cam after a crash, a stall or a replug.

All cameras stamp frames with the host clock (Orbbec time_domain=global,
usb_cam at capture), so consumers pair them with message_filters
ApproximateTimeSynchronizer; check with `ros2 run rebel_cameras camera_sync_check.py`.
There is no hardware trigger between them.
"""

import os
import re
import tempfile

import yaml
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction,
                            IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable,
                            TimerAction)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import PushRosNamespace

# Orbbec recommends staggering multiple devices.
WRIST_START_DELAY_S = 2.0
RIGHT_WRIST_START_DELAY_S = 4.0
# usb_cam scans every /dev/video* node when it starts, and aborts if one
# disappears mid-scan; Orbbec USB resets and driver starts remove and recreate
# theirs. So the gripper cameras start first and the Orbbecs wait this long.
GRIPPER_SCAN_DELAY_S = 2.0
# Both gripper cameras ("HD USB Camera"). The supervisor refuses any other
# device at the configured by-path (e.g. a Gemini 305 on the same hub port).
GRIPPER_CAMERA_USB_ID = '05a3:9230'


def _orbbec(launch_file, config_file, namespace='', topic_name=None, dds_profile=None):
    """Orbbec driver publishing under /<namespace>/<topic_name>/...

    dds_profile: a Fast DDS XML profile for this driver only
    (FASTRTPS_DEFAULT_PROFILES_FILE, scoped to the group; see
    config/fastdds_large_images.xml).

    orbbec_camera takes its topic namespace and node name from the
    camera_name launch argument, but the TF frame prefix from the camera_name
    parameter, which the config file overrides. So topic_name can differ from
    the config's camera_name without renaming any frames.
    """
    with open(config_file) as f:
        camera_name = yaml.safe_load(f)['camera_name']
    orbbec_launch = os.path.join(
        get_package_share_directory('orbbec_camera'), 'launch', launch_file)
    actions = [PushRosNamespace(namespace)] if namespace else []
    if dds_profile:
        actions.append(SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE', dds_profile))
    return GroupAction(actions + [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(orbbec_launch),
        launch_arguments={
            'camera_name': topic_name or camera_name,
            'config_file_path': config_file,
        }.items(),
    )])


def _config_with_fps(config_file, fps):
    """config_file, or a copy of it with color_fps/depth_fps set to fps.

    The orbbec launch files let the config file override their color_fps /
    depth_fps launch arguments, so the fps is changed in a copy instead.
    """
    if not fps:
        return config_file
    with open(config_file) as f:
        params = yaml.safe_load(f)
    params['color_fps'] = params['depth_fps'] = int(fps)
    path = os.path.join(tempfile.gettempdir(),
                        f'rebel_cameras_{os.getpid()}_{fps}fps_{os.path.basename(config_file)}')
    with open(path, 'w') as f:
        yaml.safe_dump(params, f, sort_keys=False)
    return path


def _gripper_camera_paths():
    """by-path names of the plugged-in gripper cameras (USB id GRIPPER_CAMERA_USB_ID)."""
    by_path = '/dev/v4l/by-path'
    paths = []
    for link in sorted(os.listdir(by_path)) if os.path.isdir(by_path) else []:
        if not link.endswith(':1.0-video-index0'):
            continue
        usb_dev = f'/sys/class/video4linux/{os.path.basename(os.path.realpath(os.path.join(by_path, link)))}/device/..'
        try:
            with open(f'{usb_dev}/idVendor') as v, open(f'{usb_dev}/idProduct') as p:
                if f'{v.read().strip()}:{p.read().strip()}' == GRIPPER_CAMERA_USB_ID:
                    paths.append(os.path.join(by_path, link))
        except OSError:
            pass
    return paths


def _gripper_camera(name, config_file, namespace, resolution=''):
    """Supervisor that runs usb_cam for a gripper camera and restarts it on failure.

    Always started: when the camera is unplugged (now or later) the supervisor
    waits for it and restarts usb_cam after a crash, a stall or a replug.
    """
    with open(config_file) as f:
        device = yaml.safe_load(f)['/**']['ros__parameters']['video_device']
    actions = []
    if not os.path.exists(device):
        found = ', '.join(_gripper_camera_paths()) or 'none'
        actions.append(LogInfo(msg=f'WARNING: {name} camera not found at {device}; the '
                                   f'supervisor waits for it ({name}:=false hides this). '
                                   f'Gripper cameras plugged in now: {found} '
                                   f'(set video_device in {os.path.basename(config_file)}, or run '
                                   f'`ros2 run rebel_cameras gripper_camera_setup.py`)'))
    actions.append(ExecuteProcess(
        cmd=[os.path.join(get_package_prefix('rebel_cameras'), 'lib', 'rebel_cameras',
                          'gripper_camera_supervisor.py'),
             '--params-file', config_file,
             '--namespace', f'/{namespace}/gripper_camera',
             '--node-name', 'gripper_camera',
             '--usb-id', GRIPPER_CAMERA_USB_ID]
            + (['--resolution', resolution] if resolution else []),
        name=f'{name}_supervisor', output='screen',
        # After SIGINT the supervisor stops its usb_cam (up to 5 s) before exiting.
        sigterm_timeout='10', sigkill_timeout='5',
        # No launch respawn: Ctrl+C signals the whole process group, usb_cam
        # exits before launch starts shutting down, and launch respawns it
        # forever. The supervisor runs usb_cam in its own session instead.
    ))
    return actions


def _after_usb_reset(name, config_file, start, reset):
    """Start `start` after a USB port reset of the camera in config_file.

    Both Orbbecs (orbbec_camera 2.9.3) can hang after "Initialize device cost"
    with no frames when the driver is restarted without a USB reconnect: the
    305 on every restart, the 336 intermittently. A reset avoids it.
    """
    if not reset:
        return [start]
    with open(config_file) as f:
        serial = str(yaml.safe_load(f)['serial_number'])
    reset_process = ExecuteProcess(
        cmd=[os.path.join(get_package_prefix('rebel_cameras'), 'lib',
                          'rebel_cameras', 'usb_reset.py'), serial],
        name=f'{name}_usb_reset', output='screen')
    return [reset_process, RegisterEventHandler(OnProcessExit(
        target_action=reset_process,
        on_exit=lambda event, _: [start] if event.returncode == 0 else []))]


def _launch_setup(context):
    share = get_package_share_directory('rebel_cameras')

    def enabled(name):
        return LaunchConfiguration(name).perform(context).lower() in ('true', '1')

    actions = []
    gripper_resolution = LaunchConfiguration('gripper_resolution').perform(context).strip()
    if gripper_resolution and not re.fullmatch(r'[1-9]\d*[xX][1-9]\d*', gripper_resolution):
        raise ValueError(f'gripper_resolution must be WIDTHxHEIGHT (e.g. 1920x1080), '
                         f'got {gripper_resolution!r}')
    gripper_cameras = False
    for side in ('left', 'right'):
        if enabled(f'{side}_gripper'):
            gripper_cameras = True
            actions += _gripper_camera(
                f'{side}_gripper',
                os.path.join(share, 'config', f'{side}_gripper_camera.yaml'),
                f'arm_{side}', gripper_resolution)
    orbbec_delay = GRIPPER_SCAN_DELAY_S if gripper_cameras else 0.0

    # wrist 305s: 64 MB shared-memory transport, else most 1280x800 RGB-D frames
    # are lost on this PC (bench 2026-11-16); the scene camera is unchanged
    # the profile replaces the builtin transports, so ROS_LOCALHOST_ONLY=1 would be lost (the driver would
    # bind every interface and stay invisible to local-only subscribers): use the loopback-only copy then
    shm_profile = os.path.join(share, 'config', 'fastdds_large_images_localhost.xml'
                               if os.environ.get('ROS_LOCALHOST_ONLY') == '1'
                               else 'fastdds_large_images.xml')
    wrist_dds = shm_profile if enabled('wrist_shm') else None

    # scene 336 (1920x1080, 15 fps): with DDS defaults only 7.4 Hz colour and 5.3 Hz synced
    # colour+depth reached a local subscriber, with the same profile 15/15 Hz (test 2026-12-01,
    # box_seam_detector counters); re-test 2026-12-08: 7.8-11.4 vs 15.0 Hz, 3-frame capture wait median
    # 0.38 s (max 1.08 s) vs 0.22 s (max 0.26 s). Default since 2026-12-08 (operator)
    scene_dds = shm_profile if enabled('scene_shm') else None

    orbbec_fps = LaunchConfiguration('orbbec_fps').perform(context).strip()
    if orbbec_fps and not re.fullmatch(r'[1-9]\d*', orbbec_fps):
        raise ValueError(f'orbbec_fps must be a frame rate such as 30, got {orbbec_fps!r}')

    orbbecs = []
    if enabled('scene'):
        scene_config = os.path.join(share, 'config', 'scene_camera.yaml')
        orbbecs += _after_usb_reset(
            'scene', scene_config,
            _orbbec('gemini_330_series.launch.py', _config_with_fps(scene_config, orbbec_fps), dds_profile=scene_dds),
            enabled('reset_scene_usb'))

    if enabled('wrist'):
        wrist_config = os.path.join(share, 'config', 'wrist_camera.yaml')
        orbbecs += _after_usb_reset(
            'wrist', wrist_config,
            TimerAction(period=WRIST_START_DELAY_S, actions=[
                _orbbec('gemini_301_series.launch.py', _config_with_fps(wrist_config, orbbec_fps),
                        'arm_left', 'wrist_camera', wrist_dds)]),
            enabled('reset_wrist_usb'))

    if enabled('right_wrist'):
        right_wrist_config = os.path.join(share, 'config', 'right_wrist_camera.yaml')
        orbbecs += _after_usb_reset(
            'right_wrist', right_wrist_config,
            TimerAction(period=RIGHT_WRIST_START_DELAY_S, actions=[
                _orbbec('gemini_301_series.launch.py', _config_with_fps(right_wrist_config, orbbec_fps),
                        'arm_right', 'wrist_camera', wrist_dds)]),
            enabled('reset_wrist_usb'))

    if orbbecs and orbbec_delay:
        orbbecs = [TimerAction(period=orbbec_delay, actions=orbbecs)]
    return actions + orbbecs


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('scene', default_value='true',
                              description='Gemini 336 scene camera (/camera)'),
        DeclareLaunchArgument('wrist', default_value='false',
                              description='Gemini 305 on the left arm (/arm_left/wrist_camera)'),
        DeclareLaunchArgument('right_wrist', default_value='false',
                              description='Gemini 305 on the right arm (/arm_right/wrist_camera)'),
        DeclareLaunchArgument('left_gripper', default_value='true',
                              description='USB camera on the left gripper '
                                          '(/arm_left/gripper_camera); a supervisor waits for '
                                          'it when not plugged in and restarts it on failure'),
        DeclareLaunchArgument('right_gripper', default_value='true',
                              description='USB camera on the right gripper '
                                          '(/arm_right/gripper_camera); a supervisor waits for '
                                          'it when not plugged in and restarts it on failure'),
        DeclareLaunchArgument(
            'reset_scene_usb', default_value='true',
            description='USB-reset the Gemini 336 before starting it; restarts '
                        'without a reconnect can hang with no frames'),
        DeclareLaunchArgument(
            'reset_wrist_usb', default_value='true',
            description='USB-reset the Gemini 305s before starting them; without it a '
                        '305 only streams on the first start after being plugged in'),
        DeclareLaunchArgument(
            'gripper_resolution', default_value='',
            description='WIDTHxHEIGHT for both gripper cameras, overriding the YAMLs '
                        '(1280x720). 1920x1080 = full sensor: about 1.5x wider view, '
                        'still 30 fps, dark lens edge on the right (2026-11-26 test)'),
        DeclareLaunchArgument(
            'orbbec_fps', default_value='',
            description='colour and depth frame rate for all Gemini cameras, overriding '
                        'the YAMLs (15). 30 = all four cameras at ~29.7-29.9 Hz on the '
                        'USB 3 hub, no drops, ~30% of one core per Orbbec driver '
                        '(test 2026-12-09, with the gripper at 1920x1080)'),
        DeclareLaunchArgument(
            'wrist_shm', default_value='true',
            description='Fast DDS 64 MB shared-memory transport (+UDPv4) for the Gemini '
                        '305 drivers (config/fastdds_large_images.xml); without it most '
                        'wrist frames are lost on this PC. false = DDS defaults'),
        DeclareLaunchArgument(
            'scene_shm', default_value='true',
            description='the same shared-memory profile for the Gemini 336 scene camera; '
                        'with DDS defaults only ~8-11 of 15 colour and ~6-10 of 15 synced '
                        'RGB-D frames per second arrive (2026-12-01/08). false = DDS defaults'),
        OpaqueFunction(function=_launch_setup),
    ])
