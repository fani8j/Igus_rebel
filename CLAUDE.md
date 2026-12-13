# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A colcon workspace driving an igus ReBeL 6-DoF arm with an XEG-32 gripper and knife TCP over ROS 2 (Humble on Ubuntu 22.04 is the primary target; Jazzy also supported). The main application is **snapshot-relative carton cutting**: a perception snapshot of a taped carton is turned into MoveIt Task Constructor (MTC) plans for left/middle/right cuts (`cut_pattern`: `t_cut` (default), `t_cut_handoff`, `h`, `combined`, single-cut and debug patterns).

The robot controller is reached over CRI/TCP on port 3920 at `192.168.3.11` (wired LAN, default) or `192.168.50.133` (Wi-Fi); select it with the `rebel.launch.py` arg `robot_ip:=...` (ros2_control hardware parameter `robot_ip`).

## Build and test

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y --rosdistro humble   # first time
colcon build --symlink-install
colcon build --packages-select igus_rebel_moveit_config                 # typical iteration
source install/setup.bash

colcon test --packages-select <pkg> && colcon test-result --verbose
# single gtest (igus_rebel): build/igus_rebel/test_cri_status --gtest_filter='Suite.Name'
# single pytest (run from the package dir): cd src/compal_box_perception && python3 -m pytest -p no:anyio test/test_depth_utils.py -k name
```

Existing tests: `igus_rebel` (gtests `test_cri_status`, `test_cri_framing`, `test_rebel_safety`, and `test_rebel_driver`, which runs the real driver against a fake CRI server on loopback), `compal_box_perception` (pytest, run by `colcon test`), `tools/session_rag` (pytest). A user-local `anyio` in `~/.local` breaks the system pytest; the packages set `-p no:anyio` in their pytest config, pass it yourself when running pytest by hand. **`igus_rebel_moveit_config` has no tests** — `colcon test` on it reports 0 tests, which is not a pass signal for H-cut changes.

## Packages and how they fit

- `igus_rebel` — ros2_control `SystemInterface` plugin `Igus::Rebel` (CRI protocol: `Rebel.cpp`, `RebelSocket.cpp`, `CriMessages.cpp`, `CriFraming.cpp`; pure safety helpers in `RebelSafety.cpp`) plus `rebel.launch.py`, which starts robot_state_publisher + controllers. `hardware_protocol:=rebel|mock_hardware|gazebo|isaac_topic` selects real/mock/sim/Isaac; the default is `rebel`, so always pass it explicitly. Driver safety behaviour: sends `Override 100.0` after `MotionTypeJoint` on every (re)connect; `on_init` fails if no valid STATUS arrives within 5 s; jog clamped to +/-100 % and non-finite -> 0; zero jog if no `write()` for 50 ms; STATUS age tiers (`RebelSafety.hpp`): > 200 ms coast (re-send frozen jog), > 400 ms hold (jog zero, read OK), > 1000 ms or any unacknowledged reconnect -> `read()` returns ERROR and latches (recover with `set_hardware_component_state` inactive -> active, then cycle the controllers). Joint names come from the ros2_control tag (validated: 6 joints ending `joint1..6` in order), so prefixed dual-arm joints work; optional hardware params `node_name`, `digital_output_service`, `trajectory_controller_name` (defaults keep the single-arm names). JTC tolerances and gains are in `config/controller.yaml`.
- `igus_rebel_description` — URDF/xacro. `igus_rebel_xeg32_wrapper.urdf.xacro` defines `link6 -> igus_tool0 -> xeg32_tool_tip` (the kinematic TCP). `xeg32_tool_tip` has **no collision geometry**; planning success is not blade-clearance proof.
- `igus_rebel_moveit_config` — MoveIt config, SRDF, and the application nodes in `src/`:
  - `box_h_cut_executor.cpp` — the cutting planner/executor (MTC). Config: `config/box_h_cut_executor.yaml` (its header lists which parameters are read-only, planning or runtime).
  - `calibration_verification.cpp`, servo teleop (keyboard/gamepad).
  - `scripts/camera_pole_collision.py` — publishes the fixed external `camera_pole` collision box from camera TF; H-cut planning waits for it.
  - `launch/move_group.launch.py` — MoveIt + optional executors/teleop/RViz (flags `run_box_h_cut_executor`, `run_teleop` (default false), `run_gamepad`, `run_camera_pole`, `use_gui`).
- `compal_box_perception` (Python) — RGB-D carton/tape-seam detection, ArUco verification, table cloud filtering. `compal_box_msgs` holds its interfaces.
- `igus_rebel_msgs` — robot services (e.g. `SetCartesianIncrement`, digital outputs).
- `rebel_gripper_io` (Python) — SMC JXC61 gripper handshake over the driver's digital I/O (`<driver>/digital_io`, `set_digital_outputs`): services servo_on/home/move_step (step 0 = close/grip, 1 = open)/servo_off/reset_alarm/release_all, automatic alarm reset, init on start (servo on / home only if needed). Started by `rebel.launch.py` and `dual_table.launch.py` with `hardware_protocol:=rebel` (`run_gripper:=false` to skip). Commands in its README.
- `handeye_pose_replay` — calibration/utility tool. TCP pivot calibration is the "0. TCP" tab of the `rebel_dual_arm_calibration` UI (the Tkinter `rebel_tcp_gui` was removed 2026-11-10).
- `knife_camera` — Logitech C930e knife-view webcam: `usb_cam` launch publishing `/knife_camera/image_raw` with a fixed manual focus set via v4l2-ctl (`config/knife_camera_controls.yaml`; usb_cam's own focus params use pre-kernel-6 control names and silently fail). Launched on its own, not from `move_group.launch.py` or `rebel_cameras` (removed from `cameras.launch.py` 2026-10-20).
- `rebel_cameras` — one launch for all cell cameras: `ros2 launch rebel_cameras cameras.launch.py` (args `scene`/`wrist`/`right_wrist`/`left_gripper`/`right_gripper`, `reset_scene_usb`, `reset_wrist_usb`; the wrist 305s default to off since 2026-10-26, enable with `wrist:=true right_wrist:=true`). Topics: `/camera` (Gemini 336, `config/scene_camera.yaml`, `camera_name: camera` — perception, hand-eye TF and camera pole depend on it); per arm `/arm_left|arm_right/wrist_camera` (Gemini 305s, `config/wrist_camera.yaml` / `right_wrist_camera.yaml`; TF frames keep the config `camera_name` prefixes `wrist_camera_*` / `right_wrist_camera_*`) and `/arm_left|arm_right/gripper_camera/image_raw/compressed` (identical USB cameras with no serial, picked by USB port in `config/*_gripper_camera.yaml`: by-path `usb-0:1.3` right, `usb-0:1.2` left as of 2026-12-10 (new USB 3 hub; assigned by elimination, not cover-checked); moving the hub or swapping cables changes them, and the launch warning lists where the gripper cameras are; to reassign them, stop the launch and run `ros2 run rebel_cameras gripper_camera_setup.py` (cover test, writes the YAMLs); by-path names have no bus number, so the supervisor checks the USB id 05a3:9230 to avoid opening a Gemini 305 on the same hub port). Each gripper camera runs under `scripts/gripper_camera_supervisor.py`, which waits for the device and restarts usb_cam after a crash, an unplug/replug or a camera_info stall (> 5 s); usb_cam runs in its own session so Ctrl+C never triggers a restart (don't use launch `respawn` on it). The supervisor also sets the YAML's `power_line_frequency` (60 Hz: Taiwan mains; the camera's 50 Hz default flickers) with v4l2-ctl before every usb_cam start, since usb_cam has no such parameter and the camera resets it on replug. Launch arg `gripper_resolution:=1920x1080` (default empty = the YAMLs' 1280x720) switches both gripper cameras to the full sensor: about 1.5x wider view, still 30 fps, dark lens edge on the right; 1280x720 is a centre crop and the 4:3 modes are not wider (test 2026-11-26). Launch arg `orbbec_fps:=30` (default empty = the YAMLs' 15) runs all three Gemini cameras' colour and depth at 30 fps; the orbbec launch files let the config file override their fps arguments, so the launch hands the driver a copy of each config (`/tmp/rebel_cameras_<pid>_<fps>fps_*.yaml`) with only the fps changed. Measured 2026-12-09 on the USB 3 hub: 29.3-29.9 Hz on every topic, no USB errors, ~30% of one core per Orbbec driver; a 4-core niced job on the PC at the same time pulled them down to 19-25 Hz with 0.2-0.7 s delay, so 30 fps has less headroom than 15. Orbbec driver restarts without a USB reconnect can hang with no frames (the 305 always, the 336 intermittently), so the launch USB-resets both first (`scripts/usb_reset.py`, no sudo via the orbbec udev rule). Sync is software only (host-clock stamps + ApproximateTimeSynchronizer); check with `ros2 run rebel_cameras camera_sync_check.py`. The wrist 305 drivers run with a Fast DDS 64 MB shared-memory profile (`config/fastdds_large_images.xml`, launch arg `wrist_shm`, default true since 2026-11-17); with DDS defaults most 1280x800 RGB-D frames are lost on this PC. The scene 336 uses the same profile (`scene_shm`, default true since 2026-12-08; DDS defaults gave 8-11 of 15 fps). With `ROS_LOCALHOST_ONLY=1` the launch picks `config/fastdds_large_images_localhost.xml` (loopback-only UDP), since the profile replaces the builtin transports and would otherwise drop localhost-only.
- `tools/vla_hub` (not a colcon package) — local web UI for the VLA work: datasets, models with offline stats, inference runs, robot replay of a dataset episode or a past run. Start with `tools/vla_hub/run_vla_hub.sh` (port 8097, token URL); reads the external drive read-only, writes only `<drive>/vla_hub` (one exception: the Models page's "Add a model" unpacks a model archive from `~/Downloads` into a NEW folder `<drive>/groot/checkpoints/<id>` and writes its run settings to the store, `vla_hub/model_import.py`; and, only by a click on a model's Run page, a copy of one GR00T step in a `local_model_copies` location of `config/vla_hub.yaml` on an internal SSD, `vla_hub/local_copy.py`, used for loading while the drive files are unchanged). The access token is kept in `~/.cache/vla_hub/token`, so the URL survives restarts (`--new-token` changes it). Localhost only unless started with `--lan wlo1` (opt-in since 2026-11-18: also the Wi-Fi address, clients of that subnet only, URL in `~/.cache/vla_hub/url_lan`, plain HTTP; never `--lan enp4s0`, the wired robot network). Robot replay is mock-only: `config/targets.yaml` has `real` with `allow_motion: false`, and the loader refuses to enable it. Since 2026-11-18 (operator) the Robot page can start / stop the REAL driver launch (`stack_launch` of `real`) as systemd user unit `vla-real-stack` (`vla_hub/robot/real_stack.py`; refused while any real ros2_control_node runs; a hub restart does not stop it). The dataset page is the hub of the flow (models trained on it as cards, per-model statistics); a model's inference server is loaded from the page (`vla_hub/model_server.py`; it stops a server it did not start only by the explicit, confirmed "Stop this server" / "Switch to this model" click) and can be run on the MOCK target only (observe / execute, `vla_hub/robot/policy_job.py`). GR00T checkpoints come in two kinds (`variant: joint | eef`); one client serves both (`tools/groot_inference/groot_ros_rollout.py`, shared by the terminal tool and the hub; EEF configs `rollout_config_right_mocap_eef_*.yaml`; the model's EEF output is a cross-check, never executed; optional `model.goal_onehot` for checkpoints that take the target flap as a one-hot state input). Since 2026-11-15 the Robot page can also start the colleague's tested terminal script (`gr00t_real_infer.py` on the drive, unchanged, hash-checked together with every file it imports; named script versions per model in `config/script_runs.yaml`, `vla_hub/robot/script_run.py`) on the mock OR the real target (target key `allow_script_runs`); none of the hub's replay guards are in that path. Tests: `cd tools/vla_hub && python3 -m pytest -p no:anyio -p no:cacheprovider test`.
- `third_party/usb_cam` — usb_cam 0.8.1 vendored with the upstream timestamp fix (see its `VENDORED.md`); the apt 0.8.1 stamps images 0-1 s early. It overlays the apt package; don't replace it with upstream `main` (15 Hz regression).

The H-cut executor reads an external canonical snapshot (`external_snapshot_file`, set in the YAML to `/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json`, produced by a separate vision repo) and rejects stale snapshots.

## H-cut executor model

Read `src/igus_rebel_moveit_config/CONTEXT.md` (domain vocabulary) and `XEG32_MOVEIT_CHANGES.md` before editing. Key invariants:

- **Plan-only by default.** `~/plan_h_cut` (std_srvs/Trigger) plans, publishes to RViz and retains a plan; nothing moves until `~/execute_planned_h_cut`, which requires `execution_enabled=true` (plus `debug_motion_execution_enabled=true` for staged cut-debug sessions). Both default `false`; the execute response means "dispatch accepted", not "completed".
- Cartesian contact strokes use `min_fraction=1.0`; partial paths are never accepted. Free-space transits go through `NearestBranchTransitPlanner` (pose goal -> nearest exact-pose collision-free IK branch; one `planning_timeout_s` budget; one retry of the original pose goal) around a MultiPlanner (joint interpolation, then the pipeline planner) with separate `transit_*_scaling`.
- Scalings are fractions of `joint_limits.yaml` (0.785 rad/s, 5.24 rad/s²): contact 0.1376/0.0763, transit 0.20/0.0763 (accelerations capped at 0.4 rad/s² since 2026-10-31 because the real arm speeds up at ~0.55 rad/s²; the opt-in `speed_profile:=fast` raises velocities only). They and other geometry/frame parameters are read-only (`param set` fails; edit the YAML and restart). Planning parameters are rejected with "busy" while a service call or execution runs and while a cut-debug session is active.
- `debug_allow_stale_snapshot=true` is plan-only: every execute of a plan or session loaded with it is refused. `external_snapshot_max_age_s` is 240 s in the YAML (cap 600 s).
- `validateFreeSpaceTransitWrist()` rejects any plan whose free-space transit accumulates more than pi rad of joint6 travel, and fails closed if the examined transits do not match the recorded transit stages. It is a safety gate — do not remove or loosen it to make a plan pass.
- Staged cut-debug sessions: `start_planned -> start_executed -> start_saved`; only the start is planned/executed, the endpoint is reached by teleop and the second save completes the record. No save retains a plan.
- Taught per-cut corrections (`cut_debug_*_correction_file`, `box_h_cut_correction/v1` records) are cut-local and re-mapped onto the newly detected cut basis; applying them is opt-in (`cut_debug_correction_enabled`) and fails closed on any mismatch (records must contain `planning_frame` and `tool_link` matching the active values).
- Carton (`detected_carton`) and `camera_pole` collision objects are required; the scoped tool/carton contact allowance applies only during cut strokes.

## Running in mock (isolated)

Always use an unused `ROS_DOMAIN_ID` with `ROS_LOCALHOST_ONLY=1` so nothing reaches the physical robot's domain:

```bash
export ROS_DOMAIN_ID=165 ROS_LOCALHOST_ONLY=1
ros2 launch igus_rebel rebel.launch.py hardware_protocol:=mock_hardware
ros2 launch igus_rebel_moveit_config move_group.launch.py \
  hardware_protocol:=mock_hardware use_gui:=true run_teleop:=false \
  run_box_h_cut_executor:=true
ros2 control list_hardware_components   # confirm mock_components/GenericSystem before any execute
ros2 service call /box_h_cut_executor/plan_h_cut std_srvs/srv/Trigger '{}'
```

The camera TF (`base_link -> camera_link -> camera_color_optical_frame`) must exist for the pole; in mock it is supplied by static publishers (see `HANDOFF.md`). Historical snapshots can be replayed in mock only by copying them with a refreshed `acquisition_stamp_ns`; never use a re-stamped snapshot to justify physical motion. Mock evidence goes under `scan_results/<topic>_<date>/`.

## Working rules

- Never dispatch motion on the physical robot without explicit operator approval in the current conversation.
- `HANDOFF.md` holds the current work state and open questions; keep it accurate when finishing a work session.
- `python3 tools/session_rag/session_rag.py query "<question>" --format prompt` searches source (chunked by function) and prior omp/Claude/Orca-worktree sessions; filter with `--kind source|docs|session` and `--since YYYY-MM-DD`. Run `refresh` first (incremental, ~1 s). Session evidence can be stale, so verify against current code. See `tools/session_rag/README.md`.
- C++ navigation: `.clangd` (local, git-excluded) points clangd at `~/.cache/igus_clangd/compile_commands.json` (configure-only CMake output); re-run the configure if packages or include paths change.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
