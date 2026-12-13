# dual_cut_bringup: operator guide for the dual-arm cutting cell

This package starts the whole dual-arm stack with one command and gives you one tool to check it and recover
it after a fault. It never enables motion by itself: the coordinator comes up with `execution_enabled` and both
phase enables **false**, and you switch them on deliberately (last section).

Cameras are **not** part of this launch. Start them separately, as today
(`ros2 launch rebel_cameras cameras.launch.py`).

## What runs

| Part | Started by `dual_cut_system.launch.py` | Notes |
|---|---|---|
| Dual driver | `rebel_dual_table_description dual_table.launch.py` | one `controller_manager`, hardware `arm_left_hw` / `arm_right_hw` in fault group `dual_arm_table`, `joint_state_broadcaster`, `arm_left_trajectory_controller`, `arm_right_trajectory_controller`, TF `world -> camera_link` |
| Dual move_group | `rebel_dual_table_moveit_config move_group.launch.py` (+ camera pole, RViz if `use_rviz:=true`) | scene of the whole cell; the coordinator reads its robot model |
| Per-arm planners | `both_arms_planning.launch.py` | plan-only `move_group` + `box_h_cut_executor` + camera pole + table + joint-state relay in `/arm_left` and `/arm_right`; they never execute |
| Coordinator | `dual_cut_coordinator coordinator.launch.py` | `/dual_cut_coordinator/{plan,execute,stop,rearm}`, topic `/dual_cut_coordinator/status` |

Start order and delays: driver at 0 s, dual move_group at 2 s, per-arm planners at 4 s, coordinator at 10 s
(`move_group_delay`, `planning_delay`, `coordinator_delay`).

## Start-up

`hardware_protocol` has **no default**. The single-arm `rebel.launch.py` defaults to the real robot; this launch
refuses to guess and aborts when you leave the argument out.

### Mock (no robot)

```bash
export ROS_DOMAIN_ID=<unused, NOT 11> ROS_LOCALHOST_ONLY=1
ros2 launch dual_cut_bringup dual_cut_system.launch.py hardware_protocol:=mock_hardware
```

The launch refuses mock mode on domain 11 (the real robot's domain) and without `ROS_LOCALHOST_ONLY=1`.
Controllers start **active** (`activate_controllers:=auto`).

### Real arms (only with operator approval in the current session)

Terminal 1 (the real cell's ROS domain is 11; the operator chooses the environment):

```bash
ros2 launch dual_cut_bringup dual_cut_system.launch.py hardware_protocol:=rebel \
    left_robot_ip:=192.168.3.11 right_robot_ip:=192.168.3.12
```

(The two addresses default to the ones in `dual_table.launch.py`; the launch refuses identical addresses.) The
launch prints an operator checklist. The trajectory controllers stay **inactive**:

0. Since 2026-11-30 (operator) the launch does step 1 itself: with `activate_controllers:=auto` (default) it runs the
   same checked `dual_arm_recover.py activate` after `auto_activate_delay` (15 s), retrying every 5 s up to 12 times
   while the stack starts; the log shows `auto-activate: OK` (then a `status`) or `auto-activate: FAILED ...`.
   `activate_controllers:=false` keeps the old manual step.
1. Terminal 2, activate the controllers (no identity check: the arm/IP assignment is fixed in the controller
   firmware, operator decision 2026-11-15):
   ```bash
   ros2 run dual_cut_bringup dual_arm_recover.py activate
   ```
   It refuses unless both hardware components are ACTIVE with enabled drives and both arms are standing still,
   prints both arms' joint positions (log only) and activates without asking anything. `--yes` is accepted and
   ignored (it prints that it is no longer needed), so old command lines still work.
2. Check: `ros2 run dual_cut_bringup dual_arm_recover.py status` (exit code 0 means healthy).
3. Cameras in their own terminal, then perception as today.

`activate_controllers:=true` skips step 1 (the `activate` command and its stillness check). Do not use it on real hardware.

`left_robot_ip` / `right_robot_ip` may be omitted: the driver then uses its own defaults (192.168.3.11 / 192.168.3.12;
the checklist prints them). Equal addresses are refused. `allow_move_group_execution` (default `false`): the dual
`/move_group` is plan-only, so the RViz MotionPlanning "Plan & Execute" button and `/execute_trajectory` cannot move the
arms around the coordinator's checks (planning, `/compute_ik`, `/check_state_validity` and the scene still work; only
the coordinator, which sends its own checked `FollowJointTrajectory` goals, moves the arms). `true` restores MoveIt
execution on the trajectory controllers (not for cutting sessions).

Other arguments: `calibration_file` (passed to the driver **and** the dual move_group), `use_rviz`,
`run_camera_pole`, `executor_config`, `executor_overrides_left|right`, `coordinator_config` (a file that sets
any execution enable to true is refused), `blade_collision` (default `false`; `true`: the per-arm planner models carry the
`knife_c_blade` collision box (the dual model's blade box, same definition) plus its SRDF disable pair, and the executor
gets `carton_contact_links [xeg32_tool_tip, knife_c_blade]`, so the blade is checked against the carton in every
free-space transit and may touch it only while a cut stage's scoped allowance is installed; needs an executor build
that knows `carton_contact_links`, otherwise every cut plan fails on blade/carton contact).

## Automatic cut recording (`record_cut_video`, `cut_recorder_backend`)

The launch starts a **read-only** recorder next to the coordinator (it only subscribes). `record_cut_video`: `true` (default) =
real hardware (`rebel`) only, `always` = also with `mock_hardware` (tests), `false` = off.

| `cut_recorder_backend` | what runs | output |
| --- | --- | --- |
| `raw` (default) | robot_remote's `recording/record_raw_cut.py --trigger dual-cut`: **one rosbag2 (sqlite3) per `~/execute`** (all phases) with the cameras as published (full-resolution JPEG, no decode / resize), `/joint_states`, both controller states, coordinator status / exec_report / plan_report, `/tf`, `/tf_static`, the side-cut overlays and measurements; 2 s pre-roll and post-roll. Finished, stopped and aborted runs are all **kept** and marked in `clip.json` | `<cut_video_dir>/<YYYYmmdd_HHMMSS>/` (`clip.json`, snapshot copy, `bag/`) = the folder side_cut_vision's probe looks for (its files land in it), plus `<cut_video_dir>/index.jsonl` (one line per episode). Empty `cut_video_dir` = the external drive's `igus_nvidia/cut_videos` if mounted (the recorder warns loudly if not) |
| `video` | the old passive `tools/cut_recorder/cut_recorder.py` (mp4 per camera, `clip.json`, snapshot copy) | `cut_video_dir` (same default) |

A missing `~/robot_remote` (`robot_remote_dir`) or a `python3` that cannot import `rosbag2_py` is not an error: the launch prints a
`LogInfo` and starts the `video` backend. Arguments: `cut_video_cameras` (empty = all; the keys `head,knife,wrist_left_knife,
wrist_right_knife,wrist_left_gripper,wrist_right_gripper,left_vision,right_vision` or the old names `scene,wrist,right_wrist,...`, which
are mapped for either backend; a camera that is not publishing is simply absent from the bag and listed in `clip.json`),
`cut_video_dir`, `camera_domain_id` (the cameras are read in a second rclpy context in that domain and written into the same bag; `auto` =
11 with `rebel`, the stack's own domain in mock). Ctrl-C of the launch closes an open bag within seconds (outcome `shutdown`, kept,
`clip.json` `recording: false`). Details: robot_remote `README.md` "Record cutting runs".

## Topics and services: single arm vs dual cell

| | Single arm (`rebel.launch.py` + `move_group.launch.py`) | Dual cell |
|---|---|---|
| Joint states | `/joint_states` (`joint1..6`) | `/joint_states` (`arm_left_joint1..6`, `arm_right_joint1..6`); per-arm copies with unprefixed names `/arm_left/joint_states`, `/arm_right/joint_states` |
| Trajectory controller | `rebel_arm_trajectory_controller` | `arm_left_trajectory_controller`, `arm_right_trajectory_controller` |
| Hardware component | one | `arm_left_hw`, `arm_right_hw` (fault group `dual_arm_table`) |
| Driver service | `/igus_rebel/reset_and_enable` | `/igus_rebel_left/reset_and_enable`, `/igus_rebel_right/reset_and_enable` |
| Controller manager | `/controller_manager` | `/controller_manager` (the only one) |
| MoveIt | `/move_group` (single-arm model) | `/move_group` (dual model, scene and RViz only); `/arm_left/move_group`, `/arm_right/move_group` (single-arm model, plan only) |
| Cut planner | `/box_h_cut_executor/plan_h_cut`, `.../execute_planned_h_cut` | `/arm_left/box_h_cut_executor/...`, `/arm_right/box_h_cut_executor/...` (plan, export; never execute) |
| Plan + execute | the executor | `/dual_cut_coordinator/plan`, `/dual_cut_coordinator/execute` (std_srvs/Trigger) |
| Emergency stop of a plan | cancel the goal / `execution_enabled` off | `/dual_cut_coordinator/stop` (latches), `/dual_cut_coordinator/rearm` |
| Status | executor log | `/dual_cut_coordinator/status` (`dual_cut_msgs/CoordinatorStatus`) |
| Camera pole | one object in `/move_group` | in `/move_group` and in both per-arm scenes |
| Table | none | link `table` of the dual URDF (dual scene); collision object `table` in both per-arm scenes (`table_in_arm_scene`, see below) |

A latched driver fault has no topic or service: see below.

## The table in the per-arm scenes

The dual URDF has the table as a link (`table`, 650 x 650 x 40 mm, top at world z -0.001), so the coordinator's final
world check refuses any plan whose arm touches it. A per-arm planner used to know only the carton and the camera pole
and could plan straight into it (e.g. the right holder at the table edge on the approach to the right face).
`table_collision.py` (one node per arm, `table_in_arm_scene`, default **true**; pass-through in `dual_cut_system`,
`dual_cut_full_mock`, `both_arms_planning`) applies the table as collision object `table` through that arm's
`apply_planning_scene` (checked every 5 s and after a move_group restart; only what is missing is applied):

- same geometry as the xacro: size/thickness/setback = `table_size`/`table_thickness`/`table_base_setback` (defaults equal
  the xacro defaults, pinned by a test), centre `(setback - size/2, arm_right_base.y / 2, -0.001 - thickness/2)` in
  `world`, y from the SAME `calibration_file` as the dual driver;
- published in the arm's planning frame `base_link`: identity for the left arm, `T(world->arm_right_base)^-1 *
  T(world->table)` for the right arm (a unit test compares both with the xacro-processed dual URDF);
- padding `table_padding_m`, default **10 mm** (2026-10-22; 5 mm left 4 plans at 5.4-6.9 mm, 10 mm kept all of them at >= 10.5 mm, scan_results/table_margin_20261022/compare_p10.md): with 0 the planners found poses 0.4-3 mm from the table (6 of the
  newly planned detections), inside the calibration and tracking error. Only the arm's own `base_link` would collide with
  a padded table (it sits 0.7 mm (left) / 3.5 mm (right) above the table by design; the dual SRDF has the same adjacency
  exception), so `table_collision.py` writes the ACM entry `table x base_link = allowed` into move_group's scene (it reads
  the full matrix with `get_planning_scene` and sends it back whole; the object is never re-added while it is present).
  Every other link keeps the margin: motor1/link1/motor2 are 100-205 mm from the table at every joint state, so they need
  no exemption, and everything from link2 on (forearm, wrist, holder, blade, handpiece, wrist camera) can approach the
  table. The executor's probe scenes copy the object AND its ACM entries against robot links from move_group's scene
  (never anything about the carton, whose scoped contact allowance is untouched);
- the coordinator's world check has the matching gate `table_min_clearance_m` (default 0.010, `coordinator.yaml`): any
  sample where a non-exempt link of the checked arm is closer than that to the table link (exact FCL distance) refuses the
  plan, with the link and the distance in the message and in the report (`table_min_m`, `table_min_link`);
- `base_link` vs the table is the only exemption, in the per-arm scene and in the gate; the home state of both arms is valid
  with the 10 mm table (`check_state_validity`, whole robot).

`table_in_arm_scene:=false` restores the previous stack. A `--symlink-install` tree whose install lacks
`table_collision.py` (package not rebuilt) logs a WARNING per arm and starts without the table instead of aborting.
The executor's orientation-search probe scenes (adaptive/parallel/varying left orientation) are throwaway scenes; they
copy every world object of move_group's scene (the table, camera_head) and the objects' ACM exemptions
(`probe_scene_include_world_objects`, default true), so the search and the MTC tasks (which start from move_group's
scene) judge a pose the same way.

## The right arm: snapshot frame, relabel, half seam

Perception writes the snapshot in the **left** base frame (`frame_id` `base_link`, = `world`). The right arm's
planner is the same `box_h_cut_executor` binary, configured by `config/arm_right_executor_overrides.yaml`:

| Parameter (read-only) | Right arm | Meaning |
|---|---|---|
| `snapshot_frame_mode` | `fixed_transform` | the 11 snapshot points and the normal are expressed in the right executor's own `base_link` (`p = B^-1 p_snapshot`) before anything is validated or planned; `frame_id` must equal `snapshot_frame_id` |
| `snapshot_planning_base_xyz/rpy` | read by `per_arm_planning.launch.py` from `arm_right_base` of the `calibration_file` (the SAME file as the dual driver and dual move_group; `dual_cut_system.launch.py` passes it through) and given as node parameters AFTER the overrides file. The overrides file should not carry them; if it does and they differ the launch logs a WARNING and the YAML still wins | pose of the right base in `world` (URDF fixed-axis rpy); also exported with every plan so the coordinator can check it against the dual URDF (1e-6) |
| `snapshot_relabel` | `rotate_180` | swaps back_left/front_right, back_right/front_left, seam_start/seam_end (and the four side midpoints), keeps the seam centre and the normal: a 180 degree rotation about the carton normal, so handedness and the midpoint formulas are kept (a mirror is detected and refused). The carton's **right** face becomes the executor's "left" cut, so `left_only` plans the right face with every left-arm feature |
| `plan_export_only` | `true` | **required** for the two settings above. Only `plan_h_cut`, `plan_h_cut_from_state`, `get_planned_solution`, `clear_plan` and the diagnostics are advertised; no execute, side-tape, staged, T-cut or cut-debug service. Taught corrections, the side-tape seed and pattern `h` with a joint-space approach are refused |

Planning parameters, set per phase by the coordinator (or by hand for a test):

- `cut_pattern left_only` on the right arm = the carton's right face (front -> back).
- Top half: `cut_pattern middle_only`, `middle_seam_stop center`, `middle_seam_center_overlap_m 0.0075`. The stroke
  ends at the seam centre plus the overlap; the shortening loop is off in this mode (the half plans or the plan
  fails). On the left arm the same three parameters give seam_start (left end) -> centre + overlap; on the right arm
  (relabelled) the half runs from the right end to centre + overlap. Other patterns and the staged/side-tape/cut-debug
  paths refuse `middle_seam_stop center`.

Planning from the measured joint state of the dual cell, and reading the plan back:

```bash
ros2 service call /arm_right/box_h_cut_executor/plan_h_cut_from_state dual_cut_msgs/srv/PlanFromState \
    "{start_state: {name: [joint1, joint2, joint3, joint4, joint5, joint6], position: [0,0,0,0,0,0]}}"
ros2 service call /arm_right/box_h_cut_executor/get_planned_solution dual_cut_msgs/srv/GetPlannedSolution '{}'
```

A plan made from an explicit start state is retained like any other but can **never** be executed
(`execute_planned_h_cut` refuses it); `get_planned_solution` is read-only. Whether the right arm can reach the
relabelled right face with the left arm's tilt settings is **not** guaranteed: a failing plan names the failing
stage; tune only after a reach sweep. Mock result (2026-10-15, `scan_results/dual_cut_p3_regression_20261015/runs/right*`):
the top half plans on both captures (0.7 s; tool tip within 0.01 mm of the world seam line, right end -> centre - overlap);
the right face plans with the nominal cut (`left_cut_extend_to_corners` false, or fixed `left_parallel`) on both captures,
and with the as-configured extended varying cut on 07:49 (77 s, close to the 90 s search timeout) but **not** on 09:20
(every varying profile moves joint3 more than the 1.0 rad aggregate limit; the search times out at 90 s).

## When something faults

The two driver instances are one fault group. If one arm faults (joint error bits, kinematics error, lost
STATUS, e-stop), the driver stops **and latches both** arms: jog is zero, `read()` returns an error, and both
hardware components leave the ACTIVE state. The controllers may stay "active" in `list_controllers`; do not
trust that.

1. Make the cell safe (pendant, e-stop as needed). Find out why it faulted before recovering.
2. `ros2 run dual_cut_bringup dual_arm_recover.py status` shows each hardware component state, controller
   states, fault lines found in `/rosout`, whether the arms stand still, and the coordinator status.
3. Recover:
   ```bash
   ros2 run dual_cut_bringup dual_arm_recover.py recover --root auto     # or --root left | --root right
   ```
   - The driver exposes no "root cause" topic or service. The root-cause arm is only named in the driver's log
     lines (`Fault group ...: component 'arm_left_hw' faulted`, `... stopped because fault-group member
     'arm_left_hw' faulted`). `--root auto` reads `/rosout` (the middleware keeps only about 10 s of it) and
     an optional `--log-file FILE` (the launch log under `~/.ros/log/<run>/` or a saved `journalctl` output).
   - If both arms need recovery and the root cannot be found, `recover` refuses and asks for `--root`: give the
     arm that faulted **first**. Naming the wrong one is caught by the driver, which refuses to activate the
     peer while the root cause is unrecovered.
   - `--dry-run` prints the steps without changing anything.
   - Recovery has two phases. **Phase 1, hardware** (no trajectory controller is activated): for each arm that is
     not ACTIVE, **root first, then the other**: deactivate its trajectory controller (if active) ->
     `reset_and_enable` (best effort) -> `set_hardware_component_state` inactive -> active -> **ensure the drives are
     enabled** -> (root arm only) **wait until the driver reports its root-cause fault cleared**. **Phase 2:**
     every recovered arm stands still, both arms' joint positions are printed (log only, no prompt), then the
     controllers are activated. Every step is verified and the first failure stops the command with a message.
   - **Drives enabled.** After an e-stop the Enable sent by the lifecycle activation can be lost (the motor supply
     returns a fraction of a second later; the driver then warns "Robot drives disabled" every 10 s). So after
     each activation `recover` calls `/igus_rebel_<arm>/reset_and_enable` and repeats it for up to 5 s. Its reply is
     the signal: the driver waits up to 3 s inside the call for `Motor not enabled` to clear and answers success
     only when STATUS says enabled (independent of /rosout timing). If the drives do not enable (e-stop still
     pressed, supply off), `recover` fails with a message and activates nothing.
   - **Root cleared.** The only observable is the /rosout line "... is enabled with clean STATUS again; its
     root-cause fault is cleared" (500 ms of continuous enabled, clean STATUS). `recover` remembers the /rosout
     position before re-activating the root so the line is not missed, waits up to 4 s for it, and only then
     touches the peer (which it retries for up to 6 s). Not cleared in time: clear failure, peer untouched, no
     controller activated (if the named root was wrong, re-run with the other `--root`).
   - **Hardware ACTIVE but drives disabled** (e.g. a root arm whose Enable was lost earlier, which keeps its peer
     latched): `status` reports "hardware ACTIVE but drives DISABLED -> run recover" (from the driver's 10 s
     throttled warning; advisory) and exits 1. `recover` treats such an arm as needing only the enable step
     (controller deactivated first, no lifecycle cycle). If the log line has expired and the other arm is latched,
     name the active arm with `--root right|left` and it is re-enabled too.
   - `reset_and_enable` is **refused by the driver while the error is latched**. `recover` treats that reply as
     expected for the pre-activation attempt and moves on, because the lifecycle re-activation re-sends the same
     start-up sequence.
   - A controller is never activated unless the hardware of all recovered arms is active with drives confirmed
     enabled, and each arm's joint states are fresh and it stood still for 0.8 s (less than 5 mrad of travel,
     below 0.03 rad/s).
   - There is no typed confirmation, in mock or on real hardware. `--yes` is accepted and ignored.
4. `recover` **never rearms the coordinator.** Check `status`, then rearm on purpose:
   ```bash
   ros2 service call /dual_cut_coordinator/rearm std_srvs/srv/Trigger '{}'
   ```
   The coordinator clears its retained plan on rearm, so plan again.
5. If `recover` fails at activation with "Refusing to activate ... STATUS is still stale", fix the robot/CRI
   connection and run it again. A component in `FINALIZED` cannot be recovered: relaunch the stack.

## Enabling execution (deliberate, per session)

Nothing here moves a robot until all of these are true. The enables are runtime parameters, false at launch:

```bash
ros2 param set /dual_cut_coordinator execution_enabled true
ros2 param set /dual_cut_coordinator execute_phase_a_enabled true     # and/or execute_phase_b_enabled
ros2 service call /dual_cut_coordinator/plan std_srvs/srv/Trigger '{}'
ros2 service call /dual_cut_coordinator/execute std_srvs/srv/Trigger '{}'
```

Do this on real hardware only with explicit operator approval, after the controllers are activated, a fresh snapshot and
a plan you have looked at in RViz. Set the enables back to false afterwards.

## Debug stop (test before cutting)

`debug_stop_at` (coordinator runtime parameter, string, default `none` = today's behaviour) runs only the first part of phase A and
stops, so a new cut can be checked in the cell before any contact stroke. It cannot be changed while executing.

| value | each arm runs | stops |
|---|---|---|
| `approach` | its segments up to and including the last free-space `TRANSIT` before the first contact segment (`ENTRY` / `CUT` / `FINISH` / `LIFT` or contact allowed) | at the approach / hover pose |
| `cut_start` | every segment before its first `CUT` stroke (approach transit(s), dwell / align, the `ENTRY` stage) | at the cut start, blade not moved along the cut |

Each arm stops at its own point. Phase B is never run (ignored even when enabled; the response says so). `debug_stop_at` must have the
same value at `plan` and at `execute` (none included), otherwise `execute` is refused. If either arm has no matching stage, the prefix
contains a FINISH / LIFT (or, for `approach`, anything contact-capable), a prefix end is not at rest, a side probe or
`cri_transit_enabled` is in play, the prefixes (or their return) are not safe with both arms moving at once, or the validation below fails, `execute` is **refused and nothing moves**. The coordinator does not
control the knife. **`cut_start` executes the contact-capable ENTRY stage (the blade is driven into the carton edge area): with the knife
off the collision risk of that stage is the same as in a real cut, so watch it like one.**

At `plan` time the coordinator builds the exact controller goals of the debug stop (per arm the prefix segments concatenated exactly as for a
normal execute, and the return = the exact time reverse of that concatenated goal), validates those very trajectories with the existing
time-independent all-pairs checks (world + cross-arm, also for sequence plans; no timing is part of the proof) and sends those stored goals
without rebuilding them. This is not a proof of the controller's own motion: the controller's start-up interpolation and tracking error are
outside the validation (the monitor and STOP stay active). Both prefix ends and the goal start must be at rest (zero velocity and
acceleration), otherwise the debug stop is refused. The environment (carton, pole, arms) is assumed unchanged between plan and execute.

```bash
ros2 param set /dual_cut_coordinator debug_stop_at cut_start          # or approach
ros2 service call /dual_cut_coordinator/plan std_srvs/srv/Trigger '{}'
ros2 param set /dual_cut_coordinator execution_enabled true
ros2 param set /dual_cut_coordinator execute_phase_a_enabled true
ros2 service call /dual_cut_coordinator/execute std_srvs/srv/Trigger '{}'    # response lists the prefix; moves to the stop point
# inspect: ros2 topic echo /dual_cut_coordinator/exec_report (plan_variant "debug_stop:cut_start(...)"), RViz, the camera
ros2 service call /dual_cut_coordinator/debug_return std_srvs/srv/Trigger '{}'   # both arms back to where they started
ros2 param set /dual_cut_coordinator debug_stop_at none               # normal operation again
```

STOP: a STOP request is recorded first (lock-free) and from then on no further goal is sent. A goal that was already on its way is cancelled
by the stop worker as soon as its acceptance is seen, so there is a short latency during which the controller may already move; the JTC holds
on cancel. Do not rely on STOP landing exactly between two goals.

Start state of debug executions: the barrier start-state error must be <= `debug_start_tolerance_rad` (runtime, default 0.003 rad, > 0 and
<= `barrier_start_tolerance_rad`) for the outbound goals and the return, otherwise `execute` / `debug_return` does not start. The controller
interpolates from the measured state to the first trajectory point over the start delay (`start_delay_s`, 0.25 s); that residual (<= 0.003 rad
here) is not part of the validation, exactly as for normal executions (which allow `barrier_start_tolerance_rad`).

After a debug stop the plan is consumed: `execute` is refused ("debug stop already ran part of this plan") and the rest of the cut never
runs. `debug_return` (needs `execution_enabled`) executes the exact reverse of the dispatched outbound goals on both arms in parallel: both return goals start TOGETHER at the
same stamp, each from its own terminal rest state (the arm with the shorter outbound goal simply finishes earlier), with the normal start-state
barrier. It is only
available right after a debug stop that finished cleanly (a new `plan` or `rearm` removes it), only within `debug_return_max_age_s` (default
600 s) of that stop, and is validated at plan time like the outbound goals; within that time it does not depend on the snapshot age (all other
barriers apply). After that time, or if the environment changed, teleop the arms back by hand. After the return, plan again. If a stop is
latched, `rearm` and teleop the arms back by hand.

## Speed profile (`speed_profile:=default|fast`, opt-in)

`default` (the default) changes nothing: the executors run with `box_h_cut_executor.yaml` (contact 0.1376 / 0.0763, transit 0.20 / 0.0763 of
`joint_limits.yaml`, i.e. 0.108 / 0.157 rad/s and 0.40 / 0.40 rad/s^2 since 2026-10-31). `fast` loads
`igus_rebel_moveit_config/config/speed_profile_fast.yaml` AFTER the executor YAML and the per-arm overrides, so it wins (the overrides files
set no scaling today; if one does, the launch prints a WARNING and the profile wins):

| | default | fast |
|---|---|---|
| transit velocity / acceleration scaling | 0.20 / 0.0763 (0.157 rad/s, 0.400 rad/s^2) | 0.40 / 0.0763 (0.314 rad/s, 0.400 rad/s^2) |
| contact velocity / acceleration scaling | 0.1376 / 0.0763 (0.108 rad/s, 0.400 rad/s^2) | 0.2064 / 0.0763 (0.162 rad/s, 0.400 rad/s^2) |
| coordinator `cri_subchord_velocity_rad_s` / `_acceleration_rad_s2` (only with `cri_transit_enabled`) | 0.157 / 0.524 | 0.314 / 0.400 |

```bash
ros2 launch dual_cut_bringup dual_cut_system.launch.py hardware_protocol:=mock_hardware speed_profile:=fast
ros2 launch igus_rebel_moveit_config move_group.launch.py hardware_protocol:=mock_hardware run_box_h_cut_executor:=true speed_profile:=fast  # single arm
```

The launch logs `speed_profile=<name>` and the effective scalings in rad/s and rad/s^2 (once per arm and once by the system launch).
Every planned acceleration is <= 0.4 rad/s^2 (the new JTC gains need that cap; the robot's jog acceleration limit is ~0.5). Dwells, collision
gates, the wrist-winding gate, `min_fraction` 1.0 and every tolerance are untouched. NOT validated on the real arms: the real JTC lags ~0.4 s x v
with today's gains (0.126 rad at 0.314 rad/s, above the coordinator's `tracking_warn_rad` 0.1, below `tracking_stop_rad` 0.2 and the JTC path tolerance
0.25). With CRI MoveJoint on, the robot-side leg stays at `cri_transit_velocity_percent` (<= 25 %, 0.196 rad/s), slower than a fast JTC transit.
Evidence and mock measurements: `scan_results/speed_profile_20261026/README.md`.

## Robot-side joint move for transit legs (CRI MoveJoint, opt-in, stage 1)

`cri_transit_enabled` (coordinator parameter, default **false**) lets the coordinator send an eligible free-space transit
leg of a **serial phase** (phases mode) to the robot controller as one `igus_rebel_msgs/action/MoveJoint` goal instead of
the JTC trajectory. Parallel phases and the sequence schedule stay 100 % on the JTC (the plan report says so per arm-phase).
With the switch false the coordinator behaves exactly as without this feature: no gate changes, one FJT goal per arm-phase.

```bash
# plan-time analysis + execution; runtime parameters, never set at launch (the launch refuses a config that sets it true)
ros2 param set /dual_cut_coordinator cri_transit_enabled true
ros2 param set /dual_cut_coordinator cri_assume_driver_cap_ok true   # ONLY until HardwareState reports the effective caps
```

* **Eligible** (plan time, geometry only): `SegmentKind::Transit`, exactly the 6 arm joints, every exported waypoint and
  every sampled spline point within 1 mrad of the straight chord first->last, monotone progress, length >=
  `cri_transit_min_length_rad`, chord ends equal the neighbouring segments' ends within `cri_transit_goal_tolerance_rad`.
* **Certificate** (lead decision 2026-10-24): the chord is re-sampled (<= 0.01 rad) and re-checked against the world, the table, the
  scene objects (new object clearance) and the other arm PARKED (serial rule) with `padding = cri_transit_path_tolerance_rad *
  reach` added to the cross-arm padding and to the table and object clearances. **No stop travel is in the padding:** a Move Stop
  decelerates ALONG the robot-side joint-linear path, which is the certified chord itself, and a lost link makes the robot complete
  the same chord; the extra deviation of an emergency stop applies to JTC legs just the same, so it is not CRI-specific. `reach`
  defaults to the rigorous model-derived bound (`cri_transit_reach_m: 0`, ~3.6 m for the real arm: the sum over the six joints of
  the largest distance joint-origin -> geometry); `cri_transit_path_tolerance_rad` defaults to 0.005 (measured real deviation
  <= 0.9 mrad), so the padding is ~18 mm. The tip-on-line gate has no CUT sample on a Transit leg, so there is nothing to re-run.
* **Partial chord:** when the full chord fails only near its ends (close to the carton, the camera head, the table or the parked arm),
  the maximal contiguous middle stretch of samples that pass (and, re-checked as a chord, still pass) goes to the robot if it
  changes the leading joint by >= `cri_transit_min_length_rad`; the two ends stay on the JTC as rest-to-rest quintic sub-chords
  on the same chord (zero padding, like every JTC leg), limited to `cri_subchord_velocity_rad_s` 0.157 and
  `cri_subchord_acceleration_rad_s2` 0.524 = the executor's `transit_velocity_scaling` 0.20 * 0.785 rad/s and
  `transit_acceleration_scaling` 0.10 * 5.24 rad/s^2 (fractions of `joint_limits.yaml`, applied to the leading joint). A failing
  leg stays on the JTC and the plan is **not** refused because of it. `~/plan_report` -> `cri_transit` lists every Transit segment:
  eligible, certified, selected, why not, padding, s0 / s1, the CRI chord points and the clearances.
* **Run split** of a serial arm-phase: `[JTC run | CRI run | JTC run]` (a partial leg is `[JTC head | CRI | JTC tail]` inside it), at most
  `cri_transit_max_runs_per_arm_phase` CRI runs per arm-phase (the leg with the longest CRI stretch).
* **Execution of a CRI run:** pre-dispatch gate (arm at rest on the driver's live `robot_joint_states`, `hardware_state`
  fresh/not latched/no Move Stop pending/idle/activated, driver caps ok, start within tolerance) -> STRICT deactivation of
  that arm's JTC, confirmed by `list_controllers` -> MoveJoint (velocity `cri_transit_velocity_percent` <= 25, acceleration
  <= 40) -> supervision at 20 Hz (geometric deviation from the chord > `cri_transit_path_tolerance_rad`, cross-arm
  distance on the live state, `hardware_state` latched/stale, timeout 2 x model + 10 s, the arm's JTC must stay inactive)
  -> result: success only if SUCCESS, end reason PLAN, at the goal on live state and not latched; a robot ERROR or a latched
  driver is a FAULT whatever `error_code` says -> wait for `move_active=false` -> STRICT reactivation (a failure is a STOP,
  not a retry) -> hold check -> next run. The second arm of the serial phase starts only after every run of the first arm.
* **Stop:** `doStop` cancels every MoveJoint goal FIRST (CMD Move Stop), then the JTC holds (not for an arm in a CRI run,
  nothing there depends on `/joint_states`), then the FJT cancels. A stop in or around a CRI run leaves that arm's JTC
  deactivated: `~/rearm` reactivates it (STRICT) once both drivers are idle and not latched. A **latched** driver is never
  safe: recover it first (`dual_arm_recover.py`), then rearm.
* **Why `/joint_states` is not used:** while a driver is latched `/joint_states` is FROZEN with fresh stamps. With the
  switch on, rest, barriers, rearm and the monitor use the live `robot_joint_states` per arm and require both arms'
  `hardware_state` (a missing one refuses `~/execute`).
* **Danger to know:** once a MoveJoint is sent the robot completes it even after a driver death or a cable pull; only
  `Move Stop` (the cancel) stops it.
* **Wiring (confirmed by the driver merge):** `/igus_rebel_left|right/move_joint`, `/hardware_state`, `/robot_joint_states`
  (`node_name` in `rebel_dual_table.urdf.xacro`, the same for real and mock); parameters `cri_left_*` / `cri_right_*` in `coordinator.yaml`.
  In mock, `dual_table.launch.py` (`mock_move_joint:=true`, the default, mock_hardware only) serves them with igus_rebel's
  `mock_move_joint_server` and two inactive mock forward controllers; set `cri_assume_driver_cap_ok` true at runtime in mock only.

## Verified in mock, and what is not

Verified in mock (domain 201, `mock_hardware`, evidence in
`scan_results/dual_arm_stack_20261014/bringup/`):

- `dual_cut_system.launch.py hardware_protocol:=mock_hardware` brings up the driver, dual move_group, both
  per-arm stacks and the coordinator; both trajectory controllers active; `/arm_X/joint_states` at 100 Hz;
  `/dual_cut_coordinator/status` publishing; execution enables false.
- Launch without `hardware_protocol`, with an invalid value, and mock on domain 11 aborts with a clear message.
- `status` (healthy and with both components set inactive by hand), `recover` (refuses without a root, plans by
  `--root` and `--log-file`, recovers both arms root first, controllers re-activated, coordinator not rearmed),
  `activate` (no prompt, stdin closed; refuses while an arm moves; `--yes` is a no-op).
- Pure logic by pytest (`test/test_dual_arm_recover.py`, `test/test_dual_cut_system_launch.py`): ordering, root
  selection, no prompt on any hardware, stillness rule, log parsing, launch defaults.

**Not verifiable in mock** (`mock_components` cannot fake a latch), so untested on real hardware:

- A real fault-group trip and the latched state: the component state after a real latch (assumed to leave
  ACTIVE), what `list_controllers` shows for the controllers afterwards.
- The driver log wording the root-cause detection matches (taken from `Rebel.cpp`; a change there breaks
  `--root auto`, which then falls back to asking for `--root`).
- `/rosout` carrying those lines in the controller_manager process.
- The `reset_and_enable` path on a non-latched arm and its interaction with the lifecycle recovery.
- The peer activation retry timing against the real 500 ms settle rule, and a real arm's joint noise against
  the stillness thresholds.
- Activation with the real `Igus/Rebel` plugin without a prompt (unit-tested only).
- Launch ordering delays against real start-up times (the driver needs a valid STATUS within 5 s or it exits;
  the rest of the stack does not stop by itself then: stop the launch).
