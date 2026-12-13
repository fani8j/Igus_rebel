# Left ReBeL alone in the dual cell: go to the left side-cut approach pose, hold, measure with the knife camera

Purpose: move ONLY the left arm to the pose where the left face cut starts (the tip stops about 8.5 mm in front of the
detected face, 7.5 mm below the top edge, just before the knife enters the box), hold there, read the
`side_cut_vision` probe's measurement of the box edge / tape seam against the planned model, and compare it with a ruler.
The dual stack cannot do this (the coordinator only runs whole phases; the dual per-arm move_groups cannot execute).
Same pattern as `tools/right_arm_single` (the 2026-10-20 pause flow): single-arm MoveIt + the normal `box_h_cut_executor`
with `cut_pattern left_only` and `left_debug_stop_at_approach true`, which plans the whole left cut, checks it, and
retains ONLY the approach. Nothing here edits or rebuilds `build/` / `install/`.

## Files

| File | Purpose |
|---|---|
| `left_arm.launch.py` | `move_group` + `box_h_cut_executor` (dual-cell LEFT parameters) + camera pole + camera TF + `right_arm_parked` box + cell table |
| `right_arm_parked.py` | publishes the `right_arm_parked` collision box (also `--print-only`); mirror of `right_arm_single/left_arm_parked.py` |
| `left_geometry.py` | pure geometry: camera TF, parked box placement, stop report against the model face, retract waypoint |
| `knife_supervisor.py` | the ONLY knife writer during a step session (systemd --user unit `left-knife-supervisor-<domain>`, started by `step`) |
| `left_cut.py` | operator CLI: `plan`, `execute`, `disarm`, `retract`; step mode (2026-11-25): `plan --full`, `step`, `replan`, `status`, `stop`, `knife off` |
| `test/` | `cd tools/left_arm_single && python3 -m pytest -p no:anyio test` (58 tests with the ROS environment sourced; no ROS node needed) |

Shared by import from `tools/right_arm_single` (unchanged): `right_snapshot.py` (pose maths, calibration reader) and
`parked_arm.py` (collision AABB at joint zero). `mock_restamp.py` is used from there too.

## Frames (no snapshot conversion)

The perception snapshot is written in the LEFT base frame = the dual cell's `world`
(`dual_arm_calibration.yaml`: `world_frame: world # coincident with arm_left_base_link`; `camera_link` and
`arm_right_base` are poses in that frame). The single-arm model's `base_link` is the left base (its `world` link is a fixed
identity joint above it). So: the snapshot is used as is (`left_cut.py` refuses a `frame_id` other than `base_link`),
`base_link -> camera_link` is the calibration's `camera_link` pose unchanged, and the right arm's parked box sits at
`arm_right_base` unchanged. The dual per-arm LEFT executor also runs without any relabel
(`arm_left_executor_overrides.yaml`: "same snapshot frame: planning_frame, no relabel").

## What the launch builds

* Executor parameters = `igus_rebel_moveit_config/config/box_h_cut_executor.yaml` + `dual_cut_bringup/config/arm_left_executor_overrides.yaml`
  + the blade-collision launch values, merged by the SAME function the dual per-arm planner uses
  (`per_arm_planning.launch.py: load_executor_parameters`, imported from its source). `execution_enabled` and
  `debug_motion_execution_enabled` start false (an overrides file that sets them true is refused); `plan_export_only` is not set.
  `blade_collision:=true` (default, as in the dual cell): the executor AND move_group are built from the model with the
  `knife_c_blade` box, `carton_contact_links = [xeg32_tool_tip, knife_c_blade]`, standoff/hover floors 16.5 / 12 mm.
* `right_arm_parked`: AABB of the single-arm model's collision geometry at joint zero (the SRDF `home` pose), padded
  `right_arm_padding` (default 0.05 m), placed at `arm_right_base`. Only true while the right arm really is at home.
* `table`: `src/dual_cut_bringup/scripts/table_collision.py` with the arguments of `per_arm_planning.launch.py`
  (0.65 x 0.65 x 0.04 m, setback 0.110, padding 10 mm, `base_link` exempt through the ACM).
* Camera pole from the camera TF (`base_link -> camera_link` published here; `camera_link -> camera_color_optical_frame`
  only in mock, on the real cell the camera driver supplies it; with cameras in another ROS domain see "Open points").
* The launch refuses to start with an executor binary that has no `left_debug_stop_at_approach` / `carton_contact_links`:
  rebuild `igus_rebel_moveit_config` into the main install (it has the 2026-11-10 left cut gate trim since 2026-11-13; the
  `install_gate` overlay was removed 2026-11-14).

## Safety model

* `execute` and `retract` refuse unless the DRIVER is `mock_components/GenericSystem` or `Igus/Rebel` with `robot_ip`
  exactly `192.168.3.11` (read from `/controller_manager` and `robot_state_publisher` robot_description plus
  `list_hardware_components`). `move_group` does not know the IP: always start the driver with `robot_ip:=192.168.3.11`.
* `execute` also refuses unless: the plan record exists; the executor still points at the planned snapshot file and the file is
  byte-identical (SHA-256) to the one planned from; `cut_pattern left_only` and `left_debug_stop_at_approach true` are still
  set; both execution flags are FALSE before the dispatch. Then (real hardware) you type `yes`. The flags are set true only
  for the dispatch and false again afterwards, also on error / Ctrl-C (`disarm` does it by hand). Ctrl-C does not stop a
  trajectory already dispatched: use the pendant / e-stop.
* The retained approach-only plan cannot be read back (`get_planned_solution` refuses approach-only plans), so the identity
  of the retained plan rests on the checks above plus the executor's own (stale snapshot, flags).
* `retract` is a straight Cartesian move (tool orientation kept, `min fraction 1.0`, collisions avoided, executor contact
  scalings 0.1376 / 0.0763) of N mm along the model face normal from the CURRENT pose, through the single-arm MoveIt
  (`/compute_cartesian_path`, `/execute_trajectory`), same identity guard and typed `yes`. It needs the plan record
  (snapshot unchanged), the tip within 300 mm of the model edge line and not more than 30 mm inside the face. If less than the
  full distance is reachable it refuses and says how far a straight line gets (the wrist, joint 5, limits it near the
  approach pose; 2026-11-11 mock: 9 mm from one pose, 33 mm from another): use a smaller `--mm`, or teleop.
  `retract` does not need the execution flags (MoveIt executes it directly).
* `ROS_DOMAIN_ID` must be set explicitly; the script prints the domain and `ROS_LOCALHOST_ONLY` it uses.
* Plans use the executor's normal gates (collision gate, wrist gate ...). The left cut gate trim is NOT applied to
  `left_debug_stop_at_approach`: a pose whose full left cut touches the carton in the stroke is refused here (see below).

## Operator steps (real cell)

Every terminal: `source /opt/ros/humble/setup.bash; cd ~/igus_rebel_ros2; source install/setup.bash`,
`export ROS_DOMAIN_ID=<robot domain> ROS_LOCALHOST_ONLY=<as on the cell>`.

0. **Stop the dual stack first** (only one driver per controller; `systemctl --user list-units 'dual-real*'` and `ps`).
   **Park the RIGHT arm at the SRDF `home` pose (all joints 0)** and leave it there, its controller idle. The planning scene
   holds a `right_arm_parked` box for it. Check the carton is in place and the box snapshot is fresh (< 240 s at plan AND at
   execute; capture again if `execute` says it aged out).
1. Driver, left arm only: `ros2 launch igus_rebel rebel.launch.py hardware_protocol:=rebel robot_ip:=192.168.3.11`
   (activate the controllers as you do today).
2. Planning stack: `ros2 launch ~/igus_rebel_ros2/tools/left_arm_single/left_arm.launch.py hardware_protocol:=rebel use_gui:=true`.
   It prints the executor binary, the left parameters it uses and the camera TF. Starts plan-only.
3. Cameras with the knife camera: `ros2 launch rebel_cameras cameras.launch.py wrist:=true` (cameras domain 11 on the cell).
   Perception: if you run `box_perception.launch.py` use `publish_calibration:=false` (this launch publishes `base_link -> camera_link`).
   The snapshot is the executor's `external_snapshot_file` (default `/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json`).
4. Plan (nothing moves): `python3 tools/left_arm_single/left_cut.py plan`. It prints the planned stop pose: tip in
   `base_link`, distance to the model face plane, depth below the top edge, distance to the model edge line, position along the
   edge, and whether the stop is inside the probe's LOOK window. Look at it in RViz (`detected_carton`, `camera_pole`,
   `right_arm_parked`, `table`, green/orange path). `--set PARAM=VALUE` for extra planning parameters,
   `--snapshot FILE` to point the executor at another snapshot (mock). If the message is a `collision gate ... cut left side cut`
   refusal, `--set left_cut_extend_to_corners=false` plans the nominal cut (its approach pose differs from the dual cell's).
5. Probe BEFORE moving (a LOOK record needs the arm to stop 0.3 .. 2 s after moving; the live measurement runs always).
   If the installed `side_cut_vision` does not have `--arm-prefix` yet, run it from source (no build):
   ```bash
   PYTHONPATH=$HOME/igus_rebel_ros2/src/side_cut_vision:$PYTHONPATH nice -n 10 python3 -m side_cut_vision.probe_node \
     --camera-domain-id 11 --arms left --always-live --world-frame base_link --arm-prefix '' \
     --snapshot-file <the executor's external_snapshot_file> --out-dir ~/left_arm_single_probe
   ```
   Overlay: `/side_cut_vision/arm_left/overlay/compressed`; measurement: `/side_cut_vision/arm_left/measurement` (JSON); records in
   `<out-dir>/side_cut_vision_<date>/side_cut_vision/left_NN_HHMMSS/`. Sign convention: `delta = measured - model`, `across`
   positive = OUT of the carton.
6. Execute the approach: `python3 tools/left_arm_single/left_cut.py execute` -> identity gate, snapshot check, stop pose
   numbers, type `yes`. The arm stops at the pose and holds. It prints the max joint error against the plan and the tip numbers.
7. Read the probe output at the hold pose (LOOK record or live measurement), then measure with the ruler: tip to face,
   tip below the top edge, seam position along the edge. Compare with the plan numbers from step 4 and with `delta_mm`.
8. Fine-tune with teleop if wanted (this launch does NOT start Servo/teleop; use the CRI jog keyboard teleop you use on the
   cell, small steps, with the e-stop in reach). A new stop longer than 0.3 s triggers a new LOOK.
9. Retract: `python3 tools/left_arm_single/left_cut.py retract --mm 30` (default 80 mm). Then stop the stack
   (Ctrl-C in the launch terminals; `left_cut.py disarm` if an execute was interrupted).

## Mock (isolated), what was run on 2026-11-11

See `scan_results/left_approach_20261111/README.md` (commands, logs, probe records).

## Open points (read before the real run)

* **Probe edge measurement at the real approach orientation (2026-11-15: side-view path).** The first real LOOK
  (`left_01_100822`, 2026-11-15) failed with `top_plane_low_inlier_fraction` + `unstable` because at the approach stop the knife
  camera is ~40 mm above the top and looks horizontally into the printed SIDE face (optical axis 92 deg from the top-face
  normal), so the top face is grazing and its plane fit fails. `side_cut_vision/sideview.py` now measures from the side
  face: face plane, the top edge as the boundary of the face plane (image scanlines along the projected "up"), the
  vertical corner (when not hidden by the handpiece) and the tip relative to the measured carton (`tip_vs_carton`). Offline
  replay of that real record: ok, across +0.5 mm, normal +3.7 mm, yaw +3.2 deg, face 12.7 mm in front of the tip (model 8.5),
  tip 12.7 mm below the edge (model 7.5), corner found 10.9 mm inside the model corner (tip 54 mm from it, model 65); the
  edge follows the visible diagonal to within ~4 px. NOT yet checked against a ruler on the real cell, the tape seam is
  not accepted in this view, and the corner rests on 3 rows near the top edge: treat the numbers as measurements to compare,
  not as corrections (the probe is still measure-only; nothing is fed back). Collect real frames for tuning with the probe
  option `--save-live-frames-s 2.0` (off by default; see `src/side_cut_vision/README.md`). The earlier mock result (synthetic
  camera equal to the model: plane/seam found, no edge) is covered by the crease edge (`edge_method auto`, 2026-11-11) and the
  side-view chain; the LOOK window was NOT loosened.
* The probe's second ROS context (cameras in domain 11, robot in the robot domain) is unchanged; the mock used one domain.
* `camera_link -> camera_color_optical_frame` must exist in the robot domain for the camera pole (mock publishes it; real: the
  camera driver in the cameras' domain does not reach a different robot domain; pass `camera_optical_tf:=true` then).
* The approach pose of `left_debug_stop_at_approach` is that of the plan WITHOUT the gate trim; at the 2026-11-10 live pose the
  full cut with `left_cut_extend_to_corners true` is refused by the collision gate and only the nominal cut (`false`) plans.


## Step execution of the full left cut, replan from this pose, knife (2026-11-25, mock only until the operator runs it)

Command line only. Executor side: `src/igus_rebel_moveit_config/CONTEXT.md` "Step-by-step execution". Evidence: `scan_results/step_exec_20261125/`.

```bash
left_cut.py plan --full [--level L] [--window M] [--snapshot FILE] [--set P=V]   # FULL left cut, retained, nothing moves
left_cut.py step [--yes]          # next step; typed confirmation; knife automatic
left_cut.py status                # executor step status + knife record
left_cut.py replan [--level L] [--window M]    # plan again from the CURRENT pose (same level/window by default)
left_cut.py stop                  # cancel the running step, knife off, flags false
left_cut.py knife off             # always allowed
left_cut.py retract --mm N [--clear-carton]    # existing command; --clear-carton for a blade stopped inside the carton
```
* `plan --full`: `left_debug_stop_at_approach` false, `cut_pattern left_only`, `left_cut_tape_window_m` = `--window` (default 0.10;
  0 = off), and with `--level L` (25..45) `left_parallel_max_tilt_deg = left_varying_max_theta_p_deg = left_varying_end_max_theta_p_deg =
  left_parallel_target_down_deg = L` (omitted: the YAML values). All parameters go in ONE atomic request (one-by-one sets half-apply when
  the caps and the target are changed together). It first runs `clear_plan` and waits until move_group's scene has no carton (so no contact
  allowance of an earlier executed step is inherited). Prints kept length, start/end vs the seam, achieved down (min/median/max), max theta_p,
  stroke time and the step list; writes `~/.cache/left_arm_single/step_state.json` (level, window, snapshot sha, plan id, steps with their
  planned end joints) and the JSONL run log. A failed plan keeps the previous record (it is what `retract` needs).
* Steps of a left_only plan: TRANSIT (approach pose outside), DWELL (stabilize blade), ENTRY, CUT, FINISH (lateral exit), TRANSIT (home).
  Each is one `execute_task_solution` trajectory; the last one carries the restore of the contact allowance.
* `step`: identity gate (mock, or Igus/Rebel with robot_ip 192.168.3.11), snapshot sha + executor parameters as planned, flags false,
  executor status = this plan, state idle. Prints the step; you type the kind word (`entry`, `cut`; the non-contact steps also accept `y`);
  `--yes` skips it (scripted / mock). Then: `execution_enabled` true -> knife ON when the step is in the knife range -> `execute_next_planned_step`
  -> wait for the result on `~/step_status` -> measured joints vs the planned step end (> 0.005 rad warn, > 0.02 rad = failure) -> knife OFF
  after the FINISH step (the last LIFT step if a plan has one) -> flags false (always, in `finally`).
* Knife: iRC DOut31 = CRI DOUT 30 on `/set_digital_output` (as `tools/knife_io/knife_dout.py`). Range: ON when the ENTRY step starts (and
  again before a later step of the range if it was switched off in between), OFF after the FINISH/LIFT step. ON must be confirmed by the
  service or the step is refused (and OFF is sent). OFF is sent, in `finally`, on any failure, refusal, declined confirmation, timeout,
  stop and Ctrl+C / SIGTERM / SIGHUP (rclpy keeps its context alive on Ctrl+C: `SignalHandlerOptions.NO`); if this node's ROS call fails the OFF
  falls back to a `knife_dout.py` subprocess. `--knife-mode auto` (default): mock hardware NEVER writes a DOUT (dry-run, logged), the real
  arm writes it; `dry` = rehearsal on the real arm without the knife; `real` is refused on mock hardware.
* STOP (`stop`, Ctrl+C in `step`, a failed/timeout step): executor `abort_planned_step` (cancels the `execute_task_solution` goal, so
  move_group cancels the trajectory execution) + a cancel of every goal of the controller's FollowJointTrajectory action, then knife OFF,
  flags false. Afterwards the executor refuses every further step of that plan (state `aborted`): use `replan`.
* `replan`: `clear_plan` + `plan --full` from the measured state with the stored level/window. A fresh snapshot (< 240 s) is needed:
  capture again first. What it supports: any start pose OUTSIDE the carton box (home, approach, after the dwell, after the finish). At the
  approach/dwell pose the first transit is skipped (plan message "first transit to the hover pose skipped"; steps start at DWELL); from any
  other pose a normal collision-checked transit to the hover is planned; the plan always contains stabilize + entry + cut. Refused, with a
  message, when the tool tip is inside (or within 2 mm of) the carton box, e.g. after STOP during ENTRY/CUT: `retract --mm N --clear-carton`
  (straight out along the face normal, checked against the step record's snapshot; mock: 20 mm then 8 mm worked) or teleop, then `replan`.
* Run logs: one JSONL per plan under `scan_results/real_angle_trial_20261125/runs/` (`--runs-dir` for mock evidence): `plan` (level, window,
  snapshot, kept, angles, steps, full message), `step_begin`, `knife` (on/off, dry_run, ok, time), `step_result` (ok, end error, seconds),
  `step_refused` / `step_declined` / `step_timeout`, `stop`.
* Not covered by the mock: the real driver's behaviour on a cancelled FollowJointTrajectory goal (the arm is expected to hold where it is; "the
  robot finishes moves on link loss" from the 2026-10-24 review is about a lost link, not a cancel), the real DOUT write, joint end errors
  of a real arm (mock ends exactly on the plan).


### Review fixes (2026-11-25, after the independent review) -- what changed in step mode
* **Bound confirmation.** `~/execute_next_planned_step` is now `igus_step_msgs/srv/ExecuteStep` (new package) carrying
  `session_id` (random per executor start), `plan_digest` (hash of the retained trajectories + snapshot id + plan seq) and `step_index`.
  The executor compares all three against its state at dispatch; `~/step_status` publishes them (also at executor start); `step`
  prints them in the confirmation and sends them back. Restarted executor, re-planned plan or another step = refused.
* **STOP before the send.** An abort generation + one lock (`SendGate`) serialises the goal send against `abort_planned_step` and
  `execution_enabled`; an abort during preparation prevents the send. The pose is proven again right before the send.
* **Unresolved motion latch.** A sent goal without answer (10 s), or no terminal result 30 s after a cancel, latches `unresolved`:
  every step, plan, replan, full execute and t-cut is refused until a terminal action result AND fresh telemetry show the arm at rest
  (the thread keeps cancelling and waiting up to ~3 min; otherwise only a restart of the executor with the arm confirmed at rest by
  the pendant clears it). `abort_planned_step` only says "cancel requested"; `~/step_status` `stop_confirmed` is true only after
  terminal result + arm at rest. `stop` waits for that and fails otherwise; `cancel_controller_goals` must answer ERROR_NONE.
* **Dispatch classification.** The CLI separates not_sent / refused / uncertain / accepted. Uncertain = dispatched: it looks at
  `~/step_status`, else cancels, stops and reconciles; it never says "Nothing was dispatched" then.
* **Pose at dispatch.** Joint states must hold every expected joint, finite positions, a fresh SOURCE stamp (< 0.5 s), a finite
  velocity array, and for `step_settle_s` (0.3 s, read-only) every sample within `step_start_tolerance_rad` and |v| < `step_max_velocity_rad_s`
  (0.01, read-only). Checked at the gate and again after the action-server wait, right before the send. NO other motion source
  (teleop, Servo, another controller client) may run: the executor cannot see foreign goals (no cheap check exists).
* **Knife supervisor.** ON is written only by `knife_supervisor.py`: bounded lifetime (planned remaining duration through the FINISH step
  + 25 s, cap 90 s; every step of the range re-arms it), executor heartbeat (`~/step_heartbeat`, 2 Hz, same session) required for
  ON and watched (3 s), OFF on `step_status` aborted / unresolved / done / FINISH completed / session change, OFF on its own exit; a
  failed OFF is loud and retried every second, and ON is refused until OFF is confirmed. `step`/`stop`/`knife off` also write OFF
  directly. **DOUT readback is NOT available**: `CriMessages` parses the STATUS DOUT mask but the driver exports nothing, so ON/OFF are
  confirmed by the `set_digital_output` service result only (not by the output state). Operator: watch the knife and keep a hand on its
  power switch. (Driver unchanged.)
* **retract --clear-carton is mock only**; plain `retract` re-measures the start joints right before sending. On the real arm,
  recovery with the blade in the carton is by pendant / teleop with the knife OFF.
* **End error.** After a step the measured joints must be within `step_start_tolerance_rad` (the limit the NEXT step needs; controller.yaml
  accepts 0.02 rad goal error, so this can happen on the real arm): otherwise it is a RECOVERY CONDITION: knife OFF immediately, executor
  aborted, a message says what to do (replan if outside the carton). The measured end error is in every `step_result` log line.
* **Hover skip** only when no motion stage precedes it in the task (no pre-transit lift, no supplied approach) AND, after planning,
  the first trajectory stage's real start scene is at the hover; else the plan fails closed.


### Stop at the cut start (2026-11-25)
`left_cut.py plan --stop-at {approach,cut-start}` (default approach = unchanged). `cut-start` sets `left_debug_stop_at_cut_start` (and the approach flag
false, one atomic request); the executor retains the motion up to and including the lateral ENTRY, so the blade stops at the start point of the cut
stroke, ~8 mm inside the face (printout "planned CUT-START end pose", distance to the face plane negative). `execute` accepts either record (the
identity gate checks the flag of the recorded stop); the knife is NOT switched (use `tools/knife_io/knife_dout.py`). `retract --mm N` works from the
cut-start pose (mock: 20 mm, fraction 1.0; it re-measures the start joints right before sending, keeps the carton object; no --clear-carton). The
contact allowance of the entry stays active in the scene after the stop (and after the retract) until the next plan / `clear_plan`; see CONTEXT.md.


### Diagonal entry (2026-11-25)
`left_cut.py plan --entry {lateral,diagonal}` (default lateral) with `--stop-at approach|cut-start`: diagonal = hover 20 mm above the top edge, entry
in the blade plane, inward and down at the blade angle (see CONTEXT.md). Set atomically with the other plan parameters; the record stores `entry`
and `execute` checks `left_entry_mode`. Refused with `plan --full`. Mock idx0 level 25 window 0.10: hover 20.0 mm above the top, entry 79.3 mm at 20.3 deg.

`plan --entry raised`: today's lateral hover raised by `left_entry_hover_height_m` (20 mm), straight entry to the cut start. Mock idx0 L25 window 0.10: hover 12.5 mm above the top edge,
8.5 mm in front of the face, entry 25.9 mm at 50.5 deg below horizontal, crossing the face plane 2.2 mm above the top edge.

### Keyboard teleop on the left stack (opt-in, 2026-11-25)
`ros2 launch tools/left_arm_single/left_arm.launch.py ... run_teleop:=true` starts `servo_node` + `start_servo.py` (same model / limits as this launch's move_group, cell scene
from its monitored planning scene; Servo params from servo.yaml as move_group.launch.py, frame base_link, ee xeg32_tool_tip). The launch prints the keyboard command; in ANOTHER terminal
(same domain): `ros2 run igus_rebel_moveit_config rebel_servo_teleop_keyboard`. Keys: arrows UP/DOWN = +x/-x, LEFT/RIGHT = -y/+y (base_link; 'e' = tool frame, 'w' = base_link), ';' +z, '.' -z, 's' stop,
i/k n/m u/o rotation, '-' '=' speed x1.25, 1..6 joint jog ('j'/'t' select mode), 'q' quit. Default 0.0167 m/s (tap ~5 mm), 0.15 rad/s, joint 0.1 rad/s; a held key stops ~0.12 s after release.
Mock: a held arrow moves the tip ~12 mm in 2 s (realised speed is below the command, the known Servo ratio; no relay on this stack) and it returns to within 0.3 mm. `teleop_collision_check` defaults
false (= servo.yaml): with true Servo does not move at all at the approach pose or at the cut start (carton inside its 20 mm proximity threshold). Teleop and `left_cut.py execute/retract` both command the
rebel_arm_trajectory_controller: keep the keys released during execute/retract. start_servo.py exits after starting Servo; nothing to stop. Real-arm behaviour untested.

### Inspect poses and home (2026-11-25, mock only)
After a cut, view it again with the wrist camera. The BOX frame of a snapshot: origin = the left-face seam crossing S, x = along (back_left -> front_left), z = surface normal, y = z x x.
* `left_cut.py inspect teach --name cut_view` (read only): jog the arm to a good view with the keyboard teleop, then teach. Stores T_box_tool (+ joints, snapshot copy and sha, wrist camera TF if present)
  in `tools/left_arm_single/inspect_poses/<name>.json` (`--poses-dir`).
* `left_cut.py inspect go --name cut_view`: needs a FRESH snapshot (stamp and file < `external_snapshot_max_age_s`), the carton in move_group's scene and that scene = THIS snapshot (so run
  `plan --stop-at approach` on the new snapshot first, it adds the carton: otherwise refused), the knife OFF (refuses when the supervisor / record says on; reminder printed), the arm standing still.
  Target = BOX_new * T_box_tool; collision-aware IK seeded with the taught joints (<= 0.6 rad from them, FK within 1 mm / 0.5 deg), then a move_group plan to that joint goal
  (scalings 0.10 / 0.05; refused when joint6 travels > pi, a joint jumps > 0.5 rad, it does not start at the measured joints / end on the goal); typed `yes` + identity gate on the real arm; executes through /execute_trajectory.
* `left_cut.py inspect capture --run-id ID`: after the arm stands still, saves wrist colour/depth/camera_info and scene /camera colour/depth (same ROS domain as the CLI; a missing topic is reported
  "no image", nothing is faked) + joints + TF + snapshot copy to `scan_results/real_angle_trial_20261125/inspect/<run-id>/<HHMMSS>/` (`--out-dir`).
* `left_cut.py home`: plan + execute to all joints 0 with the same gates / confirmation.
Mock (domain 188): approach pose -> teach -> home -> go returned to the taught pose within 0.51 mm / 0.11 deg; capture saved joints/TF/snapshot and reported "no image" for the 5 camera topics (no mock camera).
Keep the teleop keys released during go / home.
