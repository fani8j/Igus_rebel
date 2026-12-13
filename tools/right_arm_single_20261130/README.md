# Right ReBeL alone (2026-11-30): approach / cut-start / full cut of the right face, and the right top seam

Brings the right-arm single-arm tool to the level of the left one (`tools/left_arm_single_frozen_20261125e|f`), so the
right arm can be tested alone before the dual stack. `tools/right_arm_single` (old) is untouched; it needed an
`install_right/` executor that no longer exists. This folder uses the MAIN install executor.

NOT RUN ANYWHERE yet (written under a no-ROS rule on the cell PC): unit tests only, see "Verification status".

## Files

| File | Purpose |
|---|---|
| `right_arm.launch.py` | `move_group` + `box_h_cut_executor` (dual-cell RIGHT parameters) + camera pole + right-frame camera TF + `left_arm_parked` + table; opt-in `run_teleop:=true` |
| `right_cut.py` | operator CLI: `plan face\|top`, `execute`, `retract`, `home`, `disarm`, `status` |
| `right_snapshot.py` | snapshot conversion (left base frame -> right base frame + 180 deg relabel), calibration reader (copy of the old tool's) |
| `left_arm_parked.py`, `parked_arm.py` | the parked LEFT arm collision box (copies of the old tool's) |
| `test/` | `cd tools/right_arm_single_20261130 && python3 -m pytest -p no:anyio -p no:cacheprovider test` (ROS environment sourced for the launch test; no node needed) |

`right_cut.py` imports `tools/left_arm_single_frozen_20261125f/left_cut.py` (plan of the debug stops, execute with final-pose
check, retract, home, the `Ros` helper class) and switches its identity gate and confirmation text to the right arm
(192.168.3.12); `right_arm.launch.py` imports the model and teleop helpers of `left_arm_single_frozen_20261125e/left_arm.launch.py`.
Do not delete those folders. The knife supervisor / step mode of the left tool is NOT offered here.

## How the right arm plans like the dual stack's right arm

* Executor parameters = `box_h_cut_executor.yaml` + `dual_cut_bringup/config/arm_right_executor_overrides.yaml` (left_cut_inward_m 0.0,
  left_cut_corner_margin_m 0.04, cut_clearance_m -0.0075, middle cut settings, ...) + blade-collision values, merged by the SAME
  function as the dual per-arm planner (`per_arm_planning.launch.py: load_executor_parameters`). Execution flags start false.
* DIFFERENCE (necessary): the dual right executor runs with `plan_export_only true` + `snapshot_frame_mode fixed_transform` +
  `snapshot_relabel rotate_180` and then has NO execute service. Those parameters (and `snapshot_frame_id`) are dropped here; instead
  `right_cut.py plan` converts the snapshot with `right_snapshot.py` (same base pose from `dual_arm_calibration.yaml`, same 180 deg
  relabel) and points the executor at the converted file. The carton's RIGHT face is then the executor's `left_only` cut; the right
  part of the top seam is `middle_only`. Equality of the two conversions is not proven here (mock check, see below).
* `plan --inward-mm` is OFF by default now (the old tool forced 1 mm); the dual setting 0 mm applies unless you pass it.

## Safety model

* Identity gate (`execute`, `retract`, `home`, `plan`): driver `mock_components/GenericSystem`, or `Igus/Rebel` with `robot_ip` EXACTLY
  `192.168.3.12`, read from `/controller_manager` and `/robot_state_publisher` plus `list_hardware_components`. Left IP / Wi-Fi IP refused.
* `execute`: plan record exists; the executor still points at the planned converted snapshot and its SHA-256 is unchanged; the
  recorded planning parameters are still set; both execution flags false before dispatch; typed `yes` on the real arm; flags
  false afterwards, on error and on Ctrl-C (`disarm` by hand). Debug plans (`--stop-at`) set both flags, full plans only
  `execution_enabled`. Ctrl-C does not stop a trajectory already dispatched: pendant / e-stop.
* `--entry` is FACE only; `--stop-at approach` is FACE only. `plan top --stop-at cut-start` (2026-12-08, needs an executor with `middle_debug_stop_at_cut_start`) plans the full top cut but retains only the motion up to and including the penetration: the blade stops inside the carton top at the start of the cut stroke (knife NOT switched; the tool/carton contact allowance stays active until the next plan / `clear_plan`). `execute` runs it through the same checked debug path as the face debug plans (both execution flags, final joint check). Every other plan sets `middle_debug_stop_at_cut_start` false explicitly.
  `--entry diagonal` of the left tool is not offered (left-only tooling).
* The knife is never switched by this tool (the right arm's knife DOUT is not wired here): `--stop-at cut-start` leaves the blade inside the face
  with the knife OFF. Check the knife is OFF before every move.
* 2026-12-11: `inspect go` and `home` run at the executor transit scalings 0.20 / 0.0763 (were 0.10 / 0.05, the left
  tool's values); `RIGHT_MOVE_SLOW=1` restores the old ones. The run script
  `scan_results/real_angle_trial_right_20261130/run_right_cut.sh` (not this tool) now pulses the knife ON right before
  the cut and OFF right after (toggle on DOut31, `KNIFE_AUTO=0` = manual as before).
* `retract` is the left tool's straight move out along the face normal (needs the face plan record); after a `plan top --stop-at cut-start` stop it lifts the tip straight UP along the top surface normal by `--mm` (Cartesian, collision-checked, contact scalings; refused when the tip is > 50 mm from the planned seam line or > 30 mm below the top plane); refused after a FULL top plan; `home` plans to the SRDF home (all joints 0).

## Operator steps (real cell)

Every terminal: `source /opt/ros/humble/setup.bash; cd ~/igus_rebel_ros2; source install/setup.bash`,
`export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0` (as for the left single-arm stack).

0. Only ONE driver per controller: stop the dual stack. **Park the LEFT arm at home (all joints 0)** and keep it there; the scene holds a `left_arm_parked` box. Carton in place, snapshot fresh (< 240 s at plan AND at execute).
1. Driver, right arm only: `ros2 launch igus_rebel rebel.launch.py hardware_protocol:=rebel robot_ip:=192.168.3.12` (activate controllers as usual).
2. Planning stack: `ros2 launch ~/igus_rebel_ros2/tools/right_arm_single_20261130/right_arm.launch.py hardware_protocol:=rebel use_gui:=true`
   (add `run_teleop:=true` for MoveIt Servo; keyboard node in another terminal: `ros2 run igus_rebel_moveit_config rebel_servo_teleop_keyboard`; teleop must be idle during execute/retract/home).
   It prints the executor binary, the right parameters and the camera TF; refuses to start with an executor that lacks `left_debug_stop_at_cut_start` / `left_entry_mode`.
3. Cameras / detector as for the left single-arm stack (`box_perception`/detector with `run_side_cut_probe:=false`, no `publish_calibration` on the real cell: it publishes the camera TF in the LEFT frame). Snapshot: the executor YAML's `external_snapshot_file`.
4. **First test, approach:** `python3 tools/right_arm_single_20261130/right_cut.py plan face --stop-at approach` (add `--entry raised` if wanted), look at it in RViz, then `... execute` (type `yes`). Look at the arm / ruler. Back out: `... retract --mm 30`, then `... home` (typed `yes`).
5. **Second test, cut start, knife OFF:** `... plan face --stop-at cut-start`, `... execute`, look, `... retract --mm 30` (if the retract refuses, back out with teleop / pendant), `... home`.
6. **Full cut:** `... plan face` (no `--stop-at`), `... execute`. Top seam from the right end: `... plan top` then `... execute` (`--start-fraction F` optional).
7. Extra planning parameters: `--set PARAM=VALUE` (repeatable). Execution flags cannot be set that way.
8. After anything unexpected: `... disarm`, `... status`.

State record: `~/.cache/right_arm_single/plan_state.json` (`--state` to change), converted snapshot `/home/farhan/Igus_rebel/outputs/seam_3d_right_base_link.json` (`--output`).

## Verification status

Done (no ROS stack, nice 19): pytest of this folder (argument mapping stop-at/entry -> executor parameters, IP gate, execute preconditions, snapshot conversion, launch parameters merge incl. equality with the dual planner's parameters apart from the dropped ones). NOT verified: the launch itself, any service call, `plan --stop-at` against a live executor (messages parsed by the left tool's regexes), `retract` / `home` on the right arm, that the dual stack's fixed-transform relabel equals `right_snapshot.py`'s conversion, camera pole in the right frame. Mock these on another machine first.
