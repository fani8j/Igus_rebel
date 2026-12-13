# Changes vs the original `gr00t_real_infer.py`

> 2026-11-14: kept as the record of the 2026-11-09 runs; new runs use `../groot_ros_rollout.py` with the EEF configs (`../rollout_config_right_mocap_eef_clean.yaml`, `../rollout_config_right_mocap_eef_segmented.yaml`). Only the header note of `gr00t_real_infer.py` and this line changed; `rebel_fk.py` here is byte-identical to `../rebel_fk.py` (a test checks it).

Original: `~/groot/inference_code_20261109/rebel_flap_gr00t/` (not modified). `rebel_fk.py` is an unchanged copy.
Line numbers refer to the patched `gr00t_real_infer.py`. Structure, flag names and defaults are kept unless listed here.

## Changes (one line each)
1. Image aspect: `--image-fit {refuse,crop,stretch}`, default `refuse`; a source whose aspect differs from 640x480 by > 1 % is refused (names camera, size, the three options) because the old `cv2.resize` stretched 16:9 into 4:3. `crop` = centre-crop to 4:3 then resize, `stretch` = old behaviour, equal aspect = plain resize. Applies to both cameras and to `--snapshot`; checked on the first frames before anything can move; mode and source sizes are printed and logged (`fit_image` l.169, `prepare_image` l.205, startup check in `main`).
2. Drive guard: subscribes `--hardware-state-topic` (default `/igus_rebel/hardware_state`, `igus_rebel_msgs/HardwareState`, reliable QoS). With `--execute`: refuses to start without a message within the startup wait; before each chunk and ~50 Hz while a trajectory runs it stops (goal cancelled immediately, reason `drive_fault`, exit 1) on: no message for > `--max-hw-age` 0.5 s, `latched`, not `connected`, not `activated`, `drives_disabled_mask != 0`, `kinstate != 0`. Dry run only prints/logs it. `status_fresh` is logged but not a stop condition (not in the spec; the driver's own tiers handle STATUS ageing) (`evaluate_hardware_state` l.276, `Guard` l.564, `Robot.execute` l.494).
3. `--no-hardware-state` for setups without the topic: prints a loud banner; with `--execute` it is refused unless `--i-understand-no-drive-monitoring` is also given (`validate_args`).
4. Joint-2 floor `--max-j2` (default 1.55 rad): any target of the executed chunk above it is not sent, reason `j2_floor`; checked on the raw model output and again after clamp/clip (`sanitize_chunk` l.233).
5. Training range embedded (`TRAIN_ACTION_MIN/MAX`, model A and B); `--train-stats PATH` reads `new_embodiment.action.single_arm.min/max` from a `statistics.json`. Targets beyond the range by <= `--train-margin` (0.05 rad) are clamped (printed + logged), beyond it stop with `outside_training_range`; then the URDF clip as before (`load_train_range` l.218, `sanitize_chunk`).
6. Fail closed on missing limits: with `--execute`, unavailable `/robot_description` joint limits are a refusal (error) instead of "targets are NOT clipped".
7. Non-finite values anywhere in the model's action output (all 16 steps) stop the run, reason `nonfinite`; a wrong output shape also stops.
8. Stale joint states: stop (`stale_joints`) if the latest joint state is older than `--max-joint-age` (default 0.5 s), before each query, before sending, and while a trajectory runs. Only messages containing this arm's joints refresh the stamp (original stored `_q_stamp` but never checked it).
9. Stall stop: measured joints sampled during trajectory execution; once >= `--stall-window` (3.0 s) of execution time has elapsed in the stage, if the largest per-joint range over the last window is < `--stall-rad` (0.02 rad) the run stops (`stall`) and the goal is cancelled. Only time spent waiting for the trajectory counts (not the Enter prompt, not inference); reset per stage (`StallDetector` l.305).
10. Step limits: `--max-steps` stays per stage (1500) and now STOPS the run (`timeout_stage`) instead of silently advancing; new `--max-total-steps` (3000) over all stages (`timeout_total`) (`step_limit_reason` l.335).
11. Models have no task_done: `--model-type segmented` with more than one flap in `--goal-sequence` is refused unless `--allow-multi-flap-without-done`. Applies to dry runs too (the default 4-flap `--goal-sequence` is therefore refused; pass a single flap).
12. `--execute` additionally requires `--i-understand-this-moves-the-real-robot`.
13. `--step` prompt: `Keys.flush()` drops lines already read by the stdin thread and (on a tty) `tcflush`es unread input before every prompt, so a queued Enter cannot approve a chunk; end of stdin at a prompt counts as `q` (original would block forever); `poll()` is unaffected by EOF (`Keys` l.612).
14. `--go-start` duration = max(`--start-duration`, largest joint change / 0.2 rad/s) (`go_start_duration` l.343); the prompt shows the real duration; hardware/stale-joint guard runs while it moves.
15. Logging: each query record gets `t` (wall time), `stage`, `instruction`, `hw` (latched, mask, kinstate, connected, activated, age), `image_src` (source sizes), `clamp` (train clamp / urdf clip); a record is also written (with `chunk_raw`, `stop`) when the chunk checks stop the run. Final line `{"end": reason, "detail", "t", "queries", "total_steps"}` with reason in done / timeout_stage / timeout_total / stall / drive_fault / stale_image / stale_joints / j2_floor / outside_training_range / nonfinite / gate / manual_q / ctrl_c / error (image-fit refusal and other exceptions = `error`). First query's head+wrist images (as fed to the model, after fit) are always saved as `<logname>_head.png` / `<logname>_wrist_right.png`. Exit code 0 for done / manual_q, 130 ctrl_c, 1 otherwise.
16. Existing guards kept: `--max-start-dev`, `--max-step-rad` (now raise `StopRun` reason `gate`), `--max-image-age` (reason `stale_image`), URDF clip, `eef_gap` print.

## Small extras not in the request (all fail-safe)
- Before sending a chunk the joint state is re-read and `check_chunk` is run against it (the original gated against the pose read before inference, which could be minutes old after a `--step` prompt) (`main`, execute branch).
- `Robot.execute` treats a goal that did not end `SUCCEEDED` (e.g. cancelled elsewhere) as an error; a cancel clears `goal_handle` first so it is not repeated.
- `--max-joint-age` and `--max-hw-age` flags (default 0.5 s, as specified); numeric flags are validated (finite, > 0).
- `main(argv=None)` so it can be called from tests; errors in arg validation print `REFUSED: ...`.

## New flags
`--image-fit` `--hardware-state-topic` `--no-hardware-state` `--i-understand-no-drive-monitoring` `--i-understand-this-moves-the-real-robot` `--allow-multi-flap-without-done` `--max-j2` `--train-stats` `--train-margin` `--stall-window` `--stall-rad` `--max-total-steps` `--max-joint-age` `--max-hw-age`

## Operator command (single-arm bringup, as used)
Needs the igus workspace sourced (for `igus_rebel_msgs`). First run a dry run with one flap:
`python3 gr00t_real_infer.py --model-type segmented --goal-sequence LidFront --arm-prefix= --controller /rebel_arm_trajectory_controller/follow_joint_trajectory --head-topic /camera/color/image_raw/compressed --wrist-topic /arm_right/gripper_camera/image_raw/compressed --image-fit crop --speed-scale 0.25 --max-start-dev 0.1 --max-step-rad 0.05`
then add `--execute --i-understand-this-moves-the-real-robot --step`.

## Tests
`cd tools/groot_inference/james_client && ~/venvs/gr00t_client/bin/python -m pytest -p no:anyio test_gr00t_real_infer.py` (pure helpers, no ROS).
Mock end-to-end (isolated domain, never 11): `DEMO_ROS_DOMAIN=<unused> test_support/run_mock_demo.sh <outdir>`; helpers in `test_support/` (`stub_server.py`, `fake_robot_io.py`, `move_to_start.py`).
