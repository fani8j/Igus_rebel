# TCP pivot pose assistant

Moves the arm to the `tcp_pivot.POSE_PLAN` orientations for the "0. TCP" calibration, rotating in the air about the
knife tip. The operator only lowers the last few mm, seats the tip and clicks Capture.
**Tested in mock only (hucenrotia-ai, 2026-12-09: show mode, two rounds); never run on the real arm yet. Do a dry run on the real stack first.**

## Use (right arm, single-arm stack; left uses the same frame/group/servo names)
```
export ROS_DOMAIN_ID=<the stack's id> ROS_LOCALHOST_ONLY=<as the stack>
python3 tools/tcp_pivot_assist/pivot_pose_assist.py --session ~/dual_arm_calibration/tcp_right_20261209 --drop 3,7,8   # dry run
python3 tools/tcp_pivot_assist/pivot_pose_assist.py --session ... --drop 3,7,8 --execute                              # moves
```
`--r-tool0=-45.8,-90.3,102.1` (with `=`) instead of `--session`. Defaults: hover 20 mm, stop-above 10 mm,
max joint velocity 0.10 rad/s (hard cap 0.15, rejected above), accel <= 0.4 rad/s^2, poses = all not within 15 deg of a
captured (non-dropped) session pose. Start with the tip seated in the dimple.

Cycle per pose (each step needs `y` + Enter): LIFT (straight up) -> ROTATE (about the hover point, 2 deg waypoints,
tip stays at the hover point) -> DESCEND (to stop-above). Then lower by keyboard, seat, Capture, Enter. Any key during
a motion cancels it and ends the run. Declining the LIFT prompt skips the pose; declining later prompts stops the run.
Each phase is re-planned from the real arm state right before its prompt.

## Show mode (`--show N`): look at whether a TCP is right, no teleop
Purpose: see by eye whether a TCP value is right. The arm goes to N (1..8) knife orientations (tilt `--show-tilt-deg`,
default 25, allowed 10..35, tilt azimuths spread over 360 deg) above the session's dimple and stops `--stop-above-mm` above
it, commanded with the TCP to show. With a correct TCP the real blade tip is straight above the dimple at every
orientation; with a wrong one it visibly misses (several mm). Run it twice, once per TCP:
```
python3 tools/tcp_pivot_assist/pivot_pose_assist.py --session ~/dual_arm_calibration/tcp_right_20261209 --drop 3,7,8 --show 4 --r-tool0=-42.069,-89.590,104.551   # old TCP
python3 tools/tcp_pivot_assist/pivot_pose_assist.py --session ~/dual_arm_calibration/tcp_right_20261209 --drop 3,7,8 --show 4 --r-tool0=-46.6,-90.3,103.5     # new candidate
```
Add `--execute` to move (dry run without). `--execute` stops/starts Servo around each pose and refuses to start if
the Servo services are missing; when the stack runs without Servo (`run_teleop:=false`), add `--no-servo-control`
(mock 2026-12-10: refusal without it, full pose with it). `--session` is required (the dimple point c comes from its fit);
`--r-tool0` is the TCP to show (default: the session's own fit); both are printed. The target is c, not the current
pose; the start check needs the tip (computed with the shown TCP) within 10 mm sideways of the dimple, at most
hover + 5 mm above and at most 5 mm below c (after a pivot session the tip is still seated, so no teleop is needed).
It is re-checked before every pose and before the final lift. The 3 mm "seated" check of the
normal mode does not apply. Per pose: ONE `y` confirmation, then LIFT, ROTATE, DESCEND with the normal machinery and
safety gates (abort key, end check). The phases run exactly as printed and confirmed when the arm is where the plan
starts (joints within 0.02 rad); otherwise the phase is re-planned from the real state, and a re-planning failure after
the LIFT stops the run. Each pose prints a PREDICTION
(sideways / higher / lower) of where the real tip will stop if the session's own pivot is right (0.0 when the shown TCP
is the session fit); compare it with what you see. After a pose: Enter = next, `s` = stop. At the end a LIFT to hover
is offered so the arm ends in the air. Show mode never captures, never updates the dimple position and never writes a file.

`--stop-above-mm` stays at its default 10 in these commands (do not pass 6): 9-10 mm is needed to get 4/4 show poses
in mock, because at tilted orientations the blade box (not the tip) must stay >= 1.5 mm above the block rim, so a lower
stop height makes the tilted candidates unplannable.

Which poses plan depends on the posture the arm is seated in. Before anything moves, the tool plans the whole sequence
from the current state in the order 0/90/180/270 deg and, if that plans fewer than N, also 0/270/180/90, and uses the
order that plans more (`--show-dir 1|-1` forces one). Mock, seated at session pose 1: forward 3/4, reversed 4/4. If
both plan fewer than N, try `--show-tilt-deg 20` (in mock it planned 4/4 seated at pose 1 but only 2/4 at pose 6; the old TCP still
misses 3.9-4.7 mm). Mock, round 3: seated at session poses 1/2/3/4/7 gave 4/4, pose 6 only 1/4 (re-seat nearer pose 1). Show mode
refuses to start when joint1 is more than 15 deg from the session's first pose (in mock, seated at session pose 5 or 8
nothing could plan): seat the tip again with a posture nearer pose 1. Always do the dry run from where the arm really is. `--ref-tip-offset-mm` moves the reference tip (the session fit) along
the knife for the PREDICTION; use `--ref-tip-offset-mm 1.6` for the right-arm session.

## Safety design
* `/compute_cartesian_path` with `avoid_collisions`, `fraction` must be exactly 1.0, joint jump <= 0.1 rad, joint6 travel
  <= pi, joint1 within 15 deg of the session's first pose; otherwise the pose is skipped (never a partial path).
* Own re-timing (trapezoid in joint space) before `/execute_trajectory`; after each motion TF is compared with the goal
  (tip 3 mm, 1.5 deg) or the run stops.
* Servo: `stop_servo` before the first motion of a pose cycle, `start_servo` after the DESCEND (so the operator can jog)
  and in the exit handler. NOT pause_servo: Humble's unpause resumes from the pre-pause joint state and would jump the arm
  back (scan_results/dual_arm_stack_20261014/teleop/results/servo_pause_vs_stop.txt). `--no-servo-control` only when no teleop runs.
* Pivot block in the planning scene (`pivot_block`, removed on exit): top at the rim (1.5 mm above the dimple bottom),
  conservative 124 mm square, 45 mm deep unless `--block-yaw-deg` gives the real shape (riser, bosses, flange; dimple 3
  at the +x end of the block). It is added only after the LIFT (the seated blade box overlaps the rim by design).
* The knife axis is the real one (-0.5, 0, 0.866 in igus_tool0), not r/|r| (the `tcp_pivot.coverage` bug).
* Assumes base_link +Z is up.

## Tests
`cd tools/tcp_pivot_assist && python3 -m pytest -p no:anyio -p no:cacheprovider test`

## Mock test 2026-12-08 (right_arm.launch.py mock_hardware, domain 231) and the changes it caused
- The fixed POSE_PLAN poses are mostly unreachable from a real pivot posture (IK only on the other j1
  branch, ~170 deg away). Default is now ADAPTIVE: candidates (tilt 18/26/34 deg x 12 directions x roll
  -90..90) at least `--min-sep-deg` (20) from every captured pose, tried nearest-first; roles: fit until 8
  kept fit poses, then validate until 4. `--poses` keeps the old fixed-plan mode.
- KDL Cartesian rotation about the tip failed for most targets (wrist singularity / branch flips), so ROTATE
  is a joint-space move to the IK of the target by default (`--rotate-mode joint`): every ~2 deg sample is
  collision-checked (/check_state_validity) and the tip must stay >= `--min-air-mm` (10) above the dimple;
  hover default 20 mm. LIFT and DESCEND stay straight Cartesian lines.
- ABORT: Humble move_group IGNORES the ExecuteTrajectory cancel (the arm finished a 6 s rotation after the
  key). Abort now publishes "stop" on /trajectory_execution_event (stopped 0.09 s after the key in mock), with a
  hold point to the JTC topic as fallback. Same path for Ctrl+C and any exception during motion.
- Start refuses unless the tip is seated (< 3 mm from the session's dimple). After a capture, a tip > 3 mm from
  the dimple keeps the previous dimple position (warning) instead of drifting.
- Retiming uses 95 % of the limits (measured peak 0.101-0.106 rad/s at 0.10 before).
- Verified in mock: 7 poses planned in ~11 s; full 7-pose execute; key abort; Ctrl+C abort; decline at the
  first prompt (pose skipped) and mid-cycle (run stops); Servo stop/start: no motion for 6 s after restart and
  jogging works afterwards; pivot_block removed after the run.
