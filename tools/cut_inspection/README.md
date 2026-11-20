# cut_inspection

Dataset collection and annotation of **cut / uncut** tape lines after (and optionally before) an H-cut of a taped carton.
No automatic cut decision: the tool takes photos, the operator records the physical truth, and annotates two classes (`cut`, `uncut`).

Three tape lines per box:

| line | photographed by | reference end for mm along the line |
|---|---|---|
| `top_seam` | left arm (`left_top_seam_1[,_2]`) and right arm (`right_top_seam_1[,_2]`), from above | `seam_start` = the end nearer the LEFT arm |
| `left_face` | left arm, `left_face` | BACK end of the top edge (`back_left`), towards `front_left` |
| `right_face` | right arm, `right_face` | BACK end of the top edge (`back_right`), towards `front_right` |

Cameras: the knife-holder Gemini 305 of each arm (colour + depth aligned to colour) plus one scene Gemini 336 (`/camera`) frame per stage.

## How the views are derived (box-relative, from the snapshot)

* Frame: the snapshot frame is the dual cell's `world` (= the left arm's `base_link`).
* **Which end face is whose** (same rule as the dual stack: `side_cut_vision.model.ARM_FACE`, the coordinator and `box_h_cut_executor`):
  the LEFT arm cuts the LEFT end face (top edge `back_left -> front_left`, crossing the seam at `seam_start`), the RIGHT arm the RIGHT end
  face (edge `back_right -> front_right`, crossing at `seam_end`). The outward normal of a face is the in-plane direction carton centre ->
  crossing point (in the cell: left = +y, right = -y). The arms' side cuts run back -> front along the top edge (`back_middle_* -> front_middle_*`).
* **Tape line of an end face** = its top edge (the H's vertical bar, full back->front length ~0.31 m; the side cut covers its middle half,
  recorded as `cut_path_span_mm` in `session.json`) plus a 50 mm band below the edge on the face (`--roi-depth`), because the snapshot does
  not say where across the face the tape lies. **Assumption to check on the first real run** (look at the first `*_color.png`).
* **Top seam** = `seam_start -> seam_end` (~0.44 m) with a +-30 mm band. One shot if a single picture at <= `--distance`+0.10 m covers it with
  margin, else two shots with 15 % overlap (`span_mm` in each meta file says which stretch of the line a picture covers).
* Candidate camera poses: distances `--distance` (default 0.28 m) and -0.04/+0.06 m, face views elevated 0/15/30 deg above the face normal, seam
  views 0/15/30 deg tilted towards the arm's side, rolls 0/+-12 deg, image x along the line (both senses). Each candidate is re-centred so that the
  whole region of interest lies inside the image with 10 % margin; it is checked with the camera's real `camera_info` intrinsics (fallback
  1280x800, K = 626/640/400 when no camera is publishing, plan-only only). The knife enters from the right of the image (about 25 % of the width,
  `calib.DEFAULT_TOOL_POLYGON_PX`): poses with the whole region left of 70 % of the width and the line clear of that polygon are preferred.
  Reachability: `/compute_ik` (avoid_collisions) for the group `arm_left` / `arm_right` with the box added as collision object `cin_<session>_carton`
  (executor formula: width x depth from the snapshot corners, height = `support_depth_below_top_m`, +10 mm footprint padding) and
  `/check_state_validity`; of the feasible ones the pose closest in joints to the previous pose is taken (low tilt, knife-free first).
* Hand-eye mount: left = `scan_results/left_approach_20261111/real_handeye/run_trim/result.yaml` (WARN: 5.9 px reprojection, 3 mm consistency).
  **Right: no hand-eye exists.** The left mount is used as a seed (as `side_cut_vision` does), flagged `mount_nominal: true` /
  `seed_from_left_UNCALIBRATED` in every right-arm `*_meta.json` and in `session.json`. The right views are therefore approximate: check the first
  right pictures and add margin (`--distance 0.32`) if the line is cut off; give `--right-calib` as soon as a calibration exists.

## Tape close-ups, scene gate, alignment, 'before' and recording link (2026-11-19)

Why: in the 21 real boxes of 2026-11-16 the end-face cut only matters where the vertical tape strip on the end face crosses the knife line
(about mm 130-220 from the back end), but `<arm>_face` frames the whole 309 mm edge from 0.28 m with the holder + cable covering the right ~30 %
of the image, so two labellers could not tell whether the tape was slit; one box (084034) was photographed after the carton had moved ~40 mm and
with hands on the seam; no box had a 'before' stage; and no session knew its cut recording. All additions are views or gates; no existing gate,
prompt or STOP path changed.

* **Tape close-up views** (`cin_geometry.tape_views`, part of `--views all`, listed after the full face view): `<arm>_face_tape_front` (nearly
  face-on, tilts 0/10/20 deg) and `<arm>_face_tape_top` (looking down onto the edge, tilts 40/50/60 deg). ROI = the top edge from crossing-60 mm to
  crossing+60 mm (clamped to the edge; `Face.crossing` = `seam_start` left / `seam_end` right) + a 40 mm band below it on the face (`_top`: also a 30 mm band
  of the top surface inward, so the flap separation is visible). They carry the SAME truth line as the full face view (`line = <arm>_face`, kind `face`,
  `view_spec.extra.close_up = tape_front|tape_top`, `span_mm` in mm from the BACK end, so `truth.json` stays valid). Distance `--tape-distance`
  (default 0.20 m, refused below 0.15). The ROI must stay in the knife-free zone (left of 70 % of the image width): there is NO fallback to the "full"
  zone and no partial view; with no such pose the view is SKIPPED with the reason in the plan. Selecting a tape view raises the `cin_carton`
  collision padding to at least 0.025 m (printed; URDF / MoveIt unchanged; the blade has collision geometry in the dual model).
* **Scene gate** (before any motion, with both arms at home; also in plan-only when the scene camera is publishing): one scene frame
  (`scene_start_{color,depth}.png` in the stage dir); the 4 top corners of the snapshot, shrunk 15 mm inwards, are projected into the scene camera
  (TF + `camera_info` with the full distortion) and, for the valid depth pixels inside, the measured depth is compared with the depth of the snapshot top
  plane along each pixel ray. Needs >= 85 % of the pixels within +-20 mm and <= 2 % more than 40 mm CLOSER than the plane (something above the carton).
  Otherwise `REFUSED: carton moved since the snapshot or something is above it: re-detect / clear the cell`. On mock without a scene camera it only warns
  and records `scene_gate: "not run"`; on real hardware (and `--no-scene`) a gate that cannot run refuses `--execute`. The numbers go to the stage info
  (`scene_gate`, `scene_gate_numbers`) and to the `scene_gate` event. The same check on the FINAL scene frame never refuses (photos exist): it records
  `scene_gate_after` (+ `_numbers`) and prints a loud WARNING when it failed. **Edge-ring check** (catches a shifted carton that the inside rules tolerate): for each of the 4 top edges separately the band 10-40 mm OUTSIDE the edge
  (in the top plane) is projected; if more than 25 % of its valid depth pixels (>= 100 needed, else that ring is "not judged" and recorded, no failure) lie within
  +-20 mm of the snapshot top plane, the gate fails (`edge_rings` per edge in the result). **Assumption:** the ring must see table / fixture LOWER than the
  carton top; a fixture wall or neighbouring object at carton-top height inside that band would make the gate fail (not modelled). On the synthetic render
  the smallest failing shift is 17-18 mm along either axis in both directions (a 40 mm shift fails on all four sides).
* **Per-view alignment** (`save_capture`): the captured depth is sampled (5x5 median) at the predicted line pixels and compared with the predicted depth;
  for face views the samples are taken 15 mm BELOW the edge on the face (the edge is a depth discontinuity), seam views on the line; `alignment = {median_abs_depth_error_mm, valid_samples, samples}` goes into each image `meta.json`; a WARNING above 25 mm. Record only.
* **'before' required**: `--stage after --execute` is refused (before planning and any motion) when `session.json` has no captured view in stage `before`,
  unless `--allow-no-before` (then `before_missing: true` in the stage info). Plan-only only warns. The UI passes the flag when its `allow_no_before` is true.
* **Recording link**: in stage `after` with empty `--run-id` and `--recording-dir`, the recording whose `seam_3d_base_link.json` `snapshot_id` equals the
  snapshot's is looked up READ-ONLY in `--recordings-root` (default `/media/farhan/My Passport/igus_nvidia/cut_videos`, its `index.jsonl` + per-folder
  snapshot). Exactly one match: `recording_link` (run folder, run dir, bag, `linked_by: "snapshot_id"`) in `session.json` and, as they were empty, `run_id` /
  `recording_dir`. Zero or several matches are recorded (`matches`, `folders`) and the run continues.

## Safety design

* Plan-only by default. `--execute` moves; `--real` is needed on real hardware and is refused on mock hardware (hardware type from
  `/controller_manager/list_hardware_components`: all `mock_components/GenericSystem` = mock). The classification (kind + the components owning
  each arm's joints) is bound at the start and re-verified before EVERY send. Real hardware needs the typed word `MOVE` + Enter once
  (stdin, works without a TTY), then before each move an exactly EMPTY line (moves; a whitespace-only line does not) / `s` (skip) / `q` (quit); any other answer asks again and never moves.
* Inputs are bounded: `--home-tol` (0, 0.05] rad, `--box-padding` [0, 0.05] m, `--distance` [0.15, 0.60] m, `--roi-depth` [0.01, 0.15] m,
  `--scale` [0.01, 0.20]; all finite.
* ONE arm at a time; the other arm must stand at home (all joints within `--home-tol` of 0). Each arm returns home after its views. Moves are
  planned just before execution from the real current state.
* **Gates are re-run after the operator's Enter, immediately before the send** (`Run.final_gates`, called by `IO.execute` as `pre_send`).
  ORDER: the blocking work first (hardware re-verification, standstill wait), THEN ONE snapshot of the whole cell (12-joint state, coordinator
  status, HardwareState, standstill verdict taken at the same instant) from which everything is validated: other arm home, moving arm within
  0.002 rad of the planned start, coordinator fresh (<= 1 s on real) / not latched / IDLE or PLANNED, hardware classification unchanged, HardwareState healthy
  and advancing for the owners of BOTH arms (real, or mock with `--check-hardware-state`). The running guard's other-arm reference is exactly that
  validated snapshot.
* **Joint data is judged per joint**: every one of the 12 joints of both arms must have been received <= 0.5 s ago and be finite; standstill is
  judged only on fresh samples that cover the whole 1 s window (no gaps > 0.4 s, newest <= 0.3 s old).
* **Trajectory that is sent**: MoveIt supplies only the path GEOMETRY. Knots every ~0.1 s are sampled from the composition of a C2 cubic spline
  through MoveIt's waypoints with ONE smooth min-jerk time scaling (exact analytic position/velocity/acceleration at each knot by the chain rule). **The curve
  that is actually sent is the controller's per-segment quintic through those knots; the spline-o-min-jerk composition itself is NOT reproduced exactly
  between knots** (it is only closely approximated), so everything is verified on the per-segment quintic, not on the composition. The duration is the shortest for
  which the peaks stay at 0.95 x the strict caps (<= scale x 0.785 rad/s, <= 0.3998 rad/s^2; minimum 2 s). Verification of every segment: structure (finite,
  strictly increasing times, 6 joints), step <= 0.05 rad, joint6 travel <= pi, first/last point, 25 dense samples, and EXACT extrema (|velocity| at the ends
  and at the real roots of the acceleration cubic, |acceleration| at the ends and at the roots of the jerk quadratic). **Collision checking is sampled, not a
  swept-volume proof**: positions along the quintics at <= 0.02 rad, links checked only at those configurations. After the operator's Enter the trajectory is
  rebuilt from the gated measured state (first point at t = 0), that ACTUAL rebuilt trajectory is collision-checked (other arm at the validated snapshot state),
  then a short final gate runs right before `send_goal` (joints of both arms fresh, cell standing still, measured start within 0.002 rad of the first point, other
  arm unchanged, coordinator / hardware fine) and `execute` refuses if that gate is older than 0.5 s at the send; the running guard's reference is that final
  gate's snapshot. **The return-home move goes through exactly the same pipeline** (plan, build, quintic verification, collision check, gates).
* **Goal lifecycle** (after `tools/mocap_dataset/replay_episode.py`): the goal UUID is generated and recorded BEFORE `send_goal_async`, the stop latch
  is checked immediately before the send, and the FULL guard (below) runs from the moment of the send, including while the acknowledgement is pending
  (acknowledgement timeout 2 s; all elapsed times count from the send). EVERY exit after the send (stop, guard reason, no / late acknowledgement, exception) cancels
  that goal by UUID (repeated CancelGoal; also via the handle once there is one), decodes the terminal result (SUCCEEDED / CANCELED / ABORTED) and then verifies
  a fresh standstill of the whole cell; on real hardware the HardwareState of both arms' owners must stay fresh and healthy and its status_sequence must advance beyond a
  baseline recorded at the start of the verification, message by message with no stall > 0.3 s, for the whole standstill window (/joint_states alone can be frozen). Only that chain = "stop confirmed". The signal handler only sets a latch; a watcher thread and the
  supervision loop do the cancelling.
* **Unconfirmed stop**: if the terminal result or the standstill cannot be established, the tool prints `STOP UNCONFIRMED - USE THE E-STOP`, exits 4 and
  does NOT remove its collision objects (the operator can type `ACK` at the prompt to remove them anyway); the goal identity stays registered, so a later
  Ctrl-C keeps cancelling it. After a confirmed cancel the arm holds; there is never an automatic recovery move.
* **Running guard** (every 50 ms while a goal runs and while pictures are taken): cancels on a stop/`q`, lost or stale joint data, the other arm moving
  > 0.01 rad, the arm deviating > 0.25 rad from the plan, the coordinator status older than 1 s (real) / missing on real / publisher gone / latched / STOPPED /
  any state other than IDLE or PLANNED, and an unhealthy or non-advancing HardwareState of EITHER arm.
* **There is no hard cell-wide lock.** Nothing stops the coordinator, the UI or the teleop from being started while this tool runs: the
  interlock only reads `/dual_cut_coordinator/status`. The operator must NOT start a coordinator cut, the UI cut or any other motion while
  `capture.py` is running (and the coordinator's execution enables should stay off).
* Frames are taken only after a verified standstill: BOTH the colour and the depth stamp must be later than the standstill boundary, colour/depth must
  agree within 40 ms, supervision keeps running through the acquisition, and the cell must still have stood still from the boundary until the frames
  arrived (else the frames are discarded and the acquisition is retried once). If a wrist camera is not publishing the run is refused before any motion.
* Planning scene: this session's objects are `cin_<8 hex session id>_*`; only those are removed (at exit also on error / Ctrl-C, and only after the stop is
  confirmed or acknowledged); objects of other sessions are reported, never touched.

## Real-cell sequence

**Domains on the real machine** (as of the last HANDOFF notes; VERIFY before every run): the cameras (`rebel_cameras`) run on `ROS_DOMAIN_ID=11` with
`ROS_LOCALHOST_ONLY=0`, the dual stack (driver, move_group, coordinator) on `ROS_DOMAIN_ID=12` with `ROS_LOCALHOST_ONLY=0`. A participant with
`ROS_LOCALHOST_ONLY=1` receives nothing from the cameras, so `capture.py` reads the camera topics (both wrist 305s and `/camera`) in a SECOND rclpy context
(`--camera-domain 11 --camera-localhost-only 0`, subscriptions only); motion, TF, joint states, coordinator status and HardwareState stay on the arm domain.
Camera stamps and the standstill boundary come from the same host clock (both domains run on this machine); the checks "stamps later than the standstill
boundary" are unchanged and `meta.json` records the camera context (`camera_context`). **Before running, check the actual domains** with
`ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 ros2 topic list | grep -E "joint_states|dual_cut_coordinator"` and
`ROS_DOMAIN_ID=11 ROS_LOCALHOST_ONLY=0 ros2 topic list | grep -E "wrist_camera|^/camera"` (each must show its topics; the camera topics must NOT be
needed on 12, the arm topics not on 11).

Prerequisites (all as for a normal dual cut; operator approval for any real motion):

```bash
# 1. dual stack on domain 12 (driver + dual move_group + per-arm planners + coordinator); controllers active, arms at HOME (all joints ~0)
ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 ros2 launch dual_cut_bringup dual_cut_system.launch.py hardware_protocol:=rebel left_robot_ip:=192.168.3.11 right_robot_ip:=192.168.3.12
# 2. cameras on domain 11, wrist 305s are OFF by default
ROS_DOMAIN_ID=11 ROS_LOCALHOST_ONLY=0 ros2 launch rebel_cameras cameras.launch.py wrist:=true right_wrist:=true
# 3. the external drive must be mounted (output root /media/farhan/My Passport/igus_nvidia/cut_inspection)
```

Check first (plan only, no motion; writes `<box>/before/plan/{plan.json,preview_*.png}` - look at the previews: green = region that must be
in the image, yellow = tape line, red = knife):

```bash
cd ~/igus_rebel_ros2/tools/cut_inspection
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0
CAM="--camera-domain 11 --camera-localhost-only 0"      # i.e. e.g.: ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 python3 capture.py --stage before --box-id box_001 --camera-domain 11 --camera-localhost-only 0
python3 capture.py --stage before --box-id box_001 $CAM                  # snapshot default: the executor's external snapshot
```

Capture (box placed and detected, snapshot fresh; the box must not move between snapshot and the photos):

```bash
python3 capture.py --stage before --box-id box_001 $CAM --execute --real   # BEFORE the cut: uncut reference images
# ... run the cut (coordinator) ...
python3 capture.py --stage after  --box-id box_001 $CAM --execute --real --run-id <cut run id> --recording-dir <rosbag dir>
python3 truth.py --box-id box_001                                         # (needs no ROS; capture.py offers this at the end of the after stage)
```

`--snapshot <seam_3d_base_link.json>` if the stack uses another file; the `after` stage reuses the exact joint goals of `before` (`goals.json`)
when no top corner moved >= 5 mm, otherwise it recomputes and says so. If you do not take a `before` stage, `after` computes its own goals.
`--views left_face,right_face`, `--arms left`, `--distance 0.32`, `--scale 0.15` (max 0.20), `--confirm-each` (prompt before every move also on mock),
`--check-hardware-state` (HardwareState gate also on mock, for tests; always on for real).

Layout: `<out>/<box-id>/{before,after}/<view>_{color.png,depth.png,meta.json}`, `<stage>/scene_{color,depth}.png`, `<stage>/snapshot.json`,
`<stage>/plan/`, `session.json`, `goals.json`, `truth.json`. Depth: 16-bit PNG in mm, 0 = no data, aligned to colour. Each `meta.json` has
intrinsics, `T_world_camera` (TF FK x mount), the planned pose and the error vs it, both arms' joints, stamps, mount + nominal flag, the predicted
tape line in pixels and the view's `span_mm` along the line.

## Truth and annotation

`truth.py` asks per line: fully cut y/n; if n the uncut stretches as `start-end` mm from the reference end (table above); line length (prefilled);
note. Validation: inside the line, sorted, non-overlapping. Writes `truth.json` (`cut_inspection_truth/v1`).

Label Studio (2 classes, polygons):

```bash
bash annotate/setup_label_studio.sh                    # once: venv on the drive (.venv_ls), nice 19
# start (localhost only; NEVER run `label-studio` without `start --internal-host 127.0.0.1`: it binds 0.0.0.0) with the command it prints, then in the browser: new project, paste annotate/label_config.xml
python3 annotate/make_tasks.py --root "/media/farhan/My Passport/igus_nvidia/cut_inspection" --out tasks.json   # import tasks.json
# annotate, Export -> JSON  ->  ls_export.json
python3 annotate/check_labels.py   --export ls_export.json --root "<root>"          # annotated uncut fraction vs truth.json per line
python3 annotate/export_yolo_seg.py --export ls_export.json --root "<root>" --out yolo_cut_inspection    # cut=0, uncut=1
# truth as overlays on the photos (red = uncut, green = cut; read-only on the dataset; --out outside it):
python3 annotate/make_overlays.py --root "<root>" --out "<derived>/overlays" [--box box_...]   # <box>/{left_face,right_face,top}[_mask].jpg, overview.jpg, index.json, contact_sheet.jpg
* **Tape window (2026-11-20)**: on the side faces the tape only crosses the top edge near the middle, so only that part is labelled. Crossing = projection of the
  seam end onto the face's top edge (`cin_mask.tape_window_mm`; left: `back_left`->`front_left` with `seam_start`; right: `back_right`->`front_right` with
  `seam_end`; `after/snapshot.json`), window = crossing +-60 mm (`--tape-half-mm`, `cin_mask.TAPE_HALF_MM`) clipped to the edge. Labels = `truth.json` uncut
  intersected with the window (cut = window minus uncut); everything else on the face is "ignore" (grey dashed band "ignored (no tape)" in the overlay, no label).
  The top seam keeps its full length. A face with no snapshot / missing points is `no_tape_window` (skipped, nothing guessed). Output `<out>/labels_tape.json`
  (`cut_inspection_labels_tape/v1`: per box / line `length_mm`, `tape_window_mm` (faces) or `label_span_mm` (top), `uncut_mm`, `cut_mm`, `ignore_mm`,
  `truth_uncut_clipped_mm` = truth uncut dropped outside the window) and the same under `lines.<line>.labels_tape` in each `index.json`.
# geometry (one implementation, also used by the UI drawing tool): cin_mask.py - 12 mm band along the real line (face: depth-detected edge, else plan; top: snapshot seam snapped onto the slit when consistent)
```

The task text shows the physical truth of the line and the stretch the image covers, so the annotator knows what to expect.

## Machine-readable events and the web UI (`--events`)

`capture.py --events <path.jsonl>` additionally writes one JSON object per line (flushed per line, fresh file per run) for a supervising program; **terminal behaviour is unchanged without it, prompts are still
read from stdin** (a pipe works, no TTY needed) and the events never take part in a gate (a write failure disables the stream silently; it can never reach the motion / stop code). Implemented in `cin_events.py`; `ask()` in
capture.py wraps `io.prompt` (exactly `io.prompt` without `--events`). Every record has `seq`, `t` (unix seconds) and `event`:

| event | fields |
|---|---|
| `stage_start` | stage, box_id, execute, real, arms, views, scale, session_dir, stage_dir, pid, snapshot, run_id, recording_dir |
| `plan_view` (one per selected view) | view, arm, ok, reused / reason, preview (absolute PNG path) |
| `plan_done` | mode (`plan-only`/`execute`), kind (hardware), views_ok, skipped, plan_dir |
| `prompt` | id (increases), kind = `move_confirm_once` (typed `MOVE`, real hardware; + views) / `per_move` (+ arm, label, duration_s, max_change_deg, preview) / `ack_unconfirmed` / `truth_offer` / `truth_entry`, text |
| `prompt_answered` | id, kind, answer_class (go / skip / quit / move / ack / other; the typed text is not echoed) |
| `move_start`, `move_sent`, `move_finished`, `move_cancelled`, `move_failed`, `move_skipped` | arm, label (+ reason, stop_confirmed, error, error_rad); `move_start` = operator confirmed (gates run next), `move_sent` = all gates passed, goal being sent |
| `scene_gate` | phase (`before`/`after`), status (`passed`/`failed`/`not run`), reason, n_valid, frac_within_tol, frac_closer, median_dev_mm, thresholds |
| `capture_saved` | view, arm, dir, color (absolute PNG path), files, pose_error_mm / deg, depth_valid_fraction |
| `warning` / `refusal` | message (a `WARNING...` line / `REFUSED...` or the text of a SystemExit) |
| `stop_unconfirmed`, `ack_result` | detail / removed |
| `session_saved`, `final` | session_dir, stage, captures / exit_code (0, 1 error, 2 refused, 3 plan error, 4 stop unconfirmed, 130 stopped) |

The UI answers a prompt by writing what an operator would type: `MOVE`, an EMPTY line (go), `s`, `q`, `ACK` (`no` declines). It stops the tool with **SIGINT** (the latched stop). Use `--no-truth-prompt` with a supervisor (the truth form is in the UI).
Tests: `test/test_events.py` (15).

## Dual-cut web UI ("Inspection" tab)

The UI (`src/dual_cut_ui`, see its README: buttons, hold-to-confirm, mutual exclusion with Cut/Detect/Plan, STOP / STOP UNCONFIRMED, execution switch auto-off, truth form, path-confined images) starts `capture.py` as a subprocess in its own
session with `--execute --confirm-each --no-truth-prompt --events` (UI rule, not capture.py's: the UI refuses to start it and refuses every MOVE/go while any coordinator execution gate is ON; moves need the UI-local *Enable inspection motion* switch, which never writes the coordinator, so the cut stays disarmed during an inspection) (and `--real` only when the UI was launched with `inspection_real:=true`; `--camera-domain/--camera-localhost-only` from its camera settings). All motion gates stay in capture.py.
Per-job files: `<out>/<box>/ui_jobs/<stage>_<time>_<n>/{events.jsonl,capture.log}`.

Running it (exact commands, also in the UI README):

* **Mock session** (arms 207, mock cameras 208, the UI's coordinator replaced by `src/dual_cut_ui/test/stub_backend.py`; real capture.py): see "Mock UI session" in `src/dual_cut_ui/README.md`; evidence `scan_results/cut_inspection_ui_20261112/`.
* **Real cell** (operator approval): dual stack on domain 12, cameras on 11 as in "Real-cell sequence" above, then in the dual stack's environment
  `ros2 launch dual_cut_ui dual_cut_ui.launch.py camera_domain_id:=11 camera_localhost_only:=0 inspection_real:=true` and open the token URL it prints.

## Flap observer (`observer.py`)

A fixed LEFT-arm camera pose (knife-holder Gemini 305, the only camera with a hand-eye calibration) that looks at the 4 top flaps of a carton while the
RIGHT arm opens them: a third camera for the GR00T flap policy. Everything that moves goes through `capture.Run` (same preflight, hardware binding,
coordinator interlock, trajectory construction / verification, collision check, gates re-run after Enter, running guard, stop confirmation, session-scoped
collision objects); `capture.py`'s CLI and behaviour are unchanged (its `_main` clean-up moved verbatim into `capture.guarded`, `confirm_move` got an optional
`message`). Only the LEFT arm moves; the right arm must stand at home (capture.py's other-arm-home gate, not relaxed). Options go AFTER the subcommand.

```bash
python3 observer.py plan    [--session-id S --top 6 --distance 0.5]   # DEFAULT, no motion: ranks candidates, writes plan/plan.json + plan/preview_<rank>.png
python3 observer.py capture --rank N --session-id S [--execute [--real]]   # move to ranked pose N, photo, observer_pose.json, back home (plan-only without --execute)
python3 observer.py park    --pose <out>/flap_observer/S/observer_pose.json [--execute [--real]]   # move there and STAY (the tool exits)
python3 observer.py home    [--execute [--real]]                       # left arm from wherever it is to all-zero
```

Same motion flags / gates as capture.py: `--execute`, `--real` (refused on mock), typed `MOVE` once on real hardware, then Enter / `s` / `q` before every move
(`--confirm-each`, `--approve-all`, `--check-hardware-state` as there), `--snapshot`, `--left-calib`, `--camera-domain`, `--camera-localhost-only`, `--scale`.
`capture --rank N` after a `plan` of the same `--session-id` refuses when the ranking now puts another candidate at N (you looked at that plan's `preview_N.png`).
`park` re-checks the saved joints against the CURRENT carton and the right-arm samples before moving. `home` adds the snapshot's carton unless `--no-carton`.

**Views.** `flap_observer_views` (cin_geometry.py): kind `observer`, line `flaps`, one per elevation x azimuth (default 30/40/50/60 deg x -40..40 deg), named
`left_flap_observer_e<el>_a<az>`. Flap length = half the shorter top side (override `--flap-len`). Camera direction from the target (top centre raised by flap_len/2) =
`cos(el)*h + sin(el)*normal`, `h` = the left face's outward normal rotated about the snapshot normal by the azimuth (+ = counter-clockwise from above).
ROI = the 4 top corners pushed 20 mm outward + the same 4 raised by flap_len along the normal (flaps assumed vertical); the whole ROI must be inside the image with
the 10 % margin; distances `--distance` (default 0.50, bound [0.30, 0.80]) with offsets -0.05 / 0 / +0.08, rolls 0 / +-8 deg, never an upside-down image.

**Score** (lower = better; eligible only when the hinge samples AND the ROI edge samples have 0 overlap with the knife polygon):
`score = 1.0*res + 1.0*fore + 0.25*roll + 0.25*zone` with
`res = 1 - min(1, a/(fx/0.40))`, `a` = MIN over the 4 hinge edges of projected pixels per metre (worst-seen flap); `fore = 1 - min(fore_left, fore_right)`,
`fore_e` = projected area of the vertical open flap on hinge edge e (hinge x raised by flap_len, image parallelogram at the edge midpoint) / the area of the same flap
seen face-on at the same depth, clipped to [0, 1]; `roll = |roll|/15 deg`; `zone = 0` when the ROI lies left of 70 % of the image width, else 1.
All terms are recorded per candidate in plan.json (`score.terms`).

**Feasibility** (per candidate, in score order): IK for group `arm_left` with `avoid_collisions` (seeds: current state, then solutions found so far), joint6 /
200 deg limits as capture.py, `/check_state_validity` with the `cin_<session>_carton` object, then **right-arm clearance** and a MoveIt motion plan from the current state.
Right-arm clearance = the FULL robot state with the left arm at the candidate and the right arm at each sample (`--right-samples`, default the globs of the GR00T run logs
`real_infer_2026111[67]_*.jsonl` and `guides/*/*/real_infer_logs/real_infer_*.jsonl` on the external drive; `home` as the only value = right arm home only; nothing found = refused).
Samples = the right arm home + `q` and every `chunk` target of every log line (6 values read as `arm_right_joint1..6`; duplicates within 0.01 rad merged, farthest-point
subsampled to `--max-right-samples` 300). A sample that is in collision by itself with the left arm at home (e.g. the gripper in the carton) is judged by its contacts: only a
left/right arm contact or a NEW left-arm contact rejects the candidate; a sample invalid without any contact is excluded and listed. plan.json lists samples checked,
excluded samples, validity calls and, per sample, how many candidates it rejected (all samples are checked for every evaluated candidate, no early exit).

**Output** `<out>/flap_observer/<session-id>/`: `plan/plan.json` (all candidates with scores, status and rejection reasons, ranking, samples), `plan/preview_<rank>.png`
(ROI green, hinge lines yellow, open flap tops cyan, knife red), after a capture `<view>_{color,depth}.png`, `<view>_meta.json` (capture.py's meta), `snapshot.json` and
`observer_pose.json` (`flap_observer_pose/v1`: joints + names, `T_world_cam` / `T_world_link6` measured, K, D, size, view + candidate, snapshot path/sha/corners, mount + nominal flag, right-clearance summary).

**Flap swing boxes (`--flap-swing-margin M`, default 0.05 m, 0 = off; `plan`, `capture`, `park`).** The carton is a closed block in the planning scene, but the flaps swing outward
when opened. For each of the 4 hinges (back / right / front / left) one session-scoped box `cin_<session>_flapswing_<edge>` is added next to the carton, so it takes part in IK
(`avoid_collisions`), state validity, the right-arm clearance, the motion plans / move collision checks and `park` re-verification exactly like the carton object. Shape (`observer.FLAP_SWING_SHAPE`,
also in `plan.json` -> `flap_swing`): frame (d, o, n) = (along the hinge, horizontal outward, snapshot normal) at the hinge midpoint on the top plane; d in +-(edge length/2 + margin),
o in [-margin, flap_len + margin] (from just inside the hinge, where the flap stands vertical, to the flap folded out flat at 180 deg), n in [-0.02 m, flap_len + margin] (2 cm below the top plane:
the wall below is the carton; up to the vertical flap tip). `flap_len` = the ROI's (`--flap-len`, default half the shorter top side; `park` uses the saved pose's). No robot-link padding is added by
any of these checks (the carton has only its 1 cm footprint padding), so the margin is the only clearance. Previews draw the boxes in magenta; `plan.json` gives, per ranked candidate, the distance of
the camera origin and the link6 origin to each swing box (`swing_box_distances_m`; points, not whole links). Collision-checking against the boxes is the only effect: they do not change the ROI or the score.

**Reach limit (found with the mock model, 2026-11-18):** the left arm with the knife holder reaches few camera poses 0.5 m from the flap region; with the default
grid (azimuth -40..40) no candidate may pass. Widen with `--elevations` / `--azimuths` and read `plan.json` (`reason` per candidate); see
`scan_results/flap_observer_20261118/`. Not verified on the real cell.

## Tests and what is verified

`cd tools/cut_inspection && python3 -m pytest -p no:anyio -p no:cacheprovider test -q` (`test/test_tape_gates.py`: tape views, scene gate, alignment, 'before', recording link, padding) (geometry on two real snapshots, plan checks, gating, pairing, truth, Label Studio
export, YOLO export, label check, capture helpers, guard/gating stubs, HardwareState gate; see RESULTS.md for the count). Mock end-to-end evidence: `scan_results/cut_inspection_20261112/RESULTS.md`.
Mock-verified: planning, reachability, plan checks, execution through the FollowJointTrajectory actions, capture + file layout, pairing, interlock,
gating refusals, cancel by Ctrl-C / `q`, scene cleanup, truth, make_tasks, export. **Not verified on the real cell:** the real `HardwareState`
health path (unit-level only: `hw_owner.py` functions), real camera topics/stamps (mock images are half resolution), the tape-line assumption on
the end faces, the right camera mount (nominal), real motion of these specific poses. First real run: `--views left_face --arms left --scale 0.10`.
