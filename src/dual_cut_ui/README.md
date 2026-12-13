# dual_cut_ui

Operator web page for the dual-arm carton cutting cell: look at the cameras, detect the carton, plan the two-arm cut,
check the result, arm the cell and cut. One page, big fonts, same look as the calibration UI. It only talks to
`/dual_cut_coordinator` (services, parameters, topics) and to the two trajectory controllers' cancel service. It never
publishes a motion command itself.

## Launch on the real cell

```bash
source /opt/ros/humble/setup.bash
source ~/igus_rebel_ros2/install/setup.bash
source ~/igus_rebel_ros2/install_ui/setup.bash        # this package, built separately (see Build)
# Detect uses the DetectBox action; that interface only exists in the box-seam-detection install, so source it last:
source /home/farhan/orca/workspaces/igus_rebel_ros2/box-seam-detection/install/setup.bash
ros2 launch dual_cut_ui dual_cut_ui.launch.py camera_domain_id:=11     # real cell: run in the dual stack's environment (domain 12)
# the log prints   dual-cut UI: http://127.0.0.1:8096/?token=...   (a new token at every start)
```

Open exactly that URL (the token is moved into the browser's sessionStorage and removed from the address bar). The server
listens on 127.0.0.1 only and has no bind-address option. Add `&view=present` for the read-only projector view (advanced
controls hidden, cameras bigger, Software stop still there).

Launch arguments: `port` (8096), `snapshot_file` (default `/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json`),
`detect_mode` (`action`, the default, or `command`), `detect_action` (`/box_seam_detector/detect_box`), `detect_timeout_s` (300),
`schedule_mode` (`sequence`; empty = leave the coordinator's value alone), `detect_cwd` (command mode; default
`/home/farhan/Downloads/seam_handoff_20260908/scripts`), `detect_output_dir` (default
`/home/farhan/Igus_rebel/outputs/rgbd_captures`), `detect_command` (command mode: ONE string, split like a shell would, never run through a
shell; empty = `python3 capture_and_query_depth.py --autolabel-v2 --allow-needs-review --allow-cut-blocked --output-dir <detect_output_dir>
--planner-output-json <snapshot_file> --target-frame base_link`), `cameras` (`name=/topic,...`, empty = the six default
CompressedImage topics), `plan_timeout_s` (300). If you pass your own `detect_command`, keep its `--planner-output-json` equal to
`snapshot_file`. In action mode `detect_command`, `detect_cwd`, `detect_domain_id` and `camera_localhost_only` do not apply to Detect
(the goal goes out in the UI's own ROS domain; `detect_output_dir` is still used to find the overlay). Other node parameters: `control_grace_s` (10), `camera_small_width` (320), `camera_large_width` (960),
`camera_jpeg_quality` (70), `camera_domain_id` / `detect_domain_id` (-1), `camera_idle_s` (10), `coordinator` (`/dual_cut_coordinator`), `log_file` (`~/.ros/dual_cut_ui/dual_cut_ui.log`, rotating; empty = stderr only),
`placement_limits` (JSON object overriding the thresholds of the information-only placement pre-check, see below; empty = defaults; a bad value stops the UI at start).

Link to the VLA UI (display only): the UI writes its token URL to `url_file` (default `~/.cache/dual_cut_ui/url`, 0600, removed on exit; empty = do not write) and, when `vla_ui_url_file` (default `~/.cache/vla_hub/url`, written by `tools/vla_hub`; empty = no link) holds a valid `http://127.0.0.1:<port>/?token=...` URL, shows a "Cut | VLA" switch in the header (also in the presenter view) that opens the VLA UI in a new tab. A failure to write the file is only a log warning.

## What the buttons run (the operator's hand commands)

* **Detect** (`detect_mode:=action`, default) sends the goal of
  `ros2 action send_goal --feedback /box_seam_detector/detect_box compal_box_msgs/action/DetectBox "{dry_run: false}"`
  (`dry_run false`, `max_attempts 0`, both `allow_*` flags false). The job log shows `send_goal ... DetectBox {dry_run: false}`, every
  feedback as `[stage] attempt N: message`, and the result (status, reason, reasons, cut_permission, snapshot_path, attempts, elapsed).
  The step succeeds only if the result says `success` AND the snapshot file really was written during the job and is usable (the same
  check as command mode). A goal the detector rejects (busy) fails with `detector busy / goal rejected`; no action server within 5 s
  fails with `detector action server not available (is box_seam_detector running?)`; no result within `detect_timeout_s` cancels the goal.
  The interface is imported lazily: if `compal_box_msgs.action.DetectBox` cannot be imported (box-seam-detection install not sourced) the UI
  logs an error at start and the Detect step fails telling the operator to
  `source /home/farhan/orca/workspaces/igus_rebel_ros2/box-seam-detection/install/setup.bash`. `detect_mode:=command` runs the old subprocess
  (`detect_command`) exactly as before. **Cancel detect** and **Software stop** cancel the goal.
* **Plan** first sets `ros2 param set /dual_cut_coordinator schedule_mode sequence` (`schedule_mode`; the job log shows
  `param set /dual_cut_coordinator schedule_mode sequence`), then calls the coordinator's `plan`. If the set fails, Plan fails with the reason
  and `plan` is not called.
* **Enable execution** sets `execution_enabled` and `execute_phase_a_enabled` true and nothing else (phase B is not used by a sequence plan).
  Every way back to off (switch off, Software stop, run end, UI start / stop, a raced or unconfirmed enable) writes ALL THREE gates false.
  The page's Cut check reads back the two enable parameters, and it blocks Cut when the retained plan is a `phases` plan while
  `execute_phase_b_enabled` is false (only phase A would run: plan again).

## Cameras and detector in another ROS domain

On the real cell the cameras (`rebel_cameras`) run in ROS domain 11 and the dual stack with the coordinator in domain 12. Start the UI
in the dual stack's environment (domain 12) and give it `camera_domain_id:=11`:

* The coordinator, controller manager, parameters and Software stop always use the UI node's own domain.
* With `camera_domain_id >= 0` and different from that domain, `main()` creates a second rclpy context in that domain with the node
  `dual_cut_ui_cameras` (own executor thread). It ONLY holds the lazy CompressedImage subscriptions (no services, clients, parameters
  or timers; no parameter services and no rosout publisher; rclpy itself still creates its idle `/parameter_events` publisher). It is
  shut down last, after the main node's work (gates closed first). The log says `cameras read from ROS domain N (read-only)`.
* `detect_domain_id` (default -1 = `camera_domain_id` if set, else inherit) sets `ROS_DOMAIN_ID` in the detector subprocess (a copy of
  the environment; `ROS_LOCALHOST_ONLY` stays as inherited). The job log shows `(cwd X, ROS_DOMAIN_ID N)`.
* **ROS_LOCALHOST_ONLY (to verify on the real machine):** the cameras run with `ROS_LOCALHOST_ONLY=1`, the dual stack with 0. The UI
  process has ONE `ROS_LOCALHOST_ONLY` for both contexts; it must be the dual stack's value (0). A process with 0 is expected to still
  see the localhost-only (1) participants on the same host, so the camera context should reach domain 11. Not yet verified.
* Values must be -1 or 0..232 (Fast DDS limit); anything else stops the UI at start.

## Inspection: photographing the cut (BEFORE / AFTER)

The **Inspection** tab runs `tools/cut_inspection/capture.py` (see its README: it photographs the three tape lines with the knife-holder Gemini 305 of
each arm, plus one scene frame) and the truth form. **capture.py does all motion and all gating** (its own safety design, reviewed separately); the UI only
starts it with `--execute --confirm-each --no-truth-prompt --events <file>`, relays the operator's answers on its stdin (exactly what an operator would type) and
sends its latched stop. `inspection.py` (no ROS, no HTTP) is the supervisor, `core.py` holds the rules, `server.py` the endpoints.

* **Buttons.** *Inspect BEFORE* (needs a fresh snapshot: detect first; the box must not move afterwards) and *Inspect AFTER* (enabled after a finished cut in this UI
  session, or a completed BEFORE; the checkbox "cut was done earlier" lifts that after a UI restart). When a cut finishes (the coordinator leaves EXECUTING without a stop)
  the control card offers *Inspect AFTER...* automatically (it only opens the tab; nothing starts). Fields: box id (default `box_YYYYMMDD_HHMMSS`; after BEFORE it stays
  the same for AFTER, after AFTER a new one is proposed), scale (<= 0.20), views (`all` or `left_face,right_face,...`), arms, run id / recording dir (AFTER, recorded in
  session.json), *plan only* (plan + previews, no motion, no motion switch needed). A box that already has images for that stage is refused (change the box id).
* **Prompts, on the page.** The event stream tells the page which prompt capture.py is waiting at (`move_confirm_once` = the typed `MOVE` of real hardware; `per_move` = the
  empty-line-moves prompt, shown with the planned view PNG (yellow = tape line, green = must be in the picture, red = knife), the move's max joint change and duration;
  `ack_unconfirmed`). **MOVE and every per-move go need the hold-to-confirm** (1.5 s, the page sends `hold_ms`; the server refuses `hold_ms` < 1000: a guard against clicks, not a
  security boundary) **and the UI-local *Enable inspection motion* switch ON** **and every coordinator execution gate OFF** (fresh read-back) **and a live IDLE/PLANNED coordinator** at that moment. Skip, Quit and Cancel need no hold. Only the *currently pending*
  prompt (by its id) can be answered, once; anything else is refused and nothing is written. capture.py then re-runs ALL its own gates after the Enter, as always.
* **Two separate switches (the cut must never be armed during an inspection).** *Enable inspection motion* is UI-local server state (`POST /api/inspection/motion`): it writes nothing to the coordinator, uses the same
  confirm dialog as the cut's switch, and goes OFF by itself when the inspection ends, on STOP (also when nothing runs), on Software stop, on UI shutdown, and at UI start (it starts off). It cannot be enabled while a coordinator gate is ON.
  The cut's *Enable execution* (writes `execution_enabled` + `execute_phase_a_enabled`) is **refused while an inspection runs** (switching it off is always allowed). **Starting an inspection (also plan only), enabling the inspection switch and every MOVE/go
  are refused while `execution_enabled`, `execute_phase_a_enabled` or `execute_phase_b_enabled` reads back true** (the live parameter poll the UI already tracks). If that read-back is unknown or stale: refused when the job is real
  (`inspection_real:=true`), a logged warning on mock. The inspection never writes the coordinator's gates. Switching the inspection switch off in the middle is a soft pause (further go/MOVE refused).
* **Mutual exclusion (inside the UI).** An inspection starts only if no detect/plan job runs, no execute request is in flight (the same lock as Cut and Plan), the coordinator status
  is live, not latched and IDLE or PLANNED, no cut runs, and no other inspection runs (one job at a time). While it runs, Cut, Detect, Plan and Rearm are refused ("an inspection is running").
  There is no hard lock against other programs (capture.py itself only watches `/dual_cut_coordinator/status`): do not start a coordinator cut or teleop from elsewhere meanwhile.
* **STOP.** *STOP inspection* (tab and control card; works from every page, no operator role, no confirm) sends SIGINT to the job's process group = capture.py's latched stop
  (its signal handler only sets an Event; its watcher cancels the goal by UUID and verifies the standstill). The top-bar **Software stop** also stops a running inspection (its "stop_job" step), on top of its coordinator stop.
  **STOP UNCONFIRMED**: if capture.py reports it cannot confirm the stop, the page shows a huge red *STOP UNCONFIRMED - USE THE E-STOP* banner (also in the top banners, until the next inspection starts)
  and offers *ACK* (remove the collision objects; explicit confirm) or *Keep them*. The job is never SIGKILLed by the UI.
* **Process model.** capture.py runs in its own session; its stdout/stderr go to `<out>/<box>/ui_jobs/<stage>_<time>_<n>/capture.log` (not a pipe: a dead UI could otherwise raise BrokenPipe in the tool's stop path),
  the events to `events.jsonl` in the same directory; stdin is a pipe (UI gone = EOF = capture.py stops cleanly at its prompt). **UI shutdown while a job runs:** the UI sends SIGINT first (in parallel with closing the gates) and waits
  for the tool within the shutdown budget; if it is still stopping it is NOT killed (a goal on the arm is not stopped by killing the supervisor), the log says `inspection STILL STOPPING`, and the tool finishes its own stop
  sequence alone. A launcher SIGKILL of the UI leaves the tool running to its own end (own session) with stdin closed.
* **Review fixes (2026-11-13).** (1) After a STOP request only exit code 130 / SIGINT is "stopped"; any other exit (crash, SIGKILL, error) is `stop_unconfirmed` and shows the E-STOP banner. (2) A STOP with no `move_cancelled` / end event after 5 s (`STOP_UNCONFIRMED_AFTER_S` in app.js) shows
  "STOP not confirmed after N s - USE THE E-STOP". (3) *Enable execution* and an inspection start are decided under one small lock (`_insp_start_lock`, held only for the check + flag, never across the coordinator write) plus a `_ui_gates_on` flag that stays set until the UI's off write is confirmed, so the lagging
  read-back cannot let both win; a post-write check closes the gates again if an inspection appeared. (4) **Orphans:** a marker `<out>/.ui_inspection_active.json` (pid, process group, /proc start time, script, events path, box, stage) is written when capture.py starts and removed when it is reaped. At UI start a marker whose
  pid, start time, command line (contains the recorded capture.py) and process group all match is a running ORPHAN: it blocks Enable execution, Cut, Detect, Plan, Rearm and new inspections, the page shows a banner with *Stop orphan inspection* (`POST /api/inspection/stop_orphan`; SIGINT to exactly the recorded process group after re-verification; Software stop does the same). When it ends the
  marker goes and the page reports its exit code from its last `final` event. A stale marker (dead pid, reused pid, wrong command line / group, unreadable) is removed with a log line. An orphan has no stdin (EOF at its next prompt = it stops itself cleanly) and the UI never answers for it. (5) An execute-mode inspection marks the retained plan stale: Cut is refused ("arms were moved by an inspection after this plan: plan again")
  until the coordinator holds a new plan (plan_seq changes or the plan is dropped). `answer` requires the `job` id; `recording_dir` must be a normalized absolute path below the home directory, the dataset root or /media.
* **Mock or real.** The UI cannot tell which hardware the stack drives; it is told: launch argument `inspection_real:=true` adds `--real` to capture.py (real cell), default false (mock). capture.py cross-checks with the controller manager
  and refuses real hardware without `--real` and `--real` on mock. `camera_domain_id` / `camera_localhost_only` are passed as `--camera-domain` / `--camera-localhost-only`; `ROS_DOMAIN_ID` of the tool = the UI node's own domain.
  Other launch arguments: `inspection_enabled`, `inspection_dir` (default `tools/cut_inspection` of the checkout), `inspection_out` (default `/media/farhan/My Passport/igus_nvidia/cut_inspection`; must exist = drive mounted),
  `inspection_allow_unmounted` (mock tests only). The snapshot passed to capture.py is the UI's `snapshot_file` (the one Detect writes).
* **Truth form.** After an AFTER stage (or *Record truth for this box*): per line (top_seam, left_face, right_face) "fully cut?" yes / no (uncut stretches `START-END` mm, comma separated, `all`) / skip, length (prefilled from session.json) and note.
  The server validates with `truth.py`'s own functions (inside the line, sorted, non-overlapping, ...) and writes `truth.json` atomically; an existing file needs an explicit overwrite and is kept as `.bak-<time>`.
* **Images.** Thumbnails and planned views come from `GET /api/inspection/image` (read-only, token, only `.png`/`.jpg`, confined to the box directory: no `..`, no absolute paths, no symlink out of the box, box dir must lie in the dataset root).

HTTP (all need the token; POSTs a local Origin; `/api/inspection/*` is a second whitelist, separate from `/api/action`): `POST /api/inspection/start` (operator) body `{stage, box_id, views?, arms?, scale?, execute?, distance?, run_id?, recording_dir?, overwrite?, assume_cut_done?}`;
`POST /api/inspection/answer` (operator) `{job?, prompt_id, answer: move|go|skip|quit|ack|decline, hold_ms?, confirm?}`; `POST /api/inspection/motion` (operator) `{enabled}`; `POST /api/inspection/stop` (any page, also switches the motion switch off); `GET /api/inspection/events?since=<event seq>&log_since=<log index>`
(the event stream, see `tools/cut_inspection/cin_events.py`, and the log); `GET|POST /api/inspection/truth`; `GET /api/inspection/image?box_id=&path=`. `/api/state` carries `inspection` (job, pending prompt, blockers, after offer).

### Mock UI session (for a browser test)

Fake capture process, no ROS at all (looks at the page, answers prompts, plans previews are 1x1 PNGs):

```bash
cd ~/igus_rebel_ros2/src/dual_cut_ui/test
ROS_DOMAIN_ID=208 ROS_LOCALHOST_ONLY=1 setsid nice -n 19 python3 stub_backend.py --port 8297 --workdir /tmp/dual_cut_ui_stub \
    --inspection-out /tmp/cut_inspection_ui_ds --inspection-fake --inspection-allow-unmounted > /tmp/dual_cut_ui_stub.log 2>&1 &
grep -o 'http://[^ ]*' /tmp/dual_cut_ui_stub.log          # the token URL; a new token at every start
```

Open exactly that URL in the browser (`http://127.0.0.1:8297/?token=...`): the page moves the token into sessionStorage and removes it from the address bar; the first page that polls becomes the operator.
Stop it with `kill -INT -<pgid>` (record `$$` inside the session, never a name pattern). With `--inspection-fake` an execute run is quick (0.3 s per "move"), `FAKE_MODE=slow` in the environment makes a move last 30 s (to try STOP),
`FAKE_MODE=unconf` ends a STOP unconfirmed (banner + ACK).

Real `capture.py` against the dual mock stack (arms on 207, mock cameras on 208, no real hardware; check `ros2 node list` is empty on both first):

```bash
S='source /opt/ros/humble/setup.bash; source ~/igus_rebel_ros2/install/setup.bash'
setsid bash -c "$S; export ROS_DOMAIN_ID=207 ROS_LOCALHOST_ONLY=1; exec ros2 launch rebel_dual_table_description dual_table.launch.py hardware_protocol:=mock_hardware" > /tmp/dt.log 2>&1 &
sleep 12
setsid bash -c "$S; export ROS_DOMAIN_ID=207 ROS_LOCALHOST_ONLY=1; exec ros2 launch rebel_dual_table_moveit_config move_group.launch.py hardware_protocol:=mock_hardware use_gui:=false allow_trajectory_execution:=false" > /tmp/mg.log 2>&1 &
setsid bash -c "$S; export ROS_DOMAIN_ID=208 ROS_LOCALHOST_ONLY=1; exec python3 ~/igus_rebel_ros2/tools/cut_inspection/mock/mock_cameras.py --cameras left,right,scene --coordinator none" > /tmp/cam.log 2>&1 &
setsid bash -c "$S; export ROS_DOMAIN_ID=207 ROS_LOCALHOST_ONLY=1; exec python3 ~/igus_rebel_ros2/tools/cut_inspection/mock/mock_cameras.py --cameras '' --coordinator idle" > /tmp/coord.log 2>&1 &
setsid bash -c "$S; export ROS_DOMAIN_ID=207 ROS_LOCALHOST_ONLY=1; cd ~/igus_rebel_ros2/src/dual_cut_ui/test; exec python3 stub_backend.py --port 8297 \
    --inspection-out /tmp/cut_inspection_ui_ds --inspection-allow-unmounted --inspection-camera-domain 208 \
    --snapshot-source ~/igus_rebel_ros2/scan_results/bt_hcut_20261111/run/seam_3d_base_link.json --run-s 4" > /tmp/ui.log 2>&1 &
```

(Wrap each `setsid bash -c` with `echo $$ > /tmp/<name>.pgid;` before `exec` to be able to stop exactly that group later.) The stub replaces only the coordinator (status, plan, execute, gates);
capture.py is the real tool, its interlock reads the mock coordinator status on 207. Planning of the first view takes about 30 s; a move lasts 20-60 s on the mock. Test order: *Detect & plan*, *Enable execution*, *Cut* (the stub run lasts 4 s, then the
"Inspect AFTER" offer appears), or simply *Detect only* -> *Enable inspection motion* -> *Inspect BEFORE* (the cut's Enable execution must be off).

### Real-cell session

Only with the operator's approval for real motion (see `tools/cut_inspection/README.md` for the cell prerequisites: dual stack on domain 12, cameras on 11 with `wrist:=true right_wrist:=true`, drive mounted; verify the domains first).

```bash
cd ~/igus_rebel_ros2 && source /opt/ros/humble/setup.bash && source install/setup.bash && source install_ui/setup.bash   # install_ui built as in "Build and test"; the new inspection.py needs a rebuild unless it was built with --symlink-install
source /home/farhan/orca/workspaces/igus_rebel_ros2/box-seam-detection/install/setup.bash                 # DetectBox, sourced last
export ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0                                                              # the dual stack's environment
ros2 launch dual_cut_ui dual_cut_ui.launch.py camera_domain_id:=11 camera_localhost_only:=0 inspection_real:=true
```

Sequence on the page: place the box -> *Detect & plan* -> (cut as usual) ... or *Inspect BEFORE* straight after Detect: *Enable inspection motion* (confirm; the cut's *Enable execution* stays OFF), *Inspect BEFORE*, planning (about 30 s), then per move look at the planned view, hold *HOLD TO MOVE* once
(the typed `MOVE`), hold *HOLD TO GO* for each move (the arm moves, photographs, returns home); the inspection switch goes off at the end. After the cut: *Inspect AFTER* (same box id), then the truth form.
First real run: `views` = `left_face`, arms `left`, scale 0.10 (as in the cut_inspection README). **Unverified on the real cell:** everything on this page with real hardware (mock only so far), `--real` through the UI, the real HardwareState path.

## Build and test (do not build into the main build/ install/ while the robot runs)

```bash
cd ~/igus_rebel_ros2 && source /opt/ros/humble/setup.bash && source install/setup.bash
nice -n 19 colcon build --packages-select dual_cut_ui --build-base build_ui --install-base install_ui --parallel-workers 4 --symlink-install
nice -n 19 colcon test --packages-select dual_cut_ui --build-base build_ui --install-base install_ui && colcon test-result --test-result-base build_ui/dual_cut_ui --verbose
# or directly (no ROS runtime needed except for two import tests that skip without rclpy):
cd src/dual_cut_ui && python3 -m pytest -p no:anyio -p no:cacheprovider test/
```

## What the page does

The page is a fixed viewport grid (it never scrolls; designed for 1920x1080 and 1366x768): top bar, cameras on the left, on the
right a compact control card (Detect & plan, step rows, Enable execution, Cut, the last action's reply) above a result card whose
body scrolls inside itself.

* **Top bar (always visible):** the red **Software stop**, the coordinator state pill (IDLE, PLANNING, PLANNED, WAITING (barrier),
  EXECUTING, STOPPED with the stop reason, COORDINATOR OFFLINE when no status arrived for 2 s), controllers L/R and hardware L/R,
  execution on/off, joint-state age, minimum cross-arm distance, snapshot age with the time left, and who is the operator. A value
  that is stale (coordinator offline, read-back older than 3 s) is shown grey with "?", never as good news.
* **Cameras (left):** one large tile and a strip of small tiles; click a small tile to swap it into the large one. For the scene
  camera "Show detection" swaps in the detection overlay. A tile says "no signal" when no frame arrived for 3 s. A camera topic is
  subscribed only while a page asks for it (idle for 10 s: the subscription is destroyed). Frames are never decoded in the ROS
  callback. Small tiles poll at 2 Hz and are decoded at 1/4 or 1/8 size; the large tile polls at 8 Hz and forwards the camera's own
  JPEG untouched when it is at most 1.35x the target width (no decode/encode at all). Nothing is polled while the tab is hidden.
* **Control card:** *Detect & plan* runs the detector (about 21 s), reads the snapshot, sets the coordinator's `schedule_mode` and calls its
  `plan` (waits up to `plan_timeout_s`); see "What the buttons run". Each step row has a short result ("Plan OK - makespan 91 s est."); the full coordinator message is in the
  Plan tab, once. *More* shows *Detect only*, *Plan only*, *Cancel detect* and *Rearm* (asks first; clears the stop latch and the
  retained plan, needs both arms at rest). **Enable execution** (confirm dialog) sets `execution_enabled` and `execute_phase_a_enabled`
  true (phase B is left alone); the page shows the values READ BACK from the coordinator (polled every second), and when that
  read-back is unknown the switch becomes "Close execution gates". The server sets all three gates (including `execute_phase_b_enabled`) false again on Software stop, when
  the UI starts, when it stops, and every time a run ends (the coordinator leaves WAITING_BARRIER / EXECUTING). **Cut** is enabled
  only when you are the operator, the coordinator is PLANNED with a retained and validated plan, the snapshot is fresh,
  controllers and hardware of both arms are active, `execution_enabled` and `execute_phase_a_enabled` read back true (and, unless the retained plan is a `sequence` plan, `execute_phase_b_enabled` too), nothing is latched and no job runs; a one-line
  reason says why it is blocked (all reasons: Plan tab). A confirm dialog repeats the plan summary; hold the red button for 1.5 s
  (letting go early cancels). The request carries the plan number shown in the dialog, and the server refuses it if the coordinator
  now holds a different plan. The server repeats all checks; the coordinator's own gates still apply on top. "Cut" means "dispatch
  accepted". While a run is active the card shows the phase and elapsed vs planned seconds. The line under the buttons always shows
  the reply of the latest action (Rearm, Enable, Cut, Take control, ...) until the next action.
* **Result card tabs:** *Summary* (KPI tiles: makespan, top cut L/R in %, min cross, snapshot age countdown, cut permission,
  placement pre-check count (information); plus the carton drawn from above, +x up and +y left, left arm on the left, with the
  seam interval each arm cuts), *Detection* (overlay image, cut permission with reason codes, placement pre-check numbers and hints;
  informational only, nothing is blocked), *Phases* (per-phase durations; a parallel phase takes the longer arm, a serial phase
  the sum; unknown mode = sum), *Plan* (the full message, schedule, last execution, all Cut blockers), *Log* (job log). If the
  coordinator no longer retains the plan (after Rearm), the result says so and the plan numbers are dimmed.
* **Dialogs never lock the page:** confirm, hold-to-cut and image-zoom dialogs are non-modal, with our own backdrop that sits
  below the top bar, so Software stop stays clickable while any dialog is open. Esc or a click on the backdrop cancels the dialog.
* **Presenter view (`&view=present`):** no buttons at all except Software stop; large state pill, larger cameras, KPI tiles, carton
  drawing and detection overlay (each fills half of the column height), and the current phase with elapsed / planned time while executing.

## Side-cut offsets (per arm)

The "Side-cut offsets" card writes the executor planning parameters `left_cut_offset_toward_m / _up_m / _end_out_m` of `/arm_left/box_h_cut_executor` and `/arm_right/box_h_cut_executor`
(mm in the UI: toward -10..15, up -8..10, end out -10..10; see the executor CONTEXT.md). Actions `set_side_cut_offsets` / `reset_side_cut_offsets` (operator only), refused while a detect / plan job,
an inspection, an execute request or a coordinator PLANNING / WAITING_BARRIER / EXECUTING run is active, or when the coordinator status is stale. Nothing moves. A change clears the executor's plan; the
UI also refuses Cut for the coordinator's retained plan until a NEW plan exists ("Plan again"). The page shows the executors' read-back (polled), not the typed values. The last applied values are
saved (with their time) to `~/.cache/dual_cut_ui/side_cut_offsets.json` (launch/Config `offsets_file`, "" = off). They are shown on the card; with `offsets_auto_restore` (default true) they ARE re-applied to an arm whenever its executor appears (UI start, dual stack restart; once per appearance, same refusals as Apply), and the operator can press "Restore saved" (action `restore_side_cut_offsets`, same refusals as Apply). The executor rejects an offset that breaks its combined-depth cap (`side_cut_max_total_inward_m`); the card shows that refusal in full. Ranges: toward -10..15, up -8..10, end out -10..10 mm. A corrupt or out-of-range file is reported and ignored.

**Blade down-angle (deg).** The card's last field writes `left_parallel_target_down_deg` (executor planning parameter, degrees, not mm; UI range 0..25, 0 = off; the executor refuses it at plan time above `left_parallel_max_tilt_deg` / the `left_varying_*max_theta_p_deg` caps, 25 by default). It tilts the side-cut blade down so it enters the gap of "wall outer" cartons. It is offered for both arms; only the LEFT arm is tested (the right reuses the left code), the right field is labelled "UNTESTED". Like top across / back up it is optional: an executor without the parameter shows "n/a", does not fail the other keys, and a non-zero value for it is refused (0 is skipped). Reset to 0 writes 0; the value is saved and restored like the others (old saved files load as 0). After a Plan the card shows the achieved angle per arm ("requested X deg, achieved min / median / max over N stations"). The coordinator does not forward the executor's plan message, so the UI subscribes to `/rosout` (reliable, volatile) and keeps the newest `angled blade: ...` line (INFO log of `box_h_cut_executor`) per arm (`ros_bridge._on_rosout`, `bridge.rosout_arm`: logger `arm_<left|right>.box_h_cut_executor`); a line older than the newest plan start is marked "EARLIER plan". When the arm holds an angle > 0, a plan is retained and no line of that plan came back, the card shows a red WARNING (angle may not have been applied: executor without the feature, no side cut of that arm in the plan, or its log not visible to the UI).

**Measured lid lift (switch "add measured lid lift to up", per arm).** A bool executor PLANNING parameter `left_cut_side_edge_lift_enabled` (default false; key `edge_lift`, written as a ROS bool parameter in the same set_parameters call as the offsets by Apply). When on, the executor adds the lid height the detector measured near that arm's side edge (snapshot field `side_edge_lift_m`) to the operator's `up` offset for the side cut, per plan: lower your manual up by about that much. It is saved/restored with the other offsets (an older saved file or request without the key = off; Reset = off), is optional like top across / back up (an executor without it shows "n/a"; turning it on there is refused, off is skipped) and the "Executor holds" read-back shows it. Read-back after a Plan: the executor logs one `side edge lift: on, snapshot lift +3.2 mm (file face left), operator up +1.0 mm, effective up +4.2 mm` line (also "snapshot has no side_edge_lift_m", "CLAMPED from ...") on `/rosout` (logger `arm_<left|right>.box_h_cut_executor`); the UI keeps the newest per arm (`bridge.EDGE_LIFT_PREFIX`, `ros_bridge._on_rosout`) and shows it under the arm, marked "EARLIER plan" when it is older than the newest plan start. When the switch is on, a plan is retained and no line of that plan came back, the card shows a red WARNING (no warning when the plan failed or was refused: the refusal text shows where plan errors show). Before planning the card shows "Lid lift in the snapshot: left +3.2 mm, right +2.1 mm" (or "not in this snapshot"), read from the planner snapshot file the UI already watches (`snapshot.side_edge_lift_mm`; contract: top-level `side_edge_lift_m: {"left": m, "right": m}`, left = the face the LEFT arm cuts, right = the face the RIGHT arm cuts). Note: saved offsets (including this switch) are re-applied whenever an executor appears when `offsets_auto_restore` is true (default), not only by "Restore saved".

## Placement pre-check (information only) and the blocked-detection switch

**Placement** (`placement.py`, shared with `tools/dual_run/check_placement.py`) never blocks detection, planning or Cut (operator decision). New 2026-11-07,
listed first: the **two-arm reach** check (`placement_advisor.py`): a wrist model of both arms' START corners (left wrist <= 0.52 m from its base at back_left, right
wrist >= 0.19 m from its base at front_right, tip guards; works for any box size from the snapshot's own corners). It gives a **warning** when the model fails
and a **note** when it passes with < 15 mm to spare, with the cheapest move / turn / both ("turn it 11 deg anticlockwise ..." / "move it 60 mm toward the arms
(-x) and 10 mm toward the right arm (-y)") or "No placement within +-250 mm / +-30 deg found". It is an estimate (92 % agreement with the planner at yaw -30..+10 of
the template, unreliable beyond +10 deg anticlockwise; `scan_results/placement_advisor_20261107/README.md`). The single-arm left-face estimate below is now
OFF by default (`left_reach_enabled`), superseded by it. From the detected
snapshot, before planning, the control card lists: a **warning** when the left arm probably cannot reach the tape band on the left face (estimate: wrist
centre of the nominal knife pose more than 552 mm from the left shoulder at the back end of the band; flags exactly t090925 and t093229 of today's 42
detections) with a hint like "move the carton about 20 mm toward -x, or turn it anticlockwise about 6 deg"; a soft **note** that the right holder may
be refused (centre x <= 0.4217 m and seam yaw <= -89.5 deg: it touched the table edge today; may be fixed once the table is in the planning scene); and a
**note** when the seam centre / yaw is outside the box in which today's detections planned (x 0.380..0.435, y -0.245..-0.171 m, yaw -92.5..-77.7 deg;
replaces the 2026-10-18 window, kept as `LEGACY_WINDOW_20261018`). All thresholds are in `PlacementLimits`; override them with the launch argument /
node parameter `placement_limits` (JSON, e.g. `{"right_table_x_max_m": 0.41, "left_reach_enabled": false}`). Details and the 42-row prediction table:
`scan_results/placement_precheck_20261022/README.md`.

**Blocked detection.** The control card shows the detection's `cut_permission` (red and large when `blocked`, with the reason codes). While the detection (or
the retained plan, `detection_blocked` in the plan report) is blocked, Cut is refused by the page and by the server until the switch **Allow blocked
detection** is on; the switch writes the coordinator parameter `allow_blocked_detection` (own parameter request, never part of the execution gates, the page
shows the READ-BACK) after a confirmation, only while the detection is blocked, the coordinator is live and no stop is latched. It goes off again by itself on
Software stop, at the end of a run, when execution is switched off, at the next Detect, at UI start and at UI stop; a racing Software stop / takeover / shutdown
always ends with it off. The coordinator's own refusal is a separate check on top (not part of this package).

## One operator at a time

The first page that polls while nobody holds control becomes the operator (a `view=present` page never does). Other pages are
read-only: every action except **Software stop** and **Take control** answers 403. A holder that stopped polling for more than 10 s
can be replaced by the next page that asks; taking over from an active holder needs a confirm (`force`).

## Software stop is NOT an e-stop

It is a software request made of independent steps that run at the same time and never wait for each other or for a running plan:
(a) the coordinator's `stop` service (holds, cancels goals on both controllers, latches STOPPED), (b) a direct cancel-all on both
FollowJointTrajectory actions, repeated at +0.5 s and +1.5 s, (c) the three execution gates set false, (d) a running detect job is
stopped (action mode: the DetectBox goal is cancelled; command mode: SIGTERM to its process group, SIGKILL after 3 s). The reply lists each step; a step that failed (coordinator absent,
no answer in 1 s) is reported in red and does not stop the others. It works from any page, including read-only ones, without a
confirm. If a step failed or the arms keep moving, use the hardware e-stop.

## Not in this UI

Hardware recovery (driver faults, controller restarts, re-activating hardware) is deliberately not here:
`ros2 run dual_cut_bringup dual_arm_recover.py recover ...`. There is also no generic service, topic or parameter access: the page can only
send the eleven whitelisted actions `take_control`, `release_control`, `software_stop`, `detect`, `plan`, `detect_and_plan`,
`set_execution_enabled`, `set_allow_blocked_detection`, `execute`, `rearm`, `cancel_job`, plus the five inspection requests `start`, `answer`, `stop`, `motion`, `truth` of `/api/inspection/*`.

## Mock helpers (MOCK ONLY, installed to lib/dual_cut_ui)

* `mock_detect.py` replaces the detector: copies a recorded snapshot to `--planner-output-json` with `acquisition_stamp_ns` = now,
  creates `<output-dir>/pipeline/<capture_id>/<run>/` with a byte-identical `planner_snapshot.json` and an overlay PNG. Refuses to
  write the real snapshot file or anything below `/home/farhan/Igus_rebel/outputs`. Use it as `detect_command` in a mock run.
* `mock_detect_action_server.py` is a DetectBox action server for action-mode Detect (`--source` recorded snapshot, `--snapshot` the UI's
  `snapshot_file`; feedback, then the snapshot copied with `acquisition_stamp_ns` = now; `--reject` answers `rejected` without writing;
  rejects a goal while busy, honours cancel). Needs the box-seam-detection install sourced (for `DetectBox`), `ROS_LOCALHOST_ONLY=1` and an
  explicit domain that is not 11, 12 or 219..232; refuses the real snapshot path.
* `test/stub_backend.py` (MOCK ONLY, no ROS context at all) serves the real page and server on a stubbed coordinator (status, plan, execute, gates, `allow_blocked_detection`)
  and writes the next snapshot of a list on every Detect, for looking at the page in a browser (`--snapshots t090925,t061508,...` from `test/data/placement_20261022.json`).
  Needs `ROS_DOMAIN_ID` set explicitly (not 11) and `ROS_LOCALHOST_ONLY=1`; listens on 127.0.0.1 only.
* `mock_camera_publisher.py` publishes the six default camera topics (only while someone subscribes). It refuses to run unless
  `ROS_LOCALHOST_ONLY=1` and `ROS_DOMAIN_ID` is set explicitly and is not 11, 12 or 219..232.

## Layout

`inspection.py` (supervisor of capture.py, truth form, confined image reads; no ROS), `core.py` (operator lock, whitelist, job state machine, execute checks, software stop, gate closing; no ROS), `bridge.py` (the
interface), `detect_action.py` (the action-mode runner with the same terminate surface as `jobs.ProcessRunner`), `ros_bridge.py` (rclpy implementation), `server.py` (Tornado, auth, endpoints), `snapshot.py`, `placement.py`,
`report.py`, `topdown.py`, `camera.py`, `jobs.py`, `auth.py`, `static/` (the page). Tests use a fake bridge; no ROS graph is needed.

## Shutdown and logging

SIGINT, SIGTERM and SIGHUP (also when they arrive during start-up) end the server loop and run one bounded sequence (at most
4 s in total, below the launcher's SIGTERM-to-SIGKILL escalation): close the three gates (first; in parallel a running detector is
sent SIGTERM and SIGKILL after 1 s, or the DetectBox goal cancelled), unsubscribe the cameras, stop the pools, then shut ROS down. Every step is logged and
flushed to stderr, to the rotating log file and to the ROS log. Look for `execution gates -> false (UI shutdown)` and
`UI shutdown finished in ...` in `~/.ros/dual_cut_ui/dual_cut_ui.log`. rclpy's own signal handler is switched off so the gates call
still has a live context.

## CPU

Per-request costs measured on this PC (one thread); the per-page totals are calculated from them, not profiled in the running UI (1280x720 q80 source): small tile 1.1 ms (decode at 1/4), large tile 0 ms
(pass-through; 6.9 ms if re-encoded). A 1920x1080 source costs 2.7 ms (small) and 3.7 ms (large, 1/2 size decode). With one page
open: 5 small tiles x 2 Hz x 1.1 ms + large 8 Hz x 0 = about 1 % of one core (was about 9 % with 3 Hz / 480 px / re-encoded large).
The only per-message work in our callback is one copy of the compressed frame (measured 2-5 microseconds); rclpy's own deserialisation of a message was not measured.

## Concurrency rules (round 4)

* **Execute and plan exclude each other inside the UI:** one lock covers Cut's checks plus the `execute` call and the start of any
  job with a Plan step. After the coordinator accepts `execute`, the status stream is watched for 3 s (or until WAITING_BARRIER /
  EXECUTING): if the coordinator's `plan_seq` is not the confirmed one, the UI issues a Software stop by itself and shows an alert.
* **Disable dominates:** an enable that raced a Software stop, a shutdown or a takeover writes the gates false again and is refused.
  Stop and shutdown never wait for an enable. After a run ends the UI keeps retrying the false write (every 1 s) until it succeeds,
  the UI closes, or the operator enabled execution again.
* **Stop dominates a rearm:** a Software stop during a rearm call makes the UI send `stop` again right after the rearm returns.
* **Stop latency:** `/api/state` is built on its own thread pool (never on the IOLoop); each cancel repeat has its own thread.
  A cancel answered REJECTED with no goal counts as a failed stop step.
* **Detector (command mode):** the whole process group gets SIGTERM, then SIGKILL after the grace, even if the direct child exited; the stdout
  reader cannot hang the job (bounded join, then the leftover group is killed).
* Actions already admitted for a page that then loses control are allowed to finish (except an enable, see above).

## Look

`static/style.css` uses the neutral grey look of the VLA hub (`tools/vla_hub`): tokens on `:root` with the hub's names, Inter and
JetBrains Mono from `static/fonts/` (served as `/static/fonts/...`, installed by `setup.py`, licences alongside), blue only for
interaction, colour only for state. The size scale stays larger than the hub's because the page is read from a distance. A change
of the look touches `style.css` only; `test_frontend_smoke.py` checks the contrast of the colour pairs and that the fonts are referenced.

## Open

* The coordinator's `~/execute` takes no `plan_seq`. The UI check (compare, dispatch, watch the status stream, stop on a mismatch)
  narrows the window but cannot close it; a full fix needs a coordinator change (`execute` carrying the confirmed `plan_seq`, refused
  if it differs).
* If a controller answers a cancel-all with no goal active using ERROR_REJECTED, a Software stop shows that step as failed even though
  nothing was moving. Check this once on the mock (idle controllers) and relax `bridge.interpret_cancel` if needed.
