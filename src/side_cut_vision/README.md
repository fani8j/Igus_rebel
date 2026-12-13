# side_cut_vision: passive side-cut camera probe (Stage A, measure only)

Measures, with the knife-holder Gemini 305 (RGB-D), where the carton top plane, the cut-side edge and the tape
seam really are, and compares them with the perception snapshot. **Nothing is corrected and nothing moves**: the
probe only subscribes (TF, `/joint_states`, coordinator status, camera topics) and publishes its own overlay image
and a JSON measurement. Plan: `scan_results/side_cut_camera_align_20261021/PLAN.md`, spec: `STAGE_A_SPEC.md`.

## What it produces

* Live, while the coordinator is `WAITING_BARRIER`/`EXECUTING` (or `--always-live`): ~3 Hz per arm,
  `/side_cut_vision/arm_<left|right>/overlay/compressed` (JPEG, 960x600, model in red, measurement in green, knife tip in
  yellow, text block) and `/side_cut_vision/arm_<arm>/measurement` (`std_msgs/String`, JSON), plus a per-frame
  `side_cut_vision/<arm>_live.jsonl` next to the cut_recorder clip.
* One **LOOK record** per still period: the arm's joints are still (max |dq/dt| < 0.01 rad/s over 0.1 s) for >= 0.3 s
  **and** the tool tip is within 40 mm of the model cut-side edge line and outside the carton. That is the
  `stabilize blade before ... side cut` dwell. Three frames of the still window are measured (two-frame agreement
  <= 1 mm, else flag `unstable`) and saved to `<clip>/side_cut_vision/<arm>_<NN>_<HHMMSS>/`:
  `color.png depth.png(16 bit) camera_info.json T_world_optical.json T_world_tip.json joint_state.json snapshot.json
  calib.yaml measurement.json overlay.png`. `<clip>` is the newest `cut_recorder` clip folder whose `clip.json` has
  `"recording": true` (and was modified in the last 30 min, so a crashed recorder does not capture it); otherwise
  `<out_dir>/side_cut_vision_<YYYYmmdd>/`.

### Convention (read this before comparing with the executor)

World = the snapshot frame = the left arm's base. Cut basis at the crossing S: `along` = edge direction back -> front,
`normal` = snapshot surface normal (up), **+`across` points OUT of the carton, for both arms**. This is the **opposite
of the executor's left-cut `cutDebugBasis` across** (`normal x along`, which points INTO the carton for the left face).
`measurement.json` carries `"across_convention": "outward"`. delta = measured - model, in mm `[along, across, normal]`,
plus `delta_yaw_deg` (edge direction in the top plane, + = turning outward as it advances) and
`tip_vs_seam` = knife tip relative to the measured crossing (`along`, `inward_from_edge` (+ inside the carton),
`below_top`).

## Real cell: how to run

Facts of the cell: the cameras run on **ROS domain 11** (`ROS_LOCALHOST_ONLY=1`); the dual robot stack and the
cut_recorder run on **domain 12** (`ROS_LOCALHOST_ONLY=0`). The probe runs in the **robot environment** (12) and reads
the cameras through a second rclpy context in `camera_domain_id` (11), the same pattern as `dual_cut_ui`.

1. The cameras must be up with both wrist cameras: `ros2 launch rebel_cameras cameras.launch.py wrist:=true right_wrist:=true`
   (domain 11). Topics used per arm: `/arm_<arm>/wrist_camera/color/image_raw`, `/depth/image_raw` (aligned to colour,
   `depth_registration: true`, 16UC1 mm), `/color/camera_info` (8 distortion coefficients, treated as rational).
2. Since 2026-11-19 the probe starts WITH the box detector: `ros2 launch box_seam_detection box_seam_detection.launch.py`
   from the camera-domain shell (11) starts the detector there and the probe in the robot domain (`robot_domain_id`
   auto = 12 when the shell is in 11, `same`, or a number, e.g. `robot_domain_id:=15` for the single-arm stack;
   `robot_localhost_only:=0|1`, `run_side_cut_probe:=false` = detector alone; `probe_setup:=left_single` (auto = same domain) = the
   tools/left_arm_single settings: arms left, always live, world base_link, no joint prefix, out `~/left_arm_single_probe`). `left_blade_tip` now defaults to the
   contact calibration `scan_results/side_cut_camera_align_20261021/blade_tip_contact_20261115/left_blade_tip.yaml`
   (`left_blade_tip:=''` = URDF TCP), so the dual stack's own probe include also measures from the blade. Only one
   probe per robot domain: a second one exits after ~2 s ("another side_cut_probe is already running").
   Starting the probe on its own still works (adds ONE process, `nice -n 10`, ~15 % of a core idle, <= 1 core live; it subscribes to the 5 MB
   colour/depth frames only while a run is live and releases them 5 s after):

   ```bash
   source /opt/ros/humble/setup.bash && source /home/farhan/igus_rebel_ros2/install/setup.bash && ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 ros2 launch side_cut_vision side_cut_probe.launch.py camera_domain_id:=11
   ```
   Launch args: `camera_domain_id` (required), `arms` (`left,right`), `left_calib`, `right_calib`, `left_blade_tip`,
   `right_blade_tip` (empty = URDF TCP, see Blade-tip calibration), `snapshot_file`,
   `out_dir`, `live_rate_hz` (default 10 since 2026-11-17, was 3; max 15), `overlay_rate_hz` (default 5: the overlay JPEG
   is made at most this often, the measurement JSON and the jsonl line for every processed frame), `overlay_context`
   (`robot`: the recorder's domain). The snapshot defaults to the executor's
   `/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json` and is reloaded when its mtime changes.

   **Speed (2026-11-17).** One core per arm at most (single-threaded; ~37 ms per side-view frame on this PC). The real
   limit was lost camera frames: the wrist 305s publish 3 MB colour + 2 MB depth at 15 fps, and with Fast DDS defaults
   most frames never arrived (bench: 4 of 15 colour, 2.5 of 15 depth per second -> 0.4 Hz probe). `rebel_cameras`
   now starts the 305 drivers with a 64 MB shared-memory transport (`wrist_shm:=true`, default;
   `config/fastdds_large_images.xml`), which delivers 15/15 to unchanged subscribers. Evidence and bench scripts:
   `scan_results/side_cut_camera_align_20261021/perf_20261116/`.
   2026-11-18: the face-plane ROI test runs on valid, non-tool points only, and the RANSAC scoring is laid out as
   hypotheses x points: ~25 -> ~20 ms per side-view frame, outputs identical on the 779 saved real frames
   (`perf_20261116/fastplane_20261118/`). 2026-11-19 (operator's call): the live probe warm-starts the face plane
   from the previous frame's OK plane (same snapshot, <= `sv_plane_warm_max_age_s` 1 s old, full RANSAC at least
   every `sv_plane_warm_full_every` 10th frame; `sv_plane_warm_start` False turns it off): ~17 ms per frame.
   Not bit-identical: on 771 real frames 0 ok/reason changes, standoff within 0.11 mm, below-edge within 0.62 mm
   (p95 0.03) of the full RANSAC, about what changing the RANSAC seed alone does (0.05 / 0.48 mm).
   `quality.side_view.face.plane_start` says which ("ransac" | "previous"). Replay passes no hint (unchanged).
3. Optional, the operator's choice: restart the recorder so that it also records the overlays and reads the cameras in
   domain 11 (the running recorder is NOT touched by this package):

   ```bash
   ROS_DOMAIN_ID=12 ROS_LOCALHOST_ONLY=0 python3 /home/farhan/igus_rebel_ros2/tools/cut_recorder/cut_recorder.py --coordinator-status-topic /dual_cut_coordinator/status --post-roll-s 5.0 --camera-domain 11
   ```
   (`--cameras` defaults now include `left_vision,right_vision`: the overlay topics in the robot domain, recorded into
   15 fps mp4s by repeating each ~3 Hz overlay until the next, so they stay in time sync with `wrist.mp4`.)

Stop the probe with Ctrl-C. It is purely additive: it has no service/action clients, publishes nothing but its two
topics per arm, and never sets a parameter (`test_passivity.py` enforces it on the source).

### Known open points for the real cell

* **`ROS_LOCALHOST_ONLY` 0/1 mix is unverified.** The cameras (domain 11) are localhost-only, the probe runs with
  `ROS_LOCALHOST_ONLY=0` (robot environment). One process makes both contexts with the same environment variable, so
  whether the probe's domain-11 context discovers the localhost-only camera publishers has not been tried on the real
  cell. If the log shows no frames (`frames: 0` in the 30 s status line, or the arm lines stay at "subscribed" with no
  overlay), fall back to `camera_domain_id:=12` only if the cameras are moved to 12, or run the probe with
  `ROS_LOCALHOST_ONLY=1` and check that it still sees `/tf` of the robot stack. The mock runs use one domain, with the
  second-context code exercised only in a separate two-domain smoke test.
* **Right arm calibration is a SEED.** There is no right hand-eye. The right arm uses the left result
  (`calib_status: seed_from_left_UNCALIBRATED`, shown as a banner on every overlay and in every JSON/record). Do not read
  right-arm numbers as measurements. Pass `right_calib:=<wrist_handeye/v1 yaml>` once it exists.
* **Left hand-eye quality.** The 2026-10-13 `result.yaml` says LOO position rms 5.2 mm (max 8.75 mm), reprojection rms
  6.6 px, not the <= 1.6 mm assumed in PLAN.md. Expect Delta along/across/normal to carry several mm of hand-eye error
  until the calibration is redone (S3). The sha256 of the calibration is recorded in every measurement.
* **Depth topic.** `depth/image_raw` is the colour-aligned depth only with `depth_registration: true`
  (`config/wrist_camera.yaml` sets it, `align_target_stream: COLOR`). A size mismatch with the colour image is reported
  as `size_mismatch`, not guessed.
* **TF.** robot_state_publisher publishes TF only when joints move (<= 20 Hz), so at rest there is no TF sample at the
  image stamp. The probe then uses the newest sample if it is within 60 ms of the image or the arm has been still for
  >= 0.2 s (`meta.tf_mode` = `at_stamp` / `latest_near` / `latest_at_rest`). It always requires a `/joint_states` sample
  within 50 ms of the image.

## Package layout

Library (pure numpy/OpenCV, no rclpy): `camera.py` (K + 8-coefficient rational distortion), `model.py` (snapshot, per-arm
carton model, cut basis), `detect.py` (top plane RANSAC, edge, seam, side plane), `crease.py`, `sideview.py` (side-view chain), `measure.py`, `overlay.py`,
`toolmask.py` (tool region from the handpiece hull projected through the hand-eye; static polygon as fallback),
`coloronly.py` (qualitative colour-only detector for recorded video), `trigger.py` (still tracker, LOOK trigger,
record-dir selection), `record.py`, `probe_core.py` (everything the node does, with an injectable TF/clock),
`synthcam.py` (synthetic RGB-D renderer, tests and the mock camera).
ROS: `probe_node.py` (`side_cut_probe`), `mock_camera.py` (`mock_side_cut_camera`, MOCK ONLY), `launch/side_cut_probe.launch.py`.

### Cut-side edge: two views (`detect.py`, `crease.py`)

* **Look-down view** (camera above the top face, October mock pose): `detect_edge` walks over the top plane and takes the
  point where the depth falls to the floor (unchanged).
* **Along-the-face view** (the real side-cut approach: optical axis ~ face normal, top edge = long straight near-vertical
  line, convex crease between the top face and the printed side face, no depth drop): `crease.py`. Chosen by
  `DetectParams.edge_method`: `auto` (default) = floor-drop first, the crease edge only when floor-drop finds nothing;
  `floor` = old behaviour only; `crease` = crease only. The crease edge has two measurements:
  *depth* = top plane x side plane (side plane fitted from the depth 4..60 mm below the top near the MODEL edge, refitted
  around the first estimate; gates: plane angle 90 +- 12 deg, inliers, rms, line inside the +-40 mm window, span >= 60 mm,
  top-plane points on the inward side) and *colour* = Canny + Hough line in a band around the projected model edge
  (tool mask applied), lifted by its pixel rays onto the top plane. Both agree (c within 1.5 mm at the span centre, yaw within
  1.5 deg) -> the depth line is the measurement; both ok but disagree -> `edge_methods_disagree`, no edge, both lines in
  `quality.edge.detail`; colour absent -> depth line kept with the note `edge_colour_not_confirmed` (in `reasons`, `ok` stays
  true); depth failed -> no edge (`edge_side_face_not_visible`, ...), a colour line alone is only logged. The deltas, yaw and
  `tip_vs_seam` then come out of the edge exactly as for the floor-drop edge (same conventions, +across outward).
  `quality.edge.method` is `floor_drop` or `crease_depth`.

### Side view (`sideview.py`; 2026-11-15)

At the real left approach stop the knife camera is ~40 mm above the top and looks horizontally into the printed SIDE
face; the top face is seen only at a grazing angle and its plane fit fails (`top_plane_low_inlier_fraction`, record
`left_01_100822`). The side-view chain measures from the side face instead (all MEASURE-ONLY, depth plus the tool mask):

1. **Face plane**: RANSAC + LSQ with the model `across` as normal prior on the depth within +-40 mm of the model face,
   10..80 mm below the model top edge, inset 10 mm from the model corners. Gives the face offset (delta across) and the
   face yaw (from the normal). Gates: >= 1500 inliers, inlier fraction >= 0.60, rms <= 2 mm, normal within 12 deg of the
   model, a-span >= 40 mm (reasons `side_plane_*`).
2. **Top edge as the boundary of the face plane**: image scanlines every 4 mm along the projected model edge, running along
   the projected model "up" direction from inside the face outward. The last run of face-plane inliers (|dist| <= 2.5 mm,
   gaps <= 4 px bridged, runs >= 10 px) ends at the edge; a tool pixel right behind it = occluded line. The boundary is
   half a pixel past the last inlier. (Opt-in `sv_ramp_enabled`, OFF since 2026-11-16: where the grazing top face follows
   with valid depth, extrapolate its deviation ramp back to zero within -8..+12 px of the last inlier. On the real
   approach hold it made the edge height drift with the number of ramp lines and doubled the frame-to-frame scatter.) Boundary pixel rays x face plane -> 3D points -> robust line in
   (a, h): the edge height gives delta normal. Gates: >= 12 points, span >= 60 mm, rms <= 1.5 mm, inlier fraction >= 0.6,
   angle to the model edge <= 10 deg (reasons `side_edge_*`).
3. **Vertical corner** (opt-in `sv_corner_enabled`, OFF since 2026-11-16: at the real approach hold the handpiece hides
   the corner or its shadow shifts it by 13-20 mm, and a corner-to-corner cut does not need along; off -> `delta_mm.along`
   null unless the seam gives it, `from_corner_reason: corner_disabled`, `quality.side_view.corner` null): the same boundary search along `a` at several depths below the edge (2..50 mm), toward
   the model corner at the end of the edge that projects into view; the largest group of rows that agree within +-3 mm
   (>= 3 rows) gives delta along. Reasons `corner_not_in_view` (end not in the image / face continues past the scan),
   `corner_occluded` (tool behind the boundary), `corner_not_found`, `corner_inconsistent`; then `delta_mm.along` stays null
   (unless the seam gives it) and `ok` stays true.
4. **Tape seam** (opt-in `sv_seam_enabled`, OFF since 2026-11-17: it never passed in 104 real approach frames and cost
   ~9 ms per frame; off: `quality.seam` null, `seam_ok` false, no `seam_*` reasons; replay `--sv-seam` switches it on):
   the existing seam detector on a top-plane patch behind the measured edge (model normal through the measured
   edge height); accepted only with confidence >= 6 (`sv_seam_min_conf`; look-down uses 1.5), else the reason
   `seam_low_confidence_side_view` and `quality.seam` keeps the candidate for inspection.

Selection (`DetectParams.view_mode`): `auto` (default) = the top-face chain first, the side-view chain when it fails
(`edge_method: floor` and a colour/depth contradiction `edge_methods_disagree` never fall back); `side` = side view first;
`top` = top chain only. `quality.view_mode` = `top` | `side` says which chain produced the result, `view.view_angle_deg`
is the angle between the optical axis and the direction into the top face (92 deg at the approach stop, 14 deg in the dual
look-down view). In `side` mode `quality.plane` / `side_plane` describe the FACE plane, `quality.edge.method` is
`side_face_boundary`, `quality.side_view` has face / edge / corner details, and `meta.top_chain_reasons` records why the
top chain failed. `delta_mm` and `delta_yaw_deg` keep their meaning (measured - model, +across outward, yaw + = turning
outward along +along; the face yaw is the yaw of the horizontal in-face direction).

**`tip_vs_carton`** (both views): knife tip vs the measured carton and, for comparison, vs the snapshot model, in mm:
`standoff_mm` (in front of the face), `below_top_edge_mm`, `from_corner_mm` (along the edge from the corner at the end in
view; + = inside the edge, - = beyond the corner; null without a corner, with `from_corner_reason`), `corner_end`.
`tip_vs_seam` is kept (side view: `inward_from_edge_mm` = - standoff).

**Height reference (pinned 2026-11-16).** In the side view every measured height is relative to the FACE EDGE: the
lower border of the exposed top-flap corrugation strip, about 3-6 mm under the real top surface (depends on the carton
type/lot). The measurement says so in `height_reference` (`face_edge` | `top_edge` for the look-down chain; also in
each `*_live.jsonl` line together with `view_mode`) and in `tip_vs_carton.measured.height_reference`;
`tip_vs_carton.measured.below_face_edge_mm` is the same number as `below_top_edge_mm` (kept under its old name for
compatibility; `tip_vs_seam.below_top_mm` likewise). The model block's `below_top_edge_mm` is relative to the SNAPSHOT
top edge, so model and measured heights differ by the strip. Do not "correct" the measured edge to the fold: a cut-height
target must be chosen against this same boundary (the left cut uses `TARGET_BELOW_EDGE_MM = -1.8`, operator 2026-11-15)
and re-checked for each carton lot.

Known limits: the edge is the face-plane boundary, i.e. the lower border of the exposed corrugated flap end (about 6 mm
wide at this view); the model/snapshot edge may be defined at the flap's fold, so a constant offset of a few mm in
delta normal is possible. Depth near the vertical corner is eroded by the stereo matching (the corner estimate can sit
~1-3 mm too far inside). Both are listed in `scan_results/side_cut_camera_align_20261021/sideview_20261115/NOTES.md`.

### Collecting real frames (`--save-live-frames-s`)

`side_cut_probe ... --save-live-frames-s 2.0 [--save-live-frames-max 200]`: OFF by default (0). While live, the probe also
saves the colour/depth pair it just measured as a record with the LOOK files (plus `tool_mask.png`, the geometry mask
the probe used) at most every N s under `<clip or out dir>/side_cut_vision/live_frames/<arm>_<NN>_<HHMMSS>/`, at most
`--save-live-frames-max` per arm and run (about 2 MB each). `side_cut_vision_replay record <dir>` re-runs any of them; the
replay now also uses the record's `tool_mask.png` (or rebuilds the hull mask from `calib.yaml` when the measurement says the
live probe used it) instead of the static polygon.

### Blade-tip calibration (`--left-blade-tip` / `--right-blade-tip`; 2026-11-15)

The URDF TCP (`xeg32_tool_tip` via TF) is known to be off. With a blade calibration (`side_cut_blade_tip/v1` YAML, one per
arm) the probe measures from the REAL blade apex seen by the wrist camera instead: `T_world_optical @ p_cam_m`
(`p_cam_m` = apex pixel `pixel_uv` deprojected at `depth_m`, in `wrist_camera_color_optical_frame`). The blade is rigid
relative to the camera, so `p_cam_m` is constant. Measure-only: no new publisher, no motion; without the flag everything
is as before (`tip_source: "tcp"`).

```bash
python3 .../probe_node.py ... --left-blade-tip /home/farhan/igus_rebel_ros2/scan_results/side_cut_camera_align_20261021/blade_tip_20261115/left_blade_tip.yaml
# (launch args left_blade_tip:= / right_blade_tip:= pass the same; empty = URDF TCP)
```

* JSON: `tip_source` (`blade_calib` | `tcp`), `tip_vs_carton` / `tip_vs_seam` for that tip, the URDF-TCP values in
  `tip_vs_carton_tcp` / `tip_vs_seam_tcp` (only with a blade), `blade_check`. Overlay: yellow crosshair = the tip used
  (the blade), small grey cross = the URDF TCP, a `blade check:` text line, banner `BLADE MOVED`.
* `blade_check` = masked NCC of the stored template (`<name>_template.png`, mask `<name>_template_mask.png`) around the
  projected apex, +-15 px: `{score, shift_px, dx, dy, score_at_expected, contrast_ratio, status, ok}`. `ok`: best NCC >= 0.55,
  shift <= 4 px. `moved` (holder knocked): best NCC >= 0.80 AND shift > 6 px AND NCC at the expected pixel < 0.45 AND
  contrast of the match like the template's (0.5..1.6) -> reason `blade_moved`, `tip_vs_carton`/`tip_vs_seam` = null
  (the TCP block stays). Anything else = `unreadable` (glare, occlusion, low score everywhere, shifts of 4..6 px): the
  values are kept and the info flag `blade_check_unreadable` is added. Thresholds are constants in `blade_tip.py`, tuned on
  the 2026-11-15 hold frames (all 317 `ok`) and synthetic shifts/glare on them (see the REPORT).
  Limit: the thin blade tip fades into a grey background (arm at home), so the check scores only 0.45-0.65 there
  (`unreadable`, not `moved`); a shift larger than 15 px is also `unreadable`.
* Records: every LOOK / live-frame record gets `blade_tip.yaml` (+ template PNGs) when the probe used one; replay uses it
  automatically (`side_cut_vision_replay record DIR [--blade-tip FILE | --no-blade-tip]`).
* Make a calibration from saved records and the operator's ruler values (offline, reads files only):

  ```bash
  python3 -m side_cut_vision.blade_tip_calib --arm left --live-frames <.../side_cut_vision/live_frames> \
      --ref-look <.../left_04_105057> --time-from 105058 --time-to 105700 \
      --ruler-standoff-mm 20.0 --ruler-range-mm 18.5 21.5 --ruler-below-top-mm 16.5 --flap-mm 4.0 \
      --out-dir scan_results/side_cut_camera_align_20261021/blade_tip_20261115 --name left_blade_tip
  ```

  (a) apex pixel: sub-pixel apex (line intersection of the blade's lower and upper-left edges) on every frame, median and
  spread; (b) `depth_m`: solved so that the blade standoff from the side-view chain equals the ruler standoff (the camera
  depth image is invalid at the blade); (c) validation: height below the face's top boundary vs the ruler's height below the
  top surface minus the exposed flap, and the depth/standoff sensitivity. `REPORT.md`, `apex_overlays.png`, the YAML and the
  template are written to `--out-dir`. The hand-eye file (path, sha256) the frames were made with is stored in the YAML
  provenance. The 2026-11-15 left calibration did NOT pass step (c); read its REPORT before relying on `below_top_edge_mm`.
* The overlay/meta calibration label is now derived from the hand-eye YAML (`<arm>_handeye_<created date>` plus `_<STATUS>`
  if not PASS, e.g. `left_handeye_20261111_WARN`); the right arm's borrowed seed stays `seed_from_left_UNCALIBRATED`.

### Tool mask

The knife body occludes the right ~25 % of the image. The mask is the convex hull of the collision geometry of the
handpiece (`igus_rebel_description/meshes/knife_c/collision`, in `igus_tool0`) clipped at 70 mm and projected through the
hand-eye and the `link6 -> igus_tool0` transform (read from TF at start, URDF constant as fallback), dilated 12 px,
plus the near-field holder block at the right image edge (x >= 1130 of 1280, no depth there). The holder and
bracket parts wrap around the camera itself (within ~70 mm) and are not projected. Every measurement records which
mask was used (`meta.tool_mask`: `hull_tf+near_field`, `hull_urdf_const+near_field`, or `static_polygon`).

## Tools

* `side_cut_vision_replay record <look_dir>...`: re-run the detector on saved LOOK records and re-draw the overlay.
* `python3 -m side_cut_vision.blade_tip_calib ...`: build the blade-tip calibration (see above).
* `side_cut_vision_replay color-only <jpg|mp4> --out-dir DIR [--at-s T ...] [--orientation horizontal|vertical]`:
  qualitative colour-only edge/seam candidates on recorded frames (the 2026-10-20 clips have no depth). No metric output.

## Tests

`cd src/side_cut_vision && python3 -m pytest -p no:anyio test -q` (also via `colcon test`). The synthetic renderer
(`test/synth.py`) uses the real camera intrinsics (8 distortion coefficients), the real left hand-eye and a real snapshot
copied into `test/data/`. Mock end to end (domain 203, one domain for robot and cameras):
`scan_results/side_cut_camera_align_20261021/mock/` (`start_mock.sh`, evidence).
