# box_seam_detection — design and integration contract

The RGB-D box top-face + tape-seam detector, moved into igus_rebel_ros2 (2026-10-12) from two external repos:
`~/Downloads/rgbd_captures` (library `scripts/autolabel_v2/*`, helpers `scripts/autolabel/*`, modules of
`precision_box_detector`) and `~/Downloads/seam_handoff_20260908/scripts` (live detector `autolabel_v2_detect.py`,
orchestrator `capture_and_query_depth.py`, `query_depth_at_pixel.py`, `camera_point_to_base_link.py`,
`side_cutting_point.py`, `side_face_seed.py`, `rgbd_recorder.py`). This package is the source of truth from now on;
the external copies are frozen. Detection results must stay identical (431-capture replay + 8-capture full
orchestrator bench + blind sets).

The H-cut executor contract is unchanged: it reads `box_h_cut_snapshot/v1` from `external_snapshot_file`
(`igus_rebel_moveit_config/config/box_h_cut_executor.yaml`), checks mtime + `acquisition_stamp_ns`.

## Layout

```
box_seam_detection/
  core/            library (was rgbd_captures scripts/autolabel_v2): pipeline, config, fold_edge, seam_estimator,
                   corner_names, corner_checks, coarse, overlay, box_profiles, tape_strip, sam3_worker, sam3_daemon,
                   sam3_session, sam3_live, run (offline autolabel CLI)
    autolabel/     helpers (was rgbd_captures scripts/autolabel): depth_top, pcd, ... (only what core needs)
    pbd/           vendored precision_box_detector modules core needs (sam3_depth_fusion, plane_fit, camera_model,
                   subpixel_edge, depth_geometry, tf_transform + transitive deps), each with a provenance header
                   (source repo, path, commit). The side-tape session keeps using its own precision_box_detector.
  live/            detector.py (was autolabel_v2_detect.py; keeps --serve for the replay harness),
                   query_depth.py, base_link.py (calib ∘ driver extrinsic; no rclpy init inside library functions),
                   side_points.py, side_seed.py, snapshot.py, recorder.py (fallback capture), orchestrator.py
  ros/             detect_node.py (DetectBox action server), capture.py (depth image + CameraInfo -> cloud,
                   freshness), markers.py
launch/box_seam_detection.launch.py, config/box_seam_detection.yaml, test/
```
No `sys.path` manipulation: package-relative imports only. The SAM3 interpreter is a
parameter (`sam3_python`, env `BOX_SEAM_SAM3_PYTHON`, default `/home/farhan/igus_rebel_ros2/.venv_sam3/bin/python`);
since 2026-12-04 that is a venv in the repo root (git-excluded, COLCON_IGNORE) made with `--system-site-packages`: it
reuses the system Python 3.10 torch 2.10+cu128 / torchvision from `~/.local` and adds only transformers 5.20.2 (with
huggingface_hub, tokenizers, safetensors) and Pillow 12, plus an empty `torchaudio` placeholder because the `~/.local`
torchaudio does not load with that torch and transformers imports it eagerly. It replaced the conda `book_grasping`
env (removed 2026-12-04). Recreate with uv (from the repo root; `--no-deps` with exact pins, because uv does not count
the `~/.local` packages as installed and would otherwise pull numpy 2.x into the venv, which breaks the system scipy):
`uv venv --python /usr/bin/python3 --system-site-packages .venv_sam3 && touch .venv_sam3/COLCON_IGNORE && uv pip install
--python .venv_sam3/bin/python --no-deps transformers==5.20.2 pillow==12.3.0 huggingface_hub==2.5.0 tokenizers==0.23.3
safetensors==0.8.0 hf-xet==1.8.0 httpx2==2.14.0 httpcore2==2.14.0 click==8.5.1 idna==3.20 shellingham==1.5.4
truststore==0.10.5 typer==0.29.1`, then add the placeholder `.venv_sam3/lib/python3.10/site-packages/torchaudio/__init__.py`.
the worker/daemon are launched as files (`Path(__file__)`), so the package is installed unzipped.

## live.orchestrator API (shared by the CLI and the ROS node)

```python
@dataclass
class CaptureFiles:
    capture_id: str
    image_path: Path          # rgb png
    pcd_path: Path            # camera-frame XYZ(RGB) cloud registered to the colour camera
    manifest_path: Path       # same schema as today's captures/<id>.json (camera info, stamps, frames, extrinsic)
    stamp_ns: int             # acquisition stamp of the colour image

@dataclass
class DetectConfig:           # every option of today's capture_and_query_depth.py --autolabel-v2 that matters
    max_attempts: int = 4; retry_policy: str = "smart"; allow_needs_review: bool = False
    allow_cut_blocked: bool = False; dry_run: bool = False; rect_tol_mm: float | None = None
    sam3_python: str = ...; sam3_daemon: str = "auto"; downstream_inprocess: bool = True
    calib_file: str = "~/.ros2/easy_handeye2/calibrations/rebel_handeye_h_v2.calib"
    driver_extrinsic: str = "recorded"      # node records it in the manifest at capture time
    target_frame: str = "base_link"; side_seed: bool = True
    output_root: Path = ...                 # pipeline/<capture_id>/<run>/ outputs (as today)
    snapshot_path: Path = Path("/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json")

@dataclass
class DetectResult:
    success: bool; status: str            # accepted | rejected | blocked | error
    reason: str; reasons: list[str]; cut_permission: dict | None
    snapshot: dict | None; snapshot_path: str | None; capture_id: str | None
    seam_status: str | None; attempts: list[dict]; elapsed_s: float; pipeline_dir: str | None

def run_detection(next_capture: Callable[[int], CaptureFiles], cfg: DetectConfig,
                  progress: Callable[[str, int, str], None] | None = None) -> DetectResult
def main(argv=None) -> int                # CLI; keeps the offline flags of capture_and_query_depth.py
```

Safety rules (fail closed):
1. At the start of every run (not dry_run) the existing snapshot file at `snapshot_path` is removed (as the
   orchestrator does today), so a failed / blocked detection can never leave an older fresh snapshot behind.
2. The snapshot is written (atomic same-directory replace, as `_write_json_atomically`) only when the detection is
   accepted AND (`cut_permission.status == "allowed"` OR `allow_cut_blocked`); the snapshot JSON carries the
   `cut_permission` block (incl. any override) — the executor ignores unknown fields.
3. `acquisition_stamp_ns` = the colour image stamp; `side_tape_seed.source` matches snapshot_id + stamp; a seed
   failure quarantines as today (`.side_seed_rejected`).
4. base_link = calib ∘ driver extrinsic exactly as `camera_point_to_base_link.py` (do not switch to plain tf2).

### Multi-frame consensus (`consensus_frames`, `live/consensus.py`; NOT RUN LIVE, unit-tested with fakes)

`consensus_frames = 1` (code default) is the single-frame flow above: `max_attempts` / `retry_policy` retry a
retryable reject with a fresh capture. `consensus_frames = N` (3..5; 2 is refused) replaces that loop in live mode:
a burst captures N frames, starts each frame's detector in its own server (pool of N, worker threads, pipelined
with the next capture) and runs the downstream steps (query_depth, base_link, side points, stamp, side seed) in the
main thread, each frame into its own pipeline dir (never published). Then:

- a frame is *accepted* (staged snapshot finished, cut permission allowed / overridden) or *rejected* as a
  `measurement` reject (record `no_top_face` / `needs_review` / `mask_source_*`, stages `rectangle`, `top_size`,
  `seam`, `contract_edges`, query_depth / base_link failures, a capture dropped as retryable, cut_permission with every reason retryable) or a
  `veto` (everything else: `wrong_face_suspect`, any `raised_flap` reason (also inside needs_review), `work_area`, `multi_box`, `flap_check`, `fixed_floor`, a
  non-retryable cut reason, ANY unknown stage). One veto frame rejects the run (no new burst).
- two accepted frames agree when all four top corners are within `consensus_corner_tol_mm` (3-D) of each other,
  both seam ends within `consensus_seam_tol_mm`, and cut_permission status/override are equal. The largest pairwise
  agreeing set with >= `consensus_min_agree` frames wins; the medoid frame's own staged snapshot is published
  unchanged plus the `autolabel_v2_attempts` (one entry per frame: burst, frame, outcome, class, pipeline_dir) and
  `consensus` blocks. Geometry is never averaged.
- otherwise a new burst (at most `consensus_max_bursts`) when at least one frame was accepted; no accepted frame =
  deterministic = stop. Out of bursts: status `rejected`, reasons `consensus_not_reached(a/N accepted, g agree)`,
  `consensus_disagree(max corner x mm, max seam y mm)` and the distinct reasons of the rejected frames.
- exit 2 of any detector / step / server startup_error aborts the whole run; the servers are stopped where the
  single server is. Offline `--from-image` refuses N > 1. CLI: `--consensus-frames N`, `--consensus-min-agree`,
  `--consensus-max-bursts`, `--consensus-corner-tol-mm`, `--consensus-seam-tol-mm`; replay of saved captures
  (dry-run only): `--consensus-replay M1.json M2.json M3.json`. Node parameters of the same names
  (`config/box_seam_detection.yaml` sets `consensus_frames: 3`).

**Capture burst (NOT RUN LIVE, fakes only).** With the node as capture source, `_run_consensus` captures a whole burst first and only then starts the detectors, because detector jobs started per frame load the CPU and slowed captures 2 and 3 (0.4-0.8 s each instead of ~0.2 s). Protocol: `next_capture.burst(n, first_attempt)` returns n CaptureFiles (optional `next_capture.last_burst_timing` = per-frame `grab_s` / `write_s`); without `burst` the per-frame pipelined path is unchanged (`capture_mode=serial` in `timeline_s` and the TIMING line, `burst` otherwise; burst frames also carry `capture_write_s`). `SceneCapture.capture_burst(n, after_ns, timeout_s, abort)` grabs n distinct consecutive fresh sets first (same freshness margin, driver / node-set choice, registration prerequisites, timeout per frame and abort exceptions as `capture`), then registers / writes them in n threads; ids are assigned in grab order and the files of a set equal the single `capture` ones. Any failure raises (staged files of the other frames are removed); a `CaptureRejected` from the whole burst rejects every frame of it. Every capture is validated (manifest, uniqueness, used ids) before all n detector jobs are submitted together.

### Persistent detector servers, parallel downstream, TIMING (2026-12-01; unit-tested with fakes, NOT RUN LIVE)

- `keep_detector_servers` (node parameter, default true; CLI `--keep-detector-servers`; `DetectConfig` default
  false): when true AND the detector runs as a server AND `sam3_daemon_mode != off`, `run_detection` reuses one
  module-level pool (size `consensus_frames`, 1 single-frame; resized when it changes) instead of starting /
  stopping servers per run. The SAM3 daemon owns the GPU model, an idle server process holds none (~50 MB RAM).
  Daemon off, `keep_detector_servers=false` or server mode off = the old start per run / stop after the decision.
- Before each run, servers that are not `usable` or whose process exited are killed (process group) and replaced;
  a server failing mid-request keeps the old handling (killed, that frame one-shot) and is replaced next run.
  A run holds `_PERSISTENT_RUN_LOCK` for its whole duration (detect_node also rejects a goal while busy).
  Abort paths (`abort_autolabel_v2_server`, Ctrl-C, internal error, consensus abort with pending frames,
  atexit) kill the pool's process groups; `detect_node` spawns the pool in the background after the daemon
  warm-up (not when it failed) and stops it in `destroy_node` (a run still holding it is aborted).
- Work dir: `<output_root>/autolabel_v2_server/persistent_<pid>_<slot>`; the server writes only
  `sam3_worker.stderr.log` there (opened "w", overwritten), per-capture outputs go to the request's pipeline dir.
  Bounded; one small dir per slot per node process (the old per-run dirs grew by one per run).
- `consensus_parallel_downstream` (default true; CLI `--no-parallel-downstream`): each frame's downstream part
  (query_depth, base_link, side points, stamp, side seed) runs in that frame's worker thread right after its
  detector. Safe because every step works on per-frame files with unique temp names and the in-process mains
  only read module constants / the content-keyed scene cache; a scene rejection (exit 1) is that frame's outcome,
  exit 2 / cancel aborts the run as before. `false` = the old serial flow in the run thread.
- Timing: consensus snapshots get `consensus.timeline_s` (seconds since the run start, monotonic: per frame
  capture_start / capture_end / detect_start / detect_end / downstream_end / server = fresh | prestarted | reused
  | none, plus decision and publish_start). Every successful run prints one `TIMING consensus ...` /
  `TIMING single ...` stdout line; the single-frame snapshot is unchanged.

## ROS node (ros.detect_node)

- Action server `~/detect_box` (`compal_box_msgs/action/DetectBox`), MultiThreadedExecutor; subscriptions in their
  own callback group, the action in a reentrant group, detection in one worker (one goal at a time; a second goal is
  rejected while busy). Feedback per stage/attempt.
- Capture (`ros.capture`): subscribe to colour image, aligned depth image and colour CameraInfo of the scene camera
  (topics as parameters; defaults from `rebel_cameras/config/scene_camera.yaml`). Do NOT subscribe to the coloured
  point cloud (34 MB, driver CPU load). For each attempt: wait for a synced pair whose stamps are AFTER the attempt's
  request time (+ margin, timeout), build the camera-frame cloud from the aligned depth + colour K, write rgb png +
  pcd + manifest (same schema as today's recorder, including the driver extrinsic camera_link -> colour optical
  frame looked up from tf2 at the image stamp) under `output_root/{rgb,pointcloud,captures}`, return CaptureFiles.
  Parameter `capture_source: node | recorder` (recorder = today's rgbd_recorder path, fallback until node capture is
  validated on the live camera).
- RAM-first capture staging (`live.capture_staging`; node parameter `capture_staging_dir`, CLI `--capture-staging-dir`,
  env `BOX_SEAM_CAPTURE_STAGING`, default `/dev/shm/box_seam_detection/staging`, `off` = write straight to the archive):
  captures are written to a per-process RAM session dir and the detection runs from there. After the result is known
  (the snapshot is already published; CLI: synchronously before exit, node: one background archiver thread, bounded
  wait in `destroy_node`) the accepted run's capture is archived to `<output_root>/{rgb,pointcloud,captures}` and every
  other capture to `<output_root>/failed_recent/{rgb,pointcloud,captures}` (3 most recent; only files its journal
  `.ring.json` lists are ever deleted). Archived manifests get their paths rewritten and re-validated; staged paths in
  the `pipeline/<id>/<run>/` JSON records are text-replaced (never the planner snapshot). Leftovers of dead processes are
  archived to `failed_recent` at the next start. `--from-image` never stages.
- SAM3 daemon warm-up at node start (`ensure_daemon`, shared singleton, never stopped by the node); readiness in
  the status.
- Publishes: latched status (std_msgs/String JSON or a small msg), MarkerArray of the seam/corners in base_link,
  overlay image. Nothing that commands the robot.
- Never touches ROS domain 11 in tests: tests use ROS_DOMAIN_ID=87, ROS_LOCALHOST_ONLY=1.

## Validation gates

- core: offline autolabel runner outputs identical to rgbd_captures run.py on the blind sets and a capture sample.
- live: 431-capture replay (rgbd_captures `scripts/eval/live_reliability.py` pointed at `box_seam_detection.live.detector`)
  vs `eval/multibox_final_20261006` with `replay_diff.py --float-tol 1e-9` and exactly 431 ids; 8-capture full
  orchestrator bench (`bench_speed.py` → `box_seam_detect`) vs the old orchestrator: planner snapshots identical.
- ros: node tests with fake publishers built from saved captures (PCD re-projected to an aligned depth image), the
  produced snapshot identical to the CLI on the same capture (modulo stamps/ids), fail-closed behaviour, mock H-cut
  planning with the produced snapshot (isolated domain, mock_hardware, plan only).

## How to run the e2e check

Node + replayed saved captures + real detection (SAM3), no robot, no camera driver. Tests live in `test/e2e/` and are
skipped unless `BOX_SEAM_E2E=1` (they need the GPU/SAM3 conda env and the saved captures under
`/home/farhan/Igus_rebel/outputs/rgbd_captures/captures`, override with `BOX_SEAM_E2E_CAPTURES`).

```bash
cd <workspace>; source /opt/ros/humble/setup.bash
colcon build --packages-select compal_box_msgs box_seam_detection --symlink-install && source install/setup.bash
BOX_SEAM_E2E=1 BOX_SEAM_E2E_SCRATCH=/some/scratch/dir \
  python3 -m pytest src/box_seam_detection/test/e2e -v -s        # ~3 min, 11 tests
```

- Isolation: every spawned process gets `ROS_DOMAIN_ID=87` (override `BOX_SEAM_E2E_DOMAIN`, never the robot's domain 11),
  `ROS_LOCALHOST_ONLY=1`, and the SHM-only FastDDS profile `test/e2e/fastdds_shm_only.xml` (no network sockets).
  Without that profile loopback UDP (`ROS_LOCALHOST_ONLY=1`, `net.core.rmem_max` 208 KB) drops most 4-6 MB image
  messages and the node reports `CaptureTimeout`; it is a test-environment effect, not a node defect.
- The node writes `snap.json` and `out/` only inside the scratch dir (`snapshot_path` / `output_root` parameters);
  the real executor snapshot `/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json` is never touched.
- What is checked: accepted captures (small box x2, high-yaw R2) -> success, `cut_permission` allowed, executor-parser
  port (`e2e_lib.executor_snapshot_problems`, mirrors `box_h_cut_executor.cpp` parse + validate + side seed),
  `acquisition_stamp_ns` is a replayed colour-image stamp, feedback stages, status topic busy -> idle, markers, overlay;
  node snapshot vs `box_seam_detect --from-image ... --driver-extrinsic recorded` (tolerance `BOX_SEAM_E2E_TOL_MM`,
  default 1 mm; seen 0 / 0.06 / 0.44 mm, caused only by the node rebuilding the cloud from a 16UC1 depth image,
  <= 5e-7 m per point, amplified by discrete fit decisions; the CLI run on the node's own capture is identical);
  rejected / blocked captures remove a previously written snapshot; a second goal while busy is rejected; a stopped
  camera gives `status=error` (CaptureTimeout, goal ABORTED), no snapshot, and the node recovers afterwards.
- Manual: `python3 -m box_seam_detection.ros.fake_camera <manifest.json>` + `ros2 run box_seam_detection
  box_seam_detector_node --ros-args -p snapshot_path:=... -p output_root:=...` (same env as above), then
  `ros2 action send_goal /box_seam_detector/detect_box compal_box_msgs/action/DetectBox "{max_attempts: 1}" --feedback`.
- Mock H-cut planning with the produced snapshot (plan only): launch per the workspace CLAUDE.md "Running in mock"
  (`hardware_protocol:=mock_hardware`, `run_box_h_cut_executor:=true`, camera static TFs from HANDOFF.md), then
  `ros2 param set /box_h_cut_executor external_snapshot_file <scratch>/snap.json` (fresh stamp, max age 240 s) and
  call `/box_h_cut_executor/plan_h_cut`. Keep `execution_enabled` false.

## Scene configs (`config/scenes/*.yaml`, `--scene-config`, node parameter `scene_config`)

A scene bundles the camera/cell-specific constants (core/scene.py): depth-top workspace + support mode, guided-plane
(wrong-face) gate, reliability overrides, default calib file, driver-extrinsic reference/fallback, seam-direction prior,
rectangle-gate tolerance. `table_cell_v1` = today's values and the default (built in, no file read: bit-identical);
`dual_arm_v1` = dual-arm cell (box on a stand smaller than the box, floor visible, 1.0-1.3 m, ~2.7 mm depth noise,
left-arm calib `dualcal_20261009_left_single`, NOT verified by touches).

- `support: hidden_stand`: the support (floor) is the FARTHEST large gravity-aligned plane family, NOT the largest plane
  (2026-10-13): `depth_top.pick_hidden_support` (one helper for `identify_table_top`, `pipeline.estimate_table_plane`,
  hence the height / independent check / trim plane choice). The detector passes `depth_top.gravity_cam` (base_link +z in
  the camera frame, from the hand-eye calibration); candidate planes face the camera with their normal within
  `support_gravity_tol_deg` (20) of it (a back wall or a ceiling never qualifies), are grouped (parallel within
  `parallel_tol_deg`, offset within `support_merge_m` = 0.08 m: a noisy far floor splits into fragments 20-30 mm apart),
  inliers summed, groups >= `table_min_inliers` compete, the farthest wins; the support plane is the group's largest member
  (no refit). Fail closed: calibration present but no such family -> no support (depth check unconfirmed). Without a
  calibration the old rule (largest plane) applies and is tagged `support_gravity_unchecked`. The floor footprint merge uses
  `support_merge_m` too. `box_profile.support_clearance_mm` records the top-to-floor distance along the floor normal
  (box + stand: an UPPER bound on the box height; recorded only). visible_table is untouched.
  Old text: the dominant plane is the floor; the top is a large plane parallel to it, `offset_min..offset_max`
  above, inside the floor's footprint. A desk at the same height is indistinguishable by depth: `depth_ambiguous_top` is
  resolved by the SAM3 candidate's ROI (floor passed as `support_hint`). The floor distance is never a box height:
  `box_profile.height_unavailable = "support_hidden"`; a KNOWN profile (large_392) then uses its own height (fold, side
  seed) and is not cut-blocked for it; generic still is, unless the scene sets `live.generic_cut_without_height: true`
  (dual_arm_v1): then a generic box with `height_unavailable == support_hidden` is not blocked for the height iff
  `checks.independent_top_check.confirmed` (not a circular rectangle-fitted skip), `box_profile.support_clearance_mm` > 0
  (and no `support_gravity_unchecked`), and `top_face.depth_diag.edge_support` has all 4 edges `ok` with `valid_frac >= 0.8`
  and none unsupported (missing diagnostics / insufficient depth stay blocked). The permission then carries
  `flags: ["height_waived(support_hidden)"]`. The side-tape seed still needs a height (stays blocked). The snapshot then carries the
  optional additive keys `support_depth_below_top_m` (= support_clearance_mm / 1000; for a table-cell scene the measured
  box height) and `support_depth_below_top_source`; omitted when the floor was not gravity-checked
  (`support_gravity_unchecked`) or nothing was measured (schema stays box_h_cut_snapshot/v1: the Python validator and the
  executor's ptree parser ignore unknown keys). The executor sizes the carton collision box with it: height = snapshot
  value if `carton_height_from_snapshot` and `carton_height_m` <= value <= `carton_height_max_m` (2.0), else
  `carton_height_m` (0.20 = the minimum; WARN if the value is invalid or above the maximum).
- `v2.noise_adaptive`: guided-plane band and p95 limit grow with the measured scene noise (median RMS of the fitted planes)
  above `rms_floor_mm`, plus a bounded lid-bulge allowance; never below today's values.
- `live.driver_extrinsic.reference: null` = no verified reference for the camera (manifest block used with a warning);
  `fallback` = value composed for a `recorded` run without a manifest block (tagged `recorded_constant_assumed`).
- `large_392` profile (39 x 32 x 48 cm carton): see core/box_profiles.py.
- `live.top_size_range_mm: {long: [min, max], short: [min, max]}` (2026-10-17; default null = gate off; `dual_arm_v1`:
  long 330-450, short 230-380): HARD top-size gate in `live/detector.py::top_size_check`, run on the FINAL top quad (after
  truncation recovery, depth-edge fix and R9; the measured RGB quad when the published one is the gap-anchored K1 quad),
  for EVERY profile (generic included, which has no profile-dims check). long/short = mean of the longer/shorter opposite
  side pair of the metric 3-D quad (rotation-invariant, no position constraint). Outside -> exit 1, stage `top_size`,
  `top_size_out_of_range(long=..mm,short=..mm,range=..)`, `retryable=True` (a fresh capture may segment the whole top);
  range configured but quad not measurable -> `top_size_unmeasurable(..)` (fail closed, not retryable). NOT bypassable by
  `--allow-needs-review` / `--allow-cut-blocked` (it is a reject, not a cut_permission reason). Motivation: a carton with
  already-cut tape whose near flap droops was detected as only its flat far flap (372 x 144 mm, 391 x 117 mm) and
  published. The measurement is recorded in `autolabel_v2.top_size_check` (`enabled`, `range_mm`, `long_mm`, `short_mm`,
  `sides_mm`, `pass`). The smart retry policy compares consecutive `top_size_out_of_range` rejects (long and short each
  within 8 mm) and stops early like other deterministic rejects. The scene value is validated at load (two `[min, max]`
  pairs, finite, `0 < min < max`).
- Orchestrator contract: a detector seam JSON whose `cut_permission` is missing, malformed or has a status outside
  `{allowed, blocked}` aborts the run (status `error`) regardless of `--allow-cut-blocked`; only a real `blocked` can be
  overridden.

## Work area (2026-10-17; scene option `live.work_area`, `core/work_area.py`; off when absent)

The robot can only cut a box inside its reach, and the geometry stage (`post_sam3`: full-cloud RANSAC planes, guided
plane, table plane, pre-refine, 2.6-5.6 s) works on all 1.7 M points. The scene may declare a work area in the detector's
target `base_link`: `polygon_xy_m` (simple polygon, >= 3 finite vertices), `top_z_range_m` (allowed height of the box TOP),
`outside_keep_every` (int >= 1, or 0 = drop all other outside points), optional `margin_m` (default 0.10) and
`floor_keep_below_z_m` (default null). `dual_arm_v1`: TCP reach of both arms at box-top height in front of the robot table
(x >= 0.11), an UPPER bound (no collision or tool-orientation check). Validated at scene load (`SceneError`).

- **Cloud crop** (`detector.run_request`, before SAM3 is touched; `work_area_crop` in `timing_s`, ~0.2 s): the cloud is
  moved to base_link with `_camera_to_base_matrix` (the SAME hand-eye calib + driver-extrinsic composition as
  `seam_direction.base_link_*`; no new transform). Kept: every point inside the polygon grown by `margin_m` at ALL heights
  (box side walls, stand and floor under the box feed the support / hidden-stand / edge-support / depth-edge / truncation
  checks; the margin covers the 80 mm edge-support probes), every point below `floor_keep_below_z_m` (the floor) and every
  `outside_keep_every`-th remaining point. The kept points are written as an unorganized binary PCD plus a manifest copy
  (`<work_dir>/<capture_id>_work_area{.pcd,_capture.json}`, removed after the run unless `--debug`); the pipeline and the
  depth-edge fix read those, the originals and the manifest binding checks are untouched. No consumer assumes an organized
  cloud or pixel-indexed points (the PCD reader and the z-buffer projection treat it as unorganized; the cropped manifest
  gets the new `point_count/width/row_step`). Stats (`points_total/inside/outside/outside_kept/floor_kept/kept`, `time_s`)
  go to `autolabel_v2.work_area_check.crop` (and the reject JSON).
- **The floor must stay dense** (measured, 10 offline frames of the good box, 2026-10-16): thinning the floor with the rest
  (`outside_keep_every` 2..5, 10) changed accept/reject on 2-4 of 10 frames (no top found `depth_no_top`, `height_unavailable`,
  r2/gross-rect trims): the hidden-stand support is the farthest large gravity-aligned plane family with
  `table_min_inliers` (absolute count) and the sequential RANSAC (`max_planes` 6) ranks planes by size, so a floor thinned x10
  drops behind the clutter planes inside the area and the support / box height are lost or change. `outside_keep_every: 1`
  (no thinning, only the path through the cropped files) reproduced the uncropped result exactly. With the floor dense
  (`floor_keep_below_z_m: -0.75`, floor at base z ~ -0.83) and the rest thinned x10 all 10 frames are accepted. Re-measure
  when the camera pose or the floor level changes.
- **SAM3 candidate filter** (`pipeline._drop_candidates_outside_work_area`): the work-area prism (polygon at `zmin` and
  `zmax`; union of the projected top / bottom polygons and side quads, edges densified) is rasterized in the image with the
  same pinhole the pipeline projects the cloud with. A `sam3_live` / `sam3_archived` candidate (primary or alternate) whose
  quad has < 80 % of its area inside is dropped before ranking: `coarse` None, reason
  `sam3_candidate_outside_work_area(inside=0.12<0.80)` in `provenance.attempts` / `reasons` and in
  `work_area_check.candidates_dropped`. The worker does not return masks, so the candidate quad (the mask's min-area / poly
  quad) stands in for the mask; the image is never cropped. If the prism cannot be projected (behind the camera) the filter
  is skipped (`prov.work_area.applied=false`); the hard check below still guards the output.
- **Hard reject** (`detector.work_area_check`, right after the top-size gate): all four final top corners (and the measured
  RGB quad of a gap-anchored K1 record) in base_link must lie inside the polygon (no margin; boundary counts as inside) with z
  in `top_z_range_m`, else exit 1, stage `work_area`, `box_outside_work_area(xy: back_left=(x,y); z: ...; polygon=<hash>)`,
  `retryable=false`, NOT bypassable by `--allow-needs-review` / `--allow-cut-blocked`. A configured work area with no
  base_link transform (calib unreadable) -> `work_area_transform_unavailable(..)` before SAM3 is queried; corners that cannot
  be measured -> `work_area_unmeasurable(..)` (both fail closed, not retryable). Recorded in `autolabel_v2.work_area_check`
  (`enabled`, `pass`, `polygon_hash`, `corners_base_link`, `xy_outside`, `z_outside`, `crop`, `candidates_dropped`;
  `{"enabled": false}` when the scene has no work area) and in the record.
- Tests: `test/core/test_work_area.py` (validation, polygon, crop, prism, candidate filter, corner check),
  `test/live/test_work_area_gate.py` (CLI: crop wiring, hard reject, fail closed, flags do not bypass, feature off).

## Fixed floor (2026-10-17; scene option `live.fixed_floor`, `core/fixed_floor.py`, `depth_top.top_refit_iters`; off when absent)

**Problem** (`dual_arm_v1`, fixed camera, hidden stand): a static, well-taped box got a different verdict from frame to
frame (and when the work area was switched on/off): `needs_review` with `no_independent_depth_check` + `depth_no_top` /
`depth_top_ambiguous_unresolved`, or `cut_permission` `height_unavailable` because the `height_waived(support_hidden)`
waiver failed. Same input = same answer, a tiny data change = another answer.

**Root cause (measured on 15 frames of the unmoved box, 2 placements, work area on and off)**: the hidden-stand support
was re-estimated from every cloud. The far floor (1.5-4.4 m) is a *thick* noisy slab (depth MAD 7.3 mm, p95 18 mm), not a
thin plane; the seeded sequential RANSAC (7 mm band, 300 iterations, `max_planes` 6) cut it into 2-6 facets tilted 0-5 deg
(base z of the picked "floor" -0.77..-0.95 m, true -0.832) and `pick_hidden_support` took the largest member of the
farthest group without a refit. Everything keyed on that facet moved: the top-above-floor offset / `support_clearance_mm`
(815-956 mm for a box that did not move; std 31 mm), the floor-footprint test (`no_floor_support` -> `depth_no_top`, margins
-496..+91 mm), the 10-deg parallel test (`depth_ambiguous_top` when a clutter plane fell either side of it) and the trim-plane
/ independent top check (`estimate_table_plane`). A robust plane fit of the floor per frame, instead, agrees across all 15
frames to ~1 mm at the box (tilt 0.33-0.44 deg, top 857.3-858.8 mm above it). Second, independent source: the seeded RANSAC
start of the TOP plane is 0.3-2.4 deg off the true top; the 7 mm band then cuts the far corners out of the inliers and the
depth quad IoU against the (unchanged) final quad moved 0.87-0.97 with `ransac_seed` alone; below the waiver's 0.9 the
independent R5 check is not run, so the waiver failed.

**Fix**
- `live.fixed_floor` `{frame: base_link, normal, offset_m, tolerance_m, search_m, min_inliers, min_inlier_frac,
  max_median_offset_m}`: the floor is one measured plane in base_link (only with `depth_top.support: hidden_stand`,
  `SceneError` otherwise). Measure it with `python3 -m box_seam_detection.core.fixed_floor --scene-config S --calib-file C
  --z-hint -0.83 <capture manifests>` (robust trimmed fit per capture + pooled; prints the YAML). The detector converts it
  to the camera frame with the hand-eye transform (`depth_top.fixed_floor`) before SAM3 is touched. Used by
  `identify_table_top` (support plane + footprint from ALL floor points; the top candidate's offset is its centroid height
  above the plane, not a plane-offset difference), `pipeline.estimate_table_plane` (so `support_clearance_mm` /
  `support_depth_below_top_m`, trim-plane choice, R5, ROI hint). No second RANSAC for the table plane (-0.28 s).
- **Fail closed**: every cloud is checked against the plane (`fixed_floor.evaluate`): floor points within `tolerance_m`
  >= `min_inliers`, >= `min_inlier_frac` of the +-`search_m` band, |median signed distance| <= `max_median_offset_m`. A
  moved camera / another calibration fails it -> `depth_fixed_floor_mismatch(...)` (needs_review, no top), the support plane is
  unavailable (no `support_clearance_mm`, `box_profile.support_unavailable: fixed_floor_mismatch`, so the height waiver
  does not apply). No transform / camera below the floor -> exit 1, stage `fixed_floor` before SAM3. The plane is never
  trusted blindly; re-measure after any camera or calibration change. `search_m` stays inside the work area's dense floor band.
- `depth_top.top_refit_iters` (default 0 = off; `dual_arm_v1` 12): after the LO polish the top plane is refit on its own 7 mm
  band until the normal moves < `top_refit_tol_deg` (0.01 deg) (`_converge_plane_top`); same threshold, same `top_rms_max`
  gate afterwards. Start-independent: the IoU spread over 5 RANSAC seeds drops from 0.874-0.968 to 0.962-0.968.
- No gate threshold was changed (IoU 0.9, R5 0.85, edge limits, `parallel_tol_deg` 10, offset 0.30-1.50, footprint +-0.30 m).
- Tests: `test/core/test_fixed_floor.py` (validation, camera plane, cloud check, top check, support plane, mismatch, absent,
  refit), `test/live/test_fixed_floor_gate.py` (CLI wiring, fail closed before SAM3, off when absent).

## Top-face depth diagnostics and the gap-anchored top (2026-10-12; plan: docs/friend_detector_plan.md)

Recorded for EVERY detection under `record.top_face.depth_diag` (shadow; `AUTOLABEL_V2_TOP_DIAG_OFF=1` switches it off,
~0.2 s): per-edge depth support (`core/edge_support.py`: outward walk from each quad edge over the height above the top
plane, depth "cliff" offset, share of stations where the coplanar top continues, `unsupported` edges), multiple-box evidence
(`core/top_diag.py`: other box-sized coplanar components / an off-plane blob inside the top), a known-size fit score and a
height-band component summary (`core/known_size_fit.py`, `autolabel/depth_top.height_band_components`; never used).
Profile flags (`core/box_profiles.py`, only `large_392` has them on; small/big stay shadow = bit-identical):

- `edge_support_cut_rule`: cut rule `top_edge_unsupported(<edge>)` (retryable).
- `multi_box_reject`: reject `multiple_boxes_suspect(...)` with an operator hint (stage `multi_box`, before cut permission).
- `top_from_gap` (K1, `core/top_from_gap.py`): the published top is the gap-anchored known-size quad: edges parallel to the
  seam at observed gap +- across_seam/2 in a plane re-fitted on the central 60 % of the quad; seam-end edges keep their RGB
  position unless the length along the seam deviates > 5 mm from along_seam (then re-centred); declines (RGB quad kept,
  reason recorded) when the RGB quad does not already agree with the known size. `record.top_face.top_from_gap` holds BOTH
  quads (`rgb_quad`, `gap_anchored_quad`), per-edge `deltas_mm` (outward displacement, + = further out) and the re-fitted
  plane; `top_face.corners_*` / `plane` / `seam.endpoints_px` carry the published (gap-anchored) values. The detector's
  rectangle gate and the profile size check evaluate the MEASURED (RGB) quad of a K1 record, so K1 can never launder a
  quad those gates would reject. `AUTOLABEL_V2_TOP_FROM_GAP=shadow|off` computes-and-records / disables it.

## Seam on the observed gap for generic boxes (2026-10-24; `seam_estimator.publish_confirmed: prior | observed`, default `prior`)

`prior` (default in `core/config.py`; scene `dual_arm_v1` sets `observed`): a confirmed seam is published on the projective
midline of the quad (`prior_confirmed_by_gap` / `_by_darkline`). `observed`: when the observed gap VALLEY confirms the midline
with the unchanged confirm gates, the gap line itself is published (source `observed_gap_confirmed`,
`seam.estimate.estimate.published_line`). Only for profiles with `own_constants` (generic and later); small/big keep their
validated view-shift model; a darkline-only confirmation keeps the midline (its fit tilted off the gap on 22 Oct captures
028-031). Accept/reject never changes. Offline replay of the 22 Oct 393x274 carton (40 captures, `bsd_tools/seam_publish_replay.py`):
identical statuses; the 16 gap-confirmed seams move 0.6-4.4 mm away from the camera onto the 2-3 mm gap centre (midline sat on
the front flap's lip); an unknown value fails closed (estimator error -> ambiguous).

## Truncation recovery (2026-10-13; scene key `truncation_recovery.mode: off | shadow | on`)

Failure: SAM3 outlines only ONE FLAP of the lid (back edge -> flap gap, ~399 x 162 mm). The half-top is coplanar, so the
depth cross-check passes; the profile resolves `generic` and the seam axis is not published (`seam_status_ambiguous`).
D1 (`edge_support.decide`, same thresholds as the `top_edge_unsupported` rule) sees it: the coplanar top continues past the front edge.

`pipeline._truncation_recovery` runs right after the top quad is accepted (before fold / profile / seam). Only when D1 flags an
edge: (a) the first SAM3 alternate of the same response whose quad contains the current one and passes the normal evaluation
(refine + depth check); (b) otherwise a depth-grown quad (`top_diag.grow_coplanar_region`: pixels within the depth-check band
of the top plane, closed over the gap, 8-connected component under the seed, opened, hole-filled, convex hull -> `_mask_to_quad_ex`),
which goes through the normal refine + depth check + fold path; (c) otherwise the old behaviour (reject). A candidate replaces the
detection only if: it contains >= 90 % of the original quad, D1 flags no edge, its dims resolve to a known profile (generic:
rectangle gate `generic_rect_tol_mm`), and the downstream stages (re-run through `process_capture(_forced=...)`) give seam status ok
(observed gap for `top_from_gap` profiles) with a clean D1 on the final quad. Provenance: `record.truncation_recovery`
(trigger edge / extent / continue share, before and after quads + dims, per-method `tried` results, `applied`).
`table_cell_v1` = `off` (the code path never runs: records are bit-identical); `AUTOLABEL_V2_TRUNC_RECOVERY=on|shadow|off` overrides.

(b2) Anchored rectangle (2026-10-21; `truncation_recovery.anchored_rect: fallback | first | off`, default `fallback`). A lifted
flap corner leaves the depth band, so the hull 4-gon of the grown region is skewed (back-left corner ~35 px low on the live
captures): the refined back edge came out tilted and ~30 % of the dual-arm detections ended in `still_truncated(back)` or
`generic_profile_fails_rectangle_gate` -> `top_size_out_of_range` and a retry. When the hull candidate fails, `top_diag.anchored_rect_quad`
builds a second coarse candidate (`tried[].method = depth_grown_anchored`): plane axes from the longest supported edge of the truncated quad,
supported edges snapped square to it at the mean of their two corners (a half-top's ~140 mm side edges are several degrees off, their
middle is not), and only the truncated edge(s) moved out to the 99.9th-percentile extent of the grown region in the middle 70 % of the
span. Fail-closed (no candidate): not one / two adjacent truncated edges, a supported edge > 8 deg off square, an extension < 15 mm,
the region filling < 60 % of the rectangle or > 10 % of it spilling outside. The candidate is only coarse: refine, the depth check, the
contains-original check, D1, the rectangle / profile / seam / top-size gates all run on it unchanged. `fallback` leaves every
detection the hull candidate recovers bit-identical; `first` tries the anchored rectangle first (measured: same accuracy, worse
front-left corner on 2 of 6 captures); `off` = the previous behaviour.

(c) Two-flap (2026-10-22; `truncation_recovery.two_flap: on | off`, default `on` in `pipeline.TRUNC_DEFAULTS`, not in `config.V2_DEFAULTS`
so records stay bit-identical). SAM3 outlined ONE flap and the other flap is not coplanar (lifted a few mm): the coplanar growth stops at
the seam. Runs ONLY after (a) and (b) failed. The H-cut planner cuts 3 mm below ONE published plane (`top_face.plane`, the guided RANSAC plane
of the final quad that the corners' 3-D points lie on), so the second flap is accepted only when it is close to that plane (`core/two_flap.py`):
1. single truncated edge; plane B = RANSAC in the strip 10 mm .. 0.9 x extent beyond it (middle 70 %, >= 1500 points, >= 60 % inliers);
   pre-filter: angle(nA, nB) <= 3.0 deg and step (plane A to plane B at the truncated edge midpoint) <= 5.0 mm, else
   `flap_step_too_large(..mm)` / `flap_angle_too_large(..deg)` and a hint;
2. the union of the band regions of A and B is grown (`grow_coplanar_region_ex(extra_plane_nd=B)`), `anchored_rect_quad` makes the coarse quad,
   and `_try` runs unchanged (refine + depth check + still-truncated + size + rectangle + seam status ok AND observed + final edge support);
3. cut-depth gate on the result: both flap planes are REFITTED from the cloud inside their own polygon (final quad split by the observed seam,
   eroded 10 mm), step/angle re-checked, and for each flap max over its polygon vertices of |own plane height - PUBLISHED plane height| <= 3.0 mm
   (planes along pixel rays: the maximum over a convex polygon is at a vertex), else `flap_depth_dev_too_large(A=..,B=..mm)`.
The published plane is NOT changed (no least-squares refit over both flaps): the guided plane is what every other stage already uses; if it lands on one
flap the gate rejects anything but a small step. Real lids bulge, so the vertex deviation (not the step) is usually the binding gate.
Provenance: `truncation_recovery.two_flap` (planes, step, angle, per-flap deviation, `tag`, `hint`); success adds the reason and cut_permission flag
`two_flap(step=2.1mm,dev=1.0mm)`. A capture that stays rejected with a too-large step / angle / deviation gets `raised_flap(step=11.2mm): press the flap flat`
appended to the reject reasons by the detector (no accept / reject decision changes). Scene keys `two_flap_max_step_mm` / `_angle_deg` / `_depth_dev_mm` may only tighten.

(d) Superset first (2026-10-24; `truncation_recovery.superset_first: on | off`, default `off`, `dual_arm_v1` on). SAM3 often
scores one flap (or a tape-strip panel) above the whole top; the pipeline then evaluated the flap, rejected it or recovered
the top from it. `pipeline.promote_superset_candidate`: when another live candidate contains >= `min_contain` (0.90) of the
first live candidate's image area and is 1.4-3.5x larger, it is evaluated FIRST (highest score among such). Order only:
every candidate runs the same evaluation and gates, and when the superset fails the old order continues. Reason
`superset_first(rank=..,contain=..,area_ratio=..)`. A promoted superset that WINS skipped the truncation recovery, whose
`_try` verification it would otherwise have had to pass, so `_superset_unverified` applies the same checks to it (generic
rectangle gate, seam ok / observed gap for top_from_gap profiles, clean final edge support); on a failure the capture is
re-run with `superset_first` off (SAM3's order, exactly the old result) and the reason
`superset_first_unverified(<why>):original_order` is added (advisor review 2026-10-24). Replay (258 archived dual-arm
captures, 2026-10-24): promoted on 42, 5 of them fell back; 258/258 outcomes identical to the old detector, the 201 accepts
within 2 mm; detection-server time median 1.79 -> 1.69 s (accepted 1.88 -> 1.70 s, the 37 verified promotions 2.10 -> 1.66
s; the 5 fallbacks 2.3 -> 3.5 s median, max 8.2 s).

## Flap check (2026-10-24; `truncation_recovery.flap_check: off | shadow | on`, default `off`, `dual_arm_v1` shadow)

The two-flap recovery checks its own result, but a top that SAM3 outlined whole never went through it. `pipeline.main_flap_check`
splits EVERY final quad with an ok seam at the seam, fits each flap's plane (`two_flap.evaluate_final`, flap A = back) and
records `record.flap_check` {mode, measured, ok, step_mm, angle_deg, dev_mm, area_frac, limits, reasons, hint, skipped}.
Gated: the STEP at the seam midpoint only (two-flap limit 5 mm, tightened by `two_flap_max_step_mm`); `on` makes the detector
reject (stage `flap_check`, retryable, reason + `raised_flap(step=..mm): press the flap flat`; the orchestrator's smart retry
stops after two captures with the same step +- 3 mm). Unmeasurable flaps are recorded (`measured` false) and never fail.
The angle is recorded, not gated: a whole lid bows up to the seam, so on the replay's accepted flat lids the angle was
2.1 deg median / 4.2 deg p95 (a 3 deg gate would reject 32 of 186), the step 1.1 mm median / 2.9 mm p95. Three accepted
captures of 2026-10-21 21:42-21:57 measured 5.1 / 5.4 / 6.7 mm (front flap 5.9-7.8 mm off the published plane at its far
corners): `on` would reject them, so the mode stays shadow until the operator confirms those lids were raised.

`flap_check_max_angle_deg` (2026-12-12, default null, `dual_arm_v1` 6.0): the measured angle between the two flaps above it rejects
(stage `flap_check`), independent of the step mode and also when the seam line is only estimated (`angle_ok`, `angle_split`).

## Operator diagnosis (2026-12-12, `live/diagnosis.py`)

Every reject JSON carries `diagnosis` {cause, message, evidence}; `run_detection` puts the message of the most frequent cause first in
`DetectResult.reason` and `diagnosis:<cause>` last in `reasons`. Text only: it never accepts, rejects or retries.

## Per-stage timing (2026-10-24)

`pipeline.stage_clock_start/stop` + `_mark(name)`: the detector records `timing.stages` (seconds per stage, `<stage>_n`
calls, `truncation_recovery_incl` = the whole recovery including its re-run): coarse_candidates (SAM3 + work-area filter),
depth_join, candidate_eval, candidate_select, truncation_recovery, quad_finalize, seam, depth_diag. Diagnostic only.
Speed notes: `driver_extrinsic: recorded` (the node's default) converts to base_link in-process; `tf` re-looks the transform
up in a separate python process (+1.3 s per request). `extrinsic_required: true` (shipped node config since 2026-10-24)
refuses a capture whose live TF lookup failed (2 s `tf_timeout_s`; the request ends with status error) instead of assuming
the recorded constant; it needs `use_tf: true`. Node parameter `pipeline_root` ("" = under `output_root`): the replay
measured +0.3 s per request (median) for the pipeline records on the NTFS-3G USB drive vs the internal SSD (~2.4 MB each).

## Box-fit speedups (2026-11-02; outcome-neutral)

Three changes with unchanged results (258-capture replay vs 5344f73, same machine state: every status, reason, cut
permission, selected attempt, truncation method, box profile and seam source identical; corners, seam and planner-snapshot
points 0.0000 mm apart). Mean request 2.00 -> 1.82 s (median 1.85 -> 1.70; faster on 258/259); box fit (depth_join +
candidate_eval + truncation + finalize) 1.06 -> 0.88 s.
- `pbd/plane_fit._fit_plane_svd`: the plane normal is the smallest-eigenvalue eigenvector of the 3x3 (weighted) scatter
  matrix instead of the N x 3 SVD (same plane to ~1e-15, the Huber-IRLS polish of every guided-plane fit was most of its
  cost). `AUTOLABEL_V2_EXACT_SVD=1` restores the SVD.
- `pbd/sam3_depth_fusion.zbuffer_winners`: region queries are memoised for the current projected cloud (last 4 regions);
  the noise-adaptive second guided fit and `_plane_p95_all_mm` ask for the same region as the first fit.
- `autolabel/depth_top.ransac_plane` (depth thread, runs beside the SAM3 query): support counted in place (no two
  (downsample x block) temporaries), the SVD refit subset gathered by index instead of copying every inlier, the RMS from
  the residuals already computed.

Tried and dropped: (1) vectorised RANSAC hypotheses ranked on an 8192-point subsample + top-8 full recount: 0.2 s more
saving but NOT outcome-neutral (one cut blocked -> allowed, one rejected -> accepted, ~10 generic boxes switching
between the R2 rewrite and the SAM3 outline: the generic selection `max(d_t) <= max(d_o)` flips on tiny plane changes);
(2) evaluating the SAM3 outline before its R2/R3 rewrite and skipping the rewrite when the outline already wins: correct
but never fires on the replay set (211 of the 238 rewrite captures are generic boxes, which need both evaluations).
Replay harness and results: `My Passport/igus_nvidia/bsd_speed/bench_20261102` (run.sh, bench_prof.py, compare_strict.py,
*.jsonl; reads the original captures under `outputs/`, baseline code via `git archive 5344f73`).

## Exact (bit-identical) speedups, round 2 (2026-11-14)

Only reductions that return the same bits as before (np.array_equal in `test/core/test_fit_speedups_r2.py`, old code kept as
private `_*_r1` / `_iter_hypotheses`); no thresholds, RNG draws or tie order touched. 259-capture replay vs the previous
source: 0 outcome / reason / cut-permission / seam / attempt differences, and every record, planner snapshot and geometry json
identical at full precision (865 files; only the git revision and scene path in the provenance differ).
- `pbd/plane_fit._hypotheses_fast` (+ one-entry memo): the RANSAC triplet hypotheses for the pruned scan. Same `rng.choice`
  draws in the same order; the cross products are the elementwise ops `np.cross` does, vectorised; the BLAS `dot` calls stay
  per hypothesis. NOTE: OpenBLAS `ddot` is alignment dependent (the last bit of ~6 % of 3-vector norms differs on a row that
  is 8 bytes off a 16-byte boundary), so the cross products live in 32-byte-stride rows and `pts[i0]` is the original view.
  The noise-adaptive second guided fit re-fits the same cloud with another band: it reuses the list (points compared with
  `array_equal`, never assumed). `AUTOLABEL_V2_EXACT_HYPS=1` restores the generator. fit_plane_ransac_irls 40 -> 32 ms.
- `autolabel/depth_top.sequential_planes`: the pool shrinks by an index `take` of the previous pool instead of re-gathering
  `pts[remaining]` from the whole cloud per plane, the first pool is the input itself when it is C-contiguous and 16-byte
  aligned, the centroid comes from the pool's inlier rows. 6 planes 182 -> 156 ms, 4 planes 125 -> 113 ms.
- `depth_top._converge_plane_top` / `_polish_plane_top`: residual passes in scratch buffers, inlier rows gathered once
  (15.5 -> 9 ms and 9.6 -> 7.8 ms on 0.1-1 M point clouds); `ransac_plane`: integer inlier counts through a uint8 view into
  int32 (the default bool -> int64 sum was 2x slower).
- NOTE (lead review 2026-11-14): the `height_grid` prep memo below is switched off (`_HG_MEMO_ENABLED = False`), and the hypothesis memo compares against a private copy and keys on the array layout.
- `depth_top.height_grid`: the cloud-only part (rint, bounds, gather, far-to-near argsort) is memoised for the last
  (xyz, proj, roi) held by reference with a sampled fingerprint tripwire; the top diagnostics call it twice per request
  (with and without `return_index`) on the shared depth_ctx arrays. 32 -> ~19 ms per call over the pair.

Tried and dropped: row-chunked / transposed float32 support counting in `ransac_plane` (gemm results happened to be equal on
the test data but the tile edges are CPU dependent; the gain was 1.5 ms per call); batching the float64 hypothesis counts
into one gemm (not bit-equal to the per-hypothesis gemv); evaluating the two candidate outlines (R2/R3 rewrite and SAM3
outline) of `_evaluate_impl` on two threads (see the report: two guided fits run 1.55x faster in two threads, but the
evaluations share `attempts` / `reasons` / `cand` mutation and the projected-cloud caches, and the gain per request is
below 0.1 s).
