# Handoff — igus ReBeL H-cut workspace

> **Never dispatch motion on the physical robot without explicit operator approval in the
> current conversation.** Everything below marked "verified" was verified in isolated mock
> (`ROS_LOCALHOST_ONLY=1`, unused `ROS_DOMAIN_ID`) or against a fake CRI server, not on the
> real arm.
## 2026-12-12 Fixed top-seam split for VLA data (builder + lead review; mock plan-only; UNCOMMITTED; MAIN install rebuilt 12:36)
- New coordinator `top_split_mode: fixed` + `top_split_fixed_left_fraction` (YAML 0.70, operator; 5 % grid) and executor `top_cut_max_cut_fraction` (default 1.0).
  Default mode stays `left_max`. Main install rebuilt (stack off; old binaries ~/igus_backups/main_install_before_fixedsplit_20261212; restore all three together); mock check on the main install OK. All gtests of both packages pass.
- 24 recorded boxes: 70/75 % plan as many boxes as left_max, 80 % 20/24, 55 % 14/24 and never in the normal order. Recommended 70 %.
  Evidence `scan_results/fixed_split_20261212/README.md`. Real arms untested. Switch on per session: `ros2 param set /dual_cut_coordinator top_split_mode fixed`.
- 12-12 later (lead, Astra review; MAIN coordinator rebuilt): `debug_stop_at` also works when the full phase A is serial, so all four cut start points can be
  checked in two runs (sequence: left side + right top; phases/top_first: left top + right side). Mock executed OK, real untested. Open: pre-existing
  plan/execute admission race (not fixed); dual right side offsets still 11 / 4.2 mm vs 6 / 6.5 in r57-r59 (operator will re-measure). See the same README.

## 2026-12-13 Repo cleanup DONE (Astra tested in a copy, lead applied with operator approval; MOCK checks only)
- Work committed first (29fbd668..c2ceb8da), cleanup 2e05b65d, local only, not pushed. Not in git: cad/, box/, export/, tools/lid_open_friend/, scan_results/ (ignored).
- Moved to `~/repo_cleanup_archive_20261213_182137_290780`: 66 class A paths (caches, 9 .bak files, *_fixedsplit, *_ui, *_bt overlays) and
  tools/left_arm_single_frozen_20261125, b, c, d. Deleted: build_step*/install_step* (unnumbered, 2-9). Removed 13 .claude/worktrees/agent-*
  (their changes: `~/igus_backups/agent_worktrees_20261213`, restore-checked).
- Kept on purpose: both *_sideprobe_* overlays, side-cut-stability worktree, frozen left tools e and f, tools/right_arm_single, the executor YAML .bak files.
- Main install rebuilt (29 packages; robot programs byte-identical; backup `~/igus_backups/main_install_before_cleanup_rebuild_20261213`). Mock OK: dual full cut
  left_max + fixed 70 %, both cut_start stops with return, single left/right top + side. Evidence `scan_results/repo_cleanup_20261212/` (REPORT.md, after_real_20261213/).
- Old test scripts that source removed overlays no longer work: step_exec_20261125/*/env.sh, side_probe_raised_20261128 + side_probe_lateral_20261130 env.sh (step4),
  fixed_split_20261212/tools/{stack,rr}.sh (use stack_main.sh), bt_hcut_20261111/tools/env.sh, dual_cut_ui_20261021/mock/env.sh.

## 2026-12-12 Detection: plain-language reject cause, lid tilt limit 6 deg, per-corner overhang check, SAM3 kept loaded (lead; Neon + Astra advised, operator "apply it"; MAIN INSTALL rebuilt ~12:40; detector start needed, real cell untested; UNCOMMITTED)
- Why: 12-11 18:06-18:34 73 detections in a row were rejected on an OPEN lid (halves ~15-17 deg against each other) without saying so.
- `live/diagnosis.py` (text only, decides nothing): each reject JSON gets `diagnosis` {cause, message, evidence}; a failed request puts the message first in `reason` and `diagnosis:<cause>` last in `reasons` (lid_open, box_at_border, wrong_size, no_box, seam_unclear, outline_unclear, frames_disagree, other). The node adds "Same problem N times in a row" and `same_cause_count` / `diagnosis` in ~/status last_result.
- `run_right_cut.sh`: the same cause 3 times in a row pauses until Enter (`DETECT_SAME_CAUSE_STOP`, 0 = never; no terminal -> exit 1, nothing moved). Backup `run_right_cut.sh.bak_samecause_20261212`.
- `truncation_recovery.flap_check_max_angle_deg` (default None; dual_arm_v1 6.0): lid halves tilted more than this -> reject stage `flap_check` (a consensus veto, not bypassed by the allow flags), also with an estimated seam line. NOT checked when no seam line exists at all (seam ambiguous). The step check stays shadow.
- `r2_max_overhang_px` is compared corner by corner (`pipeline.overhang_worse_corners`); every rejection of the 12-11 rule is kept.
- Node param `sam3_keepalive_s` 300 (0 = off): pings the SAM3 daemon so it does not unload after 20 idle min; its GPU memory stays in use while the node runs.
- Checks: 24 captures old vs new identical (`scan_results/detect_hints_tilt_20261212/replay_old_vs_new_24.txt`; accepted angles max 4.2 deg); tilt check on the real open-lid clouds 15.2 / 15.5 deg -> rejected (whole-lid outline drawn by hand), closed box 0.4-1.2 deg; 235 rejected frames 12-03..12-11 classified (219/219 open lid, all border frames border); open-lid burst on the installed code gives the lid message. Tests: new test_flap_angle_gate.py, test_diagnosis.py + additions; a race in test_pool_warmed_only... (also in the old code) fixed. No real capture exercised the new per-corner rule (unit tests only).
- Open (advice list, not done): stricter outward edge moves (all 10 accepted boxes > 446 mm used the depth rectangle), nested timing + fewer repeated plane fits, faster work-area crop, second DIMM.
- Rollback: scan_results/detect_hints_tilt_20261212/rollback (src_*, install_*, run_right_cut.sh), or set flap_check_max_angle_deg null / sam3_keepalive_s 0.

## 2026-12-11 Detection: rectangle overhang guard + depth-fitted front edge in the corner shift (lead; operator "fix the code"; MAIN INSTALL rebuilt ~18:10, detector restart needed; UNCOMMITTED)
- Cause (cell r55, 17:27): the cut box was turned (-8.8 then -4.8 deg). Tries 1-4: front_left corner off the image bottom (correct reject). Tries 5-8: the cut top is no longer rectangular (front ~430 vs back ~446 mm); the R2 depth rectangle stuck out 20-30 px over empty space at front_left (front 452-465 mm) and won in some frames, the SAM3 outline in others; front_right flagged large_shift (SAM3 spilled ~20 px onto the front wall) -> consensus 0-1/3.
- `reliability.r2_max_overhang_px` (default None; dual_arm_v1 10 -> 15 px at 1920): the rectangle is not used when a corner is > limit from the lid depth (5th nearest pixel within -10..+30 mm of the top plane) while the SAM3 outline's corners are within it; reason `r2_trim_overhang_original_used(...)` (consensus: measurement prefix r2_). `pipeline.quad_corner_overhang_px`.
- `corner_checks.shift_skip_depth_fitted_edge` (default None; dual_arm_v1 true): an edge fitted by visible_edge_depth no longer counts in its corners' shift (both start points, before the nearest-start choice). `pipeline.shift_ref_skip_edges`.
- failed_recent ring 3 -> 30 captures (`capture_staging.FAILED_RING_KEEP`), so a failing session can be replayed.
- Replay (scratchpad detfail2/rp, 32 captures: 18 older incl. 14 r2-selected, 11 accepted today, the 3 kept rejects): 28 identical; 12-03 f12 446.8 -> 441.7 mm and 12-11 f30 450.0 -> 439.1 mm (both visually corrected: old edge was in the dark gap beside the box); 12-11 f61/f62 large_shift cleared -> the 61-63 burst now passes consensus 2/3 (old: 1/3). Tests: new test/core/test_r2_overhang.py; 207 passed in the touched files. Not fixed (no captures kept): a back_right wobble (right side 289-301 mm) in 6 of the 18 failed frames.
- Rollback: scan_results/r2_overhang_20261211/rollback (src_* and install_* copies), or set the two scene keys to null.

## 2026-12-08 Detection: 3 deg midline angle on the mutual seam path (lead; operator chose it; MAIN INSTALL rebuilt 05:2x, detector restart needed; UNCOMMITTED)
- Cell failures 04:40-05:01: printed box, outline still (0.2 px) but the tape seam rotated to 2.0-2.2 deg off the outline midline (tape wrinkled at the left end) -> `generic_seam_unconfirmed` at the 2.0 deg gate on ~2/3 of frames -> consensus_not_reached.
- New seam_estimator option `confirm_mutual_max_angle_deg` (default null = confirm_max_angle_deg), set 3.0 in `config/scenes/dual_arm_v1.yaml`: only on the mutual path (gap line and dark line within 10 mm of the midline AND within 1.5 mm / 2 deg of EACH OTHER); the observed gap line is published. Paths that already confirmed are unchanged.
- Replay (dry run, --scene-config dual_arm_v1): old code reproduces the cell (103/105 rejected, 104/085 ok); new code 103/104/105 ok, seams within 0.5 px of each other on the visible gap; 085 identical. Only these 4 frames were replayed (operator needed it now): no broad regression sample yet.
- Rollback: copy `scan_results/mutual_angle_20261208/rollback/` files back into the install (or revert the 3 src files and rebuild), restart the detector.

## 2026-12-08 Scene camera shared-memory transport ON by default (lead; operator asked; real scene camera on isolated domain 177, no robot; UNCOMMITTED)
- `rebel_cameras/cameras.launch.py`: `scene_shm` default `true` (was opt-in). Measured: DDS defaults gave a local subscriber 7.8-11.4 of 15 colour fps (gaps up to 1.7 s), the 64 MB SHM profile 15.0/15 on every stream; the detector's 3-frame capture wait median 0.38 s / max 1.08 s -> 0.22 / 0.26 s. `scene_shm:=false` restores DDS defaults.
- Both SHM drivers (scene + wrist) now use `config/fastdds_large_images_localhost.xml` (UDPv4 whitelisted to 127.0.0.1) when the launch runs with `ROS_LOCALHOST_ONLY=1`; before, the profile silently dropped localhost-only and the camera was invisible to local-only subscribers. Checked: no-arg launch on domain 177 -> driver env = the localhost profile, DDS ports on 127.0.0.1, 15.0 Hz. The cell (LOCALHOST_ONLY=0) gets the unchanged profile. Takes effect at the next camera launch (symlink install; `rebel_cameras` rebuilt for the new XML). Not yet run on the real cell: if anything on `/camera` misbehaves, relaunch with `scene_shm:=false`.
- Scripts/results: scratchpad only (`count.py`, `capprobe.py`); numbers also in memory scene-camera-dds-frame-loss.

## 2026-11-30 Side probe at the LATERAL stop, side view forced, stop/cut levels, snapshot transfer (lead + builder mock; MOCK/offline only; OVERLAY `install_sideprobe_20261130`, NOT in the main install; real cell untested, UNCOMMITTED)

- Real 11-30 L30 frames (offline): probe auto = top chain, ok 14/75; same frames with the side chain forced = ok 74/75. Auto never falls back to side because `edge_methods_disagree` is in NO_SIDE_FALLBACK_REASONS; blade_tip_calib had the same problem.
- New: probe `--view-mode auto|side|top` (launch `view_mode`, box launch `probe_view_mode`), box launch `probe_left_calib`, `blade_tip_calib --view-mode` (default side). `side_cut_hover_probe`: lateral + raised stops (lateral = side view only), columns stop_kind / stop_level_deg / cut_level_deg (`--cut-level` required), baseline = one (stop kind, levels, view, offsets), apply/transfer refuse others, refuses a plan whose snapshot changed, new offline `transfer` (residual to the NEW snapshot after home + re-detection; refuses > 3 mm). Old CSV logs are refused (new columns).
- Mock (scan_results/side_probe_lateral_20261130/README.md): side chain ok at the lateral stop for every level 0-50 when forced (auto switches to top from L20). r depends on the blade level for the same box (L0 -> L30: -4.3 toward / +2.9 up mm = TCP-vs-blade vector turning) -> measure at the cut level. e2e L30: transferred offsets put the cut start on snap2 exactly where the snap1 plan was; untransferred off by the shift. set_trial_params.sh works unchanged (set params, then left_cut.py plan --stop-at approach --entry lateral).
- Offline contact calib from the 11-30 touch frames discarded (apex finder on a cardboard edge; blade at the top crease). Always check apex_overlays.png.
- 07:20 (offline): apex finder fix in the WORKTREE only (`blade_tip.BG_PERCENTILE`, a corrugated edge in the window's left columns pulled the apex ~5 px onto the cardboard; test + real crops). Re-run = `scan_results/side_cut_camera_align_20261021/blade_tip_standoff_20261130d_finderfix` (apex 921.8/424.8, same pixel as 02:22 within 1 px; new hand-eye sha). Its -5.6 mm height "FAIL" is the 07:05 stop's own residual: no-contact depth = PLANNED standoff, so it is not an absolute blade tip; the hand-eye changes the apex numbers <= 0.3 mm (ANALYSIS.md there). Use for measure-only WITH a baseline from the same file; absolute only by contact on the flat side face. Overlay NOT rebuilt (the operator's probe runs from it; the probe does not use find_apex).

## 2026-11-28 Side probe: stale blade calibration + raised-entry hover probe (2 builders + lead fixes; MOCK/offline only; OVERLAY `install_sideprobe_20261128`, NOT in the main install; real cell untested, UNCOMMITTED)

- Cause of the 11-25 crosshair offset: the knife camera turned ~4 deg on its loose mount (handpiece -60 px, holder screw -43 px vs the 11-15 calibration frames); blade-tip calibration AND hand-eye are stale. Also the probe default hand-eye was the stale 10-13 file (now the 11-11 run_trim one). URDF TCP unchanged.
- New: `side_cut_blade_check` (pre-cut PASS/FAIL + where the apex is now), probe `blade_calib_health` + reasons `blade_calib_mismatch` / `blade_tip_handeye_mismatch` (ok false), `blade_tip_calib --apex-guess/--prev-blade-tip`, `side_cut_hover_probe measure|baseline|apply` (read-only; offsets = baseline runs' offsets + (r - baseline), cap 4 mm), launch `none` = empty value, `save_live_frames_s`. Source: worktree side-cut-stability (230 + 19 tests pass).
- Mock: at the raised hover and the cut start the probe uses the TOP chain for every level 25-50 (camera 49-74 deg from the top normal); recovered hidden offsets within 0.2 mm; e2e apply moved the cut start by the correction within 0.05 mm; a 60 px blade shift is refused. Dual coordinator side_probe is NOT raised-entry compatible (absolute up; fails closed by its cap).
- Next (operator approval per motion step): fix mount -> blade check FAIL expected -> redo hand-eye + contact blade-tip calib -> top chain at the hover on real frames (measure only) -> measure-only trial runs -> baseline -> apply with a cut-start stop first. Full write-up: scan_results/side_probe_raised_20261128/REPORT.md. set_trial_params.sh hard-codes the offsets (left-arm thread's script).

## 2026-11-19 Measured lid lift added to the side-cut up (2 builders + lead review fixes; advisor-fable reviewed; mock-verified both arms; in the MAIN INSTALL since 2026-11-19 11:2x (operator OK); real cell untested, UNCOMMITTED; rollback scan_results/side_edge_lift_20261119/rollback/)

- Detector (seam-detection session) writes snapshot `side_edge_lift_m {left, right}`: lid 5-25 mm inside each side edge above the published plane (new 445x308 box: left 2.6-3.8, right 1.6-2.7 mm; old box -0.2). Since 2026-11-19 12:11 (seam session, main install) it is measured against the PUBLISHED plane (query_depth.recover_surface_points), so it matches surface_normal / the snapshot points by construction; values moved <= 0.37 mm on replay, all other snapshot keys identical. Not clamped by the detector (by design): out-of-range values are refused by the planner rather than omitted.
- Executor planning param `left_cut_side_edge_lift_enabled` (default false = plans bit-identical): up = left_cut_offset_up_m + lift of this arm's face (right executor: file right via rotate_180), varying search only; lift outside [-3,+8] mm or sum outside [-8,+10] mm REFUSES; enabled + field absent = plans with WARN. Summary/log line "side edge lift: ...". New `side_edge_lift.hpp`, `test_side_edge_lift.cpp`.
- UI card: switch "add measured lid lift to up" per arm (saved/restored, Reset = off), snapshot lift shown before Plan, used lift after Plan, red warnings (no line / snapshot without lift). Help text now says saved offsets ARE auto-restored. app.js deployed as a MERGE with the seam/inspection session's 10:50 and 11:15 edits (only the card hunks applied; their inspection.py / test untouched).
- Operator: manual up must drop by the lift when on. Current up values to confirm (UI saved 2.5/3.1 mm 11-16 vs face_offsets.json 4.2/6.5 11-15). Real check: left_arm_single approach (tools/left_arm_single, --set the offsets) + ruler.

## 2026-11-19 Angled side-cut blade for "wall outer" cartons (builder + lead fix; advisor-fable reviewed; mock-verified; in the MAIN INSTALL since 2026-11-19 (operator OK), real cell untested, UNCOMMITTED; rollback scan_results/angled_side_cut_20261119/rollback/)

- Survey `scan_results/side_face_layers_20261118/`: box A (main test box, 39 runs) is WALL OUTER on both side faces (wall fold outermost, flap ends 5-6.5 mm behind the face); the parallel blade (dual overrides: 8 mm in, 7.5 mm under top) slices the fold. Box B (1 run) likely flaps outer. Scene camera cannot tell the two apart (`scan_results/scene_cam_face_layers_20261119/`); a knife-camera look before planning could.
- New planning param `left_parallel_target_down_deg` (default 0 = bit-identical plans, checked on 2 cases): candidates ranked by |true blade down-angle - target| (fixed + varying search; `left_angled_blade.hpp`), refused if max_tilt or a theta_p cap is below the target, and (review fix) candidates with theta_p > target + step dropped. Mock box A, wedge tip (inward 0.005, up +0.004): 15/20/25 deg plan the full 298 mm stroke at constant angle; fixed search at 20 refused by the joint3 contact gate. 230 tests. Evidence `scan_results/angled_side_cut_20261119/` (README, impl/).
- UI (2026-11-19, builder + lead CSS fix, in the MAIN INSTALL, UI was not running): "blade down-angle (deg)" on the Side-cut offsets card (left_parallel_target_down_deg, 0..25, optional key, saved/auto-restored like the offsets), and the achieved angle from the executor's "angled blade:" /rosout line per arm, with a WARNING when an angle > 0 is held but the plan returned no line. 769 UI tests; browser-checked on the stub backend (real /rosout path untested). Rollback tgz in scan_results/angled_side_cut_20261119/rollback/.
- NOTE: the UI auto-restores saved offsets at start (offsets_auto_restore=True, the card's help text says otherwise) and Apply overwrites the saved file; the operator's usual left offsets were toward 7.5, up 2.5, back_up 2.5, top_across 1 mm (right 10 / 3.1 / 1.5 / 5).
- Next (operator approval each): real left arm at 15 deg: air pass +10 mm knife off -> knife-off pass at gap height -> one cut; tape cut = pass/fail (steep start once failed to cut tape).

## 2026-11-16/17 In-sequence knife-camera correction of the side cut + probe stability (builder + lead; advisor-fable x2; MOCK ONLY, in the MAIN INSTALL since 2026-11-17, UNCOMMITTED)

- **Probe stability** (`src/side_cut_vision`, from worktree `.claude/worktrees/side-cut-stability`): ramp refinement off, corner opt-in, new fields `height_reference` (face_edge), `below_face_edge_mm`, `view_mode`; `scan_results/left_start_correction_20261115/probe_shift.py` has new guards. 147 tests pass.
- **Coordinator** (`src/dual_cut_coordinator`, from worktree `.claude/worktrees/side-probe-correction`; new `side_probe.{hpp,cpp}`, `test_side_probe.cpp`): sequence mode only. Per arm `side_probe_mode_left|right` = off (default) | measure_only | apply; `side_probe_on_fail` = original (default) | stop. Plan time adds stationary "side probe measure" (dwell 4.0 s), "shift in" (1.2 s) before the side ENTRY and "shift out" (1.2 s) after the last FINISH/LIFT (~+6.4 s per arm). apply = quintic Cartesian shift + constant shift of ENTRY/CUT/FINISH, local re-validation of the shifted range with detected_carton shrunk by toward. Rule: toward = measured standoff - planned standoff; up = below_face_edge - (-1.8) (absolute). Caps toward 0..12, up -3..10 mm, acc 0.45 / vel 0.2 rad/s. Report: `side_probe` object per arm. 233 tests pass.
- Mock evidence: `.claude/worktrees/side-probe-correction/scan_results/side_probe_correction_20261116/` (FK shift = requested to <0.01 mm, all fallbacks, mode off unchanged). Pre-deploy backup: scratchpad `main_before_side_probe_deploy.tgz`.
- **Not done:** byte-compare of mode-off goals vs before (only segment-name compare); real cell untested. Right arm needs a blade-tip calibration before its probe numbers are usable.
- **Next (operator approval needed for motion):** measure_only on the LEFT arm (watch frames used, still_dev, decision timing), then shorten the dwell; first apply with toward/up max 6 mm and `side_probe_on_fail=stop`.

## 2026-11-14 GR00T (joint + EEF, one inference code; MERGED, EEF camera fit = stretch merged 11-15), new EEF models + script run from the page 11-15, goal-onehot model + "Add a model" page 11-16, hub readability, Run from the Models page, cutting UI look, install clean-up (UNCOMMITTED)

Operator (2026-11-14, after seeing the hub): the look "is right but not easy to read"; "fix the groot model and since it has two model the
regular one and the eef one so combine the inference code for it"; no observe mode on the real cameras for now; stay in mock (the robot is in
use); the replay send race is OK ("i think its okay for the replay gap" = accepted residual, no lease inside the controller); the missing
packages may go into the main install "if needed"; "remove the old build"; "use other subagent to revise the cutting ui looks"; the Models
page must be able to Run a model too; "run this on hucenrotia ai" (my reading: do the heavy build / test work there).
Evidence and briefs: `scan_results/vla_hub_groot_20261114/` (`BRIEF_HUB_LOOK.md`, `BRIEF_CUT_UI_LOOK.md`, `BRIEF_GROOT_REMOTE.md`, rollbacks
`before_vla_hub.tar.gz`, `before_dual_cut_ui.tar.gz`).
- DONE (lead): overlays `install_gate`, `install_patch`, `install_vision` and `build_gate`, `build_patch`, `build_vision` deleted (no process
  used them; the main install is newer); the texts that pointed to them were updated (`tools/left_arm_single`, `src/side_cut_vision/README.md`,
  `dual_cut_system.launch.py` log text).
- DONE 2026-11-14 07:23 (after a reboot of this PC, no ROS process running): `install/{rebel_tcp_gui,side_tape_diag,srdf_collisions}`
  and their `build/` folders deleted; `dual_cut_ui` rebuilt into the MAIN install (the new look and the fonts are installed; the
  `install_ui` overlay was NOT rebuilt and still has the old look).
- DONE 2026-11-14 hub readability + Run from the Models page (builder; lead read the file list, ran the tests and checked screenshots at
  1440 / 1024 / 500 px, `scan_results/vla_hub_groot_20261114/shots_hub/`): base text 15px, nothing below 12px, new text tokens
  (`--text #dedede`, `--text-2 #b4b1b1`, `--text-3 #a09d9d`, `--border #343333`), table header / zebra / hover rows, Run column on the
  Models list (lead moved it next to Name), Run + hint + statistics tiles and runs table on the model page (shared code
  `VH.modelStats`, `VH.modelRunButton` in `common.js`). Only `static/{style.css,common.js,datasets.js,models.js}`, the frontend smoke
  tests and the README changed. Tests: 958 passed, 52 skipped (lead's own run). Report `SUMMARY_HUB_LOOK.txt`. The narrow icon rail is
  68px now (was 56px).
- DONE 2026-11-14 cutting UI look (builder; lead compared with the backup, ran the tests, checked a screenshot with the test stub,
  `shots_cut_ui/main.png`): `src/dual_cut_ui/dual_cut_ui/static/style.css` rewritten with the hub's tokens and fonts
  (`static/fonts/`, one `data_files` line in `setup.py`), `app.js` and `index.html` byte-identical, 3 new look tests, 643 passed,
  11 skipped. The carton sketch keeps its blue background / lines (drawn by `core.py`, not touched). NOT in the install yet: needs
  `colcon build --packages-select dual_cut_ui`, not done while the real stack runs from the main install. Report `SUMMARY_CUT_UI_LOOK.txt`.
- DONE main install: `compal_cut_task_msgs` and `rebel_mocap_follower` built in (log `main_install_add_pkgs.log`); `install_bt` is
  redundant now (not deleted, not asked).
- DONE 2026-11-14 09:10 GR00T joint + EEF, MERGED INTO THIS TREE (Claude Sonnet on hucenrotia-ai, thread "GR00T joint+EEF unified
  inference for vla_hub", folder `~/vla_groot_20261114/` there; lead fetched `result2/`, checked the four sha256, read the diff of the
  production files, applied `changes.diff` with `patch -p2` (clean, identical to the remote tree file for file), ran the tests here).
  Evidence: `scan_results/vla_hub_groot_20261114/remote_result2/{SUMMARY.txt,changes.diff,changed_files.tar.gz,evidence.tar.gz}`,
  rollback `before_merge_groot.tar.gz`, screenshots after the merge `shots_merge/`.
  - ONE client for both kinds: `tools/groot_inference/groot_ros_rollout.py` (optional config block `model.eef`; `process_groot_reply`
    is the one function the terminal tool AND the hub use), shared `rebel_fk.py`, new configs
    `rollout_config_right_mocap_eef_clean.yaml` (model B) / `_segmented.yaml` (model A), `replay_eef_logs.py`, `hf_offline_shim/`
    (only with `GROOT_HF_OFFLINE=1`; off by default here), `start_server.sh info`. `james_client/` is kept as the record of 9 Nov.
  - Hub: `variant: joint | eef` from the checkpoint, checkpoint step selection, identity of what the unit really runs, load progress,
    refusal of a unit that runs another checkpoint, EEF gap in records / statistics, camera-key and arm check of the chosen dataset.
    `config/targets.yaml` and the guard files are unchanged; no gate value of an existing config changed.
  - Tests HERE after the merge (lead): hub 996 passed, 60 skipped; `groot_inference` 147 passed (client venv); `node --check` and
    `py_compile` OK. On hucenrotia-ai (Docker): hub 992 passed / 63 skipped / 1 failed (needs the data drive, same on the snapshot),
    mock end-to-end with the stub 12 passed, replay of the 25 real EEF logs (978 queries): 895 accepted by both, 82 refused by both,
    1 refused only by the unified gates, 0 refused only by the EEF client.
  - Real checkpoints there (A5000, offline): `real_right_3flaps` ready in 132 s, model B in 191 s, 6.3 GiB each; adoption after a hub
    restart, second load 409, unload OK. Offline check joint model on its training set reproduces the old numbers (MAE 0.0074, ratio
    to holding still 0.38). Mock robot, real models: joint = observe 30 queries, execute 60 s with 19 segments, no gate refused,
    tracking RMS 0.014 deg; model B = observe 30 queries (EEF gap median 0.61 cm), execute ENDED BY THE HUB'S 60 deg ENVELOPE after 12
    segments (66 deg from the start pose; no chunk gate refused). OPEN (operator): is 60 deg the right envelope for this task?
  - NOT done: model A against a real server (checkpoint not copied; stub only); model B offline numbers are on a dataset it was not
    trained on (plumbing check). Before any REAL run of an EEF model the unified terminal tool still needs: HardwareState / drive
    monitor, stall stop, `--step` prompts, `--go-start` (`james_client` has them). Real model runs from the hub stay refused.
  - Camera fit = STRETCH, MERGED 2026-11-15 (round 3 of the same remote thread, finished 2026-11-14 09:32; result in
    `scan_results/vla_hub_groot_20261114/remote_result3/`, sha256 checked; backup of the 10 files `before_round3.tar.gz`). Operator
    took the lead's recommendation on 2026-11-14 (the mocap recorder squashes the full 16:9 picture into 640x480; the colleague's
    client and the 9 Nov runs stretched; NOT checked on the EEF training set itself, which is on the colleague's cluster). Both EEF
    configs say `preprocess.fit: stretch` (nothing else in them changed, lead compared the parsed YAML); `refuse` / `crop` per run
    with `--set preprocess.fit=...`; a config without the key is invalid, the code default stays `refuse`. Also: limits row and
    run-form sentence say what the fit does (`policy_core.py`, `policy.js`), READMEs, tests. `test_frontend_smoke.py` hunk did not
    apply (readability tests at the same place): its one new test was appended by hand. An EEF model now runs on a 16:9 dataset
    in the hub (record says `fit: stretch`). The running hub was NOT restarted (a restart changes the token): it already reads the
    configs per request; only the wording of the "camera fit" limits row is old until the next restart.
    Tests here after the merge: groot_inference 149 passed; hub suite 1004 passed, 61 skipped (run alone). A first full run that
    shared the machine with `graphify update` and the groot tests gave 12 errors, all in `test/robot/test_robot_manager_real.py`
    (file not touched; passes alone 39/39; error text not kept, cause not confirmed, load is the guess). Remote (Docker): mock e2e 13 passed.
    Stretch vs crop, model B on `real_right_3nov_clean_v1` (16:9, NOT its training set, config instruction, n 264): MAE ratio to
    hold-still 1.750 / 1.770, first-step median 0.0166 / 0.0149 rad, cosine median 0.095 / 0.067, gate pass 91.3 / 90.9 %, EEF gap
    median 0.80 / 0.68 cm. No real difference; the model is worse than holding still on this foreign set either way, so this does
    not show which fit matches training.
  - Left on hucenrotia-ai (ours): `~/vla_groot_20261114/` (`in/` 34 GB, `groot_home/` 31 GB, image `vla-groot-client:1`,
    `work_round2/`, `result2/`, `result3/`), unit `vla-groot-result` (serves `result3/` on port 8766 to this PC only; can be stopped
    now). The leftover socat PID 188682 is gone.
  - The LAN share is gone: unit `vla-lan-share` stopped, folder `~/.cache/vla_lan_share_20261114` deleted.
- DONE 2026-11-17 hub: model copy on an internal SSD, kept hub address, cutting-UI ideas carried over to the run flow (two builders in
  parallel + lead; UNCOMMITTED; hub restarted twice while idle, LIVE). Operator: "keeping disk and an option to save the model on the SSD
  would be nice, also inspect the changes that happened yesterday on the cutting ux, if we can apply that here apply it". Briefs
  `scan_results/vla_hub_groot_20261114/BRIEF_LOCAL_COPY_TOKEN.md`, `BRIEF_RUNFLOW.md`; shots `shots_local_copy/`, `shots_runflow/`.
  - **Copy on this computer** (`vla_hub/local_copy.py`, `model_server.py`, config `local_model_copies` in `config/vla_hub.yaml`): "On this
    computer" block on a GR00T model's Run page; locations `system` (`~/.local/share/vla_hub/models`) and `ssd2`
    (`/media/farhan/FE7A74E27A7498DB/vla_hub_models`, the Windows data disk, desktop-mounted, may be absent after a reboot). Copy = separate
    low-priority process into `.partial`, sha256 of what was read, local re-read compared, manifest `<step>.vla_hub_copy.json` next to the
    folder. A load uses the copy only while every local AND drive file still has the recorded size + mtime (drive = reference). A server
    started from a copy is reported with the CATALOG path (`identity.checkpoint`) + `checkpoint_local`, so `script_run._foreign_match` is
    unchanged. Refusals: copy during a hub load / script run / terminal script; load of a step being copied; remove while a server runs
    from it. `min_free_after_gb: 10`: `/` (4.0 GB free, 100 %) cannot take a copy today.
  - **MEASURED by the lead on real data** (separate test hub, port 8198, own unit `groot-server-leadtest` port 5557, test folder on the
    second SSD, all removed afterwards; the operator's `groot-server` pid 2043783 untouched): copy of `new_mocap_flaps_norm` step 6000
    (12.6 GB) 182 s at 78 MB/s; load from the copy **341 s (5 min 41 s)** against about 11 min from the drive; remove refused while loaded,
    done after unload. NOT 3 min as guessed: the server's venv (15 GB), the Isaac-GR00T code and `hf_home` are also on the drive
    (`~/groot` is a link to it). Moving those to an internal disk is the next step for load time (NOT done; needs room on `/` or a venv on
    the NTFS disk). Side effect of the test: `<drive>/groot/logs/server.log` now has the test server's start as its LAST marker, so
    `start_server.sh logs` shows those lines until the next real start.
  - **Kept address** (`auth.py`, `__main__.py`): token in `~/.cache/vla_hub/token` (0600; next to the URL file, so a test hub with its own
    `VLA_HUB_URL_FILE` never reads it); `--new-token`, `--per-run-token`. Verified on the live hub: same URL after two restarts. Media
    cookie and the Robot page's control id are still per run (videos need a reload, Robot page "Take control" again).
  - **From the cutting UI's 2026-11-16 changes** (saved offsets, approve-all / sticky switches, draw-to-label + cut statistics, lag fix):
    the script card remembers the last STARTED settings per model and the ROS values per target (`<store>/script_runs/last_settings.json`;
    order: this tab's edits > last run > defaults; "Back to the defaults"); "Run again with the same settings" (goes to the checks and the
    confirmation, never starts by itself) and "Use these settings" per history row; "How did it go?" (Success / Partial / Fail + note) on
    the ended run and an outcome control in the Runs list, both writing the Runs page's sidecar; "Results so far" per model and flap
    (`runs.model_tally`, built with the catalog, not per poll) on the script card and on the Runs page filtered to a model. Lag check:
    polled requests answer in 1-6 ms (`/api/runs` 3.8 s only when its 30 s cache refreshes): nothing to fix. The confirmation click for a
    moving run stays.
  - Tests: full suite by the lead **1416 passed, 68 skipped** (was 1301). NOT tested: a copy onto `/`; a real-target run with remembered
    settings; a rating of a real run from the page; Models-page line per model (not built).
  - 2026-11-17 archives DELETED on the operator's word ("if the model is already unpacked, delete the model"): the four model `.tar` in
    `~/Downloads` (new_mocap_flaps_norm, new_mocap_flaps_segmented_rebel_lid_eef, rebel_front_5ep_wp_eef, wp_by_rounds_v21_eef), after
    every file in each was compared by sha256 with the unpacked model on the drive (all the same, incl. the script and instruction text of
    new_mocap_flaps_norm under `guides/`). `/` went from 4.1 GB to 51 GB free, so the System SSD can now take model copies too.
  - 2026-11-17 (afternoon, lead, small) pages hung for minutes: the catalog rescans the drive every 30 s under its lock and the drive was
    saturated by other sessions (a `find /` walking the whole drive, bag analyses). Fix `Catalog._get` (`vla_hub/catalog.py`): an expired
    state is handed out at once while ONE background thread rescans; only the first read and the read after `refresh()` / `invalidate()`
    wait (so an import's last step or a rating can still wait on a busy drive). Test `test/test_catalog_stale.py`; suite 1422 passed,
    66 skipped (run in two parts: the first full run stalled on the busy drive and was stopped). Hub restarted (same address).
    On the operator's word the terminal-started `groot-server` (wp_by_rounds_v21_eef) was stopped; new archive
    `~/Downloads/wp_fast_flaps_rebel_eef.tar` is the operator's first own try of "Add a model" (another thread unpacks the same
    archive by hand to `/media/farhan/FE7A74E27A7498DB/gr00t_models`: not the hub's, the hub does not see it).
  - 2026-11-17 (evening, builder; lead reviewed + 290 tests re-run) "Add a model" has "Where to keep it": drive only (default) or drive +
    a copy on a `local_model_copies` location; field `local_copy` of `import_model`, checked before unpacking; after the import the copy
    of the highest step is started through `ModelServer.copy_start` (all its refusals apply; a refusal leaves the import done and says
    so). Brief `scan_results/vla_hub_groot_20261114/BRIEF_IMPORT_COPY.md`, shots `shots_import_copy/`, tests
    `test/test_model_import_copy.py`, `test/test_frontend_import_copy.py`; builder's full run 1451 passed, 68 skipped. Hub restarted.
    REAL test 2026-11-18 (lead, operator's request): `wp_fast_flaps_rebel_eef.tar` imported, Runs like new_mocap_flaps_norm (page:
    steps spaced differently, 0..15 step 1 vs 0..30 step 2: CHECK before a robot run), copy on ssd2: unpack ~3 min, copy 159 s, step
    4000 `valid`. Its bundled gr00t_real_infer.py is a newer version with flap_monitor + flap_reference_wp_fast.npz (kept for reference,
    not run). Another session keeps a hand copy in `/media/farhan/FE7A74E27A7498DB/gr00t_models` and serves it from a terminal.
  - 2026-11-18 (builder; lead reviewed + 231 tests re-run; builder full run 1493 passed, 68 skipped) opt-in LAN access on the
    operator's word ("do the code change", after being told: plain HTTP, token visible on the network, real-robot script start
    possible): `--lan IFACE|ADDR` (+ `--lan-net`), listens on 127.0.0.1 + that address only, clients outside its subnet 403 before
    routing, Host/Origin accept that address, `~/.cache/vla_hub/url_lan`. Brief `BRIEF_LAN_ACCESS.md`, `vla_hub/lan.py`,
    `test/test_lan_access.py`. The hub unit now runs with `--lan wlo1` (192.168.50.46). ufw is ACTIVE: the rule
    `sudo ufw allow from 192.168.50.0/24 to any port 8097 proto tcp` is NOT added yet (sudo prompt not answered). Note: the Wi-Fi
    network also holds the robot controller's Wi-Fi address (192.168.50.133); never use `--lan enp4s0` (wired robot network).
    Start command now: `systemd-run --user --unit=vla-hub --collect --working-directory=<repo> <repo>/tools/vla_hub/run_vla_hub.sh --no-open --lan wlo1`.
  - 2026-11-18 (builder; lead reviewed + 355 related tests re-run; builder full run 1545 passed, 68 skipped) Robot page card "Real robot
    driver" on the operator's word ("its okay we can run it since the local is only lab network, so the button just run the terminal
    command"): start / stop `ros2 launch rebel_dual_table_description dual_table.launch.py hardware_protocol:=rebel` as systemd user unit
    `vla-real-stack` (wrapper `tools/vla_hub/run_real_stack.sh`), domain / localhost fields prefilled from the last values used on `real`
    (else config: 11), confirmation for start and stop, refused while any real ros2_control_node runs (one stack per cell) or any node on
    the chosen domain. A driver started in a terminal is shown, never stopped. Brief `BRIEF_REAL_STACK_BUTTON.md`, shots
    `shots_real_stack/`. NOT tested with the real launch (never by an agent). allow_motion unchanged (false).
  - 2026-11-18 (builder; lead reviewed + 237 related tests re-run; builder full run 1585 passed, 68 skipped, 1 timing test failed once,
    passes alone) script card finds the five robot names (joint states topic, arm prefix, head / wrist camera topic, controller) on the
    chosen domain: one read-only rclpy child (`vla_hub/robot/name_detect_child.py`, list topics + one JointState message, 8 s cap),
    tags found / choose one / not on the robot, typed values win, never blocks a run. INCIDENT: the builder's test hub auto-filled
    domain 15 from the operator's running real stack and made one ~5 s read-only look there (subscribed /joint_states); reported.
    NOT tested on the real robot graph.
  - 2026-11-19 (builder; lead reviewed + 235 related tests re-run) the script card's arm prefix may be EMPTY (robot with plain
    joint1..joint6, single-arm launch): sent as `--arm-prefix ""`, detected (`""` found when it is the only set; a side match wins),
    the only FollowJointTrajectory server is proposed when the prefix is empty; hint "Empty = no prefix". Lead fixed the test
    `test_an_imported_profile_naming_a_missing_script...` (read caplog; it failed under pytest's log capture). `test_token_file.py::
    test_two_runs...` fails only while the HDD is saturated (the first catalog build reads dataset parquet files; IO pressure ~14 %).
    The operator's hub `vla-hub` was found STOPPED (clean stop 2026-11-18 19:25, before the 21:12 reboot); restarted 11-19 with --lan wlo1.
  - 2026-11-19 UI declutter (operator: "too much text"): Sol (gpt-6.2-sol) 5/10 and Fable 4.5/10 rated the pages
    (`scan_results/vla_hub_groot_20261114/REVIEW_UI_ANSWERS.md`); two builders in parallel (Robot page / other pages, briefs
    `BRIEF_UI_DECLUTTER_*.md`). New shared helpers `VH.fold` (details with remembered state) and `VH.help` ((?) tooltip) in
    common.js; Robot page: status strip, "Inference server" card, tabs (terminal script / hub client / replay), checks: only
    non-ok inline + "N checks ok" fold, command behind "Show command" (full in the confirmation); `script_note` check no longer
    "ok" (non-blocking); Runs: 6 columns + "More columns", 25 per page; model page: one run history (5 + show all), folds.
    Page heights (real data, 1440 px): runs 16772 -> 1708 px, robot 3968 -> 1870, GR00T model 5771 -> 2062
    (`shots_ui_review/` before, `shots_ui_after/` after). Nothing removed. Not exercised: a real-target run with the new layout.
    Note: another session deleted the TurboVLA runs on the drive (operator request there) and moved this week's GR00T
    checkpoints to /home/farhan/gr00t_models with symlinks left on the drive; the hub lists 10 GR00T models, 0 TurboVLA.
    Round 2 rating 7/7 -> round-3 builder fixes (`BRIEF_UI_ROUND3.md`: scoped replay warning, note_mock not ok, shared mock
    stack row, "Set up run ›", nowrap key columns, empty states once, job identity, VH.help disclosure) -> round 3: Sol 8
    (Robot 7), Fable 8 (Robot 8) (`REVIEW_UI_ANSWERS_3.md`). Full suite 1635 passed (test_live_catalog deselected: it still
    expects >= 4 TurboVLA models). OPEN (both reviewers): a page-level REAL cue for the Terminal script's real target (strip
    item + realFlags), replay tab label "mock only (real: plan)", guard "Names checked on domain undefined" (script_run.js:293);
    Fable: Models row height, duplicate offline tile, sticky-th band in More-columns tables.
    Rounds 4-5 (builder, `BRIEF_UI_ROUND4.md`, `_ROUND5.md`): page-level REAL cue for the Terminal script target (strip item,
    badge "TERMINAL TARGET: REAL", sticky red domain line, "Review real arm motion" / "Start real arm motion"); preview
    sequencing + server-checked `spec_digest` (`script_run.py` `spec_digest`, `start(expect_digest)`, 409 on mismatch,
    required for moving/confirmed/real starts); names-not-checked note; model_server status never builds the catalog on the
    request thread (`catalog.peek_models`; fresh hub status 0.2 s instead of > 60 s). Lead: test_token_file start_hub now
    isolates every data root (the two subprocess-hub tests read the real drive before). Full suite 1669 passed.
    Round 5 scores: Sol 8 (Robot 7.5), Fable 8.5 (Robot 8.5) (`REVIEW_UI_ANSWERS_5.md`). OPEN, found by BOTH: the confirm
    card is keyed to the spec, not the digest: a same-key preview in flight when the card opens can swap ui.pv (new
    command/digest) under a ticked box and doStart sends the new digest (script_run.js ~:216-225, :555, :606) -> bind ack
    and Start to the digest captured when the card opened. Also open: server checkpoint identity not in the digest (Sol M,
    Fable S); sticky cue overlaps the confirm heading; :992 sets ui.pv without pvSpec/previewKey; stale "checks ok" while
    updating; tools/vla_hub is untracked (not versioned); no real-hub screenshot of the real-target flow yet.
    FIXED 11-19 (lead, operator "implement the fable fix"): the card captures `ui.confirmDigest`/`confirmSpec` when it opens
    (`openConfirm`), closes when `ui.pv.spec_digest` changes, `doStart` sends the captured spec + digest (taken before any
    await), a 409 asks for a fresh preview; :992 now sets pvSpec/previewKey. Test R5 in `test/frontend_round5.js` (fails on
    the old code, passes now); full suite 1671 passed. Still open: checkpoint identity in the digest, the small UI items above.
    11-19 lead: Models "Last change" back as a default column (MM-DD, full date in title; declutter had hidden it).
    Round 6 (operator "review the ui and ux of all pages" + "okay start it"): UI/UX review with UX_FEATURE_STEPS.md (95
    features) -> Sol UI 8 / UX 7, Fable UI 8 / UX 7.5 (REVIEW_UI_ANSWERS_6.md). Builder (BRIEF_UI_ROUND6.md) did: real
    card names the resolved arm (was always "right"), lists the notes, shows the server line; the preview's `server` block
    (backend, model, checkpoint, step, stub, outside, port, instance unit/pid/started_epoch) is IN spec_digest, so a
    same-port server replacement after the confirmation is a 409; cue overlap, "checks: updating…"; Models status as a dot
    (date column fits); Runs default columns Time/Model/Instruction/Duration/End/Outcome + "N runs not rated" chip, run
    page rating saves at once; Robot model picker on the plain page, another model's failed server worded as such, outside
    driver domain labelled apart; LAN line one line. Lead polish: date header wraps, driver section one line. Full suite
    1696 passed. NOT done (later): Reports index, replay click count, Software stop placeholder, dataset-link placement.
    Round 7 (11-20, operator "fix the item that needed first then rate"; builder, BRIEF_UI_ROUND7.md): Software stop always
    in the top bar (grey/disabled when idle) + state line (sent / ended / standstill), Reports index (filter, count, folds,
    10 rows + Show all), mock replay auto-Plan from an entry query + merged "Confirm and start replay (mock)" (page sends
    the first Confirm itself, mock only), model page "Link datasets" row (`?link=1`), dataset page order, Models name
    filter. Full suite 1716 passed. Re-rating: Sol and Fable both UI 8.5 / UX 8 (REVIEW_UI_ANSWERS_7.md).
    FIXED 11-20 (operator "okay fix it"; builder, BRIEF_UI_STOPLINE.md): the stop state line is tied to the run actually
    stopped (stop response `stopped_run_id`/`stopped_real`, `script_run_id`/`script_real`; summary `cancel_confirmed`;
    standstill/cancel read only from the job with that run_id), "Cancel NOT confirmed" shown, three "Stop sent" wordings,
    bad and real-"unknown: check the arm" (warn) lines never auto-clear (× dismiss), line in an overlay strip (no top-bar
    height). Lead checked: the stale-job test fails on the old app.js, passes now; full suite 1730 passed; hub restarted.
    OPEN (operator 11-20 "leave it as it is for now"): replay auto-confirm not bound to the Start response's job id (robot.js:861/:1215) and has
    no expiry while planning; digest: outside server by pid only, checkpoint by path only; small polish (Runs End status,
    Reports cap 100 / video-only, Models filter vs charts, dataset link wall). `names_on_robot` stays a non-blocking note
    (operator decision 11-20, Fable had suggested blocking or a second tick).
    11-25 operator "setup the new mocap_fb_gr00t" (~/Downloads/mocap_fb_gr00t-20261124T122545Z-1-001.zip, colleague's
    thor_flaps_48ep, GR00T N1.7, right arm, front OR back flap, 3 cameras head / wrist_right / knife_left, guide THOR_FLAPS.md):
    the archive holds the DATASET and the run scripts, NOT the checkpoint (checkpoint-3000/-6000 are on nano4). Lead unpacked
    the dataset to <drive>/datasets/thor_flaps_segmented (48 ep, 30 fps; the hub catalog lists it) and the scripts to
    <drive>/groot/guides/thor_flaps_48ep/run_as_received/ (gr00t_real_infer.py = nov15 sha 2f1f7e10, rebel_fk.py = 3f1c625e,
    flap_monitor.py = the colleague's REAL one ce27ab4e, gr00t_real_infer_thor_flaps.py 85b3f0ce). NOT done: checkpoint
    (operator fetches it from nano4 as .tar/.tgz into ~/Downloads, then "Add a model"); hub script-run support (script_run.py
    requires --model-type and knows two camera topics; the thor script takes --flap front|back and --knife-left-topic, and its
    knife_left default topic is unconfirmed on the real cell); nov15's placeholder flap_monitor.py left unchanged.
    CORRECTION (operator): the model IS on this PC: ~/gr00t_models/mocap_fb_gr00t/mocap_flaps_eef/thor_flaps_48ep_eef_config/
    checkpoint-10000 (Gr00tN1d7, 12 GB; .tar next to it, 11-25 16:43), set up 11-24 for terminal runs there (run_thor.sh,
    thor_run.py = 4:3 centre crop, go_start_pose.py, RUN.txt; cell topics: head /camera/color/image_raw/compressed, wrist_right
    /arm_right/gripper_camera/image_raw/compressed, knife_left /arm_left/wrist_camera/color/image_raw/compressed). That folder
    belongs to the other session's area: read only. Not in the hub yet (no import, no script-run support).
    11-25 operator "have it in the same script, running it also runs the server and the inference" (builder, lead checked
    the diff): run_thor.sh there now starts or reuses a LOCAL server (unit groot-thor, 127.0.0.1:5557, checkpoint-10000;
    refuses another checkpoint or a foreign server on the port; `server` / `status` / `stop`; REMOTE=1 = old nano4 path),
    then runs the inference unchanged; the server stays up. Original kept as run_thor.sh.orig_20261125; RUN.txt updated.
    Tested with a test unit on 5558: load 33 s, reuse 0.08 s, one real inference from episode 0 frame 0 returned a chunk
    near the front start pose, refuse cases, dry chain on domain 189 stops at the camera wait; GPU freed. NOT run on the robot.
  - DONE 2026-11-26 hub (builders, UNCOMMITTED; briefs BRIEF_OTHER_MODELS.md, BRIEF_BUTTON_FEEDBACK.md):
    (a) Add a model takes .zip too and the kinds groot / lerobot (ACT...) / dit, others refused; non-GR00T go to `models_home`
    (<drive>/models/<id>), listed with runnable:false (no hub run, model server refuses, hidden from the Robot model pick).
    Every model has an image fit (crop | stretch | unknown; asked on import, editable on the model page, <store>/model_image_fit.yaml);
    info only, nothing in the run path reads it. thor_act was trained on thor_all = the stretched dataset_v2 sets, but its
    run_thor_act.sh crops: check before real runs. (b) every button: spinner / aria-busy / disabled while its request runs,
    double press swallowed, stop / cancel controls never disabled, activity bar after 400 ms, wording ("Cancelling..."...).
    Full suite 1787 passed; test_live_catalog (known) and test_job_env_is_exactly_the_target_env (timing flake under load,
    passes alone and in its file twice) failed. The hub was not running; not restarted.
  - DONE 2026-11-26 hub trim (builder, BRIEF_HUB_TRIM.md): measured on the real catalog, every warm GET <= 31 ms; the lag was the
    first page after a start (drive scan, 1-12 s) -> Catalog.warm() in a thread at start; episode_series double jsonable removed
    (35-43 -> 25-31 ms); unused imports/locals + validate_script_args + 2 CSS rules removed; safety files (guard, lease, hwcheck,
    script_run, replay/policy_job) left as they are. JSON of 20 GETs byte-identical. Suite 1790 passed, only test_live_catalog failed.
    Left for the operator: pyarrow preload (-1.1 s first episode, +78 MB), Downloads listing per import-page poll (15 ms).
  - DONE 2026-11-26 (operator "78 mb is fine ... ask fable ... apply it"): pyarrow preload in Catalog.warm (datasets.warm_reader,
    one meta/tasks.parquet read; lead). Fable review applied by builder: versioned static files long-cached (fonts 1 day),
    background catalog rebuild outside the lock with a generation counter, build-time log, other-model walk memoised,
    memo_ttl_s 30 -> 90 (terminal runs show up within 90 s or on Refresh), ros_check once per /api/robot poll, gzip only with --lan.
    Fable advised against payload trimming / JS lazy-loading (not worth it on localhost). Suite 1795 passed, test_live_catalog failed.
  - DONE 2026-12-02 (operator "after the previous pc clean it causing the server to broke"; lead): the 12-01 offload
    (~/HDD_offload_2026-12-01.log) left HDD checkpoints/new_mocap_flaps_norm/checkpoint-6000 and .../new_mocap_flaps_segmented_rebel_lid_eef/
    checkpoint-12000 as link LOOPS (HDD -> ~/gr00t_models/<m> -> HDD); DirEntry.is_dir raised ELOOP and every catalog page answered 500.
    Fix: util.scandir_safe returns SafeEntry (is_dir/is_file never raise); find_groot_models warns per unreadable link and skips it.
    Test test_models.py::test_link_loops_and_dead_links_do_not_break_the_catalog; suite 1795 passed (test_live_catalog deselected).
    Hub restarted (vla-hub, --lan wlo1), all pages 200. THE TWO MODELS' WEIGHTS ARE GONE LOCALLY: the offload verified against the HDD
    "backup", which was only a symlink to the SSD copy, then rm -rf'd the SSD copy. wp_by_rounds_v21_eef's SSD target was already missing.
    Dead links left in place (deleting them needs the operator's OK). Recovery = the original archives (colleague / training box).
  - DONE 2026-12-04 (operator "why i cant import ... rightfix_aug400.tar, adjust it and also import it parallel"; builder, lead review): "Add a model" now accepts a GR00T package whose weights are in a folder named plain `checkpoint` (only as the single checkpoint; step from trainer_state global_step, else conf.yaml max_steps; extracted as `checkpoint-<step>`), and runs up to `model_import_max_parallel` (default 2, 1..4) imports at once (jobs `model_import:<id>`, per-import progress/cancel; same archive / same id refused; free-space check subtracts running imports). Imported `wp3cams_BFRL_rightfix_aug400` (checkpoint-20000, right eef, from seq_BFRL_aug400 ckpt 80000, same I/O) WITHOUT run settings (no template: the same-kind models have none); weight SHA256 OK vs the package. Suite 1848 passed. UNCOMMITTED. Client folder ~/gr00t_models/wp3cams_BFRL_rightfix_aug400 (operator OK 12-04): aug400 client files copied unchanged + the new model's small config files (identity for the run record; NO weights there, server loads them from the drive via the hub), run_cell.sh header/echo updated; its 23 copied client tests pass. Off-track reference still the _aug one.
  - DONE 2026-12-04 (operator "import all the log run that has been recorded" with their labels; builder, brief BRIEF_RECORDED_RUNS.md,
    UNCOMMITTED): config recorded_run_roots (default ~/gr00t_models; <root>/*/real_infer_logs and */*/real_infer_logs, read-only):
    565 runs (jsonl + paired <ts>_rec recorder folder = one run; recorder-only ACT folders = kind `recorded`), model link by folder
    name. Trial labels from <model>/trials/<session>/trials.jsonl (189/189 matched, aug400): outcome = hub rating, else derived
    (success only when EVERY flap of the trial opened (lead fix 12-04: 4-flap chains that stopped early were "success"), some opened/partial -> partial, else fail; unsafe = fail; nothing attempted -> unknown; rule applied after the memo), derived
    on read, never written to the sidecar; runs filter by session. Recorder media via /media/run_rec (only files the scan listed);
    MPEG-4 Part 2 videos get an on-demand H.264 copy in <store>/cache/rec_video (vla_hub/rec_video.py, one ffmpeg at a time,
    cap rec_video_cache_gb 5). Live: 727 runs, first video 0.3 s, cached 0.002 s. Cold catalog build after hub start 10 s (was ~6 s).
    Suite 1827 passed (test_live_catalog deselected, known). Live: 60 success, 31 partial, 94 fail, 4 unknown.
  - Open for the operator: the 26 terminal runs of 11-16 are unrated (20 + 6); whether to move the server environment off the drive.
- DONE 2026-11-16 (late evening) hub "run a model" workflow review + six improvements (builder + lead; UNCOMMITTED). Operator:
  "Yes add that too [stop button], evaluate all the workflow and if we can improve it improve it". Facts behind the choices: 26 real
  runs that day were all from a terminal, none from the hub; a bag was recorded by hand (4 bags, 17 GB, once without the drive-status
  topic); switching models needed a terminal; the drive is NTFS over fuse (a load = about 11 min).
  - A `stop_outside_server {backend, pid}` (`vla_hub/model_server.py` `stop_outside`): the hub may now stop a server it did not
    start, ONLY by this explicit action after the page's confirmation. Refused unless: state `foreign`, the unit's fresh MainPID
    equals `pid`, no hub load / script run / robot job is active, and no terminal client of this user runs (read-only /proc scan for
    `gr00t_real_infer.py` / `groot_ros_rollout.py`, never signalled). Page: "Stop this server" and "Switch to this model" (stop or
    unload, then load).
  - B `record_bag` on a script run: `ros2 bag record -o <run_dir>/bag` of joint states, both camera topics and the arm's
    `hardware_state_topic`, started just before the script and stopped on every end path; best effort (never blocks or stops the
    run). Page default: ticked for a moving run on a real target.
  - C Runs page: hub script runs (exact model from `command.json`) and the terminal logs under `groot/guides/**/real_infer_logs`
    (model from the folder name; the `--model-type` guess is no longer used for goal-onehot logs or under `guides/`). The 26 runs of
    the day are listed with the right model.
  - D `#/robot?model=<id>`: heading "Run a model", order = server card, script card, then the hub's own mock client as its own card.
    E ROS domain: warning when no detected stack has the run's values, fill-in when exactly one non-mock stack runs (not when another
    session's mock stack is up too; then the "Use" button). F tab title says when a load finished.
  - Checked by the lead: full suite 1301 passed, 68 skipped; hub restarted 18:51 and again after two wording edits; live: a stop with
    a wrong pid is refused and `groot-server` kept its pid; previews with the bag; the Runs API. The builder stopped a DUMMY unit
    through the real `systemctl` path and recorded a real bag on domain 187. NOT run: stopping or switching the real server, a script
    run from the page on the mock or the real robot, a bag on the real domain.
  - Not built (operator decisions): a local copy of the checkpoints on the internal disk (would cut the load from about 11 min to
    roughly the 3 min of a warm reload, but needs about 12 GB per model and / has 23 GB free with 37 GB of archives in `~/Downloads`);
    keeping the hub's address the same across restarts; a button for an archive's script (stays a deliberate edit of
    `script_runs.yaml`). Evidence `scan_results/vla_hub_groot_20261114/{BRIEF_WORKFLOW.md, shots_workflow/}`.
- DONE 2026-11-16 (evening) hub script-run card matches what the operator ran in the terminal (builder + lead; UNCOMMITTED).
  Operator: "you can see this [inference thread] to see the parameter that can be set to run so adjust it on the ui too".
  - What the operator did by hand that day (20 real runs of the colleague's script with `new_mocap_flaps_norm`, logs in
    `<drive>/groot/guides/new_mocap_flaps_norm/run_as_received/real_infer_logs/`): flap Back 12 / Front 6 / Right 2, speed 0.5 or 1.0,
    `--go-start` on 18 / off 2, `--max-steps` 1500 or 3000, `--step` 3 times. The inference thread made the folder `run_as_received/`
    (colleague's 15 Nov script unchanged, `rebel_fk.py`, and a PLACEHOLDER `flap_monitor.py` written by that thread on the operator's
    "just use the james code": the off-track monitor is off). At 16:38 that thread switched `groot-server` to `wp_by_rounds_v21_eef`.
  - `config/script_runs.yaml` new shape: `python`, `default_script`, `scripts.<name>` (`path`, `sha256`, `files` = every imported file
    pinned, `features`, `note`), `models.<id>.script`. `nov09` = the 9 Nov file (four older models), `nov15` = `run_as_received/`
    (`new_mocap_flaps_norm`, args `--model-type segmented --goal-onehot`). The file is re-read per preview / start. When the
    colleague's real `flap_monitor.py` arrives: copy it there, replace its hash, delete the `note` (the yaml header says how).
  - New run options (server-side validated, `vla_hub/robot/script_run.py`): `go_start` (off removes `--go-start`), `max_steps`
    1..20000 (replaces the profile's value, never doubled), `start_pose` (6 numbers inside the ReBeL joint limits, passed as ONE
    token `--start-pose=...`; checked against the real script's parser: the space form fails for a negative first value). Preview
    returns `last_end_pose` (last logged `q` of the newest finished moving hub run of that model and target; it is the pose at the
    start of the last round, not the exact end). Page: checkbox, step limit with a time estimate, six pose fields + "Use the end of
    the last run", first-motion sentence on the confirmation card, "Use" next to a detected ROS stack, options in the history table.
  - Model server truth (`vla_hub/model_server.py`): a unit that is active with another MainPID than the recorded one is no longer
    reported as the hub's ready server (it was: the hub said `new_mocap_flaps_norm` for 80 min while `wp_by_rounds_v21_eef` ran). A
    server started outside the hub now shows what it runs (model, step, answers ping; cached per MainPID). The script run accepts
    such a server when its checkpoint is verified to be this model's; the hub still never stops it (terminal:
    `systemctl --user stop groot-server`) and the hub's own model run keeps its rule.
  - Checked by the lead: full suite 1249 passed, 67 skipped; hub restarted 17:50 (idle; new token); live previews: the
    `wp_by_rounds_v21_eef` command equals the terminal command of the thread and its server check passes (started outside the hub,
    verified); `new_mocap_flaps_norm` gives `... --goal-onehot ... --goal-sequence LidBack --execute --speed-scale 0.5 [--max-steps 600]
    [--start-pose=...]` and is refused while the other model is loaded; a start pose of 10.47 rad is refused. NOT run: no script run
    was started from the page with the new options (mock or real); the builder's page checks used a fake script and a stub server.
    Evidence `scan_results/vla_hub_groot_20261114/{BRIEF_SCRIPT_PARAMS.md, shots_script_params/}`.
  - Not exposed on purpose: the script's own safety thresholds (`--max-start-dev`, `--max-step-rad`), flap-done / monitor tuning.
    Open: a "stop the server started outside the hub" button (today a terminal command); past script runs on the Runs page.
- DONE 2026-11-16 new GR00T model `new_mocap_flaps_norm` + hub page "Add a model" (lead + builder; UNCOMMITTED). Operator: "this is
  the new model add to the ui, and for the next model how to add it to the ui so i dont need to call you everytime".
  - Model (lead): archive `~/Downloads/new_mocap_flaps_norm.tar` (training name `flaps_k16_norm`, checkpoint-6000, RIGHT arm, EEF)
    unpacked to `<drive>/groot/checkpoints/new_mocap_flaps_norm/checkpoint-6000`. NEW KIND: state also has `goal_onehot` (4 numbers,
    flap order front / back / right / left). Unified client: `groot_ros_rollout.py` got the optional block
    `model.goal_onehot {state_key, instructions}` (one-hot = index of the run's instruction; any other instruction is refused at
    config check; `compare_modality` knows the key); config `rollout_config_right_new_mocap_norm_eef.yaml` (= the new segmented
    config + that block + this checkpoint's training range, much narrower on joints 4, 5, 6); seed catalog entry + link; README
    paragraph. `test_groot_unified.py` + `james_client`: 156 passed.
  - Checked against the real server (hub load 667 s; 7316 MiB GPU in use with it): `offline_check.py` on `mocap_right_31oct_clean_v1`
    (foreign set, plumbing only), n 347: no modality problem, ratio to hold-still 1.04, cosine 0.61, gate pass 82.1 % (52
    training_range + 30 state_in_training_range of the fails: narrow range), EEF gap median 0.41 cm, latency 118 ms. Evidence
    `scan_results/vla_hub_groot_20261114/newmodels_20261116/`.
  - The archive also held a NEWER `gr00t_real_infer.py` (sha256 `2f1f7e10...`, 563 lines: `--goal-onehot`, flap-done stop, off-track
    monitor, `--start-pose`) and `inference_instruction.txt` (`--model-type segmented --goal-onehot --execute --speed-scale 0.5`);
    both kept in `<drive>/groot/guides/new_mocap_flaps_norm/`. That script imports `flap_monitor.py`, which was NOT in the archive
    and is not on this PC or the drive: it cannot run until the colleague sends `flap_monitor.py` (+ `flap_reference.npz`). The hub's
    script run still starts only the 9 Nov file, which has no `--goal-onehot`: NO script-run profile for this model. Multi-script
    support in `script_runs.yaml` is NOT built.
  - Operator 14:26: "for now can we test inference it without the ui, send it to the inference thread": handed to the T3 thread "Run
    GR00T Inference on igus Robot" (full brief sent there; it works with the operator from the terminal). The model server (unit
    `groot-server`, port 5555) was left loaded with this model for it.
  - "Add a model" (builder; lead read `model_import.py`, ran the tests, fixed the date column (was UTC) and made the two hub-death
    tests skip when a real `groot-server` is loaded): Models page -> Add a model (`#/models/add`). Lists `.tar/.tar.gz/.tgz` in
    `model_inbox_dirs` (default `~/Downloads`), "Look inside" (one pass, nothing extracted; refuses unsafe names, links, missing
    weight files), form Name / Runs like / Instruction, copy as job `model_import` into `checkpoints/.import-<id>-<time>` then rename
    to `<id>` (never overwrites; the ONE place outside the store the hub writes), then run settings in the store:
    `<store>/imported_models.yaml`, `<store>/rollout_configs/rollout_config_<id>.yaml` (the "runs like" model's config with the new
    training range + instruction), script-run profile copied, sidecar note. No hub restart. A model of an unknown kind is still
    unpacked and listed, with a sentence on what differs; "Already on the drive, without run settings" offers the settings step alone.
    README section "Adding a model from the page". Hub suite: 1205 passed, 67 skipped (2 of them the hub-death tests while a real
    server is loaded). Screenshots `scan_results/vla_hub_groot_20261114/shots_add_model/`, brief `BRIEF_ADD_MODEL.md`.
  - NOT automatic, by design: a new kind of model (new inputs / cameras) and a new version of the colleague's script.
- DONE 2026-11-15 ~10:50 hub "script run": the colleague's tested terminal script started from the Robot page (builder; lead read
  `script_run.py` and the backend diffs, ran the tests, fixed two test bugs; UNCOMMITTED). Operator 2026-11-15: "for running the robot
  we can use the james script like before that we already test and work on the robot ... the ui should just act like the same like
  we run it on the terminal ... no need to type the command just click". Brief `scan_results/vla_hub_groot_20261114/BRIEF_SCRIPT_RUN.md`,
  summary `SUMMARY_SCRIPT_RUN.txt`, backup `before_script_run.tar.gz`, shots `shots_script_run/`.
  - WHAT: card "Run with the terminal script (gr00t_real_infer.py)" on `#/robot?model=<id>`. The hub launches the UNCHANGED file on
    the drive `groot/inference_code_20261109/rebel_flap_gr00t/gr00t_real_infer.py` (the 9 Nov real-run script = the file in the 15 Nov
    guide; refused when its sha256 or `rebel_fk.py`'s differs) with `~/venvs/gr00t_client/bin/python3`, own session, pty. Modes = the
    guide's steps (`config/script_runs.yaml`): Test (`--snapshot`, no motion), Step by step half speed, Continuous half speed, Full
    speed. Buttons: Enter, n (next flap, segmented models), q, Stop now (Ctrl+C = SIGINT to the group, then SIGTERM after 5 s,
    SIGKILL after 3 s more). Profiles for wp_by_rounds_v21_eef (guide args), model B, model A, new segmented.
  - GATES the hub adds (nothing else: NONE of the replay guards are in this path): tested file hash; the hub's model server must be
    ready for THIS model; one run at a time and not together with a hub robot job; a run that moves needs target key
    `allow_script_runs` + the confirmation click (checkbox "I am at the robot with the E-stop within reach") + the controlling page;
    it gets Ctrl+C when that page is silent > 5 s (leaving the Robot page stops it), when control moves, on the top-bar Software stop,
    and when the hub shuts down or dies (PR_SET_PDEATHSIG).
  - `config/targets.yaml`: NEW key `allow_script_runs: true` on `mock` AND `real` (set because of the operator's request above);
    `real.allow_motion` is STILL false (the hub's own replay engine). ROS env of a run = the target's; on `real` editable in the form
    (file says 11 / 1; the real dual stack of 15 Nov ran on domain 15 with localhost-only 0; the card lists the `ros2_control_node`
    environments it finds as a hint).
  - Record: `<drive>/vla_hub/script_runs/<time>/{command.json,console.log,real_infer_logs/,snap/}`; past runs are a table on the card,
    NOT on the Runs page.
  - VERIFIED by the lead: 166 launcher / page tests; end to end with the REAL script on domain 188 localhost-only against a fake
    robot node + stub server (`VLA_HUB_SCRIPT_E2E=1`, ROS sourced): 3 passed (Test wrote both snapshots; step_half Enter, Enter, q:
    start move + one chunk, exit 0; Stop during a trajectory: cancel reached the action server); full hub suite 1086 passed, 65
    skipped; real hub preview shows the guide's command with the cell's names. Lead fixes: a race in the media test; the hub-death
    test started a hub that overwrote and removed `~/.cache/vla_hub/url` (now `VLA_HUB_URL_FILE` in the test); the mock-target note.
  - NOT TESTED: the real robot (nobody ran it); the mock target end to end. KNOWN: (1) on the mock target a script run has NO camera
    images (the camera player is only started for a hub model run), so the script stops with "not everything arrived"; (2) on Ctrl+C
    the script itself prints "Failed to cancel the trajectory ... press the E-stop" + an rclpy traceback although the cancel reached
    the fake action server (rclpy's SIGINT handler shuts the context first; same in a terminal); (3) the 9 Nov runs with this script:
    6 of 8 ended with right joint 2 drive disabled, and it has no drive monitor / stall stop (the patched copy
    `tools/groot_inference/james_client/` has them but was never run on the real arm and is not used here).
- DONE 2026-11-15 two new GR00T EEF checkpoints added to the hub (lead, no subagent; UNCOMMITTED). Archives from the operator in
  `~/Downloads` (`wp_by_rounds_v21_eef.tar`, `new_mocap_flaps_segmented_rebel_lid_eef.tar`, 12.6 GB each, left in place) unpacked
  to `<drive>/igus_nvidia/groot/checkpoints/`: `wp_by_rounds_v21_eef/checkpoint-6000` and
  `new_mocap_flaps_segmented_rebel_lid_eef/checkpoint-12000` (top folder in the tar was `..._config`, renamed to the tar's name).
  Both: GR00T N1.7, RIGHT arm, video head + wrist_right, state/action eef_9d + single_arm, hub shows `variant: eef`.
  - `new_mocap_flaps_segmented_rebel_lid_eef` (training set `new_mocap_flaps_segmented`, on the colleague's cluster): same layout
    as model A (action delta 0..30 step 2). NEW `tools/groot_inference/rollout_config_right_new_mocap_eef_segmented.yaml` = model
    A's config with ONLY `training_range` replaced by this checkpoint's `statistics.json` action/single_arm min/max rounded inward
    (min `[-0.4252,-0.5107,0.2487,-3.0294,-1.5561,-1.6964]`, max `[1.3688,1.6556,2.343,2.101,1.546,3.0434]`; wider than A on
    joint 1 max and joint 5 min, narrower on 4 and 6); new test in `test_groot_unified.py` keeps the two files equal apart from
    the range. ASSUMED, NOT CONFIRMED: task texts = A's four flap sentences, step time 1/15 s, start pose = A's (none of them is
    in a checkpoint). Seed: `models.<id>` + `links.rollout_config_models`. Verified here: loaded through the hub (ready 642 s
    from the USB drive, 6318 MiB, identity = this checkpoint, no modality problem), `offline_check.py` on
    `mocap_right_31oct_clean_v1` (NOT its training set; config instruction, stride 90, n 347): MAE ratio to hold-still 1.13,
    cosine median 0.55, gate pass 95.1 %, EEF gap median 0.44 cm (p95 1.45), latency median 163 ms
    (`scan_results/vla_hub_groot_20261114/newmodels_20261115/`). Server unloaded afterwards. No mock run made yet.
  - `wp_by_rounds_v21_eef` (training set `waypoint_by_rounds_v21_eef`): action delta 0..15 (consecutive frames), relative
    action per step about 5x smaller than the mocap models, state range quite different (e.g. joint 4 -1.98..0.69).
    The operator handed over the colleague's guide the same day (`wp_by_rounds_v21_inference_guide.tar.gz`, unpacked in
    `scan_results/vla_hub_groot_20261114/wp_guide_20261115/src/`: `Guide_EN.html`, `run_infer.sh`, `start_server.sh`, reference
    photos; its `gr00t_real_infer.py` is BYTE-IDENTICAL to the 9 Nov client on the drive and its `rebel_fk.py` to ours). From it:
    ONE run opens the front, back and right flap in that order, instruction "open the front, back and right flaps of the
    cardboard box" (the only sentence), `--model-type clean --max-steps 3500`, fps 15 (photo frame numbers vs times = 15 frames/s),
    `--go-start` to `[0,0,1.047,0,0.873,0]` (at the edge of the checkpoint's range: confirms it is the episode start), images
    stretched to 640x480, the model never stops by itself, known weakness: repeats a flap or stops after one. The guide's
    topics (`/dual_arm/gemini336L/rgb/image_raw`, `/dual_arm/wrist_right/rgb/image_raw`) are the colleague's; our config keeps
    the cell's. NEW `tools/groot_inference/rollout_config_right_wp_by_rounds_eef.yaml` = model B's config with its own
    instruction, `training_range` (min `[-0.6693,-0.013,0.8638,-1.9807,-1.6002,-0.6258]`, max
    `[0.7314,1.1506,2.338,0.6888,0.8784,1.8537]`) and `execution.max_steps` 3500 (was 1500); gates as model B's (stricter than the
    guide's client: 0.1 / 0.05 rad, 0.1 rad/s). Test in `test_groot_unified.py`; seed link + notes. Verified here: loaded through the hub
    (ready 668 s, 6318 MiB, identity = this checkpoint, no modality problem); `offline_check.py` on `mocap_right_31oct_clean_v1`
    (a FOREIGN set with another task: plumbing only; n 347): EEF gap median 0.74 cm, latency median 121 ms, first-step median
    0.005 rad, gate pass 32.6 % because 232 samples have a state outside this model's much narrower training range, cosine median
    0.03 (its motion has nothing to do with that set). Server unloaded afterwards. No mock run made yet.
  - `tools/vla_hub/README.md` has "Adding a new GR00T checkpoint". Hub restarted 09:09 (unit `vla-hub`, new token in
    `~/.cache/vla_hub/url`). Tests after everything: groot_inference 151 passed; hub suite 1005 passed, 61 skipped.
  - Models list: sortable "Last change" column (date of the newest checkpoint file; first click = newest first; `models.js`,
    `common.js` `firstDir`, one page test; checked in a headless browser at 2560 px).
    Screenshots `scan_results/vla_hub_groot_20261114/shots_newmodels_20261115/`.
- DONE 2026-11-14 ~09:50 hub readability, second pass (builder; lead compared with the backup `before_read2_static_tests.tar.gz`,
  ran the tests, checked fresh screenshots at 2560x1340, `scan_results/vla_hub_groot_20261114/shots_read_final/`, brief
  `BRIEF_HUB_READ2.md`, report `SUMMARY_HUB_READ2.txt`). Operator: "Improve the readability of the ui". Cause found: the operator's
  monitor is 2560x1440 at 27 inch, OS scale 1.0, so 15px text was small and every line / table / tile ran across 2300 px. Now:
  all sizes in rem, root `calc(clamp(15px, 11px + 0.3125vw, 19px) * var(--text-scale, 1))` (15px up to a 1280 window, 19px at
  2560); "A-" / "A+" in the top bar (steps 0.85 / 1 / 1.15 / 1.3 / 1.5, `localStorage` key `vla_hub_text_scale`); running text at
  most 75ch; content column 110rem except on pages with a data table; tables as wide as their content; tiles 20rem, model cards
  22rem; stronger section / label hierarchy; the "Link guessed automatically" sentence on model cards is a "link guessed" chip
  (sentence in its title). Lead's own edit: `td.clip` in list tables may break inside a word (the 13-column Runs table hid its
  Outcome column at 2560). Only `static/{style.css,common.js,index.html,datasets.js}`, the two frontend smoke test files and one
  README paragraph changed. Known: at text scale 0.85 the smallest labels fall below 12px (the operator's own choice of a smaller size).
- The hub runs again on this PC since 2026-11-14 09:13: systemd user unit `vla-hub`, port 8097, token URL in `~/.cache/vla_hub/url`
  (stop: `systemctl --user stop vla-hub`).
- Domain note: the real stack above is on ROS domain 15, not 11. Treat 11 AND 15 as real.

## 2026-11-13 vla_hub: connected dataset -> model -> run flow, model loading, model runs on the MOCK robot (builders + lead; MOCK ONLY, UNCOMMITTED)

Operator (2026-11-13): the pages "feel disconnected"; wanted: dataset -> models trained on it -> pick a model -> Run ("run means load
and we can move to the robot to actually inference it") -> statistics per model (run outcomes, tracking error, time, error, trajectory,
video). Picked the design "Dataset page" and the colours "Rerun greys with cards" ("lets try this first"), menu on the side, one Software stop.
I took this as the go-ahead to BUILD phase 5 in mock (my reading). Evidence, briefs and builder reports: `scan_results/vla_hub_flow_20261113/`
(`BRIEF.md`, `PHASE5_STAGE1_BRIEF.md`, `PHASE5_STAGE2_BRIEF.md`, `SUMMARY*.txt`, `shots*/`, `final/`, `diag_mocap31/`, backups `before_*.tar.gz`).

- Shell: side menu (rail below 1100 px), top bar `#212121` with the page path, neutral greys from Rerun's theme, ONE Software stop (top bar;
  the Robot page reports its job to the top bar in the same update, so there is no 5 s gap any more). The job card has no stop button.
- Dataset page (`#/dataset/<id>?model=<id>`): cards of the models trained on the dataset (Run / Statistics), tiles (runs and how they ended,
  marked outcomes, tracking error, inference time, offline error) and the runs of the selected model; a row opens trajectory + video in place.
  Numbers that the data does not hold read "not recorded". Datasets list has a "Models" column next to the name.
- Model loading (`vla_hub/model_server.py`, `GET /api/model_server`, actions `load_model` / `unload_model`): one server at a time through the
  existing start scripts / units (`turbovla-server`, `groot-server`) or a stub child (mock tests). The hub records what it started, adopts it after
  a restart, and never stops a server it did not start (shown as "foreign" with the terminal command). Verified for real with TurboVLA
  `mocap31-10k`: ready after 203 s, sha matched the profile pin, 2082 MiB, adoption after hub restart, unload in 1.1 s. GR00T load NOT tried.
- Model runs (`vla_hub/robot/policy_job.py`, `policy_core.py`, `dataset_camera_player.py`, page `static/policy.js`): modes observe / execute,
  MOCK TARGET ONLY (the manager refuses every non-mock target first; the guard files, `replay_job.py`, `pathcheck.py`, `targets.yaml` are byte
  identical to before). Every policy segment goes through the replay engine's `Runner.run_goal` (live pose prepended, what is checked is what is
  sent), gates from the rollout config (never loosened), envelope (60 deg from the start pose, time limit, segment cap), holds on stale / frozen
  camera, slow inference, old observation (> 0.5 s at send). Observe creates no action client and has no approach step.
  Mock cameras = a played-back dataset episode whose frame follows the ARM's position (state-synced; the first version played in wall-clock
  time and made the real model jump: every run was refused by `first_step`; diagnosis in `diag_mocap31/`).
  Lead's own check through the HTTP API (real `mocap31-10k`, mock, episode 0, 40 s): 86 queries, 86 segments sent, 0 dropped, ended by the
  time limit, inference median 27.6 ms (server 19 ms), tracking RMS 0.009 deg, 9.1 deg from the start pose. A Software stop after 8 s: stopped.
  This proves the plumbing, NOT the task: the mock arm follows commands exactly, there is no carton, and in 60 s the arm advanced only about
  5 to 7 s of episode time (0.1 rad/s cap, stop-and-go).
- Records: `kind: "policy"` (`outcome`, `inference`, `tracking`, `envelope`, `holds`, `source_episode`, `queries.jsonl`, `joints.csv`);
  status completed (time limit) / stopped / refused (gate) / failed. Stub runs are listed, never counted. Old rollout logs now give a tracking
  error from `exec.max_tracking_err`. `CACHE_VERSION` 4 (parsing changed; stores re-parse once).
- Tests: `cd tools/vla_hub && python3 -m pytest -p no:anyio -p no:cacheprovider test -q` -> 954 passed, 52 skipped (was 808 / 46 this morning).
  Mock end to end for model runs: `VLA_HUB_MOCK_E2E=1` (builder: 5 passed).
- Advisors on the execute design: advisor-fable agreed with "segments through run_goal" and added the observation-age rule, the prepended
  live pose and the per-segment deadline (all built); it warns that on the REAL path a segment costs about 1 to 1.5 s (lease release needs a
  holding controller) and that the acquire must wait for `free`. Astra (answer arrived after the build) also picks "segments through
  run_goal" for mock development and says it does NOT establish readiness for real execution. Its additions, NONE built yet, all are
  requirements for the real path (stage 4): (1) an explicit policy-run state machine with a bounded, interruptible barrier "previous lease
  ended successfully" between segments (no fixed sleep, no blind retry of an uncertain acquire); (2) a cap on the duration of ONE segment
  (if supervision disappears the controller finishes that segment), a bound on cumulative travel / oscillation, and the 60 deg / 180 s / 1 s
  numbers need task-specific evidence; (3) a stale input DURING a segment needs a defined cancel-and-verify, and after a hold the ensemble
  state must be discarded; (4) late, duplicated or out-of-order model answers must not survive a stop / restart / model change (run
  generation id); (5) the mock tests must run through `GuardHooks` (simulated real), today mock model runs use no guard; (6) TurboVLA
  "chunk" mode is labelled diagnostic in `groot_ros_rollout.py` (no temporal ensembling), so it is not a free way around the per-segment
  lease cost: with ensembling (one point per segment) the real path would be about 1 Hz. Both advisors: no observe on the real domain now.
- NOT done / open:
  - Real target: model runs are refused outright; no simulated-real test with the guard yet (stage 4 of the plan). `real` keeps
    `allow_motion: false`. Before any real model run: per-segment lease behaviour with the guard, a collision check per segment (the mock has
    no collision block, so that code ran in unit tests only), standstill proof for a stop BETWEEN segments (today the record says nothing then).
  - Observe on the real cameras (would put a subscriber on the real domain): not built, operator decision.
  - GR00T backend: load and run only unit-tested / stub; the EEF models of `james_client` are not runnable from the hub.
  - Videos: the mock target records none; the recorder hook is the phase 4 one (untested on the real cameras).
  - Gate limits of `rollout_config_turbovla_mocap31.yaml` (0.15 / 0.10 rad) were not changed; matched frames give a first step of about
    0.012 rad (max 0.028), so they are not the limiting factor.
  - Browser: the first two passes (ui-tester) covered the flow; the last fix rounds (state-synced cameras, status wording, standstill line,
    observe without approach) were checked by tests, by API runs and by screenshots of the result pages, not by a full click-through.
  - Small: the load log tail can start with lines of an older server; the head camera frame is sometimes > 0.5 s old under CPU load
    (segments dropped and recorded); a real-model unload race was fixed; the Overview page does not exist (never did).

## 2026-11-13 vla_hub UI restyle (builder + ui-tester + lead; visual only, MOCK ONLY, UNCOMMITTED)
- Operator: "make our ui look professional and more aligned with other robotics / hardware UIs" (design skill ui-ux-pro-max installed).
  Done for `tools/vla_hub` only; `src/dual_cut_ui` NOT touched (another session edits it): same tokens can be applied there later.
- Look: neutral graphite surfaces, colour only for state, one blue accent, 4-6 px radii, Inter + JetBrains Mono vendored in
  `static/fonts/` (OFL licences beside them; the page makes no external request), 14 px base, dense tables (sticky first column, long
  cells cut with an ellipsis at 28rem, multi-link cells wrap), one-row header with icon nav tabs, bottom status bar (`#chips` moved into
  `<footer class="statusbar">`), stepper for the three confirmations, check lines with icons. While Software stop or the REAL ROBOT badge
  is shown, job text + caption + stop button get their own band under the header; real-robot mode adds a yellow / black hazard stripe
  (`body:has(#real-badge:not([hidden]))`, no JS). Needs a browser with `:has()` and `color-mix()`.
- Files: `static/style.css` (rewritten around `:root` tokens), `index.html`, `plot.js` (`VH.tok`, colours from tokens, left margin 72),
  `models.js` / `runs.js` (chart colours), `robot.js` (3 display-only edits: step tag class `run` while approaching / replaying,
  "exited (code 0)" tag neutral instead of red, `num` class on two arms-table headers). No text, id, request or safety logic changed.
- Checked: 808 passed / 46 skipped (unchanged counts); two ui-tester passes in the Orca browser incl. a full mock replay through the page
  (plan -> confirm -> hold approach -> hold replay -> completed), 1440 / 1024 / 768 / 375 px (no sideways page scroll). Evidence:
  `scan_results/vla_hub_ui_restyle_20261113/` (BRIEF.md, SUMMARY.txt, shots/, shots2/, final/, `before_restyle.tar.gz` = rollback).
- Left as is: duplicate id `path-check`, header pill wording while step 1 waits, the Datasets and Runs lists still scroll sideways inside
  their panel at 1440 px (first column stays in view), stat tiles CSS exists but no page uses it.

## 2026-11-13 MAIN INSTALL REBUILT (lead; operator: "rebuild everything on the main install if it can"; real arms not moved)
- Built into `build/` + `install/` (`--symlink-install`, sequential, `-j4`, nice 19), two passes: 05:44 the 20 packages nothing had loaded
  (a real right-arm driver + gripper cameras on domain 11 and another session's mock test on domain 207 were running from the main install);
  06:03 the other five (igus_rebel, igus_rebel_msgs, dual_cut_msgs, usb_cam, rebel_cameras) after both real launches had been stopped with
  Ctrl+C in their terminals at 05:54 (NOT by the lead). Those five were already up to date: same sha256 before and after.
- New in the main install: executor `bed9bc72...` (was 10-31 `47d910ba...`) = carton height from the snapshot, 11-06 left reverse patch,
  11-10 left cut gate trim, all uncommitted executor work; coordinator node `9db66148...` (11-06 source); `dual_cut_ui` is now ALSO in the
  main install (with the "Cut | VLA" link and the other session's inspection page); `install_ui` rebuilt as well (same content; build it with
  `source install/setup.bash` and `--base-paths src/dual_cut_ui`, it needs dual_cut_msgs). Python packages are COPIES in the install even
  with `--symlink-install`: a Python edit needs a rebuild of that package.
- NOT built (never were in the main install): rebel_mocap_follower, compal_cut_task_msgs (in `install_bt`), rebel_medicine_grasp_*.
  Left in `install/` although removed from `src`: rebel_tcp_gui, side_tape_diag, srdf_collisions. Overlays `install_gate`, `install_patch`,
  `install_vision` are now redundant. Deleting any of these needs the operator's OK.
- Backup of the old binaries + old `install_ui`: `~/igus_backups/main_install_before_rebuild_20261113/` (SHA256SUMS).
- Tests from the main build: igus_rebel_moveit_config 204, dual_cut_coordinator 209, dual_cut_bringup 12, side_cut_vision 98 pass;
  dual_cut_ui 661 of 662: `test_placement_advisor.py::test_runtime_of_a_full_advice_search` (limit 1.0 s) took 1.08 s under load, alone it
  passed 2 of 3 repeats = a runtime limit, not a functional failure (not changed).
- Mock from the rebuilt main install (domain 226, localhost only, `mock_components/GenericSystem` confirmed): t054203 sequence plan 81.317 s,
  executed 83.6 s; `old` pose plan 80.208 s (both identical to 11-10); the 11-10 `live` pose (needs the gate trim) plans through the fallback
  order (2/4 and 3/4 in two runs, as before) and executed 79.4 s. The first t054203 attempt left no record: the test runner timed out on the
  right executor's `set_parameters` 77 s after its start (cause not found, the repeat and all later calls worked).
  Evidence: `scan_results/main_install_rebuild_20261113/` (install_main.sh, build logs, tests_main.txt, mock/).
- NOT DONE ON THE REAL CELL: nothing was launched on domain 11. The next real launch runs the new executor / coordinator: plan-only first,
  then a slow execute, both with operator approval.

## 2026-11-11 VLA hub UI: datasets, models, runs, robot replay (builders + lead review; MOCK ONLY, UNCOMMITTED)
- New `tools/vla_hub` (Tornado + plain JS like dual_cut_ui, port 8097, localhost + token; start `tools/vla_hub/run_vla_hub.sh`, README there).
  Pages: datasets (episodes, video + joint viewer, quality check, "Open in Rerun"), models (TurboVLA + GR00T, offline numbers, linked runs),
  runs (rollout logs, saved images, outcome label + notes), reports, robot. Reads the drive read-only; writes only `<drive>/vla_hub`
  (sidecar `catalog.yaml` for notes / outcome labels / dataset links, caches, replay run records). Seed links: `config/catalog.seed.yaml`
  (GR00T checkpoint -> dataset and run -> model links are GUESSES from config names; correct them in the UI).
- Robot replay (`#/robot`): replays a dataset episode or a past inference / replay run as one FollowJointTrajectory goal through the checks of
  `tools/mocap_dataset/replay_episode.py` (new optional `confirm` / `on_event` / `pre_goal` hooks and `prepare_series`; CLI behaviour unchanged,
  still TTY + typed yes). Plan -> Confirm -> hold Start approach -> hold Start replay; Software stop (cancel job + cancel-all, not an e-stop).
  Targets in `config/targets.yaml`: `mock` (domain 143, expected hardware `mock_components/GenericSystem`, UI can start/stop the dual-table
  mock stack) and `real` (domain 11, `Igus/Rebel`, `allow_motion: false`: loader + manager refuse; plan-only works offline). Fail closed before
  any goal: env domain, hardware `class_type` of the arm's components, action server, fresh joint states.
- Verified in mock only (`scan_results/vla_hub_mock_replay_20261111/`): dataset replay both arms, inference-run replay measured + commanded,
  stop / abort / refusals; browser tests of all pages and of the robot page (Orca browser, ui-tester). Tests: `cd tools/vla_hub &&
  python3 -m pytest -p no:anyio -p no:cacheprovider test` (296 pass, 10 skipped = mock e2e, enable with `VLA_HUB_MOCK_E2E=1`).
- Also changed: `rerun_view.py --connect URL`; `quality_report.py` video frame check now compares a shared mp4 with the rows of all its
  episodes (was a false "review" on v3.0 sets); dual_cut_ui header "Cut | VLA" link (`url_link.py`, display only, `core.py` untouched;
  built into the main install and `install_ui` 2026-11-13).
- Astra review 2026-11-11 (read-only, no files changed): "do not enable real replay yet". Lead confirmed in the code: (1) a stop signal that
  arrives between goal send and acceptance is absorbed (`Runner.run_goal`: `seen = self.sigint` after acceptance); (2) a goal whose acceptance
  answer takes > 5 s is abandoned without a cancel (no handle); (3) no pose re-check after the step-3 confirmation (the wait can be 10 min);
  (4) the manager does not cancel the goal when the job process dies, the agent quits on EOF without cancelling; (5) `hwcheck` falls back to
  "all components" when no component owns the arm's joints; (6) replay allows 0.55 rad/s^2 while controller.yaml says planned accel <= 0.4.
  (1), (2), (3), (6) are in `replay_episode.py` itself, so they also apply to the TERMINAL replay on the real arm today. Also raised, not
  re-checked by the lead: inference-run reconstruction (overlapping chunks, 5 s gaps, guessed arm), cancel-all hits both arms / other clients,
  "stopped" reported without verified standstill, takeover does not revoke pending confirmations, duplicated tab shares the page id.
  Required before real motion per Astra: stop latch + goal-UUID tracking, a motion lease that outlives job/server, re-validation before each
  goal, complete joint-ownership check, bounded start-pose distance or collision-checked approach, one motion authority shared with the
  cutting stack.
- Review fixes 2026-11-11 in `replay_episode.py` (builder, 3 rounds + 1 small pass, Astra re-checked after each round; MOCK + unit tests
  only, nothing run on a real arm): stop latch never re-based (no goal sent once latched; a stop during acceptance cancels first); goal UUID
  chosen by the client, "acceptance unknown" -> cancel by id for 15 s + exit FAILED with an E-STOP message (a later acceptance can still
  run: bounded recovery, not prevention); cancel confirmed only by a decoded result status 4/5/6, unconfirmed stop exits 3 (job: `failed`);
  after EVERY confirmation one observation window right before the send: two fresh sets of all six joints, within 0.1 deg (standstill),
  at the expected pose, plus driver health from `/<driver node>/hardware_state` (connected, activated, not latched, status_fresh,
  status_sequence advancing, no move_joint active, no disabled drive), also watched while the goal runs (silence > 0.5 s, sequence stuck
  > 0.4 s). That health check is REQUIRED unless `--mock-hardware` is passed AND the controller manager shows mock hardware (vla_hub passes
  the flag for the mock target only); the terminal user on the real arm never passes it. Default `--max-acc` 0.55 -> 0.40 (approach checked
  too): recorded episodes now need about `--speed 0.89-0.92` (the refusal prints the speed). New module `tools/mocap_dataset/hw_owner.py`;
  vla_hub `hwcheck` no longer falls back to "all components". Tests: mocap_dataset replay 169, vla_hub 322 (+14 e2e, passed in mock; re-run 11:35 on the FINAL code after the small pass: 14/14, evidence `scan_results/vla_hub_mock_replay_20261111/final_small_pass/`).
  Astra's final judgement: the four original findings are addressed for supervised terminal use. TO VALIDATE ON THE REAL ARM in a first
  short, slow, unobstructed run (cannot be settled in mock): the `component` name match of hardware_state, encoder noise vs the 0.1 deg
  standstill bound, hardware_state delivery jitter vs 0.3 / 0.4 / 0.5 s, cancel-by-id and real cancel deceleration. Still open for the UI
  real target (not built): motion lease outliving job/server, collision-checked or bounded approach, shared motion authority with the
  cutting stack, verified standstill after stop, takeover revoking confirmations, inference-run reconstruction.
- PHASE 4 (real replay from the UI) IN PROGRESS, 2026-11-11 evening. Operator said "okay lets do phase 4" (build approved; moving the real
  arm is NOT, `config/targets.yaml` `real` keeps `allow_motion: false`; nothing has run on a real arm). NOT READY: every independent review
  so far ended "not ready". State:
  - Design (after Astra + advisor-fable design reviews): first version = dual stack only (`dual_table.launch.py hardware_protocol:=rebel`,
    controllers activated by the operator, plus `rebel_dual_table_moveit_config move_group.launch.py ... allow_trajectory_execution:=false`
    for `/check_state_validity`); STRICT EXCLUSION of other command sources (refused while the coordinator, teleop, a rollout client, any
    other send_goal client or joint_trajectory publisher exists; no change to the cutting stack); a separate GUARD process holds a motion
    lease (Unix socket to the job, heartbeat from the engine's own loop, cancel by goal UUID, verified standstill); collision check of approach
    AND replay path against the live other arm with a canary state; three layers before motion (config flag, hold-to-enable switch with
    epoch + auto-off, Confirm / hold Start approach / hold Start replay; two confirmations when no approach is needed = accepted rule).
  - Built (builder agents, all uncommitted): engine hooks + plan-deviation watchdog + verified standstill in `replay_episode.py`
    (a topic message on `<controller>/joint_trajectory` REPLACES the trajectory while the goal stays active or ends SUCCEEDED: confirmed in
    mock, now detected); `tools/vla_hub/vla_hub/robot/{guard,lease,authority,guard_client,pathcheck,linewriter}.py` new, manager / replay_job /
    targets / run_source extended; API + page (`robot_api.py`, `server.py`, `static/robot.js`: server-issued page id, enable panel, page-silence
    watchdog 5 s, STOP NOT CONFIRMED block); tests incl. `test/robot/test_simreal_e2e.py` (real code path on mock, domain 143) and
    `test_movegroup_e2e.py` (path check against a real move_group in mock).
  - Reviews: Astra code review 1 (6 defects) -> fix round 1; review 2 (5 defects) -> fix round 2; reviews 3A + 3B (10 + 9 defects, files read
    completely) -> FIX ROUND 3 (items F1-F12, G1-G10) was INTERRUPTED: the local builder was stopped at ~22:11 after editing most files.
    On that tree (lead run): mocap_dataset 237 passed, vla_hub 681 passed without the e2e files; the e2e files have NOT passed on it and
    nobody verified that every round-3 item is implemented. Lead re-runs before round 3: simreal 22/23 then 23/24 (one timing-dependent
    scenario each), old mock e2e 14/14, movegroup 5/5.
  - OFFLOADED to hucenrotia-ai (operator request; this PC was restarted): T3 thread "hucenrotia-ai: finish vla_hub phase-4 fix round 3 and
    run all mock tests" (environment c83d531b-5176-4f98-b1dd-7c212bb13f65, thread
    mcp:launch:d76ae7aac58320a3d91a58590e9c69f3d4fc535d8954b5debd66ec11aa28f458, Codex gpt-6.1-sol because the Claude CLI is not installed
    there). It works in `~/vla_hub_phase4/` there (ws/ = src + tools, data/ = datasets without videos, docker image `vlahub-p4:latest`,
    containers `vlahub-p4-*`, always `--network none`), audits + completes round 3, runs both unit suites and the three e2e files (simreal
    twice), then asks gpt-6-astra for reviews 4A/4B (read-only, no fixes). RESULTS on that machine: `~/vla_hub_phase4/out/`
    (`REPORT_round3.md`, `FETCH.txt` with URL + md5, `result_round3.tar.gz` incl. `round3_remote.diff`, `REVIEW_4A.md`, `REVIEW_4B.md`),
    served on the LAN for 24 h.
  - 2026-11-12 00:25: the remote run STOPPED at 23:33 on the Codex usage limit (resets 01:38); a one-time T3 scheduled task at 01:45
    resumes it (needs this PC and T3 running). State when it stopped: container + workspace built; round-3 audit done with extra product
    fixes by the GPT worker (guard sends `granted` only after the lease record is durable, per-lease status-delivery proof, a late
    `progress` cannot clear a pending confirmation, control-lock tightening, missing-joint-name bypass for inference runs, bounded guard
    stdin read, enable-attempt counter covering the whole attempt); unit suites on its tree: mocap_dataset 237 passed, vla_hub 692 passed
    44 skipped; test_mock_e2e 14/14 (on an earlier tree); test_simreal_e2e one complete run 23/24 (G10 fixture), the next run on the
    latest code was near its end with G10 passing; NOT done: second simreal repeat, test_movegroup_e2e, mock rerun on the final tree,
    packaging (`~/vla_hub_phase4/out/` may still be empty), LAN server, Astra reviews 4A/4B. No ssh access from this PC to that machine:
    only a Codex child there can fetch or run things.
  - 2026-11-12 18:40: the remote run FINISHED at 02:11 (resumed 01:45). Its numbers (not re-run here yet): mocap_dataset 237 passed,
    vla_hub 692 passed 44 skipped, mock e2e 14, movegroup 5, simreal 24 passed in one run but the REPEAT had 17 passed / 7 failed /
    1 teardown error (cause open). Both Astra reviews (4A guard/lease/pathcheck, 4B manager/API/page) say blockers remain. Fetched,
    md5 OK, to `scan_results/vla_hub_phase4_20261111/remote_round3b_fetch/` (`result_round3b.tar.gz`, `REPORT_round3.md`,
    `REVIEW_4A.md`, `REVIEW_4B.md`). Operator asked for UI screenshots, then said "you can fix the feature on the background":
    FIX ROUND 4 delegated 18:40 to a Claude Sonnet child (T3 delegate_task, shared checkout): merge the remote tree (backup in
    `.../round4/local_before_merge.tar.gz`), UI findings U1-U6, review items 4B then 4A, simreal flake, all mock tests; evidence in
    `scan_results/vla_hub_phase4_20261111/round4/`. While it runs: do not edit `tools/vla_hub` / `tools/mocap_dataset`, keep domain 143
    free. AFTER it returns (lead): read the diff, re-run the tests, then Astra + advisor-fable review of the result (the GPT-written
    round-3 changes have had no Claude review yet).
  - Browser pass 2026-11-12 (T3 preview, interrupted local round-3 tree, scratch config with a `simreal` target = copy of `real` on
    domain 143 + test fakes): screenshots in `scan_results/vla_hub_phase4_20261111/ui_screenshots_20261112/` (21 files). Mock replay and
    simulated-real replay (enable, 3 confirmations, path check 502 states, guard) both completed. Findings: U1 confirmation card of a
    real-kind job says "There is NO collision check" and "Path check: not reported" although the await event carries the passed path
    check; U2 chip "<target>: planning only" while motion is enabled; U3 heading pill "real motion needs enabling" next to the
    "MOTION IS ENABLED" banner; U4 a refused stack start shows no message; U5 job card ~3000 px down the page; hold buttons need a
    visible tab (requestAnimationFrame; fails safe). To repeat such a pass: start the stack through the page API BEFORE the first
    `/api/robot` poll (the poll starts the simreal guard and then the mock domain is "not free"), and keep the preview tab visible.
  - 2026-11-12 21:10, FIX ROUND 4 DONE (Claude Sonnet child, report `scan_results/vla_hub_phase4_20261111/round4/SUMMARY.txt`, changes
    `round4/round4_vs_remote_round3.diff`): remote tree merged (18 files, backup `round4/local_before_merge.tar.gz`); U1-U5 fixed;
    every 4A/4B item coded with a regression test except two documented limits (status evidence before the first goal of a controller
    generation rests on graph facts; `service_is_ready()` still on the guard loop). Lock + lease-record directory is now
    `/tmp/vla_hub-<uid>` (records per PHYSICAL arm, `lease-<left|right>.state`). Lead read the product diff (1,566 lines) and re-ran
    everything (`round4/lead_rerun/status.txt`): mocap_dataset 348 passed, vla_hub 776 passed 43 skipped, mock e2e 14/14, movegroup 5/5,
    simreal 23/24 then 24/24. The one failure is a HARNESS flake (`test_b_foreign_motion...e3`: the intruder's one-shot topic trajectory
    never took effect, the joint log shows the right arm did not move, so the product check had nothing to detect).
    FINAL REVIEWS (advisor-fable + Astra, read-only, rule: sort into A = blocks a first supervised run / B = documented residual /
    C = clean-up): BOTH found NO class-A finding. Astra's first attempt died on the Codex usage limit, the retry worked. Smaller points
    taken into round 5: standstill proof applies its gap rule to the whole still run (likely cause of the "restored guard stays
    settling" flake seen on hucenrotia-ai, not proven); a restored lease forgets that its goal was accepted; run.json patches can be
    lost on a write error; residuals for the README.
    CLOSING ROUND 5 DONE 2026-11-12 23:30 (Claude Sonnet child; brief `scan_results/vla_hub_phase4_20261111/round5/BRIEF.md`, report
    `round5/SUMMARY.txt`, changes `round5/round5_vs_round4.diff`, backup `round5/before_round5.tar.gz`): standstill proof applies the
    sample-count and gap rules to the trailing 0.5 s of the still run (`replay_episode.py` `standstill_eval`, ALSO used by the terminal
    replay; lead added: the time from the window start to its first sample counts as a gap); settle facts in the guard's `unresolved`
    detail; a restored lease needs a delivered status array; run.json patches are retried and a failed save is shown on the job card;
    README residual risks (a)-(h) + "How to clear a guard that stays settling"; intruder test scenario made deterministic (why the
    one-shot message was lost in the lead's earlier run is NOT proven; no product defect found); CAMERA VIDEO RECORDER
    `vla_hub/robot/camera_recorder.py` (one H.264 mp4 + json per camera in the run folder, `recorder_summary.json`, warnings for a
    camera without video, Runs page shows videos + a "Cameras of this run" table; `real.recorder` = scene + both gripper cameras at
    15 fps; `mock` has none; the recorder stops itself when its job dies; the job waits up to 8 s for it before the approach question).
    Lead read the product diff (942 lines) and re-ran everything on the final code (`round5/lead_rerun/status.txt`): mocap_dataset 355
    passed, vla_hub 808 passed 46 skipped, recorder ROS tests 18, recorder replay e2e 1, mock e2e 14/14, movegroup 5/5, simreal 24/24
    twice. Browser pass on the final code (T3 preview, scratch `simreal` target + fake world + two fake cameras, screenshots in
    `scan_results/vla_hub_phase4_20261111/ui_screenshots_20261112/round5/`, 10 files): refusal card (approach too long), the three
    confirmation cards with "Path check: OK, 502 states", approaching / replaying, result "completed", run record with two playing
    videos and the "NO VIDEO" row for the silent camera, mock confirmation card (says "NO collision check", correct for mock). The
    confirmations were sent through the page API because the preview tab was not visible (hold buttons need a visible tab; they were
    exercised in the first pass). Cosmetic, not fixed: header pill reads "REAL ROBOT - MOVING" while step 1 still waits; the id
    `path-check` exists twice (plan card and job card); video tiles are full width.
    NOT VERIFIED ANYWHERE: the recorder against the real cameras and its CPU cost (estimate: about one core for the 1080p scene camera
    at nice 19) on the PC that also runs the real driver. Stopping rule told to the operator: no further open-ended review rounds;
    what the reviews still list is documented residual risk (README). PHASE 4 CODE IS COMPLETE IN MOCK; next is the operator's
    decision about `allow_motion: true` and a first short, slow, unobstructed real run (checklist in REVIEW_4B section 5).
    NOTE: another session works in `tools/cut_inspection` and runs a real `hardware_protocol:=rebel` stack + cameras on this PC.
  - TO RESUME (the numbered list below is the OLD plan; steps 1-5 are done, see the notes above; left: step 6 = operator decision.
    Still open besides that: phase 5 (live inference from the UI) was BUILT IN MOCK 2026-11-13 (section at the top), the `install_ui` / main rebuild was done 2026-11-13
    (section at the top), nothing committed): (1) read the remote thread / fetch `result_round3.tar.gz`; (2) review every product-code change in `round3_remote.diff`
    (written by a GPT model: also get an advisor-fable review, Astra alone is the same model family); (3) merge into this tree: until then
    DO NOT edit `tools/vla_hub` or `tools/mocap_dataset` here (the remote copy is the newer one); (4) triage reviews 4A/4B and run the next
    fix round; (5) browser test of the real-target page (Orca, simreal fakes): NOT done yet; (6) only after a review pass without blockers:
    operator decides about `allow_motion: true` and a first short, slow, unobstructed real run.
  - DECIDED 2026-11-14 (operator: "i think its okay for the replay gap" = accepted residual). Was: OPEN OPERATOR DECISION: Astra does not accept the remaining send race (a job paused between its last check and the send call still
    transmits the goal; guard + engine then cancel it within ~1 s) and wants a lease enforced inside a modified joint trajectory controller.
    Lead view: acceptable residual for supervised runs; a lease-aware controller would be a separate project that also sits under the cutting stack.
  - Operator checklist items software cannot check: no other program connected to the robot controllers (CRI tools on port 3920, a second
    driver), pendant / iRC not in use.
- Not done (operator decisions 2026-11-11, see plan): real replay from the UI with enable switch + hold-to-confirm (phase 4, wants an Astra
  review first; real target arm names in targets.yaml are the dual-arm names and untested; stop time on the real arm unknown), live inference
  from the UI (phase 5; built in mock 2026-11-13, see the top section), camera video per run (recorder hook exists, tested with a dummy command only), transfers between PCs stay manual.

## 2026-11-13 JXC61 gripper I/O, ROS side verified on BOTH REAL grippers (branch fani8j/dio-gripper commit 89b8e6ba, pushed to github; builder x2 + lead; advisor-fable reviewed)
- Operator-confirmed wiring (both arms): DOut21 IN0, 22 IN1, 23 SETUP, 24 DRIVE, 25 RESET (new), 26 SVON; DIn21 SETON, 22 INP,
  23 SVRE, 24 *ALARM (ON = healthy). BUSY NOT wired. Steps: 0 = close (pushing), 1 = open. Hardware sequence was already proven on the iRC.
- Code (worktree /home/farhan/orca/workspaces/igus_rebel_ros2/dio-gripper, src/rebel_gripper_io, untracked; 54 pytest): pins updated,
  `~/reset_alarm`, AUTOMATIC alarm reset (param auto_reset_alarm, default true; >3 resets in 60 s or one failed reset disables it until a
  manual reset_alarm / node restart; never moves, never sets SVON), `~/status` JSON. move_step without BUSY: INP staying ON after DRIVE
  is accepted (operator 11-13) and reported as "start of the move not seen" - a jammed gripper with INP ON would count as success.
  The worktree install is NOT symlinked: rebuild rebel_gripper_io there after edits (the stale 11-08 copy had SVON on 25 = now RESET).
- Real test 11-13 (domain 12, LOCALHOST_ONLY=1; units gripper-io-left/right = rebel.launch.py from the worktree overlay on main install,
  gripper-node-left/right; all stopped afterwards): I/O topic + offset OK both; reset_alarm refused with no alarm; manual reset OK
  (ALARM back in 26 ms, SVRE back ~0.2 s later by itself because SVON stays ON; SETON kept -> no re-home); servo_on, home (~1 s),
  open, grip all OK on both. A grip ALWAYS raises a JXC alarm ~30-50 ms after INP (operator: normal); auto reset cleared it in
  ~0.35-0.4 s on both arms. The alarm comes from the grip, not DRIVE off (right empty close: no alarm).
- Open: RIGHT empty close reports "step 0 reached" (jaws push on each other -> INP), so ROS cannot tell grip from empty on the right
  (left empty close correctly times out "no part gripped"): fix in the right JXC step 0 data. Wire BUSY to DIn25 to remove the INP
  guesswork. Left iRC base reports LowVoltErr=DIO (0x04) since 07:59:49 (before any ROS command); right base NoError. DOut11 is ON on
  the left (unknown, not ours). Fable findings fixed in f802f492 (pushed): own DIO callback group + 4 executor threads, dio_allowed_outputs default 21-27 (knife opt-in), unseen-start minimum wait 2.0 s + JxcMoveStep.start_seen, auto-reset SVRE wait no longer blocks release_all/servo_off. gtest OldStopRequestIsNotSentBehindTheNextMoveJoint failed once in 5 full runs (37 s, nice 19) - watch it. Fixes NOT yet run on the real grippers. Not merged. (Superseded 2026-12-10: run on both grippers and merged 56b2f34c.)
  2026-11-14 LEFT re-test with f802f492 (domain 12, operator-approved, units stopped after): open (step 1) does NOT open (jaws move slightly, INP drops and never returns in 15 s); steps 0/3 report reached in <0.7 s with little/no motion. ROS output sequence is identical to 11-13 (DOut21 IN0 confirmed ON in dout_on). Operator: steps are absolute. Suspect IN0 not reaching the JXC (wire/terminal/common) - NOT verified, check IN0 on the JXC monitor with DOut21 on. `home` skips when SETON is already ON; a raw SETUP pulse re-homes. Known gap: start_seen=true when INP was already OFF before DRIVE.
  2026-12-10: operator re-ran the LEFT gripper test (same setup: single-arm driver 192.168.3.11 + jxc_gripper_node from the worktree install, domain 12) and reports it working. What fixed the 11-14 failure is not recorded.
  Same day, Claude ran the services on the operator's stack (domain 15, LOCALHOST_ONLY=0, operator-approved, gripper only): both arms: close/grip OK; grip = close ~4.2-4.3 s + JXC alarm 30-60 ms after INP (auto-reset), empty close = ~2.3-2.4 s, no alarm; RIGHT blind test (operator put the fixer in at random) 3/3 correct. The node still answers 'step 0 reached' for both (no grip check yet). Open (step 1): INP never drops (start_seen=false) and the JXC alarms 2.1-2.6 s after DRIVE on (left 6/6, right 1/4), cause unknown (step 1 data?). Right servo_on needs the arm enabled (fails with drives disabled); SVRE took 2.1 s (timeout 3 s). Re-home when SETON is already ON = raw SETUP pulse (node `home` skips). One right open aborted 'digital_io went stale' (one-off). servo_on_timeout_s default raised 3.0 -> 5.0 in the dio-gripper worktree (uncommitted; 55+7 tests pass; worktree install rebuilt); re-test domain 12 localhost: servo off/on x2 both arms OK, SVRE 0.22-0.25 s after SVON, SETON kept (the 2.1 s was the first servo on after enabling the right arm). Committed b2b260f5; MERGED into hcut-path-consistency as 56b2f34c (operator, 2026-12-10); main install rebuilt (igus_rebel_msgs, igus_rebel, rebel_gripper_io); igus_rebel gtests 230/230 (incl. test_rebel_driver 161), rebel_gripper_io 62/62; uncrustify 4 style failures (2 in files the merge did not touch). Dual-arm real test (dual_table.launch.py hardware_protocol:=rebel, domain 12 localhost, controllers inactive, both arms reset_and_enable, gripper nodes arm:=left/right): simultaneous open + close OK on both (DRIVE within 3 ms, empty close 2.25-2.32 s, no alarm; left open alarmed + auto reset, right not), then servo_off both OK; stack stopped. 08:12 left open alarm held (auto reset off) for the operator to read with the JXC software; JXC alarm = 'position not reached' (step 1 open position beyond reach); operator LOWERED the left step 1 open position; 08:15 re-test left, auto reset off: close/open x2, NO alarm on either open (watched >= 10 s), empty close 2.34-2.36 s; INP still stays ON during the open (start_seen=false). Gripper node back on defaults (auto reset on). 08:19-08:21 dual-arm 10x simultaneous open/close (auto reset on): both arms 10/10 opens + 10/10 closes executed, 0 alarms, empty close 2.33-2.38 s; 38/40 replies success: cycle 7 close reported 'aborted: digital_io went stale/invalid' on BOTH arms at the same moment (08:20:15.4, the jaws still closed normally) -> a >0.3 s gap in both arms' digital_io from the single dual ros2_control_node (also seen once single-arm right 07:47). Cause not investigated; stale_s is 0.3 s. 08:40 gripper INIT ON START (builder + lead review, UNCOMMITTED): rebel_gripper_io JxcInit (init_on_start default true, retry 5 s, timeout 120 s: servo_on only if SVRE off, home only if SETON off, never move/RESET/servo off, cancelled by any operator service call, status field `init`); rebel.launch.py + dual_table.launch.py arg run_gripper (auto = on with hardware_protocol:=rebel) + gripper_init_on_start; README Commands section. Tests 65 + 8 pass. Real dual test (domain 12): restart with servos off -> 'servo switched on (0.4 s); already homed' both arms; restart again -> 'nothing sent' both. TODO: right JXC step 1 likely needs the same lower open position (its open alarmed once, 07:41, after homing).

## 2026-11-12 After-cut inspection dataset tool `tools/cut_inspection/` (builder x5 + Astra x4; MOCK ONLY, UNCOMMITTED)
- Professor/operator: the in-cut tape checker is wrong on real cuts -> photograph the 3 tape lines (top seam, left/right end face) from
  box-relative inspection poses BEFORE and AFTER the cut, operator records physical truth, annotate 2 classes (cut / uncut) in Label Studio.
- `capture.py` (one arm at a time, other at home; dual move_group plans, direct FollowJointTrajectory goals; typed MOVE + empty-line per move;
  coordinator/HardwareState/other-arm guards; STOP UNCONFIRMED -> exit 4), `truth.py`, `annotate/` (Label Studio 1.23.2 venv on the drive,
  YOLO-seg export, label vs truth check). Cameras via `--camera-domain 11 --camera-localhost-only 0` (stack on 12). 202 pytest; mock evidence
  `scan_results/cut_inspection_20261112/RESULTS.md` (rounds 1-5).
- Astra round 4: OK for ONE supervised real trial `--views left_face --arms left --scale 0.10` (e-stop, idle cell, coordinator not executing,
  no other command source). Not run on the real cell yet. Unverified: end-face tape-line position, right camera mount (nominal = left seed),
  real HardwareState/cancel/stamps, no cell-wide lock.
- 2026-11-13 UI integration (builder; mock + lead browser test in T3 preview, stub backend): dual_cut_ui Inspection tab (separate
  'Enable inspection motion' switch, hold-to-confirm per move, STOP = SIGINT to capture.py, truth form, cut/enable refused while inspecting,
  inspection refused while any coordinator gate is on; --real only with inspection_real:=true). capture.py `--events` (additive). dual_cut_ui
  648 pytest, cut_inspection 217. Evidence scan_results/cut_inspection_ui_20261112/. UI control-path review by advisor-fable
  (operator's choice 11-13; Astra was at its Codex usage limit): no motion-without-operator path; 5 should-fix (STOP outcome truth,
  stuck-STOP E-STOP alarm after 5 s, enable/inspection race lock, orphan marker + exact-PGID stop after a UI restart, retained plan
  stale after an execute inspection) + 3 nits fixed by builder; also fixed the pre-existing Software-stop message race in
  _terminate_job. 662 pytest pass. Mock end-to-end NOT re-run after the fixes (drive_ui.py still passes recording_dir=/tmp/none,
  now rejected). UI exclusion is UI-local: the BT server or a terminal can still arm the coordinator.

## 2026-11-11 Left knife-camera (Gemini 305) hand-eye redo, REAL left arm (lead; operator on e-stop, each motion approved)
- Holder/305 was remounted after 2026-10-13, so that calibration is stale. Single-arm left stack on domain 11 (user units lh-cameras,
  lh-driver, lh-left; tools/left_arm_single/left_arm.launch.py with table + parked right arm). Board at (0.37, -0.15, +0.11) m, tilted 2.6 deg.
- New `tools/wrist_handeye/goto_previous.py` (uncommitted): collision-checked move to a previous calibration pose / a fresh first view / `--home`
  (all 13-Oct poses were unsafe with today's board: knife 5-20 cm into board/stand). The calibration tool refuses non-TTY confirmation; run via `script`.
- Results (`scan_results/left_approach_20261111/real_handeye/`): run 1 15/18 samples FAIL; run_trim (worst 4 dropped) WARN xyz (23.6, 88.2, 4.7) mm
  rpy (2.01, -34.11, -178.05) deg, LOO 4.7 mm / 1.6 deg; run 2 stopped after 6 samples (3 detour refusals) WARN, 4.1 mm / 4.4 deg from run_trim;
  both runs together FAIL -> suspect a loose camera/holder or board support. vs 13 Oct: 13.5 mm / 4.7 deg.
- IN USE FOR NOW (operator): run_trim/result.yaml (WARN). Probe: `--left-calib scan_results/left_approach_20261111/real_handeye/run_trim/result.yaml`.
  Expect ~5-7 mm calibration uncertainty at the 100-150 mm working distance. Redo after checking the mount and fixing the board flat.

## 2026-11-11 Behaviour tree for the cutting (friend's py_trees_ros example + our HCut server; MOCK ONLY, UNCOMMITTED)
- Imported from /home/farhan/Downloads/ros_BT: `tools/task_tree/` (tree `h_cut/h_cut_tree.py`, mock servers, tape check `cut_check_code/`) and
  `src/compal_cut_task_msgs` (HCut.action, CheckCut.action; built only into `install_bt`). Friend's files are unmodified.
- New: `tools/task_tree/h_cut/dual_cut_h_cut_server.py` (builder; pytest `test_dual_cut_h_cut_server.py`, 23 pass with fakes): HCut action
  `/h_cut` = preflight -> DetectBox -> coordinator plan -> (both goal flags) coordinator execute -> follow status + exec_report. Never rearms,
  never sets parameters (execution gates stay with the operator); cancel / timeout / stale status after execute -> coordinator `~/stop`.
- py_trees / py_trees_ros 2.6: sudo is not usable from the agent session (no-new-privileges), so the three official debs are unpacked in
  `/home/farhan/ros_bt_local` (source its `setup.bash` after ROS). Replace with `sudo apt install ros-humble-py-trees-ros` when convenient.
- Mock (domain 173, `scan_results/bt_hcut_20261111/`, live.json box, mock detect server, tape check in mock-verdict mode): plan only OK;
  execute with gates off -> "execute refused: execution_enabled is false"; gates on -> cut, mock NOT_FULLY_CUT -> second full cut -> SUCCESS;
  Ctrl-C mid-cut -> stop latched 2 ms after the cancel, next run refuses "operator must rearm". Coordinator default `schedule_mode: phases`
  refuses this box pose (no order fallback); the runs used `sequence`.
- STATUS 2026-11-11: NEVER RUN ON THE REAL CELL (operator: "save it as un-runned"). Real tape check tried offline only: analyzer on recorded run
  20261022_134130 = NOT_FULLY_CUT in 50 s (`scan_results/bt_hcut_20261111/cut_check_offline/`); needs wrist cameras on and ground truth.
- Not done: real tape check (analyzer tuned on 10-20/10-22 wrist videos with the old tool, wrist cameras now off by default), re-cut is a
  full second cut (hint ignored), no UI entry, nothing on the real cell.

## 2026-11-10 Left cut gate trim (builder + lead fix + Astra review; MOCK ONLY, UNCOMMITTED; in the main install since 2026-11-13)
- Problem: new box pose (live picture 05:35, `scan_results/cleanup_mock_20261110/variants/live.json`) was refused: final collision gate found
  `detected_carton / knife_c_handpiece` at waypoint 129/136 of the left side cut, between two search stations near the front end.
- Change (`box_h_cut_executor.cpp`, new `left_cut_gate_trim.hpp` + gtest, YAML): on a gate contact inside the forward left cut stroke the cut is
  shortened at the nearer end (no station within `left_cut_gate_trim_clearance_m` 0.010 of the contact) and planned again with every gate in
  force, up to `left_cut_gate_trim_max_retries` 3 (0 = old refusal). First-attempt passes are unchanged. Not used for cut-debug, hand-off,
  `left_debug_stop_at_approach`, supplied plans; the reverse patch is not re-evaluated on a shortened cut.
- Astra review: no gate bypass; one finding fixed by the lead (a shortened cut that then fails elsewhere keeps its cached plan so the lift /
  top-length retries still run). Open remarks: "clearance" is a distance along the cut, not a robot-to-box clearance; nearer-end choice is a
  heuristic; no executor-level tests for reverse travel / patch / repeated contacts.
- Mock (domain 226, overlay `build_gate`/`install_gate` on the main install, runs `gate_*`, `gate2_*`): live pose plans, kept 277.4 of 297.2 mm
  (front trim 19.8 mm, 1 retry), mock-executed twice (138.7 s, 140.2 s, phases order); t054203 and the 05:02 pose are identical to before
  (81.317 s / 80.208 s). At the live pose the primary `sequence` order still fails on the joint6 wrist gate of the top-cut transit, so the
  coordinator uses a fallback order (2/4 or 3/4, varies per run).
- The YAML is symlinked into the main install, so the 10-31 main executor also sees the two new parameters (it does not declare them).
- Next: operator decision on commit + consolidated rebuild of the main install; nothing real was run.

## 2026-11-10 Repo cleanup, merge of main, mock re-check (lead; MOCK ONLY, real arms not moved)
- Committed on hcut-path-consistency (local, NOT pushed): 4b14cd4b src work incl. dual_cut_ui / side_cut_vision / rebel_servo_relay (were untracked),
  5a903da9 tools, 4502ff07 docs, 3327f6f5 merge of main (carton height from snapshot `support_depth_below_top_m`, `carton_height_from_snapshot`
  default true), 38bc29bf rebel_mocap_follower (+ `input_smoothing_tau_s`, default 0 = off, mock only, Astra review still open) and arm
  diagnostics tools from jtc-tracking. UNCOMMITTED: removal of src/rebel_tcp_gui and src/side_tape_diag, CLAUDE.md, tcp_calibration_tutorial.html.
- (SUPERSEDED 2026-11-13: main install rebuilt, see the top.) MAIN install NOT rebuilt: driver = source; executor and coordinator binaries are 10-31 (no carton-height code, no 11-06 left patch); dual_cut_ui only
  in install_ui (10-24 copy). A rebuild changes the carton collision box on the real robot: do it with the stack down, mock test first.
- Deleted: 23 build_*/install_* overlay pairs + log_ovl_rec (kept install_ui, install_vision, install_patch and their build dirs), 471 old colcon
  log dirs, caches. 23.2 -> 29.6 GB free. List: scan_results/cleanup_mock_20261110/logs/overlay_delete_list.txt.
- Mock (domain 226, main install as installed, snapshot t054203, sequence): before and after the cleanup identical: plan ok, makespan 81.317 s,
  executed 83.6 s, IDLE -> PLANNED -> EXECUTING -> PLANNED. Evidence scan_results/cleanup_mock_20261110/.
- Fresh picture (scene camera, domain 11, read-only detector writing only into the evidence folder): the running camera launch had stalled
  (0 frames); operator asked to stop it; a scene-only launch gave frames. DetectBox ran end to end (2.4 s) but REJECTED the box on the table:
  `no_top_face` (flaps already cut and lifted, box partly out of view). No snapshot, so no plan for the new box yet: needs a sealed box in view.
- 04:55:06 the single right-arm driver (192.168.3.12, up since 11-09 18:58) received SIGINT and shut down cleanly (Disable + Quit); not sent by
  the lead. Cameras, detector, SAM3 daemon and mock stack are stopped; nothing runs on domain 11.
- NOT merged: jtc-tracking driver delta (CRI cart/joint jog modes, diagnostics; 24 conflicting files). The tracking settings themselves
  (p3/ff0.6, scale 1.65, accel 0.4) are already on this branch and in the main install since 10-31. dio-gripper stays separate (operator).
- Do not touch: mackay / box-3d / fani8j/box-3d / box/ / medicine-grasp and stand packages (operator).

## 2026-11-09 GR00T mocap EEF models (james's gr00t_real_infer.py): real runs by operator
- Model B (clean): flap raised in 6/8 recorded runs; 6/8 ended with right joint 2 drive disabled (mask 2, kin 99, not latched), cause open. Model A (segmented): arm folds at joint 5, never reaches the box.
- Report `~/groot/share/groot_report_20261109.md`; results `~/groot/share/groot_rollout_results_20261109_model{A,B}/`; script `~/groot/inference_code_20261109/rebel_flap_gr00t`. Script has known safety gaps (see report).
- 11-09 runs fed STRETCHED images (16:9 cameras `cv2.resize`d to the 640x480 training size). 11-11: patched copy per james's GR00T_INFERENCE_CHECKLIST in `tools/groot_inference/james_client/` (builder; original untouched): `--image-fit refuse|crop|stretch` (default refuse), drive/kinstate/latch stop from `/igus_rebel/hardware_state` (~50 Hz during execution), j2 <= 1.55, training-range clamp/stop, stall 3 s/0.02 rad, per-stage + total step limits, stale joints, NaN, fail-closed URDF limits, `--i-understand-this-moves-the-real-robot`, one flap per run unless `--allow-multi-flap-without-done`. 57 unit tests + isolated mock demos pass; NOT run on the real arm or against the real driver's hardware_state yet. Crop answered 11-11: the 31 Oct mocap head frames (same recorder/start pose) match the CENTRE 4:3 crop of the live 1920x1080 head (SIFT affine, equal x/y scale 0.745, x offset 82 px; only 7-8 inliers, 2 episodes); wrist not verifiable (moving camera), assumed the same. Operator chose camera fix only first: `james_client/gr00t_real_infer_camfix.py` = james's original + centre crop, nothing else. 3flaps real test 11-10: 0/8 flaps opened, results `~/groot/share/groot_3flaps_results_20261110.zip`.

## 2026-11-06 GR00T right-arm checkpoint real_right_3flaps_35ep_15fps: config + offline check (no real run yet)
- `~/Downloads/real_right_3flaps.tar.gz` -> `~/groot/checkpoints/real_right_3flaps/real_right_3flaps_35ep_15fps/checkpoint-3200`. Same
  arch/processor as the 20ep one. Training data (stats match): 29 Oct real_right (20) + 3 Nov real_right_3nov_raw (15, front/back/right),
  15 fps (stride 2). Task text per flap = the instruction (`--instruction`); right flap has its own start pose.
- Client `tools/groot_inference/rollout_config_right_3flaps.yaml`, runbook `REAL_TEST_RIGHT_3FLAPS.md`, offline `offline_check_3flaps.py`
  (training eps: MAE 0.0082 vs hold 0.0204, 100 % gate pass; 640x360 = 1152x648; wrong instruction clearly worse).
- 2026-11-03 real runs of the 20ep model: reached the box but pushed on it, no flap opened (A2 overcurrent once, 2 stalls); package
  `~/groot/share/groot_rollout_results_20261103.zip`. Open: client stop on hardware latch / frozen joint states (proposed only).

## 2026-11-03 GR00T right-arm checkpoint rebel_open_front_20ep: inference set up (MOCK ONLY)
- `~/Downloads/rebel_open_front_20ep.tar.gz` -> `~/groot/checkpoints/rebel_open_front_20ep/rebel_open_front_20ep_360p/checkpoint-3000`.
  RIGHT arm, trained on the 20 `real_right` episodes (29 Oct; stats identical), 30 Hz, head + wrist_right at 640x360.
- Client config `tools/groot_inference/rollout_config_right20.yaml`, runbook `REAL_TEST_RIGHT20.md`, offline check `offline_check_right20.py`
  (training eps: MAE 0.0054 vs hold 0.0113, all gates pass). Mock dual-table run (domain 187): observe + 48-step execute OK.
- Server: `start_server.sh start --checkpoint <dir above>`; load from the USB drive ~11 min (ready timeout now 1500 s). No real run yet.

## 2026-10-29 GR00T N1.7 flap checkpoint: inference set up (lead + 3 builders; MOCK ONLY, real arm untouched)
- Checkpoint `~/Downloads/rebel_frontlid_real_12ep.tar.gz` (Gr00tN1d7 on Cosmos-Reason2-2B) extracted to `~/groot/checkpoints/`
  (`~/groot` -> external drive). Isaac-GR00T @ 944fe70 + venv in `~/groot/Isaac-GR00T` (torch 2.9 cu128, flash-attn 2 on sm_120, no patches).
  Server: `tools/groot_inference/start_server.sh start|stop|ping` (port 5555, ~6.3 GB VRAM, ~70 ms/query, 1-3 min load).
  Client: `tools/groot_inference/groot_ros_rollout.py` (observe default; `--execute` needs typed `yes`; gates, 0.1 rad/s cap, cancel+hold).
- Training data (user + checkpoint stats, exact match): the 12 mocap-teleop episodes of the LEFT arm
  `~/Downloads/MOCAP_DATASET_FLAP_TOP_OPEN-*/mocap_left_*` (robot_remote recorder, 30 fps -> trained every 2nd frame = 15 Hz,
  action = next state, 16 steps). Inputs: `head` = /camera/color/image_raw/compressed, `wrist_left` = LEFT gripper camera
  /arm_left/gripper_camera/image_raw/compressed, both PIL draft + BILINEAR to 640x480 (squashed). Text barely matters
  ("open the box flaps" x9 / "open flap 1" x3). The first guess (right arm, lid_open episodes) was wrong.
- Offline on the training episodes: MAE 0.016 rad vs hold-still 0.041, per-joint direction corr 0.84-0.97, speed ratio 1.07;
  with a black wrist_left 0.042 (= hold still): the model depends on the gripper camera. Mock suite 141/141; real-model mock e2e
  from mocap_left_new_1 frame 0: 8 chunks pass, executed direction cosine 0.96 vs the demo.
- OPEN before a real run: left arm = `rebel.launch.py hardware_protocol:=rebel robot_ip:=192.168.3.11`; start pose of the mocap
  episodes [0, 0, 1.047, 0, 0.873, 0]. The training head view (mocap) is framed differently from the 2026-10-26 head view
  (`/tmp/groot_cam_compare.png`): check the live head + gripper views match the training frames before trusting it (observe
  mode with `--save-images`). Real execute needs explicit operator approval.
- 2026-10-29 10:00-10:10 first REAL runs (operator ran them, left arm .11, A2 did not trip): 16-step test clean; 3 full runs
  followed the demos' first phase (j3 up, wrist j4 -> -2.5 / j6 -> +2.6) then stopped on gates after ~45-50 chunks (j3 URDF inset
  2.378; j2 -0.53 < training min - 0.1). At that phase the demos have j2 ~0..+0.35, the real arm -0.4..-0.5 (leaning back, gripper
  away from the box): off-distribution drift; live head view / box placement differ from training (`/tmp/run3_end.jpg`).

## 2026-10-29 TurboVLA mocap10k handoff: inference set up (lead + 2 builders; MOCK + Isaac headless only)
- Bundle `~/Downloads/compal-turbovla-handoff-v1-inference-002.tar` (colleague's TurboVLA, step-10k EMA, same 12 left-arm mocap
  episodes, 10 train / 2 held-out mocap_left_15 + _new_9) extracted to `~/turbovla/` (external drive). `bundle.py verify/setup/check`
  pass (torch 2.13 cu130 OK on sm_120; reference error 0.0); Isaac 5.1 headless 120-step smoke passed on the 2nd try (1st: camera
  None after shader compile). Server: `tools/turbovla_inference/start_turbovla_server.sh` (ZeroMQ :5556, ~2 GB VRAM, ~22 ms).
  Client: `groot_ros_rollout.py --config rollout_config_turbovla.yaml` (224x224 head + wrist_left, knife black server-side, 14-D
  state with right arm/grippers = 0, ACT ensemble h30 k0.01, one FollowJointTrajectory goal per step; never forwards ch 6-13).
  Mock suite 323/323.
- Model quality (offline, whole raw episodes): train MAE ~0.075 vs hold-still 0.057 (moving frames: not better than holding on 9/10
  train episodes); held-out 0.31 (wrong wrist branch j4/j6). Live = offline at the start pose: chunk[0] jumps 0.20 rad on j4/j6 where
  the demo stands still, so the 0.05 rad first_step gate refuses it (median first-step jump over an episode 0.09 rad). Not ready
  for the real arm; ask the colleague for their validation numbers (evaluate_mocap.py hold baseline) to confirm.

## 2026-10-24 CRI MoveJoint single-arm REAL qualification (lead; operator at the e-stop; left arm only)
Worktree `cri-move-joint` b22ad59 driver (own install, not main), left arm 192.168.3.11, domain 222, home pose, <=25 %.
Whole ladder passed (jog, JTC, MoveJoint single/multi-joint at 5/10/25 %, cancel before start, Move Stop mid-move,
e-stop, driver SIGKILL, LAN cable pull): `scan_results/cri_single_arm_20261022/REPORT.md`, evidence `run_real_1/`.
Key facts: 0.69 deg/s per vel%, ~1.3 rad/s^2 at acc 20, STATUS updates 30 ms, Move Stop <= 90 ms / <= 0.72 deg at 25 %,
synchronous joint-linear path; the robot FINISHES a CRI move after driver death and link loss. Open before any merge /
dual-cell use: driver does not parse MOVETOEXECERROR; /joint_states is frozen while latched. Not merged, not committed.
The client re-review was skipped by the operator. Unit `cri-left-real` stopped.
Later the same day both defects were FIXED in the worktree (uncommitted; MOVETOEXECERROR -> FAULT + latch; new
`~/robot_joint_states` + `~/hardware_state` topics; tests 13/21/17/10/124 pass): see REPORT.md "Defects". Re-tested on the real
arm the same day (run_real_2/NOTES.md): both fixes work. Then a j1 speed ladder 25-100 % + Move Stop at
speed (run_real_3/NOTES.md; driver hard cap raised 50 -> 100 in the worktree, default 25): linear 0.66 deg/s per vel%,
100 % = 1.14 rad/s (> MoveIt 0.785), stop travel ~ v x 0.06 s. Committed 3e335da on fani8j/cri-move-joint (not pushed, not merged). Handed off to the dual-arm cutting lead thread 2026-10-24 (merge + coordinator wiring are theirs). 2026-10-26: advisor review fixes (fable + astra) committed c2e8811 on top (atomic send check, late robot error -> FAULT, error during stop -> FAULT, receive-time STATUS stamps + dropped-message FAULT, unconfirmed cancel -> FAULT, HardwareState caps; test_rebel_driver 139); hash sent to the dual-arm lead (their driver merge into the main tree has only b22ad59 + 3e335da: c2e8811 must follow). Client move_ladder.py: Ctrl-C step never auto-returns under --chat-approved (exit 7), stricter hardware_state health; sim rehearsal_reviewfix3 OK. Friend's lid-open package: tools/lid_open_friend/ (RUN_ON_THIS_CELL.md; mock-tested, real right-arm run by the operator).

## 2026-10-16 Servo speed ratio fix: rebel_servo_relay (mock only, not on hardware)

- **Problem:** Servo jogs reach a constant ~34 % of the commanded speed in mock. The real-controller law
  (velocity interface, p 1.0, ff 0.4) gives ~26 %. Root cause, in `scan_results/servo_speed_ratio_20261016/SOURCE_ANALYSIS.md`:
  - Servo 2.5.10 anchors each command on the measured state.
  - Servo always runs its Butterworth filter; `use_smoothing` is not a 2.5.10 parameter.
  - The JTC restarts each stamp-0 trajectory from the current state.
  - No Servo/JTC parameter fixes it.
- **Fix:** new package `rebel_servo_relay`, in the cri-move-joint worktree, untracked and not in the main install.
  - A pass-through smoothing plugin.
  - A relay that tracks its own reference, sampling its last published trajectory the way the JTC does, and sends
    3-point trajectories that end at rest.
  - Bounds: lead `min(0.05, 0.2 s·|v| + 0.005)`; per-joint velocity scaling near the limits.
  - Hold behaviour: a watchdog holds after 68 ms of silence; a reject publishes a hold; queues are depth 1.
  - Freshness checks: stamped joint_states are required.
- **Wiring:** in both mocap launches as `servo_relay:=true` (default). The follower's JTC exclusivity gate requires
  exactly the relay as the one publisher.
- **Mock results:** 100 % speed (position interface).
- **Real-law mock results** (velocity interface): 57 % / 65 % at 0.3 / 0.1 rad/s with the defaults; ~89-100 % with
  `relay_lead_time_s:=0.6 relay_max_lead_rad:=0.15`, at the cost of more travel after a stop.
- **Stop distances:** silence stop 21 mrad vs 104 mrad without the relay. Tests: 28 gtest, 56 follower pytest.
  Evidence and report: `scan_results/servo_speed_ratio_20261016/fix/REPORT.txt`.
- **Reviews:** two advisor-astra reviews; all code findings are fixed.
- **Open, procedural, for the first real test:**
  - The follower gate can't see JTC action goals (MoveIt execute), so nothing else may command the arm during mocap.
  - First test: ≤ 0.1 rad/s (follower max/catch-up velocity 0.1), default lead, clear space, operator at an
    independent e-stop, only with explicit approval.
  - `servo_relay:=false` is a comparison option, not a safety fallback.
- **Same issue elsewhere:** the single-arm keyboard/gamepad teleop and dual_teleop have the same speed problem
  and don't use the relay yet.

## 2026-10-15 First real dual-arm bring-up (operator at both e-stops)

- Dual driver (`dual_table.launch.py hardware_protocol:=rebel`, .11/.12) runs both arms in fault group
  `dual_arm_table`. Verified on the real cell: an e-stop on either arm stops the other in the same cycle, with
  the arms standing still (both directions) and while moving (left e-stop, both arms moving). The STATUS ESTOP
  field stays 3 during an e-stop (useless); the trip comes from kinstate "motion not allowed".
- After an e-stop the Enable sent by the lifecycle activation can be lost (motor supply returns ~0.2 s later):
  `dual_arm_recover.py recover` now re-enables via `reset_and_enable` (its reply is the enabled signal). Driver
  log lines never reach /rosout (non-node logger), so the script's /rosout-based fault detection is advisory only.
- **Installed 2026-10-15 13:04, not yet proven on the real cell:** an e-stop while controllers are ACTIVE leaves
  them active (Humble), and Humble refuses to deactivate them while the hardware is unconfigured. Driver fix
  (`controllerRestartHold_`: jog held at zero after a latch recovery until the arm's controller is re-activated) is
  in the main install (test_rebel_driver 61/61; evidence `scan_results/dual_arm_stack_20261015/driver_hold_fix/`).
  `recover` should now handle an e-stop while moving; next real test: right e-stop while moving, then `recover`
  (fallback if it fails: restart the dual driver launch). Review (advisor-astra) notes kept open: release is keyed on interface names (safe because Humble
  cannot start interfaces claimed by an active controller); pre-existing ALIVEJOG copy-then-send and
  reconnect-before-read() races; test harness writes `vel_cmd` from two threads.
- Dual `joint_limits.yaml` bring-up caps (0.1 rad/s, 0.5 rad/s^2) lifted to the ReBeL 0.785/5.24 (RViz and Servo
  only; the cutting path uses the per-arm limits). Backup `scan_results/dual_arm_stack_20261015/joint_limits.dual.bringup_cap.yaml.bak`.
- `switch_controllers --deactivate X --activate X` in ONE call does not restart X on Humble 2.54.2; use two calls.
- `camera_head` collision box (camera_pole_collision.py, shared by single-arm, dual and per-arm planning) is now
  the real Gemini 336 body (USB 2bc5:0803; orbbec_description mesh bounds 30 x 89.5 x 25 mm) + 10 mm margin,
  posed with the full camera_link orientation; was a 0.10 m yaw-only cube. Pole position unchanged
  (`POLE_BACK` 0.065). Mock: left wrist camera at home 32 -> 54 mm from it. Evidence
  `scan_results/camera_head_size_20261015/`. Dual SRDF has a new left `ready` state (j2 0.6, j3 0.9) to leave
  home before mocap; mocap Servo scene threshold 0.025 (cri-move-joint worktree, launch arg).
- Executor SIGSEGV during planning (rare, in MTC `MoveTo::compute`): MTC reads `result->getLastWayPoint()` even
  when planning failed; the transit retry (`MultiPlanner` clear() then timeout) left a non-null EMPTY trajectory.
  Fixed in source (`NearestBranchTransitPlanner::guardResult`: failed plan -> result reset; success without
  waypoints -> failure). Verified in `build_seg` only (standalone reproducer crashes before / not after; 3,744 plans,
  0 crashes). NOT in the main install until `igus_rebel_moveit_config` is rebuilt. Evidence
  `scan_results/dual_arm_stack_20261015/executor_segfault/NOTES.md`. Delete `build_seg`/`install_seg` when done.

## 2026-10-06 Dual-arm table cell + calibration (mock / synthetic only)

Nothing below has moved a real arm.

**Committed on `hcut-path-consistency`:**
- `374935a`: the driver runs two `Igus/Rebel` instances in one controller_manager. Joint names come from the ros2_control tag. There are new hardware params `node_name`, `digital_output_service` and `trajectory_controller_name`.
- `11f1c4d`: fault groups. With `fault_group`, a fault on either arm latches both and zeroes their jog. The root-cause arm must be recovered first. Also, for all setups: no nonzero jog is sent while latched.
- Reviewed by advisor-fable and advisor-astra, whose findings are addressed.
- **The main `install/` was NOT rebuilt**, so the running driver predates both commits. Before any dual run, rebuild `igus_rebel` with operator approval and check that both arms log "Joined fault group".

**Untracked new packages:**
- `src/rebel_dual_table_description` and `src/rebel_dual_table_moveit_config`.
  - `world` = `arm_left_base_link`. arm_left is the arm used so far. Both arms have identical XEG-32 + knife tooling.
  - The arm_right base and `camera_link` come from `config/dual_arm_calibration.yaml`. That file is seeded with the measured 447.4 mm and `rebel_handeye_h_v2`.
  - The table box sits behind the bases.
  - Joint limits are capped at 0.1 rad/s and 0.5 rad/s² for bring-up, because Humble ignores `default_velocity_scaling_factor`.
  - With `hardware_protocol:=rebel` the controllers load INACTIVE. The launch refuses equal IPs (right defaults to 192.168.3.12) and warns when the calibration `source` is not `calibrated`.
  - MoveIt execution-duration monitoring is on.
- `src/rebel_dual_arm_calibration`:
  - **Inputs:** ChArUco 3x3 / 35 mm per flange (left ids 0-3, right 20-23). A table board (ids 40-49) with touch points for both arms.
  - **Solve:** a corner-reprojection fit. Optional joint-offset nuisance parameters (`--joint-offsets`) are never applied to the robot. k-fold validation.
  - **Trust gate (nominal FK):** at least 4 common touch points, touch RMS ≤ 1.5 mm, and joint vs Kabsch touch-only base within 3 mm / 0.3°.
  - **Recording:** `record.launch.py mode:=dual|single_left|single_right`, so each arm can be recorded with today's single-arm stack. `solve` merges several sessions.
  - Studies are in `scan_results/dual_arm_calibration_20261006/` and bring-up evidence in `scan_results/dual_table_bringup_20261006/`.
- The `rebel_dual_arm_stand_*` packages (stand with lift and sliders) belong to another session and are sim/Isaac only.

**Metrology update, 2026-10-08** (Fable, Astra and a literature review agree):
- The gate now has 8 value-based checks, including:
  - held-out **check stickers** 111/112 (TRE), at most 3 mm;
  - fit stickers 101–104 for spread;
  - a noise-aware joint-vs-touch check;
  - intrinsics validation, via `calibrate_intrinsics` + `--intrinsics-file`.
- Other additions: print scale in x and y, a 2 s settle plus a two-frame corner check, Monte Carlo uncertainty (`--uncertainty-mc`), repeatability (RP), `--compare`, and the `check_points` re-check after a power cycle.
- Expected accuracy with nominal FK: 7–10 mm typical (15–20 mm worst) arm-to-arm at 0.4 m. Padding = max(20, 2 × check error + 10) mm. This is not enough for mm-level coordinated work.
- Operator guide: `src/rebel_dual_arm_calibration/doc/calibration_guide.html`, built by `build_guide.py`. Prints are in `~/dual_arm_targets/`, including `touch_stickers.pdf`.
- Mock evidence: `scan_results/dual_arm_calibration_metrology_20261008/`. Tests: 133 pass.

**Calibration web UI + A4 prints + plates, 2026-10-08:**
- Start it with `ros2 launch rebel_dual_arm_calibration calibration_ui.launch.py mode:=dual output_dir:=...`, which also starts the recorder. Then open the `http://127.0.0.1:8095/?token=...` URL that the log prints.
- Pages:
  - Setup / health
  - Intrinsics (optional; the default is camera_info, and you only do this if gate check 8 fails)
  - Record arm, with a live detection overlay
  - Touches, with a sticker checklist
- Solve and the re-checks stay on the CLI.
- **Jog** (the user chose it):
  - Step-only: cartesian 0.1–10 mm, rotation 0.5–5°, joint 0.5–5°.
  - Speed caps of 10 mm/s, 5°/s and 0.1 rad/s, checked on the cubic Hermite interpolation that JTC actually runs.
  - MoveIt `compute_cartesian_path` with fraction 1.0, plus `check_state_validity`.
  - Real hardware needs a per-page "Enable motion" that expires after 10 min idle.
  - There is a 300 ms gap between steps, and keyboard-generated clicks are ignored.
  - STOP (button or Esc) keeps the arm busy until the result arrives and standstill is measured. Otherwise the jog goes to FAULT (8 s), and the "Clear fault" button needs measured standstill.
  - Every step re-checks everything just before dispatch and reports the achieved vs requested distance.
- Reviews and tests:
  - Reviewed by Fable and Astra; both said they would not approve first real use before these fixes, and all their fixes are in.
  - Browser-tested in mock: 8/8 scenarios.
  - Tests: 102 jog unit, 27 server, 1 status_json. The full package suite had 228 passing before the advisor fixes.
- **Before real-robot use (not done):**
  - Measure the stopping envelope and settle on the real arm, with operator approval.
  - Expect the 0.1/0.5 mm steps to be swallowed by the driver deadband (the done message will show it).
  - During a STATUS coast (>200 ms) the driver keeps the last jog, so a step can overrun by about 2–4 mm and STOP can be delayed by up to 400 ms.
  - The knife tip has no collision geometry, so only the small step sizes protect it.
  - First session: joint 0.5°, then cart 1 mm, e-stop in hand.
  - Open option: a driver-side jog-speed cap during calibration (Astra).
- At the mock all-zero (stretched) pose, Cartesian steps are refused (singularity). Bend the elbow with a joint step first.
- 2026-10-09: the real camera rejected every capture ("board still moving 0.50 px > 0.20"): the old check took the max single-corner shift, which is camera noise. It now judges the COMMON motion (2D similarity fit, limit `max_corner_motion_px` 0.2, new launch arg) plus a 1.0 px single-corner cap. Monte Carlo: still board at 0.14 px noise passes ~92 % per try (the 0.15 px test is xfail by design). New **Auto capture** on the Record arm tab (`ui/autocapture.py`): captures at each new still pose (>= 2 deg), retries timing refusals 15 s, never moves the robot. Browser-tested in mock 10/10; full suite 307 passed. The operator's measured sizes are in `~/dual_arm_calibration/targets_measured.yaml` (arm boards 105.5 x 105.0 mm over 3 squares; table board not measured yet).
- 2026-10-09: `handeye_pose_replay` can replay a calibration session's joint poses: `poses_file:=~/dual_arm_calibration/<left|right> arm:=<left|right>` (+ `start_index`, `max_poses`). It validates the whole list against the model bounds before moving, stops on the first planning failure (prints the resume index), keeps ENTER-per-pose and 5 % speed. 21 loader gtests; mock e2e 3/3 poses reached within 1e-4 rad. Not run on the real robot yet.
- 2026-10-09: **Suggested pose** (calibration UI, Record arm tab; single-arm modes): `pose_suggest.py` scores ~700-1000 candidate board poses (info gain of the hand-eye fit + rotation diversity + empty image cells), IK via /compute_ik, collision-checked; the UI draws the predicted outline, **Send to RViz** publishes only `/rviz/moveit/update_custom_goal_state` (tick 'Allow External Comm.'), **Plan preview / Move there** go through `jog.plan_move/execute_move` (0.04 rad/s, 0.25 rad/s^2, 40 mm/s; supervision; re-validation; one queue slot + stop epoch). advisor-astra's 8 findings fixed (test_f1..f8). Standstill velocity gate is 0.03 rad/s because the real driver's finite-difference velocity reads ~0.012 rad/s for one 0.01-deg encoder step. Mock e2e 10/10, full suite 472 passed. Suggested moves are large (70-85 deg max joint change).
- 2026-10-09: three review rounds on the shared motion machinery (jog steps + Move there): astra x4, fable x1; final verdict of both: no block for a SUPERVISED first real session. Fixes: NaN fail-closed, atomic dispatch vs STOP (`dispatch_goal`), validated terminal results (`unconfirmed` state), event-anchored 1.2 s standstill + gap check + health answers dated by REQUEST time (>= 1.0 s after the event), pre-dispatch standstill gate, MotionSupervisor (stale / 2x speed / tracking 0.05 rad / frozen feedback), collision check on the executed Hermite curve + always re-check at execute, START_MOVED_TOL 4e-4, standstill velocity gate 0.03 rad/s (0.01-deg encoder quantisation). Full suite 530 passed. **Move there on REAL hardware is OFF unless the UI is launched with `allow_real_move:=true`** (operator decision after a supervised test: knife covered, e-stop in hand, one ~10 deg move, a deliberate STOP to measure stopping distance incl. the driver's 200-400 ms coast tier). Not measured yet: STOP latency/distance, real tracking lag vs 0.05 rad step tolerance, freeze-check false trips.
- Calibration state 2026-10-09: left 70 / right 60 board samples (both pass rotation diversity); built-in camera_info kept (own intrinsics too imprecise, agrees within noise); table board measured 199 x 160 mm (targets_measured.yaml); camera-only preview: arm_right_base x -1.3, y -454.3, z 4.8 mm, yaw 2.81 deg. Next: left touches on board crosshairs 1-4 now; right knife not installed yet -> stickers + right touches later in one session (board must not move until then).
- 2026-10-09 **Hover / approach assist** (calibration UI, Touches tab + new Hover test tab; single-arm modes): `hover.py` detects the table board (crosshairs 1-4) and the ArUco-13 hover sheet (aruco_tcp_hover_test_A4.pdf; crosshairs = touch ids 101-104 fit, 111-113 check, `hover_sheet:` in targets_measured.yaml, marker edge NOT yet measured on this print -> 59 mm placeholder) and predicts them in the arm base with `pose_suggest.fit_arm`. Flow: Detect points -> click a crosshair on the live image -> Plan hover (60 mm above, knife into the paper) -> Move (real: allow_real_move) or Send to RViz -> [Descend to 10/20/30 mm: real needs allow_real_move, pre-hover interlock, unmoved check under occlusion] -> operator teleops (MoveIt Servo keyboard) -> Capture touch / Record offset -> predicted-vs-touched logged (hover_log.jsonl / hover_test.jsonl). Mock: predictions 0.1-0.4 mm vs truth; astra review: descend exemption blocked -> now gated. Full suite 680 passed; installed. Real table board predicted at z ~ -335 mm in arm_left base (operator to confirm the stand height).
- 2026-10-10 **Hover tiles** replace the A4 hover sheet: 3 tiles 100x100 mm (`generate_tiles` -> ~/dual_arm_targets/hover_tiles.pdf; ArUco 13/14/15, 50 mm marker; A: 101-103, B: 104-106 fit, C: 111-113 check on a ~40 mm block >= 150 mm from the table-board centre); backing plate cad/calibration_plates plate_tile (100x100x4.2 mm, ~20 g, print 3). Site targets_measured.yaml switched to `hover_tiles:` (marker 50 mm placeholder until measured; fit [101-106], check [111-113]). Guide section 6.5 = touching the table crosshairs with the hover assist (Send to RViz + Servo teleop + Capture touch). Installed; full suite 743 passed (builder) .
- 2026-10-10 **TCP calibration** integrated as tab "0. TCP" (supersedes the Tkinter rebel_tcp_gui): pivot method reviewed by Fable + Astra and a Monte Carlo (0.4 deg joint zero errors -> ~1.2-1.5 mm residual RMS, ~1.3 mm TCP error): SVD + observability gate (rank 3, sigma_min(B)/sqrt(N) >= 0.2), per-axis 1-sigma <= 1 mm, LOO, held-out validate poses; PASS fit RMS <= 2.0 / max <= 3.5 / held-out <= 2.5 mm (GOOD <= 1/2). `tcp_pivot.py`, `ui/tcp_ui.py`; writes tcp_result_<arm>.yaml + a URDF diff (applied by hand + rebuild). Suite: touches now store T_base_link6 + T_link6_tcp; `solve --tcp-file arm=PATH` re-bases touches recorded with an old TCP (a URDF swap alone was silently cancelled); TCP-consistency check requires tilt diversity (pure roll no longer counts). Old 2026-09-22 pivot data: FAIL (5.1 mm RMS); TCP z disputed by ~15 mm (URDF 183.4 mm flange->tip vs ~168 mm) -> caliper check pending. Guide section 2b. Full suite 824 passed; installed.
- 2026-10-12 **Knife moved to the robot's right side (arm_left, .3.11).** Pivot (15 fit + 3 validate, `~/dual_arm_calibration/left/tcp_pivot.jsonl`) solves r_tool0 = (-42.1, -89.6, +104.6) mm, stable to ~1 mm across subsets, but FAILS (fit RMS 4.4, held-out RMS 7.1 / max 9.6 mm; tilts up to 78 deg). Operator could not re-capture, so it was applied by hand as a PROVISIONAL TCP in `igus_rebel_xeg32_wrapper.urdf.xacro` (old value in the comment): +-10 mm, teleop/RViz only, not cutting/touches. Still open: re-capture (tilts <= 30-40 deg, re-seat between poses, caliper the new offset); knife handpiece/holder collision meshes still on the OLD side (need how it was moved); `rebel_analytic_ik.cpp` hardcodes the old TCP, so the H-cut executor's ground-truth self-check will fail closed to KDL until updated; `rebel_dual_table_description/urdf/rebel_tool.macro.xacro` still has the old value; `tcp_pivot.CURRENT_URDF_R_M` (mechanical check, tests) still old.
- 2026-10-12 **Left table-board touches** (4 crosshairs, knife vertical, provisional TCP) + 2 new table images; crosshair/check-sticker test skipped. The table board had MOVED since the 2026-10-09 images (old centre z -336 mm, now -111 mm); `solve` silently fits one board pose to all table images -> 263-284 mm loop closure. With `--exclude-image left/images/cap_0071..0075.png`: loop closure 9.9 mm RMS out of fit, but a near-constant shift (-6.1, +8.1, +2.0) mm with 1.3 mm scatter (fits the +-10 mm provisional TCP); with joint offsets held-out touch 2.49 mm. Trust gate FAIL (no right-arm touches, no check points, intrinsics c pull 11.9 px). Base/camera unchanged: arm_right_base (-1.3, -454.3, +4.8) mm, rpy (-1.04, 0.48, 2.81) deg, calibrated_unverified. Outputs: `scan_results/dual_arm_calibration_20261012/` (calib2/out2 = excluded run). Nothing written to the description config. Gap: solve should flag table images that disagree (board moved).
- 2026-10-12 **Cutting-demo prep (left arm, single-arm stack).** (1) New camera calib `~/.ros2/easy_handeye2/calibrations/dualcal_20261012_left_hovercorr.calib` = calib2 camera_link + hover correction (-5.9, +6.3, 0) mm; `rebel_handeye_h_v2` (2026-09-14) is ~0.4 m off now (camera moved) - launch perception with `calibration_name:=dualcal_20261012_left_hovercorr`. Hover UI got opt-in `hover_correction_<arm>_mm` (builder; 873 tests pass; installed). Hover test with correction: 1.0-2.2 mm lateral at a new board spot, ~2 mm low. (2) PROVISIONAL knife model: URDF knife handpiece/holder hulls translated by the TCP delta (-48.0, -183.7, -26.1) mm; SRDF tightened only (removed holder disables vs link2/link4/motor4 and holder-right_carriage; evidence `scan_results/knife_relocation_20261012/`; backup /tmp/igus_rebel2.srdf.before_20261012). OPEN/BLOCKING for H-cut: session evidence says the mounted tool is probably the NEW variant-C holder (30 deg lean, flange holder, Gemini 305 + Yahboom on the tool, SMC LEHF body?; CAD `scan_results/knife_side_compare_20261007/final4_adj/C/`); CAD tip (link6, CAD->URDF by -90 deg about z) (52.5, 92.3, 170.9) vs pivot (42.1, 89.6, 157.3). Needs operator confirmation, then collision model from the C STLs, tip-frame tilt, ACM re-run, executor knife-orientation review. `rebel_analytic_ik.cpp` and `rebel_dual_table` macro/SRDF (make_srdf.py) still old.
- 2026-10-12 **Variant C model + link5 collision fix (mock only).** Operator confirmed variant C v3 (no gripper, Gemini 305 on the knife block): xacro arg `tool_variant` (`knife_c` default, `xeg32_knife_v1` = old HEAD model), low-poly hulls `meshes/knife_c/`, tilted tip frame, 24 knife_c SRDF pairs (`scan_results/knife_c_model_20261012/`). knife_c home was a FALSE self-collision (camera vs link5's coarse 0.1x0.03x0.1 box): link5 collision in `igus_rebel2.urdf` is now the convex hull of its real mesh (`meshes/rebel_d00617809/collision/link5_hull.stl`, 344 faces, watertight, contains the real mesh); SRDF unchanged (no link5 pair re-enabled; camera/holder-link5 stay checked, >= 16.8 mm over full joint6). Mock: home + joint6 sweep valid for both variants; knife_c t_cut plans on the 09-26/10-01 snapshots; h/combined still kinematically infeasible with the 30 deg lean; today's dual-arm snapshot positions out of reach. Evidence `scan_results/link5_collision_20261012/` (incl. audit: link1-4 primitives badly under-cover the real links, up to 85-88 mm; motor3 20 mm short). OPEN: `rebel_dual_arm_stand_description` check_arm_fk now FAILS (dual-arm macros still have the old link5 box; FK identical) - update both dual-arm macro copies + their SRDF link5 pairs; the running domain-11 MoveIt predates all of this (restart to load). Before the automatic cut on the real arm: plan-only with `calibration_name:=dualcal_20261012_left_hovercorr`, dry run, then cut, each with operator approval.
- 2026-10-12 **Knife TCP confirmed by caliper; handpiece model fixed.** CHOSEN cutter: plastic body 160.6 + metal seat 10.2 + blade 14.4 = 185.2 mm (rear face on the holder pocket floor) -> blade point 4.1 mm from the pivot TCP (2.2 axial, 3.5 lateral): TCP KEPT; the old ~15 mm z dispute came from wrong CAD knife lengths. knife_c handpiece meshes rebuilt (body/collar/seat; collar dia 17 and seat dia 9 are conservative estimates, not measured); blade is visual only (a blade hull blocks every cut stroke, executor allows contact only for xeg32_tool_tip). Mock: home + joint6 sweep valid, t_cut plans on both test snapshots; SRDF unchanged. `scan_results/knife_c_handpiece_fix_20261012/`.
- 2026-10-13 **First left cut: reach + `left_cut_reverse_travel`.** Captures 01:28/02:02 (large_392 carton) do not plan t_cut or left_only: the left stroke starts at back_middle_left with the blade +Y toward the back (side facing hard-coded), and that pose has no IK with knife_c even without collisions. New planning param `left_cut_reverse_travel` (default false; builder, lead-reviewed): left stroke front->back, blade still facing away from travel; fails closed with corrections/left_parallel/cut-debug/side-tape paths. Mock: left_only on the 02:02 capture plans at tilt -10/+10/0 (reversal mirrors the roll: +10 reversed = old -10 lean). t_cut on that capture still fails (middle approach unreachable). Not run on the real robot. `scan_results/first_cut_plan_20261013/`.
- 2026-10-13 **Analytic IK uses the URDF tool offset** (builder, lead-reviewed): `rebel_analytic_ik` takes link6->TCP as input, the executor derives it from the live RobotModel; self-checks pass for knife_c and v1, gtest 8/8. left_parallel search on the 02:02 capture now runs in ~4 s: best fixed orientation theta_p 44 deg, blade 48 deg off the cut line (not usable); mock plan + mock execute completed. Flat pose is reachable at the front end of the 160 mm left cut, not along all of it (render `scan_results/first_cut_plan_20261013/viz/compare_before_now.png`). Next options: orientation varying along the stroke, or carton rotated 90 deg.
- 2026-10-13 **Varying-orientation left parallel cut** (builder x2, advisor-astra review, lead mock-verified): opt-in `left_parallel_varying_orientation_enabled` (+ `left_varying_*`); one continuous contact stroke with the knife angle varying along the cut, trimmed to the longest feasible interval (fails closed < 50 %). 02:02 capture, left_only, `left_varying_max_step_deg 15`: full 160 mm in 4.6 s, blade 7->0 deg to the top, 30->5 deg off the line, monotonic joints; mock execute OK. Default step 5 works but the elbow pumps (9.1 s). Real robot: not run; needs operator approval, air dry run first (TCP +-4 mm, blade not in collision model). `scan_results/first_cut_plan_20261013/`.
- 2026-10-13 **Left cut to the corners + approach-only debug stop** (builder, advisor-astra review, lead mock-verified): `left_cut_extend_to_corners` (+ `left_cut_corner_margin_m` 0.02, `left_cut_seam_cover_m` 0.03; varying mode only) searches the whole left edge minus the margin and keeps the longest reachable stretch that covers the tape crossing +-30 mm (>= 50 % of the nominal 160 mm). `left_debug_stop_at_approach` (left_only): plans the full cut, retains only the approach to the hover pose; execute needs execution_enabled AND debug_motion_execution_enabled. 02:02 capture: 280.8 mm kept (whole edge), theta_p 24.8 / deviation 35.5 deg, stroke 11.3 s, mock execute OK; approach-only mock execute ends on the planned joints. OPEN: planning the full cut while parked exactly at the hover pose fails the wrist gate (1-point transit) - operator decision pending. Not run on the real robot. `scan_results/extend_left_cut_20261013/`.
- 2026-10-13 **Wrist camera (Gemini 305 on knife_c) hand-eye, REAL arm_left** (`tools/wrist_handeye/`, builder + lead fixes): auto orbit around the table board (safety scene: horizontal slab board+50 mm, stand box, pole/head +50 mm; 10 % speed), 14/18 samples. Joint reprojection refinement absorbed the arm's ~4.5 mm positioning error into a 35 mm / 48 deg wrong X -> now rejected (> 5 mm / 2 deg from the AX=XB init), gate judges board consistency + scene cross-check. Result (PARK): link6 -> wrist_camera_color_optical_frame xyz (32.3, 98.5, 4.7) mm, rpy (-1.5, -30.5, -175.7) deg (matches the 30 deg holder lean); TSAI/PARK/DANIILIDIS agree <= 1.8 mm / 0.85 deg, LOO X <= 1.6 mm / 0.1 deg, board vs scene camera 2.9 mm / 2.8 deg, per-sample board scatter 4.5 mm (arm accuracy). The Orbbec driver publishes wrist_camera_link -> ... -> color_optical (identity), so attach link6 -> wrist_camera_link: `scan_results/wrist_handeye_20261013_112818/urdf_snippet_wrist_camera_link.xml` (NOT applied to the URDF yet). `leave_home.py` moves from home (inside the head pad) to a first view. UI eye-in-hand mode: builder still in progress.
- 2026-10-13 **Limit test of the varying left cut planner** (mock, 106 plans): deterministic; plans 42/42 carton positions (fixed search 26/42); quality depends on placement (closer / dy<=0: blade flat and <=15 deg off line; nominal 7/30; far: 45/45). Carton yaw +30 deg gives a perfect 0/0 full-length cut. Gap: no cut-quality gate (accepts 45/45). `scan_results/limit_test_20261013/README.md`.
- 2026-10-13 **Blade height / depth / top-only (lead).** YAML `cut_clearance_m` -0.001 -> -0.003 (side blade 3 mm below the top; restart needed). New planning param `left_varying_start_extra_inward_m` (default 0; varying mode only; builder, lead-reviewed): extra inward depth tapering linearly from the start to 0 at the finish. `middle_blade_reversed` stays true (false = dull side leads, operator); reversed blade + normal travel has no IK with knife_c on the left arm, so new planning param `middle_cut_reverse_travel` (middle_only only) cuts seam_end -> seam_start. SAFETY: cut strokes run with jump detection off and a mock plan contained a wrist flip inside the top stroke (tip 300 mm off the seam) - new fail-closed gate `validateCutStrokesStraight` (every cut stroke within 3 mm of its line, all patterns). `middle_only` now reuses `top_cut_allow_shortened_cut`/`top_cut_min_cut_fraction` (end pulled back in 5 % steps, full plans only). 07:49 capture: 90-95 % from home (70 % from a bad start pose), mock execute OK; not run on the real robot. `top_cut_*_offset_mm` are still the old-tool values (staged/continue_top_cut only). `scan_results/top_only_20261013/`.
- 2026-10-14 **Top cut left -> right + carton yaw room** (lead, mock only): top cut runs seam_start -> seam_end again (`middle_cut_reverse_travel` false) with the sharp edge leading (`middle_blade_reversed` true); that needs a side lean: new planning param `middle_cut_tilt_deg` (YAML -15.0; 0 has no IK, -15 full seam). Mock execute OK (constant 15 deg lean, 2 mm deep). Carton yaw sweep (07:49 + 09:20 captures): left + top both plan for yaw -10..+45 deg (CCW +; +45 = sweep edge), best +25..+45 (left blade flat and on the line); top fails at <= -15, left poor/failing at <= -20. `scan_results/top_left_to_right_20261014/`.
- 2026-10-14 **Left cut corner-to-corner, keep what the arm reaches** (lead, mock only): the left cut now starts at the detected back_left corner instead of back_middle_left. YAML defaults: `left_parallel_orientation_enabled`, `left_parallel_varying_orientation_enabled`, `left_cut_extend_to_corners` true, `left_cut_corner_margin_m` 0.005 (min allowed), `left_cut_seam_cover_m` 0.025 (was 0.030). The planner keeps the longest reachable part of back_left+5 .. front_left-5 mm that crosses the tape +/-25 mm (>= 50 % of the nominal 139 mm); the stroke itself is still fraction 1.0. 07:49 + 09:20: full 268 mm, no trim, left_only and t_cut; mock execute OK. -25 deg carton: kept 159 mm (back 109 mm trimmed; 30 mm cover refused it). -30 deg: refused (reachable part misses the tape). Side effect: the staged/side-tape hand-off/continue/plan_t_cut paths refuse while the varying mode is on. Blade up to ~31-35 deg off flat, ~38-41 deg off the line at the corners. Rotation budget (09:20 = newest capture, + 07:49): left plans -25..+60 deg, top -10..+55 -> both cuts -10..+55 deg; blade flat +15..+50. Code fix in searchLeftVaryingOrientation: joint-travel (1.0 rad gate) failures now shorten the cut (30 node bans per end, then drop the end station; fallback restart with 2) instead of failing after 40 node bans; kMaxRepairs 500. Gates unchanged. `scan_results/left_from_corner_20261014/`.
- 2026-10-15 **t_cut full motion in mock + transit self-collision fix** (lead, mock only): t_cut now shortens the top seam like middle_only. Mock execute found a left->top transit passing knife_c_handpiece through base_link (JointInterpolationPlanner checked only every 0.1 rad); fix: max_step 0.01 + new fail-closed gate validateTrajectoriesCollisionFree (all stages, every waypoint + 0.01 rad in between). t_cut plans AND executes fully (mock) for carton yaw -10..+55 deg on the 17:20 and 15:49 (local) captures, except 15:49 +40 (refused: remaining transit exceeds the wrist gate). advisor-astra reviewed: no serious bug. Then `middle_transit_extra_lift_m` (YAML 0.05): straight raise before the left->top transit; planSnapshot tries lift 0.05/0/0.10 per top length and reuses the left search across retries -> 15:49 +40 also plans and executes; nothing else changed. `scan_results/left_from_corner_20261014/` (t_cut + safe transit sections).
- 2026-10-15 **Real t_cut offsets (lead)**: top cut ~5 mm too far from the base = perception scene `dual_arm_v1.yaml` (box-seam-detection) used `dualcal_20261009_left_single` instead of `dualcal_20261012_left_hovercorr` (+5.9 x / -6.3 y mm on every point); scene switched to hovercorr (src + install copy, uncommitted in that repo). Planner/arm were on the detected line within ~1 mm (FK of the iRC-logged joints). Then the left cut stopped cutting (blade exactly on the face): new planning param `left_cut_inward_m` (YAML 0.005, [0, 0.008]) shifts the whole varying left stroke into the face; main install rebuilt (includes the other session's WP0/2/3 source). YAML `middle_cut_clearance_m` -0.005 (operator). Mock execute OK. `scan_results/topcut_offset_20261015/`.
- 2026-10-15 **Right arm alone (lead)**: `tools/right_arm_single/` (builder) used on the real right arm (.3.12): face cut works (`plan face --inward-mm`, default 1 mm; 5 and 2 mm were too deep). Right TOP half does not plan at most placements (joint6 at its range end: the right arm's top stroke needs the knife turned 180 deg vs the left arm; flipped-blade approximation, tilts -15..+20 and reversed travel all failed on the 21:52 capture). Operator: right top = whatever it reaches from the right end, >= 5 %: `top_cut_min_cut_fraction` is now a planning param ([0.05,1.0]); mock 17:20 -> 80 %, 20:22 -> 15 %, 21:52 placement -> nothing. Perception once returned a half-top (one flap) with cut_permission blocked + override: the 'face' cut then ran along the top - check `extended span` (~270-280 mm) before executing. `right_cut.py` retries read-only queries (Humble first-request race with ROS_LOCALHOST_ONLY=0). `scan_results/right_arm_single_20261015/rerun_inward/`.
- 2026-10-15 **Left arm defaults + return home (lead)**: operator's live values made YAML defaults: `left_cut_inward_m` 0.007, `left_parallel_max_tilt_deg` 10 (flatter blade, steep back-corner start trimmed; on the 21:52 placement the left search then finds no interval covering the tape - later placements cut fine on the real arm). New planning param `return_home_after_cut` (YAML true): plan_h_cut ends with a 'transit to supplied home pose after the cut' to the SRDF home (wrist- and collision-gated); mock t_cut 202224 + 1720 executed, final joints 0.0. Main install rebuilt; install_right NOT rebuilt (right arm unchanged). `middle_cut_clearance_m` now -0.003 (3 mm deep, operator 2026-10-17; takes effect when the executor restarts).
- 2026-10-15 **Cut video recorder (builder + lead)**: `tools/cut_recorder/cut_recorder.py`, passive (subscriptions only, tested). One clip folder per trajectory execution (opens on the JTC action status, closes 3 s after the last goal): knife/scene(0.5)/wrist/right_wrist mp4 (compressed topics) + clip.json + snapshot copy, default `/media/farhan/My Passport/igus_nvidia/cut_videos/`. `move_group.launch.py` starts it with the executor on `hardware_protocol:=rebel` (`record_cut_video` default true, `cut_video_cameras`, `cut_video_dir`). Mock-verified only (domain 194, fake cameras); real cameras/wrist frames untested; ~1 core + ~50 MB/min recording all three. install_right not rebuilt. `scan_results/cut_recorder_20261015/`.
- 2026-10-16 **Left side cut yaw window, step 1 (lead, advisor-fable + advisor-astra, mock only)**: operator wants a wider carton-yaw window for the left side cut; steeper blade allowed only toward the END corner (steep start did not cut the tape). Today's t_cut window (tilt cap 10): 0920 0..+55, 165734 -15..+35, 195708 -5..+50 (real captures from cut_videos). Negative side = back/start corner needs tilt (cap 20/30/45 buys ~5 deg yaw per 10 deg); positive-side front trims are NOT tilt: joint3/joint2 exceed the 1.0 rad contact-travel gate on the ~270 mm stroke. Existing fixed-mode reverse travel covers -25..+20 where forward covers +20..+65; t_cut reverse -10..+20 (top cut fails <= -15). Next: P4 reverse travel in the varying mode (back corner becomes the end -> graded cap fits the operator rule); joint1-3 travel gate vs two strokes needs an operator decision. Plan/evidence `scan_results/left_yaw_window_20261015/` (PLAN.md, README.md). Nothing changed in code/YAML.
- 2026-10-16 **Left yaw window steps 1-4 (builder, lead-verified, mock only, built ONLY into build_yaw/install_yaw; main install untouched)**: true blade-angle gate `left_varying_max_theta_p_deg` (operator: 15 deg from the start through the tape band; checked per station, on the search replay and on the retained stroke, read-only tolerance 1 deg; measured overshoot 0.00), graded end cap `left_varying_end_max_theta_p_deg` (default 15 = off; end 30 only adds 10-20 mm at the front), travel check refactored into `left_contact_travel.hpp` (unchanged 1.0 rad), `left_cut_direction` forward|reverse + `left_reverse_frame` about_normal|about_edge. Forward = bit-identical to the baseline (66 rows, lead re-check); 71 gtests pass. Reverse flat-blade cut plans NOWHERE at the 15 deg cap: about_normal points the blade tip OUT of the carton with the handpiece over the top and needs theta_p >= 25 everywhere; about_edge (blade upside down) needs 45 and is 30 deg off the line (frames/*.png). Do not use reverse on the real arm. Not yet in the main install or the YAML. Next candidate: step 6 split travel gate (positive-yaw end trims). `scan_results/left_yaw_window_20261015/README.md`.
- 2026-10-16 **Left yaw window step 6: split joint-travel gate (builder, advisor-astra reviewed, fix round done, lead-verified; mock only, build_yaw/install_yaw only, main install and YAML untouched)**: opt-in `left_contact_travel_mode` aggregate (default, bit-identical: 66/66 vs base_t_cut) | split. Split, on every left entry/cut/finish/lift stroke, same pure check in the search replay and `validateLeftContactJointTravel`: j4/j5/j6 aggregate <= 1.0 rad, j1-3 <= `left_contact_arm_travel_max_rad` 2.0, constant Pieper branch (`rebel_analytic_ik::classifyBranch`), no j5 sign change, margins |j5| >= 15 deg, elbow |j3-beta| >= 5 deg, shoulder |X| >= 0.05 m (Lipschitz subdivision between waypoints); joints mapped by name, refused without the analytic-IK self-check, without `left_parallel_orientation_enabled`, or when no left contact stroke / cut stroke was examined. Result: positive-yaw end trims gone (0920 +15..+40, 165734 0..+25, 195708 +10..+35 now 253-273 mm, gains up to +107 mm); ok-yaw window UNCHANGED (35/66; negative side = arm reach to the seam band (see 2026-10-17), edges = top cut/transits). Measured: j3 up to 1.67 rad, min |j5| 49.3 deg, elbow margin min 5.7 deg (entry; 10 deg would shorten 195708 yaw 0 by 9.7 mm). 33+71 gtests pass. Not for the real arm until: main rebuild with the real stack stopped, then a plan-only run on the real arm, then a slow execute, both with operator approval. Advisor-astra also asked for checks of controller tracking and blade clearance. Operator: carton placement is random, so moving it closer is not an option.
- 2026-10-17 **Left yaw window, negative yaw cause (builder diagnostic, lead-verified, mock only, install_yaw)**: the negative-yaw limit is ARM REACH, not the blade cap (0 candidates removed by it): in the seam band 82-100 % of knife poses need the wrist centre beyond the 541 mm envelope (0920 short by 15/43/70 mm at -10/-15/-20, 195708 by 2/23/52 mm). `left_parallel_max_yaw_deg` 45 (bound max) gains NO negative yaw (extra branches collide handpiece/carton); on the positive side it lengthens 0920 +55 and 195708 +50 only. Fixed-mode upright-knife reverse rejected by the operator. New opt-in log-only `left_varying_diagnostics` (default off; t_cut 66/66 identical). Remaining levers are geometric only (holder geometry bringing the wrist closer); placement is random. `scan_results/left_yaw_window_20261015/README.md`.
- 2026-10-18 **Left yaw window, angle levers (lead, mock only, install_yaw, plan only)**: tilt/pitch grid 15 (step 5 or 2.5) with the 15 deg tape cap: no new yaw, <= 2 mm closer. Tape cap 20/25/30 deg (operator asked to test; NOT adopted, operator rule still 15): 20 gains nothing; 25 and 30 gain one 5 deg step per carton (0920 -5, 165734 -20, 195708 -10), left_only = t_cut. Right arm doing the left cut: skipped by the operator. Open: holder / base-position what-if.
- 2026-10-18 **DEFAULTS CHANGED, both arms (operator: "save it as default, I will try to cut the box later")**: YAML `left_parallel_max_tilt_deg` 25, `left_varying_max_theta_p_deg` 25, `left_varying_end_max_theta_p_deg` 25, `left_contact_travel_mode: split`. MAIN install rebuilt (no robot stack running): the real arms now run ALL uncommitted executor work (blade cap, split gate, cut direction, diagnostics). Mock (main install, as launched): left t_cut no losses, +3 negative yaws, longer cuts; right face 0749 +30 now ok, +35..+45 shorter (theta_p cap), 0749 -25 fails on the blade-collision approach independent of these settings. Before cutting: plan-only on the real arm first, then a slow execute, both with operator approval; if 25 deg does not cut the tape, revert to 15 / tilt 10. `scan_results/yaw25_default_20261018/README.md`.
- 2026-10-18 **Dual planner left standoff 12 -> 15 mm (lead edit, operator OK; builder studies, mock only)**: with the blade model the left hover TCP sits only standoff - left_cut_inward_m (7 mm) from the wall and the blade box (~6 mm ahead of the TCP) overlapped the carton -> left face planned 11/44 yaw cells. `per_arm_planning.launch.py` `BLADE_MIN_CLEARANCES_M` left_lateral_standoff_m 0.015, then 0.0165 after a 14..22 mm sweep (same windows as 15-16 mm, min clearance 1.77 mm, 17 mm loses 0749 -5; single-arm blade-less: slab inside the wall at 10 mm, ~13 mm break-even, 14 mm 1-3 mm outside with no window loss; `scan_results/standoff_sweep_20261018/`) (dual planner only; single-arm stack unchanged): 34/44, min free-space blade-box clearance 0.81 mm (0.26 mm with the 25/25/split YAML; 16 mm gives 1.45 mm, same windows). Combined two-arm windows (yaw -10..+15, 25/25/split, main binary 10-18 10:18): current right holder -5..0 / -5..0 / none / -7.5 (strict-check fail) for 0920/0749/165734/195708 (right top half = joint6 limit); MIRRORED right holder -5..+12.5 / -5..+12.5 / -10..+12.5 / -7.5..+15, strict check 0 collisions, >= 160 mm arm-arm. Top-half lean 25 removes the random wrist-flip refusals (44/44); lean is an operator decision. Side finding: the blade-less single-arm planner puts the nominal blade slab 0.5-2.1 mm inside the wall at the left hover pose (model only, depends on TCP). `scan_results/left_face_blade_20261018/`, `scan_results/dual_window_15mm_20261018/`.
- 2026-10-21 **Dual plan videos + left-face trim cause (builder, lead-checked, mock plan-only, domain 219)**: `scan_results/dual_plan_video_20261021/` (videos/, pngs/, README). Overlays install_sag + install_seq, production overrides; 5 snapshots (real 12:34/10:07/10:03 of 10-20, captures 09:20/07:49) x phases/sequence = 10 plans ok. Left face trims the BACK end on all 5 (kept 176-225 of 278-284 mm corner-to-corner; front trim 0; tape crossing still covered); left top 90-100 %, right face full. Cause: the 25 deg blade caps (`left_varying_max_theta_p_deg`, `left_varying_end_max_theta_p_deg`, `left_parallel_max_tilt_deg`, 10-18 defaults) + `left_cut_inward_m` 0.007 push the back stations out of reach; caps 45 + inward 0 (10-14 settings) give the full face on all 5 (07:49 267.8, 09:20 268.6 mm = the 10-14 numbers) with theta_p up to ~40 deg (the steep-start-does-not-cut-tape issue of 10-16). Cap 35: full only on 12:34; cap 40: ~10 mm trim on 3, 39 mm on 10:03. Operator chose 40 (2026-10-21): set in arm_left_executor_overrides.yaml only (right arm keeps 25); not yet run on the real cell.
- 2026-10-21 **Left-face reach: sweep + start-cap ramp (advisors fable/astra; builder x2, lead-checked; mock plan-only, domain 219)**: `scan_results/left_reach_sweep_20261021/` (README, run/results_table*.md, videos/compare_startcap/, pngs/theta_profile/). No-code: inward 6 mm gains 0 mm, station spacing 5 mm gains <= 5 mm (1.5-2.3x planning time) -> not adopted. NEW CODE (uncommitted, src/igus_rebel_moveit_config; built ONLY into overlay `install_startcap`, main install not rebuilt): planning params `left_varying_start_max_theta_p_deg` (0 = off = old behaviour; else [band cap, 45]) + `left_varying_start_ramp_m` (0.05): steep cap at the stroke start, linear down to the band cap at the seam-band entry, band cap enforced through the band (also by the retained-stroke validator); 19 gtests in test_left_blade_cap, package tests pass. Mock (5 snapshots): start-cap off == production exactly; start 40/band 25/end 40 == production (the band cap never binds; band theta_p 3-19 deg); start 45/band 25/end 40/tilt 45: full face on 10:07, 09:20, 07:49 (12:34 already full), 10:03 254.5 mm (trim 19.6), start theta_p 42.1 deg, band max 20.3 deg. Operator 2026-10-21: SKIPPED (gain minimal) -> production stays caps 40/40/40, inward 7 mm, spacing 10 mm; the start-cap code stays in src with default 0 = off (no plan change), overlay install_startcap unused.
- 2026-10-21 **Bug fixes + MAIN install rebuilt + real stack on domain 11 (builder x2, lead-reviewed)**: (1) dual_cut_system.launch.py: robot IPs now default to the driver's 192.168.3.11/.12 (driver include scoped in a GroupAction, empty IPs unset; 9 new pytest); (2) RViz Plan&Execute safety gap closed: dual_cut_system passes `allow_move_group_execution:=false` (new arg) -> global /move_group plan-only (rebel_dual_table_moveit_config move_group.launch.py new arg `allow_trajectory_execution`, default true = standalone/friend setup unchanged); mock: execute_trajectory ABORTED, move_action plans only; tools/wrist_handeye uses /execute_trajectory -> needs allow_move_group_execution:=true; (3) executor: left_debug_stop_at_approach + left_contact_travel_mode split no longer refused (pure `expectedLeftStrokes`, approach-only expects no stroke; normal plans unchanged; mock evidence scan_results/approach_only_split_20261021/). dual_cut_bringup pytest 120 pass (colcon test needs PYTEST_ADDOPTS="-p no:anyio"; test_per_arm_planning_launch.py not registered in CMake). MAIN rebuilt 09:33 (igus_rebel_moveit_config, dual_cut_coordinator, dual_cut_bringup, rebel_dual_table_moveit_config; old binaries in ~/igus_backups/main_install_before_rebuild_20261021/): main now has sag top cut, coordinator retry/skip, start cap (off), the 3 fixes -> install_sag/install_seq/install_startcap/install_bugfix* overlays are obsolete (delete after asking). All gtests pass. Real stack started by the lead as systemd user unit `dual-real-stack-20261021` (ROS_DOMAIN_ID=11, LOCALHOST_ONLY=0, use_rviz, IPs explicit): both hw active, trajectory controllers INACTIVE (operator activates with dual_arm_recover.py activate); stop with `systemctl --user stop dual-real-stack-20261021`. 2026-10-22: right arm faulted 10-21 14:20 (joint 2 'Motor not enabled' right after enable) -> both latched; on 10-22 04:41-04:58 the operator launched dual_cut_system 6x in a terminal WHILE this unit ran (two /controller_manager on domain 11 fighting over the same CRI connections: watchdog drops, spawner 'already loaded', activate 'command interfaces not available'). Lead stopped the unit 10-22 ~05:00; operator runs the stack from the terminal. Rule: only ONE real stack per cell; check `systemctl --user list-units 'dual-real*'` and `ps` before launching.
- 2026-10-22 **Operator config changes (lead, YAML only, no rebuild; take effect on stack restart)**: left face caps back to 25/25/25 (arm_left overrides; expect the 49-98 mm back-end trim again) + left face `left_cut_inward_m` 8 mm (the max; +2 mm start extra tried and reverted); right face `cut_clearance_m` +0.002 tried then back to 0.0 (operator; +0.002 also lifted the right holder clear of a 0.46 mm table hit at the right face entry for the 10-22 placement x 0.392 y -0.227); right face depth `left_cut_inward_m` 4 -> 2 mm; left face cut_clearance stays -0.003 = the executor cap (operator asked 2 mm lower: needs a cap code change); top cut `middle_cut_clearance_m` -0.003 -> -0.005 in the shared executor YAML (both arms, the cap; + sag 2 mm at the centre). LATER 10-22 (operator): left face `cut_clearance_m` -0.006 (6 mm below the top; executor side-penetration cap raised 3 -> 6 mm in validateSettings, main igus_rebel_moveit_config rebuilt, old binary ~/igus_backups/box_h_cut_executor.before_cap6_20261022); right face `cut_clearance_m` -0.003 and `left_cut_inward_m` 0.0 (operator: "3 mm shallower" from 2 mm, clamped at the planner minimum 0). Lower right face = right holder 3 mm closer to the table (it already hit by 0.46 mm at cut_clearance 0 for the x 0.392 / y -0.227 placement). EVEN LATER 10-22 (operator): left face `cut_clearance_m` -0.0075; top cut `middle_cut_clearance_m` -0.006 (shared YAML) with `middle_cut_sag_m` 0.001 on both arms (start/end 6 mm, centre 7 mm); executor caps now side 8 mm / middle 6 mm (main rebuilt again, gtests pass; mock domain 226: both executors start and read back the values). Right face: cut_clearance -0.0075 (4.5 mm lower than -3); still too deep at inward 0 -> arm_right_base y +5 mm more in dual_arm_calibration.yaml (backup before_rightface5_20261022.yaml.bak; also moves the right top cut 5 mm towards the right end, overlap with the left ~5 mm less). Transit unwind detour UPDATE: round-2 fixes done (5 mm floor incl. self, strict carton ACM, stopped joins, dense controller-spline validation, lift-line check, deadline); advisor-astra round 2 still NOT SAFE for physical execution (no retime/dynamics check, sampling not a bound, dual check lacks 5 mm). Operator chose empirical validation: scan_results/unwind_fallback_20261022/validation/ - 13 detours: peaks 0.159 rad/s / 0.72 rad/s^2 = 0.20x / 0.14x raw limits, 1.01x / 1.37x of the 0.20/0.10 transit scaling (direct transits identical 1.37x: quintic overshoot of bang-bang accel, pre-existing), joint6 spline variation <= 2.262 rad, clearance wrist leg >= 7.1 mm in full dual model w/ table; mock execution OK (tracking <= 2.8 mrad); Gazebo single-arm replay OK (no tolerance violation). MAIN igus_rebel_moveit_config rebuilt with the detour, DEFAULT OFF (enable at runtime: ros2 param set /arm_left/box_h_cut_executor transit_unwind_detour_enabled true); old binary ~/igus_backups/box_h_cut_executor.before_unwind_20261022. Earlier note:  executor code in src (transit_unwind.hpp, planDetour) makes the left face->top transit plan via lift + wrist rotation in mock (scan_results/unwind_fallback_20261022/), but advisor-astra review = NOT SAFE as is (clearance floor can drop to ~0, carton contact ACM can leak into the detour legs in cut-debug/side-tape starts, concatenation joins not validated for the controller interpolation, path constraints/timeout not enforced) -> default set to false in src, main NOT rebuilt with it; fixes pending. Live placement x 0.376 also fails on the right face approach (right holder vs table, from the -7.5 mm right height). Right top finish now +15 mm (coordinator.yaml 0.015; executor accepts a marked derived seam end up to 10 mm + extension past the top face along the seam, pure helper snapshot_top_face.hpp + 7 gtests, main rebuilt, mock scan_results/endext2_20261022/ 15.0 mm reached, rest unchanged; side points still 10 mm -> 15 mm fails if the detected seam end is > ~5 mm past the edge). Earlier: Right top finish +5 mm: new coordinator param `top_split_right_end_extension_m` (builder, lead-reviewed; left_max only, [0, 0.02] m, executor refuses seam_end > 10 mm outside the top face -> usable ~9 mm) set 0.005 in coordinator.yaml, main dual_cut_coordinator rebuilt (old binary ~/igus_backups/dual_cut_coordinator_node.before_endext_20261022); mock scan_results/endext_20261022/: right end exactly +5.0 mm, everything else unchanged. Placement note: 10-22 carton was ~40 mm off the 10-20 positions (x 0.43-0.44, y -0.19..-0.20).
- 2026-10-20 **Mocap re-check (lead, mock only)**: cri-move-joint `rebel_mocap_follower` + `rebel_servo_relay` installs match their source (10-18); tests 66 pytest + 39 relay gtest pass. Mock domain 218 against TODAY's main dual stack (dual_cut_system mock, main install + only the two worktree packages via their `package.bash`, see `scan_results/mocap_first_real_20261020/mock_env.sh`): both arms followed the dual sine (max error <= 15 mrad); right NaN -> only right HOLD 0.3 s, left kept following; deadman release -> both DISABLED, arms still. Still NEVER run on the real arms. First real test: `arms:=left`, `params_file:=scan_results/mocap_first_real_20261020/mocap_follower_dual_slow.yaml` (max/catch-up 0.1 rad/s), left to SRDF `ready` first, coordinator must be running (silent coordinator = hold), no RViz/cut execute during mocap (follower can't see MoveIt action goals).
- 2026-10-20 **Top-cut lid sag + coordinator retry/skip (builders, lead-reviewed) - OVERLAYS ONLY, main install NOT rebuilt**: executor `middle_cut_sag_m` (planning, [0,0.006], default 0 = unchanged; profile s = sag*max(0,1-(d/h)^2) from seam_center + corners, polyline stroke, straightness gate +sag) in `install_sag/` (built 11:46 from current src; mock: profile error <= 0.013 mm, executed; 8 new gtests); coordinator `plan_retries` 2 (random executor refusals only), `top_split_skip_right_top_fraction` 0.995 (sequence mode: right does only its face when the left reaches the whole seam), sag-aware tip-on-line, in `install_seq/` (100 gtests). Operator ran the stack meanwhile, so both are used by sourcing install_sag + install_seq AFTER install/ in the launch terminal; rebuild main with the stack stopped later (overlays carry COPIES of their YAMLs). Overrides now: both arms middle_cut_sag_m 0.002, left middle_cut_clearance back to the YAML -0.003, left face 7 mm.
- 2026-10-20 **Sequence mode: hold before penetration INSTALLED 09:44 (builder, lead-checked, 94 gtests)**: the inserted delay now holds just before job 2's first ENTRY (left: face -> transit/align/dwell over the top-cut start -> hold -> descend + cut). Mock margin 5.0: hold 15 s, makespan 79 s (same as the old insertion point), measured min cross 157 mm, skew max +1.2 s, no trips. coordinator.yaml default sequence_skew_margin_s 5.0 (2.0 tripped the skew gate on the real arms: right segment 7 approach >2 s late); schedule_mode default still phases. Real cell 2026-10-20: one sequence run (margin 2) stopped by the skew gate (safe stop). Operator overrides today: right face cut_clearance -0.001, left_cut_inward 0.004; left top middle_cut_clearance -0.005 (lid sags ~2 mm mid-seam; snapshot seam_center is always the exact midpoint of start/end, so no sag info). Rollback binaries scan_results/sequence_mode_hold_before_entry_20261020/rollback/.
- 2026-10-20 **Dual cut video recording (lead)**: `cut_recorder.py --coordinator-status-topic /dual_cut_coordinator/status` records while the coordinator is WAITING_BARRIER or EXECUTING (one clip per execute, both arms, phases and sequence modes); `dual_cut_system.launch.py` starts it on hardware_protocol:=rebel (args record_cut_video true, cut_video_cameras, cut_video_dir; post-roll 5 s). Tests: recorder 32, dual_cut_bringup 106; functional check on domain 214 with a fake status (clip opened/closed, trigger coordinator); not yet run with real cameras. Also: right face `cut_clearance_m` -0.0015 in arm_right_executor_overrides.yaml (operator: right face too low).
- 2026-10-20 **phase_order side_first INSTALLED (builder, lead-reviewed, 93 gtests)**: default now `phase_order: side_first` in coordinator.yaml (A = left face + right top, B = left top + right face, no return home between phases). Mock (capture_0556, left_max): A parallel 41 s, B serial (left first; parallel missed by 0.14 mm) 51 s, total 93 s vs 132 s top_first; min cross measured 97 mm; coverage left 0..85 %, right 82..100 %. `top_first` = previous. Also in the binary but OFF and NOT mock-run: `schedule_mode: sequence` (segment-window all-pairs check, skew gate 2 s, per-segment goals; advisors: fixed time band rejected; before a real run: tube/ stop-distance measurement, slow first run). Sequence MOCK RUN done (builder, domain 214): left job 2 delayed 9 s (left top vs right face otherwise 0.0497 m < 0.05 padding), makespan 73 s (side_first 93, top_first 132), executed with no skew/monitor trip, max tracking 0.013 rad, measured min cross 157 mm; dispatch drift ~0.09 s per segment (right +1.15 s after 13 segments, margin 2 s) -> raise margin or merge DWELL segments before longer plans. `scan_results/sequence_mode_20261020/`. Rollback binaries scan_results/side_first_20261020/rollback/. Gotcha (builder): changing an executor planning param after it planned clears its plan and detected_carton.
- 2026-10-20 **OPERATOR REQUIREMENT (next, not started): independent arm sequencing**: each arm runs its own cuts back to back with no return home between cuts and no waiting at a phase barrier (e.g. right: short top cut, then directly its right face; left: left face then top). Today: each phase ends with return_home_after_cut and both arms wait for each other; mock time ~131 s (phase A serial ~102 s: left top to 85 % and right face -> knife holders -6 mm in the all-pairs swept check; phase B parallel ~29 s); free-space transits ~60 % of each phase. Needs time-aligned cross-arm validation with a tracking-lag margin instead of the whole-phase swept volume (safety design change -> advisors + mock first), one continuous plan per arm, and execution without phase barriers.
- 2026-10-20 **Right top cut in the LEFT arm's direction (operator idea; lead; real arm OK)**: the right top from the right end reaches only 5 % (carton y -0.202) / 80 % (09:20 spot) because the knife must face the travel direction -> turned 180 deg vs the left arm -> joint6 at its range end. Same direction/orientation as the left arm, started mid-seam (mock): start 50 % -> ~75 %, 70 % -> ~94 %, 77-80 % -> right end. `right_cut.py plan top --start-fraction F` (trims the converted snapshot's seam, keeps its mtime, sets middle_cut_reverse_travel; 36 tests) - REAL right arm at --start-fraction 0.77: start, end and depth correct (operator). Operator rule (restated): left top = as far as it reaches, right = only the remainder; coordinator `top_split_mode left_max` (default) + fail-closed top coverage check (builder, lead-reviewed; 66 gtests incl. 20 new): left top as far as it reaches, right top from left reach - 12 mm to the right end in the left direction via a derived snapshot (~/.ros/dual_cut_coordinator/right_top_snapshot.json, source mtime kept); mock case a: left 0..85 %, right 82..100 %, executed OK. INSTALLED into the main install 07:31 (robot stack stopped); rollback binaries in scan_results/top_split_left_max_20261020/rollback/; `top_split_mode: half` = old behaviour. Not yet run on the real cell.
- 2026-10-20 **Real dual cell: right e-stop + recover PROVEN (operator)**: right e-stop latched both arms (left LED stays green: software cross-stop, left controller never e-stopped); status showed both hw unconfigured with controllers still ACTIVE (the 10-15 case); `recover --root right`: right drives enabled on attempt 2 (Motor not enabled mask 0x63 on attempt 1), left on attempt 1, controllers re-activated, status healthy, rearm OK, both arms move. Launch bug: dual_cut_system.launch.py declares left/right_robot_ip default "" which overrides dual_table defaults -> pass both IPs explicitly (fix after the session). Safety gap: RViz MotionPlanning Plan&Execute on the dual /move_group can execute on the real controllers, bypassing the coordinator (rejected today only because controllers were inactive) -> disable execution in the dual move_group. Right face depth in dual: `arm_right_executor_overrides.yaml` left_cut_inward_m 0.001 (right face cut OK at 1 mm after the base correction).
- 2026-10-20 **Right face too deep on the real arm; pause-and-measure flow (lead, mock-verified domain 214)**: right_arm_single face cut was too deep at --inward-mm 1 AND 0 (0 = blade tip on the detected face; the planner range is [0, 8] mm), so the error is the right-arm position (right base calibration), not a setting. Pause flow: `right_cut.py plan face --inward-mm 0 --set left_debug_stop_at_approach=true --set left_contact_travel_mode=aggregate`, `debug_motion_execution_enabled true`, `right_cut.py execute` -> model tip exactly 10.0 mm in front of the detected face at the back end of the stroke; measured gap g gives the error d = 10 - g; the full cut then plans and executes from the pause pose (split, approach-only false). BUG (other session's executor, not fixed): left_debug_stop_at_approach is refused with left_contact_travel_mode split ("no left contact stroke was found to check") -> use aggregate for the approach-only plan. Side-tape hand-off route not usable for the right arm (needs a side_tape_seed block; read-only side_tape_handoff_box_offset_base_mm [0.6,-12.3,-8.4] is a LEFT-arm correction). Fix plan: shift arm_right_base y in dual_arm_calibration.yaml by +d (right face outward = -y world). `tools/dual_run/check_placement.py` (read-only placement check) added. APPLIED (operator measurement at the pause: blade tip ON the wall, 3 mm above the seam): `dual_arm_calibration.yaml` arm_right_base y +10.0 mm, z +3.0 mm (converter check: right face moves 9.94 mm outward and 3.19 mm down in the right base frame); backup `dual_arm_calibration.before_rightface_20261020.yaml.bak`; affects the dual stack too (right top half 3 mm lower). Next: re-run the pause (expect ~10 mm gap), then cut at --inward-mm 1.
- 2026-10-14 **Dual-arm control system plan v2** (Plan agent + advisor-fable + advisor-astra + operator answers; not started, nothing built): one coordinator owns execution/STOP, executors plan-only per arm (wrapper route), swept-volume rule (tracking lag ~100 mm >> calib error), target = simultaneous cutting in crossed phases (A: left top half + right side, B: left side + right top half), software cross-stop (no hardware e-stop wiring: fault group + coordinator + STOP button), joint limit stops only that arm. Right arm has holder C installed. `scan_results/dual_arm_control_plan_20261014/PLAN.md` (phases P0-P6). Right base now from the hand-eye calibration (operator: the tape/Isaac layout is sim-only): `rebel_dual_table_description/config/dual_arm_calibration.yaml` = calib2 right base xyz (-1.3, -454.3, +4.8) mm, rpy (-1.04, +0.48, +2.81) deg + hovercorr camera; old nominal file kept as `dual_arm_calibration.nominal_20261006.yaml.bak` (untracked); still calibrated_unverified until right-arm touches (P2).
- 2026-10-14 **Dual-arm stack build (mock only, nothing committed, no real motion)**, evidence `scan_results/dual_arm_stack_20261014/` (design: `design/P3_P4_DESIGN.md`):
  - P0 (builder): shared prefixable `igus_rebel_description/urdf/knife_c_tool.macro.xacro` (single-arm URDF semantically identical, gate `p0_model/scripts/compare_single_arm_urdf.py`); dual model knife_c on both arms, SRDF derived from igus_rebel2.srdf by `make_srdf.py`; camera pole in the dual move_group.
  - P0b/P0c (builder): dual-only real-mesh collision hulls for base/link1-6/motor1-5 (under-coverage up to 88 mm -> 0), 6 'Never' pairs re-enabled, dual-only blade box `<prefix>knife_c_blade`. Home arm-arm distance 222 mm.
  - P1 driver (builder): JOINT_LIMIT_MIN/MAX no longer trips the fault group (only that arm); STATUS ESTOP field only logged (semantics unknown - check log on the next real e-stop press). Installed: the real driver loads it on its next restart.
  - WP4 `dual_cut_bringup` (builder): per-arm namespaced plan-only move_group + executor + joint_state relay; left per-arm plans equal single-arm. Right arm misreads the snapshot until WP2 (frame transform) - its plans are invalid.
  - WP1/5/6 `dual_cut_msgs` + `dual_cut_coordinator` (builder): swept-volume validator (FCL error measured 0 mm on our model, 2 mm tolerance, sampling-gap term), tip-on-line + frame gates, crossed phases, direct FJT goals, 20 Hz monitor, STOP (one-point hold + cancel, 30 ms in mock), T1 confirmed (move_group does not stop the other arm). Tested against a fake plan provider.
  - 2026-10-15 WP0/WP2/WP3 done (builder) in `box_h_cut_executor.cpp` (+653/-8, YAML unchanged), built ONLY into isolated `build_p3/` + `install_p3/` (main install still the old executor; rebuild main only when the real stack is stopped): snapshot_frame_mode fixed_transform + snapshot_relabel rotate_180 (require plan_export_only), middle_seam_stop center + overlap, ~/get_planned_solution, ~/plan_h_cut_from_state (override plans not executable). Regression vs baseline PASS (t_cut/left_only bit-identical; middle_only within its own run-to-run envelope, KDL 7.7e-5 rad), evidence `scan_results/dual_cut_p3_regression_20261015/`. Right arm in mock: top half and right face lie on the world lines within 0.01 mm; right face with the extended/varying default fails on 09:20 (joint3 aggregate limit) -> right-arm reach sweep running; WP7 coordinator integration with real executors running.
  - 2026-10-15 WP7 (builder): coordinator + REAL per-arm executors end-to-end in mock (domain 204), both captures: phases A and B parallel, tip-on-line <= 0.014 mm, measured arm-arm min 168-216 mm, planning ~70 s (right face), snapshot age at phase B start ~110 s (limit 240). Right base read from the calibration YAML only (launch). BLOCKER found: single-arm model has no blade collision -> per-arm approach transits push the dual blade box up to 5.2 mm into the carton; strict world check refuses phase A (WP7 runs used a temporary 6 mm tolerance - mock only, never real). Fix in progress: opt-in `blade_collision` xacro arg (default off, identity gate) + executor `carton_contact_links` + per-arm planners use both; built into isolated build_p3b/install_p3b. Same blind spot exists for the real single-arm left arm (decision for the operator later).
  - 2026-10-15 right reach (builder): right face = left_only under rotate_180 with `left_cut_corner_margin_m: 0.04` (5/5 per capture, 14-17 s, tip 0.005 mm on line; yaw -30..+45 except 07:49 +30); right top half (middle_only+center, tilt -15) works ONLY for carton yaw <= 0 deg (joint6 limit margin 0.015 rad at 0, 0.17 at -5, 0.31 at -10) -> combined two-arm yaw window ~ -10..0 deg. Operator decision pending: place the carton ~5 deg clockwise (from above) vs a different right-top tilt. Overrides file no longer carries the base (launch injects it from the calibration YAML). Evidence `scan_results/dual_arm_stack_20261015/right_reach/`.
  - 2026-10-15 blade collision (builder): opt-in `blade_collision` xacro arg in the shared knife_c macro (default off: single-arm URDF byte-identical), executor read-only `carton_contact_links` (default = [tool_link]); regression PASS (baseline rebuilt because the executor YAML changed meanwhile: middle_cut_clearance_m -0.005, left_cut_inward_m 0.005); left arm with blade on: same plans/times. Strict dual run 09:20: 2/3 pass, 1 refused (blade box grazing at the 10 mm hover/standoff) -> per_arm_planning.launch.py raises hover_clearance_m/left_lateral_standoff_m to 0.012 when blade_collision is on (lead edit). per_arm `blade_collision` default still false until the main install has the new executor (built only in build_p3b/install_p3b). Evidence `scan_results/dual_arm_stack_20261015/blade_collision/`.
  - 2026-10-15 05:30 MAIN INSTALL SWITCHED (lead, operator OK): igus_rebel_description, dual_cut_msgs, igus_rebel_moveit_config (executor source sha f3a6e691..., incl. the other session's left_cut_inward_m), rebel_dual_table_*, dual_cut_bringup, dual_cut_coordinator, dual_teleop built into build/ + install/ from a clean shell. Checks: single-arm URDF identical (both variants), executor gtests 4/4, mock (domain 207) 6/6 plans; with left_cut_inward_m=0 t_cut/left_only are BIT-IDENTICAL to the pre-change baseline (5/5 runs, both captures); middle_only within its envelope; the only left-arm difference is the other session's intended left_cut_inward_m 0.005. Old binary kept at scan_results/dual_arm_stack_20261015/main_install_switch/box_h_cut_executor.main_before. per-arm blade_collision default now TRUE (12 mm hover/standoff). Real Terminal 2 must be restarted to load it.
  - Operator 2026-10-15: right controller IP 192.168.3.12 confirmed (left 192.168.3.11). Ultrasonic knife: switched MANUALLY for now; later by the robot (digital output, per-arm service /igus_rebel_<arm>/set_digital_output) -> coordinator knife on/off per phase is a later task.
  - 2026-10-15 right-arm hover test (single_right, session ~/dual_arm_calibration/right, left-arm TCP, 1 touch per board crosshair 1-4, no stickers): predicted vs touched 8.2/12.5/15.0/12.5 mm lateral, systematic (dx -1.7..-6.8, dy -8.0..-13.4, dn 0.2..2.3 mm). Cause undetermined (right knife TCP vs right camera fit) - needs tilt-diverse touches or a right-arm pivot. Operator will move the table and redo a full session (both arms, home-made fit/check stickers). Old left touches moved to ~/dual_arm_calibration/left/touches_20261012_oldTCP.jsonl.bak. Real stack ran with ROS_LOCALHOST_ONLY=0 on domain 11 and the camera dropped to ~1.5 Hz with 'sequence size exceeds remaining buffer' (probably another LAN host on domain 11); keep all real terminals consistent, preferably ROS_LOCALHOST_ONLY=1.
  - 2026-10-15 operator: the RIGHT arm's knife was mounted FLIPPED (180 deg about the knife axis; blade point ~5 mm to the right) during that hover test - explains part of the ~12 mm offset. Recommended: remount it like the left arm (holder fits both ways) because the right-arm planner design (rotate_180 relabel, shared knife_c model, sharp edge leading) assumes identical tools; then right-arm pivot + caliper check. All board-position-1 touches/table images were moved to *.bak in ~/dual_arm_calibration/{left,right}. Operator caliper: right blade exposure (seat face -> tip) 14.3 mm vs left 14.4 mm (2026-10-12).
  - 2026-10-15 RIGHT-BASE HOVER CORRECTION applied (operator: left TCP for the right arm, no pivot, no stickers). Right hover tests (board crosshairs 1-4 after the knife flip + board move; entries in ~/dual_arm_calibration/right/hover_test.jsonl, full log .bak) re-predicted through the DUAL chain (YAML camera + right base): mean touched-predicted (-1.2, +0.5, +3.1) mm, z significant, residual rms 4.6 mm (the hover tab's 10-13 mm is against the right-only fit, not the dual chain). `dual_arm_calibration.yaml` arm_right_base xyz -> (-0.08, -454.72, +1.68) mm, rpy unchanged, still calibrated_unverified (padding stays >= 20 mm); previous file `dual_arm_calibration.handeye_calib2_20261014.yaml.bak`; evidence `scan_results/right_base_hovercorr_20261015/compute.py`. NOTE: 'Record offset' on the Hover test tab does not write calibration touches (touches.jsonl).
  - Done 2026-10-15: `dual_cut_bringup` one-command `dual_cut_system.launch.py` (hardware_protocol required, execution off) + `dual_arm_recover.py` (status/recover/activate) + README. `dual_teleop` (builder): per-arm MoveIt Servo on the dual model with arm selector (console l/r/e, gamepad LB/RB), starts disabled, blocked while the coordinator executes or a controller is inactive; Servo collision check ON for cross-arm + scene (stops ~33 mm before the other arm in mock) but same-arm pairs are allowed (Servo has one self threshold), so same-arm self-collision is NOT protected while jogging. Touch mode (console t+y, gamepad both stick clicks 1 s, service): selected arm's blade/handpiece/holder/tip may touch detected_carton + table at 1/6 speed, auto-off on arm switch/disable/coordinator activity/inactive controller/120 s; after OFF a retreat window (80 mm / 60 s) also allows link6 + wrist camera vs carton/table so the knife can be jogged out. Blade reaches ~0.9 mm above carton, contact on table. 56 tests.
- Prints: the table board now goes on **A4 landscape**, picked automatically. 3D-printed ribbed backing plates are in `cad/calibration_plates/`; the STL/STEP files are in `~/dual_arm_targets/`. How the arm plates mount to the arm is still open (finger tab or bolt boss).

**Physical prerequisites:**
- arm_right has been moved to 192.168.3.12 (operator, 2026-10-08); `right_robot_ip` already defaults to it in `dual_table.launch.py` (equal IPs are refused).
- Wire the two controllers' e-stops together.
- Remove the knives for commissioning.

**Next steps (advisor gate order):**
1. Rebuild the driver.
2. Run arm_right alone at low speed and check its gains.
3. Add collision padding, the camera pole and the carton table.
4. Run the dual launch with controllers inactive, then confirm arm identity by moving each arm from its pendant and watching `/joint_states`.
5. Record and solve the calibration, and pass the gate.
6. Do a small first dual move, then e-stop one arm while the other crawls, to prove the group stop live.

**Open:**
- Any kinstate other than NO_ERROR (including joint limits) trips the group. Whitelisting joint-limit states is a later decision (`Safety::IsGroupTrippingKinstate`).
- Real kinematic accuracy is unknown. With 0.4° joint offsets, nominal-FK tip error is about 7 mm (synthetic), and the gate would FAIL. In that case, adjust the joint zero offsets in iRC, or pad about 10–15 mm.

## 2026-09-29 Servo teleop changes (mock only)

With `run_teleop:=true`, MoveIt launch now starts Humble Servo via a bounded one-shot
service client. Keyboard and gamepad still start Servo when needed but skip a duplicate
call if `/status` is publishing. Humble's second start returns success yet restarts
the calculation thread; the status guards are best-effort when independent clients
start simultaneously. Keyboard twist and joint jog keys republish at 50 Hz for 0.3 s,
with fresh stamps; a new key replaces the command and resets its deadline. The
increment service remains available.

Build passed on Humble. Domain 240 required a temporary Fast DDS XML portBase=1000
(default port computation overflows); all launched ROS processes used
`ROS_LOCALHOST_ONLY=1` and `mock_hardware`. Servo `/status` emitted 0 without
manual start and after MoveIt restart. From a nonsingular mock pose, a 5 mm keypress
sent 15 commands in 0.3 s and moved the TCP 2.1-2.2 mm (not the nominal 5 mm);
four keys spaced 0.15 s moved ~4.8 mm with 38 published commands. No commands
after the deadline, and sampled TCP travel after stop was 0 mm in 0.2 s. Joint
jog republishing yielded 15 commands and joint motion. The 5 mm displacement
criterion remains unmet; do not infer physical step accuracy from mock results.

2026-10-11 keyboard teleop "too fast / floaty" (mock-verified, real arm not yet):
joint jog was a fixed 1.0 rad/s (= the 0.785 rad/s limit) that `-`/`=` did not change;
now 0.1 rad/s default (0.01-0.4, scaled by `-`/`=` with the Cartesian speeds). Floaty
cause: when a command ended Servo went quiet and the JTC kept the last point *with its
nonzero velocity*, so the velocity loop (ff 0.4, p 1.0) crept 0.4*v past it. The keyboard
now streams zero commands for 0.2 s after every command, and a held key (auto-repeat
< 0.1 s apart) only extends the command by 0.12 s, so release stops within ~0.12 s; a tap
is still 0.3 s. Mock (domain 187): travel after release 7.6-8.3 deg -> 0.2-0.6 deg, last
Servo point velocity 0. The gamepad teleop has the same Servo/JTC path and was not changed.


## 1. Current state (2026-09-27)

- Branch `hcut-path-consistency`, HEAD `2eb8bd0` (last commit). The P0/P1/P2 hardening
  round is complete in the working tree as **uncommitted** changes on top of it; the
  operator decides when to commit. `git diff 2eb8bd0 --stat` lists them.
- What the round changed, by area:
  - **CRI driver (`src/igus_rebel`)**: `Override 100.0` sent after `MotionTypeJoint` on
    every (re)connect; 50 ms stale-`write()` watchdog zeroes ALIVEJOG; jog clamped to
    +/-100 %, NaN -> 0; `on_init` waits up to 5 s for the first STATUS and fails
    otherwise; `read()` returns ERROR (jog forced to zero, driver restart required) if no
    valid STATUS for >200 ms or after any reconnect; socket keepalive/timeouts; framing
    split into `CriFraming.cpp`, safety arithmetic into `RebelSafety.cpp`;
    GetKinematicLimits request removed. New gtests `test_cri_framing`,
    `test_rebel_safety`, `test_rebel_driver` (real driver against a fake CRI server on
    loopback). `controller.yaml`: JTC constraints (trajectory 0.25 rad, goal 0.02 rad,
    goal_time 3.0 s, stopped_velocity 0.05 rad/s), D gains 0,
    `rebel_arm_velocity_controller` removed. `rebel.launch.py` accepts `isaac_topic`;
    the default `hardware_protocol` is still `rebel`.
  - **H-cut executor**: parameter table with read-only / planning / runtime scopes
    (read-only `param set` fails; planning changes rejected as busy during calls,
    execution and cut-debug sessions); `clear_plan` answers busy instead of waiting;
    `debug_allow_stale_snapshot` blocks every execute of a plan/session loaded with it;
    correction records must contain `planning_frame` and `tool_link`;
    `external_snapshot_max_age_s` capped at 600 s (YAML 240 s); all doubles must be
    finite; `t_cut_handoff` auto search probes 0.95 first, then 0.05 + bisection, with
    the left roll search once per request; `left_roll_diagnostics_enabled` param;
    cut-debug stages `start_planned -> start_executed -> start_saved` (no endpoint
    execution, no save retains a plan); wrist guard fails closed on a transit-stage count
    mismatch; `NearestBranchTransitPlanner` retries the original pose goal once and shares
    one `planning_timeout_s` budget; scalings rescaled to contact 0.1376/0.0954 and
    transit 0.4127/0.2863 (same physical speed as before); `cut_pattern` default `t_cut`.
  - **MoveIt config**: joint limits 0.785 rad/s / 5.24 rad/s² (igus/CPR); Pilz
    `cartesian_limits` rescaled (0.01817 m/s, 0.0524 m/s², 0.0727 rad/s); URDF velocity
    limits 0.785; `allowed_start_tolerance` 0.02; SRDF collision matrix regenerated by
    sampling (17 adjacent + 59 never disabled, 29 checked incl. link2-motor4); no virtual
    joint; carriage joints fixed; Ruckig evaluated and not enabled; KDL timeout 0.25 s
    with a commented TRAC-IK block; `move_group.launch.py`: `run_teleop` default false,
    `run_gamepad`, `run_camera_pole`, namespace arg removed; teleop nodes call
    `start_servo` on Humble; keyboard increment default 5 mm, max 30 mm; camera pole
    re-applied every 5 s; simulation uses the XEG wrapper.
  - **Other**: `compal_box_perception` temporal filters removed (one-shot snapshots
    report the current normal), `snapshot_max_receipt_age_s` 1.0, `detect_tape_seam` is
    now `ros2 run compal_box_perception detect_tape_seam --image ...`, `colcon test` runs
    pytest; `handeye_pose_replay` refuses `wait_for_enter` without a TTY;
    `igus_rebel2_robotviewer.urdf` removed; meshes decimated; carriage collision mesh
    `meshes/xeg32_collision/right_carriage.stl` (convex hull); Dockerfile defaults to
    Humble, container `ros2_rebel_dev`.
- Docs (README, CLAUDE.md, XEG32_MOVEIT_CHANGES.md, CONTEXT.md, SoftwareArchitecture.md,
  handeye README and the three HTML guides) were re-checked against this code on
  2026-09-27.
- Operating defaults are unchanged: `execution_enabled`, `debug_motion_execution_enabled`
  and `cut_debug_correction_enabled` are `false`. The YAML left correction slot
  points at the orientation-only derivative
  `/home/farhan/cut_debug_corrections/left_capture_frame_000001_20260916_235239_389784_orient_only_tcp20260924.json`
  (taught blade angle, geometry-derived positions; the original 2026-09-16 record's
  translations are invalid on the current TCP).
- **Knife camera (new package `knife_camera`, 2026-09-27)**: Logitech C930e knife-view
  webcam via `usb_cam` (apt `ros-humble-usb-cam`, `v4l-utils`), launched separately with
  `ros2 launch knife_camera knife_camera.launch.py` (not wired into `move_group.launch.py`).
  Publishes `/knife_camera/image_raw` (+ `/compressed`, `/camera_info`), 1280x720 MJPEG
  -> rgb8 at 30 Hz, frame `knife_camera_optical_frame`, uncalibrated (the knife tip is a
  fixed pixel; camera and knife move together). Manual focus from
  `config/knife_camera_controls.yaml` (`focus_absolute: 110`, tuned by the operator with
  `ros2 run knife_camera focus_tune.sh`), applied with v4l2-ctl because usb_cam 0.8.1's
  `focus_auto`/`exposure_auto` names fail on kernel 6.x; auto exposure/WB kept,
  `exposure_dynamic_framerate` off. Crosshair overlay at the knife-tip pixel is deferred.
- **Camera topics per arm + gripper cameras (2026-10-20)**: `cameras.launch.py` now publishes
  `/arm_left/wrist_camera/...` (was `/wrist_camera`) and `/arm_right/wrist_camera/...` (was
  `/right_wrist_camera`); TF frames are unchanged (`wrist_camera_*`, `right_wrist_camera_*`;
  orbbec takes topics from the launch arg, frames from the config `camera_name`). New USB
  gripper cameras (05a3:9230, no serial, chosen by USB port): `/arm_left/gripper_camera`
  (port 1-1.3; 1-1.2 gave USB errors -32/-71 after a reboot) and `/arm_right/gripper_camera` (port 1-1.1), raw_mjpeg 1280x720 at 30 Hz,
  ~1 % CPU each, measured on domain 173. Consumers updated (calibration UI, mock wrist camera,
  tools/wrist_handeye, cut_recorder, camera_sync_check). Not yet verified: the renamed 305
  topics and their TF frames on a fresh launch (the running launch was left alone).
  Historical text below uses the old topic names.
  The C930e knife webcam was removed from `cameras.launch.py` the same day (arg `knife`
  gone); start it with `ros2 launch knife_camera knife_camera.launch.py` if needed.
  Startup race fixed: usb_cam scans all /dev/video* at start and aborts if an Orbbec node
  vanishes mid-scan (USB reset / driver claim), so the gripper cameras start first and the
  Orbbecs wait 2 s (`GRIPPER_SCAN_DELAY_S`). No `respawn` on them: with Ctrl+C launch
  respawned them forever. 4 clean start/stop cycles on domain 173, all cameras at rate.
  2026-10-22: gripper auto-recovery: `scripts/gripper_camera_supervisor.py` (tests:
  `test/test_gripper_camera_supervisor.py`, 10 pass) restarts usb_cam on child exit, device
  path gone/changed, or camera_info stall. Verified on domain 187: SIGSTOP stall -> restart
  -> 30 Hz; Ctrl+C clean, no restarts. Not yet verified: physical unplug/replug of a gripper
  camera (USB reset needs root: no udev rule for 05a3:9230) and Orbbec hot-replug recovery.
  2026-10-26: after a reboot the hub sits in PC port 3, so the gripper configs are now by-path
  `usb-0:3.3` (left, unverified guess) / `usb-0:3.2` (right); the launch warning lists where gripper cameras
  are plugged in. The 336 (hub port 2-3.1) dropped off USB every ~20 s whenever it, the left 305 (2-3.4)
  and both gripper cameras (1-3.x) streamed together; any two of them were stable for 75 s, so it looks
  like hub power/bandwidth. Wrist 305s now default to off (`wrist:=true right_wrist:=true` to enable);
  scene + grippers ran 75 s with no drops. Re-enabling the 305s needs the 336 or a 305 moved off the hub.
- **Cameras (`rebel_cameras`, 2026-09-27)**: `ros2 launch rebel_cameras cameras.launch.py`
  starts the Gemini 336 (`/camera`, serial CP96563000LY), Gemini 305 (`/wrist_camera`,
  CV27561000NP) and the knife webcam. **2026-10-15:** two 305s, one per knife:
  `/wrist_camera` = left arm, CV27561000GA (name kept for the left hand-eye/tools);
  `/right_wrist_camera` = right arm, CV27561000NP (`config/right_wrist_camera.yaml`, launch
  arg `right_wrist`, USB-reset + 4 s stagger; 15.0/15.1 Hz color/depth on domain 167). Measured together on an isolated domain: all at
  target rate (336 15 Hz, 305 15 Hz, C930e 30 Hz); CPU about 20 % / 16 % / 8 % of one core;
  stamp->receive latency 63 / 36 / 7 ms; ApproximateTimeSynchronizer sets within 21 ms max.
  Findings: (1) the 336's colored point cloud costs about one full core and runs at about
  4 Hz while anything subscribes (1.66 M points at 1080p); the node builds it only on
  demand. (2) The 336 temporal filter halves depth noise (1.46 -> 0.74 mm median);
  RGB color format and the hardware noise filter gave no gain; `uvc_backend:=v4l2` fails
  on both Orbbecs. (3) The 305 (fw 1.0.70, orbbec_camera 2.9.3) hangs on every driver start
  except the first after a USB reconnect; the launch USB-resets it first. (4) The apt
  usb_cam 0.8.1 stamped knife frames 0.3-0.9 s early (tv_usec/1000 bug); fixed by the
  vendored `src/third_party/usb_cam`. No hardware trigger between cameras; the two
  Orbbecs free-run, so their phase offset is arbitrary per start (up to 33 ms at 15 fps).
  Open: the 305's intended use (only a top view so far; no hand-eye TF, so its frames
  are not connected to the robot tree).
- **Camera performance for the capture/detector (2026-09-28)**: the 336 itself holds 15 or 30
  fps; the bottleneck is the colored cloud `/camera/depth_registered/points` (1.7 M points,
  34 MB). While anything subscribes to it (the detector's `rgbd_recorder.py`, or an RViz
  PointCloud2 display added by hand) the driver runs at ~130 % CPU, the cloud arrives at
  ~4 Hz and every /camera topic is ~0.6-0.7 s behind capture (vs ~50 ms without it).
  30 fps does not help (cloud stays ~4 Hz; a Python consumer only keeps up with ~13 pairs/s).
  Measured options: `point_cloud_decimation_filter_factor: 2` -> cloud 9.4 Hz, 85 ms, 4x
  fewer points (changes the detector input); `align_mode: HW` is not supported for
  1080p color + 1280x800 depth. HW D2C probe (15 fps): accepted only with depth <= 848x480
  (any color up to 1920x1080); every 1280x800 / 1280x720 depth pair is rejected. HW
  1920x1080 + 848x480 gave no gain while the cloud is subscribed (driver ~124 % CPU, cloud
  ~1.4 Hz, same ~0.6 s lag; depth +2 mm median vs current, p90 24 mm at edges) because the
  cost is building the 1080p colored cloud, not the alignment. GPU (RTX 5070 Ti, torch
  cu128 installed): depth->xyz+rgb back-projection 9.4 ms vs 100 ms numpy, identical
  results. Verified: the driver cloud equals the aligned depth image
  back-projected with the color K (same 1,710,913 points, 0.000 mm difference), so the
  recorder can build an identical PCD from `/camera/depth/image_raw` and the driver never
  builds the cloud. Prototype timings (scratch, not committed): per-capture process with
  depth path ~0.55 s vs ~0.75 s now; persistent capture node 167 ms trigger->cloud with
  115 ms frame age. Detector code (`~/Downloads/seam_handoff_20260908/scripts`) not changed.
- **Detector recorder speed-up (2026-09-28, other repo, uncommitted)**: in
  `~/Downloads/speed_wt/seam_handoff_20260908` (branch `perf/speed`) `rgbd_recorder.py`
  gained `depth_topic` (builds the PCD from `/camera/depth/image_raw` + color K, numpy or
  torch/CUDA; output equals the driver cloud: same order, <0.4 um, rgb identical) and a
  persistent `--serve` mode; `capture_and_query_depth.py` defaults to `--depth-topic
  /camera/depth/image_raw --recorder-mode serve` (`--recorder-mode once --depth-topic ""`
  restores the old path). Hardware (isolated domain): old per-attempt capture ~1.0-1.2 s;
  serve median ~230-260 ms (min ~150 ms, tail up to ~1.2-1.5 s from Python deserializing
  1080p rgb+depth); manifests pass CQD's loader. Not yet run end-to-end with detection.
  Once adopted, set `enable_colored_point_cloud: false` in scene_camera.yaml.
- Camera calibration: both `calibration_verification.launch.py` and `box_perception.launch.py`
  default to `calibration_name:=rebel_handeye_h_v2` (newest, eye-on-base, base_link ->
  camera_link = -0.0524, -0.3063, 0.4521 m), the same transform as the mock fixture in §6.

- **Parallel left orientation (2026-09-27, opt-in, mock only)**: new planning parameters
  `left_parallel_orientation_enabled` (default `false`), `left_parallel_max_tilt_deg` 45,
  `left_parallel_max_yaw_deg` 30, `left_parallel_step_deg` 5,
  `left_parallel_min_joint_margin_deg` 5, `left_parallel_search_timeout_s` 90. It derives the
  left orientation from the cut basis, minimizing the blade-plane angle to the carton top
  face (`theta_p`, see CONTEXT.md) subject to the penetration gate, collision-aware IK and
  a jump-free collision-checked left chain from every hover-start wrist branch with joint
  margin; fails closed with an active left correction record. Replay carton: tilt -10,
  pitch -5, yaw -10 deg, `theta_p` 11.2 deg (nominal 80, taught 27, old +45 roll 58),
  t_cut/t_cut_handoff/combined plan in mock. `NearestBranchTransitPlanner` now ranks
  goal branches within 2 deg of a URDF bound after the others (after the joint6 rule).
  Evidence `scan_results/parallel_left_20260927/` (offline grid `grid_run`, `refine_run`;
  executor runs `run3`, `run3/summary.txt`, `run3/regression_vs_joint_limits_20260927.txt`).
  Not checked on the robot: blade pose, contact point, cutting.

- **Gripper-mounted tooling collision geometry (2026-09-28, mock only)**: added
  collision (and simple visual) meshes for the ultrasonic knife handpiece
  (`xeg32_knife_handpiece`), its holder (`xeg32_knife_holder`, from
  `JK-Final version.step`) and (briefly) the wrist camera + bracket, all fixed to `igus_tool0`; added to the
  `xeg32_gripper` SRDF group and end effector, with the self-collision matrix
  regenerated (see XEG32_MOVEIT_CHANGES.md). The scoped tool/carton contact
  allowance is unaffected (it only ever applies to `xeg32_tool_tip`). Finding: the
  wrist camera collided with `detected_carton`/`camera_pole` for most cut patterns (it
  protrudes past the blade tip along the knife axis); the operator uninstalled it and
  its link was removed the same day. Without it the regression matches the
  pre-tooling results (all nominal patterns, parallel left t_cut/handoff at theta_p
  11.17 deg; `scan_results/tool_collision_nocam_20260928/`); handpiece and holder
  cause no regressions. Evidence `scan_results/tool_collision_20260928/` (regression
  summary, SRDF regen sampling, render PNGs).

## 2. Verified in mock (evidence)

All under `scan_results/`. Mock/fake-server evidence only.

- `p0p1_regression_20260927/final/` — clean build and tests (`colcon_test_result.txt`:
  146 tests, 0 errors, 0 failures, 15 skipped); `test_rebel_driver` passed 5 of 5
  repeated runs (`test_rebel_driver_5x.log`) and in parallel runs; URDF checks for
  default/mock/gazebo (TCP `0.005937 0.094121 0.130699`, no tool-tip collision, all mesh
  URIs resolve); final H-cut regression `compare_final.txt`; a mock
  `FollowJointTrajectory` dispatch that finished `SUCCEEDED` (`mock_trajectory_check.log`);
  launch smoke tests `smoke_*` (move_group, teleop, motion planner, calibration). The
  `final/` directory was still being written by the final verification pass when this
  handoff was written; re-read it before relying on it.
- `p0p1_regression_20260927/diff_report.txt` and `final/compare_final.txt` — 14 planning
  scenarios (t_cut nominal / left orientation-only / with roll diagnostics, t_cut_handoff
  auto and manual 0.5, h, combined, ompl_pilz, pilz_only, cut-debug left/middle start,
  section diagnostic) match the pre-round `baseline/`: same target poses, stage lists and
  joint6 travel; nominal t_cut 24.41 s. Only `t_cut_handoff` auto differs (handoff
  endpoint 0.72 mm further along, because 0.95 is now probed first). Negative scenarios
  n1/n2 (mismatched correction slot) still fail closed.
- `p0p1_regression_20260927/after/p0_checks.json` (and `final/p0_checks.json`) — read-only
  parameters rejected, NaN/inf rejected, planning changes rejected as busy during a long
  plan, `start_cut_debug_session` refuses a 3600 s old snapshot, the stale override
  blocks execution, `execution_enabled` ends false.
- `p0p1_regression_20260927/moveit_config/` — `a_default` (new limits without rescale:
  t_cut 59.2 s) vs `h_final` (rescaled: 24.41 s, identical to before) shows the rescale
  keeps physical speed; `b_ruckig` (Ruckig: no change to H-cut plans); `srdf_regen`
  (collision-matrix sampling); `d_teleop` (keyboard `Servo started`, increment 0.01
  accepted, 0.05 rejected; gamepad `start_servo succeeded`); `e_motion_planner`,
  `f_calibration`, `g_sim` (launch smoke tests).
- Earlier work (2026-09-26): `hcut_wrist_branch_20260926/` (nearest-branch transit: the
  corrected t_cut plans 5/5, left-to-middle joint6 1.66 rad; old planner failed 2/5),
  `hcut_left_orient_only_20260926/`, `hcut_left_roll_diag_20260926/` (taught left angle
  unreachable on the replay carton, +45 deg roll selected), `cleanup_regression_20260926/`,
  `hcut_path_consistency_20260926/` (nominal t_cut planned and executed on mock hardware,
  RViz video and joint bag).

## 3. Not verified on real hardware

- The whole reworked CRI driver: `Override 100` acceptance, first-STATUS seeding,
  watchdog, stale-STATUS/reconnect ERROR path, keepalive. Only tested against a fake
  CRI server.
- Trajectory tracking with `Override 100` and the new JTC tolerances; the PID gains were
  tuned on 2026-09-09 at an effective override that was probably lower (see §4 step 6).
- The 0.785 rad/s / 5.24 rad/s² limits and rescaled scalings on the arm (only shown to
  produce the same planned timing in mock).
- Any physical cut, the left orientation-only pose, the TCP Z value (URDF comment: held
  pending a stale-model check), blade clearance (`xeg32_tool_tip` has no collision
  geometry), cutting force.
- Hand-eye replay and calibration verification at the new (slower) speeds.

## 4. First real-robot checklist (driver)

Operator present, explicit approval in the conversation before each motion step.

1. E-stop within reach and tested; workspace clear; only one CRI client connected (close
   the igus software's control session and any other driver).
2. Prefer the wired LAN (default `robot_ip` 192.168.3.11; this PC needs an address on
   192.168.3.x). Launch the driver alone and pass the protocol explicitly:
   `ros2 launch igus_rebel rebel.launch.py hardware_protocol:=rebel`
   (Wi-Fi alternative: add `robot_ip:=192.168.50.133`; measured Wi-Fi latency spikes
   up to ~160 ms can trip the 200 ms stale-STATUS stop, so avoid Wi-Fi for motion).
3. In the log confirm: `CRI controller target <ip>:3920` and `Connected to ReBeL at <ip>:3920`;
   `First STATUS: joints [deg] ...` with joint values matching the pendant; the override
   values reported by `Robot velocity override is X %` (and in `First STATUS`) before
   and after `Sent CRI 'Override 100.0' ...` — note the value before, it tells what the
   override was during earlier sessions; `Rebel accepted command: ...` for SetActive,
   Reset, Enable, MotionTypeJoint and Override; finally
   `Robot velocity override is 100.0 %`.
4. **Stop** if Override is rejected (`Rebel did not accept command: Override ...`), if the
   override stays below 100 % (repeated warning), if any command is rejected, or if the
   First STATUS joints disagree with the pendant.
5. `ros2 control list_hardware_components` shows `Igus::Rebel` active; `/joint_states`
   matches the pendant.
6. **Loop-gain risk.** The 2026-09-09 tuning bags (`~/rebel_controller_tuning/`) suggest
   the override was about 37 % while the PID gains were tuned. With `Override 100` the
   effective gain may be about 2.5x higher. First motion: one joint, 5-10 degrees, at
   velocity/acceleration scaling 0.05 (for example the MoveIt RViz sliders), watching for
   overshoot or oscillation. Stop and reduce the P gains in `controller.yaml` if it
   overshoots.
7. Ctrl-C the driver with the arm still and confirm the arm stays put and the log shows
   the jog stopping (`Hardware deactivated: jog set to zero` and/or
   `Stopped to send ALIVEJOG`).
8. Optional, arm still and E-stop ready: pull the Ethernet cable and confirm
   `No valid STATUS from ReBeL for ... ms: read() returns ERROR` and that the arm does not
   move. After plugging the cable back in, motion must not resume on its own: restart the
   driver (ros2_control stops the component after the ERROR).
9. Only after the above: MoveIt, then (separately approved) H-cut planning with
   `execution_enabled=false`, and inspection in RViz.

### First real-robot driver check (2026-09-27, LAN, no motion)

Driver-only run on the real controller (iRC V980-15-000-2, "igus-REBEL/REBEL-6DOF-03",
gripper config `knivetool1_clear.xml`): connected to 192.168.3.11:3920 (LAN ping 0.09 ms
avg); SetActive/Reset/Enable/MotionTypeJoint/Override 100.0 all accepted; override was
already 100 % (so the Sep 9 tracking ratio is not explained by override); all six axes
enabled; `/joint_states` matched the controller's first STATUS exactly (velocities 0);
~15 min idle with no stale-STATUS/read() errors; Ctrl-C deactivated with zero jog and
exited cleanly. Follow-ups: the controller reports `LowVoltErr=DIO (0x04)` (digital-I/O
supply low, check the 24 V DIO/gripper supply); V15 CYCLESTAT sends decimals (parser
fixed); Stop() now logs Disable/Quit. No motion commanded yet.

### First real-robot motion tests (2026-09-27, LAN, operator at the E-stop)

- `tools/single_joint_test.py`: every joint moved +5 deg over 6 s and back from home;
  all goals succeeded with +-0.02 deg final error, smooth, no tolerance/joint errors.
- Joint3 driven with the MoveIt joint slider toward 145 deg: the controller stopped it
  at 140 deg ("Joint limit max exceeded: A3 requested 140.0 allowed 140.0") and the JTC
  aborted the goal on goal_time (fail-safe worked). At 140 deg the link2 to motor4 gap
  is about 1.5 cm, so that pair cannot touch within the controller range; it stays
  collision-checked.
- Controller limits (CRI `CONFIG GetKinematicLimits`, `tools/cri_query_limits.py`):
  A1 +-179, A2 -80..140, A3 -80..140, A4 +-179, A5 +-95, A6 +-179 deg. The URDF had
  A2 lower -85 and A3 upper 150; all URDF limits are now 1 deg inside the controller
  limits (the controller also rejects a target exactly at its limit).
- Mock regression with the corrected limits (`scan_results/joint_limits_20260927/`):
  nominal t_cut, t_cut_handoff, h, combined, Pilz and cut-debug starts are unchanged.
  The taught-angle left correction (orient-only record) is now INFEASIBLE on the replay
  carton: the old passing +45 deg roll needed joint3 = 139..141 deg, beyond the real
  controller limit, so it could never have run on the robot. The left cut must be
  re-decided (see open questions). `approach_joint_degrees` joint5 94.37 -> 94.0.

### Left cut hand-over to the side-camera program (2026-09-28)

`tools/mock_hcut_demo.sh left_start` (and the same `start_cut_debug_session` +
`execute_planned_h_cut` sequence on the robot, with `cut_debug_cut left`, both execution
gates, optionally `left_parallel_orientation_enabled true`) moves only to the FIRST left
cut point: approach outside the left cut, 1 s dwell, lateral entry to the cut start with
the blade at cut depth; no cut stroke is planned. The operator confirmed this is the
correct stop point for handing over to the side-camera (side_tape) program's StartCut;
the script prints the left cut length (|back_middle_left - front_middle_left|, 55.7 mm
on the replay carton). Mock-verified (`scan_results/mock_demo_20260928_140620/`).

### First real left-cut approach (dry run, 2026-09-29)

Real robot, fresh snapshot, `left_start` (staged cut-debug start, parallel left pose
theta_p 5 deg) executed with the cut start temporarily raised to +10 mm
(`cut_clearance_m` 0.010, `hover_clearance_m` 0.03; both restored afterwards). All
three segments reached their goals without joint/tolerance errors, and the operator
confirmed the blade stopped ~10 mm above the left cut start at the right angle; the
side_tape knife camera locked onto the tape edge (its e_lat/e_yaw are uncalibrated
until its Jacobian calibration is run). The moves overshot at the end of fast
transits, so the free-space transit was slowed to `transit_velocity_scaling` 0.20
(~9 deg/s) and `transit_acceleration_scaling` 0.10 (0.52 rad/s^2); if overshoot
remains at this speed, review the JTC gains in `igus_rebel/config/controller.yaml`.

## 5. Open questions

- **Parallel left pose on the robot**: with the parallel mode the replay left cut runs at
  joint3 up to 133.8 deg and joint5 down to -87.7 deg (5-6 deg inside the URDF bounds) and
  the left-to-middle transit turns joint6 by 2.97 rad (guard pi). Blade model confirmed by
  the operator on 2026-09-28 (photo + answers): the tool is an ULTRASONIC knife whose
  handpiece is clamped upright in the XEG-32; the short blade's pointed tip is at the TCP
  pointing along tool +Z (up at home), its flat faces are normal to tool X, and the
  sharpened edge is the ANGLED end running from the tip toward tool -Y (toward the robot
  centre at home). The planner pushes along tool Z (tip first) and travels along tool
  -Y, so the sharp edge leads; theta_p = acos(|tool X . n|) measures the blade faces.
  As of 2026-09-28 the ultrasonic handpiece and its holder are in the collision model
  (`xeg32_knife_handpiece`, `xeg32_knife_holder`; see XEG32_MOVEIT_CHANGES.md); the
  wrist camera is uninstalled until the holder redesign. The Logitech
  knife webcam below the gripper is still not modeled (operator). Before any physical
  use: check in RViz, then a supervised dry approach without
  contact, then the blade/tape contact point. `left_parallel_min_joint_margin_deg` 8 gives
  `theta_p` 20.6 deg with 8.8 deg margin but the search then takes about 220 s (raise
  `left_parallel_search_timeout_s`). Parallel left mode was re-verified with the handpiece/holder geometry: t_cut and
  t_cut_handoff plan (28.1 s / 27.4 s, theta_p 11.17 deg).

- **Wrist camera for the redesigned holder (was: camera collision blocked most H-cut
  plans, 2026-09-28)**: resolved for now by uninstalling the camera. When the combined
  knife/camera holder is redesigned, keep the camera behind the blade tip along the
  knife axis, add its collision geometry from CAD and re-run the regression. History: adding
  `xeg32_wrist_camera` collision geometry (a conservative estimate from photos, no CAD)
  made the recorded replay carton's `t_cut`, `t_cut_handoff`, `h`, `combined` and
  cut-debug-left-start plans fail closed: the camera collides with `detected_carton`
  (and, for `h`/`combined`, also `camera_pole`) at the approach/cut poses, given the
  10 mm hover / 25 mm lateral-standoff clearances and the small (~102x111x200 mm)
  carton. Confirmed via a runtime AllowedCollisionMatrix override that
  `xeg32_knife_handpiece`/`xeg32_knife_holder` cause no regressions and that this is
  specifically the wrist camera, and that shrinking the camera box (from an initial
  90x100x145 mm down to the committed 70x70x70 mm body + 30x30x65 mm bracket) does not
  remove the conflict. Full regression table in
  `scan_results/tool_collision_20260928/summary.json` and the XEG32_MOVEIT_CHANGES.md
  finding. Open: either the real camera mount has more clearance than this estimate
  (needs a real measurement/CAD, not photos), or the hover/lateral clearances need to
  open up, or the camera needs to be relocated, before H-cut can plan normally with the
  wrist camera modeled. Do not loosen this collision check to make plans pass without
  resolving which of those is true.

- ~~ArUco marker size~~ resolved: designed 60 mm, prints at 59 mm; `marker_size_m: 0.059`
  (measured print) is correct. Re-measure after any reprint.
- **SRDF adjacency deviation**: `link1-link2`, `link2-link3` and `link4-link5` are kept
  disabled as `Adjacent` although a fixed motor link sits between them; justified in the
  SRDF comment (primitives overlap in most states) but not a strict Setup Assistant
  result. Review, ideally with finer collision geometry.
- **TRAC-IK** (optional): no Humble apt binary exists, so it would need a source build,
  then the commented block in `kinematics.yaml` and a mock regression. Not needed now:
  KDL plus NearestBranchTransitPlanner plans the corrected t_cut 5/5. `ros-humble-pick-ik`
  is available as a binary but deprecated by PickNik.
- **Deferred driver rework**: CPR Position Interface and lifecycle
  (`on_configure`/`on_activate`) restructuring wait until the operator can test on the
  robot.
- **Left cut on near cartons**: when the carton is about 10 cm closer to the base than
  the teaching carton, the taught left angle is unreachable (joint3 limit) and the search
  selects a 45 degree roll. Physically acceptable? Operator decision so far: keep
  nearest-feasible roll.
- Left pose on the current TCP: the operator prefers deriving it from the old teaching
  (orientation-only) over a physical re-teach; its blade pose has not been checked on the
  robot.
- `t_cut` (target) vs `t_cut_handoff` (fallback) for production: `t_cut` is the target.

## 6. How to run in mock

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=165 ROS_LOCALHOST_ONLY=1        # same in every terminal
ros2 launch igus_rebel rebel.launch.py hardware_protocol:=mock_hardware
# camera TF for the required camera_pole (mock only; not a substitute for live calibration)
ros2 run tf2_ros static_transform_publisher --x -0.052362891163214 --y -0.306337290082351 --z 0.452079756273593 --qx 0.022773271385773 --qy 0.373836805030297 --qz -0.079141815126831 --qw 0.923831150380609 --frame-id base_link --child-frame-id camera_link
ros2 run tf2_ros static_transform_publisher --x 0 --y 0 --z 0 --qx -0.5 --qy 0.5 --qz -0.5 --qw 0.5 --frame-id camera_link --child-frame-id camera_color_optical_frame
ros2 launch igus_rebel_moveit_config move_group.launch.py \
  hardware_protocol:=mock_hardware use_gui:=true run_teleop:=false run_box_h_cut_executor:=true
ros2 control list_hardware_components   # must show mock_components/GenericSystem
ros2 param set /box_h_cut_executor external_snapshot_file /ABS/PATH/fresh_replay.json
ros2 service call /box_h_cut_executor/plan_h_cut std_srvs/srv/Trigger '{}'
```

For a historical replay, copy the snapshot (for example
`scan_results/hcut_path_consistency_20260926/source_snapshot.json`) with only
`acquisition_stamp_ns` refreshed to `time.time_ns()`; keep the source and provenance.
Never use a re-stamped snapshot to justify physical motion. `scan_results/p0p1_regression_20260927/launch.sh`
and `stop.sh` are a scripted version (domain 181). Mock execute: set
`execution_enabled true`, call `execute_planned_h_cut`, set it back to `false`; the
response means dispatch accepted, so also check `H-cut trajectory execution completed`.
Stopping `move_group` with Ctrl-C may print a segfault (known upstream MoveIt Humble
shutdown bug).

## 7. History

- 2026-09-05 .. 09-12: XEG-32 model, perception, plan-only H-cut executor, workspace and
  tilt scans (see `XEG32_MOVEIT_CHANGES.md`).
- 2026-09-09: controller PID tuning on the real arm (`~/rebel_controller_tuning/`).
- 2026-09-14 .. 09-16: staged cut-debug teaching sessions (records in
  `/home/farhan/cut_debug_corrections/`).
- 2026-09-24: TCP touch-corrected to `0.005937 0.094121 0.130699` (operator confirmed).
- 2026-09-26: wrist guard, transit MultiPlanner, `NearestBranchTransitPlanner`
  wrist-branch fix, left orientation-only record, transit scaling 0.15 approved, repo
  cleanup; commits `960db59`, `2eb8bd0`.
- 2026-09-27: P0/P1/P2 hardening round (§1), paused once for a PC restart and then
  completed; limits 0.785/5.24 with rescaled scalings, `Override 100`, SRDF regenerated;
  docs re-verified. Not committed.
- 2026-09-28: mock-only H-cut collision regression after removing the gripper-mounted
  `xeg32_wrist_camera` collision link; 19 isolated domain-206 scenarios are in
  `scan_results/tool_collision_nocam_20260928/summary.txt` with per-scenario
  executor/move_group logs. The knife handpiece/holder links remained loaded.
  Nominal T/H/combined and alternate-planner plans recover the earlier
  joint-limits-baseline metrics; left-parallel T-cut and handoff plan with
  theta_p 11.17 deg and max free-space joint6 travel 2.9695 rad. The five
  correction/left-roll failures remain; the negative diagnostic service still
  reports mismatched correction slots. This is planning evidence only: no
  trajectory was executed and no physical robot was contacted.

## 2026-10-20 Mirrored knife holder for the RIGHT arm (lead + builders + both advisors; CAD + mock only, nothing printed, real robot untouched)
- Part: `cad/mirror_holder_v1/` (README = print/assembly/operator checks; print package `final/knife_tool_C_R_print_v1_2026-10-20.zip`). Pure mirror of the 7 v4 parts about the flange axis plane + 3 deliberate changes: knife light/button windows re-cut at the knife positions, robot-side bore/recess made FULL ROUND (v4's is D-shaped; the mirror would put the D on the wrong side of the robot flange), debossed R + clocking arrow. Same checks as v4 (interference pairs, 37/37 fasteners, identical supports). Print the 5 non-Yahboom parts with the v4 slicer profile (not recorded anywhere).
- Mock (`scan_results/mirror_holder_20261020/README.md`): REAL right model `tool_variant knife_c_mirror` planned by the UNCHANGED executor with rotate_180 + `left_cut_direction reverse` + `left_reverse_frame about_edge` + `middle_cut_tilt_deg +15` (+ margin 0.005). Combined two-arm window 39/60 cells (0920 -5..+12.5, 0749 -5..+12.5, 165734 -15..+12.5, 195708 -7.5..+17.5) = cell by cell the earlier mirrored study; plans = study approximation to 0.04 mm; strict check 0 collisions, >= 161 mm arm-to-arm; current holder 8 cells, 2 strict fails. New right base (05:31) changes nothing for the mirror.
- Model patch NOT applied: `scan_results/mirror_holder_20261020/model/knife_c_mirror.patch` (defaults byte-identical). Deploy wiring (dual_table/move_group launch right_tool_variant, right planner tool_variant + mirrored overrides `data/arm_right_executor_overrides_native.yaml`, keep operator's left_cut_inward_m 0.001) is a mount-time step.
- Operator open: blade single-bevel? (edge to tool0 +y, prefer turning only the blade in its seat); robot flange spigot flat/key?; Gemini mounts upright, redo right hand-eye; after mounting FIRST right TCP pivot calibration, then re-check the 2026-10-20 right-base correction (made with the current holder + left TCP).
- Incident: another session's mock stack shared domain 231 05:10-05:16; affected data discarded and re-run. Mock domains below 231 also work; 214 is taken by the other session.

## 2026-10-21 Dual-cut operator web UI `src/dual_cut_ui` (lead + builder, advisor-astra reviewed; MOCK ONLY, real cell untouched)
- New ament_python package (calibration-UI style, rclpy + Tornado, 127.0.0.1 only, per-run token URL). Built ONLY into `build_ui/` + `install_ui/` (main build/install untouched; no other package edited; nothing committed). Real cell: `source install/setup.bash && source install_ui/setup.bash && ros2 launch dual_cut_ui dual_cut_ui.launch.py` in the robot's ROS environment, open the printed URL; `&view=present` = read-only projector view. README in the package.
- One page: cameras (lazy-subscribed CompressedImage topics, downscaled JPEG polling), one-click **Detect & plan** (runs `capture_and_query_depth.py --autolabel-v2 --allow-needs-review --allow-cut-blocked ...` as a subprocess, then `/dual_cut_coordinator/plan`), result KPIs + carton top view + detection overlay, operator **Enable execution** switch (sets execution_enabled + execute_phase_a/b_enabled true; auto-false on Software stop, run end, UI start/stop), **Cut** = hold-to-confirm 1.5 s + server re-checks (operator, PLANNED, plan_seq, snapshot age, controllers/hardware active, gates read back) then `~/execute`; post-dispatch guard trips Software stop if plan_seq changes. **Software stop** (any tab, never blocked by dialogs): coordinator `~/stop` + direct cancel-all on both trajectory controllers (+0.5/+1.5 s) + gates false + kill detector. Placement check (check_placement.py logic) is info only (operator decision). Hardware recovery is NOT in the UI.
- Tests: 325 pytest (whitelist, operator lock, execute checks, stop, races, jobs, cameras, report parsing, placement vs the real script, frontend smoke). Mock + Orca browser e2e on domain 173: `scan_results/dual_cut_ui_20261021/README.md` (screens/, mock/start_mock.sh). NOT yet run against the real cameras, the real detector or the real cell.
- Open: (1) coordinator `~/execute` takes no plan_seq -> UI guard narrows but cannot close a replan-under-confirmation race; a coordinator change needs operator approval. (2) UI does not explain a Cut that the coordinator barrier refused (state just returns to PLANNED; barrier_message is in the status) and still offers Cut on an already-executed plan (barrier refuses it). (3) Real-camera CPU unmeasured (mock: ~8-9 % of a core per viewing page at 10 Hz x 6). (4) Mock ROS domains 241-249 do not work (Fast DDS > 232 "port number too high").
- 2026-10-21 03:05 **Real scene camera + mock arms** (operator request; real stack live on domain 12 untouched): new UI params `camera_domain_id` / `detect_domain_id` (second rclpy context, camera subscriptions only; detector subprocess gets ROS_DOMAIN_ID). On this machine cameras = domain 11, dual stack = domain 12 -> real-cell launch needs `camera_domain_id:=11` (ROS_LOCALHOST_ONLY mix 0/1 still to verify on the real launch). Mock arms domain 173 + UI reading the REAL scene camera from domain 11: live view OK; REAL detector run from the UI (output to scan_results/dual_cut_ui_20261021/real_cam -> external drive, never the real snapshot): capture + SAM3 worked, scene REJECTED (`no_top_face`: carton flaps open), UI showed the rejection and skipped Plan. Real detect -> plan -> mock cut still to do with a closed taped carton. Camera container CPU 40.7 % viewing vs 39.5 % not; UI 8.2 % viewing the real 1080p/15 Hz scene, 1.6 % idle. Rejected-scene overlay is not shown in the UI yet (only `_reject.json` is written).
- 2026-10-21 09:25 **Real camera + new detector -> plan -> mock cut: full chain OK.** (1) The cameras were relaunched with ROS_LOCALHOST_ONLY=0; a fresh participant with 1 receives nothing from them (probe: 0 vs 119 camera_info msgs), so the detector timed out. New UI launch arg `camera_localhost_only` (-1 inherit / 0 / 1) sets ROS_LOCALHOST_ONLY for the camera context and the detector subprocess only (the UI node stays on its own setting). (2) The default command (seam_handoff `capture_and_query_depth.py`, rgbd_captures master fb2e3d8, Oct 12) rejects the taped curved carton (`no_top_face`, plane inliers 0.4-0.7); the new `box_seam_detection` CLI `box_seam_detect` (worktree `~/orca/workspaces/igus_rebel_ros2/box-seam-detection`, 0a4a319, other session's work, used read-only) accepts it (plane RMS 2.6 mm, seam yaw -90.3 deg). Test wrapper + command: `scan_results/dual_cut_ui_20261021/mock/detect_bsd.sh`, `detect_bsd.cmd`, restart script `start_ui_realcam.sh` (flags: --scene-config dual_arm_v1 --driver-extrinsic tf --capture-staging-dir off). From the UI: detect + plan OK (makespan 94 s est.), enable (confirm) + hold-to-cut on MOCK arms: A 42.4 s parallel, B 52.5 s serial, gates closed automatically; real seam_3d_base_link.json untouched. Screens 34-37. Also fixed: '-0' in top-cut ranges; static JS/CSS now revalidated + versioned (a rebuilt UI was served from the browser cache). 366 pytest. Open: switch the UI's DEFAULT detect command to box_seam_detect once that package is merged/installed (operator decision).
- 2026-10-22 top-down view (operator: the offset right-arm line looked like an unconnected cut): both arms' top cuts are now drawn ON the seam, the overlap striped blue/orange with its own legend line ('Both arms (overlap) a to b mm'). 367 pytest; screens/38_topdown_joined.png. A UI started before this needs a restart to show it.
- 2026-10-22 logos in the top bar (operator request): Hucenrotia Lab (`static/lab_logo.png`, downscaled from presentations/*/tpl/lab_logo.png) + Compal (`static/compal_logo.svg`, official header SVG from compal.com, no scripts) on a white plate left of the title, both views. 368 pytest; screens/39_logos*.png.
- 2026-10-22 camera on/off (operator request, replaces the knife removal): 'Cameras on/off' menu in the camera header, a checkbox per camera, remembered per browser (localStorage); usable by viewers and in the presenter view (view-only). Knife is back in the list but OFF by default (new launch arg `cameras_off`, default knife, `none` = all on). An off camera is never fetched, so the server drops its subscription after 10 s (verified: right_gripper subscribed=False). 374 pytest; Orca e2e with real clicks + reload; screens/41_cam_menu.png.
- 2026-10-22 **buttons now run the operator's verified real-cell commands** (builder implemented, lead reviewed + e2e): Detect = DetectBox goal `/box_seam_detector/detect_box {dry_run: false}` (new default `detect_mode:=action`; feedback in the job log; Cancel detect / Software stop cancel the goal; `detect_mode:=command` keeps the old subprocess). Plan = `param set schedule_mode sequence` (launch arg `schedule_mode`, default sequence, empty = leave) then `~/plan`. Enable = `execution_enabled` + `execute_phase_a_enabled` true only; every OFF path still writes all three false; Cut is blocked for a non-sequence (or fallen-back) plan while phase B is off. The UI must be started with `box-seam-detection/install/local_setup.bash` sourced (DetectBox type). Mock e2e domain 173 with `scripts/mock_detect_action_server.py`: action detect -> sequence plan (75.5 s) -> enable (read-back: exec true, A true, B false) -> cut 76.2 s -> all three false. 432 pytest; screens/42_action_sequence_done.png; restart script mock/start_ui_action.sh.

## 2026-10-21 Side-cut knife-camera probe `src/side_cut_vision`: Stage A, MEASURE ONLY (lead + builder; mock only, real cell untouched)
- Plan, decisions and spec: `scan_results/side_cut_camera_align_20261021/` (`PLAN.md`, `STAGE_A_SPEC.md`).
  - Operator chose measure only first, with the detection shown in the cut video. Corrections (Stage B: survey plus a cut-local executor offset) need a new go after real data.
- The "knife camera" is the Gemini 305 on each knife holder (RGB-D). S0 on the 10-20 clips: during the left side cut it looks DOWN at the top face near the edge. The detector therefore measures:
  - the top plane, giving height;
  - the edge depth step, giving depth and yaw;
  - the flap-gap seam under the clear tape, giving along;
  - the knife tip vs the seam crossing.
  - Output is Δ = measured − snapshot in the cut basis, with +across = outward (the OPPOSITE sign of the executor's left `cutDebugBasis` across).
- Package (ament_python), built ONLY into `build_vision/` + `install_vision/` (needs `install` as an underlay):
  - the library, plus `side_cut_probe` (passive: subscribes only; publishes `/side_cut_vision/<arm>/overlay/compressed` + `/measurement` JSON);
  - a LOOK record per still period at a side-cut dwell (color, depth, TF, snapshot, calib, measurement), written into the open cut_recorder clip folder;
  - 82 pytest.
- `tools/cut_recorder`: `--camera-domain N` (camera specs read in a second context) plus default `left_vision`/`right_vision` overlay specs; 37 tests. The running recorder (domain 12) was NOT restarted.
  - Today the cameras run on domain 11, so the domain-12 recorder records nothing: no clips since 10-20.
- Mock e2e domain 203 (Fast DDS refuses domains > 232; 250 tested). Evidence in `scan_results/side_cut_camera_align_20261021/mock/`:
  - the LOOK record recovered the hidden offset (8, −6, 3 mm, 2°) as (8.29, −5.88, 3.00, 1.83°);
  - `left_vision.mp4` is in time with `wrist.mp4`;
  - probe CPU ~30–40 % of a core while live, ~15 % idle.
- 2026-11-15 side-view path (built into the main `install/` 11:15 with the side-first + fold-guard changes; the probe must be restarted to use it). At the left single-arm approach stop (10:08 real LOOK `~/left_arm_single_probe/side_cut_vision_20261115/side_cut_vision/left_01_100822`) the 305 looks straight at the side face, so the top-plane chain failed.
  - New `side_cut_vision/sideview.py` is a fallback when the top chain fails: face plane, top edge as the face-plane boundary, vertical corner, plus `tip_vs_carton` (standoff / below edge / from corner, measured vs model).
  - Replay of the real frame: ok; across +0.5, normal +3.7, yaw +3.2 deg, along +10.9 mm (corner); tip standoff 12.7 mm (model 8.5), below edge 12.7 (7.5).
  - The edge is the lower border of the exposed flap-end corrugation, so normal may be biased by a few mm. There is no ruler truth yet.
  - New opt-in probe flag `--save-live-frames-s N` saves RGB-D records while live. pytest 118 pass.
  - Evidence: `scan_results/side_cut_camera_align_20261021/sideview_20261115/`.
  - Deploy = `colcon build --packages-select side_cut_vision` + probe restart (operator approval; the operator's probe on domain 15 was running).
  - Distortion: side_cut_vision always used all 8 coefficients (no truncation; not a cause of the 10:08 failure). `CameraModel.project` now NaNs points beyond the rational-model fold (r ~ 1.41), so far points can't wrap into the image. pytest 120.
  - 2026-11-15 later, ruler truth at the 10:50 hold (blade 16.5 below top, standoff 18.5-21.5; plan 7.5/8.5):
    - Side chain now runs first at view angle >= 80 deg (`sv_side_first_view_angle_deg`): hold frames 149/149 ok (was ~30 %), along 133/149.
    - The tip crosshair (URDF TCP via hand-eye) is ~40 px / 9 mm off the visible blade apex (908, 410). The camera-frame apex at depth ~130 mm reproduces both ruler values, so the TCP point is the error, not the carton measurement.
    - Proposed: blade-apex tip in the probe; TCP re-calibration (robot motion, operator) for the cut itself.
  - 2026-11-15 ~11:40, real-blade tip (built into install): `--left-blade-tip scan_results/side_cut_camera_align_20261021/blade_tip_20261115/left_blade_tip.yaml`.
    - Calibration: apex px (904.4, 411.1), sd 1.5 px; depth 127.2 mm, solved from the ruler standoff 20 mm (18.5/21.5 give 128.9/125.6). Blade check ok on 317/317 hold frames.
    - OPEN: height does not validate. At standoff 20 the visible apex is level with the face top boundary (about 4 mm below the top surface); the ruler says about 16.5 below the top. My earlier "12-13.6 mm matches the ruler" came from a bad plane fit (tilted 11 deg) and is withdrawn.
    - Needs a ruler reading at the visible blade apex (height below the top surface + gap to the face).
  - 11:48 contact check: the ruler blade calib is wrong (standoff 8 while touching). Re-calibrated from contact: `blade_tip_contact_20261115/left_blade_tip.yaml` (depth 135.6 mm, about the TCP depth). It gives contact standoff 0.2 and, at 10:50, standoff 12.2 / about 8 below the top, against the ruler's 20 / 16.5 (ruler suspect). The edge is biased about 3.5 mm into the face at contact (dent, occlusion).
  - 12:00 cross-check: the probe at the approach (standoff 11.6, 4.6 below the face edge) predicts the operator's real corrective move (12.8 toward, 7.2 up, via FK) to within 1.2 / 0.3 mm.
  - 12:05 operator: the correction/contact pose was deliberately deeper (the cut needs contact). So the 10:50 'ruler truth' was the wanted cut position, not a plan error, and is not a probe conflict. Probe plan error at the approach: about 3 mm further out, about 1 mm lower, corner -4 mm.
  - Missing probe topics on domain 15: the domain-15 `ros2` daemon (started 09:45) has ROS_LOCALHOST_ONLY=1 while the probe runs with 0; check with `ros2 topic list --no-daemon`.
  - 2026-11-16/17 stability + speed (worktree `side-cut-stability`, NOT committed; built into the main `install/`, operator OK 11-17):
    - Side view: ramp refinement, vertical corner and tape-seam search are all opt-in, OFF by default (`sv_ramp_enabled`, `sv_corner_enabled`, `sv_seam_enabled`; replay `--sv-ramp/--sv-corner/--sv-seam`). `height_reference: face_edge` is in every side-view JSON and jsonl line. Exact speedups (batched scanlines, blocked RANSAC scoring): 74 -> 37 ms per frame, tip numbers bit-identical on 104 real frames.
    - Probe defaults: `live_rate_hz` 10 (was 3), new `overlay_rate_hz` 5 (JSON every frame, JPEG at most 5 Hz).
    - `rebel_cameras`: the wrist 305 drivers get `config/fastdds_large_images.xml` (64 MB SHM + UDPv4; launch arg `wrist_shm`, default true; scene camera unchanged). Bench: default DDS delivered ~4/15 colour fps -> probe 0.4 Hz; with it 15/15 -> 11.4 Hz. NOT yet verified on the real cell (takes effect at the next camera launch); if wrist topics misbehave, relaunch with `wrist_shm:=false`.
    - `probe_shift.py` (scan_results, git-ignored) refuses unless >= 5 clean blade_calib side-view frames of one snapshot, sd <= 0.3 mm, no frame > 2 mm off, FK still. Backup of the old one next to it.
    - Evidence: `scan_results/side_cut_camera_align_20261021/sideview_20261115/NOTES.md`, `perf_20261116/`. Dual Arm thread told about the field/rate changes. Still prep-only: yaw end-out (4) and right blade-tip calibration (6).
    - 2026-11-19 (main install, operator asked): `box_seam_detection.launch.py` also starts the side-cut probe (`run_side_cut_probe` true; `robot_domain_id` auto = 12 from a domain-11 shell | same | N); probe `left_blade_tip` defaults to the contact calibration (also for the dual stack's own probe include); single-instance guard (a second probe in the same robot domain exits); `probe_setup:=left_single` (arms left, always live, base_link, no prefix, out ~/left_arm_single_probe) for the single-arm air pass. Isolated checks 188/189 OK. Real cell not yet run.
    - 2026-11-17..19, built into the main `install/` 2026-11-19 (operator OK; non-symlink, as before; backup in the session scratchpad `main_backup_20261119`; takes effect at the next probe start; Dual Arm thread told): compressed colour/depth topic support (launch args `color_topic`/`depth_topic`, default raw; identical numbers on 779 frames); exact face-plane speedup (identical); face-plane warm start from the previous frame (operator's call, default on in the live probe; 0 ok/reason changes, <= 0.62 mm height diff on 771 frames; JSON `face.plane_start`). measure() ~25 -> ~17 ms. Evidence `perf_20261116/fastplane_20261118/RESULTS.md`. pytest 153 in main.
- Real-cell use: see `src/side_cut_vision/README.md`. Cameras must run with `wrist:=true right_wrist:=true` (currently false).
- Open items:
  - the ROS_LOCALHOST_ONLY 0/1 mix (probe vs cameras) is unverified;
  - right calib = a seed from the left (flagged uncalibrated); a right hand-eye is needed after the mirrored-holder decision;
  - left hand-eye LOO is 5.2 mm rms, so the acceptance test is the S4 feeler gap/height check at the approach vs the camera Δ (≤ 2 mm on ≥ 3 placements per arm);
  - no real depth from the 305 has been seen yet.
- 2026-10-21 later: **probe and recorder camera domain integrated into `dual_cut_system.launch.py`.**
  - New args: `run_side_cut_probe` (auto = rebel only, true = also mock) and `camera_domain_id` (auto = 11 with rebel, the stack's domain in mock; or `same` / a number ≤ 232).
  - The recorder gets `--camera-domain`, and its default cameras now include `left_vision,right_vision`.
  - The probe starts at `coordinator_delay`. If `side_cut_vision` is not found, it is skipped with a log line.
  - 4 new launch tests (10 pass). Mock check on domain 203: the dual launch started `/side_cut_probe` next to the coordinator.
  - The installed launch file is a SYMLINK to src, so the NEXT real-stack start uses it (the running stack is unaffected). The recorder will then read the cameras from domain 11.
  - 2026-10-22: no probe data from the 29 dual runs 05:48-13:41 (launch logged "side_cut_vision not found"; wrist videos were recorded fine). Then, with operator approval and the dual stack down, `side_cut_vision` was built into the main `install/` (`colcon build --symlink-install --packages-select side_cut_vision`), so `source install/setup.bash` alone is now enough. `install_vision/` is redundant. Backup of the previous launch file: `/tmp/dual_cut_system.launch.py.before_probe`.
  - 2026-10-22 video audit of those 29 runs: `scan_results/side_cut_camera_align_20261021/video_audit_20261022/` (`harvest/` = mock re-plan + mock execute per run on domain 203, giving tool-tip/joint timelines; `analysis/REPORT.md` + `out/per_run.csv` = blade-vs-edge from color video, re-run with `nice -n 19 python3 analysis/tools/run_all.py`).
    - Observed blade tip pixel: L (908,420), R (905,387). The hand-eye+TCP prediction for the left is 38 px (about 8 mm) off along height.
    - At touch the blade is about 3 mm (L) / 4.4 mm (R) closer to the top edge than planned. Mid-cut heights are invalid: the detector locks onto the cut slit.
    - Open: ruler ground truth for the cut height on cut cartons.

## 2026-10-22 Planner fixes from today's 42 detections (lead + 4 builders; MOCK ONLY, NOT in the main install yet, real cell untouched)
Baseline `scan_results/today_plans_20261022/`: 25/42 planned (sequence). Fixes (uncommitted, built only into the overlay `install_ovl_combo`):
- A executor `snapshot_top_face.hpp`: with a top-split marker the 2 side midpoints of the extended right end are face-checked at their PRE-extension position (canonical midpoint only, fail closed). Fixes the 5 "outside the detected carton top face" refusals at 15 mm extension.
- B table in each per-arm scene (`dual_cut_bringup/scripts/table_collision.py`, launch args `table_in_arm_scene` (true), `table_padding_m` (0.010), base_link ACM-exempt only); executor probe scenes copy move_group's world objects + their ACM entries (`probe_scene_include_world_objects`, fail closed); coordinator world check gate `table_min_clearance_m` 0.010 (exact FCL distance, non-exempt links). Without the margin 6 new plans passed 0.4-3 mm from the table; 5 mm left 4 at 5.4-6.9 mm; 10 mm keeps all at >= 10.5 mm (`scan_results/table_margin_20261022/`).
- C coordinator `plan_fallback_chain` [sequence, sequence_left_top_first, phases_top_first, phases_side_first], `plan_fallback_budget_s` 150; only order-fixable refusals retry. Execute gate on the snapshot's `cut_permission`: blocked -> refused unless `allow_blocked_detection` (runtime, UI switch, auto-off). `honor_detection_override` false because the UI's detect command always passes --allow-cut-blocked (`scan_results/order_fallback_20261022/`).
- D UI (`dual_cut_ui`, info-only): left-face reach pre-check with move hints (flags exactly t090925/t093229 of today's 42), soft right-holder/table note, placement region updated to today's planned region (old 10-18 window kept as legacy), allow_blocked_detection switch (`scan_results/placement_precheck_20261022/`).
- Combined mock result (no margin): 40/42 (`scan_results/combined_fixes_20261022/`); the 2 left are the left-face reach placements. Final 10 mm pass: `scan_results/final_planner_fixes_20261022/`.
- 2026-10-24 08:29 INSTALLED with operator approval (dual stack confirmed down): main install `colcon build --symlink-install --packages-select igus_rebel_moveit_config dual_cut_bringup dual_cut_coordinator`, UI into `install_ui`; backups `~/igus_backups/main_install_before_planner_fixes_20261024/` (SHA256SUMS) + `install_ui_before_planner_fixes_20261024/`. Tests from the main build: 11/11 + 9/9 gtest suites, 139 + 487 pytest. Mock smoke from the main install (domain 209, `scan_results/main_install_smoke_20261024/`): t054601, t075123, t090346 plan. Report: `scan_results/final_planner_fixes_20261022/report/planner_fixes_report.html`.
- 2026-10-24 fallback planning speed-up (builder; INSTALLED in the main install 2026-10-24 09:59 with operator approval, see below): executor `top_cut_fraction_descent_stop_on_fraction_independent_failure` (default true, `top_cut_descent.hpp`): middle_only (left, not reversed) skips the 5 % steps after an approach/align/wrist-gate failure of the seam-start transit and tries the minimum fraction once; coordinator `plan_retry_breadth_first` (true) + `plan_inplace_retry_labels` ([right job 2 (right face)]): every chain entry once, then random-looking refusals round robin. Mock domain 209 (`scan_results/fallback_speed_20261024/`): the 6 fallback detections plan in 14.6-23.8 s (mean 18.8 s, n=21) vs 45.6 s same-session baseline (historic 40-143 s); 20/21 planned cells unchanged (variant, makespan +-1 s, table min); t074923_a refused once by a random `collision gate` refusal of the right approach in phases_top_first (not retried: `collision gate` is not in `plan_retry_signatures`, same as before), repeats a2-a5 pass. Tests re-run by the lead: 12 executor + 9 coordinator gtest suites, 139 bringup pytest pass. Known exposure: K=1 stop means a random approach failure on an easy detection would jump straight to a 5 % cut (0 of 375 easy steps so far).
- 2026-10-24 09:59 INSTALLED (operator approval; no ROS stack running): `colcon build --symlink-install --packages-select igus_rebel_moveit_config dual_cut_coordinator`; backup `~/igus_backups/main_install_before_fallback_speed_20261024/` (SHA256SUMS); new executor `c93cd16a...`, coordinator node `eef8d0b6...`. Plus (lead, operator asked): `plan_retry_signatures` += "collision gate: stage 'approach pose" / "'transition from" / "'transit to" (free-space transits only; strokes not matched, checked by builder), in `coordinator_node.cpp` default and `coordinator.yaml`; 6 `PlanRetryGate.*` tests (test_plan_policy 39/39, incl. a node/yaml drift test). All 21 gtest suites pass from the main build. Mock from the main install (domain 209, `scan_results/main_install_fallback_speed_20261024/`): t074923 x6 all plan (the earlier lost plan did not recur), 11/12 cells same variant/makespan/table min, t090925 still refused (reach); outlier t074923_a3 makespan 179.9 s (right arm took a long IK branch, phase B serial; valid plan, repeats 131.5 s). The collision-gate retry did not fire in mock (unit tests only). Note: a colliding approach at 5 % (carton) is not always random; its pass-2 retry costs one descent (2-8 s).
- Open: the `plan_fallback_budget_s`/UI `plan_timeout_s` raise is no longer needed (fallback plans < 25 s); table pose is tape-measured (setback 0.110, top z -0.001), a real-cell check of the holder-table distance on a close placement is still to do.

## 2026-10-24/26 CRI MoveJoint in the dual cell (lead; MOCK ONLY, not installed: waits for the real stack to stop)
- Driver merge (builder) into the working tree: src/igus_rebel, igus_rebel_description, igus_rebel_msgs from fani8j/cri-move-joint (b22ad59 + 3e335da driver parts only; no servo relay / mocap / executor WIP). Hand-merged mode switch keeps `controllerRestartHold_` + the branch's claim-during-move stop/latch; new rule: move_joint REFUSED while `controllerRestartHold_` is set. Mock server per arm (`/igus_rebel_{left,right}/move_joint|hardware_state|robot_joint_states`). Overlay build_ovl_cri/install_ovl_cri; driver gtests 13/23/17/10/137 pass (re-run by the lead).
- Coordinator (builder; design reviewed by advisor-fable, astra unavailable - usage limit): opt-in `cri_transit_enabled` (default false; launch refuses it in a config), phases mode SERIAL phases only, max 1 CRI run per arm-phase, 20 % (max 25), certificate = chord re-sampled <= 0.01 rad, padding = path_tol 0.005 x rigorous reach 3.601 m (18 mm; stop travel dropped: Move Stop / link loss stay on the chord, e-stop deviation is not CRI-specific), partial chord (ends near the carton stay on the JTC as rest-to-rest sub-chords). doStop cancels MoveJoint FIRST; per-arm controller gate; live robot_joint_states + hardware_state for rest/barriers/rearm; ERROR/latched = FAULT. Overlay build_ovl_crico/install_ovl_crico; 48 new + 151 gtests, 139 bringup + 23 dual-table pytest pass (re-run by the lead). Evidence `scan_results/cri_coordinator_20261024/` (+ stage2/): 2 legs selected per phases plan, 16 mock CRI runs OK, fault cases OK, CRI-off regression SAME.
- Blocked: install waits for the driver follow-up commit on fani8j/cri-move-joint (MOVETOEXECERROR during a requested stop must end FAULT; effective vel/acc caps in HardwareState). Until the cap fields exist, dispatch needs `cri_assume_driver_cap_ok` (default false). Open: 1 of ~20 mock right-arm runs stopped on "controller / hardware state poll is not answering" (suspected CM service latency during switch under load; fails safe). Operator approval for install given 2026-10-24 ("if the mock result is good directly install").
- 2026-10-26 driver follow-up c2e8811 merged (with 3e335da; lead, `git apply` per file, one test-hook hunk of Rebel.hpp by hand; all other hunks verified present by `git apply -R --check`). Only remaining diff vs the branch in Rebel.hpp = main-side `controllerRestartHold_` + ESTOP logging. HardwareState now has `move_joint_max_velocity_percent` / `move_joint_max_acceleration_percent`; the mock server publishes them; `cri_execution.cpp` static_asserts the fields (a rename can't silently disable the cap gate). `cri_assume_driver_cap_ok` stays false and is no longer needed. Overlays rebuilt; gtests driver 152 / supervisor 13 / safety 23 / status 17 / framing 10, coordinator+bringup 209 pass; igus_rebel lint (flake8/pep257 in new mock_move_joint_arm.launch.py, uncrustify of mock server + 2 branch test files) fails, style only, left to keep files equal to the branch.
- 2026-10-26 mock re-check (builder, domain 213, `scan_results/cri_c2e8811_merge_20261026/mock/`): caps 25/40 read from hardware_state; 3 CRI phase-A executions (6 CRI runs) SUCCEEDED/PLAN, strict switch + hold check OK; ~/stop and latch mid-run OK; CRI-off sequence regression OK; no poll stall in 8 executions. Cap 30 % on one server: `~/execute` is NOT refused - the cap gate runs per arm at the serial-phase start and that arm runs its phase on the JTC (the validated CRI-off path); accepted as fail-safe by the lead (a refusal at execute would be a small `handleExecute()` check).
- Install: `scan_results/cri_c2e8811_merge_20261026/install_main.sh` (backup + SHA256SUMS, symlink build of the 6 packages, tests). It REFUSES while any process maps these packages' libs from the main build/install; on 2026-10-26 the real single-arm stack (domain 11, `ros2_control_node` PID 107415 loads `build/igus_rebel/libigus_rebel.so`) was running, so the install was NOT done. Run it after the operator stops that stack; the real driver then has to be relaunched from the new build.

## 2026-10-26 Cut-run recorder (in ~/robot_remote, not in this repo)
- `~/robot_remote` pulled to 78a48dd (upstream real-robot recording); the local uncommitted mocap-real/moveit-real recorder modes were re-applied and the conflicts resolved (backup `~/igus_backups/robot_remote_local_before_pull_20261026/`, stash entry kept). Nothing committed there.
- New `recording/run_record_cut.sh` (read-only LeRobot recorder; `record_dataset.py --source moveit-real --episode-trigger dual-cut|h-cut`): episodes start/stop on `/dual_cut_coordinator/status` + `exec_report` (one episode per ~/execute, A+B; stopped/aborted runs discarded unless `--keep-stopped`) or on `/box_h_cut_executor/t_cut_status` (`--single-arm`). action = JTC `reference`, extra feature `observation.cut_progress`, camera preset `cut` = head + both gripper cams over ROS. Domain 11 by default (`CUT_DOMAIN_ID`).
- Mock e2e (domain 213, `scan_results/cut_recorder_20261026/`): 2 full A+B executions saved (1990/2002 frames at 15 fps = wall time, action vs state 0.0003 rad mean), a ~/stop run discarded. Not verified: real cameras/domain 11, h-cut end-to-end, CRI transits (JTC inactive -> action stale, only counted), a new execution starting while the previous episode is still saving (~1 min) starts late.
- 2026-10-26 (later) user decision: the automatic recorder stores RAW full-res data, the user writes the LeRobot converter. `~/robot_remote/recording/record_raw_cut.py` = one sqlite3 rosbag2 per execution (original serialized messages: cameras as published JPEG, /joint_states, controller_state, coordinator status/reports, FJT status, tf, side_cut_vision; 2 s pre/post roll; stopped/aborted runs kept + marked) in `<cut_videos>/<ts>/{clip.json, snapshot, bag/}` + `index.jsonl` (external drive). Both launches (`dual_cut_system.launch.py` trigger dual-cut, `move_group.launch.py` trigger fjt-status) start it on real hardware: `cut_recorder_backend:=raw` (default) | `video` (old tools/cut_recorder, unchanged; also the automatic fallback), `record_cut_video:=true|false|always`. The main install's launch files are symlinks to src, so this is LIVE at the next real launch (running stacks unaffected). Verified: robot_remote test_record_* 72 OK; overlay build_ovl_rec launch tests 320 OK; mock launch e2e (domain 213, cameras 214) `scan_results/cut_recorder_20261026/launch_e2e/`. Not verified: real cameras/throughput (~15-20 MB/s), side_cut probe writing into the new folder in a live run.

## 2026-10-26 Fast speed profile (opt-in, MOCK ONLY)
- Launch arg `speed_profile:=default|fast` (dual_cut_system / per_arm / both_arms / full_mock launches, move_group.launch.py); `fast` loads `igus_rebel_moveit_config/config/speed_profile_fast.yaml` LAST (overrides cannot undo it): transit 0.40/0.0763 (0.314 rad/s, 0.40 rad/s^2), contact 0.2064/0.0763 (1.5x, 0.40 rad/s^2), coordinator cri_subchord_* 0.314/0.400. `default` = byte-identical effective params. Dwells/gates untouched.
- Mock (domain 213, CRI off, `scan_results/speed_profile_20261026/`): makespan t090346 133.0 -> 82.0 s, t074923 132.9 -> 80.7, t054203 (sequence) 81.3 -> 53.5; t075123 78.6 -> 84.7 (fast loses the sequence plan to a sampling-dependent blade-carton graze that the default also hits at finer sample_dt - existing issue). Plan-only 18/18 both. No gate trips. Tests: 176 pytest (dual_cut_bringup + speed profile) pass in overlay build_ovl_speed.
- REAL use needs the new JTC gains first (jtc-tracking worktree: 0.4 rad/s^2 cap): with today's gains the lag ~0.4 s x 0.314 = 0.126 rad exceeds coordinator tracking_warn_rad 0.1 (stop 0.2), and time-indexed cross-arm checks get that error too. CRI legs (<=25 % = 0.196 rad/s) are slower than fast JTC transits: keep CRI off with fast. Main install lacks speed_profile_fast.yaml until igus_rebel_moveit_config is rebuilt (fast then fails closed; default unaffected).

## 2026-10-31 JTC tracking settings ported to the dual stack (builder + lead; MOCK ONLY, overlay only, main install NOT rebuilt)
- Source of truth: real LEFT-arm validation 2026-10-30/31 (scan_results/jog_speed_check_20261031/, scan_results/jtc_tracking_real_20261026/), reference commit 32481447 (fani8j/jtc-tracking, not merged; only these parts ported).
- Driver: optional hardware param `jog_velocity_scale` (RebelSafety ParseJogVelocityScale, range [0.5, 4.0], invalid -> on_init ERROR; absent -> 2.0 fallback). Passed as 1.65: igus_rebel2.control.xacro / xeg32 wrapper / rebel.launch.py (`jog_velocity_scale`), dual table xacro + dual_table.launch.py + dual_cut_system.launch.py (`left_/right_jog_velocity_scale`, rebel only).
- JTC gains p 3 / i 0 / d 0 / i_clamp 0 / ff 0.6 on all joints: igus_rebel/config/controller.yaml and rebel_dual_table_description/config/controllers.yaml (both arms). Tolerances unchanged. They assume scale 1.65.
- Accel cap 0.4 rad/s^2: executor acceleration_scaling and transit_acceleration_scaling 0.0763 (YAML + C++ defaults), calibration_verification 0.0763, coordinator cri_subchord_acceleration_rad_s2 0.524 -> 0.400 (lead; YAML + C++ defaults; only used with cri_transit_enabled). Velocities unchanged.
- Coordinator review: tracking_warn 0.1 / stop 0.2, skew margin, timeouts, swept volume all derive from planned trajectories or get more conservative; nothing loosened.
- Tests (lead re-ran on install_ovl_jtc, domain 174): igus_rebel safety 26, cri_status 17, cri_framing 10, driver 153/154 (only the known RebelMoveTest.PendingStopSurvivesAReconnectUntilStandstill), coordinator 10 binaries 199 pass, pytest 221 pass. Mock dual executions (builder): makespan +0.6..0.9 % (134.2/134.0/82.1 s vs 133.0/132.9/81.3 s), no gate trips. Evidence: scan_results/jtc_settings_dual_20261031/.
- 2026-10-31 15:02 MAIN INSTALL DONE (operator OK; lead): colcon --symlink-install of igus_rebel_msgs igus_rebel_description igus_rebel rebel_dual_table_description rebel_dual_table_moveit_config igus_rebel_moveit_config dual_cut_msgs dual_cut_coordinator dual_cut_bringup (guard: nothing mapped main build/install). This ALSO installed the CRI MoveJoint merge (3e335da + c2e8811; driver was last built 10-15) and the coordinator CRI wiring (CRI transit still off by default). Backup of the old binaries/installs: /media/farhan/My Passport/igus_nvidia/backups/main_install_before_jtc_port_20261031_1501 (SHA256SUMS). Tests on the main install (domain 175): same counts as the overlay (driver 153/154 known failure only, coordinator 199, pytest 221); installed dual xacro has jog_velocity_scale 1.65 x2, controllers.yaml 12 x p3/ff0.6, executor accel 0.0763. Dual mock stack from the main install (domain 176) came up: both JTCs active, both executors 0.0763/0.0763. Log: scan_results/jtc_settings_dual_20261031/main_install/.
- OPEN: (1) first real dual run needs operator approval; the real launch prints 'jog_velocity_scale 1.6500' WARN lines from both drivers (check they appear). (2) RIGHT arm (192.168.3.12) PASSED the same ladder with profile A 2026-10-31 (0 overshoot, final error 0.000 deg, settle to 0.05 deg <= 0.2 s; scan_results/jtc_tracking_real_20261026/run_real_20261031_right_A/README.md): settings validated on BOTH arms. A real dual run still needs the main install + operator approval. (3) rebel_servo_teleop_keyboard.cpp still uses JOINT_VELOCITY_SCALE 2.0 (teleop thread's file).

## 2026-10-31 dual_teleop: Servo speed relay (builder + lead; MOCK ONLY; installed in main)
- `src/rebel_servo_relay` copied UNCHANGED from the jtc-tracking worktree (identical to cri-move-joint; `diff -r` clean). Other threads porting it to main: it is already here, same content.
- `dual_teleop.launch.py`: `servo_relay` (default true), `relay_max_lead_rad` 0.05 (max 0.15), `relay_lead_time_s` 0.2 (max 1.0), invalid -> refuse to start. True: Servo pass-through smoothing -> /arm_<side>/servo/trajectory_out -> /arm_<side>/servo/trajectory_relay -> the arm JTC. false = old direct wiring.
- Mock (domain 177): realised speed 33 % -> 100 % (joint1 0.2, joint4 0.3 rad/s, Cartesian 0.03 m/s); Servo collision slow-down unchanged (within 1 mm); coast after release 23-37 mrad (relay) vs 10-15 (off, 3x slower). Relay-off finding: the first Servo message after idle can replay a stale state (jump, JTC state tolerance hold) once the arm was moved by something else; the relay is immune. Evidence: scan_results/dual_teleop_relay_20261031/.
- Tests (lead): dual_teleop pytest 86, test_relay_core 39. Main install: `colcon build --symlink-install --packages-select rebel_servo_relay dual_teleop` 15:5x, guard clean.
- OPEN: real-arm behaviour with the relay is unmeasured (the mocap notes saw 57-65 % on the real control law with default lead, measured before the p3/ff0.6 gains); first real dual teleop needs operator approval, one arm at a time, low speed. Don't run dual_teleop and the mocap follower together.
- 2026-10-31 ~18:15 REAL bring-up with the new settings (operator, domain 11, ROS_LOCALHOST_ONLY=1 on stack + cameras): both drivers log `jog_velocity_scale 1.6500`, JTC gains read back p 3.0 / ff 0.6, no foreign participant (0 "sequence size" lines), controllers activated via dual_arm_recover (typed yes), status healthy. Left wrist 305 CV27561000GA NOT on USB (no kernel event in 30 min: cable/hub), others up. Next: one real SEQUENCE-mode dual cut (default profile) when the operator's other process finishes; then check tracking error, makespan vs ~79 s (10-22), and the raw recorder bag. A /tmp/camtest A/B test of another session held the scene camera on domain 187 until 17:54.

## 2026-10-31 VLA dataset inventory / quality / augmentation (report: scan_results/dataset_augment_20261031/SUMMARY.md)
- Per-episode quality score: `tools/mocap_dataset/episode_score.py` (report only; operator decides drops).
- New datasets (external drive, sources untouched, split train/val by SOURCE episode): `mocap_right_31oct_aug_statenoise_v1`
  (115 eps, corrective state noise), `mocap_right_31oct_aug_bgswap_v1` (92 eps, head bg swap + wrist photometric),
  `mocap_right_31oct_retarget_test_v1` (4 eps, test only). SAM3 masks: `mocap_right_31oct_masks_v1`.
- Retargeting stopped at the test (operator); needs an empty-scene head photo + carton height check before any rerun.
- Not done: retraining on the augmented sets (operator: datasets only). New tools are uncommitted.

## 2026-11-06 Left side cut reverse patch (builder + lead; MOCK ONLY, overlay build_patch/install_patch, main install untouched)
- Real-run stats (39 completed / 45 dual executions 10-20 + 10-22): `scan_results/dual_cut_stats_20261106/` (runs.csv: top split, side-cut kept mm vs corner-to-corner edge; left face mean 80 %, back trim 10-117 mm in 36/39; right face 71-72 % = 40 mm corner margin).
- New executor params `left_cut_patch_enabled` (default false = identical), `left_cut_patch_min_gap_m` 0.015, `left_cut_patch_overlap_m` 0.015: after the forward left stroke, a reverse stroke covers the back gap (same task; falls back to forward-only on any patch failure; coordinator re-plans with the patch off if a refusal names a patch stage). Tests: test_left_cut_patch 10 + existing pass (re-run by lead); regression patch-off identical 39/39.
- Result `scan_results/left_side_patch_20261106/`: with production caps (25/25, tilt 25) the patch plans on 0 of 29 runs that have a gap (reverse frame: handpiece/holder/link6 hit the carton or no IK). Relaxed caps (band 35 / end 40 / tilt 45, about_edge = blade upside down): 5/24 patched, coverage 79-89 % -> 83.5-96.4 %, +16-26 s makespan; 3 mock executions OK. Not installed, not reviewed by advisors, not committed. Open: operator decision.

## 2026-11-06 Fixture shift study (MOCK, hucenrotia-ai docker)
Moving the carton fixture towards the arm bases: 40 mm -> left face mean 86.8 % (18/39 full edge, 0 refused), 60 mm -> 89.8 % (24/39 full), makespan unchanged ~78 s,
left arm then cuts the whole top seam alone. Details scan_results/fixture_shift_20261106/README.md. Operator decision pending (no physical change made).

## 2026-11-06 Right face corner margin sweep (MOCK, domain 229, main install)
right `left_cut_corner_margin_m` 0.040 -> 0.010: right face 71.0 -> 92.7 % (35/35 plan, right search ~3 s, makespan 78.0 -> 81.0 s, 3/3 mock exec ok,
min joint margin unchanged 0.089 rad); 0.005 = 96.4 % but joint margin 0.037 rad + 69 s outlier. Not applied (config change in arm_right_executor_overrides.yaml
needs operator OK). Not yet tested combined with the fixture shift. Evidence scan_results/right_corner_margin_20261106/.
Combined (mock): fixture -60 mm + right margin 0.010 -> left 89.8 % / right 92.8 %, 39/39 plan, makespan 80.3 s, 3/3 mock exec. Recommended; pending operator (physical fixture move + override YAML change).

## 2026-11-07 Placement workspace map (MOCK, hucenrotia-ai ~/placement_workspace_20261107/, 549 cells, Sonnet agent there)
Current box (top ~275x392), right margin 0.010. Full H (both faces >= 90 %) at rotation 0: box centre x ~270-410 mm, y ~-275..-115 mm (left base frame);
best rotation +10..+20 deg (CCW from above): centre x ~290-450. Negative rotation poor (<= -20 nothing >= 90 %). Far limit = right/left top seam reach;
near limit = knife holder/table collision. Local copy: scan_results/placement_workspace_20261107/ (remote_report.md, cells.json, workspace_map.html).
Pending: other box sizes from the operator.

## Negative-yaw failure investigation (2026-11-07, mock on hucenrotia-ai)
See scan_results/negative_yaw_20261107/README.md. Cause: start corners plus the tool's wrist offset. The left far corner is beyond the wrist's reach, and the right near corner leaves the wrist too close to the base. Clockwise yaw worsens both at once. Reverse travel is infeasible with tool C (this overturns the 10-15 result). Fix = placement: yaw >= -5 preferred, -10 OK at dx -120..-80/dy -40..-80, -20 only with a 12-24 cm shift toward the right arm. Proposed (not built): placement advisor at detection time.

## Placement advisor (2026-11-07, not installed, not committed)
`src/dual_cut_ui/dual_cut_ui/placement_advisor.py` adds the `two_arm_reach` warning to assess_placement, shown first. It is info-only and never blocks.
- It applies the wrist model at both arms' start corners and suggests a move or turn.
- `left_reach_enabled` now defaults to off, superseded.
- The lead added a validity window: the model is trusted only from -30 to +10 deg around the template turn.
- Validation: scan_results/placement_advisor_20261107/README.md. Tests: 493 pass.
- At today's template pose it says FAIL (left wrist -40 mm), with the hint to move 60 mm toward the arms. That agrees with the fixture-shift study.

Open: the old `region` and `right_table` notes contradict the study, and the region hint points the wrong way. Retiring them needs the operator's OK. The UI is built only into build_ui/install_ui, which has not been rebuilt.

The box-size sweeps are running on hucenrotia-ai in ~/box_sizes_20261107. The boxes are 330x570, 300x450 and 280x400 mm; their heights are unknown, so the template height is used. They will also be used to check the advisor on other sizes.

## Box sizes + advisor recalibration (2026-11-08, mock)
- Sweep for 3 boxes (330x570, 300x450, 280x400; height assumed 0.20 m = executor `carton_height_m`, NOT from detection): scan_results/box_sizes_20261107/remote/box_sizes_20261107/README.md. Every box has an F region near the arms; box 1 is narrow (centre x 270-390). Mock exec OK for all three.
- Advisor now has 7 constraints (added right far end 0.515, right start <= 0.35, carton min x 0.115), the validity window is widened to +30 deg, and it was fitted on 1804 cells. False OKs drop from 35 % to 6 % of passes; leave-one-box-out gives 0-8 % per new box. Tests 516 pass. Details: scan_results/placement_advisor_20261107/README.md "Box sizes".
- Thresholds hold only for right `left_cut_corner_margin_m` 0.01 (the real stack still has 0.04) and a 0.20 m height.

## Two-direction knife / mirrored left holder (2026-11-08)
- A double-edged blade (keep_orientation reverse) gives NO gain. In mock, 171/175 face plans were the same as forward, because the wrist sits at the same place relative to the tip. The experiment patch is in scratch only and was never applied to src.
- The reach model, with each arm's tool set separately, says: if the LEFT holder is mirrored (wrist ahead of the tip, toward the base) and the right holder stays as today, the current box covers about -40..+40 deg (box 1 about -20..+20). Mirroring the RIGHT holder is bad, which is consistent with the old v4-R result. This is model only: the left near-end/base collisions of a mirrored holder are not modelled. Next step: mirrored-left URDF + mock sweep.
- Animation of the cut modes: scratchpad knife_modes.html (not in the repo).
- 2026-11-08 MOCK RESULT (scan_results/mirror_left_20261108/remote/README.md): a mirrored left holder SHIFTS the window rather than widening it. Template -30..+20 vs today -20..+30, box 1 -30..+20 vs -10..+30; -30 is marginal (2 fallback cells). New limits: left holder/link6 vs table/base on the near side, the right arm's near end, and the left top seam (80-85 % median). Today's real window is -20..+30 once the box is shifted 12-24 cm toward the right arm (earlier baselines never sampled that). Not recommended as a hardware change.

## Option 3 (reverse, about_edge) vs forward: MoveIt mock, 2026-11-13
`scan_results/option3_20261113/README.md` (left face only, plan-only, local domains 171-173, overlay build in that dir; src/build/install untouched). Option 3 with today's tool: 0/18 cells (joint limits, mainly joint 5; it needs a URDF limit of about 110-125 deg, and the controller allows 95). Diagnostic j5 ±125: plans -30..+20 at (-80,0) and -40..+10 at (-120,-160). Diagnostic 0-deg-lean (approximate: TCP moved 58 mm) reverse: -20..+20 and -40..+10. Forward today: -20..+40 and -30..+10. Neither variant widens the window; both shift it. Not a candidate for the real arm without a new holder design.

## Knife lean-angle sweep (2026-11-13, mock, plan only)
`scan_results/lean_sweep_20261113/` (README "Merged result"): left knife lean -40..+40 deg (approx: holder pivots about tool0), forward + reverse(about_edge), yaw -40..+40, two placements; half run on hucenrotia-ai (Humble docker). With direction chosen per box, lean -10..-20 gives 13/18 cells >= 85 % kept vs today's +30 = 9/18. Not actionable yet: needs a real holder design (keep the tip position) + executor/advisor picking the direction per box.

## Knife lean sweep v2, detected box spread (2026-11-14, mock, plan only, hucenrotia-ai)
`scan_results/lean_sweep_v2_20261114/README.md`: 2 boxes (T275, LIVE 307 mm edge) x 3x3 centre grid over the real detected spread +40 mm x turn -40..+40 x fwd/rev x lean -25..+30, 3888 cells.
Over all turns leans 0/-10/-25 tie (76-77/162 vs today 68). For |turn|<=10 (what detections show) lean -20/-25 REVERSE-only is best (41-43/90 vs 29 today; turn 0: 16/18 vs 9/18).
Lean model is approximate (tip moves ~100 mm at -25); next step is a real holder design at ~-20 that keeps the tip, then re-sweep. Below -25 untested.

## Tip-preserving knife lean sweep (2026-11-14, mock, plan only; local + hucenrotia-ai)
`scan_results/lean_tip_20261114/README.md` "Merged sweep result": knife rotated about the blade tip (tip fixed; clamp+handpiece+blade tilt, flange plate + wrist camera stay).
Reverse-only plateau at lean -25..-40: 101-105/162 cells >= 85 % (today +30 fwd: 68), |turn|<=10: 49-51/90 (today 29), straight box 17-18/18 (today 9). Loses +30/+40 turns.
Recommended design target ~-30 (middle of plateau), always cut the left face in reverse. Next: CAD holder at -30 + exact collision model, coordinator contact_link_suffixes += knife_c_clamp, dual-arm mock run.

## Knife lean: "simple module turn" (2026-11-15)
The operator rejected the tip-kept -30 holder CAD (`cad/holder_m30_20261115`, variant A: long bridge, 127 g, J5 1.992, tip 2.8x springier) as "weird". They asked to simply change the angle of the modular knife holder.
- **Geometry finding:** turning only the knife pocket hits the Gemini 305. The module has to turn with its camera, and with a pivot at (-40,0,0) mm in igus_tool0 the tip moves about 105 mm.
- **Sweep:** `scan_results/lean_simple_20261115` (mock, plan only, split across this PC and hucenrotia-ai) gives 60-73 of 162 cells, against 68 today and 103 tip-kept. The tip sits 50 mm closer to the flange, so the flange part and link6 hit the carton.
- **Status:** no design is chosen yet. One open option is the simple turn plus about 50 mm of spacer along the knife axis to restore the tip distance, which costs J5 leverage.
- **Slot mode (12:30):** today's knife slot turned to -30 and moved x +30 mm (candidate B), with the camera and the tab unchanged. It scores 98/162 (bridge 103, today 68) and 49/90 for abs(turn) <= 10, the same as the bridge. Next: CAD of B as one printed piece (slot + tab, about 18 mm join), then J5/FEA checks.
- 14:00: searched ATTACHED slot positions (fused to today's tab, no web) at leans -20..-40, in 10 mm steps: none clear the Gemini bracket, the SMC body and the flange adapter (best gap < 0.4 mm). Closest buildable option is slot A (4.5 mm gap to the tab, filled solid; sweep 89/162). Waiting for the operator's decision.
- 2026-11-18: option views `cad/holder_m30_20261115/simple/options_views.png` (options_views.py). Findings: slot A's "4.5 mm gap" touches the tab only at one corner — the solid fill is ~10x6x6 mm (0.1 cm3) at z 15..21, so option 1 is a tiny neck, not a real attachment. Camera-moved option: best attached -30 slot with only a camera clash is d=(100,0,-50), tip only 55 mm out (cut performance needs ~105) and 4.3 mm from the flange. Waiting for the operator.
- 2026-11-18 (operator): the Gemini bracket is screwed to the knife holder, so it may move with the slot; FOR TOMORROW keep today's +30 holder. attach_search_cam.py (+ .log/.json, cam_attached_views.png): with the camera moving, attached one-piece positions exist (accepted -20:15, -25:8, -30:4, -35:6, -40:8; joints 1000-1600 mm2 vs today 3357), but the tip is at most 65 mm out (-20) / 55 mm (-30) vs 105 today, tip at x +58..98. Not swept; only link6 checked (slot reaches z -115, link5 not checked); camera view turns 60 deg -> hand-eye + side-probe views change.
- 2026-11-19: operator corrected the model: holder_knife + knife + cover + camera is ONE rigid module that slides onto the flange adapter arm (the tab/slot split was wrong). simple/module_search.py (+ .log/.json): whole module turned about the tip + translated, clear of SMC/fingers/link6 >= 3 mm: max tip out -20: 95, -25/-30: 85, -35: 75, -40: 65 mm (today 105), tip x +28..+118. All need dx +70..+160 mm, so the module only grazes the adapter: contact 63-138 mm2 vs 1560 mm2 today -> a mount needs a new/extended adapter arm. 3D viewer viz/parts3d.html (gen_parts3d.py, module_presets.json, sliders). Today's +30 holder stays for the next real tests.
- 2026-11-19: swept the whole-module candidate (-20, d=(70,0,-10), camera moves, tip 95 mm out) in mock: 82/162 best-of (today 68), |yaw|<=10 44/90 (29), yaw 0 15/18 (9). Details scan_results/lean_simple_20261115/README.md "mod70". Needs a new/extended adapter arm to mount. Today's holder stays for the real tests.
- 2026-11-19: small-lean whole-module sweeps (mock): -5/x+50 86/162, -10/x+70 85 (yaw 0 17/18, 7 mm clearance), -15/x+80 83; -20/x+70 82; today 68. Plateau ~85 for "whole module, turn + shift" (README "Small-lean"). lean_enable_pairs.json got -5/-10/-15 entries (backups .bak_20261119).
- 2026-11-19 ~01:50: operator: "make the design" for m10x70 (whole module -10 deg, x+70). Design = NEW flange adapter "holder_flange_m10" (knife module parts unchanged, receiving interface moved by T, connector to the kept flange body). Delegated to a Sonnet builder on hucenrotia-ai (~/holder_m10); inputs m10_inputs.tgz sha 742e6e34... served from this PC by unit m10-inputs-share (port 8781, client .252 only, stops itself after 3 h). Waiting for the result.
- 2026-11-19: holder_flange_m10 DESIGN DONE (cad/holder_m10_20261119/README.md; builder Sonnet on hucenrotia-ai, lead check passed): 79 g, J5 1.946/2.0, SFs 2.29/2.42/2.37, tip deflection better than today; jaw/finger gaps 8.2/9.4 mm. Not printed; operator decides. Shares stopped/expire (holder-m10-out-share on the remote, RuntimeMaxSec 1 h).

## 2026-11-20 holder_flange_m10 SUPERSEDED
Operator: never change the main flange; put the angle in the knife holder (swappable per angle). Sonnet builder on hucenrotia-ai building holder_knife_m10 (+ parametric build_holder.py, -5/-15 variants) in ~/holder_m10k. Do not print cad/holder_m10_20261119.

## 2026-11-20 holder_knife_m10 DESIGN DONE (not printed)
cad/holder_knife_m10_20261120: new knife holder on TODAY's flange, -10 deg x+70, camera moves with it; 94.7 g, J5 1.942, holder SF 2.01 (coarse), tip x 2.58 mm (today 2.26). Parametric build_holder.py; -5/-15 variants geometry-only. Lead check passed. Open: bench test, row-A key with gripper fitted, MoveIt model, hand-eye, reverse-cut auto choice.

## 2026-11-20 auto blade angle from box top slope (mock, running)
Curved cartons (flaps below side wall). Left arm: auto down-angle + pitch from detection, cap 30 deg. Sonnet builder on hucenrotia-ai ~/top_slope_20261120; data copy on "/media/farhan/My Passport/igus_nvidia/top_slope_20261120/". Share unit slope-share (this PC, port 8782, stops after 2 h).

## 2026-11-21 auto blade angle study DONE (mock)
scan_results/top_slope_20261120 (README). Patch not applied. Scene-camera drop measurement is at noise level; rule wants 34 deg median (above caps). Next: caliper measure the real step; consider knife-camera measurement; pitch off.

## 2026-11-21 P2 (turned box) left-cut reach study — DONE (mock, hucenrotia-ai)
- scan_results/p2_reach_20261121/README.md. Cause = arm reach (wrist centre beyond 541 mm at the tape band), not joint limits. No safe setting plans P2 (0/21). Fix = placement: box square (yaw >= ~177) or >= 40 mm (better 60) toward the arm. Structural: holder_knife_m10 + reverse about_edge 21/21 in mock (not printed). inward 5 mm plans 21/21 but was too shallow on real cuts. Nothing physical done.

## 2026-11-21 Blade-angle sweep 0-55 deg (mock) — DONE (mock55 build: executor bounds 45->55 in sweep builds only)
- Spec: scan_results/angle_sweep_20261121/SPEC.md. 48 snapshots x down 0..55/5 x pitch -10..10/5, caps 55 in mock only (repo YAML unchanged). Shards: hucenrotia-ai ~/angle_sweep_20261121 (idx%4==0, 1 stack; remote swap full) + local ~/angle_sweep_20261121 (36 snapshots, 3 stacks, domains 181-183). Results to merge here.
- DONE: 2880 plans merged (`merged_runs.csv`, page `sweep55.html`, README "Merged result"). Both patches = same 5 bounds; sanity matched. P1 square plans at ~all requests, achieved down saturates ~28-33 deg above req 35, longest kept at req 40. P2 turned plans only at req 0 and 35-55, and EVERY P2 plan tilts the blade plane > 30 deg (median 45) along the cut: the 30 deg operator limit cannot cut turned boxes from this placement. Next (user decision): real trial sheet, RGB check whether P2 boxes really stood turned; placement is NOT a lever (operator 11-23: demo = any box position) -> holder_knife_m10 or a real 40-45 deg blade-plane trial; no YAML change.

## 2026-11-25 Real blade-angle trial — DRAFT table (nothing run)
`scan_results/real_angle_trial_20261125/` (PROTOCOL.md, configs.csv, cut_log.csv): 2 boxes (flat/curved) x 3 positions (nominal, 40 mm toward arm, 40 mm sideways) x 3 rotations (-8/0/+8) = 18 configs, flat box first then curved, each box nominal -> sideways -> toward arm (rotations shuffled within); mock pre-screen per snapshot, then real ladder 25..45 deg (caps = down target = level, pitch 0) stopping at the first full cut + one repeat. ~40-55 cuts. Positions/rotations are defaults awaiting operator confirmation. Real motion only with approval.
- 11-25 mock pre-screen DONE on hucenrotia-ai (Sonnet delegate, 2 stacks, 27 min; synthetic move/turn of 6 real P1 scans, 324 plans): table in `scan_results/real_angle_trial_20261125/mock_per_config.csv` + configs.csv start levels (from the delegate's report). -8 deg turn: nominal needs 35, sideways 45, toward arm plans at 25; +8 and 0 plan at today's settings everywhere. Synthetic -8 on bases 0/24 keeps 23-50 mm more than real P2 (optimistic). Raw out.tgz NOT fetched: hucenrotia-ai is off the 192.168.50 LAN (only 140.113.x public now); ~/real_trial_mock_20261125/out/out.tgz sha256 66f7c050...83b9, staged in ~/rtm_share (not served). Fetch when LAN is back.
- 11-25 operator: trial with the default knife; side cut = 100 mm window centred on the seam crossing. Builder (Sonnet, local) adding opt-in planning param `left_cut_tape_window_m` (default 0 = bit-identical), evidence -> scan_results/tape_window_20261125/. Real stack not running; nothing physical yet.
- 11-25 `left_cut_tape_window_m` DONE in main install (builder Sonnet, lead check: diff read, test_left_varying_chain 23/23 + test_left_blade_cap 19/19 run by lead; package 243/0). Default 0 = unchanged (scratch revert build gives the same 273.5 mm on idx0; 244.2 was the 11-20 source). Window 0.10: idx0 100 mm centred, idx3 (turned) PLANS at today's caps (80 mm, back 20 mm trimmed; min length = 0.5 x min(nominal, window)). Mock execute OK. Evidence scan_results/tape_window_20261125/. Re-mock of the 18 trial configs with the window running locally (builder) -> real_angle_trial_20261125/mock_window/.
- 11-25 re-mock of the 18 trial configs WITH the 100 mm window (builder Sonnet, local main install, 3 stacks, 10 min; lead recount 312/324): every config plans 3/3 at level 25 (and today) except sideways -8 (F-S-m8, C-S-m8): 0/3 today/25, 80 mm at 30, 100 mm from 35. configs.csv start levels updated. Trial now tests cut quality per angle, not reach. scan_results/real_angle_trial_20261125/mock_window/.
- 11-25 operator: step-by-step left cut + "replan from this pose", CLI only (left_cut.py), knife auto ON at entry / OFF after lift and on any stop/failure. Builder (Sonnet, local) implementing: executor ~/execute_next_planned_step + hover-pose replan fix (wrist gate must not loosen) + left_cut.py plan --level --window / step / replan / status / stop / knife off. Evidence -> scan_results/step_exec_20261125/. Astra review planned before any real use. Real trial waits for it.
- 11-25 step execution + replan-from-pose (builder Sonnet, local, MOCK only, NOT run on the real cell): executor `~/execute_next_planned_step`, `~/abort_planned_step`, latched `~/step_status` JSON (`step_exec.hpp`, gtest 8), `step_start_tolerance_rad` 0.005 / `step_session_max_snapshot_age_s` 900 (read-only); `plan_h_cut` at the hover pose now skips the first transit (wrist gate unchanged; was the 2026-10-13 OPEN item) and `left_only` planning refuses a tip inside the carton box; CLI `left_cut.py plan --full --level --window / step / replan / status / stop / knife off`, `retract --clear-carton`; knife ON at ENTRY, OFF after FINISH, OFF on stop/failure/Ctrl+C. Evidence + README: `scan_results/step_exec_20261125/`; docs: `tools/left_arm_single/README.md`, `CONTEXT.md` "Step-by-step execution". OPEN: Astra review before real use; real cancel behaviour and real DOUT untested; idx3 does not plan at level 25/35 on the left stack.
- 11-25 Astra review of step execution: BLOCK for real use (9 findings: abort before send, uncertain cancel treated as stopped, CLI dispatch timeout skips cancel, pose not re-checked at send / receipt-time freshness, confirmation not bound to plan+step, knife ON not supervised/readback, retract --clear-carton unsafe, 0.02 vs 0.005 tolerance strands knife, hover-skip predicate). Lead confirmed 1+2 in code. Same builder fixing all; rebuild waits for the left-stack pre-screen. No real use until fixed + re-reviewed.
- 11-25 left-stack re-prescreen DONE (builder Sonnet, left_arm.launch.py mock, 432 plans, lead recount): with the 100 mm window, 14 configs plan 3/3 at 25 (and today); N-m8 needs 35 (F 1/3 at 30), S-m8 needs 45 (2/3 at 40). Earlier mock_window prescreen (plain single-arm harness) was optimistic for -8 deg; configs.csv now uses mock_left_stack. Without the window, today: N-m8/S-m8 0/3 too.
- 11-25 operator wants a real try now: approach-only path (left_debug_stop_at_approach, proven 11-15) from a FROZEN copy tools/left_arm_single_frozen_20261125 (FROZEN_SHA256.txt; 56/1 pytest) with --set left_cut_tape_window_m=0.10 left_parallel_target_down_deg=25. No knife, no cut. Step builder told: no main build while real runs (build_step/install_step only).
- 11-25 Astra review of step execution: findings 1-9 fixed in code (builder Sonnet): bound confirmation (`igus_step_msgs/ExecuteStep`: session, digest, index), abort-before-send gate, UNRESOLVED-motion latch, dispatch classification, settled-pose proof, knife supervisor (systemd --user unit, bounded ON, heartbeat, OFF on abort/done/lost), `retract --clear-carton` mock only, end error > step_start_tolerance_rad = recovery (knife OFF), hover-skip predicate. Mock table `scan_results/step_exec_20261125/README.md` (R-cases). DOUT readback NOT available (driver exports no STATUS DOUT): operator watches the knife, hand on its power switch. The built main install holds these changes; the operator's frozen copy of tools/left_arm_single does NOT.
- 11-25 step-exec round 2 (builder): all 9 Astra findings addressed in code; new pkg igus_step_msgs (ExecuteStep.srv); knife_supervisor.py systemd unit; NO DOUT readback in the driver (service result only). Lead reran test_step_exec 13/13, left_arm_single pytest 58. NOTE: round-2 executor + igus_step_msgs were built into the MAIN install (before the lead's stop message). Astra re-review running; builder mock-checking the frozen CLI (approach-only) against the new install before the operator's real approach run.
- 11-25 frozen CLI vs new main install: mock OK (builder): approach-only plan/execute/disarm unchanged; stop pose tip 8.5 mm in front, 7.5 mm below top, -50 mm along the edge from the crossing; retract 30 mm refused by the wrist limit at this pose, 20 mm OK. Operator may run the real approach-only path.
- 11-25 REAL approach-only run done by operator (domain 15). Probe (lead, single-arm settings) LOOK left_01_064056: TCP model standoff 8.4 / below 7.5 vs measured 18.6 / 10.8, across -7.8, yaw 4.3; seam not found; blade check unreadable. Knife apex in the wrist image moved ~50 px up vs the 11-15 blade calibration (handpiece shifted in the holder / blade changed): blade_tip_1115_vs_1125.jpg. Blade-tip calib apex finder finds 0 frames. Before any cut: re-seat or re-calibrate (TCP pivot + blade-tip calib with ruler). Probe stopped.
- 11-25 operator: camera probably shifted, skip the side probe. Wants the approach-only run to stop at the CUT START instead. Builder adding `left_debug_stop_at_cut_start` (retain transit+dwell+entry of the verified full plan; debug execute path, not step mode) + `left_cut.py plan --stop-at cut-start`; frozen copy will be tools/left_arm_single_frozen_20261125b. Knife manual (knife_dout.py interactive). Step mode still blocked (Astra round 2: B1-B5).
- 11-25 `left_debug_stop_at_cut_start` + `left_cut.py plan --stop-at cut-start` (builder Sonnet; built into build_step/install_step only because the operator's real stack ran): mock idx0 level 25 window 0.10: plan, execute (joint error 0.00086 rad, tip -8.0 mm inside the face), retract 20 mm ok; approach-only and full plan messages byte-identical to before. Evidence `scan_results/step_exec_20261125/stop_at_cut_start/`; frozen CLI copy `tools/left_arm_single_frozen_20261125b/`. NOT in the main install yet. Contact allowance stays active after the stop (decision documented in CONTEXT.md).
- 11-25 stop-at-cut-start DONE (builder): `left_debug_stop_at_cut_start` (retains hover transit + 1 s dwell + entry; contact allowance stays active after the stop until next plan/clear_plan, needed for retract). Built ONLY in build_step/install_step (main install lacks it). Mock: stop 8.0 mm inside the face, 7.5 below top, 50 mm before the crossing; retract 20 mm OK; approach and full plans byte-identical. Operator copy tools/left_arm_single_frozen_20261125b (lead blocked step/replan/plan --full in it). Real use: relaunch the planning stack with install_step sourced on top.
- 11-25 operator: top approach + diagonal entry for the left cut (diagonal follows the blade tilt, hover 20 mm above the top edge). Builder adding opt-in `left_entry_mode lateral|diagonal` + `left_entry_hover_height_m` (default lateral = unchanged), CLI `plan --entry diagonal`; built into build_step2/install_step2; frozen copy will be tools/left_arm_single_frozen_20261125c (step mode stays blocked).
- 11-25 diagonal entry (`left_entry_mode diagonal`, `plan --entry diagonal`): built into build_step2/install_step2 only. Mock idx0 level 25 window 0.10: approach hover 20.0 mm above the top edge, entry 79.3 mm at 20.3 deg; cut-start executed (joint error 0.0006 rad), retract 20 mm ok; lateral cut-start byte-identical. Not tested: levels 35/45, turned box, diagonal full plan (operator tests on the real robot). Frozen CLI `tools/left_arm_single_frozen_20261125c/` (step mode blocked).
- 11-25 diagonal entry DONE (builder, reduced test per operator): left_entry_mode diagonal + left_entry_hover_height_m 0.020 in build_step2/install_step2 only; mock idx0 L25: hover 20.0 mm above top, 66.3 mm out, entry 79.3 mm at 20.3 deg (start-station down-angle), in-plane; cut-start execute OK, retract OK; lateral byte-identical. Diagonal-only heuristic: hover branch tolerance 0.2 -> 0.8 rad (stroke still replayed + gated). Operator copy tools/left_arm_single_frozen_20261125c (step mode blocked; lead pytest 62).
- 11-25 operator: diagonal hover too far back (66 mm). Wants the ORIGINAL lateral hover raised 20 mm, straight entry from there to the cut start. Builder adding `left_entry_mode raised` (quick pass), frozen copy -> tools/left_arm_single_frozen_20261125d.
- 11-25 `left_entry_mode raised` / `plan --entry raised` (build_step3/install_step3, mock only): hover 12.5 mm above the top edge, 8.5 mm in front of the face, entry 25.9 mm at 50.5 deg, crosses the face plane 2.2 mm above the top edge; cut-start executed (0.00086 rad); lateral byte-identical. Frozen CLI `tools/left_arm_single_frozen_20261125d/`.
- 11-25 raised entry DONE (builder, quick pass): left_entry_mode raised in build_step3/install_step3 (operator ran install_step2). Mock idx0 L25: hover 8.5 mm in front, 12.5 mm above the top edge, entry 25.9 mm at 50.5 deg, crosses the face plane 2.2 mm ABOVE the top edge; cut-start execute OK; lateral byte-identical; normal 0.2 rad branch tolerance. Operator copy tools/left_arm_single_frozen_20261125d.
- 11-25 teach offset: scan_results/real_angle_trial_20261125/teach_offset.py (TF read-only: mark planned / mark taught / compute) -> left_cut_offset_toward_m / left_cut_offset_up_m for the next plan (existing operator offsets; along + rotation only reported).
- 11-25 operator asked for keyboard teleop on the left single-arm stack (for teach_offset). Main install's keyboard teleop is Servo-based; left_arm.launch has no Servo. Builder adding opt-in run_teleop:=true (servo_node + start_servo.py, same model/scene) to left_arm.launch; frozen copy -> tools/left_arm_single_frozen_20261125e. Launch-file change only.
- 11-25 left stack keyboard teleop: `left_arm.launch.py run_teleop:=true` (servo_node + start_servo.py; operator runs `ros2 run igus_rebel_moveit_config rebel_servo_teleop_keyboard`); mock-verified +x/-x at the cut start; teleop_collision_check default false (true blocks all motion near/in the carton). Frozen CLI `tools/left_arm_single_frozen_20261125e/`.
- 11-25 left-stack teleop DONE (builder): tools/left_arm_single_frozen_20261125e/left_arm.launch.py run_teleop:=true (servo_node + start_servo.py, same model/scene; Servo collision check OFF by default because it blocks all motion near the carton). Mock: ~6 mm/s realised, retract after teleop OK. Operator was given the plain move_group.launch run_teleop alternative meanwhile (no right-arm/table objects).
- 11-25 REAL: knife relay verified (lead pulses 3/5/5 s, controller log DOut31 TRUE/FALSE; operator's earlier presses were 0.2 s interactive Enter pulses). Real full plan (raised, offset up 3.7, L25) matched mock. Operator wants levels up to 50: real install_step3 bounds are 45; builder making build_step4/install_step4 with the five angle bounds 45->55 (operator decision 11-25).
- 11-25 angle bounds raised to 55 (operator 2026-11-25, for the real angle trial): ONLY left_parallel_max_tilt_deg [0,55], left_parallel_target_down_deg [0,55], left_varying_max_theta_p_deg [5,55], left_varying_end_max_theta_p_deg [max_theta_p,55] and validateStartCap <=55 (test_left_blade_cap 55.1 expectation); max_yaw stays 45, no gate changed, kMaxVaryingCandidates unchanged. This is now in the SOURCE tree (every future build has it); built into build_step4/install_step4. Raise order via param set: end cap first, then band cap, then target (band cap above the current end cap is refused). Mock idx0 window 0.10 raised, level 50: kept 100 mm, achieved 44.8/48.8/50.0 deg, max theta_p 50.00, stroke 6.5 s, executed to home. Evidence scan_results/step_exec_20261125/angle55/.
- 11-25 operator: inspect pose after each cut. tools/cut_inspection is dual-stack only. Builder adding to left_cut.py: inspect teach (box-relative tool pose from a jogged view) / inspect go (MoveIt, gated, typed yes, knife off) / inspect capture (wrist + scene frames to scan_results/real_angle_trial_20261125/inspect/<run>/) / home. Frozen copy -> tools/left_arm_single_frozen_20261125f.
- 11-25 `left_cut.py inspect teach|go|capture` + `home` (mock: teach/home/go within 0.51 mm, capture without cameras = "no image"; image saving unit-tested only). Frozen CLI `tools/left_arm_single_frozen_20261125f/`.
- 11-25 inspect commands DONE (builder): left_cut.py inspect teach/go/capture + home in tools/left_arm_single_frozen_20261125f (lead: sha OK, guard present, pytest 67). Mock: go returns to taught pose within 0.5 mm; capture saw no mock images (untested with real images). go needs the carton in the scene -> run `plan --stop-at approach` on the new snapshot first.
- 11-25 lead: inspect pose `cut_view` taught from the operator's current real pose (tools/left_arm_single_frozen_20261125f/inspect_poses/cut_view.json; tool 70 mm out, 92 mm below top, -11 mm along). Run script scan_results/real_angle_trial_20261125/run_trial_cut.sh <level> <run_id> [nohome]: set_trial_params + plan -> typed 'cut' (knife manual) -> execute -> wait_motion.py -> knife off prompt -> result prompts -> plan --stop-at approach + inspect go + capture -> optional home -> run_log.csv.
- 11-25 run04 attempt: run_trial_cut.sh hung on `ros2 param set execution_enabled true` (ros2 CLI/daemon hang), nothing sent; operator stopped it; execution_enabled confirmed False. Scripts fixed: output streamed (tee), every ros2 call with timeout (daemon call 15 s, then --no-daemon --spin-time 3 fallback), enable failure aborts before execute; plan check only on the Trigger_Response.
- 11-25 inspect go refused on a moved+turned box (54 mm, +11 deg vs the teach box): IK 0.89 rad from the taught joints > 0.6. Lead added `inspect go --max-joint-delta` (default 0.6, clamp 1.6) + per-joint print in the frozen f copy (pytest 69); run_trial_cut.sh uses 1.2. Collision-checked plan, joint6 <= pi and jump checks unchanged.
- 11-25 run_trial_cut.sh rewritten per operator: ONE approval ('cut') then cut (nohome forced) -> knife OFF automatic (knife_dout off, OFF only) -> inspect go (--max-joint-delta 1.2, 'yes' piped) -> capture -> home ('yes' piped) -> questions -> run_log.csv (+inspect column). Inspect refused -> no move, photos later by hand.
- 11-25 run07 (L35): cut + knife off + home OK, inspect refused (CLI only trusted the carton of its own plan record; the script plans via the service). Lead added `inspect go --planned-snapshot-sha` (accepted only if the snapshot file is still byte-identical) to frozen f (pytest 69); run_trial_cut.sh passes the sha of the snapshot it planned from.
- 11-25 operator: inspect = FIXED robot pose. Box-relative inspect go failed (no collision-free IK, -31, on the moved/turned box). Lead added `inspect go --same-joints` (taught joints, MoveIt plan vs the current scene, no snapshot checks) to frozen f (pytest 69); run_trial_cut.sh uses it.
- 11-25 REAL trial so far (run_log.csv, left arm, raised entry, 100 mm window, offsets -0.4/+3.7): run05 L45 full, run06 L25 full, run06 L30 full, run07 L35 full, run08 L40 full, run09 L25 kept 80 mm (down 14-25) full, run10 L30 (down 14-30) partial ("half_end"). Boxes pushed by the cut in most runs. Inspect photos for run04-06, 08-10 (inspect/<run>/, contact sheet inspect_contact_sheet.jpg). Excel: real_angle_trial.xlsx (Setups / Cut log / Summary). Config ids per run not recorded yet.
- 11-25 run11 (L35, full): capture refused right after the inspect move (arm still settling; real jitter is only 0.00017 rad). Lead: `inspect capture` now waits up to --settle-timeout 15 s for standstill (frozen f, pytest 69); script retries the capture once after 3 s.

## 2026-11-26 Knife module out along flange +z: reach sweep (MOCK, plan-only, hucenrotia-ai)
Operator question (via cable-organizer thread): move the knife "forward". Option (a) = whole module along igus_tool0 +z. Sweep by a Sonnet agent on hucenrotia-ai (~/lean_simple_study_reach, results ~/reach_ext_20261126, tarball sha256 c017af29...78f4, NOT fetched: LAN down). 162 cells, >= 85 % kept best of fwd/rev:
today +30 (slot, camera not moved): dz 0/10/20/30/40 -> 66/66/67/68/68 (noise ~1-2). m10x70 (simple, pivot per dz): 87/84/79/81/79.
Result: no gain on today's holder, a loss on m10. Also J5 limit allows only ~+15 mm. Decision: do NOT extend. 3D viewer of the shift: scratchpad reach3d/knife_reach_3d.html (not kept).

## 2026-11-30 Left cut: blade-crossing hold (REAL first success) + side probe recal
- After the knife-camera re-mount the taught up offset 3.7 mm cut nothing (run21, too high); up 1.7 mm cuts (run22, run23 full).
- Box rotated about -7 deg at the far spot: the varying search cannot hold the down-angle (handpiece vs carton), the blade goes flat and the cut lands LOW (run24, none). Offline: the height where the knife axis crosses the face plane explains run21/22/23/24 (scan_results/blade_crossing_20261130/).
- Fix (Sonnet builder on hucenrotia-ai, mock + lead build/review): opt-in `left_cut_hold_crossing_enabled` (+ `left_cut_crossing_max_lift_m` 0.005), default off = plans identical. Patch scan_results/crossing_hold_20261130/x/crossing_20261130/crossing_hold.patch, APPLIED to src 2026-11-30 (operator: make it the default; default still false in the executor/YAML, the trial scripts set it true); built into build_step5/install_step5, main install NOT rebuilt (tests crossing 12/12, blade cap 19/19 here). REAL run26 (similar -7 deg box, hold ON, lift 1.4-4.4 mm, AUTO_LEVEL=0, up 1.7): FULL cut. One run only.
- run_trial_cut.sh: auto level (AUTO_LEVEL=1 default re-plans +5 deg up to 45 when min angle < level-5, offset compensated by 7.6 mm*(tan new - tan req)); AUTO_LEVEL=0 skips the check. At the -7 deg far spot no level 30-45 held the angle.
- Side probe: no-contact blade tip recal at the L30 lateral stop (scan_results/side_cut_camera_align_20261021/blade_tip_standoff_20261130/), overlay install_sideprobe_20261130 with view_mode side; detector must run from the MAIN install. Hand-eye redo pending (then blade tip again).
- Cell PC hard-froze 3x today (camera hub 2-3 resets seen; mock load at first); move the Gemini 305 off the hub.
- Trial defaults since 2026-11-30 (operator): set_trial_params.sh sets left_cut_hold_crossing_enabled true (HOLD_CROSSING=0 = off) and up 0.0017 by default; run_trial_cut.sh AUTO_LEVEL default 0. The planning terminal must source install_step5 (install_step4 refuses the param -> script stops, nothing moves). The executor code default stays false because a plan with target down-angle 0 is refused with the hold on (dual stack / 0-deg plans).
- 11-30 later: run27 (hold ON, up 1.7, angle 19/25/30) FULL. Operator: enough testing, hold accepted as the trial default (runs 26+27 full; operator reports all recent cuts full). set_trial_params.sh now dumps the executor params once and sets only changed ones (back-to-back cut: 0 set, ~1.4 s; stub-tested).
- 11-30 07:00 wrist hand-eye redone (tools/wrist_handeye, lead ran it with operator OK): scan_results/wrist_handeye_20261130/run3_drop4/result.yaml PASS (reproj 5.1 px, LOO 3.5 mm, span 85 deg; pose 4 outlier dropped). Tool fix: no interim re-IK from a degenerate/unobservable solve or one that drops > half the poses (wrist_handeye.py). Camera layout now: Gemini 336 on its own port (2-2), wrist 305 alone on the hub (2-1.4).
- Blade tip with the new hand-eye NOT adopted (blade_tip_standoff_20261130b/c: apex ~10 px left of the visible blade, height check -6.4 mm vs plan +0.2); handed to the side-probe thread for offline analysis. Probe correction unused; cutting unaffected.
- 11-30 dual stack: arm_left_executor_overrides.yaml = trial left settings (30 deg, raised, window 0.10, up 1.7, crossing hold); main install igus_rebel_moveit_config rebuilt. dual_cut_system.launch.py auto-activates the controllers with the checked dual_arm_recover.py activate (activate_controllers:=auto). Coordinator debug stop (debug_stop_at none|approach|cut_start set BEFORE plan, phase A prefixes only, ~/debug_return = exact reverse; debug_start_tolerance_rad 0.003; debug_return_max_age_s 600; lock-free STOP intent): builder Sonnet + 3 Astra reviews (findings fixed) + lead fixes (return must validate; zero-velocity end accelerations zeroed before validation); mock dbgstop4 on hucenrotia-ai: approach/cut_start/return/mode refusals/STOP/full run all PASS. NOT yet run on the real cell. Nothing committed.
- 11-30 RIGHT single-arm tool tools/right_arm_single_20261130/ (builder Sonnet; old tools/right_arm_single untouched, its install_right is gone): main-install executor + arm_right_executor_overrides (minus the dual-only plan_export/snapshot-frame keys; right_snapshot.py converts), blade/table/left_arm_parked, right_cut.py plan face|top [--stop-at approach|cut-start, --entry lateral|raised, face only], execute (IP .12 gate, typed yes), retract, home, disarm, status. Mock on hucenrotia-ai: approach/cut-start (lateral+raised)/full face/full top/IP gate PASS; single == dual right planner (0.00 mm). Lead applied the 2 mock fixes (plan top resets the face debug flags; home when already home). Open: imported left wording ('left_cut.py'), contact allowance stays after a cut-start stop (retract before home), plain plan top only 15 % on the run27 position (use --start-fraction 0.773 for the dual split part). NOT run on the real right arm yet.
- 11-30 RIGHT single-arm: tools/right_arm_single_20261130/right_angled_overrides.yaml = right overrides + left angle-trial settings (30 deg caps/target, raised entry, tape window 0.10, crossing hold; no left offsets); right_cut.py --entry default raised (top unaffected), 50 tests pass. NOT mocked, NOT run on the real arm; dual arm_right overrides unchanged.
- 11-30 RIGHT: right_cut.py inspect teach|go|capture (left code, /arm_right/wrist_camera topics, poses tools/right_arm_single_20261130/inspect_poses, out scan_results/real_angle_trial_right_20261130/inspect); run script scan_results/real_angle_trial_right_20261130/run_right_cut.sh <run_id> (toward 0.011 up 0.0024 default, knife by hand). Tests 50 pass; script NOT run yet.
- 11-30 RIGHT real: cut-start taught -> offsets toward 0.011 / up 0.0024; full face cut with them CUT THE TAPE (operator). Offsets now in right_angled_overrides.yaml (single-arm). Dual arm_right overrides still unchanged.
- 11-30 run_trial_cut.sh (left) + run_right_cut.sh (right): video via tools/cut_recorder --now from 'cut' to after the inspect capture, mp4 per camera in <script dir>/video/<run>_<time>/ (RECORD_VIDEO=0 off). Recorder test 6 s OK (scene 68 frames); right wrist camera was not publishing at test time.
- 12-01 00:15 dual stack = the 11-30 single-arm trial settings on BOTH arms (lead): arm_right_executor_overrides.yaml + block (30 deg caps/target, raised entry, window 0.10, crossing hold, toward 0.011 / up 0.0042 = r06-r09; backup .bak_20261201); arm_left unchanged (already trial settings). Both YAMLs are symlinked into the main install (no rebuild); main executor build 11-30 07:26 has the crossing hold. dual_cut_ui RE-APPLIES ~/.cache/dual_cut_ui/side_cut_offsets.json when an executor appears: it held old values (left 7.5/2.5, back_up 2.5; right 10/3.1, back_up 1.5) -> set to left toward -0.4 up 1.7, right 11.0 / 4.2, back_up 0 both (end_out 0, top_across unchanged 1.0/5.0; backup .bak_20261201). Change offsets at runtime with the UI card or `ros2 param set /arm_<arm>/box_h_cut_executor left_cut_offset_{toward,up}_m <m>` then re-plan. Mock check on hucenrotia-ai (Sonnet child, ~/dualcheck_20261201 there): dual plans on 4 real 11-30 snapshots, single == dual, runtime offset change, UI restore.
- 12-01 mock check (Sonnet child on hucenrotia-ai, ~/dualcheck_20261201/results.tgz there): single == dual side face 0.000 mm on 4 real 11-30 snapshots x 2 arms; runtime ros2 param set moves the start by the change; depth cap refusals OK. FAIL found: dual_cut_ui re-applied the saved file WITHOUT down_deg -> blade angle 0 on both arms -> every plan refused (crossing hold needs > 0); UI down_deg range was 0-25 so 30 could not be set. Fixed (lead): bridge.py down_deg range 0-30, index.html max 30, tests updated (test_offsets + frontend 96 pass), dual_cut_ui rebuilt in the main install (backups *.bak_20261201); saved file now has down_deg 30 both arms. Reset on the offsets card still sets the angle to 0 (plans then refused): do not press Reset. Other mock findings (unchanged, pre-existing): full coordinator plan fails for the right-arm box spots r06/r09 (top-seam planning, also with the old settings) and left run26 only via the phases_top_first fallback (UI won't Cut a fallback); debug_stop_at stops the right arm at its TOP cut, not its face; dual right face ends with a move home; UI pulses knives ON for the whole run. Read-only morning check: scan_results/dual_settings_20261201/preflight_params.sh.

## 2026-12-03 — dual top tilt -15 -> -20 (operator approved), real arm untested
- `middle_cut_tilt_deg: -20.0` appended to both `src/dual_cut_bringup/config/arm_{left,right}_executor_overrides.yaml`
  (backups `.bak_20261203`); preflight_params.sh expects -20 on both. Why: at -15 the right top half can't start where the left reach ends
  (joint5; r06 61 mm, r09 83 mm short), mock: -20 plans r06/r09/run27 direct, run26 fallback only (page https://claude.ai/artifact/8vuUGTvWmdXAoNpiYDVxzu).
- Running stacks keep -15 until restart (or `ros2 param set` on both executors).
- Open: yaw -30..+10 check at -20 running on hucenrotia-ai (~/top_tilt20_20261203); right top half was 0.015 rad from the joint6 limit at yaw 0 with -15.
- NOT applied: left_lateral_standoff_m 0.022 (run26 corner hit; 17 mm already lost yaw -5 on 0749 in the 10-18 sweep).
- 12-03 result (Sonnet on hucenrotia-ai, ~/top_tilt20_20261203, mock plan-only, sequence mode, 2-8 repeats/cell, yaw offset -30..+10 from each capture):
  -20 has NO regression vs -15 and removes the right-top start shortfall (-15: 52-91 mm short in most cells); 10 cells gained, 4 direct.
  But no offset plans all 4 boxes directly; all 4 plan (incl. phases_top_first fallback) only at offsets 0..+10. r06/r09 at offset 0 are
  direct only 5/6 and 5/8 (the 12-02 "2/2" was luck). Remaining failures = left side face infeasible (negative offsets, tilt-independent);
  fallbacks = left face->top transit blade-in-carton corner (not fixed by tilt). Worst right top joint6 2.802 rad (0.305 to limit, 0.34 to pi gate), random branch.
- 12-03 standoff scan (Sonnet, hucenrotia-ai ~/standoff_yaw_20261203, tilt -20, standoff on both executors): transit corner collision
  70/98 refusals at 16.5 mm -> 8/74 at 19 (all r09 -15) -> 0/74 at 22. All 4 boxes direct at offsets 0 and +5 with 19 or 22 (none at 16.5).
  No regressions; the 19 failing cells (negative offsets, left face infeasible) unchanged. CATCH: left face blade down-angle drops in some
  gained cells (min/median deg: run27 -5 0/10, r06 -5 0/3 at 19 and 22; run26 0 at 22 = 14/22, at 19 = 0/2; r06 0 at 22 = 19/24 vs 24/28).
  NOT applied; check the angle at the tape crossing before adopting 22 mm.
- 12-03 crossing-angle check (Sonnet, hucenrotia-ai ~/crossing_angle_20261203, 45 re-plans): the tape window = the whole side stroke.
  At 22 mm the near-flat blade IS at the tape in 2 cells, both offset -5 and both fallback-only at 16.5: r06 -5 (2.7 deg at crossing, <5 deg over 57/90 mm),
  run27 -5 (8.4 at crossing). Offsets 0..+10 at 22 mm: >= 14.1 deg everywhere (run26 0: 20.2/14.1, better than 19 mm's 0.1). Right arm face 30 deg unchanged.
  Crossing hold does NOT hold the angle: it lifts the TCP so the crossing HEIGHT matches a 30 deg blade (left_crossing_hold.hpp:1-22); 0 deg needs 4.39 mm < 5 mm cap, so flat blades pass.
  Right arm modelled crossing 3.05 mm ABOVE the top edge (not assessed). 22 mm still NOT applied (operator decision).
- 12-03 APPLIED (operator): `left_lateral_standoff_m: 0.022` in both dual arm override YAMLs (backups `.bak_20261203b`; install = symlinks),
  preflight expects it; per_arm_planning loader verified: both arms 0.022 / tilt -20 / offsets unchanged. Needs a dual stack restart.
  Real arm untested. Side-probe baseline must be re-recorded at 22 mm (old 16.5 baselines not comparable); single-arm tools stay at 16.5.
- 12-03 morning prep for side detection (lead, offline; nothing run on the cell): `scan_results/side_probe_morning_20261203/` README (13 steps:
  single-arm blade check -> contact hold on the flat face -> contact_calib.sh -> ruler check within 1 mm -> dual measure_only cuts), probe_start.sh
  single|dual (overlay install_sideprobe_20261130, view_mode side, left only, hand-eye run3_drop4; tested in isolated domains 197/198, clean stop),
  probe_stop.sh (recorded PGID only), contact_calib.sh (worktree finder fix; reproduces the 11-15 contact file from its frames: depth 135.7 vs 135.6).
  preflight_params.sh now also checks the coordinator: side_probe_mode_left measure_only / right off / on_fail original (PROBE_MODE=off to expect off).
  Known gap: the dual coordinator reads at the RAISED waiting point; side view there is unproven on real frames, and its up rule is not valid there.
- 12-03 REAL (operator, single-arm stack, cameras on domain 15): blade check at the stop = camera shifted ~10 px since 11-30 ("moved", NCC 0.95).
  Contact calibration on the flat face: attempt 1 (torn edge, ruler 7 mm) depth 137.1; attempt 2 (clean edge, ruler 10 mm below top, hold 11:57:09-11:59:18)
  = scan_results/side_probe_morning_20261203/blade_tip_contact/left_blade_tip.yaml: apex (930.3, 422.5) sd 2.3/1.9 px, depth 136.4 mm sd 0.22, camera height 9.1 mm
  below the face edge vs ruler 10 below top (agrees if the clean fold is ~1 mm; the script's flap 4 mm assumption gives a nominal FAIL). Attempts agree 0.7 mm / 1.6 px.
  Probe with it at the touch: ok true, standoff -0.11 mm, 8.99 below edge (snapshot model said 2.92 mm away). probe_start.sh fixed (env -i: pre-sourced shells ran the MAIN probe).
- 12-03 ~12:30 REAL: an over-travel teleop (blade ~10 mm into the face, knife off) knocked the knife CAMERA on its holder (~40 px, 12:27-12:32);
  re-seated by the operator at 12:37 -> 4-5 px from the 12:00 calibration (handpiece/screw alike). Operator decision: keep the 12:00 contact file.
  Distance scale check (arm FK travel vs probe standoff change, before the knock): probe changes ~0.91 mm per mm (stop->touch 12.9 vs 14.3 mm;
  approach slope 0.92). Cause unknown (camera_info identical to 11-15/11-30). Until explained: measure-only; probe distances ~9 % short at 10-15 mm.
- 12-03 ~13:45 operator: top-cut tilt -20 UNDONE (both dual arm overrides; backups .bak_20261203c; preflight expects -15 again). Gap 22 mm stays.
  Expect the r06/r09-type right-top joint5 shortfall on the dual stack again (mock: fails at -15).

## 2026-12-04 Robot controller check (read-only, nothing changed)
- Live (single-arm stack, domain 15): CM 100 Hz, /joint_states 100 Hz (stamps std 0.1 ms), JTC velocity interface p 3 / ff 0.6 / i=d=0 all joints,
  jog_velocity_scale 1.65; dual controllers.yaml identical. controller_state 38-40 Hz vs 50 configured = Humble JTC publish quantisation (20/30 ms), harmless.
  The "23 Hz new data" figure was measured with the arm idle; while moving the bags show ~37-50 Hz new positions (STATUS ~27 ms).
- Lag 130-160 ms = designed steady ramp lag (1/K - ff)/p = (1.01-0.6)/3 = 137 ms. Final-stop overshoot small in 82 bags (cut_videos, 11-25..12-02).
- Overshoot cause: positions-only, piecewise-linear FollowJointTrajectory goals (controller_state reference accelerations == 0, e.g. 11-25 16:50-17:09
  bags, j5 swings ~3 deg past a reversal at the robot's ~0.55 rad/s^2 slew), and a 3-7 deg start-state jump in 0.1 s on some 11-26/11-27/12-02 runs
  (ref vel 0.59 rad/s, ref acc 0.71 > 0.4 cap). Astra + Gemini 4 Neon agree: keep gains; do NOT raise ff (Neon sim: ff 0.85-0.9 -> +65-78 % overshoot)
  or extrapolate STATUS; fix the senders (continuous velocities, <= 0.4 rad/s^2, first point = current state). Senders not yet identified.
  Evidence/scripts: /tmp/claude-1000/ctrl_live/ (scratch). Candidate positions-only senders: tools/groot_inference/groot_ros_rollout.py,
  james_client/gr00t_real_infer.py, tools/lid_open_friend/scripts/lid_open/{lid_common,gr00t_rollout}.py (vla_hub policy_core.py already smooths).
- 12-04 follow-up (offline only, nothing run on ROS/robot):
  - Corner sender = DiT client ~/gr00t_models/dit_real_deploy_20261123/dit_real_deploy/dit_real_rollout{,_cell}.py (positions-only 8-step chunks).
    Patched (backups *.bak_20261204): hub-style smoothing via new traj_smooth.py next to them (= tools/groot_inference/traj_smooth.py):
    live pose at t=0, central-difference velocities, v=0 at end, timing stretched to --max-joint-vel and --max-joint-acc (default 0.4);
    --no-smooth = old goal (repr-identical); tracking monitor follows the same Hermite; hold() v=0. Same in tools/groot_inference/groot_ros_rollout.py
    terminal path (_run_goal/_goal/send_goal; hub API unchanged; test_groot_unified 99 passed). Not changed: james_client (hash-checked),
    lid_open_friend (positions-only: publish_plan.py:321, lid_common.py:792 follow_joint_path, gr00t_rollout.py:175), the many other
    ~/gr00t_models copies (dit_deploy_*, gr00t_real_infer families, SLA cell, go_start_pose).
  - Plant sim on 196 real 11-25 chunks: overshoot p95 2.62 -> 0.51 deg, tracking err median 2.7 -> 0.67 deg, BUT chunk time x2.40 at amax 0.4
    (x2.08 at 0.55, x1.79 at 0.8 with p95 0.62 deg). Needs a mock JTC check (cell busy -> hucenrotia-ai) and a real A/B with operator approval.
  - Start-jump sender = RViz "Plan and Execute" home moves (CHOMP): start pose flagged in collision (knife_c_wrist_camera vs link4), MoveIt
    FixStartStateCollision jiggles the start (0.18-0.27) and prepends the real start un-retimed -> 3-7 deg reference jump in ~0.1 s.
    Not fixed (SRDF/ACM or adapter change = decision for the operator).
- 12-04 later: mock (hucenrotia-ai, JTC 2.54.1) PASS 16/16 for the smoothed DiT send/hold (reference = Hermite within 8e-5 rad; positions-only =
  linear). New supervised real A/B tool tools/overshoot_ab_test.py (+ tools/test_overshoot_ab_test.py, 13 pass): one-joint 8-knot reversal,
  pwl vs smooth 0.4 vs smooth 0.8, results -> scan_results/overshoot_ab_20261204/results.csv. Mock found + fixed: smooth velocities shifted by
  one row (would have left a 0.5-0.8 deg offset on hardware), NaN velocity passed the still check, 2nd Ctrl-C could skip the hold, hold
  rejection not reported, joint-limit margin (5 deg) added (home pose j5 93.4 deg is 0.6 deg from the limit). DiT clients: spin thread joined
  at exit (was "terminate called" abort). NOT RUN ON THE REAL ARM yet (stack was down 12-04 03:xx).
  Collision check: at the parking pose (j5 93.4 deg, same pose 11-26/11-27/12-02) knife_c_wrist_camera vs link4 touches in CAD too
  (visual gap <0.3 mm from j5 >= 92 deg, 7 mm at 88, 14 mm at 85) -> real, not a model artifact: do NOT add an ACM entry; park with j5 <= ~85 deg.
- 12-04 03:31 REAL A/B (operator approved, at E-stop, knife off; left arm at home, joint5 +5 deg reversal, tools/overshoot_ab_test.py,
  results scan_results/overshoot_ab_20261204/results.csv + real_ab_j5.png): old positions-only goal: arm peaks 5.81 deg (0.8 deg past the
  turning point), 5.8 deg tracking error, settles 1.2 s after the plan ends; smooth 0.4: 0 overshoot, 0.48 deg error, settle 0.1 s (3.74 s);
  smooth 0.8: 0 overshoot, 0.75 deg error, settle 0.1 s (2.64 s). Driver was started as user unit rebel-left-driver-ab and stopped after.
- 12-04 operator: DiT clients (dit_real_rollout{,_cell}.py) default --max-joint-acc 0.4 -> 0.8 (real A/B: 0 overshoot at both). groot_ros_rollout.py terminal tool and the VLA hub stay at 0.4.
- 12-04 operator: run30 and run32 (executed 12-03, not logged) were FULL -> added to run_log.csv (up 1.0 mm inferred from the crossing depth; backup .bak_20261204). run31/33/34 stay none. Yesterday: run28,29,30,32,36,37 full; run31,33,34 none; run35 partial (half_back). Crossing depth below the top edge 1.4 (up 1.7) -> 3.0 (1.0) -> 3.3 (0.7) -> 3.6 (0.4) -> 4.3 mm (up -0.3).
- 12-04 planning speed: ~6 s of each ~8 s real plan = two 3.0 s waits creating a NEW GetPlanningScene helper node per probe fetch
  (DDS discovery on the cell). Fix in src box_h_cut_executor.cpp addMonitoredWorldObjects: one persistent helper node + client
  (lazy, own local executor, never on the main executor; reset after a timeout; no parameter services), INFO line
  "<probe>: get_planning_scene fetched in N ms". Built ONLY into build_step6/install_step6 (= install_step5 source + this; main install
  and install_step5 untouched; 276 gtests pass). Mock hucenrotia-ai (~/scene_fetch_20261204): all retained plans bit-identical old vs new
  (36 plans + run28), error paths (move_group stopped / frozen > 10 s) refuse cleanly and recover. Diff: scan_results/scene_fetch_20261204/.
  NOT YET RUN ON THE CELL: use `source install_step6/local_setup.bash` instead of install_step5 for the single-arm stack; the first fetch
  after a launch still pays discovery once. Same per-call node pattern left in startStateOverrideScene (~/plan_h_cut_from_state only).
- 12-04 05:52 scene-fetch fix ALSO IN THE MAIN install (operator: "put it on the main too"; lead, no stack running). Proof that nothing
  else changed: the pre-fix source (scan_results/scene_fetch_20261204/box_h_cut_executor.cpp.before) compiled with the main build's exact
  flags gives an object BIT-IDENTICAL to the main 11-30 07:26 object (md5 b26bdfaf...), and no other igus_rebel_moveit_config file is newer
  than that build -> the main rebuild = old main + the fix only (crossing hold was already in main since 11-30). colcon --symlink-install
  --packages-select igus_rebel_moveit_config (Release, 40 s), 276 gtests pass. Old binary + object: scan_results/scene_fetch_20261204/main_before/
  (MD5SUMS; restore = copy back to build/igus_rebel_moveit_config/). Dual stack: helper node /arm_<arm>/box_h_cut_executor_probe_scene,
  same /arm_<arm>/get_planning_scene service as before; the coordinator already had its own persistent scene client. Takes effect at the
  next stack start. install_step6 = same code (single-arm overlay); real-cell timing still unmeasured.
- 12-04 (in progress) scene-fetch v2: startStateOverrideScene (~/plan_h_cut_from_state, used by the dual coordinator for every job)
  now uses the same persistent helper (shared fetchMoveGroupScene); log "start state override: get_planning_scene fetched in N ms".
  In src; built ONLY into build_step7/install_step7 (276 gtests). Main install still = v1. Mock A/B on hucenrotia-ai running
  (~/scene_fetch_v2_20261204 there). Patch: scan_results/scene_fetch_20261204/scene_fetch_v2.patch.
- 12-04 (in progress) rotated box flat blade: root cause = reach at the tape-band start (needs yaw ~+36, knife_c_handpiece hits
  the carton from ~+22..25 box-relative) -> planner pitches the blade, the shared theta_p cap then forces down ~0; length-first
  chain ranking keeps the flat start (evidence + offline model: session scratchpad rotbox/). Operator chose levers "2 and 3":
  opt-in params left_parallel_max_theta_p_deg / left_parallel_max_pitch_deg / left_varying_rank_band_angle_first and
  left_varying_start_shallower_m (all default off) by builder (Sonnet); in src, built ONLY into build_step8/install_step8
  (283 gtests). Patch + .orig: scan_results/rotated_box_levers_20261204/. Mock re-plans of 12-03 runs 28-37 on hucenrotia-ai
  running (~/levers_20261204 there). NOT RUN ON THE CELL.
- 12-04 scene-fetch v2.1 IN THE MAIN install (lead; no stack running): v2 (startStateOverrideScene / ~/plan_h_cut_from_state also
  on the persistent helper) + reset of the helper after "not available" too. Mock hucenrotia-ai (~/scene_fetch_v2_20261204 there):
  single from_state/plan_h_cut 48 calls max diff 0.0; dual coordinator sequence plans same (<= 1.1e-4 rad = run-to-run noise);
  stopped/frozen move_group refuse cleanly; one helper node per executor; param list OK. Finding: after a SIGSTOP freeze of
  move_group > ~20 s the executor could keep saying "not available" until move_group restarts (OLD 26 %, v2 50 % of trials;
  DDS rediscovery, mock-only scenario) -> v2.1 recreates the helper after "not available" as the old per-call node did (not
  re-mocked; error path only). Main built from .before + scene_fetch_v2_1.patch ONLY (the lever files were swapped out for the
  build and restored; binary has no lever params), 276 gtests. Binaries: main_before/box_h_cut_executor (11-30), .v1 (05:52).
- 12-04 rotated box levers, mock CALIBRATED (hucenrotia-ai ~/levers_20261204/diff_cell/): the 12-03 single-arm launch loads
  src/dual_cut_bringup/config/arm_left_executor_overrides.yaml -> left_lateral_standoff_m 0.022 (+ toward -2.0 mm on runs 30-37,
  not in run_log.csv). With that, the unchanged executor reproduces all 16 run31 plan lines and runs 28-37 kept/angles 10/10.
  The 22 mm hover standoff leaves only the (tilt 0, pitch 30, yaw 30) start knot reachable on the CW box -> flat blade.
  Levers (NEW, default off = bit-identical 10/10), band-minimum down angle on runs 31-35 / 37:
  default 0-2.3 / 19.4; A (left_parallel_max_theta_p_deg 45, left_parallel_max_pitch_deg 30, left_varying_rank_band_angle_first
  true) >= 26.3 / 28.5, kept 80 / 100, full depth 6.0 mm, blade deviation ~30 (vs 41); AB1 (+ left_varying_start_shallower_m
  0.001) same angles, 1 mm shallower start, run33 90 mm; AB2 shortens run33 to 70 mm; B2 alone 12-17 deg; B4 too shallow (2 mm).
  Square boxes: 29/30/36 unchanged, run28 min 24.6 -> ~30. Overlay install_step8 (levers + scene-fetch v2.1, 283 gtests).
  NOT RUN ON THE CELL. Knots sit on the +-30 grid edge (theta_p up to 41.4).

## 2026-12-08 Side-cut dataset done; next plan (operator)
- Dataset: left 53 / right 50 cuts with a result (photos: 51 / 48 usable). 25 partial/none photos pixel-labelled (operator-verified in
  Label Studio, 127.0.0.1:8081, unit label-studio-sidecut). Share zip + report: scan_results/side_cut_dataset/share/side_cut_dataset_20261208.zip,
  report_20261208.html (make_share.py, make_report_html.py). Key finding: LEFT arm, box turned CLOCKWISE > 5 deg -> 10/23 full (43 %)
  vs 22/23 square or CCW > 5 deg (flat blade on CW boxes); angle-level changes did not fix failures; right arm 24/24 at toward 11-13 mm.
- NEXT (operator 12-08): (1) fit a LONGER knife blade and test only the weak case (left, CW-rotated boxes) and evaluate against the
  43 % baseline; (2) buy a new (powered) USB hub for recording, the camera connections are unstable.
- Before the longer-blade test: the TCP (xeg32_tool_tip offset in the URDF / blade collision geometry) must match the new blade, or
  every plan, depth limit and offset is off by the length change -> TCP pivot calibration (block v3 printed, parked) or a measured
  offset; re-check the photo pose (cut_view) for blade-in-view / collision; re-tune toward/up with the cut-start stop.
- Cheaper candidate for the same weak case, already built: rotated-box lever A (install_step8/9, default off, mock band-min angle
  0-2 -> >= 26 deg on runs 31-35, NOT RUN ON THE CELL). Worth a real A/B on CW boxes before/with the longer blade.
- New hub: the gripper cameras are picked by USB port path (config/*_gripper_camera.yaml) -> re-run gripper_camera_setup.py after
  re-cabling; the Gemini 305/336 need USB 3 bandwidth (one per port/controller if possible).
- Built 12-08: install_step9 (current src incl. top-cut stop middle_debug_stop_at_cut_start + levers + scene fetch), real untested.
