# Reproducing the shelf-pick results (Isaac Sim 5.1 + MoveIt mock)

All commands run from `sim_assets/medical_box_tools/` unless noted. Grasp options, targets and pass checks: `GRASP.md`. Simulation only; nothing here talks to a real robot.

**Safety:** every terminal sets an unused `ROS_DOMAIN_ID` and `ROS_LOCALHOST_ONLY=1` (the real robot uses domain 11). The Isaac
tests force domain 170 themselves (`tests/isaac_common.py`) and enable no ROS bridge. Run heavy jobs with `nice -n 19`, at most 4 workers.
Stop jobs by their own PID / process group, never with `pkill -f` or `killall`.

## 0. What has to exist on this machine

| Item | Where | Used by |
|---|---|---|
| Isaac Sim 5.1.0 | `/home/farhan/isaac-sim/` (`python.sh`, `isaac-sim.sh`) | all `tests/*.py` |
| D200 + dual-arm USD | `usd/d200/` (in this repo, 15 MB; the operator's `d200_with_dual_arm` zip, unchanged) | `usd/d200_dual_arm_medical.usda` |
| Stocked cabinet USD | `sim_assets/medical_boxes/usd/medicine_cabinet_filled.usda` (in this repo) | both cabinet scenes |
| Robot description + MoveIt config | main repo `/home/farhan/igus_rebel_ros2/src/rebel_medicine_grasp_{description,moveit_config}` (commit `1e6dd4b`) | URDF for kinematics, MoveIt check |
| System Python 3.10 with PyKDL, urdf_parser_py, trimesh, scipy, numpy | `/usr/bin/python3` (ROS Humble) | `tools/*.py` |
| ffmpeg | `/usr/bin/ffmpeg` | `--record` videos |

### Scratch build of the medicine-grasp packages and the URDF (once)

Built out of tree so the main repo's `build/` and `install/` are not touched:

```bash
source /opt/ros/humble/setup.bash
source /home/farhan/igus_rebel_ros2/install/setup.bash        # igus_rebel_description, rebel_dual_arm_stand_description
cd /home/farhan/.cache_medicine_scratch
colcon build --symlink-install --parallel-workers 4 \
  --base-paths /home/farhan/igus_rebel_ros2/src/rebel_medicine_grasp_description \
               /home/farhan/igus_rebel_ros2/src/rebel_medicine_grasp_moveit_config \
  --build-base build --install-base install
source install/setup.bash
xacro /home/farhan/igus_rebel_ros2/src/rebel_medicine_grasp_description/urdf/rebel_medicine_grasp.urdf.xacro \
  include_ros2_control:=false > medicine.urdf
```

`tools/robot_kin.py` reads `/home/farhan/.cache_medicine_scratch/medicine.urdf` (constant `URDF_PATH`). Rebuild it after any URDF change.

## 1. Test 1: tools only (kinematic carriers, no arms)

```bash
PY=/home/farhan/isaac-sim/python.sh
nice -n 19 $PY tests/test_cabinet_grasp.py --mode front   --targets all --shots            # baseline, all targets
nice -n 19 $PY tests/test_cabinet_grasp.py --mode topdown --targets all --shots
nice -n 19 $PY tests/test_cabinet_grasp.py --mode front   --targets T5 --variants vac35,squeeze,lat2,tilt3   # sensitivity checks
python3 tests/summarize_cabinet.py
```

Add `--record` for MP4s (`--video-dir` to choose where; keep videos on the external drive).
Results: `tests/results/cabinet_grasp_<mode>.json`. Each full mode takes about 25 min.
`tests/run_all.sh` runs these plus the USD load / tool / calibration tests (`QUICK=1` skips the cabinet runs).

## 2. Robot placement and joint plans (plain Python, no Isaac)

```bash
nice -n 19 python3 tools/reach_maps.py                                          # IK reach maps -> data/reach_maps.npz (only after URDF changes)
nice -n 19 python3 tools/parking_study.py --modes front --workers 3 --out amr_parking_front.json
python3 tools/export_plan.py --parking tests/results/amr_parking_front.json --mode front   # -> data/plans/front_<T>.json
```

`parking_study.py` picks the robot position, lift height and slider positions per target, with clearance checks.
`--modes topdown` reproduces the "no feasible pose" result; `tools/topdown_diag.py` gives the per-pose diagnosis.
The committed `data/plans/*.json` are the plans behind the report, so this step can be skipped.

## 3. Test 2: full robot in Isaac Sim

```bash
nice -n 19 /home/farhan/isaac-sim/python.sh tests/test_cabinet_grasp_robot.py --mode front \
  --targets T3,T4,T5,T6,T7,T8,E1 --record          # --header adds the old top info bar to the videos
python3 tests/summarize_robot.py                   # -> tests/results/cabinet_grasp_robot_summary.md
python3 tests/make_highlight_reel_robot.py         # highlight reel + stills
```

Results: `tests/results/cabinet_grasp_robot_front.json`. Videos (3/4, side, head camera, tiled) go to
`/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/robot_20261015/` by default.
Physics is the same with and without `--record`.

## 4. Shelves 1 and 2: closest attempt

```bash
python3 tools/closest_attempt.py --targets T1,T2          # -> tests/results/unreachable_closest.json, data/plans/closest_T{1,2}.json
python3 tools/closest_attempt.py --targets T1,T2 --whatif # how much more lift travel would be needed
# the two videos can run in parallel, each on its own domain:
CLOSEST_DOMAIN=174 nice -n 19 /home/farhan/isaac-sim/python.sh tests/test_closest_attempt.py --target T1 --record
CLOSEST_DOMAIN=175 nice -n 19 /home/farhan/isaac-sim/python.sh tests/test_closest_attempt.py --target T2 --record
```

## 5. MoveIt check (mock hardware, plan only)

Terminal A, MoveIt:

```bash
export ROS_DOMAIN_ID=172 ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash
source /home/farhan/igus_rebel_ros2/install/setup.bash
source /home/farhan/.cache_medicine_scratch/install/setup.bash
nice -n 19 ros2 launch rebel_medicine_grasp_moveit_config medicine_grasp.launch.py \
  hardware_protocol:=mock_hardware add_medicine_shelf:=false      # add use_rviz:=true to watch
```

Terminal B, same four setup lines, then:

```bash
ros2 control list_hardware_components      # must show mock_components/GenericSystem
python3 tools/moveit_confirm.py --parking tests/results/amr_parking_front.json --mode front \
  --targets T3,T8 --out tests/results/moveit_confirm_front.json
```

The script loads the cabinet into the planning scene and plans every transit (OMPL) and straight move
(`compute_cartesian_path`, fraction must be 1.0). Trajectory execution is off by default in this launch.

## 5b. MoveIt: sample pick of the S60 operating plan (T2, plan only, mock hardware)

The cabinet, its neighbouring cartons and the target as MoveIt collision objects, and the first sample pick (T2 = `accuforce_029`, plan `data/plans/topdown_T2_v7_single130_parallel_safe_S60.json`) planned segment by segment
(OMPL for transits, `/compute_cartesian_path` for the straight moves, fraction must be 1.0), then the whole timeline of both arms checked with `/check_state_validity`. Nothing is executed. Uses the SAME installed
`rebel_medicine_grasp_moveit_config` as section 5 (it is only read) plus the new launch file `launch/medicine_grasp_v7.launch.py`, which loads the robot model of the plan,
`/home/farhan/.cache_medicine_scratch/medicine_v7.urdf` (suction tool v7 meshes; NOT the v5-tilted `angled/medicine_angled_40.urdf`, whose TCP lies 41 mm higher at the press pose), and splices in the `<ros2_control>` block.
Check first that the cell is not in use (`ps -eo pid,cmd | grep ros2_control_node` must be empty) and that your ROS domain is unused (`ros2 node list` empty).

Terminal A, MoveIt (mock, plan only):

```bash
export ROS_DOMAIN_ID=174 ROS_LOCALHOST_ONLY=1
source /opt/ros/humble/setup.bash
source /home/farhan/igus_rebel_ros2/install/setup.bash
source /home/farhan/.cache_medicine_scratch/install/setup.bash
nice -n 19 ros2 launch "$PWD/launch/medicine_grasp_v7.launch.py" hardware_protocol:=mock_hardware      # add use_rviz:=true to watch
```

Terminal B, same four setup lines, then:

```bash
nice -n 19 python3 tools/moveit_sample_pick.py --padding-mm 6,8,12      # about 1 min -> tests/results/moveit_sample_pick_T2.{json,md}; add --rviz to publish the paths (DisplayTrajectory)
```

Scene: 15 `cabinet_<part>` boxes, 68 individual `neighbour_<carton>` boxes (shelf 2: 4 each side of the target; shelves 1 and 3: all within 100 mm), 14 lumped `stock_s<shelf>_<n>` blocks, `target_carton` (98 objects, listed in the .md).
Allowances are scoped per segment (suction tool <-> target for the press, the 5 mm decompression, the pull and the 5 mm lift-off after the vent; finger links <-> target from the clamp on; the target is attached to the
tool for the pull and to the gripper for clamp / extract / lift), each with a negative control run without it. `--padding-mm` adds information-only sweeps with padded robot links.
Stop everything with Ctrl-C in terminal A (record the PID / process group of what you start; never kill by name).

## 6. E2 (carton at the wall) study

```bash
python3 tools/e2_study/e2_first.py    # where the straight approach first hits the wall / trim
python3 tools/e2_study/e2_yaw.py      # tool variants and the minimum approach yaw
```

Write-up: `tests/results/e2_longer_tool_study.md`. The scripts have the box-3d worktree path hard-coded.

## 7. Pump simulation and report

```bash
cd ../../cad/medical_box_tooling_v1
python3 vacuum_sim/pump_sim.py                 # -> vacuum_sim/data/, vacuum_sim/renders/
cd report && python3 pack_models.py            # rebuilds media/models.js from the tool STLs
V="/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/robot_20261015"
cp "$V"/{highlights_robot,front_T5_tiled,front_T1_closest_tiled}.mp4 media/   # videos are not in git
xdg-open medicine_shelf_pick_report.html
```

## Watching a test live (`--gui`)

`tests/test_cabinet_grasp_robot.py` and `tests/test_closest_attempt.py` take `--gui`: the Isaac Sim window opens, the camera starts at
the same 3/4 view as the videos, the run plays at real time and the step captions are printed in the terminal.

```bash
nice -n 19 /home/farhan/isaac-sim/python.sh tests/test_cabinet_grasp_robot.py --mode front --targets T5 --gui
nice -n 19 /home/farhan/isaac-sim/python.sh tests/test_closest_attempt.py --target T1 --gui
```

- The window appears after about 15 s and the run starts by itself once the scene is loaded. A T5 run takes about 4 min in total.
- Orbit with Alt + left mouse, pan with the middle mouse, zoom with the wheel (or right mouse + WASD to fly). Do not press Stop/Play in the toolbar while a test runs.
- At the end the final pose stays on screen until you close the window (`--gui-close` exits by itself instead).
- With several targets, each one's final pose is shown for `--gui-hold` seconds (default 3) before the next starts.
- `--gui-speed 0.5` plays at half speed. Playback cannot be faster than the physics: on a busy CPU it runs slower than real time.
- The physics is the same as headless (the window is only redrawn between physics steps). Results go to separate files
  (`cabinet_grasp_robot_<mode>_gui.json`, `unreachable_closest_run_<T>_gui.json`), so the headless results are not overwritten.
- `--gui` cannot be combined with `--record`.

## Looking at a scene in the Isaac Sim GUI

```bash
export ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1
/home/farhan/isaac-sim/isaac-sim.sh
# File > Open: sim_assets/medical_box_tools/usd/cabinet_robot_test_scene.usda (full robot)
#           or usd/cabinet_grasp_test_scene.usda (tools only)
```

This is for looking only. The tests move the robot to each target's position at run time and apply extra physics
settings (`apply_d200_physics_settings()`), so pressing Play in the GUI does not reproduce a test run.

## 5c. Planner comparison (MoveIt improved C vs cuMotion/cuRobo D; A = reference)

MoveIt stack as in 5b (domain 174, plan only), then `tools/planner_compare_moveit_v2.py --stage plan_C --n 10 --p-robot-mm 9` and `tools/planner_compare_export.py --which C`; cuRobo (never together with Isaac, `TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext`): `tools/planner_compare_curobo.py --n 10 --activation 0.015`, `tools/planner_compare_export.py --which D --iterate`; checks `tools/moveit_sample_pick.py --check-only --plan ...`; Isaac `tests/study_parallel_preseat.py --plan ... --record`; then `tools/planner_compare_report.py` and `tools/compose_planner_compare_video.py`. Full command list: `tests/results/planner_compare_T2.md`. Contender B (first MoveIt OMPL export, padding 0) was archived (failed Isaac, random detours): `.../videos/moveit_compare_20261203/archive_B_moveit_ompl/ARCHIVE.md`; `tools/export_plan_topdown_t2_moveit.py` is kept as a library and needs `--write-b` to regenerate it.

## Wrist + head camera video of the C vs D comparison, and scan-then-pick (T2)

Needs a working NVIDIA driver (Isaac Sim, cuRobo). Never run Isaac Sim and cuRobo at the same time.

```bash
VDIR="/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/moveit_compare_20261203"
# Task A: Isaac nominal runs with the left wrist (Gemini 305, 1280x800) + head (Gemini 336 real K) cameras; physics unchanged (results identical to sim_compare_{moveit_v2,cumotion}.json)
for v in moveit_v2 cumotion; do
  ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1 nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_parallel_preseat.py \
    --plan topdown_T2_v7_single130_parallel_safe_S60_$v.json --record --views wrist,head --head-real-k --clean --tag _cam --video-dir "$VDIR" --out sim_compare_${v}_cam.json
done
nice -n 19 python3 tools/compose_planner_compare_cameras.py          # -> $VDIR/planner_compare_T2_cameras.mp4 (+ title / pull-moment / table stills)

# Task B, workflow per pick: DB gives the shelf LEVEL -> wrist scan of that level (2 poses; 3 for level 1) -> stand-in detector + spine_pose_converter (calibrated wrist) -> estimate
#   -> 0.2 m refinement stop of the S60 plan placed at the estimate -> refined estimate -> camera_correction (fail closed) -> S60 pick.   Results: tests/results/scan_pick_T2.{md,json}
# 1. scan poses (CPU): candidates, selection, projected coverage
nice -n 19 python3 tools/scan_pose_search.py --levels 3,4,5,6 --n 3000 --workers 3 --xc=-0.35,0.35 --D=0.28,0.50 --pitch=-12,12 --yaw=-12,12 --min-ok-frac 0.45 --min-slack-mm 5 --out tests/results/scan_pick/cands_ik_levels_3_6.json
nice -n 19 python3 tools/scan_pose_search.py --fk --levels 1,2 --n 800000 --workers 3 --lift=-0.6235,-0.45 --min-ok-frac 0.05 --min-slack-mm 5 --out tests/results/scan_pick/cands_fk_levels_1_2.json
nice -n 19 python3 tools/scan_pose_select.py --cands tests/results/scan_pick/cands_ik_levels_3_6.json,tests/results/scan_pick/cands_fk_levels_1_2.json --min-slack-mm 15 --orders "1,3,4,5,6,2" --out tests/results/scan_pick/scan_design.json
#    (the level-2 pair used for T2 = tests/results/scan_pick/scan_design_T2.json; all levels = scan_design_all_levels.json)
nice -n 19 python3 tools/scan_pick_report.py
# 2. cuRobo transits (GPU, never with Isaac) and the nominal plan
TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext nice -n 19 python3 tools/scan_pick_cuplan.py --design tests/results/scan_pick/scan_design_T2.json --out tests/results/scan_pick/scan_transits_T2.json --n 8
nice -n 19 python3 tools/scan_pick_plan.py --design tests/results/scan_pick/scan_design_T2.json --transits tests/results/scan_pick/scan_transits_T2.json --name scan_T2_S60_cumotion --out-check tests/results/scan_pick/scan_plan_check_T2.json
# 3. Isaac renders (domain 170): all-level nominal scans + head frame, level-2 scans with the parking error
ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1 nice -n 19 /home/farhan/isaac-sim/python.sh tests/vision_sim_isaac.py --requests <req_scan.json> --out-dir <dir> --tex-dir tests/results/vision_sim/boards --plan topdown_T2_v7_single130_parallel_safe_S60_cumotion.json --warmup 40
nice -n 19 python3 tools/scan_pick_verify_renders.py --data-dir <dir> --design tests/results/scan_pick/scan_design_all_levels.json --out-dir tests/results/scan_pick --out tests/results/scan_pick/render_verification.json
# 4. closed loop: scan estimate (10 calibration seeds) -> refinement renders (Isaac, as 3.) -> refined estimate -> corrected plans + own checker in the true world
nice -n 19 python3 tools/scan_pick_vision.py estimate_scan --data-dir <dir> --out tests/results/scan_pick/vision_scan_est.json --requests tests/results/scan_pick/req_refine.json
nice -n 19 python3 tools/scan_pick_vision.py estimate_refine --data-dir <refine dir> --scan tests/results/scan_pick/vision_scan_est.json --out tests/results/scan_pick/vision_refined.json
nice -n 19 python3 tools/scan_pick_closedloop.py --refined tests/results/scan_pick/vision_refined.json --design tests/results/scan_pick/scan_design_T2.json --transits tests/results/scan_pick/scan_transits_T2.json --out tests/results/scan_pick/closedloop_plans.json --write-plans 4,5,6,8,9
# 5. MoveIt validity (stack on domain 174 as in section 5), nominal and the true-world plans
ROS_DOMAIN_ID=174 ROS_LOCALHOST_ONLY=1 nice -n 19 python3 tools/moveit_sample_pick.py --check-only --plan data/plans/topdown_T2_v7_single130_parallel_scan_T2_cl_s5_true.json --out tests/results/scan_pick/moveit_check_scan_T2_cl_s5.json
# 6. Isaac physics + recording (nominal, and closed loop with the displaced cabinet), then the video
ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1 nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_parallel_preseat.py --plan topdown_T2_v7_single130_parallel_scan_T2_cl_s5.json --perturb=-6,4,-1.0,0 --perturb-about spine \
    --record --views 3q,wrist,head --clean --head-real-k --no-tiled --save-frames-dir tests/results/scan_pick/isaac_closedloop_s5 --tag _rec --video-dir "$VDIR" --out sim_scan_pick_T2_closedloop_s5.json
nice -n 19 python3 tools/compose_scan_pick_video.py --plan topdown_T2_v7_single130_parallel_scan_T2_cl_s5.json --result tests/results/sim_scan_pick_T2_closedloop_s5.json --video-base parallel_T2_scan_T2_cl_s5_rec --out "$VDIR/scan_pick_T2_cameras.mp4" --title "..."
```

### Frontal linear scan sweep (design only, CPU, no Isaac / GPU / ROS; nice 19, 2 workers)
```bash
nice -n 19 python3 tools/scan_frontal_sweep.py --method a --workers 2 --out tests/results/scan_pick/frontal_sweep_search_a.json
nice -n 19 python3 tools/scan_frontal_sweep.py --method b --levels 5,6 --workers 2 --lift-step 0.1 --sliders=-0.26,-0.22,-0.18,-0.14,-0.10,-0.06,-0.02 --out tests/results/scan_pick/frontal_sweep_search_b.json
nice -n 19 python3 tools/scan_frontal_sweep.py --method c --levels 1,2,3,4 --workers 2 --lift-step 0.05 --D 0.25,0.30,0.35,0.40,0.45,0.50 --dz=-0.09,-0.06,-0.03,0.0,0.03,0.06,0.09,0.12 --sliders=-0.2,-0.1,-0.006 --out tests/results/scan_pick/frontal_sweep_search_c2.json
nice -n 19 python3 tools/scan_frontal_report.py --out tests/results/scan_pick/frontal_sweep_design.json     # -> tests/results/scan_pick_frontal_sweep_design.md (hand written from it)
```

### Frontal scan: AMR shift, cuRobo plans (CPU + cuRobo only; no Isaac / MoveIt)
```bash
for sh in 0.15 0.17 0.18 0.20; do SCAN_SHIFT=$sh nice -n 19 python3 tools/scan_frontal_sweep.py --method c --levels 2 --workers 2 --lift-step 0.05 --D 0.40,0.45,0.50 --dz=0.0,0.03,0.06 --sliders=-0.2,-0.1,-0.006 --out tests/results/scan_pick/frontal_shift_L2_$sh.json; done
nice -n 19 python3 tools/scan_frontal_plan.py prep --levels 2,3,4,5,6                      # stations, dense sweep samples, hop lists
for lv in 2 3 4 5 6; do TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext nice -n 19 python3 tools/scan_frontal_cuplan.py --hops tests/results/scan_pick/frontal_L${lv}_hops.json --out tests/results/scan_pick/frontal_L${lv}_transits.json --n 5; done   # GPU, >= 4 GB free
nice -n 19 python3 tools/scan_frontal_plan.py assemble --levels 3,4,5,6,2                  # -> data/plans/..._scan_frontal_L{3..6}.json, ..._scan_frontal_T2_S60_cumotion.json + frontal_L*_plan_check.json
```

### Shelf sections: scan + pick per section (levels 2-6 x left / middle / right, 15 sections)
Report `tests/results/shelf_sections/shelf_sections.md`, data `tests/results/shelf_sections/` (`sections.json` = cartons, design, results per section).  Each level is split into thirds of its carton x span (viewer facing the cabinet, +X = viewer's right); per section the AMR is shifted
along the cabinet X axis (rigid shift of the whole robot, standoff + heading unchanged, only modelled), the arm scans from a frontal station and picks the section's middle carton from the SAME AMR pose (T2 S60 / cuRobo parallel pick pipeline with the target and the lateral AMR parameter overridden;
the arms follow the carton by their sliders, left slider never below -0.113 m = the Isaac stand stop).  CPU stages with `nice -n 19`, <= 4 workers; cuRobo and Isaac never at the same time; every command with `ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1`.
```bash
cd sim_assets/medical_box_tools
export ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1; source /opt/ros/humble/setup.bash
nice -n 19 python3 tools/shelf_sections.py sections                           # carton ids per section -> tests/results/shelf_sections/sections.json
# 1. design (CPU): AMR shift candidates in order of |shift|; scan station search + pick base plan (RRT) + parallel S60 plan + cuRobo hop list per section (resumable, ~1-2 h with 3 workers)
nice -n 19 python3 tools/shelf_sections_run.py design --workers 3
# 2. cuRobo transits (GPU, >= 4 GB free, never with Isaac)
nice -n 19 python3 tools/shelf_sections_run.py cuplan
# 3. combined plans home -> scan station -> refinement stop -> pick -> lift 50 mm + dense own checker (CPU)
nice -n 19 python3 tools/shelf_sections_run.py assemble --workers 3
# 4. Isaac Sim physics, headless, one instance at a time (waits for >= 6 GB free GPU memory, stops at load average > 10); wrist + head frame of every scan station -> tests/results/shelf_sections/frames/<tag>/
nice -n 19 python3 tools/shelf_sections_run.py isaac                           # -> tests/results/shelf_sections/isaac_L<level>_<section>.json
# 5. report (sections.json + shelf_sections.md)
python3 tools/shelf_sections_run.py report
# one section by hand, e.g. level 3 middle:  tools/shelf_sections_run.py design --levels 3 --sections middle ; cuplan / assemble / isaac with the same flags
```
Notes for a re-run: the design stage computes `home_slider_limits.json` itself (`tools/shelf_sections.py homelimits`); `design --levels 6 --sections left --first-carton 1` continues a section with the neighbour cartons; L4 right needed its L6 hop re-planned with a larger activation distance (copy `hops/L4_right.json`, set `\"activation\": 0.022` on hop L6, run `tools/shelf_sections_cuplan.py --plan topdown_T2_v7_single130_parallel_shelfsec_L4_right_rrt.json --hops <copy> --out tests/results/shelf_sections/transits/L4_right.json`, then `assemble --force`); the L2 stations were re-selected once with the final station ranking (delete `transits/L2_*.json`, `design` keeps the scan files, `cuplan`, `assemble --force`, `isaac --force`).
Single stages: `tools/shelf_sections.py scan` (scan search per section + shift), `tools/shelf_sections_pick.py base|par` (pick plan of one carton at one shift), `tools/shelf_sections_cuplan.py`, `tools/shelf_sections_plan.py hops|assemble`.  The plan flag `shelf_sections` makes `tests/study_parallel_preseat.py` use the plan's own target carton.

#### Shelf sections: HOME -> scan (capture) pose videos (no pick, no AMR driving)
One clip per section (`tests/results/shelf_sections/videos/scan_pose/L<l>_<s>.mp4`, 1920x1080, 30 fps, real time): 1 s at HOME, the planned home -> scan station move (arm, lift, slider and timing of the section plan), the scan pose held 2 s after arrival (capture = the plan's `scan_capture` event), then the clip ends.  The robot stands at the section's AMR position from the first frame (plan `cabinet_to_world`).  Kinematic replay (joint positions are set every frame, cartons are not touched; robot contacts are counted in `json/<tag>.json`).  Views: outside 3/4, left wrist camera, head camera (real Gemini 336 intrinsics); `stills/<tag>.png` = the capture moment.  L6 left has no pick plan: its scan-only plan (cuRobo hop A + dense own checker, same rules) is built by `tools/shelf_sections_scanpose_l6left.py`.
```bash
cd sim_assets/medical_box_tools; export ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1; source /opt/ros/humble/setup.bash
# L6 left scan-only plan (CPU prep, GPU cuRobo with no Isaac running, CPU assemble + dense check)
nice -n 19 python3 tools/shelf_sections_scanpose_l6left.py prep            # [--skip N to start with a lower ranked station]
D=tests/results/shelf_sections/videos/scan_pose/L6_left
TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext nice -n 19 python3 tools/shelf_sections_cuplan.py --plan $PWD/$D/model_plan.json --hops $D/hops.json --out $D/transits.json --n 5
nice -n 19 python3 tools/shelf_sections_scanpose_l6left.py assemble       # -> $D/plan_scanonly.json, plan_result.json
# Isaac Sim, headless, ONE instance at a time (waits for >= 6 GB free GPU memory and load average <= 10); then the combined video with a 1 s title card per level
nice -n 19 python3 tests/render_scan_poses_batch.py render                 # [--levels 3 --sections left --force]
nice -n 19 python3 tests/render_scan_poses_batch.py combine                # -> scan_pose_all.mp4
# one section by hand
nice -n 19 /home/farhan/isaac-sim/python.sh tests/render_scan_poses.py --plan topdown_T2_v7_single130_parallel_shelfsec_L3_left.json --tag L3_left     # [--still-only] [--cam-height / --cam-back / --cam-side]
```

