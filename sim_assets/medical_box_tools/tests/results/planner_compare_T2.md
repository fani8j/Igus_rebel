# T2 sample pick: MoveIt improved (C) vs cuMotion / cuRobo (D), previous planner (A) as reference (simulation only)

Generated 2026-12-03.  The first MoveIt contender B (OMPL, padding 0) was archived: it failed in Isaac (left tool hit the shelf, 655 own-checker violations) and showed random detours; its files are in `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/moveit_compare_20261203/archive_B_moveit_ompl/` (ARCHIVE.md); the 4-way report is there as `tests/results/planner_compare_T2_4way.md`.  Nothing was executed on a robot: MoveIt ran plan-only with mock_hardware (ROS domain 174, localhost only), cuRobo ran on the GPU in a separate python process, Isaac Sim 5.1 headless (domain 170, no ROS bridge).  All four plans were re-timed with the SAME S60 profile (vj = aj = 0.6, contact speeds, gates, events, interlock) by the exporter of `tools/export_plan_topdown_t2_parallel.py` (unchanged).

## Contenders

* **A previous planner** = `data/plans/topdown_T2_v7_single130_parallel_safe_S60_v_ext0.04.json` (own straight-joint-first transits, 15 mm margins, fixed seed; no change).
* **C MoveIt improved** = `..._safe_S60_moveit_v2.json` (new): Pilz PTP first, OMPL RRTConnect fallback, link padding 9 mm + world boxes inflated 6 mm, every candidate validated against the other arm (L0 vs right arm at home, R0 vs left arm at home, L6 vs the right arm + carton at 9 states of the extract sweep f = 0..1), N = 10 candidates per transit, best valid one by joint travel.
* **D cuMotion** = `..._safe_S60_cumotion.json` (new): **direct cuRobo MotionGen route** (see "Route"), one MotionGen per arm, joint goals identical to A, the other arm as world cuboids, activation distance 15 mm, N = 10 runs per transit, best by joint travel, the timed plan was accepted by the own checker on the first try.
* A, C and D use the SAME straight contact segments (MoveIt `/compute_cartesian_path` joint paths of `moveit_sample_pick_T2_paths.json`, identical TCP poses as the S60 plan, `min_fraction` 1.0); they differ ONLY in the three free-space transits L0 (left home -> stage), R0 (right home -> waiting pose S), L6 (left aside -> home) and their planner.

## Route used for cuMotion: direct cuRobo MotionGen (not the MoveIt plugin)

I read the installed plugin / node (ros-humble-isaac-ros-cumotion 3.2.7, `cumotion_planner.py` lines 290-340, 638-760) and did not launch it; it cannot do what this comparison needs:
1. **Joint goals are turned into a Cartesian pose goal** (`compute_kinematics(goal_state).ee_pose` -> `plan_single`): the IK branch of the S60 goals (wrist flips, `L6 -> home`) is then chosen by cuRobo, so "same goals as A" and the continuity to the straight segments (which start at the exact joint state) would be lost.
2. One `ee_link` / one 6-DOF cspace; the other arm is a locked pose of the XRDF / yml (not the start state of the request) and cannot be a moving obstacle or a second planned chain; the dual arm / gantry chain would need an XRDF per planned arm.
3. World = only the `collision_objects` of the request `planning_scene_diff` with a cache of 20 cuboids (98 objects here); spheres / the attached carton only through a separate action.
4. The sm_120 GPU works (curobo JIT-compiles its kernels, 200.5 s once; cache `/home/farhan/.cache_medicine_scratch/curobo_ext`), so the GPU is not the blocker; the semantic points above are.
Direct route: `ros-humble-curobo-core` 3.2.5 `MotionGen.plan_single_js` (joint-space goal, exact IK branch) = the planner library cuMotion is built on; same world (98 scene cuboids as oriented cuboids + 8 static robot parts), same goals.  Sphere model: own greedy cover of the URDF collision geometry (every sphere inside the mesh with radius = inscribed distance + 8 mm, so excess <= 8 mm; 556 / 585 spheres; cuRobo's own `fit_spheres_to_mesh` leaves 50-120 mm gaps).  Self-collision check is OFF in planning (it is not part of the own rules; the MoveIt validity below includes it).  A cuRobo CUDA-graph feature (graph-planner sample mask) returned random "in collision" for identical states on this GPU / JIT build and is disabled (eager path).

## Headline table (A reference, C, D; same S60 re-timing)

| | A previous (reference) | C MoveIt improved | D cuMotion (cuRobo) |
|---|---|---|---|
| carton lifted 50 mm / left arm home (plan clock, clamp gate wait ~0) | 29.4 / 30.6 s | 28.0 / 28.2 s | 28.9 / 29.0 s |
| pull start / clamp start | 13.5 / 19.3 s | 12.5 / 17.9 s | 13.3 / 18.8 s |
| transit duration L0 / R0 / L6 (S60 re-timed) | 4.60 / 6.13 / 5.89 s | 3.62 / 5.48 / 4.81 s | 4.46 / 5.00 / 4.79 s |
| joint travel L / R, all segments (sum of abs dq) | 24.5 / 11.1 rad | 20.4 / 10.1 rad | 20.1 / 9.7 rad |
| joint travel of the transits L0 / R0 / L6 | 7.36 / 7.76 / 9.42 rad | 5.59 / 6.80 / 7.03 rad | 5.61 / 6.35 / 6.77 rad |
| max joint excursion (range of one joint) L / R | 2.31 / 2.62 rad | 1.93 / 2.62 rad | 1.93 / 2.62 rad |
| TCP path length L / R, all segments | 4.57 / 1.95 m | 4.16 / 1.70 m | 4.10 / 1.65 m |
| TCP path L0 / R0 / L6 | 1.94 / 1.71 / 2.17 m | 1.79 / 1.45 / 1.91 m | 1.69 / 1.40 / 1.96 m |
| integrated squared jerk of the transits L0 / R0 / L6 (rad^2/s^5, x1e3) | 1712 / 651 / 1294 | 578 / 277 / 491 | 10 / 7 / 25 |
| own checker, 10 ms, 15 mm rules (violated samples) | 0 | 0 | 0 |
| MoveIt `/check_state_validity`, 98 objects, dt 0.04 s, padding 0 | 792 / 792 valid | 731 / 731 valid | 752 / 752 valid |
| Isaac nominal run | SUCCESS | SUCCESS | SUCCESS |
| Isaac: min SX / GR shelf-above clearance | 43.7 / 43.2 mm | 21.7 / 43.1 mm | 43.7 / 43.1 mm |
| Isaac: min SX neighbours / GR to other tool | 6.5 / 23.6 mm | 6.4 / 23.6 mm | 6.4 / 23.6 mm |
| Isaac: clamp force / carton rise / net pull | 23.1 N / 49.95 / 129.9 mm | 20.7 N / 49.92 / 129.9 mm | 22.5 N / 49.94 / 129.9 mm |
| Isaac: neighbour max displacement / tilt | 0.41 mm / 0.064 deg | 0.44 mm / 0.125 deg | 0.89 mm / 0.087 deg |
| Isaac: slip / tracking error max / effort ratio | 0.006 mm / 0.046 rad / 0.215 | 0.344 mm / 0.047 rad / 0.186 | 0.048 mm / 0.047 rad / 0.181 |

Jerk: the cuRobo paths are smooth optimised trajectories sampled every 20 ms, the OMPL / own paths are polylines, so the jerk numbers differ by two orders of magnitude (same measure for all: 50 Hz resample of the S60-timed q(t), cubic spline, integral of jerk^2).

## Planning time and repeatability (N = 10 per transit; same goals, same scene)

Planning time = the planner's own reported time (MoveIt `planning_time`; cuRobo `total_time`).  Cold = the very first call after process start (L0 only); warm = mean +- sd of the other 9.  C total = Pilz PTP (0.3 ms, always failed) + OMPL; the other-arm validation of C (state-validity calls outside MoveIt planning) is given in the note.

| contender | transit | success | cold s | warm mean +- sd s (min..max) | joint travel rad mean +- sd | TCP path m mean +- sd | planner duration s mean +- sd | note |
|---|---|---|---|---|---|---|---|---|
| C | L0 | 10/10 | 3.34 | 2.61 +- 0.42 (1.75..3.16) | 7.51 +- 1.46 | 1.805 +- 0.185 | 5.78 +- 1.84 | OMPL used 10, PTP used 0, PTP failed 10/10, validation 1 s per candidate |
| C | R0 | 10/10 | - | 1.62 +- 0.25 (1.26..2.05) | 7.85 +- 0.80 | 1.566 +- 0.079 | 6.61 +- 1.46 | OMPL used 10, PTP used 0, PTP failed 10/10, validation 1 s per candidate |
| C | L6 | 8/10 | - | 2.63 +- 0.55 (1.88..3.72) | 7.71 +- 0.53 | 2.020 +- 0.155 | 5.79 +- 0.51 | OMPL used 8, PTP used 0, PTP failed 10/10, validation 18 s per candidate |
| D | L0 | 10/10 | 1.30 | 0.26 +- 0.00 (0.26..0.26) | 5.62 +- 0.00 | 1.682 +- 0.002 | 5.91 +- 0.03 | cuRobo native @0.6, deterministic after the first run |
| D | R0 | 10/10 | - | 0.48 +- 0.30 (0.37..1.38) | 6.41 +- 0.02 | 1.396 +- 0.002 | 7.40 +- 0.07 | cuRobo native @0.6, deterministic after the first run |
| D | L6 | 10/10 | - | 1.63 +- 0.13 (1.48..1.96) | 7.09 +- 0.15 | 1.979 +- 0.011 | 6.91 +- 0.19 | cuRobo native @0.6, deterministic after the first run |
| A | L0 / R0 / L6 | fixed seed | not logged | not logged (exporter docstring: ~1 min for the L6 RRT alone) | 7.36 / 7.76 / 9.42 (the plan) | 1.94 / 1.71 / 2.17 | 4.60 / 6.13 / 5.89 (S60) | - |

Cold costs of D (one-time): curobo JIT of the sm_120 kernels 200.5 s (`/home/farhan/.cache_medicine_scratch/curobo_ext`), own sphere cover ~125 s (cached json), MotionGen build x2 4.9 s, first plan call 1.30 s (L0), then 0.26 s.  MoveIt cold: first C call (Pilz PTP + OMPL) 3.34 s (L0).

**cuRobo GPU memory**: torch peak allocated 1714 MB, reserved 2088 MB; `nvidia-smi` used 8259 -> 10577 MiB (+2318 MiB incl. the CUDA context; the GR00T server was untouched, ~8.0 GB before).

## Safety detail (own checker, 10 ms timeline; slack = clearance - limit in mm, min over the plan)

| rule (limit mm) | A (reference) | C | D |
|---|---|---|---|
| X.arm_arm (18) | +2.2 @ 14.3 s | +0.6 @ 13.3 s | +0.6 @ 14.1 s |
| X.tool_tool (13) | +8.2 @ 19.6 s | +9.4 @ 18.3 s | +9.2 @ 19.1 s |
| L.tool_cabinet (15) | +11.2 @ 1.8 s | +2.4 @ 2.3 s | +3.7 @ 2.8 s |
| R.tool_cabinet (15) | +28.0 @ 18.4 s | +1.9 @ 4.7 s | +3.6 @ 4.1 s |
| L.arm_cabinet (15) | +71.5 @ 29.0 s | +54.6 @ 25.4 s | +49.3 @ 27.0 s |
| R.arm_cabinet (15) | +51.9 @ 16.6 s | +51.7 @ 15.3 s | +51.7 @ 16.1 s |
| L.robot_stand (15) | +28.0 @ 0.0 s | +26.7 @ 0.0 s | +31.1 @ 29.0 s |
| R.robot_stand (15) | +34.0 @ 0.0 s | +33.6 @ 0.0 s | +35.9 @ 0.0 s |
| L.tool_neighbours (3) | +3.0 @ 12.4 s | +2.9 @ 11.2 s | +3.1 @ 12.3 s |
| L.tool_carton (18) | +1.6 @ 22.7 s | +1.4 @ 21.3 s | +1.4 @ 22.2 s |
| R.tool_carton (3) | +0.5 @ 18.9 s | +0.4 @ 16.4 s | +0.4 @ 17.3 s |

C and D keep a positive slack everywhere, but thin ones: tool - cabinet +2..4 mm (A: +11 / +28), arm - arm +0.6 mm (A: +2.2).

MoveIt padding sweep over the free-space transit windows (information, robot pairs only; the windows exclude the contact phases where the tool touches the neighbours by design): p_robot = 0..15 mm with the cabinet / stock / neighbour / target boxes inflated by 15 - p_robot mm: A, C, D = 0 states with a robot contact at EVERY setting incl. (15 mm, 0) (the archived B was flagged at all settings: 20 / 17 / 13 states, tool - shelves 3, 4, 5).  File `planner_compare_moveit_padding_all.json`.

## Padding of C: how it was found, and what it can and cannot do

The own rules are: 15 mm arm - world / tool - cabinet, 15 + 3 mm margin arm - arm, 3 mm tool - neighbours.  C therefore plans with link padding **9 mm on every robot link** (arm - arm 2 x 9 = 18 mm) and the cabinet / stock / neighbour / target boxes **inflated by 6 mm** (arm - world 9 + 6 = 15 mm); the right finger links - target are ACM-allowed for R0 only (the waiting pose S is 3.5 mm from the carton by design, rule 3 mm) and the carton attached to the right gripper may touch the stock for L6.  Check of the choice: A (which satisfies the own rules by construction) has 0 robot-pair contacts at (9, 6) and up to (15, 0) in the transit windows, the archived B was flagged.  **Observation:** in this MoveIt build the link padding is not applied to self-collision pairs: the L6 start state with the right arm at f = 1 has a true surface distance of 2.9 mm between `arm_left_link3` and `arm_right_motor5` (trimesh, 30000 samples per body) but `/check_state_validity` stays valid with 30 mm padding.  So the arm - arm margin of C does not come from the padding but from the validation against the other arm's sweep and from the own checker; the padding is a robot - world margin (its effect on robot - world pairs was not tested separately from the world inflation).

The straight joint move (Pilz PTP) collides for all three transits (`planner_compare_straight_joint_check.json`: 26 / 56, 38 / 77 and 274 / 504 path states in collision: tool and gripper vs the shelves, L6 also vs the right gripper), so C always fell back to OMPL (10 / 10 PTP failures with PLANNING_FAILED per transit).  OMPL is not seedable through `/plan_kinematic_path`, so the fixed seed was replaced by best-of-10 by joint travel (the transits vary by 1.0-1.5 rad of joint travel between runs).  2 of the 10 L6 candidates hit `arm_left_link5` - `arm_right_gripper_base` at some extract state and were rejected.

## cuRobo configuration of D (what "activation distance matches the 15 mm rules" means here)

* **Activation distance 15 mm** (`collision_activation_distance`; world cuboids and static robot parts); the other arm's cuboids are inflated by a further 3 mm (arm - arm rule 15 + 3).  With 10 mm the first exported plan violated the own rules (`L.tool_cabinet` 10 samples, `R.tool_cabinet` 9 samples), with 15 mm the first timed plan passed with 0 violations; the runs of the 10 mm setting are kept as `planner_compare_D_runs_act010.json`.  The sphere cover has up to 8 mm excess and 0-8 % uncovered surface samples on the tool meshes, so 15 mm is a model value, not an exact clearance: measured slack of D is +3.6 mm (tool - cabinet) .. +0.6 mm (arm - arm).
* MotionGen: trajopt horizon 64 steps (32 failed for L6: TRAJOPT_FAIL 10 / 10; 64 works), 4 graph + 4 trajopt seeds, `time_dilation` 0.6, acceleration limit 5.24 rad/s^2, interpolation dt 0.02 s, trajopt first with graph fallback, joint goals; per-arm model (6 DOF), lift / sliders / fingers locked at the plan values.
* Other arm: L0 vs the right arm at home, R0 vs the left arm at home; L6 vs the right arm + carton at f = 0.50 .. 0.72 of the extract (the S60 schedule has f = 0.64 at the start of L6).  f = 1 cannot be included: the model clearance of the L6 start state to the right arm is below the activation distance for f > 0.75 (the true distance is 2.9 mm at f = 1; the own union planner relies on the schedule here too).  The timed plan was validated by the own checker (dense, true time coupling) = 0 violations on the first candidate combination; the exporter would have tried up to 12 combinations.
* Cartesian contact segments: not planned by cuRobo (its linear-constraint mode is not used); they are the shared MoveIt Cartesian paths.

## Mismatches / honest notes

1. **Contender B archived**: the first MoveIt export (OMPL, padding 0, one other-arm snapshot) failed in Isaac (left tool hit the shelf, 3.3 mm SX clearance, 655 own-checker violations) and showed random detours (OMPL transits vary +-1 rad between runs); it also had a retrace artifact in R0 (planned to S, goal appended at the pre pose).  Files: `archive_B_moveit_ompl/` in the video folder.
2. The task asked for MoveIt `/check_state_validity` "min clearances": that service returns only valid / invalid and contact depths; the clearance numbers above are the own checker's (point model) and the padding sweep.  The own checker's clearances are point-to-point between surface samples and therefore optimistic by up to ~10 mm versus true surface distances (the L6 start example above: the point model passes where the true distance is 2.9 mm at f = 1).
3. A is the operating plan (`..._v_ext0.04.json`), not `..._safe_S60.json`, as in the first comparison.
4. The planning statistics of C for R0 / L6 were collected while the first development run of the cuRobo planner ran on the same PC (nice 19; the D statistics ran alone), so C's R0 / L6 times may be slightly inflated; The planning time of A is not logged.
5. C and D are one sample of 10 candidates per transit (best valid by joint travel), so their Isaac result is a single nominal run each (as for A); no pose-error sweep, no repeat.  D's Isaac neighbour displacement (0.89 mm) is twice C's (0.44 mm); not investigated.
6. The MoveIt cumotion plugin was judged from its source and configuration and not run (no XRDF built).  D is therefore cuRobo MotionGen, not "the cuMotion ROS node"; the planner core is the same.
7. Variance: cuRobo is deterministic after the first call in this setup (L0 sd 0.004 rad); MoveIt OMPL varies by about +-1 rad of joint travel per run, so a single OMPL run is a lottery (C therefore takes the best valid of 10).

## Commands

```
# MoveIt stack (domain 174, tests/results/moveit_vs_previous_T2.md) then:
nice -n 19 python3 tools/planner_compare_moveit_v2.py --stage padding --padding-sweep 0,3,6,9,12,15
nice -n 19 python3 tools/planner_compare_moveit_v2.py --stage plan_C --n 10 --p-robot-mm 9
nice -n 19 python3 tools/planner_compare_export.py --which C
# cuRobo (never together with Isaac):
TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext nice -n 19 python3 tools/planner_compare_curobo.py --n 10 --activation 0.015
nice -n 19 python3 tools/planner_compare_export.py --which D --iterate
nice -n 19 python3 tools/moveit_sample_pick.py --check-only --plan data/plans/topdown_T2_v7_single130_parallel_safe_S60_{moveit_v2,cumotion}.json --out tests/results/planner_compare_moveit_check_{moveit_v2,cumotion}.json
ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1 nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_parallel_preseat.py --plan topdown_T2_v7_single130_parallel_safe_S60_{moveit_v2,cumotion}.json --record --video-dir "<VDIR>" --out sim_compare_{moveit_v2,cumotion}.json
nice -n 19 python3 tools/planner_compare_report.py ; python3 tools/compose_planner_compare_video.py
```

## Files

New: `tools/planner_compare_lib.py`, `planner_compare_moveit_v2.py`, `planner_compare_curobo.py`, `planner_compare_export.py`, `planner_compare_report.py`, `curobo_planner.py`, `curobo_robot_cfg.py`, `compose_planner_compare_video.py`; plans `data/plans/..._safe_S60_moveit_v2.json`, `..._safe_S60_cumotion.json`; results `tests/results/planner_compare_*.json|md`, `sim_compare_moveit_v2.json`, `sim_compare_cumotion.json`; JIT cache and sphere cover under `/home/farhan/.cache_medicine_scratch/` (`curobo_ext`, `curobo_spheres_v7.json`).  Changed (own, untracked): `tools/moveit_sample_pick.py` (`parallel_check(..., windows=)` for the padding calibration).  Videos in `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/moveit_compare_20261203/`: `planner_compare_T2.mp4` (1920x1080, 43.2 s, 2.8 MB), `planner_compare_T2_pull_moment.png`, `planner_compare_T2_table.png`, and the Isaac renders `parallel_T2_safe_S60_{moveit_v2,cumotion}_{3q,side,head,tiled}.mp4`.
