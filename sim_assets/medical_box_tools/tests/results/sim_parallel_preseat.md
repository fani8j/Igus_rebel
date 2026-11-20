# Study A: parallel pre-seat of the right gripper while the left suction arm approaches, presses and pulls (Isaac Sim 5.1 + kinematic dense two-arm check, simulation only)

## Verdict

**Running both arms on one clock cuts the pick from ~43 s + dwells (sequential plan) to 26.5 s with the unchanged speed scales and to 14.9 s with faster transits, extract and lift: all Isaac pass checks OK, no unexpected contact, dense two-arm clearance check (10 ms, all pairwise rules + 3 mm margin) clean. 14.9 s = both arms at home -> carton clamped and lifted 50 mm (the left arm is home at 16.8 s); that plan ("F") is: both joint transits at 100 % of the real ReBeL limits (0.785 rad/s, 5.24 rad/s^2; sim tracking error 0.078 rad, flagged > 0.05), pull 65 mm/s after a 30 mm breakaway at 50 mm/s (max pad tension 0.93 N, limit 5.8 N, 2x margin 2.9 N), extract 100 mm/s, lift 0.8 s, descent / approach within 20-25 mm of the carton at 20 mm/s, vacuum gate 0.5 s, clamp confirm 0.3 s, vent dwell 0.3 s. The right gripper cannot wait at the pre pose (arm-arm 7.4 mm < 15 mm during the left press/pull): the lowest waiting pose is 25 mm above it, from where it descends (~82 mm) while the left is already pulling and the carton slides out between its open fingers (3.5 mm per side); critical path = left L0 + L0b + L1 (6.1 s) + gate 0.5 s + pull 2.4 s -> clamp (finger push speed 10 mm/s, 1.05 s to 20 N) + confirm + vent 0.65 s -> extract 1.8 s -> lift 1.0 s. A pull at constant 80 or 100 mm/s makes the pad detach in the first 14-18 mm (Isaac), a constant 65 mm/s works, an 80 mm/s pull works with a 50 mm/s breakaway (14.7 s). 14.9 s is only valid in the simulator: the real arm has only been run at lower speeds, the pad model has no leakage, and several segments exceed the 0.05 rad tracking-error flag; the conservative alternatives are 26.5 s (current scales) and 16.7 s (100 % transits, 50 mm/s pull / extract, validated pull speed). A2 (straddle gate at the neighbours' spines) is geometrically infeasible (the finger column hits the board above: best stop gap 20.8 mm vs 1-3 mm needed), so it was not run; study B has the same geometry and was not run either.**

## Variants (plan = dense synchronous check, Isaac = physics)

| variant (name = suffix of the plan / result file) | plan: carton lifted 50 mm [s] | plan: left arm home [s] | Isaac: lifted incl. clamp-gate wait [s] | Isaac result | max pad tension [N] (limit 5.8, 2x margin 2.9) | max joint tracking error [rad] | segments above 0.05 rad | max effort / drive limit | dense-check violations |
|---|---|---|---|---|---|---|---|---|---|
| cons: sequential-plan speeds, arms in parallel | 26.5 | 29.3 | 26.5 | PASS | 0.94 | 0.058 | left:L3 pull, right:R4 extract | 0.21 | 0 |
| mid: joint transits 80 %, pull / extract 80 mm/s | 17.7 | 19.8 | 20.7 | FAIL | 1.34 | 0.072 | left:L0 home->stage, right:R0 home->waiting pose, left:L3 pull, right:R4 extract, left:L6 ->home | 0.24 | 0 |
| fast: joint transits 100 %, pull / extract 100 mm/s | 14.6 | 16.5 | 17.6 | FAIL | 1.35 | 0.078 | left:L0 home->stage, right:R0 home->waiting pose, left:L0b stage->pre, left:L3 pull, right:R4 extract, left:L4c aside 120 mm, left:L6 ->home | 0.25 | 0 |
| transits 100 %, pull / extract 50 mm/s | 16.7 | 17.2 | 16.7 | PASS | 0.93 | 0.078 | left:L0 home->stage, right:R0 home->waiting pose, left:L0b stage->pre, left:L3 pull, right:R4 extract, left:L4c aside 120 mm, left:L6 ->home | 0.25 | 0 |
| transits 100 %, pull / extract 65 mm/s | 15.5 | 16.7 | 15.5 | PASS | 1.13 | 0.078 | left:L0 home->stage, right:R0 home->waiting pose, left:L0b stage->pre, left:L3 pull, right:R4 extract, left:L4c aside 120 mm, left:L6 ->home | 0.25 | 0 |
| B: transits 100 %, pull 65, extract 100, descent 100 mm/s | 14.8 | 16.7 | 14.8 | PASS | 1.13 | 0.078 | left:L0 home->stage, right:R0 home->waiting pose, left:L0b stage->pre, left:L3 pull, right:R4 extract, left:L4c aside 120 mm, left:L6 ->home | 0.25 | 0 |
| C: pull 80 (first 30 mm at 50), extract 100 | 14.7 | 16.6 | 14.7 | PASS | 0.93 | 0.078 | left:L0 home->stage, right:R0 home->waiting pose, left:L0b stage->pre, left:L3 pull, right:R4 extract, left:L4c aside 120 mm, left:L6 ->home | 0.25 | 0 |
| transits 100 %, pull 50, extract 100 | 15.3 | 17.2 | 15.3 | PASS | 0.93 | 0.078 | left:L0 home->stage, right:R0 home->waiting pose, left:L0b stage->pre, left:L3 pull, right:R4 extract, left:L4c aside 120 mm, left:L6 ->home | 0.25 | 0 |
| F (best): transits 100 %, pull 65 (first 30 mm at 50), extract 100 | 14.9 | 16.8 | 14.9 | PASS | 0.93 | 0.078 | left:L0 home->stage, right:R0 home->waiting pose, left:L0b stage->pre, left:L3 pull, right:R4 extract, left:L4c aside 120 mm, left:L6 ->home | 0.25 | 0 |

Cycle time = from both arms at home (t = 0) until the 50 mm lift of the clamped carton has finished (the left arm is still returning home at that moment; "left arm home" is the later time).

## Best variant `fast_v_pull0.065_v_ext0.1_pull_slow_mm30`: timeline (Gantt-like, one clock)

| start [s] | who | segment | end [s] | duration [s] | tool speed [mm/s] |
|---|---|---|---|---|---|
| 0.0 | gripper | pre-open fingers to the straddle gap | - | - | - |
| 0.0 | left | L0 home->stage | 2.82 | 2.82 | - |
| 0.0 | right | R0 home->waiting pose | 3.73 | 3.73 | - |
| 2.82 | left | L0b stage->pre | 4.04 | 1.22 | 120 |
| 4.04 | left | L1 approach | 6.09 | 2.05 | 20 |
| 6.29 | suction | vacuum on | 11.17 | 4.89 | - |
| 6.59 | left | L3 pull | 8.98 | 2.40 | 65 |
| 7.09 | right | R1 descent to grasp pose | 9.72 | 2.64 | 20 |
| 9.82 | gripper | clamp (push 10 mm/s) | - | - | - |
| 11.47 | left | L4a retract 30 mm | 12.15 | 0.68 | 100 |
| 12.07 | right | R4 extract | 13.92 | 1.84 | 100 |
| 12.15 | left | L4c aside 120 mm | 13.20 | 1.05 | 150 |
| 13.2 | left | L6 ->home | 16.79 | 3.59 | - |
| 14.12 | lift | lift 50 mm | 14.92 | 0.80 | - |

### Dwells / gates in the timeline

| where | what | seconds | note |
|---|---|---|---|
| press -> pull | vacuum gate | 0.5 | press at 6.09 s, pull at 6.59 s (>= 0.5 s) |
| pull end -> clamp start | settle | 0.15 |  |
| clamp start -> force confirmed | finger push 10 mm/s + force build-up (plan 1.05 s) | 1.05 | the Isaac run gates on the measured finger force >= 20 N |
| clamp confirm | dwell | 0.3 | >= 0.3 s |
| vent -> retract/extract | vent dwell | 0.3 | suction off, nothing moves |
| extract end -> lift | settle | 0.2 |  |

Key times: press 6.09, close 6.29, pull 6.59, pull_end 8.98, seat 3.73, desc0 7.09, clamp0 9.82, clamp_end 10.87, vent 11.17, ret0 11.47, desc_end 9.72, aside_end 13.20, aside_mid 12.68, left_home 16.79, extract0 12.07, extract_end 13.92, lift0 14.12, lift_end 14.92, cycle 14.92 (s).

### Isaac result of `fast_v_pull0.065_v_ext0.1_pull_slow_mm30`

| step | result | values |
|---|---|---|
| 1_press | OK | compression_mm [0.27175399009138346, 0.30456739477813244, 0.33621274633333087]; carton_pushed_back_mm 4.312; travel_past_contact_mm 4.616 |
| 2_vacuum | OK | status Closed; gripped ['/World/Cartons/Shelf_02/accuforce_029']; gate_s 0.500 |
| 3_pull | OK | carton_disp_mm 133.389; carton_net_disp_from_rest_mm 129.479; status Closed; monitor_tripped None; monitor_max_pad_tension_N 0.933; coaxial_limit_per_pad_N 5.800; neighbour_disp_mm 0.008; neighbour_tilt_deg 0.004; carton_yaw_tilt_deg 0.021; arm_joint_err_max_rad_during_pull 0.058; pull_speed_mm_s 65.000 |
| 4a_approach | OK | carton_shift_mm 1.485; neighbour_disp_mm 0.008; gripper_carton_contacts_before_clamp 0 |
| 4b_clamp | OK | gap_mm 15.978; gap_error_mm -0.022; carton_shift_during_close_mm 0.624; finger_effort_N 21.873; force_gate_wait_s 0.000 |
| 5_release_after_clamp | OK | status Open; carton_shift_mm 0.079; max_tilt_x_so_far_deg 0.022 |
| 6_extract | OK | carton_travel_mm 148.423; gripper_travel_mm 148.552; slip_mm 0.146; carton_lift_max_mm 0.644; neighbour_disp_mm 0.317; neighbour_tilt_deg 0.094; carton_rotation_deg 0.239; carton_rear_end_y_mm 40.762; shelf_front_edge_y_mm 50.000; arm_joint_err_max_rad 0.076; extract_speed_mm_s 100.000 |
| 7_lift50 | OK | carton_rise_mm 49.906; slip_mm_total 0.147; carton_rotation_deg 0.246; carton_rotation_final_deg 0.246 |
| 8_left_home | OK | max_joint_dev_from_home_rad 0.006; carton_shift_since_lift_mm 0.000 |

* success: **True**, unexpected contacts: `{}`; neighbour max displacement 0.317 mm, tilt 0.094 deg; carton max rotation 0.25 deg
* min clearance (sim hull points) mm: `{'SX.shelf_above': 43.7, 'SX.shelf_below': 35.1, 'SX.walls_trim_back': 33.5, 'SX.neighbours': 6.4, 'GR.shelf_above': 43.2, 'GR.shelf_below': 184.2, 'GR.walls_trim_back': 206.4, 'GR.neighbours': 51.6, 'GR.to_other_tool': 13.7, 'ARM.shelf_above': 75.5, 'ARM.shelf_below': 138.4, 'ARM.walls_trim_back': 86.4, 'ARM.neighbours': 72.8}`
* tracking error per arm / segment (rad): right:R0 home->waiting pose 0.078, left:L0 home->stage 0.078, left:L6 ->home 0.078, right:R4 extract 0.076, left:L4c aside 120 mm 0.061, left:L0b stage->pre 0.059, left:L3 pull 0.058, left:L1 approach 0.041, left:hold after L6 0.040, right:hold after R0 0.027, right:hold after R4 0.022, right:R1 descent to grasp pose 0.021, left:L4a retract 30 mm 0.019, left:hold after L3 0.015, left:hold after L1 0.012
* effort / drive limit per arm / segment (max over joints): right:R0 home->waiting pose 0.25, right:hold after R1 0.18, right:R4 extract 0.18, left:L6 ->home 0.18, right:R1 descent to grasp pose 0.17, left:L0 home->stage 0.16, right:hold after R0 0.16, right:hold after R4 0.16

Carton states (CoM, sim time):

| state | t [s] | y mm | z mm | tilt about edge deg | total rot deg |
|---|---|---|---|---|---|
| start (after settle) | 0.0 | 195.0 | 600.0 | 0.00 | 0.00 |
| pulled, suction on | 9.1 | 65.5 | 600.3 | 0.02 | 0.02 |
| gripper in place (before clamp) | 9.8 | 64.0 | 600.3 | 0.02 | 0.02 |
| clamped | 11.2 | 64.2 | 600.3 | 0.02 | 0.12 |
| suction off (gripper clamped) | 11.5 | 64.2 | 600.3 | 0.02 | 0.13 |
| extracted | 14.0 | -84.2 | 600.6 | 0.04 | 0.24 |
| lifted 50 mm | 15.2 | -87.6 | 650.2 | 0.04 | 0.25 |

Videos: `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113/parallel_T2_fast_v_pull0.065_v_ext0.1_pull_slow_mm30_video_3q.mp4`, `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113/parallel_T2_fast_v_pull0.065_v_ext0.1_pull_slow_mm30_video_side.mp4`, `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113/parallel_T2_fast_v_pull0.065_v_ext0.1_pull_slow_mm30_video_head.mp4`, `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113/parallel_T2_fast_v_pull0.065_v_ext0.1_pull_slow_mm30_video_tiled.mp4`

## Pre-seat height and dense two-arm clearances

Static arm-arm clearance (mm, rule 15 mm) between the left arm at every sample of its approach (L1) / pull (L3) and the right arm waiting at pre70 + up (up = vertical rise above the pre pose, which is 70 mm above the grasp pose along the tool axis):

| up mm | L1 approach | L3 pull |
|---|---|---|
| 0 | 7.4 | 7.4 |
| 5 | 9.8 | 9.8 |
| 10 | 13.7 | 13.7 |
| 15 | 18.1 | 18.1 |
| 20 | 20.7 | 22.8 |
| 25 | 22.6 | 25.2 |
| 30 | 25.5 | 27.8 |

So the right gripper cannot wait at the pre pose (7.4 mm < 15 mm) or lower: the lowest waiting pose that keeps arm-arm >= 15 mm (+ 3 mm synchronisation margin = 18 mm) is **25 mm above the pre pose** (95 mm along the tool axis / ~82 mm of straight-line descent to the grasp pose). A pre-seat AT the grasp pose (fingers straddling the carton from the start) is excluded by the same rule: left tool / arm vs right gripper 6.6 mm / 4.4 mm during the left approach.

Minimum clearances of the dense synchronous check (10 ms samples, all pairwise rules, both arms moving; margin +3 mm on arm-arm / tool-tool / left-tool-carton): 

| rule | min slack mm over the rule | at t [s] | left segment | right segment |
|---|---|---|---|---|
| C.carton_amr | 277.6 | 13.92 | L6 ->home | idle |
| C.carton_stand | 183.5 | 13.92 | L6 ->home | idle |
| C.carton_static | 0.2 | 10.88 | idle | idle |
| L.arm_blocks | 57.6 | 6.09 | idle | idle |
| L.arm_cabinet | 71.5 | 15.8 | L6 ->home | idle |
| L.arm_carton | 57.1 | 6.09 | idle | idle |
| L.robot_amr | 339.2 | 2.82 | L0b stage->pre | R0 home->waiting pose |
| L.robot_stand | 27.7 | 0.0 | L0 home->stage | R0 home->waiting pose |
| L.tool_cabinet | 11.1 | 1.11 | L0 home->stage | R0 home->waiting pose |
| L.tool_carton | 2.7 | 12.41 | L4c aside 120 mm | R4 extract |
| L.tool_neighbours | 3.0 | 6.09 | idle | idle |
| R.arm_blocks | 58.0 | 9.73 | idle | idle |
| R.arm_cabinet | 51.9 | 8.09 | L3 pull | R1 descent to grasp pose |
| R.arm_carton | 109.1 | 12.19 | L4c aside 120 mm | R4 extract |
| R.robot_amr | 433.8 | 13.92 | L6 ->home | idle |
| R.robot_stand | 35.1 | 0.0 | L0 home->stage | R0 home->waiting pose |
| R.tool_cabinet | 28.0 | 8.51 | L3 pull | R1 descent to grasp pose |
| R.tool_carton | 0.5 | 9.45 | idle | R1 descent to grasp pose |
| R.tool_neighbours | 48.5 | 9.73 | idle | idle |
| X.arm_arm | 3.5 | 6.09 | idle | idle |
| X.tool_tool | 0.5 | 8.66 | L3 pull | R1 descent to grasp pose |

## A2 straddle gate: geometry (not run in Isaac)

Carton T2 220 x 250 x 16 mm, headroom to the board above 9.0 mm, board front edge y = 50 mm, neighbour spines y = 70 mm, open gripper gap 23 mm (3.5 mm per side), stop bar 4 mm above the carton top. For each tilt the TCP is pushed in until the tool is 3 mm from the neighbours / until the board above is >= 15 mm (and >= 1 mm) away:

| tilt deg | at 3 mm from the spines: clearance to the board above mm | finger front y at board >= 15 mm: stop gap to the spines mm | finger front y at board >= 1 mm: stop gap mm |
|---|---|---|---|
| -45 | 0.0 | 56.1 | 36.5 |
| -30 | 0.0 | 49.1 | 31.0 |
| -15 | 0.0 | 40.9 | 26.7 |
| 0 | 0.0 | 34.3 | 20.3 |
| 15 | 0.0 | 22.6 | 7.0 |
| 30 | 0.7 | 20.8 | 4.6 |
| 45 | 0.0 | 32.9 | 8.0 |
| 60 | 0.0 | 35.0 | 21.0 |

## Study B (right arm holds the neighbours) and A2: not run, geometry

**A2 (open fingertips 1-3 mm in front of the neighbours' spines) is not feasible.** Geometry (tools/straddle_gate_geometry.py, `sim_straddle_gate_geometry.json`): the open gripper (gap 23 mm = 3.5 mm per side around the 16 mm carton, stop bar 4 mm above the carton top so the carton can pass under it) is pushed in until its fingers are 3 mm from the neighbour blocks (finger front face at y = 67 mm, spines at y = 70 mm). At that position the tool touches the board above (clearance 0.0 mm, rule 15 mm) (<= 0.7 mm) for EVERY tilt from -45 to +60 deg and both rolls: the carton has only 9 mm of headroom under the board (front edge y = 50 mm), but the finger columns / feet stand 14.5 .. 21.5 mm above the carton top edge and the column is as long as the finger (56 mm; the foot 40 mm), so everything of the gripper above 9 mm must stay at y <= 35 mm (50 - 15 rule) while the fingertips must reach y = 67 mm; the tilt can only shift the upper part by about 36 mm x sin(tilt) (9 mm at +15 deg). The deepest position that keeps the board >= 15 mm away leaves the fingers 20.8 mm (tilt +30 deg) / 22.6 mm (+15 deg) in front of the spines (best over -45 .. +60 deg: 20.8 mm); keeping the board only >= 1 mm away gives 4.6 mm (+30 deg) / 7.0 mm (+15 deg), still not the required 1-3 mm and with a 1 mm margin to the board (the AMR parking error is 2-5 mm). Fingers 21 mm in front of the spines cannot act as stops for neighbours that move < 5 mm. Study B (gripper pressed lightly against / just in front of the two neighbours' spines) needs the same fingertip position (any hold on the spines is at y = 67-70 mm) and closed fingers would also cover the target's own spine, so B is infeasible for the same reason and was not run in Isaac; no side-force runs were made (the neighbour-drag data of study 2 stay the reference: 0 N no drag, >= 1 N drags the neighbours with the carton).

## Mismatches / caveats

* Cycle target: the first brief asked for 20-30 s (met by parallelism alone: 26.5 s); the updated target was 15 s (met: 14.9 s, 14.7 s with an 80 mm/s pull); both are sim numbers.
* "Pre-seat above" is not close to the carton: the right gripper waits 25 mm above the pre pose (95 mm along the tool axis from the grasp pose, ~82 mm of descent) because arm-arm clearance with the left arm is 7.4 mm at the pre pose and 18 mm at +15 mm / 20 mm at +25 mm during the left approach / press. The descent is started during the pull (when the dense check allows it) and is on the critical path by ~0.7 s.
* A2 and B not run in Isaac (geometry infeasible, numbers above); no neighbour side-force runs (the brief asked for them only for A2 / B).
* Speeds: all free-space transits (L0, R0, L6) at 100 % of the joint limits, per joint 0.785 rad/s and 5.24 rad/s^2 (planner caps the L-inf joint step; Cartesian segments 100 % velocity / 50 % acceleration, i.e. 2.62 rad/s^2; waypoint direction changes of the RRT paths are not smoothed, so finite-difference accelerations are higher). Extract at 100 mm/s runs joint 3 at exactly 0.785 rad/s. Lift joint: cosine ease 0.8 s (peak 98 mm/s = 33 % of 0.3 m/s, peak 0.39 m/s^2 = 77 % of 0.5 m/s^2, both numbers are the placeholder limits of the lift joint). Fingers: close at 40 mm/s, push at 10 mm/s per finger (catalog maximum, cannot be raised).
* Tracking error flags (> 0.05 rad, sim drive lag): L0 / R0 / L6 0.078, extract 0.076, aside 0.061, L0b 0.059, pull 0.058; effort peak 25 % of the drive limit (right joint 2 during R0), nothing above 50 %. The conservative plan "cons" has pull 0.058 and extract 0.052 flagged as well (the sequential study 3 had 0.058 too).
* Pull at 80 mm/s constant (variant mid, 100 mm/s variant fast) fails in Isaac: the Surface Gripper opens after 14-18 mm although the physical pad monitor never trips (max tension 1.35 N); the stage of the pull where it opens is the breakaway from the row. The fix used (30 mm at 50 mm/s) was found empirically; the real pad / carton friction may differ.
* Clamp: the plan clock stops until the measured finger force >= 20 N (gate); with a 23 mm straddle gap the force is reached 1.05 s after the clamp starts (finger push speed 10 mm/s per finger is the LEHF20 catalog maximum), which is 1.05 s of the critical path. The plan uses this measured time (no gate wait in the final runs).
* The extract at 100 mm/s ends with the carton rear end 7-8 mm in front of the shelf edge (planned 12 mm) because of the 0.076 rad tracking lag; the lift starts 0.2 s later and the arm has caught up.
* The kinematic dense check uses the repository's hull-point collision model (not FCL / MoveIt) with +3 mm margins on arm-arm, tool-tool and left-tool-carton; the tool moves at most 1.5 mm per 10 ms sample (150 mm/s aside move), which those margins cover. The left home transit (RRT, 137 samples) is valid for any progress of the right extract (union of 5 right / carton states), so it is conservative; the left retract goes 30 mm back and 120 mm aside in cabinet -X (away from the right arm).
* The tilt (+15 deg), grasp point (42.5 mm behind the pulled spine), pull 130 mm, stop and sliders are unchanged from topdown_T2_v7_single130.json; joint paths are re-timed copies of it (the right and left joint paths were not re-planned except the new left retract / home transit and the 25 mm rise).
* Videos exist for the best variant only (F): 3q / side / head / tiled mp4 in the videos directory; the result card at the end of the video lasts 2 s.

## Reproduce

```
cd sim_assets/medical_box_tools
nice -n 19 python3 tools/export_plan_topdown_t2_parallel.py --variants cons,mid,fast   # plans + dense check (~3 min), writes tests/results/sim_parallel_plan_export.json
nice -n 19 python3 tools/straddle_gate_geometry.py
nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_parallel_preseat.py --plan topdown_T2_v7_single130_parallel_fast.json --record
python3 tests/study_report_parallel.py parallel --runs cons,mid,fast --best fast
```
