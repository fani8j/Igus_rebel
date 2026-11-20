# Tolerance-first variant W of the parallel T2 pick (Isaac Sim 5.1 + dense kinematic check, simulation only)

## Verdict

**Wide fingers (14 mm per side, full-stroke 20 mm per side also passes the dense check) with the last descent after the pull cost +2.3 s (17.2 s instead of 14.9 s; 16.9 s with a two-stage close, 19.1 s with a 50 mm/s pull and extract) and remove the slide-phase failures of plan F (the open fingers never touch the sliding carton any more, even with 2-4 mm lateral error; yaw about the AMR origin up to 0.25 deg now passes in Isaac where F failed at 0.1 deg; yaw 1 deg about the target spine passes in Isaac and in the kinematic check; height -1 .. +4 mm passes, F only 0 .. +2), but the lateral tolerance does NOT improve: the clamp centres the carton on the gripper, so a lateral error e pushes the carton sideways by about e while its rear 120 mm are still in the row (slot 0.5 mm) and drags the neighbours: 2 mm already gives 3.4 mm neighbour displacement (limit 3 mm), 3 mm 3.3 mm, 6 mm 8.7 mm. Closing in two stages (fast to 3.5 mm per side, then push) changes nothing (carton shift 3.5 vs 3.8 mm at 3 mm lateral); the gripper has one mimic-coupled finger drive, so closing one finger first is not possible. Realistic band of W: lateral about +-1.5 mm, yaw about the AMR origin +-0.25 deg (< 0.5: pads miss the spine), local yaw +-1 deg, depth +-1.5 mm (press criterion, +-5 mm if 0 .. 9 mm pad preload is acceptable), height -1 .. +4 mm. Limits now: lateral = clamp push inside the row (Isaac); in the kinematic rule check the left suction tool vs the neighbours (6.0 mm nominal, 3 mm rule) fails at lateral 4 mm / yaw 0.25 deg about the origin and touches at lateral 6 mm / yaw 0.5 deg; a larger lateral tolerance needs either a re-measurement of the pulled carton before the clamp (camera on the spine, re-centre the gripper) or lateral compliance of the gripper, not wider fingers.**

## Plans (dense two-arm check clean for every row: 0 violations at 10 ms)

| variant | finger margin per side mm | cycle: lifted 50 mm [s] | left arm home [s] | Isaac nominal | dense-check violations |
|---|---|---|---|---|---|
| F: 3.5 mm per side, descends during the pull | 3.5 | 14.92 | 16.79 | PASS | 0 |
| W: 14 mm per side, final descent after the pull (pull 65, extract 100) | 14.0 | 17.19 | 19.07 | PASS | 0 |
| W two-stage close (fast to 3.5 mm per side, then push) | 14.0 | 16.88 | 18.75 | PASS | 0 |
| W at the validated 50 mm/s pull / extract | 14.0 | 19.05 | 19.56 | PASS | 0 |
| W gap scan: 20 mm per side (full stroke) | 20.0 | 17.34 | 19.22 | not run (plan + dense check only) | 0 |
| W gap scan: 16 mm per side | 16.0 | 17.24 | 19.12 | not run (plan + dense check only) | 0 |
| W gap scan: 12 mm per side | 12.0 | 17.14 | 19.02 | not run (plan + dense check only) | 0 |
| W gap scan: 10 mm per side | 10.0 | 17.09 | 18.97 | not run (plan + dense check only) | 0 |
| W gap scan: 8 mm per side | 8.0 | 17.04 | 18.92 | not run (plan + dense check only) | 0 |

## Timeline of W (nominal, one clock)

| start [s] | who | segment | end [s] | duration [s] | tool speed [mm/s] |
|---|---|---|---|---|---|
| 0.0 | gripper | pre-open fingers to the straddle gap | - | - | - |
| 0.0 | left | L0 home->stage | 2.82 | 2.82 | - |
| 0.0 | right | R0 home->waiting pose | 3.73 | 3.73 | - |
| 2.82 | left | L0b stage->pre | 4.04 | 1.22 | 120 |
| 4.04 | left | L1 approach | 6.09 | 2.05 | 20 |
| 6.29 | suction | vacuum on | 13.45 | 7.16 | - |
| 6.59 | left | L3 pull | 8.98 | 2.40 | 65 |
| 6.79 | right | R1a descent S -> pre pose | 7.45 | 0.66 | 60 |
| 9.28 | right | R1b descent to grasp pose | 11.40 | 2.12 | 20 |
| 11.5 | gripper | clamp (push 10 mm/s) | - | - | - |
| 13.75 | left | L4a retract 30 mm | 14.43 | 0.68 | 100 |
| 14.35 | right | R4 extract | 16.19 | 1.84 | 100 |
| 14.43 | left | L4c aside 120 mm | 15.48 | 1.05 | 150 |
| 15.48 | left | L6 ->home | 19.07 | 3.59 | - |
| 16.39 | lift | lift 50 mm | 17.19 | 0.80 | - |

| where | what | seconds | note |
|---|---|---|---|
| press -> pull | vacuum gate | 0.5 | press at 6.09 s, pull at 6.59 s (>= 0.5 s) |
| pull end -> clamp start | settle | 0.3 |  |
| clamp start -> force confirmed | finger push 10 mm/s + force build-up (plan 1.65 s) | 1.65 | the Isaac run gates on the measured finger force >= 20 N |
| clamp confirm | dwell | 0.3 | >= 0.3 s |
| vent -> retract/extract | vent dwell | 0.3 | suction off, nothing moves |
| extract end -> lift | settle | 0.2 |  |

Key times: press 6.09, close 6.29, pull 6.59, pull_end 8.98, seat 3.73, descb0 9.28, desc0 6.79, clamp0 11.50, clamp_end 13.15, vent 13.45, ret0 13.75, desc_end 11.40, aside_end 15.48, aside_mid 14.95, left_home 19.07, extract0 14.35, extract_end 16.19, lift0 16.39, lift_end 17.19, cycle 17.19 (s).

## Comparison F vs W

| | plan F | plan W (14 mm per side) |
|---|---|---|
| cycle, carton lifted 50 mm (plan = Isaac, no gate wait) | 14.9 s | 17.2 s (two-stage close 16.9 s, 50 mm/s pull / extract 19.1 s) |
| Isaac nominal | PASS | PASS (also two-stage and 50 mm/s variants) |
| lateral | < 2 mm: fingers rub from 2 mm, neighbours 6.2 mm at 4 mm | about +-1.5 mm: no finger contact, but clamp push gives neighbours 3.4 mm at 2 mm, 3.3 at 3 mm, 8.7 at 6 mm |
| yaw about the AMR origin (1 deg = 15 mm at the shelf) | < 0.1 deg (rub), 0.25 deg short pull | +-0.25 deg passes, 0.5 deg fails (vacuum misses the spine) |
| yaw about the target spine | not tested in Isaac (kinematic: fails the 3 mm finger rule from 0.25 deg) | +-1 deg passes (Isaac 1 deg, kinematic 1 deg) |
| depth | +-1.5 mm press criterion (pick completes at +-5 mm) | same (the press is the same left-arm step; combo case fails only the press criterion) |
| height | 0 .. +2 mm (-2: lift 47.9 mm) | -1 .. +4 mm (-2: lift criterion; kinematic: stop bar 4 mm above the carton, rule 3 mm) |
| limiting check | finger gate (3.5 mm per side) and clamp push | clamp push inside the row (lateral), left tool vs neighbours 6.0 mm nominal (kinematic), stop bar height (vertical) |

## Kinematic dense check, W (pure rules, 20 ms)

| lat mm | depth mm | yaw deg (about) | height mm | rules | first violation | contact |
|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 0 | 0.0 | PASS | - | no |
| 2.0 | 0.0 | 0 | 0.0 | PASS | - | no |
| -2.0 | 0.0 | 0 | 0.0 | PASS | - | no |
| 4.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.9 mm (left approach / press) | no |
| -4.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.9 mm (left approach / press) | no |
| 6.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours |
| -6.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | no |
| 8.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours |
| -8.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours |
| 0.0 | 0.0 | 0.25 (origin) | 0.0 | FAIL | L.tool_neighbours 2.9 mm (left approach / press) | no |
| 0.0 | 0.0 | 0.25 (spine) | 0.0 | PASS | - | no |
| 0.0 | 0.0 | -0.25 (origin) | 0.0 | FAIL | L.tool_neighbours 2.8 mm (left approach / press) | no |
| 0.0 | 0.0 | -0.25 (spine) | 0.0 | PASS | - | no |
| 0.0 | 0.0 | 0.5 (origin) | 0.0 | FAIL | L.tool_neighbours 2.8 mm (left approach / press) | L.tool_neighbours |
| 0.0 | 0.0 | 0.5 (spine) | 0.0 | PASS | - | no |
| 0.0 | 0.0 | -0.5 (origin) | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours |
| 0.0 | 0.0 | -0.5 (spine) | 0.0 | PASS | - | no |
| 0.0 | 0.0 | 1.0 (origin) | 0.0 | FAIL | L.tool_neighbours 2.9 mm (left approach / press) | L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | 1.0 (spine) | 0.0 | PASS | - | no |
| 0.0 | 0.0 | -1.0 (origin) | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | -1.0 (spine) | 0.0 | PASS | - | no |
| 0.0 | 2.0 | 0 | 0.0 | PASS | - | no |
| 0.0 | -2.0 | 0 | 0.0 | PASS | - | no |
| 0.0 | 5.0 | 0 | 0.0 | PASS | - | no |
| 0.0 | -5.0 | 0 | 0.0 | PASS | - | no |
| 0.0 | 0.0 | 0 | 2.0 | PASS | - | no |
| 0.0 | 0.0 | 0 | -2.0 | FAIL | R.tool_carton 2.9 mm (left retract / home) | no |
| 0.0 | 0.0 | 0 | 4.0 | PASS | - | no |
| 0.0 | 0.0 | 0 | -4.0 | FAIL | R.tool_carton 2.9 mm (left retract / home) | R.tool_carton |
| 4.0 | 4.0 | 0.5 (origin) | 2.0 | FAIL | L.tool_neighbours 3.0 mm (left approach / press) | no |
| -4.0 | -4.0 | -0.5 (origin) | -2.0 | FAIL | L.tool_neighbours 2.9 mm (left approach / press) | no |
| 4.0 | -4.0 | 0.5 (origin) | -2.0 | FAIL | L.tool_neighbours 3.0 mm (left approach / press) | no |
| -4.0 | 4.0 | -0.5 (origin) | 2.0 | FAIL | L.tool_neighbours 2.9 mm (left approach / press) | no |
| 2.0 | 2.0 | 0.25 (origin) | 2.0 | PASS | - | no |
| -2.0 | -2.0 | -0.25 (origin) | -2.0 | FAIL | R.tool_carton 2.9 mm (left retract / home) | no |

## Kinematic dense check, F (same cases)

| lat mm | depth mm | yaw deg (about) | height mm | rules | first violation | contact |
|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 0 | 0.0 | PASS | - | no |
| 2.0 | 0.0 | 0 | 0.0 | FAIL | R.tool_carton 2.7 mm (pad seating / pull) | no |
| -2.0 | 0.0 | 0 | 0.0 | FAIL | R.tool_carton 2.7 mm (pad seating / pull) | no |
| 4.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.8 mm (left approach / press) | R.tool_carton |
| -4.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.9 mm (left approach / press) | R.tool_carton |
| 6.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours,R.tool_carton |
| -6.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours,R.tool_carton |
| 8.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours,R.tool_carton |
| -8.0 | 0.0 | 0 | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | 0.25 (origin) | 0.0 | FAIL | L.tool_neighbours 2.9 mm (left approach / press) | R.tool_carton |
| 0.0 | 0.0 | 0.25 (spine) | 0.0 | PASS | - | no |
| 0.0 | 0.0 | -0.25 (origin) | 0.0 | FAIL | L.tool_neighbours 2.8 mm (left approach / press) | R.tool_carton |
| 0.0 | 0.0 | -0.25 (spine) | 0.0 | FAIL | R.tool_carton 3.0 mm (left retract / home) | no |
| 0.0 | 0.0 | 0.5 (origin) | 0.0 | FAIL | L.tool_neighbours 2.8 mm (left approach / press) | L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | 0.5 (spine) | 0.0 | FAIL | R.tool_carton 2.9 mm (pad seating / pull) | no |
| 0.0 | 0.0 | -0.5 (origin) | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | -0.5 (spine) | 0.0 | FAIL | R.tool_carton 2.9 mm (pad seating / pull) | no |
| 0.0 | 0.0 | 1.0 (origin) | 0.0 | FAIL | L.tool_neighbours 2.9 mm (left approach / press) | L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | 1.0 (spine) | 0.0 | FAIL | R.tool_carton 2.8 mm (pad seating / pull) | no |
| 0.0 | 0.0 | -1.0 (origin) | 0.0 | FAIL | L.tool_neighbours 2.7 mm (left approach / press) | L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | -1.0 (spine) | 0.0 | FAIL | R.tool_carton 2.9 mm (pad seating / pull) | no |
| 0.0 | 2.0 | 0 | 0.0 | PASS | - | no |
| 0.0 | -2.0 | 0 | 0.0 | PASS | - | no |
| 0.0 | 5.0 | 0 | 0.0 | PASS | - | no |
| 0.0 | -5.0 | 0 | 0.0 | PASS | - | no |
| 0.0 | 0.0 | 0 | 2.0 | PASS | - | no |
| 0.0 | 0.0 | 0 | -2.0 | FAIL | R.tool_carton 2.9 mm (left retract / home) | no |
| 0.0 | 0.0 | 0 | 4.0 | PASS | - | no |
| 0.0 | 0.0 | 0 | -4.0 | FAIL | R.tool_carton 2.9 mm (left retract / home) | R.tool_carton |
| 4.0 | 4.0 | 0.5 (origin) | 2.0 | FAIL | L.tool_neighbours 3.0 mm (left approach / press) | R.tool_carton |
| -4.0 | -4.0 | -0.5 (origin) | -2.0 | FAIL | L.tool_neighbours 2.9 mm (left approach / press) | R.tool_carton |
| 4.0 | -4.0 | 0.5 (origin) | -2.0 | FAIL | L.tool_neighbours 3.0 mm (left approach / press) | R.tool_carton |
| -4.0 | 4.0 | -0.5 (origin) | 2.0 | FAIL | L.tool_neighbours 3.0 mm (left approach / press) | R.tool_carton |
| 2.0 | 2.0 | 0.25 (origin) | 2.0 | FAIL | R.tool_carton 2.6 mm (pad seating / pull) | no |
| -2.0 | -2.0 | -0.25 (origin) | -2.0 | FAIL | R.tool_carton 2.3 mm (pad seating / pull) | no |

## Isaac boundary cases for W

| plan | case | result | failing steps | press travel mm | net pull mm | pad tension N | carton | finger-carton contacts before clamp | unexpected contacts |
|---|---|---|---|---|---|---|---|---|---|
| W 14 mm / side | lat 2.0 / depth 2.0 mm, yaw 0.25 deg, height 2.0 mm | FAIL | 1_press | 2.96 | 131.1 | 0.94 | max rotation 0.38 deg, neighbours 0.64 mm | 0 | {} |
| W 14 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.0 deg, height -1.0 mm | PASS | - | 4.62 | 129.5 | 0.93 | max rotation 0.26 deg, neighbours 0.57 mm | 0 | {} |
| W 14 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.0 deg, height -2.0 mm | FAIL | 7_lift50 | 4.62 | 129.5 | 0.93 | max rotation 0.23 deg, neighbours 0.32 mm | 0 | {} |
| W 14 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.0 deg, height 4.0 mm | PASS | - | 4.61 | 129.5 | 0.92 | max rotation 0.42 deg, neighbours 0.82 mm | 0 | {} |
| W 14 mm / side | lat 2.0 / depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 6_extract | 4.62 | 129.5 | 0.94 | max rotation 0.43 deg, neighbours 3.40 mm | 0 | {} |
| W 14 mm / side | lat 3.0 / depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 6_extract | 4.61 | 129.5 | 0.94 | max rotation 0.64 deg, neighbours 3.30 mm | 0 | {} |
| W 14 mm / side | lat 6.0 / depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 4b_clamp, 5_release_after_clamp, 6_extract | 4.61 | 129.5 | 0.95 | max rotation 1.30 deg, neighbours 8.65 mm | 0 | {'SX->neighbour': 1820} |
| W 14 mm / side | no error (reference) | PASS | - | 4.62 | 129.5 | 0.93 | max rotation 0.58 deg, neighbours 0.67 mm | 0 | {} |
| W 14 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.25 deg, height 0.0 mm | PASS | - | 4.96 | 129.1 | 0.92 | max rotation 0.83 deg, neighbours 2.59 mm | 0 | {} |
| W 14 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.5 deg, height 0.0 mm | FAIL | 2_vacuum, 3_pull, 4b_clamp, 6_extract, 7_lift50 | 5.29 | -4.9 | 0.0 | max rotation 0.11 deg, neighbours 4.85 mm | 0 | {'SX->neighbour': 1874} |
| W 14 mm / side | lat 0.0 / depth 0.0 mm, yaw 1.0 deg about spine, height 0.0 mm | PASS | - | 4.66 | 129.4 | 0.96 | max rotation 0.77 deg, neighbours 1.53 mm | 0 | {} |
| W two-stage | lat 3.0 / depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 6_extract | 4.61 | 129.5 | 0.94 | max rotation 0.67 deg, neighbours 3.20 mm | 0 | {} |
| W two-stage | lat 6.0 / depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 6_extract | 4.61 | 129.5 | 0.95 | max rotation 1.24 deg, neighbours 7.02 mm | 0 | {'SX->neighbour': 1820} |
| W two-stage | no error (reference) | PASS | - | 4.62 | 129.5 | 0.93 | max rotation 0.30 deg, neighbours 0.72 mm | 0 | {} |

## Mismatches / caveats

* W = plan F's speeds (transits 100 %, pull 65 mm/s after a 30 mm breakaway at 50, extract 100 mm/s, near-carton 20 mm/s) with `tol_split`: the right gripper waits 25 mm above the pre pose, descends to the pre pose (fingers still above the carton) during the pull when the dense check allows, and only after the pull end + 0.3 s settle does the last 70 mm (fingers straddling the carton) run at 60 mm/s then 20 mm/s; the clamp starts 0.1 s after it. Vacuum gate 0.5 s, clamp confirm 0.3 s, vent dwell 0.3 s unchanged. The "validated" 50 mm/s version is plan `..._v_pull0.05_pull_slow_mm0_v_ext0.05` (19.1 s, Isaac PASS).
* Widest finger opening that passes the dense two-arm check (pure rules + margins): 20 mm per side = full stroke (gap 56 mm); 14 mm per side was chosen (not the widest) to keep stroke reserve; plan cycle 17.34 s (20) / 17.24 (16) / 17.19 (14) / 17.14 (12) / 17.09 (10) / 17.04 s (8): each mm costs only ~0.02 s; the clamp is slower from a wide gap but the fast finger move (40 mm/s) to 12 mm and then 10 mm/s push make the difference small. Only 14 mm (and the two-stage variant) were run in Isaac.
* Depth rows for W reuse the reasoning of F (same left press); W was only run in Isaac for the combined case (2,2,0.25,2) which fails only the press criterion.
* The lateral and yaw limits above come from single deterministic Isaac runs (ideal pad, no leakage, rigid cardboard, neighbours packed at 0.5 mm slots); the neighbour criterion is 3 mm. "yaw about the origin" 0.25 deg passed with neighbours 2.59 mm (close to the limit) although the 3 mm lateral run failed with 3.3 mm: the margin is thin.
* Isaac boundary cases run for W: lateral 2, 3, 6; yaw 0.25 and 0.5 about the origin, 1 about the spine; height -2, -1, +4; combo (2, 2, 0.25, 2); two-stage plan lateral 3 and 6. Not run in Isaac: depth +-2/+-5, lateral 4/8 and negative values, yaw 1 deg about the origin, height +-... other than listed (kinematic only, same 34 cases as for F).
* Runner extensions (own file): `--perturb-about spine`; plans carry `spine_c`. Plan F files and results were not modified.
