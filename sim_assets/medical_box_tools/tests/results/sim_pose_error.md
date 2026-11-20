# Study C: positioning error (open loop, plan NOT re-planned) on the best parallel plan

## Verdict

**The open-loop tolerance of the best plan (F) is small and is set by the straddle slide and the clamp, not by arm clearances: lateral error 2 mm already makes the open fingers (3.5 mm per side) rub the sliding carton in Isaac (705 contact events, the pick still completes), 4 mm drags the neighbours 6.2 mm during the extract (fail); yaw 0.1 deg (1.5 mm at the shelf) already rubs (701 events), 0.25 deg also shortens the pull to 126.4 mm; depth +-2 mm already leaves the press criterion (travel past contact 4.6 +- 1.5 mm: 2.6 / 6.6 mm) although the rest of the pick completes, at +5 mm the pads touch with 0.0 mm preload (pull 134.1 mm), at -5 mm the tool pushes the carton back 9.3 mm (pull 124.5 mm); height +2 mm passes, -2 mm fails only the 50 mm lift criterion (47.9 mm). A wider straddle gap (6.5 mm per side, +0.1 s: 15.0 s) widens it to lateral 2 mm and yaw 0.1 deg passing, lateral 3 mm failing at the extract (the clamp pushes the carton 2.5-3.3 mm sideways while 120 mm of it are still in the row: neighbours 4.3 mm), yaw 0.25 deg failing at the slide. Practical band for the plan as it is: lateral < 2 mm, yaw < 0.1 deg, depth +-1.5 mm (pad-preload criterion; +-5 mm if a 0 .. 9 mm pad preload is acceptable), height 0 .. +2 mm; the kinematic arm-clearance limit is wider: with pure rules the combined cases fail first at the left suction tool vs the neighbours (6.0 mm nominal, 3 mm rule: fails at lateral 5 mm / yaw 0.25 deg, touches at lateral 6 mm / yaw 0.5 deg). The camera correction of the target pose is therefore not optional for this plan.**

Plan `fast_v_pull0.065_v_ext0.1_pull_slow_mm30`. Cabinet (+ carton + neighbours) moved relative to the robot: lateral = along cabinet X, depth = along cabinet Y, yaw about the robot z axis through the AMR origin (the cabinet face is ~0.86 m away: 1 deg = 15 mm at the shelf), height = lift joint offset. Kinematic check = the whole two-arm timeline at dense time samples (20 ms) with the pure rules (no margins), see `tests/study_pose_error.py`: rules = arm / other arm / cabinet / stock / stand / AMR >= 15 mm, tool vs neighbours 3 mm, tool-tool 10 mm, right open fingers vs the sliding carton 3 mm, held-carton rules. "contact" = a clearance <= 0 mm (hull points). It does not model pad seating / sealing or contact forces: those are the Isaac cases.

## Kinematic (dense clearance) results, nominal straddle gap (3.5 mm per side)

| lat mm | depth mm | yaw deg | height mm | rules | first violation | right fingers - carton mm (3) | left tool - neighbours mm (3) | arm-arm mm (15) | physical contact |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | PASS | - | 3.5 | 6.0 | 22.6 | no |
| 2 | 0 | 0 | 0 | FAIL | R.tool_carton 2.7 < 3.0 mm at t=8.28 s (pad seating / pull) | 1.5 | 4.4 | 22.6 | no |
| -2 | 0 | 0 | 0 | FAIL | R.tool_carton 2.3 < 3.0 mm at t=8.26 s (pad seating / pull) | 1.5 | 4.0 | 22.6 | no |
| 5 | 0 | 0 | 0 | FAIL | L.tool_neighbours 2.7 < 3.0 mm at t=5.36 s (left approach / press) | 0.0 | 1.4 | 22.6 | yes: R.tool_carton |
| -5 | 0 | 0 | 0 | FAIL | L.tool_neighbours 2.9 < 3.0 mm at t=5.34 s (left approach / press) | 0.0 | 1.0 | 22.6 | yes: R.tool_carton |
| 0 | 2 | 0 | 0 | PASS | - | 3.5 | 6.0 | 22.6 | no |
| 0 | -2 | 0 | 0 | PASS | - | 3.5 | 6.0 | 22.6 | no |
| 0 | 5 | 0 | 0 | PASS | - | 3.5 | 6.1 | 22.6 | no |
| 0 | -5 | 0 | 0 | PASS | - | 3.5 | 6.0 | 22.6 | no |
| 0 | 0 | 1 | 0 | FAIL | L.tool_neighbours 2.9 < 3.0 mm at t=5.26 s (left approach / press) | 0.0 | 0.0 | 22.6 | yes: L.tool_neighbours,R.tool_carton |
| 0 | 0 | -1 | 0 | FAIL | L.tool_neighbours 2.7 < 3.0 mm at t=5.42 s (left approach / press) | 0.0 | 0.0 | 22.6 | yes: L.tool_neighbours,R.tool_carton |
| 0 | 0 | 2 | 0 | FAIL | L.tool_neighbours 3.0 < 3.0 mm at t=5.2 s (left approach / press) | 0.0 | 0.0 | 22.6 | yes: L.tool_neighbours,R.tool_carton |
| 0 | 0 | -2 | 0 | FAIL | L.tool_neighbours 3.0 < 3.0 mm at t=5.52 s (left approach / press) | 0.0 | 0.0 | 22.6 | yes: L.tool_neighbours,R.tool_carton |
| 0 | 0 | 0 | 2 | PASS | - | 3.5 | 6.0 | 22.6 | no |
| 0 | 0 | 0 | -2 | FAIL | R.tool_carton 2.9 < 3.0 mm at t=9.56 s (left retract / home) | 1.5 | 6.0 | 22.6 | no |
| 5 | 5 | 2 | 2 | FAIL | L.tool_neighbours 2.8 < 3.0 mm at t=5.48 s (left approach / press) | 0.0 | 0.0 | 22.6 | yes: L.tool_neighbours,R.tool_carton |
| -5 | -5 | -2 | -2 | FAIL | L.tool_cabinet 14.6 < 15.0 mm at t=1.12 s (left approach / press) | 0.0 | 0.0 | 22.6 | yes: L.tool_neighbours,R.tool_carton |
| 5 | -5 | 2 | -2 | FAIL | L.tool_neighbours 2.8 < 3.0 mm at t=4.94 s (left approach / press) | 0.0 | 0.0 | 22.6 | yes: L.tool_neighbours,R.tool_carton |
| -5 | 5 | -2 | 2 | FAIL | R.tool_carton 1.9 < 3.0 mm at t=8.18 s (pad seating / pull) | 0.0 | 3.3 | 22.6 | yes: R.tool_carton |
| 2 | 2 | 1 | 2 | FAIL | L.tool_neighbours 2.7 < 3.0 mm at t=5.38 s (left approach / press) | 0.0 | 0.0 | 22.6 | yes: L.tool_neighbours,R.tool_carton |
| -2 | -2 | -1 | -2 | FAIL | L.tool_neighbours 2.9 < 3.0 mm at t=5.3 s (left approach / press) | 0.0 | 0.0 | 22.6 | yes: L.tool_neighbours,R.tool_carton |

### Additional cases (refine the band)

| lat mm | depth mm | yaw deg | height mm | rules | first violation | right fingers - carton mm (3) | left tool - neighbours mm (3) | arm-arm mm (15) | physical contact |
|---|---|---|---|---|---|---|---|---|---|
| 3.0 | 0.0 | 0.0 | 0.0 | FAIL | R.tool_carton 2.1 < 3.0 mm at t=8.28 s (pad seating / pull) | 0.5 | 3.1 | 20.9 | no |
| -3.0 | 0.0 | 0.0 | 0.0 | FAIL | R.tool_carton 2.1 < 3.0 mm at t=8.28 s (pad seating / pull) | 0.5 | 3.1 | 20.9 | no |
| 4.0 | 0.0 | 0.0 | 0.0 | FAIL | L.tool_neighbours 2.9 < 3.0 mm at t=5.38 s (left approach / press) | 0.0 | 2.1 | 20.9 | yes: R.tool_carton |
| -4.0 | 0.0 | 0.0 | 0.0 | FAIL | L.tool_neighbours 2.9 < 3.0 mm at t=5.38 s (left approach / press) | 0.0 | 2.1 | 20.9 | yes: R.tool_carton |
| 0.0 | 0.0 | 0.25 | 0.0 | FAIL | L.tool_neighbours 2.9 < 3.0 mm at t=5.36 s (left approach / press) | 0.0 | 2.0 | 20.9 | yes: R.tool_carton |
| 0.0 | 0.0 | -0.25 | 0.0 | FAIL | L.tool_neighbours 2.8 < 3.0 mm at t=5.4 s (left approach / press) | 0.0 | 2.0 | 20.9 | yes: R.tool_carton |
| 0.0 | 0.0 | 0.5 | 0.0 | FAIL | L.tool_neighbours 2.8 < 3.0 mm at t=5.3 s (left approach / press) | 0.0 | 0.0 | 20.9 | yes: L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | -0.5 | 0.0 | FAIL | L.tool_neighbours 2.7 < 3.0 mm at t=5.38 s (left approach / press) | 0.0 | 0.0 | 20.9 | yes: L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | 0.0 | -1.0 | FAIL | R.tool_carton 2.9 < 3.0 mm at t=9.68 s (left retract / home) | 2.5 | 6.1 | 20.9 | no |
| 0.0 | 0.0 | 0.0 | -3.0 | FAIL | R.tool_carton 2.8 < 3.0 mm at t=9.46 s (left retract / home) | 0.5 | 6.1 | 20.9 | no |
| 0.0 | 0.0 | 0.0 | 3.0 | PASS | - | 3.5 | 6.1 | 20.9 | no |

### Same check with a wider straddle gap (6.5 mm per side: gap 29 mm instead of 23 mm; plan `..._straddle_m0.0065`, cycle +0.1 s)

| lat mm | depth mm | yaw deg | height mm | rules | first violation | right fingers - carton mm (3) | left tool - neighbours mm (3) | arm-arm mm (15) | physical contact |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 0.0 | 0.0 | PASS | - | 3.5 | 6.0 | 21.1 | no |
| 2.0 | 0.0 | 0.0 | 0.0 | PASS | - | 3.5 | 4.0 | 21.1 | no |
| 3.0 | 0.0 | 0.0 | 0.0 | PASS | - | 3.5 | 3.0 | 21.1 | no |
| 5.0 | 0.0 | 0.0 | 0.0 | FAIL | L.tool_neighbours 2.7 < 3.0 mm at t=5.36 s (left approach / press) | 1.5 | 1.0 | 21.1 | no |
| 6.0 | 0.0 | 0.0 | 0.0 | FAIL | L.tool_neighbours 2.7 < 3.0 mm at t=5.34 s (left approach / press) | 0.5 | 0.0 | 21.1 | yes: L.tool_neighbours |
| 7.0 | 0.0 | 0.0 | 0.0 | FAIL | L.tool_neighbours 2.7 < 3.0 mm at t=5.34 s (left approach / press) | 0.0 | 0.0 | 21.1 | yes: L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | 0.25 | 0.0 | FAIL | L.tool_neighbours 2.9 < 3.0 mm at t=5.36 s (left approach / press) | 2.7 | 2.0 | 21.1 | no |
| 0.0 | 0.0 | 0.5 | 0.0 | FAIL | L.tool_neighbours 2.8 < 3.0 mm at t=5.3 s (left approach / press) | 0.0 | 0.0 | 21.1 | yes: L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | 0.75 | 0.0 | FAIL | L.tool_neighbours 2.8 < 3.0 mm at t=5.28 s (left approach / press) | 0.0 | 0.0 | 21.1 | yes: L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | 1.0 | 0.0 | FAIL | L.tool_neighbours 2.9 < 3.0 mm at t=5.26 s (left approach / press) | 0.0 | 0.0 | 21.1 | yes: L.tool_neighbours,R.tool_carton |
| 0.0 | 0.0 | 0.0 | -2.0 | FAIL | R.tool_carton 2.9 < 3.0 mm at t=9.36 s (left retract / home) | 1.5 | 6.0 | 21.1 | no |
| 0.0 | 0.0 | 0.0 | 2.0 | PASS | - | 5.5 | 6.0 | 21.1 | no |
| 5.0 | 5.0 | 0.5 | 2.0 | FAIL | L.tool_neighbours 3.0 < 3.0 mm at t=5.96 s (left approach / press) | 3.9 | 2.9 | 21.1 | no |
| -5.0 | -5.0 | -0.5 | -2.0 | FAIL | L.tool_neighbours 2.9 < 3.0 mm at t=5.32 s (left approach / press) | 1.5 | 2.8 | 21.1 | no |

## Isaac boundary cases (nominal plan, open loop)

| straddle gap | case | result | failing steps (in order; all other steps OK) | press travel past contact mm (nominal 4.6) | net pull mm (nominal 129-130) | max pad tension N | carton | finger-carton contact events before the clamp | unexpected contacts |
|---|---|---|---|---|---|---|---|---|---|
| 3.5 mm / side | lat 0.0 / depth -2.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 1_press | 6.62 | 127.5 | 0.93 | max rotation 0.32 deg, neighbours 0.35 mm | 0 | {} |
| 3.5 mm / side | lat 0.0 / depth -5.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 1_press, 3_pull | 9.62 | 124.5 | 0.93 | max rotation 0.33 deg, neighbours 1.06 mm | 0 | {} |
| 3.5 mm / side | lat 0.0 / depth 2.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 1_press | 2.62 | 131.5 | 0.93 | max rotation 0.28 deg, neighbours 0.64 mm | 0 | {} |
| 3.5 mm / side | lat 0.0 / depth 5.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 1_press, 3_pull | 0.0 | 134.1 | 0.99 | max rotation 0.37 deg, neighbours 1.32 mm | 0 | {} |
| 3.5 mm / side | no error (reference) | PASS | - | 4.62 | 129.5 | 0.93 | max rotation 0.25 deg, neighbours 0.32 mm | 0 | {} |
| 3.5 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.0 deg, height -2.0 mm | FAIL | 7_lift50 | 4.62 | 129.5 | 0.93 | max rotation 0.20 deg, neighbours 0.35 mm | 0 | {} |
| 3.5 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.0 deg, height 2.0 mm | PASS | - | 4.61 | 129.5 | 0.93 | max rotation 0.23 deg, neighbours 0.22 mm | 0 | {} |
| 3.5 mm / side | lat 2.0 / depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 4a_approach | 4.62 | 129.5 | 0.93 | max rotation 0.32 deg, neighbours 2.78 mm | 705 | {} |
| 3.5 mm / side | lat 4.0 / depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 4a_approach, 6_extract | 4.61 | 127.6 | 1.82 | max rotation 0.72 deg, neighbours 6.21 mm | 715 | {} |
| 3.5 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.1 deg, height 0.0 mm | FAIL | 4a_approach | 4.76 | 129.3 | 0.93 | max rotation 0.39 deg, neighbours 0.16 mm | 701 | {} |
| 3.5 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.25 deg, height 0.0 mm | FAIL | 3_pull, 4a_approach | 4.96 | 126.4 | 1.7 | max rotation 0.78 deg, neighbours 2.31 mm | 715 | {} |
| 6.5 mm / side | lat 2.0 / depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 4.62 | 129.5 | 0.93 | max rotation 0.40 deg, neighbours 2.67 mm | 0 | {} |
| 6.5 mm / side | lat 3.0 / depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 6_extract | 4.61 | 129.5 | 0.94 | max rotation 0.65 deg, neighbours 4.28 mm | 0 | {} |
| 6.5 mm / side | lat 4.0 / depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 6_extract | 4.61 | 129.5 | 0.94 | max rotation 0.80 deg, neighbours 6.10 mm | 0 | {} |
| 6.5 mm / side | no error (reference) | PASS | - | 4.62 | 129.5 | 0.93 | max rotation 0.41 deg, neighbours 0.53 mm | 0 | {} |
| 6.5 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.1 deg, height 0.0 mm | PASS | - | 4.76 | 129.3 | 0.93 | max rotation 0.30 deg, neighbours 0.62 mm | 0 | {} |
| 6.5 mm / side | lat 0.0 / depth 0.0 mm, yaw 0.25 deg, height 0.0 mm | FAIL | 4a_approach | 4.96 | 129.1 | 0.92 | max rotation 0.83 deg, neighbours 2.86 mm | 342 | {} |
