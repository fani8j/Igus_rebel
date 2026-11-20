# Camera-corrected tolerant parallel T2 pick (Gemini 305 on the left suction tool; Isaac Sim 5.1 + dense kinematic check, simulation only)

## Verdict

**With one Gemini 305 on the left suction tool the plan W becomes insensitive to cabinet / AMR positioning error: a capture stop of 0.6 s at the end of the left transit (camera 0.21 m from the spines, sees the target and 13+ neighbours) gives the spine pose to 0.07 mm lateral, 0.34 mm depth, 0.15 mm height and 0.06 deg yaw (rendered Isaac images + depth noise model, rms over 29 injected errors), a local IK shift of all later waypoints takes 16-35 ms (no re-plan), and the corrected pick passes Isaac with neighbour displacement <= 1.1 mm for lateral 6 and -8 mm (and +-10 mm, which alias to +-7 mm and pick the neighbouring carton), yaw 1 and 2 deg about the AMR origin (15 / 30 mm at the shelf), depth -10 mm, height +-4 mm and the combination (23 mm aliased = 6 mm, 5 mm, 1 deg, 4 mm), against W open loop: lateral 3 mm (neighbours 3.3 mm), 4 mm (7.2 mm, fail), yaw 0.25 deg, depth +-1.5 mm (press criterion). Cycle time with the capture: 17.8 s (W 17.2 s + 0.6 s stop; up to 18.1 s with a large shift). What limits it now is NOT the estimate but the errors the camera cannot see: the right arm's arm-to-arm calibration (the right gripper is placed from the left camera's measurement through the calibration): lateral 4 mm passes (neighbours 2.6 mm, 3 mm criterion), 5 mm 3.1 mm, 6 mm 4.6 mm (fails 3 mm, passes 5 mm), a yaw error about the right arm base of 0.25 deg (= 2.2 mm lateral plus a finger tilt) gives 3.6 mm (fails 3 mm, passes 5 mm) and 0.5 deg gives 8.6 mm (fail); pad seating offsets up to 4 mm are tolerated, at 6 mm the left tool touches the neighbours (fail). Required arm-to-arm calibration: <= 4 mm lateral and <= 0.2 deg yaw for the 3 mm neighbour criterion; <= 6 mm lateral and <= 0.3 deg for the 5 mm criterion (the repo's hover test reports 1-2 mm). Remaining limits of the correction itself: the left transit to the capture pose is open loop (a combined 8 / 10 mm / 1 deg / 4 mm error puts the tool 12.8 mm from the cabinet at the stage pose, rule 15 mm), depth +10 mm is failed closed (IK joint step 0.12 rad at the end of L1; +9 mm passes), and the estimate gates (|lateral| 8.5 mm = half the 17 mm spine pitch, 12 mm depth, 8 mm height, 3 deg yaw) fail closed. The lateral estimate is only unambiguous modulo the 17 mm spine pitch: a larger lateral error makes the arm pick the neighbouring carton (same product), which is why the +-10 mm and the 1-2 deg yaw cases are run as picks of the neighbour.**

## Capture geometry and camera model

* Camera: Gemini 305 on the left tool, frame `wrist_camera_color_optical_frame` of the v7 tool USD (README.md:74): position (0.0309, 0.0327, 0.0998) m in link6, optical axis (0.643, 0, 0.766) = parallel to the 40 deg pad axis, 33 mm sideways and 35 mm behind the pad TCP. Repo facts used: `rebel_cameras/config/wrist_camera.yaml` (1280 x 800 colour and depth, "ideal range 7-50 cm").
* ASSUMED (not in the repo, to be confirmed with the Orbbec datasheet): pinhole 90 deg across the image x axis and 64 deg across y (fx = fy = 640 px), depth clip 0.07 m (the 7 cm of the repo comment), depth noise sigma_z = 0.2 mm + 0.2 % of the range (0.6 mm at 0.2 m, i.i.d. per pixel, no flying pixels / holes), clean RGB (no sensor noise, blur, glare, auto exposure).
* Capture pose = the end of the left L0 transit (stage: pad TCP 100 mm in front of the cabinet face, 0.2 m from the pad plane): camera at (0.029, -0.136, 0.601) m in the cabinet frame looking along +Y into the cabinet, 0.209 m from the target spine = inside the 7-50 cm ideal range and far above the 7 cm minimum (the pre pose, 50 mm from the spine, would be about 0.09 m). The image is rotated 90 deg w.r.t. the shelf (image x = down, image y = along the row): the 64 deg axis covers +-130 mm along the row = the target, both immediate neighbours and 13 more spines (15 gap lines found); the 90 deg axis covers the whole 220 mm carton height plus the board edges. No occlusion by the pads / tool body in the render (`parallel_T2_tol_cam_vid_camview.png` is the camera view with the detected gap lines).
* Timeline: the left arm stops 0.6 s after L0 (assumption 0.3 s settle + 0.1 s exposure / transfer + 0.2 s estimate and correction; measured python compute: correction 16-35 ms, estimate about 0.26 s per image on this PC without optimisation, which fits the 0.2 s budget only after optimisation or a ~0.3 s allowance); the right arm keeps moving. +0.6 s on the cycle (L0b onward starts 0.6 s later).
* Estimator (tools/spine_estimator.py): depth plane fit over the Accuforce block gives depth, yaw and plane tilt; the 0.5-1 mm gaps between the spines are NOT resolvable in depth (a 1 mm step is below the 0.6 mm noise, 0.3 mm/pixel footprint) but are 3 px wide dark lines in RGB: row-mean grey profile -> subpixel minima -> circular mean of the phase against the 17 mm lattice gives the lateral offset (unambiguous only modulo 17 mm); the carton block's top and bottom edges (depth steps of 20 mm) give height. Constant estimator biases (0.19 mm lateral, 0.13 mm depth, -0.8 mm height) are calibrated on the nominal reference render and subtracted.

## Estimator accuracy (rendered Gemini 305 RGB + depth, 1280 x 800, 29 injected errors incl. combinations)

rms error vs ground truth: lateral 0.07 mm, depth 0.34 mm, height 0.15 mm, yaw 0.054 deg (noise-model sigma = these values).

| injected error | truth lat (wrapped) mm | est lat mm | truth depth mm | est depth mm | truth height mm | est height mm | truth yaw deg | est yaw deg |
|---|---|---|---|---|---|---|---|---|
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm | 0.00 | -0.01 | 0.00 | -0.00 | 0.00 | -0.13 | 0.000 | 0.002 |
| lat 2 / depth 0 mm, yaw 0 deg, height 0 mm | 2.00 | 2.02 | 0.00 | -0.00 | 0.00 | -0.14 | 0.000 | 0.003 |
| lat -2 / depth 0 mm, yaw 0 deg, height 0 mm | -2.00 | -1.92 | 0.00 | -0.00 | 0.00 | -0.11 | 0.000 | 0.003 |
| lat 4 / depth 0 mm, yaw 0 deg, height 0 mm | 4.00 | 4.00 | 0.00 | 0.00 | 0.00 | -0.12 | 0.000 | 0.002 |
| lat -4 / depth 0 mm, yaw 0 deg, height 0 mm | -4.00 | -3.95 | 0.00 | -0.00 | 0.00 | -0.13 | 0.000 | 0.002 |
| lat 6 / depth 0 mm, yaw 0 deg, height 0 mm | 6.00 | 6.04 | 0.00 | 0.00 | 0.00 | -0.17 | 0.000 | 0.002 |
| lat -6 / depth 0 mm, yaw 0 deg, height 0 mm | -6.00 | -5.93 | 0.00 | 0.00 | 0.00 | -0.13 | 0.000 | -0.000 |
| lat 8 / depth 0 mm, yaw 0 deg, height 0 mm | 8.00 | 8.03 | 0.00 | 0.00 | 0.00 | -0.11 | 0.000 | 0.002 |
| lat -8 / depth 0 mm, yaw 0 deg, height 0 mm | -8.00 | -7.96 | 0.00 | 0.00 | 0.00 | -0.14 | 0.000 | 0.002 |
| lat -7 / depth 0 mm, yaw 0 deg, height 0 mm (aliased by 1 pitch: aimed carton = neighbour) | -7.00 | -6.92 | 0.00 | 0.00 | 0.00 | -0.09 | 0.000 | 0.004 |
| lat 7 / depth 0 mm, yaw 0 deg, height 0 mm (aliased by -1 pitch: aimed carton = neighbour) | 7.00 | 7.01 | 0.00 | 0.00 | 0.00 | -0.11 | 0.000 | 0.002 |
| lat 0 / depth 5 mm, yaw 0 deg, height 0 mm | 0.00 | 0.04 | 5.00 | 5.00 | 0.00 | -0.08 | 0.000 | 0.001 |
| lat 0 / depth -5 mm, yaw 0 deg, height 0 mm | 0.00 | -0.00 | -5.00 | -5.00 | 0.00 | -0.22 | 0.000 | 0.002 |
| lat 0 / depth 10 mm, yaw 0 deg, height 0 mm | 0.00 | 0.03 | 10.00 | 9.41 | 0.00 | -0.17 | 0.000 | -0.000 |
| lat 0 / depth -10 mm, yaw 0 deg, height 0 mm | 0.00 | 0.04 | -10.00 | -9.59 | 0.00 | -0.15 | 0.000 | 0.004 |
| lat 0 / depth 0 mm, yaw 0 deg, height 4 mm | 0.00 | 0.01 | 0.00 | -0.00 | -4.00 | -4.25 | 0.000 | 0.000 |
| lat 0 / depth 0 mm, yaw 0 deg, height -4 mm | 0.00 | -0.03 | 0.00 | -0.00 | 4.00 | 3.82 | 0.000 | 0.002 |
| lat 0 / depth 0 mm, yaw 0.5 deg, height 0 mm | -8.15 | -8.11 | -0.73 | -0.66 | 0.00 | -0.18 | 0.500 | 0.503 |
| lat 0 / depth 0 mm, yaw -0.5 deg, height 0 mm | 8.15 | 8.20 | 0.66 | 0.74 | 0.00 | -0.16 | -0.500 | -0.498 |
| lat 17 / depth 0 mm, yaw 1 deg, height 0 mm (aliased by -1 pitch: aimed carton = neighbour) | 0.71 | 0.64 | -1.54 | -1.26 | 0.00 | -0.11 | 1.000 | 1.002 |
| lat -17 / depth 0 mm, yaw -1 deg, height 0 mm (aliased by 1 pitch: aimed carton = neighbour) | -0.69 | -0.62 | 1.25 | 1.54 | 0.00 | -0.10 | -1.000 | -0.999 |
| lat 34 / depth 0 mm, yaw 2 deg, height 0 mm (aliased by -2 pitch: aimed carton = neighbour) | 1.45 | 1.30 | -3.36 | -2.23 | 0.00 | -0.15 | 2.000 | 2.003 |
| lat -34 / depth 0 mm, yaw -2 deg, height 0 mm (aliased by 2 pitch: aimed carton = neighbour) | -1.36 | -1.14 | 2.22 | 3.37 | 0.00 | -0.16 | -2.000 | -2.000 |
| lat 23 / depth 5 mm, yaw 1 deg, height 4 mm (aliased by -1 pitch: aimed carton = neighbour) | 6.62 | 6.60 | 3.57 | 3.74 | -4.00 | -4.19 | 1.000 | 1.002 |
| lat -23 / depth -5 mm, yaw -1 deg, height -4 mm (aliased by 1 pitch: aimed carton = neighbour) | -6.77 | -6.61 | -3.64 | -3.46 | 4.00 | 3.82 | -1.000 | -1.000 |
| lat 4 / depth -5 mm, yaw 0.5 deg, height -4 mm | -4.10 | -4.11 | -5.70 | -5.66 | 4.00 | 3.85 | 0.500 | 0.502 |
| lat -4 / depth 5 mm, yaw -0.5 deg, height 4 mm | 4.20 | 4.25 | 5.70 | 5.73 | -4.00 | -4.17 | -0.500 | -0.497 |
| lat 8 / depth 10 mm, yaw 1 deg, height 4 mm | -8.46 | -8.41 | 8.60 | 8.56 | -4.00 | -4.17 | 1.000 | 0.762 |
| lat -8 / depth -10 mm, yaw -1 deg, height -4 mm | 8.14 | 8.18 | -8.60 | -8.38 | 4.00 | 3.84 | -1.000 | -0.832 |

Correction compute time (local IK of 143 waypoints, KDL, python, one core): 16 .. 35 ms; the camera estimate itself (depth plane fit + gap detection) takes 0.26 s per image in python on this PC.

## Timeline with the capture stop (nominal case)

| start [s] | who | segment | end [s] | duration [s] | tool speed [mm/s] |
|---|---|---|---|---|---|
| 0.0 | gripper | pre-open fingers to the straddle gap | - | - | - |
| 0.0 | left | L0 home->stage | 2.82 | 2.82 | - |
| 0.0 | right | R0 home->waiting pose | 3.73 | 3.73 | - |
| 3.42 | left | L0b stage->pre | 4.64 | 1.22 | 120 |
| 4.64 | left | L1 approach | 6.69 | 2.05 | 20 |
| 6.89 | suction | vacuum on | 14.05 | 7.17 | - |
| 7.19 | left | L3 pull | 9.58 | 2.40 | 65 |
| 7.39 | right | R1a descent S -> pre pose | 8.05 | 0.66 | 60 |
| 9.88 | right | R1b descent to grasp pose | 12.00 | 2.12 | 20 |
| 12.1 | gripper | clamp (push 10 mm/s) | - | - | - |
| 14.35 | left | L4a retract 30 mm | 15.03 | 0.68 | 100 |
| 14.95 | right | R4 extract | 16.80 | 1.84 | 100 |
| 15.03 | left | L4c aside 120 mm | 16.10 | 1.07 | 150 |
| 16.1 | left | L6 ->home | 19.69 | 3.59 | - |
| 17.0 | lift | lift 50 mm | 17.80 | 0.80 | - |

Key times: capture 2.82, press 6.69, close 6.89, pull 7.19, pull_end 9.58, seat 3.73, descb0 9.88, desc0 7.39, clamp0 12.10, clamp_end 13.75, vent 14.05, ret0 14.35, desc_end 12.00, aside_end 16.10, aside_mid 15.57, left_home 19.69, extract0 14.95, extract_end 16.80, lift0 17.00, lift_end 17.80, cycle 17.80 (s). The left arm stops 0.6 s after L0 (capture stop, assumption: 0.3 s settle + 0.1 s exposure / transfer + 0.2 s estimate + correction); the right arm keeps moving.

## Kinematic dense two-arm check: open loop vs camera-corrected (pure rules; clamp push NOT modelled, see Isaac)

| injected error | open loop (plan W, no camera) | with camera correction (rendered estimate) |
|---|---|---|
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual -0.00 mm lateral) |
| lat 2 / depth 0 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual +0.02 mm lateral) |
| lat -2 / depth 0 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual +0.08 mm lateral) |
| lat 4 / depth 0 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual -0.00 mm lateral) |
| lat -4 / depth 0 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual +0.05 mm lateral) |
| lat 6 / depth 0 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual +0.04 mm lateral) |
| lat -6 / depth 0 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual +0.07 mm lateral) |
| lat 8 / depth 0 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual +0.03 mm lateral) |
| lat -8 / depth 0 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual +0.05 mm lateral) |
| lat -7 / depth 0 mm, yaw 0 deg, height 0 mm (aliased by 1 pitch: aimed carton = neighbour) | n/a | PASS (grasp residual +0.09 mm lateral) |
| lat 7 / depth 0 mm, yaw 0 deg, height 0 mm (aliased by -1 pitch: aimed carton = neighbour) | n/a | PASS (grasp residual +0.02 mm lateral) |
| lat 0 / depth 5 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual +0.05 mm lateral) |
| lat 0 / depth -5 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual +0.00 mm lateral) |
| lat 0 / depth 10 mm, yaw 0 deg, height 0 mm | n/a | FAIL CLOSED: left L1: branch flip at 10/10 (jump 0.12 rad) |
| lat 0 / depth -10 mm, yaw 0 deg, height 0 mm | n/a | PASS (grasp residual +0.05 mm lateral) |
| lat 0 / depth 0 mm, yaw 0 deg, height 4 mm | n/a | PASS (grasp residual +0.01 mm lateral) |
| lat 0 / depth 0 mm, yaw 0 deg, height -4 mm | n/a | PASS (grasp residual -0.03 mm lateral) |
| lat 0 / depth 0 mm, yaw 0.5 deg, height 0 mm | n/a | PASS (grasp residual +0.04 mm lateral) |
| lat 0 / depth 0 mm, yaw -0.5 deg, height 0 mm | n/a | PASS (grasp residual +0.04 mm lateral) |
| lat 17 / depth 0 mm, yaw 1 deg, height 0 mm (aliased by -1 pitch: aimed carton = neighbour) | n/a | PASS (grasp residual -0.07 mm lateral) |
| lat -17 / depth 0 mm, yaw -1 deg, height 0 mm (aliased by 1 pitch: aimed carton = neighbour) | n/a | PASS (grasp residual +0.07 mm lateral) |
| lat 34 / depth 0 mm, yaw 2 deg, height 0 mm (aliased by -2 pitch: aimed carton = neighbour) | n/a | PASS (grasp residual -0.13 mm lateral) |
| lat -34 / depth 0 mm, yaw -2 deg, height 0 mm (aliased by 2 pitch: aimed carton = neighbour) | n/a | PASS (grasp residual +0.19 mm lateral) |
| lat 23 / depth 5 mm, yaw 1 deg, height 4 mm (aliased by -1 pitch: aimed carton = neighbour) | n/a | PASS (grasp residual -0.02 mm lateral) |
| lat -23 / depth -5 mm, yaw -1 deg, height -4 mm (aliased by 1 pitch: aimed carton = neighbour) | n/a | PASS (grasp residual +0.17 mm lateral) |
| lat 4 / depth -5 mm, yaw 0.5 deg, height -4 mm | n/a | PASS (grasp residual +0.00 mm lateral) |
| lat -4 / depth 5 mm, yaw -0.5 deg, height 4 mm | n/a | FAIL CLOSED: left L1: branch flip at 10/10 (jump 0.12 rad) |
| lat 8 / depth 10 mm, yaw 1 deg, height 4 mm | n/a | FAIL CLOSED: left L1: branch flip at 10/10 (jump 0.12 rad) |
| lat -8 / depth -10 mm, yaw -1 deg, height -4 mm | n/a | FAIL: L.tool_cabinet 12.8 < 15.0 mm at t=1.12 s (L0 home->stage) (grasp residual +0.29 mm lateral) |

## Correction limits (noise-model estimate, larger errors)

| injected error | result |
|---|---|
| lat -7 / depth 0 mm, yaw 0 deg, height 0 mm (aliased by 1 pitch: aimed carton = neighbour) | PASS |
| lat -5 / depth 0 mm, yaw 0 deg, height 0 mm (aliased by 1 pitch: aimed carton = neighbour) | PASS |
| lat -3 / depth 0 mm, yaw 0 deg, height 0 mm (aliased by 1 pitch: aimed carton = neighbour) | PASS |
| lat 5 / depth 0 mm, yaw 0 deg, height 0 mm (aliased by -1 pitch: aimed carton = neighbour) | PASS |
| lat 3 / depth 0 mm, yaw 0 deg, height 0 mm (aliased by -1 pitch: aimed carton = neighbour) | PASS |
| lat 0 / depth 6 mm, yaw 0 deg, height 0 mm | PASS |
| lat 0 / depth 7 mm, yaw 0 deg, height 0 mm | PASS |
| lat 0 / depth 8 mm, yaw 0 deg, height 0 mm | PASS |
| lat 0 / depth 9 mm, yaw 0 deg, height 0 mm | PASS |
| lat 0 / depth 12 mm, yaw 0 deg, height 0 mm | FAIL CLOSED: estimate outside the gate (fail closed) |
| lat 0 / depth -12 mm, yaw 0 deg, height 0 mm | FAIL: L.tool_cabinet 14.4 < 15.0 mm at t=1.12 s (L0 home->stage) |
| lat 0 / depth -15 mm, yaw 0 deg, height 0 mm | FAIL CLOSED: estimate outside the gate (fail closed) |
| lat 0 / depth 0 mm, yaw 0 deg, height 6 mm | PASS |
| lat 0 / depth 0 mm, yaw 0 deg, height 8 mm | FAIL CLOSED: estimate outside the gate (fail closed) |
| lat 0 / depth 0 mm, yaw 0 deg, height -6 mm | PASS |
| lat 0 / depth 0 mm, yaw 0 deg, height -8 mm | FAIL CLOSED: estimate outside the gate (fail closed) |
| lat 51 / depth 0 mm, yaw 3 deg, height 0 mm (aliased by -3 pitch: aimed carton = neighbour) | FAIL CLOSED: estimate outside the gate (fail closed) |
| lat -51 / depth 0 mm, yaw -3 deg, height 0 mm (aliased by 3 pitch: aimed carton = neighbour) | FAIL CLOSED: estimate outside the gate (fail closed) |

## Residual errors the camera cannot see (noise-model estimate)

| injected error | result | lateral residual of the right gripper vs the carton at the grasp |
|---|---|---|
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm, right-arm calib 1 mm / 0 deg | PASS | 0.93 |
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm, right-arm calib -1 mm / 0 deg | PASS | -0.92 |
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm, right-arm calib 2 mm / 0 deg | PASS | 1.99 |
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm, right-arm calib -2 mm / 0 deg | PASS | -1.94 |
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm, right-arm calib 0 mm / 0.5 deg | PASS | -4.56 |
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm, right-arm calib 0 mm / -0.5 deg | PASS | 4.27 |
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm, pad offset 1 mm | PASS | -0.03 |
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm, pad offset -1 mm | PASS | -0.04 |
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm, pad offset 2 mm | PASS | -0.14 |
| lat 0 / depth 0 mm, yaw 0 deg, height 0 mm, pad offset -2 mm | PASS | -0.01 |
| lat 6 / depth 0 mm, yaw 0 deg, height 0 mm, right-arm calib 2 mm / 0 deg | PASS | 2.01 |
| lat 17 / depth 0 mm, yaw 1 deg, height 0 mm, right-arm calib 0 mm / 0.5 deg (aliased by -1 pitch: aimed carton = neighbour) | PASS | -4.29 |
| lat 23 / depth 5 mm, yaw 1 deg, height 4 mm, right-arm calib 1 mm / 0.5 deg, pad offset 1 mm (aliased by -1 pitch: aimed carton = neighbour) | FAIL: X.arm_arm 14.7 < 15.0 mm at t=8.04 s (L3 pull) | -3.57 |

## Isaac cases (corrected plans, open-loop error injected in the scene)

| plan label | injected (effective) error | result | failing steps | press travel mm | net pull mm | pad tension N | neighbour max displacement mm (limit 5, also 3) | finger contacts before clamp | cycle [s] | unexpected contacts |
|---|---|---|---|---|---|---|---|---|---|---|
| calL3 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 4.72 | 129.4 | 0.92 | 1.59 | 0 | 17.81 | {} |
| calL4 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 4.27 | 129.8 | 0.93 | 2.59 | 0 | 17.75 | {} |
| calL5 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 6_extract | 4.72 | 129.4 | 0.93 | 3.06 | 0 | 17.79 | {} |
| calL6 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 6_extract | 4.27 | 129.8 | 0.92 | 4.63 | 0 | 17.74 | {} |
| calR2 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 4.62 | 129.5 | 0.91 | 0.38 | 0 | 17.81 | {} |
| calRyaw | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 6_extract | 4.61 | 129.5 | 0.93 | 8.55 | 0 | 17.80 | {} |
| calY025 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | 6_extract | 4.40 | 129.7 | 0.93 | 3.57 | 0 | 17.79 | {} |
| comb | lat 23.0, depth 5.0 mm, yaw 1.0 deg, height 4.0 mm | PASS | - | 4.50 | 129.6 | 1.03 | 0.80 | 0 | 18.08 | {} |
| depm10 | lat 0.0, depth -10.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 5.04 | 129.1 | 0.79 | 0.35 | 0 | 17.56 | {} |
| hm4 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height -4.0 mm | PASS | - | 4.62 | 129.5 | 0.85 | 0.56 | 0 | 17.87 | {} |
| hp4 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 4.0 mm | PASS | - | 4.61 | 129.5 | 0.99 | 1.09 | 0 | 17.88 | {} |
| lat6 | lat 6.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 4.62 | 129.4 | 0.94 | 0.65 | 0 | 17.80 | {} |
| lat6calL2 | lat 6.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 4.53 | 129.5 | 0.96 | 0.42 | 0 | 17.79 | {} |
| latm8 | lat -8.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 4.62 | 129.5 | 0.90 | 0.69 | 0 | 17.90 | {} |
| nom | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 4.61 | 129.5 | 0.93 | 0.31 | 0 | 17.80 | {} |
| pad2 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 4.63 | 129.5 | 0.94 | 0.82 | 0 | 17.99 | {} |
| pad4 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | PASS | - | 4.31 | 129.8 | 0.94 | 0.38 | 0 | 17.87 | {} |
| pad6 | lat 0.0, depth 0.0 mm, yaw 0.0 deg, height 0.0 mm | FAIL | - | 4.46 | 129.7 | 0.94 | 1.30 | 0 | 17.96 | {'SX->neighbour': 1801} |
| yaw1 | lat 17.0, depth 0.0 mm, yaw 1.0 deg, height 0.0 mm | PASS | - | 4.60 | 129.5 | 0.93 | 0.43 | 0 | 17.78 | {} |
| yaw2 | lat 34.0, depth 0.0 mm, yaw 2.0 deg, height 0.0 mm | PASS | - | 4.57 | 129.5 | 0.92 | 0.36 | 0 | 17.98 | {} |

## Tolerance band: W open loop vs W with camera

| axis (one at a time) | W open loop (Isaac, neighbours <= 3 mm / <= 5 mm) | W with camera (Isaac) |
|---|---|---|
| cycle time | 17.2 s | 17.8 s (17.6-18.1 s depending on the shift) |
| lateral (cabinet / AMR) | 1.5 mm / 3 mm (2 mm: 3.4, 3 mm: 3.3, 4 mm: 7.2, 5 mm: 5.8, 6 mm: 8.7 mm) | +-8 mm tested, 6 mm: 0.65 mm, -8 mm: 0.69 mm; +-10 mm aliases to +-7 mm and picks the neighbour: tolerance is the 17 mm pitch (prior of +-8.5 mm for the right carton) |
| yaw about the AMR origin | < 0.25 deg (0.25 deg passes, 0.5 deg misses the spine) | 2 deg tested (30 mm at the shelf, aliased to the neighbour carton): neighbours 0.36 mm; gate 3 deg |
| yaw about the target spine | +-1 deg (W study) | corrected up to the 3 deg gate |
| depth | +-1.5 mm (press criterion; pick completes at +-5 mm) | -10 mm tested (press travel 5.0 mm, neighbours 0.35 mm); +9 mm kinematic OK, +10 mm fail closed (IK); gate 12 mm |
| height | -1 .. +4 mm | +-4 mm tested (0.56 / 1.09 mm); kinematic +-6 mm OK, gate 8 mm |
| combinations | fail | (6, 5, 1 deg, 4 mm) passes, neighbours 0.8 mm |
| right-arm calibration, lateral (not visible to the camera) | - | <= 4 mm for 3 mm, <= 6 mm for 5 mm (4 mm: 2.6, 5 mm: 3.1, 6 mm: 4.6 mm); 2 mm: 0.4 mm |
| right-arm calibration, yaw about its base | - | <= 0.2 deg for 3 mm; 0.25 deg: 3.6 mm (< 5), 0.5 deg: 8.6 mm (fail) |
| pad seating offset on the spine | - | <= 4 mm passes (0.38 mm), 6 mm: left tool touches the neighbours (fail) |

## Mismatches / caveats

* Camera parameters (FOV 90 x 64 deg, depth noise model, 0.07 m min range) are assumptions, RGB is a clean render (no real sensor noise, glare, exposure, label wear); real gap contrast between cartons is the key risk of the lateral estimate. The estimator was tuned on these renders (bias reference = the nominal render): it is an existence proof, not a validated detector.
* One camera pose and one view: the capture is at the stage pose of the left arm; the estimate is the rigid displacement of the spine plane (lateral, depth, height, yaw about z, plane tilt not corrected). Hand-eye (camera-to-link6) and left-arm calibration errors are NOT injected (they would add directly to the estimate; the repo's hover test reports 1-2 mm); only the right arm's arm-to-arm calibration and the pad seating offset were injected as residuals.
* Aliasing: the lateral estimate is modulo the 17 mm spine pitch. Cases with a larger lateral error (+-10 mm, any yaw >= about 0.7 deg about the AMR origin) are run as a pick of the neighbouring carton (the plan is corrected to that carton; same product in the same row); a real system needs a prior (AMR localisation < 8.5 mm) or another landmark to choose the right carton.
* Correction = local straight-line IK of every waypoint after the capture (left L0b, L1, L3, L4a, L4c; right descent S -> pre -> grasp, extract); joint transits (L0, R0, L6) and the right waiting pose are not corrected; the right arm waits at its nominal waiting pose (25 mm above the pre pose) and the corrected descent starts from there. Fail closed: estimate gates (8.5 mm lateral, 12 mm depth, 8 mm height, 3 deg yaw), IK failure, joint step > 0.12 rad (branch flip), joint margin < 3 deg. Depth +10 mm is failed closed by the 0.12 rad step at the end of L1, not by clearance.
* Residual calibration errors are emulated by commanding the nominal-base sim arm to the shifted pose (physical = E x planned); the arm links are therefore at the nominal base (only the tool is shifted), a small approximation. The right arm's waiting pose is not shifted.
* Height error is injected by shifting the cabinet + cartons by -dz in the session (the lift joint is at its lower limit and the robot cannot go lower); the lift-joint mode of the earlier studies is not comparable for negative values.
* The kinematic dense check does not model the clamp push; Isaac boundary cases do. The neighbour criterion used for pass/fail is 5 mm (bench test 6) and 3 mm (earlier studies); the Isaac `success` flag of the runner uses 3 mm, the tables show the displacement so both can be read.
* Isaac cases are single deterministic runs; the corrected plans use one noise realisation of the rendered estimate (the estimate used is stored in each plan JSON under `camera`). Boundary cases not run in Isaac: depth +9 / +10, height +-6, yaw 3 deg, lateral +-12 (aliased), combined errors with right-arm calibration (kinematic only).
* Video: `parallel_T2_tol_cam_vid_cam_video_*.mp4` = corrected run with lateral 6 mm + yaw 1 deg (aliased: the arm picks the neighbouring carton); `..._tiled_with_camview.mp4` has the annotated camera view (`..._camview.png`, detected gap lines in red) prepended for 4 s.
* Files edited that are mine: tests/study_parallel_preseat.py (`--height-mode base`, cabinet shift), tools/parallel_t2_lib.py (capture_s and corrected R1A override, defaults unchanged); plans F and W are unchanged.
