# Safe-speed parallel T2 pick (profile S, comparison S60; Isaac Sim 5.1 + dense two-arm check, simulation only)

## Verdict

**operator 2026-11-20: target 30 s, S60 = operating plan** (S = more-margin alternative, F = simulation-only reference).

**The safe-speed profile S runs the parallel T2 pick in 31.5 s (both arms at home -> carton clamped and lifted 50 mm; 0.6 s camera capture stop included; left arm home at 35.5 s) with every segment's joint tracking error below 0.05 rad (max 0.043 rad, right extract), against 14.9 s for the simulation-only plan F (tracking 0.078 rad). Isaac: success, no unexpected contacts, neighbours move 0.17 mm (limit 3 mm), max pad tension 0.55 N (limit 2.9 N with 2x margin), max effort 20 % of the drive limit, dense two-arm check 0 violations (min arm-arm raw clearance 20.3 mm vs rule 15 mm). The corrected lateral 6 mm case also passes (31.5 s, neighbours 0.53 mm, tracking 0.041 rad). S60 (joint transits 0.6 instead of 0.4127 / 0.2863) saves 2.1 s (29.4 s, tracking 0.046 rad, still under 0.05) because the transits are only part of the clock: the 4.7 s soft approach (10 mm/s for the last 25 mm), 3.3 s pull, 4.0 s extract, 3 s lift and the 1.0 + 0.5 + 0.5 s gates dominate. S misses the operator's 30 s window by 1.5 s; S60 meets it. Two things were changed beyond the profile: the extract speed 50 -> 40 mm/s (attempt 1: right R4 extract tracking 0.0505 rad), and the schedule is forced to start the right descent no earlier than the start of the left pull (attempt 1 had picked 0.1 s before).**

## Variants (plan = dense synchronous check, Isaac = physics)

| variant | plan: carton lifted 50 mm [s] | plan: left arm home [s] | Isaac: lifted [s] | Isaac result | neighbour max displacement mm (limit 3) | max pad tension N (2x margin 2.9) | max joint tracking error rad | every segment < 0.05 rad | max effort / drive limit | dense-check violations | min arm-arm raw clearance mm (rule 15) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F (reference, simulation-only fast plan, no camera stop) | 14.9 | 16.8 | 14.9 | PASS | 0.32 | 0.93 | 0.078 | NO: right:R0 home->waiting pose 0.078, left:L0 home->stage 0.078, left:L6 ->home 0.078, right:R4 extract 0.076, left:L4c aside 120 mm 0.061, left:L0b stage->pre 0.059, left:L3 pull 0.058 | 0.25 | 0 | - |
| S attempt 1 (v_ext 50 mm/s, descent could start 0.1 s before the pull): SUPERSEDED | 30.9 | 35.4 | 30.9 | PASS | 0.40 | 0.55 | 0.051 | NO: right:R4 extract 0.051 | 0.20 | 0 | 16.6 |
| S nominal (final: v_ext 40 mm/s, descent after pull start) | 31.5 | 35.5 | 31.5 | PASS | 0.17 | 0.55 | 0.043 | yes | 0.20 | 0 | 20.3 |
| S, lateral 6 mm corrected (lat6) | 31.5 | 35.6 | 31.5 | PASS | 0.53 | 0.55 | 0.041 | yes | 0.20 | 0 | 19.1 |
| S60 nominal (S with joint transits 0.6 / 0.6) = OPERATING PLAN | 29.4 | 30.7 | 29.4 | PASS | 0.32 | 0.56 | 0.046 | yes | 0.22 | 0 | 20.3 |

Cycle time = both arms at home (t = 0) until the 50 mm lift of the clamped carton has finished. For S the cycle includes the 0.6 s camera capture stop; F has none.

## Profile S parameters (final)

`{"vj": 0.4127, "aj": 0.2863, "vc_aj": 0.2863, "v_high": 0.05, "v_app_fast": 0.02, "app_slow_mm": 25.0, "v_app_slow": 0.01, "v_pull": 0.05, "pull_slow_mm": 30.0, "v_pull_slow": 0.03, "v_ret": 0.05, "v_aside": 0.05, "v_ext": 0.04, "v_desc_fast": 0.02, "v_desc_slow": 0.02, "lift_T": 3.0, "gate": 1.0, "clamp_confirm": 0.5, "vent_dwell": 0.5, "capture_s": 0.6, "ret_mode": "aside-", "pull_settle": 0.15, "up_mm": 25.0, "desc_off": 0.0, "ext_delay": 0.8, "clamp_force_s": 1.05}`

Beyond the operator profile: `v_ext` 0.05 -> 0.04 m/s (attempt 1: right R4 extract tracking 0.0505 rad), `desc_off` >= 0 (right descent starts only after the left pull has started; attempt 1 had -0.1 s).

## Plan S timeline (nominal camera case, one clock)

| start [s] | who | segment | end [s] | duration [s] | tool speed [mm/s] |
|---|---|---|---|---|---|
| 0.0 | gripper | pre-open fingers to the straddle gap | - | - | - |
| 0.0 | left | L0 home->stage | 6.68 | 6.68 | - |
| 0.0 | right | R0 home->waiting pose | 8.90 | 8.90 | - |
| 7.28 | left | L0b stage->pre | 9.92 | 2.64 | 50 |
| 9.92 | left | L1 approach | 14.62 | 4.70 | 10 |
| 14.82 | suction | vacuum on | 22.92 | 8.10 | - |
| 15.62 | left | L3 pull | 18.91 | 3.29 | 50 |
| 15.62 | right | R1 descent to grasp pose | 21.27 | 5.65 | 20 |
| 21.37 | gripper | clamp (push 10 mm/s) | - | - | - |
| 23.42 | left | L4a retract 30 mm | 24.21 | 0.79 | 50 |
| 24.21 | left | L4c aside 120 mm | 26.91 | 2.70 | 50 |
| 24.22 | right | R4 extract | 28.25 | 4.03 | 40 |
| 26.91 | left | L6 ->home | 35.46 | 8.56 | - |
| 28.45 | lift | lift 50 mm | 31.45 | 3.00 | - |

### Dwells / gates (S)

| where | what | seconds | note |
|---|---|---|---|
| press -> pull | vacuum gate | 1.00 | press at 14.62 s, pull at 15.62 s (>= 1.0 s) |
| pull end -> clamp start | settle | 0.15 |  |
| clamp start -> force confirmed | finger push 10 mm/s + force build-up (plan 1.05 s) | 1.05 | the Isaac run gates on the measured finger force >= 20 N |
| clamp confirm | dwell | 0.50 | >= 0.5 s |
| vent -> retract/extract | vent dwell | 0.50 | suction off, nothing moves |
| extract end -> lift | settle | 0.20 |  |
| capture | camera stop at the end of L0 | 0.6 | left arm waits, right arm keeps moving |

Key times: capture 6.68, press 14.62, close 14.82, pull 15.62, pull_end 18.91, seat 8.90, desc0 15.62, clamp0 21.37, clamp_end 22.42, vent 22.92, ret0 23.42, desc_end 21.27, aside_end 26.91, aside_mid 25.56, left_home 35.46, extract0 24.22, extract_end 28.25, lift0 28.45, lift_end 31.45, cycle 31.45 (s).

## Isaac: S nominal (final: v_ext 40 mm/s, descent after pull start)

| step | result | values |
|---|---|---|
| 1_press | OK | compression_mm [0.2730271080508828, 0.3057716821786016, 0.33734110184013844]; carton_pushed_back_mm 4.399; travel_past_contact_mm 4.705 |
| 2_vacuum | OK | status Closed; gripped ['/World/Cartons/Shelf_02/accuforce_029']; gate_s 1.000 |
| 3_pull | OK | carton_disp_mm 133.798; carton_net_disp_from_rest_mm 129.895; status Closed; monitor_tripped None; monitor_max_pad_tension_N 0.547; coaxial_limit_per_pad_N 5.800; neighbour_disp_mm 0.010; neighbour_tilt_deg 0.005; carton_yaw_tilt_deg 0.020; arm_joint_err_max_rad_during_pull 0.039; pull_speed_mm_s 50.000 |
| 4a_approach | OK | carton_shift_mm 1.073; neighbour_disp_mm 0.010; gripper_carton_contacts_before_clamp 0 |
| 4b_clamp | OK | gap_mm 15.998; gap_error_mm -0.002; carton_shift_during_close_mm 0.551; finger_effort_N 23.573; force_gate_wait_s 0.000 |
| 5_release_after_clamp | OK | status Open; carton_shift_mm 0.179; max_tilt_x_so_far_deg 0.032 |
| 6_extract | OK | carton_travel_mm 150.445; gripper_travel_mm 150.615; slip_mm 0.008; carton_lift_max_mm 0.681; neighbour_disp_mm 0.174; neighbour_tilt_deg 0.032; carton_rotation_deg 0.171; carton_rear_end_y_mm 38.748; shelf_front_edge_y_mm 50.000; arm_joint_err_max_rad 0.043; extract_speed_mm_s 40.000 |
| 7_lift50 | OK | carton_rise_mm 49.954; slip_mm_total 0.002; carton_rotation_deg 0.175; carton_rotation_final_deg 0.172 |
| 8_left_home | OK | max_joint_dev_from_home_rad 0.002; carton_shift_since_lift_mm 0.000 |

* success **True**, unexpected contacts `{}`, neighbour max displacement 0.174 mm, carton max rotation 0.18 deg, perturb `None`
* min clearance (sim hull points) mm: `{'SX.shelf_above': 43.8, 'SX.shelf_below': 35.0, 'SX.walls_trim_back': 33.0, 'SX.neighbours': 6.5, 'GR.shelf_above': 43.2, 'GR.shelf_below': 184.1, 'GR.walls_trim_back': 206.5, 'GR.neighbours': 51.6, 'GR.to_other_tool': 23.6, 'ARM.shelf_above': 75.5, 'ARM.shelf_below': 138.4, 'ARM.walls_trim_back': 86.3, 'ARM.neighbours': 72.8}`

Tracking error per segment (rad; criterion < 0.05):

| arm : segment | max joint tracking error rad | effort / drive limit | < 0.05 |
|---|---|---|---|
| right:R4 extract | 0.043 | 0.17 | yes |
| left:L3 pull | 0.039 | 0.14 | yes |
| left:L0 home->stage | 0.032 | 0.16 | yes |
| right:R0 home->waiting pose | 0.032 | 0.20 | yes |
| left:L6 ->home | 0.032 | 0.15 | yes |
| left:L0b stage->pre | 0.028 | 0.13 | yes |
| left:L4c aside 120 mm | 0.020 | 0.12 | yes |
| left:L4a retract 30 mm | 0.017 | 0.12 | yes |
| left:L1 approach | 0.016 | 0.14 | yes |
| left:hold after L0 | 0.015 | 0.12 | yes |
| left:hold after L6 | 0.015 | 0.02 | yes |
| right:hold after R0 | 0.013 | 0.16 | yes |
| left:hold after L3 | 0.011 | 0.13 | yes |
| right:R1 descent to grasp pose | 0.009 | 0.17 | yes |
| right:hold after R4 | 0.008 | 0.15 | yes |
| left:hold after L1 | 0.006 | 0.14 | yes |
| right:hold after R1 | 0.005 | 0.18 | yes |
| left:idle | 0.000 | 0.00 | yes |
| right:idle | 0.000 | 0.00 | yes |

Videos: `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113/parallel_T2_safe_cam_S2_nom_3q.mp4`, `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113/parallel_T2_safe_cam_S2_nom_side.mp4`, `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113/parallel_T2_safe_cam_S2_nom_head.mp4`, `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113/parallel_T2_safe_cam_S2_nom_tiled.mp4`

## Isaac: S, lateral 6 mm corrected (lat6)

| step | result | values |
|---|---|---|
| 1_press | OK | compression_mm [0.27465663151815534, 0.3079251619055867, 0.33950875513255596]; carton_pushed_back_mm 4.404; travel_past_contact_mm 4.711 |
| 2_vacuum | OK | status Closed; gripped ['/World/Cartons/Shelf_02/accuforce_029']; gate_s 1.000 |
| 3_pull | OK | carton_disp_mm 133.829; carton_net_disp_from_rest_mm 129.892; status Closed; monitor_tripped None; monitor_max_pad_tension_N 0.550; coaxial_limit_per_pad_N 5.800; neighbour_disp_mm 0.005; neighbour_tilt_deg 0.003; carton_yaw_tilt_deg 0.020; arm_joint_err_max_rad_during_pull 0.041; pull_speed_mm_s 50.000 |
| 4a_approach | OK | carton_shift_mm 1.071; neighbour_disp_mm 0.005; gripper_carton_contacts_before_clamp 0 |
| 4b_clamp | OK | gap_mm 16.003; gap_error_mm 0.003; carton_shift_during_close_mm 0.768; finger_effort_N 24.629; force_gate_wait_s 0.000 |
| 5_release_after_clamp | OK | status Open; carton_shift_mm 0.059; max_tilt_x_so_far_deg 0.037 |
| 6_extract | OK | carton_travel_mm 150.421; gripper_travel_mm 150.586; slip_mm 0.010; carton_lift_max_mm 0.663; neighbour_disp_mm 0.533; neighbour_tilt_deg 0.040; carton_rotation_deg 0.240; carton_rear_end_y_mm 38.819; shelf_front_edge_y_mm 50.000; arm_joint_err_max_rad 0.040; extract_speed_mm_s 40.000 |
| 7_lift50 | OK | carton_rise_mm 49.934; slip_mm_total 0.014; carton_rotation_deg 0.256; carton_rotation_final_deg 0.240 |
| 8_left_home | OK | max_joint_dev_from_home_rad 0.002; carton_shift_since_lift_mm 0.000 |

* success **True**, unexpected contacts `{}`, neighbour max displacement 0.533 mm, carton max rotation 0.26 deg, perturb `{'lat_mm': 6.0, 'depth_mm': 0.0, 'yaw_deg': 0.0, 'height_mm': 0.0, 'yaw_about': 'origin'}`
* min clearance (sim hull points) mm: `{'SX.shelf_above': 43.8, 'SX.shelf_below': 35.0, 'SX.walls_trim_back': 33.9, 'SX.neighbours': 6.5, 'GR.shelf_above': 43.2, 'GR.shelf_below': 184.1, 'GR.walls_trim_back': 201.4, 'GR.neighbours': 51.6, 'GR.to_other_tool': 23.6, 'ARM.shelf_above': 75.6, 'ARM.shelf_below': 138.3, 'ARM.walls_trim_back': 86.2, 'ARM.neighbours': 72.8}`

Tracking error per segment (rad; criterion < 0.05):

| arm : segment | max joint tracking error rad | effort / drive limit | < 0.05 |
|---|---|---|---|
| left:L3 pull | 0.041 | 0.14 | yes |
| right:R4 extract | 0.040 | 0.17 | yes |
| left:L0 home->stage | 0.032 | 0.16 | yes |
| right:R0 home->waiting pose | 0.032 | 0.20 | yes |
| left:L6 ->home | 0.032 | 0.15 | yes |
| left:L0b stage->pre | 0.027 | 0.14 | yes |
| left:L4c aside 120 mm | 0.021 | 0.12 | yes |
| left:L4a retract 30 mm | 0.017 | 0.12 | yes |
| left:L1 approach | 0.016 | 0.14 | yes |
| left:hold after L0 | 0.015 | 0.12 | yes |
| left:hold after L6 | 0.014 | 0.02 | yes |
| right:hold after R0 | 0.013 | 0.16 | yes |
| left:hold after L3 | 0.010 | 0.13 | yes |
| right:R1 descent to grasp pose | 0.008 | 0.17 | yes |
| right:hold after R4 | 0.008 | 0.14 | yes |
| left:hold after L1 | 0.007 | 0.14 | yes |
| right:hold after R1 | 0.004 | 0.18 | yes |
| left:idle | 0.000 | 0.00 | yes |
| right:idle | 0.000 | 0.00 | yes |

## Isaac: S60 nominal (S with joint transits 0.6 / 0.6) = OPERATING PLAN

| step | result | values |
|---|---|---|
| 1_press | OK | compression_mm [0.27623362257145345, 0.3018125134985894, 0.34027674701064825]; carton_pushed_back_mm 4.398; travel_past_contact_mm 4.704 |
| 2_vacuum | OK | status Closed; gripped ['/World/Cartons/Shelf_02/accuforce_029']; gate_s 1.000 |
| 3_pull | OK | carton_disp_mm 133.814; carton_net_disp_from_rest_mm 129.908; status Closed; monitor_tripped None; monitor_max_pad_tension_N 0.563; coaxial_limit_per_pad_N 5.800; neighbour_disp_mm 0.008; neighbour_tilt_deg 0.004; carton_yaw_tilt_deg 0.026; arm_joint_err_max_rad_during_pull 0.039; pull_speed_mm_s 50.000 |
| 4a_approach | OK | carton_shift_mm 1.064; neighbour_disp_mm 0.008; gripper_carton_contacts_before_clamp 0 |
| 4b_clamp | OK | gap_mm 15.950; gap_error_mm -0.050; carton_shift_during_close_mm 0.649; finger_effort_N 20.593; force_gate_wait_s 0.000 |
| 5_release_after_clamp | OK | status Open; carton_shift_mm 0.120; max_tilt_x_so_far_deg 0.021 |
| 6_extract | OK | carton_travel_mm 150.462; gripper_travel_mm 150.627; slip_mm 0.030; carton_lift_max_mm 0.646; neighbour_disp_mm 0.319; neighbour_tilt_deg 0.084; carton_rotation_deg 0.192; carton_rear_end_y_mm 38.724; shelf_front_edge_y_mm 50.000; arm_joint_err_max_rad 0.043; extract_speed_mm_s 40.000 |
| 7_lift50 | OK | carton_rise_mm 49.943; slip_mm_total 0.023; carton_rotation_deg 0.208; carton_rotation_final_deg 0.205 |
| 8_left_home | OK | max_joint_dev_from_home_rad 0.004; carton_shift_since_lift_mm 0.000 |

* success **True**, unexpected contacts `{}`, neighbour max displacement 0.319 mm, carton max rotation 0.21 deg, perturb `None`
* min clearance (sim hull points) mm: `{'SX.shelf_above': 43.8, 'SX.shelf_below': 35.0, 'SX.walls_trim_back': 33.1, 'SX.neighbours': 6.5, 'GR.shelf_above': 43.2, 'GR.shelf_below': 184.1, 'GR.walls_trim_back': 206.5, 'GR.neighbours': 51.6, 'GR.to_other_tool': 23.6, 'ARM.shelf_above': 75.5, 'ARM.shelf_below': 138.4, 'ARM.walls_trim_back': 86.4, 'ARM.neighbours': 72.8}`

Tracking error per segment (rad; criterion < 0.05):

| arm : segment | max joint tracking error rad | effort / drive limit | < 0.05 |
|---|---|---|---|
| left:L0 home->stage | 0.046 | 0.16 | yes |
| right:R0 home->waiting pose | 0.046 | 0.22 | yes |
| left:L6 ->home | 0.046 | 0.16 | yes |
| right:R4 extract | 0.043 | 0.18 | yes |
| left:L3 pull | 0.039 | 0.14 | yes |
| left:L0b stage->pre | 0.028 | 0.13 | yes |
| left:hold after L6 | 0.023 | 0.02 | yes |
| left:hold after L0 | 0.023 | 0.13 | yes |
| left:L4c aside 120 mm | 0.020 | 0.12 | yes |
| right:hold after R0 | 0.020 | 0.16 | yes |
| left:L4a retract 30 mm | 0.017 | 0.12 | yes |
| left:L1 approach | 0.016 | 0.14 | yes |
| left:hold after L3 | 0.010 | 0.13 | yes |
| right:R1 descent to grasp pose | 0.009 | 0.17 | yes |
| right:hold after R4 | 0.008 | 0.15 | yes |
| left:hold after L1 | 0.007 | 0.14 | yes |
| right:hold after R1 | 0.004 | 0.18 | yes |
| left:idle | 0.000 | 0.00 | yes |
| right:idle | 0.000 | 0.00 | yes |

## Minimum clearances of the dense synchronous check (S nominal, 10 ms samples, +3 mm margins on arm-arm / tool-tool / left-tool-carton)

| rule | min slack mm over the rule | at t [s] | left segment | right segment |
|---|---|---|---|---|
| C.carton_amr | 277.6 | 28.26 | L6 ->home | idle |
| C.carton_stand | 183.0 | 28.26 | L6 ->home | idle |
| C.carton_static | 0.2 | 22.42 | idle | idle |
| L.arm_blocks | 57.6 | 14.62 | idle | idle |
| L.arm_cabinet | 71.5 | 33.14 | L6 ->home | idle |
| L.arm_carton | 51.4 | 26.08 | L4c aside 120 mm | R4 extract |
| L.robot_amr | 339.1 | 6.7 | idle | R0 home->waiting pose |
| L.robot_stand | 27.4 | 0.0 | L0 home->stage | R0 home->waiting pose |
| L.tool_cabinet | 11.1 | 2.62 | L0 home->stage | R0 home->waiting pose |
| L.tool_carton | 4.0 | 24.78 | L4c aside 120 mm | R4 extract |
| L.tool_neighbours | 3.0 | 14.22 | L1 approach | idle |
| R.arm_blocks | 58.0 | 21.28 | idle | idle |
| R.arm_cabinet | 51.9 | 18.64 | L3 pull | R1 descent to grasp pose |
| R.arm_carton | 108.9 | 24.36 | L4c aside 120 mm | R4 extract |
| R.robot_amr | 433.6 | 28.26 | L6 ->home | idle |
| R.robot_stand | 35.9 | 0.0 | L0 home->stage | R0 home->waiting pose |
| R.tool_cabinet | 28.0 | 20.94 | idle | R1 descent to grasp pose |
| R.tool_carton | 0.4 | 21.28 | idle | idle |
| R.tool_neighbours | 48.5 | 21.28 | idle | idle |
| X.arm_arm | 5.3 | 16.4 | L3 pull | R1 descent to grasp pose |
| X.tool_tool | 12.2 | 20.5 | idle | R1 descent to grasp pose |

## Mismatches / caveats

* Attempts: (1) S as specified: Isaac success, but right R4 extract tracking 0.0505 rad (> 0.05) and the schedule scan had chosen the right descent 0.1 s BEFORE the pull start (interlock violated); superseded. (2) S with `v_ext` 0.04 and `--desc-off-min 0.0`: all segments < 0.05 rad; this is the final S. S60 uses the same two changes (it is S with vj = aj = 0.6).
* S60 has R0 / L0 / L6 at 0.046 rad, i.e. close to the 0.05 criterion; S has 0.032 on those transits. R4 extract at 40 mm/s is 0.043 rad in S.
* Simulation only. The sim has no pad leakage (the real pad leaks; the vacuum gate is 1.0 s to cover it), the tracking error is the sim drive lag, not a measurement of the real ReBeL. The camera is the simulated Gemini 305 with the assumptions of `sim_camera_correction.md`; capture stop 0.6 s is an assumption.
* Nominal camera case plus one corrected lateral 6 mm case only (no pose-error sweep). The camera-correction plans use the same noise realisation as the earlier camera study (render estimate of capture cases 0 and 5).
* The corrected right waiting pose is unchanged (25 mm above the pre pose; arm-arm >= 15 mm + 3 mm margin, 5.3 mm slack in the dense check). The waiting-height scan in the export log gives slightly different static arm-arm numbers between two exports (e.g. 17.2 vs 18.1 mm at 15 mm up): the IK samples are not bit-reproducible; the 25 mm choice and the dense checks are unaffected (0 violations).
* Plan F row is copied from the earlier study (no capture stop, gates 0.5 / 0.3 / 0.3 s, pad tension 0.93 N).
* Files edited: tools/export_plan_topdown_t2_parallel.py (variants safe_S / safe_S60, `--desc-off-min`, default unchanged), tests/study_camera_correction.py (`--plan`, `--plan-prefix`, defaults unchanged). New: tests/study_report_safe.py.
* Video with the camera view (4 s) prepended, H.264 yuv420p 1920x720: `/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113/parallel_T2_safe_cam_S_nom_tiled_with_camview.mp4` (camera image `..._camview.png`, regenerated for the nominal case). Caption changes in that video: 5.5 s both arms leave, 20.3 vacuum on, 21.1 pull + right descent, 26.9 clamp, 28.4 vent, 28.9 retract / extract, 42.1 result.
* S60 video run (Isaac, second run of the S60 nominal plan, `--tag _vid`): success True, tracking 0.046 rad, cycle 29.37 s, result `tests/results/sim_parallel_safe_cam_S60v2_nom_vid.json`; video `parallel_T2_safe_cam_S60_nom_tiled_with_camview.mp4` (39.3 s; caption changes 5.5 leave, 18.2 vacuum, 19.0 pull + descent, 24.8 clamp, 26.3 vent, 26.8 retract / extract, 37.3 result).

## Reproduce

```
cd sim_assets/medical_box_tools
nice -n 19 python3 tools/export_plan_topdown_t2_parallel.py --desc-off-min 0.0 --variants 'safe_S@v_ext=0.04,safe_S60@v_ext=0.04'
nice -n 19 python3 tests/study_camera_correction.py --capture-dir <camera_capture_20261113/all> --cases-file cases_S.json --out sim_safe_kin_S_v2.json --plan topdown_T2_v7_single130_parallel_safe_S_v_ext0.04.json --plan-prefix safe_cam_S2_ --write-plans nom,lat6
nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_parallel_preseat.py --plan topdown_T2_v7_single130_parallel_safe_cam_S2_nom.json --record   # lat6: --plan ..._S2_lat6.json --perturb 6,0,0,0
python3 tests/study_report_safe.py
```
