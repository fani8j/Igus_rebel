# Peel-pouch opening with the two FINAL bag-cup modules (R1m real CAD) + wrist torque

Script `tools/bag_peel_reach2.py` (library `tools/bag_peel_reach.py`, first-run maps reused read-only); scratch URDF `/home/farhan/.cache_medicine_scratch/medicine_v7_bagcups_r1m.urdf` (v7 left tool + right gripper + both final modules from `cad/medical_box_tooling_v1/bag_cup_module`, no mirror approximation). Raw data `bag_peel_reach_r1m.json`.

## Key results (a_normal_along_rail|L_on_+n_face|R1m)
Counts are collision-checked pouch contact positions (strict gates, straight retract, even h):
* a_normal_along_rail|L_on_+n_face|R1m: straight strict 1699/1964, comfort 1190, loose 1681/1972, tilt_up 1410/1642, tilt_dn 1597/1699
* c1_tilt45_rises_to_-y|L_on_+n_face|R1m: 1429/1742 (straight strict)

## Region (best combination, straight strict)
```
{
 "x_from_amr_front_m": [
  0.012,
  0.462
 ],
 "y_lateral_m": [
  -0.322,
  0.328
 ],
 "z_height_m": [
  0.474,
  1.874
 ],
 "largest_solid_box": {
  "cells": 1056,
  "x_from_amr_front_m": [
   0.112,
   0.462
  ],
  "y_lateral_m": [
   -0.272,
   0.278
  ],
  "z_height_m": [
   0.874,
   1.874
  ]
 },
 "lift_usage_m": {
  "-0.6": 319,
  "-0.5": 150,
  "-0.4": 135,
  "-0.3": 127,
  "-0.2": 127,
  "-0.1": 128,
  "0.0": 127,
  "0.1": 130,
  "0.2": 120,
  "0.3": 129,
  "0.4": 65,
  "0.5": 81,
  "0.6": 61
 }
}
```
## Best pose (comfort rule of the first run) and its wrist torque
* pouch contact point world [0.7462, -0.0218, 1.3738], [0.2622, -0.0218, 1.3738] (x in front of the AMR, y, z); lift +0.00, sliders -0.00 / +0.00
* left: min joint margin 46.13 deg; **wrist tau J4/J5/J6 at 27 N pull + gravity, press: [-3.131, -1.775, -0.0] N m** (gravity alone [-0.02, 0.006, -0.0]); unit pull torque 0.115 N m/N; pull line to J4 / J5 axis [0.12, 0.169] m; **F_max rated (2.0 N m) = 17.2 N (binding J4 at 0 mm), max (2.5 N m) = 21.5 N**
* right: min joint margin 47.34 deg; **wrist tau J4/J5/J6 at 27 N pull + gravity, press: [3.501, -1.346, -0.0] N m** (gravity alone [-0.025, 0.044, -0.0]); unit pull torque 0.131 N m/N; pull line to J4 / J5 axis [0.133, 0.187] m; **F_max rated (2.0 N m) = 15.5 N (binding J4 at 0 mm), max (2.5 N m) = 19.3 N**

## Wrist torque over the region (F_max = min over the 0..120 mm retract, J4..J6, tool + module gravity included)
### entries chosen by joint margin / q5 (first-run rule)
* left: F_rated min / p10 / median / p90 / max = 11.5 / 13.2 / 15.8 / 17.8 / 34.0 N; share of positions >= 27 N: 0 %, >= 10 N: 100 %; F_max (2.5 N m) median 19.8 N
* right: F_rated min / p10 / median / p90 / max = 3.4 / 6.1 / 12.7 / 15.7 / 26.4 N; share of positions >= 27 N: 0 %, >= 10 N: 73 %; F_max (2.5 N m) median 16.6 N
* both arms (min of the two): min / median / p90 / max = 3.4 / 12.7 / 15.6 / 24.5 N; share >= 27 N 0 %, >= 10 N 73 %
### entries chosen by LOW WRIST TORQUE per N (re-checked for collisions)
* left: F_rated min / p10 / median / p90 / max = 11.5 / 13.9 / 16.5 / 19.8 / 52.6 N; share of positions >= 27 N: 6 %, >= 10 N: 100 %; F_max (2.5 N m) median 20.7 N
* right: F_rated min / p10 / median / p90 / max = 6.1 / 10.3 / 15.0 / 17.8 / 50.3 N; share of positions >= 27 N: 5 %, >= 10 N: 91 %; F_max (2.5 N m) median 18.6 N
* both arms (min of the two): min / median / p90 / max = 6.1 / 14.6 / 17.5 / 50.3 N; share >= 27 N 5 %, >= 10 N 91 %
* torque-ranked collision pass: 1559/1964 positions ok; gain of F_rated over the first-run entries (same position): {'n': 1506, 'median': 0.7065274545146636, 'p90': 9.227342852642673, 'max': 38.42969701425711}
* region where BOTH arms allow >= 27.0 N at <= 2.0 N m (torque-ranked, collision-checked): {"n_ok": 72, "n_tested": 1559, "x_from_amr_front_m": [0.162, 0.412], "y_lateral_m": [-0.122, 0.128], "z_height_m": [0.474, 1.874], "largest_solid_box": {"cells": 56, "x_from_amr_front_m": [0.162, 0.162], "y_lateral_m": [-0.072, 0.078], "z_height_m": [0.574, 1.874]}}
* region where BOTH arms allow >= 20.0 N at <= 2.0 N m (torque-ranked, collision-checked): {"n_ok": 95, "n_tested": 1559, "x_from_amr_front_m": [0.162, 0.412], "y_lateral_m": [-0.222, 0.128], "z_height_m": [0.474, 1.874], "largest_solid_box": {"cells": 60, "x_from_amr_front_m": [0.162, 0.162], "y_lateral_m": [-0.072, 0.078], "z_height_m": [0.474, 1.874]}}
* region where BOTH arms allow >= 15.0 N at <= 2.0 N m (torque-ranked, collision-checked): {"n_ok": 689, "n_tested": 1559, "x_from_amr_front_m": [0.012, 0.462], "y_lateral_m": [-0.322, 0.328], "z_height_m": [0.474, 1.874], "largest_solid_box": {"cells": 135, "x_from_amr_front_m": [0.162, 0.262], "y_lateral_m": [0.128, 0.328], "z_height_m": [0.774, 1.574]}}
* share of positions with both arms >= 27 N by pouch height (m): {'0.47': '3/24', '0.57': '6/74', '0.67': '7/100', '0.77': '5/109', '0.87': '5/112', '0.97': '4/114', '1.07': '5/114', '1.17': '4/113', '1.27': '5/114', '1.37': '5/114', '1.47': '5/114', '1.57': '4/113', '1.67': '4/114', '1.77': '6/114', '1.87': '4/116'}


## Best low-torque pose (max over positions of the smaller F_rated of the two arms; collision-checked)
* pouch contact point world [0.6462, 0.0782, 0.5738], [0.1622, 0.0782, 0.5738]; lift -0.60, sliders -0.00 / +0.15; collision ok True, clearances {'L_amr': 0.2847, 'L_stand': 0.096, 'R_amr': 0.2522, 'R_stand': 0.0494, 'arm_arm': 0.0606, 'tool_arm': 0.0379, 'tool_tool': 0.0379, 'L_pouch_tool': 0.016, 'L_pouch_arm': 0.0432, 'L_holder_tool': 0.1408, 'L_holder_arm': 0.2628, 'R_pouch_tool': 0.016, 'R_pouch_arm': 0.0701, 'R_holder_tool': 0.1088, 'R_holder_arm': 0.2829}
* left: roll 180 deg, q_press [-13.1, 88.0, 79.4, -0.0, 12.6, -103.1] deg, margin 51.03 deg, min |q5| 11.05 deg; tau J4/J5/J6 at 27 N press [-0.974, -1.022, -0.0] N m, unit 0.038 N m/N, pull line to J4/J5 axis [0.036, 0.169] m; **F_max rated 52.6 N, max 65.6 N** (binding J5)
* right: roll 180 deg, q_press [12.2, 83.7, 83.7, -0.0, 12.6, 12.2] deg, margin 53.68 deg, min |q5| 11.33 deg; tau J4/J5/J6 at 27 N press [1.071, -1.022, -0.0] N m, unit 0.040 N m/N, pull line to J4/J5 axis [0.04, 0.187] m; **F_max rated 50.3 N, max 62.8 N** (binding J4)

## Best pose detail
```
{
 "straight": {
  "combo": "a_normal_along_rail|L_on_+n_face|R1m",
  "variant": "straight",
  "pouch_point_world": [
   0.7462,
   -0.0218,
   1.3738
  ],
  "pouch_point_from_amr_front_lateral_height": [
   0.2622,
   -0.0218,
   1.3738
  ],
  "lift": 0.0,
  "slider_left": -0.0,
  "slider_right": 0.0,
  "arm_base_left": [
   0.3462,
   0.2282,
   1.3738
  ],
  "arm_base_right": [
   0.3462,
   -0.2317,
   1.3738
  ],
  "ok": true,
  "reach_mm": 120,
  "min_clearance_m": {
   "L_amr": 1.0672,
   "L_stand": 0.1152,
   "R_amr": 1.0349,
   "R_stand": 0.1142,
   "arm_arm": 0.0541,
   "tool_arm": 0.0379,
   "tool_tool": 0.0379,
   "L_pouch_tool": 0.016,
   "L_pouch_arm": 0.0432,
   "L_holder_tool": 0.1408,
   "L_holder_arm": 0.2628,
   "R_pouch_tool": 0.016,
   "R_pouch_arm": 0.0701,
   "R_holder_tool": 0.1088,
   "R_holder_arm": 0.2829
  },
  "fails": {},
  "arms": {
   "left": {
    "placement": "L1",
    "cup_dir": [
     -0.0,
     -1.0,
     -0.0
    ],
    "roll_deg": 180.0,
    "q_press_deg": [
     -23.0,
     61.2,
     71.0,
     0.0,
     47.9,
     -113.0
    ],
    "q_approach40_deg": [
     -18.0,
     58.6,
     75.9,
     0.0,
     45.4,
     -108.0
    ],
    "q_retract120_deg": [
     -7.1,
     55.7,
     81.7,
     -0.0,
     42.6,
     -97.1
    ],
    "min_joint_margin_deg": 46.13,
    "min_abs_q5_deg": 42.58,
    "max_step_jump_deg": 1.41,
    "joint_travel_deg": [
     15.9,
     5.5,
     10.8,
     0.0,
     5.3,
     15.9
    ],
    "torque_Nm_J1_6": {
     "step0mm": [
      -10.8,
      -2.661,
      -3.89,
      -3.111,
      -1.781,
      -0.0
     ],
     "step40mm": [
      -10.8,
      -2.102,
      -3.15,
      -3.089,
      -1.407,
      -0.0
     ],
     "step120mm": [
      -10.8,
      -0.841,
      -1.296,
      -3.06,
      -0.563,
      -0.0
     ]
    }
   },
   "right": {
    "placement": "R1m",
    "cup_dir": [
     0.0,
     1.0,
     0.0
    ],
    "roll_deg": 180.0,
    "q_press_deg": [
     16.0,
     54.8,
     78.5,
     -0.0,
     46.7,
     16.0
    ],
    "q_approach40_deg": [
     10.6,
     53.2,
     81.6,
     0.0,
     45.2,
     10.6
    ],
    "q_retract120_deg": [
     -0.8,
     52.1,
     83.8,
     0.0,
     44.2,
     -0.8
    ],
    "min_joint_margin_deg": 47.34,
    "min_abs_q5_deg": 44.15,
    "max_step_jump_deg": 1.43,
    "joint_travel_deg": [
     16.8,
     2.8,
     5.3,
     0.0,
     2.5,
     16.8
    ],
    "torque_Nm_J1_6": {
     "step0mm": [
      10.8,
      -1.878,
      -2.914,
      3.526,
      -1.391,
      -0.0
     ],
     "step40mm": [
      10.8,
      -1.251,
      -1.968,
      3.519,
      -0.926,
      -0.0
     ],
     "step120mm": [
      10.8,
      0.089,
      0.142,
      3.513,
      0.066,
      -0.0
     ]
    }
   }
  }
 }
}
```

Renders: `results/bag_peel_reach_r1m_renders/best_press_iso.png`, `results/bag_peel_reach_r1m_renders/best_press_top.png`, `results/bag_peel_reach_r1m_renders/best_press_side.png`, `results/bag_peel_reach_r1m_renders/best_press_front.png`, `results/bag_peel_reach_r1m_renders/best_retract120_iso.png`, `results/bag_peel_reach_r1m_renders/best_retract120_top.png`, `results/bag_peel_reach_r1m_renders/best_retract120_side.png`, `results/bag_peel_reach_r1m_renders/best_retract120_front.png`, `results/bag_peel_reach_r1m_renders/lowtorque_press_iso.png`, `results/bag_peel_reach_r1m_renders/lowtorque_press_top.png`, `results/bag_peel_reach_r1m_renders/lowtorque_press_side.png`, `results/bag_peel_reach_r1m_renders/lowtorque_press_front.png`, `results/bag_peel_reach_r1m_renders/lowtorque_retract120_iso.png`, `results/bag_peel_reach_r1m_renders/lowtorque_retract120_top.png`, `results/bag_peel_reach_r1m_renders/lowtorque_retract120_side.png`, `results/bag_peel_reach_r1m_renders/lowtorque_retract120_front.png`
