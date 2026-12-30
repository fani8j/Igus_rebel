# MoveIt sample pick T2 (S60 operating plan): plan-only check

Generated 2026-12-03 01:49:02.  Plan: `data/plans/topdown_T2_v7_single130_parallel_safe_S60.json` (target accuforce_029, shelf 2).  Robot model: `/home/farhan/.cache_medicine_scratch/medicine_v7.urdf`.  mock_hardware, plan only, nothing executed.

Exact command / environment:

```
ROS_DOMAIN_ID=174 ROS_LOCALHOST_ONLY=1 nice -n 19 python3 tools/moveit_sample_pick.py --padding-mm 6,8,12 --rviz
```

* ros_distro: humble
* ROS_DOMAIN_ID: 174
* ROS_LOCALHOST_ONLY: 1
* python: 3.10.12
* moveit: moveit_ros_move_group 2.5.x (Humble), OMPL RRTConnect, KDL IK 0.25 s
* launch: launch/medicine_grasp_v7.launch.py hardware_protocol:=mock_hardware (allow_trajectory_execution false)
* wall_s: 51.2

## Result

* sequence segments planned OK: **17 / 17** (controls excluded); negative controls rejected: 4 / 4
* informational rows (not counted, expected to fail): R1r - the plan starts the right descent while the left arm is still at the press pose and relies on the left arm already pulling away; with the left arm frozen at the press pose the right fingers hit arm_left_link5.  The timed combination is covered by the parallel check.
* parallel check: **789 / 789** states valid (dt 0.04 s), 0 invalid
* move_group lost part of its scene state (target ACM pairs / world objects) 0 time(s) between service calls; every such case was detected (state compared before / after each call) and the call repeated: []

## Per segment

| id | segment | kind | planner | ok | fraction | error | plan time s | path states checked / invalid | end vs plan (rad) | contacts |
|---|---|---|---|---|---|---|---|---|---|---|
| F0 | right gripper pre-open 24 -> 7.5 mm (straddle gap 23 mm) | ompl | OMPL RRTConnect (move_group default), joint goal | **yes** | - | SUCCESS | 0.154 | 11 / 0 | 0.0001 | - |
| L0 | left home -> stage (plan L0) | ompl | OMPL RRTConnect (move_group default), joint goal | **yes** | - | SUCCESS | 3.14 | 79 / 0 | 0.0010 | - |
| R0 | right home -> waiting pose S above the grasp (plan R0) | ompl | OMPL RRTConnect (move_group default), joint goal | **yes** | - | SUCCESS | 1.327 | 62 / 0 | 0.0008 | - |
| L0b | left stage -> pre pose (120 mm) | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **yes** | 1.0 | SUCCESS | 0.019 | 10 / 0 | 0.0000 | - |
| L1a | left approach, first 40 mm (pads clear of the carton) | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **yes** | 1.0 | SUCCESS | 0.009 | 7 / 0 | 0.0000 | - |
| L1b | left press: last 10 mm, pads touch + compress 5 mm  [allow tool<->target] | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **yes** | 1.0 | SUCCESS | 0.003 | 5 / 0 | 0.0000 | - |
| R1r | right descent S -> grasp pose (100 mm), INFORMATIONAL: left arm frozen at the press pose of t = 13.43 s (the plan has it pulling away from 13.53 s), carton in the row  [allow tool<->target] | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **NO** | 0.5333 | SUCCESS | 0.256 | 4 / 0 | - | {'path_fraction': 0.429, 'contacts': [['arm_left_link5', 'arm_right_finger_right']], 'depth_m': 0.00138} |
| L3a | left pull, first 5 mm: pad decompression, carton does not move  [allow tool<->target] | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **yes** | 1.0 | SUCCESS | 0.003 | 4 / 0 | 0.0000 | - |
| L3b | left pull 130 mm with the carton attached to the tool (touch link = tool) | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **yes** | 1.0 | SUCCESS | 0.024 | 13 / 0 | 0.0000 | - |
| R1p | right descent S -> grasp pose (100 mm), carton pulled 130 mm and held by the left tool | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **yes** | 1.0 | SUCCESS | 0.013 | 8 / 0 | 0.0000 | - |
| CL | clamp: fingers 7.5 -> 4 mm (pad gap 16 mm = carton thickness)  [allow finger<->target] | ompl | OMPL RRTConnect (move_group default), joint goal | **yes** | - | SUCCESS | 0.064 | 4 / 0 | 0.0001 | - |
| VENT | vent: detach target from the left tool, attach to the right gripper (state check at t_vent; pads still on the surface)  [allow tool<->target] | attach-switch | - | **yes** | - | - | - | - / - | - | - |
| L4a1 | left retract, first 5 mm (lift-off of the released pads)  [allow tool<->target] | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **yes** | 1.0 | SUCCESS | 0.002 | 3 / 0 | 0.0000 | - |
| L4a2 | left retract, remaining 25 mm | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **yes** | 1.0 | SUCCESS | 0.005 | 4 / 0 | 0.0000 | - |
| L4c | left aside 120 mm (cabinet -X) | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **yes** | 1.0 | SUCCESS | 0.019 | 9 / 0 | 0.0000 | - |
| R4 | right extract 152 mm with the carton clamped (left arm held at the end of its aside move, plan t = 24.62 s) | cartesian | /compute_cartesian_path (KDL, avoid_collisions=True, max_step 5 mm) | **yes** | 1.0 | SUCCESS | 0.016 | 16 / 0 | 0.0000 | - |
| L6 | left aside -> home (plan L6, right arm and carton mid-extract at the plan time) | ompl | OMPL RRTConnect (move_group default), joint goal | **yes** | - | SUCCESS | 2.73 | 71 / 0 | 0.0009 | - |
| LIFT | lift joint +50 mm with the carton attached to the right gripper (group gantry) | ompl | OMPL RRTConnect (move_group default), joint goal | **yes** | - | SUCCESS | 0.211 | 10 / 0 | 0.0001 | - |

## Negative controls (allowance removed; the plan is expected to be REJECTED)

| id | what | fraction | error | contacts / first invalid state | result |
|---|---|---|---|---|---|
| L1b-ctrl | left press: last 10 mm, pads touch + compress 5 mm  [allow tool<->target] WITHOUT the allowance | 0.5 | SUCCESS | {'path_fraction': 0.5, 'contacts': [['arm_left_suction_tool', 'target_carton']], 'depth_m': 0.00037} | as expected (rejected) |
| L3a-ctrl | left pull, first 5 mm: pad decompression, carton does not move  [allow tool<->target] WITHOUT the allowance | 0.0 | SUCCESS | [['arm_left_suction_tool', 'target_carton']] | as expected (rejected) |
| CL-ctrl | clamp WITHOUT the finger<->target allowance | - | SUCCESS | [['arm_right_finger_left', 'target_carton']] | as expected (rejected) |
| L4a1-ctrl | left retract, first 5 mm (lift-off of the released pads)  [allow tool<->target] WITHOUT the allowance | 1.0 | SUCCESS | [['arm_left_suction_tool', 'target_carton']] | as expected (rejected) |

## Parallel check (both arms + lift + fingers + carton, plan timeline)

789 states (dt <= 0.04 s plus every phase boundary) through `/check_state_validity`; windows (s): {"press_allow_from": 10.791, "decompression_end": 13.865, "clamp_start": 19.183, "vent": 20.733, "liftoff_allow_until": 21.433}.

**No contact in any state.**

### Information sweeps with link padding on every robot link (NOT part of the result)

The same 789-state sweep with the robot links padded (MoveIt pads meshes approximately, so the numbers are indicative).  The carton inside its 1 mm slot (shelf board, neighbours 028 / 030) is always flagged once padded: that is the design clearance of the pulled carton, not a robot contact.  Robot-versus-world pairs show where the plan gets close:

| padding mm | valid / states | robot pairs that touch (excluding the carton slot) | time window s |
|---|---|---|---|
| 6.0 | 493 / 789 | none | - |
| 8.0 | 415 / 789 | arm_left_suction_tool - target_carton; arm_left_suction_tool - neighbour_accuforce_028; arm_left_suction_tool - neighbour_accuforce_030 | 10.64-10.76; 10.96-13.96; 11.0-13.96 |
| 12.0 | 256 / 789 | arm_left_suction_tool - target_carton; arm_left_suction_tool - neighbour_accuforce_028; arm_left_suction_tool - neighbour_accuforce_030 | 10.24-10.76; 10.44-14.12; 10.44-14.12 |

## Planning scene objects (frame `world`; sizes are the cabinet-frame x / y / z extents in mm, centre in the cabinet frame)

Counts: cabinet 15, neighbour 68, stock 14, target 1, total 98.  Cabinet -> world: R = [[1.1102230246251565e-16, 1.0, 0.0], [-1.0, 1.1102230246251565e-16, 0.0], [0.0, 0.0, 1.0]], t = [0.864, 0.07600000000000004, 0.0].

| id | kind | size mm (x y z) | centre in cabinet m | note |
|---|---|---|---|---|
| cabinet_Body_Left | cabinet | 20.0 x 440.0 x 2160.0 | -0.500, 0.220, 1.080 |  |
| cabinet_Body_Right | cabinet | 20.0 x 440.0 x 2160.0 | 0.500, 0.220, 1.080 |  |
| cabinet_Body_Bottom | cabinet | 980.0 x 440.0 x 20.0 | 0.000, 0.220, 0.010 |  |
| cabinet_Body_Back | cabinet | 980.0 x 40.0 x 2140.0 | 0.000, 0.420, 1.090 |  |
| cabinet_FrontTrim_Left | cabinet | 18.0 x 12.0 x 2160.0 | -0.481, 0.006, 1.080 |  |
| cabinet_FrontTrim_Right | cabinet | 18.0 x 12.0 x 2160.0 | 0.481, 0.006, 1.080 |  |
| cabinet_Shelf_01 | cabinet | 980.0 x 350.0 x 20.0 | 0.000, 0.225, 0.160 |  |
| cabinet_Shelf_02 | cabinet | 980.0 x 350.0 x 20.0 | 0.000, 0.225, 0.480 |  |
| cabinet_Shelf_03 | cabinet | 980.0 x 350.0 x 20.0 | 0.000, 0.225, 0.730 |  |
| cabinet_Shelf_04 | cabinet | 980.0 x 350.0 x 20.0 | 0.000, 0.225, 1.010 |  |
| cabinet_Shelf_05 | cabinet | 980.0 x 350.0 x 20.0 | 0.000, 0.225, 1.340 |  |
| cabinet_Shelf_06 | cabinet | 980.0 x 350.0 x 20.0 | 0.000, 0.225, 1.650 |  |
| cabinet_Shelf_07 | cabinet | 980.0 x 350.0 x 20.0 | 0.000, 0.225, 1.950 |  |
| cabinet_TopClosedPanel | cabinet | 980.0 x 20.0 x 200.0 | 0.000, 0.010, 2.060 |  |
| cabinet_BottomClosedPanel | cabinet | 980.0 x 20.0 x 150.0 | 0.000, 0.010, 0.075 |  |
| neighbour_s1_ultimaster_nagomi_024 | neighbour | 16.0 x 295.0 x 250.0 | -0.089, 0.217, 0.296 | ultimaster_nagomi |
| neighbour_s1_ultimaster_nagomi_025 | neighbour | 16.0 x 295.0 x 250.0 | -0.072, 0.217, 0.296 | ultimaster_nagomi |
| neighbour_s1_ultimaster_nagomi_026 | neighbour | 16.0 x 295.0 x 250.0 | -0.055, 0.217, 0.296 | ultimaster_nagomi |
| neighbour_s1_ultimaster_nagomi_027 | neighbour | 16.0 x 295.0 x 250.0 | -0.038, 0.217, 0.296 | ultimaster_nagomi |
| neighbour_s1_ultimaster_nagomi_028 | neighbour | 16.0 x 295.0 x 250.0 | -0.021, 0.217, 0.296 | ultimaster_nagomi |
| neighbour_s1_ultimaster_nagomi_029 | neighbour | 16.0 x 295.0 x 250.0 | -0.004, 0.217, 0.296 | ultimaster_nagomi |
| neighbour_s1_ultimaster_nagomi_030 | neighbour | 16.0 x 295.0 x 250.0 | 0.013, 0.217, 0.296 | ultimaster_nagomi |
| neighbour_s1_ultimaster_nagomi_031 | neighbour | 16.0 x 295.0 x 250.0 | 0.030, 0.217, 0.296 | ultimaster_nagomi |
| neighbour_s1_ultimaster_nagomi_032 | neighbour | 16.0 x 295.0 x 250.0 | 0.047, 0.217, 0.296 | ultimaster_nagomi |
| neighbour_s1_ultimaster_nagomi_033 | neighbour | 16.0 x 295.0 x 250.0 | 0.064, 0.217, 0.296 | ultimaster_nagomi |
| neighbour_s1_ultimaster_nagomi_034 | neighbour | 16.0 x 295.0 x 250.0 | 0.081, 0.217, 0.296 | ultimaster_nagomi |
| stock_s1_0 | stock | 390.0 x 295.0 x 250.0 | -0.293, 0.217, 0.296 | 23 cartons (ultimaster_nagomi) |
| stock_s1_1 | stock | 390.0 x 295.0 x 250.0 | 0.285, 0.217, 0.296 | 23 cartons (ultimaster_nagomi) |
| neighbour_accuforce_025 | neighbour | 16.0 x 250.0 x 220.0 | -0.072, 0.195, 0.601 | accuforce |
| neighbour_accuforce_026 | neighbour | 16.0 x 250.0 x 220.0 | -0.055, 0.195, 0.601 | accuforce |
| neighbour_accuforce_027 | neighbour | 16.0 x 250.0 x 220.0 | -0.038, 0.195, 0.601 | accuforce |
| neighbour_accuforce_028 | neighbour | 16.0 x 250.0 x 220.0 | -0.021, 0.195, 0.601 | accuforce |
| neighbour_accuforce_030 | neighbour | 16.0 x 250.0 x 220.0 | 0.013, 0.195, 0.601 | accuforce |
| neighbour_accuforce_031 | neighbour | 16.0 x 250.0 x 220.0 | 0.030, 0.195, 0.601 | accuforce |
| neighbour_accuforce_032 | neighbour | 16.0 x 250.0 x 220.0 | 0.047, 0.195, 0.601 | accuforce |
| neighbour_accuforce_033 | neighbour | 16.0 x 250.0 x 220.0 | 0.064, 0.195, 0.601 | accuforce |
| stock_s2_0 | stock | 407.0 x 250.0 x 220.0 | -0.284, 0.195, 0.601 | 24 cartons (accuforce) |
| stock_s2_1 | stock | 407.0 x 250.0 x 220.0 | 0.277, 0.195, 0.601 | 24 cartons (accuforce) |
| neighbour_s3_agent_monorail_025 | neighbour | 15.0 x 250.0 x 230.0 | -0.096, 0.195, 0.856 | agent_monorail |
| neighbour_s3_agent_monorail_026 | neighbour | 15.0 x 250.0 x 230.0 | -0.080, 0.195, 0.856 | agent_monorail |
| neighbour_s3_agent_monorail_027 | neighbour | 15.0 x 250.0 x 230.0 | -0.064, 0.195, 0.856 | agent_monorail |
| neighbour_s3_agent_monorail_028 | neighbour | 15.0 x 250.0 x 230.0 | -0.048, 0.195, 0.856 | agent_monorail |
| neighbour_s3_agent_monorail_029 | neighbour | 15.0 x 250.0 x 230.0 | -0.032, 0.195, 0.856 | agent_monorail |
| neighbour_s3_agent_monorail_030 | neighbour | 15.0 x 250.0 x 230.0 | -0.016, 0.195, 0.856 | agent_monorail |
| neighbour_s3_conqueror_nc_pro_001 | neighbour | 12.0 x 250.0 x 230.0 | 0.006, 0.195, 0.856 | conqueror_nc_pro |
| neighbour_s3_conqueror_nc_pro_002 | neighbour | 12.0 x 250.0 x 230.0 | 0.019, 0.195, 0.856 | conqueror_nc_pro |
| neighbour_s3_conqueror_nc_pro_003 | neighbour | 12.0 x 250.0 x 230.0 | 0.032, 0.195, 0.856 | conqueror_nc_pro |
| neighbour_s3_conqueror_nc_pro_004 | neighbour | 12.0 x 250.0 x 230.0 | 0.045, 0.195, 0.856 | conqueror_nc_pro |
| neighbour_s3_conqueror_nc_pro_005 | neighbour | 12.0 x 250.0 x 230.0 | 0.058, 0.195, 0.856 | conqueror_nc_pro |
| neighbour_s3_conqueror_nc_pro_006 | neighbour | 12.0 x 250.0 x 230.0 | 0.071, 0.195, 0.856 | conqueror_nc_pro |
| neighbour_s3_conqueror_nc_pro_007 | neighbour | 12.0 x 250.0 x 230.0 | 0.084, 0.195, 0.856 | conqueror_nc_pro |
| stock_s3_0 | stock | 383.0 x 250.0 x 230.0 | -0.296, 0.195, 0.856 | 24 cartons (agent_monorail) |
| stock_s3_1 | stock | 389.0 x 250.0 x 230.0 | 0.286, 0.195, 0.856 | 30 cartons (conqueror_nc_pro) |
| neighbour_s4_angiolite_024 | neighbour | 16.0 x 250.0 x 240.0 | -0.089, 0.195, 1.141 | angiolite |
| neighbour_s4_angiolite_025 | neighbour | 16.0 x 250.0 x 240.0 | -0.072, 0.195, 1.141 | angiolite |
| neighbour_s4_angiolite_026 | neighbour | 16.0 x 250.0 x 240.0 | -0.055, 0.195, 1.141 | angiolite |
| neighbour_s4_angiolite_027 | neighbour | 16.0 x 250.0 x 240.0 | -0.038, 0.195, 1.141 | angiolite |
| neighbour_s4_angiolite_028 | neighbour | 16.0 x 250.0 x 240.0 | -0.021, 0.195, 1.141 | angiolite |
| neighbour_s4_angiolite_029 | neighbour | 16.0 x 250.0 x 240.0 | -0.004, 0.195, 1.141 | angiolite |
| neighbour_s4_angiolite_030 | neighbour | 16.0 x 250.0 x 240.0 | 0.013, 0.195, 1.141 | angiolite |
| neighbour_s4_angiolite_031 | neighbour | 16.0 x 250.0 x 240.0 | 0.030, 0.195, 1.141 | angiolite |
| neighbour_s4_angiolite_032 | neighbour | 16.0 x 250.0 x 240.0 | 0.047, 0.195, 1.141 | angiolite |
| neighbour_s4_angiolite_033 | neighbour | 16.0 x 250.0 x 240.0 | 0.064, 0.195, 1.141 | angiolite |
| neighbour_s4_angiolite_034 | neighbour | 16.0 x 250.0 x 240.0 | 0.081, 0.195, 1.141 | angiolite |
| stock_s4_0 | stock | 390.0 x 250.0 x 240.0 | -0.293, 0.195, 1.141 | 23 cartons (angiolite) |
| stock_s4_1 | stock | 390.0 x 250.0 x 240.0 | 0.285, 0.195, 1.141 | 23 cartons (angiolite) |
| neighbour_s5_agent_monorail_025 | neighbour | 15.0 x 250.0 x 230.0 | -0.096, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_026 | neighbour | 15.0 x 250.0 x 230.0 | -0.080, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_027 | neighbour | 15.0 x 250.0 x 230.0 | -0.064, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_028 | neighbour | 15.0 x 250.0 x 230.0 | -0.048, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_029 | neighbour | 15.0 x 250.0 x 230.0 | -0.032, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_030 | neighbour | 15.0 x 250.0 x 230.0 | -0.016, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_031 | neighbour | 15.0 x 250.0 x 230.0 | -0.001, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_032 | neighbour | 15.0 x 250.0 x 230.0 | 0.016, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_033 | neighbour | 15.0 x 250.0 x 230.0 | 0.032, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_034 | neighbour | 15.0 x 250.0 x 230.0 | 0.048, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_035 | neighbour | 15.0 x 250.0 x 230.0 | 0.064, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_036 | neighbour | 15.0 x 250.0 x 230.0 | 0.080, 0.195, 1.466 | agent_monorail |
| neighbour_s5_agent_monorail_037 | neighbour | 15.0 x 250.0 x 230.0 | 0.096, 0.195, 1.466 | agent_monorail |
| stock_s5_0 | stock | 383.0 x 250.0 x 230.0 | -0.296, 0.195, 1.466 | 24 cartons (agent_monorail) |
| stock_s5_1 | stock | 383.0 x 250.0 x 230.0 | 0.295, 0.195, 1.466 | 24 cartons (agent_monorail) |
| neighbour_s6_accuforce_004 | neighbour | 16.0 x 250.0 x 220.0 | -0.097, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_005 | neighbour | 16.0 x 250.0 x 220.0 | -0.080, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_006 | neighbour | 16.0 x 250.0 x 220.0 | -0.063, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_007 | neighbour | 16.0 x 250.0 x 220.0 | -0.046, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_008 | neighbour | 16.0 x 250.0 x 220.0 | -0.029, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_009 | neighbour | 16.0 x 250.0 x 220.0 | -0.012, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_010 | neighbour | 16.0 x 250.0 x 220.0 | 0.005, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_011 | neighbour | 16.0 x 250.0 x 220.0 | 0.022, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_012 | neighbour | 16.0 x 250.0 x 220.0 | 0.039, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_013 | neighbour | 16.0 x 250.0 x 220.0 | 0.056, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_014 | neighbour | 16.0 x 250.0 x 220.0 | 0.073, 0.195, 1.771 | accuforce |
| neighbour_s6_accuforce_015 | neighbour | 16.0 x 250.0 x 220.0 | 0.090, 0.195, 1.771 | accuforce |
| stock_s6_0 | stock | 322.0 x 250.0 x 240.0 | -0.327, 0.195, 1.781 | 19 cartons (angiolite) |
| stock_s6_1 | stock | 50.0 x 250.0 x 220.0 | -0.131, 0.195, 1.771 | 3 cartons (accuforce) |
| stock_s6_2 | stock | 50.0 x 250.0 x 220.0 | 0.124, 0.195, 1.771 | 3 cartons (accuforce) |
| stock_s6_3 | stock | 311.0 x 250.0 x 230.0 | 0.321, 0.195, 1.776 | 24 cartons (conqueror_nc_pro) |
| target_carton | target | 16.0 x 250.0 x 220.0 | -0.004, 0.195, 0.601 | accuforce_029 |
