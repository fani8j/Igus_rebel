# SIM_CHECK: suction tool v6 in the full-robot shelf-pick simulation

Question: does the left arm with the v6 tool (v5 + SE4710 + PL3307-B, 0.2199 kg, 24 solids, 65 collision pieces) still do the committed front picks T3, T4, T5, T6, T7, T8, E1 with the committed parking poses and joint plans?
**Answer: yes.** The kinematic regression passes at every committed pose with the same joint plans (bit-identical), and the Isaac Sim full-robot run succeeds for all 7 targets (every step OK, no unexpected contact, no robot-cabinet contact). The numbers differ slightly from the committed run (new mass / inertia / collision pieces change the contact dynamics); details below. Nothing committed was overwritten.

## Files (all new, suffix _v6)
* Tool: `cad/medical_box_tooling_v1/suction_tool_v6/` (this folder). Scratch URDF `/home/farhan/.cache_medicine_scratch/medicine_v6.urdf` = `medicine.urdf` with the `arm_left_suction_tool` link and its frame joints (up to `arm_left_pad_3_suction_frame_joint`) replaced by the v6 xacro macro output (`xacro` with `ROS_DOMAIN_ID=177 ROS_LOCALHOST_ONLY=1`, mesh URIs absolute `file://` to `suction_tool_v6/meshes`); `check_urdf` OK (also has the new link `arm_left_scanner_optical_frame`).
* `sim_assets/medical_box_tools/`: `usd/left_suction_tool_arm_left_v6.usda`, `usd/d200_dual_arm_medical_v6.usda`, `usd/cabinet_robot_test_scene_v6.usda`; `data/plans/front_{T3,T4,T5,T6,T7,T8,E1}_v6.json`; `tests/results/cabinet_grasp_robot_front_v6.json` (the run), `cabinet_grasp_robot_front_v6_T5only.json` (first T5 check, run with a slightly earlier build of the same tool, ledge widths 2 mm instead of 3 mm: success), `cabinet_grasp_robot_front_v5_rerun.json` (committed scene re-run now, see determinism), `tool_variant_regression_v6.json` / `_cap8000.json`, `compare_front_v6.json`; new scripts `tools/build_v6_usd.py`, `tools/regress_tool_variant.py`, `tools/summarize_tool_regression.py`, `tests/compare_robot_runs.py`.
* Changes to existing scripts (all additive, defaults unchanged): `tools/robot_kin.py` (`file://` mesh URIs allowed next to `package://`), `tools/export_plan.py` (`--urdf`, `--suffix`), `tools/build_tool_usd.py` (env `USD_SUFFIX`, default `''`; categories `scanner_*` / `decoder_*` -> camera material; env `SUCTION_TOOL` already existed), `tests/test_cabinet_grasp_robot.py` (`--scene`, `--plans-suffix`). The committed USDs, plans and results were not touched (`git status`: only new files + these 4 modified scripts).

## 1. Kinematic regression (plain Python, `tools/parking.py` Evaluator, full front sequence both arms, same clearance rules)
Committed parking poses of `tests/results/amr_parking_front.json` (d, lateral, lift, sliders unchanged). Each target was evaluated with the committed scratch URDF (v5, reference run) and with `medicine_v6.urdf`. **All 7 targets pass with v6; the joint margins are identical to the committed ones (the TCP frames and the kinematics did not change); the closest approach to the neighbours is the pads, so `left.tool_neighbours` is identical.** No new parking pose had to be searched.
Primary run (collision sample cap 1500 points per link = the committed setting); "min slack" = the smallest clearance minus its rule limit over all rules (tool-neighbours 3 mm, arm / robot-stand / arm-arm 15 mm, tool-tool 10 mm):
| target | pass v5 / v6 | joint margin deg (committed / v6) | left.tool_neighbours mm (committed / v5 run / v6) | left.tool_cabinet mm (committed / v5 run / v6) | min slack over all rules, mm over the limit (v5 run -> v6, rule) |
|---|---|---|---|---|---|
| T3 | True / True | 4.65 / 4.65 | 5.6 / 5.6 / 5.6 | 31.7 / 31.66 / 31.56 | 2.6 (left.tool_neighbours) -> 2.6 (left.tool_neighbours) |
| T4 | True / True | 4.65 / 4.65 | 4.1 / 4.1 / 4.1 | 31.7 / 31.66 / 31.56 | 1.1 (left.tool_neighbours) -> 1.1 (left.tool_neighbours) |
| T5 | True / True | 6.20 / 6.20 | 6.1 / 6.1 / 6.1 | 46.2 / 46.18 / 45.75 | 3.1 (left.tool_neighbours) -> 3.1 (left.tool_neighbours) |
| T6 | True / True | 7.20 / 7.20 | 5.6 / 5.6 / 5.6 | 41.2 / 41.2 / 40.75 | 2.6 (left.tool_neighbours) -> 2.6 (left.tool_neighbours) |
| T7 | True / True | 7.48 / 7.48 | 6.1 / 6.1 / 6.1 | 36.2 / 36.22 / 35.75 | 3.1 (left.tool_neighbours) -> 3.1 (left.tool_neighbours) |
| T8 | True / True | 7.20 / 7.20 | 4.1 / 4.1 / 4.1 | 41.2 / 41.2 / 40.75 | 1.1 (left.tool_neighbours) -> 1.1 (left.tool_neighbours) |
| E1 | True / True | 4.65 / 4.65 | 5.6 / 5.6 / 5.6 | 31.7 / 31.66 / 31.56 | 2.6 (left.tool_neighbours) -> 2.6 (left.tool_neighbours) |

Dense check (cap 8000 points per link for both URDFs, in case the thinning of the larger v6 collision set hid a close point):
| target | pass v5 / v6 | joint margin deg (committed / v6) | left.tool_neighbours mm (committed / v5 run / v6) | left.tool_cabinet mm (committed / v5 run / v6) | min slack over all rules, mm over the limit (v5 run -> v6, rule) |
|---|---|---|---|---|---|
| T3 | True / True | 4.65 / 4.65 | 5.6 / 5.6 / 5.6 | 31.7 / 31.48 / 31.41 | 2.6 (left.tool_neighbours) -> 2.6 (left.tool_neighbours) |
| T4 | True / True | 4.65 / 4.65 | 4.1 / 4.1 / 4.1 | 31.7 / 31.48 / 31.41 | 1.1 (left.tool_neighbours) -> 1.1 (left.tool_neighbours) |
| T5 | True / True | 6.20 / 6.20 | 6.1 / 6.1 / 6.1 | 46.2 / 45.64 / 45.6 | 3.1 (left.tool_neighbours) -> 3.1 (left.tool_neighbours) |
| T6 | True / True | 7.20 / 7.20 | 5.6 / 5.6 / 5.6 | 41.2 / 40.64 / 40.6 | 2.6 (left.tool_neighbours) -> 2.6 (left.tool_neighbours) |
| T7 | True / True | 7.48 / 7.48 | 6.1 / 6.1 / 6.1 | 36.2 / 35.64 / 35.6 | 3.1 (left.tool_neighbours) -> 3.1 (left.tool_neighbours) |
| T8 | True / True | 7.20 / 7.20 | 4.1 / 4.1 / 4.1 | 41.2 / 40.64 / 40.6 | 1.1 (left.tool_neighbours) -> 1.1 (left.tool_neighbours) |
| E1 | True / True | 4.65 / 4.65 | 5.6 / 5.6 / 5.6 | 31.7 / 31.48 / 31.41 | 2.6 (left.tool_neighbours) -> 2.6 (left.tool_neighbours) |
Notes: (a) the committed `min_clearance_m` values come from the original search run and differ from a re-evaluation by up to 4 mm for `robot_stand` (sample thinning), also for v5 itself; v5 re-run -> v6 differences are <= 0.5 mm for the tool-cabinet rule and 2.2 mm for tool-tool (362.5 -> 362.9 mm, random thinning); (b) in the dense run the IK / stage-variant choice differs from the committed one for T3, T4, E1 (the first right-arm variant fails in both v5 and v6 with `tool_cabinet` of the GRIPPER, unrelated to the tool), the arm-arm figures in that table belong to a different variant; (c) joint margin = 4.65 / 4.65 / 6.20 / 7.20 / 7.48 / 7.20 / 4.65 deg (T3, T4, T5, T6, T7, T8, E1), unchanged. Raw data: `tests/results/tool_variant_regression_v6*.json`.
**Plans**: `tools/export_plan.py --urdf medicine_v6.urdf --suffix _v6` re-exports the plans with the v6 URDF: every joint trajectory and time stamp is **bit-identical (max difference 0.0)** to the committed `data/plans/front_<T>.json`, so the committed plans are valid for v6 as they are; the `_v6` copies were used for the Isaac run anyway.

## 2. Isaac Sim 5.1 full robot (`tests/test_cabinet_grasp_robot.py --mode front --targets T3,T4,T5,T6,T7,T8,E1 --scene cabinet_robot_test_scene_v6.usda --plans-suffix _v6 --out cabinet_grasp_robot_front_v6.json`, headless, no `--record`)
All other inputs as the committed run (same cabinet, same D200 rig, same gripper, same physics settings, domain 170 forced by the test, no ROS bridge). Only the left tool USD differs (v6 meshes, mass 0.2199 kg, inertia from the CAD, 65 collision pieces, `scanner_optical_frame` as an additional Xform).
**Determinism**: re-running the committed scene (v5 tool) now (`cabinet_grasp_robot_front_v5_rerun.json`) gives a result **bit-identical** to the committed `cabinet_grasp_robot_front.json` (only the video file names / frame counts differ, 5 of 235 leaves per target). So every difference in the v6 run is caused by the tool change, not by simulation noise; because the contact dynamics are chaotic at the 0.1 mm level (a few contact events, 3 pads on a 100 mm pull) small differences are expected as soon as the mass or the collision pieces change.
Summary per target (committed / v6):
| target | success (committed / v6) | all steps ok | unexpected contacts | robot-cabinet contacts | neighbour disp mm (limit 3) | neighbour tilt deg (limit 5) | SX.neighbours min clearance mm | SX.walls_trim_back mm | arm joint err max mrad | effort ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| T3 | True / True | True | none | none | 0.58 / 0.12 | 0.41 / 0.06 | 6.04 / 6.04 | 145.4 / 141.2 | 38.5 / 38.5 | 0.147 / 0.147 |
| T4 | True / True | True | none | none | 0.10 / 1.47 | 0.05 / 0.80 | 4.54 / 4.54 | 102.7 / 102.7 | 38.5 / 38.5 | 0.147 / 0.147 |
| T5 | True / True | True | none | none | 0.38 / 0.39 | 0.15 / 0.17 | 6.57 / 6.57 | 325.5 / 325.0 | 38.5 / 38.5 | 0.137 / 0.137 |
| T6 | True / True | True | none | none | 0.45 / 0.67 | 0.14 / 0.42 | 6.08 / 6.08 | 325.4 / 325.4 | 38.5 / 38.5 | 0.131 / 0.131 |
| T7 | True / True | True | none | none | 0.64 / 1.64 | 0.23 / 0.21 | 6.58 / 6.58 | 325.3 / 325.3 | 38.5 / 38.5 | 0.130 / 0.131 |
| T8 | True / True | True | none | none | 0.57 / 0.48 | 0.22 / 0.20 | 4.58 / 4.58 | 90.4 / 90.4 | 38.5 / 38.5 | 0.131 / 0.132 |
| E1 | True / True | True | none | none | 1.30 / 0.12 | 0.63 / 0.08 | 6.04 / 6.04 | 325.5 / 322.8 | 38.5 / 38.5 | 0.147 / 0.147 |
Step values (committed / v6):
| target | 1_press push-back mm | 3_pull net mm | pad tension max N | 4b_clamp shift mm | 6_extract slip mm | 6_extract carton rotation deg | 7_lift50 rise mm |
|---|---|---|---|---|---|---|---|
| T3 | 4.49 / 4.49 | 100.61 / 99.90 | 0.74 / 0.35 | 0.62 / 0.66 | 0.103 / 0.075 | 0.151 / 0.158 | 50.05 / 50.18 |
| T4 | 4.60 / 4.60 | 100.61 / 99.90 | 0.72 / 0.30 | 0.65 / 0.75 | 0.092 / 0.109 | 0.158 / 0.230 | 50.18 / 50.10 |
| T5 | 4.47 / 4.47 | 99.88 / 100.58 | 0.35 / 0.74 | 0.79 / 0.78 | 0.290 / 0.113 | 0.243 / 0.244 | 49.82 / 50.00 |
| T6 | 4.58 / 4.58 | 99.85 / 99.85 | 0.31 / 0.32 | 0.81 / 0.88 | 0.080 / 0.122 | 0.212 / 0.208 | 50.20 / 50.04 |
| T7 | 4.68 / 4.68 | 99.85 / 99.85 | 0.29 / 0.28 | 0.84 / 0.84 | 0.031 / 0.085 | 0.242 / 0.249 | 50.15 / 50.20 |
| T8 | 4.69 / 4.69 | 99.85 / 100.57 | 0.28 / 0.73 | 0.84 / 0.86 | 0.101 / 0.071 | 0.229 / 0.184 | 50.24 / 50.20 |
| E1 | 4.49 / 4.49 | 99.90 / 99.90 | 0.34 / 0.34 | 0.62 / 0.63 | 0.191 / 0.030 | 0.190 / 0.168 | 50.06 / 50.15 |
Key metrics, committed / v6 (`tests/compare_robot_runs.py`; the json `compare_front_v6.json` has every leaf):
| target | success (committed / v6) | press push-back mm | pull net mm | pad tension max N | nb disp mm | nb tilt deg | clamp shift mm | extract slip mm | lift rise mm | carton rot deg | arm joint err max mrad | effort ratio | min clr SX.neighbours mm | min clr GR.neighbours mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T3 | True / True | 4.49 / 4.49 | 101 / 99.9 | 0.74 / 0.346 | 0.58 / 0.123 | 0.412 / 0.0614 | 0.622 / 0.657 | 0.103 / 0.0753 | 50 / 50.2 | 0.151 / 0.158 | 38.5 / 38.5 | 0.147 / 0.147 | 6.04 / 6.04 | 44.6 / 44.6 |
| T4 | True / True | 4.6 / 4.6 | 101 / 99.9 | 0.719 / 0.296 | 0.105 / 1.47 | 0.0522 / 0.803 | 0.652 / 0.751 | 0.0919 / 0.109 | 50.2 / 50.1 | 0.158 / 0.23 | 38.5 / 38.5 | 0.147 / 0.147 | 4.54 / 4.54 | 44.6 / 44.6 |
| T5 | True / True | 4.47 / 4.47 | 99.9 / 101 | 0.347 / 0.738 | 0.377 / 0.389 | 0.155 / 0.172 | 0.793 / 0.78 | 0.29 / 0.113 | 49.8 / 50 | 0.243 / 0.244 | 38.5 / 38.5 | 0.137 / 0.137 | 6.57 / 6.57 | 44.5 / 44.5 |
| T6 | True / True | 4.58 / 4.58 | 99.9 / 99.9 | 0.307 / 0.319 | 0.453 / 0.665 | 0.14 / 0.417 | 0.811 / 0.88 | 0.0804 / 0.122 | 50.2 / 50 | 0.224 / 0.208 | 38.5 / 38.5 | 0.131 / 0.131 | 6.08 / 6.08 | 44.5 / 44.5 |
| T7 | True / True | 4.68 / 4.68 | 99.8 / 99.8 | 0.289 / 0.281 | 0.637 / 1.64 | 0.234 / 0.214 | 0.841 / 0.844 | 0.0314 / 0.0851 | 50.2 / 50.2 | 0.242 / 0.262 | 38.5 / 38.5 | 0.13 / 0.131 | 6.58 / 6.58 | 44.5 / 44.5 |
| T8 | True / True | 4.69 / 4.69 | 99.9 / 101 | 0.281 / 0.726 | 0.575 / 0.481 | 0.22 / 0.196 | 0.84 / 0.861 | 0.101 / 0.071 | 50.2 / 50.2 | 0.241 / 0.198 | 38.5 / 38.5 | 0.131 / 0.132 | 4.58 / 4.58 | 44.5 / 44.5 |
| E1 | True / True | 4.49 / 4.49 | 99.9 / 99.9 | 0.336 / 0.338 | 1.3 / 0.121 | 0.631 / 0.0759 | 0.619 / 0.628 | 0.191 / 0.0299 | 50.1 / 50.1 | 0.192 / 0.168 | 38.5 / 38.5 | 0.147 / 0.147 | 6.04 / 6.04 | 44.6 / 44.6 |
Reading: **success 7 / 7, all pass checks met** (press, vacuum, pull 100 +- 3 mm, neighbours < 3 mm / 5 deg, clamp, extract slip < 2 mm, lift 50 +- 2 mm). Deviations from the committed run: the tool-to-neighbour clearance (`SX.neighbours`), the shelf clearances above / below and the arm joint tracking error / effort are identical or within 0.1 mm / 0.1 %; the carton / neighbour disturbance values change in both directions (neighbour displacement 0.1 .. 1.64 mm vs 0.10 .. 1.30 mm committed: T4 0.10 -> 1.47 and T7 0.64 -> 1.64 are larger, T3 0.58 -> 0.12 and E1 1.30 -> 0.12 are smaller; all < 3 mm), the pull net displacement 99.8 .. 101 mm as committed, pad tension max 0.28 .. 0.74 N vs 0.28 .. 0.74 N. `SX.walls_trim_back` (tool vertex to the back / trim walls) is 0 .. 4.3 mm smaller than committed at one phase of T3 (145.4 -> 141.2), E1 (325.5 -> 322.8) and T5 (-0.5): the likely cause is that the new parts (decoder tray, cradle) are now the outermost tool points on that side (not analysed per vertex); the margins are still 90 .. 325 mm.

## Mismatches / doubts
1. The Isaac numbers are one deterministic run each; the committed-vs-v6 differences in the neighbour disturbance (up to 1.4 mm in T4 / T7) are real for this tool in this simulator but are not statistically characterised (no seed variation exists: the sim is deterministic).
2. The sim contains no scanner optics, decoder, cable or flex: the v6 tool is a rigid body with a different mass / inertia and extra collision pieces; the new parts never touch the cabinet in any run (tool-cabinet clearance >= 31 mm in the kinematic check, SX.neighbours unchanged).
3. The dense kinematic check changes the IK stage variant for T3 / T4 / E1 in the reference (v5) run too; the committed variant [0, 1] is the one used by the plans and passes in both runs.
4. `SX.walls_trim_back` shrinks by up to 4.3 mm in 3 of 7 targets (see above).
5. Only simulation: nothing was run on the real robot.

## Commands
```
export ROS_DOMAIN_ID=177 ROS_LOCALHOST_ONLY=1; source /opt/ros/humble/setup.bash
xacro <wrapper including suction_tool_v6/urdf/left_suction_tool.urdf.xacro, prefix arm_left_, parent arm_left_link6>  -> spliced into medicine.urdf -> medicine_v6.urdf ; check_urdf medicine_v6.urdf
cd sim_assets/medical_box_tools
nice -n 19 python3 tools/regress_tool_variant.py --urdf /home/farhan/.cache_medicine_scratch/medicine_v6.urdf --label v6 --workers 2 [--cap 8000]
nice -n 19 python3 tools/export_plan.py --parking tests/results/amr_parking_front.json --mode front --targets T3,T4,T5,T6,T7,T8,E1 --urdf /home/farhan/.cache_medicine_scratch/medicine_v6.urdf --suffix _v6
nice -n 19 "/media/farhan/My Passport/igus_nvidia/venvs/usd/bin/python" tools/build_v6_usd.py
nice -n 19 /home/farhan/isaac-sim/python.sh tests/test_cabinet_grasp_robot.py --mode front --targets T3,T4,T5,T6,T7,T8,E1 --scene cabinet_robot_test_scene_v6.usda --plans-suffix _v6 --out cabinet_grasp_robot_front_v6.json
nice -n 19 /home/farhan/isaac-sim/python.sh tests/test_cabinet_grasp_robot.py --mode front --targets T3,T4,T5,T6,T7,T8,E1 --out cabinet_grasp_robot_front_v5_rerun.json      # determinism check
python3 tests/compare_robot_runs.py cabinet_grasp_robot_front.json cabinet_grasp_robot_front_v6.json --out tests/results/compare_front_v6.json
```
