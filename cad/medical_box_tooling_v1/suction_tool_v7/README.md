# suction_tool v7 - left-arm suction tool with a 40 deg bend built into the ONE printed body (v6 tool: 3 pads, Gemini 305, SE4710 + PL3307-B)

v7 = the v6 tool (same pads, nuts, elbows, tubes, collector, camera, scanner and decoder, same hand-off contract) **with the 40 deg tilt between the flange axis and the pad axis built into the single printed PA12-CF `tool_body`**: the hub sits FLAT on the ReBeL flange (6 x M3 CSK on PCD 43, phi14 bore), a mitred C-section stem bends 40 deg right above the hub, and everything above the bend (stem, bay, pad bar, camera, cradle, tray) is the v6 geometry in a tilted frame. No separate wedge adapter. v3 / v4 / v5 / v6 and `../common/params.py` are untouched.
Why: `sim_assets/medical_box_tools/tests/results/angled_suction_study.md` showed that a 40 deg tilt (30 .. 50 acceptable) lets the left arm reach shelf 2 (T2) without hitting the joint-2 limit; but it modelled the tilt as the straight v5 tool rotated about the link6 ORIGIN (52.7 mm behind the flange face), so the hub overlapped the wrist housing: not physical. v7 is the real part and `tools/v7_reach_check.py` re-checks reach with its real geometry (below).
Parametric CadQuery, millimetres. Two frames: the **pad frame P** (= the v6 link6 frame: pad axis +z, pad row +x, lip plane z = 159; all verification except the wrist is done here) and the **link6 frame L** (flange face z = 52.7). `T_BL` (P -> L) = Ry(40 deg) with translation (-44.995, 0, 8.377) (see below). STEP / STL / meshes / URDF are exported in L, the tool link is fixed to link6 with an identity joint, the bend is inside the geometry and the frames.
Nothing was run on a robot; `xacro` + `check_urdf` were run with `ROS_DOMAIN_ID=181 ROS_LOCALHOST_ONLY=1`.

## Rebuild
```
PY="/media/farhan/My Passport/igus_nvidia/venvs/cad/bin/python"      # cadquery 2.7, OCP 7.8, trimesh, coacd, shapely
export TMPDIR="/media/farhan/My Passport/igus_nvidia/scratch_suction_tool/tmp"
nice -n 19 $PY build.py        # ~2 min: step/, stl/, meshes/visual + collision (coacd), urdf/, data/mass.json, data/printed_parts.json
nice -n 19 $PY verify.py       # ~2.5 min: data/verify.json (every number below that is not about the wrist)
nice -n 19 $PY wrist_check.py  # ~1 min: data/wrist.json (tool vs link4 / motor4 / motor5 / link5 over joint 5 and 6)
nice -n 19 $PY render.py       # renders/*.png   (render.py <assembly|exploded|section|pressed|shelf2|wrist|camera|scanner|compare> for one set; shelf2 reads the T2 joint values from the reach check)
```
Reach / clearance with the real geometry: `sim_assets/medical_box_tools/tools/v7_reach_check.py` (`tests/results/v7_reach_check.{json,md}`), see "Reach check" below.

## The bend
Orientation as in the angled study (FK-verified there): tool frame = Ry(+40 deg) relative to link6, so the pad axis in link6 is (sin 40, 0, cos 40) = (0.643, 0, 0.766) and the pad row is (cos 40, 0, -sin 40) = (0.766, 0, -0.643). theta > 0 = the wrist is ABOVE the pads in the press pose (the arm comes from above).
* **Where**: one mitre joint in the stem, immediately above the hub plate. The two stem axes (flange axis z_L and pad axis z_P) meet at the bend point B = (0, 0, 63) in link6 (= (0, 0, 70) on the pad axis). The mitre plane through B has the bisector normal (sin 20, 0, cos 20); its corner on the inside (+x) edge is at z = 63 - 15.5 tan 20 = 57.4, i.e. inside the 5 mm hub plate (top 57.7): nothing of the body is below the flange plane z = 52.7 (decoder tray corner 52.96). Below the mitre the stem is a vertical closed box (hollow, 3 mm walls, -y wall kept); above it the v6 C-section (open toward -y above pad-frame z = 76, closed box below it so the bend section is a closed box).
* **Why there**: the pads stay as close to the flange as practical. A higher bend would add lever; a lower one is impossible (the hub plate and the mitre corner must stay above the flange face; 63 is the lowest that keeps the whole body above z = 52.7 with the decoder tray and the bay shelf above the mitre plane).
* **link6 -> suction_tcp transform** (from the generated URDF): **xyz = (57.208, 0.000, 131.178) mm, rpy = (0, 40.0 deg = 0.698132 rad, 0)**; compressed TCP (-5 mm along the pad axis) xyz = (53.994, 0, 127.348) mm.
* **Idealised study TCP** (rotation about the link6 origin, tool length 159): (102.203, 0, 121.801) mm. **Difference v7 - idealised = (-44.995, 0, +9.377) mm (46.0 mm)**: the pads sit 45 mm closer to the flange axis and 9.4 mm higher. Reason: the idealised tilt axis was 52.7 mm behind the flange face; the physical pad axis has to leave the hub and cross the flange axis at B = 63 mm, so the whole pad frame is displaced by (-45.0, 0, +8.4) mm (= `T_BL` translation). The orientation is identical, so the study's "wrist above the pads" geometry holds, but the wrist origin is now 46 mm sideways from where the study put it: the reach consequences are in `tests/results/v7_reach_check.md` (below). Pad and hand-off frames (suction_tcp, suction_tcp_compressed, pad_{1,2,3}_suction_frame, wrist_camera_mount, wrist_camera_color_optical_frame, scanner_optical_frame) have the same names as v6.
* Printed body is ONE piece (v6's 50 mm3 loose island at the -x cheek end was dropped); wall >= 3.00 mm everywhere (60 000 samples, 0 below 2.95 mm); no screw into plastic (M3 CSK into the flange threads, nuts + washers on the bar, 2 x M1.4 into the engine, camera 2 x M3 into the camera).

## Final numbers (v7 vs v6)
| item | v7 | v6 |
|---|---|---|
| mass (CAD parts) | **0.2179 kg** (printed body 60.4 g, camera 68 g, engine 4.8 g, decoder 5.7 g, pads 36 g + elbows 9 g, 6 nuts 15 g, 3 washers 3 g, collector 12 g, tubes + trunk 4 g); **0.2231 kg with screws** (target <= 0.24 kg met) | 0.2199 kg (0.2251 with screws), body 62.4 g |
| printed body | 55.7 cm3 (v6 57.8 cm3), bbox in L 126.3 x 80.7 x 107.2 mm in the print position | |
| envelope in link6 | x -40.7 .. 115.0, y -52.7 .. 53.7, z 31.9 .. 179.6 mm (155.7 x 106.4 x 147.8); in the pad frame 150.8 x 106.4 x 114.9 (v6 150.8 x 106.4 x 106.3) | |
| CoG (link6) / inertia | (25.2, 4.3, 90.7) mm = **25.5 mm off the flange axis**, 38 mm above the flange; I = [[283.5, -3.4, 54.1], [-3.4, 310.2, -18.6], [54.1, -18.6, 298.7]] kg mm2 (about the CoG, link6 axes) | CoG 4.4 mm off axis, 53.7 mm above |
| support | **3.2 cm3** (voxel, bridge-aware, 5.7 % of the part) printed hub down (flange face on the bed, +z_L up); 12.5 cm3 with the bar face down (v6 orientation); raw bound 98 cm3 | 14.3 cm3 (bar face down) |
| strength | min SF **6.9** (bar root, pad bar as v6) / 3.4 with Kt 2; bent stem + hub min SF **14.6** / 7.3 with Kt 2 | 6.9 |
| wrist clearance | tool never closer than **50 mm** to link4 / motor4 / motor5 / link5 over the full joint-5 range (see below); elbow_R / tube_R hang below the flange plane (z >= 31.9 / 39.0) at r >= 50 mm: >= 8.4 mm from the link6 housing | n/a |
| keep-out (>= 40 mm behind the lip plane except the bar slab), interference (276 pairs, 0 mm3), camera blocked 0.000 %, scanner pupil field blocked 0 % | all pass, as v6 | |

## What changed vs v6
1. `tool_body` = lower part (hub, 12 gussets, vertical closed-box stem to the mitre; link6 frame) + mitre + upper part (v6 stem / bay / bar / cradle / tray in the pad frame). Everything above the mitre is geometrically identical to v6 relative to the pads, the camera, the engine and the decoder (v6 FOV / reading range / keep-out numbers carry over, re-run below).
2. Flange-screw access: the stem now leans over the +x holes. Screws 0-4 are reached along the flange axis (phi6 x 60 mm columns; screw 0 needs the camera off, as in v6); **screw 5 (20.8, -5.6) is reached with the key tilted 10 deg toward -y** (a ball-end key allows 25 deg): a straight column would hit the middle pad and its elbow; tilted, it only pierces the stem walls (135 mm3 of body removed) and is free of every other part (swept with all parts but the camera: 0 mm3 blocked). Columns remove 110 mm3 (screw 4, bay cheek) and 135 mm3 (screw 5) of body.
3. Trunk: leaves the collector bottom along -z_P (11 mm straight), bends 40 deg (R 15, the minimum for phi6) and then runs straight down link6 -z at y = -44.5, x = -3.2, ending at link6 z = 50 (2.7 mm below the flange plane). Path in link6: (3.9, -44.5, 67.6) -> (-1.8, -44.5, 60.0) -> (-3.2, -44.5, 55.0) -> end (-3.2, -44.5, 50). Clearance to the link6 housing (r = 40.4 at y < 0) **1.9 mm** (v6 1.3 mm). It continues down the arm as before (the stub is rigid in link6; joint 6 turns it relative to link5, the housing is axisymmetric around it).
4. Gussets on the outside (-x) of the bend are clipped at the mitre plane (a fin would stand free above the receding stem face).
5. Print orientation: hub down (flange face on the bed, +z_L up). The tilted bar and everything above it grow at 40 deg from vertical: each layer overhangs the one below by < 0.84 mm, inside the 45 deg rule, so the support need is only 3.2 cm3 (v6 14.3 cm3). Cost: the pad holes and hex pockets are not bed-side features any more and the bar skin is printed at 50 deg to the bed (layer lines run across the bar; **layer adhesion is not covered by the strength numbers**). The v6 orientation (bar front face on the bed, pad axis up) is also cheap: **12.5 cm3** of support (v6: 14.3 cm3), the flange face up (-z_L) 12.4 cm3; hub down +z_L 3.2 cm3 is the minimum. Voxel model, all 10 build directions in `data/verify.json` (`printability.voxel_model_all_axes_cm3`).
6. Wrist check added (`wrist.py`, `wrist_check.py`, `data/wrist.json`).

## Strength (PA12-CF printed, E = 3.5 GPa, allowable 25 MPa; first-order beam / plate-strip models on the real CAD sections, no FEA, no layer-adhesion knock-down)
Loads: press = 3 N buffer + 20 N arm push = 23 N on ONE outer pad (worst case) and the 3 pads pushing 3 N + 20 N on the +x pad; pull = 9.28 N per pad (80 kPa x 1.16 cm2). All forces act along the pad axis; the pad bar is as v6 (same CAD, same EI(x)).
| case | outer-pad deflection (bar + bent stem) | max stress | SF | SF with Kt 2 | where |
|---|---|---|---|---|---|
| (a) push-on (3 x 3 N + 20 N on the +x pad) | 0.121 mm | 3.65 MPa | 6.9 | 3.4 | bar root (x = 15.5) |
| (b) pull, 3 x 9.28 N | **0.030 mm** | 1.47 MPa | 17.0 | 8.5 | bar root |
| (c) 23 N on one outer pad only | 0.128 mm | 3.65 MPa | 6.9 | 3.4 | bar root |
| (b1) 9.28 N on one outer pad | 0.052 mm | 1.47 MPa | 17.0 | 8.5 | bar root |
Bent stem and hub (same cases; sections cut from the CAD mesh: mitre-plane section A = 936 mm2, I = 158 361 mm4; hub-root section above the plate A = 354 mm2, I = 52 885 mm4; upper straight stem I = 28 238 mm4): the 23 N single-pad press gives 1.15 N m at the mitre (0.22 MPa), 1.26 N m at the hub root (0.50 MPa), a flange wrench of F = (-14.8, 0, -17.6) N, M_y = 1.23 N m, **max screw tension 21 N** (rigid-plate model on the 6-screw pattern), CSK cone bearing 0.65 MPa, hole bearing 0.22 MPa, hub strip bending (20 mm wide, 5.5 mm lever, 5 mm plate) **1.4 MPa -> SF 17.8 (8.9 with Kt 2)**; the worst bent-stem / hub case (23 N on the -x pad) 1.7 MPa, **SF 14.6 (7.3 with Kt 2)**. All >= 3. The bend adds only 0.05 mm to the pad deflection (stem rotation 0.9 mrad).
**Not covered**: layer adhesion (see print orientation), creep under the screw preload, vibration. **The M3 CSK preload is the dominant load on the plastic cone** (F = T / (0.2 x 3 mm); cone area 32.7 mm2): SF 3 against 25 MPa needs <= 0.16 N m tightening torque (hand-tight, thread locker), more than that crushes the cone; same note as v6 (the hub was never checked for preload there).

## Wrist clearance (data/wrist.json, wrist.py)
Meshes of `igus_rebel_description` (link4, motor4, motor5, link5; link6 housing r <= 40.4 mm, top at z = 52.2) and the exported visual meshes of this tool, point-to-surface distances (tool samples every ~2 mm, link samples ~0.6 mm). Kinematics from the URDF: joint 5 turns link5 about -y of motor5, link6 turns about z of link5 (joint 6) so the tool is rigid with link6: **the tool-to-link5 distance depends on joint 6 only (not on joint 5)**; tool vs link4 / motor5 / motor4 depends on joints 5 and 6 (motor4: joint 4).
* Static fit on link6: the lowest point of the tool body is the hub (z = 52.7, the flange plane). Parts below the flange plane: elbow_R (z >= 31.9, r >= 50.5 mm), pad_R (z >= 42.5, r >= 60), tube_R (z >= 39.0, r >= 48.5), trunk stub (z >= 50, r >= 41.7): distance to the link6 mesh 10.6 / 20.7 / 8.4 / 2.1 mm. No contact.
* Joint sweep (grid q5 -94 .. +92 deg step 6 x q6 -176 .. +176 deg step 22, 10 000 tool surface points, joint 4 = 0 for motor4): **no pose of the grid is closer than 50.5 mm** (the closest pair is the tool vs link5, e.g. q5 = +94, q6 = 176; at q5 = q6 = 0: link5 50.5, motor5 83.5, link4 86.9, motor4 257 mm). Per-link minima over a coarser grid: link5 50.5 mm, link4 64.0 mm (q5 = -94, q6 = 0), motor5 73.2 mm (q5 = -75, q6 = -88), motor4 89.7 mm. **Allowed joint-5 range = the whole range (-94 .. +94 deg) for every joint-6 angle** (100 % of the grid is >= 3 mm clear; the 3 mm threshold is never approached): the bent tool puts no restriction on joint 5 or joint 6. The tool-to-link5 distance does not depend on joint 5 at all (they turn together); it depends on joint 6 only through the asymmetry of link5 (50.5 .. 50.6 mm over all q6).
* The planned joint-5 values (below) are all inside the allowed range: T2 press q5 = -12 deg (sequence -54 .. +25 deg), regression targets -42 .. +42 deg.

## Reach check with the real geometry (`sim_assets/medical_box_tools/tools/v7_reach_check.py` -> `tests/results/v7_reach_check.{json,md}`; kinematics only, no Isaac)
Scratch URDF `/home/farhan/.cache_medicine_scratch/medicine_v7.urdf` (medicine.urdf with the left tool replaced by this macro; `check_urdf` OK). Commands: `python3 tools/v7_reach_check.py {urdf,t2window,single,single_ext,regress,t1,joint5,report}` (ROS_DOMAIN_ID=181, ROS_LOCALHOST_ONLY=1, nice 19, <= 4 workers).
* **(a) T2 left sequence** (stage, press, pull 100 mm, release, retract, transits from home, RRT fallback): feasible at d = 0.34, 0.36, 0.38, 0.40 and 0.41 m (0.42 fails, <= 0.32 collides). Best pose d 0.40, lat +80 mm, lift -0.6235, slider L -0.06: **min joint margin 27.0 deg** (idealised 40 deg study: d 0.36..0.40, 23 deg), tool-neighbour 6.0 mm, left stand 18 mm; d 0.36: 21 deg, 0.38: 24 deg, 0.34: 0.1 deg (marginal). Parking-error corners (+-20 mm, +-1.5 deg): 3/8 (d 0.40), 4/8 (d 0.38), 0/8 (d 0.36) - as thin as the idealised study (0..2/8).
* **(b) Single stop: NO.** Left IK exists only up to d = 0.42; at d >= 0.43 there is no IK of press/pre/pulled/retract anywhere on a grid of lateral -0.30..+0.30 m, lift -0.6235..+0.35, slider 0..0.26 (0 of 2205 poses at d 0.43 .. 0.48; the default grid gives the same at 0.44 .. 0.48). The right gripper needs d ~ 0.45 .. 0.47, so the left window (<= 0.41) and the right window (>= 0.45) do not overlap; no both-arm or phase-A evaluation is possible (0 left poses). The pads being 45 mm nearer the flange axis than in the idealised study did not extend the reach.
* **(c) Regression T3..T8, E1** at the committed parking poses: all 7 pass, same joint plans; joint margins (committed / v7 deg): T3 4.65 / 4.65, T4 4.65 / 4.65, T5 6.20 / **11.05**, T6 7.20 / **13.33**, T7 7.48 / **13.46**, T8 7.20 / **13.33**, E1 4.65 / 4.65; tool-neighbour clearance 0.07 mm less than v6 (e.g. 5.53 vs 5.6 mm), tool-cabinet 31.6 -> 32.7 / 45.8 -> 45.4 mm; min slack over all rules within 0.1 mm of v6 (the 3 mm neighbour rule: T4 / T8 1.0 mm slack).
* **(d) T1 best effort**: 181.4 mm error (idealised 175.5 mm), joint 2 at its 139 deg limit: still unreachable. T2 best effort reaches exactly.
* **(e) Joints**: planned joint 5 values T2 -54..+25 deg (press -12), T3..E1 -42..+42 deg; joint 6 up to 149 deg; all inside the allowed range (the whole range, see wrist clearance); minimum tool-to-wrist distance over every sampled pose of every sequence 50.4 mm.

## Camera, scanner, decoder (unchanged relation to the pad frame; re-run)
Camera (Gemini 305, pad frame): lens face z = 118 (keep-out 119), y max 53.7, approach pose lip + 50 mm (spine z = 209): **0.000 % of the depth-FOV rays blocked** (0.000 % within 300 mm), aim depth 91.0 mm (>= 90 good depth), y range on the spine plane at x = 0: -25.3 .. +90.6 mm (target + both neighbours), 10.6 deg horizontal margin at x = +-60. Neighbour shadow as v6 (box 5: 6.7 mm of the 12 mm spine visible at x = 0 at lip + 50).
Scanner (SE4710, tilt 19.3 deg, window 44 mm behind the lip plane): axis crosses y = 0 at lip + 50.0 mm; pupil field 42 x 28 deg: **0 of 225 rays clipped**; with the +-2 deg pointing tolerance 4.0 % and with the v3 face-origin method 2.9 % clipped (both as v6); needed field (63 spine points lip + 20 .. 80) blocked 0, inside 42 x 28.
| lip -> spine | axis distance mm | axis hit y mm | DM 10 mil px/module | DM 15 mil | DM 20 mil | EAN-13 |
|---|---|---|---|---|---|---|
| lip + 20 | 67.8 | -10.5 | 6.2 (too near, < 74 mm) | 9.4 | 12.5 | 8.1 |
| lip + 30 | 78.4 | -7.0 | 5.4 | 8.1 | 10.8 | 7.0 |
| lip + 50 | 99.6 | 0.0 | 4.3 | 6.4 | 8.5 | 5.5 |
| lip + 80 | 131.4 | +10.5 | 3.2 | 4.8 | 6.4 | 4.2 |
(all 7 reading planes lip + 20 .. 80 are in `data/verify.json`; ranges: DataMatrix 10 mil 74 .. 257 mm datasheet, EAN-13 46 .. 660 mm datasheet, DM 15 / 20 mil ASSUMED as in v6.) Decoder flex: slack 39.7 mm over the straight line, 0 route collisions. Keep-out: nothing but pads and the bar above z = 119 (cradle / engine z <= 117.9, tray <= 108.3), bar inside |y| <= 12: pass.
Pressed pose (exact OCC distances, neighbours 15 mm proud, pad heads retracted 5 mm): pads 3.5 / 4.0 / 4.0 / 4.0 / 2.0 mm for boxes 1-5 (unchanged), tool_body 5.5 mm, camera 21.0 mm, engine >= 25.7 mm, decoder 33.9 mm.

## Tubes, collector, buffer stroke, assembly
Tubes (4 mm, R >= 10) and collector at the same place relative to the pads as v6 (tube axis z = 88, collector (0, -44.5, 88)); buffer stroke clear (10 mm); rear nuts reachable (spanner / deep socket sweeps free); collector slides in along +y from the open end; engine / decoder / camera screws as v6. Assembly order as v6, with the flange screws first (screws 0-4 along z_L, screw 5 tilted 10 deg toward -y, camera off for screw 0): body on the flange, 6 x M3x10 CSK, then pads / nuts / elbows, collector, tubes, trunk, camera (2 x M3 from -y through the empty cradle), decoder, engine.

## Bill of materials
As v6, no purchased part added or removed: 3 x ZP2-T4030WNK10-B5 pads + 3 x KQ2L04-M5 elbows + 6 x M10x1 nuts + 3 washers, push-in collector (1 x phi6 -> 3 x phi4), PU tubes, Orbbec Gemini 305 + 2 x M3, Zebra SE4710 + 2 x M1.4, PL3307-B decoder, 6 x M3x10 CSK, printed `tool_body` (v7, PA12-CF, 60.4 g).

## Verification (`data/verify.json`, `data/wrist.json`)
| check | result |
|---|---|
| interference, 276 pairs of 24 solids | 0 mm3 everywhere (39 pairs within 3 mm are designed contacts, as v6) |
| keep-out, pressed pose, camera, scanner, decoder, tubes, buffer stroke | pass (numbers above) |
| access sweeps | flange screws (all parts but the camera), camera screws, rear nuts, collector, pads, engine, decoder: 0 mm3 blocked |
| printability | one printed part, 55.7 cm3, wall min 3.00 mm, watertight STL, support 3.2 cm3 (hub down) |
| STEP / STL | 24 STEP parts re-import (volume error < 1e-3); `stl/tool_body.stl` watertight (link6 frame; translate z by -52.7 for the print position) |
| URDF | `xacro` + `check_urdf` OK (`ROS_DOMAIN_ID=181 ROS_LOCALHOST_ONLY=1`): macro `left_suction_tool`, 8 frames + 3 pad frames; 24 visual meshes, 65 convex collision pieces (coacd), inertial from the CAD |

## Limitations / assumptions (honest list)
1. Everything from v6 stays (DataMatrix 15 / 20 mil ranges assumed, PL3307-B connector side and flex fold unverified, SKUs to confirm, collector / elbow proxies, camera hull, ...).
2. **The pad frame is displaced by 46 mm from the idealised study** (above): the study's reach numbers do not transfer 1:1; see the reach check.
3. Strength: first-order models, preload and layer adhesion not covered; the hub plate (5 mm) was not FE-checked for the flange loads.
4. Printing hub-down puts the pad bar at 50 deg to the bed: layer adhesion across the bar and surface quality of the pad pockets are untested; the support numbers are a voxel model (45 deg rule, 12 mm bridging), not a slicer.
5. Screw 5 needs a ball-end hex key tilted 10 deg; with the camera on, screw 0 is not reachable (as v6). Flange-screw access for service needs the camera off.
6. The CoG is 25.5 mm off the flange axis (v6: 4.4 mm): joint 6 sees a tool moment 0.055 N m (0.22 kg), small, but the estimate for the motor current budget changed.
7. The wrist check uses point samples of the tool and of the link meshes (no FCL); it is a screen with ~1.5 mm resolution against a clearance of 50 mm.

## Files
`params.py parts.py build.py verify.py wrist.py wrist_check.py render.py support_model.py lib.py meshlib.py massprops.py README.md`
`step/assembly.step` (24 solids, link6 frame), `step/parts/*.step`, `stl/tool_body.stl` (mm, link6 frame), `meshes/visual/*.stl` (m, link6 frame, 24 parts), `meshes/collision/*.stl` + `manifest.json` (65 convex pieces), `urdf/left_suction_tool.urdf.xacro`, `data/{verify,mass,printed_parts,wrist}.json`, `renders/*.png`.
