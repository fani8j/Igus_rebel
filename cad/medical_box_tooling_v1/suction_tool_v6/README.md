# suction_tool v6 - left-arm suction tool, ONE printed body, ONE camera + Zebra SE4710 scanner + PL3307-B decoder (canonical for the scanner variant)

v6 = the v5 tool (same body, same Gemini 305 pose, same pads / tubes / collector / hand-off contract) **plus the Zebra SE4710 barcode engine and the PL3307-B decoder board put back** (decision of the operator, 2026-10-29): the scanner and the decoder are integrated into the SAME printed PA12-CF `tool_body` (scanner cradle on the -y side above the collector bay, decoder tray on the +x side). v5, v4 and v3 are untouched.
Parametric CadQuery, link6 frame, millimetres (flange face z = 52.7, pad axes +z, pad row along +x). `../common/params.py` is imported read-only and was not changed.
Nothing was run on a robot; `xacro` + `check_urdf` were run with `ROS_DOMAIN_ID=177 ROS_LOCALHOST_ONLY=1`. Simulation recheck (kinematic regression + Isaac Sim): `SIM_CHECK.md`.

## Rebuild
```
PY="/media/farhan/My Passport/igus_nvidia/venvs/cad/bin/python"      # cadquery 2.7, OCP 7.8, trimesh, coacd, shapely
export TMPDIR="/media/farhan/My Passport/igus_nvidia/scratch_suction_tool/tmp"
nice -n 19 $PY build.py      # ~1 min: step/, stl/, meshes/visual + collision (coacd), urdf/, data/mass.json, data/printed_parts.json
nice -n 19 $PY verify.py     # ~2 min: data/verify.json (every number below)
nice -n 19 $PY render.py     # renders/*.png   (render.py <assembly|exploded|section|pressed|camera|scanner|compare> for one set)
```

## Final numbers (v6 vs v5)
| item | v6 | v5 |
|---|---|---|
| total mass (CAD parts) | **0.2199 kg** (printed body 62.4 g, camera 68 g, SE4710 4.8 g, PL3307-B 5.7 g, 3 pads 36 g + 3 elbows 9 g, 6 nuts 15 g, 3 washers 3 g, collector 12 g, tubes 4 g); **0.2251 kg with screws** (6 x M3 CSK, 2 x M3 pan, 2 x M1.4: 5.2 g) | 0.2038 kg (0.2088 with screws), printed body 56.8 g |
| target <= 0.22 kg | **met** (printed additions 5.6 g + scanner/decoder 10.5 g; only just: the margin is below the +-1 g uncertainty of the 0.9 fill-factor assumption); with the screws the tool is 0.2251 kg (v5 counted the 0.22 target without them as well) | met |
| CoG (link6) / inertia | (1.29, 4.24, 106.4) mm; Ixx 2.51e-04, Iyy 3.26e-04, Izz 3.47e-04 kg m2 (full tensor in the URDF, `data/mass.json`) | (0.08, 7.13, 106.5); 2.26e-4 / 3.17e-4 / 3.14e-4 |
| printed parts | **1** (`tool_body`, 57.8 cm3) | 1 (52.6 cm3) |
| solids in the CAD | 24 = 1 printed + 23 purchased (v5's 21 + engine + decoder board) | 22 |
| envelope x y z | **150.8 x 106.4 x 106.3 mm** (x -75.4 .. 75.4, y -52.7 .. 53.68, z 52.7 .. 159.0), hull 759 cm3 | 150.8 x 106.4 x 106.3 (y -52.7 .. +53.7), hull 716 cm3 |
| -y reach | **-52.7 mm** (unchanged: the collector bay shelf; the engine reaches y -41.4, the decoder tray -52.4) | -52.7 |
| scanner field blocked by bar / pads / camera / body (0 required) | **0.0 %** of the nominal 42 x 28 deg field from the imaging pupil (225 rays, within 300 mm); with the datasheet pointing tolerance (44 x 32 deg) **4.0 %** (outermost corner rays graze the middle pad lip); conservative v3 method (9 origins over the whole 22.3 x 8.1 front face, 7 x 7 rays): **2.9 %** (13 of 441 rays, all the extreme top rays hitting the middle pad lip) | v3: 0 % (12 deg tilt) |
| camera blocked (incl. the new parts) | **0.000 %** of the 88 x 65 deg depth FOV at the approach pose (also 0.000 % within 300 mm) | 0.000 % |
| min wall | **3.00 mm** (ray thickness, 60 000 samples; 0 sample(s) below 2.95 mm) | 3.00 mm |
| supports | build bar-face-down: **14.3 cm3** (bridge-aware voxel model, 25 % of the part; v5 11.5 cm3 = +2.8 cm3 for the cradle, neck and tray); raw solid bound 135 cm3 | 11.5 cm3 (22 %) |
| pressed on boxes 1-5 | pads vs 15 mm proud neighbours **3.5 / 4.0 / 4.0 / 4.0 / 2.0 mm (identical to v5)**; camera >= 21.0 mm; bar front 5.5 mm; engine >= 25.6 mm, decoder board >= 33.9 mm (new parts need >= 3 mm) | same pad numbers |
| pad bar strength | unchanged: pull case deflection **0.031 mm**, safety factor >= **6.9** | same |

## What changed vs v5
* **Scanner (Zebra SE4710) on the -y side**: engine in a 3 mm U-shaped cradle (a 3 mm wall on the -w side of the engine, two 4 mm side walls; open to the front, the +w side and the rear, so the flex leaves freely) that sits on the collector-bay cheeks. Window centre (0, -33.0, 115.0), axis tilted **19.34 deg** about X toward +y, crossing y = 0 at the spine plane of lip + 50 mm. The cradle is carried by a 3 mm extension of the right stem wall (neck plate, y -11.6 .. -29, z 97.9 .. 112) and the cheek tops.
* **Decoder (PL3307-B) in a tray on the +x side**: open at the -y end, the 39.04 x 26.91 x 6.37 mm board slides in along +y against a stop bridge, rests on two 3 mm ledges and is held down by an inner roof bar (3.3 mm wide) and two outer roof tabs (3.1 mm overlap on the board edges). Everything stays at z <= 108.3.
* **Collector assembly changed**: the cradle now covers the bay from above, so the collector no longer drops in from +z; it **slides in from the open -y end** along two 9.8 mm channels cut through the cheek ends (verified, `access.collector_slides_in_from_minus_y`). The cheek slots, ledges, trunk path and the collector position are unchanged.
* **Camera screws**: the two M3 camera screws are still driven from the open -y side; the -w cradle wall has two phi4 driver tunnels (x = +-10, z = 106) and the camera is fitted **before** the engine (assembly order below).
* New frame `scanner_optical_frame` (= `T_SCAN`: x = tool x, z = scan axis out of the window); all v5 frames keep their names and values.
* Parts: + `scanner_se4710`, + `decoder_pl3307` (24 solids). Mass +16.1 g, supports +2.8 cm3. No heat-set inserts, no extra printed part. Nothing else moved (pads, tubes, collector, trunk, camera, hub, flange screws, bar).

## Design additions (link6 frame, mm; everything else as in the v5 README, kept below)
| item | value |
|---|---|
| scanner pose | engine front-face (window) centre **(0, -33.00, 115.00)**, axis (0, 0.3312, 0.9435) = 19.34 deg about X, crosses y = 0 at z = 209.0 (lip + 50) after 99.6 mm; window 44 mm behind the lip plane (>= 40); highest new point z = **117.9** (the 0.6 mm boss of the -w wall; wall 117.35, engine 116.3, M1.4 heads about 115; limit 119; the bar z 119 .. 133.5 is unchanged) |
| cradle | U channel in the scanner frame (x = tool x, w = across the engine thickness, a = scan axis): -w wall w -7.1 .. -4.1, a -17.6 .. 0 (+0.6 x 6 mm boss at a 0 .. 0.6), side walls x +-[11.45, 15.5] (4.05 thick), engine pocket 22.9 x 8.6 (+0.45 slack on +w) x 14.2; engine pressed against the -w wall by 2 x M1.4 |
| engine screws | 2 x **M1.4 x 5** pan head into the engine own M1.4 x 0.3 threaded holes C (x 9.25 / -4.05, a -4.5 / -3.3 on the -w face; Zebra guide Fig 2-4, 2.1 mm max thread engagement, 0.7 +-0.1 in-lbf), phi1.6 clearance holes in the 3 mm wall, driven from -w (free: open space) |
| neck | 3 mm plate x +-[12.5, 15.5] right side, y -11.59 .. -29, z 97.9 .. 109 (at the stem) .. 112 (at the cradle): continuation of the right stem wall |
| decoder tray | board x 15.7 .. 42.61, y -12.2 .. -51.24, z 98.7 .. 105.07; stop bridge y -12 .. -9 (z 105.3 .. 108.3) + two end posts, outer wall as 2 columns (x 43.01 .. 46.01), 3 mm ledges (z 95.5 .. 98.5), roof tabs z 105.3 .. 108.3; open at the -y end (y -52.4), x max 46.0 (the deep rear-nut socket sweep of the right pad needs x <= 50.5) |
| collector channels | 9.8 mm tall (z 83.1 .. 92.9) slots from the phi9 port slots (y -49.4) to the cheek ends, x +-[12.4, 15.6] |
| frames (URDF) | v5 frames unchanged + **`scanner_optical_frame`** (0, -0.03300, 0.1150) m, rpy (-0.3376, 0, 0) |

## Scanner aim, field and reading range
**Aim (why 19.34 deg).** The reading poses put the pad lips 20 .. 80 mm in front of the spine, i.e. the spine plane at link6 z = 179 .. 239. The axis is a straight line from the window centre (y = -33, z = 115); its y offset on the spine plane is linear in z. The offset is smallest in the worst case over the whole range when the axis crosses y = 0 in the middle (z = 209 = lip + 50), which gives tan(tilt) = 33 / 94: tilt 19.34 deg and |y| <= 10.5 mm at both ends of the range (v3 crossed at 150 mm from the window = 12 deg, i.e. at lip + 99 mm: too far out for these poses; the glare tilt of 12 deg is exceeded anyway). The 28 deg across field covers +-17 mm on the spine plane at lip + 20, so the 12 mm spine (y +-6) is inside the field over the whole range (63 sample points x -15 .. 15, y -6 .. 6, lip + 20 .. 80: none blocked, all inside 42 x 28 deg, max angles 11.9 / 11.8 deg). The tool is moved along x to bring a code into the +-21 deg field (+-26 .. 50 mm along the spine); the Gemini 305 finds the code position.
**Field checks** (`data/verify.json` section `scanner`, rays against the bar, pads, nuts, camera, tubes and the whole printed body; engine excluded):
| test | rays | clipped within 300 mm |
|---|---|---|
| nominal field from the imaging pupil (1.6 mm behind the front face, centre line), 15 x 15 rays | 225 | **0 (0 %)** |
| + datasheet pointing tolerance (44 x 32 deg) | 225 | 9 (4.0 %): top-edge corner rays hit the lip of the middle pad at 54 mm |
| v3 method: 9 origins over the 22.3 x 8.1 front face, nominal field, 7 x 7 rays | 441 | 13 (2.9 %): extreme top-edge rays hit the middle pad lip at 50 mm |
The imaging field really starts at the 0.7 mm entrance pupil (datasheet Fig 2-5), not at the whole face, so the first row is the physical one; the third row is the v3 conservative envelope and is **not** 0 % at this tilt (the top edge of the 28 deg field points 33 deg off vertical toward the pads; the lips are 44 mm in front of the window and 2.4 mm off the pad axis). No ray needed for the spine (all 63 sample points) touches a pad. The camera: scanner and decoder are all behind the camera front plane (z <= 117), the camera check above (0.000 %) was run with them present.
**Reading range.** Distance = along the scan axis from the engine front to the spine plane (datasheet ranges are from the front of the engine). Ranges: DataMatrix 10 mil **74 .. 257 mm (datasheet, typical, photographic quality code, 15 deg pitch, 30 fcd)**; EAN-13 = UPC-A 100 % (same 0.33 mm module) **46 .. 660 mm (datasheet; near limit field-of-view limited)**; DataMatrix 15 / 20 mil are **not in the datasheet - ASSUMED**: near limit kept at the 10 mil value (74 mm, conservative), far limit scaled with the module (385 / 514 mm). Pixels per module = module / (distance x 2 tan 21 deg / 1280) (1280 x 800, H 42 deg).
| lip -> spine | spine z | axis distance mm | axis hit y mm | pitch mm/px | DM 10 mil | DM 15 mil | DM 20 mil | EAN-13 |
|---|---|---|---|---|---|---|---|---|
| lip + 20 | 179 | 67.8 | -10.5 | 0.041 | 6.2 px **out (too near)** | 9.4 px **out (too near)** | 12.5 px **out (too near)** | 8.1 px ok |
| lip + 30 | 189 | 78.4 | -7.0 | 0.047 | 5.4 px ok | 8.1 px ok | 10.8 px ok | 7.0 px ok |
| lip + 40 | 199 | 89.0 | -3.5 | 0.053 | 4.8 px ok | 7.1 px ok | 9.5 px ok | 6.2 px ok |
| lip + 50 | 209 | 99.6 | +0.0 | 0.060 | 4.3 px ok | 6.4 px ok | 8.5 px ok | 5.5 px ok |
| lip + 60 | 219 | 110.2 | +3.5 | 0.066 | 3.8 px ok | 5.8 px ok | 7.7 px ok | 5.0 px ok |
| lip + 70 | 229 | 120.8 | +7.0 | 0.072 | 3.5 px ok | 5.3 px ok | 7.0 px ok | 4.6 px ok |
| lip + 80 | 239 | 131.4 | +10.5 | 0.079 | 3.2 px ok | 4.8 px ok | 6.4 px ok | 4.2 px ok |
DataMatrix 10 mil needs **lip >= 25.8 mm** in front of the spine (74 mm near limit), so lip + 20 is too close for the DataMatrix codes (for 15 / 20 mil only because of the ASSUMED near limit); EAN-13 is in range over the whole 20 .. 80 mm and DataMatrix from lip + 30 on, with 3.2 .. 10.8 px/module (>= 2.5 wanted). The SE4710 pitch / skew / roll tolerances (+-60 / +-60 / 360 deg) cover the 19.3 deg tilt. The engine has no window in this design (open cradle, as v3): carton dust on the lens is an operating risk (a 1.5 mm AR window 5 mm in front of the engine would be a later add-on, Zebra guide Fig 2-6).

## Decoder, flex and cable
* PL3307-B (Zebra spec sheet): 26.91 H x 39.04 W x 6.37 D mm, 5.7 g, 30-pin ZIF host connector (0.5 mm pitch), micro-USB B. The **connector positions on the board are not in the spec sheet** (assumed: micro-USB B on the short edge that faces the open -y end of the tray): the tray is open at one end only, so if the USB connector is on the other short edge the board must be turned by 180 deg (the pocket is symmetric apart from the stop).
* Engine flex: 27-pin ZIF, 89.4 mm (v3 value, SE4710 flex). The cradle is open at the rear, the flex leaves the rear face (0, -37.5, 102.1), passes the open end of the side wall and enters the tray at its inner edge: routed length 20 mm to the board edge, 54 mm to the farthest corner (straight line 50 mm), slack 40 mm of 89.4 (>= 10 required). **The flex needs one 90 deg fold / twist** (it leaves the engine flat across x and the board lies at the side); FFC bend radius ~ 3 mm assumed.
* Decoder cable: micro-USB B plug at the -y end of the tray (x 16 .. 43, y -52.4), the cable is tied with the trunk (trunk straight down at y -44.5, x = 0) and runs down the wrist; 150 mm of slack for the joint 6 service loop. No tie lug was added (mass); a tie can go around the right cheek (x +-15.5, y -52 .. -12). Not modelled.
* Board retention: ledges + the stop + an inner roof bar and two outer roof tabs (3.1 mm over the board edges, ASSUMED free of components); no screw into plastic. Needs a drop of RTV or Kapton over the open end (not modelled).

## Camera (Gemini 305) - unchanged from v5
**Placement**: lens face on the +z side at z 118, y 32.65, tilt 0. The constraints: the whole camera must stay at z <= 119 (keep-out) and reach y <= 60; at that height the optical axis along +z passes the pad row at y = 32.6 mm, so the lip outer edge (y = 2.4, z = 159) is seen under 36.4 deg from the lens centre, outside the 32.5 deg half FOV in the tilt plane. Result: **no ray hits a pad, the bar, the stem, the collector or the tubes** before the spine plane (0.000 %). A tilt toward -y would gain FOV margin on the neighbour side but needs a wedge between the camera and the wall that collides with the flange-screw access (a 5 deg trial ended with 0.5 mm webs next to the (15.2, 15.2) screw column); the flat mount also saves the wedge's mass.
**Approach pose (document)**: pad lip plane **50 mm in front of the spine** (spine at link6 z = 209, tool 55 mm backed off from the pressed pose z = 154); depth of the spine centre along the optical axis 91.0 mm (>= 90 mm good depth), range 96.7 mm. At that pose y = -25.3 .. +90.6 mm of the spine plane (x = 0) is inside the depth FOV: target + both neighbours (12-16 mm boxes: up to 48 mm wide) fit. Along x the +-60 mm samples have 10.6 deg of horizontal margin.
**Limits (honest)**: (1) the -y margin is only 0.6 deg; with the datasheet FOV tolerance (V = 65 +- 3 deg) the 48 mm width needs lip + 59 mm (depth 100 mm); nominal needs lip + 48 mm. (2) A 15 mm proud neighbour casts a shadow on the target spine because the camera sits 33 mm to the +y side: at the approach pose the +y neighbour hides the target spine's +y part, visible width at x = 0 (box 5, 12 mm) **6.7 mm of 12**, box 4 (16 mm) 11.1 mm of 16; the shadow shrinks slowly with standoff (box 5: 40 % of the width visible at lip + 30, 53 % at lip + 45, 56 % at lip + 50, 61 % at lip + 60, 71 % at lip + 90). With flush neighbours the whole width and both neighbour fronts are visible (100 %). Whether a code on a recessed spine can be read therefore depends on where it sits across the spine; no mitigation exists with a camera beside the pad row except a different yaw.
**USB-C side**: vendor STEP (recess vertices on the +x face at camera t = -22.6 .. -12.7, |u| < 7.6) and the datasheet right-hand view agree: the receptacle is on the **+x face** (camera x = tool x). v3's relief lug was on -x (wrong side; v4 README had noted it). v5: tie lug on the +x stem wall below the plug (x 15.4 .. 23.4, y 3.4 .. 11.6, z 85 .. 95, tie slot 1.6 x 3.6 through it). The plug and its cable bend are not modelled (right-angle plug about 16 x 9 x 15 mm, ASSUMED, fits beside the camera: nothing within x 21 .. 35 of the +x face except the lug).
Overview image: `renders/camera_view.png` (side view with FOV wedge, rays, spines and neighbours; occlusion map).

## Barcode pixels per module of the Gemini 305 colour stream (v5, unchanged; the SE4710 table is above)
Colour 1280 x 800, H 94 deg: f = 596.8 px, pixel pitch = 2 d tan 47 deg / 1280 = 0.001676 d (d = depth along the optical axis, spine plane). px/module = module / pitch; DataMatrix 10 / 15 / 20 mil = 0.254 / 0.381 / 0.508 mm, EAN-13 0.33 mm. Targets 2.5 px/module.
| lip -> spine | depth d | pitch | DM 10 mil | DM 15 mil | DM 20 mil | EAN-13 | visible y at x = 0 |
|---|---|---|---|---|---|---|---|
| 20 mm | 61.0 | 0.102 | 2.49 | 3.73 | 4.97 | 3.23 | -6.2 .. +71.5 |
| 30 | 71.0 | 0.119 | 2.14 | 3.20 | 4.27 | 2.77 | -12.6 .. +77.9 |
| 33 | 74.0 | 0.124 | 2.05 | 3.07 | 4.10 | 2.66 | -14.5 .. +79.8 |
| 36 | 77.0 | 0.129 | 1.97 | 2.95 | 3.94 | 2.56 | -16.4 .. +81.7 |
| 45 | 86.0 | 0.144 | 1.76 | 2.64 | 3.53 | 2.29 | -22.1 .. +87.4 |
| **50 (approach)** | **91.0** | 0.153 | 1.67 | **2.50** | 3.33 | 2.16 | -25.3 .. +90.6 |
Smallest of the two image axes (the tilt axis is the same pitch at tilt 0; the exact projection is in `data/verify.json`) differs by < 1 %.
**Standoff for >= 2.5 px/module** (spine centre): DataMatrix **10 mil: d <= 60.6 mm (lip + 19.6 mm)**; **15 mil: d <= 91.0 mm (lip + 50 mm)**; **20 mil: d <= 121.3 mm (lip + 80 mm)**; **EAN-13: d <= 78.8 mm (lip + 37.8 mm)**. All are >= the 50 mm minimum depth of `common/params.py` (the colour stream does not need depth; the datasheet's own depth numbers are operating range 4-100 cm, ideal 7-50 cm); only 15 mil and 20 mil are also >= the 90 mm "good depth". The Gemini colour camera is fixed focus: its sharp range is not in the datasheet (ASSUMED sharp from about 60 mm); **measure it before relying on the 10 mil / EAN numbers.** In practice: approach at lip + 50 (sees everything, decodes 15 / 20 mil codes), then creep to lip + 20-37 mm for 10 mil and EAN-13 (the spine's +-6 mm width stays in the FOV down to about lip + 20; the neighbours leave the FOV below lip + 48 mm).
The pressed pose (spine at z 154) is d = 36 mm: closer than the 50 mm minimum depth and with the spine outside the FOV, so reading is only done in the backed-off poses above.

## Pad bar strength (PA12-CF printed, E = 3.5 GPa, allowable 25 MPa: the brief's conservative values; no layer-adhesion knock-down)
First-order beam model, no FEA: the bar is a cantilever from the stem face (x = 15.5) to the pad axis (x = 60) with EI(x) taken from the CAD cross-sections (skin + ribs + bosses, pad hole included: I = 2634 mm4 at the root, 231 mm4 at the pad), plus the rigid rotation of the stem top (C-section I = 29 234 mm4) under the net moment; bending stress M c / I along the bar and in the stem walls (+ axial).
| case | loads | outer-pad deflection | max stress | safety factor (x2 Kt) |
|---|---|---|---|---|
| (a) push-on | buffers compressed 3 N each + 20 N arm push on one outer pad (23 N) | 0.128 mm | 3.65 MPa (bar root) | 6.9 (3.4) |
| (b) pull | 3 pads x 80 kPa x 1.16 cm2 = 9.28 N each, symmetric | **0.031 mm** | 1.47 MPa | 17.0 (8.5) |
| (c) worst case, one outer pad only | 3 N + 20 N = 23 N on one outer pad (a single pad cannot hold more than 9.28 N in pull) | 0.136 mm | 3.65 MPa | 6.9 (3.4) |
| (b1) one outer pad holds | 9.28 N | 0.055 mm | 1.47 MPa | 17.0 (8.5) |
Nut bearing at the 0.3 N m assembly torque (preload 150 N + 23 N): front nut on the pocket floor 3.7 MPa (SF 6.7), rear washer on the boss 0.8 MPa (SF 33). At SMC's 3 N m the front nut would load the pocket floor with 32.5 MPa (> 25), so the torque limit is part of the design. The rib end at x = 54 merges with the boss circle, so there is no skin-only section next to the pad (with ribs to x = 49 the same calculation gave SF 3.4).
**Not covered**: layer adhesion (the printed bar is loaded in the layer plane when built bar-face-down), creep under the nut preload, the boss plate bending around the hole, vibration, the +-10 deg lean.

v6 re-run (`verify.py`, same method): pull case deflection 0.031 mm, safety factor min 6.9: unchanged (the scanner cradle and the decoder tray are not in the load path of the bar; the 0.05 N m of the added 10.5 g about the stem was not added to the moment model).

## Tubes, collector, buffer stroke
As v5 (tube axis z = 88, collector at (0, -44.5, 88), trunk straight down at y = -44.5, 1.3 mm clear of the wrist housing). v6: the collector slides in from -y (channels in the cheek ends) because the scanner cradle covers the bay; exact distances: scanner - collector 6.4 mm, decoder - collector 4.6 mm, decoder - right tube 8.8 mm, scanner - trunk 25.9 mm, scanner - camera 40.8 mm. The new parts are all at z >= 95.5, far above the ReBeL wrist housing (z < 52.7, r <= 40).

## Pressed on boxes 1-5 (exact OCC distances to the 15 mm proud neighbours, pad heads retracted 5 mm; v6 / v5)
| box | closest part (pads) mm | camera mm | tool_body mm | front nut mm | engine mm | decoder mm |
|---|---|---|---|---|---|---|
| box 1 (15 mm) | 3.5 / 3.5 | 20.98 / 20.98 | 5.50 / 5.50 | 5.52 | 26.1 | 33.9 |
| box 2 (16 mm) | 4.0 / 4.0 | 20.98 / 20.98 | 5.50 / 5.50 | 5.59 | 25.6 | 33.9 |
| box 3 (16 mm) | 4.0 / 4.0 | 20.98 / 20.98 | 5.50 / 5.50 | 5.59 | 25.6 | 33.9 |
| box 4 (16 mm) | 4.0 / 4.0 | 20.98 / 20.98 | 5.50 / 5.50 | 5.59 | 25.6 | 33.9 |
| box 5 (12 mm) | 2.0 / 2.0 | 20.98 / 20.98 | 5.50 / 5.50 | 5.50 | 27.7 | 33.9 |
Pads 3.5 / 4.0 / 4.0 / 4.0 / 2.0 as in v5 (min over all non-pad-head parts is the pad bodies); nothing is closer than in v5, the new parts are 25 mm and more from the boxes (all new geometry is at z <= 118 while the neighbours' proud plane is at z = 139).

## Printability and process
`tool_body`: 57.8 cm3, 150.0 x 80.7 x 80.8 mm in the build orientation (fits 220 x 220). Build as v5: **bar front face (z = 133.5) on the bed**, flange face on top. The cradle, neck plate and decoder tray are side outcrops 16 .. 38 mm above the bed: their +z faces (cradle front end, tray roof tabs, ledge tops) are overhangs. **Bridge-aware voxel support 14.3 cm3** (25 % of the part; v5: 11.5 cm3), raw solid upper bound 135 cm3. The tray was opened to the bed side (columns + tabs instead of a closed roof) to save about 14 cm3 of support and 1.3 g. Wall check: min **3.00 mm** (60 000 samples; 0 sample below 2.95 mm: -). Mass model as v5 (PA12-CF 1.2 g/cm3 x 0.9).

## Bill of materials (new / changed vs v5; everything else as in the v5 BOM)
| # | item | code | qty | mass |
|---|---|---|---|---|
| 1 | Zebra SE4710 imaging engine with its 27-pin ZIF flex (89.4 mm) | `SE4710-A00-xxx` - **exact SKU / flex variant to confirm** | 1 | 4.8 g |
| 2 | Zebra PL3307-B decoder board (standard size, 30-pin ZIF host, micro-USB B) | `PL3307-B` + engine adapter - **SKU to confirm** (the spec sheet lists the SE4710 as compatible) | 1 | 5.7 g |
| 3 | micro-USB B cable (right-angle plug, service loop + run down the arm) | to choose | 1 | not counted |
| 4 | M1.4 x 5 pan-head screw (ISO 14583 / DIN 7985, steel) into the engine own M1.4 x 0.3 threads, 0.7 in-lbf | - | 2 | 0.2 g |
| 5 | printed `tool_body` (v6, PA12-CF) | - | 1 | 62.4 g (v5 56.8 g) |
| 6 | RTV / Kapton tape over the open end of the decoder tray, cable ties for the decoder cable | - | - | not counted |

**Why the two M1.4 screws are needed.** The engine has no clip or snap feature; Zebra mounts it with M1.4 screws into the chassis threads (integration guide, Mounting). They go into the engine own threads through clearance holes in the printed wall, so the v5 rule "no screw into plastic" holds (no heat-set insert, no tapped plastic). A friction fit alone gives no positive retention against tolerance and arm vibration; the thread engagement is 2.0 mm (Zebra maximum 2.1 mm).

## Assembly order (all swept in `verify.py`, section `access`: 0 mm3 blocked)
1. Body alone on the flange: 6 x M3x10 CSK from +z (the phi6 access columns are clear of the cradle, the neck and the tray: swept with the engine and the decoder present, 0 mm3 blocked; only the camera has to be off).
2. Pads, nuts, washers, elbows as v5.
3. **Collector slides in from the -y end** (channels in the cheeks), tubes, trunk.
4. **Camera: 2 x M3x8 + washer, driven from -y through the empty cradle (phi4 tunnels, x = +-10, z = 106)** - before the engine!
5. **Decoder board** slides into the tray along +y, USB / flex attached, RTV or tape over the open end. **Engine** slides into the cradle along the scan axis from the front (flex into the board first), 2 x M1.4 x 5 from -w at 0.7 in-lbf.
6. Trunk and decoder cable down the arm; service loop for joint 6.

## Verification (`data/verify.json`, run on this build)
| check | result |
|---|---|
| interference, all 276 pairs of 24 solids | **0 mm3** everywhere; 38 pairs within 3 mm are designed contacts (engine - body 0.04 mm (pressed on the wall), decoder - body 0.2 mm, as v5 for the rest) |
| keep-out (nothing but pads and the bar above z = 119, bar within y +-12) | **pass** (cradle / engine / screws z <= 117.9, tray z <= 108.3) |
| pressed pose boxes 1-5 | pads 3.5 / 4.0 / 4.0 / 4.0 / 2.0 mm; new parts >= 25 mm |
| camera | 0.000 % blocked (0.000 % within 300 mm), aim depth 91.0 mm, y max 53.7 mm |
| scanner / decoder | see above: pupil field 0 % blocked, flex slack 40 mm, route collisions 0 |
| strength, buffer stroke, tubes | unchanged / pass |
| access sweeps | flange screws (all parts but the camera present), camera screws (engine absent), rear nuts, collector slide-in from -y, pads from the front, engine slide-in (40 mm) + 2 screw drivers, decoder slide-in (60 mm): all free |
| STEP / STL | 24 STEP parts re-import (volume error < 1e-3); `stl/tool_body.stl` watertight |
| URDF | `xacro` + `check_urdf` (`ROS_DOMAIN_ID=177 ROS_LOCALHOST_ONLY=1`): macro `left_suction_tool`, 8 frames; 24 visual meshes, 65 convex collision pieces (coacd), inertial from the CAD |

## Limitations / assumptions (honest list)
1. **DataMatrix 15 / 20 mil working ranges are assumed** (datasheet has only 10 mil DM; near limit 74 mm kept, far limit scaled by module size). SE4710 field 42 x 28 deg and the pupil position are from the datasheet figure; the pupil x offset (3.6 mm off the engine centre) is not applied.
2. **Strict v3 conservative field test is not 0 % (2.9 %)**; the physical pupil test is 0 %; with the +-2 deg pointing tolerance 4 % of the outermost rays graze the middle pad lip. A smaller tilt (cross at lip + 60: 17.6 deg) would clear the tolerance case but moves the aim point to y = -12.6 mm at lip + 20.
3. **PL3307-B connector positions and the flex fold are not verified** (no STEP / drawing of the board, no engine flex drawing): the board orientation in the tray, the micro-USB side and the 90 deg flex fold are assumptions; the flex route is checked only as a polyline (length, collisions).
4. SE4710 SKU (SE4710-A00-xxx, flex variant) and PL3307-B SKU to confirm. Engine locator holes A/B (phi1.2) are not used; the engine is held by the 2 x M1.4 in its own threads (2.1 mm engagement, as v3: thin) and the pocket. M1.4 screw positions are the v3 reading of Fig 2-4 (the second face is assumed mirrored with the same (x, a)).
5. Mass: printed PA12-CF 1.2 g/cm3 x 0.9 fill (ASSUMED), SE4710 4.8 g (datasheet), PL3307-B 5.7 g (datasheet), screws not in the mass (target 0.22 kg met only without the screws).
6. Support volume rises from 11.5 to 14.3 cm3; the cradle front, the tray tabs and the ledge tops need support or a different build orientation.
7. The camera screws can only be driven (and the camera can only be serviced) with the engine removed: the driver goes through the two phi4 tunnels in the -w wall and across the empty pocket. The engine itself comes out with its 2 screws.
8. Engine open to dust (no window), decoder board uncovered at the -y end (RTV / tape), cable tie lugs for the decoder cable not modelled.
9. All v5 assumptions remain (collector proxy, elbow height, pad proxy, camera lens offsets, ...), see below.

## v5 assumptions (still valid)
1. Collector part number and block size (24 x 10 x 16, 12 g, ports on three faces + bottom) are the v3 proxy, not a catalog part; the elbow height 14 mm (from `common/params.py`), tube axis 9.5 mm below the inlet face, 7 mm barrel, 3 g elbow mass; pad 12 g. The pad body is a proxy from the catalog drawing (no SMC STEP).
2. The elbow inlet is on the clamped (rear) body, the buffer moves only the head. If not, see Tubes.
3. PA12-CF 1.2 g/cm3, fill factor 0.90, E 3.5 GPa, allowable 25 MPa (brief), assembly torque 0.3 N m, nut friction K 0.2, min bend radius 10 mm (phi4) / 15 mm (phi6), screws 0.6 / 0.7 g.
4. Camera: FOV H 94 x V 68 colour, H 88 x V 65 depth (datasheet, +-3 deg), fixed focus (range not published), USB-C plug size, the colour sensor is taken at the front-face centre (lens offset +-9 mm not applied), the camera hull is the convex hull of the vendor STEP main solid.
5. Barcodes: module sizes as in the brief; the position of a code across the spine is unknown; recessed spines behind 15 mm proud neighbours are shadowed (above).
6. Screws, washers (camera), Loctite, zip ties, silicone plugs for the two skin access holes are not modelled.
7. The hub plate and the stem were not checked for the robot's flange loads or for vibration (the tool is 0.2 kg; moment at the handoff 0.44 N m with the carton).

## Files
`params.py parts.py build.py verify.py render.py support_model.py lib.py meshlib.py massprops.py README.md SIM_CHECK.md`
`step/assembly.step` (24 solids), `step/parts/*.step`, `stl/tool_body.stl` (mm), `meshes/visual/*.stl` (m, link6 frame, 24 parts), `meshes/collision/*.stl` + `manifest.json` (65 convex pieces, m, coacd; tubes excluded), `urdf/left_suction_tool.urdf.xacro`, `data/{verify,mass,printed_parts}.json`.
`renders/`: `assembly_{iso,front,side,top}.png`, `exploded_iso.png`, `section_x0.png`, `section_y0.png`, `pressed_on_box5_{side,iso}.png`, `pressed_on_box4_{side,iso}.png`, `camera_view.png`, `scanner_view.png` (SE4710 field, axis, reading planes, camera wedge), `scanner_closeup_{iso,front,top,bottom}.png`, `compare_v5_v6_{iso,front,side}.png`.
