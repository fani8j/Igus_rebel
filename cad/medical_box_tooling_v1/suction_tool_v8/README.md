# suction_tool v8 - left-arm suction tool, 50 deg bend, one printed body

One printed PA12-CF `tool_body` (flange hub + twin-wall neck + pad bar + one sensor block on the -y side), 3 ZP2 pads in a vertical row, Gemini 305, SE4710 scanner, PL3307-B decoder, a custom 3-to-1 collector on the middle pad inlet, and the L1 bag cup at its old place on link6.
CAD only: nothing was printed or run on a robot.

## What changed against v7, and why

The layout follows the approved concept (clean slim neck, sensors in one block behind the cabinet front).

* Bend 40 -> 50 deg; the pads sit further from the flange axis (TCP below).
* Sensors: camera, scanner and decoder are all in one block on -y. The camera looks along the pad axis from y = -52.
* Vacuum: the middle pad has no elbow. A turned spigot plugs into the collector; the outer pads keep elbows, with near-straight tubes (they slope 1.5 mm).
* Neck: two 3.2 mm walls, x -16..20. The +x side was widened from 16 to 20 (walls and webs) for sideways stiffness.
* Bag cup: the receiver seats on a boss that replaces the v7 `v8_pad_left`, same seat plane and M4 positions, u 90..114.
* Scan and camera are further from the box than on v7 (see the numbers). This is a loss, not a gain.

## Rebuild
```
PY="/media/farhan/My Passport/igus_nvidia/venvs/cad/bin/python"
export TMPDIR="/media/farhan/My Passport/igus_nvidia/scratch_suction_tool/tmp" PYTHONDONTWRITEBYTECODE=1
nice -n 19 $PY build.py          # step/, stl/, meshes/, urdf/, data/mass.json, data/printed_parts.json
nice -n 19 $PY check_basic.py    # data/check_basic.json (check 7 runs the exact FE in v8_clean/lead, about 2-4 min)
nice -n 19 $PY verify.py         # data/verify.json
nice -n 19 $PY wrist_check.py    # data/wrist.json
nice -n 19 $PY render.py         # renders/
```
`check_basic.py` check 7 and check 4 import scripts from `/home/farhan/.cache_medicine_scratch/v8_clean/` (outside the repo).

## Frames

P = pad frame (x pad row, up at press; y across; z pad axis, lips at z 159). L = link6 (flange face z 52.7). Exports are in L; the tool link is fixed to link6 with an identity joint.
The bend is Ry(50 deg); flange face centre at P (7.89, 0, 38.38).

| link6 -> | v8 xyz (mm) | rpy pitch | v7 xyz (mm) |
|---|---|---|---|
| `suction_tcp` | (87.33, 0, 136.28) | 50 deg | (57.21, 0, 131.18), 40 deg |
| `suction_tcp_compressed` | (83.50, 0, 133.06) | 50 deg | (53.99, 0, 127.35) |

Other frame names are as on v7: `wrist_camera_mount`, `wrist_camera_color_optical_frame`, `scanner_optical_frame`, `pad_{1,2,3}_suction_frame`. Macro: `left_suction_tool`. The TCP must be re-taught after mounting.

## Numbers, v8 against v7

| item | v8 | v7 |
|---|---|---|
| mass without / with screws | 0.2405 / 0.2469 kg | 0.2179 / 0.2231 kg |
| printed body | 83.3 g, 77.1 cm3 | 60.4 g, 56.0 cm3 |
| CoG in link6 (mm) | (23.8, -21.1, 94.6) | (25.2, 4.3, 90.7) |
| lip deflection, 23 N sideways (exact voxels, 1.5 mm) | 0.317 mm | 0.301 mm |
| lip deflection, 23 N vertical | 0.176 mm | 0.221 mm |
| camera depth FOV blocked by the tool and pads | 5.2 % | 0.0 % |
| camera depth to the spine at approach | 143 mm | 91 mm |
| scanner distance at lip + 50 | 161 mm | 100 mm |
| scanner axis to spine normal | 25.7 deg | 19.3 deg |
| 12 mm spine seen between neighbours 15 mm proud, lip + 50 | 4.6 mm | 6.5 mm |
| support, recommended build direction | 11.1 cm3 | 3.2 cm3 |

Stiffness: limit 0.4 mm, target 0.33 mm sideways. An earlier figure of 0.21 mm came from a 2 mm voxel grid built by surface voxelisation and fill. That method thickens 3 mm walls and reads too stiff; do not use it. On the 1.0 mm grid v8 gives 0.321 mm sideways and v7 0.296 mm.

## Sensors

* Camera: whole target spine seen with flush neighbours. With neighbours 15 mm proud it sees 56-67 % of the target spine (same as v7). Colour pixels per module at lip + 50: DataMatrix 10 mil 1.05, EAN-13 1.37, so the camera is not a barcode reader.
* Scanner: with flush neighbours the full 12 mm width is seen over lip + 20..80. With neighbours 15 mm proud **no plane shows the full width**: 2.8 mm at lip + 20 to 6.5 mm at lip + 80 (16 mm spine: 7.4 to 9.8 mm). v7: 3.7 to 8.3 mm.
* Pixels per module (scanner): DataMatrix 10 mil 3.3 at lip + 20 to 2.2 at lip + 80, inside the datasheet 74-257 mm range.
* Decoder flex (89.4 mm, 14 mm wide ASSUMED, connector position UNKNOWN): to the board underside 70.7 mm, bend radius 5, ribbon clearance 4.0 mm, 19 mm of slack to stow. To the board -y end 52.7 mm (37 mm slack), but the decoder zip tie crosses that end. To the -x end it does not fit (104 mm).

## Printing

Recommended: build up = link6 -x. Support 11.1 cm3, footprint 135 x 108 mm, height 152 mm, no trapped support, almost none in the collector or pad pockets (voxel estimate, not a slicer).
Layers: at the hub root they run along the neck (good). On the upper neck they cross at 50 deg, and along the pad bar at 40 deg, so layer adhesion matters there and is not covered by any strength number.
Flange face down (link6 +z) needs 37 cm3 and stacks layers across the neck root; do not use it.

## Assembly order

1. Heat-set the 2 x M4 inserts into the bag-cup boss.
2. Scanner engine into the cradle from the front, 2 x M1.4 from the +w side (before the trunk tube; the camera may be off).
3. Body to the flange: 6 x M3x10 CSK, hand tight (about 0.15 Nm) with thread locker. **Before the collector.** For screws 2 and 3 the bag cup must be off.
4. Collector in through the +y window, 2 x M3x8 CSK from -y.
5. Screw the spigot into the middle pad; push pad + spigot in from the front; fit washer and rear nut through the relief (thin 14 AF spanner from +y).
6. Outer pads, washers and rear nuts (14 AF socket from behind) **before** the elbows.
7. Elbows, the two push-in fittings on the collector, the two 4 mm tubes.
8. Camera, 2 x M3x6 from +y (free even with the bag cup on).
9. Trunk tube through the -y port into the collector; decoder into its rails from -y; flex; zip ties.
10. Bag cup last.

Removing the tool from the flange needs screw 5, so the trunk tube, left fitting and collector (and therefore the middle pad) come out first.

## Bill of materials

Custom: `tool_body` (PA12-CF); `collector` 18 x 14.3 x 16.3 mm (POM, 4.8 g + push-in cartridge 2 g; aluminium would be 11.3 g with cartridge); `spigot` (aluminium, M5 male, 8 AF, phi 7 plug, O-ring about 5 x 1, size to confirm).
Bought: 3 x ZP2-T4030WNK10-B5; 2 x KQ2L04-M5 (ASSUMED); 6 x M10x1 nut 14 AF, 3 washers 10.5/20/1; 2 straight M5 - phi 4 push-in fittings and 1 phi 6 push-in cartridge (parts to choose); PU tube 4 and 6 mm; Gemini 305; SE4710; PL3307-B + flex; bag cup module (`../bag_cup_module`, without its `v8_pad_left`).
Fasteners: 6 x M3x10 CSK, 2 x M3x6 pan, 2 x M1.4x5, 2 x M3x8 CSK, 2 x M4 x 5.7 heat-set inserts (their M4x10 screws belong to the bag cup module), 3 zip ties.

## Flange screws and strength

23 N at the lips gives at most 44.5 N screw tension (rigid-plate model), 1.4 MPa on the countersink cone, 2.9 MPa hub plate bending. Preload is the dominant load on the plastic. FE stress peak 3.3 MPa at 1.5 mm voxels. No creep, fatigue or layer-strength check.

## Wrist clearance (data/wrist.json)

Grid: joint 5 -94..+94 step 4, joint 6 -177..+177 step 6 (2880 poses), joint 4 = 0, with and without the bag cup.
**No restriction: the whole joint-5 range is clear for every joint-6 angle**, at both a 3 mm and a 10 mm threshold. Minimum 58.3 mm, between the trunk tube and link5, the same with the bag cup (distances above 60 mm are not resolved).
On the planned level 2 and level 5 picks the tool stays 58 mm and the bag cup 82 mm from link4/link5. The concept's 16.8 mm was the main tube running on along the arm: a straight 60 mm continuation of the stub comes within 11.4 mm of link5, so guide that tube when it is routed.

## Reach and wall distance

Kinematics and point-sampled collision model only (`tools/robot_kin.py`, rules of `tools/parking.py`), real meshes, scratch URDF `/home/farhan/.cache_medicine_scratch/medicine_v8.urdf`. Not run in Isaac, MoveIt or on the robot.

| level (target) | left joint margin v8 | v7 |
|---|---|---|
| 3 (T3, T4, E1) | 17.7 deg | 19.9 deg |
| 4 (T5) | 14.6 deg | 14.7 deg |
| 5 (T6) | 22.8 deg | 21.4 deg |
| 6 (T7, T8) | 22.8 deg | 21.4 deg |

Level 2 (T2) parking distance, runs with different planner seeds: 0.36 m 2/2, 0.38 m 3/3, 0.40 m 3/3; 0.34 m only 1/3, 0.42 m 0/1. Park at 0.36-0.40 m.

Wall distance (box side to side wall, 15 mm rule): 38.6 mm needed at both walls from the geometry (v7 80-81 mm). Pick sequence of the left arm with the side wall moved next to the box:

| level | left wall | right wall | v7 |
|---|---|---|---|
| 2 (T2) | OK from 42 mm in 3/3 parking poses, from 38 mm in 2/3 | OK from 38 mm | not run |
| 5 (T6) | OK from 40 mm | OK from 38 mm | OK at 82, fails at 78 mm |
| 6 (T7) | OK from 38 mm | OK from 38 mm | left wall: OK at 82, fails at 78 mm |

Only the left arm was swept. The right gripper needs 48 mm or more. Scripts: `/home/farhan/.cache_medicine_scratch/v8_clean/lead/real_reach.py`, `exact_fe.py`, `wrist_v8.py` (outside the repo).

## Limitations

* Assumed: fitting, elbow and cartridge sizes; O-ring; M1.4 holes on the engine's +w face; 1.5 mm of free board edge on the decoder lips; camera M3 thread depth; printed density 1.2 g/cm3 at 0.9 fill.
* Mass with screws has 3 g of margin and excludes cables and zip ties.
* About 1.2 mm of wall remains beside the collector's cartridge recess (turned part, not the print).
* The v7 bag cup export `receiver_left` overlaps its own `v8_pad_left` by 401 mm3; check the printed v7 parts.
* The wrist check covers link4, motor4, motor5 and link5 only, not links 1-3, the other arm or the cabinet.
* The buffer stroke assumes the pad inlet does not move with the pad head.
