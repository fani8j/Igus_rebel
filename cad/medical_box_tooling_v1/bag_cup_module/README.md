# bag_cup_module - quick-change bellows cup (bag opener) for BOTH ReBeL arms

A second sub-project opens the plastic bag inside a carton / the peel pouch held by a holder: each arm holds one larger round bellows cup on the film (left cup on the face on its side, right cup on the face on its side), then the arms move apart along the rail. This folder is the **mechanical interface** for that cup: a printed
`cup_cartridge` that carries the cup and seals to a printed `receiver` (one per arm) with an O-ring face seal, 2 dowels and ONE **captive** thumb screw. The receiver carries a permanent push-in fitting for the arm's own vacuum line, so a cup (or a
cup size) is swapped **without tools and without touching the tube**. The existing tools are not edited: `suction_tool_v7/`, `gripper_tool/`, `common/` are imported read-only (v7 `params.py` / `lib.py` / `wrist.py`, gripper `params.py`, STEP and mesh exports).
Parametric CadQuery, millimetres. Nothing was run on a robot. `xacro` + `check_urdf` were run with `ROS_DOMAIN_ID=185 ROS_LOCALHOST_ONLY=1`.

**Current choice: LEFT = L1 (v8 pad on the stem wall), RIGHT = R1m (mirrored foot on the -y side of the gripper, operator decision 2026-11-20); R1 (+y side) stays documented as the alternative.**
Revision 2026-11-20: R1m is the real right CAD (STEP / STL / xacro / renders); thumb screw is captive (M4 x 12 + DIN 6799 E-clip in the cartridge); L1 removal path clearance 0.51 -> 2.50 mm; v8 pad 8 -> 10 mm; wrist grid includes +94 deg.

Placeholder cup (real part): **Piab B30-2.37**, 2-convolution bellows, HNBR 75 Shore A, height 26.2, min OD 34.5, OD actuated 38.4, max stroke 14, 7 g, 10 cm3, 22 / 27 N lift at -60 / -90 kPa, 1/8" thread.
The cartridge does not depend on the cup size: `BAG_CUP_SIZE=B40-2` / `B50-2` (ASSUMED class numbers, OD 45 / 55, height 32 / 38) regenerates the cup proxy and every check (`verify.py size <cand> <size>`).

## Rebuild
```
PY="/media/farhan/My Passport/igus_nvidia/venvs/cad/bin/python"      # cadquery 2.7, OCP 7.8, trimesh, coacd, shapely
export TMPDIR="/media/farhan/My Passport/igus_nvidia/scratch_suction_tool/tmp"
nice -n 19 $PY build.py                       # ~4 min: step/{left,right,common}, step/assembly_{left,right}.step, stl/, meshes/{visual,collision}, urdf/bag_cup_module.urdf.xacro, data/mass.json, data/printed_parts.json
nice -n 19 $PY verify.py cand L1 R1m R1       # ~5 min per candidate (<= 4 processes in parallel): data/cand_<name>.json  (left: L1 chosen, L1t, L2, L3;  right: R1m chosen, R1, R2)
nice -n 19 $PY verify.py patch L1 R1m R1      # attach-screw / key access + swap access
nice -n 19 $PY verify.py size L1 B40-2        # the same checks for the bigger cups (also B50-2, R1m)
nice -n 19 $PY verify.py collect              # data/verify.json (all candidates + strength / seal / vacuum)
nice -n 19 $PY right_checks.py                # data/right_checks.json: R1m nut / key access, stop clearances
nice -n 19 $PY shelf_boards_check.py          # data/shelf_boards_check.json: left module vs shelf boards / front trim / walls on every target
nice -n 19 $PY render.py                      # renders/*.png (render.py shelf = the shelf-board renders only)
```
Files besides the requested ones: `place.py` (frames, TCP), `candidates.py` (the 7 placements), `context.py` (read-only access to the two tools and the ReBeL wrist), `metrics.py` (checks), `analysis.py` (strength / seal / vacuum), `meshlib_local.py` (copy of the v7 mesh helper), `right_checks.py`, `shelf_boards_check.py`.
Kinematic follow-ups live in `sim_assets/medical_box_tools/tools/` (new files): `bag_peel_reach2.py` (peel re-run + wrist torque), `v7_reach_check_bagcups.py` (shelf-pick regression with both modules); results in `sim_assets/medical_box_tools/tests/results/` (`bag_peel_reach_r1m.md`, `v7_reach_check_bagcups.md`).

## Frames
* **Cartridge frame C** (the module's own frame): origin = centre of the O-ring face seal on the seat plane, **+x_C = cup axis (out of the cartridge, the lip is the outermost point)**, **+z_C = seat normal (receiver -> cartridge)**, y_C = z_C x x_C. In C the cup lip centre is at x = 47.2 (21 + 26.2), z = 10.
* **link6 frame L**: both arms, URDF `link6`, flange face z = 52.7 (the frame of both tool packages' exports). `T_LC` (link6 <- C) of each placement is in `data/cand_*.json` (`T_LC`).
* **cup_tcp**: origin at the UNCOMPRESSED lip centre, **z = cup axis pointing out toward the bag**, x = seat normal (+z_C), y = z x x. `cup_tcp_compressed` = origin moved 10 mm back along -z (task value; the datasheet maximum is 14 mm).

## Interface concept (as specified, with the decisions the brief left open)
| part | what | note |
|---|---|---|
| `bag_cup` | Piab B30-2.37 proxy (revolved bellows) + **G1/8 male thread 12 mm, 14 AF x 4 hex shoulder (ASSUMED shape)** | the datasheet only says 1/8"; if it is NPT the insert changes to 1/8 NPT, nothing else |
| `cup_cartridge` | printed PA12-CF, 41 x 34 x 6 base + **phi18 boss** (axis 10 mm above the seat; was phi20: 1 mm more clearance to the v7 elbow in the removal path), internal phi4 air channel (printed 90 deg elbow, no plug), seal face on the underside, **underside pocket phi9.2 x 1.6 for the E-clip** | the cup axis is PARALLEL to the seat, so the bag pull (27 N) and the side load go into the dowels in shear, not into the thumb screw |
| `insert_g18` x 2 | brass press-in / heat-set insert **G1/8 female, OD 12 x 14 long, knurled (custom-turned, code ASSUMED)**: one in the cartridge boss (cup thread), one in the receiver outlet boss (push-in fitting) | **chosen over a captured hex nut**: a nut has to be retained against the 27 N pull from the inside, which needs an open plenum pocket in the air path plus a cover and a second seal; the insert keeps the path one printed channel. 3.3 mm wall around the insert in the phi18 boss, seal on the cup hex shoulder (PTFE tape / sealant on the thread) |
| `o_ring` | **O-ring 8 x 1.5 NBR 70 (ISO 3601-1 8.00 x 1.50)**, face seal on a groove in the cartridge underside | groove ID 8.0 (= ring ID, vacuum inside: atmosphere presses the ring onto the inner wall), OD 12.0, width 2.0, depth 1.15 -> **23.3 % squeeze**, 76.8 % gland fill, 0 % stretch, 2.0 mm web to the phi4 channel (the task example 6 x 1.5 leaves 1.0 mm in printed PA12-CF) |
| `dowel` x 2 | ISO 8734 4 m6 x 10 hardened, pressed 6 mm into the receiver, 4 mm proud | cartridge holes d4.1 x 4.6: +y round, -y slot (5 mm along y) so the pin spacing does not over-constrain a printed part |
| `thumb_screw_m4` | **M4 x 12 knurled thumb screw** (DIN 464 / DIN 653 style, d12 x 5 head) with a **turned E-clip groove d3.2 x 0.7**, into an **M4 x 5.7 heat-set insert in the receiver** (hole d5.6 x 8; the same insert part as the v8 pad) | **CAPTIVE IN THE CARTRIDGE**: the screw passes a closed d4.6 hole of the cartridge, the head sits on top, a **DIN 6799 E-clip size 3.2** (retaining washer for shafts 4..5 mm, groove d3.2, ring OD 8.0 x 0.6) sits in the underside pocket (phi9.2 x 1.6) under a 4.4 mm skin. The groove d3.2 is the M4 thread root (core d3.24), so the groove only removes thread crests. Unscrewing the screw (~9 turns, 6 mm) first frees the thread, then the clip lifts the cartridge off the dowels by itself (**jack-out**); screw + cartridge + cup come away as one part, the screw cannot be lost |
| `retaining_clip` | **E-clip DIN 6799 size 3.2** (spring steel, 0.1 g) | clip loads are only the weight of cartridge + cup during the lift-out; the 27 N lip load goes to the dowels, not to the screw |
| `receiver` | printed PA12-CF: seat plate 42 x 36 x 12 (sealing face on top) + outlet boss + the arm-specific mount (foot, gusset) | the sealing face is a printed face: print it on the bed (best flatness) or face it with a 600 grit sanding block; Ra < 10 um is ASSUMED |
| `pushin_fitting` | **SMC KQ2H06-G01** (straight male G1/8 with seal, phi6 tube) - ASSUMED code | the permanent vacuum line of the arm (phi6 x 4 PU, `tube_stub` = first 14 mm) |

**Swap procedure** (no tools, tube stays): (1) unscrew the thumb screw ~9 turns: it first releases the thread, then the E-clip jacks the cartridge up (7 mm); (2) slide the cartridge + cup + screw 30 mm along the cup axis (+x_C), away from the foot; (3) lift it away. New cartridge: reverse (the screw tail of the new cartridge enters the receiver insert hole first, then the dowels), tighten **finger-tight only** (window 0.067 .. 0.084 N m, see strength).
`verify.py` checks the removal path (lift 7, slide 30, lift 60) as a sweep of cartridge + cup + captive screw + clip against every other part (the seat plane and the outlet boss flank are designed seat contacts while the cartridge is on the dowels, lift < 5 mm) and the hand space around the thumb screw.

## Vacuum plumbing (document only, no pump choice)
Three vacuum channels share one pump: **left ZP2 pads (v7 trunk), left bag cup, right bag cup**. Each needs **its own trunk down its arm and its own 24 V solenoid valve + vent at the pump-side manifold**; otherwise an open (not yet sealed) bag cup kills the pad vacuum and the
pad-side vacuum gate of the existing plumbing. The cup lines are phi6 x 4 PU (one KQ2H06-G01 per receiver). The pump will be bought from a local supplier (the KNF N 838 is dropped: lead time / price): its requirement is stated in the "Vacuum" section below.

## Placement: candidates evaluated and the choice
All numbers are for the B30-2.37 cup, from the exported geometry (`data/cand_<name>.json`, summary in `data/verify.json` -> `summary`). Gates = the brief's criteria. Distances are exact OCC (overlap volume + shortest distance) where a part pair is within 12 mm, otherwise surface samples (about 0.3 .. 0.7 mm resolution).
**L1, R1m and R1 were re-run on 2026-11-20 with the final module (captive screw, 5.7 insert, phi18 boss, 10 mm pad, relief / rib changes); L1t, L2, L3, R2 are from the previous module revision (keyhole slot, 8 mm pad, phi20 boss, wrist grid to +92) and were NOT re-run: their columns only serve as screening results.**

### Left arm (suction_tool_v7, tool frame = link6, pad axis in link6 = (0.643, 0, 0.766))
| | **L1 (chosen)** | L1t (old rev.) | L2 (old rev.) | L3 (old rev.) |
|---|---|---|---|---|
| where | -x side of the upper stem, shelf horizontal, **cup axis -x_L (130.0 deg from the pad axis)**, seal centre (-40, 0, 82) | as L1, cup axis tilted 20 deg up (110 deg from the pad axis) | +x end / decoder-tray side, cup axis +x_L (50 deg from the pad axis), seal centre (82, -50, 76) | -y end beyond the collector bay, cup axis -y_L (90 deg), seal centre (-18, -70, 106) |
| mount | **v8 pad (10 mm) on the stem -x wall + receiver foot + gusset, 2 x M4x10** (designed, section below) | same as L1 | screening only (receiver core, no mount) | screening only (receiver core, no mount) |
| keep-out (nothing but pads / bar at z_P > 119): max z_P of any new part | **112.0 (pad / foot top edge) = 7.0 mm margin: pass** | 112.0, pass | **182.2: FAIL by 63 mm** (the cup would be in the shelf press zone) | 116.3 = 2.7 mm margin: pass (tight) |
| depth-camera rays blocked, added by the module (tool alone 0.000 %) | **0.000 %** (v8 pad 0.65 mm from the camera body, receiver 6.7 mm) | 0.000 % | 0.000 % | 0.000 % |
| scanner pupil rays clipped (225), nominal / with +-2 deg tolerance, added | **0 / 0 added** (the 9 clipped with tolerance are the tool's own, as v7) | 0 / 0 | 0 / 0 | 0 / 0 |
| wrist: min distance to link4 / motor4 / motor5 / link5 (grid **q5 -94..+94 incl. the limit +94** (33 values) x q6 -176..176 step 22, 8000 points, threshold 3 mm) | **81.9 mm (link5, q5 = -94, q6 = 66); 100 % of the grid >= 3 mm; allowed q5 = the WHOLE range -94 .. +94 for every q6 (`full_q5_range_all_q6` = true)** | 85.1 (grid to +92) | 77.9 (grid to +92) | 109.3 (grid to +92) |
| flange screws (v7 columns phi6 x 60) | **0, 1, 4, 5 free; 2 and 3 are covered: remove the receiver (2 x M4) first** (the cartridge alone is not enough for 2) | same | all free | all free |
| swap: hand space at the thumb screw (fingertip cylinder r7 x 12, two pinch sectors) / removal path (lift 7, slide 30, lift 60, with the captive screw) | **free / free, min clearance 2.50 mm** (before: 0.51 mm; rear end vs foot / gusset now 2.5 mm, elbow_L > 2.5 mm) | free / **collides** (old rev.: cartridge touches `elbow_L` at the first lift) | free / free | free / free |
| lip outermost, free 30 deg cone beyond the lip | **yes (all other points >= 26.2 mm behind the lip plane), 0 points in the cone** | yes / 0 | yes / 0 | yes / 0 |
| flat bag touching the lip rim, tilted up to 30 deg about any axis: clearance to the rest of the tool / max clear tilt | **+10.9 mm / 35 deg** | +7.0 / 30 deg | **-5.6 mm (hits pad R) / 20 deg** | +10.9 / 35 deg |
| pressed on boxes 1-5 (neighbours 15 mm proud): min distance module -> cartons | **27.0 mm** | 27.0 | **8.0** | 42.3 |
| shelf boards / front trim (section "Shelf check" below) | **>= 79.3 mm to the lower board, >= 136.3 mm to the upper board on every target** | - | - | - |
| mass added / CoG off the flange axis (tool alone 25.5 mm, 0.2177 kg) / joint-6 moment (tool alone 0.055 N m) | **+91.3 g (incl. 8.1 g v8 pad) / 9.0 mm / 0.027 N m** | +88.8 g / 9.8 / 0.029 | +72.7 g (no mount) / **42.0** / 0.120 | +72.7 g (no mount) / 19.4 / 0.055 |

**Choice: L1** (your preferred candidate): it is the only left candidate that passes every gate **and** is designed to the bolt (mount, strength, access). The module also moves the tool CoG toward the flange axis (25.5 -> 9.0 mm off axis) because the cup sits on the side opposite to the camera / decoder.
L1t fails the swap path (the cartridge boss reaches `elbow_L`). L2 is the "+x / decoder-tray end": it points 50 deg toward the pads, so the cup would stand in the pressing volume (keep-out -63 mm, 8 mm from the carton) and a tilted bag hits pad R: **rejected**. L3 (-y end) passes the gates and is the **runner-up**: all flange screws free, 42 mm from the carton, wrist 109 mm; its price is a 2.7 mm keep-out margin, 2.9 mm to `tube_L`, the scanner / trunk side, a CoG 19 mm off axis and **no designed attach** (it would need another v8 boss on the bay end wall): use it only if the covered flange screws 2 / 3 of L1 become a problem.

**Pressed-pose note**: the shelf boards are now checked explicitly (section "Shelf check with the cups on"); the 40 mm pad lip keep-out rule (nothing but pads / bar at z_P > 119) is still the stand-in for the front of the tool. The cup axis points 130 deg away from the pads, 64 mm (cup) / 77 mm (cartridge) behind the lip plane at most.

**Bag-cup TCP, left (L1, B30)**: link6 -> `cup_tcp` **xyz = (-87.200, 0.000, 92.000) mm, rpy = (0, -90.0 deg = -1.570796 rad, 0)** (z_tcp = -x_L toward the bag, x_tcp = +z_L); compressed (-10 mm along the cup axis) **xyz = (-77.200, 0, 92.000) mm**, same rpy. Unchanged by the 2026-11-20 revision.
(B40-2: lip at x = -93.0, B50-2: -99.0, same z / rpy.)

### v8 delta of the left tool body (v7 files untouched; `step/left/v8_pad_left.step`)
No existing v7 feature can carry a bolt-on part (the hub is flush on the flange, the stem is a 3 mm hollow C-section, nothing has a thread). **Minimal body change: one printed pad on the upper-stem -x wall**: 34 mm along the wall (pad-frame z_P 78 .. 112) x 23.2 (y, = the wall width) x **10 mm** outward of the wall plane x_P = -15.5 (was 8 mm), 7.5 cm3 = **8.1 g**, fused into `tool_body` in v8, with **2 x M4 heat-set inserts M4 x 5.7 (hole d5.6 x 8, so a 2.0 mm floor; was d5.6 x 7 in an 8 mm pad = 1 mm floor)** at 18 and 30 mm from the pad's lower edge (z_P = 96 / 108), axes along the wall normal (-0.766, 0, 0.643). The foot moves 2 mm outward with the pad (foot 7.5 mm, M4 head counterbore 4.6, **M4x10 screws unchanged**: the tip ends 0.9 mm above the hole floor). Effects checked: nothing below the flange plane, z_P <= 112 (keep-out), camera and scanner unchanged, **0.65 mm to the camera body** (pad |y| <= 11.6, camera y >= 11.7, unchanged: the pad only grew along the wall normal), 0 mm3 overlap with every v7 part.

### Right arm (gripper_tool, link6; fingers along +z, stroke axis x)
| | **R1m (chosen, operator 2026-11-20)** | R1 (alternative) | R2 (old rev.) |
|---|---|---|---|
| where | **-y body side, cup axis -y_R (90 deg to the tool axis = points sideways)**, seal centre (0, -55, 100), foot on the stop's **-y** side plate (y = -24 .. -34) clamped by the **two existing d5.2 body holes (x = +-15, z = 113)**: the stop bolts M5x55 become **M5x60 DIN 912 turned round (heads in counterbores of the foot, key from -y), the two stock nylock nuts move to the +y side of the body** (y = 24 .. 29, the mirror of their stock position; tip 3.5 mm beyond the nut) | mirror image: **+y side**, heads in the foot, the stock nuts stay on -y | shelf on the gripper plate (z = 67), bolted into the 2 existing M4 heat-set inserts of the flange disc (+-14, 25.5), seal centre (0, 52.5, 79) |
| fingers / pads / jaws, top-stop sweep (open 56 mm and closed-16 states) | **no module part within 12 mm of any finger, pad or jaw; top-stop: the foot touches its side plate by design (0.0), cartridge 11.0 mm; 0 mm3 overlap in both states. The stop itself is not modified: crossbar-to-finger 2.5 mm (closed 16) / 6.5 mm (open), crossbar-to-pad 7.6 / 25.0 mm, as stock** | same | same |
| box takeover from above | **module max z = 127.2: 99.7 mm behind the fingertips (226.9), 40.3 mm behind the box-top / stop plane (167.5) and 40.3 mm from the gripped-carton block** (requirement >= 20) | same | z = 106.2 (120.7 behind the fingertips) |
| lip outermost / 30 deg cone / tilted-bag plane | yes / 0 points / **+9.65 mm, max 30 deg** | same | yes / 0 / **-2.4 mm (the gripper body / disc hit a 30 deg bag), max 25 deg** |
| wrist (grid q5 -94 .. +94 incl. the limit) | **101.5 mm (link5), allowed q5 = -94 .. +94 for every q6** | 101.4 mm, same range | 71.6 (grid to +92) |
| attach strength (rigid-edge model, worst load = pull 27 N + 10 N side in both directions) | **2 x M5 through the body: 41 N tension per bolt, SF 146** | same | **2 x M4 in 4 mm disc inserts: 116 N per bolt vs ~222 N assumed pull-out = SF 1.9 (< 3): FAIL** (lever 5.5 mm to the plate edge) |
| tool access | **nuts (+y): box wrench column r8 x 40 free (both nuts, both jaw states). Bolt heads (-y, in the foot): the straight 60 mm key column is blocked by the cup bellows, a key tilted 10 deg is free (az 45 / 225 deg) or take the cartridge off first (then straight)** | heads at +y: same numbers (tilt 10 deg) | - |
| swap path / hand space | free / free, **min clearance 2.50 mm** (before 0.92 mm: foot relief 1.5 mm + ribs ending at the plate top) | free / free, 2.50 mm | free / free |
| mass added | **+114.9 g gross (incl. the 2 re-used stock nuts 3.6 g), +88.9 g net of the replaced M5x55 bolts + nuts (26.0 g)** | +111.3 g gross, +88.9 g net (bolts 22.4 g) | +84.5 g |
| M4 plate screws at the foot side (service) | the 2 plate screws on the -y foot side are hidden under the foot: remove the receiver first | same on +y | replaced by the M4x22 |

**Choice: R1m** (operator decision; the gripper is symmetric about y = 0 so every gate number of R1 carries over, the re-run confirms it). Why the bolts are turned round: a nut-in-foot variant that keeps the stock bolt direction (heads +y free, nylock nuts in hex pockets of the foot) was built first and **rejected**: the M5x60 tip stands 2 mm proud of the foot face right in the cartridge removal path (first collision at the 4.6 mm lift, 0.009 mm clearance). With the bolts turned round the foot face carries only the flush heads and the tip ends on the free +y side behind a nut. R2 is lower but its attach is weak (the only anchors are 4 mm inserts at the plate edge) and a tilted bag meets the gripper body.
Foot changes with respect to the first R1 build (both R1 and R1m): **1.5 mm relief in the foot face above the plate** (x +-19.5, z >= 100; the cartridge rear end sits 1 mm from the foot face, now 2.5 mm), **side ribs end at the plate top** (z = 100; before they stood 10 mm above it, 1 mm beside the cartridge), bolt shank modelled 60 mm long from the head underside (before 55 mm from the head top: the model bolt was 10 mm too short).
Gripper numbers: stack 0.949 kg, CoG (2.9, 0.0, 110.3) -> with R1m **1.038 kg (net), CoG (3.3, -4.4, 109.6)**: 4.4 mm sideways (-y), joint-6 moment 0.027 -> 0.056 N m (R1: CoG y = +4.4).

**Bag-cup TCP, right (R1m, B30)**: link6 -> `cup_tcp` **xyz = (0.000, -102.200, 110.000) mm, rpy = (90.0 deg, -90.0 deg, 0) = (1.570796, -1.570796, 0) rad** (z_tcp = -y_R, x_tcp = +z_R, y_tcp = -x_R); compressed **xyz = (0, -92.200, 110.000) mm**, same rpy. (B40-2: y = -108.0, B50-2: y = -114.0.) R1 (alternative): xyz (0, +102.2, 110), rpy (-90, -90, 0) deg.

### Cup size (cartridge unchanged)
The cartridge, receivers, mounts and thumb screw are the same for every cup; only the cup proxy changes (`verify.py size <cand> <size>`, `data/cand_<name>_<size>.json`). All three sizes pass every gate on both arms (L1, R1m re-run 2026-11-20: 0 overlap, keep-out margin 7.0 mm, 0.000 % camera / 0 added scanner rays, wrist >= 81.9 / 101.4 mm over the full +-94 deg q5 range, swap path free). **B40-2 / B50-2 numbers are ASSUMED class values (OD 45 / 55, height 32 / 38, lift 46 / 69 N at -90 kPa).**
| cup | left L1: lip x_L / added mass / tilted-bag plane clearance (max tilt) | right R1m: lip y_R / added mass (gross) / tilted-bag plane clearance (max tilt) | cartridge min SF (sections x_C = -4 .. 17) / thumb-screw preload window / dowel bearing SF / cup insert SF |
|---|---|---|---|
| B30-2.37 (real) | -87.2 mm / +91.3 g / +10.9 mm (35 deg) | -102.2 mm / +114.9 g / +9.65 mm (30 deg) | 18.3 / 84 .. 106 N / 16 / 14.8 |
| B40-2 (assumed) | -93.0 mm / +96.3 g / +18.2 mm (40 deg) | -108.0 mm / +119.9 g / +17.0 mm (35 deg) | 11.9 / 94 .. 106 N (narrow) / 10 / 8.7 |
| B50-2 (assumed) | -99.0 mm / +102.3 g / +25.6 mm (50 deg) | -114.0 mm / +125.9 g / +24.3 mm (40 deg) | 8.4 / **106 .. 106 N (window closed)** / 6.9 / 5.8 |
(The cup proxy neck radius is fixed at 7 mm - the G1/8 shoulder - for all sizes; the bellows scale. B50-2 needs the cup 17.5 mm below the seat plane at the widest convolution, which is why the cup is kept off the receiver plate (x_C > 21).) **The M4 x 5.7 insert (needed to keep the captive screw tail at 6 mm, i.e. the lift below the elbow limit) leaves no preload window for B50-2 and a narrow one for B40-2 with the ASSUMED insert pull-out values: for the bigger cups use the 8.1 mm insert and a 16 mm screw (lift 11 mm) or a second screw; the 11 mm lift does not fit under `elbow_L` at L1 (contact at ~10 mm), so this needs another left placement or a second screw and is an open item.**

## Strength / seal (first-order hand models on the real CAD sections, no FEA; printed PA12-CF E = 3.5 GPa, allowable 25 MPa as v7; `data/verify.json` -> `strength`)
Loads (B30): cup pull **27 N** along +x_C + **10 N** side load at the lip (both directions, y and z), worst sign combination; bigger cups scale with the lift force (B40 46 N, B50 69 N, ASSUMED).
| check | result | SF (>= 3) |
|---|---|---|
| cartridge, 4 sections (x_C = -4, 0, 10 through the dowel holes, 17 through the insert bore): axial + bending about y and z, cantilever from the lip | max stress at x_C = 10 | **18.3** (min over the sections; 9.2 with Kt 2) |
| cartridge section through the captive screw (x_C = -13: hole + E-clip pocket under a 4.4 mm skin), behind the dowel row (not bent by the lip load): preload top of window + load-moment tension | 121 N over the net 169 mm2 = 0.72 MPa | **35** |
| receiver root section (x_C = -19, with the gusset / foot) | L1 and R1 / R1m (same foot) | **15.8 / 17.6** |
| dowels (2 x 4 mm, yaw couple + pull split) | 28.8 N max per pin, 2.3 MPa shear (steel), **1.57 MPa bearing in the cartridge (4.1 x 4.6)** | 16 (bearing); 2.45 mm web, 1.3 MPa shear-out |
| cup G1/8 insert pull-out (27 N vs 400 N ASSUMED) | | **14.8** |
| attach: L1 2 x M4 in the pad inserts | 29.3 N tension, 13.5 N shear per bolt vs ~317 N assumed pull-out (5.7 mm insert) | **10.8** |
| attach: R1m / R1 2 x M5 through the body | 41 N tension | **146** |
| O-ring 8 x 1.5 NBR 70 face seal | **23.3 % squeeze** (target 20 .. 30), gland fill 76.8 %, 0 % stretch, 2.0 mm web; ring force 74.6 N (2.5 N/mm ASSUMED); vacuum force on the seat at -90 kPa 6.4 N (helps) | - |
| thumb screw (M4 x 12, k = 0.2) vs the O-ring: required preload = ring 74.6 + rocking tension 15.6 - vacuum 6.4 = **84 N**; the screw acts on the M4 x 5.7 insert (317 N ASSUMED = 450 N x 5.7 / 8.1) -> allowed preload 317 / 3 = **106 N** | **window 84 .. 106 N = 0.067 .. 0.084 N m: finger-tight ONLY.** A hand-tight M4 (0.25 N m = 312 N) would exceed the insert capacity (SF 1.0) | insert SF 3.8 at 84 N |
| thumb head bearing on the closed hole of the cartridge (96.3 mm2) | 1.1 MPa at 106 N, 3.2 MPa at 312 N | 23 / 7.7 |
**Not covered**: layer adhesion (the cartridge prints seat face down, boss along x: the boss is a horizontal cylinder), creep of the printed seat under the O-ring squeeze, sealing-face flatness / roughness of a printed face (a 600 grit sanding block or a thin gasket may be needed), vibration, the real insert pull-out values (both are ASSUMED and need a pull test), the ring force (ASSUMED), the E-clip pull-through (DIN 6799 3.2: far above the lift-out weight, not calculated).

## Vacuum (document only; no pump choice)
* **Three channels, one pump**: left ZP2 pads, left bag cup, right bag cup. Each with **its own trunk down its arm and its own 24 V solenoid valve + vent at the pump-side manifold**; the bag cups open to the film while the pads are idle, so valves isolate them (an open cup would otherwise pull the pad channel down).
* **Cup requirement** (B30): 22 N lift needs -60 kPa; a bag-opening force of 10 N (ASSUMED) with SF 2 -> **>= -55 kPa at the cup**, reached in **<= 1 s** (volume 42 cm3 = cup 10 + 2 m phi6x4 trunk 25 + channels / fittings 7). The leakage of a cup on a plastic film is NOT measured: ASSUMED 1 L/min per cup (lip leaks on wrinkles) - **bench test needed**.
* **Result of the model** (`analysis.py`; same trunk / leak / pump-curve model as `vacuum_sim/pump_sim.py`, re-implemented because `pump_sim.py` writes files when imported and must not be edited; pump curves for the unpublished pumps are the KNF curve shape scaled to free flow / ultimate vacuum, ASSUMED as there):
  | pump class (free flow / ultimate vacuum) | 1 cup, leak 1 L/min: vacuum / time to -55 kPa | 2 cups at once, 1 L/min each | 2 cups, 2 L/min each |
  |---|---|---|---|
  | 6 L/min / 75 % | -57.7 kPa / 0.95 s | -44.9 kPa (never -55) | -27.6 kPa |
  | **12 L/min / 75 %** | -66.8 / 0.31 s | **-57.5 kPa / 1.0 s** | -44.6 kPa |
  | **16 L/min / 80 %** | -73.3 / 0.20 s | **-66.1 / 0.48 s** | -53.8 kPa |
  | 34 L/min / 90 % (KNF N 838, dropped) | -86.0 / 0.09 s | -82.2 / 0.18 s | -74.4 / 0.22 s |
* **Requirement for the local pump**: **>= 12 L/min free air flow and >= -75 kPa ultimate vacuum (16 L/min / -80 % for margin) at 24 V**, so that two cups at 1 L/min leak each hold >= -55 kPa within about 1 s; this also covers the pad channel of `vacuum_sim` (3 pads on a rough carton at 4 L/min each hold -46.6 kPa on the KNF; the 12 L/min class tolerates 1.4 .. 4.0 L/min per pad (jammed .. loose carton) according to its table). phi6 x 4 trunks: phi4 trunks (2.5 mm bore) cost 0.2 .. 0.5 s more. **TODO**: measure the real leak of a cup on the bag film and of the pad channel, then re-check the pump choice; the pad + cup phases never run together if the valves are sequenced.

## Mass / CoG (`data/mass.json`; printed parts = PA12-CF 1.2 g/cm3 x 0.9 fill as v7, so the numbers are conservative: hollowing the receivers / foot would save ~30 %)
| | left L1 | right R1m |
|---|---|---|
| module | cup 7.0, cartridge 12.0, receiver 30.2, v8 pad 8.1, inserts 12, push-in fitting 10, thumb screw 6, E-clip 0.1, dowels 1.8, attach screws 2.8, tube stub 1.2, O-ring 0.2 = **91.3 g** | cup 7.0, cartridge 12.0, receiver 36.0, inserts 12, fitting 10, thumb screw 6, E-clip 0.1, dowels 1.8, 2 x M5x60 25, 2 stock nuts 3.6, stub 1.2, O-ring 0.2 = **114.9 g gross / 88.9 g net** (the 2 stop bolts + 2 nuts, 26.0 g, are replaced) |
| tool alone | 0.2177 kg, CoG (25.2, 4.3, 90.7), 25.5 mm off axis | 0.949 kg, CoG (2.9, 0.0, 110.3) |
| tool + module | **0.309 kg, CoG (7.3, 5.3, 89.0): 9.0 mm off axis**, joint-6 moment 0.027 N m (was 0.055) | **1.038 kg (net), CoG (3.3, -4.4, 109.6)**, 0.056 N m (was 0.027) |
Module CoG in link6: left (-35.3, 7.9, 85.0) mm, right (6.3, -40.4, 103.8) mm. Inertia (about the CoG) in `data/verify.json` -> `candidates.*.mass.combined_inertia_kg_mm2` and in the xacro (the xacro module inertia is the gross module mass; the stock gripper xacro still contains the 26 g of replaced hardware: 0.03 % double count). Both tools stay below the 2 kg payload.

## Bill of materials (per arm unless noted)
| qty | item | note |
|---|---|---|
| 1 | Piab B30-2.37 bellows cup (G1/8 male assumed) | later B40-2 / B50-2 |
| 1 | printed `cup_cartridge` (PA12-CF, 11.1 cm3) | identical on both arms (STL in frame C: seat face down) |
| 1 | printed `receiver_left` (27.9 cm3) / `receiver_right` (33.3 cm3), PA12-CF | link6-frame STL |
| 1 (left) | v8 pad (7.5 cm3, 10 mm) fused into `tool_body` + 2 x M4 x 5.7 heat-set inserts | |
| 2 | brass G1/8 female insert OD 12 x 14 knurled (cartridge, receiver) | custom-turned, code ASSUMED |
| 1 | O-ring 8 x 1.5 NBR 70 (ISO 3601-1) | |
| 2 | dowel ISO 8734 4 m6 x 10 | |
| 1 | **M4 x 12 knurled thumb screw (DIN 464 / DIN 653 style) with a turned E-clip groove d3.2 x 0.7 at 5.3 mm under the head (groove depth 0.4 = thread root)** | captive in the cartridge |
| 1 | **E-clip (retaining washer) DIN 6799 size 3.2**, spring steel | in the cartridge underside pocket |
| 1 | **M4 x 5.7 heat-set insert (hole d5.6 x 8) in the receiver** | the same part as the v8 pad inserts |
| 1 | SMC KQ2H06-G01 push-in male connector G1/8 phi6 (ASSUMED code) + phi6 x 4 PU trunk | the permanent line |
| left: 2 | M4 x 10 ISO 4762 | pad -> receiver foot |
| right: 2 | M5 x 60 DIN 912 (replace the stop's M5 x 55; turned round for R1m) | the 2 stock nylock nuts (M5 DIN 985) are re-used, moved to the +y side for R1m |
| per pump side | 3 x 24 V 2/2 solenoid valve + vent (pads, left cup, right cup), manifold | not in this CAD |

## Shelf check with the cups on (step 3a; `shelf_boards_check.py`, `data/shelf_boards_check.json`, renders `left_pressed_on_shelf_T2.png`, `left_pressed_on_shelf_T5.png`)
Left tool + L1 module pressed on every target carton in the pad frame P (the frame of the v7 render `pressed_on_shelf2`: spine plane at the compressed TCP z = 154, +x_P up). Geometry from `sim_assets/medical_box_tools/data/cabinet_geometry.json` (= `medicine_cabinet_filled.usda`): shelf boards 20 mm thick, 350 deep, front edge **20 mm in front of the spine plane**; front trim |x| 0.472 .. 0.49 m (58 .. 70 mm in front of the spine); body walls |x| = 0.49; carton on the shelf floor, **lower board 1 mm below the carton, upper board (clear height - carton height - 1 mm) above it** (shelf 2: 1 / 9 mm as in the v7 render); neighbours 15 mm proud. The carton distance reproduces the earlier 27.0 mm (frame validated).
| target | shelf / carton | clear / gap above | module -> lower board | module -> upper board | module -> carton + neighbours | tool alone -> lower / upper board |
|---|---|---|---|---|---|---|
| T1 | 1 ultimaster_nagomi | 300 / 49 | 85.4 (bag_cup) | 190.8 (v8 pad) | 27.0 (receiver) | 50.6 / 98.6 |
| **T2** | 2 accuforce | **230 / 9** | **79.3 (bag_cup)** | **136.3 (v8 pad)** | 27.0 | 35.6 / 43.6 |
| T3, T4, E1 | 3 agent_monorail / conqueror | 260 / 29 | 81.1 | 161.0 | 27.0 | 40.6 / 68.6 |
| T5 | 4 angiolite | 310 / 69 | 83.1 | 205.7 | 27.0 | 45.6 / 113.6 |
| T6 | 5 agent_monorail | 290 / 59 | 81.1 | 190.8 | 27.0 | 40.6 / 98.6 |
| T7 | 6 accuforce | 280 / 59 | 79.3 | 185.8 | 27.0 | 35.6 / 93.6 |
| T8 | 6 conqueror_nc_pro | 280 / 49 | 81.1 | 180.8 | 27.0 | 40.6 / 88.6 |
| E2 | 6 angiolite, FIRST carton at the left wall | 280 / 39 | 83.1 | 175.9 | 27.0 | 45.6 / 83.6 |
**Minimum over all reachable shelves: 79.3 mm to the lower board (T2 / T7, the bag cup), 136.3 mm to the upper board (T2, the v8 pad); the module is farther from the boards than the bare v7 tool (35.6 / 43.6 mm on T2).** The module hangs on the -x_P side (x_P -95 .. -15.5, y_P -18 .. +68): for a tool rolled 180 deg about the pad axis the lower / upper numbers swap, still >= 79 mm. Front trim / walls: >= 80.7 mm (T8: 138 mm free next to the carton) and >= 166 mm for the others, **except E2 (first carton, 2 mm from the left wall): the receiver (y_P -18) would hit the wall - but the bare v7 tool (pad bar y_P -52.7 .. +53.7) hits it too (0.0), so this is not caused by the module**. The module's +y_P side (outlet fitting + tube stub, y_P up to 68 mm) is 14 mm wider than the pad bar (53.7 mm) on that side: edge cartons need that lateral margin on the side where the fitting points.

## Shelf-pick reach regression with both modules mounted (step 3b)
See the section "Reach regression" at the end (numbers) and `sim_assets/medical_box_tools/tests/results/v7_reach_check_bagcups.md`.

## Verification (`data/verify.json`)
| check | result |
|---|---|
| geometry in the module | no non-designed overlap between the 16 (L1) / 17 (R1m) parts of the chosen assemblies |
| tool overlap | L1: 0 mm3 with all 24 v7 solids; R1m: 0 mm3 with all gripper solids in both jaw states (open 56, closed on 16); the replaced hardware (2 stop bolts + 2 nuts) is excluded |
| keep-out / camera / scanner (left) | pass (margin 7.0 mm; 0.000 % added blocking; 0 added clipped rays) |
| wrist | min 81.9 mm (left L1), 101.5 mm (right R1m); full joint-5 range **-94 .. +94 deg** for every joint-6 angle (the grid now contains the +94 limit) |
| free cone / bag plane | pass (+10.9 / +9.65 mm at 30 deg) |
| access | thumb screw hand space + removal path pass (**2.50 mm** clearance on L1, R1m and R1); L1 flange screws 2, 3 need the receiver off; L1 attach screws: key tilted 20 deg; R1m bolt heads: tilted 10 deg with the cartridge on, straight with it off; R1m nuts: free wrench column |
| exports | `data/verify.json` -> `exports`: 34 STEP parts re-import (valid, 1 solid each), 4 STL watertight (volume error <= 0.01 %), URDF: `xacro` + `check_urdf` OK (`ROS_DOMAIN_ID=185 ROS_LOCALHOST_ONLY=1`, macros on a dummy `link6` and in the full scratch URDF of the sim tools), TCP frames of the xacro = CAD numbers |

## Limitations / ASSUMED (honest list)
1. **Cup and fittings**: G1/8 male thread + 14 AF hex of the Piab cup, B40-2 / B50-2 dimensions, the G1/8 brass insert (not a catalogue heat-set part), KQ2H06-G01, M4 thumb screw code, insert pull-out values, O-ring force: all ASSUMED (marked in `params.py`).
2. **Captive screw**: DIN 6799 size 3.2 E-clip on a turned groove d3.2 x 0.7 in the M4 thread tail (a custom groove on a catalogue thumb screw; the groove sits at the thread root so it costs almost no strength). The screw tail (6 mm) hangs below a removed cartridge; store cartridges on their side. The 5.7 mm insert leaves only a narrow preload window (finger-tight) and none for B50-2 (see the size table).
3. **Printed sealing face**: a face-seal against a printed PA12-CF face needs flat, smooth faces (printed on the bed, lightly sanded); leakage was not measured. A gasket / metal insert face is the fallback.
4. **Left mount needs the v8 pad** (8.1 g, 2 inserts M4 x 5.7 in a 10 mm pad).
5. **Right mount replaces the two stop bolts M5x55 by M5x60 DIN 912 (turned round on R1m) and moves the 2 stock nuts** (a BOM change of gripper_tool, its files are untouched); the foot clamps the stop's side plate.
6. L1t / L2 / L3 / R2 are screening candidates from the previous module revision (receiver core only, positions from a grid scan, point-sample distances) and were not re-run.
7. The shelf boards and front trim are in the left pressed-pose check now (above); hose routing from the receivers down the arms (outlet toward +y_P / the tool side on the left, +x_R on the right, 14 mm straight stub) is not designed.
8. Wrist check: only the new parts (the tool alone is 50.4 mm in v7); no FCL / swept links, KD-tree surface samples (about 1 mm).
9. Strength: first-order beam / rigid-edge models, no FEA, no layer adhesion, no creep; masses use a 0.9 fill factor (conservative).
10. The vacuum numbers use ASSUMED leak (1 L/min per cup) and assumed pump-curve shapes; no real pump or bag was measured.
11. B40-2 / B50-2: no real cup geometry (convolution shape = scaled proxy, dimensions ASSUMED); the cartridge was only checked, not tested, with their higher lift forces (SF in the size table); the 5.7 mm insert limits the preload window.
12. Nothing was run on a robot; the TCP frames are CAD frames (no calibration).
13. The removal-path clearance treats the seat plane, the outlet-boss flank (while on the dowels, lift < 5 mm) and the screw shank in its hole as designed contacts; everything else (foot, gusset, ribs, elbow_L, tube_L) counts. Surface samples, ~0.3 mm resolution.

## Mismatches / open issues (summary)
* The brief says the gripper body faces are at y = +-15.8: the STEP has the **main faces at y = +-17.5** (15.8 is the rear face); used 17.5 (the stop's side plates sit on them).
* "Reuse the existing M5 / d5.2 holes": done on the right (R1m / R1) but only by changing the stop bolt length (M5x60) and moving the nuts (R1m); the flange-disc M4 pattern (R2) was evaluated and rejected (SF 1.9).
* Left: no existing v7 feature can carry the receiver -> v8 delta (above). Flange screws 2, 3 are covered by L1 (receiver off to service them).
* Captive screw: the M4 x 5.7 insert / M4 x 12 screw (needed because the v7 `elbow_L` stands only ~10 mm above the cartridge at L1 (about 8 mm of lift with 2 mm clearance)) gives a narrow finger-tight preload window; B40-2 / B50-2 need a larger fastener solution (open).
* The vacuum leak and pump numbers are assumptions; insert / O-ring values need a pull / leak test.
* The R1m bolt heads (in the foot, behind the cup) need a key tilted 10 deg (or the cartridge off): same as R1; a variant with the heads on the free +y side (nuts in the foot) was rejected because of the bolt tip in the removal path.
* B40-2 / B50-2 pass every geometric gate (size table) but with assumed dimensions; the real cup datasheets must be re-checked (thread, hex, convolution shape).

## Files
`params.py parts.py place.py candidates.py context.py metrics.py analysis.py build.py verify.py render.py right_checks.py shelf_boards_check.py meshlib_local.py README.md`
`step/{left,right,common}/*.step` (every part; left / right in link6, common in frame C), `step/assembly_left.step` (v7 + module), `step/assembly_right.step` (gripper open 56 + module R1m, stock stop bolts + nuts removed), `stl/{cup_cartridge,receiver_left,receiver_right,v8_pad_left}.stl` (watertight; cartridge in frame C = print position, the others in link6),
`meshes/visual` (m, link6), `meshes/collision` (convex pieces, coacd), `urdf/bag_cup_module.urdf.xacro` (macros `left_bag_cup`, `right_bag_cup` (= R1m): link `${prefix}bag_cup_module` fixed to `parent` = link6 with visual / collision meshes + inertial, frames `${prefix}bag_cup_tcp` and `${prefix}bag_cup_tcp_compressed`), `urdf/test_bag_cup_module.urdf.xacro` (smoke test),
`data/verify.json`, `data/cand_*.json` (per candidate / size; L1, R1m, R1 and the L1 / R1m size files are current, the others are from the previous module revision), `data/mass.json`, `data/printed_parts.json`, `data/right_checks.json`, `data/shelf_boards_check.json`,
`renders/`: `assembly_{left,right}_{iso,side}.png` (right = R1m), `cartridge_exploded.png`, `section_seal.png` (through the O-ring face seal, L-channel, dowel, captive thumb screw), `left_pressed_on_box4_{iso,side,top}.png`, `left_pressed_on_shelf_{T2,T5}.png` (module + shelf boards), `bag_pose_{iso,front}.png` (both cups on one flat bag film, right = R1m), `candidates_{left,right}.png`.

## Reach regression and peel numbers (steps 3b and 4)
Both use a NEW scratch URDF `/home/farhan/.cache_medicine_scratch/medicine_v7_bagcups_r1m.urdf` (v7 tool + stock gripper + the two final modules from `urdf/bag_cup_module.urdf.xacro`: L1 + R1m real CAD; `xacro` + `check_urdf` OK, `ROS_DOMAIN_ID=185 ROS_LOCALHOST_ONLY=1`, TCP frames equal to the CAD numbers). No existing scratch file or committed result was overwritten.

### 3b: shelf-pick regression with the cups on BOTH arms (`tools/v7_reach_check_bagcups.py`, results `tests/results/v7_reach_check_bagcups.{json,md}`, control run `v7_reach_check_bagcups_control.json`)
The module links (cup bellows + module + lip pieces, convex hulls of the CAD) are counted as tool geometry of each arm in the collision model (`robot_kin.Robot.groups` patched in that process only); same sequences, same rules (arm / cabinet / stock / stand >= 15 mm, tool vs neighbours >= 3 mm, tool-tool >= 10 mm), same RRT transit fallback as the committed v7 run.
| | committed v7 | control (same code today, no modules) | **with both modules** |
|---|---|---|---|
| T2 left sequence, d window | 0.34 .. 0.40 (feasible at 0.34 / 0.36 / 0.38 / 0.40, no at 0.30 / 0.32 / >= 0.42) | same | **same: 0.34 .. 0.40**; margin at 0.34 / 0.36 / 0.38 / 0.40 = 1.1 / 21.2 / 30.4 / 19.8 deg (committed 0.1 / 21.2 / 24.2 / 27.0, control 31.1 / 21.2 / 29.9 / 26.7: the 0.34 edge and the lateral choice jump with the stochastic search, not with the module); tool-neighbour 6.1 mm (committed 6.0) |
| T3 / T4 / T5 / T6 / T7 / T8 / E1 pass | all yes | all yes | **all yes** |
| min joint margin deg T3 / T4 / T5 / T6 / T7 / T8 / E1 | 4.65 / 4.65 / 11.05 / 13.33 / 13.46 / 13.33 / 4.65 | identical | **identical** |
| tool-neighbours left mm (rule >= 3) T3 / T4 / T5 / T6 / T7 / T8 / E1 | 5.53 / 4.03 / 6.03 / 5.53 / 6.03 / 4.03 / 5.55 | 5.54 / 4.04 / 6.04 / 5.54 / 6.04 / 4.04 / 5.92 | **5.52 / 4.02 / 6.02 / 5.52 / 6.02 / 4.02 / 5.52** |
| tool-neighbours right mm | 44.6 on all | 44.6 | **44.6 on all** |
| tightest rule | left.tool_neighbours (T4, T8: 4.0 mm = slack 1.0) | same | **same** |
**No target got worse or fails.** The only clearance numbers that move are minima over transit paths (they change with the stochastic RRT fallback, e.g. `right.tool_cabinet` 39.7 -> 91.2 mm is a different transit) and `*.tool_tool` / `right.arm_arm` (module links are now tool geometry; right.tool_tool 252 -> 98 mm, left 360 -> 294 mm, right.arm_arm 89 -> 55 mm on T3 / T4 / E1; all far above the 10 / 15 mm rules). The modules do not touch the tool-neighbour rule because they hang on the sides away from the pads (left: -x_P, right: -y), 27 mm from the cartons and >= 79 mm from the shelf boards (shelf check above). Planned wrist angles (tool only, as committed) are unchanged (q5 -52 .. +42 deg; the module wrist clearance of the module folder allows the full +-94 deg).

### 4: peel pouch re-run with the final geometry (`tools/bag_peel_reach2.py`, results `tests/results/bag_peel_reach_r1m.{md,json}` + renders `bag_peel_reach_r1m_renders/`)
The per-arm kinematic maps of the first run are re-used (the cup TCPs did not change: L1 xyz (-77.2, 0, 92) and R1m (0, -92.2, 110) mm compressed; the maps hold IK + joint gates only); the pair search / collision gates were re-run with the real R1m module (the first run mirrored the R1 meshes) and the final left module.
| best combination a_normal_along_rail / L_on_+n_face / R1m (strict gates, straight retract) | first run (R1 mirrored, old left module) | **final geometry** |
|---|---|---|
| collision-ok pouch positions (even h) | 1696 / 1964 | **1699 / 1964** |
| comfort class (margin, q5 >= 20 deg, clearance >= 30 mm) | 1169 | **1190** |
| loose / tilt_up / tilt_dn | 1694/1972 / 1408/1640 / 1580/1696 | **1681/1972 / 1410/1642 / 1597/1699** |
| region (m in front of the AMR front / lateral / height) | x 0.012 .. 0.462, y -0.322 .. +0.328, z 0.474 .. 1.874 | **same** |
| largest solid box | 840 cells: x 0.212 .. 0.462, y -0.322 .. 0.328, z 0.974 .. 1.874 | **1056 cells: x 0.112 .. 0.462, y -0.272 .. 0.278, z 0.874 .. 1.874** |
| c1_tilt45_rises_to_-y / L_on_+n_face / R1m, straight strict | 1423 / 1742 | **1429 / 1742** |
| best (comfort) pose | pouch contact (0.262 m in front of the AMR, y -0.022, z 1.374), lift 0, sliders 0 / 0, joint margin 46.1 / 47.3 deg, clearances unchanged | **identical pose and clearances** |
(The R1 alternative with its own module link was not re-run; first-run numbers for it: 1332 / 1948.)

**Wrist torque J4..J6 (static, 27 N pull along the cup axis at the uncompressed lip + gravity of tool + module (net mass, CAD CoG); gearbox limits ASSUMED size 80: rated 2.0, max 2.5 N m)**
* Best (comfort) pose: tau J4 / J5 / J6 at 27 N = **left (-3.13, -1.78, 0.0), right (+3.50, -1.35, 0.0) N m** (gravity alone <= 0.05 N m: the pull dominates); unit torque 0.115 / 0.131 N m per N, pull line 120 / 133 mm from the J4 axis. **F_max (|tau| <= 2.0 N m on every step of the 0..120 mm retract): left 17.2 N, right 15.5 N (binding J4); at 2.5 N m: left 21.5 N, right 19.3 N.** 27 N is NOT reachable at this pose.
* Over the collision-checked region (1699 positions), F_max rated per arm: left median 15.8 N (min 11.5, max 34.0), right median 12.7 N (min 3.4, max 26.4); J4 binds in ~2/3 of the positions, J5 in ~1/3, J6 never; no position allows 27 N on both arms with the first-run entry choice.
* **Low-torque ranking** (entry / roll / IK branch chosen by the smallest wrist torque per N, collision re-checked: 1559 of 1964 positions stay ok): both arms median 14.6 N, **5 % of the positions allow 27 N at <= 2.0 N m on both arms** (72 positions: x 0.162 .. 0.412 m in front of the AMR, y -0.12 .. +0.13 m, any height 0.47 .. 1.87 m); >= 20 N: 95 positions; >= 15 N: 689 positions.
* **Best low-torque pose**: pouch contact point 0.162 m in front of the AMR front face, y +0.078, z 0.574 m; lift -0.60, sliders left -0.00 / right +0.15, both cup rolls 180 deg, q_press left (-13, 88, 79, 0, 12.6, -103) deg, right (12, 84, 84, 0, 12.6, 12) deg (min |q5| 11 deg, joint margin >= 51 deg); collision-checked ok (all rules pass; smallest: tool-arm / tool-tool 38 mm vs 15 / 10, R stand 47 mm vs 15, pouch-tool 16 mm vs 5). Pull line only 36 / 40 mm from the J4 axis (unit torque 0.038 / 0.040 N m per N): tau at 27 N = left (-0.97, -1.02, 0), right (+1.07, -1.02, 0) N m; **F_max rated left 52.6 N, right 50.3 N (binding J5 / J4); at 2.5 N m: 65.6 / 62.8 N.** It is a low pose very close to the AMR (the lift at its lowest, one slider 0.15 m inward): a compromise against the comfort pose; with the distal arm links added (URDF inertials) the numbers change by < 1.5 N (F_rated with links, comfort pose: left 18.3 N, right 14.6 N).
* Reading: with the assumed size-80 gearboxes (2.0 N m) the pull force the wrist can hold is ~15 N at the comfortable poses, i.e. about half of the 27 N the cup can lift; the real peel force (assumed 10 N) fits everywhere in the region (10 N: 91 % of the low-torque positions, 73 % with the first-run entries). To use the cup's 27 N, either use the low-torque region (pull line through J4 / J5) or confirm the gearbox ratings (J4..J6 limits are ASSUMED from the igus size-80 product page).
