# carton_sim: MuJoCo 4.0 deformable carton push prototype

Standalone (no ROS, not a colcon package). Question: can MuJoCo 4.0 flex shells with 2D elasto-plasticity model a
semi-rigid carton well enough to justify a MuJoCo sim backend for the ReBeL cutting cell?

## Setup
MuJoCo 4.0.x needs Python >= 3.11 (system python is 3.10 / ROS Humble), so use the venv on the external drive:

    export UV_CACHE_DIR="/media/farhan/My Passport/igus_nvidia/uv_cache"
    uv venv --python /home/farhan/.local/bin/python3.12 "/media/farhan/My Passport/igus_nvidia/venvs/mujoco4"
    uv pip install --python "/media/farhan/My Passport/igus_nvidia/venvs/mujoco4/bin/python" -r requirements.txt

## Run
    PY="/media/farhan/My Passport/igus_nvidia/venvs/mujoco4/bin/python"
    MUJOCO_GL=egl nice -n 19 $PY push_test.py [--model panels|shell] [--untaped] [--video] [--scenarios side top weight] [--dent-sweep 4 6 8 10 12 15]
    nice -n 19 $PY -m pytest -p no:anyio -p no:cacheprovider test
Outputs go to `/media/farhan/My Passport/igus_nvidia/carton_sim_runs/<timestamp>/` (CSV per scenario, force-vs-displacement
PNG, summary JSON, config used, optional mp4).

Full result set (4 background groups, ~15 min): `./run_all.sh OUTDIR`; headline numbers: `python summarize.py OUTDIR [OTHER_OUTDIR]` (two dirs = side-by-side with % change).

## Files
- `config/carton.yaml`: every geometry/material/solver/probe/push/weight parameter (`model: panels|shell`, `taped: true|false`).
- `carton_model.py`: mesh + XML generator, model loader (iteration 7: `apply_box_size`, optional `placement` for a carton at a world pose on a finite table). `push_test.py`: experiment. `test/test_carton_sim.py`: pytest.
- Round 6 (the newer LEHF20 / 443 setup, `r6_lehf20_443`, default): section "Default episode setup (round 6)"; `fit_wrist_camera.py`, `fit_head_camera.py`, `kin_lift_r6.py`, `run_r6.sh`, `summarize_r6.py`, `arm_assets/extract_tool_c_lehf20.py`. Iteration 8 (tool C, lid height, image evidence): last section. Iteration 7 (arm + replay): `arm_model.py`, `replay_episode.py`, `arm_assets/` (rig arm JSON + meshes + extraction scripts), `test/test_arm_model.py`, `test/data/`.

## Carton box: source
Size is the box of the recorded flap-opening dataset: `tools/lid_open_friend/scripts/lid_open/episodes_real/real_000*/meta.json`,
key `source_box_size` (rig `real_v3`): length 0.390, width 0.278, height 0.2966, wall 0.006, lid/flap 0.005, flap gap 0.006 m.
Perception measured ~0.393 x 0.276 x 0.2945 m on those episodes (comment in the YAML). The side push goes into the centre of a
390 mm face. A flex has a single `thickness`, so the whole shell uses the 6 mm wall value; the 5 mm top flaps and the 6 mm flap
gap are not modelled (the top is a closed, welded surface).

## Material: equivalent isotropic shell (iteration 5)
The real box is DOUBLE-WALL corrugated board, ~6 mm thick (operator measurement); the flaps are the same board.
Bending stiffness from the SCAN-P 65:91 round-robin table (four-point method, several labs; double wall MD 19.9, CD 14.8 N*m,
geometric mean 17.2 N*m; same table for reference: single-wall C 10.2/4.12, A 17.9/8.17 N*m;
https://kemesta.fi/wp-content/uploads/2024/04/corrugated_fibreboards_and_boards__bending_stiffness__four-point_method_p_65-91.pdf).
Isotropic shell at t = 6 mm, nu = 0.3: E = 12 (1-nu^2) D / t^3 = 12*0.91*17.2/0.006^3 = 0.87 GPa (`young 8.7e8`). MD/CD = 1.34, so an isotropic
shell is a fair approximation (single-wall C was 2.5). The in-plane check E*t ~ 5.2 MN/m is the coordinator's ESTIMATE for 3 liners + 2 mediums, not a
measured value. Walls, bottom and flaps all use thickness 0.006 and the same E (iteration 4 had 5 mm flaps, 42% softer in bending, no basis).
Flap collision radius = half the thickness = 3 mm, same as the walls (the flaps are separate flexes only because flex-flex collision needs it).
History: iteration 1 E = 2 GPa (brief), iterations 2-4 E = 0.43 GPa (single-wall C-flute, Nordstrand D11/D22 14/5.4 N*m).

## Models (`model:` in the YAML)
- `shell`: one closed triangulated shell (shared vertices), `flexcomp type="direct" dim="2"`. Bending is continuous across the
  box edges (the edges are as stiff as the panels). No flaps, no flap gap (the top is closed). This is the iteration-1 model.
- `panels` (default): 4 walls, bottom, 2 major flaps (390 mm, on the 390 mm walls) and 2 minor flaps (278 mm), flap gap 6 mm
  at the top centre seam. Three flexes (walls+bottom 6 mm, major flaps 5 mm, minor flaps 5 mm; see "Flap collisions" below); the panels
  inside a flex have separate vertices at the folds, so no bending hinge is shared across a fold. MuJoCo 4.0 mechanism for the folds:
  * translation: a `<connect>` equality between the two coincident vertex bodies (`carton_<i>`) on every fold, added through
    the `MjSpec` API after parsing; the vertex bodies only have slide joints, so this locks the relative position and
    leaves rotation free (an ideal hinge). Redundant connects at box corners are skipped (union-find). The constraint
    must be stiff (`solimp 0.9999 0.9999`): with 0.95/0.99 the folds were compliant and the wall centre stiffness was
    4.8 instead of ~11 N/mm (the soft constraint's stiffness scales with the vertex mass, not with the shell).
  * crease rotational stiffness: a flex has no per-edge bending stiffness setting, so one spatial spring tendon joins the
    vertices one row in on both sides of each fold (sites added to the generated vertex bodies via `MjSpec`). For a 90
    degree fold the pair stiffness is k = k_rot * h * l^2 / (sA*sB)^2 (h = fold spacing, sA,sB = distances of the
    vertices from the fold, l = their separation). `crease_rot_stiffness` = 20 N*m/rad per m (= Nordstrand's
    20 (N/mm)/mm crease value, N*mm/rad per mm of fold). Pair stiffness (iteration 4): k = k_rot * h / (dl/dtheta)^2 with l(theta) the tendon length under a flap rotation about its crease axis. Not modelled: Nordstrand's flap-fold eccentricity moment (0.6 N*mm/mm); flap creases are elasto-plastic (see below), the wall-side creases are linear springs.
  * taped (default): translation connects between the two facing edge rows of the major flaps across the 6 mm gap, so the
    top is closed and held shut. `taped: false` (`--untaped`) omits them: the flaps are free to swing, held up only by the (plastic) crease
    springs (flap-opening dataset case).
- Sources for the 4.0 flex API: changelog 4.0.0 (Deformables), XML reference flexcomp/elasticity, `model/plastic/foil.xml`.


## Flap collisions (iterations 3-5)
Real closing order: the minor flaps (278 mm sides) fold in first and lie flat; the major flaps (390 mm sides) fold down on top of
them and meet at the 6 mm seam.
- Mechanism: three flexes (with the iteration-6 crush layer a fourth coincident wall flex `cpl`; `carton` = walls+bottom, `fmaj`, `fmin` = flaps; all 6 mm board since iteration 5). Flex-vs-flex collision between different flexes
  works in 4.0 and is filtered by the flex `contype`/`conaffinity` bits (world geoms bit 8, walls 1, major flaps 2, minor flaps 4); in
  iteration 4 EVERYTHING collides (flap<->flap, flap<->wall/bottom, all<->world). `<contact><exclude>` is not honoured for flex
  collision in 4.0 (tested), so the fake-contact problem at the fold is solved geometrically instead:
- Crease geometry (iteration 4): the flap root row (the hinge) is connected to the wall top vertex row with a constant offset of
  `off` outward AND `off` upward, off = wall skin (3 mm) + flap skin (3 mm) + `crease_offset_clearance` (1 mm) = 7 mm, i.e. the crease sits
  at the outer top corner of the board. The offset is kept by the `connect` constraint (vertex bodies do not rotate, so it is a fixed world offset). The
  skins therefore never overlap at the fold for any fold angle: closed flat on top (7 mm above the wall top), vertical, and
  hanging down outside against the wall (resting 6 mm = the two skins from the wall plane). The major flaps' roots are another
  stack height (flap thickness + 0.5 mm) higher, so they rest on the minor flaps without a ramp or slot (iteration 3's ramp/slot is gone).
  Flaps span from the root, so they are 7 mm longer than W/2; stack height 6.5 mm.
- Crease law (explicit, per metre of crease): `crease_rot_stiffness` = 20 N*m/rad per m (elastic, every crease; Nordstrand's single-wall
  box FE value, not re-derived for double wall) and, for the FLAP creases only, `crease_yield_moment` = 1.5 N*m per m (plastic plateau; iteration 6,
  advisor estimate "a closed-box crease carries a few N*m/m", low end because the dataset boxes are opened repeatedly). One spring
  tendon per vertex pair (a1 -> b1) with stiffness from the tendon-length sensitivity to a rotation about the crease axis; 4.0 tendon
  `springyield` makes it ideal elasto-plastic (above the yield the reference length shifts, so the flap keeps the angle it is left at;
  yield angle = yield moment / stiffness = 4.3 deg). The plateau is 0.585 N*m on a 390 mm flap, far above the flap's own weight torque (~0.035 N*m), so a
  released flap no longer flops: it stays at the angle it was pulled to. The tendon is a LENGTH spring, so the moment is exact at the closed angle and grows
  with the lever arm when the flap is far open (the opening force rises again past ~180 deg, see results). `crease_yield_moment: null` gives an elastic crease
  (mirror equilibrium past vertical: the flap would stick out). The wall-side creases (vertical corners, bottom) stay elastic. The crease is NOT calibrated
  against a real carton (see "calibrate the crease"); iterations 4-5 used 0.0349 / 0.002 N*m/m (nearly limp).
- Penetration checks (`push_test.py`, tests): flap-flap = deepest MuJoCo contact distance between the two flap flexes (contact margin 0, contacts
  exist only while skins overlap); flap-wall/bottom = geometric unsigned vertex-to-triangle distance minus skin radii for ALL flap vertices
  (no exclusions now, since contacts act there too). `rest_report`: contact forces between panels at rest (flap-wall must be ~0).
- Stills/video: `render_demo.py` (stack close-ups, taped top push, untaped flaps opening fully and hanging).

## Common settings
Integrator `discrete` + Newton (the only integrator with flex elasticity in 4.0), dt 4 ms, mesh spacing 30 mm. The solref/solimp
of every geom touching the flex must equal the flex's (solmix mixes them), the probe is 5 kg (contact stiffness scales
with effective mass). Probe/cap: round tip radius 10 mm (20 mm diameter). Force = sum of probe contact normal forces.

## Plastic dent and local crush (iteration 6; literature / advisor estimates, NOT measured)
Targets (no force sensor yet, so published numbers + advisor estimates): flat crush strength of corrugated board 150-330 kPa; advisor Fable: under a 20 mm round tip
(contact patch ~63 mm^2 at 1 mm indentation) the flutes crush from ~15-30 N, so a lasting dent (residual > 0.5 mm, same definition as the dent sweep) appears at
~20 N; a 10 kg dead load on the 20 mm cap (312 kPa) leaves ~3-4 mm, a small residual at 1-2 kg. Advisor Astra (iteration 5): a shell bend-yield is not a flute-crush
mechanism; crush is a through-thickness compaction with a force plateau.
- Shell plasticity alone (tried): the flex yield is ideal (no hardening). `yield bend` 0.0002 gives the 20 N onset but the 10 kg weight residual is 6.7 mm
  (plate collapse, loaded centre drop 12 mm); 0.0003 gives onset 26 N and 6.8 mm; 0.0008 onset 54 N. One number cannot give both.
- Mechanism used (`crush:` block in the YAML, panels model only): the wall board is two coincident parallel shells whose vertices are locked together
  (a `connect` per vertex, `tie_solref` as direct stiffness/damping). Layer A is elastic ((1-`fraction`) E, no yield), layer B is plastic (`fraction` E,
  bend yield strain `yield`). B yields (the crush) while A keeps carrying load: bilinear/kinematic hardening, which the 4.0 flex plasticity lacks. After
  unloading A and B are in force balance, the dent that remains is about `fraction` of B's plastic strain. Flaps are untouched (same `yield` as before).
  The mass is split evenly between the two layers. This is a global hardening law of the wall bending, not a through-thickness crush: the crush is local only
  because only the strongly curved elements under the tip yield. Fitted values: `fraction` 0.9, `yield` [0.01, 0.00014] (a lower yield strain than before
  because the ties make the model softer than iteration 5 without compensation).
- Tie compliance: a vertex tie is a soft constraint, so the two-layer wall was 30% too soft in elastic bending (11.9 vs 17.0 N/mm at 10 mm/s). A stiffer
  tie (`tie_solref` -2e6/-200) reduces this to -15%, and `tie_compensation` 1.2 (x E on both layers, documented numerical correction) restores it (-12% vs iteration 5).
- Sensitivity of the weight residual to `fraction` (yield 0.0002, same side-wall settings, earlier tie): 0.5 -> 1.0 mm, 0.8 -> 2.4 mm, 0.9 -> 3.8 mm, 1.0 (pure
  plastic) -> 6.7 mm, i.e. very steep close to 1.
- Known limits: (1) yielding starts at ~7 N under the tip (stress concentration), so the headline "initial slope (0.2-2 mm)" falls 46% (16.5 -> 9.0 N/mm) although the
  purely elastic slope (0.2-0.8 mm) only 12% (16.8 -> 14.8 N/mm); after the onset the side wall is about half as stiff (force at 10 mm wall deflection 184 -> 97 N,
  secant at 24 mm travel 26 -> 13 N/mm). The top face is unchanged (-3%). (2) The 2 kg weight residual is 1.0 mm (the load is at the onset). (3) The run is 3x slower (real-time factor 0.022-0.035).
- `--dent-sweep` runs fresh side pushes to several probe depths and reports the interpolated force at 0.5 mm residual. All of these numbers are estimates until a real push/indent measurement exists; replace them with the sensor-free procedure below.

## Scenarios
- `side`: probe into the centre of a 390 mm face, back wall on a stop block. `top`: probe onto the top face centre (the taped
  flap seam in `panels`). `weight`: box lying on a 390 x 296.6 mm face, the opposite 390 mm face up, a 20 mm round-ended cap in
  its centre, dead loads 0.5/1/2/5/10 kg ramped on (0.5 s) and settled (1 s); then the load is removed and the residual measured;
  the same carton goes through all loads in order (cumulative plasticity). Depth is the centre drop relative to
  straightedges laid across the panel edges (along the 390 mm length, and across the short span); also the centre drop relative to the
  unloaded centre. Output `weight.csv`.
- `flap_open` (untaped): a quasi-static pull at the free-edge centre of one major flap, always perpendicular to the flap (tangential force from a
  PD law (kp 20 N/rad, kd 4 N*s/rad since iteration 6; the old kp 2 lagged the ramp with the stiff crease) following a 30 deg/s angle ramp to 262 deg, force clamped >= 0, stopped short of the wall), logging edge force and crease moment vs
  fold angle (CSV per flap + `flap_open.png`, summary JSON); then the other major flap is opened and the same pull on a minor flap.
  Crease (resisting) moment = applied moment (force x distance root-edge) + gravity moment of the flap in the opening direction. The peak
  includes the start-up acceleration of the ramp, so also read the mean.
- `flap` (tests only): lift the free edge of a major flap with a force.

### Taped box: cutting the tape
The tape is a translation `connect` between the facing edge rows of the two major flaps; it has no tape material, no peel/tear law. "Cut" =
`taped: false` (the connects are not created). The force needed to break the seam connects is therefore not a physical number and is not
reported; only the untaped opening force (`flap_open`) is meaningful. A tape model (strip with an adhesive/tear law) would be needed for that.

### How to calibrate the crease with no sensor
`crease_calibration.py` (`fit_crease`). Flap depth L = 0.139 m (major), crease length B = 0.39 m. (1) Box upright, a long flap held vertical (90 deg
open); hang small known masses from the centre of the free edge; release; read the angle phi from vertical it settles at, for 2-3 masses.
Moment M = (m g L + m_flap g L/2) sin(phi); the stiffness is the slope M/phi of the smallest loads divided by B, the plateau is the moment where
the secant stiffness has fallen to half (or the largest moment if it never did, then only a lower bound). Caveat: gravity (destabilising, ~sin phi)
competes with the crease (restoring, ~phi), so a nonzero settle angle exists only if m g L + m_flap g L/2 > k: this variant works for
worn/softened creases (5-20 g masses); for a fresh stiff crease use the "horizontal" variant in the script (flap held horizontal, read the droop
below horizontal, M = (...) cos(delta), ~1 kg for 20 N*m/rad/m). (2) Repeat after opening/closing the flap three times (creases soften after the
first openings) and use the worn values for the flap-opening runs. Put the results in `crease_rot_stiffness` and `crease_yield_moment`.

### Stiffness definitions (summaries and results)
Wall deflection = max inward displacement of the vertices within 50 mm of the probe axis (relative to the opposite face); probe travel = tip movement after
first contact (larger: contact penetration and carton shift). Reported: initial slope (loading branch, wall deflection 0.2-2 mm), secant (force / wall
deflection at end of load) and the 30-100% fit (kept for backward comparison), plus forces at 10 and 20 mm wall deflection (nan = not reached).


## Results (iteration 5, superseded by iteration 6 below for dent, weight residual and flap opening: double-wall board E = 0.87 GPa, 6 mm walls and flaps, MuJoCo 4.0.0 and 4.0.1)
Run folders: `/media/farhan/My Passport/igus_nvidia/carton_sim_runs/iter5` (4.0.0) and `.../iter5_mj401` (4.0.1); full side-by-side:
`.../headline_compare.md`. Settings: panels model, mesh 30 mm, dt 4 ms, 10 mm/s, 20 mm diameter round tip, taped unless noted, crease 20 N*m/rad/m with
0.002 N*m/m plateau (flaps). Wall deflection = max inward displacement near the tip; probe travel is larger.

| scenario | initial slope (<2 mm) | secant (F / defl at end) | 30-100% fit | force at 10 mm wall defl | force / wall defl / probe travel at end of load | residual dent |
| --- | --- | --- | --- | --- | --- | --- |
| side (24 mm travel) | 16.5 N/mm | 26.2 N/mm | 24.8 N/mm | 184 N | 365 N / 13.9 mm / 22.5 mm | 4.0 mm |
| top, taped | 13.0 | 14.5 | 14.2 | 156 N | 219 N / 15.1 mm / 18.8 mm | 3.2 mm |
| top, untaped | 13.0 | 11.3 | 10.8 | 149 N | 176 N / 15.6 mm / 19.2 mm | 3.5 mm |

Force at 20 mm wall deflection is not reached: pushing the side wall harder (35 mm travel, ~530 N) makes the tip pierce the 6 mm shell skin (flagged
`probe_tunnelled_through_wall`), so the loading curve ends at ~14-16 mm wall deflection. Real-time factor 0.10-0.13 (4 parallel jobs, 30 mm mesh).

Mesh convergence (side push, 30 mm/s, 24 mm travel; `sweeps.py conv`): 

| spacing | dof | initial | secant | real-time factor |
| --- | --- | --- | --- | --- |
| 30 mm (default) | 3148 | 17.3 | 22.5 | 0.15 (0.12 alone) |
| 20 mm | 6346 | 16.7 (-3.4%) | 21.6 (-3.9%) | 0.037 |
| 15 mm | 10918 | 15.8 (-8.7%) | 21.1 (-6.3%) | 0.013 |

The 30 -> 20 mm drop is below 15%, so 30 mm stays the default (20 mm costs 4x in real time, 15 mm 11x).

Fold-constraint sensitivity (side push, same protocol; `fold_solimp`, the connect equality impedance): the connects must be stiff, because the soft constraint
stiffness scales with the vertex mass, not with the shell, and a soft connect adds fold compliance (an apparent hinge), not bending stiffness.

| fold setting | initial | secant |
| --- | --- | --- |
| solimp 0.95 0.99 0.001 (softer) | 4.3 | 5.9 |
| solimp 0.99 0.999 0.001 (softer) | 7.3 | 17.7 |
| solimp 0.9999 0.9999 0.001, solref 0.008 (DEFAULT, dt 4 ms) | 17.3 | 22.5 |
| same impedance, solref 0.004, dt 2 ms (stiffer) | 19.8 (+15%) | 24.6 (+9%) |

The default is on the plateau: doubling the constraint rate moves the secant stiffness by +9% (initial +15%), whereas the softer settings are far off. The
connect only locks translation (no rotation constraint), so extra stiffness there is fold-gap closure, not added bending restraint. The residual +9% is
the remaining fold compliance; the true panel value is probably ~10% above the default.

Dent: residual vs probe travel and peak force (side, fresh carton per depth, `.../dent`): 
travel 2-6 mm: 0.00 mm (15-69 N); 7: 0.04 (84 N); 8: 0.17 (99 N); 9: 0.36 (114 N); 10: 0.57 (128 N); 12: 1.06 (158 N); 15: 2.06 mm (207 N). The force where the
residual first exceeds 0.5 mm is 123 N (iteration 4, E = 0.43 GPa: 63 N). The yield strains were NOT re-tuned; the onset is uncalibrated and the two
independent estimates (see "Plastic dent") put real crush onset at ~15-30 N.

Weight test (taped, lying on its side, 20 mm round cap; depth vs straightedge along 390 mm / across, then residual after removing the load):
0.5 kg 0.28/0.24 mm; 1 kg 0.55/0.48; 2 kg 1.08/0.97; 5 kg 2.63/2.39; 10 kg 4.85/4.34 mm; residual 0.01 mm at every load. The advisor estimate for the
10 kg residual is 3-4 mm (crush); this model's 0.01 mm shows the model has no crush mechanism (all deformation here is elastic).

Penetration (20 mm class pushes): flap-flap deepest contact overlap -0.20 mm (side), -0.87 mm (top taped), -1.00 mm (top untaped); flap-wall/bottom clearance
-0.02 / -0.87 / -0.92 mm. At rest: 18 flap-wall contacts with max force 0.028 N, flap-flap 8 contacts summing 0.44 N, drift 7e-6 mm per 0.5 s. Settled stack gap 6.6 mm.

Flap opening force (`flap_open`, untaped, 30 deg/s, 0.4 s moving average; `.../flap_open/flap_open.png` and CSVs): major flap peak edge force 0.33 N (at ~10-18 deg), mean 0.08 N, minor
flap (after both major flaps are open) peak 0.23-0.26 N; both reach 264-266 deg (hanging on the wall; the pull stops at 262 deg). Beyond 100 deg gravity does the opening
(force 0), and a small force (~0.07 N) is needed again around 245 deg because the length-type crease spring pulls the flap back toward its mirror equilibrium. Crease (resisting)
moment peaks at 0.030 N*m (major) / 0.023 N*m (minor), mostly the flap weight torque, not the 0.0008 N*m plastic plateau. These forces are small because the default crease is nearly limp (a
choice made to get the hang-on-wall behaviour, uncalibrated); with a stiffer plateau the same scenario gives proportionally larger forces.

Defaults in N*m per metre of crease: elastic stiffness 20 N*m/rad/m (all creases), plastic plateau 1.5 N*m/m (flap creases, iteration 6).

## MuJoCo versions (4.0.0 -> 4.0.1)
The venv was upgraded to `mujoco==4.0.1` (released 2026-11-11; `requirements.txt` pins it; a 4.0.0 venv is kept at `.../venvs/mujoco4_0_0` for reference). 4.0.1 changelog:
fix of a sparse Cholesky bug from 4.0.0 (rows with different descendants merged into one supernode: wrong Hessian factor for the Newton solver with a sparse constraint Jacobian,
issue #3767) - relevant to our Newton + many-connect model, in principle; `mjs_getInStringVec`, the Windows studio wheel (`mujoco-studio-wasm`), plugin loading that skips an
unloadable library with a warning, and cylinder-edge multicontact fixes (#3748, #3752) - not relevant here. Result: the full iteration-5 set (side, top taped/untaped, weight, dent sweep,
flap_open, mesh convergence, solimp sensitivity, flap demo) is bit-identical between 4.0.0 and 4.0.1 (every stiffness, force, residual, weight depth, penetration margin and
the flap-opening forces; 22/22 tests pass on both); only wall-clock/real-time factor differs, and that is machine load (the two sets ran with different background load; sequential
single-job runs give the same speed on both, 0.1405). The MuJoCo log of both runs contains no warnings (no ill-conditioning, no singular-inertia messages). No model change was needed.

## Results (iteration 6: crush layer + 1.5 N*m/m flap crease, MuJoCo 4.0.1; literature / advisor estimates, not measured)
Run folder `.../carton_sim_runs/iter6` (full compare with a target column: `iter6/headline_compare.md`; `HEADLINE_ONLY=1 ./run_all.sh OUTDIR` reproduces it, 4 jobs, ~20 min).

| quantity | iter5 | iter6 | target |
| --- | --- | --- | --- |
| dent onset (residual > 0.5 mm, side, 20 mm tip) | 123 N | 19.2 N | ~20 N (15-30) |
| weight residual 10 / 5 / 2 / 1 kg | 0.01 mm each | 3.35 / 2.94 / 1.00 / 0.15 mm | 3-4 mm at 10 kg, small at 1-2 kg |
| side elastic slope (0.2-0.8 mm wall defl) | 16.8 N/mm | 14.8 N/mm | within ~15% |
| side initial slope (0.2-2 mm), secant | 16.5, 26.2 N/mm | 9.0, 12.8 N/mm | (see known limits) |
| flap_open major, closed start (0-40 deg) / peak | 0.08-0.33 N | 3.7 N (max 4.6) / 5.6 N at 231 deg | ~4 N + weight |
| flap_open minor, closed start / peak | 0.23 N | 2.5 N (max 3.1) / 3.8 N at 259 deg | ~3 N |
| flap final angle (pull stopped at 262 deg) | 266 / 264 deg | 259.6 / 259.6 deg, stays where left | ~270 deg, not stuck |
| flap-flap overlap in flap_open | -0.04 mm | -1.8 mm (at 255+ deg only; -0.5 mm up to 200 deg) | > -1 mm |

The opening force past 180 deg rises again (3.7-5.6 N): the length-type crease spring grows its moment with the lever arm, so the peak is not at the closed start. Closed flaps
do not spring open (start angle -0.2 deg, rest contact forces 0 N). The -1.8 mm flap-flap overlap comes from the pull itself pressing the hanging major flap onto the edge of the minor flap
near the wall; it exceeds the old -1 mm limit there. The test `test_flap_open_force_band_and_flap_reaches_open` checks 2.5-7.5 N peak, > 180 deg and the -1 mm limit up to 200 deg; `test_dent_onset_force_in_band` checks the 15-30 N onset.
The old `open_flaps` hang-against-the-wall test was removed: with a plastic crease a released flap stays at the angle it was left at instead of flopping to 270 deg.

## Sources of the iteration-6 numbers (all estimates, none measured on this carton)
- Flat crush strength 150-330 kPa and the 15-30 N / 20 N / 3-4 mm crush targets: advisor Fable estimate from flat-crush data (patch ~63 mm^2 at 1 mm indentation).
- Crease stiffness 20 N*m/rad per m: Nordstrand's box FE model. Crease yield moment 1.5 N*m/m: advisor estimate ("a few N*m/m", low end for repeatedly opened boxes).
- Board bending stiffness: SCAN-P 65:91 table (see Material). The fitted `crush.fraction`, `crush.yield`, `tie_compensation` are tuning knobs, not material data.
- Replacement path: measure with a force gauge / hanging masses and re-run the sensor-free procedure above ("How to calibrate the crease with no sensor"); for the dent, a push to several depths gives the onset and the residual-vs-force curve to fit `crush.yield` and `crush.fraction` (`--dent-sweep`, then the weight test).


## Default episode setup (round 6): the NEWER real setup `r6_lehf20_443` (LEHF20K2-48 closed, box 443 x 306 x 343, 11-16 / 11-18 episodes)
`replay_episode.py` now defaults (CLI) to `r6_lehf20_443` of `config/episode_setups.yaml`; `--setup r5_lehf10` replays the 10-26 episodes exactly as before, `--setup legacy` is unchanged, python `run_replay(setup=None)` stays legacy. `config/carton.yaml` defaults are unchanged
(one additive block: `arm.toolc20`, the settings of the new tool; nothing existing was changed). Precedence: carton.yaml < setup < explicit `--hold` / `--set` / `--box-pose`.
```
MUJOCO_GL=egl nice -n 19 python replay_episode.py --episode /home/farhan/lid_open/scripts/lid_open/episodes_3cams_fast_443/real_0000 --outdir runs/x --compare-video
./run_r6.sh OUTDIR "label=<episode dir> ..."            # <= 4 workers, nice 19, compare video each
python summarize_r6.py DIR                                 # markdown table of the summary.json files
```
Setup schema (new keys, all optional; r5 / legacy use none of them): `box_pose: meta` (the episode's own camera-measured pose) | `[x, y, yaw]`; `box_size: {length, width, height}` (null = meta.json); `start_open: round_history` (see below) | dict | null (legacy: the episode must start closed);
`target_flap: meta | LidFront`; `head_camera` / `wrist_camera: {size, groups: [{name, until, ...}]}` (fitted cameras, picked by the episode's `created_at`); `overrides` incl. `arm.gripper`, `arm.lift`, `scene.lid_top_z`, `scene.boards` (list of white plates `{a, b, height, thickness}`, visual + collision with the arm only).
The summary has `flap_target`, `final_target_deg`, `max_target_deg`, `start_open_effective` / `_source`, `box_size_source`, `head_camera_group`, `wrist_camera_group` (the older `final_front_deg` keys stay).

| value | setting | provenance |
|---|---|---|
| box size | nominal 0.443 x 0.306 x 0.343 m (carton.size = board mid-surface box as before; same double-wall 6 mm board parameters) | MEASURED (meta `source_box_size`); the per-episode measured values (0.431..0.450 x 0.307 x 0.3385) scatter by perception noise, so the nominal size is used |
| flap naming | unchanged: Body frame of `lid_common` (X across the two long flaps, +X toward the robot = LidBack, LidFront on -X, Y = long side = hinge axis, LidRight +Y, LidLeft -Y) = carton_model with the 90 deg Body<-carton rotation: LidFront = fmaj+, LidBack = fmaj-, LidRight = fmin+, LidLeft = fmin- | MEASURED: HANDOVER section 2 (minor flaps = right/left on the short ends, 306 mm wide; major = front/back on the 443 mm sides), same as the 390 x 278 box; the head images agree (the opened flap is the far one for LidFront, the near one for LidBack) |
| box pose | per episode `meta.json box_pose` (head depth camera, yaw 79..99 deg), NOT overridden | MEASURED by the friend's pipeline (head depth camera); consistent with the head images given the refitted head camera (not an independent check: the camera was fitted on these poses) |
| lid top | world 1.078 m = table 0.73 + 0.343 + 0.005 (`scene.lid_top_z`, the planner's lid) | ASSUMED (planner nominal; r5: 1.0316 was touched with the old box) |
| `arm.lift` | -0.103 (= -0.2003 + TOUCH_DZ 0.0973 of `fingertip_jog.py`) | MEASURED-ish: see "Lift verification" |
| tool | `tool_c_lehf20_r6` (see below), closed, 20 N clamp | CAD MEASURED; the clamping force is ASSUMED (SMC catalogue 11-28 N) |
| `scene.carton_hold` | fixture | ASSUMED (as r5; the real box was stationary on a fixed placement, not measured) |
| `arm.collision` / `carton.flap_gap` | all / 0.012 (6 mm clear seam) | as r5 |
| `carton.flap_edge_lift` | NOT used | tested, see results |
| flap start state | `start_open: round_history` | ASSUMED from images: the flaps opened by the earlier episodes of the same round (same box_pose, lower index) are open at 180 deg. meta.json `start_open` is the SIM convention (a LidBack episode lists LidFront open although the real round opens Back first; the head image of fast real_0000 shows the box shut and taped). The one-episode rounds of `episodes_3cams_*` (start_pose `transition`) start with LidBack open and the side flaps closed (head images). |
| white boards | 3 plates on the table (far, left, right of the box), height 1.0 m, 1 cm thick | ESTIMATED: bases back-projected from the head image onto the table plane with the fitted head camera (far board y ~ -1.04 m, left toward (0.47, -0.54), right toward (-0.72, -0.54)); heights guessed; they collide with the ARM only (the carton flaps do not collide with them); a visual aid, not a measurement |

### Tool `tool_c_lehf20_r6` (`arm_assets/extract_tool_c_lehf20.py`, `tool_c_lehf20_r6.json`, meshes `t20_*`)
Frame F of `cad/yahboom_gripper_mount_lehf20` is the SAME frame F as the LEHF10 extraction (holder_knife / knife / cover plate / gemini bracket / holder_flange bounding boxes mapped with the verified round-2 map agree with `tool_c_lehf10.json` to the mm), so x6 = y_F - 1.5, y6 = 115.3 - x_F, z6 = z_F + 131.5 mm is used.
Parts: trimmed `holder_flange_saddle47`, holder_knife, knife, cover plate, Gemini 305 + bracket/cradle, the printed camera mount + cradle + Yahboom board (cradle/board in frame C placed at tilt t by the folder's own `to_F`), SMC LEHF20K2-48 body, jaws 1/2 and the two printed finger v2 (rev 3, `asm20/finger20_*_open0`). No paddle, no cables. The finger STL placed with `common.py` (`T_H_FITTED`) agrees with `asm20/finger20_*` to < 0.001 mm (`v2_check`). Jaws 0..24 mm per side, closed = pads touch (CAD open0 overlaps them by 4.83 mm, as the LEHF10 v2).
**Finger / jaw collision (2026-11-20 fix, `extract_tool_c_lehf20.py --coacd-only`, run in the `venvs/cad` python with CoACD; only the 4 parts finger_0/1, jaw1/2 and their `t20_*_c<k>.stl` + json entries change, the lehf10 / older tools and the other r6 parts are untouched):** the first r6 version used the voxel k-means hulls of `extract_tool_c.pieces()` (8 per finger): sum(hulls)/part volume 1.58 / 1.61 (fingers), 2.15 (jaws), i.e. the prong was ~60 % too fat and the hulls filled the round cradle hole between the closed fingers. Now CoACD (threshold 0.05, <= 16 hulls per finger; 0.03, <= 12 per jaw; seed 0, no preprocessing, vertices clamped to the part bounds): finger_0 16 pieces, sum 1.048 / union 1.046; finger_1 16, 1.085 / 1.054; jaw1 12, 1.039 / 1.040; jaw2 12, 1.136 / 1.107 (union measured on a 0.5 mm voxel grid; the pieces stay within ~1.3-1.7 mm of the CAD surface where they bridge pockets; bounding boxes (tip face, outer faces) equal the CAD to < 0.01 mm). The closed jaws still stop at q = 2.414 mm per side (CAD touch 2.415, finger gap -0.001 mm; visual CAD gap at that q -0.003 mm, no interpenetration); the cradle hole between the closed fingers is open: a ray along the finger axis (link6 +x) through (y 0.8, z 81.8 mm) hits no finger / jaw geom (`test_finger_collision_is_close_to_the_cad_and_leaves_the_cradle_hole_open`). Replays with the new collision: `runs_fingerfix/` (same 5 episodes): the final flap angles are unchanged (182.0 / 182.2 deg LidFront, the other three still not opened), fast_0003 still tunnels (4.8 mm vs 4.6, 76 N), see the table below.
Masses are estimates (flange 80 g, holder 80 g, body 400 g, jaws 33 g, fingers 27.4 g PLA from the README, ...).
**Fingertip cross-check:** the closed finger-end midpoint (centre of the two tip faces) is at (-115.15, 0.80, 81.85) mm in link6; the demos' `finger_offset_link6` (fingertip_jog.py) is (-100.2, 0, 81.0): difference (-14.95, +0.8, +0.85) mm. The y/z agree; the real finger ends **15 mm further along the finger axis** than the planner's tip point (that point matches the LEHF10 tool: -99.66 mm). At the taught `ready` pose this puts the real finger end ~15 mm lower than the planner's point (dz -0.022 vs -0.007 m below the lid plane at lift -0.103).

Comparison with the fatter collision (`runs/` -> `runs_fingerfix/`; wall time is not comparable, the new runs shared the host with the 81-test suite and 4 jobs at once):

| episode | final target deg old -> new | max pen mm old -> new | tunnelled | torque peak old -> new | peak force N | wall s old -> new |
|---|---|---|---|---|---|---|
| 3cams real_0000 | 182.0 -> 182.0 | 1.7 -> 1.6 | no -> no | 0.34 -> 0.33 | 27 -> 26 | 535 -> 1093 |
| 3cams real_0005 | 182.3 -> 182.2 | 1.7 -> 1.6 | no -> no | 0.30 -> 0.30 | 26 -> 26 | 495 -> 1047 |
| fast real_0000 (Back) | -0.1 -> -0.1 | 1.5 -> 1.5 | no -> no | 0.83 -> 0.83 | 23 | 505 -> 981 |
| fast real_0002 (Left) | -0.0 -> -0.0 | 0.9 -> 0.9 | no -> no | 0.33 -> 0.33 | 14 | 458 -> 956 |
| fast real_0003 (Right) | 0.1 -> 1.1 (not opened) | 4.6 -> 4.8 | YES -> YES | 0.58 -> 0.58 | 74 -> 76 | 460 -> 780 |

### Lift verification (`kin_lift_r6.py`, `lift_scan/`)
FK check: the MuJoCo FK reproduces the stored `link6_in_box` of all demo keyframes at lift -0.2003 to 0.001 mm / 0.0001 deg (new box height, so the Body frame and the mount are right). At lift -0.2003 the finger end at `ready` / `insert` is 12 cm BELOW the lid top (inside the box): impossible. Finger-end height above the planner lid plane (3cams front demo, `ready` / `insert` / `twist` / `push1` / `push4`):
-0.2003: -0.119 / -0.117 / -0.072 / -0.008 / -0.106 m; -0.110: -0.029 / -0.027 / +0.018 / +0.082 / -0.016; **-0.103: -0.022 / -0.020 / +0.025 / +0.089 / -0.009**; zero at `ready` needs -0.081. The old tool at its r5 lift -0.11 sat at -0.017 / -0.015 below the lid at `ready` / `insert`, i.e. 1.5-2 cm into the seam region as here. `fingertip_jog.py`: "model lid - real lid = TOUCH_DZ 0.0973" gives -0.2003 + 0.0973 = -0.103. Dynamic check (3cams real_0000, `lift_scan/`): LidFront final 170.4 / 182.0 / 198.8 deg at lift -0.090 / -0.103 / -0.115, no tunnelling, peak force 27-33 N: the opening is not sensitive to the lift in this range. The lift is therefore a fit (+-1 cm), not a measurement.

### Cameras (fitted; approximate)
* **Head** (`fit_head_camera.py`, `head_fit/`): the calibration yaml (94 deg HFOV on 960 x 540) puts the sim box ~1.3x too big in the recorded 640 x 480 images (the recorder centre-crops 1920 x 1080 to 4:3). Pose (6 DOF) + HFOV were refitted per recording day on the cardboard-colour mask outside the arm: HFOV 83.5 deg (11-16, IoU 0.35 -> 0.78) and 85.0 deg (11-18, 0.39 -> 0.70); both cameras are ~0.09 m / 0.26 m / 1.71 m from the origin. Good enough for a visual comparison; sim arm and real arm agree to ~20 px in the 11-18 images (less for the 11-16 first frames).
* **Wrist** (`fit_wrist_camera.py`, `camera_fit/`): the REAL wrist stream is the Yahboom camera on the gripper top; the tilt is not recorded. The finger silhouette (CAD, closed) was fitted to the dark pixels shared by >= 90 % of the sampled frames. **The real image shows the tilt changed between the days**: fingertip top edge at row ~175 (11-16 episodes, group A) vs ~260 (11-18, group B). The silhouette alone cannot separate tilt, HFOV and the optical-centre offset: IoU is flat (0.64-0.72 mean over both groups) for HFOV 40..100 deg with a compensating tilt (B 20 -> 29 deg, A 24 -> 38 deg, `camera_fit/joint_hfov_scan.json`). Free fit: A tilt 35.7 deg (z0 at the bound), B 25 deg, IoU 0.79 / 0.70. The finger-plate scale (the notch lens is ~140 px wide, ~11 px/mm at the tip plane) needs HFOV ~45-50 deg at the lens-tip optical centre, so the setup uses **z0 = 22 mm (lens tip), HFOV 46 deg, roll 2.5 deg, tilt A = 26.5 deg, B = 20.5 deg** (IoU about 0.75 / 0.68). Treat the tilts as +-5 deg and the camera as approximate: in the sim image the finger plates are ~0.65x the real width and the notch is hidden by the finger stems behind it (the camera model has no distortion; the optical centre may be elsewhere). Side by side: `images/wrist_real_vs_sim_frame0_*.png`.

### Results (round 6; `runs/`, crush off, untaped, hold fixture, per-episode meta pose, setup r6_lehf20_443)
Outputs: `/media/farhan/My Passport/igus_nvidia/carton_sim_runs/round6_20261120/` (`runs/<episode>/real_vs_sim_*.mp4` = the 2x2 real head | sim head / real wrist | sim wrist videos, `results_all.md`, `lift_scan/`, `edge_lift/`, `back_shift/`, `camera_fit/`, `head_fit/`, `images/`).
Real episodes: 3cams = `episodes_3cams_fast_443` (11-18, LidFront, varied pose), fast = `episodes_fast_443` (11-16 / 11-18). Target = the episode's flap. 4 jobs at once on a heavily loaded host (load 20-60), real-time factor 0.06-0.09 (wall 8-9 min per episode with the compare video).

| episode | target | physical start state (assumed) | box pose (x, y, yaw) | final / max target deg | other flaps final deg | peak arm force N | max pen mm / tunnelled | torque peak (limit 1.0) | wall s |
|---|---|---|---|---|---|---|---|---|---|
| 3cams real_0000 | LidFront | LidBack open | (0.0002, -0.5944, 87.1) | **182.0** / 187.0 | Back 180 | 27 | 1.7 / no | 0.34 | 535 |
| 3cams real_0005 (yaw 99.3) | LidFront | LidBack open | (0.0069, -0.5491, 99.3) | **182.3** / 187.3 | Back 180 | 26 | 1.7 / no | 0.30 | 495 |
| fast real_0000 | LidBack | all closed | (-0.0395, -0.5909, 85.8) | **-0.1** (not opened) | none | 23 | 1.5 / no | 0.83 | 505 |
| fast real_0002 | LidLeft | Front, Back open | (-0.0395, -0.5909, 85.8) | **-0.0** (not opened) | Front 181, Back 179 | 14 | 0.9 / no | 0.33 | 458 |
| fast real_0003 | LidRight | Left, Front, Back open | (-0.0395, -0.5909, 85.8) | **0.1 / 2.5** (not opened) | Front 181, Back 179, Left 180 | 74 | 4.6 / **YES** | 0.58 | 460 |

No NaN, no drive saturation (peak 0.83 of the torque limit, `fast_0000`: the arm is blocked by the board for ~2 s, tracking error 76 mrad), no `ill-conditioned` warnings except the single one at the first step of every run (MuJoCo flex preconditioner at t = 0.004-0.016 s). The sim flap angle is 0 closed, 90 vertical, 180 flat outward; the real flap angle is not recorded (only the operator's "success").
Sensitivity runs (same table format in `results_all.md`):
* **Edge lift** (task 2): without it LidFront opens to 182.0 deg (3cams real_0000); with `flap_edge_lift {fmaj+: 3 mm}` 183.1 deg. NOT needed, so it is not in the setup (r5 needed it for the old tool). LidBack with `{fmaj-: 3 mm}` / 6 mm: 0.9 / 2.1 deg (still not opened).
* **Lift** (3cams real_0000): -0.090 / -0.103 / -0.115 -> 170.4 / 182.0 / 198.8 deg.
* **LidBack, fast real_0000, box shifted along world y** (= Body X; the seam moves relative to the taught path): y +0.02 / +0.01 m: 0 / 0 deg; **-0.01: 161.8 deg (peak 115 N); -0.02: 179.1 deg (tunnelled, 3.2 mm)**. With the meta.json convention (LidFront open at the start): 0 deg. So the Back flap opens in the sim only when the box is 1-2 cm further from the robot than the measured pose: the sim hook-under-the-seam is sensitive to the placement (as in r5), and the head-camera pose error (~1 cm) is of that size.
* LidLeft with lift -0.12: not opened.

### Flap spring-back diagnostic (round 6, `flap_bounce_test.py`)
Pushes ONE flap of the r6 box (443 x 306 x 343, r6 carton overrides, fixture, untaped, crush off, arm parked 1.5 m up) open to 45 / 90 / 135 / 180 deg and releases it: a PI loop on the flap angle gives a total force that is split over the free-edge vertex bodies (`fmaj_i` / `fmin_i`) along the hinge-arc tangent (ramp 30 deg/s, hold 1 s, force off within 0.05 s, 3 s free). It writes angle-vs-time CSVs, `angle_vs_time.png`, `summary.md` (spring-back = pushed angle - angle 3 s after the release) and one 640x480 30 fps mp4 from a fixed camera looking along the hinge line with target / live angle / phase overlaid. Run (4 targets in parallel, ~5 min): `MUJOCO_GL=egl nice -n 19 python flap_bounce_test.py --outdir OUT [--flap LidBack|LidLeft|LidRight] [--targets 45 90 135 180] [--set carton.crease_yield_moment=15]`; `--set` overrides in memory only, `config/*.yaml` stays unchanged. Results of 2026-11-20 (default / yield 6 / yield 15): `/media/farhan/My Passport/igus_nvidia/carton_sim_runs/round6_20261120/bounce/<variant>/`.

### Findings / known gaps (round 6)
* The sim reproduces LidFront (2 of 2: 182 deg, the real flap ends ~180) at the measured pose, with no tuning of the contact (r5 settings: closed prong, collision all, 6 mm clear seam, crush off). LidBack, LidLeft and LidRight are NOT opened at the measured poses.
* LidBack: the taught path inserts the prong at the seam (`insert` 1.7 cm below the lid plane at X = -0.02), then rises over the seam; in the sim the prong rests on LidFront (20 N, the flap does not go down) and slides over the LidBack edge without hooking it (tip 4-6 cm above the lid when it passes X = +0.02..+0.04). The placement is the lever (see above); the measured pose is only good to ~1 cm.
* LidLeft: the taught path enters the box through the 14 cm gap between the two closed minor flaps and lifts the Left flap from below; in the sim the prong passes above the flap edge (tip z 0.195-0.22 at Y = -0.04..-0.07, flap top 0.177); lift -0.12 does not change it. LidRight: the prong is blocked / tunnels (4.6 mm, 74 N, the tracking error 59 mrad) and the flap does not open. Not diagnosed further (no edge-lift option for the minor flaps).
* Pre-opened flaps: a LidBack flap lying FLAT at 180 deg reaches the arm's `base_link` (constant 4 N contact in the LidLeft / LidRight runs, the real flap hangs / droops over the table edge); the head images show the flaps hanging, the sim keeps them flat. 180 deg is an assumption.
* The head camera, wrist camera (+- 5 deg tilt, approximate scale) and the white boards are fits / estimates (see above). The 11-16 head frames show a different arm pose at frame 0 than the sim (the sim arm is placed at the first recorded joints; the 11-16 images lag the joints).
* The real box in the 11-16 episodes holds black weight plates (not modelled; the box mass is 0.5 kg) and is taped at the first round; the sim box is untaped and empty.
* `episodes_checklist_443` (flap order checklist) and the 3-flap `wp_fast_by_*` conversions were not replayed.

## Default episode setup (round 5; the CLI default until round 6, still valid with `--setup r5_lehf10`)
`replay_episode.py` now defaults (CLI) to the named setup `r5_lehf10` of `config/episode_setups.yaml`; `--setup legacy` gives the pre-round-5 behaviour (meta.json box pose, carton.yaml values). `run_replay(...)` called from python
without `setup=` stays legacy (so `run_r4.sh`, `run_r5.sh` and the tests are unchanged). `config/carton.yaml` is not changed. Precedence: carton.yaml < setup < explicit `--hold` / `--set` / `--box-pose`.
```
MUJOCO_GL=egl nice -n 19 python replay_episode.py --episode <.../episodes_real/real_0006> --outdir runs/real_0006 --compare-video
```
`--compare-video` writes `<outdir>/real_vs_sim_<episode>.mp4` (2x2: real head | sim head / real wrist_right | sim wrist, 15 fps, title with episode, setup, t, step, sim LidFront angle; `make_compare_video.py`, needs ffmpeg). `summary.json` records `setup`, `setup_overrides_effective`, `box_pose`, `box_pose_source`.

| value | setting | provenance |
|---|---|---|
| box (x, y, yaw) | (0.009, -0.6135, 90 deg) for every episode | `right_front_cell.yaml` box_pose_before; the meta.json pose (~37 deg) is carried over from another cell and wrong (matches the head images) |
| `arm.lift` | -0.11 | fitted: the taught joints fit this, not -0.2003 |
| `scene.carton_hold` | fixture | **ASSUMED** (real box did not slide) |
| `arm.collision` | all | model default |
| `carton.flap_gap` | 0.012 | 6 mm clear seam (mid-surface distance; skins are 2 x 3 mm) |
| `carton.flap_edge_lift` | {fmaj+: 0.003} | **ASSUMED, unmeasured**: LidFront free edge raised 3 mm |
| tool | tool_c_lehf10, `jaw_mode: closed`, crush off | YAML / replay defaults |

Validated (round 5): real_0001 -> LidFront 205 deg, 0002 226, 0003 123, 0006 136; 0004 does not open.
Known gaps: 0004 does not open; 0001 / 0002 fold past flat (205-226 deg in the sim vs ~179 real); drive torque saturation in the fast parts; the sim wrist camera uses the newer tool's Yahboom pose (`cam_utils.wrist_view`), only approximate for the 10-26 episodes (the LEHF10 assembly's Yahboom sits ~96 mm to the side; accepted by the operator since newer demos moved the camera).

## Iteration 7: right ReBeL arm + gripper, carton at the dataset pose, replay of the real flap-opening episodes
Files: `arm_model.py` (scene builder, flap angles, FK helpers), `replay_episode.py` (replay + logs), `run_replays.sh` (batch, max 4 workers, nice 19),
`arm_assets/` (`rig_v3_right_arm.json` + `meshes/*.stl` generated by `extract_rig_arm.py` from the rig USD, `lehf20.json` + hulls from `extract_lehf20.py`),
`test/test_arm_model.py`, `test/data/` (the 8 taught keyframes with the dataset planner's own `link6_in_box`, a 2.5 s slice of real_0001).
`config/carton.yaml` got `scene:` and `arm:` blocks. `carton_model.py` got `apply_box_size`, an optional `placement` (carton pose + finite table) and `start_open`
(pre-opened flaps); without them nothing changes (the 23 old tests pass).

    MUJOCO_GL=egl nice -n 19 python replay_episode.py --episode <.../episodes_real/real_0001> --crush off --outdir runs/real_0001_off [--video]
    PY=<venv>/bin/python MAXJ=4 ./run_replays.sh OUTDIR [--gripper lehf20] [--set arm.lehf20.tip_in_link6=[0,0,0.2]] [--start-open LidBack=180]

### Frames and placement (all verified by tests)
- World = the rig world of `dual_arm_rig_v3.usda` (z up, table top 0.73 m, `scene.yaml`: table centre (0, -0.663), 1.0 x 0.6 x 0.03 box collider; legs, stand, left arm, camera are NOT modelled).
- Arm base: USD pose of `arm_right/base_link` (the calibrated v3 mount, `physics:localPos0/localRot0` of `arm_right_mount` = (-0.2265075, -0.1792134, 1.1109762) at lift = slider = 0)
  moved by **lift_joint = -0.2003** (z) and **slider_right_joint = 0** (x). These are the values in the dataset demo `demos/real/right_front_cell.yaml` (`fixed_joints`; also `relift.to_lift`);
  the USD default / calibration pose is -0.2. The arm joints are the 6 USD revolute joints with the USD limits (deg in the USD: +-179, -80..140, -80..140, +-179, +-95, +-179).
  Check: the MuJoCo FK reproduces the dataset planner's stored `link6_in_box` of all 8 taught keyframes to 0.001 mm / 0.0001 deg (test `test_fk_matches_dataset_keyframes`),
  which pins down the mount, lift, joint axes/signs and the Body frame at once.
- Box: `meta.json box_pose = (x, y, yaw_deg)` is the Body frame of `lid_common.py` (origin = geometric box centre, X across the two long flaps, Y = long side = hinge axis,
  world <- Body = Rz(yaw)); Body origin z = table top + height / 2. carton_sim's frame is Body rotated by 90 deg about z (carton +x = Body +Y, carton +y = Body -X).
  Flap mapping (asserted by `test_flap_name_mapping` and, when `tools/lid_open_friend` is next to this folder, against `lid_common.FLAPS` / `part_T_body`):
  **LidFront = fmaj+ (carton +y wall), LidBack = fmaj-, LidRight = fmin+ (carton +x), LidLeft = fmin-**. Opening angle: 0 closed, 90 vertical, 180 flat outward (`lid_common.flap_opening_deg` convention).
- Box size: `meta.json box_size` (length/width/height measured by perception, e.g. 0.3927 x 0.2764 x 0.2944) goes through `carton_model.apply_box_size` into `carton.size` (= the board mid-surface box, so the outer faces are 3 mm further out per side).
  Carton untaped (`taped: false`); `start_open` is empty in every meta, so all four flaps start closed.
- Arm drive: `position` actuators, kp = I_eff w^2, kv = 2 zeta I_eff w (w = 2 pi 10 Hz, zeta = 1, I_eff = max diagonal of the joint-space inertia over 9 poses of the episode),
  velocity feed-forward via `ctrl = q_ref + kv/kp qd_ref`, gravity compensation on (`gravcomp`), force limits 60/60/60/25/25/25 N*m (ASSUMPTION, the USD says 330). Reference = linear interpolation of
  `steps.jsonl` (feed-forward velocity = central difference over +-0.1 s). Free tracking error: max 1.2 mrad (0.15-0.3 mrad when the arm is not touching anything).
- Collision: the USD's own primitives (cylinders/boxes) for the arm links, convex hulls of the USD collision meshes for the gripper; arm geoms use contype 8 / conaffinity 0 so they never collide with each other.

### Gripper: what the dataset rig has vs the operator's real tool
| | dataset rig (USD, default `gripper: xeg32`) | operator's SMC LEHF20K2-48 + printed finger v2 (`cad/`, `gripper: lehf20`) |
|---|---|---|
| jaws / fingers | 2 blocks 70 x 31.5 x 40 mm, prismatic, range -11.66 .. +4.84 mm each, `right` mimics `left` | finger v2 61.2 x 37 x 31 mm (tip 61.15 mm beyond the jaw face), stroke 24 mm per jaw (STLs at total opening 0 / 24 / 48 mm = finger gap -4.8 / 19.2 / 43.2 mm) |
| opening held for flap opening | `gripper_hold` 0.0048 = upper limit = fully OPEN, finger gap 32.7 mm (`demos/real/*.yaml`; the real gripper is hand-set, "trajectory mode does not control it", so **the real opening is not recorded**) | not recorded; the sim default is 24 mm total (gap 19.2 mm), `arm.lehf20_opening_mm` |
| direction of the fingers | along link6 **-X**, tips 101.2 mm from the link6 origin (TCP (-0.1012, 0, 0.081) in link6) | unknown mount (the adapter is not in the bundle) |
| body | XEG base 125 x 136 x 66 mm + camera mount | LEHF20 body 158 x 79 x 35 mm |
- **The two do not match the taught keyframes the same way.** With the USD tool the fingers point -X of link6, which at the taught poses (`ready`, `insert`) is straight down INTO the closed box
  (TCP 10-11 cm below the lid plane, see Diagnosis). The keyframes only make sense with a fingertip on the lid near the free edge: scanning the tool tip over the taught poses
  (`tip_check.py` logic: u = distance from the hinge, z above the lid top) gives **link6 +Z, ~0.16-0.2 m** (0.185: ready u 13.5 cm of 13.6, insert 10.4 cm, z -1 .. 0 cm; twist/push1 lift to +7/+15 cm; push2 goes past the hinge), NOT the
  `tip_check.py` default (0, -0.185, 0) (tip 25 cm outside the lid) nor the USD jaws. `gripper: lehf20` therefore mounts the LEHF20 CAD hulls with the fingers along link6 +Z, jaws opening along link6 X, TCP (0, 0, 0.185)
  (`arm.lehf20.*`, an **assumption**, adjustable; `arm.lehf20.tip_in_link6` / `approach` / `spread`). The real adapter / tool calibration (`tcp_calib.py` output) is not in the bundle.

### Results and diagnosis (read this before using the replay)
**Outcome: with the information in the bundle the replay does NOT reproduce the flap opening. No episode reaches 90 deg (best 20.6 deg, LidFront); the real episodes were all answered "success" by the operator. Nothing was tuned to force it:**
the box pose, crease and all carton parameters are the YAML defaults, only the box size comes from `meta.json`. Tracking is fine when nothing is touched; the failure is geometric/contact.

Default configuration (USD XEG-32 tool as the dataset rig has it, all flaps closed as `meta.json start_open: {}`, `gripper_hold` 4.8 mm, lift -0.2003), `runs/default_xeg32/` (`run_replays.sh`, 5 real episodes crush off + real_0001 / real_0003 crush on;
the dataset has 5 real episodes, 0001-0004 and 0006: real_0000 and real_0005 were left out of the batch, see `NOTES_FROM_CELL.md`, not 7):

| run | gripper | crush | final / max LidFront deg | >90 deg | peak F arm max / sum N | max pen mm | tunnelled | tracking err max (free) mrad | carton shift mm | torque sat. | rt factor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| real_0001_crush_off | xeg32 | off | 1.7 / 11.5 | no | 84 / 236 | 3.0 | no | 240 (1.23) | 258 | 1.00 | 0.056 |
| real_0001_crush_on | xeg32 | on | 15.2 / 20.0 | no | 110 / 475 | 3.0 | no | 235 (1.17) | 272 | 1.00 | 0.018 |
| real_0002_crush_off | xeg32 | off | 1.3 / 15.7 | no | 79 / 225 | 3.0 | no | 229 (1.56) | 316 | 1.00 | 0.065 |
| real_0003_crush_off | xeg32 | off | 18.2 / 20.4 | no | 80 / 218 | 3.0 | no | 225 (1.01) | 265 | 1.00 | 0.059 |
| real_0003_crush_on | xeg32 | on | 17.9 / 20.3 | no | 88 / 214 | 3.0 | no | 224 (1.01) | 271 | 1.00 | 0.018 |
| real_0004_crush_off | xeg32 | off | 18.1 / 20.6 | no | 81 / 238 | 3.6 | YES | 230 (0.85) | 266 | 1.00 | 0.069 |
| real_0006_crush_off | xeg32 | off | 18.1 / 20.5 | no | 81 / 234 | 3.6 | YES | 228 (1.06) | 262 | 1.00 | 0.060 |

Columns: final / max opening of LidFront (deg; a value near 340 means -20 deg = pressed INTO the box); force = sum / max of the contact normal forces arm -> carton over the run; penetration = deepest contact (the skin radius is 3 mm, deeper = the arm geom
reached the board mid-surface: `tunnelled`); tracking error = max |q - q_ref| over all steps (in brackets: only steps with no arm-carton contact); carton shift = largest horizontal displacement of the box walls (the arm drags the box); torque sat. = peak |tau| / limit of the six drives.
Free tracking is 0.85-1.6 mrad max; as soon as the arm is blocked it saturates the 60/25 N*m limits, which bounds the contact force physically (peak 80-110 N) and gives the 220-240 mrad errors. Real-time factor 0.056-0.069 crush off (4 jobs on a loaded shared host), 0.018 crush on (3x slower).
Crush on/off give the same picture (0001: 15 vs 2 deg final, 0003: 18 vs 18).

**Diagnosis (real_0001; `runs/diagnostics_real_0001/`, `check_keyframes.py`, numbers below are from these runs):**
1. *Frames are NOT the problem.* The Body frame, mount, lift and joint conventions reproduce the dataset planner's own `link6_in_box` for all 8 taught keyframes to 0.001 mm (test). The head-camera box pose itself (calibration, measured size 0.3927 x 0.2764) cannot be checked here; shifting the box by -4..+14 cm along Body X and +-12 cm along Body Y (all three non-front flaps open, approach phase 11-22 s, kinematic search, not kept in the repo) never removed the 4 cm wrist overlap below, so a pure box-pose error is unlikely to be the main cause.
2. *The USD gripper is not the tool the keyframes were taught for.* With the XEG-32 jaws along link6 -X, the TCP at `ready`/`insert` is 10-11 cm below the lid plane inside the closed box (TCP z 0.044 / 0.046 vs lid top 0.1533 in the Body frame), i.e. the fingers have to pass through the closed lid. The taught poses place a fingertip ON the lid near the free edge only for a tool along link6 +Z, 0.16-0.2 m (u/z numbers in the Gripper section above); the default `tip_check.py` tip (0, -0.185, 0) is 25 cm outside the lid.
   `retip` in the demo yaml says the real fingers were changed ("real arm with the new fingers, NOT for the sim with the old fingers"). Replaying with the LEHF20 hulls at link6 +Z (0.185, 0.16, 0.21 m; jaws opening along link6 X or Y) did not open the flap either (max 14-21 deg, 0 deg when only the tool collides).
3. *The wrist housing overlaps the closed carton at the taught poses, whatever the tool.* `check_keyframes.py` (closed box, USD collision primitives): link6 / motor5 / link5 / link4 overlap the lids by 3-5 cm at `ready`, `insert`, `twist`, `push1`, `push2`. Link6 at `ready` is at (0.156, 0.072, 0.149) in the Body frame: 17 mm outside the +X wall, 4 mm BELOW the lid-top plane, with an 80 mm housing. Even with LidBack, LidRight and LidLeft pre-opened (flat 180 deg or hanging 250 deg) the open flaps lie where the wrist is
   and the replay is blocked (flap pressed into the box, up to 150 N). So the real runs only worked because (a) the real wrist envelope is smaller than the USD primitives and/or (b) the real box top was in a state the metadata does not describe (flaps open/folded differently) and/or (c) the real board yields, which the dataset's own notes admit (no collision checking in the real planner, "the wrist housing may touch the box").
4. *Flap height.* carton_sim's closed flap stack tops out ~11 mm (0.165) above the real lid top (0.1533): 2 x 6 mm board plus the crease offsets vs 2 x 5 mm lids. Fingertips taught 1 cm below / at the lid top therefore start inside the stack. (Not changed; it is a property of the base model.)
5. *Crease stiffness* is not the limiting factor: in the runs where the tool only touches the flap (`*_toolonly_collision`) no flap moves at all (0.3 deg) because the tool never gets under the free edge; the 1.5 N*m/m yield moment (~4 N at the free edge) is far below the 80-120 N the arm applies.
What would settle it: (i) the real tool tip / mount (`tcp_calib.py` tool.yaml, the printed adapter, jaw opening during the episodes), (ii) a photo or the flap states of the box at the start of a real episode, (iii) the real wrist envelope (smaller collision shapes), (iv) a lid stack of 2 x 5 mm. The sim chain (placement, FK, drive, logging, flap measurement) is ready for them: `--set arm.lehf20.*`, `--start-open`, `arm.collision=gripper`.

Other diagnostic replays (all real_0001, crush off, in `runs/diagnostics_real_0001/*/summary.json`): USD tool, all links + tool colliding (= the default run); lehf20 +Z 0.185 / 0.16 spread X or Y; lehf20 with LidBack(+Right+Left) pre-opened 180 / 250 deg; USD tool with those flaps pre-opened; tool-only collision (arm links as ghosts, lehf20 0.16 / 0.185 / 0.21 and USD tool). None opens the flap.

### Known gaps
- The arm links' collision shapes are the USD's coarse primitives; the carton flaps are 11 mm higher than the real lids (see Diagnosis); the board is a 6 mm shell with a 3 mm skin on each side of the nominal size.
- Joint torque limits, jaw armature (0.5 kg numerical), contact friction 0.5, flex contact solref/solimp (same as the flexes) are assumptions. Gantry/stand/left arm/head camera/table legs are not simulated.
- Soft contact: above ~100 N the arm geoms push through the 3 mm skin (flagged `tunnelled`); the crush layer is slower by 3-4x (real-time factor ~0.02 instead of 0.07).
- `xeg32_camera_tilt_joint` (revolute in the USD) is held fixed at 0.
- Real episodes record only the 6 arm joints: no gripper opening, no force, no flap angle (`validation.json flap_openings: null`), so there is no ground-truth flap angle to compare the sim with except the operator's "success" answer.


## Iteration 8: the operator's current tool (tool C), lid height, calibration, evidence from the real head / wrist images
Inputs: round-2 bundle (`round2_bundle.tgz`, md5 7b49ad69625aeee558b7c48ed75b8de6): `tool_c_assembly/` (CAD of the tool now on the flange), `episode_images/` (8 frames per
episode of head / wrist_right / wrist_left), `refs/` (current right-base calibration, mapping code, touched lid top). New files: `arm_assets/extract_tool_c.py` (+ `tool_c.json`, `meshes/tc_*`),
`arm_assets/dual_arm_calibration_{current,261016}.yaml`, `cam_utils.py` (head / wrist camera renders), `make_compare.py`, `summarize_r2.py`, `tool_keyframe_check.py`, tests in `test/`.
Run: `python replay_episode.py --episode ... --outdir ... [--box-pose X Y YAW] [--calib-base] [--snap-steps 0 101 ...] [--set arm.toolc.opening_mm=20]`.

### 1. Tool option `gripper: tool_c_lehf20` (the default now; `xeg32` and the guessed `lehf20` still exist)
Mapping (verified against the bundle's `refs/`): CAD frame F (mm) -> igus_tool0: x = -y + 1.5, y = x - 115.3, z = z + 78.8; igus_tool0 = link6 + 52.7 mm along link6 z, rotated pi about z. Together
**x6 = y_F - 1.5, y6 = 115.3 - x_F, z6 = z_F + 131.5 (mm)** (Rz(-90 deg) + translation). `extract_tool_c.py` applies it to every STL, so the MuJoCo bodies sit at the link6 origin with identity pose:
one static body welded to link6 (holder_flange fix_fable_c2, holder_knife_fix, cover plate, knife, Gemini 305 + bracket + cradle, Yahboom camera + mount + cradle, SMC LEHF20K2-48 body) and two jaw bodies
(jaw + printed finger v2) on prismatic joints along link6 +y (jaw1) / -y (jaw2), 0..24 mm per side, position actuators (kp 2e4, kv 200, armature 0.5 numerical), held at `arm.toolc.opening_mm / 2`.
Visual = the CAD meshes (<= 4000 faces); collision = 73 convex pieces (k-means of the voxelised solid, hull per cluster, clamped to the part bbox; the single hull of a holder is 2.6-5x its volume), contype 8 like the rest of the arm.
Masses are ESTIMATES (total 0.96 kg: PLA at ~0.45 g/cm3 effective, LEHF20 body 0.4 kg, knife 0.12 kg, Gemini 0.08 kg), they only enter the drive gains and gravity compensation.
Checks (test `test_tool_c_fingertip_and_flange_match_mapped_cad`, fingertip from the MuJoCo model through the arm FK vs the CAD point mapped F -> igus_tool0 -> link6 in two explicit steps):
- fingertip centre in link6 = **(-115.15, 0.80, 81.85) mm**, tip face at x6 = -115.15 mm = igus_tool0 x = +115.15 mm (the bundle's "+115.2"); all three STL openings agree to < 0.5 mm; finger gap -4.83 / 19.17 / 43.17 mm for total opening 0 / 24 / 48.
- the holder's flange face is at link6 z = 52.7 mm (igus_tool0 z = 0), centred on the flange axis (circle fits of the ring / bore at the face: centre (0.00, 0.01) / (-0.11, 0.15) mm in link6 xy). The USD link6 mesh's own top face is at z = 51.7 mm, i.e. a 1.0 mm gap to the tool's face (not corrected).
- the jaws centre is 0.8 mm off the flange axis in link6 y.
**Discrepancy with the taught keyframes (not resolved, `tool_keyframe_check.py`):** the real fingers point along link6 **-x** (igus_tool0 +x), tip (-0.115, 0.001, 0.082), not along +z. The previous
session's "+Z 0.16-0.2 m fits the taught poses" came from a tip scan restricted to the link6 z axis. With the real tool geometry, at the taught keyframes (planner's own `link6_in_box`, demo box pose) the finger tip is at Body
dz = -0.123 / -0.121 / -0.072 / -0.105 m (ready / insert / twist / push2) relative to the lid top, i.e. 7-12 cm INSIDE the closed box volume (the planner's own `FINGER` (-0.0968,-0.0259,0.081) gives -0.104 / -0.102 / -0.055 / -0.087: same thing), while the only part of tool C
near the old "+Z 0.16-0.2" is the knife blade point (link6 (54, 89, 162) mm by the CAD mesh, (45, 92, 158) by the xacro), which sits 4-5 cm ABOVE the lid at ready / insert (x/y offsets 5-9 cm that the +Z scan ignored). So the keyframes are not consistent with
"fingertip on the closed lid" for any part of the CAD tool; the fingers have to go into the box mouth under / through the seam. Possible readings: the keyframes were taught when the flap / seam state allowed the fingers inside (the images show a visible seam gap in several episodes),
the real finger geometry at teaching time was different (retip note in the demo yaml: tip_delta 0.5 cm), or the box was not where the planner thought (next section). Also note the tool-C CAD (`cad/tool_c_review_20261030`) is dated AFTER the episodes (2026-10-26): whether it is exactly what was mounted is not verifiable here.

### 2. Lid height
Before: wall mid-surface height H = meta height, flap root offset 7 mm + major stack 6.5 mm, closed major-flap top = H + 20 mm above the table, i.e. 0.3166 m -> world 1.0466 m = 14.8 mm above the touched real top (1.0316 m, `refs/thu_touch.yaml`; the planner's own box: 0.73 + 0.2966 + 5 mm lid = 1.0316).
Now: `carton_model.lid_top_above_table / mid_height_for_lid_top` (closed-form: gap + wall skin + H + off + stack + flap skin) and `scene.lid_top_z: 1.0316` in the YAML; `arm_model.episode_cfg` sets the wall mid-surface height to 0.2825 m so the major-flap top lands at 1.0316 m, `placement_for` uses it. The two layers (minor flaps under majors, each one 6 mm board) are kept, flap clearances reduced 1.0 -> 0.3 mm (`crease_offset_clearance`) and 0.5 -> 0.3 mm (`flap_stack_clearance`).
Settled, closed carton in the arm scene (test `test_closed_lid_top_matches_real_box`, run measurement): major-flap top 1.0311 m (target 1.0316, -0.5 mm), minor flaps top 1.0248 m, wall top (outer skin) 1.0185 m (= lid top - 13.1 mm, a real 2 x 6 mm board would be 12 mm), bottom skin on the table at 0.73, flap angles -0.13 deg, stack gap 6.24 mm. flap-flap and flap-wall interpenetration tests (`test_carton_sim.py`) unchanged and passing; `scene.lid_top_z: null` gives the old geometry. Not changed: the wall/lid footprint is still the mid-surface box (outer faces 3 mm further out per side, 6 mm over the real 0.390 x 0.278 outer).
Interpretation note: "box height 0.2966 incl. lids" and "top 1.0316" mean the real box stands 5 mm higher than the rig table (0.735 vs 0.73, which is also what the head-camera `top_z - height` numbers imply: 1.0301..1.0336 - 0.2951..0.2986 = 0.735), or the planner's 0.2966 is the wall without the 5 mm lid; the sim keeps the table at 0.73 and matches the absolute top and wall-top heights instead.

### 3. What the real images show (episodes real_0001, 0002, 0003, 0004, 0006)
- **LidFront** = the FAR long flap in the head image (the one that ends folded fully back; the near long flap with the "67" label / barcode stays closed). The two minor flaps stand up / lean inward in the final frames.
- **Seam / tape**: dark seam gap visible end to end in 0001 (clear tape remnants on the near flap and perpendicular clear-tape strips across the seam onto the front wall); 0002 and 0004 show a tight seam with a thin dark line and glossy clear tape along it; 0003 and 0006 show a 1-2 cm wide open gap (the far flap's free edge slightly raised) with torn tape remnants on the near flap. Clear tape bridging the seam cannot be excluded in 0002 / 0004 (it would also look dark and glossy); no sign of an intact brown seam tape. The sim runs use the box UNTAPED (flaps free), as `meta.json start_open: {}` and the earlier iteration.
- **Support**: the box stands on a flat grey surface (the 0.73 m table in the model); a white-labelled object partly under its near edge (bottom of the frame). The support height cannot be measured from the images.
- **Gripper**: black printed fingers (LEHF20 + finger v2) with a clearly open gap in `wrist_right` at home. From the wrist frames vs the sim wrist render (assumed camera pose, see `cam_utils.py`) the gap is between the 12 mm and 24 mm total-opening renders: **20 mm total (gap 15 mm)** is used. Not recorded in the dataset; +-6 mm.
- **Which part touches the flap**: `wrist_right` at step 202 shows the fingers at the seam / tape on the near edge of the far flap, at 303 the label of the (now raised) far flap fills the view, at 404-505 the flap is vertical / folded back with the fingers beside it. The white pin at the top of the tool in the head images is the knife (it points up / away and does not touch). Cannot tell from the images: force, which finger edge hooks the flap, whether the tape was cut or torn.
- **Camera / FK consistency**: with the calibrated head camera (`cam_utils.py`: dual-arm calibration camera_link, 94 deg HFOV, 960 x 540, the intrinsics are the rig USD's, an assumption) the FK-predicted knife tip lands within ~10 px (~2 cm) of the real white knife pin in steps 202 / 303 / 404 (step 101: 28 px, moving fast), so camera + arm + tool mapping are mutually consistent to ~2 cm.
- **The box is NOT where `meta.json` says.** In all five head images the box edges are parallel to the image axes (long side horizontal): world yaw 90 +- 3 deg (LidFront = far side, Body -X = world -y). `meta.json` says 38.2 / 36.2 / 36.0 / 35.5 / 35.5 deg. Fitting the box top-face quadrilateral (4 corners picked by hand from the zoomed frames, top at 1.0316 m, max residual 5-8 px)
  gives x, y, yaw (`runs_r2/image_box_poses.json`): 0001 (0.009, -0.516, 90.9), 0002 (0.024, -0.508, 88.3), 0003 (0.026, -0.488, 88.4), 0004 (0.015, -0.475, 87.7), 0006 (0.017, -0.480, 86.8). Image-fit minus meta: yaw -52.7 / -52.1 / -52.5 / -52.2 / -51.4 deg, position +4.6..7.5 cm in x and +12.6..15.0 cm in y.
  A single rigid 2D transform (rotation -52.17 deg, translation (0.337, -0.318) m) maps the five image poses onto the five meta poses with 0-3 mm residual, i.e. the meta poses are the image poses in a frame rotated by ~52 deg: a systematic frame / calibration mix-up in the perception -> `box_pose` chain (the `thu_calib.yaml` camera-to-robot rotation is 126.71 deg; `make_real_demos.py` documents a conversion between two such calibrations), not noise. The recorded joints
  are retargeted exactly to the meta pose (closest approach of link6 to each taught keyframe in the meta-box frame: 0.1-0.7 cm; in the demo-box frame 1-12 cm), so the real tool path was planned for a box 52 deg / 14 cm away from where the real box stood. I cannot explain from the data how that still gave "success"; the replays below test both placements.
  Caveat: x, y of the image fit depend on the head-camera calibration (arm projection agrees to ~2 cm); yaw does not.

### 4. Right-arm base calibration (post-v3 corrections)
`refs/dual_arm_calibration.yaml` vs the 2026-10-15 file the rig v3 USD is built from (`dual_arm_calibration_261016.yaml`): arm_right_base xyz (-0.0000836, -0.4397165, 0.0046762) vs (-0.0000836, -0.4547165, 0.0016762) in the left-base frame: **+15.0 mm y, +3.0 mm z** (10-20: +10 y +3 z, 10-22: +5 y), rotation identical. Rig world = left base rotated -90 deg about z (build_v3.py), so in the rig world this is **(+15.0 mm x, 0, +3.0 mm z)**, |d| = 15.3 mm (`arm_model.calib_base_offset_world`, config `arm.base_offset_world`, `--calib-base`).
Effect: the whole arm (hence the TCP for the same joints) moves by that vector relative to the box. `box_pose` is measured by the head camera whose pose is calibrated against the LEFT arm base ("world = left base_link" in the yaml); a right-base error therefore does shift the right arm relative to the box one-for-one; the correction was derived from touching the real box edge with the right arm (10-20: model tip 10 mm in front of the detected face, 10-22: still too deep). The episodes (10-26) were recorded after both corrections, so the real arm base was most likely the corrected one; whether the planner's IK used the corrected file is not known (the demo keyframes and `link6_in_box` are reproduced with the v3 base to 0.001 mm, i.e. the v3 base).
Note the offset is 1.5 cm: tiny against the 52 deg / 14 cm box-pose discrepancy above.

### 5. Replays with tool C (crush off, untaped box, corrected lids, jaw opening 20 mm, lift -0.2003, torque limits 60/60/60/25/25/25 N*m); results: `runs_r2/results_r2.md`
`main` = dataset `meta.json` box pose; `calib` = same + right base moved (+15 mm x, +3 mm z); `imgpose` = box pose fitted from the head image (section 3), base as v3. Columns as in iteration 7 (peak force = arm -> carton normal force, `tunnelled` = a contact deeper than the 3 mm skin).
**No run opens LidFront (no run reaches 90 deg; best final 8.7 deg). Nothing was tuned; each variant is argued in sections 3-4.**

| run | tool / opening | box pose used | base shift mm | final / max LidFront deg | peak F arm max / sum N | max pen mm | tunnelled | tracking err max (free) mrad | carton shift mm / yaw deg | torque sat. |
|---|---|---|---|---|---|---|---|---|---|---|
| real_0001_calib | tool_c_lehf20 20.0 | -0.066,-0.642,38.2 | [15, 0, 3] | 5.2 / 10.9 | 85 / 242 | 3.9 | YES | 217 (1.18) | 166 / 2.4 | 1.00 |
| real_0001_main | tool_c_lehf20 20.0 | -0.066,-0.642,38.2 | [0, 0, 0] | 8.7 / 14.3 | 82 / 247 | 4.3 | YES | 221 (1.18) | 186 / -0.5 | 1.00 |
| real_0002_calib | tool_c_lehf20 20.0 | -0.050,-0.649,36.2 | [15, 0, 3] | 8.3 / 13.9 | 97 / 232 | 3.8 | YES | 212 (2.00) | 170 / -0.7 | 1.00 |
| real_0002_main | tool_c_lehf20 20.0 | -0.050,-0.649,36.2 | [0, 0, 0] | 8.1 / 13.6 | 81 / 232 | 4.3 | YES | 217 (2.07) | 186 / -6.8 | 1.00 |
| real_0003_calib | tool_c_lehf20 20.0 | -0.030,-0.638,36.0 | [15, 0, 3] | 6.1 / 11.6 | 82 / 228 | 3.7 | YES | 214 (1.23) | 158 / 4.5 | 1.00 |
| real_0003_main | tool_c_lehf20 20.0 | -0.030,-0.638,36.0 | [0, 0, 0] | 7.1 / 12.8 | 80 / 228 | 4.2 | YES | 218 (1.77) | 189 / -6.2 | 1.00 |
| real_0004_calib | tool_c_lehf20 20.0 | -0.031,-0.619,35.5 | [15, 0, 3] | 5.8 / 11.4 | 83 / 232 | 3.9 | YES | 221 (1.94) | 158 / -2.6 | 1.00 |
| real_0004_main | tool_c_lehf20 20.0 | -0.031,-0.619,35.5 | [0, 0, 0] | 6.3 / 11.8 | 81 / 233 | 3.8 | YES | 225 (1.79) | 183 / -5.1 | 1.00 |
| real_0006_calib | tool_c_lehf20 20.0 | -0.033,-0.628,35.5 | [15, 0, 3] | 6.0 / 11.6 | 81 / 230 | 3.8 | YES | 219 (1.40) | 156 / -3.2 | 1.00 |
| real_0006_main | tool_c_lehf20 20.0 | -0.033,-0.628,35.5 | [0, 0, 0] | 6.5 / 12.0 | 79 / 231 | 4.1 | YES | 222 (1.71) | 186 / -6.0 | 1.00 |
| real_0001_imgpose | tool_c_lehf20 20.0 | 0.009,-0.516,90.9 | [0, 0, 0] | -1.3 / 0.1 | 79 / 283 | 3.5 | YES | 193 (4.13) | 113 / 35.1 | 1.00 |
| real_0002_imgpose | tool_c_lehf20 20.0 | 0.024,-0.508,88.3 | [0, 0, 0] | -0.7 / 0.8 | 79 / 288 | 3.7 | YES | 188 (1.56) | 130 / 32.0 | 1.00 |
| real_0003_imgpose | tool_c_lehf20 20.0 | 0.026,-0.488,88.4 | [0, 0, 0] | -5.4 / 1.5 | 58 / 361 | 3.0 | no | 181 (1.04) | 323 / 4.8 | 1.00 |
| real_0004_imgpose | tool_c_lehf20 20.0 | 0.015,-0.475,87.7 | [0, 0, 0] | -2.4 / -0.1 | 101 / 243 | 3.0 | no | 190 (5.49) | 168 / 39.7 | 1.00 |
| real_0006_imgpose | tool_c_lehf20 20.0 | 0.017,-0.480,86.8 | [0, 0, 0] | -2.3 / -0.1 | 97 / 245 | 3.0 | no | 187 (1.09) | 126 / 32.5 | 1.00 |

Max opening per flap (deg): meta pose real_0001: LidFront 14.3, LidBack 1.1; with the calibration shift 10.9 / 1.0; image pose: LidFront 0.1, **LidBack 11.3** (0004: LidFront -0.1, LidBack 13.0), i.e. with the box where the head image puts it the arm comes in from the +X (LidBack, near-camera) side and shoves the box
(carton shift 11-17 cm and 32-40 deg of yaw in 0001 / 0002 / 0004 / 0006, 32 cm slide in 0003) instead of lifting the far flap. Real-time factor 0.06-0.08 (4 jobs, loaded host). Tracking error: 0.2-5 mrad while nothing is touched, 180-225 mrad as soon as the arm is blocked (torque limit, saturation 1.00).
Findings:
1. The 15 mm / 3 mm calibration shift is immaterial: LidFront max 10.9 / 13.9 / 11.6 deg vs 14.3 / 13.6 / 12.8 for 0001 / 0002 / 0003 (and it does not change the failure mode); 0004 / 0006 `calib` rows are in the table.
2. Tool C instead of the XEG-32 does not help either: the same blockage as iteration 7 (peak 80-100 N, torque saturation), LidFront 6-9 deg final.
3. `check_keyframes.py` with tool C and the corrected lid (`runs_r2/check_keyframes_toolc.txt`, demo box pose, closed box): link6 overlaps the lid stack by 41 / 38 / 33 / 43 mm at ready / insert / twist / push2, the holder flange / knife holder / cover plate / Yahboom mount by 5-20 mm, motor5 by 4-35 mm, link4 21-38 mm at push2 / push2_low; the fingers themselves only at push1 (6-7 mm). The same holds at the image pose (`who_overlaps`-style check, 0001, steps 250-400: link6 / motor5 33-44 mm, holder 18-30 mm). So the wrist body is 3-4 cm inside the lid plane at the taught poses wherever the box is, within +-15 cm / 50 deg of the meta pose: either the real lids were not closed at these steps (the real head frames show the far flap lifted at step 202, i.e. before the fingertip reaches the lid plane in the FK), or the USD link primitives (cylinders 80 mm) are much larger than the real wrist, or the real box was displaced / deformed. The images cannot separate these.
4. Sim vs real, same step indices (`runs_r2/compare/compare_<run>_{a,b}.jpg`: rows real head / sim head / real wrist_right / sim wrist with an ASSUMED camera pose): the sim head view at the image pose reproduces the real box placement at step 0 (outline within a few px, same axis-aligned look) and the arm projection within ~2 cm; with the meta pose the box is rotated 38 deg and ~13 cm off in the head view, but the sim wrist view at step 202 resembles the real one (fingers at the seam / flap edge of the lid) whereas at the image pose the fingers are at the box's near edge. The two cameras therefore do not agree about the arm-box relation (head: image pose; wrist: meta pose at step 202); the wrist camera pose / FOV is assumed, the head camera's is calibrated and checked against the arm, but neither is a ground truth.
5. Tracked-state comparison available only for ep 1 in `main` (the 8 real frames of the other episodes have other step indices than the snapshots taken in the batch-1 runs: 0002 uses 0/125/250/..., 0003 0/105/211/... etc.); the `imgpose` runs use each episode's own indices.

### Known gaps / mismatches (iteration 8)
- No box placement tried reproduces the real success; I could not reconcile (a) the head image (box at ~90 deg yaw, +14 cm in y), (b) the planner's retargeting to the meta pose with 0.1-0.7 cm accuracy, (c) the wrist camera at step 202, (d) the tool CAD (fingers along link6 -x, 10 cm below the lid at the taught poses).
- Tool-C CAD dated after the episodes; masses estimated; jaw opening estimated (12-24 mm); finger-to-flap friction 0.5 assumed; collision pieces over-cover the parts (sum of hulls 1.5-3.3x volume for the printed parts); USD arm collision primitives are coarse.
- Real board yield / tape / the real lid state are not modelled beyond the iteration-6 crease law; the wall footprint is 6 mm bigger than the real box.
- The head-camera intrinsics (94 deg HFOV, 960 x 540) are the USD rig's, not calibrated on the real camera; the wrist camera pose is a guess; the box corners for the image fit were picked by hand (+-5 px).
- Rendering: the sim table (blue) is the model's 1.0 x 0.6 m top, the real scene is not modelled.

## Iteration 9 (round 3): the right-arm gripper of the 10-26 episodes was the SMC LEHF10K2-32 (not the LEHF20K2-48)
Inputs: `round3_bundle.tgz` (md5 74bba80b02f4027bb9d5a5ce68c0bfc5, `lehf10/`: `ref/tool_variantC_LEHF10_assembly.npz` built by `g32_build.py`, the SMC STEP, finger v2 STL, flap paddle STL, README + DESIGN_BRIEF). Operator (2026-11-18): LEHF10K2-32 with the printed LEHF10 finger v2 (straight stem, PLA);
box yaw and holder details are unknown to the operator, so they are tested, not assumed.
New / changed: `arm_assets/extract_tool_c_lehf10.py` (+ `tool_c_lehf10.json`, `meshes/t10_*`), `arm_model.py` (`TOOLC_VARIANTS`, `tool_c_lehf10`, `toolc_opening_mm`), `config/carton.yaml` (`arm.gripper: tool_c_lehf10` is the DEFAULT now, block `arm.toolc10: {opening_mm: 20, paddle: false}`),
`check_keyframes.py` (`--box-pose`, `--calib-base`, `--grouped`), `tool_keyframe_check.py` (`--lift-shift`), `summarize_r3.py`, `test/test_tool_c_lehf10.py` + `test/data/tool_c_lehf10_ref.json`, run scripts `run_r3*.sh` (in `runs_r3_small.tgz`). `tool_c_lehf20`, `xeg32`, `lehf20` are kept (`--gripper tool_c_lehf20`).
Full suite: 39 passed (33 old + 6 new).

### 1. Tool option `tool_c_lehf10`
- **Frame check (npz vs round-2 `tool_c_assembly`, same CAD frame F?)**: knife, cover plate, Gemini 305 / bracket / cradle: bounding boxes identical to <= 0.04 mm (volumes identical): **offset 0**, same F, so the round-2 mapping x6 = y_F - 1.5, y6 = 115.3 - x_F, z6 = z_F + 131.5 (mm) is used unchanged. `holder_knife`: same bbox, volume -3 % (modified holes). **`holder_flange` is a different part** (npz bbox y -60..42, x 40.6..206 vs round 2 `fix_fable_c2` y -34..42, x 40.6..147; centroid 22 mm apart) and the **Yahboom camera / mount / cradle are placed ~+97..105 mm in x_F** (link6 y ~ -100 mm; round 2: centred on the flange axis) - identical parts, other position. So the npz is not "round-2 tool C with another gripper", it is the repo's variant C with its own LEHF10 holder; which holder / Yahboom position is on the real arm is NOT known. The model uses the npz as given (task); both holders touch the LEHF10 body hull by only ~1.2-1.6 cm3 so this check cannot tell them apart. `orig.py` says "STEP x/y/z parallel to link6"; round 2's verified mapping rotates by -90 deg about z: not reconciled (the mapping of round 2 is kept).
- **Jaw opening of the npz fingers**: the jaw solids equal the CAD-closed `smc_1/2.npz` (jaw1 x_s -19.6..25.4, jaw2 -25.4..19.6) -> **total opening 0 (closed CAD state)**. The npz fingers are the old V5 fingers; the model uses the real finger v2 STL instead.
- **Model**: static parts (holder_flange, holder_knife, cover plate, knife, Gemini + bracket / cradle, Yahboom parts, 2 plugs, SMC body) welded to link6 (one body, 12 + 12 + 1 + 5 + 3 + 1 + 4 + 2 + 2 + 1 + 1 + 1 + 1 convex pieces); cables / USB / knife cord are visual only; jaw1 + finger v2 and jaw2 + finger v2 (rotated 180 deg about the vertical axis through (x_s 0, y_s -13.5)) on prismatic joints along link6 +y / -y, **0..16 mm per side**, position actuated (as before), held at `arm.toolc10.opening_mm / 2` (clamped to 0..32). Finger v2 placement = DESIGN_BRIEF (x_s = y_f - 16.185 - s, y_s = x_f - 13.5, z_s = 25.51 - z_f), SMC -> F = Pos(114.5, -6.5, -36.2) * Rot(90, 0, 0) (g32_build, `G32_MODE holder`). Hull decimation is clamped back into the part bbox (the SMC body hull had grown 3.6 mm). Masses are ESTIMATES (SMC body 0.2 kg, jaw 25 g, finger 20 g, rest as round 2). Optional flap paddle (`--set arm.toolc10.paddle=true`, 3 hull pieces, 42 g not added to the inertia): default OFF, bbox x6 -89.7 mm = 10 mm short of the fingertips.
- **Fingertip** (centre of the two tip faces, the round-2 definition): link6 **(-99.66, 0.80, 81.80) mm** = igus_tool0 (x +99.66, y -0.80, z 29.1) mm (igus_tool0 = link6 rotated pi about z, +52.7 mm along z); finger gap -4.83 / 11.17 / 27.17 mm for total opening 0 / 16 / 32. **Round-2 LEHF20 tip (-115.15, 0.80, 81.85): the LEHF10 tip is 15.49 mm closer to the wrist along the finger axis, same y, z (-0.05 mm).** Cross-check against the npz V5 fingers: V5 tip face x6 = -100.60 mm (F y -99.10), v2 -99.66 mm: **v2 is 0.94 mm shorter** (v2 keeps the old LEHF32 finger bbox exactly: z -66.15 / y -12.5..18.6; V5 is 62.1 mm long); tip centre y, z identical by construction of the same bbox centre (the V5 cradle shape is different: it straddles the stroke centre, so the shapes agree only at the tip plane, not in plan). The planner's own `FINGER` (make_real_demos) = (-96.8, -25.9, 81) mm: x / z within 3 mm / 0.8 mm of the LEHF10 tip (18 mm off the LEHF20 tip), y 27 mm off (unexplained).

### 2. Keyframes (`runs_r3/check_keyframes_lehf10.txt`, `tool_keyframe_check_lift-*.txt`): the wrist is 3-4 cm inside the lid plane at the taught keyframes for EVERY box placement, if the arm base is at lift -0.2003
Max overlap with the closed lid stack (mm; per group; fingers / jaws + SMC body / link6; ready, insert, twist, push2): demo pose 0 / 29 / 41, 0 / 28 / 38, 10 / 3 / 33, 12 / 26 / 43; `box_pose_before` 0 / 26 / 39, 0 / 24 / 38, 10 / 3 / 32, 2 / 26 / 41; meta (0001) 11 / 32 / 42, 10 / 24 / 42, 10 / 3 / 29, 12 / 25 / 42 (with the base shift 9 / 23 / 42, 12 / 26 / 41, 13 / 0 / 29, 9 / 23 / 37); head-image pose 0 / 28 / 42, 0 / 31 / 38, 10 / 3 / 31, 0 / 0 / 43. The tool tip (TCP in Body) is 10.7 / 10.5 / 5.8 / 8.9 cm below the lid plane (ready / insert / twist / push2). Tool C LEHF10 changes only the finger part (-1.6 cm vs LEHF20), not this.
**Lift hypothesis (new, tested):** `relift` in the demo yaml re-expressed the taught joints at `lift_joint` -0.11 -> -0.2003 ("joints unchanged"): the whole arm 9.03 cm lower relative to the same joints. With the base 9.03 cm HIGHER (`--set arm.lift=-0.11`, equivalently the box 9 cm higher) **link6, holder, jaws / SMC body have ZERO overlap with the lid stack at all 8 keyframes for the demo pose, `box_pose_before`, meta and the head-image pose (link4 / link5 / motor5: 6.5 mm at push2_low, 2.8 mm for the image pose, 0 elsewhere), and only the fingers touch the lid stack: 10 / 9 mm at ready / insert, 1 mm at push2, 11-14 mm at push2_low (image pose: ready / insert only)**; the fingertip sits 1.7 / 1.5 cm below the lid plane at ready / insert, +3.2 cm (twist), +10.6 (push1), +0.1 (push2), -2.9 (push2_low): i.e. "finger at the seam, insert, twist, lift, push" - the pattern one would expect for a closed lid. Tool geometry and box pose do not change this, the 9 cm does. Whether the real lift column was at -0.11 (the demo was taught there) or at -0.2003 is unknown; the real `lift_joint` is not in the episode logs.

### 3. Replays (5 real episodes, crush off, untaped, corrected lids, tool_c_lehf10, opening 20 mm = round-2's value; `runs_r3/results_r3_batch1.md`)
a = `meta.json` pose (`main`), b = meta + right-base shift (+15 mm x, +3 mm z, `calib`), c = head-image pose (`imgpose`, y/yaw fitted in round 2), d = `box_pose_before` (0.009, -0.6135, 90.0). Lift -0.2003 (as round 2). **No run reaches 60 deg; best final LidFront 17-18 deg (d), every episode.** Table in the same format as round 2 plus the max of the other flaps (final / max LidFront):

| run | final / max LidFront deg | max LidBack / LidRight / LidLeft | peak F arm max / sum N | max pen mm | tunnelled | tracking err max (free) mrad | carton shift mm / yaw deg | torque sat. |
|---|---|---|---|---|---|---|---|---|
| 0001 a main | -0.2 / -0.1 | 0.3 / -0.1 / -0.1 | 106 / 236 | 3.8 | YES | 190 (1.38) | 208 / -14.2 | 1.00 |
| 0002 a main | -0.1 / 0.1 | -0.0 / -0.1 / -0.1 | 91 / 222 | 3.9 | YES | 188 (1.79) | 186 / -7.1 | 1.00 |
| 0003 a main | 0.8 / 14.5 | 1.0 / 4.4 / 0.9 | 92 / 264 | 3.4 | YES | 184 (6.88) | 192 / -2.9 | 1.00 |
| 0004 a main | -0.1 / 4.8 | 0.8 / -0.1 / -0.1 | 91 / 226 | 3.4 | YES | 190 (1.39) | 180 / -2.7 | 1.00 |
| 0006 a main | -0.1 / 4.7 | 1.1 / -0.1 / -0.1 | 86 / 229 | 3.4 | YES | 188 (1.93) | 178 / -2.5 | 1.00 |
| 0001 b calib | -0.1 / -0.1 | 0.3 / -0.1 / -0.1 | 84 / 233 | 3.7 | YES | 182 (1.18) | 173 / -0.3 | 1.00 |
| 0002 b calib | -0.2 / 4.6 | 0.6 / -0.1 / -0.1 | 66 / 286 | 3.5 | YES | 191 (1.56) | 131 / 21.3 | 1.00 |
| 0003 b calib | -0.1 / 2.5 | -0.1 / -0.1 / -0.1 | 92 / 223 | 3.4 | YES | 185 (1.68) | 187 / -7.1 | 1.00 |
| 0004 b calib | -0.1 / -0.1 | 0.1 / -0.1 / -0.1 | 93 / 226 | 3.4 | YES | 185 (1.90) | 164 / -5.3 | 1.00 |
| 0006 b calib | -0.1 / -0.1 | 0.8 / -0.1 / -0.1 | 88 / 225 | 3.5 | YES | 183 (1.24) | 178 / -3.4 | 1.00 |
| 0001 c imgpose | 14.7 / 15.7 | 1.6 / 0.1 / -0.1 | 119 / 352 | 3.0 | no | 207 (1.18) | 287 / -0.2 | 1.00 |
| 0002 c imgpose | -1.6 / -0.1 | 11.4 / -0.1 / -0.1 | 104 / 270 | 3.6 | YES | 188 (2.61) | 133 / 34.0 | 1.00 |
| 0003 c imgpose | **-31.5 (printed 328.5 / 339.7: the angle wrap of `opening_angle_deg`, NOT an opening; the flap is pushed INTO the box)** | 37.3 / 7.0 / -0.1 | 241 / 1249 | 3.0 | no | 276 (1.03) | 276 / -13.6 | 1.00 |
| 0004 c imgpose | -2.3 / -0.1 | 13.0 / 3.2 / -0.1 | 101 / 260 | 3.0 | no | 191 (5.85) | 177 / 38.8 | 1.00 |
| 0006 c imgpose | -2.3 / -0.1 | 12.0 / 1.8 / -0.1 | 97 / 245 | 3.0 | no | 187 (1.08) | 126 / 32.6 | 1.00 |
| 0001 d before | 17.4 / 18.2 | 0.4 / -0.1 / 3.6 | 60 / 243 | 3.0 | no | 207 (1.18) | 254 / 4.7 | 1.00 |
| 0002 d before | 17.1 / 17.8 | -0.1 / 0.2 / -0.0 | 71 / 294 | 3.0 | no | 200 (1.56) | 288 / 0.5 | 1.00 |
| 0003 d before | 17.9 / 18.5 | -0.1 / 2.0 / -0.1 | 74 / 256 | 3.0 | no | 200 (1.03) | 307 / -2.7 | 1.00 |
| 0004 d before | 18.0 / 18.5 | -0.0 / 2.7 / -0.1 | 86 / 410 | 3.1 | YES | 200 (0.94) | 309 / -2.5 | 1.00 |
| 0006 d before | 18.0 / 18.6 | -0.0 / 2.8 / -0.1 | 84 / 410 | 3.0 | YES | 198 (1.08) | 309 / -2.4 | 1.00 |

Extra runs (not asked for, all 5 episodes): `runs_r3/results_r3_batch2_lift.md` = the same with **lift -0.11** at d / a / c: forces drop to 24-30 N (a, d; 62 N in 0003 d), tracking error ~50 mrad (still saturating the torque limit in the table's last column), no tunnelling except 0003 d; final LidFront d 16.1 / 8.6 / 11.3 / 14.9 / 14.7, a 14.0 / 15.4 / 15.3 / 14.0 / 15.3, c 9.8 / -0.2 / -0.1 / -0.1 / -0.2 (LidBack 11-19 deg there). Still **no opening** (<= 17.3 deg). `batch3_pin` (box "pinned" by table friction 5, d, both lifts) is INEFFECTIVE: carton shift stays 90-330 mm (peak push 90-150 N against a 0.5 kg box: friction cannot hold it); it only shows that the box is not held in any run. `batch4_open` (opening 8 / 32 mm, 0001, d): at lift -0.2003 8 mm gives the same 17.4 / 18.1 deg as 20 mm, 32 mm gives -0.1 / 3.3 deg; at lift -0.11 8 and 32 mm both give 16.1 deg (= 20 mm): the jaw opening is not what decides the result (the inferred 20 mm is therefore uncritical, the image comparison to the real wrist frame stays inconclusive: the sim camera pose is assumed).

### 4. Opening >= 60 deg
None. Side-by-side head / wrist images (each episode's own frame indices) for the closest runs: `runs_r3/compare/compare_real_0001_{before,imgpose,main}_{a,b}.jpg`, `compare_real_0003_{before,imgpose}_*`, and for lift -0.11 `compare_lift/`. The sim wrist camera is still the round-2 ASSUMED pose (not moved to the LEHF10 Yahboom camera position in the npz).

### 5. Findings
1. The gripper change by itself does not open the lid: LEHF10 vs LEHF20 at the same placements: a / b final LidFront ~0 vs 5-9 deg, forces 66-106 N vs 79-97 N, same blockage (torque saturation 1.00), same tunnelling flag.
2. The placement closest to the head images in yaw (d, yaw 90 deg, x 0.009 as in the image fits, y -0.6135) is the only one that lets the arm engage LidFront consistently without shoving the box (17-18 deg final, 5/5 episodes). The head-image fit of round 2 has the SAME x (0.0091) and yaw (90.9) as `box_pose_before` and differs only in y by 9.7 cm: x / yaw agreement suggests `box_pose_before` and the image fit describe one placement, and the y difference is a head-camera depth / intrinsics error (assumed 94 deg HFOV) or a real 10 cm shift; the sim cannot tell.
3. The most striking mismatch is the vertical one (section 2): with the arm base 9 cm higher, the keyframes become geometrically consistent with a closed lid. Even then the sim does not open the flap (8-17 deg), and the box slides 10-30 cm in every run; there is no fixture in the sim (the real box may be held by a holder / stop, unknown).
4. What `right_front_cell.yaml` implies: `box_pose` (0.01549, -0.60316, 89.83) in the cell yaml was written by `set_lift.py` from `--box` on 2026-10-26 and "ASSUMES the box stood there when this demo was taught", with `box_pose_before` (0.009, -0.6135, 90.0) as the previous value. Both have yaw 90 like the head images. `real_from.box_pose_from` = the friend's `real_right_front_fixed.yaml` box_pose [-0.079, -0.6209, 37.96] "measured with cam_calib.yaml through thu_calib.yaml": the episodes' `meta.json` poses (35.5-38.2 deg, -0.066..-0.030 / -0.642..-0.619) are of this family (the same 37.96-deg / (-0.08, -0.62) cluster), i.e. the perception -> `box_pose` chain of the friend's calibration (the 126.7 deg camera-to-robot rotation in `thu_calib.yaml`), not a place our box stood. Together with round 2's finding that the five meta poses are the image poses rotated by 52 deg: the 37.96-deg values are most likely a frame / calibration artefact carried over from the friend's cell, and the planner retargeted the real arm to it. `retip` (tip_delta 0 / 0.5 / 0 cm, joints re-solved so the NEW fingertip is where the OLD one was) means the taught keyframes refer to the fingertip of the old finger, 0.5 cm different from this one.

## Iteration 10 (round 4): kinematic diagnosis, box hold (`scene.carton_hold`), replays at lift {-0.11, -0.2003} x hold {fixture, weld_bottom}
Question: the two untested hypotheses together - (1) the arm lift was -0.11, not -0.2003 (relift note in `right_front_cell.yaml`), (2) the real box did not slide. Everything is sim; nothing was tuned to force an opening.
New / changed: `kin_diagnosis.py` (+ `kin_scan.py`, `plot_kin.py`): FK-only play of the recorded joints against a static closed carton; `carton_model.py` (`carton_hold`, `fixture_xml`, weld connects, `info["bottom_ring"]`),
`config/carton.yaml` (`scene.carton_hold: none` DEFAULT + `scene.hold.*`), `replay_episode.py` (`--hold`, summary keys `carton_hold`, `arm_lift_m`, `carton_max_dz_mm`), `run_r4.sh`, `summarize_r4.py`, `test/test_carton_hold.py` (7 tests). Full suite: 52 passed (45 + 7 new, `tests_r4_final.log`).
Placements as in round 3: **d** = `box_pose_before` (0.009, -0.6135, 90), **c** = the head-image fit of the episode (y -0.475..-0.516). Tool = `tool_c_lehf10`, opening 20 mm, crush off, untaped, corrected lids, torque limits 60/60/60/25/25/25 N*m.

### 1. Kinematic diagnosis (task 1; `runs_r4/kin/`, `kin_diagnosis.py`)
Joints of every episode played through the FK, box static and closed, no dynamics. Box frame = Body frame; height dz = fingertip (centre of the two finger-tip faces) above the closed lid top (world 1.0316 m); s = distance from the free edge of
LidFront (the far major flap, free edge at Body X = -3 mm, hinge at X = -144.5 mm, flap depth 141.5 mm) toward the hinge (s < 0 = over the near flap); lid stack = major + minor flap, bottom at dz = -12.3 mm. "Engaged at the seam" = |s| < 15 mm, dz -15 .. +4 mm, over the flap's length.
"Sweep" = after an engagement, the tip stays within the flap's radius about the hinge (r <= 156 mm) and its polar angle theta about the hinge is the angle a flap resting on the tip would have.

| combo (all 5 episodes) | tip at the seam, at lid level | sweep theta max | tip path | parts overlapping the closed box (max mm) |
|---|---|---|---|---|
| **d, lift -0.11** | **yes, 4-25 steps in every episode (closest approach s = 0 +- 4 mm, dz -3 .. -10 mm, 2 of 5: dz +4..+7)** | **171-179 deg** in all 5 | comes in from above over the NEAR flap, dips 10-14 mm into the lid stack at s = -48 .. 0, returns to the seam at lid level, then rises and moves to -X on an arc r = 85-120 mm about the hinge (theta 5 -> 88 deg in 6 s) and past vertical to 170+ deg (= the far flap folded back, what the last real head frames show) | fingers 11-12, link4/5/motor5 12-18 (LidFront / LidBack / LidRight), link6 0, jaws 0, SMC body 0, tool holders 0 |
| d, lift -0.2003 | never (0 steps) | -- | tip 81-100 mm BELOW the lid top (inside the closed box) at the closest approach, 9-23 % of the steps inside the box volume | fingers 14-16, jaws 8-13, SMC body 34, link6 44, link4/5/motor5 47, other links 25 |
| c, lift -0.11 | never | -- | closest approach s = +49 .. +75 mm over LidFront (5-7 cm from the free edge, dz -12): the tip passes beside the seam | fingers 11, link4/5/motor5 12-18 |
| c, lift -0.2003 | never | -- | 100+ mm inside the box | as d, lift -0.2003 |

Plots: `runs_r4/kin/traj_real_000N_4combos.png` (top view + side view of the fingertip, 4 combos per episode; 0001 has the finger silhouettes every 2 s). Per-step CSV / JSON: `runs_r4/kin/real_000N_{d,c}_lift{-0.11,-0.2003}.{csv,json}`, table `kin_summary_all.json`.
**Answer: only lift -0.11 at placement d is geometrically capable of opening the flap** - the recorded motion is then "fingertip into the seam at lid level, up and outward along the circle of the flap about its hinge, past 90 deg" for all 5 episodes, with no part of the wrist body (link6, jaws, SMC body, tool holders) touching the lid; at -0.2003 the fingertip is 8-10 cm inside the closed box and link6 / the SMC body 3-4 cm inside the lid plane, at c the tip misses the seam by 5-7 cm.
Sensitivity (`runs_r4/kin_scan/`, 0001, lift -0.11): box shifted along Body X (world y) by -2 .. +4 cm still engages (sweep 166-179 deg), -4 cm does not (the closest approach is 21 mm on the near-flap side of the seam, at dz +7); shifts along the hinge (world x) +-4 cm and yaw +-5 deg change nothing; lift -0.12 still works, **-0.13 and below do not** (the tip goes 25+ mm below the lid stack at the seam; link6 touches the lid from -0.14, the SMC body from -0.17).
So the geometry fixes the lift to -0.11..-0.12 (+-1 cm) and the box to within ~2 cm of d along Body X (+-4 cm along the hinge), if the fingertip was supposed to hook the seam. It does not say the flap opens: see 3.

### 2. Box hold (task 2): `scene.carton_hold: none | fixture | weld_bottom` (default `none`: the XML / model is unchanged, test `test_default_is_none_and_changes_nothing`)
`fixture` = 4 rigid rails (world boxes, contype 8 / conaffinity 0: collide with the carton flexes only, not with the arm) around the bottom edges, `scene.hold.fixture_height` 6 cm, 2 cm thick, 0.5 mm clearance to the outer skin: no sliding, no yaw; the box can still lift out of the rails or tip over them (measured: carton lifts 13-81 mm in the runs).
`weld_bottom` = every bottom-edge vertex (bottom panel rim + the 4 wall bottom rows, 60 vertices at the default 3 cm mesh) pinned to its initial world position by a stiff translation-only connect (the fold solref / solimp): nothing slides, yaws or lifts (shift <= 1 mm, dz 0 in all runs). Tests: 12 N pushed for 0.4 s on the lower 10 cm of the walls moves the free box > 10 cm, the fixture < 3 mm, the weld < 0.5 mm; 10 N upward lifts the fixture-held box > 1 cm and not the welded one; the rails stand on the table with the configured clearance; invalid mode raises; all three modes build in the arm scene.
Neither mode is a model of a real holder: a 6 cm rail does not stop the box from tipping when pushed high, and the weld also pins the walls' bottom edge against bending.

### 3. Replays (task 3; `runs_r4/batch1`, `results_r4_batch1_holds.md`): 5 episodes x lift {-0.11, -0.2003} x hold {fixture, weld_bottom} at placement d = 20 runs
Columns as round 3 (+ hold, lift, carton max dz); "final / max LidFront" in deg (a value near 340 would be the angle wrap = pressed into the box, none here); torque sat. = peak |tau| / limit (number of saturated 4 ms steps).
No run reaches 60 deg; one reaches 45 (47.8, see below). Table (final / max LidFront; max LidBack; peak arm force max / sum; max pen; tunnelled; tracking err max (free); carton max shift / dz; torque sat.):

| run | final / max LidFront | max LidBack / Right / Left | peak F max / sum N | pen mm | tunnelled | tracking err max (free) mrad | carton shift mm / dz mm | torque sat. (steps) |
|---|---|---|---|---|---|---|---|---|
| 0001 lift -0.11 fixture | -0.1 / 6.2 | 3.3 / 1.4 / 0.0 | 28 / 173 | 1.5 | no | 49 (3.2) | 11 / 19 | 1.00 (227) |
| 0001 lift -0.11 weld | -0.1 / -0.1 | 11.9 / -0.1 / -0.1 | 66 / 161 | 3.0 | no | 51 (5.0) | 0 / 0 | 1.00 (273) |
| 0001 lift -0.2003 fixture | 22.9 / 27.7 | 2.8 / 13.6 / 4.0 | 97 / 460 | 4.5 | YES | 212 (1.2) | 21 / 47 | 1.00 (5451) |
| 0001 lift -0.2003 weld | 1.1 / 1.1 | 1.2 / -0.1 / -0.1 | 103 / 486 | 4.6 | YES | 213 (158) | 1 / 0 | 1.00 (5264) |
| 0002 lift -0.11 fixture | 35.6 / 43.2 | 10.1 / 2.0 / 1.2 | 58 / 189 | 3.0 | no | 47 (4.4) | 4 / 13 | 1.00 (272) |
| 0002 lift -0.11 weld | 36.5 / 44.1 | 6.8 / -0.1 / -0.1 | 60 / 154 | 3.0 | no | 49 (10.4) | 0 / 0 | 1.00 (332) |
| 0002 lift -0.2003 fixture | 12.8 / 20.0 | 1.9 / 9.5 / 3.6 | 100 / 470 | 3.9 | YES | 208 (164) | 33 / 81 | 1.00 (5585) |
| 0002 lift -0.2003 weld | 20.7 / 26.0 | 0.5 / -0.1 / -0.1 | 110 / 476 | 4.6 | YES | 209 (170) | 1 / 0 | 1.00 (5540) |
| 0003 lift -0.11 fixture | -0.1 / 6.2 | 3.7 / -0.1 / 1.4 | 41 / 239 | 1.9 | no | 45 (19.2) | 10 / 20 | 1.00 (414) |
| 0003 lift -0.11 weld | -0.1 / -0.0 | 18.7 / -0.1 / -0.1 | 197 / 474 | 2.2 | no | 47 (35.5) | 0 / 0 | 1.00 (367) |
| 0003 lift -0.2003 fixture | 33.2 / 41.4 | 3.9 / 4.8 / 0.7 | 140 / 383 | 3.1 | YES | 212 (203) | 8 / 27 | 1.00 (5665) |
| 0003 lift -0.2003 weld | **39.8 / 47.8** | 0.5 / -0.1 / -0.1 | 159 / 513 | 3.0 | YES | 224 (205) | 1 / 0 | 1.00 (5560) |
| 0004 lift -0.11 fixture | -0.1 / 5.2 | 12.7 / 2.0 / 0.3 | 63 / 155 | 3.1 | YES | 49 (4.2) | 9 / 18 | 1.00 (260) |
| 0004 lift -0.11 weld | -0.1 / -0.0 | 11.1 / -0.1 / -0.1 | 58 / 164 | 3.0 | no | 51 (9.3) | 0 / 0 | 1.00 (286) |
| 0004 lift -0.2003 fixture | 0.2 / 2.0 | 2.9 / 4.5 / -0.1 | 128 / 559 | 3.6 | YES | 215 (172) | 8 / 17 | 1.00 (5395) |
| 0004 lift -0.2003 weld | 35.0 / 42.2 | 2.7 / 1.6 / -0.1 | 105 / 456 | 3.6 | YES | 216 (176) | 1 / 0 | 1.00 (5246) |
| 0006 lift -0.11 fixture | -0.1 / 4.4 | 7.8 / 1.1 / 0.2 | 48 / 228 | 2.5 | no | 47 (18.4) | 8 / 18 | 1.00 (208) |
| 0006 lift -0.11 weld | -0.1 / -0.1 | 21.4 / -0.1 / -0.1 | 95 / 231 | 3.0 | no | 49 (20.1) | 0 / 0 | 1.00 (222) |
| 0006 lift -0.2003 fixture | 31.7 / 39.5 | 1.9 / 6.0 / -0.1 | 132 / 568 | 3.6 | YES | 212 (185) | 11 / 28 | 1.00 (5414) |
| 0006 lift -0.2003 weld | 6.0 / 11.4 | 0.6 / -0.1 / -0.1 | 156 / 602 | 3.6 | YES | 214 (194) | 1 / 0 | 1.00 (5279) |

The placement c run asked for "if the best combo differs" was NOT made: the best combo of task 1 (d, lift -0.11) is placement d, and c misses the seam in every episode (kinematics, section 1).
Reading:
- **Holding the box does not make the flap open.** At the geometrically consistent combo (d, -0.11) the final LidFront is -0.1 deg in 8 of 10 runs and only 0002 gets 36 deg final / 43-44 max (fixture and weld alike); the arm no longer shoves the box (shift 0-11 mm, 0 for the weld), forces are 28-66 N (one 197 N), no tunnelling except 0004 fixture (3.1 mm vs 3.0).
  What happens in the sim at that combo (0001 / 0002 replay.csv): at t = 16-18 s (0001) the fingertip arrives at lid height (Body z 0.150-0.152 vs lid top 0.1544), pushes with 20-26 N on the top of the lid, is blocked (tracking error 40-50 mrad, drive at 45-57 % of the torque limit), then the recorded path withdraws and sweeps upward without having entered the seam. The kinematic play wants the tip 5-14 mm inside the lid stack at the seam; in the sim the ~3 cm wide finger cannot get into the 6 mm seam gap, it rides on the lid and the board does not yield.
  0002 (36 deg final, 44 max) is NOT a finger opening either: LidFront rises at t = 42-45 s while the gripper force is 0 and the tool tip is at Body X -0.19 .. -0.24 m, i.e. beyond the hinge (-0.1445) beside the box; only arm links (4-35 N, link4/5/motor5) touch the flap, which they lift by 44 deg and which then falls back to 36.
  The only flaps that open at (d, -0.11) are LidBack (7-21 deg, 12-21 in 4 runs) - pushed by link4/5/motor5 which overlap the near lid by 12-18 mm in the kinematic play.
- **The best run overall (0003 weld, lift -0.2003: 47.8 / 39.8) and 3 of the next 6 are at lift -0.2003** (0004 weld 42.2, 0003 fixture 41.4, 0006 fixture 39.5; the others are 0002 at -0.11: 44.1 / 43.2) - but there the wrist / SMC body / link4-6 are 3-4 cm inside the closed lid plane (section 1), every run is flagged tunnelled, the tracking error is 210-220 mrad with ~5300-5600 saturated steps, and the flap angle appears at t = 36-40 s when the gripper force is 0 and an arm link is the only contact (0003: LidFront -2 deg -> 17 -> 47.8 deg between 36 and 40 s, then 39.8 final). Treat these as the arm links shoving the board aside, NOT as a fingertip-driven lid opening.
- Hold effect at -0.2003: fixture vs weld give different answers per episode (0001: 22.9 vs 1.1; 0004: 0.2 vs 35.0) i.e. chaotic jamming, not a trend.
- Box shift: fixture 4-33 mm (the box compresses the 0.5 mm clearance + skin and tips: dz 13-81 mm), weld 0-1 mm: the hold does what it is meant to.

Extra diagnostics (not asked for, all (d, -0.11, weld_bottom) unless said; tables `results_r4_batch2_*`, `batch3`, `batch4`):
- **Arm links as ghosts, only the tool collides** (`arm.collision=gripper`, 5 episodes): LidFront -0.1 deg final, max <= 0.3 in all 5; LidBack also 0; forces 24-33 N (0001-0003), tunnelled in 0004 / 0006 (3.9-4.3 mm, 81-92 N); torque saturation only in 0004. At lift -0.2003 the same tool-only runs: also 0 deg (-0.2 .. 0.3), forces 88-113 N, all tunnelled. => at no tried lift does the tool alone open the flap; the LidBack and 0002's partial LidFront opening come from the links.
- **Wider seam** (`carton.flap_gap` 20 mm instead of 6 mm; the real 0003 / 0006 images show a 1-2 cm gap; 5 episodes): LidFront max <= 0.8 deg in all 5 (final -0.1 .. -0.2), LidBack 8-21 deg; worse than the 6 mm gap for 0002 (44 -> 0.8). Not a remedy.
- **Smaller time step** (remedy for the tunnelling flag; `sim.timestep` 0.004 -> 0.002, 2x slower): 0002 d -0.11 weld (the best combo): 36.7 / 44.2 vs 36.5 / 44.1 (peak 60 N, pen 3.0 mm, tunnelled no, both) ; 0004 d -0.11 fixture (the one tunnelled run at that combo): pen 3.1 mm, still tunnelled, LidFront -0.1 / 5.3 vs -0.1 / 5.2, LidBack 12.2 vs 12.7. The step size is not the cause of the flag or of the result; the margin was not tried.

### 4. Side-by-side images (task 4; `runs_r4/compare/`, rows real head / sim head / real wrist_right / sim wrist with the ASSUMED wrist camera pose, each episode's own frame indices)
`compare_real_0001_d_lift-0.2003_fixture_{a,b}.jpg` = best run of 0001 (27.7 deg); also 0001 at the physically consistent combo `..._d_lift-0.11_{fixture,weld_bottom}_*`, 0002 `..._d_lift-0.11_weld_bottom_*` (best at that combo, 44 deg), and the one run that reached 45 deg, `compare_real_0003_d_lift-0.2003_weld_bottom_{a,b}.jpg` (47.8 max / 39.8 final; arm links, see above). Video (<= 3 kept): 0001 runs and the 0003 run.
For 0001 at (d, -0.11, weld) the sim wrist view at step 202 shows the fingers over the seam on the lid, like the real wrist frame; at step 303 the real wrist shows the "67" label close-up with the fingers beyond the lid edge, the sim fingers are above the lid; the sim head view shows the arm approaching the box like the real one (the wrist camera pose is assumed).

### 5. Findings / what this changes
1. Kinematics select (lift -0.11..-0.12, placement d +-2 cm along Body X): the recorded joint path is a seam-hook-and-sweep motion for all 5 episodes there, and not at -0.2003 or at the head-image pose c. This is the strongest evidence in 4 rounds that the taught joints belong to lift -0.11 and to a box near d, i.e. that the 9 cm and the 52-deg meta-pose problems are real.
2. Dynamically the sim still does not open the lid at that combo, with the box held rigidly (fixture or weld). Remaining differences (not testable here): the real fingers entering a seam that the sim does not let them into (clear tape remnants, gap, board softness / yield at the free edge, finger friction); the sim's lid stack is 12.3 mm (2 x 6 mm board, real 2 x 5 mm); the arm's links do touch the near lid in the sim (12-18 mm overlaps of coarse USD primitives) and are what saturates the drives there (tool-only runs 0001-0003: peak 0.61 of the limit, 0 saturated steps; with the links 1.00 and 220-410 saturated steps); the limits themselves are assumed.
3. Hold is not what blocks the opening: at (d, -0.11) round 3's free box reached final LidFront 8.6-16.1 deg (box dragged 10-30 cm), the held box gives -0.1 deg in 8 of 10 runs (0002: 36, by the links). So rigid holding did not help and, if anything, removed a compliance that let the tool ride into the seam; round 3's 8-16 deg were small flap flicks, neither run opens the lid.

### Known gaps / mismatches (iteration 10)
- The kinematic engagement tests use the tip-face centre and a fixed lid state; finger-edge hooking of a lifted lid edge is not resolved by it (the fingers are ~3 cm wide, the tip centre is not the leading edge).
- `fixture` rails are 6 cm high and cannot stop tipping; real holder unknown. `weld_bottom` pins the walls' bottom edge, which also removes bottom-edge bending.
- Arm link collision primitives are the coarse USD ones (12-18 mm overlaps at the seam at lift -0.11); torque limits are assumed; the wrist camera pose is assumed; the lift and the real box pose remain unmeasured.
- Round-4 runs are single runs (no noise); 0002's 44 deg is the only partial opening and depends on one contact event.

## Iteration 11 (round 5): closed gripper (`arm.toolc10.jaw_mode`), closed-prong kinematics, 37 replays at (d, lift -0.11), why the sim flap does not open and what makes it open
Operator (2026-11-19): **the gripper was ALWAYS CLOSED during the flap demos** (rounds 1-4 held the jaws at 20 mm). Everything is sim; nothing was tuned toward a target: each changed parameter is named, argued and swept below.
New / changed: `arm_model.py` (`jaw_mode`, `jaw_grip_force_n`, `jaw_touch_q`, `prong_geometry`, `slice_convex`, `arm.collision: forearm_ghost`), `config/carton.yaml` (`arm.toolc10.{jaw_mode: closed, grip_force_n: 10, jaw_couple: true}`, `carton.flap_edge_lift`, `carton.flap_wall_collision`, comment on `flap_gap`),
`carton_model.py` (edge lift, flap-wall collision switch), `replay_episode.py` (prong / board contact bookkeeping, `contacts.jsonl`, new summary keys), `kin_prong.py`, `contact_report.py`, `flap_press_test.py`, `summarize_r5.py`, `run_r5.sh`, `test/test_r5_closed_jaw.py` (10 tests; the round-3/4 tool tests now pin `jaw_mode: hold_opening`).
Full suite: **62 passed** (52 old + 10 new, `tests_r5_final.log`).

### 1. Closed gripper (task 1)
- `arm.toolc10.jaw_mode: hold_opening | closed` (**round-5 default `closed`**; `tool_c_lehf20` / `xeg32` keep the old behaviour). Closed = both jaw position actuators commanded to 0 with `forcerange` = +-`grip_force_n` (default **10 N**, operator: "a few N to ~14 N"), so the actuator saturates and presses the two finger pads together (they touch at q = 2.415 mm per side = 4.83 mm total opening, `jaw_touch_q`). The two fingers did not collide with each other before (all arm geoms are contype 8 / conaffinity 0); in closed mode finger_0 gets conaffinity 16 and finger_1 contype 24, so exactly that pair collides (tested: nothing else changes). `jaw_couple: true` adds a soft joint equality q_jaw1 = q_jaw2 (the LEHF drives both jaws from one motor; ASSUMPTION about the real mechanism).
- Tests (`test_r5_closed_jaw.py`, coarse mesh): pads in contact, gap 0.00 mm, finger-finger normal force 10.0 N (4 N and 14 N configured: within 6 %), jaw drives saturated at -10 N; a 30 N side load across the jaws (+-, 0.8 s each way) on the prong keeps the gap < 0.1 mm and the pads pressed (> 5 N); hold_opening gives the old model unchanged (no finger collision, no equality, hold = 10 mm). Without `jaw_couple` a side load would push both jaws sideways by the 2.4 mm pad offset until the joint limit (not tested, argued only).
- In the 37 replays the gap between the pads stayed -0.0011 .. -0.00008 mm in every run (`jaw_gap_mm_range_during_run`), the finger clamp force 9-16 N in quiet phases and up to 23-39 N in the impacts of the opening runs (`finger_clamp_force_N_range`; 2.7 N minimum in 0004 where the tip is jammed).
- **Prong width / thickness at the tip** (`runs_r5/prong_closed.json`, `prong_open20.json`; sections of the convex collision pieces in the link6 frame, x6 = tip + depth; the fingers point along link6 -x, jaws spread along link6 y): closed, pads touching:

| depth behind the tip face | width along link6 y (two pads side by side) | thickness along link6 z |
|---|---|---|
| 1 mm | **27.8 mm** | **37.0 mm** |
| 2 mm | 29.9 | 37.0 |
| 5 mm | 35.9 | 37.0 |
| 10 mm | 47.1 | 32.7 |
| 15 mm | 61.9 | 26.3 |
| 30 mm | 62.2 | 21.4 |

The tip face is 27.8 x 37 mm (each finger pad 13.9 mm); minimum width over all in-plane directions at 1 / 2 / 5 mm behind the tip: 27.8 / 29.8 / 35.5 mm (rotating calipers). The same fingers open 20 mm (rounds 1-4) were 43 mm wide at 1 mm: closing them narrows the prong by 15 mm but it stays 28 mm in its narrowest direction.

### 2. Kinematic re-check with the closed prong (task 2; `runs_r5/kin/`, `kin_prong/`, `kin_prong.py`)
The tip (centre of the two tip faces) does not depend on the opening, so the tip path is the round-4 one (d, -0.11: 18 / 25 / 17 / 4 / 10 steps engaged at the seam, closest approach s = -0.1 / -0.8 / 0.3 / -3.9 / 0.4 mm, dz -5.2 / -9.8 / -3.0 / +6.9 / +3.6 mm, sweep 179 / 171 / 172 / 176 / 177 deg; tip minimum dz -25 mm). What changes is the silhouette: plots `kin/traj_real_000{1,2}_closed_d_lift-0.11.png` (round-4 style, closed-prong silhouettes every 2 s) and `kin_prong/seam_section_real_000N.png` (the prong cut by the plane normal to the seam through the tip, against the boards for clear seam gaps 0 / 6 / 12 mm).
**Does the closed prong fit the 6 mm seam gap? No, not by a factor 5-7.** At the closest approach the prong stands almost vertically, finger axis pitch -84 / -86 / -83 / -79 / -81 deg (pointing down, + up), jaw axis (link6 y) along the seam (Body Y): the prong's extent ACROSS the seam is its link6-z thickness (37 mm at the tip face, tilted) plus the tilt: section X range -24 .. +19 mm (43 mm) in 0001, -24 .. +20 mm (0002), -25 .. +19 mm (0003), -21 .. +26 mm (0004), -25 .. +21 mm (0006). Overlap of the section with the two 6 mm boards at the closest approach (mm2, clear gap 0 / 6 mm): 0001 LidFront 76 / 76, LidBack 111 / 95; 0002 109 / 109 and 104 / 96; 0003 34 / 33 and 82 / 72; 0004 and 0006 none (the tip is 4-7 mm ABOVE the lid there). The prong is 28-37 mm thick in every direction and the seam is 0 mm (sim as-is) or 6 mm (nominal) wide: **it cannot enter the seam; both flap edges have to move out of its way** (the boards must yield by ~5 mm at the seam, the near flap by up to 15 mm at the deepest dip, 0001 t = 17.5 s, tip dz -15 mm at s = -17 mm, finger pitch -88 deg).
**Which way it hooks:** it comes down from above onto the NEAR flap (LidBack, X > 0), vertical, 1-4 cm from the seam (deepest dip 14-36 mm over the near flap), moves toward the seam (-X) while rising and tilting (pitch -84 -> -71 deg over 2 s, i.e. the finger leans toward the hinge), and its -X flank (a flat 37 mm face) meets the free edge of LidFront from the +X side at lid level or 3-5 mm below the lid top (closest approach dz -3 .. -10 mm in 0001-0003); then the tip follows the circle about the LidFront hinge (r 85-120 mm, theta 5 -> 88 deg in 6 s). In the taught path the prong is thus a **pusher against the free-edge face / under the edge's lower corner, not a thin blade slid under the flap**; only the lowest corner of the prong (3-7 mm under the lid top at the closest approach) can be under the board. 0004 / 0006: the prong passes 4-7 mm above the seam top.
Parts overlapping the closed box in the kinematic play (mm, closed prong): fingers 11-13, link4/5/motor5 14-17, other links 3-4, jaw / SMC body / link6 / tool holders 0 (as round 4: the link4/5/motor5 overlap is the reason for the forearm-ghost variant).

### 3. Replays (task 3): 24-run factorial + 13 sensitivity runs; (d, lift -0.11), crush off, untaped, tool_c_lehf10 CLOSED (10 N), torque limits 60/60/60/25/25/25 N*m, each run ~45-57 s of sim
`run_r5.sh`; full tables `runs_r5/results_r5_batch{1,2}.md` (more columns), compact table below. Config names: `fx` = `scene.carton_hold: fixture` (`none` = free box); `g6` = `carton.flap_gap` 6 mm, `g12` = 12 mm; **the clear gap between the board skins is flap_gap - 2 x radius = flap_gap - 6 mm (0 mm at the old 6 mm, 6 mm at 12 mm = the dataset's nominal 6 mm seam; see 4a)**; `full` / `ghost` = `arm.collision` all / forearm_ghost (link4, link5, motor5 do not collide, tool + link6 + rest do); `warpN` = `carton.flap_edge_lift {fmaj+: N mm}`: the free edge of LidFront (the target flap, the far major flap) is lifted N mm above the lid plane (smoothstep over the last 40 mm; roots, creases and LidBack unchanged; the flex's stress-free shape is the warped one), i.e. a WARPED FLAP EDGE, which the head images of 0003 / 0006 show ("far flap's free edge slightly raised"); N is swept 1 / 2 / 3 mm (the task suggested 2-3). `nowallcol` = `carton.flap_wall_collision: false` (no flap <-> wall collision), a diagnostic switch, see 4b. "Prong under LidFront" = the finger / jaw geoms push LidFront UP with > 0.5 N (first time, s); LidBack 340 = -20 deg = pushed INTO the box (angle wrap). Peak prong force = peak sum of the normal forces of the finger / jaw geoms on the carton over the run.

| run | hold | clear gap mm | arm coll. | edge lift mm | final / max LidFront deg | max LidBack / Right / Left deg | peak prong F N | carton shift mm | tunnelled | torque sat. (steps) | tracking err mrad (free) | prong under LidFront (t s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real_0001 fx_g12_full | fixture | 6 | full | 0 | -0 / 6 | 3 / 1 / 0 | 77 | 10 | no | 1.00 (231) | 48 (3.0) | no |
| real_0001 fx_g12_ghost | fixture | 6 | forearm ghost | 0 | -0 / -0 | -0 / -0 / -0 | 77 | 0 | no | 0.59 (0) | 48 (1.2) | no |
| real_0001 fx_g12_ghost_warp3 | fixture | 6 | forearm ghost | 3 | 224 / 227 | 0 / 0 / 0 | 174 | 11 | YES | 1.00 (257) | 67 (1.3) | yes (16.9) |
| real_0001 fx_g6_full | fixture | 0 | full | 0 | -0 / 6 | 3 / 1 / 0 | 75 | 11 | no | 1.00 (227) | 49 (3.1) | no |
| real_0001 fx_g6_ghost | fixture | 0 | forearm ghost | 0 | -0 / -0 | -0 / -0 / -0 | 75 | 0 | no | 0.59 (0) | 49 (1.2) | no |
| real_0001 none_g12_ghost | none | 6 | forearm ghost | 0 | -0 / -0 | -0 / -0 / -0 | 77 | 0 | no | 0.59 (0) | 48 (1.2) | no |
| real_0002 fx_g12_full | fixture | 6 | full | 0 | 33 / 41 | 10 / 2 / 1 | 82 | 4 | no | 1.00 (266) | 44 (4.4) | no |
| real_0002 fx_g12_ghost | fixture | 6 | forearm ghost | 0 | -0 / -0 | -0 / -0 / -0 | 82 | 0 | no | 0.59 (0) | 44 (1.6) | no |
| real_0002 fx_g12_ghost_warp3 | fixture | 6 | forearm ghost | 3 | 141 / 150 | 340 / 1 / 1 | 310 | 61 | YES | 1.00 (1387) | 90 (1.6) | yes (25.4) |
| real_0002 fx_g6_full | fixture | 0 | full | 0 | 36 / 43 | 10 / 2 / 1 | 81 | 4 | no | 1.00 (272) | 45 (4.4) | no |
| real_0002 fx_g6_ghost | fixture | 0 | forearm ghost | 0 | -0 / -0 | -0 / -0 / -0 | 81 | 0 | no | 0.60 (0) | 45 (1.6) | no |
| real_0002 none_g12_ghost | none | 6 | forearm ghost | 0 | -0 / -0 | -0 / -0 / -0 | 82 | 0 | no | 0.59 (0) | 44 (1.6) | no |
| real_0003 fx_g12_full | fixture | 6 | full | 0 | -0 / 6 | 4 / -0 / 2 | 79 | 10 | no | 1.00 (286) | 45 (19.6) | yes (31.8) |
| real_0003 fx_g12_ghost | fixture | 6 | forearm ghost | 0 | -0 / -0 | -0 / -0 / -0 | 79 | 0 | no | 0.59 (0) | 45 (1.9) | no |
| real_0003 fx_g12_ghost_warp3 | fixture | 6 | forearm ghost | 3 | 245 / 248 | 1 / 0 / 0 | 148 | 12 | YES | 1.00 (105) | 66 (3.5) | yes (17.4) |
| real_0003 fx_g6_full | fixture | 0 | full | 0 | -0 / 6 | 4 / -0 / 2 | 78 | 10 | no | 1.00 (312) | 45 (19.2) | yes (31.8) |
| real_0004 fx_g12_full | fixture | 6 | full | 0 | -0 / 5 | 11 / 2 / 0 | 98 | 10 | YES | 1.00 (271) | 48 (5.8) | no |
| real_0004 fx_g12_ghost | fixture | 6 | forearm ghost | 0 | -0 / 0 | -0 / -0 / -0 | 132 | 1 | YES | 1.00 (192) | 56 (1.5) | no |
| real_0004 fx_g12_ghost_warp3 | fixture | 6 | forearm ghost | 3 | 1 / 2 | -0 / -0 / -0 | 132 | 1 | YES | 1.00 (192) | 56 (1.5) | no |
| real_0004 fx_g6_full | fixture | 0 | full | 0 | -0 / 5 | 13 / 2 / 0 | 92 | 9 | YES | 1.00 (260) | 49 (4.2) | no |
| real_0006 fx_g12_full | fixture | 6 | full | 0 | -0 / 5 | 6 / 1 / 0 | 74 | 8 | no | 1.00 (206) | 45 (18.3) | yes (30.3) |
| real_0006 fx_g12_ghost | fixture | 6 | forearm ghost | 0 | -0 / -0 | 1 / -0 / -0 | 74 | 2 | no | 0.59 (0) | 45 (1.1) | yes (30.2) |
| real_0006 fx_g12_ghost_warp3 | fixture | 6 | forearm ghost | 3 | 136 / 140 | -0 / 0 / -0 | 83 | 9 | YES | 1.00 (1211) | 79 (1.1) | yes (17.5) |
| real_0006 fx_g6_full | fixture | 0 | full | 0 | -0 / 4 | 8 / 1 / 0 | 75 | 8 | no | 1.00 (204) | 45 (18.4) | yes (30.3) |
| real_0001 fx_g12_full_warp3 | fixture | 6 | full | 3 | 205 / 208 | 11 / 1 / 1 | 174 | 7 | YES | 1.00 (670) | 113 (1.2) | yes (16.9) |
| real_0001 fx_g12_ghost_nowallcol (flap-wall collision OFF) | fixture | 6 | forearm ghost | 0 | 224 / 228 | 0 / -0 / -0 | 161 | 11 | YES | 1.00 (351) | 67 (1.3) | yes (16.9) |
| real_0001 fx_g12_ghost_warp1 | fixture | 6 | forearm ghost | 1 | 148 / 151 | 1 / 0 / 0 | 173 | 11 | YES | 1.00 (890) | 70 (1.2) | yes (16.9) |
| real_0001 fx_g12_ghost_warp2 | fixture | 6 | forearm ghost | 2 | 223 / 227 | 0 / 0 / 0 | 174 | 11 | YES | 1.00 (300) | 67 (1.4) | yes (16.9) |
| real_0001 fx_g6_ghost_warp3 | fixture | 0 | forearm ghost | 3 | 145 / 149 | 0 / 0 / 0 | 201 | 13 | YES | 1.00 (1110) | 71 (1.2) | yes (16.8) |
| real_0001 none_g12_ghost_warp3 | none | 6 | forearm ghost | 3 | 2 / 7 | -0 / -0 / -0 | 110 | 33 | no | 1.00 (239) | 61 (1.3) | yes (16.9) |
| real_0002 fx_g12_full_warp3 | fixture | 6 | full | 3 | 226 / 228 | 9 / 0 / 1 | 542 | 10 | YES | 1.00 (692) | 91 (1.6) | yes (25.4) |
| real_0002 fx_g12_ghost_nowallcol (flap-wall collision OFF) | fixture | 6 | forearm ghost | 0 | 132 / 149 | 340 / -0 / -0 | 177 | 93 | YES | 1.00 (1314) | 67 (1.8) | yes (25.6) |
| real_0003 fx_g12_full_warp3 | fixture | 6 | full | 3 | 123 / 145 | 26 / 13 / 2 | 216 | 46 | YES | 1.00 (2433) | 128 (1.1) | yes (17.4) |
| real_0003 fx_g12_ghost_warp1 | fixture | 6 | forearm ghost | 1 | 244 / 247 | 1 / 0 / -0 | 147 | 12 | YES | 1.00 (133) | 65 (3.6) | yes (17.4) |
| real_0003 fx_g12_ghost_warp2 | fixture | 6 | forearm ghost | 2 | 245 / 248 | 1 / 0 / -0 | 148 | 12 | YES | 1.00 (122) | 65 (3.6) | yes (17.4) |
| real_0004 fx_g12_full_warp3 | fixture | 6 | full | 3 | 1 / 6 | 11 / 2 / 0 | 99 | 10 | YES | 1.00 (269) | 48 (5.8) | no |
| real_0006 fx_g12_full_warp3 | fixture | 6 | full | 3 | 136 / 140 | 12 / 0 / 1 | 83 | 11 | YES | 1.00 (1805) | 112 (1.1) | yes (17.5) |

Factorial reading (24 runs of batch 1 = flat edge: 5 eps x {fx g12 ghost, fx g12 ghost warp3, fx g6 full, fx g12 full} + 2 x {none g12 ghost, fx g6 ghost}; batch 2 = 13 sensitivity runs):
- **Flat flaps, closed prong, every combination of hold {none, fixture}, seam {clear 0, 6 mm}, arm {full, forearm ghost}: LidFront does not open** (final -0.1 .. 0 deg in 17 of the 19 flat runs, max 0.3-6.3 deg; the two exceptions are 0002 with the full arm, 33 / 36 deg). The prong rides on the near lid (see 4), forces 74-132 N, torque saturation only where the forearm links collide (full) or 0004's jam. 0002 with the full arm (the two exceptions): LidFront 33-36 deg final / 41-43 max, from link4/5/motor5 shoving the flap (prong force on LidFront 14 N, 0 N upward), as in round 4. Seam gap 0 vs 6 mm clear and hold none vs fixture make no difference for the flat flap (identical numbers for none/fixture: the prong never pushes hard enough to move the box).
- **With a 3 mm warped LidFront edge + forearm ghosts LidFront opens in 4 of 5 episodes: final 224 / 141 / 245 / (0004: 1) / 136 deg (max 227 / 150 / 248 / 2 / 140)**; with the **full arm** and the same warp: 205 / 226 / 123 / 1 / 136 deg. Final angles above 180 = the flap rolled past flat and hangs down the outside (the real final frames show ~179 deg, flat). 0004 never opens (the taught tip passes 7 mm ABOVE the seam there, see 2, and the jam there is the same in every variant: 132 N, tunnelled).
- Warp sweep (forearm ghost, 0001): 0 / 1 / 2 / 3 mm -> -0.1 / 148 / 223 / 224 deg; (0003): 1 / 2 / 3 mm -> 244 / 245 / 245 deg. **A 1 mm lift is enough; 0 mm is not.**
- Seam: warp3 with clear gap 0 (g6) still opens (145 deg, 0001): the seam width is not decisive. Hold: warp3 with the box FREE (`none`) does not open (2 / 7 deg): the box slides 33 mm and tips under the 110 N push; the fixture lets it open.
- Prong under the edge: in every opening run the prong pushes LidFront UP (peak 9-53 N, first at t = 16.8-17.5 s in 0001 / 0003 / 0006, 25.4 s in 0002) after pressing 60-85 N on the near flap and shoving the free-edge face with 30-120 N horizontally (see 4c); in the flat runs "under LidFront" is yes only in 0003 / 0006 (first at 30-32 s, 0.16-1.3 s, peak upward force 0.8-6.8 N: a short graze with no opening). Peak forces are high (prong 83-542 N, torque saturation 105-2433 steps, tracking error 65-128 mrad, nearly all tunnelled by the 3 mm skin criterion) because the near flap does not give way (4b).

### 4. Diagnosis: why a flat sim flap does not open, and what the contact logs show (task 5; `contact_report.py`, `runs_r5/*/contacts.jsonl`, `flap_press_test.py`, `runs_r5/press_*.txt`)
**a) The seam was effectively closed in rounds 1-4 (model bug, found now).** Every flap is a flex with collision radius 3 mm around its mid-surface, and `flap_gap` is the distance between the two free-edge MID-surfaces: at 6 mm the two collision skins touch (clear gap 0), and round 4's "wider seam 20 mm" was 14 mm clear. The dataset's 6 mm gap needs `flap_gap` 12 mm (clear 6 mm; used from here on in g12 runs; `test_seam_clear_gap_is_flap_gap_minus_two_radii`). It does not matter for the result (g6 and g12 behave the same), because the prong is 28-37 mm thick either way.
**b) The near flap does not give way.** Static test (`flap_press_test.py`, arm moved away, fixture, 60 N ramp over 3 s on LidBack 31 mm from the seam, one mesh vertex under the load; the patch is the vertex, not a 28 x 37 mm pad): deflection 4.3 mm at 60 N (**14 N/mm**, LidBack angle -1.1 deg) at the default, 8.3 mm (7 N/mm) with flap-wall collision off. The taught path needs the near flap 10-25 mm lower at the seam (tip dz down to -25 mm, 0001 t = 17.5 s -15 mm at s = -17): 150-350 N. In the replays the prong therefore stops on LidBack (0001: TCP Body z 150-152 mm vs lid top 154.4, force 10 -> 70 N over 1.5 s on LidBack, LidBack angle -1.1 deg, `contact_report.py real_0001_fx_g12_ghost`, normal on the board (0, 0, -1)) and arrives at the seam 2-3 mm higher than the taught path (TCP Body z 152 at X +2 mm vs 149.4 taught) and at the deepest dip ~10 mm higher (150 vs 139.8 mm at X +14 mm); at that height the prong's lower flank meets LidFront's free edge only with 2-7 N (normal -X), too little and too high to move it, and (my reading, not isolated) the perfectly flat plate carries the push in its plane without buckling out of plane (no imperfection). The real board has to yield at low force for the recorded joints (which are measured, not commanded) to exist at all; I do not know the real stiffness (unmeasured), only that the sim's near flap is stiff (bending of a 6 mm shell E 0.87 GPa over 139 mm plus the crease at the OUTER top corner of the wall, whose rim blocks inward rotation: the 7 N/mm vs 14 N/mm above).
**c) What happens when it opens (0001, `real_0001_fx_g12_ghost_warp3`, window 16.9-22.5 s):** the prong presses 70-86 N on LidBack (-1 .. -5 deg), then touches LidFront's free-edge face with force direction (-0.97, 0, 0) (pure -X push) 4 N at 16.87 s, rising to 26 / 59 / 122 N at 16.94 / 17.54 / 18.47 s (pen up to 3 mm = the whole skin) while the tip goes from Body X +15 to -9 mm at height 149 -> 159 mm (lid top 154.4); LidFront angle 1 -> 6 -> 15 deg (at 17.0 / 17.4 / 18.5 s); from 18.6 s the static tool parts (holder / SMC body, `tool:` rows, normal (-0.76, 0, -0.65)) and the fingers (normal (-0.98, 0, +0.18..+0.33), i.e. lifting) roll the flap up and over (24 deg at 19.1 s, 90 deg at 23 s, 140 at 28.9 s, finally 224). So the opening is **a horizontal push on the free-edge face of a slightly raised / buckling flap followed by the wrist rolling it over, with the finger lifting from below only during the middle phase (peak upward force 11 N), not a thin hook slid under the edge.** With a flat edge the same push happens but is 6 N and at the wrong height; the 1 mm lift (or no flap-wall collision, 0001: 224 deg, 0002: 132 deg, same contact sequence, LidBack yields to z 146-147 mm) is enough to start the buckling. These two switches change the result from "never" to "always when the prong reaches the edge", so the sim answer is dominated by small geometric imperfections at the free edge and by the near flap's compliance, both unmeasured.
**d) Most likely missing physics (ranked, with the evidence above):** (1) compliance of the NEAR flap (and crease) under a finger: real board bends/folds in at low force, so the prong can get down to the taught depth (kinematics: tip -5 .. -25 mm in the seam at the recorded joints); in the sim the near flap carries 70-130 N; (2) free-edge imperfection of the far flap (warp, lifted edge, crushed edge, tape remnants): the 1 mm warp already switches the result; (3) the real prong geometry (28 x 37 mm tip face in the sim, but the real wrist frames seem to show a dark slot between the two fingers (not verified); the real fingers may not be pressed pad to pad and the finger v2 STL may differ from what was printed); (4) friction on the board (0.5 assumed); (5) the real board is 5 mm, the sim 6 mm. Seam width, hold type and the forearm ghosts are NOT the missing physics (shown by the factorial).

### 5. Images and video (task 4; `runs_r5/compare/`, `runs_r5/*.mp4`)
Head + wrist side-by-sides, each episode's own frame indices (rows real head / sim head / real wrist_right / sim wrist with the ASSUMED wrist camera pose), for every run with final LidFront >= 45 deg (16 runs, `_a` = first 4 frames, `_b` = last 4) and the flat reference. **Best run = `real_0001_fx_g12_full_warp3`: closed gripper, FULL arm collision (no ghost), fixture, clear seam 6 mm, 3 mm warp, final / max LidFront 205 / 208 deg** (closest to the real ~179 deg of the runs with the fewest diagnostic assumptions; the ghost runs 0002 / 0006 are at 141 / 136); videos (<= 3): `real_0001_best_full_warp3.mp4`, `real_0001_flat_ghost_noopen.mp4` (same config, flat edge, ghost: no opening), `real_0001_nowallcol.mp4` (flat edge, flap-wall collision off, opens). In the sim head view of the best run the far flap is raised at step 404 and later no longer closed, qualitatively like the real head frames (the real far flap ends flat at ~179 deg, the sim's 205 deg is 25 deg past flat); the real wrist frames show the closed prong at the seam and then the label of the raised flap, the sim wrist (assumed camera pose) shows the prong and the lid at the same steps (not a calibrated comparison).

### 6. Findings / what this changes
1. With the gripper closed (28 x 37 mm prong) the recorded path is a "stand the prong in the seam, push the far flap's free-edge face toward its hinge while rising" motion; the prong cannot fit the seam (0 or 6 mm), the boards have to yield around it.
2. A flat-edged sim carton does not open for any hold / seam / arm-collision choice; a 1-3 mm warp of the far flap's free edge (or removing the wall-rim block of the near flap) opens it in 3-4 of 5 episodes, final 123-245 deg. The result depends on an unmeasured imperfection, so it is NOT a validation of the real mechanism; it says the geometry of the taught motion (lift -0.11, d) is consistent with an opening once the board compliance / edge state are plausible.
3. A rigid holder matters once the push is large (free box: no opening, 33 mm slide). The forearm ghosts matter little (full-arm warp3: 205 / 226 / 123 / 1 / 136 deg vs ghost 224 / 141 / 245 / 1 / 136), but full-arm runs have larger forces and 0003 shifts the box 46 mm.

### Known gaps / mismatches (iteration 11)
- The 3 mm warp (and 1 / 2 mm), the flap-wall switch and the 10 N grip force are assumptions / diagnostics, not measurements; the edge lift is uniform along the flap (real warp is not), and the warped flap's stress-free shape is the warped one.
- Final angles of 205-248 deg (flap rolled past flat and hanging) differ from the real ~179 deg; the sim flap is pushed by the wrist hardware after the finger is done.
- `peak prong force` counts the finger / jaw geoms only; in the warp runs the static tool parts (holder, SMC body) carry another 40-110 N on LidFront that is in the arm columns, not in the prong column.
- "Prong under LidFront" is a force criterion (> 0.5 N upward from the finger / jaw geoms), not geometry; it includes 0.2-1.3 s grazes (0003 / 0006 flat runs).
- Jaw coupling and the grip force limit model the LEHF10K2-32 loosely (no backlash, no real force-vs-stroke curve); the finger pad friction, the real finger v2 geometry as printed and the real wrist-camera pose are unverified.
- Single runs, no noise; the 0004 episode never opens in any variant; box pose d, lift -0.11 remain inferred, not measured.
- `kin_prong` sections use the convex collision pieces (the pads are hulled, a few mm larger than the printed shape in places).
