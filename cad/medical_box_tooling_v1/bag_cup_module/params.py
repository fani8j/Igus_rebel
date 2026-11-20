"""bag_cup_module: quick-change bellows suction cup (bag opener) for BOTH ReBeL arms.  Parameters (mm, kg, N, degrees).

Shared / tool inputs are imported READ-ONLY (never edited): ../common/params.py, ../suction_tool_v7/params.py (left tool), ../gripper_tool/params.py (right tool).
Cartridge frame C (the module's own frame): origin = centre of the O-ring face seal on the seat plane, +z_C = from the receiver INTO the cartridge (seat normal),
+x_C = cup axis, pointing OUT of the cartridge toward the bag (lip is the outermost point), y_C = z_C x x_C.  Everything in parts.py is built in C and moved by T_LC (link6 <- C) in place.py.
"""
import math, os, sys
import importlib.util
import numpy as np

sys.dont_write_bytecode = True        # never write __pycache__ into the read-only tool folders we import from
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLING = os.path.abspath(os.path.join(HERE, '..'))
V7DIR = os.path.join(TOOLING, 'suction_tool_v7')
GRDIR = os.path.join(TOOLING, 'gripper_tool')
SCRATCH = '/media/farhan/My Passport/igus_nvidia/scratch_suction_tool'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = _load('bag_common_params', os.path.join(TOOLING, 'common', 'params.py'))          # shared, read-only
V7 = _load('bag_v7_params', os.path.join(V7DIR, 'params.py'))                           # left tool (read-only import)
_sp = list(sys.path)
GP = _load('bag_gripper_params', os.path.join(GRDIR, 'params.py'))                      # right tool (read-only import; it prepends tooling/ to sys.path for `common`)
sys.path[:] = _sp

# ------------------------------------------------------------------------------------------------ chosen placements (operator decision 2026-11-20: right = R1m, mirrored -y side; R1 stays documented as the alternative)
CHOSEN = {'left': 'L1', 'right': 'R1m'}

# ------------------------------------------------------------------------------------------------ materials / mass model (as v7)
PRINT_MATERIAL = 'PA12-CF (carbon-fibre nylon), FDM/SLS'
PRINT_DENSITY = V7.PRINT_DENSITY          # 1.2e-6 kg/mm3 (ASSUMED)
PRINT_FILL_EQ = V7.PRINT_FILL_EQ          # 0.90 effective solid fraction (ASSUMED, as v7: >= 3 mm walls are mostly perimeters)
E_PRINT = V7.E_PRINT                      # 3500 MPa
SIGMA_ALLOW = V7.SIGMA_ALLOW              # 25 MPa
SF_REQ = 3.0

# ------------------------------------------------------------------------------------------------ the cup (placeholder = Piab B30-2.37, real datasheet numbers; B40-2 / B50-2 = ASSUMED scaling)
CUPS = {
    'B30-2.37': dict(code='Piab B30-2.37 (2-convolution bellows, HNBR 75 Shore A)', height=26.2, od_min=34.5, od_act=38.4, stroke=14.0, mass=0.007, volume_cm3=10.0,
                     min_curve_r=15.0, lift_n=(22.0, 27.0), lift_kpa=(-60.0, -90.0), assumed=False),
    'B40-2':    dict(code='Piab B40-2 class (ASSUMED numbers: OD 45, height 32)', height=32.0, od_min=45.0, od_act=50.0, stroke=17.0, mass=0.012, volume_cm3=19.0,
                     min_curve_r=19.0, lift_n=(37.0, 46.0), lift_kpa=(-60.0, -90.0), assumed=True),
    'B50-2':    dict(code='Piab B50-2 class (ASSUMED numbers: OD 55, height 38)', height=38.0, od_min=55.0, od_act=61.0, stroke=20.0, mass=0.018, volume_cm3=33.0,
                     min_curve_r=24.0, lift_n=(55.0, 69.0), lift_kpa=(-60.0, -90.0), assumed=True),
}
CUP_SIZE = os.environ.get('BAG_CUP_SIZE', 'B30-2.37')
LIP_OD_RATIO = 0.87                       # sealing-lip outer diameter / OD_min (ASSUMED; B30 -> 30.0 mm)
CUP_WALL = 1.3                            # proxy wall
CUP_FITTING = dict(thread='G1/8 male (ASSUMED shape)', thread_len=12.0, thread_d=9.73, hex_af=14.0, hex_t=4.0, assumed=True,
                   note='the Piab datasheet gives the 1/8" thread; G1/8 (BSPP) male nipple 12 mm long with a 14 AF hex shoulder is ASSUMED. If it is NPT 1/8 the brass insert changes to 1/8 NPT (printed boss unchanged).')
COMPRESSED_STROKE = 10.0                  # lip travel used for the "compressed" bag-cup TCP (task: -10 mm); datasheet maximum 14 mm
PULL_N = 27.0                             # cup lift force at -90 kPa, along the cup axis (B30)
SIDE_N = 10.0                             # lateral load at the lip (bag opening shear)

# ------------------------------------------------------------------------------------------------ cartridge (printed PA12-CF)
BASE_X = (-20.0, 21.0)                    # cartridge base footprint on the seat (x_C); 1 mm shorter than the seat plate at the rear so the cartridge never rubs on a mount face behind it
SEAT_X = (-21.0, 21.0)                    # receiver seat plate footprint (x_C)
BASE_HY = 17.0                            # half width (y_C): 34 wide
BASE_T = 6.0
BASE_R = 3.0                              # vertical-edge radius
Z_AX = 10.0                               # cup axis height above the seat plane
BOSS_R = 9.0                              # printed boss (OD 18, was 20: 1 mm more clearance to the v7 elbow in the removal path) around the G1/8 insert (3.3 mm wall)
BOSS_X0 = -4.0                            # boss starts 4 mm behind the seal axis (channel corner inside the boss)
X_END = BASE_X[1]                         # boss end face = cup shoulder plane (x_C = 21)
INSERT = dict(code='brass heat-set / press-in insert, G1/8 female, OD 12.0 x 14.0 long, knurled (custom-turned or catalogue "Einpress-Gewindebuchse" - ASSUMED code)', od=12.0, length=14.0,
              hole_d=11.4, hole_depth=14.5, mass=0.006, assumed=True)
BOSS_X_INS0 = X_END - INSERT['length']    # insert inner face x_C = 7
CHAN_D = 4.0                              # internal air channel
OR = dict(code='O-ring 8 x 1.5 NBR 70 (ISO 3601-1, 8.00 x 1.50), face seal', id=8.0, cs=1.5, groove_w=2.0, groove_depth=1.15, mass=0.0002)
OR['groove_id'] = OR['id']                # inner groove wall dia = ring ID: vacuum inside -> atmosphere pushes the ring onto the inner wall
OR['groove_od'] = OR['id'] + 2 * OR['groove_w']
OR['squeeze'] = 1.0 - OR['groove_depth'] / OR['cs']
PIN = dict(code='ISO 8734 4 m6 x 10 (hardened dowel)', d=4.0, length=10.0, protrude=4.0, press=6.0, hole_cart=4.1, hole_rec=3.95, mass=0.0009)
PIN_XY = [(10.0, 12.5), (10.0, -12.5)]    # pins at x_C = +10, y = +-12.5; cartridge hole +y round, -y slot along y (5.0 long)
PIN_SLOT = 5.0
PIN_DEPTH_CART = 4.6                      # blind holes in the cartridge base (> protrusion 4.0)
SCREW = dict(code='M4 x 12 knurled thumb screw (DIN 464 / DIN 653 style, steel, head d12 x 5)', d=4.0, length=12.0, head_d=12.0, head_h=5.0, mass=0.006,
             xy=(-13.0, 0.0), clear=4.6, assumed_code=True,
             captive='screw is CAPTIVE IN THE CARTRIDGE: DIN 6799 E-clip size 3.2 (groove d3.2 x 0.7 in the thread tail, shaft range 4..5 mm, ring OD 8.0 x 0.6) in an underside pocket of the cartridge',
             groove_z=(0.35, 1.05), groove_d=3.2)                 # groove position in the cartridge frame (z above the seat plane) with the screw seated
RETAIN_CLIP = dict(code='E-clip (retaining washer) DIN 6799 size 3.2 (for shafts 4..5 mm, groove d3.2), spring steel', od=8.0, thick=0.6, z=(0.4, 1.0), mass=0.0001)
CLIP_POCKET = dict(d=9.2, depth=1.6)                              # underside pocket of the cartridge around the screw: the clip lives in it (retained under the 4.4 mm skin above)
SCREW_UNSCREW_TRAVEL = SCREW['length'] - BASE_T                   # thread tail length below the cartridge underside (6 mm) = rise needed to leave the insert (insert top = seat plane)
SCREW_INSERT = dict(code='M4 heat-set insert M4 x 5.7 (same part as the v8 pad inserts; hole d5.6 x 8)', hole_d=5.6, depth=8.0, length=5.7, mass=0.0003)

# ------------------------------------------------------------------------------------------------ receiver core (printed): seat plate + outlet boss
SEAT_T = 12.0                             # seat plate thickness below the seat plane (z_C = -12 .. 0)
SEAT_HY = 18.0                            # seat plate half width (1 mm wider than the cartridge)
OUT_Z = -6.0                              # outlet channel / boss axis height (inside the plate)
OUT_BOSS_R = 9.0
OUT_BOSS_LEN = 16.0                       # beyond the plate edge: insert 14 + 2
FITTING = dict(code='SMC KQ2H06-G01 push-in straight male connector, G1/8 (parallel, with seal), phi6 tube - ASSUMED code', tube_od=6.0, tube_id=4.0, thread='G1/8', body_len=20.0, body_d=13.0, mass=0.010,
               thread_len=8.0)
TUBE = dict(code='PU tube 6 x 4 (SMC TU0604), permanent trunk to the pump-side manifold', od=6.0, id=4.0, bend_r=15.0)

# ------------------------------------------------------------------------------------------------ strength inputs
INSERT_PULLOUT_N = 400.0                  # ASSUMED pull-out of the knurled G1/8 brass insert (OD 12 x 14) in printed PA12-CF (needs a pull-test)
M4_INSERT_PULLOUT_PER_MM = 450.0 / 8.1    # ASSUMED pull-out per mm of M4 heat-set insert length in PA12-CF (450 N for the 8.1 mm insert; needs a pull-test)
M4_INSERT_PULLOUT_N = M4_INSERT_PULLOUT_PER_MM * 5.7     # the thumb-screw insert M4 x 5.7 (317 N, ASSUMED)
O_RING_LINE_N_PER_MM = 2.5                # ASSUMED squeeze force per mm of ring length at ~23 % squeeze, NBR 70 (catalogue order of magnitude 2-3 N/mm)
THUMB_TORQUE_NM = 0.25                    # hand-tight (ASSUMED)
SCREW_K = 0.2                             # torque-tension factor

# ------------------------------------------------------------------------------------------------ pose conventions
# cup_tcp frame: origin at the UNCOMPRESSED lip centre, z = cup axis pointing out (toward the bag), x / y = fixed by place.py (x = component of the seat normal), compressed TCP = origin - 10 mm along z.
