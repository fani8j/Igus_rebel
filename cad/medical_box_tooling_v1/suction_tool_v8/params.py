"""Left-arm suction tool v8, stage 1 (mm, kg): parameters.
FRAMES: P = pad frame (+x pad row, up at press; +y right wall; +z pad axis; lips z = 159).  L = link6 (flange face z = 52.7, hub flat on it).
T_LB maps L -> P, T_BL maps P -> L (50 deg bend).  All parts are built in P and exported in L.  Geometry = approved concept cad0.json turned into CAD."""
import math, os, sys
import importlib.util
import numpy as np
from scipy.spatial.transform import Rotation

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TOOLING = os.path.abspath(os.path.join(HERE, '..'))
_spec = importlib.util.spec_from_file_location('common_params', os.path.join(TOOLING, 'common', 'params.py'))
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)          # shared, read-only

REPO = os.path.abspath(os.path.join(TOOLING, '..', '..'))
BAG_DIR = os.path.join(TOOLING, 'bag_cup_module')                                # read-only
LINK6_DAE = os.path.join(REPO, 'src', 'igus_rebel_description', 'meshes', 'rebel_d00617809', 'link6.dae')
LINK6_OFF = (1.345, 0.0, -0.52)                                                   # link6.dae -> link6 frame, mm (as v7 / bag_cup_module)
SCRATCH = '/media/farhan/My Passport/igus_nvidia/scratch_suction_tool'            # cached Gemini 305 vertices (from v7)
GEMINI_STEP = C.GEMINI305_CAD_DIR + '/3D/3D__00_mb2502_asm(G305)_ V1.1.stp'


def rigid(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


def tf(T, p):
    return T[:3, :3] @ np.asarray(p, float) + T[:3, 3]


# ------------------------------------------------------------------ bend
BEND_DEG = 50.0
_s, _c = math.sin(math.radians(BEND_DEG)), math.cos(math.radians(BEND_DEG))
FLANGE_Z = C.FLANGE_Z
FLANGE_CENTRE_P = np.array([10.3 * _s, 0.0, 70.0 - 25.0 - 10.3 * _c])
_R_LB = np.array([[_c, 0, -_s], [0, 1, 0], [_s, 0, _c]])
T_LB = rigid(_R_LB, FLANGE_CENTRE_P - _R_LB @ np.array([0, 0, FLANGE_Z]))         # L -> P
T_BL = np.linalg.inv(T_LB)                                                        # P -> L
ZL_P = _R_LB[:, 2]                                                                # link6 +z in P

# ------------------------------------------------------------------ pads (v7 values)
LIP_Z = 159.0
PAD_X = [-60.0, 0.0, 60.0]
PAD = dict(C.PAD); PAD.update(code='ZP2-T4030WNK10-B5')
BAR_FRONT = LIP_Z - PAD['lip_to_nut_face']                                        # 133.5
INLET_Z = LIP_Z - 61.5                                                            # 97.5
NUT_T, NUT_AF = PAD['nut_t'], PAD['nut_af']
HEX_POCKET_AF, HEX_POCKET_DEPTH = 14.25, 3.2
PAD_HOLE_D = PAD['bracket_hole']
THREAD_R = 4.95
WASHER = dict(od=20.0, id=10.5, t=1.0)
BOSS_Z0 = 127.0                                                                   # rear face of the bar = washer seat
NUT_FRONT_Z0, NUT_FRONT_Z1 = BAR_FRONT - NUT_T, BAR_FRONT
WASHER_Z0, WASHER_Z1 = BOSS_Z0 - WASHER['t'], BOSS_Z0
NUT_REAR_Z0, NUT_REAR_Z1 = WASHER_Z0 - NUT_T, WASHER_Z0
ELBOW_H = C.PAD_FITTING['height_above_inlet']
ELBOW_D, ELBOW_BARREL = 9.0, 7.0
ELBOW_AXIS_Z = INLET_Z - 9.5                                                      # 88
TUBE_OD, TRUNK_OD = C.PAD_FITTING['tube_od'], 6.0

# ------------------------------------------------------------------ materials / mass
PRINT_MATERIAL = 'PA12-CF (carbon-fibre nylon), FDM/SLS'
PRINT_DENSITY, PRINT_FILL_EQ = 1.20e-6, 0.90                                      # ASSUMED, as v7
DENS_ALU, DENS_RESIN, DENS_BRASS = 2.70e-6, 1.15e-6, 8.50e-6
DENS_POM, CARTRIDGE_KG = 1.41e-6, 0.002            # collector: POM body (computed) + push-in cartridge
SCN, CAM = C.SCANNER, C.CAMERA
MASS_PURCHASED = dict(pad=0.012, elbow=0.003, nut=0.0025, washer=0.001, tube=0.001, trunk=0.001, camera=CAM['mass'], scanner=SCN['mass'], decoder=0.0057, fitting=0.004)
MASS_FASTENERS = dict(flange_csk_m3x10=6 * 0.0006, camera_m3x6=2 * 0.0007, engine_m1p4=2 * 0.0001, collector_csk_m3x8=2 * 0.0006, note='ASSUMED masses, v7 values')

# ------------------------------------------------------------------ hub (v7 pattern)
HUB_D, HUB_T, HUB_BORE = 56.0, 5.0, 14.0
HUB_Z0, HUB_Z1 = FLANGE_Z, FLANGE_Z + HUB_T
FLANGE_HOLES = [(C.PCD43_R * math.cos(math.radians(C.PCD43_A0 + 60 * k)), C.PCD43_R * math.sin(math.radians(C.PCD43_A0 + 60 * k))) for k in range(6)]
ACCESS_LEN, ACCESS_R, ACCESS_CUT_R = 60.0, 3.0, 3.05
LINK6_CLEAR_R = 43.0                                                              # nothing of the body inside r = 43 below the flange face (housing r = 40)

# ------------------------------------------------------------------ concept geometry (P frame): boxes (centre, size[, pitch about y]) and beams (from, to, width, height)
_Z = 92.63464381011433
BOXES = {
    'bar_main': ((0, 0, 130.25), (148, 23.2, 6.5)),
    'bar_rib_lo_ny': ((-30, -10.05, 123.5), (38, 3.1, 9)), 'bar_rib_hi_ny': ((30, -10.05, 123.5), (38, 3.1, 9)),
    'bar_rib_lo_py': ((-30, 10.05, 123.5), (38, 3.1, 9)), 'bar_rib_hi_py': ((30, 10.05, 123.5), (38, 3.1, 9)),
    'bar_cap_L': ((-72.4, 0, 123.5), (3.2, 23.2, 9)), 'bar_cap_R': ((72.4, 0, 123.5), (3.2, 23.2, 9)),
    'stem_wall_py': ((0, 10, _Z), (32, 3.2, 70.73071237977135)), 'stem_wall_lo_py': ((-8, 10, 48.769287620228646), (16, 3.2, 17)),
    'stem_root_py': ((2.020257764125474, 10, 45.00928762022865), (30, 3.2, 15), -50),
    'stem_wall_ny_lo': ((-7.25, -10, 84.13464381011433), (17.5, 3.2, 87.73071237977135)), 'stem_wall_ny_hi': ((8, -10, _Z), (16, 3.2, 70.73071237977135)),
    'stem_root_ny_lo': ((-2.829742235874526, -10, 39.61928762022865), (15.5, 3.2, 15), -50),
    'stem_root_ny_hi': ((12.240257764125474, -10, 54.769287620228646), (12, 3.2, 11), -50),
    'hub_cheek_py': ((6.940257764125474, 13, 45.61928762022865), (11.5, 9, 7.5), -50), 'hub_cheek_ny': ((0.5902577641254737, -13, 38.559287620228645), (11.5, 9, 7.5), -50),
    'stem_web_px_front': ((18.4, 0, 111.0), (3.2, 23.2, 34)), 'stem_web_nx_front': ((-14.4, 0, 117.25), (3.2, 23.2, 21.5)),
    'stem_web_nx_mid': ((-14.4, 0, 66.13464381011433), (3.2, 23.2, 33.730712379771354)),
    'stem_web_hub_nx': ((-4.349742235874526, 0, 32.70928762022864), (3.2, 23.2, 7), -50),
    'cheek_ny': ((0.5, -10, 110), (39, 3.2, 36)), 'cheek_py': ((0.5, 10, 110), (39, 3.2, 36)),
    'cam_mount_plate': ((-26.5, -29.275, 54.25), (37, 3.35, 22.5)),          # +-0.15 from concept: outer face y -30.95 = CAM_GAP off the camera bottom face
    'cam_back_in': ((-26, -35.8, 41.25), (36, 16.4, 3.1)), 'cam_back_out': ((-17.9, -55.5, 41.25), (48.2, 27, 3.1)),
    'pod_bridge_hi': ((15.9, -36.75, 63.75), (4.2, 53.5, 4.5)), 'pod_bridge_lo': ((-11.25, -19.5, 60), (5.5, 19, 9)),
    'pod_outer_spine': ((9.75, -62.4, 52.75), (27.5, 3.8, 24.5)),
}
BEAMS = {
    'truss_hi_ny': ((12, -10, 97), (45, -10, 127.5), 3.2, 7.0), 'truss_lo_ny': ((-12, -10, 108), (-45, -10, 127.5), 3.2, 6.5),
    'truss_hi_py': ((12, 10, 97), (45, 10, 127.5), 3.2, 7.0), 'truss_lo_py': ((-12, 10, 108), (-45, 10, 127.5), 3.2, 6.5),
}
RELIEF_HX = 12.0                       # washer / rear-nut relief of the middle pad (concept 11): the 14 AF spanner head is 23.2 wide
RELIEF_Z = (122.4, 127.0)
COLL_WINDOW = ((-9.6, 9.6), (7.0, 12.0), (77.5, 95.0))
TRUNK_PORT_CLR = 1.1                   # radial clearance of the port through the -y wall around the phi6 tube (the port follows the tube path)

# ------------------------------------------------------------------ neck widened on +x (stiffness): both walls and the webs out from x 16 to x 20, landing on the hub disc
NECK_PX = 20.0
NECK_STRIP_X0 = 12.0                   # the added wall strip overlaps the concept walls from here
NECK_Y = (8.4, 11.6)
WEB_PX = (16.8, 20.0); WEB_REAR_Z1 = 83.0
ROOT_ZL = 57.1                         # strip / rear web start 0.6 inside the hub disc (top 57.7)
HUB_GUSSET = 3.0

# ------------------------------------------------------------------ lightening pockets (inside the concept outline)
BAR_POCKETS = (((-48.5, -12.0), (20.0, 48.5)), 8.4, 130.5)     # (x ranges, |y|, floor z): rear face of the bar between the pad seats; the +x one starts at the neck face
NECK_WINDOW = dict(x=9.0, z=(98.2, 119.0))   # rounded window through both neck walls between the collector and the middle pad
CAM_PLATE_WINDOW = ((-33.0, -23.0), (49.0, 59.0))          # (x, z) in cam_mount_plate, between the two screws
BACK_WINDOW = ((-30.0, -6.0), (-63.0, -50.0))              # (x, y) in cam_back_out, above the decoder board

# ------------------------------------------------------------------ collector, spigot, fittings (bought / turned)
COLL_X, COLL_Y, COLL_Z = (-9.0, 9.0), (-8.3, 6.0), (78.0, 94.3)
BORE_D, BORE_Z0 = 7.0, 86.5            # phi7 H8 spigot bore from the front face
CROSS_Z, CROSS_D = 88.0, 3.0
M5_TAP_D, M5_DEPTH = 4.2, 5.0
TRUNK_X = 4.0
CART_D, CART_Z1, TUBE_SEAT_Z1 = 7.6, 81.0, 85.0      # phi6 push-in cartridge port from the rear (proxy - cartridge part to choose)
COLL_SCREWS = [(-6.0, 81.5), (6.0, 91.5)]            # (x, z), M3 CSK from the -y face of the neck, tapped in the block
SPIGOT = dict(thread_z=(97.5, 101.5), hex_z=(94.5, 97.5), hex_af=8.0, plug_z=(89.5, 94.5), plug_d=6.98, groove_d=5.5, groove_z=(91.0, 92.4), bore_d=2.5,
              oring='NBR O-ring about 5 x 1 (groove d5.5 x 1.4) - size to confirm')
FIT_X = (9.0, 24.0); FIT_D = 8.0; FIT_THREAD = 3.5
FIT_Z = 89.5                            # concept 88: raised 1.5 so the seat boss keeps about 3 mm over the upper M4 insert (tube_L/R then slope 1.5 mm down to the elbows at 88)
ELBOW_END_X = 60.0 - ELBOW_BARREL      # 53

# ------------------------------------------------------------------ camera (Gemini 305): front face centre, optical axis +z, image x = -x (USB-C on the -x side), bottom face toward +y
CAM_FRONT = np.array([-28.0, -52.0, 66.0])
T_CAM = rigid(np.column_stack([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]]), CAM_FRONT)
CAM_HALF = 21.0
CAM_SCREW_X = 10.0; CAM_SCREW_T = -12.0            # 2 x M3, 20 mm apart, 12 mm behind the front face
CAM_PLATE_Y = (-30.95, -27.6)
CAM_DRIVER_R = 2.0                                 # phi4 driver path (r 2.0 stops at the neck edge x = -16)

# ------------------------------------------------------------------ scanner (SE4710): window = centre of the engine front face; scan frame x long axis, w across (+w toward the tool centre), a scan axis
ENGINE = dict(long=22.3, depth=13.7, thick=8.1)
SCAN_WIN = np.array([9.0, -69.5, 63.7]); SCAN_AIM = np.array([0.0, 0.0, 209.0])


def _scan_pose():
    a = SCAN_AIM - SCAN_WIN; a /= np.linalg.norm(a)
    x = np.array([1.0, 0, 0]) - a[0] * a; x /= np.linalg.norm(x)
    return rigid(np.column_stack([x, np.cross(a, x), a]), SCAN_WIN)


T_SCAN = _scan_pose()
SCAN_FOV_DEG = SCN['fov_deg']; SCAN_FOV_TOL_DEG = (1.0, 2.0); SCAN_PUPIL_A = -1.595
CRADLE = dict(w0=ENGINE['thick'] / 2 + 0.05, t=3.2, inner_hx=ENGINE['long'] / 2 + 0.2, hx=ENGINE['long'] / 2 + 3.2, a0=-14.36, a1=0.0, side_w0=-3.9)
ENGINE_HOLES = [(9.25, -4.5), (-4.05, -3.3)]       # M1.4 (x, a), v7 reading of datasheet Fig 2-4; used here on the +w face (ASSUMED mirrored on both faces, as v7 notes)
ENGINE_SCREW = dict(code='M1.4 x 5 pan head into the engine M1.4 threads', clr_hole_d=1.6, driver_d=3.4)

# ------------------------------------------------------------------ decoder (PL3307-B) rails under cam_back_out: board slides in from -y, stop posts at +y, zip tie through the rail ends at -y
BOARD = ((-36.0, 3.0), (-69.0, -42.1), (33.1, 39.5))
RAIL_LO_X, RAIL_HI_X = (-39.2, -36.2), (3.2, 6.2)
RAIL_Y0, RAIL_LO_Y1, RAIL_HI_Y1 = -74.2, -42.0, -45.0       # rail_hi shortened (link6 housing)
RAIL_Z = (30.0, 40.5)
LIP_W, LIP_Z_R = 1.5, (30.0, 33.0)
TIE_SLOT = ((-71.2, -69.2), (35.0, 37.0))                     # (y, z), through both rails along x
STOP_POSTS = [(-39.2, -34.0), (-12.0, -8.0)]
STOP_Y, STOP_Z = (-42.0, -39.0), (30.0, 42.8)

# ------------------------------------------------------------------ cable-tie lugs
USB_LUG = dict(x=(-53.0, -44.5), y=(-30.95, -27.6), z=(43.0, 53.0), slot_x=(-50.0, -48.0), slot_z=(46.0, 50.0))
TRUNK_LUG = dict(x=(1.0, 11.0), y=(-17.6, -8.4), z=(47.5, 56.0), slot_y=(-14.6, -11.6), slot_z=(50.5, 53.0))     # block under the trunk, tie tunnel along x

# ------------------------------------------------------------------ trunk tube (phi6): corner points (P); after the last corner along link6 -z
TRUNK_BEND_R = 15.0
TRUNK_PTS = [(TRUNK_X, 0.0, TUBE_SEAT_Z1), (TRUNK_X, 0.0, 62.0), (11.0, -49.0, 56.0)]
TRUNK_END_ZL = FLANGE_Z - 10.0

# ------------------------------------------------------------------ bag-cup L1 receiver seat (replaces the v7 delta "v8_pad_left"; same link6 coordinates as on v7)
_th7 = math.radians(40.0)
RB7 = np.array([[math.cos(_th7), 0, math.sin(_th7)], [0, 1, 0], [-math.sin(_th7), 0, math.cos(_th7)]])
T_BL7 = rigid(RB7, np.array([0, 0, 63.0]) - RB7 @ np.array([0, 0, 70.0]))         # v7 pad frame -> link6
SEAT_N_L = RB7 @ np.array([-1.0, 0, 0])                                            # seat normal (link6), out of the body
SEAT_U = (90.15, 114.0); SEAT_N = 10.0; SEAT_HY = 11.6       # v7 pad was u 78..112: the lower part carried nothing, the top is 2 longer so the upper insert keeps 3 mm of wall
M4_U = (96.0, 108.0); M4_HOLE_D, M4_DEPTH = 5.6, 6.3
M4_TIP_D, M4_TIP_DEPTH = 4.3, 7.6                                                  # screw tip beyond the insert (M4x10 reaches 7.1 below the seat)                               # 2 x M4 x 5.7 heat-set inserts (module receiver: M4x10 DIN 912)
# NOTE: in the v7 exports the receiver gusset runs into the old v8 pad below u = 90 (401 mm3 overlap), so the boss starts at u = 90
BOSS_POCKET_WALL = 3.0; BOSS_SIDE_Y = 5.8          # one side pocket per face of the seat boss (3 mm rim), leaving |y| <= 5.8 around the inserts
BOSS_TOP_Z = 85.0; BOSS_TOP_X = -25.0; BOSS_TOP_Z2 = 85.4                                    # the boss stays under the -x fitting
SEAT_WEB_X = -14.0                                                                 # the boss runs back into the -x web (x -16..-12.8)


def seat_pt_P(u, y=0.0, n=SEAT_N):
    """point of the module seat in P; u = v7 pad-frame height, n = distance outward from the v7 -x stem wall"""
    p_l = tf(T_BL7, (-15.5, y, u)) + SEAT_N_L * n
    return tf(T_LB, p_l)


SEAT_N_P = T_LB[:3, :3] @ SEAT_N_L
