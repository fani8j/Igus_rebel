"""Placement candidates (link6 frame).  Each candidate -> dict(name, arm, T_LC, parts (list of dict name/shape/kind in link6), deltas (v8 body bosses, link6 shapes), attach screws, notes).
The receiver_core (seat plate + outlet boss) is identical everywhere; only the arm-specific mount (foot / gusset) and the frame T_LC change."""
import math
import numpy as np
import cadquery as cq
import params as P
import parts as pa
import place as PL
import context as CX
from parts import L, V

V7 = P.V7
RB, T_BL, T_LB = V7.RB, V7.T_BL, V7.T_LB
N_W = RB @ np.array([-1.0, 0, 0])          # outward normal of the upper-stem -x wall (link6): (-0.766, 0, 0.643)
U_W = RB @ np.array([0, 0, 1.0])           # up-slope (= pad axis in link6): (0.643, 0, 0.766)
Y_W = np.array([0, 1.0, 0])


def wall_pt(zp, y=0.0, off=0.0):
    """point on the upper-stem -x wall plane (x_P = -STEM_HX) at pad-frame height zp, moved `off` mm outward along the wall normal"""
    return (T_BL @ np.array([-V7.STEM_HX, y, zp, 1.0]))[:3] + N_W * off


def wframe(centre):
    """oriented-box rotation (columns u, y, n) of the wall frame"""
    R = np.column_stack([U_W, Y_W, N_W])
    return R


def wbox(zp, du, dy, dn, n0):
    """box on the wall: centred at pad-frame height zp (along the slope), spanning n in [n0, n0+dn] outward of the wall plane, size (du along the slope, dy, dn)"""
    c = wall_pt(zp, 0.0, n0 + dn / 2)
    return L.obox(c, wframe(c), [du, dy, dn])


def mount_core_to_L(core_shape, T_LC):
    return L.move(core_shape, T_LC)


def hull_between(pts_a, pts_b):
    return L.hull_solid(np.vstack([pts_a, pts_b]))


def corners_C(T_LC, x0, x1, y0, y1, z0, z1):
    return np.array([(T_LC @ np.array([x, y, z, 1.0]))[:3] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])


def corners_W(zp0, zp1, dy, n0, n1):
    return np.array([wall_pt(zp, y, n) for zp in (zp0, zp1) for y in (-dy / 2, dy / 2) for n in (n0, n1)])


def mat_axes(origin, a_x, a_z):
    return PL.frame_from(origin, a_x, a_z)


def cyl_from(p, d, length, r, back=0.0):
    p = np.asarray(p, float); d = np.asarray(d, float); d = d / np.linalg.norm(d)
    return L.ocyl(p - d * back, p + d * length, r)


# ============================================================================================ common: assemble a candidate from the frame + receiver mount
def _module_parts(T, size, outlet, receiver_shape, receiver_extra_cuts=None):
    """frame-C module moved to link6, the receiver_core replaced by `receiver_shape` (core + mount, link6)"""
    out = []
    for d in pa.build_module(size, outlet):
        if d['name'] == 'receiver_core':
            continue
        out.append(dict(d, shape=L.move(d['shape'], T)))
    out.append(dict(name='receiver', shape=receiver_shape, kind='printed', material=P.PRINT_MATERIAL, orient='sealing (seat) face DOWN on the bed (best flatness), plate on the bed, gusset + foot rising behind it: support under the gusset / foot overhang (support volume not computed)'))
    return out


def _cand(name, arm, T, size, outlet, receiver, deltas=(), screws=(), notes='', extra_parts=(), replaced=()):
    parts = _module_parts(T, size, outlet, receiver)
    parts += list(extra_parts)
    return dict(name=name, arm=arm, T_LC=T, size=size or P.CUP_SIZE, outlet=outlet, parts=parts, deltas=list(deltas), screws=list(screws), notes=notes, replaced=list(replaced))


# ============================================================================================ LEFT
PAD_T, FOOT_T = 10.0, 7.5       # v8 pad 10 mm (was 8)
ZP_PAD = (78.0, 112.0)          # pad / foot extent along the slope in pad-frame z (<= 119 keep-out)
SCREW_U = (18.0, 30.0)          # M4 attach screws at these distances along the foot from its lower edge (the shelf sits at the lower edge, the heads are above it)
CB_D, CB_DEPTH = 7.6, 4.6       # counterbore for M4 DIN 912 head (d7 x 4)
INS_HOLE_D, INS_DEPTH = 5.6, 8.0     # M4 x 5.7 heat-set insert (hole d5.6 x 8 in the 10 mm pad: 2.0 mm floor; M4x10 screw tip 0.9 mm above the floor)
FOOT_W = 22.0                   # foot width (y), wider than nothing: stays inside the camera y_min = 11.7
PAD_W = 23.2


def left_L1(tilt_deg=0.0, xs=-40.0, zs=82.0, size=None, outlet=-1, name='L1'):
    """-x wall of the upper stem, v8 delta pad (8 mm, 2 x M4 heat-set inserts), receiver foot + gusset + shelf; cup axis -x_L tilted up by tilt_deg about y"""
    t = math.radians(tilt_deg)
    ax = np.array([-math.cos(t), 0, math.sin(t)]); nz = np.array([math.sin(t), 0, math.cos(t)])
    T = PL.frame_from([xs, 0, zs], ax, nz)
    core = L.move(pa.receiver_core(outlet), T)
    zp0, zp1 = ZP_PAD
    zpc = 0.5 * (zp0 + zp1)
    du = zp1 - zp0
    foot = wbox(zpc, du, FOOT_W, FOOT_T, PAD_T)
    pad = wbox(zpc, du, PAD_W, PAD_T, 0.0)
    gus = hull_between(corners_C(T, -P.BASE_X[1], -9.0, -P.SEAT_HY, P.SEAT_HY, -P.SEAT_T, 0.0), corners_W(zp0, zp0 + 12.0, FOOT_W, PAD_T, PAD_T + FOOT_T))
    mount = L.union([foot, gus])
    CART_CLR = 2.5                                                  # >= 2 mm clearance of the cartridge removal path to the foot / gusset (was 0.5)
    mount = mount.cut(L.move(L.aabox((P.BASE_X[0] - CART_CLR, P.BASE_X[1] + CART_CLR), (-P.BASE_HY - CART_CLR, P.BASE_HY + CART_CLR), (0.0, 45.0)), T))      # keep the cartridge volume (and its slide / lift path) free
    cuts_m, cuts_pad, scr = [], [], []
    for u in SCREW_U:
        zp = zp0 + u
        pc = wall_pt(zp, 0.0, PAD_T + FOOT_T)
        cuts_m.append(cyl_from(pc, -N_W, FOOT_T + 0.2, 4.5 / 2, back=0.2))
        cuts_m.append(cyl_from(pc, -N_W, CB_DEPTH + 0.2, CB_D / 2, back=0.2))
        pi = wall_pt(zp, 0.0, PAD_T)
        cuts_pad.append(cyl_from(pi, -N_W, INS_DEPTH, INS_HOLE_D / 2, back=-0.1))
        # screw: M4x10 ISO 4762 (head 7 x 4) in the counterbore, shank along -n_w into the pad insert
        fl = pc - N_W * CB_DEPTH
        hd = L.ocyl(fl, fl + N_W * 4.0, 3.5)
        sh = L.ocyl(fl - N_W * 10.0, fl + N_W * 0.01, 2.0)
        scr.append(dict(name='m4_attach_%d' % len(scr), shape=hd.fuse(sh), p_head=pc, axis_in=-N_W, zp=zp))
    mount = L.cut_all(mount, cuts_m)
    pad = L.cut_all(pad, cuts_pad)
    receiver = core.fuse(mount).clean()
    extra = [dict(name=s['name'], shape=s['shape'], kind='purchased', mass=0.0014, code='M4x10 ISO 4762 (DIN 912)', host=['receiver']) for s in scr]
    extra.append(dict(name='v8_pad_left', shape=pad, kind='printed_delta', material=P.PRINT_MATERIAL, mass=None, code='v8 delta of tool_body: 8 mm pad on the -x stem wall with 2 x M4 heat-set inserts (fused into the body in v8)'))
    return _cand(name, 'left', T, size, outlet, receiver, deltas=[pad], screws=scr, extra_parts=extra,
                 notes='receiver on a v8 pad on the stem -x wall; M4 heads reached along +n_w (up-left) above the shelf')


def scan_alt(axis, nz, grid, size=None, outlet=-1, tool_exclude=(), min_clear=3.0, prefer='attach'):
    """find a feasible (>= min_clear to every tool part) seal-centre position for a given axis / seat normal; returns T and the report row.  Point-sample based (screening only)."""
    import trimesh
    from scipy.spatial import cKDTree
    tool = CX.left_meshes()
    tp = np.vstack([trimesh.sample.sample_surface(m, 5000, seed=1)[0] for n, m in tool.items() if n not in tool_exclude])
    kd = cKDTree(tp)
    mm = PL.module_meshes(size, outlet)
    pts_C = {n: trimesh.sample.sample_surface(mm[n][1], 2500, seed=2)[0] for n in ('bag_cup', 'cup_cartridge', 'receiver_core')}
    best = None
    for c in grid:
        T = PL.frame_from(c, axis, nz)
        dmin = {n: kd.query(p @ T[:3, :3].T + T[:3, 3])[0].min() for n, p in pts_C.items()}
        if min(dmin.values()) < min_clear:
            continue
        # attachability: distance of the plate rear block to the tool body
        rb = pts_C['receiver_core']; rb = rb[rb[:, 0] < -9.0]
        da = kd.query(rb @ T[:3, :3].T + T[:3, 3])[0].min()
        key = da
        if best is None or key < best[0]:
            best = (key, T, dmin, da)
    return best


def left_alt(name, T, size=None, outlet=-1, bridge_pts=None):
    """screening candidate: module on `T` with a hull bridge from the plate rear block to the nearest tool-body point (not detailed: no screws / pad)"""
    core = L.move(pa.receiver_core(outlet), T)
    receiver = core
    return _cand(name, 'left', T, size, outlet, receiver, notes='screening candidate (receiver core only; the bridge to the tool body is not designed)')


# ============================================================================================ RIGHT (gripper_tool)
BOLT_X = GP_BOLT_X = P.GP.BOLT_X          # (-15, 15)
BOLT_Z = P.GP.BOLT_Z                      # 113.0
M5_CB_D, M5_CB_DEPTH = 9.6, 5.6           # counterbore for M5 DIN 912 head (d8.5 x 5)


NUT_M5 = dict(af=8.0, h=5.0, code='M5 nyloc nut DIN 985 (the stock nut of the gripper stop, moved to the other side of the body), AF 8 x 5')
BOLT60 = dict(code='M5x60 DIN 912', head_d=8.5, head_h=5.0, length=60.0)


def _hex_y(x, y_a, y_b, z, af):
    """hexagonal prism (across flats af, axis y) between the two y values, centred at (x, z)"""
    ya, yb = sorted((y_a, y_b))
    s = cq.Workplane('XY').polygon(6, af / math.cos(math.radians(30))).extrude(yb - ya).val()        # axis +z, from 0 to h
    s = s.rotate(V((0, 0, 0)), V((1, 0, 0)), -90)                                                     # z -> +y
    T = np.eye(4); T[:3, 3] = [x, ya, z]
    return L.move(s, T)


def right_R1(sign=+1, zs=100.0, foot_z=(88.0, 124.0), size=None, name='R1'):
    """receiver foot on the OUTSIDE of the stop-yoke side plate (y = sign * 24) using the two existing d5.2 body holes (x = +-15, z = 113): the stop bolts M5x55 are replaced by M5x60 DIN 912 whose heads sit in
    counterbores of the foot (head top flush with the foot face, key from outside).
    sign = +1 (R1): foot on the +y side (stock head side); the stock nylock nuts stay at -y.
    sign = -1 (R1m): foot on the -y side (stock nut side): the bolts are turned round (heads in the foot, key from -y), the two stock nylock nuts move to the +y side (y = 24 .. 29, the mirror of the stock position),
    bolt tip 3.5 mm beyond the nut.  (A nut-in-foot variant with the stock bolt direction was rejected: the 2 mm bolt tip beyond the foot face stands in the cartridge removal path.)
    Cup axis = sign * y_R, seat normal +z_R.  The foot has a 1.5 mm relief above the receiver plate (cartridge removal clearance) and the side ribs stop at the plate top."""
    y_in = sign * P.GP.SIDE_Y[1]                         # side-plate outer face (24)
    y_out = y_in + sign * 10.0                          # foot outer face
    ys = y_out + sign * 21.0                            # seal centre y (plate rear end x_C = -21 sits on the foot face)
    T = PL.frame_from([0, ys, zs], [0, sign, 0], [0, 0, 1])
    outlet = -1 if sign > 0 else +1                     # outlet toward +x_R on both sides
    core = L.move(pa.receiver_core(outlet), T)
    z0, z1 = foot_z
    foot = L.aabox((-21, 21), tuple(sorted((y_in, y_out))), (z0, z1))
    ribs = []
    for sx in (-1, 1):
        xr = (sx * 18.0, sx * 21.0)
        ribs.append(hull_between(np.array([[xx, yy, zz] for xx in sorted(xr) for yy in (y_out, y_out + sign * 16.0) for zz in (zs - P.SEAT_T,)]),
                                 np.array([[xx, yy, zz] for xx in sorted(xr) for yy in (y_out,) for zz in (zs - P.SEAT_T, zs)])))      # ribs end at the plate top (z = zs)
    mount = L.union([foot] + ribs)
    # relief 1.5 mm deep in the foot face above the plate (the cartridge rear end sits 1 mm from the foot face; the removal path needs >= 2 mm)
    relief = L.aabox((-19.5, 19.5), tuple(sorted((y_out, y_out - sign * 1.5))), (zs + 0.0, z1 + 1.0))
    cuts, scr, hw = [relief], [], []
    for bx in BOLT_X:
        cuts.append(L.ocyl([bx, y_in - sign * 0.2, BOLT_Z], [bx, y_out + sign * 0.2, BOLT_Z], P.GP.BOLT_HOLE / 2))
        y_face = y_out - sign * 1.5                                  # relieved foot face at the bolt height (z = 113 > plate top)
        cuts.append(L.ocyl([bx, y_face - sign * M5_CB_DEPTH, BOLT_Z], [bx, y_out + sign * 0.2, BOLT_Z], M5_CB_D / 2))
        y_hd0 = y_face - sign * 5.0                                  # head underside (head 5 high, top flush with the relieved foot face)
        hd = L.ocyl([bx, y_hd0, BOLT_Z], [bx, y_face, BOLT_Z], 4.25)
        sh = L.ocyl([bx, y_hd0 - sign * BOLT60['length'], BOLT_Z], [bx, y_hd0 + sign * 0.01, BOLT_Z], 2.5)
        scr.append(dict(name='m5x60_foot_%d' % len(scr), shape=hd.fuse(sh), p_head=np.array([bx, y_face, BOLT_Z]), axis_in=np.array([0, -sign, 0.0])))
        if sign < 0:                                                 # stock nut moved to the +y side of the body (mirror of the stock position -29 .. -24)
            nut = _hex_y(bx, P.GP.SIDE_Y[1], P.GP.SIDE_Y[1] + NUT_M5['h'], BOLT_Z, NUT_M5['af']).cut(L.ocyl([bx, P.GP.SIDE_Y[1] - 1, BOLT_Z], [bx, P.GP.SIDE_Y[1] + 6, BOLT_Z], 2.5))
            hw.append(dict(name='nut_m5_stop_%d' % len(hw), shape=nut, kind='purchased', mass=0.0018, code=NUT_M5['code'], host=['m5x60_foot_%d' % len(hw), 'top_stop']))
    mount = L.cut_all(mount, cuts)
    receiver = core.fuse(mount).clean()
    extra = [dict(name=s['name'], shape=s['shape'], kind='purchased', mass=0.0125, code='M5x60 DIN 912 (replaces the stop bolt M5x55)', host=['receiver', 'smc_body']) for s in scr] + hw
    replaced = ['m5x55_stop_0', 'm5x55_stop_1'] + (['nut_m5_stop_0', 'nut_m5_stop_1'] if sign < 0 else [])
    return _cand(name, 'right', T, size, outlet, receiver, screws=scr, extra_parts=extra, replaced=replaced,
                 notes=('foot on the stop side plate (+y); the 2 stop bolts become M5x60 with the heads in the foot counterbores' if sign > 0 else
                        'mirrored foot on the -y stop side plate; bolts M5x60 turned round (heads in the foot counterbores), the 2 stock nylock nuts on the +y side'))


M4_PLATE_XY = [(sx * 14.0, 25.5) for sx in (-1, 1)]


def right_R2(sign=+1, size=None, name='R2'):
    """receiver shelf on top of the gripper plate (z = 67) outside the body, bolted into the 2 existing M4 heat-set inserts of the flange disc at (+-14, sign*25.5) with M4x22 (through shelf 12 + plate 6 + into the insert); cup axis sign*y_R"""
    zs = P.GP.Z_R + P.SEAT_T                         # seat top
    ys = sign * 52.5                                  # attach screws at x_C = -27 -> y = sign * 25.5
    T = PL.frame_from([0, ys, zs], [0, sign, 0], [0, 0, 1])
    outlet = -1 if sign > 0 else +1
    core = L.move(pa.receiver_core(outlet), T)
    # rear extension of the plate (x_C -33 .. -21) carrying the two attach screws
    ext = L.aabox((-21, 21), tuple(sorted((sign * 19.5, sign * 31.5))), (P.GP.Z_R, zs))
    cuts, scr = [], []
    for (bx, by) in M4_PLATE_XY:
        by = sign * 25.5
        cuts.append(L.ocyl([bx, by, P.GP.Z_R - 0.1], [bx, by, zs + 0.1], 4.5 / 2))
        cuts.append(L.ocyl([bx, by, zs - CB_DEPTH], [bx, by, zs + 0.1], CB_D / 2))
        hd = L.ocyl([bx, by, zs - CB_DEPTH + 0.6], [bx, by, zs - CB_DEPTH + 0.6 + 4.0], 3.5)
        sh = L.ocyl([bx, by, zs - CB_DEPTH + 0.6 - 22.0 + 4.0], [bx, by, zs - CB_DEPTH + 0.61], 2.0)
        scr.append(dict(name='m4x22_plate_%d' % len(scr), shape=hd.fuse(sh), p_head=np.array([bx, by, zs]), axis_in=np.array([0, 0, -1.0])))
    receiver = core.fuse(ext)
    receiver = L.cut_all(receiver, cuts).clean()
    extra = [dict(name=s['name'], shape=s['shape'], kind='purchased', mass=0.0030, code='M4x22 ISO 4762 (replaces the M4x10 plate screw)', host=['receiver', 'gripper_plate', 'flange_disc']) for s in scr]
    return _cand(name, 'right', T, size, outlet, receiver, screws=scr, extra_parts=extra, replaced=['m4x10_shcs_%d' % i for i in range(4)],
                 notes='shelf on the gripper plate, M4x22 into the disc inserts')


# ============================================================================================ registry
def _t_for_tilt(tilt_deg):
    """link6 frame of the module such that the middle of the plate +x end face stays at the L1 reference point when the cup axis is tilted up by tilt_deg about y"""
    xs0, zs0 = LEFT_L1_XS, LEFT_L1_ZS
    ref = np.array([xs0 + 21.0, 0.0, zs0 - 6.0])
    t = math.radians(tilt_deg)
    ax = np.array([-math.cos(t), 0, math.sin(t)]); nz = np.array([math.sin(t), 0, math.cos(t)])
    R = PL.frame_from([0, 0, 0], ax, nz)[:3, :3]
    org = ref - R @ np.array([-21.0, 0.0, -6.0])
    return org


LEFT_L1_XS, LEFT_L1_ZS = -40.0, 82.0
LEFT_ALT_POS = {'L2': ([82.0, -50.0, 76.0], [1.0, 0, 0], [0, 0, 1.0]),       # +x end (decoder-tray side), axis +x_L, found by scan_alt (3.3 mm to the tool)
                'L3': ([-18.0, -70.0, 106.0], [0, -1.0, 0], [0, 0, 1.0]),    # -y end (collector-bay side), axis -y_L, found by scan_alt (3.0 mm to the tool)
                }


def build(name, size=None):
    if name == 'L1':
        return left_L1(0.0, LEFT_L1_XS, LEFT_L1_ZS, size, outlet=-1, name='L1')
    if name == 'L1t':
        org = _t_for_tilt(20.0)
        return left_L1(20.0, float(org[0]), float(org[2]), size, outlet=-1, name='L1t')
    if name in LEFT_ALT_POS:
        o, a, n = LEFT_ALT_POS[name]
        return left_alt(name, PL.frame_from(o, a, n), size, outlet=-1)
    if name == 'R1':
        return right_R1(+1, size=size, name='R1')
    if name == 'R1m':
        return right_R1(-1, size=size, name='R1m')
    if name == 'R2':
        return right_R2(+1, size=size, name='R2')
    raise KeyError(name)


LEFT_NAMES = ['L1', 'L1t', 'L2', 'L3']
RIGHT_NAMES = ['R1', 'R1m', 'R2']
