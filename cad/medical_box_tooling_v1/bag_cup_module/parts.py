"""bag_cup_module parts in the cartridge frame C (see params.py).  build_module(size, outlet) -> list of dict(name, shape, kind, mass, ...).
Printed: cup_cartridge, receiver_core (seat plate + outlet boss; place.py adds the arm-specific mount).  Purchased: bellows cup (proxy), G1/8 brass inserts, dowels, thumb screw, O-ring, push-in fitting, tube stub."""
import math, os
import numpy as np
import cadquery as cq
import params as P
import importlib.util


def _lib():
    spec = importlib.util.spec_from_file_location('bag_v7_lib', os.path.join(P.V7DIR, 'lib.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


L = _lib()                      # read-only reuse of the v7 CadQuery helpers (move, obox, ocyl, hull_solid, ...)
V = L.V
EX = np.array([1.0, 0, 0]); EY = np.array([0, 1.0, 0]); EZ = np.array([0, 0, 1.0])


def cyl(p0, p1, r):
    return L.ocyl(p0, p1, r)


def clean(s):
    return cq.Workplane(obj=s).clean().val()


def cut_all(s, tools):
    for t in tools:
        s = s.cut(t)
    return s


def tube_path(pts, r):
    return L.tube_polyline([list(p) for p in pts], r)


# ============================================================================================ the cup (proxy)
def cup_dims(size=None):
    c = P.CUPS[size or P.CUP_SIZE]
    f = c['od_min'] / 34.5
    return c, f


def cup_profile(size=None):
    """outer profile (a, r) from the shoulder (a = 0) to the lip (a = H); B30 numbers scaled in a by H/26.2 and in r by OD/34.5 (convolution shape is a proxy, ASSUMED)"""
    c, f = cup_dims(size)
    H = c['height']; sa = H / 26.2
    Rc = c['od_min'] / 2
    Rl = c['od_min'] * P.LIP_OD_RATIO / 2
    pts = [(4.0, 7.0), (8.0 * sa, 12.0 * f), (11.0 * sa, Rc), (14.0 * sa, 13.0 * f), (18.0 * sa, Rc), (22.0 * sa, 0.5 * (Rc + Rl)), (H, Rl)]
    return pts, Rl


def cup(size=None):
    """hollow revolved bellows proxy + G1/8 male thread + 14 AF hex; frame C: shoulder plane x = X_END, axis along +x at height Z_AX, lip at x = X_END + H"""
    c, f = cup_dims(size)
    H = c['height']
    pts, Rl = cup_profile(size)
    outer = [(0.0, 0.0), (0.0, 7.0), (4.0, 7.0)] + pts[1:] + [(H, 0.0)]
    w = P.CUP_WALL
    inner = [(3.0, 0.0)] + [(a, max(r - w, 0.5)) for a, r in pts[:-1]] + [(H + 0.01, Rl - 3.0), (H + 0.01, 0.0)]
    def rev(pp):
        return cq.Workplane('XY').polyline(pp).close().revolve(360, (0, 0, 0), (1, 0, 0)).val()
    body = rev(outer)
    cav = rev(inner)
    s = body.cut(cav)
    hexs = cq.Workplane('YZ').polygon(6, P.CUP_FITTING['hex_af'] / math.cos(math.radians(30))).extrude(P.CUP_FITTING['hex_t']).val()    # hex prism along +x from 0 to 4
    thread = cyl([-P.CUP_FITTING['thread_len'], 0, 0], [0.01, 0, 0], 9.7 / 2)
    s = s.fuse(hexs).fuse(thread)
    return clean(L.move(s, _T([P.X_END, 0, P.Z_AX])))


def _T(t):
    T = np.eye(4); T[:3, 3] = t; return T


# ============================================================================================ cartridge
def cup_cartridge(size=None):
    base = cq.Workplane('XY').box(P.BASE_X[1] - P.BASE_X[0], 2 * P.BASE_HY, P.BASE_T, centered=(True, True, False)).edges('|Z').fillet(P.BASE_R).val()
    base = L.move(base, _T([0.5 * (P.BASE_X[0] + P.BASE_X[1]), 0, 0]))
    boss = cyl([P.BOSS_X0, 0, P.Z_AX], [P.X_END, 0, P.Z_AX], P.BOSS_R)
    s = base.fuse(boss)
    tools = []
    # air channel: vertical from the seal face, printed 90 deg elbow, horizontal to the insert bore floor
    xf = P.X_END - P.INSERT['hole_depth']                       # insert hole floor x = 6.5
    tools += [cyl([0, 0, -0.1], [0, 0, P.Z_AX], P.CHAN_D / 2), cq.Solid.makeSphere(P.CHAN_D / 2, V((0, 0, P.Z_AX))), cyl([0, 0, P.Z_AX], [xf + 0.5, 0, P.Z_AX], P.CHAN_D / 2)]
    tools.append(cyl([xf, 0, P.Z_AX], [P.X_END + 0.1, 0, P.Z_AX], P.INSERT['hole_d'] / 2))
    # O-ring groove on the seat face (z = 0 .. depth)
    ring = cyl([0, 0, -0.1], [0, 0, P.OR['groove_depth']], P.OR['groove_od'] / 2).cut(cyl([0, 0, -0.2], [0, 0, P.OR['groove_depth'] + 0.1], P.OR['groove_id'] / 2))
    tools.append(ring)
    # dowel holes: +y round, -y slot along y
    (px, py1), (_, py2) = P.PIN_XY
    tools.append(cyl([px, py1, -0.1], [px, py1, P.PIN_DEPTH_CART], P.PIN['hole_cart'] / 2))
    slot = cq.Workplane('XY').workplane(offset=-0.1).center(px, py2).slot2D(P.PIN_SLOT + P.PIN['hole_cart'], P.PIN['hole_cart'], 90).extrude(P.PIN_DEPTH_CART + 0.1).val()
    tools.append(slot)
    # thumb screw: closed through hole (the screw is captive in the cartridge by an E-clip in an underside pocket)
    sx, sy = P.SCREW['xy']
    tools.append(cyl([sx, sy, -0.1], [sx, sy, P.BASE_T + 0.1], P.SCREW['clear'] / 2))
    tools.append(cyl([sx, sy, -0.1], [sx, sy, P.CLIP_POCKET['depth']], P.CLIP_POCKET['d'] / 2))
    return clean(cut_all(s, tools))


# ============================================================================================ receiver core (seat plate + outlet boss)
def receiver_core(outlet=+1):
    """outlet = +1 / -1: the fitting boss leaves along +y_C / -y_C"""
    plate = cq.Workplane('XY').box(P.SEAT_X[1] - P.SEAT_X[0], 2 * P.SEAT_HY, P.SEAT_T, centered=(True, True, False)).edges('|Z').fillet(P.BASE_R).val()
    plate = L.move(plate, _T([0, 0, -P.SEAT_T]))
    y0, y1 = outlet * (P.SEAT_HY - 0.0), outlet * (P.SEAT_HY + P.OUT_BOSS_LEN)
    boss = cyl([0, y0, P.OUT_Z], [0, y1, P.OUT_Z], P.OUT_BOSS_R)
    s = plate.fuse(boss)
    tools = []
    yf = outlet * (P.SEAT_HY + P.OUT_BOSS_LEN - P.INSERT['length'])          # insert inner face
    tools += [cyl([0, 0, 0.1], [0, 0, P.OUT_Z], P.CHAN_D / 2), cq.Solid.makeSphere(P.CHAN_D / 2, V((0, 0, P.OUT_Z))), cyl([0, 0, P.OUT_Z], [0, yf - outlet * 0.5, P.OUT_Z], P.CHAN_D / 2)]
    yfh = outlet * (P.SEAT_HY + P.OUT_BOSS_LEN - P.INSERT['hole_depth'])
    tools.append(cyl([0, yfh, P.OUT_Z], [0, outlet * (P.SEAT_HY + P.OUT_BOSS_LEN + 0.1), P.OUT_Z], P.INSERT['hole_d'] / 2))
    sx, sy = P.SCREW['xy']
    tools.append(cyl([sx, sy, -P.SCREW_INSERT['depth']], [sx, sy, 0.1], P.SCREW_INSERT['hole_d'] / 2))
    for (px, py) in P.PIN_XY:
        tools.append(cyl([px, py, -P.PIN['press']], [px, py, 0.1], P.PIN['hole_rec'] / 2))
    return clean(cut_all(s, tools))


# ============================================================================================ purchased hardware (frame C)
def brass_insert(x0, x1, y, z, axis):
    """G1/8 insert as a tube OD 12 / ID 9.73 along `axis` from p0 to p1"""
    p0 = np.array(axis['p0'], float); p1 = np.array(axis['p1'], float)
    return cyl(p0, p1, P.INSERT['od'] / 2).cut(cyl(p0 - (p1 - p0) * 0.01, p1 + (p1 - p0) * 0.01, 9.73 / 2))


def hardware(outlet=+1, size=None):
    hw = []
    # insert in the cartridge (G1/8, along +x at the cup axis)
    ins_c = brass_insert(0, 0, 0, 0, dict(p0=[P.BOSS_X_INS0, 0, P.Z_AX], p1=[P.X_END, 0, P.Z_AX]))
    hw.append(dict(name='insert_g18_cartridge', shape=ins_c, kind='purchased', mass=P.INSERT['mass'], code=P.INSERT['code'], host=['cup_cartridge']))
    yin = outlet * (P.SEAT_HY + P.OUT_BOSS_LEN)
    ins_r = brass_insert(0, 0, 0, 0, dict(p0=[0, yin - outlet * P.INSERT['length'], P.OUT_Z], p1=[0, yin, P.OUT_Z]))
    hw.append(dict(name='insert_g18_receiver', shape=ins_r, kind='purchased', mass=P.INSERT['mass'], code=P.INSERT['code'], host=['receiver']))
    # dowels
    for i, (px, py) in enumerate(P.PIN_XY):
        hw.append(dict(name='dowel_%d' % i, shape=cyl([px, py, -P.PIN['press']], [px, py, P.PIN['protrude']], P.PIN['d'] / 2), kind='purchased', mass=P.PIN['mass'], code=P.PIN['code'],
                       host=['receiver']))
    # thumb screw: head on the cartridge top, shank down into the receiver insert
    sx, sy = P.SCREW['xy']
    hd = cyl([sx, sy, P.BASE_T], [sx, sy, P.BASE_T + P.SCREW['head_h']], P.SCREW['head_d'] / 2)
    sh = cyl([sx, sy, P.BASE_T - P.SCREW['length']], [sx, sy, P.BASE_T + 0.01], P.SCREW['d'] / 2)
    g0, g1 = P.SCREW['groove_z']
    groove = cyl([sx, sy, g0], [sx, sy, g1], P.SCREW['d'] / 2 + 0.1).cut(cyl([sx, sy, g0 - 0.1], [sx, sy, g1 + 0.1], P.SCREW['groove_d'] / 2))      # annulus to remove from the shank
    hw.append(dict(name='thumb_screw_m4', shape=hd.fuse(sh).cut(groove), kind='purchased', mass=P.SCREW['mass'], code=P.SCREW['code'] + ' with a turned E-clip groove d3.2 x 0.7', host=['receiver']))
    c0, c1 = P.RETAIN_CLIP['z']
    clip = cyl([sx, sy, c0], [sx, sy, c1], P.RETAIN_CLIP['od'] / 2).cut(cyl([sx, sy, c0 - 0.1], [sx, sy, c1 + 0.1], P.SCREW['groove_d'] / 2))
    hw.append(dict(name='retaining_clip', shape=clip, kind='purchased', mass=P.RETAIN_CLIP['mass'], code=P.RETAIN_CLIP['code'], host=['thumb_screw_m4', 'cup_cartridge']))
    # O-ring in the groove (free state; protrudes 0.35 mm below the seat plane = the designed squeeze)
    r_c = (P.OR['id'] + P.OR['cs']) / 2
    # ring top at the groove floor (z = groove_depth): centre z = groove_depth - cs/2 -> its lower 0.35 mm stands proud of the seat plane (= squeeze, 23 %)
    tor = cq.Solid.makeTorus(r_c, P.OR['cs'] / 2, V((0, 0, P.OR['groove_depth'] - P.OR['cs'] / 2)), V((0, 0, 1)))
    hw.append(dict(name='o_ring', shape=tor, kind='purchased', mass=P.OR['mass'], code=P.OR['code'], host=['cup_cartridge', 'receiver']))
    # push-in fitting (G1/8 male thread inside the receiver insert, body outside) + tube stub
    y_face = outlet * (P.SEAT_HY + P.OUT_BOSS_LEN)
    ax = np.array([0, outlet, 0.0])
    p_th0 = np.array([0, y_face, P.OUT_Z]) - ax * P.FITTING['thread_len']
    thread = cyl(p_th0, np.array([0, y_face, P.OUT_Z]) + ax * 0.01, 9.7 / 2)
    bodyf = cyl(np.array([0, y_face, P.OUT_Z]), np.array([0, y_face, P.OUT_Z]) + ax * P.FITTING['body_len'], P.FITTING['body_d'] / 2)
    hw.append(dict(name='pushin_fitting', shape=thread.fuse(bodyf), kind='purchased', mass=P.FITTING['mass'], code=P.FITTING['code'], host=['receiver']))
    stub = cyl(np.array([0, y_face, P.OUT_Z]) + ax * (P.FITTING['body_len'] - 0.5), np.array([0, y_face, P.OUT_Z]) + ax * (P.FITTING['body_len'] + 14.0), P.TUBE['od'] / 2)
    hw.append(dict(name='tube_stub', shape=stub, kind='purchased', mass=0.0012, code=P.TUBE['code'] + ' (14 mm stub; continues down the arm)', host=['pushin_fitting']))
    return hw


def build_module(size=None, outlet=+1, with_cup=True):
    """frame-C parts (the arm-specific mount is added by place.py to the receiver)"""
    out = []
    c = P.CUPS[size or P.CUP_SIZE]
    if with_cup:
        out.append(dict(name='bag_cup', shape=cup(size), kind='purchased', mass=c['mass'], code=c['code'], host=['insert_g18_cartridge']))
    out.append(dict(name='cup_cartridge', shape=cup_cartridge(size), kind='printed', material=P.PRINT_MATERIAL, orient='seat face down on the bed (O-ring groove face, flat), boss axis along +x: the boss is a horizontal cylinder, add 45 deg teardrop to the insert hole if the slicer bridges it'))
    out.append(dict(name='receiver_core', shape=receiver_core(outlet), kind='printed', material=P.PRINT_MATERIAL, orient='seat face DOWN on the bed (sealing face, best flatness)'))
    out += hardware(outlet, size)
    return out


def mass_of(d):
    if d['kind'] == 'printed':
        return d['shape'].Volume() * P.PRINT_DENSITY * P.PRINT_FILL_EQ
    return d['mass']
