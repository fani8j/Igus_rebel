"""All parts of the v8 tool in the PAD frame P (build.py moves them to link6)."""
import math, os, pickle
import numpy as np
import cadquery as cq
import params as P
import lib as L
C = P.C


def V(p):
    return L.V(p)


def abox(x, y, z):
    return L.aabox(x, y, z)


def cbox(name):
    d = P.BOXES[name]
    R = np.eye(3) if len(d) == 2 else P.Rotation.from_euler('y', d[2], degrees=True).as_matrix()
    return L.obox(d[0], R, d[1])


def beam(name):
    a, b, w, h = P.BEAMS[name]
    a, b = np.array(a, float), np.array(b, float); d = b - a; ln = np.linalg.norm(d); d /= ln
    x = np.array([0, 1.0, 0]) - d[1] * d; x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(d, x), d])
    return L.obox((a + b) / 2, R, [w, h, ln])


def Lcyl(p0, p1, r):
    """cylinder given in link6 coordinates, returned in P"""
    return L.ocyl(P.tf(P.T_LB, p0), P.tf(P.T_LB, p1), r)


def prism_y(pts_xz, y0, y1):
    """polygon in the (x, z) plane extruded along y"""
    pl = cq.Plane(origin=(0, y0, 0), xDir=(1, 0, 0), normal=(0, -1, 0))        # local y = world z
    return cq.Workplane(pl).polyline([(float(a), float(b)) for a, b in pts_xz]).close().extrude(-float(y1 - y0)).val()


def T_CAM_pt(x, u, t):
    return P.tf(P.T_CAM, (x, u, t))


def scn_pt(x, w, a):
    return P.tf(P.T_SCAN, (x, w, a))


def scn_box(x, w, a):
    c = scn_pt(sum(x) / 2, sum(w) / 2, sum(a) / 2)
    return L.obox(c, P.T_SCAN[:3, :3], [x[1] - x[0], w[1] - w[0], a[1] - a[0]])


# ============================================================================================ printed body
def hub_L():
    """hub disc + root gussets in the link6 frame, moved to P"""
    hub = L.zcyl(0, 0, P.HUB_Z0, P.HUB_Z1, P.HUB_D / 2)
    g, z = P.HUB_GUSSET, P.HUB_Z1
    gus = []
    # gussets along the outer faces of the neck roots (y = +-11.6) and at their x ends
    for sy, x0, x1 in ((1, -13.6, 24.6), (-1, -13.6, 1.7), (-1, 9.5, 24.6)):
        gus.append(L.extrude_poly_x([(sy * 11.1, z - 0.6), (sy * (11.6 + g), z - 0.6), (sy * (11.6 + g), z), (sy * 11.6, z + g), (sy * 11.1, z + g)], x0, x1))
    for x_face, sx, y0, y1 in ((-13.7, -1, 8.4, 11.6), (-13.7, -1, -11.6, -8.4)):
        gus.append(prism_y([(x_face - sx * 0.6, z - 0.6), (x_face + sx * g, z - 0.6), (x_face + sx * g, z), (x_face, z + g), (x_face - sx * 0.6, z + g)], y0, y1))
    # wedge gussets between the hub and the +x face of the widened neck (that face leans 50 deg outward from the disc)
    zl = P.HUB_Z1
    xw = P.tf(P.T_BL, (P.NECK_PX, 0, hub_line(P.NECK_PX, zl)))[0]
    t = P.T_BL[:3, :3] @ np.array([0, 0, 1.0])                        # up the wall face, link6
    for sy in (-1, 1):
        y0, y1 = sorted((sy * P.NECK_Y[0], sy * P.NECK_Y[1]))
        gus.append(prism_y([(xw - 1.0, P.ROOT_ZL), (xw + 4.0, P.ROOT_ZL), (xw + 4.0, zl), (xw + 4.0 * t[0], zl + 4.0 * t[2])], y0, y1))
    clip = L.zcyl(0, 0, P.HUB_Z0, zl + 12.0, P.HUB_D / 2)
    s = L.union([hub] + [q_.intersect(clip) for q_ in gus])
    cuts = [L.zcyl(0, 0, P.HUB_Z0 - 1, P.HUB_Z1 + P.HUB_GUSSET + 1, P.HUB_BORE / 2)]
    for (x, y) in P.FLANGE_HOLES:
        cuts.append(L.zcyl(x, y, P.HUB_Z0 - 1, P.HUB_Z1 + 1, C.M3_CLR / 2))
        cuts.append(cq.Solid.makeCone(C.M3_CLR / 2, 3.2, 1.5, V([x, y, P.HUB_Z1 - 1.5]), V([0, 0, 1])))
    return L.move(L.cut_all(s, cuts), P.T_LB)


def boss_outline():
    """seat boss outline in the (x, z) plane: flat seat at n = SEAT_N over u = SEAT_U, its two end faces run back along the seat normal into the -x web"""
    u0, u1 = P.SEAT_U

    def pt(u, n):
        p = P.seat_pt_P(u, 0.0, n)
        return np.array([p[0], p[2]])

    def to_web(u):
        a, b = pt(u, P.SEAT_N), pt(u, 0.0)
        q = a + (b - a) * ((P.SEAT_WEB_X - a[0]) / (b[0] - a[0]))
        return (P.SEAT_WEB_X, float(q[1]))
    return [tuple(pt(u0, P.SEAT_N)), tuple(pt(u1, P.SEAT_N)), (P.BOSS_TOP_X, P.BOSS_TOP_Z2), (P.BOSS_TOP_X + 0.8, P.BOSS_TOP_Z), (P.SEAT_WEB_X, P.BOSS_TOP_Z), to_web(u0)]


def hub_line(x, zl):
    """pad-frame z of the plane link6 z = zl at pad-frame x"""
    t, a = P.T_LB[:3, 3], math.radians(P.BEND_DEG)
    return float(t[2] + (zl + math.sin(a) * (x - t[0])) / math.cos(a))


def neck_px():
    """+x widening of the twin-wall neck: a strip on each wall out to x NECK_PX, rooted on the hub, and the rear web moved out with it"""
    def strip(x0, x1, z1, y0, y1):
        return prism_y([(x0, hub_line(x0, P.ROOT_ZL)), (x1, hub_line(x1, P.ROOT_ZL)), (x1, z1), (x0, z1)], y0, y1)
    walls = [strip(P.NECK_STRIP_X0, P.NECK_PX, 128.0, *sorted((sy * P.NECK_Y[0], sy * P.NECK_Y[1]))) for sy in (-1, 1)]
    return walls + [strip(P.WEB_PX[0], P.WEB_PX[1], P.WEB_REAR_Z1, -P.NECK_Y[1], P.NECK_Y[1])]


def seat_boss():
    return prism_y(boss_outline(), -P.SEAT_HY, P.SEAT_HY)


def boss_pockets():
    """a side pocket in each +-y face of the seat boss with a BOSS_POCKET_WALL rim; the middle |y| <= BOSS_SIDE_Y carries the inserts"""
    from shapely.geometry import Polygon

    def pt(u, n):
        p = P.seat_pt_P(u, 0.0, n)
        return (p[0], p[2])
    core = Polygon(boss_outline()).buffer(-P.BOSS_POCKET_WALL, join_style=2)
    side = core.intersection(Polygon([pt(60, P.SEAT_N - 3), pt(140, P.SEAT_N - 3), pt(140, -30), pt(60, -30)]))
    out = []
    for q in getattr(side, 'geoms', [side]):
        if q.area > 25:
            for sy in (-1, 1):
                y0, y1 = sorted((sy * P.BOSS_SIDE_Y, sy * (P.SEAT_HY + 0.01)))
                out.append(prism_y(list(q.exterior.coords)[:-1], y0, y1))
    return out


def lightening():
    ranges, hy, zf = P.BAR_POCKETS
    cuts = [abox(x, (-hy, hy), (P.BOSS_Z0 - 2.0, zf)) for x in ranges]
    nw = P.NECK_WINDOW
    z0, z1 = nw['z']; r = nw['x']
    win = [(r * math.cos(a), z1 - r + r * math.sin(a)) for a in np.linspace(0, math.pi, 13)] + [(r * math.cos(a), z0 + r + r * math.sin(a)) for a in np.linspace(math.pi, 2 * math.pi, 13)]
    cuts.append(prism_y(win, -13.0, 13.0))
    (ax0, ax1), (az0, az1) = P.CAM_PLATE_WINDOW
    cuts.append(abox((ax0, ax1), (P.CAM_PLATE_Y[0] - 1, P.CAM_PLATE_Y[1] + 1), (az0, az1)))
    (bx0, bx1), (by0, by1) = P.BACK_WINDOW
    cuts.append(abox((bx0, bx1), (by0, by1), (39.0, 43.5)))
    return cuts + boss_pockets()


def scan_cradle():
    k = P.CRADLE
    add = [scn_box((-k['hx'], k['hx']), (k['w0'], k['w0'] + k['t']), (k['a0'], k['a1']))]
    for sx in (-1, 1):
        add.append(scn_box(sorted((sx * k['inner_hx'], sx * k['hx'])), (k['side_w0'], k['w0'] + 0.5), (k['a0'], k['a1'])))
    add.append(scn_box((-7.05, -1.05), (k['w0'], k['w0'] + k['t']), (k['a1'] - 0.01, k['a1'] + 0.6)))     # 0.6 boss (as v7): 3 mm of web in front of the M1.4 hole at x -4.05
    return add


def decoder_pod():
    add = []
    for x, y1 in ((P.RAIL_LO_X, P.RAIL_LO_Y1), (P.RAIL_HI_X, P.RAIL_HI_Y1)):
        add.append(abox(x, (P.RAIL_Y0, y1), P.RAIL_Z))
    add.append(abox((P.RAIL_LO_X[1] - 0.5, P.RAIL_LO_X[1] + P.LIP_W + 0.2), (P.RAIL_Y0 + 6.0, P.RAIL_LO_Y1), P.LIP_Z_R))
    add.append(abox((P.RAIL_HI_X[0] - P.LIP_W - 0.2, P.RAIL_HI_X[0] + 0.5), (P.RAIL_Y0 + 6.0, P.RAIL_HI_Y1), P.LIP_Z_R))
    for x in P.STOP_POSTS:
        add.append(abox(x, P.STOP_Y, P.STOP_Z))
    add.append(abox((-39.2, -36.2), (-43.0, -39.0), (39.0, 42.8)))     # ties the lo rail / stop post into the camera back plates
    return add


def lugs():
    u, t = P.USB_LUG, P.TRUNK_LUG
    return [abox(u['x'], u['y'], u['z']), abox(t['x'], t['y'], t['z']),
            abox((1.0, 9.0), (-11.6, -8.4), (55.5, 58.5))]          # -y wall under the trunk port (else a 0.2 mm lip between the port and the wall's lower edge)


def access_columns(r=P.ACCESS_R, z0=P.HUB_Z1 - 0.01):
    """phi6 x 60 straight driver paths over the 6 flange screws (along link6 +z), in P"""
    return [Lcyl((x, y, z0), (x, y, P.HUB_Z1 + P.ACCESS_LEN), r) for x, y in P.FLANGE_HOLES]


def trunk_port():
    """clearance hole for the trunk through the -y wall: a circle of radius tube + TRUNK_PORT_CLR swept along the first bend (exact arc) and the straight after it"""
    a, c, b = [p for p in trunk_points()[:3]]
    d1 = (c - a) / np.linalg.norm(c - a); d2 = (b - c) / np.linalg.norm(b - c)
    R = P.TRUNK_BEND_R
    th = math.acos(np.clip(d1 @ d2, -1, 1)); t = R * math.tan(th / 2)
    ta = c - d1 * t; u = d2 - (d2 @ d1) * d1; u /= np.linalg.norm(u); O = ta + R * u
    at = lambda ph: O + R * (-u * math.cos(ph) + d1 * math.sin(ph))
    tb = at(th); end = tb + d2 * 6.0
    path = cq.Wire.assembleEdges([cq.Edge.makeThreePointArc(V(ta), V(at(th / 2)), V(tb)), cq.Edge.makeLine(V(tb), V(end))])
    circle = cq.Wire.makeCircle(P.TRUNK_OD / 2 + P.TRUNK_PORT_CLR, V(ta), V(d1))
    return cq.Solid.sweep(cq.Face.makeFromWires(circle), path)


def flange_holes_P():
    """6 x M3 clearance holes + 90 deg countersinks of the hub (as cut in hub_L), in P"""
    out = []
    for x, y in P.FLANGE_HOLES:
        out.append(L.move(L.zcyl(x, y, P.HUB_Z0 - 1, P.HUB_Z1 + 0.01, C.M3_CLR / 2), P.T_LB))
        out.append(L.move(cq.Solid.makeCone(C.M3_CLR / 2, 3.2, 1.5, V([x, y, P.HUB_Z1 - 1.5]), V([0, 0, 1])), P.T_LB))
    return out


def body_cuts():
    cuts = []
    for x in P.PAD_X:
        cuts.append(L.zcyl(x, 0, P.BOSS_Z0 - 1.0, P.BAR_FRONT + 1, P.PAD_HOLE_D / 2))
        cuts.append(L.zhex(x, 0, P.BAR_FRONT - P.HEX_POCKET_DEPTH, P.BAR_FRONT + 1, P.HEX_POCKET_AF))
    cuts.append(abox((-P.RELIEF_HX, P.RELIEF_HX), (-12.0, 12.0), P.RELIEF_Z))
    cuts.append(abox(*P.COLL_WINDOW))
    cuts.append(trunk_port())
    cuts += flange_holes_P()          # again after the union: neck walls / webs start inside the disc and must not refill the screw seats
    # collector screws: M3 clearance + countersink from the -y face
    for x, z in P.COLL_SCREWS:
        cuts.append(L.ocyl([x, -13.0, z], [x, -7.0, z], C.M3_CLR / 2))
        cuts.append(cq.Solid.makeCone(3.3, C.M3_CLR / 2, 1.6, V([x, -11.65, z]), V([0, 1, 0])))
    # camera screws: clearance through the plate, then the phi4 driver path toward +y through whatever is behind it
    for sx in (-1, 1):
        x = float(T_CAM_pt(sx * P.CAM_SCREW_X, 0, P.CAM_SCREW_T)[0]); z = float(T_CAM_pt(0, 0, P.CAM_SCREW_T)[2])
        cuts.append(L.ocyl([x, -33.0, z], [x, P.CAM_PLATE_Y[1] + 0.01, z], C.M3_CLR / 2))
        cuts.append(L.ocyl([x, P.CAM_PLATE_Y[1], z], [x, 40.0, z], P.CAM_DRIVER_R))
    # M4 heat-set inserts of the bag-cup receiver
    n = P.SEAT_N_P
    for u in P.M4_U:
        p = P.seat_pt_P(u)
        cuts.append(L.ocyl(p + n * 0.2, p - n * P.M4_DEPTH, P.M4_HOLE_D / 2))
        cuts.append(L.ocyl(p - n * (P.M4_DEPTH - 0.1), p - n * P.M4_TIP_DEPTH, P.M4_TIP_D / 2))
    # scanner engine screws: clearance through the +w wall, driver path onward in +w
    k = P.CRADLE
    for u, a in P.ENGINE_HOLES:
        cuts.append(L.ocyl(scn_pt(u, k['w0'] - 0.3, a), scn_pt(u, k['w0'] + k['t'] + 0.01, a), P.ENGINE_SCREW['clr_hole_d'] / 2))
        cuts.append(L.ocyl(scn_pt(u, k['w0'] + k['t'], a), scn_pt(u, k['w0'] + k['t'] + 30.0, a), P.ENGINE_SCREW['driver_d'] / 2))
    # tie slots
    cuts.append(abox((-45.0, 12.0), P.TIE_SLOT[0], P.TIE_SLOT[1]))
    u, t = P.USB_LUG, P.TRUNK_LUG
    cuts.append(abox(u['slot_x'], (u['y'][0] - 0.5, u['y'][1] + 0.5), u['slot_z']))
    cuts.append(abox((t['x'][0] - 1, t['x'][1] + 1), t['slot_y'], t['slot_z']))
    cuts += lightening()
    # link6 housing keep-out and the flange-screw driver paths
    cuts.append(Lcyl((0, 0, P.FLANGE_Z - 80.0), (0, 0, P.FLANGE_Z), P.LINK6_CLEAR_R))
    return cuts + access_columns(P.ACCESS_CUT_R)


BODY_INFO = {}


def tool_body():
    add = [cbox(n) for n in P.BOXES] + [beam(n) for n in P.BEAMS] + [seat_boss()] + neck_px() + scan_cradle() + decoder_pod() + lugs()
    s = add[0].fuse(*add[1:])
    s = s.fuse(hub_L())
    s = s.cut(*body_cuts())
    s = s.clean()
    solids = sorted(s.Solids(), key=lambda q: -q.Volume())
    BODY_INFO['n_solids_raw'] = len(solids); BODY_INFO['dropped_mm3'] = [round(q.Volume(), 2) for q in solids[1:]]
    return solids[0]


# ============================================================================================ bought / turned parts
def pad_body(x, inlet_hole=False):
    z = lambda d: P.LIP_Z - d
    prts = [L.zstadium(x, 0, z(1.5), z(0), 30.8, 4.8), L.zstadium(x, 0, z(8.0), z(1.5), 24.0, 3.6), L.zstadium(x, 0, z(14.0), z(8.0), 16.0, 4.0),
            L.zcyl(x, 0, z(25.5), z(14.0), 4.0), L.zcyl(x, 0, z(48.5), z(25.5), P.THREAD_R), L.zhex(x, 0, z(61.5), z(48.5), 8.0)]
    s = L.union(prts)
    if inlet_hole:
        s = s.cut(L.zcyl(x, 0, P.INLET_Z - 0.01, P.SPIGOT['thread_z'][1], P.M5_TAP_D / 2))
    return s


def elbow(i):
    x = P.PAD_X[i]; d = -1.0 if x > 0 else 1.0; zc = P.ELBOW_AXIS_Z
    col = L.zcyl(x, 0, P.INLET_Z - P.ELBOW_H, P.INLET_Z, P.ELBOW_D / 2)
    bar = L.ocyl([x, 0, zc], [x + d * P.ELBOW_BARREL, 0, zc], P.ELBOW_D / 2)
    return L.union([col, bar])


def nut(x, z0, z1, rot=0.0):
    n = L.zhex(x, 0, z0, z1, P.NUT_AF).cut(L.zcyl(x, 0, z0 - 1, z1 + 1, 5.0))
    if rot:
        a = math.radians(rot); T = np.eye(4); T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
        T[:2, 3] = np.array([x, 0.0]) - T[:2, :2] @ np.array([x, 0.0])
        n = L.move(n, T)
    return n


def washer(x):
    return L.zcyl(x, 0, P.WASHER_Z0, P.WASHER_Z1, P.WASHER['od'] / 2).cut(L.zcyl(x, 0, P.WASHER_Z0 - 1, P.WASHER_Z1 + 1, P.WASHER['id'] / 2))


def spigot():
    s = P.SPIGOT
    body = L.union([L.zcyl(0, 0, s['thread_z'][0] - 0.01, s['thread_z'][1], P.M5_TAP_D / 2), L.zhex(0, 0, s['hex_z'][0], s['hex_z'][1], s['hex_af']),
                    L.zcyl(0, 0, s['plug_z'][0], s['plug_z'][1] + 0.01, s['plug_d'] / 2)])
    groove = L.zcyl(0, 0, s['groove_z'][0], s['groove_z'][1], 4.0).cut(L.zcyl(0, 0, s['groove_z'][0] - 1, s['groove_z'][1] + 1, s['groove_d'] / 2))
    return body.cut(groove).cut(L.zcyl(0, 0, s['plug_z'][0] - 1, s['thread_z'][1] + 1, s['bore_d'] / 2))


def collector():
    """custom block: phi7 bore (front), phi3 cross passage to an M5 port on each x face, phi6 push-in cartridge port in the rear at x 4, 2 x M3 tapped from -y"""
    s = abox(P.COLL_X, P.COLL_Y, P.COLL_Z)
    z0, z1 = P.COLL_Z
    cuts = [L.zcyl(0, 0, P.BORE_Z0, z1 + 1, P.BORE_D / 2),
            L.ocyl([P.COLL_X[0] + P.M5_DEPTH - 1.0, 0, P.CROSS_Z], [P.COLL_X[1] - P.M5_DEPTH + 1.0, 0, P.CROSS_Z], P.CROSS_D / 2),
            L.ocyl([P.COLL_X[0] - 1, 0, P.FIT_Z], [P.COLL_X[0] + P.M5_DEPTH, 0, P.FIT_Z], P.M5_TAP_D / 2),
            L.ocyl([P.COLL_X[1] + 1, 0, P.FIT_Z], [P.COLL_X[1] - P.M5_DEPTH, 0, P.FIT_Z], P.M5_TAP_D / 2),
            L.zcyl(P.TRUNK_X, 0, z0 - 1, P.CART_Z1, P.CART_D / 2),
            L.zcyl(P.TRUNK_X, 0, P.CART_Z1 - 0.1, P.TUBE_SEAT_Z1, P.TRUNK_OD / 2 - 0.05),
            L.zcyl(P.TRUNK_X, 0, P.TUBE_SEAT_Z1 - 0.1, P.CROSS_Z, P.CROSS_D / 2),
            cq.Solid.makeSphere(P.CROSS_D / 2, V((P.TRUNK_X, 0, P.CROSS_Z)), angleDegrees1=-90, angleDegrees2=90, angleDegrees3=360)]
    for x, z in P.COLL_SCREWS:
        cuts.append(L.ocyl([x, P.COLL_Y[0] - 1, z], [x, P.COLL_Y[0] + 6.0, z], 1.25))
    return L.cut_all(s, cuts)


def fitting(sx):
    """straight M5 male - phi4 push-in fitting on a collector x face (proxy phi8)"""
    x0, x1 = P.FIT_X; z = P.FIT_Z
    s = L.union([L.ocyl([sx * x0, 0, z], [sx * x1, 0, z], P.FIT_D / 2), L.ocyl([sx * (x0 - P.FIT_THREAD), 0, z], [sx * (x0 + 0.01), 0, z], P.M5_TAP_D / 2)])
    return s.cut(L.ocyl([sx * (x0 - P.FIT_THREAD - 1), 0, z], [sx * (x1 + 1), 0, z], 1.25))


def tube(sx):
    a, b = np.array([sx * P.FIT_X[1], 0, P.FIT_Z]), np.array([sx * P.ELBOW_END_X, 0, P.ELBOW_AXIS_Z])
    d = (b - a) / np.linalg.norm(b - a) * 0.12          # ends stop 0.12 short (the tilted end faces would otherwise cut into the flat port faces)
    return L.ocyl(a + d, b - d, P.TUBE_OD / 2 - 0.05)


def fillet_path(pts, R, n=12):
    """polyline with tangent-arc fillets of radius R; asserts that every segment is long enough for the radius"""
    pts = [np.asarray(p, float) for p in pts]
    ts = [0.0]
    for i in range(1, len(pts) - 1):
        d1 = pts[i] - pts[i - 1]; d1 /= np.linalg.norm(d1); d2 = pts[i + 1] - pts[i]; d2 /= np.linalg.norm(d2)
        ts.append(R * math.tan(math.acos(np.clip(d1 @ d2, -1, 1)) / 2))
    ts.append(0.0)
    out = [pts[0]]; info = dict(bend_radius=R, bend_angles_deg=[], straight_mm=[])
    for i in range(len(pts) - 1):
        info['straight_mm'].append(float(np.linalg.norm(pts[i + 1] - pts[i]) - ts[i] - ts[i + 1]))
    assert min(info['straight_mm']) >= -1e-6, 'trunk: segment too short for bend radius %s: %s' % (R, info['straight_mm'])
    for i in range(1, len(pts) - 1):
        d1 = pts[i] - pts[i - 1]; d1 /= np.linalg.norm(d1); d2 = pts[i + 1] - pts[i]; d2 /= np.linalg.norm(d2)
        th = math.acos(np.clip(d1 @ d2, -1, 1))
        ta = pts[i] - d1 * ts[i]; u = d2 - (d2 @ d1) * d1; u /= np.linalg.norm(u); O = ta + R * u
        out += [O + R * (-u * math.cos(th * k / n) + d1 * math.sin(th * k / n)) for k in range(n + 1)]
        info['bend_angles_deg'].append(math.degrees(th))
    out.append(pts[-1])
    info['length_mm'] = float(sum(np.linalg.norm(b - a) for a, b in zip(out[:-1], out[1:])))
    return out, info


def trunk_points():
    c2 = np.array(P.TRUNK_PTS[-1], float)
    d = -P.ZL_P
    zl = P.tf(P.T_BL, c2)[2]
    return [np.array(p, float) for p in P.TRUNK_PTS] + [c2 + d * (zl - P.TRUNK_END_ZL)]


TRUNK_INFO = {}


def trunk_path():
    path, info = fillet_path(trunk_points(), P.TRUNK_BEND_R)
    assert info['bend_radius'] >= 15.0
    TRUNK_INFO.update(info)
    return path


def trunk_tube():
    """phi6 (modelled 5.9) swept along the filleted path"""
    path = trunk_path()
    pts = [path[0]]
    for p in path[1:]:
        if np.linalg.norm(p - pts[-1]) > 1e-3:
            pts.append(p)
    return L.tube_polyline([p.tolist() for p in pts], P.TRUNK_OD / 2 - 0.05)


def scanner_engine():
    s = scn_box((-P.ENGINE['long'] / 2, P.ENGINE['long'] / 2), (-P.ENGINE['thick'] / 2, P.ENGINE['thick'] / 2), (-P.ENGINE['depth'], 0.0))
    for u, a in P.ENGINE_HOLES:
        s = s.cut(L.ocyl(scn_pt(u, P.ENGINE['thick'] / 2 + 0.5, a), scn_pt(u, P.ENGINE['thick'] / 2 - 2.1, a), 0.7))
    return s


def decoder_board():
    return abox(*P.BOARD)


def gemini_pts():
    """Gemini 305 main solid vertices in the camera frame (x, u = up, t = optical axis); reuses the v7 cache (read only)"""
    cache = os.path.join(P.SCRATCH, 'g305_hull_cam.pkl')
    if os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    from OCP.STEPControl import STEPControl_Reader
    r = STEPControl_Reader(); r.ReadFile(P.GEMINI_STEP); r.TransferRoots()
    main = sorted(cq.Shape.cast(r.OneShape()).Solids(), key=lambda s: -s.Volume())[0]
    v, _ = main.tessellate(0.2, 0.3)
    v = np.array([p.toTuple() for p in v])
    return np.column_stack([v[:, 0] - 18.35, v[:, 2] + 17.2, -(v[:, 1] - 0.1)])


def _decimate(pts, n):
    from scipy.spatial import ConvexHull
    hv = pts[ConvexHull(pts).vertices]
    sel = [int(np.argmax(hv[:, 0]))]
    d = np.linalg.norm(hv - hv[sel[0]], axis=1)
    while len(sel) < min(n, len(hv)):
        k = int(np.argmax(d)); sel.append(k); d = np.minimum(d, np.linalg.norm(hv - hv[k], axis=1))
    return hv[sel]


def gemini_hull():
    return L.move(L.hull_solid(_decimate(gemini_pts(), 96)), P.T_CAM)


def build_parts():
    out = []

    def add(name, shape, kind='purchased', **kw):
        out.append(dict(name=name, shape=shape, kind=kind, **kw))
    M = P.MASS_PURCHASED
    add('tool_body', tool_body(), 'printed', material=P.PRINT_MATERIAL, orient='build up = link6 -x (-xL): least support, neck-root layers along the neck; see data/verify.json printability')
    for i, x in enumerate(P.PAD_X):
        n = 'LMR'[i]
        add('pad_%s' % n, pad_body(x, inlet_hole=(n == 'M')), mass=M['pad'], code=P.PAD['code'])
        add('nut_front_%s' % n, nut(x, P.NUT_FRONT_Z0, P.NUT_FRONT_Z1), mass=M['nut'], code='M10x1 nut 14 AF x 3')
        add('washer_%s' % n, washer(x), mass=M['washer'], code='steel washer 10.5/20/1')
        add('nut_rear_%s' % n, nut(x, P.NUT_REAR_Z0, P.NUT_REAR_Z1, 30.0 if n == 'M' else 0.0), mass=M['nut'], code='M10x1 nut 14 AF x 3')
    for i, sx, n in ((0, -1, 'L'), (2, 1, 'R')):
        add('elbow_%s' % n, elbow(i), mass=M['elbow'], code=C.PAD_FITTING['code'])
        add('fit_%s' % n, fitting(sx), mass=M['fitting'], code='straight push-in fitting M5 - phi4 (part to choose)')
        add('tube_%s' % n, tube(sx), mass=M['tube'], code='PU tube 4 mm OD, straight')
    sp = spigot()
    add('spigot', sp, mass=sp.Volume() * P.DENS_ALU, code='turned spigot, aluminium (custom)')
    cb = collector()
    add('collector', cb, mass=cb.Volume() * P.DENS_POM + P.CARTRIDGE_KG, code='custom 3->1 block, POM (mass = computed body + 2 g push-in cartridge)')
    add('trunk_tube', trunk_tube(), mass=M['trunk'], code='PU tube 6 mm OD (stub to 10 mm below the flange plane)')
    add('scanner_se4710', scanner_engine(), mass=M['scanner'], code='Zebra SE4710')
    add('decoder_pl3307', decoder_board(), mass=M['decoder'], code='Zebra PL3307-B')
    add('camera_gemini305', gemini_hull(), mass=M['camera'], code='Orbbec Gemini 305 (hull of the vendor STEP)')
    return out
