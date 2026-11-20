"""All parts of the left suction tool v7 (PAD frame; build.py moves them to link6)  [v6 text: All parts of the left suction tool v6 (v5 + SE4710 + PL3307-B) in the link6 frame (mm).  build_parts() -> list of dicts
(name, shape, kind = printed|purchased, + mass / material / print orientation notes).
One printed body (tool_body) + purchased parts: 3 pads, 3 elbows, 6 nuts, 3 washers, 3 tubes, collector, trunk stub, camera, SE4710 engine, PL3307-B board."""
import math, os, pickle
import numpy as np
import cadquery as cq
import params as P
import lib as L
C = P.C

Lz = P.LIP_Z
T_CAM = P.T_CAM
YC, ZC = float(T_CAM[1, 3]), float(T_CAM[2, 3])
CA, SA = T_CAM[1, 1], T_CAM[2, 1]            # cos / sin of the camera tilt


def cam_pt(x, u, t):
    return (T_CAM @ np.array([x, u, t, 1.0]))[:3]


def cam_box(x0, x1, u0, u1, t0, t1):
    return L.obox(cam_pt((x0 + x1) / 2, (u0 + u1) / 2, (t0 + t1) / 2), T_CAM[:3, :3], [x1 - x0, u1 - u0, t1 - t0])


CX = P.COLL_ZC
T_SCAN = P.T_SCAN
E_ = P.ENGINE


def scn_pt(x, w, a):
    return (T_SCAN @ np.array([x, w, a, 1.0]))[:3]


def scn_box(x0, x1, w0, w1, a0, a1):
    return L.obox(scn_pt((x0 + x1) / 2, (w0 + w1) / 2, (a0 + a1) / 2), T_SCAN[:3, :3], [x1 - x0, w1 - w0, a1 - a0])


# cradle frame numbers (scanner frame: x = tool x, w = across the engine thickness (+w = down/+y), a = scan axis)
W_LO = -(E_['thick'] / 2 + P.ENG_PRESS_GAP)              # pocket -w face (engine pressed against the -w wall)
W_HI = E_['thick'] / 2 + P.ENG_CLR_W
A_REAR = -(E_['depth'] + 0.5)                            # pocket rear face
A_BACK = A_REAR - P.CRADLE_WALL                          # rear wall outer face
PX = E_['long'] / 2 + P.ENG_CLR_X


def scanner_features():
    """(solids to add, cuts) of the scanner cradle (U channel: -w wall + two side walls, open to the front, the +w side and the rear), neck plate and decoder tray, link6 frame"""
    add, cut = [], []
    hx = P.CRADLE_HX; cw = P.CRADLE_WALL
    add.append(scn_box(-hx, hx, W_LO - cw, W_LO + 0.01, A_REAR - 3.4, 0.0))                                 # -w wall (engine pressed against it); 3.4 mm longer at the rear (camera-driver tunnel keeps 3 mm of wall)
    add.append(scn_box(-7.05, -1.05, W_LO - cw, W_LO + 0.01, -0.01, 0.6))                                    # 6 x 0.6 mm boss in front of the M1.4 hole at (x -4.05, a -3.3): 3 mm of web (the engine hole is only 3.3 mm behind its front face)
    for sx in (-1, 1):
        x0, x1 = sorted((sx * PX, sx * hx))                                                                 # side walls 4.05 mm (the camera-driver tunnel grooves them by 0.8 mm)
        add.append(scn_box(x0, x1, W_LO - cw, 1.0, A_REAR, 0.0))                                           # side walls (-w half of the engine thickness)
    z0, z1, z2 = P.NECK_Z
    add.append(L.extrude_poly_x([(P.NECK_Y[0], z0), (P.NECK_Y[0], z1), (P.NECK_Y[1], z2), (P.NECK_Y[1], z0)], P.STEM_HX - cw, P.STEM_HX))   # right stem wall extension carrying the cradle
    # decoder tray (+x side): stop bridge + two end posts, outer wall, roof bars, ledges
    y0, ys = P.POD_Y1, P.POD_STOP_Y
    xw0, xw1 = P.POD_X_WALL
    fz, rz = P.POD_FLOOR_Z, P.POD_ROOF_Z
    add += [L.aabox((hx - 0.01, xw1), ys, rz),                                                                                # stop bridge (roof level)
            L.aabox((hx - 0.01, hx + P.POD_POST_W), ys, (fz[0], rz[1])), L.aabox((xw0 - P.POD_POST_W, xw1), ys, (fz[0], rz[1])),   # end posts
            ] + [L.aabox((xw0, xw1), (yc - 4.0, yc + 4.0), (fz[0], rz[1])) for yc in (y0 + 4.0, ys[1] - 4.0 - 6.0)] + [L.aabox(P.POD_BAR_OUT_X, (yc - 4.0, yc + 4.0), rz) for yc in (y0 + 4.0, ys[1] - 4.0 - 6.0)] + [      # outer wall as 3 columns (8 mm long) joined by the ledge; roof tabs on the columns
            L.aabox(P.POD_BAR_IN_X, (y0, ys[1]), rz),                                                                         # inner roof bar
            L.aabox(P.LEDGE_IN_X, (y0, ys[1]), fz), L.aabox(P.LEDGE_OUT_X, (y0, ys[1]), fz)]                                  # ledges
    for u, a in P.ENGINE_HOLES:                                                                            # M1.4 clearance holes through the -w wall
        cut.append(L.ocyl(scn_pt(u, W_LO + 0.2, a), scn_pt(u, W_LO - cw - 2.0, a), P.ENGINE_SCREW['clr_hole_d'] / 2))
    for sx in (-1, 1):                                                                                     # camera screw driver tunnels through the -w wall (camera is fitted before the engine)
        x = sx * P.CAM_SCREW_X
        z = float(pa_cam(x, 0.0, P.CAM_SCREW_T)[2])
        cut.append(L.ocyl([x, P.STEM_Y0 - 70.0, z], [x, P.STEM_Y0 + 0.5, z], P.CAM_DRIVER_R))
    return add, cut


def nothing(*a):
    return None


# ============================================================================================ the printed body
def pa_cam(x, u, t):
    return cam_pt(x, u, t)


def halfspace_L(sign, size=600.0):
    """big box on one side of the mitre plane (link6 frame): sign +1 = the pad (upper) side, -1 = the hub (lower) side"""
    n = P.N_MITRE_L
    a = np.array([0, 1.0, 0]); x = np.cross(a, n); x /= np.linalg.norm(x); y = np.cross(n, x)
    R = np.stack([x, y, n], axis=1)
    return L.obox(P.B_L + sign * n * size / 2, R, [size, size, size])


def lower_L():
    """hub plate + vertical lower stem (below the mitre plane) + 45 deg gussets, link6 frame; flange holes / CSK / bore are cut here"""
    hx, y0, y1 = P.STEM_HX, P.STEM_Y0, P.STEM_Y1
    hub = L.zcyl(0, 0, P.HUB_Z0, P.HUB_Z1, P.HUB_D / 2)
    ztop = P.ZB + 40.0
    stem = L.aabox((-hx, hx), (y0, y1), (P.HUB_Z1 - 0.01, ztop))
    stem = stem.cut(L.aabox((-P.CAV_HX, P.CAV_HX), (-P.CAV_Y1, P.CAV_Y1), (P.HUB_Z1, ztop + 1)))              # closed box (-y wall kept) up to the mitre
    stem = stem.intersect(halfspace_L(-1))
    gus = []
    for k in range(12):
        phi = math.radians(30.0 * k)
        rs = min(hx / max(abs(math.cos(phi)), 1e-9), (y1 if math.sin(phi) >= 0 else -y0) / max(abs(math.sin(phi)), 1e-9))
        rs = min(rs, 28.0 - 3.0)
        h = P.HUB_D / 2 - rs + 0.3
        g = L.extrude_poly_x([(rs - 0.5, P.HUB_Z1 - 0.01), (P.HUB_D / 2 - 0.3, P.HUB_Z1 - 0.01), (rs - 0.5, P.HUB_Z1 + h)], -1.5, 1.5)
        a_ = phi - math.pi / 2
        T = np.eye(4); T[:2, :2] = [[math.cos(a_), -math.sin(a_)], [math.sin(a_), math.cos(a_)]]
        g = L.move(g, T)
        if 120.0 < 30.0 * k < 240.0:                       # gussets on the outside (-x) of the bend would end in a free fin above the receding stem face: clip them at the mitre plane
            g = g.intersect(halfspace_L(-1))
        gus.append(g)
    s = L.union([hub, stem] + gus)
    cuts = [L.zcyl(0, 0, P.HUB_Z0 - 1, P.HUB_Z1 + 1, P.HUB_BORE / 2)]
    for (x, y) in P.FLANGE_HOLES:
        cuts.append(L.zcyl(x, y, P.HUB_Z0 - 1, P.HUB_Z1 + 1, C.M3_CLR / 2))
        cuts.append(cq.Solid.makeCone(C.M3_CLR / 2, 3.2, 1.5, L.V([x, y, P.HUB_Z1 - 1.5]), L.V([0, 0, 1])))
    return L.cut_all(s, cuts)


def upper_P():
    """everything above the mitre plane (pad frame): stem (C-section, -y wall closed up to CLOSED_WALL_ZP), shelf, cheeks, pad bar, lug, scanner cradle + decoder tray (all as v6)"""
    hx, y0, y1 = P.STEM_HX, P.STEM_Y0, P.STEM_Y1
    zlo = P.ZBP - 20.0
    stem = L.aabox((-hx, hx), (y0, y1), (zlo, P.SKIN_Z0 + 0.01))
    stem = stem.cut(L.aabox((-P.CAV_HX, P.CAV_HX), (y0 - 2.0, P.CAV_Y1), (P.CLOSED_WALL_ZP, P.SKIN_Z0)))          # open toward -y above CLOSED_WALL_ZP
    stem = stem.cut(L.aabox((-P.CAV_HX, P.CAV_HX), (-P.CAV_Y1, P.CAV_Y1), (zlo - 1, P.CLOSED_WALL_ZP + 0.01)))     # hollow closed box below it
    stem = stem.intersect(L.move(halfspace_L(+1), P.T_LB))
    shelf = L.union([L.aabox(sorted((sx * (P.CAV_HX - P.LEDGE_W), sx * (P.CAV_HX + 0.01))), (P.SHELF_Y0, y0 + 0.01), (P.SHELF_Z0, P.SHELF_Z1)) for sx in (-1, 1)])
    cheeks = [L.aabox(sorted((sx * P.CAV_HX, sx * hx)), (P.CHEEK_Y0, y0 + 0.01), (P.SHELF_Z1 - 0.01, P.CHEEK_Z1)) for sx in (-1, 1)]
    skin = L.zstadium(0, 0, P.SKIN_Z0, P.SKIN_Z1, P.BAR_LEN, 2 * P.BAR_HY)
    bosses = [L.zcyl(x, 0, P.BOSS_Z0, P.SKIN_Z0 + 0.01, P.BOSS_D / 2) for x in P.PAD_X]
    ribs = [L.aabox(sorted((sx * P.RIB_X[0], sx * P.RIB_X[1])), sorted((sy * P.RIB_Y[0], sy * P.RIB_Y[1])), (P.RIB_Z0, P.SKIN_Z0 + 0.01))
            for sx in (-1, 1) for sy in (-1, 1)]
    cl = P.CABLE_LUG
    lug = L.aabox(cl['x'], cl['y'], cl['z'])
    sc_add, sc_cut = scanner_features()
    s = L.union([stem, shelf] + cheeks + [skin] + bosses + ribs + [lug] + sc_add)
    cuts = []
    for x in P.PAD_X:
        cuts.append(L.zcyl(x, 0, P.BOSS_Z0 - 1, P.SKIN_Z1 + 1, P.PAD_HOLE_D / 2))
        cuts.append(L.zhex(x, 0, P.SKIN_Z1 - P.HEX_POCKET_DEPTH, P.SKIN_Z1 + 1, P.HEX_POCKET_AF))
    for sx in (-1, 1):
        cuts.append(L.aabox(sorted((sx * (P.CAV_HX - 0.1), sx * (hx + 0.1))), (P.COLL_YC - 4.9, P.COLL_YC + 4.9), (P.COLL_ZC - 4.9, P.CHEEK_Z1 + 1)))
        cuts.append(L.aabox(sorted((sx * (P.CAV_HX - 0.1), sx * (hx + 0.1))), (P.CHEEK_Y0 - 1.0, P.COLL_YC + 4.9), (P.COLL_ZC - 4.9, P.COLL_ZC + 4.9)))
    for sx in (-1, 1):
        x = sx * P.CAM_SCREW_X
        cuts.append(L.ocyl(pa_cam(x, -34.0, P.CAM_SCREW_T), pa_cam(x, -P.CAM_HALF + 0.01, P.CAM_SCREW_T), 1.7))
    cuts.append(L.aabox((-12.0, 12.0), (P.CAV_Y1 - 1.0, P.STEM_Y1 + 1.0), (P.NUT_REAR_Z0 - 0.6, P.BOSS_Z0)))
    cuts.append(L.aabox(P.CABLE_LUG['slot_x'], (cl['y'][0] - 1.0, cl['y'][1] + 0.5), P.CABLE_LUG['slot_z']))
    cuts += sc_cut
    return L.cut_all(s, cuts)


def access_columns_P():
    """phi6 x 60 mm driver columns over the 6 flange screws (along the flange axis, screw 5 tilted 10 deg toward -y), in the pad frame"""
    out = []
    for k, (x, y) in enumerate(P.FLANGE_HOLES):
        p0 = np.array([x, y, P.HUB_Z1 - 0.01])
        out.append(L.move(L.ocyl(p0, p0 + P.access_dir_L(k) * P.ACCESS_LEN, P.ACCESS_R), P.T_LB))
    return out


def tool_body(access_cut=True):
    """the ONE printed body in the PAD frame: lower part (hub + vertical stem, built in link6) + mitre + upper part (v6 stem / bay / bar / cradle / tray)"""
    lower = L.move(lower_L(), P.T_LB)
    s = L.union([lower, upper_P()])
    if access_cut:
        s = L.cut_all(s, access_columns_P())
    big = [so for so in s.Solids() if so.Volume() > 1000.0]            # v6 left a 50 mm3 loose island at the -x cheek end (cut off by the slot + channel): dropped
    return big[0] if len(big) == 1 else cq.Compound.makeCompound(big)


# ============================================================================================ purchased parts
def pad_body(x):
    """ZP2-T4030WNK10-B5 proxy from the catalog drawing (lip at z = LIP_Z, oval long axis along X); M5 female inlet at the rear hex (no fitting)"""
    z = lambda d: Lz - d
    prts = [L.zstadium(x, 0, z(1.5), z(0), 30.8, 4.8),                 # lip
            L.zstadium(x, 0, z(8.0), z(1.5), 24.0, 3.6),               # pad skirt (frustum approximated)
            L.zstadium(x, 0, z(14.0), z(8.0), 16.0, 4.0),              # pad adapter
            L.zcyl(x, 0, z(25.5), z(14.0), 4.0),                       # guide rod
            L.zcyl(x, 0, z(48.5), z(25.5), P.THREAD_R),                # M10x1 thread zone
            L.zhex(x, 0, z(61.5), z(48.5), 8.0)]                       # inlet hex 8 AF (rear end, z = 97.5)
    return L.union(prts)


COLL_C_X = 28.0           # |x| of the corner C where the outer tubes straighten out toward the collector port


def elbow_dir(i):
    """horizontal outlet direction of the swivel elbow on pad i: straight toward the corner C of its tube (M: toward -y)"""
    x = P.PAD_X[i]
    if i == 1:
        return np.array([0.0, -1.0, 0.0])
    c = np.array([np.sign(x) * COLL_C_X, P.COLL_YC]) - np.array([x, 0.0])
    c = c / np.linalg.norm(c)
    return np.array([c[0], c[1], 0.0])


def elbow(i):
    """KQ2L04-M5 swivel elbow proxy: phi9 column from the inlet face down 14 mm + horizontal barrel (7 mm beyond the pad axis) at the tube axis height"""
    x = P.PAD_X[i]; d = elbow_dir(i); zc = P.ELBOW_AXIS_Z
    col = L.zcyl(x, 0, P.INLET_Z - P.ELBOW_H, P.INLET_Z, P.ELBOW_D / 2)
    bar = L.ocyl([x, 0, zc], [x + d[0] * P.ELBOW_BARREL, d[1] * P.ELBOW_BARREL, zc], P.ELBOW_D / 2)
    return L.union([col, bar])


def nut(x, z0, z1, rot_deg=0.0):
    n = L.zhex(x, 0, z0, z1, P.NUT_AF).cut(L.zcyl(x, 0, z0 - 1, z1 + 1, 5.0))
    if rot_deg:
        T = np.eye(4); a = math.radians(rot_deg); T[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
        T[:2, 3] = np.array([x, 0.0]) - T[:2, :2] @ np.array([x, 0.0])
        n = L.move(n, T)
    return n


def washer(x, z0, z1):
    return L.zcyl(x, 0, z0, z1, P.WASHER['od'] / 2).cut(L.zcyl(x, 0, z0 - 1, z1 + 1, P.WASHER['id'] / 2))


def fillet_path(pts, R, n=8):
    """polyline with sharp corners -> sampled path with tangent-arc fillets of radius R at every interior corner; returns (points, info)"""
    pts = [np.asarray(p, float) for p in pts]
    out = [pts[0]]; info = dict(bends=[], seg_len=[])
    ts = []
    for i in range(1, len(pts) - 1):
        d1 = pts[i] - pts[i - 1]; d1 /= np.linalg.norm(d1); d2 = pts[i + 1] - pts[i]; d2 /= np.linalg.norm(d2)
        th = math.acos(np.clip(d1 @ d2, -1, 1)); ts.append(R * math.tan(th / 2))
    ts = [0.0] + ts + [0.0]
    for i in range(1, len(pts) - 1):
        d1 = pts[i] - pts[i - 1]; l1 = np.linalg.norm(d1); d1 /= l1
        d2 = pts[i + 1] - pts[i]; l2 = np.linalg.norm(d2); d2 /= l2
        th = math.acos(np.clip(d1 @ d2, -1, 1)); t = ts[i]
        assert l1 >= ts[i - 1] + t - 1e-6, 'segment %d too short for the bend radius' % i
        info['seg_len'].append(l1 - ts[i - 1] - t)
        ta = pts[i] - d1 * t
        u = d2 - (d2 @ d1) * d1; u /= np.linalg.norm(u)
        O = ta + R * u
        for k in range(n + 1):
            ph = th * k / n
            out.append(O + R * (-u * math.cos(ph) + d1 * math.sin(ph)))
        info['bends'].append(dict(radius=R, angle_deg=math.degrees(th)))
    assert np.linalg.norm(pts[-1] - pts[-2]) >= ts[-2] - 1e-6
    info['seg_len'].append(np.linalg.norm(pts[-1] - pts[-2]) - ts[-2])
    out.append(pts[-1])
    info['length'] = float(sum(np.linalg.norm(b - a) for a, b in zip(out[:-1], out[1:])))
    info['chord'] = float(np.linalg.norm(pts[-1] - pts[0]))
    return out, info


def collector_ports():
    b = P.COLLECTOR['body']; b4 = P.COLLECTOR['boss4']
    return dict(L=np.array([-(b[0] / 2 + b4[1]), P.COLL_YC, P.COLL_ZC]), R=np.array([(b[0] / 2 + b4[1]), P.COLL_YC, P.COLL_ZC]),
                M=np.array([0.0, P.COLL_YC + b[1] / 2 + b4[1], P.COLL_ZC]))


TUBE_INFO = {}


def tube_waypoints(i):
    x = P.PAD_X[i]; d = elbow_dir(i); zc = P.ELBOW_AXIS_Z
    A = np.array([x + d[0] * P.ELBOW_BARREL, d[1] * P.ELBOW_BARREL, zc])
    ports = collector_ports()
    if i == 1:
        return [A, ports['M']]
    D = ports['L'] if i == 0 else ports['R']
    Cc = np.array([np.sign(x) * COLL_C_X, P.COLL_YC, zc])
    return [A, Cc, D]


def tube(i):
    w = tube_waypoints(i)
    if len(w) == 2:
        TUBE_INFO[i] = dict(bends=[], seg_len=[float(np.linalg.norm(w[1] - w[0]))], length=float(np.linalg.norm(w[1] - w[0])), chord=float(np.linalg.norm(w[1] - w[0])))
        return L.ocyl(w[0], w[1], P.TUBE_OD / 2 - 0.05)
    path, info = fillet_path(w, P.TUBE_BEND_R)
    TUBE_INFO[i] = info
    return L.tube_polyline([p.tolist() for p in path], P.TUBE_OD / 2 - 0.05)


def collector():
    """3 x phi4 + 1 x phi6 push-in collector block (proxy): phi4 on -x, +x, +y (middle pad) faces, phi6 trunk on the bottom (-z) face"""
    cb = P.COLLECTOR['body']; b4, b6 = P.COLLECTOR['boss4'], P.COLLECTOR['boss6']; cy, zt = P.COLL_YC, P.COLL_ZC
    body = L.aabox((-cb[0] / 2, cb[0] / 2), (cy - cb[1] / 2, cy + cb[1] / 2), (zt - cb[2] / 2, zt + cb[2] / 2))
    bos = [L.ocyl([-cb[0] / 2 + 0.01, cy, zt], [-cb[0] / 2 - b4[1], cy, zt], b4[0] / 2),
           L.ocyl([cb[0] / 2 - 0.01, cy, zt], [cb[0] / 2 + b4[1], cy, zt], b4[0] / 2),
           L.ocyl([0, cy + cb[1] / 2 - 0.01, zt], [0, cy + cb[1] / 2 + b4[1], zt], b4[0] / 2),
           L.ocyl([0, cy, zt - cb[2] / 2 + 0.01], [0, cy, zt - cb[2] / 2 - b6[1]], b6[0] / 2)]
    return L.union([body] + bos)


def trunk_path_P():
    """phi6 trunk, pad frame: leaves the collector bottom along -z_P, straight TRUNK_BEND_START mm, then a theta bend (R 15) into the link6 -z direction (straight down the arm at y = COLL_YC), ends at link6 z = TRUNK_END_ZL"""
    cb = P.COLLECTOR['body']; b6 = P.COLLECTOR['boss6']
    S = np.array([0.0, P.COLL_YC, P.COLL_ZC - cb[2] / 2 - b6[1]])
    Cn = S - np.array([0, 0, 1.0]) * P.TRUNK_BEND_START
    dz_L = P.T_LB[:3, :3] @ np.array([0, 0, -1.0])                       # link6 -z in the pad frame
    CL = P.T_BL @ np.append(Cn, 1.0)                                      # corner in link6
    t = (CL[2] - P.TRUNK_END_ZL) / 1.0                                    # length down to the end z (link6 -z has unit z component)
    E = Cn + dz_L * t
    return [S, Cn, E]


TRUNK_INFO = {}


def trunk_tube():
    path, info = fillet_path(trunk_path_P(), P.TRUNK_BEND_R)
    TRUNK_INFO.update(info)
    return L.tube_polyline([p.tolist() for p in path], P.TRUNK_OD / 2 - 0.05)


def scanner_engine():
    """SE4710 block 22.3 x 8.1 x 13.7 (front face = window plane a = 0), the 4 mounting holes (2 locator, 2 M1.4) on the -w face"""
    s = scn_box(-E_['long'] / 2, E_['long'] / 2, -E_['thick'] / 2, E_['thick'] / 2, -E_['depth'], 0.0)
    for u, a, r in ((6.10, -4.5, 0.825), (-9.70, -3.3, 0.525), (9.25, -4.5, 0.7), (-4.05, -3.3, 0.7)):
        s = s.cut(L.ocyl(scn_pt(u, -E_['thick'] / 2 - 0.5, a), scn_pt(u, -E_['thick'] / 2 + 2.1, a), r))
    return s


def decoder_board():
    sx, sy, sz = P.DECODER['size']                                    # 26.91 (x) x 39.04 (y) x 6.37 (z)
    return L.aabox(P.POD_BOARD_X, (P.POD_STOP_Y[0] - 0.2 - sy, P.POD_STOP_Y[0] - 0.2), P.POD_BOARD_Z)


def _decimate(pts, n):
    from scipy.spatial import ConvexHull
    hv = pts[ConvexHull(pts).vertices]
    sel = [int(np.argmax(hv[:, 0]))]
    d = np.linalg.norm(hv - hv[sel[0]], axis=1)
    while len(sel) < min(n, len(hv)):
        k = int(np.argmax(d)); sel.append(k); d = np.minimum(d, np.linalg.norm(hv - hv[k], axis=1))
    return hv[sel]


def gemini_pts():
    """Gemini 305 main solid vertices in the camera frame (x = tool x, u = up, t = optical axis; front face t = 0, bottom face u = -21); cached"""
    cache = os.path.join(P.SCRATCH, 'g305_hull_cam.pkl')
    if os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    from OCP.STEPControl import STEPControl_Reader
    r = STEPControl_Reader(); r.ReadFile(P.GEMINI_STEP); r.TransferRoots()
    sh = cq.Shape.cast(r.OneShape())
    main = sorted(sh.Solids(), key=lambda s: -s.Volume())[0]
    v, _ = main.tessellate(0.2, 0.3)
    v = np.array([p.toTuple() for p in v])
    pts = np.column_stack([v[:, 0] - 18.35, v[:, 2] + 17.2, -(v[:, 1] - 0.1)])
    try:
        pickle.dump(pts, open(cache, 'wb'))
    except OSError:
        pass
    return pts


def gemini_hull():
    return L.move(L.hull_solid(_decimate(gemini_pts(), 96)), T_CAM)


# ============================================================================================ assembly list
def build_parts():
    out = []
    def add(name, shape, kind, **kw):
        out.append(dict(name=name, shape=shape, kind=kind, **kw))
    add('tool_body', tool_body(), 'printed', material=P.PRINT_MATERIAL,
        orient='v7: see data/verify.json printability (best build direction from the voxel support model); the hub is flat on the flange, the pad bar is tilted 40 deg to it')
    for i, x in enumerate(P.PAD_X):
        n = ['L', 'M', 'R'][i]
        add('pad_%s' % n, pad_body(x), 'purchased', mass=P.MASS_PURCHASED['pad'], code=P.PAD['code'])
        add('elbow_%s' % n, elbow(i), 'purchased', mass=P.MASS_PURCHASED['elbow'], code=C.PAD_FITTING['code'])
        add('nut_front_%s' % n, nut(x, P.NUT_FRONT_Z0, P.NUT_FRONT_Z1), 'purchased', mass=P.MASS_PURCHASED['nut'], code='M10x1 nut 14 AF x 3 (ZP2 accessory)')
        add('washer_%s' % n, washer(x, P.WASHER_Z0, P.WASHER_Z1), 'purchased', mass=P.MASS_PURCHASED['washer'], code='steel washer 10.5/20/1')
        add('nut_rear_%s' % n, nut(x, P.NUT_REAR_Z0, P.NUT_REAR_Z1, 30.0 if i == 1 else 0.0), 'purchased', mass=P.MASS_PURCHASED['nut'], code='M10x1 nut 14 AF x 3')
        add('tube_%s' % n, tube(i), 'purchased', mass=P.MASS_PURCHASED['tube'], code='PU tube 4 mm OD (SMC TU0425), elbow -> collector')
    add('collector', collector(), 'purchased', mass=P.MASS_PURCHASED['collector'], code=P.COLLECTOR['code'])
    add('trunk_tube', trunk_tube(), 'purchased', mass=P.MASS_PURCHASED['trunk'], code='PU tube 6 mm OD (stub; continues down the arm to the AMR pump)')
    add('scanner_se4710', scanner_engine(), 'purchased', mass=P.MASS_PURCHASED['scanner'], code='Zebra SE4710 imaging engine, 27-pin ZIF flex (SKU SE4710-A00-xxx to confirm)')
    add('decoder_pl3307', decoder_board(), 'purchased', mass=P.MASS_PURCHASED['decoder'], code='Zebra PL3307-B decoder board (SKU to confirm; micro-USB B host) + 89.4 mm flex')
    add('camera_gemini305', gemini_hull(), 'purchased', mass=P.MASS_PURCHASED['camera'], code='Orbbec Gemini 305 (envelope = hull of the vendor STEP main solid)')
    return out
