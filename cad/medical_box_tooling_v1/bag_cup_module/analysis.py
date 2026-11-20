"""First-order strength / seal / vacuum checks (hand models on the real CAD sections, no FEA).  Frame C unless noted."""
import math
import numpy as np, trimesh
import params as P
from shapely.geometry import Polygon, box as sbox, Point
from shapely.ops import unary_union

SIG = P.SIGMA_ALLOW


def lip_point_C(size):
    c = P.CUPS[size]
    return np.array([P.X_END + c['height'], 0.0, P.Z_AX])


def loads(size):
    """design loads at the lip (frame C): pull along +x_C = cup lift force at -90 kPa; side load 10 N (scaled with OD for the bigger cups, ASSUMED)"""
    c = P.CUPS[size]
    return dict(pull=c['lift_n'][1], side=P.SIDE_N * c['od_min'] / 34.5)


def section_props_C(mesh_C, x0, normal=(1.0, 0, 0)):
    """area, centroid (y, z), Iyy (bending about y, uses z), Izz, extreme fibres of the cut of `mesh_C` at x = x0 (union of the slice polygons)"""
    s = mesh_C.section(plane_origin=[x0, 0, 0], plane_normal=list(normal))
    if s is None:
        return None
    p2, T = s.to_2D(to_2D=np.array([[0, 1, 0, 0], [0, 0, 1, x0 * 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])) if False else (None, None)
    pts = s.vertices
    polys = []
    for e in s.entities:
        q = pts[e.points][:, 1:3]
        if len(q) >= 3:
            pg = Polygon(q)
            if pg.is_valid and pg.area > 1e-6:
                polys.append(pg)
            else:
                pg = pg.buffer(0)
                if pg.area > 1e-6: polys.append(pg)
    if not polys:
        return None
    # even-odd: sort by area, subtract nested
    polys.sort(key=lambda g: -g.area)
    solid = None
    for g in polys:
        if solid is None:
            solid = g
        elif solid.contains(g.representative_point()):
            solid = solid.difference(g)
        else:
            solid = solid.union(g)
    A = solid.area; cy, cz = solid.centroid.x, solid.centroid.y
    # second moments by integration over the polygon(s)
    def Imom(poly):
        co = np.array(poly.exterior.coords)
        I = _poly_I(co, cy, cz)
        for ring in poly.interiors:
            J = _poly_I(np.array(ring.coords), cy, cz)
            I = (I[0] - J[0], I[1] - J[1])
        return I
    Iyy = Izz = 0.0
    geoms = list(solid.geoms) if hasattr(solid, 'geoms') else [solid]
    for g in geoms:
        a, b = Imom(g)
        Iyy += a; Izz += b
    minx, miny, maxx, maxy = solid.bounds
    return dict(x=x0, area_mm2=float(A), centroid_yz=(float(cy), float(cz)), I_yy_mm4=float(Iyy), I_zz_mm4=float(Izz), z_ext=float(max(maxy - cz, cz - miny)), y_ext=float(max(maxx - cy, cy - minx)))


def _poly_I(co, cy, cz):
    """second moments of a closed polygon (coords (y, z)) about the point (cy, cz): returns (I_yy = int (z-cz)^2 dA, I_zz = int (y-cy)^2 dA) (signed by orientation, abs applied)"""
    y = co[:, 0] - cy; z = co[:, 1] - cz
    y1, z1 = y[:-1], z[:-1]; y2, z2 = y[1:], z[1:]
    cr = y1 * z2 - y2 * z1
    Iyy = np.sum((z1 ** 2 + z1 * z2 + z2 ** 2) * cr) / 12.0
    Izz = np.sum((y1 ** 2 + y1 * y2 + y2 ** 2) * cr) / 12.0
    s = 1.0 if np.sum(cr) >= 0 else -1.0
    return s * Iyy, s * Izz


def bending_at(sec, size, kt=2.0):
    """combined stress at section `sec` (normal +x_C) from the lip loads: pull +F_x, side F_y, F_z (both directions, worst sign): sigma = F_x/A + |M_y| z/I_yy + |M_z| y/I_zz"""
    ld = loads(size); lip = lip_point_C(size)
    F = np.array([ld['pull'], ld['side'], ld['side']])
    cy, cz = sec['centroid_yz']
    r = lip - np.array([sec['x'], cy, cz])
    # M = r x F ; worst sign combination on y and z loads
    best = 0.0
    for sy in (-1, 1):
        for sz in (-1, 1):
            Fv = np.array([F[0], sy * F[1], sz * F[2]])
            M = np.cross(r, Fv)
            sig = abs(Fv[0]) / sec['area_mm2'] + abs(M[1]) * sec['z_ext'] / sec['I_yy_mm4'] + abs(M[2]) * sec['y_ext'] / sec['I_zz_mm4']
            best = max(best, sig)
    return dict(stress_mpa=best, sf=SIG / best, sf_kt2=SIG / (kt * best), lever_x_mm=float(r[0]), forces_N=dict(pull=ld['pull'], side_each=ld['side']))


def seal_and_clamp(size):
    """O-ring squeeze, gland fill, seal force, vacuum force, thumb-screw clamp window against the insert pull-out"""
    o = P.OR; c = P.CUPS[size]; ld = loads(size)
    circ = math.pi * (o['id'] + o['cs'])
    area_cs = math.pi / 4 * o['cs'] ** 2
    gland = o['groove_depth'] * o['groove_w']
    f_ring = P.O_RING_LINE_N_PER_MM * circ
    a_eff = math.pi / 4 * (o['id'] + o['cs']) ** 2                               # mean seal diameter area (mm2)
    f_vac = 90e3 * a_eff * 1e-6                                                  # N, atmosphere pushes the cartridge onto the seat when the channel is at -90 kPa
    lip = lip_point_C(size)
    # rocking about the seat front edge x = +21 (seat contact) by the pull (at height Z_AX) and by the side load (z, at the lip)
    lever_pull = P.Z_AX
    lever_side = lip[0] - P.BASE_X[1]
    x_screw = P.SCREW['xy'][0]
    arm = P.BASE_X[1] - x_screw                                                  # screw to the front edge
    t_extra = (ld['pull'] * lever_pull + ld['side'] * lever_side) / arm          # screw tension added by the load moments (N)
    f_req = f_ring + t_extra - f_vac                                             # minimum preload that keeps the ring squeezed under load (vacuum helps)
    f_req = max(f_req, f_ring)
    f_max_allowed = P.M4_INSERT_PULLOUT_N / P.SF_REQ                              # preload that leaves SF 3 on the insert
    t_hand = P.THUMB_TORQUE_NM; f_hand = t_hand / (P.SCREW_K * P.SCREW['d'] * 1e-3)
    return dict(oring=o['code'], squeeze_pct=100 * o['squeeze'], gland_fill_pct=100 * area_cs / gland, ring_stretch_pct=0.0, ring_centre_diameter_mm=o['id'] + o['cs'], seal_web_mm=(o['groove_id'] - P.CHAN_D) / 2,
                ring_force_N=f_ring, vacuum_force_on_seat_N=f_vac, screw_extra_tension_from_load_N=t_extra, required_preload_N=f_req, preload_window_N=[f_req, f_max_allowed],
                hand_tight_torque_Nm=t_hand, hand_tight_preload_N=f_hand, torque_window_Nm=[f_req * P.SCREW_K * P.SCREW['d'] * 1e-3, f_max_allowed * P.SCREW_K * P.SCREW['d'] * 1e-3],
                insert_pullout_N=P.M4_INSERT_PULLOUT_N, insert_sf_at_required_preload=P.M4_INSERT_PULLOUT_N / f_req, insert_sf_at_hand_tight=P.M4_INSERT_PULLOUT_N / f_hand,
                note='ring line force 2.5 N/mm (ASSUMED); seat contact (printed face to printed face) sets the squeeze, the screw only has to exceed the ring reaction + rocking tension; '
                     'a hand-tight M4 thumb screw (0.25 N m) would exceed the insert capacity / 3: tighten to the window (%.3f .. %.3f N m) = finger-tight only' % (f_req * P.SCREW_K * P.SCREW['d'] * 1e-3, f_max_allowed * P.SCREW_K * P.SCREW['d'] * 1e-3))


def dowels(size):
    ld = loads(size)
    lip = lip_point_C(size)
    px = P.PIN_XY[0][0]; span = 2 * abs(P.PIN_XY[0][1])
    f_pull_each = ld['pull'] / 2
    f_yaw = ld['side'] * (lip[0] - px) / span                      # couple from the lateral load: carried by the round pin (y) and the slot pin (x)
    f_pin = math.hypot(f_pull_each + f_yaw, ld['side'] / 2)
    area = math.pi / 4 * P.PIN['d'] ** 2
    tau = f_pin / area
    bear = f_pin / (P.PIN['d'] * P.PIN_DEPTH_CART)
    web = abs(P.PIN_XY[0][1]) - P.PIN['hole_cart'] / 2
    return dict(max_pin_force_N=f_pin, pin_shear_mpa=tau, cartridge_bearing_mpa=bear, bearing_sf=SIG / bear, web_to_edge_mm=P.BASE_HY - abs(P.PIN_XY[0][1]) - P.PIN['hole_cart'] / 2,
                shear_out_mpa=f_pin / (2 * (P.BASE_HY - abs(P.PIN_XY[0][1]) - P.PIN['hole_cart'] / 2) * P.PIN_DEPTH_CART), pin_shear_sf_steel=300.0 / tau)


def insert_cup(size):
    ld = loads(size)
    sf = P.INSERT_PULLOUT_N / ld['pull']
    return dict(pull_N=ld['pull'], insert_pullout_N=P.INSERT_PULLOUT_N, sf=sf, assumed='pull-out capacity ASSUMED, test a printed boss with the real insert')


def thumb_head_bearing(preload):
    sx, sy = P.SCREW['xy']
    head = Point(sx, sy).buffer(P.SCREW['head_d'] / 2)
    slot = Point(sx, sy).buffer(P.SCREW['clear'] / 2)                     # closed through hole (screw captive in the cartridge)
    base = sbox(P.BASE_X[0], -P.BASE_HY, P.BASE_X[1], P.BASE_HY)
    contact = head.intersection(base).difference(slot)
    A = contact.area
    return dict(bearing_area_mm2=A, pressure_mpa_at_preload=preload / A, sf=SIG / (preload / A))


def attach_bolts(kind, T_LC, size, geom):
    """rigid-edge model of the receiver on its mount: the lip load (every sign of every component) is moved to the mount plane; the receiver rocks about the lower pivot line `geom['pivot_point']` (axis `pivot_axis`),
    the bolts at lever arms l_i (distance from the pivot line, in the mount plane, along `geom['lever_dir']`) take T_i = M l_i / sum l_j^2 (+ the normal pull F_n / n).  Returns the worst tension and shear per bolt."""
    ld = loads(size); lipC = lip_point_C(size)
    lip = (T_LC @ np.append(lipC, 1))[:3]
    R = T_LC[:3, :3]
    nrm = np.asarray(geom['normal'], float); pivot = np.asarray(geom['pivot_point'], float); ax = np.asarray(geom['pivot_axis'], float)
    levers = np.asarray(geom['lever_arms'], float); n_b = len(levers)
    worst_T = 0.0; worst_V = 0.0; worst_case = None
    for fx_s in (0.0, 1.0):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                Fc = np.array([ld['pull'] * fx_s, ld['side'] * sy, ld['side'] * sz])
                if not Fc.any():
                    continue
                F = R @ Fc
                r = lip - pivot
                M = np.cross(r, F)
                m_ax = float(M @ ax)                                         # moment about the pivot line (positive = lifts the foot away from the mount plane if the foot is on the negative-n side)
                Fn = float(F @ nrm)                                          # > 0 = pulls the foot away from the mount plane
                for sgn in (1.0, -1.0):
                    Mx = sgn * m_ax
                    T_edge = max(Mx, 0.0)
                    Ti = T_edge * levers / np.sum(levers ** 2) + max(Fn, 0.0) / n_b
                    Vt = np.linalg.norm(F - Fn * nrm) / n_b
                    if Ti.max() > worst_T:
                        worst_T = float(Ti.max()); worst_case = dict(F_C=Fc.tolist(), sign=sgn)
                    worst_V = max(worst_V, float(Vt))
    return dict(kind=kind, worst_bolt_tension_N=worst_T, worst_bolt_shear_N=worst_V, worst_case=worst_case, lever_arms_mm=levers.tolist(), model='rigid receiver rocking about the lower mount edge, bolt tension ~ lever arm')


# ------------------------------------------------------------------------------------------------ vacuum / pump (bag-cup channel), re-implementing the pump_sim.py trunk + pump-curve model (not imported: pump_sim.py writes files on import)
P_ATM, P_STD, T_K, MU_AIR, R_AIR = 1000.0, 1013.25, 293.15, 1.81e-5, 287.05
RHO_STD = P_STD * 100 / (R_AIR * T_K)


def _shape():
    knf = sorted((float(a), float(q)) for a, q in P.C.VACUUM_PUMP['curve_mbar_lpm'])
    return [((p - 100.0) / (P_ATM - 100.0), q / 34.0) for p, q in knf]


def shaped(q0, vac_max_pct):
    ult = P_ATM * (1 - vac_max_pct / 100.0)
    return [(ult + x * (P_ATM - ult), y * q0) for x, y in _shape()]


def pump_flow(curve, pmbar):
    if pmbar <= curve[0][0]: return 0.0
    if pmbar >= curve[-1][0]: return curve[-1][1]
    for (p0, q0), (p1, q1) in zip(curve, curve[1:]):
        if p0 <= pmbar <= p1: return q0 + (q1 - q0) * (pmbar - p0) / (p1 - p0)


def tube_out(Q, p_in, L_mm, d_mm, n=40):
    mdot = Q / 60000 * RHO_STD; p = p_in * 100.0
    d = d_mm / 1000; A = math.pi * d * d / 4; dx = L_mm / 1000 / n
    Re = 4 * mdot / (math.pi * d * MU_AIR)
    f = 0.0 if Re <= 0 else (64 / Re if Re < 2300 else 0.3164 * Re ** -0.25)
    for _ in range(n):
        rho = max(p, 1.0) / (R_AIR * T_K); u = mdot / (rho * A)
        p = max(p - f * dx / d * rho * u * u / 2, 1.0)
    return p / 100.0


def leak(q, vac_kpa):
    r = (101.3 - vac_kpa) / 101.3
    return q if r <= 0.5 else q * math.sqrt(max(0.0, 1 - ((r - 0.5) / 0.5) ** 2))


def cup_channel(q0_pump, vac_max_pct, leak_lpm, size, trunk_mm=2000.0, trunk_d=4.0, n_cups=1):
    """steady vacuum at the cup and the time to reach `target` for ONE cup channel (own trunk, own valve) on a pump with free flow q0 and ultimate vacuum vac_max_pct (curve shape as pump_sim.py, ASSUMED)"""
    curve = shaped(q0_pump, vac_max_pct)
    c = P.CUPS[size]
    V = c['volume_cm3'] + math.pi * (trunk_d / 2) ** 2 * trunk_mm / 1000 + 3.0 + 4.0        # cup + trunk + cartridge / receiver channels + fittings (cm3)
    def steady():
        lo, hi = 0.0, 99.0
        for _ in range(40):
            v = 0.5 * (lo + hi); Q = n_cups * leak(leak_lpm, v)
            if pump_flow(curve, tube_out(Q, P_ATM - 10 * v, trunk_mm, trunk_d)) > Q: lo = v
            else: hi = v
        return 0.5 * (lo + hi)
    v_ss = steady()
    target = 55.0
    t = 0.0; p = P_ATM; dt = 0.002
    t_target = None
    while t < 6.0:
        lo, hi = 0.0, 60.0
        for _ in range(25):
            q = 0.5 * (lo + hi)
            if pump_flow(curve, tube_out(q, p, trunk_mm, trunk_d)) > q: lo = q
            else: hi = q
        dp = (lo - n_cups * leak(leak_lpm, (P_ATM - p) / 10)) / 60 * 1000 * P_STD / (V * n_cups) * dt     # mbar
        p -= dp; t += dt
        if (P_ATM - p) / 10 >= target:
            t_target = t; break
    return dict(steady_kpa=v_ss, t_to_55kpa_s=t_target, volume_cm3=V)
