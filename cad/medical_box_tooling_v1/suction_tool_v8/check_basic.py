"""Stage-1 basic checks of v8, run on the exported files (python build.py first).  Results in data/check_basic.json.
    python check_basic.py [solid interf keepout wall minwall sweep fe view urdf]      (no argument = all)
fe runs /home/farhan/.cache_medicine_scratch/v8_clean/lead/exact_fe.py with python3; the others need the CAD venv."""
import os, sys, json, math, glob, subprocess, tempfile
sys.dont_write_bytecode = True
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np, trimesh
import params as P

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data', 'check_basic.json')
LEAD = '/home/farhan/.cache_medicine_scratch/v8_clean'       # v8lib.py (wall rule) and score2.py (FE), read only
SCRATCH = '/home/farhan/.cache_medicine_scratch/v8_build'
PAIR_TOL = 0.01      # mm3


def save(key, val):
    r = json.load(open(DATA)) if os.path.exists(DATA) else {}
    r[key] = val
    json.dump(r, open(DATA, 'w'), indent=1)
    print('==', key, json.dumps(val, indent=1), flush=True)


def lead_module(name):
    """import v8lib / score2: they import the v7 'params' under the name params, so swap it out and back"""
    keep, path = sys.modules.pop('params'), list(sys.path)
    sys.path.insert(0, LEAD)
    try:
        m = __import__(name)
    finally:
        sys.modules['params'] = keep; sys.path[:] = path
    return m


def L2P(v):
    return v @ P.T_LB[:3, :3].T + P.T_LB[:3, 3]


def P2L(v):
    return v @ P.T_BL[:3, :3].T + P.T_BL[:3, 3]


# ------------------------------------------------------------------ loaders (all shapes in link6)
def tool_shapes():
    import cadquery as cq
    return {os.path.basename(f)[:-5]: cq.importers.importStep(f).val() for f in sorted(glob.glob(os.path.join(HERE, 'step', 'parts', '*.step')))}


def module_shapes():
    """L1 bag-cup module as exported by bag_cup_module (link6); the v7 delta v8_pad_left is now part of tool_body"""
    import cadquery as cq
    return {'bag:' + os.path.basename(f)[:-5]: cq.importers.importStep(f).val()
            for f in sorted(glob.glob(os.path.join(P.BAG_DIR, 'step', 'left', '*.step'))) if 'v8_pad' not in f}


def mesh_of(shape, tol=0.08, ang=0.15):
    from meshlib import to_mesh
    return to_mesh(shape, tol=tol, ang=ang)


def sample(m, n=20000, seed=0):
    s, _ = trimesh.sample.sample_surface(m, n, seed=seed)
    return np.vstack([s, m.vertices])


def link6_mesh():
    m = trimesh.load(P.LINK6_DAE, force='mesh')
    m.apply_scale(1000.0); m.apply_translation(P.LINK6_OFF)
    return m


# ------------------------------------------------------------------ 1
def chk_solid():
    import cadquery as cq
    from massprops import body_mass
    body = tool_shapes()['tool_body']
    m = trimesh.load(os.path.join(HERE, 'stl', 'tool_body.stl'), force='mesh')
    mass = json.load(open(os.path.join(HERE, 'data', 'mass.json')))
    coll = tool_shapes()['collector'].Volume()
    r = dict(body_solids=len(body.Solids()), body_brep_valid=bool(body.isValid()), stl_watertight=bool(m.is_watertight), stl_mesh_bodies=len(m.split(only_watertight=False)),
             body_volume_cm3=round(body.Volume() / 1000, 2), body_mass_g=round(body.Volume() * P.PRINT_DENSITY * P.PRINT_FILL_EQ * 1000, 1),
             mass_table_g={k: round(v[0] * 1000, 2) for k, v in mass['bodies'].items()},
             mass_without_screws_kg=round(mass['mass_kg_without_screws'], 4), mass_with_screws_kg=round(mass['mass_kg_with_screws'], 4),
             collector_volume_cm3=round(coll / 1000, 2), collector_mass_POM_with_cartridge_g=round((coll * P.DENS_POM + P.CARTRIDGE_KG) * 1000, 1), collector_mass_if_aluminium_g=round((coll * P.DENS_ALU + P.CARTRIDGE_KG) * 1000, 1),
             com_mm=[round(v, 1) for v in mass['com_mm']])
    import lib as L
    hub = L.ocyl(P.tf(P.T_LB, (0, 0, P.HUB_Z0)), P.tf(P.T_LB, (0, 0, P.HUB_Z1)), P.HUB_D / 2)
    csk = math.pi * 5.0 * (P.C.M3_CLR / 2) ** 2 + math.pi * 1.5 / 3 * (3.2 ** 2 + 3.2 * 1.7 + 1.7 ** 2) - math.pi * 1.5 * 1.7 ** 2
    want = math.pi * (P.HUB_D ** 2 - P.HUB_BORE ** 2) / 4 * P.HUB_T - 6 * csk
    got = L.move(body, P.T_LB).intersect(hub).Volume()
    r['hub_disc_volume_mm3'], r['hub_disc_expected_mm3'] = round(got, 1), round(want, 1)
    fill = {}
    for k, (x, y) in enumerate(P.FLANGE_HOLES):
        cone = cq.Solid.makeCone(P.C.M3_CLR / 2 - 0.01, 3.19, 1.5, cq.Vector(x, y, P.HUB_Z1 - 1.49), cq.Vector(0, 0, 1))
        v = body.intersect(cone).Volume()
        if v > 0.1:
            fill['screw_%d' % k] = round(v, 2)
    r['material_inside_flange_countersinks_mm3'] = fill
    r['pass'] = bool(not fill and abs(got - want) < 0.005 * want and r['body_solids'] == 1 and r['stl_watertight'] and r['stl_mesh_bodies'] == 1 and r['mass_with_screws_kg'] <= 0.250)
    save('1_solid_and_mass', r)


# ------------------------------------------------------------------ 2
def chk_interf():
    import lib as L
    T, M = tool_shapes(), module_shapes()
    names = list(T)
    hits, mhits = [], []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v = L.common_vol(T[a], T[b])
            if not v < PAIR_TOL:
                hits.append([a, b, round(v, 3)])
        for b in M:
            v = L.common_vol(T[a], M[b])
            if not v < PAIR_TOL:
                mhits.append([a, b, round(v, 3)])
    # link6 housing
    l6 = link6_mesh()
    l6r = {}
    for n, s in T.items():
        q = sample(mesh_of(s), 8000)
        rad = np.hypot(q[:, 0], q[:, 1])
        inside = int(((q[:, 2] < P.FLANGE_Z - 0.05) & (rad < 40.0)).sum())
        near = q[(q[:, 2] < 75.0) & (rad < 60.0)]
        if n == 'tool_body':
            near = near[~((near[:, 2] < P.HUB_Z1 + 0.05) & (np.hypot(near[:, 0], near[:, 1]) <= 28.05))]      # the hub disc (flange seat)
        dmin = float(trimesh.proximity.closest_point(l6, near)[1].min()) if len(near) else None
        l6r[n] = dict(points_inside_housing_cylinder=inside, min_distance_to_link6_mm=None if dmin is None else round(dmin, 2))
    bad = {k: v for k, v in l6r.items() if v['points_inside_housing_cylinder'] or (v['min_distance_to_link6_mm'] is not None and v['min_distance_to_link6_mm'] < (3.0 if k != 'trunk_tube' else 5.0))}
    # body and bought parts vs module clearance
    import cadquery as cq
    from scipy.spatial import cKDTree
    mm = trimesh.util.concatenate([mesh_of(s) for k, s in M.items() if 'm4_attach' not in k])      # the 2 M4 screws go into the body by design
    body_m = mesh_of(T['tool_body'])
    q = sample(body_m, 120000)
    mq = sample(mm, 400000)
    d = cKDTree(mq).query(q)[0]
    qp = L2P(q)
    # seat coordinates: n = distance from the v7 -x wall plane along the seat normal, u = along the slope
    rel = q - np.array(P.T_BL7[:3, 3])
    p7 = rel @ P.T_BL7[:3, :3]
    n7 = -(p7[:, 0] + 15.5); u7 = p7[:, 2]
    seat = (n7 > P.SEAT_N - 3.05) & (u7 > P.SEAT_U[0] - 0.5) & (u7 < P.SEAT_U[1] + 0.5) & (np.abs(p7[:, 1]) <= P.SEAT_HY + 0.1)
    out = d[~seat]
    i = np.argmin(np.where(seat, 1e9, d))
    seat_face = (np.abs(n7 - P.SEAT_N) < 0.02) & seat
    r = dict(tool_pairs_overlapping_mm3=hits, tool_vs_module_overlapping_mm3=mhits, link6=l6r, link6_offenders=bad,
             module_clearance_outside_seat_mm=round(float(out.min()), 2), module_screws_excluded_from_clearance=True, module_clearance_closest_point_P=np.round(qp[i], 1).tolist(),
             seat_face_points_touching_module_pct=round(100 * float((d[seat_face] < 0.6).mean()), 1),
             seat_note='seat = body within 3 mm of the receiver contact plane (n 7..10, u = P.SEAT_U, |y| <= 11.6); the module STEP is read unchanged, so the receiver face lies on the body seat face')
    r['pass'] = bool(not hits and not mhits and not bad and r['module_clearance_outside_seat_mm'] >= 3.0)
    save('2_interference', r)


# ------------------------------------------------------------------ 3
def chk_keepout():
    def scan(shapes):
        off = {}
        for n, s in shapes.items():
            q = L2P(sample(mesh_of(s), 30000))
            a = q[(q[:, 2] > 119.05) & (np.abs(q[:, 1]) > 12.02)]
            b = q[(q[:, 2] > 69.05) & (np.abs(q[:, 1]) > 12.02)]
            if len(a) or len(b):
                off[n] = dict(z_gt_119_points=int(len(a)), z_gt_69_points=int(len(b)), max_abs_y=round(float(np.abs(b[:, 1]).max()), 2) if len(b) else None,
                              z_range=[round(float(b[:, 2].min()), 1), round(float(b[:, 2].max()), 1)] if len(b) else None)
        return off
    t, m = scan(tool_shapes()), scan(module_shapes())
    save('3_keepout', dict(rule='nothing outside |y| 12 at z > 119; nothing with |y| > 12 at z > 69', tool_offenders=t, bag_cup_module_offenders=m, **{'pass': not t}))


# ------------------------------------------------------------------ 4
def chk_wall():
    V = lead_module('v8lib')

    def need(shapes):
        out = {}
        for n, s in shapes.items():
            q = L2P(sample(mesh_of(s), 40000))
            out[n] = {w: round(float(V.gap_points(q, w, 12.0, 15.0).max()), 1) for w in 'LR'}
        return out
    t, m = need(tool_shapes()), need(module_shapes())
    l6 = L2P(sample(link6_mesh(), 40000))
    r = dict(tool_per_part=t, tool_max={w: max(v[w] for v in t.values()) for w in 'LR'}, tool_who={w: max(t, key=lambda k: t[k][w]) for w in 'LR'},
             bag_cup_module_max={w: max(v[w] for v in m.values()) for w in 'LR'}, wrist_link6={w: round(float(V.gap_points(l6, w, 12.0, 15.0).max()), 1) for w in 'LR'},
             rule='smallest box side to side-wall distance (mm) keeping 15 mm (box 12 mm thick); <= 48 needed, about 39 target')
    r['pass'] = bool(all(r[k][w] <= 48.0 for k in ('tool_max', 'bag_cup_module_max', 'wrist_link6') for w in 'LR'))
    save('4_wall', r)


# ------------------------------------------------------------------ 5
def wall_thickness(mesh, count=200000, seed=2, limit=3.0):
    """v7 verify.py sampler: ray along the inward normal to the first anti-parallel face (n.n < -0.9)"""
    pts, fidx = trimesh.sample.sample_surface(mesh, count, seed=seed)
    nrm = mesh.face_normals[fidx]
    o = pts - nrm * 0.01
    ri = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    th = np.full(len(pts), np.nan)
    for i0 in range(0, len(pts), 20000):
        loc, ir, tri = ri.intersects_location(o[i0:i0 + 20000], -nrm[i0:i0 + 20000], multiple_hits=False)
        ir = ir + i0
        ok = np.einsum('ij,ij->i', mesh.face_normals[tri], nrm[ir]) < -0.9
        th[ir[ok]] = np.linalg.norm(loc[ok] - o[ir[ok]], axis=1) + 0.01
    valid = ~np.isnan(th)
    thin = valid & (th < limit - 0.05)
    cl = {}
    for p_, t_ in zip(L2P(pts[thin]), th[thin]):
        k = tuple(np.round(p_ / 6.0).astype(int))
        c = cl.setdefault(k, [t_, p_, 0]); c[2] += 1
        if t_ < c[0]:
            c[0], c[1] = t_, p_
    regs = sorted(([round(float(t_), 2), p_.round(1).tolist(), n] for t_, p_, n in cl.values()), key=lambda r: -r[2])
    return dict(samples=int(count), valid=int(valid.sum()), min_mm=round(float(np.nanmin(th)), 2), p01_mm=round(float(np.nanpercentile(th, 0.1)), 2), p1_mm=round(float(np.nanpercentile(th, 1)), 2),
                thin_samples=int(thin.sum()), thin_pct=round(100 * float(thin.sum()) / int(valid.sum()), 3), thin_samples_below_2mm=int((valid & (th < 2.0)).sum()), thin_regions_thickness_P_count=regs[:30], n_regions=len(regs))


def chk_minwall():
    r = wall_thickness(mesh_of(tool_shapes()['tool_body'], 0.03, 0.1))
    r['pass'] = r['thin_samples'] == 0
    save('5_min_wall', r)


# ------------------------------------------------------------------ 6
def chk_sweep():
    import cadquery as cq
    import lib as L
    import parts as pa
    T = {n: L.move(s, P.T_LB) for n, s in tool_shapes().items()}          # pad frame
    M = {n: L.move(s, P.T_LB) for n, s in module_shapes().items()}
    body = T['tool_body']

    def hit(solid, names, shapes=T):
        out = {}
        for n in names:
            v = L.common_vol(solid, shapes[n])
            if not v < PAIR_TOL:
                out[n] = round(v, 2)
        return out

    def sweep(sh, direction, steps, excl):
        worst = {}
        for s in steps:
            tr = np.eye(4); tr[:3, 3] = np.array(direction, float) * s
            for n, v in hit(L.move(sh, tr), [k for k in T if k not in excl]).items():
                worst[n] = max(v, worst.get(n, 0))
        return worst

    def path(sh, excl, module=False):
        r = hit(sh, [k for k in T if k not in excl])
        if module:
            r.update(hit(sh, list(M), M))
        return r
    r = {}
    st = [0.0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 21, 25, 30]
    r['collector_in_through_window_+y'] = sweep(T['collector'], (0, 1, 0), st, ('collector', 'fit_L', 'fit_R', 'tube_L', 'tube_R', 'trunk_tube', 'spigot', 'pad_M', 'nut_front_M', 'nut_rear_M', 'washer_M'))
    r['collector_screw_drivers_from_-y'] = {'x=%g z=%g' % (x, z): path(L.ocyl([x, -11.66, z], [x, -70.0, z], 2.0), ('collector',)) for x, z in P.COLL_SCREWS}
    pm = T['pad_M'].fuse(T['spigot'])
    r['pad_M_with_spigot_in_from_front'] = sweep(pm, (0, 0, 1), [0, 1, 2, 3, 4, 5, 7, 10, 14, 18, 22, 26, 30, 36, 45, 55, 70], ('pad_M', 'spigot', 'nut_front_M'))
    for n in ('pad_L', 'pad_R'):
        r['%s_in_from_front' % n] = sweep(T[n], (0, 0, 1), [1, 5, 10, 20, 30, 45, 60], (n, 'nut_front_' + n[-1], 'elbow_' + n[-1], 'tube_' + n[-1]))
    a = P.T_SCAN[:3, 2]; w = P.T_SCAN[:3, 1]
    r['engine_in_along_scan_axis'] = sweep(T['scanner_se4710'], a, [0, 2, 5, 10, 15, 20, 30, 40], ('scanner_se4710',))
    k = P.CRADLE
    r['engine_screw_drivers_from_+w'] = {}
    for u, aa in P.ENGINE_HOLES:
        drv = L.ocyl(pa.scn_pt(u, k['w0'] + k['t'] + 0.02, aa), pa.scn_pt(u, k['w0'] + k['t'] + 30.0, aa), 1.6)
        r['engine_screw_drivers_from_+w']['u=%g a=%g' % (u, aa)] = dict(everything_fitted=path(drv, ('scanner_se4710',)), camera_and_trunk_not_yet_fitted=path(drv, ('scanner_se4710', 'camera_gemini305', 'trunk_tube')))
    r['decoder_in_from_-y'] = sweep(T['decoder_pl3307'], (0, -1, 0), [0, 3, 6, 10, 15, 20, 25, 30, 35, 40, 50], ('decoder_pl3307',))
    r['camera_screw_drivers_from_+y'] = {}
    for sx in (-1, 1):
        x = float(pa.T_CAM_pt(sx * P.CAM_SCREW_X, 0, P.CAM_SCREW_T)[0]); z = float(pa.T_CAM_pt(0, 0, P.CAM_SCREW_T)[2])
        drv = L.ocyl([x, P.CAM_PLATE_Y[1] + 2.05, z], [x, 50.0, z], 2.0)
        r['camera_screw_drivers_from_+y']['x=%g z=%g' % (x, z)] = dict(tool=path(drv, ('camera_gemini305',)), with_bag_cup_module=hit(drv, list(M), M),
                                                                       screw_head_phi5p5=path(L.ocyl([x, P.CAM_PLATE_Y[1] + 0.01, z], [x, P.CAM_PLATE_Y[1] + 2.0, z], 2.75), ('camera_gemini305',)))
    cols = pa.access_columns(3.0, P.HUB_Z1 + 0.01)
    r['flange_screw_drivers_phi6x60'] = {}
    for i, c in enumerate(cols):
        r['flange_screw_drivers_phi6x60']['screw_%d (%.1f, %.1f)' % ((i,) + P.FLANGE_HOLES[i])] = dict(
            camera_scanner_decoder_removed=path(c, ('camera_gemini305', 'scanner_se4710', 'decoder_pl3307')), camera_fitted=hit(c, ['camera_gemini305', 'scanner_se4710', 'decoder_pl3307']),
            bag_cup_module=hit(c, list(M), M))
    # rear nuts: middle = thin open-end spanner from +y (v7 model: jaw gap 14.2, jaw wall 4.5, 3 thick); outer = 14 AF socket OD 19 from behind before the elbows go on
    z0 = P.NUT_REAR_Z0

    def spanner(s):
        jaws = [L.aabox(sorted((sg * 7.1, sg * 11.6)), (-8.6 + s, 8.7 + s), (z0, z0 + 3.0)) for sg in (-1, 1)]
        return L.union(jaws + [L.aabox((-11.6, 11.6), (8.6 + s, 13.1 + s), (z0, z0 + 3.0)), L.aabox((-7.0, 7.0), (13.0 + s, 80.0 + s), (z0, z0 + 3.0))])
    sp = {}
    for s in (0.0, 5.0, 10.0, 15.0, 20.0, 30.0):
        for n, v in path(spanner(s), ('nut_rear_M',)).items():
            sp[n] = max(v, sp.get(n, 0))
    r['rear_nut_M_spanner_from_+y'] = sp
    for n, x in (('L', -60.0), ('R', 60.0)):
        r['rear_nut_%s_socket_from_behind' % n] = path(L.zcyl(x, 0, 40.0, P.NUT_REAR_Z1, 9.5), ('nut_rear_' + n, 'elbow_L', 'elbow_R', 'tube_L', 'tube_R', 'fit_L', 'fit_R', 'pad_' + n))

    # camera USB-C (on the -x face, t -22.6 .. -12.7, u +-7.6 as v7 CAM_USB): plug + 30 mm behind it = 45 mm out of the face
    c0, c1 = pa.T_CAM_pt(21.05, -7.6, -22.6), pa.T_CAM_pt(66.0, 7.6, -12.7)
    r['usb_plug_and_30mm_free'] = path(L.aabox(*[sorted((c0[i], c1[i])) for i in range(3)]), ('camera_gemini305',), module=True)
    def clean(v):
        if isinstance(v, dict):
            return all(clean(x) for x in v.values()) if v else True
        return False
    ok = all(clean(r[k_]) for k_ in ('collector_in_through_window_+y', 'collector_screw_drivers_from_-y', 'pad_M_with_spigot_in_from_front', 'pad_L_in_from_front', 'pad_R_in_from_front',
                                      'engine_in_along_scan_axis', 'decoder_in_from_-y', 'usb_plug_and_30mm_free', 'rear_nut_M_spanner_from_+y', 'rear_nut_L_socket_from_behind', 'rear_nut_R_socket_from_behind'))
    ok &= all(not v['camera_and_trunk_not_yet_fitted'] for v in r['engine_screw_drivers_from_+w'].values())
    ok &= all(not v['tool'] and not v['screw_head_phi5p5'] for v in r['camera_screw_drivers_from_+y'].values())
    ok &= all(not v['camera_scanner_decoder_removed'] for v in r['flange_screw_drivers_phi6x60'].values())
    r['pass'] = bool(ok)
    save('6_insertion_sweeps', r)


# ------------------------------------------------------------------ 6b trunk
def chk_trunk():
    import parts as pa
    T = tool_shapes()
    path, info = pa.fillet_path(pa.trunk_points(), P.TRUNK_BEND_R)
    dense = np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.5)))[:, None] for a, b in zip(path[:-1], path[1:])])
    out_y = dense[np.abs(dense[:, 1]) > 12.0]
    dist = {}
    for n in ('camera_gemini305', 'scanner_se4710', 'decoder_pl3307', 'tool_body'):
        dist[n] = round(float(T['trunk_tube'].distance(T[n])), 2)
    l6 = link6_mesh()
    d6 = float(trimesh.proximity.closest_point(l6, P2L(dense))[1].min()) - P.TRUNK_OD / 2
    body_pts = sample(mesh_of(T['tool_body']), 100000)
    bp = L2P(body_pts)
    near_port = bp[(bp[:, 0] > -3) & (bp[:, 0] < 12) & (bp[:, 1] > -12.0) & (bp[:, 1] < -8.0) & (bp[:, 2] > 54) & (bp[:, 2] < 73)]
    from scipy.spatial import cKDTree
    port = float(cKDTree(dense).query(near_port)[0].min()) - P.TRUNK_OD / 2
    end_L = P2L(path[-1])
    r = dict(bend_radius_mm=info['bend_radius'], bend_angles_deg=[round(a, 1) for a in info['bend_angles_deg']], straights_mm=[round(a, 1) for a in info['straight_mm']], length_mm=round(info['length_mm'], 1),
             port_clearance_mm=round(port, 2), distance_to_camera_scanner_decoder_body_mm=dist, distance_to_link6_mm=round(d6, 2),
             max_z_of_tube_surface_where_abs_y_gt_12=round(float(out_y[:, 2].max()) + P.TRUNK_OD / 2, 1), end_point_L=np.round(end_L, 1).tolist())
    r['pass'] = bool(info['bend_radius'] >= 15 and port >= 1.0 and d6 >= 5.0 and min(dist['camera_gemini305'], dist['scanner_se4710'], dist['decoder_pl3307']) >= 5.0 and r['max_z_of_tube_surface_where_abs_y_gt_12'] <= 69.0)
    save('6b_trunk', r)


# ------------------------------------------------------------------ 7
def chk_fe():
    """exact voxel FE (lead/exact_fe.py: a cell is solid when its centre is inside the STL), 1.5 mm voxels, 23 N at the lips; about 4 min"""
    import hashlib, re
    stl = os.path.join(HERE, 'stl', 'tool_body.stl')
    p = subprocess.run([sys.executable if False else 'python3', 'lead/exact_fe.py', stl, '1.5', '2'], cwd=LEAD, capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1'))
    got = dict(re.findall(r'(sideways|vertical) 23 N lip ([0-9.]+) mm', p.stdout))
    r = dict(sideways_23N_mm=float(got['sideways']), vertical_23N_mm=float(got['vertical']), voxel_mm=1.5, stl_md5=hashlib.md5(open(stl, 'rb').read()).hexdigest(), stdout=p.stdout.strip().splitlines(),
             v7_same_method_mm=dict(sideways=0.301, vertical=0.221), limit_mm=0.40, target_sideways_mm=0.33,
             note='replaces the earlier 2 mm score2 voxel result (0.21 mm), which was biased low: surface voxelisation + fill thickens the 3 mm walls. 1.0 mm grid: run by the lead, not here.')
    r['pass'] = bool(r['sideways_23N_mm'] <= 0.40)
    r['meets_target'] = bool(r['sideways_23N_mm'] <= 0.33)
    save('7_fe', r)


# ------------------------------------------------------------------ 8
def chk_view():
    T, M = tool_shapes(), module_shapes()
    meshes = {n: mesh_of(s, 0.1, 0.2) for n, s in list(T.items()) + list(M.items())}
    for m in meshes.values():
        m.apply_transform(P.T_LB)          # pad frame

    def caster(excl):
        names = [n for n in meshes if n not in excl]
        cat = trimesh.util.concatenate([meshes[n] for n in names])
        owner = np.concatenate([np.full(len(meshes[n].faces), i) for i, n in enumerate(names)])
        return trimesh.ray.ray_triangle.RayMeshIntersector(cat), owner, names

    def cast(c, O, D, lim):
        ri, owner, names = c
        loc, ir, tri = ri.intersects_location(O, D, multiple_hits=False)
        hit = np.zeros(len(O), bool); by = {}
        for l_, i_, t_ in zip(loc, ir, tri):
            if np.linalg.norm(l_ - O[i_]) < lim[i_]:
                hit[i_] = True; by[names[owner[t_]]] = by.get(names[owner[t_]], 0) + 1
        return hit, by

    def fov(h, v, n):
        X, Y = np.meshgrid(np.linspace(-1, 1, n[0]) * math.tan(math.radians(h / 2)), np.linspace(-1, 1, n[1]) * math.tan(math.radians(v / 2)))
        D = np.stack([X.ravel(), Y.ravel(), np.ones(X.size)], 1)
        return D / np.linalg.norm(D, axis=1)[:, None]
    Tc = P.T_CAM; R = Tc[:3, :3]
    cc = caster(('camera_gemini305',))
    r = {}
    ZS = P.LIP_Z + 50.0
    for tag, (h, v) in (('depth', P.CAM['depth_fov_deg']), ('color', P.CAM['color_fov_deg'])):
        D = fov(h, v, (89, 65)) @ R.T
        O = np.concatenate([np.tile(P.tf(Tc, (dx, 0, 0.3)), (len(D), 1)) for dx in (-9.0, 0.0, 9.0)])
        D3 = np.tile(D, (3, 1))
        lim = np.where(D3[:, 2] > 1e-6, (ZS - O[:, 2]) / np.maximum(D3[:, 2], 1e-6), 1e9)
        hit, by = cast(cc, O, D3, lim)
        r['camera_%s_fov_blocked_pct' % tag] = round(100 * float(hit.mean()), 3); r['camera_%s_blocked_by_rays' % tag] = by
    xs, ys = np.meshgrid(np.linspace(-90, 90, 91), np.linspace(-6, 6, 7))
    S = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, ZS)], 1)
    vis = []
    for dx in (-9.0, 0.0, 9.0):
        o = P.tf(Tc, (dx, 0, 0.3)); d = S - o; dl = np.linalg.norm(d, axis=1); d /= dl[:, None]
        c = d @ R
        inf = (c[:, 2] > 0) & (np.abs(c[:, 0] / c[:, 2]) <= math.tan(math.radians(44))) & (np.abs(c[:, 1] / c[:, 2]) <= math.tan(math.radians(32.5)))
        hit, _ = cast(cc, np.tile(o, (len(S), 1)), d, dl - 0.05)
        vis.append(inf & ~hit)
    r['camera_spine_seen_by_all_3_origins_pct'] = round(100 * float((vis[0] & vis[1] & vis[2]).mean()), 1)
    r['camera_front_to_spine_mm'] = round(float(ZS - P.CAM_FRONT[2]), 1)
    Ts = P.T_SCAN; Rs = Ts[:3, :3]
    cs = caster(('scanner_se4710',))
    pupil = P.tf(Ts, (0, 0, P.SCAN_PUPIL_A))
    hf, vf = P.SCAN_FOV_DEG; th, tv = P.SCAN_FOV_TOL_DEG
    for tag, origins, h, v, n in (('pupil_nominal_42x28', [pupil], hf, vf, (15, 15)), ('pupil_tolerance_44x32', [pupil], hf + 2 * th, vf + 2 * tv, (15, 15)),
                                  ('face_points_42x28', [P.tf(Ts, (wx, ww, 0.05)) for wx in (-11.15, 0, 11.15) for ww in (-4.05, 0, 4.05)], hf, vf, (7, 7))):
        D = fov(h, v, n) @ Rs.T
        O = np.repeat(np.array(origins), len(D), axis=0); Dd = np.tile(D, (len(origins), 1))
        hit, by = cast(cs, O, Dd, np.full(len(O), 300.0))
        r['scanner_%s_clipped_pct' % tag] = round(100 * float(hit.mean()), 2); r['scanner_%s_clipped_by_rays' % tag] = by
    need = np.array([[x, y, P.LIP_Z + g] for g in (20, 30, 40, 50, 60, 70, 80) for x in (-15.0, 0, 15.0) for y in (-6.0, 0, 6.0)])
    d = need - pupil; dl = np.linalg.norm(d, axis=1); d /= dl[:, None]
    hit, _ = cast(cs, np.tile(pupil, (len(need), 1)), d, dl - 0.05)
    c = d @ Rs
    r['scanner_needed_points_blocked'] = int(hit.sum()); r['scanner_needed_points'] = len(need)
    r['scanner_needed_points_inside_fov'] = int(((np.abs(c[:, 0] / c[:, 2]) <= math.tan(math.radians(hf / 2))) & (np.abs(c[:, 1] / c[:, 2]) <= math.tan(math.radians(vf / 2)))).sum())
    r['pass'] = bool(r['camera_depth_fov_blocked_pct'] == 0 and r['scanner_pupil_nominal_42x28_clipped_pct'] == 0 and r['scanner_needed_points_blocked'] == 0 and r['camera_front_to_spine_mm'] >= 90)
    save('8_views', r)


# ------------------------------------------------------------------ 9
def chk_urdf():
    d = os.path.join(SCRATCH, 'urdf'); os.makedirs(d, exist_ok=True)
    w = os.path.join(d, 'wrap.urdf.xacro')
    open(w, 'w').write('<?xml version="1.0"?>\n<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="t">\n  <link name="link6"/>\n  <xacro:include filename="%s"/>\n  <xacro:left_suction_tool prefix="left_" parent="link6"/>\n</robot>\n'
                       % os.path.join(HERE, 'urdf', 'left_suction_tool.urdf.xacro'))
    env = dict(os.environ, ROS_DOMAIN_ID='187', ROS_LOCALHOST_ONLY='1')
    out = os.path.join(d, 'out.urdf')
    p = subprocess.run(['bash', '-c', 'source /opt/ros/humble/setup.bash && xacro "%s" -o "%s" && check_urdf "%s"' % (w, out, out)], env=env, capture_output=True, text=True, cwd=d)
    import re
    missing = []
    if os.path.exists(out):
        missing = [f for f in re.findall(r'filename="file://([^"]+)"', open(out).read()) if not os.path.exists(f)]
    save('9_urdf', dict(returncode=p.returncode, stdout=p.stdout.strip().splitlines(), stderr=p.stderr.strip().splitlines()[-5:], missing_meshes=missing, **{'pass': p.returncode == 0 and not missing}))


ALL = dict(solid=chk_solid, interf=chk_interf, keepout=chk_keepout, wall=chk_wall, minwall=chk_minwall, sweep=chk_sweep, trunk=chk_trunk, fe=chk_fe, view=chk_view, urdf=chk_urdf)

if __name__ == '__main__':
    for k in sys.argv[1:] or list(ALL):
        ALL[k]()
