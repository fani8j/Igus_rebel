"""Verification of v8 beyond check_basic.py (v7 verify.py methods) on the EXPORTED step/parts (moved back to the pad frame P).  -> data/verify.json
    python verify.py [pressed stroke camera scanner flex cartridge flange files print]      (no argument = all; CAD venv)"""
import os, sys, json, math, glob
sys.dont_write_bytecode = True
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import importlib.util
import numpy as np, trimesh
import cadquery as cq
from scipy.spatial import cKDTree
import params as P
import parts as pa
import lib as L
import check_basic as K

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data', 'verify.json')
V7 = os.path.join(P.TOOLING, 'suction_tool_v7')
C = P.C
Lz = P.LIP_Z
TCP_Z = Lz - 5.0
APPROACH_GAP = 50.0


def save(key, val):
    r = json.load(open(DATA)) if os.path.exists(DATA) else {}
    r[key] = val
    json.dump(r, open(DATA, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print('==', key, 'PASS' if val.get('pass') else 'FAIL', flush=True)


_c = {}


def shapes_P():
    if 'tool' not in _c:
        _c['tool'] = {n: L.move(s, P.T_LB) for n, s in K.tool_shapes().items()}
        _c['bag'] = {n: L.move(s, P.T_LB) for n, s in K.module_shapes().items()}
    return _c['tool'], _c['bag']


def meshes_P(bag=False):
    if 'mt' not in _c:
        t, b = shapes_P()
        _c['mt'] = {n: K.mesh_of(s, 0.08, 0.2) for n, s in t.items()}
        _c['mb'] = {n: K.mesh_of(s, 0.1, 0.2) for n, s in b.items()}
    return dict(_c['mt'], **_c['mb']) if bag else dict(_c['mt'])


def v7_meshes_P():
    """v7 visual meshes in the v7 pad frame (for the v7 / v8 comparison of the sensor views, same method)"""
    out = {}
    for f in sorted(glob.glob(os.path.join(V7, 'meshes', 'visual', '*.stl'))):
        m = trimesh.load(f, force='mesh'); m.apply_scale(1000.0); m.apply_transform(np.linalg.inv(P.T_BL7))
        out[os.path.basename(f)[:-4]] = m
    return out


def v7_params():
    keep = sys.modules.pop('params')
    try:
        spec = importlib.util.spec_from_file_location('v7p', os.path.join(V7, 'params.py'))
        m = importlib.util.module_from_spec(spec); sys.modules['params'] = m; spec.loader.exec_module(m)
    finally:
        sys.modules['params'] = keep
    return m


def handoff():
    saved = sys.modules.pop('params')
    d = os.path.join(P.TOOLING, 'common'); sys.path.insert(0, d)
    try:
        spec = importlib.util.spec_from_file_location('common_handoff', os.path.join(d, 'handoff.py'))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally:
        sys.path.remove(d); sys.modules['params'] = saved
    return m


# ------------------------------------------------------------------ pressed pose
def chk_pressed():
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    H = handoff()
    assert abs(H.SUCTION_TCP_COMPRESSED_Z - TCP_Z) < 1e-9

    def dist(a, b):
        d = BRepExtrema_DistShapeShape(a.wrapped, b.wrapped); d.Perform(); return d.Value()
    T, B = shapes_P()
    head_cut = L.aabox((-200, 200), (-200, 200), (Lz - 14.0 - 0.001, Lz + 1))
    body, heads = {}, {}
    up5 = np.eye(4); up5[2, 3] = -5.0
    for n, s in T.items():
        if n.startswith('pad_'):
            body[n] = s.cut(head_cut); heads[n] = L.move(s.intersect(head_cut), up5)
        elif not n.startswith(('tube_', 'trunk_')):
            body[n] = s
    body.update(B)
    res = {}
    for bid, b in C.BOXES.items():
        Ti = np.linalg.inv(H.suction_link6_pose(bid, pulled=False))
        boxes = {}
        for nm, Pw in [('target', H.box_pose(bid, pulled=False))] + [('nb%d' % k, p) for k, p in enumerate(H.neighbour_poses(bid, protrusion=C.NEIGHBOUR_PROTRUSION))]:
            Tt = Ti @ Pw
            boxes[nm] = L.obox(Tt[:3, 3], Tt[:3, :3], [b['t'], b['l'], b['h']])
        per = {n: min(dist(s, x) for x in boxes.values()) for n, s in body.items()}
        tool = {n: v for n, v in per.items() if not n.startswith('bag:')}
        bag = {n: v for n, v in per.items() if n.startswith('bag:')}
        res[str(bid)] = dict(box=b['name'], thickness=b['t'],
                             tool_min_mm=round(min(tool.values()), 2), tool_min_part=min(tool, key=tool.get), bag_module_min_mm=round(min(bag.values()), 2),
                             pad_heads_to_neighbours_mm=round(min(dist(h, boxes[k]) for h in heads.values() for k in boxes if k != 'target'), 2),
                             tool_body_mm=round(per['tool_body'], 2), camera_mm=round(per['camera_gemini305'], 2), scanner_mm=round(per['scanner_se4710'], 2), decoder_mm=round(per['decoder_pl3307'], 2),
                             five_closest_mm={k: round(v, 2) for k, v in sorted(tool.items(), key=lambda kv: kv[1])[:5]})
        print('box', bid, res[str(bid)]['tool_min_mm'], res[str(bid)]['tool_min_part'], 'bag', res[str(bid)]['bag_module_min_mm'], flush=True)
    r = dict(per_box=res, protrusion_mm=C.NEIGHBOUR_PROTRUSION, method='common/handoff pressed pose (compressed TCP z 154), neighbours 15 mm proud, exact OCC solid distance, pad heads retracted 5 mm, tubes excluded')
    r['pass'] = bool(all(v['tool_min_mm'] > 0.5 and v['bag_module_min_mm'] > 0.5 for v in res.values()))
    save('pressed_pose', r)


# ------------------------------------------------------------------ buffer stroke
def chk_stroke():
    T, B = shapes_P()
    worst = {}
    for i, x in enumerate(P.PAD_X):
        head = L.union([L.zstadium(x, 0, Lz - 1.5, Lz, 30.8, 4.8), L.zstadium(x, 0, Lz - 8.0, Lz - 1.5, 24.0, 3.6), L.zstadium(x, 0, Lz - 14.0, Lz - 8.0, 16.0, 4.0)])
        nm = 'pad_' + 'LMR'[i]
        for s in np.arange(0, 10.01, 1.0):
            tr = np.eye(4); tr[2, 3] = -s
            h = L.move(head, tr)
            for n, sh in list(T.items()) + list(B.items()):
                if n != nm:
                    v = L.common_vol(h, sh)
                    if v > 0.01:
                        worst['%s~%s' % (nm, n)] = max(worst.get('%s~%s' % (nm, n), 0), round(v, 2))
    gap = (Lz - 14.0 - 10.0) - P.BAR_FRONT
    save('buffer_stroke', dict(stroke_mm=10.0, collisions_mm3=worst, gap_head_to_bar_front_at_full_stroke_mm=gap, **{'pass': bool(not worst and gap > 0)},
                               note='sliding head in front of the bar; buffer body, rear hex, elbow and tube stay on the clamped body (ASSUMED from the catalog drawing, as v7)'))


# ------------------------------------------------------------------ camera
def neighbour_boxes(bid, zspine, protrusion, side=(-1, 1)):
    """neighbour cartons in the pad frame: spine plane of the target at z = zspine, neighbours `protrusion` closer to the tool; thickness along y, height along x"""
    b = C.BOXES[bid]; t, h, l = b['t'], b['h'], b['l']
    out = []
    for s in side:
        m = trimesh.creation.box(extents=[h, t, l + protrusion]); m.apply_translation([0, s * t, zspine + (l + protrusion) / 2 - protrusion]); out.append(m)
    return out


def inter(meshes):
    return trimesh.ray.ray_triangle.RayMeshIntersector(trimesh.util.concatenate(meshes))


def blocked(ri, o, d, lim):
    loc, ir, _ = ri.intersects_location(o, d, multiple_hits=False)
    out = np.zeros(len(o), bool)
    for l_, i_ in zip(loc, ir):
        if np.linalg.norm(l_ - o[i_]) < lim[i_]:
            out[i_] = True
    return out


def camera_views(meshes, Tc):
    """per box: visible share of the target / neighbour spines from the front-face centre at the approach pose (neighbours flush and 15 mm proud)"""
    inv = np.linalg.inv(Tc); C0 = Tc[:3, 3]; ZS = Lz + APPROACH_GAP
    hf, vf = C.CAMERA['depth_fov_deg']
    tool = [m for n, m in meshes.items() if not n.startswith('camera')]
    out = {}
    for prot, tag in ((0.0, 'flush'), (C.NEIGHBOUR_PROTRUSION, 'proud15')):
        for bid, b in C.BOXES.items():
            t = b['t']
            ri = inter(tool + neighbour_boxes(bid, ZS, prot))

            def seen(ys, z):
                pts = np.array([[x, y, z] for x in (-60.0, -30.0, 0.0, 30.0, 60.0) for y in ys])
                pc = (inv @ np.column_stack([pts, np.ones(len(pts))]).T).T[:, :3]
                infov = (pc[:, 2] > 0) & (np.degrees(np.arctan2(np.abs(pc[:, 0]), pc[:, 2])) <= hf / 2) & (np.degrees(np.arctan2(np.abs(pc[:, 1]), pc[:, 2])) <= vf / 2)
                d = pts - C0; dl = np.linalg.norm(d, axis=1); d /= dl[:, None]
                return infov & ~blocked(ri, np.tile(C0, (len(pts), 1)), d, dl - 0.05)
            ys_t = np.linspace(-t / 2 + 0.3, t / 2 - 0.3, 9)
            ys_n = np.concatenate([np.linspace(t / 2 + 0.3, 1.5 * t - 0.3, 9), np.linspace(-1.5 * t + 0.3, -t / 2 - 0.3, 9)])
            out.setdefault(str(bid), {})[tag] = dict(target_spine_visible_pct=round(100 * float(seen(ys_t, ZS).mean()), 1), neighbour_spines_visible_pct=round(100 * float(seen(ys_n, ZS - prot).mean()), 1))
    return out


def chk_camera():
    Tc = P.T_CAM; C0 = Tc[:3, 3]; inv = np.linalg.inv(Tc)
    meshes = meshes_P()
    hf, vf = C.CAMERA['depth_fov_deg']
    ZS = Lz + APPROACH_GAP
    F_PX = 0.5 * 1280 / math.tan(math.radians(C.CAMERA['color_fov_deg'][0] / 2))
    F_PY = 0.5 * 800 / math.tan(math.radians(C.CAMERA['color_fov_deg'][1] / 2))
    codes = {'DataMatrix 10 mil': 0.254, 'DataMatrix 15 mil': 0.381, 'DataMatrix 20 mil': 0.508, 'EAN-13 0.33 mm': 0.33}

    def pitch(z):
        def px(p):
            a, b, c = (inv @ np.append(p, 1))[:3]
            return np.array([F_PX * a / c, F_PY * b / c])
        p0 = np.array([0, 0, z])
        return max(1.0 / np.linalg.norm(px(p0 + [0.5, 0, 0]) - px(p0 - [0.5, 0, 0])), 1.0 / np.linalg.norm(px(p0 + [0, 0.5, 0]) - px(p0 - [0, 0.5, 0])))
    bar = {}
    for gap in (15.0, 20.0, 30.0, 33.0, 36.0, 45.0, 50.0):
        z = Lz + gap; depth = z - C0[2]; q = pitch(z)
        bar['lip+%g' % gap] = dict(depth_mm=round(float(depth), 1), mm_per_px=round(float(q), 4), px_per_module={k: round(v / q, 2) for k, v in codes.items()},
                                   y_visible_at_x0_mm=[round(float(C0[1] + s * depth * math.tan(math.radians(vf / 2))), 1) for s in (-1, 1)], good_depth_ge_90=bool(depth >= 90))
    depth = float(ZS - C0[2])
    cover = dict(front_face_centre_mm=C0.tolist(), optical_axis=Tc[:3, 2].tolist(), approach_lip_to_spine_mm=APPROACH_GAP, depth_to_spine_mm=depth,
                 depth_footprint_on_spine_plane_mm=dict(x=[round(float(C0[0] + s * depth * math.tan(math.radians(hf / 2))), 1) for s in (-1, 1)], y=[round(float(C0[1] + s * depth * math.tan(math.radians(vf / 2))), 1) for s in (-1, 1)]),
                 margin_deg_at_y_plus24=round(vf / 2 - math.degrees(math.atan((24 - C0[1]) / depth)), 1), margin_deg_at_x_pm60=round(hf / 2 - math.degrees(math.atan((60 + abs(C0[0])) / depth)), 1),
                 max_z_of_camera=round(float(meshes['camera_gemini305'].bounds[1][2]), 1))
    vis = camera_views(meshes, Tc)
    v7p = v7_params()
    vis7 = camera_views(v7_meshes_P(), v7p.T_CAM)
    r = dict(coverage=cover, barcode=bar, visibility_v8=vis, visibility_v7_same_method=vis7,
             usb_c='plug + 30 mm behind it free (check_basic 6)', note='rays from the front-face centre; colour camera 1280 x 800 pinhole model, datasheet FOV')
    r['pass'] = bool(all(v['flush']['target_spine_visible_pct'] >= 99.9 and v['proud15']['target_spine_visible_pct'] >= vis7[k]['proud15']['target_spine_visible_pct'] - 0.1 for k, v in vis.items()) and depth >= 90)
    r['pass_rule'] = 'full target spine with flush neighbours, not less than v7 with 15 mm proud neighbours (neither tool sees all of it then), depth >= 90'
    save('camera', r)


# ------------------------------------------------------------------ scanner
def scanner_rows(meshes, Ts, gap, protrusion, bid, xs=np.arange(-150.0, 150.1, 2.0)):
    """spine rows (x) readable at lip + gap: share of the spine width (thickness of box bid) inside the 42 x 28 deg field and with a free line of sight from the pupil"""
    b = C.BOXES[bid]; t = b['t']
    ys = np.linspace(-t / 2 + 0.3, t / 2 - 0.3, 13)
    z = Lz + gap
    pupil = P.tf(Ts, (0, 0, P.SCAN_PUPIL_A))
    pts = np.array([[x, y, z] for x in xs for y in ys])
    d = pts - pupil; dl = np.linalg.norm(d, axis=1); d /= dl[:, None]
    c = d @ Ts[:3, :3]
    infov = (c[:, 2] > 0) & (np.abs(c[:, 0] / c[:, 2]) <= math.tan(math.radians(21))) & (np.abs(c[:, 1] / c[:, 2]) <= math.tan(math.radians(14)))
    ok = infov.copy()
    occ = [m for n, m in meshes.items() if not n.startswith('scanner')] + neighbour_boxes(bid, z, protrusion)
    idx = np.where(infov)[0]
    if len(idx):
        ok[idx] &= ~blocked(inter(occ), np.tile(pupil, (len(idx), 1)), d[idx], dl[idx] - 0.05)
    g = ok.reshape(len(xs), len(ys))
    share = g.mean(1)
    in_row = infov.reshape(len(xs), len(ys)).any(1)
    full = xs[share >= 0.999]
    widest = float(share[in_row].max()) * t if in_row.any() else 0.0
    return dict(rows_full_width_x_mm=[float(full.min()), float(full.max())] if len(full) else None, visible_width_of_spine_mm_best_row=round(widest, 1), spine_width_mm=t)


def chk_scanner():
    v7p = v7_params()
    out = {}
    for tag, meshes, Ts in (('v8', meshes_P(), P.T_SCAN), ('v7', v7_meshes_P(), v7p.T_SCAN)):
        S0, sa = Ts[:3, 3], Ts[:3, 2]
        angle = math.degrees(math.acos(sa[2]))
        F = 0.5 * 1280 / math.tan(math.radians(21))
        rows = {}
        for g in (20, 30, 40, 50, 60, 70, 80):
            t = (Lz + g - S0[2]) / sa[2]
            hit = S0 + sa * t
            rows['lip+%d' % g] = dict(axis_distance_mm=round(float(t), 1), axis_hit_x_y_mm=[round(float(hit[0]), 1), round(float(hit[1]), 1)],
                                      px_per_module={k: round(float(m / (t / F)), 2) for k, m in (('DataMatrix 10 mil', .254), ('DataMatrix 15 mil', .381), ('DataMatrix 20 mil', .508), ('EAN-13', .33))},
                                      in_range_DM10_74_257=bool(74 <= t <= 257), in_range_EAN13_46_660=bool(46 <= t <= 660),
                                      flush=scanner_rows(meshes, Ts, g, 0.0, 5), proud15=scanner_rows(meshes, Ts, g, C.NEIGHBOUR_PROTRUSION, 5),
                                      proud15_box4_16mm=scanner_rows(meshes, Ts, g, C.NEIGHBOUR_PROTRUSION, 4))
        out[tag] = dict(angle_to_spine_normal_deg=round(angle, 1), neighbour_shadow_of_15mm_proud_mm=round(15 * abs(sa[1] / sa[2]), 1), planes=rows)
        print(tag, 'done', flush=True)
    r = dict(out, note='12 mm spine = box 5 (16 mm: box 4); neighbours on both sides; 1280 px over 42 deg; ranges from the SE4710 datasheet')
    r['pass'] = bool(all(v['flush']['visible_width_of_spine_mm_best_row'] >= v['flush']['spine_width_mm'] - 0.7 for v in out['v8']['planes'].values()))
    r['pass_rule'] = 'full spine width seen with flush neighbours at every plane lip+20..80; proud neighbours reported, not judged'
    save('scanner', r)


# ------------------------------------------------------------------ decoder flex
FLEX = dict(length=89.4, width=14.0, thick=0.3, bend_r=5.0)         # width / thickness / minimum static radius ASSUMED (27-way 0.5 mm pitch flex); length from the datasheet
BOARD_PORTS = {'board -y end face, centre': (((-16.5, -69.0, 36.3)), (0.0, 1.0, 0.0)), 'board underside, centre': (((-16.5, -55.5, 33.1)), (0.0, 0.0, 1.0)),
               'board -x end face, centre': (((-36.0, -55.5, 36.3)), (1.0, 0.0, 0.0))}
ROUTES = {       # intermediate corner points (P); start = engine rear face centre, leaving along -a
    'board -y end face, centre': [(10.6, -81.5, 38.0), (-4.0, -84.0, 33.0), (-16.5, -80.0, 36.3)],
    'board underside, centre': [(10.6, -81.5, 38.0), (6.0, -76.0, 22.0), (-16.5, -55.5, 22.0)],
    'board -x end face, centre': [(10.6, -81.5, 38.0), (-4.0, -84.0, 22.0), (-45.0, -70.0, 26.0), (-46.0, -55.5, 36.3)],
}


def chk_flex():
    start = P.tf(P.T_SCAN, (0, 0, -P.ENGINE['depth'])); d0 = -P.T_SCAN[:3, 2]
    meshes = meshes_P(bag=True)
    scene = trimesh.util.concatenate([m for n, m in meshes.items() if not n.startswith(('scanner', 'decoder'))])
    pts_s = K.sample(scene, 250000)
    kd = cKDTree(pts_s)
    res = {}
    for name, (end, d1) in BOARD_PORTS.items():
        end = np.array(end, float); d1 = np.array(d1, float)
        corners = [start, start + d0 * 8.0] + [np.array(p, float) for p in ROUTES[name]] + [end - d1 * 6.0, end]
        corners = [c for i, c in enumerate(corners) if i == 0 or np.linalg.norm(c - corners[i - 1]) > 0.5]
        i = 1
        while i < len(corners) - 1:                                       # drop straight-through corners (no bend to fillet)
            u, v = corners[i] - corners[i - 1], corners[i + 1] - corners[i]
            if np.linalg.norm(np.cross(u / np.linalg.norm(u), v / np.linalg.norm(v))) < 0.01:
                del corners[i]
            else:
                i += 1
        rad = FLEX['bend_r']
        try:
            path, info = pa.fillet_path(corners, rad)
        except AssertionError as e:
            res[name] = dict(error=str(e)); continue
        dense = np.vstack([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.5)))[:, None] for a, b in zip(path[:-1], path[1:])])
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
        free = (s > 3.0) & (s < s[-1] - 3.0)
        # ribbon: width direction carried along the path (parallel transport of the engine long axis)
        w = P.T_SCAN[:3, 0].copy(); edges = []
        for i in range(len(dense) - 1):
            t = dense[i + 1] - dense[i]; n = np.linalg.norm(t)
            if n < 1e-6:
                continue
            t /= n; w = w - (w @ t) * t; w /= np.linalg.norm(w)
            if free[i]:
                edges.append([dense[i] + w * k for k in np.linspace(-FLEX['width'] / 2, FLEX['width'] / 2, 8)])
        centre_d = float(kd.query(dense[free])[0].min())
        rib = np.array(edges).reshape(-1, 3)
        rd = kd.query(rib)[0]
        l6 = P.tf(np.eye(4), (0, 0, 0))
        q = rib @ P.T_BL[:3, :3].T + P.T_BL[:3, 3]
        in_l6 = int(((q[:, 2] < P.FLANGE_Z) & (np.hypot(q[:, 0], q[:, 1]) < 40.4)).sum())
        L_ = float(info['length_mm'])
        res[name] = dict(connector_point_P=end.tolist(), corners_P=[c.round(1).tolist() for c in corners], length_mm=round(L_, 1), slack_of_89p4_mm=round(FLEX['length'] - L_, 1),
                         straight_line_mm=round(float(np.linalg.norm(end - start)), 1), min_bend_radius_mm=rad, bend_angles_deg=[round(a) for a in info['bend_angles_deg']],
                         centre_line_min_clearance_mm=round(centre_d, 2), ribbon_min_clearance_mm=round(float(rd.min()), 2), ribbon_points_within_0p5mm=int((rd < 0.5).sum()), ribbon_points=len(rib),
                         ribbon_points_in_link6_housing=in_l6, z_max_where_abs_y_gt_12=round(float(dense[np.abs(dense[:, 1]) > 12][:, 2].max()), 1))
        print(name, res[name], flush=True)
    good = [n for n, v in res.items() if 'error' not in v and v['length_mm'] <= FLEX['length'] and v['ribbon_points_within_0p5mm'] == 0 and v['ribbon_points_in_link6_housing'] == 0]
    save('decoder_flex', dict(flex=FLEX, engine_rear_exit_P=start.round(1).tolist(), routes=res, routes_clear_at_full_width=good,
                              note='connector position on the PL3307-B is NOT in the spec sheet: three candidates. Centre-line polyline with tangent arcs; the ribbon width is parallel-transported, so lateral moves assume one fold / twist. The slack must be looped or folded and is not modelled.',
                              **{'pass': bool(good)}))


# ------------------------------------------------------------------ bag-cup cartridge removal (bag_cup_module metrics.swap_access, with v8)
def chk_cartridge():
    d = os.path.join(P.BAG_DIR, 'step', 'left')
    T_LC = np.array(json.load(open(os.path.join(P.BAG_DIR, 'data', 'cand_L1.json')))['T_LC'])
    mod = {os.path.basename(f)[:-5].replace('receiver_left', 'receiver'): K.mesh_of(cq.importers.importStep(f).val(), 0.1, 0.2) for f in sorted(glob.glob(os.path.join(d, '*.step'))) if 'v8_pad' not in f}
    tool = {n: K.mesh_of(s, 0.1, 0.2) for n, s in K.tool_shapes().items()}          # link6
    moving = ('bag_cup', 'cup_cartridge', 'thumb_screw_m4', 'retaining_clip', 'o_ring', 'insert_g18_cartridge', 'dowel_0', 'dowel_1')
    static = dict(tool, **{n: m for n, m in mod.items() if n not in moving})
    Ti = np.linalg.inv(T_LC)
    head_z, sx, sy = None, None, None
    spec = importlib.util.spec_from_file_location('bagp', os.path.join(P.BAG_DIR, 'params.py'))
    keep = sys.modules.pop('params')
    try:
        BP = importlib.util.module_from_spec(spec); sys.modules['params'] = BP; spec.loader.exec_module(BP)
    finally:
        sys.modules['params'] = keep
    sx, sy = BP.SCREW['xy']; top = BP.BASE_T + BP.SCREW['head_h']
    LIFT, SLIDE = BP.SCREW_UNSCREW_TRAVEL + 1.0, 30.0
    st = trimesh.util.concatenate(list(static.values()))
    hand = []
    for sg in (-1, 1):
        for ang in np.radians(np.linspace(-20, 20, 5)):
            for rr in np.linspace(6.5, 14.0, 5):
                for zz in np.linspace(BP.BASE_T + 0.3, top + 1.0, 4):
                    hand.append([sx + rr * math.sin(ang), sy + sg * rr * math.cos(ang), zz])
    tipf = [[sx + rr * math.cos(t), sy + rr * math.sin(t), top + zz] for rr in (0.0, 3.5, 7.0) for t in np.linspace(0, 2 * math.pi, 24, endpoint=False) for zz in np.linspace(0.5, 12.0, 6)]

    def inside(pts):
        q = np.array(pts) @ T_LC[:3, :3].T + T_LC[:3, 3]
        hit = {}
        for n, m in static.items():
            k = int(m.contains(q).sum())
            if k:
                hit[n] = k
        return hit
    ptsC = np.vstack([K.sample(mod[n], 3000) for n in ('cup_cartridge', 'bag_cup', 'retaining_clip')])
    ptsS = K.sample(mod['thumb_screw_m4'], 3000)
    ptsC, ptsS = (ptsC - T_LC[:3, 3]) @ T_LC[:3, :3], (ptsS - T_LC[:3, 3]) @ T_LC[:3, :3]          # exported link6 -> cartridge frame C
    path = [(0.0, 0.0, min(z, LIFT)) for z in np.arange(0, LIFT + 1e-9, 0.92)] + [(x, 0.0, LIFT) for x in np.arange(1.0, SLIDE + 1e-9, 1.0)] + [(SLIDE, 0.0, z) for z in np.arange(LIFT + 1, LIFT + 60.0 + 1e-9, 2.0)]
    rest = {n: m for n, m in static.items() if n != 'receiver'}
    kd = cKDTree(K.sample(trimesh.util.concatenate(list(rest.values())), 200000))
    body_kd = cKDTree(K.sample(tool['tool_body'], 100000))
    rp = K.sample(static['receiver'], 80000)
    rpC = rp @ Ti[:3, :3].T + Ti[:3, 3]
    flank = (np.abs(rpC[:, 1]) >= BP.SEAT_HY - 0.1) & (rpC[:, 2] <= 3.6)
    kd_rec = cKDTree(rp[(rpC[:, 2] > 0.05) & ~flank]); kd_up = cKDTree(rp[rpC[:, 2] > 0.05])
    dmin, where, first, bmin = 1e9, None, None, 1e9
    for k, off in enumerate(path[1:], 1):
        pm = (ptsC + off) @ T_LC[:3, :3].T + T_LC[:3, 3]; ps = (ptsS + off) @ T_LC[:3, :3].T + T_LC[:3, 3]
        d_ = float(min(kd.query(pm)[0].min(), kd.query(ps)[0].min(), (kd_up if off[2] >= 5.0 else kd_rec).query(pm)[0].min()))
        bmin = min(bmin, float(body_kd.query(pm)[0].min()), float(body_kd.query(ps)[0].min()))
        if d_ < dmin:
            dmin, where = d_, off
        if d_ < 0.5 and first is None:
            first = dict(step=k, offset_mm=list(off))
    pinch, finger = inside(hand), inside(tipf)
    save('bag_cup_cartridge_removal', dict(path='lift %.0f (+z_C), slide %.0f (+x_C), lift 60 (+z_C)' % (LIFT, SLIDE), first_collision=first, min_clearance_mm=round(dmin, 2), min_clearance_at_offset=list(where),
                                           min_clearance_to_tool_body_mm=round(bmin, 2), pinch_hand_space_points_inside_parts=pinch, fingertip_cylinder_points_inside_parts=finger,
                                           **{'pass': bool(first is None and not pinch and dmin >= 0.5)}))


# ------------------------------------------------------------------ flange screws
def chk_flange():
    scr = np.array([[x, y, 0.0] for x, y in P.FLANGE_HOLES])
    O = np.array([0, 0, P.FLANGE_Z])
    lip = P.tf(P.T_BL, (0, 0, Lz))
    R = P.T_BL[:3, :3]
    cases = {'sideways +y 23 N': ((0, 23.0, 0), (0, 0, Lz)), 'sideways -y 23 N': ((0, -23.0, 0), (0, 0, Lz)), 'vertical +x 23 N': ((23.0, 0, 0), (0, 0, Lz)), 'vertical -x 23 N': ((-23.0, 0, 0), (0, 0, Lz)),
             'press 23 N on pad +x': ((0, 0, -23.0), (60.0, 0, Lz)), 'press 23 N on pad -x': ((0, 0, -23.0), (-60.0, 0, Lz)), 'pull 3 pads 27.8 N': ((0, 0, 27.84), (0, 0, Lz))}
    sx2, sy2 = float((scr[:, 0] ** 2).sum()), float((scr[:, 1] ** 2).sum())
    out = {}
    for n, (f, p) in cases.items():
        F = R @ np.array(f, float); M = np.cross(P.tf(P.T_BL, p) - O, F)
        t = F[2] / 6.0 - M[1] * scr[:, 0] / sx2 + M[0] * scr[:, 1] / sy2          # rigid plate, screws only (+ = tension), v7 model
        # edge pivot: the moment opens the joint about the hub rim; tension proportional to the distance from the rim
        m = math.hypot(M[0], M[1])
        u = np.array([-M[1], M[0]]) / max(m, 1e-9)                                   # direction of the tension side
        dist = P.HUB_D / 2 + scr[:, :2] @ u
        te = m * dist.max() / float((dist ** 2).sum()) + max(F[2], 0) / 6.0
        out[n] = dict(wrench_F_N=F.round(2).tolist(), wrench_M_Nm=(M / 1000).round(2).tolist(), max_tension_N=round(float(np.max(t)), 1), max_tension_edge_pivot_N=round(float(te), 1),
                      shear_per_screw_N=round(float(math.hypot(F[0], F[1]) / 6 + abs(M[2]) / (6 * 21.5)), 1))
    tmax = max(max(v['max_tension_N'], v['max_tension_edge_pivot_N']) for v in out.values())
    A = math.pi * (C.M3_CSK_D / 2 + C.M3_CLR / 2) * math.sqrt(2.0) * ((C.M3_CSK_D - C.M3_CLR) / 2)
    r = dict(cases=out, max_tension_N=tmax, csk_cone_area_mm2=round(A, 1), cone_stress_from_load_MPa=round(tmax / A, 2), plate_bending_MPa=round(6 * tmax * 5.5 / (20.0 * P.HUB_T ** 2), 2),
             preload_torque_for_SF3_on_25MPa_Nm=round(25.0 / 3 * A * 0.2 * 3.0 / 1000, 3), lip_centre_in_L=lip.round(1).tolist(), lever_flange_to_lips_mm=round(float(np.linalg.norm(lip - O)), 1),
             note='first-order rigid-plate model; preload not included: CSK preload is the dominant load on the plastic (hand tight, about 0.15 Nm, thread locker)')
    r['pass'] = bool(tmax < 200)
    r['pass_rule'] = 'load tension below 200 N (cone stress < 6 MPa); M3 itself is far stronger'
    save('flange_screws', r)


# ------------------------------------------------------------------ files
def chk_files():
    built = {d['name']: d['shape'] for d in pa.build_parts()}                       # current source, pad frame
    step, stl = {}, {}
    for n, s in K.tool_shapes().items():
        v = built[n].Volume()
        step[n] = dict(valid=bool(s.isValid()), solids=len(s.Solids()), volume_error_vs_source=round(abs(s.Volume() - v) / v, 6))
    asm = cq.importers.importStep(os.path.join(HERE, 'step', 'assembly.step'))
    n_asm = sum(len(o.Solids()) for o in asm.vals())
    for f in sorted(glob.glob(os.path.join(HERE, 'stl', '*.stl')) + glob.glob(os.path.join(HERE, 'meshes', 'visual', '*.stl'))):
        m = trimesh.load(f, force='mesh')
        stl[os.path.relpath(f, HERE)] = dict(watertight=bool(m.is_watertight), winding_consistent=bool(m.is_winding_consistent))
    r = dict(step_parts=step, assembly_solids=n_asm, stl=stl, source_parts=len(built), not_watertight=[k for k, v in stl.items() if not v['watertight']])
    r['pass'] = bool(all(v['valid'] and v['solids'] == 1 and v['volume_error_vs_source'] < 1e-3 for v in step.values()) and len(step) == len(built) and n_asm == len(built) and not r['not_watertight'])
    save('files', r)


# ------------------------------------------------------------------ printability
def support_grid(mesh, up, pitch=1.0, bridge_mm=12.0):
    """support_model.support_voxel, also returning the masks and the voxel centres (pad frame)"""
    from scipy import ndimage as ndi
    import support_model as sm
    z = np.asarray(up, float); z /= np.linalg.norm(z)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = a - (a @ z) * z; x /= np.linalg.norm(x); Rm = np.stack([x, np.cross(z, x), z])
    vg = sm.rotate_up(mesh, up).voxelized(pitch).fill()
    solid = vg.matrix.astype(bool); nx, ny, nz = solid.shape
    st = ndi.generate_binary_structure(2, 2)
    need = np.zeros_like(solid); prev = np.ones((nx, ny), bool)
    for k in range(nz):
        S = solid[:, :, k]; ok = S & ndi.binary_dilation(prev, st); over = S & ~ok
        if over.any():
            d = ndi.distance_transform_edt(~ok) * pitch if ok.any() else np.full(S.shape, 1e9)
            need[:, :, k] = over & ~(d <= bridge_mm / 2.0)
        prev = S
    sup = np.zeros_like(solid); act = np.zeros((nx, ny), bool)
    for k in range(nz - 1, -1, -1):
        sup[:, :, k] = act & ~solid[:, :, k]
        act = (act & ~solid[:, :, k]) | need[:, :, k]
    idx = np.argwhere(np.ones_like(solid))
    centres = trimesh.transform_points(idx.astype(float), vg.transform) @ Rm       # back to the pad frame
    return solid, sup, centres.reshape(solid.shape + (3,))


REGIONS = {'collector pocket': ((-10, 10), (-8.4, 8.4), (77.5, 95.0)), 'washer relief / middle pad': ((-12, 12), (-12, 12), (122.4, 127.0)),
           'front hex pockets': ((-69, 69), (-7.5, 7.5), (130.3, 133.5)), 'bar rear pockets': ((-48.5, 48.5), (-8.4, 8.4), (127.0, 130.5)),
           'scanner cradle': ((-6, 25), (-82, -62), (44, 66)), 'seat boss (bag cup)': ((-34, -14), (-11.6, 11.6), (58, 86)), 'twin-wall neck interior': ((-16, 16), (-8.4, 8.4), (40, 122))}


def analyse_support(mesh, up):
    from scipy import ndimage as ndi
    solid, sup, c = support_grid(mesh, up)
    lab, n = ndi.label(sup, ndi.generate_binary_structure(3, 3))
    comps, trapped = 0, []
    dirs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dy or dz]
    pad = np.pad(solid, 1)
    for i in range(1, n + 1):
        idx = np.argwhere(lab == i)
        if len(idx) < 20:
            continue
        comps += 1
        pick = idx[:: max(1, len(idx) // 60)]
        reach = False
        for p in pick:
            for d in dirs:
                q = p + 1
                while True:
                    q = q + d
                    if (q < 0).any() or (q >= pad.shape).any():
                        reach = True; break
                    if pad[tuple(q)]:
                        break
                if reach:
                    break
            if reach:
                break
        if not reach:
            trapped.append(dict(volume_cm3=round(len(idx) / 1000, 3), centre_P=c[lab == i].mean(0).round(1).tolist()))
    pts = c[sup]
    reg = {}
    for name, (x, y, z) in REGIONS.items():
        m = (pts[:, 0] > x[0]) & (pts[:, 0] < x[1]) & (pts[:, 1] > y[0]) & (pts[:, 1] < y[1]) & (pts[:, 2] > z[0]) & (pts[:, 2] < z[1])
        reg[name] = round(float(m.sum()) / 1000, 2)
    return dict(support_components_over_20mm3=comps, components_with_no_straight_line_out=trapped, support_cm3_by_region=reg)


def chk_print():
    import support_model as sm
    body = shapes_P()[0]['tool_body']
    m = K.mesh_of(body, 0.08, 0.15)
    zl = P.T_LB[:3, 2]; xl = P.T_LB[:3, 0]
    dirs = {'+x': [1, 0, 0], '-x': [-1, 0, 0], '+y': [0, 1, 0], '-y': [0, -1, 0], '+z': [0, 0, 1], '-z': [0, 0, -1], '+zL': zl, '-zL': -zl, '+xL': xl, '-xL': -xl}
    res = {}
    axes = {'neck at the hub root (link6 z)': zl, 'upper neck (pad z)': np.array([0, 0, 1.0]), 'pad bar long axis (pad x)': np.array([1.0, 0, 0])}
    for k, v in dirs.items():
        v = np.array(v, float)
        s = sm.support_voxel(m, v)
        e = sm.rotate_up(m, v); ext = e.bounds[1] - e.bounds[0]
        res[k] = dict(up_in_P=v.round(3).tolist(), support_cm3=round(s['support_cm3'], 2), overhang_area_mm2=round(s['overhang_area_mm2']), height_mm=round(float(ext[2]), 1), footprint_mm=[round(float(ext[0]), 1), round(float(ext[1]), 1)],
                      axis_angle_out_of_layer_plane_deg={a: round(math.degrees(math.asin(min(1.0, abs(float(ax @ v))))), 0) for a, ax in axes.items()})
        print(k, res[k]['support_cm3'], res[k]['axis_angle_out_of_layer_plane_deg'], flush=True)
    order = sorted(res, key=lambda k: res[k]['support_cm3'])
    # recommended: no load axis more than 50 deg out of the layer plane, then least support
    inplane = [k for k in order if max(res[k]['axis_angle_out_of_layer_plane_deg'].values()) <= 50]
    rec = inplane[0] if inplane else order[0]
    detail = {k: analyse_support(m, np.array(dirs[k], float)) for k in dict.fromkeys([rec, order[0]] + inplane[:2])}
    r = dict(directions=res, order_by_support=order, recommended=rec, least_support=order[0], support_detail=detail,
             method='support_model.py (v7): 1 mm voxels, 45 deg rule, 12 mm bridging; 10 directions (pad and link6 axes). "trapped" = no straight voxel line (26 directions) out of the part. An axis angle of 0 means the layers run along it (good); 90 means layers stacked across it (weak).')
    r['pass'] = bool(not detail[rec]['components_with_no_straight_line_out'])
    save('printability', r)


ALL = dict(pressed=chk_pressed, stroke=chk_stroke, camera=chk_camera, scanner=chk_scanner, flex=chk_flex, cartridge=chk_cartridge, flange=chk_flange, files=chk_files, print=chk_print)

if __name__ == '__main__':
    for k in sys.argv[1:] or list(ALL):
        ALL[k]()
