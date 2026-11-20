"""Verification driver.   python verify.py cand <NAME> [<NAME> ...]   -> data/cand_<NAME>.json  (one candidate per process, <= 4 in parallel)
                         python verify.py collect                      -> data/verify.json  (all candidates + strength / seal / vacuum / chosen placement / sizes)
Candidates: left L1 (-x wall, chosen), L1t (tilted 20 deg), L2 (+x end), L3 (-y end); right R1 (+y, stop bolts, chosen), R1m (-y), R2 (gripper plate inserts)."""
import os, sys, json, math, time, itertools
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np, trimesh
import cadquery as cq
import params as P
import parts as pa
import candidates as CA
import context as CX
import metrics as M
import analysis as AN
import place as PL
from parts import L
from meshlib_local import to_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
os.makedirs(DATA, exist_ok=True)
V7 = P.V7
RIGHT_REPLACED = {'R1': ['hw_06', 'hw_08'], 'R1m': ['hw_06', 'hw_07', 'hw_08', 'hw_09'], 'R2': ['hw_15', 'hw_17']}
DESIGNED_CONTACT = {('o_ring', 'receiver'), ('o_ring', 'cup_cartridge'), ('dowel_0', 'receiver'), ('dowel_1', 'receiver'), ('dowel_0', 'cup_cartridge'), ('dowel_1', 'cup_cartridge'),
                    ('thumb_screw_m4', 'receiver'), ('thumb_screw_m4', 'cup_cartridge'), ('retaining_clip', 'thumb_screw_m4'), ('retaining_clip', 'cup_cartridge'), ('insert_g18_cartridge', 'cup_cartridge'), ('insert_g18_receiver', 'receiver'),
                    ('pushin_fitting', 'receiver'), ('pushin_fitting', 'insert_g18_receiver'), ('bag_cup', 'insert_g18_cartridge'), ('bag_cup', 'cup_cartridge'), ('tube_stub', 'pushin_fitting'),
                    ('m4_attach_0', 'receiver'), ('m4_attach_1', 'receiver'), ('m4_attach_0', 'v8_pad_left'), ('m4_attach_1', 'v8_pad_left'), ('v8_pad_left', 'receiver'),
                    ('m5x60_foot_0', 'receiver'), ('m5x60_foot_1', 'receiver'), ('nut_m5_stop_0', 'm5x60_foot_0'), ('nut_m5_stop_1', 'm5x60_foot_1'), ('m4x22_plate_0', 'receiver'), ('m4x22_plate_1', 'receiver')}


def inter_module(parts):
    """overlap volumes between the new parts (designed contacts listed)"""
    rows = []
    for a, b in itertools.combinations(parts, 2):
        if M.bbox_gap(a['shape'], b['shape']) > 0.01:
            continue
        v = L.common_vol(a['shape'], b['shape'])
        if v > 0.05:
            key = (a['name'], b['name']); key2 = (b['name'], a['name'])
            rows.append(dict(a=a['name'], b=b['name'], overlap_mm3=float(v), designed=bool(key in DESIGNED_CONTACT or key2 in DESIGNED_CONTACT)))
    return rows


def pressed_left(newm, size):
    """left tool pressed on boxes 1..5 (compressed TCP on the spine), neighbours 15 mm proud: min distance of every new part to the target + neighbour blocks (pad frame P)"""
    import importlib.util
    saved = sys.modules.pop('params', None)
    cdir = os.path.join(P.TOOLING, 'common')
    sys.path.insert(0, cdir)
    try:
        spec = importlib.util.spec_from_file_location('bag_common_handoff', os.path.join(cdir, 'handoff.py'))
        H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
    finally:
        sys.path.remove(cdir); sys.modules.pop('params', None)
        if saved is not None:
            sys.modules['params'] = saved
    out = {}
    C = P.C
    for bid, b in C.BOXES.items():
        Tw = H.suction_link6_pose(bid, pulled=False); Ti = np.linalg.inv(Tw)
        boxes = []
        for nm, Pw in [('target', H.box_pose(bid, pulled=False))] + [('nb%d' % k, p) for k, p in enumerate(H.neighbour_poses(bid, protrusion=C.NEIGHBOUR_PROTRUSION))]:
            Tt = Ti @ Pw
            bm = trimesh.creation.box(extents=[b['t'], b['l'], b['h']]); bm.apply_transform(Tt); boxes.append((nm, bm))
        row = {}
        for n, m in newm.items():
            mP = m.copy(); mP.apply_transform(V7.T_LB if False else P.V7.T_LB)
            pts = M.surf_pts(mP, 1500, seed=11)
            d = min(float(np.abs(trimesh.proximity.closest_point(bm, pts)[1]).min()) for _, bm in boxes)
            row[n] = round(d, 2)
        out[str(bid)] = dict(box=b['name'], per_part_min_distance_mm=row, min_overall_mm=min(row.values()))
    return dict(per_box=out, min_overall_mm=min(v['min_overall_mm'] for v in out.values()), method='common/handoff.py suction_link6_pose(pulled=False), neighbours 15 mm proud; surface-sample to box-mesh distance')


def run_candidate(name, size=None):
    t0 = time.time()
    size_arg = size
    cand = CA.build(name, size)
    arm = cand['arm']; parts = cand['parts']; T = cand['T_LC']; size = cand['size']
    newm = {d['name']: to_mesh(d['shape'], tol=0.1, ang=0.2) for d in parts}
    res = dict(name=name, arm=arm, size=size, T_LC=T.tolist(), notes=cand['notes'])
    lip, ax, c = M.cup_frame_axes(T, size)
    res['cup_axis_link6'] = ax.round(5).tolist(); res['lip_centre_link6'] = lip.round(3).tolist()
    # ---- interference + distances (exact OCC)
    printed_or_hw = [d for d in parts if d['name'] != 'v8_pad_left'] if arm == 'left' else parts
    if arm == 'left':
        tool = CX.left_shapes(); tmesh = CX.left_meshes()
        states = {'v7': tool}
    else:
        rep = RIGHT_REPLACED[name]
        states = {}
        for st in ('open', 'closed16'):
            states[st] = {n: s for n, s in CX.right_shapes(st).items() if n not in rep}
    print(name, 'start at', round(time.time() - t0), 's', flush=True)
    res['interference_module_internal'] = inter_module(parts)
    allpairs = {}
    for st, tool in states.items():
        rows = M.pair_table(parts, tool, near=12.0)
        allpairs[st] = rows
    flat = [r for rows in allpairs.values() for r in rows]
    res['pairs_with_overlap'] = [dict(r, state=st) for st, rows in allpairs.items() for r in rows if r['overlap_mm3'] > 0.05]
    res['min_distance_to_tool_mm'] = {st: min([r['distance_mm'] for r in rows if r['overlap_mm3'] < 0.05] or [None]) for st, rows in allpairs.items()}
    nearest = {}
    for st, rows in allpairs.items():
        for r in rows:
            if r['overlap_mm3'] < 0.05:
                k = r['new']
                if k not in nearest or r['distance_mm'] < nearest[k][0]:
                    nearest[k] = (r['distance_mm'], r['tool'], st)
    res['nearest_tool_part_per_new_part'] = {k: dict(mm=round(v[0], 2), tool=v[1], state=v[2]) for k, v in nearest.items()}
    print(name, 'pair tables done at', round(time.time() - t0), 's', flush=True)
    # ---- geometry gates
    ko_names = [d['name'] for d in parts if d['name'] != 'v8_pad_left']
    cup_free_meshes = {}
    if arm == 'left':
        newm_mod = {k: v for k, v in newm.items()}
        res['keepout'] = M.keepout_left({k: v for k, v in newm.items()})
        res['camera'] = M.camera_occlusion(newm)
        res['scanner'] = M.scanner_occlusion(newm)
        res['flange_screw_access'] = M.flange_screw_access([d for d in parts if d['name'] != 'v8_pad_left'])
        res['pressed_pose'] = pressed_left(newm, size)
        static_for_cone = {k: v for k, v in CX.left_meshes().items()}
    else:
        zmax = {k: float(m.vertices[:, 2].max()) for k, m in newm.items()}
        zlip = float(lip[2])
        res['box_takeover'] = dict(max_z_new_parts_mm=round(max(zmax.values()), 2), fingertip_z=GP_TIP_Z, behind_fingertips_by_mm=round(GP_TIP_Z - max(zmax.values()), 1), required_mm=20.0,
                                   stop_face_z=P.GP.Z_STOP, behind_stop_face_mm=round(P.GP.Z_STOP - max(zmax.values()), 1), cup_axis_angle_to_tool_z_deg=round(math.degrees(math.acos(ax[2])), 1),
                                   cup_points_sideways=bool(abs(ax[2]) < 0.2), pass_=bool(GP_TIP_Z - max(zmax.values()) >= 20.0 or abs(ax[2]) < 0.2))
        # gripped carton block (x +-8..+-8 thickness, y +-300, z >= 167.5): distance
        blk = trimesh.creation.box(extents=[2 * 8.0 + 2 * 3, 700.0, 300.0]); blk.apply_translation([0, 0, P.GP.Z_STOP + 150.0])
        dd = min(float(np.abs(trimesh.proximity.closest_point(blk, M.surf_pts(m, 1000, seed=2))[1]).min()) for m in newm.values())
        res['box_takeover']['min_distance_to_gripped_carton_block_mm'] = round(dd, 2)
        res['finger_stop_sweep'] = {st: {k: v for k, v in sorted(((r['new'] + '~' + r['tool'], round(r['distance_mm'], 1)) for r in rows if r['tool'] in ('finger_left', 'finger_right', 'pad_left', 'pad_right', 'top_stop', 'smc_jaw_left', 'smc_jaw_right')), key=lambda kv: kv[1])[:6]}
                                     for st, rows in allpairs.items()}
        res['flange_screw_access'] = dict(note='right tool: the 6 M3 flange screws are installed before the gripper is mounted (README of gripper_tool); not reachable afterwards in either variant')
        stat = {k: v for k, v in CX.right_meshes('open').items() if k not in RIGHT_REPLACED[name]}
        static_for_cone = stat
    print(name, 'gates done at', round(time.time() - t0), 's', flush=True)
    # ---- wrist
    res['wrist'] = M.wrist_clearance(newm)
    print(name, 'wrist done at', round(time.time() - t0), 's', flush=True)
    # ---- free cone / tilted bag plane (others = tool + every module part except the cup)
    others = dict(static_for_cone)
    for k, v in newm.items():
        if k != 'bag_cup':
            others[k] = v
    res['free_cone'] = M.free_cone(others, T, size)
    print(name, 'free cone done at', round(time.time() - t0), 's', flush=True)
    # ---- swap access
    mod_C = {n: (k, m) for n, (k, m) in PL.module_meshes(size, cand['outlet']).items()}
    static_all = dict(static_for_cone)
    for k, v in newm.items():
        if k not in ('bag_cup', 'cup_cartridge', 'thumb_screw_m4', 'dowel_0', 'dowel_1', 'o_ring', 'insert_g18_cartridge', 'retaining_clip'):
            static_all[k] = v
    res['swap_access'] = M.swap_access(None, static_all, T, mod_C, size)
    print(name, 'swap done at', round(time.time() - t0), 's', flush=True)
    # ---- mass / CoG
    mass_parts = [dict(d, mass=(d.get('mass') if d.get('mass') is not None else None)) for d in parts]
    mm = M.module_mass(mass_parts, newm)
    res['mass'] = dict(total_kg=mm['mass'], com_link6_mm=mm['com'].tolist(), bodies={k: round(v[0] * 1000, 2) for k, v in mm['bodies'].items()})
    if arm == 'left':
        base = json.load(open(os.path.join(P.V7DIR, 'data', 'mass.json')))
        bm = dict(mass=base['mass_kg'], com=np.array(base['com_mm']), inertia=np.array(base['inertia_kg_mm2']))
        # v7 mass.json is link6, new parts link6; v8 delta mass is in the 'v8_pad_left' part
    else:
        base = json.load(open(os.path.join(P.GRDIR, 'data', 'mass.json')))['total_closed']
        bm = dict(mass=base['mass_kg'], com=np.array(base['com_link6_mm']), inertia=np.array(base['inertia_about_com_kgmm2']))
    comb = M.combine(bm, dict(mass=mm['mass'], com=mm['com'], inertia=mm['inertia']))
    rep_g = {'m5x55_stop_0': 11.2, 'm5x55_stop_1': 11.2, 'nut_m5_stop_0': 1.8, 'nut_m5_stop_1': 1.8}
    rep_kg = sum(rep_g.get(n, 0.0) for n in cand['replaced']) / 1000.0
    res['mass']['replaced_hardware_kg'] = rep_kg
    comb['mass'] -= rep_kg                              # net of the stock hardware that the module replaces (CoG shift < 0.2 mm, ignored)
    res['mass']['tool_alone_kg'] = bm['mass']; res['mass']['tool_alone_com_mm'] = bm['com'].tolist()
    res['mass']['combined_kg'] = comb['mass']; res['mass']['combined_com_mm'] = comb['com'].tolist()
    res['mass']['combined_com_off_axis_mm'] = float(math.hypot(comb['com'][0], comb['com'][1])); res['mass']['tool_alone_com_off_axis_mm'] = float(math.hypot(bm['com'][0], bm['com'][1]))
    res['mass']['joint6_moment_Nm_combined'] = float(comb['mass'] * 9.81 * math.hypot(comb['com'][0], comb['com'][1]) / 1000.0)
    res['mass']['combined_inertia_kg_mm2'] = comb['inertia'].tolist()
    # ---- TCP frames
    Ttcp, Tcomp = PL.tcp_frames(T, size)
    xyz, rpy = PL.rpy_xyz(Ttcp); xyzc, rpyc = PL.rpy_xyz(Tcomp)
    res['tcp'] = dict(xyz_mm=[round(v, 3) for v in xyz], rpy_rad=[round(v, 6) for v in rpy], rpy_deg=[round(math.degrees(v), 3) for v in rpy], compressed_xyz_mm=[round(v, 3) for v in xyzc])
    res['seconds'] = round(time.time() - t0)
    fn = 'cand_%s.json' % name if size_arg is None else 'cand_%s_%s.json' % (name, size_arg)
    json.dump(res, open(os.path.join(DATA, fn), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(name, 'done in', res['seconds'], 's', flush=True)
    return res


def strength(chosen):
    """first-order strength, seal and vacuum numbers for the chosen placements (B30)"""
    size = 'B30-2.37'
    R = {}
    mods = {n: m for n, (k, m) in PL.module_meshes(size, -1).items()}
    cart = mods['cup_cartridge']
    secs = {}
    for x0 in (-4.0, 0.0, 10.0, 17.0):
        sp = AN.section_props_C(cart, x0)
        if sp:
            b = AN.bending_at(sp, size)
            secs['x_C=%g' % x0] = dict(sp, **b)
    R['cartridge_sections'] = secs
    R['cartridge_min_sf'] = min(v['sf'] for v in secs.values()); R['cartridge_min_sf_kt2'] = min(v['sf_kt2'] for v in secs.values())
    R['seal_and_clamp'] = AN.seal_and_clamp(size)
    # section through the captive screw (x_C = -13: hole d4.6 + clip pocket d9.2 x 1.6 under a 4.4 mm skin): it lies BEHIND the dowel row, so the lip load does not bend it (the dowels at x_C = 10 carry the load, the cantilever model above would
    # over-state it); the loads there are the screw preload at the top of the window and the rocking tension from the lip load
    sp13 = AN.section_props_C(cart, -13.0)
    scl = R['seal_and_clamp']
    f13 = scl['preload_window_N'][1] + scl['screw_extra_tension_from_load_N']
    R['screw_section'] = dict(area_mm2=sp13['area_mm2'], load_N=f13, stress_mpa=f13 / sp13['area_mm2'], sf=P.SIGMA_ALLOW / (f13 / sp13['area_mm2']),
                              note='x_C = -13 section (hole + clip pocket), tension = top-of-window preload + load-moment tension; the cartridge skin above the E-clip pocket is 4.4 mm thick')
    R['dowels'] = AN.dowels(size)
    R['cup_insert'] = AN.insert_cup(size)
    R['thumb_head'] = {'at_hand_tight': AN.thumb_head_bearing(R['seal_and_clamp']['hand_tight_preload_N']), 'at_max_window': AN.thumb_head_bearing(R['seal_and_clamp']['preload_window_N'][1])}
    # receiver sections + attach bolts per candidate
    att = {}
    for nm in ('L1', 'L1t', 'R1', 'R1m', 'R2'):
        cand = CA.build(nm, size)
        T = cand['T_LC']; Ti = np.linalg.inv(T)
        rec = [d for d in cand['parts'] if d['name'] == 'receiver'][0]
        recC = to_mesh(L.move(rec['shape'], Ti), tol=0.1, ang=0.2)
        sp = AN.section_props_C(recC, -19.0)
        rs = None
        if sp:
            rs = dict(sp, **AN.bending_at(sp, size))
        if nm.startswith('L1'):
            geom = dict(normal=CA.N_W, pivot_point=CA.wall_pt(CA.ZP_PAD[0], 0.0, CA.PAD_T), pivot_axis=[0, 1.0, 0], lever_arms=list(CA.SCREW_U))
            kind = 'M4x10 into 2 heat-set inserts (M4 x 5.7) of the v8 pad on the stem wall'; cap = P.M4_INSERT_PULLOUT_PER_MM * 5.7
        elif nm in ('R1', 'R1m'):
            sg = 1.0 if nm == 'R1' else -1.0
            geom = dict(normal=[0, sg, 0], pivot_point=[0, sg * P.GP.SIDE_Y[1], CA.BOLT_Z - 25.0], pivot_axis=[1.0, 0, 0], lever_arms=[25.0, 25.0])
            kind = 'M5x60 through the body (existing d5.2 holes) + nyloc nut' + (' (bolts turned round, nuts moved to +y)' if nm == 'R1m' else ''); cap = 6000.0
        else:
            geom = dict(normal=[0, 0, 1.0], pivot_point=[0, 31.0, P.GP.Z_R], pivot_axis=[1.0, 0, 0], lever_arms=[5.5, 5.5])
            kind = 'M4x22 into the 2 existing M4 heat-set inserts (4 mm) of the flange disc'; cap = P.M4_INSERT_PULLOUT_PER_MM * 4.0
        ab = AN.attach_bolts(kind, T, size, geom)
        ab['capacity_N'] = cap; ab['sf'] = cap / max(ab['worst_bolt_tension_N'], 1e-9)
        att[nm] = dict(attach=ab, receiver_root_section=rs)
    R['attach'] = att
    # vacuum: one cup channel on the candidate pumps (shape of the KNF curve, ASSUMED) with two trunk diameters
    pumps = {'6 L/min / 75 %': (6.0, 75.0), '12 L/min / 75 % (Schmalz ECBPi 12 class)': (12.0, 75.0), '16 L/min / 80 % (Thomas 1520VDP class)': (16.0, 80.0), '34 L/min / 90 % (KNF N 838 class, dropped)': (34.0, 90.0)}
    vac = {}
    for pn, (q0, vm) in pumps.items():
        for lk in (0.5, 1.0, 2.0):
            vac['%s | leak %.1f L/min per cup' % (pn, lk)] = {'trunk_phi6x4_2m': AN.cup_channel(q0, vm, lk, size, 2000.0, 4.0), 'trunk_phi4x2.5_2m': AN.cup_channel(q0, vm, lk, size, 2000.0, 2.5),
                                                                'two_cups_at_once_phi6x4_2m': AN.cup_channel(q0, vm, lk, size, 2000.0, 4.0, n_cups=2)}
    R['vacuum'] = vac
    return R


def exports_check():
    """STEP re-import (volume error), STL watertight / volume, per arm"""
    import glob
    out = {'step': {}, 'stl': {}}
    for arm in ('left', 'right', 'common'):
        for f in sorted(glob.glob(os.path.join(HERE, 'step', arm, '*.step'))):
            try:
                s = cq.importers.importStep(f).val()
                out['step'][arm + '/' + os.path.basename(f)] = dict(valid=bool(s.isValid()), volume_mm3=round(float(s.Volume()), 2), solids=len(s.Solids()))
            except Exception as e:
                out['step'][arm + '/' + os.path.basename(f)] = dict(error=str(e))
    for f in sorted(glob.glob(os.path.join(HERE, 'stl', '*.stl'))):
        m = trimesh.load(f, force='mesh')
        out['stl'][os.path.basename(f)] = dict(watertight=bool(m.is_watertight), winding_consistent=bool(m.is_winding_consistent), volume_cm3=round(float(m.volume / 1000), 3), n_faces=int(len(m.faces)), bbox_mm=m.bounds.round(2).tolist())
    # compare STL volume with the CAD solid for the 4 printed parts of the chosen placements
    for arm, nm in (('left', 'L1'), ('right', 'R1m')):
        cand = CA.build(nm)
        for d in cand['parts']:
            if d['kind'] in ('printed', 'printed_delta'):
                fn = {'receiver': 'receiver_%s' % arm}.get(d['name'], d['name']) + '.stl'
                if fn in out['stl']:
                    out['stl'][fn]['cad_volume_cm3'] = round(d['shape'].Volume() / 1000, 3)
                    out['stl'][fn]['volume_error_pct'] = round(100 * (out['stl'][fn]['volume_cm3'] - out['stl'][fn]['cad_volume_cm3']) / out['stl'][fn]['cad_volume_cm3'], 3)
    return out


def collect():
    out = {}
    cands = {}
    for f in sorted(os.listdir(DATA)):
        if f.startswith('cand_') and f.endswith('.json'):
            r = json.load(open(os.path.join(DATA, f)))
            key = r['name'] if r['size'] == 'B30-2.37' else '%s@%s' % (r['name'], r['size'])
            cands[key] = r
    out['candidates'] = cands
    rows = {}
    for k, r in cands.items():
        w = r['wrist']; fc = r['free_cone']
        row = dict(arm=r['arm'], size=r['size'], overlaps_with_tool=len(r['pairs_with_overlap']), min_distance_to_tool_mm=r['min_distance_to_tool_mm'], wrist_min_mm=round(w['overall_min_mm'], 1),
                   wrist_allowed_q5_deg_all_q6=w['allowed_q5_for_all_q6_deg'], wrist_pass=w['pass_'], cone_pass=fc['pass_cone'], tilt30_clearance_mm=fc['clearance_at_30deg_mm'], max_clear_tilt_deg=fc['max_clear_tilt_deg'],
                   swap_access_pass=r['swap_access']['pass_'], mass_added_g=round(1000 * r['mass']['total_kg'], 1), combined_com_off_axis_mm=round(r['mass']['combined_com_off_axis_mm'], 1),
                   tool_com_off_axis_mm=round(r['mass']['tool_alone_com_off_axis_mm'], 1), joint6_moment_Nm=round(r['mass']['joint6_moment_Nm_combined'], 3), tcp=r['tcp'])
        if r['arm'] == 'left':
            row.update(keepout_margin_mm=r['keepout']['margin_mm'], keepout_pass=r['keepout']['pass_'], camera_blocked_pct_added=round(r['camera']['blocked_pct_with_module'] - r['camera']['blocked_pct_tool_only'], 4),
                       scanner_pass=r['scanner']['pass_'], pressed_min_mm=r['pressed_pose']['min_overall_mm'],
                       flange_screws_blocked=[k2 for k2, v in r['flange_screw_access'].items() if v['blocked_by']])
        else:
            row.update(box_takeover=r['box_takeover']['pass_'], behind_fingertips_mm=r['box_takeover']['behind_fingertips_by_mm'])
        rows[k] = row
    out['summary'] = rows
    out['strength'] = strength(None)
    out['exports'] = exports_check()
    json.dump(out, open(os.path.join(DATA, 'verify.json'), 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print('verify.json written;', len(cands), 'candidate files')


def static_for(arm, name, cand):
    if arm == 'left':
        return {k: v for k, v in CX.left_meshes().items()}
    return {k: v for k, v in CX.right_meshes('open').items() if k not in RIGHT_REPLACED[name]}


def patch_access(name, size=None):
    """recompute swap access (+ the attach-screw driver access) for an existing cand_<name>.json"""
    fn = os.path.join(DATA, 'cand_%s.json' % name if size is None else 'cand_%s_%s.json' % (name, size))
    res = json.load(open(fn))
    cand = CA.build(name, size)
    T = cand['T_LC']; size = cand['size']
    newm = {d['name']: to_mesh(d['shape'], tol=0.1, ang=0.2) for d in cand['parts']}
    static_all = static_for(cand['arm'], name, cand)
    for k, v in newm.items():
        if k not in ('bag_cup', 'cup_cartridge', 'thumb_screw_m4', 'dowel_0', 'dowel_1', 'o_ring', 'insert_g18_cartridge', 'retaining_clip'):
            static_all[k] = v
    mod_C = {n: (k, m) for n, (k, m) in PL.module_meshes(size, cand['outlet']).items()}
    res['swap_access'] = M.swap_access(None, static_all, T, mod_C, size)
    tools = CX.left_shapes() if cand['arm'] == 'left' else {k: v for k, v in CX.right_shapes('open').items() if k not in RIGHT_REPLACED[name]}
    if cand['screws']:
        res['attach_screw_access'] = M.attach_screw_access(cand, tools)
    json.dump(res, open(fn, 'w'), indent=1)
    print('patched', name, size, flush=True)


GP_TIP_Z = 226.9

if __name__ == '__main__':
    if len(sys.argv) >= 3 and sys.argv[1] == 'cand':
        for n in sys.argv[2:]:
            run_candidate(n)
    elif len(sys.argv) >= 4 and sys.argv[1] == 'size':
        run_candidate(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 3 and sys.argv[1] == 'patch':
        for n in sys.argv[2:]:
            patch_access(n)
    elif len(sys.argv) >= 2 and sys.argv[1] == 'collect':
        collect()
