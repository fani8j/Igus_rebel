"""Shaded PNG renders (matplotlib painter's algorithm, as v7).   python render.py [name ...]   -> renders/*.png
assembly_left_{iso,side}, assembly_right_{iso,side}, cartridge_exploded, section_seal (through the O-ring face seal), left_pressed_on_box4 (left tool pressed on the shelf carton, cup clear),
bag_pose (both cups on a flat bag film), candidates_left / candidates_right (all evaluated placements, top view)."""
import os, sys, math, importlib.util
import numpy as np, trimesh, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import params as P
import parts as pa
import candidates as CA
import context as CX
import place as PL
from parts import L
from meshlib_local import to_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'renders')
os.makedirs(OUT, exist_ok=True)
V7 = P.V7
COLS = {'tool': (0.74, 0.75, 0.79), 'arm': (0.55, 0.57, 0.62), 'bag_cup': (0.12, 0.35, 0.9), 'cup_cartridge': (0.15, 0.78, 0.4), 'receiver': (0.95, 0.55, 0.1), 'v8_pad_left': (0.9, 0.25, 0.1),
        'hw': (0.35, 0.37, 0.42), 'o_ring': (0.05, 0.05, 0.05), 'box': (0.85, 0.78, 0.6), 'box_target': (0.75, 0.6, 0.35), 'bag': (0.75, 0.9, 0.95), 'tube_stub': (0.2, 0.5, 0.9), 'camera': (0.15, 0.65, 0.3),
        'finger': (0.15, 0.55, 0.85), 'stop': (0.85, 0.2, 0.2), 'pad': (0.08, 0.08, 0.08)}


def view_matrix(el, az):
    el, az = np.radians(el), np.radians(az)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    up = np.array([0, 0, 1.0]) if abs(d[2]) < 0.99 else np.array([0, 1.0, 0])
    r = np.cross(up, d); r /= np.linalg.norm(r)
    return r, np.cross(d, r), d


def draw(items, fn, el=25, az=-60, title='', lim=None, size=(9.0, 9.0), dpi=120, up=None, alpha=None):
    """items: list of (name, colour, trimesh)"""
    r, u, d = view_matrix(el, az)
    if up is not None:
        u = np.asarray(up, float) - d * np.dot(up, d); u /= np.linalg.norm(u); r = np.cross(u, d)
    light = np.array([0.4, -0.3, 0.9]); light /= np.linalg.norm(light)
    polys, cols, depth = [], [], []
    for name, col, m in items:
        tri = m.vertices[m.faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); ln = np.linalg.norm(n, axis=1); ln[ln == 0] = 1; n = n / ln[:, None]
        vis = (n @ d) > -0.15
        sh = 0.45 + 0.55 * np.abs(n @ (0.5 * light + 0.5 * d))
        xy = np.stack([tri @ r, tri @ u], axis=-1); z = (tri @ d).mean(axis=1)
        base = np.array(col)
        for i in np.where(vis)[0]:
            polys.append(xy[i]); cols.append(np.clip(base * sh[i], 0, 1)); depth.append(z[i])
    order = np.argsort(depth)
    fig, ax = plt.subplots(figsize=size)
    ax.add_collection(PolyCollection([polys[i] for i in order], facecolors=[cols[i] for i in order], edgecolors='none', linewidths=0))
    allv = np.vstack([m.vertices for _, _, m in items]); p = np.stack([allv @ r, allv @ u], axis=1)
    lo, hi = (p.min(0) - 8, p.max(0) + 8) if lim is None else (np.array(lim[0]), np.array(lim[1]))
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title, fontsize=10)
    fig.savefig(fn, dpi=dpi, bbox_inches='tight', pad_inches=0.05); plt.close(fig)
    shrink(fn)


def shrink(fn, max_kb=420):
    from PIL import Image
    im = Image.open(fn).convert('RGB')
    for colors in (256, 128, 64):
        im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT).save(fn, optimize=True)
        if os.path.getsize(fn) <= max_kb * 1024:
            return


def tool_items(arm, replaced=()):
    out = []
    if arm == 'left':
        for n, m in CX.left_meshes().items():
            col = COLS['camera'] if n == 'camera_gemini305' else COLS['tool']
            out.append(('v7_' + n, col, m))
    else:
        for n, m in CX.right_meshes('open').items():
            if n in replaced:
                continue
            col = COLS['finger'] if n.startswith(('finger', 'smc_jaw')) else COLS['stop'] if n == 'top_stop' else COLS['pad'] if n.startswith('pad_') else COLS['tool']
            out.append(('gr_' + n, col, m))
    return out


def new_items(cand, skip=()):
    out = []
    for d in cand['parts']:
        if d['name'] in skip:
            continue
        col = COLS.get(d['name'], COLS['hw'])
        out.append((d['name'], col, to_mesh(d['shape'], tol=0.12, ang=0.25)))
    return out


def arm_items(q5=0.0, q6=0.0):
    return [(n, COLS['arm'], m) for n, k, m in CX.arm_meshes(q5, q6)]


def lim_of(items, el, az, pad=8):
    r, u, d = view_matrix(el, az)
    p = np.vstack([np.stack([m.vertices @ r, m.vertices @ u], 1) for _, _, m in items])
    return (p.min(0) - pad, p.max(0) + pad)


# ------------------------------------------------------------------------------------------------ assemblies
RIGHT_REP = {'R1': ['hw_06', 'hw_08'], 'R1m': ['hw_06', 'hw_07', 'hw_08', 'hw_09']}      # stock stop bolts (+ nuts for R1m, which are part of the module parts again)


def assemblies():
    for arm, nm in (('left', 'L1'), ('right', 'R1m')):
        cand = CA.build(nm)
        rep = RIGHT_REP[nm] if arm == 'right' else ()
        base = tool_items(arm, rep) + new_items(cand)
        items = base + arm_items()
        views = {'iso': (28, 235), 'side': (0, 270)} if arm == 'left' else {'iso': (25, 130), 'side': (0, 90)}
        for v in ('iso', 'side'):
            el, az = views[v]
            lim = lim_of(base, el, az, pad=25)
            draw(items, os.path.join(OUT, 'assembly_%s_%s.png' % (arm, v)), el, az, '%s arm: %s + bag cup module (%s), link6 frame, ReBeL wrist grey' % (arm, 'suction_tool_v7 (+ v8 pad)' if arm == 'left' else 'gripper_tool (open 56 mm)', nm), lim, size=(9.0, 7.0))
            print('assembly', arm, v, flush=True)


# ------------------------------------------------------------------------------------------------ cartridge exploded + seal section (frame C)
def exploded():
    mods = pa.build_module(None, -1)
    off = {'bag_cup': np.array([32.0, 0, 6.0]), 'insert_g18_cartridge': np.array([12.0, 0, 18.0]), 'cup_cartridge': np.array([0, 0, 38.0]), 'thumb_screw_m4': np.array([-4.0, 0, 52.0]), 'retaining_clip': np.array([-4.0, 0, 26.0]),
           'o_ring': np.array([0, 0, 16.0]), 'dowel_0': np.array([0, 0, 0.0]), 'dowel_1': np.array([0, 0, 0.0]), 'receiver_core': np.array([0, 0, -14.0]),
           'insert_g18_receiver': np.array([0, 18.0, -14.0]), 'pushin_fitting': np.array([0, 30.0, -14.0]), 'tube_stub': np.array([0, 40.0, -14.0])}
    items = []
    for d in mods:
        m = to_mesh(d['shape'], tol=0.08, ang=0.2); m.apply_translation(off.get(d['name'], np.zeros(3)))
        items.append((d['name'], COLS.get(d['name'], COLS['hw']), m))
    items[[i for i, x in enumerate(items) if x[0] == 'receiver_core'][0]] = ('receiver', COLS['receiver'], items[[i for i, x in enumerate(items) if x[0] == 'receiver_core'][0]][2])
    el, az = 24, -40
    draw(items, os.path.join(OUT, 'cartridge_exploded.png'), el, az, 'bag cup module exploded (cartridge frame C: cup axis +x, seat normal +z): cup, cartridge (O-ring, 2 dowels, captive thumb screw + E-clip), receiver seat + push-in fitting', lim_of(items, el, az))


def section_seal():
    from shapely.geometry import Polygon
    from matplotlib.patches import Polygon as MPoly
    mods = pa.build_module(None, -1)
    meshes = {d['name']: to_mesh(d['shape'], tol=0.05, ang=0.15) for d in mods}
    fig, axs = plt.subplots(1, 2, figsize=(17, 8))
    col = {'cup_cartridge': COLS['cup_cartridge'], 'receiver_core': COLS['receiver'], 'bag_cup': COLS['bag_cup'], 'o_ring': (0.05, 0.05, 0.05), 'insert_g18_cartridge': (0.8, 0.7, 0.2),
           'insert_g18_receiver': (0.8, 0.7, 0.2), 'dowel_0': (0.5, 0.5, 0.55), 'dowel_1': (0.5, 0.5, 0.55), 'thumb_screw_m4': (0.5, 0.5, 0.55), 'retaining_clip': (0.9, 0.2, 0.2), 'pushin_fitting': (0.45, 0.45, 0.5), 'tube_stub': (0.2, 0.5, 0.9)}
    # left: plane y = 0 (x-z through the seal axis, cup axis, channel); right: plane x = 0 (y-z through the seal and the outlet boss)
    for ax, (o, nrm, ia, ib, ttl) in zip(axs, (([0, 0, 0], [0, 1, 0], 0, 2, 'section y_C = 0 (through the seal axis, the cup axis and the L-channel)'),
                                                ([0, 0, 0], [1, 0, 0], 1, 2, 'section x_C = 0 (through the seal and the receiver outlet / push-in fitting)'))):
        for n, m in meshes.items():
            s = m.section(plane_origin=o, plane_normal=nrm)
            if s is None:
                continue
            pts = s.vertices
            polys = []
            for e in s.entities:
                q = pts[e.points][:, [ia, ib]]
                if len(q) >= 3:
                    polys.append(Polygon(q).buffer(0))
            polys.sort(key=lambda g: -g.area)
            shape = None
            for g in polys:
                if shape is None: shape = g
                elif shape.contains(g.representative_point()): shape = shape.difference(g)
                else: shape = shape.union(g)
            if shape is None:
                continue
            for g in (list(shape.geoms) if hasattr(shape, 'geoms') else [shape]):
                ax.add_patch(MPoly(np.array(g.exterior.coords), closed=True, facecolor=col.get(n, (0.6, 0.6, 0.6)), edgecolor='k', lw=0.6))
                for ring in g.interiors:
                    ax.add_patch(MPoly(np.array(ring.coords), closed=True, facecolor='white', edgecolor='k', lw=0.6))
        ax.set_aspect('equal'); ax.autoscale_view(); ax.set_title(ttl, fontsize=10); ax.grid(True, alpha=0.3)
        ax.set_xlim(-30, 60) if ia == 0 else ax.set_xlim(-60, 30); ax.set_ylim(-20, 32)
    fig.savefig(os.path.join(OUT, 'section_seal.png'), dpi=90, bbox_inches='tight'); plt.close(fig)
    shrink(os.path.join(OUT, 'section_seal.png'))


# ------------------------------------------------------------------------------------------------ left tool pressed on the shelf carton
def load_handoff():
    saved = sys.modules.pop('params', None)
    cdir = os.path.join(P.TOOLING, 'common'); sys.path.insert(0, cdir)
    try:
        spec = importlib.util.spec_from_file_location('bag_common_handoff2', os.path.join(cdir, 'handoff.py'))
        H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
    finally:
        sys.path.remove(cdir); sys.modules.pop('params', None)
        if saved is not None:
            sys.modules['params'] = saved
    return H


def pressed(bid=4):
    H = load_handoff(); C = P.C
    b = C.BOXES[bid]
    cand = CA.build('L1')
    items = tool_items('left') + new_items(cand)
    # to the PAD frame P (v7 verification frame) then to the world by the handoff pose
    Tw = H.suction_link6_pose(bid, pulled=False)
    TL_W = Tw @ V7.T_LB          # link6 -> world
    out = []
    for n, c, m in items:
        mm = m.copy(); mm.apply_transform(TL_W); out.append((n, c, mm))
    boxes = []
    for nm, Pw in [('box_target', H.box_pose(bid, pulled=False))] + [('box', p) for p in H.neighbour_poses(bid, protrusion=C.NEIGHBOUR_PROTRUSION)]:
        bm = trimesh.creation.box(extents=[b['t'], b['l'], b['h']]); bm.apply_transform(Pw); boxes.append((nm, COLS['box_target'] if nm == 'box_target' else COLS['box'], bm))
    # shelf boards (cabinet geometry, world cabinet frame is not the handoff frame: draw a floor board and a ceiling board 'clear height' above the carton top for scale)
    ceil = trimesh.creation.box(extents=[600.0, 500.0, 18.0]); ceil.apply_translation([0, 200.0, b['h'] + 20.0 + 9.0])
    floor = trimesh.creation.box(extents=[600.0, 500.0, 18.0]); floor.apply_translation([0, 200.0, -9.0])
    items_w = out + boxes
    for (el, az, nm) in ((20, 205, 'iso'), (0, 0, 'side'), (90, 0, 'top')):
        draw(items_w, os.path.join(OUT, 'left_pressed_on_box%d_%s.png' % (bid, nm)), el, az, 'left tool pressed on box %d (compressed TCP on the spine, neighbours 15 mm proud): bag cup module (blue / green / orange) is >= 27 mm clear of every box' % bid,
             lim_of(out, el, az, pad=45), up=[0, 0, 1.0], size=(10, 8))
        print('pressed', nm, flush=True)


# ------------------------------------------------------------------------------------------------ bag pose
def bag_pose():
    """both cups touch one flat bag film: cup axis -Z_world, left lip at x = -85, right lip at x = +85 (170 mm apart), tools shown with the ReBeL wrist"""
    out = []
    for arm, nm, sx, xdir in (('left', 'L1', -150.0, np.array([1.0, 0, 0])), ('right', 'R1m', 150.0, np.array([-1.0, 0, 0]))):
        cand = CA.build(nm)
        Ttcp, _ = PL.tcp_frames(cand['T_LC'])
        zt = np.array([0, 0, -1.0]); xt = xdir - (xdir @ zt) * zt; xt /= np.linalg.norm(xt); yt = np.cross(zt, xt)
        Tw_tcp = np.eye(4); Tw_tcp[:3, 0] = xt; Tw_tcp[:3, 1] = yt; Tw_tcp[:3, 2] = zt; Tw_tcp[:3, 3] = [sx, 0, 0]
        TW_L = Tw_tcp @ np.linalg.inv(Ttcp)
        rep = RIGHT_REP[nm] if arm == 'right' else ()
        for n, c, m in tool_items(arm, rep) + new_items(cand) + arm_items():
            mm = m.copy(); mm.apply_transform(TW_L); out.append(('%s_%s' % (arm, n), c, mm))
    bag = trimesh.creation.box(extents=[420.0, 260.0, 0.6]); bag.apply_translation([0, 0, -0.3])
    out.append(('bag', COLS['bag'], bag))
    for el, az, nm in ((22, 200, 'iso'), (0, 180, 'front')):
        draw(out, os.path.join(OUT, 'bag_pose_%s.png' % nm), el, az, 'bag pose: both bag cups on one flat film, lips 300 mm apart (left tool v7 + cup, right gripper + cup); tools shown at the pose, ReBeL wrist grey', lim_of(out, el, az), up=[0, 0, 1.0])
        print('bag pose', nm, flush=True)


# ------------------------------------------------------------------------------------------------ candidates overview
def candidates_overview():
    for arm, names, rep in (('left', CA.LEFT_NAMES, ()), ('right', CA.RIGHT_NAMES, None)):
        items_base = tool_items(arm, ['hw_06', 'hw_07', 'hw_08', 'hw_09', 'hw_15', 'hw_17'] if arm == 'right' else ())
        cols = [(0.12, 0.35, 0.9), (0.9, 0.2, 0.2), (0.2, 0.7, 0.2), (0.7, 0.2, 0.8)]
        items = list(items_base)
        for k, nm in enumerate(names):
            try:
                cand = CA.build(nm)
            except Exception as e:
                print('skip', nm, e); continue
            for d in cand['parts']:
                if d['name'] in ('bag_cup', 'cup_cartridge', 'receiver'):
                    items.append((nm + d['name'], cols[k % 4], to_mesh(d['shape'], 0.15, 0.3)))
        el, az = (28, 235) if arm == 'left' else (28, 130)
        draw(items, os.path.join(OUT, 'candidates_%s.png' % arm), el, az, '%s placements evaluated: %s (colours = candidates in order)' % (arm, ', '.join(names)), lim_of(items, el, az))
        print('candidates', arm, flush=True)


def pressed_shelf(tnames=('T2', 'T5')):
    """left tool + module pressed on a shelf carton with the shelf boards (pad frame, as suction_tool_v7/render.py pressed_on_shelf2), boards 1 mm below / (clear - h - 1) above the carton"""
    import json
    chk = json.load(open(os.path.join(HERE, 'data', 'shelf_boards_check.json')))
    cand = CA.build('L1')
    items = tool_items('left') + new_items(cand)
    z0 = float(V7.COMPRESSED_TCP_Z)
    for tn in tnames:
        r = chk['targets'][tn]
        h = r['carton_h']; t = r['carton_t']
        out = []
        for n, c, m in items:
            mm = m.copy(); mm.apply_transform(V7.T_LB); out.append((n, c, mm))
        l = 250.0
        tgt = trimesh.creation.box(extents=[h, t, l]); tgt.apply_translation([0, 0, z0 + l / 2]); out.append(('box_target', COLS['box_target'], tgt))
        for sg in (-1, 1):
            nb = trimesh.creation.box(extents=[h, t, l + 15.0]); nb.apply_translation([0, sg * t, z0 + (l + 15.0) / 2 - 15.0]); out.append(('box', COLS['box'], nb))
        for nm_, (x0, x1) in (('board_below', (-h / 2 - 1.0 - 20.0, -h / 2 - 1.0)), ('board_above', (h / 2 + r['gap_above_carton_mm'], h / 2 + r['gap_above_carton_mm'] + 20.0))):
            bm = trimesh.creation.box(extents=[x1 - x0, 400.0, 350.0]); bm.apply_translation([(x0 + x1) / 2, 0, z0 - 20.0 + 175.0]); out.append((nm_, (0.6, 0.6, 0.62), bm))
        el, az = 0, 90
        lim = None
        draw(out, os.path.join(OUT, 'left_pressed_on_shelf_%s.png' % tn), el, az, 'left tool + bag cup module pressed on %s carton (shelf %d, %s), boards 1 mm below / %.0f mm above; min module-board distance lower %.1f mm / upper %.1f mm, to the carton %.1f mm; view along -y, +x_P up' %
             (tn, r['shelf'], r['box'], r['gap_above_carton_mm'], r['lower_board'][0], r['upper_board'][0], r['carton_and_neighbours'][0]), lim, up=[1, 0, 0], size=(10, 8))
        print('shelf render', tn, flush=True)


JOBS = dict(shelf=pressed_shelf, assemblies=assemblies, exploded=exploded, section=section_seal, pressed=pressed, bag=bag_pose, candidates=candidates_overview)

if __name__ == '__main__':
    todo = sys.argv[1:] or list(JOBS)
    for j in todo:
        JOBS[j]()
