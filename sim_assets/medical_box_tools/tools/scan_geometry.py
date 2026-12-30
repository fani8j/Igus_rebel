#!/usr/bin/env python3
"""Geometry of the per-level scan poses (simulation only).  NEW file.  Pure numpy, no Isaac / ROS.

Cabinet frame C: X across (image right when facing the cabinet), Y into the cabinet (front y = 0), Z up.  Cartons stand with the SPINE (thickness t x height h) facing the front at y = c_y - l / 2.
Camera = left wrist Gemini 305 as modelled in tests/vision_sim_isaac.py / tools/charuco_calib_sim.WRIST_CAM: 1280 x 800, fx = fy = 640, principal point (640, 400), pinhole (the distortion of the
vision chain is applied to the renders afterwards).  OpenCV optical frame (x right, y down, z forward).
Coverage rules (ASSUMED, stated in tests/results/scan_pick_T2.md):
  * depth working range of the 305 colour / depth pair: 0.15 .. 1.0 m (the sim clips at 0.07 .. 2.0 m)
  * every carton spine of the level fully inside the image (4 corners) with a border of >= 8 px
  * >= 1.25 px per mm of spine thickness (= 20 px across a 16 mm spine; 15 px for the 12 mm and 18.75 px for the 15 mm cartons), pixel width of the spine face at its mid height
  * every spine sample point (4 corners + 3 mid points per edge column) visible: the segment camera -> point does not cross a cabinet board / trim / wall
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAB = json.load(open(HERE.parent / 'data' / 'cabinet_geometry.json'))
K = np.array([[640.0, 0, 640.0], [0, 640.0, 400.0], [0, 0, 1.0]])
SIZE = (1280, 800)
DEPTH_RANGE = (0.15, 1.0)
BORDER_PX = 8.0
PX_PER_MM = 1.25                                    # = 20 px across a 16 mm spine; thinner spines (12 / 15 mm) need proportionally fewer pixels
SPINE_Y = None


def boards():
    b = CAB['boxes']
    return {k: (np.array(v[0]), np.array(v[1])) for k, v in b.items()}


def levels():
    """{k: dict(z_lo, z_hi, cartons=[(name, box, cx, cy, cz, t, l, h)])}: compartment above shelf board k (board top .. underside of board k + 1)"""
    B = boards()
    out = {}
    for k in range(1, 7):
        lo = B[f'Shelf_{k:02d}'][1][2]
        hi = B[f'Shelf_{k + 1:02d}'][0][2]
        cart = []
        for it in CAB['cartons'][f'Shelf_{k:02d}']:
            h, l, t = CAB['carton_dims_m_h_l_t'][it['box']]
            cart.append(dict(name=it['name'], box=it['box'], c=np.array(it['c'], float), t=t, l=l, h=h))
        out[k] = dict(z_lo=float(lo), z_hi=float(hi), cartons=cart)
    return out


def spine_points(ct, n_z=3):
    """sample points (m, 3) of the spine face of a carton (cabinet frame): 4 corners + n_z interior points on the left, centre and right columns"""
    cx, cy, cz = ct['c']
    y = cy - ct['l'] / 2
    xs = (cx - ct['t'] / 2, cx, cx + ct['t'] / 2)
    zs = np.linspace(cz - ct['h'] / 2, cz + ct['h'] / 2, 2 + n_z)
    return np.array([[x, y, z] for x in xs for z in zs])


def seg_box_hit(p0, P, lo, hi):
    """does the segment p0 -> P[i] cross the axis aligned box (lo, hi)?  vectorised slab test; P (n, 3)"""
    d = P - p0
    with np.errstate(divide='ignore', invalid='ignore'):
        t1 = (lo - p0) / d
        t2 = (hi - p0) / d
    tmin = np.where(d == 0, np.where((p0 >= lo) & (p0 <= hi), -np.inf, np.inf), np.minimum(t1, t2))
    tmax = np.where(d == 0, np.where((p0 >= lo) & (p0 <= hi), np.inf, -np.inf), np.maximum(t1, t2))
    t0 = np.max(tmin, axis=1)
    t1_ = np.min(tmax, axis=1)
    return (t0 <= t1_) & (t1_ >= 0.0) & (t0 <= 1.0)


def project(T_c_cam, P):
    """pixels (n, 2) and depth (n,) of cabinet-frame points P for a camera with optical frame pose T_c_cam (4x4, cabinet frame)"""
    Pc = (P - T_c_cam[:3, 3]) @ T_c_cam[:3, :3]
    z = Pc[:, 2]
    uv = (Pc[:, :2] / np.where(z[:, None] > 1e-6, z[:, None], np.nan)) * K[0, 0] + K[:2, 2]
    return uv, z


_B = boards()
_OCC = [(lo, hi) for k, (lo, hi) in _B.items() if k.startswith(('Shelf', 'FrontTrim', 'Body_Left', 'Body_Right', 'Body_Bottom', 'TopClosed', 'BottomClosed'))]


def level_coverage(T_c_cam, lev, detail=False):
    """per-carton evaluation of one camera pose against one level; returns dict with the number of cartons passing every rule and the worst numbers"""
    p0 = T_c_cam[:3, 3]
    ok, rows = 0, []
    for ct in lev['cartons']:
        P = spine_points(ct)
        uv, z = project(T_c_cam, P)
        W, H = SIZE
        inside = bool(np.all(np.isfinite(uv)) and uv[:, 0].min() >= BORDER_PX and uv[:, 0].max() <= W - BORDER_PX and uv[:, 1].min() >= BORDER_PX and uv[:, 1].max() <= H - BORDER_PX)
        depth_ok = bool(np.all((z >= DEPTH_RANGE[0]) & (z <= DEPTH_RANGE[1])))
        # pixel distance between the mid points of the left / right spine edges (= spine width in the image, any image roll)
        n = len(P) // 3
        mid = n // 2
        w_px = float(np.linalg.norm(uv[2 * n + mid] - uv[mid])) if np.all(np.isfinite(uv)) else 0.0
        Pv = P - np.array([0.0, 0.0005, 0.0])                                    # 0.5 mm in front of the face
        hit = np.zeros(len(P), bool)
        for lo, hi in _OCC:
            hit |= seg_box_hit(p0, Pv, lo, hi)
        vis = bool(not hit.any())
        good = inside and depth_ok and w_px >= PX_PER_MM * ct['t'] * 1000 and vis
        ok += good
        rows.append(dict(name=ct['name'], inside=inside, depth_ok=depth_ok, px=w_px, visible=vis, vis_frac=float(1 - hit.mean()), ok=good, x=float(ct['c'][0]), depth_min=float(z.min()), depth_max=float(z.max())))
    out = dict(n=len(lev['cartons']), n_ok=ok, all_ok=ok == len(lev['cartons']), min_px=min(r['px'] for r in rows), min_vis=min(r['vis_frac'] for r in rows),
               n_inside=sum(r['inside'] for r in rows), n_depth=sum(r['depth_ok'] for r in rows), n_visible=sum(r['visible'] for r in rows))
    if detail:
        out['rows'] = rows
    out['ok_set'] = frozenset(i for i, r in enumerate(rows) if r['ok'])
    return out


def cam_pose_cabinet(xc, D, zc, pitch=0.0, yaw=0.0, roll=0.0, spine_y=0.07):
    """camera optical frame in the cabinet frame: frontal (optical axis +Y_c, image right +X_c, image down -Z_c) at standoff D from the spine plane, then yaw (about cabinet Z), pitch (about the camera x axis, + = look down) and roll about the optical axis"""
    Rf = np.column_stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).astype(float)
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    Ry = np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1.0]])
    cp, sp = np.cos(pitch), np.sin(pitch)
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    cr, sr = np.cos(roll), np.sin(roll)
    Rr = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = Ry @ Rf @ Rp @ Rr
    T[:3, 3] = [xc, spine_y - D, zc]
    return T
