"""Spine pose estimator for the Gemini 305 on the left suction tool (simulation study).  NEW file, plain numpy.

Input: RGB + depth of the capture pose (tests/study_camera_capture.py) and the NOMINAL camera pose in the nominal cabinet frame (arm FK with the nominal robot placement; the true cabinet pose is what we want to estimate).
Camera (assumed, see the study): 1280 x 800, fx = fy = 640 px, cx = 640, cy = 400; the image is rotated 90 deg w.r.t. the shelf: image rows run across the spines (lateral X), image columns along the carton height (Z).
Method (explainable, no learning):
  1. depth -> 3D points in the nominal cabinet frame; Gaussian depth noise sigma_z(z) is added first (model below).
  2. DEPTH + YAW (+ plane tilt): robust least-squares plane y = d + a x + b z over the Accuforce block (the spine fronts are flush): depth error = plane y at the target x - 0.07 m, yaw = atan(a), tilt about X = atan(b).
  3. LATERAL: the 0.5-1 mm gaps between the spines are far below the depth noise (sigma_z ~ 0.5 mm, a 1 mm deep gap is not resolvable in depth), but they are clear dark lines in the RGB image
     (pitch 17 mm = 53 px, gap ~ 1 mm = 3 px).  Row-mean grey profile over a uniform printed band -> subpixel minima -> X of each gap on the fitted plane -> circular mean of the phase against the nominal
     lattice (gap centres at cx + 8.5 mm + 17 m).  Unambiguous only modulo the 17 mm pitch: |lateral| < 8.5 mm; larger errors alias to a neighbouring carton (fail-closed gate in the correction).
  4. HEIGHT (+ roll about Y): the carton block's top / bottom edges are depth steps (spine plane vs the carton top face 20 mm deeper): per row the last pixel on the plane; z of the edge from the ray / plane intersection;
     height = mean of (z_top - 0.711, z_bottom - 0.491); roll about Y = slope of z_top versus x.
Depth noise model (ASSUMPTION, no datasheet in the repo): sigma_z = SIGMA0 + SIGMA_REL * z with SIGMA0 = 0.2 mm, SIGMA_REL = 0.2 % (0.6 mm at 0.2 m), i.i.d. per pixel; the plane fit averages ~4e5 pixels.
"""
import math

import numpy as np

W_PX, H_PX = 1280, 800
FX = FY = 640.0
CX, CY = 640.0, 400.0
PITCH = 0.017
SIGMA0, SIGMA_REL = 0.0002, 0.002
SPINE_Y = 0.07


def camera_pose_nominal(R, W, pose, q_cap, ev_left_Tb):
    """optical frame of the Gemini 305 in the NOMINAL cabinet frame for the left arm at q_cap (tool frame values of the v7 USD)"""
    qd = dict(zip(R.arm_joints['left'], q_cap))
    T6 = R.subtree('arm_left_base_link', ev_left_Tb, qd)['arm_left_link6']
    ax = np.array([[-0.7660444436317502, 2.749941004298152e-9, 0.6427876090754413], [-3.5897930298416118e-9, -1.0, 0.0], [0.6427876090754413, -2.307474478727574e-9, 0.7660444436317502]])
    Tc = np.eye(4)
    Tc[:3, :3] = ax.T
    Tc[:3, 3] = [0.030854, 0.03265, 0.09977]
    Tw = T6 @ Tc
    Tcab = np.eye(4)
    Tcab[:3, :3] = W.R.T
    Tcab[:3, 3] = -W.R.T @ W.t
    return Tcab @ Tw


def backproject(depth, Tcc):
    v, u = np.mgrid[0:H_PX, 0:W_PX]
    z = depth
    x = (u - CX) / FX * z
    y = (v - CY) / FY * z
    P = np.stack([x, y, z, np.ones_like(z)], axis=-1) @ Tcc.T
    return P[..., :3]


def add_depth_noise(depth, rng, scale=1.0):
    return depth + rng.normal(0.0, 1.0, depth.shape) * (SIGMA0 + SIGMA_REL * depth) * scale


def fit_plane(P, mask):
    """robust LSQ plane y = d + a x + b z"""
    pts = P[mask]
    A = np.column_stack([np.ones(len(pts)), pts[:, 0], pts[:, 2]])
    y = pts[:, 1]
    sel = np.ones(len(y), bool)
    for _ in range(4):
        sol, *_ = np.linalg.lstsq(A[sel], y[sel], rcond=None)
        res = y - A @ sol
        sel = np.abs(res) < 0.0015
    return sol, float(np.std(res[sel])), int(sel.sum())


def estimate(depth, rgb, Tcc, target_c, carton_h, rng=None, noise_scale=1.0):
    """target_c = nominal carton centre (cabinet).  returns dict (lateral / depth / height in m, yaw / tilt / roll in rad; all = the cabinet's displacement in the NOMINAL cabinet frame) + diagnostics"""
    d = add_depth_noise(depth, rng, noise_scale) if rng is not None else depth
    P = backproject(d, Tcc)
    cx = target_c[0]
    spine_y = target_c[1] - 0.125
    roi = np.zeros((H_PX, W_PX), bool)
    roi[20:780, 330:950] = True
    sol, rms, n = fit_plane(P, roi & (np.abs(P[..., 1] - spine_y) < 0.01))
    d0, a, b = sol
    y_t = d0 + a * cx + b * target_c[2]
    out = dict(depth=y_t - spine_y, yaw=math.atan(a), tilt=math.atan(b), plane_rms_mm=rms * 1000, plane_n=n)
    # ---- lateral from the RGB gap lines
    g = rgb[:, 330:440, :].astype(float).mean(axis=(1, 2))
    gs = np.convolve(g, np.ones(3) / 3, mode='same')
    xs = []
    for v in range(3, H_PX - 3):
        if gs[v] < gs[v - 1] and gs[v] <= gs[v + 1] and gs[v] < np.median(gs[max(0, v - 30):v + 30]) - 25:
            den = gs[v - 1] - 2 * gs[v] + gs[v + 1]
            vv = v + (0.5 * (gs[v - 1] - gs[v + 1]) / den if abs(den) > 1e-9 else 0.0)
            vi = int(round(vv))
            xs.append(float(np.mean(P[vi, 330:440, 0])) + (vv - vi) * float(np.mean(P[vi + 1, 330:440, 0] - P[vi, 330:440, 0])))
    xs = np.array(xs)
    if len(xs) >= 4:
        ph = (xs - (cx + PITCH / 2)) / PITCH * 2 * np.pi
        c_ = np.mean(np.exp(1j * ph))
        out['lateral'] = float(np.angle(c_) / (2 * np.pi) * PITCH)
        out['lateral_conf'] = float(abs(c_))
        out['n_gaps'] = int(len(xs))
    else:
        out['lateral'], out['lateral_conf'], out['n_gaps'] = float('nan'), 0.0, int(len(xs))
    # ---- height / roll from the carton block edges
    zt, zb, xt = [], [], []
    plane_d = lambda x, z: d0 + a * x + b * z
    for v in range(100, 700, 4):
        row = P[v]
        on = np.abs(row[:, 1] - plane_d(row[:, 0], row[:, 2])) < 0.003
        idx = np.where(on)[0]
        if len(idx) < 300:
            continue
        brk = np.where(np.diff(idx) > 3)[0]                           # longest contiguous run of on-plane pixels = the carton block (isolated ray crossings of the board / carton top are ignored)
        segs = np.split(idx, brk + 1)
        idx = max(segs, key=len)
        if len(idx) < 300:
            continue
        zt.append(row[idx[0], 2] - 0.0)
        zb.append(row[idx[-1], 2])
        xt.append(row[idx[0], 0])
    if len(zt) > 20:
        zt, zb, xt = np.array(zt), np.array(zb), np.array(xt)
        # camera image columns run from top (small u) to bottom: the first 'on' pixel is the TOP edge (z large)
        top, bot = float(np.median(np.maximum(zt, zb))), float(np.median(np.minimum(zt, zb)))
        out['height'] = 0.5 * ((top - (target_c[2] + carton_h / 2)) + (bot - (target_c[2] - carton_h / 2)))
        out['height_top'], out['height_bot'] = top - (target_c[2] + carton_h / 2), bot - (target_c[2] - carton_h / 2)
        out['roll'] = float(np.polyfit(xt, np.maximum(zt, zb), 1)[0]) if np.ptp(xt) > 0.01 else 0.0
    else:
        out['height'], out['roll'] = float('nan'), float('nan')
    return out
