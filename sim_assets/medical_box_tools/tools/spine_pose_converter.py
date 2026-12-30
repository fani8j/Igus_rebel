"""Image detection -> robot-frame spine pose converter (plain numpy / cv2, no ROS, no Isaac).  NEW file.

Input per pick (what the vision team delivers):  the final detection POINT (u, v in the colour image), the spine's rotated box (4 corners, px), frame id / stamp, product name;
plus the SAME frame's depth image (m, aligned to the colour image, same pixel grid), the camera info (K, distortion) and T_robot_cam (hand-eye calibration, robot frame <- optical frame).
Output: the spine frame pose in the robot frame + a quality report with gates.  Reject (ok = False) means: do not move.

Spine frame S (robot frame): origin = centre of the spine face, z = up (along the spine's long edge, snapped to the vertical), y = into the cabinet (away from the viewer, = -(snapped plane normal)),
x = y cross z (lateral, across the spine thickness).  In the cabinet frame this is x = X, y = Y, z = Z.
Method
  1. pixels -> rays: undistort (cv2.undistortPoints with the calibrated distortion); depth is z along the optical axis, sampled on the original (distorted) grid.
  2. plane fit of the depth inside the box (polygon shrunk by `shrink`): RANSAC + least squares.  A single spine is only ~16 mm wide, which constrains the yaw about the vertical poorly, so the fit is grown
     sideways over the flush spines of the same row (`row_half_width` m, inliers within `row_inlier_m` of the plane), then refitted.
  3. orientation: the plane normal is snapped to the shelf front: spines stand vertical, so the normal is projected on the horizontal plane (tilt reported and gated).
  4. position: the ray through the detection point meets the plane; vertical = box centre, or, when the box is only partly visible (the shelf above hides the top from the head camera) the lower edge of the box + h/2
     (the carton stands on the shelf).
  5. gates: valid-depth share, plane residual, tilt of the plane from vertical, measured width / height of the box vs the carton size of the product, incidence angle, range.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

# carton sizes (h: spine height, l: depth, t: spine thickness) per product box type: tools/robot_kin.py BOX_DIMS = cad/medical_box_tooling_v1/common/params.py values
CARTON_DIMS = {'agent_monorail': (0.230, 0.250, 0.015), 'angiolite': (0.240, 0.250, 0.016), 'accuforce': (0.220, 0.250, 0.016),
               'ultimaster_nagomi': (0.250, 0.295, 0.016), 'conqueror_nc_pro': (0.230, 0.250, 0.012)}


@dataclass
class CameraInfo:
    K: np.ndarray
    dist: np.ndarray
    size: tuple          # (W, H)


@dataclass
class Detection:
    point_uv: tuple
    corners_uv: np.ndarray      # (4, 2) rotated box
    product: str
    frame_id: str = ''
    stamp: float = 0.0


@dataclass
class Config:
    shrink: float = 0.2                     # polygon scaled by (1 - shrink) about its centre
    row_half_width: float = 0.12            # m, sideways growth of the plane fit
    row_inlier_m: float = 0.005
    ransac_thr: float = 0.004
    min_valid_share: float = 0.5
    min_points: int = 60
    max_plane_rms: float = 0.004            # m
    max_tilt_deg: float = 6.0
    width_tol: float = 0.4                  # |w - t| <= max(width_tol t, 3 mm)
    min_height_frac: float = 0.35           # visible height / nominal
    full_height_frac: float = 0.96
    shelf_anchor: bool = False              # bottom anchor from the shelf surface in front of the spine (many points, no edge-noise bias) instead of the spine's lower edge
    anchor: str = 'auto'                    # 'bottom': vertical = lower edge + h/2 (head view: the shelf above hides the top), 'centre': box centre, 'auto': bottom edge only when the box is shorter than full_height_frac * h
    edge_refine: bool = True                # vertical extent of the spine from the depth (plane inliers in the box column) instead of the box corners
    edge_thr: float = 0.004                 # m, minimum plane inlier threshold of the extent search
    depth_sigma: tuple = (0.0005, 0.0020)   # sigma_z = a + b z^2 (m) of the camera: widens the inlier threshold with range
    max_incidence_deg: float = 80.0
    range_m: tuple = (0.3, 3.0)
    up: tuple = (0.0, 0.0, 1.0)
    yaw_prior_deg: float = None             # nominal yaw of the spine frame (about up) in the robot frame (AMR faces the shelf: parking assumption); None = no prior gate
    yaw_prior_tol_deg: float = 4.0          # the AMR parking yaw error is a few degrees at most: a plane normal further away is a wrong plane (occluder / shelf underside in the box)


def _shrink(poly, f):
    c = poly.mean(0)
    return c + (poly - c) * (1.0 - f)


def _rays(pts_uv, cam):
    p = np.asarray(pts_uv, np.float64).reshape(-1, 1, 2)
    n = cv2.undistortPoints(p, cam.K, cam.dist).reshape(-1, 2)
    return np.column_stack([n, np.ones(len(n))])


def _fit_plane(P, thr, rng):
    """RANSAC + LSQ.  returns (n, d, inlier mask, rms): n.x = d, |n| = 1"""
    best = None
    N = len(P)
    for _ in range(150):
        i = rng.choice(N, 3, replace=False)
        v = np.cross(P[i[1]] - P[i[0]], P[i[2]] - P[i[0]])
        nv = np.linalg.norm(v)
        if nv < 1e-9:
            continue
        n = v / nv
        r = np.abs((P - P[i[0]]) @ n)
        m = r < thr
        if best is None or m.sum() > best[0]:
            best = (m.sum(), m)
    m = best[1]
    for _ in range(3):
        c = P[m].mean(0)
        u, s, vt = np.linalg.svd(P[m] - c, full_matrices=False)
        n = vt[2]
        r = np.abs((P - c) @ n)
        m = r < thr
    c = P[m].mean(0)
    u, s, vt = np.linalg.svd(P[m] - c, full_matrices=False)
    n = vt[2]
    res = (P[m] - c) @ n
    return n, float(n @ c), m, float(np.sqrt(np.mean(res ** 2)))


def _depth_extent(depth, cam, c_img, R_rc, t_rc, n, d, x_ax, z_ax, P_pt, w, cfg):
    H, W = depth.shape
    hbox = c_img[:, 1].max() - c_img[:, 1].min()
    wbox = c_img[:, 0].max() - c_img[:, 0].min()
    pad = 0.3 * max(wbox, hbox) + 3
    x0, x1 = int(max(0, c_img[:, 0].min() - pad)), int(min(W, c_img[:, 0].max() + pad))
    y0, y1 = int(max(0, c_img[:, 1].min() - pad)), int(min(H, c_img[:, 1].max() + pad))
    vv, uu = np.mgrid[y0:y1, x0:x1]
    vv, uu = vv.ravel(), uu.ravel()
    zz = depth[vv, uu]
    k = np.isfinite(zz) & (zz > cfg.range_m[0]) & (zz < cfg.range_m[1])
    if k.sum() < cfg.min_points:
        return None
    ray = _rays(np.column_stack([uu[k], vv[k]]), cam)
    Pc = (R_rc @ (ray * zz[k][:, None]).T).T + t_rc
    zc_ = float(np.linalg.norm(P_pt - t_rc))
    sig_n = (cfg.depth_sigma[0] + cfg.depth_sigma[1] * zc_ ** 2) * abs(np.linalg.norm(R_rc[:, 2] * 0 + 1) * 0 + abs(n @ (P_pt - t_rc)) / zc_)
    thr = max(cfg.edge_thr, 2.5 * sig_n)
    sel = (np.abs(Pc @ n - d) < thr) & (np.abs((Pc - P_pt) @ x_ax) < 0.35 * w)
    if sel.sum() < 15:
        return None
    zs = np.sort(Pc[sel] @ z_ax)
    z0 = P_pt @ z_ax
    # contiguous run (gaps < 10 mm) containing the point's height (or the nearest one)
    brk = np.nonzero(np.diff(zs) > max(0.010, 2.0 * thr))[0]
    runs = np.split(zs, brk + 1)
    best = min(runs, key=lambda r: 0.0 if r[0] <= z0 <= r[-1] else min(abs(r[0] - z0), abs(r[-1] - z0)))
    if len(best) < 15:
        return None
    # depth noise inflates the 1 % / 99 % extent of a noisy edge by ~2.1 sigma of the vertical position noise (calibrated on the sim renders): sigma_v = sigma_z(range) * |vertical component of the viewing ray|
    sv = (cfg.depth_sigma[0] + cfg.depth_sigma[1] * zc_ ** 2) * abs((P_pt - t_rc)[2]) / zc_
    return float(np.percentile(best, 1)) + 2.1 * sv, float(np.percentile(best, 99)) - 2.1 * sv


def _shelf_z(depth, cam, c_img, R_rc, t_rc, n, d, x_ax, z_ax, P_pt, w, z_guess, cfg):
    """height of the shelf surface in front of the spine: points 10..70 mm in front of the spine plane within +-25 mm of the guessed bottom, in the columns of the box; median z"""
    H, W = depth.shape
    wbox = c_img[:, 0].max() - c_img[:, 0].min()
    hbox = c_img[:, 1].max() - c_img[:, 1].min()
    ext = int(0.07 / max(0.3, float(np.linalg.norm(P_pt - t_rc))) * cam.K[0, 0] * 1.3) + 4
    x0, x1 = int(max(0, c_img[:, 0].min() - ext)), int(min(W, c_img[:, 0].max() + ext))
    y0, y1 = int(max(0, c_img[:, 1].min() - 0.1 * hbox)), int(min(H, c_img[:, 1].max() + 0.6 * hbox + 30))
    vv, uu = np.mgrid[y0:y1, x0:x1]
    vv, uu = vv.ravel(), uu.ravel()
    zz = depth[vv, uu]
    k = np.isfinite(zz) & (zz > cfg.range_m[0]) & (zz < cfg.range_m[1])
    if k.sum() < 30:
        return None
    ray = _rays(np.column_stack([uu[k], vv[k]]), cam)
    Pc = (R_rc @ (ray * zz[k][:, None]).T).T + t_rc
    dist_front = -(Pc @ n - d)            # n points to the camera: in front of the spine = positive distance toward the camera
    sel = (dist_front > 0.012) & (dist_front < 0.090) & (np.abs(Pc[:, 2] - z_guess) < 0.030) & (np.abs((Pc - P_pt) @ x_ax) < 0.07)
    if sel.sum() < 15:
        return None
    return float(np.median(Pc[sel] @ z_ax)), int(sel.sum())


def _edges_half_density(zs, bin_m=0.002):
    """edges of a 1D point set: where the point density falls to half of its median in the middle (a Gaussian-blurred sharp edge has its 50 % point at the true edge; percentiles would be biased by ~2 sigma)"""
    lo, hi = zs.min(), zs.max()
    nb = max(4, int(np.ceil((hi - lo) / bin_m)))
    h, e = np.histogram(zs, bins=nb, range=(lo, hi))
    mid = h[nb // 4: max(nb // 4 + 1, 3 * nb // 4)]
    ref = max(1.0, float(np.median(mid)))
    k0 = next((i for i in range(nb) if h[i] >= 0.5 * ref), 0)
    k1 = next((i for i in range(nb - 1, -1, -1) if h[i] >= 0.5 * ref), nb - 1)
    # linear interpolation inside the crossing bins
    z_lo = e[k0] + (0.5 * ref - h[k0 - 1]) / max(1e-9, h[k0] - h[k0 - 1]) * bin_m if k0 > 0 and h[k0] > h[k0 - 1] else e[k0]
    z_hi = e[k1 + 1] - ((0.5 * ref - h[k1 + 1]) / max(1e-9, h[k1] - h[k1 + 1])) * bin_m if k1 < nb - 1 and h[k1] > h[k1 + 1] else e[k1 + 1]
    return float(z_lo), float(z_hi)


def convert(depth, det: Detection, cam: CameraInfo, T_robot_cam, cfg: Config = None, seed=0):
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    q = dict(gates={}, reasons=[])
    out = dict(ok=False, pose=None, quality=q, frame_id=det.frame_id, stamp=det.stamp, product=det.product)
    if det.product not in CARTON_DIMS:
        q['reasons'].append('unknown product')
        return out
    h_nom, l_nom, t_nom = CARTON_DIMS[det.product]
    H, W = depth.shape
    poly = _shrink(np.asarray(det.corners_uv, float), cfg.shrink)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    vs, us = np.nonzero(mask)
    z = depth[vs, us]
    ok = np.isfinite(z) & (z > cfg.range_m[0]) & (z < cfg.range_m[1])
    q['valid_share'] = float(ok.mean()) if len(ok) else 0.0
    q['n_box_pixels'] = int(len(ok))
    if len(ok) == 0 or ok.sum() < cfg.min_points:
        q['reasons'].append('too few valid depth pixels in the box')
        return out
    R_rc, t_rc = T_robot_cam[:3, :3], T_robot_cam[:3, 3]

    def to_robot(us_, vs_, z_):
        ray = _rays(np.column_stack([us_, vs_]), cam)
        return (R_rc @ (ray * z_[:, None]).T).T + t_rc

    P = to_robot(us[ok], vs[ok], z[ok])
    n, d, inl, rms = _fit_plane(P, cfg.ransac_thr, rng)
    # ---- sideways growth over the flush spines of the same row
    up = np.array(cfg.up)
    zr = P[:, 2]
    zlo, zhi = np.percentile(zr, 5) - 0.003, np.percentile(zr, 95) + 0.003
    c_img = np.asarray(det.corners_uv, float)
    ray_c = _rays([det.point_uv], cam)[0]
    for it in range(2):
        if n @ (R_rc @ ray_c) > 0:
            n = -n
            d = -d
        w_dir = np.cross(up, n)
        w_dir /= np.linalg.norm(w_dir)
        # candidate pixels: image bbox of the box grown sideways by row_half_width (in px at the box range)
        zc = float(np.median(z[ok]))
        ext_px = int(cfg.row_half_width / zc * cam.K[0, 0] * 1.6) + 8
        # grow in image x AND y (the box may be rotated by 90 deg, e.g. the wrist camera: lateral = image rows); the z band and the lateral limit below select the row
        x0, x1 = int(max(0, c_img[:, 0].min() - ext_px)), int(min(W, c_img[:, 0].max() + ext_px))
        y0, y1 = int(max(0, c_img[:, 1].min() - ext_px)), int(min(H, c_img[:, 1].max() + ext_px))
        vv, uu = np.mgrid[y0:y1, x0:x1]
        vv, uu = vv.ravel(), uu.ravel()
        zz = depth[vv, uu]
        k = np.isfinite(zz) & (zz > cfg.range_m[0]) & (zz < cfg.range_m[1])
        Pc = to_robot(uu[k], vv[k], zz[k])
        sel = (np.abs(Pc @ n - d) < cfg.row_inlier_m) & (Pc[:, 2] > zlo) & (Pc[:, 2] < zhi)
        P0 = to_robot([det.point_uv[0]], [det.point_uv[1]], np.array([zc]))[0]
        sel &= np.abs((Pc - P0) @ w_dir) < cfg.row_half_width
        if sel.sum() < cfg.min_points:
            break
        Q = Pc[sel]
        c = Q.mean(0)
        u_, s_, vt = np.linalg.svd(Q - c, full_matrices=False)
        n = vt[2]
        d = float(n @ c)
        rms = float(np.sqrt(np.mean(((Q - c) @ n) ** 2)))
        q['n_row_points'] = int(sel.sum())
    if n @ (R_rc @ ray_c) > 0:
        n, d = -n, -d                      # normal toward the camera
    q['plane_rms_mm'] = rms * 1000.0
    q['n_points'] = int(inl.sum())
    # ---- orientation (snapped to the shelf front)
    tilt = np.degrees(np.arcsin(np.clip(n @ up, -1, 1)))
    q['tilt_deg'] = float(tilt)
    nh = n - (n @ up) * up
    nh /= np.linalg.norm(nh)
    yaw_n = nh
    y_ax = -nh
    z_ax = up
    x_ax = np.cross(y_ax, z_ax)
    # ---- position: ray of the point meets the (unsnapped) plane
    ray_w = R_rc @ ray_c
    den = n @ ray_w
    if abs(den) < 1e-6:
        q['reasons'].append('ray parallel to plane')
        return out
    s = (d - n @ t_rc) / den
    P_pt = t_rc + ray_w * s
    q['range_m'] = float(np.linalg.norm(P_pt - t_rc))
    q['incidence_deg'] = float(np.degrees(np.arccos(np.clip(-(n @ ray_w) / np.linalg.norm(ray_w), -1, 1))))
    # ---- measured box on the plane
    cr = _rays(c_img, cam)
    C3 = []
    for r in cr:
        rw = R_rc @ r
        dd = n @ rw
        C3.append(t_rc + rw * ((d - n @ t_rc) / dd) if abs(dd) > 1e-6 else P_pt)
    C3 = np.array(C3)
    e = [np.linalg.norm(C3[(i + 1) % 4] - C3[i]) for i in range(4)]
    L1, L2 = 0.5 * (e[0] + e[2]), 0.5 * (e[1] + e[3])
    # width = extent along x_ax, height = extent along z (robust to the box rotation)
    wx = C3 @ x_ax
    hz = C3 @ z_ax
    w_meas, h_meas = float(wx.max() - wx.min()), float(hz.max() - hz.min())
    q['width_mm'], q['height_mm'] = w_meas * 1000, h_meas * 1000
    q['width_nom_mm'], q['height_nom_mm'] = t_nom * 1000, h_nom * 1000
    z_bottom = float(np.sort(hz)[:2].mean())          # mean of the two lowest corners = the bottom edge of the box
    if cfg.edge_refine:
        ext = _depth_extent(depth, cam, c_img, R_rc, t_rc, n, d, x_ax, z_ax, P_pt, max(w_meas, t_nom), cfg)
        if ext is not None:
            z_bottom, z_top = ext
            h_meas = z_top - z_bottom
            q['height_mm'] = h_meas * 1000
            q['edge_refined'] = True
    partial = h_meas < cfg.full_height_frac * h_nom or cfg.anchor == 'bottom'
    if cfg.anchor == 'centre':
        partial = False
    q['partial'] = bool(partial)
    if cfg.shelf_anchor and partial:
        sz = _shelf_z(depth, cam, c_img, R_rc, t_rc, n, d, x_ax, z_ax, P_pt, max(w_meas, t_nom), z_bottom, cfg)
        if sz is not None:
            q['shelf_z_shift_mm'] = (sz[0] - z_bottom) * 1000
            q['shelf_points'] = sz[1]
            z_bottom = sz[0]
    # the 2D box centre / point is not the image of the 3D centre (perspective at steep views: 10-15 mm at 50 deg): use the 3D box corners on the plane
    C_mid = C3.mean(0)
    q['point_vs_box_centre_mm'] = float(np.linalg.norm(P_pt - C_mid) * 1000)
    z_c = float(C_mid @ z_ax) if not partial else z_bottom + h_nom / 2
    if cfg.edge_refine and q.get('edge_refined') and not partial:
        z_c = z_bottom + h_meas / 2
    centre = C_mid + z_ax * (z_c - C_mid @ z_ax)
    # the position along the plane normal: on the (snapped) plane
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
    pose[:3, 3] = centre
    out['pose'] = pose
    # ---- gates
    g = q['gates']
    g['valid_share'] = q['valid_share'] >= cfg.min_valid_share
    g['plane_rms'] = rms <= cfg.max_plane_rms
    g['tilt'] = abs(tilt) <= cfg.max_tilt_deg
    g['width'] = abs(w_meas - t_nom) <= max(cfg.width_tol * t_nom, 0.003)
    g['height'] = h_meas >= cfg.min_height_frac * h_nom and h_meas <= 1.3 * h_nom
    if cfg.yaw_prior_deg is not None:
        yaw_est = np.degrees(np.arctan2(pose[1, 0], pose[0, 0]))
        dy = (yaw_est - cfg.yaw_prior_deg + 180.0) % 360.0 - 180.0
        q['yaw_vs_prior_deg'] = float(dy)
        g['yaw_prior'] = abs(dy) <= cfg.yaw_prior_tol_deg
    g['incidence'] = q['incidence_deg'] <= cfg.max_incidence_deg
    g['range'] = cfg.range_m[0] <= q['range_m'] <= cfg.range_m[1]
    q['reasons'] = [k for k, v in g.items() if not v]
    out['ok'] = all(g.values())
    if not out['ok']:
        out['pose_if_ignored'] = pose
        out['pose'] = None
    return out
