"""Stand-in for the vision team's spine detector in the simulation (plain numpy / cv2).  NEW file.
From the ground-truth carton spine rectangle (4 corners in the robot frame) and the rendered pinhole depth image of the head camera it produces what the real detector would deliver:
  mode 'visible' : the part of the spine that is actually visible (rendered depth equals the spine plane depth within 6 mm, largest connected component): minimum-area rotated box + its centroid
  mode 'full'    : the projection of the whole GT rectangle (what a detector that knows the carton size would draw even where the shelf above hides the spine)
+ optional Gaussian pixel noise on the point and on every corner.  Output pixel coordinates are in the DISTORTED image (real lens model of the camera), like the real colour stream.
"""
import cv2
import numpy as np


def project_pinhole(P_cam, K):
    return np.column_stack([K[0, 0] * P_cam[:, 0] / P_cam[:, 2] + K[0, 2], K[1, 1] * P_cam[:, 1] / P_cam[:, 2] + K[1, 2]])


def pinhole_to_distorted(uv, K, dist):
    """pixels of the pinhole render -> pixels of the distorted (real lens) image"""
    x = (uv[:, 0] - K[0, 2]) / K[0, 0]
    y = (uv[:, 1] - K[1, 2]) / K[1, 1]
    P = np.column_stack([x, y, np.ones(len(x))]).reshape(-1, 1, 3)
    px, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), K, dist)
    return px.reshape(-1, 2)


def spine_detection(depth_pinhole, corners_cam, K, dist, mode='visible', sigma_px=0.0, rng=None, tol=0.006):
    """corners_cam (4,3): GT spine rectangle corners in the camera frame (ordered around the rectangle).  returns dict(point_uv, corners_uv, visible_frac, n_pix) or None"""
    H, W = depth_pinhole.shape
    uv = project_pinhole(corners_cam, K)
    n = np.cross(corners_cam[1] - corners_cam[0], corners_cam[2] - corners_cam[1])
    n /= np.linalg.norm(n)
    if mode == 'full':
        pts = uv
        pt = uv.mean(0)
        frac = 1.0
        npix = int(cv2.contourArea(uv.astype(np.float32)))
    else:
        poly = np.zeros((H, W), np.uint8)
        cv2.fillPoly(poly, [np.round(uv).astype(np.int32)], 1)
        vs, us = np.nonzero(poly)
        if len(us) == 0:
            return None
        ray = np.column_stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))])
        z_exp = (n @ corners_cam[0]) / (ray @ n)
        zr = depth_pinhole[vs, us]
        vis = np.isfinite(zr) & (np.abs(zr - z_exp) < tol)
        m = np.zeros((H, W), np.uint8)
        m[vs[vis], us[vis]] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) if m.sum() > 200 else m
        nlab, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
        if nlab < 2:
            return None
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[k, cv2.CC_STAT_AREA] < 12:
            return None
        ys, xs = np.nonzero(lab == k)
        rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        pts = cv2.boxPoints(rect)
        pt = np.array([xs.mean(), ys.mean()])
        frac = float(stats[k, cv2.CC_STAT_AREA] / max(1, len(us)))
        npix = int(stats[k, cv2.CC_STAT_AREA])
    pts_d = pinhole_to_distorted(np.asarray(pts, float), K, dist)
    pt_d = pinhole_to_distorted(np.asarray(pt, float).reshape(1, 2), K, dist)[0]
    if sigma_px > 0 and rng is not None:
        pts_d = pts_d + rng.normal(0, sigma_px, pts_d.shape)
        pt_d = pt_d + rng.normal(0, sigma_px, 2)
    return dict(point_uv=tuple(pt_d), corners_uv=pts_d, visible_frac=frac, n_pix=npix)
