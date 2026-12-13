"""Cut-side edge for a camera that looks ALONG the face normal (the side-cut approach view).

`detect.detect_edge` walks over the top plane and looks for the depth falling to the floor: that is
the edge seen from above. At the real side-cut approach (2026-10-22 video audit, REPORT.md section 1)
the optical axis is roughly parallel to the face normal: the carton top edge is a long straight
near-vertical line in the image with the top face on one side and the printed side face on the
other, and the edge is a CONVEX CREASE between two visible faces; there is no depth drop.

Two independent measurements of that crease, both returning an `EdgeResult` (same fields as the
floor-drop edge, so `edge_frame`, the seam, the deltas and the overlay are unchanged):

  depth   (`crease_depth`)   edge line = intersection of the fitted top plane and the fitted side
                             plane. The side plane is fitted from the depth pixels 4..60 mm below
                             the top plane near the MODEL edge (no edge needed), then refitted around
                             the first estimate. Gates: enough inliers, rms, plane angle 90 +- tol,
                             line inside the model edge window, inlier span, top-plane points on the
                             inward side of the line.
  colour  (`crease_colour`)  the crease as a straight image line inside a band around the projected
                             model edge (Canny + probabilistic Hough as in the video audit, tool mask
                             applied), the edge pixels lifted by their rays onto the top plane (the
                             crease lies on it) and fitted as a line.

`detect_edge_auto` chooses (DetectParams.edge_method):
  "auto"   (default) floor-drop first, exactly as before; ONLY if it finds nothing the crease edge
           is tried. The look-down case therefore never reaches this module's result.
  "floor"  floor-drop only (old behaviour).   "crease"  crease edge only.
Combination of the crease methods: both ok and agree (c at the span centre within
crease_agree_c_mm, direction within crease_agree_yaw_deg) -> the DEPTH line is the measurement;
both ok but disagree -> ok=False, reason `edge_methods_disagree` (both lines stay in `detail`);
depth ok, colour absent -> the depth line with the note `edge_colour_not_confirmed`; depth failed ->
no edge (the colour line alone is only logged in `detail`). Nothing here raises.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .detect import (DetectParams, EdgeResult, Frame, PlaneResult, SidePlaneResult, detect_edge,
                     fit_side_plane, lift_to_plane)
from .geom import angle_deg, ray_plane, robust_line_2d, transform_points
from .model import ArmModel

_ERRORS = (cv2.error, ValueError, FloatingPointError, np.linalg.LinAlgError, IndexError)


# ------------------------------------------------------------------------------ depth: plane x plane
def _line_from_planes(arm: ArmModel, n1, d1, n2, d2):
    """(c0, slope, dir_local) of the intersection line of two planes at model a = 0, or None."""
    dv = np.cross(n1, n2)
    nn = float(np.linalg.norm(dv))
    if nn < 1e-6:
        return None
    dv = dv / nn
    A = np.vstack([n1, n2, dv])
    P0 = np.linalg.solve(A, np.array([d1, d2, 0.0]))
    L0 = arm.to_local(P0)
    dl = arm.basis @ dv
    if abs(dl[0]) < 0.2:                          # nearly perpendicular to the model edge direction
        return None
    t = -L0[0] / dl[0]
    c0 = float(L0[1] + t * dl[1])
    return c0, float(dl[1] / dl[0]), dl


def _top_inward_fraction(frame: Frame, arm: ArmModel, plane: PlaneResult, c0: float, m: float,
                         tol: float) -> float:
    uv = plane.inlier_uv
    if uv is None or len(uv) == 0:
        return float("nan")
    s = frame.stride
    P = frame.P_w[(uv[:, 1] / s).astype(int), (uv[:, 0] / s).astype(int)]
    P = P[np.isfinite(P).all(axis=1)]
    if len(P) == 0:
        return float("nan")
    L = arm.to_local(P)
    return float(np.mean(L[:, 1] <= c0 + m * L[:, 0] + tol))


def crease_depth(frame: Frame, arm: ArmModel, plane: PlaneResult, params: DetectParams
                 ) -> Tuple[EdgeResult, Optional[SidePlaneResult]]:
    res = EdgeResult(ok=False, method="crease_depth")
    if plane.n is None:
        res.reasons.append("edge_needs_top_plane")
        return res, None
    side = fit_side_plane(frame, arm, plane, None, params, half_c=params.crease_side_half_c_m,
                          min_points=params.crease_side_min_points)
    if side.n is None:
        res.reasons += ["edge_side_face_not_visible"] + [r for r in side.reasons if r not in res.reasons]
        return res, side
    ln = _line_from_planes(arm, plane.n, plane.d, side.n, side.d)
    if ln is not None and side.ok:
        # second pass: the side face around the first crease estimate
        side2 = fit_side_plane(frame, arm, plane, None, params, half_c=params.crease_side_refit_half_c_m,
                               min_points=params.crease_side_min_points, c_line=(ln[0], ln[1]))
        if side2.n is not None and side2.ok:
            ln2 = _line_from_planes(arm, plane.n, plane.d, side2.n, side2.d)
            if ln2 is not None:
                side, ln = side2, ln2
    reasons: List[str] = []
    if not side.ok:
        reasons.append("edge_side_face_not_visible")
        reasons += [r for r in side.reasons if r not in reasons]
    elif side.rms_m > params.crease_side_max_rms_m:
        reasons.append("edge_side_plane_rms_high")
    if ln is None:
        reasons.append("edge_planes_parallel")
        res.reasons = reasons
        return res, side
    c0, m, _ = ln
    res.c0, res.slope = c0, m
    res.rms_m = side.rms_m
    res.n_points = res.n_inliers = side.inliers
    res.span_m = side.a_span_m
    res.angle_deg = float(np.degrees(np.abs(np.arctan(m))))
    ang = angle_deg(plane.n, side.n)
    res.detail = {"planes_angle_deg": round(ang, 2)}
    if side.ok and abs(ang - 90.0) > params.crease_planes_angle_tol_deg:
        reasons.append("edge_planes_not_perpendicular")
    if abs(c0) > params.edge_half_window_m:
        reasons.append("edge_outside_window")
    if res.span_m < params.crease_min_span_m:
        reasons.append("edge_span_short")
    if not (res.angle_deg <= params.edge_max_angle_deg):
        reasons.append("edge_angle_mismatch")
    frac = _top_inward_fraction(frame, arm, plane, c0, m, params.crease_top_side_tol_m)
    res.detail["top_inward_frac"] = None if not np.isfinite(frac) else round(frac, 3)
    if not (frac >= params.crease_top_side_frac):
        reasons.append("edge_top_not_inward_of_crease")
    res.reasons = list(dict.fromkeys(reasons))
    res.ok = not res.reasons
    return res, side


# ------------------------------------------------------------------------------ colour line
def _band_mask(frame: Frame, arm: ArmModel, plane: PlaneResult, params: DetectParams):
    """(band mask HxW uint8, reference direction (2,) in px, samples) around the projected model edge."""
    cam = frame.cam
    a_lo, a_hi = arm.edge_extent_a()
    a = np.arange(a_lo + 0.010, a_hi - 0.010, 0.005)
    w = params.crease_band_m
    pix = {}
    for c in (-w, 0.0, w):
        Q = lift_to_plane(arm, plane, a, np.full_like(a, c))
        Qc = transform_points(frame.T_ow, Q)
        uv = cam.project(Qc)
        ok = np.isfinite(uv).all(axis=1) & (Qc[:, 2] > 0.02) & cam.in_image(np.nan_to_num(uv, nan=-99.0), margin=-300)
        pix[c] = (uv, ok)
    mask = np.zeros((cam.height, cam.width), np.uint8)
    for i in range(len(a) - 1):
        if all(pix[c][1][i] and pix[c][1][i + 1] for c in pix):
            quad = np.array([pix[-w][0][i], pix[-w][0][i + 1], pix[w][0][i + 1], pix[w][0][i]])
            cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 1)
    uv0, ok0 = pix[0.0]
    if ok0.sum() < 4:
        return mask, None
    vx, vy, _, _ = cv2.fitLine(uv0[ok0].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return mask, np.array([vx, vy], float)


def find_line_px(gray: np.ndarray, allow: Optional[np.ndarray], exclude: Optional[np.ndarray],
                 ref_dir: Optional[np.ndarray], params: DetectParams, vertical_tol_deg: float = 35.0):
    """The dominant straight image line (Canny + HoughLinesP, as in the 2026-10-22 audit).

    allow: bool/uint8 mask of the search band (None = the whole image); exclude: tool mask.
    Direction filter: within `crease_max_angle_deg` of `ref_dir` when given, else within
    `vertical_tol_deg` of image-vertical. Returns dict(p0, p1, pixels, support_px, contrast, angle_deg)
    or {"reason": ...}. Pure image processing: no model, no depth.
    """
    H, W = gray.shape
    g = cv2.GaussianBlur(gray, (0, 0), 1.6)
    ed = cv2.Canny(g, params.crease_canny_lo, params.crease_canny_hi)
    if exclude is not None:
        k = params.crease_tool_dilate_px | 1
        ed[cv2.dilate(exclude.astype(np.uint8), np.ones((k, k), np.uint8)) > 0] = 0
    if allow is not None:
        ed[allow == 0] = 0
    if not ed.any():
        return {"reason": "edge_colour_no_line"}
    segs = cv2.HoughLinesP(ed, 1, np.pi / 360, params.crease_hough_thr,
                           minLineLength=params.crease_hough_min_len_px, maxLineGap=params.crease_hough_gap_px)
    if segs is None:
        return {"reason": "edge_colour_no_line"}
    ys, xs = np.nonzero(ed)
    E = np.stack([xs, ys], axis=1).astype(float)
    best = None
    for x1, y1, x2, y2 in segs.reshape(-1, 4):
        d = np.array([x2 - x1, y2 - y1], float)
        L = np.linalg.norm(d)
        if L < 1:
            continue
        d /= L
        if d[1] < 0 or (d[1] == 0 and d[0] < 0):
            d = -d
        if ref_dir is not None:
            r = ref_dir if (ref_dir[1] > 0 or (ref_dir[1] == 0 and ref_dir[0] > 0)) else -ref_dir
            if np.degrees(np.arccos(np.clip(d @ r, -1, 1))) > params.crease_max_angle_deg:
                continue
        elif np.degrees(np.arctan2(abs(d[0]), d[1])) > vertical_tol_deg:
            continue
        n = np.array([-d[1], d[0]])
        off = (E - [x1, y1]) @ n
        along = (E - [x1, y1]) @ d
        near = np.abs(off) <= 3.0
        support = int(near.sum())
        if best is None or support > best[0]:
            best = (support, np.array([x1, y1], float), d)
    if best is None:
        return {"reason": "edge_colour_no_line"}
    # refine: Huber line through the edge pixels within 3 px, repeat once
    _, p, d = best
    for _ in range(2):
        n = np.array([-d[1], d[0]])
        near = np.abs((E - p) @ n) <= 3.0
        if near.sum() < 10:
            break
        vx, vy, x0, y0 = cv2.fitLine(E[near].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        d = np.array([vx, vy], float)
        if d[1] < 0:
            d = -d
        p = np.array([x0, y0], float)
    n = np.array([-d[1], d[0]])
    near = np.abs((E - p) @ n) <= 3.0
    pix = E[near]
    t = (pix - p) @ d
    # keep the connected stretch: drop the farthest outliers along the line
    if len(pix) < 10:
        return {"reason": "edge_colour_no_line"}
    contrast, sign_frac = _contrast(g, pix, d)
    return {"p0": p + d * float(t.min()), "p1": p + d * float(t.max()), "pixels": pix,
            "support_px": float(len(pix)), "contrast": contrast, "sign_frac": sign_frac,
            "angle_deg": float(np.degrees(np.arctan2(d[0], d[1])))}


def _contrast(g: np.ndarray, pix: np.ndarray, d: np.ndarray) -> Tuple[float, float]:
    """Grey step across the line: median over the line of (mean of the strip 5..15 px on one side minus
    the mean of the strip on the other), and the share of samples with the majority sign (the sides
    must differ the same way along the whole line; a printed line or a shadow edge flips)."""
    n = np.array([-d[1], d[0]])
    H, W = g.shape
    sel = pix[:: max(1, len(pix) // 300)]
    offs = np.arange(5.0, 15.1, 2.5)

    def side(sign):
        q = np.clip(np.rint(sel[:, None, :] + sign * offs[None, :, None] * n).astype(int), [0, 0], [W - 1, H - 1])
        return g[q[..., 1], q[..., 0]].astype(float).mean(axis=1)
    diff = side(+1) - side(-1)
    sgn = np.sign(diff)
    frac = float(max((sgn > 0).mean(), (sgn < 0).mean()))
    return float(abs(np.median(diff))), frac


def crease_colour(frame: Frame, arm: ArmModel, plane: PlaneResult, params: DetectParams) -> EdgeResult:
    res = EdgeResult(ok=False, method="crease_colour")
    if plane.n is None:
        res.reasons.append("edge_needs_top_plane")
        return res
    band, ref = _band_mask(frame, arm, plane, params)
    if ref is None or not band.any():
        res.reasons.append("edge_colour_band_not_visible")
        return res
    ln = find_line_px(frame.gray, band, frame.tool_full, ref, params)
    if "reason" in ln:
        res.reasons.append(ln["reason"])
        return res
    uv = ln["pixels"]
    dirs = frame.pixel_dirs_world(uv)
    Pw = ray_plane(frame.origin, dirs, plane.n, plane.d)
    okp = np.isfinite(Pw).all(axis=1)
    loc = arm.to_local(Pw[okp])[:, :2]
    res.n_points = len(loc)
    if len(loc) < params.edge_min_points:
        res.reasons.append("edge_colour_no_line")
        return res
    fit = robust_line_2d(loc[:, 0], loc[:, 1], params.edge_line_thr_m, np.random.default_rng(params.seed + 3))
    if fit is None:
        res.reasons.append("edge_colour_no_line")
        return res
    c0, m, mask, rms = fit
    res.c0, res.slope, res.rms_m = c0, m, rms
    res.pts_local, res.inlier_mask = loc, mask
    res.n_inliers = int(mask.sum())
    res.span_m = float(np.ptp(loc[mask, 0])) if res.n_inliers else 0.0
    res.angle_deg = float(np.degrees(np.abs(np.arctan(m))))
    res.detail = {"support_px": round(ln["support_px"], 1), "contrast": round(ln["contrast"], 1),
                  "sign_frac": round(ln["sign_frac"], 2)}
    if ln["support_px"] < params.crease_min_support_px or res.span_m < params.crease_min_span_m:
        res.reasons.append("edge_colour_span_short")
    if ln["contrast"] < params.crease_min_contrast or ln["sign_frac"] < params.crease_min_sign_frac:
        res.reasons.append("edge_colour_low_contrast")
    if abs(c0) > params.edge_half_window_m:
        res.reasons.append("edge_outside_window")
    if not (res.angle_deg <= params.edge_max_angle_deg):
        res.reasons.append("edge_angle_mismatch")
    if res.n_inliers / max(len(loc), 1) < params.edge_min_inlier_frac:
        res.reasons.append("edge_low_inlier_fraction")
    if not (rms <= params.edge_max_rms_m):
        res.reasons.append("edge_rms_high")
    res.reasons = list(dict.fromkeys(res.reasons))
    res.ok = not res.reasons
    return res


# ------------------------------------------------------------------------------ combine
def _brief(e: EdgeResult) -> dict:
    d = {"ok": e.ok, "reasons": list(e.reasons)}
    if np.isfinite(e.c0):
        d.update({"c0_mm": round(e.c0 * 1000, 3), "yaw_deg": round(e.yaw_deg, 3),
                  "span_mm": round(e.span_m * 1000, 1), "rms_mm": round(e.rms_m * 1000, 3),
                  "inliers": e.n_inliers})
    if e.detail:
        d.update(e.detail)
    return d


def detect_edge_crease(frame: Frame, arm: ArmModel, plane: PlaneResult, params: DetectParams
                       ) -> Tuple[EdgeResult, Optional[SidePlaneResult]]:
    """Depth and colour crease lines combined (see the module docstring). Never raises."""
    try:
        dep, side = crease_depth(frame, arm, plane, params)
    except _ERRORS as exc:
        dep, side = EdgeResult(ok=False, method="crease_depth"), None
        dep.reasons.append("edge_crease_internal_error:%s" % type(exc).__name__)
    try:
        col = crease_colour(frame, arm, plane, params)
    except _ERRORS as exc:
        col = EdgeResult(ok=False, method="crease_colour")
        col.reasons.append("edge_crease_internal_error:%s" % type(exc).__name__)
    detail = {"depth": _brief(dep), "colour": _brief(col), "agree": None}
    both_lines = np.isfinite(dep.c0) and np.isfinite(col.c0)
    if both_lines:
        a_ref = float(np.median(col.pts_local[col.inlier_mask, 0])) if col.inlier_mask is not None \
            and col.inlier_mask.any() else 0.0
        dc = (dep.c0 + dep.slope * a_ref - (col.c0 + col.slope * a_ref)) * 1000.0
        dyaw = dep.yaw_deg - col.yaw_deg
        detail["dc_mm"] = round(float(dc), 3)
        detail["dyaw_deg"] = round(float(dyaw), 3)
        detail["a_ref_mm"] = round(a_ref * 1000, 1)
        if dep.ok and col.ok:
            detail["agree"] = bool(abs(dc) <= params.crease_agree_c_mm and abs(dyaw) <= params.crease_agree_yaw_deg)
    out = EdgeResult(ok=False, method="crease_depth", c0=dep.c0, slope=dep.slope, rms_m=dep.rms_m,
                     n_points=dep.n_points, n_inliers=dep.n_inliers, span_m=dep.span_m,
                     angle_deg=dep.angle_deg, detail=detail)
    if not dep.ok:
        out.reasons = list(dep.reasons)
        if col.ok:
            out.notes.append("edge_colour_line_found_but_not_used")
        return out, side
    if col.ok and detail["agree"] is False:
        out.reasons = ["edge_methods_disagree"]
        return out, side
    if not col.ok:
        out.notes.append("edge_colour_not_confirmed")
    out.ok = True
    return out, side


def detect_edge_auto(frame: Frame, arm: ArmModel, plane: PlaneResult, params: DetectParams
                     ) -> Tuple[EdgeResult, Optional[SidePlaneResult]]:
    """Choose the edge method (DetectParams.edge_method). Returns (edge, side plane or None when it
    was not fitted on the way)."""
    mode = params.edge_method
    floor = None
    if mode in ("auto", "floor"):
        floor = detect_edge(frame, arm, plane, params)
        if floor.ok or mode == "floor":
            return floor, None
    edge, side = detect_edge_crease(frame, arm, plane, params)
    if not edge.ok and floor is not None:
        edge.reasons = list(dict.fromkeys(list(floor.reasons) + list(edge.reasons)))
        edge.n_lines = floor.n_lines
    return edge, side
