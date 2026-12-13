"""Side-view detection: the carton's printed SIDE face is seen almost head-on (left arm approach pose).

At the side-cut approach stop the knife-holder camera looks horizontally into the cut-side face of the
carton and sees the top face only at a grazing angle, so the top-plane fit of `detect.py` fails. Here
everything is measured from the side face instead (all lengths metres; (a, c, h) = the model cut basis
of `ArmModel`: along, across (+ out of the carton), normal (up)):

1. Face plane: RANSAC + LSQ on the depth points within `sv_roi_c_half` of the model face and
   `sv_roi_h_min..max` below the model top edge (inset `sv_roi_a_inset` from the model corners, tool
   mask applied), with the model `across` as the normal prior. Gives the face offset (delta across) and
   the face yaw (from the normal). With a plane hint (the previous frame's face plane, `sv_plane_warm_start`)
   the RANSAC is skipped: the hint's inliers plus the same two LSQ refits, falling back to the RANSAC when
   the hint fits too few points.
2. Top edge: scanlines in the image along the projected model "up" direction, from the face outward.
   Per scanline the LAST run of face-plane inliers ends at the edge; where the grazing top face follows
   with valid depth, its linear deviation ramp is extrapolated back to zero (as `detect._ramp_crossing`
   does for the look-down view); otherwise the boundary is between the last valid face pixel and the
   first non-face pixel. Boundary pixel rays are intersected with the face plane and a robust 3D line is
   fitted (height of the edge -> delta normal).
   The ramp refinement is off by default (`sv_ramp_enabled`, 2026-11-16): the edge is then the boundary
   between the last face-plane pixel and the first non-face pixel. On the real carton this is the lower
   border of the exposed top-flap corrugation strip, i.e. the FACE EDGE, ~3-6 mm under the real top
   surface; every "below edge" number is relative to it (`height_reference: face_edge`).
3. Vertical corner (opt-in, `sv_corner_enabled`, off by default since 2026-11-16): the same boundary search
   along the face at several depths below the edge, running toward the model corner at the end of the
   edge that projects into view -> delta along.
4. Tip vs carton: standoff in front of the face, height below the top edge, distance from the corner;
   the same numbers from the snapshot model.

Nothing here moves anything; the result is part of the measurement JSON (`quality.side_view`,
`tip_vs_carton`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .geom import angle_deg, ray_plane, ransac_plane, refine_plane_from, robust_line_2d, transform_points, unit
from .model import ArmModel


def _r(x, nd=2):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


def view_angle_deg(T_wo: np.ndarray, arm: ArmModel) -> float:
    """Angle between the optical axis and the direction into the top face (-model normal): 0 = looking
    straight down at the top face, 90 = looking horizontally (top face grazing)."""
    axis = np.asarray(T_wo, dtype=float)[:3, 2]
    return angle_deg(axis, -arm.normal)


# ------------------------------------------------------------------------------ results
@dataclass
class FaceResult:
    ok: bool
    reasons: List[str] = field(default_factory=list)
    n: Optional[np.ndarray] = None            # outward unit normal
    d: float = float("nan")                   # n . p = d
    inliers: int = 0
    candidates: int = 0
    inlier_frac: float = 0.0
    rms_m: float = float("nan")
    normal_dev_deg: float = float("nan")
    yaw_deg: float = float("nan")             # + = the face turning toward +across (outward) along +along
    a_span_m: float = 0.0
    inlier_uv: Optional[np.ndarray] = None
    plane_start: str = "ransac"               # "previous": fitted from the previous frame's plane (warm start)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "reasons": list(self.reasons), "inliers": self.inliers,
                "plane_start": self.plane_start,
                "candidates": self.candidates, "inlier_frac": _r(self.inlier_frac, 3),
                "rms_mm": _r(self.rms_m * 1000, 3), "normal_dev_deg": _r(self.normal_dev_deg, 3),
                "yaw_deg": _r(self.yaw_deg, 3), "a_span_mm": _r(self.a_span_m * 1000, 1),
                "normal": None if self.n is None else [round(float(x), 5) for x in self.n]}


@dataclass
class SideEdgeResult:
    ok: bool
    reasons: List[str] = field(default_factory=list)
    n_lines: int = 0
    n_points: int = 0
    n_inliers: int = 0
    n_ramp: int = 0                           # scanlines refined with the grazing top-face ramp
    span_m: float = 0.0
    rms_m: float = float("nan")
    angle_deg: float = float("nan")           # 3D direction vs the model along
    h0: float = float("nan")                  # edge height at a = 0 relative to the model top edge
    slope: float = float("nan")               # dh/da
    pts_ah: Optional[np.ndarray] = None       # (n, 2) edge points (a, h)
    pts_uv: Optional[np.ndarray] = None       # (n, 2) boundary pixels
    inlier_mask: Optional[np.ndarray] = None
    O: Optional[np.ndarray] = None            # world point of the edge at model a = 0 (on the face plane)
    d: Optional[np.ndarray] = None            # unit direction of the edge (3D)
    skipped: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "reasons": list(self.reasons), "lines": self.n_lines,
                "points": self.n_points, "inliers": self.n_inliers, "ramp_lines": self.n_ramp,
                "span_mm": _r(self.span_m * 1000, 1), "rms_mm": _r(self.rms_m * 1000, 3),
                "angle_deg": _r(self.angle_deg, 3), "h0_mm": _r(self.h0 * 1000, 3),
                "slope_deg": _r(np.degrees(np.arctan(self.slope)), 3) if np.isfinite(self.slope) else None,
                "skipped": dict(self.skipped)}


@dataclass
class CornerResult:
    ok: bool
    reasons: List[str] = field(default_factory=list)
    end: str = ""                             # "back" (a min) or "front" (a max): the model edge end used
    a_model_m: float = float("nan")
    a_meas_m: float = float("nan")
    delta_along_m: float = float("nan")       # measured - model, along the model along axis
    n_rows: int = 0
    rms_m: float = float("nan")
    pts_world: Optional[np.ndarray] = None
    pts_uv: Optional[np.ndarray] = None
    skipped: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "reasons": list(self.reasons), "end": self.end, "rows": self.n_rows,
                "a_model_mm": _r(self.a_model_m * 1000, 2), "a_meas_mm": _r(self.a_meas_m * 1000, 2),
                "delta_along_mm": _r(self.delta_along_m * 1000, 2), "rms_mm": _r(self.rms_m * 1000, 3),
                "skipped": dict(self.skipped)}


@dataclass
class SideView:
    ok: bool = False                          # face plane AND edge ok (the corner is optional)
    reasons: List[str] = field(default_factory=list)
    face: Optional[FaceResult] = None
    edge: Optional[SideEdgeResult] = None
    corner: Optional[CornerResult] = None
    d_across_m: float = float("nan")          # face offset along `across` at the measured edge height
    d_normal_m: float = float("nan")          # measured edge height vs the model top edge at a = 0
    yaw_deg: float = float("nan")
    d_along_m: Optional[float] = None         # from the corner when found

    def to_dict(self) -> dict:
        return {"ok": self.ok, "reasons": list(self.reasons),
                "face": None if self.face is None else self.face.to_dict(),
                "edge": None if self.edge is None else self.edge.to_dict(),
                "corner": None if self.corner is None else self.corner.to_dict()}


# ------------------------------------------------------------------------------ helpers
def face_yaw_deg(arm: ArmModel, n: np.ndarray) -> float:
    """Yaw of the face (horizontal in-face direction) about the model normal, + toward +across."""
    dh = np.cross(arm.normal, n)
    dh = dh - (dh @ arm.normal) * arm.normal
    if np.linalg.norm(dh) < 1e-9:
        return float("nan")
    dh = unit(dh)
    if dh @ arm.along < 0:
        dh = -dh
    return float(np.degrees(np.arctan2(dh @ arm.across, dh @ arm.along)))


def _lift_to_face(arm: ArmModel, n: np.ndarray, d: float, a, h) -> np.ndarray:
    """World points of the face plane with model-local (a, h): moved along `across` onto the plane."""
    a = np.asarray(a, dtype=float)
    h = np.asarray(h, dtype=float)
    Q = arm.S + a[..., None] * arm.along + h[..., None] * arm.normal
    k = (d - Q @ n) / (n @ arm.across)
    return Q + k[..., None] * arm.across


def _line_px(cam, T_ow, P0: np.ndarray, P1: np.ndarray, step_px: float):
    """Pixel samples of the straight 3D segment P0 -> P1 (both in world), at ~step_px spacing."""
    pc = transform_points(T_ow, np.stack([P0, P1]))
    if not np.all(pc[:, 2] > 0.01):
        return None
    uv = cam.project(pc)
    if not np.isfinite(uv).all():
        return None
    ln = float(np.linalg.norm(uv[1] - uv[0]))
    if ln < 8 or ln > 6000:
        return None
    n = int(ln / step_px)
    s = np.linspace(0.0, 1.0, n + 1)
    return uv[0][None, :] + s[:, None] * (uv[1] - uv[0])[None, :]


def _lines_px(cam, T_ow, arm: ArmModel, a_vals: np.ndarray, below_m: float, above_m: float, step_px: float):
    """_line_px for the vertical scanlines at every a in a_vals (E - below*normal -> E + above*normal), with one
    transform + projection of all end points. -> list of (n,2) pixel samples or None (not visible)."""
    if not len(a_vals):
        return []
    E = arm.S + a_vals[:, None] * arm.along
    P0, P1 = E - below_m * arm.normal, E + above_m * arm.normal
    pc = transform_points(T_ow, np.stack([P0, P1], axis=1).reshape(-1, 3))
    uv_all = cam.project(pc).reshape(-1, 2, 2)
    pc = pc.reshape(-1, 2, 3)
    out = []
    for k in range(len(a_vals)):
        uv = uv_all[k]
        if not np.all(pc[k, :, 2] > 0.01) or not np.isfinite(uv).all():
            out.append(None)
            continue
        ln = float(np.linalg.norm(uv[1] - uv[0]))
        if ln < 8 or ln > 6000:
            out.append(None)
            continue
        n = int(ln / step_px)
        s = np.linspace(0.0, 1.0, n + 1)
        out.append(uv[0][None, :] + s[:, None] * (uv[1] - uv[0])[None, :])
    return out


def _split(arrays, sizes):
    """Split each array of a tuple at the cumulative sizes -> list of per-part tuples."""
    cuts = np.cumsum(sizes)[:-1]
    parts = [np.split(a, cuts) for a in arrays]
    return list(zip(*parts))


def _sample_line(frame, uv: np.ndarray, n: np.ndarray, d: float):
    """Per sample: signed face-plane distance (NaN: no depth / tool), tool flag, out-of-image flag."""
    cam = frame.cam
    oob = ~cam.in_image(uv, margin=1)
    tool = np.zeros(len(uv), bool)
    inside = ~oob
    if inside.any():
        tool[inside] = frame.tool_at(uv[inside])
    z = np.full(len(uv), np.nan)
    ok = inside & ~tool
    if ok.any():
        z[ok] = cam.sample_depth(frame.depth, uv[ok])
    good = np.isfinite(z) & (z >= frame.params.min_range_m * 0.5) & (z <= 3.0)
    dist = np.full(len(uv), np.nan)
    if good.any():
        pc = cam.points_from_pixels(uv[good], z[good])
        dist[good] = transform_points(frame.T_wo, pc) @ n - d
    return dist, tool, oob


def _runs(mask: np.ndarray, max_gap: int, min_len: int, min_count: int):
    """Runs of True separated by gaps of at most max_gap; (start, end) of runs with enough members."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = np.r_[idx[0], idx[cut + 1]]
    ends = np.r_[idx[cut], idx[-1]]
    out = []
    for s, e in zip(starts, ends):
        cnt = int(mask[s:e + 1].sum())
        if e - s + 1 >= min_len and cnt >= min_count:
            out.append((int(s), int(e)))
    return out


def _boundary(dist: np.ndarray, tool: np.ndarray, oob: np.ndarray, p, occl_px: Optional[int] = None) -> tuple:
    """Boundary of the face-plane inliers along one scanline running from inside the face outward.

    -> (position (float sample index) or None, kind 'ramp'|'last' or a skip reason).
    """
    with np.errstate(invalid="ignore"):
        inl = np.isfinite(dist) & (np.abs(dist) <= p.sv_on_plane_m)
    occl_px = p.sv_occl_px if occl_px is None else occl_px
    runs = _runs(inl, p.sv_gap_px, p.sv_min_run_px, p.sv_min_run_count)
    if not runs:
        if tool.mean() >= 0.4:
            return None, "occluded"
        return None, ("out_of_image" if oob.mean() >= 0.4 else "no_face")
    s, e = runs[-1]
    n = len(dist)
    w = slice(e + 1, min(n, e + 1 + occl_px))
    if tool[w].any():
        return None, "occluded"
    if oob[w].any() or e + 1 >= n:
        return None, "out_of_image"
    if not getattr(p, "sv_ramp_enabled", True):
        return float(e) + 0.5, "last"
    # grazing top-face ramp beyond the last inlier: deviation behind the plane growing with the index
    j = np.arange(e + 1, min(n, e + 1 + p.sv_ramp_reach_px))
    dj = dist[j]
    with np.errstate(invalid="ignore"):
        sel = np.isfinite(dj) & (dj <= -p.sv_on_plane_m) & (dj >= -p.sv_ramp_max_dev_m)
    if sel.sum() >= p.sv_ramp_min_pts:
        x, y = j[sel].astype(float), dj[sel]
        xm, ym = x.mean(), y.mean()
        sxx = ((x - xm) ** 2).sum()
        if sxx > 1e-9:
            b = ((x - xm) * (y - ym)).sum() / sxx
            if b < 0:
                pos = xm - ym / b
                if e - p.sv_ramp_back_px <= pos <= e + p.sv_ramp_fwd_px:
                    return float(pos), "ramp"
    return float(e) + 0.5, "last"


def _px_to_world_on_plane(frame, uv: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    dirs = frame.pixel_dirs_world(uv)
    return ray_plane(frame.origin, dirs, n, d)


# ------------------------------------------------------------------------------ 1. face plane
def fit_face_plane(frame, arm: ArmModel, params, plane_hint=None) -> FaceResult:
    res = FaceResult(ok=False)
    a_lo, a_hi = arm.edge_extent_a()
    # The ROI test runs only on valid, non-tool points (the full-grid version tested every pixel, ~4 ms):
    # a cheap |across| pre-filter with a 1 um margin (a superset of the exact test), then the exact
    # to_local and the same comparisons on the survivors. Same points, same values, same row-major order
    # as before (2026-11-18, outcome-neutral: identical on the saved real frames).
    W = frame.valid.shape[1]
    flat = np.flatnonzero(frame.valid & ~frame.tool)
    Pf = frame.P_w.reshape(-1, 3)[flat]
    keep = np.abs((Pf - arm.S) @ arm.across) <= params.sv_roi_c_half_m + 1e-6
    flat, Pf = flat[keep], Pf[keep]
    L = arm.to_local(Pf)
    a, c, h = L[:, 0], L[:, 1], L[:, 2]
    sel = ((np.abs(c) <= params.sv_roi_c_half_m)
           & (h <= -params.sv_roi_h_min_m) & (h >= -params.sv_roi_h_max_m)
           & (a >= a_lo + params.sv_roi_a_inset_m) & (a <= a_hi - params.sv_roi_a_inset_m))
    idx = np.divmod(flat[sel], W)                    # (rows, cols) like np.nonzero on the grid
    a = a[sel]
    res.candidates = len(idx[0])
    if res.candidates < 3:
        res.reasons.append("side_plane_insufficient_points")
        return res
    P = Pf[sel]
    out = None
    if plane_hint is not None and getattr(params, "sv_plane_warm_start", True):
        out = refine_plane_from(P, arm.across, params.sv_plane_thr_m, plane_hint[0], plane_hint[1],
                                getattr(params, "sv_plane_warm_min_frac", 0.60),
                                max_angle_deg=params.sv_plane_max_normal_dev_deg + 10.0)
        if out is not None:
            res.plane_start = "previous"
    if out is None:
        out = ransac_plane(P, arm.across, params.sv_plane_thr_m, np.random.default_rng(params.seed + 7),
                           params.sv_plane_iters, max_angle_deg=params.sv_plane_max_normal_dev_deg + 10.0)
    if out is None:
        res.reasons.append("side_plane_insufficient_points")
        return res
    n, d, mask = out
    res.n, res.d = n, d
    res.inliers = int(mask.sum())
    res.inlier_frac = res.inliers / res.candidates
    res.rms_m = float(np.sqrt(np.mean((P[mask] @ n - d) ** 2)))
    res.normal_dev_deg = angle_deg(n, arm.across)
    res.yaw_deg = face_yaw_deg(arm, n)
    ia = a[mask]
    res.a_span_m = float(np.percentile(ia, 98) - np.percentile(ia, 2)) if len(ia) > 10 else 0.0
    sub = np.nonzero(mask)[0]
    if len(sub) > 2000:
        sub = np.random.default_rng(1).choice(sub, 2000, replace=False)
    res.inlier_uv = np.stack([idx[1][sub] * frame.stride, idx[0][sub] * frame.stride], axis=1).astype(float)
    if res.inliers < params.sv_plane_min_inliers or res.a_span_m < params.sv_plane_min_a_span_m:
        res.reasons.append("side_plane_insufficient_points")
    if res.inlier_frac < params.sv_plane_min_inlier_frac:
        res.reasons.append("side_plane_low_inlier_fraction")
    if not (res.rms_m <= params.sv_plane_max_rms_m):
        res.reasons.append("side_plane_rms_high")
    if not (res.normal_dev_deg <= params.sv_plane_max_normal_dev_deg):
        res.reasons.append("side_plane_normal_mismatch")
    res.ok = not res.reasons
    return res


# ------------------------------------------------------------------------------ 2. top edge
def detect_side_edge(frame, arm: ArmModel, face: FaceResult, params) -> SideEdgeResult:
    res = SideEdgeResult(ok=False)
    if face.n is None:
        res.reasons.append("side_edge_needs_face")
        return res
    cam, T_ow = frame.cam, frame.T_ow
    a_lo, a_hi = arm.edge_extent_a()
    a_vals = np.arange(a_lo + params.sv_roi_a_inset_m, a_hi - params.sv_roi_a_inset_m + 1e-9,
                       params.sv_line_step_m)
    skipped = {}
    pts_uv, pts_w, kinds = [], [], []
    # all scanlines at once (one projection / depth lookup / back-projection for every sample; per sample the
    # same arithmetic as _line_px + _sample_line line by line, ~3x faster)
    lines = _lines_px(cam, T_ow, arm, a_vals, params.sv_up_below_m, params.sv_up_above_m, 1.0)
    valid_lines = [uv for uv in lines if uv is not None]
    sampled = iter(_split(_sample_line(frame, np.concatenate(valid_lines), face.n, face.d),
                          [len(uv) for uv in valid_lines]) if valid_lines else [])
    for uv in lines:
        if uv is None:
            skipped["not_visible"] = skipped.get("not_visible", 0) + 1
            continue
        dist, tool, oob = next(sampled)
        pos, kind = _boundary(dist, tool, oob, params)
        if pos is None:
            skipped[kind] = skipped.get(kind, 0) + 1
            continue
        i0 = int(np.floor(pos))
        i0 = min(max(i0, 0), len(uv) - 2)
        f = pos - i0
        pts_uv.append(uv[i0] * (1 - f) + uv[i0 + 1] * f)
        kinds.append(kind)
    res.n_lines = len(a_vals)
    res.skipped = skipped
    if not pts_uv:
        res.reasons.append("side_edge_insufficient_points")
        return res
    pts_uv = np.array(pts_uv)
    Pw = _px_to_world_on_plane(frame, pts_uv, face.n, face.d)
    ok = np.isfinite(Pw).all(axis=1)
    Pw, pts_uv, kinds = Pw[ok], pts_uv[ok], np.array(kinds)[ok]
    res.n_points = len(Pw)
    if len(Pw) < params.sv_edge_min_points:
        res.reasons.append("side_edge_insufficient_points")
        return res
    L = arm.to_local(Pw)
    ah = L[:, [0, 2]]
    fit = robust_line_2d(ah[:, 0], ah[:, 1], params.sv_edge_line_thr_m,
                         np.random.default_rng(params.seed + 11))
    if fit is None:
        res.reasons.append("side_edge_insufficient_points")
        return res
    h0, m, mask, rms = fit
    res.h0, res.slope, res.rms_m = h0, m, rms
    res.pts_ah, res.pts_uv, res.inlier_mask = ah, pts_uv, mask
    res.n_inliers = int(mask.sum())
    res.n_ramp = int((kinds[mask] == "ramp").sum())
    res.span_m = float(np.ptp(ah[mask, 0])) if res.n_inliers else 0.0
    O = _lift_to_face(arm, face.n, face.d, 0.0, h0)
    P1 = _lift_to_face(arm, face.n, face.d, 1.0, h0 + m)
    res.O, res.d = O, unit(P1 - O)
    res.angle_deg = angle_deg(res.d, arm.along)
    if res.span_m < params.sv_edge_min_span_m:
        res.reasons.append("side_edge_span_short")
    if res.n_inliers / len(Pw) < params.sv_edge_min_inlier_frac:
        res.reasons.append("side_edge_low_inlier_fraction")
    if not (rms <= params.sv_edge_max_rms_m):
        res.reasons.append("side_edge_rms_high")
    if not (res.angle_deg <= params.sv_edge_max_angle_deg):
        res.reasons.append("side_edge_angle_mismatch")
    res.ok = not res.reasons
    return res


# ------------------------------------------------------------------------------ 3. vertical corner
def detect_corner(frame, arm: ArmModel, face: FaceResult, edge: SideEdgeResult, params,
                  tip_world=None) -> CornerResult:
    """Corner of the carton at the end of the cut-side edge that projects into view."""
    res = CornerResult(ok=False)
    if face.n is None or edge.O is None:
        res.reasons.append("corner_needs_edge")
        return res
    cam, T_ow = frame.cam, frame.T_ow
    a_lo, a_hi = arm.edge_extent_a()
    ends = [("back", a_lo, -1.0), ("front", a_hi, +1.0)]
    # an end is "in view" when its model corner, a little below the top edge, projects into the image
    cand = []
    for name, a_e, sgn in ends:
        P = _lift_to_face(arm, face.n, face.d, a_e, edge.h0 + edge.slope * a_e - 0.03)
        pc = transform_points(T_ow, P[None])
        uv = cam.project(pc)
        inview = bool(cam.in_image(uv, margin=params.sv_corner_view_margin_px)[0]
                      and params.min_range_m <= pc[0, 2] <= params.max_range_m)
        cand.append((name, a_e, sgn, inview))
    vis = [c for c in cand if c[3]]
    if not vis:
        res.reasons.append("corner_not_in_view")
        return res
    if len(vis) > 1 and tip_world is not None and np.all(np.isfinite(tip_world)):
        a_tip = arm.to_local(np.asarray(tip_world, dtype=float))[0]
        vis.sort(key=lambda c: abs(c[1] - a_tip))
    name, a_e, sgn, _ = vis[0]
    res.end, res.a_model_m = name, a_e
    skipped = {}
    pts_w, pts_uv = [], []
    for depth_below in params.sv_corner_rows_m:
        h_row = lambda a: edge.h0 + edge.slope * a - depth_below   # noqa: E731
        a_in, a_out = a_e - sgn * params.sv_corner_inside_m, a_e + sgn * params.sv_corner_beyond_m
        P0 = _lift_to_face(arm, face.n, face.d, a_in, h_row(a_in))
        P1 = _lift_to_face(arm, face.n, face.d, a_out, h_row(a_out))
        uv = _line_px(cam, T_ow, P0, P1, 1.0)
        if uv is None:
            skipped["not_visible"] = skipped.get("not_visible", 0) + 1
            continue
        dist, tool, oob = _sample_line(frame, uv, face.n, face.d)
        pos, kind = _boundary(dist, tool, oob, params, params.sv_corner_occl_px)
        if pos is None:
            skipped[kind] = skipped.get(kind, 0) + 1
            continue
        i0 = min(max(int(np.floor(pos)), 0), len(uv) - 2)
        f = pos - i0
        u = uv[i0] * (1 - f) + uv[i0 + 1] * f
        pts_uv.append(u)
    res.skipped = skipped
    if not pts_uv:
        res.reasons.append(_corner_reason(skipped, params))
        return res
    pts_uv = np.array(pts_uv)
    Pw = _px_to_world_on_plane(frame, pts_uv, face.n, face.d)
    ok = np.isfinite(Pw).all(axis=1)
    Pw, pts_uv = Pw[ok], pts_uv[ok]
    res.n_rows = len(Pw)
    if len(Pw) < params.sv_corner_min_rows:
        res.reasons.append(_corner_reason(skipped, params) if len(Pw) == 0 else "corner_not_found")
        return res
    a_meas = arm.to_local(Pw)[:, 0]
    # the corner is a vertical line: keep the largest group of rows that agree within the tolerance
    srt = np.sort(a_meas)
    best_lo, best_n = srt[0], 0
    for v in srt:
        cnt = int(((a_meas >= v) & (a_meas <= v + 2 * params.sv_corner_row_tol_m)).sum())
        if cnt > best_n:
            best_lo, best_n = v, cnt
    keep = (a_meas >= best_lo) & (a_meas <= best_lo + 2 * params.sv_corner_row_tol_m)
    if keep.sum() < params.sv_corner_min_rows:
        res.reasons.append("corner_inconsistent")
        return res
    res.a_meas_m = float(np.mean(a_meas[keep]))
    res.rms_m = float(np.sqrt(np.mean((a_meas[keep] - res.a_meas_m) ** 2)))
    res.n_rows = int(keep.sum())
    res.pts_world, res.pts_uv = Pw[keep], pts_uv[keep]
    res.delta_along_m = res.a_meas_m - a_e
    if abs(res.delta_along_m) > params.sv_corner_max_shift_m:
        res.reasons.append("corner_shift_implausible")
        return res
    res.ok = True
    return res


def _corner_reason(skipped: dict, params) -> str:
    n = sum(skipped.values())
    if n and skipped.get("occluded", 0) >= n / 2:
        return "corner_occluded"
    if n and (skipped.get("out_of_image", 0) + skipped.get("not_visible", 0)) >= n / 2:
        return "corner_not_in_view"
    return "corner_not_found"


# ------------------------------------------------------------------------------ whole chain
def detect_side_view(frame, arm: ArmModel, params, tip_world=None, plane_hint=None) -> SideView:
    sv = SideView()
    sv.face = fit_face_plane(frame, arm, params, plane_hint)
    if not sv.face.ok:
        sv.reasons.extend(sv.face.reasons)
        return sv
    sv.edge = detect_side_edge(frame, arm, sv.face, params)
    if not sv.edge.ok:
        sv.reasons.extend(sv.edge.reasons)
        return sv
    e, f = sv.edge, sv.face
    sv.d_normal_m = e.h0
    # face offset along `across` at the measured edge height (a = 0)
    Q = arm.S + e.h0 * arm.normal
    sv.d_across_m = float((f.d - Q @ f.n) / (f.n @ arm.across))
    sv.yaw_deg = f.yaw_deg
    sv.corner = detect_corner(frame, arm, f, e, params, tip_world) if params.sv_corner_enabled else None
    if sv.corner is not None and sv.corner.ok:
        sv.d_along_m = sv.corner.delta_along_m
    vals = [sv.d_across_m, sv.d_normal_m, sv.yaw_deg]
    if not np.all(np.isfinite(vals)):
        sv.reasons.append("side_non_finite")
        return sv
    sv.ok = True
    return sv


# ------------------------------------------------------------------------------ tip vs carton
def tip_vs_carton(arm: ArmModel, tip, sv: Optional[SideView], corner_end: Optional[str] = None) -> dict:
    """Knife tip relative to the carton: standoff in front of the face, height below the top edge and
    distance from the corner along the edge (+ = inside the carton edge, - = beyond the corner), for the
    measured carton and, for comparison, the snapshot model. mm; None where not measurable."""
    tip = np.asarray(tip, dtype=float).reshape(3)
    a_t, c_t, h_t = arm.to_local(tip)
    a_lo, a_hi = arm.edge_extent_a()
    out = {"model": {"standoff_mm": _r(c_t * 1000), "below_top_edge_mm": _r(-h_t * 1000)}, "measured": None,
           "corner_end": None}
    # the model corner nearest to the tip along the edge
    end = corner_end or ("back" if abs(a_t - a_lo) <= abs(a_t - a_hi) else "front")
    a_e = a_lo if end == "back" else a_hi
    inside = (a_t - a_e) if end == "back" else (a_e - a_t)
    out["model"]["from_corner_mm"] = _r(inside * 1000)
    out["corner_end"] = end
    if sv is None or not sv.ok:
        return out
    f, e = sv.face, sv.edge
    below = _r((e.h0 + e.slope * a_t - h_t) * 1000)
    # height reference: the measured edge is the FACE EDGE = the lower border of the exposed top-flap
    # corrugation strip, ~3-6 mm under the real top surface (per carton type). below_top_edge_mm keeps its
    # old name for compatibility; below_face_edge_mm is the same number under its honest name.
    m = {"standoff_mm": _r((tip @ f.n - f.d) * 1000), "below_top_edge_mm": below, "below_face_edge_mm": below,
         "height_reference": "face_edge", "from_corner_mm": None}
    cr = sv.corner
    if cr is None:
        m["from_corner_reason"] = "corner_disabled"
    if cr is not None and cr.ok:
        m["from_corner_mm"] = _r(((a_t - cr.a_meas_m) if cr.end == "back" else (cr.a_meas_m - a_t)) * 1000)
        out["corner_end"] = cr.end
        # the model number for the corner that was actually measured
        a_e2 = a_lo if cr.end == "back" else a_hi
        out["model"]["from_corner_mm"] = _r(((a_t - a_e2) if cr.end == "back" else (a_e2 - a_t)) * 1000)
    elif cr is not None:
        m["from_corner_reason"] = cr.reasons[0] if cr.reasons else "corner_not_found"
    out["measured"] = m
    return out
