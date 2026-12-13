"""Combine the detector steps into one Measurement (delta vs the snapshot model, quality, reasons).

Delta = measured - model crossing, in the model cut basis [along, across (+ out of the carton),
normal] in mm, plus delta_yaw_deg = angle of the measured edge direction in the top plane relative
to the model along axis (positive = turning toward +across, i.e. outward, as it advances).

The measured crossing M is the point of the measured edge at the measured seam position (so a
yawed carton is compared at the seam, as the cut sees it). When the seam is not found, M is the
measured edge at the model's along position and delta_along is None.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from .camera import CameraError, CameraModel
from .crease import detect_edge_auto
from .detect import (DetectParams, EdgeResult, Frame, PlaneResult, SeamResult, SidePlaneResult,
                     check_view, detect_seam, edge_frame, fit_side_plane, fit_top_plane,
                     lift_to_plane)
from .blade_tip import BladeTip, blade_tip_world, check_blade
from .geom import is_valid_T, transform_points
from .model import ArmModel
from .sideview import SideView, detect_side_view, tip_vs_carton, view_angle_deg

MAX_PAIR_DT_S = 0.040
# a top chain that REJECTED the frame because colour and depth contradict each other is not a "could not see
# it" failure: the side view (depth only, no colour cross-check) must not overrule it
NO_SIDE_FALLBACK_REASONS = {"edge_methods_disagree"}


@dataclass
class TipVsSeam:
    along_mm: Optional[float]
    inward_from_edge_mm: float        # + = inside the carton, - = outside the edge
    below_top_mm: float               # + = below the measured top plane

    def to_dict(self) -> dict:
        return {"along_mm": _r(self.along_mm), "inward_from_edge_mm": _r(self.inward_from_edge_mm),
                "below_top_mm": _r(self.below_top_mm)}


@dataclass
class Measurement:
    arm: str
    ok: bool = False                  # top plane AND edge ok (delta across/normal/yaw valid)
    seam_ok: bool = False
    reasons: List[str] = field(default_factory=list)
    delta_mm: List[Optional[float]] = field(default_factory=lambda: [None, None, None])
    delta_yaw_deg: Optional[float] = None
    tip_vs_seam: Optional[TipVsSeam] = None
    plane: Optional[PlaneResult] = None
    edge: Optional[EdgeResult] = None
    seam: Optional[SeamResult] = None
    side: Optional[SidePlaneResult] = None
    view_mode: str = "top"            # which chain produced the result: "top" (top face) | "side" (side face)
    sideview: Optional[SideView] = None
    tip_vs_carton: Optional[dict] = None
    # the knife tip the numbers above refer to: "tcp" (URDF xeg32_tool_tip via TF, the default) or "blade_calib"
    # (the calibrated visible blade apex, side_cut_blade_tip/v1); the *_tcp blocks then keep the TCP-based values
    tip_source: str = "tcp"
    tip_vs_seam_tcp: Optional[TipVsSeam] = None
    tip_vs_carton_tcp: Optional[dict] = None
    blade_check: Optional[dict] = None
    tip_world: Optional[np.ndarray] = None       # for the overlay: the tip the numbers refer to
    tcp_world: Optional[np.ndarray] = None       # for the overlay: the URDF TCP (grey marker) when a blade is used
    view: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    # geometry for overlays (world frame)
    measured_crossing: Optional[np.ndarray] = None
    edge_O: Optional[np.ndarray] = None
    edge_d: Optional[np.ndarray] = None
    edge_u_out: Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        return {
            "arm": self.arm, "across_convention": "outward", "ok": self.ok, "seam_ok": self.seam_ok,
            "reasons": list(self.reasons),
            "delta_mm": {"along": _r(self.delta_mm[0]), "across": _r(self.delta_mm[1]),
                         "normal": _r(self.delta_mm[2])},
            "delta_yaw_deg": _r(self.delta_yaw_deg, 3),
            "tip_vs_seam": None if self.tip_vs_seam is None else self.tip_vs_seam.to_dict(),
            # what tip_vs_seam.below_top_mm / tip_vs_carton below_* are measured from: "face_edge" (side view:
            # the lower border of the top-flap corrugation strip, ~3-6 mm under the real top) or "top_edge"
            "height_reference": "face_edge" if self.view_mode == "side" else "top_edge",
            "quality": {"plane": None if self.plane is None else self.plane.to_dict(),
                        "edge": None if self.edge is None else self.edge.to_dict(),
                        "seam": None if self.seam is None else self.seam.to_dict(),
                        "side_plane": None if self.side is None else self.side.to_dict(),
                        "view_mode": self.view_mode,
                        "side_view": None if self.sideview is None else self.sideview.to_dict()},
            "tip_vs_carton": self.tip_vs_carton,
            "tip_source": self.tip_source,
            "tip_vs_carton_tcp": self.tip_vs_carton_tcp,
            "tip_vs_seam_tcp": None if self.tip_vs_seam_tcp is None else self.tip_vs_seam_tcp.to_dict(),
            "blade_check": self.blade_check,
            "view": self.view, "meta": self.meta,
        }

    @property
    def flags(self) -> List[str]:
        return list(self.reasons)


def _r(x, nd=2):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


def check_pair(color_stamp_s: Optional[float], depth_stamp_s: Optional[float],
               max_dt_s: float = MAX_PAIR_DT_S) -> List[str]:
    """Reasons ([] = fine) for an unusable colour/depth pair by stamps."""
    if color_stamp_s is None or depth_stamp_s is None:
        return []
    if not (np.isfinite(color_stamp_s) and np.isfinite(depth_stamp_s)):
        return ["stale_pair"]
    return [] if abs(color_stamp_s - depth_stamp_s) <= max_dt_s else ["stale_pair"]


def _fail(m: Measurement, *reasons: str) -> Measurement:
    for r in reasons:
        if r not in m.reasons:
            m.reasons.append(r)
    m.ok = False
    return m


def measure(color_rgb: np.ndarray, depth: np.ndarray, cam: CameraModel, T_wo, arm: ArmModel,
            params: Optional[DetectParams] = None, tip_world=None,
            color_stamp_s: Optional[float] = None, depth_stamp_s: Optional[float] = None,
            tool_polygon_px=None, meta: Optional[dict] = None, with_side_plane: bool = True,
            tool_mask: Optional[np.ndarray] = None, tool_mask_kind: str = "static_polygon",
            blade_tip: Optional[BladeTip] = None, face_plane_hint=None) -> Measurement:
    """Run the whole chain. Never raises on bad data; returns ok=False with reasons instead.

    tip_world is the URDF TCP. With a blade calibration (blade_tip) the tip of tip_vs_carton / tip_vs_seam is the
    calibrated blade apex (T_world_optical @ p_cam, tip_source "blade_calib") and the TCP-based values are kept in
    tip_vs_carton_tcp / tip_vs_seam_tcp; without one nothing changes (tip_source "tcp").

    face_plane_hint: optional (n, d) world-frame face plane of the previous frame; only the side-view chain uses it
    (warm-started face fit, DetectParams.sv_plane_warm_start). None = as before."""
    params = params or DetectParams()
    m = Measurement(arm=arm.arm, meta=dict(meta or {}))
    m.meta.setdefault("across_convention", "outward")
    m.meta["tool_mask"] = tool_mask_kind if tool_mask is not None else "static_polygon"
    if blade_tip is not None:
        m.tip_source = "blade_calib"
        m.meta["blade_tip"] = blade_tip.to_meta()
    try:
        res = _measure(m, color_rgb, depth, cam, T_wo, arm, params, tip_world, color_stamp_s,
                       depth_stamp_s, tool_polygon_px, with_side_plane, tool_mask, blade_tip, face_plane_hint)
        if blade_tip is not None and res.blade_check is None:
            _blade_after_early_failure(res, color_rgb, cam, T_wo, tip_world, blade_tip)
        return res
    except (CameraError, ValueError, FloatingPointError, np.linalg.LinAlgError, cv2.error) as exc:
        return _fail(m, "internal_error:%s:%s" % (type(exc).__name__, str(exc)[:120]))


def _measure(m, color_rgb, depth, cam, T_wo, arm, params, tip_world, color_stamp_s, depth_stamp_s,
             tool_polygon_px, with_side_plane, tool_mask=None, blade_tip=None, face_plane_hint=None):
    reasons = check_pair(color_stamp_s, depth_stamp_s)
    if reasons:
        return _fail(m, *reasons)
    if not is_valid_T(T_wo):
        return _fail(m, "non_finite_transform")
    T_wo = np.asarray(T_wo, dtype=float)
    if (not isinstance(color_rgb, np.ndarray) or not isinstance(depth, np.ndarray)
            or color_rgb.ndim != 3 or color_rgb.shape[2] != 3
            or color_rgb.shape[:2] != depth.shape or depth.shape != (cam.height, cam.width)):
        return _fail(m, "size_mismatch")
    if color_rgb.dtype != np.uint8:
        return _fail(m, "size_mismatch")
    if not np.any(depth > 0):
        return _fail(m, "no_depth")
    view_ok, view_reasons, view = check_view(cam, T_wo, arm, params)
    m.view = view
    if not view_ok:
        return _fail(m, *view_reasons)
    frame = Frame(color_rgb, depth, cam, T_wo, params, tool_polygon_px, tool_mask)
    # the tip the chains measure from: the TCP, or the calibrated blade apex (the TCP then goes to *_tcp)
    tcp = tip_world
    blade_w, chk = None, None
    if blade_tip is not None:
        blade_w = blade_tip_world(T_wo, blade_tip)
        uv = cam.project(np.asarray(blade_tip.p_cam_m, dtype=float).reshape(1, 3))[0]
        chk = check_blade(color_rgb, blade_tip, uv)
        tip_world = blade_w
    angle = view_angle_deg(T_wo, arm)
    m.view["view_angle_deg"] = round(angle, 1)
    mode = params.view_mode if params.view_mode in ("auto", "top", "side") else "auto"
    # auto: the top-face chain first (the look-down view), the side-view chain when it fails; from
    # sv_side_first_view_angle_deg on (camera looking horizontally at the face) like side. side: the
    # other way round (side face first). A failing chain's reasons are kept only for the chain that matters.
    # edge_method="floor" is the pre-2026-11-11 chain (floor-drop edge only): no crease edge, no side view.
    if mode == "auto" and params.edge_method != "floor" and angle >= params.sv_side_first_view_angle_deg:
        mode = "side"                     # near-horizontal view: the face is the reliable surface
    order = ["side", "top"] if mode == "side" else ["top"] if (mode == "top" or params.edge_method == "floor") \
        else ["top", "side"]
    tried = []
    for kind in order:
        cand = Measurement(arm=m.arm, meta=dict(m.meta), view=dict(m.view))
        if kind == "top":
            _top_chain(cand, frame, arm, params, tip_world, with_side_plane, tcp if blade_w is not None else None)
        else:
            _side_chain(cand, frame, arm, params, tip_world, with_side_plane, tcp if blade_w is not None else None,
                        face_plane_hint)
        cand.view_mode = kind
        tried.append(cand)
        if cand.ok or (kind == "top" and set(cand.reasons) & NO_SIDE_FALLBACK_REASONS):
            break
    res = tried[-1]
    if not res.ok:
        res = tried[0]
        # a grazing view: the side chain's reasons matter as much as the top chain's
        if len(tried) > 1 and (angle >= params.sv_min_view_angle_deg or mode == "side"):
            for r in tried[1].reasons:
                if r not in res.reasons:
                    res.reasons.append(r)
            if res.sideview is None:
                res.sideview = tried[1].sideview
        elif len(tried) > 1 and res.sideview is None and tried[1].sideview is not None:
            res.sideview = tried[1].sideview
    elif len(tried) > 1:
        # the side chain rescued a failing top chain: keep why the top chain failed
        res.meta[f"{tried[0].view_mode}_chain_reasons"] = list(tried[0].reasons)
    if blade_w is not None:
        _apply_blade(res, blade_w, tcp, chk)
    return res


def _blade_after_early_failure(res: Measurement, color_rgb, cam, T_wo, tcp, blade_tip: BladeTip) -> None:
    """A measurement that failed before the chains (no carton in view, bad pair, ...) still reports the blade
    check when the image and the transform are usable; it has no tip values either way."""
    if (not is_valid_T(T_wo) or not isinstance(color_rgb, np.ndarray) or color_rgb.ndim != 3
            or color_rgb.shape[:2] != (cam.height, cam.width) or color_rgb.dtype != np.uint8):
        return
    uv = cam.project(np.asarray(blade_tip.p_cam_m, dtype=float).reshape(1, 3))[0]
    _apply_blade(res, blade_tip_world(np.asarray(T_wo, dtype=float), blade_tip), tcp,
                 check_blade(color_rgb, blade_tip, uv))


def _apply_blade(res: Measurement, blade_w, tcp, chk: dict) -> None:
    """Record the blade check; a confidently moved blade (holder knocked) withdraws the blade-based tip values,
    an unreadable check (glare/occlusion) keeps them and only adds an info flag."""
    res.tip_source = "blade_calib"
    res.blade_check = chk
    res.tip_world = np.asarray(blade_w, dtype=float)
    res.tcp_world = None if tcp is None else np.asarray(tcp, dtype=float)
    if chk["status"] == "moved":
        flag = "blade_moved"
        res.tip_vs_carton, res.tip_vs_seam = None, None
        res.meta["tip_blocked"] = "blade_moved"
    elif chk["status"] == "unreadable":
        flag = "blade_check_unreadable"
    else:
        return
    if flag not in res.reasons:
        res.reasons.append(flag)


def _top_chain(m, frame, arm, params, tip_world, with_side_plane, tcp_world=None):
    """The look-down chain: top plane, cut-side edge (floor drop / crease), seam. Fills m, returns m."""
    plane = fit_top_plane(frame, arm, params)
    m.plane = plane
    if not plane.ok:
        return _fail(m, *plane.reasons)
    edge, side = detect_edge_auto(frame, arm, plane, params)   # floor-drop edge; crease edge only as fallback
    m.edge = edge
    seam = detect_seam(frame, arm, plane, edge, params)
    m.seam = seam
    if with_side_plane:
        m.side = side if side is not None else fit_side_plane(frame, arm, plane, edge, params)
    if not edge.ok:
        return _fail(m, *edge.reasons)
    m.reasons.extend(r for r in edge.notes if r not in m.reasons)
    O, d, u_out, _ = edge_frame(arm, plane, edge)
    m.edge_O, m.edge_d, m.edge_u_out = O, d, u_out
    if seam.ok:
        M = O + seam.a_m * d
        m.seam_ok = True
    else:
        M = O
        m.reasons.extend(r for r in seam.reasons if r not in m.reasons)
    m.measured_crossing = M
    loc = arm.to_local(M)
    # the lifted crossing sits on the measured plane, so its h is the plane height change at M
    m.delta_mm = [(loc[0] * 1000.0) if m.seam_ok else None, loc[1] * 1000.0, loc[2] * 1000.0]
    m.delta_yaw_deg = float(np.degrees(np.arctan2(d @ arm.across, d @ arm.along)))
    if tip_world is not None:
        tip = np.asarray(tip_world, dtype=float).reshape(3)
        if np.all(np.isfinite(tip)):
            m.tip_vs_seam, m.tip_vs_carton = _top_tip_blocks(arm, tip, M, d, u_out, plane.n, m.seam_ok)
        else:
            m.reasons.append("non_finite_tip")
    if tcp_world is not None:
        tcp = np.asarray(tcp_world, dtype=float).reshape(3)
        if np.all(np.isfinite(tcp)):
            m.tip_vs_seam_tcp, m.tip_vs_carton_tcp = _top_tip_blocks(arm, tcp, M, d, u_out, plane.n, m.seam_ok)
    m.ok = True
    return m


def _top_tip_blocks(arm, tip, M, d, u_out, n_plane, seam_ok):
    """tip_vs_seam and, in the carton terms of the side view, tip_vs_carton for the top chain (the face is
    vertical: the standoff in front of it is the distance outside the measured edge); no corner is measured."""
    tvs = tip_vs_crossing(tip, M, d, u_out, n_plane, seam_ok)
    tc = tip_vs_carton(arm, tip, None)
    tc["measured"] = {"standoff_mm": _r(-tvs.inward_from_edge_mm), "below_top_edge_mm": _r(tvs.below_top_mm),
                      "from_corner_mm": None, "from_corner_reason": "corner_not_measured_top_view",
                      "source": "top_edge", "height_reference": "top_edge"}
    return tvs, tc


def _side_tip_blocks(arm, tip, sv):
    tc = tip_vs_carton(arm, tip, sv)
    mm = tc["measured"]
    tvs = None
    if mm is not None and mm["standoff_mm"] is not None and mm["below_top_edge_mm"] is not None:
        # tip_vs_seam keeps its conventions: + inward (here: minus the standoff in front of the face),
        # + below the top edge
        tvs = TipVsSeam(None, -mm["standoff_mm"], mm["below_top_edge_mm"])
    return tvs, tc


def _side_chain(m, frame, arm, params, tip_world, with_side_plane, tcp_world=None, plane_hint=None):
    """The side-view chain (sideview.py): face plane, top edge as the face boundary, vertical corner."""
    tip = None
    if tip_world is not None:
        tip = np.asarray(tip_world, dtype=float).reshape(3)
        if not np.all(np.isfinite(tip)):
            m.reasons.append("non_finite_tip")
            tip = None
    sv = detect_side_view(frame, arm, params, tip, plane_hint=plane_hint)
    m.sideview = sv
    f, e = sv.face, sv.edge
    if f is not None and f.n is not None:
        # the face plays the role of the plane in the generic fields (view_mode says which plane it is)
        m.plane = PlaneResult(ok=f.ok, reasons=list(f.reasons), n=f.n, d=f.d, inliers=f.inliers,
                              candidates=f.candidates, inlier_frac=f.inlier_frac, rms_m=f.rms_m,
                              normal_dev_deg=f.normal_dev_deg, inlier_uv=f.inlier_uv)
        if with_side_plane:
            m.side = SidePlaneResult(ok=f.ok, reasons=list(f.reasons), n=f.n, d=f.d, inliers=f.inliers,
                                     rms_m=f.rms_m, a_span_m=f.a_span_m)
    if not sv.ok:
        if e is not None:
            m.edge = EdgeResult(ok=False, reasons=list(e.reasons), n_lines=e.n_lines, n_points=e.n_points,
                                n_inliers=e.n_inliers, span_m=e.span_m, rms_m=e.rms_m, angle_deg=e.angle_deg,
                                method="side_face_boundary")
        return _fail(m, *sv.reasons)
    yaw = np.radians(sv.yaw_deg)
    m.edge = EdgeResult(ok=True, c0=sv.d_across_m, slope=float(np.tan(yaw)), n_lines=e.n_lines,
                        n_points=e.n_points, n_inliers=e.n_inliers, span_m=e.span_m, rms_m=e.rms_m,
                        angle_deg=e.angle_deg, method="side_face_boundary")
    m.edge_O, m.edge_d = e.O, e.d
    # in-face unit vector pointing up the face (toward the top edge); the overlay does not use it
    m.edge_u_out = arm.normal
    m.measured_crossing = e.O
    d_along = sv.d_along_m
    # the tape seam (on the top face, seen grazing): only with the face-derived plane / edge frame
    seam = _side_view_seam(frame, arm, params, sv)
    m.seam = seam
    if seam is not None and seam.ok:
        plane_t, edge_t = _top_plane_from(arm, sv), _edge_from(sv)
        O_t, dd, _, _ = edge_frame(arm, plane_t, edge_t)
        M = O_t + seam.a_m * dd
        m.seam_ok = True
        m.measured_crossing = M
        d_along = float(arm.to_local(M)[0])
    elif seam is not None:
        m.reasons.extend(r for r in seam.reasons if r not in m.reasons)
    m.delta_mm = [None if d_along is None else d_along * 1000.0, sv.d_across_m * 1000.0, sv.d_normal_m * 1000.0]
    m.delta_yaw_deg = float(sv.yaw_deg)
    if sv.corner is not None and not sv.corner.ok:
        m.reasons.extend(r for r in sv.corner.reasons if r not in m.reasons)
    if tip is not None:
        m.tip_vs_seam, m.tip_vs_carton = _side_tip_blocks(arm, tip, sv)
    if tcp_world is not None:
        tcp = np.asarray(tcp_world, dtype=float).reshape(3)
        if np.all(np.isfinite(tcp)):
            m.tip_vs_seam_tcp, m.tip_vs_carton_tcp = _side_tip_blocks(arm, tcp, sv)
    m.ok = True
    return m


def _top_plane_from(arm: ArmModel, sv: SideView) -> PlaneResult:
    """The top plane implied by the side view: model normal through the measured top edge."""
    n = arm.normal
    d = float((arm.S + sv.d_normal_m * arm.normal) @ n)
    return PlaneResult(ok=True, n=n, d=d)


def _edge_from(sv: SideView) -> EdgeResult:
    return EdgeResult(ok=True, c0=sv.d_across_m, slope=float(np.tan(np.radians(sv.yaw_deg))),
                      method="side_face_boundary")


def _side_view_seam(frame, arm, params, sv: SideView) -> Optional[SeamResult]:
    """Tape-seam search in the top-face patch behind the measured edge. The top face is only grazing in
    this view, so the patch is a stretched, low-resolution look at it: the result is accepted only
    through the same confidence gates as the look-down seam and flagged by the edge frame."""
    if not params.sv_seam_enabled:
        return None
    try:
        res = detect_seam(frame, arm, _top_plane_from(arm, sv), _edge_from(sv), params)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, cv2.error):
        return None
    res.frame = "side_view_model_top"
    if res.ok and res.confidence < params.sv_seam_min_conf:
        # a candidate, but not trusted at this grazing view: keep the numbers (quality.seam), do not use it
        res.ok = False
        res.reasons = ["seam_low_confidence_side_view"]
    return res


def tip_vs_crossing(tip: np.ndarray, M: np.ndarray, d: np.ndarray, u_out: np.ndarray,
                    n_plane: np.ndarray, seam_ok: bool) -> TipVsSeam:
    """Knife tip relative to the measured crossing, in the measured cut basis."""
    v = tip - M
    return TipVsSeam(float(v @ d) * 1000.0 if seam_ok else None,
                     -float(v @ u_out) * 1000.0, -float(v @ n_plane) * 1000.0)


def agree(m1: Measurement, m2: Measurement, tol_mm: float = 1.0) -> bool:
    """Two-frame agreement of the across/normal deltas (and along when both have it)."""
    if not (m1.ok and m2.ok):
        return False
    for a, b in zip(m1.delta_mm, m2.delta_mm):
        if a is None or b is None:
            continue
        if abs(a - b) > tol_mm:
            return False
    return True
