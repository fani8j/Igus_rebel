"""Pure (ROS-free) geometry of the cut-inspection views: snapshot -> end faces / top seam -> camera poses.

Frame: the snapshot frame is the dual cell's `world` (= the LEFT arm's base_link, see src/side_cut_vision/side_cut_vision/model.py).

Which face belongs to which arm (same rule as the dual stack, side_cut_vision.model.ARM_FACE and the coordinator):
  LEFT  arm: LEFT  end face, top edge back_left  -> front_left,  crossing the seam at seam_start
  RIGHT arm: RIGHT end face, top edge back_right -> front_right, crossing the seam at seam_end
The face is the vertical plane through that top edge; its outward normal is the in-plane direction from the carton centre to the
crossing point (for the 2026-11 snapshots: left = +y, right = -y).  The "tape line" of an end face is taken as the top edge of the
face (full back->front length, the arm's side cut runs along the middle part of it) plus a band `roi_depth` below it, because the
position of the tape across the face is not in the snapshot.

Image convention: optical frame (x right, y down, z forward).  The knife enters from the right of the 1280x800 colour image
(calib.DEFAULT_TOOL_POLYGON_PX); views are first sought with the whole region of interest left of KNIFE_FREE_U of the width.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

# ----------------------------------------------------------------------------------------------------------- constants
DEFAULT_K = np.array([[626.0, 0, 640.0], [0, 626.0, 400.0], [0, 0, 1.0]])   # Gemini 305 colour 1280x800 fallback (mock / no camera_info)
DEFAULT_SIZE = (1280, 800)
KNIFE_POLYGON_PX = [(905, 305), (1135, 285), (1135, 150), (1280, 110), (1280, 730), (1135, 730), (1135, 530), (905, 490)]
KNIFE_FREE_U = 0.70           # preferred: region of interest left of this fraction of the image width
IMAGE_MARGIN = 0.10           # the line must stay 10 % of width/height away from every image border
SEAM_BAND_HALF_M = 0.03       # half width of the tape band around the seam that must be in view
SNAPSHOT_SCHEMA = "box_h_cut_snapshot/v1"
CORNER_KEYS = ("back_left", "back_right", "front_right", "front_left")
ARM_FACE = {"left": ("back_left", "front_left", "seam_start"), "right": ("back_right", "front_right", "seam_end")}
ARM_FACE_NAME = {"left": "left_face", "right": "right_face"}
LINE_OF_VIEW = {"face": None, "seam": "top_seam"}      # face views -> "<arm>_face", seam views -> "top_seam"
TAPE_HALF_SPAN_M = 0.06       # tape close-ups: the edge from crossing-60 mm to crossing+60 mm (clamped to the edge)
TAPE_BAND_BELOW_M = 0.04      # ... plus this band below the edge on the face
TAPE_TOP_BAND_M = 0.03        # tape_top: ... plus this band of the TOP surface inward from the edge (flap separation)
TAPE_TILTS = {"tape_front": (0.0, 10.0, 20.0), "tape_top": (40.0, 50.0, 60.0)}
TAPE_DEFAULT_DISTANCE_M = 0.17     # 2026-11-19 mock: at 0.20-0.26 m the 120 mm region was only ~25 % of the image width
TAPE_DIST_OFFSETS = (0.0, -0.02, 0.03, 0.06)        # first-pass distance offsets of the close-ups (never below CLOSE_UP_MIN_DIST_M)
TAPE_DIST_OFFSETS_2ND = (-0.01, 0.01, 0.02, 0.04, 0.08, 0.12)   # second (wider) pass of the close-ups, with rolls up to +-25 deg
TAPE_DIST_BAND_M = 0.03       # close-up poses up to nominal + this count as 'close' when ranking feasible poses
TAPE_MIN_DISTANCE_M = 0.15
CLOSE_UP_MIN_DIST_M = 0.15    # generate_candidates(min_dist_m=...) for the close-ups
SCENE_GATE_INSET_M = 0.015    # scene gate: the 4 top corners are shrunk this far inwards
SCENE_GATE_TOL_M = 0.020
SCENE_GATE_MIN_WITHIN = 0.85  # >= 85 % of the valid pixels within +-20 mm of the snapshot top plane
SCENE_GATE_CLOSER_M = 0.040
SCENE_GATE_MAX_CLOSER = 0.02  # <= 2 % of the valid pixels more than 40 mm CLOSER than the plane (hands / arm above the carton)
SCENE_GATE_MIN_VALID_PX = 500
SCENE_RING_NEAR_M = 0.010     # edge ring: the band 10-40 mm OUTSIDE each top edge (in the top plane) must show no carton top
SCENE_RING_FAR_M = 0.040
SCENE_RING_MAX_ON_PLANE = 0.25
SCENE_RING_MIN_VALID_PX = 100
ALIGNMENT_FACE_OFFSET_M = 0.015   # face views: the alignment samples are taken this far BELOW the edge (the edge itself is a depth discontinuity)
ALIGNMENT_WARN_MM = 25.0
PAIRING_TOL_M = 0.005         # before/after: reuse the joint goals when no corner moved more than this


class GeometryError(ValueError):
    pass


# ----------------------------------------------------------------------------------------------------------- transforms
def make_T(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, float).reshape(3)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        raise GeometryError("zero-length vector")
    return v / n


def quat_to_R(q) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R: np.ndarray) -> List[float]:
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()
    if q[3] < 0:
        q = -q
    return [float(v) for v in q]


def rot_about(axis_unit: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    k = np.asarray(axis_unit, float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


# ----------------------------------------------------------------------------------------------------------- hand-eye mount
@dataclass
class Mount:
    T_link6_optical: np.ndarray
    path: str
    sha256: str
    status: str                 # yaml status, or "seed_from_left_UNCALIBRATED"
    nominal: bool               # True: no hand-eye exists for this camera (right arm): the left calibration is used as a seed
    note: str = ""

    def to_meta(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "status": self.status, "nominal": self.nominal, "note": self.note,
                "T_link6_optical": self.T_link6_optical.tolist()}


def load_mount(path: str, nominal: bool = False, note: str = "") -> Mount:
    """wrist_handeye/v1 result.yaml (xyz + quat_xyzw, or xyz + rpy)."""
    try:
        with open(path, "rb") as f:
            raw = f.read()
        y = yaml.safe_load(raw)
    except OSError as exc:
        raise GeometryError(f"cannot read hand-eye file {path}: {exc}") from exc
    if not isinstance(y, dict) or "xyz" not in y:
        raise GeometryError(f"{path} is not a wrist_handeye result (no xyz)")
    xyz = np.asarray(y["xyz"], float).reshape(3)
    if "quat_xyzw" in y:
        R = quat_to_R(np.asarray(y["quat_xyzw"], float).reshape(4))
    elif "rpy" in y:
        from scipy.spatial.transform import Rotation
        R = Rotation.from_euler("xyz", np.asarray(y["rpy"], float).reshape(3)).as_matrix()
    else:
        raise GeometryError(f"{path}: neither quat_xyzw nor rpy")
    if not (np.all(np.isfinite(xyz)) and np.all(np.isfinite(R))):
        raise GeometryError(f"{path}: non-finite mount")
    status = "seed_from_left_UNCALIBRATED" if nominal else str(y.get("status", "unknown"))
    return Mount(make_T(R, xyz), path, hashlib.sha256(raw).hexdigest(), status, nominal, note)


# ----------------------------------------------------------------------------------------------------------- snapshot / box
@dataclass
class Box:
    snapshot_id: str
    frame_id: str
    stamp_ns: Optional[int]
    pts: Dict[str, np.ndarray]
    normal: np.ndarray
    support_depth: Optional[float]
    raw: dict = field(repr=False, default_factory=dict)

    @property
    def centre(self) -> np.ndarray:
        return np.mean([self.pts[k] for k in CORNER_KEYS], axis=0)


def _pt(d: dict, key: str) -> np.ndarray:
    v = d.get(key)
    try:
        a = np.array([float(v["x"]), float(v["y"]), float(v["z"])])
    except (TypeError, KeyError, ValueError) as exc:
        raise GeometryError(f"snapshot is missing a valid '{key}' (x/y/z)") from exc
    if not np.all(np.isfinite(a)):
        raise GeometryError(f"snapshot '{key}' is not finite")
    return a


def parse_snapshot(d: dict) -> Box:
    if not isinstance(d, dict) or d.get("schema") != SNAPSHOT_SCHEMA:
        raise GeometryError(f"unexpected snapshot schema {d.get('schema') if isinstance(d, dict) else type(d)}")
    pts = {k: _pt(d, k) for k in set(CORNER_KEYS) | {"seam_start", "seam_end"}}
    n = _pt(d, "surface_normal")
    if abs(np.linalg.norm(n) - 1.0) > 0.05:
        raise GeometryError("snapshot surface_normal is not unit length")
    n = unit(n)
    if n[2] < 0.5:
        raise GeometryError(f"snapshot surface_normal {n.round(3).tolist()} does not point up (+z of world)")
    sd = d.get("support_depth_below_top_m")
    sd = float(sd) if isinstance(sd, (int, float)) and math.isfinite(sd) and sd > 0 else None
    st = d.get("acquisition_stamp_ns")
    return Box(str(d.get("snapshot_id", "")), str(d.get("frame_id", "")), int(st) if isinstance(st, (int, float)) else None,
               pts, n, sd, d)


def load_snapshot(path: str) -> Box:
    try:
        with open(path) as f:
            return parse_snapshot(json.load(f))
    except (OSError, json.JSONDecodeError) as exc:
        raise GeometryError(f"cannot read snapshot {path}: {exc}") from exc


def box_primitive(box: Box, height_param_m: float = 0.20, height_max_m: float = 2.0, padding_m: float = 0.01) -> dict:
    """Collision box exactly as the H-cut executor builds `detected_carton` (width = |back_right-back_left|, depth =
    |front_left-back_left|, height = snapshot support depth if within [height_param, height_max] else height_param), plus
    `padding_m` on the footprint sides.  Returns {center, size, quat_xyzw, height_source}."""
    n = box.normal
    p = box.pts
    x_axis = unit(_proj(p["seam_end"] - p["seam_start"], n))
    y_axis = unit(np.cross(n, x_axis))
    width = (np.linalg.norm(p["back_right"] - p["back_left"]) + np.linalg.norm(p["front_right"] - p["front_left"])) / 2
    depth = (np.linalg.norm(p["front_left"] - p["back_left"]) + np.linalg.norm(p["front_right"] - p["back_right"])) / 2
    h, src = height_param_m, "parameter"
    if box.support_depth is not None and height_param_m <= box.support_depth <= height_max_m:
        h, src = box.support_depth, "snapshot"
    top_centre = box.centre
    R = np.column_stack([x_axis, y_axis, n])
    return {"center": (top_centre - n * h / 2).tolist(), "size": [float(width + 2 * padding_m), float(depth + 2 * padding_m), float(h)],
            "quat_xyzw": R_to_quat(R), "height_source": src}


def _proj(v, n):
    return v - float(np.dot(v, n)) * n


def corner_motion_mm(a: Box, b: Box) -> float:
    return float(max(np.linalg.norm(a.pts[k] - b.pts[k]) for k in CORNER_KEYS) * 1000.0)


def same_box(a: Box, b: Box, tol_m: float = PAIRING_TOL_M) -> Tuple[bool, float]:
    """before/after pairing: True when no top corner moved more than tol_m.  Returns (same, max corner motion in mm)."""
    mm = corner_motion_mm(a, b)
    return mm < tol_m * 1000.0, mm


# ----------------------------------------------------------------------------------------------------------- faces and lines
@dataclass
class Face:
    arm: str
    back: np.ndarray
    front: np.ndarray
    crossing: np.ndarray        # the seam point on the edge (seam_start for left, seam_end for right)
    outward: np.ndarray         # unit, horizontal-ish (in the top plane), out of the carton
    along: np.ndarray           # unit, back -> front, in the top plane
    up: np.ndarray              # the snapshot normal
    length: float

    @property
    def mid(self) -> np.ndarray:
        return (self.back + self.front) / 2


def face_geometry(box: Box, arm: str) -> Face:
    if arm not in ARM_FACE:
        raise GeometryError(f"unknown arm {arm!r}")
    bk, fk, ck = ARM_FACE[arm]
    back, front, cross = box.pts[bk], box.pts[fk], box.pts[ck]
    n = box.normal
    edge = _proj(front - back, n)
    if np.linalg.norm(edge) < 0.05:
        raise GeometryError(f"degenerate {arm} edge ({np.linalg.norm(edge) * 1000:.0f} mm)")
    along = unit(edge)
    e = unit(front - back)
    S = back + float((cross - back) @ e) * e
    out = _proj(S - box.centre, n)
    out = out - float(out @ along) * along                       # exactly perpendicular to the edge
    if np.linalg.norm(out) < 0.05:
        raise GeometryError(f"cannot tell the outward side of the {arm} face")
    return Face(arm, back, front, S, unit(out), along, n, float(np.linalg.norm(front - back)))


@dataclass
class ViewSpec:
    name: str                       # left_face, left_top_seam_1, right_face, ...
    arm: str                        # arm that takes the picture
    line: str                       # truth line: left_face | right_face | top_seam
    kind: str                       # face | seam
    roi: np.ndarray                 # (N,3) world points that must be inside the image margin
    line_pts: np.ndarray            # (M,3) samples along the tape line (knife check, projection overlay)
    target: np.ndarray              # look-at point
    view_dir: np.ndarray            # unit, from the target towards the camera at zero tilt
    along: np.ndarray               # unit, direction of the line (image x axis reference)
    span_mm: Tuple[float, float]    # covered stretch of the line, mm from the reference end
    line_len_mm: float
    tilts_deg: Tuple[float, ...]    # candidate elevations / tilts
    tilt_dir: np.ndarray            # horizontal unit vector the tilt leans towards (kind "observer": the snapshot normal = elevation axis)
    note: str = ""
    extra: dict = field(default_factory=dict)       # kind "observer": hinge edges, flap length, ROI samples (empty for every other kind)

    def to_meta(self) -> dict:
        m = {"name": self.name, "arm": self.arm, "line": self.line, "kind": self.kind, "span_mm": list(self.span_mm),
             "line_len_mm": self.line_len_mm, "target": self.target.tolist(), "roi": self.roi.tolist(), "note": self.note}
        if self.extra:
            m["extra"] = _jsonable(self.extra)
        return m


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "tolist"):
        return o.tolist()
    return o


def _linspace_pts(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    return np.array([a + (b - a) * t for t in np.linspace(0.0, 1.0, n)])


def face_view(box: Box, arm: str, roi_depth_m: float = 0.05) -> ViewSpec:
    f = face_geometry(box, arm)
    top = np.vstack([f.back, f.front])
    low = top - f.up * roi_depth_m
    roi = np.vstack([top, low[::-1]])
    target = f.mid - f.up * roi_depth_m / 2
    # reference end of the line: for the left face the BACK end of the edge, same for the right face (documented in truth.py)
    return ViewSpec(ARM_FACE_NAME[arm], arm, ARM_FACE_NAME[arm], "face", roi, _linspace_pts(f.back, f.front, 25), target,
                    f.outward, f.along, (0.0, f.length * 1000), f.length * 1000, (0.0, 15.0, 30.0), f.outward,
                    note=f"top edge {ARM_FACE[arm][0]}->{ARM_FACE[arm][1]} + {roi_depth_m * 1000:.0f} mm band below; "
                         f"outward {f.outward.round(3).tolist()}")


def tape_views(box: Box, arm: str) -> List[ViewSpec]:
    """Close-ups of the vertical tape strip where it crosses the knife line (`Face.crossing`): `<arm>_face_tape_front` (nearly face-on, tilts
    0/10/20 deg) and `<arm>_face_tape_top` (looking down onto the edge, tilts 40/50/60 deg; its ROI also holds a 30 mm band of the TOP surface
    inward from the edge).  ROI = the edge from crossing-60 mm to crossing+60 mm (clamped to the edge) + a 40 mm band below it on the face.
    line = `<arm>_face` (the SAME truth line as the full face view), kind "face", extra["close_up"] = "tape_front" | "tape_top";
    span_mm = the covered stretch in mm from the BACK end (same reference as face_view)."""
    f = face_geometry(box, arm)
    s_c = float((f.crossing - f.back) @ f.along)
    s0, s1 = max(0.0, s_c - TAPE_HALF_SPAN_M), min(f.length, s_c + TAPE_HALF_SPAN_M)
    p0, p1 = f.back + f.along * s0, f.back + f.along * s1
    low0, low1 = p0 - f.up * TAPE_BAND_BELOW_M, p1 - f.up * TAPE_BAND_BELOW_M
    out: List[ViewSpec] = []
    for kind in ("tape_front", "tape_top"):
        if kind == "tape_front":
            roi = np.vstack([p0, p1, low1, low0])                    # roi[0] - roi[-1] = the face's up (see _face_up)
            target = (p0 + p1) / 2 - f.up * TAPE_BAND_BELOW_M / 2
        else:
            i0, i1 = p0 - f.outward * TAPE_TOP_BAND_M, p1 - f.outward * TAPE_TOP_BAND_M
            roi = np.vstack([p0, i0, i1, p1, low1, low0])
            target = (p0 + p1) / 2 - f.up * TAPE_BAND_BELOW_M / 2 - f.outward * TAPE_TOP_BAND_M / 2
        out.append(ViewSpec(f"{ARM_FACE_NAME[arm]}_{kind}", arm,
                            ARM_FACE_NAME[arm], "face", roi, _linspace_pts(p0, p1, 25), target, f.outward, f.along,
                            (s0 * 1000, s1 * 1000), f.length * 1000, TAPE_TILTS[kind], f.outward,
                            note=f"tape close-up {kind}: edge {s0 * 1000:.0f}-{s1 * 1000:.0f} mm from the back end (crossing at {s_c * 1000:.0f} mm), "
                                 f"{TAPE_BAND_BELOW_M * 1000:.0f} mm band below the edge"
                                 + (f", {TAPE_TOP_BAND_M * 1000:.0f} mm of the top surface" if kind == "tape_top" else ""),
                            extra={"close_up": kind, "crossing_mm": s_c * 1000}))
    return out


def partial_face_views(v: ViewSpec, fractions: Sequence[float] = (0.8, 0.65, 0.5, 0.35),
                       roi_depth_m: float = 0.05) -> List[ViewSpec]:
    """Operator 2026-11-16: fallback when no camera pose sees the WHOLE face line - sub-stretches of the same line (largest first;
    for each size the centre, then towards each end), same name / line / view direction, span_mm = the covered stretch."""
    if v.kind != "face" or v.extra.get("close_up"):      # a tape close-up is never replaced by a part of the line
        return []
    a, b = v.line_pts[0], v.line_pts[-1]
    L = v.line_len_mm
    up = unit(v.roi[0] - v.roi[-1]) if len(v.roi) >= 4 else np.array([0.0, 0.0, 1.0])
    out: List[ViewSpec] = []
    for fr in fractions:
        for c in (0.5, fr / 2, 1 - fr / 2):
            s0, s1 = max(0.0, c - fr / 2), min(1.0, c + fr / 2)
            p0, p1 = a + (b - a) * s0, a + (b - a) * s1
            top = np.vstack([p0, p1])
            low = top - up * roi_depth_m
            roi = np.vstack([top, low[::-1]])
            target = (p0 + p1) / 2 - up * roi_depth_m / 2
            out.append(ViewSpec(v.name, v.arm, v.line, v.kind, roi, _linspace_pts(p0, p1, 25), target, v.view_dir, v.along,
                                (v.span_mm[0] + s0 * L, v.span_mm[0] + s1 * L), L, v.tilts_deg, v.tilt_dir,
                                note=f"PARTIAL {fr * 100:.0f} % of the line ({s0 * L:.0f}-{s1 * L:.0f} mm); " + v.note))
            if fr >= 0.999:
                break
    return out


def seam_views(box: Box, arm: str, n_shots: int = 1, overlap: float = 0.15) -> List[ViewSpec]:
    """Top-seam views of one arm: n_shots segments of the seam (seam_start -> seam_end) with fractional overlap."""
    s0, s1 = box.pts["seam_start"], box.pts["seam_end"]
    L = float(np.linalg.norm(s1 - s0))
    n = box.normal
    d = unit(_proj(s1 - s0, n))
    across = unit(np.cross(n, d))
    f = face_geometry(box, arm)
    lean = f.outward                    # lean towards the arm's own side: the arm reaches from its end of the seam
    if n_shots == 1:
        fr = [(0.0, 1.0)]
    else:
        w = (1.0 + overlap * (n_shots - 1)) / n_shots
        starts = [i * (1.0 - w) / (n_shots - 1) for i in range(n_shots)]
        fr = [(a, a + w) for a in starts]
    out = []
    for i, (a, b) in enumerate(fr):
        pa, pb = s0 + (s1 - s0) * a, s0 + (s1 - s0) * b
        roi = np.vstack([pa + across * SEAM_BAND_HALF_M, pb + across * SEAM_BAND_HALF_M,
                         pb - across * SEAM_BAND_HALF_M, pa - across * SEAM_BAND_HALF_M])
        out.append(ViewSpec(f"{arm}_top_seam_{i + 1}" if n_shots > 1 else f"{arm}_top_seam_1", arm, "top_seam", "seam", roi,
                            _linspace_pts(pa, pb, 25), (pa + pb) / 2, n, d, (a * L * 1000, b * L * 1000), L * 1000,
                            (0.0, 15.0, 30.0), lean, note=f"seam {a:.2f}-{b:.2f} of seam_start->seam_end ({L * 1000:.0f} mm)"))
    return out


# ----------------------------------------------------------------------------------------------------------- camera model / projection
FOV_SLACK = 1.25      # a point is projected only while its normalised radius is <= FOV_SLACK x the image-corner radius (see radial_limit)


def norm_dist(D) -> np.ndarray:
    """Distortion coefficients exactly as published (any length OpenCV accepts: 4, 5, 8, 12, 14); None / empty -> 5 zeros.  Never truncated:
    the Orbbec driver publishes the 8 coefficients of the rational model (k1,k2,p1,p2,k3,k4,k5,k6) under distortion_model 'plumb_bob'."""
    if D is None:
        return np.zeros(5)
    D = np.asarray(D, float).ravel()
    if D.size == 0:
        return np.zeros(5)
    if D.size not in (4, 5, 8, 12, 14):
        raise ValueError(f"distortion has {D.size} coefficients (OpenCV accepts 4, 5, 8, 12 or 14)")
    return D


_LIMIT_CACHE: Dict[tuple, float] = {}


def radial_limit(K: np.ndarray, D, size=None) -> float:
    """Largest normalised radius sqrt((X/Z)^2+(Y/Z)^2) the camera model is trusted for.  min of (a) FOV_SLACK x the radius of the image border
    (from cv2.undistortPoints with the same K, D) and (b) the end of the monotonic branch of the radial model: the rational model
    r_d = r (1+k1 r^2+k2 r^4+k3 r^6) / (1+k4 r^2+k5 r^4+k6 r^6) folds back (a point far off-axis can land inside the image)."""
    import cv2
    D = norm_dist(D)
    K = np.asarray(K, float)
    W, H = (2 * K[0, 2], 2 * K[1, 2]) if size is None else size
    key = (K.tobytes(), D.tobytes(), float(W), float(H))
    if key in _LIMIT_CACHE:
        return _LIMIT_CACHE[key]
    us, vs = np.linspace(0, W, 41), np.linspace(0, H, 41)
    border = np.array([(u, 0) for u in us] + [(u, H) for u in us] + [(0, v) for v in vs] + [(W, v) for v in vs], np.float64)
    n = cv2.undistortPoints(border.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    r_img = float(np.max(np.hypot(n[:, 0], n[:, 1])))
    r = np.linspace(1e-3, max(4.0, 4 * r_img), 8000)
    k1, k2, k3 = D[0], D[1], (D[4] if D.size >= 5 else 0.0)
    k4, k5, k6 = (D[5], D[6], D[7]) if D.size >= 8 else (0.0, 0.0, 0.0)
    num = 1 + k1 * r**2 + k2 * r**4 + k3 * r**6
    den = 1 + k4 * r**2 + k5 * r**4 + k6 * r**6
    with np.errstate(divide="ignore", invalid="ignore"):
        rd = r * num / den
    bad = ~np.isfinite(rd) | (den <= 1e-3) | (np.diff(rd, prepend=0.0) <= 0)
    r_mono = float(r[np.argmax(bad)]) if bad.any() else np.inf
    lim = min(FOV_SLACK * r_img, r_mono)
    _LIMIT_CACHE[key] = lim
    return lim


def project(T_world_cam: np.ndarray, pts: np.ndarray, K: np.ndarray, D: Optional[np.ndarray] = None, size=None):
    """(pixels (N,2), depth (N,)) of world points, with the FULL distortion D (never truncated); pixels are NaN for points at/behind the
    camera or outside the trusted field of view (radial_limit: no fold-back of the rational model)."""
    import cv2
    D = norm_dist(D)
    pc = (pts - T_world_cam[:3, 3]) @ T_world_cam[:3, :3]
    z = pc[:, 2]
    pix = np.full((len(pts), 2), np.nan)
    ok = z > 1e-3
    if ok.any():
        ok[ok] = np.hypot(pc[ok, 0], pc[ok, 1]) / z[ok] <= radial_limit(K, D, size)
    if ok.any():
        p, _ = cv2.projectPoints(pc[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
        pix[ok] = p.reshape(-1, 2)
    return pix, z


def in_view(T_world_cam, pts, K, D, size, margin=IMAGE_MARGIN, u_max_frac: Optional[float] = None) -> bool:
    pix, z = project(T_world_cam, pts, K, D, size)
    if not np.all(np.isfinite(pix)):
        return False
    W, H = size
    umax = (1 - margin) * W if u_max_frac is None else min((1 - margin) * W, u_max_frac * W)
    return bool(np.all(pix[:, 0] >= margin * W) and np.all(pix[:, 0] <= umax)
                and np.all(pix[:, 1] >= margin * H) and np.all(pix[:, 1] <= (1 - margin) * H))


def knife_overlap_fraction(T_world_cam, line_pts, K, D, polygon=KNIFE_POLYGON_PX, size=DEFAULT_SIZE) -> float:
    """Fraction of the line samples that fall inside the static knife polygon of the image (0 = line fully clear).  The polygon is given
    for a 1280x800 image and scaled to `size`."""
    import cv2
    pix, _ = project(T_world_cam, line_pts, K, D, size)
    poly = (np.array(polygon, np.float32) * (size[0] / DEFAULT_SIZE[0])).reshape(-1, 1, 2)
    inside = [cv2.pointPolygonTest(poly, (float(u), float(v)), False) >= 0 for u, v in pix if np.isfinite(u)]
    return float(np.mean(inside)) if inside else 1.0


def look_at(cam_pos, target, x_ref, roll_deg: float = 0.0) -> np.ndarray:
    z = unit(np.asarray(target, float) - np.asarray(cam_pos, float))
    x0 = _proj(np.asarray(x_ref, float), z)
    if np.linalg.norm(x0) < 1e-6:
        x0 = _proj(np.array([1.0, 0.0, 0.0]), z)
    x0 = unit(x0)
    y0 = np.cross(z, x0)
    R = np.column_stack([x0, y0, z]) @ rot_about(np.array([0.0, 0.0, 1.0]), roll_deg)
    return make_T(R, cam_pos)


@dataclass
class Candidate:
    T_world_cam: np.ndarray
    tilt_deg: float
    dist_m: float
    roll_deg: float
    flip: int                    # +1: image x along the line direction, -1: opposite
    knife_free: bool
    knife_overlap: float
    zone: str                    # "knife_free" (ROI left of KNIFE_FREE_U) or "full"
    prior: float = 0.0           # lower = geometrically preferred
    q: Optional[np.ndarray] = None
    T_world_link6: Optional[np.ndarray] = None


def _recentre(T, roi, K, D, size, u_c, v_c, iters=3):
    """Shift the camera in its own x/y so that the ROI bounding box is centred at (u_c, v_c)."""
    T = T.copy()
    for _ in range(iters):
        pix, z = project(T, roi, K, D)
        if not np.all(np.isfinite(pix)):
            return None
        u0, v0 = (pix[:, 0].min() + pix[:, 0].max()) / 2, (pix[:, 1].min() + pix[:, 1].max()) / 2
        zm = float(np.mean(z))
        T[:3, 3] += T[:3, 0] * (u0 - u_c) * zm / K[0, 0] + T[:3, 1] * (v0 - v_c) * zm / K[1, 1]
    return T


def generate_candidates(v: ViewSpec, K: np.ndarray, D: Optional[np.ndarray], size, dist_m: float = 0.28,
                        dist_offsets=(0.0, -0.04, 0.06), rolls=(0.0, -12.0, 12.0), margin: float = IMAGE_MARGIN,
                        dist_factors_extra: Sequence[float] = (), knife_free_only: bool = False,
                        min_dist_m: float = 0.12) -> List[Candidate]:
    """Camera poses for one view.  Every candidate has the whole ROI inside the margin (re-centred in the knife-free part of the
    image where possible).  Sorted: knife-free first, then small tilt, then nominal distance.
    knife_free_only: never fall back to the "full" zone (the ROI must lie left of KNIFE_FREE_U); min_dist_m: shortest camera distance used
    (tape close-ups: CLOSE_UP_MIN_DIST_M)."""
    W, H = size
    out: List[Candidate] = []
    for tilt in v.tilts_deg:
        th = math.radians(tilt)
        if v.kind == "seam":
            direc = math.cos(th) * v.view_dir + math.sin(th) * v.tilt_dir            # up + lean towards the arm
        elif v.kind == "observer":
            direc = math.cos(th) * v.view_dir + math.sin(th) * v.tilt_dir            # horizontal (azimuth-rotated) + elevation about the normal
        else:
            direc = math.cos(th) * v.view_dir + math.sin(th) * _face_up(v)           # outward + elevation
        direc = unit(direc)
        for off in list(dist_offsets) + list(dist_factors_extra):
            d = dist_m + off
            if d < min_dist_m:
                continue
            for flip in ((1,) if v.kind == "observer" else (1, -1)):                 # an observer image is never upside down
                for roll in rolls:
                    pos = v.target + d * direc
                    T0 = look_at(pos, v.target, flip * v.along, roll)
                    for zone, ufrac in (("knife_free", KNIFE_FREE_U), ("full", None)):
                        if knife_free_only and zone != "knife_free":
                            continue
                        u_hi = (1 - margin) * W if ufrac is None else min(ufrac * W, (1 - margin) * W)
                        u_c, v_c = (margin * W + u_hi) / 2, H / 2
                        T = _recentre(T0, v.roi, K, D, size, u_c, v_c)
                        if T is None or not in_view(T, v.roi, K, D, size, margin, ufrac):
                            continue
                        ov = knife_overlap_fraction(T, v.line_pts, K, D, size=size)
                        c = Candidate(T, float(tilt), float(d), float(roll), flip, ov == 0.0, ov, zone)
                        c.prior = (0.0 if zone == "knife_free" else 10.0) + ov * 20 + tilt / 30.0 + abs(off) * 5 + abs(roll) / 60.0
                        out.append(c)
                        break
    out.sort(key=lambda c: c.prior)
    return out


def _face_up(v: ViewSpec) -> np.ndarray:
    """Up direction of a face view: the face's normal is horizontal, up = the snapshot normal = along x outward x ... computed from
    the ROI (band below the top edge): up = (top point - lower point) direction."""
    top, low = v.roi[0], v.roi[-1]
    return unit(top - low)


def seam_fits_single_shot(box: Box, arm: str, K, D, size, dist_m: float, max_extra_m: float = 0.10) -> bool:
    """Can the whole seam be covered by ONE shot at distance <= dist_m + max_extra_m?"""
    v = seam_views(box, arm, 1)[0]
    cands = generate_candidates(v, K, D, size, dist_m, dist_offsets=tuple(np.arange(0.0, max_extra_m + 1e-9, 0.02)),
                                rolls=(0.0,))
    return bool(cands)


def plan_views(box: Box, arm: str, K, D, size, dist_m: float = 0.28, roi_depth_m: float = 0.05) -> List[ViewSpec]:
    """face view + tape close-ups (tape_front, tape_top) + top-seam view(s) of one arm (1 shot if one picture at <= dist+0.10 m covers the whole seam, else 2)."""
    views = [face_view(box, arm, roi_depth_m)] + tape_views(box, arm)
    n_shots = 1 if seam_fits_single_shot(box, arm, K, D, size, dist_m) else 2
    views += seam_views(box, arm, n_shots)
    return views


# ----------------------------------------------------------------------------------------------------------- flap observer (observer.py)
OBSERVER_ELEVATIONS = (30.0, 40.0, 50.0, 60.0)
OBSERVER_AZIMUTHS_DEG = (-40.0, -20.0, 0.0, 20.0, 40.0)
OBSERVER_DIST_M = 0.50
OBSERVER_DIST_OFFSETS = (-0.05, 0.0, 0.08)
OBSERVER_ROLLS_DEG = (0.0, -8.0, 8.0)
OBSERVER_ROI_PUSH_M = 0.02            # the 4 top corners are pushed this far outward (in the top plane) for the ROI
OBSERVER_EDGES = (("back", "back_left", "back_right"), ("right", "back_right", "front_right"),
                  ("front", "front_right", "front_left"), ("left", "front_left", "back_left"))     # hinge edges of the top flaps
OBSERVER_SIDE_EDGES = ("left", "right")      # the flaps on the two end faces (the minor flaps; the arms' end faces)
# score = W_RES*res_term + W_FORE*fore_term + W_ROLL*roll_term + W_ZONE*zone_term (lower = better), see score_observer
OBS_W_RES, OBS_W_FORE, OBS_W_ROLL, OBS_W_ZONE = 1.0, 1.0, 0.25, 0.25
OBS_A_REF_DEPTH_M = 0.40              # res_term reference: a hinge edge seen face-on at 0.40 m has res_term 0
OBS_ROLL_REF_DEG = 15.0
OBSERVER_SCORE_FORMULA = (
    "score = 1.0*res_term + 1.0*fore_term + 0.25*roll_term + 0.25*zone_term  (lower = better; eligible only if knife_overlap == 0). "
    "res_term = 1 - min(1, a / (fx/0.40)) with a = MIN over the 4 hinge edges of (projected pixel length / metre of edge), i.e. the resolution of the "
    "worst-seen flap relative to a face-on hinge edge at 0.40 m; "
    "fore_term = 1 - min(fore_left, fore_right) with fore_e = clip(projected area of the vertical open flap on hinge edge e (hinge x raised by flap_len, "
    "image-space parallelogram |u x v| at the edge midpoint) / (L_e * flap_len * (fx/z)^2), 0, 1) = area relative to the same flap seen face-on at the same "
    "depth, over the two side (left/right) edges; roll_term = |roll|/15 deg; zone_term = 0 if the ROI lies left of 70 % of the image width "
    "(knife-free zone) else 1; knife_overlap = fraction of the hinge samples AND the ROI edge samples inside the static knife polygon.")


def _edge_samples(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    return _linspace_pts(a, b, n)


def flap_observer_views(box: Box, arm: str = "left", flap_len_m: Optional[float] = None,
                        elevations: Sequence[float] = OBSERVER_ELEVATIONS,
                        azimuths_deg: Sequence[float] = OBSERVER_AZIMUTHS_DEG) -> List[ViewSpec]:
    """Observer views for the 4 top flaps of a closed carton while they are opened (vertical open flaps = worst case for the view).
    One ViewSpec per (elevation, azimuth), kind "observer", line "flaps", name `<arm>_flap_observer_e<elev>_a<az>`.
      flap_len_m  default = half the shorter side of the top rectangle (RSC carton);
      roi         8 points: the 4 top corners pushed OBSERVER_ROI_PUSH_M outward in the top plane + the same 4 raised by flap_len along the normal;
      line_pts    13 samples on each of the 4 hinge edges (the top edges);  extra["roi_samples"] samples on the ROI hull edges (knife check);
      target      top centre raised by flap_len/2;
      direction   horizontal base = the `arm`'s end-face outward normal (face_geometry), rotated about the snapshot normal by the azimuth
                  (right-hand rule, + = counter-clockwise seen from above); camera direction from the target = cos(elev)*horizontal + sin(elev)*normal."""
    f = face_geometry(box, arm)
    n = box.normal
    pts = {k: box.pts[k] for k in CORNER_KEYS}
    xs = [float(np.linalg.norm(pts["back_right"] - pts["back_left"])), float(np.linalg.norm(pts["front_left"] - pts["back_left"]))]
    short = min(xs)
    L = float(flap_len_m) if flap_len_m is not None else short / 2.0
    if not (math.isfinite(L) and L > 0.0):
        raise GeometryError(f"bad flap length {flap_len_m!r}")
    centre = box.centre
    pushed = {}
    for k, p in pts.items():
        out = _proj(p - centre, n)
        pushed[k] = p + unit(out) * OBSERVER_ROI_PUSH_M
    roi = np.array([pushed[k] for k in CORNER_KEYS] + [pushed[k] + n * L for k in CORNER_KEYS])
    edges = {name: (pts[a], pts[b]) for name, a, b in OBSERVER_EDGES}
    edge_out = {}
    for name, (a, b) in edges.items():
        mid = (a + b) / 2
        o = _proj(mid - centre, n)
        d = unit(b - a)
        o = o - float(o @ d) * d
        edge_out[name] = unit(o)
    line_pts = np.vstack([_edge_samples(a, b, 13) for a, b in edges.values()])
    hull = []
    for i in range(4):
        a, b = roi[i], roi[(i + 1) % 4]
        hull.append(_edge_samples(a, b, 13))                                              # pushed top loop
        hull.append(_edge_samples(roi[4 + i], roi[4 + (i + 1) % 4], 13))                  # raised top loop
        hull.append(_edge_samples(roi[i], roi[4 + i], 7))                                 # vertical edges
    roi_samples = np.vstack(hull)
    target = centre + n * (L / 2.0)
    perim = sum(float(np.linalg.norm(b - a)) for a, b in edges.values())
    out_views: List[ViewSpec] = []
    for el in elevations:
        for az in azimuths_deg:
            h = rot_about(n, float(az)) @ f.outward
            h = unit(h - float(h @ n) * n)
            along = unit(np.cross(n, h))
            name = f"{arm}_flap_observer_e{int(round(el))}_a{int(round(az))}"
            out_views.append(ViewSpec(
                name, arm, "flaps", "observer", roi.copy(), line_pts.copy(), target.copy(), h, along, (0.0, perim * 1000), perim * 1000,
                (float(el),), n.copy(),
                note=f"4 top flaps open (vertical, {L * 1000:.0f} mm), elevation {el:g} deg, azimuth {az:g} deg from the {arm} face outward",
                extra={"flap_len_m": L, "elevation_deg": float(el), "azimuth_deg": float(az), "up": n.copy(),
                       "edges": {k: [a.copy(), b.copy()] for k, (a, b) in edges.items()},
                       "edge_outward": {k: v.copy() for k, v in edge_out.items()}, "roi_samples": roi_samples.copy()}))
    return out_views


def score_observer(v: ViewSpec, T_world_cam: np.ndarray, K, D, size, roll_deg: float = 0.0, zone: str = "knife_free") -> dict:
    """Score of one observer camera pose (formula: OBSERVER_SCORE_FORMULA).  Returns {total, eligible, res_px_per_m, per_edge_px_per_m,
    fore: {left, right}, knife_overlap, roll_deg, zone, terms: {...}} - total is None when something does not project."""
    if v.kind != "observer":
        raise GeometryError("score_observer needs an observer view")
    ex = v.extra
    L = float(ex["flap_len_m"])
    n = np.asarray(ex["up"], float)
    fx = float(np.asarray(K, float)[0, 0])
    per_edge: Dict[str, float] = {}
    fore: Dict[str, float] = {}
    for name, (a, b) in ex["edges"].items():
        a, b = np.asarray(a, float), np.asarray(b, float)
        m = (a + b) / 2
        P, z = project(T_world_cam, np.array([a, b, m, m + n * L]), K, D, size)
        if not np.all(np.isfinite(P)):
            return {"total": None, "eligible": False, "reason": "hinge edge or flap top does not project"}
        elen = float(np.linalg.norm(b - a))
        per_edge[name] = float(np.linalg.norm(P[1] - P[0]) / elen)
        if name in OBSERVER_SIDE_EDGES:
            u, w = P[1] - P[0], P[3] - P[2]
            area = abs(float(u[0] * w[1] - u[1] * w[0]))
            ref = elen * L * (fx / float(z[2])) ** 2
            fore[name] = float(np.clip(area / ref, 0.0, 1.0))
    a_min = min(per_edge.values())
    res_term = 1.0 - min(1.0, a_min / (fx / OBS_A_REF_DEPTH_M))
    fore_term = 1.0 - min(fore.values())
    roll_term = abs(float(roll_deg)) / OBS_ROLL_REF_DEG
    zone_term = 0.0 if zone == "knife_free" else 1.0
    samples = np.vstack([v.line_pts, np.asarray(ex["roi_samples"], float)])
    ov = knife_overlap_fraction(T_world_cam, samples, K, D, size=size)
    total = OBS_W_RES * res_term + OBS_W_FORE * fore_term + OBS_W_ROLL * roll_term + OBS_W_ZONE * zone_term
    return {"total": float(total), "eligible": bool(ov == 0.0), "res_px_per_m": float(a_min), "per_edge_px_per_m": per_edge, "fore": fore,
            "knife_overlap": float(ov), "roll_deg": float(roll_deg), "zone": zone,
            "terms": {"res": float(res_term), "fore": float(fore_term), "roll": float(roll_term), "zone": float(zone_term)}}


def view_names_for(arms: Sequence[str]) -> List[str]:
    out = []
    for a in arms:
        out += [ARM_FACE_NAME[a], f"{a}_top_seam_1", f"{a}_top_seam_2"]
    return out


def predicted_line_px(T_world_cam, v: ViewSpec, K, D) -> dict:
    pix, z = project(T_world_cam, v.line_pts, K, D)
    r = project(T_world_cam, v.roi, K, D)[0]
    return {"line_px": [[None if not np.isfinite(a) else round(float(a), 1) for a in p] for p in pix],
            "roi_px": [[None if not np.isfinite(a) else round(float(a), 1) for a in p] for p in r],
            "depth_m": [round(float(a), 3) for a in z]}


# ----------------------------------------------------------------------------------------------------------- scene gate / alignment
def inset_top_corners(box: Box, inset_m: float = SCENE_GATE_INSET_M) -> np.ndarray:
    """The 4 top corners (CORNER_KEYS order) each moved `inset_m` inwards along both axes of the top rectangle."""
    n, c, p = box.normal, box.centre, box.pts
    ux = unit(_proj((p["back_right"] - p["back_left"]) + (p["front_right"] - p["front_left"]), n))
    uy = unit(np.cross(n, ux))
    out = []
    for k in CORNER_KEYS:
        d = _proj(c - p[k], n)
        out.append(p[k] + ux * math.copysign(inset_m, float(d @ ux)) + uy * math.copysign(inset_m, float(d @ uy)))
    return np.array(out)


def carton_scene_check(box: Box, T_world_cam: np.ndarray, K, D, depth_mm: np.ndarray) -> dict:
    """Scene gate: is the carton where the snapshot says and is nothing above it?  The 4 top corners (shrunk by SCENE_GATE_INSET_M) are
    projected into the scene camera (FULL distortion D); for every valid depth pixel inside that polygon the measured z-depth is compared with the
    z-depth of the snapshot top plane along that pixel's ray.  Passes when >= SCENE_GATE_MIN_WITHIN of the valid pixels are within +-SCENE_GATE_TOL_M
    AND <= SCENE_GATE_MAX_CLOSER of them are more than SCENE_GATE_CLOSER_M CLOSER to the camera than the plane.
    Returns {status: "passed" | "failed" | "not run", reason, n_valid, n_polygon, frac_within_tol, frac_closer, median_dev_mm, thresholds}.
    "not run" = the check could not be evaluated (corners outside the image / field of view, too few valid pixels is a FAIL, not "not run")."""
    import cv2
    depth = np.asarray(depth_mm)
    H, W = depth.shape[:2]
    thr = {"inset_mm": SCENE_GATE_INSET_M * 1000, "tol_mm": SCENE_GATE_TOL_M * 1000, "min_within": SCENE_GATE_MIN_WITHIN,
           "closer_mm": SCENE_GATE_CLOSER_M * 1000, "max_closer": SCENE_GATE_MAX_CLOSER, "min_valid_px": SCENE_GATE_MIN_VALID_PX,
           "ring_mm": [SCENE_RING_NEAR_M * 1000, SCENE_RING_FAR_M * 1000], "ring_max_on_plane": SCENE_RING_MAX_ON_PLANE,
           "ring_min_valid_px": SCENE_RING_MIN_VALID_PX}
    res = {"status": "not run", "reason": "", "n_valid": 0, "n_polygon": 0, "frac_within_tol": None, "frac_closer": None,
           "median_dev_mm": None, "thresholds": thr}
    pix, z = project(T_world_cam, inset_top_corners(box), K, D, (W, H))
    if not np.all(np.isfinite(pix)) or np.any(z <= 0):
        res["reason"] = "the carton's top corners do not project into the scene camera's field of view"
        return res
    if np.any(pix[:, 0] < 0) or np.any(pix[:, 0] > W - 1) or np.any(pix[:, 1] < 0) or np.any(pix[:, 1] > H - 1):
        res["reason"] = "the carton's top corners are outside the scene image"
        return res
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(pix).astype(np.int32).reshape(-1, 1, 2)], 1)
    res["n_polygon"] = int(mask.sum())
    ys, xs = np.nonzero((mask > 0) & (depth > 0))
    if len(xs) == 0:
        res.update(status="failed", reason="no valid depth pixel inside the carton polygon")
        return res
    pts = np.stack([xs, ys], 1).astype(np.float64).reshape(-1, 1, 2)
    nrm = cv2.undistortPoints(pts, np.asarray(K, float), norm_dist(D)).reshape(-1, 2)
    d_w = np.column_stack([nrm, np.ones(len(nrm))]) @ T_world_cam[:3, :3].T
    n = box.normal
    denom = d_w @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = float((box.centre - T_world_cam[:3, 3]) @ n) / denom           # z-depth of the plane along the ray (the ray has z = 1)
    ok = np.isfinite(t) & (t > 0)
    if not np.any(ok):
        res.update(status="failed", reason="the snapshot top plane is not in front of the scene camera")
        return res
    meas = depth[ys, xs].astype(np.float64)[ok] / 1000.0
    diff = meas - t[ok]                                                    # negative = closer to the camera than the plane
    n_valid = int(len(diff))
    within = float(np.mean(np.abs(diff) <= SCENE_GATE_TOL_M))
    closer = float(np.mean(diff < -SCENE_GATE_CLOSER_M))
    res.update(n_valid=n_valid, frac_within_tol=round(within, 4), frac_closer=round(closer, 4), median_dev_mm=round(float(np.median(diff)) * 1000, 1))
    rings, bad_rings = _edge_rings(box, T_world_cam, K, D, depth, mask.shape)
    res["edge_rings"] = rings
    why = []
    for name in bad_rings:
        r = rings[name]
        why.append(f"{r['frac_on_plane'] * 100:.0f} % of the valid pixels in the {SCENE_RING_NEAR_M * 1000:.0f}-{SCENE_RING_FAR_M * 1000:.0f} mm band outside the "
                   f"{name} edge are on the carton top plane (allowed <= {SCENE_RING_MAX_ON_PLANE * 100:.0f} %): the carton is not where the snapshot says")
    if n_valid < SCENE_GATE_MIN_VALID_PX:
        why.append(f"only {n_valid} valid depth pixels inside the carton polygon (< {SCENE_GATE_MIN_VALID_PX})")
    if within < SCENE_GATE_MIN_WITHIN:
        why.append(f"only {within * 100:.1f} % of the valid pixels are within +-{SCENE_GATE_TOL_M * 1000:.0f} mm of the snapshot top plane "
                   f"(need >= {SCENE_GATE_MIN_WITHIN * 100:.0f} %)")
    if closer > SCENE_GATE_MAX_CLOSER:
        why.append(f"{closer * 100:.1f} % of the valid pixels are more than {SCENE_GATE_CLOSER_M * 1000:.0f} mm closer than the plane "
                   f"(allowed <= {SCENE_GATE_MAX_CLOSER * 100:.0f} %)")
    res["status"], res["reason"] = ("failed", "; ".join(why)) if why else ("passed", "")
    return res


def _edge_rings(box: Box, T_world_cam, K, D, depth, shape):
    """Per top edge (back, right, front, left = CORNER_KEYS order) the band SCENE_RING_NEAR_M..FAR_M outside the edge in the top plane: fraction of its
    valid depth pixels within +-SCENE_GATE_TOL_M of the snapshot top plane (carton top where there should be none).  Returns ({edge: {n_valid,
    frac_on_plane, judged, ok}}, [edges that fail])."""
    import cv2
    H, W = shape
    n, c = box.normal, box.centre
    names = ("back", "right", "front", "left")
    out, bad = {}, []
    for i, name in enumerate(names):
        a, b = box.pts[CORNER_KEYS[i]], box.pts[CORNER_KEYS[(i + 1) % 4]]
        e = unit(_proj(b - a, n))
        o = unit(np.cross(e, n))
        if float(o @ _proj((a + b) / 2 - c, n)) < 0:
            o = -o
        quad = np.array([a + o * SCENE_RING_NEAR_M, b + o * SCENE_RING_NEAR_M, b + o * SCENE_RING_FAR_M, a + o * SCENE_RING_FAR_M])
        rec = {"n_valid": 0, "frac_on_plane": None, "judged": False, "ok": True}
        out[name] = rec
        pix, z = project(T_world_cam, quad, K, D, (W, H))
        if not np.all(np.isfinite(pix)) or np.any(z <= 0):
            rec["note"] = "ring does not project"
            continue
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(pix).astype(np.int32).reshape(-1, 1, 2)], 1)
        ys, xs = np.nonzero((m > 0) & (np.asarray(depth) > 0))
        if len(xs) == 0:
            rec["note"] = f"not judged: fewer than {SCENE_RING_MIN_VALID_PX} valid pixels (none)"
            continue
        nrm = cv2.undistortPoints(np.stack([xs, ys], 1).astype(np.float64).reshape(-1, 1, 2), np.asarray(K, float), norm_dist(D)).reshape(-1, 2)
        d_w = np.column_stack([nrm, np.ones(len(nrm))]) @ T_world_cam[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = float((c - T_world_cam[:3, 3]) @ n) / (d_w @ n)
        ok = np.isfinite(t) & (t > 0)
        diff = np.asarray(depth)[ys, xs].astype(np.float64)[ok] / 1000.0 - t[ok]
        rec["n_valid"] = int(len(diff))
        if len(diff) < SCENE_RING_MIN_VALID_PX:
            rec["note"] = f"not judged: fewer than {SCENE_RING_MIN_VALID_PX} valid pixels"
            continue
        rec["judged"] = True
        rec["frac_on_plane"] = round(float(np.mean(np.abs(diff) <= SCENE_GATE_TOL_M)), 4)
        if rec["frac_on_plane"] > SCENE_RING_MAX_ON_PLANE:
            rec["ok"] = False
            bad.append(name)
    return out, bad


def alignment_points(T_world_cam, v: ViewSpec, K, D) -> dict:
    """Predicted line pixels / depths for the alignment record: the same as `predicted_line_px`, except that for face views every line point is
    first moved ALIGNMENT_FACE_OFFSET_M BELOW the edge on the face (the edge itself is a depth discontinuity).  Seam views unchanged."""
    pts = v.line_pts - _face_up(v) * ALIGNMENT_FACE_OFFSET_M if v.kind == "face" else v.line_pts
    pix, z = project(T_world_cam, pts, K, D)
    return {"line_px": [[None if not np.isfinite(a) else round(float(a), 1) for a in p] for p in pix],
            "depth_m": [round(float(a), 3) for a in z]}


def depth_alignment(line_px, depth_pred_m, depth_mm: np.ndarray, window: int = 5) -> dict:
    """Per-view alignment record: median |measured - predicted| z-depth (mm) at the predicted line pixels (`predicted_line_px`: line_px, depth_m).
    The measured depth of a sample is the median of the valid (> 0) depths in a window x window patch at its pixel.  Record only.
    Returns {median_abs_depth_error_mm (None without a valid sample), valid_samples, samples, window_px}."""
    depth = np.asarray(depth_mm)
    H, W = depth.shape[:2]
    h = window // 2
    errs = []
    for px, zp in zip(line_px, depth_pred_m):
        if px is None or px[0] is None or px[1] is None or zp is None or not np.isfinite(zp) or zp <= 0:
            continue
        u, v = int(round(px[0])), int(round(px[1]))
        if not (0 <= u < W and 0 <= v < H):
            continue
        patch = depth[max(0, v - h):v + h + 1, max(0, u - h):u + h + 1]
        patch = patch[patch > 0]
        if patch.size == 0:
            continue
        errs.append(abs(float(np.median(patch)) / 1000.0 - float(zp)) * 1000.0)
    return {"median_abs_depth_error_mm": round(float(np.median(errs)), 1) if errs else None, "valid_samples": len(errs),
            "samples": len(line_px), "window_px": window}
