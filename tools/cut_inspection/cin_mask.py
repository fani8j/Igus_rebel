"""Accurate pixel masks for the cut-inspection photos (ROS-free; shared by the UI drawing tool and annotate/make_overlays.py).

One line (top_seam / left_face / right_face) of one photo is described by a "view":
    {"view", "line", "kind", "image", "size_wh", "span_mm", "line_px", "px_per_mm", "source", ...}
`line_px[i]` (n samples, None = outside the field of view) is the pixel of the point at span_mm[0] + (span_mm[1] - span_mm[0]) * i / (n - 1)
mm from the line's reference end (faces: BACK end of the top edge; top_seam: seam_start = the left-arm end).  This is exactly the mapping
of the UI (static/app.js uncutIntervals / drawRedraw), so mm <-> px here and in the browser agree.

Line sources (view["source"]):
  faces      "detected"   real top edge found in the depth image (dual_cut_ui/edge_detect.py; the right wrist camera is uncalibrated)
             "predicted"  the meta's predicted.line_px (nothing found in the depth image)
  scene      "refined"    snapshot seam projected into the photo, then snapped sideways onto the slit / tape found in the colour image
             "projected"  snapshot seam projected with T_world_camera, K, D (no consistent refinement)
The band thickness is BAND_MM millimetres, converted to pixels per line sample (camera distance), not a fixed pixel brush.
Everything here only READS the dataset; the edge cache after/<view>_edge.json is written only with write_cache=True (UI) and never
by default.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

BAND_MM = 12.0                # full width of the mask band across the line
NEAR_PX = 25.0                # painted pixel -> line: nearest segment within this many pixels (app.js DRAW_NEAR_PX)
GAP_MM = 3.0                  # intervals closer than this are merged (app.js DRAW_GAP_MM)
MIN_MM = 2.0                  # intervals shorter than this are dropped (app.js DRAW_MIN_MM)
TAPE_HALF_MM = 60.0           # half width of the tape window around the point where the tape crosses a face's top edge (labels only there)
STEP_MM = 2.0                 # polygon sampling step along the line
MAX_EDGE_SHIFT_PX = {"left": 60.0, "right": 150.0}   # a detected face edge farther than this from the predicted line is wrong (it locked
                                                    # onto floor / print / another plane); the right wrist camera is uncalibrated -> larger
SCENE_SEARCH_MM = 14.0
MIN_SLIT_CONTRAST = 4.0
INLIER_PX = 3.5
MIN_INLIER_FRAC = 0.5        # scene refinement: look this far to each side of the projected seam
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


# ============================================================================================================ imports
def _edge_detect():
    try:
        from dual_cut_ui import edge_detect                     # installed / on the path
        return edge_detect
    except ImportError:
        path = os.path.join(REPO, "src", "dual_cut_ui", "dual_cut_ui", "edge_detect.py")
        spec = importlib.util.spec_from_file_location("cin_edge_detect", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


# ============================================================================================================ mm <-> px
def _valid(p) -> bool:
    return bool(p) and p[0] is not None and p[1] is not None


def line_at_mm(view: dict, mm: float) -> Optional[Tuple[float, float, float, float]]:
    """(x, y, dx, dy) at `mm` along the line (piecewise linear between the samples, dx/dy = the segment vector), None if outside / no view."""
    pts, (s0, s1) = view["line_px"], view["span_mm"]
    n = len(pts)
    f = (mm - s0) / (s1 - s0) * (n - 1)
    if f < -1e-9 or f > n - 1 + 1e-9:
        return None
    i = int(max(0, min(n - 2, np.floor(f))))
    a, b = pts[i], pts[i + 1]
    if not _valid(a) or not _valid(b):
        return None
    t = f - i
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, b[0] - a[0], b[1] - a[1]


def px_per_mm_at(view: dict, mm: float) -> float:
    ppm = view.get("px_per_mm")
    if not ppm:
        return 2.0
    s0, s1 = view["span_mm"]
    f = max(0.0, min(len(ppm) - 1.0, (mm - s0) / (s1 - s0) * (len(ppm) - 1)))
    return float(np.interp(f, np.arange(len(ppm)), ppm))


def mm_to_px(view: dict, mm: float) -> Optional[Tuple[float, float]]:
    r = line_at_mm(view, mm)
    return None if r is None else (r[0], r[1])


def px_to_mm(view: dict, x: float, y: float, near_px: float = NEAR_PX) -> Optional[float]:
    """mm of the nearest point of the line to pixel (x, y) (within near_px), None if none: the inverse of mm_to_px for points on the line."""
    pts, (s0, s1) = view["line_px"], view["span_mm"]
    n = len(pts)
    best, at = near_px * near_px, None
    for i in range(n - 1):
        a, b = pts[i], pts[i + 1]
        if not _valid(a) or not _valid(b):
            continue
        dx, dy = b[0] - a[0], b[1] - a[1]
        l2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / l2)) if l2 > 0 else 0.0
        d = (x - a[0] - t * dx) ** 2 + (y - a[1] - t * dy) ** 2
        if d <= best:
            best, at = d, s0 + (s1 - s0) * (i + t) / (n - 1)
    return at


def _clean(iv: Sequence[Sequence[float]], gap: float, minlen: float) -> List[List[float]]:
    out: List[List[float]] = []
    for a, b in sorted([float(p[0]), float(p[1])] for p in iv):
        if out and a - out[-1][1] < gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [p for p in out if p[1] - p[0] >= minlen]


def mask_to_intervals(view: dict, mask: np.ndarray, limit_mm: Optional[float] = None) -> List[List[float]]:
    """Operator-painted mask (any array, >127 or bool = painted) -> uncut mm intervals; same semantics as app.js uncutIntervals:
    each painted pixel goes to the nearest line segment within NEAR_PX, mm bins of 1 mm are set, gaps < 3 mm are filled, pieces < 2 mm
    dropped, the result is clamped to [0, limit_mm] and rounded to 0.1 mm."""
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    ys, xs = np.nonzero(m > 127 if m.dtype != bool else m)
    s0, s1 = view["span_mm"]
    limit = float(limit_mm if limit_mm is not None else s1)
    pts = view["line_px"]
    n = len(pts)
    bins = np.zeros(int(np.ceil(limit)) + 2, bool)
    if len(xs):
        X, Y = xs.astype(float), ys.astype(float)
        best = np.full(len(xs), NEAR_PX * NEAR_PX)
        at = np.full(len(xs), np.nan)
        for i in range(n - 1):
            a, b = pts[i], pts[i + 1]
            if not _valid(a) or not _valid(b):
                continue
            dx, dy = b[0] - a[0], b[1] - a[1]
            l2 = dx * dx + dy * dy
            t = np.clip(((X - a[0]) * dx + (Y - a[1]) * dy) / l2, 0, 1) if l2 > 0 else np.zeros(len(X))
            d = (X - a[0] - t * dx) ** 2 + (Y - a[1] - t * dy) ** 2
            upd = d <= best
            best = np.where(upd, d, best)
            at = np.where(upd, s0 + (s1 - s0) * (i + t) / (n - 1), at)
        ok = ~np.isnan(at)
        for v in np.floor(np.clip(at[ok], 0, limit)).astype(int):
            bins[v] = True
    iv = [[k, min(k + 1, limit)] for k in np.nonzero(bins)[0] if min(k + 1, limit) > k]
    iv = _clean(_clean(iv, 1e-6, 0), GAP_MM, MIN_MM)
    return [[round(a, 1), round(b, 1)] for a, b in iv]


def band_polygon(view: dict, a_mm: float, b_mm: float, band_mm: float = BAND_MM, step_mm: float = STEP_MM) -> Optional[np.ndarray]:
    """Polygon (Nx2 float) of the band around the line between a_mm and b_mm; the half width follows the camera distance."""
    s0, s1 = view["span_mm"]
    a, b = max(a_mm, s0), min(b_mm, s1)
    if b <= a:
        return None
    ts = np.unique(np.concatenate([np.arange(a, b, step_mm), [b]]))
    left, right = [], []
    for t in ts:
        r = line_at_mm(view, float(min(max(t, s0), s1)))
        if r is None:
            continue
        x, y, dx, dy = r
        ln = float(np.hypot(dx, dy)) or 1.0
        nx, ny = -dy / ln, dx / ln
        hw = 0.5 * band_mm * px_per_mm_at(view, float(t))
        left.append((x + nx * hw, y + ny * hw))
        right.append((x - nx * hw, y - ny * hw))
    if len(left) < 2:
        return None
    return np.array(left + right[::-1], float)


def render_mask(view: dict, intervals: Sequence[Sequence[float]], size_wh: Optional[Sequence[int]] = None, band_mm: float = BAND_MM) -> np.ndarray:
    """uint8 mask (255 = inside the band of the given mm intervals) following the line of `view`."""
    import cv2
    W, H = size_wh or view["size_wh"]
    m = np.zeros((int(H), int(W)), np.uint8)
    for a, b in intervals:
        poly = band_polygon(view, float(a), float(b), band_mm)
        if poly is not None:
            cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    return m


def interval_iou(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Optional[float]:
    """IoU of two interval sets in mm (None when both are empty)."""
    def merged(iv):
        return _clean(iv, 0.0, 0.0)
    A, B = merged(a), merged(b)
    inter = 0.0
    for x0, x1 in A:
        for y0, y1 in B:
            inter += max(0.0, min(x1, y1) - max(x0, y0))
    union = sum(x1 - x0 for x0, x1 in A) + sum(y1 - y0 for y0, y1 in B) - inter
    return None if union <= 0 else round(inter / union, 3)


def truth_intervals(rec: Optional[dict]) -> Optional[List[List[float]]]:
    """truth.json line record -> uncut intervals in mm ([] = fully cut, None = no truth).  Faces count from the BACK end, top_seam from
    seam_start; this is already the direction of the view's line_px (see the module docstring), nothing is flipped here."""
    if not isinstance(rec, dict):
        return None
    if rec.get("fully_cut"):
        return []
    return [[float(a), float(b)] for a, b in rec.get("uncut_mm") or []]


# ============================================================================================================ tape window
_FACE_CORNERS = {"left_face": ("back_left", "front_left", "seam_start"), "right_face": ("back_right", "front_right", "seam_end")}


def tape_crossing_mm(snapshot: Optional[dict], line: str) -> Optional[float]:
    """mm from the BACK end of the top edge where the tape crosses it (unclipped), None if not determinable.
    crossing = dot(S - B, unit(F - B)) * 1000 with left_face: B = back_left, F = front_left, S = seam_start; right_face: back_right,
    front_right, seam_end."""
    if line not in _FACE_CORNERS or not isinstance(snapshot, dict):
        return None
    try:
        kb, kf, ks = _FACE_CORNERS[line]
        B, F, S = [np.array([float(snapshot[k][a]) for a in ("x", "y", "z")], float) for k in (kb, kf, ks)]
    except (KeyError, TypeError, ValueError):
        return None
    d = F - B
    n = float(np.linalg.norm(d))
    if not np.isfinite([n]).all() or n < 1e-6 or not np.isfinite(S).all():
        return None
    return float(np.dot(S - B, d / n)) * 1000.0


def tape_window_mm(snapshot: Optional[dict], view, length_mm: Optional[float], half_mm: float = TAPE_HALF_MM) -> Optional[List[float]]:
    """[lo, hi] mm (from the BACK end of the top edge) of the part of a face's top edge that carries tape: [crossing - half, crossing +
    half] clipped to [0, length_mm] (crossing: tape_crossing_mm).  None = not determinable (no snapshot / a point missing / not a face /
    empty after clipping): the caller must skip the face, nothing is guessed.  `view` = a view dict (key "line") or the line name."""
    line = view.get("line") if isinstance(view, dict) else view
    c = tape_crossing_mm(snapshot, line)
    try:
        length = float(length_mm)
    except (TypeError, ValueError):
        return None
    if c is None or not np.isfinite(length) or length <= 0:
        return None
    lo, hi = max(0.0, c - half_mm), min(length, c + half_mm)
    if hi <= lo:
        return None
    return [round(lo, 1), round(hi, 1)]


def intersect_intervals(iv: Sequence[Sequence[float]], lo: float, hi: float) -> List[List[float]]:
    """The parts of the mm intervals inside [lo, hi] (empty pieces dropped)."""
    return [[max(float(a), lo), min(float(b), hi)] for a, b in iv if min(float(b), hi) > max(float(a), lo)]


def subtract_intervals(span: Sequence[float], iv: Sequence[Sequence[float]]) -> List[List[float]]:
    """span = [lo, hi] minus the (possibly overlapping) intervals iv."""
    out, cur = [], float(span[0])
    for a, b in sorted([float(p[0]), float(p[1])] for p in iv):
        if b <= cur:
            continue
        if a > cur:
            out.append([cur, min(a, float(span[1]))])
        cur = max(cur, b)
        if cur >= span[1]:
            break
    if cur < span[1]:
        out.append([cur, float(span[1])])
    return [p for p in out if p[1] - p[0] > 1e-9]


def split_labels(uncut: Optional[Sequence[Sequence[float]]], window: Sequence[float], length_mm: float) -> dict:
    """Labels inside the tape window: uncut = truth uncut ∩ window, cut = window - uncut, ignore = [0, length] - window,
    clipped_uncut = the truth uncut parts that lie OUTSIDE the window (dropped)."""
    lo, hi = float(window[0]), float(window[1])
    unc = _clean(intersect_intervals(uncut or [], lo, hi), 0.0, 0.0)
    clipped = subtract_intervals([0.0, float(length_mm)], [[lo, hi]])
    return {"uncut_mm": unc, "cut_mm": subtract_intervals([lo, hi], unc), "ignore_mm": clipped,
            "clipped_uncut_mm": [p for q in clipped for p in intersect_intervals(uncut or [], q[0], q[1])]}


def face_tape_state(truth_uncut: Optional[Sequence[Sequence[float]]], crossing_window: Optional[Sequence[float]],
                    tape_window: Sequence[float], length_mm: Optional[float] = None, uncut_in_tape=None) -> dict:
    """Face label rule (operator decision 2026-11-25): labels only on the tape itself, the hand-measured truth mm may overshoot.
    state = "uncut" if the truth has any uncut interval overlapping the OLD crossing +-60 mm window (`crossing_window`; None -> the tape
    window itself is used), else "cut".  uncut_mm = the whole tape window if uncut, cut_mm = the whole tape window if cut, ignore_mm = the
    rest of [0, length_mm].  truth None -> state None, no labels."""
    lo, hi = float(tape_window[0]), float(tape_window[1])
    if truth_uncut is None:
        return {"state": None, "uncut_mm": [], "cut_mm": [], "ignore_mm": []}
    ref = crossing_window if crossing_window else tape_window
    unc = bool(intersect_intervals(truth_uncut, float(ref[0]), float(ref[1])))
    whole = [[lo, hi]]
    ign = subtract_intervals([0.0, float(length_mm)], whole) if length_mm else []
    if unc and uncut_in_tape not in (None, "whole"):
        # partial (operator 2026-11-25): the uncut part inside the tape, read from the photo; the rest of the tape is cut
        part = intersect_intervals(uncut_in_tape, lo, hi)
        if part:
            cut = subtract_intervals([lo, hi], part)
            return {"state": "partial" if cut else "uncut", "uncut_mm": part, "cut_mm": cut, "ignore_mm": ign}
    return {"state": "uncut" if unc else "cut", "uncut_mm": whole if unc else [], "cut_mm": [] if unc else whole, "ignore_mm": ign}


def load_tape_annotations(derived: Optional[str]) -> dict:
    """<derived>/tape_annotations.json (cut_inspection_tape_annotations/v1) -> {box: {line: annotation}}; {} if absent."""
    try:
        d = _read_json(os.path.join(derived or "", "tape_annotations.json"))
    except (OSError, ValueError):
        return {}
    return d.get("boxes") or {} if isinstance(d, dict) else {}


# ============================================================================================================ lines
def _read_json(path: str):
    with open(path) as f:
        return json.load(f)


def _depth_px_per_mm(meta: dict, n: int, line_px, depth_img=None) -> List[float]:
    try:
        fx = float(meta["camera_info"]["K"][0][0])
    except (KeyError, TypeError, IndexError, ValueError):
        fx = 626.0                                              # Gemini 305 colour 1280x800 nominal (cin_geometry.DEFAULT_K)
    dm = (meta.get("predicted") or {}).get("depth_m")
    if dm and len(dm) == n and all(isinstance(d, (int, float)) and d > 0 for d in dm):
        return [fx / (d * 1000.0) for d in dm]
    z = None
    if depth_img is not None:
        vals = []
        for p in line_px:
            if _valid(p):
                x, y = int(round(p[0])), int(round(p[1]))
                if 0 <= x < depth_img.shape[1] and 0 <= y < depth_img.shape[0] and depth_img[y, x] > 0:
                    vals.append(float(depth_img[y, x]))
        if vals:
            z = float(np.median(vals)) / 1000.0
    return [fx / ((z or 0.30) * 1000.0)] * n


def face_edge_line(adir: str, view: str, meta: dict, predicted, write_cache: bool = False):
    """(line_px, source, info): the face's REAL top edge from the depth image (cache after/<view>_edge.json if present), else the predicted
    line.  source is 'detected_edge_and_corners' | 'detected_edge_projected_ends' (from edge_detect) or 'predicted'.  The cache is only
    written with write_cache=True (the UI)."""
    if meta.get("kind") != "face":
        return predicted, "predicted", {}
    cache = os.path.join(adir, view + "_edge.json")
    limit = MAX_EDGE_SHIFT_PX.get(str(meta.get("arm")), 150.0)
    try:
        c = _read_json(cache)
        if c.get("schema") == "cut_inspection_edge/v1" and len(c.get("line_px") or []) == len(predicted):
            if (c.get("mean_shift_px") or 0.0) > limit:
                return predicted, "predicted", {"rejected_mean_shift_px": c.get("mean_shift_px"), "cached": True}
            return c["line_px"], c.get("source", "detected"), {"mean_shift_px": c.get("mean_shift_px"), "cached": True}
    except (OSError, ValueError):
        pass
    try:
        import cv2
        dep = cv2.imread(os.path.join(adir, view + "_depth.png"), cv2.IMREAD_UNCHANGED)
        r = None if dep is None else _edge_detect().detect(dep, meta, len(predicted))
    except Exception:  # noqa: BLE001 - detection is a convenience
        r = None
    if r is None:
        return predicted, "predicted", {}
    if (r.get("mean_shift_px") or 0.0) > limit:
        return predicted, "predicted", {"rejected_mean_shift_px": r.get("mean_shift_px"), "cached": False}
    if write_cache:
        try:
            tmp = cache + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"schema": "cut_inspection_edge/v1", **r, "predicted_line_px": predicted}, f)
            os.replace(tmp, cache)
        except OSError:
            pass
    return r["line_px"], r["source"], {"mean_shift_px": r.get("mean_shift_px"), "angle_deg": r.get("angle_deg"), "cached": False}


def project_world(meta: dict, pts_world) -> List[Optional[List[float]]]:
    """World points (N x 3) -> pixels with the meta's T_world_camera, K, D (None behind the camera)."""
    import cv2
    Ti = np.linalg.inv(np.array(meta["T_world_camera"], float))
    C = (Ti[:3, :3] @ np.asarray(pts_world, float).T + Ti[:3, 3:4]).T
    K = np.array(meta["camera_info"]["K"], float)
    D = np.array(meta["camera_info"].get("D") or [], float)
    px, _ = cv2.projectPoints(C, np.zeros(3), np.zeros(3), K, D if D.size else None)
    return [[float(x), float(y)] if c[2] > 0.05 else None for (x, y), c in zip(px.reshape(-1, 2), C)]


def seam_projection(meta: dict, snapshot: dict, n: int = 25):
    """Snapshot seam (world) projected into the scene camera: (line_px [n], span_mm [0, seam length], camera-frame depth_m [n])."""
    import cv2
    def P(d):
        return np.array([d["x"], d["y"], d["z"]], float)
    s0, s1 = P(snapshot["seam_start"]), P(snapshot["seam_end"])
    W3 = np.array([s0 + t * (s1 - s0) for t in np.linspace(0, 1, n)])
    Ti = np.linalg.inv(np.array(meta["T_world_camera"], float))
    C = (Ti[:3, :3] @ W3.T + Ti[:3, 3:4]).T
    K = np.array(meta["camera_info"]["K"], float)
    D = np.array(meta["camera_info"].get("D") or [], float)
    px, _ = cv2.projectPoints(C, np.zeros(3), np.zeros(3), K, D if D.size else None)
    pts = [[float(x), float(y)] if c[2] > 0.05 else None for (x, y), c in zip(px.reshape(-1, 2), C)]
    return pts, [0.0, float(np.linalg.norm(s1 - s0) * 1000.0)], [float(c[2]) for c in C]


def refine_scene_line(img_bgr: np.ndarray, line_px, px_per_mm: Sequence[float], search_mm: float = SCENE_SEARCH_MM):
    """Snap the projected seam sideways onto the slit (dark line in the tape) seen in the colour image.  Returns (line_px, info); the
    projected line is returned unchanged (info['accepted'] False) unless the refinement is consistent: slit candidates (contrast >=
    MIN_SLIT_CONTRAST grey levels) found at >= 50 % of 48 positions along the line, a straight (offset linear in the position) RANSAC fit
    with >= 50 % inliers within 3.5 px, and an offset below 85 % of the search band."""
    import cv2
    pts = np.array([p if _valid(p) else [np.nan, np.nan] for p in line_px], float)
    info = {"accepted": False, "reason": ""}
    if np.isnan(pts).any():
        info["reason"] = "seam leaves the image"
        return line_px, info
    gray = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (0, 0), 1.0).astype(np.float32)
    H, W = gray.shape
    n = len(pts)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    total = float(seg[-1])
    if total < 40:
        info["reason"] = "line too short"
        return line_px, info
    d0 = (pts[-1] - pts[0]) / np.linalg.norm(pts[-1] - pts[0])
    up = np.array([-d0[1], d0[0]])
    if up[1] > 0:
        up = -up
    ppm = float(np.median(px_per_mm))
    S = int(round(search_mm * ppm))
    offs = np.arange(-S, S + 1, 0.5)
    pos = np.linspace(0.04, 0.96, 48) * total
    # profile averaged over +-12 px along the line, sampled perpendicular to the (global) line direction
    win = np.linspace(-12, 12, 9)
    off_found, ts, strength = [], [], []
    for t in pos:
        prof = np.zeros(len(offs), np.float32)
        for w in win:
            c = np.array([np.interp(t + w, seg, pts[:, 0]), np.interp(t + w, seg, pts[:, 1])])
            xs, ys = c[0] + up[0] * offs, c[1] + up[1] * offs
            if xs.min() < 0 or ys.min() < 0 or xs.max() > W - 1 or ys.max() > H - 1:
                prof = None
                break
            prof += cv2.remap(gray, xs.astype(np.float32).reshape(1, -1), ys.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).ravel()
        if prof is None:
            continue
        prof = cv2.GaussianBlur((prof / len(win)).reshape(1, -1), (0, 0), 1.5).ravel()
        k = int(np.argmin(prof))
        contrast = float(np.median(prof) - prof[k])
        if 2 <= k <= len(offs) - 3 and contrast > MIN_SLIT_CONTRAST:
            off_found.append(float(offs[k]))
            ts.append(float(t))
            strength.append(contrast)
    info["candidates"] = len(off_found)
    if len(off_found) < MIN_INLIER_FRAC * len(pos):
        info["reason"] = f"slit found at only {len(off_found)}/{len(pos)} positions"
        return line_px, info
    ts, off_found = np.array(ts), np.array(off_found)
    rng = np.random.default_rng(0)
    best = None
    for _ in range(200):
        i, j = rng.choice(len(ts), 2, replace=False)
        if abs(ts[j] - ts[i]) < 0.2 * total:
            continue
        b = (off_found[j] - off_found[i]) / (ts[j] - ts[i])
        a = off_found[i] - b * ts[i]
        inl = np.abs(off_found - (a + b * ts)) <= INLIER_PX
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < MIN_INLIER_FRAC * len(pos):
        info["reason"] = "offsets not on a straight line"
        return line_px, info
    b, a = np.polyfit(ts[best], off_found[best], 1)
    sel = a + b * seg
    if np.abs(sel).max() > 0.85 * S:
        info["reason"] = "offset at the edge of the search band"
        return line_px, info
    new = pts + up[None, :] * sel[:, None]
    info.update(accepted=True, offset_px=round(float(np.mean(sel)), 2), offset_mm=round(float(np.mean(sel)) / ppm, 2), inliers=int(best.sum()), of=len(pos))
    return [[float(x), float(y)] for x, y in new], info


FACE_INSET_MM = 12.0          # depth is sampled this far below the edge, inside the face
FACE_DEPTH_TOL_MM = 50.0      # a sample whose depth differs from the face's median by more than this is background
FACE_STEP_MM = 4.0


def face_visible_range(view: dict, depth_mm: Optional[np.ndarray]) -> Optional[List[float]]:
    """[lo_mm, hi_mm] of the line where the carton really is.  Walk the line; a sample is carton if the depth ON the edge or FACE_INSET_MM
    to the face side of it is valid and within FACE_DEPTH_TOL_MM of the face's median depth (the face side is the side of the line whose
    depth agrees with the edge's, since the cameras may be rolled).  From the middle outwards the range ends at the first run of >= 3 samples
    (12 mm) that are not carton (no depth = background / outside the image).  None = not determinable.  The mm <-> px mapping of the view
    is NOT changed; the range only says what is drawn."""
    if depth_mm is None or depth_mm.ndim != 2:
        return None
    s0, s1 = view["span_mm"]
    mms = np.arange(s0, s1 + 1e-6, FACE_STEP_MM)
    H, W = depth_mm.shape

    def depth_at(x, y):
        u, v = int(round(x)), int(round(y))
        vals = [float(depth_mm[b, a]) for a in range(u - 2, u + 3, 2) for b in range(v - 2, v + 3, 2) if 0 <= a < W and 0 <= b < H and depth_mm[b, a] > 0]
        return float(np.median(vals)) if len(vals) >= 3 else np.nan

    on_line, side = [], ([], [])
    for m in mms:
        r = line_at_mm(view, float(m))
        if r is None:
            on_line.append(np.nan); side[0].append(np.nan); side[1].append(np.nan)
            continue
        x, y, dx, dy = r
        ln = float(np.hypot(dx, dy)) or 1.0
        nx, ny = -dy / ln, dx / ln
        k = FACE_INSET_MM * px_per_mm_at(view, float(m))
        on_line.append(depth_at(x, y))
        side[0].append(depth_at(x + nx * k, y + ny * k))
        side[1].append(depth_at(x - nx * k, y - ny * k))
    zl = np.array(on_line)
    if not np.isfinite(zl).any():
        return None
    refl = float(np.nanmedian(zl))
    sc = [float(np.sum(np.abs(np.array(z) - refl) <= FACE_DEPTH_TOL_MM)) for z in side]       # NaN compares False
    zs = np.array(side[int(np.argmax(sc))])
    ref = float(np.nanmedian(np.concatenate([zl[np.isfinite(zl)], zs[np.isfinite(zs)]])))
    good = (np.abs(zl - ref) <= FACE_DEPTH_TOL_MM) | (np.abs(zs - ref) <= FACE_DEPTH_TOL_MM)
    if not good.any():
        return None
    mid = int(np.argmax(np.convolve(good.astype(float), np.ones(9), "same")))
    lo = hi = mid
    miss = 0
    for i in range(mid, -1, -1):
        if good[i]:
            lo, miss = i, 0
        else:
            miss += 1
            if miss >= 3:
                break
    miss = 0
    for i in range(mid, len(good)):
        if good[i]:
            hi, miss = i, 0
        else:
            miss += 1
            if miss >= 3:
                break
    return [s0 if lo == 0 else float(mms[lo]), s1 if hi >= len(mms) - 1 else float(mms[hi])]


MANUAL_INSET_PX = 14.0        # depth is sampled this many pixels to the face side of a manual line
MANUAL_PATCH = 3              # half size of the median patch (px)
MANUAL_SAMPLES = 60
MANUAL_MIN_VALID = 8


def _backproject(K, depth_mm, x, y):
    """Median of the valid depths in a (2*MANUAL_PATCH+1)^2 patch around (x, y) -> 3D point (mm, camera frame) or None."""
    H, W = depth_mm.shape
    u, v = int(round(x)), int(round(y))
    p = depth_mm[max(0, v - MANUAL_PATCH):min(H, v + MANUAL_PATCH + 1), max(0, u - MANUAL_PATCH):min(W, u + MANUAL_PATCH + 1)]
    p = p[p > 0]
    if p.size < 3 or not (0 <= u < W and 0 <= v < H):
        return None
    z = float(np.median(p))
    return np.array([(x - K[0][2]) / K[0][0] * z, (y - K[1][2]) / K[1][1] * z, z])


def manual_face_view(base: dict, manual: dict, depth_mm: Optional[np.ndarray], n: int = 49) -> Optional[dict]:
    """A face view from a hand-measured top edge: back_corner_px = the back end of the real top edge, tape_px = the tape's two side edges on it.
    The line is the straight image line through the three points (total least squares; direction from the back corner towards the tape and
    beyond), from the back corner to the image border.  mm along it: 3D distance from the back corner measured on the depth image (points a
    few pixels to the face side of the edge, median patch, zeros skipped, quadratic fit through 0); without usable depth the resolved
    line's median px_per_mm (mm_source says which).  Returns a view with source "manual_line", tape_window_mm = mm of the two tape points."""
    W, H = base["size_wh"]
    B = np.array(manual["back_corner_px"], float)
    T = np.array(manual["tape_px"], float).reshape(2, 2)
    P = np.vstack([B[None], T])
    c = P.mean(0)
    d = np.linalg.svd(P - c)[2][0]
    if np.dot(T.mean(0) - B, d) < 0:
        d = -d
    d = d / np.linalg.norm(d)
    origin = c + d * np.dot(B - c, d)                          # the back corner projected onto the fitted line
    # distance to the image border along d
    tmax = np.inf
    for k, lim in ((0, W - 1.0), (1, H - 1.0)):
        if d[k] > 1e-9:
            tmax = min(tmax, (lim - origin[k]) / d[k])
        elif d[k] < -1e-9:
            tmax = min(tmax, (0.0 - origin[k]) / d[k])
    if not np.isfinite(tmax) or tmax < 20:
        return None
    ts = np.linspace(0.0, tmax, n)
    xy = origin[None] + ts[:, None] * d[None]
    nrm = np.array([-d[1], d[0]])
    if nrm[1] < 0:
        nrm = -nrm                                             # the face is below the edge in the image (default side)
    meta = base["meta"]
    K = meta["camera_info"]["K"]
    ppm_resolved = float(np.median(base["px_per_mm"])) if base.get("px_per_mm") else 2.0
    mm_source, mm_of_t, zmed = "resolved_px_per_mm", (lambda t: np.asarray(t, float) / ppm_resolved), None
    notes = []
    if depth_mm is not None and depth_mm.ndim == 2 and depth_mm.shape[:2] == (H, W):
        sides = []
        for sgn in (1.0, -1.0):
            pts = [_backproject(K, depth_mm, *(xy[i] + sgn * nrm * MANUAL_INSET_PX)) for i in range(n)]
            sides.append(pts)
        cnt = [sum(p is not None for p in s) for s in sides]
        pts3 = sides[1] if cnt[1] > cnt[0] else sides[0]
        valid = [i for i, p in enumerate(pts3) if p is not None]
        if len(valid) >= MANUAL_MIN_VALID:
            ref = pts3[valid[0]]
            tv = ts[valid]
            dist = np.array([np.linalg.norm(pts3[i] - ref) for i in valid])
            # robust: drop samples whose depth is far from the median (background / other plane)
            zs = np.array([pts3[i][2] for i in valid])
            ok = np.abs(zs - np.median(zs)) <= 120.0
            if ok.sum() >= MANUAL_MIN_VALID:
                A = np.stack([tv[ok] - tv[ok][0], (tv[ok] - tv[ok][0]) ** 2], 1)
                coef = np.linalg.lstsq(A, dist[ok], rcond=None)[0]
                t0 = tv[ok][0]
                fit = lambda t: coef[0] * (np.asarray(t, float) - t0) + coef[1] * (np.asarray(t, float) - t0) ** 2   # noqa: E731
                tt = np.linspace(0, tmax, 50)
                mm_t = fit(tt)
                # offset so that the back corner (t = 0) is mm 0; must be increasing and plausible (0.3 .. 3 x the resolved scale)
                off = float(fit(0.0))
                mono = bool(np.all(np.diff(mm_t) > 0))
                scale = (mm_t[-1] - off) / tmax if tmax else 0
                if mono and 0.3 / ppm_resolved <= scale <= 3.0 / ppm_resolved:
                    mm_source, mm_of_t = "depth", (lambda t, f=fit, o=off: f(t) - o)
                    zmed = float(np.median(zs[ok]))
                else:
                    notes.append("depth fit implausible")
            else:
                notes.append("depth samples inconsistent")
        else:
            notes.append(f"only {len(valid)} depth samples")
    else:
        notes.append("no usable depth image")
    mm_t = np.asarray(mm_of_t(ts), float)
    mm_t[0] = 0.0
    mm_max = float(mm_t[-1])
    grid = np.linspace(0.0, mm_max, n)
    t_grid = np.interp(grid, mm_t, ts)
    line = [[float(origin[0] + t * d[0]), float(origin[1] + t * d[1])] for t in t_grid]
    fx = float(K[0][0])
    ppm = [fx / (zmed)] * n if zmed else [ppm_resolved] * n
    t_tape = [float(np.dot(T[k] - origin, d)) for k in range(2)]
    win = sorted(float(np.interp(t, ts, mm_t)) for t in t_tape)
    resid = [float(abs(np.cross(d, p - origin))) for p in P]
    return {**{k: base[k] for k in ("view", "line", "kind", "image", "size_wh", "meta")}, "span_mm": [0.0, mm_max], "line_px": line, "px_per_mm": ppm,
            "source": "manual_line", "line_source": "manual_line", "refine": {}, "visible_mm": None, "mm_source": mm_source,
            "mm_notes": notes, "manual_fit_residual_px": [round(r, 1) for r in resid], "tape_window_mm": [round(win[0], 1), round(win[1], 1)],
            "tape_source": "manual_line"}


def resolve_view(adir: str, view: str, truth_lines: Sequence[str] = ("top_seam", "left_face", "right_face"), write_cache: bool = False,
                 scene_image: Optional[str] = None, refine: bool = True,
                 tape_half_mm: float = TAPE_HALF_MM, tape_annotation: Optional[dict] = None) -> Optional[dict]:
    """The line of one after photo with the best available geometry, or None (no meta / no line / unusable).  `scene_image` = a
    replacement colour photo for the scene refinement (e.g. person removed; same size).  `tape_annotation` (faces only) = the face's entry of
    tape_annotations.json: {"tape_mm": [a, b]} replaces the tape window by the annotated extent (tape_source "annotated"), {"manual_line":
    {...}} replaces the whole line (manual_face_view, source "manual_line").  Without it the window is crossing +- tape_half_mm
    ("crossing_pm60").  "crossing_window_mm" always keeps the crossing window."""
    import cv2
    try:
        meta = _read_json(os.path.join(adir, view + "_meta.json"))
        size = [int(meta["camera_info"]["size_wh"][0]), int(meta["camera_info"]["size_wh"][1])]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None
    image_rel = "after/" + view + "_color.png"
    if view == "scene" or not meta.get("predicted"):
        try:
            snap = _read_json(os.path.join(adir, "snapshot.json"))
            pts, span, depth_m = seam_projection(meta, snap)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return None
        if "top_seam" not in truth_lines:
            return None
        K = meta["camera_info"]["K"]
        ppm = [float(K[0][0]) / (d * 1000.0) for d in depth_m]
        source, info = "projected", {}
        if refine:
            img = cv2.imread(scene_image or os.path.join(adir, view + "_color.png"))
            if img is not None and img.shape[1] == size[0] and img.shape[0] == size[1]:
                pts2, info = refine_scene_line(img, pts, ppm)
                if info.get("accepted"):
                    pts, source = pts2, "refined"
        return {"view": view, "line": "top_seam", "kind": "seam", "image": image_rel, "size_wh": size, "span_mm": span, "line_px": pts,
                "px_per_mm": ppm, "source": source, "refine": info, "meta": meta}
    try:
        line = meta["line"]
        raw = meta["predicted"]["line_px"]
        span = [float(meta["span_mm"][0]), float(meta["span_mm"][1])]
        if line not in truth_lines or len(raw) < 2:
            return None
    except (KeyError, TypeError, IndexError, ValueError):
        return None
    pts, src, info = face_edge_line(adir, view, meta, raw, write_cache)
    dep = None
    if not (meta.get("predicted") or {}).get("depth_m"):
        dep = cv2.imread(os.path.join(adir, view + "_depth.png"), cv2.IMREAD_UNCHANGED)
    source = "detected" if src.startswith("detected") else "predicted"
    if dep is None:
        dep = cv2.imread(os.path.join(adir, view + "_depth.png"), cv2.IMREAD_UNCHANGED)
    ppm = _depth_px_per_mm(meta, len(pts), pts, dep)
    try:
        vis = face_visible_range({"span_mm": span, "line_px": pts, "px_per_mm": ppm}, dep)
    except Exception:  # noqa: BLE001 - trimming only affects what is drawn
        vis = None
    if vis and vis[0] - span[0] < 8.0:
        vis[0] = span[0]                                      # a few mm are sampling noise (4 mm steps), not a trim
    if vis and span[1] - vis[1] < 8.0:
        vis[1] = span[1]
    try:
        snap_f = _read_json(os.path.join(adir, "snapshot.json"))
    except (OSError, ValueError):
        snap_f = None
    cw0 = tape_window_mm(snap_f, line, span[1], TAPE_HALF_MM)             # the label rule always uses the +-60 mm window
    cw = cw0 if tape_half_mm == TAPE_HALF_MM else tape_window_mm(snap_f, line, span[1], tape_half_mm)
    out = {"view": view, "line": line, "kind": "face", "image": image_rel, "size_wh": size, "span_mm": span, "line_px": pts,
           "px_per_mm": ppm, "source": source, "line_source": src, "refine": info, "meta": meta, "visible_mm": vis,
           "tape_window_mm": cw, "crossing_window_mm": cw0, "tape_source": "crossing_pm60"}
    ann = tape_annotation if isinstance(tape_annotation, dict) else {}
    if isinstance(ann.get("manual_line"), dict):
        try:
            mv = manual_face_view(out, ann["manual_line"], dep)
        except (KeyError, TypeError, ValueError, IndexError):
            mv = None
        if mv is not None:
            mv["crossing_window_mm"] = cw0
            return mv
    elif ann.get("tape_mm") and len(ann["tape_mm"]) == 2 and float(ann["tape_mm"][1]) > float(ann["tape_mm"][0]):
        out["tape_window_mm"] = [float(ann["tape_mm"][0]), float(ann["tape_mm"][1])]
        out["tape_source"] = "annotated"
    return out


def view_public(v: dict) -> dict:
    """The JSON-able part of a view for the UI (no meta)."""
    return {k: v[k] for k in ("view", "line", "image", "size_wh", "span_mm", "line_px", "px_per_mm", "source") if k in v} | {"band_mm": BAND_MM}
