"""Blade-tip calibration (schema side_cut_blade_tip/v1): the REAL knife blade apex as seen by the wrist camera.

The URDF TCP (xeg32_tool_tip) is known to be off, so the passive probe can measure from the visible blade apex
instead. The blade is rigid relative to the camera (both ride on the same link), so the apex is a constant
camera-frame point `p_cam_m` (a constant pixel `pixel_uv` at a constant depth `depth_m`); in world it is
T_world_optical @ p_cam. Nothing here touches the robot or any ROS interface.

The per-frame blade check is a masked normalised cross-correlation (NCC) of a template patch of the blade around
the expected pixel (search +-15 px). Verdicts (thresholds documented in README / REPORT.md, tuned on the real
2026-11-15 frames):
    ok          best NCC >= SCORE_OK and the best match is within SHIFT_OK_PX of the expected position (and its
                contrast is like the template's: not a washed-out patch)
    moved       a confident match (best NCC >= SCORE_CONFIDENT), shifted by more than SHIFT_MOVED_PX, and the
                score AT the expected position is low (< SCORE_AT_EXPECTED_LOW): the holder was knocked
    unreadable  everything else (glare, occlusion, low score everywhere, in-between shifts): the frame keeps its
                blade-based values and carries the info flag blade_check_unreadable
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml

from .camera import CameraModel
from .geom import transform_points

SCHEMA = "side_cut_blade_tip/v1"

SEARCH_PX = 15
SCORE_OK = 0.55
SHIFT_OK_PX = 4.0
SCORE_CONFIDENT = 0.80
SHIFT_MOVED_PX = 6.0
SCORE_AT_EXPECTED_LOW = 0.45
CONTRAST_MIN, CONTRAST_MAX = 0.5, 1.6      # std of the matched patch / std of the template (blade pixels)

DEFAULT_PATCH_HALF = (30, 24, 34, 26)        # left, up, right, down of the apex (px): blade + a little handpiece


class BladeTipError(ValueError):
    pass


@dataclass
class BladeTip:
    arm: str
    camera_frame: str
    pixel_uv: Tuple[float, float]
    depth_m: float
    p_cam_m: np.ndarray                       # (3,) in camera_frame
    patch_box: Tuple[int, int, int, int]      # x, y, w, h in the calibration image pixels
    template: np.ndarray                      # uint8 grayscale (h, w)
    mask: Optional[np.ndarray]                # uint8 (h, w), 255 = blade pixels used by the NCC (None = all)
    ref_ncc: float
    provenance: dict = field(default_factory=dict)
    path: str = ""
    sha256: str = ""

    def to_meta(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "pixel_uv": [round(float(v), 2) for v in self.pixel_uv],
                "depth_m": round(float(self.depth_m), 5), "camera_frame": self.camera_frame}


def p_cam_from_pixel(cam: CameraModel, uv, depth_m: float) -> np.ndarray:
    """Camera-frame point on the pixel ray at z = depth_m."""
    return cam.points_from_pixels(np.asarray(uv, dtype=float).reshape(1, 2), np.array([float(depth_m)]))[0]


def blade_tip_world(T_wo, bt: BladeTip) -> np.ndarray:
    """The blade apex in the world frame: T_world_optical @ p_cam."""
    return transform_points(np.asarray(T_wo, dtype=float), np.asarray(bt.p_cam_m, dtype=float).reshape(1, 3))[0]


def _stem(path: str) -> str:
    return os.path.splitext(path)[0]


def template_paths(yaml_path: str) -> Tuple[str, str]:
    return _stem(yaml_path) + "_template.png", _stem(yaml_path) + "_template_mask.png"


def save_blade_tip(path: str, bt: BladeTip) -> None:
    tp, mp = template_paths(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(tp, bt.template)
    if bt.mask is not None:
        cv2.imwrite(mp, bt.mask)
    d = {"schema": SCHEMA, "arm": bt.arm, "camera_frame": bt.camera_frame,
         "pixel_uv": [float(bt.pixel_uv[0]), float(bt.pixel_uv[1])], "depth_m": float(bt.depth_m),
         "p_cam_m": [float(v) for v in bt.p_cam_m],
         "template": {"png": os.path.basename(tp), "mask_png": os.path.basename(mp) if bt.mask is not None else None,
                      "patch_box_xywh": [int(v) for v in bt.patch_box], "ref_ncc": float(bt.ref_ncc)},
         "provenance": bt.provenance}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        yaml.safe_dump(d, f, sort_keys=False, default_flow_style=None, allow_unicode=True)
    os.replace(tmp, path)


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def load_blade_tip(path: str) -> BladeTip:
    try:
        with open(path) as f:
            d = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as exc:
        raise BladeTipError(f"cannot read blade-tip file {path}: {exc}") from exc
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        raise BladeTipError(f"{path} is not a {SCHEMA} file")
    try:
        p = np.asarray(d["p_cam_m"], dtype=float).reshape(3)
        uv = tuple(float(v) for v in np.asarray(d["pixel_uv"], dtype=float).reshape(2))
        depth = float(d["depth_m"])
        t = d["template"]
        box = tuple(int(v) for v in t["patch_box_xywh"])
        ref = float(t["ref_ncc"])
    except (KeyError, ValueError, TypeError) as exc:
        raise BladeTipError(f"{path}: bad blade-tip fields: {exc}") from exc
    if not (np.all(np.isfinite(p)) and np.isfinite(depth) and depth > 0.02 and p[2] > 0.02
            and np.all(np.isfinite(uv))):
        raise BladeTipError(f"{path}: non-finite or implausible blade tip point")
    base = os.path.dirname(os.path.abspath(path))
    tmpl = cv2.imread(os.path.join(base, str(t["png"])), cv2.IMREAD_GRAYSCALE)
    if tmpl is None or tmpl.shape != (box[3], box[2]):
        raise BladeTipError(f"{path}: template png missing or not {box[2]}x{box[3]}")
    mask = None
    if t.get("mask_png"):
        mask = cv2.imread(os.path.join(base, str(t["mask_png"])), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != tmpl.shape:
            raise BladeTipError(f"{path}: template mask png missing or wrong size")
    return BladeTip(str(d.get("arm", "")), str(d.get("camera_frame", "")), uv, depth, p, box, tmpl, mask, ref,
                    dict(d.get("provenance") or {}), os.path.abspath(path), _sha(path))


# ------------------------------------------------------------------------------------------- the per-frame check
def _gray(color_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(color_rgb, cv2.COLOR_RGB2GRAY)


def match_template(gray: np.ndarray, bt: BladeTip, expected_uv, search_px: int = SEARCH_PX):
    """Masked NCC map of the template around the expected apex pixel. Returns (score map, centre index) where the
    map has shape (2s+1, 2s+1) and map[s + dy, s + dx] is the score of the template shifted by (dx, dy) px from
    the expected position; the centre index is s; also the search window (for the contrast test). NaN-free
    (out-of-image parts are edge-replicated)."""
    s = int(search_px)
    x, y, w, h = bt.patch_box
    ox = int(round(expected_uv[0] - bt.pixel_uv[0])) + x         # patch origin at zero shift
    oy = int(round(expected_uv[1] - bt.pixel_uv[1])) + y
    H, W = gray.shape
    pad = s + 2
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    x0, y0 = ox - s + pad, oy - s + pad
    # the search window in the padded image: (2s+1) shifts of a w x h patch
    x1, y1 = x0 + w + 2 * s, y0 + h + 2 * s
    if x0 < 0 or y0 < 0 or x1 > padded.shape[1] or y1 > padded.shape[0]:
        raise BladeTipError("blade pixel far outside the image")
    win = padded[y0:y1, x0:x1]
    kw = {}
    if bt.mask is not None:
        kw["mask"] = bt.mask
    res = cv2.matchTemplate(win, bt.template, cv2.TM_CCOEFF_NORMED, **kw)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    return res, s, win


def check_blade(color_rgb: np.ndarray, bt: BladeTip, expected_uv, search_px: int = SEARCH_PX) -> dict:
    """Blade check of one frame: {score, shift_px, dx, dy, score_at_expected, status, ok}. Never raises."""
    out = {"score": None, "shift_px": None, "dx": None, "dy": None, "score_at_expected": None,
           "contrast_ratio": None, "status": "unreadable", "ok": False}
    try:
        if not np.all(np.isfinite(np.asarray(expected_uv, dtype=float))):
            return out
        res, s, win = match_template(_gray(color_rgb), bt, expected_uv, search_px)
    except (BladeTipError, cv2.error, ValueError):
        return out
    iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
    best = float(res[iy, ix])
    dx, dy = ix - s, iy - s
    shift = float(np.hypot(dx, dy))
    at0 = float(res[s, s])
    # contrast of the matched patch vs the template (over the blade mask): a flat / blown-out patch (glare) can
    # still produce a high NCC at the edge of the flat region, so a match is only trusted when its contrast is
    # similar, and a best match on the border of the search window is not a peak
    h, w = bt.template.shape
    sel = (bt.mask > 0) if bt.mask is not None else np.ones((h, w), bool)
    contrast = float(win[iy:iy + h, ix:ix + w][sel].std() / max(float(bt.template[sel].std()), 1e-6))
    border = max(abs(dx), abs(dy)) >= s
    out.update(score=round(best, 3), shift_px=round(shift, 1), dx=int(dx), dy=int(dy),
               score_at_expected=round(at0, 3), contrast_ratio=round(contrast, 2))
    if not (CONTRAST_MIN <= contrast <= CONTRAST_MAX) or border:
        return out
    if best >= SCORE_OK and shift <= SHIFT_OK_PX:
        out["status"], out["ok"] = "ok", True
    elif best >= SCORE_CONFIDENT and shift > SHIFT_MOVED_PX and at0 < SCORE_AT_EXPECTED_LOW:
        out["status"] = "moved"
    return out


# ------------------------------------------------------------------------------------------- apex detection
APEX_WIN = (880, 380, 80, 65)                # x, y, w, h of the search window at full 1280x800 (guess +- ~30 px)


def _sat(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)


def _fit_line(a: np.ndarray, b: np.ndarray):
    """b = m a + c by least squares with one 2-sigma reject pass; returns (m, c)."""
    keep = np.ones(len(a), bool)
    m = c = 0.0
    for _ in range(2):
        if keep.sum() < 3:
            raise BladeTipError("too few edge points")
        m, c = np.polyfit(a[keep], b[keep], 1)
        r = b - (m * a + c)
        sd = max(float(np.std(r[keep])), 0.15)
        keep = np.abs(r) <= 2.0 * sd
    return float(m), float(c)


def _low_component(bgr: np.ndarray, win=APEX_WIN, sat_ratio: float = 0.62):
    """(blurred saturation of the window, the blade+handpiece low-saturation component mask, threshold) or None.
    The blade is white/grey (low saturation) on the saturated brown carton; the threshold is the half level of the
    carton saturation measured left of the blade."""
    x0, y0, w, h = win
    if bgr.shape[0] < y0 + h or bgr.shape[1] < x0 + w:
        return None
    s = cv2.GaussianBlur(_sat(bgr[y0:y0 + h, x0:x0 + w]), (0, 0), 0.7)
    bg = float(np.median(s[:, :12]))                          # carton saturation left of the blade
    if bg < 60:
        return None
    thr = sat_ratio * bg
    low = s < thr
    n, lab, _, _ = cv2.connectedComponentsWithStats(low.astype(np.uint8))
    seed = 0
    for yy in range(h // 2 - 4, h // 2 + 6):                  # rows around the blade body
        for xx in range(w // 2 - 4, w // 2 + 24):
            if low[yy, xx]:
                seed = lab[yy, xx]
                break
        if seed:
            break
    if not seed:
        return None
    return s, lab == seed, thr


def blade_mask(bgr: np.ndarray, box, win=APEX_WIN) -> Optional[np.ndarray]:
    """uint8 mask (255) of the blade+handpiece pixels of `bgr` inside box (x, y, w, h), dilated by one pixel;
    used for the masked NCC so the changing carton behind the blade does not enter the score."""
    got = _low_component(bgr, win)
    if got is None:
        return None
    _, comp, _ = got
    x0, y0, w, h = win
    full = np.zeros(bgr.shape[:2], np.uint8)
    full[y0:y0 + h, x0:x0 + w] = comp.astype(np.uint8) * 255
    full = cv2.dilate(full, np.ones((3, 3), np.uint8))
    bx, by, bw, bh = box
    return np.ascontiguousarray(full[by:by + bh, bx:bx + bw])


def find_apex(bgr: np.ndarray, win=APEX_WIN, sat_ratio: float = 0.62) -> Optional[Tuple[float, float]]:
    """Sub-pixel apex of the blade triangle (the point protruding left from the grey handpiece), from ONE colour
    frame (BGR, full resolution). The blade is white/grey (low saturation) on the saturated brown carton: the
    boundary of the low-saturation region is located at the sub-pixel half level of the local carton saturation,
    a line is fitted to the lower edge and to the sloped upper-left edge, and the apex is their intersection
    (a sharp corner is rounded by the optics and by the 2x upsampled sensor image, so the extrapolated corner is
    the better estimate than the leftmost pixel). None when the blade is not there / not readable."""
    got = _low_component(bgr, win, sat_ratio)
    if got is None:
        return None
    x0, y0, w, h = win
    s, comp, thr = got
    cols = np.where(comp.any(0))[0]
    rows = np.where(comp.any(1))[0]
    if len(cols) < 15 or len(rows) < 12:
        return None
    ax = int(cols.min())                                      # leftmost column of the component
    ys_ax = np.where(comp[:, ax])[0]
    ay = int(np.median(ys_ax))
    if ax < 3 or ax > w - 30:
        return None

    def cross_left(yy: int):
        """sub-pixel x of the first low->... crossing scanning rightwards along row yy from the carton side."""
        row = s[yy]
        xs = np.where(comp[yy])[0]
        if len(xs) == 0:
            return None
        xl = int(xs.min())
        if xl < 1:
            return None
        a, b = row[xl - 1], row[xl]
        if a == b:
            return float(xl)
        t = (a - thr) / (a - b)
        return float(xl - 1 + min(max(t, 0.0), 1.0))

    def cross_bottom(xx: int):
        col = s[:, xx]
        ys = np.where(comp[:, xx])[0]
        if len(ys) == 0:
            return None
        yb = int(ys.max())
        if yb + 1 >= h:
            return None
        a, b = col[yb + 1], col[yb]                           # carton below, blade above
        if a == b:
            return float(yb)
        t = (a - thr) / (a - b)
        return float(yb + min(max(t, 0.0), 1.0))

    # upper-left edge: rows above the apex row; lower edge: columns right of the apex column
    up_y, up_x = [], []
    for yy in range(max(ay - 18, 0), ay - 2):
        v = cross_left(yy)
        if v is not None:
            up_y.append(yy)
            up_x.append(v)
    lo_x, lo_y = [], []
    for xx in range(ax + 3, min(ax + 16, w - 1)):
        v = cross_bottom(xx)
        if v is not None:
            lo_x.append(xx)
            lo_y.append(v)
    if len(up_y) < 6 or len(lo_x) < 6:
        return None
    try:
        m1, c1 = _fit_line(np.array(up_y, float), np.array(up_x, float))      # x = m1 y + c1
        m2, c2 = _fit_line(np.array(lo_x, float), np.array(lo_y, float))      # y = m2 x + c2
    except BladeTipError:
        return None
    # intersect: x = m1 (m2 x + c2) + c1
    den = 1.0 - m1 * m2
    if abs(den) < 1e-6:
        return None
    x = (m1 * c2 + c1) / den
    y = m2 * x + c2
    if not (np.isfinite(x) and np.isfinite(y)) or abs(x - ax) > 16 or abs(y - ay) > 12:
        return None
    return (x0 + x, y0 + y)
