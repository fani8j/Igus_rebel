"""Why a detection was rejected, in plain language for the operator (2026-12-12; pure, no I/O).

On 2026-12-11 the operator retried an open carton for half an hour (73 bursts): every frame was rejected
correctly, but the reasons ("seam ambiguous", "depth_top_ambiguous_unresolved") never said that the lid was
open. ``diagnose`` turns one rejected frame (its record + reject reasons) into ONE cause and a message,
``summarize`` picks the cause of a whole request. Text only: nothing here accepts, rejects or retries.

Causes: ``PHYSICAL`` ones do not go away by detecting again; the others (seam / outline / frames_disagree)
are measurements a fresh capture may pass.
"""

import math
import re

LID_OPEN = "lid_open"
BOX_AT_BORDER = "box_at_border"
WRONG_SIZE = "wrong_size"
NO_BOX = "no_box"
SEAM_UNCLEAR = "seam_unclear"
OUTLINE_UNCLEAR = "outline_unclear"
FRAMES_DISAGREE = "frames_disagree"
OTHER = "other"

PHYSICAL = frozenset({LID_OPEN, BOX_AT_BORDER, WRONG_SIZE, NO_BOX})
#: order for equal counts in ``summarize`` (the most useful message first)
PRIORITY = (LID_OPEN, BOX_AT_BORDER, WRONG_SIZE, NO_BOX, SEAM_UNCLEAR, OUTLINE_UNCLEAR, FRAMES_DISAGREE, OTHER)

#: a top corner closer than this to the image border (px at 1280 wide) = "box too close to the border"
BORDER_HINT_PX = 8.0
#: flap angles above this are no lid (the fit took a wall behind the box): not quoted to the operator
MAX_QUOTED_ANGLE_DEG = 45.0
#: share of the allowed size range that counts as measurement error, not as a wrong box
SIZE_NOISE_FRAC = 0.03
CODE_PREFIX = "diagnosis:"

_RING = ("back_left", "back_right", "front_right", "front_left")
_EDGE_TEXT = {"left": "left", "right": "right", "top": "top (far)", "bottom": "bottom (near)"}


def _size_mm(record):
    """(long, short) mm of the detected top (means of the opposite sides), or None."""
    xyz = (record.get("top_face") or {}).get("corners_xyz_camera_m") or {}
    try:
        pts = [[float(v) for v in xyz[k]] for k in _RING]
    except (KeyError, TypeError, ValueError):
        return None
    if any(len(p) != 3 or not all(math.isfinite(c) for c in p) for p in pts):
        return None
    side = [1000.0 * math.dist(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    return tuple(sorted((0.5 * (side[0] + side[2]), 0.5 * (side[1] + side[3])), reverse=True))


def _border(record):
    """(image edge, distance px) of the top corner closest to the image border, or None."""
    size = record.get("image_size") or []
    corners = (record.get("top_face") or {}).get("corners_px") or {}
    try:
        w, h = float(size[0]), float(size[1])
        pts = [(float(corners[k][0]), float(corners[k][1])) for k in _RING]
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    cand = [(d, e) for x, y in pts for e, d in (("left", x), ("top", y), ("right", w - 1 - x), ("bottom", h - 1 - y))]
    if not all(math.isfinite(d) for d, _ in cand):
        return None
    d, e = min(cand)
    return e, d


def _flap_text(reasons):
    """Measured tilt / step between the lid halves from a ``raised_flap(...)`` / flap_* reason, or None."""
    for text in reasons:
        if not text.startswith(("raised_flap(", "flap_angle_too_large", "flap_step_too_large")):
            continue
        angle = re.search(r"(?:angle=|angle_too_large\()([0-9.]+)", text)
        step = re.search(r"(?:step=|step_too_large\()([0-9.]+)", text)
        if angle and float(angle.group(1)) <= MAX_QUOTED_ANGLE_DEG:
            return f"tilted {float(angle.group(1)):.0f} deg against each other"
        if step:
            return f"{float(step.group(1)):.0f} mm different in height"
        return "not level"
    return None


def diagnose(record, stage, reasons, size_range=None, operator_hint=None):
    """``{"cause", "message", "evidence"}`` of one rejected frame.

    ``record``: the frame's record (may be None / partial), ``size_range``: the scene's
    ``top_size_range_mm`` or None, ``operator_hint``: the detector's hint for a missing top face."""
    record = record if isinstance(record, dict) else {}
    stage = str(stage or "")
    reasons = [str(r) for r in reasons or []]
    names = [re.split(r"[(:]", r, maxsplit=1)[0].strip() for r in reasons]
    evidence: dict = {"stage": stage}
    size = _size_mm(record)
    if size is not None:
        evidence["size_mm"] = [round(v, 1) for v in size]
    border = _border(record)
    if border is not None:
        evidence["border"] = {"edge": border[0], "px": round(border[1], 1)}

    def out(cause, message):
        return {"cause": cause, "message": message, "evidence": evidence}

    flap = _flap_text(reasons)
    if flap is not None:
        return out(LID_OPEN, f"Lid not level: the two lid halves are {flap}. Press both halves flat, "
                             f"close the gap with tape, then detect again.")
    if "no_top_face" in names:
        more = (operator_hint or {}).get("suggestion") if isinstance(operator_hint, dict) else None
        return out(NO_BOX, "No box top found in the camera image." + (f" {more}" if more else
                   " Check that the box is in place and nothing covers it."))
    width = float((record.get("image_size") or [1280])[0] or 1280)
    if border is not None:
        # a corner the refinement put outside the image: accept a corner a bit further from the border
        clipped = any("near_border" in r or "corner_out_of_bounds" in r for r in reasons)
        if border[1] < BORDER_HINT_PX * (4.0 if clipped else 1.0) * width / 1280.0:
            return out(BOX_AT_BORDER, f"Box too close to the {_EDGE_TEXT[border[0]]} edge of the camera image "
                                      f"({max(border[1], 0.0):.0f} px left): move the box away from that edge.")
    if size is not None and size_range:
        lo_l, hi_l = (float(v) for v in size_range["long"])
        lo_s, hi_s = (float(v) for v in size_range["short"])
        text = f"{size[0]:.0f} x {size[1]:.0f} mm"
        if size[1] < lo_s and size[0] <= hi_l:
            return out(LID_OPEN, f"Only part of the lid found ({text}): the lid is probably open or its halves are "
                                 f"not level. Press both halves flat, close the gap with tape, then detect again "
                                 f"(a box this small is not allowed in this cell).")
        tol = 1.0 + SIZE_NOISE_FRAC     # a few mm outside = an edge measured wrong, not another box
        if not (lo_l / tol <= size[0] <= hi_l * tol and lo_s / tol <= size[1] <= hi_s * tol):
            return out(WRONG_SIZE, f"Detected top {text} is outside the allowed box size "
                                   f"({lo_l:.0f}-{hi_l:.0f} x {lo_s:.0f}-{hi_s:.0f} mm).")
    if stage in ("seam", "cut_permission") or any(n.startswith("seam_") and n != "seam_estimate_ok" for n in names):
        return out(SEAM_UNCLEAR, "Box found, but the tape seam could not be confirmed: check that the tape and the "
                                 "gap are visible and not covered or wrinkled.")
    if stage in ("record", "rectangle", "top_size", "contract_edges", "query_depth"):
        flagged = sorted({n[len("corner_"):] for n in names
                          if n.startswith("corner_") and n[len("corner_"):] in _RING})
        where = f" (uncertain: {', '.join(flagged)})" if flagged else ""
        return out(OUTLINE_UNCLEAR, f"Box edges not measured reliably{where}: check for lifted or crushed lid "
                                    f"edges, or place the box straighter.")
    return out(OTHER, f"Rejected at {stage or 'unknown stage'}: {'; '.join(reasons) or 'no reason given'}")


def summarize(attempts, reasons=()):
    """Cause of a whole failed request from its per-frame ``attempts`` entries (key ``diagnosis``): the most
    frequent cause of the rejected frames of the LAST burst that has any (PRIORITY breaks ties). Returns
    ``{"cause", "message", "frames", "of"}`` or None when there is nothing to say."""
    rejected = [a for a in attempts or [] if isinstance(a, dict) and isinstance(a.get("diagnosis"), dict)]
    if any(str(r).startswith("consensus_disagree") for r in reasons or []):
        text = next(str(r) for r in reasons if str(r).startswith("consensus_disagree"))
        inner = text[text.find("(") + 1:text.rfind(")")] if "(" in text else ""
        return {"cause": FRAMES_DISAGREE, "frames": 0, "of": len(attempts or []),
                "message": "The photos gave different box outlines" + (f" ({inner})" if inner else "")
                           + ": check for lifted or crushed lid edges, or detect again."}
    if not rejected:
        return None
    last = max((a.get("burst") or 0) for a in rejected)
    rejected = [a for a in rejected if (a.get("burst") or 0) == last]
    count = {}
    for a in rejected:
        count.setdefault(a["diagnosis"].get("cause") or OTHER, []).append(a["diagnosis"])
    rank = {c: i for i, c in enumerate(PRIORITY)}
    cause = min(count, key=lambda c: (-len(count[c]), rank.get(c, len(rank))))
    return {"cause": cause, "message": str(count[cause][0].get("message") or ""),
            "frames": len(count[cause]), "of": len(rejected)}


class SameCauseCounter:
    """Failed requests in a row with the same cause (a success or another cause starts again)."""

    def __init__(self):
        self.cause, self.count = None, 0

    def update(self, success, cause):
        if success or not cause:
            self.cause, self.count = None, 0
        elif cause == self.cause:
            self.count += 1
        else:
            self.cause, self.count = cause, 1
        return self.count
