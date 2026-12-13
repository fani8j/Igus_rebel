"""Per-arm side-cut offsets: validation (operator units, mm) and the small JSON the last applied values are kept in.

The offsets are planning parameters of each arm's box_h_cut_executor (left_cut_offset_toward_m / _up_m / _end_out_m, middle_cut_offset_across_m, see
CONTEXT.md and side_cut_offset.hpp there).  The executor validates them again; this module only stops a bad request before
it is sent and keeps the last applied values across a UI restart.  No ROS here.
"""
import json
import logging
import math
import os
import re
import time
from typing import Dict, Optional, Tuple

from . import bridge as B

LOG = logging.getLogger("dual_cut_ui")

DEFAULT_OFFSETS_FILE = os.path.join("~", ".cache", "dual_cut_ui", "side_cut_offsets.json")
FILE_VERSION = 1
ZERO_MM: Dict[str, object] = dict(B.OFFSET_ZERO)      # mm / deg values 0.0, bool keys (edge_lift) False


def parse_values_mm(raw) -> Tuple[Optional[Dict[str, float]], str]:
    """({toward, up, end_out} in mm, "") or (None, reason).  Every key is required, a finite real number (no bool, no
    string) inside its range."""
    if not isinstance(raw, dict):
        return None, "the offsets must be an object with toward, up and end_out (mm)"
    out: Dict[str, float] = {}
    for k in B.OFFSET_KEYS:
        v = raw.get(k)
        if k in B.OFFSET_BOOL_KEYS:
            if v is None and k not in raw:
                v = False                            # older saved files / requests have no switch: off
            if not isinstance(v, bool):
                return None, f"{k} must be true or false"
            out[k] = v
            continue
        if v is None and k in B.OFFSET_OPTIONAL and k not in raw:
            v = 0.0                                  # older saved files / requests have no top_across / back_up: 0
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None, f"{k} ({B.OFFSET_UNITS[k]}) must be a number"
        v = float(v)
        lo, hi = B.OFFSET_RANGES_MM[k]
        if not math.isfinite(v) or v < lo or v > hi:
            return None, f"{k} {v:g} {B.OFFSET_UNITS[k]} is outside the allowed range [{lo:g}, {hi:g}] {B.OFFSET_UNITS[k]}"
        out[k] = v
    return out, ""


_NUM = r"(-?\d+(?:\.\d+)?)"
_ANGLED_RE = re.compile(r"angled blade: requested down-angle " + _NUM + r" deg, achieved min " + _NUM + r" / median " + _NUM +
                        r" / max " + _NUM + r" deg over (\d+) stations")


def parse_angled_blade(text: str) -> Optional[Dict[str, float]]:
    """{requested, min, median, max (deg), stations} from the executor's "angled blade: ..." line (left_angled_blade.hpp describe()),
    None when the text does not have that form."""
    m = _ANGLED_RE.search(text or "")
    if m is None:
        return None
    r, lo, med, hi, n = m.groups()
    return {"requested": float(r), "min": float(lo), "median": float(med), "max": float(hi), "stations": int(n)}


_LIFT_MM = r"([+-]\d+(?:\.\d+)?) mm"
_LIFT_RE = re.compile(r"side edge lift: (on|off)(?:, snapshot lift " + _LIFT_MM + r" \(file face (\w+)\)|, snapshot has no side_edge_lift_m \(0 mm\))"
                      r", operator up " + _LIFT_MM + r", effective up " + _LIFT_MM + r"(?: \(CLAMPED from " + _LIFT_MM + r"\))?")


def parse_edge_lift(text: str) -> Optional[Dict[str, object]]:
    """{on, snapshot_mm (None = snapshot has none), face, operator_up_mm, effective_up_mm, clamped_from_mm (None = not clamped)} from the
    executor's "side edge lift: ..." line, None when the text does not have that form."""
    m = _LIFT_RE.search(text or "")
    if m is None:
        return None
    on, snap, face, op, eff, clamp = m.groups()
    return {"on": on == "on", "snapshot_mm": None if snap is None else float(snap), "face": face, "operator_up_mm": float(op),
            "effective_up_mm": float(eff), "clamped_from_mm": None if clamp is None else float(clamp)}


def to_metres(values_mm: Dict[str, float]) -> Dict[str, float]:
    """Executor units: metres, except down_deg which stays in degrees."""
    return {k: (bool(values_mm[k]) if k in B.OFFSET_BOOL_KEYS else values_mm[k] / B.OFFSET_TO_EXECUTOR[k]) for k in B.OFFSET_KEYS}


def to_mm(values_m: Dict[str, Optional[float]]) -> Optional[Dict[str, float]]:
    """mm values of a read-back, None when any is unknown."""
    if any(values_m.get(k) is None for k in B.OFFSET_KEYS if k not in B.OFFSET_OPTIONAL):
        return None
    # an optional key the executor does not have stays None ("unavailable")
    return {k: (None if values_m.get(k) is None else bool(values_m[k]) if k in B.OFFSET_BOOL_KEYS
                else round(values_m[k] * B.OFFSET_TO_EXECUTOR[k], 6)) for k in B.OFFSET_KEYS}


def same(a: Optional[Dict[str, float]], b: Optional[Dict[str, float]], tol_mm: float = 1e-3) -> bool:
    return a is not None and b is not None and all(
        a.get(k) is None or b.get(k) is None
        or (bool(a[k]) == bool(b[k]) if k in B.OFFSET_BOOL_KEYS else abs(a[k] - b[k]) <= tol_mm) for k in B.OFFSET_KEYS)


def load(path: str) -> Tuple[Dict[str, Dict[str, float]], str, Dict[str, float]]:
    """({arm: values_mm} of every valid saved arm, problem text ("" = none), {arm: saved_at epoch s}).  A missing file is not a
    problem.  Saved values are shown, restored on request and (offsets_auto_restore) re-applied when an executor appears."""
    path = os.path.expanduser(path)
    if not os.path.isfile(path):
        return {}, "", {}
    try:
        with open(path) as f:
            data = json.load(f)
        arms = data["arms"]
        if not isinstance(arms, dict):
            raise ValueError("'arms' is not an object")
    except Exception as e:  # noqa: BLE001
        return {}, f"{path} is unreadable ({e}); ignored", {}
    out: Dict[str, Dict[str, float]] = {}
    times: Dict[str, float] = {}
    stamps = data.get("saved_at_arm") if isinstance(data.get("saved_at_arm"), dict) else {}
    problems = []
    for arm in B.ARMS:
        if arm not in arms:
            continue
        vals, why = parse_values_mm(arms[arm])
        if vals is None:
            problems.append(f"{arm}: {why}")
        else:
            out[arm] = vals
            t = stamps.get(arm, data.get("saved_at"))
            if isinstance(t, (int, float)) and not isinstance(t, bool) and math.isfinite(t):
                times[arm] = float(t)
    return out, ("; ".join(problems) + " (ignored)") if problems else "", times


def save(path: str, arms_mm: Dict[str, Dict[str, float]], times: Optional[Dict[str, float]] = None) -> Tuple[bool, str]:
    """Atomic write of the last applied values of every arm (and when each was applied)."""
    path = os.path.expanduser(path)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"version": FILE_VERSION, "saved_at": time.time(), "saved_at_arm": times or {}, "unit": "mm (down_deg: deg, edge_lift: bool)", "arms": arms_mm}, f, indent=1)
            f.write("\n")
        os.replace(tmp, path)
        return True, ""
    except OSError as e:
        LOG.error("could not save the side-cut offsets to %s: %s", path, e)
        return False, f"could not save to {path}: {e}"
