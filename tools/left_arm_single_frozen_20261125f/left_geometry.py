"""Pure geometry for the LEFT-arm-alone stack (no ROS): calibration frames, the parked right arm box, the
approach stop report against the snapshot model, and the retract waypoint.

Frames. The perception snapshot (`box_h_cut_snapshot/v1`, frame_id `base_link`) is written in the LEFT arm's base
frame, which is `world` of the dual cell: dual_arm_calibration.yaml says `world_frame: world  # coincident with
arm_left_base_link` and gives `camera_link` and `arm_right_base` as poses IN world. The single-arm model's
`base_link` is the left base (its `world` link is a fixed identity joint above it). So for the left arm:
  * the snapshot needs NO conversion (the dual per-arm left executor also runs snapshot_frame_mode planning_frame,
    no relabel: src/dual_cut_bringup/config/arm_left_executor_overrides.yaml);
  * base_link -> camera_link is the calibration's camera_link pose unchanged;
  * the parked RIGHT arm box sits at arm_right_base (calibration pose) unchanged.

The right-arm helpers it shares (pose maths, STL/AABB reading) are imported from tools/right_arm_single unchanged.
"""

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "right_arm_single"))
import parked_arm  # noqa: E402,F401  (collision_aabb used by right_arm_parked.py)
import right_snapshot as rs  # noqa: E402

DEFAULT_CALIBRATION = rs.DEFAULT_CALIBRATION
LOOK_NEAR_EDGE_M = 0.040            # side_cut_vision.trigger.LookTrigger near_edge_m
RETRACT_MIN_MM, RETRACT_MAX_MM = 5.0, 300.0


class GeometryError(Exception):
    pass


def unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-12:
        raise GeometryError("zero-length vector")
    return v / n


# ------------------------------------------------------------------------------- frames / parked box
def camera_in_left_base(calibration):
    """(xyz, quaternion xyzw) of camera_link in the left base_link = the calibration's world pose (world == left base)."""
    pose = rs.pose_from_xyz_rpy(calibration["camera_link"]["xyz"], calibration["camera_link"]["rpy"])
    return tuple(float(v) for v in pose[:3, 3]), rs.quaternion_xyzw(pose[:3, :3])


def right_parked_box(low, high, padding, calibration):
    """Box for the RIGHT arm parked at the SRDF home pose, in the left base frame.

    (low, high) = AABB of the single-arm model's collision geometry at joint zero, in the arm's own base axes;
    it is padded on every side and placed at arm_right_base (calibration, pose in the left base frame).
    Returns (dims[3], position[3], quaternion xyzw)."""
    if not (math.isfinite(padding) and padding >= 0.0):
        raise GeometryError("padding must be finite and >= 0")
    low = np.asarray(low, dtype=float) - padding
    high = np.asarray(high, dtype=float) + padding
    dims = high - low
    centre = 0.5 * (low + high)
    base = rs.right_base_pose(calibration)
    position = base[:3, :3] @ centre + base[:3, 3]
    return dims, position, rs.quaternion_xyzw(base[:3, :3])


# ------------------------------------------------------------------------------- snapshot model
def read_snapshot(path):
    """(points dict name -> 3-vector, surface normal) of a box_h_cut_snapshot/v1 file in the left base frame."""
    import json
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GeometryError(f"cannot read snapshot {path}: {exc}") from exc
    if doc.get("schema") != "box_h_cut_snapshot/v1":
        raise GeometryError(f"unexpected snapshot schema {doc.get('schema')!r}")
    if doc.get("frame_id") != "base_link":
        raise GeometryError(f"snapshot frame_id is {doc.get('frame_id')!r}, expected base_link (left base)")
    points = {}
    for name in ("back_left", "back_right", "front_left", "front_right", "seam_start"):
        try:
            points[name] = np.array([float(doc[name][k]) for k in "xyz"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GeometryError(f"snapshot point '{name}' missing or invalid") from exc
    try:
        normal = np.array([float(doc["surface_normal"][k]) for k in "xyz"])
    except (KeyError, TypeError, ValueError) as exc:
        raise GeometryError("snapshot surface_normal missing or invalid") from exc
    if not all(np.all(np.isfinite(v)) for v in list(points.values()) + [normal]):
        raise GeometryError("snapshot contains non-finite values")
    return points, unit(normal)


def left_face_frame(points, normal):
    """Left face model, as side_cut_vision.model.build_arm_model('left').

    Returns dict: S (crossing on the edge line), along (back -> front, in the top plane), outward (unit, horizontal
    face normal pointing OUT of the carton), normal (up), edge_back/edge_front, extent (min, max of `along` offsets of
    the edge ends from S)."""
    n = unit(normal)
    back, front = points["back_left"], points["front_left"]
    axis = front - back
    axis = axis - (axis @ n) * n
    along = unit(axis)
    raw = np.cross(n, along)                      # executor cutDebugBasis across (INTO the carton for the left face)
    centre = np.mean([points[k] for k in ("back_left", "back_right", "front_right", "front_left")], axis=0)
    outward = unit(-raw if (centre - back) @ raw > 0 else raw)
    e = unit(front - back)
    S = back + ((points["seam_start"] - back) @ e) * e
    ends = np.array([(back - S) @ along, (front - S) @ along])
    return {"S": S, "along": along, "outward": outward, "normal": n, "edge_back": back, "edge_front": front,
            "extent": (float(ends.min()), float(ends.max()))}


def stop_report(tip, points, normal):
    """Where a tool tip (base_link, metres) is relative to the model left face. All distances in mm.

    outward_mm      signed distance to the model face plane, + = in front of the face (outside the carton)
    below_top_mm    depth below the top plane at the edge, + = below
    edge_line_mm    3-D distance to the model edge line (back_left - front_left)
    along_mm        position along the edge relative to the crossing S (+ = towards the front)
    look_window     the side_cut_vision LOOK condition: outside, hypot(outward, below) <= 40 mm, along within
                    the edge extent +- 40 mm (the arm must also be still >= 0.3 s)"""
    tip = np.asarray(tip, dtype=float).reshape(3)
    f = left_face_frame(points, normal)
    d = tip - f["S"]
    c, h, a = float(d @ f["outward"]), float(d @ f["normal"]), float(d @ f["along"])
    e = unit(f["edge_front"] - f["edge_back"])
    line = tip - f["edge_back"]
    line_dist = float(np.linalg.norm(line - (line @ e) * e))
    lo, hi = f["extent"]
    in_window = bool(c >= 0.0 and math.hypot(c, h) <= LOOK_NEAR_EDGE_M
                     and (lo - LOOK_NEAR_EDGE_M) <= a <= (hi + LOOK_NEAR_EDGE_M))
    return {"tip": [float(v) for v in tip], "outward_mm": c * 1e3, "below_top_mm": -h * 1e3,
            "edge_line_mm": line_dist * 1e3, "along_mm": a * 1e3,
            "edge_extent_mm": [lo * 1e3, hi * 1e3], "look_window": in_window,
            "outward_dir": [float(v) for v in f["outward"]]}


def format_report(rep):
    return (f"tip in base_link (m): x={rep['tip'][0]:.4f} y={rep['tip'][1]:.4f} z={rep['tip'][2]:.4f}\n"
            f"  distance to the model left face plane : {rep['outward_mm']:+.1f} mm (+ = in front of the face)\n"
            f"  below the model top edge              : {rep['below_top_mm']:+.1f} mm (+ = below the top plane)\n"
            f"  distance to the model edge line       : {rep['edge_line_mm']:.1f} mm\n"
            f"  along the edge from the tape crossing : {rep['along_mm']:+.1f} mm "
            f"(edge spans {rep['edge_extent_mm'][0]:+.0f} .. {rep['edge_extent_mm'][1]:+.0f} mm)\n"
            f"  side_cut_vision LOOK window (outside, <= 40 mm from the edge): "
            f"{'INSIDE' if rep['look_window'] else 'OUTSIDE'}")


def retract_waypoint(tip, outward, mm):
    """Tip position `mm` further along the horizontal face normal (orientation is kept by the caller)."""
    if not (RETRACT_MIN_MM <= mm <= RETRACT_MAX_MM):
        raise GeometryError(f"retract distance {mm} mm is outside [{RETRACT_MIN_MM:g}, {RETRACT_MAX_MM:g}] mm")
    out = unit(outward)
    if abs(out[2]) > 0.2:
        raise GeometryError("face normal is not horizontal; refusing to retract along it")
    return np.asarray(tip, dtype=float) + out * (mm / 1000.0)


# ------------------------------------------------------------------------------- top (middle) seam model
TOP_RETRACT_MIN_UP = 0.5          # the surface normal's z must be at least this (pointing up) for a straight-up retract


def read_top_snapshot(path):
    """{'seam_start', 'seam_end' (3-vectors), 'normal' (unit)} of a box_h_cut_snapshot/v1 file in the base frame the
    executor plans in (the converted file for the right arm). Same schema / frame checks as read_snapshot."""
    import json
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GeometryError(f"cannot read snapshot {path}: {exc}") from exc
    if doc.get("schema") != "box_h_cut_snapshot/v1":
        raise GeometryError(f"unexpected snapshot schema {doc.get('schema')!r}")
    if doc.get("frame_id") != "base_link":
        raise GeometryError(f"snapshot frame_id is {doc.get('frame_id')!r}, expected base_link")
    out = {}
    for name, key in (("seam_start", "seam_start"), ("seam_end", "seam_end"), ("normal", "surface_normal")):
        try:
            out[name] = np.array([float(doc[key][k]) for k in "xyz"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GeometryError(f"snapshot '{key}' missing or invalid") from exc
    if not all(np.all(np.isfinite(v)) for v in out.values()):
        raise GeometryError("snapshot contains non-finite values")
    out["normal"] = unit(out["normal"])
    return out


def top_stop_report(tip, seam_start, seam_end, normal, reverse=False):
    """Where a tool tip (base_link, metres) is relative to the detected top plane (through the cut-start end of the
    seam, along `normal`) and the seam line. `reverse` (middle_cut_reverse_travel): the cut starts at seam_end.
    All distances in mm.

    depth_mm      depth below the top plane, + = below (inside the carton)
    along_mm      position along the seam from the cut-start end towards the other end
    lateral_mm    in-plane distance from the seam line
    seam_line_mm  3-D distance to the seam line
    length_mm     seam length (start -> end of the file)"""
    tip = np.asarray(tip, dtype=float).reshape(3)
    start, end = (seam_end, seam_start) if reverse else (seam_start, seam_end)
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    n = unit(normal)
    axis = end - start
    axis = axis - (axis @ n) * n
    along = unit(axis)
    d = tip - start
    a, h = float(d @ along), float(d @ n)
    lateral = float(np.linalg.norm(d - h * n - a * along))
    e = unit(end - start)
    line_dist = float(np.linalg.norm(d - (d @ e) * e))
    return {"tip": [float(v) for v in tip], "depth_mm": -h * 1e3, "along_mm": a * 1e3, "lateral_mm": lateral * 1e3,
            "seam_line_mm": line_dist * 1e3, "length_mm": float(np.linalg.norm(end - start)) * 1e3,
            "reverse": bool(reverse), "normal": [float(v) for v in n]}


def format_top_report(rep):
    return (f"tip in base_link (m): x={rep['tip'][0]:.4f} y={rep['tip'][1]:.4f} z={rep['tip'][2]:.4f}\n"
            f"  depth below the model top plane       : {rep['depth_mm']:+.1f} mm (+ = below the top plane)\n"
            f"  along the seam from the cut start     : {rep['along_mm']:+.1f} mm "
            f"(seam {rep['length_mm']:.0f} mm{', reversed travel' if rep['reverse'] else ''})\n"
            f"  off the seam line (in the top plane)  : {rep['lateral_mm']:.1f} mm\n"
            f"  3-D distance to the seam line         : {rep['seam_line_mm']:.1f} mm")


def top_retract_waypoint(tip, normal, mm):
    """Tip position `mm` further straight up along the top surface normal (orientation is kept by the caller)."""
    if not (RETRACT_MIN_MM <= mm <= RETRACT_MAX_MM):
        raise GeometryError(f"retract distance {mm} mm is outside [{RETRACT_MIN_MM:g}, {RETRACT_MAX_MM:g}] mm")
    up = unit(normal)
    if up[2] < TOP_RETRACT_MIN_UP:
        raise GeometryError(f"the top surface normal {[round(float(v), 3) for v in up]} does not point up; refusing "
                            "to retract along it")
    return np.asarray(tip, dtype=float) + up * (mm / 1000.0)

