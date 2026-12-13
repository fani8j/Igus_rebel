# Provenance: moved into box_seam_detection (2026-10-12) from seam_handoff_20260908/scripts/capture_and_query_depth.py
# (snapshot post-processing helpers) at commit 08d1041 (working tree identical to HEAD, unmodified).
"""Planner-snapshot (box_h_cut_snapshot/v1) helpers: side cutting midpoints, validation, provenance
stamps, atomic same-directory writes and the fail-closed removal / side-seed quarantine."""

import json
import math
import os
import sys
import tempfile
from pathlib import Path

from .side_points import compute_midpoints

SIDE_CUTTING_POINT_NAMES = (
    "back_middle_left", "front_middle_left",
    "back_middle_right", "front_middle_right",
)


def _snapshot_xyz(snapshot, name):
    point = snapshot.get(name)
    if not isinstance(point, dict):
        raise ValueError(f"planner snapshot 缺少 {name}")
    values = [point.get(axis) for axis in ("x", "y", "z")]
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in values):
        raise ValueError(f"planner snapshot 的 {name} 不是有限 XYZ 點")
    return values


def add_side_cutting_points(snapshot_path):
    """Atomically add side-cutting midpoints derived from canonical base-frame points."""
    snapshot_path = Path(snapshot_path)
    with open(snapshot_path, encoding="utf-8") as input_file:
        snapshot = json.load(input_file)
    if snapshot.get("schema") != "box_h_cut_snapshot/v1":
        raise ValueError("side cutting points require box_h_cut_snapshot/v1")

    computed = compute_midpoints(
        _snapshot_xyz(snapshot, "back_left"),
        _snapshot_xyz(snapshot, "front_left"),
        _snapshot_xyz(snapshot, "seam_start"),
        _snapshot_xyz(snapshot, "seam_end"),
        _snapshot_xyz(snapshot, "back_right"),
        _snapshot_xyz(snapshot, "front_right"),
    )
    for name, point in zip(SIDE_CUTTING_POINT_NAMES, computed):
        values = [float(value) for value in point]
        if len(values) != 3 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"side_cutting_point.py produced invalid {name}")
        snapshot[name] = dict(zip(("x", "y", "z"), values))
    snapshot["side_cutting_points"] = {
        "schema": "side_cutting_midpoints/v1",
        "source_mapping": {
            "back_middle_left": ["back_left", "seam_start"],
            "front_middle_left": ["front_left", "seam_start"],
            "back_middle_right": ["back_right", "seam_end"],
            "front_middle_right": ["front_right", "seam_end"],
        },
    }

    write_json_atomically(snapshot_path, snapshot)
    return snapshot


def stamp_detector_method(snapshot_path, detector_method, extra=None):
    """Atomically add the additive provenance key ``detector_method`` (which
    detector branch produced the six points) to the planner snapshot written by
    camera_point_to_base_link.py (which this orchestrator does not modify);
    every existing key is kept unchanged. ``extra`` (optional dict) adds
    further provenance keys (e.g. ``autolabel_v2_attempts``); it may not
    replace a key the snapshot already has."""
    snapshot_path = Path(snapshot_path)
    with open(snapshot_path, encoding="utf-8") as input_file:
        snapshot = json.load(input_file)
    # Called right after validate_planner_snapshot (which enforces the schema).
    if not isinstance(snapshot, dict):
        raise ValueError("planner snapshot is not a JSON object")
    snapshot["detector_method"] = str(detector_method)
    for key, value in (extra or {}).items():
        if key in snapshot:
            raise ValueError(f"planner snapshot 已有 {key}，拒絕覆寫")
        snapshot[key] = value
    write_json_atomically(snapshot_path, snapshot)
    return snapshot


def _positive_finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0.0)


def support_depth_below_top(seam_doc):
    """Optional snapshot fields ``support_depth_below_top_m`` (+ ``_source``): distance in metres from the
    top face down to the surface the carton stands on, from the detector seam JSON (``autolabel_v2``).
    ``support_clearance_mm`` (hidden stand: box + stand to the gravity-checked floor) wins; a floor chosen
    without the gravity check (``support_gravity_unchecked``) is ignored; else a measured table-cell box
    height (``measured_height_mm``). Returns {} when neither is available (the key is then omitted)."""
    block = (seam_doc or {}).get("autolabel_v2") if isinstance(seam_doc, dict) else None
    if not isinstance(block, dict):
        return {}
    profile = block.get("box_profile")
    recorded = profile.get("record") if isinstance(profile, dict) else None
    if isinstance(recorded, dict) and not recorded.get("support_gravity_unchecked") \
            and _positive_finite(recorded.get("support_clearance_mm")):
        return {"support_depth_below_top_m": round(float(recorded["support_clearance_mm"]) / 1000.0, 6),
                "support_depth_below_top_source": "support_clearance_mm"}
    height = block.get("measured_height_mm")
    if not _positive_finite(height) and isinstance(recorded, dict):
        height = recorded.get("measured_height_mm")
    if _positive_finite(height):
        return {"support_depth_below_top_m": round(float(height) / 1000.0, 6),
                "support_depth_below_top_source": "measured_height_mm"}
    return {}


def cut_surface_profile(camera_geometry):
    """Optional snapshot field ``cut_surface_profile`` (schema cut_surface_profile/v1): height of the
    lid ABOVE the published top plane (along ``surface_normal``) at ``stations`` (fractions of the
    line length) along the three cut lines ``center`` (seam_start -> seam_end), ``left`` (back_left ->
    front_left) and ``right`` (back_right -> front_right); see query_depth.cut_surface_profile. A
    station without enough depth samples is null. Snapshot points are NOT moved. Returns {} unless
    the camera geometry carries a well-formed profile (the key is then omitted)."""
    surface = (camera_geometry or {}).get("surface") if isinstance(camera_geometry, dict) else None
    profile = surface.get("cut_surface_profile") if isinstance(surface, dict) else None
    if not isinstance(profile, dict) or profile.get("schema") != "cut_surface_profile/v1":
        return {}
    stations = profile.get("stations")
    if not isinstance(stations, list) or not stations:
        return {}
    out = {"schema": "cut_surface_profile/v1", "stations": [float(s) for s in stations]}
    for line in ("center", "left", "right"):
        entry = profile.get(line)
        values = entry.get("height_m") if isinstance(entry, dict) else None
        if not isinstance(values, list) or len(values) != len(stations):
            return {}
        clean = []
        for value in values:
            if value is None:
                clean.append(None)
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return {}
            else:
                clean.append(round(float(value), 6))
        out[line] = {"from": entry.get("from"), "to": entry.get("to"), "height_m": clean}
    return {"cut_surface_profile": out}


def side_edge_lift(camera_geometry):
    """Optional snapshot field ``side_edge_lift_m``: ``{"left": m, "right": m}`` = how far the lid just
    inside the carton's left / right top edge (the side-cut faces) lies ABOVE the published top plane,
    along ``surface_normal``. Taken from the camera geometry (``surface.side_edge_lift_m``,
    query_depth.side_edge_lift), i.e. measured against the very plane of the snapshot points; a
    sagging lid is fitted by one plane. The snapshot points are NOT moved and the value is not
    clamped. Returns {} unless both values are finite numbers (the key is then omitted)."""
    surface = (camera_geometry or {}).get("surface") if isinstance(camera_geometry, dict) else None
    lift = surface.get("side_edge_lift_m") if isinstance(surface, dict) else None
    if not isinstance(lift, dict):
        return {}
    out = {}
    for side in ("left", "right"):
        value = lift.get(side)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return {}
        out[side] = round(float(value), 6)
    return {"side_edge_lift_m": out}


def write_json_atomically(path, value):
    """Write JSON via a same-directory temp file + os.replace; the temp file is
    removed on any failure (serialisation, fsync or rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False) as output_file:
            temporary_path = Path(output_file.name)
            json.dump(value, output_file, ensure_ascii=False, indent=2)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def validate_planner_snapshot(snapshot_path, manifest, target_frame):
    try:
        with open(snapshot_path, encoding="utf-8") as input_file:
            snapshot = json.load(input_file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"無法讀取 canonical planner snapshot {snapshot_path}: {error}") from error
    if snapshot.get("schema") != "box_h_cut_snapshot/v1":
        raise ValueError(f"不支援的 planner snapshot schema: {snapshot.get('schema')!r}")
    if snapshot.get("capture_id") != manifest["capture_id"]:
        raise ValueError("planner snapshot capture_id 與 capture manifest 不一致")
    if snapshot.get("acquisition_stamp_ns") != manifest["image"]["header"]["stamp_ns"]:
        raise ValueError("planner snapshot acquisition timestamp 與 capture manifest 不一致")
    if snapshot.get("frame_id") != target_frame:
        raise ValueError("planner snapshot frame_id 與要求 target frame 不一致")
    side_metadata = snapshot.get("side_cutting_points")
    if not isinstance(side_metadata, dict) or (
            side_metadata.get("schema") != "side_cutting_midpoints/v1"):
        raise ValueError("planner snapshot 缺少 side_cutting_midpoints/v1 metadata")
    for name in SIDE_CUTTING_POINT_NAMES:
        _snapshot_xyz(snapshot, name)
    expected_mapping = {
        "back_middle_left": ["back_left", "seam_start"],
        "front_middle_left": ["front_left", "seam_start"],
        "back_middle_right": ["back_right", "seam_end"],
        "front_middle_right": ["front_right", "seam_end"],
    }
    if side_metadata.get("source_mapping") != expected_mapping:
        raise ValueError("planner snapshot 的 side cutting source mapping 不正確")
    expected_points = compute_midpoints(
        _snapshot_xyz(snapshot, "back_left"),
        _snapshot_xyz(snapshot, "front_left"),
        _snapshot_xyz(snapshot, "seam_start"),
        _snapshot_xyz(snapshot, "seam_end"),
        _snapshot_xyz(snapshot, "back_right"),
        _snapshot_xyz(snapshot, "front_right"),
    )
    for name, expected in zip(SIDE_CUTTING_POINT_NAMES, expected_points):
        actual = _snapshot_xyz(snapshot, name)
        if any(not math.isclose(value, float(reference), rel_tol=0.0, abs_tol=1e-12)
               for value, reference in zip(actual, expected)):
            raise ValueError(f"planner snapshot 的 {name} 不是來源點的中點")
    return snapshot


SIDE_SEED_REJECTED_SUFFIX = ".side_seed_rejected"


def side_seed_rejected_path(snapshot_path):
    snapshot_path = Path(snapshot_path)
    return snapshot_path.with_name(snapshot_path.name + SIDE_SEED_REJECTED_SUFFIX)


def _quarantine_planner_snapshot(snapshot_path, rejected=None):
    """Fail closed: move the step-5 snapshot aside to <snapshot>.side_seed_rejected.

    Atomic rename (replaces any older rejected file) so no valid-looking
    box_h_cut_snapshot/v1 remains at the planner path. If the rename fails the
    snapshot is deleted instead. ``rejected`` overrides the quarantine path (staged snapshot ->
    <final snapshot>.side_seed_rejected). Returns the quarantine path or None.
    """
    snapshot_path = Path(snapshot_path)
    rejected = Path(rejected) if rejected is not None else side_seed_rejected_path(snapshot_path)
    try:
        os.replace(snapshot_path, rejected)
        return rejected
    except FileNotFoundError:
        return None
    except OSError as error:
        print(f"無法把 planner snapshot 移到 {rejected}: {error}；改為刪除", file=sys.stderr)
        try:
            snapshot_path.unlink(missing_ok=True)
        except OSError as unlink_error:
            print(f"planner snapshot 刪除也失敗: {unlink_error}（{snapshot_path} 不可使用）",
                  file=sys.stderr)
        return None


_write_json_atomically = write_json_atomically   # historical name


def remove_snapshot(path):
    """Fail-closed removal of a stale planner snapshot and its side-seed quarantine file.
    Returns None on success (also when nothing existed) or the OSError that prevented it."""
    path = Path(path)
    for target in (path, side_seed_rejected_path(path)):
        try:
            target.unlink(missing_ok=True)
        except OSError as error:
            return error
    return None

