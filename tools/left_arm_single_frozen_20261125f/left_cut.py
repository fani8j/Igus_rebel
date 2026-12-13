#!/usr/bin/env python3
"""Operator CLI: move ONLY the LEFT ReBeL (controller 192.168.3.11) to the left side-cut approach pose and back out.

  left_cut.py plan        plan the left face cut (cut_pattern left_only, left_debug_stop_at_approach true);
                          only the approach (stop just before the knife enters the box) is retained; prints
                          the planned stop pose against the model face/edge
  left_cut.py execute     dispatch the retained approach (identity gate, snapshot unchanged, typed `yes` on real HW)
  left_cut.py disarm      set execution_enabled and debug_motion_execution_enabled false
  left_cut.py retract     plan + execute a straight move back out along the face normal from the CURRENT pose

TOP (middle seam) cut, stop at the cut start (executor planning parameter middle_debug_stop_at_cut_start):
  left_cut.py plan --cut top --stop-at cut-start   plan the full top cut from seam_start, retain only the motion up to
                          and including the penetration (blade inside the carton at the start of the cut stroke)
  left_cut.py execute     dispatches it like the face debug plans (same checks, both execution flags)
  left_cut.py retract --mm N   after such a stop: straight UP along the top surface normal by N mm (Cartesian,
                          collision-checked, contact scalings); the face retract is unchanged

Step-by-step LEFT side cut (operator decision 2026-11-25; command line only, see README "Step execution"):
  left_cut.py plan --full [--level L] [--window M]   plan the FULL left cut (no approach-only stop) for step mode
  left_cut.py step        dispatch the NEXT step of that plan (typed confirmation; knife ON at the entry step,
                          OFF after the finish/lift step and on any failure / stop / Ctrl+C)
  left_cut.py replan      plan again from the CURRENT pose (same level / window)
  left_cut.py status      executor step status + knife record
  left_cut.py knife off   switch the knife output off (always allowed)
  left_cut.py stop        cancel the running step, knife off, flags false

Nothing moves until `execute`, `retract` or `step`. The perception snapshot is in the left base frame already (no
conversion); the executor's `external_snapshot_file` is used as is (`plan --snapshot FILE` points it elsewhere,
mock). Uses the caller's ROS environment: ROS_DOMAIN_ID must be set explicitly.
"""

import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import left_geometry as lg  # noqa: E402

EXECUTOR = "/box_h_cut_executor"
EXECUTOR_NAME = "box_h_cut_executor"
LEFT_CONTROLLER_IP = "192.168.3.11"
MOCK_PLUGIN = "mock_components/GenericSystem"
REAL_PLUGIN = "Igus/Rebel"
DEFAULT_STATE = str(Path.home() / ".cache" / "left_arm_single" / "plan_state.json")
DONE_TEXT = "H-cut trajectory execution completed"
FAIL_TEXTS = ("H-cut trajectory execution failed", "H-cut trajectory execution threw exception")
PLAN_PARAMS = {"cut_pattern": "left_only", "left_debug_stop_at_approach": True}   # approach-only (the default stop)
STOP_AT_CHOICES = ("approach", "cut-start")


ENTRY_CHOICES = ("lateral", "diagonal", "raised")


def plan_params_for(stop_at, entry="lateral"):
    """Executor planning parameters of the approach-only debug plans: the stop flag of the chosen stop is true, the
    other false (they are mutually exclusive in the executor)."""
    if stop_at not in STOP_AT_CHOICES:
        raise CutError(f"--stop-at must be one of {STOP_AT_CHOICES}")
    if entry not in ENTRY_CHOICES:
        raise CutError(f"--entry must be one of {ENTRY_CHOICES}")
    return {"cut_pattern": "left_only", "left_debug_stop_at_approach": stop_at == "approach",
            "left_debug_stop_at_cut_start": stop_at == "cut-start", "left_entry_mode": entry}

CUT_CHOICES = ("face", "top")
TOP_STOP_AT_CHOICES = ("cut-start",)      # the executor has no approach-only stop for the top seam
MAX_TOP_RETRACT_SEAM_DISTANCE_M = 0.05    # the tip must be within this (3-D) of the model seam line ...
MAX_TOP_RETRACT_DEPTH_M = 0.030           # ... and not deeper below the top plane than this
TOP_RETRACT_ALONG_MARGIN_M = 0.05         # ... and within the seam extent +- this
TOP_RETRACT_MAX_JOINT_DEV_RAD = 0.035     # ... and on the recorded stop joints (2 deg; lead 2026-12-08, Astra review)
# Plan-record sanity of the top cut-start stop (CLI cross-check against the snapshot file, not an executor gate):
TOP_STOP_DEPTH_RANGE_MM = (-5.0, 20.0)    # cut penetration is capped at 6 mm (+ sag / taught depth) in the executor
TOP_STOP_MAX_OFFSET_MM = 25.0             # along / across from the cut-start end of the seam


def top_plan_params(stop_at="cut-start", reverse_travel=False):
    """Executor planning parameters of the top (middle seam) debug plan: the full seam from seam_start (or from
    seam_end with reverse_travel), the two LEFT face stop flags false (mutually exclusive with the top stop in the
    executor) and the top stop flag set explicitly."""
    if stop_at not in TOP_STOP_AT_CHOICES:
        raise CutError("REFUSED: the top seam supports --stop-at cut-start only (the executor has no approach-only "
                       f"stop for it); got {stop_at!r}")
    return {"cut_pattern": "middle_only", "middle_seam_stop": "end",
            "left_debug_stop_at_approach": False, "left_debug_stop_at_cut_start": False,
            "middle_debug_stop_at_cut_start": True, "middle_cut_reverse_travel": bool(reverse_travel)}


STEP_PLAN_PARAMS = {"cut_pattern": "left_only", "left_debug_stop_at_approach": False}
LEVEL_RANGE_DEG = (25.0, 45.0)
DEFAULT_WINDOW_M = 0.10
LEVEL_PARAMS = ("left_parallel_max_tilt_deg", "left_varying_max_theta_p_deg", "left_varying_end_max_theta_p_deg",
                "left_parallel_target_down_deg")
STEP_STATUS_TOPIC = f"{EXECUTOR}/step_status"
REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = str(REPO / "scan_results" / "real_angle_trial_20261125" / "runs")
KNIFE_DOUT = 31               # iRC DOut31 = left arm knife; the CRI number is DOut - 1 (tools/knife_io/knife_dout.py)
KNIFE_CRI_OFFSET = 1
KNIFE_SERVICE = "/set_digital_output"
TRAJECTORY_CONTROLLER = "rebel_arm_trajectory_controller"
CONTACT_KINDS = ("ENTRY", "CUT")
# After a step the measured joints must be within the executor's step_start_tolerance_rad (the limit the NEXT step
# needs); anything above is a recovery condition (end_error_verdict), not a warning.
EXEC_FLAGS = ("execution_enabled", "debug_motion_execution_enabled")
JOINT_TOL_RAD = 0.003            # execute: arm must end on the planned joints within this (the plan message rounds to 0.1 deg)
FK_CHECK_TOL_M = 0.002           # plan: FK of the message's joints must match the message's hover pose
RETRACT_VELOCITY_SCALING = 0.1376      # executor contact scaling (box_h_cut_executor.yaml)
RETRACT_ACCELERATION_SCALING = 0.0763
MAX_RETRACT_FACE_DISTANCE_M = 0.30     # the tip must be within this of the model edge line
MIN_RETRACT_OUTWARD_M = -0.030         # ... and not deeper inside the carton than this (a finished cut is ~8 mm)


class CutError(Exception):
    pass


# ------------------------------------------------------------------ pure helpers (unit-tested)
def parse_hardware(urdf_xml):
    """(plugin, robot_ip or None) of the single ros2_control hardware in a URDF string."""
    try:
        root = ET.fromstring(urdf_xml)
    except ET.ParseError as exc:
        raise CutError(f"robot_description is not valid XML: {exc}") from exc
    plugins, ip = [], None
    for control in root.iter("ros2_control"):
        hardware = control.find("hardware")
        if hardware is None:
            continue
        plugin = hardware.findtext("plugin")
        if plugin:
            plugins.append(plugin.strip())
        for param in hardware.findall("param"):
            if param.get("name") == "robot_ip" and param.text:
                ip = param.text.strip()
    if len(plugins) != 1:
        raise CutError(f"expected exactly one ros2_control hardware plugin, found {plugins}")
    return plugins[0], ip


def identity_verdict(plugin, robot_ip, class_types=None):
    """('mock'|'real', text) when allowed, else CutError. Allowed: mock_components/GenericSystem, or Igus/Rebel with
    robot_ip exactly 192.168.3.11 (the LEFT arm, wired LAN). `class_types` (list_hardware_components) must agree."""
    if plugin == MOCK_PLUGIN:
        kind = "mock"
    elif plugin == REAL_PLUGIN:
        if robot_ip != LEFT_CONTROLLER_IP:
            raise CutError(
                f"REFUSED: the driver's robot_ip is '{robot_ip}', not {LEFT_CONTROLLER_IP} (the LEFT arm, wired "
                "LAN). Never run this on the right arm (192.168.3.12) or the Wi-Fi address.")
        kind = "real"
    else:
        raise CutError(f"REFUSED: hardware plugin '{plugin}' is neither {MOCK_PLUGIN} nor {REAL_PLUGIN}")
    if class_types is not None and set(class_types) != {plugin}:
        raise CutError(f"REFUSED: loaded hardware components {sorted(class_types)} do not match the "
                       f"robot_description plugin '{plugin}'")
    return kind, plugin + (f" robot_ip={robot_ip}" if robot_ip else "")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_state(path):
    p = Path(path)
    if not p.is_file():
        return None
    try:
        state = json.loads(p.read_text())
    except ValueError as exc:
        raise CutError(f"plan record {p} is not valid JSON: {exc}") from exc
    return state if isinstance(state, dict) else None


def check_snapshot_state(state, snapshot_param, state_file):
    """Common to execute and retract: the plan record exists, the executor still uses the planned snapshot file
    and that file is byte-identical to the one planned from."""
    if not state:
        raise CutError(f"REFUSED: no plan record {state_file}; run `left_cut.py plan` first")
    snapshot = state.get("snapshot")
    if not snapshot or snapshot_param != snapshot:
        raise CutError(f"REFUSED: the executor's external_snapshot_file is '{snapshot_param}', not the planned "
                       f"'{snapshot}'. Run `left_cut.py plan` again.")
    if not Path(snapshot).is_file():
        raise CutError(f"REFUSED: snapshot {snapshot} is missing")
    if state.get("snapshot_sha256") != file_sha256(snapshot):
        raise CutError("REFUSED: the snapshot changed after the plan was made; plan again")
    return snapshot


def check_execute_preconditions(state, params, state_file):
    """Raise CutError unless the retained plan can only be the approach-only / cut-start plan recorded in `state`.
    `params`: the executor's current parameters (external_snapshot_file, cut_pattern, the two stop flags,
    execution_enabled, debug_motion_execution_enabled). The retained plan itself cannot be read back
    (get_planned_solution refuses debug plans), so identity rests on: same snapshot bytes, same parameters
    (the flag of the RECORDED stop true, the other false), flags false, and the executor's own checks."""
    check_snapshot_state(state, params.get("external_snapshot_file"), state_file)
    if state.get("cut") == "top":
        # top cut-start debug plan: the recorded planning parameters (middle_only, the top stop flag true, the left
        # stop flags false, travel direction) must still be the executor's
        expected = state.get("expected_params")
        if state.get("stop_at") not in TOP_STOP_AT_CHOICES or not isinstance(expected, dict) or not expected:
            raise CutError("REFUSED: the top plan record has no cut-start stop / expected_params; plan again")
        if expected.get("middle_debug_stop_at_cut_start") is not True:
            raise CutError("REFUSED: the top plan record does not carry middle_debug_stop_at_cut_start=true; plan again")
        for key, value in expected.items():
            if params.get(key) != value:
                raise CutError(f"REFUSED: executor parameter {key}={params.get(key)!r} does not match the recorded "
                               f"top cut-start plan ({value!r}); plan again")
        for flag in EXEC_FLAGS:
            if params.get(flag) is not False:
                raise CutError(f"REFUSED: {flag} is {params.get(flag)!r} before the dispatch (it must be false; "
                               "someone armed the executor). Run `left_cut.py disarm` and check why.")
        return True
    for key, value in plan_params_for(state.get("stop_at", "approach"), state.get("entry", "lateral")).items():
        if params.get(key) != value:
            raise CutError(f"REFUSED: executor parameter {key}={params.get(key)!r} does not match the recorded "
                           f"{state.get('stop_at', 'approach')} plan ({value!r}); plan again")
    for flag in EXEC_FLAGS:
        if params.get(flag) is not False:
            raise CutError(f"REFUSED: {flag} is {params.get(flag)!r} before the dispatch (it must be false; "
                           "someone armed the executor). Run `left_cut.py disarm` and check why.")
    return True


def check_retract_preconditions(state, snapshot_param, state_file, tip, points, normal, mm):
    """Raise CutError unless a retract along the face normal is sensible. Returns (waypoint, outward unit)."""
    check_snapshot_state(state, snapshot_param, state_file)
    rep = lg.stop_report(tip, points, normal)
    if rep["edge_line_mm"] / 1e3 > MAX_RETRACT_FACE_DISTANCE_M:
        raise CutError(f"REFUSED: the tip is {rep['edge_line_mm']:.0f} mm from the model edge line (> "
                       f"{MAX_RETRACT_FACE_DISTANCE_M * 1e3:.0f} mm): not at the left side cut; use teleop")
    if rep["outward_mm"] / 1e3 < MIN_RETRACT_OUTWARD_M:
        raise CutError(f"REFUSED: the tip is {-rep['outward_mm']:.0f} mm INSIDE the model face (> "
                       f"{-MIN_RETRACT_OUTWARD_M * 1e3:.0f} mm); use teleop")
    try:
        waypoint = lg.retract_waypoint(tip, rep["outward_dir"], mm)
    except lg.GeometryError as exc:
        raise CutError(f"REFUSED: {exc}") from exc
    return waypoint, rep["outward_dir"]


def check_top_retract_preconditions(state, snapshot_param, state_file, tip, top, mm, joints=None):
    """Raise CutError unless a straight-up retract along the top surface normal is sensible. `top`: the dict of
    lg.read_top_snapshot. `joints`: the current joints; they must be the recorded stop joints (end_state) within
    TOP_RETRACT_MAX_JOINT_DEV_RAD, so a displaced / rotated pose is never pulled up with the contact allowance
    active. Returns (waypoint, up unit)."""
    check_snapshot_state(state, snapshot_param, state_file)
    end_state = state.get("end_state") or {}
    if joints is None or not end_state:
        raise CutError("REFUSED: no recorded stop joints / current joints to compare; use teleop")
    dev = joint_error(end_state, joints)
    if not dev <= TOP_RETRACT_MAX_JOINT_DEV_RAD:
        raise CutError(f"REFUSED: the arm is {math.degrees(dev):.1f} deg (max joint) away from the recorded top cut-start "
                       f"stop (limit {math.degrees(TOP_RETRACT_MAX_JOINT_DEV_RAD):.1f} deg): not at the stop; use teleop")
    rep = lg.top_stop_report(tip, top["seam_start"], top["seam_end"], top["normal"],
                             reverse=bool(state.get("reverse_travel")))
    if rep["seam_line_mm"] / 1e3 > MAX_TOP_RETRACT_SEAM_DISTANCE_M:
        raise CutError(f"REFUSED: the tip is {rep['seam_line_mm']:.0f} mm from the model seam line (> "
                       f"{MAX_TOP_RETRACT_SEAM_DISTANCE_M * 1e3:.0f} mm): not at the top cut; use teleop")
    if rep["depth_mm"] / 1e3 > MAX_TOP_RETRACT_DEPTH_M:
        raise CutError(f"REFUSED: the tip is {rep['depth_mm']:.0f} mm BELOW the model top plane (> "
                       f"{MAX_TOP_RETRACT_DEPTH_M * 1e3:.0f} mm); use teleop")
    margin = TOP_RETRACT_ALONG_MARGIN_M * 1e3
    if not -margin <= rep["along_mm"] <= rep["length_mm"] + margin:
        raise CutError(f"REFUSED: the tip is {rep['along_mm']:+.0f} mm along a {rep['length_mm']:.0f} mm seam (outside "
                       f"its extent +- {margin:.0f} mm); use teleop")
    try:
        waypoint = lg.top_retract_waypoint(tip, top["normal"], mm)
    except lg.GeometryError as exc:
        raise CutError(f"REFUSED: {exc}") from exc
    return waypoint, top["normal"]


def top_stop_sanity(rep):
    """CLI cross-check of a freshly planned top cut-start stop against the snapshot file: the tip is a few mm inside
    the top plane at the cut-start end of the seam. Raises CutError (the plan is then not recorded)."""
    lo, hi = TOP_STOP_DEPTH_RANGE_MM
    if not lo <= rep["depth_mm"] <= hi:
        raise CutError(f"the planned top cut-start stop is {rep['depth_mm']:+.1f} mm below the model top plane, outside "
                       f"{lo:+.0f}..{hi:+.0f} mm; not recording the plan")
    if abs(rep["along_mm"]) > TOP_STOP_MAX_OFFSET_MM or rep["lateral_mm"] > TOP_STOP_MAX_OFFSET_MM:
        raise CutError(f"the planned top cut-start stop is {rep['along_mm']:+.1f} mm along / {rep['lateral_mm']:.1f} mm "
                       f"across from the cut-start end of the model seam (> {TOP_STOP_MAX_OFFSET_MM:.0f} mm); not "
                       "recording the plan")


def joint_error(expected, actual):
    """Max |expected - actual| over the expected joints; inf when a joint is missing."""
    worst = 0.0
    for name, value in expected.items():
        if name not in actual or actual[name] is None:
            return math.inf
        worst = max(worst, abs(float(value) - float(actual[name])))
    return worst


HOVER_POSE_RE = re.compile(r"final (?:hover|cut-start) pose position=\(([^)]*)\) m, orientation xyzw=\(([^)]*)\) in (\S+?)[;,]")
HOVER_JOINTS_RE = re.compile(r"final (?:hover|cut-start) joints \[deg\] ([^;(]*)")


def parse_approach_message(message):
    """The approach-only plan's stop pose from the plan_h_cut message (get_planned_solution refuses approach-only
    plans). Returns {'position': [3] m, 'quat_xyzw': [4], 'frame': str, 'joints_rad': {name: rad}}.
    Position has 0.1 mm and joints 0.1 deg precision. Raises CutError when the message has no such block."""
    pose = HOVER_POSE_RE.search(message or "")
    joints = HOVER_JOINTS_RE.search(message or "")
    if not pose or not joints:
        raise CutError("the plan message has no 'final hover pose ... final hover joints' block")
    try:
        position = [float(v) for v in pose.group(1).split(",")]
        quat = [float(v) for v in pose.group(2).split(",")]
        pairs = [item.strip().split("=") for item in joints.group(1).strip().split(",") if item.strip()]
        joint_rad = {name.strip(): math.radians(float(value)) for name, value in pairs}
    except ValueError as exc:
        raise CutError(f"cannot parse the hover pose from the plan message: {exc}") from exc
    if len(position) != 3 or len(quat) != 4 or len(joint_rad) != 6 or not all(
            math.isfinite(v) for v in position + quat + list(joint_rad.values())):
        raise CutError("the hover pose block in the plan message is incomplete")
    if pose.group(3) != "base_link":
        raise CutError(f"the hover pose is in frame {pose.group(3)!r}, expected base_link")
    return {"position": position, "quat_xyzw": quat, "frame": pose.group(3), "joints_rad": joint_rad}


# ------------------------------------------------------------- step execution: pure helpers (unit-tested)
def validate_level(level):
    """The blade level (deg) of `plan --full --level`: finite, within 25..45."""
    try:
        value = float(level)
    except (TypeError, ValueError) as exc:
        raise CutError(f"--level {level!r} is not a number") from exc
    if not math.isfinite(value) or not LEVEL_RANGE_DEG[0] <= value <= LEVEL_RANGE_DEG[1]:
        raise CutError(f"--level {level} is outside {LEVEL_RANGE_DEG[0]:g}..{LEVEL_RANGE_DEG[1]:g} deg")
    return value


def validate_window(window_m):
    """The tape window (m) of `plan --full --window`: 0 (off) or 0.06..0.40 (the executor re-validates)."""
    try:
        value = float(window_m)
    except (TypeError, ValueError) as exc:
        raise CutError(f"--window {window_m!r} is not a number") from exc
    if not math.isfinite(value) or not (value == 0.0 or 0.06 <= value <= 0.40):
        raise CutError(f"--window {window_m} m must be 0 (off) or within 0.06..0.40 m")
    return value


def step_plan_parameters(level, window_m):
    """Executor parameters of a full step-mode plan. level None = the YAML values stay (nothing set)."""
    params = dict(STEP_PLAN_PARAMS)
    params["left_cut_tape_window_m"] = float(window_m)
    if level is not None:
        for name in LEVEL_PARAMS:
            params[name] = float(level)
    return params


_KEPT = re.compile(r"kept ([\d.]+) mm \(stations [^,]*, ([\d.]+)% of nominal, ([-\d.]+) \.\. ([-\d.]+) mm from (\w+)\)")
_SEAM = re.compile(r"seam ([-\d.]+) mm from (\w+) \+/- ([\d.]+) mm")
_THETA = re.compile(r"max theta_p overall ([\d.]+) deg")
_DOWN = re.compile(r"achieved min ([\d.]+) / median ([\d.]+) / max ([\d.]+) deg")
_STROKE = re.compile(r"contact stroke ([\d.]+) s \((\d+) waypoints")


def parse_plan_summary(message):
    """Numbers of a full left cut plan from the plan_h_cut message (None where the message has none)."""
    out = {"kept_mm": None, "from_mm": None, "to_mm": None, "from_label": None, "seam_mm": None,
           "start_vs_seam_mm": None, "end_vs_seam_mm": None, "max_theta_p_deg": None,
           "achieved_down_deg": None, "stroke_s": None,
           "first_transit_skipped": "first transit to the hover pose skipped" in (message or "")}
    kept = _KEPT.search(message or "")
    if kept:
        out["kept_mm"] = float(kept.group(1))
        out["from_mm"], out["to_mm"], out["from_label"] = float(kept.group(3)), float(kept.group(4)), kept.group(5)
    seam = _SEAM.search(message or "")
    if seam:
        out["seam_mm"] = float(seam.group(1))
        if kept and kept.group(5) == seam.group(2):
            out["start_vs_seam_mm"] = out["from_mm"] - out["seam_mm"]
            out["end_vs_seam_mm"] = out["to_mm"] - out["seam_mm"]
    theta = _THETA.search(message or "")
    if theta:
        out["max_theta_p_deg"] = float(theta.group(1))
    down = _DOWN.search(message or "")
    if down:
        out["achieved_down_deg"] = [float(down.group(i)) for i in (1, 2, 3)]
    stroke = _STROKE.search(message or "")
    if stroke:
        out["stroke_s"] = float(stroke.group(1))
    return out


_ENTRY_SUMMARY = re.compile(r"left_entry_mode diagonal: hover ([\d.]+) mm above the top edge plane, entry stroke ([\d.]+) mm long "
                            r"at ([\d.]+) deg below horizontal")


_RAISED_SUMMARY = re.compile(r"left_entry_mode raised \(raise of the lateral hover\): hover ([-\d.]+) mm above the top edge plane, "
                             r"([-\d.]+) mm in front of the face, entry stroke ([\d.]+) mm long at ([\d.]+) deg below horizontal, "
                             r"crossing the face plane ([-\d.]+) mm above the top edge plane")


def parse_entry_summary(message):
    """'hover H mm above the top edge, entry L mm at A deg below horizontal' of a diagonal-entry plan, else ''."""
    raised = _RAISED_SUMMARY.search(message or "")
    if raised:
        return (f"RAISED lateral hover: {float(raised.group(1)):.1f} mm above the top edge plane, {float(raised.group(2)):.1f} mm in "
                f"front of the face; entry stroke {float(raised.group(3)):.1f} mm at {float(raised.group(4)):.1f} deg below "
                f"horizontal; the entry line crosses the face plane {float(raised.group(5)):.1f} mm above the top edge")
    found = _ENTRY_SUMMARY.search(message or "")
    if not found:
        return ""
    return (f"hover {float(found.group(1)):.1f} mm above the top edge plane, entry stroke {float(found.group(2)):.1f} mm "
            f"at {float(found.group(3)):.1f} deg below horizontal")


def off_after_index(steps):
    """Index of the step after which the knife is switched OFF: the last LIFT step, else the FINISH step (the
    lateral exit out of the cut), else the last step. `steps`: [{'index', 'stage', 'kind', ...}]."""
    if not steps:
        raise CutError("the plan has no steps")
    for wanted in ("LIFT", "FINISH"):
        hits = [i for i, st in enumerate(steps) if st["kind"] == wanted]
        if hits:
            return hits[-1]
    return len(steps) - 1


def knife_on_before(step):
    """The knife is switched ON right before an ENTRY step is dispatched."""
    return step["kind"] == "ENTRY"


def classify_dispatch(service_available, response):
    """Outcome of the dispatch request: 'not_sent' (no service: nothing left this process), 'uncertain' (the
    request was sent, no response: the executor MAY have started the step), 'refused' (explicit answer, nothing
    started) or 'accepted'."""
    if not service_available:
        return "not_sent"
    if response is None:
        return "uncertain"
    return "accepted" if response.success else "refused"


def knife_max_on_s(steps, index, off_index, margin_s=25.0, hard_cap_s=90.0):
    """Bounded knife ON lifetime for dispatching step `index`: the planned remaining duration through the step
    after which the knife goes OFF, plus a margin, capped."""
    total = sum(float(st.get("duration_s") or 0.0) for st in steps[index:off_index + 1])
    return min(hard_cap_s, total + margin_s)


def end_error_verdict(error_rad, limit_rad):
    """'ok' | 'recover': an end-of-step error above the limit the NEXT step needs (step_start_tolerance_rad) is a
    recovery condition (the next step would be refused anyway), not a warning."""
    if error_rad is None or not math.isfinite(error_rad):
        return "recover"
    return "ok" if error_rad <= limit_rad else "recover"


def stop_confirmed_in(status):
    """The executor confirms the stop: terminal action result AND the arm at rest, or nothing ever moved."""
    if not status:
        return False
    if status.get("stop_confirmed") or status.get("state") == "done":
        return True
    return status.get("state") == "idle" and not status.get("started")


def knife_required(steps, index, off_index):
    """The knife must be ON while steps entry .. off_index (inclusive) run: switched ON at the entry step and,
    if it was switched OFF in between (declined confirmation, Ctrl+C, a failed step), again before the next
    step of that range is dispatched."""
    entries = [i for i, st in enumerate(steps) if knife_on_before(st)]
    return bool(entries) and entries[0] <= index <= off_index


def confirmation_ok(typed, step, yes=False):
    """Typed confirmation. Contact steps (ENTRY, CUT) need the kind word (`entry` / `cut`) typed; the others
    accept `y` or the kind word. --yes accepts everything."""
    if yes:
        return True
    text = (typed or "").strip().lower()
    if text == step["kind"].lower():
        return True
    return text in ("y", "yes") and step["kind"] not in CONTACT_KINDS


def check_step_preconditions(record, params):
    """CLI-side checks before a step: the recorded full plan is the executor's current setup. Raises CutError."""
    if not record or record.get("mode") != "step":
        raise CutError("REFUSED: no step plan record; run `left_cut.py plan --full` first")
    check_snapshot_state(record, params.get("external_snapshot_file"), "the step plan record")
    for key, value in STEP_PLAN_PARAMS.items():
        if params.get(key) != value:
            raise CutError(f"REFUSED: executor parameter {key}={params.get(key)!r} is not {value!r} as planned; "
                           "run `left_cut.py replan`")
    for flag in EXEC_FLAGS:
        if params.get(flag) is not False:
            raise CutError(f"REFUSED: {flag} is {params.get(flag)!r} before the step (it must be false). "
                           "Run `left_cut.py disarm` and check why.")


def check_step_status(status, record):
    """Raise CutError unless the executor's step status says the recorded plan can take its next step.
    Returns the next step dict."""
    if not status:
        raise CutError("REFUSED: no ~/step_status from the executor (not running in this ROS domain?)")
    if not status.get("plan_present"):
        raise CutError("REFUSED: the executor holds no plan; run `left_cut.py plan --full`")
    if status.get("plan_id") != record.get("plan_id"):
        raise CutError(f"REFUSED: the executor's plan {status.get('plan_id')} is not the recorded plan "
                       f"{record.get('plan_id')}; run `left_cut.py plan --full` / `replan`")
    names = [st["stage"] for st in status.get("steps", [])]
    if names != [st["stage"] for st in record["steps"]]:
        raise CutError("REFUSED: the executor's step list differs from the recorded one; plan again")
    state = status.get("state")
    if state != "idle":
        raise CutError(f"REFUSED: step state is '{state}' ({status.get('message', '')}); "
                       + ("all steps are done; plan again for another cut" if state == "done" else
                          "wait for the running step, or after a stop/failure run `left_cut.py replan`"))
    index = status.get("next_index", -1)
    if not isinstance(index, int) or not 0 <= index < len(record["steps"]):
        raise CutError("REFUSED: the executor reports no next step")
    return record["steps"][index]


def pair_step_end_joints(steps, segments):
    """Attach `end_joints` {name: rad} to each step from get_planned_solution's segments (leaf stages with a
    trajectory, in plan order = the step order). Raises CutError on any mismatch."""
    if len(steps) != len(segments):
        raise CutError(f"the plan export has {len(segments)} trajectory stages, the step list {len(steps)}")
    out = []
    for step, seg in zip(steps, segments):
        if step["stage"] != seg["stage_name"]:
            raise CutError(f"step '{step['stage']}' does not match exported stage '{seg['stage_name']}'")
        names, last = seg["joint_names"], seg["last_positions"]
        if not names or len(names) != len(last) or not all(math.isfinite(v) for v in last):
            raise CutError(f"exported stage '{seg['stage_name']}' has no valid end joints")
        out.append({**step, "end_joints": dict(zip(names, last)), "duration_s": float(seg.get("duration_s") or 0.0)})
    return out


def format_steps(steps, trigger):
    lines = []
    for i, st in enumerate(steps):
        marks = []
        if knife_on_before(st):
            marks.append("knife ON before")
        if i == trigger:
            marks.append("knife OFF after")
        lines.append(f"  {i}: {st['kind']:<7} {st['stage']}" + (f"   [{', '.join(marks)}]" if marks else ""))
    return "\n".join(lines)


def run_log_path(runs_dir, plan_id, now=None):
    now = now or time.time()
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    return Path(runs_dir) / f"{stamp}_plan{plan_id}.jsonl"


def log_event(path, event, **fields):
    """Append one JSON line (never raises: a log problem must not stop a knife-off)."""
    record = {"t": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()), "t_unix": round(time.time(), 3),
              "event": event, **fields}
    try:
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError as exc:
        print(f"WARNING: cannot write the run log {path}: {exc}")
    return record


def step_state_path(state_file):
    return str(Path(state_file).with_name("step_state.json"))


def knife_mode_verdict(mode, hardware_kind):
    """('dry'|'real') for --knife-mode auto|dry|real and the hardware kind ('mock'|'real'|None unknown).
    Mock hardware NEVER writes a DOUT. `real` on anything but real hardware is refused."""
    if mode not in ("auto", "dry", "real"):
        raise CutError(f"unknown --knife-mode {mode!r}")
    if mode == "dry":
        return "dry"
    if hardware_kind == "real":
        return "real"
    if mode == "real":
        raise CutError("REFUSED: --knife-mode real needs the real driver (Igus/Rebel, 192.168.3.11)")
    return "dry" if hardware_kind == "mock" else "real"   # auto: unknown hardware only occurs for `knife off`


# ------------------------------------------------------------------------------- ROS side
class Ros:
    def __init__(self):
        import rclpy
        from rcl_interfaces.msg import Log
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
        from rclpy.signals import SignalHandlerOptions
        self.rclpy = rclpy
        # No rclpy SIGINT handler: Ctrl+C must raise KeyboardInterrupt with the ROS context still alive, so the
        # STOP path (executor abort, knife OFF, flags false) can still call services (as tools/knife_io does).
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("left_cut_cli")
        self.log_buffer = []
        self.joints = {}
        self.joints_at = None
        self.node.create_subscription(Log, "/rosout", self._on_log, 1000)
        self.node.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        self.status = None          # latest ~/step_status (dict)
        self.status_at = None
        self.node.create_subscription(
            String, STEP_STATUS_TOPIC, self._on_status,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))

    def _on_log(self, msg):
        self.log_buffer.append((msg.name, msg.msg))

    def _on_status(self, msg):
        try:
            self.status = json.loads(msg.data)
            self.status_at = time.monotonic()
        except ValueError:
            pass

    def _on_joints(self, msg):
        self.joints = dict(zip(msg.name, msg.position))
        self.joints_at = time.monotonic()

    def spin_until(self, future, timeout):
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
        if not future.done():
            raise CutError("service call timed out")
        return future.result()

    def client(self, srv_type, name, wait=10.0):
        client = self.node.create_client(srv_type, name)
        if not client.wait_for_service(timeout_sec=wait):
            raise CutError(f"service {name} not available (is the stack running in this ROS domain?)")
        return client

    def get_parameters(self, node, names, attempts=3):
        from rcl_interfaces.srv import GetParameters
        client = self.client(GetParameters, f"{node}/get_parameters")
        request = GetParameters.Request()
        request.names = list(names)
        for attempt in range(1, attempts + 1):     # read-only: retry is safe (first request may be dropped)
            try:
                result = self.spin_until(client.call_async(request), 10.0)
                return [self._value(v) for v in result.values]
            except CutError:
                if attempt == attempts:
                    raise
                print(f"{node}/get_parameters: no reply, retrying ({attempt}/{attempts})", flush=True)

    @staticmethod
    def _value(value):
        from rcl_interfaces.msg import ParameterType as T
        return {T.PARAMETER_BOOL: lambda v: v.bool_value, T.PARAMETER_INTEGER: lambda v: v.integer_value,
                T.PARAMETER_DOUBLE: lambda v: v.double_value, T.PARAMETER_STRING: lambda v: v.string_value,
                T.PARAMETER_NOT_SET: lambda v: None}.get(value.type, lambda v: None)(value)

    def set_parameter(self, name, value):
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        pv = ParameterValue()
        if isinstance(value, bool):
            pv.type, pv.bool_value = ParameterType.PARAMETER_BOOL, value
        elif isinstance(value, float):
            pv.type, pv.double_value = ParameterType.PARAMETER_DOUBLE, value
        else:
            pv.type, pv.string_value = ParameterType.PARAMETER_STRING, str(value)
        request = SetParameters.Request()
        request.parameters = [Parameter(name=name, value=pv)]
        client = self.client(SetParameters, f"{EXECUTOR}/set_parameters")
        result = self.spin_until(client.call_async(request), 15.0).results[0]
        if not result.successful:
            raise CutError(f"setting {name}={value!r} failed: {result.reason}")

    def set_parameters(self, values):
        """All parameters in ONE atomic request (SetParametersAtomically): the executor validates them together,
        so lowering/raising the blade level and its caps cannot fail (or half apply) on an intermediate
        combination, as the one-by-one SetParameters service would."""
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParametersAtomically
        request = SetParametersAtomically.Request()
        for name, value in values.items():
            pv = ParameterValue()
            if isinstance(value, bool):
                pv.type, pv.bool_value = ParameterType.PARAMETER_BOOL, value
            elif isinstance(value, float):
                pv.type, pv.double_value = ParameterType.PARAMETER_DOUBLE, value
            else:
                pv.type, pv.string_value = ParameterType.PARAMETER_STRING, str(value)
            request.parameters.append(Parameter(name=name, value=pv))
        client = self.client(SetParametersAtomically, f"{EXECUTOR}/set_parameters_atomically")
        result = self.spin_until(client.call_async(request), 20.0).result
        if not result.successful:
            raise CutError(f"setting {', '.join(f'{k}={v!r}' for k, v in values.items())} failed: {result.reason}")

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def step_status(self, wait=3.0, fresh=False):
        """The executor's latest step status (a latched topic: one sample arrives on subscription).
        fresh=True waits for a sample newer than this call."""
        mark = time.monotonic()
        deadline = mark + wait
        while time.monotonic() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
            if self.status is not None and (not fresh or self.status_at > mark):
                return dict(self.status)
        return dict(self.status) if self.status is not None else None

    def get_planned_solution(self):
        from dual_cut_msgs.srv import GetPlannedSolution
        client = self.client(GetPlannedSolution, f"{EXECUTOR}/get_planned_solution")
        response = self.spin_until(client.call_async(GetPlannedSolution.Request()), 30.0)
        if not response.success:
            raise CutError(f"get_planned_solution: {response.message}")
        segments = []
        for seg in response.segments:
            jt = seg.trajectory.joint_trajectory
            segments.append({"stage_name": seg.stage_name, "joint_names": list(jt.joint_names),
                             "last_positions": list(jt.points[-1].positions) if jt.points else [],
                             "duration_s": (jt.points[-1].time_from_start.sec + 1e-9 * jt.points[-1].time_from_start.nanosec)
                             if jt.points else 0.0,
                             "points": len(jt.points)})
        return {"plan_seq": int(response.plan_seq), "snapshot_id": response.snapshot_id, "segments": segments}

    def digital_output(self, service, number, on):
        """(ok, text) of one SetDigitalOutput call (number = the CRI number)."""
        from igus_rebel_msgs.srv import SetDigitalOutput
        client = self.node.create_client(SetDigitalOutput, service)
        if not client.wait_for_service(timeout_sec=3.0):
            return False, f"service {service} not available"
        request = SetDigitalOutput.Request()
        request.output.output = int(number)
        request.output.is_on = bool(on)
        future = client.call_async(request)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=3.0)
        if not future.done() or future.result() is None:
            return False, "no response"
        result = future.result()
        return bool(result.success), result.message

    def cancel_controller_goals(self, controller):
        """Cancel every goal of the trajectory controller's FollowJointTrajectory action (belt and braces next
        to the executor's own cancel). (ok, text): ok only when the service answered with ERROR_NONE."""
        from action_msgs.srv import CancelGoal
        client = self.node.create_client(CancelGoal, f"/{controller}/follow_joint_trajectory/_action/cancel_goal")
        if not client.wait_for_service(timeout_sec=2.0):
            return False, "controller cancel service not available"
        future = client.call_async(CancelGoal.Request())     # zero goal id + zero stamp = all goals
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=3.0)
        if not future.done() or future.result() is None:
            return False, "no response"
        code = future.result().return_code
        text = f"return_code {code}, {len(future.result().goals_canceling)} goal(s) canceling"
        return code == CancelGoal.Response.ERROR_NONE, text

    def dispatch_step(self, session_id, plan_digest, step_index, timeout=15.0):
        """(classification, text) of one bound dispatch request (see classify_dispatch)."""
        from igus_step_msgs.srv import ExecuteStep
        client = self.node.create_client(ExecuteStep, f"{EXECUTOR}/execute_next_planned_step")
        if not client.wait_for_service(timeout_sec=5.0):
            return classify_dispatch(False, None), "service not available"
        request = ExecuteStep.Request()
        request.session_id, request.plan_digest, request.step_index = session_id, plan_digest, int(step_index)
        future = client.call_async(request)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
        response = future.result() if future.done() else None
        return classify_dispatch(True, response), (response.message if response else f"no response within {timeout:g} s")

    # --- knife supervisor (tools/left_arm_single/knife_supervisor.py)
    def _knife_state_sub(self):
        if getattr(self, "_knife_sub", None) is None:
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            from std_msgs.msg import String
            self.knife_state_msg = None
            self.knife_state_at = None

            def on_state(msg):
                try:
                    self.knife_state_msg = json.loads(msg.data)
                    self.knife_state_at = time.monotonic()
                except ValueError:
                    pass
            self._knife_sub = self.node.create_subscription(
                String, "/left_cut/knife_state", on_state,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
            self._knife_pub = self.node.create_publisher(String, "/left_cut/knife_cmd", 10)
            self._knife_cmd_id = int(time.time()) % 100000 * 100

    def knife_supervisor_state(self, wait=1.0):
        """Latest supervisor state if it is alive (published < 2 s ago), else None."""
        self._knife_state_sub()
        end = time.monotonic() + wait
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
            if self.knife_state_at is not None and time.monotonic() - self.knife_state_at < 2.0 and \
                    time.time() - self.knife_state_msg.get("t", 0) < 3.0:
                return dict(self.knife_state_msg)
        return None

    def ensure_knife_supervisor(self, dry, service):
        if self.knife_supervisor_state(1.5) is not None:
            return
        unit = f"left-knife-supervisor-{os.environ['ROS_DOMAIN_ID']}"
        env = [f"--setenv=ROS_DOMAIN_ID={os.environ['ROS_DOMAIN_ID']}"]
        if os.environ.get("ROS_LOCALHOST_ONLY"):
            env.append(f"--setenv=ROS_LOCALHOST_ONLY={os.environ['ROS_LOCALHOST_ONLY']}")
        script = (f"source /opt/ros/humble/setup.bash; source {REPO}/install/setup.bash; exec nice -n 10 python3 "
                  f"{Path(__file__).resolve().parent / 'knife_supervisor.py'} --service {service}"
                  + (" --dry-run" if dry else ""))
        subprocess.run(["systemctl", "--user", "reset-failed", unit], capture_output=True)
        done = subprocess.run(["systemd-run", "--user", f"--unit={unit}", "--collect", "--quiet", *env,
                               "bash", "-c", script], capture_output=True, text=True, timeout=20)
        if done.returncode != 0:
            raise CutError(f"cannot start the knife supervisor unit: {done.stderr.strip()}")
        print(f"knife supervisor started as systemd --user unit {unit}")
        if self.knife_supervisor_state(10.0) is None:
            raise CutError("the knife supervisor did not come up")

    def knife_supervisor_command(self, command, wait=5.0):
        """Publish one command and wait for its acknowledgement: (ok, text)."""
        self._knife_state_sub()
        self._knife_cmd_id += 1
        cmd_id = self._knife_cmd_id
        from std_msgs.msg import String
        self._knife_pub.publish(String(data=json.dumps({**command, "id": cmd_id})))
        end = time.monotonic() + wait
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
            msg = self.knife_state_msg
            if msg and msg.get("last_cmd_id") == cmd_id:
                return bool(msg.get("last_cmd_ok")), msg.get("last_cmd_text", "")
        return False, "no acknowledgement from the knife supervisor"

    def standstill(self, window=0.6, tol=0.001):
        """True when /joint_states stay within `tol` rad of their first sample for `window` s (at least 3 fresh samples)."""
        end = time.monotonic() + window
        first, count, last_at = None, 0, None
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            if self.joints_at is None or self.joints_at == last_at or time.monotonic() - self.joints_at > 0.5:
                continue
            last_at = self.joints_at
            now = dict(self.joints)
            if first is None:
                first = now
            elif any(abs(now[k] - first[k]) > tol for k in first if k in now):
                return False
            count += 1
        return first is not None and count >= 3

    def lookup_tf(self, target, source, wait=1.0):
        """(position list, quat xyzw tuple) of `source` in `target`, or None when the frame is not available."""
        try:
            import tf2_ros
            from rclpy.duration import Duration
            from rclpy.time import Time
        except ImportError:
            return None
        if getattr(self, "_tf_buffer", None) is None:
            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self.node)
            self.spin_for(1.0)
        end = time.monotonic() + wait
        while True:
            try:
                tf = self._tf_buffer.lookup_transform(target, source, Time(), timeout=Duration(seconds=0.0))
                t, q = tf.transform.translation, tf.transform.rotation
                return [t.x, t.y, t.z], (q.x, q.y, q.z, q.w)
            except Exception:  # noqa: BLE001
                if time.monotonic() > end:
                    return None
                self.spin_for(0.1)

    def grab_messages(self, topics, kinds, wait=5.0):
        """One message per topic (name -> topic, name -> 'image'|'info'); missing ones are absent from the result."""
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        got, subs = {}, []
        for name, topic in topics.items():
            msg_type = Image if kinds[name] == "image" else CameraInfo
            subs.append(self.node.create_subscription(msg_type, topic, lambda m, n=name: got.setdefault(n, m),
                                                      qos_profile_sensor_data))
        end = time.monotonic() + wait
        while time.monotonic() < end and len(got) < len(topics):
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        for sub in subs:
            self.node.destroy_subscription(sub)
        return got

    def scene_has_carton(self, carton_id="detected_carton"):
        from moveit_msgs.msg import PlanningSceneComponents
        from moveit_msgs.srv import GetPlanningScene
        client = self.client(GetPlanningScene, "/get_planning_scene")
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        response = self.spin_until(client.call_async(request), 10.0)
        return carton_id in [o.id for o in response.scene.world.collision_objects]

    def trigger(self, name, timeout):
        from std_srvs.srv import Trigger
        client = self.client(Trigger, name)
        return self.spin_until(client.call_async(Trigger.Request()), timeout)

    def hardware_identity(self):
        """Verdict from the controller_manager's robot_description (the driver) and, as a cross-check,
        robot_state_publisher's, plus the loaded hardware components."""
        from controller_manager_msgs.srv import ListHardwareComponents
        descriptions = {}
        for node in ("/controller_manager", "/robot_state_publisher"):
            try:
                value = self.get_parameters(node, ["robot_description"])[0]
            except CutError:
                value = None
            if value:
                descriptions[node] = parse_hardware(value)
        if "/controller_manager" not in descriptions:
            raise CutError("REFUSED: cannot read robot_description from /controller_manager "
                           "(driver not running in this ROS domain?)")
        if len(set(descriptions.values())) != 1:
            raise CutError(f"REFUSED: robot_description of the driver nodes disagree: {descriptions}")
        client = self.client(ListHardwareComponents, "/controller_manager/list_hardware_components")
        components = self.spin_until(client.call_async(ListHardwareComponents.Request()), 10.0).component
        if not components:
            raise CutError("REFUSED: controller_manager reports no hardware components")
        plugin, ip = descriptions["/controller_manager"]
        return identity_verdict(plugin, ip, [c.class_type for c in components])

    def fresh_joints(self, max_age=2.0, wait=5.0):
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
            if self.joints_at is not None and time.monotonic() - self.joints_at < max_age:
                return dict(self.joints)
        raise CutError("no fresh /joint_states")

    def robot_state(self, joints):
        from moveit_msgs.msg import RobotState
        state = RobotState()
        state.joint_state.name = list(joints)
        state.joint_state.position = [float(v) for v in joints.values()]
        return state

    def tool_pose(self, joints, tool_link):
        """FK of tool_link in base_link for the given joints through move_group's /compute_fk:
        (xyz ndarray, quaternion xyzw tuple)."""
        from moveit_msgs.srv import GetPositionFK
        client = self.client(GetPositionFK, "/compute_fk")
        request = GetPositionFK.Request()
        request.header.frame_id = "base_link"
        request.fk_link_names = [tool_link]
        request.robot_state = self.robot_state(joints)
        response = self.spin_until(client.call_async(request), 10.0)
        if response.error_code.val != 1 or not response.pose_stamped:
            raise CutError(f"compute_fk failed (error code {response.error_code.val})")
        pose = response.pose_stamped[0].pose
        return (np.array([pose.position.x, pose.position.y, pose.position.z]),
                (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w))

    def shutdown(self):
        try:
            self.node.destroy_node()
            if self.rclpy.ok():
                self.rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


def require_domain():
    domain = os.environ.get("ROS_DOMAIN_ID")
    if not domain:
        raise CutError("REFUSED: ROS_DOMAIN_ID is not set. Set it explicitly (real cell: the operator's domain; "
                       "mock: an unused one with ROS_LOCALHOST_ONLY=1).")
    print(f"ROS_DOMAIN_ID={domain} ROS_LOCALHOST_ONLY={os.environ.get('ROS_LOCALHOST_ONLY', '<unset>')}")
    return domain


def _typed(raw):
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    try:
        return float(raw) if any(c in raw for c in ".eE") else raw
    except ValueError:
        return raw


def tool_link_of(ros):
    return ros.get_parameters(EXECUTOR, ["tool_link"])[0] or "xeg32_tool_tip"


# --------------------------------------------------------------------------------- commands
def middle_stop_flag(ros):
    """The executor's middle_debug_stop_at_cut_start (True / False), None when it cannot be read or does not exist
    (an executor build without the parameter)."""
    try:
        values = ros.get_parameters(EXECUTOR, ["middle_debug_stop_at_cut_start"])
    except Exception:  # noqa: BLE001
        return None
    return values[0] if values and isinstance(values[0], bool) else None


def cmd_plan_top(args, ros):
    """`plan --cut top --stop-at cut-start`: the full top cut is planned, only the motion up to and including the
    penetration is retained (executor middle_debug_stop_at_cut_start). `args.top_params` (optional dict) replaces
    the default parameter set (the right tool adds its own); the record carries it as expected_params."""
    stop_at = getattr(args, "stop_at", "approach")
    if stop_at not in TOP_STOP_AT_CHOICES:
        raise CutError("REFUSED: `plan --cut top` needs --stop-at cut-start (the executor has no approach-only stop "
                       "for the top seam, and this tool has no full top cut)")
    if getattr(args, "full", False) or args.level is not None or args.window is not None:
        raise CutError("--full / --level / --window belong to the face cut, not to --cut top")
    if getattr(args, "entry", "lateral") != "lateral":
        raise CutError("--entry is for the face cut only")
    kind, text = ros.hardware_identity()
    print(f"hardware: {kind} ({text})")
    state_file = Path(args.state)
    state_file.unlink(missing_ok=True)        # a failed plan leaves no record
    if args.snapshot:
        ros.set_parameter("external_snapshot_file", str(Path(args.snapshot).resolve()))
    snapshot = ros.get_parameters(EXECUTOR, ["external_snapshot_file"])[0]
    if not snapshot or not Path(snapshot).is_file():
        raise CutError(f"the executor's external_snapshot_file '{snapshot}' is not a file")
    try:
        top = lg.read_top_snapshot(snapshot)           # also refuses a frame_id other than base_link
    except lg.GeometryError as exc:
        raise CutError(str(exc)) from exc
    sha = file_sha256(snapshot)
    params = dict(getattr(args, "top_params", None) or top_plan_params(stop_at))
    if params.get("middle_debug_stop_at_cut_start") is not True or params.get("cut_pattern") != "middle_only":
        raise CutError("internal: the top plan parameters must be middle_only with middle_debug_stop_at_cut_start true")
    reverse = bool(params.get("middle_cut_reverse_travel"))
    extras = {}
    for item in args.set or []:
        name, _, raw = item.partition("=")
        if name in EXEC_FLAGS:
            raise CutError(f"--set {name}: the execution flags are only set by `execute`")
        extras[name] = _typed(raw)
    # ONE atomic request: the executor validates the combination (the top stop is mutually exclusive with both left stops)
    ros.set_parameters({**extras, **params})
    print(f"executor: top cut, stop-at {stop_at}; external_snapshot_file={snapshot} "
          + " ".join(f"{k}={v}" for k, v in params.items()) + (f" {' '.join(args.set)}" if args.set else ""))
    start = time.monotonic()
    response = ros.trigger(f"{EXECUTOR}/plan_h_cut", args.timeout)
    print(f"plan_h_cut success={response.success} in {time.monotonic() - start:.1f} s")
    print(f"message: {response.message}")
    if not response.success:
        return 1
    if "middle_debug_stop_at_cut_start" not in response.message or "CUT-START DEBUG" not in response.message:
        raise CutError("the executor's plan is not the top cut-start debug plan (is the executor build too old?); "
                       "not recording it (nothing was armed). Check the executor build, then plan again.")
    approach = parse_approach_message(response.message)
    end_state = approach["joints_rad"]
    tool_link = tool_link_of(ros)
    tip = np.array(approach["position"])
    fk_tip, _ = ros.tool_pose(end_state, tool_link)
    fk_miss = float(np.linalg.norm(fk_tip - tip))
    if fk_miss > FK_CHECK_TOL_M:
        raise CutError(f"the message's cut-start pose is {fk_miss * 1e3:.1f} mm from the FK of its own joints "
                       f"({tool_link}); not recording the plan")
    report = lg.top_stop_report(tip, top["seam_start"], top["seam_end"], top["normal"], reverse=reverse)
    top_stop_sanity(report)
    record = {"cut": "top", "snapshot": snapshot, "snapshot_sha256": sha, "planned_at": time.time(),
              "domain": os.environ["ROS_DOMAIN_ID"], "message": response.message,
              "end_state": end_state, "hover_pose": approach, "tool_link": tool_link,
              "fk_miss_mm": fk_miss * 1e3, "stop_report": report, "hardware": kind, "stop_at": stop_at,
              "entry": None, "expected_params": params, "reverse_travel": reverse}
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(record, indent=2) + "\n")
    print(f"planned TOP CUT-START end pose ({tool_link}; message pose, FK of its joints agrees to {fk_miss * 1e3:.2f} mm):")
    print(lg.format_top_report(report))
    print("end joints (deg): " + " ".join(f"{k}={math.degrees(v):.1f}" for k, v in end_state.items()))
    print("NOTE: the tool/carton contact allowance stays active in the scene after this stop (cleared by the next plan / "
          "clear_plan); the knife is NOT switched by this tool.")
    print(f"Plan retained; record {state_file}. Inspect it in RViz, then: execute (left_cut.py, or right_cut.py on the right arm)")
    return 0


def cmd_plan(args, ros):
    if getattr(args, "cut", "face") == "top":
        return cmd_plan_top(args, ros)
    if args.full:
        if getattr(args, "entry", "lateral") != "lateral":
            raise CutError("--entry diagonal is for the approach-only / cut-start debug plans, not for `plan --full` (step mode)")
        return plan_full(args, ros)
    if args.level is not None or args.window is not None:
        raise CutError("--level / --window belong to the full step-mode plan: add --full")
    kind, text = ros.hardware_identity()
    print(f"hardware: {kind} ({text})")
    state_file = Path(args.state)
    state_file.unlink(missing_ok=True)        # a failed plan leaves no record
    if args.snapshot:
        ros.set_parameter("external_snapshot_file", str(Path(args.snapshot).resolve()))
    snapshot = ros.get_parameters(EXECUTOR, ["external_snapshot_file"])[0]
    if not snapshot or not Path(snapshot).is_file():
        raise CutError(f"the executor's external_snapshot_file '{snapshot}' is not a file")
    points, normal = lg.read_snapshot(snapshot)          # also refuses a frame_id other than base_link
    sha = file_sha256(snapshot)
    stop_at = getattr(args, "stop_at", "approach")
    entry = getattr(args, "entry", "lateral")
    plan_params = plan_params_for(stop_at, entry)
    extras = {}
    for item in args.set or []:
        name, _, raw = item.partition("=")
        if name in EXEC_FLAGS:
            raise CutError(f"--set {name}: the execution flags are only set by `execute`")
        extras[name] = _typed(raw)
    if middle_stop_flag(ros) is True:
        # a former `plan --cut top` left the top stop flag true; the executor refuses it with left_only
        extras["middle_debug_stop_at_cut_start"] = False
        print("note: middle_debug_stop_at_cut_start was true (an earlier top plan); setting it false for this face plan")
    # ONE atomic request (the executor validates the combination: the two stop flags are mutually exclusive, the
    # diagonal entry needs a blade down-angle >= 10 deg, ...)
    ros.set_parameters({**extras, **plan_params})
    print(f"executor: stop-at {stop_at}; entry {entry}; external_snapshot_file={snapshot} " + " ".join(f"{k}={v}" for k, v in plan_params.items())
          + (f" {' '.join(args.set)}" if args.set else ""))
    start = time.monotonic()
    response = ros.trigger(f"{EXECUTOR}/plan_h_cut", args.timeout)
    print(f"plan_h_cut success={response.success} in {time.monotonic() - start:.1f} s")
    print(f"message: {response.message}")
    if not response.success:
        if "collision gate" in response.message:
            print("hint: the left cut gate trim is not used for left_debug_stop_at_approach. If the gate contact is "
                  "in the stroke, `plan --set left_cut_extend_to_corners=false` plans the nominal cut instead "
                  "(its approach pose differs from the dual cell's extended one).")
        return 1
    approach = parse_approach_message(response.message)
    end_state = approach["joints_rad"]
    tool_link = tool_link_of(ros)
    tip = np.array(approach["position"])
    fk_tip, _ = ros.tool_pose(end_state, tool_link)
    fk_miss = float(np.linalg.norm(fk_tip - tip))
    if fk_miss > FK_CHECK_TOL_M:
        raise CutError(f"the message's hover pose is {fk_miss * 1e3:.1f} mm from the FK of its own joints "
                       f"({tool_link}); not recording the plan")
    report = lg.stop_report(tip, points, normal)
    record = {"snapshot": snapshot, "snapshot_sha256": sha, "planned_at": time.time(),
              "domain": os.environ["ROS_DOMAIN_ID"], "message": response.message,
              "end_state": end_state, "hover_pose": approach, "tool_link": tool_link,
              "fk_miss_mm": fk_miss * 1e3, "stop_report": report, "hardware": kind, "stop_at": stop_at,
              "entry": entry, "entry_summary": parse_entry_summary(response.message)}
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(record, indent=2) + "\n")
    print(f"planned {'CUT-START' if stop_at == 'cut-start' else 'APPROACH'} end pose ({tool_link}; message pose, FK of its joints agrees to {fk_miss * 1e3:.2f} mm):")
    print(lg.format_report(report))
    if record["entry_summary"]:
        print(f"entry mode {entry}: {record['entry_summary']}")
    print("end joints (deg): " + " ".join(f"{k}={math.degrees(v):.1f}" for k, v in end_state.items()))
    print(f"Plan retained; record {state_file}. Inspect it in RViz, then: left_cut.py execute")
    return 0


def disarm(ros):
    ok = True
    for flag in EXEC_FLAGS:
        done = False
        for attempt in range(3):
            try:
                ros.set_parameter(flag, False)
                done = True
                break
            except Exception as exc:  # noqa: BLE001
                print(f"WARNING: could not set {flag} false (attempt {attempt + 1}): {exc}")
        ok = ok and done
    if ok:
        print("execution_enabled and debug_motion_execution_enabled set to false")
    else:
        print("ERROR: an execution flag may STILL BE TRUE. Run: left_cut.py disarm")
    return ok


def cmd_disarm(args, ros):
    return 0 if disarm(ros) else 1


def confirm_real(kind, what):
    if kind != "real":
        return True
    print(f"\nREAL ROBOT: the LEFT arm at {LEFT_CONTROLLER_IP} will move ({what}). Keep the e-stop in reach.")
    if input("Type `yes` to execute: ").strip() != "yes":
        print("not confirmed; nothing executed")
        return False
    return True


def cmd_execute(args, ros):
    kind, text = ros.hardware_identity()
    print(f"hardware identity OK: {kind} ({text})")
    state_file = args.state
    state = read_state(state_file)
    stop_at = (state or {}).get("stop_at", "approach")
    is_top = (state or {}).get("cut") == "top"
    if is_top:
        # top cut-start debug plan: the parameters to compare are the recorded top set (the right tool's included)
        names = ["external_snapshot_file", *((state or {}).get("expected_params") or {}), *EXEC_FLAGS]
    else:
        names = ["external_snapshot_file", *plan_params_for(stop_at, (state or {}).get("entry", "lateral")), *EXEC_FLAGS]
    params = dict(zip(names, ros.get_parameters(EXECUTOR, names)))
    check_execute_preconditions(state, params, state_file)
    print(f"retained {'TOP ' if is_top else ''}{stop_at} debug plan from {state['snapshot']}\n  {state['message']}")
    print(lg.format_top_report(state["stop_report"]) if is_top else lg.format_report(state["stop_report"]))
    if is_top:
        what = ("move to the TOP cut start with the blade INSIDE the carton top (the knife is NOT switched by this "
                "command; the tool/carton contact allowance stays active after the stop)")
    elif stop_at == "cut-start":
        what = ("move to the left side-cut start point with the blade INSIDE the face (the knife is NOT "
                "switched by this command)")
    else:
        what = "approach to the left side-cut stop pose"
    if not confirm_real(kind, what):
        return 1
    armed = False
    try:
        ros.log_buffer.clear()
        for flag in EXEC_FLAGS:
            ros.set_parameter(flag, True)
            armed = True
        response = ros.trigger(f"{EXECUTOR}/execute_planned_h_cut", 60.0)
        print(f"execute_planned_h_cut: success={response.success} message={response.message}")
        if not response.success:
            return 1
        print(f"dispatched; waiting up to {args.timeout:.0f} s for '{DONE_TEXT}' ...")
        deadline = time.monotonic() + args.timeout
        done = False
        while time.monotonic() < deadline and not done:
            ros.rclpy.spin_once(ros.node, timeout_sec=0.2)
            while ros.log_buffer:
                name, text_ = ros.log_buffer.pop(0)
                if name != EXECUTOR_NAME:
                    continue
                if DONE_TEXT in text_:
                    print(DONE_TEXT)
                    done = True
                elif any(fail in text_ for fail in FAIL_TEXTS):
                    print(f"EXECUTION FAILED: {text_}")
                    return 1
        if not done:
            print(f"TIMEOUT: no completion message within {args.timeout:.0f} s; the arm may still be moving. "
                  "Use the pendant / e-stop if needed.")
            return 1
        time.sleep(0.5)
        return check_final_pose(ros, state)
    except KeyboardInterrupt:
        print("\nInterrupted. Note: a trajectory already dispatched keeps running; stop the arm with the "
              "pendant / e-stop.")
        return 130
    finally:
        if armed:
            disarm(ros)


def check_final_pose(ros, state):
    joints = ros.fresh_joints()
    err = joint_error(state["end_state"], joints)
    tip, _ = ros.tool_pose({k: joints[k] for k in state["end_state"]}, state["tool_link"])
    print_report = None
    if state.get("cut") == "top":
        top = lg.read_top_snapshot(state["snapshot"])
        print_report = lg.format_top_report(lg.top_stop_report(
            tip, top["seam_start"], top["seam_end"], top["normal"], reverse=bool(state.get("reverse_travel"))))
    else:
        points, normal = lg.read_snapshot(state["snapshot"])
        print_report = lg.format_report(lg.stop_report(tip, points, normal))
    print(f"arm is at the {'top ' if state.get('cut') == 'top' else ''}{state.get('stop_at', 'approach')} stop pose: "
          f"max joint error vs the plan {err:.5f} rad")
    print(print_report)
    if not err <= JOINT_TOL_RAD:
        print(f"WARNING: the final joints differ from the plan by more than {JOINT_TOL_RAD} rad")
        return 1
    return 0


def cmd_retract(args, ros):
    kind, text = ros.hardware_identity()
    print(f"hardware identity OK: {kind} ({text})")
    if args.clear_carton and kind != "mock":
        raise CutError("REFUSED: --clear-carton exists for the MOCK only. Recovery with the blade in the carton on the "
                       "real arm: knife OFF, then pendant / teleop out by hand.")
    from moveit_msgs.action import ExecuteTrajectory
    from moveit_msgs.srv import GetCartesianPath
    from rclpy.action import ActionClient
    # the newer of the approach-only plan record and the step plan record (the latter is what exists after a stop)
    candidates = [r for r in (read_state(args.state), read_state(step_state_path(args.state))) if r]
    state = max(candidates, key=lambda r: r.get("planned_at", 0.0)) if candidates else None
    snapshot = ros.get_parameters(EXECUTOR, ["external_snapshot_file"])[0]
    group, tool_link = ros.get_parameters(EXECUTOR, ["planning_group", "tool_link"])
    group, tool_link = group or "igus_rebel_arm", tool_link or "xeg32_tool_tip"
    # lead 2026-12-08 (Astra review): never faster than the contact scalings while the blade may be in the carton
    for name, value, cap in (("--velocity-scaling", args.velocity_scaling, RETRACT_VELOCITY_SCALING),
                             ("--acceleration-scaling", args.acceleration_scaling, RETRACT_ACCELERATION_SCALING)):
        if not (math.isfinite(value) and 0.0 < value <= cap):
            raise CutError(f"REFUSED: {name} {value} must be > 0 and <= {cap} (the executor contact scaling)")
    joints = ros.fresh_joints()
    tip, quat = ros.tool_pose(joints, tool_link)
    top_retract = bool(state and state.get("cut") == "top")
    if top_retract:
        # after a top cut-start stop: straight UP along the top surface normal (face retract below is unchanged)
        try:
            top = lg.read_top_snapshot(snapshot)
        except lg.GeometryError as exc:
            raise CutError(str(exc)) from exc
        waypoint, outward = check_top_retract_preconditions(state, snapshot, args.state, tip, top, args.mm, joints)
        reverse = bool(state.get("reverse_travel"))

        def describe(t):
            return lg.format_top_report(lg.top_stop_report(t, top["seam_start"], top["seam_end"], top["normal"], reverse))
    else:
        points, normal = lg.read_snapshot(snapshot)
        waypoint, outward = check_retract_preconditions(state, snapshot, args.state, tip, points, normal, args.mm)

        def describe(t):
            return lg.format_report(lg.stop_report(t, points, normal))
    if args.clear_carton:
        # (mock only) A blade stopped INSIDE the carton starts the straight path in collision with the carton object, so
        # move_group refuses it (fraction 0). The geometry above already proved the move goes straight OUT of
        # the face; the other scene objects (table, camera pole, parked arm) are still checked.
        print("--clear-carton: removing the carton collision object from move_group's scene first")
        cleared = ros.trigger(f"{EXECUTOR}/clear_plan", 20.0)
        if not cleared.success:
            raise CutError(f"REFUSED: clear_plan: {cleared.message}")
        deadline = time.monotonic() + 8.0
        while ros.scene_has_carton():
            if time.monotonic() > deadline:
                raise CutError("REFUSED: the carton is still in the scene after clear_plan")
            ros.spin_for(0.5)
    print(f"current tip -> retract {args.mm:g} mm " +
          (f"straight up along the top surface normal {[round(float(v), 4) for v in outward]}:" if top_retract else
           f"along the face normal {[round(v, 4) for v in outward]}:"))
    print(describe(tip))
    from geometry_msgs.msg import Pose
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in waypoint)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quat
    request = GetCartesianPath.Request()
    request.header.frame_id = "base_link"
    request.start_state = ros.robot_state(joints)
    request.group_name, request.link_name = group, tool_link
    request.waypoints = [pose]
    request.max_step, request.jump_threshold = 0.005, 0.0
    request.avoid_collisions = True
    request.max_velocity_scaling_factor = args.velocity_scaling
    request.max_acceleration_scaling_factor = args.acceleration_scaling
    client = ros.client(GetCartesianPath, "/compute_cartesian_path")
    result = ros.spin_until(client.call_async(request), 30.0)
    points_traj = result.solution.joint_trajectory.points
    print(f"compute_cartesian_path: fraction={result.fraction:.4f} points={len(points_traj)} "
          f"error_code={result.error_code.val}")
    if result.error_code.val != 1 or result.fraction < 0.9999 or len(points_traj) < 2:
        raise CutError("REFUSED: the straight retract (tool orientation kept) is not fully collision free / reachable: "
                       f"fraction {result.fraction:.4f} = about {result.fraction * args.mm:.0f} of {args.mm:g} mm "
                       "(joint 5 / the wrist usually limits it). Retry with a shorter --mm, or use teleop to back out")
    times = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in points_traj]
    if not all(b >= a for a, b in zip(times, times[1:])) or times[-1] <= 0.0:
        raise CutError("REFUSED: the retract trajectory has no valid timing")
    names = list(result.solution.joint_trajectory.joint_names)
    start_err = joint_error(dict(zip(names, points_traj[0].positions)), joints)
    if start_err > 0.01:
        raise CutError(f"REFUSED: the retract starts {start_err:.4f} rad from the current joints")
    end_tip, _ = ros.tool_pose(dict(zip(names, points_traj[-1].positions)), tool_link)
    miss = float(np.linalg.norm(end_tip - waypoint))
    if miss > 0.001:
        raise CutError(f"REFUSED: the retract ends {miss * 1e3:.2f} mm from the requested point")
    print(f"retract trajectory: {times[-1]:.1f} s, ends at "
          f"{describe(end_tip).splitlines()[0]}")
    if not confirm_real(kind, f"retract {args.mm:g} mm " + ("straight up along the top surface normal" if top_retract
                                                          else "along the face normal")):
        return 1
    # re-measure the start immediately before sending (the plan above is seconds old)
    start_err_now = joint_error(dict(zip(names, points_traj[0].positions)), ros.fresh_joints())
    if start_err_now > 0.005:
        raise CutError(f"REFUSED: the arm moved: the retract starts {start_err_now:.4f} rad from the joints "
                       "measured just before sending; run retract again")
    action = ActionClient(ros.node, ExecuteTrajectory, "/execute_trajectory")
    if not action.wait_for_server(timeout_sec=10.0):
        raise CutError("/execute_trajectory is not available (move_group not running with controllers?)")
    goal = ExecuteTrajectory.Goal()
    goal.trajectory = result.solution
    handle_future = action.send_goal_async(goal)
    ros.spin_until(handle_future, 15.0)
    handle = handle_future.result()
    if not handle.accepted:
        raise CutError("the retract trajectory was rejected by move_group")
    result_future = handle.get_result_async()
    try:
        deadline = time.monotonic() + times[-1] * 2 + 30.0
        while time.monotonic() < deadline and not result_future.done():
            ros.rclpy.spin_once(ros.node, timeout_sec=0.2)
        if not result_future.done():
            handle.cancel_goal_async()
            print("TIMEOUT: retract did not finish; cancel requested. Use the pendant / e-stop if needed.")
            return 1
        code = result_future.result().result.error_code.val
        print(f"execute_trajectory error_code={code}")
        if code != 1:
            return 1
    except KeyboardInterrupt:
        handle.cancel_goal_async()
        ros.rclpy.spin_once(ros.node, timeout_sec=0.5)
        print("\nInterrupted: cancel requested for the retract; check the arm / use the pendant / e-stop.")
        return 130
    time.sleep(0.5)
    final = ros.fresh_joints()
    tip_end, _ = ros.tool_pose(final, tool_link)
    print(f"retract done: tip is {float(np.linalg.norm(tip_end - waypoint)) * 1e3:.2f} mm from the target")
    print(describe(tip_end))
    return 0


# ------------------------------------------------------------------------- step execution: commands
class Knife:
    """The left arm's knife output (iRC DOut31 = CRI DOUT 30). ON is written ONLY by the knife supervisor process
    (knife_supervisor.py: bounded lifetime, executor heartbeat, OFF on abort / unresolved / done / its own exit),
    never by this CLI, so it cannot outlive a dead CLI. OFF is requested from the supervisor AND written directly
    (belt and braces). mode 'dry' writes NOTHING (mock hardware always; `--knife-mode dry` on the real arm is a
    rehearsal). The driver publishes no DOUT readback: confirmation = the service result."""

    def __init__(self, ros, mode, service, log, session_id=None, off_after_index=None):
        self.ros, self.mode, self.service, self.log = ros, mode, service, log
        self.session_id, self.off_after_index = session_id, off_after_index

    @property
    def dry(self):
        return self.mode == "dry"

    def _write(self, on):
        if self.dry:
            return True, "dry-run (no DOUT written)"
        try:
            return self.ros.digital_output(self.service, KNIFE_DOUT - KNIFE_CRI_OFFSET, on)
        except Exception as exc:  # noqa: BLE001
            if on:
                raise
            # OFF must get out even when this process's ROS context is gone: tools/knife_io in a new process.
            print(f"knife OFF through this node failed ({exc}); trying tools/knife_io/knife_dout.py", flush=True)
            done = subprocess.run(
                [sys.executable, str(REPO / "tools" / "knife_io" / "knife_dout.py"), "--dout", str(KNIFE_DOUT),
                 "--service", self.service, "off"], capture_output=True, text=True, timeout=20)
            return done.returncode == 0 and "sent" in done.stdout, (done.stdout + done.stderr).strip()[-200:]

    def on(self, max_on_s):
        """(Re-)arm the knife ON for at most max_on_s through the supervisor. Raises CutError when not confirmed."""
        try:
            self.ros.ensure_knife_supervisor(self.dry, self.service)
            deadline = time.monotonic() + 8.0
            while True:
                ok, text = self.ros.knife_supervisor_command(
                    {"cmd": "on", "max_on_s": float(max_on_s), "off_after_index": self.off_after_index,
                     "session_id": self.session_id})
                # a freshly started supervisor has not heard the executor's 2 Hz heartbeat yet: retry that one reason
                if ok or "heartbeat" not in text or time.monotonic() > deadline:
                    break
                time.sleep(0.5)
        except CutError as exc:
            ok, text = False, str(exc)
        self.log("knife", state="on", ok=ok, dry_run=self.dry, text=text, max_on_s=round(float(max_on_s), 1))
        print(f"KNIFE ON  ({'DRY-RUN, no DOUT written' if self.dry else f'DOut{KNIFE_DOUT}'}, supervisor, "
              f"max {float(max_on_s):.0f} s): {'ok' if ok else 'FAILED'} {text}", flush=True)
        if not ok:
            self.off()
            raise CutError(f"REFUSED: the knife could not be switched on ({text}); the step is not dispatched")

    def off(self, attempts=3):
        """True when OFF was confirmed (the supervisor's or the direct service result). Never raises."""
        sup_ok = None
        try:
            if self.ros.knife_supervisor_state(0.3) is not None:
                sup_ok = self.ros.knife_supervisor_command({"cmd": "off"}, wait=3.0)[0]
        except Exception as exc:  # noqa: BLE001
            print(f"knife supervisor OFF request failed: {exc}", flush=True)
        ok, text = False, "not tried"
        for _ in range(attempts):
            try:
                ok, text = self._write(False)
            except Exception as exc:  # noqa: BLE001
                ok, text = False, f"exception {exc}"
            if ok:
                break
            time.sleep(0.2)
        ok = ok or bool(sup_ok)
        self.log("knife", state="off", ok=ok, dry_run=self.dry, text=text, supervisor_ok=sup_ok)
        print(f"KNIFE OFF ({'DRY-RUN, no DOUT written' if self.dry else f'DOut{KNIFE_DOUT}'}): "
              f"{'ok' if ok else 'FAILED'} {text}", flush=True)
        if not ok:
            print("!!! THE KNIFE MAY STILL BE ON. Switch it off at the pendant / power switch / run "
                  "`left_cut.py knife off` until it reports ok.", flush=True)
        return ok

    def shutdown_supervisor(self):
        try:
            if self.ros.knife_supervisor_state(0.3) is not None:
                self.ros.knife_supervisor_command({"cmd": "shutdown"}, wait=3.0)
        except Exception:  # noqa: BLE001
            pass


def hardware_kind_or_none(ros):
    try:
        return ros.hardware_identity()[0]
    except CutError:
        return None


def make_knife(args, ros, kind, record_log):
    mode = knife_mode_verdict(args.knife_mode, kind)
    knife = Knife(ros, mode, args.knife_service, record_log)
    if knife.dry:
        print("KNIFE MODE: dry-run (no DOUT is written)" + (" -- real arm, rehearsal" if kind == "real" else ""))
    return knife


def save_record(path, record):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)


def wait_plan_status(ros, plan_id, wait=8.0):
    deadline = time.monotonic() + wait
    status = None
    while time.monotonic() < deadline:
        status = ros.step_status(wait=0.5)
        if status and status.get("plan_id") == plan_id and status.get("plan_present"):
            return status
    raise CutError(f"the executor's step status does not show plan {plan_id} ({status and status.get('note')})")


def print_step_plan(record):
    summ = record["summary"]
    print(f"\nFULL left cut planned (level {record['level'] if record['level'] is not None else 'YAML'}, "
          f"tape window {record['window_m'] * 1e3:g} mm, plan {record['plan_id']}, snapshot {record['snapshot_id']}):")
    if summ["kept_mm"] is not None:
        print(f"  kept length            : {summ['kept_mm']:.1f} mm ({summ['from_mm']:.1f} .. {summ['to_mm']:.1f} mm "
              f"from {summ['from_label']})")
    if summ["start_vs_seam_mm"] is not None:
        print(f"  start / end vs seam    : {summ['start_vs_seam_mm']:+.1f} mm / {summ['end_vs_seam_mm']:+.1f} mm "
              f"(seam at {summ['seam_mm']:.1f} mm)")
    if summ["achieved_down_deg"]:
        print("  achieved down (min/med/max): " + " / ".join(f"{v:.1f}" for v in summ["achieved_down_deg"]) + " deg")
    if summ["max_theta_p_deg"] is not None:
        print(f"  max theta_p            : {summ['max_theta_p_deg']:.2f} deg")
    if summ["stroke_s"] is not None:
        print(f"  cut stroke             : {summ['stroke_s']:.1f} s")
    if summ["first_transit_skipped"]:
        print("  first transit skipped  : the arm already stands at the hover pose (replan from this pose)")
    print(f"steps ({len(record['steps'])}):\n{format_steps(record['steps'], record['off_after_index'])}")


def plan_full(args, ros, replan=False):
    kind, text = ros.hardware_identity()
    print(f"hardware: {kind} ({text})")
    state_file = step_state_path(args.state)
    prev = read_state(state_file)
    if replan:
        if prev is None and args.level is None and args.window is None:
            raise CutError("no earlier step plan: use `plan --full --level L --window M` first")
        level = validate_level(args.level) if args.level is not None else (prev or {}).get("level")
        window = validate_window(args.window) if args.window is not None else (prev or {}).get("window_m", DEFAULT_WINDOW_M)
    else:
        level = validate_level(args.level) if args.level is not None else None
        window = validate_window(args.window) if args.window is not None else DEFAULT_WINDOW_M
    status = ros.step_status(wait=2.0)
    if status and status.get("state") == "running":
        raise CutError("REFUSED: a step is running; `left_cut.py stop` first")
    log_path = None
    if prev and prev.get("log"):
        log_path = prev["log"]
    if prev and prev.get("knife_on"):
        print("the record says the knife is ON: switching it off before planning")
        knife = make_knife(args, ros, kind, lambda *a, **k: log_event(log_path, *a, **k))
        if not knife.off():
            raise CutError("REFUSED: could not confirm knife OFF; fix that first")
        knife.shutdown_supervisor()
        prev["knife_on"] = False
        save_record(state_file, prev)
    # Clear first and wait until move_group's scene has no carton (and so no contact allowance of an executed
    # step) before planning: a plan adds the carton again and must never inherit the old ACM entries.
    cleared = ros.trigger(f"{EXECUTOR}/clear_plan", 20.0)
    if not cleared.success:
        raise CutError(f"REFUSED: clear_plan: {cleared.message}")
    deadline = time.monotonic() + 8.0
    while ros.scene_has_carton():
        if time.monotonic() > deadline:
            raise CutError("REFUSED: the carton is still in move_group's scene after clear_plan; try again")
        ros.spin_for(0.5)
    # The previous record is KEPT when this plan fails: it is what `retract` needs to back the knife out (the
    # executor has no plan then, so `step` refuses it: the plan id no longer matches).
    if args.snapshot:
        ros.set_parameters({"external_snapshot_file": str(Path(args.snapshot).resolve())})
    snapshot = ros.get_parameters(EXECUTOR, ["external_snapshot_file"])[0]
    if not snapshot or not Path(snapshot).is_file():
        raise CutError(f"the executor's external_snapshot_file '{snapshot}' is not a file")
    sha = file_sha256(snapshot)
    params = step_plan_parameters(level, window)
    extra = {}
    for item in args.set or []:
        name, _, raw = item.partition("=")
        if name in EXEC_FLAGS:
            raise CutError(f"--set {name}: the execution flags are only set by `step`")
        extra[name] = _typed(raw)
    if middle_stop_flag(ros) is True and "middle_debug_stop_at_cut_start" not in extra:
        # lead 2026-12-08 (Astra review): a former top cut-start plan left the flag true; clear it as the face plan does
        extra["middle_debug_stop_at_cut_start"] = False
        print("note: middle_debug_stop_at_cut_start was true (an earlier top plan); setting it false for this plan")
    ros.set_parameters({**params, **extra})
    print(f"executor: external_snapshot_file={snapshot} "
          + " ".join(f"{k}={v}" for k, v in {**params, **extra}.items()))
    start = time.monotonic()
    response = ros.trigger(f"{EXECUTOR}/plan_h_cut", args.timeout)
    print(f"plan_h_cut success={response.success} in {time.monotonic() - start:.1f} s")
    if not response.success:
        print(f"message: {response.message}")
        if replan:
            print("replan from this pose could not produce a plan from where the arm stands (see the message); "
                  "nothing was executed. If the knife is inside the carton use `retract` or teleop first.")
        return 1
    solution = ros.get_planned_solution()
    status = wait_plan_status(ros, solution["plan_seq"])
    steps = pair_step_end_joints(status["steps"], solution["segments"])
    trigger = off_after_index(steps)
    plan_id = solution["plan_seq"]
    record = {"mode": "step", "snapshot": snapshot, "snapshot_sha256": sha, "planned_at": time.time(),
              "domain": os.environ["ROS_DOMAIN_ID"], "hardware": kind, "level": level, "window_m": window,
              "plan_id": plan_id, "snapshot_id": solution["snapshot_id"], "message": response.message,
              "summary": parse_plan_summary(response.message), "steps": steps, "off_after_index": trigger,
              "knife_on": False, "replan": bool(replan), "extra_params": extra,
              "log": str(run_log_path(args.runs_dir, plan_id))}
    save_record(state_file, record)
    log_event(record["log"], "plan", level=level, window_m=window, snapshot=snapshot, snapshot_id=record["snapshot_id"],
              plan_id=plan_id, hardware=kind, replan=bool(replan), summary=record["summary"],
              steps=[{k: st[k] for k in ("index", "stage", "kind")} for st in steps], off_after_index=trigger,
              message=response.message)
    print_step_plan(record)
    print(f"\nPlan retained; record {state_file}; run log {record['log']}. Next: left_cut.py step")
    return 0


def cmd_replan(args, ros):
    return plan_full(args, ros, replan=True)


def wait_step_result(ros, plan_id, index, timeout):
    """The executor's result record of step `index` ({'ok', 'detail', ...}); None on timeout. An UNRESOLVED
    executor state is returned as a failure with unresolved=True."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = ros.step_status(wait=0.3)
        if status and status.get("plan_id") == plan_id:
            for item in status.get("executed", []):
                if item.get("index") == index:
                    return item
            if status.get("state") in ("aborted", "unresolved"):
                return {"ok": False, "detail": status.get("message") or status.get("state"),
                        "unresolved": status.get("state") == "unresolved"}
    return None


def wait_stop_confirmed(ros, timeout=20.0):
    """Wait for the executor to CONFIRM the stop (terminal action result and the arm at rest). (bool, status)."""
    deadline = time.monotonic() + timeout
    status = None
    while time.monotonic() < deadline:
        status = ros.step_status(wait=0.3)
        if stop_confirmed_in(status):
            return True, status
        if status and status.get("state") == "unresolved":
            ros.spin_for(0.3)
    return False, status


def stop_everything(args, ros, knife, log, cancel=True):
    """STOP: request the cancel of the running step (executor, then the controller's own action), knife off, flags
    false, then WAIT for the executor to confirm the stop. Every part is tried; none raises.
    Returns (all_ok, knife_off_ok). all_ok needs: the controller cancel answered ERROR_NONE, the executor's
    stop_confirmed (terminal result + arm at rest), the knife OFF confirmed and the flags false."""
    results, ok_parts = {}, []
    if cancel:
        try:
            results["executor_abort"] = ros.trigger(f"{EXECUTOR}/abort_planned_step", 5.0).message
        except Exception as exc:  # noqa: BLE001
            results["executor_abort"] = f"FAILED: {exc}"
            ok_parts.append(False)
        try:
            cancelled, text = ros.cancel_controller_goals(args.controller)
            results["controller_cancel"] = text
            ok_parts.append(bool(cancelled))
        except Exception as exc:  # noqa: BLE001
            results["controller_cancel"] = f"FAILED: {exc}"
            ok_parts.append(False)
    for key, text in results.items():
        print(f"stop: {key}: {text}", flush=True)
    if callable(knife):      # built AFTER the cancel (the hardware identity takes seconds)
        knife = knife()
    knife_ok = knife.off() if knife is not None else None
    flags_ok = None
    try:
        flags_ok = disarm(ros)
    except Exception as exc:  # noqa: BLE001
        print(f"stop: disarm failed: {exc}")
    confirmed = None
    if cancel:
        try:
            confirmed, status = wait_stop_confirmed(ros, getattr(args, "stop_wait_s", 20.0))
        except Exception as exc:  # noqa: BLE001
            confirmed, status = False, None
            print(f"stop: could not read the executor status: {exc}")
        results["stop_confirmed"] = bool(confirmed)
        print("stop: the executor CONFIRMS the stop (terminal result, arm at rest)" if confirmed else
              "!!! stop: the executor does NOT confirm that the arm has stopped (state "
              f"{status and status.get('state')}): watch the arm, use the pendant / e-stop", flush=True)
        ok_parts.append(bool(confirmed))
    log("stop", **{k: v for k, v in results.items()}, knife_off_ok=knife_ok, flags_false=flags_ok, cancelled=cancel)
    return (knife_ok is not False and flags_ok is not False and all(ok_parts)), knife_ok


def cmd_step(args, ros):
    kind, text = ros.hardware_identity()
    print(f"hardware identity OK: {kind} ({text})")
    state_file = step_state_path(args.state)
    record = read_state(state_file)
    log = lambda event, **fields: log_event((record or {}).get("log"), event, **fields)  # noqa: E731
    knife = make_knife(args, ros, kind, log)
    try:
        names = ["external_snapshot_file", *STEP_PLAN_PARAMS, *EXEC_FLAGS, "step_start_tolerance_rad"]
        params = dict(zip(names, ros.get_parameters(EXECUTOR, names)))
        check_step_preconditions(record, params)
        status = ros.step_status(wait=3.0)
        step = check_step_status(status, record)
    except CutError:
        if record and record.get("knife_on"):        # a refused step never leaves the knife on
            print("the step is refused and the record says the knife is ON: switching it off")
            if knife.off():
                record["knife_on"] = False
                save_record(state_file, record)
        knife.shutdown_supervisor()
        raise
    knife.session_id, knife.off_after_index = status.get("session_id"), record["off_after_index"]
    end_limit = params.get("step_start_tolerance_rad") or 0.005
    index, total = step["index"], len(record["steps"])
    print(f"\nNEXT STEP {index + 1}/{total}: {step['kind']}  {step['stage']}")
    print(f"  executor session {status.get('session_id')}  plan digest {status.get('plan_digest')}  step index {index}")
    if knife_on_before(step):
        print("  -> the knife is switched ON (supervised, bounded) right before this step is dispatched")
    if index == record["off_after_index"]:
        print("  -> the knife is switched OFF right after this step completes")
    if step["kind"] in CONTACT_KINDS:
        print("  -> CONTACT step: the blade moves into / through the carton")
    if kind == "real":
        print(f"REAL ROBOT: the LEFT arm at {LEFT_CONTROLLER_IP} will move. Keep the e-stop in reach and a hand on the "
              "knife's power switch (the driver gives no DOUT readback). No other motion source (teleop / Servo) may run.")
    armed = False
    ok = False
    knife_expected_on = bool(record.get("knife_on"))
    interrupted = False
    dispatched = False
    t0 = time.time()
    try:
        prompt = (f"Type `{step['kind'].lower()}` to dispatch step {index} of plan {status.get('plan_digest', '')[:8]}: "
                  if step["kind"] in CONTACT_KINDS else
                  f"Type `{step['kind'].lower()}` or `y` to dispatch step {index} of plan {status.get('plan_digest', '')[:8]}: ")
        typed = "" if args.yes else input(prompt)
        if not confirmation_ok(typed, step, args.yes):
            print("not confirmed; nothing dispatched" + ("; the knife is switched off" if knife_expected_on else ""))
            log("step_declined", index=index)
            return 1
        log("step_begin", index=index, stage=step["stage"], kind=step["kind"], hardware=kind, knife_dry=knife.dry,
            knife_on=knife_expected_on, session_id=status.get("session_id"), plan_digest=status.get("plan_digest"))
        ros.set_parameter("execution_enabled", True)
        armed = True
        if knife_required(record["steps"], index, record["off_after_index"]):
            knife.on(knife_max_on_s(record["steps"], index, record["off_after_index"]))   # (re-)arms the bounded ON
            knife_expected_on = True
            record["knife_on"] = True
            save_record(state_file, record)
            log("knife_on_time", t_unix=round(time.time(), 3))
        outcome, message = ros.dispatch_step(status["session_id"], status["plan_digest"], index)
        print(f"execute_next_planned_step: {outcome}: {message}")
        if outcome == "uncertain":
            # The request left this process and no answer came: the executor MAY be moving. Treat it as dispatched.
            dispatched = True
            log("step_dispatch_uncertain", index=index, message=message)
            seen = ros.step_status(wait=3.0, fresh=True)
            if not (seen and seen.get("plan_id") == record["plan_id"] and
                    (seen.get("state") == "running" or any(e.get("index") == index for e in seen.get("executed", [])))):
                print("!!! DISPATCH UNCERTAIN: no answer and the executor status does not show the step: stopping "
                      "(cancel + knife off) and reconciling.", flush=True)
                return 1
            print("the executor status shows the step: continuing to wait for its result")
        elif outcome != "accepted":
            log("step_refused" if outcome == "refused" else "step_not_sent", index=index, message=message)
            return 1
        dispatched = True
        print(f"dispatched; waiting up to {args.timeout:.0f} s for the result ...", flush=True)
        result = wait_step_result(ros, record["plan_id"], index, args.timeout)
        if result is None:
            print("TIMEOUT: no result; stopping the step.")
            log("step_timeout", index=index)
            return 1
        print(f"step result: ok={result['ok']} {result.get('detail', '')}")
        if not result["ok"]:
            log("step_result", index=index, ok=False, detail=result.get("detail"), unresolved=result.get("unresolved"))
            if result.get("unresolved"):
                print("!!! UNRESOLVED MOTION: the executor cannot confirm the arm stopped. Use the pendant / e-stop; "
                      "the executor refuses everything until it confirms (or is restarted with the arm at rest).")
            return 1
        ros.spin_for(0.5)
        joints = ros.fresh_joints()
        err = joint_error({k: v for k, v in step["end_joints"].items()}, joints)
        verdict = end_error_verdict(err, end_limit)
        print(f"measured joints vs the planned end of this step: max error {err:.5f} rad (limit for the next step "
              f"{end_limit:g} rad)")
        log("step_result", index=index, ok=True, detail=result.get("detail"), end_error_rad=err,
            end_error_limit_rad=end_limit, end_error_verdict=verdict, seconds=round(time.time() - t0, 2))
        if verdict != "ok":
            print(f"RECOVERY CONDITION: the arm ended {err:.5f} rad from the planned end of this step, above the "
                  f"{end_limit:g} rad the next step requires, so the executor would refuse it. Knife OFF now and the "
                  "plan is aborted. What to do: the arm stands outside the carton or in it? Outside: `left_cut.py replan` "
                  "(plans from where the arm is). Inside the carton: retract by pendant/teleop with the knife OFF.")
            return 1
        if index == record["off_after_index"]:
            if not knife.off():
                print("ERROR: knife OFF not confirmed after the last cutting step!")
                return 3
            knife_expected_on = False
            record["knife_on"] = False
            save_record(state_file, record)
        ok = True
        nxt = index + 1
        if nxt >= total:
            print("\nALL STEPS DONE.")
            knife.shutdown_supervisor()
        else:
            print(f"\nstep done. Next: {record['steps'][nxt]['kind']} {record['steps'][nxt]['stage']}  (left_cut.py step)")
        return 0
    except KeyboardInterrupt:
        interrupted = True
        print("\nCtrl+C: STOP (cancel the step, knife off).", flush=True)
        return 130
    finally:
        if interrupted or not ok:
            stop_ok = True
            try:
                # A refusal before the dispatch moved nothing: only the knife and the flags need attention.
                stop_ok = stop_everything(args, ros, knife, log, cancel=dispatched or interrupted)[0]
            except BaseException as exc:  # noqa: BLE001
                print(f"stop failed: {exc}")
                stop_ok = False
            knife.shutdown_supervisor()
            knife_expected_on = False if stop_ok else knife_expected_on
            if record is not None:
                record["knife_on"] = knife_expected_on
                save_record(state_file, record)
            if not stop_ok:
                print("!!! STOP NOT CONFIRMED: check the arm and the knife (pendant / power switch) and run "
                      "`left_cut.py stop` / `disarm` until they report ok.", flush=True)
            if not ok and not interrupted and stop_ok and not dispatched:
                print("Nothing was dispatched; the knife is off and the flags are false; the plan is unchanged.")
            elif not ok and stop_ok:
                print("The step did not complete: the knife is off and the flags are false. After a failure or stop "
                      "no further step of this plan is accepted: `left_cut.py replan` plans again from the "
                      "current pose (refused if the tip is inside the carton: pendant/teleop out first).")
        elif armed:
            disarm(ros)


def cmd_stop(args, ros):
    state_file = step_state_path(args.state)
    record = read_state(state_file)
    log_path = (record or {}).get("log")
    log = lambda event, **fields: log_event(log_path, event, **fields)  # noqa: E731
    holder = {}

    def make():
        holder["knife"] = make_knife(args, ros, hardware_kind_or_none(ros), log)
        return holder["knife"]

    ok, knife_ok = stop_everything(args, ros, make, log)
    if holder.get("knife") is not None:
        holder["knife"].shutdown_supervisor()
    if record is not None and knife_ok:
        record["knife_on"] = False
        save_record(state_file, record)
    return 0 if ok else 1


def cmd_knife(args, ros):
    kind = hardware_kind_or_none(ros)
    state_file = step_state_path(args.state)
    record = read_state(state_file)
    log = lambda event, **fields: log_event((record or {}).get("log"), event, **fields)  # noqa: E731
    knife = make_knife(args, ros, kind, log)
    ok = knife.off()
    knife.shutdown_supervisor()
    if record is not None and ok:
        record["knife_on"] = False
        save_record(state_file, record)
    return 0 if ok else 1


def cmd_status(args, ros):
    state_file = step_state_path(args.state)
    record = read_state(state_file)
    status = ros.step_status(wait=3.0)
    if status is None:
        print("no ~/step_status (executor not running in this ROS domain?)")
        return 1
    print(f"executor: plan {status.get('plan_id')} present={status.get('plan_present')} state={status.get('state')} "
          f"started={status.get('started')} snapshot={status.get('snapshot_id')}")
    print(f"  note: {status.get('note')}   message: {status.get('message')}")
    for st in status.get("steps", []):
        done = [e for e in status.get("executed", []) if e["index"] == st["index"]]
        mark = ("done" if done and done[0]["ok"] else "FAILED" if done else
                "NEXT" if st["index"] == status.get("next_index") else "")
        print(f"  {st['index']}: {st['kind']:<7} {st['stage']}  {mark}")
    sup = ros.knife_supervisor_state(1.0)
    print("knife supervisor: " + (f"{sup['state']} remaining {sup['remaining_s']} s heartbeat age {sup['heartbeat_age_s']} s "
                                  f"dry_run={sup['dry_run']} readback={sup['readback']} {sup.get('error') or ''}"
                                  if sup else "not running (knife OFF as far as this CLI knows)"))
    if record:
        print(f"record: level {record.get('level')} window {record.get('window_m')} m plan {record.get('plan_id')} "
              f"knife_on={record.get('knife_on')} hardware={record.get('hardware')} log {record.get('log')}")
    return 0


# ------------------------------------------------------------------------------------- inspect poses / home
import inspect_frames as fr  # noqa: E402

INSPECT_POSES_DIR = str(Path(__file__).resolve().parent / "inspect_poses")
DEFAULT_INSPECT_OUT = str(REPO / "scan_results" / "real_angle_trial_20261125" / "inspect")
INSPECT_VELOCITY_SCALING = 0.10          # at or below the contact scalings (0.1376 / 0.0763)
INSPECT_ACCELERATION_SCALING = 0.05
WRIST_CAMERA_FRAMES = ("wrist_camera_color_optical_frame", "wrist_camera_link")
CAPTURE_TOPICS = {   # name -> (topic, kind)
    "wrist_color": ("/arm_left/wrist_camera/color/image_raw", "image"),
    "wrist_depth": ("/arm_left/wrist_camera/depth/image_raw", "image"),
    "wrist_info": ("/arm_left/wrist_camera/color/camera_info", "info"),
    "scene_color": ("/camera/color/image_raw", "image"),
    "scene_depth": ("/camera/depth/image_raw", "image"),
}


def snapshot_doc(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CutError(f"cannot read snapshot {path}: {exc}") from exc


def snapshot_age_refusal(path, doc, max_age_s=240.0, now=None):
    """'' when the snapshot is fresh by BOTH its acquisition stamp and its file mtime (the executor's rule), else the reason."""
    now = time.time() if now is None else now
    stamp = doc.get("acquisition_stamp_ns")
    if not isinstance(stamp, (int, float)) or stamp <= 0:
        return "the snapshot has no valid acquisition_stamp_ns"
    age = now - stamp * 1e-9
    if age > max_age_s or age < -1.0:
        return f"the snapshot is {age:.0f} s old (limit {max_age_s:.0f} s): detect again"
    try:
        file_age = now - Path(path).stat().st_mtime
    except OSError as exc:
        return f"cannot stat the snapshot: {exc}"
    if file_age > max_age_s:
        return f"the snapshot file is {file_age:.0f} s old (limit {max_age_s:.0f} s): detect again"
    return ""


def inspect_pose_path(args, name):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name or ""):
        raise CutError(f"--name '{name}' must be letters, digits, _ . -")
    return Path(getattr(args, "poses_dir", None) or INSPECT_POSES_DIR) / f"{name}.json"


def current_tool_matrix(ros, tool_link, joints):
    pos, quat = ros.tool_pose({k: joints[k] for k in joints}, tool_link)
    return fr.pose_matrix(pos, quat)


def cmd_inspect_teach(args, ros):
    """Read-only: store the tool pose relative to the box frame of the current snapshot."""
    tool_link = tool_link_of(ros)
    snapshot = ros.get_parameters(EXECUTOR, ["external_snapshot_file"])[0]
    if not snapshot or not Path(snapshot).is_file():
        raise CutError(f"the executor's external_snapshot_file '{snapshot}' is not a file")
    points, normal = lg.read_snapshot(snapshot)
    doc = snapshot_doc(snapshot)
    ros.spin_for(0.5)
    if not ros.standstill():
        raise CutError("the arm is not standing still: teach when the jogging has stopped")
    joints = ros.fresh_joints()
    t_base_tool = current_tool_matrix(ros, tool_link, joints)
    t_base_box = fr.box_frame(points, normal)
    t_box_tool = fr.tool_in_box(t_base_box, t_base_tool)
    camera = {}
    for frame in WRIST_CAMERA_FRAMES:
        tf = ros.lookup_tf("base_link", frame)
        if tf is not None:
            camera[frame] = {"position": tf[0], "quat_xyzw": tf[1],
                             "T_box_camera": fr.tool_in_box(t_base_box, fr.pose_matrix(*tf)).tolist()}
    out = inspect_pose_path(args, args.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    copy = out.with_suffix(".snapshot.json")
    copy.write_bytes(Path(snapshot).read_bytes())
    record = {"schema": "left_inspect_pose/v1", "name": args.name, "taught_at": time.time(), "tool_link": tool_link,
              "T_box_tool": t_box_tool.tolist(), "joints": joints, "snapshot": snapshot, "snapshot_copy": str(copy),
              "snapshot_sha256": file_sha256(snapshot), "snapshot_id": doc.get("snapshot_id"),
              "box_frame": "origin = left-face seam crossing S, x = along back_left->front_left, z = surface normal, y = z x x",
              "T_base_tool": t_base_tool.tolist(), "T_base_box": t_base_box.tolist(), "wrist_camera_tf": camera}
    out.write_text(json.dumps(record, indent=2) + "\n")
    rel = t_box_tool[:3, 3]
    print(f"taught '{args.name}' -> {out}\n  tool in the box frame: x(along) {rel[0] * 1e3:+.1f} mm, y {rel[1] * 1e3:+.1f} mm, "
          f"z(above the top plane) {rel[2] * 1e3:+.1f} mm; snapshot {doc.get('snapshot_id')} copied; "
          f"wrist camera TF: {'found' if camera else 'not available'}")
    return 0


def plan_joint_goal(ros, goal, group):
    """Collision-aware move_group plan from the current state to the joint goal: (names, points, trajectory msg)."""
    from moveit_msgs.msg import Constraints, JointConstraint
    from moveit_msgs.srv import GetMotionPlan
    client = ros.client(GetMotionPlan, "/plan_kinematic_path")
    joints = ros.fresh_joints()
    request = GetMotionPlan.Request()
    req = request.motion_plan_request
    req.group_name = group
    req.pipeline_id = "ompl"
    req.start_state = ros.robot_state(joints)
    req.num_planning_attempts = 5
    req.allowed_planning_time = 10.0
    req.max_velocity_scaling_factor = INSPECT_VELOCITY_SCALING
    req.max_acceleration_scaling_factor = INSPECT_ACCELERATION_SCALING
    constraints = Constraints()
    for name, value in goal.items():
        jc = JointConstraint()
        jc.joint_name, jc.position = name, float(value)
        jc.tolerance_above = jc.tolerance_below = 1e-3
        jc.weight = 1.0
        constraints.joint_constraints.append(jc)
    req.goal_constraints = [constraints]
    response = ros.spin_until(client.call_async(request), 30.0).motion_plan_response
    if response.error_code.val != 1:
        raise CutError(f"REFUSED: move_group found no collision-free plan (error code {response.error_code.val})")
    traj = response.trajectory.joint_trajectory
    names = list(traj.joint_names)
    points = [list(p.positions) for p in traj.points]
    reason = fr.trajectory_refusal(names, points, joints, goal)
    if reason:
        raise CutError(f"REFUSED: {reason}")
    duration = traj.points[-1].time_from_start.sec + 1e-9 * traj.points[-1].time_from_start.nanosec
    return names, points, response.trajectory, duration, joints


def execute_planned_trajectory(ros, trajectory, duration, label):
    from moveit_msgs.action import ExecuteTrajectory
    from rclpy.action import ActionClient
    action = ActionClient(ros.node, ExecuteTrajectory, "/execute_trajectory")
    if not action.wait_for_server(timeout_sec=10.0):
        raise CutError("/execute_trajectory is not available (move_group not running with controllers?)")
    goal = ExecuteTrajectory.Goal()
    goal.trajectory = trajectory
    handle_future = action.send_goal_async(goal)
    ros.spin_until(handle_future, 15.0)
    handle = handle_future.result()
    if not handle.accepted:
        raise CutError(f"the {label} trajectory was rejected by move_group")
    result_future = handle.get_result_async()
    try:
        deadline = time.monotonic() + duration * 2 + 30.0
        while time.monotonic() < deadline and not result_future.done():
            ros.rclpy.spin_once(ros.node, timeout_sec=0.2)
        if not result_future.done():
            handle.cancel_goal_async()
            print(f"TIMEOUT: {label} did not finish; cancel requested. Use the pendant / e-stop if needed.")
            return False
        code = result_future.result().result.error_code.val
        print(f"execute_trajectory error_code={code}")
        return code == 1
    except KeyboardInterrupt:
        handle.cancel_goal_async()
        ros.rclpy.spin_once(ros.node, timeout_sec=0.5)
        print(f"\nInterrupted: cancel requested for the {label}; check the arm / use the pendant / e-stop.")
        raise


def knife_must_be_off(ros, state_file):
    """Refuse when the knife supervisor says ON or the step record says the knife is on; reminder otherwise."""
    sup = ros.knife_supervisor_state(0.5)
    record = read_state(step_state_path(state_file))
    if (sup and sup.get("state") in ("on", "error")) or (record and record.get("knife_on")):
        raise CutError("REFUSED: the knife may be ON (supervisor state "
                       f"{sup and sup.get('state')}, record {record and record.get('knife_on')}): switch it off first "
                       "(`left_cut.py knife off`, or tools/knife_io/knife_dout.py --dout 31 off)")
    print("REMINDER: the knife must be OFF for this move (the CLI cannot read the DOUT state; check it).")


def run_move(args, ros, goal, label, expect_pose=None):
    """Shared by `inspect go` and `home`: identity, knife off, plan, checks, typed yes, execute."""
    kind, text = ros.hardware_identity()
    print(f"hardware identity OK: {kind} ({text})")
    knife_must_be_off(ros, args.state)
    if not ros.standstill():
        raise CutError("REFUSED: the arm is not standing still")
    group = (ros.get_parameters(EXECUTOR, ["planning_group"])[0] or "igus_rebel_arm")
    names, points, trajectory, duration, joints = plan_joint_goal(ros, goal, group)
    worst = max(abs(goal[n] - joints[n]) for n in names)
    print(f"{label}: plan ok, {len(points)} waypoints, {duration:.1f} s, largest joint move {math.degrees(worst):.1f} deg, "
          f"scalings {INSPECT_VELOCITY_SCALING}/{INSPECT_ACCELERATION_SCALING}")
    if not confirm_real(kind, label):
        return 1
    start_err = joint_error({n: p for n, p in zip(names, points[0])}, ros.fresh_joints())
    if start_err > 0.005:
        raise CutError(f"REFUSED: the arm moved while confirming ({start_err:.4f} rad): run again")
    if not execute_planned_trajectory(ros, trajectory, duration, label):
        return 1
    time.sleep(0.5)
    final = ros.fresh_joints()
    err = joint_error(goal, final)
    print(f"{label} done: max joint error {err:.5f} rad")
    if expect_pose is not None:
        tool_link = tool_link_of(ros)
        now_pose = current_tool_matrix(ros, tool_link, final)
        mm, deg = fr.pose_error(expect_pose, now_pose)
        print(f"tool pose vs the target: {mm:.2f} mm, {deg:.2f} deg")
    return 0


def cmd_inspect_go(args, ros):
    from moveit_msgs.srv import GetPositionIK
    path = inspect_pose_path(args, args.name)
    if not path.is_file():
        raise CutError(f"no taught pose '{args.name}' ({path}); run `inspect teach` first")
    taught = json.loads(path.read_text())
    if taught.get("schema") != "left_inspect_pose/v1":
        raise CutError("the taught pose file has an unknown schema")
    if getattr(args, "same_joints", False):
        # Fixed robot pose (lead 2026-11-25, operator): the TAUGHT joints, whatever the box position. The move is
        # still planned by MoveIt against the current collision scene (with the carton if it is there).
        goal = dict(taught["joints"])
        if ros.scene_has_carton():
            print("same-joints: going to the taught joints; the carton currently in the scene is collision-checked")
        else:
            print("WARNING same-joints: no carton in the collision scene: the move is NOT checked against the box")
        return run_move(args, ros, goal, f"inspect go '{args.name}' (same joints)")
    snapshot = ros.get_parameters(EXECUTOR, ["external_snapshot_file"])[0]
    if not snapshot or not Path(snapshot).is_file():
        raise CutError(f"the executor's external_snapshot_file '{snapshot}' is not a file")
    doc = snapshot_doc(snapshot)
    max_age = ros.get_parameters(EXECUTOR, ["external_snapshot_max_age_s"])[0] or 240.0
    reason = snapshot_age_refusal(snapshot, doc, float(max_age))
    if reason:
        raise CutError("REFUSED: " + reason)
    points, normal = lg.read_snapshot(snapshot)
    # The collision scene holds the carton of the LAST PLAN. A pose computed from a newer snapshot needs the scene to match.
    if not ros.scene_has_carton():
        raise CutError("REFUSED: the carton is not in move_group's scene (the executor removed it): run "
                       "`left_cut.py plan` on this snapshot first (it adds the carton), then `inspect go`")
    plan_shas = {r.get("snapshot_sha256") for r in (read_state(args.state), read_state(step_state_path(args.state))) if r}
    # run_trial_cut.sh plans the full cut with the executor service (no CLI record) and passes the sha256 of the
    # snapshot file it planned from; accepted only if the file is still byte-identical (lead 2026-11-25).
    if getattr(args, "planned_snapshot_sha", None):
        plan_shas.add(args.planned_snapshot_sha)
    if file_sha256(snapshot) not in plan_shas:
        raise CutError("REFUSED: the carton in the scene comes from an earlier plan, not from this snapshot: run "
                       "`left_cut.py plan` on this snapshot first, then `inspect go`")
    t_target = fr.target_in_base(fr.box_frame(points, normal), np.array(taught["T_box_tool"]))
    tool_link = taught.get("tool_link") or tool_link_of(ros)
    # IK for the target tool pose, seeded with the TAUGHT joints, collision-aware
    client = ros.client(GetPositionIK, "/compute_ik")
    request = GetPositionIK.Request()
    ik = request.ik_request
    ik.group_name = (ros.get_parameters(EXECUTOR, ["planning_group"])[0] or "igus_rebel_arm")
    ik.ik_link_name = tool_link
    ik.avoid_collisions = True
    ik.timeout.sec, ik.timeout.nanosec = 1, 0
    ik.robot_state = ros.robot_state(taught["joints"])
    pos, quat = fr.matrix_pose(t_target)
    ik.pose_stamped.header.frame_id = "base_link"
    ik.pose_stamped.pose.position.x, ik.pose_stamped.pose.position.y, ik.pose_stamped.pose.position.z = pos
    (ik.pose_stamped.pose.orientation.x, ik.pose_stamped.pose.orientation.y,
     ik.pose_stamped.pose.orientation.z, ik.pose_stamped.pose.orientation.w) = quat
    response = ros.spin_until(client.call_async(request), 15.0)
    if response.error_code.val != 1:
        raise CutError(f"REFUSED: no collision-free IK for the target pose (error code {response.error_code.val})")
    goal = dict(zip(response.solution.joint_state.name, response.solution.joint_state.position))
    goal = {k: goal[k] for k in taught["joints"]}
    seed_dist = max(abs(goal[k] - taught["joints"][k]) for k in goal)
    print(f"target from the fresh snapshot {doc.get('snapshot_id')}; IK solution is at most {math.degrees(seed_dist):.1f} deg "
          "from the taught joints")
    print("  per-joint difference to the taught joints [deg]: " +
          ", ".join(f"{k} {math.degrees(goal[k] - taught['joints'][k]):+.1f}" for k in sorted(goal)))
    limit = min(1.6, max(0.1, float(getattr(args, "max_joint_delta", 0.6))))
    if seed_dist > limit:
        raise CutError(f"REFUSED: the IK branch is {seed_dist:.2f} rad from the taught joints (limit {limit:.2f} rad; "
                       f"a box that moved/turned needs more: --max-joint-delta, at most 1.6)")
    fk_pos, fk_quat = ros.tool_pose(goal, tool_link)
    mm, deg = fr.pose_error(t_target, fr.pose_matrix(fk_pos, fk_quat))
    if mm > 1.0 or deg > 0.5:
        raise CutError(f"REFUSED: the IK solution misses the target by {mm:.2f} mm / {deg:.2f} deg")
    return run_move(args, ros, goal, f"inspect go '{args.name}'", expect_pose=t_target)


def cmd_home(args, ros):
    """Plan + execute a move to the SRDF home pose (all joints 0), same gates and confirmation."""
    joints = ros.fresh_joints()
    goal = {k: 0.0 for k in joints if re.fullmatch(r"joint[1-6]", k)}
    if len(goal) != 6:
        raise CutError("REFUSED: /joint_states has no joint1..joint6")
    return run_move(args, ros, goal, "home (all joints 0)")


def save_image(msg, path_base):
    """Colour -> PNG, 16-bit / float depth -> 16-bit PNG (mm for 32FC1) + raw .npy; returns the written files."""
    enc = msg.encoding
    h, w = msg.height, msg.width
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    written = []
    import cv2
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3)
        cv2.imwrite(str(path_base) + ".png", img[:, :, ::-1] if enc == "rgb8" else img)
        written.append(str(path_base) + ".png")
    elif enc in ("mono8", "8UC1"):
        cv2.imwrite(str(path_base) + ".png", buf.reshape(h, msg.step)[:, :w])
        written.append(str(path_base) + ".png")
    elif enc in ("16UC1", "mono16"):
        img = np.frombuffer(bytes(msg.data), dtype=np.uint16).reshape(h, msg.step // 2)[:, :w]
        cv2.imwrite(str(path_base) + ".png", img)
        np.save(str(path_base) + ".npy", img)
        written += [str(path_base) + ".png", str(path_base) + ".npy"]
    elif enc == "32FC1":
        img = np.frombuffer(bytes(msg.data), dtype=np.float32).reshape(h, msg.step // 4)[:, :w]
        np.save(str(path_base) + ".npy", img)
        written.append(str(path_base) + ".npy")
    else:
        Path(str(path_base) + ".raw").write_bytes(bytes(msg.data))
        written.append(str(path_base) + ".raw")
    return written


def cmd_inspect_capture(args, ros):
    """After the arm stands still: save the wrist + scene images, joints, TF poses and the snapshot copy."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id or ""):
        raise CutError("--run-id must be letters, digits, _ . -")
    # Wait for the arm to settle after a move (execute_trajectory returns at the trajectory's end time while the
    # real arm still converges for a moment). Lead 2026-11-25: up to --settle-timeout s, then refuse.
    settle_end = time.monotonic() + float(getattr(args, "settle_timeout", 15.0))
    while not ros.standstill(window=1.0):
        if time.monotonic() > settle_end:
            raise CutError("REFUSED: the arm is still moving after the settle timeout: capture after the motion has ended")
        print("waiting for the arm to stand still ...", flush=True)
    out = Path(args.out_dir) / args.run_id / time.strftime("%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    tool_link = tool_link_of(ros)
    joints = ros.fresh_joints()
    info = {"run_id": args.run_id, "t_unix": time.time(), "joints": joints, "images": {}, "tf": {}}
    t_tool = current_tool_matrix(ros, tool_link, joints)
    info["tf"][tool_link] = {"T_base": t_tool.tolist()}
    for frame in (*WRIST_CAMERA_FRAMES, "camera_color_optical_frame", "camera_link"):
        tf = ros.lookup_tf("base_link", frame)
        if tf is not None:
            info["tf"][frame] = {"position": tf[0], "quat_xyzw": tf[1]}
    snapshot = ros.get_parameters(EXECUTOR, ["external_snapshot_file"])[0]
    if snapshot and Path(snapshot).is_file():
        (out / "snapshot.json").write_bytes(Path(snapshot).read_bytes())
        info["snapshot"] = {"path": snapshot, "sha256": file_sha256(snapshot)}
    messages = ros.grab_messages({name: topic for name, (topic, _) in CAPTURE_TOPICS.items()},
                                 {name: kind for name, (_, kind) in CAPTURE_TOPICS.items()}, wait=args.image_timeout)
    for name, (topic, kind) in CAPTURE_TOPICS.items():
        msg = messages.get(name)
        if msg is None:
            info["images"][name] = {"topic": topic, "status": "no image"}
            print(f"{name}: no message on {topic} within {args.image_timeout:g} s (nothing saved, nothing faked)")
        elif kind == "info":
            (out / f"{name}.json").write_text(json.dumps({"width": msg.width, "height": msg.height, "k": list(msg.k),
                                                          "d": list(msg.d), "p": list(msg.p), "frame_id": msg.header.frame_id}, indent=2))
            info["images"][name] = {"topic": topic, "status": "saved"}
        else:
            files = save_image(msg, out / name)
            info["images"][name] = {"topic": topic, "status": "saved", "files": files, "encoding": msg.encoding,
                                    "frame_id": msg.header.frame_id}
            print(f"{name}: saved {Path(files[0]).name} ({msg.width}x{msg.height} {msg.encoding})")
    (out / "capture.json").write_text(json.dumps(info, indent=2) + "\n")
    saved = sum(1 for v in info["images"].values() if v["status"] == "saved")
    print(f"capture {args.run_id}: {saved}/{len(CAPTURE_TOPICS)} image topics saved -> {out}")
    return 0 if saved else 1


def cmd_inspect(args, ros):
    return {"teach": cmd_inspect_teach, "go": cmd_inspect_go, "capture": cmd_inspect_capture}[args.inspect_command](args, ros)


def add_step_plan_args(parser):
    parser.add_argument("--level", type=float, default=None,
                        help="blade level L deg (25..45): sets left_parallel_max_tilt_deg, left_varying_max_theta_p_deg, "
                             "left_varying_end_max_theta_p_deg and left_parallel_target_down_deg to L "
                             "(omitted = the YAML values)")
    parser.add_argument("--window", type=float, default=None, metavar="M",
                        help=f"left_cut_tape_window_m (default {DEFAULT_WINDOW_M} for --full; 0 = off)")
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR, help="JSONL run logs (default: %(default)s)")
    parser.add_argument("--controller", default=TRAJECTORY_CONTROLLER, help="trajectory controller name for `stop`")
    parser.add_argument("--knife-mode", default="auto", choices=["auto", "dry", "real"],
                        help="auto: dry-run on mock hardware (never writes a DOUT), real on the real arm; "
                             "dry: never write a DOUT")
    parser.add_argument("--knife-service", default=KNIFE_SERVICE, help="driver digital output service")


def add_knife_args(parser):
    for action in ("--runs-dir", "--controller", "--knife-mode", "--knife-service"):
        if any(action in a.option_strings for a in parser._actions):
            return
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR, help="JSONL run logs (default: %(default)s)")
    parser.add_argument("--controller", default=TRAJECTORY_CONTROLLER, help="trajectory controller name")
    parser.add_argument("--knife-mode", default="auto", choices=["auto", "dry", "real"],
                        help="auto: dry-run on mock hardware (never writes a DOUT), real on the real arm; "
                             "dry: never write a DOUT")
    parser.add_argument("--knife-service", default=KNIFE_SERVICE, help="driver digital output service")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", default=DEFAULT_STATE, help="plan record (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="plan the left face cut, retain only the approach")
    plan.add_argument("--snapshot", help="point the executor at this snapshot file first (default: its current "
                                         "external_snapshot_file)")
    plan.add_argument("--timeout", type=float, default=300.0, help="plan_h_cut timeout [s]")
    plan.add_argument("--set", action="append", metavar="PARAM=VALUE", help="extra planning parameter (repeatable)")
    plan.add_argument("--stop-at", choices=STOP_AT_CHOICES, default="approach",
                      help="where the debug plan stops: the approach pose before the entry (default, today's "
                           "behaviour) or the cut start (blade inside the face by the entry depth; the knife is "
                           "NOT switched by this tool)")
    plan.add_argument("--entry", choices=ENTRY_CHOICES, default="lateral",
                      help="entry of the left cut: lateral (default, today's behaviour), diagonal (hover ~20 mm above "
                           "the top edge, entry in the blade plane; needs left_parallel_target_down_deg >= 10) or raised "
                           "(today's lateral hover moved up by left_entry_hover_height_m, straight entry to the cut start)")
    plan.add_argument("--cut", choices=CUT_CHOICES, default="face",
                      help="face (default, today's behaviour) or top: the top (middle seam) cut from seam_start, stopped at "
                           "the cut start (blade inside the carton top); needs --stop-at cut-start; the knife is NOT "
                           "switched by this tool")
    plan.add_argument("--full", action="store_true",
                      help="plan the FULL left cut for step mode (no approach-only stop); see `step`")
    add_step_plan_args(plan)
    step = sub.add_parser("step", help="dispatch the NEXT step of the full plan (knife automatic)")
    step.add_argument("--yes", action="store_true", help="no typed confirmation (mock / scripted runs only)")
    step.add_argument("--timeout", type=float, default=600.0, help="wait for the step result [s]")
    add_knife_args(step)
    replan = sub.add_parser("replan", help="plan the full cut again from the CURRENT pose (same level / window)")
    replan.add_argument("--snapshot", help="point the executor at this snapshot file first (default: its current one)")
    replan.add_argument("--timeout", type=float, default=300.0, help="plan_h_cut timeout [s]")
    replan.add_argument("--set", action="append", metavar="PARAM=VALUE", help="extra planning parameter (repeatable)")
    add_step_plan_args(replan)
    add_knife_args(replan)
    sub.add_parser("status", help="executor step status and the knife record")
    stop = sub.add_parser("stop", help="cancel the running step, knife off, flags false")
    add_knife_args(stop)
    knife = sub.add_parser("knife", help="knife output")
    knife.add_argument("action", choices=["off"], help="only `off` exists (ON is automatic at the entry step)")
    add_knife_args(knife)
    insp = sub.add_parser("inspect", help="inspect poses: teach / go / capture (after a cut, to validate it later)")
    insp_sub = insp.add_subparsers(dest="inspect_command", required=True)
    teach = insp_sub.add_parser("teach", help="store the current tool pose relative to the box frame (read only)")
    teach.add_argument("--name", default="cut_view")
    teach.add_argument("--poses-dir", default=None, help=f"default {INSPECT_POSES_DIR}")
    go = insp_sub.add_parser("go", help="move to the taught view relative to the CURRENT snapshot (typed yes on the real arm)")
    go.add_argument("--name", default="cut_view")
    go.add_argument("--poses-dir", default=None)
    go.add_argument("--same-joints", action="store_true",
                    help="go to the TAUGHT joints (fixed robot pose), not the box-relative view; no snapshot checks")
    go.add_argument("--planned-snapshot-sha", default=None,
                    help="sha256 of the snapshot file the executor's last (service) plan used; the carton in the scene is "
                         "accepted for it only if the file is unchanged")
    go.add_argument("--max-joint-delta", type=float, default=0.6,
                    help="max |joint - taught joint| of the IK goal in rad (default 0.6, at most 1.6; lead 2026-11-25)")
    cap = insp_sub.add_parser("capture", help="save wrist + scene images, joints, TF and the snapshot of a standing arm")
    cap.add_argument("--run-id", required=True)
    cap.add_argument("--settle-timeout", type=float, default=15.0, help="wait up to this long for standstill (s)")
    cap.add_argument("--out-dir", default=DEFAULT_INSPECT_OUT)
    cap.add_argument("--image-timeout", type=float, default=5.0)
    sub.add_parser("home", help="plan + execute a move to the SRDF home pose (all joints 0), typed yes on the real arm")
    execute = sub.add_parser("execute", help="dispatch the retained approach")
    execute.add_argument("--timeout", type=float, default=600.0, help="wait for completion [s]")
    sub.add_parser("disarm", help="set execution_enabled and debug_motion_execution_enabled false")
    retract = sub.add_parser("retract", help="straight move out along the face normal from the current pose")
    retract.add_argument("--mm", type=float, default=80.0, help="distance [mm] (default %(default)s)")
    retract.add_argument("--clear-carton", action="store_true",
                         help="remove the carton collision object first (a blade stopped inside the carton after a "
                              "step; the move is still verified to go straight out of the face)")
    retract.add_argument("--velocity-scaling", type=float, default=RETRACT_VELOCITY_SCALING)
    retract.add_argument("--acceleration-scaling", type=float, default=RETRACT_ACCELERATION_SCALING)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    try:
        require_domain()
        ros = Ros()
    except CutError as exc:
        print(exc, file=sys.stderr)
        return 2
    # Lead 2026-11-25: step mode is BLOCKED (Astra round-2 review B1-B5) in this frozen operator copy.
    if args.command in ("step", "replan") or (args.command == "plan" and getattr(args, "full", False)):
        print("ERROR: step mode (plan --full / step / replan) is blocked in this copy until the review blockers "
              "are fixed; use plan [--stop-at approach|cut-start] / execute / retract / disarm", file=sys.stderr)
        ros.shutdown()
        return 2
    try:
        return {"plan": cmd_plan, "execute": cmd_execute, "disarm": cmd_disarm, "retract": cmd_retract,
                "step": cmd_step, "replan": cmd_replan, "status": cmd_status, "stop": cmd_stop,
                "knife": cmd_knife, "inspect": cmd_inspect, "home": cmd_home}[args.command](args, ros)
    except CutError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        ros.shutdown()


if __name__ == "__main__":
    sys.exit(main())
