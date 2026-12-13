#!/usr/bin/env python3
"""Operator CLI: cut with the RIGHT ReBeL alone (single-arm stack, controller 192.168.3.12).

  right_cut.py plan face [--stop-at none|approach|cut-start] [--entry lateral|raised]
                              right face of the carton (executor cut_pattern left_only on the relabelled snapshot);
                              --stop-at approach / cut-start plans only up to that pose (debug plan)
  right_cut.py plan top [--stop-at cut-start]
                              top seam from the RIGHT END, as far as the arm reaches (5..100 %); full cut, or with
                              --stop-at cut-start only up to and including the penetration (blade inside the carton
                              top at the start of the cut stroke; executor middle_debug_stop_at_cut_start)
  right_cut.py execute        dispatch the retained plan (identity gate, snapshot sha, typed `yes` on real HW)
  right_cut.py retract --mm N straight move out from the CURRENT pose: along the face normal (face plans), or
                              straight UP along the top surface normal after a top --stop-at cut-start plan
  right_cut.py home           plan + execute a move to the SRDF home pose (all joints 0), typed `yes` on real HW
  right_cut.py disarm         set execution_enabled and debug_motion_execution_enabled false
  right_cut.py status         hardware identity, executor flags, plan record

`plan` converts the newest perception snapshot (left base frame) into the right arm's base frame
(right_snapshot.py), points the executor at the converted file, sets the cut parameters and calls
/box_h_cut_executor/plan_h_cut. Nothing moves until `execute`, `retract` or `home`.

The executor parameters (cut depth, margins, ...) are the dual cell's RIGHT-arm parameters (right_arm.launch.py);
`plan` changes only what its options name. The retract / home / debug-plan / execute machinery is the left tool's
(tools/left_arm_single_frozen_20261125f/left_cut.py, imported unchanged) with the identity gate and the
confirmation text switched to the RIGHT arm (192.168.3.12).

Uses the caller's ROS environment (ROS_DOMAIN_ID must be set; the operator sets the real cell's).
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parked_arm  # noqa: E402,F401  (imported first so left_geometry reuses THIS folder's copy)
import right_snapshot as rs  # noqa: E402

LEFT_TOOL = HERE.parent / "left_arm_single_frozen_20261125f"
sys.path.insert(1, str(LEFT_TOOL))
import left_cut as lc  # noqa: E402

CutError = lc.CutError
EXECUTOR = lc.EXECUTOR
EXECUTOR_NAME = lc.EXECUTOR_NAME
EXEC_FLAGS = lc.EXEC_FLAGS
RIGHT_CONTROLLER_IP = "192.168.3.12"
MOCK_PLUGIN = lc.MOCK_PLUGIN
REAL_PLUGIN = lc.REAL_PLUGIN
DEFAULT_STATE = str(Path.home() / ".cache" / "right_arm_single" / "plan_state.json")
DEFAULT_OUTPUT = "/home/farhan/Igus_rebel/outputs/seam_3d_right_base_link.json"
DEFAULT_SOURCE = "/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json"
TOP_MIN_FRACTION = 0.05
DONE_TEXT = lc.DONE_TEXT
FAIL_TEXTS = lc.FAIL_TEXTS
STOP_AT_CHOICES = ("none", "approach", "cut-start")
ENTRY_CHOICES = ("lateral", "raised")      # `diagonal` is left-only tooling, not offered here
CUTS = ("face", "top")


# ------------------------------------------------------------------ pure helpers (unit-tested)
def identity_verdict(plugin, robot_ip, class_types=None):
    """('mock'|'real', text) when allowed, else CutError. Allowed: mock_components/GenericSystem, or Igus/Rebel
    with robot_ip EXACTLY 192.168.3.12 (the RIGHT arm, wired LAN). `class_types` (list_hardware_components) must
    agree with the robot_description."""
    if plugin == MOCK_PLUGIN:
        kind = "mock"
    elif plugin == REAL_PLUGIN:
        if robot_ip != RIGHT_CONTROLLER_IP:
            raise CutError(
                f"REFUSED: the driver's robot_ip is '{robot_ip}', not {RIGHT_CONTROLLER_IP} (the RIGHT arm). A "
                "right-frame plan must never run on another controller (the left arm is 192.168.3.11, Wi-Fi "
                "is 192.168.50.133).")
        kind = "real"
    else:
        raise CutError(f"REFUSED: hardware plugin '{plugin}' is neither {MOCK_PLUGIN} nor {REAL_PLUGIN}")
    if class_types is not None and set(class_types) != {plugin}:
        raise CutError(f"REFUSED: loaded hardware components {sorted(class_types)} do not match the "
                       f"robot_description plugin '{plugin}'")
    return kind, plugin + (f" robot_ip={robot_ip}" if robot_ip else "")


def confirm_real(kind, what):
    if kind != "real":
        return True
    print(f"\nREAL ROBOT: the RIGHT arm at {RIGHT_CONTROLLER_IP} will move ({what}). Keep the e-stop in reach.")
    if input("Type `yes` to execute: ").strip() != "yes":
        print("not confirmed; nothing executed")
        return False
    return True


# The left tool's Ros / cmd_* functions look these up in their own module at call time.
lc.identity_verdict = identity_verdict
lc.confirm_real = confirm_real
lc.LEFT_CONTROLLER_IP = RIGHT_CONTROLLER_IP
# 2026-11-30: `inspect teach|go|capture` = the left tool's code with the RIGHT arm's cameras, poses and output folder.
lc.INSPECT_POSES_DIR = str(HERE / "inspect_poses")
lc.DEFAULT_INSPECT_OUT = str(HERE.parents[1] / "scan_results" / "real_angle_trial_right_20261130" / "inspect")
lc.WRIST_CAMERA_FRAMES = ("right_wrist_camera_color_optical_frame", "right_wrist_camera_link")
# 2026-12-11 (operator: speed up the run): `inspect go` and `home` at the executor's free-space transit scalings
# (box_h_cut_executor.yaml transit_velocity_scaling 0.20 / transit_acceleration_scaling 0.0763, the speed the cut's own
# transits already run at on this arm) instead of the left tool's 0.10 / 0.05: the home <-> inspect move (joint6 2.4 rad)
# takes ~16 s instead of ~31 s. RIGHT_MOVE_SLOW=1 restores 0.10 / 0.05.
if os.environ.get("RIGHT_MOVE_SLOW", "0") != "1":
    lc.INSPECT_VELOCITY_SCALING = 0.20
    lc.INSPECT_ACCELERATION_SCALING = 0.0763
lc.CAPTURE_TOPICS = {
    "wrist_color": ("/arm_right/wrist_camera/color/image_raw", "image"),
    "wrist_depth": ("/arm_right/wrist_camera/depth/image_raw", "image"),
    "wrist_info": ("/arm_right/wrist_camera/color/camera_info", "info"),
    "scene_color": ("/camera/color/image_raw", "image"),
    "scene_depth": ("/camera/depth/image_raw", "image"),
}


def plan_parameters(cut, stop_at="none", entry=None, inward_mm=None, start_fraction=None):
    """Executor planning parameters of `plan <cut>`. Raises CutError for combinations the tool does not offer.

    face: left_only on the relabelled snapshot; the stop flags (mutually exclusive in the executor) are always set
          explicitly so a former debug plan cannot linger; left_entry_mode lateral|raised.
    top:  middle_only from the right end; --stop-at none = the full cut, cut-start = plan the full cut but retain only
          the motion up to the penetration (middle_debug_stop_at_cut_start); --stop-at approach does not exist for the
          top seam and --entry is refused. The top stop flag is always set explicitly (true only for cut-start), so a
          former debug plan cannot linger.
    inward_mm None = keep the executor's value (the dual right-arm setting, left_cut_inward_m 0)."""
    if cut not in CUTS:
        raise CutError(f"cut must be one of {CUTS}")
    if stop_at not in STOP_AT_CHOICES:
        raise CutError(f"--stop-at must be one of {STOP_AT_CHOICES}")
    if entry is not None and entry not in ENTRY_CHOICES:
        raise CutError(f"--entry must be one of {ENTRY_CHOICES}")
    if cut == "top":
        if stop_at == "approach":
            raise CutError("REFUSED: --stop-at approach is for the face cut only; the top seam has only the "
                           "cut-start stop (--stop-at cut-start) or the full cut (no --stop-at).")
        if entry is not None:
            raise CutError("REFUSED: --entry is for the face cut only")
        if inward_mm is not None:
            raise CutError("REFUSED: --inward-mm is for the face cut only")
        if start_fraction is not None and not 0.05 <= start_fraction <= 0.95:
            raise CutError(f"--start-fraction {start_fraction} is outside [0.05, 0.95]")
        return {"cut_pattern": "middle_only", "middle_seam_stop": "end",
                # mock 2026-11-30: a previous face debug plan leaves these true and the executor then refuses middle_only
                "left_debug_stop_at_approach": False, "left_debug_stop_at_cut_start": False,
                # 2026-12-08 lead: the new flag only when it is wanted (an executor without it refuses the whole atomic
                # request); a stale true is cleared in cmd_plan after reading the executor
                **({"middle_debug_stop_at_cut_start": True} if stop_at == "cut-start" else {}),
                "top_cut_min_cut_fraction": TOP_MIN_FRACTION,
                "middle_cut_reverse_travel": start_fraction is not None}
    if start_fraction is not None:
        raise CutError("REFUSED: --start-fraction is for the top cut only")
    entry = entry or "raised"   # 2026-11-30: raised by default, as the left arm
    params = {"cut_pattern": "left_only", "middle_seam_stop": "end",
              "left_debug_stop_at_approach": stop_at == "approach",
              "left_debug_stop_at_cut_start": stop_at == "cut-start",
              "left_entry_mode": entry}
    if inward_mm is not None:
        if not 0.0 <= inward_mm <= 8.0:
            raise CutError(f"--inward-mm {inward_mm} is outside [0, 8] mm")
        params["left_cut_inward_m"] = inward_mm / 1000.0
    return params


def user_set_parameters(items):
    """--set PARAM=VALUE list -> dict. The execution flags are only ever set by `execute`."""
    out = {}
    for item in items or []:
        name, sep, raw = item.partition("=")
        if not sep or not name:
            raise CutError(f"--set expects PARAM=VALUE, got {item!r}")
        if name in EXEC_FLAGS:
            raise CutError(f"--set {name}: the execution flags are only set by `execute`")
        out[name] = lc._typed(raw)
    return out


def check_full_execute_preconditions(state, params, state_file):
    """A retained FULL plan (face or top, no debug stop): same snapshot bytes, executor parameters still those of the
    recorded plan, execution flags false. Raises CutError."""
    lc.check_snapshot_state(state, params.get("external_snapshot_file"), state_file)
    expected = state.get("expected_params")
    if not isinstance(expected, dict) or not expected:
        raise CutError("REFUSED: the plan record has no expected_params; plan again")
    for key, value in expected.items():
        have = params.get(key)
        ok = (abs(have - value) <= 1e-12 if isinstance(value, float) and isinstance(have, float)
              else have == value)
        if not ok:
            raise CutError(f"REFUSED: executor parameter {key}={have!r} does not match the recorded "
                           f"{state.get('cut')} plan ({value!r}); plan again")
    for flag in EXEC_FLAGS:
        if params.get(flag) is not False:
            raise CutError(f"REFUSED: {flag} is {params.get(flag)!r} before the dispatch (it must be false). "
                           "Run `right_cut.py disarm` and check why.")
    return True


def start_top_at(path, fraction):
    """Make the converted snapshot's top cut start `fraction` of the seam from the carton's LEFT end (operator
    2026-10-20): the cut runs in the left arm's travel direction, from there to the right end. In the converted
    (relabelled) file seam_start is the carton's right end, so seam_end moves to 1 - fraction of the seam and the two
    midpoints derived from seam_end follow. The file keeps its mtime."""
    if not 0.05 <= fraction <= 0.95:
        raise CutError(f"--start-fraction {fraction} is outside [0.05, 0.95]")
    path = Path(path)
    mtime = path.stat().st_mtime
    doc = json.loads(path.read_text(encoding="utf-8"))
    s, e = doc["seam_start"], doc["seam_end"]
    doc["seam_end"] = {k: s[k] + (1.0 - fraction) * (e[k] - s[k]) for k in ("x", "y", "z")}
    for mid, corner in (("back_middle_right", "back_right"), ("front_middle_right", "front_right")):
        doc[mid] = {k: 0.5 * (doc[corner][k] + doc["seam_end"][k]) for k in ("x", "y", "z")}
    doc[rs.PROVENANCE_KEY]["top_start_fraction_from_left_end"] = fraction
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.utime(path, (mtime, mtime))


def default_source():
    try:
        from ament_index_python.packages import get_package_share_directory
        import yaml
        path = Path(get_package_share_directory("igus_rebel_moveit_config")) / "config" / "box_h_cut_executor.yaml"
        value = yaml.safe_load(path.read_text())["box_h_cut_executor"]["ros__parameters"]["external_snapshot_file"]
        if value:
            return value
    except Exception:  # noqa: BLE001
        pass
    return DEFAULT_SOURCE


# --------------------------------------------------------------------------------- commands
def cmd_plan(args, ros):
    kind, text = ros.hardware_identity()
    print(f"hardware: {kind} ({text})")
    if args.allow_stale and kind != "mock":
        raise CutError("--allow-stale is for mock only")
    params = plan_parameters(args.cut, args.stop_at, args.entry, args.inward_mm, args.start_fraction)
    extras = user_set_parameters(args.set)
    if not params.get("middle_debug_stop_at_cut_start") and lc.middle_stop_flag(ros) is True:
        # a former top stop plan left the flag true; only then is it written (older executors do not have it)
        params["middle_debug_stop_at_cut_start"] = False
        print("note: middle_debug_stop_at_cut_start was true (an earlier top stop plan); setting it false for this plan")
    state_file = Path(args.state)
    state_file.unlink(missing_ok=True)       # a failed plan leaves no record
    source = args.source or default_source()
    output = str(Path(args.output))
    try:
        rs.convert_file(source, output, args.calib, allow_stale=args.allow_stale)
    except rs.ConversionError as exc:
        raise CutError(f"snapshot conversion failed: {exc}") from exc
    print(f"converted {source} -> {output}")
    if args.cut == "top" and args.start_fraction is not None:
        start_top_at(output, args.start_fraction)
        print(f"top cut starts {args.start_fraction * 100:.0f} % of the seam from the LEFT end and runs to the "
              "right end in the left arm's direction")

    if args.cut == "top" and args.stop_at == "cut-start":
        # Top cut-start debug plan: the left tool's top plan (FK check, stop report vs the converted snapshot, record).
        # `params` (incl. middle_cut_reverse_travel for --start-fraction) become the record's expected_params.
        lc_args = SimpleNamespace(cut="top", snapshot=output, timeout=args.timeout, set=[f"{k}={json.dumps(v) if isinstance(v, bool) else v}" for k, v in extras.items()],
                                  full=False, level=None, window=None, state=str(state_file), stop_at="cut-start",
                                  entry="lateral", top_params=params)
        code = lc.cmd_plan(lc_args, ros)
        if code == 0:
            record = json.loads(state_file.read_text())
            record.update({"source": source, "right_arm_single": True, "start_fraction": args.start_fraction})
            state_file.write_text(json.dumps(record, indent=2) + "\n")
        return code

    if args.cut == "face" and args.stop_at != "none":
        # Debug plan up to the approach / cut-start pose: the left tool's plan (FK check, stop report, record).
        rest = {k: v for k, v in params.items()
                if k not in ("cut_pattern", "left_debug_stop_at_approach", "left_debug_stop_at_cut_start",
                             "left_entry_mode")}
        set_items = [f"{k}={json.dumps(v) if isinstance(v, bool) else v}" for k, v in {**rest, **extras}.items()]
        lc_args = SimpleNamespace(snapshot=output, timeout=args.timeout, set=set_items, full=False, level=None,
                                  window=None, state=str(state_file), stop_at=args.stop_at, entry=params["left_entry_mode"])
        code = lc.cmd_plan(lc_args, ros)
        if code == 0:
            record = json.loads(state_file.read_text())
            record.update({"cut": "face", "source": source, "right_arm_single": True})
            state_file.write_text(json.dumps(record, indent=2) + "\n")
        return code

    ros.set_parameters({"external_snapshot_file": output, **extras, **params})
    print("executor parameters set: external_snapshot_file=" + output + " " +
          " ".join(f"{k}={v}" for k, v in {**params, **extras}.items()))
    start = time.monotonic()
    response = ros.trigger(f"{EXECUTOR}/plan_h_cut", args.timeout)
    print(f"plan_h_cut ({args.cut}) success={response.success} in {time.monotonic() - start:.1f} s")
    print(f"message: {response.message}")
    if not response.success:
        return 1
    record = {"cut": args.cut, "stop_at": "none", "entry": params.get("left_entry_mode"), "snapshot": output,
              "snapshot_sha256": lc.file_sha256(output), "source": source, "planned_at": time.time(),
              "domain": os.environ["ROS_DOMAIN_ID"], "message": response.message, "hardware": kind,
              "expected_params": params, "right_arm_single": True}
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Plan retained; record {state_file}. Inspect it in RViz, then: right_cut.py execute")
    return 0


def cmd_execute(args, ros):
    state = lc.read_state(args.state)
    if state and state.get("stop_at") in lc.STOP_AT_CHOICES:
        return lc.cmd_execute(args, ros)       # approach / cut-start debug plan, face or top (both flags, final pose check)
    kind, text = ros.hardware_identity()
    print(f"hardware identity OK: {kind} ({text})")
    names = ["external_snapshot_file", *((state or {}).get("expected_params") or {}), *EXEC_FLAGS]
    params = dict(zip(names, ros.get_parameters(EXECUTOR, names)))
    check_full_execute_preconditions(state, params, args.state)
    print(f"retained FULL {state['cut']} plan from {state['snapshot']}\n  {state['message']}")
    if not confirm_real(kind, f"FULL {state['cut']} cut"):
        return 1
    armed = False
    try:
        ros.log_buffer.clear()
        ros.set_parameter("execution_enabled", True)
        armed = True
        response = ros.trigger(f"{EXECUTOR}/execute_planned_h_cut", 60.0)
        print(f"execute_planned_h_cut: success={response.success} message={response.message}")
        if not response.success:
            return 1
        print(f"dispatched; waiting up to {args.timeout:.0f} s for '{DONE_TEXT}' ...")
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            ros.rclpy.spin_once(ros.node, timeout_sec=0.2)
            while ros.log_buffer:
                name, text_ = ros.log_buffer.pop(0)
                if name != EXECUTOR_NAME:
                    continue
                if DONE_TEXT in text_:
                    print(DONE_TEXT)
                    return 0
                if any(fail in text_ for fail in FAIL_TEXTS):
                    print(f"EXECUTION FAILED: {text_}")
                    return 1
        print(f"TIMEOUT: no completion message within {args.timeout:.0f} s; the arm may still be moving. "
              "Use the pendant / e-stop if needed.")
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Note: a trajectory already dispatched keeps running; stop the arm with the "
              "pendant / e-stop.")
        return 130
    finally:
        if armed:
            lc.disarm(ros)


def cmd_retract(args, ros):
    state = lc.read_state(args.state)
    if state and state.get("cut") == "top" and state.get("stop_at") not in lc.TOP_STOP_AT_CHOICES:
        raise CutError("REFUSED: retract is for the face cut (along the face normal) or after a top `plan top "
                       "--stop-at cut-start` stop (straight up); after a full top cut back out with teleop / the "
                       "pendant")
    return lc.cmd_retract(args, ros)


def cmd_home(args, ros):
    # mock 2026-11-30: after a full cut the arm is already home and the planned home move has one point -> report, exit 0
    joints = ros.fresh_joints()
    arm = [joints.get(f"joint{i}") for i in range(1, 7)]
    if all(q is not None and abs(q) <= lc.JOINT_TOL_RAD for q in arm):
        kind, text = ros.hardware_identity()
        print(f"hardware identity OK: {kind} ({text})")
        print(f"already at home (all joints within {lc.JOINT_TOL_RAD} rad of 0); nothing to move")
        return 0
    return lc.cmd_home(args, ros)


def cmd_disarm(args, ros):
    return 0 if lc.disarm(ros) else 1


def cmd_status(args, ros):
    kind, text = ros.hardware_identity()
    print(f"hardware: {kind} ({text})")
    names = ["external_snapshot_file", "cut_pattern", "left_debug_stop_at_approach", "left_debug_stop_at_cut_start",
             "middle_debug_stop_at_cut_start", "left_entry_mode", *EXEC_FLAGS]
    for name, value in zip(names, ros.get_parameters(EXECUTOR, names)):
        print(f"  {name} = {value!r}")
    state = lc.read_state(args.state)
    if not state:
        print(f"no plan record {args.state}")
        return 0
    print(f"plan record {args.state}: cut={state.get('cut')} stop_at={state.get('stop_at')} "
          f"entry={state.get('entry')} snapshot={state.get('snapshot')}")
    snap = state.get("snapshot")
    if snap and Path(snap).is_file():
        print(f"  snapshot sha256 {'matches' if lc.file_sha256(snap) == state.get('snapshot_sha256') else 'DIFFERS from'} "
              "the record")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", default=DEFAULT_STATE, help="plan record (default: %(default)s)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT,
                        help="converted (right base frame) snapshot (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="convert the snapshot, set the cut and plan it")
    plan.add_argument("cut", choices=CUTS)
    plan.add_argument("--stop-at", choices=STOP_AT_CHOICES, default="none",
                      help="stop the plan at the approach pose (before the entry; face only) or the cut start (blade "
                           "inside the face / inside the carton top for `plan top`; the knife is NOT switched by this "
                           "tool); default none = full cut")
    plan.add_argument("--entry", choices=ENTRY_CHOICES, default=None,
                      help="face only: raised (default, as the left arm) or lateral (lateral hover moved up by left_entry_hover_height_m when raised)")
    plan.add_argument("--source", help=f"perception snapshot (default: the executor YAML's external_snapshot_file, {DEFAULT_SOURCE})")
    plan.add_argument("--calib", default=str(rs.DEFAULT_CALIBRATION))
    plan.add_argument("--allow-stale", action="store_true", help="MOCK ONLY: accept an old source file")
    plan.add_argument("--timeout", type=float, default=300.0, help="plan_h_cut timeout [s]")
    plan.add_argument("--inward-mm", type=float, default=None,
                      help="face only: push the whole stroke this far into the detected face (left_cut_inward_m, "
                           "0..8 mm); default: the executor's value (dual right-arm setting)")
    plan.add_argument("--start-fraction", type=float, default=None,
                      help="top only: start the cut this fraction of the seam from the carton's LEFT end "
                           "(0.05..0.95) and cut toward the right end in the left arm's direction")
    plan.add_argument("--set", action="append", metavar="PARAM=VALUE",
                      help="extra planning parameter, e.g. left_cut_extend_to_corners=false (repeatable)")
    execute = sub.add_parser("execute", help="dispatch the retained plan")
    execute.add_argument("--timeout", type=float, default=900.0, help="wait for completion [s]")
    sub.add_parser("disarm", help="set execution_enabled and debug_motion_execution_enabled false")
    sub.add_parser("status", help="hardware identity, executor flags, plan record")
    sub.add_parser("home", help="plan + execute a move to the SRDF home pose (all joints 0), typed yes on the real arm")
    insp = sub.add_parser("inspect", help="inspect poses: teach / go / capture (the left tool's code, right cameras)")
    insp_sub = insp.add_subparsers(dest="inspect_command", required=True)
    teach = insp_sub.add_parser("teach", help="store the current tool pose relative to the box frame (read only)")
    teach.add_argument("--name", default="cut_view")
    teach.add_argument("--poses-dir", default=None, help=f"default {lc.INSPECT_POSES_DIR}")
    go = insp_sub.add_parser("go", help="move to the taught view (typed yes on the real arm)")
    go.add_argument("--name", default="cut_view")
    go.add_argument("--poses-dir", default=None)
    go.add_argument("--same-joints", action="store_true", help="go to the TAUGHT joints (fixed robot pose)")
    go.add_argument("--planned-snapshot-sha", default=None)
    go.add_argument("--max-joint-delta", type=float, default=0.6)
    cap = insp_sub.add_parser("capture", help="save wrist + scene images, joints, TF and the snapshot of a standing arm")
    cap.add_argument("--run-id", required=True)
    cap.add_argument("--settle-timeout", type=float, default=15.0)
    cap.add_argument("--out-dir", default=lc.DEFAULT_INSPECT_OUT)
    cap.add_argument("--image-timeout", type=float, default=5.0)
    retract = sub.add_parser("retract", help="straight move out from the current pose: along the face normal, or straight "
                                             "up along the top normal after a `plan top --stop-at cut-start` stop")
    retract.add_argument("--mm", type=float, default=80.0, help="distance [mm] (default %(default)s)")
    retract.add_argument("--clear-carton", action="store_true",
                         help="MOCK only: remove the carton collision object first (blade stopped inside the carton)")
    retract.add_argument("--velocity-scaling", type=float, default=lc.RETRACT_VELOCITY_SCALING)
    retract.add_argument("--acceleration-scaling", type=float, default=lc.RETRACT_ACCELERATION_SCALING)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    # 2026-12-11: the run script runs two of these at once (BEFORE photo + plan): give each process its own node name
    # (the left tool's Node("left_cut_cli")) so the two do not share one name on the graph.
    sys.argv += ["--ros-args", "-r", f"__node:=right_cut_cli_{os.getpid()}"]
    try:
        lc.require_domain()
        ros = lc.Ros()
    except CutError as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        return {"plan": cmd_plan, "execute": cmd_execute, "disarm": cmd_disarm, "retract": cmd_retract,
                "home": cmd_home, "status": cmd_status, "inspect": lc.cmd_inspect}[args.command](args, ros)
    except CutError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    finally:
        ros.shutdown()


if __name__ == "__main__":
    sys.exit(main())
