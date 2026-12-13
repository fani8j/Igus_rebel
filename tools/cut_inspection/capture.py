#!/usr/bin/env python3
"""Cut inspection: photograph the 3 tape lines of an H-cut (top seam, LEFT end face, RIGHT end face) with the knife-holder Gemini 305
of each arm (colour + aligned depth) plus one scene-camera (Gemini 336 /camera) frame.  Dataset collection only: no cut decision.

    python3 capture.py --stage before --box-id box_001                        # PLAN ONLY (default): plans, checks, previews, no motion
    python3 capture.py --stage before --box-id box_001 --execute              # mock hardware
    python3 capture.py --stage before --box-id box_001 --execute --real       # real hardware (typed MOVE + Enter before each view)
    python3 capture.py --stage after  --box-id box_001 --execute --real --run-id <cut run>   # reuses the 'before' joint goals

Needs: the dual stack (dual_table.launch.py + the dual move_group, plan-only), rebel_cameras with wrist:=true right_wrist:=true (and
the scene camera), and the dual_cut_coordinator idle.  See README.md for the exact real-cell sequence.

Views (box-relative, from the snapshot in `world`):  left arm: left_face, left_top_seam_1[, _2];  right arm: right_face, right_top_seam_1[, _2].
ONE ARM MOVES AT A TIME; the other arm must stand at home and is watched.  After its views each arm returns home.
--parallel (both arms, exactly one view per arm, e.g. --views left_face,right_face): BOTH ARMS MOVE AT THE SAME TIME - step 1 = left -> its
view and right -> its view together, both pictures, step 2 = both home together.  The two trajectories are time-aligned and checked
COMBINED (both arms at the same instants, whole planning scene) before anything moves.
Output: <out>/<box-id>/{before,after}/<view>_{color.png,depth.png,meta.json}, scene_{color,depth}.png, session.json, goals.json, truth.json.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import signal
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cin_checks as chk  # noqa: E402
import cin_events  # noqa: E402
import cin_fixed as fixed  # noqa: E402
import cin_geometry as geo  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_OUT = "/media/farhan/My Passport/igus_nvidia/cut_inspection"
DEFAULT_SNAPSHOT = "/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json"       # box_h_cut_executor.yaml external_snapshot_file (the
#   dual coordinator's single source: the LEFT executor's external_snapshot_file, same file)
DEFAULT_LEFT_CALIB = os.path.join(REPO, "scan_results/left_approach_20261111/real_handeye/run_trim/result.yaml")
DEFAULT_RECORDINGS_ROOT = "/media/farhan/My Passport/igus_nvidia/cut_videos"
TOOL_VERSION = "cut_inspection/v1"
BOX_OBJECT = "carton"                   # added as <session prefix>carton (cin_<id>_carton)
MAX_DEVIATION_RAD = 0.25
PLAN_MARGIN = 0.95                      # planning scale = margin x the strict cap, so the resampled spline stays under it
MAX_JOINT_CHANGE_RAD = float(np.radians(200.0))    # IK solutions further than this from the previous pose (any joint) are not used


EV = cin_events.NullEvents()            # replaced by an EventLog when --events is given (observation only, see cin_events.py)
_PROMPT_N = [0]


LAST_GOALS_TOL_M = 0.06          # last box's goals are reused when every top corner moved less than this (each goal re-checked)

def say(*a):
    print(*a, flush=True)
    if EV.active:
        text = " ".join(str(x) for x in a).strip()
        if text.startswith("WARNING"):
            EV.emit("warning", message=text)


def ask(io, kind: str, text: str, quit_on_q: bool = True, **fields) -> str:
    """io.prompt(text) plus the `prompt` / `prompt_answered` events (no events without --events: exactly io.prompt)."""
    if not EV.active:
        return io.prompt(text) if quit_on_q else io.prompt(text, quit_on_q=False)
    _PROMPT_N[0] += 1
    pid = _PROMPT_N[0]
    EV.emit("prompt", id=pid, kind=kind, text=text.strip(), **fields)
    ans = io.prompt(text) if quit_on_q else io.prompt(text, quit_on_q=False)
    EV.emit("prompt_answered", id=pid, kind=kind, answer_class=cin_events.answer_class(kind, ans))
    return ans


# =============================================================================================== pure helpers (tested)
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["before", "after"])
    ap.add_argument("--box-id", required=True, help="session directory name below --out")
    ap.add_argument("--snapshot", default=DEFAULT_SNAPSHOT, help="seam_3d_base_link.json of the box (default: the executor's external snapshot)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="dataset root (refused when it is on the root filesystem = drive not mounted)")
    ap.add_argument("--allow-unmounted", action="store_true", help="allow an --out on the root filesystem")
    ap.add_argument("--left-calib", default=DEFAULT_LEFT_CALIB, help="wrist_handeye/v1 result.yaml of the LEFT camera")
    ap.add_argument("--right-calib", default="", help="result.yaml of the RIGHT camera; empty = NOMINAL: the left mount (as side_cut_vision seeds it)")
    ap.add_argument("--views", default="all", help="all or a comma list, e.g. left_face,right_face,left_top_seam_1")
    ap.add_argument("--arms", default="left,right")
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--plan-only", action="store_true", help="(default) plan + check + previews, NO motion")
    m.add_argument("--execute", action="store_true", help="move the arms and capture")
    ap.add_argument("--real", action="store_true", help="REAL hardware: needed with --execute on the real arms (plus typed MOVE); refused on mock")
    ap.add_argument("--scale", type=float, default=0.10, help=f"velocity scaling of joint_limits (default 0.10, max {chk.MAX_SCALE}); "
                    f"accelerations are fixed at {chk.ACC_SCALING} of joint_limits")
    ap.add_argument("--distance", type=float, default=0.28, help="camera-to-line distance in m (default 0.28)")
    ap.add_argument("--tape-distance", type=float, default=geo.TAPE_DEFAULT_DISTANCE_M,
                    help="camera-to-line distance of the tape close-ups <arm>_face_tape_front / _top in m (default 0.17, refused below 0.15; the closest feasible pose is chosen). "
                         "Selecting a tape view raises the cin_carton collision padding to at least 0.025 m")
    ap.add_argument("--roi-depth", type=float, default=0.05, help="band below the top edge that must be in view on the end faces (m)")
    ap.add_argument("--box-padding", type=float, default=0.01, help="padding of the cin_carton collision box footprint (m)")
    ap.add_argument("--run-id", default="", help="id of the cut run this box went through (recorded in session.json)")
    ap.add_argument("--recording-dir", default="", help="recording dir of that cut run (recorded in session.json)")
    ap.add_argument("--allow-no-before", action="store_true",
                    help="stage after: do not refuse when <out>/<box-id>/before has no captured views (recorded as before_missing in session.json)")
    ap.add_argument("--recordings-root", default=DEFAULT_RECORDINGS_ROOT,
                    help="cut recording root (read-only): stage after links the recording whose seam_3d_base_link.json snapshot_id equals the "
                         "current snapshot's, when --run-id and --recording-dir are empty")
    ap.add_argument("--confirm-each", action="store_true", help="prompt before every move even on mock (always on for real)")
    ap.add_argument("--home-tol", type=float, default=chk.HOME_TOL_RAD, help="the non-moving arm must be within this of all-joints-0 (rad)")
    ap.add_argument("--allow-coordinator-stopped", action="store_true")
    ap.add_argument("--no-truth-prompt", action="store_true", help="after the 'after' stage do not offer truth.py")
    ap.add_argument("--no-scene", action="store_true", help="skip the scene-camera frame")
    ap.add_argument("--camera-domain", type=int, default=None,
                    help="ROS domain of the cameras (default: ROS_DOMAIN_ID). A different domain is read through a SECOND rclpy context "
                         "(subscriptions only); motion, TF, joint states, coordinator and HardwareState stay on the main domain")
    ap.add_argument("--camera-localhost-only", type=int, choices=[-1, 0, 1], default=-1,
                    help="ROS_LOCALHOST_ONLY of the camera context only: -1 inherit (default), 0 or 1. The real cell's cameras run with 0, "
                         "and a participant with 1 receives nothing from them")
    ap.add_argument("--approve-all", action="store_true",
                    help="REAL: the one typed MOVE approves EVERY move of this run (no per-move Enter/s/q prompt; operator decision "
                         "2026-11-16). All gates, guards, STOP and the E-stop still apply. Overrides --confirm-each")
    ap.add_argument("--parallel", action="store_true",
                    help="BOTH ARMS MOVE AT THE SAME TIME (needs --arms left,right and --views <one left_*>,<one right_*>): one step to the two views, "
                         "both captures, one step home; combined collision check of the time-aligned trajectories; one prompt per step. "
                         "Default (off): one arm at a time")
    ap.add_argument("--fixed-joints", default="", metavar="left=FILE,right=FILE",
                    help="FIXED-POSE mode (needs --stage after, --run-id): no snapshot-derived view planning; BOTH arms move together to the taught "
                         "single-arm joint poses (cut_view.json, key 'joints' joint1..6 -> arm_<side>_jointN), wrist colour+depth of each arm after a "
                         "verified standstill, both arms home, one scene frame; written in the single-arm layout under --inspect-root. "
                         "All the usual gates apply (--real, MOVE or --approve-all, coordinator, state validity, combined check). "
                         "The snapshot is still used for the carton collision box and the scene gate")
    ap.add_argument("--inspect-root", default="", help="--fixed-joints: root of inspect_left/ and inspect_right/ (default: --out)")
    ap.add_argument("--events", default="", metavar="PATH.jsonl",
                    help="write a machine-readable JSON-lines event stream (stage, plan, prompts, moves, captures, final exit code) to this "
                         "file, flushed per line (for a supervising UI; prompts are still answered on stdin; see cin_events.py). Terminal output unchanged")
    ap.add_argument("--check-hardware-state", action="store_true",
                    help="require/monitor igus_rebel_msgs/HardwareState also on mock hardware (always on for real; used to test that path in mock)")
    return ap


def select_views(all_views: List[geo.ViewSpec], arg: str) -> Tuple[List[geo.ViewSpec], List[str]]:
    """(selected, unknown names)."""
    if arg.strip() in ("", "all"):
        return list(all_views), []
    want = [x.strip() for x in arg.split(",") if x.strip()]
    names = {v.name for v in all_views}
    unknown = [w for w in want if w not in names]
    return [v for v in all_views if v.name in want], unknown


def stage_dir(root: str, box_id: str, stage: str) -> str:
    return os.path.join(root, box_id, stage)


def lines_info(box: geo.Box) -> dict:
    """Per truth line: length, reference end, and (faces) the span of the executor's side-cut path in mm from the back end."""
    s0, s1 = box.pts["seam_start"], box.pts["seam_end"]
    out = {"top_seam": {"length_mm": round(float(np.linalg.norm(s1 - s0)) * 1000, 1),
                        "reference": "from seam_start (end nearer the LEFT arm) towards seam_end"}}
    for arm in geo.ARM_FACE:
        f = geo.face_geometry(box, arm)
        info = {"length_mm": round(f.length * 1000, 1), "reference": f"from the BACK end ({geo.ARM_FACE[arm][0]}) towards the front corner"}
        bm, fm = box.raw.get(f"back_middle_{arm}"), box.raw.get(f"front_middle_{arm}")
        if isinstance(bm, dict) and isinstance(fm, dict):
            try:
                a = np.array([bm["x"], bm["y"], bm["z"]], float)
                b = np.array([fm["x"], fm["y"], fm["z"]], float)
                info["cut_path_span_mm"] = [round(float((a - f.back) @ f.along) * 1000, 1), round(float((b - f.back) @ f.along) * 1000, 1)]
            except (TypeError, ValueError):
                pass
        out[geo.ARM_FACE_NAME[arm]] = info
    return out


def corners_dict(box: geo.Box) -> Dict[str, List[float]]:
    return {k: box.pts[k].tolist() for k in geo.CORNER_KEYS}


AT_GOAL_TOL_RAD = 1e-3      # a move whose goal equals the start within this (max |dq|) is skipped: MoveIt fails (99999) on a zero-length plan


def already_at_goal(q0, qg) -> bool:
    return bool(np.max(np.abs(np.asarray(q0, float) - np.asarray(qg, float))) < AT_GOAL_TOL_RAD)


def camera_from_info(info) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    K = np.array(info.k, float).reshape(3, 3)
    D = geo.norm_dist(np.array(info.d, float))        # ALL coefficients, whatever distortion_model says (Orbbec: 8 rational, labelled plumb_bob)
    return K, D, (int(info.width), int(info.height))


def distortion_model_of(info) -> str:
    return str(getattr(info, "distortion_model", "") or "")


def write_preview(path: str, v: geo.ViewSpec, T_world_cam, K, D, size) -> None:
    import cv2
    W, H = size
    img = np.full((H, W, 3), 40, np.uint8)
    m = geo.IMAGE_MARGIN
    cv2.rectangle(img, (int(m * W), int(m * H)), (int((1 - m) * W), int((1 - m) * H)), (90, 90, 90), 2)
    ov = img.copy()
    cv2.fillPoly(ov, [(np.array(geo.KNIFE_POLYGON_PX, np.float32) * (W / 1280.0)).astype(np.int32)], (0, 0, 200))
    img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
    pix, _ = geo.project(T_world_cam, v.roi, K, D, size)
    if np.all(np.isfinite(pix)):
        cv2.polylines(img, [pix.astype(np.int32).reshape(-1, 1, 2)], True, (0, 200, 0), 2)
    lp, _ = geo.project(T_world_cam, v.line_pts, K, D, size)
    if np.all(np.isfinite(lp)):
        cv2.polylines(img, [lp.astype(np.int32).reshape(-1, 1, 2)], False, (0, 255, 255), 3)
    cv2.putText(img, f"{v.name}: tape line (yellow), region (green), knife (red), 10% margin", (10, int(30 * W / 1280) + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9 * W / 1280, (255, 255, 255), max(1, int(2 * W / 1280)))
    cv2.imwrite(path, img)


def atomic_json(path: str, doc) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def update_session(session_dir: str, stage: str, snap_dict: dict, args_info: dict, stage_info: dict, box: geo.Box, mounts: dict) -> dict:
    path = os.path.join(session_dir, "session.json")
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError):
        doc = {}
    doc.update({"schema": "cut_inspection_session/v1", "box_id": os.path.basename(session_dir), "tool": TOOL_VERSION,
                "lines": lines_info(box), "mounts": {a: m.to_meta() for a, m in mounts.items()},
                "right_mount_nominal": bool(mounts.get("right") and mounts["right"].nominal)})
    for k in ("run_id", "recording_dir"):
        if args_info.get(k):
            doc[k] = args_info[k]
    if stage_info.get("recording_link"):
        doc["recording_link"] = stage_info["recording_link"]
    doc.setdefault("snapshots", {})[stage] = snap_dict
    doc.setdefault("stages", {})[stage] = stage_info
    atomic_json(path, doc)
    return doc


# =============================================================================================== the run
class Run:
    def __init__(self, args):
        self.args = args
        self.io = None
        self.kind = "unknown"
        self.owners: Dict[str, List[str]] = {}
        self.hw_required = False
        self.scene_has_box = False
        self.session_dir = os.path.join(args.out, args.box_id)
        self.sdir = stage_dir(args.out, args.box_id, args.stage)
        self.execute = bool(args.execute)
        self.moved_arms: set = set()
        self.dist_model: Dict[str, str] = {}
        self.stop_unconfirmed = False
        self.initial_comps: list = []
        self.log_lines: List[str] = []
        self.last_scene = None

    # ------------------------------------------------------------------ preflight
    def preflight(self, arms: List[str]) -> None:
        io, a = self.io, self.args
        comps, err = io.hardware_components()
        if err:
            if self.execute:
                raise SystemExit(f"cannot query the controller manager: {err}")
            say(f"WARNING: cannot query the controller manager ({err}); hardware type unknown (plan-only continues)")
        comps = comps or []
        self.kind = chk.hardware_kind([(c["name"], c["class_type"], c["state"]) for c in comps])
        say(f"hardware: {[(c['name'], c['class_type'], c['state']) for c in comps]} -> {self.kind.upper()}")
        why = chk.gate_decision(self.kind, self.execute, a.real)
        if why:
            raise SystemExit(why)
        import cin_io as cio
        from hw_owner import frozen_feedback_requirement, owners_of
        self.initial_comps = comps
        for arm in ("left", "right"):                      # the health of BOTH arms is watched, not only the moving one
            req = frozen_feedback_requirement(comps, cio.joints_of(arm), None)
            self.owners[arm] = [c["name"] for c in owners_of(comps, cio.joints_of(arm))]
            if self.execute and (self.kind != "mock" or a.check_hardware_state):
                self.hw_required = self.hw_required or req["required"] or a.check_hardware_state or self.kind != "mock"
                say(f"  arm_{arm}: {req['detail']}")
        io.initial_kind, io.initial_owners = self.kind, {k: list(v) for k, v in self.owners.items()}
        if self.execute and self.hw_required:
            io.hw_start()
            io.stop_hw_owners = sorted(set(self.owners.get("left", []) + self.owners.get("right", [])))   # post-stop standstill needs them

    def reverify_hardware(self) -> None:
        """Right before every send: the hardware must still be what it was classified as at the start (same kind, same owning
        components per arm); the controller action is bound to the arm by name (/arm_<side>_trajectory_controller/...)."""
        import cin_io as cio
        from hw_owner import owners_of
        comps, err = self.io.hardware_components()
        if err or not comps:
            raise SystemExit(f"REFUSED: hardware classification cannot be re-verified ({err or 'no components'})")
        kind = chk.hardware_kind([(c["name"], c["class_type"], c["state"]) for c in comps])
        if kind != self.kind:
            raise SystemExit(f"REFUSED: hardware changed from {self.kind} to {kind} since the start")
        for arm in ("left", "right"):
            now = [c["name"] for c in owners_of(comps, cio.joints_of(arm))]
            if sorted(now) != sorted(self.owners.get(arm, [])):
                raise SystemExit(f"REFUSED: owners of the {arm} arm's joints changed from {self.owners.get(arm)} to {now}")

    def coordinator_check(self) -> None:
        io = self.io
        deadline = time.monotonic() + 4.0
        while io.coord is None and time.monotonic() < deadline:
            time.sleep(0.1)
        if io.coord is None:
            ok, msg = chk.coordinator_gate(None, None, self.kind)
        else:
            st, t, latched = io.coord
            ok, msg = chk.coordinator_gate(st, time.monotonic() - t, self.kind, latched, self.args.allow_coordinator_stopped)
        say(f"coordinator interlock: {msg}")
        if not ok:
            if self.execute or self.kind == "real":
                raise SystemExit("REFUSED: " + msg)
            say("  (plan-only: continuing, but an execute would be refused)")

    def coordinator_now(self) -> Tuple[bool, str]:
        """Coordinator policy at THIS moment (no waiting): fresh (<= 1 s on real), not latched, idle-like."""
        io = self.io
        if io.coord is None:
            return chk.coordinator_gate(None, None, self.kind)
        st, t, latched = io.coord
        return chk.coordinator_gate(st, time.monotonic() - t, self.kind, latched, self.args.allow_coordinator_stopped)

    def final_gates(self, arm: str, q_plan_start: np.ndarray) -> dict:
        """ALL gates, immediately before the goal is sent (called by io.execute as pre_send).  ORDER: (1) the BLOCKING work first
        (hardware discovery / re-verification, then a standstill wait of whole fresh windows); (2) THEN ONE snapshot of the cell:
        full 12-joint state, coordinator status, hardware feedback, standstill verdict, all taken at the same instant and validated
        from that snapshot only.  Returns the snapshot {q_arm, q_other, coord, ever_seen}; the running guard's other-arm reference is
        exactly this home-checked state.  Raises SystemExit (REFUSED); nothing has been sent at that point."""
        import cin_io as cio
        io, a = self.io, self.args
        other = "right" if arm == "left" else "left"
        self.reverify_hardware()
        try:
            io.wait_standstill(1.0, 0.002, timeout=10.0)
        except TimeoutError as e:
            raise SystemExit(f"REFUSED: no fresh standing-still state of the whole cell ({e})")
        # ---- the ONE snapshot (no blocking call below this line)
        now = time.monotonic()
        state = io.current_all()
        coord = io.coord
        still, still_msg = io.standstill_now(1.0, 0.002)
        hw_fail = io.hw_preflight(sorted(set(self.owners.get("left", []) + self.owners.get("right", [])))) if self.hw_required else []
        if state is None:
            raise SystemExit("REFUSED: no fresh state of every joint of both arms")
        if not still:
            raise SystemExit(f"REFUSED: no fresh standing-still state of the whole cell ({still_msg})")
        q_arm = np.array([state[j] for j in cio.joints_of(arm)])
        q_oth = np.array([state[j] for j in cio.joints_of(other)])
        if not chk.arm_is_home(q_oth, a.home_tol):
            raise SystemExit(f"REFUSED: the {other} arm is not at home (joints {np.round(q_oth, 3).tolist()} rad, tolerance {a.home_tol})")
        if np.max(np.abs(q_arm - q_plan_start)) > chk.START_TOL_RAD:
            raise SystemExit(f"REFUSED: the {arm} arm differs {np.max(np.abs(q_arm - q_plan_start)):.4f} rad from the planned start "
                             f"(> {chk.START_TOL_RAD}): moved since planning")
        if coord is None:
            ok, msg = chk.coordinator_gate(None, None, self.kind)
        else:
            ok, msg = chk.coordinator_gate(coord[0], now - coord[1], self.kind, coord[2], a.allow_coordinator_stopped)
        if not ok:
            raise SystemExit("REFUSED: " + msg)
        if hw_fail:
            raise SystemExit("REFUSED: robot feedback not healthy: " + "; ".join(hw_fail))
        return {"q_arm": q_arm, "q_other": q_oth, "coord": coord, "ever_seen": coord is not None, "state": state, "t": now}

    def send_gate(self, arm: str, snap1: dict, first_point: np.ndarray) -> dict:
        """The SHORT final gate, immediately before send_goal (no blocking call): fresh joints of both arms (<= 0.5 s), whole cell still standing
        still, the measured start within 0.002 rad of the FIRST POINT of the trajectory that will be sent, the other arm unchanged from the
        validated snapshot the collision check used (<= 0.01 rad), coordinator and hardware feedback fine.  Returns the snapshot the running
        guard uses as its reference; execute() additionally refuses if it is older than 0.5 s at the send."""
        import cin_io as cio
        io, a = self.io, self.args
        other = "right" if arm == "left" else "left"
        now = time.monotonic()
        state = io.current_all(chk.STATE_MAX_AGE_S)
        coord = io.coord
        still, still_msg = io.standstill_now(1.0, 0.002)
        hw_fail = io.hw_preflight(sorted(set(self.owners.get("left", []) + self.owners.get("right", [])))) if self.hw_required else []
        if state is None:
            raise SystemExit("REFUSED: final gate: joints of both arms are not fresh")
        if not still:
            raise SystemExit(f"REFUSED: final gate: the cell is not standing still ({still_msg})")
        q_arm = np.array([state[j] for j in cio.joints_of(arm)])
        q_oth = np.array([state[j] for j in cio.joints_of(other)])
        if np.max(np.abs(q_arm - first_point)) > chk.START_TOL_RAD:
            raise SystemExit(f"REFUSED: final gate: measured start differs {np.max(np.abs(q_arm - first_point)):.4f} rad from the first trajectory "
                             f"point (> {chk.START_TOL_RAD})")
        if not chk.arm_is_home(q_oth, a.home_tol) or np.max(np.abs(q_oth - snap1["q_other"])) > chk.OTHER_ARM_TOL_RAD:
            raise SystemExit(f"REFUSED: final gate: the {other} arm is not at home / moved since the collision-checked snapshot")
        if coord is None:
            ok, msg = chk.coordinator_gate(None, None, self.kind)
        else:
            ok, msg = chk.coordinator_gate(coord[0], now - coord[1], self.kind, coord[2], a.allow_coordinator_stopped)
        if not ok:
            raise SystemExit("REFUSED: final gate: " + msg)
        if hw_fail:
            raise SystemExit("REFUSED: final gate: robot feedback not healthy: " + "; ".join(hw_fail))
        return {"q_arm": q_arm, "q_other": q_oth, "coord": coord, "ever_seen": coord is not None, "state": state, "t": now}

    def collision_check_trajectory(self, arm: str, t, p, v, a, base: Optional[dict] = None):
        """Collision check of the trajectory ITSELF: positions along the controller's quintics at <= 0.02 rad resolution (sampled, not a
        swept-volume proof), with the other arm at `base` (the validated snapshot state).  Returns (ok, n_checked, index_of_first_invalid)."""
        dense = chk.thin_to_resolution(chk.quintic_eval(t, p, v, a, chk.dense_times(t))[0], chk.DENSIFY_STEP_RAD)
        ok, n, bad = self.io.path_valid(arm, dense, base)
        return ok, n, bad, len(dense)

    def other_home_check(self, arm: str) -> None:
        other = "right" if arm == "left" else "left"
        q = self.io.q_arm(other)
        if not chk.arm_is_home(q, self.args.home_tol):
            raise SystemExit(f"REFUSED: the {other} arm is not at home (joints {np.round(q, 3).tolist()} rad, tolerance {self.args.home_tol}): "
                             f"move it home first; only one arm moves at a time")

    # ------------------------------------------------------------------ both arms together (--parallel)
    def pair_check(self, label: str, moves: Dict[str, dict], base: Optional[Dict[str, float]] = None, trajs: Optional[Dict[str, tuple]] = None):
        """Time-align the two arms' trajectories (same duration = the longer; the shorter is stretched, never faster than --scale) and check
        the COMBINED state validity of both arms at the same instants (>= the single-arm sampling density: no joint of either arm moves
        more than DENSIFY_STEP_RAD between two checked instants; start and end state included) against the whole scene incl. the carton.
        `trajs` overrides the trajectories of `moves` (rebuilt from the measured state).  Raises SystemExit('REFUSED ...') on any invalid
        sample or any plan problem of the stretched trajectories.  Returns (aligned {arm: (t, p, v, a)}, duration, n_checked)."""
        tr = trajs or {arm: (m["times"], m["pos"], m["vel"], m["acc"]) for arm, m in moves.items()}
        aligned, dur = chk.align_trajectories(tr)
        for arm, (t, p, v, a) in aligned.items():
            prob = chk.check_plan(p[0], p[-1], t, p, v, a, self.args.scale, True, q6_ref=p[0][5])
            if prob:
                raise SystemExit(f"REFUSED: both-arms step {label}: the time-aligned {arm} trajectory has problems: " + "; ".join(prob))
        ts, q = chk.combined_samples(aligned, chk.DENSIFY_STEP_RAD)
        ok, n, bad, contacts = self.io.pair_path_valid(q["left"], q["right"], base)
        if not ok:
            raise SystemExit(f"REFUSED: both-arms step {label}: combined sample {bad} of {len(ts)} (t = {ts[bad]:.1f} s of {dur:.1f} s) is in "
                             f"collision / invalid with both arms at the same instant (contacts {contacts[:3]}): nothing moved")
        return aligned, dur, n

    def final_gates_parallel(self, q_start: Dict[str, np.ndarray], require_home: bool) -> dict:
        """final_gates for a both-arms step: the same gates, applied to BOTH arms (hardware re-verification, standstill wait, then ONE
        snapshot: fresh 12 joints, coordinator, hardware feedback, standstill).  Each arm must be within START_TOL of its planned start;
        at the first step both must stand at home.  Raises SystemExit (REFUSED); nothing has been sent."""
        import cin_io as cio
        io, a = self.io, self.args
        self.reverify_hardware()
        try:
            io.wait_standstill(1.0, 0.002, timeout=10.0)
        except TimeoutError as e:
            raise SystemExit(f"REFUSED: no fresh standing-still state of the whole cell ({e})")
        now = time.monotonic()
        state = io.current_all()
        coord = io.coord
        still, still_msg = io.standstill_now(1.0, 0.002)
        hw_fail = io.hw_preflight(sorted(set(self.owners.get("left", []) + self.owners.get("right", [])))) if self.hw_required else []
        if state is None:
            raise SystemExit("REFUSED: no fresh state of every joint of both arms")
        if not still:
            raise SystemExit(f"REFUSED: no fresh standing-still state of the whole cell ({still_msg})")
        q = {arm: np.array([state[j] for j in cio.joints_of(arm)]) for arm in ("left", "right")}
        for arm in ("left", "right"):
            if require_home and not chk.arm_is_home(q[arm], a.home_tol):
                raise SystemExit(f"REFUSED: the {arm} arm is not at home (joints {np.round(q[arm], 3).tolist()} rad, tolerance {a.home_tol})")
            if np.max(np.abs(q[arm] - q_start[arm])) > chk.START_TOL_RAD:
                raise SystemExit(f"REFUSED: the {arm} arm differs {np.max(np.abs(q[arm] - q_start[arm])):.4f} rad from the planned start "
                                 f"(> {chk.START_TOL_RAD}): moved since planning")
        if coord is None:
            ok, msg = chk.coordinator_gate(None, None, self.kind)
        else:
            ok, msg = chk.coordinator_gate(coord[0], now - coord[1], self.kind, coord[2], a.allow_coordinator_stopped)
        if not ok:
            raise SystemExit("REFUSED: " + msg)
        if hw_fail:
            raise SystemExit("REFUSED: robot feedback not healthy: " + "; ".join(hw_fail))
        return {"q": q, "coord": coord, "ever_seen": coord is not None, "state": state, "t": now}

    def send_gate_parallel(self, first_points: Dict[str, np.ndarray]) -> dict:
        """The SHORT final gate for a both-arms step, right before the sends (no blocking call): fresh joints of both arms (<= 0.5 s), cell
        standing still, each arm's measured start within START_TOL of the first point of ITS trajectory, coordinator and hardware fine."""
        import cin_io as cio
        io, a = self.io, self.args
        now = time.monotonic()
        state = io.current_all(chk.STATE_MAX_AGE_S)
        coord = io.coord
        still, still_msg = io.standstill_now(1.0, 0.002)
        hw_fail = io.hw_preflight(sorted(set(self.owners.get("left", []) + self.owners.get("right", [])))) if self.hw_required else []
        if state is None:
            raise SystemExit("REFUSED: final gate: joints of both arms are not fresh")
        if not still:
            raise SystemExit(f"REFUSED: final gate: the cell is not standing still ({still_msg})")
        for arm in ("left", "right"):
            qa = np.array([state[j] for j in cio.joints_of(arm)])
            if np.max(np.abs(qa - first_points[arm])) > chk.START_TOL_RAD:
                raise SystemExit(f"REFUSED: final gate: measured {arm} start differs {np.max(np.abs(qa - first_points[arm])):.4f} rad from the "
                                 f"first trajectory point (> {chk.START_TOL_RAD})")
        if coord is None:
            ok, msg = chk.coordinator_gate(None, None, self.kind)
        else:
            ok, msg = chk.coordinator_gate(coord[0], now - coord[1], self.kind, coord[2], a.allow_coordinator_stopped)
        if not ok:
            raise SystemExit("REFUSED: final gate: " + msg)
        if hw_fail:
            raise SystemExit("REFUSED: final gate: robot feedback not healthy: " + "; ".join(hw_fail))
        return {"coord": coord, "ever_seen": coord is not None, "state": state, "t": now}

    def ask_parallel(self, label: str, moves: Dict[str, dict], duration_s: float) -> str:
        """ONE prompt for the whole both-arms step: only an EMPTY line executes; s = skip BOTH arms, q = quit."""
        extra: dict = {"arm": "both", "label": label, "parallel": True, "arms": ["left", "right"], "duration_s": round(float(duration_s), 1),
                       "max_change_deg": round(max(float(m["max_change_deg"]) for m in moves.values()), 1)}
        prevs = {arm: os.path.join(self.sdir, "plan", f"preview_{nm}.png") for arm, nm in self._parallel_view_names.items()} \
            if label != "home" else {}
        prevs = {arm: pth for arm, pth in prevs.items() if os.path.isfile(pth)}
        if prevs:
            extra["previews"] = prevs
            extra["preview"] = prevs.get("left") or next(iter(prevs.values()))
        for _ in range(20):
            ans = ask(self.io, "per_move", f"  [both:{label}] Enter (empty line) = move BOTH arms, s = skip this step, q = quit: ", **extra)
            c = chk.classify_move_answer(ans)
            if c in ("go", "skip", "quit"):
                return c
            say(f"  '{ans.strip()}' is not an answer: only an EMPTY line moves, s skips, q quits")
        raise SystemExit("REFUSED: no valid answer at the move prompt")

    _parallel_view_names: Dict[str, str] = {}

    def run_parallel_step(self, label: str, goals: Dict[str, np.ndarray], confirm: bool, require_home: bool) -> bool:
        """BOTH arms move at the same time to `goals` ({'left': q6, 'right': q6}).  Plan each arm from the ACTUAL state, time-align, check the
        combined collision samples, ONE confirmation, run ALL gates for both arms once more (one snapshot), rebuild from the measured
        state and re-check combined, send both goals at the same moment (barrier), supervise both (any failure cancels the other arm
        too), verify.  Returns False when the step was skipped (nothing moved)."""
        import cin_io as cio
        io = self.io
        arms = ("left", "right")
        io.check_stop()
        self.coordinator_check()
        io.wait_standstill(1.0, 0.002, timeout=10.0)
        base = io.wait_joint_states()
        q0 = {arm: np.array([base[j] for j in cio.joints_of(arm)]) for arm in arms}
        if require_home:
            for arm in arms:
                if not chk.arm_is_home(q0[arm], self.args.home_tol):
                    raise SystemExit(f"REFUSED: the {arm} arm is not at home (joints {np.round(q0[arm], 3).tolist()} rad, tolerance "
                                     f"{self.args.home_tol}): move it home first")
        at = {arm: already_at_goal(q0[arm], goals[arm]) for arm in arms}
        if all(at.values()):
            say(f"  both-arms step {label}: SKIPPED - both arms are already at the goal")
            for arm in arms:
                EV.emit("move_skipped", arm=arm, label=label, reason="already_at_goal")
            return True
        if any(at.values()):
            raise SystemExit(f"REFUSED: both-arms step {label}: only one arm ({[a for a in arms if at[a]][0]}) is already at its goal; "
                             f"run it without --parallel")
        moves = {arm: self.plan_move(arm, q0[arm], np.asarray(goals[arm], float), label) for arm in arms}
        aligned, dur, n = self.pair_check(label, moves, base)
        say(f"  both arms {label}: " + ", ".join(f"{arm} {moves[arm]['max_change_deg']:.0f} deg ({moves[arm]['duration_s']:.0f} s alone)" for arm in arms) +
            f" -> {dur:.0f} s together at scale {self.args.scale:.2f}; {n} COMBINED positions (both arms at the same instants) state-valid")
        if confirm and self.ask_parallel(label, moves, dur) == "skip":
            say("  skipped (both arms)")
            for arm in arms:
                EV.emit("move_skipped", arm=arm, label=label, parallel=True)
            return False
        self.moved_arms.update(arms)
        for arm in arms:
            EV.emit("move_start", arm=arm, label=label, parallel=True)
        snap1 = self.final_gates_parallel(q0, require_home)             # AFTER the operator's Enter: ONE snapshot for BOTH arms
        built = {arm: self.build_move(arm, moves[arm]["waypoints"], np.asarray(goals[arm], float), snap1["q"][arm]) for arm in arms}
        aligned, dur, n2 = self.pair_check(label, moves, snap1["state"], trajs={arm: built[arm][:4] for arm in arms})   # the ACTUAL trajectories
        snap2 = self.send_gate_parallel({arm: aligned[arm][1][0] for arm in arms})
        jts = {arm: io.make_joint_trajectory(arm, *aligned[arm]) for arm in arms}
        abort = _Abort()
        barrier = threading.Barrier(2)
        seen = snap2["ever_seen"]
        results: Dict[str, dict] = {}
        excs: Dict[str, BaseException] = {}

        def guard_for(arm):
            t, p = aligned[arm][0], aligned[arm][1]

            def guard(el, q_arm):
                if abort.reason:
                    return "the other arm's motion ended abnormally (" + abort.reason + ")"
                why = self.supervision_failure(None, None, seen)       # coordinator + hardware of BOTH arms; no 'other arm stands still' check
                if not why and el > 1.0:
                    dev = chk.traj_deviation(t, p, el, q_arm)
                    if dev > chk.PARALLEL_MAX_DEVIATION_RAD:
                        why = f"arm deviates {dev:.2f} rad from the plan (limit {chk.PARALLEL_MAX_DEVIATION_RAD} while both arms move)"
                if why:
                    abort.trip(f"{arm}: {why}")
                return why
            return guard

        def pre_send_for(arm):
            def pre_send():
                try:
                    barrier.wait(timeout=10.0)                      # both arms passed ALL gates: send together
                except threading.BrokenBarrierError:
                    raise SystemExit("REFUSED: the other arm's send was refused / failed; nothing sent for this arm")
                EV.emit("move_sent", arm=arm, label=label, parallel=True)
                return jts[arm], aligned[arm][0], aligned[arm][1], snap2["t"]
            return pre_send

        def worker(arm):
            try:
                results[arm] = io.execute(arm, jts[arm], aligned[arm][0], aligned[arm][1], guard_for(arm), pre_send_for(arm),
                                          multi=True, abort_hook=abort.trip)
            except BaseException as e:  # noqa: BLE001
                excs[arm] = e
                barrier.abort()                                      # a failure before the send must not leave the other arm waiting
                abort.trip(f"{arm}: {type(e).__name__}: {e}"[:300])

        for arm in arms:
            if hasattr(io, "ensure_cancel_client"):
                io.ensure_cancel_client(arm)                         # not lazily from two threads at once
        threads = [threading.Thread(target=worker, args=(arm,), name=f"move-{arm}", daemon=True) for arm in arms]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        problems: List[BaseException] = []
        for arm in arms:
            try:
                self._parallel_outcome(arm, label, results.get(arm), excs.get(arm), abort)
            except BaseException as e:  # noqa: BLE001
                problems.append(e)
        if problems:
            for kind in (StopUnconfirmed, cio.UserStop):
                for e in problems:
                    if isinstance(e, kind):
                        raise e
            primary = [e for e in problems if "other arm's motion ended" not in str(e) and "other arm's send" not in str(e)]
            raise (primary or problems)[0]
        io.wait_standstill(1.0, 0.002, timeout=30.0)
        for arm in arms:
            err = float(np.max(np.abs(io.q_arm(arm) - np.asarray(goals[arm], float))))
            if err > 0.02:
                raise RuntimeError(f"{arm} arm stopped {err:.3f} rad from the goal ({label}) - aborting, no automatic recovery")
            say(f"  reached {label} {arm} (error {err:.4f} rad)")
            EV.emit("move_finished", arm=arm, label=label, error_rad=round(err, 5), parallel=True)
        return True

    def _parallel_outcome(self, arm: str, label: str, res: Optional[dict], e: Optional[BaseException], abort) -> None:
        """The per-arm result handling of run_move, for one arm of a both-arms step.  Raises on any problem (returns None when fine)."""
        import cin_io as cio
        io = self.io
        if e is not None:
            r = getattr(e, "cin_result", None)
            if isinstance(e, cio.UserStop):
                EV.emit("move_cancelled", arm=arm, label=label, reason=str(e), stop_confirmed=(r or {}).get("stop_confirmed"), parallel=True)
            else:
                EV.emit("move_failed", arm=arm, label=label, error=f"{type(e).__name__}: {e}"[:400], parallel=True)
            if r is not None and r.get("sent") and r.get("stop_confirmed") is not True:
                self.stop_unconfirmed = True
                raise StopUnconfirmed(f"{arm}:{label}: stop could not be confirmed ({r.get('standstill_detail')}; terminal status "
                                      f"{r.get('terminal_status')}, cancel codes {r.get('cancel_codes')}, problems {r.get('problems')})") from e
            raise e
        res = res or {}
        if res.get("stop_confirmed") is False or (res.get("reason") and res.get("stop_confirmed") is not True):
            EV.emit("move_cancelled", arm=arm, label=label, reason=str(res.get("reason")), stop_confirmed=False, parallel=True)
            self.stop_unconfirmed = True
            raise StopUnconfirmed(f"{arm}:{label}: {res.get('reason')}: stop not confirmed (terminal status {res.get('terminal_status')}, "
                                  f"standstill {res.get('standstill_detail')}, cancel codes {res.get('cancel_codes')}, problems {res.get('problems')})")
        if res.get("reason"):
            EV.emit("move_cancelled", arm=arm, label=label, reason=str(res.get("reason")), stop_confirmed=True, parallel=True)
            if io.stop_event.is_set():
                raise cio.UserStop(res["reason"])
            raise RuntimeError(f"{arm} move cancelled: {res['reason']} - goal ended (terminal status "
                               f"{chk.CANCEL_TERMINAL.get(res['terminal_status'])}), BOTH arms were stopped and stand still; NOT going home automatically")
        if res.get("error_code") != 0:
            abort.trip(f"{arm}: result {res.get('error_code')}")
            EV.emit("move_failed", arm=arm, label=label, error=f"result {res.get('error_code')}", parallel=True)
            raise RuntimeError(f"{arm} move failed: result {res} - the arm holds where it is; NOT going home automatically")

    # ------------------------------------------------------------------ camera
    def camera_params(self, arm: str):
        a = self.args
        pre = f"/arm_{arm}/wrist_camera"
        n_pub = self.io.topic_publishers(f"{pre}/color/image_raw")
        if n_pub == 0:
            msg = (f"{pre}/color/image_raw is not published: the wrist Gemini 305s are OFF by default. Start them with "
                   f"`ros2 launch rebel_cameras cameras.launch.py wrist:=true right_wrist:=true`")
            if self.execute:
                raise SystemExit("REFUSED: " + msg)
            say("WARNING: " + msg + " (plan-only: default intrinsics 1280x800 K=626/640/400 used)")
            self.dist_model[arm] = "none (default fallback)"
            return geo.DEFAULT_K, np.zeros(5), geo.DEFAULT_SIZE, "default_fallback"
        from sensor_msgs.msg import CameraInfo
        from rclpy.qos import qos_profile_sensor_data
        got: list = []
        sub = self.io.cam_node.create_subscription(CameraInfo, f"{pre}/color/camera_info", got.append, qos_profile_sensor_data,
                                                   callback_group=self.io.cam_cb)
        t0 = time.monotonic()
        while not got and time.monotonic() - t0 < 5.0:
            time.sleep(0.05)
        self.io.cam_node.destroy_subscription(sub)
        if not got:
            if self.execute:
                raise SystemExit(f"REFUSED: no {pre}/color/camera_info")
            say(f"WARNING: no {pre}/color/camera_info: default intrinsics used")
            self.dist_model[arm] = "none (default fallback)"
            return geo.DEFAULT_K, np.zeros(5), geo.DEFAULT_SIZE, "default_fallback"
        K, D, size = camera_from_info(got[-1])
        self.dist_model[arm] = distortion_model_of(got[-1])
        say(f"  {pre}: {len(D)} distortion coefficients kept (model label '{self.dist_model[arm]}'): {np.round(D, 5).tolist()}")
        return K, D, size, "camera_info"

    # ------------------------------------------------------------------ view solving
    def solve_view(self, arm: str, v: geo.ViewSpec, mount: geo.Mount, K, D, size, q_ref: np.ndarray, max_ik: int = 48):
        """Reachable, collision-free (IK avoid_collisions + state validity) candidate closest in joints to q_ref."""
        io = self.io
        close = bool(v.extra.get("close_up"))
        if close:
            # tape close-up: the ROI must stay in the knife-free zone (never the "full" zone), shortest distance 0.15 m
            dist_m = getattr(self.args, "tape_distance", geo.TAPE_DEFAULT_DISTANCE_M)
            cands = [c for c in geo.generate_candidates(v, K, D, size, dist_m, dist_offsets=geo.TAPE_DIST_OFFSETS, knife_free_only=True,
                                                        min_dist_m=geo.CLOSE_UP_MIN_DIST_M)
                     if c.zone == "knife_free" and c.knife_free]
            if not cands:
                return None, ("tape close-up skipped: no camera pose keeps the whole region in the knife-free zone (left of "
                              f"{geo.KNIFE_FREE_U * 100:.0f} % of the image width, 10 % margin, distance >= {geo.CLOSE_UP_MIN_DIST_M} m)")
        else:
            cands = geo.generate_candidates(v, K, D, size, self.args.distance)
        if not cands:
            return None, "no camera pose puts the whole line in the image with 10 % margin"
        X_inv = geo.inv_T(mount.T_link6_optical)
        sols = []
        n_ik = 0
        for c in cands:
            if n_ik >= max_ik or len(sols) >= 10:
                break
            T6 = c.T_world_cam @ X_inv
            n_ik += 1
            q = io.compute_ik(arm, T6, q_ref)
            if q is None:
                continue
            if abs(q[5] - q_ref[5]) > np.pi - 0.1:
                continue
            if np.max(np.abs(q - q_ref)) > MAX_JOINT_CHANGE_RAD:
                continue
            ok, _ = io.state_valid(arm, q)
            if not ok:
                continue
            c.q, c.T_world_link6 = q, T6
            sols.append((c.zone != "knife_free", not c.knife_free, c.tilt_deg > 15.0, float(np.max(np.abs(q - q_ref))), c))
        if not sols:
            # operator 2026-11-16: wider second pass (more distances and rolls) before giving up; stops at the first 3 feasible poses
            if close:
                cands2 = [c for c in geo.generate_candidates(v, K, D, size, dist_m, dist_offsets=geo.TAPE_DIST_OFFSETS_2ND,
                                                             rolls=(0.0, -12.0, 12.0, -25.0, 25.0), knife_free_only=True,
                                                             min_dist_m=geo.CLOSE_UP_MIN_DIST_M)
                          if c.zone == "knife_free" and c.knife_free]
            else:
                cands2 = geo.generate_candidates(v, K, D, size, self.args.distance, dist_offsets=(-0.08, 0.10, 0.14, 0.20),
                                                 rolls=(0.0, -12.0, 12.0, -25.0, 25.0))
            for c in cands2:
                if n_ik >= max_ik + 96 or len(sols) >= 3:
                    break
                T6 = c.T_world_cam @ X_inv
                n_ik += 1
                q = io.compute_ik(arm, T6, q_ref)
                if q is None or abs(q[5] - q_ref[5]) > np.pi - 0.1 or np.max(np.abs(q - q_ref)) > MAX_JOINT_CHANGE_RAD:
                    continue
                ok, _ = io.state_valid(arm, q)
                if not ok:
                    continue
                c.q, c.T_world_link6 = q, T6
                sols.append((c.zone != "knife_free", not c.knife_free, c.tilt_deg > 15.0, float(np.max(np.abs(q - q_ref))), c))
        if not sols:
            return None, f"none of {n_ik} candidate camera poses was reachable and collision-free"
        if close:   # close-up: poses within TAPE_DIST_BAND_M of the nominal distance first (resolution is the point of the view), then
            # small tilt, then joint change (the closest pose alone gave detour moves near the carton, mock 2026-11-19)
            dn = getattr(self.args, "tape_distance", geo.TAPE_DEFAULT_DISTANCE_M)
            sols.sort(key=lambda s: (s[0], s[1], s[4].dist_m > dn + geo.TAPE_DIST_BAND_M, s[2], s[3]))
        else:
            sols.sort(key=lambda s: (s[0], s[1], s[2], s[3]))
        best = sols[0][4]
        return best, f"{len(sols)} feasible of {n_ik} tried; chosen: tilt {best.tilt_deg:.0f} deg, d {best.dist_m:.2f} m, " \
                     f"roll {best.roll_deg:.0f}, zone {best.zone}, knife_free {best.knife_free}, max joint change {np.degrees(sols[0][3]):.0f} deg"

    def build_move(self, arm: str, waypoints: np.ndarray, q_goal: np.ndarray, q_start: np.ndarray):
        """The trajectory that is SENT, BY CONSTRUCTION: the planned path geometry (`waypoints`, first = q_start) traversed with one
        smooth time scaling, analytic knot derivatives sampled from that composition (the controller's per-segment quintic through
        these knots is close to, but NOT exactly, the composed curve), then checked on the quintic the controller runs (structure, strict caps evaluated densely inside every segment, step <= 0.05 rad, joint6, first/last
        point).  Returns (times, pos, vel, acc, duration); raises PlanError_ on any problem."""
        wp = np.array(waypoints, float)
        wp[0] = q_start
        try:
            t, p, v, a, T = chk.build_smooth_trajectory(wp, self.args.scale)
        except ValueError as e:
            raise PlanError_(str(e))
        prob = chk.check_plan(q_start, q_goal, t, p, v, a, self.args.scale, True, q6_ref=q_start[5])
        if prob:
            raise PlanError_("; ".join(prob))
        return t, p, v, a, T

    def plan_move(self, arm: str, q0: np.ndarray, qg: np.ndarray, label: str) -> dict:
        """Plan a move: MoveIt supplies the path GEOMETRY (its positions; structure validated); the sent trajectory is generated from it
        by construction (`build_move`), and its positions along the exact controller quintic are collision-checked at <= 0.02 rad
        resolution.  Raises PlanError_ on any problem."""
        io = self.io
        times, pos, vel, acc, _ = io.plan(arm, q0, qg, self.args.scale * PLAN_MARGIN, acc_scale=chk.ACC_SCALING * PLAN_MARGIN)
        bad = chk.trajectory_problems(times, pos, vel, acc, 1.0)
        if bad and any(("dimensions" in p or "non-finite" in p or "strictly" in p or "carries no" in p) for p in bad):
            raise PlanError_("; ".join(bad))
        if np.max(np.abs(pos[0] - q0)) > 0.01 or np.max(np.abs(pos[-1] - qg)) > 0.005:
            raise PlanError_("planned path does not start at the current state / end at the goal")
        wp = pos.copy()
        wp[-1] = qg
        st, sp, sv, sa, T = self.build_move(arm, wp, qg, q0)
        okv, nchk, bad_i, ndense = self.collision_check_trajectory(arm, st, sp, sv, sa)      # positions along the polynomials the controller runs
        if not okv:
            raise PlanError_(f"sent trajectory sample {bad_i} of {ndense} (along the controller's quintic) is in collision / invalid")
        jt = io.make_joint_trajectory(arm, st, sp, sv, sa)
        return {"arm": arm, "label": label, "q_start": q0.tolist(), "q_goal": qg.tolist(), "duration_s": float(T),
                "max_change_deg": float(np.degrees(np.max(np.abs(qg - q0)))), "points": int(len(sp)), "checked_samples": nchk,
                "scale": self.args.scale, "times": st, "pos": sp, "vel": sv, "acc": sa, "jt": jt, "waypoints": wp}

    # ------------------------------------------------------------------ guard / execute one move
    def supervision_failure(self, arm: str, q_other0: np.ndarray, ever_seen_coord: bool) -> Optional[str]:
        """Checks that hold for the WHOLE time an arm moves (and while pictures are taken): coordinator policy (fresh <= 1 s on real,
        no latch, idle-like, publisher still there), the other arm not moving, health of BOTH arms' hardware."""
        io = self.io
        other = None if arm is None else ("right" if arm == "left" else "left")
        why = chk.coordinator_run_failure(io.coord, time.monotonic(), self.kind, ever_seen_coord,
                                          io.coord_publishers() if ever_seen_coord else None, self.args.allow_coordinator_stopped)
        if why:
            return why
        s = io.current_all()
        if s is None:
            return "no fresh joint states for both arms"
        import cin_io as cio
        qo = None if other is None else np.array([s[j] for j in cio.joints_of(other)])
        if qo is not None and np.max(np.abs(qo - q_other0)) > chk.OTHER_ARM_TOL_RAD:
            return f"the {other} arm moved ({np.max(np.abs(qo - q_other0)):.3f} rad) while the {arm} arm is supervised"
        if self.hw_required:
            f = io.hw_run_failures(sorted(set(self.owners.get("left", []) + self.owners.get("right", []))))
            if f:
                return "hardware unhealthy: " + "; ".join(f)
        return None

    def guard_factory(self, arm: str, move: dict, q_other0: np.ndarray, ever_seen: Optional[bool] = None):
        times, pos = move["times"], move["pos"]
        seen = (self.io.coord is not None) if ever_seen is None else ever_seen

        def guard(el: float, q_arm: np.ndarray) -> Optional[str]:
            why = self.supervision_failure(arm, q_other0, seen)
            if why:
                return why
            if el > 1.0:
                dev = chk.traj_deviation(times, pos, el, q_arm)
                if dev > MAX_DEVIATION_RAD:
                    return f"arm deviates {dev:.2f} rad from the plan"
            return None
        return guard

    def ask_move(self, arm: str, label: str, move: Optional[dict] = None) -> str:
        """Per-move prompt: only an EMPTY line executes; s = skip, q = quit (raises UserStop), anything else asks again."""
        extra: dict = {"arm": arm, "label": label}
        if move:
            extra.update(duration_s=round(float(move["duration_s"]), 1), max_change_deg=round(float(move["max_change_deg"]), 1))
        prev = os.path.join(self.sdir, "plan", f"preview_{label}.png")
        if os.path.isfile(prev):
            extra["preview"] = prev
        for _ in range(20):
            ans = ask(self.io, "per_move", f"  [{arm}:{label}] Enter (empty line) = move, s = skip this move, q = quit: ", **extra)
            c = chk.classify_move_answer(ans)
            if c in ("go", "skip", "quit"):
                return c
            say(f"  '{ans.strip()}' is not an answer: only an EMPTY line moves, s skips, q quits")
        raise SystemExit("REFUSED: no valid answer at the move prompt")

    def run_move(self, arm: str, label: str, q_goal: np.ndarray, confirm: bool) -> bool:
        """Plan from the ACTUAL state, confirm, run ALL gates once more (one snapshot), rebuild the trajectory from the gated measured
        state, send, supervise, verify.  Returns False when the move was skipped."""
        import cin_io as cio
        io = self.io
        io.check_stop()
        self.other_home_check(arm)
        self.coordinator_check()
        io.wait_standstill(1.0, 0.002, timeout=10.0)
        base = io.wait_joint_states()
        q0 = np.array([base[j] for j in cio.joints_of(arm)])
        if already_at_goal(q0, q_goal):
            say(f"  move {arm}: {label}: SKIPPED - the arm is already at the goal (max joint difference {np.max(np.abs(q0 - q_goal)):.5f} rad)")
            EV.emit("move_skipped", arm=arm, label=label, reason="already_at_goal")
            return True                  # no motion needed: the view is captured from where the arm stands
        move = self.plan_move(arm, q0, q_goal, label)
        say(f"  move {arm}: {label}: {move['max_change_deg']:.0f} deg max joint change, {move['duration_s']:.0f} s at scale {move['scale']:.2f}, "
            f"{move['points']} knots, {move['checked_samples']} positions along the quintic state-valid")
        if confirm and self.ask_move(arm, label, move) == "skip":
            say("  skipped")
            EV.emit("move_skipped", arm=arm, label=label)
            return False
        self.moved_arms.add(arm)
        EV.emit("move_start", arm=arm, label=label)
        ref = {"q_other": None, "ever_seen": False}

        def pre_send():
            snap1 = self.final_gates(arm, q0)               # AFTER the operator's Enter: ONE fresh full-cell snapshot validates everything
            # the first sent point = the CURRENT measured state (<= 0.002 rad from the planned start, checked above): rebuild from it
            t, p, v, a, T = self.build_move(arm, move["waypoints"], q_goal, snap1["q_arm"])
            # the ACTUAL trajectory that will be sent is collision-checked (other arm = the validated snapshot state)
            okv, nchk, bad_i, ndense = self.collision_check_trajectory(arm, t, p, v, a, snap1["state"])
            if not okv:
                raise SystemExit(f"REFUSED: the rebuilt trajectory sample {bad_i} of {ndense} (along its quintics) is in collision / invalid")
            snap2 = self.send_gate(arm, snap1, p[0])         # short final gate right before send_goal; the guard's reference is THIS snapshot
            ref["q_other"], ref["ever_seen"] = snap2["q_other"], snap2["ever_seen"]
            move.update(times=t, pos=p, vel=v, acc=a, duration_s=T, jt=io.make_joint_trajectory(arm, t, p, v, a))
            EV.emit("move_sent", arm=arm, label=label)
            return move["jt"], t, p, snap2["t"]

        def guard(el, q):
            return self.guard_factory(arm, move, ref["q_other"], ref["ever_seen"])(el, q)

        try:
            res = io.execute(arm, move["jt"], move["times"], move["pos"], guard, pre_send)
        except BaseException as e:  # noqa: BLE001
            r = getattr(e, "cin_result", None)
            if isinstance(e, cio.UserStop):
                EV.emit("move_cancelled", arm=arm, label=label, reason=str(e), stop_confirmed=(r or {}).get("stop_confirmed"))
            else:
                EV.emit("move_failed", arm=arm, label=label, error=f"{type(e).__name__}: {e}"[:400])
            if r is not None and r.get("sent") and r.get("stop_confirmed") is not True:
                self.stop_unconfirmed = True
                raise StopUnconfirmed(f"{label}: stop could not be confirmed ({r.get('standstill_detail')}; terminal status "
                                      f"{r.get('terminal_status')}, cancel codes {r.get('cancel_codes')}, problems {r.get('problems')})") from e
            raise
        if res.get("stop_confirmed") is False or (res.get("reason") and res.get("stop_confirmed") is not True):
            EV.emit("move_cancelled", arm=arm, label=label, reason=str(res.get("reason")), stop_confirmed=False)
            self.stop_unconfirmed = True
            raise StopUnconfirmed(f"{label}: {res.get('reason')}: stop not confirmed (terminal status {res.get('terminal_status')}, "
                                  f"standstill {res.get('standstill_detail')}, cancel codes {res.get('cancel_codes')}, problems {res.get('problems')})")
        if res.get("reason"):
            EV.emit("move_cancelled", arm=arm, label=label, reason=str(res.get("reason")), stop_confirmed=True)
            if io.stop_event.is_set():
                raise cio.UserStop(res["reason"])
            raise RuntimeError(f"move cancelled: {res['reason']} - goal ended (terminal status "
                               f"{chk.CANCEL_TERMINAL.get(res['terminal_status'])}), arm standing still ({res.get('standstill_detail')}); "
                               f"NOT going home automatically")
        if res.get("error_code") != 0:
            EV.emit("move_failed", arm=arm, label=label, error=f"result {res.get('error_code')}")
            raise RuntimeError(f"move failed: result {res} - the arm holds where it is; NOT going home automatically")
        io.wait_standstill(1.0, 0.002, timeout=30.0)
        err = float(np.max(np.abs(io.q_arm(arm) - q_goal)))
        if err > 0.02:
            raise RuntimeError(f"arm stopped {err:.3f} rad from the goal ({label}) - aborting, no automatic recovery")
        say(f"  reached {label} (error {err:.4f} rad)")
        EV.emit("move_finished", arm=arm, label=label, error_rad=round(err, 5))
        return True

    # ------------------------------------------------------------------ capture
    def save_capture(self, arm: str, v: geo.ViewSpec, cand_meta: dict, mount: geo.Mount, q_goal: np.ndarray, K, D, size, box_meta: dict) -> dict:
        import cv2
        import cin_io as cio
        io, a = self.io, self.args
        pre = f"/arm_{arm}/wrist_camera"
        fr = self.acquire(arm, pre)
        T_l6, exact = io.lookup(cio.WORLD, cio.link6_of(arm), fr["color_stamp_ns"])
        T_cam = T_l6 @ mount.T_link6_optical
        qs = io.wait_joint_states()
        Kf, Df, sizef = camera_from_info(fr["info"])
        os.makedirs(self.sdir, exist_ok=True)
        base = os.path.join(self.sdir, v.name)
        cv2.imwrite(base + "_color.png", fr["color"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        cv2.imwrite(base + "_depth.png", fr["depth"])
        depth_valid = float(np.mean(fr["depth"] > 0))
        planned = np.array(cand_meta["T_world_cam"])
        predicted = geo.predicted_line_px(T_cam, v, Kf, Df)
        alignment = self.alignment_record(geo.alignment_points(T_cam, v, Kf, Df), fr["depth"], v.name)
        dp = float(np.linalg.norm(T_cam[:3, 3] - planned[:3, 3]) * 1000)
        dr = float(np.degrees(np.arccos(np.clip((np.trace(T_cam[:3, :3].T @ planned[:3, :3]) - 1) / 2, -1, 1))))
        meta = {"schema": "cut_inspection_image/v1", "tool": TOOL_VERSION, "box_id": a.box_id, "stage": a.stage, "view": v.name, "arm": arm,
                "line": v.line, "kind": v.kind, "span_mm": list(v.span_mm), "line_len_mm": v.line_len_mm,
                "captured_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "color_stamp_ns": fr["color_stamp_ns"], "depth_stamp_ns": fr["depth_stamp_ns"], "standstill_ns": fr["t_stand_ns"],
                "frame_after_standstill_ms": (min(fr["color_stamp_ns"], fr["depth_stamp_ns"]) - fr["t_stand_ns"]) / 1e6,
                "frame_id": fr["frame_id"], "color_encoding": fr["color_encoding"], "depth_encoding": fr["depth_encoding"],
                "depth_unit": "mm (16-bit PNG, 0 = no data), aligned to colour (rebel_cameras depth_registration SW)",
                "depth_valid_fraction": round(depth_valid, 4),
                "camera_info": {"K": Kf.tolist(), "D": Df.tolist(), "size_wh": list(sizef), "distortion_model": distortion_model_of(fr["info"])},
                "T_world_camera": T_cam.tolist(), "T_world_link6": T_l6.tolist(), "tf_exact_stamp": exact,
                "T_world_camera_planned": planned.tolist(), "pose_error_vs_plan": {"mm": round(dp, 2), "deg": round(dr, 3)},
                "mount": mount.to_meta(), "mount_nominal": mount.nominal, "camera_context": self.io.camera_plan,
                "joints_both_arms": qs, "goal_joints": q_goal.tolist(), "hardware": self.kind,
                "coordinator": None if io.coord is None else {"state": chk.STATE_NAMES.get(io.coord[0]), "age_s": round(time.monotonic() - io.coord[1], 2)},
                "view_candidate": {k: cand_meta[k] for k in ("tilt_deg", "dist_m", "roll_deg", "flip", "knife_free", "knife_overlap", "zone")},
                "predicted": predicted, "alignment": alignment, "view_spec": v.to_meta(), "box": box_meta}
        atomic_json(base + "_meta.json", meta)
        say(f"  captured {v.name}: colour {fr['color'].shape[1]}x{fr['color'].shape[0]}, depth valid {100 * depth_valid:.0f} %, "
            f"camera pose vs plan {dp:.1f} mm / {dr:.2f} deg")
        files = [os.path.basename(base) + s for s in ("_color.png", "_depth.png", "_meta.json")]
        EV.emit("capture_saved", view=v.name, arm=arm, dir=self.sdir, color=base + "_color.png", files=files,
                pose_error_mm=round(dp, 2), pose_error_deg=round(dr, 3), depth_valid_fraction=round(depth_valid, 4))
        return {"view": v.name, "files": files}

    def alignment_record(self, predicted: dict, depth, name: str) -> dict:
        """Per-view alignment (record only, never a refusal): median |measured - predicted| depth in mm at the predicted line pixels."""
        try:
            al = geo.depth_alignment(predicted["line_px"], predicted["depth_m"], depth)
        except Exception as e:  # noqa: BLE001 - a record must never break a capture
            return {"median_abs_depth_error_mm": None, "valid_samples": 0, "error": f"{type(e).__name__}: {e}"}
        m = al["median_abs_depth_error_mm"]
        if m is not None and m > geo.ALIGNMENT_WARN_MM:
            say(f"WARNING: {name}: measured depth differs from the snapshot line by {m:.0f} mm (median over {al['valid_samples']} samples, "
                f"> {geo.ALIGNMENT_WARN_MM:.0f} mm): the carton may have moved since the snapshot or the hand-eye is off")
        return al

    def acquire(self, arm: Optional[str], pre: str, color="color/image_raw", depth="depth/image_raw", info="color/camera_info") -> dict:
        """Frames after a verified standstill, with motion/health supervision running THROUGH the acquisition: both colour and depth
        stamps must be later than the standstill boundary, and the whole cell must still have stood still from the boundary until
        the frames arrived (otherwise the frames are discarded and the acquisition is retried once).  Returns the grab dict plus
        t_stand_ns."""
        import cin_io as cio
        io = self.io
        last_err = "?"
        for attempt in (1, 2):
            io.wait_standstill(1.0, 0.002, timeout=30.0)
            t_stand_ns, t_stand = io.now_ns(), time.monotonic()
            base = io.wait_joint_states()
            ref_other = None if arm is None else np.array([base[j] for j in cio.joints_of("right" if arm == "left" else "left")])
            seen = io.coord is not None

            def tick():
                moved = io.motion_since(t_stand)
                if moved > 0.003:
                    raise AcquisitionError(f"the cell moved {moved:.4f} rad during the acquisition")
                why = self.supervision_failure(arm, ref_other, seen)      # coordinator + hardware of BOTH arms, also for the scene frame
                if why:
                    raise AcquisitionError(why)

            try:
                fr = io.grab(f"{pre}/{color}", f"{pre}/{depth}", f"{pre}/{info}", t_stand_ns, 10.0, tick=tick)
                if fr is None:
                    raise AcquisitionError(f"no colour+depth pair with BOTH stamps after the standstill from {pre} within 10 s")
                moved = io.motion_since(t_stand)
                if not moved <= 0.003:                     # NaN (no fresh samples after the boundary) also fails
                    raise AcquisitionError(f"standstill since the boundary not verified ({moved:.4f} rad)")
                fr["t_stand_ns"] = t_stand_ns
                return fr
            except AcquisitionError as e:
                last_err = str(e)
                say(f"  acquisition attempt {attempt} discarded: {e}")
        raise RuntimeError(f"acquisition failed twice: {last_err}")

    # ------------------------------------------------------------------ scene gate (carton where the snapshot says, nothing above it)
    def scene_frame(self):
        """(frame, T_world_camera, K, D, size) of one scene-camera frame with both arms at home; raises SceneUnavailable(reason)."""
        import cin_io as cio
        io = self.io
        for arm in geo.ARM_FACE:
            if not chk.arm_is_home(io.q_arm(arm), self.args.home_tol):
                raise SceneUnavailable(f"the {arm} arm is not at home")
        if io.topic_publishers("/camera/color/image_raw") == 0:
            raise SceneUnavailable("/camera/color/image_raw is not published (scene camera)")
        try:
            fr = self.acquire(None, "/camera")
        except RuntimeError as e:
            raise SceneUnavailable(f"no scene frame: {e}")
        Kf, Df, sizef = camera_from_info(fr["info"])
        try:
            T, _ = io.lookup(cio.WORLD, fr["frame_id"] or "camera_color_optical_frame", fr["color_stamp_ns"], timeout=1.0)
        except Exception as e:  # noqa: BLE001
            raise SceneUnavailable(f"no TF world -> scene camera: {e}")
        return fr, T, Kf, Df, sizef

    def scene_gate_eval(self, box: geo.Box, phase: str, frame=None) -> dict:
        """Scene gate on `frame` (or a fresh scene frame): {status: passed|failed|not run, reason, numbers...}.  Emits the `scene_gate` event.
        Raises nothing but the stop / user-stop exceptions of the acquisition."""
        try:
            fr, T, K, D, size = frame if frame is not None else self.scene_frame()
            if phase == "before":                      # evidence of what the cell looked like before the first move
                import cv2
                os.makedirs(self.sdir, exist_ok=True)
                cv2.imwrite(os.path.join(self.sdir, "scene_start_color.png"), fr["color"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                cv2.imwrite(os.path.join(self.sdir, "scene_start_depth.png"), fr["depth"])
            res = geo.carton_scene_check(box, T, K, D, fr["depth"])
        except SceneUnavailable as e:
            res = {"status": "not run", "reason": str(e)}
        res["phase"] = phase
        EV.emit("scene_gate", **res)
        return res

    def scene_gate_before(self, box: geo.Box) -> dict:
        """Before ANY motion (with both arms at home).  failed -> REFUSED; not run -> WARNING, but REFUSED on non-mock hardware with --execute."""
        a = self.args
        if a.no_scene:
            res = {"status": "not run", "reason": "--no-scene", "phase": "before"}
            EV.emit("scene_gate", **res)
        else:
            res = self.scene_gate_eval(box, "before")
        if res["status"] == "failed":
            raise SystemExit("REFUSED: carton moved since the snapshot or something is above it: re-detect / clear the cell "
                             f"({res['reason']}; within +-20 mm {res['frac_within_tol']}, closer than 40 mm {res['frac_closer']}, "
                             f"{res['n_valid']} valid pixels, median deviation {res['median_dev_mm']} mm)")
        if res["status"] == "not run":
            if self.execute and self.kind != "mock":
                raise SystemExit(f"REFUSED: the scene gate (carton still where the snapshot says, nothing above it) cannot run: {res['reason']}. "
                                 "It is required before any motion on real hardware")
            say(f"WARNING: scene gate not run: {res['reason']}")
        else:
            say(f"scene gate passed: {res['frac_within_tol'] * 100:.1f} % of {res['n_valid']} valid pixels within +-20 mm of the snapshot top plane, "
                f"{res['frac_closer'] * 100:.1f} % more than 40 mm closer (median deviation {res['median_dev_mm']} mm)")
        return res

    def capture_scene(self) -> Optional[dict]:
        import cv2
        import cin_io as cio
        io, a = self.io, self.args
        for arm in geo.ARM_FACE:
            if not chk.arm_is_home(io.q_arm(arm), a.home_tol):
                say(f"WARNING: {arm} arm not at home - scene frame skipped")
                return None
        if io.topic_publishers("/camera/color/image_raw") == 0:
            say("WARNING: /camera/color/image_raw not published (scene camera) - scene frame skipped")
            return None
        try:
            fr = self.acquire(None, "/camera")
        except RuntimeError as e:
            say(f"WARNING: scene frame skipped: {e}")
            return None
        os.makedirs(self.sdir, exist_ok=True)
        cv2.imwrite(os.path.join(self.sdir, "scene_color.png"), fr["color"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
        cv2.imwrite(os.path.join(self.sdir, "scene_depth.png"), fr["depth"])
        Kf, Df, sizef = camera_from_info(fr["info"])
        try:
            T, _ = io.lookup(cio.WORLD, fr["frame_id"] or "camera_color_optical_frame", fr["color_stamp_ns"], timeout=1.0)
            Tl = T.tolist()
        except Exception:  # noqa: BLE001
            Tl = None
        self.last_scene = None if Tl is None else (fr, np.array(Tl), Kf, Df, sizef)       # for the scene gate on the final frame
        atomic_json(os.path.join(self.sdir, "scene_meta.json"), {
            "stage": a.stage, "box_id": a.box_id, "color_stamp_ns": fr["color_stamp_ns"], "depth_stamp_ns": fr["depth_stamp_ns"],
            "frame_id": fr["frame_id"], "camera_info": {"K": Kf.tolist(), "D": Df.tolist(), "size_wh": list(sizef), "distortion_model": distortion_model_of(fr["info"])},
            "camera_context": io.camera_plan, "T_world_camera": Tl, "depth_valid_fraction": round(float(np.mean(fr["depth"] > 0)), 4), "arms_home": True})
        say(f"  scene frame saved ({fr['color'].shape[1]}x{fr['color'].shape[0]}, both arms at home)")
        EV.emit("capture_saved", view="scene", dir=self.sdir, color=os.path.join(self.sdir, "scene_color.png"),
                files=["scene_color.png", "scene_depth.png", "scene_meta.json"])
        return {"view": "scene"}


class PlanError_(Exception):
    pass


class _Abort:
    """First abnormal end of one arm's goal in a both-arms step: the other arm's guard sees it (<= 50 ms) and cancels its goal."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reason = ""

    def trip(self, reason: str) -> None:
        with self._lock:
            if not self.reason:
                self.reason = reason


class AcquisitionError(Exception):
    pass


class SceneUnavailable(Exception):
    """The scene gate could not get a scene frame / pose (reason in the message)."""


class StopUnconfirmed(Exception):
    """A goal was (possibly) sent and its end / the arm's standstill could not be established."""


def confirm_move(io, kind: str, view_names: List[str], parallel: bool = False, approve_all: bool = False, message: str = "") -> None:
    """Real hardware: the operator must type MOVE (exactly) once before the first motion.  Mock: nothing to confirm.
    `message` (observer.py) replaces the default one-line description of what will move."""
    if kind == "mock":
        return
    if message:
        say("\n*** REAL HARDWARE: " + message + " ***")
    elif parallel:
        say("\n*** REAL HARDWARE: BOTH ARMS WILL MOVE AT THE SAME TIME to " + ", ".join(view_names) + ", then both return home together. ***")
    else:
        say("\n*** REAL HARDWARE: the arms WILL MOVE, one at a time (left first), through " + ", ".join(view_names) + ", each time returning home. ***")
    say("    Box must stand where the snapshot says; E-stop in hand; knife/blade guards as for a normal cut run.")
    if approve_all:
        say("    APPROVE ALL: this one MOVE approves EVERY move of this run (no further prompts). STOP / E-stop to interrupt.")
    if ask(io, "move_confirm_once", "Type MOVE to continue: ", views=list(view_names)).strip() != "MOVE":
        raise SystemExit("not confirmed")


def main(argv=None) -> int:
    """Parses the arguments, installs the optional event stream and runs `_main`; the `final` event carries the exit code."""
    global EV
    args = build_parser().parse_args(argv)
    if args.events:
        try:
            EV = cin_events.EventLog(args.events)
        except OSError as e:
            raise SystemExit(f"REFUSED: cannot open the --events file {args.events}: {e}")
    try:
        rc = _main(args)
    except SystemExit as e:                       # raised before the run's own handler (argument / snapshot refusals)
        code = e.code
        if isinstance(code, str):
            EV.emit("refusal", message=code)
        EV.emit("final", exit_code=1 if isinstance(code, str) else (code or 0))
        EV.close()
        raise
    EV.emit("final", exit_code=rc)
    EV.close()
    return rc


def _main(args) -> int:
    chk.check_scale(args.scale)
    bad = chk.validate_args(args)
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    if not os.environ.get("ROS_DOMAIN_ID", "").isdigit():
        raise SystemExit("ROS_DOMAIN_ID must be set explicitly (the real cell runs on its own domain; mock tests on an unused one). Refusing.")
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    if not arms or any(x not in ("left", "right") for x in arms):
        raise SystemExit("--arms must be left, right or left,right")
    if args.parallel:
        bad = chk.validate_parallel_args(arms, args.views)
        if bad:
            raise SystemExit("REFUSED: " + "; ".join(bad))
    ok, msg = chk.check_out_root(args.out, args.allow_unmounted)
    if not ok:
        raise SystemExit("REFUSED: " + msg)
    say(msg)
    if args.fixed_joints:                       # fixed-pose mode: arguments checked before any ROS use
        try:
            args.fixed_goals = fixed.load_goals(args.fixed_joints)
            fixed.check_run_id(args.run_id)
        except fixed.FixedJointsError as e:
            raise SystemExit(f"REFUSED: {e}")
        bad = [m for c, m in ((args.stage != "after", "--fixed-joints needs --stage after"), (sorted(arms) != ["left", "right"], "--fixed-joints needs --arms left,right"),
                              (args.parallel, "--fixed-joints replaces --parallel"), (args.views != "all", "--fixed-joints does not take --views")) if c]
        if bad:
            raise SystemExit("REFUSED: " + "; ".join(bad))
    try:
        box = geo.load_snapshot(args.snapshot)
    except geo.GeometryError as e:
        raise SystemExit(f"REFUSED: {e}")
    if box.frame_id not in ("base_link", "world"):
        raise SystemExit(f"REFUSED: snapshot frame_id {box.frame_id!r} is not the dual world / left base_link")
    mounts: dict = {}
    if not args.fixed_joints:                   # the hand-eye mounts are for the snapshot-derived view planning only
        try:
            left_mount = geo.load_mount(args.left_calib, False)
            right_mount = (geo.load_mount(args.right_calib, False) if args.right_calib else
                           geo.load_mount(args.left_calib, True, "NOMINAL: no hand-eye exists for the right camera; the left calibration is used "
                                                               "(same holder, as side_cut_vision seeds it)"))
        except geo.GeometryError as e:
            raise SystemExit(f"REFUSED: {e}")
        mounts = {"left": left_mount, "right": right_mount}
        say(f"mounts: left {left_mount.status} ({left_mount.path}); right {right_mount.status}")

    import cin_io as cio
    run = Run(args)
    try:
        chk.plan_camera_context(args.camera_domain, int(os.environ["ROS_DOMAIN_ID"]), args.camera_localhost_only)
    except ValueError as e:
        raise SystemExit(f"REFUSED: {e}")
    io = cio.IO(args.camera_domain, args.camera_localhost_only)
    run.io = io
    say("cameras: ROS domain %d%s" % (io.camera_plan["camera_domain"], " (second rclpy context, ROS_LOCALHOST_ONLY %s)" % io.camera_plan["camera_localhost_only"] if io.camera_plan["separate_context"] else " (same context as the arms)"))
    EV.emit("stage_start", stage=args.stage, box_id=args.box_id, execute=bool(args.execute), real=bool(args.real), arms=arms,
            views=args.views, scale=args.scale, session_dir=run.session_dir, stage_dir=run.sdir, pid=os.getpid(),
            snapshot=args.snapshot, run_id=args.run_id, recording_dir=args.recording_dir, parallel=bool(args.parallel))
    return guarded(run, io, args, lambda: _run(run, io, box, arms, mounts))


def guarded(run: Run, io, args, body) -> int:
    """Signal handlers + `body()` + the exit-code mapping + the clean-up of a run (collision objects only after a confirmed / acknowledged
    stop, final arm state, io.shutdown).  Shared with observer.py; behaviour of capture.py unchanged (moved verbatim from `_main`)."""
    import cin_io as cio
    signal.signal(signal.SIGINT, lambda s, f: io.request_stop("SIGINT"))
    signal.signal(signal.SIGTERM, lambda s, f: io.request_stop("SIGTERM"))
    rc = 1
    try:
        rc = body()
    except cio.UserStop as e:
        say(f"STOPPED: {e} - any goal was ended (confirmed) and the arm stands still; no automatic recovery move")
        rc = 130
    except StopUnconfirmed as e:
        run.stop_unconfirmed = True
        say_stop_unconfirmed(str(e))
        rc = 4
    except SystemExit as e:
        say(str(e))
        EV.emit("refusal", message=str(e))
        rc = 2
    except (cio.PlanError, PlanError_) as e:
        say(f"PLAN ERROR: {e}")
        rc = 3
    except Exception as e:  # noqa: BLE001
        say(f"ERROR: {type(e).__name__}: {e}")
        rc = 1
    finally:
        io.cleaning = True                   # stop requests keep cancelling the active goal (request_stop), they just no longer raise
        if run.stop_unconfirmed:
            rc = 4
            ack = ""
            say("*** collision objects are NOT removed while the stop is unconfirmed. Watch the arm / keep the e-stop in reach. ***")
            try:
                ack = ask(io, "ack_unconfirmed", f"Type ACK to remove the collision objects {io.prefix}* anyway (anything else keeps them): ",
                          quit_on_q=False)
            except Exception:  # noqa: BLE001 - stdin closed / stop: keep them
                ack = ""
            EV.emit("ack_result", removed=ack.strip() == "ACK")
            if ack.strip() != "ACK":
                say(f"collision objects {io.prefix}* LEFT IN THE PLANNING SCENE (remove them yourself once the arm is safe)")
                io.shutdown()
                return rc
        try:
            left = io.remove_cin_objects()
            say("planning scene cleanup: " + (f"all {io.prefix}* objects removed" if not left else f"FAILED - remove {left} manually"))
        except Exception as e:  # noqa: BLE001
            say(f"planning scene cleanup error: {e} - check `{io.prefix}*` objects in the planning scene")
        if run.moved_arms:
            for arm in run.moved_arms:
                try:
                    q = io.q_arm(arm)
                    say(f"final state {arm}: {'HOME' if chk.arm_is_home(q, args.home_tol) else 'NOT home: ' + str(np.round(q, 3).tolist())}")
                except Exception:  # noqa: BLE001
                    pass
        io.shutdown()
    return rc


def say_stop_unconfirmed(detail: str) -> None:
    EV.emit("stop_unconfirmed", detail=detail)
    say("\n" + "!" * 78)
    say("!!! STOP UNCONFIRMED - USE THE E-STOP !!!")
    say("!!! A trajectory goal may still be running or the arm may still be moving; this tool could not establish otherwise.")
    say(f"!!! {detail}")
    say("!" * 78)


def plan_arm_legs(run, arm: str, q0, seq, goals_q: dict, close_names, planned: dict, plan_moves: list, allow_via: bool = True) -> List[tuple]:
    """Plans every move of one arm (full feasibility before any motion) and returns the legs [(label, q_goal, view_name | None)] that the
    execution loop runs.  Every leg goes through `run.plan_move` unchanged.  When a direct move fails with a PlanError and the start OR the
    target is a tape close-up (`close_names`), it is retried as two legs through this arm's full face view: q0 -> `<arm>_face` (label
    "via <arm>_face", never captures), then `<arm>_face` -> target.  Both must plan, else REFUSED naming both attempts."""
    import cin_io as cio
    errs = (cio.PlanError, PlanError_)
    face = f"{arm}_face"
    legs: List[tuple] = []
    prev_view = None

    def plan_leg(label, qa, qb, key=None):
        if already_at_goal(qa, qb):
            say(f"  plan {arm} -> {label}: SKIPPED - already at the goal (max joint difference {np.max(np.abs(np.asarray(qa) - np.asarray(qb))):.5f} rad)")
            return
        mv = run.plan_move(arm, qa, qb, label)
        say(f"  plan {arm} -> {label}: {mv['max_change_deg']:.0f} deg, {mv['duration_s']:.0f} s, {mv['points']} pts, "
            f"{mv['checked_samples']} samples valid, joint6 travel {np.sum(np.abs(np.diff(mv['pos'][:, 5]))):.2f} rad")
        plan_moves.append({k: v for k, v in mv.items() if k not in ("times", "pos", "vel", "acc", "jt")})
        planned[(arm, key or label)] = mv

    for name, qg in seq:
        view = None if name == "home" else name
        try:
            plan_leg(name, q0, qg)
        except errs as e1:
            close = (name in close_names) or (prev_view in close_names)
            if not (allow_via and close and face in goals_q and face != name and face != prev_view):
                raise SystemExit(f"REFUSED: cannot plan {arm} -> {name}: {e1}")
            qf = np.asarray(goals_q[face], float)
            say(f"  plan {arm} -> {name}: direct move refused ({e1}); retrying through {face}")
            try:
                plan_leg(f"via {face}", q0, qf)
                plan_leg(name, qf, qg)
            except errs as e2:
                raise SystemExit(f"REFUSED: cannot plan {arm} -> {name}: direct: {e1}; via {face}: {e2}")
            legs.append((f"via {face}", qf, None))
        legs.append((name, qg, view))
        prev_view = view
        q0 = qg
    return legs


def execute_arm_legs(run, arm: str, legs: List[tuple], confirm_each: bool, capture_view) -> None:
    """Runs the legs of `plan_arm_legs`: run_move for every leg, `capture_view(view_name)` only after a view leg that was run.  A "via" leg never
    captures; when the operator skips it, the following view leg is skipped too."""
    skip_view = False
    for label, q_leg, vname in legs:
        if vname is None and label.startswith("via "):
            if not run.run_move(arm, label, np.asarray(q_leg), confirm_each):
                skip_view = True
                say(f"  {label} was skipped: the following view leg is skipped too (no direct close-up swing)")
            continue
        if vname is None:                                          # home
            run.run_move(arm, "home", np.zeros(6), confirm_each)
            continue
        if skip_view:
            skip_view = False
            say(f"  {vname}: skipped because its via leg was skipped")
            EV.emit("move_skipped", arm=arm, label=vname, reason="via_leg_skipped")
            continue
        if run.run_move(arm, vname, np.asarray(q_leg), confirm_each):
            capture_view(vname)


def _run_fixed(run: Run, io, box: geo.Box, arms: List[str]) -> int:
    """--fixed-joints: both arms to the taught single-arm joint poses (one combined step), wrist photo of each arm after a verified standstill,
    both home, one scene frame; files in the single-arm layout.  Same gates as every other move of this tool (preflight, coordinator
    interlock, scene gate, carton collision box, state validity, combined check, typed MOVE / --approve-all, guarded execution).  When the
    COMBINED check refuses at plan time (nothing has moved) the two arms are planned and run one at a time through the existing
    single-arm path (plan_arm_legs / execute_arm_legs) - each of those moves has all its own checks."""
    import cin_io as cio
    a = run.args
    goals: Dict[str, np.ndarray] = {arm: np.asarray(a.fixed_goals[arm], float) for arm in arms}
    label = "fixed_view"
    say(f"fixed-joint mode (run {a.run_id}): " + "; ".join(f"{arm}: {np.round(goals[arm], 3).tolist()} rad" for arm in arms))
    run.preflight(arms)
    io.wait_joint_states()
    run.coordinator_check()
    gate_before = run.scene_gate_before(box)
    prim = geo.box_primitive(box, padding_m=a.box_padding)
    foreign = io.foreign_cin_objects()
    if foreign:
        say(f"WARNING: cin_* objects of ANOTHER session are in the planning scene and are not touched: {foreign} (remove them if stale)")
    io.add_box(io.prefix + BOX_OBJECT, prim)
    say(f"{io.prefix}carton added: size {np.round(prim['size'], 3).tolist()} m ({prim['height_source']} height)")
    pdir = os.path.join(run.sdir, "plan")
    os.makedirs(pdir, exist_ok=True)
    # ---- plan everything before any motion
    base_now = io.wait_joint_states()
    q_now = {arm: np.array([base_now[j] for j in cio.joints_of(arm)]) for arm in arms}
    for arm in arms:
        if not chk.arm_is_home(q_now[arm], a.home_tol):
            msg = (f"the {arm} arm is not at home (joints {np.round(q_now[arm], 3).tolist()} rad, tolerance {a.home_tol}): "
                   "move both arms home first")
            if run.execute or run.kind == "real":
                raise SystemExit("REFUSED: " + msg)
            say(f"WARNING: {msg} (plan-only: continuing, an execute would be refused)")
    ok_pair, contacts = io.state_valid_pair(goals["left"], goals["right"], base_now)
    if not ok_pair:
        say(f"WARNING: the COMBINED fixed pose (both arms at their photo poses) is not state-valid ({contacts[:3]}); trying one arm at a time")
    planned: Dict[Tuple[str, str], dict] = {}
    plan_moves: List[dict] = []
    arm_legs: Dict[str, List[tuple]] = {}
    together = ok_pair
    why_seq = "" if ok_pair else "combined pose not state-valid"
    if together:
        try:
            mv = {arm: run.plan_move(arm, q_now[arm], goals[arm], label) for arm in arms}
            _, dur_v, n_v = run.pair_check(label, mv, base_now)
            mh = {arm: run.plan_move(arm, goals[arm], np.zeros(6), "home") for arm in arms}
            _, dur_h, n_h = run.pair_check("home", mh, base_now)
            say(f"  plan both arms {label}: {dur_v:.0f} s together, {n_v} combined positions valid; home: {dur_h:.0f} s, {n_h} combined positions valid")
            for arm in arms:
                plan_moves += [{k: v for k, v in m.items() if k not in ("times", "pos", "vel", "acc", "jt")} for m in (mv[arm], mh[arm])]
        except SystemExit as e:                        # the COMBINED check refused: nothing has moved
            if "both-arms step" not in str(e):
                raise
            together, why_seq = False, str(e)
        except (cio.PlanError, PlanError_) as e:
            together, why_seq = False, f"planning both arms together failed: {e}"
    if not together:
        say(f"!!! both arms together NOT possible ({why_seq}); falling back to ONE ARM AT A TIME (the existing single-arm path, all its checks)")
        plan_moves = []
        for arm in arms:
            run.other_home_check(arm)
            arm_legs[arm] = plan_arm_legs(run, arm, q_now[arm], [(f"{label}_{arm}", goals[arm]), ("home", np.zeros(6))],
                                          {f"{label}_{arm}": goals[arm]}, set(), planned, plan_moves, allow_via=False)
    atomic_json(os.path.join(pdir, "plan.json"), {"stage": a.stage, "mode": "execute" if run.execute else "plan-only", "hardware": run.kind,
                                                  "fixed_joints": fixed.goal_dict(goals), "fixed_files": fixed.parse_spec(a.fixed_joints),
                                                  "together": together, "sequential_reason": why_seq, "scale": a.scale, "moves": plan_moves})
    EV.emit("plan_done", mode="execute" if run.execute else "plan-only", kind=run.kind, views_ok=[f"{label}_{arm}" for arm in arms], skipped={}, plan_dir=pdir)
    if not run.execute:
        say(f"PLAN ONLY - nothing moved. Plan: {pdir}/plan.json. Re-run with --execute{'' if run.kind != 'real' else ' --real'} to capture.")
        return 0
    # ---- execute
    confirm_each = (a.confirm_each or run.kind != "mock") and not a.approve_all
    confirm_move(io, run.kind, [f"{label}_{arm}" for arm in arms], parallel=together, approve_all=bool(a.approve_all))
    for arm in arms:                                    # a fresh pair per arm must exist before the first motion
        pre = f"/arm_{arm}/wrist_camera"
        if io.grab(f"{pre}/color/image_raw", f"{pre}/depth/image_raw", f"{pre}/color/camera_info", 0, 8.0) is None:
            raise SystemExit(f"REFUSED: no colour+depth pair from {pre} (wrist cameras off? launch rebel_cameras with wrist:=true right_wrist:=true)")
    root = a.inspect_root or a.out
    stamp = time.strftime("%H%M%S")
    out_dirs: Dict[str, str] = {}
    shutil.copy2(a.snapshot, os.path.join(run.sdir, "snapshot.json"))
    extra = {"stage": a.stage, "box_id": a.box_id, "hardware": run.kind, "scale": a.scale, "together": together,
             "snapshot_id": box.snapshot_id, "fixed_pose_file": fixed.parse_spec(a.fixed_joints)}

    def take_photo(arm: str) -> None:
        fr = run.acquire(arm, f"/arm_{arm}/wrist_camera")                       # verified standstill + supervision through the acquisition
        qs = io.wait_joint_states()
        out_dirs[arm] = fixed.write_wrist(root, arm, a.run_id, stamp, fr, qs, goals[arm], {**extra, "extra_pose_error_rad":
                                          float(np.max(np.abs(io.q_arm(arm) - goals[arm])))}, a.snapshot)
        say(f"  captured {arm} wrist photo -> {out_dirs[arm]}")
        EV.emit("capture_saved", view=f"{label}_{arm}", arm=arm, dir=out_dirs[arm], color=os.path.join(out_dirs[arm], "wrist_color.png"),
                files=["wrist_color.png", "wrist_depth.png", "wrist_depth.npy", "wrist_info.json", "capture.json"])

    if together:
        say(f"\n=== both arms together: fixed photo poses ===")
        if run.run_parallel_step(label, goals, confirm_each, require_home=True):
            for arm in arms:
                take_photo(arm)
            if not run.run_parallel_step("home", {arm: np.zeros(6) for arm in arms}, confirm_each, require_home=False):
                say("WARNING: the home step was skipped: the arms are NOT home (both stay where they are); the run ends here")
        else:
            say("the fixed-pose step was skipped (nothing moved, nothing captured)")
    else:
        for arm in arms:
            say(f"\n=== arm_{arm} alone: fixed photo pose ===")
            execute_arm_legs(run, arm, arm_legs[arm], confirm_each, lambda vn, arm=arm: take_photo(arm))
    # ---- scene frame (both arms at home) into both folders
    scene, why = None, ""
    if a.no_scene:
        why = "--no-scene"
    else:
        try:
            scene = run.scene_frame()[0]
        except SceneUnavailable as e:
            why = str(e)
            say(f"WARNING: scene frame skipped: {why}")
    for arm, d in out_dirs.items():
        fixed.add_scene(d, scene, why)
    atomic_json(os.path.join(run.sdir, "fixed_capture.json"), {"run_id": a.run_id, "stamp": stamp, "dirs": out_dirs, "scene": scene is not None,
                                                               "scene_reason": why, "together": together, "scene_gate_before": gate_before["status"]})
    say(f"\nfixed-joint capture {a.run_id}: {len(out_dirs)}/2 wrist photos, scene {'yes' if scene is not None else 'no'}; folders: {sorted(out_dirs.values())}")
    EV.emit("session_saved", session_dir=run.session_dir, stage=a.stage, captures=sorted(out_dirs))
    if len(out_dirs) != len(arms):
        say("WARNING: not every arm was photographed (a step was skipped)")
        return 1
    return 0


def _run(run: Run, io, box: geo.Box, arms: List[str], mounts: dict) -> int:
    a = run.args
    if getattr(a, "fixed_joints", ""):
        return _run_fixed(run, io, box, arms)
    # ---- stage 'after' needs a 'before': refused before anything else (plan-only only warns)
    before_missing = False
    if a.stage == "after" and not chk.before_views_captured(chk.load_session(os.path.join(run.session_dir, "session.json"))):
        why = f"no 'before' views are recorded in {os.path.join(run.session_dir, 'session.json')} (stage after needs the uncut 'before' photos)"
        if not run.execute:
            say(f"WARNING: {why} (plan-only: continuing; --execute would be refused without --allow-no-before)")
        elif a.allow_no_before:
            before_missing = True
            say(f"WARNING: {why}; continuing because --allow-no-before was given (recorded as before_missing)")
        else:
            raise SystemExit(f"REFUSED: {why}. Capture --stage before first, or pass --allow-no-before")
    run.preflight(arms)
    io.wait_joint_states()
    run.coordinator_check()
    # ---- link to the cut recording (read-only) when no run id / recording dir was given
    recording_link = None
    if a.stage == "after" and not a.run_id and not a.recording_dir:
        recording_link = chk.find_recording(a.recordings_root, box.snapshot_id)
        n = recording_link["matches"]
        say("recording link by snapshot_id: " + (f"{recording_link['run_dir']}" if n == 1 else
                                                 f"{n} recordings match {box.snapshot_id!r} ({recording_link.get('note') or recording_link['folders']}); not linked"))
    # ---- scene gate: carton where the snapshot says and nothing above it, BEFORE any motion
    gate_before = run.scene_gate_before(box)
    # ---- views
    cam: Dict[str, tuple] = {}
    all_views: List[Tuple[str, geo.ViewSpec]] = []
    for arm in arms:
        K, D, size, src = run.camera_params(arm)
        cam[arm] = (K, D, size, src)
        for v in geo.plan_views(box, arm, K, D, size, a.distance, a.roi_depth):
            all_views.append((arm, v))
    chosen, unknown = select_views([v for _, v in all_views], a.views)
    if unknown:
        raise SystemExit(f"unknown view(s) {unknown}; available: {[v.name for _, v in all_views]}")
    arm_of = {v.name: arm for arm, v in all_views}
    if a.parallel:
        bad = chk.validate_parallel_views([v.name for v in chosen])
        bad += [f"view {v.name} belongs to the {arm_of[v.name]} arm" for v in chosen if not v.name.startswith(arm_of[v.name] + "_")]
        if bad:
            raise SystemExit("REFUSED: " + "; ".join(bad))
    say(f"views: {[v.name for v in chosen]}  (distance {a.distance} m, scale {a.scale})")
    # ---- collision scene
    pad = chk.effective_box_padding(a.box_padding, [v.extra for v in chosen])
    if pad != a.box_padding:
        say(f"tape close-up view(s) selected: cin_carton collision padding {pad * 1000:.0f} mm (max(--box-padding {a.box_padding * 1000:.0f} mm, 25 mm))")
    prim = geo.box_primitive(box, padding_m=pad)
    foreign = io.foreign_cin_objects()
    if foreign:
        say(f"WARNING: cin_* objects of ANOTHER session are in the planning scene and are not touched: {foreign} (remove them if stale)")
    io.add_box(io.prefix + BOX_OBJECT, prim)
    say(f"{io.prefix}carton added: size {np.round(prim['size'], 3).tolist()} m ({prim['height_source']} height)")
    # ---- pairing
    goals_path = os.path.join(run.session_dir, "goals.json")
    reuse, note = (None, "stage 'before': goals computed")
    if a.stage == "after":
        reuse, note = chk.pair_goals(chk.load_goals(goals_path), corners_dict(box))
    # Operator 2026-11-16 (speed): boxes stand on the same fixture, so the LAST box's joint goals (<out>/last_goals.json) are reused
    # when every top corner moved < LAST_GOALS_TOL_M.  Each reused goal is re-checked below (state valid AND the line in view),
    # else that view is solved again as before.
    last_path = os.path.join(a.out, "last_goals.json")
    cross_box = False
    if reuse is None:
        r2, n2 = chk.pair_goals(chk.load_goals(last_path), corners_dict(box), tol_m=LAST_GOALS_TOL_M)
        if r2 is not None:
            reuse, cross_box = r2, True
            note = f"last box's goals ({r2.get('box_id')}) reused: " + n2.split(": ", 1)[0]
        else:
            note += f" (last box: {n2.split(':', 1)[0]})"
    say("pairing: " + note)
    # ---- solve goals per arm (sequential, closest in joints)
    pdir = os.path.join(run.sdir, "plan")
    os.makedirs(pdir, exist_ok=True)
    goals: Dict[str, dict] = {}
    skipped: Dict[str, str] = {}
    plan_moves: List[dict] = []
    planned: Dict[Tuple[str, str], dict] = {}
    arm_legs: Dict[str, List[tuple]] = {}
    for arm in arms:
        run.other_home_check(arm)
        K, D, size, src = cam[arm]
        q_prev = io.q_arm(arm)
        for v in [x for x in chosen if arm_of[x.name] == arm]:
            if reuse and v.name in (reuse.get("views") or {}):
                g = reuse["views"][v.name]
                q = np.array(g["q"], float)
                ok, c = io.state_valid(arm, q)
                if not ok:
                    say(f"  {v.name}: reused goal is NOT valid now ({c[:2]}): recomputing")
                    reuse["views"].pop(v.name)
                elif cross_box and not geo.in_view(np.array(g["T_world_cam"], float), v.roi, K, D, size) and not (
                        v.kind == "face" and any(geo.in_view(np.array(g["T_world_cam"], float), pv.roi, K, D, size)
                                                 for pv in geo.partial_face_views(v))):
                    say(f"  {v.name}: last box's goal does not see the line on this box: recomputing")
                    reuse["views"].pop(v.name)
                else:
                    if cross_box and v.kind == "face" and not geo.in_view(np.array(g["T_world_cam"], float), v.roi, K, D, size):
                        pv = next(pv for pv in geo.partial_face_views(v) if geo.in_view(np.array(g["T_world_cam"], float), pv.roi, K, D, size))
                        chosen[:] = [pv if x.name == v.name else x for x in chosen]
                        say(f"  {v.name}: last box's goal sees PART of the line ({pv.span_mm[0]:.0f}-{pv.span_mm[1]:.0f} mm): reused")
                        v = pv
                    T_cam = np.array(g["T_world_cam"], float)
                    ok_v = geo.in_view(T_cam, v.roi, K, D, size)
                    cm = {"T_world_cam": T_cam.tolist(), **{k: g["candidate"][k] for k in ("tilt_deg", "dist_m", "roll_deg", "flip", "knife_free", "knife_overlap", "zone")}}
                    goals[v.name] = {"arm": arm, "q": q, "cand": cm, "reused": True, "line_in_view_with_current_box": ok_v}
                    say(f"  {v.name}: reused 'before' goal (line in view with current box: {ok_v})")
                    q_prev = q
                    continue
            c, note2 = run.solve_view(arm, v, mounts[arm], K, D, size, q_prev)
            if c is None and v.kind == "face":
                # operator 2026-11-16: closer view of PART of the line (largest stretch first) instead of no photo at all
                for pv in geo.partial_face_views(v):
                    c2, n3 = run.solve_view(arm, pv, mounts[arm], K, D, size, q_prev, max_ik=12)
                    if c2 is not None:
                        chosen[:] = [pv if x.name == v.name else x for x in chosen]
                        c, note2, v = c2, f"PARTIAL view {pv.span_mm[0]:.0f}-{pv.span_mm[1]:.0f} of {pv.line_len_mm:.0f} mm: {n3}", pv
                        break
            if c is None:
                skipped[v.name] = note2
                say(f"  {v.name}: SKIPPED - {note2}")
                continue
            say(f"  {v.name}: {note2}")
            cm = {"T_world_cam": c.T_world_cam.tolist(), "tilt_deg": c.tilt_deg, "dist_m": c.dist_m, "roll_deg": c.roll_deg, "flip": c.flip,
                  "knife_free": bool(c.knife_free), "knife_overlap": c.knife_overlap, "zone": c.zone}
            goals[v.name] = {"arm": arm, "q": c.q, "cand": cm, "reused": False}
            q_prev = c.q
        # precompute every move of this arm (and home) from the previous goal: full feasibility before any motion
        q0 = io.q_arm(arm)
        seq = [(n, goals[n]["q"]) for n in [x.name for x in chosen if arm_of[x.name] == arm and x.name in goals]] + [("home", np.zeros(6))]
        close_names = {x.name for x in chosen if x.extra.get("close_up")}
        arm_legs[arm] = plan_arm_legs(run, arm, q0, seq, {n: goals[n]["q"] for n in goals}, close_names, planned, plan_moves, allow_via=not a.parallel)
        for n in [x.name for x in chosen if arm_of[x.name] == arm and x.name in goals]:
            v = next(x for x in chosen if x.name == n)
            write_preview(os.path.join(pdir, f"preview_{n}.png"), v, np.array(goals[n]["cand"]["T_world_cam"]), K, D, size)
    parallel_names: Dict[str, str] = {}
    if a.parallel and any(v.name not in goals for v in chosen):
        # operator 2026-11-16: no refusal - the reachable view(s) are taken one arm at a time (the missing view is reported as skipped)
        miss = [v.name for v in chosen if v.name not in goals]
        if not any(v.name in goals for v in chosen):
            raise SystemExit(f"REFUSED: no view can be taken ({'; '.join(f'{n}: {skipped.get(n, chr(63))}' for n in miss)})")
        say(f"!!! both arms together NOT possible: {miss} cannot be taken ({'; '.join(skipped.get(n, '?') for n in miss)}); "
            "falling back to ONE ARM AT A TIME for the other view")
        a.parallel = False
    if a.parallel:
        # both-arms mode: each arm needs a goal for its view, and the time-aligned pair of trajectories must pass the COMBINED check, at plan time too
        parallel_names = {arm_of[v.name]: v.name for v in chosen}
        base_now = io.wait_joint_states()
        for step, nm in (("views", {arm: parallel_names[arm] for arm in arms}), ("home", {arm: "home" for arm in arms})):
            if any((arm, nm[arm]) not in planned for arm in arms):
                raise SystemExit(f"REFUSED: --parallel: step {step}: an arm is already at its goal (nothing planned); run without --parallel")
            _, dur_p, n_p = run.pair_check(step, {arm: planned[(arm, nm[arm])] for arm in arms}, base_now)
            say(f"  plan both arms {step}: {dur_p:.0f} s together, {n_p} combined positions (both arms at the same instants) valid")
    run._parallel_view_names = parallel_names
    box_meta = {"snapshot_id": box.snapshot_id, "corners": corners_dict(box), "normal": box.normal.tolist(),
                "seam_start": box.pts["seam_start"].tolist(), "seam_end": box.pts["seam_end"].tolist(),
                "collision_box": prim, "frame": "world (= left arm base_link)"}
    atomic_json(os.path.join(pdir, "plan.json"), {"stage": a.stage, "mode": "execute" if run.execute else "plan-only", "hardware": run.kind,
                                                  "scale": a.scale, "parallel": bool(a.parallel), "views": {n: {"arm": g["arm"], "q": g["q"], "reused": g["reused"], **g["cand"]} for n, g in goals.items()},
                                                  "skipped": skipped, "moves": plan_moves, "pairing": note, "camera": {k: {"src": c[3], "size": list(c[2]), "K": np.asarray(c[0]).tolist(), "D": np.asarray(c[1]).tolist(), "distortion_model": run.dist_model.get(k, "")} for k, c in cam.items()}})
    goals_doc = {"schema": "cut_inspection_goals/v1", "box_id": a.box_id, "stage": a.stage, "snapshot_id": box.snapshot_id, "corners": corners_dict(box),
                 "executed": False, "created": datetime.datetime.now().isoformat(timespec="seconds"),
                 "views": {n: {"arm": g["arm"], "q": np.asarray(g["q"]).tolist(), "T_world_cam": g["cand"]["T_world_cam"], "candidate": g["cand"]} for n, g in goals.items()}}
    if run.execute and goals:
        try:                                         # for the next box (merged per view: a view not planned now keeps its old goal)
            last = chk.load_goals(last_path) or {}
            merged = {**goals_doc, "views": {**(last.get("views") or {}), **goals_doc["views"]}}
            if last.get("corners") and set(last.get("views") or {}) - set(goals_doc["views"]):
                merged["corners"] = goals_doc["corners"]
            atomic_json(last_path, merged)
        except Exception as e:  # noqa: BLE001
            say(f"NOTE: could not write {last_path}: {e}")
    if a.stage == "before":
        old_goals = chk.load_goals(goals_path)
        if old_goals and old_goals.get("executed") and not run.execute:
            say(f"NOTE: {goals_path} holds the goals of an EXECUTED 'before' capture - not overwritten by this plan-only run")
        else:
            atomic_json(goals_path, goals_doc)
    if skipped:
        say(f"!!! {len(skipped)} view(s) cannot be taken: {sorted(skipped)}")
    for v in chosen:
        g = goals.get(v.name)
        prev = os.path.join(pdir, f"preview_{v.name}.png")
        EV.emit("plan_view", view=v.name, arm=arm_of[v.name], ok=g is not None,
                **({"reused": bool(g["reused"]), "preview": prev} if g is not None else {"reason": skipped.get(v.name, "no goal")}))
    EV.emit("plan_done", mode="execute" if run.execute else "plan-only", kind=run.kind, views_ok=sorted(goals), skipped=skipped, plan_dir=pdir)
    if not run.execute:
        say(f"PLAN ONLY - nothing moved. Plan: {pdir}/plan.json + preview_*.png. Re-run with --execute{'' if run.kind != 'real' else ' --real'} to capture.")
        return 0
    if not goals:
        raise SystemExit("no view could be planned - nothing to capture")
    # ---- real-motion confirmation (once)
    confirm_each = (a.confirm_each or run.kind != "mock") and not a.approve_all
    confirm_move(io, run.kind, list(goals), parallel=bool(a.parallel), approve_all=bool(a.approve_all))
    # pre-flight cameras: a fresh pair per arm must exist before the first motion
    for arm in arms:
        if any(g["arm"] == arm for g in goals.values()):
            pre = f"/arm_{arm}/wrist_camera"
            if io.grab(f"{pre}/color/image_raw", f"{pre}/depth/image_raw", f"{pre}/color/camera_info", 0, 8.0) is None:
                raise SystemExit(f"REFUSED: no colour+depth pair from {pre} (wrist cameras off? launch rebel_cameras with wrist:=true right_wrist:=true)")
    captured: List[dict] = []
    if a.parallel:
        vl, vr = parallel_names["left"], parallel_names["right"]
        say(f"\n=== both arms together: left -> {vl}, right -> {vr} ===")
        gq = {arm: np.asarray(goals[parallel_names[arm]]["q"]) for arm in arms}
        if run.run_parallel_step(f"{vl}+{vr}", gq, confirm_each, require_home=True):
            for arm in ("left", "right"):
                nm = parallel_names[arm]
                v = next(x for x in chosen if x.name == nm)
                K, D, size, _ = cam[arm]
                captured.append(run.save_capture(arm, v, goals[nm]["cand"], mounts[arm], gq[arm], K, D, size, box_meta))
            if not run.run_parallel_step("home", {arm: np.zeros(6) for arm in arms}, confirm_each, require_home=False):
                say("WARNING: the home step was skipped: the arms are NOT home (both stay where they are); the run ends here")
    for arm in ([] if a.parallel else arms):
        mine = [x for x in chosen if arm_of[x.name] == arm and x.name in goals]
        if not mine:
            continue
        say(f"\n=== arm_{arm}: {[v.name for v in mine]} ===")
        K, D, size, _ = cam[arm]
        def capture_view(vname, arm=arm, K=K, D=D, size=size):
            g = goals[vname]
            captured.append(run.save_capture(arm, next(x for x in chosen if x.name == vname), g["cand"], mounts[arm], np.asarray(g["q"]),
                                             K, D, size, box_meta))
        execute_arm_legs(run, arm, arm_legs[arm], confirm_each, capture_view)
    gate_after = None
    if not a.no_scene:
        sc = run.capture_scene()
        if sc:
            captured.append(sc)
        gate_after = run.scene_gate_eval(box, "after", run.last_scene) if run.last_scene is not None else {
            "status": "not run", "reason": "no final scene frame", "phase": "after"}
        if gate_after["status"] == "failed":
            say("!" * 78)
            say("WARNING: SCENE GATE AFTER THE CAPTURES FAILED: the carton moved during the capture or something is above it "
                f"({gate_after['reason']}); the photos of this stage may NOT show the snapshot's carton position")
            say("!" * 78)
        elif gate_after["status"] == "not run":
            say(f"WARNING: scene gate on the final frame not run: {gate_after['reason']}")
        else:
            say(f"scene gate after the captures passed ({gate_after['frac_within_tol'] * 100:.1f} % within +-20 mm, {gate_after['frac_closer'] * 100:.1f} % closer)")
    stage_extra = {"scene_gate": gate_before["status"], "scene_gate_numbers": gate_before,
                   "scene_gate_after": gate_after["status"] if gate_after else "not run",
                   "scene_gate_after_numbers": gate_after, "box_padding_m": pad}
    if gate_before["status"] == "not run":
        stage_extra["scene_gate_reason"] = gate_before["reason"]
    if any(v.extra.get("close_up") for v in chosen):
        stage_extra["tape_distance_m"] = a.tape_distance
    if before_missing:
        stage_extra["before_missing"] = True
    link_info = {}
    if recording_link is not None:
        stage_extra["recording_link"] = recording_link
        if recording_link["matches"] == 1:
            link_info = {"run_id": recording_link["run_folder"], "recording_dir": recording_link["run_dir"]}
    # ---- bookkeeping
    if a.stage == "before":
        goals_doc["executed"] = True
        atomic_json(goals_path, goals_doc)
    shutil.copy2(a.snapshot, os.path.join(run.sdir, "snapshot.json"))
    with open(a.snapshot, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    update_session(run.session_dir, a.stage, {**box.raw, "_file": a.snapshot, "_sha256": sha},
                   {"run_id": a.run_id or link_info.get("run_id", ""), "recording_dir": a.recording_dir or link_info.get("recording_dir", "")},
                   {"captured_at": datetime.datetime.now().isoformat(timespec="seconds"), "views": [c["view"] for c in captured],
                    "skipped": skipped, "goals_reused": bool(reuse), "pairing": note, "hardware": run.kind, "scale": a.scale,
                    "distance_m": a.distance, **stage_extra}, box, mounts)
    say(f"\nsession: {run.session_dir}  (stage {a.stage}: {len(captured)} captures)")
    EV.emit("session_saved", session_dir=run.session_dir, stage=a.stage, captures=[c["view"] for c in captured])
    if a.stage == "after" and not a.no_truth_prompt:
        ans = ask(io, "truth_offer", "Record the physical ground truth now? [y/N]: ", quit_on_q=False).strip().lower()
        if ans in ("y", "yes"):
            import truth
            try:
                truth.run(run.session_dir, inp=lambda p: ask(io, "truth_entry", p, quit_on_q=False))
            except truth.TruthError as e:
                say(f"truth entry aborted: {e}; run `python3 {HERE}/truth.py --box-id {a.box_id}` later")
        else:
            say(f"later: python3 {HERE}/truth.py --box-id {a.box_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
