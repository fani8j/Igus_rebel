#!/usr/bin/env python3
"""Flap observer: find, photograph, save and park a fixed LEFT-arm camera pose that looks at the top flaps of a carton while the RIGHT arm
opens them (the knife-holder Gemini 305 of the left arm becomes a third camera of the flap-opening policy).  Dataset / setup tool: no cut.

    python3 observer.py plan    [--session-id S] [--top 6]          # DEFAULT, no motion: rank candidate poses, previews, plan.json
    python3 observer.py capture --rank N [--session-id S]           # plan-only unless --execute: move to ranked pose N, photo, observer_pose.json, home
    python3 observer.py capture --rank N --execute [--real]         # (typed MOVE on real hardware, then Enter / s / q before every move)
    python3 observer.py park --pose observer_pose.json [--execute]  # move the left arm to the saved joints and LEAVE IT THERE (tool exits)
    python3 observer.py home [--execute]                            # move the left arm from wherever it is to all-zero (home)

Options go AFTER the subcommand.  Everything that moves goes through capture.py's pipeline (`capture.Run`: preflight, hardware binding,
coordinator interlock, trajectory construction + verification, collision check, gates re-run after the operator's Enter, running guard,
stop confirmation, session-scoped collision objects, unconfirmed-stop handling).  Only the LEFT arm ever moves; the right arm must stand at
home (capture.py's other-arm-home gate, not relaxed).  See README.md "Flap observer".

Candidate feasibility = capture.py's machinery (IK with avoid_collisions for group arm_left, /check_state_validity with the carton
object) PLUS right-arm clearance: the FULL robot state is checked with the left arm at the candidate and the right arm at each of a set of
right-arm joint samples (home + states / action-chunk targets of the GR00T run logs, --right-samples).  Samples that are in collision by
themselves with the left arm at home (e.g. the right gripper in the carton) are judged by their contacts: only contacts involving a left-arm
link reject a candidate.  Output: <out>/flap_observer/<session-id>/{plan/plan.json, plan/preview_<rank>.png, <view>_{color,depth}.png,
<view>_meta.json, observer_pose.json}.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import math
import os
import shutil
import sys
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capture as C  # noqa: E402
import cin_checks as chk  # noqa: E402
import cin_geometry as geo  # noqa: E402

say = C.say
SUBCOMMANDS = ("plan", "capture", "park", "home")
ARM = "left"
LEFT_JOINTS = [f"arm_{ARM}_joint{i}" for i in range(1, 7)]
DIST_MIN_M, DIST_MAX_M = 0.30, 0.80          # observer's own bound of --distance (capture.py's [0.15, 0.60] is untouched)
DEFAULT_DISTANCE_M = geo.OBSERVER_DIST_M
FLAP_LEN_BOUNDS_M = (0.05, 0.30)
MAX_RIGHT_SAMPLES_BOUNDS = (10, 2000)
DEFAULT_MAX_RIGHT_SAMPLES = 300
DEFAULT_RIGHT_SAMPLES = ["/media/farhan/FE7A74E27A7498DB/gr00t_models/real_infer_logs/real_infer_2026111[67]_*.jsonl",
                         "/media/farhan/My Passport/igus_nvidia/groot/guides/*/*/real_infer_logs/real_infer_*.jsonl"]
HOME_ONLY = "home"                              # --right-samples home: the right arm home only (explicit, no run logs)
SCHEMA_POSE = "flap_observer_pose/v1"
SCHEMA_PLAN = "flap_observer_plan/v1"
PLAN_ATTEMPTS = 3                               # motion-plan attempts per candidate (OMPL is randomized)
MAX_EVAL_DEFAULT = 80                           # candidates taken through IK + validity + clearance + motion plan at most
CORNER_MOVE_WARN_MM = 5.0
FLAP_SWING_MARGIN_M = 0.05
FLAP_SWING_BELOW_TOP_M = 0.02                   # the swing boxes start this far below the top plane (the wall below is the carton object)


class SamplesError(ValueError):
    pass


class PoseError(ValueError):
    pass


# =============================================================================================== pure helpers (tested)
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--snapshot", default=C.DEFAULT_SNAPSHOT, help="seam_3d_base_link.json of the box (default: the executor's external snapshot)")
    common.add_argument("--out", default=C.DEFAULT_OUT, help="dataset root; output goes to <out>/flap_observer/<session-id>/")
    common.add_argument("--allow-unmounted", action="store_true", help="allow an --out on the root filesystem")
    common.add_argument("--left-calib", default=C.DEFAULT_LEFT_CALIB, help="wrist_handeye/v1 result.yaml of the LEFT camera")
    common.add_argument("--camera-domain", type=int, default=None, help="ROS domain of the cameras (as capture.py)")
    common.add_argument("--camera-localhost-only", type=int, choices=[-1, 0, 1], default=-1, help="ROS_LOCALHOST_ONLY of the camera context only (as capture.py)")
    common.add_argument("--scale", type=float, default=0.10, help=f"velocity scaling of joint_limits (default 0.10, max {chk.MAX_SCALE})")
    common.add_argument("--box-padding", type=float, default=0.01, help="padding of the cin_carton collision box footprint (m)")
    common.add_argument("--home-tol", type=float, default=chk.HOME_TOL_RAD, help="the right arm must be within this of all-joints-0 (rad)")
    common.add_argument("--right-samples", nargs="+", default=list(DEFAULT_RIGHT_SAMPLES), metavar="GLOB",
                        help="globs of GR00T run logs (real_infer_*.jsonl: 'q' and 'chunk' = 6-joint right-arm states) for the right-arm clearance; "
                             f"the right arm home is always included. '{HOME_ONLY}' = home only (explicit). No file found = refused")
    common.add_argument("--max-right-samples", type=int, default=DEFAULT_MAX_RIGHT_SAMPLES,
                        help=f"log states kept after farthest-point subsampling (default {DEFAULT_MAX_RIGHT_SAMPLES}; home is added on top)")
    motion = argparse.ArgumentParser(add_help=False)
    m = motion.add_mutually_exclusive_group()
    m.add_argument("--plan-only", action="store_true", help="(default) check + plan, NO motion")
    m.add_argument("--execute", action="store_true", help="move the left arm")
    motion.add_argument("--real", action="store_true", help="REAL hardware: needed with --execute on the real arms (plus typed MOVE); refused on mock")
    motion.add_argument("--confirm-each", action="store_true", help="prompt before every move even on mock (always on for real)")
    motion.add_argument("--approve-all", action="store_true", help="REAL: the one typed MOVE approves EVERY move of this run (as capture.py)")
    motion.add_argument("--check-hardware-state", action="store_true", help="require/monitor HardwareState also on mock (as capture.py)")
    motion.add_argument("--allow-coordinator-stopped", action="store_true")
    ranking = argparse.ArgumentParser(add_help=False)
    ranking.add_argument("--session-id", default="", help="output directory name (default: timestamp)")
    ranking.add_argument("--distance", type=float, default=DEFAULT_DISTANCE_M,
                         help=f"camera-to-target distance in m, [{DIST_MIN_M}, {DIST_MAX_M}] (default {DEFAULT_DISTANCE_M}; offsets -0.05 / 0 / +0.08 are tried)")
    ranking.add_argument("--flap-len", type=float, default=None, help="open flap length in m (default: half the shorter top side)")
    ranking.add_argument("--elevations", type=float, nargs="+", default=list(geo.OBSERVER_ELEVATIONS), metavar="DEG",
                         help="camera elevations above the horizontal (deg, [10, 85]); default %(default)s")
    ranking.add_argument("--azimuths", type=float, nargs="+", default=list(geo.OBSERVER_AZIMUTHS_DEG), metavar="DEG",
                         help="azimuths about the box normal from the LEFT face outward direction (deg, [-180, 180], + = counter-clockwise from above); "
                              "default %(default)s. NOTE: the left arm with the knife holder reaches few of them, see README")
    ranking.add_argument("--flap-swing-margin", type=float, default=FLAP_SWING_MARGIN_M, metavar="M", dest="flap_swing_margin",
                         help="margin (m, [0, 0.2], default %(default)s, 0 = OFF) of the flap swing collision boxes cin_<session>_flapswing_<edge> added "
                              "around the 4 hinges (the space the open flaps sweep, see README)")
    ranking.add_argument("--top", type=int, default=6, help="number of ranked candidates (previews, motion-planned) (default 6)")
    ranking.add_argument("--max-eval", type=int, default=MAX_EVAL_DEFAULT, help="at most this many candidates are taken through IK / clearance / planning")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("plan", parents=[common, ranking], help="rank candidate observer poses (no motion)",
                   description="Rank candidate observer poses of the left camera; no motion.")
    cp = sub.add_parser("capture", parents=[common, motion, ranking], help="move to ranked pose N, photograph, save observer_pose.json, return home")
    cp.add_argument("--rank", type=int, default=1, help="rank of the candidate (1 = best); must match the plan of the same --session-id, if there is one")
    pp = sub.add_parser("park", parents=[common, motion], help="move the left arm to a saved observer pose and leave it there")
    pp.add_argument("--pose", required=True, help="observer_pose.json")
    pp.add_argument("--flap-swing-margin", type=float, default=FLAP_SWING_MARGIN_M, metavar="M", dest="flap_swing_margin",
                    help="margin (m, [0, 0.2], default %(default)s, 0 = OFF) of the flap swing collision boxes (as for plan)")
    hp = sub.add_parser("home", parents=[common, motion], help="move the left arm to all-zero (home)")
    hp.add_argument("--no-carton", action="store_true", help="do not add the snapshot's carton as a collision object (the box is gone)")
    return ap


def normalise_argv(argv: Sequence[str]) -> List[str]:
    """No subcommand = `plan` (the default, no motion)."""
    argv = list(argv)
    if not argv or (argv[0] not in SUBCOMMANDS and argv[0] not in ("-h", "--help")):
        argv = ["plan"] + argv
    return argv


def validate_observer_args(args) -> List[str]:
    """Problems of the numeric inputs.  Shared inputs use capture.py's bounds (cin_checks.validate_args); --distance has the observer's own."""
    p = chk.validate_args(SimpleNamespace(home_tol=args.home_tol, box_padding=args.box_padding, scale=args.scale, distance=0.30, roi_depth=0.05))
    d = getattr(args, "distance", None)
    if hasattr(args, "distance") and (not chk._finite(d) or not (DIST_MIN_M <= d <= DIST_MAX_M)):
        p.append(f"--distance {d!r} must be finite and within [{DIST_MIN_M:g}, {DIST_MAX_M:g}]")
    fl = getattr(args, "flap_len", None)
    if fl is not None and (not chk._finite(fl) or not (FLAP_LEN_BOUNDS_M[0] <= fl <= FLAP_LEN_BOUNDS_M[1])):
        p.append(f"--flap-len {fl!r} must be finite and within [{FLAP_LEN_BOUNDS_M[0]:g}, {FLAP_LEN_BOUNDS_M[1]:g}]")
    for name, lo, hi in (("top", 1, 20), ("rank", 1, 20), ("max_eval", 1, 400),
                         ("max_right_samples", MAX_RIGHT_SAMPLES_BOUNDS[0], MAX_RIGHT_SAMPLES_BOUNDS[1])):
        if hasattr(args, name):
            v = getattr(args, name)
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
                p.append(f"--{name.replace('_', '-')} {v!r} must be an integer within [{lo}, {hi}]")
    for name, lo, hi in (("elevations", 10.0, 85.0), ("azimuths", -180.0, 180.0)):
        if hasattr(args, name):
            vals = getattr(args, name)
            if not vals or len(vals) > 12 or not all(chk._finite(x) and lo <= x <= hi for x in vals):
                p.append(f"--{name} must be 1..12 finite values within [{lo:g}, {hi:g}]")
    fm = getattr(args, "flap_swing_margin", None)
    if fm is not None and (not chk._finite(fm) or not (0.0 <= fm <= 0.2)):
        p.append(f"--flap-swing-margin {fm!r} must be finite and within [0, 0.2]")
    sid = getattr(args, "session_id", "")
    if sid and (os.path.basename(sid) != sid or sid in (".", "..") or any(c in sid for c in "\\/:*?\"<>| ")):
        p.append(f"--session-id {sid!r} must be a plain directory name")
    return p


def session_dir(out: str, session_id: str) -> str:
    return os.path.join(out, "flap_observer", session_id)


# ----------------------------------------------------------------------------------------------------------- flap swing boxes
FLAP_SWING_SHAPE = (
    "per hinge edge (back/right/front/left) ONE box in the frame (d, o, n): d = along the hinge, o = horizontal outward from the hinge, n = snapshot normal "
    "(origin = hinge midpoint at the top plane). Extent: d in [-(len/2 + margin), +(len/2 + margin)] (edge length + 2*margin); o in [-margin, flap_len + margin] "
    "(from just inside the hinge, where the flap stands vertical at 90 deg, to the flap folded out flat at 180 deg); n in [-0.02, flap_len + margin] "
    "(from 2 cm below the top plane - below that is the carton wall, already an object - up to the vertical flap's tip + margin). No extra robot-link padding exists "
    "in the checks, so `margin` is the only clearance.")


def flap_swing_boxes(box: geo.Box, flap_len_m: Optional[float] = None, margin_m: float = FLAP_SWING_MARGIN_M,
                     below_top_m: float = FLAP_SWING_BELOW_TOP_M) -> List[dict]:
    """The 4 flap swing boxes (names back/right/front/left): [{name, edge, center, size, quat_xyzw, d, o, n, len_m}] (shape: FLAP_SWING_SHAPE)."""
    n = box.normal
    pts = box.pts
    short = min(float(np.linalg.norm(pts["back_right"] - pts["back_left"])), float(np.linalg.norm(pts["front_left"] - pts["back_left"])))
    L = float(flap_len_m) if flap_len_m is not None else short / 2.0
    out = []
    for name, ka, kb in geo.OBSERVER_EDGES:
        a, b = pts[ka], pts[kb]
        mid = (a + b) / 2
        ln = float(np.linalg.norm(b - a))
        dvec = geo.unit(b - a)
        o = geo._proj(mid - box.centre, n)
        o = geo.unit(o - float(o @ dvec) * dvec)
        d = np.cross(o, n)                                   # d x o = n: right-handed frame (d, o, n)
        d = d / np.linalg.norm(d)
        size = [ln + 2 * margin_m, L + 2 * margin_m, L + margin_m + below_top_m]
        centre = mid + o * (L / 2.0) + n * ((L + margin_m - below_top_m) / 2.0)
        out.append({"name": name, "edge": [ka, kb], "center": centre.tolist(), "size": [float(x) for x in size],
                    "quat_xyzw": geo.R_to_quat(np.column_stack([d, o, n])), "d": d.tolist(), "o": o.tolist(), "n": n.tolist(), "len_m": ln})
    return out


def point_to_box_distance(p, sb: dict) -> float:
    """Distance (m) from a world point to an oriented swing box (0 inside)."""
    R = geo.quat_to_R(sb["quat_xyzw"])
    loc = R.T @ (np.asarray(p, float) - np.asarray(sb["center"], float))
    ex = np.maximum(np.abs(loc) - np.asarray(sb["size"], float) / 2.0, 0.0)
    return float(np.linalg.norm(ex))


def swing_box_corners(sb: dict) -> np.ndarray:
    R = geo.quat_to_R(sb["quat_xyzw"])
    h = np.asarray(sb["size"], float) / 2.0
    return np.array([np.asarray(sb["center"]) + R @ (h * np.array([sx, sy, sz])) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def swing_distances(T_world_cam, T_world_link6, boxes: List[dict]) -> dict:
    """Distance of the camera origin and the link6 origin to each swing box (points only, not the whole links)."""
    return {sb["name"]: {"camera_m": round(point_to_box_distance(np.asarray(T_world_cam)[:3, 3], sb), 4),
                         "link6_m": round(point_to_box_distance(np.asarray(T_world_link6)[:3, 3], sb), 4)} for sb in boxes}


# ----------------------------------------------------------------------------------------------------------- right-arm samples
def _vec6(x) -> Optional[np.ndarray]:
    try:
        a = np.asarray(x, float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if a.size != 6 or not np.all(np.isfinite(a)) or np.max(np.abs(a)) > 7.0:
        return None
    return a


def farthest_point_subsample(pts: np.ndarray, n: int) -> np.ndarray:
    """Indices of n points chosen by farthest-point sampling (deterministic, starts at point 0): covers the extremes of the visited
    joint space instead of the dense middle of the tracks."""
    N = len(pts)
    if N <= n:
        return np.arange(N)
    idx = [0]
    d = np.linalg.norm(pts - pts[0], axis=1)
    for _ in range(n - 1):
        j = int(np.argmax(d))
        idx.append(j)
        d = np.minimum(d, np.linalg.norm(pts - pts[j], axis=1))
    return np.array(sorted(idx))


def load_right_samples(globs: Sequence[str], max_n: int = DEFAULT_MAX_RIGHT_SAMPLES) -> dict:
    """Right-arm joint samples for the clearance check: row 0 = home (all 0), then up to `max_n` states of the run logs (`q` and every `chunk`
    target of every line; non-finite / wrong-length / |q| > 7 rad entries skipped; duplicates within 0.01 rad merged; subsampled by farthest
    point).  `globs == ['home']` = home only.  No matching file / no valid state = SamplesError (fail closed).
    Returns {q (n,6), src [str], files, n_raw, n_unique, n_bad, n_logged}."""
    home = np.zeros((1, 6))
    if list(globs) == [HOME_ONLY]:
        return {"q": home, "src": ["home"], "files": [], "n_raw": 0, "n_unique": 0, "n_bad": 0, "n_logged": 0}
    files = sorted({f for g in globs for f in glob.glob(g)})
    if not files:
        raise SamplesError(f"no run-log file matches {list(globs)} (external drive not mounted?); give --right-samples GLOB or '{HOME_ONLY}' explicitly")
    seen: Dict[tuple, Tuple[np.ndarray, str]] = {}
    n_raw = n_bad = 0
    for f in files:
        try:
            fh = open(f, "r")
        except OSError as e:
            raise SamplesError(f"cannot read {f}: {e}")
        with fh:
            for ln, line in enumerate(fh, 1):
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    n_bad += 1
                    continue
                if not isinstance(d, dict):
                    continue
                cands = []
                if "q" in d:
                    cands.append((d["q"], f"{os.path.basename(f)}:{ln}:q"))
                ch = d.get("chunk")
                if isinstance(ch, list):
                    cands += [(c, f"{os.path.basename(f)}:{ln}:chunk{i}") for i, c in enumerate(ch)]
                for raw, src in cands:
                    n_raw += 1
                    v = _vec6(raw)
                    if v is None:
                        n_bad += 1
                        continue
                    seen.setdefault(tuple(np.round(v / 0.01).astype(int).tolist()), (v, src))
    if not seen:
        raise SamplesError(f"{len(files)} run-log file(s) found but no valid 6-joint 'q' / 'chunk' state in them")
    pts = np.array([v for v, _ in seen.values()])
    srcs = [s for _, s in seen.values()]
    keep = farthest_point_subsample(pts, int(max_n))
    return {"q": np.vstack([home, pts[keep]]), "src": ["home"] + [srcs[i] for i in keep], "files": files, "n_raw": n_raw,
            "n_unique": len(pts), "n_bad": n_bad, "n_logged": int(len(keep))}


# ----------------------------------------------------------------------------------------------------------- right-arm clearance
def _is_left(name: str) -> bool:
    return name.startswith(f"arm_{ARM}_")


def _is_right(name: str) -> bool:
    return name.startswith("arm_right_")


def judge_contacts(contacts: Sequence[Tuple[str, str]], baseline_pairs: Optional[set]) -> Optional[str]:
    """Is an INVALID full state (left at a candidate, right at a sample) caused by the left arm?  Returns the reason, or None when the
    contacts do not involve the left arm.  `baseline_pairs` = None: the sample is valid with the left arm at home (any invalidity is the
    candidate's fault); else the contact pairs the sample has by itself with the left arm at home (these are not held against the candidate)."""
    pairs = [frozenset(c) for c in contacts]
    if baseline_pairs is None:
        return "state invalid: " + (", ".join("/".join(sorted(p)) for p in pairs[:3]) or "no contact reported")
    for c, p in zip(contacts, pairs):
        if (_is_left(c[0]) and _is_right(c[1])) or (_is_right(c[0]) and _is_left(c[1])):
            return f"left/right arm contact {c[0]} / {c[1]}"
    for c, p in zip(contacts, pairs):
        if p not in baseline_pairs and (_is_left(c[0]) or _is_left(c[1])):
            return f"new left-arm contact {c[0]} / {c[1]}"
    return None


class RightClearance:
    """Full-state validity with the left arm at a pose and the right arm at each sample (same /check_state_validity call as capture.py's
    pair check).  `prepare()` classifies each sample with the left arm at home; `check(q_left)` evaluates ALL samples (no early exit, so the
    per-sample rejection statistics are complete) and returns the rejections."""

    def __init__(self, io, samples: np.ndarray, src: Sequence[str], base: Dict[str, float]):
        self.io, self.q, self.src, self.base = io, np.asarray(samples, float), list(src), base
        self.baseline_pairs: List[Optional[set]] = []
        self.excluded: List[dict] = []
        self.active: List[int] = []
        self.rejected_count = np.zeros(len(self.q), int)
        self.n_candidates = 0
        self.n_calls = 0

    def prepare(self) -> None:
        home = np.zeros(6)
        for i, s in enumerate(self.q):
            ok, contacts = self.io.state_valid_pair(home, s, self.base)
            self.n_calls += 1
            if ok:
                self.baseline_pairs.append(None)
                self.active.append(i)
            elif not contacts:
                self.baseline_pairs.append(set())
                self.excluded.append({"index": i, "src": self.src[i], "reason": "invalid without any reported contact (joint limits?) with the left arm at home"})
            else:
                self.baseline_pairs.append({frozenset(c) for c in contacts})
                self.active.append(i)

    def check(self, q_left: np.ndarray) -> List[dict]:
        rej = []
        for i in self.active:
            ok, contacts = self.io.state_valid_pair(q_left, self.q[i], self.base)
            self.n_calls += 1
            if ok:
                continue
            why = judge_contacts(contacts, self.baseline_pairs[i])
            if why:
                rej.append({"index": i, "src": self.src[i], "reason": why})
                self.rejected_count[i] += 1
        self.n_candidates += 1
        return rej

    def summary(self) -> dict:
        n_self = sum(1 for p in self.baseline_pairs if p)           # baseline-invalid but judged by contacts
        return {"n_samples": int(len(self.q)), "n_checked": int(len(self.active)), "excluded": self.excluded,
                "n_invalid_by_themselves_judged_by_contacts": int(n_self), "candidates_evaluated": int(self.n_candidates),
                "service_calls": int(self.n_calls),
                "rejections_per_sample": [{"index": int(i), "src": self.src[i], "candidates_rejected": int(c)}
                                          for i, c in enumerate(self.rejected_count) if c > 0]}


# ----------------------------------------------------------------------------------------------------------- pose file
def build_pose_doc(*, joints, meta: dict, view: geo.ViewSpec, cand: dict, box: geo.Box, snapshot_path: str, snapshot_sha: str,
                   mount: geo.Mount, clearance: dict, images: List[str], session_id: str, rank: int, score: Optional[dict]) -> dict:
    ci = meta["camera_info"]
    return {
        "schema": SCHEMA_POSE, "arm": ARM, "joints": [float(x) for x in joints], "joint_names": list(LEFT_JOINTS),
        "T_world_cam": meta["T_world_camera"], "T_world_link6": meta["T_world_link6"], "T_world_cam_planned": meta.get("T_world_camera_planned"),
        "pose_error_vs_plan": meta.get("pose_error_vs_plan"), "K": ci["K"], "D": ci["D"], "size": ci["size_wh"],
        "distortion_model": ci.get("distortion_model", ""),
        "view": {**view.to_meta(), "candidate": {k: cand[k] for k in ("tilt_deg", "dist_m", "roll_deg", "flip", "knife_free", "knife_overlap", "zone")}},
        "rank": int(rank), "score": score, "session_id": session_id, "images": images, "joints_measured": meta.get("joints_both_arms"),
        "snapshot": {"path": snapshot_path, "sha256": snapshot_sha, "snapshot_id": box.snapshot_id, "corners": C.corners_dict(box)},
        "mount": {**mount.to_meta(), "calib_path": mount.path, "nominal": bool(mount.nominal)},
        "right_clearance": clearance, "frame": "world (= left arm base_link)", "hardware": meta.get("hardware"),
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def validate_pose_doc(doc) -> List[str]:
    p: List[str] = []
    if not isinstance(doc, dict):
        return ["not a JSON object"]
    if doc.get("schema") != SCHEMA_POSE:
        p.append(f"schema {doc.get('schema')!r} is not {SCHEMA_POSE!r}")
    if doc.get("arm") != ARM:
        p.append(f"arm {doc.get('arm')!r} is not {ARM!r}: only the LEFT arm is ever moved")
    if doc.get("joint_names") != LEFT_JOINTS:
        p.append(f"joint_names {doc.get('joint_names')!r} are not {LEFT_JOINTS}")
    q = _vec6(doc.get("joints"))
    if q is None:
        p.append("joints must be 6 finite values (|q| <= 7 rad)")
    for key, shape in (("T_world_cam", (4, 4)), ("T_world_link6", (4, 4)), ("K", (3, 3))):
        try:
            a = np.asarray(doc.get(key), float)
            if a.shape != shape or not np.all(np.isfinite(a)):
                raise ValueError
        except (TypeError, ValueError):
            p.append(f"{key} must be a finite {shape[0]}x{shape[1]} matrix")
    sz = doc.get("size")
    if not (isinstance(sz, list) and len(sz) == 2 and all(isinstance(x, int) and x > 0 for x in sz)):
        p.append("size must be [width, height]")
    if not isinstance(doc.get("D"), list):
        p.append("D must be a list")
    return p


def load_pose(path: str) -> dict:
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise PoseError(f"cannot read pose file {path}: {e}")
    bad = validate_pose_doc(doc)
    if bad:
        raise PoseError(f"{path}: " + "; ".join(bad))
    return doc


# ----------------------------------------------------------------------------------------------------------- preview
def write_observer_preview(path: str, v: geo.ViewSpec, T_world_cam, K, D, size, label: str = "", swing: Optional[List[dict]] = None) -> None:
    """Same canvas as capture.write_preview (10 % margin, knife polygon red) with the observer overlay: hinge lines (yellow), raised tops of
    the vertically open flaps (cyan) with the vertical edges, the ROI hull (green)."""
    import cv2
    W, H = size
    img = np.full((H, W, 3), 40, np.uint8)
    m = geo.IMAGE_MARGIN
    cv2.rectangle(img, (int(m * W), int(m * H)), (int((1 - m) * W), int((1 - m) * H)), (90, 90, 90), 2)
    ov = img.copy()
    cv2.fillPoly(ov, [(np.array(geo.KNIFE_POLYGON_PX, np.float32) * (W / 1280.0)).astype(np.int32)], (0, 0, 200))
    img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
    ex = v.extra
    n = np.asarray(ex["up"], float)
    L = float(ex["flap_len_m"])
    thick = max(1, int(3 * W / 1280))

    def proj(P):
        px, _ = geo.project(T_world_cam, np.asarray(P, float), K, D, size)
        return px

    def poly(P, closed, colour, t):
        px = proj(P)
        if np.all(np.isfinite(px)):
            cv2.polylines(img, [px.astype(np.int32).reshape(-1, 1, 2)], closed, colour, t)
    roi = v.roi
    poly(roi[:4], True, (0, 200, 0), 2)
    poly(roi[4:], True, (0, 200, 0), 2)
    for i in range(4):
        poly(roi[[i, 4 + i]], False, (0, 200, 0), 1)
    names = [e[0] for e in geo.OBSERVER_EDGES]
    tops = []
    for name in names:
        a, b = (np.asarray(x, float) for x in ex["edges"][name])
        poly(np.array([a, b]), False, (0, 255, 255), thick)                           # hinge line
        for x in (a, b):
            poly(np.array([x, x + n * L]), False, (255, 255, 0), 1)                  # vertical edge of the open flap
        tops += [a + n * L, b + n * L]
        poly(np.array([a + n * L, b + n * L]), False, (255, 255, 0), 2)              # raised flap top
    for sb in swing or []:                                                              # flap swing boxes: magenta outline
        c = swing_box_corners(sb)
        for i, j in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)):
            poly(c[[i, j]], False, (255, 0, 255), 1)
    txt = f"{v.name} {label}: hinge lines (yellow), open flap tops (cyan), ROI (green), knife (red), 10% margin"
    cv2.putText(img, txt, (10, int(30 * W / 1280) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * W / 1280, (255, 255, 255), max(1, int(2 * W / 1280)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)


# =============================================================================================== ranking (needs the ROS services via io)
def _cand_id(v: geo.ViewSpec, c: geo.Candidate) -> str:
    return f"{v.name}_d{int(round(c.dist_m * 100))}_r{int(round(c.roll_deg))}"


def generate_scored(box: geo.Box, K, D, size, distance_m: float, flap_len_m: Optional[float],
                    elevations: Sequence[float] = geo.OBSERVER_ELEVATIONS, azimuths_deg: Sequence[float] = geo.OBSERVER_AZIMUTHS_DEG):
    """All candidate camera poses of all observer views with their scores.  Returns (views, rows) where rows are dicts with the
    Candidate under 'cand' and 'score' (score_observer dict); views without any pose that fits the ROI are listed in rows with 'cand' None."""
    views = geo.flap_observer_views(box, ARM, flap_len_m, elevations, azimuths_deg)
    rows = []
    for v in views:
        cands = geo.generate_candidates(v, K, D, size, distance_m, dist_offsets=geo.OBSERVER_DIST_OFFSETS, rolls=geo.OBSERVER_ROLLS_DEG)
        if not cands:
            rows.append({"id": f"{v.name}", "view": v.name, "cand": None, "status": "rejected",
                         "reason": "no camera pose puts the whole ROI (hinge lines + raised flap tops) in the image with 10 % margin at these distances/rolls"})
            continue
        for c in cands:
            sc = geo.score_observer(v, c.T_world_cam, K, D, size, c.roll_deg, c.zone)
            rows.append({"id": _cand_id(v, c), "view": v.name, "v": v, "cand": c, "score": sc, "status": "pending", "reason": ""})
    return views, rows


def rank_candidates(run, io, rows: list, mount: geo.Mount, rc: RightClearance, need: int, max_eval: int, q_ref: np.ndarray) -> List[dict]:
    """Walk the eligible candidates in score order: IK (avoid_collisions) -> joint limits -> state validity -> right-arm clearance -> motion plan
    from the current state; the first `need` that pass are the ranking.  Fills row['status'] / ['reason'] for every candidate (the ones
    after the cut-off are 'not_evaluated').  Returns the ranked rows."""
    import cin_io as cio
    X_inv = geo.inv_T(mount.T_link6_optical)
    for r in rows:
        if r["cand"] is None:
            continue
        sc = r["score"]
        if sc["total"] is None:
            r["status"], r["reason"] = "rejected", sc.get("reason", "does not project")
        elif not sc["eligible"]:
            r["status"], r["reason"] = "rejected", f"knife overlap {sc['knife_overlap']:.2f} of the hinge / ROI samples (must be 0)"
    todo = sorted([r for r in rows if r["status"] == "pending"], key=lambda r: (r["score"]["total"], r["id"]))
    ranked: List[dict] = []
    seeds = [np.asarray(q_ref, float)]
    n_eval = 0
    for r in todo:
        if len(ranked) >= need or n_eval >= max_eval:
            r["status"], r["reason"] = "not_evaluated", ("enough better candidates passed" if len(ranked) >= need else f"--max-eval {max_eval} reached")
            continue
        n_eval += 1
        c = r["cand"]
        T6 = c.T_world_cam @ X_inv
        q = None
        for seed in seeds[:3]:                      # the current state first, then IK solutions found for other candidates (numerical IK is seed-sensitive)
            q = io.compute_ik(ARM, T6, seed)
            if q is not None:
                break
        if q is None:
            r["status"], r["reason"] = "rejected", "no IK solution (unreachable, or in collision with the scene incl. the carton)"
            continue
        seeds.insert(1, q)
        if abs(q[5] - q_ref[5]) > np.pi - 0.1:
            r["status"], r["reason"] = "rejected", "joint6 would turn more than pi - 0.1 rad from the current state"
            continue
        if np.max(np.abs(q - q_ref)) > C.MAX_JOINT_CHANGE_RAD:
            r["status"], r["reason"] = "rejected", "IK solution further than 200 deg (any joint) from the current state"
            continue
        r["q"] = q
        r["T_world_link6"] = T6
        ok, contacts = io.state_valid(ARM, q)
        if not ok:
            r["status"], r["reason"] = "rejected", f"state invalid with the right arm at home: {contacts[:2]}"
            continue
        rej = rc.check(q)
        r["right_clearance_rejections"] = rej
        if rej:
            r["status"], r["reason"] = "rejected", f"right-arm clearance: {len(rej)} of {len(rc.active)} samples collide, e.g. {rej[0]['src']}: {rej[0]['reason']}"
            continue
        mv, err = None, ""
        for attempt in range(1, PLAN_ATTEMPTS + 1):      # the sampling planner is random: a failed plan is retried (each plan is fully verified)
            try:
                mv = run.plan_move(ARM, q_ref, q, r["id"])
                break
            except (C.PlanError_, cio.PlanError) as e:
                err = f"{e} (after {attempt} attempt{'s' if attempt > 1 else ''})"
        if mv is None:
            r["status"], r["reason"] = "rejected", f"motion plan failed: {err}"
            continue
        r["move"] = {k: v for k, v in mv.items() if k not in ("times", "pos", "vel", "acc", "jt", "waypoints")}
        r["status"], r["reason"] = "ok", ""
        ranked.append(r)
        say(f"  rank {len(ranked)}: {r['id']}  score {r['score']['total']:.3f}  ({mv['max_change_deg']:.0f} deg, {mv['duration_s']:.0f} s)")
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    return ranked


def plan_doc(args, run, box: geo.Box, mount: geo.Mount, cam: tuple, samples: dict, rc: RightClearance, rows: list, ranked: list, views: list) -> dict:
    def row_doc(r):
        if r["cand"] is None:
            return {"id": r["id"], "view": r["view"], "status": r["status"], "reason": r["reason"]}
        c, sc = r["cand"], r["score"]
        d = {"id": r["id"], "view": r["view"], "elevation_deg": r["v"].extra["elevation_deg"], "azimuth_deg": r["v"].extra["azimuth_deg"],
             "dist_m": c.dist_m, "roll_deg": c.roll_deg, "zone": c.zone, "status": r["status"], "reason": r["reason"], "score": sc,
             "T_world_cam": c.T_world_cam}
        if r.get("rank"):
            d["rank"] = r["rank"]
            d["T_world_link6"] = r["T_world_link6"]
            if getattr(run, "flap_swing", None):
                d["swing_box_distances_m"] = swing_distances(c.T_world_cam, r["T_world_link6"], run.flap_swing["boxes"])
            d["q_deg"] = np.degrees(r["q"])
            d["camera_position"] = c.T_world_cam[:3, 3]
        if "q" in r:
            d["q"] = r["q"]
        if r.get("move"):
            d["move"] = r["move"]
        if r.get("right_clearance_rejections"):
            d["right_clearance_rejections"] = r["right_clearance_rejections"][:20]
            d["n_right_clearance_rejections"] = len(r["right_clearance_rejections"])
        return d
    K, D, size, src = cam
    ex = views[0].extra if views else {}
    return {"schema": SCHEMA_PLAN, "created": datetime.datetime.now().isoformat(timespec="seconds"), "mode": "execute" if run.execute else "plan-only",
            "hardware": run.kind, "snapshot": {"path": args.snapshot, "snapshot_id": box.snapshot_id, "corners": C.corners_dict(box)},
            "mount": mount.to_meta(), "camera": {"src": src, "size": list(size), "K": np.asarray(K).tolist(), "D": np.asarray(D).tolist()},
            "params": {"distance_m": args.distance, "dist_offsets_m": list(geo.OBSERVER_DIST_OFFSETS), "rolls_deg": list(geo.OBSERVER_ROLLS_DEG),
                       "elevations_deg": list(args.elevations), "azimuths_deg": list(args.azimuths),
                       "flap_len_m": ex.get("flap_len_m"), "flap_swing_margin_m": args.flap_swing_margin, "roi_push_m": geo.OBSERVER_ROI_PUSH_M, "top": args.top, "scale": args.scale},
            "score_formula": geo.OBSERVER_SCORE_FORMULA, "flap_swing": getattr(run, "flap_swing", None),
            "right_samples": {"globs": list(args.right_samples), "files": samples["files"], "n_files": len(samples["files"]), "n_raw_states": samples["n_raw"],
                              "n_unique_states": samples["n_unique"], "n_bad": samples["n_bad"], "n_logged_kept": samples["n_logged"],
                              "home_included": True, **rc.summary()},
            "n_candidates": sum(1 for r in rows if r["cand"] is not None),
            "n_by_status": {s: sum(1 for r in rows if r["status"] == s) for s in sorted({r["status"] for r in rows})},
            "ranking": [r["id"] for r in ranked], "candidates": [row_doc(r) for r in rows]}


def check_previous_plan(sdir: str, snapshot_id: str, rank: int, chosen: dict) -> None:
    """`capture --rank N` after an earlier `plan` of the same session: the operator looked at preview_N of THAT plan; refuse when the ranking
    computed now puts another candidate at rank N (or the snapshot changed)."""
    path = os.path.join(sdir, "plan", "plan.json")
    try:
        with open(path) as f:
            old = json.load(f)
    except (OSError, json.JSONDecodeError):
        return
    if old.get("snapshot", {}).get("snapshot_id") not in (None, snapshot_id):
        raise SystemExit(f"REFUSED: {path} was made for snapshot {old['snapshot'].get('snapshot_id')!r}, now {snapshot_id!r}: use a new --session-id")
    rk = old.get("ranking") or []
    if len(rk) >= rank and rk[rank - 1] != chosen["id"]:
        raise SystemExit(f"REFUSED: rank {rank} was {rk[rank - 1]!r} in the plan you looked at ({path}) but is {chosen['id']!r} now: "
                         f"re-run `plan` and check the previews")
    if len(rk) >= rank and chosen.get("q") is not None:
        oq = next((c.get("q") for c in old.get("candidates", []) if c.get("id") == rk[rank - 1]), None)
        if oq is not None and np.max(np.abs(np.asarray(oq, float) - np.asarray(chosen["q"], float))) > 0.01:
            raise SystemExit(f"REFUSED: rank {rank} ({chosen['id']}) has other joints now than in the plan you looked at ({path}; another IK branch): "
                             f"re-run `plan` with the same arguments")


# =============================================================================================== the run
def _prepare(run, io, args, box, mount, need_samples: bool, add_carton: bool = True, flap_len_m: Optional[float] = None):
    """Shared start: preflight, coordinator interlock, right arm at home, carton object, right samples + clearance classification."""
    run.preflight(["left", "right"])
    io.wait_joint_states()
    run.coordinator_check()
    run.other_home_check(ARM)
    prim = geo.box_primitive(box, padding_m=args.box_padding)
    if add_carton:
        foreign = io.foreign_cin_objects()
        if foreign:
            say(f"WARNING: cin_* objects of ANOTHER session are in the planning scene and are not touched: {foreign} (remove them if stale)")
        io.add_box(io.prefix + C.BOX_OBJECT, prim)
        say(f"{io.prefix}carton added: size {np.round(prim['size'], 3).tolist()} m ({prim['height_source']} height)")
        fm = float(getattr(args, "flap_swing_margin", 0.0) or 0.0)
        run.flap_swing = None
        if fm > 0:
            boxes = flap_swing_boxes(box, flap_len_m if flap_len_m is not None else getattr(args, "flap_len", None), fm)
            for sb in boxes:
                io.add_box(io.prefix + "flapswing_" + sb["name"], {"center": sb["center"], "size": sb["size"], "quat_xyzw": sb["quat_xyzw"]})
            run.flap_swing = {"margin_m": fm, "shape": FLAP_SWING_SHAPE, "boxes": boxes}
            say(f"flap swing boxes added ({io.prefix}flapswing_<back|right|front|left>): flap length {boxes[0]['size'][1] / 1 - 2 * fm:.3f} m, margin {fm} m")
        else:
            say("WARNING: --flap-swing-margin 0: the open flaps' swing space is NOT in the planning scene")
    else:
        run.flap_swing = None
        say("WARNING: --no-carton: the planning scene has NO carton object for this move")
    samples = rc = None
    if need_samples:
        try:
            samples = load_right_samples(args.right_samples, args.max_right_samples)
        except SamplesError as e:
            raise SystemExit(f"REFUSED: {e}")
        base = io.wait_joint_states()
        rc = RightClearance(io, samples["q"], samples["src"], base)
        rc.prepare()
        say(f"right-arm samples: {len(samples['q'])} (home + {samples['n_logged']} of {samples['n_unique']} unique log states from "
            f"{len(samples['files'])} files); {len(rc.active)} usable, {len(rc.excluded)} excluded, "
            f"{sum(1 for p in rc.baseline_pairs if p)} collide by themselves with the left arm at home (judged by contacts)")
    return prim, samples, rc


def _run_plan_or_capture(run, io, args, box, mount) -> int:
    a = args
    sid = a.session_id
    sdir = run.sdir
    pdir = os.path.join(sdir, "plan")
    prim, samples, rc = _prepare(run, io, a, box, mount, True)
    K, D, size, src = run.camera_params(ARM)
    cam = (K, D, size, src)
    views, rows = generate_scored(box, K, D, size, a.distance, a.flap_len, a.elevations, a.azimuths)
    n_gen = sum(1 for r in rows if r["cand"] is not None)
    say(f"{len(views)} views, {n_gen} candidate camera poses (distance {a.distance} m, offsets {list(geo.OBSERVER_DIST_OFFSETS)})")
    need = max(a.top, getattr(a, "rank", 1) if a.cmd == "capture" else 1)
    q_ref = io.q_arm(ARM)
    ranked = rank_candidates(run, io, rows, mount, rc, need, a.max_eval, q_ref)
    s = rc.summary()
    say(f"right-arm clearance: {s['n_checked']} samples x {s['candidates_evaluated']} candidates ({s['service_calls']} validity calls); "
        f"rejections per sample: {sum(1 for x in s['rejections_per_sample'])} samples rejected at least one candidate")
    doc_status = {st: sum(1 for r in rows if r['status'] == st) for st in sorted({r['status'] for r in rows})}
    say(f"candidates by status: {doc_status}")
    chosen = None
    if a.cmd == "capture":
        if len(ranked) < a.rank:
            raise SystemExit(f"REFUSED: only {len(ranked)} candidate(s) pass all checks, --rank {a.rank} does not exist")
        chosen = ranked[a.rank - 1]
        check_previous_plan(sdir, box.snapshot_id, a.rank, chosen)
    for r in ranked[: max(a.top, 1)]:
        write_observer_preview(os.path.join(pdir, f"preview_{r['rank']}.png"), r["v"], r["cand"].T_world_cam, K, D, size,
                               f"rank {r['rank']} score {r['score']['total']:.2f}",
                               (run.flap_swing or {}).get("boxes"))
    C.atomic_json(os.path.join(pdir, "plan.json"), plan_doc(a, run, box, mount, cam, samples, rc, rows, ranked, views))
    for r in ranked[: a.top]:
        sc = r["score"]
        say(f"  #{r['rank']} {r['id']}: score {sc['total']:.3f} (res {sc['res_px_per_m']:.0f} px/m, fore L/R {sc['fore']['left']:.2f}/{sc['fore']['right']:.2f}, "
            f"roll {r['cand'].roll_deg:.0f}, {r['move']['max_change_deg']:.0f} deg)  q={np.round(r['q'], 3).tolist()}")
    if not ranked:
        raise SystemExit(f"no candidate passes all checks (by status: {doc_status}); see {pdir}/plan.json")
    if a.cmd == "plan" or not run.execute:
        say(f"PLAN ONLY - nothing moved. Plan: {pdir}/plan.json + preview_<rank>.png" +
            ("" if a.cmd == "plan" else f". Re-run with --execute{'' if run.kind != 'real' else ' --real'} to capture rank {a.rank}."))
        return 0
    # ------------------------------------------------------------------ capture (motion)
    pose_path = os.path.join(sdir, "observer_pose.json")
    if os.path.exists(pose_path):
        raise SystemExit(f"REFUSED: {pose_path} exists: use a new --session-id (nothing is overwritten)")
    v, c, q = chosen["v"], chosen["cand"], np.asarray(chosen["q"], float)
    shutil.copy2(os.path.join(pdir, f"preview_{chosen['rank']}.png"), os.path.join(pdir, f"preview_{v.name}.png"))      # shown at the move prompt
    confirm_each = (a.confirm_each or run.kind != "mock") and not a.approve_all
    C.confirm_move(io, run.kind, [chosen["id"]], approve_all=bool(a.approve_all),
                   message=f"the LEFT arm WILL MOVE to the observer pose {chosen['id']} (rank {chosen['rank']}), take a photo, and return home")
    pre = f"/arm_{ARM}/wrist_camera"
    if io.grab(f"{pre}/color/image_raw", f"{pre}/depth/image_raw", f"{pre}/color/camera_info", 0, 8.0) is None:
        raise SystemExit(f"REFUSED: no colour+depth pair from {pre} (wrist cameras off? launch rebel_cameras with wrist:=true right_wrist:=true)")
    say(f"\n=== arm_{ARM}: {v.name} ===")
    if not run.run_move(ARM, v.name, q, confirm_each):
        say("skipped: nothing captured, the arm did not move")
        return 0
    cand_meta = {"T_world_cam": c.T_world_cam.tolist(), "tilt_deg": c.tilt_deg, "dist_m": c.dist_m, "roll_deg": c.roll_deg, "flip": c.flip,
                 "knife_free": bool(c.knife_free), "knife_overlap": c.knife_overlap, "zone": c.zone}
    box_meta = {"snapshot_id": box.snapshot_id, "corners": C.corners_dict(box), "normal": box.normal.tolist(), "collision_box": prim,
                "frame": "world (= left arm base_link)"}
    cap = run.save_capture(ARM, v, cand_meta, mount, q, K, D, size, box_meta)
    with open(os.path.join(sdir, v.name + "_meta.json")) as f:
        meta = json.load(f)
    with open(a.snapshot, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    shutil.copy2(a.snapshot, os.path.join(sdir, "snapshot.json"))
    doc = build_pose_doc(joints=q, meta=meta, view=v, cand=cand_meta, box=box, snapshot_path=a.snapshot, snapshot_sha=sha, mount=mount,
                         clearance=rc.summary(), images=cap["files"], session_id=sid, rank=chosen["rank"], score=chosen["score"])
    doc["flap_swing"] = getattr(run, "flap_swing", None)
    C.atomic_json(pose_path, doc)                       # before the way home: a failed home move must not lose the pose
    say(f"observer pose saved: {pose_path}")
    run.run_move(ARM, "home", np.zeros(6), confirm_each)
    return 0


def _run_park(run, io, args, box, mount) -> int:
    a = args
    try:
        doc = load_pose(a.pose)
    except PoseError as e:
        raise SystemExit(f"REFUSED: {e}")
    q = np.array(doc["joints"], float)
    prim, samples, rc = _prepare(run, io, a, box, mount, True, flap_len_m=(doc.get("view", {}).get("extra", {}) or {}).get("flap_len_m"))
    saved = doc.get("snapshot", {}).get("corners")
    try:
        mm = geo.corner_motion_mm(box, geo.Box("", "", None, {k: np.array(v, float) for k, v in saved.items()}, box.normal, None))
    except (AttributeError, KeyError, TypeError, ValueError):
        mm = float("nan")
    if not (mm < CORNER_MOVE_WARN_MM):
        say(f"WARNING: the box corners differ {mm:.1f} mm from the snapshot the pose was captured with (> {CORNER_MOVE_WARN_MM} mm): "
            f"the view of the box changes; the collision checks below use the CURRENT carton")
    ok, contacts = io.state_valid(ARM, q)
    if not ok:
        raise SystemExit(f"REFUSED: the saved joints are not collision-free now (right arm at home, current carton): {contacts[:3]}")
    rej = rc.check(q)
    s = rc.summary()
    say(f"saved joints vs {s['n_checked']} right-arm samples: {len(rej)} collide")
    if rej:
        raise SystemExit(f"REFUSED: the saved joints collide with {len(rej)} of {s['n_checked']} right-arm samples, e.g. {rej[0]['src']}: {rej[0]['reason']}")
    q0 = io.q_arm(ARM)
    if not run.execute:
        if C.already_at_goal(q0, q):
            say("PLAN ONLY - the left arm is already at the saved pose.")
            return 0
        mv = run.plan_move(ARM, q0, q, "park")
        say(f"PLAN ONLY - park: {mv['max_change_deg']:.0f} deg, {mv['duration_s']:.0f} s, {mv['checked_samples']} positions valid. Nothing moved.")
        return 0
    confirm_each = (a.confirm_each or run.kind != "mock") and not a.approve_all
    C.confirm_move(io, run.kind, ["park"], approve_all=bool(a.approve_all),
                   message="the LEFT arm WILL MOVE to the saved observer pose and STAY THERE (no return home; `observer.py home` brings it back)")
    if run.run_move(ARM, "park", q, confirm_each):
        say("left arm parked at the observer pose; the tool exits and leaves it there. Bring it home with `observer.py home --execute`.")
    return 0


def _run_home(run, io, args, box, mount) -> int:
    a = args
    _prepare(run, io, a, box, mount, False, add_carton=not a.no_carton)
    q0 = io.q_arm(ARM)
    if not run.execute:
        if chk.arm_is_home(q0, a.home_tol):
            say("PLAN ONLY - the left arm is already at home.")
            return 0
        mv = run.plan_move(ARM, q0, np.zeros(6), "home")
        say(f"PLAN ONLY - home: {mv['max_change_deg']:.0f} deg, {mv['duration_s']:.0f} s, {mv['checked_samples']} positions valid. Nothing moved.")
        return 0
    confirm_each = (a.confirm_each or run.kind != "mock") and not a.approve_all
    C.confirm_move(io, run.kind, ["home"], approve_all=bool(a.approve_all), message="the LEFT arm WILL MOVE to HOME (all joints 0)")
    run.run_move(ARM, "home", np.zeros(6), confirm_each)
    return 0


def _run(run, io, args, box, mount) -> int:
    if args.cmd in ("plan", "capture"):
        return _run_plan_or_capture(run, io, args, box, mount)
    if args.cmd == "park":
        return _run_park(run, io, args, box, mount)
    return _run_home(run, io, args, box, mount)


def main(argv=None) -> int:
    args = build_parser().parse_args(normalise_argv(sys.argv[1:] if argv is None else argv))
    return _main(args)


def _main(args) -> int:
    chk.check_scale(args.scale)
    bad = validate_observer_args(args)
    if bad:
        raise SystemExit("REFUSED: " + "; ".join(bad))
    if not os.environ.get("ROS_DOMAIN_ID", "").isdigit():
        raise SystemExit("ROS_DOMAIN_ID must be set explicitly (the real cell runs on its own domain; mock tests on an unused one). Refusing.")
    for name in ("execute", "real", "confirm_each", "approve_all", "check_hardware_state", "allow_coordinator_stopped"):
        if not hasattr(args, name):
            setattr(args, name, False)                                  # `plan` has no motion flags
    if args.cmd in ("plan", "capture"):
        if not args.session_id:
            args.session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        ok, msg = chk.check_out_root(args.out, args.allow_unmounted)
        if not ok:
            raise SystemExit("REFUSED: " + msg)
        say(msg)
    else:
        args.session_id = f"{args.cmd}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    try:
        box = geo.load_snapshot(args.snapshot)
    except geo.GeometryError as e:
        raise SystemExit(f"REFUSED: {e}")
    if box.frame_id not in ("base_link", "world"):
        raise SystemExit(f"REFUSED: snapshot frame_id {box.frame_id!r} is not the dual world / left base_link")
    try:
        mount = geo.load_mount(args.left_calib, False)
    except geo.GeometryError as e:
        raise SystemExit(f"REFUSED: {e}")
    say(f"mount: left {mount.status} ({mount.path})")
    try:
        chk.plan_camera_context(args.camera_domain, int(os.environ["ROS_DOMAIN_ID"]), args.camera_localhost_only)
    except ValueError as e:
        raise SystemExit(f"REFUSED: {e}")
    import cin_io as cio
    run_args = argparse.Namespace(**vars(args))
    run_args.box_id, run_args.stage = args.session_id, "observer"
    run = C.Run(run_args)
    run.sdir = run.session_dir = session_dir(args.out, args.session_id)          # <out>/flap_observer/<session-id>/ (not <out>/<box>/<stage>)
    io = cio.IO(args.camera_domain, args.camera_localhost_only)
    run.io = io
    say("cameras: ROS domain %d%s" % (io.camera_plan["camera_domain"], " (second rclpy context, ROS_LOCALHOST_ONLY %s)" % io.camera_plan["camera_localhost_only"]
                                      if io.camera_plan["separate_context"] else " (same context as the arms)"))
    say(f"observer {args.cmd}: LEFT arm only ({'EXECUTE' if run.execute else 'plan only'})")
    return C.guarded(run, io, run_args, lambda: _run(run, io, args, box, mount))


if __name__ == "__main__":
    sys.exit(main())
