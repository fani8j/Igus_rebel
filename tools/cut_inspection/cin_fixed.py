"""Fixed-joint inspection mode of capture.py (pure helpers, no ROS): taught single-arm joint poses -> dual-arm goals, and the
single-arm capture folder layout for the dual photos.

`--fixed-joints left=<cut_view.json>,right=<cut_view.json>`: the joints of the files are the TAUGHT single-arm inspect poses
(`tools/*_single*/inspect_poses/cut_view.json`, key "joints": {"joint1": rad, ... "joint6": rad}).  The dual model has the same
arms and the same URDF kinematics, so the same values (as arm_<side>_joint1..6) give the same camera pose.

Layout written per arm (the same names as the single-arm tools' `inspect capture`, which the dataset packer reads):
    <root>/inspect_<arm>/<run_id>/<HHMMSS>/wrist_color.png wrist_depth.png wrist_depth.npy wrist_info.json
                                            scene_color.png scene_depth.png scene_depth.npy capture.json snapshot.json
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
from typing import Dict, List, Optional

import numpy as np

ARMS = ("left", "right")
JOINT_KEYS = tuple(f"joint{i}" for i in range(1, 7))
MAX_ABS_JOINT_RAD = 2.0 * math.pi + 0.1
RUN_ID_RE = re.compile(r"[A-Za-z0-9_.-]+")
SOURCE_TAG = "dual_fixed_pose"


class FixedJointsError(ValueError):
    pass


def joint_names(arm: str) -> List[str]:
    """Dual-model joint names of one arm, in order (same as cin_io.joints_of)."""
    return [f"arm_{arm}_joint{i}" for i in range(1, 7)]


def parse_spec(spec: str) -> Dict[str, str]:
    """'left=<path>,right=<path>' -> {'left': path, 'right': path}.  Both arms, each exactly once; anything else is refused."""
    out: Dict[str, str] = {}
    for part in [p.strip() for p in (spec or "").split(",") if p.strip()]:
        arm, sep, path = part.partition("=")
        arm, path = arm.strip(), path.strip()
        if not sep or arm not in ARMS or not path:
            raise FixedJointsError(f"--fixed-joints entry {part!r}: expected left=<file> or right=<file>")
        if arm in out:
            raise FixedJointsError(f"--fixed-joints names the {arm} arm twice")
        out[arm] = path
    if set(out) != set(ARMS):
        raise FixedJointsError("--fixed-joints needs BOTH arms: left=<cut_view.json>,right=<cut_view.json>")
    return out


def joints_from_doc(doc, where: str = "?") -> np.ndarray:
    """The six joints of a taught pose document -> float array [joint1..joint6].  Needs exactly the keys joint1..joint6 (a dict, any
    order) or a list of 6; all finite and within +-(2 pi + 0.1) rad (the planner / state-validity check does the real limits)."""
    j = doc.get("joints") if isinstance(doc, dict) else doc
    if isinstance(j, dict):
        if set(j) != set(JOINT_KEYS):
            raise FixedJointsError(f"{where}: 'joints' must have exactly {list(JOINT_KEYS)}, got {sorted(j)}")
        vals = [j[k] for k in JOINT_KEYS]
    elif isinstance(j, (list, tuple)) and len(j) == 6:
        vals = list(j)
    else:
        raise FixedJointsError(f"{where}: no 'joints' with joint1..joint6")
    try:
        q = np.array([float(v) for v in vals], float)
    except (TypeError, ValueError):
        raise FixedJointsError(f"{where}: joints are not numbers")
    if not np.all(np.isfinite(q)) or np.any(np.abs(q) > MAX_ABS_JOINT_RAD):
        raise FixedJointsError(f"{where}: joints must be finite radians within +-{MAX_ABS_JOINT_RAD:.2f}: {q.tolist()}")
    return q


def load_goals(spec: str) -> Dict[str, np.ndarray]:
    """Parse the option and read both files -> {'left': q6, 'right': q6} (values in the order of joint_names(arm))."""
    goals: Dict[str, np.ndarray] = {}
    for arm, path in parse_spec(spec).items():
        try:
            with open(path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, ValueError) as e:
            raise FixedJointsError(f"cannot read the {arm} pose file {path}: {e}")
        goals[arm] = joints_from_doc(doc, f"{arm} pose {path}")
    return goals


def goal_dict(goals: Dict[str, np.ndarray]) -> Dict[str, float]:
    """{arm_<side>_jointN: rad} of both arms (the dual joint names; for records and the goal log)."""
    d: Dict[str, float] = {}
    for arm in ARMS:
        d.update({n: float(v) for n, v in zip(joint_names(arm), goals[arm])})
    return d


def check_run_id(run_id: str) -> None:
    if not run_id or not RUN_ID_RE.fullmatch(run_id):
        raise FixedJointsError("--run-id is required in fixed-joint mode and may contain only letters, digits, _ . -")


def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def capture_dir(root: str, arm: str, run_id: str, stamp: str) -> str:
    return os.path.join(root, f"inspect_{arm}", run_id, stamp)


def info_json(info, frame_id: str = "") -> dict:
    """wrist_info.json: exactly the fields the single-arm tool writes."""
    return {"width": int(info.width), "height": int(info.height), "k": [float(x) for x in info.k], "d": [float(x) for x in info.d],
            "p": [float(x) for x in info.p], "frame_id": frame_id or str(info.header.frame_id)}


def _atomic_json(path: str, doc) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _write_color(path: str, img) -> None:
    import cv2
    if not cv2.imwrite(path, img):
        raise OSError(f"cannot write {path}")


def _write_depth(base: str, depth: np.ndarray) -> List[str]:
    """16-bit depth (mm) -> <base>.png + <base>.npy (the single-arm tool's files)."""
    import cv2
    d = np.asarray(depth)
    if not cv2.imwrite(base + ".png", d):
        raise OSError(f"cannot write {base}.png")
    np.save(base + ".npy", d)
    return [os.path.basename(base) + ".png", os.path.basename(base) + ".npy"]


def write_wrist(root: str, arm: str, run_id: str, stamp: str, frame: dict, joints: Dict[str, float], goal6, extra: Optional[dict] = None,
                snapshot_path: str = "") -> str:
    """Write one arm's wrist capture into the single-arm layout and return the folder.  `frame` is the dict of cin_io.IO.grab()
    (color BGR uint8, depth uint16 mm, info CameraInfo, frame_id, stamps).  capture.json: run_id, source tag, the joints (single-arm
    names joint1..6 = measured at the capture) and the goal, the image status ('scene' stays 'not captured' until add_scene)."""
    check_run_id(run_id)
    out = capture_dir(root, arm, run_id, stamp)
    os.makedirs(out, exist_ok=True)
    _write_color(os.path.join(out, "wrist_color.png"), frame["color"])
    files = ["wrist_color.png"] + _write_depth(os.path.join(out, "wrist_depth"), frame["depth"])
    _atomic_json(os.path.join(out, "wrist_info.json"), info_json(frame["info"], frame.get("frame_id", "")))
    names = joint_names(arm)
    doc = {"run_id": run_id, "source": SOURCE_TAG, "arm": arm, "t_unix": time.time(),
           "joints": {f"joint{i + 1}": float(joints[n]) for i, n in enumerate(names)},
           "goal_joints": {f"joint{i + 1}": float(v) for i, v in enumerate(np.asarray(goal6, float))},
           "joints_dual_names": {n: float(joints[n]) for n in names},
           "images": {"wrist_color": {"topic": f"/arm_{arm}/wrist_camera/color/image_raw", "status": "saved", "files": files[:1],
                                      "encoding": str(frame.get("color_encoding", "")), "frame_id": str(frame.get("frame_id", ""))},
                      "wrist_depth": {"topic": f"/arm_{arm}/wrist_camera/depth/image_raw", "status": "saved", "files": files[1:],
                                      "encoding": str(frame.get("depth_encoding", ""))},
                      "wrist_info": {"topic": f"/arm_{arm}/wrist_camera/color/camera_info", "status": "saved"},
                      "scene_color": {"topic": "/camera/color/image_raw", "status": "not captured yet"},
                      "scene_depth": {"topic": "/camera/depth/image_raw", "status": "not captured yet"}},
           "color_stamp_ns": frame.get("color_stamp_ns"), "depth_stamp_ns": frame.get("depth_stamp_ns"),
           "standstill_ns": frame.get("t_stand_ns")}
    if extra:
        doc.update(extra)
    if snapshot_path and os.path.isfile(snapshot_path):
        shutil.copyfile(snapshot_path, os.path.join(out, "snapshot.json"))
        doc["snapshot"] = {"path": snapshot_path, "sha256": file_sha256(snapshot_path)}
    _atomic_json(os.path.join(out, "capture.json"), doc)
    return out


def add_scene(out: str, frame: Optional[dict], reason: str = "") -> None:
    """Add the scene frame (or the reason there is none) to a folder written by write_wrist, and update its capture.json."""
    cj = os.path.join(out, "capture.json")
    with open(cj, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if frame is None:
        for k in ("scene_color", "scene_depth"):
            doc["images"][k]["status"] = "no image"
            doc["images"][k]["reason"] = reason
    else:
        _write_color(os.path.join(out, "scene_color.png"), frame["color"])
        dfiles = _write_depth(os.path.join(out, "scene_depth"), frame["depth"])
        doc["images"]["scene_color"].update({"status": "saved", "files": ["scene_color.png"], "encoding": str(frame.get("color_encoding", "")),
                                              "frame_id": str(frame.get("frame_id", ""))})
        doc["images"]["scene_depth"].update({"status": "saved", "files": dfiles, "encoding": str(frame.get("depth_encoding", ""))})
        doc["scene_color_stamp_ns"] = frame.get("color_stamp_ns")
    _atomic_json(cj, doc)
