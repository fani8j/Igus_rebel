"""Test-side synthetic scene helpers: real data files + the library renderer (side_cut_vision.synthcam)."""
from __future__ import annotations

import os

from side_cut_vision import synthcam
from side_cut_vision.calib import load_hand_eye
from side_cut_vision.camera import CameraModel
from side_cut_vision.model import ArmModel, build_arm_model, load_snapshot
from side_cut_vision.synthcam import (SceneSpec, Carton, TCP_IN_TOOL0, LINK6_TO_TOOL0_Z, render,  # noqa: F401
                                      tip_in_link6)

DATA = os.path.join(os.path.dirname(__file__), "data")
CAMERA_INFO = os.path.join(DATA, "camera_info_left_305.json")
SNAPSHOT = os.path.join(DATA, "snapshot_20261020_122458.json")
HANDEYE = os.path.join(DATA, "handeye_left_20261013.yaml")


def load_camera() -> CameraModel:
    return CameraModel.from_json(CAMERA_INFO)


def load_arm(arm: str = "left") -> ArmModel:
    return build_arm_model(load_snapshot(SNAPSHOT), arm)


def approach_pose(arm: ArmModel, **kw):
    return synthcam.approach_pose(arm, load_hand_eye(HANDEYE), **kw)


# ---- the real side-cut approach stop pose (mock record scan_results/left_approach_20261111, 2026-11-11):
# tip 8.4 mm in front of the face, 7.5 mm below the top, camera looking along the face normal
APPROACH_SNAPSHOT = os.path.join(DATA, "snapshot_left_approach_20261111.json")
APPROACH_POSE = os.path.join(DATA, "left_approach_20261111_pose.json")


def load_approach_stop():
    """(camera, left ArmModel of the stop-pose snapshot, T_world_optical, tip_world)."""
    import json
    import numpy as np
    arm = build_arm_model(load_snapshot(APPROACH_SNAPSHOT), "left")
    with open(APPROACH_POSE) as f:
        p = json.load(f)
    return load_camera(), arm, np.array(p["T_world_optical"]), np.array(p["T_world_tip"])[:3, 3]


# ---- the real 2026-11-15 side-cut approach LOOK (left arm alone, base_link): the camera looks horizontally
# into the printed side face; the top face is grazing. Cropped copy (u >= 480) with its tool mask.
REAL_LOOK = os.path.join(DATA, "left_look_20261115")


def load_real_look():
    """(camera, left ArmModel, T_world_optical, tip_world, tool_mask) of the 2026-11-15 real LOOK record."""
    import json
    import cv2
    import numpy as np
    with open(os.path.join(REAL_LOOK, "T_world_optical.json")) as f:
        T = np.array(json.load(f)["T"])
    with open(os.path.join(REAL_LOOK, "T_world_tip.json")) as f:
        tip = np.array(json.load(f)["T"])[:3, 3]
    cam = CameraModel.from_json(os.path.join(REAL_LOOK, "camera_info.json"))
    arm = build_arm_model(load_snapshot(os.path.join(REAL_LOOK, "snapshot.json")), "left")
    mask = cv2.imread(os.path.join(REAL_LOOK, "tool_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    return cam, arm, T, tip, mask
