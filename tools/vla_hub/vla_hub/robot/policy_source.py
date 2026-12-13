"""What a MODEL RUN needs from its mock-camera source (a dataset episode) and from the rollout config's cameras: pure json / yaml, no numpy, no
ROS (the manager and the API import it).

The mock stack has no cameras: a played-back dataset episode supplies them (``dataset_camera_player``).  A model needs the camera KEYS its
config lists (``cameras:`` slots: head / wrist_right / wrist_left ...) and the controlled ARM's six joints; an episode that lacks one of them is
refused with a plain text before anything starts (the models with no linked dataset, e.g. the EEF models, let the operator pick any dataset).

``fit`` configs (``preprocess.mode opencv_fit``, the EEF models): the cameras publish the dataset's OWN frame size (what a real camera of
that dataset delivers) so that the configured ``preprocess.fit`` (refuse | crop | stretch) judges the real aspect; the other configs keep the
resize to ``cameras.<slot>.expected_size`` (the camera sizes of the real cell).
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def video_name(key: str) -> str:
    return key.split("observation.images.", 1)[-1]


def pick_video_key(slot: str, keys: list, arm: str):
    """The dataset video that feeds a camera SLOT of the rollout config: ``head`` -> head; a ``wrist*`` slot -> the controlled arm's own
    wrist video first (the right-arm checkpoints were trained with the right gripper camera in the ``wrist_left`` slot)."""
    names = {video_name(k): k for k in keys}
    side = "right" if str(arm).endswith("right") else "left"
    if slot.startswith("wrist"):
        cand = [f"wrist_{side}", slot, "wrist"]
    elif slot == "head":
        cand = ["head", "front", "scene"]
    else:
        cand = [slot]
    for c in cand:
        if c in names:
            return names[c]
    return None


def rollout_cameras(config_path) -> dict:
    """{slot: {"topic", "expected_size": (w, h)}} of a rollout config, and whether it uses ``fit`` (preprocess.mode opencv_fit)."""
    import yaml
    d = yaml.safe_load(Path(config_path).read_text()) or {}
    cams = {}
    for n, c in (d.get("cameras") or {}).items():
        cams[str(n)] = {"topic": str(c["topic"]), "expected_size": (int(c["expected_size"][0]), int(c["expected_size"][1]))}
    backend = (d.get("policy") or {}).get("backend", "groot")
    return {"cameras": cams, "fit": backend == "groot" and (d.get("preprocess") or {}).get("mode") == "opencv_fit"}


def dataset_info(dataset_dir) -> dict | None:
    try:
        with open(os.path.join(str(Path(dataset_dir).expanduser()), "meta", "info.json"), "r", encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def source_check(dataset_dir, arm: str, cameras: dict) -> dict:
    """-> {"problems": [text, ...], "sizes": {slot: (w, h)} (the dataset's own frame size), "video_keys": {slot: key}, "dataset_videos": [...]}.
    Problems: unreadable dataset, the arm's joint1..6 missing from the state, a camera slot with no matching video."""
    out = {"problems": [], "sizes": {}, "video_keys": {}, "dataset_videos": []}
    name = Path(str(dataset_dir)).name
    info = dataset_info(dataset_dir)
    if info is None or not isinstance(info.get("features"), dict):
        out["problems"].append(f"dataset {name}: meta/info.json is missing or unreadable")
        return out
    feats = info["features"]
    names = (feats.get("observation.state") or {}).get("names") or []
    want = [f"{arm}_joint{i}" for i in range(1, 7)]
    if not all(w in names for w in want):
        have = sorted({str(n).rsplit("_joint", 1)[0] for n in names if "_joint" in str(n)})
        out["problems"].append(f"dataset {name} has no state for the {arm} joints {want[0]}..{want[-1]} (it has: {', '.join(have) or 'none'}): "
                               f"the mock cameras and the start pose must come from an episode of the same arm")
    vkeys = [k for k in feats if k.startswith("observation.images.")]
    out["dataset_videos"] = [video_name(k) for k in vkeys]
    missing = []
    for slot in cameras:
        k = pick_video_key(slot, vkeys, arm)
        if k is None:
            missing.append(slot)
            continue
        out["video_keys"][slot] = video_name(k)
        sh = feats[k].get("shape")
        meta = feats[k].get("info") or {}
        try:
            h, w = (int(sh[0]), int(sh[1])) if isinstance(sh, (list, tuple)) and len(sh) >= 2 else (int(meta["video.height"]), int(meta["video.width"]))
            out["sizes"][slot] = (w, h)
        except (KeyError, TypeError, ValueError):
            pass
    if missing:
        out["problems"].append(f"dataset {name} has no camera for {', '.join(repr(s) for s in missing)}: the rollout config needs the camera "
                               f"keys {sorted(cameras)} and the dataset has {', '.join(out['dataset_videos']) or 'no videos'}: pick an episode "
                               f"that has them (the mock cameras play back its videos)")
    return out
