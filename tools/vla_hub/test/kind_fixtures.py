"""Small synthetic archives of the other kinds of model (LeRobot / ACT, DiT) for the Add a model tests, as zip and tar (the real ones are hundreds of MB)."""
from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

ACT_CONFIG = {"type": "act", "n_obs_steps": 1, "chunk_size": 100, "n_action_steps": 100,
              "input_features": {"observation.state": {"type": "STATE", "shape": [14]},
                                 "observation.images.head": {"type": "VISUAL", "shape": [3, 480, 640]},
                                 "observation.images.wrist_right": {"type": "VISUAL", "shape": [3, 480, 640]},
                                 "observation.images.knife_left": {"type": "VISUAL", "shape": [3, 480, 640]}},
              "output_features": {"action": {"type": "ACTION", "shape": [14]}}}
ACT_TRAIN = {"steps": 100000, "batch_size": 8, "dataset": {"repo_id": "local/thor_all", "root": "/home/someone/merged/thor_all", "image_transforms": {"enable": True}}}
MODEL_INFO = {"fps": 30, "robot_type": "igus_rebel_dual_arm_real",
              "features": {"observation.state": {"shape": [14], "names": [f"j{i}" for i in range(14)]}, "action": {"shape": [14]}}}
DIT_ARGS = {"data": "/home/u/Datasets/wp_fast_3cams", "cameras": "head,wrist_left,wrist_right", "steps": 30000, "batch_size": 64, "horizon": 16, "exec_steps": 8,
            "lr": 0.0001, "urdf": "/home/u/rig.urdf"}


def act_files(top="thor_act", steps=("model_100k", "model_040k"), weights=b"W" * 5000, readme=True, config=None, train=None):
    out = {}
    for s in steps:
        d = f"{top}/{s}" if top else s
        out[f"{d}/config.json"] = json.dumps(config or ACT_CONFIG).encode()
        out[f"{d}/train_config.json"] = json.dumps(train or ACT_TRAIN).encode()
        out[f"{d}/model.safetensors"] = weights
        out[f"{d}/policy_preprocessor.json"] = b"{}"
    if readme:
        pre = f"{top}/" if top else ""
        out[f"{pre}README.txt"] = b"How to run this ACT model: python3 run_act_inference.py\n"
        out[f"{pre}model_info.json"] = json.dumps(MODEL_INFO).encode()
        out[f"{pre}run_act_inference.py"] = b"print('never run by the hub')\n"
    return out


def dit_files(top="dit_deploy", step="full", pts=1, args=None):
    d = f"{top}/{step}"
    out = {f"{d}/args.json": json.dumps(args or DIT_ARGS).encode(), f"{d}/assets/deploy_meta.json": b"{}", f"{d}/assets/ref_head.jpg": b"\xff\xd8" * 20}
    for i in range(pts):
        out[f"{d}/ckpt_best{i or ''}.pt"] = b"P" * 3000
    return out


def write_zip(path: Path, files: dict, extra=()) -> Path:
    """``files``: {name: bytes}; ``extra``: [ZipInfo-or-name, data] pairs written as they are (own names / attributes)."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for n, d in files.items():
            zf.writestr(n, d)
        for info, data in extra:
            zf.writestr(info, data)
    return path


def write_tar(path: Path, files: dict, gz=False) -> Path:
    with tarfile.open(path, "w:gz" if gz else "w") as tf:
        for n, d in files.items():
            ti = tarfile.TarInfo(n)
            ti.size = len(d)
            ti.mtime = 1_790_000_000
            tf.addfile(ti, io.BytesIO(d))
    return path
