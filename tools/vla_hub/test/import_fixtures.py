"""Small synthetic model archives for the Add a model tests (the real ones are 12 GB; the tests never read them)."""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import yaml

LO = [-1.0, -0.5, 0.0123456, -2.0, -1.55612345, -0.3]
HI = [1.3688999, 0.9, 2.0, 1.0, 1.0, 0.77777]


def conf_dict(video=("head", "wrist_right"), state=("eef_9d", "single_arm"), action=("eef_9d", "single_arm"), deltas=tuple(range(0, 32, 2)),
              horizon=40, eef=True, dataset="train_set_x"):
    ac = [{"rep": "RELATIVE", "type": "EEF", "format": "XYZ_ROT6D", "state_key": "eef_9d"},
          {"rep": "RELATIVE", "type": "NON_EEF", "format": "DEFAULT", "state_key": "single_arm"}] if eef else None
    return {"data": {"datasets": [{"dataset_paths": [f"/work/{dataset}"]}],
                     "modality_configs": {"new_embodiment": {"video": {"modality_keys": list(video)}, "state": {"modality_keys": list(state)},
                                                             "action": {"modality_keys": list(action), "delta_indices": list(deltas), "action_configs": ac},
                                                             "language": {"modality_keys": ["annotation.human.task_description"]}}}},
            "model": {"action_horizon": horizon}, "max_steps": 6000}


def stats_dict(lo=LO, hi=HI, key="single_arm"):
    return {"new_embodiment": {"action": {key: {"min": list(lo), "max": list(hi), "mean": [0] * 6, "std": [1] * 6},
                                          "eef_9d": {"min": [0.0] * 9, "max": [1.0] * 9}}, "state": {}},
            "other_embodiment": {"action": {}}}


def _add(tf: tarfile.TarFile, name: str, data: bytes | None = None, *, type_=tarfile.REGTYPE, linkname="", mode=0o644):
    ti = tarfile.TarInfo(name)
    ti.type, ti.mode, ti.linkname = type_, mode, linkname
    ti.mtime = 1_790_000_000
    if type_ == tarfile.REGTYPE:
        ti.size = len(data or b"")
        tf.addfile(ti, io.BytesIO(data or b""))
    else:
        tf.addfile(ti)


def make_archive(path: Path, *, top="some_top", step=6000, conf=None, stats="default", shards=2, skip_shard=False, extras=True, gz=False,
                 extra_members=(), no_checkpoint=False, second_top=False, weights_bytes=1000, no_index=False, extra_script=b"print('tested')\n",
                 steps=None) -> Path:
    """A archive like the colleague's: ``<top>/checkpoint-N/{config.json, statistics.json, model-*.safetensors, experiment_cfg/conf.yaml,
    ...}`` plus small files at the top level.  ``extra_members``: [(name, bytes | None, type, linkname)] added as they are (``..`` and
    absolute names are possible: this writes the TarInfo name verbatim)."""
    conf = conf if conf is not None else conf_dict()
    stats = stats_dict() if stats == "default" else stats
    tops = [top] + ([top + "_second"] if second_top else [])
    mode = "w:gz" if gz else "w"
    with tarfile.open(path, mode) as tf:
        if not no_checkpoint:
            for t in tops:
                for s in (steps or [step]):
                    d = f"{t}/checkpoint-{s}"
                    _add(tf, d, type_=tarfile.DIRTYPE, mode=0o755)
                    _add(tf, f"{d}/config.json", json.dumps({"model_type": "gr00t"}).encode())
                    _add(tf, f"{d}/experiment_cfg", type_=tarfile.DIRTYPE, mode=0o755)
                    _add(tf, f"{d}/experiment_cfg/conf.yaml", yaml.safe_dump(conf).encode())
                    if stats is not None:
                        _add(tf, f"{d}/statistics.json", json.dumps(stats).encode())
                    _add(tf, f"{d}/trainer_state.json", json.dumps({"global_step": s, "max_steps": s, "log_history": []}).encode())
                    _add(tf, f"{d}/wandb_config.json", json.dumps({"run_id": "r"}).encode())
                    names = [f"model-{i + 1:05d}-of-{shards:05d}.safetensors" for i in range(shards)]
                    wm = {f"layer{i}": n for i, n in enumerate(names)}
                    if not no_index:
                        _add(tf, f"{d}/model.safetensors.index.json", json.dumps({"metadata": {}, "weight_map": wm}).encode())
                    for i, n in enumerate(names):
                        if skip_shard and i == shards - 1:
                            continue
                        _add(tf, f"{d}/{n}", bytes([65 + i]) * weights_bytes)
        if extras:
            _add(tf, f"{top}/gr00t_real_infer.py", extra_script)
            _add(tf, f"{top}/inference_instruction.txt", b"open the front flap of the box\nand then the others\n")
            _add(tf, f"{top}/big.bin", b"\x00" * 2_000_000)               # > 1 MB: not an extra file
        for name, data, type_, linkname in extra_members:
            _add(tf, name, data, type_=type_, linkname=linkname)
    return path


def install_checkpoint(groot_home: Path, name: str, *, step=6000, conf=None, stats="default", shards=1):
    """A model that is 'on the drive' already (what the colleague / the lead put there by hand)."""
    d = groot_home / "checkpoints" / name / f"checkpoint-{step}"
    (d / "experiment_cfg").mkdir(parents=True)
    conf = conf if conf is not None else conf_dict()
    (d / "config.json").write_text("{}")
    (d / "experiment_cfg" / "conf.yaml").write_text(yaml.safe_dump(conf))
    if stats is not None:
        (d / "statistics.json").write_text(json.dumps(stats_dict() if stats == "default" else stats))
    (d / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": step, "log_history": []}))
    for i in range(shards):
        (d / f"model-{i + 1:05d}-of-{shards:05d}.safetensors").write_bytes(b"w" * 100)
    return d


def make_bare_archive(path: Path, *, top="gr00t_infer_x", conf=None, max_steps=20000, trainer_step=None, numbered=(), extra_members=(), weights_bytes=1000,
                      shards=2, with_conf_steps=True) -> Path:
    """The layout of a colleague's inference bundle: ``<top>/checkpoint/{config.json, statistics.json, ..., experiment_cfg/conf.yaml}`` (a folder
    without a step number) plus README / scripts / source files around it.  ``trainer_step``: write a trainer_state.json with that global_step;
    ``numbered``: also add ``<top>/checkpoint-N/`` folders (a layout that is refused); ``with_conf_steps=False``: conf.yaml without max_steps."""
    conf = dict(conf if conf is not None else conf_dict())
    if with_conf_steps:
        conf["max_steps"] = max_steps
    else:
        conf.pop("max_steps", None)
    stats = stats_dict()
    with tarfile.open(path, "w") as tf:
        _add(tf, f"{top}/README.md", b"use checkpoint-20000\n")
        _add(tf, f"{top}/run_server.sh", b"#!/bin/sh\necho hi\n", mode=0o755)
        _add(tf, f"{top}/Isaac-GR00T/setup.py", b"print(1)\n")
        _add(tf, f"{top}/Isaac-GR00T/link", type_=tarfile.SYMTYPE, linkname="/etc/passwd")
        for d in [f"{top}/checkpoint"] + [f"{top}/checkpoint-{n}" for n in numbered]:
            _add(tf, d, type_=tarfile.DIRTYPE, mode=0o755)
            _add(tf, f"{d}/config.json", json.dumps({"model_type": "gr00t"}).encode())
            _add(tf, f"{d}/experiment_cfg", type_=tarfile.DIRTYPE, mode=0o755)
            _add(tf, f"{d}/experiment_cfg/conf.yaml", yaml.safe_dump(conf).encode())
            _add(tf, f"{d}/statistics.json", json.dumps(stats).encode())
            _add(tf, f"{d}/embodiment_id.json", b"{}")
            if trainer_step is not None:
                _add(tf, f"{d}/trainer_state.json", json.dumps({"global_step": trainer_step, "log_history": []}).encode())
            names = [f"model-{i + 1:05d}-of-{shards:05d}.safetensors" for i in range(shards)]
            _add(tf, f"{d}/model.safetensors.index.json", json.dumps({"metadata": {}, "weight_map": {f"l{i}": n for i, n in enumerate(names)}}).encode())
            for i, n in enumerate(names):
                _add(tf, f"{d}/{n}", bytes([65 + i]) * weights_bytes)
        for name, data, type_, linkname in extra_members:
            _add(tf, name, data, type_=type_, linkname=linkname)
    return path
