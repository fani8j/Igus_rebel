"""Builders for tiny on-disk fixtures that mimic the real drive layout (no drive needed)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

SHA_A = "a" * 64
SHA_B = "b" * 64


def _w(path: Path, text: str | bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text)
    return path


def _wj(path: Path, obj):
    return _w(path, json.dumps(obj))


def arm_names(n_states: int):
    if n_states == 14:
        return ([f"arm_left_joint{i}" for i in range(1, 7)] + ["arm_left_gripper"]
                + [f"arm_right_joint{i}" for i in range(1, 7)] + ["arm_right_gripper"])
    return [f"arm_right_joint{i}" for i in range(1, 7)]


def _states(n: int, d: int, seed: int):
    t = np.linspace(0, 1, n)[:, None]
    s = np.zeros((n, d))
    if d == 14:
        s[:, 7:13] = 0.1 * (seed + 1) * t * np.arange(1, 7)[None, :]
    else:
        s[:, 0:6] = 0.1 * (seed + 1) * t * np.arange(1, 7)[None, :]
    return s


def make_v3_dataset(root: Path, name: str, lengths=(40, 25), n_states=14, sources=None, preprocess=None, augment=None,
                    task="open the flap", cams=("head", "wrist_right"), source_episodes_file=True, fps=30) -> Path:
    """LeRobot v3.0: every episode in data/file-000.parquet, all episodes of a camera share one mp4 (placeholder bytes)."""
    ds = root / name
    names = arm_names(n_states)
    feats = {"observation.state": {"dtype": "float32", "shape": [n_states], "names": names},
             "action": {"dtype": "float32", "shape": [n_states], "names": names}}
    for c in cams:
        feats[f"observation.images.{c}"] = {"dtype": "video", "shape": [48, 64, 3], "names": ["height", "width", "channels"],
                                            "info": {"video.height": 48, "video.width": 64, "video.codec": "h264", "video.fps": fps}}
    info = {"codebase_version": "v3.0", "robot_type": "fixture_robot", "total_episodes": len(lengths), "total_frames": sum(lengths),
            "total_tasks": 1, "fps": fps, "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4", "features": feats}
    _wj(ds / "meta" / "info.json", info)
    st, ac, ts, fi, ei, ix = [], [], [], [], [], []
    rows = []
    off = 0
    t0 = 0.0
    for e, n in enumerate(lengths):
        s = _states(n, n_states, e)
        st += s.tolist()
        ac += (s + 0.01).tolist()
        ts += (np.arange(n) / fps).tolist()
        fi += list(range(n))
        ei += [e] * n
        ix += list(range(off, off + n))
        row = {"episode_index": e, "tasks": [task], "length": n, "data/chunk_index": 0, "data/file_index": 0,
               "dataset_from_index": off, "dataset_to_index": off + n}
        for c in cams:
            k = f"videos/observation.images.{c}"
            row[f"{k}/chunk_index"], row[f"{k}/file_index"] = 0, 0
            row[f"{k}/from_timestamp"], row[f"{k}/to_timestamp"] = t0, t0 + n / fps
        rows.append(row)
        off += n
        t0 += n / fps
    tbl = pa.table({"observation.state": pa.array(st, pa.list_(pa.float32())), "action": pa.array(ac, pa.list_(pa.float32())),
                    "timestamp": pa.array(ts, pa.float32()), "frame_index": pa.array(fi, pa.int64()),
                    "episode_index": pa.array(ei, pa.int64()), "index": pa.array(ix, pa.int64()),
                    "task_index": pa.array([0] * len(ix), pa.int64())})
    (ds / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, ds / "data" / "chunk-000" / "file-000.parquet")
    (ds / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), ds / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    for c in cams:
        _w(ds / "videos" / f"observation.images.{c}" / "chunk-000" / "file-000.mp4", b"\x00\x00\x00\x18ftypmp42")
    if sources and source_episodes_file:
        _wj(ds / "meta" / "source_episodes.json",
            [{"episode_index": i, "source": s, "source_path": "/somewhere/raw"} for i, s in enumerate(sources)])
    if preprocess:
        _wj(ds / "PREPROCESS.json", preprocess)
    if augment:
        _wj(ds / "AUGMENT.json", augment)
    return ds


def make_v2_dataset(root: Path, name: str, lengths=(30, 20), sources=("real_0000", "real_0001"), cams=("head",), fps=30) -> Path:
    ds = root / name
    names = arm_names(6)
    feats = {"observation.state": {"dtype": "float32", "shape": [6], "names": names},
             "action": {"dtype": "float32", "shape": [6], "names": names}}
    for c in cams:
        feats[f"observation.images.{c}"] = {"dtype": "video", "shape": [48, 64, 3],
                                            "info": {"video.height": 48, "video.width": 64, "video.codec": "h264"}}
    info = {"codebase_version": "v2.1", "robot_type": "fixture_rig_arm_right", "total_episodes": len(lengths),
            "total_frames": sum(lengths), "fps": fps, "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4", "features": feats}
    _wj(ds / "meta" / "info.json", info)
    lines = []
    for e, n in enumerate(lengths):
        s = _states(n, 6, e)
        tbl = pa.table({"observation.state": pa.array(s.tolist(), pa.list_(pa.float32())),
                        "action": pa.array((s + 0.01).tolist(), pa.list_(pa.float32())),
                        "timestamp": pa.array((np.arange(n) / fps).tolist(), pa.float32()),
                        "frame_index": pa.array(list(range(n)), pa.int64()), "episode_index": pa.array([e] * n, pa.int64())})
        (ds / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl, ds / "data" / "chunk-000" / f"episode_{e:06d}.parquet")
        for c in cams:
            _w(ds / "videos" / "chunk-000" / f"observation.images.{c}" / f"episode_{e:06d}.mp4", b"\x00\x00\x00\x18ftypmp42")
        lines.append(json.dumps({"episode_index": e, "tasks": ["open the flap"], "length": n, "source": sources[e]}))
    _w(ds / "meta" / "episodes.jsonl", "\n".join(lines) + "\n")
    return ds


# ------------------------------------------------------------------------------------------------------ TurboVLA
def _analysis(step, ratio, with_groups=False):
    all_ = {"frames": 100, "model_mae_rad": 0.05 * ratio, "hold_mae_rad": 0.05, "model_over_hold": ratio, "cosine_median": 0.8,
            "cosine_share_below_0": 0.1, "first_step_deg_median": 3.0,
            "gates": {"first_step_pass": 0.9, "target_step_pass": 0.7, "both_pass": 0.69,
                      "limits_rad": {"first_step": 0.15, "target_step": 0.1}}}
    obj = {"file": f"/x/eval/steps_{step}_predictions.npz", "arm": "right", "all": all_,
           "per_episode": {"0": dict(all_, model_over_hold=ratio + 0.1), "1": dict(all_, model_over_hold=ratio - 0.1)}}
    if with_groups:
        obj["groups"] = {"front": dict(all_)}
    return [obj]


def make_turbovla_run(tv_home: Path, set_path: str, run_id: str, train, heldout, source_dataset=None, ratios=None,
                      arm="right", steps=(2000, 10000), eval_summary_only=False, no_eval=False) -> Path:
    """``<tv_home>/<set_path>/runs/<run_id>`` (set_path may be nested, e.g. 'setB/variant')."""
    set_root = tv_home / set_path
    run = set_root / "runs" / run_id
    _wj(run / "launch-plan.json", {"config": {"run_id": run_id, "seed": 42, "trainer": {"max_steps": steps[-1], "lr": 1e-4}}})
    split = {"schema": "turbovla.compal.mocap-training-import.v1", "source": "/b/bundle", "optimization_episodes": list(train),
             "evaluation_episodes": list(heldout), "action_calibration_episodes": list(train) + list(heldout),
             "channel_placement": {"arm": arm}}
    if source_dataset:
        split["camera_mapping"] = {"source_dataset": source_dataset}
    _wj(run / "split.json", split)
    _wj(run / "progress.json", {"phase": "complete", "optimizer_step": steps[-1], "max_steps": steps[-1]})
    _w(run / "summary.jsonl", "".join(json.dumps({"steps": s}) + "\n" for s in steps))
    _w(run / "metrics.jsonl", "".join(json.dumps({"step": i, "action_dit_loss": 1.0 / (i + 1)}) + "\n" for i in range(1, 51))
       + json.dumps({"step": 51, "action_dit_loss": 0.01, "validation_l1": 0.02}) + "\n")
    for s in steps:
        _wj(run / "evaluations" / f"steps_{s}.json", {"schema": "turbovla.compal.mocap-validation.v1", "step": s, "weights": "ema",
                                                      "complete_validation_frames": 100, "left6_mae_rad": 1e-9, "right6_mae_rad": 0.05,
                                                      "normalized_l1_full14": 0.02})
        for ema in (False, True):
            _w(run / "checkpoints" / f"steps_{s}{'_ema' if ema else ''}_pytorch_model.pt", b"x" * 64)
    if not no_eval:
        ev = set_root / "eval" / f"{run_id}-heldout"
        names = list(heldout)
        _wj(ev / "report.json", {"schema": "turbovla.compal.validation-errors.v1", "run": str(run), "active_arm": arm, "frames": 100,
                                 "episodes": [{"id": n, "episode_index": i} for i, n in enumerate(names)],
                                 "baseline_hold_current_state": {"all_valid_targets": {"mae_rad": 0.05}}})
        if eval_summary_only:
            for s in steps:
                _wj(ev / f"steps_{s}_summary.json", {"all_valid_targets": {"mae_rad": 0.08}, "step": s})
        else:
            for s, r in zip(steps, ratios or [1.5, 1.2]):
                _wj(ev / f"analysis_{s}.json", _analysis(s, r, with_groups=True))
            _wj(ev / "analysis_still0.05.json", _analysis(steps[-1], 9.9))       # a variant: must not win `best`
    return run


# --------------------------------------------------------------------------------------------------------- GR00T
def make_groot_checkpoint(groot_home: Path, name: str, step=100, variant=None, wrist="wrist_right", train_ds="gr00t_ds_copy", eef=False):
    base = groot_home / "checkpoints" / name
    ck = (base / variant if variant else base) / f"checkpoint-{step}"
    _wj(ck / "config.json", {"model_type": "x"})
    _wj(ck / "trainer_state.json", {"global_step": step, "max_steps": step, "epoch": 1.0,
                                    "log_history": [{"step": i, "loss": 1.0 / i, "grad_norm": 1.0} for i in range(10, step + 1, 10)]})
    _w(ck / "model-00001-of-00001.safetensors", b"y" * 100)
    _w(ck / "experiment_cfg" / "conf.yaml", yaml.safe_dump({
        "data": {"datasets": [{"dataset_paths": [f"/work/x/{train_ds}"]}],
                 "modality_configs": {"new_embodiment": {"video": {"modality_keys": ["head", wrist]},
                                                         "state": {"modality_keys": ["eef_9d", "single_arm"] if eef else ["single_arm"]},
                                                         "action": {"modality_keys": ["eef_9d", "single_arm"] if eef else ["single_arm"],
                                                                    "action_configs": ([{"rep": "RELATIVE", "type": "EEF", "format": "XYZ_ROT6D", "state_key": "eef_9d"},
                                                                                        {"rep": "RELATIVE", "type": "NON_EEF", "format": "DEFAULT", "state_key": "single_arm"}]
                                                                                       if eef else [{"rep": "RELATIVE", "type": "NON_EEF", "format": "DEFAULT"}])}}}},
        "model": {"action_horizon": 16}}))
    _wj(ck / "wandb_config.json", {"run_id": name + "_run"})
    return ck


def make_offline_json(path: Path, ratio=0.4, args_text=None):
    d = {"summary": {"all": {"n": 10, "mae": 0.02 * ratio, "mae_hold": 0.02, "ratio_vs_hold": ratio, "cos_median": 0.9,
                             "first_median": 0.01, "latency_ms_median": 70.0, "pass_first_0.05_jump_0.1": 1.0},
                     "oct29": {"n": 5, "mae": 0.01, "mae_hold": 0.02, "ratio_vs_hold": 0.5}}, "rows": []}
    if args_text:
        d["args"] = {"note": args_text}
    _wj(path, d)


# ----------------------------------------------------------------------------------------------------- run folders
def write_rollout(run_dir: Path, n=5, end=True, mode="execute", sha=None, config_name="rollout_config_x.yaml", refuse_at=None,
                  joints=("arm_right_joint1", "arm_right_joint2", "arm_right_joint3", "arm_right_joint4", "arm_right_joint5", "arm_right_joint6"),
                  images=False, t0=1_790_000_000.0, backend="groot", end_code=0, garbage=False, empty=False):
    run_dir.mkdir(parents=True, exist_ok=True)
    if empty:
        (run_dir / "queries.jsonl").write_text("")
        return run_dir
    cfg = {"policy": {"backend": backend}, "server": {"expect_checkpoint_sha256": sha}, "instruction": "open the flap",
           "ros": {"joints": list(joints)}, "gates": {"first_step_max_rad": 0.05}, "training_range": {"min": [0] * 6, "max": [1] * 6},
           "model": {"fps": 15.0}, "_path": f"/repo/tools/groot_inference/{config_name}"}
    lines = [json.dumps({"type": "meta", "t_iso": "2026-11-10T10:00:00.000", "mode": mode, "argv": ["x.py"], "config": cfg})]
    if garbage:
        lines.append("{this is not json")
    lines.append(json.dumps({"type": "server_modality", "info": {"backend": backend}, "problems": []}))
    for i in range(1, n + 1):
        refused = refuse_at == i
        gates = [{"name": "shape", "ok": True, "detail": "ok"},
                 {"name": "first_step", "ok": not refused, "detail": "too far" if refused else "ok"}]
        lines.append(json.dumps({"type": "query", "idx": i, "t_wall": t0 + i * 0.5, "t_iso": "2026-11-10T10:00:01", "mode": mode,
                                 "state": [0.01 * i * j for j in range(1, 7)], "latency_ms": 70.0 + i, "gates": gates,
                                 "verdict": "refuse" if refused else "pass", "sent": not refused and mode == "execute"}))
        if images:
            img = run_dir / "images"
            img.mkdir(exist_ok=True)
            (img / f"q{i:05d}_head.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    if end:
        lines.append(json.dumps({"type": "end", "code": end_code, "reason": "max_steps reached" if end_code == 0 else "refuse: first_step",
                                 "abnormal": end_code != 0, "counts": {"queries": n}, "t_iso": "2026-11-10T10:00:30.000"}))
    (run_dir / "queries.jsonl").write_text("\n".join(lines) + "\n")
    return run_dir


def write_bag(d: Path, nanos=1_790_000_000_000_000_000):
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.yaml").write_text(yaml.safe_dump({"rosbag2_bagfile_information": {
        "duration": {"nanoseconds": 9_000_000_000}, "starting_time": {"nanoseconds_since_epoch": nanos}, "message_count": 12,
        "topics_with_message_count": [{"topic_metadata": {"name": "/a"}, "message_count": 6}]}}))
    (d / "x_0.db3").write_bytes(b"db")


def write_real_infer(path: Path, n=4, execute=True, model_type="clean", goal_onehot=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"args": {"model_type": model_type, "goal_sequence": "LidFront,LidBack", "instruction": None, "execute": execute,
                                  "arm_prefix": "arm_right_", "fps": 15.0, **({"goal_onehot": goal_onehot} if goal_onehot is not None else {})}})]
    for i in range(1, n + 1):
        lines.append(json.dumps({"n": i, "stage": 0, "goal": "all", "steps": 8 * (i - 1), "inf_ms": 100 + i,
                                 "q": [0.1 * i] * 6, "chunk": [[0.0] * 6], "eef_gap_cm": 1.0}))
    path.write_text("\n".join(lines) + "\n")


def write_replay_record(store: Path, rid: str, source_run="20261110_100000", status="completed"):
    d = store / "runs" / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "video").mkdir(exist_ok=True)
    (d / "video" / "head.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (d / "joints.csv").write_text("t,arm_right_joint1,arm_right_joint2\n" + "\n".join(f"{i * 0.1:.2f},{i * 0.01},{i * 0.02}" for i in range(30)) + "\n")
    (d / "log.txt").write_text("log")
    rec = {"schema": "vla_hub.run/v1", "id": rid, "kind": "replay", "target": "mock", "arm": "arm_right",
           "source": {"type": "run", "run_path": f"/x/runs/{source_run}", "signal": "state"},
           "started_iso": "2026-11-11T09:00:00", "ended_iso": "2026-11-11T09:00:03", "status": status, "reason": "done", "exit_code": 0,
           "replay": {"duration_s": 3.0, "worst_track_err_deg": 0.5, "final_err_deg": 0.1},
           "files": {"joint_log": "joints.csv", "log": "log.txt", "videos": {"head": "video/head.mp4"}}}
    (d / "run.json").write_text(json.dumps(rec))
    return d


# ------------------------------------------------------------------------------------------------------- the world
@dataclass
class World:
    root: Path
    drive: Path
    datasets: Path
    tv: Path
    groot: Path
    runs: Path
    repo: Path
    store: Path
    seed: Path

    def config(self, **over):
        from vla_hub.config import Config
        c = Config(drive_root=str(self.drive), datasets_roots=[str(self.datasets)], turbovla_home=str(self.tv),
                   groot_home=str(self.groot), rollout_runs_dirs=[str(self.runs)],
                   real_infer_log_globs=[str(self.groot / "inference_code_*" / "*" / "real_infer_logs")],
                   repo_root=str(self.repo), store_dir=str(self.store), seed_file=str(self.seed), memo_ttl_s=0.0, cut_ui_url_file="", recorded_run_roots=[])      # tests never read the real ~/.cache link file
        for k, v in over.items():
            setattr(c, k, v)
        return c


CLEAN_SOURCES = ["mocap_a_ep000", "mocap_a_ep001"]


def build_world(root: Path) -> World:
    drive = root / "drive"
    w = World(root, drive, drive / "datasets", drive / "turbovla", drive / "groot", drive / "groot" / "runs", root / "repo",
              root / "store", root / "seed.yaml")
    # datasets: clean + augmented decoy (same source names), v2.1 raw, nested raw set, non-dataset folder
    make_v3_dataset(w.datasets, "ds_clean", sources=CLEAN_SOURCES, preprocess={"source_root": str(w.datasets / "raw_set"),
                                                                              "created": "2026-10-31", "parameters": {"arm": "arm_right"}})
    make_v3_dataset(w.datasets, "ds_aug", sources=CLEAN_SOURCES, augment={"tool": "aug.py", "source_dataset": str(w.datasets / "ds_clean"),
                                                                         "created": "2026-11-01"})
    make_v3_dataset(w.datasets, "ds6", lengths=(30,), n_states=6, sources=None)
    make_v2_dataset(w.datasets, "raw_v21")
    make_v3_dataset(w.datasets / "raw_set", "rec_a", lengths=(20, 20))
    (w.datasets / "masks_folder").mkdir(parents=True)
    (w.datasets / "masks_folder" / "index.json").write_text("{}")
    make_v3_dataset(w.datasets, "_scratch_x", lengths=(10,))
    # TurboVLA: runA linked by source_dataset, runB (nested set) by episode-name overlap, runC without any eval
    make_turbovla_run(w.tv, "setA", "runA-10k", ["mocap_a_ep000__bg1", "mocap_a_ep001"], ["mocap_a_ep001"],
                      source_dataset=str(w.datasets / "ds_clean"), ratios=[1.5, 1.2])
    make_turbovla_run(w.tv, "setB/variant", "runB-10k", ["mocap_a_ep000"], ["mocap_a_ep001"], eval_summary_only=True)
    make_turbovla_run(w.tv, "setC", "runC-smoke", ["nothing_x"], ["nothing_y"], steps=(1,), no_eval=True)
    (w.tv / "setA" / "data" / "huge").mkdir(parents=True)          # must not be walked
    # GR00T
    make_groot_checkpoint(w.groot, "modelX", step=100, wrist="wrist_right")
    make_groot_checkpoint(w.groot, "modelY", step=50, variant="varY", wrist="wrist_left")
    make_groot_checkpoint(w.groot, "modelZ", step=30)
    make_offline_json(w.groot / "logs" / "offline_x.json", 0.4)
    make_offline_json(w.groot / "logs" / "offline_named.json", 0.9, args_text="checkpoint modelZ eval")
    # repo: profile + rollout config
    (w.repo / "tools" / "turbovla_inference" / "profiles").mkdir(parents=True)
    (w.repo / "tools" / "turbovla_inference" / "profiles" / "pA.profile").write_text(
        f"# Profile pA\nCHECKPOINT=@TV_HOME@/setA/runs/runA-10k/checkpoints/steps_2000_ema_pytorch_model.pt\nLANGUAGE=open the flap\nEXPECT_SHA256={SHA_A}\n")
    (w.repo / "tools" / "groot_inference").mkdir(parents=True)
    (w.repo / "tools" / "groot_inference" / "rollout_config_tvA.yaml").write_text(yaml.safe_dump({
        "policy": {"backend": "turbovla"}, "server": {"expect_checkpoint_sha256": SHA_A, "port": 5556}, "instruction": "open the flap",
        "ros": {"joints": ["arm_right_joint1"], "action": "/c"}, "gates": {"first_step_max_rad": 0.15}}))
    (w.repo / "tools" / "groot_inference" / "rollout_config_x.yaml").write_text(yaml.safe_dump({
        "policy": {"backend": "groot"}, "server": {"expect_checkpoint_sha256": None}, "instruction": "i",
        "ros": {"joints": ["joint1"]}, "gates": {}}))
    # runs
    write_rollout(w.runs / "20261110_100000", n=5, sha=SHA_A, config_name="rollout_config_tvA.yaml", backend="turbovla", images=True)
    write_rollout(w.runs / "20261110_110000", n=6, end=False, refuse_at=3, config_name="rollout_config_x.yaml")
    write_rollout(w.runs / "20261110_120000", n=3, mode="observe", end_code=3, refuse_at=2, config_name="rollout_config_x.yaml")
    write_rollout(w.runs / "20261110_130000", empty=True)
    write_rollout(w.runs / "20261110_140000", n=2, garbage=True, config_name="rollout_config_y.yaml")
    write_bag(w.runs / "bag_20261109_202728")
    (w.groot / "videos").mkdir(parents=True, exist_ok=True)
    (w.groot / "videos" / "20261110_100000.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    write_real_infer(w.groot / "inference_code_20261109" / "rebel" / "real_infer_logs" / "real_infer_20261109_190931.jsonl")
    write_replay_record(w.store, "replay_1", source_run="20261110_100000")
    # reports
    (w.groot / "share" / "results_20261109_x" / "videos").mkdir(parents=True)
    (w.groot / "share" / "results_20261109_x" / "videos" / "a.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (w.groot / "share" / "results_20261109_x" / "README.md").write_text("# Result X\ntext\n")
    (w.groot / "share" / "results_20261109_x" / "stats.json").write_text(json.dumps([{"run": "r1", "queries": 3}, {"run": "r2", "queries": 4}]))
    (w.groot / "share" / "results_20261101_csv").mkdir(parents=True)
    (w.groot / "share" / "results_20261101_csv" / "stats.csv").write_text("run,queries\nr1,3\n")
    (w.groot / "share" / "report_20261108.md").write_text("# A report\nbody\n")
    # seed
    w.seed.write_text(yaml.safe_dump({
        "models": {"modelX": {"arm": "right", "dataset_ids": ["ds_clean", "does_not_exist"], "notes": "seeded", "offline_reports": ["logs/offline_x.json"]}},
        "links": {"rollout_config_models": {"rollout_config_x.yaml": "modelX"}, "real_infer_model_types": {"clean": "modelY"}}}))
    return w
