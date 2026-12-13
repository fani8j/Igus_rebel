"""Model scanning: TurboVLA runs, GR00T checkpoints, inference profiles / rollout configs, offline evaluations.

Model ids
---------
* TurboVLA: the run id (``mocap31-10k``, ``real3nov-10k``...), the directory name under ``<set>/runs/``.
* GR00T: the directory name under ``<groot_home>/checkpoints/`` (``real_right_3flaps``...).  Checkpoints can sit one
  level deeper (``<name>/<variant>/checkpoint-N``); the variant is reported on the step entries.

Runs are found by looking for ``<turbovla_home>/**/runs/<run>/launch-plan.json`` at a bounded depth (never a full
walk); checkpoint trees are not walked: only the file names/sizes of ``checkpoints/`` (one directory) are read.
"""
from __future__ import annotations

import os
import re

from .config import Config
from .store import Store
from .util import decimate_idx, file_sig, read_json, read_yaml, round_floats, scandir_safe

_SKIP_DIRS = {"data", "uv_cache", "server_deps", "tmp", "logs", "pause_bundle", "source_overlay", "eval", "checkpoints",
              "wandb", "source_snapshot", "training_state", "final_model", "evidence", "assets", "models", "plans",
              "__pycache__", ".git", "full_start", "smoke_start"}
_CKPT_RE = re.compile(r"^steps_(\d+)(_ema)?_pytorch_model\.pt$")
_PRED_STEP_RE = re.compile(r"steps_(\d+)_predictions")


def _arm_of_joints(joints) -> str | None:
    if isinstance(joints, list) and joints and isinstance(joints[0], str):
        m = re.search(r"(?:^|_)(left|right)(?:_|$)", joints[0])
        return m.group(1) if m else None
    return None


# =========================================================================================== profiles / rollout cfgs
def parse_profiles(cfg: Config) -> list[dict]:
    """``tools/turbovla_inference/profiles/*.profile`` (KEY=value lines; ``@TV_HOME@`` -> ``turbovla_home``)."""
    out = []
    for e in scandir_safe(cfg.profiles_dir):
        if not e.name.endswith(".profile") or not e.is_file():
            continue
        kv, head = {}, ""
        try:
            with open(e.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("#"):
                        head = head or line.lstrip("# ").strip()
                        continue
                    if "=" in line:
                        k, v = line.split("=", 1)
                        kv[k.strip()] = v.strip().strip('"').strip("'")
        except OSError:
            continue
        ck = kv.get("CHECKPOINT")
        ck = ck.replace("@TV_HOME@", cfg.turbovla_home) if ck else None
        out.append({"name": e.name[:-len(".profile")], "file": e.path, "checkpoint": ck, "language": kv.get("LANGUAGE"),
                    "sha256": (kv.get("EXPECT_SHA256") or None), "description": head[:300]})
    return out


def store_rollout_configs_dir(store: Store) -> str:
    """Rollout configs the hub generated for imported models (``<store>/rollout_configs``, see model_import.py)."""
    return os.path.join(str(store.dir), "rollout_configs")


def parse_rollout_configs(cfg: Config, store: Store) -> list[dict]:
    """``tools/groot_inference/rollout_config*.yaml`` plus the generated ``<store>/rollout_configs/rollout_config*.yaml`` (entries with
    ``imported: true``; a name that exists in the repository folder is never taken from the store): the parts that identify
    model/arm/gates (cached per file)."""
    out = []
    seen = set()
    sources = [(cfg.rollout_configs_dir, False), (store_rollout_configs_dir(store), True)]
    for folder, imported in sources:
        out += _parse_rollout_dir(folder, imported, store, seen)
    return out


def _parse_rollout_dir(folder: str, imported: bool, store: Store, seen: set) -> list[dict]:
    out = []
    for e in scandir_safe(folder):
        if not (e.name.startswith("rollout_config") and e.name.endswith(".yaml")):
            continue
        if e.name in seen:
            continue
        seen.add(e.name)

        def compute(path=e.path):
            d, err = read_yaml(path)
            if err or not isinstance(d, dict):
                return {"error": err or "not a mapping"}
            ros = d.get("ros") or {}
            srv = d.get("server") or {}
            joints = ros.get("joints") if isinstance(ros, dict) else None
            mdl = d.get("model") if isinstance(d.get("model"), dict) else {}
            pp = d.get("preprocess") if isinstance(d.get("preprocess"), dict) else {}
            backend = (d.get("policy") or {}).get("backend")
            return {"backend": backend, "instruction": d.get("instruction"),
                    "variant": ("eef" if isinstance(mdl.get("eef"), dict) else "joint") if backend in (None, "groot") else None,
                    "fit": pp.get("fit"), "camera_keys": sorted(d["cameras"]) if isinstance(d.get("cameras"), dict) else None,
                    "video_size": mdl.get("video_size"), "max_eef_gap_cm": (d.get("gates") or {}).get("max_eef_gap_cm") if isinstance(d.get("gates"), dict) else None,
                    "arm": _arm_of_joints(joints) or (
                        "right" if "right" in os.path.basename(path) else "left" if "left" in os.path.basename(path) else None),
                    "joints": joints, "controller": ros.get("action") if isinstance(ros, dict) else None,
                    "sha256": srv.get("expect_checkpoint_sha256") if isinstance(srv, dict) else None,
                    "port": srv.get("port") if isinstance(srv, dict) else None,
                    "gates": d.get("gates"), "training_range": d.get("training_range"),
                    "fps": (d.get("model") or {}).get("fps") if isinstance(d.get("model"), dict) else None,
                    "goal_instructions": (mdl.get("goal_onehot") or {}).get("instructions") if isinstance(mdl.get("goal_onehot"), dict) else None}
        try:
            s = store.cache.memo("rollout_cfg", e.path, file_sig([e.path]), compute)
        except Exception as ex:     # noqa: BLE001
            s = {"error": str(ex)}
        out.append({"name": e.name, "file": e.path, **s, "imported": imported})
    return out


# ============================================================================================ offline evaluations
def _row_from_all(a: dict) -> dict:
    g = a.get("gates") or {}
    return {"frames": a.get("frames"), "model_mae_rad": a.get("model_mae_rad"), "hold_mae_rad": a.get("hold_mae_rad"),
            "model_over_hold": a.get("model_over_hold"), "cosine_median": a.get("cosine_median"),
            "cosine_share_below_0": a.get("cosine_share_below_0"), "first_step_deg_median": a.get("first_step_deg_median"),
            "first_step_pass": g.get("first_step_pass"), "target_step_pass": g.get("target_step_pass"),
            "both_pass": g.get("both_pass"), "limits_rad": g.get("limits_rad")}


def _eval_dir_files(edir: str) -> list[str]:
    out = []
    for e in scandir_safe(edir):
        n = e.name
        if n == "report.json" or (n.startswith("analysis") and n.endswith(".json")) or re.match(r"steps_\d+_summary\.json$", n):
            out.append(e.path)
    return out


def read_eval_dir(edir: str) -> dict:
    """One TurboVLA offline eval folder -> {name, run (realpath or None), arm, rows, episodes}."""
    name = os.path.basename(edir.rstrip("/"))
    report, _ = read_json(os.path.join(edir, "report.json"))
    report = report if isinstance(report, dict) else {}
    run = report.get("run")
    arm = report.get("active_arm")
    if not arm:
        aj = report.get("active_joints")
        arm = _arm_of_joints(aj) if isinstance(aj, list) else None
    ep_names = {str(e.get("episode_index")): e.get("id") for e in report.get("episodes", []) if isinstance(e, dict)}
    rows, eps = {}, []
    for e in scandir_safe(edir):
        m = re.match(r"^analysis(?:_(.+))?\.json$", e.name)
        if not m:
            continue
        label = m.group(1)
        variant = None if (label is None or label.isdigit()) else label
        data, _ = read_json(e.path)
        if not isinstance(data, list):
            continue
        for obj in data:
            if not isinstance(obj, dict) or not isinstance(obj.get("all"), dict):
                continue
            sm = _PRED_STEP_RE.search(str(obj.get("file", "")))
            step = int(sm.group(1)) if sm else (int(label) if label and label.isdigit() else None)
            row = {"eval": name, "step": step, "variant": variant, "arm": obj.get("arm") or arm, "source": "analysis",
                   **_row_from_all(obj["all"])}
            rows[(step, variant)] = row
            for k, v in (obj.get("per_episode") or {}).items():
                if isinstance(v, dict):
                    eps.append({"eval": name, "step": step, "variant": variant, "episode": ep_names.get(str(k), str(k)),
                                **{kk: _row_from_all(v)[kk] for kk in ("frames", "model_mae_rad", "hold_mae_rad", "model_over_hold",
                                                                      "cosine_median", "first_step_deg_median")}})
            for gname, v in (obj.get("groups") or {}).items():
                if isinstance(v, dict) and "model_over_hold" in v:
                    eps.append({"eval": name, "step": step, "variant": variant, "episode": f"group:{gname}",
                                **{kk: _row_from_all(v)[kk] for kk in ("frames", "model_mae_rad", "hold_mae_rad", "model_over_hold",
                                                                      "cosine_median", "first_step_deg_median")}})
    # evals without analysis_*.json: model MAE from steps_N_summary.json, hold MAE from report.json
    hold = (((report.get("baseline_hold_current_state") or {}).get("all_valid_targets")) or {}).get("mae_rad")
    for e in scandir_safe(edir):
        m = re.match(r"^steps_(\d+)_summary\.json$", e.name)
        if not m or (int(m.group(1)), None) in rows:
            continue
        sd, _ = read_json(e.path)
        mae = (((sd or {}).get("all_valid_targets")) or {}).get("mae_rad") if isinstance(sd, dict) else None
        if mae is None:
            continue
        rows[(int(m.group(1)), None)] = {
            "eval": name, "step": int(m.group(1)), "variant": None, "arm": arm, "source": "summary", "frames": report.get("frames"),
            "model_mae_rad": mae, "hold_mae_rad": hold,
            "model_over_hold": (mae / hold) if isinstance(hold, (int, float)) and hold else None, "cosine_median": None,
            "cosine_share_below_0": None, "first_step_deg_median": None, "first_step_pass": None, "target_step_pass": None,
            "both_pass": None, "limits_rad": None}
    return {"name": name, "path": edir, "run": run, "arm": arm, "rows": sorted(rows.values(), key=lambda r: (r["step"] or 0, r["variant"] or "")),
            "episodes": eps, "variants": sorted({r["variant"] for r in rows.values() if r["variant"]})}


def best_row(rows: list[dict]):
    """Row with the lowest model_over_hold among the primary (variant-less) rows; later step wins ties."""
    cand = [r for r in rows if r.get("variant") is None and isinstance(r.get("model_over_hold"), (int, float))]
    if not cand:
        return None
    return dict(min(cand, key=lambda r: (r["model_over_hold"], -(r["step"] or 0))))


# =================================================================================================== TurboVLA runs
def find_turbovla_runs(cfg: Config) -> tuple[list[str], list[str]]:
    """Run directories (those with launch-plan.json) found at a bounded depth; plus warnings."""
    home = cfg.turbovla_home
    if not os.path.isdir(home):
        return [], [f"turbovla home missing: {home}"]
    runs = []
    stack = [(home, 0)]
    while stack:
        d, depth = stack.pop()
        for e in scandir_safe(d):
            if not e.is_dir(follow_symlinks=True) or e.name in _SKIP_DIRS or e.name.startswith("."):
                continue
            if e.name == "runs":
                for r in scandir_safe(e.path):
                    if r.is_dir(follow_symlinks=True) and os.path.isfile(os.path.join(r.path, "launch-plan.json")):
                        runs.append(r.path)
            elif depth < 2:                       # home/<set>/<variant>/runs is the deepest layout seen
                stack.append((e.path, depth + 1))
    return sorted(runs), []


def _run_sig(run_dir: str) -> list:
    set_root = os.path.dirname(os.path.dirname(run_dir))
    files = [os.path.join(run_dir, n) for n in ("launch-plan.json", "split.json", "progress.json", "summary.jsonl",
                                                "metrics.jsonl", "embodiment.json", "checkpoints", "evaluations")]
    files += [e.path for e in scandir_safe(os.path.join(run_dir, "evaluations")) if e.name.endswith(".json")]
    eval_root = os.path.join(set_root, "eval")
    files.append(eval_root)
    for e in scandir_safe(eval_root):
        if e.is_dir():
            files.append(e.path)
            files += _eval_dir_files(e.path)
    return file_sig(files)


def compute_turbovla_run(run_dir: str) -> dict:
    run_id = os.path.basename(run_dir)
    set_root = os.path.dirname(os.path.dirname(run_dir))
    warns = []
    lp, err = read_json(os.path.join(run_dir, "launch-plan.json"))
    if err:
        warns.append(err)
    cfgd = (lp or {}).get("config") if isinstance(lp, dict) else {}
    cfgd = cfgd if isinstance(cfgd, dict) else {}
    split, err = read_json(os.path.join(run_dir, "split.json"))
    split = split if isinstance(split, dict) else {}
    if err and not os.path.isfile(os.path.join(run_dir, "split.json")):
        warns.append("no split.json")
    progress, _ = read_json(os.path.join(run_dir, "progress.json"))
    # checkpoints (one directory only)
    steps: dict = {}
    for e in scandir_safe(os.path.join(run_dir, "checkpoints")):
        m = _CKPT_RE.match(e.name)
        if not m or not e.is_file():
            continue
        try:
            sz = e.stat().st_size
            mt = e.stat().st_mtime
        except OSError:
            continue
        s = steps.setdefault(int(m.group(1)), {"step": int(m.group(1)), "files": [], "size_bytes": 0, "mtime": 0.0})
        s["files"].append({"name": e.name, "size_bytes": sz, "ema": bool(m.group(2))})
        s["size_bytes"] += sz
        s["mtime"] = max(s["mtime"], mt)
    steps_l = [steps[k] for k in sorted(steps)]
    # in-run validation
    validation = []
    for e in scandir_safe(os.path.join(run_dir, "evaluations")):
        m = re.match(r"^steps_(\d+)\.json$", e.name)
        if not m:
            continue
        d, _ = read_json(e.path)
        if isinstance(d, dict):
            validation.append({"step": int(m.group(1)), "weights": d.get("weights"), "frames": d.get("complete_validation_frames"),
                               "left6_mae_rad": d.get("left6_mae_rad"), "right6_mae_rad": d.get("right6_mae_rad"),
                               "normalized_l1_full14": d.get("normalized_l1_full14")})
    validation.sort(key=lambda r: r["step"])
    # offline evals that belong to this run
    evals = []
    real_run = os.path.realpath(run_dir)
    prefix_cands = []
    for e in scandir_safe(os.path.join(set_root, "eval")):
        if not e.is_dir():
            continue
        ev = read_eval_dir(e.path)
        if ev["run"] and os.path.realpath(ev["run"]) == real_run:
            evals.append(ev)
        elif not ev["run"] and e.name.startswith(run_id):
            prefix_cands.append(ev)
    evals += prefix_cands
    arm = ((split.get("channel_placement") or {}).get("arm")) if isinstance(split.get("channel_placement"), dict) else None
    if not arm:
        arm = next((ev["arm"] for ev in evals if ev["arm"]), None)
    if not arm and validation:
        v = validation[-1]
        l6, r6 = v.get("left6_mae_rad"), v.get("right6_mae_rad")
        if isinstance(l6, (int, float)) and isinstance(r6, (int, float)):
            arm = "left" if l6 > r6 else "right"
    for v in validation:
        v["mae_rad"] = v.get(f"{arm}6_mae_rad") if arm in ("left", "right") else None
    sd = (split.get("camera_mapping") or {}).get("source_dataset") if isinstance(split.get("camera_mapping"), dict) else None
    source_datasets = [sd] if isinstance(sd, str) else [x for x in (sd or []) if isinstance(x, str)]
    offline_rows = [r for ev in evals for r in ev["rows"]]
    trainer = cfgd.get("trainer") if isinstance(cfgd.get("trainer"), dict) else {}
    mtimes = [s["mtime"] for s in steps_l]
    return {"id": run_id, "backend": "turbovla", "path": run_dir, "set_root": set_root, "arm": arm, "steps": steps_l, "progress": progress if isinstance(progress, dict) else None,
            "train_episodes": split.get("optimization_episodes") or [], "heldout_episodes": split.get("evaluation_episodes") or [],
            "calibration_episode_count": len(split.get("action_calibration_episodes") or []),
            "source_datasets": source_datasets, "bundle": split.get("source"),
            "training": {"seed": cfgd.get("seed"), "max_steps": (progress or {}).get("max_steps") if isinstance(progress, dict) else None,
                         **{k: v for k, v in trainer.items() if isinstance(v, (int, float, str, bool))}},
            "validation": validation, "offline": offline_rows, "offline_best": best_row(offline_rows),
            "offline_episodes": [x for ev in evals for x in ev["episodes"]],
            "offline_evals": [{"name": ev["name"], "path": ev["path"], "variants": ev["variants"]} for ev in evals],
            "mtime": max(mtimes) if mtimes else None, "warnings": warns}


def scan_turbovla(cfg: Config, store: Store) -> tuple[list[dict], list[str]]:
    run_dirs, warns = find_turbovla_runs(cfg)
    out = []
    for rd in run_dirs:
        try:
            s = store.cache.memo("tv_run", rd, _run_sig(rd), lambda rd=rd: compute_turbovla_run(rd))
        except Exception as e:      # noqa: BLE001
            warns.append(f"turbovla run {rd}: {type(e).__name__}: {e}")
            continue
        out.append(dict(s))
    return out, warns


def _decimate_points(pts: list, n: int) -> list:
    idx = decimate_idx(len(pts), n)
    return [pts[i] for i in idx]


def training_curve_turbovla(run_dir: str, store: Store, max_points: int = 300) -> dict:
    mp = os.path.join(run_dir, "metrics.jsonl")

    def compute():
        import json
        pts, val = [], []
        try:
            with open(mp, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(r, dict) or "step" not in r:
                        continue
                    loss = r.get("action_dit_loss", r.get("loss"))
                    if isinstance(loss, (int, float)):
                        pts.append([r["step"], loss])
                    if isinstance(r.get("validation_l1"), (int, float)):
                        val.append([r["step"], r["validation_l1"]])
        except OSError:
            pass
        return {"metric": "action_dit_loss", "points": round_floats(_decimate_points(pts, max_points), 5),
                "validation": round_floats(val, 5), "n": len(pts)}
    return store.cache.memo(f"tv_curve{max_points}", run_dir, file_sig([mp]), compute)


# ============================================================================================== GR00T checkpoints
def _ckpt_step(name: str):
    m = re.match(r"^checkpoint-(\d+)$", name)
    return int(m.group(1)) if m else None


def find_groot_models(cfg: Config) -> tuple[dict, list[str]]:
    """{name: [(variant|None, checkpoint_dir), ...]}"""
    root = cfg.groot_checkpoints_dir
    if not os.path.isdir(root):
        return {}, [f"groot checkpoints dir missing: {root}"]
    out, warns = {}, []
    for e in scandir_safe(root):
        if e.name.startswith("."):          # ".import-*": a half-extracted import, never a model
            continue
        if not e.is_dir(follow_symlinks=True):
            if e.unreadable_link():
                warns.append(f"model {e.name}: its folder is a link that cannot be opened (target missing or a link loop); skipped")
            continue
        cks = []
        for c in scandir_safe(e.path):
            if not c.is_dir(follow_symlinks=True):
                if _ckpt_step(c.name) is not None and c.unreadable_link():
                    warns.append(f"model {e.name}: {c.name} is a link that cannot be opened (target missing or a link loop); skipped")
                continue
            if _ckpt_step(c.name) is not None:
                cks.append((None, c.path))
            else:
                for cc in scandir_safe(c.path):
                    if cc.is_dir(follow_symlinks=True) and _ckpt_step(cc.name) is not None:
                        cks.append((c.name, cc.path))
        if cks:
            out[e.name] = cks
    return out, warns


def _groot_sig(cks) -> list:
    files = []
    for _v, p in cks:
        files += [p, os.path.join(p, "trainer_state.json"), os.path.join(p, "experiment_cfg", "conf.yaml")]
    return file_sig(files)


def groot_variant(modality, action_configs=None):
    """'eef' | 'joint' | None from what the CHECKPOINT says (its experiment config), never from the model's name: a checkpoint whose state or
    action carries an EEF key (eef_9d, ...) or whose action config has type EEF is an EEF model (trained with rebel_lid_eef_config.py);
    one that only has joint keys is a joint model; None = the modality is unknown."""
    if not isinstance(modality, dict) or not any(modality.get(k) for k in ("state", "action")):
        return None
    keys = [str(k) for m in ("state", "action") for k in (modality.get(m) or [])]
    if any(k.lower().startswith("eef") for k in keys):
        return "eef"
    for ac in action_configs or []:
        if isinstance(ac, dict) and str(ac.get("type", "")).upper() == "EEF":
            return "eef"
    return "joint"


def groot_conf_info(conf) -> dict:
    """What a checkpoint's parsed ``experiment_cfg/conf.yaml`` says: training dataset name, modality keys (video / state / action /
    language), kind (``variant``), action horizon, action delta indices and the arm (from the wrist camera key).  Used for the catalog
    and for the archive view of the Add a model page, so the two cannot disagree.  Every value is None when the config is unreadable."""
    out = {"train_dataset": None, "modality": None, "variant": None, "horizon": None, "arm": None, "action_delta_indices": None}
    if not isinstance(conf, dict):
        return out
    ds = (((conf.get("data") or {}).get("datasets")) or [{}])[0]
    paths = ds.get("dataset_paths") if isinstance(ds, dict) else None
    if paths:
        out["train_dataset"] = os.path.basename(str(paths[0]).rstrip("/"))
    mc = (((conf.get("data") or {}).get("modality_configs")) or {}).get("new_embodiment") or {}
    modality = {k: (mc.get(k) or {}).get("modality_keys") for k in ("video", "state", "action", "language")}
    out["modality"] = modality
    out["variant"] = groot_variant(modality, (mc.get("action") or {}).get("action_configs"))
    out["horizon"] = (conf.get("model") or {}).get("action_horizon")
    di = (mc.get("action") or {}).get("delta_indices")
    if isinstance(di, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in di):
        out["action_delta_indices"] = list(di)
    vk = modality.get("video") or []
    out["arm"] = "right" if "wrist_right" in vk else "left" if "wrist_left" in vk else None
    return out


def compute_groot_model(name: str, cks: list) -> dict:
    steps, warns = [], []
    train_dataset = modality = wandb = None
    arm = None
    horizon = None
    variant = None
    deltas = None
    for ck_variant, p in cks:
        files, total, mt = [], 0, 0.0
        for e in scandir_safe(p):
            if e.is_file():
                try:
                    st = e.stat()
                except OSError:
                    continue
                files.append({"name": e.name, "size_bytes": st.st_size})
                total += st.st_size
                mt = max(mt, st.st_mtime)
        steps.append({"step": _ckpt_step(os.path.basename(p)), "variant": ck_variant, "path": p, "size_bytes": total, "mtime": mt,
                      "files": [f for f in files if f["name"].startswith("model") or f["name"] in ("config.json", "trainer_state.json")]})
    steps.sort(key=lambda s: (s["variant"] or "", s["step"] or 0))
    last = steps[-1]["path"] if steps else None
    progress = None
    if last:
        ts, _ = read_json(os.path.join(last, "trainer_state.json"))
        if isinstance(ts, dict):
            lh = ts.get("log_history") or []
            loss = next((r.get("loss") for r in reversed(lh) if isinstance(r, dict) and "loss" in r), None)
            progress = {"global_step": ts.get("global_step"), "max_steps": ts.get("max_steps"), "final_loss": loss,
                        "epoch": ts.get("epoch")}
        conf, _ = read_yaml(os.path.join(last, "experiment_cfg", "conf.yaml"))
        if isinstance(conf, dict):
            info = groot_conf_info(conf)
            train_dataset, modality, variant, horizon, arm = info["train_dataset"], info["modality"], info["variant"], info["horizon"], info["arm"]
            deltas = info["action_delta_indices"]
        w, _ = read_json(os.path.join(last, "wandb_config.json"))
        wandb = w.get("run_id") if isinstance(w, dict) else None
    return {"id": name, "backend": "groot", "path": os.path.dirname(cks[0][1]) if not cks[0][0] else os.path.dirname(os.path.dirname(cks[0][1])),
            "arm": arm, "variant": variant, "steps": steps, "progress": progress, "train_dataset_name": train_dataset, "modality": modality,
            "action_horizon": horizon, "action_delta_indices": deltas, "wandb_run_id": wandb, "train_episodes": None, "heldout_episodes": None,
            "mtime": max((s["mtime"] for s in steps), default=None), "warnings": warns}


def scan_groot(cfg: Config, store: Store) -> tuple[list[dict], list[str]]:
    found, warns = find_groot_models(cfg)
    out = []
    for name, cks in sorted(found.items()):
        try:
            s = store.cache.memo("groot_model", os.path.join(cfg.groot_checkpoints_dir, name), _groot_sig(cks),
                                 lambda name=name, cks=cks: compute_groot_model(name, cks))
        except Exception as e:      # noqa: BLE001
            warns.append(f"groot model {name}: {type(e).__name__}: {e}")
            continue
        out.append(dict(s))
    return out, warns


# ============================================================================================ other kinds (ACT / LeRobot, DiT)
OTHER_KINDS = ("lerobot", "dit")


def compute_other_model(mid: str, entry: dict, models_home: str) -> dict:
    """A model added from the page that is not GR00T (``imported_models.yaml`` entry with ``kind`` lerobot / dit): its step folders are the
    sub-folders of ``<models_home>/<id>``; what the model is (cameras, sizes, training) comes from the entry's ``info``, read from the files
    when the archive was inspected.  Never runnable from the hub."""
    root = os.path.join(models_home, mid)
    info = dict(entry.get("info") or {})
    by_name = {f.get("name"): f for f in info.get("folders") or [] if isinstance(f, dict)}
    steps, warns = [], []
    if not os.path.isdir(root):
        warns.append(f"its folder {root} is missing")
    for e in sorted(scandir_safe(root), key=lambda x: x.name):
        if e.name.startswith(".") or not e.is_dir(follow_symlinks=False):
            continue
        total, mt, nfiles, top = 0, 0.0, 0, []
        for dirpath, _dirs, fnames in os.walk(e.path):
            for fn in fnames:
                try:
                    st = os.stat(os.path.join(dirpath, fn), follow_symlinks=False)
                except OSError:
                    continue
                total += st.st_size
                mt = max(mt, st.st_mtime)
                nfiles += 1
                if dirpath == e.path:
                    top.append({"name": fn, "size_bytes": st.st_size})
        steps.append({"step": None, "name": e.name, "variant": None, "path": e.path, "size_bytes": total, "mtime": mt, "n_files": nfiles,
                      "train_steps": (by_name.get(e.name) or {}).get("train_steps"), "files": sorted(top, key=lambda f: -f["size_bytes"])[:12]})
    kind = entry.get("kind")
    return {"id": mid, "backend": kind, "kind": kind, "policy_type": entry.get("policy_type") or kind, "path": root, "arm": None, "variant": None,
            "steps": steps, "progress": None, "train_dataset_name": info.get("dataset_name"), "modality": None, "action_horizon": None,
            "action_delta_indices": None, "wandb_run_id": None, "train_episodes": None, "heldout_episodes": None, "info": info, "runnable": False,
            "mtime": max((s["mtime"] for s in steps), default=None), "warnings": warns}


def _other_model_sig(mid: str, entry: dict, models_home: str) -> list:
    """Cheap signature of an imported model's folder: the folder, its step folders and the entries directly inside each step folder
    (size + mtime), plus the registry entry itself (its info feeds the output).  A change deeper than that is not seen until Refresh."""
    root = os.path.join(models_home, mid)
    paths = [root]
    for e in sorted(scandir_safe(root), key=lambda x: x.name):
        if e.name.startswith(".") or not e.is_dir(follow_symlinks=False):
            continue
        paths.append(e.path)
        paths += [x.path for x in sorted(scandir_safe(e.path), key=lambda x: x.name)]
    return [file_sig(paths), entry]


def scan_other_models(cfg: Config, imported: dict, store: Store | None = None) -> tuple[list[dict], list[str]]:
    out, warns = [], []
    for mid, e in sorted(imported.items()):
        if e.get("kind") in OTHER_KINDS:
            try:
                if store is None:
                    out.append(compute_other_model(mid, e, cfg.models_dir))
                else:
                    out.append(dict(store.cache.memo("other_model", os.path.join(cfg.models_dir, mid), _other_model_sig(mid, e, cfg.models_dir),
                                                     lambda mid=mid, e=e: compute_other_model(mid, e, cfg.models_dir))))
            except Exception as ex:      # noqa: BLE001
                warns.append(f"model {mid}: {type(ex).__name__}: {ex}")
    return out, warns


def training_curve_groot(model: dict, store: Store, max_points: int = 300) -> dict:
    steps = model.get("steps") or []
    if not steps:
        return {"metric": "loss", "points": [], "validation": [], "n": 0}
    p = os.path.join(steps[-1]["path"], "trainer_state.json")

    def compute():
        ts, _ = read_json(p)
        pts = []
        for r in (ts or {}).get("log_history", []) if isinstance(ts, dict) else []:
            if isinstance(r, dict) and isinstance(r.get("loss"), (int, float)) and "step" in r:
                pts.append([r["step"], r["loss"]])
        return {"metric": "loss", "points": round_floats(_decimate_points(pts, max_points), 5), "validation": [], "n": len(pts)}
    return store.cache.memo(f"groot_curve{max_points}", p, file_sig([p]), compute)


# ======================================================================================= GR00T offline json reports
def _headline(d: dict) -> dict:
    """Common headline numbers from the different offline-check formats (see docs in the function body)."""
    n = d.get("n", d.get("frames"))
    mae = d.get("mae", d.get("mae_abs", d.get("model_mae_rad")))
    hold = d.get("mae_hold", d.get("hold_mae", d.get("hold_mae_rad")))
    ratio = d.get("ratio_vs_hold", d.get("model_over_hold"))
    if ratio is None and isinstance(mae, (int, float)) and isinstance(hold, (int, float)) and hold:
        ratio = mae / hold
    return {"frames": n, "model_mae_rad": mae, "hold_mae_rad": hold, "model_over_hold": ratio,
            "cosine_median": d.get("cos_median", d.get("cos_mean")),
            "first_step_median": d.get("first_median", d.get("first_step_l2_mean")),
            "latency_ms_median": d.get("latency_ms_median") if not isinstance(d.get("latency_ms"), dict) else d["latency_ms"].get("median"),
            "pass_first_step": next((v for k, v in d.items() if k.startswith("pass_first")), None)}


def summarise_offline_json(path: str, store: Store) -> dict:
    """Headline of one ``logs/offline_*.json`` (formats: ``summary.all`` of offline_check*.json, ``summary.{all,oct29,..}``
    of offline_3flaps*, flat ``summary`` of offline_right20.json).  Cached by file signature."""
    def compute():
        d, err = read_json(path)
        if err or not isinstance(d, dict):
            return {"error": err or "not an object"}
        s = d.get("summary") if isinstance(d.get("summary"), dict) else {}
        allv = s.get("all") if isinstance(s.get("all"), dict) else (s if "mae" in s or "mae_abs" in s else None)
        if not isinstance(allv, dict):
            return {"error": "no headline numbers found"}
        groups = {k: _headline(v) for k, v in s.items() if isinstance(v, dict) and k != "all" and ("mae" in v or "mae_abs" in v)}
        eps = []
        for k, v in (s.get("per_episode") or {}).items() if isinstance(s.get("per_episode"), dict) else []:
            if isinstance(v, dict):
                eps.append({"episode": str(k), **_headline(v)})
        args = d.get("args") if isinstance(d.get("args"), dict) else {}
        return {"all": _headline(allv), "groups": groups, "episodes": eps,
                "dataset": args.get("dataset"), "video_size": s.get("video_size"),
                "args_text": " ".join(str(v) for v in args.values() if isinstance(v, str))[:2000],
                "metric_note": "model_over_hold = model MAE / hold-still MAE (1.0 = no better than holding still)"}
    return store.cache.memo("groot_offline", path, file_sig([path]), compute)
