"""Inference run scanning.

Run ids
-------
* ``rollout``: the run directory name under a ``rollout_runs_dirs`` entry (``YYYYmmdd_HHMMSS``; written by
  ``tools/groot_inference/groot_ros_rollout.py`` as ``queries.jsonl``).  A colliding name from a later dir is prefixed
  ``d<N>~``.
* ``rosbag``: the ``bag_<ts>`` directory name (listed, not parsed beyond ``metadata.yaml``).
* ``gr00t_real_infer``: ``real_infer_<ts>`` (file stem of James's ``real_infer_logs/*.jsonl``).  Two sources: the logs of terminal runs
  (``real_infer_log_globs``) and the hub's own script runs (``<store>/script_runs/<run id>/``: ``command.json`` + ``real_infer_logs/``; a run
  that wrote no log is listed too, as ``script_run_<run id>``).  A hub script run names its model in ``command.json`` (``model_link``
  ``hub``); a terminal log is linked by catalog.py (folder name, then ``--model-type``, see there).
* ``recorded``: a recorder folder (``meta.json`` + ``queries.jsonl`` / ``summary.json``) of a terminal run that has no log of the same ``<ts>`` (ACT scripts);
  the id is the folder name.  A recorder folder WITH a log is attached to the log's ``gr00t_real_infer`` run (``recorder``), not listed twice.  Both come from
  ``recorded_run_roots`` (``recorded.py``), with the operator's trial labels (``trial``) matched by real path.
* ``replay``: ``<store>/runs/<id>/run.json`` (schema ``vla_hub.run/v1``); the id is the directory name.
Ids are unique across kinds in practice (different prefixes); a collision gets ``<kind>~`` prepended.
"""
from __future__ import annotations

import csv
import datetime
import glob
import json
import math
import os
import re
from collections import Counter

from .config import Config
from .store import Store
from . import bag_info as BI
from . import recorded as RC
from .util import (END_STATUS, decimate_idx, epoch_to_iso, file_sig, median, parse_iso_epoch, read_json, round_floats,
                   scandir_safe)

_TS_RE = re.compile(r"(\d{8})_(\d{6})")
_IMG_RE = re.compile(r"^q(\d+)_(.+)\.jpg$")


def ts_from_name(name: str):
    """'20261110_020124' / 'bag_20261109_202728' / 'real_infer_...' -> naive-local epoch seconds, or None."""
    m = _TS_RE.search(name)
    if not m:
        return None
    try:
        return datetime.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp()
    except ValueError:
        return None


def _arm_from_text(*texts) -> str | None:
    for t in texts:
        if isinstance(t, str):
            m = re.search(r"(?:^|[_/])(left|right)(?:[_/]|$)", t)
            if m:
                return m.group(1)
    return None


# ------------------------------------------------------------------------------------------------------ rollout
def parse_rollout(run_dir: str) -> dict:
    """Parse ``queries.jsonl`` (tolerant: garbage lines are counted, a missing ``end`` marks the run abnormal)."""
    qpath = os.path.join(run_dir, "queries.jsonl")
    meta = end = modality = None
    bad = 0
    n_lines = 0
    t_wall, idxs, state, verdicts, sent, lat, failed = [], [], [], [], [], [], []
    track_rad = []                                     # exec.max_tracking_err of every executed goal (the rollout client logs it, in rad)
    counts = Counter()
    first_refusal = None
    try:
        with open(qpath, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                n_lines += 1
                try:
                    r = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if not isinstance(r, dict):
                    bad += 1
                    continue
                t = r.get("type")
                if t == "meta" and meta is None:
                    meta = r
                elif t == "server_modality":
                    modality = r
                elif t == "end":
                    end = r
                elif t == "query":
                    v = r.get("verdict")
                    counts[str(v)] += 1
                    gates = r.get("gates") if isinstance(r.get("gates"), list) else []
                    fg = [str(g.get("name")) for g in gates if isinstance(g, dict) and g.get("ok") is False]
                    if not fg and v not in ("pass", None):
                        fg = [str(v)]
                    if first_refusal is None and v == "refuse" and fg:
                        first_refusal = fg[0]
                    st = r.get("state")
                    st = st if isinstance(st, list) and len(st) == 6 and all(isinstance(x, (int, float)) for x in st) else None
                    t_wall.append(r.get("t_wall") if isinstance(r.get("t_wall"), (int, float)) else (
                        parse_iso_epoch(r.get("t_iso"))))
                    idxs.append(r.get("idx"))
                    state.append(st)
                    verdicts.append(v)
                    sent.append(bool(r.get("sent")))
                    ex = r.get("exec") if isinstance(r.get("exec"), dict) else None
                    if ex and _num(ex.get("max_tracking_err")):
                        track_rad.append(float(ex["max_tracking_err"]))
                    lat.append(r.get("latency_ms") if isinstance(r.get("latency_ms"), (int, float)) else None)
                    failed.append(fg)
                    if r.get("sent"):
                        counts["_sent"] += 1
    except OSError as e:
        return {"summary": {"warnings": [f"queries.jsonl unreadable: {e}"], "queries": 0}, "detail": {}}
    cfgd = (meta or {}).get("config") if isinstance(meta, dict) else None
    cfgd = cfgd if isinstance(cfgd, dict) else {}
    ros = cfgd.get("ros") if isinstance(cfgd.get("ros"), dict) else {}
    joints = ros.get("joints") if isinstance(ros.get("joints"), list) else None
    argv = (meta or {}).get("argv") if isinstance(meta, dict) else None
    config_name = os.path.basename(str(cfgd.get("_path"))) if cfgd.get("_path") else None
    if not config_name and isinstance(argv, list):
        for i, a in enumerate(argv):
            if a == "--config" and i + 1 < len(argv):
                config_name = os.path.basename(str(argv[i + 1]))
    first_t = next((t for t in t_wall if t is not None), None)
    last_t = next((t for t in reversed(t_wall) if t is not None), None)
    started = (meta or {}).get("t_iso") if isinstance(meta, dict) else None
    if not started and first_t is not None:
        started = epoch_to_iso(first_t)
    if not started:
        e = ts_from_name(os.path.basename(run_dir))
        started = epoch_to_iso(e)
    s_ep = parse_iso_epoch(started)
    duration = None
    if isinstance(end, dict) and parse_iso_epoch(end.get("t_iso")) is not None and s_ep is not None:
        duration = parse_iso_epoch(end["t_iso"]) - s_ep
    elif first_t is not None and last_t is not None:
        duration = last_t - first_t
    mode = (meta or {}).get("mode") if isinstance(meta, dict) else None
    backend = (cfgd.get("policy") or {}).get("backend") if isinstance(cfgd.get("policy"), dict) else None
    if not backend:
        backend = "turbovla" if config_name and "turbovla" in config_name else "groot" if cfgd else None
    mod_info = (modality or {}).get("info") if isinstance(modality, dict) else None
    srv = cfgd.get("server") if isinstance(cfgd.get("server"), dict) else {}
    sha = srv.get("expect_checkpoint_sha256")
    if not sha and isinstance(mod_info, dict):
        sha = mod_info.get("checkpoint_sha256")
    warns = []
    if bad:
        warns.append(f"{bad} unparsable line(s) in queries.jsonl")
    if n_lines == 0:
        warns.append("queries.jsonl is empty")
    elif meta is None:
        warns.append("no meta record")
    has_end = isinstance(end, dict)
    if not has_end:
        warns.append("no end record (crashed or killed)")
    n_img = 0
    img_dir = os.path.join(run_dir, "images")
    if os.path.isdir(img_dir):
        for e in scandir_safe(img_dir):
            if e.name.endswith(".jpg"):
                n_img = 1
                break
    valid_state = sum(1 for s in state if s is not None)
    summary = {
        "path": run_dir, "started_iso": started, "started_epoch": s_ep, "mode": mode, "backend": backend,
        "config_name": config_name, "instruction": cfgd.get("instruction"),
        "arm": _arm_from_text(*(joints[:1] if joints else []), config_name), "joints": joints,
        "queries": len(verdicts), "passed": counts.get("pass", 0), "refused": counts.get("refuse", 0),
        "stale": counts.get("stale", 0), "server_error": counts.get("server_error", 0),
        "input_error": counts.get("input_error", 0), "sent": counts.get("_sent", 0),
        "duration_s": duration, "end_code": end.get("code") if has_end else None,
        "end_reason": end.get("reason") if has_end else "no end record (crashed or killed)",
        "abnormal": bool(end.get("abnormal")) if has_end else True, "has_end": has_end,
        "first_refusal_gate": first_refusal, "latency_ms_median": median(lat), "has_images": bool(n_img),
        "server_sha256": sha, "replayable": valid_state >= 2, "bad_lines": bad, "warnings": warns,
        "tracking": ({"goals": len(track_rad), "max_err_deg": round(math.degrees(max(track_rad)), 3),
                      "mean_err_deg": round(math.degrees(sum(track_rad) / len(track_rad)), 3), "rms_err_deg": None, "source": "exec.max_tracking_err"}
                     if track_rad else None),
        "fps": (cfgd.get("model") or {}).get("fps") if isinstance(cfgd.get("model"), dict) else None}
    detail = {"idx": idxs, "t_wall": t_wall, "state": state, "verdict": verdicts, "sent": sent, "latency_ms": lat,
              "failed_gates": failed, "gates_config": cfgd.get("gates"), "training_range": cfgd.get("training_range"),
              "joint_names": joints}
    return {"summary": summary, "detail": detail}


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _rollout_sig(run_dir: str) -> list:
    return file_sig([os.path.join(run_dir, "queries.jsonl"), os.path.join(run_dir, "images")])


def run_images(run_dir: str, store: Store) -> dict:
    """{idx: [relative image paths]} for ``images/qNNNNN_<key>.jpg`` (cached by the images dir mtime)."""
    d = os.path.join(run_dir, "images")

    def compute():
        out: dict = {}
        for e in scandir_safe(d):
            m = _IMG_RE.match(e.name)
            if m:
                out.setdefault(str(int(m.group(1))), []).append(f"images/{e.name}")
        return out
    return store.cache.memo("run_images", d, file_sig([d]), compute)


# ------------------------------------------------------------------------------------------------------- rosbag
def parse_bag(path: str) -> dict:
    name = os.path.basename(path)
    meta_p = os.path.join(path, "metadata.yaml")
    started = duration = None
    msgs = topics = None
    warns = []
    try:
        import yaml
        with open(meta_p, "r", encoding="utf-8") as f:
            d = (yaml.safe_load(f) or {}).get("rosbag2_bagfile_information", {})
        ns = ((d.get("starting_time") or {}).get("nanoseconds_since_epoch"))
        started = epoch_to_iso(ns / 1e9) if isinstance(ns, (int, float)) else None
        dn = (d.get("duration") or {}).get("nanoseconds")
        duration = dn / 1e9 if isinstance(dn, (int, float)) else None
        msgs = d.get("message_count")
        topics = len(d.get("topics_with_message_count") or [])
    except Exception as e:      # noqa: BLE001
        warns.append(f"metadata.yaml not read: {type(e).__name__}")
    if not started:
        started = epoch_to_iso(ts_from_name(name))
    return {"path": path, "started_iso": started, "started_epoch": parse_iso_epoch(started), "mode": None, "backend": None,
            "config_name": None, "instruction": None, "arm": None, "queries": None, "passed": None, "refused": None, "sent": None,
            "duration_s": duration, "end_code": None, "end_reason": None, "abnormal": None, "first_refusal_gate": None,
            "latency_ms_median": None, "has_images": False, "replayable": False, "messages": msgs, "topics": topics,
            "warnings": warns}


# ------------------------------------------------------------------------------------ James's real_infer jsonl
def parse_real_infer(path: str) -> dict:
    name = os.path.splitext(os.path.basename(path))[0]
    args = {}
    recs = []
    stages = []
    bad = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if not isinstance(r, dict):
                    bad += 1
                elif "args" in r and isinstance(r["args"], dict):
                    args = r["args"]
                elif "q" in r or "n" in r:
                    recs.append(r)
                elif "stage_end" in r:                                      # newer logs: one line per finished stage
                    stages.append({k: r.get(k) for k in ("stage_end", "goal", "steps", "rounds", "reason", "off_track_pct")})
    except OSError as e:
        return {"summary": {"warnings": [f"unreadable: {e}"], "queries": 0, "path": path}, "detail": {}}
    fps = args.get("fps") if isinstance(args.get("fps"), (int, float)) and args.get("fps") else 15.0
    q = [r.get("q") if isinstance(r.get("q"), list) and len(r["q"]) == 6 else None for r in recs]
    steps = [r.get("steps") if isinstance(r.get("steps"), (int, float)) else None for r in recs]
    # newer logs restart ``steps`` at every stage (one flap each): the time axis is the steps of the stages one after the other
    abs_steps, base, cur, prev = [], 0, None, None
    for r, st_ in zip(recs, steps):
        stg = r.get("stage")
        if stg is not None and cur is not None and stg != cur and prev is not None:
            base += prev
        cur = stg if stg is not None else cur
        abs_steps.append((base + st_) if st_ is not None else None)
        prev = st_ if st_ is not None else prev
    inf = [r.get("inf_ms") for r in recs if isinstance(r.get("inf_ms"), (int, float))]
    gaps = [r.get("eef_gap_cm") for r in recs if isinstance(r.get("eef_gap_cm"), (int, float))]
    last = next((s for s in reversed(abs_steps) if s is not None), None)
    started = epoch_to_iso(ts_from_name(name))
    arm = _arm_from_text(args.get("arm_prefix"), args.get("wrist_topic"), args.get("controller"))
    warns = ["different log format (gr00t_real_infer.py); no gates/verdicts/end record"]
    if bad:
        warns.append(f"{bad} unparsable line(s)")
    summary = {"path": path, "started_iso": started, "started_epoch": parse_iso_epoch(started),
               "mode": "execute" if args.get("execute") else "observe", "backend": "groot",
               "config_name": "gr00t_real_infer.py", "instruction": args.get("instruction") or args.get("goal_sequence"),
               "arm": arm, "queries": len(recs), "passed": None, "refused": None, "sent": None,
               "duration_s": (last / fps) if last is not None else None, "end_code": None, "end_reason": None, "abnormal": None,
               "first_refusal_gate": None, "latency_ms_median": median(inf), "has_images": False,
               "model_type": args.get("model_type"), "eef_gap_cm_median": median(gaps),
               "replayable": sum(1 for s in q if s is not None) >= 2, "warnings": warns,
               "fps": fps, "goal_sequence": args.get("goal_sequence"), "goal_onehot": args.get("goal_onehot") is True}
    if stages:
        summary["stages"] = stages
    detail = {"idx": [r.get("n") for r in recs], "t_wall": [None] * len(recs),
              "t": [(s / fps) if s is not None else None for s in abs_steps], "state": q, "verdict": [None] * len(recs),
              "sent": [None] * len(recs), "latency_ms": [r.get("inf_ms") for r in recs],
              "failed_gates": [[] for _ in recs], "gates_config": None, "training_range": None, "joint_names": None}
    return {"summary": summary, "detail": detail}


# ------------------------------------------------------------------------------------------ hub script runs
_SCRIPT_RUN_RE = re.compile(r"^\d{8}_\d{6}(_\d+)?$")
_SCRIPT_KEYS = ("run_id", "target", "mode", "mode_label", "moves", "options", "flaps", "speed", "script", "end_kind", "ended_by", "exit_code", "state",
                "started_iso", "ended_iso", "command_line", "model_id", "stop_requested", "note")


def _hub_script_jsonl(run_dir: str) -> str | None:
    d = os.path.join(run_dir, "real_infer_logs")
    names = sorted(e.name for e in scandir_safe(d) if e.is_file() and e.name.startswith("real_infer_") and e.name.endswith(".jsonl"))
    return os.path.join(d, names[0]) if names else None


def parse_script_run(run_dir: str, jsonl: str | None) -> dict | None:
    """One hub script run as a run entry: what the log says (when there is one) plus what ``command.json`` knows (target, mode, options, script
    version, how it ended, the bag).  None when ``command.json`` is unreadable."""
    cj, _err = read_json(os.path.join(run_dir, "command.json"))
    if not isinstance(cj, dict) or cj.get("schema") != "vla_hub.script_run/v1":
        return None
    s = dict(parse_real_infer(jsonl)["summary"]) if jsonl else {"queries": 0, "warnings": [], "backend": "groot", "config_name": "gr00t_real_infer.py",
                                                               "replayable": False, "has_images": False}
    info = {k: cj.get(k) for k in _SCRIPT_KEYS}
    run_name = os.path.basename(run_dir)
    info["run_id"] = run_name
    bag = cj.get("bag") if isinstance(cj.get("bag"), dict) and cj["bag"].get("on") else None
    if bag:
        bdir = bag.get("dir") if isinstance(bag.get("dir"), str) else os.path.join(run_dir, "bag")
        meta = BI.read_bag_metadata(bdir)
        info["bag"] = {"state": bag.get("state"), "dir": bdir, "size_bytes": BI.dir_size(bdir), "problem": bag.get("problem"),
                       "planned_topics": bag.get("topics"), "duration_s": meta["duration_s"] if meta else bag.get("duration_s"),
                       "message_count": meta["message_count"] if meta else bag.get("message_count"),
                       "topics": meta["topics"] if meta else bag.get("topic_counts")}
    else:
        info["bag"] = None
    info["has_console"] = os.path.isfile(os.path.join(run_dir, "console.log"))
    info["snap"] = [n for n in ("head.png", "wrist_right.png") if os.path.isfile(os.path.join(run_dir, "snap", n))]
    started = cj.get("started_iso") or s.get("started_iso")
    ep = parse_iso_epoch(started)
    ended = cj.get("end_kind")
    s.update(path=jsonl or run_dir, started_iso=started, started_epoch=ep, script_run=info, model_hint=cj.get("model_id"),
             mode="execute" if cj.get("moves") else "observe", arm=_arm_from_text((cj.get("names") or {}).get("arm_prefix") if isinstance(cj.get("names"), dict) else None) or s.get("arm"),
             end_reason=cj.get("ended_by"), abnormal=(ended not in (None, "finished")) if ended else None)
    if ep is not None and parse_iso_epoch(cj.get("ended_iso")) is not None:
        s["duration_s"] = parse_iso_epoch(cj["ended_iso"]) - ep
    s["warnings"] = [w for w in (s.get("warnings") or []) if "different log format" not in w]
    return s


def scan_hub_script_runs(store: Store) -> list:
    """The hub's own script runs: [(run dir, jsonl path | None, summary)], newest first.  Every run folder is memoised by the signature of its
    command.json, log and bag metadata, so an unchanged run is not parsed again."""
    base = os.path.join(str(store.dir), "script_runs")
    out = []
    for e in scandir_safe(base):
        if not e.is_dir() or not _SCRIPT_RUN_RE.match(e.name):
            continue
        cj = os.path.join(e.path, "command.json")
        if not os.path.isfile(cj):
            continue
        jl = _hub_script_jsonl(e.path)
        sig = file_sig([cj, jl or os.path.join(e.path, "real_infer_logs"), os.path.join(e.path, "bag", "metadata.yaml"), os.path.join(e.path, "console.log"),
                        os.path.join(e.path, "snap")])
        rec = store.cache.memo("run_script", e.path, sig, lambda p=e.path, j=jl: parse_script_run(p, j))
        if rec:
            out.append((e.path, jl, rec))
    return out


# ------------------------------------------------------------------------------------------------ results per model
def _flap_key(r: dict) -> str | None:
    """The flap(s) a script run names: a hub run's spec flaps (else the log's goal_sequence), a terminal log's ``goal_sequence``; None when the run
    names none (a clean model).  Several flaps are one key, in the order they were run."""
    sr = r.get("script_run") if isinstance(r.get("script_run"), dict) else {}
    seq = sr.get("flaps") if isinstance(sr.get("flaps"), list) and sr.get("flaps") else r.get("goal_sequence")
    if isinstance(seq, str):
        seq = [x for x in (t.strip() for t in seq.split(",")) if x]
    if isinstance(seq, list):
        seq = [x for x in seq if isinstance(x, str) and x]
        return ",".join(seq) if seq else None
    return None


def model_tally(runs: list, model_id: str, outcome_of) -> dict:
    """What the operator rated, per model: the script runs (hub script runs and ``gr00t_real_infer`` terminal logs; kind ``gr00t_real_infer``)
    linked to ``model_id`` that MOVED the arm (``--execute``), counted by outcome (success / partial / fail / not_rated = no rating yet) in total
    and per flap (the flaps the run names, see :func:`_flap_key`; a run that names none is under flap ``None``).  Runs that only observed are one
    number of their own (``observe_only``); a hub run that never started (``failed_to_start``) is ``not_started`` and counts nowhere.  Nothing is
    guessed: a missing outcome is "not rated", a missing flap is ``None``.  ``guessed_link`` = how many of the counted runs are linked to the model
    only by the old ``--model-type`` guess.  ``outcome_of(run id)`` -> outcome text (the sidecar).  Pure: built once per catalog build, never per
    request."""
    tot = {"success": 0, "partial": 0, "fail": 0, "not_rated": 0}
    by_flap: dict = {}
    moved = observe = not_started = guessed = 0
    for r in runs:
        if r.get("kind") not in ("gr00t_real_infer", "recorded") or r.get("model_id") != model_id:
            continue
        sr = r.get("script_run") if isinstance(r.get("script_run"), dict) else None
        if sr is not None and sr.get("end_kind") == "failed_to_start":
            not_started += 1
            continue
        if r.get("mode") == "observe":
            observe += 1
            continue
        if r.get("mode") != "execute":
            continue
        o = outcome_of(r["id"])
        o = o if o in ("success", "partial", "fail") else "not_rated"
        moved += 1
        if r.get("model_link") == "seed":
            guessed += 1
        tot[o] += 1
        row = by_flap.setdefault(_flap_key(r), {"success": 0, "partial": 0, "fail": 0, "not_rated": 0})
        row[o] += 1
    flaps = [{"flap": k, **v, "total": sum(v.values())} for k, v in sorted(by_flap.items(), key=lambda kv: (kv[0] is None, kv[0] or ""))]
    return {"model_id": model_id, "moved": moved, "observe_only": observe, "not_started": not_started, "guessed_link": guessed, "totals": tot, "flaps": flaps}


# ------------------------------------------------------------------------------------------- vla_hub replay runs
def parse_replay(run_dir: str) -> dict:
    """``<store>/runs/<id>/run.json`` (vla_hub.run/v1); every key may be missing."""
    d, err = read_json(os.path.join(run_dir, "run.json"))
    warns = [err] if err else []
    d = d if isinstance(d, dict) else {}
    rp = d.get("replay") if isinstance(d.get("replay"), dict) else {}
    files = d.get("files") if isinstance(d.get("files"), dict) else {}
    vids = files.get("videos") if isinstance(files.get("videos"), dict) else {}
    videos = {k: os.path.join(run_dir, v) for k, v in vids.items() if isinstance(k, str) and isinstance(v, str)}
    video = next((p for p in videos.values() if os.path.isfile(p)), None)
    src = d.get("source") if isinstance(d.get("source"), dict) else {}
    started = d.get("started_iso")
    status = d.get("status")
    reason = d.get("reason")
    s_ep = parse_iso_epoch(started)
    if s_ep is None:
        try:
            s_ep = os.stat(os.path.join(run_dir, "run.json")).st_mtime
            started = started or epoch_to_iso(s_ep)
        except OSError:
            pass
    dur = rp.get("duration_s")
    if not isinstance(dur, (int, float)):
        e_ep = parse_iso_epoch(d.get("ended_iso"))
        dur = (e_ep - s_ep) if e_ep is not None and s_ep is not None else None
    arm = d.get("arm") if isinstance(d.get("arm"), str) else None
    if d.get("kind") == "policy":
        return _policy_summary(run_dir, d, rp, files, videos, video, started, s_ep, dur, status, reason, arm, warns)
    return {"path": run_dir, "started_iso": started, "started_epoch": s_ep, "target": d.get("target"),
            "mode": d.get("target"), "backend": None, "config_name": None,
            "instruction": None, "arm": arm.replace("arm_", "") if arm and arm.startswith("arm_") else arm, "queries": None,
            "passed": None, "refused": None, "sent": None, "duration_s": dur, "end_code": d.get("exit_code"),
            "end_reason": reason, "status": status, "abnormal": (status != "completed") if status else None,
            "first_refusal_gate": None, "latency_ms_median": None, "has_images": False, "replayable": False,
            "source": src, "hardware": d.get("hardware"), "params": d.get("params"), "approach": d.get("approach"),
            "replay": rp, "videos": videos, "video": video, "joint_log": files.get("joint_log"), "log": files.get("log"),
            "warnings": warns}


def _policy_summary(run_dir, d, rp, files, videos, video, started, s_ep, dur, status, reason, arm, warns) -> dict:
    """A model-run record (``kind: "policy"``, schema vla_hub.run/v1) as a run entry.  Nothing is invented: a missing number stays None."""
    out = d.get("outcome") if isinstance(d.get("outcome"), dict) else {}
    counts = out.get("counts") if isinstance(out.get("counts"), dict) else {}
    inf = d.get("inference") if isinstance(d.get("inference"), dict) else {}
    lat = inf.get("latency_ms") if isinstance(inf.get("latency_ms"), dict) else {}
    trk = d.get("tracking") if isinstance(d.get("tracking"), dict) else None
    mdl = d.get("model") if isinstance(d.get("model"), dict) else {}
    src = d.get("source_episode") if isinstance(d.get("source_episode"), dict) else {}
    if status == "completed" and out.get("end_code") in END_STATUS:      # records written before 2026-11-13 say "completed" for every self-ended run
        status = END_STATUS[out["end_code"]]
    e_ep = parse_iso_epoch(d.get("ended_iso"))                     # the run's own duration (rp["duration_s"] is only the LAST segment's)
    st_dur = (e_ep - s_ep) if e_ep is not None and s_ep is not None else None
    return {"path": run_dir, "started_iso": started, "started_epoch": s_ep, "target": d.get("target"), "record_kind": "policy",
            "mode": d.get("mode"), "stub": bool(d.get("stub")), "backend": mdl.get("backend"), "config_name": mdl.get("rollout_config"),
            "instruction": mdl.get("instruction"), "arm": arm.replace("arm_", "") if arm and arm.startswith("arm_") else arm,
            "model_ref": mdl, "source_episode": src, "cameras": d.get("cameras"),
            "queries": counts.get("queries"), "passed": None, "refused": counts.get("segments_dropped"), "sent": counts.get("segments_sent"),
            "stale": None, "duration_s": st_dur, "end_code": out.get("end_code"), "end_reason": out.get("end_reason") or reason,
            "status": status, "abnormal": (status != "completed") if status else None, "first_refusal_gate": out.get("first_refusal_gate"),
            "latency_ms_median": lat.get("median") if _num(lat.get("median")) else None, "has_images": False, "replayable": False,
            "policy": {"counts": counts, "inference": inf, "tracking": trk, "envelope": d.get("envelope"), "holds": d.get("holds"),
                       "path_check_segments": d.get("path_check_segments"), "limits_rows": d.get("limits_rows"), "segment_times_s": d.get("segment_times_s"),
                       "outcome": out},
            "tracking": trk, "hardware": d.get("hardware"), "params": d.get("params"), "approach": d.get("approach"), "replay": rp,
            "videos": videos, "video": video, "joint_log": files.get("joint_log"), "log": files.get("log"), "queries_file": files.get("queries"),
            "checks": d.get("checks"), "warnings": warns}


def read_joint_csv(path: str, max_points: int = 2000) -> dict | None:
    """joints.csv -> {t, columns, rows[, phase]} (rows decimated); the time column is the first column named like
    t/time/stamp, else the first column.  A non-numeric cell (the ``phase`` column of replay records) becomes None in ``rows``
    and, for the column named ``phase``, its text is returned in ``phase`` (one entry per returned row)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
            rd = csv.reader(f)
            header = next(rd, None)
            if not header:
                return None
            tcol = next((i for i, h in enumerate(header) if h.strip().lower() in ("t", "time", "t_s", "time_s", "stamp", "timestamp", "elapsed_s")), 0)
            pcol = next((i for i, h in enumerate(header) if h.strip().lower() == "phase"), None)
            rows, texts = [], []
            for r in rd:
                if len(r) != len(header):
                    continue
                vals = []
                for x in r:
                    try:
                        vals.append(float(x) if x.strip() != "" else None)
                    except ValueError:
                        vals.append(None)
                if vals[tcol] is None:
                    continue
                rows.append(vals)
                texts.append(r[pcol].strip() if pcol is not None else None)
    except OSError:
        return None
    idx = decimate_idx(len(rows), max_points)
    cols = [h.strip() for i, h in enumerate(header) if i != tcol]
    t0 = rows[0][tcol] if rows and rows[0][tcol] is not None else 0.0
    out_t = [round((rows[i][tcol] or 0.0) - t0, 4) for i in idx]
    out_rows = [round_floats([v for j, v in enumerate(rows[i]) if j != tcol], 5) for i in idx]
    out = {"t": out_t, "columns": cols, "rows": out_rows, "points": len(idx), "decimated_from": len(rows)}
    if pcol is not None:
        out["phase"] = [texts[i] for i in idx]
    return out


# ----------------------------------------------------------------------------------------------------- scanning
def _videos_for(cfg: Config, rid: str):
    base = rid.split("~", 1)[-1]
    v = os.path.join(cfg.groot_videos_dir, base + ".mp4")
    sh = os.path.join(cfg.groot_videos_dir, base + "_sheet.jpg")
    return (v if os.path.isfile(v) else None), (sh if os.path.isfile(sh) else None)


def scan_runs(cfg: Config, store: Store) -> tuple[list[dict], list[str]]:
    """Raw run entries (no model link, no sidecar fields): the facade adds those.  Newest first.  Each entry has
    ``id, kind, path, ...`` (see module docstring); ``_detail`` holds the series for rollout/real_infer runs."""
    warns, out, used = [], [], set()

    def uid(base, kind, di=0):
        rid = base
        if rid in used:
            rid = f"d{di}~{base}" if kind == "rollout" else f"{kind}~{base}"
        used.add(rid)
        return rid

    for di, d in enumerate(cfg.rollout_runs_dirs):
        if not os.path.isdir(d):
            warns.append(f"rollout runs dir missing: {d}")
            continue
        for e in scandir_safe(d):
            if not e.is_dir(follow_symlinks=True):
                continue
            try:
                if os.path.isfile(os.path.join(e.path, "queries.jsonl")):
                    rec = store.cache.memo("run_rollout", e.path, _rollout_sig(e.path), lambda p=e.path: parse_rollout(p))
                    s = dict(rec["summary"])
                    rid = uid(e.name, "rollout", di)
                    s.update(id=rid, kind="rollout")
                    s["video"], s["contact_sheet"] = _videos_for(cfg, rid)
                    if s.get("started_iso") is None:
                        s["started_iso"] = epoch_to_iso(ts_from_name(e.name))
                        s["started_epoch"] = parse_iso_epoch(s["started_iso"])
                    out.append(s)
                elif e.name.startswith("bag_") or os.path.isfile(os.path.join(e.path, "metadata.yaml")):
                    s = dict(store.cache.memo("run_bag", e.path, file_sig([os.path.join(e.path, "metadata.yaml")]),
                                              lambda p=e.path: parse_bag(p)))
                    s.update(id=uid(e.name, "rosbag", di), kind="rosbag", video=None, contact_sheet=None)
                    out.append(s)
            except Exception as ex:     # noqa: BLE001
                warns.append(f"run {e.name}: {type(ex).__name__}: {ex}")
    seen = set()
    try:
        for rdir, jl, rec in scan_hub_script_runs(store):
            s = dict(rec)
            base = os.path.splitext(os.path.basename(jl))[0] if jl else "script_run_" + os.path.basename(rdir)
            if jl:
                seen.add(jl)
                seen.add(os.path.realpath(jl))
            s.update(id=uid(base, "gr00t_real_infer"), kind="gr00t_real_infer", video=None, contact_sheet=None, model_link_hint="hub")
            out.append(s)
    except Exception as ex:     # noqa: BLE001
        warns.append(f"hub script runs: {type(ex).__name__}: {ex}")
    for pat in cfg.real_infer_log_globs:
        for p in sorted(glob.glob(pat)):
            for e in scandir_safe(p):
                if not e.name.endswith(".jsonl") or not e.is_file() or e.path in seen or os.path.realpath(e.path) in seen:
                    continue
                seen.add(e.path)
                try:
                    rec = store.cache.memo("run_real_infer", e.path, file_sig([e.path]), lambda q=e.path: parse_real_infer(q))
                    s = dict(rec["summary"])
                    s.update(id=uid(os.path.splitext(e.name)[0], "gr00t_real_infer"), kind="gr00t_real_infer", path=e.path,
                             video=None, contact_sheet=None)
                    out.append(s)
                except Exception as ex:     # noqa: BLE001
                    warns.append(f"real_infer {e.name}: {type(ex).__name__}: {ex}")
    trials_map: dict = {}
    try:
        out_rc, trials_map, w_rc = scan_recorded(cfg, store, uid, seen)
        out += out_rc
        warns += w_rc
    except Exception as ex:     # noqa: BLE001
        warns.append(f"recorded runs: {type(ex).__name__}: {ex}")
    for e in scandir_safe(str(store.runs_dir)):
        rj = os.path.join(e.path, "run.json")
        if e.is_dir() and os.path.isfile(rj):
            try:
                s = dict(store.cache.memo("run_replay", e.path, file_sig([rj, os.path.join(e.path, "video")]),
                                          lambda p=e.path: parse_replay(p)))
                s.update(id=uid(e.name, "policy" if s.get("record_kind") == "policy" else "replay"),
                         kind="policy" if s.get("record_kind") == "policy" else "replay", contact_sheet=None)
                out.append(s)
            except Exception as ex:     # noqa: BLE001
                warns.append(f"replay run {e.name}: {type(ex).__name__}: {ex}")
    if trials_map:
        attach_trials(out, trials_map)
    out.sort(key=lambda s: (s.get("started_epoch") or 0.0, s["id"]), reverse=True)
    return out, warns


def scan_recorded(cfg: Config, store: Store, uid, seen: set) -> tuple[list, dict, list]:
    """The runs below ``recorded_run_roots`` (see recorded.py): (run entries, {real path of a log / recorder folder: trial dict}, warnings).
    Every log is parsed once (memo by file signature, like the guides logs); a recorder folder is read for summary.json + meta.json only (its
    queries.jsonl only when it is a run of its own), never its frames/ or attn/ folders."""
    out, warns, trials = [], [], {}
    for root, mdir, ld in RC.log_dirs(cfg.recorded_run_roots):
        try:
            logs, recs = RC.split_logs_dir(ld)
            by_ts: dict = {}
            for rp in recs:
                ts = RC.rec_ts(rp)
                if ts:
                    by_ts.setdefault(ts, []).append(rp)
            paired = set()
            folder = os.path.relpath(mdir, root)
            for jl in logs:
                ts = RC.ts_of(os.path.basename(jl))
                rp = (by_ts.get(ts) or [None])[0] if ts else None
                if rp:
                    paired.add(rp)
                if jl in seen or os.path.realpath(jl) in seen:
                    continue
                seen.add(jl)
                seen.add(os.path.realpath(jl))
                try:
                    rec = store.cache.memo("run_real_infer", jl, file_sig([jl]), lambda q=jl: parse_real_infer(q))
                    s = dict(rec["summary"])
                    s.update(id=uid(os.path.splitext(os.path.basename(jl))[0], "gr00t_real_infer"), kind="gr00t_real_infer", path=jl, video=None, contact_sheet=None,
                             recorded_root=root, rec_folder=folder)
                    if rp:
                        info = store.cache.memo("run_recorder", rp, RC.rec_sig(rp), lambda p=rp: RC.recorder_info(p))
                        s["recorder"] = info
                        if info.get("end_reason"):
                            s["end_reason"] = info["end_reason"]
                        if isinstance(info.get("duration_s"), (int, float)):
                            s["duration_s"] = info["duration_s"]
                    out.append(s)
                except Exception as ex:     # noqa: BLE001
                    warns.append(f"recorded log {os.path.basename(jl)}: {type(ex).__name__}: {ex}")
            for rp in recs:
                if rp in paired or rp in seen or os.path.realpath(rp) in seen:
                    continue
                seen.add(rp)
                seen.add(os.path.realpath(rp))
                try:
                    rec = store.cache.memo("run_recorded", rp, RC.recorded_sig(rp), lambda p=rp: RC.parse_recorded(p))
                    s = dict(rec["summary"])
                    s.update(id=uid(os.path.basename(rp), "recorded"), kind="recorded", path=rp, video=None, contact_sheet=None, recorded_root=root, rec_folder=folder)
                    out.append(s)
                except Exception as ex:     # noqa: BLE001
                    warns.append(f"recorder folder {os.path.basename(rp)}: {type(ex).__name__}: {ex}")
        except Exception as ex:     # noqa: BLE001
            warns.append(f"recorded runs {ld}: {type(ex).__name__}: {ex}")
    done = set()
    for root, mdir, ld in RC.log_dirs(cfg.recorded_run_roots):                    # trials: <model folder>/trials/<session>/trials.jsonl (read each real model folder once)
        real_m = os.path.realpath(mdir)
        if real_m in done:
            continue
        done.add(real_m)
        for session, tp in RC.trial_sources(mdir):
            try:
                rows = store.cache.memo("run_trials", tp, file_sig([tp]), lambda a=tp, b=mdir, c=session: RC.parse_trials(a, b, c))
            except Exception as ex:     # noqa: BLE001
                warns.append(f"trials {session}: {type(ex).__name__}: {ex}")
                continue
            for t in rows:
                for k in ("_log_real", "_rec_real"):
                    if t.get(k):
                        trials.setdefault(t[k], t)
    return out, trials, warns


def attach_trials(runs: list, trials: dict) -> None:
    """Put the matching trial (by real path of the log or of the recorder folder) on each terminal run: ``trial`` (without the matching keys),
    ``trial_session`` and ``trial_outcome`` (derived from the labels, see recorded.derive_outcome).  Derived on every catalog build: nothing is stored."""
    for r in runs:
        if r.get("kind") not in ("gr00t_real_infer", "recorded") or r.get("script_run"):
            continue
        keys = [os.path.realpath(r["path"])] if r.get("path") else []
        rd = (r.get("recorder") or {}).get("dir")
        if rd:
            keys.append(os.path.realpath(rd))
        t = next((trials[k] for k in keys if k in trials), None)
        if t is None:
            continue
        r["trial"] = {k: v for k, v in t.items() if not k.startswith("_")}
        r["trial"]["outcome"] = _derive_trial_outcome(t.get("labels"))     # from the labels here, not the memo: a rule change applies at once
        r["trial_session"] = t.get("session")
        r["trial_outcome"] = r["trial"]["outcome"]


def _derive_trial_outcome(labels):
    from .recorded import derive_outcome
    return derive_outcome(labels)


def load_detail(entry: dict, store: Store, max_points: int = 2000) -> dict:
    """Series for one run entry (rollout / real_infer / replay); decimated to ``max_points``."""
    kind, path = entry["kind"], entry["path"]
    if kind == "rollout":
        rec = store.cache.memo("run_rollout", path, _rollout_sig(path), lambda: parse_rollout(path))
    elif kind == "recorded":
        rec = store.cache.memo("run_recorded", path, RC.recorded_sig(path), lambda: RC.parse_recorded(path))
    elif kind == "gr00t_real_infer":
        if not os.path.isfile(path):                               # a hub script run that wrote no log
            return {"series": None}
        rec = store.cache.memo("run_real_infer", path, file_sig([path]), lambda: parse_real_infer(path))
    elif kind in ("replay", "policy"):
        jl = entry.get("joint_log")
        data = read_joint_csv(os.path.join(path, jl), max_points) if isinstance(jl, str) else None
        return {"series": data, "gates_config": None}
    else:
        return {"series": None}
    d = rec.get("detail") or {}
    n = len(d.get("state") or [])
    idx = decimate_idx(n, max_points)
    t = d.get("t")
    if t is None:
        tw = d.get("t_wall") or []
        t0 = next((x for x in tw if x is not None), None)
        t = [(x - t0) if (x is not None and t0 is not None) else None for x in tw]
    imgs = run_images(path, store) if kind == "rollout" else {}
    pick = lambda arr: [arr[i] for i in idx] if arr else []      # noqa: E731
    series = {"t": round_floats(pick(t), 4), "idx": pick(d.get("idx")), "state": round_floats(pick(d.get("state")), 5),
              "verdict": pick(d.get("verdict")), "sent": pick(d.get("sent")), "latency_ms": round_floats(pick(d.get("latency_ms")), 1),
              "failed_gates": pick(d.get("failed_gates")),
              "images": [imgs.get(str(d["idx"][i]), []) for i in idx] if d.get("idx") else [],
              "joint_names": d.get("joint_names"), "points": int(len(idx)), "decimated_from": n}
    return {"series": series, "gates_config": d.get("gates_config"), "training_range": d.get("training_range")}
