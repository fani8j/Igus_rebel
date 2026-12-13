"""Terminal runs recorded under ``recorded_run_roots`` (default ``~/gr00t_models``): the logs, the recorder folders and the operator's trial labels.

Everything here only READS.  Layout (per model folder ``<root>/<m>`` or ``<root>/<group>/<m>``)::

    real_infer_logs/real_infer_<ts>.jsonl      the log of a terminal run (parsed by runs.parse_real_infer; other names: thor_back_<ts>, ...)
    real_infer_logs/<ts>_rec/                  recorder folder of the same run (paired by the ``<ts>``; ACT runs: ``front_<ts>`` / ``left_<ts>``)
        meta.json, summary.json, queries.jsonl, events.jsonl, <cam>.mp4, overview.jpg, attention.mp4, attention_share.png, importance.png
        (frames/ and attn/ hold thousands of jpgs: never opened)
    trials/<session>/trials.jsonl              one line per trial, with the operator's label per flap and the ``log`` / ``record`` of the trial

A recorder folder without a log of the same ``<ts>`` is a run of its own (kind ``recorded``).  The media of a recorder folder are only its top-level
.mp4 / .jpg / .png files (``recorder_info``), served by name from that list.
"""
from __future__ import annotations

import json
import os
import re

from .util import epoch_to_iso, file_sig, median, parse_iso_epoch, read_json, scandir_safe

LOGS_DIR = "real_infer_logs"
MEDIA_EXT = (".mp4", ".jpg", ".png")
_TS = re.compile(r"(\d{8}_\d{6})")
_REC_NAME = re.compile(r"^(?:.*_)?(\d{8}_\d{6})(?:_rec)?$")
LABELS = ("opened", "partial", "failed", "unsafe", "not attempted")
EVENT_KINDS = ("stage_start", "stage_end", "off_track_stop", "abort", "error", "stop")
_EVENT_TEXT = (("goal", "{}"), ("instruction", "{}"), ("reason", "{}"), ("steps", "{} steps"), ("rounds", "{} rounds"), ("off_track_pct", "off-track {} %"),
               ("dist_cm", "{} cm off the path"), ("ang_deg", "{} deg off"))


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def ts_of(name: str):
    m = _TS.search(name)
    return m.group(1) if m else None


# ------------------------------------------------------------------------------------------------------ finding
def log_dirs(roots) -> list:
    """[(root, model folder, real_infer_logs folder)] below the roots: ``<root>/*/real_infer_logs`` and ``<root>/*/*/real_infer_logs`` (a symlinked model
    folder is followed; a folder reached twice by its real path is listed once)."""
    out, seen = [], set()

    def add(root, mdir):
        ld = os.path.join(mdir, LOGS_DIR)
        if not os.path.isdir(ld):
            return
        real = os.path.realpath(ld)
        if real in seen:
            return
        seen.add(real)
        out.append((root, mdir, ld))

    for root in roots:
        for e in scandir_safe(root):
            if not e.is_dir():
                continue
            add(root, e.path)
            for e2 in scandir_safe(e.path):
                if e2.name != LOGS_DIR and e2.is_dir():
                    add(root, e2.path)
    return out


def split_logs_dir(ld: str):
    """(jsonl paths, recorder folder paths) of one real_infer_logs folder; one scandir, the recorder folders are only stat'ed for meta.json."""
    logs, recs = [], []
    for e in scandir_safe(ld):
        if e.name.endswith(".jsonl") and e.is_file():
            logs.append(e.path)
        elif e.is_dir() and _REC_NAME.match(e.name) and os.path.isfile(os.path.join(e.path, "meta.json")):
            recs.append(e.path)
    return logs, recs


def rec_ts(path: str):
    m = _REC_NAME.match(os.path.basename(path))
    return m.group(1) if m else None


# ------------------------------------------------------------------------------------------- the recorder folder
def rec_sig(path: str) -> list:
    return file_sig([path, os.path.join(path, "meta.json"), os.path.join(path, "summary.json")])


def recorder_info(path: str) -> dict:
    """What the run list needs from a recorder folder: summary.json, a few meta.json keys and the media files (top level only)."""
    meta, _ = read_json(os.path.join(path, "meta.json"))
    summ, _ = read_json(os.path.join(path, "summary.json"))
    meta = meta if isinstance(meta, dict) else {}
    summ = summ if isinstance(summ, dict) else {}
    base = os.path.realpath(path)
    media, names = [], set()
    for e in scandir_safe(path):
        if not e.is_file() or os.path.splitext(e.name)[1].lower() not in MEDIA_EXT:
            continue
        real = os.path.realpath(e.path)
        if not real.startswith(base + os.sep):          # a link out of the folder is not media of this run
            continue
        media.append(e.name)
        names.add(e.name)
    args = meta.get("args") if isinstance(meta.get("args"), dict) else {}
    stages = meta.get("stages") if isinstance(meta.get("stages"), list) else []
    cams = summ.get("cams") if isinstance(summ.get("cams"), list) else meta.get("cams")
    return {"dir": path, "name": os.path.basename(path), "script": meta.get("script"), "model": meta.get("model"), "mode": meta.get("mode"),
            "task": meta.get("task") or next((s.get("instruction") for s in stages if isinstance(s, dict) and s.get("instruction")), None),
            "end_reason": summ.get("end_reason"), "duration_s": summ.get("duration_s") if _num(summ.get("duration_s")) else None,
            "n_queries": summ.get("n_queries") if _num(summ.get("n_queries")) else None, "steps": summ.get("steps") if _num(summ.get("steps")) else None,
            "started": summ.get("started") or meta.get("recorder_started"), "cams": [c for c in (cams or []) if isinstance(c, str)],
            "has_summary": bool(summ), "execute": args.get("execute") is True, "fps": args.get("fps") if _num(args.get("fps")) else None,
            "arm_prefix": args.get("arm_prefix") if isinstance(args.get("arm_prefix"), str) else None,
            "goal": args.get("goal_sequence") if isinstance(args.get("goal_sequence"), str) else (args.get("flap") if isinstance(args.get("flap"), str) else None),
            "checkpoint": meta.get("checkpoint") if isinstance(meta.get("checkpoint"), str) else None,
            "media": sorted(media), "has_events": os.path.isfile(os.path.join(path, "events.jsonl")),
            "media_main": [m for m in sorted(media) if m not in ("overview.jpg",)]}


def _backend_of(script, model) -> str | None:
    t = f"{script or ''} {model or ''}".lower()
    for key, b in (("sla", "sla"), ("act", "act"), ("dit", "dit"), ("gr00t", "groot")):
        if key in t:
            return b
    return None


def parse_recorded(path: str) -> dict:
    """A recorder folder without a log as a run: {"summary", "detail"} in the shape of runs.parse_real_infer.  The state series is taken from
    ``queries.jsonl`` only when the state has exactly 6 numbers."""
    info = recorder_info(path)
    name = os.path.basename(path)
    t_s, idx, state, lat = [], [], [], []
    bad = 0
    qp = os.path.join(path, "queries.jsonl")
    try:
        with open(qp, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if not isinstance(r, dict) or "query" not in r and "n" not in r:
                    continue
                st = r.get("state")
                st = st if isinstance(st, list) and len(st) == 6 and all(_num(x) for x in st) else None
                state.append(st)
                idx.append(r.get("query", r.get("n")))
                t_s.append(r.get("dt") if _num(r.get("dt")) else None)
                lat.append(r.get("inf_ms") if _num(r.get("inf_ms")) else None)
    except OSError:
        pass
    warns = []
    if bad:
        warns.append(f"{bad} unparsable line(s) in queries.jsonl")
    if not info["has_summary"]:
        warns.append("no summary.json (the recorder did not finish)")
    ts = ts_of(name)
    ep = None
    if ts:
        import datetime
        try:
            ep = datetime.datetime.strptime(ts, "%Y%m%d_%H%M%S").timestamp()
        except ValueError:
            ep = None
    if ep is None:
        ep = parse_iso_epoch(info["started"])
    started = epoch_to_iso(ep) if ep is not None else None
    fps = info["fps"]
    dur = info["duration_s"]
    if dur is None and fps and info["steps"] is not None:
        dur = info["steps"] / fps
    summary = {"path": path, "started_iso": started, "started_epoch": parse_iso_epoch(started), "mode": "execute" if (info["mode"] == "execute" or (info["mode"] is None and info["execute"])) else "observe",
               "backend": _backend_of(info["script"], info["model"]), "config_name": info["script"], "instruction": info["task"], "arm": None,
               "queries": info["n_queries"] if info["n_queries"] is not None else len(state), "passed": None, "refused": None, "sent": None, "duration_s": dur,
               "end_code": None, "end_reason": info["end_reason"], "abnormal": None, "first_refusal_gate": None, "latency_ms_median": median([x for x in lat if x is not None]),
               "has_images": False, "replayable": sum(1 for s in state if s is not None) >= 2, "fps": fps, "goal_sequence": info["goal"], "model_type": None,
               "recorder": info, "warnings": warns}
    detail = {"idx": idx, "t_wall": [None] * len(idx), "t": t_s, "state": state, "verdict": [None] * len(idx), "sent": [None] * len(idx), "latency_ms": lat,
              "failed_gates": [[] for _ in idx], "gates_config": None, "training_range": None, "joint_names": None}
    return {"summary": summary, "detail": detail}


def recorded_sig(path: str) -> list:
    return file_sig([path, os.path.join(path, "meta.json"), os.path.join(path, "summary.json"), os.path.join(path, "queries.jsonl")])


def read_events(path: str, limit: int = 200) -> list:
    """The events a person wants to read: stage start / end, off-track stop, abort, error, stop; [{t, kind, text}] with ``t`` = seconds since the start."""
    out = []
    try:
        with open(os.path.join(path, "events.jsonl"), "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"kind"' not in line:
                    continue
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(e, dict) or e.get("kind") not in EVENT_KINDS:
                    continue
                parts = []
                for k, fmt in _EVENT_TEXT:
                    v = e.get(k)
                    if v is not None and v != "" and isinstance(v, (str, int, float)) and not isinstance(v, bool):
                        parts.append(fmt.format(v))
                out.append({"t": e.get("dt") if _num(e.get("dt")) else None, "kind": e["kind"], "text": ", ".join(parts)})
                if len(out) >= limit:
                    break
    except OSError:
        return []
    return out


# --------------------------------------------------------------------------------------------------------- trials
def derive_outcome(labels) -> str | None:
    """Outcome of a trial from its flap labels: success only when EVERY flap of the trial opened (a flap left "not attempted" after others
    were tried means the chain did not finish: 2026-12-04, aug400_dec02 trial 1 opened 2 of 4 flaps and went off-track); some opened or any
    partial -> partial; otherwise fail (``unsafe`` counts as fail).  None when no flap was attempted (nothing to judge)."""
    if not isinstance(labels, dict):
        return None
    known = [v for v in labels.values() if v in LABELS]
    att = [v for v in known if v != "not attempted"]
    if not att:
        return None
    if all(v == "opened" for v in known):
        return "success"
    if any(v in ("opened", "partial") for v in att):
        return "partial"
    return "fail"


def parse_trials(path: str, model_dir: str, session: str) -> list:
    """One trials.jsonl -> [trial dict]; ``log`` and ``record`` are made absolute (real paths, for matching) next to the text as written."""
    out = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    t = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(t, dict):
                    continue
                labels = t.get("labels") if isinstance(t.get("labels"), dict) else {}
                labels = {str(k): str(v) for k, v in labels.items()}
                auto = t.get("auto") if isinstance(t.get("auto"), dict) else {}

                def real(rel):
                    return os.path.realpath(os.path.join(model_dir, rel)) if isinstance(rel, str) and rel and "\x00" not in rel else None
                out.append({"session": session, "trial": t.get("trial"), "time": t.get("time"), "flaps": [str(x) for x in (t.get("flaps") or [])] if isinstance(t.get("flaps"), list) else [],
                            "labels": labels, "auto": {str(k): v for k, v in auto.items() if isinstance(v, dict)}, "end": t.get("end"), "exit_code": t.get("exit_code"),
                            "duration_s": t.get("duration_s") if _num(t.get("duration_s")) else None, "note": t.get("note") if isinstance(t.get("note"), str) else "",
                            "outcome": derive_outcome(labels), "unsafe": any(v == "unsafe" for v in labels.values()),
                            "_log_real": real(t.get("log")), "_rec_real": real(t.get("record"))})
    except OSError:
        return []
    return out


def trial_sources(model_dir: str) -> list:
    """[(session, trials.jsonl path)] under ``<model_dir>/trials/*/``."""
    base = os.path.join(model_dir, "trials")
    return [(e.name, os.path.join(e.path, "trials.jsonl")) for e in scandir_safe(base) if e.is_dir() and os.path.isfile(os.path.join(e.path, "trials.jsonl"))]
