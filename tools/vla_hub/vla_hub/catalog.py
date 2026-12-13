"""Facade used by the server: ``Catalog(config)``.  All return values are JSON-serialisable (``allow_nan=False``).

Ids (all round-trip: an id from a ``list_*`` call works in the matching detail call; ids may contain ``/``)
  dataset  path relative to its datasets root, e.g. ``mocap_right_front_flap_31oct_raw/mocap_right_2`` (datasets.py)
  model    TurboVLA run id (``mocap31-10k``) or GR00T checkpoint folder name (``real_right_3flaps``) (models.py)
  run      rollout dir name (``20261110_020124``), ``bag_<ts>``, ``real_infer_<ts>`` or a replay dir (runs.py)
  report   folder / markdown file name under ``<groot_home>/share``
Media: ``resolve_media(kind, id, relpath)`` with kind in ``dataset | run | run_video | report``.

Scan results are kept in memory for ``memo_ttl_s`` seconds (config, default 30 s) on top of the on-disk cache in the store;
``refresh()`` drops them.  After that time the old result is still handed out while one background thread rescans (``Catalog._get``),
so a slow drive never makes a page wait; only the first read and the read after ``refresh()`` / ``invalidate()`` wait for the scan.  The sidecar (``update_sidecar``) is the only thing written, and only into the store dir.
"""
from __future__ import annotations

import csv
import datetime
import logging
import math
import os
import re
import threading
import time
from pathlib import Path

from . import datasets as ds
from . import model_import as mi
from . import models as md
from . import runs as rn
from .config import Config
from .store import SCHEMA, Store
from .util import file_sig, jsonable, read_json, scandir_safe

LOG = logging.getLogger("vla_hub.catalog")

ALLOWED_MEDIA_EXT = (".mp4", ".jpg", ".png")
MEDIA_KINDS = ("dataset", "run", "run_video", "run_rec", "report")
_DS_DROP = {"source_names"}
_MODEL_DROP = {"set_root", "offline_episodes", "offline_evals", "source_datasets", "bundle"}
_RUN_DROP = {"started_epoch", "joints", "bad_lines", "server_sha256", "model_type"}


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _median(v):
    s = sorted(v)
    n = len(s)
    return None if not n else (s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0)


def model_run_stats(mid: str, runs: list, outcome_of) -> dict:
    """Per-model statistics over what the run records really contain (read-only; nothing is invented).

    ``inference``: rollout logs, GR00T real-infer logs and hub MODEL RUNS (``kind: "policy"``, mock) linked to the model (end state:
    completed / stopped / refused / unfinished for rollouts with an end record or not; a real-infer log has none -> ``not_recorded``).
    Runs with ``stub: true`` (a stub policy server answered, no model ran) are listed on the runs page but NEVER counted here;
    ``policy.stub`` says how many were left out.
    ``policy``: the model runs that count: per mode, how each ended (``end_code``), how many segments were sent.
    ``replays``: robot replay records whose SOURCE is a run of this model (a replay itself has no model).
    ``tracking_error_deg``: over every run of the model that has a tracking number: ``max`` = the worst, ``mean`` = mean of the per-run worst
    errors, ``rms_mean`` = mean of the per-run RMS (hub model runs only: old rollout logs have only ``exec.max_tracking_err``, per goal), ``n``
    / ``rms_n`` = how many runs the numbers come from.
    ``inference_ms``: over the inference runs their median query latency: ``mean`` / ``min`` / ``max`` of the per-run medians, ``median`` of
    the per-run medians and ``p95`` = the largest per-run 95th percentile (model runs only).  With ``n == 0`` the value is None ("not recorded")."""
    pol_all = [r for r in runs if r.get("kind") == "policy" and r.get("model_id") == mid]
    pol = [r for r in pol_all if not r.get("stub")]
    inf = [r for r in runs if r.get("model_id") == mid and r.get("kind") in ("rollout", "gr00t_real_infer", "recorded")] + pol
    rep = [r for r in runs if r.get("kind") == "replay" and r.get("source_model_id") == mid]
    ended_i = {"completed": 0, "stopped": 0, "refused": 0, "failed": 0, "unfinished": 0, "not_recorded": 0}
    for r in inf:
        if r["kind"] == "policy":
            st = r.get("status")
            ended_i[st if st in ended_i else "unfinished" if st in (None, "running") else "failed"] += 1
        elif r["kind"] != "rollout":
            ended_i["not_recorded"] += 1
        elif not r.get("has_end"):
            ended_i["unfinished"] += 1
        elif r.get("end_code") == 3:
            ended_i["refused"] += 1
        elif r.get("abnormal"):
            ended_i["stopped"] += 1
        else:
            ended_i["completed"] += 1
    ended_r = {"completed": 0, "stopped": 0, "refused": 0, "failed": 0, "not_recorded": 0}
    for r in rep:
        ended_r[r.get("status") if r.get("status") in ended_r else "not_recorded"] += 1
    outcomes = {o: 0 for o in ("success", "partial", "fail", "unknown")}
    for r in inf + rep:
        o = outcome_of(r["id"])
        outcomes[o if o in outcomes else "unknown"] += 1
    mx, rms = [], []
    for r in rep:
        if isinstance(r.get("replay"), dict) and _num(r["replay"].get("worst_track_err_deg")):
            mx.append(r["replay"]["worst_track_err_deg"])
    for r in inf:
        t = r.get("tracking") if isinstance(r.get("tracking"), dict) else None
        if t and t.get("segments") == 0:                      # a model run that sent no segment (refused at its first query) has no tracking error
            t = None
        if t and _num(t.get("max_err_deg")):
            mx.append(t["max_err_deg"])
        if t and _num(t.get("rms_err_deg")):
            rms.append(t["rms_err_deg"])
    lat = [r["latency_ms_median"] for r in inf if _num(r.get("latency_ms_median"))]
    p95 = [((r.get("policy") or {}).get("inference") or {}).get("latency_ms", {}).get("p95") for r in pol]
    p95 = [x for x in p95 if _num(x)]
    modes = {"observe": 0, "execute": 0}
    ends: dict = {}
    by_status = {"completed": 0, "stopped": 0, "refused": 0, "failed": 0}
    for r in pol:
        by_status[r.get("status") if r.get("status") in by_status else "failed"] += 1
        if r.get("mode") in modes:
            modes[r["mode"]] += 1
        e = r.get("end_code") or "not_recorded"
        ends[e] = ends.get(e, 0) + 1
    gaps = [((r.get("policy") or {}).get("inference") or {}).get("eef_gap_cm") for r in pol]
    gaps = [g for g in gaps if isinstance(g, dict) and _num(g.get("median"))]
    out = {"inference": {"count": len(inf), "ended": ended_i}, "replays": {"count": len(rep), "ended": ended_r}, "outcomes": outcomes,
            "policy": {"count": len(pol), "stub": len(pol_all) - len(pol), "modes": modes, "ended": ends, "status": by_status,
                       "segments_sent": sum(r.get("sent") or 0 for r in pol)},
            "tracking_error_deg": {"n": len(mx), "mean": (sum(mx) / len(mx)) if mx else None, "max": max(mx) if mx else None,
                                   "rms_n": len(rms), "rms_mean": (sum(rms) / len(rms)) if rms else None},
            "inference_ms": {"n": len(lat), "mean": (sum(lat) / len(lat)) if lat else None, "min": min(lat) if lat else None,
                             "max": max(lat) if lat else None, "median": _median(lat), "p95": max(p95) if p95 else None}}
    if gaps:                                              # additive, EEF models only: the eef gap (cm) of the model runs that count
        out["eef_gap_cm"] = {"n": len(gaps), "median": _median([g["median"] for g in gaps]), "max": max(g["max"] for g in gaps if _num(g.get("max")))
                             if any(_num(g.get("max")) for g in gaps) else None}
    return out


class NotFound(KeyError):
    """Unknown dataset / model / run / report id (or episode)."""

    def __str__(self):
        return str(self.args[0]) if self.args else "not found"


class MediaError(Exception):
    """Refused media path.  ``status`` is the suggested HTTP status (400 bad request, 403 outside base, 404 missing)."""

    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def _ref(path: str) -> str:
    return os.path.realpath(path)


class _State:
    pass


def _real_infer_model(r: dict, groot_home: str, models: dict, mt_models: dict):
    """(model id, link kind) of a gr00t_real_infer run (the sidecar was asked before).  Order:
    1. a hub script run names its model in command.json: ``hub`` (exact);
    2. a folder name on the log's path (below ``groot_home``) that is a catalog model id, the deepest one: ``folder``;
    3. the old guess from ``--model-type`` (``real_infer_model_types`` of the seed): ``seed``, but NEVER when the log's args say
       ``goal_onehot: true`` and never for a log under a ``guides`` folder (those models are not model A / B);
    4. no model: (None, None)."""
    if r.get("model_link_hint") == "hub":
        hid = r.get("model_hint")
        return (hid, "hub") if hid in models else (None, None)
    path = os.path.abspath(str(r.get("path") or ""))
    rroot = r.get("recorded_root")                      # a run found below a recorded_run_roots entry: the folder names below THAT root (the unresolved path: a symlinked model folder keeps its own name)
    try:
        rel = os.path.relpath(path, os.path.abspath(rroot or groot_home))
    except ValueError:
        rel = ""
    parts = [] if rel.startswith("..") else rel.split(os.sep)[:-1]
    for name in reversed(parts):
        if name in models:
            return name, "folder"
    if rroot or r.get("kind") == "recorded":            # a recorded run is never linked by a guess
        return None, None
    under_guides = "guides" in os.path.normpath(path).split(os.sep)
    mt = r.get("model_type")
    if mt in mt_models and mt_models[mt] in models and r.get("goal_onehot") is not True and not under_guides:
        return mt_models[mt], "seed"
    return None, None


class Catalog:
    def __init__(self, config: Config, memo_ttl_s: float | None = None):
        self.cfg = config
        self.store = Store(config.store_dir, config.seed_file, config.store_fallback)
        self.reader = ds.EpisodeReader(config)
        self.ttl = config.memo_ttl_s if memo_ttl_s is None else float(memo_ttl_s)
        self._lock = threading.RLock()
        self._bg_lock = threading.Lock()                 # guards _bg_running only
        self._bg_running = False
        self._state: _State | None = None
        self._state_t = 0.0
        self._gen = 0                                    # bumped by refresh()/invalidate(): a build that started before is discarded
        self._reports = None
        self._reports_t = 0.0
        self.active_import_tmps: set = set()            # names of the running imports' own .import-* folders (not leftovers); each import adds / removes only its own

    # ------------------------------------------------------------------------------------------------ state
    def refresh(self):
        with self._lock:
            self._gen += 1
            self._state = None
            self._reports = None
            self.store.cache.clear_memory()

    def invalidate(self):
        """The next read rebuilds the state (the per-folder parse results stay memoised by their file signatures, so this is cheap)."""
        with self._lock:
            self._gen += 1
            self._state = None

    def _get(self) -> _State:
        """The catalog state.  A state older than the memo time is still handed out at once while ONE background thread rebuilds it
        (2026-11-17: a busy external drive made a rebuild take minutes and every page waited behind it).  It blocks only when there is
        no state: the first read, and after refresh() / invalidate() (the caller changed something and needs the new state).
        A memo time of 0 (tests) keeps the old behaviour: every read rebuilds."""
        st = self._state                                 # one reference read: no lock needed
        if st is not None and self.ttl > 0:
            if (time.monotonic() - self._state_t) > self.ttl:
                self._rebuild_in_background()
            return st
        with self._lock:
            if self._state is None or (time.monotonic() - self._state_t) > self.ttl:
                self._state = self._build()
                self._state_t = time.monotonic()
            return self._state

    def warm(self) -> None:
        """Build the state now if there is none (the hub calls this once from a background thread after it starts listening, so the first
        page does not wait for the whole scan).  Same build as the first read would do; never raises."""
        try:
            st = self._get()
        except Exception as e:                           # the first real read tries again and reports the problem itself
            print(f"[catalog] warm-up failed: {type(e).__name__}: {e}", flush=True)
            return
        ds.warm_reader(self.cfg, [d.get("path") for d in (getattr(st, "datasets", None) or []) if isinstance(d, dict) and d.get("path")])

    def _rebuild_in_background(self):
        with self._bg_lock:
            if self._bg_running:
                return
            self._bg_running = True
        threading.Thread(target=self._bg_rebuild, name="vh-catalog-rebuild", daemon=True).start()

    def _bg_rebuild(self):
        try:
            with self._lock:
                if self._state is not None and (time.monotonic() - self._state_t) <= self.ttl:
                    return                               # rebuilt by someone else meanwhile
                gen = self._gen
            st = self._build()                           # NOT under the lock: readers keep getting the old state meanwhile
            with self._lock:
                if gen == self._gen:                     # a refresh()/invalidate() since the start: this build is stale, drop it
                    self._state = st
                    self._state_t = time.monotonic()
        except Exception as e:                           # keep the old state; the next read tries again
            print(f"[catalog] background rebuild failed: {type(e).__name__}: {e}", flush=True)
        finally:
            with self._bg_lock:
                self._bg_running = False

    def _build(self) -> _State:
        t0 = time.monotonic()
        st = self._build_timed()
        LOG.info("catalog build took %.2f s", time.monotonic() - t0)
        return st

    def _build_timed(self) -> _State:
        cfg, store = self.cfg, self.store
        st = _State()
        warns: list = list(cfg.warnings)
        warns += store.sidecar.warnings()
        # 1 datasets
        t_ds = time.monotonic()
        dsl, w = ds.scan_datasets(cfg, store)
        t_ds = time.monotonic() - t_ds
        warns += w
        st.datasets = dsl
        st.ds_by_id = {d["id"]: d for d in dsl}
        st.ds_by_real = {_ref(d["path"]): d["id"] for d in dsl}
        # 2 models (raw)
        tv, w1 = md.scan_turbovla(cfg, store)
        gr, w2 = md.scan_groot(cfg, store)
        warns += w1 + w2
        # models added from the page (Add a model): their generated rollout configs are linked like the seed ones (the seed wins on a clash);
        # the ones that are not GR00T (ACT / LeRobot, DiT) are models of their own, never runnable from the hub
        imported, iw = mi.load_imported(store.dir)
        warns += iw
        st.imported = imported
        others, w4 = md.scan_other_models(cfg, imported, store)
        warns += w4
        taken = {m["id"] for m in tv + gr}
        for m in [o for o in others if o["id"] in taken]:
            warns.append(f"model {m['id']}: an imported model of another kind has the name of a model on the drive: not listed")
        others = [o for o in others if o["id"] not in taken]
        st.image_fit, fw = mi.load_image_fit(store.dir)
        warns += fw
        raw_models = tv + gr + others
        st.raw_models = {m["id"]: m for m in raw_models}
        st.profiles = md.parse_profiles(cfg)
        st.rollout_cfgs = md.parse_rollout_configs(cfg, store)
        # 3 runs + linking
        t_rn = time.monotonic()
        runs_l, w3 = rn.scan_runs(cfg, store)
        t_rn = time.monotonic() - t_rn
        LOG.info("catalog sections: datasets %.2f s, runs %.2f s", t_ds, t_rn)
        warns += w3
        links = store.sidecar.seed_links if isinstance(store.sidecar.seed_links, dict) else {}
        st.rc_models = dict(mi.imported_rollout_links(imported))
        st.rc_models.update(links.get("rollout_config_models") or {})
        warns += [f"leftover of an interrupted import: {n} in the models folder (nothing deletes it; remove it by hand when no import is running)"
                  for n in sorted(set(mi.leftover_imports(cfg.groot_checkpoints_dir, self.active_import_tmps.copy()) + mi.leftover_imports(cfg.models_dir, self.active_import_tmps.copy())))]
        prof_by_sha = {p["sha256"]: p for p in st.profiles if p.get("sha256")}
        cfg_by_name = {c["name"]: c for c in st.rollout_cfgs}
        rc_models = st.rc_models
        mt_models = links.get("real_infer_model_types") or {}
        model_of_ckpt = {}
        for m in tv:
            model_of_ckpt[_ref(m["path"])] = m["id"]
        run_by_id = {r["id"]: r for r in runs_l}
        for r in runs_l:
            r["model_id"], r["model_link"] = None, None
            if r["kind"] == "policy":                          # a model run on the mock robot: its record names the model
                pid = (r.get("model_ref") or {}).get("id")
                if pid in st.raw_models:
                    r["model_id"], r["model_link"] = pid, "record"
                dsid = (r.get("source_episode") or {}).get("dataset")
                r["source_dataset_id"] = dsid
                continue
            if r["kind"] == "replay":                          # a replay on the robot has no model (its source may; see below)
                continue
            side = store.sidecar.entry("runs", r["id"])
            mid = side.get("model_id")
            if mid and mid in st.raw_models:
                r["model_id"], r["model_link"] = mid, "sidecar"
                continue
            if r["kind"] in ("gr00t_real_infer", "recorded"):
                r["model_id"], r["model_link"] = _real_infer_model(r, cfg.groot_home, st.raw_models, mt_models)
                continue
            sha = r.get("server_sha256") or (cfg_by_name.get(r.get("config_name")) or {}).get("sha256")
            prof = prof_by_sha.get(sha) if sha else None
            if prof and prof.get("checkpoint"):
                ck = _ref(prof["checkpoint"])
                for base, i in model_of_ckpt.items():
                    if ck.startswith(base + os.sep):
                        r["model_id"], r["model_link"] = i, "sha"
                        break
            if r["model_id"] is None and r.get("config_name") in rc_models and rc_models[r["config_name"]] in st.raw_models:
                r["model_id"], r["model_link"] = rc_models[r["config_name"]], "seed"
            if r["model_id"] is None and r.get("model_type") in mt_models and mt_models[r["model_type"]] in st.raw_models:
                r["model_id"], r["model_link"] = mt_models[r["model_type"]], "seed"
        for r in runs_l:
            if r["kind"] == "replay":                          # what was replayed: dataset episode or an inference run (never counted for a model)
                src = r.get("source") if isinstance(r.get("source"), dict) else {}
                sig = src.get("signal")
                r["source_run_id"] = r["source_model_id"] = r["source_dataset_id"] = None
                if src.get("type") == "run" and src.get("run_path"):
                    rid = os.path.basename(str(src["run_path"]).rstrip("/"))
                    srun = run_by_id.get(rid)
                    r["source_run_id"] = srun["id"] if srun else rid
                    r["source_model_id"] = srun.get("model_id") if srun else None
                    r["source_text"] = f"run {rid}" + (f" ({sig})" if sig else "")
                elif src.get("type") == "dataset" and src.get("dataset_path"):
                    real = _ref(str(src["dataset_path"]))
                    did = st.ds_by_real.get(real) or os.path.basename(str(src["dataset_path"]).rstrip("/"))
                    r["source_dataset_id"] = did
                    r["source_text"] = f"dataset {did} episode {src.get('episode', 0)}" + (f" ({sig})" if sig else "")
                else:
                    r["source_text"] = None
                r["signal"] = sig
            if r.get("arm") is None and r.get("model_id"):
                r["arm"] = (st.raw_models[r["model_id"]] or {}).get("arm")
        st.runs = runs_l
        st.run_by_id = run_by_id
        # 4 models enriched
        st.models = {}
        for m in raw_models:
            st.models[m["id"]] = self._enrich_model(m, st, warns)
        # 5 datasets enriched
        used: dict = {}
        for mid, m in st.models.items():
            for did in m["dataset_ids"]:
                used.setdefault(did, []).append(mid)
        for d in dsl:
            d["used_by_models"] = sorted(used.get(d["id"], []))
            d["provenance"] = dict(d.get("provenance") or {})
            pids = []
            for p in d["provenance"].get("parents", []):
                rp = _ref(p)
                for real, did in st.ds_by_real.items():
                    if (real == rp or real.startswith(rp + os.sep)) and did != d["id"] and did not in pids:
                        pids.append(did)
            d["provenance"]["parent_ids"] = pids
            side = store.sidecar.entry("datasets", d["id"])
            for k in ("notes", "collected_on", "collected_by"):
                d[k] = side.get(k, "")
            for w_ in d.get("warnings", []):
                warns.append(f"dataset {d['id']}: {w_}")
        warns += self._reports_state()[1]
        st.warnings = warns
        return st

    def _enrich_model(self, m: dict, st: _State, warns: list) -> dict:
        store, cfg = self.store, self.cfg
        mid = m["id"]
        entry = store.sidecar.entry("models", mid)
        out = dict(m)
        side_arm = entry.get("arm")
        out["arm"] = side_arm if side_arm else m.get("arm")
        out["arm_source"] = "sidecar" if side_arm else ("derived" if m.get("arm") else None)
        try:
            out["set"] = os.path.relpath(m["set_root"], cfg.turbovla_home) if m.get("set_root") else None
        except ValueError:
            out["set"] = None
        # dataset link
        ids, link, basis, overlap = [], "none", None, {}
        if "dataset_ids" in entry:
            ids = list(entry["dataset_ids"])
            link = "sidecar" if ids else "none"
            basis = store.sidecar.field_source("models", mid, "dataset_ids")
            missing = [i for i in ids if i not in st.ds_by_id]
            if missing:
                warns.append(f"model {mid}: linked dataset id(s) not found on disk: {missing}")
        elif m["backend"] == "turbovla":
            names = {ds.strip_variant(n) for n in (m.get("train_episodes") or []) + (m.get("heldout_episodes") or [])}
            for d in st.datasets:
                n = len(names & set(d.get("source_names") or []))
                if n:
                    overlap[d["id"]] = n
            by_path = [st.ds_by_real[_ref(p)] for p in m.get("source_datasets") or [] if _ref(p) in st.ds_by_real]
            if by_path:
                ids, link, basis = by_path, "auto", "split.json camera_mapping.source_dataset"
            elif overlap:
                best = max(overlap.values())
                cands = [i for i, n in overlap.items() if n == best]
                rank = min(ds.KIND_RANK.get(st.ds_by_id[i]["kind"], 3) for i in cands)
                cands = [i for i in cands if ds.KIND_RANK.get(st.ds_by_id[i]["kind"], 3) == rank]
                # still tied: the dataset whose episode count is closest to the training episodes (a superset loses)
                fit = {i: abs(len(st.ds_by_id[i].get("source_names") or []) - len(names)) for i in cands}
                ids = sorted(i for i in cands if fit[i] == min(fit.values()))
                link, basis = "auto", "episode name overlap with source_episodes.json"
        out["dataset_ids"] = ids
        out["dataset_link"] = link
        out["dataset_link_basis"] = basis
        out["dataset_overlap"] = overlap
        # offline
        if m["backend"] == "turbovla":
            rows = list(m.get("offline") or [])
            best = m.get("offline_best")
        else:
            rows = []
            paths = [self._resolve_report_path(p) for p in entry.get("offline_reports", [])]
            auto = []
            for e in scandir_safe(cfg.groot_logs_dir):
                if e.name.startswith("offline_") and e.name.endswith(".json") and e.path not in paths:
                    s = md.summarise_offline_json(e.path, store)
                    if mid in (s.get("args_text") or "") or (m.get("path") and m["path"] in (s.get("args_text") or "")):
                        auto.append(e.path)
            for p in paths + auto:
                s = md.summarise_offline_json(p, store)
                if "all" not in s:
                    warns.append(f"model {mid}: offline report {p}: {s.get('error')}")
                    continue
                rows.append({"eval": os.path.splitext(os.path.basename(p))[0], "step": None, "variant": None, "arm": out["arm"],
                             "source": "offline_json" if p in paths else "offline_json(auto)", "path": p, **s["all"],
                             "groups": s.get("groups"), "dataset": s.get("dataset")})
            best = md.best_row(rows)
        out["offline"] = {"rows": rows, "best": best}
        out["offline_episodes"] = list(m.get("offline_episodes") or [])
        # inference profiles / rollout configs
        profs = []
        if m["backend"] == "turbovla":
            base = _ref(m["path"]) + os.sep
            for p in st.profiles:
                if p.get("checkpoint") and _ref(p["checkpoint"]).startswith(base):
                    sm = re.search(r"steps_(\d+)(_ema)?_pytorch_model", p["checkpoint"])
                    profs.append({"kind": "profile", "name": p["name"], "file": p["file"], "match": "path",
                                  "step": int(sm.group(1)) if sm else None, "ema": bool(sm and sm.group(2)),
                                  "language": p["language"], "sha256_pinned": bool(p["sha256"])})
                    for c in st.rollout_cfgs:
                        if p.get("sha256") and c.get("sha256") == p["sha256"]:
                            profs.append({"kind": "rollout_config", "name": c["name"], "file": c["file"], "match": "sha",
                                          "instruction": c.get("instruction"), "arm": c.get("arm"), "variant": c.get("variant"), "fit": c.get("fit"),
                                          "camera_keys": c.get("camera_keys"), "video_size": c.get("video_size")})
        rc_models = st.rc_models
        for c in st.rollout_cfgs:
            if rc_models.get(c["name"]) == mid:
                profs.append({"kind": "rollout_config", "name": c["name"], "file": c["file"], "match": "import" if c.get("imported") else "seed",
                              "imported": bool(c.get("imported")), "goal_instructions": c.get("goal_instructions"),
                              "instruction": c.get("instruction"), "arm": c.get("arm"), "variant": c.get("variant"), "fit": c.get("fit"),
                              "camera_keys": c.get("camera_keys"), "video_size": c.get("video_size")})
                if m["backend"] == "groot" and m.get("variant") and c.get("variant") and c["variant"] != m["variant"]:
                    warns.append(f"model {mid}: rollout config {c['name']} is for {c['variant']} checkpoints, the checkpoint is a {m['variant']} model "
                                 "(its modality says so): a model run with it would be refused by the server cross-check")
        out["inference_profiles"] = profs
        out["imported"] = st.imported.get(mid)                # {imported_at, archive, runs_like, rollout_config, script} of a model added from the page, else None
        # how the training images were made 640x480: set on the model page, else what the import form said, else not known (information only: no run reads it)
        fit_set, fit_imp = st.image_fit.get(mid), (st.imported.get(mid) or {}).get("image_fit")
        out["image_fit"] = fit_set or fit_imp or "unknown"
        out["image_fit_source"] = "page" if fit_set else ("import" if fit_imp else None)
        if m["backend"] in md.OTHER_KINDS:
            out["runnable"] = False
            name = m.get("train_dataset_name")
            rid = ((m.get("info") or {}).get("dataset_repo_id")) or ""
            out["train_dataset_id"] = next((d for d in (name, rid, rid.split("/")[-1] if rid else None) if d and d in st.ds_by_id), None) or next(
                (i for i in st.ds_by_id if name and i.split("/")[-1] == name), None)
        # real runs
        eff = lambda rid: self._effective_outcome(st.run_by_id.get(rid), store.sidecar.entry("runs", rid))[0]     # noqa: E731  your rating, else the trial labels
        agg = {"count": 0, "execute": 0, "observe": 0, "completed": 0, "stopped": 0, "refused": 0, "unfinished": 0,
               "no_end_info": 0, "queries": 0, "outcomes": {o: 0 for o in ("success", "partial", "fail", "unknown")}}
        for r in st.runs:
            if r.get("model_id") != mid or r["kind"] not in ("rollout", "gr00t_real_infer", "recorded"):
                continue
            agg["count"] += 1
            if r.get("mode") == "execute":
                agg["execute"] += 1
            elif r.get("mode") == "observe":
                agg["observe"] += 1
            agg["queries"] += r.get("queries") or 0
            if r["kind"] == "rollout":
                if not r.get("has_end"):
                    agg["unfinished"] += 1
                elif r.get("end_code") == 3:
                    agg["refused"] += 1
                elif r.get("abnormal"):
                    agg["stopped"] += 1
                else:
                    agg["completed"] += 1
            else:
                agg["no_end_info"] += 1
            agg["outcomes"][eff(r["id"])] += 1
        out["real_runs"] = agg
        out["run_stats"] = model_run_stats(mid, st.runs, eff)
        out["script_tally"] = rn.model_tally(st.runs, mid, eff)   # once per catalog build, not per request
        out["notes"] = entry.get("notes", "")
        out["size_bytes"] = sum(s.get("size_bytes") or 0 for s in m.get("steps") or []) or None
        out["mtime_iso"] = datetime.datetime.fromtimestamp(m["mtime"]).isoformat(timespec="seconds") if m.get("mtime") else None
        for w_ in m.get("warnings", []):
            warns.append(f"model {mid}: {w_}")
        return out

    def _resolve_report_path(self, p: str) -> str:
        if os.path.isabs(p):
            return p
        for base in (self.cfg.groot_home, self.cfg.groot_logs_dir):
            q = os.path.join(base, p)
            if os.path.exists(q):
                return q
        return os.path.join(self.cfg.groot_home, p)

    # -------------------------------------------------------------------------------------------------- overview
    def overview(self) -> dict:
        st = self._get()
        cfg = self.cfg
        roots = [{"kind": "drive", "path": cfg.drive_root}]
        roots += [{"kind": "datasets", "path": p} for p in cfg.datasets_roots]
        roots += [{"kind": "turbovla_home", "path": cfg.turbovla_home}, {"kind": "groot_home", "path": cfg.groot_home}]
        roots += [{"kind": "rollout_runs", "path": p} for p in cfg.rollout_runs_dirs]
        for r in roots:
            r["exists"] = os.path.isdir(r["path"])
            r["status"] = "mounted" if r["exists"] else "missing"
        by_kind: dict = {}
        for r in st.runs:
            by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
        models = list(st.models.values())
        return jsonable({
            "counts": {"datasets": len(st.datasets),
                       "models": {"total": len(models), "turbovla": sum(m["backend"] == "turbovla" for m in models),
                                  "groot": sum(m["backend"] == "groot" for m in models)},
                       "runs": {"total": len(st.runs), **by_kind}, "reports": len(self._reports_state()[0])},
            "roots": roots, "warnings": list(st.warnings), "store": {**self.store.info(), "fallback": self.store.fallback},
            "config_source": cfg.source})

    # ------------------------------------------------------------------------------------------------- datasets
    def list_datasets(self) -> list:
        st = self._get()
        return jsonable([{k: v for k, v in d.items() if k not in _DS_DROP} for d in st.datasets])

    def _dataset(self, dataset_id: str) -> dict:
        d = self._get().ds_by_id.get(dataset_id)
        if d is None:
            raise NotFound(f"unknown dataset {dataset_id!r}")
        return d

    def dataset_episodes(self, dataset_id: str) -> list:
        d = self._dataset(dataset_id)
        try:
            return jsonable(ds.dataset_episodes(d["path"], self.store, self.cfg))
        except Exception as e:      # noqa: BLE001
            raise NotFound(f"dataset {dataset_id!r}: the episode list cannot be read ({type(e).__name__})")

    def episode_series(self, dataset_id: str, episode: int, max_points: int = 2000) -> dict:
        d = self._dataset(dataset_id)
        try:
            out = self.reader.series(d["path"], int(episode), int(max_points), self.store)
        except (ValueError, KeyError, IndexError):        # the text of these errors names disk paths: not shown
            raise NotFound(f"dataset {dataset_id!r} has no episode {episode}")
        except (FileNotFoundError, OSError) as e:
            raise NotFound(f"dataset {dataset_id!r} episode {episode}: its data files cannot be read ({type(e).__name__})")
        out["dataset_id"] = dataset_id
        for v in out["videos"]:
            v["media"] = {"kind": "dataset", "id": dataset_id, "relpath": v.get("relpath")}
        return out                                        # series() already returns jsonable() output and the two added keys are plain str / None: a second walk of the ~90k numbers only cost time

    def episode_video_relpath(self, dataset_id: str, episode: int, key: str) -> str:
        """Path (relative to the dataset folder) of the mp4 holding camera ``key`` (``head`` or ``observation.images.head``)
        of one episode, for ``resolve_media("dataset", ...)``.  Cheap: uses the episode cache of ``episode_series``."""
        d = self._dataset(dataset_id)
        k = key if str(key).startswith("observation.images.") else f"observation.images.{key}"
        try:
            vpath = self.reader._load(d["path"], int(episode)).videos[k][0]
        except (ValueError, KeyError, IndexError, FileNotFoundError, OSError, TypeError) as e:
            raise NotFound(f"dataset {dataset_id!r} episode {episode}: no video {key!r} ({type(e).__name__})")
        try:
            return Path(vpath).resolve().relative_to(Path(d["path"]).resolve()).as_posix()
        except ValueError:
            raise MediaError("video lies outside the dataset folder", 403)

    # --------------------------------------------------------------------------------------------------- models
    def list_models(self) -> list:
        st = self._get()
        return jsonable([{k: v for k, v in m.items() if k not in _MODEL_DROP} for m in st.models.values()])

    def peek_models(self):
        """The models of the catalog state that ALREADY exists (stale is fine), else None; never builds the catalog on the calling thread.  With no
        state a background build is started and the caller asks again later.  (A memo time of 0, the tests, rebuilds on every read by design.)"""
        st = self._state
        if st is None:
            if self.ttl <= 0:
                return self.list_models()
            self._rebuild_in_background()
            return None
        return jsonable([{k: v for k, v in m.items() if k not in _MODEL_DROP} for m in st.models.values()])

    def model_detail(self, model_id: str) -> dict:
        st = self._get()
        m = st.models.get(model_id)
        if m is None:
            raise NotFound(f"unknown model {model_id!r}")
        out = {k: v for k, v in m.items() if k not in ("set_root", "offline_evals", "source_datasets", "bundle")}
        out["offline_evals"] = m.get("offline_evals") or []
        out["bundle"] = m.get("bundle")
        out["source_datasets"] = m.get("source_datasets") or []
        if m["backend"] == "turbovla":
            out["training_curve"] = md.training_curve_turbovla(m["path"], self.store)
        elif m["backend"] in md.OTHER_KINDS:
            out["training_curve"] = {"metric": "loss", "points": [], "validation": [], "n": 0}
        else:
            out["training_curve"] = md.training_curve_groot(m, self.store)
        if m.get("imported"):                                  # the small extra files of the archive (README, notes, scripts): text for reading, never run
            out["extra_files"] = mi.read_extra_files(self.store.dir, model_id)
        return jsonable(out)

    # ----------------------------------------------------------------------------------------------------- runs
    @staticmethod
    def _effective_outcome(r: dict | None, side: dict) -> tuple:
        """(outcome, source): the operator's rating in the hub always wins; else the outcome derived from the trial labels of the run (``trial_outcome``,
        computed by recorded.derive_outcome on every catalog build; nothing is written to the sidecar); else ``unknown``.  Source: hub | trial | None."""
        o = side.get("outcome", "unknown")
        if o in ("success", "partial", "fail"):
            return o, "hub"
        t = (r or {}).get("trial_outcome")
        if t in ("success", "partial", "fail"):
            return t, "trial"
        return "unknown", None

    def _public_run(self, r: dict) -> dict:
        side = self.store.sidecar.entry("runs", r["id"])
        e = {k: v for k, v in r.items() if k not in _RUN_DROP}
        e["outcome"], e["outcome_source"] = self._effective_outcome(r, side)
        e["hub_outcome"] = side.get("outcome", "unknown")
        e["notes"] = side.get("notes", "")
        e["model_id"] = r.get("model_id")
        e["model_link"] = r.get("model_link")
        return e

    def list_runs(self) -> list:
        return jsonable([self._public_run(r) for r in self._get().runs])

    def run_detail(self, run_id: str) -> dict:
        st = self._get()
        r = st.run_by_id.get(run_id)
        if r is None:
            raise NotFound(f"unknown run {run_id!r}")
        out = self._public_run(r)
        det = rn.load_detail(r, self.store)
        out["series"] = det.get("series")
        out["gate_limits"] = {"gates": det.get("gates_config"), "training_range": det.get("training_range")}
        if r["kind"] in ("replay", "policy"):
            rec, _ = read_json(os.path.join(r["path"], "run.json"))
            out["record"] = rec
        rinfo = r.get("recorder")
        if isinstance(rinfo, dict) and rinfo.get("dir") and rinfo.get("has_events"):
            ep = os.path.join(rinfo["dir"], "events.jsonl")
            out["events"] = self.store.cache.memo("run_events", ep, file_sig([ep]), lambda: rn.RC.read_events(rinfo["dir"]))
        return jsonable(out)

    # --------------------------------------------------------------------------------------------------- reports
    def _reports_state(self):
        with self._lock:
            if self._reports is None or (time.monotonic() - self._reports_t) > self.ttl:
                self._reports = self._scan_reports()
                self._reports_t = time.monotonic()
            return self._reports

    def _scan_reports(self):
        share = self.cfg.groot_share_dir
        warns, out = [], []
        if not os.path.isdir(share):
            return [], [f"groot share dir missing: {share}"]
        for e in scandir_safe(share):
            try:
                if e.is_dir():
                    sig = file_sig([e.path] + [os.path.join(e.path, n) for n in ("stats.json", "stats.csv", "README.md")])
                    out.append(self.store.cache.memo("report", e.path, sig, lambda p=e.path: self._report_folder(p)))
                elif e.name.endswith(".md") and e.is_file():
                    out.append(self.store.cache.memo("report", e.path, file_sig([e.path]), lambda p=e.path: self._report_md(p)))
            except Exception as ex:     # noqa: BLE001
                warns.append(f"report {e.name}: {type(ex).__name__}: {ex}")
        return sorted(out, key=lambda r: (r.get("date") or "", r["id"]), reverse=True), warns

    @staticmethod
    def _title_of(path: str, default: str) -> str:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("#"):
                        return line.lstrip("# ").strip()[:200] or default
        except OSError:
            pass
        return default

    @staticmethod
    def _date_guess(name: str, path: str):
        m = re.search(r"(20\d{2})(\d{2})(\d{2})", name)
        if m:
            try:
                return datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
            except ValueError:
                pass
        try:
            return datetime.date.fromtimestamp(os.stat(path).st_mtime).isoformat()
        except OSError:
            return None

    def _report_md(self, path: str) -> dict:
        name = os.path.basename(path)
        return {"id": name, "kind": "markdown", "path": path, "title": self._title_of(path, name),
                "date": self._date_guess(name, path), "md_files": [name], "videos": [], "images": [], "stats": None}

    def _report_folder(self, path: str) -> dict:
        name = os.path.basename(path)
        mds, imgs, vids = [], [], []
        for e in scandir_safe(path):
            if e.is_file() and e.name.lower().endswith(".md"):
                mds.append(e.name)
            elif e.is_file() and e.name.lower().endswith((".jpg", ".png")) and len(imgs) < 20:
                imgs.append(e.name)
        for e in scandir_safe(os.path.join(path, "videos")):
            if e.is_file() and e.name.lower().endswith(".mp4") and len(vids) < 300:
                vids.append(f"videos/{e.name}")
        main = "README.md" if "README.md" in mds else (mds[0] if mds else None)
        stats = None
        sj = os.path.join(path, "stats.json")
        if os.path.isfile(sj):
            d, _ = read_json(sj)
            if isinstance(d, list) and d and all(isinstance(x, dict) for x in d):
                cols = list(dict.fromkeys(k for x in d for k in x))
                stats = {"source": "stats.json", "columns": cols, "rows": d[:500], "n": len(d)}
        if stats is None and os.path.isfile(os.path.join(path, "stats.csv")):
            try:
                with open(os.path.join(path, "stats.csv"), "r", encoding="utf-8", errors="replace", newline="") as f:
                    rows = list(csv.DictReader(f))
                stats = {"source": "stats.csv", "columns": list(rows[0]) if rows else [], "rows": rows[:500], "n": len(rows)}
            except (OSError, csv.Error):
                stats = None
        return {"id": name, "kind": "folder", "path": path, "title": self._title_of(os.path.join(path, main), name) if main else name,
                "date": self._date_guess(name, path), "md_files": sorted(mds), "videos": vids, "images": imgs, "stats": stats}

    def list_reports(self) -> list:
        return jsonable(self._reports_state()[0])

    def _report(self, report_id: str) -> dict:
        for r in self._reports_state()[0]:
            if r["id"] == report_id:
                return r
        raise NotFound(f"unknown report {report_id!r}")

    def read_report_text(self, report_id: str, relpath: str | None = None, max_bytes: int = 300000) -> dict:
        """Markdown text of a report (``relpath`` of a .md inside a folder report; default: its first/README markdown)."""
        r = self._report(report_id)
        if r["kind"] == "markdown":
            full = r["path"]
        else:
            rel = relpath or (r["md_files"][0] if r["md_files"] else None)
            if not rel:
                raise NotFound(f"report {report_id!r} has no markdown file")
            full = self._safe_join(r["path"], rel, (".md",))
        try:
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                text = f.read(int(max_bytes) + 1)
        except OSError as e:
            raise NotFound(str(e))
        return {"id": report_id, "path": full, "text": text[:max_bytes], "truncated": len(text) > max_bytes}

    # --------------------------------------------------------------------------------------------------- sidecar
    def update_sidecar(self, section: str, entry_id: str, fields: dict) -> dict:
        """Validate + write ``<store>/catalog.yaml``; returns the effective entry.  Raises ``SidecarError`` (ValueError)."""
        out = self.store.sidecar.update(section, entry_id, fields)
        with self._lock:
            self._gen += 1
            self._state = None          # links (dataset_ids, run model_id...) may have changed
        return jsonable(out)

    def sidecar(self) -> dict:
        """Effective sidecar (seed defaults overridden by the file), for the editor UI."""
        return jsonable({s: self.store.sidecar.entries(s) for s in SCHEMA})

    # ----------------------------------------------------------------------------------------------------- media
    @staticmethod
    def _safe_join(base: str, relpath, exts) -> str:
        if not isinstance(relpath, str) or not relpath or "\x00" in relpath:
            raise MediaError("empty or invalid path", 400)
        norm = relpath.replace("\\", "/")
        if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm) or os.path.isabs(relpath):
            raise MediaError("absolute paths are not allowed", 400)
        if ".." in norm.split("/"):
            raise MediaError("'..' is not allowed", 400)
        b = os.path.realpath(base)
        full = os.path.realpath(os.path.join(b, norm))
        if not (full == b or full.startswith(b + os.sep)):
            raise MediaError("path escapes its directory", 403)
        if os.path.splitext(full)[1].lower() not in exts:
            raise MediaError(f"extension not allowed (allowed: {', '.join(exts)})", 403)
        if not os.path.isfile(full):
            raise MediaError("not found", 404)
        return full

    def resolve_media(self, kind: str, entry_id: str, relpath: str = "") -> str:
        """Absolute real path of a media file, only if it lies inside the directory of the dataset (``dataset``), run
        (``run``: images of a rollout, video of a replay) or report (``report``) and has extension .mp4/.jpg/.png.
        ``run_video`` serves the rollout's ``<groot_home>/videos/<id>.mp4`` (relpath ignored).  Raises :class:`MediaError`
        (also for unknown ids)."""
        st = self._get()
        if kind == "dataset":
            d = st.ds_by_id.get(entry_id)
            if d is None:
                raise MediaError("unknown dataset", 404)
            return self._safe_join(d["path"], relpath, ALLOWED_MEDIA_EXT)
        if kind == "run":
            r = st.run_by_id.get(entry_id)
            if r is None or r["kind"] not in ("rollout", "replay"):
                raise MediaError("unknown run or run without media", 404)
            return self._safe_join(r["path"], relpath, ALLOWED_MEDIA_EXT)
        if kind == "run_rec":
            r = st.run_by_id.get(entry_id)
            rec = r.get("recorder") if r else None
            if not isinstance(rec, dict) or not rec.get("dir"):
                raise MediaError("unknown run or run without recorder media", 404)
            if not isinstance(relpath, str) or relpath not in (rec.get("media") or []):          # only the top-level media files the scan found; the request names none else
                raise MediaError("not a media file of this recorder folder", 404)
            return self._safe_join(rec["dir"], relpath, ALLOWED_MEDIA_EXT)
        if kind == "run_video":
            r = st.run_by_id.get(entry_id)
            v = r.get("video") if r else None
            if not v:
                raise MediaError("run has no video", 404)
            return self._safe_join(os.path.dirname(v), os.path.basename(v), ALLOWED_MEDIA_EXT)
        if kind == "report":
            try:
                rep = self._report(entry_id)
            except NotFound:
                raise MediaError("unknown report", 404)
            if rep["kind"] != "folder":
                raise MediaError("report has no media", 404)
            return self._safe_join(rep["path"], relpath, ALLOWED_MEDIA_EXT)
        raise MediaError(f"unknown media kind {kind!r} (allowed: {', '.join(MEDIA_KINDS)})", 400)

    def close(self):
        pass
