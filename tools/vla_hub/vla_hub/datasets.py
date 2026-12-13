"""LeRobot dataset scanning and the episode viewer data.

Dataset ids
-----------
``id`` = POSIX path of the dataset directory relative to the ``datasets_roots`` entry that contains it, e.g.
``mocap_right_31oct_clean_v1`` or ``mocap_right_front_flap_31oct_raw/mocap_right_2`` (raw sets hold several datasets one
level down).  If two roots produce the same id the later one is prefixed ``r<N>~`` (N = root index).  Ids may contain
``/``; quote them for URLs.

Discovery looks at most two levels deep (root/<name> and root/<name>/<sub>); folders without ``meta/info.json`` (mask
folders, ``real_right_3nov_src30``...) are not datasets and are skipped.  The loader of ``tools/mocap_dataset`` is reused.
"""
from __future__ import annotations

import os
import re
import sys
import threading
from collections import OrderedDict
from pathlib import Path


from .config import Config, TOOL_DIR
from .store import Store
from .util import decimate_idx, file_sig, jsonable, read_json, round_floats, scandir_safe

_LE = None
_LE_LOCK = threading.Lock()


def lerobot(cfg: Config | None = None):
    """Import (once) ``lerobot_episode`` from ``tools/mocap_dataset``."""
    global _LE
    with _LE_LOCK:
        if _LE is None:
            for p in ([cfg.mocap_dataset_dir] if cfg else []) + [str(TOOL_DIR.parent / "mocap_dataset")]:
                if os.path.isdir(p):
                    if p not in sys.path:
                        sys.path.insert(0, p)
                    break
            import lerobot_episode  # noqa: E402
            _LE = lerobot_episode
        return _LE


def warm_reader(cfg: Config | None, paths) -> bool:
    """Load the episode reader (pyarrow) and do one small parquet read, so the first episode page does not pay the first-read cost
    (about 0.4-1 s, +78 MB resident; operator 2026-11-26: "78 mb is fine").  Reads only a small meta file of the first dataset that has one;
    never raises."""
    try:
        le = lerobot(cfg)
        pq = le.pq
        for p in paths or ():
            for rel in ("meta/tasks.parquet",):
                f = os.path.join(p, rel)
                if os.path.isfile(f) and os.path.getsize(f) <= 4 * 1024 * 1024:
                    pq.read_table(f)
                    return True
        return False
    except Exception:                                   # the first real read tries again and reports the problem itself
        return False


KIND_RANK = {"clean": 0, "raw": 1, "augmented": 2, "unknown": 3, "scratch": 4}
_SUFFIX = re.compile(r"__.*$")


def strip_variant(name: str) -> str:
    """``mocap_right_2_ep001__bg1`` -> ``mocap_right_2_ep001`` (augmented/resampled copy suffix)."""
    return _SUFFIX.sub("", name)


# --------------------------------------------------------------------------------------------------- discovery
def discover(cfg: Config) -> tuple[list[dict], list[str]]:
    """[{id, path, root}] for every dataset below the roots, plus warnings (missing roots)."""
    le = lerobot(cfg)
    found, warns, seen = [], [], set()
    for ri, root in enumerate(cfg.datasets_roots):
        if not os.path.isdir(root):
            warns.append(f"datasets root missing: {root}")
            continue
        cands = []
        for e in scandir_safe(root):
            if not e.is_dir(follow_symlinks=True):
                continue
            if le.is_dataset(e.path):
                cands.append((e.name, e.path))
            else:
                for s in scandir_safe(e.path):
                    if s.is_dir(follow_symlinks=True) and le.is_dataset(s.path):
                        cands.append((f"{e.name}/{s.name}", s.path))
        for rel, path in cands:
            did = rel if rel not in seen else f"r{ri}~{rel}"
            seen.add(did)
            found.append({"id": did, "path": path, "root": root})
    return found, warns


# ---------------------------------------------------------------------------------------------------- summary
def _first_existing(*paths):
    for p in paths:
        if os.path.isfile(p):
            return p
    return None


def _meta_files(path: str) -> dict:
    return {
        "info": os.path.join(path, "meta", "info.json"),
        "preprocess": _first_existing(os.path.join(path, "PREPROCESS.json"), os.path.join(path, "meta", "PREPROCESS.json")),
        "augment": _first_existing(os.path.join(path, "AUGMENT.json"), os.path.join(path, "meta", "AUGMENT.json")),
        "source_episodes": os.path.join(path, "meta", "source_episodes.json"),
        "episodes_jsonl": os.path.join(path, "meta", "episodes.jsonl"),
    }


def _episode_parquets(path: str) -> list[str]:
    out = []
    for dp, _dn, fn in os.walk(os.path.join(path, "meta", "episodes")):
        out += [os.path.join(dp, f) for f in fn if f.endswith(".parquet")]
    return sorted(out)


def dataset_sig(path: str) -> list:
    mf = _meta_files(path)
    files = [mf["info"], mf["source_episodes"], mf["episodes_jsonl"]] + [v for k, v in mf.items() if k in ("preprocess", "augment") and v]
    files += _episode_parquets(path)
    return file_sig(files)


def guess_kind(rel_id: str, version: str | None, has_pre: bool, has_aug: bool) -> str:
    low = rel_id.lower()
    if low.startswith("_scratch") or "/_scratch" in low or "scratch" in low:
        return "scratch"
    if has_aug:
        return "augmented"
    if has_pre:
        return "clean"
    if "raw" in low or (version or "").startswith("v2"):
        return "raw"
    if "clean" in low:
        return "clean"
    return "raw" if version else "unknown"


def _parents_of(pre, aug, src_eps) -> list:
    out = []
    for d in (aug, pre):
        if isinstance(d, dict):
            for k in ("source_dataset", "source_root", "mask_dataset"):
                v = d.get(k)
                if isinstance(v, str) and v and v not in out:
                    out.append(v)
    if not out and isinstance(src_eps, list):
        for r in src_eps:
            v = r.get("source_dataset") or r.get("source_path") if isinstance(r, dict) else None
            if isinstance(v, str) and v not in out:
                out.append(v)
            if len(out) >= 5:
                break
    return out


def _arm_hint(names, pre, source_names):
    a = ((pre or {}).get("parameters") or {}).get("arm") if isinstance(pre, dict) else None
    if isinstance(a, str) and a:
        return a
    lr = {"arm_left": 0, "arm_right": 0}
    for s in source_names:
        if re.search(r"(^|_)left(_|$)", s):
            lr["arm_left"] += 1
        if re.search(r"(^|_)right(_|$)", s):
            lr["arm_right"] += 1
    if lr["arm_left"] != lr["arm_right"]:
        return max(lr, key=lr.get)
    return None


def compute_summary(path: str, rel_id: str, cfg: Config | None = None) -> dict:
    """Everything cheap about one dataset (no frame data).  Never raises: problems go to ``warnings``."""
    le = lerobot(cfg)
    warns: list = []
    name = os.path.basename(path)
    mf = _meta_files(path)
    info, err = read_json(mf["info"])
    if err or not isinstance(info, dict):
        return {"path": path, "name": name, "version": None, "robot_type": None, "episodes": None, "frames": None, "fps": None,
                "duration_s": None, "tasks": [], "cameras": [], "arms": [], "active_arm": None,
                "kind": guess_kind(rel_id, None, False, False), "provenance": {}, "source_names": [],
                "warnings": [err or "info.json is not an object"]}
    pre = read_json(mf["preprocess"])[0] if mf["preprocess"] else None
    aug = read_json(mf["augment"])[0] if mf["augment"] else None
    src, _ = read_json(mf["source_episodes"]) if os.path.isfile(mf["source_episodes"]) else (None, None)
    rows = []
    try:
        rows = le.episode_rows(path)
    except Exception as e:      # noqa: BLE001
        warns.append(f"episode rows unreadable: {type(e).__name__}: {str(e)[:150]}")
    fps = info.get("fps")
    lengths = [int(r.get("length") or 0) for r in rows]
    frames = info.get("total_frames")
    if not isinstance(frames, int) and lengths:
        frames = sum(lengths)
    episodes = len(rows) if rows else info.get("total_episodes")
    if rows and isinstance(info.get("total_episodes"), int) and info["total_episodes"] != len(rows):
        warns.append(f"info.json says {info['total_episodes']} episodes, episode table has {len(rows)}")
    tasks = []
    for r in rows:
        for t in (r.get("tasks") or []):
            if isinstance(t, str) and t not in tasks:
                tasks.append(t)
    feats = info.get("features") if isinstance(info.get("features"), dict) else {}
    cams = []
    for k, f in feats.items():
        if isinstance(f, dict) and f.get("dtype") == "video":
            fi = f.get("info") or {}
            shape = f.get("shape") or []
            cams.append({"key": k, "name": k.split("observation.images.", 1)[-1],
                         "width": fi.get("video.width") or (shape[1] if len(shape) > 1 else None),
                         "height": fi.get("video.height") or (shape[0] if shape else None),
                         "codec": fi.get("video.codec")})
    names = ((feats.get("observation.state") or {}).get("names")) or []
    arms = le.detect_arms(list(names)) if isinstance(names, list) else []
    if isinstance(src, list):
        source_names = [strip_variant(str(r.get("source"))) for r in src if isinstance(r, dict) and r.get("source")]
    else:
        source_names = [strip_variant(str(r["source"])) for r in rows if isinstance(r.get("source"), str) and r["source"]]
    if not source_names and rows:           # raw recordings: the loader's own episode labels (<folder>_epNNN)
        source_names = [strip_variant(le.episode_name(Path(path), int(r["episode_index"]), len(rows), r)) for r in rows]
    source_names = sorted(set(source_names))
    version = str(info.get("codebase_version") or "")
    kind = guess_kind(rel_id, version, bool(pre), bool(aug))
    parents = _parents_of(pre, aug, src)
    prov = {"kind": kind, "parents": parents, "created": (aug or pre or {}).get("created") if isinstance(aug or pre, dict) else None,
            "tool": (aug or {}).get("tool") if isinstance(aug, dict) else ("preprocess.py" if pre else None),
            "command": ((aug or pre or {}).get("command") if isinstance(aug or pre, dict) else None)}
    pb = ", ".join(os.path.basename(p.rstrip("/")) for p in parents[:3])
    prov["summary"] = (f"augmented ({prov['tool']}) from {pb}" if aug else f"preprocessed from {pb}" if pre
                       else f"raw recording ({len(source_names)} sources)" if source_names else "raw recording")
    return {"path": path, "name": name, "version": version or None, "robot_type": info.get("robot_type"),
            "episodes": episodes, "frames": frames, "fps": fps,
            "duration_s": (frames / fps) if isinstance(frames, int) and isinstance(fps, (int, float)) and fps else None,
            "tasks": tasks, "cameras": cams, "arms": arms, "active_arm": _arm_hint(names, pre, source_names),
            "kind": kind, "provenance": prov, "source_names": source_names, "warnings": warns}


def scan_datasets(cfg: Config, store: Store) -> tuple[list[dict], list[str]]:
    """Summaries of all datasets (cached per dataset by file signature).  ``size_bytes`` is None until the background
    du finished."""
    found, warns = discover(cfg)
    out = []
    for d in found:
        try:
            s = store.cache.memo("dataset", d["path"], dataset_sig(d["path"]),
                                 lambda d=d: compute_summary(d["path"], d["id"], cfg))
        except Exception as e:      # noqa: BLE001
            warns.append(f"dataset {d['id']}: {type(e).__name__}: {e}")
            continue
        s = dict(s)
        s["id"] = d["id"]
        try:
            token = [os.stat(d["path"]).st_mtime_ns, os.stat(os.path.join(d["path"], "meta", "info.json")).st_mtime_ns]
        except OSError:
            token = None
        s["size_bytes"] = store.sizes.get(d["path"], token)
        out.append(s)
    return out, warns


# ------------------------------------------------------------------------------------------------------ episodes
def dataset_episodes(path: str, store: Store, cfg: Config | None = None) -> list[dict]:
    """Rows: index, name, length, duration_s, task, source (+ ``meta`` extras of v2.1 rows)."""
    le = lerobot(cfg)

    def compute():
        root = Path(path)
        rows = le.episode_rows(root)
        info = read_json(os.path.join(path, "meta", "info.json"))[0] or {}
        fps = info.get("fps")
        src, _ = read_json(os.path.join(path, "meta", "source_episodes.json"))
        src_by_idx = {}
        if isinstance(src, list):
            for r in src:
                if isinstance(r, dict) and "episode_index" in r:
                    src_by_idx[int(r["episode_index"])] = r.get("source")
        out = []
        for r in rows:
            i = int(r["episode_index"])
            ln = int(r.get("length") or 0)
            tasks = r.get("tasks") or [""]
            meta = {k: v for k, v in r.items() if not (k.startswith(("stats/", "videos/", "data/", "meta/")) or k in (
                "episode_index", "tasks", "length", "dataset_from_index", "dataset_to_index", "source"))}
            out.append({"index": i, "name": le.episode_name(root, i, len(rows), r), "length": ln,
                        "duration_s": (ln / fps) if fps else None, "task": str(tasks[0]) if tasks else "",
                        "source": src_by_idx.get(i) or (r.get("source") if isinstance(r.get("source"), str) else None),
                        "meta": meta})
        return out

    return store.cache.memo("dsep", path, dataset_sig(path), compute)


class EpisodeReader:
    """Loads episode series for the viewer; keeps the last few loaded episodes (LRU) so scrubbing re-requests are cheap."""

    def __init__(self, cfg: Config | None = None, capacity: int = 3):
        self.cfg = cfg
        self.capacity = capacity
        self._lru: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def _load(self, path: str, episode: int):
        le = lerobot(self.cfg)
        key = (path, int(episode), tuple(map(tuple, file_sig([os.path.join(path, "meta", "info.json")]))))
        with self._lock:
            ep = self._lru.get(key)
            if ep is not None:
                self._lru.move_to_end(key)
                return ep
        ep = le.load_episode(path, int(episode))
        with self._lock:
            self._lru[key] = ep
            while len(self._lru) > self.capacity:
                self._lru.popitem(last=False)
        return ep

    def series(self, path: str, episode: int, max_points: int = 2000, store: Store | None = None) -> dict:
        """``{fps, t, arms: {arm: {state, action, joint_names}}, joint_names, videos, task, active_arm, ...}``, decimated
        evenly to at most ``max_points`` samples (``decimated_from`` gives the original frame count)."""
        le = lerobot(self.cfg)
        ep = self._load(path, episode)
        n = len(ep.timestamp)
        idx = decimate_idx(n, max_points)
        arms = {}
        for a in ep.arms:
            arms[a] = {"state": round_floats(ep.arm(a, "state")[idx].tolist()),
                       "action": round_floats(ep.arm(a, "action")[idx].tolist()),
                       "joint_names": [f"{a}_joint{i}" for i in range(1, 7)]}
        try:
            active = ep.active_arm()
        except Exception:       # noqa: BLE001
            active = None
        row = None
        try:
            if store is not None:
                rows = store.cache.memo("dsrows", path, dataset_sig(path), lambda: [
                    {k: v for k, v in r.items() if k == "episode_index" or k.startswith("videos/")} for r in le.episode_rows(path)])
            else:
                rows = [{k: v for k, v in r.items() if k == "episode_index" or k.startswith("videos/")} for r in le.episode_rows(path)]
            row = next((r for r in rows if r.get("episode_index") == int(episode)), None)
        except Exception:       # noqa: BLE001
            row = None
        dur = float(ep.timestamp[-1] - ep.timestamp[0]) + (1.0 / ep.fps if ep.fps else 0.0) if n else 0.0
        videos = []
        root = Path(path).resolve()
        for key, (vpath, from_s) in ep.videos.items():
            to_s = None
            if row is not None and f"videos/{key}/to_timestamp" in row:
                to_s = row[f"videos/{key}/to_timestamp"]
            if to_s is None:
                to_s = from_s + dur
            try:
                rel = Path(vpath).resolve().relative_to(root).as_posix()
            except ValueError:
                rel = None
            videos.append({"key": key, "name": key.split("observation.images.", 1)[-1], "path": str(vpath), "relpath": rel,
                           "from_s": float(from_s), "to_s": float(to_s), "exists": os.path.isfile(vpath)})
        return jsonable({"dataset_path": path, "episode": int(episode), "name": ep.name, "version": ep.version, "fps": ep.fps,
                         "task": ep.task, "frames": n, "decimated_from": n, "points": int(len(idx)),
                         "t": round_floats(ep.timestamp[idx].tolist(), 4), "arms": arms, "active_arm": active,
                         "joint_names": {a: arms[a]["joint_names"] for a in arms}, "state_names": list(ep.names),
                         "videos": videos, "meta": ep.meta})
