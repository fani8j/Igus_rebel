"""The store directory: operator sidecar (``catalog.yaml``), scan cache, background directory sizes.

Layout of ``<store>/``::

    catalog.yaml        operator-editable facts (models / datasets / runs sections), see :data:`SCHEMA`
    cache/<ns>/*.json   cached scan summaries keyed by file signatures (path, mtime_ns, size)
    cache/sizes.json    background directory sizes
    runs/<id>/run.json  vla_hub's own run records (written by the replay job, read by runs.py)

Everything here is thread-safe; sidecar writes are atomic (tmp + rename) under ``fcntl.flock``.
Nothing is created before the first write.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import queue
import threading
from pathlib import Path

import yaml

from .util import jsonable, read_yaml

# ----------------------------------------------------------------------------------------------- sidecar schema
OUTCOMES = ("success", "partial", "fail", "unknown")
ARMS = ("left", "right", "both", "")
SCHEMA = {
    "models": {
        "dataset_ids": ("strlist", 100, 400),
        "arm": ("enum", ARMS),
        "notes": ("str", 4000),
        "offline_reports": ("strlist", 50, 500),
    },
    "datasets": {
        "notes": ("str", 4000),
        "collected_on": ("str", 40),
        "collected_by": ("str", 120),
    },
    "runs": {
        "outcome": ("enum", OUTCOMES),
        "notes": ("str", 4000),
        "model_id": ("str", 300),
    },
}
MAX_ID_LEN = 400


class SidecarError(ValueError):
    """Invalid section / id / field in a sidecar update."""


def _check_text(s: str, maxlen: int, what: str) -> str:
    if len(s) > maxlen:
        raise SidecarError(f"{what}: longer than {maxlen} characters")
    if "\x00" in s:
        raise SidecarError(f"{what}: contains a NUL character")
    return s


def validate_fields(section: str, fields: dict) -> dict:
    """Validated copy of ``fields``; value None means "remove the field".  Raises :class:`SidecarError`."""
    if section not in SCHEMA:
        raise SidecarError(f"unknown section {section!r} (allowed: {sorted(SCHEMA)})")
    if not isinstance(fields, dict):
        raise SidecarError("fields must be a mapping")
    spec = SCHEMA[section]
    out = {}
    for k, v in fields.items():
        if k not in spec:
            raise SidecarError(f"{section}: unknown field {k!r} (allowed: {sorted(spec)})")
        if v is None:
            out[k] = None
            continue
        kind = spec[k]
        if kind[0] == "str":
            if not isinstance(v, str):
                raise SidecarError(f"{section}.{k}: must be a string")
            out[k] = _check_text(v, kind[1], f"{section}.{k}")
        elif kind[0] == "enum":
            if not isinstance(v, str) or v not in kind[1]:
                raise SidecarError(f"{section}.{k}: must be one of {list(kind[1])}")
            out[k] = v
        elif kind[0] == "strlist":
            if not isinstance(v, (list, tuple)):
                raise SidecarError(f"{section}.{k}: must be a list of strings")
            if len(v) > kind[1]:
                raise SidecarError(f"{section}.{k}: more than {kind[1]} entries")
            items = []
            for i, x in enumerate(v):
                if not isinstance(x, str) or not x.strip():
                    raise SidecarError(f"{section}.{k}[{i}]: must be a non-empty string")
                items.append(_check_text(x, kind[2], f"{section}.{k}[{i}]"))
            out[k] = items
    return out


def validate_id(entry_id) -> str:
    if not isinstance(entry_id, str) or not entry_id.strip():
        raise SidecarError("id must be a non-empty string")
    if len(entry_id) > MAX_ID_LEN or any(ord(c) < 32 for c in entry_id):
        raise SidecarError("id too long or contains control characters")
    return entry_id


def _clean_section(section: str, raw) -> tuple[dict, list]:
    """Tolerant cleaning of one loaded section: drop invalid entries/fields, return (clean, warnings)."""
    warns = []
    out = {}
    if not isinstance(raw, dict):
        if raw is not None:
            warns.append(f"section {section!r} is not a mapping, ignored")
        return out, warns
    for eid, ent in raw.items():
        eid = str(eid)
        if not isinstance(ent, dict):
            warns.append(f"{section}.{eid}: not a mapping, ignored")
            continue
        good = {}
        for k, v in ent.items():
            try:
                good.update({kk: vv for kk, vv in validate_fields(section, {k: v}).items() if vv is not None})
            except SidecarError as e:
                warns.append(f"{section}.{eid}: {e}")
        if good:
            out[eid] = good
    return out, warns


class Sidecar:
    """``<store>/catalog.yaml`` plus read-only seed defaults (the sidecar always wins, per field)."""

    def __init__(self, store_dir: str | os.PathLike, seed_file: str | os.PathLike | None = None):
        self.dir = Path(store_dir)
        self.path = self.dir / "catalog.yaml"
        self._lock_path = self.dir / ".catalog.lock"
        self._tlock = threading.RLock()
        self._cache = None            # (sig, data, warnings)
        self.seed_warnings: list = []
        self.seed: dict = {s: {} for s in SCHEMA}
        self.seed_links: dict = {}
        if seed_file:
            self._load_seed(seed_file)

    def _load_seed(self, seed_file):
        data, err = read_yaml(seed_file)
        if err:
            self.seed_warnings.append(f"seed not read: {err}")
            return
        if not isinstance(data, dict):
            return
        for s in SCHEMA:
            clean, w = _clean_section(s, data.get(s))
            self.seed[s] = clean
            self.seed_warnings += [f"seed: {x}" for x in w]
        links = data.get("links")
        self.seed_links = links if isinstance(links, dict) else {}

    # ---- reading
    def _read_file(self):
        try:
            st = os.stat(self.path)
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            return {s: {} for s in SCHEMA}, [], None
        if self._cache and self._cache[0] == sig:
            return self._cache[1], self._cache[2], sig
        warns = []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f)
        except (OSError, yaml.YAMLError, ValueError) as e:
            warns.append(f"catalog.yaml unreadable ({type(e).__name__}); treated as empty")
            raw = None
        if raw is not None and not isinstance(raw, dict):
            warns.append("catalog.yaml: top level is not a mapping; treated as empty")
            raw = None
        data = {}
        for s in SCHEMA:
            data[s], w = _clean_section(s, (raw or {}).get(s))
            warns += w
        self._cache = (sig, data, warns)
        return data, warns, sig

    def load(self) -> dict:
        """The sidecar contents only (no seed): {section: {id: {field: value}}}."""
        with self._tlock:
            return self._read_file()[0]

    def warnings(self) -> list:
        with self._tlock:
            return list(self._read_file()[1]) + list(self.seed_warnings)

    def entry(self, section: str, entry_id: str) -> dict:
        """Effective entry: seed fields overridden per field by the sidecar.  ``{}`` when neither knows the id."""
        with self._tlock:
            e = dict(self.seed.get(section, {}).get(entry_id, {}))
            e.update(self.load().get(section, {}).get(entry_id, {}))
            return e

    def field_source(self, section: str, entry_id: str, name: str):
        with self._tlock:
            if name in self.load().get(section, {}).get(entry_id, {}):
                return "sidecar"
            if name in self.seed.get(section, {}).get(entry_id, {}):
                return "seed"
            return None

    def entries(self, section: str) -> dict:
        with self._tlock:
            ids = set(self.seed.get(section, {})) | set(self.load().get(section, {}))
            return {i: self.entry(section, i) for i in sorted(ids)}

    # ---- writing
    def update(self, section: str, entry_id: str, fields: dict) -> dict:
        """Validate and merge ``fields`` into ``<section>/<entry_id>`` (None removes a field), write atomically.
        Returns the effective entry.  Raises :class:`SidecarError`."""
        entry_id = validate_id(entry_id)
        clean = validate_fields(section, fields)
        with self._tlock:
            self.dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                self._cache = None                      # re-read under the file lock (another process may have written)
                data = json.loads(json.dumps(self._read_file()[0]))
                ent = data.setdefault(section, {}).setdefault(entry_id, {})
                for k, v in clean.items():
                    if v is None:
                        ent.pop(k, None)
                    else:
                        ent[k] = v
                if not ent:
                    data[section].pop(entry_id, None)
                self._write(data)
            finally:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                finally:
                    os.close(fd)
            self._cache = None
            return self.entry(section, entry_id)

    def _write(self, data: dict):
        text = ("# vla_hub sidecar: operator-editable facts that cannot be derived from the data folders.\n"
                "# Edited through the UI; hand edits are fine (the file is re-read when it changes).\n"
                + yaml.safe_dump({s: data.get(s, {}) for s in SCHEMA}, sort_keys=True, allow_unicode=True,
                                 default_flow_style=False))
        tmp = self.dir / f".catalog.yaml.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)


# ---------------------------------------------------------------------------------------------------- cache
CACHE_VERSION = 8            # 8 (2026-12-04): stages of a terminal log, recorded runs and trials; 7 (2026-11-16): hub script runs and goal_onehot on the real_infer summary; 6 (2026-11-16): GR00T action delta indices; rollout configs of imported models; 5 (2026-11-14): GR00T model variant (joint | eef) and rollout-config variant / fit; 4 (2026-11-13): run parsing changed (model-run records, end states, tracking error of old rollout logs)


class Cache:
    """Summary cache.  ``memo(ns, key, sig, compute)`` returns ``compute()`` the first time and the stored value while
    ``sig`` (a JSON-comparable file signature, see util.file_sig) is unchanged.  Memory + ``<store>/cache`` on disk
    (disk errors are ignored: the cache then lives in memory only).  Returned values must be treated as read-only."""

    def __init__(self, store_dir: str | os.PathLike):
        self.dir = Path(store_dir) / "cache"
        self._mem: dict = {}
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _norm(sig):
        return json.loads(json.dumps(sig))

    def _file(self, ns: str, key: str) -> Path:
        h = hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:24]
        return self.dir / ns / f"{h}.json"

    def memo(self, ns: str, key: str, sig, compute):
        sig = self._norm(sig)
        mk = (ns, key)
        with self._lock:
            m = self._mem.get(mk)
            if m is not None and m[0] == sig:
                self.hits += 1
                return m[1]
        f = self._file(ns, key)
        try:
            with open(f, "r", encoding="utf-8") as fh:
                rec = json.load(fh)
            if rec.get("v") == CACHE_VERSION and rec.get("key") == key and rec.get("sig") == sig:
                with self._lock:
                    self._mem[mk] = (sig, rec["value"])
                    self.hits += 1
                return rec["value"]
        except (OSError, ValueError, AttributeError):
            pass
        value = jsonable(compute())
        with self._lock:
            self.misses += 1
            self._mem[mk] = (sig, value)
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_name(f".{f.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"v": CACHE_VERSION, "key": key, "sig": sig, "value": value}, fh, allow_nan=False)
            os.replace(tmp, f)
        except (OSError, ValueError):
            pass
        return value

    def clear_memory(self):
        with self._lock:
            self._mem.clear()


# ---------------------------------------------------------------------------------------------- directory sizes
def du_bytes(path: str) -> int:
    """Apparent size of all regular files below ``path`` (symlinks not followed)."""
    total = 0
    stack = [path]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_symlink():
                            continue
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        elif e.is_file(follow_symlinks=False):
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


class SizeService:
    """Directory sizes computed by one background thread; ``get`` never blocks (returns None until known).

    A cached size is valid while its ``token`` (e.g. the dir mtime plus the mtime of meta/info.json) is unchanged."""

    def __init__(self, store_dir: str | os.PathLike, compute=du_bytes):
        self._file = Path(store_dir) / "cache" / "sizes.json"
        self._compute = compute
        self._lock = threading.Lock()
        self._sizes: dict = {}
        self._pending: set = set()
        self._q: queue.Queue = queue.Queue()
        self._thread = None
        self._idle = threading.Event()
        self._idle.set()
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        self._loaded = True
        try:
            with open(self._file, "r", encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict):
                self._sizes = {k: v for k, v in d.items() if isinstance(v, dict) and "size" in v}
        except (OSError, ValueError):
            pass

    def get(self, path: str, token) -> int | None:
        token = json.loads(json.dumps(token))
        with self._lock:
            self._load()
            rec = self._sizes.get(path)
            if rec and rec.get("token") == token:
                return rec["size"]
            if path not in self._pending:
                self._pending.add(path)
                self._idle.clear()
                self._q.put((path, token))
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(target=self._run, name="vla_hub-du", daemon=True)
                    self._thread.start()
        return None

    def _run(self):
        while True:
            try:
                path, token = self._q.get(timeout=1.0)
            except queue.Empty:
                with self._lock:
                    if self._q.empty():
                        self._thread = None
                        return
                continue
            try:
                size = int(self._compute(path))
                with self._lock:
                    self._sizes[path] = {"token": token, "size": size}
                    self._persist()
            except Exception:       # noqa: BLE001  a failing du must not kill the service
                pass
            finally:
                with self._lock:
                    self._pending.discard(path)
                    if not self._pending:
                        self._idle.set()

    def _persist(self):
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._file.with_name(f".sizes.{os.getpid()}.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._sizes, f)
            os.replace(tmp, self._file)
        except OSError:
            pass

    def wait_idle(self, timeout: float = 10.0) -> bool:
        return self._idle.wait(timeout)


class Store:
    """Bundles the sidecar, cache and size service of one store directory."""

    def __init__(self, store_dir: str | os.PathLike, seed_file=None, fallback: bool = False):
        self.dir = Path(store_dir)
        self.fallback = bool(fallback)
        self.sidecar = Sidecar(self.dir, seed_file)
        self.cache = Cache(self.dir)
        self.sizes = SizeService(self.dir)

    @property
    def runs_dir(self) -> Path:
        return self.dir / "runs"

    def info(self) -> dict:
        anc = self.dir
        while not anc.exists() and anc != anc.parent:
            anc = anc.parent
        return {"dir": str(self.dir), "exists": self.dir.is_dir(), "fallback": self.fallback,
                "writable": os.access(anc, os.W_OK | os.X_OK), "sidecar": str(self.sidecar.path),
                "sidecar_exists": self.sidecar.path.is_file()}
