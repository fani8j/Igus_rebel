"""Keep a copy of ONE GR00T model step on an internal SSD (no ROS, no HTTP).

Layout (per configured location)::

    <location>/<model_id>/<step folder name>/                    exactly the files of the step folder on the drive (same relative paths)
    <location>/<model_id>/<step folder name>.vla_hub_copy.json   the manifest, NEXT TO the folder (schema, model_id, step, source, created_iso,
                                                                 per file: rel, size, source_mtime_ns, local_mtime_ns, sha256)
    <location>/<model_id>/<step folder name>.partial/            only while a copy runs (removed by a failed or cancelled copy)

The drive copy is the reference.  :meth:`LocalCopies.find_valid` returns the local path only while every local file and every source file
still has the size / mtime of the manifest (stat only, no hashing); otherwise it says why in plain words.

The copy itself is a child process of the hub (``python3 -m vla_hub.local_copy copy ...``, started through ``JobRegistry`` kind
``model_copy`` with ``nice -n 19`` and ``ionice -c3``): it copies into ``.partial``, hashes what it READ from the source, re-reads every
local file and compares, writes the manifest atomically and renames ``.partial``.  Progress lines on stdout:
``PROGRESS <copy|verify> <done bytes> <total bytes> <bytes per second>``; the last line is ``DONE <bytes>``, a failure is ``ERROR: <sentence>``.

Removal deletes only ``<location>/<model_id>/<step folder>`` (or its ``.partial``) and its manifest, only inside the configured location
after ``realpath``, never through a symlink.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import stat
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .jobs import JobBusy, JobRegistry

SCHEMA = "vla_hub_model_copy/v1"
MANIFEST_SUFFIX = ".vla_hub_copy.json"
PARTIAL_SUFFIX = ".partial"
LOCK_NAME = ".copy.lock"
CHUNK = 8 * 1024 * 1024
KIND = "model_copy"
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
PROGRESS_RE = re.compile(r"^PROGRESS (copy|verify) (\d+) (\d+) (\d+)$")


class CopyError(Exception):
    """A refusal or failure with a sentence the operator can act on."""

    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.message, self.status = message, status


class Cancelled(Exception):
    pass


def gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.1f} MB"


def paths_for(root: str, model_id: str, step_name: str) -> dict:
    if not isinstance(model_id, str) or not SAFE_NAME_RE.match(model_id) or model_id.endswith((".", PARTIAL_SUFFIX)):
        raise CopyError(f"the model id {model_id!r} cannot be used as a folder name; no copy can be made of it")
    if not isinstance(step_name, str) or not SAFE_NAME_RE.match(step_name):
        raise CopyError(f"the step folder name {step_name!r} cannot be used in a copy")
    mdir = os.path.join(root, model_id)
    final = os.path.join(mdir, step_name)
    return {"model_dir": mdir, "final": final, "partial": final + PARTIAL_SUFFIX, "manifest": final + MANIFEST_SUFFIX}


def scan_dir(root: str) -> Dict[str, dict]:
    """{rel path: {size, mtime_ns}} of every file below ``root`` (stat only).  A symlink, socket, device or other special entry refuses the
    whole scan.  Empty folders are not recorded."""
    out: Dict[str, dict] = {}

    def walk(d: str, prefix: str) -> None:
        try:
            it = list(os.scandir(d))
        except OSError as e:
            raise CopyError(f"cannot read {d}: {e.strerror or e}") from None
        for e in it:
            rel = prefix + e.name
            try:
                st = e.stat(follow_symlinks=False)
            except OSError as ex:
                raise CopyError(f"cannot read {rel}: {ex.strerror or ex}") from None
            mode = st.st_mode
            if stat.S_ISLNK(mode):
                raise CopyError(f"{rel} is a symbolic link: a copy of this model step is refused (links are never followed)")
            if stat.S_ISDIR(mode):
                walk(e.path, rel + "/")
            elif stat.S_ISREG(mode):
                out[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
            else:
                raise CopyError(f"{rel} is not a plain file (socket, device or pipe): a copy of this model step is refused")
    walk(root, "")
    return out


def nearest_existing(p: str) -> str:
    p = os.path.abspath(p)
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return p


def free_bytes(path: str) -> int:
    sv = os.statvfs(nearest_existing(path))
    return sv.f_bavail * sv.f_frsize


def space_refusal(free: int, size: int, min_free: int) -> Optional[str]:
    """None when ``free - size >= min_free``, else the sentence with the numbers."""
    if free - size >= min_free:
        return None
    mf = f"{min_free / 1e9:.0f}" if min_free % 10 ** 9 == 0 else f"{min_free / 1e9:.1f}"
    return f"needs {gb(size)} and must leave {mf} GB free; {gb(free)} free"


def _sha_of_file(path: str, on_bytes: Optional[Callable[[int], None]] = None, drop_cache: bool = False) -> str:
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        if drop_cache and hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)        # so the check reads the disk, not the page cache
            except OSError:
                pass
        while True:
            b = os.read(fd, CHUNK)
            if not b:
                break
            h.update(b)
            if on_bytes:
                on_bytes(len(b))
    finally:
        os.close(fd)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------ manifest checks
def read_manifest(path: str) -> Tuple[Optional[dict], Optional[str]]:
    try:
        st = os.lstat(path)
    except OSError:
        return None, "missing"
    if not stat.S_ISREG(st.st_mode):
        return None, "the record of the copy is not a plain file"
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None, "the record of the copy cannot be read"
    if (not isinstance(d, dict) or d.get("schema") != SCHEMA or not isinstance(d.get("files"), list)
            or not all(isinstance(x, dict) and isinstance(x.get("rel"), str) and isinstance(x.get("size"), int)
                       and isinstance(x.get("source_mtime_ns"), int) and isinstance(x.get("local_mtime_ns"), int) for x in d["files"])):
        return None, "the record of the copy is not in the expected format"
    return d, None


def validate_copy(final: str, manifest_path: str, model_id: str, source_path: str) -> Tuple[bool, str, Optional[dict]]:
    """(valid, reason, manifest).  Stat only.  ``reason`` is plain words, '' when valid."""
    man, err = read_manifest(manifest_path)
    if man is None:
        if err == "missing":
            if os.path.lexists(final):
                return False, "the folder of the copy has no record next to it (the copy was not finished or was changed by hand)", None
            return False, "missing", None
        return False, err or "the record of the copy cannot be read", None
    if man.get("model_id") != model_id:
        return False, f"the record belongs to another model ({man.get('model_id')!r})", man
    src = man.get("source")
    if not isinstance(src, str) or (os.path.normpath(src) != os.path.normpath(source_path)
                                    and os.path.realpath(src) != os.path.realpath(source_path)):
        return False, "the copy was made from another place on the drive than the one the model has now", man
    try:
        if os.path.islink(final) or not os.path.isdir(final):
            return False, "the folder of the copy is missing", man
        local = scan_dir(final)
    except CopyError as e:
        return False, f"the copy cannot be read: {e.message}", man
    want = {x["rel"]: x for x in man["files"]}
    for rel, x in sorted(want.items()):
        cur = local.get(rel)
        if cur is None:
            return False, f"the file {rel} is missing from the copy", man
        if cur["size"] != x["size"]:
            return False, f"the file {rel} of the copy has changed size", man
        if cur["mtime_ns"] != x["local_mtime_ns"]:
            return False, f"the file {rel} of the copy was changed after it was made", man
    extra = sorted(set(local) - set(want))
    if extra:
        return False, f"the copy has an extra file ({extra[0]})", man
    try:
        cur_src = scan_dir(source_path)
    except CopyError as e:
        return False, f"the model on the drive cannot be read ({e.message}); is the drive connected?", man
    for rel, x in sorted(want.items()):
        s = cur_src.get(rel)
        if s is None or s["size"] != x["size"] or s["mtime_ns"] != x["source_mtime_ns"]:
            return False, "the model on the drive changed after the copy was made", man
    if set(cur_src) - set(want):
        return False, "the model on the drive changed after the copy was made (a file was added)", man
    return True, "", man


# --------------------------------------------------------------------------------------------------------- the worker
def _safe_rmtree(path: str, root: str) -> bool:
    """Remove ``path`` (a real folder directly inside ``<root>/<model>/``); never through a symlink."""
    try:
        if os.path.islink(path) or not os.path.isdir(path):
            return False
        rr, rp = os.path.realpath(root), os.path.realpath(path)
        if not rp.startswith(rr + os.sep) or rp == rr:
            return False
        shutil.rmtree(path, ignore_errors=True)
        return True
    except OSError:
        return False


def copy_step(source: str, root: str, model_id: str, min_free: int, progress: Callable[[str, int, int, int], None] = lambda *a: None,
              should_cancel: Callable[[], bool] = lambda: False, throttle_bps: Optional[int] = None, requires_mount: Optional[str] = None,
              now: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> dict:
    """Copy ``source`` (a step folder) to ``<root>/<model_id>/<name>/``.  Returns the manifest.  Raises CopyError (refused / failed) or
    Cancelled; in both cases the own ``.partial`` is gone."""
    source = os.path.abspath(source)
    root = os.path.abspath(root)
    P = paths_for(root, model_id, os.path.basename(source))
    if requires_mount and not os.path.ismount(requires_mount):
        raise CopyError(f"{requires_mount} is not mounted")
    if not os.path.isdir(source) or os.path.islink(source):
        raise CopyError(f"the model step folder {source} cannot be read (is the drive connected?)")
    files = scan_dir(source)
    if not files:
        raise CopyError(f"{source} holds no files: nothing to copy")
    total = sum(x["size"] for x in files.values())
    nearest = nearest_existing(root)
    if not os.path.isdir(nearest) or not os.access(nearest, os.W_OK | os.X_OK):
        raise CopyError(f"cannot write to {root}")
    os.makedirs(root, exist_ok=True)
    import fcntl
    lockf = open(os.path.join(root, LOCK_NAME), "a+")
    try:
        try:
            fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise CopyError("another copy to this location is still running") from None
        if os.path.lexists(P["final"]) or os.path.lexists(P["manifest"]):
            raise CopyError(f"a copy of this step exists already at {P['final']}: remove it first")
        if os.path.lexists(P["partial"]):
            if not _safe_rmtree(P["partial"], root):
                raise CopyError(f"{P['partial']} is in the way and could not be removed")
        why = space_refusal(free_bytes(root), total, min_free)
        if why:
            raise CopyError(why)
        os.makedirs(P["model_dir"], exist_ok=True)
        os.mkdir(P["partial"])
        t_start = now()
        state = {"done": 0, "last": 0.0}
        try:
            entries: List[dict] = []
            for phase in ("copy", "verify"):
                state["done"], state["last"], t0 = 0, 0.0, now()

                def tick(n: int, force: bool = False, phase=phase, t0=t0) -> None:
                    state["done"] += n
                    if should_cancel():
                        raise Cancelled()
                    t = now()
                    if force or t - state["last"] >= 1.0:
                        state["last"] = t
                        progress(phase, state["done"], total, int(state["done"] / max(1e-6, t - t0)))
                    if throttle_bps and phase == "copy" and n:
                        sleep(n / throttle_bps)
                tick(0, True)
                for rel in sorted(files):
                    src = os.path.join(source, *rel.split("/"))
                    dst = os.path.join(P["partial"], *rel.split("/"))
                    if phase == "copy":
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        h = hashlib.sha256()
                        sfd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW)
                        try:
                            if stat.S_ISREG(os.fstat(sfd).st_mode) is False:
                                raise CopyError(f"{rel} is no longer a plain file")
                            with open(dst, "wb") as out:
                                while True:
                                    b = os.read(sfd, CHUNK)
                                    if not b:
                                        break
                                    h.update(b)
                                    out.write(b)
                                    tick(len(b))
                                out.flush()
                                os.fsync(out.fileno())
                        finally:
                            os.close(sfd)
                        s2 = os.stat(src)
                        if s2.st_size != files[rel]["size"] or s2.st_mtime_ns != files[rel]["mtime_ns"]:
                            raise CopyError(f"{rel} changed on the drive while it was being copied: nothing was kept")
                        entries.append({"rel": rel, "size": files[rel]["size"], "source_mtime_ns": files[rel]["mtime_ns"], "sha256": h.hexdigest()})
                    else:
                        e = next(x for x in entries if x["rel"] == rel)
                        got = _sha_of_file(dst, tick, drop_cache=True)
                        if got != e["sha256"] or os.stat(dst).st_size != e["size"]:
                            raise CopyError(f"the copy of {rel} does not match the drive file (checksum differs): nothing was kept")
                        e["local_mtime_ns"] = os.stat(dst).st_mtime_ns
                tick(0, True)
            for e in entries:
                e["local_mtime_ns"] = os.stat(os.path.join(P["partial"], *e["rel"].split("/"))).st_mtime_ns
            man = {"schema": SCHEMA, "model_id": model_id, "step": os.path.basename(source), "source": source,
                   "created_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()), "total_bytes": total, "files": entries}
            tmp = P["manifest"] + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(man, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, P["manifest"])
            try:
                os.rename(P["partial"], P["final"])
            except OSError:
                try:
                    os.remove(P["manifest"])
                except OSError:
                    pass
                raise
            return man
        except BaseException as e:
            _safe_rmtree(P["partial"], root)
            try:
                os.remove(P["manifest"] + ".tmp")
            except OSError:
                pass
            try:
                os.rmdir(P["model_dir"])                 # only succeeds when nothing else lives there
            except OSError:
                pass
            if isinstance(e, OSError):
                raise CopyError(f"the copy failed: {e.strerror or e}") from None
            raise
    finally:
        lockf.close()


def worker_main(argv: List[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="vla_hub.local_copy copy")
    ap.add_argument("--source", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--min-free", type=int, required=True)
    ap.add_argument("--requires-mount")
    a = ap.parse_args(argv)
    cancelled = {"v": False}

    def on_term(*_):
        cancelled["v"] = True
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    try:
        throttle = int(os.environ.get("VLA_HUB_COPY_THROTTLE_BPS", "0")) or None        # tests only
    except ValueError:
        throttle = None

    def progress(phase, done, total, bps):
        print(f"PROGRESS {phase} {done} {total} {bps}", flush=True)
    try:
        man = copy_step(a.source, a.root, a.model_id, a.min_free, progress, lambda: cancelled["v"], throttle, a.requires_mount)
    except Cancelled:
        print("CANCELLED", flush=True)
        return 143
    except CopyError as e:
        print(f"ERROR: {e.message}", flush=True)
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: the copy failed: {type(e).__name__}: {e}", flush=True)
        return 1
    print(f"DONE {man['total_bytes']}", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------- the manager
def progress_from_tail(lines) -> Optional[dict]:
    for line in reversed(list(lines or [])):
        m = PROGRESS_RE.match(str(line))
        if m:
            d, t, r = int(m.group(2)), int(m.group(3)), int(m.group(4))
            return {"phase": m.group(1), "done_bytes": d, "total_bytes": t, "bytes_per_s": r, "percent": round(100.0 * d / t, 1) if t else 100.0}
    return None


def error_from_tail(lines) -> Optional[str]:
    for line in reversed(list(lines or [])):
        if str(line).startswith("ERROR: "):
            return str(line)[7:]
    return None


class LocalCopies:
    """The feature as the hub uses it.  ``cfg`` = ``Config.local_model_copies`` (None = off)."""

    def __init__(self, cfg: Optional[dict], python: str = sys.executable, kill_grace_s: float = 3.0, child_env: Optional[dict] = None):
        self.cfg = cfg
        self.python = python
        self.child_env = dict(child_env or {})
        self.locations: List[dict] = list((cfg or {}).get("locations") or [])
        self.min_free = int(float((cfg or {}).get("min_free_after_gb", 10)) * 1e9)
        self.jobs = JobRegistry(kinds=(KIND,), kill_grace_s=kill_grace_s)
        self._lock = threading.Lock()
        self._size_cache: Dict[str, Tuple[float, int]] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.cfg) and bool(self.locations)

    def location(self, key) -> dict:
        for loc in self.locations:
            if loc["key"] == key:
                return loc
        raise CopyError(f"unknown location {key!r}", 400)

    # -- locations
    def location_state(self, loc: dict) -> dict:
        out = {"key": loc["key"], "label": loc["label"], "path": loc["path"], "available": True, "reason": None, "free_bytes": None}
        rm = loc.get("requires_mount")
        if rm and not os.path.ismount(rm):
            out.update(available=False, reason="not mounted")
            return out
        anc = nearest_existing(loc["path"])
        if not os.path.isdir(anc) or not os.access(anc, os.W_OK | os.X_OK):
            out.update(available=False, reason="the folder cannot be written to")
            return out
        try:
            out["free_bytes"] = free_bytes(loc["path"])
        except OSError as e:
            out.update(available=False, reason=f"its free space cannot be read ({e.strerror or e})")
        return out

    def step_size(self, source_path: str, ttl_s: float = 30.0) -> Optional[int]:
        """Total bytes of the step folder (recursive; stat only; cached a few seconds)."""
        t = time.monotonic()
        with self._lock:
            c = self._size_cache.get(source_path)
        if c and t - c[0] < ttl_s:
            return c[1]
        try:
            n = sum(x["size"] for x in scan_dir(source_path).values())
        except CopyError:
            return None
        with self._lock:
            self._size_cache[source_path] = (t, n)
        return n

    # -- finding a copy
    def find_valid(self, model_id: str, source_path: str) -> dict:
        """{"state": "valid"|"invalid"|"none", "path", "location", "label", "reason", "created_iso", "size_bytes", "manifest_path"} for the step
        whose folder on the drive is ``source_path``.  ``path`` is set only when the copy is valid.  Stat only."""
        res = {"state": "none", "path": None, "location": None, "label": None, "reason": None, "created_iso": None, "size_bytes": None}
        if not self.enabled:
            return res
        name = os.path.basename(os.path.normpath(source_path))
        for loc in self.locations:
            try:
                P = paths_for(loc["path"], model_id, name)
            except CopyError:
                return res
            if not (os.path.lexists(P["final"]) or os.path.lexists(P["manifest"])):
                continue
            ok, why, man = validate_copy(P["final"], P["manifest"], model_id, source_path)
            res.update(location=loc["key"], label=loc["label"], created_iso=(man or {}).get("created_iso"),
                       size_bytes=(man or {}).get("total_bytes"), reason=why or None, folder=P["final"])
            if ok:
                res.update(state="valid", path=P["final"])
                return res
            res["state"] = "invalid"
        return res

    def of_local_path(self, path: str) -> Optional[Tuple[str, str, str]]:
        """(model id, step folder name, manifest source) when ``path`` is a copy folder of this hub's locations (by its record; NOT yet
        checked for validity), else None."""
        if not path or not self.enabled:
            return None
        real = os.path.realpath(path)
        for loc in self.locations:
            rr = os.path.realpath(loc["path"])
            if not real.startswith(rr + os.sep):
                continue
            parts = real[len(rr) + 1:].split(os.sep)
            if len(parts) != 2:
                continue
            try:
                P = paths_for(rr, parts[0], parts[1])
            except CopyError:
                continue
            man, _ = read_manifest(P["manifest"])
            if man and man.get("model_id") == parts[0] and isinstance(man.get("source"), str):
                return parts[0], parts[1], man["source"]
        return None

    def location_label(self, path: str) -> Optional[str]:
        """Label of the location whose folder holds ``path`` (None when it is in none of them)."""
        if not path:
            return None
        real = os.path.realpath(path)
        for loc in self.locations:
            if real.startswith(os.path.realpath(loc["path"]) + os.sep):
                return loc["label"]
        return None

    def under_copy(self, path: str, model_id: str, source_path: str) -> bool:
        """True when ``path`` is (or lies inside) the folder of a copy of this model step in any location."""
        if not path:
            return False
        real = os.path.realpath(path)
        name = os.path.basename(os.path.normpath(source_path))
        for loc in self.locations:
            try:
                P = paths_for(os.path.realpath(loc["path"]), model_id, name)
            except CopyError:
                continue
            for q in (P["final"], P["partial"]):
                if real == q or real.startswith(q + os.sep):
                    return True
        return False

    # -- the copy job
    def job_status(self) -> Optional[dict]:
        job = self.jobs.get(KIND)
        if job is None:
            return None
        d = job.to_dict(tail=0)
        prog = progress_from_tail(job.runner.tail_lines()) or {}
        eta = None
        bps, tot, dn = prog.get("bytes_per_s"), prog.get("total_bytes"), prog.get("done_bytes")
        if d["state"] == "running" and prog.get("phase") == "copy" and bps and tot is not None and dn is not None:
            eta = round(max(0, tot - dn) / bps)
        d.pop("tail", None)
        d.update(progress=prog or None, eta_s=eta, model_id=d["params"].get("model_id"), step=d["params"].get("step"),
                 location=d["params"].get("location"), error=error_from_tail(job.runner.tail_lines()) if d["state"] == "failed" else None)
        return d

    def copying(self) -> Optional[dict]:
        """The running copy's params ({model_id, step, location, source, total_bytes}) or None."""
        job = self.jobs.get(KIND)
        return dict(job.params) if job is not None and job.state == "running" else None

    def start(self, model_id: str, step: int, source_path: str, location_key: str) -> dict:
        if not self.enabled:
            raise CopyError("keeping model copies on this computer is not set up (config local_model_copies)")
        loc = self.location(location_key)
        st = self.location_state(loc)
        if not st["available"]:
            raise CopyError(f"{loc['label']}: {st['reason']}; choose another place or fix this one")
        if not os.path.isdir(source_path):
            raise CopyError("the model step folder on the drive cannot be read (is the drive connected?)")
        P = paths_for(loc["path"], model_id, os.path.basename(os.path.normpath(source_path)))
        cur = self.find_valid(model_id, source_path)
        if cur["state"] != "none":
            where = cur.get("label") or cur.get("location")
            raise CopyError(f"this step has a copy on {where} already: remove it first" if cur["state"] == "valid"
                            else f"this step has an old copy on {where}: remove it first, then copy again")
        size = scan_total(source_path)
        why = space_refusal(st["free_bytes"] or 0, size, self.min_free)
        if why:
            raise CopyError(f"{loc['label']}: {why}")
        cmd = ["nice", "-n", "19"] + (["ionice", "-c3"] if shutil.which("ionice") else []) + [
            self.python, "-m", "vla_hub.local_copy", "copy", "--source", source_path, "--root", loc["path"], "--model-id", model_id,
            "--min-free", str(self.min_free)] + (["--requires-mount", loc["requires_mount"]] if loc.get("requires_mount") else [])
        tool_dir = str(Path(__file__).resolve().parent.parent)
        root = loc["path"]

        def finish(job, rc):
            if rc != 0:
                _safe_rmtree(P["partial"], root)             # the worker removes its own partial; this is the belt for a killed worker
                try:
                    os.remove(P["manifest"] + ".tmp")
                except OSError:
                    pass
                why2 = error_from_tail(job.runner.tail_lines())
                return (False, why2) if (why2 and not job.runner.terminated) else None
            return True, "the copy is ready"
        try:
            job = self.jobs.start(KIND, cmd, cwd=tool_dir, label=f"Copy {model_id} step {step}", env=self.child_env, on_finish=finish,
                                  params={"model_id": model_id, "step": step, "location": location_key, "source": source_path, "total_bytes": size})
        except JobBusy:
            raise CopyError("another copy is still running: wait for it or cancel it") from None
        return job.to_dict(tail=0)

    def cancel(self) -> bool:
        return self.jobs.cancel(KIND)

    # -- removal
    def remove(self, model_id: str, step_name: str, location_key: str) -> dict:
        loc = self.location(location_key)
        root = loc["path"]
        P = paths_for(root, model_id, step_name)
        rr = os.path.realpath(root)
        if os.path.islink(P["model_dir"]) or os.path.islink(P["final"]) or os.path.islink(P["partial"]):
            raise CopyError("refused: the copy folder is a symbolic link; nothing was removed")
        removed = []
        have_final = os.path.lexists(P["final"])
        have_man = os.path.lexists(P["manifest"])
        have_part = os.path.lexists(P["partial"])
        if not (have_final or have_man or have_part):
            raise CopyError("there is no copy to remove here")
        for q in (P["final"], P["partial"], P["manifest"]):
            if os.path.lexists(q) and os.path.realpath(q) != os.path.join(rr, model_id, os.path.basename(q)):
                raise CopyError("refused: the copy lies outside the copy location; nothing was removed")
        if have_final:
            man, err = read_manifest(P["manifest"])
            if man is None or man.get("model_id") != model_id:
                raise CopyError("refused: the folder has no record of this hub that names this model, so it is not removed; "
                                f"remove {P['final']} by hand if it is not needed")
        if have_part:
            if os.path.isdir(P["partial"]):
                shutil.rmtree(P["partial"], ignore_errors=True)
            else:
                raise CopyError("refused: the half-made copy is not a folder")
            removed.append(P["partial"])
        if have_final:
            if not os.path.isdir(P["final"]):
                raise CopyError("refused: the copy is not a folder")
            shutil.rmtree(P["final"])
            removed.append(P["final"])
        if have_man:
            if os.path.isfile(P["manifest"]) and not os.path.islink(P["manifest"]):
                os.remove(P["manifest"])
                removed.append(P["manifest"])
        try:
            os.rmdir(P["model_dir"])                 # only when empty
        except OSError:
            pass
        return {"removed": removed}

    def shutdown(self, budget_s: float = 3.0) -> None:
        self.jobs.shutdown(budget_s)


def scan_total(source_path: str) -> int:
    return sum(x["size"] for x in scan_dir(source_path).values())


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "copy":
        sys.exit(worker_main(sys.argv[2:]))
    print("usage: python3 -m vla_hub.local_copy copy --source DIR --root DIR --model-id ID --min-free BYTES (started by the hub only)", file=sys.stderr)
    sys.exit(2)
