"""Small shared helpers: JSON sanitising, file signatures, tolerant readers, decimation."""
from __future__ import annotations

import datetime
import json
import math
import os
from pathlib import Path

import numpy as np


def jsonable(o):
    """Recursively convert ``o`` to something ``json.dumps(..., allow_nan=False)`` accepts.

    numpy scalars/arrays -> python, NaN/inf -> None, Path -> str, tuples/sets -> lists, dict keys -> str,
    bytes -> utf-8 text, anything unknown -> str."""
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in o]
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, bytes):
        return o.decode("utf-8", "replace")
    if isinstance(o, (datetime.datetime, datetime.date)):
        return o.isoformat()
    return str(o)


def file_sig(paths) -> list:
    """Signature of files/dirs for cache invalidation: [[path, mtime_ns, size], ...].  Missing -> [path, None, None];
    for a directory the size slot is -1 (only its own mtime counts)."""
    out = []
    for p in paths:
        p = str(p)
        try:
            st = os.stat(p)
            out.append([p, st.st_mtime_ns, -1 if os.path.isdir(p) else st.st_size])
        except OSError:
            out.append([p, None, None])
    return out


def read_json(path):
    """(obj, error) -- never raises."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f), None
    except (OSError, ValueError) as e:
        return None, f"{path}: {type(e).__name__}: {e}"


def read_yaml(path):
    import yaml
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f), None
    except (OSError, ValueError, yaml.YAMLError) as e:
        return None, f"{path}: {type(e).__name__}: {str(e)[:200]}"


class SafeEntry:
    """An os.DirEntry whose is_dir() / is_file() answer False instead of raising when the entry cannot be followed (a symlink loop
    (ELOOP), a link into a folder we may not read...).  os.DirEntry only swallows FileNotFoundError; one looping link on the drive
    (2026-12-01: checkpoints/<m>/checkpoint-N -> ~/gr00t_models/<m> -> back to the drive) used to fail the whole catalog."""
    __slots__ = ("_e", "name", "path")

    def __init__(self, e):
        self._e, self.name, self.path = e, e.name, e.path

    def is_dir(self, *, follow_symlinks=True) -> bool:
        try:
            return self._e.is_dir(follow_symlinks=follow_symlinks)
        except OSError:
            return False

    def is_file(self, *, follow_symlinks=True) -> bool:
        try:
            return self._e.is_file(follow_symlinks=follow_symlinks)
        except OSError:
            return False

    def unreadable_link(self) -> bool:
        """True for a symlink whose target cannot be opened (missing, looping, no permission)."""
        try:
            if not self._e.is_symlink():
                return False
            os.stat(self.path)
            return False
        except OSError:
            return True

    def __getattr__(self, k):              # is_symlink, stat, inode, __fspath__ users...
        return getattr(self._e, k)

    def __fspath__(self):
        return self.path

    def __repr__(self):
        return f"<SafeEntry {self.name!r}>"


def scandir_safe(path):
    """List of directory entries (sorted by name), [] when the dir is missing/unreadable.  Their is_dir() / is_file() never raise."""
    try:
        with os.scandir(path) as it:
            return [SafeEntry(e) for e in sorted(it, key=lambda e: e.name)]
    except OSError:
        return []


def is_dir(path) -> bool:
    try:
        return os.path.isdir(path)
    except OSError:
        return False


def parse_iso_epoch(s):
    """ISO string -> epoch seconds (naive timestamps are taken as local time); None on failure."""
    if not isinstance(s, str) or not s:
        return None
    try:
        return datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def epoch_to_iso(t):
    if t is None:
        return None
    try:
        return datetime.datetime.fromtimestamp(float(t)).isoformat(timespec="seconds")
    except (ValueError, OverflowError, OSError):
        return None


def decimate_idx(n: int, max_points: int) -> np.ndarray:
    """Indices 0..n-1 reduced evenly to at most ``max_points`` (first and last kept)."""
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=int)
    mp = max(2, int(max_points))
    if n <= mp:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, mp).round().astype(int))


def median(xs):
    xs = sorted(float(x) for x in xs if isinstance(x, (int, float)) and math.isfinite(x))
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else 0.5 * (xs[m - 1] + xs[m])


def round_floats(o, nd=5):
    """Round floats in nested lists (for compact series)."""
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, list):
        return [round_floats(v, nd) for v in o]
    return o


# Run status of a run that ENDED BY ITS OWN RULES (exit code 0 of the loop; ``outcome.end_code`` stays as it is): the time or segment cap is the
# normal end of a run ("completed"), a gate / path-check refusal is "refused", running into the hold limit or the envelope is "failed".  A
# Software stop is "stopped" (the job's interrupt path), an error is "failed" (the job's own handler).
END_STATUS = {"time_limit": "completed", "segment_cap": "completed", "gate_refused": "refused", "path_check_refused": "refused",
              "hold_limit": "failed", "envelope": "failed", "stopped": "stopped"}


def status_for_end(end_code) -> str:
    """Run status for an ``outcome.end_code``; an unknown code is "failed" (never "completed" by default)."""
    return END_STATUS.get(end_code, "failed")
