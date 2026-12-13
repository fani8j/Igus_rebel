"""Configuration of vla_hub.

Resolution order (later wins): built-in defaults -> YAML file -> nothing else.  The YAML file is, in order of preference,
the ``path`` argument of :func:`load_config`, the env var ``VLA_HUB_CONFIG``, then the shipped ``config/vla_hub.yaml``
(if it exists).  Relative paths in a YAML file are taken relative to that file; ``~`` is expanded.

Keys: ``datasets_roots`` (list), ``turbovla_home``, ``groot_home``, ``models_home`` (default ``<drive_root>/models``: models of other kinds, ACT / LeRobot / DiT), ``rollout_runs_dirs`` (list), ``repo_root``,
``store_dir``, ``cut_ui_url_file``, ``model_inbox_dirs`` (list), ``model_import_max_parallel`` (whole number, default 2, clamped to 1..4: how many "Add a model" copies may run at once), ``local_model_copies`` (see below), plus ``real_infer_log_globs`` (list of globs for the GR00T "real_infer" logs), ``recorded_run_roots`` (list of folders whose
``<model>/real_infer_logs`` and ``<group>/<model>/real_infer_logs`` hold recorded terminal runs, default ``~/gr00t_models``; read only), ``seed_file``, ``memo_ttl_s``.

``local_model_copies`` (missing = the feature is off): ``min_free_after_gb`` (number >= 0, default 10) and ``locations`` (list of
``{key, label, path[, requires_mount]}``; ``key`` letters/digits/``_``/``-``, unique).  Invalid entries are skipped with a warning.

Store: default ``<drive>/vla_hub``; when the drive is not mounted/writable it falls back to ``~/.local/share/vla_hub`` and
``store_fallback`` is True (the UI shows a banner).  An explicit ``store_dir`` is used as is (``store_fallback`` False).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .util import read_yaml

PACKAGE_DIR = Path(__file__).resolve().parent
TOOL_DIR = PACKAGE_DIR.parent                      # tools/vla_hub
DEFAULT_REPO_ROOT = TOOL_DIR.parent.parent         # the colcon workspace root
DEFAULT_CONFIG_FILE = TOOL_DIR / "config" / "vla_hub.yaml"
DEFAULT_SEED_FILE = TOOL_DIR / "config" / "catalog.seed.yaml"
DRIVE_ROOT = "/media/farhan/My Passport/igus_nvidia"
FALLBACK_STORE = "~/.local/share/vla_hub"

_LIST_KEYS = ("datasets_roots", "rollout_runs_dirs", "real_infer_log_globs", "model_inbox_dirs", "recorded_run_roots")
_STR_KEYS = ("turbovla_home", "groot_home", "repo_root", "store_dir", "seed_file", "drive_root", "cut_ui_url_file", "targets_config", "script_runs_config", "models_home")


@dataclass
class Config:
    drive_root: str = DRIVE_ROOT
    datasets_roots: list = field(default_factory=lambda: [f"{DRIVE_ROOT}/datasets"])
    turbovla_home: str = f"{DRIVE_ROOT}/turbovla"
    groot_home: str = f"{DRIVE_ROOT}/groot"
    models_home: str = ""                # where "Add a model" puts ACT / LeRobot / DiT models: <models_home>/<id>/<step folder>; "" = <drive_root>/models
    rollout_runs_dirs: list = field(default_factory=lambda: [f"{DRIVE_ROOT}/groot/runs"])
    real_infer_log_globs: list = field(default_factory=lambda: [
        f"{DRIVE_ROOT}/groot/inference_code_*/*/real_infer_logs", f"{DRIVE_ROOT}/groot/guides/*/real_infer_logs",
        f"{DRIVE_ROOT}/groot/guides/*/*/real_infer_logs", f"{DRIVE_ROOT}/groot/guides/*/*/*/real_infer_logs"])
    recorded_run_roots: list = field(default_factory=lambda: [os.path.expanduser("~/gr00t_models")])   # <root>/*/real_infer_logs and <root>/*/*/real_infer_logs: logs, recorder folders, trial labels (recorded.py)
    model_inbox_dirs: list = field(default_factory=lambda: [os.path.expanduser("~/Downloads")])   # the only folders "Add a model" takes archives from
    repo_root: str = str(DEFAULT_REPO_ROOT)
    store_dir: str = ""                 # resolved by load_config
    store_fallback: bool = False
    seed_file: str = str(DEFAULT_SEED_FILE)
    memo_ttl_s: float = 30.0
    rec_video_cache_gb: float = 5.0      # cap of <store>/cache/rec_video (H.264 copies of recorder videos); the oldest copies go first
    targets_config: str = ""             # robot targets file (default: config/targets.yaml next to this tool)
    script_runs_config: str = ""         # profiles of the terminal-script runs (default: config/script_runs.yaml next to this tool)
    cut_ui_url_file: str = "~/.cache/dual_cut_ui/url"   # file the cutting UI writes its URL to (shown as the "Cut" link); "" disables
    model_import_max_parallel: int = 2   # "Add a model": imports that may run at once (1..4)
    local_model_copies: dict | None = None   # {"min_free_after_gb": float, "locations": [{key, label, path, requires_mount}]}; None = feature off
    source: str | None = None           # YAML file that was applied
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    # derived locations --------------------------------------------------------------------------------------
    @property
    def groot_checkpoints_dir(self) -> str:
        return os.path.join(self.groot_home, "checkpoints")

    @property
    def models_dir(self) -> str:
        return self.models_home or os.path.join(self.drive_root, "models")

    @property
    def groot_logs_dir(self) -> str:
        return os.path.join(self.groot_home, "logs")

    @property
    def groot_videos_dir(self) -> str:
        return os.path.join(self.groot_home, "videos")

    @property
    def groot_share_dir(self) -> str:
        return os.path.join(self.groot_home, "share")

    @property
    def profiles_dir(self) -> str:
        return os.path.join(self.repo_root, "tools", "turbovla_inference", "profiles")

    @property
    def rollout_configs_dir(self) -> str:
        return os.path.join(self.repo_root, "tools", "groot_inference")

    @property
    def mocap_dataset_dir(self) -> str:
        p = os.path.join(self.repo_root, "tools", "mocap_dataset")
        return p if os.path.isdir(p) else str(TOOL_DIR.parent / "mocap_dataset")


_LOC_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


def _parse_local_copies(raw, base: Path | None, warnings: list):
    """The ``local_model_copies`` section -> dict or None (feature off).  Strict: a wrong type or entry is a warning and is skipped."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        warnings.append("config local_model_copies: not a mapping, ignored (feature off)")
        return None
    unknown = sorted(set(raw) - {"min_free_after_gb", "locations"})
    if unknown:
        warnings.append(f"config local_model_copies: unknown key(s) {', '.join(map(str, unknown))} ignored")
    mf = raw.get("min_free_after_gb", 10)
    if isinstance(mf, bool) or not isinstance(mf, (int, float)) or mf < 0 or mf != mf or mf == float("inf"):
        warnings.append("config local_model_copies.min_free_after_gb must be a number >= 0: using 10")
        mf = 10
    locs, seen = [], set()
    rl = raw.get("locations")
    if not isinstance(rl, list):
        if rl is not None:
            warnings.append("config local_model_copies.locations must be a list: no locations")
        rl = []
    for i, e in enumerate(rl):
        if not isinstance(e, dict):
            warnings.append(f"config local_model_copies.locations[{i}]: not a mapping, skipped")
            continue
        key, label, path, rm = e.get("key"), e.get("label"), e.get("path"), e.get("requires_mount")
        bad = None
        if not isinstance(key, str) or not _LOC_KEY_RE.match(key):
            bad = "key must be 1-32 letters, digits, '_' or '-'"
        elif key in seen:
            bad = f"duplicate key {key!r}"
        elif not isinstance(label, str) or not label.strip():
            bad = "label must be a non-empty string"
        elif not isinstance(path, str) or not path.strip():
            bad = "path must be a non-empty string"
        elif rm is not None and (not isinstance(rm, str) or not rm.strip()):
            bad = "requires_mount must be a path string"
        if bad:
            warnings.append(f"config local_model_copies.locations[{i}]: {bad}, skipped")
            continue
        seen.add(key)
        locs.append({"key": key, "label": label.strip(), "path": os.path.abspath(_expand(path, base)),
                     "requires_mount": os.path.abspath(_expand(rm, base)) if rm else None})
    return {"min_free_after_gb": float(mf), "locations": locs}


def _nearest_existing(p: str) -> str:
    p = os.path.abspath(p)
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return p


def _writable_target(p: str) -> bool:
    anc = _nearest_existing(p)
    return os.path.isdir(anc) and os.access(anc, os.W_OK | os.X_OK)


def _expand(p, base: Path | None) -> str:
    p = os.path.expanduser(str(p))
    if not os.path.isabs(p) and base is not None:
        p = str(base / p)
    return p


def load_config(path: str | os.PathLike | None = None, env: dict | None = None) -> Config:
    """Build a :class:`Config`; never raises (problems go to ``Config.warnings``)."""
    env = os.environ if env is None else env
    cfg = Config()
    explicit_store = False
    candidate = path or env.get("VLA_HUB_CONFIG") or (str(DEFAULT_CONFIG_FILE) if DEFAULT_CONFIG_FILE.is_file() else None)
    if candidate:
        data, err = read_yaml(candidate)
        if err:
            cfg.warnings.append(f"config not read: {err}")
        elif isinstance(data, dict):
            cfg.source = str(candidate)
            base = Path(candidate).resolve().parent
            for k in _LIST_KEYS:
                v = data.get(k)
                if isinstance(v, str):
                    v = [v]
                if isinstance(v, list) and v:
                    setattr(cfg, k, [_expand(x, base) for x in v if isinstance(x, str)])
            for k in _STR_KEYS:
                v = data.get(k)
                if isinstance(v, str) and v:
                    setattr(cfg, k, _expand(v, base))
                    if k == "store_dir":
                        explicit_store = True
            if data.get("cut_ui_url_file") == "":
                cfg.cut_ui_url_file = ""                 # an explicit empty value disables the "Cut" link
            if "local_model_copies" in data:
                cfg.local_model_copies = _parse_local_copies(data.get("local_model_copies"), base, cfg.warnings)
            par = data.get("model_import_max_parallel")
            if par is not None:
                if isinstance(par, int) and not isinstance(par, bool):
                    cfg.model_import_max_parallel = max(1, min(4, par))
                    if cfg.model_import_max_parallel != par:
                        cfg.warnings.append(f"config model_import_max_parallel {par} is outside 1..4: using {cfg.model_import_max_parallel}")
                else:
                    cfg.warnings.append("config model_import_max_parallel must be a whole number (1..4): using 2")
            cap = data.get("rec_video_cache_gb")
            if isinstance(cap, (int, float)) and not isinstance(cap, bool) and cap >= 0:
                cfg.rec_video_cache_gb = float(cap)
            ttl = data.get("memo_ttl_s")
            if isinstance(ttl, (int, float)) and not isinstance(ttl, bool) and ttl >= 0:
                cfg.memo_ttl_s = float(ttl)
        elif data is not None:
            cfg.warnings.append(f"config {candidate}: top level is not a mapping, ignored")
    if not explicit_store:
        default = os.path.join(cfg.drive_root, "vla_hub")
        if os.path.isdir(cfg.drive_root) and _writable_target(default):
            cfg.store_dir, cfg.store_fallback = default, False
        else:
            cfg.store_dir, cfg.store_fallback = os.path.expanduser(FALLBACK_STORE), True
            cfg.warnings.append(f"drive store {default} unavailable; using fallback store {cfg.store_dir}")
    return cfg
