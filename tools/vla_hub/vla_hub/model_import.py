"""Add a model from the page ("Add a model", 2026-11-16): archive listing / inspection, the extraction child, the settings of an
imported model and the service behind ``GET /api/model_imports`` and the actions ``inspect_model_archive``, ``import_model``,
``setup_model_runs``.

What the hub writes (the only places; nothing is ever overwritten or deleted that existed before):

* ``<groot_home>/checkpoints/<id>/checkpoint-N/...``: the new model.  Extracted into ``checkpoints/.import-<id>-<time>/`` first and
  renamed (``RENAME_NOREPLACE`` where the file system has it) when complete; on failure or cancel only that temporary folder (its exact
  recorded path) is removed.  Leftover ``.import-*`` folders of a crashed hub are reported, never deleted.
* ``<store>/imported_models.yaml`` (atomic, file lock), ``<store>/rollout_configs/rollout_config_<id>.yaml`` (generated),
  ``<store>/model_imports/<id>/files/`` (small extra files of the archive, for reference only: NEVER executed), the sidecar entry of the model.

The archive is never extracted by ``extractall``: a child process (``python3 -m vla_hub.model_import extract``, nice 19 / ionice idle)
streams every regular file below the chosen checkpoint folders (modes 0644 / 0755, no owner, no links) and checks the sizes.  The
members are validated twice: when the archive is inspected and again by the child.  No path ever comes from the browser: the archive
is picked by an index into the configured inbox folders and a file name that must be in a fresh listing.
"""
from __future__ import annotations

import ctypes
import datetime
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tarfile
import threading
import time
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

import yaml
import zipfile
import zlib

ARCHIVE_EXTS = (".tar.gz", ".tgz", ".tar", ".zip")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{1,79}$")
CONFIG_NAME_RE = re.compile(r"^rollout_config[A-Za-z0-9_.-]*\.yaml$")
IMPORTED_FILE = "imported_models.yaml"
IMPORT_TMP_PREFIX = ".import-"
EXTRA_TEXT_MAX = 64 * 1024               # extra files whose text is shown on the page
EXTRA_COPY_MAX = 1024 * 1024             # extra files copied to the store
EXTRA_COUNT_MAX = 20
SCRIPT_NAME = "gr00t_real_infer.py"
MIN_FREE_EXTRA_BYTES = 2 * 1024 ** 3
STATS_KEY_LIMIT = 8 * 1024 * 1024
CAPTURE = {                               # file below a checkpoint folder -> byte limit of what is read into memory
    "config.json": 1024 * 1024, "experiment_cfg/conf.yaml": 2 * 1024 * 1024, "statistics.json": STATS_KEY_LIMIT,
    "wandb_config.json": 64 * 1024, "trainer_state.json": 16 * 1024 * 1024, "model.safetensors.index.json": 4 * 1024 * 1024}
KINDS = ("groot", "lerobot", "dit")
IMAGE_FITS = ("crop", "stretch", "unknown")
IMAGE_FIT_FILE = "model_image_fit.yaml"
ACCEPTED_LAYOUTS = ("a GR00T folder (checkpoint-<number>, or one folder named checkpoint whose step comes from trainer_state.json or conf.yaml max_steps; "
                    "with config.json and experiment_cfg/conf.yaml), "
                    "a LeRobot folder (config.json with a policy \"type\", and model.safetensors; for example ACT), "
                    "or a DiT folder (args.json and one .pt file)")
NOT_RUNNABLE_TEXT = "This kind of model runs from its own terminal script; the hub cannot run it yet."
OTHER_CAPTURE = {"config.json": 1024 * 1024, "train_config.json": 2 * 1024 * 1024, "args.json": 256 * 1024, "model_info.json": 256 * 1024}
OTHER_CAPTURE_COUNT = 200                # at most this many such files are read into memory
EXTRA_CAND_BUDGET = 32 * 1024 * 1024     # text of non-checkpoint files read into memory while looking inside
ZIP_MEMBER_MAX = 64 * 1024 ** 3          # a zip member above this is refused
ZIP_TOTAL_MAX = 160 * 1024 ** 3          # all members together
ZIP_ENTRIES_MAX = 100_000
ZIP_RATIO_FROM = 10 * 1024 * 1024        # the ratio guard only looks at members above this size ...
ZIP_RATIO_MAX = 200                      # ... that are more than this many times their compressed size
CKPT_FILE_RE = re.compile(r"^(?P<dir>(?:.*/)?checkpoint-(?P<step>\d+))/(?P<rel>.+)$")
CKPT_COMP_RE = re.compile(r"(^|/)checkpoint-\d+(/|$)")
BARE_FILE_RE = re.compile(r"^(?P<dir>(?:.*/)?checkpoint)/(?P<rel>.+)$")      # a folder named exactly "checkpoint" (no step number in its name)
STEP_SRC_NAME, STEP_SRC_STATE, STEP_SRC_CONF = "folder name", "trainer_state.json global_step", "conf.yaml max_steps"


class ImportRefused(Exception):
    """A refusal; ``status`` is the HTTP status the action answers (400 bad request, 404 unknown, 409 refused)."""

    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.message, self.status = message, status


# =============================================================================================================== listing
def _scandir(path):
    try:
        with os.scandir(path) as it:
            return list(it)
    except OSError:
        return []


def list_inbox(dirs) -> list:
    """Regular files ending ``.tar`` / ``.tar.gz`` / ``.tgz`` directly in each inbox folder (no recursion, no symlinks): name, size,
    mtime.  No archive is opened."""
    out = []
    for i, d in enumerate(dirs or []):
        files = []
        for e in _scandir(d):
            if not e.name.lower().endswith(ARCHIVE_EXTS):
                continue
            try:
                if e.is_symlink() or not e.is_file(follow_symlinks=False):
                    continue
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            files.append({"name": e.name, "size_bytes": st.st_size, "mtime": st.st_mtime})
        files.sort(key=lambda f: (-f["mtime"], f["name"]))
        out.append({"index": i, "dir": str(d), "exists": os.path.isdir(d), "files": files})
    return out


def resolve_archive(dirs, inbox, name) -> dict:
    """The listed archive ``name`` of inbox folder number ``inbox``: {path, name, size_bytes, mtime, mtime_ns}.  The name must be in a
    FRESH listing of that folder (so ``../x.tar``, ``/etc/passwd`` and symlinks are refused); raises :class:`ImportRefused`."""
    if isinstance(inbox, bool) or not isinstance(inbox, int) or not 0 <= inbox < len(dirs or []):
        raise ImportRefused("inbox must be the number of one of the listed folders", 400)
    if not isinstance(name, str) or not name or "/" in name or "\x00" in name or name in (".", ".."):
        raise ImportRefused("name must be a file name from the list (no folder, no path)", 400)
    folder = dirs[inbox]
    if not any(f["name"] == name for f in list_inbox([folder])[0]["files"]):
        raise ImportRefused(f"{name!r} is not in the list of {folder} (put the .tar file into that folder and press Refresh)", 404)
    path = os.path.join(folder, name)
    st = os.stat(path, follow_symlinks=False)
    return {"path": path, "name": name, "size_bytes": st.st_size, "mtime": st.st_mtime, "mtime_ns": st.st_mtime_ns}


# ============================================================================================================= validation
def validate_id(model_id, existing_ids=(), checkpoints_dir=None) -> str:
    if not isinstance(model_id, str) or not ID_RE.match(model_id):
        raise ImportRefused("the name must be 2 to 80 characters: letters, digits, '_', '-' or '.', starting with a letter or digit", 400)
    if model_id in set(existing_ids or ()):
        raise ImportRefused(f"a model named {model_id!r} already exists: pick another name", 409)
    if checkpoints_dir and os.path.lexists(os.path.join(checkpoints_dir, model_id)):
        raise ImportRefused(f"the folder {model_id!r} already exists in the models folder: pick another name", 409)
    return model_id


def validate_instruction(text) -> str:
    if not isinstance(text, str):
        raise ImportRefused("the instruction must be a text", 400)
    if not 1 <= len(text) <= 200:
        raise ImportRefused("the instruction must have 1 to 200 characters", 400)
    if not text.isprintable():
        raise ImportRefused("the instruction may only contain printable characters on one line", 400)
    if text.startswith("-"):
        raise ImportRefused("the instruction must not start with '-'", 400)
    return text


def suggest_id(archive_name: str) -> str:
    base = archive_name
    for ext in ARCHIVE_EXTS:
        if base.lower().endswith(ext):
            base = base[:-len(ext)]
            break
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", base).lstrip("_.-")[:80]
    return base if len(base) >= 2 else "model"


# ========================================================================================================== training range
def _round_inward(v: float, up: bool) -> float:
    d = Decimal(repr(float(v))).quantize(Decimal("0.0001"), rounding=ROUND_CEILING if up else ROUND_FLOOR)
    out = float(d)
    return 0.0 if out == 0 else out


def training_range(statistics, action_key: str) -> dict:
    """``statistics.json`` -> ``new_embodiment.action.<action_key>`` min / max, rounded INWARD to 1e-4 (min up, max down).  Refuses a
    missing key, non-finite numbers and min >= max."""
    try:
        st = statistics["new_embodiment"]["action"][action_key]
        lo, hi = st["min"], st["max"]
    except (KeyError, TypeError):
        raise ImportRefused(f"statistics.json has no new_embodiment/action/{action_key}/min,max", 409) from None
    ok = lambda v: isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)   # noqa: E731
    if not (ok(lo) and ok(hi)) or len(lo) != len(hi):
        raise ImportRefused(f"statistics.json action {action_key!r}: min / max must be lists of finite numbers of the same length", 409)
    rlo, rhi = [_round_inward(x, True) for x in lo], [_round_inward(x, False) for x in hi]
    if any(a >= b for a, b in zip(rlo, rhi)):
        raise ImportRefused(f"statistics.json action {action_key!r}: a minimum is not below its maximum after rounding inward", 409)
    return {"min": rlo, "max": rhi}


def pick_action_key(action_keys) -> str:
    """The joint action key of a model (the one the training range belongs to): ``single_arm``, else the only non-EEF key."""
    keys = [k for k in (action_keys or []) if isinstance(k, str)]
    if "single_arm" in keys:
        return "single_arm"
    cand = [k for k in keys if not k.lower().startswith("eef")]
    if len(cand) == 1:
        return cand[0]
    raise ImportRefused(f"cannot tell which of the model's outputs {keys} is the joint output", 409)


# ========================================================================================================= rollout config
def generate_rollout_config(template_path, training_range_: dict, instruction, *, model_id="", template_name="", date="") -> str:
    """The text of a rollout config: the template's settings with ``training_range`` replaced and (only when given) ``instruction``.
    Nothing in the config is resolved relative to the config file's folder (``load_config`` only records ``_path``), so no path is
    rewritten.  A template that pins a checkpoint hash is refused: the new model has another one."""
    try:
        cfg = yaml.safe_load(Path(template_path).read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ImportRefused(f"the run settings of the chosen model cannot be read: {e}", 409) from None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("training_range"), dict):
        raise ImportRefused("the run settings of the chosen model have no training_range", 409)
    if (cfg.get("policy") or {}).get("backend", "groot") != "groot":
        raise ImportRefused("the chosen model is not a GR00T model", 409)
    if isinstance(cfg.get("server"), dict) and cfg["server"].get("expect_checkpoint_sha256"):
        raise ImportRefused("the run settings of the chosen model pin the hash of its own checkpoint: they cannot be copied", 409)
    gi = ((cfg.get("model") or {}).get("goal_onehot") or {}).get("instructions") if isinstance(cfg.get("model"), dict) else None
    if instruction is not None and isinstance(gi, list) and instruction not in gi:
        raise ImportRefused("this kind of model takes one of exactly these instructions: " + " | ".join(map(str, gi)), 400)
    cfg["training_range"] = {"min": list(training_range_["min"]), "max": list(training_range_["max"])}
    if instruction is not None:
        cfg["instruction"] = instruction
    head = (f"# {('rollout_config_' + model_id + '.yaml') if model_id else 'rollout config'} -- groot_ros_rollout.py settings of the model {model_id}.\n"
            f"# Generated by the hub's Add a model page on {date or datetime.date.today().isoformat()}; edit by hand if needed.\n"
            f"# Source: the settings of {template_name or Path(str(template_path)).name} with ONE difference per item: training_range is this model's own\n"
            "#   (statistics.json new_embodiment/action, rounded inward to 1e-4)" + (" and the instruction is the one typed on the page" if instruction is not None else "") + ".\n"
            "# Everything else (gates, limits, cameras, step time, start pose) is the source's: read its header for where the values come from.\n\n")
    return head + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, allow_unicode=True, width=140)


# ============================================================================================================== signatures
def kind_signature(model: dict) -> tuple:
    """(variant, arm, sorted video keys, sorted state keys, sorted action keys, number of action steps) of a model record (catalog
    entry or ``archive_model_view``)."""
    mod = model.get("modality") or {}
    di = model.get("action_delta_indices")
    steps = len(di) if isinstance(di, list) and di else model.get("action_horizon")
    return (model.get("variant"), model.get("arm"), tuple(sorted(mod.get("video") or [])), tuple(sorted(mod.get("state") or [])),
            tuple(sorted(mod.get("action") or [])), steps)


def delta_text(di) -> str | None:
    if not isinstance(di, list) or not di:
        return None
    if len(di) > 1 and all(b - a == di[1] - di[0] for a, b in zip(di, di[1:])):
        return f"{di[0]}..{di[-1]} step {di[1] - di[0]}"
    return f"{len(di)} steps"


def _template_entry(m: dict, own_delta) -> dict | None:
    rc = next((p for p in m.get("inference_profiles") or [] if p.get("kind") == "rollout_config" and p.get("file")), None)
    if m.get("backend") != "groot" or rc is None:
        return None
    di = m.get("action_delta_indices")
    same = own_delta is None or di is None or list(di) == list(own_delta)
    note = None if same else f"the steps are spaced differently: {delta_text(own_delta)} here, {delta_text(di)} in {m['id']}"
    return {"id": m["id"], "rollout_config": rc["name"], "config_file": rc["file"], "instruction": rc.get("instruction"), "instruction_choices": rc.get("goal_instructions"),
            "arm": m.get("arm"), "same_delta": same, "delta_note": note, "mtime": m.get("mtime") or 0.0, "imported": bool(rc.get("imported"))}


def match_templates(sig: tuple, models, own_delta=None) -> list:
    """Existing GR00T models WITH a rollout config whose signature equals ``sig``, best first: same delta indices before different
    ones, then newest.  A different delta index list is a note, not an exclusion."""
    out = []
    for m in models:
        if kind_signature(m) != tuple(sig):
            continue
        t = _template_entry(m, own_delta)
        if t is not None:
            out.append(t)
    out.sort(key=lambda t: (not t["same_delta"], -t["mtime"], t["id"]))
    return out


def _diff_words(sig: tuple, other: tuple, other_id: str) -> list:
    (v, arm, vid, sta, act, n), (v2, arm2, vid2, sta2, act2, n2) = sig, other
    out = []
    if v != v2:
        out.append(f"it is a {'EEF' if v == 'eef' else v or 'unknown-kind'} model, {other_id} is a {'EEF' if v2 == 'eef' else v2 or 'unknown-kind'} model")
    if arm != arm2:
        out.append(f"it drives the {arm or 'unknown'} arm, {other_id} the {arm2 or 'unknown'} arm")
    for label, a, b, ext in (("input", sta, sta2, "takes an extra input"), ("camera", vid, vid2, "takes an extra camera"),
                             ("output", act, act2, "gives out an extra output")):
        extra, missing = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        if extra:
            out.append(f"{ext}: {', '.join(extra)}")
        if missing:
            out.append(f"does not have the {label}: {', '.join(missing)}")
    if n != n2:
        out.append(f"gives out {n if n is not None else 'an unknown number of'} steps at a time, {other_id} {n2 if n2 is not None else 'an unknown number'}")
    return out


def nearest_kind(sig: tuple, models) -> dict | None:
    """The known model (with a rollout config) whose kind differs least from ``sig``, with the differences in plain words."""
    best = None
    for m in models:
        if _template_entry(m, None) is None:
            continue
        diffs = _diff_words(sig, kind_signature(m), m["id"])
        key = (len(diffs), -(m.get("mtime") or 0.0), m["id"])
        if best is None or key < best[0]:
            best = (key, m["id"], diffs)
    return None if best is None else {"model": best[1], "differences": best[2]}


# ======================================================================================================== script profiles
def derive_script_profile(profile: dict | None, instruction, template_instruction=None) -> dict | None:
    """Profile of an imported model: a copy of the source model's ``args``, ``flaps`` and ``script`` (the name of the script version;
    ``--goal-onehot`` is one of the args).  When the operator changed the instruction and
    the args contain ``--instruction <text>``, that text is replaced; with no ``--instruction`` nothing is added.  Nothing else ever
    comes from the browser."""
    if not profile:
        return None
    args = [str(a) for a in profile["args"]]
    if instruction is not None and instruction != template_instruction and "--instruction" in args:
        i = args.index("--instruction")
        if i + 1 < len(args):
            args[i + 1] = instruction
    out = {"args": args, "flaps": bool(profile.get("flaps", False))}
    if profile.get("script"):
        out["script"] = str(profile["script"])
    return out


# ======================================================================================================== imported_models
def _sig(path):
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


_IMPORTED_CACHE: dict = {}
_IMPORTED_LOCK = threading.RLock()


def _clean_entry(mid, e) -> dict:
    if not (isinstance(mid, str) and ID_RE.match(mid) and isinstance(e, dict)):
        raise ValueError(f"models.{mid}: bad id or not a mapping")
    extra = set(e) - {"imported_at", "archive", "runs_like", "rollout_config", "script", "kind", "policy_type", "info", "image_fit"}
    if extra:
        raise ValueError(f"models.{mid}: unknown key(s) {sorted(extra)}")
    if not isinstance(e.get("imported_at"), str):
        raise ValueError(f"models.{mid}.imported_at must be a text")
    a = e.get("archive")
    if a is not None and not (isinstance(a, dict) and isinstance(a.get("name"), str) and isinstance(a.get("size_bytes"), int)
                              and isinstance(a.get("mtime"), (int, float))):
        raise ValueError(f"models.{mid}.archive must be {{name, size_bytes, mtime}}")
    rl = e.get("runs_like")
    if rl is not None and not isinstance(rl, str):
        raise ValueError(f"models.{mid}.runs_like must be a model id or null")
    rc = e.get("rollout_config")
    if rc is not None and not (isinstance(rc, str) and CONFIG_NAME_RE.match(rc)):
        raise ValueError(f"models.{mid}.rollout_config must be a rollout_config*.yaml name or null")
    sc = e.get("script")
    if sc is not None:
        if not (isinstance(sc, dict) and set(sc) <= {"args", "flaps", "script"} and isinstance(sc.get("args"), list) and sc["args"]
                and all(isinstance(x, str) and x for x in sc["args"]) and isinstance(sc.get("flaps", False), bool)
                and (sc.get("script") is None or (isinstance(sc["script"], str) and sc["script"]))):
            raise ValueError(f"models.{mid}.script must be {{args: [...], flaps: bool, script: name}} or null")
    out = {"imported_at": e["imported_at"], "archive": a, "runs_like": rl, "rollout_config": rc,
           "script": None if sc is None else dict({"args": list(sc["args"]), "flaps": bool(sc.get("flaps", False))},
                                                  **({"script": sc["script"]} if sc.get("script") else {}))}
    if "kind" in e:                                    # entries of other kinds of model (and any entry whose import page said how the images were made)
        if e["kind"] not in KINDS:
            raise ValueError(f"models.{mid}.kind must be one of {list(KINDS)}")
        out["kind"] = e["kind"]
    if "policy_type" in e:
        if e["policy_type"] is not None and not isinstance(e["policy_type"], str):
            raise ValueError(f"models.{mid}.policy_type must be a text")
        out["policy_type"] = e["policy_type"]
    if "info" in e:
        if e["info"] is not None and not isinstance(e["info"], dict):
            raise ValueError(f"models.{mid}.info must be a mapping")
        out["info"] = e["info"]
    if "image_fit" in e:
        if e["image_fit"] not in IMAGE_FITS:
            raise ValueError(f"models.{mid}.image_fit must be one of {list(IMAGE_FITS)}")
        out["image_fit"] = e["image_fit"]
    return out


def _read_imported(path) -> dict:
    """The validated entries of imported_models.yaml; ValueError / YAMLError / OSError when the file is not valid."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or set(raw) - {"models"} or not isinstance(raw.get("models", {}) or {}, dict):
        raise ValueError("top level must be a mapping with the key 'models'")
    return {str(mid): _clean_entry(mid, e) for mid, e in (raw.get("models") or {}).items()}


def load_imported(store_dir) -> tuple[dict, list]:
    """``<store>/imported_models.yaml`` -> ({id: entry}, warnings).  Fail closed: an invalid file gives a warning and NO entries.
    Re-read when the file changes."""
    path = os.path.join(str(store_dir), IMPORTED_FILE)
    sig = _sig(path)
    if sig is None:
        return {}, []
    with _IMPORTED_LOCK:
        hit = _IMPORTED_CACHE.get(path)
        if hit and hit[0] == sig:
            return hit[1], list(hit[2])
        warns, models = [], {}
        try:
            models = _read_imported(path)
        except (OSError, yaml.YAMLError, ValueError) as e:
            models = {}
            warns.append(f"{IMPORTED_FILE} is not valid, the models added from the page lose their run settings until it is fixed: {str(e)[:200]}")
        _IMPORTED_CACHE[path] = (sig, models, list(warns))
        return models, warns


def imported_rollout_links(models: dict) -> dict:
    return {e["rollout_config"]: mid for mid, e in models.items() if e.get("rollout_config")}


def imported_script_profiles(store_dir) -> dict:
    """{model id: {"args": [...], "flaps": bool, "script": name (optional)}} of the imported models that have a script-run profile (validation is done by
    ``script_run.load_profiles``, the same as for the YAML file)."""
    models, _ = load_imported(store_dir)
    return {mid: dict(e["script"]) for mid, e in models.items() if e.get("script")}


def write_imported(store_dir, model_id: str, entry: dict) -> None:
    """Add ``entry`` under ``models.<id>`` (atomic write under a file lock).  Refuses to replace an existing entry."""
    entry = _clean_entry(model_id, entry)
    d = Path(store_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / IMPORTED_FILE
    fd = os.open(d / ".imported_models.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        cur = {}
        if path.exists():
            try:
                cur = _read_imported(path)                               # an invalid file is never rewritten
            except (OSError, yaml.YAMLError, ValueError) as e:
                raise ImportRefused(f"{IMPORTED_FILE} is not valid ({str(e)[:120]}): fix or remove it by hand first", 409) from None
        if model_id in cur:
            raise ImportRefused(f"{IMPORTED_FILE} already has an entry for {model_id!r}", 409)
        cur[model_id] = entry
        text = ("# vla_hub: models added from the page (Add a model).  Written by the hub; to undo an import delete the model folder and its\n"
                "# entry here by hand.  Re-read when it changes; an invalid file is ignored as a whole (with a warning on the page).\n"
                + yaml.safe_dump({"models": cur}, sort_keys=True, default_flow_style=None, allow_unicode=True))
        tmp = d / f".{IMPORTED_FILE}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


# ------------------------------------------------------------------------------------------------------------- image fit
_FIT_CACHE: dict = {}


def validate_image_fit(value) -> str:
    if not isinstance(value, str) or value not in IMAGE_FITS:
        raise ImportRefused("image fit must be one of: crop (cut the sides off), stretch (squeezed to fit), unknown (not known)", 400)
    return value


def load_image_fit(store_dir) -> tuple[dict, list]:
    """``<store>/model_image_fit.yaml`` -> ({model id: crop | stretch | unknown}, warnings): what the operator set on a model page.  Fail closed: an
    invalid file gives a warning and no values.  Re-read when the file changes."""
    path = os.path.join(str(store_dir), IMAGE_FIT_FILE)
    sig = _sig(path)
    if sig is None:
        return {}, []
    with _IMPORTED_LOCK:
        hit = _FIT_CACHE.get(path)
        if hit and hit[0] == sig:
            return hit[1], list(hit[2])
        warns, vals = [], {}
        try:
            vals = _read_image_fit(path)
        except (OSError, yaml.YAMLError, ValueError) as e:
            warns.append(f"{IMAGE_FIT_FILE} is not valid, the image fit set on the model pages is ignored until it is fixed: {str(e)[:200]}")
        _FIT_CACHE[path] = (sig, vals, list(warns))
        return vals, warns


def _read_image_fit(path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if raw is None:
        return {}
    if not isinstance(raw, dict) or set(raw) - {"models"} or not isinstance(raw.get("models") or {}, dict):
        raise ValueError("top level must be a mapping with the key 'models'")
    out = {}
    for mid, v in (raw.get("models") or {}).items():
        if not (isinstance(mid, str) and 1 <= len(mid) <= 400) or v not in IMAGE_FITS:
            raise ValueError(f"models.{mid}: must be one of {list(IMAGE_FITS)}")
        out[mid] = v
    return out


def write_image_fit(store_dir, model_id: str, value: str) -> None:
    """Set the image fit of a model (atomic write under a file lock; the file is created on the first write).  An invalid file is never rewritten."""
    validate_image_fit(value)
    d = Path(store_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / IMAGE_FIT_FILE
    fd = os.open(d / ".model_image_fit.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        cur = {}
        if path.exists():
            try:
                cur = _read_image_fit(path)
            except (OSError, yaml.YAMLError, ValueError) as e:
                raise ImportRefused(f"{IMAGE_FIT_FILE} is not valid ({str(e)[:120]}): fix or remove it by hand first", 409) from None
        cur[model_id] = value
        text = ("# vla_hub: how the training images of a model were made 640x480 (crop = centre crop, stretch = squeezed, unknown), set on the model page.\n"
                "# Information for the operator only: nothing in a model run reads it.\n" + yaml.safe_dump({"models": cur}, sort_keys=True, allow_unicode=True))
        tmp = d / f".{IMAGE_FIT_FILE}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def read_extra_files(store_dir, model_id: str) -> list:
    """The small extra files of the archive a model came from (copied to ``<store>/model_imports/<id>/files/``, for reading only): [{name,
    size_bytes, text}]; ``text`` None for a file that is not text or larger than 64 kB."""
    d = os.path.join(str(store_dir), "model_imports", model_id, "files")
    out = []
    for e in sorted(_scandir(d), key=lambda x: x.name):
        try:
            if e.is_symlink() or not e.is_file(follow_symlinks=False):
                continue
            size = e.stat(follow_symlinks=False).st_size
            text = None
            if size <= EXTRA_TEXT_MAX:
                with open(e.path, "rb") as f:
                    text = _text_of(f.read(EXTRA_TEXT_MAX + 1))
        except OSError:
            continue
        out.append({"name": e.name, "size_bytes": size, "text": text})
    return out[:EXTRA_COUNT_MAX]


def leftover_imports(checkpoints_dir, active=()) -> list:
    """``.import-*`` folders of a crashed import (reported, never deleted); ``active``: names of the running import's own folder."""
    return sorted(e.name for e in _scandir(checkpoints_dir) if e.name.startswith(IMPORT_TMP_PREFIX) and e.is_dir(follow_symlinks=False) and e.name not in set(active))


def free_bytes(path) -> int:
    p = os.path.abspath(path)
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return shutil.disk_usage(p).free


# ============================================================================================================== inspection
def _norm_name(name: str) -> str:
    n = name
    while n.startswith("./"):
        n = n[2:]
    return n.rstrip("/")


def _unsafe_name(raw: str) -> str | None:
    if "\x00" in raw:
        return "a NUL character in a name"
    if raw.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", raw):
        return "an absolute path"
    if ".." in raw.replace("\\", "/").split("/"):
        return "a '..' part"
    return None


def _member_kind(m) -> str:
    if m.isreg():
        return "file"
    if m.isdir():
        return "folder"
    if m.issym():
        return "symbolic link"
    if m.islnk():
        return "hard link"
    return "special file (device, pipe or similar)"


def open_archive(path: str):
    low = path.lower()
    if low.endswith((".tar.gz", ".tgz")):
        return tarfile.open(path, "r|gz")
    return tarfile.open(path, "r:")


def _zip_kind(info) -> str:
    mode = (info.external_attr >> 16) & 0xFFFF
    ft = stat.S_IFMT(mode)
    if ft == stat.S_IFLNK:
        return "symbolic link"
    if info.is_dir():
        return "folder" if ft in (0, stat.S_IFDIR) else "special file (device, pipe or similar)"
    if ft in (0, stat.S_IFREG):
        return "file"
    if ft == stat.S_IFDIR:
        return "folder"
    return "special file (device, pipe or similar)"


def zip_problems(infos, max_member: int = ZIP_MEMBER_MAX, max_total: int = ZIP_TOTAL_MAX) -> list:
    """Reasons a zip is refused as a whole, from its member list only (nothing is read): encrypted member, symbolic link or any member
    that is not a regular file / folder, an absolute name, a '..' part, a backslash, a duplicate name, a member above ``max_member`` bytes, all
    members above ``max_total`` bytes, and a zip bomb (a member above 10 MB that is more than 200 times its compressed size)."""
    out, seen, total = [], set(), 0
    infos = list(infos)
    if len(infos) > ZIP_ENTRIES_MAX:
        return [f"the zip has {len(infos)} members (more than {ZIP_ENTRIES_MAX})"]
    for i in infos:
        raw = i.filename
        label = repr(raw[:80])
        if i.flag_bits & 0x1:
            out.append(f"{label}: encrypted member")
        if "\\" in raw:
            out.append(f"{label}: a backslash in the name")
        why = _unsafe_name(raw)
        if why:
            out.append(f"{label}: {why}")
        kind = _zip_kind(i)
        if kind not in ("file", "folder"):
            out.append(f"{label}: a {kind} is not accepted")
        name = _norm_name(raw)
        if name:
            if name in seen:
                out.append(f"{label}: appears twice in the zip")
            seen.add(name)
        if kind == "file":
            if i.file_size > max_member:
                out.append(f"{label}: too big ({i.file_size} bytes, the limit is {max_member})")
            if i.file_size > ZIP_RATIO_FROM and i.file_size > ZIP_RATIO_MAX * max(i.compress_size, 1):
                out.append(f"{label}: {i.file_size} bytes from {i.compress_size} compressed bytes (more than {ZIP_RATIO_MAX} times: a zip bomb)")
            total += i.file_size
    if total > max_total:
        out.append(f"the files in the zip add up to {total} bytes (the limit is {max_total})")
    return out


class _Mem:
    """One archive member, tar or zip alike: ``name`` (as written), ``kind`` ('file', 'folder', 'symbolic link', ...), ``size``; ``open()`` gives a
    binary file object (for a tar: only while the iteration is on this member)."""
    __slots__ = ("name", "kind", "size", "open")

    def __init__(self, name, kind, size, opener):
        self.name, self.kind, self.size, self.open = name, kind, size, opener

    def isreg(self):
        return self.kind == "file"

    def isdir(self):
        return self.kind == "folder"


class _Arc:
    """Tar (plain or gzip, streamed) or zip archive as one iterable of :class:`_Mem`; never extracts anything itself.  ``pre_problems``: the
    zip-wide refusals of :func:`zip_problems` (empty for a tar: its members are checked one by one by the callers)."""

    def __init__(self, path: str):
        self.path = str(path)
        self.is_zip = self.path.lower().endswith(".zip")
        self.pre_problems: list = []
        self._f = None

    def __enter__(self):
        if self._f is not None:
            return self
        if self.is_zip:
            self._f = zipfile.ZipFile(self.path)
            self.pre_problems = zip_problems(self._f.infolist())
        else:
            self._f = open_archive(self.path)
        return self

    def __exit__(self, *exc):
        if self._f is not None:
            self._f.close()
        return False

    def __iter__(self):
        if self.is_zip:
            zf = self._f
            for i in zf.infolist():
                k = _zip_kind(i)
                yield _Mem(i.filename, k, i.file_size if k == "file" else 0, lambda i=i: zf.open(i))
        else:
            tf = self._f
            for m in tf:
                yield _Mem(m.name, _member_kind(m), m.size if m.isreg() else 0, lambda m=m: tf.extractfile(m))


ARC_ERRORS = (OSError, tarfile.TarError, EOFError, zlib.error, zipfile.BadZipFile, NotImplementedError, RuntimeError)


def _text_of(data: bytes):
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def rel_name(d: str) -> str:
    return d.rsplit("/", 1)[-1]


def _bare_dest(rel: str, step: int) -> str:
    """Where a folder named ``checkpoint`` is extracted: next to its place, named ``checkpoint-<step>``."""
    head = rel[:-len("checkpoint")] if rel.endswith("checkpoint") else rel + "/"
    return f"{head}checkpoint-{step}"


def _step_list(ck_dirs):
    return sorted(ck_dirs, key=lambda d: int(re.search(r"checkpoint-(\d+)$", d).group(1)))


def archive_model_view(res: dict) -> dict:
    """The archive's model in the shape of a catalog entry (for ``kind_signature`` / ``match_templates``)."""
    return {"variant": res.get("variant"), "arm": res.get("arm"),
            "modality": {"video": res.get("video_keys"), "state": res.get("state_keys"), "action": res.get("action_keys")},
            "action_delta_indices": res.get("action_delta_indices"), "action_horizon": res.get("action_horizon")}


def public_view(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def _failed_result(path, problems: list) -> dict:
    return {"ok": False, "kind": None, "problems": problems, "checkpoints": [], "total_bytes": 0, "extra_files": [],
            "script": {"included": False, "sha256": None, "same_as_tested": None}, "suggested_id": suggest_id(os.path.basename(path)), "member_count": 0}


def _extras_from(cands, skip=lambda name: False) -> tuple:
    """The small extra files (shown on the page, copied to the store) out of the candidates in archive order: at most EXTRA_COUNT_MAX, the
    rest counted as skipped."""
    extras, skipped = [], 0
    for name, size, text, flag in cands:
        if skip(name):
            continue
        if flag is True:                                          # the pinned script's name: listed when there is room, never counted as skipped
            if len(extras) < EXTRA_COUNT_MAX:
                extras.append({"name": name, "size_bytes": size, "text": text})
        elif flag == "big" or len(extras) >= EXTRA_COUNT_MAX:
            skipped += 1
        else:
            extras.append({"name": name, "size_bytes": size, "text": text})
    return extras, skipped


def _json_of(data):
    try:
        return json.loads(data)
    except (TypeError, ValueError):
        return None


def _int_or_none(v):
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _size_of(shape):
    return _int_or_none(shape[0]) if isinstance(shape, list) and shape else None


def lerobot_info(cfg, train_cfg) -> dict:
    """What a LeRobot step folder says: ``config.json`` (policy type, cameras, state / action size, chunk) and ``train_config.json`` (steps, batch,
    dataset, image transforms).  Every value is None when it is not there."""
    cfg = cfg if isinstance(cfg, dict) else {}
    tr = train_cfg if isinstance(train_cfg, dict) else {}
    ins = cfg.get("input_features") if isinstance(cfg.get("input_features"), dict) else {}
    outs = cfg.get("output_features") if isinstance(cfg.get("output_features"), dict) else {}
    cams, state = [], None
    for k, v in ins.items():
        if not isinstance(v, dict):
            continue
        shape = [x for x in v.get("shape") or [] if isinstance(x, int) and not isinstance(x, bool)] if isinstance(v.get("shape"), list) else None
        if v.get("type") == "VISUAL":
            cams.append({"name": str(k)[len("observation.images."):] if str(k).startswith("observation.images.") else str(k), "shape": shape})
        elif v.get("type") == "STATE" and (state is None or k == "observation.state"):
            state = _size_of(shape)
    action = next((_size_of(v.get("shape")) for v in outs.values() if isinstance(v, dict) and v.get("type") == "ACTION"), None)
    ds = tr.get("dataset") if isinstance(tr.get("dataset"), dict) else {}
    it = ds.get("image_transforms") if isinstance(ds.get("image_transforms"), dict) else {}
    root = ds.get("root")
    return {"policy_type": cfg.get("type") if isinstance(cfg.get("type"), str) else None, "cameras": cams, "state_size": state, "action_size": action,
            "chunk_size": _int_or_none(cfg.get("chunk_size")), "n_action_steps": _int_or_none(cfg.get("n_action_steps")),
            "train_steps": _int_or_none(tr.get("steps")), "batch_size": _int_or_none(tr.get("batch_size")),
            "dataset_repo_id": ds.get("repo_id") if isinstance(ds.get("repo_id"), str) else None,
            "dataset_name": os.path.basename(root.rstrip("/")) if isinstance(root, str) and root.strip("/") else None,
            "image_transforms": it.get("enable") if isinstance(it.get("enable"), bool) else None}


DIT_ARG_KEYS = ("cameras", "fps", "horizon", "data", "steps", "batch_size", "exec_steps", "n_obs_steps", "img_h", "img_w")


def dit_info(args) -> dict:
    """The keys of a DiT ``args.json`` that name the cameras, fps, horizon, the dataset and the training length."""
    args = args if isinstance(args, dict) else {}
    keep = {k: args[k] for k in DIT_ARG_KEYS if k in args and (isinstance(args[k], (int, float, bool)) or (isinstance(args[k], str) and len(args[k]) <= 300))}
    cams = [c.strip() for c in str(args["cameras"]).split(",") if c.strip()] if isinstance(args.get("cameras"), str) else []
    data = args.get("data")
    return {"policy_type": "dit", "cameras": [{"name": c, "shape": None} for c in cams], "args": keep,
            "chunk_size": _int_or_none(args.get("horizon")), "n_action_steps": _int_or_none(args.get("exec_steps")),
            "train_steps": _int_or_none(args.get("steps")), "batch_size": _int_or_none(args.get("batch_size")),
            "dataset_name": os.path.basename(data.rstrip("/")) if isinstance(data, str) and data.strip("/") else None,
            "fps": args.get("fps") if isinstance(args.get("fps"), (int, float)) and not isinstance(args.get("fps"), bool) else None}


def _dest_name(base: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", base).lstrip("._-") or "model"


def _inspect_other(res: dict, kind: str, dirs: list, members: list, files: set, captured: dict, cands: list, problems: list) -> dict:
    """The lerobot / dit half of :func:`inspect_archive`: every detected folder is one step of the model, named after its folder."""
    dirs = sorted(dirs)
    dests = {}
    for d in dirs:
        dests.setdefault(_dest_name(d.rsplit("/", 1)[-1]), []).append(d)
    for dn, ds in dests.items():
        if len(ds) > 1:
            problems.append(f"two model folders would both be called {dn!r}: " + ", ".join(ds))
    for a in dirs:
        for b in dirs:
            if a != b and b.startswith(a + "/"):
                problems.append(f"the model folder {b} is inside the model folder {a}")
    seen, total = set(), 0
    for n, k, size in members:
        owner = next((d for d in dirs if n == d or n.startswith(d + "/")), None)
        if owner is None:
            continue
        if k not in ("file", "folder"):
            problems.append(f"{n}: a {k} inside a model folder is not accepted")
            continue
        if n in seen:
            problems.append(f"{n}: appears twice in the archive")
        seen.add(n)
        if k == "file":
            total += size
    folders = []
    for d in dirs:
        dn = _dest_name(d.rsplit("/", 1)[-1])
        if kind == "lerobot":
            inf = lerobot_info(_json_of(captured.get(f"{d}/config.json")), _json_of(captured.get(f"{d}/train_config.json")))
        else:
            inf = dit_info(_json_of(captured.get(f"{d}/args.json")))
        n_files = sum(1 for n in files if n.startswith(d + "/"))
        size = sum(s for n, k, s in members if k == "file" and n.startswith(d + "/"))
        folders.append({"name": dn, "source": d, "size_bytes": size, "files": n_files, **inf})
    folders.sort(key=lambda f: f["name"])
    types = sorted({f["policy_type"] for f in folders if f.get("policy_type")})
    if len(types) > 1:
        problems.append("the model folders are of different policy types: " + ", ".join(types))
    summary = max(folders, key=lambda f: (f.get("train_steps") or 0, f["name"]))
    info = {k: v for k, v in summary.items() if k not in ("name", "source", "size_bytes", "files")}
    mi_names = sorted((n for n in captured if n.rsplit("/", 1)[-1] == "model_info.json"), key=lambda n: (n.count("/"), n))
    minfo = _json_of(captured[mi_names[0]]) if mi_names else None
    if isinstance(minfo, dict):
        if isinstance(minfo.get("fps"), (int, float)) and not isinstance(minfo.get("fps"), bool):
            info["fps"] = minfo["fps"]
        if isinstance(minfo.get("robot_type"), str):
            info["robot_type"] = minfo["robot_type"]
        feats = minfo.get("features") if isinstance(minfo.get("features"), dict) else {}
        names = (feats.get("observation.state") or {}).get("names") if isinstance(feats.get("observation.state"), dict) else None
        if isinstance(names, list) and all(isinstance(x, str) for x in names):
            info["state_names"] = names[:64]
        if info.get("state_size") is None and isinstance((feats.get("observation.state") or {}).get("shape"), list):
            info["state_size"] = _size_of(feats["observation.state"]["shape"])
    info["folders"] = [{k: v for k, v in f.items() if k in ("name", "source", "train_steps", "files")} for f in folders]
    prefixes = [d + "/" for d in dirs]
    extras, skipped = _extras_from(cands, skip=lambda name: any(name.startswith(p) for p in prefixes))
    res.update({"kind": kind, "policy_type": info.get("policy_type") or kind, "model_folders": folders, "info": info, "total_bytes": total,
                "member_prefixes": prefixes, "folder_map": [[d, _dest_name(d.rsplit("/", 1)[-1])] for d in dirs],
                "expect_files": sum(1 for n, k, _ in members if k == "file" and any(n.startswith(p) for p in prefixes)),
                "extra_files": extras, "extra_files_skipped": skipped, "top": "", "top_folder": None,
                "script": {"included": False, "name": None, "sha256": None, "same_as_tested": None, "tested_sha256": res["script"].get("tested_sha256")},
                "signature": None, "has_statistics": False, "arm": None, "variant": None, "video_keys": [c["name"] for c in info.get("cameras") or []],
                "state_keys": None, "action_keys": None, "action_delta_indices": None, "action_horizon": None, "train_dataset_name": info.get("dataset_name"),
                "training_steps": info.get("train_steps"), "_statistics": None})
    res["ok"] = not problems
    return res


def inspect_archive(path, pinned_script_sha: str | None = None) -> dict:
    """ONE pass over the archive (a tar, tar.gz or zip; never extracted to disk).  ``kind``: ``groot`` (checkpoint folders), ``lerobot`` (folders with
    config.json + model.safetensors, e.g. ACT) or ``dit`` (folders with args.json + one .pt).  For GR00T: the checkpoint folders, sizes, what
    ``experiment_cfg/conf.yaml`` says (arm, kind, keys, delta indices, horizon, training set), the hash of an included ``gr00t_real_infer.py``.
    For all: the text of the small extra files and ``problems``: a non-empty list means the archive can NOT be imported."""
    from .models import groot_conf_info                      # lazy: models.py imports config / store only
    path = str(path)
    problems: list = []
    members: list = []                                       # (name, kind, size)
    captured: dict = {}
    cands: list = []                                         # (name, size, text, flag): the small files outside checkpoint folders (see _extras_from)
    script_sha = None
    script_name = None
    other_n, budget = 0, EXTRA_CAND_BUDGET
    arc = _Arc(path)
    try:
        arc.__enter__()
    except ARC_ERRORS as e:
        return _failed_result(path, [f"the file cannot be read as {'a zip' if arc.is_zip else 'a tar'} archive: {type(e).__name__}: {str(e)[:120]}"])
    unsafe = []
    try:
        if arc.pre_problems:
            res0 = _failed_result(path, ["the zip is not accepted: " + p for p in arc.pre_problems[:6]] + (["..."] if len(arc.pre_problems) > 6 else []))
            res0["member_count"] = 0
            return res0
        for m in arc:
            raw = m.name
            why = _unsafe_name(raw)
            name = _norm_name(raw)
            if why:
                unsafe.append(f"{raw[:80]!r}: {why}")
            if not name:
                continue
            kind = m.kind
            members.append((name, kind, m.size))
            if why or kind != "file":
                continue
            cm = CKPT_FILE_RE.match(name)
            if cm and cm.group("rel") in CAPTURE:
                if m.size <= CAPTURE[cm.group("rel")]:
                    captured[name] = m.open().read()
                else:
                    problems.append(f"{name}: unexpectedly large ({m.size} bytes)")
                continue
            bm = BARE_FILE_RE.match(name)
            if bm and bm.group("rel") in CAPTURE and m.size <= CAPTURE[bm.group("rel")]:
                captured[name] = m.open().read()          # read for a folder named "checkpoint"; the file stays an extra-file candidate until the folder is known to be a checkpoint
            if CKPT_COMP_RE.search(name):
                continue                                      # inside a checkpoint folder: not an extra file
            base = name.rsplit("/", 1)[-1]
            if base == SCRIPT_NAME:
                h = hashlib.sha256()
                src = m.open()
                got = 0
                keep = b""
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    got += len(chunk)
                    if got > 16 * 1024 * 1024:
                        break
                    h.update(chunk)
                    if got <= EXTRA_TEXT_MAX:
                        keep += chunk
                if got <= 16 * 1024 * 1024:
                    script_sha, script_name = h.hexdigest(), name
                if m.size <= EXTRA_COPY_MAX:
                    cands.append((name, m.size, _text_of(keep) if m.size <= EXTRA_TEXT_MAX else None, True))
                continue
            data = None
            if base in OTHER_CAPTURE and m.size <= OTHER_CAPTURE[base] and other_n < OTHER_CAPTURE_COUNT:
                data = m.open().read()
                captured[name] = data
                other_n += 1
            if m.size > EXTRA_COPY_MAX:
                cands.append((name, m.size, None, "big"))
                continue
            text = None
            if m.size <= EXTRA_TEXT_MAX:
                if data is None and budget >= m.size:
                    data = m.open().read()
                if data is not None:
                    budget -= len(data)
                    text = _text_of(data)
            cands.append((name, m.size, text, False))
    except ARC_ERRORS as e:
        problems.append(f"the archive could not be read to the end: {type(e).__name__}: {str(e)[:120]}")
    finally:
        arc.__exit__(None, None, None)
    if unsafe:
        problems.append("the archive has unsafe member names (" + "; ".join(unsafe[:3]) + (", ..." if len(unsafe) > 3 else "") + "): it is not imported")
    files = {n for n, k, _ in members if k == "file"}
    ck_dirs = sorted({m.group("dir") for n in files if (m := CKPT_FILE_RE.match(n)) and m.group("rel") == "config.json"
                      and f"{m.group('dir')}/experiment_cfg/conf.yaml" in files})
    bare_dirs = sorted({m.group("dir") for n in files if (m := BARE_FILE_RE.match(n)) and m.group("rel") == "config.json"
                        and f"{m.group('dir')}/experiment_cfg/conf.yaml" in files})
    if bare_dirs and ck_dirs:
        problems.append("the archive has a folder named checkpoint together with folders named checkpoint-<number>: "
                        "a folder named checkpoint is only accepted when it is the only checkpoint of the archive")
        res_bad = True
    elif len(bare_dirs) > 1:
        problems.append("the archive has more than one folder named checkpoint (" + ", ".join(bare_dirs[:3]) + "): only one is accepted")
        res_bad = True
    else:
        res_bad = False
    ck_dirs = sorted(set(ck_dirs) | set(bare_dirs))
    in_ck = lambda d: any(d == c or d.startswith(c + "/") for c in ck_dirs)       # noqa: E731
    lr_dirs, dit_dirs = [], []
    for n in sorted(files):
        d, _, b = n.rpartition("/")
        if not d or in_ck(d):
            continue
        if b == "config.json" and f"{d}/model.safetensors" in files:
            c = _json_of(captured.get(n))
            if isinstance(c, dict) and isinstance(c.get("type"), str):
                lr_dirs.append(d)
        elif b == "args.json" and sum(1 for x in files if x.startswith(d + "/") and "/" not in x[len(d) + 1:] and x.lower().endswith(".pt")) == 1:
            dit_dirs.append(d)
    extras, skipped_extras = _extras_from(cands, skip=lambda n: any(n.startswith(d + "/") for d in bare_dirs))     # the files of a checkpoint folder are never extra files
    res = {"ok": False, "kind": None, "problems": problems, "checkpoints": [], "total_bytes": 0, "extra_files": extras, "extra_files_skipped": skipped_extras,
           "script": {"included": script_sha is not None, "name": script_name, "sha256": script_sha,
                      "same_as_tested": (script_sha == pinned_script_sha) if (script_sha and pinned_script_sha) else None,
                      "tested_sha256": pinned_script_sha},
           "suggested_id": suggest_id(os.path.basename(path)), "member_count": len(members), "top": "", "top_folder": None}
    found = [k for k, v in (("groot", ck_dirs), ("lerobot", lr_dirs), ("dit", dit_dirs)) if v]
    if len(found) > 1:
        problems.append("the archive holds folders of different kinds of model (" + ", ".join(found) + "): put one kind of model in one archive. Accepted: " + ACCEPTED_LAYOUTS + ".")
        return res
    if found and found[0] != "groot":
        return _inspect_other(res, found[0], lr_dirs if found[0] == "lerobot" else dit_dirs, members, files, captured, cands, problems)
    if not ck_dirs:
        problems.append("no checkpoint folder found, and no other known model layout either. Accepted: " + ACCEPTED_LAYOUTS + ".")
        return res
    res["kind"] = "groot"
    tops = sorted({d.split("/")[0] if "/" in d else "" for d in ck_dirs})
    if len(tops) > 1:
        problems.append("more than one top-level folder holds checkpoints: " + ", ".join(repr(t or '(archive root)') for t in tops))
        return res
    top = tops[0]
    res["top"], res["top_folder"] = top, top or None
    if any(d.count("/") > (2 if top else 1) for d in ck_dirs):
        problems.append("a checkpoint folder is nested deeper than <folder>/<kind>/checkpoint-<number>")
    # the step of every checkpoint folder: from its name; a folder named checkpoint: trainer_state.json global_step, else conf.yaml max_steps
    step_of: dict = {}
    step_src: dict = {}
    for d in ck_dirs:
        mm = re.search(r"checkpoint-(\d+)$", d)
        if mm:
            step_of[d], step_src[d] = int(mm.group(1)), STEP_SRC_NAME
            continue
        st_n = None
        try:
            gs = json.loads(captured[f"{d}/trainer_state.json"]).get("global_step")
            if isinstance(gs, int) and not isinstance(gs, bool) and gs > 0:
                st_n, src = gs, STEP_SRC_STATE
        except (KeyError, ValueError, AttributeError):
            pass
        if st_n is None:
            try:
                ms = (yaml.safe_load(captured[f"{d}/experiment_cfg/conf.yaml"]) or {}).get("max_steps")
                if isinstance(ms, int) and not isinstance(ms, bool) and ms > 0:
                    st_n, src = ms, STEP_SRC_CONF
            except (KeyError, yaml.YAMLError, AttributeError):
                pass
        if st_n is None:
            problems.append(f"the folder {rel_name(d)} has no step number and its conf.yaml has no max_steps")
            st_n, src = 0, "unknown"
        step_of[d], step_src[d] = st_n, src
    if res_bad:
        return res
    sel = sorted(ck_dirs, key=lambda d: step_of[d])
    prefixes = [d + "/" for d in sel]
    seen, total, ck_info = set(), 0, []
    for n, kind, size in members:
        owner = next((d for d in sel if n == d or n.startswith(d + "/")), None)
        if owner is None:
            continue
        if kind not in ("file", "folder"):
            problems.append(f"{n}: a {kind} inside a checkpoint folder is not accepted")
            continue
        if n in seen:
            problems.append(f"{n}: appears twice in the archive")
        seen.add(n)
        if kind == "file":
            total += size
    rel_of = lambda d: d[len(top) + 1:] if top else d      # noqa: E731
    for d in sel:
        names = {n for n in files if n.startswith(d + "/")}
        size = sum(s for n, k, s in members if k == "file" and n.startswith(d + "/"))
        idx = captured.get(f"{d}/model.safetensors.index.json")
        weights = {n.rsplit("/", 1)[-1] for n in names if n[len(d) + 1:].count("/") == 0 and re.match(r"^model.*\.safetensors$", n.rsplit("/", 1)[-1])}
        if idx is not None:
            try:
                wm = json.loads(idx)["weight_map"]
                need = sorted({v for v in wm.values() if isinstance(v, str)})
            except (ValueError, KeyError, TypeError, AttributeError):
                problems.append(f"{d}/model.safetensors.index.json cannot be read")
                need = []
            for shard in need:
                if shard not in weights:
                    problems.append(f"{rel_of(d)}: the weight file {shard} named in model.safetensors.index.json is missing from the archive")
        elif not weights:
            problems.append(f"{rel_of(d)}: no model weight files (model*.safetensors)")
        ck_info.append({"step": step_of[d], "folder": rel_of(d), "member_prefix": d, "size_bytes": size,
                        "has_statistics": f"{d}/statistics.json" in captured, "step_source": step_src[d],
                        "extracted_as": rel_of(d) if step_src[d] == STEP_SRC_NAME else _bare_dest(rel_of(d), step_of[d])})
    res["checkpoints"], res["total_bytes"], res["member_prefixes"] = ck_info, total, prefixes
    res["ckpt_map"] = [[d, _bare_dest(rel_of(d), step_of[d])] for d in sel if step_src[d] != STEP_SRC_NAME]       # SRC -> DEST for the extract child
    res["expect_files"] = sum(1 for n, k, _ in members if k == "file" and any(n.startswith(p) for p in prefixes))
    latest = sel[-1]
    conf = None
    try:
        conf = yaml.safe_load(captured[f"{latest}/experiment_cfg/conf.yaml"])
    except (KeyError, yaml.YAMLError):
        problems.append(f"{rel_of(latest)}/experiment_cfg/conf.yaml is not valid YAML")
    info = groot_conf_info(conf)
    mod = info["modality"] or {}
    if conf is not None and not (mod.get("video") and mod.get("action")):
        problems.append("experiment_cfg/conf.yaml has no video / action keys for new_embodiment: not a GR00T checkpoint of this kind")
    res.update({"arm": info["arm"], "variant": info["variant"], "video_keys": mod.get("video"), "state_keys": mod.get("state"), "action_keys": mod.get("action"),
                "language_keys": mod.get("language"), "action_delta_indices": info["action_delta_indices"], "action_horizon": info["horizon"],
                "train_dataset_name": info["train_dataset"], "training_steps": None})
    try:
        ts = json.loads(captured[f"{latest}/trainer_state.json"])
        res["training_steps"] = ts.get("max_steps") or ts.get("global_step")
    except (KeyError, ValueError, AttributeError):
        if isinstance(conf, dict) and isinstance(conf.get("max_steps"), int):
            res["training_steps"] = conf["max_steps"]
    stats = None
    try:
        st = json.loads(captured[f"{latest}/statistics.json"])
        act = st["new_embodiment"]["action"]
        stats = {"new_embodiment": {"action": {k: {"min": v["min"], "max": v["max"]} for k, v in act.items() if isinstance(v, dict) and "min" in v and "max" in v}}}
    except (KeyError, ValueError, TypeError, AttributeError):
        stats = None
    res["_statistics"] = stats
    res["has_statistics"] = stats is not None
    res["signature"] = list(kind_signature(archive_model_view(res)))
    res["ok"] = not problems
    return res


# ============================================================================================================ extraction child
def _progress(done, total):
    print(f"PROGRESS {done} {total}", flush=True)


def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _rename_noreplace(src: str, dst: str) -> None:
    """``rename`` that never replaces: renameat2(RENAME_NOREPLACE) where the file system has it, else a check and a plain rename (an
    existing empty folder would be replaced by a plain rename, so the check is done right before)."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        r = libc.renameat2(-100, os.fsencode(src), -100, os.fsencode(dst), 1)
        if r == 0:
            return
        e = ctypes.get_errno()
        if e in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(dst)
        if e not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP):
            raise OSError(e, os.strerror(e), dst)
    except AttributeError:
        pass
    if os.path.lexists(dst):
        raise FileExistsError(dst)
    os.rename(src, dst)


def extract_main(argv: list) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="vla_hub.model_import extract")
    ap.add_argument("--archive", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--final", required=True)
    ap.add_argument("--extras", required=True)
    ap.add_argument("--top", default="")
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--files", type=int, required=True)
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--ckpt-map", action="append", default=[], help="SRC=DEST: the archive folder SRC (named checkpoint) becomes the GR00T checkpoint folder DEST (checkpoint-<step>)")
    ap.add_argument("--folder", action="append", default=[], help="SRC=DEST: the archive folder SRC becomes the folder DEST of the new model (lerobot / dit)")
    a = ap.parse_args(argv)
    if bool(a.ckpt or a.ckpt_map) == bool(a.folder):
        print("ERROR: give either --ckpt / --ckpt-map (GR00T) or --folder (other kinds), not both and not none", flush=True)
        return 2
    cmap = []
    for f in a.ckpt_map:
        src, _, dst = f.rpartition("=")
        if not src or not re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*/)*checkpoint-[1-9]\d*$", dst):
            print(f"ERROR: bad --ckpt-map {f!r}", flush=True)
            return 2
        cmap.append((src.rstrip("/"), dst))
    fmap = []
    for f in a.folder:
        src, _, dst = f.rpartition("=")
        if not src or not re.match(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", dst):
            print(f"ERROR: bad --folder {f!r}", flush=True)
            return 2
        fmap.append((src.rstrip("/"), dst))
    delay = float(os.environ.get("VLA_HUB_IMPORT_TEST_DELAY_S", "0") or 0)      # tests only: a pause after every 1 MB chunk
    tmp, final, top = os.path.abspath(a.tmp), os.path.abspath(a.final), a.top
    prefixes = [c.rstrip("/") + "/" for c in a.ckpt] + [src + "/" for src, _ in cmap] or [src + "/" for src, _ in fmap]
    if os.path.dirname(tmp) != os.path.dirname(final) or not os.path.basename(tmp).startswith(IMPORT_TMP_PREFIX):
        print("ERROR: the temporary folder must be a .import-* folder next to the final one", flush=True)
        return 2
    if os.path.lexists(final):
        print(f"ERROR: {os.path.basename(final)} already exists: nothing was written", flush=True)
        return 2
    tf = _Arc(a.archive)
    try:
        tf.__enter__()
    except ARC_ERRORS as e:
        print(f"ERROR: cannot read the archive: {e}", flush=True)
        return 1
    if tf.pre_problems:
        print("ERROR: the zip is not accepted: " + "; ".join(tf.pre_problems[:3])[:300], flush=True)
        tf.__exit__(None, None, None)
        return 1
    os.mkdir(tmp, 0o755)                                                      # fails when it exists: this folder is ours alone
    extras_dir = os.path.abspath(a.extras)
    done = files = extra_n = 0
    last = 0.0
    _progress(0, a.total)

    def dest_of(base, rel):
        p = os.path.normpath(os.path.join(base, rel))
        if not (p == base or p.startswith(base + os.sep)):
            raise ValueError(f"path escapes its folder: {rel!r}")
        return p

    try:
        with tf:
            for m in tf:
                why = _unsafe_name(m.name)
                if why:
                    raise ValueError(f"unsafe member name {m.name[:80]!r}: {why}")
                name = _norm_name(m.name)
                if not name:
                    continue
                inside = any(name == p[:-1] or name.startswith(p) for p in prefixes)
                if inside:
                    mapped = next((x for x in (cmap or fmap) if name == x[0] or name.startswith(x[0] + "/")), None)
                    if mapped is not None:
                        rel = mapped[1] + name[len(mapped[0]):]
                    elif fmap:
                        rel = fmap[0][1] + name[len(fmap[0][0]):]
                    else:
                        rel = name[len(top) + 1:] if top else name
                    target = dest_of(tmp, rel)
                    if m.isdir():
                        os.makedirs(target, mode=0o755, exist_ok=True)
                        continue
                    if not m.isreg():
                        raise ValueError(f"{name}: a {m.kind} is not accepted")
                    os.makedirs(os.path.dirname(target), mode=0o755, exist_ok=True)
                    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
                    wrote = 0
                    try:
                        src = m.open()
                        for chunk in iter(lambda: src.read(1 << 20), b""):
                            view = memoryview(chunk)
                            while view:
                                view = view[os.write(fd, view):]
                            wrote += len(chunk)
                            done += len(chunk)
                            now = time.monotonic()
                            if now - last >= 0.5:
                                last = now
                                _progress(done, a.total)
                            if delay:
                                time.sleep(delay)
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    if wrote != m.size:
                        raise ValueError(f"{name}: wrote {wrote} bytes, the archive says {m.size}")
                    files += 1
                elif m.isreg() and not CKPT_COMP_RE.search(name) and m.size <= EXTRA_COPY_MAX and extra_n < EXTRA_COUNT_MAX:
                    base = re.sub(r"[^A-Za-z0-9._-]+", "_", name.rsplit("/", 1)[-1]).lstrip(".") or "file"
                    os.makedirs(extras_dir, mode=0o755, exist_ok=True)
                    tgt = os.path.join(extras_dir, base)
                    n = 1
                    while os.path.lexists(tgt):
                        n += 1
                        tgt = os.path.join(extras_dir, f"{n}_{base}")
                    with open(tgt, "xb") as f:
                        f.write(m.open().read(EXTRA_COPY_MAX + 1)[:EXTRA_COPY_MAX])
                    try:
                        os.chmod(tgt, 0o644)                                      # data only: never executable
                    except OSError:
                        pass
                    extra_n += 1
        if files != a.files or done != a.total:
            raise ValueError(f"expected {a.files} files / {a.total} bytes, wrote {files} files / {done} bytes (the archive changed while it was read?)")
        _progress(done, a.total)
        for root, dirs, fnames in os.walk(tmp):
            _fsync_dir(root)
        _rename_noreplace(tmp, final)
        _fsync_dir(os.path.dirname(final))
    except (ValueError,) + ARC_ERRORS as e:
        print(f"ERROR: {type(e).__name__}: {str(e)[:300]}", flush=True)
        return 1
    print("DONE", flush=True)
    return 0


def progress_from_tail(lines) -> dict | None:
    """Last ``PROGRESS <done> <total>`` line of the child's output -> {done_bytes, total_bytes, percent}."""
    for line in reversed(list(lines or [])):
        m = re.match(r"^PROGRESS (\d+) (\d+)$", str(line))
        if m:
            d, t = int(m.group(1)), int(m.group(2))
            return {"done_bytes": d, "total_bytes": t, "percent": round(100.0 * d / t, 1) if t else 100.0}
    return None


def error_from_tail(lines) -> str | None:
    for line in reversed(list(lines or [])):
        if str(line).startswith("ERROR: "):
            return str(line)[7:]
    return None


def safe_remove_tmp(tmp: str, checkpoints_dir: str) -> bool:
    """Remove the recorded temporary folder (and only that): it must be a real folder named ``.import-*`` directly in the models folder."""
    p = os.path.abspath(tmp)
    if (os.path.dirname(p) != os.path.abspath(checkpoints_dir) or not os.path.basename(p).startswith(IMPORT_TMP_PREFIX)
            or os.path.islink(p) or not os.path.isdir(p)):
        return False
    shutil.rmtree(p, ignore_errors=True)
    return True


# ===================================================================================================================== service
class ModelImports:
    """State and actions of the Add a model page.  ``catalog``: the hub's Catalog; ``jobs``: its JobRegistry (kind ``model_import``)."""

    def __init__(self, catalog, jobs, python: str = sys.executable, free_space=None, child_env: dict | None = None,
                 clock=time.time, model_server=None):
        self.catalog, self.jobs, self.python = catalog, jobs, python
        self.model_server = model_server             # optional ModelServer: the "keep a copy on this computer" choice (None = not offered)
        self.free_space = free_space or free_bytes
        self.child_env = dict(child_env or {})
        self.clock = clock
        self._lock = threading.RLock()
        self._start_lock = threading.Lock()          # the checks of a new import and the start of its job are one step (parallel imports)
        self._cache: dict = {}                       # (path, size, mtime_ns) -> inspect result
        self._inspect = {"state": "idle", "inbox": None, "name": None, "message": "", "result": None}
        self._thread: threading.Thread | None = None

    # ---- paths
    @property
    def cfg(self):
        return self.catalog.cfg

    @property
    def store_dir(self) -> str:
        return str(self.catalog.store.dir)

    @property
    def checkpoints_dir(self) -> str:
        return self.cfg.groot_checkpoints_dir

    @property
    def models_dir(self) -> str:
        return self.cfg.models_dir

    def target_dir(self, kind) -> str:
        """The folder a new model of this kind is created in: GR00T <groot_home>/checkpoints, the others <models_home>."""
        return self.checkpoints_dir if kind in (None, "groot") else self.models_dir

    def _pinned_sha(self):
        try:
            from .robot import script_run as SR
            data = yaml.safe_load(Path(getattr(self.cfg, "script_runs_config", "") or SR.DEFAULT_CONFIG).read_text())
            sha = data["scripts"][data["default_script"]]["sha256"]
            return sha if isinstance(sha, str) else None
        except Exception:                            # noqa: BLE001
            return None

    def _script_profile_of(self, model_id: str) -> dict | None:
        """The script-run profile (args, flaps) of an existing model: from script_runs.yaml or an earlier import; None when it has none."""
        try:
            from .robot import script_run as SR
            path = getattr(self.cfg, "script_runs_config", "") or SR.DEFAULT_CONFIG
            prof = SR.load_profiles(path, extra_models=imported_script_profiles(self.store_dir))
            mp = prof.models.get(model_id)
            return None if mp is None else {"args": list(mp["args"]), "flaps": bool(mp["flaps"]), "script": mp["script"]}
        except Exception:                            # noqa: BLE001
            return None

    def _models(self) -> list:
        return self.catalog.list_models()

    @property
    def max_parallel(self) -> int:
        v = getattr(self.cfg, "model_import_max_parallel", 2)
        return max(1, min(4, v)) if isinstance(v, int) and not isinstance(v, bool) else 2

    @staticmethod
    def _job_view(job) -> dict:
        jd = job.to_dict()
        prog = progress_from_tail(job.runner.tail_lines())
        jd["progress"] = prog if jd["state"] != "done" else {"done_bytes": (prog or {}).get("total_bytes"), "total_bytes": (prog or {}).get("total_bytes"), "percent": 100.0}
        return jd

    def _running_imports(self) -> list:
        """The imports that run now: [{id, archive_path, target, total, remaining}] (``remaining``: bytes still to be written)."""
        out = []
        for j in self.jobs.running_jobs("model_import"):
            pr = j.params or {}
            total = pr.get("total_bytes") or 0
            done = (progress_from_tail(j.runner.tail_lines()) or {}).get("done_bytes") or 0
            out.append({"id": pr.get("id"), "archive_path": pr.get("archive_path"), "archive": pr.get("archive"), "target": pr.get("target"),
                        "total": total, "remaining": max(0, total - done)})
        return out

    # ---- status
    def status(self) -> dict:
        cfg = self.cfg
        models = self._models()
        job = self.jobs.get("model_import")                   # the one that runs (the latest when none runs): what older callers read
        jd = self._job_view(job) if job is not None else None
        jobs_view = [self._job_view(j) for j in self.jobs.family("model_import")]          # every import, oldest first
        without = []
        for m in models:
            if m.get("backend") != "groot":
                continue
            if any(p.get("kind") == "rollout_config" for p in m.get("inference_profiles") or []):
                continue
            without.append(self._without_entry(m, models))
        with self._lock:
            ins = {k: v for k, v in self._inspect.items() if k != "result"}
            ins["result"] = None if self._inspect["result"] is None else self._with_matches(self._inspect["result"], models)
        try:
            free = self.free_space(self.checkpoints_dir)
        except OSError:
            free = None
        left = sorted(set(leftover_imports(self.checkpoints_dir, self.catalog.active_import_tmps) + leftover_imports(self.models_dir, self.catalog.active_import_tmps)))
        return {"inboxes": list_inbox(cfg.model_inbox_dirs), "inspect": ins, "job": jd, "jobs": jobs_view, "max_parallel": self.max_parallel, "without_settings": without, "leftovers": left,
                "models_folder": self.checkpoints_dir, "free_bytes": free, "min_free_extra_bytes": MIN_FREE_EXTRA_BYTES,
                "writable": os.access(self._nearest(self.checkpoints_dir), os.W_OK | os.X_OK),
                "local_copies": (self._copies() is not None) if self.model_server is not None else bool((getattr(cfg, "local_model_copies", None) or {}).get("locations"))}

    # ---- keep a copy on an internal SSD (2026-11-17)
    def _copies(self):
        """The LocalCopies of the model server when the feature is set up, else None."""
        cp = getattr(self.model_server, "copies", None)
        return cp if cp is not None and cp.enabled else None

    def local_copy_options(self, step_bytes) -> dict | None:
        """What the import page needs to draw "Where to keep it": the locations with free space and whether each can take ``step_bytes``
        (the highest step, the one a load uses).  statvfs of the locations only (no drive scan).  None when not set up."""
        cp = self._copies()
        if cp is None:
            return None
        from .local_copy import space_refusal
        out = []
        for loc in cp.locations:
            st = cp.location_state(loc)
            usable, reason = st["available"], st["reason"]
            if usable and isinstance(step_bytes, int):
                why = space_refusal(st["free_bytes"] or 0, step_bytes, cp.min_free)
                if why:
                    usable, reason = False, why
            out.append({"key": loc["key"], "label": loc["label"], "free_bytes": st["free_bytes"], "usable": bool(usable), "reason": reason})
        return {"step_bytes": step_bytes, "min_free_after_bytes": cp.min_free, "locations": out}

    def _check_local_copy(self, key, res) -> str | None:
        """Request-time check of the ``local_copy`` field: the location key (None = no copy).  Raises :class:`ImportRefused`."""
        if key is None or key == "":
            return None
        if not isinstance(key, str):
            raise ImportRefused("local_copy must be the key of one of the places named on the page, or empty", 400)
        cp = self._copies()
        if cp is None:
            raise ImportRefused("keeping a model copy on this computer is not set up (config local_model_copies)", 409)
        loc = next((x for x in cp.locations if x["key"] == key), None)
        if loc is None:
            raise ImportRefused(f"unknown place {key!r} for the copy on this computer", 400)
        opt = next((o for o in self.local_copy_options(self._top_step_bytes(res))["locations"] if o["key"] == key), None)
        if opt is None or not opt["usable"]:
            raise ImportRefused(f"{loc['label']}: {(opt or {}).get('reason') or 'not available'}; choose another place or none (nothing was unpacked)", 409)
        return key

    @staticmethod
    def _top_step_bytes(res):
        cks = res.get("checkpoints") or []
        return max(cks, key=lambda c: c["step"])["size_bytes"] if cks else None

    def _start_local_copy(self, mid: str, key: str) -> str:
        """Start the copy of the highest step of the new model through the Run page's path (``ModelServer.copy_start``: all its refusals
        apply).  Returns the sentence for the final message.  Never raises, never retries."""
        label = key
        try:
            cp = self._copies()
            label = next((x["label"] for x in cp.locations if x["key"] == key), key) if cp is not None else key
            self.catalog.invalidate()                                # the new model must be known to the server's catalog view
            m = next((x for x in self._models() if x["id"] == mid), None)
            steps = [x["step"] for x in (m or {}).get("steps") or [] if isinstance(x.get("step"), int)]
            if not steps:
                raise ImportRefused("the new model has no checkpoint step in the catalog yet")
            top = max(steps)
            self.model_server.copy_start(mid, top, key)
            return f" A copy of step {top} on {label} was started: see its progress on this page."
        except Exception as e:      # noqa: BLE001
            why = getattr(e, "message", None) or f"{type(e).__name__}: {str(e)[:160]}"
            return f" The copy on {label} was not started: {why.rstrip('.')}. Start it on the model's Run page."

    @staticmethod
    def _nearest(p):
        p = os.path.abspath(p)
        while p and not os.path.exists(p) and os.path.dirname(p) != p:
            p = os.path.dirname(p)
        return p

    def _without_entry(self, m, models) -> dict:
        sig = kind_signature(m)
        temps = match_templates(sig, models, m.get("action_delta_indices"))
        temps = [t for t in temps if t["id"] != m["id"]]
        return {"id": m["id"], "arm": m.get("arm"), "variant": m.get("variant"), "size_bytes": m.get("size_bytes"), "mtime_iso": m.get("mtime_iso"),
                "signature": list(sig), "templates": self._decorate(temps), "nearest": None if temps else nearest_kind(sig, [x for x in models if x["id"] != m["id"]]),
                "imported": bool(m.get("imported"))}

    def _decorate(self, temps) -> list:
        out = []
        for t in temps:
            t = {k: v for k, v in t.items() if k != "config_file"}
            t["has_script_profile"] = self._script_profile_of(t["id"]) is not None
            out.append(t)
        return out

    def _with_matches(self, res: dict, models: list) -> dict:
        out = public_view(res)
        if res.get("signature"):
            view = archive_model_view(res)
            sig = tuple(res["signature"])
            out["signature"] = list(sig)
            temps = match_templates(sig, models, view.get("action_delta_indices"))
            out["templates"] = self._decorate(temps)
            out["nearest"] = None if temps else nearest_kind(sig, models)
        else:
            out["templates"], out["nearest"] = [], None
        try:
            out["free_bytes"] = self.free_space(self.checkpoints_dir)
        except OSError:
            out["free_bytes"] = None
        out["needed_bytes"] = (res.get("total_bytes") or 0) + MIN_FREE_EXTRA_BYTES
        kind = res.get("kind") or "groot"
        out["target_folder"] = self.target_dir(kind)
        out["target_writable"] = os.access(self._nearest(self.target_dir(kind)), os.W_OK | os.X_OK)
        if kind != "groot":                                      # no run settings, no copy on the SSD for these; the drive is the one of models_home
            try:
                out["free_bytes"] = self.free_space(self.models_dir)
            except OSError:
                out["free_bytes"] = None
            out["local_copy"] = None
            return out
        out["local_copy"] = self.local_copy_options(self._top_step_bytes(res)) if res.get("ok") else None
        return out

    # ---- inspect (worker thread; the result is cached by size + mtime)
    def inspect(self, inbox, name) -> dict:
        arch = resolve_archive(self.cfg.model_inbox_dirs, inbox, name)
        key = (arch["path"], arch["size_bytes"], arch["mtime_ns"])
        with self._lock:
            if self._cache.get(key) is not None:
                self._inspect = {"state": "done", "inbox": inbox, "name": name, "message": "", "result": self._cache[key]}
                return {"ok": True, "state": "done", "message": "the file was looked at before: nothing changed"}
            if self._thread is not None and self._thread.is_alive():
                raise ImportRefused("another file is being looked at: wait until it is done", 409)
            self._inspect = {"state": "running", "inbox": inbox, "name": name, "message": "", "result": None}
            self._thread = threading.Thread(target=self._inspect_work, args=(key, inbox, name), name="model-inspect", daemon=True)
            self._thread.start()
        return {"ok": True, "state": "running", "message": "looking inside the file (a .tar.gz has to be read to the end: this can take minutes)"}

    def _inspect_work(self, key, inbox, name):
        try:
            res = inspect_archive(key[0], self._pinned_sha())
            res["archive"] = {"name": name, "size_bytes": key[1], "mtime": key[2] / 1e9}
            with self._lock:
                self._cache[key] = res
                while len(self._cache) > 4:
                    self._cache.pop(next(iter(self._cache)))
                self._inspect = {"state": "done", "inbox": inbox, "name": name, "message": "", "result": res}
        except Exception as e:      # noqa: BLE001
            with self._lock:
                self._inspect = {"state": "failed", "inbox": inbox, "name": name, "message": f"the file could not be inspected: {type(e).__name__}: {str(e)[:160]}", "result": None}

    def inspect_sync(self, inbox, name) -> tuple[dict, dict]:
        arch = resolve_archive(self.cfg.model_inbox_dirs, inbox, name)
        key = (arch["path"], arch["size_bytes"], arch["mtime_ns"])
        with self._lock:
            res = self._cache.get(key)
        if res is None:
            res = inspect_archive(arch["path"], self._pinned_sha())
            res["archive"] = {"name": name, "size_bytes": arch["size_bytes"], "mtime": arch["mtime"]}
            with self._lock:
                self._cache[key] = res
        return arch, res

    # ---- settings (shared by import and setup)
    def _check_runs_like(self, sig, own_delta, runs_like, instruction, exclude=None):
        """-> (template entry | None, instruction | None).  ``runs_like`` must be one of the models that match the kind."""
        if runs_like in (None, ""):
            if instruction not in (None, ""):
                raise ImportRefused("an instruction can only be given together with 'runs like'", 400)
            return None, None
        if not isinstance(runs_like, str):
            raise ImportRefused("runs_like must be a model id or empty", 400)
        temps = [t for t in match_templates(tuple(sig), self._models(), own_delta) if t["id"] != exclude]
        t = next((x for x in temps if x["id"] == runs_like), None)
        if t is None:
            raise ImportRefused(f"{runs_like!r} is not a model of the same kind with run settings: the settings of a different kind of model are never copied", 409)
        ins = None if instruction in (None, "") else validate_instruction(instruction)
        return t, ins

    def _range_for(self, stats, action_keys, template) -> dict:
        key = pick_action_key(action_keys)
        try:
            cfg = yaml.safe_load(Path(template["config_file"]).read_text()) if template.get("config_file") else None
        except (OSError, yaml.YAMLError):
            cfg = None
        ck = ((cfg or {}).get("model") or {}).get("action_key") if isinstance(cfg, dict) else None
        if ck and ck != key:
            raise ImportRefused(f"the run settings of {template['id']} use the output {ck!r}, the new model's joint output is {key!r}", 409)
        return training_range(stats, key)

    def _template_file(self, template_id: str, rc_name: str):
        for m in self._models():
            if m["id"] == template_id:
                for p in m.get("inference_profiles") or []:
                    if p.get("kind") == "rollout_config" and p.get("name") == rc_name and p.get("file"):
                        return p["file"]
        raise ImportRefused(f"the run settings of {template_id!r} are gone", 409)

    def _repo_config_names(self) -> set:
        return {e.name for e in _scandir(self.cfg.rollout_configs_dir) if e.name.startswith("rollout_config")}

    def apply_settings(self, plan: dict) -> list:
        """The settings step.  ``plan``: id, runs_like, template (entry), instruction, stats, action_keys, archive (dict|None), arm,
        existing_notes.  Returns the list of what could NOT be done (empty = all done); never raises."""
        problems = []
        mid, store = plan["id"], self.store_dir
        today = datetime.date.fromtimestamp(self.clock()).isoformat()
        rc_name, script = None, None
        t = plan.get("template")
        if t is not None:
            try:
                rc_name = f"rollout_config_{mid}.yaml"
                if rc_name in self._repo_config_names():
                    raise ImportRefused(f"{rc_name} exists in tools/groot_inference", 409)
                rng = self._range_for(plan["stats"], plan["action_keys"], t)
                text = generate_rollout_config(self._template_file(t["id"], t["rollout_config"]), rng, plan.get("instruction"), model_id=mid,
                                               template_name=t["rollout_config"], date=today)
                d = Path(store) / "rollout_configs"
                d.mkdir(parents=True, exist_ok=True)
                target = d / rc_name
                if target.exists():
                    raise ImportRefused(f"{target} exists already: it is never overwritten", 409)
                tmp = d / f".{rc_name}.{os.getpid()}.tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(text)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, target)
                script = derive_script_profile(self._script_profile_of(t["id"]), plan.get("instruction"), t.get("instruction"))
            except ImportRefused as e:
                problems.append(f"no run settings were written: {e.message}")
                rc_name, script = None, None
            except Exception as e:  # noqa: BLE001
                problems.append(f"no run settings were written: {type(e).__name__}: {str(e)[:160]}")
                rc_name, script = None, None
        entry = {"imported_at": datetime.datetime.fromtimestamp(self.clock()).isoformat(timespec="seconds"),
                 "archive": plan.get("archive"), "runs_like": t["id"] if (t and rc_name) else None, "rollout_config": rc_name, "script": script}
        other = plan.get("kind", "groot") != "groot"
        if other:
            entry.update({"kind": plan["kind"], "policy_type": plan.get("policy_type"), "info": plan.get("info") or {}})
        if plan.get("image_fit_given"):
            entry["image_fit"] = plan.get("image_fit") or "unknown"
        try:
            write_imported(store, mid, entry)
        except Exception as e:      # noqa: BLE001
            problems.append(f"the entry in {IMPORTED_FILE} could not be written: {getattr(e, 'message', None) or str(e)[:160]}")
        arch = plan.get("archive")
        src = f"Added from {arch['name']} on {today}" if arch else f"Run settings added on {today}"
        if other:
            sentence = f"{src}; {NOT_RUNNABLE_TEXT[0].lower() + NOT_RUNNABLE_TEXT[1:]}"
        elif t and rc_name:
            sentence = f"{src}; run settings copied from {t['id']}."
        else:
            sentence = f"{src}; no run settings yet (a developer has to set up a run for this kind of model)."
        notes = (plan.get("existing_notes") + "\n" if plan.get("existing_notes") else "") + sentence
        fields = {"notes": notes[:4000]}
        if plan.get("arm") and plan.get("set_arm", True):
            fields["arm"] = plan["arm"]
        try:
            self.catalog.update_sidecar("models", mid, fields)
        except Exception as e:      # noqa: BLE001
            problems.append(f"the note of the model could not be saved: {str(e)[:160]}")
        self.catalog.refresh()
        return problems

    # ---- import (extraction job)
    def import_model(self, inbox, name, model_id, runs_like, instruction, local_copy=None, image_fit=None) -> dict:
        arch, res = self.inspect_sync(inbox, name)
        if not res.get("ok"):
            raise ImportRefused("this file cannot be imported: " + "; ".join(res.get("problems") or ["unknown problem"]), 409)
        kind = res.get("kind") or "groot"
        fit = "unknown" if image_fit is None else validate_image_fit(image_fit)
        _, bad = load_imported(self.store_dir)
        if bad:
            raise ImportRefused(bad[0] + " (fix or remove the file by hand, then try again: nothing was copied)", 409)
        existing = {m["id"] for m in self._models()}
        target = self.target_dir(kind)
        mid = validate_id(model_id, existing, target)
        template = ins = stats = None
        if kind != "groot":
            if runs_like not in (None, "") or instruction not in (None, ""):
                raise ImportRefused("run settings can only be made for a GR00T model: " + NOT_RUNNABLE_TEXT, 400)
            if local_copy not in (None, ""):
                raise ImportRefused("a copy on this computer is only offered for GR00T models", 400)
        else:
            view = archive_model_view(res)
            template, ins = self._check_runs_like(res["signature"], view["action_delta_indices"], runs_like, instruction)
            stats = res.get("_statistics")
        if template is not None:
            if stats is None:
                raise ImportRefused("the archive has no readable statistics.json: run settings cannot be made for it", 409)
            self._range_for(stats, res.get("action_keys"), {**template, "config_file": self._template_file(template["id"], template["rollout_config"])})
            if f"rollout_config_{mid}.yaml" in self._repo_config_names():
                raise ImportRefused(f"rollout_config_{mid}.yaml already exists in tools/groot_inference: pick another name", 409)
        with self._start_lock:
            return self._import_locked(arch, res, name, kind, fit, image_fit, mid, target, template, ins, stats, runs_like, local_copy)

    def _import_locked(self, arch, res, name, kind, fit, image_fit, mid, target, template, ins, stats, runs_like, local_copy) -> dict:
        from .jobs import JobBusy
        running = self._running_imports()
        for r in running:
            if r["archive_path"] == arch["path"]:
                raise JobBusy(f"this archive is being imported already (as {r['id']}): wait until it is done")
            if r["id"] == mid:
                raise JobBusy(f"a model named {mid} is being imported already: pick another name or wait until it is done")
        if len(running) >= self.max_parallel:
            raise JobBusy(f"{len(running)} imports are running already, the most that may run at once ({self.max_parallel}): wait until one is done")
        busy_bytes = sum(r["remaining"] for r in running if r["target"] == target)
        need = res["total_bytes"] + MIN_FREE_EXTRA_BYTES
        try:
            free = self.free_space(target)
        except OSError as e:
            raise ImportRefused(f"the models folder cannot be checked for free space: {e}", 409) from None
        if free - busy_bytes < need:
            raise ImportRefused(f"not enough free space on the drive: {free / 1e9:.1f} GB free"
                                + (f", {busy_bytes / 1e9:.1f} GB of that still to be written by imports that are running" if busy_bytes else "")
                                + f", {need / 1e9:.1f} GB needed ({res['total_bytes'] / 1e9:.1f} GB of files + 2 GB reserve)", 409)
        if not os.access(self._nearest(target), os.W_OK | os.X_OK):
            raise ImportRefused(f"the models folder {target} is not writable", 409)
        local_key = self._check_local_copy(local_copy, res) if kind == "groot" else None
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.clock()))
        ck = target
        tmp = os.path.join(ck, f"{IMPORT_TMP_PREFIX}{mid}-{stamp}")
        final = os.path.join(ck, mid)
        extras_tmp = os.path.join(self.store_dir, "model_imports", f".extras-{mid}-{stamp}")
        os.makedirs(ck, exist_ok=True)
        cmd = ["nice", "-n", "19"] + (["ionice", "-c3"] if shutil.which("ionice") else []) + [
            self.python, "-m", "vla_hub.model_import", "extract", "--archive", arch["path"], "--tmp", tmp, "--final", final, "--extras", extras_tmp,
            "--top", res.get("top") or "", "--total", str(res["total_bytes"]), "--files", str(res["expect_files"])]
        if kind == "groot":
            mapped = {src for src, _ in res.get("ckpt_map") or []}
            for p in res["member_prefixes"]:
                if p.rstrip("/") not in mapped:
                    cmd += ["--ckpt", p]
            for src, dst in res.get("ckpt_map") or []:
                cmd += ["--ckpt-map", f"{src}={dst}"]
        else:
            for src, dst in res["folder_map"]:
                cmd += ["--folder", f"{src}={dst}"]
        plan = {"id": mid, "template": template, "instruction": ins, "stats": stats, "action_keys": res.get("action_keys"), "arm": res.get("arm"),
                "archive": {"name": name, "size_bytes": arch["size_bytes"], "mtime": arch["mtime"]}, "tmp": tmp, "final": final, "extras_tmp": extras_tmp,
                "runs_like": runs_like or None, "local_copy": local_key, "kind": kind, "target": ck, "image_fit": fit,
                "policy_type": res.get("policy_type") if kind != "groot" else None, "info": res.get("info") if kind != "groot" else None,
                "image_fit_given": image_fit is not None}
        tool_dir = str(Path(__file__).resolve().parent.parent)

        def finish(job, rc):
            return self._finish_import(job, rc, plan)
        own_tmp = os.path.basename(tmp)
        plan["own_tmp"] = own_tmp
        self.catalog.active_import_tmps.add(own_tmp)
        try:
            job = self.jobs.start(f"model_import:{mid}", cmd, cwd=tool_dir, label=f"Adding model {mid}",
                                  params={"id": mid, "archive": name, "archive_path": arch["path"], "tmp": tmp, "total_bytes": res["total_bytes"],
                                          "local_copy": local_key, "kind": kind, "target": target},
                                  env=self.child_env, on_finish=finish)
        except BaseException:
            self.catalog.active_import_tmps.discard(own_tmp)
            raise
        return {"ok": True, "message": f"copying {res['total_bytes'] / 1e9:.1f} GB into the models folder (low priority; it can be cancelled)",
                "job": job.to_dict(), "id": mid}

    def _finish_import(self, job, rc, plan):
        try:
            return self._finish_import2(job, rc, plan)
        finally:
            self.catalog.active_import_tmps.discard(plan.get("own_tmp") or os.path.basename(plan["tmp"]))      # only this import's own name

    def _finish_import2(self, job, rc, plan):
        ck = plan.get("target") or self.checkpoints_dir
        if rc != 0:
            safe_remove_tmp(plan["tmp"], ck)
            if os.path.basename(plan["extras_tmp"]).startswith(".extras-"):
                shutil.rmtree(plan["extras_tmp"], ignore_errors=True)
            why = error_from_tail(job.runner.tail_lines())
            return (False, why) if (why and not job.runner.terminated) else None
        problems = []
        if not os.path.isdir(plan["final"]):
            safe_remove_tmp(plan["tmp"], ck)
            return False, "the copy ended without the model folder: nothing was added"
        mid = plan["id"]
        ex = plan["extras_tmp"]
        if os.path.isdir(ex):
            dest = Path(self.store_dir) / "model_imports" / mid
            try:
                dest.mkdir(parents=True, exist_ok=True)
                if (dest / "files").exists():
                    problems.append("the extra files of the archive were not saved: model_imports/%s/files exists already" % mid)
                    shutil.rmtree(ex, ignore_errors=True)
                else:
                    os.rename(ex, dest / "files")
            except OSError as e:
                problems.append(f"the extra files of the archive were not saved: {e}")
        problems += self.apply_settings(plan)
        # the copy on the internal SSD (only when chosen on the page).  The copy has its own job registry and thread: starting it only
        # stats the model folder, so this hook (which runs while the import job is still marked running) is not blocked by it.
        tail = self._start_local_copy(mid, plan["local_copy"]) if plan.get("local_copy") else ""
        dot = (lambda t: t if t.endswith(".") else t + ".") if tail else (lambda t: t)           # the copy sentence follows a finished sentence
        if problems:
            return False, dot("The model is in the models folder and listed, but: " + " | ".join(problems)) + tail
        if plan.get("kind", "groot") != "groot":
            return True, "the model was added: " + NOT_RUNNABLE_TEXT[0].lower() + NOT_RUNNABLE_TEXT[1:]
        return True, dot(("the model was added with run settings copied from " + plan["template"]["id"]) if plan.get("template") else
                         "the model was added WITHOUT run settings (its kind is not known yet): it can be listed and its server loaded, running it needs a developer") + tail

    # ---- how the training images were made 640x480 (information for the operator; nothing reads it in a run)
    def set_image_fit(self, model_id, value) -> dict:
        if not isinstance(model_id, str) or not model_id:
            raise ImportRefused("model_id must be a model id", 400)
        fit = validate_image_fit(value)
        if not any(m["id"] == model_id for m in self._models()):
            raise ImportRefused(f"unknown model {model_id!r}", 404)
        write_image_fit(self.store_dir, model_id, fit)
        self.catalog.refresh()
        return {"ok": True, "message": f"image fit of {model_id}: {fit}", "value": fit}

    # ---- settings only (a model that is already on the drive)
    def setup_runs(self, model_id, runs_like, instruction) -> dict:
        models = self._models()
        m = next((x for x in models if x["id"] == model_id), None) if isinstance(model_id, str) else None
        if m is None:
            raise ImportRefused(f"unknown model {model_id!r}", 404)
        if m.get("backend") != "groot":
            raise ImportRefused("run settings can only be made for a GR00T model", 409)
        if any(p.get("kind") == "rollout_config" for p in m.get("inference_profiles") or []):
            raise ImportRefused(f"{model_id} has run settings already: they are never replaced", 409)
        if not runs_like:
            raise ImportRefused("pick the model it runs like", 400)
        _, bad = load_imported(self.store_dir)
        if bad:
            raise ImportRefused(bad[0] + " (fix or remove the file by hand, then try again)", 409)
        template, ins = self._check_runs_like(kind_signature(m), m.get("action_delta_indices"), runs_like, instruction, exclude=model_id)
        steps = m.get("steps") or []
        sp = os.path.join(steps[-1]["path"], "statistics.json") if steps else None
        try:
            with open(sp, "r", encoding="utf-8") as f:
                stats = json.load(f)
        except (OSError, ValueError, TypeError):
            raise ImportRefused("the model has no readable statistics.json: run settings cannot be made for it", 409) from None
        template = {**template, "config_file": self._template_file(template["id"], template["rollout_config"])}
        self._range_for(stats, (m.get("modality") or {}).get("action"), template)
        if f"rollout_config_{model_id}.yaml" in self._repo_config_names():
            raise ImportRefused(f"rollout_config_{model_id}.yaml already exists in tools/groot_inference", 409)
        problems = self.apply_settings({"id": model_id, "template": template, "instruction": ins, "stats": stats,
                                        "action_keys": (m.get("modality") or {}).get("action"), "arm": m.get("arm"), "set_arm": False,
                                        "archive": None, "existing_notes": m.get("notes") or ""})
        if problems:
            return {"ok": False, "message": "Not everything could be done: " + " | ".join(problems)}
        return {"ok": True, "message": f"run settings for {model_id} were made from the settings of {runs_like}"}


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "extract":
        sys.exit(extract_main(sys.argv[2:]))
    print("usage: python3 -m vla_hub.model_import extract --archive ... (started by the hub only)", file=sys.stderr)
    sys.exit(2)
