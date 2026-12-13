"""Script run: the colleague's tested terminal script (gr00t_real_infer.py), started from the Robot page.

The hub is a launcher and a terminal window for ONE existing script.  It writes no inference code and does not edit the script:
it builds the same command line a person types (see run_infer.sh of the colleague's guide), starts it in its own session on a
pty, shows its output live, writes the keys the script reads (Enter, n, q) and sends Ctrl+C (SIGINT) when asked.

What is NOT in the path: none of the replay engine's guards (lease, guard, collision check, limits, enable switch).  The script's
own checks are all there is, plus what is listed here: the file is the one that was tested (sha256), the model server is the one
of this model, one run at a time, a run that moves the arm needs the target flag ``allow_script_runs``, the confirmation flag and the
controlling page, and it is stopped (SIGINT) when that page stops answering or the hub goes away.

Process: own session (``start_new_session``), a pty for stdin / stdout / stderr (prompts without a newline are visible, output is
not block-buffered), ``PR_SET_PDEATHSIG`` = SIGINT set from a long-lived spawner thread (the signal is tied to the creating THREAD)
so the script gets Ctrl+C even when the hub is killed with SIGKILL.  Only the recorded process group is ever signalled (proc.py).
Stop = SIGINT to the group; after ``int_grace_s`` SIGTERM; after ``term_grace_s`` more SIGKILL, and the state says so in words.

Bag (``record_bag``, optional): ``ros2 bag record -o <run_dir>/bag <topics>`` is started just before the script, in its own session, with the
script's environment, output in ``<run_dir>/bag_record.log`` and the same parent-death SIGINT.  It is stopped (SIGINT, then SIGTERM, then SIGKILL,
only its own recorded group) after the script has ended, on every end path.  It is best effort: a recorder that cannot start or dies never blocks
or stops the script run; the run record says in words what happened.
"""
from __future__ import annotations

import codecs
import ctypes
import datetime as dt
import fcntl
import hashlib
import json
import logging
import math
import os
import pty
import re
import select
import shlex
import shutil
import signal
import struct
import subprocess
import termios
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from .. import bag_info as BI
from . import policy_source as PS
from . import name_detect as ND
from . import targets as T
from .proc import GroupProcess

LOG = logging.getLogger("vla_hub")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "script_runs.yaml"
KEYS = {"enter": "\n", "n": "n\n", "q": "q\n"}
KEY_TEXT = {"enter": "Enter", "n": "n (next flap)", "q": "q (stop after this step)"}
FLAP_NAMES = ("LidFront", "LidBack", "LidRight", "LidLeft")
SPEEDS = (0.25, 0.5, 1.0)
NAME_KEYS = ("joint_states_topic", "arm_prefix", "head_topic", "wrist_topic", "controller")
SNAP_FILES = ("head.png", "wrist_right.png")
REF_FILES = ("train_head_start.jpg", "train_wrist_right_start.jpg")
GUIDE_FILE = "Guide_EN.html"
OUT_CAP_CHARS = 8_000_000                      # the whole output is kept in memory up to this; console.log always has everything
HEARTBEAT_SILENCE_S = 5.0
INT_GRACE_S = 5.0
TERM_GRACE_S = 3.0
PROMPT_IDLE_S = 0.3                            # an unterminated last line that did not change for this long is a prompt waiting for a key
RUN_ID_RE = re.compile(r"^\d{8}_\d{6}(_\d+)?$")
_TOPIC_RE = re.compile(r"^/[A-Za-z0-9_/]+$")
_PREFIX_RE = re.compile(r"^(?:[a-z][a-z0-9_]*_)?$")      # the empty prefix is valid: the joints are named joint1..joint6 (single-arm launch)
_MODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,30}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
MODE_FLAGS = {"--execute", "--step", "--speed-scale", "--go-start", "--snapshot"}
MODEL_FLAGS = {"--model-type", "--instruction", "--max-steps", "--no-eef", "--goal-onehot"}
SCRIPT_FEATURES = ("goal_onehot", "start_pose")
_FILE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*\.py$")
_SCRIPT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,30}$")
MAX_STEPS_RANGE = (1, 20000)
SCRIPT_DEFAULT_MAX_STEPS = 1500                # the script's own --max-steps default (steps per flap)
STEPS_PER_S = 15.0                             # the model runs at 15 steps per second at speed 1.0
START_POSE_MOVE_S = 8                          # the script moves to the start pose in this time
# ReBeL joint limits (rad), from /robot_description of the real stack (2026-11-16).  --start-pose is moved to in 8 s with no check of the
# script's own, so every value must lie inside these.
JOINT_LIMITS = ((-3.11, 3.11), (-1.38, 2.43), (-1.38, 2.43), (-3.11, 3.11), (-1.64, 1.64), (-3.11, 3.11))
LAST_SETTINGS_FILE = "last_settings.json"      # <store>/script_runs/last_settings.json: the spec of the last STARTED run per model, the ROS values per target
LAST_SETTINGS_SCHEMA = "vla_hub.script_last_settings/v1"
END_POSE_TAIL_BYTES = 262144                  # the last "q" of a log is looked for in this much of its end
BAG_MIN_FREE_BYTES = 2 * 1024 ** 3             # a bag is refused (with the advice to untick the box) below this much free space on the store drive
BAG_INT_GRACE_S = 10.0                         # the recorder gets this long to close the bag after Ctrl+C, then SIGTERM
BAG_TERM_GRACE_S = 3.0
END_POSE_RUNS = 1                              # only the newest finished moving run of the model and target is asked
STOP_WHY = {
    "stop_button": "stopped by Stop now (Ctrl+C)",
    "software_stop": "stopped by the Software stop of the top bar",
    "heartbeat": "stopped: the controlling page stopped answering for more than {s:g} s",
    "control_moved": "stopped: another page took over control of the robot page",
    "hub_shutdown": "stopped: the hub was shut down",
}
END_TEXT_NEEDS_ESTOP = ("the script did not exit after Ctrl+C; a trajectory that was already sent may still finish: "
                        "press the E-stop if the arm moves")


class ScriptRunError(Exception):
    """A refusal or a bad request; ``status`` is the HTTP status the API answers (409 refused, 400 bad request, 404 unknown)."""

    def __init__(self, message: str, status: int = 409, **extra):
        super().__init__(message)
        self.message, self.status, self.extra = message, status, extra


# ------------------------------------------------------------------------------------------------------------------ profiles
class ProfileError(ValueError):
    """Invalid script_runs.yaml (the whole file is refused)."""


def _str_list(v, where, allowed_flags=None, what="args"):
    if not (isinstance(v, list) and v and all(isinstance(x, str) and x != "" for x in v)):
        raise ProfileError(f"{where}.{what} must be a non-empty list of non-empty strings")
    if allowed_flags is not None:
        for x in v:
            if x.startswith("--") and x not in allowed_flags:
                raise ProfileError(f"{where}.{what}: flag {x} is not allowed (allowed: {sorted(allowed_flags)})")
    return tuple(v)


class Profiles:
    def __init__(self, python, scripts, default_script, modes, models):
        self.python, self.scripts, self.default_script = python, scripts, default_script
        self.modes, self.models = modes, models              # name -> {"label","args","moves"} ; model id -> {"args","flaps","guide_dir","script"}

    def script_of(self, model_id) -> dict:
        """The script version of a model: {"name","label","path","sha256","files","features","note"}."""
        mp = self.models[model_id]
        return self.scripts[mp["script"]]

    @staticmethod
    def file_path(script: dict, fname: str) -> str:
        return os.path.join(os.path.dirname(script["path"]), fname)


def _parse_script(name, sc) -> dict:
    where = f"scripts.{name}"
    if not (isinstance(name, str) and _SCRIPT_NAME_RE.match(name)):
        raise ProfileError(f"{where}: bad script name")
    if not isinstance(sc, dict) or set(sc) - {"label", "path", "sha256", "files", "features", "note"} or not {"label", "path", "sha256"} <= set(sc):
        raise ProfileError(f"{where} must be a mapping with label, path, sha256 (optional files, features, note)")
    if not (isinstance(sc["label"], str) and sc["label"].strip()):
        raise ProfileError(f"{where}.label must be a text")
    if not (isinstance(sc["path"], str) and os.path.isabs(os.path.expanduser(sc["path"]))):
        raise ProfileError(f"{where}.path must be an absolute path")
    if not (isinstance(sc["sha256"], str) and _SHA_RE.match(sc["sha256"])):
        raise ProfileError(f"{where}.sha256 must be 64 lowercase hex digits")
    files = sc.get("files", {})
    if files is None:
        files = {}
    if not isinstance(files, dict):
        raise ProfileError(f"{where}.files must be a mapping file name -> sha256")
    for fn, sha in files.items():
        if not (isinstance(fn, str) and _FILE_NAME_RE.match(fn)):
            raise ProfileError(f"{where}.files: {fn!r} must be a plain Python file name (no path)")
        if not (isinstance(sha, str) and _SHA_RE.match(sha)):
            raise ProfileError(f"{where}.files.{fn} must be 64 lowercase hex digits")
        if fn == os.path.basename(os.path.expanduser(sc["path"])):
            raise ProfileError(f"{where}.files: {fn} is the script itself (its hash is script sha256)")
    feats = sc.get("features", [])
    if feats is None:
        feats = []
    if not (isinstance(feats, list) and all(isinstance(f, str) and f in SCRIPT_FEATURES for f in feats) and len(set(feats)) == len(feats)):
        raise ProfileError(f"{where}.features must be a list of different names from {list(SCRIPT_FEATURES)}")
    note = sc.get("note")
    if note is not None and not (isinstance(note, str) and note.strip()):
        raise ProfileError(f"{where}.note must be a text")
    return {"name": name, "label": sc["label"].strip(), "path": os.path.expanduser(sc["path"]), "sha256": sc["sha256"],
            "files": dict(files), "features": tuple(feats), "note": note}


def _parse_model(mid, m, scripts, default_script) -> dict:
    where = f"models.{mid}"
    if not (isinstance(mid, str) and mid):
        raise ProfileError(f"{where}: bad model id")
    if not isinstance(m, dict) or set(m) - {"args", "flaps", "guide_dir", "script"} or "args" not in m:
        raise ProfileError(f"{where} must be a mapping with args (optional flaps, guide_dir, script)")
    args = _str_list(m["args"], where, MODEL_FLAGS)
    mt = args[args.index("--model-type") + 1] if "--model-type" in args and args.index("--model-type") + 1 < len(args) else None
    if mt not in ("segmented", "clean"):
        raise ProfileError(f"{where}.args needs --model-type segmented|clean")
    if args.count("--max-steps") > 1:
        raise ProfileError(f"{where}.args: --max-steps twice")
    if "--max-steps" in args:
        i = args.index("--max-steps")
        if not (i + 1 < len(args) and args[i + 1].isdigit() and MAX_STEPS_RANGE[0] <= int(args[i + 1]) <= MAX_STEPS_RANGE[1]):
            raise ProfileError(f"{where}.args: --max-steps needs a whole number {MAX_STEPS_RANGE[0]}..{MAX_STEPS_RANGE[1]}")
    if "{run_dir}" in "".join(args):
        raise ProfileError(f"{where}.args: {{run_dir}} is for the modes only")
    flaps = m.get("flaps", False)
    if not isinstance(flaps, bool):
        raise ProfileError(f"{where}.flaps must be true or false")
    sname = m.get("script", default_script)
    if not (isinstance(sname, str) and sname in scripts):
        raise ProfileError(f"{where}.script {sname!r} is not one of the scripts {sorted(scripts)}")
    if "--goal-onehot" in args:
        if "goal_onehot" not in scripts[sname]["features"]:
            raise ProfileError(f"{where}.args: --goal-onehot needs a script with the goal_onehot feature (script {sname} has none)")
        if not flaps:
            raise ProfileError(f"{where}.args: --goal-onehot needs flaps: true (the flap is the goal)")
        if mt != "segmented":
            raise ProfileError(f"{where}.args: --goal-onehot needs --model-type segmented")
        if "--instruction" in args:
            raise ProfileError(f"{where}.args: --goal-onehot and --instruction exclude each other (the script refuses that combination)")
    gd = m.get("guide_dir")
    if gd is not None and not (isinstance(gd, str) and os.path.isabs(os.path.expanduser(gd))):
        raise ProfileError(f"{where}.guide_dir must be an absolute path")
    return {"args": args, "flaps": flaps, "guide_dir": os.path.expanduser(gd) if gd else None, "script": sname}


def parse_profiles(data, extra_models=None) -> Profiles:
    if not isinstance(data, dict):
        raise ProfileError("the script runs file must be a mapping")
    extra = set(data) - {"python", "default_script", "scripts", "modes", "models"}
    if extra:
        raise ProfileError(f"unknown top-level key(s) {sorted(extra)}")
    py = data.get("python")
    if not (isinstance(py, str) and py):
        raise ProfileError("python must be a path")
    sd = data.get("scripts")
    if not (isinstance(sd, dict) and sd):
        raise ProfileError("scripts must be a non-empty mapping")
    scripts = {name: _parse_script(name, sc) for name, sc in sd.items()}
    default_script = data.get("default_script")
    if not (isinstance(default_script, str) and default_script in scripts):
        raise ProfileError(f"default_script must be one of the scripts {sorted(scripts)}")
    modes_d, models_d = data.get("modes"), data.get("models")
    if not (isinstance(modes_d, dict) and modes_d):
        raise ProfileError("modes must be a non-empty mapping")
    if not (isinstance(models_d, dict) and models_d):
        raise ProfileError("models must be a non-empty mapping")
    modes = {}
    for name, m in modes_d.items():
        where = f"modes.{name}"
        if not (isinstance(name, str) and _MODE_RE.match(name)):
            raise ProfileError(f"{where}: bad mode name")
        if not isinstance(m, dict) or set(m) - {"label", "args", "moves"} or set(m) != {"label", "args", "moves"}:
            raise ProfileError(f"{where} must be a mapping with exactly label, args, moves")
        if not (isinstance(m["label"], str) and m["label"].strip()):
            raise ProfileError(f"{where}.label must be a text")
        if not isinstance(m["moves"], bool):
            raise ProfileError(f"{where}.moves must be true or false")
        args = _str_list(m["args"], where, MODE_FLAGS)
        if ("--execute" in args) != m["moves"]:
            raise ProfileError(f"{where}: moves must be true exactly when --execute is among the args (a mode that moves the arm is never labelled as not moving)")
        modes[name] = {"label": m["label"], "args": args, "moves": m["moves"]}
    models = {}
    for mid, m in models_d.items():
        models[mid] = _parse_model(mid, m, scripts, default_script)
    # models added from the page (Add a model): the SAME validation; the YAML file wins on a clash; an invalid one (also one that names a
    # script that no longer exists) is left out (that model has no script-run card) and never makes the whole file invalid
    for mid, m in (extra_models or {}).items():
        if mid in models:
            continue
        try:
            models[mid] = _parse_model(mid, m, scripts, default_script)
        except ProfileError as e:
            LOG.warning("script-run profile of the imported model %s ignored: %s", mid, e)
    return Profiles(os.path.expanduser(py), scripts, default_script, modes, models)


def load_profiles(path=DEFAULT_CONFIG, extra_models=None) -> Profiles:
    """``extra_models``: {model id: {"args": [...], "flaps": bool, "script": name (optional)}} of the models added from the page (imported_models.yaml)."""
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as e:
        raise ProfileError(f"cannot read {path}: {e}") from e
    return parse_profiles(data, extra_models)


# ------------------------------------------------------------------------------------------------------------------ helpers
def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pose_value(v) -> str:
    """A joint angle for ``--start-pose=``: at most 6 decimals, no exponent, no negative zero."""
    t = f"{float(v):.6f}".rstrip("0").rstrip(".")
    return "0" if t in ("", "-0") else t


def detect_stacks(proc_root: str = "/proc", uid: int | None = None) -> list:
    """The ``ros2_control_node`` processes of this user and their ROS_DOMAIN_ID / ROS_LOCALHOST_ONLY (read-only /proc scan, own
    user only): a hint for the operator, never used for a decision."""
    uid = os.getuid() if uid is None else uid
    out = []
    try:
        names = os.listdir(proc_root)
    except OSError:
        return out
    for n in names:
        if not n.isdigit():
            continue
        d = os.path.join(proc_root, n)
        try:
            if os.stat(d).st_uid != uid:
                continue
            with open(os.path.join(d, "cmdline"), "rb") as f:
                argv0 = f.read().split(b"\0", 1)[0].decode("utf-8", "replace")
            if os.path.basename(argv0) != "ros2_control_node":
                continue
            with open(os.path.join(d, "environ"), "rb") as f:
                env = dict(kv.split(b"=", 1) for kv in f.read().split(b"\0") if b"=" in kv)
        except (OSError, ValueError):
            continue
        out.append({"pid": int(n), "ros_domain_id": env.get(b"ROS_DOMAIN_ID", b"").decode("utf-8", "replace") or None,
                    "ros_localhost_only": env.get(b"ROS_LOCALHOST_ONLY", b"").decode("utf-8", "replace") or None})
    return sorted(out, key=lambda e: e["pid"])


def stack_env(st: dict) -> tuple:
    """(ROS_DOMAIN_ID, ROS_LOCALHOST_ONLY) of a detected stack as the numbers ROS uses: an unset domain is 0, only a localhost value of 1 is on."""
    d = st.get("ros_domain_id")
    try:
        dom = int(d) if d not in (None, "") else 0
    except (TypeError, ValueError):
        dom = -1
    return dom, 1 if str(st.get("ros_localhost_only")) == "1" else 0


_LIBC = ctypes.CDLL(None, use_errno=True)
_SPAWN_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="script-spawn")      # ONE long-lived thread creates every child (PDEATHSIG is tied to the creating thread)


def _child_setup(parent_pid: int):
    def pre():
        for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):   # a hub that ignores a signal (nohup, systemd, its own shutdown path) must not pass that on:
            signal.signal(sg, signal.SIG_DFL)                        # the script gets what a terminal gives it, so Ctrl+C / SIGTERM work
        _LIBC.prctl(1, int(signal.SIGINT), 0, 0, 0)                  # PR_SET_PDEATHSIG: the script gets Ctrl+C when its supervisor dies
        if os.getppid() != parent_pid:                               # the parent died between fork and prctl
            os.kill(os.getpid(), signal.SIGINT)
    return pre


class PtyProcess(GroupProcess):
    """GroupProcess whose stdin / stdout / stderr are one pty (the script thinks it runs in a terminal).  The group signalling, the
    unreaped-leader rule and the exit observation of proc.py are reused as they are."""

    def __init__(self, argv, env: dict, cwd=None, on_chunk=None, on_end=None):
        super().__init__(argv, env, cwd=cwd, log_path=None, on_line=None, stdin=False)
        self.on_chunk, self.on_end = on_chunk, on_end
        self.master = None
        self._wlock = threading.Lock()

    def start(self) -> int:
        master, slave = pty.openpty()
        try:
            fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 220, 0, 0))
            pre = _child_setup(os.getpid())
            self.proc = _SPAWN_POOL.submit(lambda: subprocess.Popen(
                self.argv, env=self.env, cwd=self.cwd, stdin=slave, stdout=slave, stderr=slave, close_fds=True,
                start_new_session=True, preexec_fn=pre)).result()
        except BaseException:
            os.close(master)
            raise
        finally:
            os.close(slave)
        self.master = master
        self.pgid = self.proc.pid
        self.started_at = time.monotonic()
        self._reader = threading.Thread(target=self._pump_pty, name=f"pty-{self.proc.pid}", daemon=True)
        self._reader.start()
        return self.proc.pid

    def _pump_pty(self):
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            while True:
                try:
                    data = os.read(self.master, 4096)
                except OSError:                                      # EIO: every slave end is closed (the script and its children are gone)
                    break
                if not data:
                    break
                text = dec.decode(data).replace("\r", "")
                if text and self.on_chunk:
                    try:
                        self.on_chunk(text)
                    except Exception:                                # noqa: BLE001 - a callback bug must not stop the pump
                        pass
        finally:
            tail = dec.decode(b"", final=True)
            if tail and self.on_chunk:
                try:
                    self.on_chunk(tail)
                except Exception:                                    # noqa: BLE001
                    pass
            self._observe_exit(block=True)
            self._exited.set()
            if self.on_end:
                try:
                    self.on_end()
                except Exception:                                    # noqa: BLE001
                    pass

    def write_key(self, text: str, timeout: float = 0.5) -> bool:
        """Write to the script's stdin without ever blocking for long; False when it can not be written (script gone / not reading)."""
        if self.master is None or not self.alive():
            return False
        data = text.encode()
        with self._wlock:
            end = time.monotonic() + timeout
            while data:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                try:
                    _, w, _ = select.select([], [self.master], [], left)
                    if not w:
                        return False
                    n = os.write(self.master, data)
                except OSError:
                    return False
                data = data[n:]
        return True

    def close_master(self):
        m, self.master = self.master, None
        if m is not None:
            try:
                os.close(m)
            except OSError:
                pass


class BagProcess(GroupProcess):
    """``ros2 bag record``: own session / process group, output straight into a log file, the same parent-death SIGINT as the script (so a bag
    is closed cleanly even when the hub is killed).  Group signalling and exit observation are those of proc.py."""

    def start(self) -> int:
        logf = open(self.log_path, "ab")
        try:
            pre = _child_setup(os.getpid())
            self.proc = _SPAWN_POOL.submit(lambda: subprocess.Popen(
                self.argv, env=self.env, cwd=self.cwd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, close_fds=True,
                start_new_session=True, preexec_fn=pre)).result()
        finally:
            logf.close()
        self.pgid = self.proc.pid
        self.started_at = time.monotonic()
        return self.proc.pid


# ------------------------------------------------------------------------------------------------------------------ the runner

def _foreign_runs(f: dict) -> str:
    ck = (f.get("identity") or {}).get("checkpoint")
    if f.get("model"):
        return f"model {f['model']}" + (f" (checkpoint-{f['step']})" if f.get("step") is not None else "")
    return f"an unknown checkpoint {ck}" if ck else "a model that could not be determined"


def _foreign_short(f: dict) -> str:
    """What a server started outside the hub runs, short: ``model/checkpoint-N`` or the last two parts of its checkpoint path."""
    ck = (f.get("identity") or {}).get("checkpoint")
    if f.get("model"):
        return f["model"] + (f"/checkpoint-{f['step']}" if f.get("step") is not None else "")
    return "/".join(str(ck).rstrip("/").split("/")[-2:]) if ck else "unknown checkpoint"


def _foreign_detail(f: dict, mid: str) -> str:
    ck = (f.get("identity") or {}).get("checkpoint")
    return (f"The inference server started outside the hub runs {_foreign_runs(f)} (checkpoint path: {ck or 'unknown'}), not {mid!r}. "
            f"Use Switch to this model above, or stop it in a terminal: {f.get('stop_command')}")


class ScriptRunner:
    """One script run at a time.  ``targets``: name -> Target; ``models``: callable -> catalog model list; ``server_status``: callable ->
    the model server's status dict; ``others_active``: callable -> text when a hub robot job runs (else None); ``control_probe``:
    callable -> {"generation": int, "silent_s": float|None} (the controlling page's heartbeat)."""

    def __init__(self, profiles: Profiles | None, store_dir, targets: dict, models, server_status, others_active=lambda: None,
                 control_probe=lambda: {"generation": 0, "silent_s": 0.0}, *, base_env: dict | None = None, problem: str | None = None,
                 heartbeat_silence_s: float = HEARTBEAT_SILENCE_S, int_grace_s: float = INT_GRACE_S, term_grace_s: float = TERM_GRACE_S,
                 monitor_s: float = 0.2, proc_root: str = "/proc", profiles_loader=None, bag_int_grace_s: float = BAG_INT_GRACE_S,
                 bag_term_grace_s: float = BAG_TERM_GRACE_S, detector=None):
        self.detector = detector if detector is not None else ND.NameDetector(base_env=self._env_base)
        self.profiles_loader = profiles_loader               # () -> Profiles (raises ProfileError): read fresh for every preview / start (models added from the page)
        self.profiles, self.targets, self.models_fn, self.server_status = profiles, dict(targets or {}), models, server_status
        self.others_active, self.control_probe = others_active, control_probe
        self.problem = problem if profiles is None else None
        self.base_dir = Path(store_dir).expanduser() / "script_runs"
        self.base_env = base_env
        self.heartbeat_silence_s, self.int_grace_s, self.term_grace_s, self.monitor_s = heartbeat_silence_s, int_grace_s, term_grace_s, monitor_s
        self.proc_root = proc_root
        self.bag_int_grace_s, self.bag_term_grace_s = bag_int_grace_s, bag_term_grace_s
        self._bag_lock = threading.Lock()
        self._last_lock = threading.Lock()                    # last_settings.json: read-modify-write
        self._last_bad = None                                 # (mtime_ns, size) of a corrupt last_settings.json already logged
        self._catalog_ids = {}                                # run id -> its id on the Runs page (a finished run's log does not change)
        self._lock = threading.RLock()
        self._buf_lock = threading.Lock()
        self._sha_cache = {}
        self._stack_cache = (0.0, [])
        self._closed = False
        self._reset_run()
        self._monitor_thread = None

    def reload_profiles(self) -> None:
        """Re-read the profiles (script_runs.yaml + the models added from the page) so that an imported model works without a restart.
        Not while a run is active (the running run keeps what it started with); an invalid file fails closed with ``problem`` set."""
        if self.profiles_loader is None or self.active():
            return
        try:
            self.profiles, self.problem = self.profiles_loader(), None
        except ProfileError as e:
            self.profiles, self.problem = None, str(e)
        except Exception as e:  # noqa: BLE001
            self.profiles, self.problem = None, f"the script-run profiles cannot be read: {type(e).__name__}: {e}"

    # ------------------------------------------------------------------ state
    def _reset_run(self):
        self.state = "idle"                    # idle | running | stopping | finished
        self.run = None                        # dict: the record of the current / last run
        self.proc = None
        self._pieces, self._len, self._base = [], 0, 0
        self._last_out_t = 0.0
        self._stop_t = None
        self._term_sent = self._kill_sent = False
        self._bag_proc, self._bag_stopped, self._bag_early = None, False, None
        self._end_event = threading.Event()

    def active(self) -> bool:
        with self._lock:
            return self.state in ("running", "stopping")

    def active_info(self) -> dict | None:
        with self._lock:
            if self.state not in ("running", "stopping"):
                return None
            return {"target": self.run["target"], "mode": self.run["mode"], "moves": self.run["moves"], "model": self.run["model_id"],
                    "real": bool(self.run.get("real")), "run_id": self.run.get("run_id")}

    # ------------------------------------------------------------------ preview
    def _env_base(self) -> dict:
        return dict(os.environ if self.base_env is None else self.base_env)

    def _file_sha(self, path: str):
        st = os.stat(path)
        key = (path, st.st_size, st.st_mtime_ns, st.st_ino)
        hit = self._sha_cache.get(path)
        if hit and hit[0] == key:
            return hit[1]
        d = sha256_of(path)
        self._sha_cache[path] = (key, d)
        return d

    def _stacks(self) -> list:
        now = time.monotonic()
        if now - self._stack_cache[0] > 2.0:
            self._stack_cache = (now, detect_stacks(self.proc_root))
        return self._stack_cache[1]

    def _target(self, name) -> T.Target:
        if not isinstance(name, str) or not name:
            raise ScriptRunError("target must be a target name", 400)
        if name not in self.targets:
            raise ScriptRunError(f"unknown target {name!r} (have {sorted(self.targets)})", 404)
        return self.targets[name]

    def target_infos(self) -> list:
        return [{"name": t.name, "kind": t.kind, "allow_script_runs": t.allow_script_runs, "ros_domain_id": t.ros_domain_id,
                 "ros_localhost_only": t.ros_localhost_only} for t in self.targets.values()]

    def _model_entry(self, model_id):
        for m in self.models_fn() or []:
            if m.get("id") == model_id:
                return m
        return None

    def _foreign_match(self, st: dict, mid: str, model: dict):
        """A GR00T / TurboVLA server started OUTSIDE the hub (state ``foreign``): (its foreign entry, None) when its checkpoint is verified
        to be this model's and it answers; else (None, the sentence that says why, naming the model that is really loaded)."""
        entries = [f for f in (st.get("foreign") or []) if isinstance(f, dict)]
        fe = next((f for f in entries if f.get("backend") == model.get("backend")), None)
        if fe is None:
            return None, "no inference server is ready for this model (state: foreign): the server running is of another kind; load this model first"
        mine = {os.path.realpath(x.get("path")) for x in (model.get("steps") or []) if x.get("path")}
        ck = (fe.get("identity") or {}).get("checkpoint")
        if fe.get("model") != mid or not ck or os.path.realpath(ck) not in mine:
            return None, f"The inference server runs another model ({_foreign_short(fe)}): use Switch to this model above."
        if not fe.get("answers"):
            return None, f"the inference server started outside the hub runs this model's checkpoint but does not answer yet (port {fe.get('port')}): wait, or check it in a terminal"
        return fe, None

    def resolve(self, spec: dict, for_start: bool = False) -> dict:
        """Page spec -> {argv, env, cwd, checks, problems, ...}.  Raises ScriptRunError for a malformed spec / unknown model / no profile;
        a plan that can not be started carries ``problems`` (blocking sentences) instead."""
        self.reload_profiles()
        if self.profiles is None:
            raise ScriptRunError("script runs are not available: " + (self.problem or "no profile file"), 409)
        P = self.profiles
        if not isinstance(spec, dict):
            raise ScriptRunError("spec must be an object", 400)
        extra = sorted(set(spec) - {"model_id", "target", "mode", "flaps", "speed", "names", "ros", "go_start", "max_steps", "start_pose", "record_bag"})
        if extra:
            raise ScriptRunError(f"unexpected spec field(s): {', '.join(map(str, extra))}", 400)
        mid = spec.get("model_id")
        if not isinstance(mid, str) or not mid:
            raise ScriptRunError("model_id must be a model id", 400)
        mp = P.models.get(mid)
        if mp is None:
            raise ScriptRunError(f"model {mid!r} has no script-run profile (config/script_runs.yaml)", 404, no_profile=True)
        tg = self._target(spec.get("target"))
        mname = spec.get("mode")
        if not isinstance(mname, str) or mname not in P.modes:
            raise ScriptRunError(f"mode must be one of {sorted(P.modes)}", 400)
        mode = P.modes[mname]
        checks, problems = [], []

        def chk(cid, ok, text, blocking=True, detail=None):
            checks.append({"id": cid, "ok": bool(ok), "text": text, "blocking": blocking, **({"detail": detail} if detail else {})})
            if blocking and not ok:
                problems.append(text)

        # model, arm, rollout config (cameras)
        model = self._model_entry(mid)
        if model is None:
            raise ScriptRunError(f"unknown model {mid!r} (not in the catalog)", 404)
        side = model.get("arm")
        arm = f"arm_{side}" if side in ("left", "right") else None
        if arm is None or arm not in tg.arms:
            raise ScriptRunError(f"model {mid}: its arm is {side!r}; target {tg.name} has {sorted(tg.arms)}", 409)
        a = tg.arms[arm]
        cams = {}
        rc = next((p for p in model.get("inference_profiles") or [] if p.get("kind") == "rollout_config" and p.get("file")), None)
        if rc is not None:
            try:
                cams = PS.rollout_cameras(rc["file"])["cameras"]
            except Exception as e:                                        # noqa: BLE001
                chk("cameras", False, f"cannot read the cameras of the model's rollout config {rc.get('name')}: {type(e).__name__}: {str(e)[:120]}")
        wslot = "wrist_right" if "wrist_right" in cams else next((k for k in cams if k.startswith("wrist")), None)
        head_topic = (cams.get("head") or {}).get("topic")
        wrist_topic = (cams.get(wslot) or {}).get("topic") if wslot else None
        if not (head_topic and wrist_topic):
            chk("cameras", False, f"model {mid} has no linked rollout config with a head and a wrist camera topic: the camera names cannot be filled in")
        defaults = {"joint_states_topic": a.state_topic, "arm_prefix": a.joint_names[0][:-len("joint1")], "head_topic": head_topic or "",
                    "wrist_topic": wrist_topic or "", "controller": a.action}
        # names (editable on a real target, fixed on the mock target)
        names = dict(defaults)
        given = spec.get("names")
        if given is not None:
            if not isinstance(given, dict) or set(given) - set(NAME_KEYS):
                raise ScriptRunError(f"names must be an object with keys from {list(NAME_KEYS)}", 400)
            if tg.is_mock and any(given.get(k) not in (None, defaults[k]) for k in given):
                raise ScriptRunError("the names are fixed on the mock target", 400)
            for k, v in given.items():
                if v is None:
                    continue
                if not isinstance(v, str):
                    raise ScriptRunError(f"names.{k} must be a text", 400)
                if k == "arm_prefix":
                    ok = bool(_PREFIX_RE.fullmatch(v))
                elif k == "controller":
                    ok = bool(_TOPIC_RE.match(v)) and v.endswith("/follow_joint_trajectory")
                else:
                    ok = bool(_TOPIC_RE.match(v))
                if not ok:
                    raise ScriptRunError(f"names.{k}: {v!r} is not a valid {'prefix such as arm_right_ (or empty: no prefix)' if k == 'arm_prefix' else 'name'}", 400)
                names[k] = v
        # ROS environment
        dom, loc = tg.ros_domain_id, tg.ros_localhost_only
        ros = spec.get("ros")
        if ros is not None:
            if tg.is_mock:
                raise ScriptRunError("the ROS domain is fixed on the mock target", 400)
            if not isinstance(ros, dict) or set(ros) - {"domain_id", "localhost_only"}:
                raise ScriptRunError("ros must be an object with domain_id and localhost_only", 400)
            if ros.get("domain_id") is not None:
                d = ros["domain_id"]
                if isinstance(d, bool) or not isinstance(d, int) or not 0 <= d <= 232:
                    raise ScriptRunError("ros.domain_id must be a whole number 0..232", 400)
                dom = d
            if ros.get("localhost_only") is not None:
                lo = ros["localhost_only"]
                if isinstance(lo, bool) or lo not in (0, 1):
                    raise ScriptRunError("ros.localhost_only must be 0 or 1", 400)
                loc = lo
        if tg.is_mock and dom == T.REAL_DOMAIN:
            raise ScriptRunError("a mock target never uses the real robot's domain", 400)
        # flaps / speed
        flaps = spec.get("flaps")
        if flaps is not None:
            if not mp["flaps"]:
                raise ScriptRunError("this model has no flap choice", 400)
            if not (isinstance(flaps, list) and flaps and all(isinstance(f, str) and f in FLAP_NAMES for f in flaps) and len(set(flaps)) == len(flaps)):
                raise ScriptRunError(f"flaps must be a non-empty list of different names from {list(FLAP_NAMES)}", 400)
        elif mp["flaps"]:
            flaps = ["LidFront"]
        speed = spec.get("speed")
        if speed is not None:
            if isinstance(speed, bool) or not isinstance(speed, (int, float)) or float(speed) not in SPEEDS:
                raise ScriptRunError(f"speed must be one of {list(SPEEDS)}", 400)
            if "--speed-scale" not in mode["args"]:
                raise ScriptRunError(f"mode {mname} has no --speed-scale: a speed can not be chosen for it", 400)
        script = P.script_of(mid)
        has_go_start = "--go-start" in mode["args"]
        go_start = spec.get("go_start")
        if go_start is not None:
            if not isinstance(go_start, bool):
                raise ScriptRunError("go_start must be true or false", 400)
            if not has_go_start:
                raise ScriptRunError(f"mode {mname} has no --go-start: the start pose option does not apply to it", 400)
        go_start_on = has_go_start and go_start is not False
        max_steps = spec.get("max_steps")
        if max_steps is not None:
            if isinstance(max_steps, bool) or not isinstance(max_steps, int) or not MAX_STEPS_RANGE[0] <= max_steps <= MAX_STEPS_RANGE[1]:
                raise ScriptRunError(f"max_steps must be a whole number {MAX_STEPS_RANGE[0]}..{MAX_STEPS_RANGE[1]}", 400)
        start_pose = spec.get("start_pose")
        if start_pose is not None:
            if "start_pose" not in script["features"]:
                raise ScriptRunError(f"the script version {script['name']} of this model has no --start-pose", 400)
            if not has_go_start:
                raise ScriptRunError(f"mode {mname} has no --go-start: a start pose can not be used", 400)
            if not go_start_on:
                raise ScriptRunError("a start pose needs go_start: with go_start off the arm does not move to a start pose", 400)
            if not (isinstance(start_pose, list) and len(start_pose) == 6):
                raise ScriptRunError("start_pose must be a list of 6 joint angles (rad)", 400)
            for i, v in enumerate(start_pose):
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ScriptRunError(f"start_pose: joint {i + 1} must be a finite number (rad)", 400)
                lo, hi = JOINT_LIMITS[i]
                if not lo <= float(v) <= hi:
                    raise ScriptRunError(f"start_pose: joint {i + 1} = {float(v):g} rad is outside its limits [{lo}, {hi}]", 400)
            start_pose = [_pose_value(v) for v in start_pose]
        record_bag = spec.get("record_bag")
        if record_bag is not None and not isinstance(record_bag, bool):
            raise ScriptRunError("record_bag must be true or false", 400)
        # the model server
        st = self.server_status() or {}
        ident = st.get("identity") or {}
        port = st.get("port")
        server_outside = False
        fe = None
        if st.get("state") == "foreign":
            fe, why = self._foreign_match(st, mid, model)
            if fe is not None:
                port = fe.get("port")
                server_outside = True
                step_txt = f" (checkpoint-{fe['step']})" if fe.get("step") is not None else ""
                if not isinstance(port, int) or isinstance(port, bool):
                    chk("server", False, "the inference server started outside the hub reports no port")
                else:
                    chk("server", True, f"the inference server of {mid}{step_txt} on port {port} was started outside the hub; its checkpoint is verified to be this model's and it answers")
            else:
                fx = next((f for f in (st.get("foreign") or []) if isinstance(f, dict) and f.get("backend") == model.get("backend")), None)
                chk("server", False, why, detail=_foreign_detail(fx, mid) if fx is not None and why.startswith("The inference server runs another model") else None)
        elif st.get("state") != "ready":
            chk("server", False, f"no inference server is ready for this model (state: {st.get('state')}): load the model first")
        elif st.get("model") != mid:
            chk("server", False, f"the loaded server is for model {st.get('model')!r} (checkpoint {ident.get('checkpoint') or st.get('checkpoint') or 'unknown'}), "
                                 f"not {mid!r}: unload it and load this model")
        elif not isinstance(port, int) or isinstance(port, bool):
            chk("server", False, "the loaded server reports no port")
        else:
            chk("server", True, f"the inference server of {mid} is ready on port {port}" + (" (stub policy)" if st.get("stub") else ""))
        # the script (the file that was tested) and every file it imports from its own folder
        script_ok = True
        sha_to_check = [("the script", script["path"], script["sha256"])] + [
            (f, Profiles.file_path(script, f), sha) for f, sha in script["files"].items()]
        for label, path, want in sha_to_check:
            try:
                got = self._file_sha(path)
            except OSError:
                script_ok = False
                chk("script", False, f"{label} {path} is not readable (is the drive mounted?)" if label == "the script"
                    else f"{label} next to the script is not readable: {path}")
                break
            if got != want:
                script_ok = False
                chk("script", False, (f"the script {path} has sha256 {got[:12]}..., not the tested {want[:12]}...: refusing to run another file" if label == "the script"
                                      else f"{label} next to the script has sha256 {got[:12]}..., not the tested {want[:12]}...: refusing to run it"))
                break
        if script_ok:
            hashes = [f"script {script['sha256'][:12]}..."] + [f"{f} {sha[:12]}..." for f, sha in script["files"].items()]
            who = "the script and " + ", ".join(script["files"]) + " are the tested files" if script["files"] else "the script is the tested file"
            chk("script", True, f"{who} (script version {script['label']}; sha256 " + ", ".join(hashes) + ")")
        if script["note"]:
            chk("script_note", False, f"script version note: {script['note']}", blocking=False)         # a limitation: never "ok" (shown as a note, does not block)
        py_ok = os.path.isfile(P.python) and os.access(P.python, os.X_OK)
        chk("python", py_ok, f"python of the client environment: {P.python}" if py_ok else f"python of the client environment not found: {P.python}")
        env0 = self._env_base()
        chk("ros_env", bool(env0.get("AMENT_PREFIX_PATH")), "the hub's environment has ROS sourced" if env0.get("AMENT_PREFIX_PATH")
            else "ROS is not sourced in the hub's environment (AMENT_PREFIX_PATH is empty): start the hub with run_vla_hub.sh")
        # one at a time, and not together with a hub robot job
        with self._lock:
            busy = self.state in ("running", "stopping")
        chk("one_run", not busy, "no other script run is active" if not busy else "another script run is active: stop it first")
        other = self.others_active()
        chk("no_job", other is None, "no hub robot job (replay, model run) is active" if other is None else other)
        # the target
        if mode["moves"]:
            chk("target_flag", tg.allow_script_runs, f"target {tg.name} allows script runs that move the arm" if tg.allow_script_runs
                else f"target {tg.name} does not allow script runs that move the arm (allow_script_runs is false in config/targets.yaml); the Test mode is allowed")
        chk("ros_domain", True, f"ROS_DOMAIN_ID={dom} ROS_LOCALHOST_ONLY={loc} (target {tg.name})", blocking=False)
        if not tg.is_mock:                                          # a hint, never a block: the stack may run elsewhere
            stacks = self._stacks()
            if not stacks:
                chk("ros_stack", True, "no ros2_control stack was detected on this computer (the stack may run on another computer): the ROS values above could not be compared with a running stack", blocking=False)
            else:
                hit = next((x for x in stacks if stack_env(x) == (dom, loc)), None)
                if hit is not None:
                    chk("ros_stack", True, f"a ros2_control stack with ROS_DOMAIN_ID={dom} ROS_LOCALHOST_ONLY={loc} runs on this computer (pid {hit['pid']})", blocking=False)
                else:
                    found = ", ".join(f"{x[0]} / {x[1]}" for x in dict.fromkeys(stack_env(y) for y in stacks))
                    chk("ros_stack", False, f"no ros2_control stack found on this computer with ROS_DOMAIN_ID={dom} / ROS_LOCALHOST_ONLY={loc} (found: {found}): "
                                            "with other values the script sees no joint states", blocking=False)
        if not tg.is_mock:                                          # advice only: uses a look that is already cached, never starts one, never blocks
            ps = getattr(self.detector, "peek_state", None)
            kind, g = ps(dom, loc) if ps else (("ok", self.detector.peek(dom, loc)) if self.detector.peek(dom, loc) is not None else ("none", None))
            if kind == "ok":
                bad = ND.check_names(g, names)
                at = str(g.get("checked_iso", ""))[11:19]
                if bad:
                    chk("names_on_robot", False, f"not on the robot (domain {dom}, looked at {at}): " + "; ".join(t for _, t in bad) + ". The script's own checks decide; look again if the stack changed", blocking=False)
                else:
                    chk("names_on_robot", True, f"all five names were found on the robot (domain {dom}, looked at {at})", blocking=False)
            elif kind == "looking":
                chk("names_on_robot", False, "names on the robot: looking…", blocking=False)
            else:                                                    # never looked, or the look failed: the operator must not read the summary as all clear
                chk("names_on_robot", False, f"names not checked on the robot (Could not look: {g.get('error')}) — look again" if kind == "error"
                    else "names not checked on the robot yet — look again", blocking=False)
        if tg.is_mock:
            chk("note_mock", False, "Needs images on both camera topics; the terminal script does not start camera playback.", blocking=False)
        # argv: model args, then the robot names, then port / log dir / flaps, then the mode (what run_infer.sh passes, then "$@")
        now = dt.datetime.now()
        base = f"{now:%Y%m%d_%H%M%S}"
        run_dir = self.base_dir / base
        n = 1
        while run_dir.exists():
            n += 1
            run_dir = self.base_dir / f"{base}_{n}"
        rd = str(run_dir)
        bag = self._plan_bag(record_bag is True, rd, env0, names, a, chk)
        margs = list(mode["args"])
        if speed is not None:
            i = margs.index("--speed-scale")
            margs[i + 1] = repr(float(speed)) if float(speed) != 1.0 else "1.0"
        margs0 = list(mp["args"])
        profile_steps = int(margs0[margs0.index("--max-steps") + 1]) if "--max-steps" in margs0 else None
        append_steps = False
        if max_steps is not None:
            if profile_steps is not None:
                margs0[margs0.index("--max-steps") + 1] = str(max_steps)
            else:
                append_steps = True
            eff_steps, steps_from = max_steps, "page"
        elif profile_steps is not None:
            eff_steps, steps_from = profile_steps, "model profile"
        else:
            eff_steps, steps_from = SCRIPT_DEFAULT_MAX_STEPS, "script default"
        if go_start is False:
            margs = [x for x in margs if x != "--go-start"]
        argv = [P.python, script["path"], *margs0,
                "--joint-states-topic", names["joint_states_topic"], "--arm-prefix", names["arm_prefix"],
                "--head-topic", names["head_topic"], "--wrist-topic", names["wrist_topic"], "--controller", names["controller"],
                "--port", str(port if isinstance(port, int) and not isinstance(port, bool) else 5555), "--log-dir", f"{rd}/real_infer_logs"]
        if mp["flaps"] and flaps:
            argv += ["--goal-sequence", ",".join(flaps)]
        argv += [x.replace("{run_dir}", rd) for x in margs]
        if append_steps:
            argv += ["--max-steps", str(max_steps)]
        if start_pose is not None:
            argv.append("--start-pose=" + ",".join(start_pose))
        env = {"ROS_DOMAIN_ID": str(dom), "ROS_LOCALHOST_ONLY": str(loc)}
        cwd = os.path.dirname(script["path"])
        cmd_line = f"cd {shlex.quote(cwd)} && ROS_DOMAIN_ID={dom} ROS_LOCALHOST_ONLY={loc} " + shlex.join(argv)
        guide = None
        if mp["guide_dir"]:
            gd = mp["guide_dir"]
            guide = {"available": os.path.isfile(os.path.join(gd, GUIDE_FILE)),
                     "refs": [f for f in REF_FILES if os.path.isfile(os.path.join(gd, "reference", f))]}
        if server_outside and fe is not None:                      # a server started outside the hub: its own entry (unit + MainPID identify the process)
            sid = {"backend": fe.get("backend"), "model": fe.get("model"), "checkpoint": (fe.get("identity") or {}).get("checkpoint"), "step": fe.get("step"),
                   "stub": False, "outside": True, "port": port, "instance": {"unit": fe.get("unit"), "pid": fe.get("pid"), "started_epoch": None}}
        else:                                                      # the hub's own server (real unit or stub): unit + pid + the start time of that server
            sid = {"backend": st.get("backend"), "model": st.get("model"), "checkpoint": st.get("checkpoint"), "step": st.get("step"),
                   "stub": bool(st.get("stub")), "outside": False, "port": port,
                   "instance": {"unit": st.get("unit"), "pid": st.get("pid"), "started_epoch": st.get("started_epoch")}}
        digest = spec_digest(rd, argv, cwd, env, tg.name, mname, mode["moves"], mid, arm, names, flaps, speed, bag, script, sid,
                             {"go_start": go_start_on if has_go_start else None, "max_steps": eff_steps,
                              "start_pose": [str(x) for x in start_pose] if start_pose is not None else None,
                              "speed_scale": float(margs[margs.index("--speed-scale") + 1]) if "--speed-scale" in margs else None})
        return {"spec_digest": digest, "argv": argv, "command_line": cmd_line, "cwd": cwd, "env": env, "run_dir": rd, "run_id": run_dir.name, "checks": checks,
                "problems": problems, "ok": not problems, "moves": mode["moves"], "mode": mname, "mode_label": mode["label"], "target": tg.name,
                "real": not tg.is_mock, "model_id": mid, "arm": arm, "names": names, "defaults": defaults, "flaps": flaps, "speed": speed,
                "options": {"go_start": go_start_on if has_go_start else None, "max_steps": eff_steps, "max_steps_from": steps_from,
                            "speed_scale": float(margs[margs.index("--speed-scale") + 1]) if "--speed-scale" in margs else None,
                            "start_pose": [float(x) for x in start_pose] if start_pose is not None else None,
                            "first_motion": ("start_pose" if (go_start_on and start_pose is not None) else "training_start" if go_start_on else "none") if mode["moves"] else None},
                "script": {"name": script["name"], "label": script["label"], "path": script["path"], "sha256": script["sha256"],
                           "files": dict(script["files"]), "features": list(script["features"]), "note": script["note"]},
                "server": {"state": st.get("state"), "model": sid["model"], "port": port, "stub": bool(st.get("stub")), "outside": server_outside,
                           "identity": {k: ident.get(k) for k in ("checkpoint", "checkpoint_sha256", "sha256", "step") if k in ident},
                           **{k: sid[k] for k in ("backend", "checkpoint", "step", "instance")}},
                "guide": guide, "needs_confirmation": mode["moves"], "bag": bag}

    def _plan_bag(self, on: bool, rd: str, env0: dict, names: dict, arm_spec, chk) -> dict:
        """The bag of a run: {on, dir, topics, argv, command_line, ros2, free_bytes}.  The topics are the run's joint states, head and wrist camera
        topics and the arm's hardware-state topic when the target has one (it shows a drive switching off); nothing else.  The checks (``ros2`` is
        found, free space of the store drive) block only when the bag is on."""
        topics = []
        for t in (names.get("joint_states_topic"), names.get("head_topic"), names.get("wrist_topic"), getattr(arm_spec, "hardware_state_topic", None)):
            if t and t not in topics:
                topics.append(t)
        ros2 = shutil.which("ros2", path=env0.get("PATH") or "")
        probe = self.base_dir
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free = shutil.disk_usage(str(probe)).free
        except OSError:
            free = None
        argv = [ros2 or "ros2", "bag", "record", "-o", f"{rd}/bag", *topics]
        chk("bag_ros2", bool(ros2), "ros2 is found in the hub's environment: the bag can be recorded" if ros2 else
            "ros2 was not found in the hub's environment (PATH): the bag can not be recorded; untick the bag box or start the hub with run_vla_hub.sh", blocking=on)
        if free is None:
            chk("bag_space", False, "the free space of the store drive could not be read", blocking=on)
        else:
            chk("bag_space", free >= BAG_MIN_FREE_BYTES, f"free space of the store drive: {free / 1e9:.1f} GB" if free >= BAG_MIN_FREE_BYTES else
                f"only {free / 1e9:.1f} GB are free on the drive of the store (at least {BAG_MIN_FREE_BYTES / 1e9:.0f} GB are needed for a bag): free some space or untick the bag box", blocking=on)
        return {"on": on, "dir": f"{rd}/bag", "topics": topics, "argv": argv, "command_line": shlex.join(["ros2", *argv[1:]]), "ros2": ros2, "free_bytes": free}

    def preview(self, spec: dict) -> dict:
        r = self.resolve(spec)
        P = self.profiles
        mp = P.models[r["model_id"]]
        tg = self.targets[r["target"]]
        out = {k: r[k] for k in ("spec_digest", "argv", "command_line", "cwd", "env", "run_dir", "checks", "problems", "ok", "moves", "mode", "mode_label",
                                 "target", "real", "model_id", "arm", "names", "defaults", "flaps", "speed", "guide", "needs_confirmation", "server", "bag")}
        out["options"], out["script"] = r["options"], r["script"]
        out["profile"] = {"modes": [{"id": k, "label": v["label"], "moves": v["moves"], "speed": "--speed-scale" in v["args"],
                                     "go_start": "--go-start" in v["args"]} for k, v in P.modes.items()],
                          "flaps": mp["flaps"], "flap_names": list(FLAP_NAMES), "speeds": list(SPEEDS), "has_guide": bool(mp["guide_dir"]),
                          "start_pose": "start_pose" in r["script"]["features"], "max_steps_range": list(MAX_STEPS_RANGE),
                          "steps_per_s": STEPS_PER_S, "start_pose_move_s": START_POSE_MOVE_S,
                          "joint_limits": [list(x) for x in JOINT_LIMITS], "goal_onehot": "--goal-onehot" in mp["args"]}
        out["last_end_pose"] = self.last_end_pose(r["model_id"], r["target"]) if "start_pose" in r["script"]["features"] else None
        out["targets"] = self.target_infos()
        out["ros_editable"] = not tg.is_mock
        out["names_editable"] = not tg.is_mock
        out["stacks"] = self._stacks()
        out["target_ros"] = {"ros_domain_id": tg.ros_domain_id, "ros_localhost_only": tg.ros_localhost_only}
        return out

    def detect_names(self, target, domain_id=None, localhost_only=None, model_id=None, names=None, force=False) -> dict:
        """Read-only look at the ROS graph of (domain, localhost) and a proposal for the five names of ``model_id`` on ``target`` (name_detect.py).
        ``names``: the form's current values (judged instead of the model's defaults).  A missing / unreachable ROS is ``error``, not an exception."""
        self.reload_profiles()
        tg = self._target(target)
        if not tg.allow_script_runs:
            raise ScriptRunError(f"target {tg.name} does not allow script runs (allow_script_runs is false in config/targets.yaml)", 409)
        if not isinstance(model_id, str) or not model_id:
            raise ScriptRunError("model_id must be a model id", 400)
        if force is None:
            force = False
        if not isinstance(force, bool):
            raise ScriptRunError("force must be true or false", 400)
        dom, loc = tg.ros_domain_id, tg.ros_localhost_only
        if domain_id is not None:
            if isinstance(domain_id, bool) or not isinstance(domain_id, int) or not 0 <= domain_id <= 232:
                raise ScriptRunError("domain_id must be a whole number 0..232", 400)
            dom = domain_id
        if localhost_only is not None:
            if isinstance(localhost_only, bool) or localhost_only not in (0, 1):
                raise ScriptRunError("localhost_only must be 0 or 1", 400)
            loc = localhost_only
        if tg.is_mock and (dom, loc) != (tg.ros_domain_id, tg.ros_localhost_only):
            raise ScriptRunError("the ROS values are fixed on the mock target", 400)
        model = self._model_entry(model_id)
        if model is None:
            raise ScriptRunError(f"unknown model {model_id!r} (not in the catalog)", 404)
        side = model.get("arm")
        arm = f"arm_{side}" if side in ("left", "right") else None
        if arm is None or arm not in tg.arms:
            raise ScriptRunError(f"model {model_id}: its arm is {side!r}; target {tg.name} has {sorted(tg.arms)}", 409)
        a = tg.arms[arm]
        cams = {}
        rc = next((p for p in model.get("inference_profiles") or [] if p.get("kind") == "rollout_config" and p.get("file")), None)
        if rc is not None:
            try:
                cams = PS.rollout_cameras(rc["file"])["cameras"]
            except Exception:                                             # noqa: BLE001
                cams = {}
        wslot = "wrist_right" if "wrist_right" in cams else next((k for k in cams if k.startswith("wrist")), None)
        asked = {"joint_states_topic": a.state_topic, "arm_prefix": a.joint_names[0][:-len("joint1")], "head_topic": (cams.get("head") or {}).get("topic") or "",
                 "wrist_topic": ((cams.get(wslot) or {}).get("topic") if wslot else "") or "", "controller": a.action}
        if names is not None:
            if not isinstance(names, dict) or set(names) - set(NAME_KEYS):
                raise ScriptRunError(f"names must be an object with keys from {list(NAME_KEYS)}", 400)
            for k, v in names.items():
                if v is None or (v == "" and k != "arm_prefix"):
                    continue
                ok = isinstance(v, str) and bool(_PREFIX_RE.fullmatch(v) if k == "arm_prefix" else _TOPIC_RE.match(v))
                if not ok:
                    raise ScriptRunError(f"names.{k}: {v!r} is not a valid name", 400)
                asked[k] = v
        g = self.detector.graph(dom, loc, force=force)
        out = {"domain_id": dom, "localhost_only": loc, "checked_iso": g.get("checked_iso"), "error": g.get("error"), "target": tg.name, "model_id": model_id,
               "arm": arm, "fields": {}}
        if not g.get("error"):
            out["fields"] = ND.propose(g, asked, side)
        return out

    def last_end_pose(self, model_id: str, target: str) -> dict | None:
        """Where the arm ended in the newest FINISHED hub script run of this model and target that moved it: the last ``"q"`` (6 numbers) of
        its ``real_infer_logs/real_infer_*.jsonl`` (newest log, tail only, a truncated line is skipped).  Only the hub's own ``script_runs``
        folder is read.  None when there is no such run or its log has no ``q``."""
        try:
            names = sorted((n for n in os.listdir(self.base_dir) if RUN_ID_RE.match(n)), reverse=True)[:60]
        except OSError:
            return None
        base = os.path.realpath(self.base_dir)
        for n in names:
            try:
                with open(self.base_dir / n / "command.json", "r", encoding="utf-8") as f:
                    d = json.load(f)
            except (OSError, ValueError):
                continue
            if not (isinstance(d, dict) and d.get("model_id") == model_id and d.get("target") == target and d.get("moves") is True and d.get("state") == "finished"):
                continue
            logs = self.base_dir / n / "real_infer_logs"
            try:
                cands = [x for x in os.listdir(logs) if re.match(r"^real_infer_[0-9_]+\.jsonl$", x)]
            except OSError:
                return None
            q = None
            for fn in sorted(cands, reverse=True):
                path = os.path.realpath(logs / fn)
                if not path.startswith(base + os.sep):
                    continue
                q = _last_q(path)
                if q is not None:
                    break
            if q is None:
                return None
            return {"q": q, "run_id": n, "ended_iso": d.get("ended_iso"), "file": fn}
        return None

    # ------------------------------------------------------------------ start
    def start(self, spec: dict, confirmed=None, generation=None, expect_digest=None) -> dict:
        """``expect_digest`` is the ``spec_digest`` of the preview the operator confirmed.  It is REQUIRED for a start that moves the arm, one that
        is confirmed, and any start on a non-mock target; the start is refused (409) when what is about to run does not give the same digest."""
        r = self.resolve(spec, for_start=True)
        if r["moves"] and confirmed is not True:
            raise ScriptRunError("this mode moves the arm: it needs the confirmation (the checkbox on the confirmation card)", 409, needs_confirmation=True)
        if not r["moves"] and confirmed is not None and not isinstance(confirmed, bool):
            raise ScriptRunError("confirmed must be true or false", 400)
        if r["problems"]:
            raise ScriptRunError(r["problems"][0], 409, checks=r["checks"])
        if expect_digest is not None and not (isinstance(expect_digest, str) and re.fullmatch(r"[0-9a-f]{64}", expect_digest)):
            raise ScriptRunError("expect_digest must be the spec_digest of the preview", 400)
        if expect_digest is None and (r["moves"] or confirmed is True or r["real"]):
            raise ScriptRunError("a start that moves the arm, is confirmed or runs on a real target needs the spec_digest of the preview that was confirmed (expect_digest)", 400, needs_digest=True)
        if expect_digest is not None and expect_digest != r["spec_digest"]:
            raise ScriptRunError("The settings changed after the confirmation: review them again", 409, digest_mismatch=True)
        P = self.profiles
        if P is None or r["model_id"] not in P.models:
            raise ScriptRunError("the script-run profiles changed while the start was prepared: try again", 409)
        with self._lock:
            if self._closed:
                raise ScriptRunError("the hub is shutting down", 409)
            if self.state in ("running", "stopping"):
                raise ScriptRunError("another script run is active: stop it first", 409)
            other = self.others_active()
            if other is not None:
                raise ScriptRunError(other, 409)
            run_dir = Path(r["run_dir"])
            try:
                run_dir.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                raise ScriptRunError("the run folder already exists (two starts in the same second): try again", 409) from None
            except OSError as e:
                raise ScriptRunError(f"cannot create the run folder {run_dir}: {e}", 409) from None
            env = self._env_base()
            env.pop("ROS_DISCOVERY_SERVER", None)
            env.update(r["env"])
            tg = self.targets[r["target"]]
            self._reset_run()
            now = time.time()
            self.run = {"run_id": r["run_id"], "run_dir": r["run_dir"], "argv": r["argv"], "command_line": r["command_line"], "cwd": r["cwd"],
                        "env": r["env"], "target": r["target"], "real": r["real"], "model_id": r["model_id"], "server": r["server"], "mode": r["mode"],
                        "mode_label": r["mode_label"], "moves": r["moves"], "flaps": r["flaps"], "speed": r["speed"], "names": r["names"],
                        "script": {k: r["script"][k] for k in ("name", "label", "path", "sha256", "files", "features")},
                        "options": r["options"],
                        "generation": generation, "started": now, "started_iso": _iso(now), "ended": None, "ended_iso": None,
                        "exit_code": None, "end_kind": None, "ended_by": None, "stop_requested": None, "note": None, "keys": []}
            bag = r["bag"]
            self.run["bag"] = {"on": bag["on"], "dir": bag["dir"], "topics": bag["topics"], "command_line": bag["command_line"],
                               "state": "not started" if bag["on"] else "off", "problem": None} if bag["on"] else None
            if bag["on"]:
                self._start_bag(bag, env, run_dir)                 # just before the script; best effort, never blocks the run
            self._console = open(run_dir / "console.log", "w", encoding="utf-8", buffering=1)
            proc = PtyProcess(r["argv"], env, cwd=r["cwd"], on_chunk=self._on_chunk, on_end=self._end_event.set)
            try:
                proc.start()
            except OSError as e:
                self._console.close()
                self._stop_bag()
                self._bag_finish()
                self.run.update(ended=time.time(), ended_iso=_iso(time.time()), end_kind="failed_to_start", ended_by=f"the script could not be started: {e}")
                self.state = "finished"
                self._write_record()
                raise ScriptRunError(f"the script could not be started: {e}", 409) from None
            self.proc = proc
            self.run["pid"] = proc.pid
            self.state = "running"
            self._write_record()
            self._ensure_monitor()
        self._save_last(spec, r)                                   # best effort: never blocks or fails a start
        return {"run_id": r["run_id"], "run_dir": r["run_dir"], "pid": proc.pid, "command_line": r["command_line"]}

    # ------------------------------------------------------------------ the last settings (remembered across hub restarts and browsers)
    def _last_path(self) -> Path:
        return self.base_dir / LAST_SETTINGS_FILE

    def _read_last(self, log: bool = True) -> dict:
        """{"models": {id: {spec, saved_iso, run_id}}, "targets": {name: {ros, saved_iso}}}; a missing, unreadable or corrupt file is an empty
        one (one log line per damaged version of the file); never raises."""
        empty = {"models": {}, "targets": {}}
        p = self._last_path()
        try:
            st = os.stat(p)
        except OSError:
            return empty
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            if not (isinstance(d, dict) and isinstance(d.get("models"), dict) and isinstance(d.get("targets"), dict)):
                raise ValueError("not the expected structure")
        except (OSError, ValueError) as e:
            sig = (st.st_mtime_ns, st.st_size)
            if log and self._last_bad != sig:
                self._last_bad = sig
                LOG.warning("script runs: %s is ignored (%s: %s)", p, type(e).__name__, e)
            return empty
        return {"models": {k: v for k, v in d["models"].items() if isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("spec"), dict)},
                "targets": {k: v for k, v in d["targets"].items() if isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("ros"), dict)}}

    def _save_last(self, spec: dict, r: dict) -> None:
        """Remember the spec of a run that was just STARTED (per model) and, for a real target, its ROS values (per target).  Atomic replace; a
        failure is a warning only."""
        try:
            now = _iso(time.time())
            with self._last_lock:
                d = self._read_last()
                d["models"][r["model_id"]] = {"spec": json.loads(json.dumps(spec)), "saved_iso": now, "run_id": r["run_id"]}
                if r.get("real"):
                    env = r.get("env") or {}
                    d["targets"][r["target"]] = {"ros": {"domain_id": int(env["ROS_DOMAIN_ID"]), "localhost_only": int(env["ROS_LOCALHOST_ONLY"])}, "saved_iso": now}
                self._write_last(d)
        except Exception as e:  # noqa: BLE001 - remembering is a convenience: the run goes on
            LOG.warning("script runs: the last settings could not be saved: %s: %s", type(e).__name__, e)

    def _write_last(self, d: dict) -> None:
        d["schema"] = LAST_SETTINGS_SCHEMA
        p = self._last_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(LAST_SETTINGS_FILE + ".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        os.replace(tmp, p)

    def remember_target_ros(self, target: str, domain_id: int, localhost_only: int) -> None:
        """The ROS values the real driver was last started with (the "Start the real robot driver" button): the same section a script run
        of that target writes, so both cards pre-fill the same values.  Atomic; raises on a write error (the caller logs it)."""
        with self._last_lock:
            d = self._read_last()
            d["targets"][target] = {"ros": {"domain_id": int(domain_id), "localhost_only": int(localhost_only)}, "saved_iso": _iso(time.time())}
            self._write_last(d)

    def recall_target_ros(self, target: str):
        with self._last_lock:
            e = self._read_last(log=False)["targets"].get(target)       # silent: the status poll calls this; the script card's own read logs a damaged file
        ros = (e or {}).get("ros") or {}
        return {"domain_id": ros.get("domain_id"), "localhost_only": ros.get("localhost_only")} if e else None

    def last_settings(self, model_id) -> dict:
        """What the page may pre-fill: {"model": {spec, saved_iso, run_id} | None, "targets": {name: {ros, saved_iso}}}.  Only handed over; the
        server never applies it: preview and start always get the complete spec from the page."""
        with self._last_lock:
            d = self._read_last()
        return {"model": d["models"].get(model_id) if isinstance(model_id, str) else None, "targets": d["targets"]}

    @staticmethod
    def spec_of_record(d: dict) -> dict | None:
        """The page spec that reproduces a run, rebuilt from its record (command.json or the live run): None when the record has no model,
        target or mode.  The step limit is only included when it came from the page (a profile's or the script's own default stays a default)."""
        if not isinstance(d, dict):
            return None
        mid, tgt, mode = d.get("model_id"), d.get("target"), d.get("mode")
        if not all(isinstance(x, str) and x for x in (mid, tgt, mode)):
            return None
        spec = {"model_id": mid, "target": tgt, "mode": mode}
        if isinstance(d.get("flaps"), list) and d["flaps"] and all(isinstance(f, str) for f in d["flaps"]):
            spec["flaps"] = list(d["flaps"])
        if isinstance(d.get("speed"), (int, float)) and not isinstance(d.get("speed"), bool):
            spec["speed"] = d["speed"]
        o = d.get("options") if isinstance(d.get("options"), dict) else {}
        if isinstance(o.get("go_start"), bool):
            spec["go_start"] = o["go_start"]
        if o.get("max_steps_from") == "page" and isinstance(o.get("max_steps"), int) and not isinstance(o.get("max_steps"), bool):
            spec["max_steps"] = o["max_steps"]
        sp = o.get("start_pose")
        if isinstance(sp, list) and len(sp) == 6 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in sp):
            spec["start_pose"] = list(sp)
        b = d.get("bag")
        spec["record_bag"] = bool(isinstance(b, dict) and b.get("on"))
        if d.get("real"):
            nm = d.get("names")
            if isinstance(nm, dict):
                names = {k: v for k, v in nm.items() if k in NAME_KEYS and isinstance(v, str) and (v or k == "arm_prefix")}
                if names:
                    spec["names"] = names
            env = d.get("env") if isinstance(d.get("env"), dict) else {}
            try:
                spec["ros"] = {"domain_id": int(env["ROS_DOMAIN_ID"]), "localhost_only": int(env["ROS_LOCALHOST_ONLY"])}
            except (KeyError, TypeError, ValueError):
                pass
        return spec

    # ------------------------------------------------------------------ the bag
    def _start_bag(self, bag: dict, env: dict, run_dir: Path) -> None:
        b = self.run["bag"]
        try:
            bp = BagProcess(bag["argv"], env, cwd=str(run_dir), log_path=str(run_dir / "bag_record.log"))
            bp.start()
        except Exception as e:  # noqa: BLE001 - best effort: the script run goes on without a bag
            b.update(state="not started", problem=f"the bag recorder could not be started: {type(e).__name__}: {e}"[:300])
            LOG.warning("bag recorder not started: %s", e)
            return
        self._bag_proc = bp
        b.update(state="recording", pid=bp.pid)

    def _stop_bag(self) -> None:
        """SIGINT to the recorder's own group, SIGTERM after a grace, SIGKILL after another; idempotent (a second caller waits for the first)."""
        with self._bag_lock:
            bp = self._bag_proc
            if bp is None or self._bag_stopped:
                return
            self._bag_stopped = True
            if not bp.alive():
                self._bag_early = bp.returncode
            bp.shutdown(int_grace=self.bag_int_grace_s, term_grace=self.bag_term_grace_s)

    def _bag_finish(self) -> None:
        """After the recorder is stopped: the final state of the bag (saved | failed | not started) into the run record (call without the lock held)."""
        run = self.run
        b = run.get("bag") if run else None
        if not b or not b.get("on"):
            return
        meta = BI.read_bag_metadata(b["dir"])
        head = BI.log_head(os.path.join(run["run_dir"], "bag_record.log"))
        if b.get("state") == "not started":
            pass
        elif self._bag_early is not None:
            b.update(state="failed", problem=f"the bag recorder stopped by itself while the script was running (exit code {self._bag_early})" + (": " + " | ".join(head) if head else ""))
        elif meta is not None:
            b.update(state="saved", problem=None)
        else:
            b.update(state="failed", problem="the bag recorder ended without writing metadata.yaml (the bag may be incomplete)" + (": " + " | ".join(head) if head else ""))
        b["size_bytes"] = BI.dir_size(b["dir"])
        if meta is not None:
            b.update(duration_s=meta["duration_s"], message_count=meta["message_count"], topic_counts=meta["topics"])

    def _bag_view(self, run: dict) -> dict | None:
        """The bag of a run for the page: the stored record, with the live state / size while the script runs."""
        b = run.get("bag")
        if not b or not b.get("on"):
            return None
        d = dict(b)
        if self.state in ("running", "stopping") and self._bag_proc is not None and d.get("state") == "recording":
            if not self._bag_proc.alive():
                head = BI.log_head(os.path.join(run["run_dir"], "bag_record.log"))
                d.update(state="failed", problem="the bag recorder stopped by itself while the script was running" + (": " + " | ".join(head) if head else ""))
            d["size_bytes"] = BI.dir_size(d["dir"])
        return d

    def _ensure_monitor(self):
        if self._monitor_thread is None or not self._monitor_thread.is_alive():
            self._monitor_thread = threading.Thread(target=self._monitor, name="script-run-monitor", daemon=True)
            self._monitor_thread.start()

    def _collapse(self) -> str:
        """The whole retained output as ONE piece (buffer lock held)."""
        if len(self._pieces) != 1:
            self._pieces = ["".join(self._pieces)]
        return self._pieces[0]

    def _on_chunk(self, text: str):
        with self._buf_lock:
            self._pieces.append(text)
            self._len += len(text)
            self._last_out_t = time.monotonic()
            excess = self._len - self._base - OUT_CAP_CHARS
            if excess > 0:                                        # the head is dropped from memory (console.log keeps everything)
                whole = self._collapse()
                self._pieces[0] = whole[excess:]
                self._base += excess
        try:
            self._console.write(text)
            self._console.flush()
        except (OSError, ValueError, AttributeError):
            pass

    # ------------------------------------------------------------------ keys / stop
    def key(self, key: str, generation=None) -> dict:
        if key not in KEYS:
            raise ScriptRunError(f"key must be one of {sorted(KEYS)}", 400)
        with self._lock:
            if self.state != "running" or self.proc is None:
                raise ScriptRunError("no script run is running" if self.state != "stopping" else "the script is being stopped: no key is sent", 409)
            if self.run.get("generation") is not None and generation != self.run["generation"]:
                raise ScriptRunError("the page that started this run holds its keys: another page took over control", 409)
            if key == "n" and not self.profiles.models[self.run["model_id"]]["flaps"]:
                raise ScriptRunError("n (next flap) is for models with a flap choice; this model has none", 409)
            if not self.proc.write_key(KEYS[key]):
                raise ScriptRunError("the key could not be sent: the script is not reading its input (or is gone)", 409)
            t = time.time()
            self.run["keys"].append({"key": key, "t_iso": _iso(t), "t_rel_s": round(t - self.run["started"], 3)})
            self._write_record()
        return {"key": key, "text": KEY_TEXT[key]}

    def stop(self, why: str = "stop_button") -> dict:
        """Ctrl+C (SIGINT) to the script's process group; the monitor escalates when it does not exit.  Idempotent: Ctrl+C is sent once
        (a second one could interrupt the script's own cancel of the trajectory)."""
        with self._lock:
            if self.state not in ("running", "stopping") or self.proc is None:
                return {"signalled": False, "message": "no script run is active"}
            if self.state == "stopping":
                return {"signalled": False, "message": "Ctrl+C was already sent to the script; waiting for it to exit"}
            text = STOP_WHY.get(why, why).format(s=self.heartbeat_silence_s)
            self.state = "stopping"
            self._stop_t = time.monotonic()
            self.run["stop_requested"] = {"why": why, "text": text, "t_iso": _iso(time.time())}
            sent = self.proc.signal_group(signal.SIGINT)
            self.run["note"] = text + ": Ctrl+C was sent to the script, waiting for it to cancel the trajectory and exit"
            self._write_record()
        return {"signalled": bool(sent), "message": self.run["note"]}

    # ------------------------------------------------------------------ monitor
    def _monitor(self):
        while True:
            time.sleep(self.monitor_s)
            try:
                if self._monitor_once():
                    return
            except Exception:                                      # noqa: BLE001 - the monitor must survive
                pass

    def _monitor_once(self) -> bool:
        with self._lock:
            state, proc, run = self.state, self.proc, self.run
        if state not in ("running", "stopping") or proc is None:
            return True
        if state == "running" and run["moves"]:                    # a run that moves the arm needs its controlling page
            probe = self.control_probe() or {}
            if run.get("generation") is not None and probe.get("generation") != run.get("generation"):
                self.stop("control_moved")
            elif probe.get("silent_s") is not None and probe["silent_s"] > self.heartbeat_silence_s:
                self.stop("heartbeat")
        with self._lock:
            state = self.state
            if state == "stopping" and proc.alive():
                waited = time.monotonic() - self._stop_t
                if waited > self.int_grace_s + self.term_grace_s and not self._kill_sent:
                    self._kill_sent = True
                    proc.signal_group(signal.SIGKILL)
                    self.run["note"] = "the script did not exit after Ctrl+C and SIGTERM and was killed (SIGKILL). " + END_TEXT_NEEDS_ESTOP
                    self._write_record()
                elif waited > self.int_grace_s and not self._term_sent:
                    self._term_sent = True
                    proc.signal_group(signal.SIGTERM)
                    self.run["note"] = "the script did not exit after Ctrl+C; SIGTERM was sent. " + END_TEXT_NEEDS_ESTOP
                    self._write_record()
        if not proc.alive():                                       # the leader is gone
            exit_t = getattr(proc, "_exit_seen_t", None)
            if exit_t is None:
                proc._exit_seen_t = exit_t = time.monotonic()
            if proc.group_alive() and time.monotonic() - exit_t > 3.0:
                proc.signal_group(signal.SIGKILL)                  # a descendant outlived the script: it belongs to the run
            if self._end_event.wait(0.0) or time.monotonic() - exit_t > 4.0:
                if proc.group_alive() and time.monotonic() - exit_t <= 6.0:
                    return False
                self._finalize(proc)
                return True
        return False

    def _finalize(self, proc: PtyProcess):
        proc.wait_exited(2.0)
        proc.anything_alive()                                      # reaps the leader once the group is empty
        if self.state != "finished":
            self._stop_bag()                                       # the script has ended (every end path comes here): the bag is closed now, not under the lock
            self._bag_finish()
        with self._lock:
            if self.state == "finished":
                return
            rc = proc.returncode
            run = self.run
            sr = run.get("stop_requested")
            if rc is None:
                rc = -9 if self._kill_sent else None
            if self._kill_sent:
                kind, by = "killed", "killed (SIGKILL) after Ctrl+C and SIGTERM did not end the script. " + END_TEXT_NEEDS_ESTOP
            elif self._term_sent:
                kind, by = "terminated", "ended by SIGTERM after Ctrl+C did not end the script. " + END_TEXT_NEEDS_ESTOP
            elif sr:
                kind, by = "stopped", f"{sr['text']} (exit code {rc})"
            elif rc == 0:
                kind, by = "finished", "the script ended by itself (exit code 0)"
            elif rc is not None and rc < 0:
                kind, by = "signal", f"the script was ended by signal {-rc}"
            else:
                kind, by = "failed", f"the script ended with exit code {rc}"
            now = time.time()
            run.update(ended=now, ended_iso=_iso(now), exit_code=rc, end_kind=kind, ended_by=by)
            if not (self._term_sent or self._kill_sent):
                run["note"] = by
            try:
                self._console.close()
            except (OSError, ValueError, AttributeError):
                pass
            self.state = "finished"
            self._write_record()
        proc.close_master()

    def _write_record(self):
        """command.json of the run (atomic replace); called with the lock held."""
        run = self.run
        if not run:
            return
        doc = {k: v for k, v in run.items() if k not in ("generation",)}
        doc["schema"] = "vla_hub.script_run/v1"
        doc["state"] = self.state
        p = Path(run["run_dir"]) / "command.json"
        try:
            tmp = p.with_name("command.json.tmp")
            tmp.write_text(json.dumps(doc, indent=1, default=str))
            os.replace(tmp, p)
        except OSError:
            pass

    # ------------------------------------------------------------------ status
    def read_out(self, since: int) -> dict:
        with self._buf_lock:
            base, end = self._base, self._len
            whole = self._collapse() if self._pieces else ""
        reset = since < base
        start = max(since, base) - base
        return {"from": max(since, base), "to": end, "text": whole[start:], "reset": reset, "base": base}

    def _tail(self, n: int) -> str:
        with self._buf_lock:
            parts, size = [], 0
            for piece in reversed(self._pieces):
                parts.append(piece)
                size += len(piece)
                if size >= n:
                    break
        return "".join(reversed(parts))[-n:]

    def status(self, since=0) -> dict:
        try:
            since = max(0, int(since))
        except (TypeError, ValueError):
            since = 0
        self.reload_profiles()
        if self.profiles is None:
            return {"available": False, "problem": self.problem, "state": "idle"}
        with self._lock:
            state, run, proc = self.state, self.run, self.proc
            if run is None:
                return {"available": True, "state": "idle", "problem": None}
            doc = {"available": True, "problem": None, "state": state, "run_id": run["run_id"], "run_dir": run["run_dir"], "mode": run["mode"],
                   "mode_label": run["mode_label"], "target": run["target"], "real": run["real"], "model": run["model_id"], "moves": run["moves"],
                   "argv": run["argv"], "command_line": run["command_line"], "started": run["started"], "started_iso": run["started_iso"],
                   "ended_iso": run["ended_iso"], "exit_code": run["exit_code"], "end_kind": run["end_kind"], "ended_by": run["ended_by"],
                   "stop_requested": run["stop_requested"], "note": run["note"], "pid": run.get("pid"), "keys": list(run["keys"]),
                   "flaps_model": bool(((self.profiles.models if self.profiles is not None else {}).get(run["model_id"]) or {}).get("flaps")), "pgid": proc.pgid if proc is not None else None,
                   "options": run.get("options"), "script": run.get("script"), "flaps": run.get("flaps"), "speed": run.get("speed"),
                   "bag": self._bag_view(run), "spec": self.spec_of_record(run),
                   "catalog_id": self._catalog_id(run["run_id"]) if state == "finished" else None}
            idle_s = time.monotonic() - self._last_out_t if self._last_out_t else None
        out = self.read_out(since)
        doc["out"] = out
        last_line = self._tail(400).rsplit("\n", 1)[-1]
        doc["prompt"] = (last_line[-200:] if (state == "running" and last_line.strip() and idle_s is not None and idle_s >= PROMPT_IDLE_S) else None)
        snap = [f for f in SNAP_FILES if os.path.isfile(os.path.join(run["run_dir"], "snap", f))]
        doc["snap"] = snap
        return doc

    def history(self, limit: int = 20) -> list:
        out = []
        try:
            names = sorted((n for n in os.listdir(self.base_dir) if RUN_ID_RE.match(n)), reverse=True)[:limit]
        except OSError:
            return out
        for n in names:
            try:
                with open(self.base_dir / n / "command.json", "r", encoding="utf-8") as f:
                    d = json.load(f)
            except (OSError, ValueError):
                continue
            if isinstance(d, dict):
                out.append({"run_id": n, "catalog_id": self._catalog_id(n), "started_iso": d.get("started_iso"), "model": d.get("model_id"), "mode": d.get("mode"), "mode_label": d.get("mode_label"),
                            "target": d.get("target"), "end_kind": d.get("end_kind"), "ended_by": d.get("ended_by"), "exit_code": d.get("exit_code"),
                            "state": d.get("state"), "moves": d.get("moves"), "options": d.get("options"), "flaps": d.get("flaps"), "speed": d.get("speed"),
                            "script": ({k: (d.get("script") or {}).get(k) for k in ("name", "label", "sha256")} if isinstance(d.get("script"), dict) else None),
                            "bag": ({k: d["bag"].get(k) for k in ("state", "size_bytes", "duration_s", "problem")} if isinstance(d.get("bag"), dict) else None), "has_snap": (self.base_dir / n / "snap").is_dir(),
                            "spec": self.spec_of_record(d)})
        return out

    def _catalog_id(self, run_id: str) -> str:
        """The id this run has on the Runs page (runs.py): the stem of its log, else ``script_run_<run id>``."""
        hit = self._catalog_ids.get(run_id)
        if hit is not None:
            return hit
        try:
            names = sorted(x for x in os.listdir(self.base_dir / run_id / "real_infer_logs") if x.startswith("real_infer_") and x.endswith(".jsonl"))
        except OSError:
            names = []
        cid = os.path.splitext(names[0])[0] if names else "script_run_" + run_id
        if names and self.state != "running" and (self.run is None or self.run.get("run_id") != run_id or self.state == "finished"):
            self._catalog_ids[run_id] = cid                          # a log that exists for a run that is not running any more does not change
        return cid

    # ------------------------------------------------------------------ media (paths only from the profile / the run list, never from the request)
    def media_path(self, what: str, run=None, model=None, name=None) -> str | None:
        if self.profiles is None:
            return None
        if what == "snap":
            if not (isinstance(run, str) and RUN_ID_RE.match(run) and name in SNAP_FILES):
                return None
            return str(self.base_dir / run / "snap" / name)
        if what == "console":
            if not (isinstance(run, str) and RUN_ID_RE.match(run)):
                return None
            return str(self.base_dir / run / "console.log")
        mp = self.profiles.models.get(model) if isinstance(model, str) else None
        if not mp or not mp["guide_dir"]:
            return None
        if what == "ref" and name in REF_FILES:
            return os.path.join(mp["guide_dir"], "reference", name)
        if what == "guide":
            return os.path.join(mp["guide_dir"], GUIDE_FILE)
        return None

    # ------------------------------------------------------------------ shutdown
    def shutdown(self, timeout: float = 12.0) -> dict:
        """The hub is going away: Ctrl+C to the script, SIGTERM / SIGKILL when it does not exit (bounded).  True in ``left`` = still alive."""
        with self._lock:
            self._closed = True
            proc = self.proc
            active = self.state in ("running", "stopping")
        if not active or proc is None:
            return {"left": False}
        self.stop("hub_shutdown")
        end = time.monotonic() + timeout
        while time.monotonic() < end and self.active():
            time.sleep(0.1)
        if proc.anything_alive():                                  # the monitor may not have finished: escalate here too
            proc.shutdown(int_grace=0.5, term_grace=1.0)
        self._stop_bag()                                           # the recorder never outlives the hub either (a no-op when the monitor already did it)
        return {"left": proc.anything_alive()}


def _last_q(path: str):
    """The last ``"q"`` (6 finite numbers) in the tail of a jsonl log; None when there is none."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - END_POSE_TAIL_BYTES))
            data = f.read()
    except OSError:
        return None
    for line in reversed(data.split(b"\n")):
        line = line.strip()
        if not line.startswith(b"{"):
            continue
        try:
            o = json.loads(line)
        except ValueError:                                         # a truncated last line (or the cut first line of the tail)
            continue
        q = o.get("q") if isinstance(o, dict) else None
        if isinstance(q, list) and len(q) == 6 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in q):
            return [float(x) for x in q]
    return None


def spec_digest(rd, argv, cwd, env, target, mode, moves, model_id, arm, names, flaps, speed, bag, script, server, options) -> str:
    """sha256 of a canonical JSON of the RESOLVED, run-independent parts of a start: what the operator confirms is what runs.  The run folder
    (timestamped, differs between a preview and the start) is replaced by a placeholder; everything else that decides what the script does is in it."""
    norm = lambda x: x.replace(rd, "{run_dir}") if isinstance(x, str) else x
    doc = {"script": {"path": script["path"], "label": script["label"], "sha256": script["sha256"], "files": dict(script["files"])},
           "argv": [norm(x) for x in argv], "cwd": cwd, "env": dict(env), "target": target, "mode": mode, "moves": bool(moves), "model_id": model_id,
           "arm": arm, "names": dict(names), "flaps": list(flaps) if flaps else flaps, "speed": speed, "options": options, "server": server,
           "bag": {"on": bool(bag["on"]), "topics": list(bag["topics"]), "argv": [norm(x) for x in bag["argv"]]} if bag["on"] else {"on": False}}
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t).isoformat(timespec="seconds")
