"""Load / unload ONE inference server from the hub (phase 5, stage 1).  No ROS: nothing here imports rclpy, creates a node or talks to a
controller.

Backends
  ``turbovla``  ``tools/turbovla_inference/start_turbovla_server.sh start --profile NAME``      systemd user unit ``turbovla-server``, :5556
  ``groot``     ``tools/groot_inference/start_server.sh start --checkpoint DIR``                 systemd user unit ``groot-server``, :5555
  ``stub``      ``tools/groot_inference/stub_policy_server.py`` as a child process of the hub on its own port (> 5600), for mock tests

Only one server at a time across all backends.  The two units are shared with terminal use, so the rule also holds against servers
started by hand: such a server is ``foreign`` (shown with the command to stop it).  The hub never stops or replaces it by itself; only the
explicit action ``stop_outside_server`` (``ModelServer.stop_outside``, after a confirmation on the page) stops ONE such unit, by its exact
configured name, and only when every refusal rule holds (see there).

Ownership: when the hub starts a real server it writes ``<store>/model_server.json`` (unit, MainPID once known, start time, model,
profile).  After a hub restart a running unit whose MainPID equals the record's is adopted; anything else that runs is foreign.

States of ``status()``: ``idle`` | ``loading`` | ``ready`` | ``failed`` | ``foreign``.

GR00T (2026-11-14): the unit is started through ``start_server.sh start --checkpoint DIR`` with the checkpoint of the chosen model and step; the
hub does not trust that the unit runs it: after the start (and after an adoption) ``start_server.sh info`` reports the ``--model-path`` the
running process really got, and the identity shown (``identity.checkpoint`` / ``step`` / ``sha256``) is that of the DIRECTORY THE UNIT RUNS
(``sha256`` = a fingerprint of its small files: weight index, config, processor, statistics; the 12 GB of weights are not hashed).  A unit that
runs another checkpoint than the requested one is never used and never touched (it shows as foreign).  A GR00T load takes 3 to 11 minutes
(the start script waits up to ``GROOT_READY_TIMEOUT_S``, default 1500 s): the status shows elapsed time, the limit, the phase and the log tail of
THIS start only, and the hub never calls a load failed before the script does.

Safety: external commands go through one injectable ``runner`` (tests use a fake); the units are only stopped through
``systemctl --user stop <exact unit>``, the stub child only through its own recorded process group; never by name or pattern.  The /proc scan
of ``find_terminal_clients`` is read only: it is used to REFUSE a stop, never to signal anything.
Loading runs as a job of its own ``JobRegistry`` (kind ``model_load``; the start script is the job, cancel = stop the server).

Local copies (2026-11-17, ``local_copy.py``): a GR00T step can be kept on an internal SSD.  A load uses the copy when ``find_valid`` says it is
valid (else the drive path); the hub's record keeps both (``checkpoint`` = what the server was started with, ``checkpoint_source`` = the catalog
path).  A local path counts as model X step N only when it is a valid copy of X's step N; a server started outside the hub from a copy is
reported with ``identity.checkpoint`` = the CATALOG path and ``identity.checkpoint_local`` = the real path (``script_run._foreign_match``
compares with the catalog path).
"""
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from .jobs import CHILD_ENV, JobBusy, JobRegistry, ManagedProcess
from .local_copy import CopyError, LocalCopies

PROFILE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
STUB_PORT_FIRST, STUB_PORT_LAST = 5601, 5699
UNIT_TTL_S = 1.5
GPU_TTL_S = 5.0
PING_EVERY_S = 4.0
LOG_TAIL_LOADING, LOG_TAIL_FAILED = 12, 30
STOP_TIMEOUT_S = 60.0
GROOT_READY_TIMEOUT_S = 1500.0                   # = start_server.sh GROOT_READY_TIMEOUT_S: how long the script waits for the server to answer
TERMINAL_CLIENTS = ("gr00t_real_infer.py", "groot_ros_rollout.py")   # scripts that talk to a model server from a terminal
GROOT_FINGERPRINT_FILES = ("config.json", "embodiment_id.json", "model.safetensors.index.json", "processor_config.json", "statistics.json")

BACKENDS: Dict[str, dict] = {
    "turbovla": {"label": "TurboVLA", "unit": "turbovla-server", "unit_env": "TURBOVLA_UNIT", "port": 5556, "gpu_need_mib": 2600,
                 "script": os.path.join("tools", "turbovla_inference", "start_turbovla_server.sh")},
    "groot": {"label": "GR00T", "unit": "groot-server", "unit_env": "GROOT_UNIT", "port": 5555, "gpu_need_mib": 7200,
              "script": os.path.join("tools", "groot_inference", "start_server.sh")},
}
STUB_SCRIPT_REL = os.path.join("tools", "groot_inference", "stub_policy_server.py")
DEFAULT_STUB_PYTHON = "~/venvs/gr00t_client/bin/python"


class ModelServerError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


Runner = Callable[..., Tuple[int, str]]


def default_runner(cmd: List[str], timeout: float = 10.0, env: Optional[dict] = None) -> Tuple[int, str]:
    """Run a short command in its own session; (returncode, stdout + stderr).  Never raises: 127 = cannot start, 124 = timeout."""
    e = dict(os.environ)
    e.update(env or {})
    e.update(CHILD_ENV)
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=e,
                             start_new_session=True)
    except OSError as ex:
        return 127, f"cannot start {cmd[0]}: {ex}"
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out or ""
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)            # the group of the child this call started
        except OSError:
            pass
        try:
            out, _ = p.communicate(timeout=2.0)
        except Exception:  # noqa: BLE001
            out = ""
        return 124, (out or "") + "\n(timed out)"


def port_open(port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def pick_stub_port(first: int = STUB_PORT_FIRST, last: int = STUB_PORT_LAST) -> int:
    for port in range(first, last + 1):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise ModelServerError(409, f"no free port for the stub in {first}..{last}")


def _clean_lines(text: str, n: int) -> List[str]:
    return [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()][-n:]


def groot_identity(path: str) -> dict:
    """What a GR00T checkpoint directory is: its real path, the step (``checkpoint-N``) and a sha256 FINGERPRINT of the small files that
    identify the training run (weight index, config, processor config, statistics; the weights themselves are not hashed)."""
    real = os.path.realpath(os.path.expanduser(path))
    m = re.match(r"^checkpoint-(\d+)$", os.path.basename(real))
    h, used = hashlib.sha256(), []
    for name in GROOT_FINGERPRINT_FILES:
        try:
            with open(os.path.join(real, name), "rb") as f:
                data = f.read()
        except OSError:
            continue
        h.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
        used.append(name)
    out = {"checkpoint": real, "step": int(m.group(1)) if m else None, "model_dir": os.path.basename(os.path.dirname(real)) if m else os.path.basename(real)}
    if used:
        out.update(sha256=h.hexdigest(), sha256_kind="fingerprint of " + ", ".join(used) + " (the weights are not hashed)")
    return out


def find_terminal_clients(proc_root: str = "/proc", uid: Optional[int] = None) -> List[dict]:
    """Processes of THIS user (read-only /proc scan, like ``detect_stacks``) that have an argv element whose basename is one of
    ``TERMINAL_CLIENTS``: a terminal inference script that uses the model server.  Used only to refuse stopping the server; the hub never
    signals these processes."""
    uid = os.getuid() if uid is None else uid
    out: List[dict] = []
    try:
        names = os.listdir(proc_root)
    except OSError:
        return out
    me = os.getpid()
    for n in names:
        if not n.isdigit() or int(n) == me:
            continue
        d = os.path.join(proc_root, n)
        try:
            if os.stat(d).st_uid != uid:
                continue
            with open(os.path.join(d, "cmdline"), "rb") as f:
                argv = [a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a]
        except OSError:
            continue
        hit = next((os.path.basename(a) for a in argv if os.path.basename(a) in TERMINAL_CLIENTS), None)
        if hit:
            out.append({"pid": int(n), "script": hit})
    return sorted(out, key=lambda e: e["pid"])


def load_phase(tail: List[str], elapsed_s: float) -> str:
    """A plain word for what a loading server is doing, from the log tail of this start."""
    t = " ".join(tail).lower()
    if "listening" in t or "ready" in t:
        return "starting to answer"
    if "shard" in t or "loading" in t or "checkpoint" in t:
        return "reading the weights"
    return "starting" if elapsed_s < 30 else "loading (no log output yet)"


class ModelServer:
    def __init__(self, catalog, repo_root: Optional[str] = None, store_dir: Optional[str] = None, runner: Runner = default_runner,
                 now: Callable[[], float] = time.time, stub_python: Optional[str] = None, stub_script: Optional[str] = None,
                 scripts: Optional[Dict[str, str]] = None, units: Optional[Dict[str, str]] = None,
                 gpu_need_mib: Optional[Dict[str, int]] = None, stub_port_factory: Callable[[], int] = pick_stub_port,
                 kill_grace_s: float = 3.0, proc_root: str = "/proc", copies: Optional[LocalCopies] = None):
        self.catalog = catalog
        self.copies = copies if copies is not None else LocalCopies(getattr(getattr(catalog, "cfg", None), "local_model_copies", None),
                                                                    kill_grace_s=kill_grace_s)
        self.proc_root = proc_root
        self.repo_root = repo_root or catalog.cfg.repo_root
        self.store_dir = store_dir or catalog.cfg.store_dir
        self.runner, self.now = runner, now
        self.stub_python = os.path.expanduser(stub_python or DEFAULT_STUB_PYTHON)
        self.stub_script = stub_script or os.path.join(self.repo_root, STUB_SCRIPT_REL)
        self.backends = {k: dict(v) for k, v in BACKENDS.items()}
        for k, b in self.backends.items():
            b["script"] = (scripts or {}).get(k) or os.path.join(self.repo_root, b["script"])
            # the start scripts read the same env vars (GROOT_UNIT / GROOT_PORT, TURBOVLA_UNIT / TURBOVLA_PORT): a hub started with them set (a second
            # instance that must not collide with terminal use or other users' servers) uses the same unit name and port as the script it runs
            if os.environ.get(b["unit_env"]):
                b["unit"] = os.environ[b["unit_env"]]
            pv = os.environ.get(b["unit_env"].replace("_UNIT", "_PORT"), "")
            if pv.isdigit() and 1024 <= int(pv) <= 65535:
                b["port"] = int(pv)
            if units and units.get(k):
                b["unit"] = units[k]
            if gpu_need_mib and k in gpu_need_mib:
                b["gpu_need_mib"] = gpu_need_mib[k]
        self.stub_port_factory = stub_port_factory
        self.jobs = JobRegistry(kinds=("model_load",), kill_grace_s=kill_grace_s)
        self.stub = ManagedProcess("model-stub", kill_grace_s=kill_grace_s)
        self.busy: Callable[[], bool] = lambda: False        # a later stage: True while a model run uses the server -> unload refused
        self.outside_blocker: Callable[[], Optional[str]] = lambda: None   # a sentence while a hub script run / robot job / model run is active (stop_outside refused)
        self._lock = threading.Lock()                        # short: _own / _failed / caches
        self._status_lock = threading.Lock()                 # one status computation at a time
        self._op = threading.Lock()                          # one load / unload at a time
        self._own: Optional[dict] = None
        self._failed: Optional[dict] = None
        self._unit_cache: Dict[str, Tuple[float, dict]] = {}
        self._gpu_cache: Tuple[float, Dict[int, int]] = (0.0, {})
        self._foreign_cache: Dict[str, dict] = {}            # backend -> {"pid", "identity", "model", "step", "answers", ...} of the server started elsewhere
        self._closing = False
        self._adopt_checked = False

    # ------------------------------------------------------------------------------------------------ helpers
    @property
    def record_path(self) -> str:
        return os.path.join(self.store_dir, "model_server.json")

    def _write_record(self, own: dict) -> None:
        rec = {k: own.get(k) for k in ("backend", "unit", "pid", "started_epoch", "model", "profile", "checkpoint", "checkpoint_source", "step")}
        rec["hub_pid"] = os.getpid()
        try:
            os.makedirs(self.store_dir, exist_ok=True)
            tmp = self.record_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(rec, f)
            os.replace(tmp, self.record_path)
        except OSError:
            pass

    def _read_record(self) -> Optional[dict]:
        try:
            with open(self.record_path, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return None
        return d if isinstance(d, dict) else None

    def _clear_record(self) -> None:
        try:
            os.remove(self.record_path)
        except OSError:
            pass

    def stop_command(self, backend: str) -> str:
        return f"systemctl --user stop {self.backends[backend]['unit']}"

    def _unit(self, backend: str, fresh: bool = False) -> dict:
        """{"known", "active", "state", "pid"} of the backend's systemd user unit (read only)."""
        t = self.now()
        with self._lock:
            c = self._unit_cache.get(backend)
        if c and not fresh and t - c[0] < UNIT_TTL_S:
            return c[1]
        unit = self.backends[backend]["unit"]
        rc, out = self.runner(["systemctl", "--user", "show", "-p", "ActiveState", "-p", "MainPID", unit], 6.0)
        kv = dict(ln.split("=", 1) for ln in (out or "").splitlines() if "=" in ln)
        if rc != 0 or "ActiveState" not in kv:
            info = {"known": False, "active": False, "state": "unknown", "pid": None}
        else:
            st = kv["ActiveState"].strip()
            try:
                pid = int(kv.get("MainPID", "0")) or None
            except ValueError:
                pid = None
            info = {"known": True, "active": st in ("active", "activating", "reloading"), "state": st, "pid": pid}
        with self._lock:
            self._unit_cache[backend] = (t, info)
        return info

    def _drop_unit_cache(self) -> None:
        with self._lock:
            self._unit_cache.clear()

    def _env(self, backend: str) -> dict:
        b = self.backends[backend]
        e = {b["unit_env"]: b["unit"], b["unit_env"].replace("_UNIT", "_PORT"): str(b["port"])}   # the start script and this manager must agree on unit name and port
        if backend == "groot":
            e["GROOT_READY_TIMEOUT_S"] = str(int(b.get("ready_timeout_s", GROOT_READY_TIMEOUT_S)))
        return e

    def _script_call(self, backend: str, *args: str, timeout: float = 15.0) -> Tuple[int, str]:
        return self.runner([self.backends[backend]["script"], *args], timeout, self._env(backend))

    def _log_tail(self, backend: str, n: int) -> List[str]:
        rc, out = self._script_call(backend, "logs", timeout=8.0)
        return _clean_lines(out, n)

    def _identity(self, backend: str) -> dict:
        if backend == "groot":
            rc, out = self._script_call("groot", "info", timeout=15.0)
            if rc != 0 or "{" not in out:
                return {}
            try:
                d = json.loads(out[out.index("{"):])
            except ValueError:
                return {}
            mp = d.get("model_path") if isinstance(d, dict) else None
            if not isinstance(mp, str) or not mp:
                return {}
            return groot_identity(mp)
        if backend != "turbovla":
            return {}
        rc, out = self._script_call("turbovla", "info", timeout=15.0)
        if rc != 0:
            return {}
        try:
            d = json.loads(out[out.index("{"):])
        except ValueError:
            return {}
        if not isinstance(d, dict):
            return {}
        return {k: d.get(k) for k in ("checkpoint_sha256", "arm_channels", "language", "arm") if d.get(k) is not None}

    def _gpu_free_mib(self) -> Optional[int]:
        rc, out = self.runner(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], 8.0)
        if rc != 0:
            return None
        for ln in (out or "").splitlines():
            try:
                return int(float(ln.strip().split()[0]))
            except (ValueError, IndexError):
                continue
        return None

    def _gpu_used(self, pid: Optional[int]) -> Optional[int]:
        if not pid:
            return None
        t = self.now()
        with self._lock:
            ts, table = self._gpu_cache
        if t - ts >= GPU_TTL_S or ts == 0.0:
            rc, out = self.runner(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], 8.0)
            table = {}
            if rc == 0:
                for ln in (out or "").splitlines():
                    parts = [x.strip() for x in ln.split(",")]
                    if len(parts) == 2:
                        try:
                            table[int(parts[0])] = int(float(parts[1]))
                        except ValueError:
                            pass
            with self._lock:
                self._gpu_cache = (t, table)
        return table.get(pid)

    # ---------------------------------------------------------------------------------------------- validation
    def _model(self, model_id) -> dict:
        if not isinstance(model_id, str) or not model_id or "\x00" in model_id:
            raise ModelServerError(400, "model must be a model id (string)")
        for m in self.catalog.list_models():
            if m["id"] == model_id:
                return m
        raise ModelServerError(404, f"unknown model {model_id!r}")

    def _resolve_profile(self, m: dict, profile, stub: bool, step=None) -> Tuple[Optional[str], Optional[str]]:
        """(profile name, GR00T checkpoint dir | None).  The profile must be one of the model's inference profiles; a path is refused.
        GR00T: ``step`` (an int, ``checkpoint-N``) picks the checkpoint; without it the highest step is loaded."""
        if step is not None and (isinstance(step, bool) or not isinstance(step, int)):
            raise ModelServerError(400, "step must be a whole number (the N of checkpoint-N)")
        profs = m.get("inference_profiles") or []
        if profile is not None and (not isinstance(profile, str) or not PROFILE_RE.match(profile)):
            raise ModelServerError(400, "profile must be a profile NAME (letters, digits, '.', '_', '-'), not a path")
        backend = m.get("backend")
        if backend in ("lerobot", "dit"):
            raise ModelServerError(400, "This kind of model runs from its own terminal script; the hub cannot run it yet.")
        if backend not in self.backends:
            raise ModelServerError(400, f"model {m['id']!r} has backend {backend!r}: nothing to load")
        if profile is not None and profile not in {p["name"] for p in profs}:
            raise ModelServerError(400, f"profile {profile!r} is not one of the inference profiles of model {m['id']!r}")
        ckpt = None
        if backend == "turbovla" and not stub:
            if profile is None or not any(p["name"] == profile and p.get("kind") == "profile" for p in profs):
                raise ModelServerError(400, "a TurboVLA model needs one of its server profiles (kind 'profile')")
        if backend == "groot" and not stub:
            steps = m.get("steps") or []
            if step is not None:
                cand = [x for x in steps if x.get("step") == step]
                if not cand:
                    raise ModelServerError(400, f"model {m['id']!r} has no checkpoint-{step} (steps on disk: {[x.get('step') for x in steps]})")
                if len(cand) > 1:
                    raise ModelServerError(409, f"checkpoint-{step} of model {m['id']!r} exists in several variants ({[x.get('variant') for x in cand]}): ambiguous")
                ckpt = cand[0].get("path")
            else:
                best = max((x.get("step") or 0 for x in steps), default=None)
                ckpt = next((x.get("path") for x in reversed(steps) if (x.get("step") or 0) == best), None) if steps else None
            if not ckpt or not os.path.isdir(ckpt):
                raise ModelServerError(409, f"checkpoint of model {m['id']!r} not found on disk")
        return profile, ckpt

    # ----------------------------------------------------------------------------------------------------- load
    def load(self, model_id, profile=None, stub=False, step=None) -> dict:
        if not isinstance(stub, bool):
            raise ModelServerError(400, "stub must be true or false")
        m = self._model(model_id)
        profile, ckpt = self._resolve_profile(m, profile, stub, step)
        if not self._op.acquire(blocking=False):
            raise ModelServerError(409, "another load / unload is in progress")
        try:
            return self._load_locked(m, profile, ckpt, stub)
        finally:
            self._op.release()

    def _refuse_if_running(self) -> None:
        with self._status_lock:
            self._adopt()
            self._refresh_own()                           # a server that died since the last poll must not block the next load
        with self._lock:
            own = self._own
        if own is not None:
            raise ModelServerError(409, f"a model server is already {('loading' if not own.get('ready') else 'loaded')} "
                                        f"({own.get('model')}); unload it first")
        for k, b in self.backends.items():
            u = self._unit(k, fresh=True)
            if not u["known"]:
                raise ModelServerError(409, f"cannot read the state of {b['unit']} (systemctl --user failed): refusing to start "
                                            "a second server blindly")
            if u["active"]:
                raise ModelServerError(409, f"a {b['label']} server ({b['unit']}) is already running and was not started by this hub; "
                                            f"use \"Stop this server\" on the page first (or in a terminal: {self.stop_command(k)})")

    def _load_locked(self, m: dict, profile, ckpt, stub: bool) -> dict:
        warnings = []
        if ckpt and not stub:
            cj = self.copies.copying()
            if cj and cj.get("model_id") == m["id"] and os.path.normpath(cj.get("source") or "") == os.path.normpath(ckpt):
                eta = (self.copies.job_status() or {}).get("eta_s")
                raise ModelServerError(409, f"a copy of this model step is being made on this computer right now: wait for the copy to finish"
                                            f"{f' (about {max(1, round(eta / 60))} min left)' if eta else ''}, or cancel it, then load")
        self._refuse_if_running()
        backend = "stub" if stub else m["backend"]
        if not stub:
            need = self.backends[backend]["gpu_need_mib"]
            free = self._gpu_free_mib()
            if free is None:
                warnings.append("nvidia-smi gave no answer: GPU memory was not checked")
            elif free < need:
                raise ModelServerError(409, f"not enough free GPU memory: {free} MiB free, the {self.backends[backend]['label']} server "
                                            f"needs about {need} MiB; free GPU memory first (another process holds it)")
        with self._lock:
            self._failed = None
        if stub:
            self._start_stub(m, profile)
        else:
            local = self.copies.find_valid(m["id"], ckpt) if (ckpt and backend == "groot") else None
            self._start_real(m, backend, profile, local["path"] if local and local.get("path") else ckpt, source=ckpt)
        return {"ok": True, "message": ("stub policy server starting" if stub else f"loading started ({self.backends[backend]['label']}"
                                        f" server, this takes minutes)"), "warnings": warnings, "server": self.status()}

    def _start_stub(self, m: dict, profile) -> None:
        if not os.path.isfile(self.stub_python) or not os.access(self.stub_python, os.X_OK):
            raise ModelServerError(409, f"client venv python not found: {self.stub_python}")
        if not os.path.isfile(self.stub_script):
            raise ModelServerError(409, f"stub_policy_server.py not found: {self.stub_script}")
        port = self.stub_port_factory()
        cmd = [self.stub_python, self.stub_script, "--backend", m["backend"], "--mode", "good", "--port", str(port)]
        if m["backend"] == "turbovla" and m.get("arm") in ("left", "right"):
            cmd += ["--tv-arm-channels", "0,6" if m["arm"] == "left" else "7,13"]
        cmd += self._stub_identity_args(m)
        with self._lock:
            self.stub.start(cmd)
            self._own = {"backend": "stub", "stub": True, "unit": None, "model": m["id"], "profile": profile, "checkpoint": None,
                         "started_epoch": self.now(), "pid": self.stub.runner.pid if self.stub.runner else None, "port": port,
                         "ready": False, "identity": {}, "via": "hub"}

    def _stub_identity_args(self, m: dict) -> List[str]:
        """Make the stub look like the model it stands for, from the model's first linked rollout config: the pinned checkpoint sha and the
        language (TurboVLA modality cross-check) and a walk target in the middle of the training range (so that a model run with the stub
        passes the range gates).  Anything unreadable: no extra arguments (the stub keeps its defaults)."""
        try:
            import yaml
            rc = next((p for p in m.get("inference_profiles") or [] if p.get("kind") == "rollout_config" and p.get("file")), None)
            if rc is None:
                return []
            with open(rc["file"], "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            out: List[str] = []
            if m.get("backend") == "turbovla":
                sha = (cfg.get("server") or {}).get("expect_checkpoint_sha256")
                lang = (cfg.get("model") or {}).get("language") or cfg.get("instruction")
                if isinstance(sha, str) and len(sha) == 64:
                    out += ["--tv-sha", sha]
                if isinstance(lang, str) and lang:
                    out += ["--tv-language", lang]
            if m.get("backend") == "groot":              # the stub looks like the checkpoint: its video keys / size, and the EEF modality of an EEF model
                keys = sorted((cfg.get("cameras") or {}).keys())
                vs = (cfg.get("model") or {}).get("video_size")
                if keys:
                    out += ["--obs-video-keys", ",".join(keys), "--video-keys", ",".join(keys)]
                if isinstance(vs, list) and len(vs) == 2:
                    out += ["--video-size", f"{int(vs[0])}x{int(vs[1])}"]
                if isinstance((cfg.get("model") or {}).get("eef"), dict):
                    out += ["--eef", "--delta-stride", "2"]
            tr = cfg.get("training_range") or {}
            lo, hi = tr.get("min"), tr.get("max")
            if isinstance(lo, list) and isinstance(hi, list) and len(lo) == len(hi) == 6:
                out.append("--target=" + ",".join(f"{(float(a) + float(b)) / 2:.4f}" for a, b in zip(lo, hi)))
            return out
        except Exception:                                     # noqa: BLE001 - a stub with its defaults is still a stub
            return []

    def _start_real(self, m: dict, backend: str, profile, ckpt, source=None) -> None:
        """``ckpt`` = the GR00T directory the server is started with (a local copy or the drive path), ``source`` = the catalog path of that step."""
        source = source or ckpt
        b = self.backends[backend]
        if not os.path.isfile(b["script"]):
            raise ModelServerError(409, f"start script not found: {b['script']}")
        cmd = [b["script"], "start"] + (["--profile", profile] if backend == "turbovla" else ["--checkpoint", ckpt])
        mstep = next((x.get("step") for x in (m.get("steps") or []) if x.get("path") == source), None) if backend == "groot" else None
        own = {"backend": backend, "stub": False, "unit": b["unit"], "model": m["id"], "profile": profile, "checkpoint": ckpt, "checkpoint_source": source, "step": mstep,
               "started_epoch": self.now(), "pid": None, "port": b["port"], "ready": False, "identity": {}, "via": "hub"}
        with self._lock:                                  # on_finish waits for this lock: own exists before the job can end
            try:
                self.jobs.start("model_load", cmd, label=f"Load {m['id']}", params={"model": m["id"], "profile": profile},
                                env=self._env(backend), on_finish=lambda job, rc: self._load_finished(job, rc, backend))
            except JobBusy:
                raise ModelServerError(409, "a model load is still running")
            self._own = own
            self._write_record(own)
        self._drop_unit_cache()

    def _load_finished(self, job, rc: int, backend: str) -> None:
        with self._lock:
            own = self._own
        if self._closing or own is None or own.get("backend") != backend:
            return
        try:
            if job.runner.terminated:                     # cancelled: the hub started this server, so it stops it
                self._stop_own_unit(backend, own)
                self._forget_own()
                return
            if rc == 0:
                u = self._unit(backend, fresh=True)
                known_pid = own.get("pid")
                if not u["active"]:
                    raise RuntimeError("the start script finished but the server unit is not running")
                if known_pid and u["pid"] and known_pid != u["pid"]:
                    self._forget_own()                    # not the process this load started: never touch it (shows as foreign)
                    return
                ident = self._identity(backend)
                if backend == "groot" and ident.get("checkpoint") and own.get("checkpoint") \
                        and ident["checkpoint"] != os.path.realpath(own["checkpoint"]):
                    # `start_server.sh start` answers "already running" and exits 0 when a unit of that name exists: the unit that answers is
                    # somebody else's and runs another checkpoint.  Never used, never touched.
                    self._forget_own()
                    with self._lock:
                        self._failed = {"backend": backend, "model": own.get("model"), "profile": own.get("profile"),
                                        "reason": (f"the {self.backends[backend]['unit']} server runs {ident['checkpoint']}, not the requested "
                                                   f"{os.path.realpath(own['checkpoint'])}: it was not started by this load and is left alone")[:300],
                                        "log_tail": [], "epoch": self.now()}
                    return
                with self._lock:
                    own["pid"] = u["pid"] or known_pid
                    own["identity"], own["ready"] = ident, True
                    self._write_record(own)
                return
            tail = _clean_lines("\n".join(job.runner.tail_lines()), LOG_TAIL_FAILED)
            logs = self._log_tail(backend, LOG_TAIL_FAILED)
            reason = tail[-1] if tail else f"the start script exited with code {rc}"
            self._stop_own_unit(backend, own)
            self._forget_own()
            with self._lock:
                self._failed = {"backend": backend, "model": own.get("model"), "profile": own.get("profile"), "reason": reason[:300],
                                "log_tail": logs or tail, "epoch": self.now()}
        except Exception as e:  # noqa: BLE001
            self._stop_own_unit(backend, own)
            self._forget_own()
            with self._lock:
                self._failed = {"backend": backend, "model": own.get("model"), "profile": own.get("profile"),
                                "reason": f"finishing the load failed: {e}"[:300], "log_tail": [], "epoch": self.now()}

    def _forget_own(self) -> None:
        with self._lock:
            self._own = None
        self._clear_record()
        self._drop_unit_cache()

    def _stop_own_unit(self, backend: str, own: Optional[dict]) -> Tuple[bool, str]:
        """Stop the unit only when it can still be the server this hub started: a unit whose MainPID differs from the one
        recorded for our load is somebody else's (started in between) and is never touched; it then shows as foreign."""
        u = self._unit(backend, fresh=True)
        if u["active"] and own and own.get("pid") and u["pid"] and own["pid"] != u["pid"]:
            return False, "the running unit is not the server this hub started; left alone"
        return self._stop_unit(backend)

    def _stop_unit(self, backend: str) -> Tuple[bool, str]:
        unit = self.backends[backend]["unit"]
        rc, out = self.runner(["systemctl", "--user", "stop", unit], STOP_TIMEOUT_S)
        self._drop_unit_cache()
        u = self._unit(backend, fresh=True)
        ok = u["known"] and not u["active"]
        return ok, (out or "").strip()

    # --------------------------------------------------------------------------------------------------- unload
    def unload(self) -> dict:
        if not self._op.acquire(blocking=False):
            raise ModelServerError(409, "another load / unload is in progress")
        try:
            return self._unload_locked()
        finally:
            self._op.release()

    def _unload_locked(self) -> dict:
        with self._lock:
            own, failed = self._own, self._failed
        if own is None:
            if failed is not None:
                with self._lock:
                    self._failed = None
                return {"ok": True, "message": "failure message dismissed", "server": self.status()}
            foreign = self.status().get("foreign") or []
            if foreign:
                f = foreign[0]
                raise ModelServerError(409, f"the {f['unit']} server was not started by this hub: use \"Stop this server\" (it asks first) or stop it "
                                            f"in a terminal: {f['stop_command']}")
            raise ModelServerError(409, "no model server is loaded")
        if self.busy():
            raise ModelServerError(409, "the model is in use by a run: stop the run first")
        if own.get("stub"):
            own["stopping"] = True
            self.stub.stop(3.0)
            with self._lock:
                self._own = None
            return {"ok": True, "message": "stub policy server stopped", "server": self.status()}
        backend = own["backend"]
        if not own.get("ready") and self.jobs.running("model_load"):
            self.jobs.cancel("model_load")                 # the finish hook stops the unit
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                with self._lock:
                    gone = self._own is None
                if gone and not self.jobs.running("model_load"):
                    break
                time.sleep(0.05)
            with self._lock:
                still = self._own is not None
            if still:
                raise ModelServerError(500, "the load could not be cancelled in time; try again")
            return {"ok": True, "message": "loading cancelled, server stopped", "server": self.status()}
        own["stopping"] = True          # an unload the hub performs itself: the status poll must not read the unit going away as "died by itself"
        try:
            ok, out = self._stop_own_unit(backend, own)
        except Exception:
            own.pop("stopping", None)
            raise
        if not ok:
            own.pop("stopping", None)
            raise ModelServerError(500, f"could not stop {self.backends[backend]['unit']}: {out[:200] or 'still active'}")
        self._forget_own()
        with self._lock:
            self._failed = None         # nothing a concurrent poll saw while the unit was going away survives a clean unload
        return {"ok": True, "message": f"{self.backends[backend]['label']} server stopped", "server": self.status()}

    # ------------------------------------------------------------------------------------- stop a server started outside
    def stop_outside(self, backend, pid) -> dict:
        """The one explicit way to stop a server this hub did not start (the page asks the operator first).  Stops the backend's own configured
        systemd unit, nothing else, and only when ALL hold; otherwise a 409 with one plain sentence:
          * the status is ``foreign`` for that backend, the unit is active and its MainPID (read fresh) equals ``pid`` (a stale page can not
            stop a newer server);
          * no hub model load is running, no hub script run, robot job or model run is active;
          * no terminal inference script of this user is running (read-only /proc scan; that process is never signalled).
        Afterwards the status is ``idle`` (the foreign cache of the backend is cleared)."""
        if backend not in self.backends:
            raise ModelServerError(400, f"backend must be one of {sorted(self.backends)}")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ModelServerError(400, "pid must be the process id shown on the page (a whole number)")
        if not self._op.acquire(blocking=False):
            raise ModelServerError(409, "another load / unload is in progress")
        try:
            return self._stop_outside_locked(backend, pid)
        finally:
            self._op.release()

    def _stop_outside_locked(self, backend: str, pid: int) -> dict:
        b = self.backends[backend]
        with self._lock:
            own = self._own
        if self.jobs.running("model_load") or (own is not None and not own.get("ready")):
            raise ModelServerError(409, "a model load of this hub is running: cancel it first")
        if own is not None and own.get("backend") == backend:
            raise ModelServerError(409, f"the {b['unit']} server was started by this hub: use Unload, not Stop this server")
        why = self.outside_blocker()
        if why:
            raise ModelServerError(409, why)
        if self.busy():
            raise ModelServerError(409, "the model is in use by a run: stop the run first")
        fe = next((f for f in (self.status().get("foreign") or []) if f.get("backend") == backend), None)
        if fe is None:
            raise ModelServerError(409, f"no {b['label']} server started outside the hub is running (the page is out of date)")
        self._check_unit_pid(backend, pid)
        clients = find_terminal_clients(self.proc_root)
        if clients:
            raise ModelServerError(409, f"a terminal inference script is running (pid {clients[0]['pid']}): stop it first (Ctrl+C in its terminal)")
        self._check_unit_pid(backend, pid)                    # read fresh once more, right before the stop
        ok, out = self._stop_unit(backend)
        with self._lock:
            self._foreign_cache.pop(backend, None)
            self._failed = None
        self._drop_unit_cache()
        if not ok:
            raise ModelServerError(500, f"could not stop {b['unit']}: {out[:200] or 'still active'}")
        return {"ok": True, "message": f"{b['label']} server stopped ({b['unit']}, pid {pid})", "server": self.status()}

    def _check_unit_pid(self, backend: str, pid: int) -> None:
        b = self.backends[backend]
        u = self._unit(backend, fresh=True)
        if not u["known"]:
            raise ModelServerError(409, f"cannot read the state of {b['unit']} (systemctl --user failed): nothing is stopped")
        if not u["active"]:
            raise ModelServerError(409, f"the {b['unit']} server is not running any more (the page is out of date)")
        if u["pid"] != pid:
            raise ModelServerError(409, f"the {b['unit']} server is now pid {u['pid']}, not pid {pid}: it was restarted, so the page is out of date; "
                                        "look at the page again before stopping it")

    # ---------------------------------------------------------------------------------------------------- status
    def _adopt(self) -> None:
        """Once per process: a running unit whose MainPID equals the stored record's belongs to this hub (it survived a restart)."""
        with self._lock:
            if self._adopt_checked or self._own is not None:
                return
            self._adopt_checked = True
        rec = self._read_record()
        if not rec or rec.get("backend") not in self.backends:
            return
        backend = rec["backend"]
        u = self._unit(backend, fresh=True)
        if not (u["active"] and u["pid"] and rec.get("unit") == self.backends[backend]["unit"] and rec.get("pid") == u["pid"]):
            return
        own = {"backend": backend, "stub": False, "unit": rec["unit"], "model": rec.get("model"), "profile": rec.get("profile"),
               "checkpoint": rec.get("checkpoint"), "checkpoint_source": rec.get("checkpoint_source") or rec.get("checkpoint"),
               "step": rec.get("step"), "started_epoch": rec.get("started_epoch") or self.now(), "pid": u["pid"],
               "port": self.backends[backend]["port"], "ready": False, "identity": {}, "via": "adopted", "ping_t": 0.0}
        with self._lock:
            self._own = own

    def _refresh_own(self) -> None:
        with self._lock:
            own = self._own
        if own is None:
            return
        if own.get("stub"):
            if not self.stub.alive():
                r = self.stub.runner
                tail = _clean_lines("\n".join(r.tail_lines()), LOG_TAIL_FAILED) if r else []
                with self._lock:
                    if self._own is own:
                        self._own = None
                        if not own.get("stopping"):
                            self._failed = {"backend": "stub", "model": own["model"], "profile": own.get("profile"),
                                            "reason": ("the stub policy server stopped: " + (tail[-1] if tail else "no output"))[:300],
                                            "log_tail": tail, "epoch": self.now()}
            elif not own.get("ready") and port_open(own["port"]):
                with self._lock:
                    own["ready"] = True
                    own["identity"] = {"stub": True}
            return
        backend = own["backend"]
        u = self._unit(backend)
        if u["active"] and own.get("pid") is None and u["pid"]:
            with self._lock:
                own["pid"] = u["pid"]
                self._write_record(own)
        job_running = self.jobs.running("model_load")
        if own.get("ready"):
            if own.get("stopping"):                          # the hub's own unload is stopping the unit right now
                return
            if u["known"] and u["active"] and own.get("pid") and u["pid"] and u["pid"] != own["pid"]:
                # the unit is active but it is ANOTHER process than the one this hub started (stopped and started again from a terminal, same
                # unit name): not this hub's server any more.  Forget it (never stop it); it shows as started elsewhere, with what it runs.
                self._forget_own()
                with self._lock:
                    self._failed = {"backend": backend, "model": own.get("model"), "profile": own.get("profile"),
                                    "reason": (f"the {self.backends[backend]['unit']} server this hub loaded ({own.get('model')}, pid {own['pid']}) is gone: "
                                               f"the unit was restarted outside the hub (now pid {u['pid']})"),
                                    "log_tail": [], "epoch": self.now()}
                return
            if u["known"] and not u["active"]:               # died by itself (or was stopped in a terminal)
                self._forget_own()
                with self._lock:
                    self._failed = {"backend": backend, "model": own.get("model"), "profile": own.get("profile"),
                                    "reason": f"the {self.backends[backend]['unit']} server is no longer running",
                                    "log_tail": [], "epoch": self.now()}
            return
        if job_running:
            return
        # adopted while loading (hub restarted during the load): wait for the server to answer
        if u["known"] and u["active"] and own.get("pid") and u["pid"] and u["pid"] != own["pid"]:
            self._forget_own()                               # another process behind the unit than the one we adopted: foreign
            return
        if u["known"] and not u["active"]:
            logs = self._log_tail(backend, LOG_TAIL_FAILED)
            self._forget_own()
            with self._lock:
                self._failed = {"backend": backend, "model": own.get("model"), "profile": own.get("profile"),
                                "reason": f"the {self.backends[backend]['unit']} server stopped during loading", "log_tail": logs,
                                "epoch": self.now()}
            return
        t = self.now()
        if t - own.get("ping_t", 0.0) >= PING_EVERY_S:
            own["ping_t"] = t
            rc, _ = self._script_call(backend, "ping", timeout=12.0)
            if rc == 0:
                ident = self._identity(backend)
                if backend == "groot" and ident.get("checkpoint") and own.get("checkpoint") and ident["checkpoint"] != os.path.realpath(own["checkpoint"]):
                    self._forget_own()                    # an adopted unit that runs another checkpoint than the record says: not ours (foreign)
                    return
                with self._lock:
                    own["identity"], own["ready"] = ident, True

    def _resolve_checkpoint(self, checkpoint: Optional[str]) -> dict:
        """What a checkpoint directory is in the catalog: {"model", "step", "source", "local"}.  A catalog step path gives ``local`` None; a path
        inside a local-copy location counts as model X step N only when ``find_valid`` says it is the valid copy of X's step N.  Otherwise all None."""
        none = {"model": None, "step": None, "source": None, "local": None}
        if not checkpoint:
            return none
        real = os.path.realpath(checkpoint)
        try:
            # NEVER build the catalog here: this runs on the status call (the IOLoop thread) and a build on a busy drive takes minutes.  Without a
            # catalog state yet the checkpoint is "not resolved yet" (pending) and the background build started by the accessor fills it in.
            peek = getattr(self.catalog, "peek_models", None)
            models = peek() if peek is not None else self.catalog.list_models()
        except Exception:  # noqa: BLE001
            return none
        if models is None:
            return dict(none, pending=True)
        for m in models:
            for x in m.get("steps") or []:
                p = x.get("path")
                if p and os.path.realpath(p) == real:
                    return {"model": m.get("id"), "step": x.get("step"), "source": p, "local": None}
        rec = self.copies.of_local_path(real)
        if rec is None:
            return none
        mid, _name, src = rec
        for m in models:
            if m.get("id") != mid:
                continue
            for x in m.get("steps") or []:
                p = x.get("path")
                if p and os.path.realpath(p) == os.path.realpath(src):
                    fv = self.copies.find_valid(mid, p)
                    if fv.get("path") and os.path.realpath(fv["path"]) == real:
                        return {"model": mid, "step": x.get("step"), "source": p, "local": real}
        return none

    def _model_of_checkpoint(self, checkpoint: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
        """(catalog model id, step) whose checkpoint directory is ``checkpoint`` (real path compare), or whose VALID local copy it is;
        (None, None) when it is neither."""
        r = self._resolve_checkpoint(checkpoint)
        return r["model"], r["step"]

    def _foreign_info(self, backend: str, pid: Optional[int]) -> dict:
        """What a server started outside the hub runs and whether it answers: ``identity`` (the checkpoint the process really got, GR00T:
        from ``start_server.sh info``), ``model`` / ``step`` (catalog model, or None), ``answers`` (ping).  Cached per MainPID: the identity is
        asked once (again after a few seconds while it could not be read), a positive ping is kept, a negative one is asked again at most
        every PING_EVERY_S."""
        t = self.now()
        with self._lock:
            c = self._foreign_cache.get(backend)
            if c is None or c["pid"] != pid:
                c = {"pid": pid, "identity": None, "id_t": 0.0, "model": None, "step": None, "local": None, "answers": False, "ping_t": 0.0}
                self._foreign_cache[backend] = c
        if backend == "groot" and not c["identity"] and t - c["id_t"] >= PING_EVERY_S:
            c["id_t"] = t
            ident = self._identity("groot")
            if ident:
                r = self._resolve_checkpoint(ident.get("checkpoint"))
                c["model"], c["step"], c["local"] = r["model"], r["step"], r["local"]
                c["pending"] = bool(r.get("pending"))              # no catalog yet: asked again below until the background build is there
                if r["local"]:            # a server started from a copy: report the CATALOG path (script_run._foreign_match compares it), keep the real one
                    ident = dict(ident, checkpoint=r["source"], checkpoint_local=r["local"])
                c["identity"] = ident
        elif c.get("pending") and c["identity"]:                   # the identity is known, the catalog was not: resolve again (cheap, non-blocking)
            ck = c["identity"].get("checkpoint")
            r = self._resolve_checkpoint(ck)
            if not r.get("pending"):
                c["pending"] = False
                c["model"], c["step"], c["local"] = r["model"], r["step"], r["local"]
                if r["local"]:
                    c["identity"] = dict(c["identity"], checkpoint=r["source"], checkpoint_local=r["local"])
        if not c["answers"] and t - c["ping_t"] >= PING_EVERY_S:
            c["ping_t"] = t
            rc, _ = self._script_call(backend, "ping", timeout=8.0)
            c["answers"] = rc == 0
        out = {"identity": dict(c["identity"] or {}), "model": c["model"], "step": c["step"], "answers": bool(c["answers"])}
        if c.get("local"):
            out["checkpoint_local"] = c["local"]
        return out

    def status(self, model=None) -> dict:
        """The server state; with ``model`` (a catalog model id) also ``copies``: what the page needs for "On this computer" (see copies_status)."""
        out = self._status()
        if isinstance(model, str) and model:
            out["copies"] = self.copies_status(model)
        return out

    def _status(self) -> dict:
        with self._status_lock:
            self._adopt()
            self._refresh_own()
            now = self.now()
            with self._lock:
                own, failed = self._own, self._failed
            foreign = []
            for k, b in self.backends.items():
                if own is not None and own.get("backend") == k:
                    continue
                u = self._unit(k)
                if u["active"]:
                    fe = {"backend": k, "label": b["label"], "unit": b["unit"], "pid": u["pid"], "port": b["port"],
                          "stop_command": self.stop_command(k)}
                    fe.update(self._foreign_info(k, u["pid"]))
                    foreign.append(fe)
            out = {"state": "idle", "backend": None, "model": None, "profile": None, "stub": False, "unit": None, "pid": None,
                   "port": None, "started_epoch": None, "elapsed_s": None, "log_tail": [], "gpu_mib": None, "identity": {},
                   "reason": None, "foreign": foreign, "can_unload": False, "busy": False, "epoch": now}
            if own is not None:
                ready = bool(own.get("ready"))
                out.update(state="ready" if ready else "loading", backend=own["backend"], model=own["model"], profile=own.get("profile"),
                           stub=bool(own.get("stub")), unit=own.get("unit"), pid=own.get("pid"), port=own.get("port"),
                           started_epoch=own.get("started_epoch"), identity=dict(own.get("identity") or {}), can_unload=True,
                           busy=bool(self.busy()))
                out["elapsed_s"] = round(max(0.0, now - (own.get("started_epoch") or now)), 1)
                if not own.get("stub"):
                    out["checkpoint"], out["step"] = own.get("checkpoint"), own.get("step")
                    src = own.get("checkpoint_source")
                    if src and own.get("checkpoint") and os.path.normpath(src) != os.path.normpath(own["checkpoint"]):
                        out["checkpoint_source"] = src
                        out["from_copy"] = self.copies.location_label(own["checkpoint"]) or "a copy on this computer"
                    else:
                        out["from_copy"] = None
                    if own["backend"] == "groot":
                        out["timeout_s"] = float(self.backends["groot"].get("ready_timeout_s", GROOT_READY_TIMEOUT_S))
                if own.get("stopping"):
                    out["stopping"] = True
                    out["can_unload"] = False
                if not ready:
                    if own.get("stub"):
                        r = self.stub.runner
                        out["log_tail"] = _clean_lines("\n".join(r.tail_lines()), LOG_TAIL_LOADING) if r else []
                    else:
                        out["log_tail"] = self._log_tail(own["backend"], LOG_TAIL_LOADING)
                    if own["backend"] == "groot":
                        out["phase"] = load_phase(out["log_tail"], out["elapsed_s"])
                        out["load_note"] = (f"loading for {int(out['elapsed_s'] // 60)} min {int(out['elapsed_s'] % 60):02d} s; a GR00T load takes 3 to 11 minutes "
                                            f"and is only called failed after {int(out['timeout_s'] // 60)} minutes without an answer")
                elif not own.get("stub"):
                    out["gpu_mib"] = self._gpu_used(own.get("pid"))
            elif foreign:
                out["state"] = "foreign"
                if failed is not None:                       # e.g. a load that found another checkpoint behind the unit: say why it was not used
                    out["reason"] = failed.get("reason")
            elif failed is not None:
                out.update(state="failed", backend=failed.get("backend"), model=failed.get("model"), profile=failed.get("profile"),
                           reason=failed.get("reason"), log_tail=list(failed.get("log_tail") or []), can_unload=True)
            return out

    # ------------------------------------------------------------------------------------------------ local copies
    def _groot_step(self, model_id, step) -> Tuple[dict, dict]:
        m = self._model(model_id)
        if m.get("backend") != "groot":
            raise ModelServerError(409, "only a GR00T model step can be kept as a copy on this computer")
        if isinstance(step, bool) or not isinstance(step, int):
            raise ModelServerError(400, "step must be a whole number (the N of checkpoint-N)")
        cand = [x for x in (m.get("steps") or []) if x.get("step") == step]
        if not cand:
            raise ModelServerError(400, f"model {model_id!r} has no checkpoint-{step}")
        if len(cand) > 1:
            raise ModelServerError(409, f"checkpoint-{step} of model {model_id!r} exists in several variants: ambiguous, no copy is made")
        return m, cand[0]

    def copies_status(self, model_id: str) -> dict:
        """For the page: {"enabled", "min_free_after_bytes", "locations": [...], "steps": {"<N>": {state, size_bytes, ...}}, "job"}.  Stat only."""
        cp = self.copies
        if not cp.enabled:
            return {"enabled": False}
        try:
            m = self._model(model_id)
        except ModelServerError:
            return {"enabled": False}
        if m.get("backend") != "groot":
            return {"enabled": False}
        job = cp.job_status()
        steps, seen = {}, {}
        for x in m.get("steps") or []:
            seen[x.get("step")] = seen.get(x.get("step"), 0) + 1
        for x in m.get("steps") or []:
            n, p = x.get("step"), x.get("path")
            if not isinstance(n, int) or not p or seen.get(n) != 1:
                continue
            fv = cp.find_valid(model_id, p)
            state = fv["state"]
            if job and job["state"] == "running" and job.get("model_id") == model_id and os.path.normpath(job["params"].get("source") or "") == os.path.normpath(p):
                state = "copying"
            steps[str(n)] = {"state": state, "size_bytes": cp.step_size(p) or x.get("size_bytes"), "location": fv.get("location"), "label": fv.get("label"),
                             "reason": fv.get("reason"), "created_iso": fv.get("created_iso"), "path": fv.get("path"), "folder": fv.get("folder"), "source": p}
        return {"enabled": True, "min_free_after_bytes": cp.min_free, "locations": [cp.location_state(loc) for loc in cp.locations],
                "steps": steps, "job": job}

    def _copy_blockers(self) -> None:
        with self._lock:
            own = self._own
        if self.jobs.running("model_load") or (own is not None and not own.get("ready") and not own.get("stub")):
            raise ModelServerError(409, "a model load of this hub is running: wait until it is loaded (or cancel it), then make the copy")
        why = self.outside_blocker()
        if why:
            raise ModelServerError(409, why)
        clients = find_terminal_clients(self.proc_root)
        if clients:
            raise ModelServerError(409, f"a terminal inference script is running (pid {clients[0]['pid']}): stop it first (Ctrl+C in its terminal)")

    def copy_start(self, model_id, step, location) -> dict:
        m, x = self._groot_step(model_id, step)
        if not self.copies.enabled:
            raise ModelServerError(409, "keeping model copies on this computer is not set up (config local_model_copies)")
        if not isinstance(location, str) or not location:
            raise ModelServerError(400, "location must be one of the places named on the page")
        if not self._op.acquire(blocking=False):
            raise ModelServerError(409, "another load / unload is in progress")
        try:
            self._copy_blockers()
            try:
                job = self.copies.start(model_id, step, x["path"], location)
            except CopyError as e:
                raise ModelServerError(e.status, e.message) from None
        finally:
            self._op.release()
        return {"ok": True, "message": f"copying {model_id} step {step} to this computer (low priority; it can be cancelled)", "job": job,
                "server": self.status(model_id)}

    def copy_cancel(self) -> dict:
        if not self.copies.cancel():
            raise ModelServerError(409, "no copy is running")
        return {"ok": True, "message": "copy cancelled; the half-made files are removed"}

    def copy_remove(self, model_id, step, location) -> dict:
        m, x = self._groot_step(model_id, step)
        if not self.copies.enabled:
            raise ModelServerError(409, "keeping model copies on this computer is not set up (config local_model_copies)")
        if not isinstance(location, str) or not location:
            raise ModelServerError(400, "location must be one of the places named on the page")
        if not self._op.acquire(blocking=False):
            raise ModelServerError(409, "another load / unload is in progress")
        try:
            cj = self.copies.copying()
            if cj and cj.get("model_id") == model_id and os.path.normpath(cj.get("source") or "") == os.path.normpath(x["path"]):
                raise ModelServerError(409, "this copy is being made right now: cancel the copy first")
            src = x["path"]
            with self._lock:
                own = self._own
            if own is not None and not own.get("stub") and self.copies.under_copy(own.get("checkpoint") or "", model_id, src):
                raise ModelServerError(409, "the model server of this hub runs from this copy: unload it first")
            for f in (self.status().get("foreign") or []):
                ident = f.get("identity") or {}
                if f.get("backend") != "groot":
                    continue
                if not ident.get("checkpoint") or self.copies.under_copy(ident.get("checkpoint_local") or ident["checkpoint"], model_id, src) \
                        or self.copies.under_copy(ident["checkpoint"], model_id, src):
                    raise ModelServerError(409, f"the {f.get('unit')} server started outside the hub "
                                                f"{'runs from this copy' if ident.get('checkpoint') else 'may run from this copy (what it runs could not be read)'}: stop it first")
            try:
                res = self.copies.remove(model_id, os.path.basename(os.path.normpath(src)), location)
            except CopyError as e:
                raise ModelServerError(e.status, e.message) from None
        finally:
            self._op.release()
        return {"ok": True, "message": f"the copy of {model_id} step {step} was removed; the model on the drive is untouched", "removed": res["removed"],
                "server": self.status(model_id)}

    # -------------------------------------------------------------------------------------------------- shutdown
    def shutdown(self, budget_s: float = 3.0) -> None:
        """Hub exit: the stub child is stopped; a real unit keeps running (adopted by the next hub through the record)."""
        self._closing = True
        with self._lock:
            own = self._own
        if own is not None and not own.get("stub") and own.get("pid") is None:
            u = self._unit(own["backend"], fresh=True)
            if u["active"] and u["pid"]:
                own["pid"] = u["pid"]
        if own is not None and not own.get("stub"):
            with self._lock:
                self._write_record(own)
        self.jobs.shutdown(budget_s)
        self.copies.shutdown(budget_s)
        self.stub.stop(budget_s)
