"""HTTP-facing side of the robot replay feature: validation of what a page may ask for, the one-controlling-page rule, and the
status document of ``GET /api/robot``.  The manager itself (vla_hub/robot/manager.py) knows nothing about HTTP.

Rules
  * A page may only send catalog ids (``dataset_id`` + ``episode`` or ``run_id``), ``target``, ``arm``, ``signal``, optional
    ``start_s`` / ``end_s`` and ``speed`` (0.05..1.0).  Paths come from the catalog; limit overrides, ``allow_faster`` and
    every other key are rejected.
  * Actions that start the stack or start / confirm motion (and plan) need the controlling page (``X-Page-Id``); ``abort`` and
    ``stop`` work from any page that has a valid token.  Control is claimed by the first page that polls ``GET /api/robot`` while
    nobody is active, and can be taken over (``take_control``; ``force`` when the holder is still active).
  * Page identity: page ids are issued by the server (``PageRegistry``, ``POST /api/robot/page``); an id the server did not issue
    counts as "no page id".  Any change of the controlling page (take-over, release, holder silent) calls
    ``manager.control_changed`` once.  While a job on a REAL target is active the controlling page must keep polling
    ``GET /api/robot``: ``watchdog_tick`` stops the job (software stop) when it was silent for more than REAL_PAGE_SILENCE_S.
  * Real motion: ``enable_real`` / ``disable_real`` go to the manager, which owns every safety decision; ``start`` / ``confirm``
    carry the enable ``epoch`` for a real target (required) and never for any other.  The manager refuses motion for any target
    with ``allow_motion: false`` and this module adds no way around that.
"""
import importlib.util
import json
import math
import os
import logging
import re
import secrets
import shutil
import threading
import time
from collections import OrderedDict
from typing import Callable, List, Optional, Tuple

from .catalog import Catalog
from .robot import script_run as SR
from .robot import real_stack as RS
from .robot.manager import ManagerRefused
from .util import jsonable

LOG = logging.getLogger("vla_hub")
ACTIONS = {
    "start_stack": ("target",),
    "stop_stack": ("target",),
    "plan": ("spec",),
    "start": ("spec", "epoch"),
    "confirm": ("step", "nonce", "epoch"),
    "abort": (),
    "take_control": ("force",),
    "release_control": (),
    "enable_real": ("target", "arm"),
    "disable_real": (),
    "start_policy": ("spec",),
    "policy_limits": ("spec",),
    "script_run_preview": ("spec",),
    "script_run_start": ("spec", "confirmed", "expect_digest"),
    "script_run_key": ("key",),
    "script_run_stop": (),
    "script_run_history": ("model_id",),
    "script_names_detect": ("target", "domain_id", "localhost_only", "model_id", "names", "force"),
    "start_real_stack": ("domain_id", "localhost_only"),
    "stop_real_stack": (),
}
NEEDS_CONTROL = {"start_stack", "stop_stack", "plan", "start", "confirm", "enable_real", "start_policy", "script_run_start", "script_run_key",
                 "start_real_stack", "stop_real_stack"}
SCRIPT_RUN_BUSY = "a script run is active (the colleague's terminal script): stop it first"
SPEC_KEYS = {"dataset_id", "run_id", "episode", "target", "arm", "signal", "start_s", "end_s", "speed"}
POLICY_SPEC_KEYS = {"model_id", "rollout_config", "mode", "target", "arm", "dataset_id", "episode", "time_limit_s", "camera_end"}
MOCK_ONLY_TEXT = "model runs are mock-only in this version"
SPEED_MIN, SPEED_MAX = 0.05, 1.0
RESULT_KEYS = ("standstill_verified", "time_to_standstill_s", "travel_after_stop_deg", "max_excursion_deg", "cancel_confirmed",
               "worst_plan_dev_deg", "real", "epoch")
PAGE_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
STEPS = ("confirm", "approach", "replay")
CONTROL_GRACE_S = 10.0
REAL_DOMAIN = "11"
REAL_PAGE_SILENCE_S = 5.0        # a controlling page silent for longer than this while a real job is active -> software stop
PAGE_IDS_KEPT = 200
ACTIVE_STATES = ("planning", "awaiting_confirm", "approach_wait", "approaching", "replay_wait", "replaying")


class ApiError(Exception):
    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status, self.message, self.extra = status, message, extra


def page_id_ok(pid: Optional[str]) -> bool:
    return bool(pid) and PAGE_ID_RE.match(pid) is not None


def ros_availability(env=None) -> Tuple[bool, Optional[str]]:
    """(available, reason).  The manager starts ``ros2`` and python children that import rclpy: both must exist in the server's
    environment (the run script sources ROS)."""
    env = os.environ if env is None else env
    if shutil.which("ros2", path=env.get("PATH")) is None:
        return False, ("ROS is not available in the server's environment: the `ros2` command is not on PATH. Source "
                       "/opt/ros/humble/setup.bash and <repo>/install/setup.bash before starting vla_hub (run_vla_hub.sh does). "
                       "Planning still works offline.")
    if importlib.util.find_spec("rclpy") is None:
        return False, ("ROS is not available in the server's environment: rclpy cannot be imported. Source "
                       "/opt/ros/humble/setup.bash and <repo>/install/setup.bash before starting vla_hub. Planning still works offline.")
    return True, None


class PageRegistry:
    """Page ids are issued by the server (one per page load, 128 random bits).  Only the last ``keep`` are remembered; an id the
    server did not issue (or has forgotten) is treated as "no page id"."""

    def __init__(self, keep: int = PAGE_IDS_KEPT):
        self.keep = keep
        self._ids: "OrderedDict[str, None]" = OrderedDict()
        self._lock = threading.Lock()

    def issue(self) -> str:
        pid = secrets.token_urlsafe(16)
        with self._lock:
            self._ids[pid] = None
            while len(self._ids) > self.keep:
                self._ids.popitem(last=False)
        return pid

    def known(self, pid: Optional[str]) -> bool:
        with self._lock:
            return isinstance(pid, str) and pid in self._ids


class ControlLock:
    """One controlling page at a time (the idea of dual_cut_ui.core, in small form).

    ``on_change(reason)`` is called (outside the lock) once per change of the controlling page: another page takes over, the
    holder releases control, or the holder was silent for longer than the grace time (reported once, by ``check_inactive`` or by
    the next call that notices it).  A page that claims control while nobody is active is not a change (the loss was reported)."""

    def __init__(self, grace_s: float = CONTROL_GRACE_S, clock: Callable[[], float] = time.monotonic,
                 on_change: Optional[Callable[[str], None]] = None):
        self.grace_s, self.clock, self.on_change = grace_s, clock, on_change
        self._holder: Optional[str] = None
        self._seen = 0.0
        self._lost = False                               # the silence of the current holder was already reported
        self._lock = threading.Lock()
        self.generation = 0                              # G1: bumped, INSIDE the lock, on every change of the controlling page

    def _active(self, now: float) -> bool:
        return self._holder is not None and now - self._seen <= self.grace_s

    def _note_lost(self, now: float, events: List[str]) -> None:
        if self._holder is not None and not self._active(now) and not self._lost:
            self._lost = True
            events.append("the controlling page stopped answering")

    def _fire(self, events: List[str]) -> None:
        cb = self.on_change
        for reason in events:
            if cb is None:
                continue
            try:
                cb(reason)
            except Exception:  # noqa: BLE001 - a failing hook must not break status polls; the manager logs its own problems
                LOG.exception("control_changed(%r) failed", reason)

    def touch(self, page_id: Optional[str]) -> None:
        """Called on every status poll: refreshes the holder, or lets a page claim control when nobody is active."""
        if not page_id_ok(page_id):
            return
        now = self.clock()
        events: List[str] = []
        with self._lock:
            if page_id == self._holder:
                self._note_lost(now, events)
                self._seen, self._lost = now, False
            elif not self._active(now):
                self._note_lost(now, events)
                self._holder, self._seen, self._lost = page_id, now, False
                self.generation += 1
        self._fire(events)

    def check_inactive(self) -> None:
        """Report (once) that the holder has been silent for longer than the grace time."""
        events: List[str] = []
        with self._lock:
            self._note_lost(self.clock(), events)
        self._fire(events)

    def last_seen(self) -> Tuple[Optional[str], float]:
        with self._lock:
            return self._holder, self._seen

    def is_controller(self, page_id: Optional[str]) -> bool:
        with self._lock:
            return page_id_ok(page_id) and page_id == self._holder

    def controller_generation(self, page_id: Optional[str]) -> Optional[int]:
        """The control generation if `page_id` is the controlling page right now (check and generation read under ONE lock), else None."""
        with self._lock:
            return self.generation if (page_id_ok(page_id) and page_id == self._holder) else None

    def generation_now(self) -> int:
        with self._lock:
            return self.generation

    def take(self, page_id: Optional[str], force: bool) -> str:
        if not page_id_ok(page_id):
            raise ApiError(400, "X-Page-Id header missing or malformed")
        now = self.clock()
        events: List[str] = []
        with self._lock:
            if self._holder == page_id:
                self._note_lost(now, events)
                self._seen, self._lost = now, False
                msg = "you already control the robot page"
            else:
                if self._active(now):
                    if not force:
                        raise ApiError(409, "another screen controls the robot page; take over from it?", needs_force=True)
                    events.append("another page took over control")
                else:
                    self._note_lost(now, events)
                self._holder, self._seen, self._lost = page_id, now, False
                self.generation += 1
                msg = "you control the robot page"
        self._fire(events)
        return msg

    def release(self, page_id: Optional[str]) -> None:
        events: List[str] = []
        with self._lock:
            if self._holder is not None and self._holder == page_id:
                self._holder, self._lost = None, False
                self.generation += 1
                events.append("the controlling page released control")
        self._fire(events)

    def info(self, page_id: Optional[str]) -> dict:
        now = self.clock()
        with self._lock:
            mine = page_id_ok(page_id) and page_id == self._holder
            return {"is_controller": mine, "other_active": self._holder is not None and not mine and self._active(now),
                    "holder_idle_s": None if self._holder is None else now - self._seen, "grace_s": self.grace_s}


def _num(v, what, lo=None, hi=None, allow_none=False):
    if v is None and allow_none:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ApiError(400, f"{what} must be a finite number")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ApiError(400, f"{what} must be between {lo} and {hi}")
    return float(v)


class RobotApi:
    def __init__(self, catalog: Catalog, manager, ros_check: Callable[[], Tuple[bool, Optional[str]]] = ros_availability,
                 control: Optional[ControlLock] = None, clock: Optional[Callable[[], float]] = None,
                 silence_s: float = REAL_PAGE_SILENCE_S, models=None, script_runner=None, real_stack=None):
        self.catalog, self.manager, self.ros_check = catalog, manager, ros_check
        self.models = models                             # the ModelServer (phase 5): where a model run finds its inference server
        self.control = control or ControlLock(clock=clock or time.monotonic)
        self.clock = clock or self.control.clock
        self.silence_s = silence_s
        if self.control.on_change is None:
            self.control.on_change = self._control_changed
        if getattr(manager, "supports_control_generation", False):
            # Control mutations and manager commits share one reentrant critical section.
            self.control._lock = manager._lock
            manager.control_generation_source = self.control.generation_now      # the manager validates it where it commits (G1)
        self._seen_finished = None                       # run_dir of the last finished job the catalog was refreshed for
        self._wd_job = None                              # the job the watchdog already stopped
        self.script = script_runner if script_runner is not None else self._make_script_runner()
        self.real_stack = real_stack if real_stack is not None else self._make_real_stack()

    # ------------------------------------------------------------------ the real driver button (robot/real_stack.py; operator decision 2026-11-18)
    def _make_real_stack(self):
        """None when no target has a real ``ros2 launch`` stack_launch (or a fake manager of a test has no targets file)."""
        targets = getattr(self.script, "targets", None) or {}
        tg = next((t for t in targets.values() if t.can_start_real_stack()), None)
        if tg is None:
            return None
        sr = self.script
        return RS.RealStack(tg, recall=lambda: sr.recall_target_ros(tg.name),
                            remember=lambda d, l: sr.remember_target_ros(tg.name, d, l))

    # ------------------------------------------------------------------ script runs (the colleague's terminal script, see robot/script_run.py)
    def _make_script_runner(self):
        """None when the manager has no targets file (a fake manager of a test); a runner with ``problem`` set when the profiles file is
        invalid (fail closed: the card says why; the rest of the page keeps working)."""
        cfgp = getattr(self.manager, "config_path", None)
        store = getattr(getattr(self.catalog, "store", None), "dir", None)
        if not cfgp or store is None:
            return None
        try:
            from .robot import targets as T
            targets = T.load_targets(cfgp)
        except Exception as e:  # noqa: BLE001
            LOG.warning("script runs: targets not readable: %s", e)
            return None
        path = getattr(self.catalog.cfg, "script_runs_config", "") or SR.DEFAULT_CONFIG
        from . import model_import as MI

        def loader():                                    # script_runs.yaml + the models added from the page, read fresh for every preview / start
            return SR.load_profiles(path, extra_models=MI.imported_script_profiles(store))
        try:
            profiles, problem = loader(), None
        except SR.ProfileError as e:
            profiles, problem = None, str(e)
            LOG.warning("script runs not available: %s", e)

        def others():
            try:
                if self.manager.job().get("state") in ACTIVE_STATES:
                    return "a hub robot job (replay or model run) is active: stop it first"
                pa = getattr(self.manager, "policy_active", None)
                if pa is not None and pa():
                    return "a hub model run is still active: stop it first"
            except Exception:  # noqa: BLE001
                return "the robot manager does not answer: no script run is started"
            return None

        def probe():
            holder, seen = self.control.last_seen()
            return {"generation": self.control.generation_now(), "silent_s": (self.clock() - seen) if holder is not None else float("inf")}
        srv = (lambda: self.models.status()) if self.models is not None else (lambda: {"state": "idle"})
        return SR.ScriptRunner(profiles, store, targets, lambda: self.catalog.list_models(), srv, others, probe, problem=problem, profiles_loader=loader)

    def script_active(self) -> bool:
        return self.script is not None and self.script.active()

    def hub_activity_text(self):
        """A sentence when this hub is using the robot or a model server right now (script run, replay, model run), else None."""
        if self.script is not None and self.script.active():
            return "a script run of this hub is active: stop it first"
        try:
            if self.manager.job().get("state") in ACTIVE_STATES:
                return "a hub robot job (replay or model run) is active: stop it first"
            pa = getattr(self.manager, "policy_active", None)
            if pa is not None and pa():
                return "a hub model run is still active: stop it first"
        except Exception:  # noqa: BLE001
            return "the robot manager does not answer: nothing is stopped"
        return None

    def _script_text(self, target=None):
        """The refusal sentence when a script run is active (and, with ``target``, runs on that target), else None."""
        info = self.script.active_info() if self.script is not None else None
        if info is None or (target is not None and info["target"] != target):
            return None
        return SCRIPT_RUN_BUSY

    # ------------------------------------------------------------------ control hooks and the controlling-page watchdog
    def _control_changed(self, reason: str) -> None:
        fn = getattr(self.manager, "control_changed", None)
        if fn is not None:
            if getattr(self.manager, "supports_control_generation", False):
                fn(reason, generation=self.control.generation_now())
            else:
                fn(reason)

    def _target_info(self, name) -> dict:
        for t in self.manager.targets():
            if t.get("name") == name:
                return t
        return {}

    def _job_is_real(self, job: dict) -> bool:
        if not isinstance(job, dict):
            return False
        if job.get("real") is True:
            return True
        return bool(job.get("target")) and self._target_info(job.get("target")).get("kind") == "real"

    def watchdog_tick(self) -> bool:
        """Called every 0.5 s by the server.  Reports a silent holder (once) and, for a job on a REAL target that is in an active
        state, stops it when the controlling page has not polled ``GET /api/robot`` for more than ``silence_s`` (once per job):
        ``manager.stop()`` then ``manager.control_changed(...)``.  Returns True when it fired."""
        self.control.check_inactive()
        job = self.manager.job()
        if job.get("state") not in ACTIVE_STATES or not self._job_is_real(job):
            self._wd_job = None
            return False
        key = job.get("run_dir") or job.get("started") or "job"
        if key == self._wd_job:
            return False
        holder, seen = self.control.last_seen()
        if holder is not None and self.clock() - seen <= self.silence_s:
            return False
        self._wd_job = key
        try:
            self.manager.stop()
        except Exception:  # noqa: BLE001
            LOG.exception("watchdog: manager.stop() failed")
        try:
            self._control_changed(f"controlling page silent for > {self.silence_s:g} s")
        except Exception:  # noqa: BLE001
            LOG.exception("watchdog: control_changed failed")
        return True

    # ------------------------------------------------------------------ spec
    def build_spec(self, raw) -> dict:
        """Page spec -> manager spec.  Everything else is rejected."""
        if not isinstance(raw, dict):
            raise ApiError(400, "spec must be an object")
        extra = sorted(set(raw) - SPEC_KEYS)
        if extra:
            raise ApiError(400, f"unexpected spec field(s): {', '.join(map(str, extra))} (allowed: {', '.join(sorted(SPEC_KEYS))})")
        has_ds, has_run = raw.get("dataset_id") is not None, raw.get("run_id") is not None
        if has_ds == has_run:
            raise ApiError(400, "give exactly one of dataset_id and run_id")
        target, arm = raw.get("target"), raw.get("arm")
        if not isinstance(target, str) or not target:
            raise ApiError(400, "target must be a target name")
        if arm not in ("arm_left", "arm_right"):
            raise ApiError(400, "arm must be arm_left or arm_right")
        start = _num(raw.get("start_s"), "start_s", 0.0, allow_none=True)
        end = _num(raw.get("end_s"), "end_s", 0.0, allow_none=True)
        if start is not None and end is not None and end <= start:
            raise ApiError(400, "end_s must be larger than start_s")
        tinfo = self._target_info(target)
        real = tinfo.get("kind") == "real"
        smax = tinfo.get("speed_max")
        smax = float(smax) if isinstance(smax, (int, float)) and not isinstance(smax, bool) and math.isfinite(smax) and smax >= SPEED_MIN else SPEED_MAX
        sdef = tinfo.get("speed_default")
        sdef = float(sdef) if isinstance(sdef, (int, float)) and not isinstance(sdef, bool) and math.isfinite(sdef) and SPEED_MIN <= sdef <= smax else min(1.0, smax)
        speed = _num(raw.get("speed", sdef), "speed", SPEED_MIN, smax)
        if has_ds:
            did = raw["dataset_id"]
            if not isinstance(did, str):
                raise ApiError(400, "dataset_id must be a string")
            ep = raw.get("episode", 0)
            if isinstance(ep, bool) or not isinstance(ep, int) or ep < 0:
                raise ApiError(400, "episode must be a non-negative integer")
            sig = raw.get("signal", "state")
            if sig not in ("state", "action"):
                raise ApiError(400, "dataset signal must be state or action")
            ds = next((d for d in self.catalog.list_datasets() if d["id"] == did), None)
            if ds is None:
                raise ApiError(404, f"unknown dataset {did!r}")
            if isinstance(ds.get("episodes"), int) and ep >= ds["episodes"]:
                raise ApiError(400, f"episode must be 0..{ds['episodes'] - 1}")
            source = {"type": "dataset", "path": ds["path"], "episode": ep, "signal": sig}
        else:
            rid = raw["run_id"]
            if not isinstance(rid, str):
                raise ApiError(400, "run_id must be a string")
            if raw.get("episode") is not None:
                raise ApiError(400, "episode is for datasets only")
            sig = raw.get("signal", "measured")
            if sig not in ("measured", "commanded"):
                raise ApiError(400, "run signal must be measured or commanded")
            run = next((r for r in self.catalog.list_runs() if r["id"] == rid), None)
            if run is None:
                raise ApiError(404, f"unknown run {rid!r}")
            if real and run.get("kind") == "rollout" and sig == "commanded":
                raise ApiError(400, "on the real robot an inference run is replayed from its measured states only")
            if run["kind"] not in ("rollout", "replay"):
                raise ApiError(400, f"a {run['kind']} run cannot be replayed (only rollout runs and replay records)")
            if run["kind"] == "rollout" and not run.get("replayable"):
                raise ApiError(400, "this run has too few recorded states to replay")
            source = {"type": "run", "path": run["path"], "signal": sig}
        sl = {}
        if start is not None:
            sl["start_s"] = start
        if end is not None:
            sl["end_s"] = end
        return {"target": target, "arm": arm, "source": source, "slice": sl, "speed": speed}

    def build_policy_spec(self, raw) -> dict:
        """Page spec of a MODEL RUN -> manager spec.  Catalog ids only (no paths, no free-text instruction); the inference server is the one
        the hub loaded (ready, the requested model, the model's arm); the target must be a mock target."""
        if not isinstance(raw, dict):
            raise ApiError(400, "spec must be an object")
        extra = sorted(set(raw) - POLICY_SPEC_KEYS)
        if extra:
            raise ApiError(400, f"unexpected spec field(s): {', '.join(map(str, extra))} (allowed: {', '.join(sorted(POLICY_SPEC_KEYS))})")
        target, arm, mode = raw.get("target"), raw.get("arm"), raw.get("mode")
        if not isinstance(target, str) or not target:
            raise ApiError(400, "target must be a target name")
        tinfo = self._target_info(target)
        if not tinfo:
            raise ApiError(404, f"unknown target {target!r}")
        if tinfo.get("kind") != "mock":
            raise ApiError(409, f"{MOCK_ONLY_TEXT} (target {target} is not a mock target)", refused=True)
        if arm not in ("arm_left", "arm_right"):
            raise ApiError(400, "arm must be arm_left or arm_right")
        if mode not in ("observe", "execute"):
            raise ApiError(400, "mode must be observe or execute")
        mid = raw.get("model_id")
        if not isinstance(mid, str) or not mid:
            raise ApiError(400, "model_id must be a model id")
        model = next((m for m in self.catalog.list_models() if m["id"] == mid), None)
        if model is None:
            raise ApiError(404, f"unknown model {mid!r}")
        if model.get("arm") in ("left", "right") and f"arm_{model['arm']}" != arm:
            raise ApiError(409, f"model {mid} drives the {model['arm']} arm, not {arm}: refusing", refused=True)
        cfgs = [p for p in model.get("inference_profiles") or [] if p.get("kind") == "rollout_config"]
        if not cfgs:
            raise ApiError(409, f"model {mid} has no linked rollout config: a model run needs one (its gates, limits and cameras)", refused=True)
        name = raw.get("rollout_config")
        if name is None and len(cfgs) == 1:
            name = cfgs[0]["name"]
        rc = next((c for c in cfgs if c["name"] == name), None)
        if rc is None:
            raise ApiError(400, f"rollout_config must be one of the model's linked configs: {[c['name'] for c in cfgs]}")
        if rc.get("arm") in ("left", "right") and f"arm_{rc['arm']}" != arm:
            raise ApiError(409, f"rollout config {rc['name']} is for the {rc['arm']} arm, not {arm}: refusing", refused=True)
        if self.models is None:
            raise ApiError(409, "no model server manager: a model run needs the inference server loaded from this page", refused=True)
        st = self.models.status()
        if st.get("state") != "ready":
            raise ApiError(409, f"no inference server is ready for this model (state: {st.get('state')}): load the model first", refused=True)
        if st.get("model") != mid:
            raise ApiError(409, f"the loaded server is for model {st.get('model')!r}, not {mid!r}: unload it and load this model", refused=True)
        if not isinstance(st.get("port"), int):
            raise ApiError(409, "the loaded server reports no port", refused=True)
        ids = raw.get("dataset_id")
        if ids is None:
            ids = (model.get("dataset_ids") or [None])[0]
        if not isinstance(ids, str):
            raise ApiError(400, "dataset_id (the episode that supplies the mock cameras and the start pose) is required: the model has no linked dataset")
        ds = next((d for d in self.catalog.list_datasets() if d["id"] == ids), None)
        if ds is None:
            raise ApiError(404, f"unknown dataset {ids!r}")
        ep = raw.get("episode", 0)
        if isinstance(ep, bool) or not isinstance(ep, int) or ep < 0:
            raise ApiError(400, "episode must be a non-negative integer")
        if isinstance(ds.get("episodes"), int) and ep >= ds["episodes"]:
            raise ApiError(400, f"episode must be 0..{ds['episodes'] - 1}")
        try:                                           # the chosen episode must have the config's camera keys and the arm's joints (clear text, before anything starts)
            from .robot import policy_source as PS
            chk = PS.source_check(ds["path"], arm, PS.rollout_cameras(rc["file"])["cameras"])
        except Exception as e:                         # noqa: BLE001 - an unreadable config / dataset is a refusal, not a 500
            raise ApiError(409, f"cannot check dataset {ids} against {rc['name']}: {type(e).__name__}: {str(e)[:160]}", refused=True) from None
        if chk["problems"]:
            raise ApiError(409, "; ".join(chk["problems"]), refused=True)
        lim = {}
        if raw.get("time_limit_s") is not None:
            lim["time_limit_s"] = _num(raw["time_limit_s"], "time_limit_s", 1.0, 180.0)
        end = raw.get("camera_end", "loop")
        if end not in ("loop", "hold"):
            raise ApiError(400, "camera_end must be loop or hold")
        ident = st.get("identity") or {}
        return {"target": target, "arm": arm, "mode": mode,
                "model": {"id": mid, "backend": st.get("backend") if st.get("backend") != "stub" else model.get("backend"),
                          "profile": st.get("profile"), "stub": bool(st.get("stub")), "sha256": ident.get("checkpoint_sha256") or ident.get("sha256"),
                          "variant": model.get("variant"), "step": ident.get("step"),
                          "checkpoint": ((ident.get("checkpoint") or model.get("path")) if model.get("backend") == "groot" else None)},
                "rollout_config": {"name": rc["name"], "path": rc["file"]}, "server": {"host": "127.0.0.1", "port": st["port"]},
                "source": {"dataset_id": ids, "path": ds["path"], "episode": ep}, "limits": lim, "camera_end": end}

    # ------------------------------------------------------------------ status
    def targets_status(self, ros: Optional[Tuple[bool, Optional[str]]] = None) -> list:
        ros_ok, ros_why = ros if ros is not None else self.ros_check()
        out = []
        for t in self.manager.targets():
            e = dict(t)
            e["motion_text"] = None if t["allow_motion"] else "real motion is not enabled in this version"
            try:
                if ros_ok or not t["allow_motion"]:
                    st = dict(self.manager.status(t["name"]))
                else:
                    st = {"target": t["name"], "available": False, "reason": ros_why, "stack": self.manager._stack_state(t["name"])}
            except ManagerRefused as ex:
                st = {"target": t["name"], "available": False, "reason": ex.reason}
            st.pop("job", None)
            e["status"] = st
            out.append(e)
        return out

    def record_summary(self, job: dict) -> Optional[dict]:
        """run.json of the finished (or running) job, read from the directory the manager reported; None when absent."""
        rd = job.get("run_dir") if isinstance(job, dict) else None
        if not rd:
            return None
        try:
            with open(os.path.join(rd, "run.json"), "r", encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(rec, dict):
            return None
        keep = ("id", "status", "reason", "exit_code", "target", "arm", "approach", "replay", "checks", "hardware", "params", "started_iso", "ended_iso")
        out = {k: rec.get(k) for k in keep}
        if rec.get("kind") == "policy":                  # a model run: the numbers the page shows at the end
            for k in ("kind", "mode", "stub", "model", "source_episode", "cameras", "outcome", "inference", "tracking", "envelope", "holds",
                      "path_check_segments", "limits_rows", "segment_times_s"):
                out[k] = rec.get(k)
        for k in RESULT_KEYS:                            # real-robot standstill numbers: only when the record has them
            if k in rec:
                out[k] = rec[k]
        if isinstance(out.get("hardware"), dict):
            out["hardware"] = {"expected": out["hardware"].get("expected"),
                               "components": [{k: c.get(k) for k in ("name", "class_type", "state")} for c in out["hardware"].get("components") or []]}
        out["run_id"] = os.path.basename(str(rd).rstrip("/"))
        return out

    def status(self, page_id: Optional[str], script_since=None) -> dict:
        self.control.touch(page_id)
        ros_ok, ros_why = self.ros_check()
        job = self.manager.job()
        self._note_finished(job)
        stack_log = {}
        for t in self.manager.targets():
            if t["can_start_stack"]:
                stack_log[t["name"]] = self.manager.stack_log_tail(t["name"], 40)
        warnings = []
        if os.environ.get("ROS_DOMAIN_ID") == REAL_DOMAIN:
            warnings.append("The server process itself has ROS_DOMAIN_ID=11 (the real robot's domain). Every child it starts gets its "
                            "target's domain explicitly, but start the server through run_vla_hub.sh to avoid this.")
        return jsonable({"ros": {"available": ros_ok, "reason": ros_why, "server_ros_domain_id": os.environ.get("ROS_DOMAIN_ID"),
                                 "server_ros_localhost_only": os.environ.get("ROS_LOCALHOST_ONLY")},
                         "control": self.control.info(page_id), "targets": self.targets_status((ros_ok, ros_why)), "job": job,
                         "record": self.record_summary(job) if job.get("state") in ("finished",) else None,
                         "stack_log": stack_log, "limits": {"speed_min": SPEED_MIN, "speed_max": SPEED_MAX}, "warnings": warnings,
                         "page": {"silence_limit_s": self.silence_s},
                         "real_stack": self.real_stack.status() if self.real_stack is not None else {"available": False},
                         "script_run": self.script.status(script_since or 0) if self.script is not None else {"available": False, "state": "idle", "problem": "script runs are not available in this server"}})

    def _note_finished(self, job: dict) -> None:
        """A finished job wrote a new run record: drop the catalog's memo once per job, so the next runs / overview call lists it."""
        rd = job.get("run_dir") if job.get("state") == "finished" else None
        if rd and rd != self._seen_finished:
            self._seen_finished = rd
            self.catalog.refresh()

    def summary(self) -> dict:
        """Cheap summary for the header (no ROS calls): the job (state, target, arm, progress) and whether a stack runs."""
        job = self.manager.job()
        self._note_finished(job)
        stacks = {}
        for t in self.manager.targets():
            if t["can_start_stack"]:
                stacks[t["name"]] = self.manager._stack_state(t["name"]).get("state")
        prog = job.get("last_progress") or {}
        aw = job.get("awaiting") or {}
        sr = self.script.active_info() if self.script is not None else None
        return {"job_state": job.get("state"), "stacks": stacks, "script_run": sr,
                "job": {"state": job.get("state"), "kind": job.get("kind"), "target": job.get("target"), "arm": job.get("arm"), "step": aw.get("step"), "real": self._job_is_real(job),
                        "standstill_verified": (job.get("result") or {}).get("standstill_verified") if isinstance(job.get("result"), dict) else None,
                        "cancel_confirmed": (job.get("result") or {}).get("cancel_confirmed") if isinstance(job.get("result"), dict) else None,
                        "phase": prog.get("phase"), "t": prog.get("t"), "total": prog.get("total"),
                        "run_id": os.path.basename(str(job["run_dir"]).rstrip("/")) if job.get("run_dir") else None}}

    # ------------------------------------------------------------------ actions
    def dispatch(self, body, page_id: Optional[str], client_ip: Optional[str] = None) -> Tuple[int, dict]:
        try:
            return 200, jsonable(self._dispatch(body, page_id, client_ip))
        except ApiError as e:
            return e.status, {"ok": False, "message": e.message, **e.extra}
        except ManagerRefused as e:
            extra = {}
            d = e.detail
            if isinstance(d, dict):
                for k in ("suggested_speed", "checks", "status"):
                    if d.get(k) is not None:
                        extra[k] = d[k]
            elif isinstance(d, list):
                extra["nodes"] = d[:20]
            return 409, jsonable({"ok": False, "message": e.reason, "refused": True, **extra})

    def _dispatch(self, body, page_id, client_ip=None) -> dict:
        if not isinstance(body, dict):
            raise ApiError(400, "body must be a JSON object")
        action = body.get("action")
        if not isinstance(action, str) or action not in ACTIONS:
            raise ApiError(400, f"unknown action; allowed: {', '.join(ACTIONS)}")
        extra = sorted(set(body) - {"action"} - set(ACTIONS[action]))
        if extra:
            raise ApiError(400, f"unexpected field(s) for {action}: {', '.join(map(str, extra))}")
        if action == "take_control":
            force = body.get("force")
            if force is not None and not isinstance(force, bool):
                raise ApiError(400, "force must be true or false")
            return {"ok": True, "message": self.control.take(page_id, bool(force))}
        if action == "release_control":
            self.control.release(page_id)
            return {"ok": True, "message": "control released"}
        kw = {k: body[k] for k in ACTIONS[action] if k in body}
        if action in NEEDS_CONTROL:
            gen = self.control.controller_generation(page_id)          # the check and the generation are ONE atomic read
            if gen is None:
                raise ApiError(403, "read-only: another page controls the robot (use Take control), or this page has not polled the status yet")
            if getattr(self.manager, "supports_control_generation", False) or action.startswith("script_run_"):
                kw["generation"] = gen                                  # ... carried into the manager's commit (G1)
        if action in ("start_real_stack", "stop_real_stack"):
            kw["client_ip"] = client_ip
        return getattr(self, "a_" + action)(**kw)

    def _need_ros(self):
        ok, why = self.ros_check()
        if not ok:
            raise ApiError(409, why)

    def _gk(self, generation) -> dict:
        return {} if generation is None else {"generation": generation}

    def a_start_stack(self, target=None, generation=None) -> dict:
        self._need_ros()
        if not isinstance(target, str):
            raise ApiError(400, "target must be a target name")
        return {"ok": True, "stack": self.manager.start_stack(target, **self._gk(generation))}

    def a_stop_stack(self, target=None, generation=None) -> dict:
        if not isinstance(target, str):
            raise ApiError(400, "target must be a target name")
        if self.manager.job().get("state") in ACTIVE_STATES:
            raise ApiError(409, "stop the replay first: the stack cannot be stopped while a replay job is active", refused=True)
        if self._script_text(target):
            raise ApiError(409, "stop the script run first: the stack cannot be stopped while it runs on this target", refused=True)
        return {"ok": True, "stack": self.manager.stop_stack(target, **self._gk(generation))}

    def _real_stack_or_refuse(self):
        if self.real_stack is None:
            raise ApiError(409, "no real target has a `ros2 launch` stack_launch in config/targets.yaml: the button is not available", refused=True)
        return self.real_stack

    def a_start_real_stack(self, domain_id=None, localhost_only=None, generation=None, client_ip=None) -> dict:
        """Run the operator's terminal command as its own systemd user unit (robot/real_stack.py).  Not limited to local clients (operator
        decision 2026-11-18); needs control of the page; independent of allow_motion."""
        rs = self._real_stack_or_refuse()
        try:
            RS.validate_ros(domain_id, localhost_only)
        except RS.RealStackError as e:
            raise ApiError(e.status, e.message)
        why = self.hub_activity_text()
        if why:
            raise ApiError(409, "the real driver is not started: " + why, refused=True)
        try:
            return {"ok": True, "real_stack": rs.start(domain_id, localhost_only, client_ip=client_ip)}
        except RS.RealStackError as e:
            raise ApiError(e.status, e.message, refused=e.status == 409)

    def a_stop_real_stack(self, generation=None, client_ip=None) -> dict:
        rs = self._real_stack_or_refuse()
        try:
            return {"ok": True, "real_stack": rs.stop(client_ip=client_ip)}
        except RS.RealStackError as e:
            raise ApiError(e.status, e.message, refused=e.status == 409)

    def a_plan(self, spec=None, generation=None) -> dict:
        if self._script_text():
            raise ApiError(409, SCRIPT_RUN_BUSY, refused=True)
        ms = self.build_spec(spec)
        return {"ok": True, "plan": self.manager.plan(ms, **self._gk(generation))}

    @staticmethod
    def _epoch(epoch, real: bool):
        """The enable epoch is required for the real target and forbidden for every other one."""
        if real:
            if epoch is None:
                raise ApiError(400, "epoch is required for the real robot: enable real motion first and send its epoch")
            if isinstance(epoch, bool) or not isinstance(epoch, int):
                raise ApiError(400, "epoch must be a whole number")
        elif epoch is not None:
            raise ApiError(400, "epoch is only for the real robot")

    def a_start(self, spec=None, epoch=None, generation=None) -> dict:
        if self._script_text():
            raise ApiError(409, SCRIPT_RUN_BUSY, refused=True)
        self._need_ros()
        ms = self.build_spec(spec)
        real = self._target_info(ms["target"]).get("kind") == "real"
        self._epoch(epoch, real)
        gk = self._gk(generation)
        return {"ok": True, **(self.manager.start(ms, epoch=epoch, **gk) if real else self.manager.start(ms, **gk))}

    def a_policy_limits(self, spec=None) -> dict:
        """What a model run on this rollout config would apply (read-only: no robot, no server needed): the limits list, the instruction and
        the camera topics the mock cameras must publish."""
        if not isinstance(spec, dict):
            raise ApiError(400, "spec must be an object")
        extra = sorted(set(spec) - {"model_id", "rollout_config", "mode", "time_limit_s"})
        if extra:
            raise ApiError(400, f"unexpected spec field(s): {', '.join(map(str, extra))}")
        model = next((m for m in self.catalog.list_models() if m["id"] == spec.get("model_id")), None)
        if model is None:
            raise ApiError(404, f"unknown model {spec.get('model_id')!r}")
        rc = next((p for p in model.get("inference_profiles") or [] if p.get("kind") == "rollout_config" and p["name"] == spec.get("rollout_config")), None)
        if rc is None:
            raise ApiError(400, "rollout_config must be one of the model's linked configs")
        mode = spec.get("mode", "observe")
        if mode not in ("observe", "execute"):
            raise ApiError(400, "mode must be observe or execute")
        req = {}
        if spec.get("time_limit_s") is not None:
            req["time_limit_s"] = _num(spec["time_limit_s"], "time_limit_s", 1.0, 180.0)
        try:
            from .robot import policy_core as PCORE
        except ImportError as e:
            raise ApiError(409, f"the model-run support is not available in this server (import failed: {e})", refused=True) from None
        try:
            cfg = PCORE.load_policy_config(rc["file"])
            lim = PCORE.effective_limits(cfg, req, mode)
        except PCORE.PolicyError as e:
            raise ApiError(409, str(e), refused=True) from None
        return {"ok": True, "rows": lim["rows"], "instruction": cfg.get("instruction"), "backend": PCORE.rollout().backend_of(cfg),
                "variant": PCORE.config_variant(cfg), "fit": (cfg.get("preprocess") or {}).get("fit") if PCORE.uses_fit(cfg) else None,
                "camera_keys": sorted(cfg["cameras"]), "needs_dataset_with_cameras": sorted(cfg["cameras"]),
                "cameras": {k: c["topic"] for k, c in cfg["cameras"].items()}, "config": rc["name"],
                "ensemble": (cfg.get("ensemble") or {}).get("mode") if PCORE.rollout().backend_of(cfg) == "turbovla" else "chunk"}

    def a_start_policy(self, spec=None, generation=None) -> dict:
        """Start a model run (observe or execute) on a MOCK target.  Same control rule, same confirmation steps, same software stop."""
        if self._script_text():
            raise ApiError(409, SCRIPT_RUN_BUSY, refused=True)
        self._need_ros()
        ms = self.build_policy_spec(spec)
        fn = getattr(self.manager, "start_policy", None)
        if fn is None:
            raise ApiError(409, "this robot manager cannot run models", refused=True)
        return {"ok": True, **fn(ms, **self._gk(generation))}

    def a_confirm(self, step=None, nonce=None, epoch=None, generation=None) -> dict:
        if step not in STEPS or not isinstance(nonce, str) or not nonce or len(nonce) > 80:
            raise ApiError(400, "confirm needs step (confirm|approach|replay) and the nonce of the pending await")
        real = self._job_is_real(self.manager.job())
        self._epoch(epoch, real)
        gk = self._gk(generation)
        r = self.manager.confirm(step, nonce, epoch=epoch, **gk) if real else self.manager.confirm(step, nonce, **gk)
        if not r.get("ok"):
            raise ApiError(409, r.get("reason") or "not confirmed", refused=True)
        return {"ok": True}

    def a_enable_real(self, target=None, arm=None, generation=None) -> dict:
        if not isinstance(target, str) or not target:
            raise ApiError(400, "target must be a target name")
        if arm not in ("arm_left", "arm_right"):
            raise ApiError(400, "arm must be arm_left or arm_right")
        t = self._target_info(target)
        if not t:
            raise ApiError(404, f"unknown target {target!r}")
        if t.get("kind") != "real":
            raise ApiError(400, "only the real target can be enabled for real motion")
        fn = getattr(self.manager, "enable_real", None)
        if fn is None:
            raise ApiError(409, "this robot manager cannot enable real motion", refused=True)
        self._need_ros()
        return {"ok": True, **(fn(target, arm, **self._gk(generation)) or {})}

    def a_disable_real(self) -> dict:
        fn = getattr(self.manager, "disable_real", None)
        if fn is None:
            return {"ok": True, "message": "real motion is not available in this version: nothing to switch off"}
        return {"ok": True, **(fn("switched off by the operator on the robot page") or {})}

    # ---- script runs
    def _need_script(self):
        if self.script is None:
            raise ApiError(409, "script runs are not available in this server", refused=True)
        return self.script

    def _script_call(self, fn, *a, **kw):
        try:
            return fn(*a, **kw)
        except SR.ScriptRunError as e:
            raise ApiError(e.status, e.message, refused=e.status == 409, **e.extra) from None

    def a_script_run_preview(self, spec=None) -> dict:
        """The exact command, the environment values and the checks for a form state (read-only; no control needed)."""
        return {"ok": True, **self._script_call(self._need_script().preview, spec)}

    def a_script_run_start(self, spec=None, confirmed=None, generation=None, expect_digest=None) -> dict:
        sr = self._need_script()
        if not isinstance(confirmed, (bool, type(None))):
            raise ApiError(400, "confirmed must be true or false")
        return {"ok": True, **self._script_call(sr.start, spec, confirmed, generation, expect_digest)}

    def a_script_run_key(self, key=None, generation=None) -> dict:
        return {"ok": True, **self._script_call(self._need_script().key, key, generation)}

    def a_script_run_stop(self) -> dict:
        sr = self._need_script()
        return {"ok": True, **sr.stop("stop_button")}

    def a_script_names_detect(self, target=None, domain_id=None, localhost_only=None, model_id=None, names=None, force=None) -> dict:
        """Read-only look at the ROS graph (a child process, ~8 s at most) and the proposed names; no control needed, not part of any status poll."""
        sr = self._need_script()
        return {"ok": True, **self._script_call(sr.detect_names, target, domain_id, localhost_only, model_id, names, force)}

    def a_script_run_history(self, model_id=None) -> dict:
        """Past runs (each with the page spec that reproduces it and its rating from the Runs page's sidecar) and, for ``model_id``, the
        remembered settings (last_settings.json) the card may pre-fill.  Read-only; one call when the card opens and after a run."""
        sr = self._need_script()
        if model_id is not None and not isinstance(model_id, str):
            raise ApiError(400, "model_id must be a model id")
        runs = sr.history()
        side = getattr(getattr(self.catalog, "store", None), "sidecar", None)
        for row in runs:
            e = side.entry("runs", row["catalog_id"]) if side is not None and row.get("catalog_id") else {}
            row["outcome"], row["notes"] = e.get("outcome", "unknown"), e.get("notes", "")
        return {"ok": True, "runs": runs, "last_settings": sr.last_settings(model_id)}

    def a_abort(self) -> dict:
        r = self.manager.abort()
        if not r.get("ok"):
            raise ApiError(409, r.get("reason") or "nothing to abort")
        return {"ok": True, **r}

    def stop(self) -> dict:
        """Software stop (any page with a valid token).  Returns at once."""
        t0 = time.monotonic()
        r = self.manager.stop()
        r = dict(r)
        if self.script is not None and self.script.active():
            info = self.script.active_info() or {}
            r["script_run_id"] = info.get("run_id")
            r["script_real"] = bool(info.get("real"))
            sr = self.script.stop("software_stop")                       # the one Software stop also ends a script run (Ctrl+C to it)
            r["script_run_signalled"] = bool(sr.get("signalled"))
            r["job_signalled"] = bool(r.get("job_signalled")) or bool(sr.get("signalled"))
        r.setdefault("job_signalled", False)             # what was asked, for the page to show
        r.setdefault("agent_targets", [])
        r.setdefault("note", "software stop, not an e-stop")
        r["handler_s"] = time.monotonic() - t0
        return jsonable(r)
