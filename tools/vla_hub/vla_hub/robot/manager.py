"""RobotManager: the Python API the vla_hub web server calls.  No HTTP, no rclpy in this module.

It owns subprocesses only (each in its own session; only OUR recorded process groups are ever signalled, never by name or
pattern): the replay job, one target agent per motion-enabled target, and a mock stack it started itself.

Refusals are raised as ManagerRefused (message = reason; .detail = extra data such as the node list).

REAL targets (expected hardware is not the mock plugin): motion needs three layers - the config flag (allow_motion in targets.yaml,
the operator's decision), the enable switch (enable_real: the guard process checks that no other command source exists, returns an
epoch; start / confirm must carry it; it goes off after every job, on stop, take-over, guard report, ttl and shutdown), and the
three confirmations of the job.  The per-target agent of a real target is the guard (guard.py) and is started lazily only when
allow_motion is true.

Job states: idle | planning | awaiting_confirm | approach_wait | approaching | replay_wait | replaying | finished.
  planning = the job process runs (offline plan, pre-motion checks) and has not asked anything yet.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import targets as T
from .guard_client import JOB_NODE
from .proc import GroupProcess

VLA_HUB_ROOT = Path(__file__).resolve().parents[2]
TOOLS_ROOT = VLA_HUB_ROOT.parent
GROOT_DIR = TOOLS_ROOT / "groot_inference"
DEFAULT_CLIENT_PYTHON = "~/venvs/gr00t_client/bin/python"      # zmq + msgpack + ROS python + av: runs the model-run job and the camera player
MOCK_ONLY_TEXT = "model runs are mock-only in this version"
PLAYER_READY_WAIT_S = 25.0
POLICY_SPEC_KEYS = {"target", "arm", "mode", "model", "rollout_config", "server", "source", "limits", "camera_end"}
POLICY_LIMIT_KEYS = ("time_limit_s", "max_dev_deg", "max_segments")
AWAIT_STATES = {"confirm": "awaiting_confirm", "approach": "approach_wait", "replay": "replay_wait"}
RUNNING_STATES = {"planning", "awaiting_confirm", "approach_wait", "approaching", "replay_wait", "replaying"}
LIMIT_KEYS = ("max_vel", "max_acc", "smooth_s", "rate_hz", "max_dev_deg", "limit_margin_deg", "max_jump_deg", "approach_vel",
              "arrival_wait_s", "max_track_err_deg", "stale_cancel_s", "state_wait")
PLAN_TIMEOUT_S = 90.0
AGENT_NODE = "/vla_hub_target_agent"        # node name of vla_hub.robot.target_agent
GUARD_SECRET_ENV = "VLA_HUB_GUARD_SECRET"
ENABLE_WAIT_S = 4.0                          # enable_real: how long to wait for fresh guard evidence / its answer
GUARD_STATUS_MAX_AGE_S = 1.5
JOB_DEAD_WAIT_S = 25.0                       # a real job that died: how long to wait for the guard's report before deciding
RESULT_GUARD_WAIT_S = 5.0                    # a real job's result waits at most this long for the guard to confirm the lease is free
GUARD_QUIT_WAIT_S = 25.0                     # shutdown: how long the guard may reconcile (it is bounded to 20 s itself)


class ManagerRefused(Exception):
    def __init__(self, reason: str, detail=None):
        super().__init__(reason)
        self.reason, self.detail = reason, detail


def _finite(v, what, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ManagerRefused(f"{what} must be a finite number, got {v!r}")
    if lo is not None and v < lo or hi is not None and v > hi:
        raise ManagerRefused(f"{what} out of range: {v!r}")
    return float(v)


class _Job:
    def __init__(self, spec, argv, run_dir, proc_env, tg):
        self.spec, self.argv, self.run_dir, self.env, self.target = spec, argv, run_dir, proc_env, tg.name
        self.proc = None
        self.state = "planning"
        self.awaiting = self.last_await = self.last_progress = self.result = self.plan = None
        self.started = time.time()
        self.finished = None
        self.stop_t = None
        self.abort_t = None
        self.abort_where = None
        self.abort_kind = "abort"                      # "confirm_timeout" when the manager itself ended the job
        self.timeout_s = None
        self.stream_ended = False
        self.exit_seen_t = None
        self.await_nonce, self.await_since = None, 0.0
        self.proc_tail = collections.deque(maxlen=60)
        self.real = not tg.is_mock
        self.epoch = None
        self.secret = None
        self.path_progress = None
        self.died_t = None
        self.end_handled = False
        self.last_seq = None                           # G4: sequence number of the last protocol line processed
        self.result_seen = False                       # G4: nothing is processed after `result`
        self.raw_result = None                         # G3: a real job's result waiting for the guard's confirmation
        self.raw_t = None
        self.guard_events = []                          # guard events (revoked / unresolved / lease_end) since the job started
        self.kind = "replay"                            # "policy": a model run (phase 5 stage 2, mock only)
        self.aux = []                                   # helper processes of this job (the dataset camera player): stopped when it ends
        self.aux_stopping = False
        self.policy = None                              # last policy_progress line


GUARD_EVENTS = ("enable_result", "disabled", "lease", "lease_denied", "lease_end", "revoked", "unresolved", "unresolved_cleared",
                "stop_result", "exit")
STEP_NUMBER = {"confirm": 1, "approach": 2, "replay": 3}
STEP_NAME = {"confirm": "Confirm", "approach": "Start approach", "replay": "Start replay"}
POLICY_STEP_NAME = {"confirm": "Confirm", "approach": "Start approach", "replay": "Start model run"}


def stopped_by(js: "_Job") -> dict:
    """Who ended a stopped job: the software stop, the operator's abort (with the step it was waiting at / the phase it was in), or an
    outside signal.  Whichever of stop() / abort() came first wins."""
    names = POLICY_STEP_NAME if js.kind == "policy" else STEP_NAME
    stop_first = js.stop_t is not None and (js.abort_t is None or js.stop_t <= js.abort_t)
    if stop_first:
        return {"kind": "software_stop", "text": "stopped by Software stop"}
    if js.abort_t is not None and js.abort_kind == "confirm_timeout":
        step = (js.abort_where or {}).get("step")
        n = STEP_NUMBER.get(step)
        t = js.timeout_s
        span = f"{t / 60:g} min" if t >= 60 else f"{t:g} s"
        what = "model run" if js.kind == "policy" else "replay"
        tail = f"the approach was done and the {what} was not started" if step == "replay" else "nothing was sent"
        return {"kind": "confirm_timeout", "step": n, "step_name": step, "timeout_s": t,
                "text": f"confirmation not answered within {span} at step {n} ({names.get(step, step)}): {tail}"}
    if js.abort_t is not None:
        w = js.abort_where or {}
        if w.get("step"):
            n = STEP_NUMBER.get(w["step"])
            return {"kind": "abort", "step": n, "step_name": w["step"], "text": f"aborted by the operator at step {n} ({names.get(w['step'], w['step'])})"}
        if w.get("phase"):
            return {"kind": "abort", "phase": w["phase"], "text": f"aborted by the operator during the {w['phase']}"}
        return {"kind": "abort", "text": "aborted by the operator before the first confirmation"}
    return {"kind": "signal", "text": "interrupted (signal)"}


class RobotManager:
    def __init__(self, targets_config=T.DEFAULT_CONFIG, store_runs_dir="runs", *, job_argv=None, agent_argv=None,
                 policy_argv=None, player_argv=None,
                 await_timeout_s: float = 600.0, stop_term_after_s: float = 6.0, stop_kill_after_s: float = 9.0):
        self.config_path = str(targets_config)
        self._targets = T.load_targets(targets_config)
        self.store = Path(store_runs_dir).expanduser().resolve()
        self.store.mkdir(parents=True, exist_ok=True)
        self.job_argv = list(job_argv or [sys.executable, "-m", "vla_hub.robot.replay_job"])
        self.agent_argv = list(agent_argv or [sys.executable, "-m", "vla_hub.robot.target_agent"])
        client_py = os.path.expanduser(DEFAULT_CLIENT_PYTHON)
        self.policy_argv = list(policy_argv or [client_py, "-m", "vla_hub.robot.policy_job"])         # model runs: the client venv python
        self.player_argv = list(player_argv or [client_py, "-m", "vla_hub.robot.dataset_camera_player"])
        self.await_timeout_s, self.stop_term_after_s, self.stop_kill_after_s = await_timeout_s, stop_term_after_s, stop_kill_after_s
        self._lock = threading.RLock()
        self._job = None
        self._plan_proc = None
        self._agents, self._agent_info, self._agent_last_start = {}, {}, {}
        self._stacks = {}
        self._closed = False
        self._env_hook = None                 # TEST HOOK ONLY: callable(target, env) -> env used for the motion job
        self._epoch_counter = 0
        self.supports_control_generation = True
        self.control_generation_source = None  # callable -> int: the API's ControlLock generation (G1)
        self._control_gen = 0
        self._enable_attempt = 0               # G2: bumped by every disable / stop / control change / shutdown
        self._commit_hook = None               # TEST HOOK ONLY: called at the start of each commit critical section
        self._enable = None                   # {"target", "arm", "epoch", "deadline", "ttl_s", "t"}
        self._disabled_reason = None
        self._enable_results = {}
        self._enable_cv = threading.Condition(self._lock)
        # D2: run.json patches are queued and written by ONE thread that never holds self._lock; no disk access under the shared lock
        self._rec_q = collections.deque()
        self._rec_cv = threading.Condition()
        self._rec_busy = False
        self._rec_norecord = set()             # runs that have no run.json (nothing to patch)
        self._rec_failed = {}                  # str(run_dir) -> {"reason", "since", "attempts", "pending": merged patch not yet on disk}
        self._rec_thread = threading.Thread(target=self._record_worker, name="robot-records", daemon=True)
        self._rec_thread.start()
        threading.Thread(target=self._monitor, name="robot-monitor", daemon=True).start()

    # ------------------------------------------------------------------ helpers
    def _target(self, name) -> T.Target:
        try:
            return T.get_target(self._targets, name)
        except T.TargetError as e:
            raise ManagerRefused(str(e)) from None

    def _gen_refusal(self, generation) -> str | None:
        """G1: None when `generation` is the control generation that is current RIGHT NOW (called inside the critical section that
        commits an action).  Without a source (no API) the check is off; with a source a missing generation is refused."""
        src = self.control_generation_source
        if src is None:
            return None
        if generation is None:
            return "no control generation given"
        if generation != src():
            return "the controlling page changed: this request was made by a page that no longer controls the robot"
        return None

    def _commit_check(self, generation):
        """Start of a commit critical section (self._lock held)."""
        if self._commit_hook is not None:
            self._commit_hook()
        why = self._gen_refusal(generation)
        if why:
            raise ManagerRefused(why)

    def _proc_env(self, tg: T.Target) -> dict:
        env = T.env_for(tg)
        root = str(VLA_HUB_ROOT)
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONUNBUFFERED"] = "1"
        return env

    @staticmethod
    def offline_env() -> dict:
        """Environment of --plan-only jobs: they create no ROS node.  The ROS domain is deliberately NOT set (never the real
        robot's 11, never an inherited value); localhost-only is forced on."""
        env = dict(os.environ)
        for k in ("ROS_DOMAIN_ID", "ROS_DISCOVERY_SERVER"):
            env.pop(k, None)
        env["ROS_LOCALHOST_ONLY"] = "1"
        root = str(VLA_HUB_ROOT)
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONUNBUFFERED"] = "1"
        return env

    # ------------------------------------------------------------------ targets / status
    @staticmethod
    def _requirements(t: T.Target) -> list:
        if t.is_mock:
            return ["The mock stack is running (Start mock stack on this page): no real robot is involved."]
        ctrl = [t.arms[a].controller for a in sorted(t.arms)]
        return [
            "The operator has started the real stack (the button \"Start the real robot driver\" above, or in a terminal): ros2 launch "
            "rebel_dual_table_description dual_table.launch.py hardware_protocol:=rebel, and activated the controllers " + " and ".join(ctrl) + ".",
            "The operator has started MoveIt for the collision check: ros2 launch rebel_dual_table_moveit_config move_group.launch.py "
            f"hardware_protocol:=rebel use_gui:=false allow_trajectory_execution:=false (service {(t.collision_check or {}).get('service')}).",
            "Nothing else commands either arm: no teleop / servo, no cutting executor or coordinator "
            f"({', '.join(t.other_command_sources['forbidden_nodes']) or 'none'}), no terminal replay, no other FollowJointTrajectory client.",
            "No other program is connected to the robot controllers (port 3920): tools/cri_characterize_move_joint*.py, cri_query_limits.py, "
            "other CRI clients, a second driver; and the teach pendant / iRC is not in use. The software can NOT see any of these.",
            "Both arms stand still, the work space is clear, the E-STOP is within reach (the Software stop is not an emergency stop).",
            f"ROS_LOCALHOST_ONLY of the stack matches the target ({t.ros_localhost_only}); a mismatch shows up as no nodes / no joint states.",
            "The target has allow_motion: true in config/targets.yaml (the operator's decision)."]

    def targets(self) -> list:
        return [{"name": t.name, "ros_domain_id": t.ros_domain_id, "ros_localhost_only": t.ros_localhost_only,
                 "allow_motion": t.allow_motion, "allow_script_runs": t.allow_script_runs, "expected_hardware": t.expected_hardware, "arms": sorted(t.arms),
                 "can_start_stack": t.can_start_stack(), "can_start_real_stack": t.can_start_real_stack(), "has_recorder": bool(t.recorder), "kind": t.kind,
                 "real_ready": bool(t.real_ready), "physical_arms": t.physical_arms(),
                 "speed_default": t.limits["speed_default"], "speed_max": t.limits["speed_max"],
                 "requirements": self._requirements(t)} for t in self._targets.values()]

    # ------------------------------------------------------------------ real: guard status / enable switch
    def _guard_status(self, name):
        """(status dict or None, age_s or None) of the guard of target `name` (the agent's latest status line)."""
        with self._lock:
            info = self._agent_info.get(name, {})
            st = info.get("status")
            return (dict(st) if st else None), (None if "t_rx" not in info else time.monotonic() - info["t_rx"])

    def _real_block(self, tg: T.Target) -> dict:
        self._monitor_enable(time.monotonic())                      # an expired ttl is applied at once, not at the next monitor tick
        gs, age = self._guard_status(tg.name)
        with self._lock:
            ap = self._agents.get(tg.name)
            running = bool(ap and ap.alive())
            en = self._enable if self._enable and self._enable["target"] == tg.name else None
            checks = list((gs or {}).get("checks") or []) if running else []
            if not tg.allow_motion:
                checks = [{"name": "allow_motion", "ok": False, "detail": "allow_motion is false in config/targets.yaml (switching it on "
                           "is the operator's decision)"}]
            if running and gs and age is not None and age > GUARD_STATUS_MAX_AGE_S:
                checks = checks + [{"name": "guard_status", "ok": False, "detail": f"the guard's status is {age:.1f} s old"}]
            healthy = bool(running and gs and gs.get("healthy") and age is not None and age <= GUARD_STATUS_MAX_AGE_S)
            detail = ("allow_motion is false: no guard" if not tg.allow_motion else
                      "the guard is not running" if not running else "no status from the guard yet" if not gs else
                      (gs.get("healthy_detail") or "ok") if healthy else (gs.get("healthy_detail") or "the guard's status is stale"))
            ref = self._agent_info.get(tg.name, {}).get("refused")
            if not running and ref and tg.allow_motion:
                detail = str(ref.get("reason"))               # e.g. "an earlier motion guard (pid N) is still resolving goal U ..."
            unres = (gs or {}).get("unresolved") if running else None
            return {"enabled": bool(en and time.monotonic() < en["deadline"]), "epoch": en["epoch"] if en else None,
                    "arm": en["arm"] if en else None,
                    "expires_in_s": max(0.0, en["deadline"] - time.monotonic()) if en else None,
                    "disabled_reason": self._disabled_reason, "checks": checks,
                    "guard": {"running": running, "healthy": healthy, "detail": detail, "lease": (gs or {}).get("lease") if running else None,
                              "unresolved": unres, "pid": ap.pid if ap else None, "state": (gs or {}).get("state"),
                              "denied": (gs or {}).get("denied"), "reports": (gs or {}).get("reports")}}

    def _send_guard(self, name, obj) -> bool:
        with self._lock:
            ap = self._agents.get(name)
        return bool(ap is not None and ap.send(obj))

    def enable_real(self, target: str, arm: str, generation=None) -> dict:
        """The enable switch of a real target: {"epoch", "expires_in_s"}.  Refused (ManagerRefused, detail {"checks": [...]}) unless the
        target is real, allows motion, its guard runs and is healthy, every authority / health check is ok, nothing is unresolved and no
        job runs.  The guard re-evaluates the checks itself when it receives the command and has the last word."""
        with self._lock:
            self._commit_check(generation)
            attempt0 = self._enable_attempt                       # G2: captured where the control generation is validated, before ANY other step
        tg = self._target(target)
        if tg.is_mock:
            raise ManagerRefused(f"target {target} is a mock target: only a real target has an enable switch")
        if arm not in tg.arms:
            raise ManagerRefused(f"target {target} has no arm {arm!r}")
        if not tg.allow_motion:
            raise ManagerRefused(f"target {target} does not allow motion (allow_motion is false in config/targets.yaml: the operator's decision)",
                                 {"checks": self._real_block(tg)["checks"]})
        probs = T.motion_problems(tg, T.env_for(tg))
        if probs:
            raise ManagerRefused("; ".join(probs))
        with self._lock:
            if self._closed:
                raise ManagerRefused("manager is shut down")
            if (self._job is not None and self._job.state in RUNNING_STATES) or self._plan_proc is not None:
                raise ManagerRefused("a job is running: real motion cannot be enabled now")
            if attempt0 != self._enable_attempt:
                raise ManagerRefused("the enable attempt was cancelled (disable / stop / control change) before it started")      # G2
            if self._enable is not None:
                self.disable_real("re-enabled by the operator")      # (bumps the counter: this attempt's own token is taken after it)
            self._enable_attempt += 1
            attempt = self._enable_attempt  # includes guard startup and preflight, not just the answer wait
        self._ensure_agent(tg)
        deadline = time.monotonic() + ENABLE_WAIT_S
        blk = self._real_block(tg)
        while time.monotonic() < deadline and not (blk["guard"]["running"] and blk["guard"]["healthy"] and blk["checks"]):
            time.sleep(0.1)
            self._ensure_agent(tg)
            blk = self._real_block(tg)
        checks = blk["checks"]
        if not blk["guard"]["running"] or not blk["guard"]["healthy"]:
            raise ManagerRefused("the motion guard is not running / not healthy: " + blk["guard"]["detail"],
                                 {"checks": checks + [{"name": "guard", "ok": False, "detail": blk["guard"]["detail"]}]})
        if blk["guard"]["unresolved"]:
            raise ManagerRefused("an earlier goal is unresolved (E-STOP level): " + str(blk["guard"]["unresolved"].get("detail")), {"checks": checks})
        if any(not c["ok"] for c in checks):
            bad = "; ".join(f"{c['name']}: {c['detail']}" for c in checks if not c["ok"])
            raise ManagerRefused("real motion cannot be enabled: " + bad, {"checks": checks})
        with self._lock:
            if attempt != self._enable_attempt or self._closed:
                raise ManagerRefused("the enable attempt was cancelled during guard startup / preflight", {"checks": checks})
            self._epoch_counter += 1
            epoch = self._epoch_counter
            ttl = float(tg.limits["enable_ttl_s"])
            self._enable_results.pop(epoch, None)
        if not self._send_guard(tg.name, {"cmd": "enable", "epoch": epoch, "arm": arm, "ttl_s": ttl}):
            raise ManagerRefused("the motion guard could not be reached", {"checks": checks})
        with self._enable_cv:
            end = time.monotonic() + ENABLE_WAIT_S
            while epoch not in self._enable_results and time.monotonic() < end:
                self._enable_cv.wait(0.1)
            res = self._enable_results.pop(epoch, None)
            if res is not None and res.get("ok"):
                if self._commit_hook is not None:
                    self._commit_hook()
                why = None if attempt == self._enable_attempt else "the enable attempt was cancelled (disable / stop / control change) while the guard answered"
                why = why or self._gen_refusal(generation)
                if why is None:
                    self._enable = {"target": tg.name, "arm": arm, "epoch": epoch, "deadline": time.monotonic() + ttl, "ttl_s": ttl,
                                    "t": time.monotonic()}
                    self._disabled_reason = None
                    return {"epoch": epoch, "expires_in_s": ttl, "arm": arm, "target": tg.name}
                self._send_guard(tg.name, {"cmd": "disable", "reason": f"enable epoch {epoch} cancelled: {why}"})
                raise ManagerRefused(why + " (the guard was told to disable)", {"checks": checks})
        # D7: the command was sent: a late guard must not end up enabled while the manager is not
        self._send_guard(tg.name, {"cmd": "disable", "reason": f"enable epoch {epoch} was not confirmed to the manager"})
        if res is None:
            raise ManagerRefused("the motion guard did not answer the enable request in time; a disable was REQUESTED (sent, not "
                                 "acknowledged: the guard may still process the enable first). The manager treats real motion as "
                                 "disabled and refuses start / confirm; check the guard status before trying again", {"checks": checks})
        raise ManagerRefused("the motion guard refused to enable: " + str(res.get("reason")), {"checks": res.get("checks") or checks})

    def disable_real(self, reason: str = "disabled") -> dict:
        """Switch real motion off (idempotent).  Safe at any time; does not touch a running job (use stop())."""
        with self._lock:
            self._enable_attempt += 1                              # G2: also cancels an enable attempt that is waiting for the guard
            was = self._enable
            self._enable = None
            self._disabled_reason = reason if (was is not None or self._disabled_reason is None) else self._disabled_reason
            names = [n for n, ap in self._agents.items() if ap.alive() and not self._targets[n].is_mock]
        for n in names:
            self._send_guard(n, {"cmd": "disable", "reason": reason})
        return {"enabled": False, "was_enabled": was is not None, "reason": self._disabled_reason}

    def _enable_valid(self, tg, epoch, arm=None) -> str | None:
        """None when `epoch` is the current, unexpired enable of this target (and arm); else why not."""
        with self._lock:
            en = self._enable
            if en is None or en["target"] != tg.name:
                return f"real motion is not enabled ({self._disabled_reason or 'no enable'})"
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch != en["epoch"]:
                return f"the enable epoch {epoch!r} is not the current one: enable real motion again"
            if time.monotonic() >= en["deadline"]:
                return "the enable switch has expired"
            if arm is not None and arm != en["arm"]:
                return f"enabled for {en['arm']}, not {arm}"
        return None

    def control_changed(self, reason: str, generation=None) -> dict:
        """The controlling page changed (take-over, release, silence).  A real job -> software stop, then disable; real enabled without a
        job -> disable; mock: nothing."""
        with self._lock:
            if generation is not None:
                self._control_gen = max(self._control_gen, generation)      # recorded synchronously, before anything else
            self._enable_attempt += 1
            js = self._job
            running_real = js is not None and js.real and js.state in RUNNING_STATES
            enabled = self._enable is not None
        if running_real:
            r = self.stop()
            self.disable_real(f"controlling page changed: {reason}")
            return {"action": "stopped", "reason": reason, "stop": r}
        if enabled:
            self.disable_real(f"controlling page changed: {reason}")
            return {"action": "disabled", "reason": reason}
        return {"action": "none", "reason": reason}

    def status(self, target: str) -> dict:
        tg = self._target(target)
        real = {"real": self._real_block(tg)} if not tg.is_mock else {}
        if not tg.allow_motion:
            return {"target": target, "available": False, "reason": f"target {target} does not allow motion "
                    "(allow_motion is false in config/targets.yaml; switching it on is the operator's decision)",
                    "stack": self._stack_state(target), "job": self.job(), **real}
        problems = T.motion_problems(tg, T.env_for(tg))
        if problems:
            return {"target": target, "available": False, "reason": "; ".join(problems), "job": self.job(), **real}
        self._ensure_agent(tg)
        if not tg.is_mock:
            real = {"real": self._real_block(tg)}
        with self._lock:
            info = dict(self._agent_info.get(target, {}))
            ap = self._agents.get(target)
            return {"target": target, "available": True, "agent_running": bool(ap and ap.alive()),
                    "agent": info.get("status"), "agent_age_s": None if "t_rx" not in info else time.monotonic() - info["t_rx"],
                    "agent_cancels": list(info.get("cancels", [])), "agent_pid": ap.pid if ap else None,
                    "agent_refused": info.get("refused"), "stack": self._stack_state(target), "job": self.job(), **real}

    # ------------------------------------------------------------------ agent
    def _ensure_agent(self, tg: T.Target) -> bool:
        with self._lock:
            if self._closed:
                return False
            ap = self._agents.get(tg.name)
            if ap is not None and ap.alive():
                return True
            if time.monotonic() - self._agent_last_start.get(tg.name, -1e9) < 5.0:
                return False                                   # do not respawn in a tight loop
            if T.motion_problems(tg, T.env_for(tg)):
                return False
            self._agent_last_start[tg.name] = time.monotonic()
            info = self._agent_info.setdefault(tg.name, {"cancels": collections.deque(maxlen=30)})
            info.pop("refused", None)

            def on_line(line, name=tg.name):
                if line is None:
                    return
                try:
                    o = json.loads(line)
                except ValueError:
                    return
                with self._lock:
                    inf = self._agent_info.setdefault(name, {"cancels": collections.deque(maxlen=30)})
                    if o.get("event") == "status":
                        inf["status"], inf["t_rx"] = o, time.monotonic()
                    elif o.get("event") == "cancel":
                        inf["cancels"].append(dict(o, t=time.time()))
                    elif o.get("event") == "refused":
                        inf["refused"] = o
                    elif o.get("event") in GUARD_EVENTS:
                        self._on_guard_event(name, inf, o)
            ap = GroupProcess(self.agent_argv + ["--target", tg.name, "--targets-config", self.config_path], self._proc_env(tg),
                              cwd=str(VLA_HUB_ROOT), on_line=on_line, stdin=True)
            try:
                ap.start()
            except OSError as e:
                info["refused"] = {"reason": f"cannot start the agent: {e}"}
                return False
            self._agents[tg.name] = ap
            return True

    def _on_guard_event(self, name, inf, o):
        """Called under self._lock from the pump thread."""
        ev = o["event"]
        inf.setdefault("events", collections.deque(maxlen=60)).append(dict(o, t=time.monotonic()))
        if ev == "enable_result":
            self._enable_results[o.get("epoch")] = o
            self._enable_cv.notify_all()
        elif ev == "disabled":
            en = self._enable
            if en is not None and en["target"] == name:
                self._enable, self._disabled_reason = None, str(o.get("reason"))
            elif self._disabled_reason is None:
                self._disabled_reason = str(o.get("reason"))
        elif ev == "unresolved":
            inf["unresolved"] = o
            self._enable, self._disabled_reason = None, "an unresolved goal (E-STOP level): " + str(o.get("detail"))
        elif ev == "unresolved_cleared":
            inf.pop("unresolved", None)
        elif ev == "exit":
            self._enable, self._disabled_reason = None, "the motion guard exited"
        js = self._job
        if js is not None and js.real and js.target == name and ev in ("revoked", "unresolved", "lease_end", "lease", "lease_denied"):
            js.guard_events.append(dict(o))
            if js.finished is not None:                            # a report after the job finished still updates the record / live status
                res = dict(js.result or {})
                res["guard_reports"] = [dict(e) for e in js.guard_events]
                finding = self._guard_finding(js, res.get("status")) if res.get("status") in ("completed", "stopped", "refused") else None
                if finding:
                    res = self._downgrade(res, finding)
                    self._patch_record(js, {"status": res["status"], "reason": res["reason"], "guard_reports": res["guard_reports"]})
                else:
                    self._patch_record(js, {"guard_reports": res["guard_reports"]})
                js.result = res

    # ------------------------------------------------------------------ stack (mock only)
    def _stack_state(self, target):
        with self._lock:
            s = self._stacks.get(target)
            if s is None:
                return {"state": "none"}
            p = s["proc"]
            return {"state": "running" if p.alive() else "exited", "pid": p.pid, "pgid": p.pgid, "returncode": p.returncode,
                    "started": s["started"], "log": s["log"], "stopping": s.get("stopping", False)}

    def domain_nodes(self, tg: T.Target, spin_s: float = 2.0) -> list:
        """Nodes currently on the target's domain (ros2cli helper nodes excluded).  Raises ManagerRefused if ros2 is missing."""
        if shutil.which("ros2") is None:
            raise ManagerRefused("the ros2 command is not on PATH: source /opt/ros/humble/setup.bash in the server's environment")
        try:
            r = subprocess.run(["ros2", "node", "list", "--no-daemon", "--spin-time", str(spin_s)], env=T.env_for(tg),
                               capture_output=True, text=True, timeout=30, start_new_session=True)
        except subprocess.TimeoutExpired:
            raise ManagerRefused("`ros2 node list` timed out: cannot tell whether the domain is free") from None
        if r.returncode != 0:
            raise ManagerRefused(f"`ros2 node list` failed ({r.returncode}): {r.stderr.strip()[:200]}")
        return [n for n in r.stdout.split() if n.startswith("/") and not n.startswith("/_ros2cli")]

    def start_stack(self, target: str, generation=None) -> dict:
        with self._lock:
            self._commit_check(generation)
        tg = self._target(target)
        if not tg.can_start_stack():
            raise ManagerRefused(f"target {target} has no startable stack (stack_launch missing, motion not allowed, or domain "
                                 f"{T.REAL_DOMAIN}): this path never starts a real stack (the real driver has its own button, a systemd unit)")
        if T.env_problems(tg, T.env_for(tg)):
            raise ManagerRefused("internal: target env mismatch")
        with self._lock:
            s = self._stacks.get(target)
            if s and s["proc"].anything_alive():
                raise ManagerRefused(f"the stack of {target} is already running (pid {s['proc'].pid})")
        nodes = self.domain_nodes(tg)                           # (slow: subprocess, outside the lock)
        with self._lock:
            ap = self._agents.get(target)
            own_agent = bool(ap and ap.alive())
        if own_agent and AGENT_NODE in nodes:                  # our own target agent (a ROS node) is not a foreign node: count it once
            nodes.remove(AGENT_NODE)
        if nodes:
            raise ManagerRefused(f"ROS domain {tg.ros_domain_id} is not free: {len(nodes)} node(s) present: {nodes}", nodes)
        logdir = self.store / ".stacks"
        logdir.mkdir(exist_ok=True)
        log = logdir / f"{target}_{dt.datetime.now():%Y%m%d_%H%M%S}.log"
        proc = GroupProcess(["nice", "-n", "19", *tg.stack_launch], T.env_for(tg), cwd=str(VLA_HUB_ROOT), log_path=str(log))
        proc.open_log()                                         # disk access outside the lock (D2)
        with self._lock:
            try:
                self._commit_check(generation)                  # G1: the control generation is validated where the stack is COMMITTED (after the slow discovery)
                if self._closed:
                    raise ManagerRefused("manager is shut down")
                s = self._stacks.get(target)
                if s and s["proc"].anything_alive():
                    raise ManagerRefused(f"the stack of {target} is already running (pid {s['proc'].pid})")
                proc.start()
            except ManagerRefused:
                proc.close_log()
                raise
            except OSError:
                proc.close_log()
                raise
            self._stacks[target] = {"proc": proc, "started": time.time(), "log": str(log)}
        return self._stack_state(target)

    def stop_stack(self, target: str, int_grace: float = 15.0, generation=None) -> dict:
        """SIGINT to the group of the stack WE started, SIGTERM/SIGKILL (to that group only) after the grace.  G1: the control generation
        is validated where the stop is committed (a former controlling page cannot stop a stack after a take-over)."""
        with self._lock:
            self._commit_check(generation)
            s = self._stacks.get(target)
            if s is None:
                return {"state": "none"}
            s["stopping"] = True
        gone = s["proc"].shutdown(int_grace=int_grace, term_grace=5.0)
        out = self._stack_state(target)
        out["group_gone"] = gone
        return out

    def stack_log_tail(self, target: str, lines: int = 60) -> list:
        with self._lock:
            s = self._stacks.get(target)
        if s is None:
            return []
        return list(s["proc"].tail)[-lines:]

    # ------------------------------------------------------------------ spec -> argv
    def _spec_args(self, spec: dict, plan_only: bool):
        if not isinstance(spec, dict):
            raise ManagerRefused("spec must be a mapping")
        allowed = {"target", "arm", "source", "slice", "speed", "allow_faster", "limits"}
        if set(spec) - allowed:
            raise ManagerRefused(f"unknown spec key(s) {sorted(set(spec) - allowed)}")
        tg = self._target(spec.get("target"))
        arm = spec.get("arm")
        if arm not in tg.arms:
            raise ManagerRefused(f"target {tg.name} has no arm {arm!r}")
        src = spec.get("source")
        if not isinstance(src, dict) or src.get("type") not in ("dataset", "run") or not isinstance(src.get("path"), str) or not src["path"]:
            raise ManagerRefused("source must be {type: dataset|run, path: str, ...}")
        a = ["--target", tg.name, "--targets-config", self.config_path, "--arm", arm]
        if src["type"] == "dataset":
            ep = src.get("episode", 0)
            if isinstance(ep, bool) or not isinstance(ep, int) or ep < 0:
                raise ManagerRefused("source.episode must be a non-negative integer")
            sig = src.get("signal", "state")
            if sig not in ("state", "action"):
                raise ManagerRefused("dataset signal must be state or action")
            a += ["--dataset", src["path"], "--episode", str(ep), "--signal", sig]
        else:
            sig = src.get("signal", "measured")
            if sig not in ("measured", "commanded"):
                raise ManagerRefused("run signal must be measured or commanded")
            a += ["--run", src["path"], "--signal", sig]
        if not tg.is_mock:
            if spec.get("limits") or spec.get("allow_faster"):
                raise ManagerRefused("a real target accepts no limit overrides and no allow_faster")
            if src["type"] == "run" and src.get("signal", "measured") == "commanded":
                raise ManagerRefused("on a real target an inference run is replayed from its measured states only")
            sp = spec.get("speed")
            if sp is not None and _finite(sp, "speed", 0.05, 1.5) > tg.limits["speed_max"]:
                raise ManagerRefused(f"speed {sp:g} is above the target's speed_max {tg.limits['speed_max']:g}")
        sl = spec.get("slice") or {}
        if set(sl) - {"start_s", "end_s"}:
            raise ManagerRefused("slice keys: start_s, end_s")
        if sl.get("start_s") is not None:
            a += ["--start-s", repr(_finite(sl["start_s"], "slice.start_s", 0.0))]
        if sl.get("end_s") is not None:
            a += ["--end-s", repr(_finite(sl["end_s"], "slice.end_s", 0.0))]
        if spec.get("speed") is not None:
            a += ["--speed", repr(_finite(spec["speed"], "speed", 0.05, 1.5))]
        if spec.get("allow_faster") is True:
            a.append("--allow-faster")
        for k, v in (spec.get("limits") or {}).items():
            if k not in LIMIT_KEYS:
                raise ManagerRefused(f"unknown limit {k!r}")
            a += ["--" + k.replace("_", "-"), repr(_finite(v, k, 0.0))]
        if plan_only:
            a.append("--plan-only")
        return tg, a

    # ------------------------------------------------------------------ plan
    def plan(self, spec: dict, generation=None) -> dict:
        """Offline plan (job with --plan-only, no ROS node).  Returns the plan event; ManagerRefused carries the refusal reason
        (and .detail = the result event, e.g. with suggested_speed)."""
        tg, args = self._spec_args(spec, True)
        with self._lock:
            self._commit_check(generation)
            if self._closed:
                raise ManagerRefused("manager is shut down")
            if (self._job is not None and self._job.state in RUNNING_STATES) or self._plan_proc is not None:
                raise ManagerRefused("a job is running")
            proc = GroupProcess(self.job_argv + args, self.offline_env(), cwd=str(VLA_HUB_ROOT))
            events = []

            def on_line(line):
                if line:
                    try:
                        o = json.loads(line)
                        if isinstance(o, dict) and "event" in o:
                            events.append(o)
                    except ValueError:
                        pass
            proc.on_line = on_line
            self._plan_proc = proc
            proc.start()
        try:
            if not proc.wait_exited(PLAN_TIMEOUT_S):
                proc.shutdown(int_grace=1.0, term_grace=1.0)
                raise ManagerRefused(f"planning did not finish within {PLAN_TIMEOUT_S:g} s")
            time.sleep(0.05)
            plan = next((e for e in events if e["event"] == "plan"), None)
            result = next((e for e in reversed(events) if e["event"] == "result"), None)
            if plan is None or result is None or result.get("status") != "completed":
                reason = (result or {}).get("reason") or ("planning job ended without a result: " + " | ".join(list(proc.tail)[-5:]))
                raise ManagerRefused(reason, result)
            return plan
        finally:
            if proc.anything_alive():
                proc.shutdown(int_grace=1.0, term_grace=1.0)
            with self._lock:
                self._plan_proc = None

    # ------------------------------------------------------------------ job
    def start(self, spec: dict, epoch=None, generation=None) -> dict:
        tg, args = self._spec_args(spec, False)
        if not tg.allow_motion:
            raise ManagerRefused(f"target {tg.name} does not allow motion (allow_motion is false in config/targets.yaml)")
        probs = T.motion_problems(tg, T.env_for(tg))
        if probs:
            raise ManagerRefused("; ".join(probs))
        if tg.is_mock:
            if epoch is not None:
                raise ManagerRefused("an enable epoch is only for a real target")
        else:
            why = self._enable_valid(tg, epoch, spec.get("arm"))
            if why:
                raise ManagerRefused(why)
        env = self._proc_env(tg)
        if self._env_hook is not None:
            env = self._env_hook(tg, env)
        if not self._ensure_agent(tg):
            with self._lock:
                ap = self._agents.get(tg.name)
                if not (ap and ap.alive()):
                    raise ManagerRefused(f"the target agent of {tg.name} is not running, motion is not started without its software stop")
        with self._lock:
            self._commit_check(generation)                         # G1: the control generation is validated where the job is committed
            if not tg.is_mock:
                why = self._enable_valid(tg, epoch, spec.get("arm"))    # ... and so is the enable (same critical section)
                if why:
                    raise ManagerRefused(why)
            if self._closed:
                raise ManagerRefused("manager is shut down")
            if (self._job is not None and self._job.state in RUNNING_STATES) or self._plan_proc is not None:
                raise ManagerRefused("a job is already running (one job at a time)")
            base = f"{dt.datetime.now():%Y%m%d_%H%M%S}_replay_{tg.name}"
            run_dir, n = self.store / base, 1
            while run_dir.exists():
                n += 1
                run_dir = self.store / f"{base}_{n}"
            js = _Job(spec, self.job_argv + args + ["--out", str(run_dir)], run_dir, env, tg)
            js.epoch = epoch
            if not tg.is_mock:
                js.secret = secrets.token_hex(24)                  # per job; given to the guard (stdin) and to the job (environment)
                env = dict(env, **{GUARD_SECRET_ENV: js.secret})
            proc = GroupProcess(js.argv, env, cwd=str(VLA_HUB_ROOT), on_line=lambda line, j=js: self._on_job_line(j, line), stdin=True)
            js.proc = proc
            self._job = js
            try:
                proc.start()
            except OSError as e:
                self._job = None
                raise ManagerRefused(f"cannot start the job: {e}") from None
            if not tg.is_mock:
                self._send_guard(tg.name, {"cmd": "job", "pid": proc.pid, "secret": js.secret, "node": JOB_NODE})
        return {"run_dir": str(run_dir), "pid": proc.pid}

    # ------------------------------------------------------------------ model runs (phase 5 stage 2; MOCK ONLY)
    def policy_active(self) -> bool:
        """True while a model-run job runs (the inference server may not be unloaded then)."""
        with self._lock:
            js = self._job
            return bool(js is not None and js.kind == "policy" and (js.state in RUNNING_STATES or (js.proc is not None and js.proc.anything_alive())))

    def _policy_args(self, spec: dict):
        """Validated model-run spec -> (target, job argv tail, camera slots).  Raises ManagerRefused.  The spec was resolved by the API from
        catalog ids; every path is checked here again."""
        if not isinstance(spec, dict):
            raise ManagerRefused("spec must be a mapping")
        tg = self._target(spec.get("target"))
        if not tg.is_mock:                                         # the first and the only thing that matters for a real target
            raise ManagerRefused(f"{MOCK_ONLY_TEXT} (target {tg.name} is not a mock target)")
        if set(spec) - POLICY_SPEC_KEYS:
            raise ManagerRefused(f"unknown spec key(s) {sorted(set(spec) - POLICY_SPEC_KEYS)}")
        arm, mode = spec.get("arm"), spec.get("mode")
        if arm not in tg.arms:
            raise ManagerRefused(f"target {tg.name} has no arm {arm!r}")
        if mode not in ("observe", "execute"):
            raise ManagerRefused("mode must be observe or execute")
        model, rc, srv, src = spec.get("model"), spec.get("rollout_config"), spec.get("server"), spec.get("source")
        if not (isinstance(model, dict) and isinstance(model.get("id"), str) and model["id"]):
            raise ManagerRefused("model.id is required")
        if not (isinstance(rc, dict) and isinstance(rc.get("path"), str)):
            raise ManagerRefused("rollout_config.path is required")
        rp = Path(rc["path"]).expanduser().resolve()
        store_cfgs = (self.store.parent / "rollout_configs").resolve()               # <store>/rollout_configs: made by the Add a model page
        if rp.parent not in (GROOT_DIR.resolve(), store_cfgs) or not (rp.name.startswith("rollout_config") and rp.name.endswith(".yaml")) or not rp.is_file():
            raise ManagerRefused(f"rollout config {rc['path']!r} is not a rollout_config*.yaml of tools/groot_inference or of the hub store")
        if not (isinstance(srv, dict) and srv.get("host") == "127.0.0.1" and isinstance(srv.get("port"), int) and not isinstance(srv["port"], bool)
                and 1024 <= srv["port"] <= 65535):
            raise ManagerRefused("server must be {host: 127.0.0.1, port: int}: only the local inference server is used")
        if not (isinstance(src, dict) and isinstance(src.get("path"), str) and Path(src["path"]).expanduser().is_dir()):
            raise ManagerRefused("source.path must be a dataset directory")
        ep = src.get("episode", 0)
        if isinstance(ep, bool) or not isinstance(ep, int) or ep < 0:
            raise ManagerRefused("source.episode must be a non-negative integer")
        end = spec.get("camera_end", "loop")
        if end not in ("loop", "hold"):
            raise ManagerRefused("camera_end must be loop or hold")
        lim = spec.get("limits") or {}
        if set(lim) - set(POLICY_LIMIT_KEYS):
            raise ManagerRefused(f"unknown limit(s) {sorted(set(lim) - set(POLICY_LIMIT_KEYS))}")
        a = ["--target", tg.name, "--targets-config", self.config_path, "--arm", arm, "--mode", mode, "--rollout-config", str(rp),
             "--server-host", srv["host"], "--server-port", str(srv["port"]), "--model-id", model["id"],
             "--dataset", str(Path(src["path"]).expanduser()), "--episode", str(ep), "--camera-end", end]
        for flag, key in (("--model-backend", "backend"), ("--model-profile", "profile"), ("--model-checkpoint", "checkpoint"),
                          ("--model-sha", "sha256")):
            if isinstance(model.get(key), str) and model[key]:
                a += [flag, model[key]]
        if isinstance(model.get("step"), int) and not isinstance(model["step"], bool):
            a += ["--model-step", str(model["step"])]
        if src.get("dataset_id"):
            a += ["--dataset-id", str(src["dataset_id"])]
        if model.get("stub") is True:
            a.append("--stub")
        for k, flag in (("time_limit_s", "--time-limit-s"), ("max_dev_deg", "--max-dev-deg"), ("max_segments", "--max-segments")):
            if k in lim:
                v = _finite(lim[k], k, 0.0, 600.0)
                a += [flag, str(int(v)) if k == "max_segments" else repr(v)]
        try:
            from . import policy_source as PS
            rc_cams = PS.rollout_cameras(rp)
            slots = [(n, c["topic"], c["expected_size"]) for n, c in rc_cams["cameras"].items()]
        except Exception as e:                                      # noqa: BLE001
            raise ManagerRefused(f"cannot read the cameras of {rp.name}: {e}") from None
        if not slots:
            raise ManagerRefused(f"{rp.name} lists no cameras")
        chk = PS.source_check(src["path"], arm, rc_cams["cameras"])      # the episode must have the config's camera keys and the arm's joints
        if chk["problems"]:
            raise ManagerRefused("; ".join(chk["problems"]))
        if rc_cams["fit"]:                                         # fit configs: the mock cameras publish the dataset's own frame size (what its real camera delivers)
            if len(chk["sizes"]) != len(slots):
                raise ManagerRefused(f"cannot read the frame size of the dataset's videos (meta/info.json) for {rp.name}")
            slots = [(n, t, chk["sizes"][n]) for n, t, _ in slots]
        return tg, a, slots, (src["path"], ep, arm, end)

    def start_policy(self, spec: dict, generation=None) -> dict:
        """Start a model run (observe or execute) on a MOCK target: the dataset camera player first, then the job (client venv python).
        Refused for every other target (here, not only in the page).  One job at a time (a replay or a model run)."""
        tg, args, slots, (ds_path, ep, arm, end) = self._policy_args(spec)
        if not tg.allow_motion:
            raise ManagerRefused(f"target {tg.name} does not allow motion (allow_motion is false in config/targets.yaml)")
        probs = T.motion_problems(tg, T.env_for(tg))
        if probs:
            raise ManagerRefused("; ".join(probs))
        for p in (self.policy_argv[0], self.player_argv[0]):
            if not os.path.isfile(p) or not os.access(p, os.X_OK):
                raise ManagerRefused(f"client venv python not found: {p}")
        env = self._proc_env(tg)
        if self._env_hook is not None:
            env = self._env_hook(tg, env)
        if not self._ensure_agent(tg):
            with self._lock:
                ap = self._agents.get(tg.name)
                if not (ap and ap.alive()):
                    raise ManagerRefused(f"the target agent of {tg.name} is not running, motion is not started without its software stop")
        with self._lock:
            prev = self._job
        if prev is not None and prev.aux and prev.state not in RUNNING_STATES:       # the previous run's camera player must be gone first (same topics)
            prev.aux_stopping = True
            for _, p in list(prev.aux):
                if not p.shutdown(int_grace=2.0, term_grace=2.0):
                    raise ManagerRefused("the previous run's camera player could not be stopped")
        with self._lock:
            self._commit_check(generation)
            if self._closed:
                raise ManagerRefused("manager is shut down")
            if (self._job is not None and self._job.state in RUNNING_STATES) or self._plan_proc is not None:
                raise ManagerRefused("a job is already running (one job at a time)")
            base = f"{dt.datetime.now():%Y%m%d_%H%M%S}_policy_{tg.name}"
            run_dir, n = self.store / base, 1
            while run_dir.exists():
                n += 1
                run_dir = self.store / f"{base}_{n}"
        player = None
        try:
            cam_args = []
            for name, topic, (w, h) in slots:
                cam_args += ["--camera", f"{name}={topic}={w}x{h}"]
            ready, err, info = threading.Event(), [], {}

            def on_pline(line):
                if not line:
                    return
                try:
                    o = json.loads(line)
                except ValueError:
                    return
                if o.get("event") == "ready":
                    info.update(o)
                    ready.set()
                elif o.get("event") == "error":
                    err.append(str(o.get("reason")))
                    ready.set()
            logdir = self.store / ".stacks"                      # the player's log (the run directory must stay empty for the job)
            logdir.mkdir(exist_ok=True)
            go_file = logdir / f"{run_dir.name}_camera_go"       # the job creates it right before its first query: the player then plays from frame 0
            player = GroupProcess(self.player_argv + ["--dataset", str(Path(ds_path).expanduser()), "--episode", str(ep), "--arm", arm,
                                                      "--end", end, "--go-file", str(go_file),
                                                      "--playback", "state_synced", "--sync-state-topic", tg.arms[arm].state_topic,
                                                      "--sync-joints", ",".join(tg.arms[arm].joint_names), *cam_args], env, cwd=str(VLA_HUB_ROOT), on_line=on_pline,
                                  log_path=str(logdir / f"{run_dir.name}_camera_player.log"))
            player.start()
            if not ready.wait(PLAYER_READY_WAIT_S) or err or not player.alive():
                why = err[0] if err else "the camera player did not report ready" + (" and exited" if not player.alive() else "")
                raise ManagerRefused(f"mock cameras: {why}")
            full = self.policy_argv + args + ["--camera-pid", str(player.pid), "--camera-pgid", str(player.pgid),
                                              "--camera-hz", repr(float(info.get("hz") or 0.0)), "--camera-mode", str(info.get("mode") or "video"),
                                              "--camera-go-file", str(go_file),
                                              "--camera-playback", str(info.get("playback") or "wall_clock"),
                                              "--camera-frames", str(int(info.get("sync_frames") or 0)),
                                              "--out", str(run_dir)]
            with self._lock:
                self._commit_check(generation)
                if self._closed:
                    raise ManagerRefused("manager is shut down")
                if (self._job is not None and self._job.state in RUNNING_STATES) or self._plan_proc is not None:
                    raise ManagerRefused("a job is already running (one job at a time)")
                js = _Job(dict(spec, kind="policy"), full, run_dir, env, tg)
                js.kind = "policy"
                js.aux = [("camera_player", player)]
                proc = GroupProcess(js.argv, env, cwd=str(VLA_HUB_ROOT), on_line=lambda line, j=js: self._on_job_line(j, line), stdin=True)
                js.proc = proc
                self._job = js
                try:
                    proc.start()
                except OSError as e:
                    self._job = None
                    raise ManagerRefused(f"cannot start the job: {e}") from None
            player = None                                         # owned by the job now (stopped when it ends)
        finally:
            if player is not None:
                player.shutdown(int_grace=2.0, term_grace=2.0)
        return {"run_dir": str(run_dir), "pid": proc.pid, "camera_player_pid": js.aux[0][1].pid}

    def _stop_aux_async(self, js: _Job):
        js.aux_stopping = True

        def work():
            for _, p in list(js.aux):
                try:
                    p.shutdown(int_grace=2.0, term_grace=2.0)
                except Exception:                                   # noqa: BLE001
                    pass
        threading.Thread(target=work, name="stop-aux", daemon=True).start()

    def _on_job_line(self, js: _Job, line):
        with self._lock:
            if line is None:
                js.stream_ended = True
                return
            try:
                o = json.loads(line)
            except ValueError:
                js.proc_tail.append(line)
                return
            if not (isinstance(o, dict) and "event" in o):
                js.proc_tail.append(line)
                return
            if js.result_seen:
                return                                             # G4: nothing is processed after `result`
            seq = o.get("seq")
            if not (isinstance(seq, int) and not isinstance(seq, bool) and seq >= 1):
                js.proc_tail.append(f"[ignored: a protocol line without a valid sequence number: {line[:160]}]")
                return                                             # G4: an unnumbered / non-integer line is never processed (its order is unknown)
            if js.last_seq is not None and seq <= js.last_seq:
                return                                             # G4: an older (or duplicate) line never changes state
            js.last_seq = seq
            ev = o["event"]
            if ev == "plan":
                js.plan = o
            elif ev == "await":
                js.awaiting = js.last_await = o
                js.state = AWAIT_STATES.get(o.get("step"), js.state)
            elif ev == "path_check_progress":
                js.path_progress = o
            elif ev == "policy_progress":
                js.policy = o
                if js.awaiting is None and js.state in ("planning", "awaiting_confirm", "replay_wait"):
                    js.state = "replaying"                     # a model run that asked nothing more (observe mode has no goal to start it)
            elif ev == "progress":
                if js.awaiting is not None:
                    return  # only confirm() may consume a pending operator confirmation
                js.last_progress = o
                if o.get("phase") in ("approach", "replay"):
                    js.state = "approaching" if o["phase"] == "approach" else "replaying"
                js.awaiting = None
            elif ev == "result":
                js.result_seen = True
                js.awaiting = None
                res = self._annotate_result(js, o)
                if js.real and res.get("status") in ("completed", "stopped", "refused"):
                    js.raw_result, js.raw_t = res, time.monotonic()      # G3: decided together with the guard (monitor)
                else:
                    self._finalize(js, res)

    def _finalize(self, js: _Job, res: dict):
        """Under self._lock.  The final result of a job; a real job's guard reports are part of it (and of run.json)."""
        if js.real:
            res = dict(res, guard_reports=[dict(e) for e in js.guard_events])
        js.result, js.raw_result = res, None
        js.state, js.awaiting, js.finished = "finished", None, time.time()
        if js.real:
            self._patch_record(js, {"guard_reports": res["guard_reports"], **({"status": res["status"], "reason": res["reason"]}
                                                                              if res.get("downgraded_from") else {})})

    def _patch_record(self, js: _Job, upd: dict):
        """Queue an update of the job's run.json (never touches the disk in the caller's thread: D2)."""
        self._queue_record(js.run_dir, upd)

    def _queue_record(self, run_dir, upd: dict):
        with self._rec_cv:
            self._rec_q.append((Path(run_dir), upd))
            self._rec_cv.notify()

    RECORD_RETRIES = 4                          # round 5 (1.4): attempts per patch before "record not saved" is kept
    RECORD_RETRY_PAUSE_S = 0.2                  # pause between attempts (the writer thread sleeps, never under the manager lock)

    @staticmethod
    def _write_patch(run_dir: Path, upd: dict) -> bool:
        """One attempt: read run.json, merge, replace atomically.  Raises on any problem.  False when the run has no run.json at all (a job
        that died before it wrote one): there is no saved record that could be out of date, so that is not a failed write."""
        rp = run_dir / "run.json"
        if not rp.is_file():
            return False
        rec = json.loads(rp.read_text())
        rec.update(upd)
        tmp = run_dir / "run.json.tmp3"
        tmp.write_text(json.dumps(rec, indent=1, default=str))
        os.replace(tmp, rp)
        return True

    def _record_worker(self):
        while True:
            with self._rec_cv:
                while not self._rec_q:
                    if self._closed:                              # the queue is drained first: nothing queued is dropped on shutdown
                        return
                    self._rec_cv.wait(0.5)
                run_dir, upd = self._rec_q.popleft()
                self._rec_busy = True
                key = str(run_dir)
                old = self._rec_failed.get(key)
                if old is not None:
                    upd = {**old["pending"], **upd}              # a patch that earlier failed rides along with the next one of that run
            err, wrote = None, False
            for attempt in range(1, self.RECORD_RETRIES + 1):
                try:
                    wrote = self._write_patch(run_dir, upd)
                    err = None
                    break
                except Exception as e:                             # noqa: BLE001 - the writer must survive anything
                    err = e
                    if attempt < self.RECORD_RETRIES:
                        time.sleep(self.RECORD_RETRY_PAUSE_S)
            with self._rec_cv:
                if err is None:
                    self._rec_failed.pop(key, None)
                    if not wrote:
                        self._rec_norecord.add(key)
                else:
                    prev = self._rec_failed.get(key)
                    self._rec_failed[key] = {"reason": f"{type(err).__name__}: {err}", "since": prev["since"] if prev else time.time(),
                                             "attempts": self.RECORD_RETRIES + (prev["attempts"] if prev else 0), "pending": dict(upd),
                                             "fields": sorted(upd)}
                self._rec_busy = False
                self._rec_cv.notify_all()

    def record_state(self, run_dir) -> dict:
        """The save state of one run's run.json: {"saved": bool, "pending": queued patches, "error": reason or None, "fields": [...]}.
        saved False = a patch could not be written after the retries (the saved run record may be out of date)."""
        key = str(Path(run_dir))
        with self._rec_cv:
            f = self._rec_failed.get(key)
            pending = sum(1 for rd, _ in self._rec_q if str(rd) == key)
            return {"saved": f is None, "no_record": key in self._rec_norecord, "pending": pending, "error": f["reason"] if f else None, "fields": list(f["fields"]) if f else [],
                    "since": f["since"] if f else None}

    def flush_records(self, timeout: float = 5.0) -> bool:
        """Wait (bounded) until every queued run.json patch was written.  False when the wait timed out or any patch could not be
        written (see record_state)."""
        end = time.monotonic() + timeout
        with self._rec_cv:
            while self._rec_q or self._rec_busy:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._rec_cv.wait(left)
            return not self._rec_failed

    def _guard_finding(self, js: _Job, raw_status=None):
        """(finding text or None) about THIS job's leases from the guard's reports: unresolved, or revoked-by-the-guard.  For a raw `stopped`
        result a revocation by the guard is the expected end of a software stop, but only with PROOF in the report itself: the standstill
        verified and the goal's end shown (terminal status seen, or the sender gone with nothing sent) - G3."""
        ev = js.guard_events
        for e in reversed(ev):
            if e.get("event") == "unresolved":
                return f"the guard reports goal {e.get('goal_uuid')} unresolved: {e.get('detail')}"
        for e in reversed(ev):
            if e.get("event") != "revoked":
                continue
            if raw_status == "stopped":
                lacks = []
                if e.get("standstill_verified") is not True:
                    lacks.append("the standstill was not verified")
                if not (e.get("terminal_seen") is True or e.get("never_seen_sender_gone") is True):
                    lacks.append("the end of the goal was not shown")
                if lacks:
                    return (f"the guard's revocation of goal {e.get('uuid')} ({e.get('reason')}) lacks proof: " + " and ".join(lacks)
                            + f"; terminal_seen={e.get('terminal_seen')}, standstill_verified={e.get('standstill_verified')}")
            elif e.get("revoked_by_guard"):
                return (f"the guard revoked the lease of goal {e.get('uuid')} ({e.get('reason')}); terminal_seen={e.get('terminal_seen')}, "
                        f"standstill_verified={e.get('standstill_verified')}")
        return None

    def _downgrade(self, raw: dict, finding: str) -> dict:
        return dict(raw, status="failed", downgraded_from=raw.get("status"), guard_finding=finding,
                    reason=f"the job reported {raw.get('status')!r} but {finding}: check the arm, E-STOP if it moves")

    def _reconcile_real_result(self, js: _Job, now):
        """G3: a real job's `completed` / `stopped` / `refused` is final only when the guard agrees.  Never upgrades: a finding or the lack
        of a `free` confirmation within RESULT_GUARD_WAIT_S downgrades to `failed`."""
        raw = js.raw_result
        if raw is None or js.result is not None:
            return
        gs, age = self._guard_status(js.target)
        with self._lock:
            finding = self._guard_finding(js, raw.get("status"))
            lease_uuids = [e.get("uuid") for e in js.guard_events if e.get("event") == "lease"]
            ended = {e.get("uuid") for e in js.guard_events if e.get("event") in ("lease_end", "revoked")}
            free = bool(gs is not None and age is not None and age <= GUARD_STATUS_MAX_AGE_S and gs.get("state") == "free"
                        and not gs.get("unresolved") and all(u in ended for u in lease_uuids))
            if finding:
                self._finalize(js, self._downgrade(raw, finding))
            elif free:
                self._finalize(js, raw)
            elif now - js.raw_t > RESULT_GUARD_WAIT_S:
                self._finalize(js, self._downgrade(raw, f"the guard did not confirm that the lease of this job is free within "
                                                        f"{RESULT_GUARD_WAIT_S:g} s (guard state {(gs or {}).get('state')!r})"))

    def _annotate_result(self, js: _Job, o: dict) -> dict:
        """A `stopped` result gets `stopped_by` and a plain reason; the raw reason stays in `reason_raw`, in the job's log and (as
        `reason_raw`) in run.json, which is patched here (the job process wrote it before it sent this event)."""
        if o.get("status") != "stopped":
            return o
        sb = stopped_by(js)
        o = dict(o, stopped_by=sb, reason_raw=o.get("reason"), reason=sb["text"])
        self._queue_record(js.run_dir, {"reason": sb["text"], "reason_raw": o["reason_raw"], "stopped_by": sb})
        return o

    def job(self) -> dict:
        with self._lock:
            js = self._job
            if js is None:
                return {"state": "planning" if self._plan_proc is not None else "idle"}
            remaining = None
            if js.awaiting is not None:                                 # time left before the manager aborts an unanswered question
                since = js.await_since if js.await_nonce == js.awaiting.get("nonce") else time.monotonic()
                remaining = max(0.0, self.await_timeout_s - (time.monotonic() - since))
            d = {"state": js.state, "await_remaining_s": remaining, "await_timeout_s": self.await_timeout_s, "run_dir": str(js.run_dir), "target": js.target, "arm": js.spec.get("arm"), "spec": js.spec,
                    "awaiting": js.awaiting, "last_await": js.last_await, "last_progress": js.last_progress, "result": js.result,
                    "plan": js.plan, "proc_tail": list(js.proc_tail) + list(js.proc.tail)[-20:],
                    "pid": js.proc.pid, "pgid": js.proc.pgid, "alive": js.proc.anything_alive(), "started": js.started,
                    "finished": js.finished, "stop_requested": js.stop_t is not None, "real": js.real, "epoch": js.epoch,
                    "path_check_progress": js.path_progress, "guard_wait": (js.died_t is not None or js.raw_result is not None) and js.state != "finished",
                    "kind": js.kind, "policy": js.policy if js.kind == "policy" else None,
                    "aux": [{"name": n, "pid": p.pid, "pgid": p.pgid, "alive": p.anything_alive()} for n, p in js.aux]}
            log_file = js.run_dir / "log.txt"
        d["log_tail"] = self._log_tail(log_file)                       # D2: disk access OUTSIDE the shared lock
        d["record"] = self.record_state(d["run_dir"])                  # round 5 (1.4): is the saved run.json known to be out of date?
        return d

    @staticmethod
    def _log_tail(lf: Path, lines: int = 60, max_bytes: int = 65536) -> list:
        try:
            with open(lf, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - max_bytes))
                return f.read().decode("utf-8", "replace").splitlines()[-lines:]
        except OSError:
            return []

    def confirm(self, step: str, nonce: str, epoch=None, generation=None) -> dict:
        """Forward a confirmation.  Only the await that is currently pending (same step AND nonce) is answered; anything else
        is ignored here (nothing is sent to the job) and reported.  A real job: the epoch must be the current enable epoch."""
        with self._lock:
            try:
                self._commit_check(generation)                     # G1: validated inside the critical section that forwards the confirmation
            except ManagerRefused as e:
                return {"ok": False, "reason": "ignored: " + e.reason}
            js = self._job
            aw = None if js is None else js.awaiting
            if js is None or js.state not in AWAIT_STATES.values() or aw is None:
                return {"ok": False, "reason": "no confirmation is pending"}
            if js.real:
                why = self._enable_valid(self._targets[js.target], epoch, js.spec.get("arm"))
                if why:
                    return {"ok": False, "reason": "ignored: " + why}
            elif epoch is not None:
                return {"ok": False, "reason": "ignored: an enable epoch is only for a real target"}
            if step != aw.get("step") or nonce != aw.get("nonce"):
                return {"ok": False, "reason": f"ignored: pending is step {aw.get('step')!r} with another nonce"}
            ok = js.proc.send({"cmd": "confirm", "step": step, "nonce": nonce})
            if ok:
                js.awaiting = None
                if step in ("approach", "replay"):
                    js.state = "approaching" if step == "approach" else "replaying"
            return {"ok": ok, "reason": None if ok else "job is not reachable"}

    def abort(self) -> dict:
        """Ask the job to abort (nothing is sent while it waits; a running goal is cancelled).  If the job can not be reached its
        group gets SIGINT."""
        with self._lock:
            js = self._job
            if js is None or js.state not in RUNNING_STATES:
                return {"ok": False, "reason": "no job is running"}
            if js.abort_t is None:
                js.abort_t = time.monotonic()
                aw = js.awaiting
                js.abort_where = {"step": aw.get("step")} if aw else {"phase": {"approaching": "approach", "replaying": "replay"}.get(js.state)}
                if not js.abort_where.get("phase") and not aw:
                    js.abort_where = {}
            ok = js.proc.send({"cmd": "abort"})
            if not ok:
                js.proc.signal_group(signal.SIGINT)
            return {"ok": True, "via": "stdin" if ok else "SIGINT"}

    # ------------------------------------------------------------------ software stop
    def stop(self) -> dict:
        """SOFTWARE STOP, not an e-stop.  Concurrently (never blocking on either; returns in milliseconds): SIGINT to the job's
        process group (the job cancels its running goal by its id, exactly like Ctrl-C), and to the target agent(s): a MOCK target gets
        `cancel_all` (every FollowJointTrajectory goal of the arm, repeated); a REAL target's guard gets `stop {escalate: true}` (it
        revokes the lease and cancels the leased goal by its uuid; only if that does not end it within 1 s, cancel-all of THAT arm; with
        no lease it reports "no hub motion to stop").  A real enable is switched off.  Safe at any time, any number of times, in any
        state.  It can not stop an arm whose controller or hardware ignores a cancel: only the physical e-stop can."""
        now = time.monotonic()
        signalled = []
        with self._lock:
            self._enable_attempt += 1                              # G2
            procs = []
            if self._job is not None and self._job.proc is not None and self._job.state in RUNNING_STATES | {"finished"}:
                procs.append(self._job.proc)
                if self._job.stop_t is None and self._job.state in RUNNING_STATES:
                    self._job.stop_t = now
            if self._plan_proc is not None:
                procs.append(self._plan_proc)
            job_target = self._job.target if self._job is not None and self._job.state in RUNNING_STATES else None
            job_running = self._job is not None and self._job.state in RUNNING_STATES
            stopped_run_id = os.path.basename(str(self._job.run_dir).rstrip("/")) if job_running and getattr(self._job, "run_dir", None) else None
            stopped_real = bool(getattr(self._job, "real", False)) if job_running else None
            alive = [n for n, p in self._agents.items() if p.alive()]
            targets = [job_target] if job_target else alive
            mock_targets = [n for n in targets if n in self._targets and self._targets[n].is_mock]
            real_targets = [n for n in alive if n in self._targets and not self._targets[n].is_mock and (n == job_target or not job_target)]
        for p in procs:
            if p.signal_group(signal.SIGINT):
                signalled.append(p.pgid)
        for n in real_targets:
            self._send_guard(n, {"cmd": "stop", "escalate": True})
        if real_targets:
            self.disable_real("software stop")
        if mock_targets:
            threading.Thread(target=self._cancel_agents, args=(mock_targets,), name="stop-agents", daemon=True).start()
        return {"ok": True, "job_signalled": bool(signalled), "agent_targets": mock_targets + real_targets, "t_s": time.monotonic() - now,
                "note": "software stop, not an e-stop", "real_targets": real_targets, "stopped_run_id": stopped_run_id, "stopped_real": stopped_real,
                "real_note": "the guard cancels the leased goal by its id; with no lease there is no hub motion to stop" if real_targets else None}

    def _cancel_agents(self, targets):
        for delay in (0.0, 2.5):
            if delay:
                time.sleep(delay)
            for name in targets:
                try:
                    tg = self._target(name)
                    self._ensure_agent(tg)
                except ManagerRefused:
                    continue
                with self._lock:
                    ap = self._agents.get(name)
                if ap is not None:
                    ap.send({"cmd": "cancel_all", "arm": "all"})

    # ------------------------------------------------------------------ monitor
    def _monitor(self):
        while not self._closed:
            time.sleep(0.2)
            try:
                self._monitor_once()
            except Exception:                                       # noqa: BLE001 - the monitor must survive
                pass

    def _monitor_once(self):
        now = time.monotonic()
        self._monitor_enable(now)
        with self._lock:
            js = self._job
        if js is None:
            return
        if js.aux and js.state == "finished" and not js.aux_stopping:
            self._stop_aux_async(js)
        if js.real and js.state == "finished" and not js.end_handled:        # every job end (any outcome) switches real motion off
            js.end_handled = True
            self.disable_real("the job ended")
            self._send_guard(js.target, {"cmd": "job_end"})
        if js.real and js.raw_result is not None and js.result is None:
            self._reconcile_real_result(js, now)
        p = js.proc
        with self._lock:
            aw = js.awaiting
            if aw is not None:                                      # an await nobody answers: abort it after the timeout
                if js.await_nonce != aw.get("nonce"):
                    js.await_nonce, js.await_since = aw.get("nonce"), now
                elif now - js.await_since > self.await_timeout_s:
                    js.await_since = now
                    if js.abort_t is None:
                        js.abort_t, js.abort_where = now, {"step": aw.get("step")}
                        js.abort_kind, js.timeout_s = "confirm_timeout", self.await_timeout_s
                    p.send({"cmd": "abort"})
        if js.real and js.stop_t is None and js.state in RUNNING_STATES and p.alive():
            gs, age = self._guard_status(js.target)         # D1: a revoked / unresolved lease is a stop of THIS job (so it can end and the guard conclude)
            if gs is not None and age is not None and age <= GUARD_STATUS_MAX_AGE_S and (gs.get("state") == "settling" or gs.get("unresolved")):
                js.stop_t = now
                p.signal_group(signal.SIGINT)
        if js.stop_t is not None and p.anything_alive() and js.state != "finished":
            if now - js.stop_t > self.stop_kill_after_s:
                p.signal_group(signal.SIGKILL)
            elif now - js.stop_t > self.stop_term_after_s:
                p.signal_group(signal.SIGTERM)
        if not p.alive():                                           # leader gone
            if js.exit_seen_t is None:
                js.exit_seen_t = now
            if p.group_alive() and now - js.exit_seen_t > 3.0:
                p.signal_group(signal.SIGKILL)                      # a descendant outlived the job: it belongs to the job
            if (js.stream_ended or now - js.exit_seen_t > 2.0) and js.state != "finished":
                if js.real and js.raw_result is not None and js.result is None:
                    return                                          # G3: the result is being reconciled with the guard (<= 5 s)
                if js.real and js.result is None and not self._guard_settled(js, now):
                    return                                          # the guard is still cancelling / verifying: wait for its report
                with self._lock:
                    if js.state != "finished":
                        rc = p.returncode
                        if js.result is None:
                            js.result = (self._dead_real_result(js, rc) if js.real else
                                         {"event": "result", "status": "failed", "exit_code": rc, "run_dir": str(js.run_dir),
                                          "reason": f"the job process ended (exit code {rc}) without a result: "
                                                    + " | ".join(list(js.proc_tail)[-3:])})
                        js.state, js.awaiting, js.finished = "finished", None, time.time()
                if js.real and not js.end_handled:                  # every job end switches real motion off and frees the guard
                    js.end_handled = True
                    self.disable_real("the job ended")
                    self._send_guard(js.target, {"cmd": "job_end"})

    def _monitor_enable(self, now):
        """ttl / guard death / job end of a real enable."""
        with self._lock:
            en = self._enable
            if en is None:
                return
            ap = self._agents.get(en["target"])
            alive = bool(ap and ap.alive())
            expired = now >= en["deadline"]
        if expired:
            self.disable_real("the enable switch expired (ttl)")
        elif not alive:
            with self._lock:
                self._enable, self._disabled_reason = None, "the motion guard is not running"

    def _guard_settled(self, js: _Job, now) -> bool:
        """A real job whose process died: has the guard finished with its lease (free), or are we past JOB_DEAD_WAIT_S?"""
        if js.died_t is None:
            js.died_t = now
        gs, age = self._guard_status(js.target)
        with self._lock:
            ap = self._agents.get(js.target)
            alive = bool(ap and ap.alive())
        if now - js.died_t > JOB_DEAD_WAIT_S or not alive:
            return True
        if gs is None or age is None or age > GUARD_STATUS_MAX_AGE_S:
            return False
        return gs.get("state") == "free" and now - js.died_t > 1.0

    def _dead_real_result(self, js: _Job, rc) -> dict:
        """The job process died without a result: `stopped` only when the guard cancelled the goal and verified terminal + standstill."""
        gs, _ = self._guard_status(js.target)
        reps = [e for e in js.guard_events if e.get("event") in ("revoked", "unresolved")]
        rev = next((e for e in reversed(reps) if e.get("event") == "revoked"), None)
        unres = next((e for e in reversed(reps) if e.get("event") == "unresolved"), None)
        guard_report = {"events": list(js.guard_events), "state": (gs or {}).get("state"), "lease": (gs or {}).get("lease")}
        tail = " | ".join(list(js.proc_tail)[-3:])
        if rev is not None and rev.get("standstill_verified") and (rev.get("terminal_seen") or rev.get("never_seen_sender_gone")) and unres is None:
            out = {"event": "result", "status": "stopped", "exit_code": rc, "run_dir": str(js.run_dir),
                   "reason": "the job process died; the guard cancelled the goal", "standstill_verified": True,
                   "time_to_standstill_s": rev.get("time_to_standstill_s"), "travel_after_stop_deg": rev.get("travel_after_stop_deg"),
                   "max_excursion_deg": rev.get("max_excursion_deg"), "cancel_confirmed": bool(rev.get("terminal_seen")), "real": True}
        elif unres is not None or (gs or {}).get("state") not in (None, "free") or rev is not None:
            out = {"event": "result", "status": "failed", "exit_code": rc, "run_dir": str(js.run_dir), "real": True,
                   "reason": f"the job process died (exit code {rc}) and the guard could NOT verify that the goal ended and the arm is "
                             "still: HIT THE E-STOP IF THE ARM MOVES", "standstill_verified": bool(rev and rev.get("standstill_verified")),
                   "cancel_confirmed": bool(rev and rev.get("terminal_seen"))}
        else:
            out = {"event": "result", "status": "failed", "exit_code": rc, "run_dir": str(js.run_dir), "real": True,
                   "reason": f"the job process ended (exit code {rc}) without a result; the guard had no lease active: {tail}",
                   "standstill_verified": None}
        out["guard_report"] = guard_report
        self._queue_record(js.run_dir, dict({"status": out["status"], "reason": out["reason"], "guard_report": guard_report},
                                            **{k: out.get(k) for k in ("standstill_verified", "time_to_standstill_s", "travel_after_stop_deg",
                                                                       "max_excursion_deg", "cancel_confirmed") if k in out}))
        return out

    # ------------------------------------------------------------------ shutdown
    def shutdown(self, job_grace: float = 6.0) -> dict:
        """Stop the job (software stop first), then let the guards finish their reconciliation (bounded), then quit the agents, and
        stop every stack this manager started; bounded in time.  Returns what was left (empty lists = nothing alive)."""
        self.stop()
        self.disable_real("the server is shutting down")      # (also bumps the enable attempt)
        with self._lock:
            self._closed = True
            js = self._job
            plan = self._plan_proc
            agents = dict(self._agents)
            stacks = {k: v["proc"] for k, v in self._stacks.items()}
        left = {"job": False, "plan": False, "agents": [], "stacks": []}
        if js is not None and js.proc is not None:
            left["job"] = not js.proc.shutdown(int_grace=job_grace, term_grace=3.0)
        if js is not None and js.aux:
            for _, p in js.aux:
                if not p.shutdown(int_grace=2.0, term_grace=2.0):
                    left["job"] = True
        if plan is not None:
            left["plan"] = not plan.shutdown(int_grace=1.0, term_grace=1.0)
        time.sleep(0.3)                                             # let the cancel_all of the stop reach the controller
        for n, ap in agents.items():
            ap.send({"cmd": "quit"})
            real = not self._targets[n].is_mock
            if real:                                                # the guard reconciles (cancel by uuid, standstill) before it exits
                end = time.monotonic() + GUARD_QUIT_WAIT_S
                while ap.alive() and time.monotonic() < end:
                    time.sleep(0.1)
                if ap.alive():
                    gs, _ = self._guard_status(n)
                    if gs is None or gs.get("state") != "free":
                        # D2: a guard whose lease is not free keeps its flocks, socket and cancelling; it is NEVER signalled here
                        un = (gs or {}).get("unresolved") or {}
                        left.setdefault("guards_unresolved", []).append({
                            "target": n, "pid": ap.pid, "pgid": ap.pgid, "state": (gs or {}).get("state"),
                            "detail": un.get("detail") or (gs or {}).get("healthy_detail") or "the lease is not free",
                            "goal_uuid": un.get("goal_uuid"),
                            "how_to_end": f"it exits by itself once the goal is proven ended; to end it deliberately (only after checking the arm, "
                                          f"E-STOP if it moves): kill -KILL {ap.pid}"})
                        continue
                    left.setdefault("unreconciled_guards", []).append(n)
            if not ap.shutdown(int_grace=3.0, term_grace=2.0):
                left["agents"].append(n)
        for n, sp in stacks.items():
            if not sp.shutdown(int_grace=15.0, term_grace=5.0):
                left["stacks"].append(n)
        with self._rec_cv:
            self._rec_cv.notify_all()                                   # the worker drains the queue, then exits (_closed is set)
        self.flush_records(3.0)
        self._rec_thread.join(2.0)
        return left
