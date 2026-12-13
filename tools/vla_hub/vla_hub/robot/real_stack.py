"""The "Start the real robot driver" button: the terminal command of the operator, run as its OWN systemd user unit.

Operator decision 2026-11-18 (this REVERSES the old rule "the hub never starts a real stack"): "its okay we can run it since the local is
only lab network, so the button just run the terminal command".  What runs is exactly the target's ``stack_launch`` (a ``ros2 launch ...``
argv from config/targets.yaml, never browser input) through the wrapper ``run_real_stack.sh``, which sources the ROS setups and execs it.

  * not a child of the hub: ``systemd-run --user --unit=vla-real-stack --collect``; a hub restart does not stop the driver;
  * refused before the start: any non-mock ros2_control_node of this user (one real stack per cell), any ros2_control_node on the chosen
    domain, the unit already active (the page checks for a running hub job / script run);
  * stop: ``systemctl --user stop vla-real-stack``, only the unit this hub started; a stack started in a terminal is never stopped;
  * the values used for ROS_DOMAIN_ID / ROS_LOCALHOST_ONLY are remembered with the script card's last settings (same file, same section).

Everything that touches the system goes through the injected ``runner`` (argv, timeout) -> (returncode, stdout, stderr) and ``proc_root``,
so the tests use fakes.  Nothing here signals a process by pid or name.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from . import script_run as SR
from . import targets as T
from .targets import real_stack_argv_ok

LOG = logging.getLogger("vla_hub")
UNIT = "vla-real-stack"
WRAPPER = Path(__file__).resolve().parents[2] / "run_real_stack.sh"
REPO_ROOT = Path(__file__).resolve().parents[4]
STATUS_TTL_S = 2.0
JOURNAL_TTL_S = 5.0
JOURNAL_LINES = 40
STOP_TIMEOUT_S = 40.0
TERM_GRACE_PROP = "TimeoutStopSec=30"
START_CONFIRM_TEXT = ("Start the real robot driver on domain {domain}? The arms are connected and their controllers start; nothing moves "
                      "until a program sends a motion. Keep the E-stop within reach.")
STOP_CONFIRM_TEXT = "Stopping the driver while the arm moves stops it where it is: is the arm standing still?"
PARAMS_FILE_CAP = 4_000_000


class RealStackError(Exception):
    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.message, self.status = message, status


def default_runner(argv, timeout=10.0):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        return 127, "", f"{argv[0]}: command not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"{argv[0]}: timed out after {timeout:.0f} s"
    return r.returncode, r.stdout, r.stderr


def validate_ros(domain_id, localhost_only) -> tuple:
    if isinstance(domain_id, bool) or not isinstance(domain_id, int) or not 0 <= domain_id <= 232:
        raise RealStackError("ROS domain id must be a whole number from 0 to 232", 400)
    if isinstance(localhost_only, bool) or not isinstance(localhost_only, int) or localhost_only not in (0, 1):
        raise RealStackError("ROS localhost only must be 0 or 1", 400)
    return domain_id, localhost_only


def node_kind(pid: int, proc_root: str = "/proc") -> str:
    """'mock' only on positive evidence (the node's launch parameter file names the mock plugin); everything else, including an unreadable
    or vanished parameter file, counts as 'real' (fail closed)."""
    d = os.path.join(proc_root, str(pid))
    try:
        with open(os.path.join(d, "cmdline"), "rb") as f:
            args = f.read().split(b"\0")
    except OSError:
        return "real"
    text = b""
    for i, a in enumerate(args):
        path = None
        if a == b"--params-file" and i + 1 < len(args):
            path = args[i + 1]
        elif a.startswith(b"--params-file="):
            path = a.split(b"=", 1)[1]
        if path:
            try:
                with open(path, "rb") as f:
                    text += f.read(PARAMS_FILE_CAP)
            except OSError:
                pass
        if b"mock_components" in a:
            text += a
    if b"Igus/Rebel" in text:
        return "real"
    return "mock" if b"mock_components" in text else "real"


def in_unit(pid: int, unit: str, proc_root: str = "/proc") -> bool:
    try:
        with open(os.path.join(proc_root, str(pid), "cgroup"), "r") as f:
            return f"{unit}.service" in f.read()
    except OSError:
        return False


def _props(text: str) -> dict:
    out = {}
    for line in (text or "").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def _env_of_unit(env_prop: str) -> dict:
    out = {}
    for m in re.finditer(r"(ROS_DOMAIN_ID|ROS_LOCALHOST_ONLY)=(\d+)", env_prop or ""):
        out[m.group(1)] = m.group(2)
    return out


class RealStack:
    def __init__(self, target: T.Target, wrapper=WRAPPER, repo_root=REPO_ROOT, runner=default_runner, proc_root: str = "/proc",
                 unit: str = UNIT, recall=None, remember=None, clock=time.monotonic, uid=None):
        if not real_stack_argv_ok(target.stack_launch) or target.is_mock:
            raise ValueError("RealStack needs a real target with a ros2 launch stack_launch")
        self.target, self.wrapper, self.repo_root = target, str(wrapper), str(repo_root)
        self.runner, self.proc_root, self.unit = runner, proc_root, unit
        self.recall = recall or (lambda: None)           # () -> {"domain_id", "localhost_only"} | None
        self.remember = remember or (lambda d, l: None)  # (domain, localhost) -> None
        self.clock, self.uid = clock, uid
        self._lock = threading.RLock()
        self._cache = (None, None)                       # (time, status)
        self._journal = (None, [])
        self._failed = None                              # {"domain": d, "started_iso": ..} after a unit the hub started vanished without a stop request
        self._stopping = False
        self._started = None                             # {"domain", "localhost_only", "t"} of the last start of this hub process

    # ------------------------------------------------------------------ helpers
    def defaults(self) -> dict:
        r = self.recall()
        if isinstance(r, dict) and isinstance(r.get("domain_id"), int) and r.get("localhost_only") in (0, 1):
            return {"domain_id": r["domain_id"], "localhost_only": r["localhost_only"], "source": "last"}
        return {"domain_id": self.target.ros_domain_id, "localhost_only": self.target.ros_localhost_only, "source": "config"}

    def _show(self) -> dict:
        rc, out, _ = self.runner(["systemctl", "--user", "show", self.unit, "-p",
                                  "ActiveState,SubState,MainPID,ActiveEnterTimestamp,Environment,LoadState"], 8.0)
        return _props(out) if rc == 0 else {"ActiveState": "unknown"}

    def _nodes(self) -> list:
        out = []
        for n in SR.detect_stacks(self.proc_root, self.uid):
            dom, loc = SR.stack_env(n)
            out.append({"pid": n["pid"], "domain_id": dom, "localhost_only": loc, "kind": node_kind(n["pid"], self.proc_root),
                        "ours": in_unit(n["pid"], self.unit, self.proc_root)})
        return out

    def journal_tail(self, force: bool = False) -> list:
        now = self.clock()
        with self._lock:
            t, lines = self._journal
            if not force and t is not None and now - t < JOURNAL_TTL_S:
                return lines
            rc, out, _ = self.runner(["journalctl", "--user", "-u", self.unit, "-n", str(JOURNAL_LINES), "-o", "cat", "--no-pager"], 8.0)
            lines = out.splitlines()[-JOURNAL_LINES:] if rc == 0 else []
            self._journal = (now, lines)
            return lines

    # ------------------------------------------------------------------ status
    def status(self, fresh: bool = False) -> dict:
        now = self.clock()
        with self._lock:
            t, st = self._cache
            if not fresh and st is not None and now - t < STATUS_TTL_S:
                return st
            st = self._status_now()
            self._cache = (now, st)
            return st

    def _status_now(self) -> dict:
        d = self.defaults()
        base = {"available": True, "target": self.target.name, "unit": self.unit, "defaults": d, "command": " ".join(self.target.stack_launch),
                "start_confirm": START_CONFIRM_TEXT, "stop_confirm": STOP_CONFIRM_TEXT, "journal": []}
        p = self._show()
        nodes = self._nodes()
        outside = [n for n in nodes if n["kind"] == "real" and not n["ours"]]
        base["outside"] = [{"pid": n["pid"], "domain_id": n["domain_id"]} for n in outside]
        active = p.get("ActiveState") in ("active", "activating", "reloading", "deactivating")
        if p.get("ActiveState") == "unknown":
            base.update(state="unknown", text="systemctl --user does not answer: the state of the driver unit is unknown")
            return base
        if active:
            env = _env_of_unit(p.get("Environment", ""))
            mine = [n for n in nodes if n["ours"]]
            dom = int(env["ROS_DOMAIN_ID"]) if "ROS_DOMAIN_ID" in env else (mine[0]["domain_id"] if mine else None)
            since = p.get("ActiveEnterTimestamp") or None
            if p.get("ActiveState") == "deactivating":
                base.update(state="stopping", domain_id=dom, since=since)
            elif mine:
                base.update(state="running", pid=mine[0]["pid"], domain_id=dom, since=since)
            else:
                base.update(state="starting", domain_id=dom, since=since)
            base["journal"] = self.journal_tail()
            self._failed = None
            return base
        # the unit is not active
        if self._started is not None and not self._stopping:       # a unit this hub started vanished without a stop request
            self._failed = {"domain_id": self._started["domain_id"], "lines": self.journal_tail(force=True)}
        self._started, self._stopping = None, False
        if outside:
            o = outside[0]
            base.update(state="outside", pid=o["pid"], domain_id=o["domain_id"],
                        text=f"A real stack started outside the hub is running (pid {o['pid']}, domain {o['domain_id']}): stop it in its terminal.")
        elif self._failed is not None:
            base.update(state="failed", domain_id=self._failed["domain_id"], journal=self._failed["lines"])
        else:
            base.update(state="not_running")
        return base

    # ------------------------------------------------------------------ start / stop
    def start(self, domain_id, localhost_only, client_ip=None) -> dict:
        dom, loc = validate_ros(domain_id, localhost_only)
        with self._lock:
            st = self.status(fresh=True)
            if st["state"] in ("starting", "running", "stopping"):
                raise RealStackError(f"the real robot driver unit {self.unit} is already active: stop it first")
            if st["state"] == "unknown":
                raise RealStackError(st["text"])
            for n in self._nodes():
                if n["kind"] == "real":
                    raise RealStackError(f"A real ros2_control_node of this user is already running (pid {n['pid']}, domain {n['domain_id']}): "
                                         "only one real stack per cell. Stop it in its terminal first.")
                if n["domain_id"] == dom:
                    raise RealStackError(f"A ros2_control_node (a mock stack) already runs on ROS domain {dom} (pid {n['pid']}): "
                                         "choose another domain or stop it first.")
            argv = self.start_argv(dom, loc)
            LOG.info("real stack: START requested by %s: domain %s localhost_only %s unit %s", client_ip, dom, loc, self.unit)
            rc, out, err = self.runner(argv, 15.0)
            if rc != 0:
                raise RealStackError(f"systemd-run did not start the unit (exit {rc}): {(err or out).strip()[:300]}")
            self._failed, self._stopping, self._cache, self._journal = None, False, (None, None), (None, [])
            self._started = {"domain_id": dom, "localhost_only": loc, "t": self.clock()}
        try:
            self.remember(dom, loc)
        except Exception as e:  # noqa: BLE001 - remembering is a convenience
            LOG.warning("real stack: the ROS values could not be remembered: %s", e)
        return {"state": "starting", "unit": self.unit, "domain_id": dom, "localhost_only": loc}

    def start_argv(self, dom: int, loc: int) -> list:
        return ["systemd-run", "--user", "--quiet", f"--unit={self.unit}", "--collect", f"--working-directory={self.repo_root}",
                f"--property={TERM_GRACE_PROP}", f"--setenv=ROS_DOMAIN_ID={dom}", f"--setenv=ROS_LOCALHOST_ONLY={loc}", "--",
                self.wrapper, *self.target.stack_launch]

    def stop(self, client_ip=None) -> dict:
        st = self.status(fresh=True)
        if st["state"] == "outside":
            raise RealStackError(st["text"])
        if st["state"] not in ("starting", "running"):
            raise RealStackError(f"the unit {self.unit} of this hub is not running: nothing to stop")
        LOG.info("real stack: STOP requested by %s: unit %s", client_ip, self.unit)
        with self._lock:
            self._stopping = True
        rc, out, err = self.runner(["systemctl", "--user", "stop", self.unit], STOP_TIMEOUT_S)      # not under the lock: status polls go on
        with self._lock:
            self._cache = (None, None)
            if rc != 0:
                self._stopping = False
        if rc != 0:
            raise RealStackError(f"systemctl stop {self.unit} failed (exit {rc}): {(err or out).strip()[:300]}")
        return {"state": "stopped", "unit": self.unit}
