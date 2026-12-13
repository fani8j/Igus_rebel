"""The motion GUARD of a REAL target: the per-target agent when the target is not a mock (see target_agent.py), and the holder of the
motion LEASE that outlives the replay job and the web server.

    python3 -m vla_hub.robot.target_agent --target real [--targets-config PATH]      (dispatches here for a non-mock target)

It NEVER sends a goal and NEVER publishes a trajectory (no publisher, no action client; the only thing it ever sends to a robot
controller is a CancelGoal request, by goal id, or - after the operator's Software stop - the zero id of ONE arm).  Tests inspect
this module for that.

Processes and files
  * own process group (started by the manager); manager <-> guard: JSON lines on stdin / stdout (stdout through a writer thread
    with a bounded queue: a stuck reader never blocks the guard; cancelling never depends on stdout);
  * job <-> guard: a Unix socket /tmp/vla_hub-<uid>/guard-<target>.sock (dir 0700, socket 0600; ONE directory per machine, derived
    from the uid only, never from the environment or from what exists at start time); peer uid must be ours (SO_PEERCRED), the job
    presents the per-job secret the manager
    gave to both sides (guard: stdin command `job`; job: environment variable, never argv, never logged);
  * for every physical arm of the target an exclusive flock on /tmp/vla_hub-<uid>/arm-<left|right>.lock for the guard's
    lifetime: two targets aliasing one physical arm can never both have a guard; the durable record of a not-free lease is
    lease-<left|right>.state in the same directory (keyed by the PHYSICAL arm, so an alias target finds it too).

Evidence (read only, kept fresh by the guard itself): joint states of both arms, HardwareState of both arms, list_controllers,
list_hardware_components, the action status topics of both arms, the ROS graph (nodes, publishers on each joint_trajectory topic,
send_goal clients of the FollowJointTrajectory and move_joint actions), robot_ip per component of /robot_description.  authority.py
turns it into named checks, lease.py is the state machine; this file wires them to ROS, the socket and the manager.

stdin  {"cmd":"enable","epoch":N,"arm":A,"ttl_s":S}  {"cmd":"disable","reason":R}  {"cmd":"job","pid":P,"secret":S,"node":"/replay_episode"}
       {"cmd":"job_end"}  {"cmd":"stop","escalate":bool}  {"cmd":"quit"}   EOF = revoke, reconcile (<= 20 s), exit
stdout {"event":"started"|"status"|"enable_result"|"disabled"|"lease"|"lease_end"|"revoked"|"unresolved"|"unresolved_cleared"|
        "stop_result"|"cancel"|"exit", ...}
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import hmac
import json
import os
import math
import re
import select
import selectors
import signal
import socket
import stat
import struct
import sys
import threading
import time
import types
import queue
from pathlib import Path

from . import authority as A
from . import targets as T
from .lease import LeaseMachine
from .linewriter import LineWriter

STEP_PERIOD_S = 0.005
CHECK_PERIOD_IDLE_S = 0.25
CHECK_PERIOD_ACTIVE_S = 0.05
STATUS_PERIOD_S = 0.25
STAND_PERIOD_S = 0.2
SHUTDOWN_RECONCILE_S = 20.0
SAMPLE_HIST_LEN = 6000
STILL_TOL_DEG = 0.1
OTHER_STILL_LOOKBACK_S = 1.5


# ------------------------------------------------------------------------------------------------ runtime dir / locks
RUNTIME_DIR_OVERRIDE = None      # TEST HOOK ONLY (set by in-process unit tests); production never sets it and ignores the environment


def runtime_dir() -> Path:
    """ONE canonical directory per machine, derived from the uid only (F8): /tmp/vla_hub-<uid>.  It never depends on the environment
    (XDG_RUNTIME_DIR) nor on which directories exist when a guard starts, so two guards (or a guard and its restarted successor) always
    meet in the same place.  Created 0700 and ownership-checked (no symlink, owned by us).  Raises OSError when unsafe."""
    d = Path(RUNTIME_DIR_OVERRIDE) if RUNTIME_DIR_OVERRIDE is not None else Path(f"/tmp/vla_hub-{os.getuid()}")
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(d)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise OSError(f"{d} is not a directory owned by uid {os.getuid()}")
    if st.st_mode & 0o077:
        os.chmod(d, 0o700)
    return d


def legacy_lock_dir() -> Path | None:
    """The directory an older guard used when /run/user/<uid> existed (round 3).  Its arm locks are taken too, so that an old-style guard that
    is still running can never coexist with a new one."""
    if RUNTIME_DIR_OVERRIDE is not None:
        return None
    run = Path(f"/run/user/{os.getuid()}")
    try:
        d = run / "vla_hub"
        if run.is_dir() and not run.is_symlink() and os.lstat(run).st_uid == os.getuid() and d.is_dir() and not d.is_symlink() \
                and os.lstat(d).st_uid == os.getuid():
            return d
    except OSError:
        pass
    return None


def socket_path(target: str) -> Path:
    return runtime_dir() / f"guard-{target}.sock"


def earlier_guard_text(d: Path, arm: str) -> str:
    """The refusal text of a guard that cannot get the flock: names the holder and, when it is resolving a goal, the goal."""
    try:
        pid = int((d / f"arm-{arm}.lock").read_text().strip() or 0)
    except (OSError, ValueError):
        pid = 0
    info = None
    for f in d.glob("lease-*.state"):
        try:
            o = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if o.get("pid") == pid:
            info = o
    if info and info.get("uuid"):
        return (f"an earlier motion guard (pid {pid}) is still resolving goal {info['uuid']} ({info.get('detail')}): check the arm, "
                "E-STOP if it moves; it exits by itself when the goal is proven ended")
    return f"another motion guard (pid {pid or '?'}) already owns the physical {arm} arm ({d / f'arm-{arm}.lock'} is locked)"


def lock_arms(physical_arms) -> list:
    """Exclusive non-blocking flock per physical arm in the canonical directory (and in the legacy directory of an older guard when that
    exists); returns the open files (keep them open).  Raises RuntimeError naming the arm."""
    held = []
    d = runtime_dir()
    legacy = legacy_lock_dir()                                # once: one answer for the whole call
    dirs = [d] + ([legacy] if legacy is not None else [])
    try:
        for a in sorted(set(physical_arms)):
            for dd in dirs:
                fh = open(dd / f"arm-{a}.lock", "a+")
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as e:
                    fh.close()
                    if e.errno in (errno.EAGAIN, errno.EACCES):
                        raise RuntimeError(earlier_guard_text(dd, a)) from None
                    raise
                fh.seek(0)
                fh.truncate()
                fh.write(str(os.getpid()))                   # who holds the lock (read by a refused newcomer)
                fh.flush()
                held.append(fh)
    except BaseException:
        for fh in held:
            fh.close()
        raise
    return held


def bind_socket(path: Path) -> socket.socket:
    """Listening Unix socket (0600).  Refuses when another live guard answers on it; removes a stale file."""
    if path.exists() or path.is_symlink():
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        try:
            probe.connect(str(path))
            probe.close()
            raise RuntimeError(f"another live guard owns {path}")
        except (ConnectionRefusedError, FileNotFoundError):
            os.unlink(path)
        except socket.timeout:
            raise RuntimeError(f"{path} did not answer but exists: refusing") from None
        finally:
            probe.close()
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o177)
    try:
        s.bind(str(path))
    finally:
        os.umask(old)
    os.chmod(path, 0o600)
    s.listen(4)
    s.setblocking(False)
    return s


# ------------------------------------------------------------------------------------------------ the core (no ROS)
def _pidfd(pid):
    """A pidfd of the job (race-free: it refers to THAT process, never to a recycled pid) or None when the kernel has none."""
    try:
        return os.pidfd_open(pid)
    except (AttributeError, OSError, TypeError):
        return None


def _pid_dead(sender: dict) -> bool:
    """True when the process of `sender` has exited.  pidfd readable = exited (also a zombie); without a pidfd: kill(pid, 0)."""
    if sender.get("unknown"):
        return False                                             # a restored lease whose job pid is unknown can never be proven dead
    fd = sender.get("pidfd")
    if fd is not None:
        return bool(select.select([fd], [], [], 0)[0])
    try:
        os.kill(sender["pid"], 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


MAX_CONNS = 4                    # F6: hard limits so that one noisy peer can never starve the loop
MAX_ACCEPT_PER_STEP = 2
MAX_MSGS_PER_CONN_STEP = 20
MAX_CMDS_PER_STEP = 20
MAX_LINE = 16384
MAX_PENDING = 8
GRAPH_DEADLINE_S = 1.0           # enable / acquire wait at most this long (off the loop) for a complete graph snapshot, else denied
HB_PHASES = (None, "accept", "run", "presend", "stopping")
CMD_FIELDS = {"enable": {"epoch", "arm", "ttl_s"}, "disable": {"reason"}, "job": {"pid", "secret", "node"}, "job_end": set(),
              "stop": {"escalate"}, "quit": set(), "eof": set()}
ZERO_UUID = "00000000-0000-0000-0000-000000000000"     # CancelGoal with the zero id = every goal of that arm (used when a lease record is unreadable)
MAX_STATUS_GOALS = 256           # an action status array longer than this is not trusted (fail closed), never iterated
MAX_SEEN_PER_ARM = 512           # goal ids remembered per arm and controller generation
STATUS_PUBINFO_MAX_AGE_S = 0.5   # the off-loop publisher query must have refreshed within this, else the status evidence is invalid
OUTCOME_KEYS = {"sent": (bool, type(None)), "acceptance_known": (bool, type(None)), "terminal_status": (int, type(None)),
                "cancel_confirmed": (bool, type(None)), "standstill_verified": (bool, type(None)), "stopped": (bool,), "anomaly": (bool,),
                "label": (str,), "goal_uuid": (str, type(None))}
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def valid_uuid(x) -> bool:
    """Canonical (lowercase, hyphenated) UUID text only."""
    return isinstance(x, str) and len(x) == 36 and _UUID_RE.match(x) is not None


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def clean_outcome(o):
    """The outcome of a release restricted to known keys with the right types, else None (malformed)."""
    if not isinstance(o, dict):
        return None
    out = {}
    for k, v in o.items():
        if k not in OUTCOME_KEYS:
            return None
        if not isinstance(v, OUTCOME_KEYS[k]) or (k in ("terminal_status",) and isinstance(v, bool)):
            return None
        if isinstance(v, str) and len(v) > 100:
            return None
        if k == "goal_uuid" and v is not None and not valid_uuid(v):
            return None
        if k == "terminal_status" and v is not None and v not in range(7):
            return None
        out[k] = v
    return out


def _secret_equal(a, b) -> bool:
    """bytes-safe comparison (never raises on non-ASCII text)."""
    if not isinstance(a, str) or not isinstance(b, str):
        return False
    return hmac.compare_digest(a.encode("utf-8", "replace"), b.encode("utf-8", "replace"))


def stdin_messages(fh):
    """Read bounded chunks even for an unterminated oversized stdin line."""
    discarding = False
    while True:
        line = fh.readline(MAX_LINE + 1)
        if not line:
            return
        oversized = len(line) > MAX_LINE
        if discarding or oversized:
            discarding = not line.endswith("\n")
            continue
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict):
            yield obj


class _Conn:
    def __init__(self, sock, pid, uid):
        self.sock, self.pid, self.uid = sock, pid, uid
        self.buf = b""
        self.authed = False
        self.node = None
        self.dead = False
        self.gen = None                  # the job registration (secret generation) this connection authenticated with
        self.sender = None

    def send(self, obj) -> bool:
        try:
            self.sock.send((json.dumps(obj, separators=(",", ":")) + "\n").encode())
            return True
        except (BlockingIOError, OSError):
            self.dead = True
            return False


class GuardCore:
    """Everything except ROS: socket server, manager commands, authority evaluation, the lease machine.  ``provider`` supplies
    evidence and executes cancels (RosEvidence in production, a fake in the tests); ``out`` is a LineWriter.

    The loop never blocks and never does unbounded work: per step at most MAX_ACCEPT_PER_STEP accepts, MAX_MSGS_PER_CONN_STEP messages
    per connection, MAX_CMDS_PER_STEP stdin commands; at most MAX_CONNS connections; the complete-graph snapshot for enable / acquire is
    taken by the provider OFF the loop (the request stays pending, answered when the snapshot completes or after GRAPH_DEADLINE_S
    -> denied).  Every phase of a step has its own exception boundary: an error is logged and counted, the lease state is kept and the
    guard keeps ticking / cancelling (and never releases its flocks while the lease is not free)."""

    def __init__(self, tg: T.Target, provider, out, server_sock, clock=time.monotonic, uid=None, errlog=None):
        self.tg, self.provider, self.out, self.srv, self.clock = tg, provider, out, server_sock, clock
        self._errlog_target, self._errw = errlog, None             # D3: the diagnostic log (default stderr) goes through a non-blocking writer
        self.uid = os.getuid() if uid is None else uid
        self.machine = LeaseMachine(clock)
        self.sel = selectors.DefaultSelector()
        if self.srv is not None:
            self.sel.register(self.srv, selectors.EVENT_READ, "srv")
        self.conns = []
        self.job = None                  # {"pid","secret","expected_node","node","conn","gen","sender"}
        self.job_gen = 0                 # bumped by every `job` / `job_end`: connections are bound to the registration they authenticated with
        self.lease_conn = None           # the connection that holds the lease (the only one whose hb / release count)
        self.sender = None               # the authenticated job of the CURRENT lease: {"pid","pidfd","closed"} (kept after job_end)
        self.pending = []                # enable / acquire requests waiting for their graph snapshot
        self.errors = 0
        self._last_err_log = -1e9
        self.pid_dead = _pid_dead        # injectable (tests)
        self._state_wish = None
        self._state_ticket = None
        self._pending_grant = None
        self.state_writer = LatestWriter()
        self.state_dir = None            # directory of lease-<left|right>.state: the DURABLE record of a not-free lease, keyed by the PHYSICAL arm
        self._state_path = None          # the record file the current wish refers to
        self.blocked_records = []        # F11: further records found at start (more than one, or unreadable): they block every enable
        self.since = None
        self.checks, self.checks_t = [], None
        self.next_check = self.next_status = self.next_stand = 0.0
        self.stand = None
        self.cmds: queue.Queue = queue.Queue(maxsize=500)
        self.shutdown_deadline = None
        self.shutdown_reason = None
        self.exited = False
        self.reports = []                # last reports (for status)
        self.last_loop = clock()
        self.denied = []                 # last acquire denials
        if hasattr(provider, "on_cancel"):
            provider.on_cancel = lambda d: self.out.emit_obj({"event": "cancel", **d}, droppable=True)

    # ------------------------------------------------------------------ helpers
    def emit(self, obj, droppable=False):
        self.out.emit_obj(obj, droppable=droppable)

    def _log_line(self, text: str):
        """Diagnostic output that can neither block nor raise (D3): a bounded queue and a writer thread; a full or closed stderr only
        drops lines."""
        try:
            w = self._errw
            if w is None:
                w = self._errw = LineWriter(self._errlog_target if self._errlog_target is not None else sys.stderr, maxsize=32, keep=64)
            w.emit_line(text, droppable=True)
        except Exception:                                          # noqa: BLE001
            pass

    def core_error(self, where: str, e: BaseException):
        """Exception boundary: log (rate limited) and count; state is kept.  Never blocks and never raises (also not from the logging)."""
        try:
            self.errors += 1
            now = self.clock()
            if now - self._last_err_log > 1.0:
                self._last_err_log = now
                try:
                    import traceback
                    tb = traceback.format_exc()
                except Exception:                                  # noqa: BLE001
                    tb = ""
                self._log_line(f"[guard] error in {where}: {e!r}\n{tb}")
                self.emit({"event": "core_error", "where": where, "error": repr(e)[:300], "count": self.errors}, droppable=True)
        except Exception:                                          # noqa: BLE001 - an error handler must not fail
            pass

    def arm_of_interest(self):
        m = self.machine
        if m.lease is not None and m.state != "free":
            return m.lease["arm"]
        return m.enabled["arm"] if m.enabled else None

    def evaluate(self, leased_uuid=None, arm=None, refreshed=True, leasing=None):
        now = self.clock()
        ev = self.provider.evidence(now, lease_arm=arm or self.arm_of_interest())
        for a in self.tg.arms:                                     # F2: has status delivery been proven on the CURRENT generation?
            try:
                ev["status"][a]["proven"] = self.machine.proven.get(a) == self.provider.status_valid_gen(a, now)[1]
            except Exception:                                      # noqa: BLE001
                ev["status"].setdefault(a, {})["proven"] = False
        job_node = self.job.get("node") if self.job else None
        expected = self.job.get("expected_node") if self.job and not job_node else None
        checks = A.evaluate_authority(ev, self.tg, now, leased_uuid=leased_uuid if leased_uuid is not None else self.machine.active_uuid(),
                                      job_node=job_node, expected_job_node=expected, lease_arm=arm or self.arm_of_interest(),
                                      leasing=(self.machine.state == "leased") if leasing is None else leasing)
        if not refreshed:
            checks.append({"name": "graph_complete", "ok": False, "detail": "no complete ROS graph snapshot could be taken for this request"})
        if self.blocked_records:
            checks.append({"name": "lease_records", "ok": False, "detail": "an earlier lease record could not be resolved: "
                           + "; ".join(self.blocked_records) + " (check the arm, then remove the file and restart the guard)"})
        return checks

    def _begin_snapshot(self):
        fn = getattr(self.provider, "begin_graph_snapshot", None)
        if fn is None:
            return None
        try:
            return fn()
        except Exception as e:                                     # noqa: BLE001
            self.core_error("begin_graph_snapshot", e)
            return -1

    def _snapshot_result(self, tok):
        """None = pending, (True, "") complete, (False, reason) incomplete / failed."""
        if tok is None:
            return True, ""
        if tok == -1:
            return False, "the graph snapshot could not be started"
        try:
            return self.provider.graph_snapshot_result(tok)
        except Exception as e:                                     # noqa: BLE001
            return False, f"graph snapshot failed: {e!r}"

    # ------------------------------------------------------------------ manager commands
    def _reject(self, cmd, problems, executed_as=None):
        self.emit({"event": "cmd_malformed", "cmd": cmd if isinstance(cmd, str) and len(cmd) <= 40 else None, "problems": problems[:6],
                   "action": "executed fail-closed as " + executed_as if executed_as else "rejected"})

    def handle_cmd(self, c: dict):
        """F5: every field is validated.  A malformed enable / job is REJECTED (reported as cmd_malformed).  The commands that only take
        authority away (stop, disable, quit, job_end) are still executed in their strongest form: a garbled stop must never be a no-op."""
        cmd = c.get("cmd")
        m = self.machine
        fields = CMD_FIELDS.get(cmd) if isinstance(cmd, str) else None
        if fields is None:
            return self._reject(cmd, [f"unknown command {cmd!r}" if isinstance(cmd, str) else "cmd is not text"])
        extra = sorted(str(k) for k in set(c) - {"cmd"} - fields)
        problems = [f"unknown field(s) {extra}"] if extra else []
        if cmd == "enable":
            arm, epoch, ttl = c.get("arm"), c.get("epoch"), c.get("ttl_s")
            if not _is_int(epoch):
                problems.append("epoch must be an integer")
            if not (isinstance(arm, str) and arm in self.tg.arms):
                problems.append("arm must be one of the target's arms")
            if not (_is_num(ttl) and 0 < ttl <= 3600):
                problems.append("ttl_s must be a finite number in (0, 3600]")
            if problems:
                self._reject(cmd, problems)
                return self.emit({"event": "enable_result", "epoch": epoch if _is_int(epoch) else None, "ok": False,
                                  "reason": "malformed enable command: " + "; ".join(problems)})
            if len(self.pending) >= MAX_PENDING:
                return self.emit({"event": "enable_result", "epoch": epoch, "ok": False, "reason": "too many pending requests"})
            self.pending.append({"kind": "enable", "epoch": epoch, "arm": arm, "ttl": ttl, "t0": self.clock(), "tok": self._begin_snapshot()})
        elif cmd == "disable":
            reason = c.get("reason")
            if reason is not None and not (isinstance(reason, str) and len(reason) <= 200):
                problems.append("reason must be text of at most 200 characters")
            if problems:
                self._reject(cmd, problems, "a disable")
            self.run_actions(m.disable(reason if isinstance(reason, str) and reason and len(reason) <= 200 else "disabled by the manager"))
        elif cmd == "job":
            pid, secret, node = c.get("pid"), c.get("secret"), c.get("node")
            if not (_is_int(pid) and pid > 0):
                problems.append("pid must be a positive integer")
            if not (isinstance(secret, str) and 0 < len(secret) <= 200):
                problems.append("secret must be non-empty text of at most 200 characters")
            if not (node is None or (isinstance(node, str) and node.startswith("/") and len(node) <= 200)):
                problems.append("node must be null or an absolute node name")
            if problems:
                return self._reject(cmd, problems)
            self.job_gen += 1
            self.job = {"pid": pid, "secret": secret, "expected_node": node, "node": None, "conn": None, "gen": self.job_gen, "sender": None}
            self._close_stale()
        elif cmd == "job_end":
            if problems:
                self._reject(cmd, problems, "a job_end")
            self.job = None
            self.job_gen += 1
            self._close_stale()
        elif cmd == "stop":
            esc = c.get("escalate", False)
            if not isinstance(esc, bool):
                problems.append("escalate must be true or false")
                esc = True                                          # fail closed: the strongest stop of THAT arm
            if problems:
                self._reject(cmd, problems, "an escalated stop" if esc else "a stop")
            msg, acts = m.stop(escalate=esc)
            self.run_actions(acts)
            self.emit({"event": "stop_result", "message": msg, "state": m.state, "escalate": esc})
        elif cmd == "quit":
            if problems:
                self._reject(cmd, problems, "a quit")
            self.begin_shutdown("quit command")
        elif cmd == "eof":
            self.begin_shutdown("manager stdin closed")

    def _close_stale(self):
        """F10: connections authenticated under an older job registration are closed (a lease held by one is revoked)."""
        for c in list(self.conns):
            if c.authed and c.gen != self.job_gen:
                self._drop(c, "the job registration was replaced")

    def begin_shutdown(self, reason: str):
        if self.shutdown_deadline is None:
            self.shutdown_reason = reason
            self.shutdown_deadline = self.clock() + SHUTDOWN_RECONCILE_S
            self.run_actions(self.machine.manager_gone() if "stdin" in reason else self.machine.disable(f"guard shutting down: {reason}"))
            if self.machine.state == "leased":
                self.run_actions(self.machine.revoke(f"guard shutting down: {reason}"))

    # ------------------------------------------------------------------ actions of the machine
    def run_actions(self, acts):
        for a in acts or ():
            k = a[0]
            try:
                if k == "notify":
                    c = self.lease_conn
                    if c is not None and not c.dead:
                        c.send({"t": "revoked", "gen": a[1], "reason": a[2]})
                elif k == "cancel_uuid":
                    self.provider.cancel_uuid(a[1], a[2])
                elif k == "cancel_all":
                    self.provider.cancel_all(a[1])
                elif k == "report":
                    rep = dict(a[1])
                    self.reports.append(rep)
                    del self.reports[:-20]
                    self.emit(rep)
                    if rep.get("event") in ("lease_end", "revoked"):
                        self.provider.clear_lease()
                        self.lease_conn = None
            except Exception as e:                                 # noqa: BLE001 - a failing cancel must not stop the other actions
                self.core_error(f"action {k}", e)

    # ------------------------------------------------------------------ socket
    def _accept(self):
        for _ in range(MAX_ACCEPT_PER_STEP):
            try:
                s, _ = self.srv.accept()
            except (BlockingIOError, InterruptedError):
                return
            except OSError:
                return
            if len(self.conns) >= MAX_CONNS:
                s.close()
                continue
            try:
                pid, uid, _gid = struct.unpack("3i", s.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
            except OSError:
                s.close()
                continue
            if uid != self.uid:
                s.close()
                continue
            s.setblocking(False)
            c = _Conn(s, pid, uid)
            self.conns.append(c)
            self.sel.register(s, selectors.EVENT_READ, c)

    def _drop(self, c: _Conn, why: str):
        if c.dead and c not in self.conns:
            return
        c.dead = True
        if self.sender is not None and self.sender.get("conn") is c:
            self.sender["closed"] = True
        if c.sender is not None:
            c.sender["closed"] = True
        try:
            self.sel.unregister(c.sock)
        except (KeyError, ValueError):
            pass
        try:
            c.sock.close()
        except OSError:
            pass
        if c in self.conns:
            self.conns.remove(c)
        if self.job is not None and self.job.get("conn") is c:
            self.job["conn"] = None
        if c is self.lease_conn:
            self.lease_conn = None
            self.run_actions(self.machine.job_gone(f"job socket closed without a release ({why})"))

    def _read(self, c: _Conn):
        """The socket is readable: take the bytes, then process up to MAX_MSGS_PER_CONN_STEP complete messages."""
        try:
            data = c.sock.recv(MAX_LINE)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            return self._drop(c, "error")
        if not data:
            return self._drop(c, "eof")
        c.buf += data
        if len(c.buf) > 2 * MAX_LINE and b"\n" not in c.buf:
            return self._drop(c, "oversized line")
        self._process(c)

    def _process(self, c: _Conn):
        """Up to MAX_MSGS_PER_CONN_STEP complete messages of c.buf.  Also called for a connection whose socket is NOT readable but whose buffer
        still holds complete messages (D5: a burst larger than the per-step bound must not wait for new socket data)."""
        n = 0
        while b"\n" in c.buf and n < MAX_MSGS_PER_CONN_STEP:
            line, c.buf = c.buf.split(b"\n", 1)
            n += 1
            if len(line) > MAX_LINE:
                return self._drop(c, "oversized line")
            try:
                msg = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(msg, dict):
                try:
                    self.handle_msg(c, msg)
                except Exception as e:                             # noqa: BLE001 - garbage from a peer must not end the guard
                    self.core_error("handle_msg", e)
                    c.send({"t": "denied", "reason": "malformed message"})
            if c.dead:
                return
        if len(c.buf) > 4 * MAX_LINE:
            return self._drop(c, "too much unprocessed input")

    def handle_msg(self, c: _Conn, m: dict):
        t = m.get("t")
        if not isinstance(t, str):
            return
        if t == "hello":
            j = self.job
            sec, node, jpid = m.get("secret"), m.get("node_name"), m.get("job_pid")
            ok = (j is not None and j.get("conn") is None and isinstance(sec, str) and _secret_equal(sec, j["secret"]) and j["secret"]
                  and c.pid == j["pid"] and _is_int(jpid) and jpid == j["pid"] and isinstance(node, str) and 0 < len(node) <= 200
                  and node.startswith("/") and (j.get("expected_node") is None or node == j["expected_node"]))
            if not ok:
                c.send({"t": "denied", "reason": "hello refused"})
                return self._drop(c, "bad hello")
            c.authed, c.node, c.gen = True, node, j["gen"]
            c.sender = {"pid": j["pid"], "pidfd": _pidfd(j["pid"]), "closed": False, "conn": c}
            j["conn"], j["node"], j["sender"] = c, node, c.sender
            c.send({"t": "welcome"})
            return
        if not c.authed:
            c.send({"t": "denied", "reason": "not authenticated"})
            return self._drop(c, "unauthenticated")
        if c.gen != self.job_gen or self.job is None or self.job.get("conn") is not c:
            c.send({"t": "denied", "reason": "this connection does not belong to the current job registration"})
            return self._drop(c, "stale job registration")
        mach = self.machine
        if t == "acquire":
            arm, uuid_text, label = m.get("arm"), m.get("goal_uuid"), m.get("label")
            if not (isinstance(arm, str) and arm in self.tg.arms and valid_uuid(uuid_text) and isinstance(label, str) and len(label) <= 64):
                c.send({"t": "denied", "reason": "malformed acquire"})
                return
            if len(self.pending) >= MAX_PENDING or any(p.get("conn") is c for p in self.pending):
                c.send({"t": "denied", "reason": "a request of this connection is already pending"})
                return
            self.pending.append({"kind": "acquire", "conn": c, "arm": arm, "uuid": uuid_text, "label": label, "t0": self.clock(),
                                 "tok": self._begin_snapshot()})
        elif t == "hb":
            gen, seq, phase, el = m.get("gen"), m.get("seq"), m.get("phase"), m.get("el_s")
            if c is not self.lease_conn:
                c.send({"t": "revoked", "gen": gen if _is_int(gen) else None, "reason": "this connection does not hold the lease"})
                return
            if not (_is_int(gen) and _is_int(seq) and phase in HB_PHASES and (el is None or _is_num(el))):
                c.send({"t": "denied", "reason": "malformed hb"})
                return
            r = mach.hb(gen, seq, phase, el)
            if r[0] == "ok":
                c.send({"t": "ok", "gen": r[1], "seq": r[2]})
            else:
                c.send({"t": "revoked", "gen": r[1], "reason": r[2]})
        elif t == "release":
            gen, out = m.get("gen"), clean_outcome(m.get("outcome"))
            if c is not self.lease_conn or not _is_int(gen) or out is None:
                c.send({"t": "denied", "reason": "release refused (not the lease connection / malformed)"})
                return
            L = mach.lease
            arm = L["arm"] if L else None
            acts = mach.release(gen, out, active=self.provider.active_goals(arm) if arm else ())
            self.run_actions(acts)
            c.send({"t": "released", "gen": gen, "state": mach.state})

    def _answer_pending(self):
        now = self.clock()
        for p in list(self.pending):
            res = self._snapshot_result(p["tok"])
            if res is None:
                if now - p["t0"] <= GRAPH_DEADLINE_S:
                    continue
                res = (False, f"no complete graph snapshot within {GRAPH_DEADLINE_S:g} s")
            self.pending.remove(p)
            ok_graph, why = res
            try:
                if p["kind"] == "enable":
                    self._finish_enable(p, ok_graph, why)
                else:
                    self._finish_acquire(p, ok_graph, why)
            except Exception as e:                                 # noqa: BLE001
                self.core_error("pending " + p["kind"], e)

    def _finish_enable(self, p, ok_graph, why):
        epoch, arm = p["epoch"], p["arm"]
        if self.shutdown_deadline is not None:
            return self.emit({"event": "enable_result", "epoch": epoch, "ok": False, "reason": "the guard is shutting down"})
        checks = self.evaluate(arm=arm, refreshed=ok_graph, leasing=False)
        if not A.all_ok(checks):
            return self.emit({"event": "enable_result", "epoch": epoch, "ok": False,
                              "reason": "authority checks failed: " + A.failure_text(checks), "checks": checks})
        ok, why2 = self.machine.enable(epoch, arm, p["ttl"])
        self.emit({"event": "enable_result", "epoch": epoch, "ok": ok, "reason": why2 or None, "checks": checks})

    def _finish_acquire(self, p, ok_graph, why):
        c, arm, uuid_text = p["conn"], p["arm"], p["uuid"]
        if c.dead or c.gen != self.job_gen or self.job is None or self.job.get("conn") is not c:
            return
        checks = self.evaluate(leased_uuid=uuid_text, arm=arm, refreshed=ok_graph, leasing=False)
        healthy, hd = self.healthy()
        res = self.machine.acquire(arm, uuid_text, p["label"], A.all_ok(checks), A.failure_text(checks), healthy, hd)
        if res[0] == "granted":
            self.sender, self.lease_conn = c.sender, c
            self.provider.mark_lease_start(arm)
            # Persist before the sender can submit a goal. Disk I/O stays on the writer thread.
            self._write_state(self.machine, self.machine.lease)
            self._pending_grant = (c, res[1], arm, uuid_text, p["label"], self._state_ticket)
            self._deliver_grant()
        else:
            self.denied.append({"t": time.time(), "reason": res[1]})
            del self.denied[:-10]
            c.send({"t": "denied", "reason": res[1]})
            self.emit({"event": "lease_denied", "reason": res[1], "arm": arm})

    def _deliver_grant(self):
        if self._pending_grant is None:
            return
        c, gen, arm, uuid_text, label, ticket = self._pending_grant
        if ticket is not None and not ticket["done"].is_set():
            return
        self._pending_grant = None
        if ticket is not None and ticket["error"] is not None:
            self.run_actions(self.machine.revoke("lease state persistence failed"))
            c.send({"t": "denied", "reason": "lease state persistence failed"})
            return
        if (self.machine.state != "leased" or self.machine.lease["gen"] != gen
                or c.dead or c.gen != self.job_gen or self.lease_conn is not c):
            c.send({"t": "denied", "reason": "lease ended before durable grant"})
            return
        c.send({"t": "granted", "gen": gen})
        self.emit({"event": "lease", "gen": gen, "arm": arm, "uuid": uuid_text, "label": label})

    # ------------------------------------------------------------------ health / status
    def healthy(self) -> tuple:
        lag = self.clock() - self.last_loop
        if lag > 0.5:
            return False, f"the guard loop stalled for {lag:.2f} s"
        if self.shutdown_deadline is not None:
            return False, "the guard is shutting down"
        p = getattr(self.provider, "problem", None)
        if p:
            return False, str(p)
        return True, ""

    def status_obj(self) -> dict:
        m, now = self.machine, self.clock()
        healthy, hd = self.healthy()
        hw = self.provider.hardware_summary()
        st = {"event": "status", "target": self.tg.name, "domain": self.tg.ros_domain_id, "t": time.time(), "pid": os.getpid(),
              "guard": True, "healthy": healthy, "healthy_detail": hd, "expected_hardware": self.tg.expected_hardware,
              "hardware": hw.get("components", []), "hardware_ok": hw.get("ok", False), "hardware_detail": hw.get("detail"),
              "arms": self.provider.arm_summary(), "node_count": hw.get("node_count"), "nodes": hw.get("nodes", []),
              "enabled": m.is_enabled(), "epoch": m.enabled["epoch"] if m.enabled else None,
              "arm": m.enabled["arm"] if m.enabled else None, "expires_in_s": m.expires_in(), "disabled_reason": m.disabled_reason,
              "checks": self.checks, "checks_age_s": None if self.checks_t is None else now - self.checks_t,
              "lease": m.lease_view(), "unresolved": m.unresolved, "state": m.state,
              "job": None if not self.job else {"pid": self.job["pid"], "node": self.job.get("node"), "connected": self.job.get("conn") is not None},
              "denied": self.denied[-3:], "reports": self.reports[-3:], "dropped_lines": self.out.dropped, "core_errors": self.errors}
        return st

    # ------------------------------------------------------------------ one loop iteration
    def step(self, spin: bool = True):
        """One iteration; each phase has its own exception boundary (the tick always runs, so heartbeat expiry and cancels survive)."""
        now = self.clock()
        if spin:
            try:
                self.provider.spin(STEP_PERIOD_S)
            except Exception as e:                                 # noqa: BLE001
                self.core_error("provider.spin", e)
                time.sleep(0.002)
        self.last_loop = now
        for _ in range(MAX_CMDS_PER_STEP):
            try:
                c = self.cmds.get_nowait()
            except queue.Empty:
                break
            try:
                if isinstance(c, dict):
                    self.handle_cmd(c)
            except Exception as e:                                 # noqa: BLE001
                self.core_error("handle_cmd", e)
        if self.srv is not None:
            try:
                served = set()
                for key, _ in self.sel.select(0):
                    if key.data == "srv":
                        self._accept()
                    else:
                        served.add(id(key.data))
                        self._read(key.data)
                for c in list(self.conns):                         # D5: complete messages left over from an earlier burst
                    if not c.dead and id(c) not in served and b"\n" in c.buf:
                        self._process(c)
            except Exception as e:                                 # noqa: BLE001
                self.core_error("socket", e)
        try:
            self._answer_pending()
        except Exception as e:                                     # noqa: BLE001
            self.core_error("pending", e)
        m = self.machine
        try:
            if self.sender is not None and m.state == "leased" and self.pid_dead(self.sender):
                self.run_actions(m.job_gone("the job process is gone"))
        except Exception as e:                                     # noqa: BLE001
            self.core_error("pid check", e)
        busy = m.state != "free" or m.enabled is not None
        if self.checks_t is None or now >= self.next_check:
            self.next_check = now + (CHECK_PERIOD_ACTIVE_S if busy else CHECK_PERIOD_IDLE_S)
            self._evaluate_checks(now)
        obs = {"authority_ok": A.all_ok(self.checks), "authority_detail": A.failure_text(self.checks)}
        L = m.lease
        if m.state != "free" and L is not None:
            self._fill_obs(obs, L, m, now)
            if m.state == "leased" and self.checks_t != now:        # leased: authority from fresh evidence on every iteration
                self._evaluate_checks(now)
                obs["authority_ok"], obs["authority_detail"] = A.all_ok(self.checks), A.failure_text(self.checks)
        else:
            self.stand = None
        try:
            self.run_actions(m.tick(obs))
            self._deliver_grant()
        except Exception as e:                                     # noqa: BLE001
            self.core_error("machine.tick", e)
        if now >= self.next_status:
            self.next_status = now + STATUS_PERIOD_S
            try:
                self.emit(self.status_obj(), droppable=True)
            except Exception as e:                                 # noqa: BLE001
                self.core_error("status", e)
        try:
            self._write_state(m, L)
        except Exception as e:                                     # noqa: BLE001
            self.core_error("state file", e)
        # D2: a guard whose lease is not free NEVER exits on a deadline: it keeps its flocks and socket and keeps cancelling.
        if self.shutdown_deadline is not None and m.state == "free":
            self.exited = True

    def _evaluate_checks(self, now):
        try:
            self.checks = self.evaluate()
        except Exception as e:                                     # noqa: BLE001 - failing evidence = failing authority (fail closed)
            self.core_error("evaluate", e)
            self.checks = [{"name": "evaluation", "ok": False, "detail": f"the authority evaluation failed: {e!r}"}]
        self.checks_t = now

    def _fill_obs(self, obs, L, m, now):
        arm, uuid_text = L["arm"], L["uuid"]
        try:
            obs["uuid_status"], obs["uuid_ever_seen"] = self.provider.uuid_status(arm, uuid_text)
            obs["active"] = self.provider.active_goals(arm)
            obs["status_valid"], obs["status_gen"] = self.provider.status_valid_gen(arm, now)
            sd = getattr(self.provider, "status_delivered", None)
            obs["status_delivered"] = bool(sd(arm, now)) if sd is not None else False        # D1: fail closed when the provider cannot say
            obs["controller_holding"] = self.provider.controller_holding(arm, now)
        except Exception as e:                                     # noqa: BLE001 - evidence failed: nothing may conclude
            self.core_error("evidence", e)
            obs.update(uuid_status=None, uuid_ever_seen=False, active=[], status_valid=False, status_gen=None, status_delivered=False,
                       controller_holding=False)
        snd = self.sender
        try:
            obs["job_gone"] = bool(snd is not None and snd.get("closed") and self.pid_dead(snd))      # socket closed AND pid dead
        except Exception as e:                                     # noqa: BLE001
            self.core_error("job_gone", e)
            obs["job_gone"] = False
        ref = m.standstill_ref()
        try:
            if ref is not None and now >= self.next_stand:
                self.next_stand = now + STAND_PERIOD_S
                self.stand = self.provider.standstill(arm, ref, now)
        except Exception as e:                                     # noqa: BLE001
            self.core_error("standstill", e)
            self.stand = None
        obs["standstill"] = self.stand if ref is not None else None

    def state_path_for(self, arm: str) -> Path | None:
        """The durable record file of the lease on target arm `arm`: keyed by the PHYSICAL arm (left / right), not by the target's name."""
        if self.state_dir is None:
            return None
        return Path(self.state_dir) / f"lease-{self.tg.physical_arms()[arm]}.state"

    def _write_state(self, m, L):
        """E5/F11: never file I/O in the loop: the wish (the DURABLE record of a not-free lease) is handed, only when it CHANGED, to the
        LatestWriter thread.  A restarted guard (of this target or of an alias target of the same physical arms) reads it and starts
        SETTLING for that uuid."""
        if self.state_dir is None:
            return
        if m.state == "free" or L is None:
            want, path = None, self._state_path
            self.since = None
        else:
            if self.since is None:
                self.since = time.time()
            path = self.state_path_for(L["arm"])
            want = json.dumps({"pid": os.getpid(), "pgid": os.getpgid(0), "target": self.tg.name, "uuid": L["uuid"], "arm": L["arm"],
                               "physical": self.tg.physical_arms()[L["arm"]],
                               "job_pid": (self.sender or {}).get("pid"), "since": self.since,
                               "detail": f"lease {m.state}: {L['revoked'] or L['why_unresolved'] or 'releasing'}"})
        if path is None:
            return
        if (path, want) != self._state_wish:
            self._state_wish = (path, want)
            self._state_path = path if want is not None else None
            self._state_ticket = self.state_writer.submit(path, want)

    def _record_problem(self, phys: str, path: Path, why: str) -> dict:
        return {"physical": phys, "path": str(path), "uuid": None, "why": why}

    def read_records(self) -> list:
        """F11/D2: one entry per physical arm of this target that has a record file: {"physical", "path", "uuid", "arm", ... , "why"}; "why" is set
        (and uuid None) when the file exists but cannot be read or is not a valid record: that is NOT 'free'."""
        out = []
        if self.state_dir is None:
            return out
        phys_of = self.tg.physical_arms()
        for phys in sorted(set(phys_of.values())):
            path = Path(self.state_dir) / f"lease-{phys}.state"
            try:
                text = path.read_text()
            except FileNotFoundError:
                continue
            except OSError as e:
                out.append(self._record_problem(phys, path, f"unreadable: {e!r}"))
                continue
            try:
                o = json.loads(text)
            except (ValueError, RecursionError) as e:
                out.append(self._record_problem(phys, path, f"not valid JSON: {e!r}"))
                continue
            if not (isinstance(o, dict) and valid_uuid(o.get("uuid")) and o.get("arm") in self.tg.arms and phys_of[o["arm"]] == phys):
                out.append(self._record_problem(phys, path, "not a lease record of this physical arm"))
                continue
            out.append(dict(o, path=str(path), physical=phys, why=None))
        return out

    def restore_from_dir(self) -> bool:
        """F11/D2 (startup, not the loop): any lease record of a physical arm of this target -> start SETTLING for it, never free.  A valid record
        restores its uuid and job pid; an unreadable / malformed one restores an UNKNOWN lease of that arm (cancel-all of the arm, never
        proven free: the operator checks the arm and removes the file).  A second record blocks every enable (check lease_records)."""
        recs = self.read_records()
        if not recs:
            return False
        first, rest = recs[0], recs[1:]
        phys_of = self.tg.physical_arms()
        if first["why"] is None:
            arm = first["arm"]
            self.machine.restore(arm, first["uuid"], f"restored after a guard restart (previous guard pid {first.get('pid')}): {first.get('detail')}")
            jp = first.get("job_pid")
            self.sender = ({"pid": jp, "pidfd": _pidfd(jp), "closed": True, "conn": None} if _is_int(jp) and jp > 0 else
                           {"pid": 0, "pidfd": None, "closed": True, "conn": None, "unknown": True})
            self.since = first.get("since")
            self._state_wish = (Path(first["path"]), json.dumps({k: v for k, v in first.items() if k not in ("path", "why")}))
            self._state_path = Path(first["path"])
        else:
            arm = next((a for a in self.tg.arms if phys_of[a] == first["physical"]), None)
            self.machine.restore(arm, ZERO_UUID, f"the lease record {first['path']} of the {first['physical']} arm is unusable ({first['why']}): the previous "
                                 "lease is unknown, check the arm")
            self.sender = {"pid": 0, "pidfd": None, "closed": True, "conn": None, "unknown": True}
            self._state_path = Path(first["path"])
        self.blocked_records = [f"{r['path']}: " + (r["why"] or "a second lease record") for r in rest]
        return True

    def run(self, stop_event: threading.Event | None = None):
        while not self.exited:
            if stop_event is not None and stop_event.is_set():
                self.begin_shutdown("signal")
                stop_event = None
            self.step()


# ------------------------------------------------------------------------------------------------ graph / status evidence (pure helpers)
STATUS_SETTLE_S = 2.0            # a status subscription must be matched to the SAME single publisher this long before its goal map counts


class GraphIncomplete(Exception):
    pass


def snapshot_graph(list_nodes, get_clients, get_pubs, arms: dict, own_name: str, clock):
    """One ROS graph snapshot.  Raises GraphIncomplete("node X could not be inspected") when a node is enumerated but its clients
    cannot be read (unless an immediate re-list shows it gone).  The caller then INVALIDATES the graph evidence immediately (no older
    clean snapshot is accepted) until a complete snapshot succeeds."""
    names, fjt, mv = [], {a: [] for a in arms}, {a: [] for a in arms}
    for n, ns in list_nodes():
        full = f"{ns.rstrip('/')}/{n}"
        names.append(full)
        if full == own_name:
            continue
        try:
            clients = get_clients(n, ns)
        except Exception:                                        # noqa: BLE001
            if (n, ns) in set(list_nodes()):
                raise GraphIncomplete(f"node {full} could not be inspected")   # still there, clients unreadable: do not pretend to know
            names.remove(full)                                   # it really vanished
            continue
        cn = {c for c, _ in clients}
        for a, spec in arms.items():
            if spec.action + "/_action/send_goal" in cn:
                fjt[a].append(full)
            if spec.move_joint_action + "/_action/send_goal" in cn:
                mv[a].append(full)
    pubs = {a: list(get_pubs(spec.trajectory_topic)) for a, spec in arms.items()}
    return {"t": clock(), "nodes": names, "traj_pubs": pubs, "fjt_clients": fjt, "move_clients": mv}


JOINT_SET_MAX_SPREAD_S = 0.05    # joints of one arm in one sample: all received within this spread (normally: the same message)


class JointSets:
    """Admits a sample (oldest receive time, q) of an arm into ``hist[arm]`` only when ALL six joints were updated together: by the same
    message, or (a split stack) every constituent received within JOINT_SET_MAX_SPREAD_S.  A joint that stopped updating while the others
    keep publishing yields NO sample, so its cached value is never re-stamped as fresh.  ``hist`` entries are (time, q), time = the
    OLDEST constituent receive time (the freshness of the arm)."""

    def __init__(self, arms: dict, hist: dict, max_spread_s: float = JOINT_SET_MAX_SPREAD_S):
        self.arms, self.hist, self.max_spread_s = arms, hist, max_spread_s
        self.pos, self.rx = {}, {}

    def on_message(self, now: float, names, positions):
        import math
        import numpy as np
        for n, p in zip(names, positions):
            if math.isfinite(p):
                self.pos[n], self.rx[n] = float(p), now
            else:
                self.rx.pop(n, None)
        for a, joints in self.arms.items():
            if all(j in self.rx for j in joints):
                ts = [self.rx[j] for j in joints]
                if max(ts) - min(ts) <= self.max_spread_s:
                    self.hist[a].append((min(ts), np.array([self.pos[j] for j in joints])))


class ControllerHold:
    """Controller-side evidence that an arm is holding: the controller's reference (Humble: `desired`) positions changed by at most
    POS_TOL_DEG and its velocities stay ~0 over the last WINDOW_S, with messages spanning at least MIN_SPAN_S.

    F3: a message is a valid sample only when its joint names are exactly the arm's six joints (mapped BY NAME), with six finite
    positions and six finite velocities (missing velocities = not holding).  An invalid message is recorded as an invalid sample: it
    fails the check (fresh time, holding False); NaN never reaches a comparison."""
    WINDOW_S, POS_TOL_DEG, VEL_TOL, MIN_SPAN_S = 0.5, 0.01, 1e-3, 0.4

    def __init__(self, joint_names=None):
        import collections
        self.joints = list(joint_names) if joint_names else None
        self.buf = collections.deque(maxlen=400)

    def on_state(self, now: float, names, positions, velocities):
        import math
        try:
            names, pos, vel = list(names), [float(x) for x in positions], [float(x) for x in velocities]
        except (TypeError, ValueError):
            self.buf.append((now, None, None, "malformed controller state"))
            return
        if self.joints is not None:
            if sorted(names) != sorted(self.joints):
                self.buf.append((now, None, None, f"controller state joint names {names} are not exactly the arm's six joints"))
                return
            if len(pos) != len(names) or len(vel) != len(names):
                why = "velocities missing" if len(vel) != len(names) else "positions missing"
                self.buf.append((now, None, None, f"controller state: {why} (positions {len(pos)}, velocities {len(vel)}, joints {len(names)})"))
                return
            order = [names.index(j) for j in self.joints]
            pos, vel = [pos[i] for i in order], [vel[i] for i in order]
        if not (pos and len(pos) == len(vel) and all(math.isfinite(x) for x in pos) and all(math.isfinite(x) for x in vel)):
            self.buf.append((now, None, None, "controller state has missing or non-finite positions / velocities"))
            return
        self.buf.append((now, pos, vel, None))

    def view(self, now: float) -> dict:
        import math
        if not self.buf:
            return {"t": None, "holding": False, "detail": "no controller state received"}
        t_last = self.buf[-1][0]
        win = [e for e in self.buf if e[0] >= now - self.WINDOW_S]
        bad = [e for e in win if e[1] is None]
        if bad:
            return {"t": t_last, "holding": False, "detail": bad[-1][3]}
        if len(win) < 3 or win[-1][0] - win[0][0] < self.MIN_SPAN_S:
            return {"t": t_last, "holding": False, "detail": f"only {len(win)} controller state message(s) in the last {self.WINDOW_S:g} s"}
        n = len(win[0][1])
        spread = max(max(e[1][j] for e in win) - min(e[1][j] for e in win) for j in range(n))
        vmax = max(abs(v) for e in win for v in e[2])
        if not (math.degrees(spread) <= self.POS_TOL_DEG):                 # written so that a NaN fails
            return {"t": t_last, "holding": False, "detail": f"controller reference moved {math.degrees(spread):.3f} deg in {self.WINDOW_S:g} s"}
        if not (vmax <= self.VEL_TOL):
            return {"t": t_last, "holding": False, "detail": f"controller reference velocity {vmax:.4f} rad/s"}
        return {"t": t_last, "holding": True, "detail": "controller holding"}


class LatestWriter:
    """File writes off the guard loop (E5): ``submit`` stores the LATEST wish (replaces a pending one) and returns at once; a thread
    does the (possibly blocking) write / unlink; failures are ignored."""

    def __init__(self):
        import threading as _t
        self._cv = _t.Condition()
        self._slot = None
        _t.Thread(target=self._run, daemon=True, name="state-writer").start()

    def submit(self, path, text):
        ticket = {"done": threading.Event(), "error": None}
        with self._cv:
            if self._slot is not None:
                old = self._slot[2]
                old["error"] = "superseded"
                old["done"].set()
            self._slot = (path, text, ticket)
            self._cv.notify()
        return ticket

    def _run(self):
        while True:
            with self._cv:
                while self._slot is None:
                    self._cv.wait()
                path, text, ticket = self._slot
                self._slot = None
            try:
                if text is None:
                    if path.exists():
                        path.unlink()
                else:
                    tmp = path.with_name(path.name + ".tmp")
                    with tmp.open("w") as f:
                        f.write(text)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp, path)
                fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            except Exception as e:  # retain the worker and report any failed persistence operation
                ticket["error"] = repr(e)
            finally:
                ticket["done"].set()


def _pname(v) -> str:
    """Name of a QoS policy value (an rclpy enum, or anything with .name / a plain string)."""
    return str(getattr(v, "name", v)).upper()


def qos_problem(pub_qos, sub_qos):
    """Why a publisher with QoS ``pub_qos`` (from the graph) can NOT deliver to a subscription with QoS ``sub_qos`` (None = compatible as far as
    reliability and durability go).  RELIABLE needs a RELIABLE publisher, TRANSIENT_LOCAL needs a TRANSIENT_LOCAL one; a policy that is not
    stated (UNKNOWN / SYSTEM_DEFAULT) is no evidence of a problem here: the incompatible-QoS event of the subscription covers it."""
    pr, sr = _pname(getattr(pub_qos, "reliability", "UNKNOWN")), _pname(getattr(sub_qos, "reliability", "UNKNOWN"))
    pd, sd = _pname(getattr(pub_qos, "durability", "UNKNOWN")), _pname(getattr(sub_qos, "durability", "UNKNOWN"))
    if sr == "RELIABLE" and pr == "BEST_EFFORT":
        return f"the status publisher is BEST_EFFORT but our subscription is RELIABLE"
    if sd == "TRANSIENT_LOCAL" and pd == "VOLATILE":
        return f"the status publisher is VOLATILE but our subscription is TRANSIENT_LOCAL"
    return None


class StatusTracker:
    """Per-arm evidence of an action status topic.  It is built from FACTS, never from elapsed time alone (D1 / F1):

      * the topic has exactly one publisher (endpoint GID) that stayed the same for STATUS_SETTLE_S (graph),
      * that publisher's QoS can deliver to our subscription (``qos_problem``), and the subscription of this generation has not reported an
        incompatible-QoS event (``note_incompatible_qos``),
      * the off-loop publisher query is current (``stalled`` when it is not), and the latest array was small enough to be trusted.

    ``valid`` = all of that held at the latest observation (``t``, age rule).  An array that was DELIVERED on this generation
    (``on_array``) is recorded separately (``delivered``): a ROS 2 action server publishes its status array only when a goal changes state,
    so on a controller generation without any goal no array can arrive and ``delivered`` stays False; after OUR goal was accepted an array
    must have arrived (lease.py requires ``delivered`` for every release / settle gate then).  A vanished, replaced or duplicated publisher
    drops the cached goal map, the delivery record and restarts the settle time (a new generation)."""

    def __init__(self, settle_s: float = STATUS_SETTLE_S):
        self.settle_s = settle_s
        self.gid = None
        self.since = None
        self.t = None
        self.goals = {}
        self.generation = 0              # bumped at every reset: terminal evidence is bound to the generation it was seen in
        self.delivered_t = None          # time of the latest array delivered on THIS generation (None: none yet)
        self.qos_reason = None           # the publisher's QoS cannot deliver to our subscription (graph fact)
        self.incompatible = None         # the subscription of this generation reported an incompatible-QoS event
        self.overflow = None             # the latest array was too long to be trusted
        self.stall_reason = None

    def _reset_generation(self):
        self.generation += 1
        self.delivered_t, self.incompatible, self.overflow, self.qos_reason, self.stall_reason = None, None, None, None, None

    @property
    def delivered(self) -> bool:
        return self.delivered_t is not None

    def valid(self, now: float, max_age_s: float = 0.3) -> bool:
        return self.t is not None and now - self.t <= max_age_s

    def why_invalid(self) -> str:
        if self.stall_reason:
            return self.stall_reason
        if self.incompatible:
            return self.incompatible
        if self.qos_reason:
            return self.qos_reason
        if self.overflow:
            return self.overflow
        if self.gid is None:
            return "no single status publisher"
        return "the status publisher has not been matched long enough"

    def stalled(self, why: str):
        """The off-loop publisher query is missing / old: nothing is known now (the evidence is NOT carried forward)."""
        self.t = None
        self.stall_reason = why

    def note_incompatible_qos(self, detail: str):
        """The subscription of the CURRENT generation was told its QoS is incompatible with a publisher: no delivery can happen."""
        self.incompatible = detail
        self.t = None

    def observe(self, now: float, gids: list, qos_reason=None) -> bool:
        """gids: endpoint GIDs of the publishers currently on the status topic; qos_reason: ``qos_problem`` of the (single) publisher.
        Returns True when the goal map was dropped."""
        dropped = False
        self.stall_reason = None
        if len(gids) != 1 or (self.gid is not None and gids[0] != self.gid):
            dropped = bool(self.goals) or self.gid is not None
            self.gid, self.since, self.t, self.goals = (gids[0] if len(gids) == 1 else None), (now if len(gids) == 1 else None), None, {}
            self._reset_generation()
            return dropped
        if self.gid is None:
            self.gid, self.since = gids[0], now
            self._reset_generation()
        self.qos_reason = qos_reason
        if qos_reason or self.incompatible or self.overflow:
            self.t = None                                        # a publisher that cannot reach us proves nothing
            return False
        if now - self.since >= self.settle_s:
            self.t = now
        return False

    def on_array(self, goals: dict, now=None):
        if self.gid is not None:
            self.goals = dict(goals)
            self.overflow = None
            self.delivered_t = time.monotonic() if now is None else now

    def on_oversized(self, n: int):
        """An array longer than MAX_STATUS_GOALS: not iterated, not trusted (fail closed)."""
        if self.gid is not None:
            self.overflow = f"the action status array has {n} entries (limit {MAX_STATUS_GOALS}): not trusted"
            self.goals = {}
            self.t = None


# ------------------------------------------------------------------------------------------------ ROS evidence
class RosEvidence:
    """The provider backed by ROS 2 (rclpy).  Read only; the only thing it sends is CancelGoal requests."""

    def __init__(self, tg: T.Target):
        import collections
        import rclpy
        from action_msgs.msg import GoalStatusArray
        from action_msgs.srv import CancelGoal
        from controller_manager_msgs.srv import ListControllers, ListHardwareComponents
        from igus_rebel_msgs.msg import HardwareState
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from rclpy.qos_event import SubscriptionEventCallbacks
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String

        self.tg, self.rclpy, self.collections = tg, rclpy, collections
        self.CancelGoal, self.ListControllers, self.ListHardwareComponents = CancelGoal, ListControllers, ListHardwareComponents
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("vla_hub_guard")
        self.name = "/vla_hub_guard"
        self.problem = None
        self.on_cancel = None
        self.arms = list(tg.arms)
        self.hist = {a: collections.deque(maxlen=SAMPLE_HIST_LEN) for a in self.arms}
        self.jsets = JointSets({a: spec.joint_names for a, spec in tg.arms.items()}, self.hist)
        self.hw_msgs = {a: collections.deque(maxlen=200) for a in self.arms}
        self.hw_seq = {}
        self.status_goals = {a: {} for a in self.arms}
        self.seen = {a: {} for a in self.arms}
        self.status_trk = {a: StatusTracker() for a in self.arms}
        self.ctrl_hold = {a: ControllerHold(spec.joint_names) for a, spec in tg.arms.items()}
        self.next_gid = 0.0
        self.controllers = {"t": None, "states": {}, "error": None}
        self.hwcomps = {"t": None, "components": [], "error": None}
        self.description = {"t": None, "ips": {}, "error": "no /robot_description received yet"}
        self.graph = {"t": None, "nodes": [], "traj_pubs": {}, "fjt_clients": {}, "move_clients": {}}
        self.lease_start = None
        self.cm = tg.controller_manager
        for topic in sorted({s.state_topic for s in tg.arms.values()}):
            self.node.create_subscription(JointState, topic, self._on_joints, qos_profile_sensor_data)
        hwq = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.stq = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                              history=HistoryPolicy.KEEP_LAST)
        self.GoalStatusArray = GoalStatusArray
        self.SubscriptionEventCallbacks = SubscriptionEventCallbacks
        self.status_subs, self.status_cur = {}, {}
        self._pubinfo = {}                                       # arm -> {"t", "pubs": [(gid, qos)], "error"}: filled by the status-graph thread
        for a, spec in tg.arms.items():
            self.node.create_subscription(HardwareState, spec.hardware_state_topic, lambda m, a=a: self._on_hw(a, m), hwq)
            self._new_status_sub(a)
        from control_msgs.msg import JointTrajectoryControllerState
        for a, spec in tg.arms.items():
            self.node.create_subscription(JointTrajectoryControllerState, spec.controller_state_topic,
                                          lambda m, a=a: self._on_ctrl_state(a, m), qos_profile_sensor_data)
        self.node.create_subscription(String, tg.robot_description_topic, self._on_desc, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.cancel_cli = {a: self.node.create_client(CancelGoal, spec.action + "/_action/cancel_goal") for a, spec in tg.arms.items()}
        self.lc_cli = self.node.create_client(ListControllers, f"{self.cm}/list_controllers")
        self.hw_cli = self.node.create_client(ListHardwareComponents, f"{self.cm}/list_hardware_components")
        self.fut_lc = self.fut_hw = None
        self.t_lc = self.t_hw = 0.0
        self.next_lc = self.next_hw = self.next_graph = 0.0
        self.cancels = []           # (future, t, arm, kind, uuid)
        self._start_graph_worker()
        self._start_pubinfo_worker()

    # ------------------------------------------------------------------ callbacks
    def _on_joints(self, msg):
        self.jsets.on_message(time.monotonic(), msg.name, msg.position)

    def _on_ctrl_state(self, arm, msg):
        ref = msg.reference if len(msg.reference.positions) else msg.desired       # Humble fills `desired`, newer `reference`
        self.ctrl_hold[arm].on_state(time.monotonic(), msg.joint_names, ref.positions, ref.velocities)

    def _new_status_sub(self, arm):
        """F4: bind the status data to the publisher it came from by binding it to the SUBSCRIPTION: on every publisher change the old
        subscription is destroyed and a new one (a new generation object) is created; a callback carries its generation and is ignored
        when it is not the current one (Humble rclpy gives no publisher GID in the callback)."""
        old = self.status_subs.pop(arm, None)
        if old is not None:
            try:
                self.node.destroy_subscription(old)
            except Exception:                                    # noqa: BLE001
                pass
        gen = object()
        self.status_cur[arm] = gen
        # D1: the middleware tells us when it could not match our subscription to a publisher because of incompatible QoS
        cbs = self.SubscriptionEventCallbacks(incompatible_qos=lambda info, a=arm, g=gen: self._on_status_incompat(a, g, info))
        self.status_subs[arm] = self.node.create_subscription(
            self.GoalStatusArray, self.tg.arms[arm].action + "/_action/status", lambda m, a=arm, g=gen: self._on_status(a, g, m), self.stq,
            event_callbacks=cbs)

    def _on_status_incompat(self, arm, gen, info):
        if gen is not self.status_cur.get(arm):
            return
        self.status_trk[arm].note_incompatible_qos(f"our status subscription reported incompatible QoS with the publisher (policy kind "
                                                   f"{getattr(info, 'last_policy_kind', '?')}, total {getattr(info, 'total_count', '?')})")

    def _on_hw(self, arm, msg):
        now = time.monotonic()
        self.hw_msgs[arm].append((now, msg))
        s = int(msg.status_sequence)
        best, t_adv = self.hw_seq.get(arm, (-1, now))
        if s > best:
            self.hw_seq[arm] = (s, now)
        elif arm not in self.hw_seq:
            self.hw_seq[arm] = (best, t_adv)

    def _on_status(self, arm, gen, msg):
        if gen is not self.status_cur.get(arm):
            return                                               # a queued callback of an earlier subscription / publisher
        import uuid as _uuid
        n = len(msg.status_list)
        if n > MAX_STATUS_GOALS:                                 # D4: never iterate an unbounded array; an array that cannot be trusted is no evidence
            self.status_trk[arm].on_oversized(n)
            return
        goals = {}
        seen = self.seen[arm]
        for s in msg.status_list:
            u = str(_uuid.UUID(bytes=bytes(s.goal_info.goal_id.uuid)))
            goals[u] = int(s.status)
            seen[u] = int(s.status)
        while len(seen) > MAX_SEEN_PER_ARM:                      # D4: bounded history: the oldest terminal goal ids go first
            old = next((k for k, v in seen.items() if v in A.TERMINAL_STATUSES and k not in goals), None)
            del seen[old if old is not None else next(iter(seen))]
        self.status_trk[arm].on_array(goals, time.monotonic())

    def _on_desc(self, msg):
        import xml.etree.ElementTree as ET
        try:
            root = ET.fromstring(msg.data)
            ips = {}
            for rc in root.iter("ros2_control"):
                ip = None
                for p in rc.iter("param"):
                    if p.get("name") == "robot_ip":
                        ip = (p.text or "").strip()
                ips[rc.get("name")] = ip
            self.description = {"t": time.monotonic(), "ips": ips, "error": None}
        except ET.ParseError as e:
            self.description = {"t": time.monotonic(), "ips": {}, "error": f"/robot_description is not parsable: {e}"}

    # ------------------------------------------------------------------ periodic
    def spin(self, dt: float):
        try:
            self.rclpy.spin_once(self.node, timeout_sec=dt)
            self.problem = None
        except Exception as e:                                   # noqa: BLE001
            self.problem = f"spin failed: {e!r}"
            time.sleep(0.02)
        now = time.monotonic()
        for a, spec in self.tg.arms.items():                     # D5 / D1: matched to exactly one, unchanged status publisher with compatible QoS
            trk = self.status_trk[a]
            info = self._pubinfo.get(a)
            try:
                if info is None or info.get("error") or now - info["t"] > STATUS_PUBINFO_MAX_AGE_S:
                    trk.stalled("the status publisher query is not current: " + (str((info or {}).get("error")) if info and info.get("error") else "no answer yet / stalled"))
                    continue
                pubs = info["pubs"]
                reason = qos_problem(pubs[0][1], self.stq) if len(pubs) == 1 else None
                gen = trk.generation
                trk.observe(now, [g for g, _ in pubs], reason)
                if trk.generation != gen:
                    self.seen[a].clear()                         # E4: terminal history is bound to the publisher generation
                    self._new_status_sub(a)                      # F4: a fresh subscription = a fresh generation (transient-local replays)
            except Exception as e:                               # noqa: BLE001
                trk.observe(now, [])
                self.seen[a].clear()
                try:
                    self._new_status_sub(a)
                except Exception:                                # noqa: BLE001
                    pass
                self.problem = f"status publisher query failed: {e!r}"
        if self.fut_lc is not None and now - self.t_lc > 2.0:       # a lost response must not block the polling for ever
            self.fut_lc = None
        if self.fut_hw is not None and now - self.t_hw > 2.0:
            self.fut_hw = None
        if now >= self.next_lc and self.fut_lc is None and self.lc_cli.service_is_ready():
            self.next_lc, self.fut_lc, self.t_lc = now + 0.5, self.lc_cli.call_async(self.ListControllers.Request()), now
        if now >= self.next_hw and self.fut_hw is None and self.hw_cli.service_is_ready():
            self.next_hw, self.fut_hw, self.t_hw = now + 1.0, self.hw_cli.call_async(self.ListHardwareComponents.Request()), now
        if self.fut_lc is not None and self.fut_lc.done():
            f, self.fut_lc = self.fut_lc, None
            if f.exception() is None:
                self.controllers = {"t": now, "states": {c.name: c.state for c in f.result().controller}, "error": None}
            else:
                self.controllers = {"t": now, "states": {}, "error": f"list_controllers failed: {f.exception()}"}
        if self.fut_hw is not None and self.fut_hw.done():
            f, self.fut_hw = self.fut_hw, None
            from . import hwcheck as H
            if f.exception() is None:
                self.hwcomps = {"t": now, "components": H.components_from_response(f.result()), "error": None}
            else:
                self.hwcomps = {"t": now, "components": [], "error": f"list_hardware_components failed: {f.exception()}"}
        for item in list(self.cancels):
            fut, t_sent, arm, kind, u = item
            if fut.done():
                self.cancels.remove(item)
                d = {"arm": arm, "kind": kind, "uuid": u, "latency_s": now - t_sent}
                if fut.exception() is not None:
                    d.update(ok=False, error=str(fut.exception()))
                else:
                    r = fut.result()
                    d.update(ok=True, return_code=int(r.return_code), goals_canceling=len(r.goals_canceling))
                if self.on_cancel:
                    self.on_cancel(d)
            elif now - t_sent > 3.0:
                self.cancels.remove(item)
                if self.on_cancel:
                    self.on_cancel({"arm": arm, "kind": kind, "uuid": u, "ok": False, "error": "no answer within 3 s"})

    # ---- F6: the graph walk happens OFF the loop, in a worker thread (a periodic 2 Hz refresh and on-demand snapshots for enable / acquire)
    def _start_graph_worker(self):
        self._gcv = threading.Condition()
        self._greq = []                  # (ticket, time requested)
        self._gres = {}
        self._gnext = 0
        threading.Thread(target=self._graph_loop, daemon=True, name="graph-worker").start()

    def _graph_loop(self):
        while True:
            with self._gcv:
                self._gcv.wait(0.5)
                reqs, self._greq = self._greq, []
            t_start = time.monotonic()
            ok = self._graph(t_start)
            with self._gcv:
                for tok, t_req in reqs:
                    self._gres[tok] = (ok, "" if ok else str(self.graph.get("incomplete") or "graph snapshot incomplete"))
                for k in list(self._gres)[:-32]:
                    del self._gres[k]

    def _start_pubinfo_worker(self):
        threading.Thread(target=self._pubinfo_loop, daemon=True, name="status-graph").start()

    def _pubinfo_loop(self):
        """D4 / F6: the status publishers of both arms (GID and QoS from the graph) are queried HERE, never on the guard loop."""
        while True:
            for a, spec in self.tg.arms.items():
                topic = spec.action + "/_action/status"
                try:
                    pubs = [(bytes(i.endpoint_gid), i.qos_profile) for i in self.node.get_publishers_info_by_topic(topic)]
                    self._pubinfo[a] = {"t": time.monotonic(), "pubs": pubs, "error": None}
                except Exception as e:                           # noqa: BLE001
                    self._pubinfo[a] = {"t": time.monotonic(), "pubs": [], "error": repr(e)}
            time.sleep(0.1)

    def begin_graph_snapshot(self):
        with self._gcv:
            self._gnext += 1
            tok = self._gnext
            self._greq.append((tok, time.monotonic()))
            self._gcv.notify()
        return tok

    def graph_snapshot_result(self, tok):
        with self._gcv:
            return self._gres.get(tok)

    def _graph(self, now) -> bool:
        """Refresh the graph evidence; True = a complete snapshot was stored.  An incomplete / failed refresh INVALIDATES the evidence
        at once (graph_fresh fails with the reason) until a complete snapshot succeeds."""
        t0 = time.monotonic()
        try:
            g = snapshot_graph(self.node.get_node_names_and_namespaces, self.node.get_client_names_and_types_by_node,
                               lambda topic: [f"{p.node_namespace.rstrip('/')}/{p.node_name}"
                                              for p in self.node.get_publishers_info_by_topic(topic)],
                               self.tg.arms, self.name, time.monotonic)
        except GraphIncomplete as e:
            self.graph = {**self.graph, "t": None, "incomplete": str(e)}
            return False
        except Exception as e:                                   # noqa: BLE001
            self.graph = {**self.graph, "t": None, "incomplete": f"graph query failed: {e!r}"}
            self.problem = f"graph query failed: {e!r}"
            return False
        if time.monotonic() - t0 > 1.0:
            self.graph = {**self.graph, "t": None, "incomplete": f"graph query took {time.monotonic() - t0:.1f} s (limit 1 s)"}
            return False
        self.problem = None
        self.graph = g
        return True

    # ------------------------------------------------------------------ the provider interface
    def evidence(self, now, lease_arm=None):
        hw, joints, status = {}, {}, {}
        from . import hwcheck as H
        for a, spec in self.tg.arms.items():
            if self.hw_msgs[a]:
                rx, m = self.hw_msgs[a][-1]
                best, t_adv = self.hw_seq.get(a, (-1, rx))
                hw[a] = {"t": rx, "component": m.component, "failures": H.hardware_state_failures(m), "move_active": bool(m.move_active),
                         "seq_stuck_s": max(0.0, rx - t_adv)}
            if self.hist[a]:
                joints[a] = {"t": self.hist[a][-1][0]}
            trk = self.status_trk[a]
            status[a] = {"t": trk.t, "goals": dict(trk.goals), "delivered": trk.delivered}
        controller = {a: self.ctrl_hold[a].view(now) for a in self.arms}
        return {"graph": self.graph, "hw": hw, "joints": joints, "status": status, "controllers": self.controllers, "controller": controller,
                "hwcomps": self.hwcomps, "description": self.description, "other_arm": self.other_arm_view(lease_arm, now)}

    def _ns(self, arm):
        spec = self.tg.arms[arm]
        return types.SimpleNamespace(sample_hist=self.hist[arm], hw_required=True, hw_msgs=self.hw_msgs[arm], hw_owner=spec.hardware_component)

    def standstill(self, arm, t_ref, now):
        import math
        import replay_episode as R
        return R.Runner._standstill_now(self._ns(arm), t_ref, R.STANDSTILL_WINDOW_S, math.radians(STILL_TOL_DEG))

    def other_arm_view(self, lease_arm, now):
        import numpy as np
        out = {}
        for a in self.arms:
            if a == lease_arm or not self.hist[a]:
                continue
            t_new, q = self.hist[a][-1]
            if self.lease_start is not None and a in self.lease_start:
                dev = float(np.degrees(np.abs(q - self.lease_start[a]).max()))
                out[a] = {"t": t_new, "deviation_deg": dev, "still": dev <= A.OTHER_ARM_MAX_DEV_DEG, "detail": f"{dev:.2f} deg since the lease started"}
            else:
                s = self.standstill(a, now - OTHER_STILL_LOOKBACK_S, now)
                out[a] = {"t": t_new, "deviation_deg": None, "still": bool(s["standstill_verified"]), "detail": s.get("standstill_detail")}
        return out

    def mark_lease_start(self, arm):
        self.lease_start = {a: self.hist[a][-1][1].copy() for a in self.arms if a != arm and self.hist[a]}

    def clear_lease(self):
        self.lease_start = None

    def uuid_status(self, arm, uuid_text):
        st = self.seen[arm].get(uuid_text)
        return st, uuid_text in self.seen[arm]

    def active_goals(self, arm):
        return A.active_goals({"goals": self.status_trk[arm].goals})

    def status_valid_gen(self, arm, now):
        trk = self.status_trk[arm]
        return trk.valid(now), trk.generation

    def status_delivered(self, arm, now=None):
        """An array was DELIVERED on the current controller generation (and the evidence is valid now)."""
        trk = self.status_trk[arm]
        return bool(trk.delivered and trk.valid(time.monotonic() if now is None else now))

    def controller_holding(self, arm, now):
        v = self.ctrl_hold[arm].view(now)
        return bool(v["holding"] and v["t"] is not None and now - v["t"] <= A.FAST_MAX_AGE_S)

    def _cancel(self, arm, uuid_text, kind):
        req = self.CancelGoal.Request()
        if uuid_text is not None:
            import uuid as _uuid
            req.goal_info.goal_id.uuid = list(_uuid.UUID(uuid_text).bytes)
        cli = self.cancel_cli[arm]
        if not cli.service_is_ready():
            if self.on_cancel:
                self.on_cancel({"arm": arm, "kind": kind, "uuid": uuid_text, "ok": False, "error": "cancel service not available"})
            return
        self.cancels.append((cli.call_async(req), time.monotonic(), arm, kind, uuid_text))

    def cancel_uuid(self, arm, uuid_text):
        self._cancel(arm, uuid_text, "uuid")

    def cancel_all(self, arm):
        """Zero goal id (all goals) of THIS arm's action only."""
        self._cancel(arm, None, "all")

    def hardware_summary(self):
        from . import hwcheck as H
        comps = self.hwcomps.get("components") or []
        names = [j for s in self.tg.arms.values() for j in s.joint_names]
        ev = H.evaluate_hardware(comps, names, self.tg.expected_hardware) if comps else {"ok": False, "detail": self.hwcomps.get("error") or "not queried yet"}
        nn = list(self.graph.get("nodes") or [])                 # D4: the node list of the graph worker's last snapshot (no graph call on the loop)
        return {"components": [{"name": c["name"], "class_type": c["class_type"], "state": c["state"]} for c in comps], "ok": ev["ok"],
                "detail": ev["detail"], "node_count": len(nn), "nodes": sorted(nn)}

    def arm_summary(self):
        now = time.monotonic()
        out = {}
        for a, spec in self.tg.arms.items():
            ages = [now - self.jsets.rx[j] for j in spec.joint_names if j in self.jsets.rx]
            have = len(ages) == len(spec.joint_names)
            out[a] = {"action_available": bool(self.cancel_cli[a].service_is_ready()),
                      "joints": [self.jsets.pos[j] for j in spec.joint_names] if have else None, "joint_age_s": max(ages) if have else None,
                      "trajectory_topic": spec.trajectory_topic, "trajectory_publishers": self.graph.get("traj_pubs", {}).get(a)}
        return out

    def shutdown(self):
        try:
            self.node.destroy_node()
            self.rclpy.shutdown()
        except Exception:                                        # noqa: BLE001
            pass


# ------------------------------------------------------------------------------------------------ main
def main(argv=None, tg=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--targets-config", default=str(T.DEFAULT_CONFIG))
    a = ap.parse_args(argv)
    out = LineWriter(sys.stdout)
    try:
        tg = tg or T.get_target(T.load_targets(a.targets_config), a.target)
        probs = T.motion_problems(tg)
        if tg.is_mock:
            probs.append("the guard is for real targets only")
    except (T.TargetError, OSError) as e:
        out.emit_obj({"event": "refused", "reason": str(e)})
        out.close()
        return 2
    if probs:
        out.emit_obj({"event": "refused", "target": tg.name, "reason": "; ".join(probs)})
        out.close()
        return 2
    try:
        locks = lock_arms(tg.physical_arms().values())
        sock = bind_socket(socket_path(tg.name))
    except (RuntimeError, OSError) as e:
        out.emit_obj({"event": "refused", "target": tg.name, "reason": str(e)})
        out.close()
        return 2
    stop = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda *_: stop.set())
    prov = RosEvidence(tg)
    core = GuardCore(tg, prov, out, sock)
    core.state_dir = runtime_dir()
    restored = core.restore_from_dir()                     # F11: a durable not-free record of a physical arm (also an unreadable one) -> SETTLING, not free

    def reader():
        try:
            for obj in stdin_messages(sys.stdin):
                core.cmds.put(obj)                               # bounded queue: a flood blocks only this reader thread
        except Exception:                                        # noqa: BLE001 - a closed / garbled stdin is an EOF
            pass
        core.cmds.put({"cmd": "eof"})
    threading.Thread(target=reader, daemon=True, name="stdin").start()
    out.emit_obj({"event": "started", "target": tg.name, "domain": tg.ros_domain_id, "pid": os.getpid(), "guard": True,
                  "socket": str(socket_path(tg.name)), "restored_lease": restored})
    while True:
        try:
            core.run(stop)
            break
        except BaseException as e:                               # noqa: BLE001 - F5: while the lease is not free nothing ends the guard
            core.core_error("run", e)
            if core.machine.state == "free" and core.shutdown_deadline is not None:
                break
            time.sleep(0.05)
    # Reached only when the lease is free (core.exited is set only then).  If the process is killed instead (SIGKILL, power loss) the
    # kernel drops its flocks and socket with it: the DURABLE state file is what a restarted guard restores (F11).
    out.emit_obj({"event": "exit", "reason": core.shutdown_reason or "stopped", "state": core.machine.state,
                  "unresolved": core.machine.unresolved})
    out.flush(2.0)
    time.sleep(0.2)                                              # let the LatestWriter remove the state file of a free lease
    try:
        sock.close()
        os.unlink(socket_path(tg.name))
    except OSError:
        pass
    prov.shutdown()
    for fh in locks:
        fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
