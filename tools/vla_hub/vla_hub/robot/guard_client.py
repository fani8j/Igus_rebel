"""Job side of the motion lease (the counterpart of guard.py's socket server).

    c = LeaseClient(socket_path, secret, pid, node_name);  c.connect()                   (pre_goal, may block a little)
    gen = c.acquire(arm, goal_uuid, label)         raises LeaseDenied(reason): nothing may be sent
    c.tick(phase, el_s) -> None | reason           from the engine's tick hook: NEVER blocks (non-blocking socket, send buffer), sends a
                                                   heartbeat at most every HB_PERIOD_S; a reason cancels the goal
    c.release(gen, outcome)                        short bounded wait; failing to deliver it is harmless (the guard sees the close)

The secret comes from the environment of the job (never argv) and is not logged.
"""
from __future__ import annotations

import json
import socket
import time

from .guard import socket_path as guard_socket  # noqa: F401  (same path rule as the guard)

JOB_NODE = "/replay_episode"                    # the node name replay_episode.Runner creates (the manager announces it to the guard)
HB_PERIOD_S = 0.1
OK_TIMEOUT_S = 0.5               # no `ok` for longer than this while a goal is active -> the tick hook returns a cancel reason
FIRST_OK_TIMEOUT_S = 1.0
SEND_BUFFER_MAX = 8192


class LeaseError(Exception):
    pass


class LeaseDenied(LeaseError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class LeaseClient:
    def __init__(self, path, secret: str, pid: int, node_name: str, clock=time.monotonic):
        self.path, self._secret, self.pid, self.node_name, self.clock = str(path), secret, pid, node_name, clock
        self.sock = None
        self.rbuf = b""
        self.out = bytearray()
        self.gen = None
        self.last_ok = None
        self.t_acquire = None
        self.last_hb = -1e9
        self.seq = 0
        self.revoked = None
        self.dead = None
        self.n_ok = 0

    # ------------------------------------------------------------------ blocking part (setup / acquire / release only)
    def _send_blocking(self, obj, timeout: float):
        data = (json.dumps(obj, separators=(",", ":")) + "\n").encode()
        self.sock.settimeout(timeout)
        try:
            self.sock.sendall(data)
        except OSError as e:
            self.dead = f"cannot write to the guard: {e}"
            raise LeaseError(self.dead) from None
        finally:
            self.sock.settimeout(0.0)

    def _next(self, want, timeout: float):
        """The next message whose `t` is in `want` (others - `ok`, `revoked` - are processed on the way)."""
        end = self.clock() + timeout
        self.sock.settimeout(0.05)
        try:
            while True:
                for m in self._lines():
                    if m.get("t") in want:
                        return m
                if self.clock() > end:
                    raise LeaseError(f"no answer from the guard within {timeout:g} s")
                try:
                    data = self.sock.recv(65536)
                except socket.timeout:
                    continue
                except OSError as e:
                    self.dead = f"guard connection lost: {e}"
                    raise LeaseError(self.dead) from None
                if not data:
                    self.dead = "the guard closed the connection"
                    raise LeaseError(self.dead)
                self.rbuf += data
        finally:
            self.sock.settimeout(0.0)

    def _lines(self):
        while b"\n" in self.rbuf:
            line, self.rbuf = self.rbuf.split(b"\n", 1)
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if isinstance(m, dict):
                if m.get("t") == "ok" and m.get("gen") == self.gen:
                    self.last_ok, self.n_ok = self.clock(), self.n_ok + 1
                elif m.get("t") == "revoked" and (self.gen is None or m.get("gen") == self.gen):
                    self.revoked = str(m.get("reason") or "revoked by the guard")
                yield m

    def connect(self, timeout: float = 2.0):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect(self.path)
        except OSError as e:
            s.close()
            raise LeaseError(f"cannot connect to the guard at {self.path}: {e}") from None
        self.sock = s
        self._send_blocking({"t": "hello", "secret": self._secret, "job_pid": self.pid, "node_name": self.node_name}, timeout)
        m = self._next(("welcome", "denied"), timeout)
        if m["t"] != "welcome":
            raise LeaseError(f"the guard refused the hello: {m.get('reason')}")

    def acquire(self, arm: str, goal_uuid: str, label: str, timeout: float = 1.0) -> int:
        if self.sock is None:
            raise LeaseDenied("not connected to the guard")
        try:
            self._send_blocking({"t": "acquire", "arm": arm, "goal_uuid": goal_uuid, "label": label}, timeout)
            m = self._next(("granted", "denied"), timeout)
        except LeaseError as e:
            raise LeaseDenied(str(e)) from None
        if m["t"] != "granted":
            raise LeaseDenied(str(m.get("reason") or "denied"))
        self.gen = m["gen"]
        self.t_acquire = self.last_ok = self.clock()
        self.revoked = None
        self.seq = 0
        return self.gen

    def release(self, gen, outcome: dict, timeout: float = 0.5):
        if self.sock is None or self.dead:
            return False
        try:
            self._send_blocking({"t": "release", "gen": gen, "outcome": outcome}, timeout)
            self._next(("released",), timeout)
            return True
        except LeaseError:
            return False

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    # ------------------------------------------------------------------ the non-blocking part
    def tick(self, phase: str, el_s: float):
        """-> None, or the reason the goal must be cancelled.  Never blocks; never raises."""
        if self.sock is None:
            return "the guard connection is not open"
        now = self.clock()
        try:
            if now - self.last_hb >= HB_PERIOD_S and self.gen is not None:
                self.last_hb = now
                self.seq += 1
                self.out += (json.dumps({"t": "hb", "gen": self.gen, "seq": self.seq, "phase": phase, "el_s": round(float(el_s), 3)},
                                        separators=(",", ":")) + "\n").encode()
            if self.out:
                try:
                    n = self.sock.send(bytes(self.out))
                    del self.out[:n]
                except (BlockingIOError, InterruptedError):
                    pass
                if len(self.out) > SEND_BUFFER_MAX:
                    self.dead = "the guard does not read heartbeats (send buffer full)"
            try:
                data = self.sock.recv(65536)
                if not data:
                    self.dead = "the guard closed the connection"
                else:
                    self.rbuf += data
            except (BlockingIOError, InterruptedError):
                pass
            for _ in self._lines():
                pass
        except OSError as e:
            self.dead = f"guard connection lost: {e}"
        if self.dead:
            return self.dead
        if self.revoked:
            return f"the guard revoked the lease: {self.revoked}"
        limit = OK_TIMEOUT_S if self.n_ok else FIRST_OK_TIMEOUT_S
        if self.last_ok is not None and now - self.last_ok > limit:
            return f"no answer from the guard for {now - self.last_ok:.2f} s (limit {limit:g} s)"
        return None
