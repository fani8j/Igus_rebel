"""One child process in its own session; only that recorded process group is ever signalled (never by name/pattern).

Pattern copied from src/dual_cut_ui/dual_cut_ui/jobs.py (ProcessRunner).  ``pgid == child pid`` because the child is the
session/group leader (``start_new_session=True``).

PGID reuse (G9).  A process group id can be reused by the kernel only after the group is empty AND its leader has been REAPED.  So the
leader (our direct child) is deliberately NOT reaped while group cleanup may still be needed: its exit is observed with
``os.waitid(P_PID, pid, WEXITED | WNOWAIT)`` (which leaves the zombie in place, never ``Popen.poll()/wait()``, which reap), and the
zombie keeps the PGID reserved.  ``signal_group`` signals only while we still hold the unreaped leader.  The leader is reaped
exactly once, by ``reap()``, when the group has no live (non-zombie) member left (checked in ``anything_alive`` / ``shutdown``); from
then on the PGID is forgotten and is never signalled again: descendants that somehow still exist after that are reported as left, never
chased.

Reaping is SYNCHRONIZED with signalling (G9): ``_sig_lock`` is held across "the leader is still unreaped -> killpg" in ``signal_group`` and
across the reaping in ``reap()``; so no thread can reap the leader (and let the kernel reuse the PGID) between another thread's check and
its ``killpg``.

Writes to the child's stdin never block the caller (D3): ``send`` puts the line on a bounded queue of a writer thread (LineWriter); it
returns False when the child is gone or too many commands are already waiting (the child does not read), so a stuck pipe can neither hold a
caller's lock nor fill memory.
"""
from __future__ import annotations

import collections
import os
import signal
import subprocess
import threading
import time

from .linewriter import LineWriter

SEND_MAX_PENDING = 32           # D3: commands that may wait for a child that does not read its stdin; beyond that send() returns False


class GroupProcess:
    def __init__(self, argv, env: dict, cwd=None, log_path=None, on_line=None, tail_lines: int = 300, stdin: bool = False):
        self.argv, self.env, self.cwd = list(argv), dict(env), cwd
        self.log_path, self.on_line, self.want_stdin = log_path, on_line, stdin
        self.tail = collections.deque(maxlen=tail_lines)
        self.proc = None
        self.pgid = None
        self.started_at = None
        self._lock = threading.Lock()
        self._sig_lock = threading.RLock()                              # G9: reaping and signalling exclude each other
        self._writer = None                                             # D3: stdin writer thread (LineWriter)
        self._stdin_closed = False
        self._reader = None
        self._log = None
        self._exited = threading.Event()
        self._reaped = False
        self._rc = None

    # ------------------------------------------------------------------ start / observe
    def open_log(self) -> None:
        """Open the log file now (disk access) so that start() can be called under a caller's lock without touching the disk."""
        if self.log_path and self._log is None:
            self._log = open(self.log_path, "a", buffering=1)

    def close_log(self) -> None:
        if self._log is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None

    def start(self) -> int:
        self.open_log()
        self.proc = subprocess.Popen(self.argv, env=self.env, cwd=self.cwd, text=True, errors="replace", bufsize=1,
                                     stdin=subprocess.PIPE if self.want_stdin else subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
        self.pgid = self.proc.pid
        if self.want_stdin and self.proc.stdin is not None:
            self._writer = LineWriter(self.proc.stdin, maxsize=SEND_MAX_PENDING, keep=SEND_MAX_PENDING)
        self.started_at = time.monotonic()
        self._reader = threading.Thread(target=self._pump, name=f"proc-{self.proc.pid}", daemon=True)
        self._reader.start()
        return self.proc.pid

    def _pump(self):
        try:
            for line in self.proc.stdout:
                line = line.rstrip("\n")
                self.tail.append(line)
                if self._log:
                    try:
                        self._log.write(line + "\n")
                    except (OSError, ValueError):
                        pass
                if self.on_line:
                    try:
                        self.on_line(line)
                    except Exception:                                   # noqa: BLE001 - a callback bug must not stop the pump
                        pass
        except (ValueError, OSError):
            pass
        finally:
            self._observe_exit(block=True)                              # observe the leader's exit WITHOUT reaping it (WNOWAIT)
            self._exited.set()
            if self.on_line:
                try:
                    self.on_line(None)                                  # None = the stream ended (process exited)
                except Exception:                                       # noqa: BLE001
                    pass

    def _observe_exit(self, block: bool = False):
        """True once the leader has exited (zombie or reaped), without reaping it."""
        if self.proc is None:
            return False
        if self._reaped or self._rc is not None:
            return True
        try:
            info = os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOWAIT | (0 if block else os.WNOHANG))
        except ChildProcessError:                                       # already reaped by someone else
            self._reaped = True
            return True
        if info is None or info.si_pid == 0:
            return False
        self._rc = info.si_status if info.si_code == os.CLD_EXITED else -info.si_status
        return True

    @property
    def pid(self):
        return None if self.proc is None else self.proc.pid

    @property
    def returncode(self):
        if self.proc is None:
            return None
        if self._observe_exit():
            return self._rc if self._rc is not None else self.proc.returncode
        return None

    def alive(self) -> bool:
        return self.proc is not None and not self._observe_exit()

    def _live_members(self) -> list:
        """Pids of non-zombie processes whose process group is ours (/proc scan; the zombie leader itself does not count)."""
        pgid, out = self.pgid, []
        if pgid is None:
            return out
        try:
            names = os.listdir("/proc")
        except OSError:
            return out
        for n in names:
            if not n.isdigit():
                continue
            try:
                with open(f"/proc/{n}/stat", "rb") as f:
                    rest = f.read().rsplit(b")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if rest[0] != b"Z" and int(rest[2]) == pgid:
                out.append(int(n))
        return out

    def group_alive(self) -> bool:
        """A live member exists (only meaningful while the unreaped leader still reserves the PGID)."""
        if self.pgid is None or self._reaped:
            return False
        return bool(self._live_members()) or (self.proc is not None and not self._observe_exit())

    def anything_alive(self) -> bool:
        if self.alive():
            return True
        if self.group_alive():
            return True
        self.reap()                                                     # leader gone and the group empty: reap it now, forget the PGID
        return False

    def reap(self):
        """Reap the (exited) leader exactly once and forget the PGID: it is never signalled again."""
        with self._sig_lock:                                            # G9: never between another thread's "unreaped" check and its killpg
            if self.proc is not None and not self._reaped and self._observe_exit():
                try:
                    self.proc.wait(timeout=1.0)
                except Exception:                                       # noqa: BLE001
                    pass
                self._reaped = True
            if self._reaped:
                self.pgid = None

    def wait_exited(self, timeout: float) -> bool:
        return self._exited.wait(timeout)

    # ------------------------------------------------------------------ talk / signal
    def send(self, obj) -> bool:
        """One JSON line to the child's stdin, NEVER blocking the caller (D3): queued for the writer thread.  False if it can not be
        sent (child gone, no stdin, the pipe is broken, or the child has not consumed the last SEND_MAX_PENDING commands)."""
        w = self._writer
        if w is None or self.proc is None or w.broken or self._stdin_closed or not self.alive():
            return False
        if w.pending() >= SEND_MAX_PENDING:
            return False
        return w.emit_obj(obj)

    def close_stdin(self) -> None:
        """Close the child's stdin WITHOUT ever blocking the caller (round 5, 1.5): the writer is told to stop and the final
        ``stdin.close()`` (which can block behind a writer stuck in a full pipe) runs in a daemon thread nobody waits for."""
        self._stdin_closed = True
        w, proc = self._writer, self.proc
        if w is None and (proc is None or proc.stdin is None):
            return

        def _close():
            try:
                if w is not None:
                    w.close(0.2)                                        # bounded: a stuck pipe is not waited for
            except Exception:                                           # noqa: BLE001
                pass
            try:
                with self._lock:
                    if proc is not None and proc.stdin is not None and not proc.stdin.closed:
                        proc.stdin.close()
            except (OSError, ValueError):
                pass

        threading.Thread(target=_close, name="close-stdin", daemon=True).start()

    def signal_group(self, sig: int) -> bool:
        """Signal OUR recorded group, only while we still hold the unreaped leader (it reserves the PGID).  False if there is nothing
        (left) to signal; once the leader was reaped the id is forgotten and never signalled.  The check and the killpg are one step
        under ``_sig_lock`` (G9)."""
        with self._sig_lock:
            pgid = self.pgid
            if pgid is None or self._reaped:
                return False
            if not self.alive() and not self._live_members():
                self.reap()
                return False
            try:
                os.killpg(pgid, sig)
                return True
            except (ProcessLookupError, PermissionError):
                self.reap()
                return False

    def shutdown(self, int_grace: float = 5.0, term_grace: float = 3.0) -> bool:
        """SIGINT the group, SIGTERM after int_grace, SIGKILL after term_grace more.  Blocking, bounded.  True if nothing
        of the group is left."""
        if self.pgid is None:
            return True
        self.signal_group(signal.SIGINT)
        for sig, grace in ((None, int_grace), (signal.SIGTERM, term_grace), (signal.SIGKILL, 2.0)):
            if sig is not None:
                self.signal_group(sig)
            end = time.monotonic() + grace
            while time.monotonic() < end and self.anything_alive():
                time.sleep(0.05)
            if not self.anything_alive():
                break
        gone = not self.anything_alive()
        if gone:
            with self._sig_lock:
                self.pgid = None
        self.close_stdin()
        if self._log:
            try:
                self._log.close()
            except OSError:
                pass
        return gone
