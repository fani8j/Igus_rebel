"""A JSON-lines writer that can never block its caller.

``emit`` puts the line on a bounded queue and returns at once; a writer thread does the (possibly blocking) write.  When the queue is
full only DROPPABLE lines (progress / status) are dropped; important lines (plan, await, result, events) go to a second, larger
buffer and are never dropped before it holds ``keep`` lines (then the oldest is dropped and counted, which is only reachable when the
reader has been stuck for thousands of lines).  Used by the replay job (stdout to the manager) and by the guard.
"""
from __future__ import annotations

import collections
import json
import threading


class LineWriter:
    """Ordered, non-blocking JSON-lines writer.  ONE queue keeps the order of every line it keeps (G4): a line is never overtaken by an
    older one.  When too many DROPPABLE lines are queued the NEW droppable line is dropped (counted); important lines are always
    kept (a larger cap; beyond it the oldest droppable, else the oldest line, is dropped and counted)."""

    def __init__(self, fh, maxsize: int = 64, keep: int = 4000):
        self.fh = fh
        self.maxsize, self.keep = maxsize, keep
        self._q = collections.deque()                  # (line, droppable)
        self._ndrop = 0                                # droppable lines currently queued
        self._cv = threading.Condition()
        self.broken = False
        self.dropped = 0
        self.dropped_important = 0
        self._closing = False
        self._busy = False
        self._thread = threading.Thread(target=self._run, name="line-writer", daemon=True)
        self._thread.start()

    def emit_line(self, line: str, droppable: bool = False) -> bool:
        with self._cv:
            if self.broken:
                return False
            if droppable:
                if self._ndrop >= self.maxsize:
                    self.dropped += 1
                    return False
                self._ndrop += 1
            elif len(self._q) >= self.keep:
                for i, (l, d) in enumerate(self._q):          # make room: the oldest droppable line, else the oldest line
                    if d:
                        del self._q[i]
                        self._ndrop -= 1
                        self.dropped += 1
                        break
                else:
                    self._q.popleft()
                    self.dropped_important += 1
            self._q.append((line, droppable))
            self._cv.notify()
        return True

    def pending(self) -> int:
        """Lines waiting or being written."""
        with self._cv:
            return len(self._q) + (1 if self._busy else 0)

    def emit_obj(self, obj: dict, droppable: bool = False) -> bool:
        return self.emit_line(json.dumps(obj, separators=(",", ":")), droppable)

    def _run(self):
        while True:
            with self._cv:
                while not (self._q or self._closing):
                    self._cv.wait()
                if not self._q:
                    return
                line, d = self._q.popleft()
                if d:
                    self._ndrop -= 1
                self._busy = True
            try:
                self.fh.write(line + "\n")
                self.fh.flush()
            except (BrokenPipeError, OSError, ValueError):
                with self._cv:
                    self.broken = True
                    self._q.clear()
                    self._ndrop = 0
                    self._busy = False
                return
            with self._cv:
                self._busy = False
                self._cv.notify_all()

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait (bounded) until everything queued was written."""
        import time
        end = time.monotonic() + timeout
        with self._cv:
            while (self._q or self._busy) and not self.broken:
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._cv.wait(left)
        return True

    def close(self, timeout: float = 2.0):
        self.flush(timeout)
        with self._cv:
            self._closing = True
            self._cv.notify_all()


class AsyncFile:
    """A file-like object whose write() never blocks (G5): lines go to a bounded queue and a thread writes them.  ``droppable=True``
    (joint samples): a write is dropped (counted) when the queue is full; important lines (the log) are never dropped and never block
    (a large cap, then the oldest is dropped and counted).  The file is opened and written only in the thread."""

    def __init__(self, path_or_fh, mode="a", maxsize: int = 2000, droppable: bool = False, keep: int = 200000):
        self._target, self._mode = path_or_fh, mode
        self.maxsize, self.keep, self.droppable = maxsize, keep, droppable
        self._q = collections.deque()
        self._cv = threading.Condition()
        self.dropped = 0
        self.closed = False
        self._busy = False
        self._fh = None
        self._thread = threading.Thread(target=self._run, name="async-file", daemon=True)
        self._thread.start()

    def write(self, s: str):
        with self._cv:
            if self.closed:
                return len(s)
            limit = self.maxsize if self.droppable else self.keep
            if len(self._q) >= limit:
                self.dropped += 1
                if self.droppable:
                    return len(s)
                self._q.popleft()
            self._q.append(s)
            self._cv.notify()
        return len(s)

    def flush(self, timeout: float = 0.0):
        if timeout > 0:
            import time
            end = time.monotonic() + timeout
            with self._cv:
                while (self._q or self._busy) and time.monotonic() < end:
                    self._cv.wait(max(0.0, end - time.monotonic()))

    def isatty(self):
        return False

    def _run(self):
        try:
            self._fh = open(self._target, self._mode, newline="") if isinstance(self._target, (str, bytes)) or hasattr(self._target, "__fspath__") \
                else self._target
        except OSError:
            self._fh = None
        while True:
            with self._cv:
                while not (self._q or self.closed):
                    self._cv.wait()
                if not self._q:
                    break
                s = self._q.popleft()
                self._busy = True
            try:
                if self._fh is not None:
                    self._fh.write(s)
                    self._fh.flush()
            except (OSError, ValueError):
                self._fh = None
            with self._cv:
                self._busy = False
                self._cv.notify_all()
        try:
            if self._fh is not None:
                self._fh.close()
        except OSError:
            pass

    def close(self, timeout: float = 2.0):
        self.flush(timeout)
        with self._cv:
            self.closed = True
            self._cv.notify_all()
