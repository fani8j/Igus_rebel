"""Child processes of the hub: ``ProcessRunner`` (copied from src/dual_cut_ui), a small job registry (one job per kind) and
``ManagedProcess`` (one long-lived child, used for the Rerun viewer).

Safety rules, all enforced here:
  * every child runs in its OWN session; only that process group is ever signalled (never by name or pattern);
  * every child gets ``ROS_DOMAIN_ID=143`` and ``ROS_LOCALHOST_ONLY=1`` (overriding the inherited values), although
    nothing started here talks ROS;
  * the registry runs at most one job per kind.
"""
import collections
import os
import signal
import subprocess
import threading
import time
from typing import Callable, Deque, Dict, List, Optional, Tuple

TAIL_LINES = 80
KILL_GRACE_S = 3.0
READER_JOIN_S = 1.0
CHILD_ENV = {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1"}       # always applied last, cannot be overridden


class ProcessRunner:
    """Runs ``cmd`` in its own session (so the whole process group can be signalled), merges stderr into stdout, keeps the
    last lines.  ``run()`` blocks the calling (worker) thread; ``terminate()`` may be called from any thread at any time.

    The group is what is signalled, never just the child: SIGTERM to the whole group, then SIGKILL to the whole group after
    the grace, even if the direct child already exited.  The stdout reader runs on its own thread and ``run()`` waits for it
    only for a bounded time, so a descendant that keeps the pipe open cannot hang the job."""

    def __init__(self, cmd: List[str], cwd: Optional[str] = None, tail_lines: int = TAIL_LINES,
                 kill_grace_s: float = KILL_GRACE_S, reader_join_s: float = READER_JOIN_S,
                 env_overrides: Optional[dict] = None):
        self.cmd, self.cwd, self.kill_grace_s, self.reader_join_s = list(cmd), cwd, kill_grace_s, reader_join_s
        self.env_overrides = dict(env_overrides or {})
        self.tail: Deque[str] = collections.deque(maxlen=tail_lines)
        self.returncode: Optional[int] = None
        self.terminated = False
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._pgid: Optional[int] = None
        self.started = threading.Event()          # set once the child exists (or could not be started)

    @property
    def pid(self) -> Optional[int]:
        p = self._proc
        return None if p is None else p.pid

    @property
    def pgid(self) -> Optional[int]:
        return self._pgid

    def run(self, on_line: Optional[Callable[[str], None]] = None) -> int:
        with self._lock:
            if self.terminated:
                self.returncode = -signal.SIGTERM
                self.started.set()
                return self.returncode
            try:
                env = dict(os.environ, PYTHONUNBUFFERED="1")
                env.update(self.env_overrides)
                env.update(CHILD_ENV)
                self._proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                              errors="replace", cwd=self.cwd, env=env, start_new_session=True)
            except OSError as e:
                line = f"cannot start {self.cmd[0]}: {e}"
                self.tail.append(line)
                if on_line:
                    on_line(line)
                self.returncode = 127
                self.started.set()
                return self.returncode
            proc = self._proc
            self._pgid = proc.pid                # start_new_session: the child is the leader of its own group
            self.started.set()

        def pump():
            try:
                for line in proc.stdout:
                    line = line.rstrip("\n")
                    self.tail.append(line)
                    if on_line:
                        on_line(line)
            except (ValueError, OSError):
                pass
        reader = threading.Thread(target=pump, name="runner-reader", daemon=True)
        reader.start()
        self.returncode = proc.wait()
        reader.join(self.reader_join_s)
        if reader.is_alive():
            self._signal_group(signal.SIGKILL)     # a descendant still holds the pipe: it belongs to this job, so it goes
            reader.join(self.reader_join_s)
        return self.returncode

    def _signal_group(self, sig: int) -> bool:
        pgid = self._pgid
        if pgid is None:
            return False
        try:
            os.killpg(pgid, sig)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def alive(self) -> bool:
        p = self._proc
        return p is not None and p.poll() is None

    def group_alive(self) -> bool:
        pgid = self._pgid
        if pgid is None:
            return False
        try:
            os.killpg(pgid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def kill_now(self) -> None:
        self._signal_group(signal.SIGKILL)

    def terminate(self, grace_s: Optional[float] = None) -> None:
        """SIGTERM the group now; SIGKILL the group after the grace (helper thread, so this call never blocks)."""
        grace = self.kill_grace_s if grace_s is None else grace_s
        with self._lock:
            self.terminated = True
            started = self._pgid is not None
        if not started:
            return                                # run() has not started the process; it will see ``terminated``
        self._signal_group(signal.SIGTERM)

        def follow_up():
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline and self.group_alive():
                time.sleep(0.05)
            self._signal_group(signal.SIGKILL)
        threading.Thread(target=follow_up, name="runner-kill", daemon=True).start()

    def wait_gone(self, timeout_s: float) -> bool:
        proc = self._proc
        if proc is None:
            return True
        try:
            proc.wait(timeout_s)
            return True
        except subprocess.TimeoutExpired:
            return False

    def tail_lines(self) -> List[str]:
        for _ in range(3):
            try:
                return list(self.tail)
            except RuntimeError:                  # deque mutated during iteration
                continue
        return []


# ------------------------------------------------------------------------------------------------------ job registry
FAMILY_KEEP_FINISHED = 8


class JobBusy(RuntimeError):
    """A job of this kind is already running."""


class Job:
    def __init__(self, kind: str, label: str, params: dict, runner: ProcessRunner, clock: Callable[[], float]):
        self.kind, self.label, self.params, self.runner = kind, label, dict(params), runner
        self.state = "running"
        self.started = clock()
        self.ended: Optional[float] = None
        self.returncode: Optional[int] = None
        self.message = ""
        self.thread: Optional[threading.Thread] = None

    def to_dict(self, tail: int = 40) -> dict:
        end = self.ended if self.ended is not None else None
        return {"kind": self.kind, "label": self.label, "params": self.params, "state": self.state,
                "started_epoch": self.started, "ended_epoch": end,
                "duration_s": None if end is None else round(end - self.started, 2),
                "returncode": self.returncode, "message": self.message, "pid": self.runner.pid,
                "tail": self.runner.tail_lines()[-tail:]}


# on_finish(job, returncode) -> None | (ok: bool, message: str); runs on the job thread after the process ended
FinishHook = Callable[["Job", int], Optional[Tuple[bool, str]]]


class JobRegistry:
    """One job per kind at a time; the latest job of each kind stays visible (state ``idle`` before the first).

    A kind in ``multi`` (``model_import``) is a family: its jobs are named ``<kind>:<key>`` (one per key, so several run at once).  For the
    family name itself ``running`` is "any of them runs", ``get`` is the latest one (a running one first) and ``cancel`` cancels it only when
    exactly one runs; ``snapshot`` lists every job of the family (or one idle entry)."""

    def __init__(self, kinds=("quality_report", "open_rerun", "model_import"), clock: Callable[[], float] = time.time,
                 kill_grace_s: float = KILL_GRACE_S, multi=("model_import",)):
        self.kinds = tuple(kinds)
        self.multi = tuple(m for m in multi if m in self.kinds)
        self.clock = clock
        self.kill_grace_s = kill_grace_s
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.Lock()
        self._closed = False

    def start(self, kind: str, cmd: List[str], *, cwd: Optional[str] = None, label: str = "", params: Optional[dict] = None,
              env: Optional[dict] = None, on_finish: Optional[FinishHook] = None) -> Job:
        if kind not in self.kinds and not self._family_of(kind):
            raise ValueError(f"unknown job kind {kind!r}")
        with self._lock:
            if self._closed:
                raise RuntimeError("job registry is shut down")
            cur = self._jobs.get(kind)
            if cur is not None and cur.state == "running":
                raise JobBusy(f"a {kind} job is already running")
            runner = ProcessRunner(cmd, cwd=cwd, env_overrides=env, kill_grace_s=self.kill_grace_s)
            job = Job(kind, label or kind, params or {}, runner, self.clock)
            self._jobs[kind] = job
            fam = self._family_of(kind)
            if fam:                                   # the finished jobs of a family: only the latest few stay visible
                old = sorted((j for k, j in self._jobs.items() if k.startswith(fam + ":") and j.state != "running"), key=lambda j: j.started)
                for j in old[:-FAMILY_KEEP_FINISHED]:
                    self._jobs.pop(j.kind, None)
            job.thread = threading.Thread(target=self._work, args=(job, on_finish), name=f"job-{kind}", daemon=True)
            job.thread.start()
        return job

    def _work(self, job: Job, on_finish: Optional[FinishHook]) -> None:
        try:
            rc = job.runner.run()
        except Exception as e:  # noqa: BLE001
            rc = 1
            job.runner.tail.append(f"runner error: {e}")
        state = "cancelled" if job.runner.terminated else ("done" if rc == 0 else "failed")
        msg = {"done": "finished", "failed": f"exited with code {rc}", "cancelled": "cancelled"}[state]
        if on_finish is not None:
            try:
                res = on_finish(job, rc)
                if res is not None:
                    ok, text = res
                    msg = text or msg
                    if state == "done" and not ok:
                        state = "failed"
            except Exception as e:  # noqa: BLE001
                if state == "done":
                    state = "failed"
                msg = f"finishing step failed: {e}"
        with self._lock:
            job.returncode, job.message, job.ended, job.state = rc, msg, self.clock(), state

    def _family_of(self, kind: str) -> Optional[str]:
        """The family name when ``kind`` is ``<family>:<key>`` of a multi kind, else None."""
        base, sep, key = str(kind).partition(":")
        return base if sep and key and base in self.multi else None

    def family(self, base: str) -> List[Job]:
        """Every job of the family ``base`` (the plain ``base`` job too), oldest first."""
        with self._lock:
            jobs = [j for k, j in self._jobs.items() if k == base or k.startswith(base + ":")]
        return sorted(jobs, key=lambda j: j.started)

    def get(self, kind: str) -> Optional[Job]:
        if kind in self.multi:
            jobs = self.family(kind)
            running = [j for j in jobs if j.state == "running"]
            return (running or jobs or [None])[-1]
        with self._lock:
            return self._jobs.get(kind)

    def running(self, kind: str) -> bool:
        if kind in self.multi:
            return any(j.state == "running" for j in self.family(kind))
        j = self.get(kind)
        return j is not None and j.state == "running"

    def running_jobs(self, base: str) -> List[Job]:
        return [j for j in self.family(base) if j.state == "running"]

    def cancel(self, kind: str) -> bool:
        """Signal the job's own process group; True if a running job was signalled.  A family name cancels its job only when exactly one runs."""
        if kind in self.multi:
            run = self.running_jobs(kind)
            j = run[0] if len(run) == 1 else None
        else:
            j = self.get(kind)
        if j is None or j.state != "running":
            return False
        j.runner.terminate()
        return True

    def snapshot(self) -> List[dict]:
        out = []
        for k in self.kinds:
            js = self.family(k) if k in self.multi else [self.get(k)]
            js = [j for j in js if j is not None]
            if not js:
                out.append({"kind": k, "state": "idle", "label": "", "params": {}, "tail": [],
                            "started_epoch": None, "ended_epoch": None, "duration_s": None,
                            "returncode": None, "message": "", "pid": None})
            out.extend(j.to_dict() for j in js)
        return out

    def any_running(self) -> bool:
        return any(self.running(k) for k in self.kinds)

    def shutdown(self, budget_s: float = 3.0) -> None:
        """Terminate every running job's group; kill what is left after the budget.  Leaves no child alive."""
        with self._lock:
            self._closed = True
            jobs = [j for j in self._jobs.values() if j.state == "running"]
        for j in jobs:
            j.runner.terminate(grace_s=max(0.2, budget_s / 2))
        deadline = time.monotonic() + budget_s
        for j in jobs:
            j.runner.wait_gone(max(0.0, deadline - time.monotonic()))
        for j in jobs:
            if j.runner.group_alive():
                j.runner.kill_now()               # whole group, also descendants of an already exited leader
        for j in jobs:
            if j.thread is not None:
                j.thread.join(max(0.1, deadline - time.monotonic()))


class ManagedProcess:
    """One long-lived child (the Rerun viewer): ``start`` runs a ``ProcessRunner`` on a daemon thread and returns once the
    child exists; ``stop`` terminates its group.  ``alive()`` is False after the child exited."""

    def __init__(self, name: str, kill_grace_s: float = KILL_GRACE_S):
        self.name, self.kill_grace_s = name, kill_grace_s
        self.runner: Optional[ProcessRunner] = None
        self.thread: Optional[threading.Thread] = None
        self.started_epoch: Optional[float] = None
        self._lock = threading.Lock()

    def alive(self) -> bool:
        r = self.runner
        return r is not None and r.alive()

    def start(self, cmd: List[str], env: Optional[dict] = None) -> ProcessRunner:
        with self._lock:
            if self.alive():
                raise RuntimeError(f"{self.name} is already running")
            r = ProcessRunner(cmd, env_overrides=env, kill_grace_s=self.kill_grace_s, tail_lines=40)
            t = threading.Thread(target=r.run, name=f"managed-{self.name}", daemon=True)
            t.start()
            r.started.wait(5.0)
            self.runner, self.thread, self.started_epoch = r, t, time.time()
            return r

    def stop(self, budget_s: float = 3.0) -> None:
        with self._lock:
            r, t = self.runner, self.thread
        if r is None:
            return
        r.terminate(grace_s=max(0.2, budget_s / 2))
        r.wait_gone(budget_s)
        if r.group_alive():
            r.kill_now()
        if t is not None:
            t.join(max(0.1, budget_s))
