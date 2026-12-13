"""After-cut inspection for the dual-cut UI: supervises ``tools/cut_inspection/capture.py`` as a subprocess (no ROS, no HTTP here).

capture.py does ALL motion and ALL gating (its own safety design, reviewed separately); this module only starts it with the
machine-readable ``--events`` stream, relays the operator's answers on its stdin (exactly the strings an operator would type) and
sends its latched stop (SIGINT to the process group).  Nothing here weakens or replaces a capture.py gate.

* The child runs in its OWN session (start_new_session): a UI crash or a launcher SIGKILL never kills it half-way through a
  move.  Its stdout/stderr go to a LOG FILE (never a pipe: a pipe closed by a dead UI would raise BrokenPipe inside its stop
  path), its stdin is a pipe (EOF = "stdin closed at a prompt" = a clean stop in capture.py).
* The UI answers a prompt only if it is the one currently pending (ids come from the event stream); anything else is refused.
* Nothing is ever SIGKILLed: a goal that is running on the arm is not stopped by killing the supervisor.
"""
import collections
import datetime
import importlib.util
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Deque, Dict, List, Optional, Tuple

LOG = logging.getLogger("dual_cut_ui")

DEFAULT_OUT = "/media/farhan/My Passport/igus_nvidia/cut_inspection"
BOX_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
VIEW_RE = re.compile(r"^(all|[a-z0-9_]+(,[a-z0-9_]+)*)$")
MAX_SCALE = 0.20                  # capture.py / cin_checks.MAX_SCALE: refused there too; the UI refuses it first
MIN_SCALE = 0.01
DISTANCE_RANGE = (0.15, 0.60)
STAGES = ("before", "after")
ANSWER_TEXT = {"move": "MOVE", "go": "", "skip": "s", "quit": "q", "ack": "ACK", "decline": "no"}
ANSWERS_BY_KIND = {"move_confirm_once": ("move", "decline"), "per_move": ("go", "skip", "quit"), "ack_unconfirmed": ("ack", "decline")}
MOTION_ANSWERS = ("move", "go")            # need the execution switch, a live idle-like coordinator and the hold-to-confirm
MIN_HOLD_MS = 1000                          # the page holds 1.5 s; a UI guard against accidental clicks, NOT a security boundary
EVENT_CAP = 4000
LOG_CAP = 3000
LOG_VIEW_LINES = 80
IMAGE_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
MAX_IMAGE_BYTES = 40 * 1024 * 1024


class ArgError(ValueError):
    """A bad request (HTTP 400)."""


class NotFound(LookupError):
    """HTTP 404."""


def find_inspection_dir(configured: str = "") -> str:
    """The tools/cut_inspection directory: the configured one, else next to this source tree, else the usual checkout."""
    if configured:
        return os.path.abspath(os.path.expanduser(configured))
    here = os.path.dirname(os.path.realpath(__file__))
    for cand in (os.path.join(here, "..", "..", "..", "tools", "cut_inspection"), os.path.expanduser("~/igus_rebel_ros2/tools/cut_inspection")):
        cand = os.path.abspath(cand)
        if os.path.isfile(os.path.join(cand, "capture.py")):
            return cand
    return os.path.abspath(os.path.join(here, "..", "..", "..", "tools", "cut_inspection"))


def load_truth(inspection_dir: str):
    """truth.py (pure Python, no ROS) loaded under its own module name; its validation functions are the single source of truth."""
    path = os.path.join(inspection_dir, "truth.py")
    spec = importlib.util.spec_from_file_location("cin_truth_module", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("cin_truth_module", mod)
    spec.loader.exec_module(mod)
    return mod


# ===================================================================================================== request parsing
def _finite(v, name, lo, hi) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not (lo <= v <= hi):
        raise ArgError(f"{name} must be a number between {lo:g} and {hi:g}")
    return float(v)


def _text(v, name, maxlen=300) -> str:
    if v is None:
        return ""
    if not isinstance(v, str) or len(v) > maxlen or any(c in v for c in "\r\n\x00"):
        raise ArgError(f"{name} must be a single-line text of at most {maxlen} characters")
    return v.strip()


def check_box_id(box_id) -> str:
    if not isinstance(box_id, str) or not BOX_ID_RE.match(box_id) or ".." in box_id:
        raise ArgError("box_id must be 1-64 characters: letters, digits, '_', '-', '.' (not starting with one of the last three)")
    return box_id


def parse_start_args(args: dict) -> dict:
    """Validated parameters of an inspection start.  Raises ArgError."""
    stage = args.get("stage")
    if stage not in STAGES:
        raise ArgError("stage must be 'before' or 'after'")
    box_id = check_box_id(args.get("box_id"))
    views = args.get("views", "all")
    if not isinstance(views, str) or not VIEW_RE.match(views.strip()):
        raise ArgError("views must be 'all' or a comma list of view names, e.g. left_face,right_face")
    arms = args.get("arms", ["left", "right"])
    if isinstance(arms, str):
        arms = [a for a in arms.split(",") if a]
    if not isinstance(arms, list) or not arms or any(a not in ("left", "right") for a in arms) or len(set(arms)) != len(arms):
        raise ArgError("arms must be left, right or both")
    scale = _finite(args.get("scale", 0.10), "scale", MIN_SCALE, MAX_SCALE)
    arms = [a for a in ("left", "right") if a in arms]
    parallel = args.get("parallel", False)
    if not isinstance(parallel, bool):
        raise ArgError("parallel must be true or false")
    approve_all = args.get("approve_all", False)
    if not isinstance(approve_all, bool):
        raise ArgError("approve_all must be true or false")
    if parallel:
        names = [n for n in views.strip().split(",") if n] if views.strip() != "all" else []
        if arms != ["left", "right"]:
            raise ArgError("both arms together needs both arms selected")
        if len(names) != 2 or sum(n.startswith("left_") for n in names) != 1 or sum(n.startswith("right_") for n in names) != 1:
            raise ArgError("both arms together needs exactly one left_* and one right_* view, e.g. left_face,right_face")
    if views.strip() != "all":
        # an arm without a selected view is not asked at all (capture.py would plan its home move too and can refuse that: "fewer than 2 points")
        names = views.strip().split(",")
        arms = [a for a in arms if any(n.startswith(a + "_") for n in names)]
        if not arms:
            raise ArgError("none of the selected views belongs to the selected arms (views are named left_... / right_...)")
    out = {"stage": stage, "box_id": box_id, "views": views.strip(), "arms": arms, "scale": scale,
           "execute": args.get("execute", True), "parallel": parallel,
           "approve_all": approve_all}
    if not isinstance(out["execute"], bool):
        raise ArgError("execute must be true or false")
    if args.get("distance") not in (None, ""):
        out["distance"] = _finite(args.get("distance"), "distance", *DISTANCE_RANGE)
    out["run_id"] = _text(args.get("run_id"), "run_id")
    out["recording_dir"] = _text(args.get("recording_dir"), "recording_dir")
    for k in ("overwrite", "assume_cut_done", "allow_no_before"):
        if not isinstance(args.get(k, False), bool):
            raise ArgError(f"{k} must be true or false")
        out[k] = bool(args.get(k, False))
    return out


def check_recording_dir(path: str, roots: List[str]) -> str:
    """recording_dir is only recorded in session.json, but it must be a plain absolute path below one of ``roots`` (no '..', no symlink out)."""
    if not path:
        return ""
    if not os.path.isabs(path) or ".." in path.split("/") or "//" in path:
        raise ArgError("recording_dir must be a normalized absolute path (no '..')")
    real = os.path.realpath(path)
    for r in roots:
        rr = os.path.realpath(r)
        if real == rr or real.startswith(rr + os.sep):
            return path
    raise ArgError("recording_dir must lie below the home directory, the dataset root or /media")


def build_command(p: dict, python: str, script: str, snapshot: str, out_root: str, events_path: str, real: bool,
                  allow_unmounted: bool, camera_domain: Optional[int], camera_localhost: Optional[int]) -> List[str]:
    """argv of capture.py.  Free-text values use the --opt=value form so that none can ever be read as an option."""
    cmd = [python, script, "--stage", p["stage"], "--box-id", p["box_id"], "--snapshot=" + snapshot, "--out=" + out_root,
           "--events=" + events_path, "--no-truth-prompt", f"--scale={p['scale']:.4f}", "--views=" + p["views"], "--arms=" + ",".join(p["arms"])]
    if p.get("distance") is not None:
        cmd.append(f"--distance={p['distance']:.4f}")
    if p.get("parallel"):
        cmd.append("--parallel")
    if p["execute"]:
        if p.get("approve_all"):
            cmd += ["--execute", "--approve-all"]        # operator 2026-11-16: the one typed MOVE approves every move of the run
        else:
            cmd += ["--execute", "--confirm-each"]       # every move is confirmed by the operator, also on mock
    if real:
        cmd.append("--real")
    if allow_unmounted:
        cmd.append("--allow-unmounted")
    if camera_domain is not None:
        cmd += ["--camera-domain", str(camera_domain)]
    if camera_localhost is not None:
        cmd += ["--camera-localhost-only", str(camera_localhost)]
    if p["stage"] == "after":
        if p["run_id"]:
            cmd.append("--run-id=" + p["run_id"])
        if p["recording_dir"]:
            cmd.append("--recording-dir=" + p["recording_dir"])
        if p.get("allow_no_before"):
            cmd.append("--allow-no-before")      # capture.py otherwise refuses an 'after' stage without captured 'before' views
    return cmd


# ===================================================================================================== the supervised job
class InspectionJob:
    def __init__(self, job_id: str, params: dict, cmd: List[str], cwd: str, env: dict, job_dir: str, session_dir: str,
                 real: bool, wall: Callable[[], float] = time.time):
        self.id, self.params, self.cmd, self.cwd, self.env = job_id, params, cmd, cwd, env
        self.stage, self.box_id, self.execute, self.real = params["stage"], params["box_id"], params["execute"], real
        self.job_dir, self.session_dir = job_dir, session_dir
        self.events_path = os.path.join(job_dir, "events.jsonl")
        self.log_path = os.path.join(job_dir, "capture.log")
        self.wall = wall
        self.lock = threading.RLock()
        self.state = "starting"                         # starting | running | ended
        self.outcome = ""                               # completed | planned | stopped | stop_unconfirmed | refused | failed (once ended)
        self.exit_code: Optional[int] = None
        self.started_at = wall()
        self.ended_at: Optional[float] = None
        self.stop_requested_at: Optional[float] = None
        self.stop_unconfirmed = False
        self.unconfirmed_detail = ""
        self.pending: Optional[dict] = None
        self.move: Optional[dict] = None                # {"arm","label","phase": gates|moving|finished|cancelled|failed|skipped}
        self.captures: List[dict] = []
        self.plan_views: Dict[str, dict] = {}
        self.plan_done: Optional[dict] = None
        self.refusal = ""
        self.final_seen = False
        self.events: Deque[dict] = collections.deque(maxlen=EVENT_CAP)
        self.log: Deque[str] = collections.deque(maxlen=LOG_CAP)
        self.log_n = 0                                  # lines ever seen (index of the next line)
        self._proc: Optional[subprocess.Popen] = None
        self._tail_thread: Optional[threading.Thread] = None
        self._wait_thread: Optional[threading.Thread] = None
        self._tail_stop = threading.Event()
        self._ev_off, self._ev_rest, self._log_off, self._log_rest = 0, b"", 0, b""
        self.on_end: Optional[Callable[["InspectionJob"], None]] = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        os.makedirs(self.job_dir, exist_ok=True)
        open(self.events_path, "w").close()              # the tailer may open it before capture.py does
        logf = open(self.log_path, "wb")
        try:
            self._proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=logf, stderr=subprocess.STDOUT, cwd=self.cwd, env=self.env,
                                          start_new_session=True)
        finally:
            logf.close()                                  # the child has its own descriptor
        with self.lock:
            self.state = "running"
        self._tail_thread = threading.Thread(target=self._tail, name=f"insp-tail-{self.id}", daemon=True)
        self._wait_thread = threading.Thread(target=self._wait, name=f"insp-wait-{self.id}", daemon=True)
        self._tail_thread.start()
        self._wait_thread.start()

    @property
    def pid(self) -> Optional[int]:
        return None if self._proc is None else self._proc.pid

    def alive(self) -> bool:
        p = self._proc
        return p is not None and p.poll() is None

    def running(self) -> bool:
        return self.state in ("starting", "running")

    def _wait(self) -> None:
        proc = self._proc
        rc = proc.wait()
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        self._tail_stop.set()
        if self._tail_thread is not None:
            self._tail_thread.join(3.0)
        self._drain()                                     # whatever was written after the last poll
        with self.lock:
            if self._log_rest:                            # a last line without a newline
                self.log.append(self._log_rest.decode("utf-8", "replace"))
                self.log_n += 1
                self._log_rest = b""
        with self.lock:
            self.exit_code = rc
            self.ended_at = self.wall()
            self.pending = None
            if self.stop_unconfirmed or rc == 4:
                self.outcome = "stop_unconfirmed"
            elif rc == 0:
                self.outcome = "completed" if self.execute else "planned"
            elif rc in (130, -signal.SIGINT):
                self.outcome = "stopped"
            elif self.stop_requested_at is not None:
                # a STOP was requested and the tool ended in any OTHER way (crash, SIGKILL, error): its stop sequence did not finish
                # cleanly, so nobody confirmed the arm stands still -> shown with the E-STOP banner
                self.stop_unconfirmed = True
                self.unconfirmed_detail = self.unconfirmed_detail or f"the tool ended with exit code {rc} after a STOP request (not a clean stop)"
                self.outcome = "stop_unconfirmed"
            elif rc in (1, 2, 3):
                self.outcome = "refused" if rc == 2 else "failed"
            else:
                self.outcome = "failed"
            self.state = "ended"
        LOG.warning("inspection %s (%s, box %s) ended: exit code %s, outcome %s", self.id, self.stage, self.box_id, rc, self.outcome)
        cb = self.on_end
        if cb is not None:
            try:
                cb(self)
            except Exception:  # noqa: BLE001
                LOG.exception("inspection end callback failed")

    # ------------------------------------------------------------------ tailing
    def _tail(self) -> None:
        while not self._tail_stop.is_set():
            self._drain()
            self._tail_stop.wait(0.1)

    def _drain(self) -> None:
        with self.lock:
            self._ev_off, self._ev_rest, lines = _read_new(self.events_path, self._ev_off, self._ev_rest)
            for ln in lines:
                try:
                    rec = json.loads(ln)
                except ValueError:
                    continue
                if isinstance(rec, dict) and isinstance(rec.get("event"), str):
                    self._ingest(rec)
            self._log_off, self._log_rest, lines = _read_new(self.log_path, self._log_off, self._log_rest)
            for ln in lines:
                self.log.append(ln)
                self.log_n += 1

    def _rel(self, path) -> Optional[str]:
        """Path below the box directory (the unit the file endpoint serves), or None when it is somewhere else."""
        if not isinstance(path, str):
            return None
        root = os.path.realpath(self.session_dir) + os.sep
        real = os.path.realpath(path)
        return real[len(root):] if real.startswith(root) else None

    def _ingest(self, rec: dict) -> None:
        self.events.append(rec)
        ev = rec["event"]
        if ev == "prompt":
            p = {k: rec.get(k) for k in ("id", "kind", "text", "arm", "label", "duration_s", "max_change_deg", "views", "parallel")}
            p["preview_rel"] = self._rel(rec.get("preview"))
            self.pending = p
        elif ev == "prompt_answered":
            if self.pending is not None and self.pending.get("id") == rec.get("id"):
                self.pending = None
        elif ev == "plan_view":
            d = {k: rec.get(k) for k in ("view", "arm", "ok", "reason", "reused")}
            d["preview_rel"] = self._rel(rec.get("preview"))
            self.plan_views[str(rec.get("view"))] = d
        elif ev == "plan_done":
            self.plan_done = {k: rec.get(k) for k in ("mode", "kind", "views_ok", "skipped")}
        elif ev == "capture_saved":
            self.captures.append({"view": rec.get("view"), "arm": rec.get("arm"), "color_rel": self._rel(rec.get("color")),
                                  "pose_error_mm": rec.get("pose_error_mm"), "pose_error_deg": rec.get("pose_error_deg")})
        elif ev in ("move_start", "move_sent", "move_finished", "move_cancelled", "move_failed", "move_skipped"):
            phase = {"move_start": "gates", "move_sent": "moving", "move_finished": "finished", "move_cancelled": "cancelled",
                     "move_failed": "failed", "move_skipped": "skipped"}[ev]
            self.move = {"arm": rec.get("arm"), "label": rec.get("label"), "phase": phase, "reason": rec.get("reason") or rec.get("error")}
        elif ev == "stop_unconfirmed":
            self.stop_unconfirmed = True
            self.unconfirmed_detail = str(rec.get("detail") or "")
        elif ev == "refusal":
            self.refusal = str(rec.get("message") or "")
        elif ev == "final":
            self.final_seen = True

    # ------------------------------------------------------------------ operator interaction
    def answer(self, prompt_id, answer: str) -> Tuple[bool, str]:
        """Write the text an operator would type, but only for the prompt that is pending right now."""
        text = ANSWER_TEXT.get(answer)
        if text is None:
            return False, f"unknown answer {answer!r}"
        with self.lock:
            p = self.pending
            if self.state != "running" or not self.alive():
                return False, "the inspection is not running"
            if p is None:
                return False, "no prompt is pending"
            if p["id"] != prompt_id:
                return False, "that prompt is no longer the pending one"
            if answer not in ANSWERS_BY_KIND.get(p["kind"], ()):
                return False, f"'{answer}' is not an answer to a {p['kind']} prompt"
            if answer in MOTION_ANSWERS and self.stop_requested_at is not None:
                return False, "STOP was pressed for this inspection: no further move is confirmed"
            try:
                self._proc.stdin.write((text + "\n").encode())
                self._proc.stdin.flush()
            except (OSError, ValueError) as e:
                return False, f"could not write to the inspection process: {e}"
            self.pending = None                           # one answer per prompt; the next prompt event has a new id
            return True, f"answered {p['kind']}: {answer}"

    def sigint(self) -> Tuple[bool, str]:
        """capture.py's latched stop: its handler only sets an Event; its watcher thread cancels the goal and verifies the standstill."""
        with self.lock:
            if self.state == "ended" or not self.alive():
                return False, "the inspection is not running"
            first = self.stop_requested_at is None
            if first:
                self.stop_requested_at = self.wall()
            try:
                os.killpg(self._proc.pid, signal.SIGINT)      # the child leads its own group; the pid is valid while it is not reaped
            except (ProcessLookupError, PermissionError) as e:
                return False, f"cannot signal the inspection: {e}"
        LOG.warning("INSPECTION STOP (SIGINT to process group %s)%s", self._proc.pid, "" if first else " (repeat)")
        return True, "STOP sent to the inspection (the tool cancels the goal and verifies the arm stands still)"

    def wait_ended(self, timeout_s: float) -> bool:
        t = self._wait_thread
        if t is not None:
            t.join(max(0.0, timeout_s))
        return self.state == "ended"

    # ------------------------------------------------------------------ views
    def brief(self, with_log: bool = True) -> dict:
        with self.lock:
            now = self.wall()
            d = {"id": self.id, "stage": self.stage, "box_id": self.box_id, "state": self.state, "outcome": self.outcome,
                 "exit_code": self.exit_code, "execute": self.execute, "real": self.real, "started_at": self.started_at,
                 "ended_at": self.ended_at, "pid": self.pid, "pending_prompt": dict(self.pending) if self.pending else None,
                 "move": dict(self.move) if self.move else None, "captures": [dict(c) for c in self.captures],
                 "plan_views": {k: dict(v) for k, v in self.plan_views.items()}, "plan_done": self.plan_done,
                 "stop_requested_at": self.stop_requested_at,
                 "stop_wait_s": None if self.stop_requested_at is None or self.state == "ended" else now - self.stop_requested_at,
                 "stop_unconfirmed": self.stop_unconfirmed, "unconfirmed_detail": self.unconfirmed_detail, "refusal": self.refusal,
                 "job_dir": self.job_dir, "params": {k: v for k, v in self.params.items()}}
            if with_log:
                d["log"] = list(self.log)[-LOG_VIEW_LINES:]
            return d

    def events_since(self, since_seq: int, log_since: int) -> dict:
        with self.lock:
            evs = [e for e in self.events if isinstance(e.get("seq"), int) and e["seq"] > since_seq]
            first = self.log_n - len(self.log)
            start = max(log_since, first)
            lines = list(self.log)[start - first:]
            return {"events": evs, "log": lines, "log_next": self.log_n, "log_start": start}


def _read_new(path: str, offset: int, rest: bytes) -> Tuple[int, bytes, List[str]]:
    """(new offset, incomplete trailing bytes, complete lines) appended to ``path`` since ``offset``."""
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return offset, rest, []
    if not data:
        return offset, rest, []
    buf = rest + data
    parts = buf.split(b"\n")
    rest = parts.pop()                                    # "" when the data ended with a newline
    return offset + len(data), rest, [p.decode("utf-8", "replace").rstrip("\r") for p in parts]


# ===================================================================================================== the manager
MARKER_NAME = ".ui_inspection_active.json"


def proc_start_ticks(pid: int) -> Optional[int]:
    """Start time of a process in clock ticks since boot (field 22 of /proc/<pid>/stat), None if it does not exist.  A reused pid has another one."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            data = f.read()
        return int(data[data.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def proc_cmdline(pid: int) -> List[str]:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return [x.decode("utf-8", "replace") for x in f.read().split(b"\0") if x]
    except OSError:
        return []


class Orphan:
    """A capture.py started by an EARLIER UI process (found through its marker file) that is still running.  Verified before every use:
    same pid AND same start time AND its command line contains the recorded script path AND the recorded process group."""

    def __init__(self, m: dict):
        self.m = m
        self.pid, self.pgid, self.ticks, self.script = int(m["pid"]), int(m["pgid"]), int(m["start_ticks"]), str(m["script"])

    def verify(self) -> bool:
        if proc_start_ticks(self.pid) != self.ticks or self.script not in proc_cmdline(self.pid):
            return False
        try:
            return os.getpgid(self.pid) == self.pgid
        except OSError:
            return False

    def sigint(self) -> Tuple[bool, str]:
        if not self.verify():
            return False, "the orphan inspection is gone (or the pid is not the recorded capture.py any more)"
        try:
            os.killpg(self.pgid, signal.SIGINT)              # exactly the recorded process group, never a name pattern
        except (ProcessLookupError, PermissionError) as e:
            return False, f"cannot signal the orphan inspection: {e}"
        LOG.warning("ORPHAN INSPECTION STOP (SIGINT to process group %s)", self.pgid)
        return True, "STOP sent to the orphan inspection (it cancels its goal and verifies the arm stands still)"

    def view(self) -> dict:
        return {"pid": self.pid, "pgid": self.pgid, "box_id": self.m.get("box_id"), "stage": self.m.get("stage"), "job_id": self.m.get("job_id"),
                "started_at": self.m.get("started_at"), "events_path": self.m.get("events_path")}


class InspectionManager:
    """At most one job (plus, after a UI restart, at most one ORPHAN of the previous UI).  ``start`` is called by UiCore with all
    mutual-exclusion checks already done under its locks."""

    def __init__(self, wall: Callable[[], float] = time.time):
        self.wall = wall
        self._lock = threading.RLock()
        self.job: Optional[InspectionJob] = None
        self._n = 0
        self.on_end: Optional[Callable[[InspectionJob], None]] = None
        self.out_root = ""
        self.orphan: Optional[Orphan] = None
        self.orphan_end: Optional[dict] = None

    # ------------------------------------------------------------------ marker / orphan
    def marker_path(self) -> str:
        return os.path.join(self.out_root, MARKER_NAME) if self.out_root else ""

    def _write_marker(self, job: InspectionJob, out_root: str) -> None:
        self.out_root = out_root
        pid = job.pid
        ticks = proc_start_ticks(pid) if pid else None
        if ticks is None:
            return
        m = {"pid": pid, "pgid": pid, "start_ticks": ticks, "script": job.cmd[1], "events_path": job.events_path, "box_id": job.box_id,
             "stage": job.stage, "job_id": job.id, "job_dir": job.job_dir, "started_at": job.started_at}
        try:
            tmp = self.marker_path() + ".tmp"
            with open(tmp, "w") as f:
                json.dump(m, f)
            os.replace(tmp, self.marker_path())
        except OSError as e:
            LOG.error("cannot write the inspection marker %s: %s (a UI restart could not find this job)", self.marker_path(), e)

    def _remove_marker(self) -> None:
        try:
            os.unlink(self.marker_path())
        except OSError:
            pass

    def recover(self, out_root: str) -> Optional[Orphan]:
        """At UI start: a marker whose process is still the recorded capture.py -> orphan; anything else is stale and removed."""
        self.out_root = out_root
        path = self.marker_path()
        try:
            with open(path) as f:
                m = json.load(f)
            orphan = Orphan(m)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as e:
            LOG.warning("inspection marker %s unreadable (%s): removed", path, e)
            self._remove_marker()
            return None
        if orphan.verify():
            LOG.error("ORPHAN INSPECTION found: pid %s (box %s, stage %s) of an earlier UI session is still running", orphan.pid, m.get("box_id"), m.get("stage"))
            self.orphan = orphan
            return orphan
        alive = proc_start_ticks(orphan.pid) is not None
        LOG.warning("stale inspection marker %s removed (%s)", path, "pid reused by another process" if alive else "process is gone")
        self._remove_marker()
        return None

    def orphan_alive(self) -> bool:
        o = self.orphan
        if o is None:
            return False
        if o.verify():
            return True
        rc = None
        try:                                              # what did it report last?
            with open(o.m.get("events_path", "")) as f:
                for ln in f:
                    try:
                        rec = json.loads(ln)
                    except ValueError:
                        continue
                    if rec.get("event") == "final":
                        rc = rec.get("exit_code")
        except OSError:
            pass
        self.orphan_end = {"box_id": o.m.get("box_id"), "stage": o.m.get("stage"), "exit_code": rc, "at": self.wall(),
                           "message": f"The orphan inspection ({o.m.get('stage')} {o.m.get('box_id')}) has ended"
                                      + (f" with exit code {rc}" if rc is not None else " (no final event: exit code unknown, check the arms)")}
        LOG.warning("%s", self.orphan_end["message"])
        self.orphan = None
        self._remove_marker()
        return False

    def orphan_view(self) -> Optional[dict]:
        return self.orphan.view() if self.orphan_alive() and self.orphan else None

    # ------------------------------------------------------------------ job
    def running(self) -> bool:
        j = self.job
        return (j is not None and j.running()) or self.orphan_alive()

    def start(self, params: dict, cmd_builder: Callable[[str], List[str]], cwd: str, env: dict, out_root: str, real: bool) -> InspectionJob:
        with self._lock:
            if self.running():
                raise RuntimeError("an inspection is already running")
            self._n += 1
            stamp = datetime.datetime.fromtimestamp(self.wall()).strftime("%Y%m%d_%H%M%S")
            session_dir = os.path.join(out_root, params["box_id"])
            job_dir = os.path.join(session_dir, "ui_jobs", f"{params['stage']}_{stamp}_{self._n}")
            job = InspectionJob(f"insp{self._n}_{stamp}", params, [], cwd, env, job_dir, session_dir, real, self.wall)
            job.cmd = cmd_builder(job.events_path)
            job.on_end = self._ended
            job.start()
            self.job = job
            self._write_marker(job, out_root)
            return job

    def _ended(self, job: InspectionJob) -> None:
        self._remove_marker()                            # the child is reaped: nothing left to find after a restart
        cb = self.on_end
        if cb is not None:
            cb(job)

    def stop(self) -> Tuple[bool, str]:
        j = self.job
        if j is not None and j.running():
            return j.sigint()
        if self.orphan_alive() and self.orphan is not None:
            return self.orphan.sigint()
        return False, "no inspection is running"

    def orphan_stop(self) -> Tuple[bool, str]:
        if not self.orphan_alive() or self.orphan is None:
            return False, "no orphan inspection is running"
        return self.orphan.sigint()

    def shutdown(self, budget_s: float) -> str:
        """UI shutdown: SIGINT (the latched stop), then wait up to ``budget_s`` for the tool to finish its stop sequence.  The tool is
        NEVER killed: a goal running on the arm is not stopped by killing its supervisor.  It lives in its own session, so it
        survives the UI; its stdin is closed with us (= a clean stop at a prompt).  Its marker file stays when it is still running, so
        the next UI start finds it as an orphan.  Returns a one-line report."""
        j = self.job
        if j is None or not j.running():
            return "no inspection running"
        ok, msg = j.sigint()
        ended = j.wait_ended(budget_s)
        if ended:
            return f"inspection stopped (exit code {j.exit_code}, {j.outcome})"
        return "inspection STILL STOPPING after the shutdown budget; it is NOT killed (check the arms; the e-stop is the real stop)"

    def brief(self) -> Optional[dict]:
        j = self.job
        return None if j is None else j.brief()


# ===================================================================================================== files below a box directory
def box_root(out_root: str, box_id: str) -> str:
    """Real path of <out>/<box_id>, which must lie inside the real dataset root (a symlinked box dir cannot escape)."""
    check_box_id(box_id)
    root = os.path.realpath(out_root)
    box = os.path.realpath(os.path.join(root, box_id))
    if os.path.dirname(box) != root:
        raise ArgError("box directory is outside the dataset root")
    return box


def read_box_image(out_root: str, box_id: str, rel: str) -> Tuple[bytes, str]:
    """Bytes + content type of an image below the box directory.  No traversal: components are checked, the resolved path must stay
    inside the (resolved) box directory, only regular .png / .jpg files."""
    box = box_root(out_root, box_id)
    if not isinstance(rel, str) or not rel or len(rel) > 300 or rel.startswith("/") or "\\" in rel or "\x00" in rel:
        raise ArgError("bad path")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ArgError("bad path")
    ext = os.path.splitext(parts[-1])[1].lower()
    if ext not in IMAGE_EXT:
        raise ArgError("only .png / .jpg files are served")
    full = os.path.realpath(os.path.join(box, *parts))
    if not full.startswith(box + os.sep) or not os.path.isfile(full):
        raise NotFound("no such image")
    if os.path.getsize(full) > MAX_IMAGE_BYTES:
        raise ArgError("file too large")
    with open(full, "rb") as f:
        return f.read(), IMAGE_EXT[ext]


def has_stage(out_root: str, box_id: str, stage: str) -> bool:
    """True if <out>/<box>/<stage> already holds captured colour images (a rerun would overwrite them)."""
    try:
        d = os.path.join(box_root(out_root, box_id), stage)
        return any(n.endswith("_color.png") for n in os.listdir(d))
    except (OSError, ArgError):
        return False


# ===================================================================================================== truth form
def truth_info(out_root: str, box_id: str, truth_mod) -> dict:
    """What the form needs: the three lines with their length/reference, the existing truth.json (if any)."""
    box = box_root(out_root, box_id)
    if not os.path.isdir(box):
        raise NotFound(f"box {box_id} has no directory in the dataset")
    lengths = truth_mod.load_defaults(box)
    meta = {}
    try:
        with open(os.path.join(box, "session.json")) as f:
            meta = (json.load(f) or {}).get("lines") or {}
    except (OSError, ValueError):
        pass
    lines = {}
    for ln in truth_mod.LINES:
        m = meta.get(ln) if isinstance(meta.get(ln), dict) else {}
        lines[ln] = {"length_mm": lengths.get(ln), "reference": truth_mod.REFERENCE[ln], "cut_path_span_mm": m.get("cut_path_span_mm")}
    existing = None
    try:
        with open(os.path.join(box, "truth.json")) as f:
            existing = json.load(f)
    except (OSError, ValueError):
        pass
    return {"box_id": box_id, "has_session": os.path.isfile(os.path.join(box, "session.json")), "lines": lines, "existing": existing,
            "views": truth_views(box, truth_mod)}


VIEW_RE = re.compile(r"[A-Za-z0-9_]{1,60}")
MAX_MASK_B64 = 6_000_000


def load_mask_mod(truth_mod):
    """tools/cut_inspection/cin_mask.py (pure numpy/cv2; the one implementation of the line geometry and the mask band), loaded next to truth.py."""
    cached = sys.modules.get("cin_mask_module")
    path = os.path.join(os.path.dirname(os.path.abspath(truth_mod.__file__)), "cin_mask.py")
    if not os.path.isfile(path):                                    # a configured inspection dir without it (e.g. a stripped copy): the checkout's
        path = os.path.join(find_inspection_dir(), "cin_mask.py")
    if cached is not None and getattr(cached, "__file__", None) == path:
        return cached
    spec = importlib.util.spec_from_file_location("cin_mask_module", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["cin_mask_module"] = mod
    return mod


def truth_views(box: str, truth_mod, mask_mod=None) -> dict:
    """The after photos the drawing tool can use: {line: [{view, span_mm, line_px, size_wh, image, mask, px_per_mm, band_mm, source}]}.
    line_px[i] is the pixel of the point at span_mm[0] + (span_mm[1] - span_mm[0]) * i / (n - 1) mm from the line's reference end
    (capture.py / cin_geometry.py: 25 linspace samples of the same direction as truth.py's REFERENCE); None = outside the camera field of
    view.  Faces: the real top edge from the depth image when found; top_seam: the scene photo with the snapshot seam projected (and
    snapped onto the slit when consistent), span [0, seam length]; cin_mask.resolve_view does the geometry."""
    out: dict = {}
    adir = os.path.join(box, "after")
    try:
        names = sorted(os.listdir(adir))
    except OSError:
        return out
    cm = mask_mod or load_mask_mod(truth_mod)
    for n in names:
        if not n.endswith("_meta.json") or not VIEW_RE.fullmatch(n[:-10]):
            continue
        view = n[:-10]
        try:
            if not os.path.isfile(os.path.join(adir, view + "_color.png")):
                continue
            v = cm.resolve_view(adir, view, truth_mod.LINES, write_cache=True)
            if v is None or len(v["line_px"]) < 2:
                continue
            out.setdefault(v["line"], []).append({
                "view": view, "span_mm": [float(v["span_mm"][0]), float(v["span_mm"][1])], "line_px": v["line_px"],
                "line_source": v.get("line_source") or v["source"], "source": v["source"], "size_wh": [int(v["size_wh"][0]), int(v["size_wh"][1])],
                "px_per_mm": [round(float(x), 4) for x in v["px_per_mm"]], "band_mm": cm.BAND_MM, "visible_mm": v.get("visible_mm"),
                "image": "after/" + view + "_color.png",
                "mask": os.path.isfile(os.path.join(adir, view + "_uncut_mask.png")) and "after/" + view + "_uncut_mask.png"})
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
    return out


def _decode_masks(box: str, masks) -> Dict[str, Optional[bytes]]:
    """{view: PNG bytes (8-bit L, 0/255, same size as the photo) | None = delete}.  Everything is checked before anything is written."""
    import base64
    import io
    from PIL import Image
    if masks is None:
        return {}
    if not isinstance(masks, dict):
        raise ArgError("masks must be an object {view: base64 PNG or null}")
    out: Dict[str, Optional[bytes]] = {}
    for view, b64 in masks.items():
        if not isinstance(view, str) or not VIEW_RE.fullmatch(view):
            raise ArgError("bad mask view name")
        adir = os.path.join(box, "after")
        photo = os.path.join(adir, view + "_color.png")
        if os.path.islink(photo) or not os.path.isfile(photo) or not os.path.isfile(os.path.join(adir, view + "_meta.json")):
            raise ArgError(f"mask {view}: no after photo with this name")
        if b64 is None:
            out[view] = None
            continue
        if not isinstance(b64, str) or len(b64) > MAX_MASK_B64:
            raise ArgError(f"mask {view}: must be a base64 PNG string")
        try:
            im = Image.open(io.BytesIO(base64.b64decode(b64.split(",", 1)[-1], validate=True)))
            if im.format != "PNG":
                raise ValueError("not a PNG")
            im.load()
            with Image.open(photo) as ph:
                want = ph.size
        except Exception as e:                                                         # corrupt / not an image
            raise ArgError(f"mask {view}: unreadable PNG ({e})")
        if im.size != want:
            raise ArgError(f"mask {view}: size {im.size[0]}x{im.size[1]} differs from the photo {want[0]}x{want[1]}")
        g = im.convert("L").point(lambda v: 255 if v > 127 else 0)
        buf = io.BytesIO()
        g.save(buf, "PNG")
        out[view] = buf.getvalue()
    return out


def _write_masks(box: str, masks: Dict[str, Optional[bytes]]) -> List[str]:
    done = []
    for view, data in masks.items():
        path = os.path.join(box, "after", view + "_uncut_mask.png")
        if data is None:
            if os.path.isfile(path) and not os.path.islink(path):
                os.remove(path)
            continue
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        done.append(os.path.basename(path))
    return done


def truth_save(out_root: str, box_id: str, body: dict, truth_mod, wall: Callable[[], float] = time.time) -> dict:
    """Validate with truth.py's own functions and write truth.json atomically (an existing file is backed up, only with overwrite)."""
    box = box_root(out_root, box_id)
    if not os.path.isdir(box) or not os.path.isfile(os.path.join(box, "session.json")):
        raise NotFound("no captured session for this box (session.json missing): capture first")
    lines_in = body.get("lines")
    if not isinstance(lines_in, dict) or not lines_in:
        raise ArgError("lines must be an object with at least one of " + ", ".join(truth_mod.LINES))
    defaults = truth_mod.load_defaults(box)
    recs = {}
    for ln, r in lines_in.items():
        if ln not in truth_mod.LINES:
            raise ArgError(f"unknown line {ln!r}; choose from {', '.join(truth_mod.LINES)}")
        if r is None or (isinstance(r, dict) and r.get("skip") is True):
            continue
        if not isinstance(r, dict) or not isinstance(r.get("fully_cut"), bool):
            raise ArgError(f"{ln}: fully_cut must be true or false")
        length = r.get("length_mm", defaults.get(ln))
        if isinstance(length, bool) or not isinstance(length, (int, float)) or not math.isfinite(length) or not (0 < length <= 5000):
            raise ArgError(f"{ln}: the line length in mm must be a number between 0 and 5000")
        note = r.get("note", "")
        if not isinstance(note, str) or len(note) > 500 or "\x00" in note:
            raise ArgError(f"{ln}: note must be text of at most 500 characters")
        try:
            if r["fully_cut"]:
                stretches = []
            elif isinstance(r.get("uncut_mm"), list):
                st = r["uncut_mm"]
                if any(not isinstance(p, (list, tuple)) or len(p) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in p) for p in st):
                    raise ArgError(f"{ln}: uncut_mm must be a list of [start, end] pairs")
                stretches = [[float(a), float(b)] for a, b in st]
            else:
                text = r.get("uncut_text", "")
                if not isinstance(text, str) or len(text) > 300:
                    raise ArgError(f"{ln}: uncut stretches must be text like 120-190, 300-441 (or 'all')")
                stretches = truth_mod.parse_stretches(text, float(length))
            recs[ln] = truth_mod.make_line_record(r["fully_cut"], stretches, float(length), note, ln)
        except truth_mod.TruthError as e:
            raise ArgError(f"{ln}: {e}")
    if not recs:
        raise ArgError("no line was recorded (every line skipped)")
    masks = _decode_masks(box, body.get("masks"))
    path = os.path.join(box, "truth.json")
    backup = None
    if os.path.exists(path):
        if body.get("overwrite") is not True:
            raise FileExistsError("truth.json already exists for this box: confirm to overwrite (the old file is kept as .bak)")
        backup = path + ".bak-" + datetime.datetime.fromtimestamp(wall()).strftime("%Y%m%d_%H%M%S")
        with open(path, "rb") as f, open(backup, "wb") as g:
            g.write(f.read())
    doc = {"schema": truth_mod.SCHEMA, "box_id": box_id, "recorded_at": datetime.datetime.fromtimestamp(wall()).isoformat(timespec="seconds"),
           "lines": recs}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, path)
    written = _write_masks(box, masks)
    return {"path": path, "backup": backup, "masks": written, "summary": [truth_mod.summary_text(doc, ln) for ln in recs]}
