"""Non-interactive replay job (the UI server starts it as a subprocess).

    python3 -m vla_hub.robot.replay_job --target mock --arm arm_right (--dataset PATH --episode N [--signal state|action]
        | --run PATH [--signal measured|commanded]) [--start-s S] [--end-s E] [--speed X ...limits...] --out RUN_DIR [--plan-only]

stdout is a JSON-lines protocol (nothing else is ever written to it); everything the CLI would print goes to RUN_DIR/log.txt
(or stderr for --plan-only).
  events  {"event":"plan",...}  {"event":"await","step":"confirm|approach|replay","nonce":...}  {"event":"progress",...}
          {"event":"result","status":"completed|stopped|refused|failed","reason":...,"exit_code":N}
  stdin   {"cmd":"confirm","step":S,"nonce":N}   (S and N must be those of the await currently pending, else ignored and logged)
          {"cmd":"abort"}                         EOF on stdin = abort (nothing is sent while waiting; a running goal is cancelled)

--plan-only: all offline checks + a plan event with the planned trajectory; no ROS import, no node, no record.  It is the only
thing allowed for a target with allow_motion false.

Motion path: fail closed (status refused, nothing sent) unless the process env is exactly the target's ROS_DOMAIN_ID /
ROS_LOCALHOST_ONLY, the target allows motion (a real target: and is real_ready), the domain is not 11 for a mock target,
list_hardware_components answers and every component owning the arm's joints reports exactly the target's expected_hardware and is
active, the arm's action server is available and /joint_states is fresh.  Then the flow of replay_episode.execute() with a confirmer
that waits for `confirm` commands (a nonce from the await event must be echoed), so every limit/watchdog of replay_episode applies
unchanged.  SIGINT/SIGTERM cancel the running goal exactly as Ctrl-C does in the CLI (the controller holds) and end with status
stopped; so does EOF on stdin (the server is gone) - for a mock and a real target alike.

REAL target (not target.is_mock): also the speed limit of the target, no limit overrides / --allow-faster, a collision check of the
approach and replay paths (pathcheck.py, early and again at each gate), the motion lease of the guard (guard_client.py: no
`granted` = nothing is sent; revoked / no heartbeat answer = cancel by uuid) and the standstill rules of the engine.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import queue
import re
import secrets
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

_MOCAP = Path(__file__).resolve().parents[3] / "mocap_dataset"
if str(_MOCAP) not in sys.path:
    sys.path.insert(0, str(_MOCAP))
import replay_episode as R  # noqa: E402
import lerobot_episode as LE  # noqa: E402

from . import guard_client as GC  # noqa: E402
from . import hwcheck as H  # noqa: E402
from . import pathcheck as PC  # noqa: E402
from . import run_source as S  # noqa: E402
from . import targets as T  # noqa: E402
from .linewriter import AsyncFile, LineWriter  # noqa: E402
from .proc import GroupProcess  # noqa: E402

SCHEMA = "vla_hub.run/v1"
EXIT_OK = 0
# limit flags a caller may pass on (all other replay_episode flags, e.g. --action/--state-topic/--execute, are NOT forwarded)
LIMIT_FLAGS = {"--speed": float, "--max-vel": float, "--max-acc": float, "--smooth-s": float, "--rate-hz": float,
               "--max-dev-deg": float, "--limit-margin-deg": float, "--max-jump-deg": float, "--approach-vel": float,
               "--arrival-wait-s": float, "--max-track-err-deg": float, "--stale-cancel-s": float, "--state-wait": float}
GUARD_SECRET_ENV = "VLA_HUB_GUARD_SECRET"
PROGRESS_PERIOD_S = 0.25
CSV_PERIOD_S = 0.02
PREVIEW_POINTS = 400


def clean(o):
    """JSON-safe copy: numpy -> python, non-finite floats -> None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    return o


class Proto:
    """JSON lines on the real stdout through a writer thread (LineWriter): ``emit`` never blocks the engine loop even when the reader
    (the server) is stuck.  Every line carries a sequence number ``seq`` (G4) assigned at emit time; the writer keeps ONE ordered queue,
    so lines it keeps are never reordered.  ``progress`` lines may be dropped when the queue is full; plan / await / result never are."""

    DROPPABLE = ("progress", "path_check_progress")

    def __init__(self, fh, maxsize: int = 64):
        self.w = LineWriter(fh, maxsize=maxsize)
        self._seq = 0
        self._lock = threading.Lock()

    @property
    def broken(self) -> bool:
        return self.w.broken

    def emit(self, event: str, **kw) -> None:
        with self._lock:                                   # seq assignment and enqueue are one step: the order on the wire is the seq order
            self._seq += 1
            self.w.emit_line(json.dumps(clean({"event": event, "seq": self._seq, **kw}), separators=(",", ":")),
                             droppable=event in self.DROPPABLE)

    def flush(self, timeout: float = 3.0) -> bool:
        return self.w.flush(timeout)


class Tee:
    """Replaces sys.stdout: everything the CLI prints goes to the log file."""

    def __init__(self, fh):
        self.fh, self.lock = fh, threading.Lock()

    def write(self, s):
        with self.lock:
            try:
                self.fh.write(s)
            except (OSError, ValueError):
                pass
        return len(s)

    def flush(self):
        try:
            self.fh.flush()
        except (OSError, ValueError):
            pass

    def isatty(self):
        return False


def iso_now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def deg(x) -> list:
    return [round(math.degrees(float(v)), 3) for v in np.asarray(x).ravel()]


# ------------------------------------------------------------------------------------------------ plan
class Plan:
    """Offline part: load the source, build and check the trajectory (replay_episode's functions, unchanged limits)."""

    def __init__(self, a, target: T.Target):
        self.a, self.target = a, target
        self.checks, self.traj, self.pv, self.pa, self.t, self.q, self.info_lines, self.src_info = [], None, None, None, None, None, [], {}
        self.rargs = None

    def check(self, name, ok, detail):
        self.checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})

    def build(self):
        a = self.a
        spec = self.target.arms[a.arm]
        argv = [str(a.dataset) if a.dataset else "-", "--arm", a.arm, "--episode", str(a.episode),
                "--source", a.signal if a.dataset else "state", "--start-s", repr(float(a.start_s)),
                "--action", spec.action, "--state-topic", spec.state_topic]
        if a.end_s is not None:
            argv += ["--end-s", repr(float(a.end_s))]
        for flag in LIMIT_FLAGS:
            v = getattr(a, flag[2:].replace("-", "_"))
            if v is not None:
                argv += [flag, repr(v)]
        if a.allow_faster:
            argv.append("--allow-faster")
        real = not self.target.is_mock
        if real:                                             # a real target: the target's limits, no overrides of any kind
            lim = self.target.limits
            over = [f for f in LIMIT_FLAGS if f != "--speed" and getattr(a, f[2:].replace("-", "_")) is not None]
            if a.allow_faster:
                over.append("--allow-faster")
            if over:
                raise R.ReplayError(f"a real target accepts no limit overrides and no --allow-faster (got {over})")
            if a.speed is not None and a.speed > lim["speed_max"]:
                raise R.ReplayError(f"--speed {a.speed:g} is above the real target's speed_max {lim['speed_max']:g}")
            argv += ["--approach-vel", repr(lim["approach_vel"]), "--hardware-state-topic", spec.hardware_state_topic,
                     "--controller-manager", self.target.controller_manager]
        if self.target.is_mock:                              # the declaration is made ONLY for a mock target (expected_hardware is the mock
            argv.append("--mock-hardware")                   # plugin); replay_episode still verifies it against the controller manager
        try:
            ra = R.build_parser().parse_args(argv)
        except SystemExit as e:                                  # argparse error text went to stderr
            raise R.ReplayError(f"invalid replay parameters (argparse exit {e.code})") from None
        self.rargs = ra
        if ra.approach_vel <= 0 or ra.approach_vel > ra.max_vel:
            raise R.ReplayError(f"--approach-vel must be in (0, --max-vel {ra.max_vel:g}]")
        R.check_speed_args(ra)
        self.check("speed", True, f"--speed {ra.speed:g} (cap 1.5; faster than recorded needs --allow-faster)")
        if a.dataset:
            ep, t, q, info = R.load_slice(ra)
            if real and a.arm not in LE.detect_arms(list(ep.names)):
                raise R.ReplayError(f"the arm of this dataset is not known: no complete {a.arm}_joint1..6 in its joint names; set the "
                                    "arm in the dataset's sidecar entry (catalog.yaml) or choose another dataset: refusing on a real target")
            self.src_info = {"type": "dataset", "dataset": ep.root.name, "episode": ep.episode_index, "task": ep.task,
                             "n_frames": int(len(t)), "arm_source": "dataset joint names (info.json features)"}
        else:
            t, q, run_arm, rinfo = S.load_run(a.run, a.signal, real=real)
            if real and a.signal != "measured":
                raise R.ReplayError("on a real target an inference run is replayed from its measured states only")
            if run_arm is not None and run_arm != a.arm and not (
                    real and run_arm.split("_", 1)[-1] == self.target.arms[a.arm].physical_arm):
                raise R.ReplayError(f"the run was recorded on {run_arm} (from its {rinfo['arm_source']}), not {a.arm}: refusing")
            end = float(t[-1]) if a.end_s is None else min(float(a.end_s), float(t[-1]))
            sel = (t >= max(0.0, a.start_s) - 1e-9) & (t <= end + 1e-9)
            t, q = t[sel], q[sel]
            R.check_slice(ra, t, q)
            self.src_info = {"type": "run", **{k: rinfo.get(k) for k in ("backend", "mode", "arm_source", "n_samples", "duration_s",
                                                                          "max_dt_s", "command_from", "source", "origin", "status",
                                                                          "original_source", "run_id")}, "n_frames": int(len(t))}
            info = (f"run       {rinfo['path']} signal={a.signal} backend={rinfo.get('backend')} mode={rinfo.get('mode')} "
                    f"{len(t)} samples in slice, arm {run_arm or 'unknown'} ({rinfo['arm_source']})\n"
                    f"limits    OK: inside URDF limits - {ra.limit_margin_deg:g} deg; max sample jump "
                    f"{math.degrees(float(np.abs(np.diff(q, axis=0)).max())):.2f} deg (refuse > {ra.max_jump_deg:g})")
        self.check("joint_series", True, info.splitlines()[-1].strip())
        self.t, self.q = t, q
        traj = R.build_trajectory(t, q, sigma_s=ra.smooth_s, rate_hz=ra.rate_hz, ramp_acc=ra.max_acc)
        R.trajectory_within_limits(traj, ra._limits, ra._margin)
        self.check("trajectory_limits", True, f"smoothed trajectory inside the URDF limits - {ra.limit_margin_deg / 2:g} deg")
        dev_t, dev_p = math.degrees(traj.dev_time_rad), math.degrees(traj.dev_path_rad)
        if dev_t > ra.max_dev_deg or dev_p > ra.max_dev_deg:
            raise R.ReplayError(f"deviation from the recorded path too large: time-aligned {dev_t:.2f} deg, path {dev_p:.2f} deg > "
                                f"--max-dev-deg {ra.max_dev_deg:g}; lower --smooth-s or choose a slice that starts/ends at rest")
        self.check("deviation", True, f"time-aligned {dev_t:.2f} deg, path {dev_p:.2f} deg (refuse > {ra.max_dev_deg:g})")
        if real and traj.duration / ra.speed > self.target.limits["max_duration_s"]:
            raise R.ReplayError(f"the planned replay takes {traj.duration / ra.speed:.0f} s > the real target's max_duration_s "
                                f"{self.target.limits['max_duration_s']:g} s: choose a shorter slice")
        pv, pa = R.check_dynamics(traj, ra.speed, ra.max_vel, ra.max_acc)
        self.check("dynamics", True, f"peak velocity {pv.max():.3f} rad/s (<= {ra.max_vel:g}), peak acceleration {pa.max():.3f} rad/s^2 "
                                     f"(<= {ra.max_acc:g}) at --speed {ra.speed:g}")
        self.traj, self.pv, self.pa = traj, pv, pa
        self.info_lines = info.splitlines() + R.summary_lines(ra, traj, ra.speed, pv, pa, None, "checked against the live state at start")

    def event(self, with_preview: bool) -> dict:
        tr, ra = self.traj, self.rargs
        ev = {"target": self.target.name, "arm": self.a.arm, "source": self.src_info, "speed": ra.speed,
              "duration_s": float(tr.duration / ra.speed), "data_duration_s": tr.data_duration,
              "ease_in_s": tr.ramp_in, "ease_out_s": tr.ramp_out, "n_points": int(len(tr.tau)),
              "peak_vel": float(self.pv.max()), "peak_vel_per_joint": self.pv, "peak_acc": float(self.pa.max()),
              "peak_acc_per_joint": self.pa, "max_vel": ra.max_vel, "max_acc": ra.max_acc,
              "dev_time_deg": math.degrees(tr.dev_time_rad), "dev_path_deg": math.degrees(tr.dev_path_rad),
              "start_pose_deg": deg(tr.q[0]), "end_pose_deg": deg(tr.q[-1]), "checks": self.checks,
              "summary": self.info_lines}
        ev["real"] = not self.target.is_mock
        pc = path_check_placeholder(self.target)
        if pc is not None:
            ev["path_check"] = pc
        if with_preview:
            tt = np.linspace(0.0, tr.duration, min(PREVIEW_POINTS, max(2, int(tr.duration * 10))))
            ev["preview"] = {"t": tt / ra.speed, "q": R.hermite_eval(tr.tau, tr.q, tr.v, tt)}
            idx = np.unique(np.linspace(0, len(self.t) - 1, min(PREVIEW_POINTS, len(self.t))).astype(int))
            ev["recorded"] = {"t": (self.t[idx] - self.t[0]) / ra.speed, "q": self.q[idx]}
        return ev


def path_check_placeholder(tg: T.Target):
    """The path_check entry before anything was checked (plan only / plan event); None when no check is configured (mock without block)."""
    if tg.is_mock and tg.collision_check is None:
        return None
    c = tg.collision_check or {}
    return {"required": True if not tg.is_mock else bool(c.get("required")), "ok": None,
            "detail": "checked against the live robot when the job starts", "approach_max_deg": tg.limits["approach_max_deg"],
            "approach_deg": None, "checked_states": None, "service": c.get("service")}


def suggested_speed(msg: str):
    m = re.search(r"--speed ([0-9.]+) would pass", msg)
    return float(m.group(1)) if m else None


# ------------------------------------------------------------------------------------------------ record
class Record:
    def __init__(self, out: Path, base: dict):
        self.out, self.d, self.lock = out, base, threading.Lock()

    def write(self):
        with self.lock:
            tmp = self.out / "run.json.tmp"
            tmp.write_text(json.dumps(clean(self.d), indent=1))
            os.replace(tmp, self.out / "run.json")


class Confirmer:
    """Waits for `confirm` commands; the await event carries a fresh nonce that the command must echo."""

    def __init__(self, job):
        self.job = job

    def _wait(self, step: str, ctx: dict):
        j = self.job
        nonce = secrets.token_hex(8)
        live, start, diff = ctx.get("live"), ctx.get("start"), ctx.get("diff")
        if diff is None and live is not None and start is not None:
            diff = np.abs(np.asarray(live, dtype=float) - np.asarray(start, dtype=float))        # the approach / replay asks carry no diff
        max_diff_rad = ctx.get("max_diff_rad")
        if max_diff_rad is None and diff is not None:
            max_diff_rad = float(np.max(diff))
        max_diff_deg = math.degrees(max_diff_rad) if max_diff_rad is not None else None
        extra = {"live_deg": deg(live) if live is not None else None, "start_deg": deg(start) if start is not None else None,
                 "diff_deg": deg(diff) if diff is not None else None, "max_diff_deg": max_diff_deg, "source_info": j.describe()}
        # every value is named for what it is: the ctx "duration_s" is the APPROACH duration at step approach, the REPLAY duration otherwise
        if step == "confirm":
            extra.update(replay_duration_s=ctx.get("duration_s"), other_publishers=ctx.get("pubs"),
                         approach_needed=None if max_diff_deg is None else bool(max_diff_deg > R.APPROACH_TOL_DEG))
            if extra["approach_needed"] and live is not None and start is not None and j.approach_vel:
                try:                                           # the approach is planned after this question: same function, same live pose
                    extra["approach_estimate_s"] = float(R.approach_points(np.asarray(live, dtype=float), np.asarray(start, dtype=float), j.approach_vel)[0][-1])
                except Exception:                              # noqa: BLE001 - an estimate only
                    pass
        elif step == "approach":
            extra.update(approach_needed=True, approach_duration_s=ctx.get("duration_s"), peak_vel=ctx.get("peak_vel"), peak_acc=ctx.get("peak_acc"), max_joint_travel_deg=max_diff_deg)
        elif step == "replay":
            extra.update(replay_duration_s=ctx.get("duration_s"), remaining_distance_deg=max_diff_deg,
                         approach_needed=bool(j.approach_performed))
        j.log(f"[job] awaiting {step!r} (nonce {nonce})")
        if j.path_check is not None:
            extra["path_check"] = j.path_check
        j.proto.emit("await", step=step, nonce=nonce, arm=j.a.arm, target=j.target.name, real=j.real, **extra)
        while True:
            if j.abort_flag.is_set():
                raise R.Abort("aborted by the operator: nothing was sent", R.EXIT_INTERRUPTED)
            try:
                obj = j.cmdq.get(timeout=0.1)
            except queue.Empty:
                continue
            if obj.get("step") == step and obj.get("nonce") == nonce:
                j.log(f"[job] confirmed {step!r}")
                return True
            j.log(f"[job] ignored confirm {obj!r}: waiting for step {step!r} with nonce {nonce}")

    def confirm_start(self, ctx):
        self._wait("confirm", ctx)
        self.job.start_recorder()                              # before the approach
        return True

    def confirm_approach(self, ctx):
        return self._wait("approach", ctx)

    def confirm_replay(self, ctx):
        return self._wait("replay", ctx)


class PathHooks:
    """Engine hooks of a job without a guard (a mock target with a collision_check block): only the path check."""

    def __init__(self, job):
        self.job = job

    def check_path(self, run, label, uuid_text, tt, pos, vel):
        self.job.check_path_stage(run, label, tt, pos, vel)


class GuardHooks(PathHooks):
    """Engine hooks of a REAL target: path check, lease acquire (no `granted` = nothing is sent), heartbeat tick (a returned reason
    cancels the goal by its uuid) and the `released` report of the outcome."""

    def __init__(self, job):
        super().__init__(job)
        self.gen = None

    def acquire(self, run, label, uuid_text):
        lease = self.job.lease
        if lease is None:
            raise R.Abort(f"{label}: no connection to the motion guard: nothing sent", R.EXIT_REFUSED)
        try:
            self.gen = lease.acquire(self.job.a.arm, uuid_text, label)
        except GC.LeaseDenied as e:
            raise R.Abort(f"{label}: the motion guard denied the lease: {e.reason}: nothing sent", R.EXIT_REFUSED) from None
        self.job.log(f"[job] lease gen {self.gen} granted for {label} goal {uuid_text}")

    def tick(self, run, label, uuid_text, el_s, phase):
        lease = self.job.lease
        return lease.tick(phase, el_s) if lease is not None else "no connection to the motion guard"

    def before_send(self, run, label, uuid_text):
        """Directly before the send: a lease revoked since the acquire means the goal is not sent."""
        lease = self.job.lease
        return lease.tick("presend", 0.0) if lease is not None else "no connection to the motion guard"

    def released(self, run, label, uuid_text, res):
        gi = getattr(run, "goal_info", None) or {}
        src = res if isinstance(res, dict) else gi
        out = {"sent": bool(src.get("sent")), "acceptance_known": src.get("acceptance_known"),
               "terminal_status": src.get("terminal_status") if isinstance(res, dict) else None,
               "cancel_confirmed": src.get("cancel_confirmed") if isinstance(res, dict) else None,
               "standstill_verified": src.get("standstill_verified"), "stopped": bool(isinstance(res, dict) and res.get("reason")),
               "anomaly": bool(isinstance(res, dict) and res.get("anomaly")), "label": label, "goal_uuid": uuid_text}
        delivered = self.job.lease.release(self.gen, out) if self.job.lease is not None and self.gen is not None else False
        self.job.rec.d.setdefault("lease_outcomes", []).append({**out, "delivered": delivered, "gen": self.gen})
        self.job.log(f"[job] lease released ({label}): {out} delivered={delivered}")
        self.gen = None


class Job:
    def describe(self) -> dict:
        """What is being replayed, for the confirmation questions and the page."""
        a = self.a
        label = f"dataset {Path(a.dataset).name} episode {a.episode}" if a.dataset else f"run {Path(a.run).name}"
        return {"type": "dataset" if a.dataset else "run", "label": label, "signal": a.signal or ("state" if a.dataset else "measured"), "arm": a.arm, "start_s": a.start_s, "end_s": a.end_s,
                "speed": self.speed if self.speed is not None else (a.speed if a.speed is not None else 1.0)}

    def __init__(self, a, target: T.Target, proto: Proto):
        self.a, self.target, self.proto = a, target, proto
        self.speed = None                                      # the speed of the plan, set once it is built
        self.approach_vel = None                               # likewise (for the approach estimate of the first question)
        self.cmdq: queue.Queue = queue.Queue()
        self.abort_flag = threading.Event()
        self.done = threading.Event()
        self.out = Path(a.out) if a.out else None
        self.rec = None
        self.logfh = None
        self.csvfh = self.csvw = None
        self.t0 = time.monotonic()
        self.ref = None                                        # (label, tt, pos, vel) of the running goal
        self.last_csv = self.last_prog = -1.0
        self.goal_t0, self.totals, self.executed = {}, {}, {}
        self.approach, self.replay = {}, {}
        self.last_reason = None
        self.cancel_unconfirmed = None
        self.cancel_says_terminal = False
        self.approach_performed = False
        self.real = not target.is_mock
        self.path_check = path_check_placeholder(target)
        self.runner = None                                     # the engine's Runner (set in pre_goal)
        self.lease = None                                      # guard_client.LeaseClient (real target)
        self.pc_source = self.pc_client = None
        self.top = {"standstill_verified": None, "time_to_standstill_s": None, "travel_after_stop_deg": None,
                    "max_excursion_deg": None, "cancel_confirmed": None, "worst_plan_dev_deg": None}
        self.stand_unverified = None                           # text when a stop did not end in a verified standstill
        self.anomaly = None
        self.recorder = None
        self.recorder_grace = (5.0, 3.0)        # SIGINT grace, then SIGTERM grace (SIGKILL after)
        self.sample_error = None

    # ---------------------------------------------------------------- logging / record
    def log(self, s: str):
        if self.logfh:
            self.logfh.write(s + "\n")
        else:
            print(s, file=sys.stderr)

    def add_check(self, name, ok, detail, **extra):
        c = {"name": name, "ok": bool(ok), "detail": str(detail), **extra}
        self.rec.d["checks"].append(c)
        self.log(f"[check] {'OK  ' if ok else 'FAIL'} {name}: {detail}")
        return ok

    def finish(self, status: str, reason: str, code: int, extra: dict | None = None):
        self.done.set()
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            self.stop_recorder()
        except Exception as e:                                 # noqa: BLE001
            self.log(f"[job] recorder stop failed: {e}")
        if self.csvfh:
            try:
                self.csvfh.close(2.0)                          # bounded: a stuck disk cannot hold the result back
            except OSError:
                pass
        if self.rec is not None:
            d = self.rec.d
            d.update(status=status, reason=reason, exit_code=code, ended_iso=iso_now(), approach=self.approach, replay=self.replay)
            d.update(self.top_fields())
            d["dropped_samples"] = getattr(self.csvfh, "dropped", 0)
            d["dropped_log_lines"] = getattr(self.logfh, "dropped", 0)
            if self.path_check is not None:
                d["path_check"] = self.path_check
            if extra:
                d.update(extra)
            self.log(f"[job] result {status}: {reason}")
            try:
                self.rec.write()
            except OSError as e:
                self.log(f"[job] cannot write run.json: {e}")
        if self.logfh:
            try:
                self.logfh.flush(2.0)                              # an AsyncFile: wait (bounded) so that the log is complete when the result is seen
            except TypeError:
                self.logfh.flush()
        self.proto.emit("result", status=status, reason=reason, exit_code=code, run_dir=str(self.out) if self.out else None,
                        real=self.real, **{**self.top_fields(), **(extra or {})})
        self.proto.flush(3.0)
        return code

    def top_fields(self) -> dict:
        """Standstill / cancel fields of the run (also from the engine's goal_info when a goal ended without a goal_result)."""
        t = dict(self.top)
        gi = getattr(self.runner, "goal_info", None) or {}
        if t["standstill_verified"] is None and gi.get("standstill_verified") is not None:
            for k in ("standstill_verified", "time_to_standstill_s", "travel_after_stop_deg", "max_excursion_deg"):
                t[k] = gi.get(k)
        return t

    # ---------------------------------------------------------------- recorder
    @staticmethod
    def configured_cameras(argv) -> dict:
        """{NAME: TOPIC} of the ``--camera NAME=TOPIC`` arguments of a recorder argv (what the target promises to record)."""
        out, toks = {}, list(argv or [])
        for i, t in enumerate(toks):
            spec = toks[i + 1] if t == "--camera" and i + 1 < len(toks) else (t[len("--camera="):] if t.startswith("--camera=") else None)
            if spec and "=" in spec:
                n, _, topic = spec.partition("=")
                out[n] = topic
        return out

    def camera_warnings(self, videos: dict, summary: dict | None, why_none: str = "") -> list:
        """A run-record warning for every configured camera that has no video (reason from the recorder's own summary when it wrote one)."""
        cams = (summary or {}).get("cameras") if isinstance((summary or {}).get("cameras"), dict) else {}
        out = []
        for n, topic in self.configured_cameras(self.target.recorder).items():
            if n in videos:
                continue
            c = cams.get(n) if isinstance(cams.get(n), dict) else {}
            reason = c.get("reason") or why_none or "the recorder wrote no summary for it"
            out.append(f"camera {n} ({topic}): no video was saved - {reason}")
        return out

    def start_recorder(self):
        argv = self.target.recorder
        if not argv or self.recorder is not None:
            return
        argv = [x.replace("{out_dir}", str(self.out)) for x in argv]
        try:
            env = T.env_for(self.target)
            root = str(Path(__file__).resolve().parents[2])                 # tools/vla_hub: `python3 -m vla_hub.robot.camera_recorder` works from any cwd
            env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            self.recorder = GroupProcess(argv, env, cwd=str(self.out), log_path=str(self.out / "recorder.log"))
            pid = self.recorder.start()
            self.rec.d["recorder"] = {"argv": argv, "pid": pid, "pgid": self.recorder.pgid}
            self.log(f"[job] recorder started pid/pgid {pid}: {argv}")
            if any(a == "vla_hub.robot.camera_recorder" for a in argv):
                self.wait_recorder_ready()
        except OSError as e:
            self.recorder = None
            self.rec.d.setdefault("warnings", []).append(f"recorder failed to start: {e}")
            self.rec.d.setdefault("warnings", []).extend(self.camera_warnings({}, None, f"the recorder did not start ({e})"))
            self.log(f"[job] WARNING recorder failed to start: {e}")
        self.rec.write()

    RECORDER_READY_MARKER = "camera_recorder: recording"

    def wait_recorder_ready(self, timeout_s: float = 8.0, settle_s: float = 0.5):
        """The hub's own camera recorder starts a python / DDS participant (a burst of CPU and discovery traffic): wait (bounded) until it
        reports that it records, so that this burst is over BEFORE the approach lease (guard evidence is only 0.3 s old at most).  A
        recorder that exits or never reports only costs the timeout."""
        rp = self.recorder
        end = time.monotonic() + timeout_s
        while rp is not None and time.monotonic() < end and rp.alive():
            if any(self.RECORDER_READY_MARKER in l for l in list(rp.tail)):
                time.sleep(settle_s)
                self.log("[job] recorder ready")
                return True
            time.sleep(0.05)
        self.log("[job] WARNING recorder not ready within the wait (continuing)")
        return False

    def stop_recorder(self):
        rp, self.recorder = self.recorder, None
        if rp is None:
            return
        gone = rp.shutdown(int_grace=self.recorder_grace[0], term_grace=self.recorder_grace[1])
        vids = sorted(p for p in self.out.rglob("*.mp4"))
        self.rec.d["files"]["videos"] = {p.stem: str(p.relative_to(self.out)) for p in vids}
        self.rec.d["recorder"]["returncode"] = rp.returncode
        self.rec.d["recorder"]["group_gone"] = gone
        if not gone:
            self.rec.d.setdefault("warnings", []).append("recorder process group did not exit after SIGINT/SIGTERM/SIGKILL")
        summary = None
        try:
            summary = json.loads((self.out / "recorder_summary.json").read_text())
            if isinstance(summary, dict) and isinstance(summary.get("cameras"), dict):
                self.rec.d["recorder"]["cameras"] = summary["cameras"]
            else:
                summary = None
        except (OSError, ValueError):
            summary = None
        why = "" if summary else ("the recorder wrote no summary (it was killed or crashed)" if not gone or rp.returncode not in (0, None) else "")
        self.rec.d.setdefault("warnings", []).extend(self.camera_warnings(self.rec.d["files"]["videos"], summary, why))
        self.log(f"[job] recorder stopped (group gone: {gone}), videos {[p.name for p in vids]}")

    # ---------------------------------------------------------------- R.execute hooks
    def on_event(self, name: str, d: dict):
        if name == "goal":
            self.ref = (d["label"], d["tt"], d["pos"], d["vel"])
            self.goal_t0[d["label"]] = time.monotonic() - self.t0
            self.totals[d["label"]] = float(d["total"])
            self.executed[d["label"]] = 0.0
        elif name == "sample":
            try:
                self._sample(d)
            except Exception as e:                             # noqa: BLE001 - never let logging break a running goal
                if self.sample_error is None:
                    self.sample_error = repr(e)
                    self.log(f"[job] sample handler error (further ones suppressed): {e!r}")
        elif name == "goal_result":
            label = d["label"]
            planned = self.totals.get(label)
            executed = planned if d.get("status") == 4 and planned is not None else min(self.executed.get(label, 0.0), planned) if planned is not None else self.executed.get(label, 0.0)
            # duration_s = time actually executed; planned_duration_s = what the goal was planned to take (they differ for a stopped job)
            info = {"duration_s": executed, "executed_s": executed, "planned_duration_s": planned, "status": d.get("status"), "error_code": d.get("code"), "error_string": d.get("text"),
                    "worst_track_err_deg": d.get("worst_err_deg"), "cancel_reason": d.get("reason"),
                    "cancel_confirmed": d.get("cancel_confirmed"), "goal_uuid": d.get("goal_uuid"), "sent": d.get("sent"),
                    "acceptance_known": d.get("acceptance_known"), "terminal_status": d.get("terminal_status"),
                    "worst_plan_dev_deg": d.get("worst_plan_dev_deg"), "anomaly": d.get("anomaly"),
                    **{k: d.get(k) for k in ("standstill_verified", "time_to_standstill_s", "max_excursion_deg", "travel_after_stop_deg",
                                             "still_window_s", "standstill_detail")}}
            wd = d.get("worst_plan_dev_deg")
            if isinstance(wd, (int, float)):
                self.top["worst_plan_dev_deg"] = max(wd, self.top["worst_plan_dev_deg"] or 0.0)
            if d.get("reason"):                               # a goal that ended with a stop: its numbers are the run's
                self.top.update(cancel_confirmed=d.get("cancel_confirmed"), **{k: d.get(k) for k in (
                    "standstill_verified", "time_to_standstill_s", "max_excursion_deg", "travel_after_stop_deg")})
                if d.get("sent", True) and d.get("standstill_verified") is not True:
                    self.stand_unverified = f"{label}: {d.get('standstill_detail') or 'no verification result'}"
            if d.get("anomaly"):
                self.anomaly = f"{label}: {d['anomaly']}"
            (self.approach if label == "approach" else self.replay).update(info)
            if d.get("reason"):
                self.last_reason = d["reason"]
            if d.get("cancel_confirmed") is False:           # a stop / cancel was requested but the goal was not seen to end
                self.cancel_unconfirmed = f"{label}: {d.get('reason')}"
                self.cancel_says_terminal = bool(d.get("cancel_says_terminal"))
                (self.approach if label == "approach" else self.replay)["cancel_says_terminal"] = self.cancel_says_terminal
        elif name == "approach_done":
            self.approach_performed = True
            self.approach.update(performed=True, arrival_err_deg=math.degrees(d["arrival_err_rad"]), planned_duration_s=d["duration_s"])
        elif name == "replay_done":
            self.replay.update(final_err_deg=math.degrees(d["final_err_rad"]))

    def _sample(self, d: dict):
        now = time.monotonic()
        label, el, q = d["label"], d["t"], d["q"]
        if isinstance(el, (int, float)) and math.isfinite(el):
            self.executed[label] = max(self.executed.get(label, 0.0), float(el))
        err = None if d["track_err_rad"] is None else math.degrees(d["track_err_rad"])
        if now - self.last_csv >= CSV_PERIOD_S and self.ref is not None and self.csvw is not None:
            _, tt, pos, vel = self.ref
            c = R.hermite_eval(tt, pos, vel, np.array([min(max(el, 0.0), float(tt[-1]))]))[0]
            self.csvw.writerow([f"{now - self.t0:.4f}", label, *[f"{x:.6f}" for x in q], *[f"{x:.6f}" for x in c],
                                "" if err is None else f"{err:.4f}"])
            self.last_csv = now
        if now - self.last_prog >= PROGRESS_PERIOD_S:
            self.proto.emit("progress", phase=label, t=el, total=d["total"], track_err_deg=err, q=q)
            self.last_prog = now

    # ---------------------------------------------------------------- stdin
    def stdin_loop(self):
        try:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    self.log(f"[job] ignored garbage on stdin: {line[:80]!r}")
                    continue
                cmd = obj.get("cmd") if isinstance(obj, dict) else None
                if cmd == "confirm":
                    self.cmdq.put(obj)
                elif cmd == "abort":
                    self.request_abort("abort command")
                else:
                    self.log(f"[job] ignored unknown command {obj!r}")
        except (OSError, ValueError):
            pass
        self.request_abort("stdin closed")

    def request_abort(self, why: str):
        if self.done.is_set() or self.abort_flag.is_set():
            return
        self.abort_flag.set()                                  # G5: latch and signal FIRST, log after (the log never delays an abort)
        os.kill(os.getpid(), signal.SIGINT)                    # same path as Ctrl-C: cancels a running goal, else stops waiting
        self.log(f"[job] abort requested ({why})")

    # ---------------------------------------------------------------- path checks (collision service, approach distance)
    def path_check_active(self) -> bool:
        return self.path_check is not None

    def _pc_progress(self, label):
        last = [0.0]

        def f(done, total):
            now = time.monotonic()
            if now - last[0] >= 0.5:
                last[0] = now
                self.proto.emit("path_check_progress", label=label, checked=done, total=total)
        return f

    def check_path_stage(self, run, label: str, tt, pos, vel):
        """One path check (approach or replay); raises R.Abort(EXIT_REFUSED) naming the time / joints / contacts.  Updates self.path_check."""
        tg, pc = self.target, self.path_check
        if pc is None:
            return
        cfg = tg.collision_check or T.DEFAULT_COLLISION
        pos = np.asarray(pos, float)
        live = pos[0]
        start = pos[-1]
        if label == "approach":
            dq = np.abs(start - live)
            pc["approach_deg"] = deg(dq)
            if math.degrees(float(dq.max())) > tg.limits["approach_max_deg"]:
                pc.update(ok=False, detail=f"approach: the live pose is {math.degrees(float(dq.max())):.1f} deg (max joint) from the start "
                                           f"pose, limit {tg.limits['approach_max_deg']:g} deg: move the arm closer first")
                raise R.Abort(pc["detail"], R.EXIT_REFUSED)
        if self.pc_client is None:
            pc.update(ok=False, detail="no collision client (internal)")
            raise R.Abort(pc["detail"], R.EXIT_REFUSED)
        try:
            r = PC.run_path_check(label, tt, pos, vel, step_deg=float(cfg["step_deg"]), group=tg.arms[self.a.arm].planning_group or self.a.arm,
                                  arm_names=list(tg.arms[self.a.arm].joint_names), source=self.pc_source, client=self.pc_client,
                                  spin=run.spin, progress=self._pc_progress(label),
                                  needed=[j for sp in tg.arms.values() for j in sp.joint_names],
                                  canary=(cfg.get("canary") or {}).get(self.a.arm))
        except PC.PathCheckError as e:
            pc.update(ok=False, detail=str(e))
            self.log(f"[check] FAIL path_check {label}: {e}")
            if not cfg.get("required", True) and "not available" in str(e):
                pc.update(detail=f"{e} (not required: continuing without the collision check)")
                return
            raise R.Abort(str(e), R.EXIT_REFUSED) from None
        stages = pc.setdefault("stages", {})
        stages[label] = {"ok": True, "checked_states": r["checked_states"], "detail": r["detail"], "joints_sent": r["joints_sent"],
                         "other_arm_deg": r["other_arm_deg"]}       # the other arm's pose used (re-read at every gate)
        pc["joints_sent"], pc["other_arm_deg"] = r["joints_sent"], r["other_arm_deg"]
        pc.update(ok=all(v["ok"] for v in stages.values()), checked_states=sum(v["checked_states"] for v in stages.values()),
                  detail="; ".join(v["detail"] for v in stages.values()))
        self.log(f"[check] OK   path_check {label}: {r['detail']}")

    def early_path_checks(self, run, live):
        """Before the first confirmation: the approach and the replay path, so that the operator is refused before anything is asked."""
        if self.path_check is None:
            return
        ra, plan, tg = self.plan_ref.rargs, self.plan_ref, self.target
        start = plan.traj.q[0]
        dq = np.abs(np.asarray(live) - start)
        self.path_check["approach_deg"] = deg(dq)
        if math.degrees(float(dq.max())) > R.APPROACH_TOL_DEG:
            at, ap, av, _ = R.approach_points(np.asarray(live, float), start, ra.approach_vel)
            self.check_path_stage(run, "approach", at, ap, av)
        tt, pos, vel = R.scaled_points(plan.traj, ra.speed)
        self.check_path_stage(run, "replay", tt, pos, vel)

    # ---------------------------------------------------------------- the motion path
    def run_motion(self, plan: Plan) -> int:
        a, tg = self.a, self.target
        self.plan_ref = plan
        probs = T.motion_problems(tg)
        self.add_check("env_ros_domain_id", os.environ.get("ROS_DOMAIN_ID") == str(tg.ros_domain_id),
                       f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID')!r}, target {tg.name} needs {tg.ros_domain_id}")
        self.add_check("env_ros_localhost_only", os.environ.get("ROS_LOCALHOST_ONLY") == str(tg.ros_localhost_only),
                       f"ROS_LOCALHOST_ONLY={os.environ.get('ROS_LOCALHOST_ONLY')!r}, target {tg.name} needs {tg.ros_localhost_only}")
        self.add_check("target_allows_motion", tg.allow_motion, f"allow_motion={tg.allow_motion}")
        self.add_check("domain_not_real_for_mock", not (tg.is_mock and tg.ros_domain_id == T.REAL_DOMAIN),
                       f"mock target on domain {tg.ros_domain_id} (real robot domain {T.REAL_DOMAIN})")
        secret = os.environ.pop(GUARD_SECRET_ENV, None)           # never inherited by a child (recorder), never logged
        if self.real:
            self.add_check("target_real_ready", tg.real_ready, "; ".join(tg.real_problems()) or "every real key is configured")
            self.add_check("guard_secret", bool(secret), "the manager gave this job the per-job guard secret" if secret else
                           f"{GUARD_SECRET_ENV} is not set: a real job is started by the manager only")
        if probs or any(not c["ok"] for c in self.rec.d["checks"]):
            return self.finish("refused", "; ".join(probs) or "static checks failed", R.EXIT_REFUSED)

        spec = tg.arms[a.arm]
        names = list(spec.joint_names)
        cm = tg.controller_manager
        hooks = GuardHooks(self) if self.real else (PathHooks(self) if self.path_check is not None else None)

        def pre_goal(run):
            self.runner = run
            fails = []
            comps, err = H.query_hardware(run.node, run.spin, a.hw_timeout, f"{cm}/list_hardware_components")
            if err:
                self.add_check("hardware_components", False, err)
                fails.append(err)
            else:
                ev = H.evaluate_hardware(comps, names, tg.expected_hardware)
                self.rec.d["hardware"] = {"expected": tg.expected_hardware, "service": f"{cm}/list_hardware_components", "components": comps,
                                          "owners": ev["owners"], "scope": ev["scope"]}
                self.add_check("hardware_components", ev["ok"], ev["detail"])
                if not ev["ok"]:
                    fails.append(ev["detail"])
                elif self.real and ev["owners"] != [spec.hardware_component]:
                    d = f"the joints are owned by {ev['owners']}, expected [{spec.hardware_component!r}]"
                    self.add_check("hardware_component_name", False, d)
                    fails.append(d)
            ok = run.client.wait_for_server(timeout_sec=5.0)
            self.add_check("action_server", ok, f"{spec.action} " + ("available" if ok else "NOT available"))
            if not ok:
                fails.append("action server not available")
            live = None
            try:
                live = run.wait_state(a.hw_timeout)
                self.add_check("joint_states_fresh", True, f"{spec.state_topic}: all {a.arm} joints fresh ({run.state_age() * 1000:.0f} ms old)")
            except R.Abort as e:
                first = str(e).splitlines()[0]
                self.add_check("joint_states_fresh", False, first)
                fails.append(first)
            if self.real and not fails:
                try:
                    ns = run.node.get_namespace().rstrip("/")
                    node_name = f"{ns}/{run.node.get_name()}"
                    self.lease = GC.LeaseClient(GC.guard_socket(tg.name), secret, os.getpid(), node_name)
                    self.lease.connect()
                    self.add_check("guard_connected", True, f"lease guard of {tg.name} accepted the hello as {node_name}")
                except GC.LeaseError as e:
                    self.add_check("guard_connected", False, str(e))
                    fails.append(f"guard: {e}")
            if self.path_check is not None and not fails:
                cfg = tg.collision_check or T.DEFAULT_COLLISION
                self.pc_source = PC.StateSource(run.node, spec.state_topic, run.spin)
                self.pc_client = PC.MoveItClient(run.node, cfg["service"], run.spin)
            self.rec.write()
            if fails:
                raise R.Abort("pre-motion check failed: " + "; ".join(fails), R.EXIT_REFUSED)
            if self.path_check is not None:
                try:
                    self.early_path_checks(run, live)
                finally:
                    self.add_check("path_check", bool(self.path_check.get("ok")), self.path_check.get("detail"))
                    self.rec.d["path_check"] = self.path_check
                    self.rec.write()

        threading.Thread(target=self.stdin_loop, name="stdin", daemon=True).start()
        code = None
        try:
            code = R.execute(plan.rargs, plan.traj, plan.pv, plan.pa, confirm=Confirmer(self), on_event=self.on_event, pre_goal=pre_goal,
                             hooks=hooks)
            msg = None
        except R.Abort as e:
            code, msg = e.code, str(e)
        except KeyboardInterrupt:
            code, msg = R.EXIT_INTERRUPTED, "interrupted"
        finally:
            if self.lease is not None:
                self.lease.close()
        return self.map_result(code, msg)

    def map_result(self, code, msg):
        """Exit code of replay_episode.execute() -> run status.  `stopped` only when the cancel was confirmed AND the standstill was
        verified; anything else after a stop is `failed` with an E-STOP hint.  A SUCCEEDED but anomalous goal is `failed`."""
        if code == 0:
            return self.finish("completed", "replay finished", 0)
        if self.cancel_unconfirmed:                          # never `stopped` when the stop was not confirmed
            self.rec.d["cancel_confirmed"] = False
            self.top["cancel_confirmed"] = False
            if self.cancel_says_terminal:
                return self.finish("failed", f"stop requested ({self.cancel_unconfirmed}): the controller says the goal had already ended "
                                             "(cancel answered ERROR_GOAL_TERMINATED) but its result did not arrive, so the outcome is not "
                                             "confirmed; check the arm, E-STOP if it moves", R.EXIT_FAILED,
                                   {"cancel_confirmed": False, "cancel_says_terminal": True})
            return self.finish("failed", f"stop requested ({self.cancel_unconfirmed}) but NOT confirmed: the goal may still be running; "
                                         "E-STOP if the arm moves", R.EXIT_FAILED, {"cancel_confirmed": False})
        if self.stand_unverified:
            return self.finish("failed", f"the goal was stopped but the standstill was NOT verified ({self.stand_unverified}): use the "
                                         "E-STOP if the arm moves", R.EXIT_FAILED)
        if self.anomaly:
            return self.finish("failed", f"NOT a success: {self.anomaly}", R.EXIT_FAILED)
        if code == R.EXIT_INTERRUPTED:
            why = "aborted by the operator (abort command or stdin closed)" if self.abort_flag.is_set() else "stopped by a signal"
            return self.finish("stopped", msg or self.last_reason or why, code)
        if code == R.EXIT_REFUSED:
            return self.finish("refused", msg or "refused", code)
        if code == R.EXIT_FAILED and msg and ("E-STOP" in msg or "acceptance unknown" in msg):
            return self.finish("failed", msg, code)
        return self.finish("failed", msg or self.last_reason or f"replay_episode exit code {code}", code)


# ------------------------------------------------------------------------------------------------ main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--targets-config", default=str(T.DEFAULT_CONFIG))
    ap.add_argument("--arm", required=True, choices=list(T.ARMS))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="LeRobot dataset directory")
    src.add_argument("--run", help="inference run directory (queries.jsonl) or vla_hub run record")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--signal", default=None, help="dataset: state|action (default state); run: measured|commanded (default measured)")
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--end-s", type=float, default=None)
    for flag, typ in LIMIT_FLAGS.items():
        ap.add_argument(flag, type=typ, default=None)
    ap.add_argument("--allow-faster", action="store_true")
    ap.add_argument("--hw-timeout", type=float, default=5.0, help="timeout of the hardware / joint-state pre-checks [s]")
    ap.add_argument("--out", default=None, help="run record directory (required unless --plan-only)")
    ap.add_argument("--plan-only", action="store_true")
    return ap


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def main(argv=None) -> int:
    proto = Proto(os.fdopen(os.dup(1), "w", buffering=1))
    sys.stdout = Tee(sys.stderr)                               # until the log file exists: nothing but protocol on fd 1
    try:
        return _main(argv, proto)
    finally:
        proto.flush(3.0)                                       # the writer thread is a daemon: the last lines must be out before exit


def _main(argv, proto) -> int:
    a = build_parser().parse_args(argv)
    a.signal = a.signal or ("state" if a.dataset else "measured")
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, _raise_interrupt)
    job = None
    try:
        targets = T.load_targets(a.targets_config)
        tg = T.get_target(targets, a.target)
        if a.arm not in tg.arms:
            raise T.TargetError(f"target {tg.name} has no arm {a.arm}")
        if a.dataset and a.signal not in ("state", "action"):
            raise T.TargetError("--signal for a dataset must be state or action")
        if a.run and a.signal not in S.SIGNALS:
            raise T.TargetError("--signal for a run must be measured or commanded")
    except (T.TargetError, OSError) as e:
        proto.emit("result", status="refused", reason=str(e), exit_code=R.EXIT_REFUSED)
        return R.EXIT_REFUSED
    job = Job(a, tg, proto)
    if a.plan_only:
        return plan_only(job)
    if not a.out:
        proto.emit("result", status="refused", reason="--out is required for a motion job", exit_code=R.EXIT_REFUSED)
        return R.EXIT_REFUSED
    out = Path(a.out)
    try:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"{out} exists and is not empty")
        out.mkdir(parents=True, exist_ok=True)
        job.logfh = AsyncFile(out / "log.txt", "a", droppable=False)          # G5: never blocks the engine loop / the abort path
    except OSError as e:
        proto.emit("result", status="refused", reason=f"run directory: {e}", exit_code=R.EXIT_REFUSED)
        return R.EXIT_REFUSED
    sys.stdout = Tee(job.logfh)
    src = ({"type": "dataset", "dataset_path": str(Path(a.dataset).expanduser()), "episode": a.episode, "signal": a.signal}
           if a.dataset else {"type": "run", "run_path": str(Path(a.run).expanduser()), "signal": a.signal})
    job.rec = Record(out, {"schema": SCHEMA, "id": out.name, "kind": "replay", "target": tg.name, "hardware": {}, "arm": a.arm,
                           "source": src, "params": {k: v for k, v in vars(a).items() if k in
                                                     {f[2:].replace("-", "_") for f in LIMIT_FLAGS} | {"start_s", "end_s", "allow_faster"}},
                           "checks": [], "started_iso": iso_now(), "ended_iso": None, "status": "running", "reason": None,
                           "exit_code": None, "approach": {}, "replay": {}, "pid": os.getpid(),
                           "files": {"joint_log": "joints.csv", "log": "log.txt", "videos": {}}})
    job.rec.write()
    job.csvfh = AsyncFile(out / "joints.csv", "w", maxsize=3000, droppable=True)   # header always; rows only while a goal runs; samples may drop
    job.csvw = csv.writer(job.csvfh)
    job.csvw.writerow(["t_s", "phase", *[f"q{i}" for i in range(1, 7)], *[f"c{i}" for i in range(1, 7)], "track_err_deg"])
    job.log(f"[job] {iso_now()} target {tg.name} arm {a.arm} source {src} ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID')!r} "
            f"ROS_LOCALHOST_ONLY={os.environ.get('ROS_LOCALHOST_ONLY')!r}")
    try:
        plan = Plan(a, tg)
        try:
            plan.build()
        except (R.PlanError, S.RunSourceError, ValueError, OSError, KeyError) as e:
            job.rec.d["checks"] += plan.checks + [{"name": "plan", "ok": False, "detail": str(e)}]
            return job.finish("refused", str(e), R.EXIT_REFUSED, {"suggested_speed": suggested_speed(str(e))})
        job.rec.d["checks"] += plan.checks
        ra = plan.rargs
        job.speed = ra.speed
        job.approach_vel = ra.approach_vel
        job.rec.d["params"].update({k: getattr(ra, k) for k in ("speed", "max_vel", "max_acc", "smooth_s", "rate_hz", "max_dev_deg",
                                                              "limit_margin_deg", "max_jump_deg", "approach_vel", "arrival_wait_s",
                                                              "max_track_err_deg", "stale_cancel_s", "state_wait", "allow_faster")})
        job.rec.d["plan"] = {k: v for k, v in plan.event(False).items() if k not in ("checks", "summary")}
        proto.emit("plan", **plan.event(False))
        for line in plan.info_lines:
            print(line)
        return job.run_motion(plan)
    except KeyboardInterrupt:
        return job.finish("stopped", "interrupted", R.EXIT_INTERRUPTED)
    except Exception as e:                                     # noqa: BLE001 - always end with a result event and a record
        import traceback
        job.log(traceback.format_exc())
        return job.finish("failed", f"{type(e).__name__}: {e}", R.EXIT_FAILED)


def plan_only(job: Job) -> int:
    proto, tg, a = job.proto, job.target, job.a
    plan = Plan(a, tg)
    try:
        plan.build()
    except (R.PlanError, S.RunSourceError, ValueError, OSError, KeyError) as e:
        proto.emit("result", status="refused", reason=str(e), exit_code=R.EXIT_REFUSED, suggested_speed=suggested_speed(str(e)),
                   checks=plan.checks + [{"name": "plan", "ok": False, "detail": str(e)}])
        return R.EXIT_REFUSED
    except KeyboardInterrupt:
        proto.emit("result", status="stopped", reason="interrupted", exit_code=R.EXIT_INTERRUPTED)
        return R.EXIT_INTERRUPTED
    ev = plan.event(True)
    ev["motion_allowed"] = tg.allow_motion
    proto.emit("plan", **ev)
    proto.emit("result", status="completed", reason="plan only: nothing was sent", exit_code=0, plan_only=True)
    assert "rclpy" not in sys.modules, "plan-only must not import ROS"
    return 0


if __name__ == "__main__":
    sys.exit(main())
