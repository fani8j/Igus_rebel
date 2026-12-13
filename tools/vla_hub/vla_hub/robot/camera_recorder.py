"""Camera video recorder of a replay run (round 5, PART 2).  Started by the replay job beside the replay (``targets.yaml`` ``recorder:``):

    python3 -m vla_hub.robot.camera_recorder --out RUN_DIR --camera NAME=TOPIC [--camera ...] [--fps 15]

It subscribes READ-ONLY (sensor-data QoS) to sensor_msgs/CompressedImage topics and writes ``RUN_DIR/<NAME>.mp4`` (H.264, yuv420p,
plays in a browser) plus ``RUN_DIR/<NAME>.json`` (frame counts, first / last reception time and header stamp, measured fps) per camera
and ``RUN_DIR/recorder_summary.json`` (``{"cameras": {NAME: {"frames": N, "reason": ...}}}``).  It publishes nothing and creates no
services; it never talks to a controller, so it cannot delay or block the replay (a separate process: a slow disk or encoder only
makes it drop frames of its own).

Video path: the JPEG bytes of a message go STRAIGHT into one ``nice -n 19 ffmpeg`` child per camera (``-preset ultrafast``, one thread;
Python never decodes or encodes an image).  Timing: the video plays at REAL speed.  Every frame is placed on a fixed grid of
1/fps seconds from the RECEPTION time of the first frame: a frame that lands in a grid slot already used (the camera is faster than
--fps; a frame at most half a slot early takes the next slot) is dropped; a gap (the camera was slow / stalled) is filled by repeating the previous frame, so the video time equals the
reception time.  A camera that never delivers produces no mp4 and is named in the summary (``frames: 0`` + reason); a camera that
stops delivering is reported there too (``stopped_delivering``).

When the process that started the recorder (the replay job) disappears (killed), the recorder stops itself the same way.

SIGINT / SIGTERM: the subscriptions stop, the queues are drained, the pipes are closed, ffmpeg gets a bounded time to finish the file
(well inside the 5 s the replay job gives it), the summary is written and the exit code is 0.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_FPS = 15.0
STALL_S = 3.0                    # a camera silent for this long (relative to the end of the recording) is reported as stopped delivering
QUEUE_MAX = 64                   # frames waiting for the ffmpeg pipe per camera; beyond that a frame is dropped (and counted)
MAX_FILL_S = 60.0                # a gap is filled with repeated frames up to this long (longer gaps are capped and counted)
EARLY_SLACK = 0.5               # a frame may be placed this many slots ahead of its reception time (see Pacer.decide)
STOP_BUDGET_S = 3.5              # total time the recorder needs after the stop signal (the job's SIGINT grace is 5 s)
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
JPEG_SOI = b"\xff\xd8"


def parse_camera(spec: str) -> tuple:
    """'NAME=TOPIC' -> (name, topic); ValueError on anything else."""
    name, sep, topic = spec.partition("=")
    if not sep or not NAME_RE.match(name) or not topic.startswith("/") or len(topic) < 2 or any(c.isspace() for c in topic):
        raise ValueError(f"bad --camera {spec!r}: expected NAME=/topic with NAME made of letters, digits, _ and -")
    return name, topic


def is_jpeg(fmt: str, data: bytes) -> bool:
    """A CompressedImage that carries a JPEG: the format says jpeg, or the data starts with the JPEG marker."""
    return bool(data[:2] == JPEG_SOI or "jpeg" in (fmt or "").lower() or "jpg" in (fmt or "").lower()) and len(data) > 4


# ------------------------------------------------------------------------------------------------ frame pacing (pure, no ROS, no ffmpeg)
class Pacer:
    """Places received frames on the grid  slot = floor((t_rx - t_first) * fps).  ``decide`` says what to do with a frame, ``commit`` records
    that it was queued (so a frame that could not be queued leaves the grid untouched and the next frame fills the gap)."""

    def __init__(self, fps: float, max_fill_s: float = MAX_FILL_S):
        if not fps > 0:
            raise ValueError("fps must be > 0")
        self.fps = float(fps)
        self.max_fill = max(1, int(max_fill_s * fps))
        self.t0 = None
        self.last_slot = -1
        self.capped = 0

    def decide(self, t_rx: float):
        """-> None (drop) or (slot, fill) with `fill` = how many times to repeat the PREVIOUS frame before this one (0 for the first frame
        and for the next slot).  A frame normally takes the slot of its reception time; when that slot is already used it takes the NEXT
        one if it is at most EARLY_SLACK of a slot ahead of schedule (so a camera at the video rate with jitter loses nothing and
        repeats nothing), otherwise it is dropped (the camera is faster than --fps)."""
        if self.t0 is None:
            return 0, 0
        pos = (t_rx - self.t0) * self.fps
        slot = int(pos + 1e-9)
        if slot <= self.last_slot:
            if pos + 1e-9 >= self.last_slot + 1 - EARLY_SLACK:
                slot = self.last_slot + 1
            else:
                return None
        fill = slot - self.last_slot - 1
        if fill > self.max_fill:
            fill = self.max_fill
        return slot, fill

    def commit(self, t_rx: float, slot: int, fill: int) -> int:
        """Record that the frame was queued; returns the grid slot it now occupies."""
        if self.t0 is None:
            self.t0, self.last_slot = t_rx, 0
            return 0
        self.last_slot += 1 + fill
        skipped = slot - self.last_slot                    # > 0 only when the fill was capped: shift the grid so that it stays aligned
        if skipped > 0:
            self.t0 += skipped / self.fps
            self.capped += 1
        return self.last_slot


class Stats:
    """The numbers of one camera (also the content of <NAME>.json)."""

    def __init__(self, name, topic, fps):
        self.name, self.topic, self.fps = name, topic, fps
        self.received = 0                  # messages that arrived (any content)
        self.not_jpeg = 0                  # arrived but not a JPEG (not recorded)
        self.written = 0                   # distinct frames handed to ffmpeg
        self.repeated = 0                  # grid slots filled by repeating the previous frame (gaps)
        self.dropped_rate = 0              # dropped: faster than --fps
        self.dropped_backlog = 0           # dropped: the ffmpeg pipe could not keep up (queue full)
        self.first_rx = self.last_rx = None            # wall-clock reception times (time.time())
        self.first_stamp = self.last_stamp = None      # header stamps [s]
        self.first_mono = self.last_mono = None
        self.max_gap_s = 0.0

    def as_dict(self) -> dict:
        span = (self.last_rx - self.first_rx) if (self.first_rx is not None and self.last_rx is not None) else None
        return {"name": self.name, "topic": self.topic, "video_fps": self.fps, "frames_received": self.received, "frames_not_jpeg": self.not_jpeg,
                "frames_written": self.written, "frames_repeated": self.repeated, "frames_dropped_rate": self.dropped_rate,
                "frames_dropped_backlog": self.dropped_backlog, "first_rx_time": self.first_rx, "last_rx_time": self.last_rx,
                "first_header_stamp": self.first_stamp, "last_header_stamp": self.last_stamp, "rx_span_s": span,
                "measured_fps": ((self.received - self.not_jpeg - 1) / span) if span and span > 0 else None,
                "max_gap_s": self.max_gap_s}


# ------------------------------------------------------------------------------------------------ one camera
def ffmpeg_argv(out_mp4: str, fps: float, ffmpeg: str = "ffmpeg", nice: bool = True) -> list:
    argv = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-threads", "1", "-f", "image2pipe", "-framerate", f"{fps:g}", "-c:v", "mjpeg", "-i", "-",
            "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-filter_threads", "1",
            "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-crf", "23", "-pix_fmt", "yuv420p",
            "-r", f"{fps:g}", "-movflags", "+faststart", out_mp4]
    if nice and shutil.which("nice"):
        argv = ["nice", "-n", "19", *argv]
    return argv


class Camera:
    """One camera: pacing in ``offer`` (called from the ROS callback: never blocks), a writer thread feeding the ffmpeg pipe.  ffmpeg is
    started with the FIRST frame, so a camera that never delivers leaves no file.  ``sink_factory(path, fps)`` -> object with
    write(bytes) / close() / wait(timeout) -> returncode|None / kill() (tests inject a fake; the default starts ffmpeg)."""

    def __init__(self, name, topic, out_dir: Path, fps, sink_factory=None, max_fill_s: float = MAX_FILL_S):
        self.name, self.topic, self.out_dir, self.fps = name, topic, Path(out_dir), fps
        self.mp4 = self.out_dir / f"{name}.mp4"
        self.pacer = Pacer(fps, max_fill_s)
        self.st = Stats(name, topic, fps)
        self.sink_factory = sink_factory or FfmpegSink.start
        self.sink = None
        self.q = queue.Queue(maxsize=QUEUE_MAX)
        self.error = None                              # text when the encoder could not be started / died
        self._prev = None                              # the previous accepted frame (repeated to fill a gap)
        self._thread = None
        self._lock = threading.Lock()
        self.closed = False
        self.rc = None

    # -- ROS callback side
    def offer(self, t_rx_mono: float, t_rx_wall: float, stamp, fmt: str, data: bytes) -> str:
        """-> 'written' | 'dropped_rate' | 'dropped_backlog' | 'not_jpeg' | 'closed' | 'error'."""
        with self._lock:
            if self.closed:
                return "closed"
            st = self.st
            st.received += 1
            if not is_jpeg(fmt, data):
                st.not_jpeg += 1
                return "not_jpeg"
            if self.error:
                return "error"
            d = self.pacer.decide(t_rx_mono)
            if d is None:
                st.dropped_rate += 1
                self._seen(t_rx_mono, t_rx_wall, stamp)
                return "dropped_rate"
            slot, fill = d
            if self.sink is None:
                try:
                    self.out_dir.mkdir(parents=True, exist_ok=True)
                    self.sink = self.sink_factory(str(self.mp4), self.fps)
                except Exception as e:                  # noqa: BLE001 - ffmpeg missing / cannot start: reported, never raised into ROS
                    self.error = f"cannot start ffmpeg: {e}"
                    return "error"
                self._thread = threading.Thread(target=self._writer, name=f"rec-{self.name}", daemon=True)
                self._thread.start()
            item = (fill, self._prev, data)
            try:
                self.q.put_nowait(item)
            except queue.Full:
                st.dropped_backlog += 1                  # the grid is untouched: the next frame fills the gap
                self._seen(t_rx_mono, t_rx_wall, stamp)
                return "dropped_backlog"
            self.pacer.commit(t_rx_mono, slot, fill)
            st.written += 1
            st.repeated += fill
            self._prev = data
            self._seen(t_rx_mono, t_rx_wall, stamp)
            return "written"

    def _seen(self, mono, wall, stamp):
        st = self.st
        if st.first_rx is None:
            st.first_rx, st.first_stamp, st.first_mono = wall, stamp, mono
        elif st.last_mono is not None:
            st.max_gap_s = max(st.max_gap_s, mono - st.last_mono)
        st.last_rx, st.last_stamp, st.last_mono = wall, stamp, mono

    # -- writer thread
    def _writer(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            fill, prev, data = item
            try:
                for _ in range(fill):
                    self.sink.write(prev)
                self.sink.write(data)
            except (OSError, ValueError) as e:           # broken pipe: ffmpeg died
                with self._lock:
                    self.error = f"the encoder stopped accepting frames: {e}"
                while True:                               # keep draining so that nobody blocks
                    if self.q.get() is None:
                        return

    # -- stop
    def begin_close(self):
        """Stop accepting frames and tell the writer to finish (non blocking)."""
        with self._lock:
            if self.closed:
                return
            self.closed = True
        if self._thread is not None:
            try:
                self.q.put(None, timeout=0.5)
            except queue.Full:
                pass

    def finish(self, deadline: float) -> None:
        """Wait (until `deadline`, a time.monotonic() value) for the writer, close the pipe, wait for ffmpeg; kill it when it does not finish.
        Afterwards ``error`` / ``rc`` say how it ended; a failed encode removes its mp4."""
        if self.sink is None:
            return
        if self._thread is not None:
            self._thread.join(max(0.1, deadline - time.monotonic()))
        try:
            self.sink.close()
        except Exception:                                # noqa: BLE001
            pass
        self.rc = self.sink.wait(max(0.1, deadline - time.monotonic()))
        if self.rc is None:
            self.sink.kill()
            self.rc = self.sink.wait(1.0)
            self.error = self.error or "ffmpeg did not finish in time and was killed (the video is not usable)"
        elif self.rc != 0 and not self.error:
            tail = getattr(self.sink, "stderr_text", lambda: "")()
            self.error = f"ffmpeg exited with code {self.rc}" + (f": {tail}" if tail else "")
        if self.error and self.mp4.exists():
            try:
                self.mp4.unlink()                        # a broken file must not be listed as a video of the run
            except OSError:
                pass

    def summary(self, end_mono: float, stall_s: float = STALL_S) -> dict:
        st = self.st
        if st.written == 0:
            if self.error:
                reason = self.error
            elif st.received and st.not_jpeg == st.received:
                reason = f"{st.received} message(s) arrived but none was a JPEG (not recorded)"
            elif st.received:
                reason = "frames arrived but none could be recorded"
            else:
                reason = f"no frame was received on {self.topic} (the topic is silent or does not exist)"
            return {"frames": 0, "reason": reason, "topic": self.topic, "frames_received": st.received}
        d = {"frames": st.written, "topic": self.topic, "file": self.mp4.name, "info": f"{self.name}.json"}
        quiet = (end_mono - st.last_mono) if st.last_mono is not None else None
        if quiet is not None and quiet > stall_s:
            d["stopped_delivering"] = True
            d["reason"] = f"the camera stopped delivering {quiet:.1f} s before the end of the recording"
        if self.error:
            d["frames"], d["reason"] = 0, self.error
            d.pop("file", None)
        return d


class FfmpegSink:
    """The ffmpeg child of one camera (its OWN process group: a group signal sent to the recorder does not reach it, the recorder closes
    the pipe and waits for it; if the recorder dies the pipe EOF ends ffmpeg by itself)."""

    def __init__(self, proc, log_path=None):
        self.proc, self.log_path = proc, log_path

    @classmethod
    def start(cls, path: str, fps: float):
        log = open(path + ".ffmpeg.log", "wb")               # a pipe nobody reads could make ffmpeg block
        try:
            p = subprocess.Popen(ffmpeg_argv(path, fps), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log,
                                 start_new_session=True, bufsize=0)
        finally:
            log.close()
        return cls(p, path + ".ffmpeg.log")

    def write(self, b: bytes):
        self.proc.stdin.write(b)

    def close(self):
        try:
            self.proc.stdin.close()
        except (OSError, ValueError):
            pass

    def wait(self, timeout: float):
        try:
            return self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            return None

    def kill(self):
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)       # OUR child's own group (it was started with start_new_session)
        except (ProcessLookupError, PermissionError):
            pass

    def stderr_text(self) -> str:
        try:
            return Path(self.log_path).read_text(errors="replace").strip()[-300:] if self.log_path else ""
        except OSError:
            return ""


# ------------------------------------------------------------------------------------------------ the recorder
class Recorder:
    def __init__(self, out_dir, cameras: dict, fps: float = DEFAULT_FPS, sink_factory=None, clock=time.monotonic, wall=time.time):
        self.out = Path(out_dir)
        self.fps = fps
        self.clock, self.wall = clock, wall
        self.cams = {n: Camera(n, t, self.out, fps, sink_factory) for n, t in cameras.items()}
        self.t_start, self.w_start = clock(), wall()

    def feed(self, name: str, stamp, fmt: str, data: bytes) -> str:
        return self.cams[name].offer(self.clock(), self.wall(), stamp, fmt, data)

    def stop(self, budget_s: float = STOP_BUDGET_S) -> dict:
        """Close everything within `budget_s`, write the per-camera json files and recorder_summary.json, return the summary."""
        end = self.clock()
        deadline = time.monotonic() + budget_s
        for c in self.cams.values():
            c.begin_close()
        for c in self.cams.values():
            c.finish(deadline)
        cams = {}
        for n, c in self.cams.items():
            cams[n] = c.summary(end)
            if c.st.written and not c.error:
                _write_json(self.out / f"{n}.json", {**c.st.as_dict(), "ffmpeg_returncode": c.rc, "pacer_gaps_capped": c.pacer.capped})
        out = {"cameras": cams, "fps": self.fps, "started_time": self.w_start, "ended_time": self.wall(), "duration_s": end - self.t_start}
        _write_json(self.out / "recorder_summary.json", out)
        return out


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ ROS entry
def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="vla_hub.robot.camera_recorder", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="run directory (<out>/<NAME>.mp4, <NAME>.json, recorder_summary.json)")
    ap.add_argument("--camera", action="append", required=True, metavar="NAME=TOPIC", help="a sensor_msgs/CompressedImage topic; repeatable")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS, help=f"video frame rate; faster frames are dropped (default {DEFAULT_FPS:g})")
    ap.add_argument("--stop-budget", type=float, default=STOP_BUDGET_S, help="seconds the shutdown may take (default %(default)s)")
    a = ap.parse_args(argv)
    cams = {}
    for spec in a.camera:
        try:
            n, t = parse_camera(spec)
        except ValueError as e:
            ap.error(str(e))
        if n in cams:
            ap.error(f"camera name {n!r} given twice")
        cams[n] = t
    if not (0.5 <= a.fps <= 60):
        ap.error("--fps must be between 0.5 and 60")
    a.cameras = cams
    return a


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        os.nice(19)                                      # the real robot driver shares this machine
    except OSError:
        pass
    if shutil.which("ffmpeg") is None:
        _write_json(out / "recorder_summary.json", {"cameras": {n: {"frames": 0, "reason": "ffmpeg is not installed", "topic": t}
                                                                for n, t in args.cameras.items()}, "fps": args.fps})
        print("camera_recorder: ffmpeg is not installed", file=sys.stderr, flush=True)
        return 0                                         # a recorder problem is a warning of the run, never a failure of the job
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage

    rec = Recorder(out, args.cameras, args.fps)
    stop = threading.Event()
    rclpy.init(args=[])
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.set())          # after rclpy.init: ours replaces rclpy's handler
    node = rclpy.create_node("vla_hub_camera_recorder", enable_rosout=False, start_parameter_services=False)
    pe = getattr(node, "_parameter_event_publisher", None)           # an rclpy node always creates this publisher; the recorder publishes nothing
    if pe is not None:
        try:
            node.destroy_publisher(pe)
        except Exception:                                # noqa: BLE001 - cosmetic: it never publishes anyway
            pass

    def make_cb(name):
        def cb(m):
            h = m.header.stamp
            rec.feed(name, h.sec + h.nanosec * 1e-9, m.format, bytes(m.data))
        return cb

    for n, t in args.cameras.items():
        node.create_subscription(CompressedImage, t, make_cb(n), qos_profile_sensor_data)
    print(f"camera_recorder: recording {', '.join(f'{n}={t}' for n, t in args.cameras.items())} at {args.fps:g} fps into {out} "
          f"(domain {os.environ.get('ROS_DOMAIN_ID')})", flush=True)
    last_note = 0.0
    parent = os.getppid()
    try:
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
            if os.getppid() != parent:                   # the replay job that started us is gone (killed): nobody will stop us, so end ourselves
                print("camera_recorder: the parent process is gone, stopping", flush=True)
                break
            now = time.monotonic()
            if now - last_note > 5.0:                    # a camera that went quiet is named in the log while the run is going
                last_note = now
                for n, c in rec.cams.items():
                    if c.st.last_mono is not None and now - c.st.last_mono > STALL_S:
                        print(f"camera_recorder: {n} delivers nothing for {now - c.st.last_mono:.1f} s", flush=True)
    finally:
        for sub in list(node.subscriptions):
            node.destroy_subscription(sub)               # stop receiving before the pipes are closed
        summary = rec.stop(args.stop_budget)
        print("camera_recorder: " + json.dumps({n: (d.get("frames"), d.get("reason")) for n, d in summary["cameras"].items()}), flush=True)
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:                                # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
