"""Mock cameras: publish the frames of ONE dataset episode on the camera topics a rollout config expects.  MOCK ONLY.

    python -m vla_hub.robot.dataset_camera_player --dataset PATH --episode N --arm arm_right --camera SLOT=TOPIC=WxH [...]
        [--hz 10] [--end loop|hold] [--jpeg-quality 90] [--go-file PATH]
        [--playback state_synced|wall_clock] [--sync-state-topic TOPIC --sync-joints J1,..,J6 [--sync-window-s 3]]

The mock stack has no cameras, so a model run on it sees a PLAYED-BACK episode of a dataset (the page says so).  Frames are decoded from
the episode's mp4 files (``av``), resized to the size the rollout config expects (``expected_size``; the rollout client checks the published
size) and published as ``sensor_msgs/CompressedImage`` (JPEG, ``bgr8; jpeg compressed bgr8``) at ``--hz`` (default 10, never above the dataset
rate).  At the end of the episode it either LOOPS (default) or HOLDS the last frame (``--end hold``; the run's frozen-camera rule then applies).
If a video can not be decoded it falls back to ONE still frame (reported as ``"mode": "still"``); with no usable image at all it publishes a
synthetic still and says so.

``--go-file PATH``: the player first HOLDS the first frame of the episode (published at the usual rate, so the cameras are fresh) and starts
the playback from the FIRST frame again only when PATH exists (the model-run job creates it right before its first query).  Without it the
playback would run through the operator's confirmation steps and the approach, and the first query would see frames from the middle of the episode
while the arm stands at the episode's first pose (found 2026-11-13: that made the real mocap31 model refuse every run at its first step).

STATE-SYNCED PLAYBACK (default whenever ``--sync-state-topic`` is given; 2026-11-13): the frame shown follows the ARM, not the clock.  The
player subscribes to the arm's joint state and, every period, picks the episode frame whose RECORDED joint state of the run's arm is nearest
to the live one, looking only FORWARD from the current frame within ``--sync-window-s`` seconds of episode time (default 6: the demonstrations idle for the first ~5 s, and a 3 s window left the arm stuck at frame 0 in the first real run) (never back; when nothing in the
window is nearer it stays; at the end of the episode it holds the last frame).  All cameras show the same frame index.  The frames are decoded
and JPEG-encoded once into memory (a few hundred frames), so the choice is a lookup.  Every message carries a fresh stamp (a HEARTBEAT: the
player is alive even while the same frame is shown on purpose) and ``header.frame_id = "<slot>#<frame index>"``; the job reads both.  Before the go
file it holds frame 0.  The old wall-clock playback (``--playback wall_clock``, loop / hold) is unchanged.

stdout is JSON lines: ``{"event": "ready", ...}`` once the first frames are published, ``{"event": "error", "reason": ...}`` before exiting
with status 2.  The manager starts and stops this process (recorded PID / process group); it never touches any other process.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

_MOCAP = Path(__file__).resolve().parents[3] / "mocap_dataset"
if str(_MOCAP) not in sys.path:
    sys.path.insert(0, str(_MOCAP))

MAX_HZ = 10.0


from .policy_source import pick_video_key, video_name  # noqa: E402,F401  (one definition, also used by the manager and the API; no numpy there)


def parse_camera(spec: str):
    try:
        slot, topic, size = spec.split("=")
        w, h = size.lower().split("x")
        return slot, topic, (int(w), int(h))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--camera expects SLOT=TOPIC=WxH, got {spec!r}") from None


def decode_frames(path, from_s: float, dur_s: float, hz: float):
    """Yield RGB uint8 frames of [from_s, from_s + dur_s) of an mp4, one per 1/hz s (nearest following frame)."""
    import av
    c = av.open(str(path))
    try:
        st = c.streams.video[0]
        tb = float(st.time_base)
        try:
            c.seek(int(max(0.0, from_s - 1.0) / tb), stream=st, backward=True, any_frame=False)
        except Exception:                                      # noqa: BLE001 - seeking is an optimisation only
            c.seek(0)
        nxt = from_s
        for fr in c.decode(st):
            t = float(fr.pts) * tb if fr.pts is not None else None
            if t is None or t + 1e-6 < nxt:
                continue
            if t >= from_s + dur_s:
                break
            yield fr.to_ndarray(format="rgb24")
            nxt += 1.0 / hz
    finally:
        c.close()


def sync_states(ep, arm: str, hz: float) -> np.ndarray:
    """The recorded joint state of ``arm`` at every played frame: frame k of the decimated playback is episode time k / hz."""
    st = np.asarray(ep.arm(arm, "state"), float)
    rel = np.asarray(ep.timestamp, float) - float(ep.timestamp[0])
    n = int(np.floor(float(rel[-1]) * hz + 1e-9)) + 1
    idx = np.clip(np.searchsorted(rel, np.arange(n) / hz - 1e-9), 0, len(st) - 1)
    return st[idx]


def choose_frame(states, cur: int, q, window: int, n_avail: int | None = None) -> int:
    """The state-synced frame choice.  ``states`` (K, 6): recorded state per played frame; ``cur``: the frame shown now; ``q``: the live joint
    state.  Searches only [cur, cur + window] (clipped to the frames that exist / are decoded): the frame with the smallest joint-space distance
    wins, and only when it is STRICTLY nearer than the current frame; so it never goes back, stays when nothing in the window is nearer
    (also for an arm that does not move or a q that is unusable), and holds the last frame at the end."""
    k = len(states) if n_avail is None else min(len(states), int(n_avail))
    cur = int(min(max(cur, 0), max(k - 1, 0)))
    try:
        q = np.asarray(q, float)
        if k <= 0 or q.shape != (states.shape[1],) or not np.isfinite(q).all():
            return cur
    except (TypeError, ValueError):
        return cur
    hi = min(k - 1, cur + max(0, int(window)))
    d = np.linalg.norm(np.asarray(states[cur:hi + 1], float) - q, axis=1)
    j = int(np.argmin(d))                                          # the first minimum: the earliest of equally near frames
    return cur + j if d[j] < d[0] - 1e-9 else cur


def synthetic(w: int, h: int, text: str):
    import cv2
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([(xx * 255 // w), (yy * 255 // h), np.full((h, w), 110)], -1).astype(np.uint8)
    cv2.putText(img, text, (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, w / 900), (255, 255, 255), 3)
    return img


class CamStream:
    """Frames of one camera slot: a generator over the episode video, looping / holding at the end; one still on a decode failure."""

    def __init__(self, slot, topic, size, path, from_s, dur_s, hz, end):
        self.slot, self.topic, self.size, self.path, self.from_s, self.dur_s, self.hz, self.end = slot, topic, size, path, from_s, dur_s, hz, end
        self.gen = None
        self.last = None
        self.mode = "video"
        self.first = None
        self.n = 0
        self.looped = 0
        self._lock = threading.Lock()
        self._gen_id = 0                                       # bumped by restart(): frames of an older generation are never published
        self._restart = False
        self.first_jpeg = None
        self.n_since_go = 0

    def start_cache(self, quality: int, max_frames: int):
        """State-synced playback: decode, resize and JPEG-encode the WHOLE episode (decimated to ``hz``) once, in a thread; ``jpegs[k]`` is frame k."""
        self.jpegs = [self.encode(self.first, quality)]
        self.cache_done = False
        self.cache_truncated = False
        self._stop = threading.Event()

        def work():
            try:
                for f in self.gen:
                    if self._stop.is_set():
                        return
                    if len(self.jpegs) >= max_frames:
                        self.cache_truncated = True
                        break
                    d = self.encode(f, quality)
                    if d is not None:
                        self.jpegs.append(d)
            except Exception:                                  # noqa: BLE001 - a decode error mid-way: the frames so far are the episode
                pass
            self.cache_done = True
        self._thread = threading.Thread(target=work, name=f"cache-{self.slot}", daemon=True)
        self._thread.start()

    def restart(self):
        """Play from the first frame again (the frames already decoded ahead belong to the old generation and are dropped)."""
        with self._lock:
            self._gen_id += 1
            self._restart = True

    def _open(self):
        self.gen = decode_frames(self.path, self.from_s, self.dur_s, self.hz) if self.path else iter(())

    def start(self):
        self._open()
        try:
            self.first = next(self.gen)
        except Exception as e:                                 # noqa: BLE001
            self.first = None
            self.mode = f"still ({type(e).__name__}: {str(e)[:80]})" if self.path else "still (no video)"
        if self.first is None:
            self.mode = "still" if not self.mode.startswith("still") else self.mode
            self.first = synthetic(*self.size, f"MOCK CAMERA {self.slot}: no decodable video")
            self.gen = iter(())
        self.last = self.first
        self._pending = self.first
        self.first_rgb = self.first

    def encode(self, f, quality: int):
        import cv2
        w, h = self.size
        if f.shape[1] != w or f.shape[0] != h:
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(f[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        return buf.tobytes() if ok else None

    def start_prefetch(self, quality: int, depth: int = 4):
        """Decode, resize and JPEG-encode in a thread of its own, a few frames ahead: the publishing loop never waits for the decoder."""
        self.q = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self.first_jpeg = self.encode(self.first_rgb, quality)

        def work():
            while not self._stop.is_set():
                with self._lock:
                    redo, gen = self._restart, self._gen_id
                    self._restart = False
                if redo:
                    self._open()
                    self._pending = self.first_rgb
                    self.last = self.first_rgb
                f = self.next_frame()
                data = self.encode(f, quality)
                if data is None:
                    continue
                while not self._stop.is_set():
                    try:
                        self.q.put((gen, data), timeout=0.1)
                        break
                    except queue.Full:
                        with self._lock:
                            if self._restart:                  # the operator's go arrived while this frame waited: drop it
                                break
                        continue
        self._thread = threading.Thread(target=work, name=f"decode-{self.slot}", daemon=True)
        self._thread.start()

    def get_jpeg(self):
        while True:
            try:
                gen, data = self.q.get_nowait()
            except queue.Empty:
                return None
            with self._lock:
                if gen == self._gen_id:
                    return data

    def stop(self):
        if getattr(self, "_stop", None) is not None:
            self._stop.set()

    def next_frame(self):
        if self._pending is not None:
            f, self._pending = self._pending, None
            self.last = f
            return f
        try:
            f = next(self.gen)
        except StopIteration:
            if self.mode == "video" and self.end == "loop":
                self.looped += 1
                self._open()
                try:
                    f = next(self.gen)
                except StopIteration:
                    f = self.last
            else:
                f = self.last
        except Exception:                                      # noqa: BLE001 - a decode error mid-way: hold the last frame
            f = self.last
            self.gen = iter(())
        self.last = f
        return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--camera", action="append", type=parse_camera, required=True)
    ap.add_argument("--hz", type=float, default=MAX_HZ)
    ap.add_argument("--end", choices=["loop", "hold"], default="loop")
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--go-file", default=None, help="hold the first frame until this file exists, then play from the first frame")
    ap.add_argument("--playback", choices=["state_synced", "wall_clock"], default=None,
                    help="state_synced (default with --sync-state-topic): the frame follows the arm's joint state; wall_clock: the old 10 Hz clock playback")
    ap.add_argument("--sync-state-topic", default=None, help="sensor_msgs/JointState topic of the arm (state-synced playback)")
    ap.add_argument("--sync-joints", default=None, help="comma separated joint names of the arm, in the dataset's order")
    ap.add_argument("--sync-window-s", type=float, default=6.0, help="how far ahead (episode seconds) the nearest frame is searched")
    ap.add_argument("--sync-max-frames", type=int, default=1500)
    a = ap.parse_args(argv)

    def say(**kw):
        sys.stdout.write(json.dumps(kw) + "\n")
        sys.stdout.flush()
    try:
        import lerobot_episode as LE
        ep = LE.load_episode(a.dataset, a.episode)
    except Exception as e:                                     # noqa: BLE001
        say(event="error", reason=f"cannot load {a.dataset} episode {a.episode}: {e}")
        return 2
    dur = float(ep.timestamp[-1] - ep.timestamp[0]) + (1.0 / ep.fps if ep.fps else 0.0)
    hz = min(max(0.5, a.hz), MAX_HZ, float(ep.fps or MAX_HZ))
    streams = []
    for slot, topic, size in a.camera:
        key = pick_video_key(slot, list(ep.videos), a.arm)
        if key is None:
            say(event="error", reason=f"the dataset has no video for the camera slot {slot!r} (videos: {[video_name(k) for k in ep.videos]})")
            return 2
        path, from_s = ep.videos[key]
        streams.append(CamStream(slot, topic, size, path if Path(path).is_file() else None, float(from_s), dur, hz, a.end))
    playback = a.playback or ("state_synced" if a.sync_state_topic else "wall_clock")
    joints = [j for j in (a.sync_joints or "").split(",") if j]
    states = None
    if playback == "state_synced":
        try:
            if not a.sync_state_topic or len(joints) != 6:
                raise ValueError("--sync-state-topic and six --sync-joints are required")
            states = sync_states(ep, a.arm, hz)
        except Exception as e:                                 # noqa: BLE001
            say(event="error", reason=f"state-synced playback: {e}")
            return 2
    for s in streams:
        s.start()
    for s in streams:
        if states is not None:
            s.start_cache(a.jpeg_quality, a.sync_max_frames)
        else:
            s.start_prefetch(a.jpeg_quality)
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage
    stop = {"v": False}
    for sg in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sg, lambda *_: stop.__setitem__("v", True))
    rclpy.init(args=None, signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    node = rclpy.create_node("vla_hub_dataset_camera_player")
    pubs = {s.slot: node.create_publisher(CompressedImage, s.topic, qos_profile_sensor_data) for s in streams}
    live = {"q": None, "pos": {}}
    if states is not None:
        from sensor_msgs.msg import JointState

        def on_state(m):
            for n, p in zip(m.name, m.position):
                if n in joints:
                    live["pos"][n] = float(p)
            if all(n in live["pos"] for n in joints):
                live["q"] = np.array([live["pos"][n] for n in joints])
        node.create_subscription(JointState, a.sync_state_topic, on_state, qos_profile_sensor_data)

        def spin_node():
            try:
                rclpy.spin(node)
            except Exception:                                  # noqa: BLE001 - shutdown ends the spin
                pass
        threading.Thread(target=spin_node, name="spin", daemon=True).start()
    window = max(1, int(round(a.sync_window_s * hz)))
    say(event="ready", pid=os.getpid(), hz=hz, end="hold" if states is not None else a.end, playback=playback,
        sync_frames=int(len(states)) if states is not None else None, episode=a.episode, frames=len(ep.timestamp), episode_s=round(dur, 2),
        mode="video" if all(s.mode == "video" for s in streams) else "still", hold_until_go=bool(a.go_file),
        cameras={s.slot: {"topic": s.topic, "size": list(s.size), "video": video_name(next(k for k in ep.videos if pick_video_key(s.slot, list(ep.videos), a.arm) == k)),
                          "mode": s.mode} for s in streams})
    period = 1.0 / hz
    nxt = time.monotonic()
    holding = bool(a.go_file)
    cur = 0
    try:
        while not stop["v"]:
            if states is not None:
                if holding and os.path.exists(a.go_file):
                    holding = False
                if not holding:
                    cur = choose_frame(states, cur, live["q"], window, min(len(s.jpegs) for s in streams))
                for s in streams:
                    m = CompressedImage()
                    m.header.stamp = node.get_clock().now().to_msg()      # fresh every period: the heartbeat
                    m.header.frame_id = f"{s.slot}#{cur}"
                    m.format = "bgr8; jpeg compressed bgr8"
                    m.data = s.jpegs[min(cur, len(s.jpegs) - 1)]
                    pubs[s.slot].publish(m)
                    s.n += 1
                nxt += period
                delay = nxt - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    nxt = time.monotonic()
                continue
            if holding and os.path.exists(a.go_file):
                holding = False
                for s in streams:
                    s.restart()
            for s in streams:
                if holding:
                    data = s.first_jpeg
                else:
                    data = s.get_jpeg()
                    if data is None and a.go_file and not s.n_since_go:      # the decoder is restarting: keep showing the first frame meanwhile
                        data = s.first_jpeg
                    elif data is not None:
                        s.n_since_go += 1
                if data is None:                                   # the decoder is behind: nothing new to publish (the run's staleness rule sees it)
                    continue
                m = CompressedImage()
                m.header.stamp = node.get_clock().now().to_msg()
                m.header.frame_id = s.slot
                m.format = "bgr8; jpeg compressed bgr8"
                m.data = data
                pubs[s.slot].publish(m)
                s.n += 1
            nxt += period
            delay = nxt - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                nxt = time.monotonic()
    finally:
        for s in streams:
            s.stop()
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:                                      # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
