"""Round 5 (PART 2): the camera recorder.  Frame pacing / dropping / summary logic without ROS and without ffmpeg (fake sink and clock);
one test with the real ffmpeg (skipped when ffmpeg / ffprobe are missing)."""
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from vla_hub.robot import camera_recorder as C

JPEG = b"\xff\xd8\xff\xe0" + b"x" * 40 + b"\xff\xd9"


class FakeSink:
    made = []

    def __init__(self, path, fps, block=None):
        self.path, self.fps, self.writes, self.closed, self.rc, self.killed = path, fps, [], False, 0, False
        self.block = block
        FakeSink.made.append(self)

    def write(self, b):
        if self.block is not None:
            self.block.wait(30)
        self.writes.append(b)

    def close(self):
        self.closed = True

    def wait(self, timeout):
        return self.rc

    def kill(self):
        self.killed = True


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def adv(self, dt):
        self.t += dt


def mk(tmp_path, cams=None, fps=15.0, factory=None):
    clk = Clock()
    FakeSink.made = []
    rec = C.Recorder(tmp_path, cams or {"a": "/a"}, fps, sink_factory=factory or (lambda p, f: FakeSink(p, f)), clock=clk, wall=lambda: 5000.0 + clk.t)
    return rec, clk


def drain(cam):
    cam.begin_close()
    cam.finish(time.monotonic() + 5)


# ------------------------------------------------------------------------------------------------ arguments
def test_camera_specs():
    assert C.parse_camera("scene=/camera/color/image_raw/compressed") == ("scene", "/camera/color/image_raw/compressed")
    for bad in ("scene", "=/t", "scene=t", "sc ene=/t", "../x=/t", "a/b=/t", "a=/", "a=/t t"):
        with pytest.raises(ValueError):
            C.parse_camera(bad)


def test_arguments_refuse_duplicates_bad_fps_and_no_camera(tmp_path, capsys):
    ok = C.parse_args(["--out", str(tmp_path), "--camera", "a=/a", "--camera", "b=/b", "--fps", "10"])
    assert ok.cameras == {"a": "/a", "b": "/b"} and ok.fps == 10
    for argv in (["--out", "x"], ["--out", "x", "--camera", "a=/a", "--camera", "a=/b"], ["--out", "x", "--camera", "a=/a", "--fps", "0"],
                 ["--out", "x", "--camera", "a=/a", "--fps", "500"], ["--out", "x", "--camera", "bad"]):
        with pytest.raises(SystemExit):
            C.parse_args(argv)


# ------------------------------------------------------------------------------------------------ pacing
def test_a_faster_camera_is_dropped_to_the_video_rate(tmp_path):
    rec, clk = mk(tmp_path, fps=15.0)
    res = []
    for i in range(90):                                       # 30 Hz for 3 s
        res.append(rec.feed("a", 0.0, "jpeg", JPEG))
        clk.adv(1 / 30)
    drain(rec.cams["a"])
    st = rec.cams["a"].st
    assert st.received == 90 and abs(st.written - 45) <= 1 and st.dropped_rate == 90 - st.written and st.repeated == 0
    assert len(FakeSink.made[0].writes) == st.written


def test_a_gap_is_filled_with_the_previous_frame_so_the_video_has_real_time(tmp_path):
    rec, clk = mk(tmp_path, fps=10.0)
    f1, f2 = JPEG + b"1", JPEG + b"2"
    rec.feed("a", 0.0, "jpeg", f1)
    clk.adv(0.1)
    rec.feed("a", 0.0, "jpeg", f1)
    clk.adv(1.0)                                              # the camera stalls for 1 s: 9 missing slots
    rec.feed("a", 0.0, "jpeg", f2)
    drain(rec.cams["a"])
    w = FakeSink.made[0].writes
    assert w == [f1, f1] + [f1] * 9 + [f2] and rec.cams["a"].st.repeated == 9
    assert len(w) / 10.0 == pytest.approx(1.2, abs=0.01)      # the video lasts as long as the reception span (+ one frame)


def test_the_first_frame_is_written_once_and_starts_the_grid(tmp_path):
    p = C.Pacer(15.0)
    assert p.decide(100.0) == (0, 0)
    assert p.commit(100.0, 0, 0) == 0
    assert p.decide(100.0) is None                             # same slot
    assert p.decide(100.02) is None                            # 0.3 slot: too early for the next slot (a faster camera)
    assert p.decide(100.04) == (1, 0)                          # 0.6 slot: at most half a slot ahead of schedule -> the next slot
    assert p.commit(100.04, 1, 0) == 1


def test_a_camera_at_the_video_rate_with_jitter_loses_and_repeats_nothing_round5():
    import random
    rnd = random.Random(7)
    p = C.Pacer(15.0)
    drops = fills = n = 0
    t = 50.0
    for i in range(600):                                       # 15 Hz with +-0.35 slot of jitter, 40 s
        tr = 50.0 + i / 15.0 + rnd.uniform(-0.35, 0.35) / 15.0 + (0.35 / 15.0)
        d = p.decide(tr)
        if d is None:
            drops += 1
            continue
        fills += d[1]
        p.commit(tr, *d)
        n += 1
    assert drops == 0 and fills == 0 and n == 600


def test_the_placement_is_never_more_than_half_a_slot_ahead_of_the_reception_time_round5():
    p = C.Pacer(15.0)
    rnd = __import__("random").Random(3)
    t = 0.0
    for i in range(2000):
        t += rnd.choice([1 / 60, 1 / 30, 1 / 15, 1 / 10])          # a mixed-rate source
        d = p.decide(t)
        if d is None:
            continue
        slot = p.commit(t, *d)
        assert slot - (t - p.t0) * 15.0 <= C.EARLY_SLACK + 1e-6 or p.t0 == t


def test_a_huge_gap_is_capped_and_the_grid_realigned_round5(tmp_path):
    p = C.Pacer(10.0, max_fill_s=2.0)
    p.commit(0.0, *p.decide(0.0))
    slot, fill = p.decide(100.0)                               # 100 s of nothing
    assert fill == 20 and slot == 1000
    p.commit(100.0, slot, fill)
    assert p.capped == 1
    nxt = p.decide(100.1)                                      # the next frame is the next slot, not another 980-frame fill
    assert nxt == (p.last_slot + 1, 0)


def test_a_full_queue_drops_the_frame_and_leaves_the_grid_alone(tmp_path):
    gate = threading.Event()
    rec, clk = mk(tmp_path, fps=10.0, factory=lambda p, f: FakeSink(p, f, block=gate))
    out = []
    for i in range(C.QUEUE_MAX + 10):
        out.append(rec.feed("a", 0.0, "jpeg", JPEG))
        clk.adv(0.1)
    cam = rec.cams["a"]
    assert cam.st.dropped_backlog >= 8 and "dropped_backlog" in out
    last = cam.pacer.last_slot
    gate.set()
    t0 = time.monotonic()
    while cam.q.qsize() > 5 and time.monotonic() - t0 < 5:      # the writer drains the backlog
        time.sleep(0.01)
    clk.adv(0.1)
    assert rec.feed("a", 0.0, "jpeg", JPEG) == "written"
    assert cam.st.repeated >= 8                                # the frames that were dropped are covered by a gap fill, real time is kept
    assert cam.pacer.last_slot > last
    drain(cam)


def test_a_message_that_is_not_a_jpeg_is_counted_and_not_recorded(tmp_path):
    rec, clk = mk(tmp_path)
    assert rec.feed("a", 0.0, "16UC1; png compressed", b"\x89PNG....") == "not_jpeg"
    assert rec.feed("a", 0.0, "rgb8; jpeg compressed bgr8", b"\x00\x01\x02\x03\x04\x05") == "written"      # the format says jpeg
    assert rec.feed("a", 0.0, "", JPEG) in ("written", "dropped_rate")
    s = rec.cams["a"].st
    assert s.not_jpeg == 1 and s.received == 3
    drain(rec.cams["a"])


# ------------------------------------------------------------------------------------------------ summary
def test_a_silent_camera_leaves_no_mp4_and_is_named_in_the_summary(tmp_path):
    rec, clk = mk(tmp_path, {"a": "/a", "b": "/b_silent"})
    for _ in range(20):
        rec.feed("a", 1.5, "jpeg", JPEG)
        clk.adv(0.1)
    s = rec.stop(2.0)
    assert s["cameras"]["a"]["frames"] >= 10 and s["cameras"]["a"]["file"] == "a.mp4" and "reason" not in s["cameras"]["a"]
    assert s["cameras"]["b"]["frames"] == 0 and "no frame was received on /b_silent" in s["cameras"]["b"]["reason"]
    assert len(FakeSink.made) == 1 and FakeSink.made[0].path.endswith("a.mp4")             # ffmpeg never started for b
    assert not (tmp_path / "b.mp4").exists() and not (tmp_path / "b.json").exists()
    assert json.loads((tmp_path / "recorder_summary.json").read_text())["cameras"]["b"]["frames"] == 0
    info = json.loads((tmp_path / "a.json").read_text())
    for k in ("frames_written", "frames_dropped_rate", "frames_repeated", "first_rx_time", "last_rx_time", "first_header_stamp",
              "last_header_stamp", "measured_fps", "frames_received"):
        assert k in info, k
    assert info["first_header_stamp"] == 1.5 and info["measured_fps"] == pytest.approx(10.0, rel=0.1)


def test_a_camera_that_stops_delivering_is_reported(tmp_path):
    rec, clk = mk(tmp_path, {"a": "/a", "b": "/b"})
    for i in range(10):
        rec.feed("a", 0.0, "jpeg", JPEG)
        rec.feed("b", 0.0, "jpeg", JPEG)
        clk.adv(0.1)
    for i in range(60):                                       # only a keeps going for 6 s
        rec.feed("a", 0.0, "jpeg", JPEG)
        clk.adv(0.1)
    s = rec.stop(2.0)["cameras"]
    assert s["b"].get("stopped_delivering") is True and "stopped delivering" in s["b"]["reason"] and s["b"]["frames"] == 10
    assert "stopped_delivering" not in s["a"]


def test_an_encoder_that_cannot_start_or_dies_is_a_named_failure_not_a_crash(tmp_path):
    def boom(p, f):
        raise FileNotFoundError("ffmpeg")
    rec, clk = mk(tmp_path, factory=boom)
    assert rec.feed("a", 0.0, "jpeg", JPEG) == "error"
    s = rec.stop(1.0)["cameras"]["a"]
    assert s["frames"] == 0 and "cannot start ffmpeg" in s["reason"]

    rec2, clk2 = mk(tmp_path / "b")

    def sink_rc1(p, f):
        sk = FakeSink(p, f)
        sk.rc = 1
        Path(p).write_bytes(b"broken")
        return sk
    rec2, clk2 = mk(tmp_path / "c", factory=sink_rc1)
    rec2.feed("a", 0.0, "jpeg", JPEG)
    s2 = rec2.stop(1.0)["cameras"]["a"]
    assert s2["frames"] == 0 and "ffmpeg exited with code 1" in s2["reason"] and "file" not in s2
    assert not (tmp_path / "c" / "a.mp4").exists()               # a broken file is not left as a "video"


def test_stop_is_bounded_when_the_encoder_hangs(tmp_path):
    class Hang(FakeSink):
        def wait(self, timeout):
            time.sleep(min(timeout, 0.3))
            return None if not self.killed else -9
    rec, clk = mk(tmp_path, factory=lambda p, f: Hang(p, f))
    rec.feed("a", 0.0, "jpeg", JPEG)
    t0 = time.monotonic()
    s = rec.stop(0.8)
    assert time.monotonic() - t0 < 3.0 and FakeSink.made[0].killed
    assert s["cameras"]["a"]["frames"] == 0 and "killed" in s["cameras"]["a"]["reason"]


# ------------------------------------------------------------------------------------------------ the real ffmpeg
need_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg / ffprobe not installed")


def _jpegs(tmp_path, n=12):
    d = tmp_path / "src"
    d.mkdir()
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=321x241:rate=10", "-frames:v", str(n),
                    str(d / "f%03d.jpg")], check=True, timeout=60)
    return [p.read_bytes() for p in sorted(d.glob("f*.jpg"))]


def _probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt,width,height",
                        "-show_entries", "format=duration", "-of", "json", str(path)], capture_output=True, text=True, timeout=30, check=True)
    j = json.loads(r.stdout)
    return j["streams"][0], float(j["format"]["duration"])


@need_ffmpeg
def test_the_real_ffmpeg_writes_a_playable_h264_yuv420p_mp4_of_the_right_length(tmp_path):
    frames = _jpegs(tmp_path)
    out = tmp_path / "out"
    clk = Clock()
    rec = C.Recorder(out, {"cam": "/cam"}, 10.0, clock=clk, wall=lambda: 7000.0 + clk.t)            # the real FfmpegSink
    for i in range(30):                                       # 3 s at 10 fps, the first second twice as fast as the video rate
        rec.feed("cam", 0.0, "jpeg", frames[i % len(frames)])
        clk.adv(0.1)
    clk.adv(0.0)
    s = rec.stop(10.0)
    assert s["cameras"]["cam"]["frames"] == 30, s
    st, dur = _probe(out / "cam.mp4")
    assert st["codec_name"] == "h264" and st["pix_fmt"] == "yuv420p"
    assert st["width"] % 2 == 0 and st["height"] % 2 == 0 and (st["width"], st["height"]) == (322, 242)     # odd sizes are padded to even
    assert dur == pytest.approx(3.0, abs=0.35)
    info = json.loads((out / "cam.json").read_text())
    assert info["frames_written"] == 30 and info["ffmpeg_returncode"] == 0


@need_ffmpeg
def test_the_real_video_keeps_real_time_across_a_gap(tmp_path):
    frames = _jpegs(tmp_path)
    out = tmp_path / "out"
    clk = Clock()
    rec = C.Recorder(out, {"cam": "/cam"}, 10.0, clock=clk, wall=lambda: 7000.0 + clk.t)
    for i in range(10):                                       # 1 s of frames, 2 s of silence, 1 s of frames: 4 s in real time
        rec.feed("cam", 0.0, "jpeg", frames[i % len(frames)])
        clk.adv(0.1)
    clk.adv(2.0)
    for i in range(10):
        rec.feed("cam", 0.0, "jpeg", frames[i % len(frames)])
        clk.adv(0.1)
    s = rec.stop(10.0)
    st, dur = _probe(out / "cam.mp4")
    assert dur == pytest.approx(3.9, abs=0.4), dur            # the reception span is 3.9 s (first to last frame) + one frame
    info = json.loads((out / "cam.json").read_text())
    assert info["frames_repeated"] >= 19 and info["max_gap_s"] == pytest.approx(2.1, abs=0.01)


import os as _os


@pytest.mark.skipif(shutil.which("ros2") is None or _os.environ.get("VLA_HUB_MOCK_E2E") != "1", reason="creates a ROS participant on the test domain: set VLA_HUB_MOCK_E2E=1")
def test_the_recorder_stops_itself_when_its_parent_is_gone_round5(tmp_path):
    """A job killed by SIGKILL cannot stop its recorder: the recorder (own session) must notice the parent's death.  A middle process starts the
    recorder and is killed; the recorder must exit by itself.  (Needs rclpy to import; NO ROS traffic is needed: domain 143 + localhost only.)"""
    import os
    import signal
    out = tmp_path / "o"
    env = {**os.environ, "ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1", "PYTHONPATH": str(Path(C.__file__).resolve().parents[2]) + _os.pathsep + _os.environ.get("PYTHONPATH", "")}
    mid = tmp_path / "mid.py"
    mid.write_text("import subprocess, sys, time\n"
                   f"p = subprocess.Popen([sys.executable, '-m', 'vla_hub.robot.camera_recorder', '--out', {str(out)!r}, '--camera', 'a=/never'], start_new_session=True)\n"
                   "print(p.pid, flush=True)\ntime.sleep(60)\n")
    parent = subprocess.Popen([sys.executable, str(mid)], env=env, stdout=subprocess.PIPE, text=True)
    child = int(parent.stdout.readline())
    try:
        t0 = time.monotonic()
        while not (out / "recorder_summary.json").exists() and time.monotonic() - t0 < 1.0:
            time.sleep(0.1)
        time.sleep(3.0)                                        # the recorder is up (imports rclpy, subscribes)
        os.kill(child, 0)                                      # alive
        parent.kill()                                          # SIGKILL of OUR middle process (recorded Popen)
        parent.wait(5)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6.0:
            try:
                os.kill(child, 0)
                if Path(f"/proc/{child}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                    break
            except (ProcessLookupError, FileNotFoundError):
                break
            time.sleep(0.1)
        else:
            os.kill(child, signal.SIGKILL)                     # our own recorded child pid
            pytest.fail("the recorder did not stop after its parent was killed")
        assert json.loads((out / "recorder_summary.json").read_text())["cameras"]["a"]["frames"] == 0
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass
