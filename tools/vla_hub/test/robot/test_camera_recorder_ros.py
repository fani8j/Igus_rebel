"""The camera recorder against REAL ROS on the test domain 143 (round 5, 2.4): two fake cameras publish (one faster than the video rate),
a third topic stays silent; SIGINT ends the recorder (exit 0) and two playable videos remain, the summary names the silent camera.

Skipped unless VLA_HUB_MOCK_E2E=1.  Refuses to run when domain 143 has foreign nodes.  Evidence: VLA_HUB_E2E_EVIDENCE/camera_recorder/.

    source /opt/ros/humble/setup.bash; ROS_DOMAIN_ID=143 ROS_LOCALHOST_ONLY=1 VLA_HUB_MOCK_E2E=1 nice -n 19 \\
        python3 -m pytest -p no:anyio -p no:cacheprovider test/robot/test_camera_recorder_ros.py -v -s
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from vla_hub.robot import targets as T
from vla_hub.robot.proc import GroupProcess

pytestmark = pytest.mark.skipif(os.environ.get("VLA_HUB_MOCK_E2E") != "1", reason="set VLA_HUB_MOCK_E2E=1 to run the camera recorder ROS test")

REPO = Path(__file__).resolve().parents[4]
EVID = Path(os.environ.get("VLA_HUB_E2E_EVIDENCE", REPO / "scan_results" / "vla_hub_phase4_20261111")) / "camera_recorder"
FAKES = Path(__file__).resolve().parent / "fakes"
HUB = Path(__file__).resolve().parents[2]
ENV = {**os.environ, "ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1", "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(HUB) + os.pathsep + os.environ.get("PYTHONPATH", "")}


def wait_for(pred, timeout, what):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.1)
    raise AssertionError(f"timeout ({timeout:g} s) waiting for {what}")


def domain_nodes():
    r = subprocess.run(["ros2", "node", "list", "--no-daemon", "--spin-time", "2"], env=ENV, capture_output=True, text=True, timeout=60)
    return [n for n in r.stdout.split() if n.startswith("/") and not n.startswith("/_ros2cli")]


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt,width,height,nb_frames",
                        "-show_entries", "format=duration", "-of", "json", str(path)], capture_output=True, text=True, timeout=30, check=True)
    j = json.loads(r.stdout)
    return j["streams"][0], float(j["format"]["duration"])


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    if shutil.which("ros2") is None or shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ROS not sourced or ffmpeg missing")
    sys.path.insert(0, str(FAKES))
    import domain_rules
    domain_rules.require_test_domain()
    foreign = domain_nodes()
    if foreign:
        pytest.skip(f"domain 143 is not free: {foreign}")
    EVID.mkdir(parents=True, exist_ok=True)
    jd = tmp_path_factory.mktemp("jpegs")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10", "-frames:v", "20",
                    str(jd / "f%03d.jpg")], check=True, timeout=60)
    started = []
    yield {"jpegs": jd, "started": started}
    for p in started:
        p.shutdown(int_grace=2.0, term_grace=2.0)


def start(world, argv, log):
    p = GroupProcess([sys.executable, *argv], ENV, cwd=str(FAKES), log_path=str(log))
    p.start()
    world["started"].append(p)
    return p


def test_two_cameras_one_silent_sigint_gives_two_playable_videos_and_names_the_silent_one(world):
    out = EVID / "run1"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    pa = start(world, [str(FAKES / "fake_camera_pub.py"), "/e2e/cam_a", "15", str(world["jpegs"])], out / "fake_a.log")
    pb = start(world, [str(FAKES / "fake_camera_pub.py"), "/e2e/cam_b", "30", str(world["jpegs"])], out / "fake_b.log")      # faster than the video rate
    rec = GroupProcess([sys.executable, "-m", "vla_hub.robot.camera_recorder", "--out", str(out), "--camera", "a=/e2e/cam_a", "--camera",
                        "b=/e2e/cam_b", "--camera", "c=/e2e/cam_silent", "--fps", "15"], ENV, cwd=str(out), log_path=str(out / "recorder.log"))
    rec.start()
    world["started"].append(rec)
    try:
        wait_for(lambda: any("recording" in l for l in rec.tail), 30, "recorder up")
        wait_for(lambda: (out / "a.mp4").exists() and (out / "b.mp4").exists(), 30, "both videos started")
        time.sleep(7.0)
        # what the recorder is in the graph: subscriptions only: no publisher, no service, no action
        info = subprocess.run(["ros2", "node", "info", "/vla_hub_camera_recorder", "--no-daemon"], env=ENV, capture_output=True, text=True, timeout=60).stdout
        (out / "node_info.txt").write_text(info)
        sec = {}
        cur = None
        for line in info.splitlines():
            if line.strip().endswith(":") and not line.startswith("    "):
                cur = line.strip().rstrip(":")
                sec[cur] = []
            elif cur and line.strip():
                sec[cur].append(line.strip())
        assert any("/e2e/cam_a" in x for x in sec.get("Subscribers", [])) and any("/e2e/cam_silent" in x for x in sec.get("Subscribers", []))
        assert not any("/e2e/" in x for x in sec.get("Publishers", [])), sec
        assert sec.get("Service Servers", []) == [] and sec.get("Action Servers", []) == [], sec
        assert sec.get("Publishers", []) == [], sec                                                           # it publishes nothing at all
        t_stop = time.monotonic()
        assert rec.signal_group(signal.SIGINT)
        wait_for(lambda: not rec.alive(), 5.0, "the recorder exits within the job's 5 s grace")
        took = time.monotonic() - t_stop
        assert rec.returncode == 0, (rec.returncode, list(rec.tail)[-5:])
    finally:
        pa.shutdown(int_grace=2.0, term_grace=2.0)
        pb.shutdown(int_grace=2.0, term_grace=2.0)
        rec.shutdown(int_grace=1.0, term_grace=1.0)
    assert not rec.anything_alive()
    summ = json.loads((out / "recorder_summary.json").read_text())
    assert summ["cameras"]["a"]["frames"] > 60 and summ["cameras"]["b"]["frames"] > 60
    assert summ["cameras"]["c"]["frames"] == 0 and "no frame was received on /e2e/cam_silent" in summ["cameras"]["c"]["reason"]
    assert not (out / "c.mp4").exists() and not (out / "c.json").exists()
    for n in ("a", "b"):
        st, dur = probe(out / f"{n}.mp4")
        info = json.loads((out / f"{n}.json").read_text())
        assert st["codec_name"] == "h264" and st["pix_fmt"] == "yuv420p" and (st["width"], st["height"]) == (640, 360)
        span = info["rx_span_s"]
        assert dur == pytest.approx(span, abs=0.6) and span > 6.0                          # real time: the video is as long as what was received
        assert info["first_header_stamp"] and info["last_header_stamp"] > info["first_header_stamp"] and info["first_rx_time"] < info["last_rx_time"]
    ia, ib = (json.loads((out / f"{n}.json").read_text()) for n in "ab")
    assert ia["measured_fps"] == pytest.approx(15, rel=0.25) and ib["measured_fps"] == pytest.approx(30, rel=0.25)
    assert ib["frames_dropped_rate"] > 0.3 * ib["frames_received"]                          # 30 Hz camera -> 15 fps video: about half dropped
    (out / "RESULT.txt").write_text(f"stop took {took:.2f} s\n" + json.dumps(summ, indent=1) + "\n")
    assert took < 4.5
    assert domain_nodes() == [], "the test left nodes on domain 143"
