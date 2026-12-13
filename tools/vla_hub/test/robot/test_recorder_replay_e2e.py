"""A MOCK replay with the camera recorder (round 5, 2.4): a test targets file whose `mock` target has the recorder, two fake cameras
publishing and a third topic silent; after the replay the run record lists the two videos, carries the recorder's summary and warns
about the silent camera.  Mock stack on domain 143 only, through RobotManager.

Skipped unless VLA_HUB_MOCK_E2E=1.  Refuses to run when domain 143 has foreign nodes.  Evidence: VLA_HUB_E2E_EVIDENCE/recorder_replay/.

    source /opt/ros/humble/setup.bash; source <repo>/install/setup.bash; ROS_DOMAIN_ID=143 ROS_LOCALHOST_ONLY=1 VLA_HUB_MOCK_E2E=1 nice -n 19 \\
        python3 -m pytest -p no:anyio -p no:cacheprovider test/robot/test_recorder_replay_e2e.py -v -s
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from vla_hub.robot import manager as M
from vla_hub.robot import targets as T
from vla_hub.robot.proc import GroupProcess

pytestmark = pytest.mark.skipif(os.environ.get("VLA_HUB_MOCK_E2E") != "1", reason="set VLA_HUB_MOCK_E2E=1 to run the recorder replay e2e")

REPO = Path(__file__).resolve().parents[4]
EVID = Path(os.environ.get("VLA_HUB_E2E_EVIDENCE", REPO / "scan_results" / "vla_hub_phase4_20261111")) / "recorder_replay"
DRIVE = Path("/media/farhan/My Passport/igus_nvidia")
DS_RIGHT = DRIVE / "datasets" / "mocap_right_31oct_clean_v1"
FAKES = Path(__file__).resolve().parent / "fakes"
ENV = {**os.environ, "ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1", "PYTHONUNBUFFERED": "1"}


def wait_for(pred, timeout, what):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError(f"timeout ({timeout:g} s) waiting for {what}")


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt", "-show_entries", "format=duration",
                        "-of", "json", str(path)], capture_output=True, text=True, timeout=30, check=True)
    j = json.loads(r.stdout)
    return j["streams"][0], float(j["format"]["duration"])


def test_a_mock_replay_with_the_recorder_lists_the_videos_and_warns_about_the_silent_camera(tmp_path):
    if shutil.which("ros2") is None or shutil.which("ffmpeg") is None:
        pytest.skip("ROS not sourced or ffmpeg missing")
    if not DS_RIGHT.exists():
        pytest.skip(f"{DS_RIGHT} not available (external drive)")
    sys.path.insert(0, str(FAKES))
    import domain_rules
    domain_rules.require_test_domain()
    r = subprocess.run(["ros2", "node", "list", "--no-daemon", "--spin-time", "2"], env=ENV, capture_output=True, text=True, timeout=60)
    foreign = [n for n in r.stdout.split() if n.startswith("/") and not n.startswith("/_ros2cli")]
    if foreign:
        pytest.skip(f"domain 143 is not free: {foreign}")
    shutil.rmtree(EVID, ignore_errors=True)
    EVID.mkdir(parents=True)
    raw = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
    assert raw["targets"]["real"]["allow_motion"] is False
    raw["targets"]["mock"]["recorder"] = [sys.executable, "-m", "vla_hub.robot.camera_recorder", "--out", "{out_dir}",
                                          "--camera", "cam_a=/e2e/cam_a", "--camera", "cam_b=/e2e/cam_b", "--camera", "cam_silent=/e2e/cam_silent",
                                          "--fps", "15"]
    cfg = tmp_path / "targets_recorder.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    jd = tmp_path / "jpegs"
    jd.mkdir()
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10", "-frames:v", "20", str(jd / "f%03d.jpg")],
                   check=True, timeout=60)
    m = M.RobotManager(cfg, EVID / "runs")
    tg = m._target("mock")
    assert tg.recorder and tg.ros_domain_id == 143
    fakes = []
    try:
        m.start_stack("mock")

        def ready():
            a = m.status("mock").get("agent")
            return bool(a and a["hardware_ok"] and all(x["action_available"] and x["joints"] for x in a["arms"].values()))
        wait_for(ready, 120, "mock stack up")
        for topic, fps in (("/e2e/cam_a", "15"), ("/e2e/cam_b", "30")):
            p = GroupProcess([sys.executable, str(FAKES / "fake_camera_pub.py"), topic, fps, str(jd)], T.env_for(tg), cwd=str(FAKES),
                             log_path=str(EVID / f"fake_{topic.split('/')[-1]}.log"))
            p.start()
            fakes.append(p)
        time.sleep(2.0)
        sp = {"target": "mock", "arm": "arm_right", "source": {"type": "dataset", "path": str(DS_RIGHT), "episode": 0, "signal": "state"},
              "slice": {"start_s": 0.0, "end_s": 4.0}, "speed": 0.5}
        try:
            m.plan(sp)
        except M.ManagerRefused as e:
            sp = dict(sp, speed=(e.detail or {}).get("suggested_speed") or 0.4)
        info = m.start(sp)
        t0 = time.monotonic()
        j = None
        while time.monotonic() - t0 < 400:
            j = m.job()
            if j["state"] == "finished":
                break
            aw = j["awaiting"]
            if aw:
                m.confirm(aw["step"], aw["nonce"])
            time.sleep(0.05)
        assert j and j["state"] == "finished" and j["result"]["status"] == "completed", j and j.get("result")
        run_dir = Path(info["run_dir"])
        assert m.flush_records(5.0)
        rec = json.loads((run_dir / "run.json").read_text())
    finally:
        for p in fakes:
            p.shutdown(int_grace=2.0, term_grace=2.0)
        left = m.shutdown(job_grace=6.0)
    assert left == {"job": False, "plan": False, "agents": [], "stacks": []}, left
    assert rec["files"]["videos"] == {"cam_a": "cam_a.mp4", "cam_b": "cam_b.mp4"}, rec["files"]
    assert rec["recorder"]["returncode"] == 0 and rec["recorder"]["group_gone"] is True
    cams = rec["recorder"]["cameras"]
    assert cams["cam_a"]["frames"] > 20 and cams["cam_b"]["frames"] > 20 and cams["cam_silent"]["frames"] == 0
    assert len(rec["warnings"]) == 1 and "cam_silent" in rec["warnings"][0] and "no video was saved" in rec["warnings"][0] and "no frame was received" in rec["warnings"][0], rec["warnings"]
    dur = rec["replay"]["duration_s"] + (rec["approach"].get("duration_s") or 0)
    for n in ("cam_a", "cam_b"):
        st, d = probe(run_dir / f"{n}.mp4")
        assert st["codec_name"] == "h264" and st["pix_fmt"] == "yuv420p"
        assert d == pytest.approx(dur, abs=max(6.0, 0.3 * dur)), (n, d, dur)         # roughly the length of the job (approach waits for confirmations)
    assert not (run_dir / "cam_silent.mp4").exists()
    (EVID / "RESULT.txt").write_text(json.dumps({"run_dir": str(run_dir), "videos": rec["files"]["videos"], "warnings": rec["warnings"],
                                                  "recorder": rec["recorder"], "job_s": dur}, indent=1))
    ros = subprocess.run(["ros2", "node", "list", "--no-daemon", "--spin-time", "2"], env=ENV, capture_output=True, text=True, timeout=60)
    assert [n for n in ros.stdout.split() if n.startswith("/") and not n.startswith("/_ros2cli")] == [], ros.stdout
