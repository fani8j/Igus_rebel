"""The mock cameras show the episode's FIRST frame when the first query is made (found 2026-11-13: the player ran through the operator's
confirmation steps and the approach, so the real mocap31 model saw frames from the middle of the episode while the arm stood at the
episode's first pose and refused every run at its first step)."""
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vla_hub.robot import dataset_camera_player as CP          # noqa: E402


def numbered(*_a, **_k):
    for i in range(10_000):
        yield np.full((8, 8, 3), min(i, 255), np.uint8)


def level(jpeg):
    import cv2
    return int(round(float(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).mean())))


def test_restart_plays_again_from_the_first_frame_and_drops_frames_decoded_ahead(monkeypatch):
    monkeypatch.setattr(CP, "decode_frames", numbered)
    s = CP.CamStream("head", "/t", (8, 8), "x.mp4", 0.0, 100.0, 10.0, "loop")
    s.start()
    s.start_prefetch(95, depth=4)
    t0 = time.time()
    while s.q.qsize() < 4 and time.time() - t0 < 5:                  # the decoder runs ahead (here: the operator is still confirming)
        time.sleep(0.01)
    assert level(s.first_jpeg) < 5
    for _ in range(3):
        s.get_jpeg()                                                  # frames of the old generation are in flight (playback has advanced)
    s.restart()
    seen = []
    t0 = time.time()
    while len(seen) < 3 and time.time() - t0 < 5:
        j = s.get_jpeg()
        if j is not None:
            seen.append(level(j))
        else:
            time.sleep(0.005)
    s.stop()
    assert seen and seen[0] < 5, f"after the go the first published frame must be the episode's first frame, got levels {seen}"
    assert seen == sorted(seen)                                       # and it plays forward from there


def test_restart_while_the_queue_is_full_and_the_worker_is_blocked_does_not_deadlock(monkeypatch):
    monkeypatch.setattr(CP, "decode_frames", numbered)
    s = CP.CamStream("head", "/t", (8, 8), "x.mp4", 0.0, 100.0, 10.0, "loop")
    s.start()
    s.start_prefetch(95, depth=1)
    time.sleep(0.3)
    done = threading.Event()
    threading.Thread(target=lambda: (s.restart(), s.restart(), done.set())).start()
    assert done.wait(2.0)
    t0, j = time.time(), None
    while j is None and time.time() - t0 < 5:
        j = s.get_jpeg()
        time.sleep(0.005)
    s.stop()
    assert j is not None and level(j) < 5


def test_the_job_releases_the_cameras_through_a_file_and_not_a_signal(tmp_path):
    from vla_hub.robot import policy_job as PJ
    logs = []
    job = SimpleNamespace(a=SimpleNamespace(camera_go_file=str(tmp_path / "go")), log=logs.append)
    PJ.PolicyJob.release_cameras(job)
    assert (tmp_path / "go").is_file() and any("first frame" in x for x in logs)
    none = SimpleNamespace(a=SimpleNamespace(camera_go_file=None), log=logs.append)
    PJ.PolicyJob.release_cameras(none)                                # no file configured: nothing happens


def test_the_manager_hands_the_same_go_file_to_player_and_job():
    src = (Path(__file__).resolve().parents[2] / "vla_hub" / "robot" / "manager.py").read_text()
    assert '"--go-file", str(go_file)' in src and '"--camera-go-file", str(go_file)' in src
