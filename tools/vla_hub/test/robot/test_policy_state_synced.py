"""State-synced mock cameras (2026-11-13): the frame follows the arm.  The frame choice, the frozen-frame rule with the player's heartbeat,
and the run record fields."""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vla_hub.robot import dataset_camera_player as CP          # noqa: E402
from vla_hub.robot import policy_core as P                      # noqa: E402
from test_policy_core import FakePlatform, FakeClient, make_loop, small_cfg, jpeg   # noqa: E402


def line_states(n=100, step=0.01):
    s = np.zeros((n, 6))
    s[:, 3] = np.arange(n) * step
    return s


# ------------------------------------------------------------------------------------------------------ the frame choice
def test_choice_picks_the_frame_whose_recorded_state_is_nearest_and_stays_when_the_arm_does_not_move():
    st = line_states()
    q = st[7] + 0.001
    assert CP.choose_frame(st, 0, q, 30) == 7
    assert CP.choose_frame(st, 7, q, 30) == 7                      # the same pose: stay
    assert CP.choose_frame(st, 0, st[0], 30) == 0                  # an arm that has not moved: still the first frame
    assert CP.choose_frame(st, 5, st[5], 30) == 5


def test_choice_never_goes_back_and_only_looks_inside_the_window():
    st = line_states()
    assert CP.choose_frame(st, 50, st[10], 30) == 50               # the arm is at an earlier frame's pose: no step back
    assert CP.choose_frame(st, 10, st[80], 30) == 40               # the best frame in [10, 40] is the last one: window edge
    assert CP.choose_frame(st, 10, st[80], 5) == 15
    seq = [CP.choose_frame(st, 0, st[i], 30) for i in (3, 2, 9, 4, 20)]
    cur, out = 0, []
    for i in (3, 2, 9, 4, 20):
        cur = CP.choose_frame(st, cur, st[i], 30)
        out.append(cur)
    assert out == sorted(out) == [3, 3, 9, 9, 20] and seq[0] == 3


def test_choice_holds_the_last_frame_at_the_end_and_limits_to_the_decoded_frames():
    st = line_states(20)
    assert CP.choose_frame(st, 19, st[19] + 5.0, 30) == 19
    assert CP.choose_frame(st, 15, st[19] + 5.0, 30) == 19         # the end of the episode is the best frame in range
    assert CP.choose_frame(st, 3, st[19], 30, n_avail=8) == 7      # only 8 frames decoded so far
    assert CP.choose_frame(st, 40, st[19], 30) == 19               # cur beyond the end is clamped


def test_choice_ignores_an_unusable_live_state():
    st = line_states()
    for bad in (None, [np.nan] * 6, [0.0] * 5, "x"):
        assert CP.choose_frame(st, 12, bad, 30) == 12


def test_sync_states_follow_the_episode_time():
    ep = SimpleNamespace(timestamp=np.arange(0, 3.0, 1 / 30), arm=lambda arm, kind: np.tile(np.arange(90.0)[:, None], (1, 6)))
    s = CP.sync_states(ep, "arm_right", 10.0)
    assert s.shape == (28, 6) or s.shape == (29, 6) or s.shape == (30, 6)
    assert s[0][0] == 0 and abs(s[10][0] - 30) <= 1 and abs(s[20][0] - 60) <= 1        # 10 Hz frame k = episode second k / 10


# ------------------------------------------------------------------------------------------------------ the frozen rule
class HbPlatform(FakePlatform):
    """The mock player's cameras: same image on purpose, a fresh stamp ("hb") each message unless the stream is stuck."""

    def __init__(self, cfg, **kw):
        super().__init__(cfg, **kw)
        self.stuck = False
        self.frame = 0

    def cameras(self):
        n = int(self.t * 10)
        out = {}
        for s in self.slots:
            out[s] = {"data": jpeg(0), "age": 0.05, "n": n, "hb": (1_000_000 if self.stuck else n * 100_000_000), "frame": self.frame}
        return out


def drive(loop, seconds):
    loop.t0 = loop.p.now()
    seen = []
    t_end = loop.p.now() + seconds
    while loop.p.now() < t_end:
        loop.p.spin(0.1)
        seen.append(loop._inputs()[3])
    return seen


def test_the_same_frame_with_a_live_heartbeat_is_not_frozen():
    cfg = small_cfg()
    p = HbPlatform(cfg)
    loop, _, _ = make_loop(cfg, p, FakeClient(p))
    assert all(r is None for r in drive(loop, 12.0))               # 12 s of the identical frame, stamps advance: the player is alive


def test_a_stuck_player_stream_is_still_frozen_by_the_rule():
    cfg = small_cfg()
    p = HbPlatform(cfg)
    loop, _, _ = make_loop(cfg, p, FakeClient(p))
    p.stuck = True                                                 # messages keep arriving but the stamp never changes
    seen = drive(loop, 6.0)
    assert seen[0] is None and any(r and "frozen" in r for r in seen) and "frozen" in seen[-1]


def test_a_real_camera_without_heartbeat_keeps_the_content_rule():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    p.cam_frozen = True
    loop, _, _ = make_loop(cfg, p, FakeClient(p))
    seen = drive(loop, 6.0)
    assert "frozen" in seen[-1]


# ------------------------------------------------------------------------------------------------------ the record
def test_the_frame_index_is_logged_per_query_and_the_last_frame_is_kept():
    cfg = small_cfg()
    p = HbPlatform(cfg)
    loop, log, _ = make_loop(cfg, p, FakeClient(p), time_limit_s=4.0)
    orig = p.spin

    def spin(dt=0.02):
        orig(dt)
        p.frame = int(p.t * 2) % 1000
    p.spin = spin
    code, end, _ = loop.run()
    q = [r for r in log if r.get("type") == "query"]
    assert q and all(isinstance(r["frame_index"], int) for r in q)
    assert [r["frame_index"] for r in q] == sorted(r["frame_index"] for r in q)
    assert loop.frame_seen is not None and loop.frame_seen >= q[-1]["frame_index"]


def test_a_run_without_player_frames_has_no_frame_fields():
    cfg = small_cfg()
    p = FakePlatform(cfg)
    loop, log, _ = make_loop(cfg, p, FakeClient(p), time_limit_s=2.0)
    loop.run()
    assert all("frame_index" not in r for r in log) and loop.frame_seen is None


def test_the_job_writes_the_playback_mode_and_last_frame_into_the_record():
    src = (Path(__file__).resolve().parents[2] / "vla_hub" / "robot" / "policy_job.py").read_text()
    assert '"playback": a.camera_playback or "wall_clock"' in src and '"last_frame"' in src
    from vla_hub.robot import policy_job as PJ
    a = PJ.build_parser().parse_args(["--target", "mock", "--arm", "arm_right", "--mode", "observe", "--rollout-config", "x", "--server-host", "h",
                                      "--server-port", "1", "--model-id", "m", "--dataset", "d", "--episode", "0", "--out", "o",
                                      "--camera-playback", "state_synced", "--camera-frames", "300"])
    assert a.camera_playback == "state_synced" and a.camera_frames == 300
    rec = SimpleNamespace(d={"source_episode": {"playback": "state_synced", "frames": 300, "last_frame": None}})
    job = SimpleNamespace(rec=rec, loop=SimpleNamespace(frame_seen=41, record_fields=lambda: {}, counts={}, first_refusal_gate=None))
    PJ.PolicyJob.fill_record_fields(job, "time_limit", "x")
    assert rec.d["source_episode"] == {"playback": "state_synced", "frames": 300, "last_frame": 41}


def test_the_player_caches_the_whole_episode_as_jpeg_frames(tmp_path):
    av = pytest.importorskip("av")
    import time
    p = tmp_path / "v.mp4"
    c = av.open(str(p), "w")
    st = c.add_stream("mpeg4", rate=10)
    st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
    for i in range(20):
        for pk in st.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 10, np.uint8), format="rgb24")):
            c.mux(pk)
    for pk in st.encode():
        c.mux(pk)
    c.close()
    s = CP.CamStream("head", "/t", (64, 48), p, 0.0, 2.0, 10.0, "hold")
    s.start()
    s.start_cache(80, 1500)
    t0 = time.time()
    while not s.cache_done and time.time() - t0 < 10:
        time.sleep(0.01)
    s.stop()
    assert s.cache_done and len(s.jpegs) >= 18 and all(j[:2] == b"\xff\xd8" for j in s.jpegs)
    cap = CP.CamStream("head", "/t", (64, 48), p, 0.0, 2.0, 10.0, "hold")
    cap.start()
    cap.start_cache(80, 5)
    t0 = time.time()
    while not cap.cache_done and time.time() - t0 < 10:
        time.sleep(0.01)
    assert len(cap.jpegs) == 5 and cap.cache_truncated
