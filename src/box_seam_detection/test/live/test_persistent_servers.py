"""Persistent detector servers (keep_detector_servers), parallel consensus downstream and the TIMING output of
live.orchestrator.run_detection. Fakes only (the Harness / FakeServer of test_consensus): no ROS, no SAM3.
"""

import json
import sys
import threading
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import test_consensus as tc  # noqa: E402

orch = tc.orch
FakeServer = tc.FakeServer
Harness = tc.Harness

STAGES = ("capture_start", "capture_end", "detect_start", "detect_end", "downstream_end")


@pytest.fixture(autouse=True)
def _clean_persistent_pool():
    orch.abort_persistent_pool()
    yield
    orch.abort_persistent_pool()


def _setup(tmp_path, monkeypatch, plan=None, geom=None, **cfg_kw):
    harness = Harness(tmp_path, monkeypatch, plan or {}, geom)
    kw = {"autolabel_v2_server": "on", "keep_detector_servers": True}
    kw.update(cfg_kw)
    cfg = harness.cfg(**kw)
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    return harness, cfg


def _go(harness, cfg, **kw):
    harness.captured = []
    return orch.run_detection(harness.next_capture, cfg, **kw)


def test_pool_is_reused_across_two_runs_without_spawning(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    first = _go(harness, cfg)
    assert first.success and len(FakeServer.registry) == 3
    assert not any(s.closed or s.shutdown for s in FakeServer.registry)       # servers outlive the run
    assert orch._AUTOLABEL_V2_POOL == [] and orch._AUTOLABEL_V2_SERVER is None
    assert [f["server"] for f in first.snapshot["consensus"]["timeline_s"]["frames"]] == ["fresh"] * 3
    second = _go(harness, cfg)
    assert second.success and len(FakeServer.registry) == 3                  # nothing new was spawned
    assert [s.requests for s in FakeServer.registry] == [2, 2, 2]
    assert [f["server"] for f in second.snapshot["consensus"]["timeline_s"]["frames"]] == ["reused"] * 3
    assert not any(s.closed or s.shutdown or s.killed for s in FakeServer.registry)


def test_each_server_has_its_own_stable_work_dir_under_the_output_root(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    assert _go(harness, cfg).success
    dirs = [Path(s.cmd[s.cmd.index("--work-dir") + 1]) for s in FakeServer.registry]
    assert len(set(dirs)) == 3 and all(d.parent == (tmp_path / "root" / "autolabel_v2_server").resolve()
                                       for d in dirs)
    assert all(d.name.startswith("persistent_") for d in dirs)


def test_dead_server_is_replaced_before_the_next_run(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    assert _go(harness, cfg).success
    FakeServer.registry[1].killed = True                                      # not usable any more
    second = _go(harness, cfg)
    assert second.success and len(FakeServer.registry) == 4 and FakeServer.registry[1].killed
    assert [f["server"] for f in second.snapshot["consensus"]["timeline_s"]["frames"]] == [
        "reused", "fresh", "reused"]
    assert [s.requests for s in FakeServer.registry] == [2, 1, 2, 1]


def test_server_whose_process_exited_is_replaced(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    assert _go(harness, cfg).success
    FakeServer.registry[2].proc.poll = lambda: 1                              # process gone
    assert _go(harness, cfg).success and len(FakeServer.registry) == 4
    assert FakeServer.registry[2].killed                                       # its process group was killed


def test_server_failing_mid_request_falls_back_one_shot_and_is_replaced_next_run(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    assert _go(harness, cfg).success

    def broken(argv, timeout=None, ready_timeout=None):
        raise orch.AutolabelV2ServerError("died")
    FakeServer.registry[0].request = broken
    second = _go(harness, cfg)
    assert second.success and FakeServer.registry[0].killed                    # today's handling: kill + one-shot
    assert len(FakeServer.registry) == 3
    third = _go(harness, cfg)
    assert third.success and len(FakeServer.registry) == 4                     # replaced before the next run


def test_pool_resizes_one_to_three_and_back(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch, consensus_frames=1)
    assert _go(harness, cfg).success and len(FakeServer.registry) == 1
    assert FakeServer.registry[0].requests == 1 and not FakeServer.registry[0].closed
    harness3 = cfg.__class__(**{**cfg.__dict__, "consensus_frames": 3})
    assert _go(harness, harness3).success
    assert len(FakeServer.registry) == 3 and not any(s.shutdown for s in FakeServer.registry)
    assert FakeServer.registry[0].requests == 2                                # slot 0 kept and reused
    harness1 = cfg.__class__(**{**cfg.__dict__, "consensus_frames": 1})
    assert _go(harness, harness1).success
    assert len(FakeServer.registry) == 3 and [s.shutdown for s in FakeServer.registry] == [False, True, True]
    assert len([s for s in orch._PERSISTENT_POOL if s is not None]) == 1


def test_single_frame_mode_reuses_one_server(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch, consensus_frames=1)
    assert _go(harness, cfg).success and _go(harness, cfg).success
    assert len(FakeServer.registry) == 1 and FakeServer.registry[0].requests == 2
    assert not FakeServer.registry[0].shutdown
    assert orch._AUTOLABEL_V2_SERVER is None


def test_keep_false_is_the_old_start_and_stop_per_run(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch, keep_detector_servers=False)
    assert _go(harness, cfg).success and _go(harness, cfg).success
    assert len(FakeServer.registry) == 6 and all(s.closed for s in FakeServer.registry)
    assert orch._PERSISTENT_POOL == [] and orch._AUTOLABEL_V2_POOL == []
    first_run_servers = FakeServer.registry[:3]
    assert [s.requests for s in first_run_servers] == [1, 1, 1]


def test_daemon_off_is_the_old_start_and_stop_per_run(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch, sam3_daemon="off")
    assert not orch.keep_detector_servers_active(cfg)
    assert _go(harness, cfg).success and _go(harness, cfg).success
    assert len(FakeServer.registry) == 6 and all(s.closed for s in FakeServer.registry)
    assert orch._PERSISTENT_POOL == []


def test_server_mode_off_never_keeps_servers(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch, autolabel_v2_server="off")
    assert not orch.keep_detector_servers_active(cfg)
    assert _go(harness, cfg).success and FakeServer.registry == []


def test_abort_kills_the_whole_pool(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    assert _go(harness, cfg).success
    pool = list(FakeServer.registry)
    orch.abort_autolabel_v2_server()
    assert all(s.killed for s in pool) and orch._PERSISTENT_POOL == []
    # the next run starts a fresh pool
    assert _go(harness, cfg).success and len(FakeServer.registry) == 6


def test_keyboard_interrupt_in_a_run_kills_the_pool(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    assert _go(harness, cfg).success
    pool = list(FakeServer.registry)

    def interrupted(index):
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        orch.run_detection(interrupted, cfg)
    assert all(s.killed for s in pool) and orch._PERSISTENT_POOL == []
    assert not orch._PERSISTENT_RUN_LOCK.locked()                              # the run lock was released


def test_stop_persistent_pool_closes_gracefully_and_is_idempotent(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    assert _go(harness, cfg).success
    orch.stop_persistent_pool()
    assert all(s.closed and not s.killed for s in FakeServer.registry) and orch._PERSISTENT_POOL == []
    orch.stop_persistent_pool()


def test_stop_while_a_run_holds_the_pool_aborts_instead_of_waiting(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    assert _go(harness, cfg).success
    assert orch._PERSISTENT_RUN_LOCK.acquire(timeout=1)                        # "a run" is using the pool
    try:
        orch.stop_persistent_pool(lock_timeout=0.05)
    finally:
        orch._PERSISTENT_RUN_LOCK.release()
    assert all(s.killed for s in FakeServer.registry) and orch._PERSISTENT_POOL == []


def test_the_pool_is_used_by_one_run_at_a_time(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    held = []
    original = harness.detect

    def detect(argv):
        held.append(orch._PERSISTENT_RUN_LOCK.locked())
        return original(argv)
    harness.detect = detect
    assert _go(harness, cfg).success and held and all(held)
    assert not orch._PERSISTENT_RUN_LOCK.locked()


def test_warm_persistent_pool_spawns_without_a_run_and_the_run_reuses_it(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    assert orch.warm_persistent_pool(cfg) is True and len(FakeServer.registry) == 3
    result = _go(harness, cfg)
    assert result.success and len(FakeServer.registry) == 3
    assert [f["server"] for f in result.snapshot["consensus"]["timeline_s"]["frames"]] == ["reused"] * 3 or \
        [f["server"] for f in result.snapshot["consensus"]["timeline_s"]["frames"]] == ["prestarted"] * 3
    assert orch.warm_persistent_pool(harness.cfg(autolabel_v2_server="on")) is False   # keep not requested


def test_warm_pool_label_is_prestarted_for_the_first_request(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    orch.warm_persistent_pool(cfg)
    labels = [f["server"] for f in _go(harness, cfg).snapshot["consensus"]["timeline_s"]["frames"]]
    assert labels == ["prestarted"] * 3


def test_failed_spawn_leaves_a_one_shot_slot_that_is_retried(tmp_path, monkeypatch):
    harness, cfg = _setup(tmp_path, monkeypatch)
    real = FakeServer.__init__
    state = {"fail": True}

    def flaky(self, cmd, popen=None):
        if state["fail"] and cmd[-3].endswith("persistent_%d_2" % __import__("os").getpid()):
            raise orch.AutolabelV2ServerError("no spawn")
        real(self, cmd, popen)
    monkeypatch.setattr(FakeServer, "__init__", flaky)
    first = _go(harness, cfg)
    assert first.success and [f["server"] for f in first.snapshot["consensus"]["timeline_s"]["frames"]] == [
        "fresh", "none", "fresh"]
    state["fail"] = False
    second = _go(harness, cfg)
    assert [f["server"] for f in second.snapshot["consensus"]["timeline_s"]["frames"]] == [
        "reused", "fresh", "reused"]


# --------------------------------------------------------------------------- parallel downstream
def _strip(snapshot):
    """Snapshot without the timeline and with the per-run directory ids (timestamps) normalised."""
    import re
    snapshot = json.loads(json.dumps(snapshot))
    snapshot["consensus"].pop("timeline_s", None)
    return json.loads(re.sub(r"\d{8}T\d{6}_\d{6}Z_\d+", "RUN", json.dumps(snapshot)))


def test_parallel_downstream_gives_the_same_decision_and_snapshot_as_serial(tmp_path, monkeypatch):
    geom = {"c1": (0.0, 0.0), "c2": (0.001, 0.0), "c3": (0.002, 0.0)}
    harness = Harness(tmp_path, monkeypatch, {"c3": "qd_fail"}, geom)
    out = {}
    for parallel in (False, True):
        cfg = harness.cfg(consensus_parallel_downstream=parallel)
        cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        harness.captured = []
        result = orch.run_detection(harness.next_capture, cfg)
        assert result.success
        out[parallel] = (result, json.loads(cfg.snapshot_path.read_text(encoding="utf-8")))
    (serial, serial_pub), (par, par_pub) = out[False], out[True]
    assert par.capture_id == serial.capture_id
    assert _strip({'consensus': {}, 'a': par.attempts}) == _strip({'consensus': {}, 'a': serial.attempts})
    assert _strip(par_pub) == _strip(serial_pub) and _strip(par.snapshot) == _strip(serial.snapshot)
    assert par.snapshot["consensus"]["timeline_s"]["parallel_downstream"] is True
    assert serial.snapshot["consensus"]["timeline_s"]["parallel_downstream"] is False


def test_parallel_downstream_all_accepted_matches_serial_for_the_chosen_frame(tmp_path, monkeypatch):
    geom = {"c1": (0.0, 0.0), "c2": (0.001, 0.0), "c3": (0.002, 0.0)}
    harness = Harness(tmp_path, monkeypatch, {}, geom)
    published = {}
    for parallel in (False, True):
        cfg = harness.cfg(consensus_parallel_downstream=parallel)
        cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        harness.captured = []
        result = orch.run_detection(harness.next_capture, cfg)
        published[parallel] = _strip(json.loads(cfg.snapshot_path.read_text(encoding="utf-8")))
        assert result.capture_id == "c2"
    assert published[True] == published[False]


def test_parallel_downstream_prerequisite_failure_still_aborts_the_run(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, {})
    original = harness.run_step

    def run_step(title, cmd, capture=False, check=True):
        if "query_depth" in title and "c2" in Path(cmd[cmd.index("--capture-manifest") + 1]).name:
            raise orch.DetectionAbort(2, "query_depth prerequisite")
        return original(title, cmd, capture, check)
    monkeypatch.setattr(orch, "run_step", run_step)
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    result = orch.run_detection(harness.next_capture, cfg)
    assert not result.success and result.exit_code == 2 and not cfg.snapshot_path.exists()


def test_parallel_downstream_scene_rejection_is_that_frames_outcome(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, {"c2": "qd_fail"})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    result = orch.run_detection(harness.next_capture, cfg)
    assert result.success
    attempts = result.snapshot["autolabel_v2_attempts"]["attempts"]
    assert attempts[1]["outcome"] == "rejected" and attempts[1]["stage"] == "query_depth"


def test_parallel_downstream_cancel_aborts_and_publishes_nothing(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    calls = {"n": 0}

    def abort_check():
        calls["n"] += 1
        return calls["n"] > 4          # cancel once the capture loop is done

    result = orch.run_detection(harness.next_capture, cfg, abort_check=abort_check)
    assert not result.success and result.status == "cancelled" and not cfg.snapshot_path.exists()


# --------------------------------------------------------------------------- timeline / TIMING
def test_consensus_timeline_in_the_snapshot_and_one_timing_line(tmp_path, monkeypatch, capsys):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    result = orch.run_detection(harness.next_capture, cfg)
    assert result.success
    timeline = result.snapshot["consensus"]["timeline_s"]
    assert [f["frame"] for f in timeline["frames"]] == [1, 2, 3]
    for frame in timeline["frames"]:
        assert all(isinstance(frame[k], float) for k in STAGES)
        assert [frame[k] for k in STAGES] == sorted(frame[k] for k in STAGES)
        assert frame["server"] == "none" and frame["capture_id"] in ("c1", "c2", "c3")
    assert timeline["decision"] >= max(f["downstream_end"] for f in timeline["frames"])
    assert timeline["publish_start"] >= timeline["decision"]
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("TIMING ")]
    assert len(lines) == 1 and lines[0].startswith("TIMING consensus ")
    for key in ("setup=", "capture=", "detect_max=", "downstream_max=", "publish=", "total=", "servers="):
        assert key in lines[0]
    assert json.loads(Path(cfg.snapshot_path).read_text(encoding="utf-8"))["consensus"]["timeline_s"] == timeline


def test_timeline_marks_a_capture_rejected_frame_with_capture_times_only(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True)

    def next_capture(index):
        if index == 2:
            raise orch.CaptureRejected("c2", ["burst_not_static(max_diff=9.00>6)"], True)
        return harness.next_capture(index)
    result = orch.run_detection(next_capture, cfg)
    assert result.success
    frames = result.snapshot["consensus"]["timeline_s"]["frames"]
    assert set(frames[1]) >= {"capture_start", "capture_end"} and "detect_start" not in frames[1]


def test_single_frame_prints_timing_but_adds_nothing_to_the_snapshot(tmp_path, monkeypatch, capsys):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg(consensus_frames=1)
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    result = orch.run_detection(harness.next_capture, cfg)
    assert result.success
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("TIMING ")]
    assert len(lines) == 1 and lines[0].startswith("TIMING single ")
    for key in ("capture=", "detect=", "downstream=", "publish=", "total=", "server="):
        assert key in lines[0]
    assert "consensus" not in result.snapshot and "timeline" not in json.dumps(result.snapshot)


def test_no_timing_line_when_the_run_fails(tmp_path, monkeypatch, capsys):
    harness = Harness(tmp_path, monkeypatch, {"c1": 2})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    assert not orch.run_detection(harness.next_capture, cfg).success
    assert not [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("TIMING ")]


def test_cli_flags_map_to_the_config():
    parser = orch._build_parser()
    args, _ = parser.parse_known_args(["--keep-detector-servers", "--no-parallel-downstream"])
    cfg = orch.config_from_args(args)
    assert cfg.keep_detector_servers is True and cfg.consensus_parallel_downstream is False
    args, _ = parser.parse_known_args([])
    cfg = orch.config_from_args(args)
    assert cfg.keep_detector_servers is False and cfg.consensus_parallel_downstream is True


# --------------------------------------------------------------------------- capture burst protocol
def _burst_source(harness, calls, timing=None, reject=None):
    def next_capture(index):
        calls.append(("single", index))
        return harness.next_capture(index)

    def burst(n, first_attempt=1):
        calls.append(("burst", n, first_attempt))
        if reject is not None:
            raise reject
        return [harness.next_capture(first_attempt + i) for i in range(n)]
    next_capture.burst = burst
    if timing:
        next_capture.last_burst_timing = timing
    return next_capture


def test_burst_is_called_once_and_all_jobs_are_submitted_after_it(tmp_path, monkeypatch, capsys):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    calls, order = [], []
    src = _burst_source(harness, calls, timing={"grab_s": [0.07, 0.07, 0.07], "write_s": [0.3, 0.31, 0.29]})
    orig = harness.detect

    def detect(argv):
        order.append(("detect", len(calls)))     # the burst call is already complete when any detector runs
        return orig(argv)
    harness.detect = detect
    result = orch.run_detection(src, cfg)
    assert result.success
    assert calls == [("burst", 3, 1)]
    assert all(o[1] == 1 for o in order) and len(order) == 3
    assert [e["attempt"] for e in result.snapshot["autolabel_v2_attempts"]["attempts"]] == [1, 2, 3]
    timeline = result.snapshot["consensus"]["timeline_s"]
    assert timeline["capture_mode"] == "burst"
    assert [f["capture_mode"] for f in timeline["frames"]] == ["burst"] * 3
    assert [f["capture_write_s"] for f in timeline["frames"]] == [0.3, 0.31, 0.29]
    # one capture_end for the whole burst, every detect starts after it
    ends = {f["capture_end"] for f in timeline["frames"]}
    assert len(ends) == 1 and all(f["detect_start"] >= max(ends) for f in timeline["frames"])
    line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("TIMING ")][0]
    assert "capture_mode=burst" in line


def test_without_burst_the_per_frame_path_is_unchanged(tmp_path, monkeypatch, capsys):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    result = orch.run_detection(harness.next_capture, cfg)
    assert result.success and harness.captured == [1, 2, 3]
    timeline = result.snapshot["consensus"]["timeline_s"]
    assert timeline["capture_mode"] == "serial"
    assert "capture_mode=serial" in capsys.readouterr().out


def test_burst_capture_rejected_rejects_every_frame_of_the_burst(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg(consensus_max_bursts=1)
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    calls = []
    src = _burst_source(harness, calls, reject=orch.CaptureRejected("c1", ["burst_not_static(max_diff=9.00>6)"], True))
    result = orch.run_detection(src, cfg)
    assert not result.success and harness.detector_calls == []
    assert calls == [("burst", 3, 1)]


def test_burst_exception_aborts_the_run_without_detector_jobs(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    src = _burst_source(harness, [], reject=TimeoutError("no fresh synced frame"))
    with pytest.raises(TimeoutError):
        orch.run_detection(src, cfg)
    assert harness.detector_calls == []


def test_burst_reusing_a_capture_id_fails_closed(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)

    def next_capture(index):
        raise AssertionError
    next_capture.burst = lambda n, first=1: [harness.captures[0]] * n
    result = orch.run_detection(next_capture, cfg)
    assert not result.success and "already used" in result.reason
