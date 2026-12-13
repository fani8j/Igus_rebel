"""Round 4: regression tests for the review findings G1 / G2 / G3 / G4 / D2 / D3 of REVIEW_4B (manager side).  Each of them fails on the
round-3 code."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from vla_hub.robot import manager as M
from vla_hub.robot.proc import GroupProcess

from test_robot_manager_real import SPEC, ctl, enable, mgr, wait_for       # noqa: F401  (fixtures are used by name)


# ------------------------------------------------------------------------------------------------ G2
@pytest.mark.parametrize("action", ["disable", "stop", "control"])
def test_an_enable_cancelled_before_its_attempt_token_was_taken_is_refused_g2(mgr, monkeypatch, action):
    """The window between the control-generation check and the first use of the token: a disable / stop / control change there used
    to be invisible (the token was taken AFTER it) and the enable then succeeded."""
    orig = mgr._target
    fired = []

    def target(name):
        if not fired:
            fired.append(True)
            {"disable": lambda: mgr.disable_real("interleaved"), "stop": mgr.stop, "control": lambda: mgr.control_changed("interleaved")}[action]()
        return orig(name)

    monkeypatch.setattr(mgr, "_target", target)
    with pytest.raises(M.ManagerRefused, match="cancelled"):
        mgr.enable_real("simreal", "arm_left")
    assert fired and mgr._enable is None


# ------------------------------------------------------------------------------------------------ G1
class FakeProc:
    started, shutdowns = [], []

    def __init__(self, argv, env, cwd=None, log_path=None, **kw):
        self.argv, self.pid, self.pgid, self.returncode = argv, 4242, 4242, None
        self.tail = []

    def open_log(self):
        pass

    def close_log(self):
        pass

    def start(self):
        FakeProc.started.append(self.argv)
        return 4242

    def alive(self):
        return bool(FakeProc.started)

    def anything_alive(self):
        return bool(FakeProc.started)

    def shutdown(self, **kw):
        FakeProc.shutdowns.append(kw)
        return True


@pytest.fixture
def fake_stack(mgr, monkeypatch):
    FakeProc.started, FakeProc.shutdowns = [], []
    monkeypatch.setattr(M, "GroupProcess", FakeProc)
    monkeypatch.setattr(mgr, "domain_nodes", lambda tg, spin_s=2.0: [])
    return mgr


def test_a_stack_start_validates_the_control_generation_where_it_commits_g1(fake_stack):
    m = fake_stack
    gen = [1]
    m.control_generation_source = lambda: gen[0]
    real_nodes = m.domain_nodes

    def slow_discovery(tg, spin_s=2.0):                 # the page loses control while the (slow) domain discovery runs
        gen[0] = 2
        return real_nodes(tg, spin_s)

    m.domain_nodes = slow_discovery
    with pytest.raises(M.ManagerRefused, match="controlling page changed"):
        m.start_stack("mock", generation=1)
    assert FakeProc.started == [] and "mock" not in m._stacks                       # nothing was started
    gen[0] = 2
    m.domain_nodes = real_nodes
    assert m.start_stack("mock", generation=2)["state"] == "running" and len(FakeProc.started) == 1
    with pytest.raises(M.ManagerRefused, match="already running"):
        m.start_stack("mock", generation=2)


def test_a_stack_stop_validates_the_control_generation_g1(fake_stack):
    m = fake_stack
    m.control_generation_source = lambda: 2
    m._stacks["mock"] = {"proc": FakeProc(["x"], {}), "started": 0.0, "log": "x"}
    FakeProc.started.append("x")
    with pytest.raises(M.ManagerRefused, match="controlling page changed"):
        m.stop_stack("mock", generation=1)
    with pytest.raises(M.ManagerRefused, match="no control generation"):
        m.stop_stack("mock")
    assert FakeProc.shutdowns == []                                                  # the stale page stopped nothing
    m.stop_stack("mock", generation=2)
    assert len(FakeProc.shutdowns) == 1


def test_the_api_passes_the_control_generation_to_the_stack_stop_g1(tmp_path):
    from vla_hub.robot_api import RobotApi
    seen = {}

    class Mgr:
        supports_control_generation = True
        control_generation_source = None
        import threading as _t
        _lock = _t.RLock()

        def job(self):
            return {"state": "idle"}

        def targets(self):
            return [{"name": "mock", "kind": "mock", "allow_motion": True}]

        def stop_stack(self, target, int_grace=15.0, generation=None):
            seen["generation"] = generation
            return {"state": "none"}

    api = RobotApi(None, Mgr(), ros_check=lambda: (True, None))
    gen = api.control.controller_generation  # noqa: F841
    api.control.take("pageA", False)
    api.control.touch("pageA") if hasattr(api.control, "touch") else None
    api.a_stop_stack(target="mock", generation=7)
    assert seen["generation"] == 7


# ------------------------------------------------------------------------------------------------ G3
def _js(mgr, events):
    js = M._Job(SPEC, [], mgr.store / "x", {}, mgr._target("simreal"))
    js.guard_events = list(events)
    return js


REV_OK = {"event": "revoked", "uuid": "u", "reason": "software stop", "revoked_by_guard": True, "terminal_seen": True, "standstill_verified": True}


def test_a_stopped_result_needs_proof_in_the_revocation_report_g3(mgr):
    assert mgr._guard_finding(_js(mgr, [REV_OK]), "stopped") is None                                  # proven: the expected end of a software stop
    assert mgr._guard_finding(_js(mgr, [dict(REV_OK, never_seen_sender_gone=True, terminal_seen=False)]), "stopped") is None
    f = mgr._guard_finding(_js(mgr, [dict(REV_OK, standstill_verified=False)]), "stopped")
    assert f and "standstill was not verified" in f
    f = mgr._guard_finding(_js(mgr, [dict(REV_OK, terminal_seen=False)]), "stopped")
    assert f and "end of the goal was not shown" in f
    f = mgr._guard_finding(_js(mgr, [{k: v for k, v in REV_OK.items() if k != "standstill_verified"}]), "stopped")
    assert f and "lacks proof" in f                                                                    # a missing field is no proof
    assert mgr._guard_finding(_js(mgr, [REV_OK]), "completed")                                         # a revoked lease still fails a completed result


def test_a_raw_stopped_result_with_an_unproven_revocation_is_failed_g3(mgr):
    js = _js(mgr, [dict(REV_OK, standstill_verified=False)])
    js.raw_result, js.raw_t = {"event": "result", "status": "stopped", "reason": "stopped by Software stop"}, time.monotonic()
    mgr._agent_info["simreal"] = {"status": {"state": "free"}, "t_rx": time.monotonic()}
    js.guard_events.append({"event": "lease", "uuid": "u"})
    mgr._reconcile_real_result(js, time.monotonic())
    assert js.state == "finished" and js.result["status"] == "failed" and js.result["downgraded_from"] == "stopped"
    js2 = _js(mgr, [{"event": "lease", "uuid": "u"}, REV_OK])
    js2.raw_result, js2.raw_t = {"event": "result", "status": "stopped", "reason": "stopped by Software stop"}, time.monotonic()
    mgr._reconcile_real_result(js2, time.monotonic())
    assert js2.result["status"] == "stopped"


# ------------------------------------------------------------------------------------------------ G4
@pytest.mark.parametrize("bad", ["missing", "7", 7.5, True, 0, -3, None, [1]])
def test_a_protocol_line_without_a_valid_sequence_number_is_never_processed_g4(mgr, bad):
    r = enable(mgr)
    mgr.start(SPEC, epoch=r["epoch"])
    wait_for(lambda: mgr.job()["awaiting"], what="await")
    js = mgr._job
    aw = dict(mgr.job()["awaiting"])
    for ev in ({"event": "result", "status": "failed", "reason": "forged", "exit_code": 3},
               {"event": "await", "step": "replay", "nonce": "forged"},
               {"event": "progress", "phase": "replay", "t": 1, "total": 2}):
        if bad != "missing":
            ev = dict(ev, seq=bad)
        mgr._on_job_line(js, json.dumps(ev))
    j = mgr.job()
    assert j["state"] == "awaiting_confirm" and j["awaiting"]["nonce"] == aw["nonce"] and j["result"] is None and j["last_progress"] is None
    assert any("without a valid sequence number" in l for l in j["proc_tail"])


# ------------------------------------------------------------------------------------------------ D2
def test_no_disk_access_under_the_shared_lock_d2(mgr, monkeypatch):
    """A stalled disk must not hold the manager lock: the log tail is read outside it and run.json is patched by its own thread."""
    r = enable(mgr)
    mgr.start(SPEC, epoch=r["epoch"])
    wait_for(lambda: mgr.job()["awaiting"], what="await")
    js = mgr._job
    owned = []
    orig_tail = M.RobotManager._log_tail

    def tail(lf, *a, **k):
        owned.append(mgr._lock._is_owned())
        return orig_tail(lf, *a, **k)

    monkeypatch.setattr(M.RobotManager, "_log_tail", staticmethod(tail))
    assert isinstance(mgr.job()["log_tail"], list)
    assert owned == [False]                                                                               # not read under the manager lock
    # run.json patches go through a queue: a blocked write holds nothing the stop path needs
    gate, entered = threading.Event(), threading.Event()
    real_replace = os.replace

    def stalled_replace(a, b):
        entered.set()
        gate.wait(10)
        return real_replace(a, b)

    (js.run_dir / "run.json").write_text(json.dumps({"status": "running"}))
    monkeypatch.setattr(M.os, "replace", stalled_replace)
    mgr._on_job_line(js, json.dumps({"event": "result", "seq": 5000, "status": "stopped", "reason": "x", "exit_code": 130}))
    try:
        assert entered.wait(5.0)                                                                          # the record thread is stuck in the write
        done = {}

        def probe():
            done["job"] = mgr.job()["state"]
            done["stop"] = mgr.stop()["ok"]

        t = threading.Thread(target=probe, daemon=True)
        t.start()
        t.join(3.0)
        assert not t.is_alive(), "job() / stop() blocked behind a stalled run.json write"
        assert done["stop"] is True
    finally:
        gate.set()
        monkeypatch.undo()
    assert mgr.flush_records(5.0)


# ------------------------------------------------------------------------------------------------ D3
def test_a_job_that_does_not_read_its_stdin_cannot_hold_the_manager_lock_d3(mgr):
    tg = mgr._target("mock")
    js = M._Job(SPEC, [], mgr.store / "x", {}, tg)
    js.proc = GroupProcess([sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ), stdin=True)
    js.proc.start()
    js.state, js.awaiting = "awaiting_confirm", {"step": "confirm", "nonce": "n1"}
    js.await_nonce, js.await_since = "n1", time.monotonic()
    mgr._job = js
    try:
        for i in range(40):                                                                               # fill the pipe and the queue
            js.proc.send({"cmd": "x", "pad": "a" * 80000})
        out = {}

        def confirm():
            out["r"] = mgr.confirm("confirm", "n1")

        t = threading.Thread(target=confirm, daemon=True)
        t.start()
        t.join(3.0)
        assert not t.is_alive(), "confirm() blocked on the child's pipe while holding the manager lock"
        assert out["r"]["ok"] is False and "not reachable" in out["r"]["reason"]
        assert mgr.stop()["ok"] is True                                                                   # the stop path is not behind it
    finally:
        mgr._job = None
        js.proc.shutdown(int_grace=0.5, term_grace=0.5)


# ------------------------------------------------------------------------------------------------ round 5, 1.4: run.json patches are retried, a failure is kept and shown
def _run_dir(mgr, name="r5"):
    d = mgr.store / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps({"status": "completed", "reason": "ok"}))
    return d


def _fail_replace(monkeypatch, n):
    """os.replace (as the manager sees it) fails the first n times with OSError, then works."""
    real, left = os.replace, [n]

    def flaky(a, b):
        if left[0] > 0:
            left[0] -= 1
            raise OSError(28, "No space left on device (test)")
        return real(a, b)

    monkeypatch.setattr(M.os, "replace", flaky)
    return left


def test_a_failed_run_record_patch_is_retried_and_then_written_round5(mgr, monkeypatch):
    monkeypatch.setattr(M.RobotManager, "RECORD_RETRY_PAUSE_S", 0.01)
    d = _run_dir(mgr)
    left = _fail_replace(monkeypatch, 2)                                      # fewer failures than attempts
    mgr._queue_record(d, {"status": "failed", "reason": "downgraded"})
    assert mgr.flush_records(5.0) is True and left[0] == 0
    assert json.loads((d / "run.json").read_text())["status"] == "failed"      # the downgrade is on disk
    assert mgr.record_state(d)["saved"] is True


def test_a_patch_that_cannot_be_written_is_kept_as_record_not_saved_and_rides_on_the_next_one_round5(mgr, monkeypatch):
    monkeypatch.setattr(M.RobotManager, "RECORD_RETRY_PAUSE_S", 0.01)
    d = _run_dir(mgr)
    left = _fail_replace(monkeypatch, 10_000)
    mgr._queue_record(d, {"status": "failed", "reason": "downgraded"})
    assert mgr.flush_records(5.0) is False                                    # a failure is not "flushed"
    st = mgr.record_state(d)
    assert st["saved"] is False and "No space left" in st["error"] and "status" in st["fields"] and st["pending"] == 0
    assert json.loads((d / "run.json").read_text())["status"] == "completed"    # still the stale record
    left[0] = 0                                                                # the disk recovers: the next patch of this run carries the lost one
    mgr._queue_record(d, {"extra": 1})
    assert mgr.flush_records(5.0) is True
    rec = json.loads((d / "run.json").read_text())
    assert rec["status"] == "failed" and rec["reason"] == "downgraded" and rec["extra"] == 1
    assert mgr.record_state(d)["saved"] is True


def test_a_run_without_run_json_has_nothing_to_patch_and_is_not_a_failed_write_round5(mgr, monkeypatch):
    monkeypatch.setattr(M.RobotManager, "RECORD_RETRY_PAUSE_S", 5.0)                  # no retry pause may be spent on it
    d = mgr.store / "norecord"
    d.mkdir()
    t0 = time.monotonic()
    mgr._queue_record(d, {"status": "failed"})
    assert mgr.flush_records(5.0) is True and time.monotonic() - t0 < 2.0
    st = mgr.record_state(d)
    assert st["saved"] is True and st["no_record"] is True and not (d / "run.json").exists()


def test_the_job_status_carries_the_record_fact_round5(mgr, monkeypatch):
    monkeypatch.setattr(M.RobotManager, "RECORD_RETRY_PAUSE_S", 0.01)
    d = _run_dir(mgr, "jobrec")
    js = M._Job(SPEC, [], d, {}, mgr._target("mock"))
    js.proc = GroupProcess([sys.executable, "-c", "import time; time.sleep(30)"], dict(os.environ))
    js.proc.start()
    mgr._job = js
    try:
        assert mgr.job()["record"] == {"saved": True, "no_record": False, "pending": 0, "error": None, "fields": [], "since": None}
        _fail_replace(monkeypatch, 10_000)
        mgr._queue_record(d, {"status": "failed"})
        mgr.flush_records(5.0)
        rec = mgr.job()["record"]
        assert rec["saved"] is False and rec["error"] and rec["fields"] == ["status"]
    finally:
        monkeypatch.undo()
        mgr._job = None
        js.proc.shutdown(int_grace=0.5, term_grace=0.5)


def test_retrying_a_patch_never_holds_the_manager_lock_round5(mgr, monkeypatch):
    monkeypatch.setattr(M.RobotManager, "RECORD_RETRY_PAUSE_S", 0.3)
    d = _run_dir(mgr, "lockfree")
    _fail_replace(monkeypatch, 3)
    mgr._queue_record(d, {"status": "failed"})
    time.sleep(0.1)                                                           # the worker is in its retry pause
    t0 = time.monotonic()
    assert mgr.job()["state"] in ("idle", "planning", "finished") and mgr.stop()["ok"] is True
    assert time.monotonic() - t0 < 0.25
    assert mgr.flush_records(5.0) is True


def test_the_queue_is_drained_before_the_record_worker_exits_round5(mgr, monkeypatch):
    dirs = [_run_dir(mgr, f"drain{i}") for i in range(5)]
    gate, entered = threading.Event(), threading.Event()
    real = os.replace

    def slow(a, b):
        entered.set()
        gate.wait(10)
        return real(a, b)

    monkeypatch.setattr(M.os, "replace", slow)
    for d in dirs:
        mgr._queue_record(d, {"status": "stopped"})
    assert entered.wait(5.0)
    with mgr._lock:
        mgr._closed = True                                                    # what shutdown() does before it flushes
    with mgr._rec_cv:
        mgr._rec_cv.notify_all()
    gate.set()
    mgr._rec_thread.join(10.0)
    assert not mgr._rec_thread.is_alive()
    assert all(json.loads((d / "run.json").read_text())["status"] == "stopped" for d in dirs)
