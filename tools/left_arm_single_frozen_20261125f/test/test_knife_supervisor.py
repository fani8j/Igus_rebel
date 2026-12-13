"""KnifeCore (no ROS): bounded ON, heartbeat loss, status triggers, loud OFF failure, with a fake DOUT and clock."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import knife_supervisor as ks  # noqa: E402


class Fake:
    def __init__(self):
        self.t = 100.0
        self.line = False
        self.writes = []
        self.fail_off = 0
        self.fail_on = False
        self.logs = []

    def clock(self):
        return self.t

    def write(self, on):
        self.writes.append(on)
        if on and self.fail_on:
            return False, "no response"
        if not on and self.fail_off > 0:
            self.fail_off -= 1
            return False, "no response"
        self.line = on
        return True, "ok"

    def core(self, **kw):
        return ks.KnifeCore(self.write, clock=self.clock, log=self.logs.append, **kw)


def armed(f, core, max_on=30.0, off_after=4):
    core.heartbeat("S")
    return core.command_on(max_on, off_after, "S")


def test_on_needs_a_live_heartbeat_of_the_same_session():
    f = Fake()
    core = f.core()
    assert not core.command_on(10, 4, "S")[0] and f.writes == []          # no heartbeat
    core.heartbeat("OTHER")
    assert not core.command_on(10, 4, "S")[0] and f.line is False          # other session
    core.heartbeat("S")
    assert core.command_on(10, 4, "S")[0] and f.line is True
    assert not f.core().command_on(0, 4, "S")[0] and not f.core().command_on(float("nan"), 4, "S")[0]


def test_bounded_lifetime_and_hard_cap():
    f = Fake()
    core = f.core()
    assert armed(f, core, max_on=1000.0)[0]
    f.t += 89.0
    core.heartbeat("S"); core.tick()
    assert f.line is True
    f.t += 2.0                                                              # 91 s > hard cap 90 s
    core.heartbeat("S"); core.tick()
    assert f.line is False and core.state == "off" and "max_on_s" in core.reason


def test_rearm_extends_the_deadline():
    f = Fake()
    core = f.core()
    armed(f, core, max_on=10.0)
    f.t += 8.0
    core.heartbeat("S")
    assert core.command_on(10.0, 4, "S")[0]
    f.t += 8.0
    core.heartbeat("S"); core.tick()
    assert f.line is True
    f.t += 3.0
    core.heartbeat("S"); core.tick()
    assert f.line is False


def test_heartbeat_loss_switches_off():
    f = Fake()
    core = f.core(hb_timeout_s=3.0)
    armed(f, core)
    f.t += 2.0; core.tick()
    assert f.line is True
    f.t += 2.0; core.tick()                                                  # 4 s without heartbeat
    assert f.line is False and "heartbeat" in core.reason


def test_session_change_and_unresolved_heartbeat_switch_off():
    f = Fake()
    core = f.core()
    armed(f, core)
    core.heartbeat("RESTARTED")
    core.tick()
    assert f.line is False
    armed(f, core)
    core.heartbeat("S", unresolved=True)
    assert f.line is False


def test_status_triggers():
    for status in ({"state": "aborted"}, {"state": "unresolved"}, {"state": "done"},
                   {"executed": [{"index": 4, "ok": True}]}, {"session_id": "X", "state": "idle"}):
        f = Fake()
        core = f.core()
        armed(f, core)
        core.status(status)
        assert f.line is False, status
    f = Fake()
    core = f.core()
    armed(f, core)
    core.status({"session_id": "S", "state": "idle", "executed": [{"index": 3, "ok": True}]})   # before the FINISH step
    assert f.line is True


def test_failed_off_is_loud_and_retried():
    f = Fake()
    core = f.core(off_retry_s=1.0)
    armed(f, core)
    f.fail_off = 100
    core.status({"state": "aborted"})
    assert core.state == "error" and "FAILED" in core.error and any("!!!" in m for m in f.logs)
    assert not core.command_on(10, 4, "S")[0]                                 # no ON while OFF is unconfirmed
    n = len(f.writes)
    f.t += 0.5; core.tick()
    assert len(f.writes) == n                                                 # not yet
    f.t += 1.0; core.tick()
    assert len(f.writes) > n and core.state == "error"                        # retried, still failing
    f.fail_off = 0
    f.t += 1.1; core.tick()
    assert core.state == "off" and f.line is False and core.error == ""


def test_on_write_failure_ends_off_and_shutdown_switches_off():
    f = Fake()
    core = f.core()
    core.heartbeat("S")
    f.fail_on = True
    ok, text = core.command_on(10, 4, "S")
    assert not ok and core.state == "off" and f.line is False
    f.fail_on = False
    core.heartbeat("S")
    core.command_on(10, 4, "S")
    core.shutdown()
    assert f.line is False and core.snapshot()["readback"] == "unavailable"
