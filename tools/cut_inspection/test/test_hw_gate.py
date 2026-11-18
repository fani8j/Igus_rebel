"""IO.hw_preflight / hw_run_failures with fake HardwareState messages (needs rclpy importable; skipped otherwise)."""
import collections
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("rclpy")
import cin_io  # noqa: E402


def msg(seq, **kw):
    d = dict(component="arm_left_hw", connected=True, activated=True, latched=False, latch_reason="", status_fresh=True, status_age_s=0.01,
             move_active=False, move_stop_pending=False, drives_disabled_mask=0, status_sequence=seq)
    d.update(kw)
    return SimpleNamespace(**d)


def make(msgs_by_comp):
    io = cin_io.IO.__new__(cin_io.IO)
    io.hw_msgs = {c: collections.deque(ms, maxlen=200) for c, ms in msgs_by_comp.items()}
    return io


def now_msgs(seqs, **kw):
    t = time.monotonic()
    return [(t - 0.5 + 0.1 * i, msg(s, **kw)) for i, s in enumerate(seqs)]


def test_preflight_healthy():
    io = make({"arm_left_hw": now_msgs([10, 11, 12, 13, 14])})
    assert io.hw_preflight(["arm_left_hw"]) == []


@pytest.mark.parametrize("kw,needle", [({"latched": True, "latch_reason": "x"}, "latched"), ({"connected": False}, "connected"),
                                       ({"activated": False}, "activated"), ({"status_fresh": False}, "status_fresh"),
                                       ({"drives_disabled_mask": 4}, "drives_disabled"), ({"move_active": True}, "move_active")])
def test_preflight_unhealthy(kw, needle):
    io = make({"arm_left_hw": now_msgs([10, 11, 12, 13, 14], **kw)})
    assert any(needle in f for f in io.hw_preflight(["arm_left_hw"]))


def test_preflight_frozen_sequence_and_missing():
    io = make({"arm_left_hw": now_msgs([10, 10, 10, 10, 10])})
    assert any("frozen" in f for f in io.hw_preflight(["arm_left_hw"]))
    assert any("no igus_rebel_msgs/HardwareState" in f for f in make({}).hw_preflight(["arm_left_hw"]))
    assert any("no hardware component owns" in f for f in make({}).hw_preflight([]))


def test_preflight_stale_messages_ignored():
    t = time.monotonic()
    io = make({"arm_left_hw": [(t - 10 + i * 0.1, msg(i)) for i in range(5)]})
    assert io.hw_preflight(["arm_left_hw"])                       # all older than 1.5 s: treated as no data


def test_run_failures():
    io = make({"arm_left_hw": now_msgs([1, 2, 3])})
    assert io.hw_run_failures(["arm_left_hw"]) == []
    io = make({"arm_left_hw": now_msgs([1, 2, 3], latched=True, latch_reason="stall")})
    assert any("latched" in f for f in io.hw_run_failures(["arm_left_hw"]))
    io = make({"arm_left_hw": now_msgs([1, 2, 3], move_active=True)})
    assert any("another motion source" in f for f in io.hw_run_failures(["arm_left_hw"]))
    t = time.monotonic()
    io = make({"arm_left_hw": [(t - 2.0, msg(1))]})
    assert any("no HardwareState message" in f for f in io.hw_run_failures(["arm_left_hw"]))
    assert any("no HardwareState message" in f for f in make({}).hw_run_failures(["arm_left_hw"]))
