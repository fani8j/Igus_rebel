"""Automatic knife trigger: pulse both at run start, each believed-on knife at run end / stop / shutdown."""
import time

import pytest

from dual_cut_ui import bridge as B
from helpers import Env


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path, knife_auto_enabled=True)
    yield e
    e.close()


def settle(env, n, timeout=3.0):
    """Wait until n set_digital_output writes were attempted, then let any extra (wrong) write show up."""
    end = time.time() + timeout
    while time.time() < end and len(env.bridge.dout_calls) < n:
        time.sleep(0.01)
    env.core.join_background(3)
    time.sleep(0.1)
    return list(env.bridge.dout_calls)


def per_arm(calls, arm):
    return [(o, on) for a, o, on in calls if a == arm]


def run(env, state=B.STATE_EXECUTING):
    env.bridge.push_status(state=state)


def test_start_and_normal_end_pulse_both(env):
    run(env)
    calls = settle(env, 4)
    for arm in B.ARMS:
        assert per_arm(calls, arm) == [(30, True), (30, False)]
    assert env.core.state("op")["knife"] == {"auto": True, "left": "on", "right": "on"}
    run(env, B.STATE_EXECUTING)                      # still the same run: no new pulse
    env.bridge.push_status(state=B.STATE_IDLE)
    calls = settle(env, 8)
    for arm in B.ARMS:
        assert per_arm(calls, arm) == [(30, True), (30, False)] * 2
    assert env.core.state("op")["knife"]["left"] == "off"


def test_stop_plus_stopped_end_do_not_double(env):
    run(env)
    settle(env, 4)
    env.core.software_stop("op")
    env.bridge.push_status(state=B.STATE_STOPPED)    # run end right after the stop
    calls = settle(env, 8)
    for arm in B.ARMS:
        assert per_arm(calls, arm) == [(30, True), (30, False)] * 2
    assert env.core.state("op")["knife"]["right"] == "off"


def test_stopped_end_alone(env):
    run(env)
    settle(env, 4)
    env.bridge.push_status(state=B.STATE_STOPPED)
    calls = settle(env, 8)
    assert per_arm(calls, "left") == [(30, True), (30, False)] * 2


def test_failed_write_is_unknown_alert_and_no_auto_pulse(env):
    env.bridge.dout_fail.add(("left", True))
    run(env)
    calls = settle(env, 4)
    assert per_arm(calls, "left") == [(30, True), (30, False)]           # the low write is attempted anyway
    k = env.core.state("op")["knife"]
    assert (k["left"], k["right"]) == ("unknown", "on")
    alert = env.core.state("op")["alert"]
    assert "KNIFE STATE UNKNOWN on left" in alert["message"]
    env.bridge.push_status(state=B.STATE_IDLE)
    calls = settle(env, 6)
    assert len(per_arm(calls, "left")) == 2                              # no pulse for unknown
    assert len(per_arm(calls, "right")) == 4
    run(env)                                                             # next run: unknown arm still not pulsed
    calls = settle(env, 8)
    assert len(per_arm(calls, "left")) == 2
    assert len(per_arm(calls, "right")) == 6


def test_i_checked_resets_and_next_start_pulses(env):
    env.bridge.dout_fail.add(("left", None))
    run(env)
    settle(env, 4)
    env.bridge.push_status(state=B.STATE_IDLE)
    settle(env, 6)
    assert env.core.state("op")["knife"]["left"] == "unknown"
    env.bridge.dout_fail.clear()
    code, r = env.act("knives_checked_off")
    assert code == 200 and env.core.state("op")["knife"]["left"] == "off"
    n = len(env.bridge.dout_calls)
    run(env)
    calls = settle(env, n + 4)
    assert per_arm(calls, "left")[-2:] == [(30, True), (30, False)]
    assert env.core.state("op")["knife"]["left"] == "on"


def test_checked_requires_operator(env):
    code, _ = env.act("knives_checked_off", page="other")
    assert code == 403


def test_shutdown_pulses_believed_on(env):
    run(env)
    settle(env, 4)
    env.core.shutdown()
    calls = settle(env, 8)
    assert per_arm(calls, "left") == [(30, True), (30, False)] * 2


def test_disabled_writes_nothing(tmp_path):
    e = Env(tmp_path, knife_auto_enabled=False)
    try:
        run(e)
        e.bridge.push_status(state=B.STATE_IDLE)
        e.core.software_stop("op")
        e.core.join_background(3)
        time.sleep(0.1)
        assert e.bridge.dout_calls == []
    finally:
        e.close()
