"""Finding 4/2/3 pure logic: per-joint freshness, standstill on fresh samples, coordinator policy, cancel decode."""
import numpy as np
import pytest

import cin_checks as c

NAMES = [f"j{i}" for i in range(12)]


def vals(v=0.0):
    return {n: v for n in NAMES}


def recv(t, **over):
    d = {n: t for n in NAMES}
    d.update(over)
    return d


def test_fresh_joint_vector_requires_every_joint_fresh():
    now = 100.0
    assert c.fresh_joint_vector(vals(), recv(now - 0.1), NAMES, now) is not None
    assert c.fresh_joint_vector(vals(), recv(now - 0.1, j7=now - 2.0), NAMES, now) is None          # ONE stale joint
    assert c.fresh_joint_vector(vals(), {n: now for n in NAMES[:-1]}, NAMES, now) is None            # one never received
    v = vals()
    del v["j3"]
    assert c.fresh_joint_vector(v, recv(now), NAMES, now) is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, "x"])
def test_fresh_joint_vector_rejects_nonfinite(bad):
    v = vals()
    v["j2"] = bad
    assert c.fresh_joint_vector(v, recv(100.0), NAMES, 100.0) is None


def samples(now, n=30, span=1.2, jitter=0.0, skip=()):
    ts = np.linspace(now - span, now - 0.02, n)
    return [(t, np.full(12, 0.5) + jitter * np.sin(40 * t)) for i, t in enumerate(ts) if i not in skip]


def test_standstill_verdict_cases():
    now = 50.0
    assert c.standstill_verdict(samples(now), now)[0]
    assert not c.standstill_verdict(samples(now, jitter=0.01), now)[0]                      # moving
    assert not c.standstill_verdict(samples(now, n=2), now)[0]                              # too few samples
    assert not c.standstill_verdict([(t, q) for t, q in samples(now) if now - t < 0.6], now)[0]   # does not cover the window
    s = samples(now)
    assert not c.standstill_verdict([(t - 0.0, q) for t, q in s[:-12]], now)[0]             # newest sample 0.5 s old
    gap = [x for i, x in enumerate(samples(now, n=40)) if not (10 <= i <= 26)]
    assert "gap" in c.standstill_verdict(gap, now)[1]                                        # a hole in the window
    nan = samples(now)
    nan[5] = (nan[5][0], np.full(12, np.nan))
    assert not c.standstill_verdict(nan, now)[0]


def test_coordinator_gate_age_and_latch():
    assert c.coordinator_gate(0, 0.9, "real")[0]
    assert not c.coordinator_gate(0, 1.5, "real")[0]                  # real: 1 s
    assert c.coordinator_gate(0, 1.5, "mock")[0]                      # mock keeps the 5 s limit
    assert not c.coordinator_gate(0, float("nan"), "real")[0]
    assert not c.coordinator_gate(0, 0.1, "real", stop_latched=True)[0]
    assert not c.coordinator_gate(2, 0.1, "mock", stop_latched=True)[0]


def test_coordinator_run_failure_policy():
    f = c.coordinator_run_failure
    now = 10.0
    assert f((0, now - 0.1, False), now, "real", True, 1) is None
    assert f((2, now - 0.1, False), now, "real", True, 1) is None
    assert "1 s" in f((0, now - 1.2, False), now, "real", True, 1) or "s old" in f((0, now - 1.2, False), now, "real", True, 1)
    assert "latched" in f((0, now, True), now, "real", True, 1)
    for st, name in ((1, "PLANNING"), (3, "WAITING_BARRIER"), (4, "EXECUTING"), (5, "STOPPED")):
        assert name in f((st, now, False), now, "real", True, 1)
    assert f((5, now, False), now, "real", True, 1, allow_stopped=True) is None
    assert "disappeared" in f((0, now, False), now, "real", True, 0)
    assert "no coordinator status" in f(None, now, "real", False, None)
    assert f(None, now, "mock", False, None) is None
    assert "disappeared" in f(None, now, "mock", True, None)
    assert f((0, now - 3.0, False), now, "mock", False, None) is None      # mock that never published: no staleness rule... only when seen
    assert f((0, now - 3.0, False), now, "mock", True, 1)                    # mock that did publish: stale -> cancel


def test_cancel_confirmation_needs_a_terminal_result():
    assert c.cancel_confirmed(5) and c.cancel_confirmed(4) and c.cancel_confirmed(6)
    for s in (None, 1, 2, 3, 0):
        assert not c.cancel_confirmed(s)
