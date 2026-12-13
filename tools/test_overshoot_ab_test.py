"""Tests of the pure functions of overshoot_ab_test.py (no ROS).

    cd tools && python3 -m pytest -p no:anyio test_overshoot_ab_test.py
"""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import overshoot_ab_test as ab  # noqa: E402

Q0 = np.radians([0, -30, 60, 0, 45, 0])


def test_triangle_shape_and_single_joint():
    k = ab.triangle_knots(Q0, 2, math.radians(5), -1)
    assert k.shape == (8, 6)
    assert k[3, 2] - Q0[2] == pytest.approx(-math.radians(5))
    assert k[7] == pytest.approx(Q0)
    others = [0, 1, 3, 4, 5]
    assert np.abs(k[:, others] - Q0[others]).max() == 0


def test_step_dt_rule():
    k = ab.triangle_knots(Q0, 0, math.radians(5))
    # jump 5/4 deg = 0.0218 rad -> /0.2 = 0.109 > 0.0875
    assert ab.knot_step_dt(Q0, k, 0.0875, 0.2) == pytest.approx(math.radians(1.25) / 0.2)
    assert ab.knot_step_dt(Q0, k, 0.5, 0.2) == 0.5


def test_pwl_plan_timing_and_peak():
    p = ab.build_plan(Q0, 0, 5, 1, "pwl")
    assert p["vel"] is None and len(p["send_pos"]) == 8
    assert p["send_times"][0] == pytest.approx(p["step_dt"])
    assert p["peak_vel"] == pytest.approx(0.2, rel=1e-6)
    assert ab.plan_refusals(p, Q0, 0, 5, 0.4) == []


def test_smooth_plan_respects_limits():
    for amax in (0.4, 0.8):
        p = ab.build_plan(Q0, 1, 5, -1, "smooth", max_joint_acc=amax)
        assert p["peak_acc"] <= amax * 1.001 and p["peak_vel"] <= 0.2 * 1.001
        assert p["vel"][0].max() == 0 and p["vel"][-1].max() == 0
        assert p["send_pos"][-1] == pytest.approx(Q0)
        assert p["duration"] > 8 * p["step_dt"] - 1e-9
        assert ab.plan_refusals(p, Q0, 1, 5, amax) == []


def test_refusals():
    p = ab.build_plan(Q0, 0, 5, 1, "pwl")
    assert ab.plan_refusals(None, Q0, 0, 8.5, 0.4)
    assert ab.plan_refusals(None, Q0, 0, 5, 1.2)
    assert ab.plan_refusals(None, Q0, 0, 0, 0.4)
    p2 = dict(p, peak_vel=0.3)
    assert any("peak velocity" in e for e in ab.plan_refusals(p2, Q0, 0, 5, 0.4))
    bad = dict(p, send_pos=p["send_pos"].copy())
    bad["send_pos"][2, 4] += 0.01
    assert any("other than" in e for e in ab.plan_refusals(bad, Q0, 0, 5, 0.4))
    assert ab.plan_refusals(ab.build_plan(Q0, 0, 8, 1, "pwl"), Q0, 0, 8, 0.4) == []   # 8 deg is the allowed maximum
    fast = ab.build_plan(Q0, 0, 5, 1, "pwl", step_dt=0.05, max_joint_vel=0.4)   # timing driven by a higher vel limit -> 0.4 rad/s
    assert any("peak velocity" in e for e in ab.plan_refusals(fast, Q0, 0, 5, 0.4))
    home = np.array([0.6044, 0.3075, 1.0552, -0.3328, 1.6307, 1.8031])   # real home pose: joint5 0.6 deg from its +94 deg limit
    up = ab.build_plan(home, 4, 5, 1, "smooth")
    assert any("inside the limits" in e and "--sign -1" in e for e in ab.plan_refusals(up, home, 4, 5, 0.4))
    down = ab.build_plan(home, 4, 5, -1, "smooth")
    assert any("inside the limits" in e for e in ab.plan_refusals(down, home, 4, 5, 0.4))   # start itself is inside the margin
    sm = ab.build_plan(Q0, 4, 5, 1, "smooth")   # sent velocities line up with sent positions (mock 2026-12-04 found a one-row shift)
    assert len(sm["send_vel"]) == len(sm["send_pos"]) == len(sm["send_times"])
    assert np.allclose(sm["send_vel"], sm["vel"][1:]) and np.allclose(sm["send_vel"][-1], 0.0)
    assert ab.build_plan(Q0, 4, 5, 1, "pwl")["send_vel"] is None
    assert ab.state_refusals(Q0, np.full(6, np.nan), 0.1)
    away = home.copy(); away[4] = np.radians(80)
    assert ab.plan_refusals(ab.build_plan(away, 4, 5, -1, "pwl"), away, 4, 5, 0.4) == []


def test_state_refusals():
    assert ab.state_refusals(Q0, np.zeros(6), 0.1) == []
    assert ab.state_refusals(Q0, np.zeros(6), 0.6)
    v = np.zeros(6)
    v[3] = 0.02
    assert ab.state_refusals(Q0, v, 0.1)
    assert ab.state_refusals(Q0, None, 0.1)


def test_return_pose():
    assert ab.return_pose_refusals(Q0, Q0) == []
    q = Q0.copy()
    q[1] += math.radians(0.6)
    assert ab.return_pose_refusals(q, Q0)


def _signal(overshoot_deg, final_over_deg, amp_deg=5.0, sign=1):
    t = np.linspace(0, 6, 601)
    a = math.radians(amp_deg)
    q = np.where(t < 3, a * t / 3, a * (6 - t) / 3 * 0 + a * (1 - (t - 3) / 1.0))
    q = np.clip(q, -1, a)
    q = np.where(t >= 4, 0.0, q)
    q = q + math.radians(overshoot_deg) * np.exp(-((t - 3) / 0.05) ** 2)
    q = q - math.radians(final_over_deg) * np.exp(-((t - 4.1) / 0.05) ** 2)
    return t, sign * q


def test_analyze_overshoots():
    t, q = _signal(1.0, 0.5)
    r = ab.analyze_run(t, q, 0.0, 1, math.radians(5), t_end=4.0, ref=q)
    assert r["overshoot_turn_deg"] == pytest.approx(1.0, abs=0.02)
    assert r["overshoot_final_deg"] == pytest.approx(0.5, abs=0.02)
    assert r["max_track_err_deg"] == 0
    assert r["settle_s"] == pytest.approx(0.3 - 0.0, abs=0.35)


def test_analyze_negative_sign_and_none():
    t, q = _signal(0.0, 0.0, sign=-1)
    r = ab.analyze_run(t, q, 0.0, -1, math.radians(5), t_end=4.0)
    assert r["overshoot_turn_deg"] == pytest.approx(0.0, abs=1e-6)
    assert r["overshoot_final_deg"] == pytest.approx(0.0, abs=1e-6)
    assert math.isnan(r["max_track_err_deg"])
    assert r["settle_s"] == 0.0


def test_analyze_not_settled():
    t = np.linspace(0, 1, 101)
    q = np.full_like(t, math.radians(1.0))
    assert ab.analyze_run(t, q, 0.0, 1, math.radians(5), 0.5)["settle_s"] is None


def test_extract_controller_state_humble_and_jazzy():
    def pt(p, v):
        return SimpleNamespace(positions=p, velocities=v)
    names = ["joint1", "joint2"]
    humble = SimpleNamespace(joint_names=names, desired=pt([1, 2], [.1, .2]), actual=pt([1.5, 2.5], [.3, .4]), error=pt([.5, .5], [.2, .2]))
    assert ab.extract_controller_state(humble, "joint2") == (2, .2, 2.5, .4, .5, .2)
    jazzy = SimpleNamespace(joint_names=names, reference=pt([1, 2], [.1, .2]), feedback=pt([1.5, 2.5], [.3, .4]), error=pt([.5, .5], [.2, .2]))
    assert ab.extract_controller_state(jazzy, "joint1")[:3] == (1, .1, 1.5)


def test_cli_static_refusal(capsys):
    assert ab.main(["--joint", "1", "--mode", "pwl", "--amp-deg", "9", "--dry-run"]) == 1
    assert ab.main(["--joint", "1", "--mode", "smooth", "--max-joint-acc", "2", "--dry-run"]) == 1


def test_fake_start_dry_run(capsys):
    assert ab.main(["--joint", "3", "--sequence", "--dry-run", "--fake-start-deg", "0", "-30", "60", "0", "45", "0"]) == 0
    assert "knots" in capsys.readouterr().out
