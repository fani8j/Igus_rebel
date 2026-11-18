import json
import os

import numpy as np
import pytest

import cin_checks as c

Q0, Q1 = np.zeros(6), np.array([0.3, 0.5, -0.4, 0.2, 0.3, 0.4])


def minjerk(q0, q1, T=20.0, dt=0.1):
    """Smooth quintic (min-jerk) trajectory with analytic velocities/accelerations."""
    t = np.arange(0.0, T + 1e-9, dt)
    if abs(t[-1] - T) > 1e-9:
        t = np.append(t, T)
    s = (t / T)[:, None]
    d = (q1 - q0)[None, :]
    p = q0 + d * (10 * s**3 - 15 * s**4 + 6 * s**5)
    v = d * (30 * s**2 - 60 * s**3 + 30 * s**4) / T
    a = d * (60 * s - 180 * s**2 + 120 * s**3) / T**2
    return t, p, v, a


def good(scale=0.1):
    return minjerk(Q0, Q1)


def test_good_plan_accepted():
    t, p, v, a = good()
    assert c.check_plan(Q0, Q1, t, p, v, a, scale=0.1) == []


def test_first_point_and_goal():
    t, p, v, a = good()
    assert any("first trajectory point" in x for x in c.check_plan(Q0 + 0.05, Q1, t, p, v, a))
    assert any("does not end at the goal" in x for x in c.check_plan(Q0, Q1 + 0.05, t, p, v, a))


def test_joint6_travel_limit():
    t = np.arange(0, 60, 0.1)
    p = np.zeros((len(t), 6))
    p[:, 5] = np.concatenate([np.linspace(0, 2.0, 300), np.linspace(2.0, -1.5, 300)])    # 5.5 rad of joint6 travel
    v = np.gradient(p, t, axis=0)
    a = np.gradient(v, t, axis=0)
    pr = c.check_plan(p[0], p[-1], t, p, v, a, scale=0.2)
    assert any("joint6 travels" in x for x in pr)


def test_step_between_samples_limit_is_005():
    t, p, v, a = good()
    keep = np.arange(0, len(t), 25)                      # 2.5 s spacing: steps of ~0.1 rad
    keep = np.unique(np.append(keep, len(t) - 1))
    pr = c.check_plan(Q0, Q1, t[keep], p[keep], v[keep], a[keep])
    assert any("largest joint step" in x for x in pr)


def test_detour_and_validity_flags():
    t, p, v, a = good()
    p2 = p.copy()
    p2[100:140, 0] += 1.0
    assert any("detour" in x for x in c.check_plan(Q0, Q1, t, p2, v, a))
    assert any("not state-valid" in x for x in c.check_plan(Q0, Q1, t, p, v, a, valid=False))
    assert any("not collision-checked" in x for x in c.check_plan(Q0, Q1, t, p, v, a, valid=None))


def test_missing_derivatives_refused():
    t, p, v, a = good()
    assert any("carries no velocities" in x for x in c.check_plan(Q0, Q1, t, p, None, a))
    assert any("carries no velocities" in x for x in c.check_plan(Q0, Q1, t, p, v, None))


@pytest.mark.parametrize("what", ["pos", "vel", "acc", "time"])
def test_nonfinite_refused(what):
    t, p, v, a = good()
    t, p, v, a = t.copy(), p.copy(), v.copy(), a.copy()
    {"pos": p, "vel": v, "acc": a, "time": t}[what][5] = np.nan if what != "pos" else np.inf
    assert any("non-finite" in x for x in c.check_plan(Q0, Q1, t, p, v, a))


def test_equal_or_decreasing_timestamps_refused():
    t, p, v, a = good()
    t2 = t.copy()
    t2[7] = t2[6]
    assert any("strictly increasing" in x for x in c.check_plan(Q0, Q1, t2, p, v, a))
    t3 = t.copy()
    t3[7] = t3[6] - 0.01
    assert any("strictly increasing" in x for x in c.check_plan(Q0, Q1, t3, p, v, a))


def test_wrong_dimensions_refused():
    t, p, v, a = good()
    assert any("dimensions" in x for x in c.check_plan(Q0, Q1, t, p[:, :5], v[:, :5], a[:, :5]))
    assert any("dimensions" in x for x in c.check_plan(Q0, Q1, t[:-1], p, v, a))
    assert any("dimensions" in x for x in c.check_plan(Q0, Q1, t, p, v[:-1], a))


def test_supplied_velocity_and_acceleration_caps():
    t, p, v, a = good()
    pr = c.check_plan(Q0, Q1, t, p, v + 0.2, a, scale=0.1)
    assert any("supplied velocity" in x for x in pr)
    pr = c.check_plan(Q0, Q1, t, p, v, a + 0.5)
    assert any("supplied acceleration" in x for x in pr)
    # strict cap: 0.3998 passes the supplied check, 0.41 (inside the old 15 % allowance) does not
    a_ok = np.full_like(a, 0.3990)
    assert not any("supplied acceleration" in x for x in c.check_plan(Q0, Q1, t, p, v, a_ok))
    assert any("supplied acceleration" in x for x in c.check_plan(Q0, Q1, t, p, v, np.full_like(a, 0.41)))
    assert c.ACC_CAP <= 0.40


def test_computed_velocity_and_acceleration_caps_ignore_lying_derivatives():
    """Positions that move too fast/hard are refused even when the supplied derivatives claim zero."""
    t = np.arange(0.0, 10.0, 0.1)
    p = np.zeros((len(t), 6))
    p[:, 0] = 0.3 * np.sin(2 * np.pi * t / 4.0)           # ~0.47 rad/s peak, accel ~0.74 rad/s^2
    z = np.zeros_like(p)
    pr = c.trajectory_problems(t, p, z, z, 0.2)
    assert any("computed velocity" in x for x in pr) and any("computed acceleration" in x for x in pr)


def test_scale_cap():
    c.check_scale(0.1)
    c.check_scale(0.2)
    for s in (0.0, 0.25, 1.0):
        with pytest.raises(SystemExit):
            c.check_scale(s)
    assert c.ACC_SCALING * c.ACC_LIMIT == pytest.approx(0.4, abs=0.01)


def test_densify_step_is_002():
    d = c.densify(np.array([Q0, Q1]))
    assert np.max(np.abs(np.diff(d, axis=0))) <= 0.02 + 1e-9
    assert np.allclose(d[0], Q0) and np.allclose(d[-1], Q1)


def test_traj_deviation():
    t, p, v, a = good()
    assert c.traj_deviation(t, p, 10.0, p[100] + 0.0) < 0.02
    assert c.traj_deviation(t, p, 10.0, p[100] + 0.4) > 0.39


def test_hermite_resample_reproduces_and_bounds_steps():
    # a sparse (2 s spaced) quintic-consistent trajectory is resampled to 0.1 s without leaving the path
    t, p, v, a = minjerk(Q0, Q1, T=20.0, dt=2.0)
    rt, rp, rv, ra = c.hermite_resample(t, p, v, a, 0.1)
    assert rt[0] == 0 and rt[-1] == pytest.approx(20.0) and np.all(np.diff(rt) > 0)
    et, ep, ev, ea = minjerk(Q0, Q1, T=20.0, dt=0.1)
    assert np.max(np.abs(rp - ep)) < 2e-3 and np.max(np.abs(rv - ev)) < 2e-3
    assert np.max(np.abs(np.diff(rp, axis=0))) <= c.MAX_STEP_RAD
    assert c.check_plan(Q0, Q1, rt, rp, rv, ra, 0.1) == []
    assert np.allclose(rp[0], Q0) and np.allclose(rp[-1], Q1)


def test_parse_trajectory_exact_joints_and_lengths():
    from types import SimpleNamespace as NS
    names = [f"arm_left_joint{i}" for i in range(1, 7)]

    def pt(t, n=6):
        return NS(time_from_start=NS(sec=int(t), nanosec=int((t % 1) * 1e9)), positions=[0.0] * n, velocities=[0.0] * n, accelerations=[0.0] * n)
    ok = NS(joint_names=names, points=[pt(0), pt(1)])
    times, pos, vel, acc = c.parse_trajectory(ok, names)
    assert pos.shape == (2, 6) and times[1] == 1.0
    with pytest.raises(ValueError):
        c.parse_trajectory(NS(joint_names=names[::-1], points=[pt(0), pt(1)]), names)          # wrong order
    with pytest.raises(ValueError):
        c.parse_trajectory(NS(joint_names=names + ["arm_left_joint7"], points=[pt(0), pt(1)]), names)
    with pytest.raises(ValueError):
        c.parse_trajectory(NS(joint_names=names, points=[pt(0), pt(1, 5)]), names)
    with pytest.raises(ValueError):
        c.parse_trajectory(NS(joint_names=names, points=[pt(0)]), names)
    p2 = pt(1)
    p2.accelerations = []
    with pytest.raises(ValueError):
        c.parse_trajectory(NS(joint_names=names, points=[pt(0), p2]), names)


def test_validate_args_bounds():
    from types import SimpleNamespace as NS
    base = dict(home_tol=0.05, box_padding=0.01, distance=0.28, roi_depth=0.05, scale=0.1)
    assert c.validate_args(NS(**base)) == []
    for k, bad in (("home_tol", 0.06), ("home_tol", 0.0), ("home_tol", float("nan")), ("box_padding", -0.01), ("box_padding", 0.06),
                   ("box_padding", float("inf")), ("distance", 0.1), ("distance", 0.7), ("distance", float("nan")), ("roi_depth", 0.5),
                   ("scale", 0.3), ("scale", float("nan"))):
        assert c.validate_args(NS(**{**base, k: bad})), (k, bad)


def test_move_answer_only_empty_line_executes():
    assert c.classify_move_answer("") == "go"
    for ws in (" ", "   ", "\t", " \t "):
        assert c.classify_move_answer(ws) == "again"            # a whitespace-only line is NOT a go
    assert c.classify_move_answer("s") == "skip" and c.classify_move_answer(" S ") == "skip"
    assert c.classify_move_answer("q") == "quit"
    for bad in ("y", "yes", "go", "MOVE", "ok", "1", "sq", "x"):
        assert c.classify_move_answer(bad) == "again"


# ---- gating
MOCK = [("a", "mock_components/GenericSystem", "active"), ("b", "mock_components/GenericSystem", "active")]
REAL = [("a", "Igus/Rebel", "active"), ("b", "mock_components/GenericSystem", "active")]


def test_hardware_kind():
    assert c.hardware_kind(MOCK) == "mock"
    assert c.hardware_kind(REAL) == "real"           # mixed counts as real
    assert c.hardware_kind([]) == "unknown"


def test_gate_decisions():
    assert "--real on mock" in c.gate_decision("mock", False, True)
    assert "--real on mock" in c.gate_decision("mock", True, True)
    assert c.gate_decision("mock", True, False) is None
    assert "needs --real" in c.gate_decision("real", True, False)
    assert c.gate_decision("real", False, False) is None               # plan-only on real hardware is fine
    assert c.gate_decision("real", True, True) is None
    assert "only meaningful" in c.gate_decision("real", False, True)
    assert c.gate_decision("unknown", True, False) is not None
    assert c.gate_decision("unknown", False, False) is None


def test_coordinator_gate():
    assert c.coordinator_gate(0, 0.5, "real")[0]
    assert c.coordinator_gate(2, 0.5, "real")[0]
    for st in (1, 3, 4):
        assert not c.coordinator_gate(st, 0.5, "real")[0]
        assert not c.coordinator_gate(st, 0.5, "mock")[0]
    assert not c.coordinator_gate(5, 0.5, "real")[0]
    assert c.coordinator_gate(5, 0.5, "real", False, True)[0]
    assert not c.coordinator_gate(5, 0.5, "real", True, True)[0]
    assert not c.coordinator_gate(0, 9.0, "real")[0]                       # stale status
    ok, msg = c.coordinator_gate(None, None, "mock")
    assert ok and "WARNING" in msg
    assert not c.coordinator_gate(None, None, "real")[0]
    assert not c.coordinator_gate(None, None, "unknown")[0]


def test_arm_is_home():
    assert c.arm_is_home(np.zeros(6)) and c.arm_is_home(np.full(6, 0.04))
    assert not c.arm_is_home(np.array([0, 0, 0, 0, 0, 0.2]))


# ---- pairing
CORNERS = {"back_left": [0.5, 0.0, 0.06], "back_right": [0.5, -0.44, 0.07], "front_right": [0.2, -0.44, 0.07], "front_left": [0.2, 0.0, 0.06]}


def goals_doc():
    return {"schema": "cut_inspection_goals/v1", "corners": CORNERS, "views": {"left_face": {"q": [0] * 6}}}


def test_pair_goals():
    g, note = c.pair_goals(goals_doc(), CORNERS)
    assert g is not None and "reused" in note
    moved = {k: list(v) for k, v in CORNERS.items()}
    moved["front_right"][0] += 0.004
    assert c.pair_goals(goals_doc(), moved)[0] is not None            # 4 mm < 5 mm
    moved["front_right"][0] += 0.002
    g, note = c.pair_goals(goals_doc(), moved)
    assert g is None and "recomputed" in note                        # 6 mm
    assert c.pair_goals(None, CORNERS)[0] is None


def test_load_goals(tmp_path):
    p = tmp_path / "goals.json"
    assert c.load_goals(str(p)) is None
    p.write_text(json.dumps(goals_doc()))
    assert c.load_goals(str(p)) is not None
    p.write_text("{not json")
    assert c.load_goals(str(p)) is None
    p.write_text(json.dumps({"schema": "other"}))
    assert c.load_goals(str(p)) is None


def test_out_root_mount_check(tmp_path):
    ok, msg = c.check_out_root("/tmp/definitely_not_a_mount/x")
    # /tmp may be its own mount in some setups; the rule is only about the root filesystem
    assert ok == (os.path.ismount("/tmp") or False) or not ok
    assert c.check_out_root("/tmp/xx", allow_unmounted=True)[0]
    ok, _ = c.check_out_root("/dev/shm/x")
    assert ok                                                         # /dev/shm is a tmpfs mount, not '/'
    ok, _ = c.check_out_root("/home/farhan/some/where")
    assert not ok or os.path.ismount("/home")


# ---------------------------------------------------------------------------------------------- finding 3 (v4): analytic extrema
def test_analytic_peaks_match_dense_evaluation():
    w = np.array([np.zeros(6), [0.1, 0.2, 0, 0, 0, 0], [0.5, 0.7, -0.3, 0.2, 0.4, 0.3]])
    t, p, v, a, T = c.build_smooth_trajectory(w, 0.1)
    vm, am = c.analytic_peaks(t, p, v, a)
    P, V, A = c.quintic_eval(t, p, v, a, c.dense_times(t, 400))
    assert vm == pytest.approx(np.max(np.abs(V)), rel=1e-6) and am == pytest.approx(np.max(np.abs(A)), rel=1e-6)


def test_analytic_peaks_find_the_astra_counterexample_exactly():
    t = np.array([0.0, 0.1])
    p = np.zeros((2, 6))
    p[1, 0] = 0.007
    z = np.zeros((2, 6))
    vm, am = c.analytic_peaks(t, p, z, z)
    assert vm == pytest.approx(1.875 * 0.007 / 0.1) and am == pytest.approx(5.7735 * 0.007 / 0.01, rel=1e-3)


def test_analytic_check_catches_a_peak_the_samples_miss():
    """Zero end velocity, peak in the middle: with the end points as the only samples the quintic looks harmless; the analytic roots do not."""
    t = np.array([0.0, 0.4])
    p = np.zeros((2, 6))
    p[1, 0] = 0.028                                           # peak velocity 1.875*0.028/0.4 = 0.13 rad/s
    z = np.zeros((2, 6))
    pr = c.segment_limit_problems(t, p, z, z, 0.1, per_segment=2)          # sampled at the knots only
    assert any("analytic peak velocity" in x for x in pr)
    assert any("analytic peak acceleration" in x or "quintic peak" in x for x in pr)
    ok = c.segment_limit_problems(np.array([0.0, 30.0]), p, z, z, 0.1, per_segment=2)
    assert ok == []


def test_analytic_roots_inside_segment_with_nonzero_end_derivatives():
    rng = np.random.default_rng(3)
    for _ in range(20):
        t = np.sort(rng.uniform(0, 5, 4))
        t[0] = 0
        t = t + np.arange(4) * 0.2
        p = rng.normal(0, 0.1, (4, 6))
        v = rng.normal(0, 0.1, (4, 6))
        a = rng.normal(0, 0.2, (4, 6))
        vm, am = c.analytic_peaks(t, p, v, a)
        P, V, A = c.quintic_eval(t, p, v, a, c.dense_times(t, 600))
        assert vm >= np.max(np.abs(V)) - 1e-9 and am >= np.max(np.abs(A)) - 1e-9
        assert vm == pytest.approx(np.max(np.abs(V)), rel=2e-3) and am == pytest.approx(np.max(np.abs(A)), rel=2e-3)


def test_sequence_progress_failures_pure():
    f = c.sequence_progress_failures
    now = 10.0
    good = [(now - 0.8 + 0.1 * i, 100 + i) for i in range(9)]
    assert f(good, 99, now, 0.8, now - 0.8) == []
    assert any("beyond the baseline" in x for x in f(good, 200, now, 0.8, now - 0.8))
    frozen = [(now - 0.8 + 0.1 * i, 100) for i in range(9)]
    assert any("did not advance" in x for x in f(frozen, 99, now, 0.8, now - 0.8))
    stall = [(now - 0.8, 100), (now - 0.7, 101), (now - 0.2, 102), (now - 0.1, 103)]
    assert any("stalled" in x for x in f(stall, 99, now, 0.8, now - 0.8))
    old = [(now - 0.8 + 0.1 * i, 100 + i) for i in range(4)]
    assert any("old" in x or "stall" in x for x in f(old, 99, now, 0.8, now - 0.8))
    assert f([], None, now, 0.8, 0)
    assert f(good[:1], 99, now, 0.8, now - 0.8)


def test_plan_camera_context():
    p = c.plan_camera_context(None, 12)
    assert p["camera_domain"] == 12 and not p["separate_context"] and p["camera_localhost_only"] is None
    p = c.plan_camera_context(11, 12, 0)
    assert p["separate_context"] and p["camera_domain"] == 11 and p["main_domain"] == 12 and p["camera_localhost_only"] == 0
    assert "same host clock" in p["clock_note"].lower() or "SAME host clock" in p["clock_note"]
    assert not c.plan_camera_context(12, 12, 1)["separate_context"]
    assert c.plan_camera_context(208, 207, -1)["camera_localhost_only"] is None
    for bad_dom in (-1, 233, "11", True, 1.5):
        with pytest.raises(ValueError):
            c.plan_camera_context(bad_dom, 12)
    for bad_lo in (2, -2, True, "0"):
        with pytest.raises(ValueError):
            c.plan_camera_context(11, 12, bad_lo)
