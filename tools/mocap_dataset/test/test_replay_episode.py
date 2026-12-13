"""Tests for tools/mocap_dataset/replay_episode.py (trajectory build, limits, CLI; no ROS needed).

    cd tools/mocap_dataset && python3 -m pytest -p no:anyio test/test_replay_episode.py
"""
import math
import re
import time
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import replay_episode as R  # noqa: E402
from test_lerobot_to_plan import FPS, make_dataset  # noqa: E402

BASE = np.array([0.0, 0.2, 1.0, 0.0, 0.5, 0.0])
AMP = np.array([0.4, 0.3, 0.5, 0.6, 0.3, 0.8])


def rest_to_rest(seconds=30.0, noise=0.0, seed=0):
    """Smooth raised-cosine sweep, at rest at both ends (peak ~0.1 rad/s)."""
    t = np.arange(int(seconds * FPS) + 1) / FPS
    s = (1 - np.cos(2 * math.pi * t / seconds)) / 2
    q = BASE + AMP * s[:, None]
    if noise:
        q = q + np.random.default_rng(seed).normal(0, noise, q.shape)
        q[0], q[-1] = BASE, BASE
    return t, q


def mid_motion(seconds=25.0):
    """sin sweep: starts and ends while moving."""
    t = np.arange(int(seconds * FPS) + 1) / FPS
    return t, BASE + AMP * np.sin(2 * math.pi * t / 40.0)[:, None]


def args_for(ds, *extra):
    return [str(ds), "--offline", *extra]


# ---------------------------------------------------------------- build
def test_time_monotonic_zero_end_velocity_and_pinned_ends():
    t, q = rest_to_rest(noise=0.0005)
    tr = R.build_trajectory(t, q)
    assert np.all(np.diff(tr.tau) > 0) and tr.tau[0] == 0.0
    assert np.all(tr.v[0] == 0) and np.all(tr.v[-1] == 0)
    assert np.allclose(tr.q[0], q[0], atol=1e-9) and np.allclose(tr.q[-1], q[-1], atol=1e-9)
    assert tr.duration == pytest.approx(t[-1] + (tr.ramp_in + tr.ramp_out) / 2, abs=1e-9)
    assert np.max(np.diff(tr.tau)) <= 1 / tr.rate_hz + 1e-9
    assert len(tr.tau) == len(tr.q) == len(tr.v)


def test_deviation_bound_and_noise_is_smoothed():
    t, q = rest_to_rest(noise=0.0008)
    tr = R.build_trajectory(t, q)
    assert math.degrees(tr.dev_time_rad) < 1.0 and math.degrees(tr.dev_path_rad) < 1.0
    # smoother than the input: second difference of the sampled trajectory is far below the noise-driven one
    raw_a = np.abs(np.diff(q, 2, axis=0)).max() * FPS**2
    assert R.dynamics(tr, 1.0)[1].max() < 0.3 * raw_a


def test_velocities_consistent_with_positions():
    t, q = rest_to_rest(noise=0.0003)
    tr = R.build_trajectory(t, q)
    tt = np.linspace(2.0, tr.duration - 2.0, 400)
    num = (R.hermite_eval(tr.tau, tr.q, tr.v, tt + 1e-4) - R.hermite_eval(tr.tau, tr.q, tr.v, tt - 1e-4)) / 2e-4
    assert np.allclose(R.hermite_eval(tr.tau, tr.q, tr.v, tt, deriv=1), num, atol=1e-4)
    # knot velocities equal the spline derivative there and the data derivative within the smoothing error
    kv = R.hermite_eval(tr.tau, tr.q, tr.v, tr.tau, deriv=1)
    assert np.allclose(kv, tr.v, atol=1e-6)
    # accelerations: analytic knot-end formula agrees with the evaluator
    a = R.knot_accelerations(tr.tau, tr.q, tr.v)
    k = len(tr.tau) - 1
    assert a.shape == (2 * k, 6)
    # right limit of the spline acceleration at knot 3 = first row of segment 3; left limit at knot 4 = second block
    eps = 1e-7
    right = R.hermite_eval(tr.tau, tr.q, tr.v, np.array([tr.tau[3] + eps]), deriv=2)[0]
    left = R.hermite_eval(tr.tau, tr.q, tr.v, np.array([tr.tau[4] - eps]), deriv=2)[0]
    assert np.allclose(right, a[3], atol=1e-4) and np.allclose(left, a[k + 3], atol=1e-4)


def test_mid_motion_ends_get_ease_and_keep_the_path():
    t, q = mid_motion()
    tr = R.build_trajectory(t, q, ramp_acc=0.55)
    assert tr.ramp_in > 0.2 and tr.ramp_out > 0.2                 # still moving at both ends: longer ease
    assert np.all(tr.v[0] == 0) and np.all(tr.v[-1] == 0)
    assert tr.duration > t[-1]                                   # eased ends take longer, never shorter
    assert math.degrees(tr.dev_path_rad) < 1.0                    # same geometry
    assert np.allclose(tr.q[-1], q[-1], atol=1e-9)                # still ends at the recorded pose


def test_ease_ramp_acceleration_bounded_by_max_acc():
    t, q = mid_motion()
    tr = R.build_trajectory(t, q, ramp_acc=0.55)
    assert R.dynamics(tr, 1.0)[1].max() < 0.55


def test_short_slice_refused():
    t, q = rest_to_rest(1.0)
    with pytest.raises(R.ReplayError):
        R.build_trajectory(t, q)


# ---------------------------------------------------------------- speed scaling, limits
def test_speed_scaling_of_time_velocity_acceleration():
    t, q = rest_to_rest()
    tr = R.build_trajectory(t, q)
    pv1, pa1 = R.dynamics(tr, 1.0)
    pv, pa = R.dynamics(tr, 0.5)
    assert np.allclose(pv, 0.5 * pv1) and np.allclose(pa, 0.25 * pa1)
    tt, pos, vel = R.scaled_points(tr, 0.5)
    assert tt[-1] == pytest.approx(2 * tr.duration) and np.allclose(vel, 0.5 * tr.v) and np.allclose(pos, tr.q)
    assert np.all(np.diff(tt) > 0) and np.all(vel[0] == 0) and np.all(vel[-1] == 0)


def test_limit_refusal_suggests_a_passing_speed():
    t, q = rest_to_rest(10.0)                                      # fast: ~0.3 rad/s peak, accel ~0.3
    tr = R.build_trajectory(t, q)
    pv1, pa1 = R.dynamics(tr, 1.0)
    # refuse on velocity
    with pytest.raises(R.ReplayError) as e:
        R.check_dynamics(tr, 1.0, pv1.max() * 0.7, 10.0)
    s = R.suggest_speed(tr, pv1.max() * 0.7, 10.0)
    assert f"--speed {s:g} would pass" in str(e.value) and "re-timed" in str(e.value)
    R.check_dynamics(tr, s, pv1.max() * 0.7, 10.0)                  # the suggestion passes
    with pytest.raises(R.ReplayError):
        R.check_dynamics(tr, s + 0.02, pv1.max() * 0.7, 10.0)       # a bit more does not
    # refuse on acceleration (quadratic in speed)
    amax = pa1.max() * 0.5
    with pytest.raises(R.ReplayError) as e2:
        R.check_dynamics(tr, 1.0, 10.0, amax)
    s2 = R.suggest_speed(tr, 10.0, amax)
    assert s2 == pytest.approx(math.sqrt(0.5), abs=0.011) and "peak acceleration" in str(e2.value)
    R.check_dynamics(tr, s2, 10.0, amax)
    # both limits ok: returns the peaks
    pv, pa = R.check_dynamics(tr, 0.5, 10.0, 10.0)
    assert pv.shape == (6,) and pa.shape == (6,)


def test_trajectory_limit_check():
    t, q = rest_to_rest()
    tr = R.build_trajectory(t, q)
    lim = np.array([[-5, 5]] * 6, float)
    R.trajectory_within_limits(tr, lim, math.radians(2))
    lim[2] = [-5, 1.2]                                             # joint3 reaches 1.5
    with pytest.raises(R.ReplayError):
        R.trajectory_within_limits(tr, lim, math.radians(2))


# ---------------------------------------------------------------- approach
def test_approach_zero_end_velocity_and_peak_velocity():
    q0 = np.zeros(6)
    q1 = np.array([0.5, -0.3, 0.2, 0.0, 0.1, 0.0])
    tt, pos, vel, acc = R.approach_points(q0, q1, 0.10)
    assert np.all(vel[0] == 0) and np.all(np.abs(vel[-1]) < 1e-12) and np.allclose(pos[-1], q1) and np.allclose(pos[0], q0)
    assert np.all(np.diff(tt) > 0)
    assert np.abs(vel).max() == pytest.approx(0.10, rel=0.02)       # sampled peak (exact peak at the middle)
    assert acc == pytest.approx(6 * 0.5 / tt[-1] ** 2)
    # tiny move: minimum duration, still smooth
    tt2, _, vel2, _ = R.approach_points(q0, q0 + 0.01, 0.10)
    assert tt2[-1] >= 2.0 and np.abs(vel2).max() < 0.02


# ---------------------------------------------------------------- CLI on a synthetic dataset
def test_cli_dry_run_ok_and_refusals(tmp_path, capsys):
    t, q = rest_to_rest(30.0)
    ds = make_dataset(tmp_path / "ds", q)
    assert R.main(args_for(ds)) == 0
    out = capsys.readouterr().out
    assert "dry-run: nothing sent" in out and "verdict   trajectory OK" in out and "approach  unknown" in out
    assert R.main(args_for(ds, "--speed", "1.2")) == 2                         # faster needs --allow-faster
    assert "needs --allow-faster" in capsys.readouterr().err
    assert R.main(args_for(ds, "--speed", "1.6", "--allow-faster")) == 2       # cap 1.5
    assert R.main(args_for(ds, "--speed", "0")) == 2
    assert R.main(args_for(ds, "--max-vel", "0.01", "--approach-vel", "0.005")) == 2   # velocity limit: names a speed
    assert "would pass" in capsys.readouterr().err
    assert R.main(args_for(ds, "--arm", "arm_right")) == 2                     # right arm all zeros
    assert "all zeros" in capsys.readouterr().err


def test_cli_refuses_limit_violation_and_jump(tmp_path, capsys):
    t, q = rest_to_rest(30.0)
    bad = q.copy()
    bad[100:, 4] = 3.0                                                         # joint5 beyond +-95 deg, and a jump
    assert R.main(args_for(make_dataset(tmp_path / "a", bad))) == 2
    assert "outside the allowed" in capsys.readouterr().err
    bad = q.copy()
    bad[200:, 0] += 0.5
    assert R.main(args_for(make_dataset(tmp_path / "b", bad))) == 2
    assert "jump" in capsys.readouterr().err


def test_cli_slice_ending_mid_motion_gets_ease_out(tmp_path, capsys):
    t, q = rest_to_rest(30.0)
    ds = make_dataset(tmp_path / "ds", q, action=q + 0.01)
    assert R.main(args_for(ds, "--start-s", "0", "--end-s", "10")) == 0         # ends at 1/3 of the sweep: moving
    out = capsys.readouterr().out
    assert "slice 0.0-10.0 s" in out and "ease-out 0.55 s" in out and "ease-in 0.20 s" in out
    assert R.main(args_for(ds, "--end-s", "1")) == 2                           # < 2 s slice refused
    assert "at least" in capsys.readouterr().err
    # action source differs from state by 0.01 rad: runs and reports the same shape of summary
    assert R.main(args_for(ds, "--source", "action")) == 0


def test_execute_needs_tty(tmp_path, capsys):
    t, q = rest_to_rest(30.0)
    ds = make_dataset(tmp_path / "ds", q)
    assert R.main([str(ds), "--execute"]) == 2                                 # pytest stdin is not a TTY: refused before ROS
    assert "interactive terminal" in capsys.readouterr().err


def test_execute_refuses_foreign_action(tmp_path, capsys):
    t, q = rest_to_rest(30.0)
    ds = make_dataset(tmp_path / "ds", q)
    assert R.main([str(ds), "--execute", "--action", "/arm_right_trajectory_controller/follow_joint_trajectory"]) == 2
    assert "never command the other arm" in capsys.readouterr().err


# ---------------------------------------------------------------- hooks used by tools/vla_hub (confirmer, arrays)
def _args(ds="-", *extra):
    return R.build_parser().parse_args([str(ds), *extra])


def test_prepare_series_matches_dataset_path(tmp_path):
    t, q = rest_to_rest(30.0)
    ds = make_dataset(tmp_path / "ds", q)
    a1 = _args(ds)
    _, t1, q1, tr1, pv1, pa1, _ = R.prepare(a1)
    a2 = _args("-")
    t2, q2, tr2, pv2, pa2 = R.prepare_series(a2, t1, q1)
    assert np.array_equal(tr1.q, tr2.q) and np.array_equal(tr1.v, tr2.v) and np.allclose(pv1, pv2) and np.allclose(pa1, pa2)
    assert a2._limits.shape == (6, 2)


def test_prepare_series_applies_every_refusal():
    t, q = rest_to_rest(30.0)
    with pytest.raises(R.ReplayError):
        R.prepare_series(_args("-", "--speed", "1.2"), t, q)             # speed gate
    with pytest.raises(R.PlanError):
        R.prepare_series(_args("-"), t, np.where(np.arange(len(t))[:, None] >= 100, 3.0, q))   # limits / jump
    bad = q.copy()
    bad[5, 2] = float("nan")
    with pytest.raises(R.PlanError):
        R.prepare_series(_args("-"), t, bad)                                # non-finite
    with pytest.raises(R.ReplayError) as e:
        R.prepare_series(_args("-", "--max-vel", "0.01", "--approach-vel", "0.005"), t, q)   # dynamics
    assert "would pass" in str(e.value)
    with pytest.raises(R.PlanError):
        R.prepare_series(_args("-"), t, np.zeros_like(q))                   # all zeros


def test_execute_default_still_refuses_without_tty(tmp_path, capsys):
    t, q = rest_to_rest(30.0)
    a = _args("-", "--arm", "arm_left", "--mock-hardware")
    _, _, tr, pv, pa = R.prepare_series(a, t, q)
    with pytest.raises(R.Abort) as e:
        R.execute(a, tr, pv, pa)                                              # confirm=None -> the CLI path
    assert "interactive terminal" in str(e.value) and e.value.code == R.EXIT_REFUSED


class _FakeClient:
    def wait_for_server(self, timeout_sec=0):
        return True


class _FakeNode:
    def get_publishers_info_by_topic(self, topic):
        return []


def _mock_components(names):
    return [{"name": "hw", "type": "system", "class_type": "mock_components/GenericSystem", "state_id": 3, "state": "active",
             "interfaces": [f"{n}/position" for n in names]}]


class _FakeRunner(R.Runner):
    """Stands in for Runner: no ROS.  Records every goal that would be sent (run_goal itself is replaced: it only mimics the
    ORDER pre_send -> send)."""
    goals = []
    live = None

    def __init__(self, args, names, action):
        self.args, self.names, self.action = args, names, action
        self.client, self.node, self.on_event, self.moved = _FakeClient(), _FakeNode(), None, False
        self.sigint = 0
        self.hist, self.hw_msgs = collections.deque(maxlen=50), collections.deque(maxlen=50)
        self._hw_probe, self._hw_subs = {}, {}

    def _query_components(self):
        return _mock_components(self.names), None

    def _graph_evidence(self):
        return {"cm_nodes": ["/controller_manager"], "status_pubs": ["/jtc"]}

    def observe_window(self, t_conf, window, interval, label, joints=True):
        q1 = self.q()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.05:
            pass
        if self.state_age() > 0.5:
            raise R.Abort(f"{label}: the newest joint state is 0.90 s old (limit 0.25 s) at the evaluation: aborted, nothing sent")
        q2 = self.q()
        if np.isfinite(q1).all() and np.isfinite(q2).all() and float(np.abs(q2 - q1).max()) >= math.radians(R.STILL_TOL_DEG):
            raise R.Abort(f"{label}: the arm is not standing still: {math.degrees(float(np.abs(q2 - q1).max())):.3f} deg change: "
                          "aborted, nothing sent")
        return {"q_first": q1, "q_last": q2}

    def wait_state(self, timeout):
        return self.q()

    def state_age(self):
        return 0.01

    def q(self):
        return self.args._start.copy() if self.moved else _FakeRunner.live.copy()

    def spin(self, dt=0.02):
        pass

    def run_goal(self, label, tt, pos, vel, pre_send=None, hooks=None):
        if pre_send is not None:
            pre_send()
        _FakeRunner.goals.append((label, float(tt[-1])))
        self.goals_started += 1
        if label == "approach":
            self.moved = True
        return {"reason": None, "worst_err_deg": 0.1, "status": 4, "code": 0, "text": ""}

    def shutdown(self):
        pass


class _Confirmer:
    def __init__(self, decline=None, raise_at=None):
        self.asked, self.decline, self.raise_at = [], decline, raise_at

    def _do(self, step, ctx):
        self.asked.append(step)
        assert isinstance(ctx, dict) and "start" in ctx
        if self.raise_at == step:
            raise R.Abort("operator abort", R.EXIT_INTERRUPTED)
        return False if self.decline == step else True

    def confirm_start(self, ctx):
        return self._do("start", ctx)

    def confirm_approach(self, ctx):
        return self._do("approach", ctx)

    def confirm_replay(self, ctx):
        return self._do("replay", ctx)


def _fake_setup(monkeypatch, offset):
    t, q = rest_to_rest(30.0)
    a = _args("-", "--arm", "arm_left", "--mock-hardware")
    _, _, tr, pv, pa = R.prepare_series(a, t, q)
    a._start = tr.q[0]
    _FakeRunner.goals = []
    _FakeRunner.live = tr.q[0] + offset
    monkeypatch.setattr(R, "Runner", _FakeRunner)
    monkeypatch.setattr(R, "input", lambda *_: (_ for _ in ()).throw(AssertionError("must not prompt")), raising=False)
    return a, tr, pv, pa


def test_confirmer_asks_three_in_order_and_sends_both_goals(monkeypatch):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.array([0.1, 0, 0, 0, 0, 0]))
    c, events = _Confirmer(), []
    code = R.execute(a, tr, pv, pa, confirm=c, on_event=lambda n, d: events.append(n))
    assert code == 0 and c.asked == ["start", "approach", "replay"]
    assert [g[0] for g in _FakeRunner.goals] == ["approach", "replay"]
    assert "live" in events and "goal_result" in events and "approach_done" in events and "replay_done" in events


def test_confirmer_no_approach_asks_two(monkeypatch):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.zeros(6))
    c = _Confirmer()
    assert R.execute(a, tr, pv, pa, confirm=c) == 0
    assert c.asked == ["start", "replay"] and [g[0] for g in _FakeRunner.goals] == ["replay"]


@pytest.mark.parametrize("step,sent", [("start", []), ("approach", []), ("replay", ["approach"])])
def test_confirmer_decline_aborts_before_that_goal(monkeypatch, step, sent):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.array([0.1, 0, 0, 0, 0, 0]))
    c = _Confirmer(decline=step)
    with pytest.raises(R.Abort) as e:
        R.execute(a, tr, pv, pa, confirm=c)
    assert "not confirmed" in str(e.value)
    assert [g[0] for g in _FakeRunner.goals] == sent and c.asked[-1] == step     # nothing after the declined step


def test_confirmer_raising_abort_propagates_and_sends_nothing(monkeypatch):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.array([0.1, 0, 0, 0, 0, 0]))
    with pytest.raises(R.Abort) as e:
        R.execute(a, tr, pv, pa, confirm=_Confirmer(raise_at="start"))
    assert e.value.code == R.EXIT_INTERRUPTED and _FakeRunner.goals == []


def test_pre_goal_hook_can_refuse_before_any_confirmation(monkeypatch):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.zeros(6))
    c = _Confirmer()

    def refuse(run):
        raise R.Abort("hardware check failed")
    with pytest.raises(R.Abort):
        R.execute(a, tr, pv, pa, confirm=c, pre_goal=refuse)
    assert c.asked == [] and _FakeRunner.goals == []


def test_no_cli_flag_or_env_disables_confirmation():
    ap = R.build_parser()
    flags = {o for act in ap._actions for o in act.option_strings}
    assert not any(k in f for f in flags for k in ("yes", "confirm", "force", "noninteractive", "batch"))
    text = Path(R.__file__).read_text()
    assert "os.environ.get(\"" not in text.replace("os.environ.get('ROS_DOMAIN_ID'", "").replace('os.environ.get("ROS_DOMAIN_ID"', "")


# ================================================================ review fixes: stop latch, orphan goals, last pose check, 0.40
import collections  # noqa: E402
import types  # noqa: E402


class _Fut:
    def __init__(self, value=None):
        self._v, self._done, self._exc = value, value is not None, None

    def set(self, v):
        self._v, self._done = v, True

    def done(self):
        return self._done

    def result(self):
        if self._exc:
            raise self._exc
        return self._v

    def exception(self):
        return self._exc


class _Handle:
    def __init__(self, runner, accepted=True):
        self.accepted, self.runner, self.cancels = accepted, runner, 0
        self.result_fut = _Fut()

    def get_result_async(self):
        if self.runner.get_result_raises:
            raise RuntimeError("get_result_async failed")
        return self.result_fut

    def cancel_goal_async(self):
        self.cancels += 1
        if self.runner.cancel_raises:
            raise RuntimeError("cancel_goal_async failed")
        self.runner.order.append("cancel")
        self.runner.cancelled_handle = True
        self.runner.cancel_t = time.monotonic()
        return _Fut(types.SimpleNamespace(return_code=getattr(self.runner, "cancel_rc", 0)))


class _StubRunner(R.Runner):
    """Real Runner logic (run_goal / cancel / signal latch), no ROS: spins are counted, hooks fire at given spin numbers."""
    live = None
    hooks = {}
    accept_at = 1               # spin number at which the acknowledgement resolves (None = never)
    accept_after_s = None       # or: wall-clock seconds after the send (late acknowledgement)
    accepted = True
    result_after = 10_000       # spins after acceptance until the goal finishes on its own
    sent = []
    cancel_uuid_calls = []
    spin_exc_at = None
    send_hook = None
    send_raises = None
    get_result_raises = False
    cancel_raises = False
    cancel_never_terminal = False
    result_done_at_accept = False
    spin_raises_after = None
    cancel_uuid_raises = False
    cancel_reply_raises = False
    order = []
    fb_feed = False             # True: every spin delivers action feedback (error 0) so that the no-feedback watchdog stays quiet
    q_fn = None

    def __init__(self, args, names, action):
        self.args, self.names, self.action = args, names, action
        self.pos, self.rx = {}, {}
        self.hist, self.hw_msgs = collections.deque(maxlen=50), collections.deque(maxlen=50)
        self._hw_probe, self._hw_subs = {}, {}
        self.handle = self.result_future = self.fb = self.on_event = self._cancel_client = None
        self.done, self.sigint, self.goal_pending = False, 0, False
        self.accept_timeout_s, self.unknown_cancel_s = 0.3, 0.8
        self.spins, self.cancelled_handle, self.fut, self.h, self.t_send, self.acc_spin = 0, False, None, None, None, None
        self.send_spin = 0
        self.client = types.SimpleNamespace(wait_for_server=lambda timeout_sec=0: True)
        self.node = _FakeNode()
        self.moved = False

    def spin(self, dt=0.02):
        self.spins += 1
        time.sleep(0.002)
        rel = self.spins - self.send_spin if self.fut is not None else -1          # spins since the goal was sent
        if self.spin_exc_at == rel:
            raise RuntimeError("spin failed")
        if self.spin_raises_after is not None and rel >= self.spin_raises_after:
            raise RuntimeError("spin failed repeatedly")
        hook = self.hooks.get(rel)
        if hook:
            hook(self)
        if self.fut is not None and not self.fut.done():
            if (self.accept_at is not None and rel >= self.accept_at) or \
                    (self.accept_after_s is not None and time.monotonic() - self.t_send >= self.accept_after_s):
                self.h = _Handle(self, self.accepted)
                if self.result_done_at_accept:
                    self.h.result_fut.set(types.SimpleNamespace(status=4, result=types.SimpleNamespace(error_code=0, error_string="")))
                self.fut.set(self.h)
                self.acc_spin = self.spins
        if self.h is not None and self.h.accepted and not self.h.result_fut.done():
            delayed = self.cancelled_handle and time.monotonic() - getattr(self, "cancel_t", 0.0) < getattr(self, "cancel_result_delay_s", 0.0)
            if (self.cancelled_handle and not self.cancel_never_terminal and not delayed) or self.spins - self.acc_spin >= self.result_after:
                st = 5 if self.cancelled_handle else 4
                self.h.result_fut.set(types.SimpleNamespace(status=st, result=types.SimpleNamespace(error_code=0, error_string="")))
        if self.fb_feed:
            self.fb = (time.monotonic(), 0.0, 0)

    def state_age(self):
        return 0.01

    def q(self):
        if self.q_fn is not None:
            return self.q_fn()
        return self.args._start.copy() if self.moved else (self.live if self.live is not None else np.zeros(6)).copy()

    def wait_state(self, timeout):
        return self.q()

    standstill_ok = True        # the stub has no joint-state history: verify_standstill answers "verified" unless a test says otherwise
    real_standstill = False
    standstill_calls = None

    def verify_standstill(self, label, t_stop, **kw):
        if self.real_standstill:
            return R.Runner.verify_standstill(self, label, t_stop, **kw)
        if self.standstill_calls is not None:
            self.standstill_calls.append((label, t_stop))
        if self.standstill_ok:
            return dict(standstill_verified=True, time_to_standstill_s=0.3, max_excursion_deg=0.2, travel_after_stop_deg=0.2,
                        still_window_s=0.5, standstill_detail="")
        return dict(standstill_verified=False, time_to_standstill_s=None, max_excursion_deg=1.0, travel_after_stop_deg=1.0,
                    still_window_s=0.1, standstill_detail="the arm is still moving (stub)")

    def _query_components(self):
        return _mock_components(self.names), None

    def _graph_evidence(self):
        return {"cm_nodes": ["/controller_manager"], "status_pubs": ["/jtc"]}

    def observe_window(self, t_conf, window, interval, label, joints=True):
        return {"q_first": self.q(), "q_last": self.q()}

    def _build_goal(self, tt, pos, vel):
        type(self).order.append("build")
        return object()

    def _new_goal_uuid(self):
        type(self).order.append("uuid")
        return ("UUID-OBJ", "uuid-text-1234")

    def _send_goal(self, goal, goal_uuid):
        type(self).sent.append(goal_uuid)
        type(self).order.append("send")
        self.fut, self.t_send, self.send_spin = _Fut(), time.monotonic(), self.spins
        if self.send_hook:
            self.send_hook(self)
        if self.send_raises:
            raise self.send_raises
        return self.fut

    def _cancel_by_uuid(self, goal_uuid):
        type(self).cancel_uuid_calls.append(goal_uuid)
        if self.cancel_uuid_raises:
            raise RuntimeError("cancel request failed")
        if self.cancel_reply_raises:
            class Bad:
                def done(self):
                    raise RuntimeError("reply inspection failed")
            return Bad()
        return _Fut(types.SimpleNamespace(return_code=2))

    def shutdown(self):
        pass


def _stub(monkeypatch, **cls_attrs):
    attrs = dict(hooks={}, sent=[], cancel_uuid_calls=[], order=[])
    attrs.update(cls_attrs)
    cls = type("S", (_StubRunner,), attrs)
    a = _args("-", "--arm", "arm_left", "--mock-hardware")
    a._start = np.zeros(6)
    return cls(a, ["x"] * 6, "/arm_left_trajectory_controller/follow_joint_trajectory"), cls


TT = np.array([0.0, 1.0, 2.0])
PP = np.zeros((3, 6))


def _signal(r):
    r._on_signal(2, None)          # goal_pending is True inside run_goal: only counts, never raises


def test_stop_before_send_means_no_goal(monkeypatch):
    r, cls = _stub(monkeypatch)
    r.sigint = 1                   # latched earlier
    res = r.run_goal("replay", TT, PP, PP)
    assert cls.sent == [] and res["reason"].startswith("Ctrl-C") and res["status"] is None
    assert R.finish_goal(r, res, "replay") == R.EXIT_INTERRUPTED


def test_signal_handler_outside_a_goal_raises_and_latches(monkeypatch):
    r, cls = _stub(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        r._on_signal(2, None)
    assert r.sigint == 1
    with pytest.raises(KeyboardInterrupt):
        r.check_stop()


def test_stop_between_send_and_acceptance_cancels_after_acceptance(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=4, hooks={1: _signal})
    res = r.run_goal("replay", TT, PP, PP)
    assert len(cls.sent) == 1 and r.cancelled_handle and res["reason"] == "Ctrl-C / signal" and res["status"] == 5
    assert r.h.cancels == 1


def test_stop_immediately_after_acceptance(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=2, hooks={2: _signal})        # the signal lands in the same spin as the acknowledgement
    res = r.run_goal("replay", TT, PP, PP)
    assert r.cancelled_handle and res["reason"] == "Ctrl-C / signal" and r.h.cancels == 1


def test_stop_during_execution(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, hooks={12: _signal})
    res = r.run_goal("replay", TT, PP, PP)
    assert r.cancelled_handle and res["reason"] == "Ctrl-C / signal" and r.h.cancels == 1 and r.spins < 30


def test_stop_during_approach_never_sends_the_replay(monkeypatch):
    a = _args("-", "--arm", "arm_left", "--mock-hardware")
    t, q = rest_to_rest(30.0)
    _, _, tr, pv, pa = R.prepare_series(a, t, q)
    a._start = tr.q[0]
    cls = type("S", (_StubRunner,), dict(hooks={6: _signal}, sent=[], cancel_uuid_calls=[], live=tr.q[0] + np.array([0.1, 0, 0, 0, 0, 0])))
    monkeypatch.setattr(R, "Runner", cls)
    c = _Confirmer()
    code = R.execute(a, tr, pv, pa, confirm=c)
    assert code == R.EXIT_INTERRUPTED and len(cls.sent) == 1                      # only the approach was ever sent
    assert "replay" not in c.asked


def test_stop_latched_after_approach_blocks_the_replay_goal(monkeypatch):
    a = _args("-", "--arm", "arm_left", "--mock-hardware")
    t, q = rest_to_rest(30.0)
    _, _, tr, pv, pa = R.prepare_series(a, t, q)
    a._start = tr.q[0]
    live = tr.q[0] + np.array([0.1, 0, 0, 0, 0, 0])

    class C(_Confirmer):
        def confirm_replay(self, ctx):
            r = holder[0]
            r.sigint = 1                                                           # a stop that arrived during the replay question
            return True
    holder = []

    class S(_StubRunner):
        hooks, sent, cancel_uuid_calls = {2: lambda rr: setattr(rr, "moved", True)}, [], []    # the stub arm "arrives" during the approach
        result_after = 3

        def __init__(self, *aa):
            super().__init__(*aa)
            holder.append(self)

        def run_goal(self, label, *rest, **kw):
            res = super().run_goal(label, *rest, **kw)
            if label == "approach":
                self.h = None
                self.fut = None
            return res
    S.live = live
    monkeypatch.setattr(R, "Runner", S)
    code = R.execute(a, tr, pv, pa, confirm=C())
    assert code == R.EXIT_INTERRUPTED and len(S.sent) == 1


# ---------------------------------------------------------------- item 2: goal of unknown fate
def test_acceptance_never_answered_cancels_our_uuid_repeatedly_and_fails(monkeypatch, capsys):
    r, cls = _stub(monkeypatch, accept_at=None)
    with pytest.raises(R.Abort) as e:
        r.run_goal("replay", TT, PP, PP)
    assert e.value.code == R.EXIT_FAILED
    msg = str(e.value)
    assert "uuid-text-1234" in msg and "E-STOP" in msg and "acceptance unknown" in msg and "[2" in msg
    assert len(cls.cancel_uuid_calls) >= 2 and set(cls.cancel_uuid_calls) == {"UUID-OBJ"}     # OUR id, repeated, never a cancel-all
    assert r.handle is None and r.h is None
    assert "return codes" in capsys.readouterr().out


def test_acceptance_late_during_cancel_phase_also_cancels_through_the_handle(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=None, accept_after_s=0.5)                    # timeout 0.3 s, answer at 0.5 s
    with pytest.raises(R.Abort) as e:
        r.run_goal("replay", TT, PP, PP)
    assert e.value.code == R.EXIT_FAILED and "late" in str(e.value)
    assert r.h is not None and r.h.accepted and r.h.cancels >= 1 and len(cls.cancel_uuid_calls) >= 1


def test_goal_rejected_needs_no_cancel(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=2, accepted=False)
    with pytest.raises(R.Abort) as e:
        r.run_goal("replay", TT, PP, PP)
    assert e.value.code == R.EXIT_FAILED and "not accepted" in str(e.value)
    assert cls.cancel_uuid_calls == [] and r.handle is None


def test_exception_between_send_and_acceptance_cancels_by_uuid(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=None, spin_exc_at=2)
    with pytest.raises(R.Abort) as e:
        r.run_goal("replay", TT, PP, PP)
    assert e.value.code == R.EXIT_FAILED and "RuntimeError" in str(e.value) and cls.cancel_uuid_calls


def test_unknown_acceptance_in_execute_is_failed_not_completed(monkeypatch):
    a = _args("-", "--arm", "arm_left", "--mock-hardware")
    t, q = rest_to_rest(30.0)
    _, _, tr, pv, pa = R.prepare_series(a, t, q)
    a._start = tr.q[0]
    cls = type("S", (_StubRunner,), dict(hooks={}, sent=[], cancel_uuid_calls=[], accept_at=None, live=tr.q[0].copy()))
    monkeypatch.setattr(R, "Runner", cls)
    with pytest.raises(R.Abort) as e:
        R.execute(a, tr, pv, pa, confirm=_Confirmer())
    assert e.value.code == R.EXIT_FAILED and len(cls.sent) == 1 and cls.cancel_uuid_calls


# ---------------------------------------------------------------- item 3: last look after the confirmation
def _flow(monkeypatch, offset):
    a, tr, pv, pa = _fake_setup(monkeypatch, offset)
    monkeypatch.setattr(R, "PRE_GOAL_STATE_WAIT_S", 0.3)
    return a, tr, pv, pa


class _MoveDuringWait(_Confirmer):
    def __init__(self, what, step="replay"):
        super().__init__()
        self.what, self.step = what, step

    def _do(self, step, ctx):
        if step == self.step:
            self.what()
        return super()._do(step, ctx)


def test_arm_moved_during_the_replay_confirmation_wait_sends_nothing(monkeypatch):
    a, tr, pv, pa = _flow(monkeypatch, np.zeros(6))
    c = _MoveDuringWait(lambda: setattr(_FakeRunner, "live", tr.q[0] + np.array([0, 0.05, 0, 0, 0, 0])))     # 2.9 deg > 1 deg
    with pytest.raises(R.Abort) as e:
        R.execute(a, tr, pv, pa, confirm=c)
    assert "replay NOT started" in str(e.value) and "2.8" in str(e.value) and _FakeRunner.goals == []


def test_arm_moved_during_the_approach_confirmation_wait_sends_nothing(monkeypatch):
    a, tr, pv, pa = _flow(monkeypatch, np.array([0.1, 0, 0, 0, 0, 0]))
    live0 = _FakeRunner.live.copy()
    c = _MoveDuringWait(lambda: setattr(_FakeRunner, "live", live0 + np.array([0.05, 0, 0, 0, 0, 0])), step="approach")
    with pytest.raises(R.Abort) as e:
        R.execute(a, tr, pv, pa, confirm=c)
    assert "before the approach" in str(e.value) and _FakeRunner.goals == []


def test_arm_still_moving_at_the_last_look_sends_nothing(monkeypatch):
    a, tr, pv, pa = _flow(monkeypatch, np.zeros(6))
    n = {"armed": False, "reads": 0}

    def q(self):
        if not n["armed"]:
            return tr.q[0].copy()
        n["reads"] += 1
        return tr.q[0] + np.array([0, 0, 0, 0, 0, 0.003 * n["reads"]])           # 0.17 deg per reading: moving, but near the pose
    monkeypatch.setattr(_FakeRunner, "q", q)
    with pytest.raises(R.Abort) as e:
        R.execute(a, tr, pv, pa, confirm=_MoveDuringWait(lambda: n.update(armed=True)))
    assert "not standing still" in str(e.value) and "0.1" in str(e.value) and _FakeRunner.goals == []


def test_non_finite_state_at_the_last_look_sends_nothing(monkeypatch):
    a, tr, pv, pa = _flow(monkeypatch, np.zeros(6))
    bad = tr.q[0].copy()
    bad[2] = float("nan")
    c = _MoveDuringWait(lambda: setattr(_FakeRunner, "live", bad))
    with pytest.raises(R.Abort) as e:
        R.execute(a, tr, pv, pa, confirm=c)
    assert "not finite" in str(e.value) and _FakeRunner.goals == []


def test_stale_state_at_the_second_reading_sends_nothing(monkeypatch):
    a, tr, pv, pa = _flow(monkeypatch, np.zeros(6))
    ages = {"stale": False}
    monkeypatch.setattr(_FakeRunner, "state_age", lambda self: 0.9 if ages["stale"] else 0.01)
    c = _MoveDuringWait(lambda: ages.update(stale=True))
    with pytest.raises(R.Abort) as e:
        R.execute(a, tr, pv, pa, confirm=c)
    assert "old" in str(e.value) and _FakeRunner.goals == []


def test_unchanged_pose_after_the_confirmation_sends_the_goal(monkeypatch):
    a, tr, pv, pa = _flow(monkeypatch, np.zeros(6))
    assert R.execute(a, tr, pv, pa, confirm=_Confirmer()) == 0
    assert [g[0] for g in _FakeRunner.goals] == ["replay"]


def test_non_finite_joint_state_never_counts_as_fresh():
    r = _StubRunner(_args("-", "--arm", "arm_left", "--mock-hardware"), [f"j{i}" for i in range(6)], "/a")
    r.hist = collections.deque(maxlen=50)
    msg = types.SimpleNamespace(name=[f"j{i}" for i in range(6)], position=[0.0] * 6)
    r._on_state(msg)
    age = lambda: R.Runner.state_age(r)
    assert age() < 0.5 and np.isfinite(r.q()).all()
    msg.position[3] = float("nan")
    r._on_state(msg)
    assert age() == float("inf")                          # the NaN joint lost its timestamp: stale
    msg.position[3] = float("inf")
    r._on_state(msg)
    assert age() == float("inf")
    msg.position[3] = 0.1
    r._on_state(msg)
    assert age() < 0.5


# ---------------------------------------------------------------- item 4: 0.40 rad/s^2
def test_default_max_acc_is_0_40_and_the_ramp_follows_it():
    assert R.build_parser().parse_args(["-"]).max_acc == 0.40
    t, q = mid_motion()
    tr = R.build_trajectory(t, q, ramp_acc=0.40)
    assert R.dynamics(tr, 1.0)[1].max() < 0.40


def _sweep(joint_amp=0.3, seconds=3.4):
    t = np.arange(int(seconds * FPS) + 1) / FPS
    s = (1 - np.cos(2 * math.pi * t / seconds)) / 2
    q = np.tile(BASE, (len(t), 1))
    q[:, 2] += joint_amp * s
    return t, q


def test_episode_at_half_rad_s2_is_refused_at_speed_1_with_the_suggested_speed():
    t, q = _sweep()
    a = _args("-")
    with pytest.raises(R.ReplayError) as e:
        R.prepare_series(a, t, q)
    msg = str(e.value)
    m = re.search(r"--speed ([0-9.]+) would pass", msg)
    assert m and "peak acceleration" in msg and "--max-acc 0.4" in msg and "re-timed" in msg
    s = float(m.group(1))
    assert 0.8 <= s < 1.0
    _, _, tr, pv, pa = R.prepare_series(_args("-", "--speed", repr(s)), t, q)            # passes at the suggestion
    assert pa.max() <= 0.40
    with pytest.raises(R.ReplayError):
        R.prepare_series(_args("-", "--speed", repr(s + 0.02)), t, q)


def test_approach_acceleration_above_the_limit_is_refused(monkeypatch):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.array([0.5, 0, 0, 0, 0, 0]))
    a2 = _args("-", "--arm", "arm_left", "--approach-vel", "0.3", "--mock-hardware")                          # 0.5 rad at 0.3 rad/s: 0.48 rad/s^2
    a2._start, a2._limits, a2._margin = a._start, a._limits, a._margin
    c = _Confirmer()
    with pytest.raises(R.Abort) as e:
        R.execute(a2, tr, pv, pa, confirm=c)
    assert "approach peak acceleration 0.480" in str(e.value) and "--max-acc 0.4" in str(e.value) and _FakeRunner.goals == []
    assert "approach" not in c.asked


# ================================================================ round 2: ordering, recovery, cancel, standstill, hardware health
import signal as signal_mod  # noqa: E402

import hw_owner as HW  # noqa: E402


@pytest.fixture(autouse=True)
def _no_graph_settle(monkeypatch):
    monkeypatch.setattr(R, "HW_GRAPH_SETTLE_S", 0.0)


def _run(r, **kw):
    return r.run_goal("replay", TT, PP, PP, **kw)


# ---------------------------------------------------------------- A
def test_goal_is_built_before_the_final_check_then_latch_then_send(monkeypatch):
    r, cls = _stub(monkeypatch, result_after=5)
    res = _run(r, pre_send=lambda: cls.order.append("pre_send"))
    assert cls.order[:4] == ["build", "uuid", "pre_send", "send"] and res["status"] == 4


def test_stop_latched_during_the_pre_send_check_means_no_send(monkeypatch):
    r, cls = _stub(monkeypatch)
    res = _run(r, pre_send=lambda: _signal_now(r))
    assert cls.sent == [] and res["reason"].startswith("Ctrl-C") and res["cancel_confirmed"] is None


def _signal_now(r):
    r._on_signal(2, None)


def test_stop_set_inside_the_send_call_cancels_as_soon_as_the_handle_exists(monkeypatch, capsys):
    r, cls = _stub(monkeypatch, accept_at=3, send_hook=staticmethod(lambda rr: _signal_now(rr)))
    res = _run(r)
    assert len(cls.sent) == 1 and r.h.cancels == 1 and res["reason"] == "Ctrl-C / signal" and res["status"] == 5
    assert res["cancel_confirmed"] is True and "stop latched while the goal was being sent" in capsys.readouterr().out


def test_stop_latched_at_acceptance_cancels_before_result_future_and_callbacks(monkeypatch):
    events = []
    r, cls = _stub(monkeypatch, accept_at=2, hooks={2: _signal_now})
    r.on_event = lambda n, d: (events.append(n), cls.order.append("event:" + n), time.sleep(0.3))   # a blocking callback
    orig = _Handle.get_result_async
    _Handle.get_result_async = lambda self: (cls.order.append("get_result"), orig(self))[1]
    try:
        res = _run(r)
    finally:
        _Handle.get_result_async = orig
    assert "event:goal" not in cls.order and events == []                          # callback never ran before / instead of the cancel
    assert cls.order.index("cancel") < cls.order.index("get_result")               # cancel first, result future afterwards
    assert res["reason"] == "Ctrl-C / signal" and res["cancel_confirmed"] is True


def test_raising_on_event_callback_does_not_stop_supervision(monkeypatch, capsys):
    r, cls = _stub(monkeypatch, accept_at=1, result_after=8)
    calls = []

    def bad(name, data):
        calls.append(name)
        raise ValueError("callback boom")
    r.on_event = bad
    res = _run(r)
    out = capsys.readouterr().out
    assert res["status"] == 4 and res["reason"] is None and calls == ["goal"]       # dropped after its first failure
    assert out.count("on_event callback failed") == 1 and r.on_event is None


def test_stop_during_the_goal_callback_with_the_result_already_done_is_reported_stopped(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, result_done_at_accept=True)
    r.on_event = lambda n, d: _signal_now(r) if n == "goal" else None
    res = _run(r)
    assert res["reason"] == "Ctrl-C / signal" and R.finish_goal(r, res, "replay") == R.EXIT_INTERRUPTED and r.h.cancels == 0


# ---------------------------------------------------------------- B
def test_send_that_transmits_and_then_raises_still_cancels_by_uuid(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=None, send_raises=RuntimeError("socket died after transmit"))
    with pytest.raises(R.Abort) as e:
        _run(r)
    assert e.value.code == R.EXIT_FAILED and "acceptance unknown" in str(e.value) and "socket died" in str(e.value)
    assert cls.cancel_uuid_calls and set(cls.cancel_uuid_calls) == {"UUID-OBJ"}


@pytest.mark.parametrize("mode", [
    dict(cancel_uuid_raises=True), dict(spin_raises_after=2), dict(cancel_reply_raises=True),
    dict(accept_at=None, accept_after_s=0.5, get_result_raises=True), dict(accept_at=None, accept_after_s=0.5, cancel_raises=True),
])
def test_every_recovery_step_failing_still_ends_in_abort_failed(monkeypatch, mode):
    attrs = dict(accept_at=None)
    attrs.update(mode)
    r, cls = _stub(monkeypatch, **attrs)
    with pytest.raises(R.Abort) as e:
        _run(r)
    assert e.value.code == R.EXIT_FAILED and "acceptance unknown" in str(e.value) and "E-STOP" in str(e.value)
    assert "Problems during recovery" in str(e.value)


def test_standstill_verification_failing_in_recovery_still_ends_in_abort_failed(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=None)
    r.verify_standstill = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no states"))
    with pytest.raises(R.Abort) as e:
        _run(r)
    assert e.value.code == R.EXIT_FAILED and "standstill verification failed" in str(e.value) and "NOT verified" in str(e.value)


def test_recovery_failure_outside_the_guarded_steps_still_gives_the_abort(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=None)
    r._cancel_unknown = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("total failure"))
    with pytest.raises(R.Abort) as e:
        _run(r)
    assert e.value.code == R.EXIT_FAILED and "FAILED" in str(e.value) and "total failure" in str(e.value) and "E-STOP" in str(e.value)


def test_unknown_goal_message_states_the_limit(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=None)
    with pytest.raises(R.Abort) as e:
        _run(r)
    assert "unknown to the server cancels nothing" in str(e.value) and "WILL run" in str(e.value)
    assert R.UNKNOWN_CANCEL_S == 15.0 and "bounded" in R.Runner._cancel_unknown.__doc__ or "15 s" in R.Runner._cancel_unknown.__doc__


def test_cancel_works_without_a_result_future_and_never_raises(monkeypatch, capsys):
    r, cls = _stub(monkeypatch, get_result_raises=True)
    r.handle = _Handle(r)
    r.result_future = None
    info = r.cancel("test")                                                  # get_result_async raises: still returns
    assert info["cancel_confirmed"] is False and r.handle.cancels == 1
    out = capsys.readouterr().out
    assert "cancel requested" in out.lower() and "NOT confirmed" in out and "E-STOP" in out
    cls.get_result_raises = False
    r2, _ = _stub(monkeypatch)
    r2.handle = _Handle(r2)
    r2.result_future = None
    r2.fut = None
    r2.acc_spin = 0
    r2.h = r2.handle
    info2 = r2.cancel("test")                                                # result future created on demand, terminal reached
    assert info2["cancel_confirmed"] is True and info2["return_code"] == 0 and info2["terminal_status"] == 5


def test_cancel_raising_is_contained(monkeypatch):
    r, cls = _stub(monkeypatch, cancel_raises=True)
    r.handle = _Handle(r)
    r.result_future = _Fut()
    info = r.cancel("test")
    assert info["cancel_confirmed"] is False                                 # printed, not raised


def test_unconfirmed_cancel_is_reported_and_fails_the_run(monkeypatch, capsys):
    r, cls = _stub(monkeypatch, accept_at=1, cancel_never_terminal=True, hooks={5: _signal_now})
    r.cancel = lambda reason, wait_s=0.3, _orig=R.Runner.cancel: _orig(r, reason, wait_s)
    res = _run(r)
    assert res["reason"] == "Ctrl-C / signal" and res["cancel_confirmed"] is False
    code = R.finish_goal(r, res, "replay")
    out = capsys.readouterr().out
    assert code == R.EXIT_FAILED and "CANCEL WAS NOT CONFIRMED" in out and "E-STOP" in out


class _Boom(Exception):
    pass


def test_unexpected_exception_in_execute_is_a_failed_exit_not_a_traceback_crash(monkeypatch, capsys):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.zeros(6))
    shut = []
    monkeypatch.setattr(_FakeRunner, "shutdown", lambda self: shut.append(1))

    class C(_Confirmer):
        def confirm_start(self, ctx):
            raise _Boom("weird")
    code = R.execute(a, tr, pv, pa, confirm=C())
    cap = capsys.readouterr()
    assert code == R.EXIT_FAILED and shut == [1] and "FAILED: unexpected _Boom: weird" in cap.err


def test_interrupt_message_depends_on_whether_a_goal_was_sent(monkeypatch, capsys):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.array([0.1, 0, 0, 0, 0, 0]))

    class C(_Confirmer):
        def confirm_replay(self, ctx):
            raise KeyboardInterrupt
    assert R.execute(a, tr, pv, pa, confirm=C()) == R.EXIT_INTERRUPTED
    out = capsys.readouterr().out
    assert "after 1 goal(s) had been sent" in out and "nothing to cancel" not in out
    a, tr, pv, pa = _fake_setup(monkeypatch, np.zeros(6))

    class C2(_Confirmer):
        def confirm_start(self, ctx):
            raise KeyboardInterrupt
    assert R.execute(a, tr, pv, pa, confirm=C2()) == R.EXIT_INTERRUPTED
    assert "nothing to cancel" in capsys.readouterr().out


def test_shutdown_restores_the_previous_signal_handlers():
    r = _StubRunner(_args("-", "--arm", "arm_left", "--mock-hardware"), ["x"] * 6, "/a")
    old = signal_mod.getsignal(signal_mod.SIGUSR1)
    sentinel = lambda *a: None                                              # noqa: E731
    r._old_handlers = {signal_mod.SIGUSR1: sentinel}
    signal_mod.signal(signal_mod.SIGUSR1, r._on_signal)
    r.exec, r.node, r.rclpy = types.SimpleNamespace(shutdown=lambda: None), types.SimpleNamespace(destroy_node=lambda: None), \
        types.SimpleNamespace(shutdown=lambda: None)
    try:
        R.Runner.shutdown(r)
        assert signal_mod.getsignal(signal_mod.SIGUSR1) is sentinel
    finally:
        signal_mod.signal(signal_mod.SIGUSR1, old)


# ---------------------------------------------------------------- C: ONE observation window (joint states + hardware states)
class _SampleRunner(R.Runner):
    """Real observe_window / confirm_pose / refresh_hardware code; the ROS boundary is replaced.  Feeds joint states from spin()."""
    feed = True
    feed_every = 0.01
    pose = np.zeros(6)
    drift_per_s = 0.0

    def __init__(self, names=None, hw_required=False, mock=True):
        self.names = names or [f"arm_left_joint{i}" for i in range(1, 7)]
        self.args = _args("-", "--arm", "arm_left", *(["--mock-hardware"] if mock else []))
        self.action = "/arm_left_trajectory_controller/follow_joint_trajectory"
        self.pos, self.rx = {}, {}
        self.hist = collections.deque(maxlen=2000)
        self.hw_msgs = collections.deque(maxlen=200)
        self._hw_probe, self._hw_subs = {}, {}
        self.sigint, self.hw_required, self.goal_pending, self.handle = 0, hw_required, False, None
        self._last_feed = 0.0
        self.t0 = time.monotonic()
        self.hw_feed = None
        self.comps, self.comps_err, self.topics, self.topic_msgs = _mock_components(self.names), None, [], {}
        self.evidence = {"cm_nodes": ["/controller_manager"], "status_pubs": ["/jtc"]}
        self.queries = 0
        self.subs, self.unsubs = [], []

    def _query_components(self):
        self.queries += 1
        c = self.comps() if callable(self.comps) else self.comps
        return c, self.comps_err

    def _graph_evidence(self):
        return self.evidence

    def _hw_topics(self):
        return list(self.topics)

    def _hw_subscribe(self, topic):
        self.subs.append(topic)
        for m in self.topic_msgs.get(topic, []):
            self._on_hw(topic, m)
        return topic

    def _hw_unsubscribe(self, sub):
        self.unsubs.append(sub)

    def spin(self, dt=0.02):
        time.sleep(0.003)
        now = time.monotonic()
        if self.feed and now - self._last_feed >= self.feed_every:
            self._last_feed = now
            q = self.pose + self.drift_per_s * max(0.0, now - self.t0 - getattr(self, "drift_from", 0.0)) * (now - self.t0 > getattr(self, "drift_from", 0.0))
            self._on_state(types.SimpleNamespace(name=list(self.names), position=list(q)))
        if self.hw_feed:
            self.hw_feed(self, now)

    def state_age(self):
        return R.Runner.state_age(self)


def _pose_check(r, **kw):
    return R.confirm_pose(r, "replay", np.zeros(6), math.radians(1.0), "x")


def test_single_cached_sample_is_refused_even_if_it_is_still_fresh():
    r = _SampleRunner()
    r.feed = False
    r._on_state(types.SimpleNamespace(name=r.names, position=[0.0] * 6))              # received BEFORE the confirmation
    with pytest.raises(R.Abort) as e:
        _pose_check(r)
    assert "no new joint states" in str(e.value)


def test_only_one_new_sample_set_is_refused(monkeypatch):
    r = _SampleRunner()
    monkeypatch.setattr(R, "PRE_GOAL_STATE_WAIT_S", 0.6)
    n = {"k": 0}

    def one_shot(dt=0.02):
        time.sleep(0.003)
        if n["k"] == 0:
            n["k"] = 1
            r._on_state(types.SimpleNamespace(name=r.names, position=[0.0] * 6))
    r.spin = one_shot
    with pytest.raises(R.Abort) as e:
        _pose_check(r)
    assert "only 1 new joint-state set" in str(e.value)


def test_two_refreshed_sets_accepted():
    r = _SampleRunner()
    q = _pose_check(r)
    assert np.allclose(q, 0.0) and len(r.hist) >= 10


def test_per_joint_updates_count_when_every_joint_was_refreshed_after_the_confirmation():
    r = _SampleRunner()
    r.feed = False
    state = {"i": 0}

    def piecewise(dt=0.02):                                      # joints arrive in two separate messages
        time.sleep(0.003)
        state["i"] += 1
        if state["i"] % 4 == 0:
            r._on_state(types.SimpleNamespace(name=r.names[:3], position=[0.0] * 3))
        elif state["i"] % 4 == 2:
            r._on_state(types.SimpleNamespace(name=r.names[3:], position=[0.0] * 3))
    r.spin = piecewise
    assert np.allclose(_pose_check(r), 0.0)


def test_a_joint_never_refreshed_after_the_confirmation_is_refused(monkeypatch):
    r = _SampleRunner()
    monkeypatch.setattr(R, "PRE_GOAL_STATE_WAIT_S", 0.5)
    r.feed = False
    r._on_state(types.SimpleNamespace(name=r.names, position=[0.0] * 6))

    def partial(dt=0.02):
        time.sleep(0.003)
        r._on_state(types.SimpleNamespace(name=r.names[:5], position=[0.0] * 5))      # joint6 never updated again
    r.spin = partial
    with pytest.raises(R.Abort) as e:
        _pose_check(r)
    assert "no new joint states" in str(e.value)


def test_moving_arm_is_refused_by_the_displacement_bound():
    r = _SampleRunner()
    r.drift_per_s = 0.01                              # 0.57 deg/s
    with pytest.raises(R.Abort) as e:
        _pose_check(r)
    assert "not standing still" in str(e.value)


def test_joint_samples_must_be_recent_at_the_evaluation(monkeypatch):
    monkeypatch.setattr(R, "PRE_GOAL_STATE_WAIT_S", 0.6)
    r = _SampleRunner()
    stop_at = {"t": None}
    real = r.spin

    def spin_then_stall(dt=0.02):
        if stop_at["t"] is None and len(r.hist) >= 40:
            stop_at["t"] = time.monotonic()
            r.feed = False
        real(dt)
    r.spin = spin_then_stall
    r.feed_every = 0.001
    with pytest.raises(R.Abort) as e:                  # the first sets pass the span test but the newest one is too old by then
        _pose_check(r)
    assert "old" in str(e.value) or "no new" in str(e.value) or "only" in str(e.value)


# ---------------------------------------------------------------- C: requirement / ownership (pure)
def _comp(name, cls, joints, state_id=3):
    return {"name": name, "type": "system", "class_type": cls, "state_id": state_id, "state": "active",
            "interfaces": [f"{j}/position" for j in joints]}


J = [f"arm_left_joint{i}" for i in range(1, 7)]


def test_requirement_not_needed_only_for_pure_mock_hardware():
    mock, real = HW.MOCK_PLUGIN, "Igus/Rebel"
    r = HW.frozen_feedback_requirement([_comp("a", mock, J)], J)
    assert r["required"] is False and r["owner"] == "a"
    assert HW.frozen_feedback_requirement([_comp("a", real, J)], J)["required"] is True
    m = HW.frozen_feedback_requirement([_comp("a", mock, J[:3]), _comp("b", real, J[3:])], J)
    assert m["required"] is True and m["owner"] is None
    assert HW.frozen_feedback_requirement([_comp("a", mock, J[:5])], J)["required"] is True
    assert HW.frozen_feedback_requirement([_comp("a", mock, ["other_joint1"])], J)["required"] is True
    assert HW.frozen_feedback_requirement(None, J, "service timeout")["required"] is True
    assert HW.frozen_feedback_requirement([], J)["required"] is True


def test_strict_ownership_in_evaluate_hardware():
    mock = HW.MOCK_PLUGIN
    assert HW.evaluate_hardware([_comp("a", mock, J)], J, mock)["ok"]
    bad = HW.evaluate_hardware([_comp("a", mock, J[:5]), _comp("z", mock, ["x"])], J, mock)
    assert not bad["ok"] and "not claimed by any component" in bad["detail"]
    assert not HW.evaluate_hardware([_comp("a", mock, [])], J, mock)["ok"]


# ---------------------------------------------------------------- C/4: the mock exemption is declared AND observed
def _hw(seq, component="arm_left_hw", **over):
    d = dict(component=component, connected=True, activated=True, latched=False, latch_reason="", status_fresh=True, status_age_s=0.01,
             status_sequence=seq, move_active=False, move_stop_pending=False, drives_disabled_mask=0)
    d.update(over)
    return types.SimpleNamespace(**d)


REAL_COMPS = [_comp("arm_left_hw", "Igus/Rebel", J)]


def _hwrunner(comps, topics=(), msgs=None, err=None, mock=False):
    r = _SampleRunner(mock=mock)
    r.comps, r.comps_err, r.topics, r.topic_msgs = comps, err, list(topics), msgs or {}
    return r


def test_no_flag_means_required_even_if_the_service_shows_mock(capsys):
    r = _hwrunner(_mock_components(J), topics=[], mock=False)
    with pytest.raises(R.Abort) as e:                                  # required -> no HardwareState topic on mock -> refused
        r.refresh_hardware(None, "x")
    assert r.hw_required is True and "no igus_rebel_msgs/msg/HardwareState topic" in str(e.value) and "not declared" in capsys.readouterr().out


def test_flag_plus_mock_service_skips_and_requeries_before_every_goal(capsys):
    r = _hwrunner(_mock_components(J), mock=True)
    r.refresh_hardware(None, "approach")
    r.refresh_hardware(None, "replay")
    assert r.hw_required is False and r.queries == 2 and "NOT required" in capsys.readouterr().out


@pytest.mark.parametrize("comps,err", [
    (REAL_COMPS, None),
    ([_comp("a", HW.MOCK_PLUGIN, J[:3]), _comp("b", "Igus/Rebel", J[3:])], None),
    ([_comp("a", HW.MOCK_PLUGIN, J[:5])], None),
    (None, "service did not answer within 3 s"),
])
def test_declared_mock_but_real_mixed_unclear_or_silent_service_is_refused(comps, err):
    r = _hwrunner(comps, err=err, mock=True)
    with pytest.raises(R.Abort) as e:
        r.refresh_hardware(None, "x")
    assert "declaration and the observed hardware disagree" in str(e.value)


def test_answer_changing_between_approach_and_replay_is_refused_before_the_replay():
    answers = [_mock_components(J), REAL_COMPS]
    r = _hwrunner(lambda: answers.pop(0), mock=True)
    R.confirm_pose(r, "approach", np.zeros(6), math.radians(1.0), "x")                # mock: fine
    with pytest.raises(R.Abort) as e:
        R.confirm_pose(r, "replay", np.zeros(6), math.radians(1.0), "x")              # the stack changed in the meantime
    assert "disagree" in str(e.value)


def test_replay_goal_not_sent_when_the_declaration_stops_holding(monkeypatch):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.array([0.1, 0, 0, 0, 0, 0]))
    answers = {"n": 0}

    def comps(self):
        answers["n"] += 1
        return (_mock_components(self.names) if answers["n"] <= 3 else REAL_COMPS), None     # live, approach, ... then real
    monkeypatch.setattr(_FakeRunner, "_query_components", comps)
    monkeypatch.setattr(_FakeRunner, "observe_window", R.Runner.observe_window)
    monkeypatch.setattr(_FakeRunner, "refresh_hardware", R.Runner.refresh_hardware)
    flip = {"on": False}
    orig_q = _FakeRunner._query_components

    def q(self):
        return (REAL_COMPS if flip["on"] else _mock_components(self.names)), None
    monkeypatch.setattr(_FakeRunner, "_query_components", q)

    class C(_Confirmer):
        def confirm_replay(self, ctx):
            flip["on"] = True
            return True
    monkeypatch.setattr(_FakeRunner, "observe_window", lambda self, t, w, i, label, joints=True: {"q_first": self.q(), "q_last": self.q()})
    with pytest.raises(R.Abort) as e:
        R.execute(a, tr, pv, pa, confirm=C())
    assert "disagree" in str(e.value) and [g[0] for g in _FakeRunner.goals] == ["approach"]


@pytest.mark.parametrize("ev", [{"cm_nodes": ["/a", "/b"], "status_pubs": ["/jtc"]}, {"cm_nodes": ["/a"], "status_pubs": ["/j1", "/j2"]}])
def test_two_controller_managers_or_two_status_publishers_refuse_the_mock_exemption(ev):
    r = _hwrunner(_mock_components(J), mock=True)
    r.evidence = ev
    with pytest.raises(R.Abort) as e:
        r.refresh_hardware(None, "x")
    assert "ambiguous" in str(e.value)


def test_graph_api_unable_to_tell_is_logged_and_not_ambiguous(capsys):
    r = _hwrunner(_mock_components(J), mock=True)
    r.evidence = {"cm_nodes": None, "status_pubs": []}
    r.refresh_hardware(None, "x")
    out = capsys.readouterr().out
    assert r.hw_required is False and "could not enumerate" in out and "no publisher" in out.replace("no publisher(s)", "no publisher")


# ---------------------------------------------------------------- C: HardwareState topic selection (required path)
def test_topic_matching_by_component_name():
    comps = [_comp("arm_left_hw", "Igus/Rebel", J), _comp("arm_right_hw", "Igus/Rebel", [j.replace("left", "right") for j in J])]
    r = _hwrunner(comps, topics=["/rebel_left/hardware_state", "/rebel_right/hardware_state"],
                  msgs={"/rebel_left/hardware_state": [_hw(1, "arm_left_hw")], "/rebel_right/hardware_state": [_hw(1, "arm_right_hw")]})
    r.refresh_hardware(None, "x")
    assert r.hw_topic == "/rebel_left/hardware_state" and r.unsubs == ["/rebel_right/hardware_state"]
    r.refresh_hardware(None, "again")                                   # re-queried, selection kept
    assert r.queries == 2 and r.hw_topic == "/rebel_left/hardware_state"


def test_no_matching_topic_is_refused_naming_what_was_found():
    r = _hwrunner(REAL_COMPS, topics=["/t1"], msgs={"/t1": [_hw(1, "other_hw")]})
    with pytest.raises(R.Abort) as e:
        r.refresh_hardware(None, "x")
    assert "none" in str(e.value) and "other_hw" in str(e.value) and "arm_left_hw" in str(e.value)


def test_two_candidate_topics_for_the_same_component_are_refused(monkeypatch):
    monkeypatch.setattr(R, "HW_DISCOVER_S", 0.3)
    r = _hwrunner(REAL_COMPS, topics=["/a/hardware_state", "/b/hardware_state"],
                  msgs={"/a/hardware_state": [_hw(1)], "/b/hardware_state": [_hw(1)]})
    with pytest.raises(R.Abort) as e:
        r.refresh_hardware(None, "x")
    assert "/a/hardware_state" in str(e.value) and "/b/hardware_state" in str(e.value)


def test_explicit_topic_selects_but_never_disables_and_still_checks_identity(monkeypatch):
    r = _hwrunner(REAL_COMPS, topics=["/x", "/y"], msgs={"/x": [_hw(1)], "/y": [_hw(1)]})
    r.refresh_hardware("/y", "x")
    assert r.hw_topic == "/y" and r.hw_required is True and r.subs == ["/y"]
    monkeypatch.setattr(R, "HW_DISCOVER_S", 0.3)
    r = _hwrunner(REAL_COMPS, msgs={"/y": [_hw(1, "other_hw")]})
    with pytest.raises(R.Abort):
        r.refresh_hardware("/y", "x")
    assert "hardware-state-topic" in R.build_parser().format_help()
    assert "--mock-hardware" in R.build_parser().format_help()
    r = _hwrunner([_comp("a", HW.MOCK_PLUGIN, J[:3]), _comp("b", "Igus/Rebel", J[3:])], msgs={"/y": [_hw(1)]})
    with pytest.raises(R.Abort):
        r.refresh_hardware("/y", "x")


def test_a_candidate_topic_discovered_late_is_not_allowed_to_slip_through():
    r = _hwrunner(REAL_COMPS, topics=["/a"], msgs={"/a": [_hw(1)], "/b": [_hw(1)]})
    calls = {"n": 0}

    def topics():
        calls["n"] += 1
        return ["/a"] if calls["n"] == 1 else ["/a", "/b"]
    r._hw_topics = topics
    with pytest.raises(R.Abort) as e:
        r.refresh_hardware(None, "x")
    assert "more than one" in str(e.value) and "/b" in str(e.value)


# ---------------------------------------------------------------- C: health and ONE window (required path)
def _feed_hw(r, seqs, start_after=0.0, stop_after=None, component="arm_left_hw", **over):
    state = {"i": 0, "last": 0.0}
    t0 = time.monotonic()

    def feed(rr, now):
        if now - t0 < start_after or (stop_after is not None and now - t0 > stop_after):
            return
        if state["i"] < len(seqs) and now - state["last"] >= 0.06:
            state["last"] = now
            r._on_hw(r.hw_topic, _hw(seqs[state["i"]], component, **over))
            state["i"] += 1
    r.hw_feed = feed


def _ready(r):
    r.hw_required, r.hw_topic, r.hw_owner, r._hw_selected_owner = True, "/t", "arm_left_hw", "arm_left_hw"
    r.comps = REAL_COMPS
    r.hw_msgs = r._hw_probe.setdefault("/t", collections.deque(maxlen=200))
    return r


def _real(**kw):
    return _ready(_hwrunner(REAL_COMPS, mock=False))


def test_healthy_joint_and_hardware_in_one_window_passes_and_send_follows_the_evaluation(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, result_after=4)
    r.args = _args("-", "--arm", "arm_left")                           # NOT declared mock: required
    sr = _real()
    seq = list(range(10, 80))
    _feed_hw(sr, seq)
    calls = []
    real_obs = sr.observe_window
    sr.observe_window = lambda *a, **k: (real_obs(*a, **k), calls.append("evaluated"))[0]
    cls.order.clear()
    r.refresh_hardware = lambda *a, **k: None
    res = _run(r, pre_send=lambda: (R.confirm_pose(sr, "replay", np.zeros(6), math.radians(1.0), "x"), cls.order.append("checked")))
    assert calls == ["evaluated"]
    assert cls.order[:4] == ["build", "uuid", "checked", "send"] and res["status"] == 4        # nothing between the check and the send


def test_arm_moving_while_the_hardware_samples_are_awaited_is_refused(monkeypatch):
    monkeypatch.setattr(R, "PRE_GOAL_STATE_WAIT_S", 1.2)
    r = _real()
    r.drift_per_s, r.drift_from = 0.02, 0.4                           # starts moving 0.4 s in (during the hardware wait)
    _feed_hw(r, list(range(10, 80)), start_after=0.9)                  # hardware samples only arrive late
    with pytest.raises(R.Abort) as e:
        _pose_check(r)
    assert "not standing still" in str(e.value)


def test_hardware_sample_old_at_the_evaluation_is_refused(monkeypatch):
    monkeypatch.setattr(R, "PRE_GOAL_STATE_WAIT_S", 1.0)
    r = _real()
    _feed_hw(r, list(range(10, 14)), stop_after=0.45)                  # two+ messages, then silence: all older than 0.3 s later
    r.feed_every = 0.005
    # make the pair/sequence conditions hold early but keep the window running: hardware newest is stale when evaluated
    with pytest.raises(R.Abort) as e:
        _pose_check(r)
    assert "old" in str(e.value) or "no proof" in str(e.value)


def test_foreign_component_messages_are_ignored_and_counted(monkeypatch):
    monkeypatch.setattr(R, "PRE_GOAL_STATE_WAIT_S", 0.5)
    r = _real()
    _feed_hw(r, list(range(10, 80)), component="arm_right_hw")        # healthy, advancing, but another component's
    with pytest.raises(R.Abort) as e:
        _pose_check(r)
    assert "0 new hardware_state message(s) from 'arm_left_hw'" in str(e.value) and "ignored" in str(e.value)


def test_unhealthy_foreign_component_does_not_refuse_but_unhealthy_owner_does():
    r = _real()
    _feed_hw(r, list(range(10, 80)))
    t0 = time.monotonic()
    r._on_hw("/t", _hw(5, "arm_right_hw", latched=True, latch_reason="other arm"))      # not ours: ignored
    assert np.allclose(_pose_check(r), 0.0)


@pytest.mark.parametrize("field,value", [
    ("connected", False), ("activated", False), ("latched", True), ("status_fresh", False), ("move_active", True),
    ("move_stop_pending", True), ("drives_disabled_mask", 4)])
def test_each_hardware_state_field_failing_refuses_and_names_it(field, value):
    r = _real()
    _feed_hw(r, list(range(10, 80)), **{field: value, "latch_reason": "CRI timeout"})
    with pytest.raises(R.Abort) as e:
        _pose_check(r)
    assert field in str(e.value) and "nothing sent" in str(e.value)
    if field == "latched":
        assert "CRI timeout" in str(e.value)


def test_status_sequence_not_advancing_is_refused(monkeypatch):
    monkeypatch.setattr(R, "PRE_GOAL_STATE_WAIT_S", 0.8)
    r = _real()
    _feed_hw(r, [7] * 40)
    with pytest.raises(R.Abort) as e:
        _pose_check(r)
    assert "no proof of fresh robot data" in str(e.value) and "[7, 7" in str(e.value)


def test_messages_received_before_the_confirmation_do_not_count(monkeypatch):
    monkeypatch.setattr(R, "PRE_GOAL_STATE_WAIT_S", 0.5)
    r = _real()
    for q in range(5):
        r._on_hw("/t", _hw(100 + q))
    with pytest.raises(R.Abort) as e:
        _pose_check(r)
    assert "0 new hardware_state" in str(e.value)


def test_first_live_state_reading_also_needs_the_health_check():
    r = _real()
    _feed_hw(r, list(range(10, 40)), latched=True, latch_reason="drive fault")
    with pytest.raises(R.Abort) as e:
        r.hw_health_check(time.monotonic(), 1.0, "live state")
    assert "live state" in str(e.value) and "latched" in str(e.value) and "drive fault" in str(e.value)


@pytest.mark.parametrize("over,needle", [(dict(latched=True, latch_reason="x"), "latched"), (dict(connected=False), "connected"),
                                         (dict(activated=False), "activated"), (dict(drives_disabled_mask=2), "drives_disabled_mask")])
def test_goal_is_cancelled_when_the_hardware_state_goes_bad(monkeypatch, over, needle):
    r, cls = _stub(monkeypatch, accept_at=1)
    r.hw_required, r.hw_owner = True, "arm_left_hw"
    r.hw_msgs = collections.deque([(time.monotonic(), _hw(1))], maxlen=50)
    r.hooks[6] = lambda rr: rr.hw_msgs.append((time.monotonic(), _hw(2, **over)))
    res = _run(r)
    assert res["reason"].startswith("hardware state:") and needle in res["reason"] and r.h.cancels == 1 and res["cancel_confirmed"] is True


def _watch_runner(monkeypatch, msgs, **cls_attrs):
    r, cls = _stub(monkeypatch, accept_at=1, **cls_attrs)
    r.hw_required, r.hw_owner = True, "arm_left_hw"
    r.hw_msgs = collections.deque(maxlen=50)
    r.hooks[4] = lambda rr: [rr.hw_msgs.append((time.monotonic(), m)) for m in msgs]
    return r


def test_running_goal_is_cancelled_on_two_consecutive_status_fresh_false(monkeypatch):
    r = _watch_runner(monkeypatch, [_hw(1, status_fresh=False), _hw(2, status_fresh=False)])
    res = _run(r)
    assert "status_fresh=false in two consecutive" in res["reason"] and r.h.cancels == 1


def test_adjacent_equal_sequences_within_the_stagnation_time_do_not_cancel(monkeypatch):
    r = _watch_runner(monkeypatch, [_hw(5), _hw(5)], result_after=30)             # healthy link: same snapshot published twice
    res = _run(r)
    assert res["reason"] is None and res["status"] == 4


def test_no_sequence_advance_for_longer_than_the_stagnation_time_cancels(monkeypatch):
    monkeypatch.setattr(R, "HW_SEQ_STAGNATION_S", 0.15)
    monkeypatch.setattr(R, "HW_SILENCE_S", 5.0)
    r = _watch_runner(monkeypatch, [_hw(5), _hw(5), _hw(5)])
    r.hooks[40] = lambda rr: rr.hw_msgs.append((time.monotonic(), _hw(5)))      # still alive (not silent), still the same sequence
    res = _run(r)
    assert "status_sequence stuck at 5" in res["reason"] and r.h.cancels == 1


def test_publications_bunched_by_flag_changes_do_not_cancel(monkeypatch):
    monkeypatch.setattr(R, "HW_SEQ_STAGNATION_S", 0.4)
    r = _watch_runner(monkeypatch, [_hw(1), _hw(2), _hw(2), _hw(2), _hw(3)], result_after=30)
    res = _run(r)
    assert res["reason"] is None and res["status"] == 4


def test_single_stale_message_or_advancing_sequence_does_not_cancel(monkeypatch):
    r = _watch_runner(monkeypatch, [_hw(1, status_fresh=False), _hw(2)], result_after=40)
    r.hooks[5] = lambda rr: rr.hw_msgs.append((time.monotonic(), _hw(3)))
    res = _run(r)
    assert res["reason"] is None and res["status"] == 4


def test_running_goal_ignores_another_components_messages_but_goes_silent_on_its_own(monkeypatch):
    monkeypatch.setattr(R, "HW_SILENCE_S", 0.15)
    r = _watch_runner(monkeypatch, [_hw(1), _hw(2, "arm_right_hw", latched=True)])
    r.hooks[8] = lambda rr: rr.hw_msgs.append((time.monotonic(), _hw(3, "arm_right_hw", status_fresh=False)))
    res = _run(r)
    assert "no hardware_state message from 'arm_left_hw'" in res["reason"]


def test_goal_is_cancelled_when_the_hardware_state_goes_silent(monkeypatch):
    monkeypatch.setattr(R, "HW_SILENCE_S", 0.15)
    r, cls = _stub(monkeypatch, accept_at=1)
    r.hw_required, r.hw_owner = True, "arm_left_hw"
    r.hw_msgs = collections.deque([(time.monotonic(), _hw(1))], maxlen=50)
    res = _run(r)
    assert "no hardware_state message" in res["reason"] and r.h.cancels == 1
    assert R.HW_SILENCE_S == 0.15 and "NOT yet validated" in R.Runner._hw_watch.__doc__


def test_mock_hardware_goal_has_no_hardware_watchdog(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, result_after=10)
    res = _run(r)
    assert res["reason"] is None and r.hw_required is False


# ================================================================ round 3: evidence for cancel_confirmed, exit codes, callbacks
def _res(status=5, raises=False):
    class F(_Fut):
        def result(self):
            if raises:
                raise RuntimeError("cannot decode")
            return types.SimpleNamespace(status=status, result=types.SimpleNamespace(error_code=0, error_string=""))
    f = F()
    f.set(True)
    return f


def _cancel_runner(monkeypatch, result_fut):
    r, cls = _stub(monkeypatch)
    r.handle = _Handle(r)
    r.result_future = result_fut
    return r


@pytest.mark.parametrize("status,words", [(5, "CANCELED"), (4, "FINISHED"), (6, "ABORTED")])
def test_cancel_is_confirmed_only_by_a_decoded_terminal_status(monkeypatch, capsys, status, words):
    r = _cancel_runner(monkeypatch, _res(status))
    info = r.cancel("x", wait_s=0.3)
    out = capsys.readouterr().out
    assert info["cancel_confirmed"] is True and info["terminal_status"] == status and words in out
    assert "holds the current position" not in out and "measurement below" in out


def test_done_future_whose_result_raises_is_not_a_confirmation(monkeypatch, capsys):
    r = _cancel_runner(monkeypatch, _res(raises=True))
    info = r.cancel("x", wait_s=0.2)
    assert info["cancel_confirmed"] is False and info["terminal_status"] is None and r.done is False
    assert "can not be decoded" in capsys.readouterr().out


def test_unknown_status_is_not_a_confirmation(monkeypatch):
    r = _cancel_runner(monkeypatch, _res(status=2))
    assert r.cancel("x", wait_s=0.2)["cancel_confirmed"] is False


def test_done_before_loop_with_stop_and_unreadable_result_is_not_confirmed_and_cancels(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, result_done_at_accept=True)
    orig = _Handle.get_result_async
    _Handle.get_result_async = lambda self: (self.result_fut.__setattr__("result", lambda: (_ for _ in ()).throw(RuntimeError("bad"))), orig(self))[1]
    r.on_event = lambda n, d: _signal_now(r) if n == "goal" else None
    try:
        res = _run(r)
    finally:
        _Handle.get_result_async = orig
    assert res["reason"] == "Ctrl-C / signal" and res["cancel_confirmed"] is False and r.h.cancels >= 1
    assert res["text"] == "result unreadable" and res["terminal_status"] is None


def test_exit_path_retries_the_cancel_while_unwinding_and_unconfirmed(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, cancel_never_terminal=True)
    r.on_event = lambda n, d: (_ for _ in ()).throw(KeyError("x"))               # swallowed by _emit: not an exception path
    r.cancel = lambda reason, wait_s=0.2, _o=R.Runner.cancel: _o(r, reason, wait_s)
    r.hooks[3] = lambda rr: (_ for _ in ()).throw(RuntimeError("supervision blew up"))
    with pytest.raises(RuntimeError):
        _run(r)
    assert r.h.cancels >= 1                                                      # the exit path cancelled


def test_result_dict_carries_the_terminal_status(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, result_after=3)
    assert _run(r)["terminal_status"] == 4


# ---------------------------------------------------------------- item 2: cancel first, prints that raise, exit codes
def test_cancel_request_is_sent_before_any_output_and_a_raising_print_changes_nothing(monkeypatch):
    r, cls = _stub(monkeypatch)
    r.handle = r.h = _Handle(r)
    r.acc_spin = 0
    r.result_future = r.handle.result_fut
    order = []
    orig = _Handle.cancel_goal_async
    _Handle.cancel_goal_async = lambda self: (order.append("request"), orig(self))[1]
    monkeypatch.setattr("builtins.print", lambda *a, **k: (order.append("print"), (_ for _ in ()).throw(BrokenPipeError("pipe")))[1])
    try:
        info = r.cancel("x", wait_s=0.3)
    finally:
        _Handle.cancel_goal_async = orig
    assert order[0] == "request" and info["request_sent"] is True and info["cancel_confirmed"] is True


def test_exit_path_retries_when_no_cancel_request_was_sent(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, cancel_raises=True)
    r.hooks[3] = lambda rr: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        _run(r)
    assert r.h.cancels >= 1                                                      # the exit path tried (and failed to send)
    assert r.cancel_attempted is False                                           # still no request actually went out


def test_second_signal_during_the_standstill_verification_keeps_the_failure_code_for_an_unconfirmed_cancel(monkeypatch, capsys):
    seen = []

    def hold(self, label, t_stop, **kw):
        try:
            self._on_signal(2, None)                                               # another Ctrl-C arrives during the verification
        except KeyboardInterrupt:
            seen.append("raised")
        return dict(standstill_verified=True, time_to_standstill_s=0.1, max_excursion_deg=0.0, travel_after_stop_deg=0.0,
                    still_window_s=0.5, standstill_detail="")
    r, cls = _stub(monkeypatch, accept_at=1, cancel_never_terminal=True, hooks={3: _signal_now}, verify_standstill=hold)
    r.cancel = lambda reason, wait_s=0.3, _orig=R.Runner.cancel: _orig(r, reason, wait_s)
    res = _run(r)
    assert res["cancel_confirmed"] is False and R.finish_goal(r, res, "replay") == R.EXIT_FAILED and seen == []


def test_second_signal_during_the_standstill_verification_after_a_confirmed_stop_still_exits_130(monkeypatch):
    def hold(self, label, t_stop, **kw):
        self._on_signal(2, None)
        return dict(standstill_verified=True, time_to_standstill_s=0.1, max_excursion_deg=0.0, travel_after_stop_deg=0.0,
                    still_window_s=0.5, standstill_detail="")
    r, cls = _stub(monkeypatch, accept_at=1, hooks={3: _signal_now}, verify_standstill=hold)
    res = _run(r)
    assert res["cancel_confirmed"] is True and R.finish_goal(r, res, "replay") == R.EXIT_INTERRUPTED


def test_unconfirmed_stop_end_to_end_through_execute_exits_failed(monkeypatch):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.array([0.1, 0, 0, 0, 0, 0]))
    code = {}

    def run_goal(self, label, tt, pos, vel, pre_send=None):
        if pre_send:
            pre_send()
        _FakeRunner.goals.append((label, 1.0))
        return {"reason": "Ctrl-C / signal", "worst_err_deg": 0.0, "status": None, "code": None, "text": "no result received",
                "cancel_confirmed": False, "terminal_status": None}
    monkeypatch.setattr(_FakeRunner, "run_goal", run_goal)
    assert R.execute(a, tr, pv, pa, confirm=_Confirmer()) == R.EXIT_FAILED
    assert [g[0] for g in _FakeRunner.goals] == ["approach"]                        # no replay after an unconfirmed stop


# ---------------------------------------------------------------- item 5-8
def test_every_callback_goes_through_the_guard_and_a_dropped_callback_is_never_called_again(monkeypatch, capsys):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.zeros(6))
    calls = []

    def cb(name, data):
        calls.append(name)
        raise ValueError("cb broke")
    code = R.execute(a, tr, pv, pa, confirm=_Confirmer(), on_event=cb)
    assert code == 0 and calls == ["live"]                                          # first failure drops it; replay outcome unaffected
    assert capsys.readouterr().out.count("on_event callback failed") == 1


def test_finish_goal_callback_error_does_not_hide_a_stop(monkeypatch):
    r, cls = _stub(monkeypatch)
    r.on_event = lambda n, d: (_ for _ in ()).throw(ValueError("x"))
    res = {"status": 5, "code": 0, "text": "", "reason": "Ctrl-C / signal", "worst_err_deg": 0.0, "cancel_confirmed": True,
           "sent": True, "standstill_verified": True}
    assert R.finish_goal(r, res, "replay") == R.EXIT_INTERRUPTED and r.on_event is None


def test_unknown_goal_recovery_keeps_retrying_for_the_whole_window_despite_many_problems(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=None, cancel_uuid_raises=True)
    r.unknown_cancel_s = 0.6
    t0 = time.monotonic()
    with pytest.raises(R.Abort) as e:
        _run(r)
    assert time.monotonic() - t0 >= 0.55 and "Problems during recovery" in str(e.value)


def test_unknown_goal_problem_list_is_capped_but_counted(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=None, spin_raises_after=0)
    r.unknown_cancel_s = 0.8
    with pytest.raises(R.Abort) as e:
        _run(r)
    m = re.search(r"Problems during recovery \((\d+)\)", str(e.value))
    assert m and int(m.group(1)) > 0 and str(e.value).count("spin failed") <= 31


def test_module_docstring_matches_the_defaults_and_requirements():
    d = R.__doc__
    assert "--max-acc 0.55" not in d and "--max-acc 0.40" in d and "--mock-hardware" in d
    assert "two refreshed sets" in d and "two messages containing all six joints" not in d


# ================================================================ final pass
def test_emit_drops_the_callback_first_even_if_reporting_raises(monkeypatch):
    r, cls = _stub(monkeypatch)
    r.on_event = lambda n, d: (_ for _ in ()).throw(ValueError("cb"))
    monkeypatch.setattr("builtins.print", lambda *a, **k: (_ for _ in ()).throw(BrokenPipeError("pipe")))
    r._emit("goal", {})                                                         # neither the callback nor the report may escape
    assert r.on_event is None


def test_broken_output_and_raising_callback_do_not_change_the_finish_goal_code(monkeypatch):
    r, cls = _stub(monkeypatch)
    r.on_event = lambda n, d: (_ for _ in ()).throw(ValueError("cb"))
    monkeypatch.setattr("builtins.print", lambda *a, **k: (_ for _ in ()).throw(BrokenPipeError("pipe")))
    res = {"status": None, "code": None, "text": "x", "reason": "Ctrl-C / signal", "worst_err_deg": 0.0, "cancel_confirmed": False,
           "sent": True, "standstill_verified": True}
    assert R.finish_goal(r, res, "replay") == R.EXIT_FAILED and r.on_event is None
    r2, _ = _stub(monkeypatch)
    res2 = dict(res, status=5, code=0, cancel_confirmed=True)
    assert R.finish_goal(r2, res2, "replay") == R.EXIT_INTERRUPTED


def test_supervision_continues_when_callback_and_output_both_fail(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, result_after=6)
    r.on_event = lambda n, d: (_ for _ in ()).throw(ValueError("cb"))
    monkeypatch.setattr("builtins.print", lambda *a, **k: (_ for _ in ()).throw(BrokenPipeError("pipe")))
    res = _run(r)
    assert res["status"] == 4 and r.on_event is None


def test_live_banner_is_accurate_about_ctrl_c():
    import inspect
    src = inspect.getsource(R.execute)
    assert "within a fraction of a second" not in src and "REQUESTS a cancel" in src and "E-STOP is the stop" in src
    assert "keeps running if this script is killed" in src


def test_a_stop_latched_after_the_approach_ends_the_run_before_the_replay_prompt(monkeypatch):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.array([0.1, 0, 0, 0, 0, 0]))
    c = _Confirmer()
    orig = _FakeRunner.run_goal

    def run_goal(self, label, *rest, **kw):
        res = orig(self, label, *rest, **kw)
        if label == "approach":
            self.sigint = 1                                  # latched while finish_goal holds signals after the approach
        return res
    monkeypatch.setattr(_FakeRunner, "run_goal", run_goal)
    assert R.execute(a, tr, pv, pa, confirm=c) == R.EXIT_INTERRUPTED
    assert c.asked == ["start", "approach"]                  # the replay prompt was never shown
    assert [g[0] for g in _FakeRunner.goals] == ["approach"]


def test_a_stop_latched_before_the_first_prompt_ends_the_run_there(monkeypatch):
    a, tr, pv, pa = _fake_setup(monkeypatch, np.zeros(6))
    monkeypatch.setattr(_FakeRunner, "refresh_hardware", lambda self, *a, **k: setattr(self, "sigint", 1))
    c = _Confirmer()
    assert R.execute(a, tr, pv, pa, confirm=c) == R.EXIT_INTERRUPTED and c.asked == []


def test_wording_limits_are_stated():
    d = R.__doc__
    assert "exactly one exists" in d and "can not tell is logged and allowed" in d
    assert "never 130" not in d and "can still end the" in d
    assert "BaseException raised inside the retry loop ends the retries" in R.Runner._cancel_unknown.__doc__
    assert "status value is validated" in R.Runner._terminal_status.__doc__
    assert "MORE than one" in R.Runner._check_mock_evidence.__doc__ and "exactly one" not in R.Runner._check_mock_evidence.__doc__.replace("exactly one exists", "")


# ================================================================ phase 4 engine: gate hooks, plan deviation, verified standstill
class _Gate:
    """Hooks object that records its calls into the stub's order list."""

    def __init__(self, cls, check_exc=None, acquire_exc=None, acquire_sleep=0.0, tick_fn=None, rel_exc=None, only=None):
        self.order, self.cls = cls.order, cls
        self.check_exc, self.acquire_exc, self.acquire_sleep, self.tick_fn, self.rel_exc = check_exc, acquire_exc, acquire_sleep, tick_fn, rel_exc
        self.released_calls, self.ticks, self.args_seen = [], [], {}
        if only is not None:                                   # offer only these methods (every method is optional)
            for n in ("check_path", "acquire", "tick", "released"):
                if n not in only:
                    setattr(self, n, None)

    def check_path(self, run, label, uuid_text, tt, pos, vel):
        self.order.append("check_path")
        self.args_seen["check_path"] = (label, uuid_text, tt, pos, vel)
        if self.check_exc:
            raise self.check_exc

    def acquire(self, run, label, uuid_text):
        self.order.append("acquire")
        self.args_seen["acquire"] = (label, uuid_text)
        if self.acquire_sleep:
            time.sleep(self.acquire_sleep)
        if self.acquire_exc:
            raise self.acquire_exc

    def tick(self, run, label, uuid_text, el_s, phase):
        self.ticks.append((phase, el_s))
        if self.tick_fn:
            return self.tick_fn(run, phase, el_s)
        return None

    def released(self, run, label, uuid_text, res):
        self.order.append("released")
        self.released_calls.append((label, uuid_text, res))
        if self.rel_exc:
            raise self.rel_exc


def _gate_stub(monkeypatch, gate_kw=None, **cls_attrs):
    r, cls = _stub(monkeypatch, **cls_attrs)
    return r, cls, _Gate(cls, **(gate_kw or {}))


def test_hooks_order_check_path_pre_send_acquire_send_and_released_once_with_the_result(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch, accept_at=1, result_after=6)
    res = r.run_goal("replay", TT, PP, PP, pre_send=lambda: cls.order.append("pre_send"), hooks=g)
    assert cls.order[:6] == ["build", "uuid", "check_path", "pre_send", "acquire", "send"]
    assert g.args_seen["check_path"][:2] == ("replay", "uuid-text-1234") and g.args_seen["check_path"][2] is TT
    assert g.args_seen["acquire"] == ("replay", "uuid-text-1234")
    assert cls.order.count("released") == 1 and cls.order[-1] == "released"
    (lab, u, got), = g.released_calls
    assert lab == "replay" and u == "uuid-text-1234" and got is res
    assert res["goal_uuid"] == "uuid-text-1234" and res["sent"] is True and res["acceptance_known"] is True and res["status"] == 4
    assert res["standstill_verified"] is None and res["worst_plan_dev_deg"] == 0.0           # no stop: no verification


def test_goal_event_and_result_carry_the_goal_uuid_and_sent(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, result_after=5)
    ev = []
    r.on_event = lambda n, d: ev.append((n, d))
    res = _run(r)
    goal = [d for n, d in ev if n == "goal"][0]
    assert goal["goal_uuid"] == "uuid-text-1234" and goal["sent"] is True
    R.finish_goal(r, res, "replay")
    gr = [d for n, d in ev if n == "goal_result"][0]
    assert gr["goal_uuid"] == "uuid-text-1234" and gr["sent"] is True and "worst_plan_dev_deg" in gr and "standstill_verified" in gr


@pytest.mark.parametrize("which,exc,code", [("check_path", R.Abort("path refused", R.EXIT_REFUSED), R.EXIT_REFUSED),
                                            ("check_path", ValueError("boom"), R.EXIT_REFUSED),
                                            ("acquire", R.Abort("lease refused", R.EXIT_FAILED), R.EXIT_FAILED),
                                            ("acquire", RuntimeError("boom"), R.EXIT_REFUSED)])
def test_hook_abort_or_foreign_exception_sends_nothing_and_released_only_after_acquire(monkeypatch, which, exc, code):
    r, cls, g = _gate_stub(monkeypatch, {which.replace("check_path", "check") + "_exc": exc})
    pre = []
    with pytest.raises(R.Abort) as e:
        r.run_goal("replay", TT, PP, PP, pre_send=lambda: pre.append(1), hooks=g)
    assert e.value.code == code and cls.sent == []
    if isinstance(exc, ValueError) or isinstance(exc, RuntimeError):
        assert type(exc).__name__ in str(e.value) and "boom" in str(e.value) and which in str(e.value)
    assert g.released_calls == []                                          # acquire never returned
    assert (pre == [1]) == (which == "acquire") and ("acquire" in cls.order) == (which == "acquire")
    assert r.goal_pending is False


def test_released_is_called_when_pre_send_refuses_after_nothing_was_acquired_never(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch)
    with pytest.raises(R.Abort):
        r.run_goal("replay", TT, PP, PP, pre_send=lambda: (_ for _ in ()).throw(R.Abort("arm moved")), hooks=g)
    assert cls.sent == [] and g.released_calls == [] and "acquire" not in cls.order


def test_send_deadline_after_acquire_sends_nothing_and_releases(monkeypatch):
    monkeypatch.setattr(R, "SEND_DEADLINE_S", -1.0)                    # any time since acquire returned is "too late"
    r, cls, g = _gate_stub(monkeypatch)
    with pytest.raises(R.Abort) as e:
        r.run_goal("replay", TT, PP, PP, hooks=g)
    assert e.value.code == R.EXIT_REFUSED and "not sent" in str(e.value) and cls.sent == []
    (lab, u, got), = g.released_calls
    assert got is None and r.goal_info["sent"] is False and r.goal_info["acquired"] is True


def test_a_slow_acquire_itself_is_not_counted_only_the_time_after_it_returned(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch, {"acquire_sleep": 0.4}, accept_at=1, result_after=5)    # the real deadline 0.25 s
    res = r.run_goal("replay", TT, PP, PP, hooks=g)
    assert len(cls.sent) == 1 and res["status"] == 4


def test_every_hook_is_optional_and_hooks_none_changes_nothing(monkeypatch):
    for hooks in (None, object(), _Gate(type("C", (), {"order": []}), only=())):
        r, cls = _stub(monkeypatch, accept_at=1, result_after=5)
        res = r.run_goal("replay", TT, PP, PP, hooks=hooks)
        assert res["status"] == 4 and len(cls.sent) == 1


def test_a_stop_latched_before_the_hooks_calls_none_of_them(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch)
    r.sigint = 1
    res = r.run_goal("replay", TT, PP, PP, hooks=g)
    assert res["sent"] is False and cls.sent == [] and "check_path" not in cls.order and g.released_calls == []
    assert R.finish_goal(r, res, "replay") == R.EXIT_INTERRUPTED


def test_a_stop_latched_during_pre_send_skips_acquire(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch)
    res = r.run_goal("replay", TT, PP, PP, pre_send=lambda: _signal_now(r), hooks=g)
    assert cls.sent == [] and res["sent"] is False and "acquire" not in cls.order


def test_a_stop_latched_after_acquire_sends_nothing_but_still_releases(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch)
    g.acquire = lambda run, label, u: (cls.order.append("acquire"), _signal_now(run))
    res = r.run_goal("replay", TT, PP, PP, hooks=g)
    assert cls.sent == [] and res["sent"] is False and len(g.released_calls) == 1 and g.released_calls[0][2] is res


def test_tick_reason_in_the_run_loop_cancels_with_that_reason(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch, {"tick_fn": lambda run, phase, el: "lease lost" if phase == "run" and el > 0.05 else None},
                           accept_at=1, fb_feed=True)
    res = r.run_goal("replay", TT, PP, PP, hooks=g)
    assert res["reason"] == "lease lost" and r.h.cancels == 1 and res["cancel_confirmed"] is True
    assert R.finish_goal(r, res, "replay") == R.EXIT_ABORTED
    assert {p for p, _ in g.ticks} == {"accept", "run"} and res["standstill_verified"] is True


def test_tick_runs_once_per_loop_iteration_directly_after_spin(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch, accept_at=3, result_after=6, fb_feed=True)
    seen = []
    orig = r.spin
    r.spin = lambda dt=0.02: (orig(dt), seen.append(("spin", r.spins)))
    g.tick_fn = lambda run, phase, el: seen.append(("tick", run.spins))
    r.run_goal("replay", TT, PP, PP, hooks=g)
    ticks = [x for x in seen if x[0] == "tick"]
    assert ticks and all(seen[seen.index(t) - 1] == ("spin", t[1]) for t in ticks)       # a tick always follows a spin of the same count


def test_tick_reason_during_the_acknowledgement_cancels_once_the_handle_exists(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch, {"tick_fn": lambda run, phase, el: "guard says stop" if phase == "accept" else None},
                           accept_at=5)
    res = r.run_goal("replay", TT, PP, PP, hooks=g)
    assert len(cls.sent) == 1 and res["reason"] == "guard says stop" and r.h.cancels == 1 and res["status"] == 5
    assert cls.order.index("send") < cls.order.index("cancel") and res["cancel_confirmed"] is True
    assert [p for p, _ in g.ticks].count("accept") >= 2 and "run" not in {p for p, _ in g.ticks}


def test_tick_reason_during_an_acknowledgement_that_never_comes_ends_in_the_unknown_path(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch, {"tick_fn": lambda run, phase, el: "guard says stop"}, accept_at=None)
    with pytest.raises(R.Abort) as e:
        r.run_goal("replay", TT, PP, PP, hooks=g)
    assert e.value.code == R.EXIT_FAILED and "acceptance unknown" in str(e.value) and cls.cancel_uuid_calls
    assert len(g.released_calls) == 1 and g.released_calls[0][2] is None and r.goal_info["acceptance_known"] is False


@pytest.mark.parametrize("phase", ["accept", "run"])
def test_tick_exception_is_a_cancel_reason(monkeypatch, phase):
    def bad(run, ph, el):
        if ph == phase:
            raise RuntimeError("hook broke")
    r, cls, g = _gate_stub(monkeypatch, {"tick_fn": bad}, accept_at=3 if phase == "accept" else 1, fb_feed=True)
    res = r.run_goal("replay", TT, PP, PP, hooks=g)
    assert res["reason"] == "supervision hook failed (RuntimeError: hook broke)" and r.h.cancels == 1


def test_released_once_on_abort_keyboardinterrupt_unknown_acceptance_and_exceptions_from_it_are_swallowed(monkeypatch, capsys):
    # Abort after acquire: the goal is rejected
    r, cls, g = _gate_stub(monkeypatch, accept_at=2, accepted=False)
    with pytest.raises(R.Abort):
        r.run_goal("replay", TT, PP, PP, hooks=g)
    assert len(g.released_calls) == 1 and g.released_calls[0][2] is None and r.goal_info["sent"] is True
    # KeyboardInterrupt in the supervision loop
    r, cls, g = _gate_stub(monkeypatch, accept_at=1, fb_feed=True,
                           hooks={4: lambda rr: (_ for _ in ()).throw(KeyboardInterrupt())})
    with pytest.raises(KeyboardInterrupt):
        r.run_goal("replay", TT, PP, PP, hooks=g)
    assert len(g.released_calls) == 1 and g.released_calls[0][2] is None and r.h.cancels >= 1 and cls.order[-1] == "released"
    assert r.goal_info["standstill_verified"] is True                      # the exit path verified before the release
    # unknown acceptance
    r, cls, g = _gate_stub(monkeypatch, accept_at=None)
    with pytest.raises(R.Abort):
        r.run_goal("replay", TT, PP, PP, hooks=g)
    assert len(g.released_calls) == 1 and r.goal_info["standstill_verified"] is True
    # released raising: reported, swallowed, the result still returned
    r, cls, g = _gate_stub(monkeypatch, {"rel_exc": RuntimeError("release broke")}, accept_at=1, result_after=5)
    res = r.run_goal("replay", TT, PP, PP, hooks=g)
    assert res["status"] == 4 and "released hook failed (RuntimeError: release broke)" in capsys.readouterr().out


def test_released_runs_after_the_standstill_verification(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch, accept_at=1, hooks={3: _signal_now}, standstill_calls=[])
    orig = r.verify_standstill
    r.verify_standstill = lambda *a, **k: (cls.order.append("verify"), orig(*a, **k))[1]
    res = r.run_goal("replay", TT, PP, PP, hooks=g)
    assert cls.order.index("verify") < cls.order.index("released") and g.released_calls[0][2]["standstill_verified"] is True


# ---------------------------------------------------------------- B: plan deviation
PTT = np.array([0.0, 1.0, 2.0, 3.0])
PPOS = np.outer(PTT, np.ones(6))                       # 1 rad/s on every joint
PVEL = np.ones((4, 6))


def test_plan_deviation_function_is_lag_tolerant_and_clamped():
    d, j = R.plan_deviation(PTT, PPOS, PVEL, np.full(6, 0.5), 1.0)                   # plan(0.5) is inside [0, 1]: only the grid step
    assert d < 0.03                                                                    # (1 rad/s / 19 / 2) is left
    q = np.full(6, 0.5)
    q[2] = 0.9
    d, j = R.plan_deviation(PTT, PPOS, PVEL, q, 1.0)
    assert abs(d - 0.2) < 0.03                                                         # best plan time s = 0.7
    d, _ = R.plan_deviation(PTT, PPOS, PVEL, np.full(6, 3.0), 10.0)                  # long after the end: the end point
    assert d < 1e-9
    d, _ = R.plan_deviation(PTT, PPOS, PVEL, np.full(6, 2.5), 10.0)
    assert abs(d - 0.5) < 1e-9
    d, _ = R.plan_deviation(PTT, PPOS, PVEL, np.full(6, 5.0), 0.2)                   # foreign pose: far from the plan
    assert d > 4.0


def test_plan_deviation_is_cheap():
    q = np.full(6, 1.2)
    n = 500
    t0 = time.perf_counter()
    for _ in range(n):
        R.plan_deviation(PTT, PPOS, PVEL, q, 1.2)
    assert (time.perf_counter() - t0) / n < 5e-4


def _plan_runner(monkeypatch, q_of, **kw):
    r, cls = _stub(monkeypatch, accept_at=1, fb_feed=True, **kw)
    r.q_fn = lambda: q_of(r)
    return r, cls


def _since(r):
    return time.monotonic() - r.t_send


def test_following_the_plan_with_half_a_second_lag_does_not_trip(monkeypatch):
    r, cls = _plan_runner(monkeypatch, lambda rr: np.full(6, max(0.0, _since(rr) - 0.5)), result_after=500)
    res = r.run_goal("replay", PTT, PPOS, PVEL)
    assert res["reason"] is None and res["status"] == 4 and res["worst_plan_dev_deg"] < 2.0


def test_jump_to_a_foreign_hold_pose_trips_after_the_hold_time(monkeypatch):
    jump = {}

    def q_of(rr):
        t = _since(rr)
        if t < 0.3:
            return np.full(6, t)
        jump.setdefault("t", rr.t_send + 0.3)
        return np.full(6, 1.5)                                  # another command source holds the arm elsewhere
    r, cls = _plan_runner(monkeypatch, q_of)
    cancel_t = []
    orig = r.cancel
    r.cancel = lambda reason, wait_s=3.0: (cancel_t.append(time.monotonic()), orig(reason, wait_s))[1]
    res = r.run_goal("replay", PTT, PPOS, PVEL)
    assert res["reason"].startswith("the arm left the commanded path by") and "--max-plan-dev-deg 5" in res["reason"]
    assert "joint1" in res["reason"] and "replaced the trajectory" in res["reason"]
    assert 0.2 <= cancel_t[0] - jump["t"] < 0.7 and res["worst_plan_dev_deg"] > 60
    assert R.finish_goal(r, res, "replay") == R.EXIT_ABORTED


def test_a_single_outlier_sample_does_not_trip(monkeypatch):
    n = {"i": 0}

    def q_of(rr):
        n["i"] += 1
        return np.full(6, 1.5) if n["i"] == 40 else np.full(6, _since(rr))
    r, cls = _plan_runner(monkeypatch, q_of, result_after=300)
    res = r.run_goal("replay", PTT, PPOS, PVEL)
    assert res["reason"] is None and res["status"] == 4 and res["worst_plan_dev_deg"] > 20


def test_the_plan_deviation_limit_is_the_cli_option(monkeypatch):
    assert R.build_parser().parse_args(["x"]).max_plan_dev_deg == 5.0
    r, cls = _plan_runner(monkeypatch, lambda rr: np.full(6, _since(rr)) + 0.1, result_after=300)     # 0.1 rad = 5.7 deg off
    r.args.max_plan_dev_deg = 8.0
    assert r.run_goal("replay", PTT, PPOS, PVEL)["reason"] is None
    r, cls = _plan_runner(monkeypatch, lambda rr: np.full(6, _since(rr)) + 0.1 + 0.2 * (_since(rr) > 0.0), result_after=300)
    res = r.run_goal("replay", PTT, PPOS, PVEL)                                                          # 0.3 rad = 17 deg off
    assert res["reason"].startswith("the arm left the commanded path")


def test_plan_deviation_is_in_the_sample_event(monkeypatch):
    r, cls = _plan_runner(monkeypatch, lambda rr: np.full(6, _since(rr)), result_after=50)
    ev = []
    r.on_event = lambda n, d: ev.append((n, d))
    r.run_goal("replay", PTT, PPOS, PVEL)
    samples = [d for n, d in ev if n == "sample"]
    assert samples and all("plan_dev_rad" in d and d["plan_dev_rad"] is not None and d["plan_dev_rad"] < 0.05 for d in samples)


# ---------------------------------------------------------------- C: standstill proof
def _samples(fn, t0=100.0, secs=2.0, hz=100.0):
    T = t0 + np.arange(0.0, secs, 1.0 / hz)
    Q = np.array([fn(t - t0) * np.ones(6) for t in T])
    return T, Q


TOL = math.radians(R.STILL_TOL_DEG)


def test_still_arm_is_verified_with_time_to_standstill():
    T, Q = _samples(lambda t: math.radians(5.0) * min(t, 0.3))        # moving until 0.3 s after the stop, then still
    out = R.standstill_eval(T, Q, 100.0, 100.0 + 2.0, 0.5, TOL)
    assert out["standstill_verified"] is True and 0.25 <= out["time_to_standstill_s"] <= 0.32
    assert out["still_window_s"] > 1.5 and abs(out["max_excursion_deg"] - 1.5) < 0.05 and abs(out["travel_after_stop_deg"] - 1.5) < 0.05


def test_out_and_back_motion_inside_the_window_is_not_standstill():
    T, Q = _samples(lambda t: math.radians(0.5) * math.sin(2 * math.pi * t / 0.5) if t < 0.5 else 0.0)   # endpoints of the 0.5 s equal
    T2, Q2 = _samples(lambda t: math.radians(0.5) * math.sin(2 * math.pi * t / 0.5), secs=0.5)
    out = R.standstill_eval(T2, Q2, 100.0, 100.5, 0.5, TOL)
    assert out["standstill_verified"] is False and "still moving" in out["standstill_detail"]
    assert out["max_excursion_deg"] > 0.4 and out["travel_after_stop_deg"] > 1.5          # the travel is cumulative, not net


def test_slow_creep_is_not_standstill():
    T, Q = _samples(lambda t: math.radians(0.3) * t, secs=3.0)         # 0.3 deg/s: 0.15 deg over the 0.5 s window
    out = R.standstill_eval(T, Q, 100.0, 103.0, 0.5, TOL)
    assert out["standstill_verified"] is False and out["time_to_standstill_s"] is None


@pytest.mark.parametrize("name", ["few", "gap", "stale", "none", "short"])
def test_standstill_needs_samples_continuity_age_and_duration(name):
    T, Q = _samples(lambda t: 0.0, secs=2.0)
    now = 102.0
    if name == "few":
        T, Q = T[-4:], Q[-4:]
        out = R.standstill_eval(T, Q, 100.0, now, 0.03, TOL)
        assert not out["standstill_verified"] and "4 joint-state sample" in out["standstill_detail"]
        return
    if name == "gap":
        keep = (T < 101.0) | (T > 101.6)
        out = R.standstill_eval(T[keep], Q[keep], 100.0, now, 1.5, TOL)
        assert not out["standstill_verified"] and "gap" in out["standstill_detail"]
        return
    if name == "stale":
        out = R.standstill_eval(T, Q, 100.0, now + 1.0, 0.5, TOL)
        assert not out["standstill_verified"] and "old" in out["standstill_detail"]
        return
    if name == "none":
        out = R.standstill_eval(T, Q, 200.0, now, 0.5, TOL)
        assert not out["standstill_verified"] and "no joint-state sample" in out["standstill_detail"]
        return
    out = R.standstill_eval(T[:30], Q[:30], 100.0, 100.3, 0.5, TOL)
    assert not out["standstill_verified"] and "need 0.5" in out["standstill_detail"]


def _still_with(T_parts, now):
    T = np.concatenate(T_parts)
    return R.standstill_eval(T, np.zeros((len(T), 6)), 100.0, now, 0.5, TOL)


def test_an_old_gap_in_a_long_still_run_does_not_block_the_proof_round5():
    # still from the stop; a 1 s reception gap at 100.5..101.5; then a dense trailing window (100 Hz) up to 103.0
    T = _still_with([np.arange(100.01, 100.5, 0.01), np.arange(101.5, 103.0, 0.01)], 103.0)
    assert T["standstill_verified"] is True and T["still_window_s"] > 2.0


def test_a_gap_inside_the_trailing_window_is_not_standstill_round5():
    out = _still_with([np.arange(100.01, 102.6, 0.01), np.arange(102.9, 103.0, 0.01)], 103.0)       # 0.3 s gap inside the last 0.5 s
    assert out["standstill_verified"] is False and "gap" in out["standstill_detail"] and "trailing" in out["standstill_detail"]


def test_the_gap_just_before_the_trailing_window_does_not_count_round5():
    # last sample before the trailing window is 0.4 s earlier than the first inside it: not a gap inside the window
    out = _still_with([np.arange(100.01, 102.1, 0.01), np.arange(102.5, 103.0, 0.01)], 103.0)
    assert out["standstill_verified"] is True, out["standstill_detail"]


def test_a_trailing_window_covered_only_near_its_end_is_not_standstill_round5():
    # dense until 102.0, silence, then 10 samples in the last 0.1 s: the first 0.4 s of the trailing window have no sample at all
    out = _still_with([np.arange(100.01, 102.0, 0.01), np.arange(102.9, 103.0, 0.01)], 103.0)
    assert out["standstill_verified"] is False and "gap" in out["standstill_detail"] and "trailing" in out["standstill_detail"]


def test_too_few_samples_in_the_trailing_window_is_not_standstill_round5():
    T = _still_with([np.arange(100.01, 102.0, 0.01), np.array([102.2, 102.4, 102.6, 102.8])], 102.85)   # 4 samples, gaps <= 0.25 s
    assert T["standstill_verified"] is False and "only" in T["standstill_detail"] and "trailing" in T["standstill_detail"]


def test_a_still_run_shorter_than_the_window_is_not_standstill_round5():
    out = R.standstill_eval(*(lambda T: (T, np.zeros((len(T), 6))))(np.arange(100.01, 100.4, 0.01)), 100.0, 100.4, 0.5, TOL)
    assert out["standstill_verified"] is False and "need 0.5" in out["standstill_detail"]


def test_an_arm_that_moves_again_inside_the_window_is_not_standstill_round5():
    T = np.arange(100.01, 103.0, 0.01)
    Q = np.zeros((len(T), 6))
    Q[T > 102.7, 2] = np.radians(1.0)                       # a 1 deg step 0.3 s before the end: the still run is only 0.3 s
    out = R.standstill_eval(T, Q, 100.0, 103.0, 0.5, TOL)
    assert out["standstill_verified"] is False and "still moving" in out["standstill_detail"]


def test_excursion_and_travel_are_measured_from_the_last_sample_before_the_stop():
    T = np.array([99.9, 100.1, 100.2, 100.3, 100.4, 100.5])
    j1 = np.radians([0.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    Q = np.zeros((6, 6))
    Q[:, 0] = j1
    out = R.standstill_eval(T, Q, 100.0, 100.5, 0.2, TOL, min_samples=3)
    assert abs(out["max_excursion_deg"] - 2.0) < 1e-9 and abs(out["travel_after_stop_deg"] - 3.0) < 1e-9     # 0 -> 2 -> 1
    assert out["standstill_verified"] is True and abs(out["time_to_standstill_s"] - 0.2) < 1e-9


def _stand_runner(q_fn, hw=None, real=False):
    """Runner with the real verification code; joint states (and optionally hardware states) fed from spin()."""
    r = _ready(_hwrunner(REAL_COMPS, mock=False)) if real else _SampleRunner(mock=True)
    t0 = time.monotonic()
    r.feed_every = 0.01

    def spin(dt=0.02):
        time.sleep(0.003)
        now = time.monotonic()
        if now - r._last_feed >= 0.01:
            r._last_feed = now
            r._on_state(types.SimpleNamespace(name=list(r.names), position=list(q_fn(now - t0) * np.ones(6))))
        if r.hw_feed:
            r.hw_feed(r, now)
    r.spin = spin
    return r, t0


def test_runner_verifies_a_still_arm_and_reports_the_time_to_standstill():
    r, t0 = _stand_runner(lambda t: math.radians(5.0) * min(t, 0.3))
    out = r.verify_standstill("replay", t0, timeout_s=2.0, window_s=0.3)
    assert out["standstill_verified"] is True and 0.25 <= out["time_to_standstill_s"] <= 0.5
    assert out["max_excursion_deg"] > 1.0 and out["still_window_s"] >= 0.3


def test_runner_out_and_back_is_not_standstill(monkeypatch):
    r, t0 = _stand_runner(lambda t: math.radians(0.4) * math.sin(2 * math.pi * t / 0.3))
    out = r.verify_standstill("replay", t0, timeout_s=0.8, window_s=0.3)
    assert out["standstill_verified"] is False and "still moving" in out["standstill_detail"]


def test_runner_slow_creep_is_not_standstill():
    r, t0 = _stand_runner(lambda t: math.radians(0.3) * t)
    out = r.verify_standstill("replay", t0, timeout_s=1.2, window_s=0.5)
    assert out["standstill_verified"] is False


def test_frozen_robot_feedback_behind_fresh_joint_stamps_is_not_standstill():
    r, t0 = _stand_runner(lambda t: 0.0, real=True)
    _feed_hw(r, [7] * 200)                                             # healthy flags, status_sequence stands still
    out = r.verify_standstill("replay", t0, timeout_s=0.9, window_s=0.3)
    assert out["standstill_verified"] is False and "did not advance" in out["standstill_detail"]
    assert "not standstill" in out["standstill_detail"]


def test_advancing_robot_feedback_with_still_joints_is_verified():
    r, t0 = _stand_runner(lambda t: 0.0, real=True)
    _feed_hw(r, list(range(10, 400)))
    out = r.verify_standstill("replay", t0, timeout_s=2.0, window_s=0.3)
    assert out["standstill_verified"] is True


@pytest.mark.parametrize("over,needle", [(dict(latched=True, latch_reason="x"), "latched"), (dict(status_fresh=False), "status_fresh"),
                                         (dict(connected=False), "connected"), (dict(activated=False), "activated")])
def test_unhealthy_hardware_state_in_the_window_is_not_standstill(over, needle):
    r, t0 = _stand_runner(lambda t: 0.0, real=True)
    _feed_hw(r, list(range(10, 400)), **over)
    out = r.verify_standstill("replay", t0, timeout_s=0.8, window_s=0.3)
    assert out["standstill_verified"] is False and needle in out["standstill_detail"]


def test_missing_hardware_messages_are_not_standstill():
    r, t0 = _stand_runner(lambda t: 0.0, real=True)
    out = r.verify_standstill("replay", t0, timeout_s=0.6, window_s=0.3)
    assert out["standstill_verified"] is False and "need at least 2" in out["standstill_detail"]


def test_hw_owner_feedback_window_rules():
    ok = [(1.0, _hw(1)), (1.1, _hw(2)), (1.2, _hw(3))]
    assert HW.feedback_window_failures(ok, 1.3, 0.3) == []
    assert any("need at least 2" in f for f in HW.feedback_window_failures(ok[:1], 1.1, 0.3))
    assert any("did not advance" in f for f in HW.feedback_window_failures([(1.0, _hw(4)), (1.1, _hw(4))], 1.2, 0.3))
    assert any("old" in f for f in HW.feedback_window_failures(ok, 2.0, 0.3))
    assert any("latched" in f for f in HW.feedback_window_failures([(1.0, _hw(1)), (1.1, _hw(2, latched=True, latch_reason="x"))], 1.2, 0.3))
    assert HW.feedback_trust_failures(_hw(1, move_active=True, drives_disabled_mask=3)) == []       # only the four trust flags


def test_run_goal_runs_the_real_verification_after_a_stop_and_reports_it(monkeypatch):
    monkeypatch.setattr(R, "STANDSTILL_WINDOW_S", 0.15)
    r, cls = _stub(monkeypatch, accept_at=1, hooks={3: _signal_now}, real_standstill=True)
    r.sample_hist = collections.deque(maxlen=500)
    orig = r.spin
    r.spin = lambda dt=0.02: (orig(dt), r.sample_hist.append((time.monotonic(), r.q())))
    res = _run(r)
    assert res["reason"] == "Ctrl-C / signal" and res["cancel_confirmed"] is True and res["standstill_verified"] is True
    assert 0.0 <= res["time_to_standstill_s"] < 0.5 and res["max_excursion_deg"] == 0.0 and res["still_window_s"] >= 0.15
    assert R.finish_goal(r, res, "replay") == R.EXIT_INTERRUPTED


def test_confirmed_cancel_with_unverified_standstill_is_failed_and_loud(monkeypatch, capsys):
    monkeypatch.setattr(R, "STANDSTILL_TIMEOUT_S", 0.3)
    r, cls = _stub(monkeypatch, accept_at=1, hooks={3: _signal_now}, real_standstill=True)
    r.sample_hist = collections.deque(maxlen=500)
    orig = r.spin
    r.spin = lambda dt=0.02: (orig(dt), r.sample_hist.append((time.monotonic(), np.full(6, 0.001 * r.spins))))     # keeps creeping
    res = _run(r)
    assert res["cancel_confirmed"] is True and res["standstill_verified"] is False and res["time_to_standstill_s"] is None
    code = R.finish_goal(r, res, "replay")
    out = capsys.readouterr().out
    assert code == R.EXIT_FAILED and "STANDSTILL WAS NOT VERIFIED" in out and "E-STOP" in out and "CANCEL WAS NOT CONFIRMED" not in out


@pytest.mark.parametrize("reason,exp", [("Ctrl-C / signal", R.EXIT_INTERRUPTED), ("hardware state: latched", R.EXIT_ABORTED)])
def test_confirmed_cancel_and_verified_standstill_keep_the_old_exit_codes(monkeypatch, reason, exp):
    r, cls = _stub(monkeypatch)
    res = {"status": 5, "code": 0, "text": "", "reason": reason, "worst_err_deg": 0.0, "cancel_confirmed": True,
           "sent": True, "standstill_verified": True}
    assert R.finish_goal(r, res, "replay") == exp


def test_both_failures_are_named_and_a_missing_verification_fails_closed(monkeypatch, capsys):
    r, cls = _stub(monkeypatch)
    res = {"status": None, "code": None, "text": "x", "reason": "Ctrl-C / signal", "worst_err_deg": 0.0, "cancel_confirmed": False,
           "sent": True, "standstill_verified": False, "standstill_detail": "still moving"}
    assert R.finish_goal(r, res, "replay") == R.EXIT_FAILED
    out = capsys.readouterr().out
    assert "CANCEL WAS NOT CONFIRMED" in out and "STANDSTILL WAS NOT VERIFIED (still moving)" in out
    res = dict(res, cancel_confirmed=True)
    del res["standstill_verified"]
    assert R.finish_goal(r, res, "replay") == R.EXIT_FAILED                      # sent, a stop reason, no proof of rest
    assert R.finish_goal(r, dict(res, sent=False), "replay") == R.EXIT_INTERRUPTED


def test_unknown_acceptance_runs_the_verification_and_reports_it(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=None, standstill_ok=False)
    with pytest.raises(R.Abort) as e:
        _run(r)
    assert e.value.code == R.EXIT_FAILED and "standstill NOT verified (the arm is still moving (stub))" in str(e.value)
    assert r.goal_info["standstill_verified"] is False
    r, cls = _stub(monkeypatch, accept_at=None)
    with pytest.raises(R.Abort) as e:
        _run(r)
    assert e.value.code == R.EXIT_FAILED and "standstill verified" in str(e.value)


# ---------------------------------------------------------------- D: move_active
def test_move_active_while_the_goal_runs_cancels_it(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, fb_feed=True)
    r.hw_required, r.hw_owner = True, "arm_left_hw"
    r.hw_msgs = collections.deque([(time.monotonic(), _hw(1))], maxlen=50)
    r.hooks[6] = lambda rr: rr.hw_msgs.append((time.monotonic(), _hw(2, move_active=True)))
    res = _run(r)
    assert res["reason"].startswith("hardware state:") and "move_active" in res["reason"] and r.h.cancels == 1


def test_the_pre_goal_check_still_refuses_move_active():
    assert any("move_active" in f for f in HW.hardware_state_failures(_hw(1, move_active=True)))
    assert any("move_active" in f for f in HW.hardware_state_run_failures(_hw(1, move_active=True)))
    assert HW.hardware_state_run_failures(_hw(1)) == []


def test_docstring_and_parser_document_the_phase_4_engine():
    d = R.__doc__
    assert "--max-plan-dev-deg" in d and "PLAN DEVIATION" in d and "STANDSTILL" in d and "HOOKS" in d
    assert "hooks.released" in d and "SEND_DEADLINE_S" in d
    assert R.SEND_DEADLINE_S == 0.25 and R.PLAN_LAG_WINDOW_S == 1.0 and R.PLAN_DEV_HOLD_S == 0.2
    assert R.STANDSTILL_TIMEOUT_S == 3.0 and R.STANDSTILL_WINDOW_S == 0.5


def test_a_succeeded_goal_with_the_arm_away_from_the_plan_end_is_not_a_success(monkeypatch, capsys):
    # the hijack seen on the mock stack: a one-point hold replaces the trajectory, the goal SUCCEEDS at once, the arm is elsewhere
    r, cls = _plan_runner(monkeypatch, lambda rr: np.full(6, 0.4), result_after=20)
    res = r.run_goal("replay", PTT, PPOS, PVEL)
    assert res["status"] == 4 and res["reason"] is None and "SUCCEEDED but the arm is" in res["anomaly"]
    assert R.finish_goal(r, res, "replay") == R.EXIT_FAILED and "NOT A SUCCESS" in capsys.readouterr().out
    r, cls = _plan_runner(monkeypatch, lambda rr: np.full(6, 3.0), result_after=20)                  # at the plan end: a success
    res = r.run_goal("replay", PTT, PPOS, PVEL)
    assert res["anomaly"] is None and R.finish_goal(r, res, "replay") == 0


# ---------------------------------------------------------------- phase 4 (vla_hub): lease revoked between acquire and send
def test_a_before_send_reason_sends_nothing_and_releases_once(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch)
    g.before_send = lambda run, label, u: "the guard revoked the lease"
    with pytest.raises(R.Abort) as e:
        r.run_goal("replay", TT, PP, PP, hooks=g)
    assert e.value.code == R.EXIT_REFUSED and "revoked" in str(e.value) and "goal not sent" in str(e.value)
    assert cls.sent == [] and cls.order.count("acquire") == 1
    (lab, u, got), = g.released_calls
    assert got is None and r.goal_info["sent"] is False and r.goal_info["acquired"] is True


def test_a_raising_before_send_hook_is_a_reason_too(monkeypatch):
    r, cls, g = _gate_stub(monkeypatch)
    g.before_send = lambda run, label, u: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(R.Abort) as e:
        r.run_goal("replay", TT, PP, PP, hooks=g)
    assert "boom" in str(e.value) and cls.sent == []


def test_before_send_is_only_called_after_an_acquire_and_none_means_send(monkeypatch):
    calls = []
    r, cls, g = _gate_stub(monkeypatch, accept_at=1, result_after=5)
    g.before_send = lambda run, label, u: calls.append(label)
    res = r.run_goal("replay", TT, PP, PP, hooks=g)
    assert res["status"] == 4 and calls == ["replay"] and len(cls.sent) == 1
    r, cls, g = _gate_stub(monkeypatch, accept_at=1, result_after=5)
    g.acquire = None
    g.before_send = lambda run, label, u: "stop"
    assert r.run_goal("replay", TT, PP, PP, hooks=g)["status"] == 4         # no acquire (no lease): the hook is not consulted


def test_hw_owner_query_takes_a_service_name():
    import inspect
    import hw_owner
    assert inspect.signature(hw_owner.query_hardware).parameters["service"].default == hw_owner.SERVICE
    assert R.build_parser().parse_args(["-"]).controller_manager is None


# ---------------------------------------------------------------- round 2 E1: joint sets are admitted only when all joints are fresh together
def _jr():
    r = _StubRunner(_args("-", "--arm", "arm_left", "--mock-hardware"), [f"j{i}" for i in range(6)], "/a")
    r.hist = collections.deque(maxlen=50)
    r.sample_hist = collections.deque(maxlen=50)
    return r


def _msg(names, vals):
    return types.SimpleNamespace(name=list(names), position=list(vals))


def test_partial_joint_messages_and_a_frozen_joint_give_no_fresh_sample_e1():
    r = _jr()
    names = [f"j{i}" for i in range(6)]
    r._on_state(_msg(names, [0.1] * 6))                                       # a full message: a sample, its time = the oldest receive time
    assert len(r.sample_hist) == 1 and len(r.hist) == 1
    t0 = r.sample_hist[-1][0]
    time.sleep(0.08)
    r._on_state(_msg(names[:3], [0.2] * 3))                                   # partial: joints 3..5 NOT updated by this message
    assert len(r.sample_hist) == 1                                            # spread 0.08 s > JOINT_SET_MAX_SPREAD_S: no sample
    for _ in range(5):                                                        # five joints keep publishing, j5 frozen: its cached value is not re-stamped
        time.sleep(0.02)
        r._on_state(_msg(names[:5], [0.3] * 5))
    assert len(r.sample_hist) == 1 and len(r.hist) == 1
    age = R.Runner.state_age(r)
    assert age >= 0.1                                                         # state_age() = now - the OLDEST joint: it grows
    r._on_state(_msg(names, [0.4] * 6))
    assert len(r.sample_hist) == 2 and r.sample_hist[-1][0] > t0 and R.Runner.state_age(r) < 0.05


def test_a_split_stack_within_the_spread_is_admitted_with_the_oldest_time_e1():
    r = _jr()
    names = [f"j{i}" for i in range(6)]
    r._on_state(_msg(names[:3], [0.1] * 3))
    t_first = r.rx["j0"]
    time.sleep(0.02)
    r._on_state(_msg(names[3:], [0.1] * 3))
    assert len(r.sample_hist) == 1 and r.sample_hist[-1][0] == pytest.approx(t_first)


def test_a_frozen_joint_makes_the_stale_state_cancel_fire_e1(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, fb_feed=True, hooks={3: lambda rr: setattr(rr, "stale", True)},
                   state_age=lambda self: 0.9 if getattr(self, "stale", False) else 0.01)
    res = r.run_goal("replay", TT, PP, PP)
    assert res["reason"].startswith("/joint_states stale") and res["cancel_confirmed"] is True


# ---------------------------------------------------------------- round 2 E7: the cancel answer says "already terminal" but the result is late / missing
def test_a_cancel_answered_goal_terminated_waits_up_to_10_s_for_the_result_e7(monkeypatch):
    r, cls = _stub(monkeypatch, accept_at=1, fb_feed=True, hooks={3: _signal_now}, cancel_rc=3, cancel_result_delay_s=3.6)
    t0 = time.monotonic()
    res = r.run_goal("replay", TT, PP, PP)
    assert time.monotonic() - t0 >= 3.5                                         # waited longer than the generic 3 s
    assert res["cancel_confirmed"] is True and res["terminal_status"] == 5 and res["cancel_says_terminal"] is False


def test_a_cancel_answered_goal_terminated_without_a_result_is_reported_distinctly_e7(monkeypatch, capsys):
    monkeypatch.setattr(R, "CANCEL_TERMINATED_WAIT_S", 1.5)
    r, cls = _stub(monkeypatch, accept_at=1, fb_feed=True, hooks={3: _signal_now}, cancel_rc=3, cancel_never_terminal=True)
    r.cancel_wait_s = 0.5
    orig = R.Runner.cancel
    monkeypatch.setattr(R.Runner, "cancel", lambda self, reason, wait_s=0.5: orig(self, reason, wait_s))
    res = r.run_goal("replay", TT, PP, PP)
    out = capsys.readouterr().out
    assert res["cancel_confirmed"] is False and res["cancel_says_terminal"] is True and res["status"] is None
    assert "ALREADY ENDED" in out and "NOT confirmed" in out
    code = R.finish_goal(r, res, "replay")
    assert code == R.EXIT_FAILED                                                 # stays failed: only a decoded result confirms
    assert "THE CONTROLLER SAYS THE GOAL HAD ALREADY ENDED, BUT ITS RESULT DID NOT ARRIVE" in capsys.readouterr().out


def test_a_cancel_answered_unknown_goal_keeps_the_generic_text_e7(monkeypatch, capsys):
    r, cls = _stub(monkeypatch, accept_at=1, fb_feed=True, hooks={3: _signal_now}, cancel_rc=2, cancel_never_terminal=True)
    orig = R.Runner.cancel
    monkeypatch.setattr(R.Runner, "cancel", lambda self, reason, wait_s=0.5: orig(self, reason, wait_s))
    res = r.run_goal("replay", TT, PP, PP)
    assert res["cancel_says_terminal"] is False and "ALREADY ENDED" not in capsys.readouterr().out
