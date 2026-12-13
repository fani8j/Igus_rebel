"""Path-check sampling and the collision check with an injected service (no ROS)."""
import math

import numpy as np
import pytest

from vla_hub.robot import pathcheck as P


def traj(duration=10.0, travel_deg=(60.0, 0, 0, 0, 0, 20.0), n=21):
    """Smooth (smoothstep) trajectory with knots + velocities."""
    tt = np.linspace(0, duration, n)
    s = tt / duration
    prof, dprof = 3 * s**2 - 2 * s**3, (6 * s - 6 * s**2) / duration
    d = np.radians(travel_deg)
    return tt, prof[:, None] * d, dprof[:, None] * d


@pytest.mark.parametrize("step", [0.5, 1.0, 0.1])
def test_consecutive_checked_states_differ_by_at_most_the_step_in_every_joint(step):
    tt, pos, vel = traj()
    t, q = P.sample_states(tt, pos, vel, step)
    d = np.degrees(np.abs(np.diff(q, axis=0))).max(1)
    assert d.max() <= step + 1e-9 and np.allclose(q[0], pos[0]) and np.allclose(q[-1], pos[-1]) and np.all(np.diff(t) > 0)
    assert len(q) >= 60 / step * 0.9                                           # dense enough: ~travel/step states


def test_a_fast_segment_is_refined_not_skipped():
    tt, pos, vel = traj(duration=1.0, travel_deg=(80, 0, 0, 0, 0, 0), n=3)
    t, q = P.sample_states(tt, pos, vel, 0.5)
    assert np.degrees(np.abs(np.diff(q, axis=0))).max() <= 0.5 + 1e-9


def test_a_standing_trajectory_gives_two_states_and_an_absurd_one_is_refused():
    tt = np.array([0.0, 2.0])
    pos = np.zeros((2, 6))
    t, q = P.sample_states(tt, pos, np.zeros((2, 6)), 0.5)
    assert len(q) <= 3
    with pytest.raises(P.PathCheckError, match="too long"):
        P.sample_states(np.array([0.0, 4e4]), pos, np.ones((2, 6)) * 5.0, 0.05)


class FakeFut:
    def __init__(self, v, exc=None, delay=0):
        self.v, self.exc, self.delay = v, exc, delay

    def done(self):
        self.delay -= 1
        return self.delay <= 0

    def exception(self):
        return self.exc


class FakeService:
    """valid unless the arm's joint1 (the first override) lies in a scripted collision range; records every request."""

    def __init__(self, names, bad=None, now_bad=False, fail_at=None, never=False):
        self.names, self.bad, self.now_bad, self.fail_at, self.never = names, bad, now_bad, fail_at, never
        self.calls = []

    def begin(self, names, positions, group):
        self.calls.append((list(names), list(positions), group))
        if self.never:
            return FakeFut(None, delay=10**9)
        i = len(self.calls)
        if self.fail_at is not None and i == self.fail_at:
            return FakeFut(None, exc=RuntimeError("service died"), delay=1 + i % 3)
        q1 = positions[names.index("arm_left_joint1")]
        bad = (i == 1 and self.now_bad) or (self.bad is not None and self.bad[0] <= math.degrees(q1) <= self.bad[1] and i > 1)
        return FakeFut(not bad, delay=1 + i % 3)                                # out-of-order completion

    @staticmethod
    def result(f):
        return f.v, ([("arm_left_link5", "carton")] if not f.v else [])


ARM = [f"arm_left_joint{i}" for i in range(1, 7)]
NAMES = ARM + [f"arm_right_joint{i}" for i in range(1, 7)] + ["gripper"]
BASE = [0.0] * len(NAMES)


def check(svc, states=None, **kw):
    tt, pos, vel = traj()
    t, q = P.sample_states(tt, pos, vel, 0.5)
    return P.check_states(svc.begin, svc.result, NAMES, BASE, ARM, q if states is None else states, t, "arm_left", 30.0, lambda dt: None, **kw), q


def test_every_state_is_checked_with_all_joints_and_the_group():
    svc = FakeService(NAMES)
    r, q = check(svc)
    assert r["invalid"] is None and r["checked"] == len(q) == len(svc.calls)
    names, pos, group = svc.calls[10]
    assert names == NAMES and len(pos) == len(NAMES) and group == "arm_left"
    assert pos[6:] == BASE[6:]                                                  # the other arm and the rest keep their live values
    np.testing.assert_allclose(pos[:6], q[10])                                   # the six replayed joints are overridden


def test_the_first_invalid_state_is_reported_with_time_joints_and_contacts():
    svc = FakeService(NAMES, bad=(20.0, 25.0))
    r, q = check(svc)
    bad = r["invalid"]
    assert bad is not None and bad["contacts"] == [("arm_left_link5", "carton")]
    first = int(np.argmax(np.degrees(q[:, 0]) >= 20.0))
    assert bad["index"] == first and 20.0 <= bad["q_deg"][0] <= 20.6 and bad["t"] > 0
    assert r["checked"] <= len(q)


def test_service_error_and_timeout_are_refusals():
    with pytest.raises(P.PathCheckError, match="service failed"):
        check(FakeService(NAMES, fail_at=7))
    svc = FakeService(NAMES, never=True)
    tt, pos, vel = traj()
    t, q = P.sample_states(tt, pos, vel, 0.5)
    clock = iter(np.arange(0, 1000, 0.5))
    with pytest.raises(P.PathCheckError, match="did not finish within"):
        P.check_states(svc.begin, svc.result, NAMES, BASE, ARM, q, t, "arm_left", 5.0, lambda dt: None, now=lambda: next(clock))
    with pytest.raises(P.PathCheckError, match="do not contain"):
        P.check_states(svc.begin, svc.result, ["a"], [0.0], ARM, q, t, "g", 5.0, lambda dt: None)


class FakeSource:
    def __init__(self, pos=None, err=None):
        self.err = err
        self.p = pos or dict(zip(NAMES, BASE))

    def snapshot(self, needed, wait_s=2.0):
        if self.err:
            raise P.PathCheckError(self.err)
        names = sorted(self.p)
        return names, [self.p[n] for n in names]


class FakeClient:
    service = "/check_state_validity"

    def __init__(self, svc, available=True):
        self.svc, self.available = svc, available
        self.begin, self.result = svc.begin, svc.result

    def wait(self, timeout=5.0):
        return self.available


def run_check(svc, **kw):
    tt, pos, vel = traj()
    return P.run_path_check("replay", tt, pos, vel, step_deg=0.5, group="arm_left", arm_names=ARM, source=kw.pop("source", FakeSource()),
                            client=kw.pop("client", FakeClient(svc)), spin=lambda dt: None, **kw)


def test_run_path_check_ok_checks_the_current_state_first():
    svc = FakeService(sorted(NAMES))
    r = run_check(svc)
    assert r["ok"] and r["checked_states"] > 100 and "valid" in r["detail"]
    names, pos, group = svc.calls[0]
    assert names == sorted(NAMES) and group == "arm_left"                       # call 1 = the current state (all joints, both arms)


def test_a_current_state_in_collision_is_refused_before_the_path():
    with pytest.raises(P.PathCheckError, match="in collision NOW"):
        run_check(FakeService(sorted(NAMES), now_bad=True))


def test_an_invalid_waypoint_names_time_joints_and_the_contact_pair():
    with pytest.raises(P.PathCheckError) as e:
        run_check(FakeService(sorted(NAMES), bad=(30.0, 31.0)))
    m = str(e.value)
    assert "collision at t=" in m and "arm_left_link5 <-> carton" in m and "joints [deg]" in m and "state " in m


def test_missing_service_stale_joint_states_are_refusals():
    with pytest.raises(P.PathCheckError, match="not available"):
        run_check(FakeService(NAMES), client=FakeClient(FakeService(NAMES), available=False))
    with pytest.raises(P.PathCheckError, match="no fresh joint state"):
        run_check(FakeService(NAMES), source=FakeSource(err="no fresh joint state (<= 0.3 s) for all joints"))


def test_a_lost_response_is_re_sent_and_a_dead_service_is_refused():
    """The first response of a fresh DDS client can be lost (seen on the mock stack): the idempotent request is re-sent."""
    svc = FakeService(NAMES)
    orig = svc.begin
    calls = {"n": 0}

    def lossy(names, positions, group):
        calls["n"] += 1
        f = orig(names, positions, group)
        if calls["n"] == 1:
            f.delay = 10**9                                          # the first request never gets an answer
        return f
    t = {"v": 0.0}

    def clock():
        t["v"] += 0.01
        return t["v"]
    tt, pos, vel = traj()
    ts, q = P.sample_states(tt, pos, vel, 0.5)
    r = P.check_states(lossy, svc.result, NAMES, BASE, ARM, q, ts, "arm_left", 600.0, lambda dt: None, now=clock)
    assert r["invalid"] is None and r["checked"] == len(q) and calls["n"] == len(q) + 1
    dead = FakeService(NAMES, never=True)
    with pytest.raises(P.PathCheckError, match="did not answer state 1 after 4 requests"):
        P.check_states(dead.begin, dead.result, NAMES, BASE, ARM, q[:3], ts[:3], "arm_left", 600.0, lambda dt: None, now=clock)


# ------------------------------------------------------------------ D4 / D8
@pytest.mark.parametrize("seed", range(12))
def test_the_sampling_bound_is_real_on_random_fast_trajectories(seed):
    """D4 property test: any trajectory (fast, jerky) -> consecutive kept samples differ by <= step in EVERY joint, or a refusal."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 12))
    tt = np.cumsum(rng.uniform(0.05, 1.0, n))
    tt -= tt[0]
    pos = rng.uniform(-2.5, 2.5, (n, 6))
    vel = rng.uniform(-3.0, 3.0, (n, 6))                                           # up to 3 rad/s: faster than the old 1.5*vmax guess
    step = float(rng.choice([0.25, 0.5, 1.0]))
    ts, q = P.sample_states(tt, pos, vel, step)
    assert np.degrees(np.abs(np.diff(q, axis=0))).max() <= step + 1e-9
    assert np.allclose(q[0], pos[0]) and np.allclose(q[-1], pos[-1]) and np.all(np.diff(ts) > 0)


def test_a_trajectory_too_fine_to_sample_is_refused_not_unbounded():
    with pytest.raises(P.PathCheckError, match="too long / fast"):
        P.sample_states(np.array([0.0, 1e-4]), np.array([[0.0] * 6, [6.0] * 6]), np.zeros((2, 6)), 0.0001)


class OneArmSource(P.StateSource):
    """Production snapshot logic with only the replayed arm's joints seen (no ROS node needed)."""

    def __init__(self, seen, age=0.0):
        self.pos = {n: 0.0 for n in seen}
        now = time.monotonic()
        self.rx = {n: now - age for n in seen}
        self.spin = lambda dt: None


import time  # noqa: E402


def test_the_other_arms_joints_are_required_and_named_in_the_refusal(monkeypatch):
    svc = FakeService(sorted(NAMES))
    arm_l = [f"arm_left_joint{i}" for i in range(1, 7)]
    arm_r = [f"arm_right_joint{i}" for i in range(1, 7)]
    monkeypatch.setattr(P, "SERVICE_WAIT_S", 0.1)
    src = OneArmSource(arm_l)                                                      # the right arm's joints were never seen
    tt, pos, vel = traj()
    with pytest.raises(P.PathCheckError) as e:
        P.run_path_check("replay", tt, pos, vel, step_deg=0.5, group="arm_left", arm_names=ARM, source=src, client=FakeClient(svc),
                         spin=lambda dt: None, needed=arm_l + arm_r)
    assert all(n in str(e.value) for n in arm_r) and "missing" in str(e.value) and svc.calls == []
    stale = OneArmSource(arm_l + arm_r, age=1.0)                                   # seen but stale
    with pytest.raises(P.PathCheckError, match="stale"):
        P.run_path_check("replay", tt, pos, vel, step_deg=0.5, group="arm_left", arm_names=ARM, source=stale, client=FakeClient(svc),
                         spin=lambda dt: None, needed=arm_l + arm_r)


def test_the_check_records_the_joints_sent_and_the_other_arms_pose():
    names = sorted(NAMES)
    svc = FakeService(names)
    src = FakeSource({n: (0.5 if n.startswith("arm_right_joint") else 0.0) for n in names})
    arm_r = [f"arm_right_joint{i}" for i in range(1, 7)]
    r = run_check_needed(svc, src, ARM + arm_r)
    assert r["joints_sent"] == len(names) and r["other_arm_deg"]["arm_right_joint1"] == pytest.approx(28.65, abs=0.01)


def run_check_needed(svc, src, needed, canary=None):
    tt, pos, vel = traj()
    return P.run_path_check("replay", tt, pos, vel, step_deg=0.5, group="arm_left", arm_names=ARM, source=src, client=FakeClient(svc),
                            spin=lambda dt: None, needed=needed, canary=canary)


class CanarySvc(FakeService):
    """A scene that sees the canary (arm_left_joint1 == 3.0 rad) as a collision unless `blind`."""

    def __init__(self, names, blind=False):
        super().__init__(names)
        self.blind = blind

    def begin(self, names, positions, group):
        f = super().begin(names, positions, group)
        if not self.blind and abs(positions[names.index("arm_left_joint1")] - 3.0) < 1e-6:
            f.v = False
        return f


def test_a_blind_collision_service_is_refused_by_the_canary_and_a_seeing_one_passes():
    names = sorted(NAMES)
    src = FakeSource(dict(zip(names, BASE + [0.0] * (len(names) - len(BASE)))))
    canary = [3.0, 0, 0, 0, 0, 0]
    ok = run_check_needed(CanarySvc(names), src, ARM, canary)
    assert ok["ok"] and "canary reported invalid" in ok["detail"]
    blind = CanarySvc(names, blind=True)
    with pytest.raises(P.PathCheckError, match="does not see collisions.*planning scene"):
        run_check_needed(blind, src, ARM, canary)
    assert len(blind.calls) == 1                                                  # the canary is the FIRST query: nothing else was trusted


def test_an_excursion_between_two_grid_points_is_sampled_f9():
    """The reviewer's counter-example: knots 0, 0.001, 0.002, 0.005 s, positions 0, X, 0, 0, zero knot velocities (the old 5 ms grid
    hit only t=0 and t=0.005 and missed the whole excursion)."""
    tt = np.array([0.0, 0.001, 0.002, 0.005])
    X = 0.3
    pos = np.zeros((4, 6))
    pos[1, 0] = X
    ts, q = P.sample_states(tt, pos, np.zeros((4, 6)), 0.5)
    assert any(abs(t - 0.001) < 1e-12 for t in ts)                                      # every knot is a sample
    assert q[:, 0].max() >= X - 1e-9                                                    # the excursion is sampled
    assert np.degrees(np.abs(np.diff(q, axis=0))).max() <= 0.5 + 1e-9


def test_the_extremum_of_a_cubic_between_knots_is_sampled_f9():
    """Zero position difference but velocities that make the cubic overshoot between the knots: the analytic extremum is a sample."""
    tt = np.array([0.0, 1.0])
    pos = np.zeros((2, 6))
    vel = np.zeros((2, 6))
    vel[0, 2], vel[1, 2] = 2.0, -2.0                                                    # goes up and comes back: q(t) overshoots by ~0.5 rad
    ts, q = P.sample_states(tt, pos, vel, 1.0)
    true_max = float(R_hermite_max(tt, pos, vel))
    assert q[:, 2].max() >= true_max - math.radians(0.05)


def R_hermite_max(tt, pos, vel):
    import replay_episode as R
    T = np.linspace(0, tt[-1], 20001)
    return R.hermite_eval(tt, pos, vel, T)[:, 2].max()
