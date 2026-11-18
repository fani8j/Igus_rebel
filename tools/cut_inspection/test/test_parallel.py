"""--parallel: both arms move at the same time.  Argument refusals, time alignment, the COMBINED collision check and the step flow
(stub IO, no ROS services)."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import cin_checks as chk

pytest.importorskip("rclpy")
import capture as C
import cin_io_stub as S

QL = np.array([0.3, 0.5, -0.4, 0.2, 0.3, 0.4])
QR = np.array([-0.6, 0.9, 0.5, -0.3, 0.2, -0.5])        # a longer move than QL -> different alone-durations


# ------------------------------------------------------------------------------------------------ argument refusals
@pytest.mark.parametrize("views,ok", [
    ("left_face,right_face", True), ("right_face,left_face", True), ("left_top_seam_1,right_face", True),
    ("left_face", False), ("left_face,left_top_seam_1", False), ("left_face,right_face,right_top_seam_1", False),
    ("right_face,right_top_seam_1", False), ("", False), ("all", False)])
def test_validate_parallel_args_views(views, ok):
    bad = chk.validate_parallel_args(["left", "right"], views)
    assert (bad == []) is ok, bad


@pytest.mark.parametrize("arms", [["left"], ["right"], []])
def test_validate_parallel_args_needs_both_arms(arms):
    bad = chk.validate_parallel_args(arms, "left_face,right_face")
    assert bad and "both arms" in bad[0]


def test_parser_parallel_default_off_and_main_refuses_before_ros(monkeypatch):
    ap = C.build_parser()
    assert ap.parse_args(["--stage", "before", "--box-id", "b"]).parallel is False
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    for extra, needle in ((["--arms", "left", "--views", "left_face"], "both arms"),
                          (["--views", "left_face"], "exactly one left_"),
                          (["--views", "all"], "explicit --views")):
        args = ap.parse_args(["--stage", "before", "--box-id", "b", "--parallel"] + extra)
        with pytest.raises(SystemExit) as e:
            C._main(args)
        assert "REFUSED" in str(e.value) and needle in str(e.value)


# ------------------------------------------------------------------------------------------------ time alignment
def traj(q1, T=20.0, n=41):
    t = np.linspace(0, T, n)
    s = t / T
    p = np.outer(10 * s**3 - 15 * s**4 + 6 * s**5, q1)
    v = np.outer((30 * s**2 - 60 * s**3 + 30 * s**4) / T, q1)
    a = np.outer((60 * s - 180 * s**2 + 120 * s**3) / T**2, q1)
    return t, p, v, a


def test_stretch_is_slower_only_same_path_and_exact_scaling():
    t, p, v, a = traj(QL, 20.0)
    t2, p2, v2, a2 = chk.stretch_trajectory(t, p, v, a, 50.0)
    assert t2[-1] == 50.0 and np.allclose(p2, p)
    f = 2.5
    assert np.allclose(v2, v / f) and np.allclose(a2, a / f**2)
    P, V, A = chk.quintic_eval(t, p, v, a, np.array([7.0]))
    P2, V2, A2 = chk.quintic_eval(t2, p2, v2, a2, np.array([7.0 * f]))
    assert np.allclose(P, P2) and np.allclose(V / f, V2) and np.allclose(A / f**2, A2)
    with pytest.raises(ValueError):
        chk.stretch_trajectory(t, p, v, a, 10.0)                # shorter = faster: refused


def test_align_gives_both_the_longer_duration_and_never_exceeds_the_caps():
    a1, a2 = traj(QL, 20.0), traj(QR, 35.0)
    al, dur = chk.align_trajectories({"left": a1, "right": a2})
    assert dur == 35.0 and al["left"][0][-1] == 35.0 and al["right"][0][-1] == 35.0
    assert np.max(np.abs(al["left"][2])) < np.max(np.abs(a1[2])) and np.allclose(al["right"][2], a2[2])
    assert np.max(np.abs(al["left"][3])) < np.max(np.abs(a1[3]))


def test_combined_samples_density_start_end_and_same_instants():
    al, dur = chk.align_trajectories({"left": traj(QL, 20.0), "right": traj(QR, 35.0)})
    ts, q = chk.combined_samples(al)
    assert ts[0] == 0.0 and ts[-1] == pytest.approx(dur) and np.all(np.diff(ts) > 0)
    for arm in ("left", "right"):
        assert q[arm].shape == (len(ts), 6)
        assert np.allclose(q[arm][0], 0) and np.allclose(q[arm][-1], {"left": QL, "right": QR}[arm])
        assert np.max(np.abs(np.diff(q[arm], axis=0))) <= chk.DENSIFY_STEP_RAD + 1e-9            # per-arm density of the single-arm check
        P = chk.quintic_eval(*al[arm], ts)[0]
        assert np.allclose(P, q[arm])                                                            # both arms at the SAME instants
    # at least as dense as the single-arm check of the longer move (1.1 rad -> >= 55 samples)
    assert len(ts) >= int(np.ceil(np.max(np.abs(QR)) / chk.DENSIFY_STEP_RAD))


# ------------------------------------------------------------------------------------------------ the step with a stub IO
class ParIO(S.StubIO):
    def __init__(self):
        super().__init__()
        self.pair_calls, self.pair_invalid_at = [], None
        self.exec_log, self.fail_arm, self.lock = {}, None, threading.Lock()
        self.stop_hw_owners = []

    def plan(self, arm, q0, qg, scale, acc_scale=0.0763, **kw):
        s = np.linspace(0, 1, 40)[:, None]
        p = q0 + (qg - q0) * s
        z = np.zeros_like(p)
        return np.linspace(0, 20.0, 40), p, z + 0.01, z + 0.001, None

    def pair_path_valid(self, ql, qr, base=None):
        self.pair_calls.append((np.array(ql), np.array(qr)))
        if self.pair_invalid_at is not None:
            i = min(self.pair_invalid_at, len(ql) - 1)
            return False, i + 1, i, [("arm_left_link5", "arm_right_link4")]
        return True, len(ql), None, []

    def q_arm(self, arm):
        return self.q[arm].copy()

    def execute(self, arm, jt, times, pos, guard, pre_send=None, multi=False, abort_hook=None, **kw):
        sent = pre_send()
        with self.lock:
            self.exec_log[arm] = {"t_sent": time.monotonic(), "multi": multi, "T": float(times[-1]), "sent": sent}
        if self.fail_arm == arm:
            err = RuntimeError("goal rejected")
            if abort_hook:
                abort_hook(f"{arm}: goal rejected")
            raise err
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3.0:
            self.coord = (0, time.monotonic(), False)
            why = guard(time.monotonic() - t0, np.asarray(pos)[0])
            if why:
                return {"sent": True, "reason": why, "stop_confirmed": True, "terminal_status": 5, "cancel_codes": [0]}
            if all(k in self.exec_log and self.exec_log[k].get("done_ok") for k in ("left", "right")):
                break
            time.sleep(0.02)
            if time.monotonic() - t0 > 0.15:
                self.q[arm] = np.asarray(pos)[-1].copy()               # the arm "arrives"
                self.exec_log[arm]["done_ok"] = True
                return {"sent": True, "error_code": 0, "stop_confirmed": None, "reason": None}
        return {"sent": True, "error_code": 0, "stop_confirmed": None, "reason": None}


def make_run(**kw):
    args = SimpleNamespace(box_id="b", stage="before", out="/tmp/x_par", execute=True, home_tol=0.05, scale=0.1,
                           allow_coordinator_stopped=False, parallel=True)
    r = C.Run(args)
    r.io = ParIO()
    r.kind, r.hw_required = "mock", False
    r.owners = {"left": ["arm_left_hw"], "right": ["arm_right_hw"]}
    for k, v in kw.items():
        setattr(r.io, k, v)
    return r


def test_step_both_arms_sent_together_one_prompt_and_combined_check_both_times():
    r = make_run()
    r.io.answers = [""]
    assert r.run_parallel_step("left_face+right_face", {"left": QL, "right": QR}, True, require_home=True) is True
    assert len(r.io.prompts) == 1 and "[both:left_face+right_face]" in r.io.prompts[0]
    log = r.io.exec_log
    assert log["left"]["multi"] and log["right"]["multi"]
    assert log["left"]["T"] == pytest.approx(log["right"]["T"])               # time-aligned: the same duration
    assert abs(log["left"]["t_sent"] - log["right"]["t_sent"]) < 0.5              # sent together (barrier)
    assert len(r.io.pair_calls) == 2                                           # planned + again after the gates (rebuilt trajectories)
    for ql, qr in r.io.pair_calls:
        assert len(ql) == len(qr) > 40 and np.allclose(ql[0], 0) and np.allclose(qr[0], 0)
        assert np.allclose(ql[-1], QL) and np.allclose(qr[-1], QR)            # end state (both at the views) is checked
    assert r.moved_arms == {"left", "right"}


def test_invalid_combined_sample_refuses_the_whole_step_nothing_sent_nothing_prompted():
    r = make_run(pair_invalid_at=30)
    with pytest.raises(SystemExit) as e:
        r.run_parallel_step("v", {"left": QL, "right": QR}, True, require_home=True)
    assert "REFUSED" in str(e.value) and "combined sample 30" in str(e.value) and "nothing moved" in str(e.value)
    assert r.io.exec_log == {} and r.io.prompts == [] and r.moved_arms == set()


def test_invalid_end_state_refuses():
    r = make_run(pair_invalid_at=10 ** 6)                                      # clamps to the LAST sample = both at the views
    with pytest.raises(SystemExit):
        r.run_parallel_step("v", {"left": QL, "right": QR}, False, require_home=True)
    assert r.io.exec_log == {}


def test_skip_skips_both_arms():
    r = make_run()
    r.io.answers = ["s"]
    assert r.run_parallel_step("v", {"left": QL, "right": QR}, True, require_home=True) is False
    assert r.io.exec_log == {} and r.moved_arms == set()


def test_first_step_refuses_when_an_arm_is_not_home_and_one_arm_at_goal_is_refused():
    r = make_run()
    r.io.q["right"] = np.full(6, 0.2)
    with pytest.raises(SystemExit) as e:
        r.run_parallel_step("v", {"left": QL, "right": QR}, False, require_home=True)
    assert "right arm is not at home" in str(e.value)
    r = make_run()
    with pytest.raises(SystemExit) as e:
        r.run_parallel_step("v", {"left": np.zeros(6), "right": QR}, False, require_home=True)
    assert "only one arm" in str(e.value) and r.io.exec_log == {}


def test_both_already_at_goal_is_a_clean_noop():
    r = make_run()
    assert r.run_parallel_step("home", {"left": np.zeros(6), "right": np.zeros(6)}, False, require_home=False) is True
    assert r.io.exec_log == {}


def test_failure_of_one_arm_cancels_the_other_and_raises():
    r = make_run(fail_arm="left")
    r.io.answers = [""]
    with pytest.raises(RuntimeError) as e:
        r.run_parallel_step("v", {"left": QL, "right": QR}, True, require_home=True)
    assert "goal rejected" in str(e.value)                                     # the PRIMARY failure, not the other arm's cancel
    assert set(r.io.exec_log) == {"left", "right"}                             # both were sent (barrier passed), then the abort stopped the right one


def test_gate_refusal_before_the_send_sends_nothing():
    r = make_run()
    r.io.answers = [""]
    r.io.hw_pre_by_owner = {"arm_right_hw": ["frozen"]}
    r.hw_required = True
    with pytest.raises(SystemExit) as e:
        r.run_parallel_step("v", {"left": QL, "right": QR}, True, require_home=True)
    assert "robot feedback not healthy" in str(e.value) and r.io.exec_log == {}


def test_view_arm_mismatch_message():
    assert chk.validate_parallel_views(["left_face", "left_top_seam_1"])
