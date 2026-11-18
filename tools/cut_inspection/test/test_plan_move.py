"""Findings 4 (v3) / 3: the SENT trajectory is built by construction from the planned path geometry and verified on the exact controller
quintic; the first point is the gated measured state (stub planner, no ROS services)."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rclpy")
import capture as C
import cin_checks as chk
import cin_io_stub as S

Q0 = np.zeros(6)
Q1 = np.array([0.3, 0.5, -0.4, 0.2, 0.3, 0.4])


def raw_plan(q0, q1, n=40):
    s = np.linspace(0, 1, n)[:, None]
    p = q0 + (q1 - q0) * s
    t = np.linspace(0, 20.0, n)
    z = np.zeros_like(p)
    return t, p, z + 0.01, z + 0.001


class PlanIO(S.StubIO):
    def __init__(self, plan, invalid_at=None):
        super().__init__()
        self.plan_data, self.checked, self.invalid_at = plan, None, invalid_at

    def plan(self, arm, q0, qg, scale, acc_scale=0.0763, **kw):
        t, p, v, a = self.plan_data
        return t, p, v, a, None

    def path_valid(self, arm, pos, base=None):
        self.checked = np.array(pos)
        assert np.max(np.abs(np.diff(self.checked, axis=0))) <= 0.02 + 1e-9          # <= 0.02 rad resolution
        if self.invalid_at is not None:
            return False, self.invalid_at + 1, self.invalid_at
        return True, len(pos), None


def run_for(plan, **kw):
    r = C.Run(SimpleNamespace(box_id="b", stage="before", out="/x", execute=True, home_tol=0.05, scale=0.1))
    r.io = PlanIO(plan, **kw)
    return r


def test_sent_trajectory_is_built_by_construction_and_passes_the_exact_quintic_check():
    mv = run_for(raw_plan(Q0, Q1)).plan_move("left", Q0, Q1, "v")
    t, p, v, a = mv["times"], mv["pos"], mv["vel"], mv["acc"]
    assert t[0] == 0 and np.all(np.diff(t) > 0) and np.max(np.abs(np.diff(p, axis=0))) <= chk.MAX_STEP_RAD
    assert np.allclose(p[0], Q0) and np.allclose(p[-1], Q1) and np.allclose(v[[0, -1]], 0) and np.allclose(a[[0, -1]], 0)
    assert chk.check_plan(Q0, Q1, t, p, v, a, 0.1) == [] and chk.segment_limit_problems(t, p, v, a, 0.1) == []
    P, V, A = chk.quintic_eval(t, p, v, a, chk.dense_times(t, 40))                    # peaks of the polynomial the JTC runs
    assert np.max(np.abs(V)) <= 0.1 * 0.785 and np.max(np.abs(A)) <= chk.ACC_CAP


def test_collision_check_runs_along_the_controller_quintic_at_002():
    r = run_for(raw_plan(Q0, Q1))
    mv = r.plan_move("left", Q0, Q1, "v")
    dense = chk.quintic_eval(mv["times"], mv["pos"], mv["vel"], mv["acc"], chk.dense_times(mv["times"]))[0]
    assert r.io.checked[0].tolist() == pytest.approx(dense[0].tolist()) and r.io.checked[-1].tolist() == pytest.approx(dense[-1].tolist())
    assert len(r.io.checked) < len(dense)                                           # thinned, not one call per dense sample


def test_invalid_sample_along_the_quintic_refuses():
    with pytest.raises(C.PlanError_, match="in collision"):
        run_for(raw_plan(Q0, Q1), invalid_at=17).plan_move("left", Q0, Q1, "v")


def test_astra_counterexample_two_points_zero_end_derivatives_is_refused():
    t = np.array([0.0, 0.1])
    p = np.zeros((2, 6))
    p[1, 0] = 0.007
    z = np.zeros((2, 6))
    pr = chk.check_plan(p[0], p[1], t, p, z, z, 0.1)
    assert any("quintic peak velocity" in x for x in pr) and any("quintic peak acceleration" in x for x in pr)
    assert abs(float(chk.quintic_eval(t, p, z, z, np.linspace(0, 0.1, 50))[1].max()) - 0.131) < 0.002          # Astra's numbers
    assert chk.check_plan(p[0], p[1], np.array([0.0, 20.0]), p, z, z, 0.1) == []                                # the same move, slow: fine


def test_first_sent_point_is_the_measured_state():
    r = run_for(raw_plan(Q0, Q1))
    mv = r.plan_move("left", Q0, Q1, "v")
    q_now = Q0 + 0.0015                                                              # measured 1.5 mm-rad off the planned start
    t, p, v, a, T = r.build_move("left", mv["waypoints"], Q1, q_now)
    assert t[0] == 0 and np.allclose(p[0], q_now) and chk.check_plan(q_now, Q1, t, p, v, a, 0.1) == []


def test_degenerate_or_bad_plans_refused():
    with pytest.raises(C.PlanError_, match="no extent"):
        run_for(raw_plan(Q0, Q0)).plan_move("left", Q0, Q0, "v")
    t, p, v, a = raw_plan(Q0, Q1)
    p2 = p.copy()
    p2[3, 1] = np.nan
    with pytest.raises(C.PlanError_, match="non-finite"):
        run_for((t, p2, v, a)).plan_move("left", Q0, Q1, "v")
    t2 = t.copy()
    t2[5] = t2[4]
    with pytest.raises(C.PlanError_, match="strictly"):
        run_for((t2, p, v, a)).plan_move("left", Q0, Q1, "v")
    with pytest.raises(C.PlanError_, match="does not start"):
        run_for(raw_plan(Q0 + 0.1, Q1)).plan_move("left", Q0, Q1, "v")


def test_joint6_travel_refused():
    q1 = Q1.copy()
    q1[5] = 3.3
    with pytest.raises(C.PlanError_, match="joint6"):
        run_for(raw_plan(Q0, q1)).plan_move("left", Q0, q1, "v")


def test_slower_for_longer_and_cap_scaling():
    a = chk.build_smooth_trajectory(np.array([Q0, Q1]), 0.1)[4]
    b = chk.build_smooth_trajectory(np.array([Q0, Q1]), 0.2)[4]
    assert a > b and a == pytest.approx(2 * b, rel=0.05)                              # velocity-limited: half the speed, twice the time
    tiny = chk.build_smooth_trajectory(np.array([Q0, Q0 + 0.007]), 0.1)[4]
    assert tiny >= 2.0                                                               # never an abrupt tiny move
