import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pivot_assist_core as core  # noqa: E402

SESSION = Path(os.environ.get("PIVOT_SESSION", "/home/farhan/dual_arm_calibration/tcp_right_20261209"))
R_VEC = np.array([-0.0458, -0.0903, 0.1021])
A = core.KNIFE_AXIS_TOOL0


def rand_R(seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=3)
    return core.rot_axis_angle(v, rng.uniform(0.2, 2.5))


def test_tip_frame_is_ry_minus30_and_axis_matches_urdf():
    assert np.allclose(core.R_TIP_IN_TOOL0 @ [0, 0, 1], A)
    assert np.allclose(core.R_TIP_IN_TOOL0[:, 1], [0, 1, 0])
    assert np.allclose(core.R_TIP_IN_TOOL0[:, 0], [math.cos(math.radians(30)), 0, 0.5])


def test_quat_roundtrip():
    for s in range(20):
        R = rand_R(s)
        assert np.allclose(core.quat_to_rot(*core.rot_to_quat(R)), R, atol=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_rotation_about_hover_keeps_pivot_fixed(seed):
    R0, R1 = rand_R(seed), rand_R(seed + 100)
    H = np.array([0.5, -0.1, 0.2])
    wps = core.rotation_about_point_waypoints(R0, R1, H, R_VEC, 2.0)
    assert len(wps) >= 2
    for T in wps:
        assert np.allclose(core.pivot_point(T, R_VEC), H, atol=1e-12)
    assert np.allclose(wps[-1][:3, :3], R1)
    # step size is respected
    prev = R0
    for T in wps:
        assert core.angle_between_deg(prev, T[:3, :3]) <= 2.0 + 1e-6
        prev = T[:3, :3]


def test_knife_vertical_axis_and_roll():
    for seed in range(10):
        R0 = rand_R(seed)
        Rkv = core.knife_vertical_rotation(R0)
        assert np.allclose(core.knife_axis_world(Rkv), [0, 0, -1], atol=1e-9)
        assert np.allclose(Rkv @ Rkv.T, np.eye(3), atol=1e-9) and np.linalg.det(Rkv) > 0
        # minimal rotation: the world-frame swing has no twist about the knife axis, so the angle between
        # R0 and Rkv equals the tilt of the original knife axis from vertical
        tilt = math.degrees(math.acos(max(-1, min(1, -core.knife_axis_world(R0)[2]))))
        assert core.angle_between_deg(R0, Rkv) == pytest.approx(tilt, abs=1e-6)
        # roll kept: tip-frame y projected... the rotation relative to R0 is a pure swing about a horizontal axis
        D = Rkv @ R0.T
        ax, _ = core.rot_log(D)
        assert abs(ax[2]) < 1e-9 or tilt < 1e-6


def test_knife_vertical_identity_when_already_vertical():
    R = core.rot_axis_angle([0, 1, 0], 0.4)
    Rv = core.knife_vertical_rotation(R)
    Rv2 = core.knife_vertical_rotation(Rv)
    assert np.allclose(Rv, Rv2)
    up = core.knife_vertical_rotation(core.rot_axis_angle([1, 0, 0], math.pi) @ Rv)
    assert np.allclose(core.knife_axis_world(up), [0, 0, -1], atol=1e-9)


def test_plan_targets_realise_plan_relative_to_vertical_with_real_axis():
    tp = core.load_tcp_pivot()
    R0 = rand_R(3)
    Rkv = core.knife_vertical_rotation(R0)
    for item in tp.POSE_PLAN:
        R = core.plan_target_rotation(Rkv, item)
        # relative rotation expressed in the TIP frame equals the plan rotation
        rel_tip = core.R_TIP_IN_TOOL0.T @ (Rkv.T @ R) @ core.R_TIP_IN_TOOL0
        assert np.allclose(rel_tip, tp.plan_rotation(item, np.array([0, 0, 1.0])), atol=1e-9)
        # tilt of the knife axis from vertical
        tilt = math.degrees(math.acos(max(-1, min(1, -core.knife_axis_world(R)[2]))))
        if item["rotvec_deg"] is not None:
            rv = np.linalg.norm(item["rotvec_deg"])
            if item["id"].startswith("xy"):
                assert tilt == pytest.approx(math.degrees(math.acos(math.cos(math.radians(21)) ** 2)), abs=0.5)
            elif item["id"] != "vertical":
                assert tilt == pytest.approx(rv, abs=1e-6)
            else:
                assert tilt == pytest.approx(0.0, abs=1e-6)
        else:
            assert tilt == pytest.approx(item["tilt_deg"], abs=1e-6)
    # roll items: rotation about the real knife axis by roll_deg, then tilt about tip x
    item = [i for i in tp.POSE_PLAN if i["id"] == "roll+90"][0]
    R = core.plan_target_rotation(Rkv, item)
    Rroll_only = core.plan_target_rotation(Rkv, {"rotvec_deg": None, "tilt_deg": 0.0, "roll_deg": 90.0})
    assert core.angle_between_deg(Rkv, Rroll_only) == pytest.approx(90.0, abs=1e-6)
    assert np.allclose(core.knife_axis_world(Rroll_only), core.knife_axis_world(Rkv), atol=1e-9)
    assert core.angle_between_deg(Rroll_only, R) == pytest.approx(25.0, abs=1e-6)


def test_tool0_position_puts_pivot_at_tip():
    R = rand_R(5)
    tip = np.array([0.3, 0.1, 0.05])
    p = core.tool0_position_for_tip(tip, R, R_VEC)
    assert np.allclose(core.pivot_point(core.make_T(p, R), R_VEC), tip)


def test_retime_caps_velocity_accel_and_keeps_positions():
    t_ = np.linspace(0, 1, 40)
    q = np.column_stack([0.5 * t_, -0.3 * t_ ** 2, 0.1 * np.sin(3 * t_), 0 * t_, 0.2 * t_, 0.35 * t_])
    for vmax in (0.05, 0.1, 0.15):
        t, pos, vel, acc = core.retime(q, vmax, 0.4)
        assert np.abs(vel).max() <= vmax * (1 + 1e-9)
        assert np.abs(acc).max() <= 0.4
        assert np.allclose(pos[0], q[0]) and np.allclose(pos[-1], q[-1])
        assert np.all(np.diff(t) > 0) and np.allclose(vel[0], 0) and np.allclose(vel[-1], 0)
        # sampled positions stay on the polyline (distance to the piecewise-linear path ~ 0)
        for row in pos[::5]:
            d = min(np.linalg.norm(row - (q[k] + s * (q[k + 1] - q[k])))
                    for k in range(len(q) - 1) for s in np.linspace(0, 1, 11))
            assert d < 0.01
        # velocity matches the derivative of the positions
        assert np.allclose(vel[1:-1], np.gradient(pos, t, axis=0)[1:-1])
    # slower cap -> longer
    assert core.retime(q, 0.05)[0][-1] > core.retime(q, 0.15)[0][-1]


def test_retime_short_path_triangle_profile():
    q = np.array([[0.0] * 6, [0.002] + [0.0] * 5])
    t, pos, vel, acc = core.retime(q, 0.1, 0.4)
    assert np.abs(vel).max() <= 0.1 and np.abs(acc).max() <= 0.4
    assert np.allclose(pos[-1], q[-1])


def test_raw_path_problems():
    q = np.zeros((5, 6))
    q[:, 0] = np.linspace(0, 0.2, 5)
    assert core.raw_path_problems(q) == []
    q2 = q.copy()
    q2[3:, 1] += 0.3
    assert any("jump" in p for p in core.raw_path_problems(q2))
    q3 = np.zeros((100, 6))
    q3[:, 5] = np.linspace(0, 3.5, 100)
    assert any("joint6" in p for p in core.raw_path_problems(q3))


def test_duplicate_skip():
    tp = core.load_tcp_pivot()
    Rkv = core.knife_vertical_rotation(rand_R(1))
    targets = {it["id"]: core.plan_target_rotation(Rkv, it) for it in tp.POSE_PLAN}
    existing = [targets["x+30"], core.rot_axis_angle([0, 0, 1], 0.05) @ targets["y-30"]]   # 2.9 deg off
    todo, skipped = core.select_poses(tp.POSE_PLAN, None, targets, existing, 15.0)
    sk = dict(skipped)
    assert "x+30" in sk and "y-30" in sk
    assert all(it["id"] not in sk for it in todo) and len(todo) + len(skipped) == len(tp.POSE_PLAN)
    # explicit ids, nothing captured -> nothing skipped
    todo, skipped = core.select_poses(tp.POSE_PLAN, ["x+30", "x-30"], targets, [], 15.0)
    assert [i["id"] for i in todo] == ["x+30", "x-30"] and not skipped
    with pytest.raises(ValueError):
        core.select_poses(tp.POSE_PLAN, ["nope"], targets, [], 15.0)


@pytest.mark.skipif(not (SESSION / "tcp_pivot.jsonl").exists(), reason="real session file not on this machine")
def test_r_from_real_session_with_drop():
    samples = core.load_session_samples(SESSION)
    assert len(samples) == 8
    r, c, res, kept = core.solve_session(samples, core.parse_drop("3,7,8"))
    assert len(kept) == 5
    assert np.allclose(r * 1000, [-45.8, -90.3, 102.1], atol=0.15)
    r_all, c_all, _, _ = core.solve_session(samples, [])
    assert np.allclose(r_all * 1000, [-46.0, -90.0, 102.0], atol=0.15)
    assert np.allclose(c_all, [-0.5385, -0.029, 0.0607], atol=0.002)
    with pytest.raises(ValueError):
        core.solve_session(samples, [9])


def test_blade_box_lowest_point_and_clearance():
    r = np.array([-0.0458, -0.0903, 0.1021])
    Rkv = core.knife_vertical_rotation(core.rot_axis_angle([0, 1, 0], 0.3))
    low = core.blade_box_lowest_below_pivot(Rkv, r)
    assert 0.0 < low < 0.008          # a few mm below the pivot
    assert core.blade_clearance_above_block(Rkv, r, 0.010) > 0.0015
    tp = core.load_tcp_pivot()
    for it in tp.POSE_PLAN:
        R = core.plan_target_rotation(Rkv, it)
        assert core.blade_clearance_above_block(R, r, 0.010) > 0.0015, it["id"]


def test_block_boxes():
    piv = np.array([0.5, -0.03, 0.06])
    (name, c, yaw, size), = core.block_collision_boxes(piv)
    assert name == "pivot_block"
    assert c[2] + size[2] / 2 == pytest.approx(piv[2] + 0.0015)
    assert size[0] == size[1] >= 2 * 0.0617
    boxes = core.block_collision_boxes(piv, yaw_rad=math.radians(30))
    top = max(b[1][2] + b[3][2] / 2 for b in boxes)
    assert top == pytest.approx(piv[2] + 0.0015)
    # dimple 3 lies 24 mm from the block centre along the block x axis
    centre = boxes[0][1][:2]
    assert np.linalg.norm(piv[:2] - centre) == pytest.approx(0.024)


def test_phase_style_straight_waypoints():
    wps = core.straight_waypoints([0, 0, 0], [0, 0, 0.015], np.eye(3), 0.005)
    assert len(wps) == 3 and np.allclose(wps[-1][:3, 3], [0, 0, 0.015])


def test_candidate_rotations_tilt_and_roll():
    R0 = core.rot_axis_angle([0.3, -0.2, 1.0], 0.7)
    R_kv = core.knife_vertical_rotation(R0)
    cands = core.candidate_rotations(R_kv, tilts_deg=(18.0, 34.0), n_dirs=8, rolls_deg=(-60.0, 0.0, 60.0))
    assert len(cands) == 2 * 8 * 3
    for label, R in cands:
        a = core.knife_axis_world(R)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -a[2]))))
        want = 18.0 if "tilt 18 " in label else 34.0
        assert abs(tilt - want) < 1e-6
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)


def test_rank_candidates_respects_min_separation():
    R_kv = core.knife_vertical_rotation(np.eye(3))
    cands = core.candidate_rotations(R_kv)
    existing = [R_kv, cands[5][1]]
    ranked = core.rank_candidates(cands, existing, 20.0)
    assert ranked, "some candidates must be far enough"
    for d, _label, R in ranked:
        assert d >= 20.0
        assert min(core.angle_between_deg(R, Re) for Re in existing) == pytest.approx(d)
    ds = [d for d, _l, _R in ranked]
    assert ds == sorted(ds, reverse=True)


def test_tilt_azimuth_matches_candidate_label():
    R_kv = core.knife_vertical_rotation(np.eye(3))
    for label, R in core.candidate_rotations(R_kv, tilts_deg=(25.0,)):
        want = float(label.split("az ")[1].split(" deg")[0])
        d = abs((core.tilt_azimuth_deg(R) - want + 180.0) % 360.0 - 180.0)
        assert d < 1.0, label


def test_order_show_candidates_by_azimuth_and_separation():
    R_kv = core.knife_vertical_rotation(np.eye(3))
    cands = core.candidate_rotations(R_kv, tilts_deg=(25.0,))
    n = 4
    for k in range(n):
        ordered = core.order_show_candidates(cands, k, n, [], 20.0)
        assert len(ordered) == len(cands)
        assert ordered[0][0] < 15.0                      # 12 azimuths, 30 deg apart: best is within 15 deg
        want = 360.0 * k / n
        assert abs((core.tilt_azimuth_deg(ordered[0][2]) - want + 180.0) % 360.0 - 180.0) == pytest.approx(ordered[0][0])
        ds = [d for d, _l, _R in ordered]
        assert [round(d, 3) for d in ds] == sorted(round(d, 3) for d in ds)
    first = core.order_show_candidates(cands, 0, n, [], 20.0)[0][2]
    again = core.order_show_candidates(cands, 1, n, [first], 20.0)
    assert again and all(core.angle_between_deg(R, first) >= 20.0 for _d, _l, R in again)


def test_show_prediction_sign_and_zero():
    R = np.eye(3)
    h, v = core.show_prediction(R, [0, 0, 0.105], [0, 0, 0.100])
    # commanded with r_show 5 mm longer than the truth: the real tip is 5 mm lower
    assert h == pytest.approx(0.0, abs=1e-9) and v == pytest.approx(-5.0)
    h, v = core.show_prediction(R, [0, 0, 0.095], [0, 0, 0.100])
    assert v == pytest.approx(5.0)
    h, v = core.show_prediction(rand_R(3), R_VEC, R_VEC)
    assert h == pytest.approx(0.0, abs=1e-9) and v == pytest.approx(0.0, abs=1e-9)
    # brute force: pose commanded so that pose_pos + R r_show = p; the real tip is pose_pos + R r_best
    Rt = rand_R(7)
    r_show, r_best, p = np.array([-.0466, -.0903, .1035]), np.array([-.04207, -.08959, .10455]), np.array([.4, .1, .2])
    pos = core.tool0_position_for_tip(p, Rt, r_show)
    real = pos + Rt @ r_best
    h, v = core.show_prediction(Rt, r_show, r_best)
    assert v == pytest.approx((real - p)[2] * 1000.0)
    assert h == pytest.approx(float(np.linalg.norm((real - p)[:2])) * 1000.0)


def test_order_show_candidates_azimuth_spread():
    R_kv = core.knife_vertical_rotation(np.eye(3))
    cands = core.candidate_rotations(R_kv, tilts_deg=(25.0,))
    n = 4
    first = core.order_show_candidates(cands, 0, n, [], 20.0)[0][2]
    az0 = core.tilt_azimuth_deg(first)
    ordered = core.order_show_candidates(cands, 1, n, [first], 20.0)
    assert ordered and len(ordered) < len(cands)
    for _d, _l, R in ordered:
        assert abs((core.tilt_azimuth_deg(R) - az0 + 180.0) % 360.0 - 180.0) >= 180.0 / n - 1e-9


def test_show_order_direction():
    n = 4
    assert [core.show_wanted_azimuth(k, n, 1) for k in range(n)] == [0.0, 90.0, 180.0, 270.0]
    assert [core.show_wanted_azimuth(k, n, -1) for k in range(n)] == [0.0, 270.0, 180.0, 90.0]
    with pytest.raises(ValueError):
        core.show_wanted_azimuth(1, n, 0)
    R_kv = core.knife_vertical_rotation(np.eye(3))
    cands = core.candidate_rotations(R_kv, tilts_deg=(25.0,))
    best = core.order_show_candidates(cands, 1, n, [], 20.0, direction=-1)[0]
    assert abs((core.tilt_azimuth_deg(best[2]) - 270.0 + 180.0) % 360.0 - 180.0) == pytest.approx(best[0])
    assert best[0] < 15.0
