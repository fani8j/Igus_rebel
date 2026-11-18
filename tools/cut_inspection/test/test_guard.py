"""Gates and supervision of capture.Run with a stub IO (no ROS): fault injection for finding 3, 7, 8."""
from types import SimpleNamespace

import time

import numpy as np
import pytest

pytest.importorskip("rclpy")
import capture as C
import cin_checks as chk
import cin_io_stub as S


def make(kind="mock", hw=False, coord=(0, 0.0, False)):
    r = C.Run(SimpleNamespace(box_id="b", stage="before", out="/x", execute=True, home_tol=0.05, allow_coordinator_stopped=False))
    r.io = S.StubIO(coord=coord)
    r.kind = kind
    if kind == "real":
        r.io.components_raw = S.components([("arm_left_hw", "Igus/Rebel", "active"), ("arm_right_hw", "Igus/Rebel", "active")])
    r.hw_required = hw
    r.owners = {"left": ["arm_left_hw"], "right": ["arm_right_hw"]}
    t = np.linspace(0, 20, 21)
    pos = np.outer(t / 20, np.ones(6)) * 0.5
    return r, {"times": t, "pos": pos}


# ---------------------------------------------------------------------------------------------- running guard
def test_guard_ok_and_each_cancel_reason():
    r, mv = make()
    g = r.guard_factory("left", mv, np.zeros(6))
    assert g(2.0, mv["pos"][2]) is None
    r.io.coord = (4, r.io.now, False)
    assert "EXECUTING" in g(2.0, mv["pos"][2])
    r.io.coord = (3, r.io.now, False)
    assert "WAITING_BARRIER" in g(2.0, mv["pos"][2])
    r.io.coord = (1, r.io.now, False)
    assert "PLANNING" in g(2.0, mv["pos"][2])                 # ANY non-idle state
    r.io.coord = (0, r.io.now, False)
    r.io.q["right"] = np.full(6, 0.05)
    assert "right arm moved" in g(2.0, mv["pos"][2])
    r.io.q["right"] = np.zeros(6)
    assert "deviates" in g(5.0, mv["pos"][5] + 0.4)
    assert g(0.5, mv["pos"][0] + 0.4) is None


def test_guard_other_arm_small_motion_tolerance():
    r, mv = make()
    g = r.guard_factory("left", mv, np.zeros(6))
    r.io.q["right"] = np.full(6, 0.005)
    assert g(2.0, mv["pos"][2]) is None                      # below 0.01 rad
    r.io.q["right"] = np.full(6, 0.02)
    assert "right arm moved" in g(2.0, mv["pos"][2])


@pytest.mark.parametrize("coord,needle", [
    ((0, -5.0, False), "s old"),                              # stale (> 1 s) on real
    ((0, 0.0, True), "latched"),
    ((5, 0.0, False), "STOPPED"),
    ((2, 0.0, False), None),                                  # PLANNED = idle-like: fine
])
def test_guard_coordinator_policy_real(coord, needle):
    r, mv = make(kind="real", hw=False)
    now = r.io.now
    r.io.coord = (coord[0], now + coord[1], coord[2])
    r.io.coord_seen = True
    g = r.guard_factory("left", mv, np.zeros(6))
    why = g(2.0, mv["pos"][2])
    if needle is None:
        assert why is None
    else:
        assert needle in why


def test_guard_coordinator_publisher_disappears_and_status_lost():
    r, mv = make(kind="real")
    g = r.guard_factory("left", mv, np.zeros(6))
    assert g(2.0, mv["pos"][2]) is None
    r.io.publishers = 0
    assert "publisher disappeared" in g(2.0, mv["pos"][2])
    r.io.publishers = 1
    r.io.coord = None
    assert "no coordinator status" in g(2.0, mv["pos"][2])


def test_guard_hardware_of_the_OTHER_arm_also_cancels():
    r, mv = make(kind="real", hw=True)
    g = r.guard_factory("left", mv, np.zeros(6))
    r.io.hw_fail_by_owner = {"arm_right_hw": ["arm_right_hw: latched=True"]}
    assert "hardware unhealthy" in g(2.0, mv["pos"][2])
    r.io.hw_fail_by_owner = {}
    assert g(2.0, mv["pos"][2]) is None
    r2, mv2 = make(kind="mock", hw=False)
    r2.io.hw_fail_by_owner = {"arm_left_hw": ["x"]}
    assert r2.guard_factory("left", mv2, np.zeros(6))(2.0, mv2["pos"][2]) is None


def test_guard_lost_joint_data_cancels():
    r, mv = make()
    g = r.guard_factory("left", mv, np.zeros(6))
    r.io.q_ok = False
    assert "no fresh joint states" in g(2.0, mv["pos"][2])


# ---------------------------------------------------------------------------------------------- final gates after the Enter
def test_final_gates_pass_and_each_failure():
    r, _ = make()
    q0 = np.zeros(6)
    r.final_gates("left", q0)
    r.io.q["right"] = np.array([0, 0, 0, 0, 0, 0.2])
    with pytest.raises(SystemExit, match="right arm is not at home"):
        r.final_gates("left", q0)
    r.io.q["right"] = np.zeros(6)
    r.io.q["left"] = np.full(6, 0.05)
    with pytest.raises(SystemExit, match="since planning"):
        r.final_gates("left", q0)
    r.io.q["left"] = np.zeros(6)
    r.io.coord = (4, r.io.now, False)
    with pytest.raises(SystemExit, match="EXECUTING"):
        r.final_gates("left", q0)
    r.io.coord = (0, r.io.now - 9.0, False)
    with pytest.raises(SystemExit, match="old"):
        r.final_gates("left", q0)
    r.io.coord = (0, r.io.now, True)
    with pytest.raises(SystemExit, match="LATCHED"):
        r.final_gates("left", q0)
    r.io.coord = (0, r.io.now, False)
    r.io.standstill_ok = False
    with pytest.raises(SystemExit, match="no fresh standing-still"):
        r.final_gates("left", q0)


def test_final_gates_real_stale_coordinator_one_second():
    r, _ = make(kind="real")
    r.io.coord = (0, r.io.now - 1.5, False)
    with pytest.raises(SystemExit, match="old"):
        r.final_gates("left", np.zeros(6))
    r.io.coord = (0, r.io.now - 0.5, False)
    r.final_gates("left", np.zeros(6))


def test_final_gates_hardware_health_both_arms_and_reverify():
    r, _ = make(kind="real", hw=True)
    r.io.components = [("arm_left_hw", "Igus/Rebel", "active"), ("arm_right_hw", "Igus/Rebel", "active")]
    r.io.components_raw = S.components(r.io.components)
    r.final_gates("left", np.zeros(6))
    r.io.hw_pre_by_owner = {"arm_right_hw": ["arm_right_hw: frozen"]}      # the NON-moving arm's feedback is frozen
    with pytest.raises(SystemExit, match="feedback not healthy"):
        r.final_gates("left", np.zeros(6))
    r.io.hw_pre_by_owner = {}
    r.io.components_raw = S.components([("arm_left_hw", "mock_components/GenericSystem", "active"),
                                        ("arm_right_hw", "mock_components/GenericSystem", "active")])
    with pytest.raises(SystemExit, match="hardware changed from real to mock"):
        r.final_gates("left", np.zeros(6))
    r.io.components_raw = S.components([("arm_left_hw", "Igus/Rebel", "active"), ("arm_right_hw2", "Igus/Rebel", "active")])
    with pytest.raises(SystemExit, match="owners"):
        r.final_gates("left", np.zeros(6))
    r.io.components_raw = None
    with pytest.raises(SystemExit, match="cannot be re-verified"):
        r.final_gates("left", np.zeros(6))


# ---------------------------------------------------------------------------------------------- run_move ordering
GOAL = np.full(6, 0.3)


def run_move_setup(answers):
    r, mv = make()
    r.args.scale = 0.1
    r.io.answers = list(answers)
    jt = object()
    mv = {**mv, "jt": jt, "max_change_deg": 10.0, "duration_s": 20.0, "scale": 0.1, "points": 21, "checked_samples": 21,
          "waypoints": np.array([np.zeros(6), GOAL])}
    r.plan_move = lambda arm, q0, qg, label: mv
    return r, mv


def test_prompt_only_empty_line_moves_other_answers_ask_again():
    r, _ = run_move_setup(["y", "yes", "MOVE", "go", ""])
    r.io.exec_result = {"sent": True, "reason": None, "error_code": 0, "stop_confirmed": None, "terminal_status": 4}
    r.io.on_execute = lambda: r.io.q.__setitem__("left", GOAL.copy())
    assert r.run_move("left", "v", GOAL, True)
    assert len(r.io.prompts) == 5 and r.io.executed == 1


def test_whitespace_only_line_does_not_move():
    r, _ = run_move_setup(["   ", "\t", ""])
    r.io.exec_result = {"sent": True, "reason": None, "error_code": 0, "stop_confirmed": None, "terminal_status": 4}
    r.io.on_execute = lambda: r.io.q.__setitem__("left", GOAL.copy())
    assert r.run_move("left", "v", GOAL, True) and len(r.io.prompts) == 3 and r.io.executed == 1


def test_skip_and_quit_never_send():
    r, _ = run_move_setup(["s"])
    assert r.run_move("left", "v", GOAL, True) is False and r.io.executed == 0
    r, _ = run_move_setup(["q"])
    with pytest.raises(S.cio.UserStop):
        r.run_move("left", "v", GOAL, True)
    assert r.io.executed == 0


def test_gates_are_rerun_after_the_enter():
    """The coordinator starts executing WHILE the operator thinks about the Enter: nothing may be sent."""
    r, _ = run_move_setup([""])
    r.io.on_prompt = lambda: setattr(r.io, "coord", (4, r.io.now, False))
    with pytest.raises(SystemExit, match="EXECUTING"):
        r.run_move("left", "v", GOAL, True)
    assert r.io.executed == 0
    r, _ = run_move_setup([""])
    r.io.on_prompt = lambda: r.io.q.__setitem__("right", np.full(6, 0.3))       # other arm drifted away during the prompt
    with pytest.raises(SystemExit, match="right arm is not at home"):
        r.run_move("left", "v", GOAL, True)
    assert r.io.executed == 0
    r, _ = run_move_setup([""])
    r.io.on_prompt = lambda: r.io.q.__setitem__("left", np.full(6, 0.2))        # the moving arm itself moved since planning
    with pytest.raises(SystemExit, match="since planning"):
        r.run_move("left", "v", GOAL, True)
    assert r.io.executed == 0


def test_unconfirmed_stop_becomes_StopUnconfirmed_and_latches():
    r, _ = run_move_setup([""])
    r.io.exec_result = {"sent": True, "reason": "stop requested", "error_code": None, "stop_confirmed": False, "terminal_status": None,
                        "standstill_detail": "x", "cancel_codes": [2], "problems": []}
    with pytest.raises(C.StopUnconfirmed):
        r.run_move("left", "v", GOAL, True)
    assert r.stop_unconfirmed


def test_exception_in_supervision_with_unconfirmed_stop():
    r, _ = run_move_setup([""])
    e = RuntimeError("boom")
    e.cin_result = {"sent": True, "stop_confirmed": False, "terminal_status": None, "standstill_detail": "x", "cancel_codes": [], "problems": []}
    r.io.exec_raise = e
    with pytest.raises(C.StopUnconfirmed):
        r.run_move("left", "v", GOAL, True)
    r, _ = run_move_setup([""])
    e2 = RuntimeError("boom")
    e2.cin_result = {"sent": True, "stop_confirmed": True, "terminal_status": 5}
    r.io.exec_raise = e2
    with pytest.raises(RuntimeError, match="boom"):
        r.run_move("left", "v", GOAL, True)
    assert not r.stop_unconfirmed


def test_confirmed_cancel_is_a_plain_error_not_unconfirmed():
    r, _ = run_move_setup([""])
    r.io.exec_result = {"sent": True, "reason": "coordinator became EXECUTING", "error_code": None, "stop_confirmed": True,
                        "terminal_status": 5, "standstill_detail": "still"}
    with pytest.raises(RuntimeError, match="move cancelled"):
        r.run_move("left", "v", GOAL, True)
    assert not r.stop_unconfirmed


# ---------------------------------------------------------------------------------------------- acquisition supervision
def frames():
    return {"color": np.zeros((2, 2, 3), np.uint8), "depth": np.zeros((2, 2), np.uint16), "color_stamp_ns": 5, "depth_stamp_ns": 5}


def test_acquire_discards_when_the_cell_moved_and_retries_once():
    r, _ = make()
    r.io.grab_result = frames()
    r.io.motion_values = [0.01, 0.0, 0.0]               # first attempt: moved 0.01 rad -> discard; second: still
    fr = r.acquire("left", "/arm_left/wrist_camera")
    assert fr["t_stand_ns"] and r.io.grab_calls == 2


def test_acquire_fails_after_two_discards():
    r, _ = make()
    r.io.grab_result = frames()
    r.io.motion_values = [0.01, 0.01, 0.01, 0.01]
    with pytest.raises(RuntimeError, match="acquisition failed twice"):
        r.acquire("left", "/arm_left/wrist_camera")


def test_acquire_unverified_standstill_nan_is_a_discard():
    r, _ = make()
    r.io.grab_result = frames()
    r.io.motion_values = [float("nan")] * 6
    with pytest.raises(RuntimeError, match="acquisition failed twice"):
        r.acquire("left", "/arm_left/wrist_camera")


def test_acquire_supervision_runs_through_the_grab():
    r, _ = make()
    r.io.grab_result = frames()
    r.io.motion_values = [0.0] * 8
    r.io.tick_between_frames = lambda: setattr(r.io, "coord", (4, r.io.now, False))        # coordinator starts a run during acquisition
    with pytest.raises(RuntimeError, match="acquisition failed twice"):
        r.acquire("left", "/arm_left/wrist_camera")


def test_acquire_no_frames_with_both_stamps():
    r, _ = make()
    r.io.grab_result = None
    with pytest.raises(RuntimeError, match="BOTH stamps"):
        r.acquire("left", "/arm_left/wrist_camera")


# ---------------------------------------------------------------------------------------------- finding 3 (v3): gate order, one snapshot
def test_gate_order_blocking_work_first_then_one_snapshot():
    r, _ = make()
    r.final_gates("left", np.zeros(6))
    o = r.io.order
    assert o.index("hardware_components") < o.index("wait_standstill") < o.index("current_all")
    assert o.count("current_all") == 1                       # ONE state read after all the blocking work


def test_guard_reference_is_exactly_the_validated_snapshot_not_a_later_reread():
    r, _ = run_move_setup([""])
    r.io.q["right"] = np.zeros(6)                            # validated state: right at exactly 0

    def after_gates():                                       # AFTER the gates the right arm drifts 0.03 rad (still 'home' by tolerance 0.05)
        r.io.q["right"] = np.full(6, 0.03)
        r.io.q["left"] = GOAL.copy()
        r.io.seen_guard = r.io.guard(1.0, np.zeros(6))
    r.io.on_execute = after_gates
    r.io.exec_result = {"sent": True, "reason": None, "error_code": 0, "stop_confirmed": None, "terminal_status": 4}
    r.run_move("left", "v", GOAL, False)
    assert "right arm moved" in r.io.seen_guard               # a re-read at 0.03 would have accepted it


def test_first_sent_point_equals_the_gated_measured_state_and_tolerance_002():
    r, _ = run_move_setup([""])
    r.io.q["left"] = np.full(6, 0.0015)
    r.io.exec_result = {"sent": True, "reason": None, "error_code": 0, "stop_confirmed": None, "terminal_status": 4}
    r.io.on_execute = lambda: r.io.q.__setitem__("left", GOAL.copy())
    r.run_move("left", "v", GOAL, False)
    jt, t, p, _gate = r.io.sent_traj
    assert t[0] == 0 and np.allclose(p[0], 0.0015) and np.allclose(p[-1], GOAL)
    assert p.shape[1] == 6 and np.all(np.diff(t) > 0)
    r, _ = run_move_setup([""])
    r.io.on_prompt = lambda: r.io.q.__setitem__("left", np.full(6, 0.003))        # 3 mrad off the planned start by the time of the gate
    with pytest.raises(SystemExit, match="planned start"):
        r.run_move("left", "v", GOAL, True)
    assert r.io.executed == 0


# ---------------------------------------------------------------------------------------------- scene frame supervision (arm=None)
def test_scene_acquisition_supervises_coordinator_and_both_arms_hardware():
    r, _ = make(kind="real", hw=True)
    r.io.grab_result = frames()
    r.io.motion_values = [0.0] * 8
    r.io.tick_between_frames = lambda: setattr(r.io, "coord", (4, r.io.now + 100, False))
    with pytest.raises(RuntimeError, match="acquisition failed twice"):
        r.acquire(None, "/camera")
    r, _ = make(kind="real", hw=True)
    r.io.grab_result = frames()
    r.io.motion_values = [0.0] * 8
    r.io.coord = (0, r.io.now + 100, False)
    r.io.hw_fail_by_owner = {"arm_right_hw": ["arm_right_hw: frozen"]}
    with pytest.raises(RuntimeError, match="acquisition failed twice"):
        r.acquire(None, "/camera")
    r, _ = make(kind="real", hw=True)
    r.io.grab_result = frames()
    r.io.motion_values = [0.0] * 8
    r.io.coord = (0, r.io.now + 100, False)
    assert r.acquire(None, "/camera")["t_stand_ns"]


# ---------------------------------------------------------------------------------------------- finding 1/4 (v4): rebuilt trajectory check + send gate
def ok_exec(r):
    r.io.exec_result = {"sent": True, "reason": None, "error_code": 0, "stop_confirmed": None, "terminal_status": 4}
    r.io.on_execute = lambda: r.io.q.__setitem__("left", GOAL.copy())


def test_the_actual_rebuilt_trajectory_is_collision_checked_with_the_snapshot_state():
    r, _ = run_move_setup([""])
    ok_exec(r)
    r.io.q["left"] = np.full(6, 0.0015)
    r.io.q["right"] = np.full(6, 0.004)                      # validated snapshot state of the other arm
    r.run_move("left", "v", GOAL, False)
    pos, base = r.io.path_calls[-1]
    assert np.allclose(pos[0], 0.0015) and np.allclose(pos[-1], GOAL)               # the REBUILT path (starts at the measured state)
    assert np.max(np.abs(np.diff(pos, axis=0))) <= 0.02 + 1e-9
    assert np.allclose([base[j] for j in S.cio.joints_of("right")], 0.004)           # other arm at the validated snapshot


def test_collision_in_the_rebuilt_trajectory_refuses_before_the_send():
    r, _ = run_move_setup([""])
    ok_exec(r)
    r.io.path_invalid_at = 6                                  # plan_move is stubbed: the ONLY check is the one of the rebuilt trajectory
    with pytest.raises(SystemExit, match="rebuilt trajectory sample 6"):
        r.run_move("left", "v", GOAL, False)
    assert r.io.executed == 0


@pytest.mark.parametrize("perturb,match", [
    (lambda io: io.q.__setitem__("left", np.full(6, 0.003)), "measured start differs"),
    (lambda io: io.q.__setitem__("right", np.full(6, 0.02)), "moved since the collision-checked snapshot"),
    (lambda io: setattr(io, "q_ok", False), "not fresh"),
    (lambda io: setattr(io, "standstill_ok", False), "not standing still"),
    (lambda io: setattr(io, "coord", (4, io.now + 100, False)), "EXECUTING"),
])
def test_send_gate_refuses_when_the_cell_changes_during_the_collision_check(perturb, match):
    r, _ = run_move_setup([""])
    ok_exec(r)
    r.io.on_path_valid = lambda: perturb(r.io) if len(r.io.path_calls) == 1 else None   # during the check of the REBUILT trajectory
    r.io.coord = (0, r.io.now + 100, False)
    with pytest.raises(SystemExit, match=match):
        r.run_move("left", "v", GOAL, False)
    assert r.io.executed == 0


def test_gate_time_is_returned_and_the_guard_reference_is_the_final_gate_snapshot():
    r, _ = run_move_setup([""])
    ok_exec(r)

    def drift():                                             # between the first snapshot and the final gate the other arm moves 0.005 rad (< 0.01)
        if len(r.io.path_calls) == 1:
            r.io.q["right"] = np.full(6, 0.005)
    r.io.on_path_valid = drift

    def after():
        r.io.q["left"] = GOAL.copy()
        r.io.seen = r.io.guard(1.0, np.zeros(6))
    r.io.on_execute = after
    r.run_move("left", "v", GOAL, False)
    assert len(r.io.sent_traj) == 4 and time.monotonic() - r.io.sent_traj[3] < 5.0     # (jt, t, p, gate time)
    assert r.io.seen is None                                 # guard reference = the final gate's state (right at 0.005): no 'moved'
