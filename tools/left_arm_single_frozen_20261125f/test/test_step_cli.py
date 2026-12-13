"""Step-by-step execution CLI (no ROS node needed): pure helpers, the knife handling and the `step` flow with a fake executor."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import left_cut as lc  # noqa: E402

MESSAGE = (
    "external snapshot /x.json: Snapshot-relative left_only dry-run plan [ompl_cartesian]; left varying orientation "
    "(left_cut_extend_to_corners, left_cut_tape_window_m 100.0 mm): extended span 100.0 mm, kept 100.0 mm (stations 0..10 "
    "of 0..10 in travel order, 63.9% of nominal, 29.5 .. 129.5 mm from back_middle_left), trim 0.0 mm; seam band covered "
    "(seam 79.5 mm from back_middle_left +/- 25.0 mm, band 54.5 .. 104.5 mm); max theta_p 25.00 deg, max blade deviation "
    "from cut line 25.00 deg; angled blade: requested down-angle 25.0 deg, achieved min 14.5 / median 20.3 / max 25.0 deg "
    "over 11 stations; contact stroke 4.2 s (43 waypoints, one trajectory); true blade angle (final stroke): max theta_p "
    "inside the seam band 25.00 deg, max theta_p overall 25.00 deg; first transit to the hover pose skipped: the robot")

KINDS = ["TRANSIT", "DWELL", "ENTRY", "CUT", "FINISH", "TRANSIT"]


def make_steps(kinds=KINDS):
    return [{"index": i, "stage": f"stage{i} {k}", "kind": k,
             "end_joints": {f"joint{j}": 0.1 * i for j in range(1, 7)}} for i, k in enumerate(kinds)]


# ------------------------------------------------------------------ pure helpers
def test_level_and_window_validation():
    assert lc.validate_level("25") == 25.0 and lc.validate_level(45) == 45.0
    for bad in (24.9, 45.1, "x", float("nan"), None):
        with pytest.raises(lc.CutError):
            lc.validate_level(bad)
    assert lc.validate_window(0) == 0.0 and lc.validate_window(0.1) == 0.1
    for bad in (0.05, 0.5, -0.1, "x", float("inf")):
        with pytest.raises(lc.CutError):
            lc.validate_window(bad)


def test_step_plan_parameters():
    params = lc.step_plan_parameters(30.0, 0.10)
    assert params["left_debug_stop_at_approach"] is False and params["cut_pattern"] == "left_only"
    assert params["left_cut_tape_window_m"] == 0.10
    for name in ("left_parallel_max_tilt_deg", "left_varying_max_theta_p_deg", "left_varying_end_max_theta_p_deg",
                 "left_parallel_target_down_deg"):
        assert params[name] == 30.0
    assert "left_parallel_target_down_deg" not in lc.step_plan_parameters(None, 0.10)   # YAML values stay


def test_parse_plan_summary():
    s = lc.parse_plan_summary(MESSAGE)
    assert s["kept_mm"] == 100.0 and (s["from_mm"], s["to_mm"]) == (29.5, 129.5)
    assert s["seam_mm"] == 79.5 and s["start_vs_seam_mm"] == -50.0 and s["end_vs_seam_mm"] == 50.0
    assert s["max_theta_p_deg"] == 25.0 and s["achieved_down_deg"] == [14.5, 20.3, 25.0]
    assert s["stroke_s"] == 4.2 and s["first_transit_skipped"] is True
    empty = lc.parse_plan_summary("nothing")
    assert empty["kept_mm"] is None and empty["first_transit_skipped"] is False


def test_off_after_index_and_knife_rules():
    steps = make_steps()
    assert lc.off_after_index(steps) == 4                      # FINISH (no LIFT in a left_only plan)
    steps_lift = make_steps(["TRANSIT", "DWELL", "ENTRY", "CUT", "FINISH", "LIFT", "TRANSIT"])
    assert lc.off_after_index(steps_lift) == 5                 # the LIFT wins
    assert lc.off_after_index(make_steps(["TRANSIT", "DWELL"])) == 1
    with pytest.raises(lc.CutError):
        lc.off_after_index([])
    off = lc.off_after_index(steps)
    assert [lc.knife_required(steps, i, off) for i in range(6)] == [False, False, True, True, True, False]
    assert lc.knife_on_before(steps[2]) and not lc.knife_on_before(steps[3])
    assert not lc.knife_required(make_steps(["TRANSIT", "CUT"]), 1, 1)       # no ENTRY: never automatic


def test_confirmation():
    steps = make_steps()
    assert lc.confirmation_ok("entry", steps[2]) and lc.confirmation_ok(" CUT ", steps[3])
    assert not lc.confirmation_ok("y", steps[2]) and not lc.confirmation_ok("yes", steps[3])   # contact: type the word
    assert lc.confirmation_ok("y", steps[0]) and lc.confirmation_ok("transit", steps[0])
    assert not lc.confirmation_ok("", steps[0]) and not lc.confirmation_ok("no", steps[0])
    assert lc.confirmation_ok("", steps[3], yes=True)


def status_for(record, state="idle", next_index=0, plan_id=None, present=True):
    return {"session_id": "SESS", "plan_digest": "DIGEST0123456789", "stop_confirmed": False, "started": False,
            "plan_id": record["plan_id"] if plan_id is None else plan_id, "plan_present": present, "state": state,
            "next_index": next_index, "message": "m", "steps": [{"index": s["index"], "stage": s["stage"], "kind": s["kind"]}
                                                                for s in record["steps"]], "executed": []}


def make_record(tmp_path, snapshot=None):
    snap = tmp_path / "snap.json"
    snap.write_text('{"a": 1}')
    return {"mode": "step", "snapshot": str(snap), "snapshot_sha256": lc.file_sha256(snap), "plan_id": 7,
            "snapshot_id": "snap1", "steps": make_steps(), "off_after_index": 4, "level": 25.0, "window_m": 0.1,
            "knife_on": False, "hardware": "mock", "log": str(tmp_path / "runs" / "x.jsonl"), "summary": {},
            "planned_at": 1.0}


def test_check_step_status(tmp_path):
    rec = make_record(tmp_path)
    assert lc.check_step_status(status_for(rec, next_index=2), rec)["kind"] == "ENTRY"
    for bad in (status_for(rec, state="running"), status_for(rec, state="aborted"), status_for(rec, state="done"),
                status_for(rec, plan_id=8), status_for(rec, present=False), status_for(rec, next_index=-1), None):
        with pytest.raises(lc.CutError):
            lc.check_step_status(bad, rec)
    other = status_for(rec)
    other["steps"][1]["stage"] = "different"
    with pytest.raises(lc.CutError):
        lc.check_step_status(other, rec)


def good_params(rec):
    return {"external_snapshot_file": rec["snapshot"], "cut_pattern": "left_only",
            "left_debug_stop_at_approach": False, "execution_enabled": False, "debug_motion_execution_enabled": False,
            "step_start_tolerance_rad": 0.005}


def test_check_step_preconditions(tmp_path):
    rec = make_record(tmp_path)
    lc.check_step_preconditions(rec, good_params(rec))
    for key, value in (("external_snapshot_file", "/other.json"), ("cut_pattern", "t_cut"),
                       ("left_debug_stop_at_approach", True), ("execution_enabled", True),
                       ("debug_motion_execution_enabled", True), ("execution_enabled", None)):
        params = good_params(rec)
        params[key] = value
        with pytest.raises(lc.CutError):
            lc.check_step_preconditions(rec, params)
    with pytest.raises(lc.CutError):
        lc.check_step_preconditions(None, good_params(rec))
    Path(rec["snapshot"]).write_text('{"a": 2}')                      # snapshot changed after the plan
    with pytest.raises(lc.CutError):
        lc.check_step_preconditions(rec, good_params(rec))


def test_pair_step_end_joints():
    steps = [{"index": 0, "stage": "a", "kind": "TRANSIT"}, {"index": 1, "stage": "b", "kind": "DWELL"}]
    segs = [{"stage_name": "a", "joint_names": ["joint1", "joint2"], "last_positions": [0.1, 0.2]},
            {"stage_name": "b", "joint_names": ["joint1", "joint2"], "last_positions": [0.3, 0.4]}]
    out = lc.pair_step_end_joints(steps, segs)
    assert out[1]["end_joints"] == {"joint1": 0.3, "joint2": 0.4}
    with pytest.raises(lc.CutError):
        lc.pair_step_end_joints(steps, segs[:1])
    with pytest.raises(lc.CutError):
        lc.pair_step_end_joints(steps, [segs[1], segs[0]])
    segs[0]["last_positions"] = [0.1, math.nan]
    with pytest.raises(lc.CutError):
        lc.pair_step_end_joints(steps, segs)


def test_knife_mode_verdict():
    assert lc.knife_mode_verdict("auto", "mock") == "dry"          # mock never writes a DOUT
    assert lc.knife_mode_verdict("auto", "real") == "real"
    assert lc.knife_mode_verdict("dry", "real") == "dry"           # rehearsal on the real arm
    assert lc.knife_mode_verdict("auto", None) == "real"           # `knife off` with unknown hardware still tries
    with pytest.raises(lc.CutError):
        lc.knife_mode_verdict("real", "mock")
    with pytest.raises(lc.CutError):
        lc.knife_mode_verdict("real", None)
    with pytest.raises(lc.CutError):
        lc.knife_mode_verdict("bogus", "mock")


def test_log_event_and_path(tmp_path):
    path = lc.run_log_path(tmp_path / "runs", 3, now=0)
    assert path.name.endswith("_plan3.jsonl")
    lc.log_event(path, "plan", level=25.0)
    lc.log_event(path, "knife", state="on")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [x["event"] for x in lines] == ["plan", "knife"] and lines[0]["level"] == 25.0
    lc.log_event(None, "x")          # no path: nothing, no error


# ------------------------------------------------------------------ the step flow with a fake executor
class FakeRos:
    def __init__(self, rec, kind="mock", status=None, dispatch="accepted", result_ok=True, dout_on_ok=True,
                 interrupt_in_wait=False, joint_offset=0.0, stop_confirms=True, cancel_ok=True, seen_running=False):
        self.rec, self.kind = rec, kind
        self.calls = []
        self.params = {"execution_enabled": False, "debug_motion_execution_enabled": False}
        self.status = status or status_for(rec, next_index=2)
        self.dispatch, self.result_ok, self.dout_on_ok = dispatch, result_ok, dout_on_ok
        self.interrupt_in_wait, self.joint_offset = interrupt_in_wait, joint_offset
        self.stop_confirms, self.cancel_ok, self.seen_running = stop_confirms, cancel_ok, seen_running
        self.sup_dry, self.sup_alive, self.aborted = None, False, False
        self.node = SimpleNamespace()

    def hardware_identity(self):
        return self.kind, "fake"

    def get_parameters(self, node, names):
        base = good_params(self.rec)
        base.update(self.params)
        return [base[n] for n in names]

    def set_parameter(self, name, value):
        self.calls.append(("set", name, value))
        self.params[name] = value

    def step_status(self, wait=3.0, fresh=False):
        self.calls.append(("status",))
        if self.interrupt_in_wait and any(c[0] == "dispatch" for c in self.calls) and not self.aborted:
            raise KeyboardInterrupt
        st = json.loads(json.dumps(self.status))
        index = self.status["next_index"]
        dispatched = any(c[0] == "dispatch" for c in self.calls)
        if dispatched and (self.dispatch == "accepted" or (self.dispatch == "uncertain" and self.seen_running)):
            st["executed"] = [{"index": index, "stage": "s", "kind": "k", "ok": self.result_ok, "detail": "d"}]
        if self.aborted:
            st["stop_confirmed"] = self.stop_confirms
            st["started"] = True
        return st

    def dispatch_step(self, session, digest, index, timeout=15.0):
        self.calls.append(("dispatch", session, digest, index))
        return self.dispatch, "msg"

    def trigger(self, name, timeout):
        short = name.rsplit("/", 1)[-1]
        self.calls.append(("trigger", short))
        if short == "abort_planned_step":
            self.aborted = True
        return SimpleNamespace(success=True, message="accepted")

    def spin_for(self, seconds):
        pass

    def fresh_joints(self):
        index = self.status["next_index"]
        return {f"joint{j}": 0.1 * index + self.joint_offset for j in range(1, 7)}

    # knife: direct service (OFF) and the supervisor
    def digital_output(self, service, number, on):
        self.calls.append(("dout", number, on))
        return (self.dout_on_ok or not on), "text"

    def ensure_knife_supervisor(self, dry, service):
        self.sup_dry, self.sup_alive = dry, True
        self.calls.append(("sup_start", dry))

    def knife_supervisor_state(self, wait=1.0):
        return {"state": "on"} if self.sup_alive else None

    def knife_supervisor_command(self, command, wait=5.0):
        self.calls.append(("sup", command["cmd"]))
        if command["cmd"] == "on":
            assert command["max_on_s"] <= 90.0 and command["session_id"] == "SESS"
            if not self.dout_on_ok:
                return False, "ON write failed"
            if not self.sup_dry:
                self.calls.append(("dout", 30, True))
        return True, "ok"

    def cancel_controller_goals(self, controller):
        self.calls.append(("cancel", controller))
        return self.cancel_ok, "ok" if self.cancel_ok else "return_code 1"


def args_for(tmp_path, **kw):
    base = dict(state=str(tmp_path / "plan_state.json"), yes=True, timeout=5.0, runs_dir=str(tmp_path / "runs"),
                controller="ctl", stop_wait_s=0.5, knife_mode="auto", knife_service="/set_digital_output")
    base.update(kw)
    return SimpleNamespace(**base)


def run_step(tmp_path, **ros_kw):
    rec = make_record(tmp_path)
    lc.save_record(lc.step_state_path(str(tmp_path / "plan_state.json")), rec)
    next_index = ros_kw.pop("next_index", 2)
    ros_kw.setdefault("status", status_for(rec, next_index=next_index))
    knife_mode = ros_kw.pop("knife_mode", "auto")
    ros = FakeRos(rec, **ros_kw)
    code = lc.cmd_step(args_for(tmp_path, knife_mode=knife_mode), ros)
    return code, ros, json.loads(Path(lc.step_state_path(str(tmp_path / "plan_state.json"))).read_text())


def order(ros):
    return [c[:3] if c[0] == "dout" else c[:2] if c[0] in ("trigger", "set", "cancel", "sup") else c[:1]
            for c in ros.calls if c[0] in ("dout", "trigger", "set", "cancel", "dispatch", "sup")]


def test_entry_step_real_knife_on_before_dispatch_and_flags_disarmed(tmp_path):
    code, ros, rec = run_step(tmp_path, kind="real")
    assert code == 0
    seq = order(ros)
    assert seq.index(("dout", 30, True)) < seq.index(("dispatch",))   # DOut31 -> CRI 30
    assert seq.index(("set", "execution_enabled")) < seq.index(("dout", 30, True))
    assert rec["knife_on"] is True                                       # stays on until the finish step
    assert ros.params["execution_enabled"] is False and ros.params["debug_motion_execution_enabled"] is False


def test_mock_never_writes_a_dout(tmp_path):
    code, ros, rec = run_step(tmp_path, kind="mock")
    assert code == 0 and not [c for c in ros.calls if c[0] == "dout"]
    events = [json.loads(line) for line in Path(rec["log"]).read_text().splitlines()]
    knife_events = [e for e in events if e["event"] == "knife"]
    assert knife_events and all(e["dry_run"] for e in knife_events)


def test_knife_on_failure_refuses_the_step_and_ends_with_off(tmp_path):
    with pytest.raises(lc.CutError):                                      # main() turns it into exit 2
        run_step(tmp_path, kind="real", dout_on_ok=False)
    rec = json.loads(Path(lc.step_state_path(str(tmp_path / "plan_state.json"))).read_text())
    assert rec["knife_on"] is False


def test_executor_refusal_turns_the_knife_off_without_cancelling(tmp_path):
    code, ros, rec = run_step(tmp_path, kind="real", dispatch="refused")
    assert code == 1
    seq = order(ros)
    assert seq.index(("dout", 30, True)) < seq.index(("dispatch",)) < seq.index(("dout", 30, False))
    assert ("trigger", "abort_planned_step") not in seq                    # nothing moved: no cancel needed
    assert rec["knife_on"] is False and ros.params["execution_enabled"] is False


def test_failed_step_stops_everything(tmp_path):
    code, ros, rec = run_step(tmp_path, kind="real", result_ok=False)
    assert code == 1
    seq = order(ros)
    assert ("trigger", "abort_planned_step") in seq and ("cancel", "ctl") in seq and ("dout", 30, False) in seq
    assert rec["knife_on"] is False and ros.params["execution_enabled"] is False


def test_ctrl_c_while_waiting_stops_and_switches_the_knife_off(tmp_path):
    code, ros, rec = run_step(tmp_path, kind="real", interrupt_in_wait=True)
    assert code == 130
    seq = order(ros)
    assert ("trigger", "abort_planned_step") in seq and ("cancel", "ctl") in seq
    assert seq.index(("dout", 30, True)) < seq.index(("dout", 30, False))
    assert rec["knife_on"] is False and ros.params["execution_enabled"] is False


def test_finish_step_switches_the_knife_off_after_completion(tmp_path):
    code, ros, rec = run_step(tmp_path, kind="real", next_index=4)
    assert code == 0
    seq = order(ros)
    assert seq.index(("dispatch",)) < seq.index(("dout", 30, False))
    assert ("dout", 30, True) in seq                         # knife was recorded off: switched on again for this step
    assert rec["knife_on"] is False


def test_end_pose_off_by_more_than_the_limit_is_a_failure(tmp_path):
    code, ros, rec = run_step(tmp_path, kind="real", joint_offset=0.05)
    assert code == 1 and ("trigger", "abort_planned_step") in order(ros) and rec["knife_on"] is False


def test_refused_status_with_knife_on_switches_it_off(tmp_path):
    rec = make_record(tmp_path)
    rec["knife_on"] = True
    lc.save_record(lc.step_state_path(str(tmp_path / "plan_state.json")), rec)
    ros = FakeRos(rec, kind="real", status=status_for(rec, state="aborted", next_index=-1))
    with pytest.raises(lc.CutError):
        lc.cmd_step(args_for(tmp_path), ros)
    assert ("dout", 30, False) in order(ros) and ("dispatch",) not in order(ros)


def test_declined_confirmation_switches_the_knife_off(tmp_path, monkeypatch):
    rec = make_record(tmp_path)
    rec["knife_on"] = True
    lc.save_record(lc.step_state_path(str(tmp_path / "plan_state.json")), rec)
    ros = FakeRos(rec, kind="real", status=status_for(rec, next_index=3))
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert lc.cmd_step(args_for(tmp_path, yes=False), ros) == 1
    assert ("dout", 30, False) in order(ros) and ("dispatch",) not in order(ros)


def test_cmd_knife_off_works_without_a_record(tmp_path):
    ros = FakeRos(make_record(tmp_path), kind="real")
    assert lc.cmd_knife(SimpleNamespace(state=str(tmp_path / "none.json"), action="off", knife_mode="auto",
                                        knife_service="/s", runs_dir=str(tmp_path), controller="c"), ros) == 0
    assert ("dout", 30, False) in order(ros)


def test_existing_parser_still_parses():
    parser = lc.build_parser()
    assert parser.parse_args(["plan"]).command == "plan"
    ns = parser.parse_args(["plan", "--full", "--level", "30", "--window", "0.1"])
    assert ns.full and ns.level == 30.0 and ns.window == 0.1
    assert parser.parse_args(["step", "--yes"]).yes is True
    assert parser.parse_args(["knife", "off"]).action == "off"
    assert parser.parse_args(["retract", "--clear-carton"]).clear_carton is True
    assert parser.parse_args(["replan", "--level", "35"]).level == 35.0
    with pytest.raises(SystemExit):
        parser.parse_args(["knife", "on"])


# ------------------------------------------------------------------ review fixes (2026-11-25)
def test_classify_dispatch_timeout():
    assert lc.classify_dispatch(False, None) == "not_sent"
    assert lc.classify_dispatch(True, None) == "uncertain"
    assert lc.classify_dispatch(True, SimpleNamespace(success=False)) == "refused"
    assert lc.classify_dispatch(True, SimpleNamespace(success=True)) == "accepted"


def test_uncertain_dispatch_is_treated_as_dispatched(tmp_path, capsys):
    code, ros, rec = run_step(tmp_path, kind="real", dispatch="uncertain")
    out = capsys.readouterr().out
    assert code == 1
    assert ("trigger", "abort_planned_step") in order(ros) and ("cancel", "ctl") in order(ros)
    assert "DISPATCH UNCERTAIN" in out and "Nothing was dispatched" not in out
    assert rec["knife_on"] is False and ros.params["execution_enabled"] is False


def test_uncertain_dispatch_with_the_step_visible_continues(tmp_path):
    code, ros, rec = run_step(tmp_path, kind="mock", dispatch="uncertain", seen_running=True)
    assert code == 0 and ("trigger", "abort_planned_step") not in order(ros)


def test_not_sent_and_refused_do_not_cancel(tmp_path, capsys):
    for outcome in ("not_sent", "refused"):
        code, ros, rec = run_step(tmp_path, kind="real", dispatch=outcome)
        assert code == 1 and ("trigger", "abort_planned_step") not in order(ros)
        assert "Nothing was dispatched" in capsys.readouterr().out
        assert rec["knife_on"] is False


def test_stop_without_executor_confirmation_is_a_failed_stop(tmp_path, capsys):
    code, ros, rec = run_step(tmp_path, kind="real", result_ok=False, stop_confirms=False)
    assert code == 1 and "STOP NOT CONFIRMED" in capsys.readouterr().out
    code, ros, rec = run_step(tmp_path, kind="real", result_ok=False, cancel_ok=False)   # controller cancel not confirmed
    assert code == 1


def test_stop_everything_return_value(tmp_path):
    rec = make_record(tmp_path)
    for kwargs, expected in (({}, True), ({"stop_confirms": False}, False), ({"cancel_ok": False}, False)):
        ros = FakeRos(rec, kind="real", **kwargs)
        knife = lc.Knife(ros, "real", "/s", lambda *a, **k: None, session_id="SESS")
        ok, knife_ok = lc.stop_everything(args_for(tmp_path), ros, knife, lambda *a, **k: None)
        assert ok is expected and knife_ok is True


def test_end_error_above_the_next_step_limit_is_a_recovery_condition(tmp_path, capsys):
    assert lc.end_error_verdict(0.004, 0.005) == "ok" and lc.end_error_verdict(0.006, 0.005) == "recover"
    assert lc.end_error_verdict(float("nan"), 0.005) == "recover"
    code, ros, rec = run_step(tmp_path, kind="real", joint_offset=0.007)       # within the old 0.02 fail limit
    assert code == 1 and "RECOVERY CONDITION" in capsys.readouterr().out
    assert ("dout", 30, False) in order(ros) and ("trigger", "abort_planned_step") in order(ros)
    events = [json.loads(line) for line in Path(rec["log"]).read_text().splitlines()]
    result = [e for e in events if e["event"] == "step_result"][-1]
    assert result["end_error_rad"] > 0.005 and result["end_error_verdict"] == "recover"


def test_knife_max_on_s_is_bounded():
    steps = [{"duration_s": 2.0}, {"duration_s": 5.0}, {"duration_s": 4.0}, {"duration_s": 3.0}]
    assert lc.knife_max_on_s(steps, 1, 3) == 5 + 4 + 3 + 25
    assert lc.knife_max_on_s([{"duration_s": 100.0}], 0, 0) == 90.0
    assert lc.knife_max_on_s([{}], 0, 0) == 25.0


def test_clear_carton_refused_on_real_hardware(tmp_path):
    ros = FakeRos(make_record(tmp_path), kind="real")
    args = SimpleNamespace(state=str(tmp_path / "s.json"), clear_carton=True, mm=10.0)
    with pytest.raises(lc.CutError, match="MOCK only"):
        lc.cmd_retract(args, ros)
