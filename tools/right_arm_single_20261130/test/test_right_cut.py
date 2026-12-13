import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import right_cut as rc  # noqa: E402
import right_snapshot as rs  # noqa: E402

CAPTURE = Path(__file__).resolve().parents[3] / "scan_results/left_from_corner_20261014/snapshot/capture_1720.json"


def urdf(plugin, ip=None):
    param = f'<param name="robot_ip">{ip}</param>' if ip else ""
    return (f'<robot name="r"><ros2_control name="x" type="system"><hardware><plugin>{plugin}</plugin>'
            f'{param}</hardware></ros2_control></robot>')


def test_parse_hardware():
    assert rc.lc.parse_hardware(urdf("Igus/Rebel", "192.168.3.12")) == ("Igus/Rebel", "192.168.3.12")
    with pytest.raises(rc.CutError):
        rc.lc.parse_hardware("not xml")


def test_identity_gate_right_only():
    assert rc.identity_verdict("mock_components/GenericSystem", None, ["mock_components/GenericSystem"])[0] == "mock"
    assert rc.identity_verdict("Igus/Rebel", "192.168.3.12", ["Igus/Rebel"])[0] == "real"
    for ip in ("192.168.3.11", "192.168.50.133", None, "192.168.3.120", "192.168.3.1", " 192.168.3.12x", "192.168.3.12 "):
        with pytest.raises(rc.CutError, match="REFUSED"):
            rc.identity_verdict("Igus/Rebel", ip, ["Igus/Rebel"])
    with pytest.raises(rc.CutError, match="REFUSED"):
        rc.identity_verdict("gz_ros2_control/GazeboSimSystem", None)
    with pytest.raises(rc.CutError, match="do not match"):
        rc.identity_verdict("mock_components/GenericSystem", None, ["Igus/Rebel"])
    with pytest.raises(rc.CutError, match="do not match"):
        rc.identity_verdict("Igus/Rebel", "192.168.3.12", ["mock_components/GenericSystem"])


def test_left_tool_machinery_uses_the_right_gate():
    """left_cut.Ros.hardware_identity looks identity_verdict / confirm_real up in left_cut at call time."""
    assert rc.lc.identity_verdict is rc.identity_verdict
    assert rc.lc.confirm_real is rc.confirm_real
    with pytest.raises(rc.CutError, match="REFUSED"):
        rc.lc.identity_verdict("Igus/Rebel", "192.168.3.11", ["Igus/Rebel"])   # the LEFT ip is refused here
    assert rc.lc.identity_verdict("Igus/Rebel", "192.168.3.12", ["Igus/Rebel"])[0] == "real"


def test_confirm_real_needs_typed_yes(monkeypatch):
    assert rc.confirm_real("mock", "x") is True
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert rc.confirm_real("real", "x") is False
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    assert rc.confirm_real("real", "x") is True


# ------------------------------------------------------------- stop-at / entry -> executor parameters
@pytest.mark.parametrize("stop_at,approach,cut_start", [("none", False, False), ("approach", True, False),
                                                        ("cut-start", False, True)])
@pytest.mark.parametrize("entry", ["lateral", "raised"])
def test_face_parameters(stop_at, approach, cut_start, entry):
    p = rc.plan_parameters("face", stop_at, entry)
    assert p["cut_pattern"] == "left_only" and p["middle_seam_stop"] == "end"
    assert p["left_debug_stop_at_approach"] is approach and p["left_debug_stop_at_cut_start"] is cut_start
    assert p["left_entry_mode"] == entry
    assert "left_cut_inward_m" not in p            # default: the executor's (dual right arm) value stays
    assert not (p["left_debug_stop_at_approach"] and p["left_debug_stop_at_cut_start"])


def test_face_stop_flags_match_the_left_tool_mapping():
    for stop in ("approach", "cut-start"):
        mine = rc.plan_parameters("face", stop, "raised")
        left = rc.lc.plan_params_for(stop, "raised")
        for key, value in left.items():
            assert mine[key] == value


def test_entry_defaults():
    assert rc.plan_parameters("face")["left_entry_mode"] == "raised"
    assert "left_entry_mode" not in rc.plan_parameters("top")
    with pytest.raises(rc.CutError, match="face cut only"):
        rc.plan_parameters("top", entry="raised")


def test_face_inward():
    assert rc.plan_parameters("face", inward_mm=2.0)["left_cut_inward_m"] == pytest.approx(0.002)
    for bad in (-0.1, 8.1):
        with pytest.raises(rc.CutError):
            rc.plan_parameters("face", inward_mm=bad)


def test_top_parameters_and_refusals():
    p = rc.plan_parameters("top")
    assert p == {"cut_pattern": "middle_only", "middle_seam_stop": "end", "top_cut_min_cut_fraction": 0.05,
                 "left_debug_stop_at_approach": False, "left_debug_stop_at_cut_start": False,
                 "middle_cut_reverse_travel": False}   # 2026-12-08 lead: the top stop flag only when wanted
    assert rc.plan_parameters("top", start_fraction=0.5)["middle_cut_reverse_travel"] is True
    with pytest.raises(rc.CutError, match="approach is for the face cut only"):
        rc.plan_parameters("top", "approach")
    with pytest.raises(rc.CutError):
        rc.plan_parameters("top", entry="raised")
    with pytest.raises(rc.CutError):
        rc.plan_parameters("top", inward_mm=1.0)
    with pytest.raises(rc.CutError):
        rc.plan_parameters("face", start_fraction=0.5)


def test_top_cut_start_parameters():
    p = rc.plan_parameters("top", "cut-start")
    assert p["cut_pattern"] == "middle_only" and p["middle_seam_stop"] == "end"
    assert p["middle_debug_stop_at_cut_start"] is True
    assert p["left_debug_stop_at_approach"] is False and p["left_debug_stop_at_cut_start"] is False   # mutually exclusive
    assert p["middle_cut_reverse_travel"] is False and p["top_cut_min_cut_fraction"] == 0.05
    # --start-fraction (reversed travel from the left end) combines with the stop
    q = rc.plan_parameters("top", "cut-start", start_fraction=0.3)
    assert q["middle_cut_reverse_travel"] is True and q["middle_debug_stop_at_cut_start"] is True
    # the stop part of the set is exactly the left tool's top set
    for key, value in rc.lc.top_plan_params("cut-start").items():
        assert p[key] == value


@pytest.mark.parametrize("stop_at", ["none", "approach", "cut-start"])
def test_face_plans_do_not_send_the_top_stop_flag(stop_at):
    # an executor without the parameter refuses the whole atomic request: never send it unless needed
    assert "middle_debug_stop_at_cut_start" not in rc.plan_parameters("face", stop_at)


def test_only_the_top_cut_start_plan_sets_the_top_stop_flag():
    assert "middle_debug_stop_at_cut_start" not in rc.plan_parameters("top")
    assert "middle_debug_stop_at_cut_start" not in rc.plan_parameters("top", "none")
    assert rc.plan_parameters("top", "cut-start")["middle_debug_stop_at_cut_start"] is True


def test_plan_clears_a_stale_true_top_stop_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    ros = FakeRos(lambda p: _cut_start_tip(p), lambda tip: "full top plan ok")
    ros.params["middle_debug_stop_at_cut_start"] = True          # left over from an earlier top stop plan
    assert rc.cmd_plan(_plan_args(tmp_path, stop_at="none"), ros) == 0
    assert ros.calls[0]["middle_debug_stop_at_cut_start"] is False


def test_invalid_choices():
    for kwargs in ({"stop_at": "middle"}, {"entry": "diagonal"}):
        with pytest.raises(rc.CutError):
            rc.plan_parameters("face", **kwargs)
    with pytest.raises(rc.CutError):
        rc.plan_parameters("side")


def test_parser_top_cut_start():
    args = rc.build_parser().parse_args(["plan", "top", "--stop-at", "cut-start", "--start-fraction", "0.4"])
    assert (args.cut, args.stop_at, args.start_fraction) == ("top", "cut-start", 0.4)


def test_parser_choices():
    parser = rc.build_parser()
    args = parser.parse_args(["plan", "face", "--stop-at", "cut-start", "--entry", "raised", "--set", "a=1.5"])
    assert (args.cut, args.stop_at, args.entry, args.set) == ("face", "cut-start", "raised", ["a=1.5"])
    for bad in (["plan", "face", "--entry", "diagonal"], ["plan", "face", "--stop-at", "x"], ["plan", "side"]):
        with pytest.raises(SystemExit):
            parser.parse_args(bad)


def test_set_parameters():
    assert rc.user_set_parameters(["a=false", "b=0.5", "c=abc"]) == {"a": False, "b": 0.5, "c": "abc"}
    for bad in ("execution_enabled=true", "debug_motion_execution_enabled=true", "novalue"):
        with pytest.raises(rc.CutError):
            rc.user_set_parameters([bad])


# ------------------------------------------------------------------------------ execute preconditions
def make_plan(tmp_path, cut="face"):
    out = tmp_path / "right.json"
    out.write_text(CAPTURE.read_text())
    expected = rc.plan_parameters(cut)
    state = {"cut": cut, "stop_at": "none", "snapshot": str(out), "snapshot_sha256": rc.lc.file_sha256(out),
             "message": "m", "expected_params": expected}
    params = {"external_snapshot_file": str(out), **expected, "execution_enabled": False,
              "debug_motion_execution_enabled": False}
    return out, state, params


@pytest.mark.parametrize("cut", ["face", "top"])
def test_full_execute_preconditions_ok(tmp_path, cut):
    out, state, params = make_plan(tmp_path, cut)
    assert rc.check_full_execute_preconditions(state, params, "s")


def test_full_execute_refusals(tmp_path):
    out, state, params = make_plan(tmp_path)
    with pytest.raises(rc.CutError, match="no plan record"):
        rc.check_full_execute_preconditions(None, params, "s")
    with pytest.raises(rc.CutError, match="external_snapshot_file"):
        rc.check_full_execute_preconditions(state, dict(params, external_snapshot_file="/other.json"), "s")
    for key, value in (("left_debug_stop_at_approach", True), ("left_entry_mode", "lateral"),
                       ("cut_pattern", "middle_only")):
        with pytest.raises(rc.CutError, match=key):
            rc.check_full_execute_preconditions(state, dict(params, **{key: value}), "s")
    for flag in ("execution_enabled", "debug_motion_execution_enabled"):
        with pytest.raises(rc.CutError, match=flag):
            rc.check_full_execute_preconditions(state, dict(params, **{flag: True}), "s")
    with pytest.raises(rc.CutError, match="expected_params"):
        rc.check_full_execute_preconditions({**state, "expected_params": {}}, params, "s")
    out.write_text(out.read_text() + " ")
    with pytest.raises(rc.CutError, match="changed"):
        rc.check_full_execute_preconditions(state, params, "s")


def test_debug_plan_preconditions_are_the_left_tools(tmp_path):
    out, state, params = make_plan(tmp_path)
    state.update(stop_at="cut-start", entry="raised")
    good = {"external_snapshot_file": str(out), **rc.lc.plan_params_for("cut-start", "raised"),
            "execution_enabled": False, "debug_motion_execution_enabled": False}
    assert rc.lc.check_execute_preconditions(state, good, "s")
    with pytest.raises(rc.CutError):
        rc.lc.check_execute_preconditions(state, dict(good, left_debug_stop_at_approach=True), "s")


def test_retract_refused_after_top(tmp_path):
    state = tmp_path / "s.json"
    state.write_text(json.dumps({"cut": "top"}))
    with pytest.raises(rc.CutError, match="face cut"):
        rc.cmd_retract(type("A", (), {"state": str(state)})(), None)


def test_main_refuses_without_domain(monkeypatch, capsys):
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    assert rc.main(["disarm"]) == 2
    assert "ROS_DOMAIN_ID" in capsys.readouterr().err


def test_start_top_at_moves_seam_end_and_keeps_mtime(tmp_path):
    p = tmp_path / "conv.json"
    pt = lambda x, y: {"x": x, "y": y, "z": 0.0}
    doc = {"seam_start": pt(0.0, 0.0), "seam_end": pt(0.4, 0.0), "seam_center": pt(0.2, 0.0),
           "back_right": pt(0.4, 0.1), "front_right": pt(0.4, -0.1),
           "back_middle_right": pt(0.4, 0.05), "front_middle_right": pt(0.4, -0.05),
           rs.PROVENANCE_KEY: {}}
    p.write_text(json.dumps(doc))
    os.utime(p, (1000.0, 1000.0))
    rc.start_top_at(p, 0.75)
    out = json.loads(p.read_text())
    assert out["seam_end"]["x"] == pytest.approx(0.1)
    assert out["back_middle_right"] == pytest.approx({"x": 0.25, "y": 0.05, "z": 0.0})
    assert p.stat().st_mtime == pytest.approx(1000.0)


@pytest.mark.parametrize("bad", [0.0, 0.01, 0.96, 1.0])
def test_start_top_at_rejects_out_of_range(tmp_path, bad):
    p = tmp_path / "conv.json"
    p.write_text("{}")
    with pytest.raises(rc.CutError):
        rc.start_top_at(p, bad)


# ------------------------------------------------------------ top cut-start plan / execute / retract
class FakeRos:
    def __init__(self, source_tip_of, message_of, success=True):
        self.calls, self.message_of, self.tip_of, self.success = [], message_of, source_tip_of, success
        self.params = {}

    def hardware_identity(self):
        return "mock", "mock_components/GenericSystem"

    def set_parameter(self, name, value):
        self.params[name] = value

    def set_parameters(self, values):
        self.calls.append(dict(values))
        self.params.update(values)

    def get_parameters(self, node, names):
        return [self.params.get(n, "tool" if n == "tool_link" else None) for n in names]

    def trigger(self, service, timeout):
        tip = self.tip_of(self.params["external_snapshot_file"])
        self.fk = tip
        return type("R", (), {"success": self.success, "message": self.message_of(tip)})()

    def tool_pose(self, joints, link):
        return self.fk, None


def _message(tip):
    return ("x: Snapshot-relative middle_only CUT-START DEBUG plan [ompl_cartesian] (middle_debug_stop_at_cut_start): ok; "
            "final cut-start pose position=(%.4f, %.4f, %.4f) m, orientation xyzw=(0.0, 1.0, 0.0, 0.0) in base_link; "
            "final cut-start joints [deg] joint1=1.0, joint2=2.0, joint3=3.0, joint4=4.0, joint5=5.0, joint6=6.0; "
            "executing it requires BOTH" % tuple(tip))


def _cut_start_tip(path):
    top = rc.lc.lg.read_top_snapshot(path)
    return top["seam_start"] - 0.007 * top["normal"]       # 7 mm inside the top plane at the cut-start end


def _plan_args(tmp_path, **kw):
    base = dict(cut="top", stop_at="cut-start", entry=None, inward_mm=None, start_fraction=None, set=None,
                allow_stale=True, source=str(CAPTURE), calib=str(rs.DEFAULT_CALIBRATION), timeout=1.0,
                state=str(tmp_path / "state.json"), output=str(tmp_path / "right.json"))
    base.update(kw)
    return type("A", (), base)()


def test_plan_top_cut_start_converts_the_snapshot_and_records(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    args = _plan_args(tmp_path)
    ros = FakeRos(lambda p: _cut_start_tip(p), _message)
    assert rc.cmd_plan(args, ros) == 0
    out = json.loads((tmp_path / "right.json").read_text())
    assert rs.PROVENANCE_KEY in out                           # the right-frame conversion (rotate_180) ran for the top plan
    # the executor was pointed at the CONVERTED file, with the top cut-start set in ONE request
    assert ros.calls == [dict(rc.plan_parameters("top", "cut-start"))]
    assert ros.params["external_snapshot_file"] == str(tmp_path / "right.json")
    record = json.loads((tmp_path / "state.json").read_text())
    assert (record["cut"], record["stop_at"], record["snapshot"]) == ("top", "cut-start", str(tmp_path / "right.json"))
    assert record["expected_params"] == rc.plan_parameters("top", "cut-start")
    assert record["right_arm_single"] is True and record["reverse_travel"] is False
    assert record["stop_report"]["depth_mm"] == pytest.approx(7.0, abs=0.2) and abs(record["stop_report"]["along_mm"]) < 0.5
    assert "TOP CUT-START" in capsys.readouterr().out


def test_plan_top_cut_start_with_start_fraction_is_reversed(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")

    def tip_of(path):                                       # reversed travel: the cut starts at the (moved) seam_end
        top = rc.lc.lg.read_top_snapshot(path)
        return top["seam_end"] - 0.007 * top["normal"]
    ros = FakeRos(tip_of, _message)
    assert rc.cmd_plan(_plan_args(tmp_path, start_fraction=0.3), ros) == 0
    record = json.loads((tmp_path / "state.json").read_text())
    assert record["reverse_travel"] is True and record["expected_params"]["middle_cut_reverse_travel"] is True
    assert abs(record["stop_report"]["along_mm"]) < 0.5 and record["stop_report"]["reverse"] is True


def test_plan_top_approach_is_refused_before_anything_happens(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    ros = FakeRos(lambda p: _cut_start_tip(p), _message)
    with pytest.raises(rc.CutError, match="approach is for the face cut only"):
        rc.cmd_plan(_plan_args(tmp_path, stop_at="approach"), ros)
    assert ros.calls == [] and not (tmp_path / "right.json").exists()


def test_plan_top_full_cut_is_unchanged_and_does_not_send_the_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    ros = FakeRos(lambda p: _cut_start_tip(p), lambda tip: "full top plan ok")
    assert rc.cmd_plan(_plan_args(tmp_path, stop_at="none"), ros) == 0
    assert "middle_debug_stop_at_cut_start" not in ros.calls[0] and ros.calls[0]["cut_pattern"] == "middle_only"
    record = json.loads((tmp_path / "state.json").read_text())
    assert record["stop_at"] == "none" and record["cut"] == "top"


def test_execute_routes_a_top_cut_start_plan_through_the_checked_debug_path(tmp_path, monkeypatch):
    state = tmp_path / "s.json"
    state.write_text(json.dumps({"cut": "top", "stop_at": "cut-start"}))
    monkeypatch.setattr(rc.lc, "cmd_execute", lambda args, ros: "left tool execute")
    assert rc.cmd_execute(type("A", (), {"state": str(state)})(), None) == "left tool execute"


class _Sentinel(Exception):
    pass


def test_retract_after_a_top_cut_start_stop_goes_to_the_shared_retract(tmp_path):
    class Ros:
        def hardware_identity(self):
            raise _Sentinel
    state = tmp_path / "s.json"
    state.write_text(json.dumps({"cut": "top", "stop_at": "cut-start"}))
    with pytest.raises(_Sentinel):                           # got past the refusal into lc.cmd_retract
        rc.cmd_retract(type("A", (), {"state": str(state)})(), Ros())
    state.write_text(json.dumps({"cut": "top", "stop_at": "none"}))
    with pytest.raises(rc.CutError, match="full top cut"):    # a FULL top cut still has no retract
        rc.cmd_retract(type("A", (), {"state": str(state)})(), Ros())
    state.write_text(json.dumps({"cut": "face", "stop_at": "cut-start"}))
    with pytest.raises(_Sentinel):                           # the face retract is unchanged
        rc.cmd_retract(type("A", (), {"state": str(state)})(), Ros())


def test_top_retract_geometry_is_the_shared_one(tmp_path):
    out = tmp_path / "right.json"
    rs.convert_file(str(CAPTURE), str(out), str(rs.DEFAULT_CALIBRATION), allow_stale=True)
    top = rc.lc.lg.read_top_snapshot(out)
    state = {"cut": "top", "stop_at": "cut-start", "snapshot": str(out), "snapshot_sha256": rc.lc.file_sha256(out),
             "reverse_travel": False, "end_state": {f"joint{i}": 0.1 * i for i in range(1, 7)}}
    tip = top["seam_start"] - 0.007 * top["normal"]
    wp, up = rc.lc.check_top_retract_preconditions(state, str(out), "s", tip, top, 60.0, dict(state["end_state"]))
    assert (wp - tip) @ top["normal"] == pytest.approx(0.06) and up[2] > 0.5
