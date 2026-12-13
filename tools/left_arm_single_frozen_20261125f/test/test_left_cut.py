import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import left_cut as lc  # noqa: E402
import left_geometry as lg  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SNAPSHOT = REPO / "scan_results/cleanup_mock_20261110/variants/live.json"


def urdf(plugin, ip=None):
    param = f'<param name="robot_ip">{ip}</param>' if ip else ""
    return (f'<robot name="r"><ros2_control name="x" type="system"><hardware><plugin>{plugin}</plugin>'
            f'{param}</hardware></ros2_control></robot>')


def test_parse_hardware():
    assert lc.parse_hardware(urdf("mock_components/GenericSystem")) == ("mock_components/GenericSystem", None)
    assert lc.parse_hardware(urdf("Igus/Rebel", "192.168.3.11")) == ("Igus/Rebel", "192.168.3.11")
    for bad in ("<robot/>", "not xml"):
        with pytest.raises(lc.CutError):
            lc.parse_hardware(bad)


def test_identity_gate_left_only():
    assert lc.identity_verdict("mock_components/GenericSystem", None, ["mock_components/GenericSystem"])[0] == "mock"
    assert lc.identity_verdict("Igus/Rebel", "192.168.3.11", ["Igus/Rebel"])[0] == "real"
    for ip in ("192.168.3.12", "192.168.50.133", None, "192.168.3.110", "192.168.3.1", " 192.168.3.11x"):
        with pytest.raises(lc.CutError, match="REFUSED"):
            lc.identity_verdict("Igus/Rebel", ip, ["Igus/Rebel"])
    with pytest.raises(lc.CutError, match="REFUSED"):
        lc.identity_verdict("gz_ros2_control/GazeboSimSystem", None)
    with pytest.raises(lc.CutError, match="do not match"):
        lc.identity_verdict("mock_components/GenericSystem", None, ["Igus/Rebel"])
    with pytest.raises(lc.CutError, match="do not match"):
        lc.identity_verdict("Igus/Rebel", "192.168.3.11", ["Igus/Rebel", "mock_components/GenericSystem"])


def make_state(tmp_path, **extra):
    snap = tmp_path / "snap.json"
    snap.write_text(SNAPSHOT.read_text())
    state = {"snapshot": str(snap), "snapshot_sha256": lc.file_sha256(snap), "message": "m"}
    state.update(extra)
    params = {"external_snapshot_file": str(snap), "cut_pattern": "left_only",
              "left_debug_stop_at_approach": True, "left_debug_stop_at_cut_start": False, "left_entry_mode": "lateral",
              "execution_enabled": False,
              "debug_motion_execution_enabled": False}
    return snap, state, params


def test_execute_preconditions_ok(tmp_path):
    snap, state, params = make_state(tmp_path)
    assert lc.check_execute_preconditions(state, params, "s.json")


def test_execute_refusals(tmp_path):
    snap, state, params = make_state(tmp_path)
    with pytest.raises(lc.CutError, match="no plan record"):
        lc.check_execute_preconditions(None, params, "s.json")
    other = dict(params, external_snapshot_file="/tmp/other.json")
    with pytest.raises(lc.CutError, match="external_snapshot_file"):
        lc.check_execute_preconditions(state, other, "s.json")
    for key, bad in (("cut_pattern", "t_cut"), ("left_debug_stop_at_approach", False)):
        with pytest.raises(lc.CutError, match=key):
            lc.check_execute_preconditions(state, dict(params, **{key: bad}), "s.json")
    for flag in lc.EXEC_FLAGS:                       # already armed, or unreadable
        for bad in (True, None):
            with pytest.raises(lc.CutError, match=flag):
                lc.check_execute_preconditions(state, dict(params, **{flag: bad}), "s.json")
    snap.write_text(snap.read_text() + " ")          # snapshot changed after the plan
    with pytest.raises(lc.CutError, match="changed after the plan"):
        lc.check_execute_preconditions(state, params, "s.json")
    snap.unlink()
    with pytest.raises(lc.CutError, match="missing"):
        lc.check_execute_preconditions(state, params, "s.json")


def test_state_file_roundtrip(tmp_path):
    assert lc.read_state(tmp_path / "none.json") is None
    p = tmp_path / "s.json"
    p.write_text("{not json")
    with pytest.raises(lc.CutError):
        lc.read_state(p)
    p.write_text(json.dumps({"a": 1}))
    assert lc.read_state(p) == {"a": 1}
    assert lc.DEFAULT_STATE.endswith("left_arm_single/plan_state.json")


def test_retract_preconditions(tmp_path):
    snap, state, params = make_state(tmp_path)
    pts, normal = lg.read_snapshot(snap)
    f = lg.left_face_frame(pts, normal)
    tip = f["S"] + 0.0165 * f["outward"] - 0.0075 * f["normal"]
    wp, out = lc.check_retract_preconditions(state, str(snap), "s.json", tip, pts, normal, 80.0)
    assert np.allclose(wp, tip + 0.08 * f["outward"]) and np.allclose(out, f["outward"])
    with pytest.raises(lc.CutError, match="not at the left side cut"):
        lc.check_retract_preconditions(state, str(snap), "s.json", tip + 0.5 * f["outward"], pts, normal, 80.0)
    with pytest.raises(lc.CutError, match="INSIDE"):
        lc.check_retract_preconditions(state, str(snap), "s.json", f["S"] - 0.05 * f["outward"], pts, normal, 80.0)
    with pytest.raises(lc.CutError, match="outside"):
        lc.check_retract_preconditions(state, str(snap), "s.json", tip, pts, normal, 500.0)
    with pytest.raises(lc.CutError, match="no plan record"):
        lc.check_retract_preconditions(None, str(snap), "s.json", tip, pts, normal, 80.0)


def test_joint_error():
    assert lc.joint_error({"a": 1.0, "b": 2.0}, {"a": 1.001, "b": 1.99, "c": 0}) == pytest.approx(0.01)
    assert lc.joint_error({"a": 1.0}, {}) == math.inf


def test_requires_explicit_domain(monkeypatch, capsys):
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    assert lc.main(["disarm"]) == 2
    assert "ROS_DOMAIN_ID is not set" in capsys.readouterr().err


def test_parser_has_no_way_to_set_execution_flags_in_plan():
    args = lc.build_parser().parse_args(["plan", "--set", "left_cut_extend_to_corners=false"])
    assert args.set == ["left_cut_extend_to_corners=false"]
    assert lc.PLAN_PARAMS == {"cut_pattern": "left_only", "left_debug_stop_at_approach": True}


MESSAGE = ("external snapshot /x.json: Snapshot-relative left_only APPROACH-ONLY DEBUG plan [ompl_cartesian]: ... "
           "final hover pose position=(0.4697, 0.0231, 0.0532) m, orientation xyzw=(0.3607, 0.5922, -0.3751, 0.6152) "
           "in base_link; final hover joints [deg] joint1=30.8, joint2=93.5, joint3=18.8, joint4=-62.9, joint5=82.7, "
           "joint6=111.4 (the verified varying hover branch); executing it requires BOTH ...")


def test_parse_approach_message():
    a = lc.parse_approach_message(MESSAGE)
    assert a["position"] == [0.4697, 0.0231, 0.0532] and a["frame"] == "base_link"
    assert a["quat_xyzw"] == [0.3607, 0.5922, -0.3751, 0.6152]
    assert list(a["joints_rad"]) == [f"joint{i}" for i in range(1, 7)]
    assert a["joints_rad"]["joint4"] == pytest.approx(math.radians(-62.9))
    for bad in ("", "no block here", MESSAGE.replace("joint6=111.4", ""), MESSAGE.replace("in base_link;", "in world;"),
                MESSAGE.replace("0.0532", "nan")):
        with pytest.raises(lc.CutError):
            lc.parse_approach_message(bad)


def test_stop_at_parameters_and_identity_gate(tmp_path):
    assert lc.plan_params_for("approach") == {"cut_pattern": "left_only", "left_debug_stop_at_approach": True,
                                              "left_debug_stop_at_cut_start": False, "left_entry_mode": "lateral"}
    assert lc.plan_params_for("cut-start", "diagonal") == {"cut_pattern": "left_only", "left_debug_stop_at_approach": False,
                                                           "left_debug_stop_at_cut_start": True, "left_entry_mode": "diagonal"}
    with pytest.raises(lc.CutError):
        lc.plan_params_for("approach", "sideways")
    with pytest.raises(lc.CutError):
        lc.plan_params_for("middle")
    snap, state, params = make_state(tmp_path, stop_at="cut-start")
    cut = dict(params, left_debug_stop_at_approach=False, left_debug_stop_at_cut_start=True)
    snap2, diag_state, params2 = make_state(tmp_path, stop_at="approach", entry="diagonal")
    assert lc.check_execute_preconditions(diag_state, dict(params2, left_entry_mode="diagonal"), "s.json")
    with pytest.raises(lc.CutError, match="left_entry_mode"):                    # the identity gate checks the entry mode
        lc.check_execute_preconditions(diag_state, params2, "s.json")
    assert lc.check_execute_preconditions(state, cut, "s.json")                  # a cut-start record needs the cut-start flag
    with pytest.raises(lc.CutError, match="recorded cut-start plan"):
        lc.check_execute_preconditions(state, params, "s.json")                  # executor still holds an approach plan
    snap, appr, params = make_state(tmp_path)                                    # a record without stop_at = approach
    with pytest.raises(lc.CutError, match="recorded approach plan"):
        lc.check_execute_preconditions(appr, cut, "s.json")                      # and not a cut-start executor
    both = dict(params, left_debug_stop_at_cut_start=True)
    with pytest.raises(lc.CutError):
        lc.check_execute_preconditions(appr, both, "s.json")


def test_parse_cut_start_message():
    msg = ("x; final cut-start pose position=(0.5, -0.04, 0.06) m, orientation xyzw=(0.4, 0.5, -0.3, 0.6) in base_link; "
           "final cut-start joints [deg] joint1=23.5, joint2=92.9, joint3=15.5, joint4=-62.5, joint5=77.7, joint6=109.8; z")
    out = lc.parse_approach_message(msg)
    assert out["position"] == [0.5, -0.04, 0.06] and len(out["joints_rad"]) == 6 and out["frame"] == "base_link"


def test_plan_stop_at_option():
    parser = lc.build_parser()
    assert parser.parse_args(["plan"]).stop_at == "approach"
    assert parser.parse_args(["plan", "--stop-at", "cut-start"]).stop_at == "cut-start"
    with pytest.raises(SystemExit):
        parser.parse_args(["plan", "--stop-at", "finish"])


def test_entry_option_and_summary():
    parser = lc.build_parser()
    assert parser.parse_args(["plan"]).entry == "lateral"
    assert parser.parse_args(["plan", "--entry", "diagonal", "--stop-at", "cut-start"]).entry == "diagonal"
    with pytest.raises(SystemExit):
        parser.parse_args(["plan", "--entry", "curved"])
    msg = "x; left_entry_mode diagonal: hover 20.0 mm above the top edge plane, entry stroke 65.1 mm long at 25.0 deg below horizontal, in the blade plane"
    assert lc.parse_entry_summary(msg) == "hover 20.0 mm above the top edge plane, entry stroke 65.1 mm at 25.0 deg below horizontal"
    assert lc.parse_entry_summary("lateral plan") == ""


# ------------------------------------------------------------------ TOP cut, stop at the cut start (2026-12-08)
TOP_MESSAGE = ("external snapshot /x.json: Snapshot-relative middle_only CUT-START DEBUG plan [ompl_cartesian] "
               "(middle_debug_stop_at_cut_start): the full top cut was planned and validated (cut_fraction=100 % of the seam), "
               "its markers/targets are published to RViz, but ONLY the motion up to and including the penetration is "
               "retained; STOP REPORT: tip depth below the detected top plane 7.0 mm, position along the seam 0.1 mm from "
               "seam_start; final cut-start pose position=(0.3921, 0.0185, 0.0526) m, orientation xyzw=(0.0, 1.0, 0.0, 0.0) "
               "in base_link; final cut-start joints [deg] joint1=2.9, joint2=60.0, joint3=40.0, joint4=-10.0, joint5=70.0, "
               "joint6=5.0; executing it requires BOTH execution_enabled=true AND debug_motion_execution_enabled=true")


def top_state(tmp_path, reverse=False, **extra):
    snap = tmp_path / "snap.json"
    snap.write_text(SNAPSHOT.read_text())
    params = lc.top_plan_params("cut-start", reverse)
    state = {"cut": "top", "stop_at": "cut-start", "snapshot": str(snap), "snapshot_sha256": lc.file_sha256(snap),
             "message": "m", "expected_params": params, "reverse_travel": reverse}
    state.update(extra)
    current = {"external_snapshot_file": str(snap), **params, "execution_enabled": False,
               "debug_motion_execution_enabled": False}
    return snap, state, current


def test_top_plan_params():
    p = lc.top_plan_params("cut-start")
    assert p == {"cut_pattern": "middle_only", "middle_seam_stop": "end", "left_debug_stop_at_approach": False,
                 "left_debug_stop_at_cut_start": False, "middle_debug_stop_at_cut_start": True,
                 "middle_cut_reverse_travel": False}
    assert lc.top_plan_params("cut-start", reverse_travel=True)["middle_cut_reverse_travel"] is True
    with pytest.raises(lc.CutError, match="cut-start only"):
        lc.top_plan_params("approach")
    # the face plan parameters are unchanged
    assert lc.plan_params_for("cut-start") == {"cut_pattern": "left_only", "left_debug_stop_at_approach": False,
                                               "left_debug_stop_at_cut_start": True, "left_entry_mode": "lateral"}


def test_top_message_parses_like_the_face_cut_start_message():
    out = lc.parse_approach_message(TOP_MESSAGE)
    assert out["position"] == [0.3921, 0.0185, 0.0526] and out["frame"] == "base_link"
    assert out["quat_xyzw"] == [0.0, 1.0, 0.0, 0.0]
    assert out["joints_rad"]["joint5"] == pytest.approx(math.radians(70.0)) and len(out["joints_rad"]) == 6


def test_top_parser_option():
    parser = lc.build_parser()
    assert parser.parse_args(["plan"]).cut == "face"
    args = parser.parse_args(["plan", "--cut", "top", "--stop-at", "cut-start"])
    assert (args.cut, args.stop_at) == ("top", "cut-start")
    with pytest.raises(SystemExit):
        parser.parse_args(["plan", "--cut", "side"])


class FakeRos:
    """Just enough of lc.Ros for cmd_plan_top: records the calls, answers with canned values."""
    def __init__(self, snapshot, message, success=True):
        self.snapshot, self.message, self.success = snapshot, message, success
        self.set_calls, self.triggered = [], []

    def hardware_identity(self):
        return "mock", "mock_components/GenericSystem"

    def set_parameter(self, name, value):
        self.set_calls.append({name: value})

    def set_parameters(self, values):
        self.set_calls.append(dict(values))

    def get_parameters(self, node, names):
        return [self.snapshot if n == "external_snapshot_file" else "tool" if n == "tool_link" else None for n in names]

    def trigger(self, service, timeout):
        self.triggered.append(service)
        return type("R", (), {"success": self.success, "message": self.message})()

    def tool_pose(self, joints, link):
        return np.array(self.fk), None


def top_args(tmp_path, snap, **kw):
    base = dict(cut="top", stop_at="cut-start", full=False, level=None, window=None, entry="lateral", snapshot=None,
                timeout=1.0, set=None, state=str(tmp_path / "plan_state.json"))
    base.update(kw)
    return type("A", (), base)()


def message_for(tip, depth_ok=True):
    return TOP_MESSAGE.replace("position=(0.3921, 0.0185, 0.0526)", "position=(%.4f, %.4f, %.4f)" % tuple(tip))


def test_cmd_plan_top_records_and_prints(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    snap, state, _ = top_state(tmp_path)
    top = lg.read_top_snapshot(snap)
    tip = np.round(top["seam_start"] - 0.007 * top["normal"], 4)       # 7 mm inside the top plane at the cut-start end
    ros = FakeRos(str(snap), message_for(tip))
    ros.fk = tip
    assert lc.cmd_plan_top(top_args(tmp_path, snap), ros) == 0
    # ONE atomic parameter request: the top set (stop flag true, left flags false), then plan_h_cut
    assert ros.set_calls == [lc.top_plan_params("cut-start")]
    assert ros.triggered == ["/box_h_cut_executor/plan_h_cut"]
    record = json.loads((tmp_path / "plan_state.json").read_text())
    assert record["cut"] == "top" and record["stop_at"] == "cut-start"
    assert record["expected_params"] == lc.top_plan_params("cut-start")
    assert record["stop_report"]["depth_mm"] == pytest.approx(7.0, abs=0.2)
    assert abs(record["stop_report"]["along_mm"]) < 0.5 and record["stop_report"]["lateral_mm"] < 0.5
    out = capsys.readouterr().out
    assert "TOP CUT-START" in out and "depth below the model top plane" in out and "contact allowance" in out


def test_cmd_plan_top_refusals(tmp_path, monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    snap, state, _ = top_state(tmp_path)
    top = lg.read_top_snapshot(snap)
    tip = np.round(top["seam_start"] - 0.007 * top["normal"], 4)
    for kw, match in (({"stop_at": "approach"}, "cut-start"), ({"full": True}, "face cut"), ({"level": 30.0}, "face cut"),
                      ({"entry": "diagonal"}, "face cut only"), ({"set": ["execution_enabled=true"]}, "execution flags")):
        ros = FakeRos(str(snap), message_for(tip))
        ros.fk = tip
        with pytest.raises(lc.CutError, match=match):
            lc.cmd_plan_top(top_args(tmp_path, snap, **kw), ros)
        assert ros.triggered == []                         # nothing planned
    # the executor answered with something that is not the top debug plan: not recorded
    ros = FakeRos(str(snap), "external snapshot x: Snapshot-relative middle_only dry-run plan [ompl_cartesian] published")
    ros.fk = tip
    with pytest.raises(lc.CutError, match="not the top cut-start debug plan"):
        lc.cmd_plan_top(top_args(tmp_path, snap), ros)
    assert not (tmp_path / "plan_state.json").exists()
    # FK of the message's own joints disagrees with its pose
    ros = FakeRos(str(snap), message_for(tip))
    ros.fk = tip + np.array([0.01, 0, 0])
    with pytest.raises(lc.CutError, match="FK"):
        lc.cmd_plan_top(top_args(tmp_path, snap), ros)
    # tip above the plane / far from the cut-start end: not recorded
    for bad in (top["seam_start"] + 0.02 * top["normal"], top["seam_start"] - 0.007 * top["normal"] + 0.08 * (top["seam_end"] - top["seam_start"])):
        bad = np.round(bad, 4)
        ros = FakeRos(str(snap), message_for(bad))
        ros.fk = bad
        with pytest.raises(lc.CutError, match="not recording"):
            lc.cmd_plan_top(top_args(tmp_path, snap), ros)
    # the executor refused the plan: exit code 1, no record
    ros = FakeRos(str(snap), "refused", success=False)
    ros.fk = tip
    assert lc.cmd_plan_top(top_args(tmp_path, snap), ros) == 1
    assert not (tmp_path / "plan_state.json").exists()


def test_top_execute_preconditions(tmp_path):
    snap, state, params = top_state(tmp_path)
    assert lc.check_execute_preconditions(state, params, "s.json")
    for key, bad in (("cut_pattern", "left_only"), ("middle_debug_stop_at_cut_start", False),
                     ("left_debug_stop_at_cut_start", True), ("left_debug_stop_at_approach", True),
                     ("middle_cut_reverse_travel", True)):
        with pytest.raises(lc.CutError, match=key):
            lc.check_execute_preconditions(state, dict(params, **{key: bad}), "s.json")
    for flag in lc.EXEC_FLAGS:
        for bad in (True, None):
            with pytest.raises(lc.CutError, match=flag):
                lc.check_execute_preconditions(state, dict(params, **{flag: bad}), "s.json")
    with pytest.raises(lc.CutError, match="expected_params"):
        lc.check_execute_preconditions(dict(state, expected_params={}), params, "s.json")
    with pytest.raises(lc.CutError, match="does not carry"):
        lc.check_execute_preconditions(
            dict(state, expected_params=dict(state["expected_params"], middle_debug_stop_at_cut_start=False)), params, "s.json")
    with pytest.raises(lc.CutError, match="cut-start stop"):
        lc.check_execute_preconditions(dict(state, stop_at="approach"), params, "s.json")
    with pytest.raises(lc.CutError, match="external_snapshot_file"):
        lc.check_execute_preconditions(state, dict(params, external_snapshot_file="/other.json"), "s.json")
    snap.write_text(snap.read_text() + " ")
    with pytest.raises(lc.CutError, match="changed after the plan"):
        lc.check_execute_preconditions(state, params, "s.json")


def test_top_stop_report_geometry():
    n = np.array([0.0, 0.0, 1.0])
    a, b = np.array([0.40, 0.0, 0.06]), np.array([0.40, -0.40, 0.06])
    rep = lg.top_stop_report(a + np.array([0.0, -0.025, -0.007]) + np.array([0.003, 0.0, 0.0]), a, b, n)
    assert rep["depth_mm"] == pytest.approx(7.0) and rep["along_mm"] == pytest.approx(25.0)
    assert rep["lateral_mm"] == pytest.approx(3.0) and rep["length_mm"] == pytest.approx(400.0)
    assert rep["seam_line_mm"] == pytest.approx(np.hypot(3.0, 7.0))
    # reversed travel: the cut starts at seam_end
    rev = lg.top_stop_report(b + np.array([0.0, 0.025, -0.007]), a, b, n, reverse=True)
    assert rev["along_mm"] == pytest.approx(25.0) and rev["depth_mm"] == pytest.approx(7.0)
    assert "below the top plane" in lg.format_top_report(rep) and "reversed" in lg.format_top_report(rev)


def test_top_retract_preconditions(tmp_path):
    snap, state, _ = top_state(tmp_path)
    J = dict(state.get("end_state") or {f"joint{i}": 0.1 * i for i in range(1, 7)})
    state = {**state, "end_state": J}                                     # the recorded stop joints
    top = lg.read_top_snapshot(snap)
    n = top["normal"]
    tip = top["seam_start"] - 0.007 * n + 0.1 * (top["seam_end"] - top["seam_start"])
    wp, up = lc.check_top_retract_preconditions(state, str(snap), "s.json", tip, top, 80.0, J)
    assert np.allclose(wp, tip + 0.08 * n) and np.allclose(up, n)           # straight up along the TOP NORMAL
    assert (wp - tip) @ n == pytest.approx(0.08)
    with pytest.raises(lc.CutError, match="not at the top cut"):            # far from the seam line
        lc.check_top_retract_preconditions(state, str(snap), "s.json", tip + 0.2 * np.array([1.0, 0, 0]), top, 80.0, J)
    with pytest.raises(lc.CutError, match="BELOW the model top plane"):     # deeper than 30 mm
        lc.check_top_retract_preconditions(state, str(snap), "s.json", top["seam_start"] - 0.035 * n, top, 80.0, J)
    with pytest.raises(lc.CutError, match="outside its extent"):            # beyond the seam end
        lc.check_top_retract_preconditions(
            state, str(snap), "s.json", top["seam_end"] + 0.2 * (top["seam_end"] - top["seam_start"]) / np.linalg.norm(top["seam_end"] - top["seam_start"]), top, 80.0, J)
    with pytest.raises(lc.CutError, match="outside"):                       # distance range
        lc.check_top_retract_preconditions(state, str(snap), "s.json", tip, top, 500.0, J)
    with pytest.raises(lc.CutError, match="no plan record"):
        lc.check_top_retract_preconditions(None, str(snap), "s.json", tip, top, 80.0, J)
    with pytest.raises(lc.CutError, match="external_snapshot_file"):
        lc.check_top_retract_preconditions(state, "/other.json", "s.json", tip, top, 80.0, J)
    # a normal that does not point up is refused
    # lead 2026-12-08: the arm must still be on the recorded stop joints (2 deg)
    moved = dict(J); first = next(iter(moved)); moved[first] += 0.05
    with pytest.raises(lc.CutError, match="away from the recorded top cut-start"):
        lc.check_top_retract_preconditions(state, str(snap), "s.json", tip, top, 80.0, moved)
    with pytest.raises(lc.CutError, match="no recorded stop joints"):
        lc.check_top_retract_preconditions(state, str(snap), "s.json", tip, top, 80.0)
    flat = dict(top, normal=np.array([1.0, 0.0, 0.0]))
    with pytest.raises(lc.CutError, match="does not point up"):
        lc.check_top_retract_preconditions(state, str(snap), "s.json", tip, flat, 80.0, J)


def test_top_retract_reversed_uses_the_other_end(tmp_path):
    snap, state, _ = top_state(tmp_path, reverse=True)
    J = dict(state.get("end_state") or {f"joint{i}": 0.1 * i for i in range(1, 7)})
    state = {**state, "end_state": J}
    top = lg.read_top_snapshot(snap)
    tip = top["seam_end"] - 0.007 * top["normal"]                        # cut starts at seam_end when reversed
    wp, _ = lc.check_top_retract_preconditions(state, str(snap), "s.json", tip, top, 30.0, J)
    assert (wp - tip) @ top["normal"] == pytest.approx(0.03)


def test_middle_stop_flag_reads_true_false_and_tolerates_old_executors():
    class R:
        def __init__(self, value=None, exc=None):
            self.value, self.exc = value, exc

        def get_parameters(self, node, names):
            if self.exc:
                raise self.exc
            return self.value
    assert lc.middle_stop_flag(R([True])) is True
    assert lc.middle_stop_flag(R([False])) is False
    assert lc.middle_stop_flag(R([None])) is None          # parameter not set
    assert lc.middle_stop_flag(R([])) is None              # executor without the parameter (undeclared)
    assert lc.middle_stop_flag(R(exc=lc.CutError("no service"))) is None
