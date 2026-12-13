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
