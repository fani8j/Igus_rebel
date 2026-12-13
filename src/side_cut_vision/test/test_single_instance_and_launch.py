"""Single-instance guard decision and the probe launch's blade-tip default (no ROS, no processes)."""
import importlib.util
import os

from side_cut_vision import probe_node
from side_cut_vision.probe_node import build_parser, duplicate_probe

LAUNCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "launch", "side_cut_probe.launch.py")


def test_duplicate_probe_decision():
    me = ("side_cut_probe", "/")
    other = ("other", "/")
    assert not duplicate_probe([], "side_cut_probe", "/")
    assert not duplicate_probe([me, other], "side_cut_probe", "/")            # only our own entry
    assert duplicate_probe([me, other, me], "side_cut_probe", "/")            # a second one
    assert not duplicate_probe([me, ("side_cut_probe", "/other_ns")], "side_cut_probe", "/")
    assert duplicate_probe([("side_cut_probe", "/x"), ("side_cut_probe", "x")], "side_cut_probe", "/x")


def test_duplicate_check_arg_default():
    assert build_parser().parse_args(["--camera-domain-id", "-1"]).duplicate_check_s == 2.0
    assert probe_node.main(["--camera-domain-id", "-1", "--duplicate-check-s", "-1"]) == 2


def _load_launch(monkeypatch):
    spec = importlib.util.spec_from_file_location("side_cut_probe_launch", LAUNCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "get_package_prefix", lambda name: "/nonexistent")
    return mod


def _defaults(mod):
    from launch.actions import DeclareLaunchArgument
    out = {}
    for a in mod.generate_launch_description().entities:
        if isinstance(a, DeclareLaunchArgument):
            out[a.name] = "".join(t.text for t in a.default_value) if a.default_value else None
    return out


def test_left_blade_tip_default_is_calibration_when_present(monkeypatch, tmp_path):
    mod = _load_launch(monkeypatch)
    f = tmp_path / "left_blade_tip.yaml"
    f.write_text("x: 1\n")
    monkeypatch.setattr(mod, "LEFT_BLADE_TIP", str(f))
    d = _defaults(mod)
    assert d["left_blade_tip"] == str(f)
    assert d["right_blade_tip"] == ""


def test_left_blade_tip_default_empty_when_missing(monkeypatch, tmp_path):
    mod = _load_launch(monkeypatch)
    monkeypatch.setattr(mod, "LEFT_BLADE_TIP", str(tmp_path / "missing.yaml"))
    assert _defaults(mod)["left_blade_tip"] == ""


def test_blade_tip_constant_points_at_the_calibration(monkeypatch):
    assert _load_launch(monkeypatch).LEFT_BLADE_TIP.endswith(
        "side_cut_camera_align_20261021/blade_tip_contact_20261115/left_blade_tip.yaml")


def _cmd(mod, **cfg):
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
    c = LaunchContext()
    ld = mod.generate_launch_description()
    vals = {a.name: ("".join(t.text for t in a.default_value) if a.default_value else "")
            for a in ld.entities if isinstance(a, DeclareLaunchArgument)}
    vals.update({"camera_domain_id": "11"}, **cfg)
    c.launch_configurations.update(vals)
    op = [e for e in ld.entities if isinstance(e, OpaqueFunction)][0]
    ep = op.execute(c)[0]
    assert isinstance(ep, ExecuteProcess)
    return ["".join(sub.perform(c) for sub in part) for part in ep.cmd]


def test_probe_launch_default_cmd_has_no_single_arm_flags(monkeypatch):
    cmd = _cmd(_load_launch(monkeypatch))
    assert "--always-live" not in cmd and "--arm-prefix" not in cmd
    assert cmd[cmd.index("--world-frame") + 1] == "world"


def test_probe_launch_single_arm_flags(monkeypatch):
    cmd = _cmd(_load_launch(monkeypatch), always_live="true", world_frame="base_link", arm_prefix="")
    assert "--always-live" in cmd
    assert cmd[cmd.index("--world-frame") + 1] == "base_link"
    assert cmd[cmd.index("--arm-prefix") + 1] == ""
