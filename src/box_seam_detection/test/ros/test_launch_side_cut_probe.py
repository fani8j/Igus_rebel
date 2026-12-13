"""box_seam_detection.launch.py: the side-cut probe include (launch description evaluated, no process started)."""
import importlib.util
import os
from pathlib import Path

import pytest

pytest.importorskip("launch_ros")
from launch import LaunchContext  # noqa: E402
from launch.actions import (GroupAction, IncludeLaunchDescription, LogInfo,  # noqa: E402
                            SetEnvironmentVariable)
from launch_ros.actions import Node  # noqa: E402

_PATH = Path(__file__).resolve().parents[2] / "launch" / "box_seam_detection.launch.py"
_spec = importlib.util.spec_from_file_location("box_seam_detection_launch", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


@pytest.fixture(autouse=True)
def fake_packages(monkeypatch, tmp_path):
    (tmp_path / "launch").mkdir()
    (tmp_path / "launch" / "side_cut_probe.launch.py").write_text("")
    monkeypatch.setattr(mod, "get_package_share_directory", lambda name: str(tmp_path))
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)


def ctx(**kw):
    c = LaunchContext()
    cfg = {"run_side_cut_probe": "true", "robot_domain_id": "auto", "robot_localhost_only": "",
           "probe_arms": "left,right", "probe_left_blade_tip": "__default__", "probe_live_rate_hz": "",
           "probe_setup": "dual"}
    cfg.update(kw)
    c.launch_configurations.update(cfg)
    return c


def group_parts(actions):
    assert len(actions) == 1 and isinstance(actions[0], GroupAction)
    sub = actions[0].get_sub_entities()
    envs = {}
    for e in sub:
        if isinstance(e, SetEnvironmentVariable):
            envs[e.name[0].text] = e.value[0].text
    inc = [e for e in sub if isinstance(e, IncludeLaunchDescription)]
    assert len(inc) == 1
    args = {k: "".join(t.text for t in v) if isinstance(v, (list, tuple)) else str(v)
            for k, v in inc[0].launch_arguments}
    logs = [e for e in sub if isinstance(e, LogInfo)]
    return envs, args, logs


def test_false_gives_nothing():
    assert mod.side_cut_probe_actions(ctx(run_side_cut_probe="false")) == []


def test_own_domain_11_auto_goes_to_12(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "11")
    envs, args, logs = group_parts(mod.side_cut_probe_actions(ctx()))
    assert envs == {"ROS_DOMAIN_ID": "12"}
    assert args["camera_domain_id"] == "11" and args["arms"] == "left,right"
    assert "left_blade_tip" not in args and "live_rate_hz" not in args
    assert len(logs) == 1


def test_auto_in_other_domain_is_same(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    envs, args, _ = group_parts(mod.side_cut_probe_actions(ctx()))
    assert envs == {} and args["camera_domain_id"] == "-1"


def test_same_has_no_env_change(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "11")
    envs, args, _ = group_parts(mod.side_cut_probe_actions(ctx(robot_domain_id="same")))
    assert envs == {} and args["camera_domain_id"] == "-1"


def test_explicit_number_and_equal_number(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "187")
    envs, args, _ = group_parts(mod.side_cut_probe_actions(ctx(robot_domain_id="188")))
    assert envs == {"ROS_DOMAIN_ID": "188"} and args["camera_domain_id"] == "187"
    envs, args, _ = group_parts(mod.side_cut_probe_actions(ctx(robot_domain_id="187")))
    assert envs == {} and args["camera_domain_id"] == "-1"


def test_unset_own_domain_counts_as_0():
    envs, args, _ = group_parts(mod.side_cut_probe_actions(ctx(robot_domain_id="5")))
    assert envs == {"ROS_DOMAIN_ID": "5"} and args["camera_domain_id"] == "0"


@pytest.mark.parametrize("bad", ["abc", "233", "-3", "1.5"])
def test_invalid_domain_raises(bad):
    with pytest.raises(RuntimeError, match="robot_domain_id"):
        mod.side_cut_probe_actions(ctx(robot_domain_id=bad))


def test_invalid_flags_raise():
    with pytest.raises(RuntimeError, match="robot_localhost_only"):
        mod.side_cut_probe_actions(ctx(robot_localhost_only="2"))
    with pytest.raises(RuntimeError, match="run_side_cut_probe"):
        mod.side_cut_probe_actions(ctx(run_side_cut_probe="maybe"))


def test_localhost_and_passthroughs(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "11")
    envs, args, _ = group_parts(mod.side_cut_probe_actions(ctx(
        robot_localhost_only="1", probe_arms="left", probe_left_blade_tip="", probe_live_rate_hz="6")))
    assert envs == {"ROS_DOMAIN_ID": "12", "ROS_LOCALHOST_ONLY": "1"}
    assert args["arms"] == "left" and args["left_blade_tip"] == "" and args["live_rate_hz"] == "6"


def test_missing_probe_package_still_starts_detector(monkeypatch):
    from ament_index_python.packages import PackageNotFoundError

    def fake(name):
        if name == "side_cut_vision":
            raise PackageNotFoundError(name)
        return "/x"
    monkeypatch.setattr(mod, "get_package_share_directory", fake)
    out = mod.side_cut_probe_actions(ctx())
    assert len(out) == 1 and isinstance(out[0], LogInfo)


def test_detector_node_unchanged_and_not_in_group():
    ents = mod.generate_launch_description().entities
    nodes = [e for e in ents if isinstance(e, Node)]
    assert len(nodes) == 1                                  # top level, not inside the probe GroupAction
    assert not any(isinstance(e, (GroupAction, SetEnvironmentVariable)) for e in ents)
    n = nodes[0]
    assert n.node_executable == "box_seam_detector_node" and n.node_package == "box_seam_detection"
    assert n._Node__node_name == "box_seam_detector"
    env = {"".join(t.text for t in k): "".join(t.text for t in v) for k, v in n.additional_env}
    assert env == {"OPENBLAS_NUM_THREADS": "1", "AUTOLABEL_V2_BLAS_PINNED": "1"}


def test_dual_setup_passes_no_single_arm_options(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "11")
    _, args, _ = group_parts(mod.side_cut_probe_actions(ctx()))
    assert not {"always_live", "world_frame", "arm_prefix", "out_dir"} & set(args)


def test_left_single_setup(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "11")
    envs, args, logs = group_parts(mod.side_cut_probe_actions(ctx(probe_setup="left_single", robot_domain_id="15")))
    assert envs == {"ROS_DOMAIN_ID": "15"}
    assert args["camera_domain_id"] == "11" and args["arms"] == "left" and args["always_live"] == "true"
    assert args["world_frame"] == "base_link" and args["arm_prefix"] == ""
    assert args["out_dir"] == os.path.expanduser("~/left_arm_single_probe")
    assert "setup left_single" in "".join(t.text for t in logs[0].msg)


def test_invalid_probe_setup_raises():
    with pytest.raises(RuntimeError):
        mod.side_cut_probe_actions(ctx(probe_setup="triple"))


def test_left_single_auto_is_same_domain_even_in_11(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "11")
    envs, args, _ = group_parts(mod.side_cut_probe_actions(ctx(probe_setup="left_single")))
    assert envs == {} and args["camera_domain_id"] == "-1" and args["always_live"] == "true"
