import copy
import os
from pathlib import Path

import pytest
import yaml

from vla_hub.robot import targets as T

CFG = T.DEFAULT_CONFIG


def raw():
    return yaml.safe_load(CFG.read_text())


def parse(d):
    return T.parse_targets(d)


REAL_ARGV = ("ros2", "launch", "rebel_dual_table_description", "dual_table.launch.py", "hardware_protocol:=rebel")


def test_shipped_config_loads_with_required_defaults():
    t = T.load_targets(CFG)
    assert set(t) == {"mock", "real"}
    m, r = t["mock"], t["real"]
    assert (m.ros_domain_id, m.ros_localhost_only, m.allow_motion, m.expected_hardware) == (143, 1, True, "mock_components/GenericSystem")
    assert m.stack_launch and m.stack_launch[:3] == ("ros2", "launch", "rebel_dual_table_description") and m.recorder is None
    assert (r.ros_domain_id, r.allow_motion, r.expected_hardware) == (11, False, "Igus/Rebel")
    assert r.stack_launch == REAL_ARGV and not r.can_start_stack() and r.can_start_real_stack() and m.can_start_stack() and not m.can_start_real_stack()
    assert m.arms["arm_right"].action == "/arm_right_trajectory_controller/follow_joint_trajectory"
    assert m.arms["arm_left"].joint_names == tuple(f"arm_left_joint{i}" for i in range(1, 7))


def test_real_plugin_constant_matches_driver_sources():
    root = Path(__file__).resolve().parents[4]
    assert 'name="Igus/Rebel"' in (root / "src/igus_rebel/rebel.xml").read_text()
    assert T.REAL_PLUGIN == "Igus/Rebel"
    assert "<plugin>Igus/Rebel</plugin>" in (root / "src/rebel_dual_table_description/urdf/rebel_dual_table.ros2_control.xacro").read_text()


def test_mock_plugin_must_not_use_domain_11():
    d = raw()
    d["targets"]["mock"]["ros_domain_id"] = 11
    with pytest.raises(T.TargetError, match="must not use ROS domain 11"):
        parse(d)


def test_mock_plugin_requires_localhost_only_1():
    d = raw()
    d["targets"]["mock"]["ros_localhost_only"] = 0
    with pytest.raises(T.TargetError, match="ros_localhost_only 1"):
        parse(d)


def test_a_real_target_may_have_only_a_plain_ros2_launch_stack_launch():
    d = raw()
    d["targets"]["real"]["stack_launch"] = ["ros2", "launch", "x", "y.launch.py"]
    assert parse(d)["real"].can_start_real_stack()
    for bad in (["bash", "-c", "ros2 launch x y"], ["ros2"], ["ros2", "run", "x", "y"], ["ros2", "launch", "x", "y", "-c"],
                ["nice", "ros2", "launch", "x", "y"], ["ros2", "launch", "bash", "y"]):
        d = raw()
        d["targets"]["real"]["stack_launch"] = bad
        with pytest.raises(T.TargetError, match="plain `ros2 launch"):
            parse(d)


def test_a_mock_plugin_target_still_never_uses_domain_11():
    d = raw()
    d["targets"]["real"].update(expected_hardware="mock_components/GenericSystem", stack_launch=["ros2"])
    with pytest.raises(T.TargetError):
        parse(d)


def test_allow_motion_true_on_the_complete_real_target_loads():
    d = raw()
    d["targets"]["real"]["allow_motion"] = True
    t = parse(d)["real"]
    assert t.allow_motion and t.real_ready and not t.is_mock and t.kind == "real"


@pytest.mark.parametrize("mut,msg", [
    (lambda r: r["arms"]["arm_left"].pop("controller"), "not real_ready"),
    (lambda r: r["arms"]["arm_right"].pop("robot_ips"), "not real_ready"),
    (lambda r: r["arms"]["arm_left"].pop("planning_group"), "not real_ready"),
    (lambda r: r["arms"]["arm_left"].update(physical_arm="right"), "not unique"),
    (lambda r: r.update(collision_check={"required": False}), "collision_check.required"),
])
def test_allow_motion_needs_a_real_ready_target(mut, msg):
    d = raw()
    mut(d["targets"]["real"])
    d["targets"]["real"]["allow_motion"] = True
    with pytest.raises(T.TargetError, match=msg):
        parse(d)
    d["targets"]["real"]["allow_motion"] = False          # the same incomplete config loads as plan-only
    assert not parse(d)["real"].real_ready


@pytest.mark.parametrize("mut", [
    lambda r: r["arms"]["arm_left"].update(robot_ips=["192.168.3.999"]),
    lambda r: r["arms"]["arm_left"].update(robot_ips=[]),
    lambda r: r["arms"]["arm_left"].update(physical_arm="middle"),
    lambda r: r["arms"]["arm_left"].update(controller="arm_right_trajectory_controller"),
    lambda r: r["arms"]["arm_left"].update(hardware_component="arm_right_hw"),
    lambda r: r["arms"]["arm_left"].update(move_joint_action="/igus_rebel_right/move_joint"),
    lambda r: r["arms"]["arm_left"].update(hardware_state_topic="rel/topic"),
    lambda r: r["arms"]["arm_left"].update(bogus=1),
    lambda r: r.update(bogus=1),
    lambda r: r.update(controller_manager="cm"),
    lambda r: r.update(collision_check={"service": "/x", "bogus": 1}),
    lambda r: r.update(collision_check={"step_deg": 5.0}),
    lambda r: r.update(other_command_sources={"forbidden_nodes": "x"}),
    lambda r: r.update(limits={"speed_max": 2.0}),
    lambda r: r.update(limits={"speed_default": 0.9, "speed_max": 0.5}),
    lambda r: r.update(limits={"approach_vel": 1.0}),
    lambda r: r.update(limits={"bogus": 1}),
])
def test_bad_real_keys_are_errors(mut):
    d = raw()
    mut(d["targets"]["real"])
    with pytest.raises(T.TargetError):
        parse(d)


def test_the_committed_real_target_is_complete_but_not_enabled_and_has_the_dual_stack_names():
    r = T.load_targets(CFG)["real"]
    assert r.allow_motion is False and r.real_ready and r.ros_domain_id == 11 and r.expected_hardware == "Igus/Rebel"
    left, right = r.arms["arm_left"], r.arms["arm_right"]
    assert (left.controller, left.hardware_component, left.hardware_state_topic, left.physical_arm, left.robot_ips, left.move_joint_action,
            left.planning_group) == ("arm_left_trajectory_controller", "arm_left_hw", "/igus_rebel_left/hardware_state", "left",
                                     ("192.168.3.11",), "/igus_rebel_left/move_joint", "arm_left")
    assert (right.robot_ips, right.hardware_component, right.planning_group) == (("192.168.3.12",), "arm_right_hw", "arm_right")
    assert r.limits["speed_max"] == 1.0 and r.limits["approach_vel"] == 0.10 and r.collision_check["required"] is True
    assert r.other_command_sources["forbidden_nodes"] == ("/dual_cut_coordinator",) and r.controller_manager == "/controller_manager"
    assert r.stack_launch == REAL_ARGV and not r.can_start_stack()
    # the names really exist in the sources
    root = Path(__file__).resolve().parents[4]
    srdf = (root / "src/rebel_dual_table_moveit_config/config/rebel_dual_table.srdf").read_text()
    assert '<group name="arm_left">' in srdf and '<group name="arm_right">' in srdf
    xacro = (root / "src/rebel_dual_table_description/urdf/rebel_dual_table.ros2_control.xacro").read_text()
    assert 'name="${arm_id}_hw"' in xacro and "robot_ip" in xacro
    urdf = (root / "src/rebel_dual_table_description/urdf/rebel_dual_table.urdf.xacro").read_text()
    assert 'default="192.168.3.11"' in urdf and 'default="192.168.3.12"' in urdf


def test_the_committed_file_has_allow_motion_false_for_every_non_mock_target():
    for t in T.load_targets(CFG).values():
        if not t.is_mock:
            assert t.allow_motion is False


@pytest.mark.parametrize("path", [("mock", "bogus"), ("mock", "arms", "arm_left", "bogus")])
def test_unknown_keys_are_errors(path):
    d = raw()
    node = d["targets"]
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = 1
    with pytest.raises(T.TargetError, match="unknown key"):
        parse(d)


def test_unknown_top_level_key_is_an_error():
    d = raw()
    d["bogus_top"] = 1
    with pytest.raises(T.TargetError, match="unknown top-level"):
        parse(d)


@pytest.mark.parametrize("key,val", [
    ("ros_domain_id", 233), ("ros_domain_id", True), ("ros_domain_id", "143"), ("ros_localhost_only", 2),
    ("allow_motion", "yes"), ("expected_hardware", ""), ("recorder", []), ("recorder", "ffmpeg"), ("stack_launch", [""]),
])
def test_bad_values_are_errors(key, val):
    d = raw()
    d["targets"]["mock"][key] = val
    with pytest.raises(T.TargetError):
        parse(d)


def test_arm_validation():
    d = raw()
    d["targets"]["mock"]["arms"]["arm_left"]["joint_names"][0] = "arm_right_joint1"
    with pytest.raises(T.TargetError, match="joint1..6"):
        parse(d)
    d = raw()
    d["targets"]["mock"]["arms"]["arm_left"]["action"] = "/arm_right_trajectory_controller/follow_joint_trajectory"
    with pytest.raises(T.TargetError, match="action"):
        parse(d)


def test_missing_key_and_unreadable_file(tmp_path):
    d = raw()
    del d["targets"]["mock"]["allow_motion"]
    with pytest.raises(T.TargetError, match="missing"):
        parse(d)
    with pytest.raises(T.TargetError):
        T.load_targets(tmp_path / "nope.yaml")
    (tmp_path / "bad.yaml").write_text("targets: [unclosed")
    with pytest.raises(T.TargetError):
        T.load_targets(tmp_path / "bad.yaml")


def test_recorder_template_accepted():
    d = raw()
    d["targets"]["mock"]["recorder"] = ["rec", "--out", "{out_dir}"]
    assert parse(d)["mock"].recorder == ("rec", "--out", "{out_dir}")


def test_env_for_sets_both_variables_explicitly_and_never_inherits():
    t = T.load_targets(CFG)
    base = {"ROS_DOMAIN_ID": "11", "ROS_LOCALHOST_ONLY": "0", "ROS_DISCOVERY_SERVER": "1.2.3.4:11811", "PATH": "/bin", "X": "y"}
    env = T.env_for(t["mock"], base)
    assert env["ROS_DOMAIN_ID"] == "143" and env["ROS_LOCALHOST_ONLY"] == "1" and "ROS_DISCOVERY_SERVER" not in env
    assert env["PATH"] == "/bin" and env["X"] == "y" and base["ROS_DOMAIN_ID"] == "11"      # input untouched
    env_real = T.env_for(t["real"], {})
    assert env_real["ROS_DOMAIN_ID"] == "11" and env_real["ROS_LOCALHOST_ONLY"] == "1"
    assert T.env_for(t["mock"])["ROS_DOMAIN_ID"] == "143"                                    # default base = os.environ


def test_env_and_motion_problems():
    t = T.load_targets(CFG)
    good = {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1"}
    assert T.motion_problems(t["mock"], good) == []
    assert any("ROS_DOMAIN_ID" in p for p in T.motion_problems(t["mock"], {**good, "ROS_DOMAIN_ID": "11"}))
    assert any("ROS_DOMAIN_ID" in p for p in T.motion_problems(t["mock"], {"ROS_LOCALHOST_ONLY": "1"}))        # unset
    assert any("LOCALHOST" in p for p in T.motion_problems(t["mock"], {**good, "ROS_LOCALHOST_ONLY": "0"}))
    assert any("DISCOVERY" in p for p in T.motion_problems(t["mock"], {**good, "ROS_DISCOVERY_SERVER": "x"}))
    real = T.motion_problems(t["real"], {"ROS_DOMAIN_ID": "11", "ROS_LOCALHOST_ONLY": "1"})
    assert real == ["target real does not allow motion"]                          # complete config, env right: only the flag is missing
    import dataclasses
    on = dataclasses.replace(t["real"], allow_motion=True)
    assert T.motion_problems(on, {"ROS_DOMAIN_ID": "11", "ROS_LOCALHOST_ONLY": "1"}) == []     # real_ready + allow_motion + exact env
    assert any("ROS_DOMAIN_ID" in p for p in T.motion_problems(on, {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1"}))
    assert any("LOCALHOST" in p for p in T.motion_problems(on, {"ROS_DOMAIN_ID": "11", "ROS_LOCALHOST_ONLY": "0"}))
    part = dataclasses.replace(on, arms={**on.arms, "arm_left": dataclasses.replace(on.arms["arm_left"], controller=None)})
    assert any("not real_ready" in p for p in T.motion_problems(part, {"ROS_DOMAIN_ID": "11", "ROS_LOCALHOST_ONLY": "1"}))
    mock11 = dataclasses.replace(t["mock"], ros_domain_id=11)
    assert any("mock target on ROS domain 11" in p for p in T.motion_problems(mock11, {"ROS_DOMAIN_ID": "11", "ROS_LOCALHOST_ONLY": "1"}))


def test_canary_is_required_for_a_real_target_that_allows_motion_d8():
    d = raw()
    del d["targets"]["real"]["collision_check"]["canary"]
    assert not parse(d)["real"].real_ready                                        # plan-only still loads
    d["targets"]["real"]["allow_motion"] = True
    with pytest.raises(T.TargetError, match="canary missing"):
        parse(d)
    d = raw()
    del d["targets"]["real"]["collision_check"]["canary"]["arm_right"]
    d["targets"]["real"]["allow_motion"] = True
    with pytest.raises(T.TargetError, match=r"canary missing for \['arm_right'\]"):
        parse(d)


@pytest.mark.parametrize("bad", [{"arm_left": [0.0] * 5}, {"arm_left": [0.0] * 5 + ["x"]}, {"arm_x": [0.0] * 6}, {"arm_left": [99.0] * 6}, [1, 2]])
def test_bad_canaries_are_errors(bad):
    d = raw()
    d["targets"]["real"]["collision_check"]["canary"] = bad
    with pytest.raises(T.TargetError):
        parse(d)


def test_the_committed_real_target_has_a_canary_per_arm():
    c = T.load_targets(CFG)["real"].collision_check["canary"]
    assert set(c) == {"arm_left", "arm_right"} and all(len(v) == 6 for v in c.values())


def test_controller_state_topic_is_required_for_real_ready_e3():
    d = raw()
    del d["targets"]["real"]["arms"]["arm_left"]["controller_state_topic"]
    d["targets"]["real"]["allow_motion"] = True
    with pytest.raises(T.TargetError, match="controller_state_topic"):
        parse(d)
    d = raw()
    d["targets"]["real"]["arms"]["arm_left"]["controller_state_topic"] = "/arm_right_trajectory_controller/state"
    with pytest.raises(T.TargetError):
        parse(d)


@pytest.mark.parametrize("missing", ["arm_left", "arm_right"])
def test_real_ready_requires_both_arms_f7(missing):
    import dataclasses
    target = T.load_targets(CFG)["real"]
    one_arm = dataclasses.replace(target, arms={a: s for a, s in target.arms.items() if a != missing})
    assert not one_arm.real_ready
    assert any("both arms" in reason for reason in one_arm.real_problems())
