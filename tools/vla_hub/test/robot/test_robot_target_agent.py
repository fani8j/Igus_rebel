import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from vla_hub.robot import targets as T

HUB = Path(__file__).resolve().parents[2]
SRC = HUB / "vla_hub" / "robot" / "target_agent.py"


def run_agent(args, env_extra=None, timeout=20):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ROS_")}
    env["PYTHONPATH"] = str(HUB)
    env.update(env_extra or {})
    return subprocess.run([sys.executable, "-m", "vla_hub.robot.target_agent", *args], cwd=HUB, env=env, capture_output=True, text=True,
                          timeout=timeout, input="")


def test_refuses_the_real_target_before_importing_ros():
    p = run_agent(["--target", "real"], {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1"})      # never a domain-11 process
    o = json.loads(p.stdout.strip().splitlines()[-1])
    assert p.returncode == 2 and o["event"] == "refused" and "does not allow motion" in o["reason"] and "11" in o["reason"]


def test_refuses_when_env_is_not_the_targets(tmp_path):
    for env in ({}, {"ROS_DOMAIN_ID": "144", "ROS_LOCALHOST_ONLY": "1"}, {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "0"},
                {"ROS_DOMAIN_ID": "12", "ROS_LOCALHOST_ONLY": "1"}):      # never a process with domain 11, even a refusing one
        p = run_agent(["--target", "mock"], env)
        o = json.loads(p.stdout.strip().splitlines()[-1])
        assert p.returncode == 2 and o["event"] == "refused" and "ROS_" in o["reason"], env


def test_refuses_an_invalid_config_and_unknown_target(tmp_path):
    raw = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
    raw["targets"]["mock"]["ros_domain_id"] = 11                       # the mock plugin on domain 11 never loads
    cfg = tmp_path / "t.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    p = run_agent(["--target", "mock", "--targets-config", str(cfg)], {"ROS_DOMAIN_ID": "143", "ROS_LOCALHOST_ONLY": "1"})
    assert p.returncode == 2 and "must not use ROS domain 11" in p.stdout
    p = run_agent(["--target", "nope"])
    assert p.returncode == 2 and "unknown target" in p.stdout


def test_agent_module_has_no_publisher_and_never_sends_goals():
    text = SRC.read_text()
    tree = ast.parse(text)
    bad_calls = {"create_publisher", "publish", "send_goal", "send_goal_async", "ActionClient", "Publisher"}
    called = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            called.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [getattr(n, "module", None) or ""] + [a.name for a in n.names]
            for m in mods:
                assert not m.startswith(("trajectory_msgs", "control_msgs")), f"imports {m}"
                assert m != "ActionClient" and "rclpy.action" not in m
    assert not (called & bad_calls), called & bad_calls
    for token in ("create_publisher", ".publish(", "send_goal", "ActionClient(", "JointTrajectory(", "FollowJointTrajectory.Goal"):
        assert token not in text, token
    # the only thing it ever sends is a cancel request, with the default (zero id, zero stamp = all goals) request
    assert "CancelGoal.Request()" in text and "goal_info" not in text
    assert "call_async" in text


def test_cancel_delays_are_immediately_then_half_and_one_and_a_half_seconds():
    from vla_hub.robot import target_agent as A
    assert A.CANCEL_DELAYS_S == (0.0, 0.5, 1.5) and A.STATUS_PERIOD_S == 0.5
