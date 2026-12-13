"""G8: the test-domain guard (fakes exit unless ROS_DOMAIN_ID is an allowed test domain and ROS_LOCALHOST_ONLY=1) and the conftest spawn
guard on the EFFECTIVE environment.  No process with ROS_DOMAIN_ID=11 is ever started here (the rules are tested as functions; the fakes
are started with domains that are NOT 11)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

FAKES = Path(__file__).resolve().parent / "fakes"
sys.path.insert(0, str(FAKES))
import domain_rules as D  # noqa: E402


def env(**kw):
    return {k: v for k, v in kw.items() if v is not None}


@pytest.mark.parametrize("e,ok", [
    (env(ROS_DOMAIN_ID="143", ROS_LOCALHOST_ONLY="1"), True),
    (env(ROS_DOMAIN_ID="11", ROS_LOCALHOST_ONLY="1"), False),                 # the real robot's domain: never
    (env(ROS_DOMAIN_ID="12", ROS_LOCALHOST_ONLY="1"), False),                 # not in the allow-list
    (env(ROS_LOCALHOST_ONLY="1"), False),                                     # unset domain = domain 0
    (env(ROS_DOMAIN_ID="143"), False),                                        # localhost-only not set
    (env(ROS_DOMAIN_ID="143", ROS_LOCALHOST_ONLY="0"), False),
    (env(ROS_DOMAIN_ID="143", ROS_LOCALHOST_ONLY="1", ROS_DISCOVERY_SERVER="1.2.3.4:11811"), False),
    ({}, False),
])
def test_rules(e, ok):
    assert (D.problems(e) == []) is ok
    if not ok:
        with pytest.raises(SystemExit) as x:
            D.require_test_domain(e)
        assert x.value.code == 97
    assert "11" not in D.ALLOWED_DOMAINS


@pytest.mark.parametrize("fake,args", [("fake_world.py", ["/tmp/none.ctl"]), ("intruder.py", ["pub"]), ("goto.py", []), ("nudge.py", ["arm_left", "0.1"]),
                                       ("joint_logger.py", ["/tmp/none.txt"]), ("hw_state_pub.py", ["/t", "c"]), ("find_canary.py", ["/tmp/none.json"])])
@pytest.mark.parametrize("bad", [dict(ROS_DOMAIN_ID="12", ROS_LOCALHOST_ONLY="1"), dict(ROS_LOCALHOST_ONLY="1"), dict(ROS_DOMAIN_ID="143", ROS_LOCALHOST_ONLY="0")])
def test_every_ros_capable_fake_refuses_a_bad_environment_before_importing_ros(fake, args, bad):
    base = {k: v for k, v in os.environ.items() if not k.startswith("ROS_") and k != "PYTHONPATH"}
    p = subprocess.run([sys.executable, str(FAKES / fake), *args], env={**base, **bad}, capture_output=True, text=True, timeout=30, cwd=str(FAKES))
    assert p.returncode == 97 and "REFUSING to start a ROS participant" in p.stderr, (fake, bad, p.returncode, p.stderr[-300:])


def test_every_fake_that_imports_rclpy_imports_the_guard_first():
    for f in FAKES.glob("*.py"):
        t = f.read_text()
        if "import rclpy" in t or "from rclpy" in t:
            assert "import _domain_guard" in t, f.name
            assert t.index("import _domain_guard") < t.index("rclpy"), f.name


def test_the_spawn_guard_checks_the_inherited_environment_too(monkeypatch):
    monkeypatch.setenv("ROS_DOMAIN_ID", "11")
    with pytest.raises(AssertionError, match="ROS_DOMAIN_ID=11"):
        subprocess.Popen(["true"])                                            # no explicit env: the inherited one counts
    with pytest.raises(AssertionError, match="ROS_DOMAIN_ID=11"):
        subprocess.Popen(["true"], env={"ROS_DOMAIN_ID": "11"})
    monkeypatch.setenv("ROS_DOMAIN_ID", "143")
    subprocess.Popen(["true"]).wait()
