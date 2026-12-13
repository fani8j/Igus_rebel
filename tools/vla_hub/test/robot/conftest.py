"""Self-sufficient path setup for the robot tests (vla_hub works as a namespace package without __init__.py)."""
import sys
from pathlib import Path

HUB = Path(__file__).resolve().parents[2]            # tools/vla_hub
TOOLS = HUB.parent
for p in (HUB, TOOLS / "mocap_dataset", TOOLS / "mocap_dataset" / "test"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


import os
import subprocess  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def never_spawn_a_process_on_ros_domain_11(monkeypatch):
    """No test may start a process whose environment has ROS_DOMAIN_ID=11 (the real robot's domain).  Every spawn helper of the hub
    (GroupProcess.start, subprocess.run in the manager) ends in subprocess.Popen, so that is where it is enforced."""
    real_init = subprocess.Popen.__init__

    def guarded(self, *a, **kw):
        env = kw.get("env")
        env = os.environ if env is None else env                  # G8: the EFFECTIVE environment (explicit, or the inherited one)
        if str(env.get("ROS_DOMAIN_ID")) == "11":
            raise AssertionError("a test tried to start a process with ROS_DOMAIN_ID=11 (the real robot's domain): " + repr(a[:1]))
        return real_init(self, *a, **kw)
    monkeypatch.setattr(subprocess.Popen, "__init__", guarded)
    yield
