"""The rules of the test-domain guard (G8), importable WITHOUT side effects (pytest fixtures, the conftest).  Fakes import `_domain_guard`,
which applies them at import time."""
import os
import sys

ALLOWED_DOMAINS = ("143", "187", "188")        # the test domains this suite uses for anything that creates a ROS participant (187 / 188: the script-run end-to-end); never 11 or 15


def problems(env=None) -> list:
    env = os.environ if env is None else env
    out = []
    d = env.get("ROS_DOMAIN_ID")
    if d not in ALLOWED_DOMAINS:
        out.append(f"ROS_DOMAIN_ID is {d!r}, allowed test domains: {ALLOWED_DOMAINS}")
    if env.get("ROS_LOCALHOST_ONLY") != "1":
        out.append(f"ROS_LOCALHOST_ONLY is {env.get('ROS_LOCALHOST_ONLY')!r}, must be '1'")
    if env.get("ROS_DISCOVERY_SERVER"):
        out.append("ROS_DISCOVERY_SERVER is set")
    return out


def require_test_domain(env=None) -> None:
    p = problems(env)
    if p:
        sys.stderr.write("REFUSING to start a ROS participant: " + "; ".join(p) + "\n")
        sys.exit(97)

