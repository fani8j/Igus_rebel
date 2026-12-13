#!/usr/bin/env bash
# Start the vla_hub web server (127.0.0.1 only unless --lan).  Usage: tools/vla_hub/run_vla_hub.sh [--port 8097] [--config FILE] [--no-open] [--new-token | --per-run-token] [--lan IFACE_OR_ADDR [--lan-net CIDR]]
# Opt-in LAN access (plain HTTP, see README): --lan wlo1 (or env VLA_HUB_LAN=wlo1); arguments are passed through to the server.
# The token URL is printed and also written to ~/.cache/vla_hub/url (removed on exit).  The token itself is kept in
# ~/.cache/vla_hub/token, so the address stays the same across restarts (--new-token changes it, --per-run-token keeps none).  Ctrl+C stops it cleanly.
#
# The robot page needs ROS: this script sources /opt/ros/humble and <repo>/install when present, and sets the server process's own
# ROS_DOMAIN_ID to the MOCK target's domain (from the targets file) with ROS_LOCALHOST_ONLY=1, so nothing it starts can inherit
# the real robot's domain from the operator's shell.  (The robot manager also sets every child's ROS environment explicitly.)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
cd "$here"
set +u
[ -f /opt/ros/humble/setup.bash ] && . /opt/ros/humble/setup.bash
[ -f "$repo/install/setup.bash" ] && . "$repo/install/setup.bash"
set -u
domain="$(python3 - "$@" <<'PY' 2>/dev/null || true
import argparse, sys
sys.path.insert(0, ".")
ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--config")
a, _ = ap.parse_known_args(sys.argv[1:])
from vla_hub.config import load_config
from vla_hub.robot import targets as T
cfg = load_config(a.config)
tg = T.load_targets(cfg.targets_config or T.DEFAULT_CONFIG)
print(next(t.ros_domain_id for t in tg.values() if t.is_mock and t.allow_motion and t.ros_domain_id != T.REAL_DOMAIN))
PY
)"
export ROS_DOMAIN_ID="${domain:-143}"
export ROS_LOCALHOST_ONLY=1
unset ROS_DISCOVERY_SERVER
exec python3 -m vla_hub "$@"
