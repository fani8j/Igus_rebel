#!/usr/bin/env bash
# Wrapper of the "Start the real robot driver" button (vla_hub/robot/real_stack.py): runs as a systemd user unit, sources the ROS setups
# and execs the argv it is given, which must be a plain `ros2 launch ...` taken from config/targets.yaml (never browser input).
# ROS_DOMAIN_ID / ROS_LOCALHOST_ONLY arrive as unit environment from systemd-run --setenv.
[ "$1" = ros2 ] && [ "$2" = launch ] || { echo "run_real_stack.sh: only 'ros2 launch ...' is allowed, got: $*" >&2; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source /opt/ros/humble/setup.bash || exit 3
[ -f "$REPO/install/setup.bash" ] && { source "$REPO/install/setup.bash" || exit 3; }
echo "run_real_stack.sh: ROS_DOMAIN_ID=${ROS_DOMAIN_ID} ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY}: $*"
exec "$@"
