#!/usr/bin/env python3
"""Guard: the driver's URDF (/robot_description of robot_state_publisher) and MoveIt must use the same knife TCP.

move_group.launch.py starts this with hardware_protocol:=rebel. It reads /robot_description once (transient local,
the QoS of robot_state_publisher), extracts the origin xyz of the joint igus_tool0_to_xeg32_tool_tip and compares it
with MoveIt's own value (--expected "x y z", tolerance 1e-4 m).

Exit code 0: match, OR nothing to compare (no description within --timeout: WARN; joint not found, e.g. a prefixed
dual model: WARN and skip). Exit code 1: mismatch (ERROR); the launch then shuts down.
"""
import argparse
import sys
import time
import xml.etree.ElementTree as ET

TCP_JOINT = "igus_tool0_to_xeg32_tool_tip"
TOLERANCE_M = 1e-4


def parse_tcp_xyz(urdf_text, joint_name=TCP_JOINT):
    """(x, y, z) of the origin of the joint named exactly `joint_name`, or None if the URDF has no such joint
    (a prefixed model has <prefix>igus_tool0_to_xeg32_tool_tip). Raises ValueError on malformed XML / origin."""
    try:
        root = ET.fromstring(urdf_text)
    except ET.ParseError as e:
        raise ValueError(f"URDF is not valid XML: {e}") from e
    found = [j for j in root.iter("joint") if j.get("name") == joint_name]
    if not found:
        return None
    if len(found) != 1:
        raise ValueError(f"joint {joint_name} appears {len(found)} times")
    origin = found[0].find("origin")
    vals = (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()
    if len(vals) != 3:
        raise ValueError(f"joint {joint_name} origin xyz has {len(vals)} values")
    return tuple(float(v) for v in vals)


def tcp_matches(a, b, tol=TOLERANCE_M):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def check(driver_urdf_text, moveit_xyz, tol=TOLERANCE_M):
    """(exit code, level, message). level in info / warn / error."""
    try:
        driver_xyz = parse_tcp_xyz(driver_urdf_text)
    except ValueError as e:
        return 0, "warn", f"TCP check skipped: cannot read the driver URDF ({e})"
    if driver_xyz is None:
        return 0, "warn", (f"TCP check skipped: the driver URDF has no joint {TCP_JOINT} "
                           "(prefixed/dual model?)")
    fmt = lambda v: " ".join(f"{x:.6f}" for x in v)  # noqa: E731
    if tcp_matches(driver_xyz, moveit_xyz, tol):
        return 0, "info", f"TCP check OK: driver URDF TCP == MoveIt TCP ({fmt(driver_xyz)})"
    return 1, "error", (f"driver URDF TCP ({fmt(driver_xyz)}) != MoveIt TCP ({fmt(moveit_xyz)}); "
                        "relaunch move_group with knife_tcp_arm:=right|left (the arm the driver was started for)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected", required=True, help='MoveIt TCP "x y z" in igus_tool0 (m)')
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--topic", default="/robot_description")
    args, ros_args = ap.parse_known_args(argv)
    expected = tuple(float(v) for v in args.expected.split())
    if len(expected) != 3:
        ap.error("--expected needs three numbers")

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    rclpy.init(args=ros_args)
    node = Node("check_tcp_match")
    log = node.get_logger()
    got = []
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(String, args.topic, lambda m: got.append(m.data), qos)
    deadline = time.monotonic() + args.timeout
    while rclpy.ok() and not got and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
    if not got:
        log.warn(f"TCP check skipped: no {args.topic} within {args.timeout:g} s (driver not up yet?); "
                 "MoveIt keeps running")
        code = 0
    else:
        code, level, msg = check(got[0], expected)
        getattr(log, level)(msg)
    node.destroy_node()
    rclpy.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
