"""Child of name_detect.py: ONE read-only look at the ROS graph of the environment it was started with (ROS_DOMAIN_ID /
ROS_LOCALHOST_ONLY are set by the parent).  Prints one JSON line: {"topics": {name: [types]}, "joints": {topic: [joint names]}}.

It never publishes (no rosout, no parameter services), never calls a service or an action and never sets a parameter.  It lists the topics
with their types (action servers are read from their ``/_action/feedback`` topics by the parent) and takes ONE JointState message of each
JointState topic (a subscription, a short wait, then exit).  Standard library + rclpy only, so it can run without the hub package.
argv[1]: JSON {"discover_s": float, "msg_s": float, "max_topics": int}."""
import json
import os
import sys
import time

JOINT_TYPE = "sensor_msgs/msg/JointState"


def main(argv) -> int:
    cfg = json.loads(argv[1]) if len(argv) > 1 else {}
    discover_s, msg_s, max_topics = float(cfg.get("discover_s", 1.5)), float(cfg.get("msg_s", 3.0)), int(cfg.get("max_topics", 6))
    try:
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
    except Exception as e:                                          # noqa: BLE001
        print(json.dumps({"error": f"rclpy cannot be imported (ROS is not sourced?): {type(e).__name__}: {str(e)[:150]}"}))
        return 0
    rclpy.init()
    node = Node(f"vla_hub_name_detect_{os.getpid()}", enable_rosout=False, start_parameter_services=False)
    try:
        t_end = time.monotonic() + discover_s
        while time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.1)
        topics = {n: list(t) for n, t in node.get_topic_names_and_types()}
        js = sorted(n for n, t in topics.items() if JOINT_TYPE in t)[:max_topics]
        got = {}
        subs = []
        for n in js:
            subs.append(node.create_subscription(JointState, n, lambda m, n=n: got.setdefault(n, [str(x) for x in m.name]), 10))
        t_end = time.monotonic() + msg_s
        while time.monotonic() < t_end and len(got) < len(js):
            rclpy.spin_once(node, timeout_sec=0.1)
        print(json.dumps({"topics": topics, "joints": got}))
    finally:
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:                                           # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
