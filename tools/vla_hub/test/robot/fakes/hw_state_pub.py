"""Test tool: publishes a fake igus_rebel_msgs/HardwareState (healthy, advancing status_sequence) at 10 Hz on the MOCK domain.
python3 hw_state_pub.py TOPIC COMPONENT [MODE]   MODE: healthy (default) | latched"""
import _domain_guard  # noqa: F401  (G8: exits unless ROS_DOMAIN_ID is an allowed test domain and ROS_LOCALHOST_ONLY=1)
import sys

import rclpy
from igus_rebel_msgs.msg import HardwareState
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

topic, component = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "healthy"
rclpy.init()
node = rclpy.create_node("vla_hub_e2e_fake_hw_state_" + topic.strip("/").replace("/", "_"))
pub = node.create_publisher(HardwareState, topic, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST))
seq = [1000]


def tick():
    m = HardwareState()
    m.header.stamp = node.get_clock().now().to_msg()
    m.component = component
    m.connected, m.activated, m.status_fresh = True, True, True
    m.status_age_s = 0.01
    seq[0] += 1
    m.status_sequence = seq[0]
    m.latched = mode == "latched"
    m.latch_reason = "fake latch" if m.latched else ""
    pub.publish(m)


node.create_timer(0.1, tick)
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    node.destroy_node()
