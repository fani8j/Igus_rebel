"""Test tool (subscribe only): logs /joint_states of both arms at full rate: `t_recv_wall q_left(6) q_right(6)` per line.
Run with the mock domain's environment.  python3 joint_logger.py OUTFILE"""
import _domain_guard  # noqa: F401  (G8: exits unless ROS_DOMAIN_ID is an allowed test domain and ROS_LOCALHOST_ONLY=1)
import sys
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

NAMES = [f"arm_left_joint{i}" for i in range(1, 7)] + [f"arm_right_joint{i}" for i in range(1, 7)]
rclpy.init()
node = rclpy.create_node("vla_hub_e2e_joint_logger")
f = open(sys.argv[1], "w", buffering=1)
pos = {}


def cb(msg):
    for n, p in zip(msg.name, msg.position):
        pos[n] = p
    if all(n in pos for n in NAMES):
        f.write(f"{time.time():.4f} " + " ".join(f"{pos[n]:.6f}" for n in NAMES) + "\n")


node.create_subscription(JointState, "/joint_states", cb, qos_profile_sensor_data)
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    f.close()
    node.destroy_node()
