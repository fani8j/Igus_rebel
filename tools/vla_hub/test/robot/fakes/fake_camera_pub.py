"""Fake camera for the recorder tests: publishes sensor_msgs/CompressedImage (JPEG files of a directory, cycled) on a topic.

    fake_camera_pub.py TOPIC FPS JPEG_DIR [SECONDS]

Publishes at FPS with the header stamp = now; stops publishing after SECONDS (default: never) but stays alive (a camera that stops
delivering).  A topic that must stay SILENT is simply not started.  Test domain only (the guard import comes first)."""
import _domain_guard  # noqa: F401  (G8: exits unless ROS_DOMAIN_ID is an allowed test domain and ROS_LOCALHOST_ONLY=1)
import sys
import time
from pathlib import Path

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

topic, fps, jdir = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
seconds = float(sys.argv[4]) if len(sys.argv) > 4 else None
frames = [p.read_bytes() for p in sorted(jdir.glob("*.jpg"))]
if not frames:
    sys.exit("no jpg in " + str(jdir))
rclpy.init()
node = rclpy.create_node("e2e_fake_camera_" + topic.strip("/").replace("/", "_"))
pub = node.create_publisher(CompressedImage, topic, qos_profile_sensor_data)
print(f"fake camera {topic} {fps:g} fps, {len(frames)} frames", flush=True)
t0 = time.monotonic()
n = 0
stopped_said = False
while rclpy.ok():
    now = time.monotonic()
    if seconds is None or now - t0 < seconds:
        if now - t0 >= n / fps:
            m = CompressedImage()
            m.header.stamp = node.get_clock().now().to_msg()
            m.header.frame_id = "fake"
            m.format = "jpeg"
            m.data = frames[n % len(frames)]
            pub.publish(m)
            n += 1
    elif not stopped_said:
        print(f"fake camera {topic}: stopped publishing after {n} frames", flush=True)
        stopped_said = True
    rclpy.spin_once(node, timeout_sec=0.005)
