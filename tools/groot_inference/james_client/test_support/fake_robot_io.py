#!/usr/bin/env python3
"""Fake peripherals for the mock end-to-end test: igus_rebel_msgs/HardwareState publisher (/igus_rebel/hardware_state, 10 Hz and
immediately on a change, reliable) and two CompressedImage JPEG cameras (head 1920x1080, wrist 1280x720, 15 Hz). Fault injection:
--ctrl FILE is a JSON dict polled at 100 Hz, e.g. {"mask": 2} / {"latched": true} / {"kinstate": 3} / {"silent": true} (stop publishing).
Run with the workspace sourced and an isolated ROS_DOMAIN_ID + ROS_LOCALHOST_ONLY=1."""
import argparse
import json
import os
import time

import cv2
import numpy as np
import rclpy
from igus_rebel_msgs.msg import HardwareState
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage


def make_jpeg(w, h, label):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = np.linspace(40, 200, w, dtype=np.uint8)[None, :, None]
    cv2.putText(img, f"{label} {w}x{h}", (w // 10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, w / 400, (255, 255, 255), 4)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--head-topic", default="/camera/color/image_raw/compressed")
    ap.add_argument("--wrist-topic", default="/arm_right/gripper_camera/image_raw/compressed")
    ap.add_argument("--hw-topic", default="/igus_rebel/hardware_state")
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("fake_robot_io")
    hw_pub = node.create_publisher(HardwareState, a.hw_topic, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    cams = [(node.create_publisher(CompressedImage, a.head_topic, 2), make_jpeg(1920, 1080, "head")),
            (node.create_publisher(CompressedImage, a.wrist_topic, 2), make_jpeg(1280, 720, "wrist"))]
    defaults = {"mask": 0, "latched": False, "kinstate": 0, "connected": True, "activated": True, "silent": False}
    state = dict(defaults)
    last_pub = last_cam = 0.0
    last_key = None

    def publish():
        m = HardwareState()
        m.header.stamp = node.get_clock().now().to_msg()
        m.component = "fake"
        m.connected, m.activated = state["connected"], state["activated"]
        m.latched = state["latched"]
        m.latch_reason = "injected" if m.latched else ""
        m.drives_disabled_mask = int(state["mask"])
        m.kinstate = int(state["kinstate"])
        m.status_fresh = True
        m.status_age_s = 0.01
        hw_pub.publish(m)

    while rclpy.ok():
        now = time.time()
        try:
            with open(a.ctrl) as f:
                new = {**defaults, **json.load(f)}   # keys missing from the file fall back to healthy defaults
            state.update(new)
        except (OSError, ValueError):
            pass
        key = json.dumps(state, sort_keys=True)
        if not state["silent"] and (now - last_pub >= 0.1 or key != last_key):
            publish()
            last_pub, last_key = now, key
        last_key = key
        if now - last_cam >= 1 / 15:
            last_cam = now
            for pub, jpg in cams:
                m = CompressedImage()
                m.header.stamp = node.get_clock().now().to_msg()
                m.format = "jpeg"
                m.data = jpg
                pub.publish(m)
        time.sleep(0.01)


if __name__ == "__main__":
    main()
