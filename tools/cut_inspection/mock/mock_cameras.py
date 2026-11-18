#!/usr/bin/env python3
"""MOCK publisher for the cut_inspection tests: the two wrist Gemini 305 topics, the scene Gemini 336 topics and
/dual_cut_coordinator/status.  MOCK ONLY: refuses ROS_DOMAIN_ID 11 (the real robot's domain) and anything but ROS_LOCALHOST_ONLY=1.

    ROS_DOMAIN_ID=207 ROS_LOCALHOST_ONLY=1 python3 mock_cameras.py [--cameras left,right,scene] [--coordinator idle|planned|executing|none]

Images carry a running counter and the topic name; stamps are the node clock (= what the real driver does with host-clock stamps).
Half-resolution (640x400 wrist, 480x270 scene) to keep the mock light.  Colour is rgb8, depth is 16UC1 millimetres (0.28 m plane with a hole), aligned to colour like the real drivers.
The coordinator state can be changed live: ros2 param set /mock_cin_cameras coordinator_state 4
"""
import argparse
import os
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

STATES = {"idle": 0, "planning": 1, "planned": 2, "waiting": 3, "executing": 4, "stopped": 5}


def main(argv=None):
    if os.environ.get("ROS_DOMAIN_ID", "") in ("", "11") or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
        raise SystemExit("mock only: set an unused ROS_DOMAIN_ID (never 11) and ROS_LOCALHOST_ONLY=1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", default="left,right,scene")
    ap.add_argument("--coordinator", default="idle", choices=list(STATES) + ["none"])
    ap.add_argument("--rate", type=float, default=5.0)
    args = ap.parse_args(argv)
    rclpy.init()
    node = Node("mock_cin_cameras")
    node.declare_parameter("coordinator_state", STATES.get(args.coordinator, 0))
    bridge_cv = None
    cams = {}
    for name in [c.strip() for c in args.cameras.split(",") if c.strip()]:
        if name == "scene":
            pre, w, h, frame = "/camera", 480, 270, "camera_color_optical_frame"
        else:
            pre, w, h, frame = f"/arm_{name}/wrist_camera", 640, 400, f"{name}_wrist_camera_color_optical_frame"
        K = [626.0 * w / 640 / 2, 0.0, w / 2, 0.0, 626.0 * w / 640 / 2, h / 2, 0.0, 0.0, 1.0]
        cams[name] = dict(pre=pre, w=w, h=h, frame=frame, K=K,
                          pc=node.create_publisher(Image, f"{pre}/color/image_raw", qos_profile_sensor_data),
                          pd=node.create_publisher(Image, f"{pre}/depth/image_raw", qos_profile_sensor_data),
                          pi=node.create_publisher(CameraInfo, f"{pre}/color/camera_info", qos_profile_sensor_data),
                          base=np.dstack([np.tile(np.linspace(30, 200, w, dtype=np.uint8), (h, 1)),
                                          np.tile(np.linspace(200, 30, h, dtype=np.uint8)[:, None], (1, w)),
                                          np.full((h, w), 90, np.uint8)]))
        d = np.full((h, w), 280, np.uint16)
        d[h // 3: h // 3 + 40, w // 3: w // 3 + 60] = 0
        cams[name]["depth"] = d
    status_pub = None
    if args.coordinator != "none":
        from dual_cut_msgs.msg import CoordinatorStatus
        status_pub = node.create_publisher(CoordinatorStatus, "/dual_cut_coordinator/status", 10)
        Status = CoordinatorStatus
    n = [0]

    def tick():
        n[0] += 1
        stamp = node.get_clock().now().to_msg()
        for name, c in cams.items():
            img = c["base"].copy()
            cv2.putText(img, f"MOCK {name} #{n[0]}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
            m = Image()
            m.header.stamp, m.header.frame_id = stamp, c["frame"]
            m.height, m.width, m.encoding, m.step = c["h"], c["w"], "rgb8", c["w"] * 3
            m.data = img.tobytes()
            c["pc"].publish(m)
            dm = Image()
            dm.header.stamp, dm.header.frame_id = stamp, c["frame"]
            dm.height, dm.width, dm.encoding, dm.step = c["h"], c["w"], "16UC1", c["w"] * 2
            dm.data = c["depth"].tobytes()
            c["pd"].publish(dm)
            ci = CameraInfo()
            ci.header.stamp, ci.header.frame_id = stamp, c["frame"]
            ci.width, ci.height = c["w"], c["h"]
            ci.k = c["K"]
            ci.d = [0.0] * 5
            ci.distortion_model = "plumb_bob"
            c["pi"].publish(ci)
        if status_pub is not None:
            s = Status()
            s.header.stamp = stamp
            s.state = int(node.get_parameter("coordinator_state").value)
            s.stop_latched = s.state == 5
            status_pub.publish(s)

    node.create_timer(1.0 / args.rate, tick)
    print(f"mock_cin_cameras: publishing {list(cams)} at {args.rate} Hz, coordinator {args.coordinator}", flush=True)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
