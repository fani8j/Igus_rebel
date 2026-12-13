#!/usr/bin/env python3
"""A small FAKE robot for the end-to-end test of the script run (TEST ONLY; one light node, no robot stack, no MoveIt, no ros2_control).

Publishes /joint_states (arm_right_joint1..6), two CompressedImage cameras (head 1920x1080, wrist 1280x720, 15 Hz) and serves a
FollowJointTrajectory action: a goal is "executed" by moving the published joints along its points in real time (--time-scale < 1
makes it faster); a cancel stops it.  Every goal / cancel / result is appended as one JSON line to --log.
Run with the workspace sourced and an isolated ROS_DOMAIN_ID + ROS_LOCALHOST_ONLY=1 (the test sets both explicitly)."""
import _domain_guard  # noqa: F401  (exits unless the ROS environment is an allowed test domain, localhost only)
import argparse
import json
import threading
import time

import cv2
import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import CompressedImage, JointState

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--prefix", default="arm_right_")
ap.add_argument("--controller", default="/arm_right_trajectory_controller/follow_joint_trajectory")
ap.add_argument("--head-topic", default="/camera/color/image_raw/compressed")
ap.add_argument("--wrist-topic", default="/arm_right/gripper_camera/image_raw/compressed")
ap.add_argument("--time-scale", type=float, default=1.0)
ap.add_argument("--start", default="0.1,0.0,0.9,0.0,0.7,0.0")
a = ap.parse_args()


def jpeg(w, h, label):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = np.linspace(40, 200, w, dtype=np.uint8)[None, :, None]
    cv2.putText(img, label, (w // 10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, w / 400, (255, 255, 255), 4)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


lock = threading.Lock()
names = [f"{a.prefix}joint{i}" for i in range(1, 7)]
q = [float(v) for v in a.start.split(",")]


def log(**kw):
    kw["t"] = time.time()
    with open(a.log, "a") as f:
        f.write(json.dumps(kw) + "\n")


rclpy.init()
node = rclpy.create_node("fake_infer_robot")
cb = ReentrantCallbackGroup()
js = node.create_publisher(JointState, "/joint_states", 10)
cams = [(node.create_publisher(CompressedImage, a.head_topic, 2), jpeg(1920, 1080, "head")), (node.create_publisher(CompressedImage, a.wrist_topic, 2), jpeg(1280, 720, "wrist"))]


def pub_js():
    m = JointState()
    m.header.stamp = node.get_clock().now().to_msg()
    m.name = names
    with lock:
        m.position = list(q)
    js.publish(m)


def pub_cams():
    for pub, data in cams:
        m = CompressedImage()
        m.header.stamp = node.get_clock().now().to_msg()
        m.format = "jpeg"
        m.data = data
        pub.publish(m)


def execute(gh):
    pts = gh.request.trajectory.points
    dur = [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in pts]
    log(event="goal", points=len(pts), duration_s=dur[-1] if dur else 0.0, target=list(pts[-1].positions) if pts else None)
    with lock:
        start = list(q)
    t0, prev_t, prev_q = time.monotonic(), 0.0, start
    for p, d in zip(pts, dur):
        seg_end = d * a.time_scale
        tgt = list(p.positions)
        while True:
            now = time.monotonic() - t0
            if gh.is_cancel_requested:
                log(event="cancel")
                gh.canceled()
                return FollowJointTrajectory.Result()
            frac = 1.0 if seg_end <= prev_t else min(1.0, max(0.0, (now - prev_t) / (seg_end - prev_t)))
            with lock:
                for i in range(6):
                    q[i] = prev_q[i] + (tgt[i] - prev_q[i]) * frac
            if frac >= 1.0:
                break
            time.sleep(0.02)
        prev_t, prev_q = seg_end, tgt
    log(event="done")
    gh.succeed()
    return FollowJointTrajectory.Result()


server = ActionServer(node, FollowJointTrajectory, a.controller, execute_callback=execute, goal_callback=lambda g: GoalResponse.ACCEPT,
                      cancel_callback=lambda g: CancelResponse.ACCEPT, callback_group=cb)
node.create_timer(1 / 50, pub_js, callback_group=cb)
node.create_timer(1 / 15, pub_cams, callback_group=cb)
log(event="ready")
ex = MultiThreadedExecutor(num_threads=4)
ex.add_node(node)
try:
    ex.spin()
except KeyboardInterrupt:
    pass
