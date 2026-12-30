"""ROS 2 node skeleton around tools/spine_pose_converter.py (NOT run on any robot; tested offline only through the converter).  NEW file.

Input   ~/detection : std_msgs/String JSON  {"frame_id", "stamp", "product", "point_uv": [u, v], "corners_uv": [[u, v] x 4]}   (stand-in for the vision team's message; replace by their msg type)
        depth image : sensor_msgs/Image 32FC1 (m) or 16UC1 (mm), aligned to the colour image, SAME stamp as the detection (the node keeps the last N images and takes the one with the matching stamp, tolerance 0.05 s)
        camera info : sensor_msgs/CameraInfo (K, D) of the colour camera
        TF          : T(robot_frame <- optical frame) from the hand-eye calibration (tf2), robot_frame default 'd200_base_footprint'
Output  ~/spine_pose : geometry_msgs/PoseStamped in robot_frame (x lateral, y into the shelf, z up)  +  ~/quality : std_msgs/String JSON (gates, plane residual, valid share, ...).
        ok = False -> nothing is published on ~/spine_pose (reject = do not move); the quality message says why.
Run (isolated domain, plan only):  export ROS_DOMAIN_ID=174 ROS_LOCALHOST_ONLY=1; python3 tools/spine_pose_node.py --ros-args -p depth_topic:=/camera/depth/image_raw ...
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spine_pose_converter as spc  # noqa: E402


def pose_to_msg_fields(T):
    from scipy.spatial.transform import Rotation as Rot
    q = Rot.from_matrix(T[:3, :3]).as_quat()
    return T[:3, 3].tolist(), q.tolist()


def process(depth, cam_K, cam_D, size, T_robot_cam, det_json, cfg=None):
    """pure function used by the node and by the tests: returns (pose 4x4 or None, quality dict)"""
    det = spc.Detection(tuple(det_json['point_uv']), np.array(det_json['corners_uv'], float), det_json['product'], det_json.get('frame_id', ''), det_json.get('stamp', 0.0))
    res = spc.convert(depth, det, spc.CameraInfo(np.array(cam_K, float).reshape(3, 3), np.array(cam_D, float), tuple(size)), np.array(T_robot_cam, float), cfg)
    return res['pose'], res['quality']


def main():
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    from sensor_msgs.msg import Image, CameraInfo
    from geometry_msgs.msg import PoseStamped
    import tf2_ros
    from collections import deque

    class SpinePoseNode(Node):
        def __init__(self):
            super().__init__('spine_pose_converter')
            self.declare_parameter('robot_frame', 'd200_base_footprint')
            self.declare_parameter('depth_topic', '/camera/aligned_depth_to_color/image_raw')
            self.declare_parameter('info_topic', '/camera/color/camera_info')
            self.depth = deque(maxlen=20)
            self.info = None
            self.tfb = tf2_ros.Buffer()
            self.tfl = tf2_ros.TransformListener(self.tfb, self)
            self.create_subscription(Image, self.get_parameter('depth_topic').value, lambda m: self.depth.append(m), 5)
            self.create_subscription(CameraInfo, self.get_parameter('info_topic').value, self.on_info, 1)
            self.create_subscription(String, '~/detection', self.on_det, 5)
            self.pub = self.create_publisher(PoseStamped, '~/spine_pose', 1)
            self.pubq = self.create_publisher(String, '~/quality', 1)

        def on_info(self, m):
            self.info = m

        def on_det(self, m):
            from scipy.spatial.transform import Rotation as Rot
            d = json.loads(m.data)
            stamp = d.get('stamp', 0.0)
            img = min(self.depth, key=lambda i: abs(i.header.stamp.sec + i.header.stamp.nanosec * 1e-9 - stamp), default=None)
            if img is None or self.info is None or abs(img.header.stamp.sec + img.header.stamp.nanosec * 1e-9 - stamp) > 0.05:
                self.pubq.publish(String(data=json.dumps(dict(ok=False, reasons=['no depth frame with the detection stamp / no camera info']))))
                return
            arr = np.frombuffer(img.data, np.float32 if img.encoding == '32FC1' else np.uint16).reshape(img.height, img.width).astype(np.float32)
            if img.encoding != '32FC1':
                arr = arr * 1e-3
            tf = self.tfb.lookup_transform(self.get_parameter('robot_frame').value, img.header.frame_id, rclpy.time.Time())
            t, q = tf.transform.translation, tf.transform.rotation
            T = np.eye(4)
            T[:3, :3] = Rot.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            T[:3, 3] = [t.x, t.y, t.z]
            pose, qual = process(arr, self.info.k, self.info.d, (self.info.width, self.info.height), T, d)
            self.pubq.publish(String(data=json.dumps(qual, default=float)))
            if pose is not None:
                p, qq = pose_to_msg_fields(pose)
                msg = PoseStamped()
                msg.header.frame_id = self.get_parameter('robot_frame').value
                msg.header.stamp = img.header.stamp
                msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = p
                msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = qq
                self.pub.publish(msg)

    rclpy.init()
    rclpy.spin(SpinePoseNode())


if __name__ == '__main__':
    main()
