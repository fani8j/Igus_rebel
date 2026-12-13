#!/usr/bin/env python3
"""(mock only) send one FollowJointTrajectory goal to the given 6 joint angles; used to reset the mock arm between demos."""
import sys
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from trajectory_msgs.msg import JointTrajectoryPoint

rclpy.init()
n = rclpy.create_node("move_to_start")
c = ActionClient(n, FollowJointTrajectory, "/rebel_arm_trajectory_controller/follow_joint_trajectory")
assert c.wait_for_server(10)
g = FollowJointTrajectory.Goal()
g.trajectory.joint_names = [f"joint{i}" for i in range(1, 7)]
g.trajectory.points = [JointTrajectoryPoint(positions=[float(v) for v in sys.argv[2:8]])]
g.trajectory.points[0].time_from_start.sec = int(float(sys.argv[1]))
h = c.send_goal_async(g)
rclpy.spin_until_future_complete(n, h)
r = h.result().get_result_async()
rclpy.spin_until_future_complete(n, r)
print("move_to_start result", r.result().result.error_code)
rclpy.shutdown()
