"""Test tool: ONE small separate FollowJointTrajectory goal to the MOCK arm (the e2e "arm moved during the confirmation wait" case).
python3 nudge.py ARM DELTA_RAD   -- joint1 += DELTA over 1 s; prints the final joint1 position.  Run with the mock domain's env."""
import _domain_guard  # noqa: F401  (G8: exits unless ROS_DOMAIN_ID is an allowed test domain and ROS_LOCALHOST_ONLY=1)
import sys
import time

import rclpy
from control_msgs.action import FollowJointTrajectory as FJT
from builtin_interfaces.msg import Duration
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

arm, delta = sys.argv[1], float(sys.argv[2])
names = [f"{arm}_joint{i}" for i in range(1, 7)]
rclpy.init()
node = rclpy.create_node("vla_hub_e2e_nudge")
pos = {}
node.create_subscription(JointState, "/joint_states", lambda m: pos.update(zip(m.name, m.position)), qos_profile_sensor_data)
cli = ActionClient(node, FJT, f"/{arm}_trajectory_controller/follow_joint_trajectory")
t0 = time.time()
while (not all(n in pos for n in names) or not cli.server_is_ready()) and time.time() - t0 < 15:
    rclpy.spin_once(node, timeout_sec=0.05)
goal = FJT.Goal()
goal.trajectory.joint_names = names
q = [pos[n] for n in names]
q[0] += delta
pt = JointTrajectoryPoint(positions=q, velocities=[0.0] * 6, time_from_start=Duration(sec=1))
goal.trajectory.points.append(pt)
fut = cli.send_goal_async(goal)
rclpy.spin_until_future_complete(node, fut, timeout_sec=5)
gh = fut.result()
assert gh is not None and gh.accepted, "nudge goal not accepted"
rf = gh.get_result_async()
rclpy.spin_until_future_complete(node, rf, timeout_sec=10)
for _ in range(20):
    rclpy.spin_once(node, timeout_sec=0.05)
print(f"nudged {arm} joint1 by {delta} rad, now {pos[names[0]]:.5f}", flush=True)
node.destroy_node()
rclpy.shutdown()
