"""Test-only: park BOTH mock arms at the zero pose with separate FollowJointTrajectory goals (the e2e does this between scenarios, with
real enable switched off).  python3 goto.py [DURATION_S]   Prints 'parked' when both goals are done."""
import _domain_guard  # noqa: F401  (G8: exits unless ROS_DOMAIN_ID is an allowed test domain and ROS_LOCALHOST_ONLY=1)
import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory as FJT
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint

dur = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
force = "--force" in sys.argv[2:]
rclpy.init()
node = rclpy.create_node("vla_hub_e2e_goto")
pos = {}
node.create_subscription(JointState, "/joint_states", lambda m: pos.update(zip(m.name, m.position)), qos_profile_sensor_data)
arms = ["arm_left", "arm_right"]
clis = {a: ActionClient(node, FJT, f"/{a}_trajectory_controller/follow_joint_trajectory") for a in arms}
t0 = time.time()
while time.time() - t0 < 20 and not (all(c.server_is_ready() for c in clis.values()) and all(f"{a}_joint1" in pos for a in arms)):
    rclpy.spin_once(node, timeout_sec=0.05)
futs = {}
for a in arms:
    names = [f"{a}_joint{i}" for i in range(1, 7)]
    q = [pos[n] for n in names]
    if not force and max(abs(x) for x in q) < 0.01:
        continue
    g = FJT.Goal()
    g.trajectory.joint_names = names
    g.trajectory.points = [JointTrajectoryPoint(positions=q, velocities=[0.0] * 6, time_from_start=Duration(sec=0)),
                           JointTrajectoryPoint(positions=[0.0] * 6, velocities=[0.0] * 6, time_from_start=Duration(sec=int(dur)))]
    futs[a] = clis[a].send_goal_async(g)
res = {}
t0 = time.time()
while time.time() - t0 < dur + 15 and (len(res) < len(futs)):
    rclpy.spin_once(node, timeout_sec=0.05)
    for a, f in futs.items():
        if f.done() and a not in res:
            gh = f.result()
            res[a] = gh.get_result_async() if gh.accepted else None
rf = [r for r in res.values() if r is not None]
t0 = time.time()
while time.time() - t0 < dur + 15 and not all(r.done() for r in rf):
    rclpy.spin_once(node, timeout_sec=0.05)
for _ in range(40):
    rclpy.spin_once(node, timeout_sec=0.05)
print("parked", {a: round(max(abs(pos[f"{a}_joint{i}"]) for i in range(1, 7)), 4) for a in arms}, flush=True)
node.destroy_node()
rclpy.shutdown()
