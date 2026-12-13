"""Test-only intruder (domain 143).  python3 intruder.py MODE [ARM] [CTLFILE]
  pub          creates a publisher on /<ARM>_trajectory_controller/joint_trajectory (publishes nothing)
  hijack1|2    publishes a one-point / two-point hold trajectory (current pose) on that topic when the control file contains "go"
  client       creates a FollowJointTrajectory action client for ARM (a send_goal client on the graph), sends nothing
  movejoint    creates a client of /igus_rebel_<side>/move_joint's send_goal service
  coordinator  a node named dual_cut_coordinator
  topicmove    publishes a long trajectory (+0.3 rad on joint1) on the controller topic and re-sends the burst only when ITS OWN
               /joint_states subscription shows no rise of joint1 within TOPICMOVE_RETRY_S (bounded by TOPICMOVE_MAX_S), then waits 1 s and EXITS:
               the publisher is gone, no action goal exists, the controller keeps moving (foreign motion the status topic can not show).
               Round 5: one 5-message burst right after the discovery match was sometimes lost between a matched publisher and the
               controller (the arm never moved, scan_results/.../round4/lead_rerun/simreal_e2e_run1), so the marker is printed only
               after the motion was SEEN; when it never is, the process prints "topicmove FAILED" and exits 3.
  goal         sends a long FollowJointTrajectory goal to ARM (a foreign goal, moves that arm slowly) when "go" is in the control file
"""
import _domain_guard  # noqa: F401  (G8: exits unless ROS_DOMAIN_ID is an allowed test domain and ROS_LOCALHOST_ONLY=1)
import os
import sys
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory as FJT
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

mode = sys.argv[1]
arm = sys.argv[2] if len(sys.argv) > 2 else "arm_left"
ctl = sys.argv[3] if len(sys.argv) > 3 else None
names = [f"{arm}_joint{i}" for i in range(1, 7)]
rclpy.init()
node = rclpy.create_node("dual_cut_coordinator" if mode == "coordinator" else f"e2e_intruder_{mode}_{arm}")
pos = {}
node.create_subscription(JointState, "/joint_states", lambda m: pos.update(zip(m.name, m.position)), qos_profile_sensor_data)
pub = cli = mv = None
if mode in ("pub", "hijack1", "hijack2", "topicmove"):
    pub = node.create_publisher(JointTrajectory, f"/{arm}_trajectory_controller/joint_trajectory", 10)
if mode in ("client", "goal"):
    cli = ActionClient(node, FJT, f"/{arm}_trajectory_controller/follow_joint_trajectory")
if mode == "movejoint":
    from control_msgs.action import FollowJointTrajectory as _F
    # a generic action client of the move_joint action needs its type; a send_goal service client of any type with that name is
    # what the graph shows, so use the FJT type on the move_joint action name
    mv = ActionClient(node, FJT, f"/igus_rebel_{arm.split('_')[1]}/move_joint")
done = False
tm = None
TOPICMOVE_MAX_S = 45.0                  # bounded re-publishing
TOPICMOVE_RETRY_S = 10.0                # a 120 s cubic trajectory rises 0.0005 rad after ~3 s: nothing for 10 s = the message was lost
TOPICMOVE_SEEN_RAD = 0.0005             # joint1 must have RISEN this far above its lowest value since the first burst
print(f"intruder {mode} up", flush=True)
while rclpy.ok():
    rclpy.spin_once(node, timeout_sec=0.05)
    go = ctl is not None and os.path.exists(ctl) and "go" in open(ctl).read()
    if go and not done and all(n in pos for n in names):
        q = [pos[n] for n in names]
        if mode == "topicmove":
            # A one-shot VOLATILE message sent before discovery is silently lost; a matched publisher can still lose a burst (round 5).
            # Do not acknowledge publication until the controller subscriber is matched AND the arm is seen moving.
            if pub.get_subscription_count() == 0:
                continue
            if tm is None:
                m = JointTrajectory()
                m.joint_names = names
                q2 = list(q)
                q2[0] += 0.3
                duration = int(sys.argv[4]) if len(sys.argv) > 4 else 30
                m.points = [JointTrajectoryPoint(positions=q2, velocities=[0.0] * 6, time_from_start=Duration(sec=duration))]
                tm = {"msg": m, "t0": time.monotonic(), "sent": None, "n": 0, "lo": pos[names[0]]}
            tm["lo"] = min(tm["lo"], pos[names[0]])
            if pos[names[0]] - tm["lo"] > TOPICMOVE_SEEN_RAD:         # rising joint1: the controller took the trajectory
                time.sleep(1.0)
                print(f"topicmove published; exiting (joint1 rose {pos[names[0]] - tm['lo']:+.4f} rad after {tm['n']} burst(s), "
                      f"{time.monotonic() - tm['t0']:.1f} s)", flush=True)
                break
            if time.monotonic() - tm["t0"] > TOPICMOVE_MAX_S:
                print(f"topicmove FAILED: joint1 did not rise after {tm['n']} burst(s) in {TOPICMOVE_MAX_S:g} s "
                      f"(subscriptions {pub.get_subscription_count()})", flush=True)
                sys.exit(3)
            if tm["sent"] is None or time.monotonic() - tm["sent"] >= TOPICMOVE_RETRY_S:
                # a burst; sent AGAIN only when nothing rose for TOPICMOVE_RETRY_S (a new message restarts the trajectory from the
                # current state, so re-sending while it is already moving would only delay it: the start of a cubic is very slow)
                for _ in range(3):
                    pub.publish(tm["msg"])
                    rclpy.spin_once(node, timeout_sec=0.05)
                tm["sent"] = time.monotonic()
                tm["n"] += 1
            continue
        if mode in ("hijack1", "hijack2"):
            m = JointTrajectory()
            m.joint_names = names
            p = JointTrajectoryPoint(positions=q, velocities=[0.0] * 6)
            m.points = [p]
            if mode == "hijack2":
                m.points.append(JointTrajectoryPoint(positions=q, velocities=[0.0] * 6, time_from_start=Duration(sec=20)))
            pub.publish(m)
            print("hijack published", time.time(), flush=True)
            done = True
        elif mode == "goal" and cli.server_is_ready():
            g = FJT.Goal()
            g.trajectory.joint_names = names
            q2 = list(q)
            q2[0] += 0.3
            g.trajectory.points = [JointTrajectoryPoint(positions=q2, velocities=[0.0] * 6, time_from_start=Duration(sec=30))]
            cli.send_goal_async(g)
            print("foreign goal sent", time.time(), flush=True)
            done = True
