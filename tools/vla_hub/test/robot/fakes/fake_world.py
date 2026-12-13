"""Test-only fake world for the simreal e2e (domain 143, never used by production code): fake hardware evidence next to the real
dual-table MOCK stack.  One process, one node.

  * /fake_cm/list_hardware_components   components arm_left_hw / arm_right_hw of class Igus/Rebel owning the joints (state active)
  * /fake_cm/list_controllers           both trajectory controllers `active` (CTL "controllers_inactive": left controller inactive)
  * /fake_robot_description             transient-local String with ros2_control components and robot_ip parameters
  * /igus_rebel_left|right/hardware_state   HardwareState at 10 Hz (healthy; modes via the control file)
  * /check_state_validity               moveit_msgs/GetStateValidity: valid unless scripted

Control file (one JSON object per line, the last line wins per key):
  {"hw": {"arm_left": "healthy|frozen|move_active|latched|silent", "arm_right": ...}}
  {"validity": {"now_bad": false, "bad": [arm_joint1_min_deg, arm_joint1_max_deg] | null, "delay_s": 0.0, "joint": "arm_right_joint1"}}
  {"cm": {"controllers_inactive": false, "ips": {"arm_left_hw": "192.168.3.11", ...}}}
python3 fake_world.py CTLFILE
"""
import _domain_guard  # noqa: F401  (G8: exits unless ROS_DOMAIN_ID is an allowed test domain and ROS_LOCALHOST_ONLY=1)
import json
import math
import os
import sys
import time

import rclpy
from controller_manager_msgs.msg import ControllerState, HardwareComponentState, HardwareInterface
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents
from igus_rebel_msgs.msg import HardwareState
from moveit_msgs.msg import ContactInformation
from moveit_msgs.srv import GetStateValidity
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

CTL = sys.argv[1]
ARMS = {"arm_left": "192.168.3.11", "arm_right": "192.168.3.12"}
state = {"hw": {a: "healthy" for a in ARMS}, "validity": {"now_bad": False, "bad": None, "delay_s": 0.0, "joint": "arm_right_joint1"},
         "cm": {"controllers_inactive": False, "ips": {f"{a}_hw": ip for a, ip in ARMS.items()}}}
pos = {"n": 0}
rclpy.init()
node = rclpy.create_node("vla_hub_e2e_fake_world")
seq = {a: 1000 for a in ARMS}
frozen_seq = {}


seen_lines = set()


def read_ctl():
    if not os.path.exists(CTL):
        return
    for line in open(CTL).read().splitlines():
        try:
            o = json.loads(line)
        except ValueError:
            continue
        for k, v in o.items():
            if isinstance(v, dict) and isinstance(state.get(k), dict):
                state[k].update(v)
                if k == "validity" and line not in seen_lines:
                    pos["n"] = 0                                  # a new validity script restarts the call counter (call 1 = current state)
        seen_lines.add(line)


def hw_comps(req, res):
    names = {a: [f"{a}_joint{i}" for i in range(1, 7)] for a in ARMS}
    for a in ARMS:
        c = HardwareComponentState()
        c.name, c.type, c.class_type = f"{a}_hw", "system", "Igus/Rebel"
        c.state.id, c.state.label = 3, "active"
        c.command_interfaces = [HardwareInterface(name=f"{j}/position", is_available=True, is_claimed=False) for j in names[a]]
        c.state_interfaces = [HardwareInterface(name=f"{j}/position", is_available=True, is_claimed=False) for j in names[a]]
        res.component.append(c)
    return res


def controllers(req, res):
    for a in ARMS:
        c = ControllerState()
        c.name = f"{a}_trajectory_controller"
        c.state = "inactive" if (state["cm"]["controllers_inactive"] and a == "arm_left") else "active"
        c.type = "joint_trajectory_controller/JointTrajectoryController"
        res.controller.append(c)
    return res


pending = []


def validity(req, res):
    v = state["validity"]
    js = req.robot_state.joint_state
    q = dict(zip(js.name, js.position))
    arm = req.group_name
    bad = False
    if abs(q.get(f"{arm}_joint1", 0.0) - 3.0) < 1e-6:        # the canary of the simreal config: always invalid, not counted
        res.valid = False
        c = ContactInformation()
        c.contact_body_1, c.contact_body_2 = f"{arm}_link2", "table"
        res.contacts = [c]
        return res
    pos["n"] += 1
    if v.get("now_bad") and pos["n"] == 1:
        bad = True
    if v.get("bad") and pos["n"] > 1:
        j = q.get(v.get("joint", f"{arm}_joint1"))
        if j is not None and v["bad"][0] <= math.degrees(j) <= v["bad"][1]:
            bad = True
    if v.get("delay_s"):
        time.sleep(float(v["delay_s"]))
    if abs(q.get(f"{arm}_joint1", 0.0) - 3.0) < 1e-6:        # the canary of the simreal config: a scene that sees collisions reports it invalid
        bad = True
    res.valid = not bad
    if bad:
        c = ContactInformation()
        c.contact_body_1, c.contact_body_2 = f"{arm}_link4", "carton"
        res.contacts = [c]
    return res


node.create_service(ListHardwareComponents, "/fake_cm/list_hardware_components", hw_comps)
node.create_service(ListControllers, "/fake_cm/list_controllers", controllers)
node.create_service(GetStateValidity, "/check_state_validity", validity)
desc_pub = node.create_publisher(String, "/fake_robot_description", QoSProfile(
    depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
hw_pub = {a: node.create_publisher(HardwareState, f"/igus_rebel_{a.split('_')[1]}/hardware_state",
                                   QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)) for a in ARMS}
last_desc = [None]


def publish_desc():
    d = "<robot name='x'>" + "".join(f"<ros2_control name='{n}' type='system'><hardware><plugin>Igus/Rebel</plugin>"
                                     f"<param name='robot_ip'>{ip}</param></hardware></ros2_control>" for n, ip in state["cm"]["ips"].items()) + "</robot>"
    if d != last_desc[0]:
        last_desc[0] = d
        desc_pub.publish(String(data=d))


def tick():
    read_ctl()
    publish_desc()
    for a in ARMS:
        mode = state["hw"][a]
        if mode == "silent":
            continue
        m = HardwareState()
        m.header.stamp = node.get_clock().now().to_msg()
        m.component = f"{a}_hw"
        m.connected, m.activated, m.status_fresh = True, True, True
        m.status_age_s = 0.01
        if mode != "frozen":
            seq[a] += 1
        m.status_sequence = seq[a]
        m.latched = mode == "latched"
        m.latch_reason = "fake latch" if m.latched else ""
        m.move_active = mode == "move_active"
        hw_pub[a].publish(m)


node.create_timer(0.1, tick)
print("fake world up", flush=True)
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    node.destroy_node()
