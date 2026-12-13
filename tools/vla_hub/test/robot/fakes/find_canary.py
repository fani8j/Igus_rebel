"""Test tool (domain 143 only): find a collision CANARY per arm against the real move_group (plan-only) of the dual-table MOCK stack.
A canary is a joint state inside the URDF limits (minus 5 deg) that /check_state_validity reports invalid with the other arm at its live
pose, whose +-2 deg neighbours (every joint) are also invalid, and whose contacts name the table or the arm itself (base / own links).
python3 find_canary.py OUT.json"""
import _domain_guard  # noqa: F401  (G8: exits unless ROS_DOMAIN_ID is an allowed test domain and ROS_LOCALHOST_ONLY=1)
import itertools
import json
import math
import sys
import time
from pathlib import Path

import rclpy
from moveit_msgs.srv import GetStateValidity
from sensor_msgs.msg import JointState
from rclpy.qos import qos_profile_sensor_data

HUB = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HUB.parent / "mocap_dataset"))
from lerobot_to_plan import DEFAULT_URDF, urdf_limits  # noqa: E402

rclpy.init()
node = rclpy.create_node("vla_hub_find_canary")
pos = {}
node.create_subscription(JointState, "/joint_states", lambda m: pos.update(zip(m.name, m.position)), qos_profile_sensor_data)
cli = node.create_client(GetStateValidity, "/check_state_validity")
t0 = time.time()
while (not cli.service_is_ready() or len(pos) < 12) and time.time() - t0 < 60:
    rclpy.spin_once(node, timeout_sec=0.1)
assert cli.service_is_ready(), "no /check_state_validity (move_group not up)"
lim = urdf_limits(Path(DEFAULT_URDF))


def query(arm, q):
    req = GetStateValidity.Request()
    req.group_name = arm
    names = sorted(pos)
    req.robot_state.joint_state.name = names
    vals = dict(pos)
    for i, v in enumerate(q, start=1):
        vals[f"{arm}_joint{i}"] = float(v)
    req.robot_state.joint_state.position = [vals[n] for n in names]
    f = cli.call_async(req)
    rclpy.spin_until_future_complete(node, f, timeout_sec=10)
    r = f.result()
    return r.valid, [(c.contact_body_1, c.contact_body_2) for c in r.contacts]


out = {"limits_deg": {"min": [round(math.degrees(x), 1) for x in lim[:, 0]], "max": [round(math.degrees(x), 1) for x in lim[:, 1]]}}
margin = math.radians(5.0)
for arm in ("arm_left", "arm_right"):
    lo, hi = lim[:, 0] + margin, lim[:, 1] - margin
    mid = (lo + hi) / 2
    cands = []
    for j2, j3, j5 in itertools.product([lo[1], mid[1], hi[1]], [lo[2], mid[2], hi[2]], [lo[4], hi[4]]):
        for j1 in (0.0, lo[0], hi[0]):
            q = mid.copy()
            q[0], q[1], q[2], q[4] = j1, j2, j3, j5
            cands.append(q)
    best = None
    for q in cands:
        valid, contacts = query(arm, q)
        if valid:
            continue
        names = [b for c in contacts for b in c]
        tag = [n for n in names if "table" in n.lower() or "base" in n.lower() or n.startswith(arm)]
        if not tag:
            continue
        robust = True
        for i in range(6):
            for d in (-math.radians(2), math.radians(2)):
                q2 = q.copy()
                q2[i] = min(max(q2[i] + d, lo[i]), hi[i])
                if query(arm, q2)[0]:
                    robust = False
        if robust:
            best = {"q_rad": [round(float(x), 4) for x in q], "q_deg": [round(math.degrees(x), 1) for x in q], "contacts": contacts[:4]}
            break
    out[arm] = best
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(json.dumps(out))
node.destroy_node()
rclpy.shutdown()
