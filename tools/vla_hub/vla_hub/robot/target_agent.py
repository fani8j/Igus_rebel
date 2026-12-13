"""Long-lived helper per target:

    python3 -m vla_hub.robot.target_agent --target mock [--targets-config PATH]

A MOCK target gets the monitor / software stop below.  A REAL target (expected hardware is not the mock plugin) is handed to
vla_hub.robot.guard, the motion-lease guard (same command line; see that module).

Refuses to start (exit 2, one JSON line) for a target that does not allow motion, that is a real target which is not real_ready, a
mock target on ROS domain 11, or when the process env is not exactly the target's ROS_DOMAIN_ID / ROS_LOCALHOST_ONLY.

stdout: one JSON status line at 2 Hz  {"event":"status", hardware[], hardware_ok, arms{arm:{action_available, joints, joint_age_s,
        trajectory_publishers[]}}, node_count, ...}; cancel attempts are reported as {"event":"cancel",...} lines.
stdin : {"cmd":"cancel_all","arm":"arm_right"|"arm_left"|"all"}  cancel ALL goals of the arm's FollowJointTrajectory action
                                                                (cancel service, zero goal id + zero stamp), repeated at +0.5 s, +1.5 s
        {"cmd":"quit"}                                          (EOF = quit)

It is a monitor and a software stop only.  It NEVER sends a goal and NEVER publishes a trajectory (it has no publisher and no
action client; tests inspect this module for that).  A software stop is not an e-stop.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import sys
import threading
import time

from . import hwcheck as H
from . import targets as T

STATUS_PERIOD_S = 0.5
HW_PERIOD_S = 2.0
CANCEL_DELAYS_S = (0.0, 0.5, 1.5)


def emit(lock, obj):
    line = json.dumps(obj, separators=(",", ":"))
    with lock:
        try:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--targets-config", default=str(T.DEFAULT_CONFIG))
    a = ap.parse_args(argv)
    lock = threading.Lock()
    try:
        tg = T.get_target(T.load_targets(a.targets_config), a.target)
        probs = T.motion_problems(tg)
    except (T.TargetError, OSError) as e:
        emit(lock, {"event": "refused", "reason": str(e)})
        return 2
    if probs:
        emit(lock, {"event": "refused", "target": tg.name, "reason": "; ".join(probs)})
        return 2
    if not tg.is_mock:                              # real path: the guard (own module, same rules: no publisher, no goal)
        from . import guard
        return guard.main(argv, tg)

    import rclpy
    from action_msgs.srv import CancelGoal
    from controller_manager_msgs.srv import ListHardwareComponents
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("vla_hub_target_agent")
    stop = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, lambda *_: stop.set())

    pos, rx = {}, {}
    topics = {spec.state_topic for spec in tg.arms.values()}

    def on_state(msg):
        now = time.monotonic()
        for n, p in zip(msg.name, msg.position):
            pos[n], rx[n] = float(p), now
    for topic in sorted(topics):
        node.create_subscription(JointState, topic, on_state, qos_profile_sensor_data)

    cancel_clients = {arm: node.create_client(CancelGoal, f"{spec.action}/_action/cancel_goal") for arm, spec in tg.arms.items()}
    hw = {"components": [], "ok": False, "detail": "not queried yet", "t": None, "inflight": None, "fut": None}
    hw_cli = node.create_client(ListHardwareComponents, H.SERVICE)
    cmds: queue.Queue = queue.Queue()

    def reader():
        for line in sys.stdin:
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                cmds.put(obj)
        cmds.put({"cmd": "quit"})
    threading.Thread(target=reader, daemon=True).start()

    pending = []                                    # (due monotonic, arm, attempt)
    inflight = []                                   # (arm, attempt, future)

    def schedule_cancel(arm):
        t0 = time.monotonic()
        for i, d in enumerate(CANCEL_DELAYS_S):
            pending.append((t0 + d, arm, i + 1))

    def status_line():
        now = time.monotonic()
        arms = {}
        for arm, spec in tg.arms.items():
            ages = [now - rx[j] for j in spec.joint_names if j in rx]
            have = len(ages) == len(spec.joint_names)
            topic = spec.action.rsplit("/", 1)[0] + "/joint_trajectory"
            try:
                pubs = [p.node_name for p in node.get_publishers_info_by_topic(topic)]
            except Exception:                           # noqa: BLE001
                pubs = None
            arms[arm] = {"action_available": bool(cancel_clients[arm].service_is_ready()),
                         "joints": [pos[j] for j in spec.joint_names] if have else None,
                         "joint_age_s": max(ages) if have else None,
                         "trajectory_topic": topic, "trajectory_publishers": pubs}
        try:
            nodes = node.get_node_names_and_namespaces()
            node_count, node_names = len(nodes), sorted(f"{ns.rstrip('/')}/{n}" for n, ns in nodes)
        except Exception:                               # noqa: BLE001
            node_count, node_names = None, []
        return {"event": "status", "target": tg.name, "domain": tg.ros_domain_id, "t": time.time(),
                "hardware": [{"name": c["name"], "class_type": c["class_type"], "state": c["state"]} for c in hw["components"]],
                "hardware_ok": bool(hw["ok"]), "hardware_detail": hw["detail"],
                "hardware_age_s": None if hw["t"] is None else now - hw["t"],
                "expected_hardware": tg.expected_hardware, "arms": arms, "node_count": node_count, "nodes": node_names,
                "pid": os.getpid()}

    emit(lock, {"event": "started", "target": tg.name, "domain": tg.ros_domain_id, "pid": os.getpid()})
    next_status = next_hw = 0.0
    try:
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.02)
            now = time.monotonic()
            while True:
                try:
                    c = cmds.get_nowait()
                except queue.Empty:
                    break
                if c.get("cmd") == "quit":
                    stop.set()
                elif c.get("cmd") == "cancel_all":
                    arm = c.get("arm")
                    arms = list(tg.arms) if arm == "all" else [arm] if arm in tg.arms else []
                    if not arms:
                        emit(lock, {"event": "cancel", "arm": arm, "ok": False, "error": "unknown arm"})
                    for x in arms:
                        schedule_cancel(x)
            for item in [p for p in pending if p[0] <= now]:
                pending.remove(item)
                _, arm, attempt = item
                cl = cancel_clients[arm]
                if not cl.service_is_ready():
                    emit(lock, {"event": "cancel", "arm": arm, "attempt": attempt, "ok": False,
                                "error": "cancel service not available"})
                    continue
                inflight.append((arm, attempt, cl.call_async(CancelGoal.Request()), now))   # zero goal id + zero stamp = all goals
            for item in list(inflight):
                arm, attempt, fut, t_sent = item
                if fut.done():
                    inflight.remove(item)
                    if fut.exception() is not None:
                        emit(lock, {"event": "cancel", "arm": arm, "attempt": attempt, "ok": False, "error": str(fut.exception())})
                    else:
                        r = fut.result()
                        emit(lock, {"event": "cancel", "arm": arm, "attempt": attempt, "ok": True, "return_code": int(r.return_code),
                                    "goals_canceling": len(r.goals_canceling), "latency_s": now - t_sent})
                elif now - t_sent > 3.0:
                    inflight.remove(item)
                    emit(lock, {"event": "cancel", "arm": arm, "attempt": attempt, "ok": False, "error": "no answer within 3 s"})
            if hw["fut"] is not None and hw["fut"].done():
                f, hw["fut"] = hw["fut"], None
                if f.exception() is None:
                    comps = H.components_from_response(f.result())
                    ev = H.evaluate_hardware(comps, [j for s in tg.arms.values() for j in s.joint_names], tg.expected_hardware)
                    hw.update(components=comps, ok=ev["ok"], detail=ev["detail"], t=now)
                else:
                    hw.update(ok=False, detail=f"list_hardware_components failed: {f.exception()}")
            if now >= next_hw and hw["fut"] is None:
                next_hw = now + HW_PERIOD_S
                if hw_cli.service_is_ready():
                    hw["fut"] = hw_cli.call_async(ListHardwareComponents.Request())
                else:
                    hw.update(components=[], ok=False, detail=f"{H.SERVICE} not available", t=None)
            if now >= next_status:
                next_status = now + STATUS_PERIOD_S
                emit(lock, status_line())
    finally:
        emit(lock, {"event": "exit", "reason": "quit/signal"})
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
