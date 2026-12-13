#!/usr/bin/env python3
"""Knife supervisor for the step-by-step left cut: the ONLY writer of the knife output while a step session runs.

Why a separate process: the knife ON must not depend on the CLI that switched it on (it exits between steps, it can be
killed, the terminal can close). The supervisor keeps the knife ON only while all of this holds, otherwise it switches it
OFF by itself and keeps retrying (loudly) until the OFF write is confirmed:
  * bounded lifetime: OFF `max_on_s` after the (re-)armed ON (the CLI computes the planned remaining duration through the
    FINISH step + margin, hard cap 90 s; every step of the range re-arms it);
  * the executor's heartbeat (`/box_h_cut_executor/step_heartbeat`, 2 Hz, carries the session id) is alive and of the
    same session; ON is refused without one;
  * `/box_h_cut_executor/step_status` is not `aborted` / `unresolved` / `done`, and no step with index >=
    off_after_index finished (the FINISH step completed -> OFF);
  * OFF on its own shutdown (SIGINT/SIGTERM/SIGHUP, exceptions).
Commands (JSON String on /left_cut/knife_cmd): {"id": n, "cmd": "on"|"off"|"shutdown", "max_on_s": s, "off_after_index": i,
"session_id": "..."}; state (JSON String, transient local, 4 Hz + on change): /left_cut/knife_state.
DOUT readback: the driver does NOT publish the DOUT status mask (CriMessages parses it, nothing exports it), so ON/OFF are
confirmed by the service result only. The state says "readback": "unavailable".
`--dry-run` (mock) never calls the service. The knife is iRC DOut31 = CRI DOUT 30 (tools/knife_io/knife_dout.py).
"""
import argparse
import json
import signal
import sys
import time

HARD_CAP_S = 90.0
KNIFE_DOUT = 31
CRI_OFFSET = 1


class KnifeCore:
    """Pure state machine (no ROS): `write(on) -> (ok, text)`, injected clock. Unit-tested with a fake DOUT."""

    def __init__(self, write, clock=time.monotonic, hb_timeout_s=3.0, off_retry_s=1.0, hard_cap_s=HARD_CAP_S, log=print):
        self.write, self.clock, self.hb_timeout_s = write, clock, hb_timeout_s
        self.off_retry_s, self.hard_cap_s, self.log = off_retry_s, hard_cap_s, log
        self.state = "off"                # off | on | error (an OFF write is not confirmed: retried every off_retry_s)
        self.deadline = None
        self.off_after_index = None
        self.session = None
        self.last_hb = None
        self.hb_session = None
        self.last_off_try = None
        self.error = ""
        self.reason = ""
        self.off_count = 0

    # --- inputs
    def heartbeat(self, session_id, unresolved=False):
        self.last_hb = self.clock()
        self.hb_session = session_id
        if unresolved and self.state != "off":
            self.off("executor reports unresolved motion")

    def status(self, status):
        """~/step_status sample (dict). Leaving the running range always switches OFF."""
        if self.state == "off" or not status:
            return
        if status.get("session_id") and self.session and status["session_id"] != self.session:
            self.off("executor session changed")
            return
        if status.get("state") in ("aborted", "unresolved", "done"):
            self.off(f"step state {status.get('state')}")
            return
        if self.off_after_index is not None:
            for item in status.get("executed", []):
                if item.get("ok") and item.get("index", -1) >= self.off_after_index:
                    self.off("the FINISH step completed")
                    return

    def command_on(self, max_on_s, off_after_index, session_id):
        now = self.clock()
        try:
            max_on_s = float(max_on_s)
        except (TypeError, ValueError):
            return False, "max_on_s is not a number"
        if not (max_on_s > 0.0) or max_on_s != max_on_s:
            return False, "max_on_s must be positive"
        max_on_s = min(max_on_s, self.hard_cap_s)
        if self.state == "error":
            return False, "the last OFF write was not confirmed; refusing ON"
        if self.last_hb is None or now - self.last_hb > self.hb_timeout_s:
            return False, "no live executor heartbeat: refusing ON"
        if session_id != self.hb_session:
            return False, "the executor heartbeat is of another session: refusing ON"
        if self.state == "off":
            ok, text = self.write(True)
            if not ok:
                self.off("ON write failed")
                return False, f"ON write failed ({text})"
            self.state = "on"
        self.session = session_id
        self.off_after_index = off_after_index
        self.deadline = now + max_on_s
        self.reason = ""
        return True, f"on for at most {max_on_s:.1f} s"

    def command_off(self, reason="commanded"):
        return self.off(reason)

    def off(self, reason):
        """Switch OFF now. Returns (confirmed, text). A failed write latches `error` and tick() keeps retrying."""
        ok, text = False, "not tried"
        for _ in range(3):
            ok, text = self.write(False)
            if ok:
                break
        self.last_off_try = self.clock()
        self.reason = reason
        self.deadline = None
        if ok:
            self.state = "off"
            self.error = ""
            self.off_count += 1
            self.log(f"knife OFF ({reason})")
        else:
            self.state = "error"
            self.error = f"OFF write FAILED ({reason}): {text}"
            self.log(f"!!! KNIFE {self.error} -- retrying every {self.off_retry_s:g} s")
        return ok, text

    def tick(self):
        now = self.clock()
        if self.state == "error":
            if self.last_off_try is None or now - self.last_off_try >= self.off_retry_s:
                self.off("retry after failed OFF: " + self.reason)
            return
        if self.state != "on":
            return
        if self.deadline is not None and now >= self.deadline:
            self.off("max_on_s elapsed")
        elif self.last_hb is None or now - self.last_hb > self.hb_timeout_s:
            self.off("executor heartbeat lost")
        elif self.hb_session != self.session:
            self.off("executor session changed")

    def shutdown(self):
        if self.state != "off":
            self.off("supervisor shutdown")
        else:   # belt and braces: the line may have been left on by something else
            self.write(False)

    def snapshot(self):
        now = self.clock()
        return {"state": self.state, "reason": self.reason, "error": self.error,
                "remaining_s": None if self.deadline is None else round(max(0.0, self.deadline - now), 2),
                "heartbeat_age_s": None if self.last_hb is None else round(now - self.last_hb, 2),
                "session_id": self.session, "off_after_index": self.off_after_index, "readback": "unavailable"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--service", default="/set_digital_output")
    ap.add_argument("--dry-run", action="store_true", help="never write the output (mock hardware)")
    ap.add_argument("--executor", default="/box_h_cut_executor")
    ap.add_argument("--prefix", default="/left_cut", help="topic prefix of knife_cmd / knife_state")
    ap.add_argument("--hb-timeout", type=float, default=3.0)
    ap.add_argument("--idle-exit-s", type=float, default=1800.0, help="exit (OFF) after this long without a command")
    args = ap.parse_args(argv)
    import threading
    import rclpy
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String
    from igus_rebel_msgs.srv import SetDigitalOutput
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("left_knife_supervisor")
    group = ReentrantCallbackGroup()
    client = node.create_client(SetDigitalOutput, args.service, callback_group=group)
    lock = threading.RLock()

    def write(on):
        if args.dry_run:
            return True, "dry-run (no DOUT written)"
        try:
            if not client.wait_for_service(timeout_sec=1.0):
                return False, "service not available"
            request = SetDigitalOutput.Request()
            request.output.output = KNIFE_DOUT - CRI_OFFSET
            request.output.is_on = bool(on)
            future = client.call_async(request)
            end = time.monotonic() + 2.0
            while not future.done() and time.monotonic() < end:   # other executor threads deliver the response
                time.sleep(0.01)
            if not future.done() or future.result() is None:
                return False, "no response"
            return bool(future.result().success), future.result().message
        except Exception as exc:  # noqa: BLE001
            return False, f"exception {exc}"

    core = KnifeCore(write, hb_timeout_s=args.hb_timeout, log=lambda m: node.get_logger().info(m))
    last = {"cmd": time.monotonic(), "id": 0, "ok": True, "text": ""}
    pub = node.create_publisher(String, f"{args.prefix}/knife_state",
                                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                           reliability=ReliabilityPolicy.RELIABLE))

    def publish():
        data = core.snapshot()
        data.update({"dry_run": args.dry_run, "last_cmd_id": last["id"], "last_cmd_ok": last["ok"],
                     "last_cmd_text": last["text"], "t": time.time()})
        pub.publish(String(data=json.dumps(data)))

    def on_cmd(msg):
        try:
            cmd = json.loads(msg.data)
        except ValueError:
            return
        last["cmd"] = time.monotonic()
        if cmd.get("cmd") == "on":
            ok, text = core.command_on(cmd.get("max_on_s"), cmd.get("off_after_index"), cmd.get("session_id"))
        elif cmd.get("cmd") == "off":
            ok, text = core.command_off("commanded")
        elif cmd.get("cmd") == "shutdown":
            ok, text = core.command_off("shutdown commanded")
            last.update(id=cmd.get("id", 0), ok=ok, text=text)
            publish()
            last["quit"] = 0 if ok else 1
            return
        else:
            ok, text = False, "unknown command"
        last.update(id=cmd.get("id", 0), ok=ok, text=text)
        publish()

    def on_status(msg):
        try:
            core.status(json.loads(msg.data))
        except ValueError:
            pass

    def on_heartbeat(msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        core.heartbeat(data.get("session_id"), bool(data.get("unresolved")))

    def locked(fn):
        def wrapper(*a):
            with lock:
                return fn(*a)
        return wrapper

    node.create_subscription(String, f"{args.prefix}/knife_cmd", locked(on_cmd), 10, callback_group=group)
    node.create_subscription(String, f"{args.executor}/step_status", locked(on_status),
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                        reliability=ReliabilityPolicy.RELIABLE), callback_group=group)
    node.create_subscription(String, f"{args.executor}/step_heartbeat", locked(on_heartbeat), 10, callback_group=group)
    node.create_timer(0.25, locked(lambda: (core.tick(), publish())), callback_group=group)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    def stop_handler(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop_handler)
    code = 0
    try:
        publish()
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.1)
            if "quit" in last:
                code = last["quit"]
                break
            if time.monotonic() - last["cmd"] > args.idle_exit_s and core.state == "off":
                break
    except (KeyboardInterrupt, SystemExit) as exc:
        code = getattr(exc, "code", 0) or 0
    except Exception as exc:  # noqa: BLE001
        node.get_logger().error(f"supervisor error: {exc}")
        code = 1
    finally:
        try:
            with lock:
                core.shutdown()
                publish()
        except Exception:  # noqa: BLE001
            pass
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:  # noqa: BLE001
            pass
    return code


if __name__ == "__main__":
    sys.exit(main())
