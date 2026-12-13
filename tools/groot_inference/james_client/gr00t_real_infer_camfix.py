#!/usr/bin/env python3
"""
gr00t_real_infer.py
------------------------------------------------------------
Closed-loop cardboard-box flap opening on the real igus ReBeL right arm with a fine-tuned GR00T N1.7
(trained on real-robot mocap demonstrations). No Isaac Sim / lid_common / MoveIt needed: only ROS 2 (rclpy)
and the pip packages listed below.

Each round: read the head + wrist_right images and the 6 arm_right joints -> send them to the GR00T policy
server -> get back 16 steps (15 Hz, ~1.07 s) of absolute joint targets -> execute the first
--execution-horizon steps (FollowJointTrajectory) -> query again.

Two models (--model-type):
    segmented  trained on mocap_right_flaps_segmented: one flap at a time; the instructions are sent in
               --goal-sequence order ("open the front flap of the cardboard box", etc.). The operator
               presses Enter to move on to the next flap.
    clean      trained on mocap_right_all_flaps_10ep_clean: a single instruction "open the box flaps";
               the model decides the order itself.
Both were trained with rebel_lid_eef_config.py (EEF variant): the state must also contain eef_9d (computed
here from the current joints with rebel_fk). The model's eef_9d output is only used to cross-check its joint
output (eef_gap); the arm executes the single_arm joint output. For a model trained with the joint-only
config (rebel_lid_config.py), add --no-eef.

Safety:
    - Default is predict-only (dry run): the arm is not moved. Check that the requested motions look sane,
      then add --execute.
    - --step: press Enter before every chunk is executed (always use this the first time on the robot).
    - Stop without sending anything if the first step is farther than --max-start-dev from the current pose,
      or if two consecutive steps differ by more than --max-step-rad.
    - Targets are clipped to the URDF joint limits (when /robot_description is available).
    - Ctrl-C cancels the running trajectory and exits. --speed-scale < 1 slows execution down.
    Always keep the emergency stop within reach; these checks do not replace the E-stop.

GR00T server (GPU machine, Isaac-GR00T repo):
    .venv/bin/python gr00t/eval/run_gr00t_server.py --model-path <checkpoint dir> \\
        --embodiment-tag NEW_EMBODIMENT --host 127.0.0.1 --port 5555

Robot side (ROS 2 environment sourced; install the Python packages once):
    pip install pyzmq msgpack msgpack-numpy opencv-python-headless numpy
    python3 gr00t_real_infer.py --model-type segmented                       # dry run
    python3 gr00t_real_infer.py --model-type segmented --execute --step      # first run on the robot
See README.en.md (English) / README.md (Chinese) in this folder for the full procedure.
"""
import argparse
import datetime
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # rebel_fk.py: same folder when packaged, one level up in the repo
from rebel_fk import eef_9d, fk  # noqa: E402

FLAP_INSTRUCTIONS = {  # = lid_common.FLAP_INSTRUCTIONS, the exact wording in the training tasks.jsonl; do not edit
    "LidFront": "open the front flap of the cardboard box",
    "LidBack": "open the back flap of the cardboard box",
    "LidRight": "open the right flap of the cardboard box",
    "LidLeft": "open the left flap of the cardboard box",
}
CLEAN_INSTRUCTION = "open the box flaps"
# arm_right joint angles (rad) at the start of every training episode (first flap for segmented); identical in all 40
TRAIN_START_Q = [0.0, 0.0, 1.047, 0.0, 0.873, 0.0]
VIDEO_SIZE = (640, 480)   # (W, H) of the training videos
STATE_KEY = ACTION_KEY = "single_arm"
EEF_KEY = "eef_9d"
LANGUAGE_KEY = "annotation.human.task_description"


# ---------------------------------------------------------------- GR00T client
class Gr00tClient:
    """Minimal version of Isaac-GR00T gr00t/policy/server_client.PolicyClient (same ZeroMQ + msgpack-numpy
    protocol). It does not import the gr00t package, so it runs on the system Python that has ROS."""

    def __init__(self, host, port, timeout_ms=15000):
        import zmq
        self._zmq = zmq
        self.ctx = zmq.Context()
        self.addr = f"tcp://{host}:{port}"
        self.timeout_ms = timeout_ms
        self._connect()

    def _connect(self):
        self.sock = self.ctx.socket(self._zmq.REQ)
        self.sock.setsockopt(self._zmq.RCVTIMEO, self.timeout_ms)
        self.sock.setsockopt(self._zmq.SNDTIMEO, self.timeout_ms)
        self.sock.setsockopt(self._zmq.LINGER, 0)
        self.sock.connect(self.addr)

    def call(self, endpoint, data=None):
        import msgpack
        import msgpack_numpy as mnp
        req = {"endpoint": endpoint}
        if data is not None:
            req["data"] = data
        try:
            self.sock.send(msgpack.packb(req, default=mnp.encode))
            msg = self.sock.recv()
        except self._zmq.error.Again:
            self.sock.close()
            self._connect()  # a REQ socket is unusable after a timeout; recreate it
            raise RuntimeError(f"GR00T server {self.addr} did not respond (is the server running? is the SSH tunnel open?)")
        if msg == b"ERROR":
            raise RuntimeError("GR00T server returned ERROR; see the traceback on the server side")
        res = msgpack.unpackb(msg, object_hook=mnp.decode, raw=False)
        if isinstance(res, dict) and "error" in res:
            raise RuntimeError(f"GR00T server error: {res['error']}")
        return res

    def get_action(self, observation):
        action, _info = self.call("get_action", {"observation": observation, "options": None})
        return action

    def close(self):
        self.sock.close()
        self.ctx.term()


# ---------------------------------------------------------------- images
def image_to_rgb(msg, size):
    """sensor_msgs/Image or CompressedImage -> RGB uint8 (H, W, 3): centre-cropped to the training aspect, then resized
    to the training size. CAMFIX 2026-11-11: the original stretched 16:9 cameras to 4:3; the 31 Oct mocap recordings
    match the centre 4:3 crop of the live head camera (SIFT affine: equal x/y scale 0.745, x offset 82 px)."""
    if hasattr(msg, "format"):  # CompressedImage
        bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
    else:
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(msg.encoding)
        if ch is None:
            raise ValueError(f"unsupported image encoding {msg.encoding}")
        img = buf.reshape(msg.height, msg.step)[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
        code = {"rgb8": cv2.COLOR_RGB2BGR, "rgba8": cv2.COLOR_RGBA2BGR, "bgra8": cv2.COLOR_BGRA2BGR}.get(msg.encoding)
        bgr = cv2.cvtColor(img, code) if code is not None else img
    h, w = bgr.shape[:2]
    if w * size[1] != h * size[0]:  # CAMFIX: centre-crop to the training aspect first (16:9 -> 4:3); never stretch
        if w * size[1] > h * size[0]:
            nw = round(h * size[0] / size[1]); x0 = (w - nw) // 2; bgr = bgr[:, x0:x0 + nw]
        else:
            nh = round(w * size[1] / size[0]); y0 = (h - nh) // 2; bgr = bgr[y0:y0 + nh]
    if (bgr.shape[1], bgr.shape[0]) != size:
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(bgr[:, :, ::-1])


# ---------------------------------------------------------------- ROS
class Robot:
    def __init__(self, args):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from control_msgs.action import FollowJointTrajectory
        from sensor_msgs.msg import CompressedImage, Image, JointState
        from std_msgs.msg import String

        rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("gr00t_real_infer")
        cb = ReentrantCallbackGroup()
        self.joint_names = [f"{args.arm_prefix}joint{i}" for i in range(1, 7)]
        self._q, self._q_stamp = {}, 0.0
        self.images = {}
        self.robot_description = None
        self.node.create_subscription(JointState, args.joint_states_topic, self._on_joints, 50, callback_group=cb)
        for key, topic in (("head", args.head_topic), ("wrist_right", args.wrist_topic)):
            typ = CompressedImage if topic.endswith("/compressed") else Image
            self.node.create_subscription(typ, topic, lambda m, k=key: self.images.__setitem__(k, (time.time(), m)),
                                          2, callback_group=cb)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(String, "/robot_description",
                                      lambda m: setattr(self, "robot_description", m.data), latched, callback_group=cb)
        self.FJT = FollowJointTrajectory
        self.fjt = ActionClient(self.node, FollowJointTrajectory, args.controller, callback_group=cb)
        self.controller = args.controller
        self.goal_handle = None
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def _on_joints(self, msg):
        for n, p in zip(msg.name, msg.position):
            self._q[n] = p
        self._q_stamp = time.time()

    def joints(self):
        missing = [n for n in self.joint_names if n not in self._q]
        if missing:
            raise RuntimeError(f"joint states do not contain {missing} (check --arm-prefix / --joint-states-topic)")
        return np.array([self._q[n] for n in self.joint_names], dtype=np.float64)

    def wait_ready(self, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if all(n in self._q for n in self.joint_names) and {"head", "wrist_right"} <= set(self.images):
                break
            time.sleep(0.1)
        else:
            joints_ok = all(n in self._q for n in self.joint_names)
            raise RuntimeError(f"not everything arrived within {timeout:.0f} s: joints {'OK' if joints_ok else 'missing'}, "
                               f"images received {sorted(self.images)} (check topic names with ros2 topic list / hz)")
        if not self.fjt.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f"action {self.controller} not found (check the controller name with ros2 action list)")

    def fresh_images(self, max_age):
        now = time.time()
        old = {k: round(now - t, 2) for k, (t, _m) in self.images.items() if now - t > max_age}
        if old:
            raise RuntimeError(f"images too old (seconds): {old}; is a camera disconnected?")
        return {k: m for k, (_t, m) in self.images.items()}

    def joint_limits(self, timeout=3.0):
        import xml.etree.ElementTree as ET
        deadline = time.time() + timeout
        while self.robot_description is None and time.time() < deadline:
            time.sleep(0.1)
        if self.robot_description is None:
            return None
        lim = {}
        for j in ET.fromstring(self.robot_description).iter("joint"):
            l = j.find("limit")
            if j.get("name") in self.joint_names and l is not None and l.get("lower") is not None:
                lim[j.get("name")] = (float(l.get("lower")), float(l.get("upper")))
        if len(lim) != 6:
            return None
        return np.array([lim[n] for n in self.joint_names])

    def execute(self, qs, dt):
        """(N, 6) absolute joint targets, one every dt seconds; blocks until done."""
        from trajectory_msgs.msg import JointTrajectoryPoint
        goal = self.FJT.Goal()
        goal.trajectory.joint_names = self.joint_names
        for i, q in enumerate(qs):
            t = (i + 1) * dt
            pt = JointTrajectoryPoint(positions=[float(v) for v in q])
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
            goal.trajectory.points.append(pt)
        handle = self._wait(self.fjt.send_goal_async(goal), 5.0, "sending trajectory")
        if not handle.accepted:
            raise RuntimeError(f"{self.controller} rejected the trajectory")
        self.goal_handle = handle
        res = self._wait(handle.get_result_async(), len(qs) * dt + 10.0, "executing trajectory").result
        self.goal_handle = None
        if res.error_code != 0:
            raise RuntimeError(f"{self.controller} failed: error_code={res.error_code} {res.error_string}")

    def move_slowly(self, target, duration):
        self.execute(np.asarray([target]), duration)

    def cancel(self):
        if self.goal_handle is not None:
            try:
                self._wait(self.goal_handle.cancel_goal_async(), 2.0, "cancelling trajectory")
                print("Running trajectory cancelled")
            except Exception as e:  # noqa: BLE001
                print(f"Failed to cancel the trajectory: {e} -- press the E-stop")

    @staticmethod
    def _wait(future, timeout, what):
        deadline = time.time() + timeout
        while not future.done():
            if time.time() > deadline:
                raise RuntimeError(f"timeout while {what} ({timeout:.1f} s)")
            time.sleep(0.005)
        return future.result()

    def shutdown(self):
        self.executor.shutdown()
        self.node.destroy_node()
        self.rclpy.try_shutdown()


# ---------------------------------------------------------------- operator keyboard
class Keys:
    """Reads stdin in the background: Enter = next flap, q + Enter = stop. In --step mode we ask synchronously."""

    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for line in sys.stdin:
            self.q.put(line.strip().lower())

    def poll(self):
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def wait(self, prompt):
        print(prompt, end="", flush=True)
        return self.q.get()


def build_observation(images, q, instruction, use_eef, size):
    q = np.asarray(q, dtype=np.float32)
    state = {STATE_KEY: q[None, None]}                                                   # (1,1,6)
    if use_eef:
        state[EEF_KEY] = eef_9d(q[None])[None]                                            # (1,1,9)
    return {
        "video": {k: image_to_rgb(images[k], size)[None, None] for k in ("head", "wrist_right")},  # (1,1,H,W,3)
        "state": state,
        "language": {LANGUAGE_KEY: [[instruction]]},
    }


def check_chunk(q_now, chunk, max_start_dev, max_step):
    first = float(np.max(np.abs(chunk[0] - q_now)))
    if first > max_start_dev:
        raise RuntimeError(f"model's first step is {first:.3f} rad from the current pose (> --max-start-dev {max_start_dev}); stopping")
    steps = np.max(np.abs(np.diff(chunk, axis=0)), axis=1) if len(chunk) > 1 else np.zeros(0)
    if len(steps) and steps.max() > max_step:
        i = int(steps.argmax())
        raise RuntimeError(f"model step {i}->{i + 1} jumps {steps.max():.3f} rad (> --max-step-rad {max_step}); stopping")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-type", required=True, choices=["segmented", "clean"])
    ap.add_argument("--goal-sequence", default="LidFront,LidBack,LidRight,LidLeft",
                    help="segmented: which flaps to instruct, in order (LidFront/LidBack/LidRight/LidLeft; any order)")
    ap.add_argument("--instruction", default=None, help="instruction text to send (overrides the --model-type default)")
    ap.add_argument("--no-eef", action="store_true", help="the model was trained with the joint-only config (rebel_lid_config.py)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    # ROS interface (change these if the real robot uses different names)
    ap.add_argument("--arm-prefix", default="arm_right_", help="joint names = <prefix>joint1..6")
    ap.add_argument("--joint-states-topic", default="/joint_states")
    ap.add_argument("--head-topic", default="/dual_arm/gemini336L/rgb/image_raw",
                    help="a topic ending in /compressed is read as CompressedImage")
    ap.add_argument("--wrist-topic", default="/dual_arm/wrist_right/rgb/image_raw")
    ap.add_argument("--controller", default="/arm_right_trajectory_controller/follow_joint_trajectory")
    # execution
    ap.add_argument("--execute", action="store_true", help="actually move the arm; without it = predict only (dry run)")
    ap.add_argument("--step", action="store_true", help="press Enter before each chunk (n = next flap, q = stop)")
    ap.add_argument("--go-start", action="store_true",
                    help=f"first move slowly (--start-duration s) to the training start pose {TRAIN_START_Q}")
    ap.add_argument("--start-duration", type=float, default=8.0)
    ap.add_argument("--execution-horizon", type=int, default=8,
                    help="the model predicts 16 steps; execute this many before re-querying (1..16)")
    ap.add_argument("--fps", type=float, default=15.0, help="model step rate (training: 30 fps, one step per 2 frames = 15)")
    ap.add_argument("--speed-scale", type=float, default=1.0, help="< 1 slows down (0.5 = half speed)")
    ap.add_argument("--max-steps", type=int, default=1500, help="max steps executed per flap (15 steps ~ 1 s)")
    ap.add_argument("--max-start-dev", type=float, default=0.3, help="max distance of the model's first step from the current pose (rad)")
    ap.add_argument("--max-step-rad", type=float, default=0.15, help="max change of any joint between consecutive steps (rad)")
    ap.add_argument("--max-image-age", type=float, default=0.5, help="stop if an image has not been updated for this many seconds")
    ap.add_argument("--snapshot", metavar="DIR", help="save the images of the first query as png, to compare with the training view")
    ap.add_argument("--log-dir", default="real_infer_logs")
    args = ap.parse_args()

    if not 1 <= args.execution_horizon <= 16:
        raise SystemExit("--execution-horizon must be in 1..16")
    if args.speed_scale <= 0:
        raise SystemExit("--speed-scale must be > 0")
    if args.instruction:
        stages = [("custom", args.instruction)]
    elif args.model_type == "clean":
        stages = [("all", CLEAN_INSTRUCTION)]
    else:
        goals = [g.strip() for g in args.goal_sequence.split(",") if g.strip()]
        bad = [g for g in goals if g not in FLAP_INSTRUCTIONS]
        if bad:
            raise SystemExit(f"unknown flap(s) in --goal-sequence: {bad}; valid: {list(FLAP_INSTRUCTIONS)}")
        stages = [(g, FLAP_INSTRUCTIONS[g]) for g in goals]
    use_eef = not args.no_eef
    dt = 1.0 / args.fps / args.speed_scale
    mode = "EXECUTE" if args.execute else "DRY RUN (arm will not move)"
    print(f"[gr00t_real_infer] {mode} | model {args.model_type} | EEF {'on' if use_eef else 'off'} | "
          f"{dt * 1000:.0f} ms per step, {args.execution_horizon} steps per round")
    print("  instructions: " + " -> ".join(f"{g}: {t!r}" for g, t in stages))

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"real_infer_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    log_f = open(log_path, "w")
    log_f.write(json.dumps({"args": vars(args)}) + "\n")

    policy = Gr00tClient(args.host, args.port)
    policy.call("ping")
    print(f"  GR00T server {policy.addr} OK")
    robot = Robot(args)
    keys = Keys()
    try:
        robot.wait_ready()
        limits = robot.joint_limits()
        print("  joint limits: " + ("from /robot_description" if limits is not None
                                    else "/robot_description not available, targets are NOT clipped"))
        q = robot.joints()
        dev = np.abs(q - TRAIN_START_Q)
        print(f"  current joints {np.round(q, 3).tolist()}, max difference from the training start pose {dev.max():.3f} rad")
        if args.go_start:
            if not args.execute:
                print("  (dry run: not moving to the start pose)")
            elif keys.wait(f"  Press Enter to move to the start pose in {args.start_duration:.0f} s (q = cancel): ") != "q":
                robot.move_slowly(TRAIN_START_Q, args.start_duration)
                time.sleep(0.5)
            else:
                return 0
        elif dev.max() > 0.2:
            print("  WARNING: not at the training start pose (every episode starts there); "
                  "the model may not have seen this. Consider --go-start")

        if args.execute and not args.step:
            print("  Running: Enter = next flap, q + Enter = stop, Ctrl-C = cancel the trajectory immediately")
        n = 0
        for si, (goal, instruction) in enumerate(stages):
            policy.call("reset", {"options": None})
            print(f"\n===== stage {si + 1}/{len(stages)}: {goal} {instruction!r}")
            steps = 0
            next_stage = False
            while steps < args.max_steps and not next_stage:
                q = robot.joints()
                images = robot.fresh_images(args.max_image_age)
                if args.snapshot and n == 0:
                    snap = Path(args.snapshot)
                    snap.mkdir(parents=True, exist_ok=True)
                    for k, m in images.items():
                        cv2.imwrite(str(snap / f"{k}.png"), image_to_rgb(m, VIDEO_SIZE)[:, :, ::-1])
                    print(f"  images saved to {snap}/ (head.png, wrist_right.png)")
                t0 = time.time()
                action = policy.get_action(build_observation(images, q, instruction, use_eef, VIDEO_SIZE))
                inf_ms = (time.time() - t0) * 1000
                full = np.asarray(action[ACTION_KEY], dtype=np.float64)[0]              # (16, 6) absolute joints
                chunk = full[: args.execution_horizon]
                if limits is not None:
                    chunk = np.clip(chunk, limits[:, 0], limits[:, 1])
                gap = None
                if use_eef:
                    if EEF_KEY not in action:
                        raise RuntimeError(f"model output has no {EEF_KEY} (keys {list(action)}); "
                                           "for a joint-only model add --no-eef")
                    pe = np.asarray(action[EEF_KEY])[0, len(chunk) - 1]
                    # cm between the predicted EEF position and FK of the predicted joints; large = the two heads disagree
                    gap = float(np.linalg.norm(pe[:3] - fk(chunk[-1])[:3, 3]) * 100)
                n += 1
                move = float(np.abs(chunk[-1] - q).sum())
                print(f"#{n:04d} step {steps:4d}  inference {inf_ms:4.0f} ms  requested move {move:.3f} rad"
                      + (f"  eef_gap {gap:.1f} cm" if gap is not None else "")
                      + f"  target {np.round(chunk[-1], 3).tolist()}")
                log_f.write(json.dumps({"n": n, "stage": si, "goal": goal, "steps": steps, "inf_ms": round(inf_ms),
                                        "q": np.round(q, 5).tolist(), "chunk": np.round(chunk, 5).tolist(),
                                        **({"eef_gap_cm": round(gap, 2)} if gap is not None else {})}) + "\n")
                log_f.flush()
                check_chunk(q, chunk, args.max_start_dev, args.max_step_rad)
                if not args.execute:
                    time.sleep(len(chunk) * dt)  # dry run: keep the real pace (arm does not move, so predictions barely change)
                else:
                    if args.step:
                        k = keys.wait("  Enter = execute this chunk (n = next flap, q = stop): ")
                        if k == "q":
                            return 0
                        if k == "n":
                            break
                    robot.execute(chunk, dt)
                steps += len(chunk)
                k = keys.poll()
                if k == "q":
                    return 0
                if k == "" and not args.step:
                    next_stage = True
            print(f"  stage {si + 1} finished ({steps} steps)")
        return 0
    except KeyboardInterrupt:
        print("\nCtrl-C")
        robot.cancel()
        return 130
    except Exception:
        robot.cancel()
        raise
    finally:
        log_f.close()
        print(f"per-round log: {log_path}")
        policy.close()
        robot.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
