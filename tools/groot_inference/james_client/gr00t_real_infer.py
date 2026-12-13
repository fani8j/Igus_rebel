#!/usr/bin/env python3
"""
gr00t_real_infer.py
------------------------------------------------------------
KEPT AS THE RECORD OF THE 2026-11-09 RUNS; new runs use groot_ros_rollout.py with the EEF configs (tools/groot_inference/
rollout_config_right_mocap_eef_clean.yaml for model B, rollout_config_right_mocap_eef_segmented.yaml for model A).  The unified client
serves the joint and the EEF checkpoints with one code path (terminal tool and the vla_hub model runs); every guard of this script that
protects the arm exists there with the same or a stricter decision (guard table in the 2026-11-14 summary).  This file is not deleted
and not changed except for this note.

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

PATCHED COPY (see CHANGES.md): adds an image aspect-ratio guard (--image-fit), a drive/hardware-state guard,
joint-2 floor, training-range check, stall stop, total step limit, explicit confirmation flags and a final
{"end": reason} log line. Exit code 0 = done / manual_q, 130 = ctrl_c, 1 = any other stop.
"""
import argparse
import datetime
import json
import queue
import sys
import threading
import time
import traceback
from math import gcd
from collections import deque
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
# training range of the action (checkpoint statistics.json new_embodiment/action/single_arm min/max, identical for model A and B)
TRAIN_ACTION_MIN = [-0.421, -0.656, 0.245, -3.028, -1.307, -2.461]
TRAIN_ACTION_MAX = [1.283, 1.681, 2.349, 2.911, 1.553, 3.021]
ASPECT_TOL = 0.01         # allowed relative aspect-ratio difference between a camera image and VIDEO_SIZE
GO_START_RATE = 0.2       # rad/s, slowest allowed speed of --go-start
EXIT_CODES = {"done": 0, "manual_q": 0, "ctrl_c": 130}   # every other end reason -> 1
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


# ---------------------------------------------------------------- safety helpers (pure, unit-tested)
class StopRun(RuntimeError):
    """A safety stop. `reason` is the end reason written to the log (done / timeout_stage / ... / gate)."""

    def __init__(self, reason, msg):
        super().__init__(msg)
        self.reason = reason


class ArgError(ValueError):
    """Invalid or unsafe command-line combination."""


# ---------------------------------------------------------------- images
def aspect_matches(w, h, size, tol=ASPECT_TOL):
    """True if w/h equals the aspect ratio of `size` (W, H) within `tol` (relative)."""
    return abs((w / h) / (size[0] / size[1]) - 1.0) <= tol


def center_crop_to_aspect(img, size):
    """Centre-crop an (H, W, 3) image to the aspect ratio of `size` (W, H), keeping as much as possible."""
    h, w = img.shape[:2]
    tw, th = size
    if w * th > h * tw:        # too wide: cut left/right
        nw = int(round(h * tw / th))
        x0 = (w - nw) // 2
        return img[:, x0:x0 + nw]
    nh = int(round(w * th / tw))   # too tall (or equal): cut top/bottom
    y0 = (h - nh) // 2
    return img[y0:y0 + nh]


def fit_image(bgr, size, fit, name="image"):
    """Bring a decoded BGR image to `size` (W, H). Equal aspect: plain resize. Different aspect (> ASPECT_TOL):
    fit='refuse' raises ValueError, 'crop' centre-crops to the training aspect first, 'stretch' resizes (distorts)."""
    h, w = bgr.shape[:2]
    if (w, h) == tuple(size):
        return bgr
    if not aspect_matches(w, h, size):
        if fit == "refuse":
            raise ValueError(
                f"camera '{name}' publishes {w}x{h} (aspect {w / h:.3f}) but the model was trained on "
                f"{size[0]}x{size[1]} (aspect {size[0] / size[1]:.3f}); stretching would distort the image. Choose "
                f"--image-fit crop (centre-crop to {size[0] // gcd(*size)}:{size[1] // gcd(*size)} then resize), --image-fit stretch (old behaviour, "
                f"distorts) or fix the camera resolution; --image-fit refuse (default) refuses to run")
        if fit == "crop":
            bgr = center_crop_to_aspect(bgr, size)
        elif fit != "stretch":
            raise ValueError(f"unknown --image-fit {fit!r}")
    return cv2.resize(bgr, tuple(size), interpolation=cv2.INTER_AREA)


def decode_image(msg):
    """sensor_msgs/Image or CompressedImage -> BGR uint8 (H, W, 3) at the source resolution."""
    if hasattr(msg, "format"):  # CompressedImage
        bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("could not decode the compressed image")
        return bgr
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(msg.encoding)
    if ch is None:
        raise ValueError(f"unsupported image encoding {msg.encoding}")
    img = buf.reshape(msg.height, msg.step)[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
    code = {"rgb8": cv2.COLOR_RGB2BGR, "rgba8": cv2.COLOR_RGBA2BGR, "bgra8": cv2.COLOR_BGRA2BGR}.get(msg.encoding)
    return cv2.cvtColor(img, code) if code is not None else img


def prepare_image(msg, size, fit="refuse", name="image"):
    """-> (RGB uint8 (H, W, 3) at the training size, (source_w, source_h))."""
    bgr = decode_image(msg)
    src = (int(bgr.shape[1]), int(bgr.shape[0]))
    return np.ascontiguousarray(fit_image(bgr, size, fit, name)[:, :, ::-1]), src


def image_to_rgb(msg, size, fit="refuse", name="image"):
    """sensor_msgs/Image or CompressedImage -> RGB uint8 (H, W, 3), fitted to the training size (see fit_image)."""
    return prepare_image(msg, size, fit, name)[0]


# ---------------------------------------------------------------- chunk / state checks
def load_train_range(path=None):
    """(min, max) arrays (6,) of the training action range: embedded constants, or new_embodiment.action.single_arm
    of a checkpoint statistics.json."""
    if path is None:
        lo, hi = TRAIN_ACTION_MIN, TRAIN_ACTION_MAX
    else:
        with open(path) as f:
            st = json.load(f)["new_embodiment"]["action"]["single_arm"]
        lo, hi = st["min"], st["max"]
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    if lo.shape != (6,) or hi.shape != (6,) or not (np.isfinite(lo).all() and np.isfinite(hi).all()) or (lo > hi).any():
        raise ValueError(f"invalid training range min={lo.tolist()} max={hi.tolist()}")
    return lo, hi


def sanitize_chunk(chunk, full, *, max_j2, train_lo, train_hi, margin, limits):
    """Checks on the model's joint targets before anything is sent. `chunk` = the (N, 6) targets that would be
    executed, `full` = the whole model output. Order: non-finite -> j2 floor -> training range (clamp within margin,
    stop beyond) -> URDF clip -> j2 floor again. Returns (chunk, notes); raises StopRun."""
    full = np.asarray(full, dtype=np.float64)
    chunk = np.asarray(chunk, dtype=np.float64)
    if chunk.ndim != 2 or chunk.shape[1] != 6 or len(chunk) == 0:
        raise StopRun("error", f"model output has shape {chunk.shape}, expected (N, 6)")
    if not np.isfinite(full).all():
        raise StopRun("nonfinite", "model output contains NaN/inf; stopping")
    notes = {}
    if chunk[:, 1].max() > max_j2:
        raise StopRun("j2_floor", f"model target joint2 {chunk[:, 1].max():.3f} rad > --max-j2 {max_j2}; not sending")
    over = np.maximum(train_lo - chunk, chunk - train_hi).max(axis=0)   # (6,) how far outside, > 0 = outside
    if (over > margin).any():
        j = int(over.argmax())
        raise StopRun("outside_training_range",
                      f"joint{j + 1} target is {over[j]:.3f} rad outside the training range "
                      f"[{train_lo[j]:.3f}, {train_hi[j]:.3f}] (> --train-margin {margin}); stopping")
    if (over > 0).any():
        clamped = np.clip(chunk, train_lo, train_hi)
        notes["train_clamp"] = {f"joint{j + 1}": round(float(over[j]), 4) for j in np.nonzero(over > 0)[0]}
        chunk = clamped
    if limits is not None:
        clipped = np.clip(chunk, limits[:, 0], limits[:, 1])
        if not np.array_equal(clipped, chunk):
            notes["urdf_clip"] = True
        chunk = clipped
    if chunk[:, 1].max() > max_j2:
        raise StopRun("j2_floor", f"joint2 target {chunk[:, 1].max():.3f} rad > --max-j2 {max_j2}; not sending")
    return chunk, notes


def check_chunk(q_now, chunk, max_start_dev, max_step):
    first = float(np.max(np.abs(chunk[0] - q_now)))
    if first > max_start_dev:
        raise StopRun("gate", f"model's first step is {first:.3f} rad from the current pose (> --max-start-dev {max_start_dev}); stopping")
    steps = np.max(np.abs(np.diff(chunk, axis=0)), axis=1) if len(chunk) > 1 else np.zeros(0)
    if len(steps) and steps.max() > max_step:
        i = int(steps.argmax())
        raise StopRun("gate", f"model step {i}->{i + 1} jumps {steps.max():.3f} rad (> --max-step-rad {max_step}); stopping")


def evaluate_hardware_state(hw, now, max_age=0.5):
    """hw = None or {'recv': local receive time, 'connected', 'latched', 'latch_reason', 'mask', 'kinstate', 'activated'}.
    Returns a fault description, or None if the drives are healthy."""
    if hw is None:
        return "no hardware_state message received"
    age = now - hw["recv"]
    if age > max_age:
        return f"no hardware_state message for {age:.2f} s (> {max_age} s)"
    if hw["latched"]:
        return f"driver latched ({hw.get('latch_reason') or 'no reason given'})"
    if not hw["connected"]:
        return "driver not connected to the robot"
    if not hw["activated"]:
        return "hardware component not activated"
    if hw["mask"] != 0:
        return f"drives disabled (mask 0x{hw['mask']:02x})"
    if hw["kinstate"] != 0:
        return f"kinematics state {hw['kinstate']} != 0"
    return None


def hw_summary(hw, now):
    """Compact dict for the log (None if nothing was received)."""
    if hw is None:
        return None
    return {"latched": hw["latched"], "mask": hw["mask"], "kinstate": hw["kinstate"], "connected": hw["connected"],
            "activated": hw["activated"], "age": round(now - hw["recv"], 3)}


class StallDetector:
    """Over execution time only (time spent waiting for a trajectory, not for Enter / inference): stalled if the
    largest per-joint range of motion over the last `window` s of execution is < `rad`, once >= `window` s of
    execution have elapsed. Call sample(dt, q) with the execution time since the previous sample."""

    def __init__(self, window=3.0, rad=0.02):
        self.window, self.rad = window, rad
        self.reset()

    def reset(self):
        self.t = 0.0
        self.samples = deque()

    def sample(self, dt, q):
        self.t += max(0.0, float(dt))
        self.samples.append((self.t, np.array(q, dtype=np.float64)))
        # keep exactly one sample at or before (t - window) as the reference of the window
        while len(self.samples) > 1 and self.samples[1][0] <= self.t - self.window:
            self.samples.popleft()

    def change(self):
        qs = np.array([s[1] for s in self.samples])
        return float((qs.max(axis=0) - qs.min(axis=0)).max()) if len(qs) else 0.0

    def stalled(self):
        if self.t < self.window or not self.samples or self.samples[0][0] > self.t - self.window:
            return False
        return self.change() < self.rad


def step_limit_reason(stage_steps, total_steps, max_steps, max_total):
    if total_steps >= max_total:
        return "timeout_total"
    if stage_steps >= max_steps:
        return "timeout_stage"
    return None


def go_start_duration(q, target, start_duration, rate=GO_START_RATE):
    """Seconds for --go-start: at least --start-duration and slow enough that the largest joint moves <= `rate` rad/s."""
    return max(float(start_duration), float(np.max(np.abs(np.asarray(target, float) - np.asarray(q, float)))) / rate)


def build_stages(args):
    if args.instruction:
        return [("custom", args.instruction)]
    if args.model_type == "clean":
        return [("all", CLEAN_INSTRUCTION)]
    goals = [g.strip() for g in args.goal_sequence.split(",") if g.strip()]
    bad = [g for g in goals if g not in FLAP_INSTRUCTIONS]
    if bad:
        raise ArgError(f"unknown flap(s) in --goal-sequence: {bad}; valid: {list(FLAP_INSTRUCTIONS)}")
    return [(g, FLAP_INSTRUCTIONS[g]) for g in goals]


def validate_args(args, stages):
    """Raises ArgError for invalid or unsafe combinations."""
    if not 1 <= args.execution_horizon <= 16:
        raise ArgError("--execution-horizon must be in 1..16")
    for name in ("speed_scale", "fps", "start_duration", "max_steps", "max_total_steps", "stall_window", "stall_rad",
                 "max_image_age", "max_joint_age", "max_hw_age", "max_start_dev", "max_step_rad"):
        v = getattr(args, name)
        if not (v == v and v > 0 and v != float("inf")):
            raise ArgError(f"--{name.replace('_', '-')} must be a finite number > 0")
    if not (args.train_margin >= 0 and args.train_margin != float("inf")) or not np.isfinite(args.max_j2):
        raise ArgError("--train-margin must be a finite number >= 0 and --max-j2 finite")
    if args.model_type == "segmented" and not args.instruction and len(stages) > 1 and not args.allow_multi_flap_without_done:
        raise ArgError(f"--goal-sequence has {len(stages)} flaps but these models have no task_done signal; the checklist "
                       "forbids multi-flap runs for models without task_done. Use one flap per run "
                       "(--goal-sequence LidFront) or pass --allow-multi-flap-without-done")
    if args.execute:
        if not args.i_understand_this_moves_the_real_robot:
            raise ArgError("--execute moves the real robot and additionally requires --i-understand-this-moves-the-real-robot")
        if args.no_hardware_state and not args.i_understand_no_drive_monitoring:
            raise ArgError("--no-hardware-state with --execute disables the drive/hardware monitoring and is refused unless "
                           "--i-understand-no-drive-monitoring is also given")


# ---------------------------------------------------------------- ROS
class Robot:
    def __init__(self, args):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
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
        self.hw = None   # latest hardware_state as a dict (see evaluate_hardware_state)
        self.robot_description = None
        self.node.create_subscription(JointState, args.joint_states_topic, self._on_joints, 50, callback_group=cb)
        for key, topic in (("head", args.head_topic), ("wrist_right", args.wrist_topic)):
            typ = CompressedImage if topic.endswith("/compressed") else Image
            self.node.create_subscription(typ, topic, lambda m, k=key: self.images.__setitem__(k, (time.time(), m)),
                                          2, callback_group=cb)
        if not args.no_hardware_state:
            from igus_rebel_msgs.msg import HardwareState   # needs the igus_rebel workspace sourced
            qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)   # the driver publishes reliable
            self.node.create_subscription(HardwareState, args.hardware_state_topic, self._on_hw, qos, callback_group=cb)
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
        mine = False
        for n, p in zip(msg.name, msg.position):
            self._q[n] = p
            mine = mine or n in self.joint_names
        if mine:   # only our joints refresh the stamp (/joint_states may also carry another arm)
            self._q_stamp = time.time()

    def _on_hw(self, m):
        self.hw = {"recv": time.time(), "connected": bool(m.connected), "latched": bool(m.latched),
                   "latch_reason": m.latch_reason, "mask": int(m.drives_disabled_mask), "kinstate": int(m.kinstate),
                   "activated": bool(m.activated), "status_fresh": bool(m.status_fresh)}

    def joint_age(self, now=None):
        return (time.time() if now is None else now) - self._q_stamp

    def joints(self, max_age=None):
        missing = [n for n in self.joint_names if n not in self._q]
        if missing:
            raise RuntimeError(f"joint states do not contain {missing} (check --arm-prefix / --joint-states-topic)")
        if max_age is not None and self.joint_age() > max_age:
            raise StopRun("stale_joints", f"joint states are {self.joint_age():.2f} s old (> {max_age} s); is the driver publishing?")
        return np.array([self._q[n] for n in self.joint_names], dtype=np.float64)

    def wait_ready(self, timeout=10.0, need_hw=False):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if (all(n in self._q for n in self.joint_names) and {"head", "wrist_right"} <= set(self.images)
                    and (not need_hw or self.hw is not None)):
                break
            time.sleep(0.1)
        else:
            joints_ok = all(n in self._q for n in self.joint_names)
            raise RuntimeError(f"not everything arrived within {timeout:.0f} s: joints {'OK' if joints_ok else 'missing'}, "
                               f"images received {sorted(self.images)}"
                               + (f", hardware_state {'OK' if self.hw is not None else 'MISSING (refusing to run with --execute; see --hardware-state-topic)'}"
                                  if need_hw else "")
                               + " (check topic names with ros2 topic list / hz)")
        if not self.fjt.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f"action {self.controller} not found (check the controller name with ros2 action list)")

    def wait_hw(self, timeout):
        """Dry run: give the hardware_state topic a moment, no error if it does not come."""
        deadline = time.time() + timeout
        while self.hw is None and time.time() < deadline:
            time.sleep(0.1)

    def fresh_images(self, max_age):
        now = time.time()
        old = {k: round(now - t, 2) for k, (t, _m) in self.images.items() if now - t > max_age}
        if old:
            raise StopRun("stale_image", f"images too old (seconds): {old}; is a camera disconnected?")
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

    def execute(self, qs, dt, monitor=None):
        """(N, 6) absolute joint targets, one every dt seconds; blocks until done. `monitor(dt_exec)` is called at ~50 Hz
        while the trajectory runs (dt_exec = execution time since the previous call, 0.0 on the first) and returns None
        or (reason, message); on a stop the goal is cancelled immediately and StopRun is raised."""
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
        fut = handle.get_result_async()
        deadline = time.time() + len(qs) * dt + 10.0
        last = time.monotonic()
        dt_exec = 0.0
        while True:
            done = fut.done()
            stop = monitor(dt_exec) if monitor else None
            if stop:
                self.cancel()
                raise StopRun(*stop)
            if done:
                break
            if time.time() > deadline:
                self.cancel()
                raise RuntimeError(f"timeout while executing trajectory ({len(qs) * dt + 10.0:.1f} s)")
            time.sleep(0.02)
            now = time.monotonic()
            dt_exec, last = now - last, now
        wrapped = fut.result()
        self.goal_handle = None
        if wrapped.status != 4:   # action_msgs GoalStatus.STATUS_SUCCEEDED
            raise RuntimeError(f"{self.controller} goal ended with status {wrapped.status} (not SUCCEEDED)")
        res = wrapped.result
        if res.error_code != 0:
            raise RuntimeError(f"{self.controller} failed: error_code={res.error_code} {res.error_string}")

    def move_slowly(self, target, duration, monitor=None):
        self.execute(np.asarray([target]), duration, monitor)

    def cancel(self):
        if self.goal_handle is not None:
            handle, self.goal_handle = self.goal_handle, None
            try:
                self._wait(handle.cancel_goal_async(), 2.0, "cancelling trajectory")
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


class Guard:
    """Checks that run before every chunk and ~50 times per second while a trajectory executes."""

    def __init__(self, robot, args, stall):
        self.robot, self.stall = robot, stall
        self.hw_enabled = not args.no_hardware_state
        self.enforce_hw = args.execute and self.hw_enabled     # dry run: only print
        self.max_hw_age, self.max_joint_age = args.max_hw_age, args.max_joint_age
        self._printed = None

    def hw_fault(self, now=None):
        if not self.hw_enabled:
            return None
        now = time.time() if now is None else now
        return evaluate_hardware_state(self.robot.hw, now, self.max_hw_age)

    def check(self, dt_exec=None, use_stall=True):
        """-> None or (reason, message)."""
        now = time.time()
        why = self.hw_fault(now)
        if why:
            if self.enforce_hw:
                return ("drive_fault", why)
            if why != self._printed:
                print(f"  [dry run] hardware state: {why}")
                self._printed = why
        if self.robot.joint_age(now) > self.max_joint_age:
            return ("stale_joints", f"joint states are {self.robot.joint_age(now):.2f} s old (> {self.max_joint_age} s)")
        if dt_exec is not None and use_stall and self.stall is not None:
            self.stall.sample(dt_exec, self.robot.joints())
            if self.stall.stalled():
                return ("stall", f"stall: joints moved only {self.stall.change():.4f} rad in the last {self.stall.window:.1f} s "
                                 f"of execution (< --stall-rad {self.stall.rad})")
        return None

    def check_or_raise(self):
        stop = self.check()
        if stop:
            raise StopRun(*stop)

    def monitor(self, dt_exec):
        return self.check(dt_exec)

    def monitor_nostall(self, dt_exec):
        return self.check(dt_exec, use_stall=False)


# ---------------------------------------------------------------- operator keyboard
class Keys:
    """Reads stdin in the background: Enter = next flap, q + Enter = stop. In --step mode we ask synchronously."""

    def __init__(self, start=True):
        self.q = queue.Queue()
        self.eof = False
        if start:
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for line in sys.stdin:
            self.q.put(line.strip().lower())
        self.eof = True

    def flush(self):
        """Throw away everything typed before now (lines already read by the thread, and characters still in the
        tty input buffer), so a queued Enter can never answer a prompt it was not typed for."""
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        try:
            if sys.stdin.isatty():
                import termios
                termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        except Exception:  # noqa: BLE001
            pass

    def poll(self):
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def wait(self, prompt):
        """Flush stale input, show the prompt, wait for a fresh line. End of input (stdin closed) = 'q'."""
        self.flush()
        print(prompt, end="", flush=True)
        while True:
            try:
                return self.q.get(timeout=0.2)
            except queue.Empty:
                if self.eof and self.q.empty():
                    return "q"


def build_observation(images, q, instruction, use_eef, size, fit="refuse", info=None):
    """info (dict, optional) receives {'image_src': {key: [w, h]}} = the source image sizes."""
    q = np.asarray(q, dtype=np.float32)
    state = {STATE_KEY: q[None, None]}                                                   # (1,1,6)
    if use_eef:
        state[EEF_KEY] = eef_9d(q[None])[None]                                            # (1,1,9)
    video, src = {}, {}
    for k in ("head", "wrist_right"):
        rgb, src[k] = prepare_image(images[k], size, fit, k)
        video[k] = rgb[None, None]                                                        # (1,1,H,W,3)
    if info is not None:
        info["image_src"] = {k: list(v) for k, v in src.items()}
    return {
        "video": video,
        "state": state,
        "language": {LANGUAGE_KEY: [[instruction]]},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-type", required=True, choices=["segmented", "clean"])
    ap.add_argument("--goal-sequence", default="LidFront,LidBack,LidRight,LidLeft",
                    help="segmented: which flaps to instruct, in order (LidFront/LidBack/LidRight/LidLeft; any order). "
                         "More than one flap needs --allow-multi-flap-without-done")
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
    ap.add_argument("--hardware-state-topic", default="/igus_rebel/hardware_state",
                    help="igus_rebel_msgs/HardwareState; required with --execute (drive/latch/kinstate guard)")
    ap.add_argument("--no-hardware-state", action="store_true",
                    help="no hardware_state topic in this setup; with --execute also needs --i-understand-no-drive-monitoring")
    # images
    ap.add_argument("--image-fit", choices=["refuse", "crop", "stretch"], default="refuse",
                    help=f"camera aspect ratio differs from the training videos {VIDEO_SIZE[0]}x{VIDEO_SIZE[1]}: "
                         "refuse (default) = do not run, crop = centre-crop to 4:3 then resize, stretch = distort (old behaviour)")
    # execution
    ap.add_argument("--execute", action="store_true", help="actually move the arm; without it = predict only (dry run)")
    ap.add_argument("--i-understand-this-moves-the-real-robot", action="store_true", help="required together with --execute")
    ap.add_argument("--i-understand-no-drive-monitoring", action="store_true",
                    help="required to combine --execute with --no-hardware-state")
    ap.add_argument("--allow-multi-flap-without-done", action="store_true",
                    help="allow several flaps in --goal-sequence although these models have no task_done signal")
    ap.add_argument("--step", action="store_true", help="press Enter before each chunk (n = next flap, q = stop)")
    ap.add_argument("--go-start", action="store_true",
                    help=f"first move slowly (>= --start-duration s and <= {GO_START_RATE} rad/s) to the training start pose {TRAIN_START_Q}")
    ap.add_argument("--start-duration", type=float, default=8.0)
    ap.add_argument("--execution-horizon", type=int, default=8,
                    help="the model predicts 16 steps; execute this many before re-querying (1..16)")
    ap.add_argument("--fps", type=float, default=15.0, help="model step rate (training: 30 fps, one step per 2 frames = 15)")
    ap.add_argument("--speed-scale", type=float, default=1.0, help="< 1 slows down (0.5 = half speed)")
    ap.add_argument("--max-steps", type=int, default=1500, help="max steps executed per flap/stage (15 steps ~ 1 s); reaching it STOPS the run (timeout_stage)")
    ap.add_argument("--max-total-steps", type=int, default=3000, help="max steps executed over all stages; reaching it stops the run (timeout_total)")
    ap.add_argument("--max-start-dev", type=float, default=0.3, help="max distance of the model's first step from the current pose (rad)")
    ap.add_argument("--max-step-rad", type=float, default=0.15, help="max change of any joint between consecutive steps (rad)")
    ap.add_argument("--max-image-age", type=float, default=0.5, help="stop if an image has not been updated for this many seconds")
    ap.add_argument("--max-joint-age", type=float, default=0.5, help="stop if the joint states are older than this many seconds")
    ap.add_argument("--max-hw-age", type=float, default=0.5, help="stop if no hardware_state message arrived for this many seconds")
    ap.add_argument("--max-j2", type=float, default=1.55, help="stop if any target has joint2 above this (rad)")
    ap.add_argument("--train-stats", metavar="PATH", default=None,
                    help="checkpoint statistics.json; reads new_embodiment.action.single_arm.min/max (default: embedded range)")
    ap.add_argument("--train-margin", type=float, default=0.05,
                    help="targets outside the training range by <= this are clamped onto it, by more = stop (rad)")
    ap.add_argument("--stall-window", type=float, default=3.0, help="stall stop: window of execution time (s)")
    ap.add_argument("--stall-rad", type=float, default=0.02, help="stall stop: stop if no joint moved more than this over the window (rad)")
    ap.add_argument("--snapshot", metavar="DIR", help="also save the images of the first query as png in DIR (they are always saved next to the log)")
    ap.add_argument("--log-dir", default="real_infer_logs")
    args = ap.parse_args(argv)

    try:
        stages = build_stages(args)
        validate_args(args, stages)
        train_lo, train_hi = load_train_range(args.train_stats)
    except (ArgError, ValueError, OSError, KeyError) as e:
        raise SystemExit(f"REFUSED: {e}")
    use_eef = not args.no_eef
    dt = 1.0 / args.fps / args.speed_scale
    mode = "EXECUTE" if args.execute else "DRY RUN (arm will not move)"
    print(f"[gr00t_real_infer] {mode} | model {args.model_type} | EEF {'on' if use_eef else 'off'} | "
          f"{dt * 1000:.0f} ms per step, {args.execution_horizon} steps per round")
    print("  instructions: " + " -> ".join(f"{g}: {t!r}" for g, t in stages))
    print(f"  image fit: {args.image_fit} (training size {VIDEO_SIZE[0]}x{VIDEO_SIZE[1]}) | j2 floor {args.max_j2} | "
          f"training range {'embedded' if args.train_stats is None else args.train_stats} (margin {args.train_margin})")
    if args.no_hardware_state:
        print("!" * 78 + "\n!!! WARNING: --no-hardware-state: the drive / latch / kinematics state is NOT monitored.   !!!\n"
              "!!! A drive fault, E-stop or driver latch will not stop this program. Keep the E-stop at hand. !!!\n" + "!" * 78)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"real_infer_{datetime.datetime.now():%Y%m%d_%H%M%S}.jsonl"
    log_f = open(log_path, "w")
    log_f.write(json.dumps({"args": vars(args), "t": time.time()}) + "\n")
    log_f.flush()

    end, detail, rc = "error", "", 1
    policy = robot = None
    n = total = 0
    try:
        policy = Gr00tClient(args.host, args.port)
        policy.call("ping")
        print(f"  GR00T server {policy.addr} OK")
        robot = Robot(args)
        keys = Keys()
        stall = StallDetector(args.stall_window, args.stall_rad)
        guard = Guard(robot, args, stall)
        robot.wait_ready(need_hw=guard.enforce_hw)
        if guard.hw_enabled and not args.execute:
            robot.wait_hw(2.0)
        limits = robot.joint_limits()
        if limits is None and args.execute:
            raise RuntimeError("/robot_description joint limits are not available; refusing to run with --execute "
                               "(targets could not be clipped)")
        print("  joint limits: " + ("from /robot_description" if limits is not None
                                    else "/robot_description not available, targets are NOT clipped (dry run only)"))
        if guard.hw_enabled:
            print(f"  hardware state {args.hardware_state_topic}: "
                  + (guard.hw_fault() or ("OK " + json.dumps(hw_summary(robot.hw, time.time())))))
        # image aspect check on the first frames, before anything can move
        sizes = {}
        for k, (_t, m) in list(robot.images.items()):
            h_, w_ = decode_image(m).shape[:2]
            sizes[k] = (w_, h_)
            try:
                fit_image(np.zeros((h_, w_, 3), np.uint8), VIDEO_SIZE, args.image_fit, k)
            except ValueError as e:   # --image-fit refuse and the aspect ratio differs
                raise StopRun("error", f"REFUSED: {e}")
        print(f"  image fit '{args.image_fit}': sources " + ", ".join(f"{k} {w}x{h}" for k, (w, h) in sizes.items())
              + f" -> {VIDEO_SIZE[0]}x{VIDEO_SIZE[1]}")
        q = robot.joints(args.max_joint_age)
        dev = np.abs(q - TRAIN_START_Q)
        print(f"  current joints {np.round(q, 3).tolist()}, max difference from the training start pose {dev.max():.3f} rad")
        if args.go_start:
            dur = go_start_duration(q, TRAIN_START_Q, args.start_duration)
            if not args.execute:
                print(f"  (dry run: not moving to the start pose; it would take {dur:.1f} s)")
            elif keys.wait(f"  Press Enter to move to the start pose in {dur:.1f} s (q = cancel): ") != "q":
                if not np.isfinite(TRAIN_START_Q).all() or TRAIN_START_Q[1] > args.max_j2:
                    raise StopRun("j2_floor", "start pose violates --max-j2")
                guard.check_or_raise()
                robot.move_slowly(TRAIN_START_Q, dur, guard.monitor_nostall)
                time.sleep(0.5)
            else:
                end, rc = "manual_q", 0
                return 0
        elif dev.max() > 0.2:
            print("  WARNING: not at the training start pose (every episode starts there); "
                  "the model may not have seen this. Consider --go-start")

        if args.execute and not args.step:
            print("  Running: Enter = next flap, q + Enter = stop, Ctrl-C = cancel the trajectory immediately")
        for si, (goal, instruction) in enumerate(stages):
            policy.call("reset", {"options": None})
            print(f"\n===== stage {si + 1}/{len(stages)}: {goal} {instruction!r}")
            steps = 0
            stall.reset()
            next_stage = False
            while not next_stage:
                why = step_limit_reason(steps, total, args.max_steps, args.max_total_steps)
                if why:
                    raise StopRun(why, f"{why}: {steps} steps in this stage (--max-steps {args.max_steps}), "
                                       f"{total} in total (--max-total-steps {args.max_total_steps}); stopping the run")
                q = robot.joints(args.max_joint_age)
                images = robot.fresh_images(args.max_image_age)
                guard.check_or_raise()
                info = {}
                obs = build_observation(images, q, instruction, use_eef, VIDEO_SIZE, args.image_fit, info)
                if n == 0:   # reference photos of the first query, exactly as fed to the model
                    for k, name in (("head", "head"), ("wrist_right", "wrist_right")):
                        cv2.imwrite(str(log_path.with_name(f"{log_path.stem}_{name}.png")), obs["video"][k][0, 0][:, :, ::-1])
                    if args.snapshot:
                        snap = Path(args.snapshot)
                        snap.mkdir(parents=True, exist_ok=True)
                        for k in ("head", "wrist_right"):
                            cv2.imwrite(str(snap / f"{k}.png"), obs["video"][k][0, 0][:, :, ::-1])
                        print(f"  images saved to {snap}/ (head.png, wrist_right.png)")
                hw_now = hw_summary(robot.hw, time.time())
                t0 = time.time()
                action = policy.get_action(obs)
                inf_ms = (time.time() - t0) * 1000
                full = np.asarray(action[ACTION_KEY], dtype=np.float64)[0]              # (16, 6) absolute joints
                raw = full[: args.execution_horizon]
                n += 1
                rec = {"n": n, "t": round(t0, 3), "stage": si, "goal": goal, "instruction": instruction, "steps": steps,
                       "inf_ms": round(inf_ms), "q": np.round(q, 5).tolist(), "hw": hw_now, **info}
                try:
                    chunk, notes = sanitize_chunk(raw, full, max_j2=args.max_j2, train_lo=train_lo, train_hi=train_hi,
                                                  margin=args.train_margin, limits=limits)
                except StopRun as e:
                    log_f.write(json.dumps({**rec, "chunk_raw": np.round(raw, 5).tolist(), "stop": e.reason}) + "\n")
                    log_f.flush()
                    raise
                for what, v in notes.items():
                    print(f"  note: {what} {v}")
                gap = None
                if use_eef:
                    if EEF_KEY not in action:
                        raise RuntimeError(f"model output has no {EEF_KEY} (keys {list(action)}); "
                                           "for a joint-only model add --no-eef")
                    pe = np.asarray(action[EEF_KEY])[0, len(chunk) - 1]
                    # cm between the predicted EEF position and FK of the predicted joints; large = the two heads disagree
                    gap = float(np.linalg.norm(pe[:3] - fk(chunk[-1])[:3, 3]) * 100)
                move = float(np.abs(chunk[-1] - q).sum())
                hwtxt = guard.hw_fault() or "ok" if guard.hw_enabled else "unmonitored"
                print(f"#{n:04d} step {steps:4d}  inference {inf_ms:4.0f} ms  requested move {move:.3f} rad"
                      + (f"  eef_gap {gap:.1f} cm" if gap is not None else "")
                      + f"  hw {hwtxt}"
                      + f"  target {np.round(chunk[-1], 3).tolist()}")
                log_f.write(json.dumps({**rec, "chunk": np.round(chunk, 5).tolist(),
                                        **({"clamp": notes} if notes else {}),
                                        **({"eef_gap_cm": round(gap, 2)} if gap is not None else {})}) + "\n")
                log_f.flush()
                if not args.execute:
                    check_chunk(q, chunk, args.max_start_dev, args.max_step_rad)
                    time.sleep(len(chunk) * dt)  # dry run: keep the real pace (arm does not move, so predictions barely change)
                else:
                    if args.step:
                        k = keys.wait("  Enter = execute this chunk (n = next flap, q = stop): ")
                        if k == "q":
                            end, rc = "manual_q", 0
                            return 0
                        if k == "n":
                            break
                    q = robot.joints(args.max_joint_age)   # fresh: the arm state may have changed while waiting for Enter
                    guard.check_or_raise()
                    check_chunk(q, chunk, args.max_start_dev, args.max_step_rad)
                    robot.execute(chunk, dt, guard.monitor)
                steps += len(chunk)
                total += len(chunk)
                k = keys.poll()
                if k == "q":
                    end, rc = "manual_q", 0
                    return 0
                if k == "" and not args.step:
                    next_stage = True
            print(f"  stage {si + 1} finished ({steps} steps)")
        end, rc = "done", 0
        return 0
    except KeyboardInterrupt:
        print("\nCtrl-C")
        end, rc = "ctrl_c", 130
        if robot is not None:
            robot.cancel()
        return rc
    except StopRun as e:
        print(f"\nSTOP [{e.reason}]: {e}")
        end, detail, rc = e.reason, str(e), EXIT_CODES.get(e.reason, 1)
        if robot is not None:
            robot.cancel()
        return rc
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        end, detail, rc = "error", f"{type(e).__name__}: {e}", 1
        if robot is not None:
            robot.cancel()
        return rc
    finally:
        log_f.write(json.dumps({"end": end, "detail": detail, "t": round(time.time(), 3), "queries": n, "total_steps": total}) + "\n")
        log_f.close()
        print(f"end reason: {end}")
        print(f"per-round log: {log_path}")
        if policy is not None:
            policy.close()
        if robot is not None:
            robot.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
