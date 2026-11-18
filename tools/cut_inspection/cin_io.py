"""ROS 2 plumbing of cut_inspection (imported lazily by capture.py; the geometry/check modules need no ROS).

Dual cell: world frame `world`, joints arm_{left,right}_joint1..6, MoveIt groups arm_left / arm_right (the dual move_group is plan-only),
motion through each arm's own FollowJointTrajectory action /arm_<side>_trajectory_controller/follow_joint_trajectory.
"""
from __future__ import annotations

import collections
import math
import os
import queue
import sys
import threading
import time
import uuid as uuidlib
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import (CollisionObject, Constraints, JointConstraint, MotionPlanRequest, PlanningScene,
                             PlanningSceneComponents)
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetPlanningScene, GetPositionIK, GetStateValidity
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo, Image, JointState
from shape_msgs.msg import SolidPrimitive
import tf2_ros

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "mocap_dataset"))
import cin_checks as chk  # noqa: E402
import cin_geometry as geo  # noqa: E402
import hw_owner as HW  # noqa: E402

WORLD = "world"
PREFIX = "cin_"                     # every collision object of this tool starts with it; a session adds its own id (see IO.prefix)
ARMS = ("left", "right")
HW_AGE_MAX_S = 0.3
HW_SILENCE_S = 0.5


def joints_of(arm: str) -> List[str]:
    return [f"arm_{arm}_joint{i}" for i in range(1, 7)]


def link6_of(arm: str) -> str:
    return f"arm_{arm}_link6"


class UserStop(Exception):
    """Ctrl-C / SIGTERM / q / EOF at a prompt."""


class PlanError(Exception):
    pass


class IO:
    def __init__(self, camera_domain: Optional[int] = None, camera_localhost_only: int = -1):
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("cut_inspection")
        self.cb = ReentrantCallbackGroup()
        # camera topics: the main node, or (other domain) a SECOND rclpy context with its own node and executor (subscriptions only)
        self.camera_plan = chk.plan_camera_context(camera_domain, self.node.context.get_domain_id(), camera_localhost_only)
        self.cam_ctx = self.cam_executor = self.cam_thread = None
        if self.camera_plan["separate_context"]:
            from rclpy.context import Context
            self.cam_ctx = Context()
            old = os.environ.get("ROS_LOCALHOST_ONLY")
            if self.camera_plan["camera_localhost_only"] is not None:
                os.environ["ROS_LOCALHOST_ONLY"] = str(self.camera_plan["camera_localhost_only"])   # read when the participant is created
            try:
                rclpy.init(args=[], context=self.cam_ctx, domain_id=self.camera_plan["camera_domain"],
                           signal_handler_options=SignalHandlerOptions.NO)
                self.cam_node = Node("cut_inspection_cameras", context=self.cam_ctx, enable_rosout=False, start_parameter_services=False)
            finally:
                if self.camera_plan["camera_localhost_only"] is not None:
                    if old is None:
                        os.environ.pop("ROS_LOCALHOST_ONLY", None)
                    else:
                        os.environ["ROS_LOCALHOST_ONLY"] = old
            self.cam_cb = ReentrantCallbackGroup()
            self.cam_executor = MultiThreadedExecutor(num_threads=2, context=self.cam_ctx)
            self.cam_executor.add_node(self.cam_node)
            self.cam_thread = threading.Thread(target=self.cam_executor.spin, daemon=True, name="camera-executor")
            self.cam_thread.start()
        else:
            self.cam_node, self.cam_cb = self.node, self.cb
        from cv_bridge import CvBridge
        self.bridge = CvBridge()
        self.stop_event = threading.Event()
        self.cleaning = False
        self.in_prompt = False
        self._goal_lock = threading.Lock()
        self._active_goal = None
        self._lock = threading.Lock()
        self.prefix = f"{PREFIX}{uuidlib.uuid4().hex[:8]}_"          # session-specific: only these objects are ever removed
        self._js: Dict[str, float] = {}
        self._js_t: Dict[str, float] = {}                             # per-joint receipt time (monotonic)
        self._hist: collections.deque = collections.deque(maxlen=4000)  # (t, 12-vector) built only from fresh joints
        self._active: Optional[dict] = None
        self._multi_active: Dict[str, dict] = {}                        # goals of a both-arms-together step, by arm
        self._cancel_clients: Dict[str, object] = {}
        self.stop_hw_owners: List[str] = []                            # owners whose HardwareState must be healthy during a post-stop standstill (real)
        self.stop_reason: str = ""
        self.initial_kind: Optional[str] = None
        self.initial_owners: Dict[str, List[str]] = {}
        self.all_joints = joints_of("left") + joints_of("right")
        self.node.create_subscription(JointState, "/joint_states", self._on_js, 50, callback_group=self.cb)
        self.cli_hw_name = HW.SERVICE
        self.cli_ik = self.node.create_client(GetPositionIK, "/compute_ik", callback_group=self.cb)
        self.cli_plan = self.node.create_client(GetMotionPlan, "/plan_kinematic_path", callback_group=self.cb)
        self.cli_apply = self.node.create_client(ApplyPlanningScene, "/apply_planning_scene", callback_group=self.cb)
        self.cli_get = self.node.create_client(GetPlanningScene, "/get_planning_scene", callback_group=self.cb)
        self.cli_valid = self.node.create_client(GetStateValidity, "/check_state_validity", callback_group=self.cb)
        self.fjt = {a: ActionClient(self.node, FollowJointTrajectory, f"/arm_{a}_trajectory_controller/follow_joint_trajectory",
                                    callback_group=self.cb) for a in ARMS}
        self.tf_buf = tf2_ros.Buffer(cache_time=rclpy.duration.Duration(seconds=30))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self.node, spin_thread=False)
        # coordinator status
        self.coord: Optional[Tuple[int, float, bool]] = None       # (state, monotonic arrival, stop_latched)
        try:
            from dual_cut_msgs.msg import CoordinatorStatus
            self.node.create_subscription(CoordinatorStatus, "/dual_cut_coordinator/status", self._on_coord, 10, callback_group=self.cb)
            self.coord_available = True
        except Exception:  # noqa: BLE001 - message package not sourced
            self.coord_available = False
        # hardware state (frozen-feedback check)
        self.hw_msgs: Dict[str, collections.deque] = {}
        self._hw_subs: Dict[str, object] = {}
        self.executor = MultiThreadedExecutor(num_threads=6)
        self.executor.add_node(self.node)
        self._spin = threading.Thread(target=self.executor.spin, daemon=True)
        self._spin.start()
        # stdin lines (prompts and the q-cancel during motion); started on demand
        self._stdin_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stdin_thread: Optional[threading.Thread] = None
        self.start_stop_watcher()

    # ------------------------------------------------------------------ callbacks
    def _on_js(self, m: JointState):
        now = time.monotonic()
        with self._lock:
            for n, p in zip(m.name, m.position):
                self._js[n] = p
                self._js_t[n] = now
            vec = chk.fresh_joint_vector(self._js, self._js_t, self.all_joints, now, chk.STATE_MAX_AGE_S)
            if vec is not None:
                self._hist.append((now, vec))

    def _on_coord(self, m):
        self.coord = (int(m.state), time.monotonic(), bool(m.stop_latched))

    def _on_hw(self, m):
        self.hw_msgs.setdefault(m.component, collections.deque(maxlen=200)).append((time.monotonic(), m))

    # ------------------------------------------------------------------ stdin / stop
    def start_stdin(self):
        if self._stdin_thread is not None:
            return

        def reader():
            while True:
                line = sys.stdin.readline()
                if line == "":
                    self._stdin_q.put(None)
                    return
                self._stdin_q.put(line.rstrip("\n"))

        self._stdin_thread = threading.Thread(target=reader, daemon=True)
        self._stdin_thread.start()

    def pending_q(self) -> bool:
        """A queued stdin line that is 'q' (the cancel key while a goal runs)."""
        with self._stdin_q.mutex:
            return any(x is not None and x.strip().lower() == "q" for x in self._stdin_q.queue)

    def prompt(self, text: str, quit_on_q: bool = True) -> str:
        """Blocking line prompt (works on a pipe: no TTY needed).  Ctrl-C / EOF raise UserStop; 'q' stops when quit_on_q."""
        self.start_stdin()
        print(text, end="", flush=True)
        self.in_prompt = True
        try:
            while True:
                if self.stop_event.is_set() and not self.cleaning:
                    raise UserStop("stop requested")
                try:
                    line = self._stdin_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if line is None:
                    self._stdin_q.put(None)
                    raise UserStop("stdin closed at a prompt")
                print(line, flush=True) if not sys.stdin.isatty() else None
                if quit_on_q and line.strip().lower() == "q":
                    self.stop_event.set()
                    raise UserStop("'q' answered")
                return line
        finally:
            self.in_prompt = False

    def request_stop(self, why: str = ""):
        """Signal-handler safe: ONLY latches the stop (an Event; no locks, no I/O, no service calls).  The cancellation is done by the
        supervision loop and by the stop-watcher thread."""
        self.stop_reason = why or self.stop_reason
        self.stop_event.set()

    def start_stop_watcher(self):
        """A worker thread (never the signal handler) that cancels the active goal as soon as the stop latch is set, and keeps trying
        every 0.5 s while a goal is still registered (also during clean-up)."""
        def watch():
            announced = False
            while True:
                self.stop_event.wait(0.2)
                if not self.stop_event.is_set():
                    continue
                if not announced:
                    print(f"\n[STOP] {self.stop_reason or 'stop requested'} - cancelling the active goal", flush=True)
                    announced = True
                try:
                    self.cancel_active()
                except Exception as e:  # noqa: BLE001
                    print("stop watcher: cancel failed:", e, flush=True)
                time.sleep(0.5)
        self._watcher = threading.Thread(target=watch, daemon=True, name="stop-watcher")
        self._watcher.start()

    def cancel_active(self):
        """Cancel the goal in flight by its UUID (works before the acceptance is known) and through its handle if there is one."""
        with self._goal_lock:
            acts = ([self._active] if self._active is not None else []) + list(self._multi_active.values())
        for act in acts:                                           # one goal normally; both goals in a both-arms-together step
            try:
                self._cancel_uuid(act["arm"], act["uuid"])
            except Exception as e:  # noqa: BLE001
                print("cancel by id failed:", e, flush=True)
            gh = act.get("handle")
            if gh is not None:
                try:
                    gh.cancel_goal_async()
                except Exception as e:  # noqa: BLE001
                    print("cancel via handle failed:", e, flush=True)

    def ensure_cancel_client(self, arm: str):
        """The arm's CancelGoal client (created once; a both-arms step creates both before its threads start)."""
        from action_msgs.srv import CancelGoal
        cli = self._cancel_clients.get(arm)
        if cli is None:
            cli = self._cancel_clients[arm] = self.node.create_client(
                CancelGoal, f"/arm_{arm}_trajectory_controller/follow_joint_trajectory/_action/cancel_goal", callback_group=self.cb)
        return cli

    def _cancel_uuid(self, arm: str, goal_uuid):
        """CancelGoal for exactly this goal id (zero stamp: not a cancel-all).  Returns the future."""
        from action_msgs.srv import CancelGoal
        cli = self.ensure_cancel_client(arm)
        req = CancelGoal.Request()
        req.goal_info.goal_id = goal_uuid
        return cli.call_async(req)

    def check_stop(self):
        if self.cleaning:
            return
        if self.stop_event.is_set() or self.pending_q():
            self.stop_event.set()
            raise UserStop("stop requested")

    def shutdown(self):
        try:
            if self.cam_ctx is not None:
                self.cam_executor.shutdown(timeout_sec=2.0)
                self.cam_thread.join(timeout=3.0)
                self.cam_node.destroy_node()
                self.cam_ctx.shutdown()
            self.executor.shutdown(timeout_sec=2.0)
            self._spin.join(timeout=3.0)          # no executor thread may still run when the context goes away (abort at exit)
            self.node.destroy_node()
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ futures
    def wait(self, fut, timeout: float, what: str, allow_stop: bool = True):
        t0 = time.monotonic()
        while not fut.done():
            if allow_stop:
                self.check_stop()
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"{what} timed out after {timeout:.0f} s")
            time.sleep(0.01)
        return fut.result()

    def wait_for(self, client, name: str, timeout: float = 10.0):
        t0 = time.monotonic()
        while not client.wait_for_service(timeout_sec=0.2):
            self.check_stop()
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"service {name} not available (is the dual move_group running?)")

    # ------------------------------------------------------------------ hardware
    def hardware_components(self):
        comps, err = None, "not queried"
        for _ in range(3):                       # the controller manager can be slow to answer under load; fail closed after 3 tries
            comps, err = HW.query_hardware(self.node, lambda dt: time.sleep(dt), 8.0)
            if comps:
                break
        return comps, err

    def hw_start(self):
        """Subscribe every igus_rebel_msgs/HardwareState topic of the graph (one per driver node)."""
        from igus_rebel_msgs.msg import HardwareState
        t_end = time.monotonic() + 1.5
        while time.monotonic() < t_end:
            time.sleep(0.1)
        for name, types in self.node.get_topic_names_and_types():
            if HW.HW_STATE_TYPE in types and name not in self._hw_subs:
                qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
                self._hw_subs[name] = self.node.create_subscription(HardwareState, name, self._on_hw, qos, callback_group=self.cb)
        time.sleep(1.2)

    def hw_preflight(self, owners: Sequence[str]) -> List[str]:
        """[] = every owning component shows fresh, advancing, healthy robot data."""
        fails: List[str] = []
        if not owners:
            return ["no hardware component owns the arm's joints"]
        now = time.monotonic()
        for o in owners:
            msgs = list(self.hw_msgs.get(o, []))
            msgs = [(t, m) for t, m in msgs if now - t <= 1.5]
            if not msgs:
                fails.append(f"{o}: no igus_rebel_msgs/HardwareState messages (topic /<driver>/hardware_state)")
                continue
            fails += [f"{o}: {x}" for x in HW.feedback_window_failures(msgs, now, HW_AGE_MAX_S)]
            fails += [f"{o}: {x}" for x in HW.hardware_state_failures(msgs[-1][1])]
        return fails

    def hw_run_failures(self, owners: Sequence[str]) -> List[str]:
        """Runtime health of the given owner components: messages in the last 1.5 s, the newest <= 0.5 s old, status_fresh, connected,
        activated, not latched, drives enabled, status_sequence ADVANCING across the window (hw_owner.feedback_window_failures),
        and no move_active (another motion source)."""
        now = time.monotonic()
        fails: List[str] = []
        if not owners:
            return ["no hardware component owns the joints (health cannot be established)"]
        for o in owners:
            msgs = [(t, m) for t, m in list(self.hw_msgs.get(o, [])) if now - t <= 1.5]
            if not msgs:
                fails.append(f"{o}: no HardwareState message for > 1.5 s (robot data not trustworthy)")
                continue
            fails += [f"{o}: {x}" for x in HW.feedback_window_failures(msgs, now, HW_SILENCE_S)]
            fails += [f"{o}: {x}" for x in HW.hardware_state_run_failures(msgs[-1][1])]
        return fails

    # ------------------------------------------------------------------ joint states
    def current_all(self, max_age: float = chk.STATE_MAX_AGE_S) -> Optional[Dict[str, float]]:
        """All 12 joints of BOTH arms, each received within max_age s and finite; else None."""
        with self._lock:
            vec = chk.fresh_joint_vector(self._js, self._js_t, self.all_joints, time.monotonic(), max_age)
        return None if vec is None else dict(zip(self.all_joints, vec.tolist()))

    def wait_joint_states(self, timeout=10.0) -> Dict[str, float]:
        t0 = time.monotonic()
        while True:
            q = self.current_all()
            if q is not None:
                return q
            self.check_stop()
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("no fresh /joint_states for every joint of both arms (arm_left_joint1..6, arm_right_joint1..6)")
            time.sleep(0.05)

    def q_arm(self, arm: str) -> np.ndarray:
        q = self.wait_joint_states()
        return np.array([q[j] for j in joints_of(arm)])

    def motion_since(self, t_mono: float) -> float:
        """Largest per-joint peak-to-peak (rad, all 12 joints) of the fresh samples received since t_mono; NaN when fewer than two samples."""
        with self._lock:
            arr = [q for t, q in self._hist if t >= t_mono]
        if len(arr) < 2:
            return float("nan")
        return float(np.max(np.ptp(np.array(arr), axis=0)))

    def standstill_now(self, window=1.0, tol=0.002) -> Tuple[bool, str]:
        with self._lock:
            hist = list(self._hist)
        return chk.standstill_verdict(hist, time.monotonic(), window, tol)

    def wait_standstill(self, window=1.0, tol=0.002, timeout=60.0, check=True):
        """BOTH arms (all 12 joints) stand still for `window` s on fresh samples covering the whole window."""
        t0 = time.monotonic()
        while True:
            if check:
                self.check_stop()
            ok, why = self.standstill_now(window, tol)
            if ok:
                return
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"the arms did not come to a standstill within {timeout:.0f} s ({why})")
            time.sleep(0.05)

    def joint_state_msg(self, q: Dict[str, float]) -> JointState:
        js = JointState()
        js.name = list(q.keys())
        js.position = [float(v) for v in q.values()]
        return js

    def state_with(self, arm: str, q6: Sequence[float], base: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """Both arms' joints: `base` (default the current state) with the arm's six joints replaced by q6."""
        s = dict(base or self.wait_joint_states())
        for j, v in zip(joints_of(arm), q6):
            s[j] = float(v)
        return s

    # ------------------------------------------------------------------ TF
    def lookup(self, target: str, source: str, stamp_ns: Optional[int] = None, timeout: float = 2.0) -> Tuple[np.ndarray, bool]:
        """T_target_source; (T, exact_stamp)."""
        def to_T(tf):
            t, q = tf.transform.translation, tf.transform.rotation
            return geo.make_T(geo.quat_to_R([q.x, q.y, q.z, q.w]), [t.x, t.y, t.z])

        if stamp_ns:
            try:
                tf = self.tf_buf.lookup_transform(target, source, rclpy.time.Time(nanoseconds=int(stamp_ns)),
                                                  rclpy.duration.Duration(seconds=0.5))
                return to_T(tf), True
            except Exception:  # noqa: BLE001
                pass
        t0 = time.monotonic()
        while True:
            try:
                tf = self.tf_buf.lookup_transform(target, source, rclpy.time.Time(), rclpy.duration.Duration(seconds=0.5))
                return to_T(tf), False
            except Exception as e:  # noqa: BLE001
                self.check_stop()
                if time.monotonic() - t0 > timeout:
                    raise RuntimeError(f"TF {target} <- {source} unavailable: {e}")
                time.sleep(0.05)

    def now_ns(self) -> int:
        return self.node.get_clock().now().nanoseconds

    # ------------------------------------------------------------------ cameras
    def grab(self, color_topic: str, depth_topic: str, info_topic: str, after_ns: int, timeout: float = 10.0,
             max_pair_dt_s: float = 0.040, tick: Optional[Callable[[], None]] = None) -> Optional[dict]:
        """Newest colour+depth pair whose COLOUR AND DEPTH stamps are both later than after_ns; `tick()` (supervision, may raise) runs
        every poll.  (Original contract:) (temporary subscriptions, destroyed afterwards).
        Returns {color(bgr), depth(uint16 mm), color_stamp_ns, depth_stamp_ns, info(CameraInfo), depth_encoding} or None."""
        cbuf: collections.deque = collections.deque(maxlen=6)
        dbuf: collections.deque = collections.deque(maxlen=6)
        info: List[CameraInfo] = []
        subs = [self.cam_node.create_subscription(Image, color_topic, cbuf.append, qos_profile_sensor_data, callback_group=self.cam_cb),
                self.cam_node.create_subscription(Image, depth_topic, dbuf.append, qos_profile_sensor_data, callback_group=self.cam_cb),
                self.cam_node.create_subscription(CameraInfo, info_topic, lambda m: info.append(m), qos_profile_sensor_data,
                                                  callback_group=self.cam_cb)]
        st = lambda m: m.header.stamp.sec * 10 ** 9 + m.header.stamp.nanosec  # noqa: E731
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout:
                self.check_stop()
                if tick is not None:
                    tick()
                for c in reversed(list(cbuf)):
                    if st(c) <= after_ns:
                        continue
                    ds = [d for d in list(dbuf) if abs(st(d) - st(c)) <= max_pair_dt_s * 1e9 and st(d) > after_ns]
                    if ds and info:
                        d = min(ds, key=lambda x: abs(st(x) - st(c)))
                        depth = self.bridge.imgmsg_to_cv2(d, "passthrough")
                        if depth.dtype != np.uint16:                      # 32FC1 metres -> 16-bit mm
                            depth = np.clip(np.nan_to_num(depth.astype(np.float64)) * 1000.0, 0, 65535).astype(np.uint16)
                        return {"color": self.bridge.imgmsg_to_cv2(c, "bgr8"), "depth": depth, "color_stamp_ns": st(c),
                                "depth_stamp_ns": st(d), "info": info[-1], "depth_encoding": d.encoding,
                                "color_encoding": c.encoding, "frame_id": c.header.frame_id}
                time.sleep(0.03)
            return None
        finally:
            for s in subs:
                self.cam_node.destroy_subscription(s)

    def coord_publishers(self) -> int:
        return len(self.node.get_publishers_info_by_topic("/dual_cut_coordinator/status"))

    def topic_publishers(self, topic: str) -> int:
        """Publishers of a CAMERA topic, looked up in the camera context (the camera domain)."""
        return len(self.cam_node.get_publishers_info_by_topic(topic))

    # ------------------------------------------------------------------ planning scene
    def world_objects(self) -> Dict[str, CollisionObject]:
        self.wait_for(self.cli_get, "/get_planning_scene")
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.WORLD_OBJECT_GEOMETRY | PlanningSceneComponents.WORLD_OBJECT_NAMES
        resp = self.wait(self.cli_get.call_async(req), 10.0, "get_planning_scene", allow_stop=False)
        return {o.id: o for o in resp.scene.world.collision_objects}

    def _apply(self, objs: List[CollisionObject]):
        self.wait_for(self.cli_apply, "/apply_planning_scene")
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.world.collision_objects = objs
        req = ApplyPlanningScene.Request()
        req.scene = scene
        resp = self.wait(self.cli_apply.call_async(req), 10.0, "apply_planning_scene", allow_stop=False)
        if not resp.success:
            raise RuntimeError("apply_planning_scene refused")

    def add_box(self, name: str, prim: dict):
        assert name.startswith(self.prefix), name
        co = CollisionObject()
        co.id = name
        co.header.frame_id = WORLD
        co.operation = CollisionObject.ADD
        p = SolidPrimitive()
        p.type = SolidPrimitive.BOX
        p.dimensions = [float(v) for v in prim["size"]]
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = [float(v) for v in prim["center"]]
        q = prim["quat_xyzw"]
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = [float(v) for v in q]
        co.primitives = [p]
        co.primitive_poses = [pose]
        self._apply([co])

    def foreign_cin_objects(self) -> List[str]:
        """cin_* objects that belong to ANOTHER session (never touched by this one)."""
        return sorted(n for n in self.world_objects() if n.startswith(PREFIX) and not n.startswith(self.prefix))

    def remove_cin_objects(self) -> List[str]:
        """Remove THIS session's objects only (prefix cin_<session id>_); returns the names of its objects still present."""
        names = sorted(n for n in self.world_objects() if n.startswith(self.prefix))
        objs = []
        for n in names:
            co = CollisionObject()
            co.id = n
            co.header.frame_id = WORLD
            co.operation = CollisionObject.REMOVE
            objs.append(co)
        if objs:
            self._apply(objs)
        return sorted(n for n in self.world_objects() if n.startswith(self.prefix))

    # ------------------------------------------------------------------ IK / plan / validity
    def compute_ik(self, arm: str, T_world_link6: np.ndarray, seed_q6: Sequence[float], timeout=0.2,
                   avoid_collisions=True) -> Optional[np.ndarray]:
        self.wait_for(self.cli_ik, "/compute_ik")
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = f"arm_{arm}"
        r.robot_state.joint_state = self.joint_state_msg(self.state_with(arm, seed_q6))
        r.avoid_collisions = bool(avoid_collisions)
        r.ik_link_name = link6_of(arm)
        ps = PoseStamped()
        ps.header.frame_id = WORLD
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = [float(v) for v in T_world_link6[:3, 3]]
        q = geo.R_to_quat(T_world_link6[:3, :3])
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
        r.pose_stamped = ps
        r.timeout = DurationMsg(sec=int(timeout), nanosec=int((timeout % 1) * 1e9))
        resp = self.wait(self.cli_ik.call_async(req), timeout + 5.0, "compute_ik")
        if resp.error_code.val != 1:
            return None
        pos = dict(zip(resp.solution.joint_state.name, resp.solution.joint_state.position))
        js = joints_of(arm)
        if not all(j in pos for j in js):
            return None
        return np.array([pos[j] for j in js])

    def plan(self, arm: str, q_start6, q_goal6, scale: float, planning_time=5.0, attempts=3, acc_scale: float = chk.ACC_SCALING):
        """Joint-space plan of one arm (the other arm stays at its current joints).  Returns (times, pos, vel, acc, joint_trajectory)."""
        self.wait_for(self.cli_plan, "/plan_kinematic_path")
        req = GetMotionPlan.Request()
        mp: MotionPlanRequest = req.motion_plan_request
        mp.group_name = f"arm_{arm}"
        mp.start_state.joint_state = self.joint_state_msg(self.state_with(arm, q_start6))
        mp.start_state.is_diff = False
        c = Constraints()
        for j, v in zip(joints_of(arm), q_goal6):
            jc = JointConstraint()
            jc.joint_name, jc.position = j, float(v)
            jc.tolerance_above = jc.tolerance_below = 1e-3
            jc.weight = 1.0
            c.joint_constraints.append(jc)
        mp.goal_constraints = [c]
        mp.allowed_planning_time = float(planning_time)
        mp.num_planning_attempts = int(attempts)
        mp.max_velocity_scaling_factor = float(scale)
        mp.max_acceleration_scaling_factor = float(min(acc_scale, chk.ACC_SCALING))
        resp = self.wait(self.cli_plan.call_async(req), planning_time * attempts + 15.0, "plan_kinematic_path")
        res = resp.motion_plan_response
        if res.error_code.val != 1:
            raise PlanError(f"planning failed (MoveIt error {res.error_code.val})")
        jt = res.trajectory.joint_trajectory
        try:
            times, pos, vel, acc = chk.parse_trajectory(jt, joints_of(arm))
        except ValueError as e:
            raise PlanError(str(e))
        return times, pos, vel, acc, jt

    def make_joint_trajectory(self, arm: str, times, pos, vel, acc):
        """The JointTrajectory that is actually sent (positions, velocities AND accelerations per sample)."""
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        jt = JointTrajectory()
        jt.joint_names = joints_of(arm)
        for t, p, v, a in zip(times, pos, vel, acc):
            pt = JointTrajectoryPoint()
            pt.positions, pt.velocities, pt.accelerations = [float(x) for x in p], [float(x) for x in v], [float(x) for x in a]
            ns = int(round(float(t) * 1e9))
            pt.time_from_start = DurationMsg(sec=ns // 10 ** 9, nanosec=ns % 10 ** 9)
            jt.points.append(pt)
        return jt

    def state_valid(self, arm: str, q6, base: Optional[Dict[str, float]] = None) -> Tuple[bool, List[Tuple[str, str]]]:
        """Is this arm pose valid with the OTHER arm where it currently is (full robot state, whole scene)?"""
        self.wait_for(self.cli_valid, "/check_state_validity")
        req = GetStateValidity.Request()
        req.group_name = ""
        req.robot_state.joint_state = self.joint_state_msg(self.state_with(arm, q6, base))
        resp = self.wait(self.cli_valid.call_async(req), 5.0, "check_state_validity")
        return bool(resp.valid), [(c.contact_body_1, c.contact_body_2) for c in resp.contacts]

    def state_valid_pair(self, q_left6, q_right6, base: Optional[Dict[str, float]] = None) -> Tuple[bool, List[Tuple[str, str]]]:
        """Is the COMBINED pose valid: BOTH arms' six joints replaced (everything else from `base`), whole robot state (group ''), whole
        scene incl. the cin_ carton - the same /check_state_validity call as state_valid, with both arms at their own sample."""
        self.wait_for(self.cli_valid, "/check_state_validity")
        req = GetStateValidity.Request()
        req.group_name = ""
        req.robot_state.joint_state = self.joint_state_msg(self.state_with("right", q_right6, self.state_with("left", q_left6, base)))
        resp = self.wait(self.cli_valid.call_async(req), 5.0, "check_state_validity")
        return bool(resp.valid), [(c.contact_body_1, c.contact_body_2) for c in resp.contacts]

    def pair_path_valid(self, q_left: np.ndarray, q_right: np.ndarray, base: Optional[Dict[str, float]] = None):
        """Combined check of time-aligned samples (rows i of both arrays are the same instant).  Returns (ok, n_checked, first invalid index
        or None, contacts of the first invalid sample)."""
        base = base or self.wait_joint_states()
        for i, (ql, qr) in enumerate(zip(q_left, q_right)):
            ok, contacts = self.state_valid_pair(ql, qr, base)
            if not ok:
                return False, i + 1, i, contacts
        return True, len(q_left), None, []

    def path_valid(self, arm: str, pos: np.ndarray, base: Optional[Dict[str, float]] = None) -> Tuple[bool, int, Optional[int]]:
        """Densified per-waypoint check.  Returns (ok, n_checked, index of the first invalid sample or None)."""
        dense = chk.densify(pos, chk.DENSIFY_STEP_RAD)
        base = base or self.wait_joint_states()
        for i, q in enumerate(dense):
            ok, _ = self.state_valid(arm, q, base)
            if not ok:
                return False, i + 1, i
        return True, len(dense), None


    # ------------------------------------------------------------------ execution (lifecycle after tools/mocap_dataset/replay_episode.py)
    def _stop_reason(self) -> Optional[str]:
        if self.stop_event.is_set():
            return "stop requested (Ctrl-C / SIGTERM / q)"
        if self.pending_q():
            self.stop_event.set()
            return "'q' entered"
        return None

    def hw_sequence_baseline(self, owners: Sequence[str]) -> Dict[str, Optional[int]]:
        """Latest HardwareState status_sequence per owner right now (None when there is none)."""
        out: Dict[str, Optional[int]] = {}
        for o in owners:
            msgs = list(self.hw_msgs.get(o, []))
            out[o] = int(msgs[-1][1].status_sequence) if msgs else None
        return out

    def verify_standstill(self, timeout: float = 15.0, window: float = 1.0, tol: float = 0.003) -> Tuple[bool, str]:
        """After a stop: BOTH arms stand still on FRESH, finite joint samples covering a whole window, AND (when stop_hw_owners is set =
        real hardware) the HardwareState of every owner is healthy (hw_owner window checks) AND its status_sequence ADVANCES beyond the
        baseline recorded at the START of this verification, message by message, with no stall > 0.3 s, throughout the window
        (/joint_states alone can be frozen).  Never raises, ignores stop latches."""
        t0 = time.monotonic()
        owners = list(self.stop_hw_owners)
        baseline = self.hw_sequence_baseline(owners) if owners else {}
        hw_ok_since: Optional[float] = None
        last = "not evaluated"
        while time.monotonic() - t0 < timeout:
            now = time.monotonic()
            st_ok, st_msg = self.standstill_now(window, tol)
            hw_f: List[str] = []
            if owners:
                hw_f = self.hw_run_failures(owners)
                for o in owners:
                    msgs = [(t, int(m.status_sequence)) for t, m in list(self.hw_msgs.get(o, []))]
                    hw_f += [f"{o}: {x}" for x in chk.sequence_progress_failures(msgs, baseline.get(o), now, window, t0)]
            if hw_f:
                hw_ok_since = None
            elif hw_ok_since is None:
                hw_ok_since = now
            hw_ok = (not owners) or (hw_ok_since is not None and now - hw_ok_since >= window)
            last = f"standstill: {st_msg}; hardware feedback: " + ("n/a (mock)" if not owners else ("; ".join(hw_f) or
                                                                                 ("healthy, sequence advancing" if hw_ok else "healthy for < window")))
            if st_ok and hw_ok:
                return True, last
            time.sleep(0.05)
        return False, f"not confirmed within {timeout:g} s ({last})"

    def _finish_goal(self, arm: str, uuid_msg, send_fut, handle, res_fut, out: dict, accept_timeout_unknown: float,
                     terminal_wait: float) -> None:
        """Bring the goal to a CONFIRMED end.  A goal that ended on its own (result decoded, no reason) is just decoded.  Otherwise:
        cancel by UUID every 0.5 s (and through the handle once there is one - also when the acknowledgement arrives late) until a
        decoded result with a terminal status arrives; if the acknowledgement stays unknown, keep cancelling by id for
        accept_timeout_unknown s.  Exception-safe: every step is guarded and problems are collected.  Fills out[terminal_status,
        cancel_codes, stop_confirmed, standstill_ok, standstill_detail, problems]."""
        problems = out.setdefault("problems", [])
        codes = out.setdefault("cancel_codes", [])
        calls: list = []
        h_fut = None
        t0 = time.monotonic()
        acked = send_fut is not None and send_fut.done()
        if res_fut is not None and res_fut.done() and out.get("reason") is None and not out.get("exc"):
            pass                                                   # normal end: decode below
        else:
            window = terminal_wait if (acked or send_fut is None) else accept_timeout_unknown
            if send_fut is not None and not acked:
                print(f"\n*** goal acknowledgement unknown: cancelling goal {out.get('uuid')} by its id for up to {window:g} s", flush=True)
            last = -1.0
            while time.monotonic() - t0 < window:
                now = time.monotonic()
                try:
                    if send_fut is not None and send_fut.done() and handle is None:
                        try:
                            handle = send_fut.result()
                            out["accepted"] = bool(handle.accepted)
                            if handle.accepted:
                                with self._goal_lock:
                                    ent = self._multi_active.get(arm) or self._active
                                    if ent is not None:
                                        ent["handle"] = handle
                                res_fut = handle.get_result_async()
                                handle.cancel_goal_async()
                                print("    the acknowledgement arrived: goal ACCEPTED, cancelling through its handle too", flush=True)
                            else:
                                out["terminal_status"] = None
                                out["rejected"] = True
                                break                              # rejected: there is no goal to stop
                        except Exception as e:  # noqa: BLE001
                            problems.append(f"late acknowledgement handling failed: {e!r}")
                            handle = handle or object()
                    if res_fut is not None and res_fut.done():
                        break
                    if now - last >= 0.5:
                        last = now
                        try:
                            calls.append(self._cancel_uuid(arm, uuid_msg))
                        except Exception as e:  # noqa: BLE001
                            problems.append(f"cancel request failed: {e!r}")
                        if handle is not None and hasattr(handle, "cancel_goal_async") and getattr(handle, "accepted", False):
                            try:
                                h_fut = handle.cancel_goal_async()
                            except Exception as e:  # noqa: BLE001
                                problems.append(f"cancel via handle failed: {e!r}")
                    for c in list(calls):
                        if c.done():
                            calls.remove(c)
                            try:
                                codes.append(int(c.result().return_code) if c.exception() is None else f"error {c.exception()}")
                            except Exception as e:  # noqa: BLE001
                                problems.append(f"cancel reply unreadable: {e!r}")
                except Exception as e:  # noqa: BLE001
                    problems.append(f"cancel loop step failed: {e!r}")
                time.sleep(0.03)
        # decode the terminal result
        status = None
        try:
            if res_fut is not None and res_fut.done() and res_fut.exception() is None:
                r = res_fut.result()
                status = int(r.status)
                out["error_code"] = int(r.result.error_code)
        except Exception as e:  # noqa: BLE001
            problems.append(f"result unreadable: {e!r}")
        out["terminal_status"] = status
        confirmed = chk.cancel_confirmed(status) or bool(out.get("rejected"))
        stopped = out.get("reason") is not None or bool(out.get("exc"))
        out["goal_end_confirmed"] = confirmed
        if stopped or not confirmed:
            ok, detail = self.verify_standstill()
            out["standstill_ok"], out["standstill_detail"] = ok, detail
            out["stop_confirmed"] = bool(confirmed and ok)
        else:
            out["stop_confirmed"] = None                           # no stop was needed

    def execute(self, arm: str, jt, times: np.ndarray, pos: np.ndarray, guard: Callable[[float, np.ndarray], Optional[str]],
                pre_send: Optional[Callable[[], None]] = None, accept_timeout_s: float = 2.0, unknown_cancel_s: float = 15.0,
                terminal_wait_s: float = 12.0, timeout_extra_s: float = 30.0, multi: bool = False,
                abort_hook: Optional[Callable[[str], None]] = None) -> dict:
        """Send the trajectory to the arm's FollowJointTrajectory action and supervise it.

        ORDER: goal id generated -> stop latch checked -> pre_send() (final gates, may raise: then NOTHING is sent) -> stop latch
        again -> goal id RECORDED as the active goal -> send_goal_async(goal_uuid=id).  Every exit after that point (stop latch,
        guard reason, no acknowledgement, late acknowledgement, exception, timeout) goes through _finish_goal: cancel by id (and via
        the handle), decode the terminal result, verify a fresh standstill.  Returns a dict (sent, accepted, uuid, status, error_code,
        reason, terminal_status, cancel_codes, stop_confirmed [None = no stop was needed], standstill_ok, problems); an exception
        raised during supervision is re-raised AFTER the goal was brought to its end (the dict is attached as e.cin_result).
        multi=True: one of several goals of a both-arms-together step (registered per arm, so the stop watcher cancels all of them);
        abort_hook(reason) is called at once when this goal's supervision ends it abnormally (before it is brought to its end), so
        the caller can have the other arm's goal cancelled in the same moment."""
        cli = self.fjt[arm]
        if not cli.wait_for_server(timeout_sec=5.0):
            raise RuntimeError(f"FollowJointTrajectory action server /arm_{arm}_trajectory_controller/follow_joint_trajectory not available "
                               f"(controller active? `ros2 control list_controllers`)")
        from unique_identifier_msgs.msg import UUID
        uuid_msg = UUID(uuid=list(uuidlib.uuid4().bytes))
        out: dict = {"sent": False, "accepted": None, "uuid": bytes(uuid_msg.uuid).hex(), "status": None, "error_code": None,
                     "reason": None, "terminal_status": None, "cancel_codes": [], "problems": [], "stop_confirmed": None}
        self.check_stop()
        gate_t = None
        if pre_send is not None:
            repl = pre_send()                                      # final gates; may return (trajectory, times, positions[, gate time])
            if repl is not None:
                jt, times, pos = repl[:3]
                gate_t = repl[3] if len(repl) > 3 else None
        self.check_stop()
        if gate_t is not None and time.monotonic() - gate_t > chk.GATE_MAX_AGE_S:      # the gate must be fresh AT the send
            raise SystemExit(f"REFUSED: the final gate is {time.monotonic() - gate_t:.2f} s old at the send (> {chk.GATE_MAX_AGE_S} s)")
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = jt
        goal.trajectory.header.stamp.sec = 0
        goal.trajectory.header.stamp.nanosec = 0
        send_fut = handle = res_fut = None
        exc: Optional[BaseException] = None
        with self._goal_lock:
            if multi:
                self._multi_active[arm] = {"arm": arm, "uuid": uuid_msg, "handle": None}
            else:
                self._active = {"arm": arm, "uuid": uuid_msg, "handle": None}
        try:
            out["sent"] = True                                     # from here the goal may be transmitted
            t_send = time.monotonic()                              # ALL elapsed times (guard, timeouts) are based on the SEND time
            send_fut = cli.send_goal_async(goal, goal_uuid=uuid_msg)
            while True:                                            # ONE supervision loop: acknowledgement wait AND run
                el = time.monotonic() - t_send
                if handle is None and send_fut.done():
                    handle = send_fut.result()
                    out["accepted"] = bool(handle.accepted)
                    if not handle.accepted:
                        out["rejected"] = True
                        raise RuntimeError("FollowJointTrajectory goal rejected by the controller")
                    with self._goal_lock:
                        (self._multi_active[arm] if multi else self._active)["handle"] = handle
                    res_fut = handle.get_result_async()
                if res_fut is not None and res_fut.done():
                    if abort_hook is not None:              # both-arms step: a controller-side end that is not SUCCEEDED (e.g. a JTC
                        try:                                 # tolerance abort) must stop the other arm NOW, not after it finished
                            rr = res_fut.result()
                            st, code = int(rr.status), int(rr.result.error_code)
                        except Exception as e:  # noqa: BLE001
                            st, code = -1, -1
                            print("result decode failed:", e, flush=True)
                        if st != 4 or code != 0:             # 4 = action_msgs GoalStatus.STATUS_SUCCEEDED
                            abort_hook(f"{arm} arm: controller ended the goal (status {st}, error_code {code})")
                    break
                why = self._stop_reason()
                if why is None:
                    q_now = self.current_all()
                    if q_now is None:
                        why = "no fresh /joint_states for both arms while the goal is in flight"
                    else:
                        try:
                            why = guard(el, np.array([q_now[j] for j in joints_of(arm)]))
                        except Exception as e:  # noqa: BLE001
                            why = f"supervision failed: {type(e).__name__}: {e}"
                if why is None and handle is None and el > accept_timeout_s:
                    why = f"no acknowledgement within {accept_timeout_s:g} s"
                if why is None and el > float(times[-1]) + timeout_extra_s:
                    why = f"goal did not finish within {times[-1] + timeout_extra_s:.0f} s"
                if why:
                    out["reason"] = why
                    print(f"[CANCEL] {why}", flush=True)
                    if abort_hook is not None:
                        abort_hook(f"{arm} arm: {why}")
                    break
                time.sleep(0.02 if handle is None else 0.05)
        except BaseException as e:  # noqa: BLE001 - also KeyboardInterrupt: the goal must still be ended
            exc = e
            out["exc"] = repr(e)
            out["reason"] = out["reason"] or f"exception {type(e).__name__}: {e}"
            if abort_hook is not None:
                abort_hook(f"{arm} arm: {out['reason']}")
        finally:
            try:
                self._finish_goal(arm, uuid_msg, send_fut, handle, res_fut, out, unknown_cancel_s, terminal_wait_s)
            finally:
                with self._goal_lock:
                    if out.get("goal_end_confirmed"):
                        if multi:
                            self._multi_active.pop(arm, None)
                        else:
                            self._active = None          # an unconfirmed goal stays the active one: a later stop request keeps cancelling it
        out["status"] = out["terminal_status"]
        if exc is not None:
            exc.cin_result = out
            raise exc
        return out
