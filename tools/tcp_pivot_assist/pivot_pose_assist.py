#!/usr/bin/env python3
"""Move the arm to the TCP-pivot orientations by itself, rotating "in the air" about the tip.

The operator keeps the knife tip seated in the dimple, starts this script, and for each pose of the
tcp_pivot POSE_PLAN: LIFT straight up by --hover-mm, ROTATE about the hover point (the tip stays at the
hover point), DESCEND to --stop-above-mm above the dimple.  Each motion needs a typed `y`.  Then the
operator lowers the last few mm with the keyboard, seats the tip, clicks Capture in the UI and presses
Enter here.  Without --execute nothing is sent to the arm (dry run: plan, print, exit).

Read README.md before the first use.  Never run it against the real arm without the operator at the
e-stop, and never without the dry run first.

  ROS_DOMAIN_ID=<the stack's> ... python3 tools/tcp_pivot_assist/pivot_pose_assist.py \
      --session ~/dual_arm_calibration/tcp_right_20261209 --drop 3,7,8            # dry run
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import re
import select
import signal
import sys
import termios
import threading
import time
import tty
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pivot_assist_core as core  # noqa: E402

HARD_MAX_JOINT_VEL = 0.15      # rad/s, rejected above
MAX_JOINT_ACCEL = 0.4          # rad/s^2
MAX_JUMP_RAD = 0.1
MAX_JOINT1_DEV_DEG = 15.0
DRIFT_WARN_MM = 3.0
END_TOL_MM = 3.0               # tip position tolerance after a motion
END_TOL_DEG = 1.5


class RunStop(Exception):
    """Stop the whole run (motion failed, cancelled, state not as expected)."""


SHOW_START_MAX_SIDE_MM = 10.0   # show mode: start tip at most this far sideways from the dimple


SHOW_START_Z_TOL_MM = 5.0       # the other TCP reads the previous run's hover pose up to ~5 mm differently
MIN_BLADE_CLEAR_M = 0.0015
MAX_WANDER_M = 0.060            # ROTATE: the tip may swing at most this far sideways of the dimple


def _say(*args):
    """print that never raises (the terminal may be gone while the arm still has to be stopped)."""
    try:
        print(*args, flush=True)
    except OSError:
        pass


def blade_clear(R, r, a):
    """Blade box height above the block at the stop; in show mode also for where the session fit puts the real blade."""
    stop = a.stop_above_mm / 1000.0
    clear = core.blade_clearance_above_block(R, r, stop)
    r_ref = getattr(a, "r_ref", None)
    if r_ref is not None:
        z = float((R @ (core.blade_box_corners_tool0(r_ref) - r).T).T[:, 2].min())
        clear = min(clear, stop + z - core.BLOCK_RIM_ABOVE_PIVOT_M)
    return clear


def require_at_dimple(T, p, r, a):
    """Show mode: the next LIFT runs without the block in the scene, so only from (nearly) above the dimple."""
    tip = core.pivot_point(T, r)
    dh = float(np.linalg.norm((tip - p)[:2])) * 1000.0
    dz = float(tip[2] - p[2]) * 1000.0
    up = a.hover_mm + SHOW_START_Z_TOL_MM
    if dh > SHOW_START_MAX_SIDE_MM or dz > up or dz < -5.0:
        raise RunStop(f"the tip is not at the dimple ({dh:.1f} mm sideways, {dz:+.1f} mm vertically; limits: "
                      f"{SHOW_START_MAX_SIDE_MM:g} mm sideways, at most {up:g} mm above, 5 mm below): seat it first")
    return dh, dz


class _ShowDone(Exception):
    """Show mode finished normally (leaves the common try block)."""


class PoseSkip(Exception):
    """This pose cannot be done; carry on with the next one."""


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="session dir with tcp_pivot.jsonl (r is solved from its poses)")
    ap.add_argument("--r-tool0", help="pivot point in igus_tool0 as x,y,z in mm; write it with = : --r-tool0=-45.8,-90.3,102.1. "
                    "Outside --show exactly one of --session / --r-tool0 is required; with --show it is the TCP to show "
                    "(default: the session's own fit)")
    ap.add_argument("--show", type=int, default=0, metavar="N",
                    help="SHOW mode (0 = off): go to N (1..8) knife orientations above the session's dimple and stop "
                         "--stop-above-mm above it, so the operator can see whether the blade tip is straight above the "
                         "dimple at each. Needs --session. Never captures, never writes a file")
    ap.add_argument("--ref-tip-offset-mm", type=float, default=0.0,
                    help="show mode: the real tip is this far along the knife beyond the session's pivot point "
                         "(dimple depth, e.g. 1.6); only changes the printed prediction")
    ap.add_argument("--show-dir", type=int, choices=[1, -1], default=None,
                    help="show mode: order of the tilt directions (1: 0,90,180,270; -1: 0,270,180,90). "
                         "Default: plan both from where the arm is and use the one that plans more poses")
    ap.add_argument("--show-tilt-deg", type=float, default=25.0, help="show mode: knife tilt from vertical (10..35)")
    ap.add_argument("--drop", default="", help="1-based pose numbers of the session to leave out of the fit, e.g. 3,7,8")
    ap.add_argument("--rotate-mode", choices=["joint", "cartesian"], default="joint",
                    help="joint (default): joint-space move to the IK of the target, checked for collisions and tip "
                         "height; cartesian: exact rotation about the tip (often infeasible near the wrist singularity)")
    ap.add_argument("--min-air-mm", type=float, default=10.0,
                    help="joint mode: the tip must stay at least this high above the dimple during the rotation")
    ap.add_argument("--hover-mm", type=float, default=20.0, help="tip height above the dimple while rotating")
    ap.add_argument("--stop-above-mm", type=float, default=10.0,
                    help="tip height above the dimple where the descend stops (default 10: rim is 1.5 mm, the blade "
                         "collision box reaches 3-5 mm below the tip point)")
    ap.add_argument("--max-joint-vel", type=float, default=0.10, help="rad/s per joint (hard cap 0.15)")
    ap.add_argument("--poses", default="", help="comma list of fixed POSE_PLAN ids (default: adaptive poses; most plan "
                    "poses are unreachable from a typical pivot posture)")
    ap.add_argument("--need-fit", type=int, default=None, help="adaptive: fit poses to add (default 8 - kept fit poses)")
    ap.add_argument("--need-validate", type=int, default=None, help="adaptive: validate poses to add (default 4 - kept)")
    ap.add_argument("--min-sep-deg", type=float, default=20.0,
                    help="adaptive: each new pose at least this far from every captured/planned pose")
    ap.add_argument("--max-tries", type=int, default=40, help="adaptive: candidates planned per pose before giving up")
    ap.add_argument("--dup-deg", type=float, default=15.0, help="skip poses within this angle of a captured pose")
    ap.add_argument("--dimple-moved", action="store_true",
                    help="accept a start pose > 3 mm from the session's dimple (only for a new session's own file)")
    ap.add_argument("--execute", action="store_true", help="really move (default: dry run, nothing is sent)")
    ap.add_argument("--base-frame", default="base_link")
    ap.add_argument("--tool-frame", default="igus_tool0")
    ap.add_argument("--group", default="igus_rebel_arm")
    ap.add_argument("--move-group-ns", default="", help="namespace prefix of move_group's services/actions")
    ap.add_argument("--servo-node", default="/servo_node", help="Servo node (start_servo/stop_servo Trigger services)")
    ap.add_argument("--no-servo-control", action="store_true",
                    help="do not stop/start Servo (only if NO teleop is running)")
    ap.add_argument("--joint-names", default="joint1,joint2,joint3,joint4,joint5,joint6",
                    help="the group's joints in order (prefixed names for the dual-arm stack)")
    ap.add_argument("--joint-states-topic", default="/joint_states")
    ap.add_argument("--jtc-topic", default="/rebel_arm_trajectory_controller/joint_trajectory",
                    help="JTC command topic, used only to hold the arm if MoveIt's stop does not stop it")
    ap.add_argument("--block-half-mm", type=float, default=62.0, help="half side of the conservative block box")
    ap.add_argument("--block-yaw-deg", type=float, default=None,
                    help="yaw of the printed block's long axis in the base frame (dimple 3 at its +x end); "
                         "unknown = conservative square box")
    ap.add_argument("--no-block", action="store_true", help="do not put the pivot block into the planning scene")
    ap.add_argument("--step-deg", type=float, default=2.0, help="rotation waypoint spacing")
    a = ap.parse_args(argv)
    if not (0 <= a.show <= 8):
        ap.error("--show must be 0 (off) or 1..8")
    if not (10.0 <= a.show_tilt_deg <= 35.0):
        ap.error("--show-tilt-deg must be in 10..35")
    if a.show:
        if not a.session:
            ap.error("--show needs --session (the dimple point comes from the session fit)")
        if a.poses:
            ap.error("--show does not use --poses")
    elif bool(a.session) == bool(a.r_tool0):
        ap.error("exactly one of --session / --r-tool0 is required")
    if not (0.0 < a.max_joint_vel <= HARD_MAX_JOINT_VEL):
        ap.error(f"--max-joint-vel must be in (0, {HARD_MAX_JOINT_VEL}] rad/s")
    if a.hover_mm <= 0 or a.stop_above_mm <= 0 or a.stop_above_mm > a.hover_mm - 2.0:
        ap.error("need 0 < --stop-above-mm <= --hover-mm - 2")
    if a.min_air_mm < 6.0 or a.min_air_mm > a.hover_mm:
        ap.error("need 6 <= --min-air-mm <= --hover-mm")
    if a.stop_above_mm < 6.0:
        ap.error("--stop-above-mm below 6 would put the blade box into the block rim")
    if a.hover_mm > 60.0:
        ap.error("--hover-mm above 60 is not supported")
    return a


# ----------------------------------------------------------------------------- keyboard

class KeyWatch:
    """cbreak stdin while a motion runs; any key = abort."""

    def __init__(self, flush: bool = True):
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        self.saved = None
        self.flush = flush

    def __enter__(self):
        if self.fd is not None:
            self.saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd, termios.TCSAFLUSH if self.flush else termios.TCSANOW)
        return self

    def __exit__(self, *exc):
        if self.fd is not None and self.saved is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
                if self.flush:
                    termios.tcflush(self.fd, termios.TCIFLUSH)
            except termios.error:
                pass

    def pressed(self) -> bool:
        if self.fd is None:
            return False
        r, _, _ = select.select([sys.stdin], [], [], 0)
        if r:
            sys.stdin.read(1)
            return True
        return False


# ----------------------------------------------------------------------------- ROS side

class Ros:
    def __init__(self, a):
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.signals import SignalHandlerOptions
        from rclpy.action import ActionClient
        from rclpy.qos import qos_profile_sensor_data
        import tf2_ros
        from moveit_msgs.action import ExecuteTrajectory
        from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath
        from sensor_msgs.msg import JointState
        from std_srvs.srv import Trigger

        self.rclpy = rclpy
        self.a = a
        rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("pivot_pose_assist")
        self.buf = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.buf, self.node, spin_thread=False)
        ns = a.move_group_ns.rstrip("/")
        self.cart_cli = self.node.create_client(GetCartesianPath, f"{ns}/compute_cartesian_path")
        self.scene_cli = self.node.create_client(ApplyPlanningScene, f"{ns}/apply_planning_scene")
        from moveit_msgs.srv import GetPositionFK, GetPositionIK, GetStateValidity
        self.ik_cli = self.node.create_client(GetPositionIK, f"{ns}/compute_ik")
        self.fk_cli = self.node.create_client(GetPositionFK, f"{ns}/compute_fk")
        self.valid_cli = self.node.create_client(GetStateValidity, f"{ns}/check_state_validity")
        self.last_joint_move_info = ""
        from std_msgs.msg import String
        from trajectory_msgs.msg import JointTrajectory
        self.stop_pub = self.node.create_publisher(String, f"{ns}/trajectory_execution_event", 10)
        self.hold_pub = self.node.create_publisher(JointTrajectory, a.jtc_topic, 10)
        self.exec_cli = ActionClient(self.node, ExecuteTrajectory, f"{ns}/execute_trajectory")
        sn = a.servo_node.rstrip("/")
        self.servo_stop_cli = self.node.create_client(Trigger, f"{sn}/stop_servo")
        self.servo_start_cli = self.node.create_client(Trigger, f"{sn}/start_servo")
        self.Trigger = Trigger
        self.joints = {}
        self.joints_time = 0.0
        self.node.create_subscription(JointState, a.joint_states_topic, self._on_js, qos_profile_sensor_data)
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        self.servo_stopped = False
        self.block_present = False
        self.block_pivot = None
        self.block_ids = set()

    # -- plumbing
    def _on_js(self, msg):
        for n, p in zip(msg.name, msg.position):
            self.joints[n] = p
        self.joints_time = time.monotonic()

    def shutdown(self):
        try:
            self.executor.shutdown(timeout_sec=2.0)
            self.thread.join(timeout=3.0)
            self.node.destroy_node()
            self.rclpy.shutdown()
        except Exception:
            pass

    @staticmethod
    def wait(fut, timeout: float):
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > timeout:
                return False
            time.sleep(0.01)
        return True

    def check_services(self, need_exec: bool, need_servo: bool):
        missing = []
        for cli, name in ((self.cart_cli, "compute_cartesian_path"), (self.scene_cli, "apply_planning_scene"),
                          (self.ik_cli, "compute_ik"), (self.fk_cli, "compute_fk"),
                          (self.valid_cli, "check_state_validity")):
            if not cli.wait_for_service(timeout_sec=5.0):
                missing.append(f"{name} ({cli.srv_name})")
        if need_exec and not self.exec_cli.wait_for_server(timeout_sec=5.0):
            missing.append("execute_trajectory action")
        if need_servo:
            for cli in (self.servo_stop_cli, self.servo_start_cli):
                if not cli.wait_for_service(timeout_sec=5.0):
                    missing.append(f"servo service {cli.srv_name}")
        if missing:
            raise RunStop("not available: " + ", ".join(missing))

    # -- state
    def tool_T(self, max_age_s: float = 0.5) -> np.ndarray:
        """base -> tool frame from TF, refused when older than max_age_s."""
        from rclpy.time import Time
        deadline = time.monotonic() + 3.0
        last_err = "no transform"
        while time.monotonic() < deadline:
            try:
                tr = self.buf.lookup_transform(self.a.base_frame, self.a.tool_frame, Time())
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
                time.sleep(0.05)
                continue
            st = tr.header.stamp
            now = self.node.get_clock().now()
            age = (now - Time(seconds=st.sec, nanoseconds=st.nanosec, clock_type=now.clock_type)).nanoseconds * 1e-9
            if age <= max_age_s:
                t, q = tr.transform.translation, tr.transform.rotation
                return core.make_T([t.x, t.y, t.z], core.quat_to_rot(q.x, q.y, q.z, q.w))
            last_err = f"TF is {age:.2f} s old"
            time.sleep(0.05)
        raise RunStop(f"cannot read a fresh TF {self.a.base_frame} -> {self.a.tool_frame}: {last_err}")

    def joint_values(self, names: List[str]) -> np.ndarray:
        deadline = time.monotonic() + 2.0
        while time.monotonic() - self.joints_time > 0.5:
            if time.monotonic() > deadline:
                raise RunStop("joint_states are not fresh")
            time.sleep(0.02)
        try:
            return np.array([self.joints[n] for n in names])
        except KeyError as e:
            raise RunStop(f"joint {e} missing in joint_states")

    # -- scene
    def set_block(self, on: bool, pivot, force: bool = False):
        """Add (or remove) the pivot block collision objects (skipped when the scene is already in that state)."""
        if self.a.no_block:
            return
        pivot_key = tuple(round(float(v), 4) for v in pivot) if on else None
        if not force and on == self.block_present and pivot_key == self.block_pivot:
            return
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import CollisionObject, PlanningScene
        from moveit_msgs.srv import ApplyPlanningScene
        from shape_msgs.msg import SolidPrimitive
        names = ["pivot_block", "pivot_block_bosses", "pivot_block_flange"]
        objs = []
        if on:
            yaw = None if self.a.block_yaw_deg is None else math.radians(self.a.block_yaw_deg)
            for name, c, y, size in core.block_collision_boxes(pivot, self.a.block_half_mm / 1000.0, yaw_rad=yaw):
                o = CollisionObject()
                o.header.frame_id = self.a.base_frame
                o.id = name
                prim = SolidPrimitive()
                prim.type = SolidPrimitive.BOX
                prim.dimensions = [float(v) for v in size]
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = (float(v) for v in c)
                pose.orientation.z, pose.orientation.w = math.sin(y / 2), math.cos(y / 2)
                o.primitives.append(prim)
                o.primitive_poses.append(pose)
                o.operation = CollisionObject.ADD
                objs.append(o)
            keep = {o.id for o in objs}
        else:
            keep = set()

        def apply(objects) -> bool:
            scene = PlanningScene()
            scene.is_diff = True
            scene.world.collision_objects = objects
            req = ApplyPlanningScene.Request()
            req.scene = scene
            fut = self.scene_cli.call_async(req)
            return self.wait(fut, 5.0) and fut.result().success

        def removal(n):
            o = CollisionObject()
            o.header.frame_id = self.a.base_frame
            o.id = n
            o.operation = CollisionObject.REMOVE
            return o

        if force and not on:
            # startup / exit cleanup: MoveIt refuses (success=false) removing an object that does not
            # exist, so remove each name on its own and ignore "not there"
            for n in names:
                apply([removal(n)])
            self.block_ids = set()
            self.block_present = False
            self.block_pivot = None
            return
        # remove only objects this run added and is not re-adding
        objs.extend(removal(n) for n in sorted(self.block_ids - keep))
        if objs and not apply(objs):
            raise RunStop("apply_planning_scene failed (pivot block)")
        self.block_ids = set(keep)
        self.block_present = on
        self.block_pivot = pivot_key

    # -- planning
    def plan_cartesian(self, waypoints: List[np.ndarray], start_names=None, start_q=None):
        """compute_cartesian_path through 4x4 tool poses.  Returns (names, q Nx6) or raises PoseSkip."""
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import MoveItErrorCodes
        from moveit_msgs.srv import GetCartesianPath
        req = GetCartesianPath.Request()
        req.header.frame_id = self.a.base_frame
        req.group_name = self.a.group
        req.link_name = self.a.tool_frame
        if start_q is not None:
            req.start_state.joint_state.name = list(start_names)
            req.start_state.joint_state.position = [float(v) for v in start_q]
        for T in waypoints:
            p = Pose()
            p.position.x, p.position.y, p.position.z = (float(v) for v in T[:3, 3])
            qx, qy, qz, qw = core.rot_to_quat(T[:3, :3])
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
            req.waypoints.append(p)
        req.max_step = 0.002
        req.jump_threshold = 0.0
        req.prismatic_jump_threshold = 0.0
        req.revolute_jump_threshold = 0.0
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = 1.0
        req.max_acceleration_scaling_factor = 1.0
        fut = self.cart_cli.call_async(req)
        if not self.wait(fut, 20.0):
            raise RunStop("compute_cartesian_path timed out")
        res = fut.result()
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            raise PoseSkip(f"compute_cartesian_path error code {res.error_code.val}")
        if res.fraction < 1.0:
            raise PoseSkip(f"Cartesian path only {res.fraction * 100:.1f} % feasible (collision / IK / limits); "
                           "partial paths are never used")
        jt = res.solution.joint_trajectory
        if len(jt.points) < 2:
            raise PoseSkip("Cartesian path has fewer than 2 points")
        q = np.array([list(p.positions) for p in jt.points])
        problems = core.raw_path_problems(q, MAX_JUMP_RAD, math.pi)
        if problems:
            raise PoseSkip("; ".join(problems))
        return list(jt.joint_names), q

    # -- joint-space rotation (KDL Cartesian paths fail near the wrist singularity / flip branches)
    def _call(self, cli, req, what, timeout=10.0):
        fut = cli.call_async(req)
        if not self.wait(fut, timeout):
            raise RunStop(f"{what} timed out")
        return fut.result()

    def ik(self, names, seed_q, T_goal):
        """IK of the tool frame at T_goal, seeded with seed_q; collision-aware.  Returns q or None."""
        from geometry_msgs.msg import PoseStamped
        from moveit_msgs.srv import GetPositionIK
        req = GetPositionIK.Request()
        ik = req.ik_request
        ik.group_name = self.a.group
        ik.ik_link_name = self.a.tool_frame
        ik.avoid_collisions = True
        ik.timeout.sec = 0
        ik.timeout.nanosec = 200_000_000
        ik.robot_state.joint_state.name = list(names)
        ik.robot_state.joint_state.position = [float(v) for v in seed_q]
        ps = PoseStamped()
        ps.header.frame_id = self.a.base_frame
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(v) for v in T_goal[:3, 3])
        qx, qy, qz, qw = core.rot_to_quat(T_goal[:3, :3])
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = qx, qy, qz, qw
        ik.pose_stamped = ps
        res = self._call(self.ik_cli, req, "compute_ik")
        if res.error_code.val != 1:
            return None
        js = res.solution.joint_state
        m = dict(zip(js.name, js.position))
        return np.array([m[n] for n in names])

    def fk_tool(self, names, q):
        from moveit_msgs.srv import GetPositionFK
        req = GetPositionFK.Request()
        req.header.frame_id = self.a.base_frame
        req.fk_link_names = [self.a.tool_frame]
        req.robot_state.joint_state.name = list(names)
        req.robot_state.joint_state.position = [float(v) for v in q]
        res = self._call(self.fk_cli, req, "compute_fk")
        if res.error_code.val != 1 or not res.pose_stamped:
            raise RunStop("compute_fk failed")
        ps = res.pose_stamped[0].pose
        return core.make_T([ps.position.x, ps.position.y, ps.position.z],
                           core.quat_to_rot(ps.orientation.x, ps.orientation.y, ps.orientation.z, ps.orientation.w))

    def state_valid(self, names, q) -> bool:
        from moveit_msgs.srv import GetStateValidity
        req = GetStateValidity.Request()
        req.group_name = self.a.group
        req.robot_state.joint_state.name = list(names)
        req.robot_state.joint_state.position = [float(v) for v in q]
        return bool(self._call(self.valid_cli, req, "check_state_validity").valid)

    def plan_joint_move(self, names, q_start, T_goal, pivot, r, min_air_m, step_deg=2.0):
        """Joint-space interpolation q_start -> IK(T_goal).  Every sample must be collision free and keep the
        pivot point >= min_air_m above ``pivot`` (the tip never dips towards the block).  Returns q (N x 6)."""
        best = None
        for k in range(4):
            seed = q_start if k == 0 else q_start + np.random.default_rng(k).uniform(-0.3, 0.3, len(q_start))
            q_goal = self.ik(names, seed, T_goal)
            if q_goal is None:
                continue
            d = float(np.abs(q_goal - q_start).max())
            if best is None or d < best[0]:
                best = (d, q_goal)
        if best is None:
            raise PoseSkip("no collision-free IK for the target")
        q_goal = best[1]
        if math.degrees(best[0]) > 150.0:
            raise PoseSkip(f"IK solution needs a {math.degrees(best[0]):.0f} deg joint swing (other arm branch)")
        n = max(2, int(math.ceil(math.degrees(best[0]) / step_deg)) + 1)
        q = np.array([q_start + (q_goal - q_start) * i / (n - 1) for i in range(n)])
        low, wander = 1e9, 0.0
        for qi in q[1:]:
            tip = core.pivot_point(self.fk_tool(names, qi), r)
            low = min(low, float(tip[2] - pivot[2]))
            wander = max(wander, float(np.linalg.norm(tip[:2] - pivot[:2])))
            if not self.state_valid(names, qi):
                raise PoseSkip("joint-space rotation passes through a collision")
        if wander > MAX_WANDER_M:
            raise PoseSkip(f"tip would swing {wander * 1000:.0f} mm sideways during the rotation")
        if low < min_air_m:
            raise PoseSkip(f"tip would dip to {low * 1000:.1f} mm above the dimple during the rotation "
                           f"(min {min_air_m * 1000:.0f} mm; raise --hover-mm)")
        self.last_joint_move_info = f"tip lowest {low * 1000:.0f} mm above the dimple, wanders <= {wander * 1000:.0f} mm sideways"
        return q

    # -- servo
    def servo_call(self, cli, what: str):
        if self.a.no_servo_control:
            return
        fut = cli.call_async(self.Trigger.Request())
        if not self.wait(fut, 20.0):
            raise RunStop(f"{what} timed out")
        res = fut.result()
        if not res.success:
            raise RunStop(f"{what} refused: {res.message}")

    def servo_off(self):
        if self.a.no_servo_control or self.servo_stopped:
            return
        self.servo_call(self.servo_stop_cli, "stop_servo")
        self.servo_stopped = True
        time.sleep(0.5)       # the relay holds once after its silence watchdog (<0.1 s) and then stays quiet

    def servo_on(self):
        if self.a.no_servo_control or not self.servo_stopped:
            return
        self.servo_call(self.servo_start_cli, "start_servo")
        self.servo_stopped = False

    # -- stopping
    def _moving(self, names, window_s=0.25, tol_rad=0.0015) -> bool:
        a = self.joint_values(names)
        time.sleep(window_s)
        b = self.joint_values(names)
        return float(np.abs(b - a).max()) > tol_rad

    def stop_motion(self, handle, names, t0):
        """Stop a running ExecuteTrajectory.  Humble move_group IGNORES the action's cancel request (mock test
        2026-12-08: the arm finished a 7 s rotation after the cancel), so: (1) MoveIt's stop event on
        trajectory_execution_event (the TrajectoryExecutionManager cancels the controller goal), plus the
        action cancel; (2) if joints still move after 0.6 s, a hold point at the current position straight to
        the JTC topic (preempts any goal)."""
        from std_msgs.msg import String
        # the run ends after a stop: a Ctrl+C / hang-up while stopping (e.g. right after the abort key) must not
        # skip the stillness check and the hold below
        for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, signal.SIG_IGN)
        for _ in range(3):
            self.stop_pub.publish(String(data="stop"))
        _say(f"  ABORT: stopping the arm ({time.monotonic() - t0:.1f} s into the motion)")
        try:
            handle.cancel_goal_async()
        except Exception:  # noqa: BLE001
            pass
        t_stop = time.monotonic()
        time.sleep(0.35)
        try:
            still = self._moving(names)
        except RunStop:
            still = True
        if still:
            self.hold_here(names)
            time.sleep(0.3)
            still = self._moving(names)
            _say(f"  stop event was not enough: sent a hold to the controller; "
                 f"{'STILL MOVING - use the e-stop' if still else 'stopped'}")
        else:
            _say(f"  arm stopped (checked {time.monotonic() - t_stop:.1f} s after the stop request)")

    def hold_here(self, names):
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        q = self.joint_values(names)
        msg = JointTrajectory()
        msg.joint_names = list(names)
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in q]
        pt.velocities = [0.0] * len(q)
        pt.time_from_start = Duration(sec=0, nanosec=200_000_000)
        msg.points.append(pt)
        self.hold_pub.publish(msg)

    # -- execution
    def execute(self, names, t, pos, vel, acc, flush_keys=True):
        from builtin_interfaces.msg import Duration
        from moveit_msgs.action import ExecuteTrajectory
        from moveit_msgs.msg import MoveItErrorCodes
        from trajectory_msgs.msg import JointTrajectoryPoint
        goal = ExecuteTrajectory.Goal()
        jt = goal.trajectory.joint_trajectory
        jt.header.frame_id = self.a.base_frame
        jt.joint_names = list(names)
        for i in range(len(t)):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in pos[i]]
            pt.velocities = [float(v) for v in vel[i]]
            pt.accelerations = [float(v) for v in acc[i]]
            sec = int(math.floor(t[i]))
            pt.time_from_start = Duration(sec=sec, nanosec=int(round((t[i] - sec) * 1e9)) % 1_000_000_000)
            jt.points.append(pt)
        handle, cancelled = None, False
        t0 = time.monotonic()
        dur = float(t[-1])
        try:
            gf = self.exec_cli.send_goal_async(goal)
            if not self.wait(gf, 10.0):
                raise RunStop("execute_trajectory: goal not accepted in time")
            handle = gf.result()
            if not handle.accepted:
                raise RunStop("execute_trajectory: goal rejected")
            rf = handle.get_result_async()
            with KeyWatch(flush_keys) as kw:
                while not rf.done():
                    if kw.pressed():
                        cancelled = True
                        break
                    if time.monotonic() - t0 > dur + 15.0:
                        cancelled = True
                        _say("execution did not finish in time: stopping")
                        break
                    time.sleep(0.03)
        except BaseException as e:
            # Ctrl+C or any crash while the goal is out: stop the arm before anything else
            self.stop_motion(handle, names, t0)
            if isinstance(e, RunStop):
                raise RunStop(f"motion stopped ({e})")
            raise RunStop(f"motion stopped (Ctrl+C / error during the motion: {type(e).__name__})")
        if cancelled:
            self.stop_motion(handle, names, t0)
            raise RunStop("motion stopped (abort key / timeout)")
        res = rf.result().result
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RunStop(f"execute_trajectory failed, MoveIt error code {res.error_code.val}")


# ----------------------------------------------------------------------------- planning logic

class Phase:
    def __init__(self, kind, goal_T, names, q, t, pos, vel, acc):
        self.kind, self.goal_T, self.names, self.q = kind, goal_T, names, q
        self.t, self.pos, self.vel, self.acc = t, pos, vel, acc

    @property
    def duration(self):
        return float(self.t[-1])

    @property
    def max_change_deg(self):
        return np.degrees(np.abs(self.q[-1] - self.q[0]))


def phase_waypoints(kind, T_now, R_target, p, a, r):
    """(waypoints, goal tool0 pose) of one phase from the current tool0 pose."""
    hover = p + np.array([0, 0, a.hover_mm / 1000.0])
    R_now = T_now[:3, :3]
    if kind == "LIFT":
        goal = core.make_T(core.tool0_position_for_tip(hover, R_now, r), R_now)
        return core.straight_waypoints(T_now[:3, 3], goal[:3, 3], R_now), goal
    if kind == "ROTATE":
        wps = core.rotation_about_point_waypoints(R_now, R_target, hover, r, a.step_deg)
        return wps, wps[-1]
    if kind == "DESCEND":
        stop = p + np.array([0, 0, a.stop_above_mm / 1000.0])
        goal = core.make_T(core.tool0_position_for_tip(stop, R_target, r), R_target)
        return core.straight_waypoints(T_now[:3, 3], goal[:3, 3], R_target), goal
    raise ValueError(kind)


def plan_phase(ros: Ros, kind, T_now, R_target, p, a, r, start=None) -> Phase:
    """Plan + re-time one phase.  start = (names, q) to chain from, None = the arm's current state."""
    wps, goal = phase_waypoints(kind, T_now, R_target, p, a, r)
    ros.set_block(kind != "LIFT", p)
    if kind == "ROTATE" and a.rotate_mode == "joint":
        if start is None:
            names = [n.strip() for n in a.joint_names.split(",")]
            q0 = ros.joint_values(names)
        else:
            names, q0 = list(start[0]), np.asarray(start[1], float)
        q = ros.plan_joint_move(names, q0, goal, p, r, a.min_air_mm / 1000.0)
        problems = core.raw_path_problems(q, MAX_JUMP_RAD, math.pi)
        if problems:
            raise PoseSkip("; ".join(problems))
    elif kind == "LIFT" and float(np.linalg.norm(goal[:3, 3] - T_now[:3, 3])) < 0.0005:
        # already at the hover height: MoveIt returns a single point for a zero-length line
        names = [n.strip() for n in a.joint_names.split(",")] if start is None else list(start[0])
        q0 = ros.joint_values(names) if start is None else np.asarray(start[1], float)
        q = np.vstack([q0, q0])
    else:
        names, q = ros.plan_cartesian(wps, None if start is None else start[0], None if start is None else start[1])
    if start is None:
        cur = ros.joint_values(names)
        if float(np.abs(cur - q[0]).max()) > 0.02:
            raise PoseSkip("planned path does not start at the current joints (arm moved while planning?)")
    try:
        t, pos, vel, acc = core.retime(q, 0.95 * a.max_joint_vel, 0.95 * MAX_JOINT_ACCEL)
    except ValueError as e:
        raise PoseSkip(str(e))
    ph = Phase(kind, goal, names, q, t, pos, vel, acc)
    ph.info = ros.last_joint_move_info if (kind == "ROTATE" and a.rotate_mode == "joint") else ""
    return ph


def joint1_problem(phases: List[Phase], ref_j1: float) -> Optional[str]:
    dev = max(float(np.abs(ph.q[:, 0] - ref_j1).max()) for ph in phases)
    if math.degrees(dev) > MAX_JOINT1_DEV_DEG:
        return f"joint1 would deviate {math.degrees(dev):.1f} deg from the session's first pose (limit {MAX_JOINT1_DEV_DEG:g})"
    return None


def describe_phase(ph: Phase, ref_j1: float) -> str:
    ch = ph.max_change_deg
    return (f"{ph.kind:7s} duration {ph.duration:5.1f} s, joint change deg "
            + " ".join(f"j{i + 1}={v:5.1f}" for i, v in enumerate(ch))
            + f" | joint1 {math.degrees(ph.q[-1][0] - ref_j1):+.1f} deg vs first pose, "
              f"max joint6 travel {math.degrees(float(np.abs(np.diff(ph.q[:, 5])).sum())):.0f} deg"
            + (f" | {ph.info}" if getattr(ph, "info", "") else ""))


def plan_chain(ros: Ros, item, R_target, T_start, start, p, a, r, ref_j1):
    """LIFT, ROTATE, DESCEND chained from a state.  Returns (phases, T_end, (names, q_end))."""
    kv_clear = blade_clear(R_target, r, a)
    if kv_clear < MIN_BLADE_CLEAR_M:
        raise PoseSkip(f"blade box would be only {kv_clear * 1000:.1f} mm above the block at the stop height "
                       "(raise --stop-above-mm)")
    phases = []
    T_now, st = T_start, start
    for kind in ("LIFT", "ROTATE", "DESCEND"):
        ph = plan_phase(ros, kind, T_now, R_target, p, a, r, st)
        phases.append(ph)
        T_now, st = ph.goal_T, (ph.names, ph.q[-1])
    prob = joint1_problem(phases, ref_j1)
    if prob:
        raise PoseSkip(prob)
    return phases, T_now, st


# ----------------------------------------------------------------------------- the run

def ask(prompt: str) -> str:
    try:
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)    # nothing typed before the prompt counts
        return input(prompt).strip().lower()
    except EOFError:
        return ""


def tip_error_mm(ros: Ros, goal_T, r) -> tuple:
    T = ros.tool_T()
    tip_now = core.pivot_point(T, r)
    tip_goal = core.pivot_point(goal_T, r)
    return float(np.linalg.norm(tip_now - tip_goal)) * 1000.0, core.angle_between_deg(T[:3, :3], goal_T[:3, :3])


def execute_pose(ros: Ros, a, pid, R_t, p, r, ref_j1, per_phase_prompts=True, confirmed=None) -> bool:
    """LIFT, ROTATE, DESCEND, each re-planned from the real state and followed by the end check.

    per_phase_prompts: ask `y` before every phase (normal mode).  False: the caller already got the
    operator's single confirmation (show mode).  Returns False when the operator declined the LIFT
    (pose skipped, nothing moved); raises PoseSkip if the LIFT cannot be planned and RunStop on any failure
    later.  Servo is left stopped (the caller restarts it).

    confirmed: show mode, the phases (list of Phase) the operator saw and confirmed.  A phase whose start
    matches the real joints (<= 0.02 rad) is executed as shown; otherwise it is re-planned.  A re-planning
    failure after the LIFT in show mode is a RunStop (never a silent skip mid-cycle)."""
    ros.set_block(False, p)
    show = not per_phase_prompts
    if show:
        require_at_dimple(ros.tool_T(), p, r, a)
    with (KeyWatch() if show else contextlib.nullcontext()) as guard:
        for idx, kind in enumerate(("LIFT", "ROTATE", "DESCEND")):
            T_now = ros.tool_T()
            c = confirmed[idx] if (confirmed is not None and idx < len(confirmed)) else None
            if c is not None and float(np.abs(ros.joint_values(c.names) - c.q[0]).max()) <= 0.02:
                ros.set_block(kind != "LIFT", p)
                ph = c
            else:
                try:
                    ph = plan_phase(ros, kind, T_now, R_t, p, a, r, None)
                except PoseSkip as e:
                    if show and idx > 0:
                        raise RunStop(f"{kind} could not be planned after the LIFT (arm is at the hover point): {e}")
                    raise
            prob = joint1_problem([ph], ref_j1)
            if prob:
                raise PoseSkip(prob) if idx == 0 else RunStop(prob + " (arm is mid-cycle)")
            print("  " + describe_phase(ph, ref_j1))
            if per_phase_prompts:
                ans = ask(f"[{pid}] {kind}: {_what(kind, a)}. Servo is stopped during the motion; press any key to abort it.\n"
                          f"      move? type y + Enter ({'anything else skips this pose' if idx == 0 else 'anything else stops the run'}): ")
                if ans != "y":
                    if idx == 0:
                        return False
                    raise RunStop("operator declined mid-cycle")
            ros.servo_off()
            if show and guard.pressed():
                raise RunStop(f"abort key pressed before the {kind}: it was not started")
            ros.execute(ph.names, ph.t, ph.pos, ph.vel, ph.acc, flush_keys=not show)
            time.sleep(0.4)
            e_mm, e_deg = tip_error_mm(ros, ph.goal_T, r)
            print(f"  done; tip {e_mm:.1f} mm, orientation {e_deg:.2f} deg from the goal")
            if e_mm > END_TOL_MM or e_deg > END_TOL_DEG:
                raise RunStop(f"arm is not at the goal after {kind} (tip {e_mm:.1f} mm, {e_deg:.2f} deg)")
    return True


def _miss_text(R_t, r_show, r_best) -> str:
    h, v = core.show_prediction(R_t, r_show, r_best)
    return (f"if the session fit (+ --ref-tip-offset-mm) is right, the real tip stops {h:.1f} mm sideways and "
            f"{abs(v):.1f} mm {'higher' if v >= 0 else 'lower'} than the commanded point")


def _pick_show_pose(ros: Ros, a, cands, k, n, shown_R, T_now, start, p, r_show, ref_j1, direction):
    """First plannable candidate for show pose k: ((label, R, dist, phases, T_end, st_end), None) or (None, why)."""
    ordered = core.order_show_candidates(cands, k, n, shown_R, a.min_sep_deg, ref_R=T_now[:3, :3],
                                         direction=direction)
    tries, reasons = 0, {}
    for dist, label, R_c in ordered:
        if tries >= a.max_tries:
            break
        tries += 1
        try:
            return (label, R_c, dist) + tuple(plan_chain(ros, None, R_c, T_now, start, p, a, r_show, ref_j1)), None
        except PoseSkip as e:
            key = re.sub(r"(?<![A-Za-z\d])-?\d+(\.\d+)?", "N", str(e).split(" (")[0])[:60]
            reasons[key] = reasons.get(key, 0) + 1
    return None, (f"no plannable candidate in {tries} tries ({len(ordered)} far enough from the shown poses); "
                  + "; ".join(f"{c}x {w}" for w, c in reasons.items()))


def _dry_show_sequence(ros: Ros, a, cands, n, T0, p, r_show, ref_j1, direction):
    """Plan all n show poses chained from the arm's current state (nothing moves).  [(chosen or None, why)]."""
    T_now, start, shown_R, out = T0, None, [], []
    for k in range(n):
        chosen, why = _pick_show_pose(ros, a, cands, k, n, shown_R, T_now, start, p, r_show, ref_j1, direction)
        out.append((chosen, why))
        if chosen is not None:
            shown_R.append(chosen[1])
            T_now, start = chosen[4], chosen[5]
    return out


def _azimuth_list(n, direction):
    return "/".join(f"{core.show_wanted_azimuth(k, n, direction):.0f}" for k in range(n))


def run_show(ros: Ros, a, T0, p, r_show, r_best, ref_j1, summary):
    """Show mode: N orientations above the session's dimple p, commanded with r_show.  No capture, no files."""
    dh, dz = require_at_dimple(T0, p, r_show, a)
    print(f"show mode: current tip (r_show) is {dh:.1f} mm sideways and {dz:+.1f} mm vertically from the session's dimple point")
    a.r_ref = r_best
    R_kv = core.knife_vertical_rotation(T0[:3, :3])
    cands = [c for c in core.candidate_rotations(R_kv, tilts_deg=(a.show_tilt_deg,))
             if blade_clear(c[1], r_show, a) >= MIN_BLADE_CLEAR_M]
    if not cands:
        raise RunStop(f"no {a.show_tilt_deg:g} deg orientation keeps the blade box 1.5 mm above the block at "
                      f"--stop-above-mm {a.stop_above_mm:g}: raise it (nothing moved)")
    n = a.show
    # ---- which way round: plan the whole sequence from here (nothing moves) and keep the order that plans most
    dirs = (a.show_dir,) if a.show_dir else (1, -1)
    plans = {}
    print("planning the show sequence from the current state (nothing moves; can take a minute) ...", flush=True)
    for d in dirs:
        plans[d] = _dry_show_sequence(ros, a, cands, n, T0, p, r_show, ref_j1, d)
        cnt = sum(c is not None for c, _w in plans[d])
        print(f"show order {_azimuth_list(n, d)} deg: {cnt}/{n} poses plannable from here")
        if cnt == n:
            break
    direction = max(plans, key=lambda d: (sum(c is not None for c, _w in plans[d]), d == dirs[0]))
    print(f"using show order {_azimuth_list(n, direction)} deg")
    shown_R: List[np.ndarray] = []
    dry_T, dry_start = T0, None
    last_R = T0[:3, :3]
    moved = False
    for k in range(n):
        pid = f"show{k + 1}"
        if a.execute:
            # re-planned from the real state (the dry pass chained from predicted states)
            chosen, why = _pick_show_pose(ros, a, cands, k, n, shown_R, ros.tool_T(), None, p, r_show, ref_j1,
                                          direction)
        else:
            chosen, why = plans[direction][k]
        if chosen is None:
            print(f"\n=== show pose {k + 1}/{n}: NONE FOUND: {why}")
            summary.append((pid, "skipped", why))
            continue
        label, R_t, dist, phases, T_end, st_end = chosen
        print(f"\n=== show pose {k + 1}/{n}: {label} (tilt azimuth {dist:.0f} deg from the wanted "
              f"{core.show_wanted_azimuth(k, n, direction):.0f}) ===")
        for ph in phases:
            print("  " + describe_phase(ph, ref_j1))
        total = sum(ph.duration for ph in phases)
        miss = _miss_text(R_t, r_show, r_best)
        print(f"  PREDICTION: {miss}")
        if not a.execute:
            summary.append((pid, "planned (dry run)", f"{label}; total {total:.0f} s; {miss}"))
            dry_T, dry_start = T_end, st_end
            shown_R.append(R_t)
            last_R = R_t
            continue
        shown_R.append(R_t)
        ans = ask(f"show pose {k + 1}/{n}: lift, rotate, descend to {a.stop_above_mm:g} mm above the dimple, about "
                  f"{total:.0f} s. move? type y + Enter (anything else skips it): ")
        if ans != "y":
            summary.append((pid, "skipped", "operator declined"))
            continue
        try:
            ok = execute_pose(ros, a, pid, R_t, p, r_show, ref_j1, per_phase_prompts=False, confirmed=phases)
        except PoseSkip as e:
            print(f"  SKIPPED: {e}")
            summary.append((pid, "skipped", str(e)))
            ros.servo_on()
            continue
        moved = True
        last_R = R_t
        ros.servo_on()
        print(f"\nLOOK: the blade tip should be straight above the dimple, {a.stop_above_mm:g} mm up. "
              f"Predicted miss for this pose: {miss}.")
        ans = ask("  Enter = next pose, s + Enter = stop: ")
        summary.append((pid, "shown", label))
        if ans == "s":
            break
    if not shown_R:
        raise RunStop("no show pose could be planned")
    # ---- end in the air
    if a.execute and not moved:
        return
    try:
        T_now, start = (ros.tool_T(), None) if a.execute else (dry_T, dry_start)
        if a.execute:
            require_at_dimple(T_now, p, r_show, a)
        ph = plan_phase(ros, "LIFT", T_now, last_R, p, a, r_show, start)
        print("\nfinal LIFT to hover above the dimple:")
        print("  " + describe_phase(ph, ref_j1))
        if not a.execute:
            return
        ans = ask(f"lift to {a.hover_mm:g} mm above the dimple so the arm ends in the air? y + Enter = move, "
                  "anything else leaves it here: ")
        if ans != "y":
            print("  left where it is")
            return
        with KeyWatch() as guard:
            ros.servo_off()
            if guard.pressed():
                raise RunStop("abort key pressed before the final LIFT: it was not started")
            ros.execute(ph.names, ph.t, ph.pos, ph.vel, ph.acc, flush_keys=False)
        time.sleep(0.4)
        e_mm, e_deg = tip_error_mm(ros, ph.goal_T, r_show)
        print(f"  done; tip {e_mm:.1f} mm, orientation {e_deg:.2f} deg from the goal")
        if e_mm > END_TOL_MM or e_deg > END_TOL_DEG:
            raise RunStop(f"arm is not at the goal after the final LIFT (tip {e_mm:.1f} mm, {e_deg:.2f} deg)")
        ros.servo_on()
    except PoseSkip as e:
        print(f"  final LIFT could not be planned: {e} (arm stays where it is)")


def main(argv=None):
    a = parse_args(argv)
    tp = core.load_tcp_pivot()
    # ---- r, session
    samples, session_c = [], None
    r_best = None
    if a.show:
        samples = core.load_session_samples(a.session)
        drop = core.parse_drop(a.drop)
        r_best, session_c, res, kept = core.solve_session(samples, drop)
        print(f"session {a.session}: {len(samples)} poses, dropped {drop or 'none'}, solver verdict {res.verdict}")
        r = core.parse_r_mm(a.r_tool0) if a.r_tool0 else r_best
        # the fit finds the point the knife pivots about (blade on the dimple rim); the real tip is that point
        # moved along the knife by --ref-tip-offset-mm.  The prediction compares the commanded TCP with that.
        r_best = r_best + (a.ref_tip_offset_mm / 1000.0) * np.asarray(core.KNIFE_AXIS_TOOL0, float)
        print(f"SHOW mode: r_show = {np.round(r * 1000, 2).tolist()} mm (commanded), "
              f"reference tip = {np.round(r_best * 1000, 2).tolist()} mm (session fit + {a.ref_tip_offset_mm:g} mm along the "
              f"knife, used only for the prediction); dimple point c = "
              f"{np.round(session_c, 4).tolist()} m")
    elif a.session:
        samples = core.load_session_samples(a.session)
        drop = core.parse_drop(a.drop)
        r, session_c, res, kept = core.solve_session(samples, drop)
        print(f"session {a.session}: {len(samples)} poses, dropped {drop or 'none'}, solver verdict {res.verdict}")
    else:
        drop = []
        r = core.parse_r_mm(a.r_tool0)
    print(f"r_tool0 = {np.round(r * 1000, 2).tolist()} mm; knife axis in tool0 {np.round(core.KNIFE_AXIS_TOOL0, 3).tolist()}")
    existing_R = [s.T_base_tool0[:3, :3] for i, s in enumerate(samples, 1) if i not in set(drop)]

    if a.execute and not sys.stdin.isatty():
        print("--execute needs an interactive terminal (prompts and the abort key)")
        return 2

    stop_signals = (signal.SIGINT, signal.SIGHUP, signal.SIGTERM)

    def _ignore_stop_signals():
        # a second Ctrl+C / hang-up must not cut the stop or the cleanup short (Servo restart, block removal)
        for sig in stop_signals:
            signal.signal(sig, signal.SIG_IGN)

    def _interrupt(signum, _frame):
        _ignore_stop_signals()
        raise KeyboardInterrupt

    for sig in stop_signals:
        signal.signal(sig, _interrupt)
    ros = Ros(a)
    summary = []
    rc = 0
    try:
        ros.check_services(need_exec=a.execute, need_servo=a.execute and not a.no_servo_control)
        ros.set_block(False, np.zeros(3), force=True)      # remove a block left by a crashed run (also tests the service)

        # ---- startup state
        T0 = ros.tool_T()
        if a.show:
            p = np.asarray(session_c, float)
            names0 = [n.strip() for n in a.joint_names.split(",")]
            j0 = ros.joint_values(names0)
            ref_j1 = float(samples[0].joints.get(names0[0], j0[0]))
            print(f"joint1 reference {math.degrees(ref_j1):.1f} deg (limit +/-{MAX_JOINT1_DEV_DEG:g} deg)")
            dev = math.degrees(abs(float(j0[0]) - ref_j1))
            if dev > MAX_JOINT1_DEV_DEG:
                raise RunStop(f"joint1 is {dev:.1f} deg from the session's first pose (limit {MAX_JOINT1_DEV_DEG:g}): "
                              "no pose can be planned from here; seat the tip in the dimple with a posture nearer "
                              "the first pose (nothing moved)")
            run_show(ros, a, T0, p, r, r_best, ref_j1, summary)
            raise _ShowDone()
        p = core.pivot_point(T0, r)
        if session_c is not None:
            d = float(np.linalg.norm(p - session_c)) * 1000.0
            msg = f"current pivot point {np.round(p, 4).tolist()} m, session c differs by {d:.1f} mm"
            if d > DRIFT_WARN_MM and not a.dimple_moved:
                raise RunStop(msg + ": seat the tip in the dimple first (nothing moved). If the block really was "
                              "moved, start a new session instead (the pivot solve needs one fixed dimple)")
            print(msg)
        else:
            print(f"current pivot point {np.round(p, 4).tolist()} m")
        names0 = [n.strip() for n in a.joint_names.split(",")]
        j0 = ros.joint_values(names0)
        ref_j1 = float(samples[0].joints.get(names0[0], j0[0])) if samples else float(j0[0])
        print(f"joint1 reference {math.degrees(ref_j1):.1f} deg (limit +/-{MAX_JOINT1_DEV_DEG:g} deg)")

        # ---- targets
        R_kv = core.knife_vertical_rotation(T0[:3, :3])
        ka = core.knife_axis_world(R_kv)
        print(f"knife-vertical reference: knife axis {np.round(ka, 4).tolist()} (current tilt "
              f"{math.degrees(math.acos(max(-1, min(1, -core.knife_axis_world(T0[:3, :3])[2])))):.1f} deg from vertical)")
        auto = not a.poses
        if auto:
            kept_roles = [s.role for i, s in enumerate(samples, 1) if i not in set(drop)]
            need_fit = a.need_fit if a.need_fit is not None else max(0, 8 - kept_roles.count("fit"))
            need_val = a.need_validate if a.need_validate is not None else max(0, 4 - kept_roles.count("validate"))
            roles = ["fit"] * need_fit + ["validate"] * need_val
            cands = core.candidate_rotations(R_kv)
            print(f"adaptive poses: {need_fit} fit + {need_val} validate, each >= {a.min_sep_deg:g} deg from every "
                  f"captured/planned pose, chosen from {len(cands)} reachable-checked candidates")
            todo = [None] * len(roles)
        else:
            targets = {it["id"]: core.plan_target_rotation(R_kv, it) for it in tp.POSE_PLAN}
            ids = [s for s in a.poses.replace(" ", "").split(",") if s]
            todo, skipped = core.select_poses(tp.POSE_PLAN, ids, targets, existing_R, a.dup_deg)
            for pid, why in skipped:
                summary.append((pid, "skipped", why))
                print(f"skip {pid}: {why}")
            print(f"poses to do: {[it['id'] for it in todo]}")

        # ---- chain state for the dry run
        dry_T, dry_start = T0, None
        for k in range(len(todo)):
            if a.execute:
                T_now, start = ros.tool_T(), None
            else:
                T_now, start = dry_T, dry_start
            # ---- choose the pose
            if auto:
                role = roles[k]
                ranked = core.rank_candidates(cands, existing_R, a.min_sep_deg)
                # nearest-first: candidates far from the arm's current orientation are mostly unreachable
                # (other IK branch / joint limits); each is still >= min_sep from every captured pose
                ranked.sort(key=lambda x: core.angle_between_deg(x[2], T_now[:3, :3]))
                item = R_t = phases = None
                tries = 0
                reasons = {}
                for d, label, R_c in ranked:
                    if tries >= a.max_tries:
                        break
                    tries += 1
                    try:
                        phases, T_end, st_end = plan_chain(ros, None, R_c, T_now, start, p, a, r, ref_j1)
                    except PoseSkip as e:
                        key = re.sub(r"(?<![A-Za-z\d])-?\d+(\.\d+)?", "N", str(e).split(" (")[0])[:60]
                        reasons[key] = reasons.get(key, 0) + 1
                        continue
                    item = {"id": f"auto{k + 1}", "label": f"{label} ({d:.0f} deg from the nearest pose)",
                            "role": role}
                    R_t = R_c
                    break
                if item is None:
                    why = (f"no reachable candidate >= {a.min_sep_deg:g} deg from the others in {tries} tries "
                           f"({len(ranked)} far enough); " + "; ".join(f"{n}x {w}" for w, n in reasons.items()))
                    print(f"\n=== pose {k + 1}/{len(todo)} ({role}): NONE FOUND: {why}")
                    summary.append((f"auto{k + 1}", "skipped", why))
                    break
            else:
                item = todo[k]
                R_t = targets[item["id"]]
                phases = None
            pid = item["id"]
            print(f"\n=== pose {k + 1}/{len(todo)}: {pid} ({item['label']}), role {item['role']} ===")
            try:
                if phases is None:
                    phases, T_end, st_end = plan_chain(ros, item, R_t, T_now, start, p, a, r, ref_j1)
                for ph in phases:
                    print("  " + describe_phase(ph, ref_j1))
                lowest = core.blade_box_lowest_below_pivot(R_t, r) * 1000
                print(f"  blade box lowest corner {lowest:.1f} mm below the tip point; clearance to the block at the stop "
                      f"{core.blade_clearance_above_block(R_t, r, a.stop_above_mm / 1000.0) * 1000:.1f} mm")
                if not a.execute:
                    summary.append((pid, f"planned {item['role']} (dry run)",
                                    f"{item['label']}; total {sum(ph.duration for ph in phases):.0f} s"))
                    dry_T, dry_start = T_end, st_end
                    existing_R.append(R_t)
                    continue
                # ---- execute: phase by phase, each re-planned from the real state
                done_all = execute_pose(ros, a, pid, R_t, p, r, ref_j1, per_phase_prompts=True)
                if not done_all:
                    summary.append((pid, "skipped", "operator declined"))
                    ros.servo_on()
                    if auto:
                        existing_R.append(R_t)     # don't offer the same pose again
                    continue
                ros.servo_on()
                print(f"\nLower the last few mm with the keyboard (z down), seat the tip, then in the UI set role "
                      f"'{item['role'].upper()}' and click Capture. Then press Enter here.")
                ans = ask("  Enter when captured (or type s + Enter to stop the run): ")
                T_new = ros.tool_T()
                p_new = core.pivot_point(T_new, r)
                moved = float(np.linalg.norm(p_new - p)) * 1000.0
                if moved > DRIFT_WARN_MM:
                    print(f"  WARNING: the tip point is {moved:.1f} mm from the dimple position (not seated, or the "
                          "block moved?): keeping the previous dimple position; check the capture in the UI")
                    existing_R.append(R_t)
                else:
                    print(f"  seated; tip point {moved:.1f} mm from the previous dimple position")
                    p = p_new
                    existing_R.append(T_new[:3, :3])
                summary.append((pid, f"done ({item['role']})", item["label"]))
                if ans == "s":
                    break
            except PoseSkip as e:
                print(f"  SKIPPED: {e}")
                summary.append((pid, "skipped", str(e)))
                if auto:
                    existing_R.append(R_t)
    except _ShowDone:
        pass
    except RunStop as e:
        print(f"\nSTOP: {e}")
        summary.append(("-", "run stopped", str(e)))
        rc = 1
    except KeyboardInterrupt:
        print("\nInterrupted.")
        rc = 1
    finally:
        _ignore_stop_signals()
        try:
            ros.servo_on()
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: could not restart Servo ({e}). Run: ros2 run igus_rebel_moveit_config start_servo.py")
        try:
            ros.set_block(False, np.zeros(3), force=True)
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: pivot block not removed from the planning scene ({e})")
        ros.shutdown()
    print("\nSummary:")
    for pid, state, why in summary:
        print(f"  {pid:14s} {state:18s} {why}")
    return rc


def _what(kind, a):
    return {"LIFT": f"straight up {a.hover_mm:g} mm, orientation unchanged",
            "ROTATE": (f"rotate in the air ({a.hover_mm:g} mm above the dimple; joint-space move, tip stays >= "
                       f"{a.min_air_mm:g} mm above it)" if a.rotate_mode == "joint"
                       else f"rotate in the air about the hover point ({a.hover_mm:g} mm above the dimple)"),
            "DESCEND": f"straight down to {a.stop_above_mm:g} mm above the dimple"}[kind]


if __name__ == "__main__":
    sys.exit(main())
