#!/usr/bin/env python3
"""Supervised one-joint reversal A/B on the REAL arm: positions-only (pwl) vs smooth Hermite goals.

Builds a DiT-like 8-knot triangle on ONE joint from the CURRENT measured pose (out +amp over knots 1..4, back to the start over
knots 5..8) and sends it to the JTC as a FollowJointTrajectory goal, either exactly as the old DiT client did (--mode pwl: positions
only, knot i at (i+1)*step_dt) or smoothed (--mode smooth: tools/groot_inference/traj_smooth.smooth_segment, live pose as row 0).
Records controller_state + /joint_states (CSV) and appends a summary row (overshoot at the turning point / past the final point,
max tracking error, settle time) to scan_results/overshoot_ab_20261204/results.csv.

Every motion needs a typed "yes". Operator at the E-stop only. The tool never switches controllers. Ctrl-C during a run cancels the
goal and sends a hold (single point at the measured pose, zero velocity).

    source /opt/ros/humble/setup.bash; source ~/igus_rebel_ros2/install/setup.bash
    export ROS_DOMAIN_ID=15 ROS_LOCALHOST_ONLY=0
    cd ~/igus_rebel_ros2
    python3 tools/overshoot_ab_test.py --joint 3 --mode pwl --dry-run                    # plan only (reads /joint_states)
    python3 tools/overshoot_ab_test.py --joint 3 --sequence                              # pwl, smooth 0.4, smooth 0.8
    python3 tools/overshoot_ab_test.py --joint 3 --mode smooth --max-joint-acc 0.4 --amp-deg 5 --sign -1

Refused otherwise: amp > 8 deg; planned peak velocity > 0.25 rad/s; --max-joint-acc > 1.0; any other joint moving; a joint
velocity > 0.01 rad/s or /joint_states older than 0.5 s; no follow_joint_trajectory action server; (sequence) arm not within
0.5 deg of the start pose and still before each run.
"""

import argparse
import csv
import datetime
import json
import math
import os
import signal
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "groot_inference"))
import traj_smooth as TS  # noqa: E402

try:  # the pure functions must stay importable (and testable) without ROS
    import rclpy
    from rclpy.node import Node
except ImportError:  # pragma: no cover
    rclpy = None
    Node = object

N_JOINTS = 6
MAX_AMP_DEG = 8.0
MAX_PEAK_VEL = 0.25        # rad/s, planned
MAX_ACC_LIMIT = 1.0        # rad/s^2, --max-joint-acc
MAX_START_VEL = 0.01       # rad/s
MAX_STATE_AGE_S = 0.5
RETURN_TOL_DEG = 0.5
SETTLE_TOL_DEG = 0.1
POST_ROLL_S = 1.5
N_KNOTS = 8
DEFAULT_CONTROLLER = "rebel_arm_trajectory_controller"
# URDF joint limits (src/igus_rebel_description/urdf/igus_rebel2.urdf <limit lower/upper>), rad. The JTC does not check them, and a
# positions-only run can overshoot ~3 deg past the turning point, so every planned position must stay LIMIT_MARGIN_DEG inside them.
JOINT_LIMITS = [(-3.106686, 3.106686), (-1.378810, 2.426008), (-1.378810, 2.426008),
                (-3.106686, 3.106686), (-1.640609, 1.640609), (-3.106686, 3.106686)]
LIMIT_MARGIN_DEG = 5.0
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scan_results", "overshoot_ab_20261204")
RESULT_COLUMNS = ["time", "label", "mode", "amax", "joint", "amp_deg", "duration_s", "overshoot_turn_deg",
                  "overshoot_final_deg", "max_track_err_deg", "settle_s", "result", "csv"]


# ----------------------------------------------------------------------------------------------
# Pure functions (unit-tested in tools/test_overshoot_ab_test.py)
# ----------------------------------------------------------------------------------------------
def triangle_knots(q_start, joint, amp_rad, sign=1):
    """(8, 6) knots: offset sign*amp*k/4 for k = 1..4 (turning point = knot 4), then back to the start at knot 8; only `joint` moves."""
    q_start = np.asarray(q_start, float)
    knots = np.tile(q_start, (N_KNOTS, 1))
    for k in range(1, N_KNOTS + 1):
        frac = k / 4.0 if k <= 4 else (N_KNOTS - k) / 4.0
        knots[k - 1, joint] += sign * amp_rad * frac
    return knots


def knot_step_dt(q_start, knots, step_dt, max_joint_vel):
    """Same rule as the DiT client: max(step_dt, largest jump between consecutive points / max_joint_vel)."""
    path = np.vstack([np.asarray(q_start, float), knots])
    jump = float(np.abs(np.diff(path, axis=0)).max())
    return max(step_dt, jump / max_joint_vel)


def pwl_peak_vel_acc(q_start, knots, times):
    """Peak |velocity| and |acceleration| of the positions-only (linear interpolation) goal, row 0 = q_start at t = 0.
    Acceleration at a velocity jump is taken over one 10 ms controller cycle (an upper estimate of what the arm is asked)."""
    tt = np.r_[0.0, np.asarray(times, float)]
    pos = np.vstack([np.asarray(q_start, float), knots])
    vel = np.diff(pos, axis=0) / np.diff(tt)[:, None]
    peak_v = float(np.abs(vel).max())
    dv = np.abs(np.diff(vel, axis=0))
    peak_a = float(dv.max() / 0.01) if len(dv) else 0.0
    return peak_v, peak_a


def build_plan(q_start, joint, amp_deg, sign, mode, step_dt=0.0875, max_joint_vel=0.2, max_joint_acc=0.4):
    """-> dict(mode, tt (K+1,), pos (K+1,6), vel (K+1,6) or None, send_pos (K,6), send_times (K,), peak_vel, peak_acc,
    turn_index, turn_time, duration). pwl sends only knots (times (i+1)*step_dt); smooth sends rows 1.. of the smoothed plan."""
    q_start = np.asarray(q_start, float)
    knots = triangle_knots(q_start, joint, math.radians(amp_deg), sign)
    dt = knot_step_dt(q_start, knots, step_dt, max_joint_vel)
    times = dt * np.arange(1, N_KNOTS + 1)
    if mode == "pwl":
        tt = np.r_[0.0, times]
        pos = np.vstack([q_start, knots])
        pv, pa = pwl_peak_vel_acc(q_start, knots, times)
        vel = None
        send_pos, send_times, send_vel = knots, times, None
    elif mode == "smooth":
        tt, pos, vel, info = TS.smooth_segment(q_start, knots, times, max_joint_vel, max_joint_acc)
        pv, pa = info["peak_vel"], info["peak_acc"]
        send_pos, send_times, send_vel = pos[1:], tt[1:], vel[1:]   # row 0 (live pose, t=0) is not sent: the JTC prepends its state
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return {"mode": mode, "step_dt": dt, "tt": tt, "pos": pos, "vel": vel, "send_pos": send_pos, "send_times": send_times, "send_vel": send_vel,
            "peak_vel": pv, "peak_acc": pa, "turn_index": 4, "turn_time": float(tt[4]), "duration": float(tt[-1])}


def plan_refusals(plan, q_start, joint, amp_deg, max_joint_acc):
    """Hard limits. Returns a list of refusal reasons (empty = ok)."""
    errors = []
    if not 0 <= joint < N_JOINTS:
        errors.append("--joint must be 1..6")
    if not math.isfinite(amp_deg) or not 0.0 < amp_deg <= MAX_AMP_DEG:
        errors.append(f"--amp-deg {amp_deg} must be in (0, {MAX_AMP_DEG:g}]")
    if not math.isfinite(max_joint_acc) or not 0.0 < max_joint_acc <= MAX_ACC_LIMIT:
        errors.append(f"--max-joint-acc {max_joint_acc} must be in (0, {MAX_ACC_LIMIT:g}]")
    if plan is None:
        return errors
    if not plan["peak_vel"] <= MAX_PEAK_VEL:
        errors.append(f"planned peak velocity {plan['peak_vel']:.3f} rad/s > {MAX_PEAK_VEL}")
    others = [j for j in range(N_JOINTS) if j != joint]
    moved = np.abs(np.asarray(plan["send_pos"])[:, others] - np.asarray(q_start)[others]).max() if others else 0.0
    if moved > 1e-9:
        errors.append("the plan moves a joint other than the chosen one")
    if not np.isfinite(plan["send_pos"]).all():
        errors.append("non-finite value in the plan")
    elif 0 <= joint < N_JOINTS:
        lo, hi = JOINT_LIMITS[joint]
        margin = math.radians(LIMIT_MARGIN_DEG)
        col = np.r_[np.asarray(plan["send_pos"])[:, joint], np.asarray(q_start)[joint]]
        if col.min() - margin < lo or col.max() + margin > hi:
            errors.append(f"joint{joint + 1} plan spans {math.degrees(col.min()):.1f}..{math.degrees(col.max()):.1f} deg; it must stay "
                          f"{LIMIT_MARGIN_DEG:g} deg inside the limits {math.degrees(lo):.1f}..{math.degrees(hi):.1f} deg "
                          f"(try --sign {-1 if col.max() + margin > hi else 1} or another pose)")
    return errors


def state_refusals(positions, velocities, age_s):
    """Start-state checks: fresh, finite and still. velocities may be None (then the caller must estimate them)."""
    errors = []
    if age_s is None or age_s > MAX_STATE_AGE_S:
        errors.append(f"/joint_states is {age_s} s old (max {MAX_STATE_AGE_S})")
    if not np.isfinite(np.asarray(positions, float)).all():
        errors.append("non-finite joint positions")
    if velocities is None or not np.isfinite(np.asarray(velocities, float)).all():
        errors.append("no (finite) joint velocity available")
    elif np.abs(np.asarray(velocities, float)).max() > MAX_START_VEL:
        errors.append(f"arm is moving: max |velocity| {np.abs(velocities).max():.4f} rad/s > {MAX_START_VEL}")
    return errors


def return_pose_refusals(current, start, tol_deg=RETURN_TOL_DEG):
    errors = []
    for i, (c, s) in enumerate(zip(current, start)):
        if abs(math.degrees(c - s)) > tol_deg:
            errors.append(f"joint{i + 1} is {math.degrees(c - s):+.2f} deg from the start pose (max {tol_deg})")
    return errors


def analyze_run(t, q, start, sign, amp_rad, t_end, ref=None, settle_tol_deg=SETTLE_TOL_DEG):
    """t (N,) s since the goal was sent; q (N,) measured position of the moved joint [rad]; ref (N,) reference at the same samples or
    None; start = start position, t_end = planned end time of the trajectory.
    -> dict(overshoot_turn_deg: peak beyond the turning point (start + sign*amp), overshoot_final_deg: peak beyond the start AFTER the
    turning peak, max_track_err_deg, settle_s: time after t_end until |q - start| stays <= tol (None = not settled)."""
    t, q = np.asarray(t, float), np.asarray(q, float)
    m = sign * (q - start)                       # progress in the outward direction
    k = int(np.argmax(m))
    os_turn = max(0.0, float(m[k]) - amp_rad)
    os_final = max(0.0, -float(m[k:].min()))
    track = float("nan") if ref is None else float(np.abs(np.asarray(ref, float) - q).max())
    tol = math.radians(settle_tol_deg)
    bad = np.flatnonzero(np.abs(q - start) > tol)
    if len(bad) == 0:
        settle = 0.0
    elif bad[-1] == len(q) - 1:
        settle = None
    else:
        settle = max(0.0, float(t[bad[-1] + 1]) - t_end)
    return {"overshoot_turn_deg": math.degrees(os_turn), "overshoot_final_deg": math.degrees(os_final),
            "max_track_err_deg": math.degrees(track) if ref is not None else float("nan"), "settle_s": settle}


def extract_controller_state(msg, joint_name):
    """-> (ref_pos, ref_vel, fb_pos, fb_vel, err_pos, err_vel) of one joint from a JointTrajectoryControllerState.
    Humble: desired / actual / error; Jazzy: reference / feedback / error."""
    i = list(msg.joint_names).index(joint_name)
    ref = getattr(msg, "reference", None) or getattr(msg, "desired")
    fb = getattr(msg, "feedback", None) or getattr(msg, "actual")
    err = msg.error

    def pick(point, field):
        values = getattr(point, field, [])
        return float(values[i]) if len(values) > i else float("nan")
    return (pick(ref, "positions"), pick(ref, "velocities"), pick(fb, "positions"), pick(fb, "velocities"),
            pick(err, "positions"), pick(err, "velocities"))


def format_plan(plan, q_start, joint, label):
    lines = [f"{label}: mode {plan['mode']}, joint{joint + 1}, step_dt {plan['step_dt']:.4f} s, duration {plan['duration']:.2f} s, "
             f"peak vel {plan['peak_vel']:.3f} rad/s, peak acc {plan['peak_acc']:.3f} rad/s^2, turning point at t = {plan['turn_time']:.2f} s",
             "  start pose [deg]: " + " ".join(f"{math.degrees(v):8.3f}" for v in q_start),
             "  knots (t [s], joint position [deg], velocity [rad/s]):"]
    for i, (t, p) in enumerate(zip(plan["tt"], plan["pos"][:, joint])):
        v = "-" if plan["vel"] is None else f"{plan['vel'][i, joint]:+.4f}"
        lines.append(f"    {i}: t={t:7.3f}  {math.degrees(p):9.3f}  {v}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# ROS side
# ----------------------------------------------------------------------------------------------
class AbNode(Node):
    def __init__(self, controller, joints):
        super().__init__("overshoot_ab_test")
        from control_msgs.action import FollowJointTrajectory
        from control_msgs.msg import JointTrajectoryControllerState
        from rclpy.action import ActionClient
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        self._FJT = FollowJointTrajectory
        self.joints, self.controller = joints, controller
        self.action_name = f"/{controller}/follow_joint_trajectory"
        self.client = ActionClient(self, FollowJointTrajectory, self.action_name)
        self.js = None
        self.js_prev = None
        self.js_wall = 0.0
        self.recording = False
        self.t0 = 0.0
        self.rows = []       # CSV rows
        self.cs_topic = None
        self.joint_idx = 0
        self._cs_type = JointTrajectoryControllerState
        self._qos = qos_profile_sensor_data
        self.create_subscription(JointState, "/joint_states", self._on_js, 10)

    def subscribe_state(self):
        """Humble publishes <controller>/state, newer distros <controller>/controller_state."""
        names = dict(self.get_topic_names_and_types())
        for topic in (f"/{self.controller}/controller_state", f"/{self.controller}/state"):
            if topic in names:
                self.cs_topic = topic
                self.create_subscription(self._cs_type, topic, self._on_cs, self._qos)
                return topic
        return None

    def _on_js(self, msg):
        self.js_prev, self.js, self.js_wall = self.js, msg, time.time()
        if self.recording:
            by = dict(zip(msg.name, msg.position))
            self.rows.append([time.time() - self.t0, "js"] + [""] * 6 + [math.degrees(by.get(j, float("nan"))) for j in self.joints])

    def _on_cs(self, msg):
        if self.recording:
            try:
                vals = extract_controller_state(msg, self.joints[self.joint_idx])
            except (ValueError, AttributeError):
                return
            self.rows.append([time.time() - self.t0, "cs"] + list(vals) + [""] * 6)

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def read_state(self):
        """-> (positions (6,), velocities (6,) or None, age_s) from the freshest /joint_states."""
        self.js = None
        end = time.monotonic() + 2.0
        while self.js is None and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
        msg = self.js
        if msg is None:
            raise RuntimeError("no /joint_states received (same ROS_DOMAIN_ID as the driver?)")
        by = dict(zip(msg.name, msg.position))
        missing = [j for j in self.joints if j not in by]
        if missing:
            raise RuntimeError(f"/joint_states is missing {missing}")
        pos = np.array([by[j] for j in self.joints])
        vel = None
        if len(msg.velocity) == len(msg.name):
            vb = dict(zip(msg.name, msg.velocity))
            vel = np.array([vb[j] for j in self.joints])
        else:  # no velocities published: finite difference over ~0.4 s
            self.spin_for(0.4)
            if self.js is not None:
                by2 = dict(zip(self.js.name, self.js.position))
                p2 = np.array([by2[j] for j in self.joints])
                vel = (p2 - pos) / max(time.time() - self.js_wall + 0.4, 0.4)
        return pos, vel, time.time() - self.js_wall

    def send_goal(self, send_pos, send_times, vel):
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        traj = JointTrajectory(joint_names=list(self.joints))
        for i, q in enumerate(send_pos):
            t = float(send_times[i])
            pt = JointTrajectoryPoint(positions=[float(v) for v in q])
            if vel is not None:
                pt.velocities = [float(v) for v in vel[i]]
            pt.time_from_start = Duration(sec=int(t), nanosec=int(round((t % 1) * 1e9)) % 1_000_000_000)
            traj.points.append(pt)
        fut = self.client.send_goal_async(self._FJT.Goal(trajectory=traj))
        end = time.monotonic() + 5.0
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)
        handle = fut.result() if fut.done() else None
        return handle if handle is not None and handle.accepted else None

    def cancel_and_hold(self, handle):
        """Cancel the goal, then a zero-velocity single point at the measured pose (like the DiT hold()).
        Further Ctrl-C presses are ignored until the hold is sent, so a second press cannot skip it."""
        old_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if handle is not None:
                fut = handle.cancel_goal_async()
                end = time.monotonic() + 2.0
                while not fut.done() and time.monotonic() < end:
                    rclpy.spin_once(self, timeout_sec=0.02)
            pos, _, _ = self.read_state()
            h = self.send_goal([pos], [0.5], [np.zeros(N_JOINTS)])
            if h is None:
                print("WARNING: goal cancelled, but the hold goal was REJECTED: check the arm and the controller.")
                return
            fut = h.get_result_async()
            end = time.monotonic() + 3.5
            while not fut.done() and time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=0.02)
            print("Goal cancelled, hold sent at the measured pose.")
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: cancel/hold failed: {exc}")
        finally:
            signal.signal(signal.SIGINT, old_sigint)

    def run(self, plan):
        """Sends the plan and records until 1.5 s after the planned end. Returns the goal result string."""
        self.rows = []
        self.t0 = time.time()
        self.recording = True
        handle = self.send_goal(plan["send_pos"], plan["send_times"], plan["send_vel"])
        if handle is None:
            self.recording = False
            return "rejected"
        res = handle.get_result_async()
        result = "no result"
        try:
            end = time.monotonic() + plan["duration"] + 10.0
            while not res.done() and time.monotonic() < end:
                rclpy.spin_once(self, timeout_sec=0.02)
            if res.done():
                code = res.result().result.error_code
                result = "SUCCESS" if code == self._FJT.Result.SUCCESSFUL else f"error_code {code}"
            else:
                self.cancel_and_hold(handle)
                result = "timeout"
            self.spin_for(POST_ROLL_S)
        except KeyboardInterrupt:
            self.recording = False
            self.cancel_and_hold(handle)
            result = "operator Ctrl+C"
        self.recording = False
        return result


def write_csv(path, rows, joint, joints):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "src", f"ref_pos_j{joint + 1}", f"ref_vel_j{joint + 1}", f"fb_pos_j{joint + 1}", f"fb_vel_j{joint + 1}",
                    f"err_pos_j{joint + 1}", f"err_vel_j{joint + 1}"] + [f"js_{j}_deg" for j in joints])
        w.writerows(rows)


def analyze_rows(rows, joint, plan, sign, amp_rad, start):
    """Uses controller_state feedback (100 Hz) if present, else /joint_states, for the overshoot numbers."""
    cs = [r for r in rows if r[1] == "cs"]
    if cs:
        t = [r[0] for r in cs]
        q = [r[4] for r in cs]
        ref = [r[2] for r in cs]
    else:
        js = [r for r in rows if r[1] == "js"]
        t = [r[0] for r in js]
        q = [math.radians(r[8 + joint]) for r in js]
        ref = None
    if len(t) < 5:
        return {"overshoot_turn_deg": float("nan"), "overshoot_final_deg": float("nan"),
                "max_track_err_deg": float("nan"), "settle_s": None}
    return analyze_run(t, q, start, sign, amp_rad, plan["duration"], ref)


def append_result(row):
    path = os.path.join(OUT_DIR, "results.csv")
    new = not os.path.exists(path)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(RESULT_COLUMNS)
        w.writerow(row)


def confirm(prompt):
    try:
        return input(f"{prompt} Type 'yes' to continue: ").strip().lower() == "yes"
    except EOFError:
        return False


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.splitlines()[2:]))
    p.add_argument("--joint", type=int, required=True, choices=range(1, 7), metavar="1..6")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--mode", choices=("pwl", "smooth"))
    g.add_argument("--sequence", action="store_true", help="pwl, smooth 0.4, smooth 0.8 in this order")
    p.add_argument("--amp-deg", type=float, default=5.0)
    p.add_argument("--sign", type=int, choices=(1, -1), default=1)
    p.add_argument("--step-dt", type=float, default=0.0875)
    p.add_argument("--max-joint-vel", type=float, default=0.2)
    p.add_argument("--max-joint-acc", type=float, default=0.4)
    p.add_argument("--controller", default=DEFAULT_CONTROLLER)
    p.add_argument("--joint-prefix", default="", help="joint name prefix (dual arm), e.g. arm_right_")
    p.add_argument("--dry-run", action="store_true", help="print the plan, no motion (needs /joint_states unless --fake-start-deg)")
    p.add_argument("--fake-start-deg", type=float, nargs=N_JOINTS, default=None)
    p.add_argument("--label", default="")
    return p.parse_args(argv)


def run_list(args):
    if args.sequence:
        return [("pwl", None), ("smooth", 0.4), ("smooth", 0.8)]
    return [(args.mode, args.max_joint_acc)]


def main(argv=None):
    args = parse_args(argv)
    joint = args.joint - 1
    runs = run_list(args)
    errors = []
    for mode, acc in runs:  # static checks before ROS is touched
        errors += plan_refusals(None, None, joint, args.amp_deg, acc if acc is not None else args.max_joint_acc)
    if args.max_joint_vel <= 0 or args.step_dt <= 0:
        errors.append("--max-joint-vel and --step-dt must be positive")
    if errors:
        print("Refused:\n  " + "\n  ".join(sorted(set(errors))))
        return 1
    if args.fake_start_deg is not None and not args.dry_run:
        print("--fake-start-deg is only allowed with --dry-run")
        return 1
    if args.fake_start_deg is not None:
        q0 = np.radians(args.fake_start_deg)
        for mode, acc in runs:
            plan = build_plan(q0, joint, args.amp_deg, args.sign, mode, args.step_dt, args.max_joint_vel, acc or args.max_joint_acc)
            print(format_plan(plan, q0, joint, f"{mode} amax={acc}"))
            print("  refusals: " + str(plan_refusals(plan, q0, joint, args.amp_deg, acc or args.max_joint_acc) or "none"))
        return 0
    if rclpy is None:
        print("rclpy not available: source /opt/ros/humble/setup.bash and the workspace")
        return 3
    if not args.dry_run and not sys.stdin.isatty():
        print("refusing to run without an interactive terminal (confirmation required)")
        return 3

    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl-C reaches our handler (cancel + hold)
    except (ImportError, TypeError):
        rclpy.init()
    joints = [f"{args.joint_prefix}joint{i}" for i in range(1, N_JOINTS + 1)]
    node = AbNode(args.controller, joints)
    node.joint_idx = joint
    code = 0
    try:
        domain = os.environ.get("ROS_DOMAIN_ID", "(unset)")
        print(f"ROS_DOMAIN_ID={domain} ROS_LOCALHOST_ONLY={os.environ.get('ROS_LOCALHOST_ONLY', '(unset)')}")
        print(f"Action: {node.action_name}")
        server_ok = node.client.wait_for_server(timeout_sec=5.0)
        if not server_ok:
            print(f"Refused: action server {node.action_name} not available")
            return 1
        topic = node.subscribe_state()
        print(f"controller_state topic: {topic or 'NOT FOUND (only /joint_states will be recorded)'}")
        start_pose = None
        stamp = datetime.datetime.now().strftime("%H%M%S")
        for n, (mode, acc) in enumerate(runs):
            amax = acc if acc is not None else args.max_joint_acc
            q, v, age = node.read_state()
            refusals = state_refusals(q, v, age)
            if start_pose is None:
                start_pose = q.copy()
            else:
                refusals += return_pose_refusals(q, start_pose)
            plan = None
            if not refusals:
                plan = build_plan(q, joint, args.amp_deg, args.sign, mode, args.step_dt, args.max_joint_vel, amax)
                refusals += plan_refusals(plan, q, joint, args.amp_deg, amax)
            if refusals:
                print("Refused:\n  " + "\n  ".join(refusals))
                return 1
            label = (args.label + "_" if args.label else "") + f"{mode}{'' if acc is None else f'_a{amax:g}'}_j{args.joint}"
            print(format_plan(plan, q, joint, label))
            if args.dry_run:
                continue
            if not confirm(f"Run {n + 1}/{len(runs)} ({label}): E-stop in hand and the path clear?"):
                print("Aborted, nothing sent.")
                return 1
            q, v, age = node.read_state()          # state may have changed while the operator typed
            refusals = state_refusals(q, v, age) + return_pose_refusals(q, start_pose)
            if refusals:
                print("Refused:\n  " + "\n  ".join(refusals))
                return 1
            plan = build_plan(q, joint, args.amp_deg, args.sign, mode, args.step_dt, args.max_joint_vel, amax)
            refusals = plan_refusals(plan, q, joint, args.amp_deg, amax)
            if refusals:
                print("Refused:\n  " + "\n  ".join(refusals))
                return 1
            result = node.run(plan)
            csv_path = os.path.join(OUT_DIR, f"{label}_{stamp}_{n}.csv")
            write_csv(csv_path, node.rows, joint, joints)
            res = analyze_rows(node.rows, joint, plan, args.sign, math.radians(args.amp_deg), q[joint])
            append_result([datetime.datetime.now().isoformat(timespec="seconds"), label, mode, "" if acc is None else amax,
                           args.joint, args.amp_deg, round(plan["duration"], 3), round(res["overshoot_turn_deg"], 3),
                           round(res["overshoot_final_deg"], 3), round(res["max_track_err_deg"], 3),
                           "" if res["settle_s"] is None else round(res["settle_s"], 3), result, csv_path])
            print(f"Result: {result}  {json.dumps(res)}\nCSV: {csv_path}")
            if result != "SUCCESS":
                code = 2
                break
    except RuntimeError as exc:
        print(f"Error: {exc}")
        code = 3
    except KeyboardInterrupt:
        print("Interrupted.")
        code = 3
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
