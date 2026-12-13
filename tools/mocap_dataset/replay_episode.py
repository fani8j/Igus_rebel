#!/usr/bin/env python3
"""Replay one episode of a robot_remote LeRobot v3.0 dataset (mocap/teleop recording of ONE ReBeL arm) on the real arm at
the RECORDED timing (time-scaled) as ONE smooth FollowJointTrajectory goal.

    python3 replay_episode.py DATASET_DIR [--arm arm_left] [--source state|action] [--start-s S] [--end-s E]
                              [--speed 1.0] [--max-vel 0.35] [--max-acc 0.40] [--max-plan-dev-deg 5.0] [--execute]
                              [--hardware-state-topic T] [--mock-hardware]

Dry-run by default: load, check, build the trajectory and print a summary.  Nothing is sent without --execute.

Why this instead of lerobot_to_plan.py + publish_plan.py: that player re-times every point with a constant --max-speed
(stop-and-go chunks).  Here the recorded timestamps are kept: time_from_start = recorded time / --speed.

Trajectory build (pure numpy, see build_trajectory):
  1. the slice of the recorded joints is checked (limits minus margin, jumps, NaN, all-zero arm: lerobot_to_plan.check_series);
  2. linear upsample to 200 Hz, Gaussian low-pass (--smooth-s, sigma 0.2 s; odd reflection at the slice ends so the end
     slope is kept), velocity = derivative of the SMOOTHED signal, so positions and velocities belong together;
  3. zero velocity at both ends by a smooth time-ease (smoothstep) of the progression along the SAME path: where the
     recording is still moving at the slice end (4 of 12 episodes end mid-motion) the arm slows down over a ramp of
     max(0.2 s, 3 * v_edge / --max-acc) instead of stopping dead.  The geometry is unchanged, only the last/first part
     takes a little longer (printed);
  4. sampled at --rate-hz (10) with positions AND velocities: the controller interpolates cubic splines between points;
  5. the result is compared with the recorded data (time-aligned and geometric path deviation, must stay <= --max-dev-deg).
Then everything is scaled: time / speed, velocity * speed, acceleration * speed^2.  The peak velocity must stay <=
--max-vel and the peak acceleration <= --max-acc, otherwise the script REFUSES and prints the --speed that would pass.
It never silently re-times.

Default limits.  --max-vel 0.35 rad/s: the recording teleop was capped at 0.3 rad/s (smoothed data peaks at 0.26-0.28), the
robot override is 100 %, so 0.35 leaves ~20 % headroom for the smoothed peak and rejects --speed > ~1.25.  --max-acc 0.40
rad/s^2: the real arm speeds up at about 0.55 rad/s^2 at most and brakes harder, and the JTC gains were validated for planned
accelerations <= 0.4 rad/s^2 (src/igus_rebel/config/controller.yaml, CLAUDE.md: planned accelerations stay <= 0.4).  The
recorded motion itself has 0.43-0.51 rad/s^2 after the 0.2 s smoothing (onsets of the teleop catch-up), so --speed 1.0 is
refused for many episodes; the refusal prints the --speed that passes (acceleration scales with speed^2, e.g. ~0.89 for
0.50).  Nothing is re-timed or smoothed harder silently.  The approach move is checked against the same limit.

Execute flow (needs a TTY): fresh /joint_states -> live pose and start pose printed -> typed `yes` -> APPROACH (separate
smooth goal at --approach-vel, own Enter, arrival check <= 1 deg) if the arm is > 0.5 deg from the start pose -> Enter ->
REPLAY as one goal with progress, tracking-error and stale-state watchdogs.  Ctrl-C cancels the goal.  No park move.
Immediately after EVERY confirmation, before its goal is sent, ONE observation window runs (confirm_pose): two refreshed sets
of all six joints >= STILL_INTERVAL_S apart (each joint updated after the confirmation; per-joint updates are accepted), the
arm within STILL_TOL_DEG of its first sample throughout, the newest sample recent, the pose near the expected one, and (when
required) a healthy, advancing hardware state; any failure aborts with nothing sent.  A stop (signal) is latched for the life of
the process: once it arrived no further goal is sent, and a goal in flight is cancelled even if the stop came before the
controller acknowledged the goal.  A cancel counts as CONFIRMED only by a decoded action result with status 4/5/6; an
unconfirmed cancel exits FAILED (3) (a signal during the final shutdown, after the handlers were restored, can still end the
process with 130).  If the acknowledgement never arrives the goal is cancelled by its own id and
the run ends FAILED with a loud message.

PLAN DEVIATION (always on).  On Humble's joint_trajectory_controller a JointTrajectory message on <controller>/joint_trajectory
REPLACES the running trajectory while the action goal stays active (another publisher, teleop, a hold), and the action feedback
error then follows the FOREIGN trajectory, so --max-track-err-deg is blind to it.  The supervision loop therefore compares the
live joints with THIS script's own plan: the distance to the plan over the last PLAN_LAG_WINDOW_S (1 s, lag tolerant) must stay
<= --max-plan-dev-deg (5 deg); above it for PLAN_DEV_HOLD_S (0.2 s) continuously -> cancel.

STANDSTILL.  After every goal that ended with a cancel / stop reason, or with an unknown acknowledgement, the standstill is
VERIFIED from every received joint-state sample since the stop request (verify_standstill): a trailing window of
STANDSTILL_WINDOW_S (0.5 s) with at least 5 samples (no gap > JOINT_AGE_MAX_S), the newest recent, every joint within
STILL_TOL_DEG (0.1 deg) peak-to-peak over ALL samples of the window (out-and-back motion and creep are not standstill), and, when the
driver health check is required, the owner's HardwareState messages of the window healthy with an advancing status_sequence (a frozen
/joint_states with fresh stamps is not standstill).  Not verified within STANDSTILL_TIMEOUT_S (3 s) -> the stop is NOT clean:
exit FAILED (3) with a loud E-STOP line, even if the cancel was confirmed.  Only a confirmed cancel AND a verified standstill give
130 / 4.  The measured values (time_to_standstill_s, max_excursion_deg, travel_after_stop_deg, ...) are in the result.

HOOKS (execute(..., hooks=obj); every method optional, hooks=None = no change; used by tools/vla_hub).  Order inside run_goal:
build goal -> goal id -> hooks.check_path(run, label, uuid, tt, pos, vel) (slow, may raise Abort) -> pre_send (final pose / hardware
window) -> hooks.acquire(run, label, uuid) (fast, may raise Abort) -> send deadline SEND_DEADLINE_S (0.25 s since acquire returned)
-> stop-latch check -> send.  hooks.tick(run, label, uuid, el_s, phase) is called by the acknowledgement wait ("accept") and the
supervision loop ("run") on every iteration, directly after spin(), and returns a cancel reason or None.  hooks.released(run, label,
uuid, res) is called exactly once for every goal for which acquire returned, after the standstill verification.

HARDWARE DECLARATION.  The igus_rebel_msgs/HardwareState health check (frozen robot feedback behind live /joint_states, see
hw_owner.py) is REQUIRED by default.  It is skipped only when BOTH the caller declares --mock-hardware (never implied; never use
it on the real arm) AND controller_manager/list_hardware_components, queried again before EVERY goal, shows all six joints owned
by mock_components/GenericSystem.  Graph evidence: more than one controller-manager provider, or more than one publisher on
<action>/_action/status, is refused (not a proof that exactly one exists; an enumeration that can not tell is logged and allowed).
Declared mock but anything else, or no answer: refused.  When required, the driver's /<node>/hardware_state topic must be
running: a healthy, advancing state of the owning component is required before step 1 and after every confirmation, and a running
goal is cancelled when it reports a latch / lost link / disabled drive, status_fresh false or a frozen status_sequence in two
consecutive messages, or goes silent for 0.5 s.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import math
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import hw_owner as HW  # noqa: E402
from lerobot_episode import load_episode  # noqa: E402
from lerobot_to_plan import DEFAULT_URDF, PlanError, check_series, urdf_limits  # noqa: E402

PUBLISH_PLAN = REPO / "tools" / "lid_open_friend" / "scripts" / "lid_open" / "publish_plan.py"
FINE_HZ = 200.0                  # internal grid for smoothing / dense evaluation
MIN_SLICE_S = 2.0
APPROACH_TOL_DEG = 0.5           # approach only if the live pose is further than this from the start pose
ARRIVAL_TOL_DEG = 1.0            # required after the approach (and before the replay)
STILL_TOL_DEG = 0.1              # two readings STILL_INTERVAL_S apart must differ by less than this (0.5 deg/s) before a goal
STILL_INTERVAL_S = 0.2
PRE_GOAL_STATE_WAIT_S = 2.0      # wait for a fresh state before the last pose check
ACCEPT_TIMEOUT_S = 5.0           # goal acknowledgement wait
UNKNOWN_CANCEL_S = 15.0          # how long a goal of unknown fate is cancelled by its id (repeated every 0.5 s); see _cancel_unknown
HW_QUERY_TIMEOUT_S = 3.0         # list_hardware_components
HW_DISCOVER_S = 3.0              # wait for the first HardwareState message of each candidate topic
HW_GRAPH_SETTLE_S = 1.0          # spin this long before listing topics so that the ROS graph (discovery) is complete
# Hardware-state thresholds: chosen from the driver tiers (STATUS age 200 ms stale / 400 ms hold / 1000 ms latch, hardware_state
# topic at 10 Hz) and NOT yet validated for delivery jitter on the real cell.
HW_SILENCE_S = 0.5               # cancel a running goal when no hardware_state message from the owner arrives for this long
HW_SEQ_STAGNATION_S = 0.4        # running goal: cancel when the owner's status_sequence has not advanced for this long (the driver's hold tier)
HW_AGE_MAX_S = 0.3               # pre-goal: the newest hardware_state message may be at most this old at the evaluation
JOINT_AGE_MAX_S = 0.25           # pre-goal: the newest joint-state set may be at most this old at the evaluation
JOINT_SET_MAX_SPREAD_S = 0.05    # a joint set of one arm: all six joints received within this spread (else no sample)
SEND_DEADLINE_S = 0.25           # run_goal: the send must follow hooks.acquire() within this time, else not sent
PLAN_LAG_WINDOW_S = 1.0          # plan deviation: the live joints may match the plan at any time within the last this many seconds
PLAN_DEV_HOLD_S = 0.2            # plan deviation above --max-plan-dev-deg must persist this long before a cancel
PLAN_DEV_POINTS = 20             # grid points of the lag window
CANCEL_TERMINATED_WAIT_S = 10.0  # the cancel answer itself says "goal already terminal" (return code 3): wait this long for its result
STANDSTILL_TIMEOUT_S = 3.0       # after a stop: how long to wait for a verified standstill
STANDSTILL_WINDOW_S = 0.5        # trailing window of the standstill proof
STANDSTILL_MIN_SAMPLES = 5
SAMPLE_HIST_LEN = 6000           # joint-state samples kept for the standstill verification (60 s at 100 Hz)
STANDSTILL_NA = {"standstill_verified": None, "time_to_standstill_s": None, "max_excursion_deg": None, "travel_after_stop_deg": None,
                 "still_window_s": None, "standstill_detail": "not run (the goal ended without a stop request)"}
EXIT_REFUSED, EXIT_FAILED, EXIT_ABORTED, EXIT_INTERRUPTED = 2, 3, 4, 130


def _say(*a, **k):
    """print() that can never raise (a broken pipe / closed terminal must not skip a cancel or a cleanup step)."""
    try:
        print(*a, **k)
    except Exception:                                        # noqa: BLE001
        pass


class ReplayError(PlanError):
    """Input or precondition refused (nothing sent)."""


# ---------------------------------------------------------------- cubic Hermite (what the controller interpolates)
def hermite_eval(tau: np.ndarray, q: np.ndarray, v: np.ndarray, tq: np.ndarray, deriv: int = 0) -> np.ndarray:
    """Cubic Hermite spline through knots (tau (K,), q (K,6), v (K,6)) at times tq (M,) -> (M,6).
    deriv 0/1/2 = position/velocity/acceleration.  tq outside [tau[0], tau[-1]] is clipped."""
    tq = np.clip(tq, tau[0], tau[-1])
    i = np.clip(np.searchsorted(tau, tq, side="right") - 1, 0, len(tau) - 2)
    h = (tau[i + 1] - tau[i])[:, None]
    s = ((tq - tau[i])[:, None]) / h
    q0, q1, v0, v1 = q[i], q[i + 1], v[i], v[i + 1]
    if deriv == 0:
        return ((2 * s**3 - 3 * s**2 + 1) * q0 + (s**3 - 2 * s**2 + s) * h * v0
                + (-2 * s**3 + 3 * s**2) * q1 + (s**3 - s**2) * h * v1)
    if deriv == 1:
        return ((6 * s**2 - 6 * s) * q0 + (-6 * s**2 + 6 * s) * q1) / h + (3 * s**2 - 4 * s + 1) * v0 + (3 * s**2 - 2 * s) * v1
    return ((12 * s - 6) * q0 + (-12 * s + 6) * q1) / h**2 + ((6 * s - 4) * v0 + (6 * s - 2) * v1) / h


def knot_accelerations(tau: np.ndarray, q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(2*(K-1), 6) accelerations at both ends of every segment (acceleration is linear inside a segment, so this is the
    exact maximum of |a| of the spline)."""
    h = np.diff(tau)[:, None]
    q0, q1, v0, v1 = q[:-1], q[1:], v[:-1], v[1:]
    a0 = (6 * (q1 - q0)) / h**2 + (-4 * v0 - 2 * v1) / h
    a1 = (-6 * (q1 - q0)) / h**2 + (2 * v0 + 4 * v1) / h
    return np.vstack([a0, a1])


def plan_deviation(tt: np.ndarray, pos: np.ndarray, vel: np.ndarray, q_live: np.ndarray, el: float,
                   lag_s: float = PLAN_LAG_WINDOW_S, n: int = PLAN_DEV_POINTS) -> tuple[float, int]:
    """Distance (max-norm over the joints, rad) of the live joints from the engine's OWN commanded path, tolerant to lag: the
    minimum over plan times s in [max(0, el - lag_s), min(el, total)] (n grid points; once el > total the end point) of
    max_j |q_live_j - plan_j(s)|.  Returns (distance, index of the joint with the largest difference at the best s)."""
    total = float(tt[-1])
    hi = min(max(el, 0.0), total)
    lo = min(max(0.0, el - lag_s), hi)
    s = np.linspace(lo, hi, n)
    d = np.abs(hermite_eval(tt, pos, vel, s) - np.asarray(q_live, float))
    m = d.max(1)
    k = int(np.argmin(m))
    return float(m[k]), int(np.argmax(d[k]))


def standstill_eval(T: np.ndarray, Q: np.ndarray, t_stop: float, now: float, window_s: float, tol_rad: float,
                    age_max_s: float = JOINT_AGE_MAX_S, min_samples: int = STANDSTILL_MIN_SAMPLES) -> dict:
    """Standstill proof from EVERY joint-state sample (T (N,) receive times, Q (N, 6) rad, oldest first) around a stop at t_stop.
    VERIFIED when the trailing still run of samples (all after t_stop; peak-to-peak value of EVERY joint over ALL samples of the run
    <= tol_rad) spans >= window_s, the TRAILING window_s of that run has >= min_samples samples and no gap larger than age_max_s
    (older gaps inside a long still run do not count), and the newest sample is at most age_max_s old at `now`.  Also measures: max_excursion_deg (max |q - q_at_stop|), travel_after_stop_deg (largest cumulative
    |delta q| of any joint after the stop), time_to_standstill_s (stop -> start of the still run; None if not verified),
    still_window_s (length of the still run reached).  Returns the result fields (degrees) incl. standstill_detail."""
    out = {"standstill_verified": False, "time_to_standstill_s": None, "max_excursion_deg": None, "travel_after_stop_deg": None,
           "still_window_s": 0.0, "standstill_detail": ""}
    T, Q = np.asarray(T, float), np.asarray(Q, float).reshape(-1, 6)
    i_after = int(np.searchsorted(T, t_stop, side="left"))
    if i_after >= len(T):
        out["standstill_detail"] = "no joint-state sample received after the stop request"
        return out
    ref = Q[i_after - 1] if i_after > 0 else Q[i_after]
    A, TA = Q[i_after:], T[i_after:]
    out["max_excursion_deg"] = d2(float(np.abs(A - ref).max()))
    out["travel_after_stop_deg"] = d2(float(np.abs(np.diff(np.vstack([ref, A]), axis=0)).sum(0).max()))
    hi = np.maximum.accumulate(A[::-1], axis=0)[::-1]
    lo = np.minimum.accumulate(A[::-1], axis=0)[::-1]
    ok = (hi - lo).max(1) <= tol_rad                          # monotone: True from the start of the still run to the end
    i0 = int(np.argmax(ok))
    span = float(TA[-1] - TA[i0])
    out["still_window_s"] = span
    # the sample-count and gap rules apply to the TRAILING window_s of the still run only (an old gap inside a long still run
    # does not block the proof once a dense trailing window exists); the gap between the last sample before that window and the
    # first inside it does not count
    t_w = float(TA[-1]) - window_s                           # start of the trailing window
    j0 = i0 + int(np.searchsorted(TA[i0:], t_w - 1e-9, side="left"))
    n_run = len(A) - j0
    # the time from the start of the window to its first sample counts as a gap too: a window that is covered only near its end
    # (samples in the last 0.1 s after a long silence) is not a proof of 0.5 s of standstill
    lead = max(0.0, float(TA[j0]) - t_w) if span >= window_s else 0.0
    gap = max(lead, float(np.diff(TA[j0:]).max())) if n_run > 1 else float("inf")
    age = now - float(TA[-1])
    if span < window_s:
        moved = d2(float((hi[0] - lo[0]).max()))
        out["standstill_detail"] = (f"the arm is still moving: the last still run is {span:.2f} s (need {window_s:g} s) within "
                                    f"{d2(tol_rad):g} deg; peak-to-peak since the stop {moved:.2f} deg")
    elif n_run < min_samples:
        out["standstill_detail"] = (f"only {n_run} joint-state sample(s) in the trailing {window_s:g} s of the still run "
                                    f"(need {min_samples})")
    elif gap > age_max_s:
        out["standstill_detail"] = (f"gap of {gap:.2f} s without a joint state inside the trailing {window_s:g} s of the still run "
                                    f"(limit {age_max_s:g} s)")
    elif age > age_max_s:
        out["standstill_detail"] = f"the newest joint state is {age:.2f} s old (limit {age_max_s:g} s)"
    else:
        out["standstill_verified"] = True
        out["time_to_standstill_s"] = max(0.0, float(TA[i0] - t_stop))
    return out


# ---------------------------------------------------------------- trajectory build
@dataclass
class Trajectory:
    """Speed-independent (data-rate) trajectory; time is `tau` [s] at speed 1.0."""
    tau: np.ndarray                  # (K,) knot times
    q: np.ndarray                    # (K, 6) rad
    v: np.ndarray                    # (K, 6) rad/s at speed 1.0
    data_duration: float             # recorded slice duration [s]
    ramp_in: float                   # ease-in / ease-out durations [s]
    ramp_out: float
    sigma_s: float
    rate_hz: float
    dev_time_rad: float = 0.0        # max |trajectory(t_i) - recorded(t_i)| over joints and frames (time-aligned)
    dev_time_at: tuple = (0.0, 0)    # (data time, joint index 0-based)
    dev_path_rad: float = 0.0        # max over frames of the max-norm distance to the dense trajectory (geometric)
    notes: list = field(default_factory=list)

    @property
    def duration(self) -> float:
        return float(self.tau[-1])


def gaussian_smooth(qf: np.ndarray, sigma_s: float, fine_hz: float = FINE_HZ) -> np.ndarray:
    """Gaussian low-pass of a uniformly sampled (N, 6) signal; odd (point) reflection at both ends keeps the end value
    and slope."""
    k = int(math.ceil(4 * sigma_s * fine_hz))
    if len(qf) <= k + 1:
        raise ReplayError(f"slice too short for --smooth-s {sigma_s:g} ({len(qf)} samples at {fine_hz:g} Hz)")
    x = np.arange(-k, k + 1) / fine_hz
    w = np.exp(-0.5 * (x / sigma_s) ** 2)
    w /= w.sum()
    pad = np.concatenate([2 * qf[0] - qf[1:k + 1][::-1], qf, 2 * qf[-1] - qf[-k - 1:-1][::-1]])
    return np.column_stack([np.convolve(pad[:, j], w, mode="valid") for j in range(qf.shape[1])])


def _ramp_time(x: np.ndarray, r: float) -> np.ndarray:
    """Data time consumed after x seconds of an ease ramp of length r (progress rate = smoothstep(x / r))."""
    y = np.clip(x / r, 0.0, 1.0)
    return r * (y**3 - 0.5 * y**4)


def build_trajectory(t: np.ndarray, q: np.ndarray, *, sigma_s: float = 0.2, rate_hz: float = 10.0,
                     ramp_acc: float = 0.55, min_ramp_s: float = 0.2) -> Trajectory:
    """Recorded joints (t (N,) s, q (N, 6) rad) -> smooth trajectory with positions + velocities and zero end
    velocities.  ramp_acc: the acceleration the end ease is dimensioned for (use --max-acc)."""
    t = np.asarray(t, float) - float(t[0])
    T = float(t[-1])
    if T < MIN_SLICE_S:
        raise ReplayError(f"slice is {T:.2f} s long, need at least {MIN_SLICE_S:g} s")
    if sigma_s <= 0 or rate_hz <= 0 or ramp_acc <= 0:
        raise ReplayError("--smooth-s, --rate-hz and --max-acc must be > 0")
    n_fine = int(round(T * FINE_HZ)) + 1
    tf = np.linspace(0.0, T, n_fine)
    qf = np.column_stack([np.interp(tf, t, q[:, j]) for j in range(q.shape[1])])
    qs = gaussian_smooth(qf, sigma_s)
    vs = np.gradient(qs, tf, axis=0)

    v_start, v_end = float(np.abs(vs[0]).max()), float(np.abs(vs[-1]).max())
    r_in = max(min_ramp_s, 3.0 * v_start / ramp_acc)
    r_out = max(min_ramp_s, 3.0 * v_end / ramp_acc)
    if (r_in + r_out) / 2 > 0.4 * T:
        raise ReplayError(f"slice of {T:.1f} s is too short for the end ease ({r_in:.1f} s + {r_out:.1f} s)")
    L = T + (r_in + r_out) / 2                                # replay duration at speed 1.0

    def warp(tau: np.ndarray):
        """tau (trajectory time) -> (data time, progress rate m = dt/dtau)."""
        y_in = np.clip(tau / r_in, 0.0, 1.0)
        y_out = np.clip((L - tau) / r_out, 0.0, 1.0)
        t_in = _ramp_time(tau, r_in)
        t_out = T - _ramp_time(L - tau, r_out)
        t_mid = r_in / 2 + (tau - r_in)
        td = np.where(tau < r_in, t_in, np.where(tau > L - r_out, t_out, t_mid))
        m = np.minimum(3 * y_in**2 - 2 * y_in**3, 3 * y_out**2 - 2 * y_out**3)
        return np.clip(td, 0.0, T), m

    n_seg = max(2, int(math.ceil(L * rate_hz)))
    tau_k = np.linspace(0.0, L, n_seg + 1)
    td_k, m_k = warp(tau_k)
    q_k = np.column_stack([np.interp(td_k, tf, qs[:, j]) for j in range(6)])
    v_k = np.column_stack([np.interp(td_k, tf, vs[:, j]) for j in range(6)]) * m_k[:, None]
    v_k[0] = 0.0
    v_k[-1] = 0.0
    traj = Trajectory(tau_k, q_k, v_k, T, r_in, r_out, sigma_s, rate_hz)

    # --- deviation from the recorded data
    tau_f = np.linspace(0.0, L, int(round(L * FINE_HZ)) + 1)
    td_f, _ = warp(tau_f)
    tau_of_t = np.interp(t, td_f, tau_f)                      # trajectory time at which recorded frame i is replayed
    err = np.abs(hermite_eval(tau_k, q_k, v_k, tau_of_t) - q)
    i, j = np.unravel_index(int(np.argmax(err)), err.shape)
    traj.dev_time_rad, traj.dev_time_at = float(err[i, j]), (float(t[i]), int(j))
    dense = hermite_eval(tau_k, q_k, v_k, tau_f)
    worst = 0.0
    for a in range(0, len(q), 32):                            # chunked max-norm nearest-point search (bounded memory)
        d = np.abs(q[a:a + 32, None, :] - dense[None, :, :]).max(2).min(1)
        worst = max(worst, float(d.max()))
    traj.dev_path_rad = worst
    return traj


def dynamics(traj: Trajectory, speed: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-joint peak |velocity| (rad/s) and |acceleration| (rad/s^2) at the given speed (velocity: dense evaluation of
    the cubic spline; acceleration: exact maximum at the segment ends)."""
    dense_t = np.linspace(0.0, traj.duration, int(round(traj.duration * FINE_HZ)) + 1)
    pv = np.abs(hermite_eval(traj.tau, traj.q, traj.v, dense_t, deriv=1)).max(0)
    pa = np.abs(knot_accelerations(traj.tau, traj.q, traj.v)).max(0)
    return pv * speed, pa * speed**2


def suggest_speed(traj: Trajectory, max_vel: float, max_acc: float) -> float:
    """Largest --speed (floored to 0.01) at which both limits hold."""
    pv, pa = dynamics(traj, 1.0)
    s = min(max_vel / max(float(pv.max()), 1e-9), math.sqrt(max_acc / max(float(pa.max()), 1e-9)))
    return math.floor(s * 100.0 + 1e-9) / 100.0


def check_dynamics(traj: Trajectory, speed: float, max_vel: float, max_acc: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (peak vel, peak acc) at `speed`, or raise ReplayError with the speed that would pass."""
    pv, pa = dynamics(traj, speed)
    bad = []
    if pv.max() > max_vel:
        bad.append(f"peak velocity {pv.max():.3f} rad/s (joint{int(pv.argmax()) + 1}) > --max-vel {max_vel:g}")
    if pa.max() > max_acc:
        bad.append(f"peak acceleration {pa.max():.3f} rad/s^2 (joint{int(pa.argmax()) + 1}) > --max-acc {max_acc:g}")
    if bad:
        s = suggest_speed(traj, max_vel, max_acc)
        hint = f"--speed {s:g} would pass" if s >= 0.01 else "no --speed >= 0.01 passes"
        raise ReplayError(f"at --speed {speed:g}: " + "; ".join(bad) + f".  {hint} (nothing was re-timed).")
    return pv, pa


def scaled_points(traj: Trajectory, speed: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(time_from_start [s], positions, velocities) of the knots at the chosen speed."""
    return traj.tau / speed, traj.q.copy(), traj.v * speed


def approach_points(q0: np.ndarray, q1: np.ndarray, vel: float, min_dur: float = 2.0, step_s: float = 0.25):
    """Smoothstep (cubic, zero end velocity) joint-space move q0 -> q1 whose peak joint velocity is `vel`.
    Returns (time_from_start, positions, velocities, peak_acc)."""
    d = np.asarray(q1, float) - np.asarray(q0, float)
    dmax = float(np.abs(d).max())
    T = max(min_dur, 1.5 * dmax / vel)
    n = max(2, int(math.ceil(T / step_s)))
    s = np.linspace(0.0, 1.0, n + 1)[:, None]
    tt = (s[:, 0] * T)
    pos = np.asarray(q0, float) + d * (3 * s**2 - 2 * s**3)
    vv = d * (6 * s - 6 * s**2) / T
    return tt, pos, vv, float(6 * dmax / T**2)


# ---------------------------------------------------------------- loading
def check_slice(args, t: np.ndarray, q: np.ndarray) -> None:
    """Joint-series checks shared by every source (dataset episode or arrays): non-finite values, all-zero arm, URDF
    limits minus --limit-margin-deg, inter-frame jumps.  Sets args._limits / args._margin.  Raises PlanError."""
    limits = urdf_limits(Path(args.urdf_limits))
    margin = math.radians(args.limit_margin_deg)
    check_series(t, q, limits, margin, math.radians(args.max_jump_deg))
    args._limits, args._margin = limits, margin


def load_slice(args) -> tuple[object, np.ndarray, np.ndarray, str]:
    """(episode, t (N,), q (N, 6), info text) of the requested arm / source / slice, all checks applied."""
    ep = load_episode(args.dataset, args.episode)
    arm = args.arm
    if f"{arm}_joint1" not in ep.names:
        raise ReplayError(f"{arm} is not in this dataset (names: {ep.names})")
    q_all = ep.arm(arm, args.source)
    t_all = ep.timestamp - ep.timestamp[0]
    if float(np.abs(q_all).max()) < 1e-6:
        raise ReplayError(f"{arm} {args.source} data is all zeros in the whole episode: this arm was not recorded")
    start_s = max(0.0, args.start_s)
    end_s = float(t_all[-1]) if args.end_s is None else min(float(args.end_s), float(t_all[-1]))
    sel = (t_all >= start_s - 1e-9) & (t_all <= end_s + 1e-9)
    t, q = t_all[sel], q_all[sel]
    check_slice(args, t, q)
    info = (f"dataset   {ep.root.name} ep{ep.episode_index}  '{ep.task}'  {len(ep.timestamp)} frames @ {ep.fps:g} fps "
            f"({t_all[-1]:.1f} s)\n"
            f"arm       {arm}  source={args.source}  slice {start_s:.1f}-{end_s:.1f} s ({len(q)} frames, {t[-1] - t[0]:.1f} s)\n"
            f"limits    OK: inside URDF limits - {args.limit_margin_deg:g} deg; max frame jump "
            f"{math.degrees(float(np.abs(np.diff(q, axis=0)).max())):.2f} deg (refuse > {args.max_jump_deg:g})")
    return ep, t, q, info


def trajectory_within_limits(traj: Trajectory, limits: np.ndarray, margin: float) -> None:
    dense_t = np.linspace(0.0, traj.duration, int(round(traj.duration * FINE_HZ)) + 1)
    p = hermite_eval(traj.tau, traj.q, traj.v, dense_t)
    lo, hi = limits[:, 0] + margin / 2, limits[:, 1] - margin / 2
    bad = np.argwhere((p < lo) | (p > hi))
    if len(bad):
        i, j = bad[0]
        raise ReplayError(f"the smoothed trajectory leaves the joint{j + 1} limits at t={dense_t[i]:.2f} s "
                          f"({p[i, j]:+.4f} rad); limit - {math.degrees(margin / 2):g} deg")


def d2(x: float) -> float:
    return math.degrees(float(x))


def summary_lines(args, traj: Trajectory, speed: float, pv: np.ndarray, pa: np.ndarray, live: np.ndarray | None,
                  live_note: str) -> list[str]:
    arm = args.arm
    L = []
    L.append(f"build     smooth sigma {args.smooth_s:g} s, {args.rate_hz:g} Hz knots with velocities (cubic splines), "
             f"{len(traj.tau)} points; ease-in {traj.ramp_in:.2f} s, ease-out {traj.ramp_out:.2f} s (zero velocity at both ends)")
    L.append(f"deviation vs recording: time-aligned max {d2(traj.dev_time_rad):.2f} deg (joint{traj.dev_time_at[1] + 1} at data "
             f"t={traj.dev_time_at[0]:.1f} s), path (geometric, max-norm) max {d2(traj.dev_path_rad):.2f} deg  "
             f"(refuse > {args.max_dev_deg:g})")
    L.append(f"timing    recorded {traj.data_duration:.1f} s -> replay {traj.duration / speed:.1f} s at --speed {speed:g} "
             f"(+{(traj.duration - traj.data_duration) / speed:.2f} s from the end eases, x{1 / speed:.2f} time scale)")
    L.append(f"dynamics at --speed {speed:g}: limits --max-vel {args.max_vel:g} rad/s, --max-acc {args.max_acc:g} rad/s^2")
    L.append("          joint        " + "".join(f"{j + 1:>8d}" for j in range(6)))
    L.append("          peak vel     " + "".join(f"{x:8.3f}" for x in pv) + "  rad/s")
    L.append("          peak acc     " + "".join(f"{x:8.3f}" for x in pa) + "  rad/s^2")
    L.append(f"start pose [deg] {[round(d2(x), 1) for x in traj.q[0]]}")
    L.append(f"end pose   [deg] {[round(d2(x), 1) for x in traj.q[-1]]}")
    if live is None:
        L.append(f"approach  unknown ({live_note})")
    else:
        dq = np.abs(live - traj.q[0])
        T = approach_points(live, traj.q[0], args.approach_vel)[0][-1]
        if d2(dq.max()) > APPROACH_TOL_DEG:
            L.append(f"approach  live pose {[round(d2(x), 1) for x in live]} deg is {d2(dq.max()):.1f} deg (max joint) from the "
                     f"start pose: approach goal at {args.approach_vel:g} rad/s, {T:.1f} s")
        else:
            L.append(f"approach  live pose is {d2(dq.max()):.2f} deg from the start pose (<= {APPROACH_TOL_DEG:g}): no approach needed")
    return L


# ---------------------------------------------------------------- main (pure part)
def check_speed_args(args) -> None:
    if not math.isfinite(args.speed) or args.speed < 0.05:
        raise ReplayError("--speed must be >= 0.05")
    if args.speed > 1.5:
        raise ReplayError("--speed above 1.5 is not allowed")
    if args.speed > 1.0 and not args.allow_faster:
        raise ReplayError("--speed above 1.0 (faster than recorded) needs --allow-faster")


def build_checked(args, t: np.ndarray, q: np.ndarray):
    """Build the trajectory from a checked series and apply the limit / deviation / dynamics refusals.
    Returns (traj, pv, pa).  Raises ReplayError."""
    traj = build_trajectory(t, q, sigma_s=args.smooth_s, rate_hz=args.rate_hz, ramp_acc=args.max_acc)
    trajectory_within_limits(traj, args._limits, args._margin)
    if math.degrees(traj.dev_time_rad) > args.max_dev_deg or math.degrees(traj.dev_path_rad) > args.max_dev_deg:
        raise ReplayError(f"deviation from the recorded path too large: time-aligned {d2(traj.dev_time_rad):.2f} deg, path "
                          f"{d2(traj.dev_path_rad):.2f} deg > --max-dev-deg {args.max_dev_deg:g}; lower --smooth-s "
                          "or choose a slice that starts/ends at rest (--start-s/--end-s)")
    pv, pa = check_dynamics(traj, args.speed, args.max_vel, args.max_acc)
    return traj, pv, pa


def prepare(args):
    """Load, check, build; returns (ep, t, q, traj, pv, pa, info).  Raises ReplayError."""
    check_speed_args(args)
    ep, t, q, info = load_slice(args)
    traj, pv, pa = build_checked(args, t, q)
    return ep, t, q, traj, pv, pa, info


def prepare_series(args, t: np.ndarray, q: np.ndarray):
    """Same checks and build as prepare() for a joint series (t (N,) s, q (N, 6) rad) that did not come from
    load_episode (e.g. an inference-run log).  Returns (t, q, traj, pv, pa).  Raises ReplayError / PlanError."""
    check_speed_args(args)
    t, q = np.asarray(t, float), np.asarray(q, float)
    check_slice(args, t, q)
    traj, pv, pa = build_checked(args, t, q)
    return t, q, traj, pv, pa


# ---------------------------------------------------------------- ROS part (rclpy imported lazily)
class Abort(Exception):
    """Operator said no / precondition failed (exit code attached)."""

    def __init__(self, msg: str, code: int = EXIT_REFUSED):
        super().__init__(msg)
        self.code = code


class Runner:
    # class-level defaults so that test doubles without __init__ behave
    goals_started = 0
    hw_required = False
    hw_owner = None
    hw_topic = None
    cancel_attempted = False
    cancel_info = None
    hold_signals = False               # True: a signal only counts (cleanup / failure reporting must not be turned into a 130 exit)
    on_event = None
    _old_handlers = None
    _cancel_client = None
    sample_hist = None                 # deque of (receive time, q[6]) of every complete six-joint set (created on first use)
    last_standstill = None             # result of the verify_standstill of _cancel_unknown
    goal_info = None                   # state of the current / last goal (sent, acceptance_known, standstill fields), for the hooks

    def __init__(self, args, joint_names: list[str], action: str):
        import rclpy
        from control_msgs.action import FollowJointTrajectory
        from rclpy.action import ActionClient
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import JointState

        self.rclpy, self.FJT = rclpy, FollowJointTrajectory
        self.args, self.names, self.action = args, joint_names, action
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("replay_episode")
        self.exec = SingleThreadedExecutor()
        self.exec.add_node(self.node)
        self.pos: dict[str, float] = {}
        self.rx: dict[str, float] = {}
        self.hist = collections.deque(maxlen=2000)       # (per-joint receive times, positions) of every complete joint state
        self.sample_hist = collections.deque(maxlen=SAMPLE_HIST_LEN)    # (receive time, q) for the standstill verification
        self.hw_msgs = collections.deque(maxlen=200)     # (receive time, igus_rebel_msgs/HardwareState) of the selected topic
        self._hw_probe, self._hw_subs = {}, {}
        # best effort: connects to the broadcaster (reliable) and to a best-effort publisher alike
        self.node.create_subscription(JointState, args.state_topic, self._on_state, qos_profile_sensor_data)
        self.client = ActionClient(self.node, FollowJointTrajectory, action)
        self.handle = None
        self.result_future = None
        self.done = False
        self.sigint = 0
        self.goal_pending = False
        self.accept_timeout_s, self.unknown_cancel_s = ACCEPT_TIMEOUT_S, UNKNOWN_CANCEL_S
        self.fb = None                     # (monotonic, max |error| rad, joint index)
        self._old_handlers = {}
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            self._old_handlers[s] = signal.signal(s, self._on_signal)

    # --- signals: self.sigint is a stop LATCH that is never reset or re-based: once > 0, no goal is sent any more and a goal
    # in flight is cancelled.  With a goal in flight the handler only counts (run_goal cancels); otherwise it behaves like Ctrl-C.
    def _on_signal(self, signum, frame):
        self.sigint += 1
        if self.handle is None and not self.goal_pending and not self.hold_signals:
            raise KeyboardInterrupt

    def check_stop(self):
        """Raise KeyboardInterrupt if a stop was ever latched (called before anything is sent)."""
        if self.sigint > 0:
            raise KeyboardInterrupt

    def _on_state(self, msg):
        """A joint set (hist / sample_hist entry) is admitted only when ALL joints of the arm are fresh together: every one updated by
        THIS message, or (if a stack splits them) every receive time within JOINT_SET_MAX_SPREAD_S of the others.  Its time is the OLDEST
        constituent receive time.  A joint that stopped updating while the others keep publishing therefore yields NO sample (its cached
        value is never re-stamped as fresh), and state_age() = now - the oldest joint receive time grows."""
        now = time.monotonic()
        for n, p in zip(msg.name, msg.position):
            if n in self.names:
                v = float(p)
                if not math.isfinite(v):          # a non-finite position never counts as a fresh state
                    self.rx.pop(n, None)
                    continue
                self.pos[n] = v
                self.rx[n] = now
        if all(n in self.rx for n in self.names):
            rxs = np.array([self.rx[n] for n in self.names])
            if float(rxs.max() - rxs.min()) <= JOINT_SET_MAX_SPREAD_S:
                q = np.array([self.pos[n] for n in self.names])
                self.hist.append((rxs, q))
                if self.sample_hist is None:
                    self.sample_hist = collections.deque(maxlen=SAMPLE_HIST_LEN)
                self.sample_hist.append((float(rxs.min()), q.copy()))

    def _emit(self, name: str, data: dict):
        """Call the on_event callback; an exception in it must never stop supervision: the callback is dropped FIRST, then the
        failure is reported once through _say (which can not raise)."""
        cb = self.on_event
        if cb is None:
            return
        try:
            cb(name, data)
        except Exception as e:                    # noqa: BLE001
            self.on_event = None
            _say(f"\n!! on_event callback failed on {name!r} ({type(e).__name__}: {e}); callback dropped, supervision continues")

    def spin(self, dt: float = 0.02):
        self.exec.spin_once(timeout_sec=dt)

    def state_age(self) -> float:
        if any(n not in self.rx for n in self.names):
            return float("inf")
        return time.monotonic() - min(self.rx[n] for n in self.names)

    def q(self) -> np.ndarray:
        return np.array([self.pos[n] for n in self.names])

    def wait_state(self, timeout: float) -> np.ndarray:
        t0 = time.monotonic()
        while self.state_age() > 0.5 or not np.isfinite(self.q()).all():
            if time.monotonic() - t0 > timeout:
                miss = [n for n in self.names if n not in self.pos]
                from_pp = _load_publish_plan()
                msg = (f"no fresh /joint_states with all of {self.names} within {timeout:g} s"
                       + (f" (missing: {miss})" if miss else f" (last update {self.state_age():.1f} s ago)") + "\n"
                       + from_pp.describe_state_topics(self.node, self.args.state_topic))
                raise Abort(msg)
            self.spin()
        return self.q()

    # --- hardware health (frozen feedback), see hw_owner.py
    def _query_components(self):
        cm = getattr(self.args, "controller_manager", None)
        return HW.query_hardware(self.node, self.spin, HW_QUERY_TIMEOUT_S, f"{cm.rstrip('/')}/list_hardware_components" if cm else HW.SERVICE)

    def _hw_topics(self) -> list:
        return sorted(n for n, types in self.node.get_topic_names_and_types() if HW.HW_STATE_TYPE in types)

    def _hw_subscribe(self, topic: str):
        from igus_rebel_msgs.msg import HardwareState
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        return self.node.create_subscription(HardwareState, topic, lambda m, t=topic: self._on_hw(t, m), qos)

    def _hw_unsubscribe(self, sub):
        self.node.destroy_subscription(sub)

    def _on_hw(self, topic: str, msg):
        self._hw_probe.setdefault(topic, collections.deque(maxlen=200)).append((time.monotonic(), msg))

    def _graph_evidence(self) -> dict:
        """What the ROS graph shows about WHO offers the controller-manager service and WHO publishes the action's status topic:
        {"cm_nodes": [names] or None (API could not tell), "status_pubs": [names] or None}."""
        cm_nodes, pubs = None, None
        try:
            found = []
            for name, ns in self.node.get_node_names_and_namespaces():
                try:
                    svcs = self.node.get_service_names_and_types_by_node(name, ns)
                except Exception:                                    # noqa: BLE001 - node vanished / not queryable
                    continue
                if any(n == HW.SERVICE for n, _ in svcs):
                    found.append(f"{ns.rstrip('/')}/{name}")
            cm_nodes = found
        except Exception:                                            # noqa: BLE001
            cm_nodes = None
        try:
            pubs = [f"{p.node_namespace.rstrip('/')}/{p.node_name}"
                    for p in self.node.get_publishers_info_by_topic(self.action + "/_action/status")]
        except Exception:                                            # noqa: BLE001
            pubs = None
        return {"cm_nodes": cm_nodes, "status_pubs": pubs}

    def _check_mock_evidence(self, label: str):
        """Evidence for a mock declaration.  MORE than one controller-manager service provider, or MORE than one publisher on the
        action's status topic, is refused.  This does not PROVE that exactly one exists: an enumeration that can not tell (API
        error) or sees none (graph lag) is logged and allowed."""
        ev = self._graph_evidence()
        bad = []
        for key, what in (("cm_nodes", f"node(s) offering {HW.SERVICE}"), ("status_pubs", f"publisher(s) on {self.action}/_action/status")):
            v = ev.get(key)
            if v is None:
                _say(f"    graph evidence: could not enumerate the {what}; not treated as ambiguous")
            elif len(v) > 1:
                bad.append(f"{len(v)} {what}: {v}")
            elif not v:
                _say(f"    graph evidence: no {what} visible (graph lag?); not treated as ambiguous")
        if bad:
            raise Abort(f"{label}: mock hardware declared but the graph is ambiguous ({'; '.join(bad)}): this action may not belong "
                        "to the queried controller manager: refused, nothing sent")

    def _hw_reset(self):
        for t in list(self._hw_subs):
            try:
                self._hw_unsubscribe(self._hw_subs.pop(t))
            except Exception:                                        # noqa: BLE001
                pass
        self._hw_probe.clear()
        self.hw_topic, self._hw_selected_owner = None, None
        self.hw_msgs = collections.deque(maxlen=200)

    _hw_selected_owner = None

    def refresh_hardware(self, topic_override: str | None = None, label: str = "hardware") -> None:
        """Called before EVERY goal (and before step 1): the controller manager is queried AGAIN (nothing is cached across goals).

        Default REQUIRED.  The HardwareState health check is skipped only when BOTH the caller declared mock hardware (CLI
        --mock-hardware, never implied) AND this query shows all six joints owned by mock_components/GenericSystem (plus the
        graph evidence of _check_mock_evidence).  Declared mock but anything else, or no answer: refused (the declaration and the
        observed hardware disagree).  Without the declaration the check is always required, whatever the service says.
        When required, THE topic whose messages carry the owning component is selected (once; re-selected if the owner changed).
        Raises Abort (nothing sent)."""
        topic_override = topic_override or getattr(self.args, "hardware_state_topic", None)
        comps, err = self._query_components()
        req = HW.frozen_feedback_requirement(comps, self.names, err)
        declared = bool(getattr(self.args, "mock_hardware", False))
        if declared:
            if req["required"]:
                raise Abort(f"{label}: mock hardware was declared (--mock-hardware) but the controller manager shows: {req['detail']}; "
                            "the declaration and the observed hardware disagree: refused, nothing sent")
            self._check_mock_evidence(label)
            if not self.hw_required and self._announced_mock:
                return
            self.hw_required, self.hw_owner, self._announced_mock = False, req["owner"], True
            _say(f"hardware feedback check: NOT required: declared mock hardware (--mock-hardware) and the controller manager shows "
                 f"{req['detail']}.  (The frozen-feedback check does not apply to mock hardware.)")
            return
        self._announced_mock = False
        self.hw_required, owner = True, req["owner"]
        if owner is None:
            raise Abort(f"{label}: cannot identify the single hardware component that owns {self.names[0]}..: {req['detail']}; the "
                        f"{HW.HW_STATE_TYPE} health check is required (mock hardware was not declared) and can not be matched: "
                        "aborted, nothing sent")
        if self.hw_topic is not None and self._hw_selected_owner == owner:
            self.hw_owner = owner
            return
        self._hw_reset()
        self.hw_owner = owner
        _say(f"hardware feedback check: REQUIRED ({req['detail']}; mock hardware not declared)")
        t0 = time.monotonic()
        while time.monotonic() - t0 < HW_GRAPH_SETTLE_S:
            self.spin()
        topics = [topic_override] if topic_override else self._hw_topics()
        if not topics:
            raise Abort(f"{label}: no {HW.HW_STATE_TYPE} topic found (the driver publishes /<driver node>/hardware_state): the health "
                        "check is required for this hardware: aborted, nothing sent")
        for t in topics:
            self._hw_probe[t] = collections.deque(maxlen=200)
            self._hw_subs[t] = self._hw_subscribe(t)
        t0 = time.monotonic()
        while time.monotonic() - t0 < HW_DISCOVER_S and any(not self._hw_probe[t] for t in topics):
            self.spin()
        comp_by_topic = {t: sorted({m.component for _, m in self._hw_probe[t]}) for t in topics}
        matches = [t for t in topics if owner in comp_by_topic[t]]
        if len(matches) != 1:
            for t in topics:
                self._hw_unsubscribe(self._hw_subs.pop(t))
            what = "none" if not matches else f"{len(matches)} ({matches})"
            raise Abort(f"{label}: {what} {HW.HW_STATE_TYPE} topic(s) carry the component {owner!r} that owns {self.names[0]}..; "
                        f"found {comp_by_topic} within {HW_DISCOVER_S:g} s: aborted, nothing sent")
        sel = matches[0]
        if not topic_override:                               # a candidate that was not discoverable yet must not slip through
            late = [t for t in self._hw_topics() if t not in topics]
            for t in late:
                self._hw_probe[t] = collections.deque(maxlen=200)
                self._hw_subs[t] = self._hw_subscribe(t)
            t0 = time.monotonic()
            while late and time.monotonic() - t0 < 1.0 and any(not self._hw_probe[t] for t in late):
                self.spin()
            dup = [t for t in late if owner in {m.component for _, m in self._hw_probe[t]}]
            if dup:
                raise Abort(f"{label}: more than one {HW.HW_STATE_TYPE} topic carries the component {owner!r}: {[sel] + dup}: "
                            "aborted, nothing sent")
            topics = topics + late
        for t in topics:
            if t != sel:
                self._hw_unsubscribe(self._hw_subs.pop(t))
        self.hw_topic, self.hw_msgs, self._hw_selected_owner = sel, self._hw_probe[sel], owner
        _say(f"hardware feedback topic {sel} (component {owner!r})")

    _announced_mock = False

    def setup_hardware_health(self, topic_override: str | None = None, label: str = "hardware") -> None:
        self.refresh_hardware(topic_override, label)

    def _evaluate_window(self, t_conf: float, interval: float, joints: bool):
        """One evaluation of the observation window.  Returns (True, info) when everything required is in place and fresh, else
        (False, reason of what is still missing).  Raises Abort at once for something that can not get better (unhealthy hardware
        state, the arm moving)."""
        now = time.monotonic()
        info = {}
        missing = None
        if joints:
            ents = [e for e in self.hist if float(e[0].min()) > t_conf]
            if not ents:
                missing = "no new joint states (all six joints) after the confirmation"
            else:
                first, last = ents[0], ents[-1]
                moved = max(float(np.abs(e[1] - first[1]).max()) for e in ents)
                if moved >= math.radians(STILL_TOL_DEG):
                    raise Abort(f"the arm is not standing still: {d2(moved):.3f} deg change within the observation window "
                                f"(limit {STILL_TOL_DEG:g} deg): aborted, nothing sent")
                span = float(last[0].min()) - float(first[0].max())
                age = now - float(last[0].min())
                if span < interval:
                    missing = (f"only {len(ents)} new joint-state set(s) spanning {max(span, 0.0):.2f} s (need two refreshed sets of "
                               f"all six joints >= {interval:g} s apart)")
                elif age > JOINT_AGE_MAX_S:
                    missing = f"the newest joint state is {age:.2f} s old (limit {JOINT_AGE_MAX_S:g} s) at the evaluation"
                else:
                    info.update(q_first=first[1].copy(), q_last=last[1].copy(), n_joint=len(ents), joint_age=age)
        if self.hw_required:
            msgs = [(rx, m) for rx, m in list(self.hw_msgs) if rx > t_conf]
            own = [(rx, m) for rx, m in msgs if m.component == self.hw_owner]
            other = len(msgs) - len(own)
            for rx, m in own:
                f = HW.hardware_state_failures(m)
                if f:
                    raise Abort(f"hardware state not healthy: {'; '.join(f)}: aborted, nothing sent")
            seqs = [int(m.status_sequence) for _, m in own]
            hw_msg = (f"{len(own)} new hardware_state message(s) from {self.hw_owner!r}"
                      + (f" (+{other} from other components ignored)" if other else "") + f", status_sequence {seqs}")
            if len(own) < 2 or own[-1][0] - own[0][0] < interval or seqs[-1] <= seqs[0]:
                missing = missing or f"no proof of fresh robot data: {hw_msg} (need two, >= {interval:g} s apart, strictly increasing)"
            elif now - own[-1][0] > HW_AGE_MAX_S:
                missing = missing or f"the newest hardware_state message is {now - own[-1][0]:.2f} s old (limit {HW_AGE_MAX_S:g} s): {hw_msg}"
            else:
                info.update(n_hw=len(own), hw_age=now - own[-1][0])
        return (missing is None), (info if missing is None else missing)

    def observe_window(self, t_conf: float, window: float, interval: float, label: str, joints: bool = True) -> dict:
        """ONE observation window for everything that must hold right before a goal: it collects joint states AND (when the hardware
        check is required) hardware states received after `t_conf`, and evaluates at its END: the standstill (displacement of every
        joint sample of the window against the first sample), both newest samples recent, the status_sequence advanced, the flags
        healthy.  Returns {q_first, q_last, ...}; raises Abort (nothing sent) naming what is missing / measured."""
        deadline = time.monotonic() + window
        while True:
            self.spin()
            try:
                ok, res = self._evaluate_window(t_conf, interval, joints)
            except Abort as e:
                raise Abort(f"{label}: {e}", e.code) from None
            if ok:
                return res
            if time.monotonic() >= deadline:
                raise Abort(f"{label}: {res} within {window:g} s: aborted, nothing sent")

    def hw_health_check(self, t_conf: float, window: float, label: str) -> None:
        """Hardware-only observation (the first live reading before step 1)."""
        if self.hw_required:
            self.observe_window(t_conf, window, STILL_INTERVAL_S, label, joints=False)

    def _hw_watch(self, t_ref: float):
        """While a goal runs and the check is required: why to cancel now (or None).  Only messages of the OWNING component count.
        Thresholds (HW_SILENCE_S, HW_SEQ_STAGNATION_S etc.) are chosen from the driver tiers (STATUS age 200 ms stale / 400 ms
        hold / 1000 ms latch, topic at 10 Hz) and are NOT yet validated for delivery jitter on the real cell."""
        if not self.hw_required:
            return None
        own = [(rx, m) for rx, m in list(self.hw_msgs) if m.component == self.hw_owner]
        last_rx = max(own[-1][0] if own else t_ref, t_ref)
        if time.monotonic() - last_rx > HW_SILENCE_S:
            return f"no hardware_state message from {self.hw_owner!r} for > {HW_SILENCE_S:g} s (robot data can not be trusted)"
        if own:
            f = HW.hardware_state_run_failures(own[-1][1])
            if f:
                return f"hardware state: {'; '.join(f)}"
        since = [x for x in own if x[0] >= t_ref]
        if len(since) >= 2:
            a, b = since[-2][1], since[-1][1]
            if not a.status_fresh and not b.status_fresh:
                return "hardware state: status_fresh=false in two consecutive messages (robot data stale)"
        if since:
            # Elapsed-time stagnation, NOT an adjacent-duplicate rule: the driver publishes every 100 ms and additionally on flag
            # changes while sampling the STATUS snapshot separately, so two publications may legitimately carry the same sequence.
            best, last_adv = int(since[0][1].status_sequence), since[0][0]
            for rx, m in since[1:]:
                if int(m.status_sequence) > best:
                    best, last_adv = int(m.status_sequence), rx
            if time.monotonic() - last_adv > HW_SEQ_STAGNATION_S:
                return (f"hardware state: status_sequence stuck at {best} for > {HW_SEQ_STAGNATION_S:g} s (robot data frozen)")
        return None

    # --- goal handling
    def _feedback(self, fb_msg):
        e = list(fb_msg.feedback.error.positions)
        if len(e) == len(self.names):
            a = np.abs(np.asarray(e))
            self.fb = (time.monotonic(), float(a.max()), int(a.argmax()))

    def _build_goal(self, tt, pos, vel):
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectoryPoint
        goal = self.FJT.Goal()
        goal.trajectory.joint_names = list(self.names)
        for t, p, v in zip(tt, pos, vel):
            pt = JointTrajectoryPoint()
            pt.positions = [float(x) for x in p]
            pt.velocities = [float(x) for x in v]
            sec = int(math.floor(t))
            ns = int(round((t - sec) * 1e9))
            if ns >= 1_000_000_000:
                sec, ns = sec + 1, ns - 1_000_000_000
            pt.time_from_start = Duration(sec=sec, nanosec=ns)
            goal.trajectory.points.append(pt)
        return goal

    # --- thin ROS wrappers (replaced by fakes in the unit tests)
    def _new_goal_uuid(self):
        import uuid as _uuid
        from unique_identifier_msgs.msg import UUID
        u = _uuid.uuid4()
        return UUID(uuid=list(u.bytes)), str(u)

    def _send_goal(self, goal, goal_uuid):
        return self.client.send_goal_async(goal, feedback_callback=self._feedback, goal_uuid=goal_uuid)

    def _cancel_by_uuid(self, goal_uuid):
        """Cancel request for exactly this goal id (CancelGoal with our UUID and a zero stamp: not a cancel-all)."""
        from action_msgs.srv import CancelGoal
        if self._cancel_client is None:
            self._cancel_client = self.node.create_client(CancelGoal, self.action + "/_action/cancel_goal")
        req = CancelGoal.Request()
        req.goal_info.goal_id = goal_uuid
        return self._cancel_client.call_async(req)

    def _cancel_unknown(self, label: str, goal_uuid, uuid_text: str, fut) -> str:
        """The fate of a possibly transmitted goal is unknown (no acknowledgement): cancel exactly that goal id, repeatedly, while
        spinning, for self.unknown_cancel_s (UNKNOWN_CANCEL_S = 15 s: three times the acknowledgement wait, so a request that
        is merely delayed in the network/executor is still caught; bounded so the terminal is not blocked for ever); if the
        acknowledgement arrives late also cancel through the handle.  EXCEPTION-SAFE: every step is guarded, problems are
        collected (stored up to 30, all counted; they do not end the retry window early), and the returned message (for the
        FAILED abort) is produced.  Limit: a BaseException raised inside the retry loop ends the retries (the message is still
        built and the failure Abort still leaves run_goal).

        LIMIT: a goal id the server does not know yet answers code 2 and cancels nothing.  A goal the controller accepts AFTER the
        window will run: E-STOP if the arm moves."""
        problems, n_problems = [], [0]
        codes, calls, handle_fut, late, n_req = [], [], None, False, 0

        def problem(text):
            n_problems[0] += 1
            if len(problems) < 30:
                problems.append(text)
        t_start = time.monotonic()
        _say(f"\n*** [{label}] goal acknowledgement unknown: cancelling goal {uuid_text} by its id on "
             f"{self.action}/_action/cancel_goal for up to {self.unknown_cancel_s:g} s")
        last = -1.0
        try:
            while time.monotonic() - t_start < self.unknown_cancel_s:
                now = time.monotonic()
                n0 = n_problems[0]
                if now - last >= 0.5:
                    last = now
                    try:
                        calls.append(self._cancel_by_uuid(goal_uuid))
                        n_req += 1
                    except Exception as e:                       # noqa: BLE001
                        problem(f"cancel request failed: {e!r}")
                try:
                    self.spin()
                except Exception as e:                           # noqa: BLE001
                    problem(f"spin failed: {e!r}")
                    time.sleep(0.05)
                try:
                    if handle_fut is None and fut is not None and fut.done() and fut.exception() is None:
                        gh = fut.result()
                        if gh.accepted:
                            late = True
                            self.handle = gh
                            handle_fut = gh.cancel_goal_async()
                            self.cancel_attempted = True
                            _say("    the acknowledgement arrived late: goal ACCEPTED, cancelling through its handle too")
                            try:
                                self.result_future = gh.get_result_async()
                            except Exception as e:               # noqa: BLE001
                                problem(f"get_result_async failed: {e!r}")
                except Exception as e:                           # noqa: BLE001
                    problem(f"late-acceptance handling failed: {e!r}")
                    handle_fut = handle_fut or object()          # do not retry a failing step every spin
                try:
                    for c in list(calls):
                        if c.done():
                            calls.remove(c)
                            codes.append(c.result().return_code if c.exception() is None else f"error {c.exception()}")
                except Exception as e:                           # noqa: BLE001
                    problem(f"reading cancel replies failed: {e!r}")
                if n_problems[0] > n0:
                    time.sleep(0.02)                             # a persistently failing step must not spin hot
        except BaseException as e:                               # noqa: BLE001 - incl. KeyboardInterrupt: still produce the message
            problem(f"recovery interrupted: {type(e).__name__}: {e}")
        try:
            for c in calls:
                if c.done() and c.exception() is None:
                    codes.append(c.result().return_code)
            if handle_fut is not None and hasattr(handle_fut, "done") and handle_fut.done() and handle_fut.exception() is None:
                codes.append(f"handle:{handle_fut.result().return_code}")
            _say(f"    cancel return codes {codes} (0 = accepted, 2 = goal id unknown to the server, 3 = already terminated)")
        except Exception as e:                                   # noqa: BLE001
            problem(f"summarising replies failed: {e!r}")
        sres = None
        try:
            sres = self.verify_standstill(label, t_start)
        except BaseException as e:                               # noqa: BLE001
            problem(f"standstill verification failed: {type(e).__name__}: {e}")
        self.last_standstill = sres
        if sres is None:
            stand = "standstill NOT verified (verification failed)"
        elif sres["standstill_verified"]:
            stand = f"standstill verified {sres['time_to_standstill_s']:.1f} s after the cancel"
        else:
            stand = f"standstill NOT verified ({sres['standstill_detail']})"
        elapsed = time.monotonic() - t_start
        return (f"{label}: goal acceptance unknown: cancel sent for goal {uuid_text}, {n_req} request(s) over {elapsed:.0f} s, return "
                f"code(s) {codes}" + (" (the goal was accepted late and cancelled through its handle too)" if late else "")
                + f" Arm: {stand}."
                + f"  What is NOT known: whether the controller executed it.  A goal id unknown to the server cancels nothing: if the "
                  f"controller accepts the goal after these {elapsed:.0f} s it WILL run.  If the arm moves, hit the E-STOP."
                + (f"  Problems during recovery ({n_problems[0]}): {'; '.join(problems)}" if problems else ""))

    # --- gate hooks (see run_goal)
    def _gate(self, hooks, name: str, label: str, *a) -> None:
        """Call hooks.<name>(run, label, *a) if present.  Abort passes through; any other exception becomes Abort(EXIT_REFUSED)
        (nothing is sent)."""
        fn = getattr(hooks, name, None) if hooks is not None else None
        if fn is None:
            return
        try:
            fn(self, label, *a)
        except Abort:
            raise
        except Exception as e:                               # noqa: BLE001
            raise Abort(f"{label}: the {name} hook failed ({type(e).__name__}: {e}): nothing sent", EXIT_REFUSED) from e

    def _tick(self, hooks, label: str, uuid_text: str, el: float, phase: str):
        """hooks.tick(...) -> a cancel reason (str) or None.  Called from the loop itself, never from another thread.  An exception
        is itself a cancel reason."""
        fn = getattr(hooks, "tick", None) if hooks is not None else None
        if fn is None:
            return None
        try:
            r = fn(self, label, uuid_text, el, phase)
        except Exception as e:                               # noqa: BLE001
            return f"supervision hook failed ({type(e).__name__}: {e})"
        if not r:
            return None
        return r if isinstance(r, str) else f"supervision hook returned {r!r}"

    def _before_send(self, hooks, label: str, uuid_text: str):
        """hooks.before_send(...) -> a reason (str) not to send, or None.  An exception is itself a reason."""
        fn = getattr(hooks, "before_send", None) if hooks is not None else None
        if fn is None:
            return None
        try:
            r = fn(self, label, uuid_text)
        except Exception as e:                               # noqa: BLE001
            return f"the before_send hook failed ({type(e).__name__}: {e})"
        return None if not r else (r if isinstance(r, str) else f"before_send hook returned {r!r}")

    def _release(self, hooks, label: str, st: dict, res) -> None:
        fn = getattr(hooks, "released", None) if hooks is not None else None
        if fn is None:
            return
        try:
            fn(self, label, st.get("goal_uuid"), res)
        except Exception as e:                               # noqa: BLE001
            _say(f"\n!! released hook failed ({type(e).__name__}: {e}); ignored")

    def _verify_after_stop(self, label: str, st: dict) -> dict:
        """verify_standstill() after this goal's stop request; never raises; the fields go into st (once per goal)."""
        if "standstill_verified" in st:
            return st
        t_stop = (self.cancel_info or {}).get("t_request") or time.monotonic()
        try:
            r = self.verify_standstill(label, t_stop)
        except Exception as e:                               # noqa: BLE001
            r = dict(STANDSTILL_NA, standstill_verified=False, standstill_detail=f"verification failed ({type(e).__name__}: {e})")
        st.update(r)
        return st

    def run_goal(self, label: str, tt, pos, vel, pre_send=None, hooks=None) -> dict:
        """Build, check, send and supervise one goal.  Returns dict(status, code, text, reason, cancel_confirmed, terminal_status,
        goal_uuid, sent, acceptance_known, worst_err_deg, worst_plan_dev_deg + the standstill fields of verify_standstill).
        reason = None when the controller finished it on its own, else why this script cancelled it.
        anomaly = None, or why a SUCCEEDED result is not trusted (the arm is not where the plan ends: finish_goal -> FAILED).

        ORDER: build the goal message -> generate the goal id -> hooks.check_path (slow, may raise Abort) -> pre_send() (the final
        pose / hardware check of execute(); it may raise) -> hooks.acquire (fast, may raise Abort; from here on hooks.released is
        called exactly once, on every path, AFTER the standstill verification) -> send deadline (SEND_DEADLINE_S since acquire
        returned, else Abort(EXIT_REFUSED), not sent) -> stop-latch check -> send -> latch check again; nothing else sits between
        the final check and the send.  A latched stop is also checked before each hook call.  An exception of check_path / acquire
        that is not an Abort becomes Abort(EXIT_REFUSED).  A stop latched at any time (self.sigint > 0) means: a goal not yet sent
        is never sent; a goal sent is cancelled as soon as it has a handle, BEFORE get_result_async() and before any callback.
        What Python can not close: a signal delivered inside the send call itself (or between the last latch check and the send):
        the handler only counts, the goal is transmitted, and it is cancelled as soon as its handle exists.

        hooks.tick(run, label, uuid, el_s, phase) runs in the acknowledgement wait ("accept") and in the supervision loop ("run"),
        directly after spin(); a returned reason cancels the goal (during the acknowledgement wait as soon as the goal has a handle).
        hooks.before_send(run, label, uuid) -> reason | None is called ONCE after a successful acquire, directly before the send: a
        returned reason (or an exception) means Abort(EXIT_REFUSED), the goal is not sent (a lease revoked since the acquire).

        A cancel is CONFIRMED only by a successfully decoded action result with status 4, 5 or 6 (see cancel()).  After every goal
        that ended with a cancel / stop reason the standstill is VERIFIED (verify_standstill) before run_goal returns.

        A goal that is possibly transmitted (from the moment the send call is entered) but whose acknowledgement never arrives (or
        whose acknowledgement handling raises) is cancelled by its own id, repeatedly, and the run ends with Abort(EXIT_FAILED);
        see _cancel_unknown.  A goal answered "rejected" needs no cancel."""
        st = {"acquired": False, "sent": False, "acceptance_known": False, "goal_uuid": None}
        self.goal_info = st                                  # also readable by the hooks (run.goal_info) when res is None
        res = None
        try:
            res = self._run_goal(label, tt, pos, vel, pre_send, hooks, st)
            return res
        finally:
            if st["acquired"]:
                self._release(hooks, label, st, res)

    def _run_goal(self, label: str, tt, pos, vel, pre_send, hooks, st: dict) -> dict:
        args = self.args
        total = float(tt[-1])
        goal = self._build_goal(tt, pos, vel)
        goal_uuid, uuid_text = self._new_goal_uuid()
        st["goal_uuid"] = uuid_text
        plan = (np.asarray(tt, float), np.asarray(pos, float), np.asarray(vel, float))
        max_dev = math.radians(float(getattr(args, "max_plan_dev_deg", 5.0)))
        self.fb = None
        self.goal_pending = True
        self.done = False
        self.cancel_attempted = False
        self.cancel_info = None
        self.result_future = None
        self.last_standstill = None
        reason = None
        sent, acc_known = False, False
        fut = None
        tick_reason = None
        worst_dev = 0.0
        t_acq = None

        def result(out: dict) -> dict:
            out.update(goal_uuid=uuid_text, sent=sent, acceptance_known=acc_known)
            st.update(sent=sent, acceptance_known=acc_known)
            for k, v in STANDSTILL_NA.items():
                out.setdefault(k, st.get(k, v))
            return out

        def not_sent(why: str) -> dict:
            _say(f"[{label}] stop requested before the goal was sent: NOT sent")
            self.done = True
            return result({"reason": why, "worst_err_deg": 0.0, "worst_plan_dev_deg": 0.0, "status": None, "code": None,
                           "text": "goal not sent", "cancel_confirmed": None, "terminal_status": None})
        try:
            if self.sigint > 0 and hooks is not None:
                return not_sent("Ctrl-C / signal (before the goal was sent)")
            self._gate(hooks, "check_path", label, uuid_text, tt, pos, vel)
            if pre_send is not None:
                pre_send()
            if self.sigint > 0 and getattr(hooks, "acquire", None) is not None:
                return not_sent("Ctrl-C / signal (before the goal was sent)")
            if getattr(hooks, "acquire", None) is not None:
                self._gate(hooks, "acquire", label, uuid_text)
                st["acquired"] = True
                t_acq = time.monotonic()
            # ---- last statements before the send
            if t_acq is not None and time.monotonic() - t_acq > SEND_DEADLINE_S:
                raise Abort(f"{label}: {time.monotonic() - t_acq:.2f} s passed between the lease acquire and the send "
                            f"(> {SEND_DEADLINE_S:g} s): goal not sent", EXIT_REFUSED)
            if self.sigint > 0:                              # stop already latched: the goal is not sent at all
                return not_sent("Ctrl-C / signal (before the goal was sent)")
            if t_acq is not None:                            # a lease revoked between the acquire and now: not sent (non-blocking hook)
                tk0 = self._before_send(hooks, label, uuid_text)
                if tk0:
                    raise Abort(f"{label}: {tk0}: goal not sent", EXIT_REFUSED)
            try:
                sent = True                                  # possibly transmitted from the moment the call is entered
                st["sent"] = True
                self.goals_started += 1
                fut = self._send_goal(goal, goal_uuid)
                if self.sigint > 0:
                    _say(f"[{label}] stop latched while the goal was being sent: it will be cancelled as soon as it has a handle")
                t0 = time.monotonic()
                while not fut.done() and time.monotonic() - t0 < self.accept_timeout_s:
                    self.spin()
                    tk = self._tick(hooks, label, uuid_text, time.monotonic() - t0, "accept")
                    if tk and tick_reason is None:
                        tick_reason = tk                     # remembered: the goal is cancelled as soon as it has a handle
                if not fut.done():
                    raise TimeoutError(f"no acknowledgement within {self.accept_timeout_s:g} s")
                gh = fut.result()                            # may raise: then the fate is unknown as well
                acc_known = True
                st["acceptance_known"] = True
            except BaseException as e:                       # noqa: BLE001 - includes KeyboardInterrupt: never leave a goal behind
                if sent and not acc_known:
                    try:
                        msg = self._cancel_unknown(label, goal_uuid, uuid_text, fut)
                    except BaseException as e2:              # noqa: BLE001 - the Abort below leaves even if recovery fails
                        msg = (f"{label}: goal acceptance unknown: cancel by id for goal {uuid_text} FAILED ({type(e2).__name__}: "
                               f"{e2}).  The controller may be executing it: hit the E-STOP.")
                    if self.last_standstill is not None:
                        st.update(self.last_standstill)
                    raise Abort(msg + f"  ({type(e).__name__}: {e})", EXIT_FAILED) from e
                raise
            if not gh.accepted:                              # answered "rejected": nothing is running, no cancel needed
                raise Abort(f"{label}: goal not accepted by {self.action} "
                            "(controller inactive? `ros2 control list_controllers`)", EXIT_FAILED)
            self.handle = gh
            t_acc = time.monotonic()
            last_print, worst = 0.0, 0.0
            dev_since, dev_info = None, (0.0, 0)
            if self.sigint > 0 or tick_reason:               # stop before the acknowledgement: cancel BEFORE anything else
                reason = "Ctrl-C / signal" if self.sigint > 0 else tick_reason
                self.cancel(reason)
            else:
                try:
                    self.result_future = self.handle.get_result_async()
                except Exception as e:                       # noqa: BLE001
                    self.cancel("cannot get the result future, supervision impossible")
                    self._verify_after_stop(label, st)
                    raise Abort(f"{label}: get_result_async failed after the goal was accepted ({type(e).__name__}: {e}); the goal "
                                f"was cancelled (confirmed: {(self.cancel_info or {}).get('cancel_confirmed')}; standstill "
                                f"verified: {st.get('standstill_verified')}).  If the arm moves, "
                                "hit the E-STOP.", EXIT_FAILED) from e
                _say(f"[{label}] goal accepted, {total:.1f} s.  Ctrl-C cancels the goal (a cancel counts as confirmed only when the "
                     "controller reports the result).")
                self._emit("goal", {"label": label, "tt": tt, "pos": pos, "vel": vel, "total": total, "goal_uuid": uuid_text,
                                    "sent": True})
                if self.result_future.done() and self.sigint > 0:
                    reason = "Ctrl-C / signal"              # already finished but a stop is latched: reported as stopped
                    if self._terminal_status() is None:      # ... and the result can not be read: not a confirmation, cancel
                        self.cancel(reason)
                while reason is None and not self.result_future.done():
                    if self.sigint > 0:                      # latch: also a stop that arrived while a callback ran
                        reason = "Ctrl-C / signal"
                        self.cancel(reason)
                        break
                    self.spin()
                    tk = self._tick(hooks, label, uuid_text, time.monotonic() - t_acc, "run")
                    now_m = time.monotonic()
                    el = now_m - t_acc
                    if self.fb is not None:
                        worst = max(worst, self.fb[1])
                    fresh = self.state_age() < 0.5
                    dev = None
                    if fresh:                                # the engine's OWN plan vs the live joints (see the module docstring)
                        dev, dj = plan_deviation(plan[0], plan[1], plan[2], self.q(), el)
                        worst_dev = max(worst_dev, dev)
                        if dev > max_dev:
                            dev_since = now_m if dev_since is None else dev_since
                            dev_info = (dev, dj)
                        else:
                            dev_since = None
                    if self.on_event is not None and fresh:
                        self._emit("sample", {"label": label, "t": el, "total": total, "q": self.q(),
                                              "track_err_rad": None if self.fb is None else self.fb[1], "plan_dev_rad": dev})
                    hw = self._hw_watch(t_acc)
                    if self.sigint > 0:
                        reason = "Ctrl-C / signal"
                    elif hw:
                        reason = hw
                    elif tk:
                        reason = tk
                    elif dev_since is not None and now_m - dev_since >= PLAN_DEV_HOLD_S:
                        reason = (f"the arm left the commanded path by {d2(dev_info[0]):.1f} deg (joint{dev_info[1] + 1}) > "
                                  f"--max-plan-dev-deg {d2(max_dev):g}: another command source may have replaced the trajectory")
                    elif self.state_age() > args.stale_cancel_s:
                        reason = f"/joint_states stale {self.state_age():.2f} s > {args.stale_cancel_s:g} s"
                    elif self.fb is not None and math.degrees(self.fb[1]) > args.max_track_err_deg:
                        reason = (f"tracking error {d2(self.fb[1]):.1f} deg (joint{self.fb[2] + 1}) > --max-track-err-deg "
                                  f"{args.max_track_err_deg:g}")
                    elif el > 1.5 and (self.fb is None or time.monotonic() - self.fb[0] > 1.0):
                        reason = "no action feedback for > 1 s (tracking can not be supervised)"
                    elif el > total + 3.0 + 10.0:
                        reason = f"no result {el - total:.0f} s after the end of the trajectory"
                    if reason:
                        self.cancel(reason)
                        break
                    if el - last_print >= 1.0:
                        cur = "-" if self.fb is None else f"{d2(self.fb[1]):5.2f}"
                        _say(f"[{label}] t={min(el, total):6.1f}/{total:.1f} s  tracking err now {cur} deg  worst {d2(worst):5.2f} deg"
                             f"  plan dev {d2(worst_dev):5.2f} deg  state age {self.state_age() * 1000:3.0f} ms")
                        last_print = el
            if reason is not None:
                self._verify_after_stop(label, st)           # BEFORE the result is read: the arm must be seen at rest
            rf = self.result_future
            res = None
            if rf is not None and rf.done():
                try:
                    res = rf.result()
                    res.status, res.result.error_code, res.result.error_string      # decodable?
                except Exception:                            # noqa: BLE001
                    res = None
            stt = self._terminal_status()
            out = {"reason": reason, "worst_err_deg": d2(worst), "worst_plan_dev_deg": d2(worst_dev), "cancel_confirmed": None,
                   "terminal_status": stt}
            if reason is not None:
                out["cancel_confirmed"] = bool(self.cancel_info["cancel_confirmed"]) if self.cancel_info is not None else stt is not None
                out["cancel_says_terminal"] = bool((self.cancel_info or {}).get("says_terminal"))
            if res is None:
                out.update(status=None, code=None, text="result unreadable" if (rf is not None and rf.done()) else "no result received")
            else:
                out.update(status=res.status, code=res.result.error_code, text=res.result.error_string)
            self.done = stt is not None
            out["anomaly"] = None
            if reason is None and out.get("status") == 4 and out.get("code") == 0:
                # A foreign one-point trajectory (hold) REPLACES the running one and the goal then SUCCEEDS at once (mock, 2026-11-11):
                # a success is only a success when the arm is where THIS plan ends.
                if self.state_age() >= 0.5:
                    out["anomaly"] = "the controller reports SUCCEEDED but there is no fresh joint state to check the final pose"
                else:
                    end_dev = float(np.abs(self.q() - plan[1][-1]).max())
                    if end_dev > max_dev:
                        out["anomaly"] = (f"the controller reports SUCCEEDED but the arm is {d2(end_dev):.1f} deg from the end of "
                                          f"the plan (> --max-plan-dev-deg {d2(max_dev):g}; the goal ended {time.monotonic() - t_acc:.1f} s "
                                          f"after acceptance, plan {total:.1f} s): another command source may have replaced the trajectory")
            return result(out)
        finally:
            unwinding = sys.exc_info()[0] is not None
            if self.handle is not None and not self.done and (not self.cancel_attempted or unwinding):
                try:
                    self.cancel("exit path (exception)")      # any exception path must not leave the goal running
                except BaseException as e:                   # noqa: BLE001
                    _say(f"\n!! cancel on the exit path failed: {type(e).__name__}: {e}: hit the E-STOP if the arm moves")
                self._verify_after_stop(label, st)
            self.goal_pending = False
            self.handle = None

    def _terminal_status(self):
        """The goal's terminal status (4 SUCCEEDED / 5 CANCELED / 6 ABORTED) if and only if the result future is done AND its result
        decodes and its status field is one of those three (the status value is validated here); otherwise None (a done future whose result raises, or any other status, is no evidence)."""
        rf = self.result_future
        try:
            if rf is None or not rf.done():
                return None
            st = int(rf.result().status)
        except Exception:                                    # noqa: BLE001
            return None
        return st if st in (4, 5, 6) else None

    def cancel(self, reason: str, wait_s: float = 3.0) -> dict:
        """Cancel the current goal through its handle.  Never raises.  The cancel REQUEST is the first action (before any output);
        self.cancel_attempted is set only once a request was actually sent (the run_goal exit path retries otherwise).  Returns and
        stores in self.cancel_info {cancel_confirmed, return_code, terminal_status, request_sent}.

        CONFIRMED only by a successfully decoded action result with status 4, 5 or 6 within wait_s: the cancel response alone, a
        done result future that does not decode, or any other status are NOT confirmation.  The outcome is worded by status
        (5 canceled / 4 the trajectory had finished first / 6 aborted by the controller); what the arm then does is what verify_standstill
        measures, not something this method claims."""
        info = {"cancel_confirmed": False, "return_code": None, "terminal_status": None, "request_sent": False,
                "t_request": time.monotonic()}
        self.cancel_info = info
        h = self.handle
        if h is None:
            return info
        fut, err = None, None
        try:
            seen = self.sigint
            fut = h.cancel_goal_async()                      # FIRST action
            self.cancel_attempted = True
            info["request_sent"] = True
        except BaseException as e:                           # noqa: BLE001
            err = e
        _say(f"\n*** CANCEL requested: {reason}.  (Not confirmed yet.)")
        if err is not None:
            _say(f"    the cancel request could NOT be sent ({type(err).__name__}: {err})")
        try:
            if info["request_sent"]:
                if self.result_future is None:
                    try:
                        self.result_future = h.get_result_async()
                    except Exception as e:                   # noqa: BLE001
                        _say(f"    could not get the result future ({type(e).__name__}: {e}): termination can not be observed")
                t0 = time.monotonic()

                def limit():
                    """3 s; 10 s when the cancel answer itself says the goal is already terminal (ERROR_GOAL_TERMINATED = 3): the
                    result must follow, keep spinning for it."""
                    try:
                        if fut.done() and fut.exception() is None and int(fut.result().return_code) == 3:
                            return max(wait_s, CANCEL_TERMINATED_WAIT_S)
                    except Exception:                        # noqa: BLE001
                        pass
                    return wait_s
                while time.monotonic() - t0 < limit() and not (fut.done() and self._terminal_status() is not None):
                    self.spin()
                    if self.sigint > seen:                   # another signal: send again, do not wait as long
                        seen = self.sigint
                        try:
                            h.cancel_goal_async()
                        except Exception:                    # noqa: BLE001
                            pass
                        t0 = max(t0, time.monotonic() - (wait_s - 1.0))
        except BaseException as e:                           # noqa: BLE001
            _say(f"    error while cancelling ({type(e).__name__}: {e}); continuing with the cleanup")
        try:
            if fut is not None and fut.done() and fut.exception() is None:
                info["return_code"] = int(fut.result().return_code)
                _say(f"    cancel request answered: return_code={info['return_code']} (0 = accepted)")
            elif info["request_sent"]:
                _say(f"    NO cancel response within {wait_s:g} s")
            st = self._terminal_status()
            info["terminal_status"] = st
            if st is not None:
                info["cancel_confirmed"] = True
                self.done = True
                what = {5: "the controller reports the goal CANCELED",
                        4: "the trajectory had already FINISHED (SUCCEEDED) before the cancel took effect",
                        6: "the controller ABORTED the goal"}[st]
                _say(f"    goal terminal, status {GOAL_STATUS.get(st, st)}: {what}.  (What the arm does now: see the measurement below.)")
            elif info["return_code"] == 3:
                info["says_terminal"] = True
                _say(f"    !!! the controller says the goal had ALREADY ENDED (cancel answered ERROR_GOAL_TERMINATED) but its result did not "
                     f"arrive within {limit():g} s: not a decoded result, so the cancel is NOT confirmed.  Check the arm (the standstill "
                     "measurement follows); E-STOP if it moves")
            else:
                rf = self.result_future
                unreadable = rf is not None and rf.done()
                _say(f"    !!! cancel NOT confirmed: "
                     + ("the result arrived but can not be decoded / has no terminal status" if unreadable else
                        f"no terminal result {wait_s:g} s after the request") + ": HIT THE E-STOP if the arm is moving")
        except BaseException as e:                           # noqa: BLE001
            _say(f"    error while evaluating the cancel ({type(e).__name__}: {e})")
        return info

    def _standstill_now(self, t_stop: float, window_s: float, tol_rad: float) -> dict:
        """One evaluation of the standstill proof (standstill_eval over every sample since t_stop, plus the driver health when it
        is required)."""
        now = time.monotonic()
        items = []
        for ent in reversed(self.sample_hist or ()):          # newest first: back to the last sample before the stop
            items.append(ent)
            if ent[0] < t_stop:
                break
        items.reverse()
        if items:
            T, Q = np.array([e[0] for e in items]), np.array([e[1] for e in items])
        else:
            T, Q = np.zeros(0), np.zeros((0, 6))
        out = standstill_eval(T, Q, t_stop, now, window_s, tol_rad)
        if out["standstill_verified"] and self.hw_required:
            w0 = float(T[-1]) - window_s
            own = [(rx, m) for rx, m in list(self.hw_msgs) if rx >= w0 and m.component == self.hw_owner]
            f = HW.feedback_window_failures(own, now, HW_AGE_MAX_S)
            if f:
                out["standstill_verified"], out["time_to_standstill_s"] = False, None
                out["standstill_detail"] = ("the joints are still, but the robot feedback is not proven live: " + "; ".join(f)
                                            + " (a frozen /joint_states with fresh stamps is not standstill)")
        return out

    def verify_standstill(self, label: str, t_stop: float, timeout_s: float | None = None, window_s: float | None = None,
                          tol_deg: float | None = None) -> dict:
        """After a stop / cancel request at t_stop (time.monotonic()): wait up to timeout_s (STANDSTILL_TIMEOUT_S, counted from the
        call) for a VERIFIED standstill (see standstill_eval: every joint-state sample since t_stop, a trailing window of window_s
        with >= 5 samples and every joint within tol_deg peak-to-peak over ALL of its samples; when the driver health check is
        required also the owner's HardwareState messages of the window trustworthy with an advancing status_sequence).  Returns
        the fields standstill_verified, time_to_standstill_s, max_excursion_deg, travel_after_stop_deg, still_window_s,
        standstill_detail and prints them.  Signals only count (run_goal runs with goal_pending / finish_goal with hold_signals)."""
        timeout_s = STANDSTILL_TIMEOUT_S if timeout_s is None else timeout_s
        window_s = STANDSTILL_WINDOW_S if window_s is None else window_s
        tol_rad = math.radians(STILL_TOL_DEG if tol_deg is None else tol_deg)
        t0 = time.monotonic()
        out = None
        while True:
            try:
                self.spin()
            except Exception:                                # noqa: BLE001
                time.sleep(0.02)
            out = self._standstill_now(t_stop, window_s, tol_rad)
            if out["standstill_verified"] or time.monotonic() - t0 >= timeout_s:
                break
        if out["standstill_verified"]:
            _say(f"    standstill VERIFIED {out['time_to_standstill_s']:.2f} s after the stop (still window {out['still_window_s']:.2f} s "
                 f"within {d2(tol_rad):g} deg); max excursion {out['max_excursion_deg']:.2f} deg, travel after the stop "
                 f"{out['travel_after_stop_deg']:.2f} deg")
        else:
            _say(f"    standstill NOT VERIFIED within {timeout_s:g} s: {out['standstill_detail']}; max excursion "
                 f"{'?' if out['max_excursion_deg'] is None else format(out['max_excursion_deg'], '.2f')} deg")
        return out

    def shutdown(self):
        try:
            for s, h in (self._old_handlers or {}).items():       # restore the handlers that were installed before us
                try:
                    signal.signal(s, h)
                except (ValueError, TypeError, OSError):
                    pass
            self.exec.shutdown()
            self.node.destroy_node()
            self.rclpy.shutdown()
        except Exception:                                    # noqa: BLE001
            pass


def _load_publish_plan():
    spec = importlib.util.spec_from_file_location("lid_open_publish_plan", PUBLISH_PLAN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                              # top level: std imports and constants only
    return mod


def read_live_state(args, names: list[str], wait: float) -> tuple[np.ndarray | None, str]:
    """Dry-run helper: one passive look at /joint_states.  (None, reason) if unavailable."""
    try:
        import rclpy  # noqa: F401
    except ImportError:
        return None, "rclpy not available: source the ROS environment"
    r = None
    try:
        r = Runner(args, names, "unused")
        t0 = time.monotonic()
        while r.state_age() > 0.5 and time.monotonic() - t0 < wait:
            r.spin()
        if r.state_age() > 0.5:
            return None, f"no /joint_states with {names[0]}.. within {wait:g} s on ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '(unset)')}"
        return r.q(), "live"
    except Exception as e:                                    # noqa: BLE001
        return None, f"live state unavailable ({e})"
    finally:
        if r is not None:
            r.shutdown()


def confirm_text(prompt: str, want: str) -> None:
    try:
        ans = input(prompt).strip().lower()
    except EOFError:
        raise Abort("end of input: aborted, nothing sent")
    if ans != want:
        raise Abort("not confirmed: aborted, nothing sent")


class TtyConfirmer:
    """The CLI confirmations: typed `yes`, then Enter before the approach and Enter before the replay."""

    def confirm_start(self, ctx: dict) -> None:
        confirm_text("E-stop in hand, workspace clear, box placed as in the recording, no other controller user?  Type 'yes': ", "yes")

    def confirm_approach(self, ctx: dict) -> None:
        confirm_enter("Enter = start the APPROACH, Ctrl-C = quit: ")

    def confirm_replay(self, ctx: dict) -> None:
        confirm_enter("Enter = start the REPLAY, Ctrl-C = quit: ")


def confirm_pose(run, label: str, ref: np.ndarray, tol_rad: float, what: str) -> np.ndarray:
    """Last look before a goal, called as run_goal's pre_send hook (after the goal message is built and its id generated,
    immediately before the stop-latch check and the send), i.e. immediately after the operator's confirmation.

    ONE observation window (Runner.observe_window): joint states and, when required, hardware states received after the
    confirmation are collected together and evaluated at the END, so motion or a stall during the hardware wait is seen.
      * hardware declaration / requirement: the controller manager is queried AGAIN now (Runner.refresh_hardware);
      * two refreshed sets of all six joints (per-joint updates are accepted as long as every joint was updated after the
        confirmation), >= STILL_INTERVAL_S apart, the newest at most JOINT_AGE_MAX_S old at the evaluation;
      * STANDSTILL TEST (what it is and is not): every joint sample of the window must stay within STILL_TOL_DEG of the FIRST
        sample of the window.  It is a bound on displacement within the window, NOT a proof of zero velocity (a joint moving
        slower than the bound over the window passes);
      * the pose (the LAST sample) must be within tol_rad of the expected pose;
      * hardware health (frozen feedback, see hw_owner.py): only the owning component's messages count; the newest at most
        HW_AGE_MAX_S old, status_sequence strictly increased, every flag healthy.
    Raises Abort (nothing sent) naming the measured values."""
    run.check_stop()
    t_conf = time.monotonic()
    run.refresh_hardware(None, label)
    out = run.observe_window(t_conf, PRE_GOAL_STATE_WAIT_S, STILL_INTERVAL_S, label)
    q2 = np.asarray(out["q_last"], float)
    if not np.isfinite(q2).all():
        raise Abort(f"{label}: joint state is not finite {[round(d2(x), 2) for x in q2]}: aborted, nothing sent")
    dist = float(np.abs(q2 - ref).max())
    if dist > tol_rad:
        raise Abort(f"{label}: {what}: the arm is {d2(dist):.2f} deg from the expected pose (limit {d2(tol_rad):g} deg) "
                    f"after the confirmation, live {[round(d2(x), 2) for x in q2]} deg: aborted, nothing sent")
    run.check_stop()
    return q2


def _ask(confirm, step: str, ctx: dict) -> None:
    """Ask one confirmation.  A confirmer declines by returning False or by raising Abort: nothing is sent."""
    ok = getattr(confirm, "confirm_" + step)(ctx)
    if ok is False:
        raise Abort("not confirmed: aborted, nothing sent")


def execute(args, traj: Trajectory, pv: np.ndarray, pa: np.ndarray, confirm=None, on_event=None, pre_goal=None, hooks=None) -> int:
    """Run the execute flow.  confirm=None (the CLI): a TTY is required and the operator types `yes` / Enter.
    A confirmer object passed by code (tools/vla_hub) supplies confirm_start / confirm_approach / confirm_replay(ctx);
    returning False (or raising Abort) declines and nothing is sent; the TTY requirement is then skipped.
    on_event(name, dict) gets live / goal / sample / goal_result / approach_done / replay_done events (optional).
    pre_goal(runner), if given, runs once the node exists and before anything is commanded (it may raise Abort).
    hooks (optional object, every method optional): check_path / acquire / tick / released around each goal, see run_goal and the
    module docstring; hooks=None behaves exactly as without."""
    names = [f"{args.arm}_joint{i}" for i in range(1, 7)]
    action = args.action or f"/{args.arm}_trajectory_controller/follow_joint_trajectory"
    if args.arm not in action:
        raise Abort(f"refusing: --action {action} does not belong to {args.arm} (never command the other arm)")
    if confirm is None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise Abort("refusing to run --execute without an interactive terminal (typed confirmation required)")
        confirm = TtyConfirmer()
    tt, pos, vel = scaled_points(traj, args.speed)
    hk = {} if hooks is None else {"hooks": hooks}            # a run_goal without the argument keeps working
    run = Runner(args, names, action)
    run.on_event = on_event
    emit = run._emit                                         # EVERY callback goes through the guarded _emit
    code = 0
    try:
        if pre_goal is not None:
            pre_goal(run)
        print(f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '(unset)')}  action {action}  state {args.state_topic}")
        live = run.wait_state(args.state_wait)
        if not run.client.wait_for_server(timeout_sec=5.0):
            raise Abort(f"action server {action} not available (controller not active? `ros2 control list_controllers`)")
        run.refresh_hardware(getattr(args, "hardware_state_topic", None), "live state")
        run.hw_health_check(time.monotonic(), PRE_GOAL_STATE_WAIT_S, "live state")
        topic = action.rsplit("/", 1)[0] + "/joint_trajectory"
        pubs = [p for p in run.node.get_publishers_info_by_topic(topic)]
        limits, margin = args._limits, args._margin
        lo_i, hi_i = limits[:, 0], limits[:, 1]
        if np.any(live < lo_i) or np.any(live > hi_i):
            raise Abort(f"live pose {[round(d2(x), 1) for x in live]} deg is outside the URDF limits: not moving")
        print("\n=== LIVE ===")
        print(f"live joints  [deg] {[round(d2(x), 2) for x in live]}   (state age {run.state_age() * 1000:.0f} ms)")
        print(f"start pose   [deg] {[round(d2(x), 2) for x in traj.q[0]]}")
        dq = np.abs(live - traj.q[0])
        print(f"difference   [deg] {[round(d2(x), 2) for x in dq]}  (max {d2(dq.max()):.2f})")
        if pubs:
            print(f"!! WARNING: other publisher(s) on {topic}: "
                  + ", ".join(f"{p.node_name}" for p in pubs) + "\n   A message on that topic REPLACES an action goal: stop teleop / servo / executors first.")
        else:
            print(f"OK: no other publisher on {topic}")
        print(f"\nReplay: {len(tt)} points, {tt[-1]:.1f} s at --speed {args.speed:g} (recorded {traj.data_duration:.1f} s), "
              f"peak {pv.max():.2f} rad/s / {pa.max():.2f} rad/s^2.  Only {args.arm} is commanded.  No park move at the end.")
        print("SAFETY: Ctrl-C REQUESTS a cancel; this script then reports whether the controller confirmed it and what the joints did "
              "afterwards.\n        If the cancel is not confirmed, or a goal's acceptance is unknown, the E-STOP is the stop.  A goal "
              "that was already sent keeps running if this script is killed.  Keep a hand on the E-STOP.")
        emit("live", {"live": live, "start": traj.q[0], "diff": dq, "pubs": [p.node_name for p in pubs], "topic": topic,
                      "state_age_s": run.state_age(), "points": len(tt), "duration_s": float(tt[-1]),
                      "data_duration_s": traj.data_duration, "peak_vel": float(pv.max()), "peak_acc": float(pa.max())})
        run.check_stop()                                     # a latched stop ends the run before the next prompt
        _ask(confirm, "start", {"live": live, "start": traj.q[0], "diff": dq, "max_diff_rad": float(dq.max()),
                                "pubs": [p.node_name for p in pubs], "duration_s": float(tt[-1])})

        # ---- a. approach
        if dq.max() > math.radians(APPROACH_TOL_DEG):
            atime, apos, avel, aacc = approach_points(live, traj.q[0], args.approach_vel)
            if aacc > args.max_acc:
                raise Abort(f"approach peak acceleration {aacc:.3f} rad/s^2 > --max-acc {args.max_acc:g} (travel {d2(dq.max()):.1f} deg, "
                            f"{atime[-1]:.1f} s at --approach-vel {args.approach_vel:g}): lower --approach-vel; nothing sent")
            print(f"\n=== APPROACH: joint-space smooth move, max joint travel {d2(dq.max()):.1f} deg, {atime[-1]:.1f} s "
                  f"(peak {args.approach_vel:g} rad/s, {aacc:.2f} rad/s^2), straight line in joint space, no collision check ===")
            run.check_stop()
            _ask(confirm, "approach", {"live": live, "start": traj.q[0], "max_diff_rad": float(dq.max()),
                                       "duration_s": float(atime[-1]), "peak_vel": args.approach_vel, "peak_acc": aacc})
            def pre_approach():
                try:
                    confirm_pose(run, "approach", apos[0], math.radians(1.0), "the arm moved since the last reading (> 1 deg)")
                except Abort as e:
                    raise Abort(f"{e}  [aborted before the approach]", e.code) from None
            res = run.run_goal("approach", atime, apos, avel, pre_send=pre_approach, **hk)
            code = finish_goal(run, res, "approach")
            if code:
                return code
            t0 = time.monotonic()
            err = float("inf")
            while time.monotonic() - t0 < args.arrival_wait_s:      # settle, up to the controller's goal_time
                run.spin()
                if run.state_age() < 0.5:
                    err = float(np.abs(run.q() - traj.q[0]).max())
                    if err <= math.radians(ARRIVAL_TOL_DEG):
                        break
            print(f"approach arrival error {d2(err):.2f} deg (required <= {ARRIVAL_TOL_DEG:g})")
            emit("approach_done", {"arrival_err_rad": err, "duration_s": float(atime[-1])})
            if not err <= math.radians(ARRIVAL_TOL_DEG):
                raise Abort("approach did not reach the start pose: aborted, replay NOT started", EXIT_FAILED)
        else:
            print("\nlive pose is within 0.5 deg of the start pose: no approach")

        # ---- b. replay
        live = run.wait_state(2.0)
        e0 = float(np.abs(live - traj.q[0]).max())
        if e0 > math.radians(ARRIVAL_TOL_DEG):
            raise Abort(f"the arm is {d2(e0):.2f} deg from the start pose (> {ARRIVAL_TOL_DEG:g}): replay NOT started", EXIT_FAILED)
        print(f"\n=== REPLAY: {tt[-1]:.1f} s, one goal; tracking watchdog {args.max_track_err_deg:g} deg, stale cancel "
              f"{args.stale_cancel_s:g} s ===")
        run.check_stop()
        _ask(confirm, "replay", {"live": live, "start": traj.q[0], "max_diff_rad": e0, "duration_s": float(tt[-1])})
        res = run.run_goal("replay", tt, pos, vel, pre_send=lambda: confirm_pose(run, "replay", traj.q[0], math.radians(ARRIVAL_TOL_DEG),
                                                                              "replay NOT started"), **hk)
        code = finish_goal(run, res, "replay")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.5:
            run.spin()
        if code == 0 and run.state_age() < 0.5:
            fe = np.abs(run.q() - traj.q[-1])
            print(f"final error vs last point [deg] {[round(d2(x), 2) for x in fe]}  (max {d2(fe.max()):.2f})")
            emit("replay_done", {"final_err_rad": float(fe.max()), "worst_track_err_deg": res["worst_err_deg"]})
        return code
    except KeyboardInterrupt:
        if run.goals_started == 0:
            print("\ninterrupted before any goal was running: nothing to cancel")
        else:
            print(f"\ninterrupted after {run.goals_started} goal(s) had been sent (a goal in flight was cancelled by its supervision; "
                  "check the arm, E-STOP if it moves)")
        return EXIT_INTERRUPTED
    except Abort:
        raise
    except Exception as e:                                   # noqa: BLE001 - defined failure exit, message, after the cleanup below
        import traceback
        traceback.print_exc()
        print(f"\nFAILED: unexpected {type(e).__name__}: {e}.  {run.goals_started} goal(s) had been sent: if one was running its fate "
              "is unknown, check the arm and hit the E-STOP if it moves.", file=sys.stderr)
        return EXIT_FAILED
    finally:
        run.shutdown()


def confirm_enter(prompt: str) -> None:
    try:
        input(prompt)
    except EOFError:
        raise Abort("end of input: aborted, nothing sent")


GOAL_STATUS = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}


def finish_goal(run: Runner, res: dict, label: str) -> int:
    """Print the outcome of a goal, return an exit code (0 = ok).  The exit code is decided from cancel_confirmed and the verified
    standstill FIRST (run_goal measured both) and kept through every later cleanup step: from here on a signal only counts
    (run.hold_signals).  A stop reason gives EXIT_INTERRUPTED / EXIT_ABORTED only when the cancel was confirmed AND the standstill
    was verified; either missing is EXIT_FAILED with a loud E-STOP line."""
    run.hold_signals = True
    st = GOAL_STATUS.get(res["status"], str(res["status"]))
    run._emit("goal_result", dict(res, label=label))
    _say(f"[{label}] result: status={st} error_code={res['code']} error_string={res['text']!r}; worst tracking error "
         f"{res['worst_err_deg']:.2f} deg, worst plan deviation {res.get('worst_plan_dev_deg', 0.0):.2f} deg")
    if res["reason"] is not None:
        cancel_bad = res.get("cancel_confirmed") is False
        stand_bad = bool(res.get("sent", True)) and res.get("standstill_verified") is not True
        if cancel_bad or stand_bad:
            code = EXIT_FAILED
            what = []
            if cancel_bad and res.get("cancel_says_terminal"):
                what.append("THE CONTROLLER SAYS THE GOAL HAD ALREADY ENDED, BUT ITS RESULT DID NOT ARRIVE (not a decoded result)")
            elif cancel_bad:
                what.append("THE CANCEL WAS NOT CONFIRMED (no decoded terminal result): the goal may still be running")
            if stand_bad:
                what.append("THE STANDSTILL WAS NOT VERIFIED (" + str(res.get("standstill_detail") or "no verification result") + ")")
            _say(f"\n!!!!!! [{label}] STOP REQUESTED ({res['reason']}) BUT " + " AND ".join(what) + ". HIT THE E-STOP IF THE ARM MOVES. !!!!!!")
        else:
            code = EXIT_INTERRUPTED if res["reason"].startswith("Ctrl-C") else EXIT_ABORTED
        return code
    if res.get("anomaly"):
        _say(f"\n!!!!!! [{label}] NOT A SUCCESS: {res['anomaly']} !!!!!!")
        return EXIT_FAILED
    if res["status"] != 4 or res["code"] != 0:
        return EXIT_FAILED
    run.hold_signals = False                                 # the next step waits for the operator: Ctrl-C must interrupt again
    return 0


# ---------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="LeRobot v3.0 dataset directory (never run with it as the working directory)")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--arm", default="arm_left", choices=["arm_left", "arm_right"])
    ap.add_argument("--source", choices=["state", "action"], default="state",
                    help="state = what the arm did (default); action = the commanded target, ~0.28 s ahead of state")
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--end-s", type=float, default=None)
    ap.add_argument("--speed", type=float, default=1.0,
                    help="time scale: 0.5 = half speed, 1.0 = recorded; > 1.0 needs --allow-faster, cap 1.5")
    ap.add_argument("--allow-faster", action="store_true")
    ap.add_argument("--max-vel", type=float, default=0.35, help="refuse above this peak joint velocity at --speed [rad/s]")
    ap.add_argument("--max-acc", type=float, default=0.40,
                    help="refuse above this peak joint acceleration at --speed (also the approach) [rad/s^2]; the real arm: keep <= 0.4")
    ap.add_argument("--smooth-s", type=float, default=0.2, help="Gaussian smoothing sigma [s] (mocap jitter)")
    ap.add_argument("--rate-hz", type=float, default=10.0, help="trajectory point rate (positions + velocities)")
    ap.add_argument("--max-dev-deg", type=float, default=1.0, help="refuse if smoothing deviates more than this from the recording")
    ap.add_argument("--limit-margin-deg", type=float, default=2.0)
    ap.add_argument("--max-jump-deg", type=float, default=5.7)
    ap.add_argument("--urdf-limits", default=str(DEFAULT_URDF))
    ap.add_argument("--action", default=None, help="FollowJointTrajectory action (default /<arm>_trajectory_controller/follow_joint_trajectory)")
    ap.add_argument("--state-topic", default="/joint_states")
    ap.add_argument("--state-wait", type=float, default=10.0, help="--execute: wait this long for the first /joint_states [s]")
    ap.add_argument("--approach-vel", type=float, default=0.10, help="peak joint velocity of the approach move [rad/s]")
    ap.add_argument("--arrival-wait-s", type=float, default=3.0, help="settle time after the approach (the controller's goal_time)")
    ap.add_argument("--max-track-err-deg", type=float, default=8.0, help="cancel when the tracking error exceeds this")
    ap.add_argument("--stale-cancel-s", type=float, default=0.3, help="cancel when /joint_states is older than this")
    ap.add_argument("--max-plan-dev-deg", type=float, default=5.0,
                    help="cancel when the live joints are further than this from this script's own plan (lag tolerant, 0.2 s "
                         "continuously): catches another command source replacing the trajectory")
    ap.add_argument("--hardware-state-topic", default=None,
                    help="select THE igus_rebel_msgs/HardwareState topic of the arm's driver (the component name must still match the "
                         "owner of the arm's joints); it never disables the check, which hardware itself makes required")
    ap.add_argument("--controller-manager", default=None,
                    help="controller manager namespace for list_hardware_components (default /controller_manager)")
    ap.add_argument("--mock-hardware", action="store_true",
                    help="DECLARE that the commanded controller runs on mock hardware (mock_components/GenericSystem); only then may "
                         "the HardwareState health check be skipped, and only if the controller manager (queried again before every "
                         "goal) shows all six joints owned by the mock plugin.  Never use it on the real arm: without it the check "
                         "is always required.")
    ap.add_argument("--offline", action="store_true", help="dry-run: do not look at /joint_states for the approach distance")
    ap.add_argument("--execute", action="store_true", help="really move the arm (TTY, typed yes, Enter per goal)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.approach_vel <= 0 or args.approach_vel > args.max_vel:
            raise ReplayError(f"--approach-vel must be in (0, --max-vel {args.max_vel:g}]")
        ep, t, q, traj, pv, pa, info = prepare(args)
    except (PlanError, ValueError, OSError, KeyError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT_REFUSED
    names = [f"{args.arm}_joint{i}" for i in range(1, 7)]
    if args.execute:
        live, note = None, "checked against the live /joint_states in the execute flow below"
    elif args.offline:
        live, note = None, "--offline"
    else:
        live, note = read_live_state(args, names, 2.0)
    print(info)
    print("\n".join(summary_lines(args, traj, args.speed, pv, pa, live, note)))
    print(f"verdict   trajectory OK at --speed {args.speed:g} (inside --max-vel / --max-acc / --max-dev-deg)")
    if not args.execute:
        print("dry-run: nothing sent.  Add --execute (real arm: operator only, E-stop in hand).")
        return 0
    try:
        return execute(args, traj, pv, pa)
    except Abort as e:
        print(f"\nABORTED: {e}", file=sys.stderr)
        return e.code
    except KeyboardInterrupt:
        print("\ninterrupted")
        return EXIT_INTERRUPTED
    except Exception as e:                                   # noqa: BLE001
        print(f"\nFAILED: unexpected {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
