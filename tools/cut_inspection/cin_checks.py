"""Pure (ROS-free) safety checks of cut_inspection: plan checks, hardware/real gating, coordinator interlock, session pairing.

Everything here is unit-tested; capture.py only feeds it live data.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MAX_SCALE = 0.20                 # velocity scaling cap of this tool
ACC_SCALING = 0.0763             # the cell's acceleration scaling of joint_limits (0.4 rad/s^2: the real arm misbehaves above ~0.55)
VEL_LIMIT = 0.785                # rad/s, joint_limits.yaml
ACC_LIMIT = 5.24                 # rad/s^2, joint_limits.yaml
JOINT6_TRAVEL_MAX = float(np.pi)
MAX_STEP_RAD = 0.05              # largest joint step between two consecutive SENT trajectory samples (the JTC interpolates between them)
HOME_TOL_RAD = 0.05
DENSIFY_STEP_RAD = 0.02          # collision-check resolution of the sent trajectory
RESAMPLE_DT_S = 0.1              # uniform time step of the trajectory that is sent
ACC_CAP = ACC_SCALING * ACC_LIMIT    # strict acceleration cap (0.3998 rad/s^2 <= 0.40), no allowance
COORD_MAX_AGE_RUN_S = 1.0        # while a goal runs / on real hardware: the coordinator status must be this fresh
GATE_MAX_AGE_S = 0.5              # age limit of the final gate / the snapshot the running guard uses, measured at the send
SEQ_MAX_STALL_S = 0.3            # post-stop: HardwareState sequence must advance at least this often
START_TOL_RAD = 0.002             # measured start vs planned start of the move that is sent
OTHER_ARM_TOL_RAD = 0.01         # the non-moving arm must not move more than this while a goal runs
STATE_MAX_AGE_S = 0.5            # every joint of BOTH arms must have been received this recently

# dual_cut_msgs/CoordinatorStatus: IDLE 0, PLANNING 1, PLANNED 2, WAITING_BARRIER 3, EXECUTING 4, STOPPED 5
STATE_NAMES = {0: "IDLE", 1: "PLANNING", 2: "PLANNED", 3: "WAITING_BARRIER", 4: "EXECUTING", 5: "STOPPED"}
IDLE_LIKE = (0, 2)               # idle, or a plan retained but not running
ACTIVE_STATES = (3, 4)
COORD_MAX_AGE_S = 5.0            # mock only (see coordinator_gate)


# ----------------------------------------------------------------------------------------------------------- scaling
def check_scale(scale: float) -> None:
    if not (0.01 <= scale <= MAX_SCALE):
        raise SystemExit(f"--scale {scale} outside 0.01..{MAX_SCALE} (this tool never goes faster than {MAX_SCALE} of joint_limits)")


# ----------------------------------------------------------------------------------------------------------- gating
def hardware_kind(components: Sequence[Tuple[str, str, str]]) -> str:
    """'mock' only when EVERY component is mock_components/GenericSystem; 'unknown' when none; else 'real'."""
    if not components:
        return "unknown"
    return "mock" if all(c[1] == "mock_components/GenericSystem" for c in components) else "real"


def gate_decision(kind: str, execute: bool, real_flag: bool) -> Optional[str]:
    """None = allowed, else the refusal.  Rules (as tools/wrist_handeye/goto_previous.py): --real is refused on mock hardware;
    real hardware needs --real to execute (plan-only on real hardware is fine); --real without --execute makes no sense; unknown
    hardware is refused for --execute."""
    if kind == "unknown":
        return "no hardware component reported - refusing" if execute else None
    if real_flag and kind == "mock":
        return "REFUSED: --real on mock hardware"
    if real_flag and not execute:
        return "REFUSED: --real is only meaningful together with --execute"
    if execute and kind == "real" and not real_flag:
        return "REFUSED: real hardware needs --real (plan-only works without it)"
    return None


def coordinator_gate(state: Optional[int], age_s: Optional[float], kind: str, stop_latched: bool = False,
                     allow_stopped: bool = False, max_age: Optional[float] = None) -> Tuple[bool, str]:
    """Interlock against the dual cut coordinator.  Returns (ok, message).  Status unavailable: refused on real hardware, allowed
    with a warning on mock."""
    if state is None or age_s is None:
        if kind == "mock":
            return True, "WARNING: no /dual_cut_coordinator/status (mock) - the interlock is skipped"
        return False, ("no /dual_cut_coordinator/status received - refusing to move real hardware without knowing that the coordinator "
                       "is idle (start the dual stack, or the coordinator, first)")
    name = STATE_NAMES.get(state, str(state))
    limit = max_age if max_age is not None else (COORD_MAX_AGE_RUN_S if kind != "mock" else COORD_MAX_AGE_S)
    if not np.isfinite(age_s) or age_s > limit:
        return False, f"coordinator status is {age_s:.1f} s old (limit {limit:g} s, last state {name}) - refusing"
    if stop_latched:
        return False, f"coordinator stop is LATCHED (state {name}) - refusing to move arms"
    if state in IDLE_LIKE:
        return True, f"coordinator {name}"
    if state == 5 and allow_stopped and not stop_latched:
        return True, "coordinator STOPPED (not latched, --allow-coordinator-stopped)"
    return False, f"coordinator is {name}{' (stop latched)' if stop_latched else ''} - refusing to move arms"


def arm_is_home(q: Sequence[float], tol: float = HOME_TOL_RAD) -> bool:
    return bool(np.max(np.abs(np.asarray(q, float))) <= tol)


# ----------------------------------------------------------------------------------------------------------- plan checks
def densify(pos: np.ndarray, step: float = DENSIFY_STEP_RAD) -> np.ndarray:
    """Linear interpolation between trajectory points so that no joint moves more than `step` between samples."""
    out = [pos[0]]
    for a, b in zip(pos[:-1], pos[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / step)))
        for i in range(1, n + 1):
            out.append(a + (b - a) * i / n)
    return np.array(out)


def finite_diff(times: np.ndarray, pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Velocities (N-1,6) and accelerations (N-2,6) computed from positions and times (finite differences)."""
    dt = np.diff(times)
    v = np.diff(pos, axis=0) / dt[:, None]
    a = np.diff(v, axis=0) / (0.5 * (dt[:-1] + dt[1:]))[:, None]
    return v, a


def trajectory_problems(times, pos, vel, acc, scale: float) -> List[str]:
    """Structural + limit problems of a trajectory (empty = fine).  Requires strictly increasing times, (N,6) finite positions,
    velocities AND accelerations (all three present), and bounds the SUPPLIED and the COMPUTED (finite difference) velocities and
    accelerations: velocity <= scale * 0.785 rad/s, acceleration <= 0.3998 rad/s^2 (strict, no allowance)."""
    prob: List[str] = []
    try:
        times = np.asarray(times, float)
        pos = np.asarray(pos, float)
    except (TypeError, ValueError):
        return ["trajectory is not numeric"]
    if pos.ndim != 2 or pos.shape[1] != 6 or pos.shape[0] < 2 or times.shape != (pos.shape[0],):
        return [f"trajectory has wrong dimensions (times {times.shape}, positions {pos.shape}; need N>=2 points x 6 joints)"]
    if vel is None or acc is None:
        return ["trajectory carries no velocities/accelerations (refused: the controller would interpolate without them)"]
    vel, acc = np.asarray(vel, float), np.asarray(acc, float)
    if vel.shape != pos.shape or acc.shape != pos.shape:
        return [f"velocity/acceleration dimensions {vel.shape}/{acc.shape} differ from the positions {pos.shape}"]
    if not (np.all(np.isfinite(times)) and np.all(np.isfinite(pos)) and np.all(np.isfinite(vel)) and np.all(np.isfinite(acc))):
        return ["trajectory has non-finite times/positions/velocities/accelerations"]
    if np.any(np.diff(times) <= 0):
        return ["time_from_start is not strictly increasing (equal or decreasing timestamps)"]
    if times[0] < 0:
        prob.append("negative first time_from_start")
    vcap = scale * VEL_LIMIT
    if np.max(np.abs(vel)) > vcap:
        prob.append(f"supplied velocity {np.max(np.abs(vel)):.3f} rad/s above {vcap:.3f} (scale {scale})")
    if np.max(np.abs(acc)) > ACC_CAP:
        prob.append(f"supplied acceleration {np.max(np.abs(acc)):.3f} rad/s^2 above {ACC_CAP:.4f}")
    v, a = finite_diff(times, pos)
    if np.max(np.abs(v)) > vcap:
        prob.append(f"computed velocity {np.max(np.abs(v)):.3f} rad/s above {vcap:.3f} (scale {scale})")
    if len(a) and np.max(np.abs(a)) > ACC_CAP:
        prob.append(f"computed acceleration {np.max(np.abs(a)):.3f} rad/s^2 above {ACC_CAP:.4f}")
    return prob


def hermite_resample(times: np.ndarray, pos: np.ndarray, vel: np.ndarray, acc: np.ndarray, dt: float = RESAMPLE_DT_S):
    """Resample a trajectory at uniform time steps `dt` (last sample exactly at times[-1]) with the interpolation the
    joint_trajectory_controller uses for points with positions+velocities+accelerations (quintic Hermite per segment).
    Returns (t, pos, vel, acc), each sample carrying the spline's own derivatives."""
    times, pos, vel, acc = (np.asarray(x, float) for x in (times, pos, vel, acc))
    n = max(2, int(np.ceil((times[-1] - times[0]) / dt)) + 1)
    t = np.linspace(times[0], times[-1], n)
    seg = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    h = (times[seg + 1] - times[seg])[:, None]
    s = ((t - times[seg])[:, None]) / h
    p0, p1, v0, v1, a0, a1 = pos[seg], pos[seg + 1], vel[seg] * h, vel[seg + 1] * h, acc[seg] * h * h, acc[seg + 1] * h * h
    # quintic Hermite basis
    h00 = 1 - 10 * s**3 + 15 * s**4 - 6 * s**5
    h10 = s - 6 * s**3 + 8 * s**4 - 3 * s**5
    h20 = 0.5 * s**2 - 1.5 * s**3 + 1.5 * s**4 - 0.5 * s**5
    h01 = 10 * s**3 - 15 * s**4 + 6 * s**5
    h11 = -4 * s**3 + 7 * s**4 - 3 * s**5
    h21 = 0.5 * s**3 - s**4 + 0.5 * s**5
    P = h00 * p0 + h10 * v0 + h20 * a0 + h01 * p1 + h11 * v1 + h21 * a1
    d00 = -30 * s**2 + 60 * s**3 - 30 * s**4
    d10 = 1 - 18 * s**2 + 32 * s**3 - 15 * s**4
    d20 = s - 4.5 * s**2 + 6 * s**3 - 2.5 * s**4
    d01 = 30 * s**2 - 60 * s**3 + 30 * s**4
    d11 = -12 * s**2 + 28 * s**3 - 15 * s**4
    d21 = 1.5 * s**2 - 4 * s**3 + 2.5 * s**4
    V = (d00 * p0 + d10 * v0 + d20 * a0 + d01 * p1 + d11 * v1 + d21 * a1) / h
    e00 = -60 * s + 180 * s**2 - 120 * s**3
    e10 = -36 * s + 96 * s**2 - 60 * s**3
    e20 = 1 - 9 * s + 18 * s**2 - 10 * s**3
    e01 = 60 * s - 180 * s**2 + 120 * s**3
    e11 = -24 * s + 84 * s**2 - 60 * s**3
    e21 = 3 * s - 12 * s**2 + 10 * s**3
    A = (e00 * p0 + e10 * v0 + e20 * a0 + e01 * p1 + e11 * v1 + e21 * a1) / (h * h)
    return t, P, V, A


def quintic_eval(times, pos, vel, acc, t):
    """Position/velocity/acceleration at times `t` of the quintic spline the Humble joint_trajectory_controller builds between
    points that carry positions + velocities + accelerations (quintic Hermite per segment).  Returns (P, V, A)."""
    times, pos, vel, acc = (np.asarray(x, float) for x in (times, pos, vel, acc))
    t = np.asarray(t, float)
    seg = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    h = (times[seg + 1] - times[seg])[:, None]
    s = np.clip((t - times[seg])[:, None] / h, 0.0, 1.0)
    p0, p1, v0, v1, a0, a1 = pos[seg], pos[seg + 1], vel[seg] * h, vel[seg + 1] * h, acc[seg] * h * h, acc[seg + 1] * h * h
    h00 = 1 - 10 * s**3 + 15 * s**4 - 6 * s**5
    h10 = s - 6 * s**3 + 8 * s**4 - 3 * s**5
    h20 = 0.5 * s**2 - 1.5 * s**3 + 1.5 * s**4 - 0.5 * s**5
    h01 = 10 * s**3 - 15 * s**4 + 6 * s**5
    h11 = -4 * s**3 + 7 * s**4 - 3 * s**5
    h21 = 0.5 * s**3 - s**4 + 0.5 * s**5
    P = h00 * p0 + h10 * v0 + h20 * a0 + h01 * p1 + h11 * v1 + h21 * a1
    d00 = -30 * s**2 + 60 * s**3 - 30 * s**4
    d10 = 1 - 18 * s**2 + 32 * s**3 - 15 * s**4
    d20 = s - 4.5 * s**2 + 6 * s**3 - 2.5 * s**4
    d01 = 30 * s**2 - 60 * s**3 + 30 * s**4
    d11 = -12 * s**2 + 28 * s**3 - 15 * s**4
    d21 = 1.5 * s**2 - 4 * s**3 + 2.5 * s**4
    V = (d00 * p0 + d10 * v0 + d20 * a0 + d01 * p1 + d11 * v1 + d21 * a1) / h
    e00 = -60 * s + 180 * s**2 - 120 * s**3
    e10 = -36 * s + 96 * s**2 - 60 * s**3
    e20 = 1 - 9 * s + 18 * s**2 - 10 * s**3
    e01 = 60 * s - 180 * s**2 + 120 * s**3
    e11 = -24 * s + 84 * s**2 - 60 * s**3
    e21 = 3 * s - 12 * s**2 + 10 * s**3
    A = (e00 * p0 + e10 * v0 + e20 * a0 + e01 * p1 + e11 * v1 + e21 * a1) / (h * h)
    return P, V, A


def dense_times(times, per_segment: int = 25) -> np.ndarray:
    """per_segment (>= 20) evaluation times inside EVERY segment (both knots included)."""
    times = np.asarray(times, float)
    out = [np.linspace(times[i], times[i + 1], per_segment) for i in range(len(times) - 1)]
    return np.unique(np.concatenate(out))


def quintic_coefficients(times, pos, vel, acc):
    """Per segment and joint the local-time polynomial p(tau) = c0 + c1 tau + ... + c5 tau^5 (tau in seconds from the segment start) of the
    controller's quintic.  Returns (h (S,), C (S, 6 joints, 6 coefficients))."""
    times, pos, vel, acc = (np.asarray(x, float) for x in (times, pos, vel, acc))
    h = np.diff(times)[:, None]
    p0, p1, v0, v1, a0, a1 = pos[:-1], pos[1:], vel[:-1], vel[1:], acc[:-1], acc[1:]
    c0, c1, c2 = p0, v0, a0 / 2
    c3 = (20 * (p1 - p0) - (8 * v1 + 12 * v0) * h - (3 * a0 - a1) * h**2) / (2 * h**3)
    c4 = (-30 * (p1 - p0) + (14 * v1 + 16 * v0) * h + (3 * a0 - 2 * a1) * h**2) / (2 * h**4)
    c5 = (12 * (p1 - p0) - 6 * (v1 + v0) * h - (a0 - a1) * h**2) / (2 * h**5)
    return h[:, 0], np.stack([c0, c1, c2, c3, c4, c5], axis=-1)


def analytic_peaks(times, pos, vel, acc) -> Tuple[float, float]:
    """EXACT peaks of |velocity| and |acceleration| over all segments and joints of the controller's quintic: |v| at the segment ends and at
    the real roots of the acceleration (cubic) inside the segment; |a| at the ends and at the real roots of the jerk (quadratic)."""
    h, C = quintic_coefficients(times, pos, vel, acc)
    vmax = amax = 0.0
    for si in range(C.shape[0]):
        for j in range(C.shape[1]):
            c = C[si, j]
            vpoly = np.array([5 * c[5], 4 * c[4], 3 * c[3], 2 * c[2], c[1]])        # velocity, highest power first
            apoly = np.array([20 * c[5], 12 * c[4], 6 * c[3], 2 * c[2]])            # acceleration
            jpoly = np.array([60 * c[5], 24 * c[4], 6 * c[3]])                      # jerk
            tv = [0.0, h[si]]
            ta = [0.0, h[si]]
            for r in (np.roots(apoly) if np.any(apoly) else []):
                if abs(r.imag) < 1e-9 and 0.0 <= r.real <= h[si]:
                    tv.append(float(r.real))
            for r in (np.roots(jpoly) if np.any(jpoly) else []):
                if abs(r.imag) < 1e-9 and 0.0 <= r.real <= h[si]:
                    ta.append(float(r.real))
            vmax = max(vmax, max(abs(np.polyval(vpoly, t)) for t in tv))
            amax = max(amax, max(abs(np.polyval(apoly, t)) for t in ta))
    return float(vmax), float(amax)


def sequence_progress_failures(msgs, baseline: Optional[int], now: float, window: float, since: float,
                               max_stall: float = SEQ_MAX_STALL_S) -> List[str]:
    """Post-stop HardwareState progress of ONE owner.  msgs = [(arrival time, status_sequence)] oldest first; baseline = the sequence recorded
    at the START of the post-stop verification (None = none was available).  Within the last `window` seconds (and not before `since`)
    the sequence must have advanced beyond the baseline, strictly from message to message, with no gap between messages longer than
    max_stall and the newest message at most max_stall old."""
    if baseline is None:
        return ["no HardwareState sequence baseline at the start of the verification"]
    win = [(t, q) for t, q in msgs if t >= max(since, now - window)]
    if len(win) < 2:
        return [f"only {len(win)} HardwareState message(s) in the window"]
    f = []
    if win[-1][1] <= baseline:
        f.append(f"status_sequence {win[-1][1]} did not advance beyond the baseline {baseline}")
    for (t0, q0), (t1, q1) in zip(win[:-1], win[1:]):
        if q1 <= q0:
            f.append(f"status_sequence did not advance ({q0} -> {q1})")
            break
        if t1 - t0 > max_stall:
            f.append(f"HardwareState stalled for {t1 - t0:.2f} s (> {max_stall:g} s)")
            break
    if now - win[-1][0] > max_stall:
        f.append(f"newest HardwareState is {now - win[-1][0]:.2f} s old (> {max_stall:g} s)")
    if win[0][0] - max(since, now - window) > max_stall:
        f.append("no HardwareState at the start of the window (stall)")
    return f


def segment_limit_problems(times, pos, vel, acc, scale: float, per_segment: int = 25) -> List[str]:
    """The limits judged on the QUINTIC THE CONTROLLER WILL RUN, evaluated densely inside every segment (>= 20 points), not only at
    the knots: |velocity| <= scale x 0.785 rad/s, |acceleration| <= 0.3998 rad/s^2 (strict, 1e-9 numerical slack only)."""
    td = dense_times(times, per_segment)
    P, V, A = quintic_eval(times, pos, vel, acc, td)
    prob = []
    vcap = scale * VEL_LIMIT
    if not (np.all(np.isfinite(P)) and np.all(np.isfinite(V)) and np.all(np.isfinite(A))):
        return ["the controller's quintic is not finite"]
    if np.max(np.abs(V)) > vcap + 1e-9:
        prob.append(f"quintic peak velocity {np.max(np.abs(V)):.3f} rad/s inside a segment exceeds {vcap:.3f} (scale {scale})")
    if np.max(np.abs(A)) > ACC_CAP + 1e-9:
        prob.append(f"quintic peak acceleration {np.max(np.abs(A)):.3f} rad/s^2 inside a segment exceeds {ACC_CAP:.4f}")
    if not prob:
        vm, am = analytic_peaks(times, pos, vel, acc)           # exact extrema: segment ends + real roots of acceleration / jerk
        if vm > vcap + 1e-9:
            prob.append(f"analytic peak velocity {vm:.4f} rad/s (segment ends / acceleration roots) exceeds {vcap:.4f}")
        if am > ACC_CAP + 1e-9:
            prob.append(f"analytic peak acceleration {am:.4f} rad/s^2 (segment ends / jerk roots) exceeds {ACC_CAP:.4f}")
    return prob


def thin_to_resolution(dense: np.ndarray, step: float = DENSIFY_STEP_RAD) -> np.ndarray:
    """Subsample a dense path so that consecutive kept samples are at most `step` apart (max joint delta); first and last kept."""
    dense = np.asarray(dense, float)
    keep = [0]
    for i in range(1, len(dense)):
        if np.max(np.abs(dense[i] - dense[keep[-1]])) > step:
            keep.append(i - 1 if i - 1 > keep[-1] else i)
    if keep[-1] != len(dense) - 1:
        keep.append(len(dense) - 1)
    return dense[keep]


# ----------------------------------------------------------------------------------------------------------- both arms together
PARALLEL_MAX_DEVIATION_RAD = 0.10   # per arm while BOTH arms move (the combined collision check assumes both follow their plans)


def validate_parallel_views(names: Sequence[str]) -> List[str]:
    """--parallel: exactly ONE view per arm, each from its own side (left_* for the left arm, right_* for the right arm).  Returns
    the problems (empty = fine).  `names` = the selected view names."""
    names = [n for n in names if n]
    left = [n for n in names if n.startswith("left_")]
    right = [n for n in names if n.startswith("right_")]
    p: List[str] = []
    if len(names) != 2 or len(left) != 1 or len(right) != 1:
        p.append(f"--parallel needs exactly one left_* view (left arm) and one right_* view (right arm), e.g. --views left_face,right_face; "
                 f"got {names or 'none'}")
    return p


def validate_parallel_args(arms: Sequence[str], views_arg: str) -> List[str]:
    """--parallel before any ROS work: both arms (exactly left and right) and an explicit view list with one view per side."""
    p: List[str] = []
    if sorted(arms) != ["left", "right"]:
        p.append(f"--parallel needs both arms (--arms left,right); got {list(arms)}")
    if views_arg.strip() in ("", "all"):
        p.append("--parallel needs an explicit --views list with one left_* and one right_* view (e.g. left_face,right_face); 'all' is not allowed")
    else:
        p += validate_parallel_views([x.strip() for x in views_arg.split(",") if x.strip()])
    return p


def stretch_trajectory(times, pos, vel, acc, duration: float):
    """The SAME path traversed in a longer time: t' = f t, v' = v / f, a' = a / f^2 with f = duration / T >= 1 (never faster: f < 1 is refused).
    Positions are unchanged; the last time is exactly `duration`.  Returns (t, p, v, a)."""
    t = np.asarray(times, float)
    T = float(t[-1])
    if not (np.isfinite(duration) and duration >= T - 1e-9):
        raise ValueError(f"cannot stretch a {T:.3f} s trajectory to {duration:.3f} s: only slower is allowed")
    f = max(1.0, duration / T)
    t2 = t * f
    t2[-1] = max(duration, T)
    return t2, np.asarray(pos, float).copy(), np.asarray(vel, float) / f, np.asarray(acc, float) / (f * f)


def align_trajectories(trajs: Dict[str, tuple]) -> Tuple[Dict[str, tuple], float]:
    """Time-align several arms' trajectories {arm: (t, p, v, a)}: all get the duration of the longest (the shorter ones are stretched in
    time, never made faster).  Returns ({arm: (t, p, v, a)}, duration)."""
    dur = max(float(np.asarray(t)[-1]) for t, _, _, _ in trajs.values())
    return {arm: stretch_trajectory(*tr, dur) for arm, tr in trajs.items()}, dur


def thin_indices(dense: np.ndarray, step: float = DENSIFY_STEP_RAD) -> List[int]:
    """Indices of a subsample of `dense` (rows) such that consecutive kept rows differ by at most `step` in ANY column; first and last kept."""
    dense = np.asarray(dense, float)
    keep = [0]
    for i in range(1, len(dense)):
        if np.max(np.abs(dense[i] - dense[keep[-1]])) > step:
            keep.append(i - 1 if i - 1 > keep[-1] else i)
    if keep[-1] != len(dense) - 1:
        keep.append(len(dense) - 1)
    return keep


def combined_samples(aligned: Dict[str, tuple], step: float = DENSIFY_STEP_RAD):
    """Time-aligned samples of the quintics the controller runs for ALL arms at the SAME time instants (same duration): the instants are a
    fine common grid thinned so that NO arm moves more than `step` rad (max joint delta) between consecutive kept instants - the
    per-arm density of the single-arm check, in the same time sample for every arm.  First (start state) and last (end state) are
    included.  Returns (times, {arm: (n, 6) positions})."""
    tg = np.unique(np.concatenate([dense_times(tr[0]) for tr in aligned.values()]))
    arms = list(aligned)
    q = {arm: quintic_eval(*aligned[arm], tg)[0] for arm in arms}
    idx = thin_indices(np.hstack([q[arm] for arm in arms]), step)
    return tg[idx], {arm: q[arm][idx] for arm in arms}


def build_smooth_trajectory(waypoints: np.ndarray, scale: float, dt: float = RESAMPLE_DT_S, margin: float = 0.95, t_min: float = 2.0):
    """Trajectory BY CONSTRUCTION: the planned path geometry (a C2 cubic spline P(sigma) through `waypoints`, sigma = normalised path
    length) is traversed with ONE smooth min-jerk time scaling sigma(t); knots every ~dt carry the EXACT analytic position, velocity
    and acceleration (chain rule), so the controller's quintic through the knots stays close to the curve (not an exact reproduction; the sent quintics are what is checked).  The duration is the shortest one for which the
    peaks of the true curve stay at `margin` x the strict caps.  Returns (t, pos, vel, acc, duration)."""
    from scipy.interpolate import CubicSpline
    w = np.asarray(waypoints, float)
    keep = [0]
    for i in range(1, len(w)):
        if np.max(np.abs(w[i] - w[keep[-1]])) > 1e-6:
            keep.append(i)
    w = w[keep]
    if len(w) < 2:
        raise ValueError("the path has no extent (start == goal)")
    seg = np.max(np.abs(np.diff(w, axis=0)), axis=1)
    sig = np.concatenate([[0.0], np.cumsum(seg)])
    sig /= sig[-1]
    spl = CubicSpline(sig, w, bc_type="natural")

    def curve(tau, T):
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        s1 = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / T
        s2 = (60 * tau - 180 * tau**2 + 120 * tau**3) / T**2
        P1, P2 = spl(s, 1), spl(s, 2)
        return spl(s), P1 * s1[:, None], P2 * (s1**2)[:, None] + P1 * s2[:, None]
    tau = np.linspace(0.0, 1.0, 4001)
    _, v1, a1 = curve(tau, 1.0)
    vcap, acap = scale * VEL_LIMIT * margin, ACC_CAP * margin
    T = max(t_min, float(np.max(np.abs(v1)) / vcap), float(np.sqrt(np.max(np.abs(a1)) / acap)))
    n = max(2, int(np.ceil(T / dt)))
    tk = np.linspace(0.0, T, n + 1)
    p, v, a = curve(tk / T, T)
    p[0], p[-1] = w[0], w[-1]
    v[0] = v[-1] = 0.0
    a[0] = a[-1] = 0.0
    return tk, p, v, a, float(T)


def check_plan(q_start: np.ndarray, q_goal: np.ndarray, times: np.ndarray, pos: np.ndarray, vel: Optional[np.ndarray] = None,
               acc: Optional[np.ndarray] = None, scale: float = 0.10, valid: Optional[bool] = True,
               q6_ref: Optional[float] = None, max_step: float = MAX_STEP_RAD) -> List[str]:
    """Problems of the trajectory that is going to be SENT (empty list = accepted).  pos (N,6), times (N,)."""
    prob = trajectory_problems(times, pos, vel, acc, scale)
    if not prob:
        prob += segment_limit_problems(times, pos, vel, acc, scale)
    if prob and any(("dimensions" in p or "non-finite" in p or "not numeric" in p or "strictly" in p or "carries no" in p) for p in prob):
        return prob                                   # structurally broken: nothing else can be judged
    times, pos = np.asarray(times, float), np.asarray(pos, float)
    d0 = float(np.max(np.abs(pos[0] - q_start)))
    if d0 > 0.01:
        prob.append(f"first trajectory point differs from the current state by {d0:.4f} rad (> 0.01)")
    d1 = float(np.max(np.abs(pos[-1] - q_goal)))
    if d1 > 0.005:
        prob.append(f"trajectory does not end at the goal ({d1:.4f} rad off, > 0.005)")
    j6 = float(np.sum(np.abs(np.diff(pos[:, 5]))))
    if j6 > JOINT6_TRAVEL_MAX + 1e-9:
        prob.append(f"joint6 travels {j6:.2f} rad in total (> pi)")
    if q6_ref is not None and np.max(np.abs(pos[:, 5] - q6_ref)) > 3.14:
        prob.append("joint6 leaves +-3.14 rad of its start value")
    step = float(np.max(np.abs(np.diff(pos, axis=0))))
    if step > max_step + 1e-9:
        prob.append(f"largest joint step between consecutive trajectory samples is {step:.3f} rad (> {max_step})")
    direct = np.abs(q_goal - q_start)
    travel = np.sum(np.abs(np.diff(pos, axis=0)), axis=0)
    if np.any(travel > np.maximum(1.5 * direct, direct + 0.35)):
        prob.append(f"detour: joint travel {np.round(travel, 2).tolist()} rad vs direct {np.round(direct, 2).tolist()} rad")
    if valid is not True:
        prob.append("a waypoint is not state-valid (collision / limits)" if valid is False else "the trajectory was not collision-checked")
    return prob


def traj_deviation(times: np.ndarray, pos: np.ndarray, t: float, q_live: np.ndarray) -> float:
    """Max |q_live - planned position at time t| (linear interpolation) in rad."""
    t = float(np.clip(t, times[0], times[-1]))
    ref = np.array([np.interp(t, times, pos[:, j]) for j in range(pos.shape[1])])
    return float(np.max(np.abs(np.asarray(q_live, float) - ref)))


# ----------------------------------------------------------------------------------------------------------- joint-goal pairing
def load_goals(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            d = json.load(f)
        return d if isinstance(d, dict) and d.get("schema") == "cut_inspection_goals/v1" else None
    except (OSError, json.JSONDecodeError):
        return None


def pair_goals(goals: Optional[dict], box_now_corners: Dict[str, Sequence[float]], tol_m: float = 0.005) -> Tuple[Optional[dict], str]:
    """before/after pairing: (goals to reuse or None, note).  Reused only when every top corner moved less than tol_m."""
    if not goals:
        return None, "no goals.json of a 'before' stage for this box id: recomputed"
    old = goals.get("corners") or {}
    moved = []
    for k, v in box_now_corners.items():
        if k not in old:
            return None, f"goals.json has no corner {k}: recomputed"
        moved.append(float(np.linalg.norm(np.asarray(v, float) - np.asarray(old[k], float))))
    mm = max(moved) * 1000.0
    if mm >= tol_m * 1000.0:
        return None, f"box corners moved {mm:.1f} mm (>= {tol_m * 1000:.0f} mm) since 'before': joint goals recomputed"
    return goals, f"box corners moved {mm:.1f} mm (< {tol_m * 1000:.0f} mm) since 'before': the exact 'before' joint goals are reused"


def check_out_root(path: str, allow_unmounted: bool = False) -> Tuple[bool, str]:
    """The dataset root must live on a mounted external drive (its nearest mount point is not '/')."""
    p = os.path.abspath(path)
    q = p
    while not os.path.ismount(q) and q != "/":
        q = os.path.dirname(q)
    if q == "/" and not allow_unmounted:
        return False, (f"{p} is on the root filesystem (the external drive is not mounted?). Mount it, or pass --out elsewhere "
                       f"together with --allow-unmounted")
    return True, f"output root {p} (mount point {q})"


# ----------------------------------------------------------------------------------------------------------- inputs
def _finite(x) -> bool:
    return isinstance(x, (int, float)) and bool(np.isfinite(x))


def validate_args(args) -> List[str]:
    """Problems of the numeric command-line inputs (empty = fine).  All finite; --home-tol in (0, 0.05]; --box-padding in [0, 0.05] m;
    --distance in [0.15, 0.60] m; --roi-depth in [0.01, 0.15] m; --scale in [0.01, 0.20]."""
    p = []
    for name, lo, hi in (("home_tol", 1e-6, HOME_TOL_RAD), ("box_padding", 0.0, 0.05), ("distance", 0.15, 0.60),
                         ("roi_depth", 0.01, 0.15), ("scale", 0.01, MAX_SCALE)):
        v = getattr(args, name, None)
        if not _finite(v) or not (lo <= v <= hi):
            p.append(f"--{name.replace('_', '-')} {v!r} must be finite and within [{lo:g}, {hi:g}]")
    if hasattr(args, "tape_distance"):                  # capture.py only (observer.py has no tape views)
        v = args.tape_distance
        if not _finite(v) or not (0.15 <= v <= 0.60):
            p.append(f"--tape-distance {v!r} must be finite and within [0.15, 0.6] (the tape close-ups are refused closer than 0.15 m)")
    return p


# ----------------------------------------------------------------------------------------------------------- tape views / 'before' / recording link
TAPE_MIN_PADDING_M = 0.025


def effective_box_padding(requested: float, view_extras: Sequence[dict]) -> float:
    """Carton collision padding: max(requested, 0.025) when any selected view is a tape close-up (extra["close_up"]), else as requested."""
    if any(isinstance(e, dict) and e.get("close_up") for e in view_extras):
        return max(float(requested), TAPE_MIN_PADDING_M)
    return float(requested)


def before_views_captured(session: Optional[dict]) -> bool:
    """True when session.json records at least one captured camera view in stage 'before' (the scene frame alone does not count)."""
    try:
        views = session["stages"]["before"]["views"]
    except (TypeError, KeyError):
        return False
    return isinstance(views, list) and any(isinstance(v, str) and v and v != "scene" for v in views)


def load_session(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def find_recording(root: str, snapshot_id: str) -> dict:
    """READ-ONLY lookup of the cut recording whose seam_3d_base_link.json has `snapshot_id`: <root>/index.jsonl rows (folder / path / bag) and the
    per-folder seam_3d_base_link.json.  Returns {linked_by: "snapshot_id", matches: n, root, snapshot_id, folders: [...]} plus, for exactly one match,
    run_folder, run_dir, bag.  Never raises: problems are returned as `note`."""
    out = {"linked_by": "snapshot_id", "matches": 0, "root": root, "snapshot_id": snapshot_id, "folders": []}
    if not snapshot_id:
        out["note"] = "the current snapshot has no snapshot_id"
        return out
    idx = os.path.join(root, "index.jsonl")
    try:
        with open(idx) as f:
            lines = f.readlines()
    except OSError as e:
        out["note"] = f"cannot read {idx}: {e}"
        return out
    seen, hits = set(), []
    for ln in lines:
        try:
            row = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        folder = row.get("folder")
        path = os.path.join(root, folder) if isinstance(folder, str) and folder and "/" not in folder else row.get("path")
        if not isinstance(path, str) or path in seen:
            continue
        seen.add(path)
        try:
            with open(os.path.join(path, "seam_3d_base_link.json")) as f:
                sid = json.load(f).get("snapshot_id")
        except (OSError, ValueError, AttributeError):
            continue
        if sid == snapshot_id:
            bag = row.get("bag") if isinstance(row.get("bag"), str) else os.path.join(path, "bag")
            hits.append({"run_folder": os.path.basename(path.rstrip("/")), "run_dir": path, "bag": bag})
    out["matches"] = len(hits)
    out["folders"] = [h["run_folder"] for h in hits]
    if len(hits) == 1:
        out.update(hits[0])
    return out


def classify_move_answer(text: str) -> str:
    """Per-move prompt: ONLY an exactly EMPTY line means 'go' (a whitespace-only line does not).  's' = skip, 'q' = quit (surrounding
    blanks and case ignored), anything else = ask again (never executes)."""
    if text == "":
        return "go"
    t = text.strip().lower()
    if t == "s":
        return "skip"
    if t == "q":
        return "quit"
    return "again"


# ----------------------------------------------------------------------------------------------------------- state freshness
def fresh_joint_vector(values: Dict[str, float], recv: Dict[str, float], names: Sequence[str], now: float,
                       max_age: float = STATE_MAX_AGE_S) -> Optional[np.ndarray]:
    """Vector of `names` when EVERY one was received within max_age s of `now` and is finite; else None."""
    out = []
    for n in names:
        if n not in values or n not in recv or now - recv[n] > max_age:
            return None
        v = values[n]
        if not _finite(v):
            return None
        out.append(float(v))
    return np.array(out)


def standstill_verdict(samples: Sequence[Tuple[float, np.ndarray]], now: float, window: float = 1.0, tol: float = 0.002,
                       max_gap: float = 0.4, newest_max_age: float = 0.3) -> Tuple[bool, str]:
    """Is the arm standing still, judged on FRESH samples covering the WHOLE window?  samples = [(t, q)] oldest first (only samples
    built from fresh joints).  Needs a sample at least window-0.15 s old, none of the window's gaps larger than max_gap, the newest
    at most newest_max_age old, all finite, and per-joint peak-to-peak < tol."""
    win = [(t, q) for t, q in samples if now - t <= window]
    if len(win) < 3:
        return False, f"only {len(win)} fresh sample(s) in the last {window:g} s"
    ts = [t for t, _ in win]
    if now - ts[0] < window - 0.15:
        return False, f"samples cover only {now - ts[0]:.2f} s of the {window:g} s window"
    if now - ts[-1] > newest_max_age:
        return False, f"newest sample is {now - ts[-1]:.2f} s old"
    if max(np.diff(ts)) > max_gap:
        return False, f"gap of {max(np.diff(ts)):.2f} s inside the window"
    arr = np.array([q for _, q in win], float)
    if not np.all(np.isfinite(arr)):
        return False, "non-finite joint samples"
    pp = float(np.max(np.ptp(arr, axis=0)))
    if pp >= tol:
        return False, f"joints moved {pp:.4f} rad within the window (>= {tol})"
    return True, f"still: peak-to-peak {pp:.5f} rad over {len(win)} samples"


# ----------------------------------------------------------------------------------------------------------- running guard / cancel decode
def coordinator_run_failure(coord: Optional[Tuple[int, float, bool]], now: float, kind: str, ever_seen: bool, publishers: Optional[int],
                            allow_stopped: bool = False) -> Optional[str]:
    """Continuous coordinator policy while a goal runs (None = fine).  coord = (state, arrival time, stop_latched).  Real hardware: the
    status must exist and be <= 1 s old.  Mock without any status: fine.  Once a status was seen: its disappearance (no publisher),
    staleness (> 1 s), stop_latched, STOPPED, WAITING_BARRIER/EXECUTING/PLANNING cancel the goal."""
    if coord is None:
        if kind != "mock":
            return "no coordinator status (real hardware requires it while a goal runs)"
        return "coordinator status disappeared" if ever_seen else None
    state, t, latched = coord
    age = now - t
    if ever_seen and publishers is not None and publishers <= 0:
        return "coordinator status publisher disappeared"
    if age > COORD_MAX_AGE_RUN_S and (kind != "mock" or ever_seen):
        return f"coordinator status is {age:.1f} s old (> {COORD_MAX_AGE_RUN_S:g} s)"
    if latched:
        return "coordinator stop is latched"
    if state not in IDLE_LIKE and not (state == 5 and allow_stopped):
        return f"coordinator became {STATE_NAMES.get(state, state)}"
    return None


CANCEL_TERMINAL = {4: "SUCCEEDED", 5: "CANCELED", 6: "ABORTED"}      # action_msgs/GoalStatus


def cancel_confirmed(result_status: Optional[int]) -> bool:
    """A goal's end is CONFIRMED only by a decoded action result with a terminal status (SUCCEEDED, CANCELED or ABORTED)."""
    return result_status in CANCEL_TERMINAL


def parse_trajectory(jt, joint_names: Sequence[str]):
    """(times, pos, vel, acc) arrays of a JointTrajectory-like object.  The trajectory must contain EXACTLY `joint_names` in this
    order, and every point must carry positions, velocities and accelerations of that length.  Raises ValueError otherwise."""
    if list(jt.joint_names) != list(joint_names):
        raise ValueError(f"planned trajectory joints {list(jt.joint_names)} are not exactly {list(joint_names)} in order")
    n = len(joint_names)
    pts = list(jt.points)
    if len(pts) < 2:
        raise ValueError("planned trajectory has fewer than 2 points")
    for i, p in enumerate(pts):
        for what in ("positions", "velocities", "accelerations"):
            if len(getattr(p, what)) != n:
                raise ValueError(f"point {i} has {len(getattr(p, what))} {what}, need {n}")
    times = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in pts])
    return (times, np.array([list(p.positions) for p in pts], float), np.array([list(p.velocities) for p in pts], float),
            np.array([list(p.accelerations) for p in pts], float))


# ----------------------------------------------------------------------------------------------------------- camera domain
MAX_DOMAIN_ID = 232


def plan_camera_context(camera_domain, main_domain: int, localhost_only: int = -1) -> dict:
    """Where the camera topics are read.  camera_domain None = the main domain.  A SECOND rclpy context is needed only when the camera
    domain differs from the main one.  localhost_only: -1 inherit, 0 or 1 (applies to the camera context only).  Raises ValueError."""
    if localhost_only not in (-1, 0, 1) or isinstance(localhost_only, bool):
        raise ValueError(f"--camera-localhost-only must be -1 (inherit), 0 or 1, got {localhost_only!r}")
    if camera_domain is not None and (isinstance(camera_domain, bool) or not isinstance(camera_domain, int)
                                      or not 0 <= camera_domain <= MAX_DOMAIN_ID):
        raise ValueError(f"--camera-domain must be an integer 0..{MAX_DOMAIN_ID}, got {camera_domain!r}")
    dom = main_domain if camera_domain is None else camera_domain
    return {"camera_domain": dom, "main_domain": main_domain, "separate_context": dom != main_domain,
            "camera_localhost_only": None if localhost_only == -1 else localhost_only,
            "clock_note": "camera stamps and the standstill boundary are taken on the SAME host clock (both domains run on this machine); "
                          "the stamp-after-standstill checks are unchanged"}
