"""Smooth FollowJointTrajectory segments for the igus ReBeL JTC (pure numpy, no ROS).

Why: a positions-only multi-point goal makes Humble's joint_trajectory_controller interpolate LINEARLY, so the reference velocity jumps
at every knot; the ReBeL (p 3.0, ff 0.6, accelerates / reverses at ~0.55 rad/s^2) then overshoots ~3 deg at reference corners.  So every
point carries a velocity (central differences, zero at the first and the last point) and the whole timing is stretched until the cubic
Hermite spline the controller follows has peak velocity <= vmax and peak acceleration <= amax.  Same rule as
tools/vla_hub/vla_hub/robot/policy_core.build_segment (hermite_eval / knot_accelerations are the same maths as tools/mocap_dataset/
replay_episode.py).  A copy of this file sits next to the DiT deploy scripts (outside the repo): keep them identical.
"""
import math

import numpy as np

DEFAULT_MAX_ACC = 0.4   # rad/s^2 (the arm itself only manages ~0.55)


def hermite_eval(tau, q, v, tq, deriv=0):
    """Cubic Hermite spline through knots (tau (K,), q (K,6), v (K,6)) at times tq (M,) -> (M,6); deriv 0/1/2; tq is clipped to the knots."""
    tau, q, v, tq = (np.asarray(x, float) for x in (tau, q, v, tq))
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


def knot_accelerations(tau, q, v):
    """(2*(K-1), 6) accelerations at both ends of every segment (linear inside a segment, so this is the exact maximum of |a|)."""
    tau, q, v = (np.asarray(x, float) for x in (tau, q, v))
    h = np.diff(tau)[:, None]
    q0, q1, v0, v1 = q[:-1], q[1:], v[:-1], v[1:]
    a0 = (6 * (q1 - q0)) / h**2 + (-4 * v0 - 2 * v1) / h
    a1 = (-6 * (q1 - q0)) / h**2 + (2 * v0 + 4 * v1) / h
    return np.vstack([a0, a1])


def finite_diff_velocities(tt, pos):
    """Central differences on the (irregular) time grid; zero at the first and the last point (the arm starts and ends at rest)."""
    tt, pos = np.asarray(tt, float), np.asarray(pos, float)
    v = np.zeros_like(pos)
    for i in range(1, len(tt) - 1):
        v[i] = (pos[i + 1] - pos[i - 1]) / (tt[i + 1] - tt[i - 1])
    return v


def peak_vel_acc(tt, pos, vel):
    """(peak |velocity|, peak |acceleration|) of the Hermite spline (dense sample, 500 Hz + exact knot accelerations)."""
    tt = np.asarray(tt, float)
    grid = np.linspace(0.0, float(tt[-1]), max(2, int(float(tt[-1]) * 500)))
    pv = float(np.abs(hermite_eval(tt, pos, vel, grid, deriv=1)).max())
    pa = float(np.abs(knot_accelerations(tt, pos, vel)).max())
    return pv, pa


def smooth_segment(q_live, points, times, vmax, amax=DEFAULT_MAX_ACC):
    """-> (tt (K+1,), pos (K+1,6), vel (K+1,6), info).  Row 0 = q_live at t = 0; `points` are timed at the cumulative `times` (K,) (the
    caller's old timing); velocities by central differences, zero at both ends; the whole timing is stretched (never compressed) until
    peak velocity <= vmax and peak acceleration <= amax.  info = {stretch (new duration / old duration), peak_vel, peak_acc}."""
    q_live, points, times = np.asarray(q_live, float), np.asarray(points, float), np.asarray(times, float)
    if points.ndim != 2 or points.shape[1] != 6 or len(points) < 1 or times.shape != (len(points),):
        raise ValueError(f"segment points {points.shape} / times {times.shape} do not fit (n, 6) / (n,)")
    if not (np.isfinite(q_live).all() and np.isfinite(points).all() and np.isfinite(times).all()):
        raise ValueError("non-finite value in a segment")
    tt = np.r_[0.0, times]
    pos = np.vstack([q_live, points])
    old_total, scale = float(tt[-1]), 1.0
    for _ in range(6):
        vel = finite_diff_velocities(tt, pos)
        pv, pa = peak_vel_acc(tt, pos, vel)
        need = max(pv / vmax if vmax > 0 else 1.0, math.sqrt(pa / amax) if amax > 0 else 1.0, 1.0)
        if need <= 1.0 + 1e-9:
            break
        f = need * 1.001
        tt, scale = tt * f, scale * f
    else:
        raise ValueError("a segment could not be fitted into the speed / acceleration limits")
    return tt, pos, vel, {"stretch": float(tt[-1] / old_total), "peak_vel": pv, "peak_acc": pa}
