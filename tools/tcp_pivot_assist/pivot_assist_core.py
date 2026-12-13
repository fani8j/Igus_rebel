"""Pure math for the TCP pivot pose assistant (numpy only, no ROS imports).

Conventions
-----------
* Everything is in the arm's planning frame (``base_link`` of the single-arm stack); +Z is up.
* ``igus_tool0`` is the flange-side frame whose pose the pivot solver uses.  ``r`` is the pivot point
  (the point of the blade that rests in the dimple) in ``igus_tool0``, in metres.
* The knife axis towards the tip is ``KNIFE_AXIS_TOOL0`` = (-0.5, 0, 0.866) in igus_tool0 (URDF joint
  ``knife_c_tcp_point_to_xeg32_tool_tip``, rpy 0 -pi/6 0).  The tip frame (``xeg32_tool_tip``) is
  ``R_tool0 @ R_TIP_IN_TOOL0``; its +Z is the knife axis and its +Y is tool0 +Y.
  (``tcp_pivot.coverage`` uses r/|r| as knife axis; that is wrong and is NOT used here.)
* The pose plan items (``tcp_pivot.POSE_PLAN``) are rotations expressed in the TIP frame, relative to the
  "knife vertical" pose.
"""

from __future__ import annotations

import importlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
_CAL_SRC = REPO / "src" / "rebel_dual_arm_calibration"

KNIFE_AXIS_TOOL0 = np.array([-0.5, 0.0, math.sqrt(3.0) / 2.0])
_C30, _S30 = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
#: rotation of the tip frame in igus_tool0 (rpy 0 -pi/6 0): columns = tip x, y, z in tool0
R_TIP_IN_TOOL0 = np.array([[_C30, 0.0, -_S30],
                           [0.0, 1.0, 0.0],
                           [_S30, 0.0, _C30]])
Z_UP = np.array([0.0, 0.0, 1.0])

# ------------------------------------------------------------------ pivot block (cad/pivot_dimple_20261205/make_pivot_dimple_v3.py)
BLOCK_L_FLANGE, BLOCK_W, BLOCK_T_FLANGE = 0.120, 0.036, 0.005   # flange base
BLOCK_L_MID, BLOCK_H_DECK = 0.070, 0.040                        # riser body, deck height
BLOCK_BOSS_D, BLOCK_BOSS_H = 0.016, 0.005
BLOCK_PITCH = 0.024                                             # dimples at x = -24, 0, +24 (dimple 3 = +24)
BLOCK_TOP = BLOCK_H_DECK + BLOCK_BOSS_H                         # 45 mm above the table
BLOCK_CONE_DEPTH = 0.0015                                       # tip rests at TOP - 1.5 mm
BLOCK_RIM_ABOVE_PIVOT_M = BLOCK_CONE_DEPTH                      # rim (top surface) height above the pivot point


def load_tcp_pivot():
    """The solver module (pure python); imported from the package or straight from the source tree."""
    try:
        return importlib.import_module("rebel_dual_arm_calibration.tcp_pivot")
    except Exception:
        if str(_CAL_SRC) not in sys.path:
            sys.path.insert(0, str(_CAL_SRC))
        return importlib.import_module("rebel_dual_arm_calibration.tcp_pivot")


# ------------------------------------------------------------------ rotation helpers

def rot_axis_angle(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    n = np.linalg.norm(a)
    if n < 1e-15 or abs(angle) < 1e-15:
        return np.eye(3)
    a = a / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def rot_log(R: np.ndarray) -> Tuple[np.ndarray, float]:
    """(unit axis, angle in [0, pi]) of a rotation matrix."""
    c = max(-1.0, min(1.0, 0.5 * (np.trace(R) - 1.0)))
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = float(np.linalg.norm(v))
    ang = math.atan2(s, c)
    if s > 1e-9:
        return v / s, ang
    if c > 0:
        return np.array([0.0, 0.0, 1.0]), 0.0
    # angle ~ pi: axis from (R + I)
    M = R + np.eye(3)
    col = int(np.argmax(np.linalg.norm(M, axis=0)))
    ax = M[:, col] / np.linalg.norm(M[:, col])
    return ax, math.pi


def rot_to_quat(R: np.ndarray) -> Tuple[float, float, float, float]:
    """(x, y, z, w) of a rotation matrix."""
    t = np.trace(R)
    if t > 0:
        s = 0.5 / math.sqrt(t + 1.0)
        w = 0.25 / s
        x, y, z = (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def quat_to_rot(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def make_T(p, R) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def angle_between_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return math.degrees(rot_log(Ra.T @ Rb)[1])


# ------------------------------------------------------------------ session / r

def load_session_samples(session_dir) -> list:
    tp = load_tcp_pivot()
    path = Path(session_dir).expanduser() / "tcp_pivot.jsonl"
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(tp.PivotSample.from_json_dict(json.loads(line)))
    if not out:
        raise ValueError(f"{path}: no samples")
    return out


def parse_drop(text: str) -> List[int]:
    if not text:
        return []
    return sorted({int(t) for t in text.replace(" ", "").split(",") if t})


def solve_session(samples: Sequence, drop: Sequence[int] = ()):
    """Solve (r_tool0 [m], c_base [m]) from the 1-based numbered samples without ``drop``.

    Returns (r, c, result, kept) where kept = samples actually used.  The solver verdict may be
    INSUFFICIENT (fewer than 8 fit poses) while r is still the least-squares answer; the caller
    decides what to do with the verdict.
    """
    tp = load_tcp_pivot()
    bad = [d for d in drop if d < 1 or d > len(samples)]
    if bad:
        raise ValueError(f"--drop {bad}: the session has {len(samples)} poses (1-based)")
    kept = [s for i, s in enumerate(samples, 1) if i not in set(drop)]
    res = tp.solve_pivot(kept)
    r = np.asarray(res.r_tool0, dtype=float)
    c = np.asarray(res.c_base, dtype=float)
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(c))):
        raise ValueError(f"the session fit has no solution ({res.verdict}: {'; '.join(res.reasons)})")
    return r, c, res, kept


def parse_r_mm(text: str) -> np.ndarray:
    v = [float(t) for t in text.replace(" ", "").split(",")]
    if len(v) != 3 or not all(math.isfinite(x) for x in v):
        raise ValueError("--r-tool0 needs three finite numbers x,y,z in mm")
    return np.array(v) / 1000.0


# ------------------------------------------------------------------ target orientations

def knife_axis_world(R_tool0: np.ndarray) -> np.ndarray:
    return R_tool0 @ KNIFE_AXIS_TOOL0


def knife_vertical_rotation(R0: np.ndarray) -> np.ndarray:
    """igus_tool0 rotation with the knife axis = world -Z, the minimal rotation from the current ``R0``.

    The swing that takes the current knife direction onto -Z is applied in the world frame, so the
    current roll about the knife axis is kept (no extra twist).
    """
    a = knife_axis_world(R0)
    down = -Z_UP
    cr = np.cross(a, down)
    s = float(np.linalg.norm(cr))
    c = float(a @ down)
    if s < 1e-9:
        if c > 0:
            return R0.copy()
        # knife points straight up: swing 180 deg about a horizontal axis (tool0 y projected on the horizontal)
        h = R0[:, 1] - (R0[:, 1] @ Z_UP) * Z_UP
        if np.linalg.norm(h) < 1e-6:
            h = np.array([1.0, 0.0, 0.0])
        return rot_axis_angle(h, math.pi) @ R0
    return rot_axis_angle(cr, math.atan2(s, c)) @ R0


def plan_target_rotation(R_kv: np.ndarray, item: dict) -> np.ndarray:
    """igus_tool0 rotation that realises POSE_PLAN ``item`` relative to the knife-vertical pose ``R_kv``.

    The plan rotation (tcp_pivot.plan_rotation) is a body-frame rotation of the TIP frame, with the
    real knife axis (tip +Z) as roll axis.
    """
    tp = load_tcp_pivot()
    rel = tp.plan_rotation(item, np.array([0.0, 0.0, 1.0]))      # in tip axes: knife axis = tip +Z
    Rt = R_TIP_IN_TOOL0
    return R_kv @ Rt @ rel @ Rt.T


def tool0_position_for_tip(tip_point, R_tool0: np.ndarray, r_tool0) -> np.ndarray:
    """igus_tool0 origin such that the pivot point (r in tool0) lies at ``tip_point``."""
    return np.asarray(tip_point, dtype=float) - R_tool0 @ np.asarray(r_tool0, dtype=float)


def pivot_point(T_base_tool0: np.ndarray, r_tool0) -> np.ndarray:
    return T_base_tool0[:3, :3] @ np.asarray(r_tool0, dtype=float) + T_base_tool0[:3, 3]


# ------------------------------------------------------------------ waypoints

def rotation_about_point_waypoints(R_start: np.ndarray, R_end: np.ndarray, point, r_tool0,
                                   step_deg: float = 2.0) -> List[np.ndarray]:
    """4x4 igus_tool0 poses (excluding the start) that rotate from R_start to R_end by slerp while the
    pivot point T.r stays at ``point``.  At least one waypoint (the end)."""
    axis, ang = rot_log(R_start.T @ R_end)
    n = max(1, int(math.ceil(math.degrees(ang) / step_deg)))
    out = []
    for i in range(1, n + 1):
        R = R_end if i == n else R_start @ rot_axis_angle(axis, ang * i / n)
        out.append(make_T(tool0_position_for_tip(point, R, r_tool0), R))
    return out


def straight_waypoints(p0, p1, R, step_m: float = 0.005) -> List[np.ndarray]:
    """4x4 poses (excluding the start) on the straight line p0 -> p1 with constant orientation R."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    n = max(1, int(math.ceil(L / step_m)))
    return [make_T(p0 + (p1 - p0) * i / n, R) for i in range(1, n + 1)]


# ------------------------------------------------------------------ pose selection

def select_poses(plan: Sequence[dict], ids: Optional[Sequence[str]], targets: Dict[str, np.ndarray],
                 existing_R: Sequence[np.ndarray], dup_deg: float = 15.0):
    """(todo, skipped) where skipped = [(id, reason)].

    ``targets`` maps plan id -> igus_tool0 rotation.  A pose is skipped when its orientation is within
    ``dup_deg`` of one of ``existing_R`` (3x3 rotations of already captured poses).  With explicit ``ids``
    the duplicates are still skipped (use a smaller ``dup_deg`` to override).  Unknown ids raise.
    """
    by_id = {it["id"]: it for it in plan}
    if ids:
        unknown = [i for i in ids if i not in by_id]
        if unknown:
            raise ValueError(f"unknown pose id(s) {unknown}; plan ids: {[it['id'] for it in plan]}")
        items = [by_id[i] for i in ids]
    else:
        items = list(plan)
    todo, skipped = [], []
    for it in items:
        R = targets[it["id"]]
        best, best_d = None, dup_deg
        for k, Re in enumerate(existing_R):
            d = angle_between_deg(R, Re)
            if d < best_d:
                best, best_d = k, d
        if best is not None:
            skipped.append((it["id"], f"within {best_d:.1f} deg of captured pose #{best + 1} (< {dup_deg:g} deg)"))
        else:
            todo.append(it)
    return todo, skipped


def candidate_rotations(R_kv: np.ndarray, tilts_deg=(18.0, 26.0, 34.0), n_dirs: int = 12,
                        rolls_deg=(-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)) -> List[Tuple[str, np.ndarray]]:
    """Adaptive pose candidates: (label, igus_tool0 rotation).

    Each is the knife-vertical pose ``R_kv`` rolled by ``roll`` about the knife axis, then tilted by
    ``tilt`` about a horizontal world axis whose direction is one of ``n_dirs`` evenly spaced azimuths.
    The tip stays on the pivot; only the orientation is enumerated.
    """
    out = []
    a_tool0 = KNIFE_AXIS_TOOL0
    for roll in rolls_deg:
        R_roll = R_kv @ rot_axis_angle(a_tool0, math.radians(roll))
        for tilt in tilts_deg:
            for k in range(n_dirs):
                az = 2.0 * math.pi * k / n_dirs
                h = np.array([math.cos(az), math.sin(az), 0.0])
                R = rot_axis_angle(h, math.radians(tilt)) @ R_roll
                out.append((f"tilt {tilt:g} deg towards az {(math.degrees(az) + 90.0) % 360.0:.0f} deg, roll {roll:+g} deg", R))
    return out


def rank_candidates(cands: Sequence[Tuple[str, np.ndarray]], existing_R: Sequence[np.ndarray],
                    min_sep_deg: float) -> List[Tuple[float, str, np.ndarray]]:
    """Candidates at least ``min_sep_deg`` from every existing orientation, most different first:
    [(min distance deg, label, R)]."""
    ranked = []
    for label, R in cands:
        d = min((angle_between_deg(R, Re) for Re in existing_R), default=180.0)
        if d >= min_sep_deg:
            ranked.append((d, label, R))
    ranked.sort(key=lambda x: -x[0])
    return ranked


# ------------------------------------------------------------------ show mode

def tilt_azimuth_deg(R_tool0: np.ndarray) -> float:
    """Azimuth (deg, 0..360, from base +X towards +Y) of the horizontal part of the knife axis; 0 when vertical."""
    a = knife_axis_world(R_tool0)
    if math.hypot(a[0], a[1]) < 1e-9:
        return 0.0
    return math.degrees(math.atan2(a[1], a[0])) % 360.0


def show_wanted_azimuth(k: int, n: int, direction: int = 1, az0_deg: float = 0.0) -> float:
    """Wanted tilt azimuth (deg, 0..360) of show pose ``k`` of ``n`` going round in ``direction`` (1 / -1)."""
    if direction not in (1, -1):
        raise ValueError("direction must be 1 or -1")
    return (az0_deg + direction * 360.0 * k / n) % 360.0


def order_show_candidates(cands: Sequence[Tuple[str, np.ndarray]], k: int, n: int,
                          shown_R: Sequence[np.ndarray], min_sep_deg: float, az0_deg: float = 0.0,
                          ref_R: Optional[np.ndarray] = None,
                          direction: int = 1) -> List[Tuple[float, str, np.ndarray]]:
    """Candidates for show pose ``k`` (0-based) of ``n``, best first: [(azimuth distance deg, label, R)].

    The wanted tilt azimuth is ``az0_deg + direction * 360 k / n`` (direction 1 or -1: the way round).  Candidates are ordered by the angular distance of
    their tilt azimuth from it (ties, to 0.5 deg: nearest to ``ref_R`` first, a reachability heuristic) and
    must be at least ``min_sep_deg`` from every rotation in ``shown_R`` and their tilt azimuth at least
    ``180 / n`` deg from the azimuth of every shown pose (so the n poses spread over the directions).
    """
    want = show_wanted_azimuth(k, n, direction, az0_deg)
    shown_az = [tilt_azimuth_deg(Rs) for Rs in shown_R]
    min_az = 180.0 / max(1, n)
    out = []
    for label, R in cands:
        if any(angle_between_deg(R, Rs) < min_sep_deg for Rs in shown_R):
            continue
        az = tilt_azimuth_deg(R)
        if any(abs((az - sa + 180.0) % 360.0 - 180.0) < min_az for sa in shown_az):
            continue
        dz = abs((tilt_azimuth_deg(R) - want + 180.0) % 360.0 - 180.0)
        tie = angle_between_deg(R, ref_R) if ref_R is not None else 0.0
        out.append((dz, label, R, tie))
    out.sort(key=lambda x: (round(x[0] * 2.0) / 2.0, x[3]))
    return [(d, label, R) for d, label, R, _t in out]


def show_prediction(R_target: np.ndarray, r_show, r_best) -> Tuple[float, float]:
    """(horizontal mm, vertical mm) of where the REAL tip stops relative to the commanded tip, if ``r_best``
    is the true pivot point and the arm was commanded with ``r_show``.

    The commanded tip is p = pose_pos + R r_show; the real tip is pose_pos + R r_best = p - R (r_show - r_best).
    Vertical > 0 means the real tip is higher than the commanded one.
    """
    d = np.asarray(R_target, float) @ (np.asarray(r_show, float) - np.asarray(r_best, float))
    real_minus_cmd = -d
    return float(np.hypot(real_minus_cmd[0], real_minus_cmd[1])) * 1000.0, float(real_minus_cmd[2]) * 1000.0


# ------------------------------------------------------------------ trajectory checks and retiming

def raw_path_problems(q: np.ndarray, max_jump_rad: float = 0.1, max_joint6_travel_rad: float = math.pi,
                      joint6_index: int = 5) -> List[str]:
    """Reasons to reject a joint path ``q`` (N x 6); empty list = fine."""
    q = np.asarray(q, dtype=float)
    out: List[str] = []
    if q.ndim != 2 or q.shape[0] < 2:
        return ["path has fewer than 2 points"]
    if not np.all(np.isfinite(q)):
        return ["non-finite joint value"]
    d = np.abs(np.diff(q, axis=0))
    jmax = float(d.max())
    if jmax > max_jump_rad:
        k, j = np.unravel_index(int(np.argmax(d)), d.shape)
        out.append(f"joint jump {jmax:.3f} rad > {max_jump_rad} between points {k} and {k + 1} (joint{j + 1})")
    travel6 = float(d[:, joint6_index].sum())
    if travel6 > max_joint6_travel_rad:
        out.append(f"joint6 travel {travel6:.2f} rad > pi")
    return out


def retime(q: np.ndarray, v_max: float, a_max: float = 0.4, dt: float = 0.04, ramp_frac: float = 0.6):
    """Re-time a joint path (N x J) so |v| <= v_max and |a| <= a_max for every joint.

    The geometric path (piecewise linear through ``q``) is kept; only the time law changes:
    a trapezoid in the path length s = cumulative max-abs joint step (|dq_j/ds| <= 1, so every joint
    speed is <= ds/dt).  The ramp acceleration is ``ramp_frac * a_max``; if the sampled accelerations
    still exceed ``a_max`` the profile is slowed until they do not.

    Returns (t, pos, vel, acc), all sampled at ``dt`` (plus the exact end); velocities are central
    differences of the sampled positions (zero at both ends), accelerations differences of those.
    """
    q = np.asarray(q, dtype=float)
    keep = [0]
    for k in range(1, len(q)):
        if float(np.abs(q[k] - q[keep[-1]]).max()) > 1e-7:
            keep.append(k)
    q = q[keep]
    n_j = q.shape[1]
    if len(q) < 2:
        t = np.array([0.0, 0.5])
        pos = np.vstack([q[0], q[0]])
        z = np.zeros_like(pos)
        return t, pos, z, z.copy()
    seg = np.abs(np.diff(q, axis=0)).max(axis=1)
    s_k = np.concatenate([[0.0], np.cumsum(seg)])
    S = float(s_k[-1])

    def build(v, a):
        if S >= v * v / a:
            T = S / v + v / a
            t_acc = v / a
        else:
            T = 2.0 * math.sqrt(S / a)
            v = a * T / 2.0
            t_acc = T / 2.0
        n = max(2, int(math.ceil(T / dt)) + 1)
        t = np.linspace(0.0, T, n)
        s = np.empty_like(t)
        for i, ti in enumerate(t):
            if ti < t_acc:
                s[i] = 0.5 * a * ti * ti
            elif ti <= T - t_acc:
                s[i] = 0.5 * a * t_acc * t_acc + v * (ti - t_acc)
            else:
                td = T - ti
                s[i] = S - 0.5 * a * td * td
        s = np.clip(s, 0.0, S)
        s[0], s[-1] = 0.0, S
        pos = np.column_stack([np.interp(s, s_k, q[:, j]) for j in range(n_j)])
        vel = np.gradient(pos, t, axis=0)
        vel[0] = 0.0
        vel[-1] = 0.0
        acc = np.gradient(vel, t, axis=0)
        return t, pos, vel, acc

    v, a = float(v_max), ramp_frac * float(a_max)
    for _ in range(60):
        t, pos, vel, acc = build(v, a)
        if float(np.abs(vel).max()) <= v_max * (1 + 1e-9) and float(np.abs(acc).max()) <= a_max:
            return t, pos, vel, acc
        v *= 0.9
        a *= 0.9
    raise ValueError("could not re-time the path inside the velocity/acceleration caps")


# ------------------------------------------------------------------ blade box and block

def blade_box_corners_tool0(r_tool0) -> np.ndarray:
    """The 8 corners (m, in igus_tool0) of the knife_c_blade collision box, as the URDF macro builds it.

    Replicates knife_c_tool.macro.xacro (blade_collision): K origin = seat front face centre, K rotated
    by rpy 0 -pi/6 0; box = blade slab AND the TCP point with a 1 mm margin on every side.
    """
    r = np.asarray(r_tool0, dtype=float)
    k0 = np.array([0.04745 - 0.5 * 0.1708, -0.092262, -0.05511 + math.sqrt(3.0) / 2.0 * 0.1708])
    Rk = R_TIP_IN_TOOL0
    tcp_k = Rk.T @ (r - k0)
    bm = 0.001
    x0, x1 = min(-0.0005, tcp_k[0]) - bm, max(0.0005, tcp_k[0]) + bm
    y0, y1 = min(-0.002, tcp_k[1]) - bm, max(0.002, tcp_k[1]) + bm
    z0, z1 = min(0.0, tcp_k[2]) - bm, max(0.0144, tcp_k[2]) + bm
    corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    return (Rk @ corners.T).T + k0


def blade_box_lowest_below_pivot(R_tool0: np.ndarray, r_tool0) -> float:
    """How far (m) the lowest corner of the blade box is below the pivot point for orientation R_tool0
    (negative = the whole box is above the pivot)."""
    c = blade_box_corners_tool0(r_tool0)
    z = (R_tool0 @ (c - np.asarray(r_tool0)).T).T[:, 2]
    return float(-z.min())


def blade_clearance_above_block(R_tool0: np.ndarray, r_tool0, stop_above_m: float) -> float:
    """Height (m) of the lowest blade-box corner above the block's top surface when the pivot point is
    ``stop_above_m`` above the dimple bottom."""
    return stop_above_m - blade_box_lowest_below_pivot(R_tool0, r_tool0) - BLOCK_RIM_ABOVE_PIVOT_M


def block_collision_boxes(pivot, half_m: float = 0.062, depth_m: float = BLOCK_TOP,
                          yaw_rad: Optional[float] = None):
    """Collision boxes for the pivot block with the dimple used at ``pivot`` (dimple 3, block x = +24 mm).

    Returns [(name, centre xyz, yaw, size xyz)].  yaw_rad None (unknown block yaw): ONE square box centred
    on the pivot, half side ``half_m`` (>= the farthest riser point from dimple 3: hypot(59, 18) = 61.7 mm),
    top surface at the rim, ``depth_m`` thick (down to the table).  With a yaw (rotation of the block x axis
    about base +Z) the real shape is used: riser, boss slab and flange.
    """
    px, py, pz = (float(v) for v in pivot)
    top = pz + BLOCK_RIM_ABOVE_PIVOT_M
    if yaw_rad is None:
        return [("pivot_block", np.array([px, py, top - depth_m / 2.0]), 0.0,
                 np.array([2 * half_m, 2 * half_m, depth_m]))]
    u = np.array([math.cos(yaw_rad), math.sin(yaw_rad)])
    c0 = np.array([px, py]) - BLOCK_PITCH * u          # block centre (dimple 3 at +24 mm)
    table = top - BLOCK_TOP
    out = []
    parts = [("pivot_block", BLOCK_L_MID, BLOCK_W, BLOCK_H_DECK, 0.0),
             ("pivot_block_bosses", 2 * BLOCK_PITCH + BLOCK_BOSS_D, BLOCK_BOSS_D, BLOCK_BOSS_H, BLOCK_H_DECK),
             ("pivot_block_flange", BLOCK_L_FLANGE, BLOCK_W, BLOCK_T_FLANGE, 0.0)]
    for name, lx, ly, lz, z0 in parts:
        out.append((name, np.array([c0[0], c0[1], table + z0 + lz / 2.0]), yaw_rad, np.array([lx, ly, lz])))
    return out
