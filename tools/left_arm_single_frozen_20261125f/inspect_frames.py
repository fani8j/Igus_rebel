"""Pure math of the inspect poses (no ROS): the BOX frame of a snapshot and the tool pose relative to it.

BOX frame: origin = the left-face seam crossing S (seam_start projected on the left top edge line, as left_geometry.left_face_frame),
x = along the edge (back_left -> front_left, in the top plane), z = surface normal (up), y = z x x.
A taught tool pose is stored as T_box_tool; `inspect go` rebuilds the target as BOX_new * T_box_tool from a fresh snapshot, so the
view follows the box when it is moved or rotated."""
import math

import numpy as np

import left_geometry as lg


def quat_to_matrix(q):
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if not n > 0.0:
        raise lg.GeometryError("zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(r):
    """xyzw, w >= 0."""
    t = float(np.trace(r))
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        q = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        q = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        q = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        q = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    q = np.array(q) / np.linalg.norm(q)
    return tuple(float(v) for v in (q if q[3] >= 0 else -q))


def pose_matrix(position, quat_xyzw):
    t = np.eye(4)
    t[:3, :3] = quat_to_matrix(quat_xyzw)
    t[:3, 3] = np.asarray(position, dtype=float)
    return t


def matrix_pose(t):
    return [float(v) for v in t[:3, 3]], matrix_to_quat(t[:3, :3])


def box_frame(points, normal):
    """4x4 T_base_box of a snapshot (points dict + normal as left_geometry.read_snapshot returns them)."""
    frame = lg.left_face_frame(points, normal)
    z = frame["normal"]
    x = frame["along"]
    x = x - (x @ z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    t = np.eye(4)
    t[:3, 0], t[:3, 1], t[:3, 2], t[:3, 3] = x, y, z, frame["S"]
    return t


def tool_in_box(t_base_box, t_base_tool):
    return np.linalg.inv(t_base_box) @ t_base_tool


def target_in_base(t_base_box_new, t_box_tool):
    return t_base_box_new @ t_box_tool


def pose_error(a, b):
    """(position error mm, rotation error deg) between two 4x4 poses."""
    dp = float(np.linalg.norm(a[:3, 3] - b[:3, 3])) * 1e3
    r = a[:3, :3].T @ b[:3, :3]
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0))))
    return dp, angle


def trajectory_refusal(names, points, current, goal, max_step_rad=0.5, max_j6_travel_rad=math.pi,
                       start_tol=0.005, end_tol=0.002):
    """'' when a planned joint trajectory (list of position lists in `names` order) is acceptable, else the reason:
    starts at the current joints, ends on the goal, no joint step above max_step_rad, joint6 travel <= pi (the wrist gate)."""
    if len(points) < 2:
        return "the plan has fewer than 2 points"
    arr = np.array(points, dtype=float)
    if not np.all(np.isfinite(arr)) or arr.shape[1] != len(names):
        return "the plan has non-finite or incomplete waypoints"
    cur = np.array([current[n] for n in names])
    tgt = np.array([goal[n] for n in names])
    if float(np.max(np.abs(arr[0] - cur))) > start_tol:
        return f"the plan does not start at the measured joints ({float(np.max(np.abs(arr[0] - cur))):.4f} rad off)"
    if float(np.max(np.abs(arr[-1] - tgt))) > end_tol:
        return f"the plan does not end on the goal joints ({float(np.max(np.abs(arr[-1] - tgt))):.4f} rad off)"
    steps = np.abs(np.diff(arr, axis=0))
    if float(steps.max()) > max_step_rad:
        return f"a joint jumps {float(steps.max()):.2f} rad between two waypoints (limit {max_step_rad} rad)"
    if "joint6" in names:
        travel = float(steps[:, names.index("joint6")].sum())
        if travel > max_j6_travel_rad:
            return f"joint6 travels {travel:.2f} rad (limit pi: the wrist gate)"
    return ""
