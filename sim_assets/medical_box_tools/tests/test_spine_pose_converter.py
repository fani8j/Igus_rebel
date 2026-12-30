"""Offline tests of tools/spine_pose_converter.py + tools/spine_pose_node.process on a synthetic flat spine row (no Isaac, no ROS):  python3 -m pytest -p no:anyio tests/test_spine_pose_converter.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
import spine_pose_converter as spc  # noqa: E402
import spine_pose_node as node  # noqa: E402
import vision_standin as vs  # noqa: E402


def scene(yaw_deg=0.0, noise=0.0, seed=0):
    """camera 0.8 m in front of a vertical wall of spines (plane y = 0.8 in the robot frame, rotated by yaw), looking along +y with a 20 deg downward tilt"""
    K = np.array([[900.0, 0, 640], [0, 900.0, 400], [0, 0, 1]])
    W, H = 1280, 800
    dist = np.zeros(5)
    R_rc = Rot.from_euler('x', 90 + 20, degrees=True).as_matrix() @ np.diag([1, 1, 1])
    # optical z forward = robot +y rotated down 20 deg; x right = robot +x; y down
    zc = np.array([0, np.cos(np.radians(20)), -np.sin(np.radians(20))])
    xc = np.array([1.0, 0, 0])
    yc = np.cross(zc, xc)
    R_rc = np.column_stack([xc, yc, zc])
    T_rc = np.eye(4)
    T_rc[:3, :3], T_rc[:3, 3] = R_rc, [0.0, 0.0, 1.0]
    n = Rot.from_euler('z', yaw_deg, degrees=True).as_matrix() @ np.array([0, -1.0, 0])          # normal toward the camera
    p0 = np.array([0.0, 0.8, 0.8])
    v, u = np.mgrid[0:H, 0:W]
    ray = np.stack([(u - 640) / 900.0, (v - 400) / 900.0, np.ones_like(u, float)], -1) @ R_rc.T
    s = ((p0 - T_rc[:3, 3]) @ n) / (ray @ n)
    depth = (s * (np.stack([(u - 640) / 900.0, (v - 400) / 900.0, np.ones_like(u, float)], -1)[..., 2])).astype(np.float32)
    depth += np.random.default_rng(seed).normal(0, noise, depth.shape).astype(np.float32)
    # spine: 16 mm wide, 220 mm tall, centre p0 (x = lateral along the plane, z up)
    x_ax = np.cross(-n, [0, 0, 1.0])
    corners = np.array([p0 + x_ax * sx * 0.008 + np.array([0, 0, 1.0]) * sz * 0.11 for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    cc = (np.linalg.inv(T_rc) @ np.column_stack([corners, np.ones(4)]).T).T[:, :3]
    uv = vs.project_pinhole(cc, K)
    return depth, K, dist, (W, H), T_rc, uv, p0, n


def test_flat_spine_pose():
    for yaw in (0.0, 4.0, -6.0):
        depth, K, dist, size, T_rc, uv, p0, n = scene(yaw, noise=0.001)
        out, q = node.process(depth, K, dist, size, T_rc, dict(point_uv=list(uv.mean(0)), corners_uv=uv.tolist(), product='accuforce'), spc.Config(anchor='centre', edge_refine=False))
        assert out is not None, q
        assert np.linalg.norm(out[:3, 3] - p0) < 0.003, (yaw, out[:3, 3], p0)
        yaw_est = np.degrees(np.arctan2(out[1, 0], out[0, 0]))
        assert abs(yaw_est - yaw) < 0.5, (yaw_est, yaw)


def test_rejects_wrong_size_and_bad_depth():
    depth, K, dist, size, T_rc, uv, p0, n = scene(0.0, noise=0.001)
    wide = uv.copy()
    wide[[1, 2], 0] += 40                      # box 3x too wide
    out, q = node.process(depth, K, dist, size, T_rc, dict(point_uv=list(wide.mean(0)), corners_uv=wide.tolist(), product='accuforce'), spc.Config(anchor='centre', edge_refine=False))
    assert out is None and 'width' in q['reasons']
    bad = depth.copy()
    bad[:] = 0.0
    out, q = node.process(bad, K, dist, size, T_rc, dict(point_uv=list(uv.mean(0)), corners_uv=uv.tolist(), product='accuforce'))
    assert out is None and q['reasons']
    out, q = node.process(depth, K, dist, size, T_rc, dict(point_uv=list(uv.mean(0)), corners_uv=uv.tolist(), product='nonexistent'))
    assert out is None
