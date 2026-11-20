"""Placement helpers: frame C -> link6 (T_LC), module point clouds / meshes, bag-cup TCP frames."""
import math
import numpy as np, trimesh
import params as P
import parts as pa
from meshlib_local import to_mesh


def frame_from(origin, axis, seat_normal):
    """T_LC: x_C = cup axis (out), z_C = seat normal (made orthogonal), y_C = z x x"""
    x = np.asarray(axis, float); x /= np.linalg.norm(x)
    z = np.asarray(seat_normal, float); z = z - (z @ x) * x; z /= np.linalg.norm(z)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, 0] = x; T[:3, 1] = y; T[:3, 2] = z; T[:3, 3] = origin
    return T


def rpy_xyz(T):
    R = T[:3, :3]
    sy = math.hypot(R[0, 0], R[1, 0])
    if sy > 1e-9:
        r = math.atan2(R[2, 1], R[2, 2]); p = math.atan2(-R[2, 0], sy); y = math.atan2(R[1, 0], R[0, 0])
    else:
        r = math.atan2(-R[1, 2], R[1, 1]); p = math.atan2(-R[2, 0], sy); y = 0.0
    return (T[0, 3], T[1, 3], T[2, 3]), (r, p, y)


_CACHE = {}


def module_meshes(size=None, outlet=+1, tol=0.1):
    """frame-C meshes of the module: dict name -> trimesh (cached)"""
    key = (size or P.CUP_SIZE, outlet, tol)
    if key not in _CACHE:
        parts = pa.build_module(size, outlet)
        _CACHE[key] = {d['name']: (d['kind'], to_mesh(d['shape'], tol=tol, ang=0.2)) for d in parts}
    return _CACHE[key]


def lip_frame_C(size=None):
    """cup lip centre in C (uncompressed) and the cup axis"""
    c = P.CUPS[size or P.CUP_SIZE]
    return np.array([P.X_END + c['height'], 0.0, P.Z_AX])


def tcp_frames(T_LC, size=None):
    """link6 -> cup_tcp (uncompressed lip centre, z = cup axis out, x = seat-normal projection... fixed: x_tcp = z_C (seat normal), y_tcp = z_tcp x x_tcp) and the compressed one (-10 mm along z)"""
    lip = lip_frame_C(size)
    zt = np.array([1.0, 0, 0]); xt = np.array([0, 0, 1.0]); yt = np.cross(zt, xt)
    Rc = np.column_stack([xt, yt, zt])
    T_C_tcp = np.eye(4); T_C_tcp[:3, :3] = Rc; T_C_tcp[:3, 3] = lip
    Tc = np.eye(4); Tc[:3, :3] = Rc; Tc[:3, 3] = lip - np.array([P.COMPRESSED_STROKE, 0, 0])
    return T_LC @ T_C_tcp, T_LC @ Tc
