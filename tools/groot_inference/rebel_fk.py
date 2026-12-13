#!/usr/bin/env python3
"""
rebel_fk.py
------------------------------------------------------------
Forward kinematics of one igus ReBeL arm (igus_rebel2_arm_macro.xacro), pure numpy, no ROS needed.
Computes the pose of <prefix>link6 in the <prefix>base_link frame: it depends only on the arm geometry,
not on the mounting (calibrated_mounts.yaml), gantry / sliders or tool (knife_tool_c); shared by both arms.

GR00T EEF format (gr00t/data/types.py ActionFormat.XYZ_ROT6D, state_action/pose.py):
    eef_9d = [x, y, z, r00, r01, r02, r10, r11, r12]   (meters; rot6d = first two rows of the rotation matrix, row-major)

    python3 scripts/lid_open/rebel_fk.py 0.1 0.2 1.0 0 0.9 0   # print the link6 pose for these joint angles

The chain constants were copied from the expanded xacro (2026-11-08, prefix arm_right_). If the xacro changes,
update CHAIN and cross-check with PyKDL (see git log or _check_against_urdf below).
"""
import sys

import numpy as np

# (origin xyz, origin rpy, axis); axis None = fixed joint. Order: base_link -> link6.
CHAIN = [
    ((0.0, 0.0, 0.1462), (0.0, 0.0, 3.1416), None),                         # J_motor1
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),                    # joint1
    ((0.0, -0.0225000000000001, 0.106), (0.0, 0.0, 0.0), None),             # J_motor2
    ((0.0, 0.049, 0.0), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),                 # joint2
    ((0.0, -0.049, 0.24152), (0.0, 0.0, 0.0), None),                        # J_motor3
    ((0.0, 0.0225, 0.0), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),                # joint3
    ((0.0013449814287804, 0.0, 0.105479407401356), (0.0, 0.0, 0.0), None),  # J_motor4
    ((0.0, 0.0, 0.052), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),                  # joint4
    ((0.0, -0.0182, 0.142), (0.0, 0.0, 0.0), None),                         # J_motor5
    ((0.0, 0.0182, 0.0), (0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),                # joint5
    ((0.0, 0.0, 0.0768), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),                 # joint6
]
EEF_NAMES = ["eef_x", "eef_y", "eef_z", "eef_r00", "eef_r01", "eef_r02", "eef_r10", "eef_r11", "eef_r12"]


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, q):
    """Batched Rodrigues: axis (3,), q (N,) -> (N,3,3)."""
    k = np.asarray(axis, float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    s, c = np.sin(q)[:, None, None], np.cos(q)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def fk(q):
    """q (N,6) or (6,) joint angles (rad) -> (N,4,4) or (4,4) homogeneous transform of link6 in base_link."""
    q = np.asarray(q, float)
    single = q.ndim == 1
    q = np.atleast_2d(q)
    n = len(q)
    T = np.tile(np.eye(4), (n, 1, 1))
    j = 0
    for xyz, rpy, axis in CHAIN:
        F = np.eye(4)
        F[:3, :3] = _rpy(*rpy)
        F[:3, 3] = xyz
        T = T @ F
        if axis is not None:
            R = np.tile(np.eye(4), (n, 1, 1))
            R[:, :3, :3] = _axis_angle(axis, q[:, j])
            T = T @ R
            j += 1
    return T[0] if single else T


def eef_9d(q):
    """q (N,6) -> (N,9) [xyz, rot6d] (rot6d = first two rows of R, row-major, same as GR00T pose.py _matrix_to_rot6d)."""
    T = fk(np.atleast_2d(q))
    return np.concatenate([T[:, :3, 3], T[:, :2, :3].reshape(len(T), 6)], axis=1).astype(np.float32)


def _check_against_urdf(urdf_path, n=2000, seed=0):
    """Build the chain from the URDF with PyKDL (independent of CHAIN), compare on random joint angles,
    return the max position / rotation error. Needs PyKDL from ROS."""
    import xml.etree.ElementTree as ET
    import PyKDL as kdl
    joints = {j.find("child").get("link"): j for j in ET.parse(urdf_path).getroot().findall("joint")}
    links, link = [], "arm_right_link6"
    while link != "arm_right_base_link":
        j = joints[link]
        links.append(j)
        link = j.find("parent").get("link")
    # URDF convention: apply each joint origin, then rotate q about its axis; chain KDL Frame / Rotation products
    rng = np.random.default_rng(seed)
    qs = rng.uniform(-np.pi, np.pi, (n, 6))
    ours = fk(qs)
    perr = rerr = 0.0
    for q, T in zip(qs, ours):
        F = kdl.Frame()
        k = 0
        for j in reversed(links):
            o = j.find("origin")
            xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
            rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
            F = F * kdl.Frame(kdl.Rotation.RPY(*rpy), kdl.Vector(*xyz))
            if j.get("type") != "fixed":
                ax = [float(v) for v in j.find("axis").get("xyz").split()]
                F = F * kdl.Frame(kdl.Rotation.Rot(kdl.Vector(*ax), q[k]))
                k += 1
        p = np.array([F.p[i] for i in range(3)])
        R = np.array([[F.M[i, c] for c in range(3)] for i in range(3)])
        perr = max(perr, np.abs(p - T[:3, 3]).max())
        rerr = max(rerr, np.abs(R - T[:3, :3]).max())
    return perr, rerr


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        print("max |dp| = %.2e m, max |dR| = %.2e" % _check_against_urdf(sys.argv[2]))
    elif len(sys.argv) == 7:
        np.set_printoptions(precision=4, suppress=True)
        print(fk([float(v) for v in sys.argv[1:]]))
    else:
        sys.exit(__doc__)
