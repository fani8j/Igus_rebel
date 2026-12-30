"""Synthetic test of tools/charuco_calib_sim.py hand-eye (both modes), no Isaac:  python3 -m pytest -p no:anyio tests/test_charuco_calib_sim.py"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import charuco_calib_sim as cs  # noqa: E402


def rnd_T(rng, t_scale, ang_deg):
    return cs.T_of(Rot.from_rotvec(np.radians(rng.uniform(-ang_deg, ang_deg, 3))).as_matrix(), rng.uniform(-t_scale, t_scale, 3))


def make(mode, rng, spec, cam, n=20, noise=0.0):
    X = cs.T_of(Rot.from_euler('xyz', [170, 5, -80], degrees=True).as_matrix(), [0.3, 0.1, 1.5]) if mode == 'to_hand' else cs.T_of(Rot.from_euler('xyz', [0, 10, 30], degrees=True).as_matrix(), [0.03, 0.03, 0.1])
    Z = cs.T_of(Rot.from_euler('xyz', [10, -20, 5], degrees=True).as_matrix(), [0.1, -0.05, 0.12]) if mode == 'to_hand' else cs.T_of(Rot.from_euler('xyz', [180, 0, 0], degrees=True).as_matrix(), [0.6, 0.0, 0.4])
    P = cs.board_points(spec, np.arange(len(spec.board().getChessboardCorners())))
    views = []
    while len(views) < n:
        # board in camera: in front, facing the camera with tilt
        Tcb = cs.T_of(Rot.from_rotvec(np.radians(rng.uniform(-35, 35, 3))).as_matrix(), [rng.uniform(-.05, .05), rng.uniform(-.05, .05), rng.uniform(0.4, 0.8)] + np.array([-spec.size_m[0] / 2, spec.size_m[1] / 2, 0]) * 0)
        # make the board centre the origin of the above offset (board origin at the corner)
        Tcb[:3, 3] -= Tcb[:3, :3] @ np.array([spec.size_m[0] / 2, spec.size_m[1] / 2, 0])
        if mode == 'in_hand':
            T_rl = Z @ cs.inv_T(Tcb) @ cs.inv_T(X)            # Z = T_robot_board = T_rl X Tcb
        else:
            T_rl = X @ Tcb @ cs.inv_T(Z)                       # X Tcb = T_rl Z
        px = cam.project((Tcb[:3, :3] @ P.T).T + Tcb[:3, 3])
        if np.all((px[:, 0] > 20) & (px[:, 0] < cam.size[0] - 20) & (px[:, 1] > 20) & (px[:, 1] < cam.size[1] - 20)) and (Tcb[:3, :3] @ np.array([0, 0, 1]))[2] > 0.3:
            views.append(cs.View(px + rng.normal(0, noise, px.shape), np.arange(len(px)), cs.noisy_T(T_rl, rng, 0.5, 0.05) if noise else T_rl))
    return X, Z, views


def run(mode, noise):
    rng = np.random.default_rng(3)
    spec, cam = (cs.HEAD_BOARD, cs.HEAD_CAM) if mode == 'to_hand' else (cs.WRIST_BOARD, cs.WRIST_CAM)
    X, Z, views = make(mode, rng, spec, cam, noise=noise)
    r = cs.handeye(spec, views, cam.K, cam.dist, mode)
    return cs.pose_err(r['X'], X), cs.pose_err(r['Z'], Z), cs.pose_err(r['X_cf'], X)


def test_noise_free():
    for mode in ('to_hand', 'in_hand'):
        ex, ez, ecf = run(mode, 0.0)
        assert ex[0] < 0.05 and ex[1] < 0.01 and ez[0] < 0.05, (mode, ex, ez, ecf)


def test_noisy():
    for mode in ('to_hand', 'in_hand'):
        ex, ez, ecf = run(mode, 0.25)
        assert ex[0] < 3.0 and ex[1] < 0.3, (mode, ex, ez, ecf)


if __name__ == '__main__':
    for m in ('to_hand', 'in_hand'):
        print(m, run(m, 0.0), run(m, 0.25))
