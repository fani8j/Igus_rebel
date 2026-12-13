"""Head-camera (Orbbec Gemini 336, 'camera_link' of the dual-arm hand-eye calibration) and tool wrist-camera rendering for sim-vs-real comparisons.

Head camera pose in the rig world: world <- left base (LEFT_BASE_XYZ0 + lift, Rz(-90 deg)) <- camera_link (calibration yaml, in the left-base frame) <- Orbbec optical
rotation rpy(-pi/2, 0, -pi/2). The real images are 960 x 540; intrinsics = the rig USD camera (focalLength 16.78527 mm on a 36 mm aperture = 94 deg HFOV),
square pixels, principal point at the centre (the bundle gives no distortion / intrinsics for the real camera: ASSUMPTION, checked only by eye).
The wrist camera (`wrist_view`) is the Yahboom USB camera on the tool: its pose and FOV are NOT in the bundle (assumed: at the camera body's front face, pitched
`pitch_deg` down from link6 -X, 100 deg HFOV), so wrist renders are for a rough comparison only.
"""
import math
import os

import mujoco
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
LEFT_BASE_XYZ0 = np.array([0.228209, -0.179297, 1.1093])      # build_v3.py: USD arm_left_mount at lift = slider = 0
IMG_W, IMG_H = 960, 540
FX = 16.78527 / 36.0 * IMG_W


def _rpy(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def _tf(xyz, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, xyz
    return T


def head_camera_T(lift=-0.2003, calib=None):
    """4x4 world <- optical frame (x right, y down, z forward) of the head camera."""
    cal = yaml.safe_load(open(calib or os.path.join(HERE, "arm_assets", "dual_arm_calibration_current.yaml")))["dual_arm_calibration"]["camera_link"]
    # camera_link is identical in the old and the current calibration file; the head camera is fixed to the stand, the left base moves with the lift:
    # the calibration was taken at lift -0.2, so the camera pose in the world is the lift -0.2 one whatever the lift is now.
    t_w_l = _tf(LEFT_BASE_XYZ0 + [0, 0, -0.2], _rpy((0, 0, -math.pi / 2)))
    return t_w_l @ _tf(cal["xyz"], _rpy(cal["rpy"])) @ _tf([0, 0, 0], _rpy((-math.pi / 2, 0, -math.pi / 2)))


def project(P, T_w_cam=None, fx=FX):
    T = head_camera_T() if T_w_cam is None else T_w_cam
    P = np.atleast_2d(P)
    p = (np.linalg.inv(T) @ np.c_[P, np.ones(len(P))].T)[:3]
    return np.c_[fx * p[0] / p[2] + IMG_W / 2, fx * p[1] / p[2] + IMG_H / 2], p[2]


def _render_free(model, data, pos, fwd, up_hint, W, H, hfov_deg, brighten=True, roll_up=None):
    model.vis.global_.offwidth, model.vis.global_.offheight = max(W, model.vis.global_.offwidth), max(H, model.vis.global_.offheight)
    model.vis.global_.fovy = math.degrees(2 * math.atan(math.tan(math.radians(hfov_deg) / 2) * H / W))
    if brighten:
        model.vis.headlight.ambient[:] = 0.45
        model.vis.headlight.diffuse[:] = 0.7
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    fwd = np.asarray(fwd, float) / np.linalg.norm(fwd)
    cam.lookat[:] = np.asarray(pos) + fwd
    cam.distance = 1.0
    cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.elevation = math.degrees(math.asin(fwd[2]))
    r = mujoco.Renderer(model, H, W)
    r.update_scene(data, cam)
    if roll_up is not None:          # explicit camera up vector (a rolled camera): overwrite the scene's GL cameras (pos / forward / up are used by render())
        up = np.asarray(roll_up, float)
        up = up - fwd * (up @ fwd)
        for c in r.scene.camera:
            c.pos[:], c.forward[:], c.up[:] = pos, fwd, up / np.linalg.norm(up)
    img = r.render().copy()
    r.close()
    return img


def head_view(model, data, T=None, W=IMG_W, H=IMG_H, hfov_deg=None):
    """RGB uint8 (H, W, 3) render from the calibrated head camera (the free camera has no roll: the calibration's 2 deg roll is ignored). Defaults = the legacy
    960 x 540 render with the rig USD's 94 deg HFOV. T: world <- optical 4x4 (default head_camera_T()); round 6 passes a 640 x 480 view (the recorder's 4:3 centre crop) and its own HFOV."""
    T = head_camera_T() if T is None else T
    R = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    if hfov_deg is None:
        hfov_deg = math.degrees(2 * math.atan(IMG_W / 2 / FX))
    return _render_free(model, data, T[:3, 3], R @ np.array([0, 0, -1.0]), R @ np.array([0, 1.0, 0]), W, H, hfov_deg)


def wrist_view(model, data, link6_pos, link6_R, pos6=(-0.054, 0.0, 0.131), pitch_deg=24.0, W=640, H=360, hfov_deg=100.0):
    p = math.radians(pitch_deg)
    fwd = link6_R @ np.array([-math.cos(p), 0.0, -math.sin(p)])
    return _render_free(model, data, link6_pos + link6_R @ np.asarray(pos6), fwd, link6_R @ np.array([0, 0, 1.0]), W, H, hfov_deg)


# ---- round 6: the wrist camera of the LEHF20 tool (Yahboom on the gripper top), pose from fit_wrist_camera.py; frame F of tool C -> link6: x6 = y_F - 1.5, y6 = 115.3 - x_F, z6 = z_F + 131.5 (mm)
P_HINGE_F = np.array([115.0, -30.0, -2.8])
_M_F2L6 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_T_F2L6 = np.array([-1.5, 115.3, 131.5])


def wrist_cam_link6(tilt_deg, z0_mm, roll_deg=0.0, dpitch_deg=0.0, dyaw_deg=0.0):
    """(position m, right, down, forward) of the fitted wrist camera in the LINK6 frame (same model as fit_wrist_camera.camera: optical centre = P + z0 * z_c, the lens axis z_c
    pitched down by tilt about F x, image down = -y_c, rolled about the axis by roll, small residual pitch / yaw)."""
    t = math.radians(tilt_deg)
    zc, yc = np.array([0, -math.cos(t), -math.sin(t)]), np.array([0, -math.sin(t), math.cos(t)])
    fwd, down = zc.copy(), -yc
    right = np.cross(down, fwd)
    r = math.radians(roll_deg)
    right, down = math.cos(r) * right + math.sin(r) * down, -math.sin(r) * right + math.cos(r) * down
    for ang, k in ((dpitch_deg, right.copy()), (dyaw_deg, down.copy())):
        if ang:
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            rot = lambda v: v * c + np.cross(k, v) * s + k * (k @ v) * (1 - c)
            fwd, right, down = rot(fwd), rot(right), rot(down)
    pos_F = P_HINGE_F + z0_mm * zc
    return (_M_F2L6 @ pos_F + _T_F2L6) * 1e-3, _M_F2L6 @ right, _M_F2L6 @ down, _M_F2L6 @ fwd


def wrist_view_tool(model, data, link6_pos, link6_R, cam, W=640, H=480, hfov_deg=100.0):
    """Render from the fitted tool wrist camera; cam = wrist_cam_link6(...) (pos, right, down, forward in link6)."""
    pos, right, down, fwd = cam
    model.vis.map.znear = 0.002
    return _render_free(model, data, link6_pos + link6_R @ pos, link6_R @ fwd, -(link6_R @ down), W, H, hfov_deg, roll_up=-(link6_R @ down))
