#!/usr/bin/env python3
"""Round 6: refit the head camera (pose + HFOV) of the NEWER real episodes so the sim box lands where the real box is in the real head image (640 x 480 = the recorder's
4:3 centre crop of the 1920 x 1080 colour image). The calibration used so far (`cam_utils.head_camera_T`, dual_arm_calibration_current.yaml, 94 deg HFOV on the 960 x 540
image) makes the sim box ~1.3x too large in these images, and the camera was moved between 2026-11-16 and 2026-11-18, so two groups are fitted (A = episodes_fast_443
real_0000..0051, B = 0052..0054 + every episodes_3cams_fast_443).

Cost = 1 - IoU between (real: cardboard-coloured pixels = hue 15..50 deg, saturation 0.2..0.65, value > 0.25) and (sim: the carton flexes, rendered in magenta, + the box side
walls), evaluated only outside the real arm (black / orange pixels, dilated) and outside the sim arm. The arm and its cables hide part of the box, so the box mask is only
compared where the arm is not. Free parameters: camera translation (3) and rotation (3) in its own optical frame on top of the starting pose, HFOV.
    MUJOCO_GL=egl python fit_head_camera.py --out DIR [--groups A B] [--episodes-per-group 5]            (venv python)
Result: DIR/head_camera_fit.json  {group: {T_world_optical (4x4), hfov_deg, iou_before, iou_after}}.
"""
import argparse
import colorsys
import glob
import json
import math
import os

import mujoco
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.optimize import minimize

import arm_model as am
import cam_utils as cu

LID = "/home/farhan/lid_open/scripts/lid_open/"
W, H = 640, 480
BOX_NOMINAL = dict(length=0.443, width=0.306, height=0.343)


def episodes(group, n):
    eps = []
    for d in ("episodes_fast_443", "episodes_3cams_fast_443"):
        for ep in sorted(glob.glob(LID + d + "/real_[0-9]*")):
            k = int(os.path.basename(ep)[5:])
            g = "A" if (d == "episodes_fast_443" and k <= 51) else "B"
            if g == group:
                eps.append(ep)
    return eps[:: max(1, len(eps) // n)][:n]


def real_masks(img):
    a = np.asarray(img.convert("RGB"), float) / 255.0
    mx, mn = a.max(2), a.min(2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    hue = np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) % 360
    card = (hue > 15) & (hue < 50) & (sat > 0.2) & (sat < 0.66) & (mx > 0.25)
    arm = (mx < 0.22) | ((sat > 0.7) & (mx > 0.3))
    return card, binary_dilation(arm, iterations=6)


class Scene:
    def __init__(self, ep):
        meta = json.load(open(ep + "/meta.json"))
        so = {"LidBack": 180.0} if "3cams" in ep else None
        self.sc = am.build_arm_scene(meta["box_pose"], BOX_NOMINAL, crush=False, start_open=so,
                                     overrides={"arm.gripper": "tool_c_lehf20_r6", "arm.lift": -0.103, "scene.lid_top_z": 1.078, "carton.target_spacing": 0.05})
        m, d = self.sc.model, self.sc.data
        q = json.loads(open(ep + "/steps.jsonl").readline())["joints"]
        self.sc.set_arm_q([q[n] for n in am.JOINT_NAMES])
        self.sc.set_jaws()
        mujoco.mj_forward(m, d)
        for f in range(m.nflex):
            m.flex_rgba[f] = [1, 0, 1, 1]
        for g in range(m.ngeom):
            if m.geom_group[g] == 3:
                continue
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 and m.geom_group[g] == 1:
                continue
        m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
        self.r = mujoco.Renderer(m, H, W)
        self.real = Image.open(ep + "/images/head/000000.jpg")
        self.card, self.arm = real_masks(self.real)

    def render(self, T, hfov):
        m, d = self.sc.model, self.sc.data
        m.vis.global_.fovy = math.degrees(2 * math.atan(math.tan(math.radians(hfov) / 2) * H / W))
        R = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        fwd, up = R @ np.array([0, 0, -1.0]), R @ np.array([0, 1.0, 0])
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = T[:3, 3] + fwd
        cam.distance = 1.0
        cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
        cam.elevation = math.degrees(math.asin(fwd[2]))
        self.r.update_scene(d, cam)
        return self.r.render().copy()

    def cost(self, T, hfov):
        img = self.render(T, hfov).astype(int)
        mag = (img[..., 0] > 90) & (img[..., 2] > 90) & (img[..., 1] < 0.6 * np.minimum(img[..., 0], img[..., 2]))
        ign = self.arm
        a, b = self.card & ~ign, mag & ~ign
        return 1.0 - float((a & b).sum() / max((a | b).sum(), 1))


def pose_from(T0, p):
    dT = np.eye(4)
    rv = np.array(p[3:6])
    th = np.linalg.norm(rv)
    if th > 0:
        k = rv / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        dT[:3, :3] = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
    dT[:3, 3] = p[:3]
    return T0 @ dT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", nargs="+", default=["A", "B"])
    ap.add_argument("--episodes-per-group", type=int, default=5)
    ap.add_argument("--hfov0", type=float, default=94.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    T0 = cu.head_camera_T()
    for g in a.groups:
        scs = [Scene(e) for e in episodes(g, a.episodes_per_group)] if hasattr(a, "episodes_per_group") else []
        f = lambda p: float(np.mean([s.cost(pose_from(T0, p[:6]), p[6]) for s in scs]))
        p0 = [0, 0, 0, 0, 0, 0, a.hfov0]
        before = f(p0)
        print(f"group {g}: {len(scs)} episodes, start cost {before:.3f}", flush=True)
        best = None
        for trial in range(3):
            sim = [p0] + [list(np.array(p0) + np.eye(7)[i] * d) for i, d in enumerate((0.15, 0.15, 0.2, 0.05, 0.05, 0.05, 8.0))]
            r = minimize(f, p0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4, maxiter=250, initial_simplex=np.array(sim)))
            print(f"  trial {trial}: cost {r.fun:.3f} p {np.round(r.x, 3).tolist()}", flush=True)
            if best is None or r.fun < best.fun:
                best = r
            p0 = list(best.x)
        T = pose_from(T0, best.x[:6])
        res[g] = dict(T_world_optical=T.tolist(), hfov_deg=float(best.x[6]), iou_before=1 - before, iou_after=1 - float(best.fun), params=best.x.tolist(),
                      episodes=[os.path.basename(os.path.dirname(s.real.filename)) if hasattr(s.real, "filename") else "" for s in scs])
        for i, s in enumerate(scs):
            Image.fromarray(np.hstack([np.asarray(s.real.convert("RGB")), s.render(T, best.x[6])])).save(os.path.join(a.out, f"head_fit_{g}_{i}.jpg"))
    json.dump(res, open(os.path.join(a.out, "head_camera_fit.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
