#!/usr/bin/env python3
"""Round 6: fit the tilt (and HFOV / optical-centre offset / small roll) of the real wrist_right camera (Yahboom USB camera on the LEHF20 gripper top,
cad/yahboom_gripper_mount_lehf20) by matching the silhouette of the two CLOSED finger v2 (rendered from the CAD) to the dark pixels of the real wrist images.
The fingers are rigid relative to the camera, so the finger silhouette is the same in every frame (consensus of many frames: a pixel is 'finger' when it is dark in
>= `--consensus` of the sampled frames of the episode group).

    python3 fit_wrist_camera.py --out DIR [--groups A B] [--tilts 5 10 15 20 25 30 35]        (system python3: numpy, scipy, trimesh, PIL, fast_simplification)

Camera model (frame F of the tool, mm; the same one cam_utils.wrist_view_tool uses): hinge P = (115, -30, -2.8); tilt t pitches the lens axis DOWN about F x:
z_c = (0, -cos t, -sin t), y_c = (0, -sin t, cos t), x_c = (1, 0, 0). Optical centre = P + z0 * z_c (z0 fitted, the lens tip is at z_c = 22). Image axes: forward = z_c, down =
-y_c (rotated about the axis by `roll` = fitted 0 / 90 / 180 / 270 + a small residual), right = down x forward. Pinhole, square pixels, principal point at the image centre,
no distortion. Images 640 x 480 (recorder: centre crop to 4:3, then resize), the optimisation runs on 160 x 120.
Groups: A = the 11-16 episodes (episodes_fast_443 real_0000 .. 0051), B = the 11-18 episodes (episodes_fast_443 real_0052 .. 0054 and every episodes_3cams_fast_443): the
operator re-tilted the camera between the two days (fingertip top edge at image row ~175 vs ~260).
"""
import argparse
import glob
import json
import math
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize

LID = "/home/farhan/lid_open/scripts/lid_open/"
CAD = "/home/farhan/igus_rebel_ros2/cad/yahboom_gripper_mount_lehf20/"
P_HINGE = np.array([115.0, -30.0, -2.8])
W0, H0, S = 640, 480, 6
Z0_LO, Z0_HI = -10.0, 30.0      # bounds of the optical-centre offset along the lens axis (mm from the hinge P); --z0 fixes it
W, H = W0 // S, H0 // S
TOUCH_MM = 2.415            # closed: each jaw moves in by 2.415 mm from the CAD open0 pose (pads touch, gap -4.83 mm -> 0)


def tilt_axes(t_deg):
    t = math.radians(t_deg)
    return np.array([1.0, 0, 0]), np.array([0, -math.sin(t), math.cos(t)]), np.array([0, -math.cos(t), -math.sin(t)])      # x_c, y_c, z_c in F


def load_fingers(max_faces=2000):
    import fast_simplification
    import trimesh
    out = []
    for j in (0, 1):
        m = trimesh.load(CAD + f"ref/asm20/finger20_{j}_open0.stl", process=True)
        v, f = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32), target_count=max_faces, agg=4)
        v = np.asarray(v, float)
        v[:, 0] += (-TOUCH_MM if j == 0 else TOUCH_MM) * (-1.0)       # finger_0 sits at lower x_F and moves toward +x_F when closing (jaw1 moves -x_F when OPENING)
        out.append((v, np.asarray(f, int)))
    return out


def camera(t_deg, z0, roll_deg, dpitch=0.0, dyaw=0.0):
    """(position, right, down, forward) in F (mm)."""
    xc, yc, zc = tilt_axes(t_deg)
    fwd, down = zc.copy(), -yc
    right = np.cross(down, fwd)
    r = math.radians(roll_deg)
    right, down = math.cos(r) * right + math.sin(r) * down, -math.sin(r) * right + math.cos(r) * down       # roll about the optical axis
    for ang, ax in ((dpitch, right), (dyaw, down)):                                                         # small mounting residuals
        if ang:
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            k = ax
            def rot(v):
                return v * c + np.cross(k, v) * s + k * (k @ v) * (1 - c)
            fwd, right, down = rot(fwd), rot(right), rot(down)
    return P_HINGE + z0 * zc, right, down, fwd


def render_mask(fingers, cam, hfov_deg, w=W, h=H):
    pos, right, down, fwd = cam
    fx = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    img = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(img)
    for v, f in fingers:
        d = v - pos
        z = d @ fwd
        u = fx * (d @ right) / np.maximum(z, 1e-6) + w / 2
        vv = fx * (d @ down) / np.maximum(z, 1e-6) + h / 2
        ok = (z[f] > 1.0).all(1)
        for tri in f[ok]:
            dr.polygon([(u[i], vv[i]) for i in tri], fill=255)
    return np.asarray(img) > 0


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def consensus(group, consensus_frac, step):
    eps = []
    for d in ("episodes_fast_443", "episodes_3cams_fast_443"):
        for ep in sorted(glob.glob(LID + d + "/real_[0-9]*")):
            n = int(os.path.basename(ep)[5:])
            g = "A" if (d == "episodes_fast_443" and n <= 51) else "B"
            if g == group and glob.glob(ep + "/images/wrist_right/*.jpg"):
                eps.append(ep)
    frames = [f for ep in eps for f in sorted(glob.glob(ep + "/images/wrist_right/*.jpg"))[::step]]
    acc = np.zeros((H0, W0))
    for f in frames:
        acc += np.asarray(Image.open(f).convert("L"), float) < 60
    acc /= len(frames)
    m = acc >= consensus_frac
    small = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)) > 127
    return small, len(eps), len(frames), acc


def fit_group(group, fingers, tilts, rolls, consensus_frac, step, out):
    """Grid over tilt x HFOV x z0 x roll (bounded: z0 -10..30 mm, HFOV 40..130, roll 0 +-8 deg), the best cell per tilt is polished with Nelder-Mead (bounded by clipping)."""
    real, neps, nfr, acc = consensus(group, consensus_frac, step)
    Image.fromarray((acc * 255).astype(np.uint8)).save(os.path.join(out, f"real_darkfrac_{group}.png"))
    print(f"group {group}: {neps} episodes, {nfr} frames, finger pixels {real.sum()} of {real.size}", flush=True)
    rows, best_all = [], None
    clip = lambda p: (float(np.clip(p[0], Z0_LO, Z0_HI)), float(np.clip(p[1], 40, 130)), float(np.clip(p[2], -8, 8)))
    for t in tilts:
        def cost(p, t=t):
            z0, hf, rr = clip(p)
            return -iou(render_mask(fingers, camera(t, z0, rr), hf), real)
        cells = sorted((cost((z0, hf, rr)), z0, hf, rr) for z0 in sorted({Z0_LO, 0.5 * (Z0_LO + Z0_HI), Z0_HI, 15.0 if Z0_LO <= 15.0 <= Z0_HI else Z0_LO}) for hf in (50.0, 70.0, 90.0, 110.0, 130.0) for rr in (-6.0, 0.0, 6.0))[:2]
        best = None
        for c0, z0, hf, rr in cells:
            r = minimize(cost, [z0, hf, rr], method="Nelder-Mead", options=dict(xatol=0.2, fatol=1e-4, maxiter=60, initial_simplex=np.array(
                [[z0, hf, rr], [z0 + 5, hf, rr], [z0, hf + 6, rr], [z0, hf, rr + 2.0]])))
            if best is None or r.fun < best[0]:
                best = (r.fun, t, 0.0, *clip(r.x))
        rows.append(dict(tilt=t, iou=-best[0], roll=best[5], z0=best[3], hfov=best[4]))
        print(f"  tilt {t:5.1f}: IoU {-best[0]:.3f}  roll {best[5]:7.2f}  z0 {best[3]:5.1f} mm  hfov {best[4]:6.1f}", flush=True)
        if best_all is None or best[0] < best_all[0]:
            best_all = best
    return real, rows, best_all


def refine(real, fingers, start, out, group):
    """free tilt + hfov + z0 + roll + dpitch + dyaw from the best grid candidate"""
    _, t, roll, z0, hf, rr = start

    def cost(p):
        t_, z0_, hf_, r_, dp, dy = (float(np.clip(p[0], 3, 40)), float(np.clip(p[1], Z0_LO, Z0_HI)), float(np.clip(p[2], 40, 130)), float(np.clip(p[3], -8, 8)),
                                    float(np.clip(p[4], -6, 6)), float(np.clip(p[5], -6, 6)))
        return -iou(render_mask(fingers, camera(t_, z0_, r_, dp, dy), hf_), real)
    p0 = [t, z0, hf, roll + rr, 0.0, 0.0]
    sim = [p0] + [list(np.array(p0) + np.eye(6)[i] * d) for i, d in enumerate((2.0, 6.0, 8.0, 3.0, 2.0, 2.0))]
    r = minimize(cost, p0, method="Nelder-Mead", options=dict(xatol=0.05, fatol=1e-5, maxiter=150, initial_simplex=np.array(sim)))
    t_, z0_, hf_, r_, dp, dy = (float(np.clip(r.x[0], 3, 40)), float(np.clip(r.x[1], Z0_LO, Z0_HI)), float(np.clip(r.x[2], 40, 130)), float(np.clip(r.x[3], -8, 8)),
                                float(np.clip(r.x[4], -6, 6)), float(np.clip(r.x[5], -6, 6)))
    res = dict(tilt_deg=t_, z0_mm=z0_, hfov_deg=hf_, roll_deg=r_, dpitch_deg=dp, dyaw_deg=dy, iou=-r.fun)
    m = render_mask(fingers, camera(t_, z0_, r_, dp, dy), hf_)
    img = np.zeros((H, W, 3), np.uint8)
    img[real & m] = (255, 255, 255)
    img[real & ~m] = (255, 60, 60)           # real only
    img[~real & m] = (60, 160, 255)          # sim only
    Image.fromarray(img).resize((W * 3, H * 3), Image.NEAREST).save(os.path.join(out, f"overlap_{group}.png"))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--groups", nargs="+", default=["A", "B"])
    ap.add_argument("--tilts", nargs="+", type=float, default=[5, 10, 15, 20, 25, 30, 35])
    ap.add_argument("--rolls", nargs="+", type=float, default=[0, 90, 180, 270])
    ap.add_argument("--consensus", type=float, default=0.9)
    ap.add_argument("--z0", type=float, default=None, help="fix the optical-centre offset along the lens axis (mm from the hinge; the lens tip is at 22)")
    ap.add_argument("--frame-step", type=int, default=25)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global Z0_LO, Z0_HI
    if a.z0 is not None:
        Z0_LO = Z0_HI = a.z0
    fingers = load_fingers()
    result = {}
    for g in a.groups:
        real, rows, best = fit_group(g, fingers, a.tilts, a.rolls, a.consensus, a.frame_step, a.out)
        ref = refine(real, fingers, best, a.out, g)
        print(f"group {g} REFINED (free tilt): {json.dumps(ref)}", flush=True)
        result[g] = dict(grid=rows, refined=ref, consensus=a.consensus)
    json.dump(result, open(os.path.join(a.out, "wrist_camera_fit.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
