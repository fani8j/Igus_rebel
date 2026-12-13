#!/usr/bin/env python
"""Render stills and short videos for the flap-collision check (panels model).

  stack  : close-up of a top corner with the two flap layers (taped box, settled), still
  toppush: taped top push (video + stills)
  open   : untaped major flap pushed up from below (video + stills)
"""
import argparse
import os
import time

import imageio.v2 as imageio
import mujoco
import numpy as np

import carton_model as cm
import push_test as pt


def make_cam(lookat, dist, az, el):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = dist, az, el
    return cam


class Shot:
    def __init__(self, model, size=(720, 960)):
        self.r = mujoco.Renderer(model, *size)
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
        self.frames = []

    def grab(self, data, cam):
        self.r.update_scene(data, cam, self.opt)
        return self.r.render().copy()


def settle(rig, T=1.5):
    for _ in range(int(T / rig.dt)):
        rig.step(0.0)
        rig.contact_force()


def run(outdir, which):
    os.makedirs(outdir, exist_ok=True)
    cm.set_log_dir(outdir)
    paths = []
    if "stack" in which:
        cfg = cm.load_config()
        rig = pt.Rig(cfg, "flap")
        settle(rig)
        L, W, H = cfg["carton"]["size"]
        zt = rig.verts(0)[:, 2].max()
        shot = Shot(rig.model)
        shots = (("stack_corner_a", make_cam([L / 2 - 0.06, W / 2 - 0.06, zt], 0.32, 135, -30), False),
                 ("stack_corner_xray_a", make_cam([L / 2 - 0.06, W / 2 - 0.06, zt], 0.32, 135, -30), True),
                 ("stack_corner_xray_b", make_cam([L / 2 - 0.08, 0.0, zt], 0.45, 160, -40), True),
                 ("stack_edge_lowangle", make_cam([L / 2 - 0.02, 0.0, zt], 0.22, 90, -4), False),
                 ("stack_overview", make_cam([0, 0, zt - 0.05], 1.0, 140, -35), False))
        rgba0 = rig.model.flex_rgba.copy()
        for name, cam, xray in shots:
            rig.model.flex_rgba[:] = rgba0
            if xray:                       # major flaps semi-transparent: the minor flaps underneath show
                rig.model.flex_rgba[1, 3] = 0.3
            pth = os.path.join(outdir, name + ".png")
            imageio.imwrite(pth, shot.grab(rig.data, cam))
            paths.append(pth)
        rig.model.flex_rgba[:] = rgba0
    if "toppush" in which:
        cfg = cm.load_config(overrides={"push.indentation": 0.020, "push.speed": 0.02})
        rig = pt.Rig(cfg, "top")
        settle(rig)
        rig.select_vertices()
        L, W, H = cfg["carton"]["size"]
        zt = rig.verts(0)[:, 2].max()
        shot = Shot(rig.model)
        cam = make_cam([0.0, 0.0, zt - 0.02], 0.75, 125, -32)
        frames = []
        q_end = rig.gap + 0.020
        t_push = q_end / 0.02
        n = int((2 * t_push + 0.4) / rig.dt)
        every = max(1, int(round(1 / (25 * rig.dt))))
        for i in range(n):
            t = i * rig.dt
            q = min(0.02 * t, q_end) if t < t_push + 0.2 else max(0.0, q_end - 0.02 * (t - t_push - 0.2))
            rig.step(q)
            rig.contact_force()
            if i % every == 0:
                frames.append(shot.grab(rig.data, cam))
            if abs(t - t_push) < rig.dt:
                pth = os.path.join(outdir, "toppush_peak.png")
                imageio.imwrite(pth, shot.grab(rig.data, cam))
                paths.append(pth)
        pth = os.path.join(outdir, "toppush.mp4")
        imageio.mimsave(pth, frames, fps=25)
        paths.append(pth)
    if "open" in which:
        cfg = cm.load_config(overrides={"taped": False})
        shot = None
        frames = []
        state = {"next": 0.0}
        cam = make_cam([0.0, 0.0, 0.12], 1.15, 55, -22)
        grabs = {}
        marks = [("open_1_majors_mid_swing", 2.0), ("open_2_majors_hanging", 5.5), ("open_3_all_open", 11.5)]

        def hook(rig, t):
            nonlocal shot
            if shot is None:
                shot = Shot(rig.model)
            if t >= state["next"]:
                frames.append(shot.grab(rig.data, cam))
                state["next"] += 1 / 25
            for name, tm in marks:
                if name not in grabs and t >= tm:
                    pth = os.path.join(outdir, name + ".png")
                    imageio.imwrite(pth, shot.grab(rig.data, cam))
                    grabs[name] = pth
                    paths.append(pth)

        res = pt.open_flaps(cfg, force=1.0, t_push=3.0, t_total=6.0, hook=hook)
        rig = res["rig"]
        L, W, H = cfg["carton"]["size"]
        zt = rig.verts(0)[:, 2].max()
        ztop = zt
        for name, c in (("open_corner_closeup", make_cam([L / 2 + 0.01, W / 2 + 0.01, ztop - 0.06], 0.55, 30, -20)),
                        ("open_corner_closeup_b", make_cam([0.0, W / 2 + 0.02, ztop - 0.05], 0.7, 60, -15)),
                        ("open_corner_closeup_c", make_cam([L / 2 - 0.05, W / 2 + 0.01, ztop - 0.02], 0.35, 20, -35)),
                        ("open_flap_rest_overview_top", make_cam([0.0, 0.0, ztop - 0.1], 1.0, 90, -50))):
            pth = os.path.join(outdir, name + ".png")
            imageio.imwrite(pth, shot.grab(rig.data, c))
            paths.append(pth)
        pth = os.path.join(outdir, "open_flaps.mp4")
        imageio.mimsave(pth, frames, fps=25)
        paths.append(pth)
        print("open: final angles", {k: round(v, 1) for k, v in res["final"].items()},
              "min clearance %s mm, flap-flap %.2f mm" % ({k: round(v * 1e3, 2) for k, v in res["flap_wall_clearance_min_m"].items()},
                                                          res["min_flap_contact_dist_m"] * 1e3))
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--which", nargs="+", default=["stack", "toppush", "open"])
    a = ap.parse_args()
    for p in run(a.outdir, a.which):
        print(p)
