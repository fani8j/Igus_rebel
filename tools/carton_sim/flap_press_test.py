#!/usr/bin/env python3
"""Round-5 diagnostic: static downward press on the near major flap (LidBack) of the closed carton in the arm scene (arm moved away, fixture hold), force ramp 0 -> Fmax N over 3 s
on the flap vertices under a 28 x 37 mm patch (the closed prong's footprint) at Body X = +x_mm from the seam, Y = 0. Reports the flap's downward deflection under the patch vs force and the
LidBack angle (negative = pushed into the box). Compare config variants: python flap_press_test.py --set carton.flap_wall_collision=false ...
    python flap_press_test.py [--x-mm 30] [--fmax 60] [--set k=v ...]"""
import argparse
import json

import mujoco
import numpy as np
import yaml

import arm_model as am

ap = argparse.ArgumentParser()
ap.add_argument("--x-mm", type=float, default=30.0)
ap.add_argument("--fmax", type=float, default=60.0)
ap.add_argument("--flap", default="LidBack")
ap.add_argument("--set", nargs="*", default=[])
a = ap.parse_args()
ov = {"arm.lift": -0.11, "scene.carton_hold": "fixture", "arm.base_offset_world": [0.0, 0.0, 1.5]}
ov.update({kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set})
sc = am.build_arm_scene((0.009, -0.6135, 90.0), dict(length=0.3927, width=0.2764, height=0.2944), overrides=ov)
m, d = sc.model, sc.data
sc.set_arm_q(np.array([0, 0.3, 0.6, 0, 0.8, 0.0]))
sc.set_jaws()
for _ in range(int(1.0 / sc.dt)):
    d.ctrl[sc.act_arm] = d.qpos[sc.qadr]
    mujoco.mj_step(m, d)
fv = sc.verts("fmaj")
fe, ro = sc.flap_sets[a.flap]
a0 = int(m.flex_vertadr[sc.flex["fmaj"]])
Pb = sc.world_to_body(fv)
sel = [i for i in range(len(fv)) if i + a0 in set(np.r_[fe, ro]) or True]
idx = [i for i in range(len(fv)) if abs(Pb[i, 1]) < 0.025 and abs(Pb[i, 0] - a.x_mm * 1e-3 * (1 if a.flap == "LidBack" else -1)) < 0.025 and Pb[i, 2] > 0.1]
body_of = lambda i: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"fmaj_{i}")
bids = [body_of(i) for i in idx]
print("patch vertices:", len(idx), "bodies", bids[:3], "Body xyz of the first:", Pb[idx[0]] if idx else None)
if not idx or min(bids) < 0:
    raise SystemExit("no patch")
z0 = np.mean([Pb[i, 2] for i in idx])
out = []
T = 3.0
steps = int(T / sc.dt)
for k in range(steps):
    F = a.fmax * (k + 1) / steps
    d.xfrc_applied[:] = 0
    for b in bids:
        d.xfrc_applied[b, 2] = -F / len(bids)
    d.ctrl[sc.act_arm] = sc.data.qpos[sc.qadr]
    mujoco.mj_step(m, d)
    if k % (steps // 12) == steps // 12 - 1:
        Pb = sc.world_to_body(sc.verts("fmaj"))
        dz = (np.mean([Pb[i, 2] for i in idx]) - z0) * 1e3
        out.append((F, dz, sc.flap_angles()[a.flap]))
for F, dz, ang in out:
    print(f"F {F:5.1f} N  patch dz {dz:7.2f} mm  {a.flap} angle {ang:6.2f} deg")
json.dump(out, open("/dev/stdout", "w")) if False else None
