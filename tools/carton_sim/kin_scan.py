#!/usr/bin/env python3
"""Sensitivity scan of the kinematic diagnosis (episode 0001): box shifted in the world (dx, dy) around placement d and arm lift values.
    python kin_scan.py --eps-dir <episodes_real> --out DIR"""
import argparse, json, os
import kin_diagnosis as kd

ap = argparse.ArgumentParser()
ap.add_argument("--eps-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--episode", default="real_0001")
a = ap.parse_args()
ep = os.path.join(a.eps_dir, a.episode)
cases = [("dy", dy, -0.11, (kd.D_POSE[0], kd.D_POSE[1] + dy, 90.0)) for dy in (-0.04, -0.02, -0.01, 0.01, 0.02, 0.04)]
cases += [("dx", dx, -0.11, (kd.D_POSE[0] + dx, kd.D_POSE[1], 90.0)) for dx in (-0.04, -0.02, 0.02, 0.04)]
cases += [("yaw", dyw, -0.11, (kd.D_POSE[0], kd.D_POSE[1], 90.0 + dyw)) for dyw in (-5.0, 5.0)]
cases += [("lift", lf, lf, kd.D_POSE) for lf in (-0.12, -0.13, -0.14, -0.15, -0.17, -0.2003)]
out = []
for kind, v, lift, bp in cases:
    s, _, _ = kd.run(ep, bp, lift, a.out, f"scan_{kind}_{v}")
    out.append(dict(kind=kind, value=v, lift=lift, box_pose=list(bp), engaged=s["steps_engaged_at_seam"], closest_s_mm=s.get("closest_seam_s_mm"), closest_dz_mm=s.get("closest_seam_dz_mm"),
                    sweep_theta_max=s["sweep_theta_max_deg"], lift_like=s["lift_like"], min_dz=s["min_dz_mm"], frac_inside_box=s["frac_inside_box"],
                    pen_finger=s["pen_max_mm"]["finger"], pen_link6=s["pen_max_mm"]["link6"], pen_smc=s["pen_max_mm"]["smc body"], pen_l45=s["pen_max_mm"]["link4/5/motor5"]))
    print(out[-1], flush=True)
json.dump(out, open(os.path.join(a.out, "scan_summary.json"), "w"), indent=1)
