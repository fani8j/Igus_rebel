#!/usr/bin/env python3
"""Markdown table of replay summary.json files.   python summarize_r2.py DIR [DIR ...]   (every subdir with a summary.json)"""
import glob
import json
import os
import sys

rows = ["| run | tool / opening | box pose used | base shift mm | final / max LidFront deg | peak F arm max / sum N | max pen mm | tunnelled | tracking err max (free) mrad | carton shift mm / yaw deg | torque sat. |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "*", "summary.json"))):
        s = json.load(open(f))
        sh = [round(v * 1e3) for v in s.get("base_offset_world_m", [0, 0, 0])]
        bp = s["box_pose"]
        rows.append(f"| {os.path.basename(os.path.dirname(f))} | {s['gripper']} {s.get('jaw_opening_mm')} | {bp[0]:.3f},{bp[1]:.3f},{bp[2]:.1f} | {sh} | "
                    f"{s['final_front_deg']:.1f} / {s['max_front_deg']:.1f} | {s['peak_contact_force_arm_max_N']:.0f} / {s['peak_contact_force_arm_sum_N']:.0f} | "
                    f"{s['max_penetration_arm_mm']:.1f} | {'YES' if s['tunnelled'] else 'no'} | {s['tracking_err_rad_max'] * 1e3:.0f} ({s['tracking_err_rad_max_no_contact'] * 1e3:.2f}) | "
                    f"{s['carton_max_displacement_mm']:.0f} / {s['carton_final_yaw_change_deg']:.1f} | {s['torque_limit_peak_fraction']:.2f} |")
print("\n".join(rows))
