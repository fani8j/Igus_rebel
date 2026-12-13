#!/usr/bin/env python3
"""Markdown table of replay summaries:  python summarize_replays.py RUNDIR [RUNDIR ...]   (every <RUNDIR>/*/summary.json)"""
import glob
import json
import os
import sys

rows = []
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "*", "summary.json"))):
        s = json.load(open(f))
        rows.append((os.path.basename(os.path.dirname(f)), s))
print("| run | gripper | crush | final / max LidFront deg | >90 deg | peak F arm max / sum N | max pen mm | tunnelled | tracking err max (free) mrad | carton shift mm | torque sat. | rt factor |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, s in rows:
    print(f"| {n} | {s['gripper']} | {'on' if s['crush'] else 'off'} | {s['final_front_deg']:.1f} / {s['max_front_deg']:.1f} | {'YES' if s['success_front_gt_90'] and not s['tunnelled'] else 'no'} | "
          f"{s['peak_contact_force_arm_max_N']:.0f} / {s['peak_contact_force_arm_sum_N']:.0f} | {s['max_penetration_arm_mm']:.1f} | {'YES' if s['tunnelled'] else 'no'} | "
          f"{s['tracking_err_rad_max'] * 1e3:.0f} ({s['tracking_err_rad_max_no_contact'] * 1e3:.2f}) | {s['carton_max_displacement_mm']:.0f} | {s['torque_limit_peak_fraction']:.2f} | {s['real_time_factor']:.3f} |")
