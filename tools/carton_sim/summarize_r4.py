#!/usr/bin/env python3
"""Round-4 markdown table of replay summary.json files (columns of summarize_r3 + hold, lift, carton lift / dz, final flap angles).
    python summarize_r4.py DIR [DIR ...]   (run names: real_000N_<placement>_lift<L>_<hold>)"""
import glob
import json
import os
import sys

rows = ["| run | hold | lift m | final / max LidFront deg | max LidBack / LidRight / LidLeft deg | peak F arm max / sum N | max pen mm | tunnelled | tracking err max (free) mrad | "
        "carton max shift mm / yaw deg / max dz mm | torque sat. (steps) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "*", "summary.json"))):
        s = json.load(open(f))
        mf = s["max_flap_deg"]
        rows.append(f"| {os.path.basename(os.path.dirname(f))} | {s.get('carton_hold')} | {s.get('arm_lift_m')} | "
                    f"{s['final_front_deg']:.1f} / {s['max_front_deg']:.1f} | {mf['LidBack']:.1f} / {mf['LidRight']:.1f} / {mf['LidLeft']:.1f} | "
                    f"{s['peak_contact_force_arm_max_N']:.0f} / {s['peak_contact_force_arm_sum_N']:.0f} | {s['max_penetration_arm_mm']:.1f} | {'YES' if s['tunnelled'] else 'no'} | "
                    f"{s['tracking_err_rad_max'] * 1e3:.0f} ({s['tracking_err_rad_max_no_contact'] * 1e3:.2f}) | "
                    f"{s['carton_max_displacement_mm']:.0f} / {s['carton_final_yaw_change_deg']:.1f} / {s.get('carton_max_dz_mm', float('nan')):.0f} | "
                    f"{s['torque_limit_peak_fraction']:.2f} ({s['torque_limit_saturated_steps']}) |")
print("\n".join(rows))
