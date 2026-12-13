#!/usr/bin/env python3
"""Round-6 markdown table of replay summary.json files (setup r6_lehf20_443; target flap = meta.json flap).   python summarize_r6.py DIR [DIR ...]"""
import glob
import json
import os
import sys

rows = ["| run | target flap | start open (physical) | lift | edge lift mm | final / max target deg | other flaps final deg | peak arm force max N | max pen mm | tunnelled | tracking err max (free) mrad | torque sat. peak (steps) | sim s | wall s | rt factor | NaN |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "*", "summary.json"))):
        s = json.load(open(f))
        t = s["flap_target"]
        oth = ", ".join(f"{k[3:]} {v:.0f}" for k, v in s["final_flap_deg"].items() if k != t)
        so = ",".join(k[3:] for k in s.get("start_open_effective", {})) or "-"
        el = ",".join(f"{v * 1e3:g}" for v in s["flap_edge_lift"].values()) or "0"
        rows.append(f"| {os.path.basename(os.path.dirname(f))} | {t[3:]} | {so} | {s['arm_lift_m']:+.3f} | {el} | {s['final_target_deg']:.1f} / {s['max_target_deg']:.1f} | {oth} | "
                    f"{s['peak_contact_force_arm_max_N']:.0f} | {s['max_penetration_arm_mm']:.1f} | {'YES' if s['tunnelled'] else 'no'} | {s['tracking_err_rad_max'] * 1e3:.0f} ({s['tracking_err_rad_max_no_contact'] * 1e3:.1f}) | "
                    f"{s['torque_limit_peak_fraction']:.2f} ({s['torque_limit_saturated_steps']}) | {s['sim_time_s']:.0f} | {s['wall_time_s']:.0f} | {s['real_time_factor']:.3f} | {s['nan']} |")
print("\n".join(rows))
