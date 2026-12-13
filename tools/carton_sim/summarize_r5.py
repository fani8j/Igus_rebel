#!/usr/bin/env python3
"""Round-5 markdown table of replay summary.json files (closed gripper; run names: real_000N_<config>).
    python summarize_r5.py DIR [DIR ...]"""
import glob
import json
import os
import sys

rows = ["| run | jaws | hold | seam flap_gap mm (clear) | arm collision | edge lift mm | final / max LidFront deg | max LidBack / LidRight / LidLeft deg | peak prong force N (arm max / sum N) | "
        "prong under LidFront edge (t s / s) | max pen mm | tunnelled | tracking err max (free) mrad | carton shift mm / dz mm | torque sat. peak (steps) | jaw gap mm / clamp N |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, "*", "summary.json"))):
        s = json.load(open(f))
        mf = s["max_flap_deg"]
        gap = s["flap_gap_m"] * 1e3
        lift = ",".join(f"{v * 1e3:g}" for v in s["flap_edge_lift"].values()) or "0"
        ug = f"yes ({s['prong_under_front_first_t_s']:.1f} / {s['prong_under_front_duration_s']:.2f})" if s["prong_under_front"] else "no"
        gr, cr = s["jaw_gap_mm_range_during_run"], s["finger_clamp_force_N_range"]
        rows.append(f"| {os.path.basename(os.path.dirname(f))} | {s['jaw_mode']} | {s.get('carton_hold')} | {gap:g} ({gap - 6:g}) | {s['collision_mode']} | {lift} | "
                    f"{s['final_front_deg']:.1f} / {s['max_front_deg']:.1f} | {mf['LidBack']:.1f} / {mf['LidRight']:.1f} / {mf['LidLeft']:.1f} | "
                    f"{s['peak_prong_force_N']:.0f} ({s['peak_contact_force_arm_max_N']:.0f} / {s['peak_contact_force_arm_sum_N']:.0f}) | {ug} | {s['max_penetration_arm_mm']:.1f} | {'YES' if s['tunnelled'] else 'no'} | "
                    f"{s['tracking_err_rad_max'] * 1e3:.0f} ({s['tracking_err_rad_max_no_contact'] * 1e3:.1f}) | "
                    f"{s['carton_max_displacement_mm']:.0f} / {s.get('carton_max_dz_mm', float('nan')):.0f} | {s['torque_limit_peak_fraction']:.2f} ({s['torque_limit_saturated_steps']}) | "
                    f"{gr[0]:.2f}..{gr[1]:.2f} / {cr[0]:.0f}..{cr[1]:.0f} |")
print("\n".join(rows))
