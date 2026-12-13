#!/usr/bin/env python3
"""Round-5 contact diagnosis of one replay run dir (reads contacts.jsonl + replay.csv): at the moment the prong reaches the seam (TCP within `--seam-mm` of the LidFront free edge in Body X
and below `--dz-mm` above the lid top) and over a window after it, which geoms touch which board, the force on the board in the Body frame (normal direction), and the flap angles.
    python contact_report.py RUNDIR [--t0 S --t1 S] [--out file.md]"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--seam-mm", type=float, default=25.0)
    ap.add_argument("--dz-mm", type=float, default=12.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    summ = json.load(open(os.path.join(a.run, "summary.json")))
    rows = list(csv.DictReader(open(os.path.join(a.run, "replay.csv"))))
    T = np.array([float(r["t"]) for r in rows])
    tcp = np.array([[float(r["tcp_x"]), float(r["tcp_y"]), float(r["tcp_z"])] for r in rows])
    # TCP in the Body frame: z is the height relative to the Body origin (box centre = table + H/2); lid top in the Body frame
    ev = [json.loads(l) for l in open(os.path.join(a.run, "contacts.jsonl"))]
    out = []
    fe_X = -summ["flap_gap_m"] * 500.0 + 0.0       # LidFront free edge mid-surface (Body X, mm): -flap_gap / 2
    # reach = first log row where the prong tip is within seam-mm of the free edge in X and the tip height (relative to the lowest tip z so far / lid) is low: use tip z relative to the lid top
    zlid = (summ["lid_top_world_z"] - 0.73 - 0.5 * summ["box_size"]["height"]) * 1e3       # lid top in the Body frame (Body origin = table top + meta box height / 2)
    reach = None
    for i, r in enumerate(rows):
        x, z = tcp[i, 0] * 1e3, tcp[i, 2] * 1e3
        if abs(x - fe_X) < a.seam_mm and (z - zlid) < a.dz_mm:
            reach = i
            break
    t0 = a.t0 if a.t0 is not None else (T[reach] - 0.5 if reach is not None else 0.0)
    t1 = a.t1 if a.t1 is not None else t0 + 6.0
    out.append(f"# contact report {os.path.basename(a.run)}: window {t0:.1f}-{t1:.1f} s (seam reached at t = {T[reach]:.2f} s)" if reach is not None else f"# contact report {os.path.basename(a.run)}: seam NOT reached by the TCP criterion, window {t0:.1f}-{t1:.1f} s")
    out.append(f"final / max LidFront {summ['final_front_deg']:.1f} / {summ['max_front_deg']:.1f} deg, prong under LidFront: {summ['prong_under_front']}")
    out.append("")
    out.append("| t s | TCP Body x / y / z mm | LidFront / LidBack deg | contacts (geom group : board  F N  force-direction on the board (Body x, y, z)  pen mm) |")
    out.append("|---|---|---|---|")
    grp = lambda n: ("finger" if "finger" in n else "jaw" if "_jaw" in n else "link6" if "link6" in n else "link4/5/motor5" if any(k in n for k in ("link4", "link5", "motor5")) else "tool" if ("_t10_" in n or "_t20_" in n) else "other arm")
    for e in ev:
        if not (t0 <= e["t"] <= t1):
            continue
        agg = defaultdict(lambda: [0.0, np.zeros(3), 0.0])
        for c in e["contacts"]:
            k = (grp(c["g"]), c["board"])
            agg[k][0] += c["f"]
            agg[k][1] += c["f"] * np.array(c["n_body"])
            agg[k][2] = max(agg[k][2], c["pen_mm"])
        txt = "; ".join(f"{k[0]}:{k[1]} {v[0]:.1f} N ({v[1][0] / v[0]:+.2f}, {v[1][1] / v[0]:+.2f}, {v[1][2] / v[0]:+.2f}) {v[2]:.1f} mm" for k, v in sorted(agg.items(), key=lambda kv: -kv[1][0]))
        out.append(f"| {e['t']:.2f} | {e['tcp'][0]:.0f} / {e['tcp'][1]:.0f} / {e['tcp'][2]:.0f} | {e['flaps']['LidFront']:.1f} / {e['flaps']['LidBack']:.1f} | {txt} |")
    txt = "\n".join(out)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
