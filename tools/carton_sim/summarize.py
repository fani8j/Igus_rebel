#!/usr/bin/env python
"""Collect the headline numbers of a run_all.sh output dir into one dict / markdown. Usage: summarize.py OUTDIR [OTHER_OUTDIR]  (two dirs = side-by-side)."""
import csv
import json
import os
import re
import sys


def load(d):
    S = {}
    S["mujoco"] = open(os.path.join(d, "version.txt")).read().split()[-1]
    for name, sub, key in (("side", "side", "side"), ("top_taped", "top_taped", "top"), ("top_untaped", "top_untaped", "top")):
        r = json.load(open(os.path.join(d, sub, f"{key}_summary.json")))
        S[name] = r
    rows = list(csv.DictReader(open(os.path.join(d, "weight", "weight.csv"))))
    S["weight"] = rows
    dr = list(csv.DictReader(open(os.path.join(d, "dent", "dent_sweep.csv"))))
    S["dent"] = dr
    log = open(os.path.join(d, "dent.log")).read()
    m = re.search(r"exceeds 0.5 mm: ([0-9.]+) N", log)
    S["dent_onset_N"] = float(m.group(1)) if m else None
    S["flap_open"] = json.load(open(os.path.join(d, "flap_open", "flap_open_summary.json")))
    cv, se = os.path.join(d, "conv", "conv.jsonl"), os.path.join(d, "sens", "sens.jsonl")
    S["conv"] = [json.loads(l) for l in open(cv)] if os.path.exists(cv) else []
    S["sens"] = [json.loads(l) for l in open(se)] if os.path.exists(se) else []
    lg = os.path.join(d, "mujoco_log.txt")
    txt = open(lg).read() if os.path.exists(lg) else ""
    S["warnings"] = {"total": txt.count("WARNING"), "ill_conditioned": txt.count("ill-conditioned"), "singular": txt.count("too close to singular"),
                     "nan_qacc": txt.count("Nan, Inf")}
    return S


def headline(S):
    H = {}
    for k in ("side", "top_taped", "top_untaped"):
        r = S[k]
        H[f"{k}.k_elastic_0.2-0.8mm"] = r.get("stiffness_elastic_0p2_0p8mm_N_per_mm")
        H[f"{k}.k_initial"] = r["stiffness_initial_N_per_mm"]
        H[f"{k}.k_secant"] = r["stiffness_secant_N_per_mm"]
        H[f"{k}.k_fit"] = r["stiffness_fit_30_100_N_per_mm"]
        H[f"{k}.F_end"] = r["force_at_end_of_load"]
        H[f"{k}.wall_defl_end_mm"] = r["wall_deflection_at_end_of_load"] * 1e3
        H[f"{k}.F@10mm"] = r["force_at_wall_defl_10mm"]
        H[f"{k}.F@20mm"] = r["force_at_wall_defl_20mm"]
        H[f"{k}.peak_F"] = r["peak_contact_force"]
        H[f"{k}.residual_mm"] = r["residual_dent"] * 1e3
        H[f"{k}.rt"] = r["rt_factor"]
        H[f"{k}.flapflap_mm"] = (r["min_flap_flap_contact_dist_m"] or 0) * 1e3
        H[f"{k}.flapwall_mm"] = min(r["flap_wall_clearance_min_m"].values()) * 1e3
        H[f"{k}.rest_flapwall_Nmax"] = r["rest_contacts"]["flap_wall_force_max"]
    for r in S["weight"]:
        H[f"weight.{r['load_kg']}kg.depth_long_mm"] = float(r["depth_long_loaded_mm"])
        H[f"weight.{r['load_kg']}kg.residual_mm"] = float(r["residual_long_mm"])
    for r in S["dent"]:
        H[f"dent.depth{float(r['probe_depth_m'])*1e3:g}mm.residual_mm"] = float(r["residual_dent_m"]) * 1e3
        H[f"dent.depth{float(r['probe_depth_m'])*1e3:g}mm.peakF"] = float(r["peak_force_N"])
    H["dent.onset_0.5mm_N"] = S["dent_onset_N"]
    for k in ("fmaj", "fmin"):
        H[f"flap_open.{k}.peak_force_N"] = S["flap_open"][k]["peak_force_N"]
        H[f"flap_open.{k}.final_angle_deg"] = S["flap_open"][k]["final_angle_deg"]
        H[f"flap_open.{k}.mean_force_N"] = S["flap_open"][k]["mean_force_N"]
    for i, r in enumerate(S["conv"]):
        sp = r["ov"].get("carton.target_spacing")
        H[f"conv.{sp}.k_init"], H[f"conv.{sp}.k_secant"], H[f"conv.{sp}.rt"] = r["k_init"], r["k_secant"], r["rt"]
    for i, r in enumerate(S["sens"]):
        key = json.dumps(r["ov"], sort_keys=True)
        H[f"sens.{key}.k_init"], H[f"sens.{key}.k_secant"] = r["k_init"], r["k_secant"]
    for k, v in S["warnings"].items():
        H[f"log.{k}"] = v
    return H


def table(Hs, names):
    keys = list(Hs[0].keys())
    out = ["| number | " + " | ".join(names) + (" | change |" if len(Hs) == 2 else " |"), "|---|" + "---|" * (len(Hs) + (1 if len(Hs) == 2 else 0))]
    for k in keys:
        vals = [h.get(k) for h in Hs]
        f = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
        ch = ""
        if len(Hs) == 2 and all(isinstance(v, (int, float)) for v in vals) and vals[0] not in (0, None):
            c = (vals[1] - vals[0]) / abs(vals[0]) * 100
            ch = f"{c:+.1f}%" + (" **>5%**" if abs(c) > 5 else "")
        out.append(f"| {k} | " + " | ".join(f(v) for v in vals) + (f" | {ch} |" if len(Hs) == 2 else " |"))
    return "\n".join(out)


if __name__ == "__main__":
    dirs = sys.argv[1:]
    Hs = [headline(load(d)) for d in dirs]
    print(table(Hs, [load(d)["mujoco"] for d in dirs]))
