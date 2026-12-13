#!/usr/bin/env python
"""Side-push sweeps at the current settings: mesh convergence (conv) and fold-constraint sensitivity (sens). Writes <outdir>/<kind>.jsonl."""
import json
import os
import sys

import carton_model as cm
import push_test as pt

BASE = {"push.speed": 0.03, "push.indentation": 0.024, "push.hold": 0.1}
SWEEPS = {
    "conv": [{"carton.target_spacing": s} for s in (0.03, 0.02, 0.015)],
    "sens": [{"carton.fold_solimp": [0.95, 0.99, 0.001]}, {"carton.fold_solimp": [0.99, 0.999, 0.001]}, {},
             {"sim.timestep": 0.002, "carton.fold_solref": [0.004, 1.0]}],
}

if __name__ == "__main__":
    kind, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    cm.set_log_dir(outdir)
    out = open(os.path.join(outdir, f"{kind}.jsonl"), "w")
    for ov in SWEEPS[kind]:
        cfg = cm.load_config(overrides=dict(BASE, **ov))
        r = pt.run_scenario(cfg, "side", None, quiet=True)
        line = json.dumps(dict(ov=ov, nv=r["nv"], k_init=round(r["stiffness_initial_N_per_mm"], 2), k_secant=round(r["stiffness_secant_N_per_mm"], 2),
                               k_fit=round(r["stiffness_fit_30_100_N_per_mm"], 2), F10=round(r["force_at_wall_defl_10mm"], 1),
                               F_end=round(r["force_at_end_of_load"], 1), defl_end=round(r["wall_deflection_at_end_of_load"] * 1e3, 2),
                               travel=round(r["probe_travel_at_end_of_load_mm"], 1), peak=round(r["peak_contact_force"], 1),
                               resid=round(r["residual_dent"] * 1e3, 2), tunnel=r["probe_tunnelled_through_wall"], rt=round(r["rt_factor"], 3)))
        print(line, flush=True)
        out.write(line + "\n")
        out.flush()
