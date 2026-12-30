#!/usr/bin/env python3
"""cuRobo MotionGen transits for the frontal LINEAR-sweep video plan (simulation only; GPU; never with Isaac).  NEW script (copy of tools/scan_frontal_cuplan.py + a per-hop `shift`).
A hop may carry `shift` (m): rigid shift of the WHOLE ROBOT along the cabinet X axis toward +X (the AMR parked beside its nominal pose); the cabinet is then moved -shift along the robot x axis in the cuRobo world (as SCAN_SHIFT in tools/scan_frontal_sweep.py).
Input = hops json of tools/scan_frontal_plan.py prep (list of dict(name, start, goal, lift, sl, exclude)); each hop is planned in the world of its goal lift / left slider (per-arm model locked at those values), the right arm at home as
world cuboids (+3 mm), activation distance 15 mm, N runs, the shortest successful joint path is kept.  Planning times / successes are written for the report.
  TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext nice -n 19 python3 tools/scan_frontal_video_cuplan.py --hops <in.json> --out <out.json> --n 5
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moveit_sample_pick as msp  # noqa: E402
import scan_pick_lib as sl  # noqa: E402
import curobo_planner as cp  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hops', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--activation', type=float, default=0.015)
    a = ap.parse_args()
    os.nice(19)
    hops = json.load(open(a.hops))
    m = msp.Model(plan_path=sl.PLAN_D)
    objs = msp.build_scene(m)
    pick = m.p
    free = torch.cuda.mem_get_info()[0] / 2 ** 20
    print('GPU free MiB', free, flush=True)
    assert free > 4000, 'less than 4 GB free: stop'
    planners = {}
    out = []
    for h in hops:
        act = h.get('activation', a.activation)
        key = (round(h['lift'], 4), round(h['sl'], 4), act)
        if key not in planners:
            for k in list(planners):
                del planners[k]
            torch.cuda.empty_cache()
            pl = dict(pick)
            pl['lift'] = [h['lift'], h['lift']]
            pl['slider_left'] = h['sl']
            planners[key] = cp.CuPlanner(pl, objs, m.Rcw, m.tcw, activation=act, accel=5.24, tsteps=64, arms=('left',), verbose=True)
        P = planners[key]
        P.tcw = np.asarray(m.tcw, float) - float(h.get('shift', 0.0)) * np.asarray(m.Rcw, float)[:, 0]
        P.set_world(P.obb_cuboids('right', np.zeros(6), 'Rhome', 0.003), exclude=set(h.get('exclude', [])))
        best, rows = None, []
        for rep in range(a.n):
            t0 = time.time()
            r = P.plan_js('left', np.asarray(h['start']), np.asarray(h['goal']), time_dilation=0.6, max_attempts=10)
            row = dict(rep=rep, ok=bool(r['success']), status=r['status'], plan_time_s=round(r['total_time_s'], 3), wall_s=round(time.time() - t0, 3))
            if r['success']:
                q = np.asarray(r['positions'], float)
                keep = np.concatenate([[True], np.abs(np.diff(q, axis=0)).max(axis=1) > 1e-4])
                keep[-1] = True
                q = q[keep]
                q[0] = np.asarray(h['start'])
                if np.abs(q[-1] - np.asarray(h['goal'])).max() > 1e-12:
                    q = np.vstack([q, np.asarray(h['goal'])])
                row['travel'] = float(np.abs(np.diff(q, axis=0)).sum())
                if best is None or row['travel'] < best[0]:
                    best = (row['travel'], q)
            rows.append(row)
        print(h['name'], 'lift', round(h['lift'], 3), 'sl', round(h['sl'], 3), [(r['ok'], r.get('travel'), r['plan_time_s']) for r in rows], flush=True)
        out.append(dict(h, ok=best is not None, runs=rows, positions=None if best is None else best[1].tolist(), travel=None if best is None else best[0]))
        Path(a.out).write_text(json.dumps(dict(activation_m=a.activation, gpu_free_mib_at_start=free, hops=out), indent=1))
    print('done; failed:', [o['name'] for o in out if not o['ok']], 'gpu peak MiB', torch.cuda.max_memory_reserved() / 2 ** 20)


if __name__ == '__main__':
    main()
