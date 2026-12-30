#!/usr/bin/env python3
"""cuRobo MotionGen transits of the scan-then-pick plan (simulation only; GPU; NEVER together with Isaac Sim).  NEW script.
  TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext nice -n 19 python3 tools/scan_pick_cuplan.py --design tests/results/scan_pick/scan_design.json --out tests/results/scan_pick/scan_transits.json
One left-arm joint-goal transit per hop: home -> pose 0, pose i-1 -> pose i, last pose -> stage (the goal of L0 of the D plan).  Each hop is planned in the world at the lift of its goal (the arm is locked at that lift in the
per-arm model, static robot parts at that lift), activation distance 15 mm, the right arm at home as world cuboids (+3 mm), the 98-object scene incl. the target carton (the final hop excludes it as the D plan does).
N runs per hop, the shortest joint-travel success is kept.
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
import planner_compare_lib as lib  # noqa: E402
import scan_pick_lib as sl  # noqa: E402
import curobo_planner as cp  # noqa: E402
import curobo_robot_cfg as cc  # noqa: E402
import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--design', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--activation', type=float, default=0.015)
    a = ap.parse_args()
    os.nice(19)
    des = json.load(open(a.design))
    m = msp.Model(plan_path=sl.PLAN_D)
    objs = msp.build_scene(m)
    pick = m.p
    q_stage = np.array(m.seg('left', 'L0 ')['q'][-1])
    hops = []
    prev_q, prev_lift = np.zeros(6), pick['lift'][0]
    for i, p in enumerate(des['poses']):
        hops.append(dict(name=f'S{i}', start=prev_q, goal=np.array(p['q']), lift=p['lift'], exclude=()))
        prev_q = np.array(p['q'])
    hops.append(dict(name='Lstage', start=prev_q, goal=q_stage, lift=pick['lift'][0], exclude=('target_carton',)))
    out = []
    planners = {}
    for h in hops:
        key = round(h['lift'], 4)
        if key not in planners:
            for k in list(planners):                                                 # one MotionGen at a time (GPU memory)
                del planners[k]
            torch.cuda.empty_cache()
            pl = dict(pick)
            pl['lift'] = [h['lift'], h['lift']]
            planners[key] = cp.CuPlanner(pl, objs, m.Rcw, m.tcw, activation=a.activation, accel=5.24, tsteps=64, arms=('left',), verbose=True)
        P = planners[key]
        P.set_world(P.obb_cuboids('right', np.zeros(6), 'Rhome', 0.003), exclude=set(h['exclude']))
        best = None
        rows = []
        for rep in range(a.n):
            r = P.plan_js('left', h['start'], h['goal'], time_dilation=0.6, max_attempts=10)
            row = dict(rep=rep, ok=bool(r['success']), status=r['status'], plan_time_s=round(r['total_time_s'], 3))
            if r['success']:
                q = np.asarray(r['positions'], float)
                keep = np.concatenate([[True], np.abs(np.diff(q, axis=0)).max(axis=1) > 1e-4])
                keep[-1] = True
                q = q[keep]
                q[0] = h['start']
                if np.abs(q[-1] - h['goal']).max() > 1e-12:
                    q = np.vstack([q, h['goal']])
                row['travel'] = float(np.abs(np.diff(q, axis=0)).sum())
                if best is None or row['travel'] < best[0]:
                    best = (row['travel'], q)
            rows.append(row)
        print(h['name'], 'lift', round(h['lift'], 3), [(r['ok'], r.get('travel')) for r in rows], flush=True)
        out.append(dict(name=h['name'], lift=h['lift'], start=h['start'].tolist(), goal=h['goal'].tolist(), ok=best is not None, runs=rows, positions=None if best is None else best[1].tolist(), travel=None if best is None else best[0]))
    Path(a.out).write_text(json.dumps(dict(activation_m=a.activation, hops=out), indent=1))
    print('done; failed hops:', [o['name'] for o in out if not o['ok']])


if __name__ == '__main__':
    main()
