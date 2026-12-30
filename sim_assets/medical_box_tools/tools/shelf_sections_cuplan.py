#!/usr/bin/env python3
"""cuRobo MotionGen transits of the shelf-section plans (simulation only; GPU; NEVER together with Isaac Sim).  NEW script, same method as tools/scan_frontal_cuplan.py / tools/planner_compare_curobo.py.
Input = hops json (list of dict(name, arm, start, goal, lift, sl, sr, world, exclude)); every hop is planned in the world of its lift / slider values (the planner locks them), activation distance 15 mm, N runs, the shortest
successful joint path is kept; planning times / successes are stored.  world = 'Rhome' | 'Lhome' (the other arm at home as world cuboids, +3 mm) | 'L6' (right arm at 4 states of the extract sweep + carton).
  TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1 nice -n 19 python3 tools/shelf_sections_cuplan.py --plan <par plan> --hops <in.json> --out <out.json> --n 5
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shelf_sections_lib as S  # noqa: E402
import moveit_sample_pick as msp  # noqa: E402
import planner_compare_curobo as pcc  # noqa: E402
import curobo_planner as cp  # noqa: E402
import torch  # noqa: E402


def run_hop(h, planners, objs, m, a):
    """plan one hop (N runs, shortest successful path kept); returns the hop dict with ok / runs / positions"""
    act = h.get('activation', a.activation)
    key = (round(h['lift'], 4), round(h['sl'], 4), round(h['sr'], 4), h['arm'], act)
    if key not in planners:
        for k in list(planners):
            del planners[k]
        torch.cuda.empty_cache()
        pl = dict(m.p)
        pl['lift'] = [h['lift'], h['lift']]
        pl['slider_left'] = h['sl']
        pl['slider_right'] = h['sr']
        planners[key] = cp.CuPlanner(pl, objs, m.Rcw, m.tcw, activation=act, accel=5.24, tsteps=64, arms=(h['arm'],), verbose=True)
    P = planners[key]
    w = h.get('world', 'Rhome')
    z = np.zeros(6)
    if w == 'Rhome':
        P.set_world(P.obb_cuboids('right', z, 'Rhome', 0.003), exclude=set(h.get('exclude', [])))
    elif w == 'Lhome':
        P.set_world(P.obb_cuboids('left', z, 'Lhome', 0.003), exclude=set(h.get('exclude', [])))
    else:
        P.set_world(pcc.world_for(P, m, 'L6', 0.003), exclude=set(h.get('exclude', [])))
    best, rows = None, []
    for rep in range(a.n):
        t0 = time.time()
        r = P.plan_js(h['arm'], np.asarray(h['start']), np.asarray(h['goal']), time_dilation=0.6, max_attempts=10)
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
    print(h['name'], h['arm'], 'lift', round(h['lift'], 3), 'sl', round(h['sl'], 3), [(r['ok'], r.get('travel'), r['plan_time_s']) for r in rows], flush=True)
    return dict(h, ok=best is not None, runs=rows, positions=None if best is None else best[1].tolist(), travel=None if best is None else best[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True, help='parallel pick plan of the section (data/plans/...)')
    ap.add_argument('--hops', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--activation', type=float, default=0.015)
    a = ap.parse_args()
    os.nice(19)
    hops = json.load(open(a.hops))
    pp = Path(a.plan)
    m = msp.Model(plan_path=pp if pp.is_absolute() else S.PLANS / a.plan)
    objs = msp.build_scene(m)
    free = torch.cuda.mem_get_info()[0] / 2 ** 20
    print('GPU free MiB', free, flush=True)
    assert free > 4000, 'less than 4 GB free: stop'
    planners, out, chosen_q = {}, [], None
    for h in hops:
        alts = h.pop('alts', None)
        cands = alts if alts else [None]                                  # hop A: the scan stations of the design in order until one has a home -> station transit
        for ci, cand in enumerate(cands):
            hh = dict(h)
            if cand is not None:
                hh.update(goal=cand['q'], lift=cand['lift'])
            if hh.get('start') == '@A':
                hh['start'] = chosen_q
            if hh['start'] is None:
                res = dict(hh, ok=False, runs=[], positions=None, travel=None, error='no scan station transit (hop A failed for every candidate)')
                break
            res = run_hop(hh, planners, objs, m, a)
            if res['ok']:
                break
            if cand is not None:
                print(f'   scan station {ci} (D {cand["D"]}, slider {cand["slider"]}, lift {cand["lift"]}) has no home -> station transit, next', flush=True)
        if cand is not None and res['ok']:
            res['chosen'] = {k: cand[k] for k in ('q', 'D', 'z', 'x', 'lift', 'slider', 'slack_mm', 'dz', 'margin_x_mm', 'n_covered', 'n_total', 'slack_rule', 'window') if k in cand}
            res['alt_index'] = ci
            chosen_q = cand['q']
        out.append(res)
        Path(a.out).write_text(json.dumps(dict(activation_m=a.activation, gpu_free_mib_at_start=free, hops=out), indent=1))
    print('done; failed:', [o['name'] for o in out if not o['ok']], 'gpu peak MiB', torch.cuda.max_memory_reserved() / 2 ** 20)


if __name__ == '__main__':
    main()
