#!/usr/bin/env python3
"""Export the S60-re-timed plans of contenders C (MoveIt improved) and D (cuMotion / cuRobo) of the T2 planner comparison.  NEW script (library: tools/planner_compare_lib.py -> the S60 exporter, unchanged).

  nice -n 19 python3 tools/planner_compare_export.py --which C   -> data/plans/topdown_T2_v7_single130_parallel_safe_S60_moveit_v2.json,  tests/results/planner_compare_C_export.json
  nice -n 19 python3 tools/planner_compare_export.py --which D   -> data/plans/topdown_T2_v7_single130_parallel_safe_S60_cumotion.json,   tests/results/planner_compare_D_export.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import planner_compare_lib as lib  # noqa: E402

RES = lib.RES
FILES = dict(C=dict(paths='planner_compare_moveit_C_paths.json', name='safe_S60_moveit_v2', note='MoveIt improved: Pilz PTP first / OMPL fallback, link padding + world margin, other-arm aware validation'),
             D=dict(paths='planner_compare_D_paths.json', name='safe_S60_cumotion', note='cuMotion (cuRobo MotionGen, direct route): joint-goal transits with the other arm as world obstacles'))


def candidates(runs, tr):
    c = [r for r in runs if r['transit'] == tr and r['ok']]
    seen, out = set(), []
    for r in sorted(c, key=lambda r: r['joint_travel_rad']):                 # identical repeats (deterministic planner) are tried once
        k = round(r['joint_travel_rad'], 4)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', required=True, choices=list(FILES))
    ap.add_argument('--paths', default='')
    ap.add_argument('--iterate', action='store_true', help='D: try the planner candidates (distinct runs, sorted by joint travel) until the timed plan passes the own checker (0 violations); the number of tries is reported')
    ap.add_argument('--runs', default=str(RES / 'planner_compare_D_runs.json'))
    ap.add_argument('--max-tries', type=int, default=14)
    a = ap.parse_args()
    os.nice(19)
    f = FILES[a.which]
    P = json.load(open(lib.PATHS_B))['paths']                                  # straight segments: MoveIt /compute_cartesian_path joint paths (identical TCP poses for B, C, D)
    cx = lib.ex.Ctxs(str(lib.RES / '.parallel_cache.pkl'))
    tries = []
    if a.iterate:
        runs = json.load(open(a.runs))['runs']
        goals_ = {k_: np.asarray(v_['goal']) for k_, v_ in json.load(open(RES / FILES[a.which]['paths']))['paths'].items() if v_}
        C = {tr: candidates(runs, tr) for tr in ('L0', 'R0', 'L6')}
        combos = sorted(((x['joint_travel_rad'] + y['joint_travel_rad'] + z['joint_travel_rad'], i, j, k) for i, x in enumerate(C['L0']) for j, y in enumerate(C['R0']) for k, z in enumerate(C['L6'])))
        best = None
        for n_try, (tot, i, j, k) in enumerate(combos[:a.max_tries]):
            sel = dict(L0=C['L0'][i], R0=C['R0'][j], L6=C['L6'][k])
            paths = {tr: dict(positions=sel[tr]['positions'], goal=goals_[tr], rep=sel[tr]['rep'], joint_travel_rad=sel[tr]['joint_travel_rad']) for tr in sel}
            T = {tr: lib.transit_samples(np.asarray(paths[tr]['positions']), np.asarray(paths[tr]['goal'])) for tr in paths}
            lib.restore_base(cx)
            pl, summ = lib.export_variant(cx, f['name'], T, P, extra_note=f['note'])
            tries.append(dict(try_no=n_try + 1, reps=dict(L0=sel['L0']['rep'], R0=sel['R0']['rep'], L6=sel['L6']['rep']), total_travel_rad=tot, n_violations=summ['n_violations'], by_rule={k_: v['n'] for k_, v in summ['violations_by_rule'].items()},
                              cycle_s=pl['times']['t_lift_end']))
            print('try', tries[-1], flush=True)
            if summ['n_violations'] == 0:
                best = (pl, summ, paths)
                break
        if best is None:
            print('no candidate combination passed the own checker; keeping the last one')
            best = (pl, summ, paths)
        pl, summ, paths = best
    else:
        d = json.load(open(a.paths or RES / f['paths']))
        paths = d['paths']
        assert all(paths.get(k) for k in ('L0', 'R0', 'L6')), 'missing transit: ' + str({k: bool(v) for k, v in paths.items()})
        T = {k: lib.transit_samples(np.asarray(paths[k]['positions']), np.asarray(paths[k]['goal'])) for k in ('L0', 'R0', 'L6')}
        pl, summ = lib.export_variant(cx, f['name'], T, P, extra_note=f['note'])
    fn = f'topdown_T2_v7_single130_parallel_{f["name"]}.json'
    (lib.PLANS / fn).write_text(json.dumps(pl))
    summ.update(file=fn, transit_samples={k: len(v) for k, v in T.items()}, transit_source={k: dict(rep=paths[k]['rep'], joint_travel_rad=paths[k]['joint_travel_rad']) for k in T}, tries=tries)
    (RES / f'planner_compare_{a.which}_export.json').write_text(json.dumps(summ, indent=1, default=float))
    print('wrote', fn, 'cycle', round(pl['times']['t_lift_end'], 2), 'left home', round(pl['times']['t_left_home'], 2), 'violations', summ['n_violations'], json.dumps({k: v['n'] for k, v in summ['violations_by_rule'].items()}), flush=True)


if __name__ == '__main__':
    main()
