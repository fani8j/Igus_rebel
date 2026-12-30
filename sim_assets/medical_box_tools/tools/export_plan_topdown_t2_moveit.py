#!/usr/bin/env python3
"""MoveIt version of the S60 operating plan (T2 sample pick).  NEW script; imports tools/export_plan_topdown_t2_parallel.py (and through it parallel_t2_lib.py) as a library, nothing existing is changed.

Joint paths: every arm segment of the S60 plan is replaced by the path MoveIt planned for it (tests/results/moveit_sample_pick_T2_paths.json, written by tools/moveit_sample_pick.py --paths-out):
  transits L0 / R0 / L6      = OMPL RRTConnect paths (MoveIt's own simplification kept; the polyline is only densified linearly to <= 0.02 rad per sample like the S60 samples, and the exact goal is appended
                               because OMPL stops within its 1e-3 rad goal tolerance)
  straight segments          = /compute_cartesian_path joint paths (L0b, L1 = L1a + L1b, L3 = L3a + L3b, L4a = L4a1 + L4a2, L4c, R1 = R1p, R4), resampled at equal TCP arc length to the SAME number of samples as
                               the S60 segment (like-for-like time scaling in the exporter's tp_speed(), which assumes 5 mm per sample); R1 (the S60 R1 is built from the rise + descent samples) = one sample per 5 mm
Timing and scheduling: the exporter's own build() / schedule() / to_plan() with the S60 profile ('safe_S60' + v_ext 0.04 + --desc-off-min 0.0 = the S60 plan that was run in Isaac, data/plans/..._safe_S60_v_ext0.04.json):
same vj / aj, contact speeds, gates, events, interlock rule.  Own checker = the exporter's dense check (recheck in the plan).

  nice -n 19 python3 tools/export_plan_topdown_t2_moveit.py   -> data/plans/topdown_T2_v7_single130_parallel_safe_S60_moveit.json, tests/results/moveit_vs_previous_plan_export.json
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
import export_plan_topdown_t2_parallel as ex  # noqa: E402
import parallel_t2_lib as L  # noqa: E402

RES = HERE.parent / 'tests' / 'results'
PATHS = RES / 'moveit_sample_pick_T2_paths.json'
NAME = 'safe_S60_moveit'
MAX_STEP = 0.02                                   # rad, L-inf per sample of the densified joint transits (S60: 0.0197)
ARM_J = {s: [f'arm_{s}_joint{k}' for k in range(1, 7)] for s in ('left', 'right')}


def q_of(path, arm):
    idx = [path['joint_names'].index(n) for n in ARM_J[arm]]
    return np.array([[pt[i] for i in idx] for pt in path['positions']], float)


def densify(q, max_step=MAX_STEP):
    out = [q[0]]
    for a, b in zip(q[:-1], q[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / max_step - 1e-9)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * k / n)
    return np.array(out)


def transit(path, arm, goal):
    """OMPL joint path -> samples after the start, ending exactly at the goal"""
    q = q_of(path, arm)
    if np.max(np.abs(q[-1] - goal)) > 1e-12:
        q = np.vstack([q, goal])
    return densify(q)[1:]


def cart(R, parts, arm, n):
    """concatenate compute_cartesian_path pieces and resample at equal TCP arc length to n samples (after the start)"""
    qs = [q_of(p, arm) for p in parts]
    q = np.vstack([qs[0]] + [x[1:] for x in qs[1:]])
    P = np.array([R.fk_tcp(arm, v)[:3, 3] for v in q])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    n = n or int(round(s[-1] / 0.005))                      # n = None: one sample per 5 mm of TCP path
    tgt = s[-1] * np.arange(1, n + 1) / n
    out = np.array([[np.interp(t, s, q[:, j]) for j in range(6)] for t in tgt])
    out[-1] = q[-1]
    return out, float(s[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--paths', default=str(PATHS))
    ap.add_argument('--cache', default=str(RES / '.parallel_cache.pkl'))
    ap.add_argument('--v-ext', type=float, default=0.04)
    ap.add_argument('--write-b', action='store_true', help='required: this script writes the ARCHIVED contender B plan (..._safe_S60_moveit.json); it is kept as a library (q_of, cart, densify) for tools/planner_compare_lib.py')
    a = ap.parse_args()
    assert a.write_b, 'archived contender B exporter: pass --write-b to really regenerate the B plan'
    os.nice(19)
    ex.DESC_OFF_MIN = 0.0                                                       # interlock: the right descent starts only after the left pull has started
    P = json.load(open(a.paths))['paths']
    cx = ex.Ctxs(a.cache)
    plan, B = cx.base
    n = {k: len(B[k]['q']) for k in ('L0b', 'L1', 'L3', 'R1', 'R4')}              # sample counts of the S60 segments
    n['L4a'] = len(B['ASIDE']['aside-']['q4a'])
    n['L4c'] = len(B['ASIDE']['aside-']['q4c'])
    Bm = dict(B)
    info_len = {}
    Bm['L0'] = dict(B['L0'], q=transit(P['L0'], 'left', B['L0']['q'][-1]))
    Bm['R0'] = dict(B['R0'], q=transit(P['R0'], 'right', B['R0']['q'][-1]))
    Bm['L0b'] = dict(B['L0b'], q=(r := cart(cx.R, [P['L0b']], 'left', n['L0b']))[0]); info_len['L0b'] = r[1]
    Bm['L1'] = dict(B['L1'], q=(r := cart(cx.R, [P['L1a'], P['L1b']], 'left', n['L1']))[0]); info_len['L1'] = r[1]
    Bm['L3'] = dict(B['L3'], q=(r := cart(cx.R, [P['L3a'], P['L3b']], 'left', n['L3']))[0]); info_len['L3'] = r[1]
    Bm['R1'] = dict(B['R1'], q=(r := cart(cx.R, [P['R1p']], 'right', None))[0]); info_len['R1'] = r[1]
    Bm['R4'] = dict(B['R4'], q=(r := cart(cx.R, [P['R4']], 'right', n['R4']))[0]); info_len['R4'] = r[1]
    q4a, l4a = cart(cx.R, [P['L4a1'], P['L4a2']], 'left', n['L4a'])
    q4c, l4c = cart(cx.R, [P['L4c']], 'left', n['L4c'])
    info_len['L4a'], info_len['L4c'] = l4a, l4c
    q6 = transit(P['L6'], 'left', np.asarray(B['ASIDE']['aside-']['q6'])[-1])
    Bm['UP'] = {25: dict(qs=np.zeros((0, 6)))}                                  # the MoveIt R0 goes straight to the waiting pose S (no separate rise)
    Bm['ASIDE'] = {'aside-': dict(q4a=q4a, q4c=q4c, q6=q6)}
    cx.base = (plan, Bm)
    cx.B = Bm
    spec = dict(ex.VARIANTS['safe_S60'])
    spec['v_ext'] = a.v_ext
    spec['up_mm'] = 25.0
    fallback = None
    t0 = time.time()
    try:
        prm, tl, info, viol, slack = ex.schedule(cx, NAME, spec)
    except AssertionError as e:                                                 # no schedule of the free parameters passes the own checker: keep the S60 values, report the violations
        fallback = str(e)
        print('schedule failed:', e, '-> S60 values desc_off 0.0 / ext_delay 0.8', flush=True)
        prm = dict(spec, desc_off=0.0, ext_delay=0.8)
        tl, info = cx.build(prm)
        viol, slack = cx.check(tl, info, dt=0.01)
    print('own checker:', len(viol), 'violations', viol[:6], flush=True)
    by_rule = {}
    for (t_, rule, c_, lim_, sl_, sr_) in viol:
        d_ = by_rule.setdefault(rule, dict(n=0, t_from=t_, t_to=t_, worst_clearance_mm=c_, limit_mm=lim_, at_t=t_, left=sl_, right=sr_))
        d_['n'] += 1
        d_['t_to'] = t_
        if c_ < d_['worst_clearance_mm']:
            d_.update(worst_clearance_mm=c_, at_t=t_, left=sl_, right=sr_)
    print('violations by rule (10 ms samples):', json.dumps(by_rule), flush=True)
    pl = ex.to_plan(cx, NAME, prm, tl, info, viol, slack)
    pl['concept']['note'] = ('MoveIt version of the S60 plan: every arm segment replaced by the path MoveIt planned (OMPL RRTConnect transits, /compute_cartesian_path straight segments), re-timed with the same S60 profile '
                             'by the exporter functions of tools/export_plan_topdown_t2_parallel.py; paths file tests/results/moveit_sample_pick_T2_paths.json')
    pl['moveit'] = dict(paths_file=str(Path(a.paths).name), planner_by_segment={k: P[k]['planner'] for k in P}, plan_time_s={k: P[k]['plan_time_s'] for k in P},
                        totg_duration_s={k: P[k]['totg_duration_s'] for k in ('L0', 'R0', 'L6')}, tcp_path_mm={k: round(v * 1000, 1) for k, v in info_len.items()},
                        samples={k: len(pl['arms'][s][i]['q']) for k, s, i in (('L0', 'left', 0), ('L6', 'left', 6), ('R0', 'right', 0))}, schedule_fallback=fallback,
                        vel_acc_scaling_totg=json.load(open(a.paths))['vel_acc_scaling'])
    fn = f'topdown_T2_v7_single130_parallel_{NAME}.json'
    (L.PLANS / fn).write_text(json.dumps(pl))
    out = dict(file=fn, params=prm, times=pl['times'], n_violations=len(viol), violations_by_rule=by_rule, violations=viol[:30], timeline=pl['timeline_table'], min_slack=pl['recheck']['min_slack_mm_by_rule'], moveit=pl['moveit'], schedule_fallback=fallback)
    (RES / 'moveit_vs_previous_plan_export.json').write_text(json.dumps(out, indent=1, default=float))
    print('wrote', fn, 'cycle', round(info['t_cycle'], 2), 'left home', round(info['t_left_home'], 2), 'viol', len(viol), f'{time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
