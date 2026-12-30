#!/usr/bin/env python3
"""Scan-only plan of shelf section L6 left (simulation only; NEW file).  L6 left has no working pick plan (tests/results/shelf_sections/notes.md), but its scan design exists
(tests/results/shelf_sections/scan/L6_left_<shift>.json).  This script plans ONLY home -> scan station with the SAME tools / settings as the other 14 sections:
cuRobo hop A (tools/shelf_sections_cuplan.py, 5 runs, activation 15 mm, the other arm at home as world cuboids, arm planned at the PLAN slider -0.005973, slider moved separately),
the lift move from the home lift to the scan lift (cosine ease, tools/scan_pick_lib.lift_T, overlap fraction f searched as in shelf_sections_plan.assemble_combined) and the dense own checker
(10 ms, all rules: 15 mm arm / tool - cabinet / stand / AMR, 18 mm arm - arm, carton rules).  Nothing is loosened; if no candidate passes the plan is reported as failed.

  prep      model plan (L6 middle plan with the cabinet moved by the shift) + hop file (hop A with the ranked scan stations)  -> tests/results/shelf_sections/videos/scan_pose/L6_left/{model_plan,hops}.json
  assemble  reads the cuRobo transit (transits.json in the same directory), builds + dense-checks the scan-only plan          -> tests/results/shelf_sections/videos/scan_pose/L6_left/plan_scanonly.json
Home lift = 0.45 m = the default pick lift of level 6 (the first lift tried for L6 left in the design stage; the other L6 plans start at 0.45 / 0.4016).  GPU step (never with Isaac):
  TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1 nice -n 19 python3 tools/shelf_sections_cuplan.py --plan <dir>/model_plan.json --hops <dir>/hops.json --out <dir>/transits.json --n 5
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shelf_sections_lib as S  # noqa: E402

OUT = S.SEC_DIR / 'videos' / 'scan_pose' / 'L6_left'
LEVEL, SECTION, CARTON, HOME_LIFT = 6, 'left', 'angiolite_010', 0.45
DWELL = 0.6


def cmd_prep(a):
    from shelf_sections import station_key
    fn = S.SEC_DIR / 'scan' / f'L6_left_{a.shift:+.3f}.json'
    alts = sorted(json.load(open(fn))['best'], key=station_key)[:16]
    base = json.load(open(S.PLANS / 'topdown_T2_v7_single130_parallel_shelfsec_L6_middle.json'))
    box = next(it['box'] for it in S.CAB['cartons']['Shelf_06'] if it['name'] == CARTON)
    m = copy.deepcopy(base)
    m['cabinet_to_world']['t'][1] = S.LAT0 + S.X_T2 + a.shift      # t_y = lat + x_K = LAT0 + X_T2 + shift (verified against the L3 left / L6 middle / right plans)
    m['carton'] = m['which'] = CARTON
    m['box'] = box
    m['shelf'] = LEVEL
    m['lift'] = [HOME_LIFT, HOME_LIFT]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'model_plan.json').write_text(json.dumps(m))
    sr = S.SR_PLAN
    hops = [dict(name='A', arm='left', start=[0.0] * 6, goal=alts[0]['q'], lift=alts[0]['lift'], sl=S.SL_PLAN, sr=sr, world='Rhome', exclude=[], alts=alts[a.skip:])]
    (OUT / 'hops.json').write_text(json.dumps(hops))
    print('prep: cabinet t', m['cabinet_to_world']['t'], 'alts', len(alts[a.skip:]), 'from', fn.name)


def make_cx_light(shift, lift, sl, sr):
    """the dense checker context of ex.Ctxs without the pick base plan (the scan-only plan needs no pick transits)"""
    import export_plan_topdown_t2 as x1
    import parallel_t2_lib as L
    import t2_topdown_study as td
    S.set_target(LEVEL, CARTON, P=S.pull_for(LEVEL))
    lat = S.lat_for(next(it['c'][0] for it in S.CAB['cartons']['Shelf_06'] if it['name'] == CARTON), shift)
    x1.POSE = dict(d=S.D0, lat=lat, lift=lift, sl=sl, sr=sr)

    class CX:
        pass
    cx = CX()
    cx.R = td.setup()
    cx.pose, cx.cfg = dict(x1.POSE), dict(x1.CFG)
    cx.ctx = td.get_ctx(cx.pose['d'], cx.pose['lat'])
    cx.K = td.build_keys(cx.ctx.W, cx.cfg)
    cx.chk = L.Checker(cx.ctx, cx.pose, cx.cfg, cx.K)
    return cx


def cmd_assemble(a):
    import scan_frontal_plan as sfp
    import scan_pick_lib as sl
    import planner_compare_lib as lib
    mp = json.load(open(OUT / 'model_plan.json'))
    tr = json.load(open(OUT / 'transits.json'))['hops'][0]
    assert tr['ok'], 'hop A has no cuRobo path'
    ch = tr['chosen']
    sc_lift, sc_slider = ch['lift'], ch['slider']
    assert abs(sc_slider - S.SL_PLAN) < 0.01, 'scan slider differs from the plan slider (not handled here)'
    shift = mp['cabinet_to_world']['t'][1] - (S.LAT0 + S.X_T2)
    cx = make_cx_light(shift, HOME_LIFT, S.SL_PLAN, S.SR_PLAN)
    qsA = lib.transit_samples(np.asarray(tr['positions']), np.asarray(tr['goal']))
    plan = copy.deepcopy(mp)
    plan.update(arms=dict(left=[], right=[]), lift_events=[], fingers=[], events=[], slider_segments=[], slider_left=S.SL_PLAN, slider_right=S.SR_PLAN, lift=[HOME_LIFT, HOME_LIFT], q_f0=0.024)
    Tl = sl.lift_T(sc_lift - HOME_LIFT)
    chosen = None
    for f in ((0.0, 0.25, 0.5, 0.75, 1.0) if Tl > 0 else (0.0,)):
        trial = copy.deepcopy(plan)
        if Tl > 0:
            trial['lift_events'].append(dict(t0=0.0, T=Tl, lift_from=HOME_LIFT, lift_to=sc_lift))
        s = sfp.arm_seg('S0 home->station', np.zeros(6), qsA, f * Tl)
        trial['arms']['left'].append(s)
        t_end = max(Tl, s['start'] + s['duration'])
        (viol, slack), _ = sl.dense_check_sl(cx, trial, None, 1e9, dt=0.01, t_start=0.0, t_end=t_end)
        print(f'  hop A f={f}: arm {s["duration"]:.2f} s, lift move {Tl:.2f} s, violations {len(viol)} {viol[:1]}', flush=True)
        if not viol:
            chosen = (f, trial, s, t_end, slack)
            break
    if not chosen:
        res = dict(ok=False, error='hop A: no overlap fraction passes the dense checker')
        (OUT / 'plan_result.json').write_text(json.dumps(res, indent=1))
        print('FAILED', res)
        sys.exit(1)
    f, plan, s, t_end, slack = chosen
    # hold at the scan station for the capture (same events as assemble_combined: capture 0.3 s after arrival, dwell 0.6 s)
    plan['events'] = [dict(t=t_end, kind='label', text=f"shelf section L6 left: scan station (x {ch['x']:+.3f} m, standoff {ch['D']:.2f} m)"),
                      dict(t=t_end + 0.3, kind='scan_capture', tag='L6_left', level=LEVEL, idx=0)]
    plan['times'] = dict(t_capture=t_end + 0.3)
    plan['t_end'] = t_end + DWELL
    plan['variant'] = 'shelfsec_L6_left_scanonly'
    plan['sequence'] = 'parallel'
    plan['shelf_sections'] = dict(level=LEVEL, section=SECTION, carton=CARTON, shift=shift, sl=S.SL_PLAN, sr=S.SR_PLAN, tag='L6_left', scan_only=True)
    plan['scan'] = dict(kind='t2_frontal', level=LEVEL, D=ch['D'], z=ch.get('z'), lift=sc_lift, stations=[ch['x']], t_scan_end=t_end, dwell_s=DWELL, shift_m=shift, overlap_f=f, alt_index=tr.get('alt_index'))
    (viol, slack), _ = sl.dense_check_sl(cx, plan, None, 1e9, dt=0.01, t_start=0.0, t_end=plan['t_end'])
    plan['recheck'] = dict(n_violations=len(viol), violations=viol[:12], dt_s=0.01, min_slack_mm_by_rule={k: dict(slack_mm=round(v[0], 1), t=round(v[1], 2)) for k, v in sorted(slack.items())})
    (OUT / 'plan_scanonly.json').write_text(json.dumps(plan))
    res = dict(ok=len(viol) == 0, n_violations=len(viol), min_slack=plan['recheck']['min_slack_mm_by_rule'], t_arm_end=t_end, chosen={k: v for k, v in ch.items() if k != 'q'}, alt_index=tr.get('alt_index'),
               cuRobo_runs=[(r['ok'], r['plan_time_s']) for r in tr['runs']])
    (OUT / 'plan_result.json').write_text(json.dumps(res, indent=1, default=float))
    print('ASSEMBLED L6_left scan-only: violations', len(viol), 'arm end', round(t_end, 2), 'worst slack', min((v['slack_mm'], k) for k, v in plan['recheck']['min_slack_mm_by_rule'].items()))
    if viol:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep', 'assemble'])
    ap.add_argument('--shift', type=float, default=-0.300, help='AMR shift of the scan design file (default: the smallest |shift| with a station, as the other left sections)')
    ap.add_argument('--skip', type=int, default=0, help='prep: skip the first N ranked stations (use when the first one fails the dense checker)')
    a = ap.parse_args()
    os.nice(19)
    {'prep': cmd_prep, 'assemble': cmd_assemble}[a.cmd](a)


if __name__ == '__main__':
    main()
