#!/usr/bin/env python3
"""Collect the T2 planner comparison (A previous planner (reference) / C MoveIt improved / D cuMotion = cuRobo; the first MoveIt OMPL contender B is archived) into tests/results/planner_compare_T2.json (+ the numbers used by the video).  NEW script.
The markdown report tests/results/planner_compare_T2.md is written by hand around the generated tables (tools/planner_compare_report.py --md prints the tables).

  python3 tools/planner_compare_report.py [--md]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import planner_compare_lib as lib  # noqa: E402
import robot_kin as rk  # noqa: E402

RES = lib.RES
PL = lib.PLANS
URDF = '/home/farhan/.cache_medicine_scratch/medicine_v7.urdf'
CONT = {
    'A': dict(title='A previous planner', plan='topdown_T2_v7_single130_parallel_safe_S60_v_ext0.04.json', export=None, mv='moveit_check_S60_plan_T2.json', isaac='sim_compare_S60.json'),
    'C': dict(title='C MoveIt improved', plan='topdown_T2_v7_single130_parallel_safe_S60_moveit_v2.json', export='planner_compare_C_export.json', mv='planner_compare_moveit_check_moveit_v2.json', isaac='sim_compare_moveit_v2.json'),
    'D': dict(title='D cuMotion (cuRobo)', plan='topdown_T2_v7_single130_parallel_safe_S60_cumotion.json', export='planner_compare_D_export.json', mv='planner_compare_moveit_check_cumotion.json', isaac='sim_compare_cumotion.json'),
}
RUNS = dict(C='planner_compare_moveit_C_runs.json', D='planner_compare_D_runs.json')


def load(p):
    p = RES / p
    return json.load(open(p)) if p.exists() else None


def stat(x):
    x = np.asarray([v for v in x if v is not None], float)
    return None if len(x) == 0 else dict(mean=round(float(x.mean()), 4), sd=round(float(x.std()), 4), min=round(float(x.min()), 4), max=round(float(x.max()), 4), n=int(len(x)))


def run_stats(key, rows):
    out = {}
    for tr in ('L0', 'R0', 'L6'):
        x = [r for r in rows if r['transit'] == tr]
        if not x:
            continue
        cold = [r for r in x if r.get('cold')]
        warm = [r for r in x if not r.get('cold')]
        tkey = 'plan_time_total_s' if key == 'C' else 'plan_time_s'
        dur = 'native_duration_s' if key == 'D' else 'totg_duration_s'
        if key == 'C':
            for r in x:
                r['totg_duration_s'] = (r.get('ompl') or {}).get('totg_duration_s') if r['used'] == 'OMPL' else (r['ptp'].get('totg_duration_s') if r['used'] == 'PTP' else None)
        ok = [r for r in x if r['ok']]
        entry = dict(n=len(x), success=len(ok), success_rate=round(len(ok) / len(x), 3), cold_plan_time_s=(cold[0].get(tkey) if cold else None), cold_wall_s=(cold[0].get('wall_s') if cold else None),
                     warm_plan_time_s=stat([r.get(tkey) for r in warm]), warm_wall_s=stat([r.get('wall_s') for r in warm]),
                     joint_travel_rad=stat([r.get('joint_travel_rad') for r in ok]), max_joint_excursion_rad=stat([r.get('max_joint_excursion_rad') for r in ok]), tcp_path_m=stat([r.get('tcp_path_m') for r in ok]),
                     planner_duration_s=stat([r.get(dur) for r in ok]))
        if key == 'C':
            entry['used'] = {u: sum(1 for r in x if r['used'] == u) for u in ('PTP', 'OMPL', 'none')}
            entry['ptp_failed'] = sum(1 for r in x if not r['ptp']['ok'])
            entry['validation_wall_s'] = stat([r.get('validation_wall_s') for r in x])
        out[tr] = entry
    return out


def isaac(res):
    if not res:
        return None
    r = res['runs'][0]
    S = r['steps']
    wait = r['timeline_meas']['gate_clamp_wait_s']
    return dict(success=r['success'], unexpected_contacts=r['unexpected_contacts'], robot_cabinet_contacts=r['robot_cabinet_contacts'], min_clearance_mm={k: round(v, 1) for k, v in r['min_clearance_mm'].items()},
                clamp_force_N=S['4b_clamp']['finger_effort_N'], clamp_gap_mm=S['4b_clamp']['gap_mm'], carton_rise_mm=S['7_lift50']['carton_rise_mm'], slip_mm=S['7_lift50']['slip_mm_total'],
                pull_net_mm=S['3_pull']['carton_net_disp_from_rest_mm'], neighbour_max_disp_mm=r['neighbour_max_disp_mm'], neighbour_max_tilt_deg=r['neighbour_max_tilt_deg'],
                tracking_err_max_rad=r['arm_joint_tracking_error_max_rad'], effort_ratio_max=r['arm_effort_ratio_max'], steps_ok={s: v.get('ok') for s, v in S.items()}, gate_clamp_wait_s=wait, video_frames=r['video_frames'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--md', action='store_true')
    a = ap.parse_args()
    R = rk.Robot(urdf_path=URDF)
    out = dict(contenders={}, run_stats={}, extra={})
    for k, c in CONT.items():
        plan = json.load(open(PL / c['plan'])) if (PL / c['plan']).exists() else None
        if plan is None:
            continue
        e = dict(title=c['title'], plan=c['plan'], metrics=lib.plan_metrics(plan, R))
        ex = load(c['export']) if c['export'] else None
        rc = plan['recheck']
        e['own_checker'] = dict(n_violations_10ms=rc['n_violations'] if ex is None else ex['n_violations'], by_rule=(ex or {}).get('violations_by_rule', {}), min_slack_mm=rc['min_slack_mm_by_rule'])
        mv = load(c['mv'])
        if mv:
            p = mv['parallel']
            e['moveit_check'] = dict(n_states=p['n_states'], n_valid=p['n_valid'], n_invalid=p['n_invalid'], dt_s=p['dt_s'], contacts=p['contact_intervals'])
        e['isaac'] = isaac(load(c['isaac']))
        out['contenders'][k] = e
    for k, f in RUNS.items():
        rows = load(f)
        if rows is None:
            continue
        meta = None
        if isinstance(rows, dict):
            meta = rows.get('meta')
            rows = rows['runs']
        out['run_stats'][k] = run_stats(k, rows)
        if meta:
            out['extra'][k + '_meta'] = meta
    pad = load('planner_compare_moveit_padding.json')
    if pad:
        out['extra']['padding_calibration'] = pad
    st = load('planner_compare_straight_joint_check.json')
    if st:
        out['extra']['straight_joint_moves_in_collision'] = st
    (RES / 'planner_compare_T2.json').write_text(json.dumps(out, indent=1, default=float))
    print('wrote planner_compare_T2.json')
    if a.md:
        for k, e in out['contenders'].items():
            m = e['metrics']
            print(k, e['title'], 'cycle', m['cycle_to_lift_s'], 'home', m['left_home_s'], 'travel', {x: m['arms'][x]['joint_travel_rad'] for x in m['arms']}, 'violations', e['own_checker']['n_violations_10ms'],
                  'moveit', e.get('moveit_check', {}).get('n_valid'), '/', e.get('moveit_check', {}).get('n_states'), 'isaac', (e['isaac'] or {}).get('success'))


if __name__ == '__main__':
    main()
