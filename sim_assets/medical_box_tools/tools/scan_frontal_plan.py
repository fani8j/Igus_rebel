#!/usr/bin/env python3
"""Frontal scan plans (simulation only; CPU except for the cuRobo step in tools/scan_frontal_cuplan.py).  NEW script.
  prep      per level: stations + dense sweep samples (IK, 5 mm, branch-continuous, own rules) from tools/scan_frontal_sweep.py + the hop list for cuRobo   -> <dir>/frontal_L<level>_prep.json, frontal_L<level>_hops.json
  assemble  cuRobo paths -> timed plan (lift / slider cosine ease at the S60 fraction of the limits, arm paths re-timed vj = aj = 0.6, sweep = straight camera line at the S60 free-air tool speed 0.05 m/s with the slider
            synchronised, or a slider ease for the pure-slider (b) sweeps, 0.6 s capture dwell) + dense own check (15 mm rules, both arms, lift AND slider) -> data/plans/...
            scan-only plans (levels 3-6): home -> start station -> (sweep) -> last station -> home;  T2: home -> station -> refinement stop (stage) -> the UNCHANGED S60 / cuRobo pick (D plan, only L0 replaced)
Slider trajectories are written as plan['slider_segments'] (piecewise linear), read by tests/study_parallel_preseat.py and tools/moveit_sample_pick.py (opt-in, absent in all older plans).
"""
import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan_pick_lib as sl  # noqa: E402
import parallel_t2_lib as L  # noqa: E402

RES = HERE.parent / 'tests' / 'results' / 'scan_pick'
DWELL = 0.6
VJ, AJ = 0.6, 0.6
V_LINE = 0.05                                  # S60 free-air Cartesian tool speed (v_high)
VC_AJ = 0.2863


def arm_seg(name, q0, qs, start, tool=None):
    qs = np.asarray(qs, float)
    if tool is None:
        tt = L.tp_speed(np.asarray(q0, float), qs, None, 0, VJ, AJ)
        kind = 'joint'
    else:
        tt = L.tp_speed(np.asarray(q0, float), qs, tool, V_LINE, 1.0, VC_AJ)
        kind = 'cart'
    return dict(name=name, arm='left', start=float(start), duration=float(tt[-1]), q0=[float(x) for x in q0], q=qs.tolist(), t=[float(x) for x in tt], kind=kind, speed=V_LINE if tool else 0.0, fingers=0.024)


def sl_seg(start, s0, s1, T):
    t, s = sl.cos_samples(s0, s1, T)
    return dict(start=float(start), t=t, s=s)


# ---------------------------------------------------------------------------------------------- prep
def cmd_prep(a):
    import scan_frontal_sweep as fs
    fs.init()
    d = json.load(open(RES / 'frontal_sweep_design.json'))
    pick = json.load(open(sl.PLAN_D))
    q_stage = np.array(next(s for s in pick['arms']['left'] if s['name'].startswith('L0 '))['q'][-1])
    for lv in [int(x) for x in a.levels.split(',')]:
        row = d['levels'][str(lv)]
        cand = row[row['chosen']]
        n = len(cand['stations'])
        if n > 1:
            sw = fs.sweep_samples(cand)
        else:
            s0, q0 = fs.station_solution(cand)
            sw = [(float(cand['stations'][0]), q0, s0, fs.slack(q0, cand['lift'], s0)[0])]
        assert sw is not None
        xs, xe = cand['stations'][0], cand['stations'][-1]
        reached = sw[-1][0]
        prep = dict(level=lv, method=cand['method'], D=cand['D'], z=cand['z'], lift=cand['lift'], stations_req=cand['stations'], reached_x=reached, short_by_mm=1000 * abs(reached - xe) if n > 1 else 0.0,
                    samples=[dict(x=x, q=q.tolist(), s=s, slack_mm=sk) for x, q, s, sk in sw], min_slack_mm=min(v[3] for v in sw), covered_req=cand['covered'], total=cand['total'], shift_m=float(os.environ.get('SCAN_SHIFT', '0')))
        first, last = sw[0], sw[-1]
        # The home pose collides with the stand when the left slider is moved away from its plan value (cuRobo: link2 - stand -15 .. -20 mm at slider -0.1), so the arm hops are planned at the PLAN slider value and the
        # slider moves afterwards (arm fixed) / before the return hop (arm fixed); the dense checker validates those slider moves.
        hops = [dict(name='A', start=[0.0] * 6, goal=first[1].tolist(), lift=cand['lift'], sl=pick['slider_left'], exclude=[])]
        if a.kind == 't2' or lv == 2:
            hops.append(dict(name='R', start=last[1].tolist(), goal=q_stage.tolist(), lift=pick['lift'][0], sl=pick['slider_left'], exclude=['target_carton']))
        else:
            hops.append(dict(name='R', start=last[1].tolist(), goal=[0.0] * 6, lift=cand['lift'], sl=pick['slider_left'], exclude=[]))
        json.dump(prep, open(RES / f'frontal_L{lv}_prep.json', 'w'))
        json.dump(hops, open(RES / f'frontal_L{lv}_hops.json', 'w'))
        print('level', lv, cand['method'], 'samples', len(sw), 'reached', round(reached, 4), 'required', round(xe, 4), 'min slack', round(prep['min_slack_mm'], 1), flush=True)


# ---------------------------------------------------------------------------------------------- assemble
def check_window(cx, trial, pick, T0, t0, t1, world=None):
    (viol, _), _ = sl.dense_check_sl(cx, trial, pick, T0, dt=0.02, t_start=max(t0 - 0.1, 0.0), t_end=t1 + 0.05, stop_at_first=True)
    return viol


def assemble(cx, prep, tr, pick, name, kind, fr=(0.0, 0.25, 0.5, 0.75, 1.0), write=True):
    lift_pick, sl_pick = pick['lift'][0], pick['slider_left']
    sw = prep['samples']
    first, last = sw[0], sw[-1]
    l_st = prep['lift']
    plan = copy.deepcopy(pick)
    plan['arms'] = {'left': [], 'right': []}
    plan['lift_events'], plan['fingers'], plan['events'], plan['slider_segments'] = [], [], [], []
    plan['slider_left'] = sl_pick
    log, events = [], []
    t = 0.0

    def add_move(plan, t, lift_a, lift_b, s_a, s_b):
        Tl, Ts = sl.lift_T(lift_b - lift_a), sl.lift_T(s_b - s_a)
        if Tl > 0:
            plan['lift_events'].append(dict(t0=t, T=Tl, lift_from=lift_a, lift_to=lift_b))
        if Ts > 0:
            plan['slider_segments'].append(sl_seg(t, s_a, s_b, Ts))
        return max(Tl, Ts)

    # ---- hop A: home -> first station (lift + slider + arm path planned at the station world)
    hA = tr['A']
    assert hA['ok'], 'hop A has no cuRobo path'
    qsA = _samples(hA)
    chosen = None
    for f in (fr if abs(l_st - lift_pick) > 1e-6 else (0.0,)):
        trial = copy.deepcopy(plan)
        Tm = add_move(trial, t, lift_pick, l_st, sl_pick, sl_pick)
        s = arm_seg('S0 home->station', np.zeros(6), qsA, t + f * Tm)
        trial['arms']['left'].append(s)
        t_end = max(t + Tm, s['start'] + s['duration'])
        v = check_window(cx, trial, None, 1e9, t, t_end)
        print(f'  hop A f={f}: arm {s["duration"]:.2f} s, move {Tm:.2f} s, violations {len(v)} {v[:1]}', flush=True)
        if not v:
            chosen = (f, trial, s, t_end, Tm)
            break
    assert chosen, 'hop A: no overlap fraction passes the checker'
    f, plan, s, t, Tm = chosen
    log.append(dict(hop='A', f=f, move_s=Tm, arm_s=s['duration'], t_end=t))
    if abs(first['s'] - sl_pick) > 1e-6:                      # slider to the station value, arm fixed
        Ts = sl.lift_T(first['s'] - sl_pick)
        plan['slider_segments'].append(sl_seg(t, sl_pick, first['s'], Ts))
        v = check_window(cx, plan, None, 1e9, t, t + Ts)
        print(f'  slider {sl_pick:+.3f} -> {first["s"]:+.3f} in {Ts:.2f} s, violations {len(v)} {v[:1]}', flush=True)
        assert not v, 'slider move violates the own rules'
        log.append(dict(hop='slider_out', duration_s=Ts))
        t += Ts
    n_st = len(prep['stations_req'])
    events.append(dict(t=t, kind='label', text=f"frontal scan level {prep['level']}: station 1 (x {first['x']:+.3f} m, standoff {prep['D']:.2f} m)"))
    events.append(dict(t=t + 0.3, kind='scan_capture', tag=f"frontal_L{prep['level']}_s0", level=prep['level'], idx=0))
    log[-1].update(t_capture=t + 0.3)
    t += DWELL
    q_cur = np.asarray(first['q'])
    # ---- sweep to the last station (n >= 2)
    if len(sw) > 1:
        Q = np.array([v['q'] for v in sw[1:]])
        Lline = abs(first['x'] - last['x'])
        if prep['method'] == 'b':
            Ts = sl.lift_T(last['s'] - first['s'])
            plan['slider_segments'].append(sl_seg(t, first['s'], last['s'], Ts))
            t_end = t + Ts
            seg_t = Ts
        else:
            s_ = arm_seg('SW sweep', q_cur, Q, t, tool=Lline)
            plan['arms']['left'].append(s_)
            ts = [0.0] + s_['t']
            plan['slider_segments'].append(dict(start=float(t), t=ts, s=[first['s']] + [v['s'] for v in sw[1:]]))
            t_end = t + s_['duration']
            seg_t = s_['duration']
        v = check_window(cx, plan, None, 1e9, t, t_end)
        print(f'  sweep {Lline:.3f} m in {seg_t:.2f} s, violations {len(v)} {v[:1]}', flush=True)
        assert not v, 'sweep violates the own rules'
        log.append(dict(hop='sweep', length_m=Lline, duration_s=seg_t, t_start=t, t_end=t_end))
        t = t_end
        events.append(dict(t=t, kind='label', text=f"frontal scan level {prep['level']}: station 2 (x {last['x']:+.3f} m)"))
        events.append(dict(t=t + 0.3, kind='scan_capture', tag=f"frontal_L{prep['level']}_s1", level=prep['level'], idx=1))
        log[-1].update(t_capture=t + 0.3)
        t += DWELL
        q_cur = np.asarray(last['q'])
    s_last, l_last = last['s'], l_st
    # ---- return hop
    if abs(s_last - sl_pick) > 1e-6:                          # slider back to the plan value first (arm fixed), then the arm hop
        Ts = sl.lift_T(s_last - sl_pick)
        plan['slider_segments'].append(sl_seg(t, s_last, sl_pick, Ts))
        v = check_window(cx, plan, None, 1e9, t, t + Ts)
        print(f'  slider {s_last:+.3f} -> {sl_pick:+.3f} in {Ts:.2f} s, violations {len(v)} {v[:1]}', flush=True)
        assert not v, 'slider return violates the own rules'
        log.append(dict(hop='slider_back', duration_s=Ts))
        t += Ts
        s_last = sl_pick
    hR = tr['R']
    assert hR['ok'], 'hop R has no cuRobo path'
    qsR = _samples(hR)
    if kind == 't2':
        chosen = None
        for f in fr:
            trial = copy.deepcopy(plan)
            Tm = add_move(trial, t, l_last, lift_pick, s_last, sl_pick)
            s = arm_seg('L0 scan->stage', q_cur, qsR, t + f * Tm)
            trial['arms']['left'].append(s)
            t_end = max(t + Tm, s['start'] + s['duration'])
            v = check_window(cx, trial, None, 1e9, t, t_end)
            print(f'  hop R f={f}: arm {s["duration"]:.2f} s, move {Tm:.2f} s, violations {len(v)} {v[:1]}', flush=True)
            if not v:
                chosen = (f, trial, s, t_end, Tm)
                break
        assert chosen, 'hop R: no overlap fraction passes the checker'
        f, plan, L0new, t_scan_end, Tm = chosen
        log.append(dict(hop='R', f=f, move_s=Tm, arm_s=L0new['duration'], t_start=t, t_end=t_scan_end))
        return finish_t2(cx, plan, pick, L0new, t_scan_end, log, events, prep, name, write)
    # scan only: arm to home first (planned at the station world), then lift + slider back (fraction g of the arm segment)
    s = arm_seg('SR station->home', q_cur, qsR, t)
    chosen = None
    for g in (0.0, 0.5, 1.0):
        trial = copy.deepcopy(plan)
        trial['arms']['left'].append(s)
        Tm = add_move(trial, s['start'] + g * s['duration'], l_last, lift_pick, s_last, sl_pick)
        t_end = max(s['start'] + s['duration'], s['start'] + g * s['duration'] + Tm)
        v = check_window(cx, trial, None, 1e9, t, t_end)
        print(f'  return g={g}: arm {s["duration"]:.2f} s, move {Tm:.2f} s, violations {len(v)} {v[:1]}', flush=True)
        if not v:
            chosen = (g, trial, t_end, Tm)
            break
    assert chosen, 'return: no overlap fraction passes the checker'
    g, plan, t_end, Tm = chosen
    log.append(dict(hop='return', g=g, arm_s=s['duration'], move_s=Tm, t_start=t, t_end=t_end))
    plan['events'] = events
    plan['variant'] = name
    plan['t_end'] = t_end + 0.3
    plan['times'] = dict(t_scan_done=t_end)
    plan['scan'] = dict(kind='scan_only', level=prep['level'], method=prep['method'], D=prep['D'], z=prep['z'], lift=prep['lift'], stations=[first['x'], last['x']], log=log, t_scan_end=t_end, dwell_s=DWELL)
    (viol, slack), _ = sl.dense_check_sl(cx, plan, None, 1e9, dt=0.01, t_end=plan['t_end'])
    plan['recheck'] = dict(n_violations=len(viol), violations=viol[:12], dt_s=0.01, min_slack_mm_by_rule={k: dict(slack_mm=round(v[0], 1), t=round(v[1], 2), left=v[2], right=v[3]) for k, v in sorted(slack.items())})
    if write:
        (sl.PLANS / f'topdown_T2_v7_single130_parallel_{name}.json').write_text(json.dumps(plan))
    return plan, dict(n_violations=len(viol), by_rule=sl.summarize(viol), min_slack=plan['recheck']['min_slack_mm_by_rule'], log=log, t_scan_end=t_end)


def _samples(h):
    from planner_compare_lib import transit_samples
    return transit_samples(np.asarray(h['positions']), np.asarray(h['goal']))


def finish_t2(cx, plan, pick, L0new, t_scan_end, log, events, prep, name, write):
    L0o = next(s for s in pick['arms']['left'] if s['name'].startswith('L0 '))
    delta = (L0new['start'] + L0new['duration']) - (L0o['start'] + L0o['duration'])
    R0o = next(s for s in pick['arms']['right'] if s['name'].startswith('R0 '))
    rest_left = [s for s in pick['arms']['left'] if not s['name'].startswith('L0 ')]
    shifted = lambda d, dt: dict(d, start=d['start'] + dt)
    best = None
    t_move_done = max([e['t0'] + e['T'] for e in plan['lift_events']] + [x['start'] + x['t'][-1] for x in plan['slider_segments']] + [0.0])
    for dr in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        r0 = max(R0o['start'] + delta, t_move_done) + dr
        trial = copy.deepcopy(plan)
        trial['arms']['left'] += [shifted(s, delta) for s in rest_left]
        trial['arms']['right'] = [shifted(R0o, r0 - R0o['start'])] + [shifted(s, delta) for s in pick['arms']['right'] if not s['name'].startswith('R0 ')]
        trial['fingers'] = [[r0] + list(pick['fingers'][0][1:])] + [[f[0] + delta] + list(f[1:]) for f in pick['fingers'][1:]]
        trial['lift_events'] = plan['lift_events'] + [dict(e, t0=e['t0'] + delta) for e in pick['lift_events']]
        (viol, _), _ = sl.dense_check_sl(cx, trial, pick, delta, dt=0.02, t_start=max(r0 - 0.3, t_scan_end - 6.0), t_end=r0 + R0o['duration'] + 3.0, stop_at_first=True)
        print(f'  R0 delay {dr}: violations {len(viol)} {viol[:1]}', flush=True)
        if not viol:
            best = (dr, trial, r0)
            break
    assert best, 'no R0 delay passes the checker'
    dr, plan, r0 = best
    plan['times'] = {k: (v + delta if k.startswith('t_') else v) for k, v in pick['times'].items()}
    plan['times']['t_seat'] = r0 + R0o['duration']
    plan['times']['t_capture'] = t_scan_end
    plan['t_end'] = pick['t_end'] + delta
    pe = [dict(e, t=e['t'] + delta) for e in pick['events'] if not (e['kind'] == 'label' and e['t'] == 0.0)]
    plan['events'] = sorted(events + [dict(t=L0new['start'], kind='label', text='refinement stop: left arm to the stage (0.2 m wrist look), then the S60 pick')] + pe, key=lambda e: e['t'])
    plan['variant'] = name
    plan['sequence'] = 'parallel'
    plan['scan'] = dict(kind='t2_frontal', level=prep['level'], method=prep['method'], D=prep['D'], z=prep['z'], lift=prep['lift'], stations=[prep['samples'][0]['x'], prep['samples'][-1]['x']], log=log, t_scan_end=t_scan_end,
                        delta_pick_shift_s=delta, r0_delay_s=dr, dwell_s=DWELL, source_pick_plan=sl.PLAN_D.name)
    (viol, slack), _ = sl.dense_check_sl(cx, plan, pick, delta, dt=0.01)
    plan['recheck'] = dict(n_violations=len(viol), violations=viol[:12], dt_s=0.01, margins_m=cx.chk.margin, min_slack_mm_by_rule={k: dict(slack_mm=round(v[0], 1), t=round(v[1], 2), left=v[2], right=v[3]) for k, v in sorted(slack.items())})
    if write:
        (sl.PLANS / f'topdown_T2_v7_single130_parallel_{name}.json').write_text(json.dumps(plan))
    print('assembled', name, 'violations', len(viol), 'refinement stop at', round(t_scan_end, 2), 'lifted', round(plan['times']['t_lift_end'], 2), flush=True)
    return plan, dict(n_violations=len(viol), by_rule=sl.summarize(viol), min_slack=plan['recheck']['min_slack_mm_by_rule'], log=log, t_scan_end=t_scan_end, t_lift_end=plan['times']['t_lift_end'])


def cmd_assemble(a):
    import planner_compare_lib as lib
    os.nice(19)
    pick = json.load(open(sl.PLAN_D))
    cx = lib.ex.Ctxs(str(lib.RES / '.parallel_cache.pkl'))
    for lv in [int(x) for x in a.levels.split(',')]:
        prep = json.load(open(RES / f'frontal_L{lv}_prep.json'))
        tr = {h['name']: h for h in json.load(open(RES / f'frontal_L{lv}_transits.json'))['hops']}
        kind = 't2' if (a.kind == 't2' or lv == 2) else 'scan'
        name = f'scan_frontal_T2_S60_cumotion' if kind == 't2' else f'scan_frontal_L{lv}'
        print('level', lv, kind, name, flush=True)
        plan, chk = assemble(cx, prep, tr, pick, name, kind)
        chk['cuplan'] = {h['name']: dict(ok=h['ok'], runs=h['runs']) for h in tr.values()}
        (RES / f'frontal_L{lv}_plan_check.json').write_text(json.dumps(chk, indent=1, default=float))
        print('  violations', chk['n_violations'], 'scan end', round(chk['t_scan_end'], 2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prep', 'assemble'])
    ap.add_argument('--levels', default='3,4,5,6')
    ap.add_argument('--kind', default='scan', choices=['scan', 't2'])
    a = ap.parse_args()
    {'prep': cmd_prep, 'assemble': cmd_assemble}[a.cmd](a)


if __name__ == '__main__':
    main()
