#!/usr/bin/env python3
"""Assemble + check the scan-then-pick plan (simulation only; CPU).  NEW script.
  nice -n 19 python3 tools/scan_pick_plan.py --design tests/results/scan_pick/scan_design.json --transits tests/results/scan_pick/scan_transits.json \
        --name scan_S60_cumotion --out-check tests/results/scan_pick/scan_plan_check.json
-> data/plans/topdown_T2_v7_single130_parallel_<name>.json
Scan phase: per pose the lift joint moves (cosine ease, S60 lift limits), the left arm follows a cuRobo joint path (S60 re-timing vj = aj = 0.6); the arm segment of a hop starts after a fraction f of the lift move,
f = 0 .. 1 chosen as the smallest value whose dense own-checker run (15 mm rules, both arms, time-coupled lift) is clean; capture dwell 0.6 s per pose (event `scan_capture` saves the wrist + head frame in Isaac).
Pick phase = the D plan (cuMotion S60) shifted in time, UNCHANGED except: L0 (home -> stage) is replaced by the cuRobo transit last scan pose -> stage; R0 starts at the shifted time or later (smallest delay that passes the checker).
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan_pick_lib as sl  # noqa: E402
import parallel_t2_lib as L  # noqa: E402
import planner_compare_lib as lib  # noqa: E402

DWELL = 0.6
VJ, AJ = 0.6, 0.6


def seg(name, q0, qs, start):
    qs = np.asarray(qs, float)
    tt = L.tp_speed(np.asarray(q0, float), qs, None, 0, VJ, AJ)
    return dict(name=name, arm='left', start=float(start), duration=float(tt[-1]), q0=[float(x) for x in q0], q=qs.tolist(), t=[float(x) for x in tt], kind='joint', speed=0.0, fingers=0.024)


def _dc(cx, world, plan, pick, T0, **kw):
    with world:
        return sl.dense_check(cx, plan, pick, T0, **kw)


def assemble(cx, des, tr, pick, name, fr_list=(0.0, 0.25, 0.5, 0.75, 1.0), world=None, write=True):
    """des = design (poses), tr = {hop name: transit dict}, pick = pick plan dict (D plan or a corrected re-timed plan with the same segment names).  world = optional context manager (the TRUE world for closed-loop checks)."""
    import contextlib
    world = world or contextlib.nullcontext()
    a = type('A', (), dict(name=name, out_check=None))()
    lift_pick = pick['lift'][0]
    
    plan = copy.deepcopy(pick)
    plan['arms'] = {'left': [], 'right': []}
    plan['lift_events'], plan['fingers'], plan['events'] = [], [], []
    t, lift_cur, q_cur = 0.0, lift_pick, np.zeros(6)
    scan_log, events = [], []
    hops = des['poses']
    for i, p in enumerate(hops + [None]):
        final = p is None
        h = tr['Lstage' if final else f'S{i}']
        assert h['ok'], f"hop {h['name']} has no cuRobo path"
        qs = lib.transit_samples(np.asarray(h['positions']), np.asarray(h['goal']))
        lift_to = lift_pick if final else p['lift']
        dz = lift_to - lift_cur
        Tl = sl.lift_T(dz)
        chosen = None
        for f in fr_list if abs(dz) > 1e-6 else [0.0]:
            trial = copy.deepcopy(plan)
            s = seg(h['name'] if final else f"S{i} -> level {p['level']}{p.get('sub', '')}", q_cur, qs, t + f * Tl)
            trial['arms']['left'].append(s)
            if abs(dz) > 1e-6:
                trial['lift_events'].append(dict(t0=t, T=Tl, lift_from=lift_cur, lift_to=lift_to))
            t_end_hop = max(t + Tl, s['start'] + s['duration'])
            (viol, _), _ = _dc(cx, world, trial, pick, 1e9, dt=0.02, t_start=max(t - 0.1, 0.0), t_end=t_end_hop + 0.05, stop_at_first=True)
            print(f"hop {h['name']} f={f}: arm {s['duration']:.2f} s, lift {Tl:.2f} s, violations {len(viol)} {viol[:1]}", flush=True)
            if not viol:
                chosen = (f, trial, s, t_end_hop)
                break
        assert chosen is not None, f"hop {h['name']}: no overlap fraction passes the checker (even sequential)"
        f, plan, s, t_end_hop = chosen
        scan_log.append(dict(hop=h['name'], f=f, lift_T=Tl, arm_s=s['duration'], t_start=t, t_end=t_end_hop, lift_from=lift_cur, lift_to=lift_to))
        t, lift_cur, q_cur = t_end_hop, lift_to, np.asarray(h['goal'])
        if not final:
            tag = f"scan{i}_level{p['level']}{p.get('sub', '')}"
            events.append(dict(t=t - 0.0, kind='label', text=f"scan {i + 1}/{len(hops)}: shelf level {p['level']}{p.get('sub', '')} (lift {lift_to:+.3f} m)", ))
            events.append(dict(t=t + 0.3, kind='scan_capture', tag=tag, level=p['level'], idx=i))
            scan_log[-1].update(tag=tag, level=p['level'], t_capture=t + 0.3)
            t += DWELL
    # ---- pick phase: shift the D plan by delta so that L0b starts DWELL_PICK after the end of the new L0
    L0o = next(s for s in pick['arms']['left'] if s['name'].startswith('L0 '))
    L0new = plan['arms']['left'].pop()                                          # the 'Lstage' hop
    L0new['name'] = 'L0 scan->stage'
    plan['arms']['left'].append(L0new)
    delta = (L0new['start'] + L0new['duration']) - (L0o['start'] + L0o['duration'])
    t_scan_end = L0new['start'] + L0new['duration']
    R0o = next(s for s in pick['arms']['right'] if s['name'].startswith('R0 '))
    rest_left = [s for s in pick['arms']['left'] if not s['name'].startswith('L0 ')]
    shifted = lambda d, dt: dict(d, start=d['start'] + dt)
    best = None
    for dr in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
        t_lift_done = max([e['t0'] + e['T'] for e in plan['lift_events']] + [0.0])
        r0_start = max(R0o['start'] + delta, t_lift_done) + dr
        trial = copy.deepcopy(plan)
        trial['arms']['left'] += [shifted(s, delta) for s in rest_left]
        trial['arms']['right'] = [shifted(R0o, r0_start - R0o['start'])] + [shifted(s, delta) for s in pick['arms']['right'] if not s['name'].startswith('R0 ')]
        trial['fingers'] = [[r0_start] + list(pick['fingers'][0][1:])] + [[f[0] + delta] + list(f[1:]) for f in pick['fingers'][1:]]
        trial['lift_events'] = plan['lift_events'] + [dict(e, t0=e['t0'] + delta) for e in pick['lift_events']]
        t_chk_end = r0_start + R0o['duration'] + 3.0
        (viol, _), _ = _dc(cx, world, trial, pick, delta, dt=0.02, t_start=max(r0_start - 0.3, t_scan_end - 6.0), t_end=t_chk_end, stop_at_first=True)
        print(f'R0 delay {dr}: violations {len(viol)} {viol[:1]}', flush=True)
        if not viol:
            best = (dr, trial, r0_start)
            break
    assert best is not None, 'no R0 delay passes the checker'
    dr, plan, r0_start = best
    plan['times'] = {k: (v + delta if k.startswith('t_') else v) for k, v in pick['times'].items()}
    plan['times']['t_seat'] = r0_start + R0o['duration']
    plan['times']['t_capture'] = t_scan_end
    plan['t_end'] = pick['t_end'] + delta
    pe = [dict(e, t=e['t'] + delta) for e in pick['events'] if not (e['kind'] == 'label' and e['t'] == 0.0)]
    plan['events'] = sorted(events + [dict(t=L0new['start'], kind='label', text='scan done: left arm to the stage, then the S60 pick')] + pe, key=lambda e: e['t'])
    plan['variant'] = a.name
    plan['sequence'] = 'parallel'
    plan['scan'] = dict(order=des['order'], poses=hops, log=scan_log, t_scan_end=t_scan_end, delta_pick_shift_s=delta, r0_delay_s=dr, dwell_s=DWELL, source_pick_plan=str(sl.PLAN_D.name), not_scannable=des.get('not_scannable', []))
    plan['concept'] = dict(note='scan-then-pick: left wrist camera visits scan poses (lift joint per level), then the unchanged S60 / cuRobo pick; only L0 replaced', cycle_s=dict(scan_done_at_stage=t_scan_end, carton_lifted_50mm=pick['times']['t_lift_end'] + delta))
    # ---- final dense check of the whole timeline
    (viol, slack), tl = _dc(cx, world, plan, pick, delta, dt=0.01)
    by = sl.summarize(viol)
    plan['recheck'] = dict(n_violations=len(viol), violations=viol[:12], dt_s=0.01, margins_m=cx.chk.margin, min_slack_mm_by_rule={k: dict(slack_mm=round(v[0], 1), t=round(v[1], 2), left=v[2], right=v[3]) for k, v in sorted(slack.items())})
    fn = f'topdown_T2_v7_single130_parallel_{a.name}.json'
    if write:
        (sl.PLANS / fn).write_text(json.dumps(plan))
    chk = dict(plan=fn, n_violations=len(viol), by_rule=by, min_slack=plan['recheck']['min_slack_mm_by_rule'], scan_log=scan_log, t_scan_end=t_scan_end, t_lift_end=plan['times']['t_lift_end'], delta=delta, r0_delay=dr)
    print('assembled', fn, 'violations', len(viol), 'scan end', round(t_scan_end, 2), 'lifted', round(plan['times']['t_lift_end'], 2), flush=True)
    return plan, chk


if __name__ == '__main__':
    main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--design', required=True)
    ap.add_argument('--transits', required=True)
    ap.add_argument('--name', default='scan_S60_cumotion')
    ap.add_argument('--out-check', required=True)
    ap.add_argument('--fractions', default='0,0.25,0.5,0.75,1.0')
    a = ap.parse_args()
    import os
    os.nice(19)
    des = json.load(open(a.design))
    tr = {h['name']: h for h in json.load(open(a.transits))['hops']}
    pick = json.load(open(sl.PLAN_D))
    cx = lib.ex.Ctxs(str(lib.RES / '.parallel_cache.pkl'))
    plan, chk = assemble(cx, des, tr, pick, a.name, [float(x) for x in a.fractions.split(',')])
    Path(a.out_check).write_text(json.dumps(chk, indent=1, default=float))


if __name__ == '__main__':
    main()
