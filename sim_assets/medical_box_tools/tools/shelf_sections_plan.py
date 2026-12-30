#!/usr/bin/env python3
"""Per-section plans of the shelf-section study (simulation only; CPU, the cuRobo step is tools/shelf_sections_cuplan.py).  NEW script; library calls into tools/scan_frontal_plan.py (finish_t2, arm_seg, sl_seg),
tools/scan_pick_lib.py (slider-aware dense checker) and tools/planner_compare_lib.py (transit_samples) without changing them.

  hops      hop list for cuRobo: A home -> scan station (plan slider), R scan -> stage (pick world), R0 right home -> pre pose, L6 aside -> home      -> tests/results/shelf_sections/hops/<tag>.json
  assemble  (1) pick plan: the RRT pick plan with the cuRobo R0 / L6 transits (each used only if the dense checker stays clean), (2) combined plan home -> scan station -> refinement stop -> pick -> lift 50 mm
            = the T2 frontal plan structure (tools/scan_frontal_plan.assemble kind 't2') with the section's AMR shift, scan slider and pick sliders       -> data/plans/topdown_T2_v7_single130_parallel_shelfsec_<tag>.json
Design record read from tests/results/shelf_sections/design/<tag>.json (written by tools/shelf_sections_run.py).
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

DESIGN_DIR = S.SEC_DIR / 'design'
HOPS_DIR = S.SEC_DIR / 'hops'
DWELL = 0.6


def load_design(tag):
    return json.load(open(DESIGN_DIR / f'{tag}.json'))


def cmd_hops(a):
    d = load_design(a.tag)
    par = json.load(open(S.PLANS / f'topdown_T2_v7_single130_parallel_shelfsec_{a.tag}_rrt.json'))
    base = json.load(open(S.PLANS / f'shelfsec_{a.tag}_base.json'))
    sc, pk = d['scan'], d['pick']
    q_stage = np.array(next(s for s in par['arms']['left'] if s['name'].startswith('L0 '))['q'][-1])
    q_pre70 = np.array(next(s for s in base['arms']['right'] if s['name'].startswith('R0 '))['q'][-1])
    L4c = next(s for s in par['arms']['left'] if s['name'].startswith('L4c'))
    q_aside = np.array(L4c['q'][-1])
    sr, lift_p, sl_p = pk['sr'], pk['lift'], pk['sl']
    alts = d.get('scan_alts')
    if not alts:                                                           # design made before the alternatives were stored: re-read them from the scan search file
        from shelf_sections import station_key
        fn = S.SEC_DIR / 'scan' / f"L{d['level']}_{d['section']}_{d['shift']:+.3f}.json"
        if not fn.exists():
            fn = S.SEC_DIR / 'scan' / f"L{d['level']}_{d['section']}_{d['shift']:+.3f}_{pk['carton']}.json"
        alts = sorted(json.load(open(fn))['best'], key=station_key)[:16] if fn.exists() else [sc]
    hops = [dict(name='A', arm='left', start=[0.0] * 6, goal=sc['q'], lift=sc['lift'], sl=S.SL_PLAN, sr=sr, world='Rhome', exclude=[], alts=[{k: v for k, v in a_.items()} for a_ in alts]),
            dict(name='R', arm='left', start='@A', goal=q_stage.tolist(), lift=lift_p, sl=sl_p, sr=sr, world='Rhome', exclude=['target_carton']),
            dict(name='R0', arm='right', start=[0.0] * 6, goal=q_pre70.tolist(), lift=lift_p, sl=sl_p, sr=sr, world='Lhome', exclude=['target_carton']),
            dict(name='L6', arm='left', start=q_aside.tolist(), goal=[0.0] * 6, lift=lift_p, sl=sl_p, sr=sr, world='L6', exclude=['target_carton'])]
    if False and abs(sl_p - S.SL_PLAN) > 0.01:      # slider-return variant (implemented in finish_section, NOT used: the left arm must leave the aside pose before the right extract, so the slider return would delay the extract by ~7 s)                    # home at a moved left slider is close to the stand (cuRobo: link2 - stand), so a second return transit at the PLAN slider is planned (the slider returns first, arm fixed at the aside pose)
        hops.append(dict(name='L6s', arm='left', start=q_aside.tolist(), goal=[0.0] * 6, lift=lift_p, sl=S.SL_PLAN, sr=sr, world='L6', exclude=['target_carton']))
    HOPS_DIR.mkdir(parents=True, exist_ok=True)
    (HOPS_DIR / f'{a.tag}.json').write_text(json.dumps(hops))
    print('hops', a.tag, [h['name'] for h in hops])


# ------------------------------------------------------------------------------------------------ assemble
def make_cx(tag, level, carton, shift, lift, sl, sr):
    """the Ctxs of ex (parallel exporter) for this section: same checker as the pick plan"""
    import export_plan_topdown_t2 as x1
    import export_plan_topdown_t2_parallel as ex
    S.set_target(level, carton, base_plan_name=f'shelfsec_{tag}_base.json', P=S.pull_for(level))
    x1.POSE = dict(d=S.D0, lat=S.lat_for(next(it['c'][0] for it in S.CAB['cartons'][f'Shelf_0{level}'] if it['name'] == carton), shift), lift=lift, sl=sl, sr=sr)
    ex.DESC_OFF_MIN = 0.0
    cx = ex.Ctxs(str(S.SEC_DIR / 'cache' / f'{tag}.pkl'))
    return ex, cx


def schedule_ext(ex, cx, name, spec, desc_max=12.0, ext_max=12.0, log=print):
    """tools/export_plan_topdown_t2_parallel.schedule with wider search ranges for the two free times (descent start after the pull start up to desc_max s, extract start after the left retract up to ext_max s, 0.1 s steps);
    the checks (dense two-arm check, same windows and rules) are unchanged.  Used only when the standard ranges (3 s / 4 s) have no feasible value: the right arm then simply waits longer for the left arm."""
    prm = dict(spec)
    chosen = None
    for d in np.arange(ex.DESC_OFF_MIN, desc_max + 1e-9, 0.1):
        prm['desc_off'] = round(float(d), 2)
        tl, info = cx.build(prm)
        viol, _ = cx.check(tl, info, dt=0.04, t_start=info['t_pull'] - 0.6, t_end=info['t_clamp0'] + 0.3, stop_at_first=True)
        if not viol:
            chosen = prm['desc_off']
            break
    assert chosen is not None, f'{name}: no feasible descent start (searched up to {desc_max} s)'
    prm['desc_off'] = chosen
    chosen = None
    for e in np.arange(0.2, ext_max + 1e-9, 0.1):
        prm['ext_delay'] = round(float(e), 2)
        tl, info = cx.build(prm)
        viol, _ = cx.check(tl, info, dt=0.04, t_start=info['t_ret0'] - 0.3, stop_at_first=True)
        if not viol:
            chosen = prm['ext_delay']
            break
    assert chosen is not None, f'{name}: no feasible extract start (searched up to {ext_max} s)'
    prm['ext_delay'] = chosen
    tl, info = cx.build(prm)
    viol, slack = cx.check(tl, info, dt=0.01)
    log(f'{name}: EXTENDED search desc_off {prm["desc_off"]} ext_delay {prm["ext_delay"]} cycle {info["t_cycle"]:.2f} s, dense check (10 ms) violations {len(viol)}')
    return prm, tl, info, viol, slack


UPS = (25, 30, 35, 40, 50, 60, 20, 15, 10, 5, 0)         # waiting heights S above the pre pose (mm) available in parallel_t2_lib.make_up; 25 = the T2 / S60 value, tried first


def choose_up(ex, cx, spec, log):
    """waiting height of the right arm that keeps the static arm-arm rule while the left arm presses / pulls: the first up_mm whose pull window is clean with the right arm waiting at S (descent start 8 s after the pull start)"""
    tried = []
    for u in UPS:
        prm = dict(spec, up_mm=float(u), desc_off=8.0, ext_delay=0.8)
        tl, info = cx.build(prm)
        viol, _ = cx.check(tl, info, dt=0.04, t_start=info['t_pull'] - 0.6, t_end=info['t_pull'] + 4.0, stop_at_first=True)
        tried.append(dict(up_mm=u, clean=not viol))
        if not viol:
            log.append(dict(waiting_height_search=tried))
            return float(u)
    log.append(dict(waiting_height_search=tried))
    return None


def pick_plan_cu(ex, cx, tag, tr, log, l6key='L6', slider_mode=False):
    """RRT pick plan with the cuRobo R0 / L6 transits; combos tried in the order (R0 cu, L6 cu), (R0 cu), (L6 cu), (none); the first with 0 dense-check violations wins"""
    import planner_compare_lib as lib
    plan0, B0 = cx.base
    spec = dict(ex.VARIANTS['safe_S60'])
    spec['v_ext'] = 0.04
    spec['up_mm'] = 25.0
    combos = [(True, True), (True, False), (False, True), (False, False)]
    if slider_mode:
        combos = [(True, False), (False, False)]
    res = None
    for use_r0, use_l6 in combos:
        use_r0 &= bool(tr['R0']['ok'])
        use_l6 &= bool(tr[l6key]['ok']) and not slider_mode

        Bm = dict(B0)
        if use_r0:
            Bm['R0'] = dict(B0['R0'], q=lib.transit_samples(np.asarray(tr['R0']['positions']), np.asarray(tr['R0']['goal'])))
        if use_l6:
            A = dict(B0['ASIDE']['aside-'])
            A['q6'] = lib.transit_samples(np.asarray(tr[l6key]['positions']), np.asarray(tr[l6key]['goal']))
            Bm['ASIDE'] = {'aside-': A}
        elif slider_mode:                                                         # the left home transit is added by finish_section after the slider return (q6 None = the left arm ends at the aside pose)
            A = dict(B0['ASIDE']['aside-'])
            A['q6'] = None
            Bm['ASIDE'] = {'aside-': A}
        cx.base, cx.B = (plan0, Bm), Bm
        name = f'shelfsec_{tag}_cu'
        spec['up_mm'] = 25.0
        u = choose_up(ex, cx, spec, log if (use_r0, use_l6) == combos[0] else [])
        if u is None:
            log.append(dict(combo=dict(R0_cuRobo=use_r0, L6_cuRobo=use_l6), error='no waiting height keeps the static arm-arm rule during the pull'))
            print('  no waiting height keeps the static arm-arm rule', flush=True)
            continue
        spec['up_mm'] = u
        extended = False
        try:
            prm, tl, info, viol, slack = ex.schedule(cx, name, spec)
        except AssertionError as e:
            print('  schedule failed', e, '-> extended search ranges', flush=True)
            try:
                prm, tl, info, viol, slack = schedule_ext(ex, cx, name, spec)
                extended = True
            except AssertionError as e2:
                log.append(dict(combo=dict(R0_cuRobo=use_r0, L6_cuRobo=use_l6), error=str(e2)))
                print('  schedule failed', e2, flush=True)
                continue
        # the pick-only schedule starts R0 together with L0 (as T2); in the combined plan L0 is replaced by the scan -> stage transit and R0 gets its own start time (finish_section searches it with the dense checker),
        # so violations of the R0 transit itself are not decisive here; every other violation is
        viol_all = viol
        viol = [v for v in viol if not (v[5].startswith('R0') or v[4].startswith('L0 home'))]                      # (the L0 home -> stage placeholder is replaced by the scan -> stage transit)
        by = {}
        for (t_, rule, c_, lim_, ls_, rs_) in viol:
            b_ = by.setdefault(f'{rule} | {ls_} | {rs_}', dict(n=0, t_from=t_, worst_clearance_mm=c_, limit_mm=lim_))
            b_['n'] += 1
            b_['worst_clearance_mm'] = min(b_['worst_clearance_mm'], c_)
        log.append(dict(combo=dict(R0_cuRobo=use_r0, L6_cuRobo=use_l6), n_violations=len(viol), n_ignored_L0_R0_overlap=len(viol_all) - len(viol), cycle_s=float(info['t_lift_end']), by_rule=by, extended_schedule_search=extended, desc_off=prm.get('desc_off'), ext_delay=prm.get('ext_delay')))
        print('  combo R0 cu', use_r0, 'L6 cu', use_l6, 'violations', len(viol), '(ignored R0 overlap', len(viol_all) - len(viol), ') cycle', round(info['t_lift_end'], 2), flush=True)
        if not viol:
            res = (ex.to_plan(cx, name, prm, tl, info, viol, slack), dict(R0_cuRobo=use_r0, L6_cuRobo=use_l6), 0)
            break
        if res is None or len(viol) < res[2]:                                   # keep the plan with the fewest violations as the fallback result (reported as an own-checker failure)
            res = (ex.to_plan(cx, name, prm, tl, info, viol, slack), dict(R0_cuRobo=use_r0, L6_cuRobo=use_l6), len(viol))
    cx.base, cx.B = (plan0, B0), B0
    return res


def finish_section(cx, plan, pick, L0new, t_scan_end, log, events, prep, name, ret=None):
    """fork of tools/scan_frontal_plan.finish_t2 (unchanged logic) + optional slider return before the left home transit: ret = dict(sl_from, sl_to, T) -> the left slider moves back to the plan value (arm fixed at the aside pose),
    then the left arm goes home (cuRobo transit planned at the plan slider)"""
    import scan_frontal_plan as sfp
    import scan_pick_lib as sl
    L0o = next(s for s in pick['arms']['left'] if s['name'].startswith('L0 '))
    delta = (L0new['start'] + L0new['duration']) - (L0o['start'] + L0o['duration'])
    R0o = next(s for s in pick['arms']['right'] if s['name'].startswith('R0 '))
    rest_left = [s for s in pick['arms']['left'] if not s['name'].startswith('L0 ')]
    shifted = lambda d, dt: dict(d, start=d['start'] + dt)
    t_move_done = max([e['t0'] + e['T'] for e in plan['lift_events']] + [x['start'] + x['t'][-1] for x in plan['slider_segments']] + [0.0])
    Ts = ret['T'] if ret else 0.0
    L4c = next(s for s in pick['arms']['left'] if s['name'].startswith('L4c'))
    t_ret_slider = L4c['start'] + L4c['duration'] + delta

    def left_shifted():
        out = []
        for s in rest_left:
            out.append(shifted(s, delta + (Ts if (ret and s['name'].startswith('L6')) else 0.0)))
        return out
    best = None
    for dr in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        r0 = max(R0o['start'] + delta, t_move_done) + dr
        trial = copy.deepcopy(plan)
        trial['arms']['left'] += left_shifted()
        trial['arms']['right'] = [shifted(R0o, r0 - R0o['start'])] + [shifted(s, delta) for s in pick['arms']['right'] if not s['name'].startswith('R0 ')]
        trial['fingers'] = [[r0] + list(pick['fingers'][0][1:])] + [[f[0] + delta] + list(f[1:]) for f in pick['fingers'][1:]]
        trial['lift_events'] = plan['lift_events'] + [dict(e, t0=e['t0'] + delta) for e in pick['lift_events']]
        if ret:
            trial['slider_segments'] = plan['slider_segments'] + [sfp.sl_seg(t_ret_slider, ret['sl_from'], ret['sl_to'], Ts)]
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
    t_end_pick = pick['t_end'] + delta
    if ret:
        # slider back to the plan value (left arm fixed at the aside pose), then the cuRobo home transit planned at the plan slider; earliest start (0.5 s steps) where the dense two-arm check stays clean
        qa = np.asarray(L4c['q'][-1])
        l6 = sfp.arm_seg('L6 ->home', qa, ret['L6_samples'], 0.0)
        t_latest = plan['times']['t_lift_end'] + 0.5
        t_sr = None
        for t_try in np.arange(t_ret_slider, t_latest + 1e-6, 0.5):
            trial = copy.deepcopy(plan)
            trial['slider_segments'].append(sfp.sl_seg(float(t_try), ret['sl_from'], ret['sl_to'], Ts))
            (viol, _), _ = sl.dense_check_sl(cx, trial, pick, delta, dt=0.02, t_start=float(t_try) - 0.1, t_end=float(t_try) + Ts + 0.1, stop_at_first=True)
            if not viol:
                t_sr, plan = float(t_try), trial
                break
        if t_sr is None:
            raise RuntimeError('left slider return: no start time passes the checker')
        t_l6 = None
        for t_try in np.arange(t_sr + Ts, t_latest + l6['duration'] + 3.0, 0.5):
            trial = copy.deepcopy(plan)
            trial['arms']['left'].append(dict(l6, start=float(t_try)))
            (viol, _), _ = sl.dense_check_sl(cx, trial, pick, delta, dt=0.02, t_start=float(t_try) - 0.1, t_end=float(t_try) + l6['duration'] + 0.2, stop_at_first=True)
            if not viol:
                t_l6, plan = float(t_try), trial
                break
        if t_l6 is None:
            raise RuntimeError('left home transit at the plan slider: no start time passes the checker')
        plan['times']['t_left_home'] = t_l6 + l6['duration']
        log.append(dict(hop='left_home_after_slider_return', t_slider_return=t_sr, t_l6=t_l6, l6_s=l6['duration']))
        pick = dict(pick, events=[dict(e, t=(plan['times']['t_left_home'] - delta + 0.2) if e['kind'] == 'check_left_home' else e['t']) for e in pick['events']])
    plan['t_end'] = max(t_end_pick, plan['times']['t_left_home'] + 0.6)
    pe = [dict(e, t=e['t'] + delta) for e in pick['events'] if not (e['kind'] == 'label' and e['t'] == 0.0)]
    evs = events + [dict(t=L0new['start'], kind='label', text='refinement stop: left arm to the stage (0.2 m wrist look), then the S60 pick')] + pe
    if ret:
        evs.append(dict(t=t_ret_slider, kind='label', text='left slider back to the plan value, then the left arm goes home'))
    plan['events'] = sorted(evs, key=lambda e: e['t'])
    plan['variant'] = name
    plan['sequence'] = 'parallel'
    plan['scan'] = dict(kind='t2_frontal', level=prep['level'], method=prep['method'], D=prep['D'], z=prep['z'], lift=prep['lift'], stations=[prep['samples'][0]['x'], prep['samples'][-1]['x']], log=log, t_scan_end=t_scan_end,
                        delta_pick_shift_s=delta, r0_delay_s=dr, dwell_s=DWELL, source_pick_plan=name + '_pick', slider_return=({k: v for k, v in ret.items() if k != 'L6_samples'} if ret else None))
    (viol, slack), _ = sl.dense_check_sl(cx, plan, pick, delta, dt=0.01)
    plan['recheck'] = dict(n_violations=len(viol), violations=viol[:12], dt_s=0.01, margins_m=cx.chk.margin, min_slack_mm_by_rule={k: dict(slack_mm=round(v[0], 1), t=round(v[1], 2), left=v[2], right=v[3]) for k, v in sorted(slack.items())})
    print('assembled', name, 'violations', len(viol), 'refinement stop at', round(t_scan_end, 2), 'lifted', round(plan['times']['t_lift_end'], 2), flush=True)
    return plan, dict(n_violations=len(viol), by_rule=sl.summarize(viol), min_slack=plan['recheck']['min_slack_mm_by_rule'], log=log, t_scan_end=t_scan_end, t_lift_end=plan['times']['t_lift_end'])



def assemble_combined(cx, d, pick, tr, name, log, ret=None):
    import scan_frontal_plan as sfp
    import scan_pick_lib as sl
    sc = d['scan']
    sl_home, sl_pick = S.SL_PLAN, pick['slider_left']
    lift_pick, l_st, s_scan = pick['lift'][0], sc['lift'], sc['slider']
    prep = dict(level=d['level'], method='slider+arm station', D=sc['D'], z=sc['z'], lift=l_st, stations_req=[sc['x']], samples=[dict(x=sc['x'], q=sc['q'], s=s_scan, slack_mm=sc['slack_mm'])])
    plan = copy.deepcopy(pick)
    plan['arms'] = {'left': [], 'right': []}
    plan['lift_events'], plan['fingers'], plan['events'], plan['slider_segments'] = [], [], [], []
    plan['slider_left'] = sl_home                                                 # start slider (home hop); the pick slider is reached by plan['slider_segments']
    events = []
    t = 0.0

    def add_move(pl, t, lift_a, lift_b, s_a, s_b):
        Tl, Ts = sl.lift_T(lift_b - lift_a), sl.lift_T(s_b - s_a)
        if Tl > 0:
            pl['lift_events'].append(dict(t0=t, T=Tl, lift_from=lift_a, lift_to=lift_b))
        if Ts > 0:
            pl['slider_segments'].append(sfp.sl_seg(t, s_a, s_b, Ts))
        return max(Tl, Ts)

    def window(pl, t0, t1):
        return sfp.check_window(cx, pl, None, 1e9, t0, t1)

    hA = tr['A']
    assert hA['ok'], 'hop A (home -> scan station) has no cuRobo path'
    qsA = sfp._samples(hA)
    chosen = None
    for f in ((0.0, 0.25, 0.5, 0.75, 1.0) if abs(l_st - lift_pick) > 1e-6 else (0.0,)):
        trial = copy.deepcopy(plan)
        Tm = add_move(trial, t, lift_pick, l_st, sl_home, sl_home)
        s = sfp.arm_seg('S0 home->station', np.zeros(6), qsA, t + f * Tm)
        trial['arms']['left'].append(s)
        t_end = max(t + Tm, s['start'] + s['duration'])
        v = window(trial, t, t_end)
        print(f'  hop A f={f}: arm {s["duration"]:.2f} s, move {Tm:.2f} s, violations {len(v)} {v[:1]}', flush=True)
        if not v:
            chosen = (f, trial, s, t_end, Tm)
            break
    if not chosen:
        raise RuntimeError('hop A: no overlap fraction passes the checker')
    f, plan, s, t, Tm = chosen
    log.append(dict(hop='A', f=f, move_s=Tm, arm_s=s['duration'], t_end=t))
    if abs(s_scan - sl_home) > 1e-6:                                              # slider to the scan value, arm fixed
        Ts = sl.lift_T(s_scan - sl_home)
        plan['slider_segments'].append(sfp.sl_seg(t, sl_home, s_scan, Ts))
        v = window(plan, t, t + Ts)
        print(f'  slider {sl_home:+.3f} -> {s_scan:+.3f} in {Ts:.2f} s, violations {len(v)} {v[:1]}', flush=True)
        if v:
            raise RuntimeError(f'scan slider move violates the own rules: {v[:1]}')
        log.append(dict(hop='slider_out', duration_s=Ts))
        t += Ts
    events.append(dict(t=t, kind='label', text=f"shelf section L{d['level']} {d['section']}: scan station (x {sc['x']:+.3f} m, standoff {sc['D']:.2f} m)"))
    events.append(dict(t=t + 0.3, kind='scan_capture', tag=f"L{d['level']}_{d['section']}", level=d['level'], idx=0))
    log.append(dict(hop='capture', t_capture=t + 0.3))
    t += DWELL
    q_cur = np.asarray(sc['q'])
    s_last = s_scan
    if abs(s_last - sl_pick) > 1e-6:                                              # slider to the pick value (arm fixed)
        Ts = sl.lift_T(s_last - sl_pick)
        plan['slider_segments'].append(sfp.sl_seg(t, s_last, sl_pick, Ts))
        v = window(plan, t, t + Ts)
        print(f'  slider {s_last:+.3f} -> {sl_pick:+.3f} in {Ts:.2f} s, violations {len(v)} {v[:1]}', flush=True)
        if v:
            raise RuntimeError(f'pick slider move violates the own rules: {v[:1]}')
        log.append(dict(hop='slider_to_pick', duration_s=Ts))
        t += Ts
        s_last = sl_pick
    hR = tr['R']
    assert hR['ok'], 'hop R (scan -> stage) has no cuRobo path'
    qsR = sfp._samples(hR)
    chosen = None
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        trial = copy.deepcopy(plan)
        Tm = add_move(trial, t, l_st, lift_pick, sl_pick, sl_pick)
        s = sfp.arm_seg('L0 scan->stage', q_cur, qsR, t + f * Tm)
        trial['arms']['left'].append(s)
        t_end = max(t + Tm, s['start'] + s['duration'])
        v = window(trial, t, t_end)
        print(f'  hop R f={f}: arm {s["duration"]:.2f} s, move {Tm:.2f} s, violations {len(v)} {v[:1]}', flush=True)
        if not v:
            chosen = (f, trial, s, t_end, Tm)
            break
    if not chosen:
        raise RuntimeError('hop R: no overlap fraction passes the checker')
    f, plan, L0new, t_scan_end, Tm = chosen
    log.append(dict(hop='R', f=f, move_s=Tm, arm_s=L0new['duration'], t_start=t, t_end=t_scan_end))
    return finish_section(cx, plan, pick, L0new, t_scan_end, log, events, prep, name, ret)


def cmd_assemble(a):
    import scan_pick_lib as sl
    d = load_design(a.tag)
    pk = d['pick']
    ex, cx = make_cx(a.tag, d['level'], pk['carton'], d['shift'], pk['lift'], pk['sl'], pk['sr'])
    tr = {h['name']: h for h in json.load(open(S.SEC_DIR / 'transits' / f'{a.tag}.json'))['hops']}
    if tr['A'].get('chosen'):                                                 # the cuRobo stage tries the scan stations in the order of the design and keeps the first one whose home -> station transit exists
        d['scan'] = dict(d['scan'], **tr['A']['chosen'])
    out = dict(tag=a.tag, level=d['level'], section=d['section'], variants=[], scan_used={k: v for k, v in d['scan'].items() if k not in ('q',)})
    modes = ['direct']                                                        # cuRobo L6 where it succeeds (combo order in pick_plan_cu), else the RRT union transit of the S60 library; the dense checker is the arbiter
    if 'L6s' in tr and tr['L6s']['ok'] and not tr['L6']['ok']:
        modes.append('slider_return')
    best = None
    for mode in modes:
        log = []
        key = 'L6s' if mode == 'slider_return' else 'L6'
        got = pick_plan_cu(ex, cx, a.tag, tr, log, key, slider_mode=(mode == 'slider_return'))
        rec = dict(mode=mode, pick_plan_combos=log)
        out['variants'].append(rec)
        if got is None:
            rec['error'] = 'no pick plan schedule'
            continue
        pick, used, _nv = got
        rec.update(pick_transits_used=used, pick_plan_violations=pick['recheck']['n_violations'])
        clog = []
        import planner_compare_lib as lib
        ret = dict(sl_from=pk['sl'], sl_to=S.SL_PLAN, T=sl.lift_T(pk['sl'] - S.SL_PLAN),
                   L6_samples=lib.transit_samples(np.asarray(tr['L6s']['positions']), np.asarray(tr['L6s']['goal']))) if mode == 'slider_return' else None
        try:
            plan, chk = assemble_combined(cx, d, pick, tr, f'shelfsec_{a.tag}', clog, ret)
        except Exception as e:
            import traceback
            rec.update(ok=False, error=f'{type(e).__name__}: {e}', log=clog, tb=traceback.format_exc()[-1200:])
            print('  variant', mode, 'failed:', rec['error'], flush=True)
            continue
        plan['shelf_sections'] = dict(level=d['level'], section=d['section'], carton=pk['carton'], shift=d['shift'], sl=pk['sl'], sr=pk['sr'], tag=a.tag, left_home_mode=mode)
        plan['scan']['shift_m'] = d['shift']
        rec.update(ok=chk['n_violations'] == 0, n_violations=chk['n_violations'], by_rule=chk['by_rule'], min_slack=chk['min_slack'], log=clog, t_scan_end=chk['t_scan_end'], t_lift_end=chk['t_lift_end'])
        if best is None or chk['n_violations'] < best[0]:
            best = (chk['n_violations'], plan, pick, mode, rec)
        if chk['n_violations'] == 0:
            break
    if best is None:
        out.update(ok=False, error='; '.join(str(v.get('error')) for v in out['variants']))
        print('ASSEMBLE FAILED', a.tag, out['error'], flush=True)
    else:
        nv, plan, pick, mode, rec = best
        (S.PLANS / f'topdown_T2_v7_single130_parallel_shelfsec_{a.tag}_cu.json').write_text(json.dumps(pick))
        (S.PLANS / f'topdown_T2_v7_single130_parallel_shelfsec_{a.tag}.json').write_text(json.dumps(plan))
        out.update(ok=nv == 0, mode=mode, n_violations=nv, by_rule=rec['by_rule'], min_slack=rec['min_slack'], pick_transits_used=rec.get('pick_transits_used'), t_scan_end=rec['t_scan_end'], t_lift_end=rec['t_lift_end'])
        print('ASSEMBLED', a.tag, mode, 'violations', nv, 'scan end', round(rec['t_scan_end'], 2), 'lifted', round(rec['t_lift_end'], 2), flush=True)
    (S.SEC_DIR / 'assemble').mkdir(parents=True, exist_ok=True)
    (S.SEC_DIR / 'assemble' / f'{a.tag}.json').write_text(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['hops', 'assemble'])
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    os.nice(19)
    {'hops': cmd_hops, 'assemble': cmd_assemble}[a.cmd](a)


if __name__ == '__main__':
    main()
