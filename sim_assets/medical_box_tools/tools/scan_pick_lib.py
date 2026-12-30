#!/usr/bin/env python3
"""Shared pieces of the scan-then-pick plan (simulation only).  NEW file (library for tools/scan_pick_plan.py, tools/scan_pick_cuplan.py, tools/scan_pick_check.py).

The plan = [scan phase: left wrist camera (Gemini 305) visits one scan pose per shelf level, the lift joint brings it to each level] + [the UNCHANGED S60 / cuRobo pick plan of
data/plans/topdown_T2_v7_single130_parallel_safe_S60_cumotion.json shifted in time; only the left transit L0 (now: last scan pose -> stage) is replaced].
Lift moves use the cosine ease of the Isaac executor (lift_events), sized to the S60 fraction (0.6) of the lift limits 0.3 m/s / 0.5 m/s^2 (config/joint_limits.yaml): peak v = pi/2 dz / T <= 0.18 m/s, peak a = pi^2/2 dz / T^2 <= 0.30 m/s^2.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parallel_t2_lib as L  # noqa: E402

PLANS = HERE.parent / 'data' / 'plans'
RES = HERE.parent / 'tests' / 'results'
PLAN_D = PLANS / 'topdown_T2_v7_single130_parallel_safe_S60_cumotion.json'
V_LIFT, A_LIFT = 0.6 * 0.3, 0.6 * 0.5
LIFT_MIN, LIFT_MAX = -0.6235, 0.6265


def lift_T(dz):
    """duration (s) of a cosine-ease lift move of |dz| m inside the S60 limits"""
    dz = abs(dz)
    if dz < 1e-6:
        return 0.0
    return max(0.5 * math.pi * dz / V_LIFT, math.sqrt(0.5 * math.pi ** 2 * dz / A_LIFT))


def lift_value(events, t, lift0):
    v = lift0
    for e in events:
        if t >= e['t0']:
            x = min((t - e['t0']) / e['T'], 1.0)
            v = e['lift_from'] + (e['lift_to'] - e['lift_from']) * 0.5 * (1 - math.cos(math.pi * x))
    return v


def seg_from_dict(d):
    kw = {k: d[k] for k in ('kind', 'speed', 'fingers', 'tot') if k in d}
    return L.Seg(d['arm'], d['name'], d['q0'], d['q'], d['t'], d['start'], **kw)


def timeline_from_plan(plan):
    tl = L.Timeline()
    for arm in ('left', 'right'):
        for s in plan['arms'][arm]:
            tl.add(seg_from_dict(s))
    tl.fingers = [(float(f[0]), float(f[1]), float(f[2]), bool(f[3])) for f in plan['fingers']]
    tl.lift = [(e['t0'], e['T'], e['lift_from'], e['lift_to']) for e in plan['lift_events']]
    tl.q_f0 = plan['q_f0']
    return tl


def pick_info(pick):
    """the `info` dict (times + pull progress) that parallel_t2_lib.carton_fn_factory / flags_fn_factory need, rebuilt from the exported pick plan"""
    info = {k: v for k, v in pick['times'].items()}
    n3 = len(next(s for s in pick['arms']['left'] if s['name'].startswith('L3'))['q'])
    tot3 = L.P_PULL + L.PRESS_COMP
    info['prog'] = np.maximum(0.0, tot3 * (np.arange(1, n3 + 1) / n3) - L.PRESS_COMP)
    info['n3'] = n3
    return info


def make_check_fns(pick, T0, c_rest):
    """c_fn / flags_fn of the COMBINED clock (t = scan clock; the pick starts at T0)"""
    tl_p = timeline_from_plan(pick)
    info = pick_info(pick)
    cf = L.carton_fn_factory(tl_p, info, c_rest, pick['lift'][0])
    ff = L.flags_fn_factory(tl_p, info)
    return (lambda t: cf(max(t - T0, 0.0))), (lambda t: ff(max(t - T0, 0.0)))


def dense_check(cx, plan, pick, T0, dt=0.01, t_start=0.0, t_end=None, stop_at_first=False):
    tl = timeline_from_plan(plan)
    cf, ff = make_check_fns(pick, T0, cx.chk.c_rest)
    return L.check_timeline(tl, cx.chk, pick['lift'][0], cf, ff, dt=dt, t_end=t_end, t_start=t_start, stop_at_first=stop_at_first), tl


def summarize(viol):
    by = {}
    for (t_, rule, c_, lim_, sl_, sr_) in viol:
        d = by.setdefault(rule, dict(n=0, t_from=t_, t_to=t_, worst_clearance_mm=c_, limit_mm=lim_, at_t=t_, left=sl_, right=sr_))
        d['n'] += 1
        d['t_to'] = t_
        if c_ < d['worst_clearance_mm']:
            d.update(worst_clearance_mm=c_, at_t=t_, left=sl_, right=sr_)
    return by


# ---------------------------------------------------------------------- slider-aware dense check (frontal scan plans: plan['slider_segments'])
def slider_value(plan, t):
    v = plan['slider_left']
    for s in plan.get('slider_segments', []):
        if t >= s['start']:
            v = float(np.interp(t - s['start'], s['t'], s['s']))
    return v


def dense_check_sl(cx, plan, pick, T0, dt=0.01, t_start=0.0, t_end=None, stop_at_first=False):
    """as dense_check, but the left slider follows plan['slider_segments'] (static clearances re-evaluated for the slider value, quantised to 2 mm)"""
    tl = timeline_from_plan(plan)
    cf, ff = make_check_fns(pick, T0, cx.chk.c_rest) if pick is not None else ((lambda t: cx.chk.c_rest.copy()), (lambda t: dict(left_holds=False, right_free=True, right_held=False, phase='A', left_tool_carton=False)))
    chk = cx.chk
    cache, cur = {}, [plan['slider_left']]

    def ev2(lift):
        k = (round(float(lift), 3), round(cur[0] / 0.002) * 0.002)
        if k not in cache:
            cache[k] = cx.ctx.ev(k[0], k[1], cx.pose['sr'], None)
        return cache[k]
    chk.ev = ev2
    try:
        lift0 = plan['lift'][0]
        T = t_end if t_end is not None else tl.total()
        n = int(math.ceil((T - t_start) / dt))
        viol, slack = [], {}
        for i in range(n + 1):
            t = min(t_start + i * dt, T)
            cur[0] = slider_value(plan, t)
            ql, qr = tl.q_at('left', t), tl.q_at('right', t)
            fr = tl.finger_q(t)
            lift = tl.lift_at(t, lift0)
            fl = ff(t)
            c = chk.clear(ql, qr, fr, cf(t), lift, fl)
            lim = chk.limits(fl)
            for k, L_ in lim.items():
                s = (c[k] - L_) * 1000
                if k not in slack or s < slack[k][0]:
                    slack[k] = (s, t, tl.seg_name('left', t), tl.seg_name('right', t))
                if s < 0:
                    viol.append((round(t, 3), k, round(c[k] * 1000, 1), round(L_ * 1000, 1), tl.seg_name('left', t), tl.seg_name('right', t)))
                    if stop_at_first:
                        return (viol, slack), tl
        return (viol, slack), tl
    finally:
        del chk.ev


def cos_samples(a, b, T, n=20):
    t = np.linspace(0.0, T, n + 1)
    return t.tolist(), (a + (b - a) * 0.5 * (1 - np.cos(np.pi * t / max(T, 1e-9)))).tolist()
