#!/usr/bin/env python3
"""Shared pieces of the T2 planner comparison (previous planner / MoveIt OMPL / MoveIt improved / cuMotion-cuRobo).  NEW file; imports tools/export_plan_topdown_t2_moveit.py, tools/export_plan_topdown_t2_parallel.py and
tools/parallel_t2_lib.py as libraries (nothing existing is changed; the S60 output is untouched).

* export_variant(): the S60 exporter pipeline (build / schedule / to_plan, same re-timing profile 'safe_S60' + v_ext 0.04 + desc_off_min 0.0) with the three free-space transits L0 / R0 / L6 supplied by a planner and the
  straight contact segments = the MoveIt /compute_cartesian_path joint paths of tests/results/moveit_sample_pick_T2_paths.json (identical TCP poses to the S60 plan; used by B, C and D alike).
  Unlike the first MoveIt export (B) the right transit goes to the waiting pose S of the S60 plan and the descent starts from S (B appended a retrace S -> pre pose, see the report).
* plan_metrics(): joint travel, max joint excursion, TCP path length, integrated squared jerk, durations.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_plan_topdown_t2_moveit as etm  # noqa: E402
import export_plan_topdown_t2_parallel as ex  # noqa: E402
import parallel_t2_lib as L  # noqa: E402

RES = HERE.parent / 'tests' / 'results'
PLANS = HERE.parent / 'data' / 'plans'
PLAN_A = PLANS / 'topdown_T2_v7_single130_parallel_safe_S60_v_ext0.04.json'
PATHS_B = RES / 'moveit_sample_pick_T2_paths.json'
ARM_J = etm.ARM_J


def densify(q, max_step=0.02):
    return etm.densify(np.asarray(q, float), max_step)


def transit_samples(q, goal):
    """planner joint path (n, 6) from the start -> samples after the start ending exactly at goal, densified to <= 0.02 rad per sample"""
    q = np.asarray(q, float)
    if np.max(np.abs(q[-1] - goal)) > 1e-12:
        q = np.vstack([q, goal])
    return densify(q)[1:]


def export_variant(cx, name, T, P, v_ext=0.04, extra_note='', log=print):
    """T = dict L0 / R0 / L6 -> (n, 6) samples after the start; P = raw MoveIt path dict (Cartesian segments).  Returns (plan dict, summary dict)"""
    ex.DESC_OFF_MIN = 0.0
    plan, B = cx.base_orig if hasattr(cx, 'base_orig') else cx.base
    cx.base_orig = (plan, B)
    n = {k: len(B[k]['q']) for k in ('L0b', 'L1', 'L3', 'R1', 'R4')}
    n['L4a'] = len(B['ASIDE']['aside-']['q4a'])
    n['L4c'] = len(B['ASIDE']['aside-']['q4c'])
    Bm = dict(B)
    info_len = {}
    Bm['L0'] = dict(B['L0'], q=np.asarray(T['L0'], float))
    Bm['R0'] = dict(B['R0'], q=np.asarray(T['R0'], float))
    cart = etm.cart
    Bm['L0b'] = dict(B['L0b'], q=(r := cart(cx.R, [P['L0b']], 'left', n['L0b']))[0]); info_len['L0b'] = r[1]
    Bm['L1'] = dict(B['L1'], q=(r := cart(cx.R, [P['L1a'], P['L1b']], 'left', n['L1']))[0]); info_len['L1'] = r[1]
    Bm['L3'] = dict(B['L3'], q=(r := cart(cx.R, [P['L3a'], P['L3b']], 'left', n['L3']))[0]); info_len['L3'] = r[1]
    Bm['R1'] = dict(B['R1'], q=(r := cart(cx.R, [P['R1p']], 'right', None))[0]); info_len['R1'] = r[1]
    Bm['R4'] = dict(B['R4'], q=(r := cart(cx.R, [P['R4']], 'right', n['R4']))[0]); info_len['R4'] = r[1]
    q4a, l4a = cart(cx.R, [P['L4a1'], P['L4a2']], 'left', n['L4a'])
    q4c, l4c = cart(cx.R, [P['L4c']], 'left', n['L4c'])
    info_len['L4a'], info_len['L4c'] = l4a, l4c
    Bm['UP'] = {25: dict(qs=np.zeros((0, 6)))}
    Bm['ASIDE'] = {'aside-': dict(q4a=q4a, q4c=q4c, q6=np.asarray(T['L6'], float))}
    cx.base = (plan, Bm)
    cx.B = Bm
    spec = dict(ex.VARIANTS['safe_S60'])
    spec['v_ext'] = v_ext
    spec['up_mm'] = 25.0
    fallback = None
    t0 = time.time()
    try:
        prm, tl, info, viol, slack = ex.schedule(cx, name, spec, log=log)
    except AssertionError as e:
        fallback = str(e)
        log(f'schedule failed: {e} -> S60 values desc_off 0.0 / ext_delay 0.8')
        prm = dict(spec, desc_off=0.0, ext_delay=0.8)
        tl, info = cx.build(prm)
        viol, slack = cx.check(tl, info, dt=0.01)
    by_rule = {}
    for (t_, rule, c_, lim_, sl_, sr_) in viol:
        d_ = by_rule.setdefault(rule, dict(n=0, t_from=t_, t_to=t_, worst_clearance_mm=c_, limit_mm=lim_, at_t=t_, left=sl_, right=sr_))
        d_['n'] += 1
        d_['t_to'] = t_
        if c_ < d_['worst_clearance_mm']:
            d_.update(worst_clearance_mm=c_, at_t=t_, left=sl_, right=sr_)
    pl = ex.to_plan(cx, name, prm, tl, info, viol, slack)
    pl['concept']['note'] = extra_note or ('planner comparison plan: transits L0 / R0 / L6 from the planner, straight segments = MoveIt /compute_cartesian_path, same S60 re-timing profile')
    pl['planner_compare'] = dict(tcp_path_mm={k: round(v * 1000, 1) for k, v in info_len.items()}, schedule_fallback=fallback, name=name)
    summ = dict(name=name, params=prm, times=pl['times'], n_violations=len(viol), violations_by_rule=by_rule, violations=viol[:30], min_slack=pl['recheck']['min_slack_mm_by_rule'], schedule_fallback=fallback,
                export_s=round(time.time() - t0, 1))
    return pl, summ


def restore_base(cx):
    """undo the replacement of cx.base by export_variant (so that the next variant starts from the S60 data again)"""
    if hasattr(cx, 'base_orig'):
        cx.base = cx.base_orig
        cx.B = cx.base_orig[1]


# ====================================================================== metrics
def seg_list(plan, arm):
    return plan['arms'][arm]


def transit_names(plan):
    return {'L0': 'L0 ', 'R0': 'R0 ', 'L6': 'L6 '}


def arm_traj(plan, arm):
    """list of (t_abs array incl. segment start, q array incl. q0) per segment"""
    out = []
    for s in plan['arms'][arm]:
        t = np.concatenate([[s['start']], s['start'] + np.asarray(s['t'], float)])
        q = np.vstack([np.asarray(s['q0'], float), np.asarray(s['q'], float)])
        out.append((s['name'], t, q))
    return out


def jerk_int(t, q, hz=50.0):
    """integrated squared jerk (rad^2/s^5, summed over the joints) of the piecewise-linear q(t) resampled at hz and spline-fitted (cubic)"""
    t = np.asarray(t, float)
    keep = np.concatenate([[True], np.diff(t) > 1e-9])
    t, q = t[keep], np.asarray(q)[keep]
    if len(t) < 4:
        return 0.0
    tu = np.arange(t[0], t[-1], 1.0 / hz)
    tu = np.append(tu, t[-1])
    qu = np.array([np.interp(tu, t, q[:, j]) for j in range(q.shape[1])]).T
    cs = CubicSpline(tu, qu, axis=0)
    a3 = 6.0 * cs.c[0]                                              # (n_intervals, 6) jerk per interval
    dt = np.diff(tu)
    return float(np.sum(a3 ** 2 * dt[:, None]))


def plan_metrics(plan, R):
    """R = robot_kin.Robot (FK in the arm base frame for the TCP path length)"""
    out = dict(arms={}, transits={})
    for arm in ('left', 'right'):
        segs = arm_traj(plan, arm)
        Q = np.vstack([q for _, _, q in segs])
        travel = float(sum(np.abs(np.diff(q, axis=0)).sum() for _, _, q in segs))
        exc = float(np.max(np.ptp(Q, axis=0)))
        P = np.array([R.fk_tcp(arm, v)[:3, 3] for v in Q])
        # TCP path per segment (sum), not across segment joins (they coincide)
        tcp = 0.0
        for _, _, q in segs:
            Pq = np.array([R.fk_tcp(arm, v)[:3, 3] for v in q])
            tcp += float(np.linalg.norm(np.diff(Pq, axis=0), axis=1).sum())
        out['arms'][arm] = dict(joint_travel_rad=round(travel, 3), max_joint_excursion_rad=round(exc, 3), tcp_path_m=round(tcp, 4),
                                jerk_int=round(sum(jerk_int(t, q) for _, t, q in segs), 1), per_joint_travel=[round(float(np.abs(np.diff(Q, axis=0))[:, j].sum()), 3) for j in range(6)])
    for key, arm, pre in (('L0', 'left', 'L0 '), ('R0', 'right', 'R0 '), ('L6', 'left', 'L6 ')):
        s = next(s for s in plan['arms'][arm] if s['name'].startswith(pre))
        t = np.concatenate([[0.0], s['t']])
        q = np.vstack([s['q0'], s['q']])
        Pq = np.array([R.fk_tcp(arm, v)[:3, 3] for v in q])
        out['transits'][key] = dict(duration_s=round(float(s['duration']), 3), joint_travel_rad=round(float(np.abs(np.diff(q, axis=0)).sum()), 3), max_joint_excursion_rad=round(float(np.max(np.ptp(q, axis=0))), 3),
                                    tcp_path_m=round(float(np.linalg.norm(np.diff(Pq, axis=0), axis=1).sum()), 4), jerk_int=round(jerk_int(s['start'] + t, q), 1), samples=int(len(q)),
                                    max_joint_step_rad=round(float(np.abs(np.diff(q, axis=0)).max()), 4))
    out['times'] = {k: round(v, 2) for k, v in plan['times'].items() if k in ('t_lift_end', 't_left_home', 't_pull', 't_clamp0', 't_vent', 't_extract_end', 't_seat')}
    out['cycle_to_lift_s'] = round(plan['times']['t_lift_end'], 2)
    out['left_home_s'] = round(plan['times']['t_left_home'], 2)
    return out
