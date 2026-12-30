#!/usr/bin/env python3
"""Study A: PARALLEL pre-seat plans for the single-stop top-down pick of T2 (P = 130 mm, suction tool v7 left, LEHF20K2-48 gripper right).  NEW script; imports tools/parallel_t2_lib.py and the existing modules as libraries.

Concept (A1 'pre-seat above'): while the left arm goes home -> stage -> pre -> press -> vacuum gate -> pull, the right arm goes home -> pre pose -> up to a waiting pose S (open fingers, pads 3.5 mm from the
carton faces) and WAITS there; as soon as the dense two-arm check allows it descends to the grasp pose, so that the carton slides out between the (already straddling) open fingers; clamp; vent; the left arm retracts 30 mm
and moves 120 mm aside (away from the extract corridor) and goes home while the right arm extracts 152 mm and the lift joint raises the carton 50 mm.
All joint paths are those of the re-checked plan data/plans/topdown_T2_v7_single130.json (same stop, IK branches, RRT transits) re-timed with per-sample tool speed limits; the new left retract (30 mm + 120 mm aside +
joint transit home valid for any progress of the right extract) is planned here.  Every plan is checked on one common clock with ALL pairwise clearances at dense time samples (tools/parallel_t2_lib.py).

  nice -n 19 python3 tools/export_plan_topdown_t2_parallel.py [--variants cons,mid,fast]   -> data/plans/topdown_T2_v7_single130_parallel_<variant>.json, tests/results/sim_parallel_plan_export.json
The left home transit (RRT, ~1 min) is cached in the scratch dir given by --cache (default tests/results/.parallel_cache.pkl).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parallel_t2_lib as L  # noqa: E402
import export_plan_topdown_t2 as x1  # noqa: E402
import parking as pk  # noqa: E402
import t2_topdown_study as td  # noqa: E402

DESC_OFF_MIN = -0.4                  # --desc-off-min 0.0: right descent starts only after the left pull has started (safe profile interlock)
RES = HERE.parent / 'tests' / 'results'
OUTJ = RES / 'sim_parallel_plan_export.json'

# speed sets: joint = fraction of the joint limits (0.785 rad/s, 5.24 rad/s^2) for the free-space transits; tool speeds in m/s
VARIANTS = {
    # parallelism only: every speed / scale as in the sequential plan (joint 0.5, cart 1.0 / 0.5, approach + descent 20 mm/s, pull / extract 50 mm/s, lift 25 mm/s)
    'cons': dict(vj=0.5, aj=0.5, v_high=0.05, v_app_fast=0.02, v_pull=0.05, v_ret=0.05, v_aside=0.05, v_ext=0.05, lift_T=3.0, v_desc_fast=0.02, ret_mode='aside-', pull_settle=0.15),
    # joint transits 80 % of the limits, faster free-air Cartesian moves, pull / extract 80 mm/s, lift 1.5 s; the last 25 mm of the approach and the last 20 mm of the descent stay at 20 mm/s
    'mid': dict(vj=0.8, aj=0.8, v_high=0.08, v_app_fast=0.04, v_pull=0.08, v_ret=0.08, v_aside=0.10, v_ext=0.08, lift_T=1.5, v_desc_fast=0.04, ret_mode='aside-', pull_settle=0.15),
    # tolerance-first W: plan F's speeds, wide finger opening, the last part of the descent only after the pull (carton at rest); pull_settle 0.3 s
    'tol': dict(vj=1.0, aj=1.0, v_high=0.12, v_app_fast=0.06, v_pull=0.065, pull_slow_mm=30.0, v_pull_slow=0.05, v_ret=0.10, v_aside=0.15, v_ext=0.10, lift_T=0.8, v_desc_fast=0.06, ret_mode='aside-', pull_settle=0.3,
                tol_split=1.0, straddle_m=0.012),
    # joint transits 100 % of the limits, pull / extract 100 mm/s, lift 0.8 s
    'fast': dict(vj=1.0, aj=1.0, v_high=0.12, v_app_fast=0.06, v_pull=0.10, v_ret=0.10, v_aside=0.15, v_ext=0.10, lift_T=0.8, v_desc_fast=0.06, ret_mode='aside-', pull_settle=0.15),
    # SAFE profile S (operator decision 2026-11-20): plan F phases / gates / geometry + camera capture stop, real-arm H-cut transit scalings, slow shelf-side moves, soft press, long vacuum / clamp / vent dwells
    'safe_S': dict(vj=0.4127, aj=0.2863, vc_aj=0.2863, v_high=0.05, v_app_fast=0.02, app_slow_mm=25.0, v_app_slow=0.01, v_pull=0.05, pull_slow_mm=30.0, v_pull_slow=0.03, v_ret=0.05, v_aside=0.05, v_ext=0.05,
                   v_desc_fast=0.02, v_desc_slow=0.02, lift_T=3.0, gate=1.0, clamp_confirm=0.5, vent_dwell=0.5, capture_s=0.6, ret_mode='aside-', pull_settle=0.15),
    'safe_S60': dict(vj=0.6, aj=0.6, vc_aj=0.2863, v_high=0.05, v_app_fast=0.02, app_slow_mm=25.0, v_app_slow=0.01, v_pull=0.05, pull_slow_mm=30.0, v_pull_slow=0.03, v_ret=0.05, v_aside=0.05, v_ext=0.05,
                   v_desc_fast=0.02, v_desc_slow=0.02, lift_T=3.0, gate=1.0, clamp_confirm=0.5, vent_dwell=0.5, capture_s=0.6, ret_mode='aside-', pull_settle=0.15),
}


class Ctxs:
    """everything needed to build / check plans for one stop pose (+ optional parking error)"""

    def __init__(self, cache, log=print):
        self.R = td.setup()
        self.pose, self.cfg = dict(x1.POSE), dict(x1.CFG)
        self.ctx = td.get_ctx(self.pose['d'], self.pose['lat'])
        self.K = td.build_keys(self.ctx.W, self.cfg)
        self.chk = L.Checker(self.ctx, self.pose, self.cfg, self.K)
        self.plan, B = L.load_base()
        B['UP'] = L.make_up(self.ctx, self.K, B, self.pose)
        cp = Path(cache)
        if cp.exists():
            d = pickle.load(open(cp, 'rb'))
        else:
            t0 = time.time()
            asd = L.make_aside(self.ctx, self.K, B, self.pose, -1)
            assert asd['ok'], asd['why']
            log('left aside path ok; planning the left home transit (union of right-arm states) ...')
            q6 = L.left_home_union(self.ctx, self.K, B, self.pose, asd['q4c'][-1])
            assert q6 is not None, 'no left home transit valid for every right-extract state'
            d = dict(aside=asd, q6=q6)
            pickle.dump(d, open(cp, 'wb'))
            log(f'home transit {len(q6)} samples, {time.time() - t0:.0f} s')
        B['ASIDE'] = {'aside-': dict(q4a=d['aside']['q4a'], q4c=d['aside']['q4c'], q6=d['q6'])}
        self.B = B
        self.base = (self.plan, B)
        self.lift0 = self.pose['lift']

    def build(self, prm):
        tl, info = L.build(prm, self.base)
        t0, T = tl.lift[0][0], tl.lift[0][1]
        tl.lift[0] = (t0, T, self.lift0, self.lift0 + td.LIFT_STEP)
        return tl, info

    def check(self, tl, info, dt=0.02, t_start=0.0, t_end=None, stop_at_first=False, chk=None):
        cf = L.carton_fn_factory(tl, info, (chk or self.chk).c_rest, self.lift0)
        ff = L.flags_fn_factory(tl, info)
        return L.check_timeline(tl, chk or self.chk, self.lift0, cf, ff, dt=dt, t_end=t_end, t_start=t_start, stop_at_first=stop_at_first)


def schedule(cx, name, spec, log=print):
    """scan the two free schedule parameters (descent start, extract start) for the earliest dense-check-clean values"""
    t0 = time.time()
    prm = dict(spec)
    # --- descent start relative to the start of the pull
    chosen = None
    for d in np.arange(DESC_OFF_MIN, 3.01, 0.1):
        prm['desc_off'] = round(float(d), 2)
        tl, info = cx.build(prm)
        viol, _ = cx.check(tl, info, dt=0.04, t_start=info['t_pull'] - 0.6, t_end=info['t_clamp0'] + 0.3, stop_at_first=True)
        if not viol:
            chosen = prm['desc_off']
            break
    assert chosen is not None, f'{name}: no feasible descent start'
    prm['desc_off'] = chosen
    # --- extract start relative to the start of the left retract
    chosen = None
    for e in np.arange(0.2, 4.01, 0.1):
        prm['ext_delay'] = round(float(e), 2)
        tl, info = cx.build(prm)
        viol, _ = cx.check(tl, info, dt=0.04, t_start=info['t_ret0'] - 0.3, stop_at_first=True)
        if not viol:
            chosen = prm['ext_delay']
            break
    assert chosen is not None, f'{name}: no feasible extract start'
    prm['ext_delay'] = chosen
    tl, info = cx.build(prm)
    viol, slack = cx.check(tl, info, dt=0.01)
    log(f'{name}: desc_off {prm["desc_off"]} ext_delay {prm["ext_delay"]} cycle {info["t_cycle"]:.2f} s, dense check (10 ms) violations {len(viol)}, {time.time() - t0:.0f} s')
    return prm, tl, info, viol, slack


def events_for(info, prm):
    ev = [dict(t=0.0, kind='label', text='both arms leave home: left to the cabinet, right to the waiting pose above the grasp'),
          dict(t=info['t_press'] + 0.15, kind='check_press'),
          dict(t=info['t_close'], kind='suction_close', text='vacuum on (valve + 0.15 s build-up)'),
          dict(t=info['t_pull'], kind='check_vacuum', text='vacuum gate passed: pull'),
          dict(t=info['t_pull_end'] + 0.1, kind='check_pull'),
          dict(t=info['t_desc0'], kind='label', text='right gripper descends to the grasp pose (open fingers straddle the carton)'),
          dict(t=info['t_clamp0'] - 0.02, kind='check_approach'),
          dict(t=info['t_clamp0'], kind='label', text='clamp (24.3 N per finger)'),
          dict(t=info['t_vent'] - 0.02, kind='check_clamp'),
          dict(t=info['t_vent'], kind='suction_open', text='vent: suction off after the clamp is confirmed'),
          dict(t=info['t_ret0'] - 0.02, kind='check_release'),
          dict(t=info['t_ret0'], kind='label', text='left retracts 30 mm, moves aside, goes home; right extracts 152 mm'),
          dict(t=info['t_extract_end'] + 0.05, kind='check_extract'),
          dict(t=info['t_lift_end'] + 0.3, kind='check_lift'),
          dict(t=info['t_left_home'] + 0.2, kind='check_left_home')]
    ev.sort(key=lambda e: e['t'])
    return ev


def timeline_table(tl, info):
    rows = []
    for arm in ('left', 'right'):
        for s in tl.segs[arm]:
            rows.append(dict(arm=arm, name=s.name, start=round(s.start, 2), end=round(s.end, 2), duration=round(s.dur, 2), tool_speed_mm_s=round(1000 * s.kw.get('speed', 0.0), 1) if s.kw.get('kind') == 'cart' else None))
    for (t0, qa, qb, push) in tl.fingers:
        rows.append(dict(arm='gripper', name=('clamp (push 10 mm/s)' if push else 'pre-open fingers to the straddle gap'), start=round(t0, 2), end=None, duration=None))
    rows.append(dict(arm='suction', name='vacuum on', start=round(info['t_close'], 2), end=round(info['t_vent'], 2), duration=round(info['t_vent'] - info['t_close'], 2)))
    rows.append(dict(arm='lift', name='lift 50 mm', start=round(info['t_lift0'], 2), end=round(info['t_lift_end'], 2), duration=round(info['t_lift_end'] - info['t_lift0'], 2)))
    return rows


def to_plan(cx, name, prm, tl, info, viol, slack):
    base = {k: v for k, v in cx.plan.items() if k not in ('arms', 'recheck', 'sequence', 'arm_order')}
    plan = dict(base)
    plan['sequence'] = 'parallel'
    plan['variant'] = name
    plan['params'] = {k: v for k, v in prm.items()}
    plan['params']['clamp_force_s'] = info['params']['clamp_force_s']
    plan['arms'] = {a: [s.to_dict() for s in tl.segs[a]] for a in ('left', 'right')}
    plan['fingers'] = [list(map(float, f[:3])) + [bool(f[3])] for f in tl.fingers]
    plan['q_f0'] = tl.q_f0
    plan['lift_events'] = [dict(t0=float(a), T=float(b), lift_from=float(c), lift_to=float(d)) for (a, b, c, d) in tl.lift]
    plan['events'] = events_for(info, prm)
    plan['times'] = {k: float(v) for k, v in info.items() if k.startswith('t_') or k == 'up_mm'}
    plan['t_end'] = float(max(info['t_left_home'], info['t_lift_end']) + 0.6)
    plan['q_straddle_finger'] = L.finger_q_for_gap(L.pk.open_gap(L.T_CARTON + 2 * prm.get('straddle_m', L.STRADDLE_M)))
    plan['timeline_table'] = timeline_table(tl, info)
    plan['spine_c'] = [float(cx.chk.c_rest[0]), float(cx.chk.c_rest[1] - L.CARTON_L / 2), 0.0]
    plan['recheck'] = dict(n_violations=len(viol), violations=viol[:12], dt_s=0.01, margins_m=cx.chk.margin,
                           min_slack_mm_by_rule={k: dict(slack_mm=round(v[0], 1), t=round(v[1], 2), left=v[2], right=v[3]) for k, v in sorted(slack.items())})
    plan['concept'] = dict(note='A1 pre-seat above (parallel arms); joint paths of topdown_T2_v7_single130.json re-timed; left retract = 30 mm + 120 mm aside (cabinet -X) + joint transit home valid for every right-extract state',
                           cycle_s=dict(carton_lifted_50mm=float(info['t_lift_end']), left_arm_home=float(info['t_left_home'])))
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default='cons,mid,fast', help="comma list; 'fast@v_pull=0.065;v_ext=0.07' = variant with overrides (';' separates overrides)")
    ap.add_argument('--cache', default=str(RES / '.parallel_cache.pkl'))
    ap.add_argument('--tag', default='')
    ap.add_argument('--desc-off-min', type=float, default=-0.4)
    a = ap.parse_args()
    os.nice(19)
    global DESC_OFF_MIN
    DESC_OFF_MIN = a.desc_off_min
    cx = Ctxs(a.cache)
    out = json.load(open(OUTJ)) if OUTJ.exists() else dict(variants={})
    out.update(cmd=' '.join(sys.argv), pose=cx.pose, cfg=cx.cfg)
    out.setdefault('variants', {})
    # static arm-arm numbers behind the choice of the waiting height
    up_scan = {}
    qpre70 = cx.B['R0']['q'][-1]
    qfin = cx.B['R1']['q'][-1]
    for u in (0, 5, 10, 15, 20, 25, 30):
        q = cx.B['UP'][u]['qs'][-1] if u else qpre70
        per = {}
        for nm in ('L1', 'L3'):
            m = 9e9
            for ql in cx.B[nm]['q']:
                c = cx.chk.clear(ql, q, L.finger_q_for_gap(0.023), cx.chk.c_rest, cx.lift0, {})
                m = min(m, c['X.arm_arm'] * 1000)
            per[nm] = round(m, 1)
        up_scan[u] = per
    out['waiting_height_static_arm_arm_mm'] = up_scan
    print('waiting height scan (static right arm at pre70 + up mm vs left L1 / L3 samples; rule 15 mm):', up_scan, flush=True)
    for vname in a.variants.split(','):
        # 'fast@v_pull=0.065,v_ext=0.065' = variant 'fast' with overrides; the plan is named after the full string (',' -> '_', '=' dropped)
        base_name_, _, ov = vname.partition('@')
        spec = dict(VARIANTS[base_name_])
        for kv in [x for x in ov.split(';') if x]:
            k_, v_ = kv.split('=')
            spec[k_] = v_ if k_ == 'ret_mode' else float(v_)
        name = base_name_ + ('_' + ov.replace('=', '').replace(';', '_') if ov else '')
        spec['up_mm'] = 25.0
        prm, tl, info, viol, slack = schedule(cx, name, spec)
        plan = to_plan(cx, name, prm, tl, info, viol, slack)
        fn = f'topdown_T2_v7_single130_parallel_{name}{a.tag}.json'
        (L.PLANS / fn).write_text(json.dumps(plan))
        out['variants'][name] = dict(file=fn, params=prm, times=plan['times'], n_violations=len(viol), violations=viol[:12], timeline=plan['timeline_table'],
                                     min_slack=plan['recheck']['min_slack_mm_by_rule'])
        print('wrote', fn, 'cycle', round(info['t_cycle'], 2), 'left home', round(info['t_left_home'], 2), 'viol', len(viol), flush=True)
        OUTJ.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
