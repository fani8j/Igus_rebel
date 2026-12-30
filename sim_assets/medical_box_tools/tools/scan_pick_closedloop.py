#!/usr/bin/env python3
"""Closed loop of the scan-then-pick workflow, plan stage (simulation only; CPU).  NEW script.
For every calibration seed: scan estimate -> refinement stop at the estimate -> refined estimate (tools/scan_pick_vision.py) -> tools/camera_correction.py re-targets every contact segment after the refinement stop
(fail closed on gate / IK / branch flip) -> the pick is re-timed with the S60 profile (parallel_t2_lib.build, transits = the cuRobo transits of the D plan, L0 = cuRobo scan -> stage + a straight joint move to the
stage moved by the scan estimate) -> scan prefix + pick assembled (tools/scan_pick_plan.assemble) and checked with the own dense checker (15 mm rules) in the TRUE world (cabinet displaced by the parking error).
  nice -n 19 python3 tools/scan_pick_closedloop.py --refined tests/results/scan_pick/vision_refined.json --design ... --transits ... --out tests/results/scan_pick/closedloop_plans.json
"""
import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan_pick_lib as sl  # noqa: E402
import scan_pick_plan as sp  # noqa: E402
import scan_pick_vision as svis  # noqa: E402
import camera_correction as cc  # noqa: E402
import parallel_t2_lib as L  # noqa: E402
import export_plan_topdown_t2_parallel as ex  # noqa: E402
import planner_compare_lib as lib  # noqa: E402
import study_pose_error as spe  # noqa: E402

INJECT = (-6.0, 4.0, -1.0, 0.0)                 # lateral mm, depth mm, yaw deg about the spine, height mm (tests/results/vision_sim_chain.md P4)


class TrueWorld:
    def __init__(self, cx, spine_c):
        self.cx, self.spine_c = cx, spine_c

    def __enter__(self):
        W = self.cx.ctx.W
        self.R0, self.t0 = W.R.copy(), W.t.copy()
        nominal = type('N', (), dict(R=self.R0, t=self.t0))
        lat, dep, yaw, dz = INJECT
        Rt, tt = spe.perturbed(nominal, lat, dep, yaw, self.spine_c)
        W.R, W.t = Rt, tt - np.array([0.0, 0.0, dz / 1000.0])
        self.margin0 = self.cx.chk.margin
        self.cx.chk.margin = {}

    def __exit__(self, *a):
        W = self.cx.ctx.W
        W.R, W.t = self.R0, self.t0
        self.cx.chk.margin = self.margin0


def true_cabinet(plan_nom_R, plan_nom_t, spine_c):
    nominal = type('N', (), dict(R=np.array(plan_nom_R), t=np.array(plan_nom_t)))
    lat, dep, yaw, dz = INJECT
    Rt, tt = spe.perturbed(nominal, lat, dep, yaw, spine_c)
    return Rt, tt


def build_pick(cx, row, D, tr, des, world=None):
    """corrected, S60-re-timed pick plan dict (L0 = scan -> stage moved by the scan estimate) + B info; None, reason on fail closed"""
    prm = dict(D['params'])
    prm.pop('name', None)
    q_ref = np.array(row['q_stage_refine'])
    s_last = np.array(des['poses'][-1]['q'])
    hop = tr['Lstage']
    path = np.vstack([np.asarray(hop['positions']), q_ref[None]])
    L0q = lib.transit_samples(path, q_ref)
    B0 = cx.base[1] if not hasattr(cx, 'base_orig') else cx.base_orig[1]
    Bm = dict(B0)
    segs = {a: {s['name'].split()[0]: s for s in D['arms'][a]} for a in ('left', 'right')}
    Bm['L0'] = dict(B0['L0'], q0=s_last, q=L0q)
    # the right arm waits at S moved by the SCAN estimate (the same rigid transform as the stage), reached by a short IK path appended to the cuRobo R0 path
    G_scan = cc.world_G(cx.ctx.W, row['est_scan'], D['spine_c'])
    ev = cx.ctx.ev(cx.pose['lift'], cx.pose['sl'], cx.pose['sr'], None)
    T_S0 = cc.waiting_pose(cx.ctx, cx.K, B0)
    R0q = np.asarray(segs['right']['R0']['q'])
    qS, ok_s, why_s, _ = ev.ik_path('right', T_S0, G_scan @ T_S0, R0q[-1])
    if not ok_s:
        return None, 'FAIL_CLOSED: waiting pose at the scan estimate: ' + why_s, None
    Bm['R0'] = dict(B0['R0'], q=np.vstack([R0q, np.array(qS)]))
    Bm['UP'] = {25: dict(qs=np.zeros((0, 6)))}
    Bm['ASIDE'] = {'aside-': dict(q4a=B0['ASIDE']['aside-']['q4a'], q4c=B0['ASIDE']['aside-']['q4c'], q6=np.asarray(segs['left']['L6']['q']))}
    est = row['est_refined']
    W = cx.ctx.W
    T_stage = cc.world_G(W, row['est_scan'], cx.plan['spine_c'] if 'spine_c' in cx.plan else D['spine_c']) @ cc.stage_pose(cx.ctx)
    Bc, info = cc.correct(cx.ctx, cx.K, Bm, cx.pose, est, D['spine_c'], (0.0, 0.0), 0.0, T_stage=T_stage, T_S=G_scan @ T_S0)
    if Bc is None:
        return None, 'FAIL_CLOSED: correction: ' + info['reason'], None
    # the corrected paths are IK re-solves (not the MoveIt joint paths of the D plan): the two free schedule parameters (right descent start, extract start) are searched again with the dense checker (as the S60 exporter)
    import contextlib
    cx.base, cx.B = (cx.plan, Bc), Bc
    ex.DESC_OFF_MIN = 0.0
    spec = dict(ex.VARIANTS['safe_S60'])
    spec['v_ext'] = 0.04
    spec['up_mm'] = 25.0
    try:
        with (world or contextlib.nullcontext()):
            prm2, tl, tinfo, viol, slack = ex.schedule(cx, 'cl', spec, log=lambda *a: None)
    except AssertionError as e:
        return None, 'FAIL: schedule: ' + str(e), None
    pl = ex.to_plan(cx, 'cl', prm2, tl, tinfo, viol, slack)
    return pl, '', dict(n_ik=info.get('n_ik'), shift_mm=info.get('shift_mm'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refined', required=True)
    ap.add_argument('--design', required=True)
    ap.add_argument('--transits', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', default='0,1,2,3,4,5,6,7,8,9')
    ap.add_argument('--tag', default='cl')
    ap.add_argument('--write-plans', default='', help='comma list of seeds whose plan json is written (data/plans/..._scan_T2_cl_s<seed>.json and the _true variant for the MoveIt check)')
    a = ap.parse_args()
    import os
    os.nice(19)
    cc.GATE = dict(lat=0.020, depth=0.020, height=0.010, yaw=math.radians(3.0))
    des = json.load(open(a.design))
    tr = {h['name']: h for h in json.load(open(a.transits))['hops']}
    D = json.load(open(sl.PLAN_D))
    cx = lib.ex.Ctxs(str(lib.RES / '.parallel_cache.pkl'))
    rows = {r['seed']: r for r in json.load(open(a.refined))}
    world = TrueWorld(cx, D['spine_c'])
    out = []
    wr = {int(x) for x in a.write_plans.split(',') if x}
    for s in [int(x) for x in a.seeds.split(',')]:
        r = rows[s]
        res = dict(seed=s, vision_status=r['status'], truth_mm_deg=r.get('truth_mm_deg'), est_scan_err=r.get('est_scan_err_mm_deg'), est_refined_err=r.get('est_refined_err_mm_deg'))
        if r['status'] != 'PLAN':
            res['plan_status'] = r['status']
            out.append(res)
            continue
        pick, why, info = build_pick(cx, r, D, tr, des, world)
        if pick is None:
            res['plan_status'] = why
            out.append(res)
            print(s, why, flush=True)
            continue
        tr2 = dict(tr)
        tr2['Lstage'] = dict(tr['Lstage'], positions=np.vstack([np.asarray(tr['Lstage']['positions']), np.asarray(r['q_stage_refine'])[None]]).tolist(), goal=r['q_stage_refine'])
        try:
            plan, chk = sp.assemble(cx, des, tr2, pick, f'scan_T2_{a.tag}_s{s}', world=world, write=False)
        except AssertionError as e:
            res['plan_status'] = 'FAIL: ' + str(e)
            out.append(res)
            print(s, res['plan_status'], flush=True)
            continue
        res.update(plan_status='PASS' if chk['n_violations'] == 0 else 'FAIL_OWN_CHECKER', n_violations=chk['n_violations'], by_rule=chk['by_rule'], min_slack=chk['min_slack'], t_scan_end=chk['t_scan_end'], t_lift_end=chk['t_lift_end'], correction=info,
                   scan_log=chk['scan_log'])
        plan['camera'] = dict(est_scan=r['est_scan'], est_refined=r['est_refined'], inject=INJECT, seed=s)
        if s in wr:
            fn = f'topdown_T2_v7_single130_parallel_scan_T2_{a.tag}_s{s}.json'
            (sl.PLANS / fn).write_text(json.dumps(plan))
            Rt, tt = true_cabinet(D['cabinet_to_world']['R'], D['cabinet_to_world']['t'], D['spine_c'])
            pt = dict(plan, cabinet_to_world=dict(R=Rt.tolist(), t=tt.tolist()))
            (sl.PLANS / fn.replace('.json', '_true.json')).write_text(json.dumps(pt))
            res['plan_file'] = fn
        out.append(res)
        print(s, res['plan_status'], res['n_violations'], flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    print('PASS', sum(r['plan_status'] == 'PASS' for r in out), 'FAIL', sum(r['plan_status'].startswith('FAIL') and 'CLOSED' not in r['plan_status'] for r in out), 'FAIL_CLOSED', sum('CLOSED' in r['plan_status'] for r in out))


if __name__ == '__main__':
    main()
