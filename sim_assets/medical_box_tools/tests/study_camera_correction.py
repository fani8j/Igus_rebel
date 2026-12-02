#!/usr/bin/env python3
"""Camera-corrected parallel T2 pick: estimator accuracy, correction, dense kinematic check (no Isaac).  NEW file.
Flow per case:  inject the open-loop error (cabinet displaced relative to the robot) -> estimate it (rendered Gemini 305 capture = tools/spine_estimator.py on tests/study_camera_capture.py npz, or the Gaussian noise model
with sigma from the rendered errors, or oracle) -> tools/camera_correction.py (local IK shift of every waypoint after the capture, fail closed) -> timeline with the capture stop -> dense two-arm check in the TRUE world.
  nice -n 19 python3 tests/study_camera_correction.py --capture-dir <dir> --cases-file <file> --out sim_camera_correction_kin.json
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
sys.path.insert(0, str(HERE))
import parallel_t2_lib as L  # noqa: E402
import export_plan_topdown_t2_parallel as ex  # noqa: E402
import spine_estimator as se  # noqa: E402
import camera_correction as cc  # noqa: E402
import study_pose_error as spe  # noqa: E402

RES = HERE / 'results'
W_PLAN = 'topdown_T2_v7_single130_parallel_tol_straddle_m0.014.json'
CAPTURE_S = 0.6            # ASSUMPTION: 0.3 s settle after the L0 stop + 0.1 s exposure / transfer + 0.2 s estimate + correction (measured: see compute_s)


def truth_of(W0, inj, spine_c):
    """true displacement of the cabinet spine point in the nominal cabinet frame (lateral, depth, height, yaw) for an injected error (lat mm, depth mm, yaw deg, height mm, about)"""
    lat, dep, yaw, dz = inj[:4]
    about = inj[4] if len(inj) > 4 else 'o'
    R, t = spe.perturbed(W0, lat, dep, yaw, spine_c if about == 's' else None)
    Tn = np.eye(4)
    Tn[:3, :3], Tn[:3, 3] = W0.R, W0.t
    Tt = np.eye(4)
    Tt[:3, :3], Tt[:3, 3] = R, t
    Tr = np.linalg.inv(Tn) @ Tt
    sp = np.append(np.array(spine_c), 1.0)
    p = Tr @ sp
    return dict(lateral=float(p[0] - sp[0]), depth=float(p[1] - sp[1]), height=float(p[2] - sp[2] - dz / 1000.0), yaw=float(math.atan2(Tr[1, 0], Tr[0, 0])))


def wrap(x, pitch=0.017):
    return (x + pitch / 2) % pitch - pitch / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture-dir', default='')
    ap.add_argument('--cases-file', required=True, help='json list of dict(inject=[lat,dep,yaw,dz(,s)], cal=[dlat_mm,dyaw_deg], pad_mm, est=render|noise|oracle|none, capture=index)')
    ap.add_argument('--out', default='sim_camera_correction_kin.json')
    ap.add_argument('--sigma-scale', type=float, default=1.0)
    ap.add_argument('--dt', type=float, default=0.02)
    ap.add_argument('--write-plans', default='', help='comma list of case labels: write the corrected plan json (data/plans/..._tol_cam_<label>.json)')
    ap.add_argument('--plan', default=W_PLAN, help='base plan json in data/plans/ whose params (incl. desc_off / ext_delay) are used (default: the tolerant plan W)')
    ap.add_argument('--plan-prefix', default='tol_cam_', help="written corrected plans: parallel_<prefix><label>.json (safe-profile study: 'safe_cam_S_')")
    a = ap.parse_args()
    os.nice(19)
    cx = ex.Ctxs(str(RES / '.parallel_cache.pkl'))
    plan = json.load(open(L.PLANS / a.plan))
    prm = dict(plan['params'])
    prm.pop('name', None)
    prm['capture_s'] = CAPTURE_S
    spine_c = plan['spine_c']
    W = cx.ctx.W
    R0, t0 = W.R.copy(), W.t.copy()
    nominal = type('N', (), dict(R=R0, t=t0))
    ev = cx.ctx.ev(cx.pose['lift'], cx.pose['sl'], cx.pose['sr'], None)
    qcap = cx.B['L0']['q'][-1]
    Tcc = se.camera_pose_nominal(cx.R, W, cx.pose, qcap, ev.Tb['left'])
    c_t = np.array(W.target['c'])
    cases = json.load(open(a.cases_file))
    caps = sorted(glob.glob(str(Path(a.capture_dir) / 'case_*.npz'))) if a.capture_dir else []
    rng = np.random.default_rng(7)
    # ---- estimator bias on the nominal capture (reference scene) and accuracy table
    bias = dict(lateral=0.0, depth=0.0, height=0.0, yaw=0.0)
    est_rows = []
    if caps:
        d0 = np.load(caps[0])
        e0 = se.estimate(d0['depth'], d0['rgb'], Tcc, c_t, 0.22, None)
        bias = {k: e0[k] for k in bias}
    cache_est = {}
    plan_base = (cx.plan, cx.B)
    out = []
    for ci, cs in enumerate(cases):
        inj = cs['inject']
        tr = truth_of(nominal, inj, spine_c)
        tr_w = dict(tr, lateral=wrap(tr['lateral']))
        kalias = int(round((tr['lateral'] - tr_w['lateral']) / 0.017))
        src = cs.get('est', 'render')
        if kalias:                                           # the estimate aliases by k pitches: the arm aims at (and picks) the carton k positions away -> that carton is the target of the check
            inj = [inj[0] - kalias * 17.0 * (1.0 if (len(inj) < 5 or inj[4] != 's') else 1.0)] + list(inj[1:])
        t_e = time.time()
        if src == 'render':
            d = np.load(caps[cs['capture']])
            e = se.estimate(d['depth'], d['rgb'], Tcc, c_t, 0.22, rng, a.sigma_scale)
            est = {k: e[k] - bias[k] for k in ('lateral', 'depth', 'height', 'yaw')}
            est['yaw'] = e['yaw']
        elif src == 'noise':
            sg = json.load(open(RES / 'sim_camera_estimator.json'))['sigma']
            est = dict(lateral=tr_w['lateral'] + rng.normal(0, sg['lateral'] * a.sigma_scale), depth=tr['depth'] + rng.normal(0, sg['depth'] * a.sigma_scale),
                       height=tr['height'] + rng.normal(0, sg['height'] * a.sigma_scale), yaw=tr['yaw'] + rng.normal(0, sg['yaw'] * a.sigma_scale))
        elif src == 'oracle':
            est = dict(tr_w)
        else:
            est = dict(lateral=0.0, depth=0.0, height=0.0, yaw=0.0)
        t_est = time.time() - t_e
        cal = (cs.get('cal', [0, 0])[0] / 1000.0, math.radians(cs.get('cal', [0, 0])[1]))
        pad = cs.get('pad_mm', 0.0) / 1000.0
        row = dict(label=cs.get('label', f'c{ci}'), inject=inj, cal=cs.get('cal', [0, 0]), pad_mm=cs.get('pad_mm', 0.0), est_src=src, truth_mm=dict(lat=tr['lateral'] * 1000, lat_wrapped=tr_w['lateral'] * 1000, depth=tr['depth'] * 1000, height=tr['height'] * 1000, yaw_deg=math.degrees(tr['yaw'])),
                   est_mm=dict(lat=est['lateral'] * 1000, depth=est['depth'] * 1000, height=est['height'] * 1000, yaw_deg=math.degrees(est['yaw'])), alias_pitches=kalias, est_compute_s=t_est)
        if src == 'none':
            Bc, info = dict(cx.B), dict(compute_s=0.0)
            Bc['ASIDE'] = cx.B['ASIDE']
        else:
            Bc, info = cc.correct(cx.ctx, cx.K, cx.B, cx.pose, est, spine_c, cal, pad)
        row['correction_compute_s'] = info.get('compute_s')
        if Bc is None:
            row.update(status='FAIL_CLOSED', reason=info['reason'])
            out.append(row)
            print(json.dumps(row, default=float), flush=True)
            continue
        use_prm = dict(prm) if src != 'none' else dict(prm, capture_s=0.0)
        tl, tinfo = L.build(use_prm, (cx.plan, Bc))
        tl.lift[0] = (tl.lift[0][0], tl.lift[0][1], cx.lift0, cx.lift0 + 0.05)
        # true world: cabinet displaced by the injected error
        lat, dep, yaw, dz = inj[:4]
        about = inj[4] if len(inj) > 4 else 'o'
        Rt, tt = spe.perturbed(nominal, lat, dep, yaw, spine_c if about == 's' else None)
        tt = tt - np.array([0.0, 0.0, dz / 1000.0])         # height error: the whole robot is higher by dz == cabinet lower relative to it
        W.R, W.t = Rt, tt
        lift0 = cx.lift0
        tl.lift[0] = (tl.lift[0][0], tl.lift[0][1], lift0, lift0 + 0.05)
        cx.chk.margin = {}
        cf = L.carton_fn_factory(tl, tinfo, cx.chk.c_rest, lift0)
        ff = L.flags_fn_factory(tl, tinfo)
        viol, slack = L.check_timeline(tl, cx.chk, lift0, cf, ff, dt=a.dt)
        W.R, W.t = R0, t0
        lim_all = cx.chk.limits(dict(left_holds=True, right_free=True, right_held=True, phase='A', left_tool_carton=True))
        raw = {k: round(v[0] + lim_all[k] * 1000, 1) for k, v in slack.items()}
        fv = viol[0] if viol else None
        # residual lateral / yaw error of the grasp pose relative to the true carton (what the clamp has to absorb)
        Tg = None
        res_lat = None
        try:
            Tfin_cmd = np.eye(4)
            G = cc.world_G(nominal, est, spine_c) if src != 'none' else np.eye(4)
            E = cc.right_E(nominal, ev, cal)
            p_act = (E @ G @ cx.ctx.W.T_world(cx.K['Rc'], cx.K['fin']))[:3, 3]
            Tt_ = np.eye(4)
            Tt_[:3, :3], Tt_[:3, 3] = Rt, tt
            p_true_cab = np.linalg.inv(Tt_) @ np.append(p_act, 1.0)
            res_lat = float((p_true_cab[0] - cx.K['fin'][0]) * 1000)
            res_dep = float((p_true_cab[1] - cx.K['fin'][1]) * 1000)
        except Exception as ex_:  # noqa: BLE001
            res_dep = None
        row.update(status=('PASS' if not viol else 'FAIL'), first_violation=fv, violated=sorted({v[1] for v in viol}), min_clearance_mm={k: raw.get(k) for k in ('X.arm_arm', 'X.tool_tool', 'R.tool_carton', 'L.tool_neighbours', 'R.tool_neighbours', 'L.tool_cabinet', 'R.tool_cabinet')},
                   residual_grasp_lat_mm=res_lat, residual_grasp_depth_mm=res_dep, cycle_s=tinfo['t_lift_end'], left_home_s=tinfo['t_left_home'], capture_stop_s=CAPTURE_S, n_ik=info.get('n_ik'))
        out.append(row)
        print(json.dumps(row, default=float), flush=True)
        if a.write_plans and row['label'] in a.write_plans.split(','):
            pl = ex.to_plan(cx, a.plan_prefix + row['label'], dict(prm), tl, tinfo, viol, slack)
            pl['camera'] = dict(est=est, truth=tr, capture_s=CAPTURE_S, correction_compute_s=info.get('compute_s'), cal_right=list(cal), pad_shift_m=pad)
            fn = f"topdown_T2_v7_single130_parallel_{a.plan_prefix}{row['label']}.json"
            (L.PLANS / fn).write_text(json.dumps(pl))
            row['plan_file'] = fn
    json.dump(dict(bias=bias, rows=out), open(RES / a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
