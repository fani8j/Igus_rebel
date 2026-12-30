"""P4 helper (no Isaac): turn the vision estimates of P2 / P3 into re-targeted plans for the closed loop, check them kinematically in the TRUE world, write plan json files.  NEW file.
  python3 tests/vision_sim_closedloop.py plans --p3 tests/results/vision_sim/p3.json --case p3_e1 --cal 0 --inject 12,8,1.0
Writes data/plans/topdown_T2_v7_single130_parallel_vis_<label>.json for label b (head-only estimate) and c (head + wrist: the wrist estimate when it passes the consistency gate with the head, else FAIL CLOSED:
no plan) and tests/results/vision_sim_closedloop_plans.json (estimates, true error, kinematic check).  The re-targeting is tools/camera_correction.py (rigid transform of every target-relative waypoint after the
capture stop, local IK in 5 mm steps, fail closed on a gate / IK failure); the free transits (L0, R0, L6) are not changed by it.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
sys.path.insert(0, str(HERE))
import parallel_t2_lib as L  # noqa: E402
import export_plan_topdown_t2_parallel as ex  # noqa: E402
import camera_correction as cc  # noqa: E402
import study_pose_error as spe  # noqa: E402
import vision_sim_convert as vc  # noqa: E402
import charuco_calib_sim as cs  # noqa: E402

RES = HERE / 'results'
# estimate plausibility gate of tools/camera_correction.py: the earlier RGB-gap estimator aliased by one carton pitch (17 mm) beyond +-8.5 mm lateral; the vision chain here returns an ABSOLUTE spine position (the detector picks the carton by
# product / image position), so the lateral gate is widened to 20 mm.  Collision / clearance rules (own checker, MoveIt) are NOT touched; the IK / joint-margin / branch-flip fail-closed checks of correct() stay.
cc.GATE = dict(lat=0.020, depth=0.020, height=0.010, yaw=math.radians(3.0))
BASE_PLAN = 'topdown_T2_v7_single130_parallel_safe_S60_v_ext0.04.json'
CAPTURE_S = 0.6


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def est_from_error(T_gt, err, T_robot_cabnom, spine_nom_cab):
    """estimate (robot-frame spine pose = GT pose composed with the error expressed in the GT spine frame) -> displacement of the cabinet spine in the nominal cabinet frame (lateral, depth, height [m], yaw [rad])"""
    Te = np.eye(4)
    Te[:3, :3] = Rz(math.radians(err['yaw']))
    Te[:3, 3] = np.array([err['lat'], err['depth'], err['vert']]) / 1000.0
    T_est = T_gt @ Te
    Tcn = np.linalg.inv(T_robot_cabnom) @ T_est          # estimated spine pose in the nominal cabinet frame
    d = Tcn[:3, 3] - spine_nom_cab
    return dict(lateral=float(d[0]), depth=float(d[1]), height=float(d[2]), yaw=float(math.atan2(Tcn[1, 0], Tcn[0, 0])))


def make_plan(cx, prm, est, spine_c, label, inject, dt=0.02, cal=(0.0, 0.0)):
    Bc, info = cc.correct(cx.ctx, cx.K, cx.B, cx.pose, est, spine_c, cal, 0.0)
    if Bc is None:
        return None, dict(status='FAIL_CLOSED', reason=info['reason'])
    tl, tinfo = L.build(dict(prm, capture_s=CAPTURE_S), (cx.plan, Bc))
    W = cx.ctx.W
    R0, t0 = W.R.copy(), W.t.copy()
    nominal = type('N', (), dict(R=R0, t=t0))
    lat, dep, yaw, dz = inject
    Rt, tt = spe.perturbed(nominal, lat, dep, yaw, spine_c)
    W.R, W.t = Rt, tt - np.array([0.0, 0.0, dz / 1000.0])
    lift0 = cx.lift0
    tl.lift[0] = (tl.lift[0][0], tl.lift[0][1], lift0, lift0 + 0.05)
    cx.chk.margin = {}
    cf = L.carton_fn_factory(tl, tinfo, cx.chk.c_rest, lift0)
    ff = L.flags_fn_factory(tl, tinfo)
    viol, slack = L.check_timeline(tl, cx.chk, lift0, cf, ff, dt=dt)
    W.R, W.t = R0, t0
    lim_all = cx.chk.limits(dict(left_holds=True, right_free=True, right_held=True, phase='A', left_tool_carton=True))
    raw = {k: round(v[0] + lim_all[k] * 1000, 1) for k, v in slack.items()}
    pl = ex.to_plan(cx, f'vis_{label}', dict(prm), tl, tinfo, viol, slack)
    pl['camera'] = dict(est=est, capture_s=CAPTURE_S, correction_compute_s=info.get('compute_s'))
    fn = f'topdown_T2_v7_single130_parallel_vis_{label}.json'
    (L.PLANS / fn).write_text(json.dumps(pl))
    return fn, dict(status='PASS' if not viol else 'FAIL', first_violation=viol[0] if viol else None, min_clearance_mm={k: raw.get(k) for k in ('X.arm_arm', 'X.tool_tool', 'R.tool_carton', 'L.tool_neighbours', 'R.tool_neighbours', 'L.tool_cabinet', 'R.tool_cabinet')},
                    cycle_s=tinfo['t_lift_end'], n_ik=info.get('n_ik'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what')
    ap.add_argument('--p3', default=str(RES / 'vision_sim' / 'p3.json'))
    ap.add_argument('--case', default='p3_e1')
    ap.add_argument('--cal', type=int, default=0)
    ap.add_argument('--inject', default='12,8,1.0')
    ap.add_argument('--data-dir', default='/home/farhan/.cache_medicine_scratch/vision_sim/p3')
    ap.add_argument('--out', default=str(RES / 'vision_sim_closedloop_plans.json'))
    ap.add_argument('--prefix', default='')
    ap.add_argument('--height-deadband-mm', type=float, default=3.0, help='the AMR parking error has no vertical part and the vision height estimate is as noisy as this: |height| below it is not applied (set 0 to apply every estimate)')
    a = ap.parse_args()
    os.nice(19)
    inj = [float(x) for x in a.inject.split(',')]
    inj = (inj + [0.0])[:4] if len(inj) < 4 else inj
    cx = ex.Ctxs(str(RES / '.parallel_cache.pkl'))
    plan = json.load(open(L.PLANS / BASE_PLAN))
    prm = dict(plan['params'])
    prm.pop('name', None)
    spine_c = plan['spine_c']
    W = cx.ctx.W
    T_rcn = np.eye(4)
    T_rcn[:3, :3], T_rcn[:3, 3] = W.R.copy(), W.t.copy()
    c_t = np.array(W.target['c'])
    spine_nom_cab = np.array([c_t[0], spine_c[1], c_t[2]])
    rows = json.load(open(a.p3))['rows']
    row = [r for r in rows if r['tag'] == a.case][0]
    run = [x for x in row['runs'] if x['variant'] == f'cal{a.cal}'][0]
    d = np.load(Path(a.data_dir) / f'{a.case}.npz')
    gt = vc.gt_spine(a.case, {k: d[k] for k in d.files})
    # truth (what the vision should find): displacement of the spine in the nominal cabinet frame
    Tcn_gt = np.linalg.inv(T_rcn) @ gt['T']
    truth = dict(lateral=float(Tcn_gt[0, 3] - spine_nom_cab[0]), depth=float(Tcn_gt[1, 3] - spine_nom_cab[1]), height=float(Tcn_gt[2, 3] - spine_nom_cab[2]), yaw=float(math.atan2(Tcn_gt[1, 0], Tcn_gt[0, 0])))
    est_h = est_from_error(gt['T'], run['head']['err'], T_rcn, spine_nom_cab)
    est_w = est_from_error(gt['T'], run['wrist']['err'], T_rcn, spine_nom_cab)
    est_f = est_from_error(gt['T'], {k: run['fused'][k] for k in ('lat', 'depth', 'vert', 'yaw')}, T_rcn, spine_nom_cab)
    out = dict(case=a.case, cal=a.cal, inject=inj, truth_mm_deg=dict(lat=truth['lateral'] * 1e3, depth=truth['depth'] * 1e3, height=truth['height'] * 1e3, yaw=math.degrees(truth['yaw'])), plans={})
    for label, est, gate in (('b', est_h, run['head']['ok']), ('c', est_f, run['wrist']['ok'] and run.get('consistent_with_head', False))):
        e = dict(est, lateral_err_mm=(est['lateral'] - truth['lateral']) * 1e3, depth_err_mm=(est['depth'] - truth['depth']) * 1e3, height_err_mm=(est['height'] - truth['height']) * 1e3, yaw_err_deg=math.degrees(est['yaw'] - truth['yaw']))
        if not gate:
            out['plans'][label] = dict(est=e, status='REJECTED_BY_GATE')
            continue
        est = dict(est, height=0.0 if abs(est['height']) * 1e3 < a.height_deadband_mm else est['height'])
        fn, info = make_plan(cx, prm, est, spine_c, a.prefix + label, inj)
        out['plans'][label] = dict(est=e, plan=fn, **info)
        print(label, json.dumps(out['plans'][label], default=float), flush=True)
    json.dump(out, open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
