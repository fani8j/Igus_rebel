#!/usr/bin/env python3
"""Vision stand-in chain of the scan-then-pick workflow (simulation only; CPU).  NEW script.  Library + commands:
  estimate_scan   scan renders (tests/vision_sim_isaac.py npz) -> stand-in detector -> tools/spine_pose_converter.py with the CALIBRATED wrist transform of calibration seed s -> estimate;
                  refinement stop (stage moved by the estimate) per seed; writes the Isaac request list of the refinement renders
  estimate_refine refinement renders -> refined estimate per seed
Chain per image = tests/vision_sim_convert.py wrist_case(): GT carton spine rectangle -> visible part in the rendered depth (tools/vision_standin.py, sigma 1 px) -> depth noise model of the 305 -> converter with
K / dist / hand-eye of calibration seed s (tests/results/vision_sim/calib.json) and the link6 pose of the recorded joint values + 0.5 mm / 0.05 deg pose noise.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'tests'))
import charuco_calib_sim as cs  # noqa: E402
import spine_pose_converter as spc  # noqa: E402
import vision_standin as vs  # noqa: E402
import vision_sim_convert as vc  # noqa: E402
import robot_kin as rk  # noqa: E402

RES = ROOT / 'tests' / 'results'
URDF = '/home/farhan/.cache_medicine_scratch/medicine_v7.urdf'
CAL = json.load(open(RES / 'vision_sim' / 'calib.json'))['wrist']['noisy_runs']
PLAN_D = ROOT / 'data' / 'plans' / 'topdown_T2_v7_single130_parallel_safe_S60_cumotion.json'
_R = {}


def robot():
    if 'R' not in _R:
        _R['R'] = rk.Robot(URDF)
    return _R['R']


def T6_at(q, lift, sl):
    R = robot()
    qd = dict(zip(R.arm_joints['left'], q))
    return R.subtree('arm_left_base_link', R.arm_base('left', lift, sl), qd)['arm_left_link6']


def load(npz):
    d = np.load(npz)
    return {k: d[k] for k in d.files}


def estimate(d, seed, sl, mode='visible', sigma_px=1.0, edge=False):
    """one image -> dict(ok, pose (robot frame spine pose or None), reasons, n_pix, visible_frac, err vs GT in the GT spine frame)"""
    camw = cs.WRIST_CAM
    gt = vc.gt_spine('p3_T2', d)
    T_rw_gt = d['T_robot_cam_wrist']
    cw = (np.linalg.inv(T_rw_gt) @ np.column_stack([gt['corners'], np.ones(4)]).T).T[:, :3]
    maps = cs.distort_maps(camw)
    depth_w = cs.distort_image(d['depth_wrist'], maps, nearest=True)
    rr = np.random.default_rng(2000 + seed)
    cal = CAL[seed]
    T6 = T6_at(d['q_meas'], float(d['lift']), sl)
    T_rw = cs.noisy_T(T6, rr, 0.5, 0.05) @ np.array(cal['X_est'])
    det = vs.spine_detection(d['depth_wrist'], cw, camw.K, camw.dist, mode=mode, sigma_px=sigma_px, rng=rr)
    if det is None:
        return dict(ok=False, pose=None, reasons=['no visible spine in the image'], n_pix=0, visible_frac=0.0, gt_T=gt['T'])
    dwn = cs.depth_noise(depth_w, rr, '305')
    cfg = spc.Config(**dict(vc.WRIST_CFG, edge_refine=edge))
    res = spc.convert(dwn, spc.Detection(det['point_uv'], det['corners_uv'], gt['box']), spc.CameraInfo(np.array(cal['K_est']), np.array(cal['dist_est']), camw.size), T_rw, cfg)
    pose = res['pose'] if res['ok'] else None
    return dict(ok=bool(res['ok']), pose=pose, reasons=res['quality']['reasons'], n_pix=det['n_pix'], visible_frac=det['visible_frac'], gt_T=gt['T'],
                err=vc.err_in_frame(pose, gt['T']) if pose is not None else None, pose_if_ignored=res.get('pose_if_ignored'))


class Frames:
    """nominal cabinet frame in the robot frame + nominal spine point"""

    def __init__(self):
        plan = json.load(open(PLAN_D))
        self.plan = plan
        self.Rcw, self.tcw = np.array(plan['cabinet_to_world']['R']), np.array(plan['cabinet_to_world']['t'])
        self.spine_c = plan['spine_c']
        cab = rk.Cabinet()
        c = np.array(cab.pick(plan['shelf'], plan['box'], plan['which'])['c'])
        self.spine_nom_cab = np.array([c[0], self.spine_c[1], c[2]])
        self.T_rcn = cs.T_of(self.Rcw, self.tcw)

    def displacement(self, T):
        """robot-frame spine pose -> displacement of the spine in the nominal cabinet frame (lateral, depth, height m; yaw rad)"""
        Tcn = np.linalg.inv(self.T_rcn) @ T
        d = Tcn[:3, 3] - self.spine_nom_cab
        return dict(lateral=float(d[0]), depth=float(d[1]), height=float(d[2]), yaw=float(math.atan2(Tcn[1, 0], Tcn[0, 0])))


def deadband(est, mm=3.0):
    return dict(est, height=0.0 if abs(est['height']) * 1e3 < mm else est['height'])


def mm_deg(e):
    return dict(lat=e['lateral'] * 1e3, depth=e['depth'] * 1e3, height=e['height'] * 1e3, yaw=math.degrees(e['yaw']))


def cmd_estimate_scan(a):
    import planner_compare_lib as lib
    import camera_correction as cc
    import math as _m
    cc.GATE = dict(lat=0.020, depth=0.020, height=0.010, yaw=_m.radians(3.0))
    F = Frames()
    plan = F.plan
    cx = lib.ex.Ctxs(str(lib.RES / '.parallel_cache.pkl'))
    L0 = next(s for s in plan['arms']['left'] if s['name'].startswith('L0 '))
    q_stage = np.array(L0['q'][-1])
    imgs = [load(Path(a.data_dir) / f'park_L2_s{i}.npz') for i in range(2)]
    sl_ = plan['slider_left']
    out, reqs = [], []
    for s in range(10):
        row = dict(seed=s, scan=[])
        best = None
        for i, d in enumerate(imgs):
            r = estimate(d, s, sl_)
            T_gt = r['gt_T']
            row['scan'].append(dict(pose_idx=i, ok=r['ok'], reasons=r['reasons'], n_pix=r['n_pix'], visible_frac=r['visible_frac'], err=r.get('err')))
            if r['ok'] and (best is None or r['n_pix'] > best[1]['n_pix']):
                best = (i, r)
        truth = F.displacement(T_gt)
        row['truth_mm_deg'] = mm_deg(truth)
        if best is None:
            row['status'] = 'FAIL_CLOSED: no scan image gives a converter-gate-passing estimate'
            out.append(row)
            continue
        est = F.displacement(best[1]['pose'])
        row['used_scan_pose'] = best[0]
        row['est_scan_mm_deg'] = mm_deg(est)
        row['est_scan_err_mm_deg'] = {k: mm_deg(est)[k] - mm_deg(truth)[k] for k in ('lat', 'depth', 'height', 'yaw')}
        estd = deadband(est)
        q1, why = cc.stage_for_estimate(cx.ctx, cx.pose, estd, F.spine_c, q_stage)
        if q1 is None:
            row['status'] = 'FAIL_CLOSED: refinement stop: ' + why
            out.append(row)
            continue
        row['status'] = 'REFINE'
        row['est_scan'] = estd
        row['q_stage_refine'] = q1.tolist()
        out.append(row)
        reqs.append(dict(tag=f'refine_s{s}', cams=['wrist'], board='none', q_left=q1.tolist(), lift=plan['lift'][0], park_err=[-6.0, 4.0, -1.0], spine_c=plan['spine_c']))
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    json.dump(reqs, open(a.requests, 'w'))
    for r in out:
        print(r['seed'], r['status'], r.get('est_scan_err_mm_deg'), [(x['ok'], x['n_pix'], x['reasons']) for x in r['scan']])


def cmd_estimate_refine(a):
    F = Frames()
    scan = json.load(open(a.scan))
    out = []
    for r in scan:
        s = r['seed']
        if r['status'] != 'REFINE':
            out.append(r)
            continue
        d = load(Path(a.data_dir) / f'refine_s{s}.npz')
        e = estimate(d, s, F.plan['slider_left'])
        r = dict(r, refine=dict(ok=e['ok'], reasons=e['reasons'], n_pix=e['n_pix'], visible_frac=e['visible_frac'], err=e.get('err')))
        truth = F.displacement(e['gt_T'])
        if not e['ok']:
            r['status'] = 'FAIL_CLOSED: refinement estimate rejected by the converter gates: ' + ','.join(e['reasons'])
        else:
            est = F.displacement(e['pose'])
            r['est_refined_mm_deg'] = mm_deg(est)
            r['est_refined_err_mm_deg'] = {k: mm_deg(est)[k] - mm_deg(truth)[k] for k in ('lat', 'depth', 'height', 'yaw')}
            r['est_refined'] = deadband(est)
            r['status'] = 'PLAN'
        out.append(r)
        print(s, r['status'], r.get('est_refined_err_mm_deg'))
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--requests', default='')
    ap.add_argument('--scan', default='')
    a = ap.parse_args()
    {'estimate_scan': cmd_estimate_scan, 'estimate_refine': cmd_estimate_refine}[a.cmd](a)


if __name__ == '__main__':
    main()
