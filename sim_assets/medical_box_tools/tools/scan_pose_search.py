#!/usr/bin/env python3
"""Random search of scan poses (left wrist Gemini 305) per shelf level (simulation only).  NEW script, CPU only (KDL IK + the own dense checker; no Isaac, no GPU).

For every level: sample camera poses (cabinet-centre offset, standoff, height, pitch, yaw, lift), solve the left arm IK (robot_kin / KDL, random seeds), keep the solutions whose static pose passes ALL own
clearance rules with an extra margin (right arm at home, same rules as the plans: 15 mm arm / tool - world, 18 mm arm - arm, ...) and evaluate the coverage rules of tools/scan_geometry.py.
  nice -n 19 python3 tools/scan_pose_search.py --levels 1,2,3,4,5,6 --n 3000 --workers 3 --out <json>
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan_geometry as sg  # noqa: E402

_G = {}


def init():
    import planner_compare_lib as lib
    os.nice(19)
    cx = lib.ex.Ctxs(str(lib.RES / '.parallel_cache.pkl'))
    R, W = cx.ctx.R, cx.ctx.W
    jn = {'lift_joint': 0.0, 'slider_left_joint': cx.pose['sl']}
    Ttcp = R.T_world('arm_left_suction_tcp_compressed', jn)
    Tcam = R.T_world('arm_left_wrist_camera_color_optical_frame', jn)
    _G.update(cx=cx, R=R, W=W, T_tcp_cam=np.linalg.inv(Ttcp) @ Tcam, Rcw=np.array(W.R), tcw=np.array(W.t), levels=sg.levels())


def T_cab_to_world(Tc):
    T = np.eye(4)
    T[:3, :3] = _G['Rcw'] @ Tc[:3, :3]
    T[:3, 3] = _G['Rcw'] @ Tc[:3, 3] + _G['tcw']
    return T


def arm_base(lift):
    return _G['cx'].ctx.ev(round(float(lift), 3), _G['cx'].pose['sl'], _G['cx'].pose['sr'], None).Tb['left']


def ik_for_camera(Tc_cam, lift, rng, seeds=6):
    """joint solutions (list) of the left arm that put the camera optical frame at Tc_cam (cabinet frame) with the lift at `lift`"""
    R = _G['R']
    Tw = T_cab_to_world(Tc_cam) @ np.linalg.inv(_G['T_tcp_cam'])
    Tbt = np.linalg.inv(arm_base(lift)) @ Tw
    sols = []
    for i in range(seeds):
        seed = rng.uniform(R.qmin['left'], R.qmax['left']) if i else np.zeros(6)
        q = R.ik('left', Tbt, seed)
        if q is not None and not any(np.allclose(q, s, atol=1e-2) for s in sols):
            sols.append(q)
    return sols


def static_slack(q, lift, qr=None):
    """min slack (mm) over all own rules of the static pose (left q, right at home / qr) and the rule name"""
    chk = _G['cx'].chk
    c = chk.clear(q, np.zeros(6) if qr is None else qr, 0.024, chk.c_rest, float(lift), {})
    lim = chk.limits({})
    s = {k: (c[k] - v) * 1000 for k, v in lim.items()}
    k = min(s, key=s.get)
    return s[k], k


def work(args):
    lvl, seed, n, spec = args
    rng = np.random.default_rng(seed)
    lev = _G['levels'][lvl]
    out = []
    for _ in range(n):
        xc = rng.uniform(*spec['xc'])
        D = rng.uniform(*spec['D'])
        zc = rng.uniform(*spec['z_abs']) if spec.get('z_abs') else rng.uniform(lev['z_lo'] + spec['z_margin'], lev['z_hi'] - spec['z_margin'])
        pitch = np.radians(rng.uniform(*spec['pitch']))
        yaw = np.radians(rng.uniform(*spec['yaw']))
        roll = np.radians(rng.choice(spec['roll']))
        lift = rng.uniform(-0.6235, 0.6265)
        Tc = sg.cam_pose_cabinet(xc, D, zc, pitch, yaw, roll)
        cov = sg.level_coverage(Tc, lev)
        if cov['n_ok'] < spec['min_ok_frac'] * cov['n']:
            continue
        for q in ik_for_camera(Tc, lift, rng):
            sl, rule = static_slack(q, lift)
            if sl < spec['min_slack_mm']:
                continue
            out.append(dict(level=lvl, xc=float(xc), D=float(D), zc=float(zc), pitch=float(pitch), yaw=float(yaw), roll=float(roll), lift=float(lift), q=q.tolist(), slack_mm=float(sl), rule=rule,
                            n_ok=cov['n_ok'], n=cov['n'], ok_set=sorted(cov['ok_set']), min_px=cov['min_px']))
    return out


def work_fk(args):
    """FK sampling (no IK): random joint vectors + lift, keep the camera poses that look into the cabinet and cover >= min_ok_frac of the level; every sample is an exact IK solution by construction (any image roll)"""
    lvl, seed, n, spec = args
    rng = np.random.default_rng(seed)
    lev = _G['levels'][lvl]
    R = _G['R']
    Rcw, tcw = _G['Rcw'], _G['tcw']
    out = []
    for _ in range(n):
        q = rng.uniform(R.qmin['left'], R.qmax['left'])
        lift = rng.uniform(spec['lift'][0], spec['lift'][1])
        Tw = arm_base(lift) @ R.fk_tcp('left', q) @ _G['T_tcp_cam']
        pc = Rcw.T @ (Tw[:3, 3] - tcw)
        if not (lev['z_lo'] - 0.02 < pc[2] < lev['z_hi'] + 0.02 and -0.8 < pc[1] < -0.10):
            continue
        Rc = Rcw.T @ Tw[:3, :3]
        if Rc[1, 2] < 0.7:
            continue
        Tc = np.eye(4)
        Tc[:3, :3], Tc[:3, 3] = Rc, pc
        cov = sg.level_coverage(Tc, lev)
        if cov['n_ok'] < spec['min_ok_frac'] * cov['n']:
            continue
        sl_, rule = static_slack(q, lift)
        if sl_ < spec['min_slack_mm']:
            continue
        out.append(dict(level=lvl, T_cab_cam=Tc.tolist(), lift=float(lift), q=q.tolist(), slack_mm=float(sl_), rule=rule, n_ok=cov['n_ok'], n=cov['n'], ok_set=sorted(cov['ok_set']), min_px=cov['min_px'],
                        xc=float(pc[0]), D=float(0.07 - pc[1]), zc=float(pc[2]), pitch=float(np.arcsin(-Rc[2, 2])), yaw=0.0, roll=float(np.arctan2(Rc[2, 0], np.hypot(Rc[0, 0], Rc[1, 0])))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--levels', default='1,2,3,4,5,6')
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--xc', default='-0.02,0.02')
    ap.add_argument('--D', default='0.497,0.512')
    ap.add_argument('--z-margin', type=float, default=0.03)
    ap.add_argument('--z-abs', default='', help='absolute camera height range lo,hi (m, cabinet frame) instead of the level range (use with a single level)')
    ap.add_argument('--pitch', default='-25,25')
    ap.add_argument('--yaw', default='-20,20')
    ap.add_argument('--roll', default='0')
    ap.add_argument('--min-ok-frac', type=float, default=1.0)
    ap.add_argument('--min-slack-mm', type=float, default=5.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fk', action='store_true', help='FK sampling mode (random joints + lift, any image roll) instead of the IK search')
    ap.add_argument('--lift', default='-0.6235,0.6265')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    f2 = lambda s: tuple(float(x) for x in s.split(','))
    spec = dict(xc=f2(a.xc), D=f2(a.D), z_margin=a.z_margin, z_abs=(f2(a.z_abs) if a.z_abs else None), pitch=f2(a.pitch), yaw=f2(a.yaw), roll=[float(x) for x in a.roll.split(',')], min_ok_frac=a.min_ok_frac, min_slack_mm=a.min_slack_mm, lift=f2(a.lift))
    lv = [int(x) for x in a.levels.split(',')]
    chunk = 20000 if a.fk else 250
    jobs = [(l, a.seed * 100000 + l * 1000 + i, chunk, spec) for l in lv for i in range(a.n // chunk)]
    res = []
    with Pool(a.workers, initializer=init) as p:
        for i, r in enumerate(p.imap_unordered(work_fk if a.fk else work, jobs)):
            res += r
            print(f'job {i + 1}/{len(jobs)} total feasible {len(res)}', flush=True)
    json.dump(dict(spec=spec, cands=res), open(a.out, 'w'))
    by = {l: [c for c in res if c['level'] == l] for l in lv}
    for l in lv:
        print('level', l, 'feasible', len(by[l]), 'best slack', max([c['slack_mm'] for c in by[l]] or [None]) if by[l] else None)


if __name__ == '__main__':
    main()
