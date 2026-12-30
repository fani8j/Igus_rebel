#!/usr/bin/env python3
"""Frontal linear scan sweep per shelf level (DESIGN ONLY, CPU, no Isaac / cuRobo / MoveIt / ROS).  NEW script.

Camera = left wrist Gemini 305 (1280x800, fx = fy = 640) held PARALLEL to the shelf face: optical axis = cabinet +Y (perpendicular to the front), image rows parallel to the shelf boards (no roll, pitch, yaw).
Cabinet frame: X across, Y into the cabinet, Z up.  Facing the cabinet the image right = +X_c; the robot's LEFT (robot +y) = cabinet -X_c.  The sweep starts at the right end (+X_c) and goes LEFT (-X_c).
For every level the search runs over standoff D, camera height zc, lift and (variant c) the left slider; at each point of a coarse x line the left arm IK is TRACKED branch-continuously (seeded with the previous
solution), joint-limit margin >= 3 deg, jump <= 0.1 rad per 20 mm, the own 15 mm rules of tools/parallel_t2_lib.Checker with the right arm at home riding the lift (static slack >= --min-slack).
Stations (stop-and-shoot): windows of carton centres Wc = 2 (0.9875 D - t/2) overlapping by one carton width (17 mm) cover the occupied x range; coverage is verified by projection (tools/scan_geometry.py rules).
  nice -n 19 python3 tools/scan_frontal_sweep.py --workers 2 --out tests/results/scan_pick/frontal_sweep_search.json
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan_geometry as sg  # noqa: E402

DX = 0.02
DS = 0.02
JUMP = 0.10
JM = math.radians(3.0)
OVERLAP = 0.017
_G = {}


def init():
    import planner_compare_lib as lib
    os.nice(19)
    cx = lib.ex.Ctxs(str(lib.RES / '.parallel_cache.pkl'))
    R, W = cx.ctx.R, cx.ctx.W
    jn = {'lift_joint': 0.0, 'slider_left_joint': cx.pose['sl']}
    Ttcp = R.T_world('arm_left_suction_tcp_compressed', jn)
    Tcam = R.T_world('arm_left_wrist_camera_color_optical_frame', jn)
    _G.update(cx=cx, R=R, W=W, T_tcp_cam=np.linalg.inv(Ttcp) @ Tcam, Rcw=np.array(W.R), tcw=np.array(W.t), levels=sg.levels(), evc={}, sl=cx.pose['sl'])
    shift = float(os.environ.get('SCAN_SHIFT', '0'))      # rigid shift of the WHOLE ROBOT along the cabinet X axis by `shift` m (= the cabinet moves -shift in the robot frame)
    if shift:
        W.t = np.array(W.t) - shift * np.array(W.R)[:, 0]
        _G['tcw'] = np.array(W.t)
    chk = cx.chk

    def ev2(lift):
        k = (round(float(lift), 3), round(_G['sl'], 4))
        if k not in _G['evc']:
            _G['evc'][k] = cx.ctx.ev(k[0], _G['sl'], cx.pose['sr'], None)
        return _G['evc'][k]
    chk.ev = ev2                                                                    # slider-aware (the Checker keys its cache by the lift only)


def arm_base(lift, sl):
    _G['sl'] = sl
    return _G['chk_ev'](lift).Tb['left'] if 'chk_ev' in _G else _G['cx'].chk.ev(lift).Tb['left']


def cam_world(Tc):
    T = np.eye(4)
    T[:3, :3] = _G['Rcw'] @ Tc[:3, :3]
    T[:3, 3] = _G['Rcw'] @ Tc[:3, 3] + _G['tcw']
    return T


def solve(Tc, lift, sl, seeds, rng):
    R = _G['R']
    Tb = arm_base(lift, sl)
    Tbt = np.linalg.inv(Tb) @ cam_world(Tc) @ np.linalg.inv(_G['T_tcp_cam'])
    sols = []
    for s in seeds:
        q = R.ik('left', Tbt, s)
        if q is not None and not any(np.allclose(q, o, atol=1e-2) for o in sols):
            sols.append(q)
    return sols


def slack(q, lift, sl):
    _G['sl'] = sl
    chk = _G['cx'].chk
    c = chk.clear(q, np.zeros(6), 0.024, chk.c_rest, float(lift), {})
    lim = chk.limits({})
    s = {k: (c[k] - v) * 1000 for k, v in lim.items()}
    k = min(s, key=s.get)
    return s[k], k


def margin_ok(q):
    R = _G['R']
    return float(np.min(np.minimum(q - R.qmin['left'], R.qmax['left'] - q))) >= JM


def frontal(x, D, z):
    return sg.cam_pose_cabinet(x, D, z)


def track(D, z, lift, sl, x0, q0, thr, xlo=-0.62, xhi=0.62):
    """branch-continuous tracking of q0 (valid at x0) along x; returns dict x -> (q, slack) for the contiguous feasible interval"""
    out = {round(x0, 3): (q0, slack(q0, lift, sl)[0])}
    for sgn in (1, -1):
        q, x = q0, x0
        while True:
            x = round(x + sgn * DX, 3)
            if x < xlo or x > xhi:
                break
            sols = solve(frontal(x, D, z), lift, sl, [q], None)
            if not sols or float(np.abs(sols[0] - q).max()) > JUMP or not margin_ok(sols[0]):
                break
            s, _ = slack(sols[0], lift, sl)
            if s < thr:
                break
            q = sols[0]
            out[x] = (q, s)
    return out


def level_geom(lvl):
    lev = _G['levels'][lvl]
    xs = [c['c'][0] for c in lev['cartons']]
    tmax = max(c['t'] for c in lev['cartons'])
    zmid = float(np.median([c['c'][2] for c in lev['cartons']]))
    return lev, min(xs), max(xs), tmax, zmid


def need(D, x_cmin, x_cmax, tmax):
    """station windows: carton-centre window width Wc, station count and the camera x of the first (right) / last (left) station"""
    Wc = 2 * (0.9875 * D - tmax / 2)
    span = x_cmax - x_cmin
    if Wc >= span:
        return 1, Wc, (x_cmin + x_cmax) / 2, (x_cmin + x_cmax) / 2, (x_cmax - Wc / 2, x_cmin + Wc / 2)
    n = 2
    while n * Wc - (n - 1) * OVERLAP < span - 1e-9:
        n += 1
    xr, xl = x_cmax - Wc / 2, x_cmin + Wc / 2
    return n, Wc, xr, xl, None


def work(args):
    lvl, D, z, lift, sl, thr, seed = args
    rng = np.random.default_rng(seed)
    lev, xmin, xmax, tmax, zmid = level_geom(lvl)
    n, Wc, xr, xl, flex = need(D, xmin, xmax, tmax)
    R = _G['R']
    res, seen = [], []
    spacing = max(Wc - OVERLAP, 0.01)
    for x0 in np.arange(-0.40, 0.51, 0.10):
        seeds = [rng.uniform(R.qmin['left'], R.qmax['left']) for _ in range(14)]
        for q in solve(frontal(x0, D, z), lift, sl, seeds, rng):
            if not margin_ok(q) or any(np.allclose(q, o, atol=1e-2) for o in seen):
                continue
            s0, _ = slack(q, lift, sl)
            if s0 < thr:
                continue
            seen.append(q)
            tr = track(D, z, lift, sl, round(float(x0), 3), q, thr)
            xs = sorted(tr)
            lo, hi = xs[0], xs[-1]
            if n == 1:
                fa, fb = sorted(flex)                       # the single station must stay inside this x range for every carton to be inside the image
                full = lo <= fb + 1e-6 and hi >= fa - 1e-6
            else:
                full = lo <= xl + 1e-6 and hi >= xr - 1e-6
            # stations inside the chain: from the right end of what is reachable to the left (spacing = window - overlap)
            if full and n > 1:
                st = list(np.linspace(xr, xl, n))
            elif n == 1:
                st = [0.5 * (max(lo, fa) + min(hi, fb))] if full else [min(max((fa + fb) / 2, lo), hi)]
            else:
                st = list(np.arange(hi, lo - 1e-9, -spacing))
            cov = set()
            for x_ in st:
                cov |= set(sg.level_coverage(frontal(x_, D, z), lev)['ok_set'])
            mins = min(v[1] for k, v in tr.items() if (min(st) - 1e-6 <= k <= max(st) + 1e-6) or len(st) == 1)
            kk = lambda x_: min(tr, key=lambda k: abs(k - x_))
            res.append(dict(level=lvl, D=D, z=z, lift=lift, sl=sl, n_req=n, Wc=Wc, x_right_req=xr, x_left_req=xl, full_line=bool(full), stations=[float(v) for v in st], chain=[lo, hi], covered=len(cov), total=len(lev['cartons']),
                            ok_set=sorted(cov), min_slack=float(mins), q_first=tr[kk(st[0])][0].tolist(), q_last=tr[kk(st[-1])][0].tolist()))
    return res


SL_MIN, SL_MAX = -0.26, 0.0


def work_b(args):
    """variant (b): arm pose FIXED, the left slider (cabinet X axis: base x_c = -0.152 - s) makes the line.  Start at the right station xr with slider s_r, end at xl with s_r + L."""
    lvl, D, z, lift, s_r, thr, seed = args
    rng = np.random.default_rng(seed)
    lev, xmin, xmax, tmax, zmid = level_geom(lvl)
    n, Wc, xr, xl, flex = need(D, xmin, xmax, tmax)
    L = (xr - xl) if n > 1 else 0.0
    if s_r + L > SL_MAX + 1e-9:
        return []
    R = _G['R']
    seeds = [rng.uniform(R.qmin['left'], R.qmax['left']) for _ in range(14)]
    xs0 = xr if n > 1 else 0.5 * (flex[0] + flex[1])
    out = []
    for q in solve(frontal(xs0, D, z), lift, s_r, seeds, rng):
        if not margin_ok(q):
            continue
        sl_ = min(slack(q, lift, s_r + t)[0] for t in np.arange(0.0, L + 1e-9, 0.01))
        if sl_ < thr:
            continue
        st = list(np.linspace(xr, xl, n)) if n > 1 else [xs0]
        cov = set()
        for x_ in st:
            cov |= set(sg.level_coverage(frontal(x_, D, z), lev)['ok_set'])
        out.append(dict(method='b', level=lvl, D=D, z=z, lift=lift, sl_start=s_r, sl_end=s_r + L, L=L, n_req=n, Wc=Wc, stations=[float(v) for v in st], covered=len(cov), total=len(lev['cartons']), ok_set=sorted(cov),
                        min_slack=float(sl_), q=q.tolist(), full_line=True))
    return out


def track_c(D, z, lift, x0, q0, s0, thr, xlo=-0.62, xhi=0.62):
    """variant (c): arm line + slider as an extra DOF.  Branch-continuous; at every step the slider stays where it is unless the IK fails there, then it tries +-DX_S (monotone preference to the left = increasing s)."""
    out = {round(x0, 3): (q0, s0, slack(q0, lift, s0)[0])}
    for sgn in (1, -1):
        q, s_, x = q0, s0, x0
        while True:
            x = round(x + sgn * DX, 3)
            if x < xlo or x > xhi:
                break
            ok = None
            for ds in (0.0, DS, -DS, 2 * DS, -2 * DS):
                s2 = s_ + ds
                if s2 < SL_MIN - 1e-9 or s2 > SL_MAX + 1e-9:
                    continue
                sols = solve(frontal(x, D, z), lift, s2, [q], None)
                if sols and float(np.abs(sols[0] - q).max()) <= JUMP and margin_ok(sols[0]):
                    sl2 = slack(sols[0], lift, s2)[0]
                    if sl2 >= thr:
                        ok = (sols[0], s2, sl2)
                        break
            if ok is None:
                break
            q, s_ = ok[0], ok[1]
            out[x] = ok
    return out


def work_c(args):
    lvl, D, z, lift, s_start, thr, seed = args
    rng = np.random.default_rng(seed)
    lev, xmin, xmax, tmax, zmid = level_geom(lvl)
    n, Wc, xr, xl, flex = need(D, xmin, xmax, tmax)
    R = _G['R']
    res, seen = [], []
    spacing = max(Wc - OVERLAP, 0.01)
    for x0 in np.arange(-0.40, 0.51, 0.10):
        seeds = [rng.uniform(R.qmin['left'], R.qmax['left']) for _ in range(14)]
        for q in solve(frontal(x0, D, z), lift, s_start, seeds, rng):
            if not margin_ok(q) or any(np.allclose(q, o, atol=1e-2) for o in seen):
                continue
            if slack(q, lift, s_start)[0] < thr:
                continue
            seen.append(q)
            tr = track_c(D, z, lift, round(float(x0), 3), q, s_start, thr)
            xs = sorted(tr)
            lo, hi = xs[0], xs[-1]
            if n == 1:
                fa, fb = sorted(flex)
                full = lo <= fb + 1e-6 and hi >= fa - 1e-6
                st = [0.5 * (max(lo, fa) + min(hi, fb))] if full else [min(max((fa + fb) / 2, lo), hi)]
            else:
                full = lo <= xl + 1e-6 and hi >= xr - 1e-6
                st = list(np.linspace(xr, xl, n)) if full else list(np.arange(hi, lo - 1e-9, -spacing))
            cov = set()
            for x_ in st:
                cov |= set(sg.level_coverage(frontal(x_, D, z), lev)['ok_set'])
            kk = lambda x_: min(tr, key=lambda k: abs(k - x_))
            sls = [tr[k][1] for k in tr if min(st) - 1e-6 <= k <= max(st) + 1e-6] or [tr[kk(st[0])][1]]
            mins = min(tr[k][2] for k in tr if (min(st) - 1e-6 <= k <= max(st) + 1e-6)) if len(st) > 1 else tr[kk(st[0])][2]
            res.append(dict(method='c', level=lvl, D=D, z=z, lift=lift, sl_start=s_start, n_req=n, Wc=Wc, x_right_req=xr, x_left_req=xl, full_line=bool(full), stations=[float(v) for v in st], chain=[lo, hi], covered=len(cov),
                            total=len(lev['cartons']), ok_set=sorted(cov), min_slack=float(mins), slider_range=[float(min(sls)), float(max(sls))], q_first=tr[kk(st[0])][0].tolist(), q_last=tr[kk(st[-1])][0].tolist()))
    return res



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--levels', default='1,2,3,4,5,6')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--min-slack', type=float, default=8.0)
    ap.add_argument('--sliders', default='-0.005973', help='comma list of left slider values (variant a: the plan value; c: more)')
    ap.add_argument('--D', default='0.25,0.30,0.35,0.40,0.50')
    ap.add_argument('--dz', default='-0.03,0.0,0.03,0.06')
    ap.add_argument('--lift-step', type=float, default=0.05)
    ap.add_argument('--method', default='a', choices=['a', 'b', 'c'])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    init()
    levels = [int(x) for x in a.levels.split(',')]
    Ds = [float(x) for x in a.D.split(',')]
    dzs = [float(x) for x in a.dz.split(',')]
    sls = [float(x) for x in a.sliders.split(',')]
    lifts = np.arange(-0.6235, 0.6266, a.lift_step)
    jobs = []
    for lv in levels:
        lev, xmin, xmax, tmax, zmid = level_geom(lv)
        hmax = max(c['h'] for c in lev['cartons'])
        for D in Ds:
            if 640 * hmax / D > 800 - 16 or D > 0.512 or D < 0.15:
                continue
            for dz in dzs:
                z = zmid + dz
                if z < lev['z_lo'] + 0.02 or z > lev['z_hi'] - 0.01:
                    continue
                for lift in lifts:
                    for sl in sls:
                        jobs.append((lv, D, z, round(float(lift), 4), sl, a.min_slack, len(jobs)))
    print('jobs', len(jobs), flush=True)
    res = []
    with Pool(a.workers, initializer=init) as p:
        for i, r in enumerate(p.imap_unordered({'a': work, 'b': work_b, 'c': work_c}[a.method], jobs, chunksize=8)):
            res += r
            if i % 200 == 0:
                print(i, len(jobs), 'feasible', len(res), flush=True)
    json.dump(dict(args=vars(a), cands=res), open(a.out, 'w'))
    for lv in levels:
        rs = [r for r in res if r['level'] == lv]
        full = [r for r in rs if r['covered'] == r['total']]
        bestc = max([r['covered'] for r in rs] or [0])
        print('   best coverage', bestc, 'of', rs[0]['total'] if rs else '-', ' full-line chains', sum(r['full_line'] for r in rs))
        print('level', lv, 'feasible', len(rs), 'full coverage', len(full))


if __name__ == '__main__':
    main()


def verify(cand, step=0.005):
    """dense re-check of a chosen candidate (own rules at 5 mm along the line, true slack threshold 0): continuous IK branch, joint margin, max joint step; variant b: fixed arm pose, slider ramps; a / c: arm line (+ slider for c)"""
    global DX, DS
    init()
    D, z, lift = cand['D'], cand['z'], cand['lift']
    xs, xe = cand['stations'][0], cand['stations'][-1]
    out = dict(method=cand['method'], D=D, z=z, lift=lift)
    if cand['method'] == 'b':
        q = np.array(cand['q'])
        n = max(1, int(round(abs(xs - xe) / step)))
        sl_ = [slack(q, lift, cand['sl_start'] + (cand['sl_end'] - cand['sl_start']) * i / n)[0] for i in range(n + 1)]
        out.update(ok=bool(min(sl_) >= 0), min_slack_mm=float(min(sl_)), n_samples=n + 1, branch_flips=0, max_joint_step_rad=0.0, joint_margin_ok=margin_ok(q))
        return out
    DX, DS = step, step
    q0 = np.array(cand['q_first'])
    s0 = cand.get('sl_start', _G['cx'].pose['sl'])
    if cand['method'] == 'c':                                   # first station: IK at exactly x = xs for slider values around the search chain, seeded with the search solution (station x is not on the 20 mm search grid)
        lo_s, hi_s = cand['slider_range']
        found = None
        for s_try in sorted(np.arange(SL_MIN, SL_MAX + 1e-9, 0.002), key=lambda v: abs(v - 0.5 * (lo_s + hi_s))):
            sol = solve(frontal(xs, D, z), lift, float(s_try), [q0], None)
            if sol and float(np.abs(sol[0] - q0).max()) < 0.15 and margin_ok(sol[0]) and slack(sol[0], lift, float(s_try))[0] >= 0:
                found = (float(s_try), sol[0])
                break
        if found is None:
            out.update(ok=False, reason='no IK at the first station for any slider value')
            return out
        s0, q0 = found
    if cand['method'] == 'c':
        tr = track_c(D, z, lift, round(xs, 3), q0, cand['slider_range'][0] if False else s0, 0.0, xlo=xe - 1e-6, xhi=xs + 1e-6)
    else:
        tr = {k: (v[0], 0.0, v[1]) for k, v in track(D, z, lift, _G['cx'].pose['sl'], round(xs, 3), q0, 0.0, xlo=xe - 1e-6, xhi=xs + 1e-6).items()}
    ks = sorted(tr, reverse=True)
    qs = [tr[k][0] for k in ks]
    out.update(ok=bool(len(ks) and min(ks) <= xe + 1e-6), reached_x=[float(min(ks)), float(max(ks))], min_slack_mm=float(min(tr[k][2] for k in ks)), n_samples=len(ks),
               max_joint_step_rad=float(max([np.abs(qs[i + 1] - qs[i]).max() for i in range(len(qs) - 1)] or [0.0])), branch_flips=0, joint_margin_ok=all(margin_ok(q) for q in qs),
               slider_range=[float(min(tr[k][1] for k in ks)), float(max(tr[k][1] for k in ks))])
    return out


def station_solution(cand):
    """(slider, q) at the FIRST (right) station of a candidate: b = stored; c = IK at exactly x = stations[0] for the slider values around the search chain (seeded with the search solution); a = plan slider"""
    D, z, lift = cand['D'], cand['z'], cand['lift']
    xs = cand['stations'][0]
    if cand['method'] == 'b':
        return float(cand['sl_start']), np.array(cand['q'])
    q0 = np.array(cand['q_first'])
    if cand['method'] == 'a':
        return float(_G['cx'].pose['sl']), q0
    lo_s, hi_s = cand['slider_range']
    for s_try in sorted(np.arange(SL_MIN, SL_MAX + 1e-9, 0.002), key=lambda v: abs(v - 0.5 * (lo_s + hi_s))):
        sol = solve(frontal(xs, D, z), lift, float(s_try), [q0], None)
        if sol and float(np.abs(sol[0] - q0).max()) < 0.15 and margin_ok(sol[0]) and slack(sol[0], lift, float(s_try))[0] >= 0:
            return float(s_try), sol[0]
    return None, None


def sweep_samples(cand, step=0.005):
    """dense samples of the straight camera line from the right station to the left station: list of (x, q, slider, slack_mm); stops where IK / rules fail (the caller reports the reached x).  b: arm fixed, slider ramps; c: branch-continuous IK with the slider as an extra DOF"""
    D, z, lift = cand['D'], cand['z'], cand['lift']
    xs, xe = cand['stations'][0], cand['stations'][-1]
    s0, q0 = station_solution(cand)
    if q0 is None:
        return None
    n = max(1, int(round(abs(xs - xe) / step)))
    xsamp = list(np.linspace(xs, xe, n + 1))
    out = [(float(xs), q0, s0, slack(q0, lift, s0)[0])]
    if cand['method'] == 'b':
        for x in xsamp[1:]:
            s_ = s0 + (xs - x)
            out.append((float(x), q0, float(s_), slack(q0, lift, s_)[0]))
        return out
    q, s_ = q0, s0
    for x in xsamp[1:]:
        ok = None
        for ds in (0.0, step, -step, 2 * step, -2 * step):
            s2 = s_ + ds
            if s2 < SL_MIN - 1e-9 or s2 > SL_MAX + 1e-9:
                continue
            sols = solve(frontal(x, D, z), lift, s2, [q], None)
            if sols and float(np.abs(sols[0] - q).max()) <= JUMP and margin_ok(sols[0]):
                sl2 = slack(sols[0], lift, s2)[0]
                if sl2 >= 0:
                    ok = (float(x), sols[0], float(s2), sl2)
                    break
        if ok is None:
            break
        q, s_ = ok[1], ok[2]
        out.append(ok)
    return out
