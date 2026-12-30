#!/usr/bin/env python3
"""Shelf sections study (simulation only, CPU).  NEW script.  Every shelf level 2..6 is split into three sections (left / middle / right, thirds of the carton-centre x span, viewer facing the cabinet, +X = viewer's right).
Per section: the AMR shift (rigid shift of the whole robot along cabinet X, standoff and heading unchanged = SCAN_SHIFT of tools/scan_frontal_sweep.py; the AMR is only modelled), a frontal scan station that sees every
carton of the section (coverage by projection, tools/scan_geometry.py rules, own 15 mm / 18 mm / 3 mm checker with slack >= --min-slack, branch-free left-arm IK, joint margin >= 3 deg, left slider never below -0.113 m)
and the pick of the middle carton from the same AMR pose (tools/shelf_sections_pick.py).

  sections   cartons per section                                          -> tests/results/shelf_sections/sections.json
  scan       scan-station search per section and AMR shift               -> tests/results/shelf_sections/scan/L<lv>_<sec>_<shift>.json  (resumable)
  nice -n 19 python3 tools/shelf_sections.py sections
  nice -n 19 python3 tools/shelf_sections.py scan --workers 3
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shelf_sections_lib as S  # noqa: E402
import suction_variant  # noqa: E402
import scan_geometry as sg  # noqa: E402

SCAN_DIR = S.SEC_DIR / 'scan'
SLIDERS = (-0.005973, -0.03, -0.06, -0.09, -0.11)           # all >= the Isaac slider stop -0.123 m with margin
D_GRID = (0.22, 0.25, 0.28, 0.31, 0.34, 0.37, 0.40, 0.43, 0.46, 0.50)
DZ_GRID = (-0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.12)
SHIFTS = sorted([round(0.025 * k, 3) for k in range(-18, 19)], key=lambda v: (abs(v), v))      # 0, -0.025, +0.025, ...
_G = {}


def cmd_sections(a):
    sec = S.sections()
    out = dict(frame='cabinet X across (+X = viewer right = robot right), Y into the cabinet, Z up; sections = thirds of the carton-centre x span of the level, cartons assigned by their centre', levels={})
    for lv, d in sec.items():
        out['levels'][str(lv)] = dict(span=d['span'], edges=d['edges'], sections={})
        for s, cl in d['sections'].items():
            pk = S.pick_carton(cl)
            out['levels'][str(lv)]['sections'][s] = dict(n=len(cl), carton_ids=[c['name'] for c in cl], x_min=cl[0]['x'], x_max=cl[-1]['x'], pick_carton=pk['name'], pick_x=pk['x'], boxes=sorted({c['box'] for c in cl}))
            print(f'L{lv} {s:6s} n={len(cl):2d} x {cl[0]["x"]:+.3f} .. {cl[-1]["x"]:+.3f}  pick {pk["name"]} (x {pk["x"]:+.3f})')
    S.SEC_DIR.mkdir(parents=True, exist_ok=True)
    (S.SEC_DIR / 'sections.json').write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ world of one (level, carton, shift) for the IK / checker of tools/scan_frontal_sweep.py
def init_world(level, carton, shift):
    import scan_frontal_sweep as fs
    import t2_topdown_study as td
    import export_plan_topdown_t2 as x1
    import parallel_t2_lib as L
    S.set_target(level, carton, P=S.pull_for(level))
    x_k = next(it['c'][0] for it in S.CAB['cartons'][f'Shelf_0{level}'] if it['name'] == carton)
    pose = dict(x1.POSE)
    pose['lat'] = S.lat_for(x_k, shift)
    R = td.setup()
    ctx = td.get_ctx(pose['d'], pose['lat'])
    K = td.build_keys(ctx.W, x1.CFG)
    chk = L.Checker(ctx, pose, x1.CFG, K)
    cx = SimpleNamespace(ctx=ctx, chk=chk, pose=pose)
    W = ctx.W
    jn = {'lift_joint': 0.0, 'slider_left_joint': pose['sl']}
    Ttcp = R.T_world('arm_left_suction_tcp_compressed', jn)
    Tcam = R.T_world('arm_left_wrist_camera_color_optical_frame', jn)
    fs._G.clear()
    fs._G.update(cx=cx, R=R, W=W, T_tcp_cam=np.linalg.inv(Ttcp) @ Tcam, Rcw=np.array(W.R), tcw=np.array(W.t), levels=sg.levels(), evc={}, sl=pose['sl'])

    def ev2(lift):
        k = (round(float(lift), 3), round(fs._G['sl'], 4))
        if k not in fs._G['evc']:
            fs._G['evc'][k] = cx.ctx.ev(k[0], fs._G['sl'], cx.pose['sr'], None)
        return fs._G['evc'][k]
    chk.ev = ev2
    return fs, cx


def station_key(r):
    """best station first: slack >= 10 mm (capped; every candidate has it), the PLAN slider (hop A of the plan is planned at the plan slider, then the slider moves), x margin in the carton window (capped 15 mm), slack, closer standoff"""
    return (-min(r['slack_mm'], 10.0), abs(r['slider'] - S.SL_PLAN) > 0.01, -min(r['margin_x_mm'], 15.0), -min(r['slack_mm'], 30.0), r['D'], abs(r['slider']))


def section_search(level, sec, shift, carton=None, min_slack=10.0, n_seeds=14):
    """all feasible single frontal stations of one section at one AMR shift; returns list of dict (sorted best first)"""
    sd = json.load(open(S.SEC_DIR / 'sections.json'))['levels'][str(level)]['sections'][sec]
    names = set(sd['carton_ids'])
    fs, cx = init_world(level, carton or sd['pick_carton'], shift)
    lev = fs._G['levels'][level]
    idx = [i for i, c in enumerate(lev['cartons']) if c['name'] in names]
    xa, xb = sd['x_min'], sd['x_max']
    tmax = max(lev['cartons'][i]['t'] for i in idx)
    hmax = max(lev['cartons'][i]['h'] for i in idx)
    zmid = float(np.median([lev['cartons'][i]['c'][2] for i in idx]))
    rng = np.random.default_rng(7)
    R = fs._G['R']
    out, geo = [], 0
    for D in D_GRID:
        if 640 * hmax / D > 800 - 16 or D < 0.15:
            continue
        Wc = 2 * (0.9875 * D - tmax / 2)
        lo_x, hi_x = xb - Wc / 2, xa + Wc / 2
        if lo_x > hi_x + 1e-9:
            continue
        xs = [0.5 * (lo_x + hi_x)] if hi_x - lo_x < 0.01 else list(np.linspace(lo_x, hi_x, 5))
        for dz in DZ_GRID:
            z = zmid + dz
            if z < lev['z_lo'] + 0.02 or z > lev['z_hi'] - 0.01:
                continue
            for x in xs:
                cov = sg.level_coverage(fs.frontal(x, D, z), lev)['ok_set']
                if not set(idx) <= set(cov):
                    continue
                geo += 1
                for lift in np.arange(S.LIFT_MIN, S.LIFT_MAX + 1e-6, 0.05):
                    lift = round(float(lift), 4)
                    if not (1.2 <= z - lift <= 2.3):
                        continue
                    for sl in SLIDERS:
                        seeds = [rng.uniform(R.qmin['left'], R.qmax['left']) for _ in range(n_seeds)]
                        for q in fs.solve(fs.frontal(x, D, z), lift, sl, seeds, rng):
                            if not fs.margin_ok(q):
                                continue
                            sk, rule = fs.slack(q, lift, sl)
                            if sk < min_slack:
                                continue
                            out.append(dict(level=level, section=sec, shift=shift, D=D, z=z, dz=dz, x=float(x), lift=lift, slider=sl, slack_mm=float(sk), slack_rule=rule, q=q.tolist(), window=[lo_x, hi_x],
                                            n_covered=len(set(cov) & set(idx)), n_total=len(idx), margin_x_mm=1000 * min(x - lo_x, hi_x - x) if hi_x > lo_x else 0.0))
    out.sort(key=station_key)
    return out, geo


def scan_job(args):
    level, sec, shift = args[:3]
    carton = args[3] if len(args) > 3 else None
    fn = SCAN_DIR / (f'L{level}_{sec}_{shift:+.3f}.json' if carton is None else f'L{level}_{sec}_{shift:+.3f}_{carton}.json')
    if fn.exists():
        d = json.load(open(fn))
        return level, sec, shift, d['n_feasible'], True
    os.nice(19)
    t0 = time.time()
    try:
        out, geo = section_search(level, sec, shift, carton)
        err = None
    except Exception as e:
        import traceback
        out, geo, err = [], 0, traceback.format_exc()[-1200:]
    fn.write_text(json.dumps(dict(level=level, section=sec, shift=shift, n_feasible=len(out), n_geometry_ok=geo, wall_s=round(time.time() - t0, 1), error=err, best=out[:30]), default=float))
    return level, sec, shift, len(out), False


def cmd_scan(a):
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    secs = json.load(open(S.SEC_DIR / 'sections.json'))['levels']
    levels = [int(x) for x in a.levels.split(',')]
    sections = a.sections.split(',')
    shifts = [float(x) for x in a.shifts.split(',')] if a.shifts else SHIFTS
    jobs = [(lv, s, sh) + ((a.carton,) if a.carton else ()) for sh in shifts for lv in levels for s in sections if str(lv) in secs]
    print('jobs', len(jobs), flush=True)
    t0 = time.time()
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(scan_job, jobs, chunksize=1)):
            print(f'{i + 1}/{len(jobs)} L{r[0]} {r[1]} shift {r[2]:+.3f}: {r[3]} feasible{" (cached)" if r[4] else ""}  [{time.time() - t0:.0f} s]', flush=True)


# ------------------------------------------------------------------------------------------------ OPT-IN: capture station at a FIXED standoff D (tools/view_distance.py; the defaults above are untouched)
FIXED_XOFF = sorted({round(sgn * 0.0125 * k, 4) for k in range(0, 13) for sgn in (1, -1)} | {round(sgn * 0.025 * k, 4) for k in range(7, 25) for sgn in (1, -1)}, key=lambda v: (abs(v), v))   # camera x offsets from the section centre: 12.5 mm steps to +-0.15 m, 25 mm steps to +-0.6 m
FIXED_LIFT_STEP = 0.025
FIXED_DZ = (0.0, 0.03, -0.03, 0.06, -0.06, 0.09, 0.12)


def section_search_fixed_d(level, sec, shift, D, carton=None, min_slack=0.0, n_seeds=24, dz_list=FIXED_DZ, xoffs=FIXED_XOFF, sliders=SLIDERS[:1], lift_step=FIXED_LIFT_STEP):
    """frontal capture stations (optical axis straight into the shelf, camera x near the section centre, z = median carton centre + dz) at the standoff D from the spine plane,
    NO coverage requirement (the photo need not show the whole section).  Same IK / margin / own-checker as section_search.  Returns (stations sorted best first, diag).
    Candidates are ranked: slack >= 10 mm first, then |dz| (level height logic: dz = 0 preferred), then |x - section centre|, then station_key."""
    sd = json.load(open(S.SEC_DIR / 'sections.json'))['levels'][str(level)]['sections'][sec]
    fs, cx = init_world(level, carton or sd['pick_carton'], shift)
    lev = fs._G['levels'][level]
    names = set(sd['carton_ids'])
    idx = [i for i, c in enumerate(lev['cartons']) if c['name'] in names]
    xc = 0.5 * (sd['x_min'] + sd['x_max'])
    zmid = float(np.median([lev['cartons'][i]['c'][2] for i in idx]))
    rng = np.random.default_rng(7)
    R = fs._G['R']
    out = []
    xmap = {}
    near = {}                                                                # failure reasons of the candidates within +-0.11 m of the section centre
    diag = dict(near_fail=near, D=D, n_tried=0, n_ik=0, n_margin=0, n_slack_ok=0, best_slack_mm=None, best_slack_rule=None, best_slack_at=None, n_no_ik_by_dz={})
    for dz in dz_list:
        z = zmid + dz
        if z < lev['z_lo'] + 0.02 or z > lev['z_hi'] - 0.01:
            continue
        for xo in xoffs:
            x = xc + xo
            for lift in np.arange(S.LIFT_MIN, S.LIFT_MAX + 1e-6, lift_step):
                lift = round(float(lift), 4)
                if not (1.2 <= z - lift <= 2.3):
                    continue
                for sl in sliders:
                    diag['n_tried'] += 1
                    seeds = [rng.uniform(R.qmin['left'], R.qmax['left']) for _ in range(n_seeds)]
                    sols = fs.solve(fs.frontal(x, D, z), lift, sl, seeds, rng)
                    if not sols:
                        if abs(xo) <= 0.11:
                            near['no_ik'] = near.get('no_ik', 0) + 1
                        diag['n_no_ik_by_dz'][str(dz)] = diag['n_no_ik_by_dz'].get(str(dz), 0) + 1
                        continue
                    diag['n_ik'] += 1
                    for q in sols:
                        if not fs.margin_ok(q):
                            if abs(xo) <= 0.11:
                                near['joint_margin<3deg'] = near.get('joint_margin<3deg', 0) + 1
                            continue
                        diag['n_margin'] += 1
                        sk, rule = fs.slack(q, lift, sl)
                        if abs(xo) <= 0.11 and sk < 0.0:
                            near['clearance ' + rule] = near.get('clearance ' + rule, 0) + 1
                        if diag['best_slack_mm'] is None or sk > diag['best_slack_mm']:
                            diag.update(best_slack_mm=float(sk), best_slack_rule=rule, best_slack_at=dict(dz=dz, x=float(x), lift=lift, slider=sl))
                        if sk < min_slack:
                            continue
                        diag['n_slack_ok'] += 1
                        km = (dz, round(float(x), 4))
                        ent = dict(level=level, section=sec, shift=shift, D=D, z=z, dz=dz, x=float(x), x_section_centre=float(xc), lift=lift, slider=sl, slack_mm=float(sk), slack_rule=rule, q=q.tolist(),
                                        window=[sd['x_min'], sd['x_max']], margin_x_mm=1000 * min(x - sd['x_min'], sd['x_max'] - x))
                        out.append(ent)
                        if km not in xmap or station_key(ent) < station_key(xmap[km]):
                            xmap[km] = ent
    out.sort(key=lambda r: (r['slack_mm'] < 10.0, round(abs(r['dz']), 3), round(abs(r['x'] - r['x_section_centre']) / 0.0125), station_key(r)))
    diag['x_map'] = [dict(dz=k[0], x=k[1], best_slack_mm=v['slack_mm']) for k, v in sorted(xmap.items())]
    diag['stations'] = [xmap[k] for k in sorted(xmap)]                      # the best candidate of every (dz, x)
    return out, diag


def fixed_job(args):
    level, sec, shift, D, outdir = args
    fn = Path(outdir) / f'L{level}_{sec}_D{int(round(D * 100)):02d}.json'
    if fn.exists():
        return level, sec, D, json.load(open(fn))['n_feasible'], True
    os.nice(19)
    t0 = time.time()
    try:
        out, diag = section_search_fixed_d(level, sec, shift, D, dz_list=(0.0,))
        diag['stage'] = 'dz0'
        if not any(abs(r['x'] - r['x_section_centre']) <= 0.15 + 1e-9 for r in out):              # no level-height station near the section centre: try other heights (near the centre only)
            out2, diag2 = section_search_fixed_d(level, sec, shift, D, xoffs=[o for o in FIXED_XOFF if abs(o) <= 0.15 + 1e-9], dz_list=FIXED_DZ[1:], lift_step=0.0125)
            out = sorted(out + out2, key=lambda r: (r['slack_mm'] < 10.0, round(abs(r['dz']), 3), round(abs(r['x'] - r['x_section_centre']) / 0.0125), station_key(r)))
            for k in ('n_tried', 'n_ik', 'n_margin', 'n_slack_ok'):
                diag[k] += diag2[k]
            for k_, v_ in diag2['near_fail'].items():
                diag['near_fail'][k_] = diag['near_fail'].get(k_, 0) + v_
            diag['x_map'] += diag2['x_map']
            diag['stations'] += diag2['stations']
            diag['n_no_ik_by_dz'].update(diag2['n_no_ik_by_dz'])
            if diag2['best_slack_mm'] is not None and (diag['best_slack_mm'] is None or diag2['best_slack_mm'] > diag['best_slack_mm']):
                diag.update(best_slack_mm=diag2['best_slack_mm'], best_slack_rule=diag2['best_slack_rule'], best_slack_at=diag2['best_slack_at'])
            diag['stage'] = 'dz0_plus_dz_list'
        err = None
    except Exception:
        import traceback
        out, diag, err = [], None, traceback.format_exc()[-1500:]
    fn.write_text(json.dumps(dict(level=level, section=sec, shift=shift, D=D, n_feasible=len(out), diag=diag, wall_s=round(time.time() - t0, 1), error=err, best=out[:30]), default=float))
    return level, sec, D, len(out), False


def cmd_scan_fixed(a):
    """opt-in: python3 tools/shelf_sections.py scan-fixed --fixed-d 0.30 --shifts-file <json {tag: shift}> --out-dir <dir> --workers 3"""
    outdir = Path(a.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    shifts = json.load(open(a.shifts_file))
    ds = [float(x) for x in a.fixed_d.split(',')]
    jobs = [(int(t[1]), t.split('_')[1], sh, D, str(outdir)) for t, sh in shifts.items() for D in ds if str(t[1]) in a.levels.split(',') and t.split('_')[1] in a.sections.split(',')]
    print('jobs', len(jobs), flush=True)
    t0 = time.time()
    with Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(fixed_job, jobs, chunksize=1)):
            print(f'{i + 1}/{len(jobs)} L{r[0]} {r[1]} D {r[2]:.2f}: {r[3]} feasible{" (cached)" if r[4] else ""}  [{time.time() - t0:.0f} s]', flush=True)


def cmd_homelimits(a):
    """minimum left slider (<= -0.006) per lift such that the HOME pose of both arms keeps >= --home-slack mm of own-checker slack to the stand / AMR (cuRobo found home at a moved slider in collision with the stand where the own rule showed ~0 slack:
    link2 - stand -15 .. -20 mm at slider -0.1 / lift -0.6235) -> tests/results/shelf_sections/home_slider_limits.json"""
    import t2_topdown_study as td
    import export_plan_topdown_t2 as x1
    import parallel_t2_lib as L
    S.set_target(2, 'accuforce_029')
    R = td.setup()
    pose = dict(x1.POSE)
    ctx = td.get_ctx(pose['d'], pose['lat'])
    chk = L.Checker(ctx, pose, x1.CFG, td.build_keys(ctx.W, x1.CFG))
    z = np.zeros(6)
    out = {}
    for lift in np.arange(S.LIFT_MIN, S.LIFT_MAX + 1e-6, 0.05):
        lift = round(float(lift), 4)
        row = {}
        for sl in np.arange(-0.006, S.SLIDER_LIMIT - 1e-9, -0.005):
            chk.ev = lambda l, sl=sl: ctx.ev(round(float(l), 3), float(sl), pose['sr'], None)
            c = chk.clear(z, z, 0.024, chk.c_rest, lift, {})
            lim = chk.limits({})
            sk = min((c[k] - v) * 1000 for k, v in lim.items() if k.endswith(('robot_stand', 'robot_amr')) or k == 'X.arm_arm')
            row[round(float(sl), 4)] = sk
        ok = [sl for sl, sk in row.items() if sk >= a.home_slack]
        out[str(lift)] = dict(sl_min=min(ok) if ok else -0.006, slack_mm_by_slider={str(k): round(v, 1) for k, v in row.items()})
        # the limit is the first slider (going down from -0.006) where the slack drops below the threshold
        lim_sl = -0.006
        for sl, sk in row.items():
            if sk < a.home_slack:
                break
            lim_sl = sl
        out[str(lift)]['sl_min'] = lim_sl
    S.SEC_DIR.mkdir(parents=True, exist_ok=True)
    (S.SEC_DIR / suction_variant.HOME_LIMITS).write_text(json.dumps(dict(home_slack_mm=a.home_slack, limits=out), indent=1))
    print({k: v['sl_min'] for k, v in out.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sections', 'scan', 'homelimits', 'scan-fixed'])
    ap.add_argument('--home-slack', type=float, default=20.0)
    ap.add_argument('--levels', default='2,3,4,5,6')
    ap.add_argument('--sections', default='left,middle,right')
    ap.add_argument('--shifts', default='')
    ap.add_argument('--carton', default='', help='scan world of this carton instead of the section pick carton')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--fixed-d', default='0.30', help='scan-fixed (opt-in): standoff(s) D, comma separated')
    ap.add_argument('--shifts-file', default='', help='scan-fixed: json {tag: AMR shift}')
    ap.add_argument('--out-dir', default='', help='scan-fixed: output directory')
    a = ap.parse_args()
    {'sections': cmd_sections, 'scan': cmd_scan, 'homelimits': cmd_homelimits, 'scan-fixed': cmd_scan_fixed}[a.cmd](a)


if __name__ == '__main__':
    main()
