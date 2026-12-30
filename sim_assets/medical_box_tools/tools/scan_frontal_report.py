#!/usr/bin/env python3
"""Per-level report of the frontal linear scan sweep design (DESIGN ONLY, CPU).  NEW script.  Reads tests/results/scan_pick/frontal_sweep_search_{a,b,c*}.json (tools/scan_frontal_sweep.py).
Timing model (ESTIMATES, nothing planned): stop-and-shoot = stations x 0.6 s dwell + line moves; slider moves at the S60 fraction of the slider limits (0.6 x 0.3 m/s, 0.6 x 0.5 m/s^2, trapezoid), arm Cartesian line at the S60 free-air
tool speed 0.05 m/s (accel 0.2863 of the joint limit, ~0.5 s ramps); continuous sweep: no dwell, speed = min(blur limit, move limit), blur limit = 1 px x D / fx / 10 ms = D / 6.4 m/s (10 ms exposure, blur <= 1 px).
T2 (level 2): home -> first station and last station -> stage as joint transits by the proxy of tools/scan_pose_select.py (arm_time, lift_T), NOT cuRobo.
  python3 tools/scan_frontal_report.py --out tests/results/scan_pick/frontal_sweep_design.json
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan_pose_select as sps  # noqa: E402
import scan_pick_lib as sl  # noqa: E402

RES = HERE.parent / 'tests' / 'results' / 'scan_pick'
V_SL, A_SL = 0.6 * 0.3, 0.6 * 0.5
V_ARM = 0.05
DWELL = 0.6


def trap(L, v, a):
    if L <= 0:
        return 0.0
    d = v * v / a
    return L / v + v / a if L >= d else 2 * math.sqrt(L / a)


def timing(c):
    n = len(c['stations'])
    L = abs(c['stations'][0] - c['stations'][-1]) if n > 1 else 0.0
    if c.get('method') == 'b':
        move, vmax = trap(L, V_SL, A_SL), V_SL
    else:
        move, vmax = trap(L, V_ARM, 0.2863 * 0.785 * 0.5) + 0.0, V_ARM
    stop = n * DWELL + (n - 1) * (move / max(n - 1, 1)) if n > 1 else DWELL
    if n > 1:
        stop = n * DWELL + move + (n - 2) * 0.0
    v_blur = c['D'] / 6.4
    v = min(v_blur, vmax)
    cont = L / v if L > 0 else DWELL
    return dict(line_len_m=L, stations=n, stop_and_shoot_s=stop, continuous_s=cont, continuous_speed_mm_s=v * 1000, blur_limit_mm_s=v_blur * 1000)


def load():
    out = []
    for f in sorted(glob.glob(str(RES / 'frontal_sweep_search_*.json'))):
        tag = Path(f).stem.split('_')[-1]
        for c in json.load(open(f))['cands']:
            c.setdefault('method', 'c' if tag.startswith('c') else 'a')
            out.append(c)
    return out


def score(c):
    return (-c['covered'], timing(c)['stop_and_shoot_s'], -min(c['min_slack'], 40.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    cands = load()
    pick = json.load(open(sl.PLAN_D))
    q_stage = np.array(next(s for s in pick['arms']['left'] if s['name'].startswith('L0 '))['q'][-1])
    obl = json.load(open(RES / 'scan_design_all_levels.json'))['poses']
    res = dict(levels={}, method_counts={})
    for lv in range(1, 7):
        row = {}
        for m in ('a', 'b', 'c'):
            cs = [c for c in cands if c['level'] == lv and c['method'] == m]
            if not cs:
                row[m] = None
                continue
            full = [c for c in cs if c['covered'] == c['total']]
            best = sorted(full or cs, key=score)[0]
            t = timing(best)
            row[m] = dict(best, timing=t, full=bool(full), n_candidates=len(cs), n_full=len(full))
        res['levels'][lv] = row
        ch = [r for r in row.values() if r]
        if ch:
            bestm = sorted(ch, key=score)[0]
            res['levels'][lv]['chosen'] = bestm['method']
            line = f"level {lv}: chosen {bestm['method']} D {bestm['D']:.2f} z {bestm['z']:.3f} lift {bestm['lift']:+.3f} covered {bestm['covered']}/{bestm['total']} stations {len(bestm['stations'])} slack {bestm['min_slack']:.0f} mm stop {bestm['timing']['stop_and_shoot_s']:.1f} s cont {bestm['timing']['continuous_s']:.1f} s"
        else:
            line = f'level {lv}: no frontal candidate'
        if ch and bestm['covered'] < bestm['total']:
            o = [set(p['ok_set']) for p in obl if p['level'] == lv]
            u = set(bestm['ok_set']).union(*o) if o else set(bestm['ok_set'])
            hyb = len(u)
            res['levels'][lv]['hybrid_with_oblique_poses'] = hyb
            line += f" | hybrid (best frontal + the {len(o)} oblique design poses): {hyb}/{bestm['total']}"
        print(line)
        for m in 'abc':
            r = row[m]
            print('    ', m, 'none' if not r else f"cov {r['covered']}/{r['total']} full={r['full']} n_full={r['n_full']} D {r['D']:.2f} slack {r['min_slack']:.0f}")
    # T2: level 2 end to end estimate
    r2 = res['levels'][2].get(res['levels'][2].get('chosen', ''))
    if r2:
        q0 = np.zeros(6)
        qa = np.array(r2.get('q_first', r2.get('q')))
        qb = np.array(r2.get('q_last', r2.get('q')))
        lift_pick = pick['lift'][0]
        t_in = max(sl.lift_T(r2['lift'] - lift_pick), sps.arm_time(qa - q0))
        t_out = max(sl.lift_T(r2['lift'] - lift_pick), sps.arm_time(q_stage - qb))
        tm = r2['timing']
        t_scan = tm['stop_and_shoot_s']
        t_stage = t_in + t_scan + t_out
        res['T2'] = dict(method=r2['method'], t_in_s=t_in, t_scan_s=t_scan, t_scan_continuous_s=tm['continuous_s'], t_out_s=t_out, t_refine_stop_s=t_stage, t_lift50_s=t_stage + (pick['times']['t_lift_end'] - 4.462196383708774),
                         current=dict(scan_s=16.9, stage_s=21.1, lift50_s=45.5), coverage=f"{r2['covered']}/{r2['total']}")
        print('T2', json.dumps(res['T2'], default=float))
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
