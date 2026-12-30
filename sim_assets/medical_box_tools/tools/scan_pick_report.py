#!/usr/bin/env python3
"""Design-stage report of the scan poses (simulation only; CPU): coverage per level, T(base <- wrist camera) per pose from the URDF FK, proxy times.  NEW script.
  python3 tools/scan_pick_report.py -> tests/results/scan_pick_T2.json (+ the md written by hand from it)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan_geometry as sg  # noqa: E402
import planner_compare_lib as lib  # noqa: E402

RES = HERE.parent / 'tests' / 'results'


def main():
    des = json.load(open(RES / 'scan_pick' / 'scan_design.json'))
    cx = lib.ex.Ctxs(str(lib.RES / '.parallel_cache.pkl'))
    R, W = cx.ctx.R, cx.ctx.W
    lev = sg.levels()
    out = dict(order=des['order'], criteria=des['criteria'], not_scannable=des.get('not_scannable', []), proxy_scan_time_s=des['proxy_time_s'], levels={}, poses=[])
    for p in des['poses']:
        jn = {'lift_joint': p['lift'], 'slider_left_joint': cx.pose['sl']}
        jn.update({f'arm_left_joint{k + 1}': float(v) for k, v in enumerate(p['q'])})
        T = R.T_world('arm_left_wrist_camera_color_optical_frame', jn)
        Tc = np.eye(4)
        Tc[:3, :3] = np.array(W.R).T @ T[:3, :3]
        Tc[:3, 3] = np.array(W.R).T @ (T[:3, 3] - np.array(W.t))
        cov = sg.level_coverage(Tc, lev[p['level']], detail=True)
        out['poses'].append(dict(idx=p['idx'], level=p['level'], lift_m=p['lift'], q_left=p['q'], T_robot_cam_urdf=T.tolist(), T_cabinet_cam=Tc.tolist(), static_slack_mm=p['slack_mm'], static_rule=p['rule'],
                                 n_ok=cov['n_ok'], n=cov['n'], min_px=cov['min_px'], ok_set=sorted(cov['ok_set'])))
    for lv, l in lev.items():
        ps = [p for p in out['poses'] if p['level'] == lv]
        u = set().union(*[set(p['ok_set']) for p in ps]) if ps else set()
        miss = [l['cartons'][i]['name'] for i in range(len(l['cartons'])) if i not in u]
        out['levels'][lv] = dict(n_cartons=len(l['cartons']), n_poses=len(ps), n_covered=len(u), uncovered=miss, z_range=[l['z_lo'], l['z_hi']])
        print(lv, len(ps), 'poses', len(u), '/', len(l['cartons']), 'uncovered', miss)
    (RES / 'scan_pick_T2_design.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
