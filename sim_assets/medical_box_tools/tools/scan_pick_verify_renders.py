#!/usr/bin/env python3
"""Verify the projected scan coverage against the Isaac wrist renders and export the scan images (simulation only; CPU).  NEW script.
For every scan pose render (tests/vision_sim_isaac.py npz, nominal cabinet): every carton spine of the level is checked IN THE RENDER: the rectangle is projected with the rendered camera pose (T_robot_cam_wrist), and the
part of it that is actually visible in the rendered depth image is measured (tools/vision_standin.py, 'visible' mode, no noise).  Render-verified = 4 corners inside the image (8 px border) + visible share >= 0.9 + spine width
>= 1.25 px/mm.  Writes PNGs (rgb) + overlay PNGs to <out-dir>, and a json with the per-level numbers (projection vs render).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan_geometry as sg  # noqa: E402
import vision_standin as vs  # noqa: E402
import charuco_calib_sim as cs  # noqa: E402

RES = HERE.parent / 'tests' / 'results'


def corners_cab(ct):
    cx, cy, cz = ct['c']
    y = cy - ct['l'] / 2
    t, h = ct['t'], ct['h']
    return np.array([[cx - t / 2, y, cz - h / 2], [cx + t / 2, y, cz - h / 2], [cx + t / 2, y, cz + h / 2], [cx - t / 2, y, cz + h / 2]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--design', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    des = json.load(open(a.design))
    plan = json.load(open(HERE.parent / 'data' / 'plans' / 'topdown_T2_v7_single130_parallel_safe_S60_cumotion.json'))
    Rcw, tcw = np.array(plan['cabinet_to_world']['R']), np.array(plan['cabinet_to_world']['t'])
    lev = sg.levels()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = dict(poses=[], levels={})
    covered = {lv: set() for lv in lev}
    proj = {lv: set() for lv in lev}
    for p in des['poses']:
        tag = f"nom_L{p['level']}_p{p['idx']:02d}"
        d = np.load(Path(a.data_dir) / f'{tag}.npz')
        rgb, depth, T_rc = d['rgb_wrist'], d['depth_wrist'], d['T_robot_cam_wrist']
        cv2.imwrite(str(out_dir / f'scan_L{p["level"]}_p{p["idx"]:02d}_wrist.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        ov = rgb.copy()
        n_ok = 0
        rows = []
        for i, ct in enumerate(lev[p['level']]['cartons']):
            Pr = (Rcw @ corners_cab(ct).T).T + tcw
            Pc = (np.linalg.inv(T_rc) @ np.column_stack([Pr, np.ones(4)]).T).T[:, :3]
            uv = vs.project_pinhole(Pc, sg.K)
            inside = bool(np.all(Pc[:, 2] > 0) and uv[:, 0].min() >= sg.BORDER_PX and uv[:, 0].max() <= sg.SIZE[0] - sg.BORDER_PX and uv[:, 1].min() >= sg.BORDER_PX and uv[:, 1].max() <= sg.SIZE[1] - sg.BORDER_PX)
            w_px = float(np.linalg.norm((uv[0] + uv[3]) / 2 - (uv[1] + uv[2]) / 2)) if np.all(Pc[:, 2] > 0) else 0.0
            det = vs.spine_detection(depth, Pc, sg.K, np.zeros(5), mode='visible') if inside else None
            vis = float(det['visible_frac']) if det else 0.0
            ok = inside and vis >= 0.9 and w_px >= sg.PX_PER_MM * ct['t'] * 1000
            n_ok += ok
            if ok:
                covered[p['level']].add(i)
            rows.append(dict(name=ct['name'], inside=inside, visible_frac=vis, px=w_px, ok=ok))
            if np.all(np.isfinite(uv)) and np.all(np.abs(uv) < 1e5):
                cv2.polylines(ov, [np.round(uv).astype(np.int32)], True, (0, 255, 0) if ok else (255, 0, 0), 1)
        cv2.imwrite(str(out_dir / f'scan_L{p["level"]}_p{p["idx"]:02d}_wrist_overlay.png'), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
        proj[p['level']] |= set(p['ok_set'])
        agree = sum(1 for i, r in enumerate(rows) if r['ok'] == (i in set(p['ok_set'])))
        res['poses'].append(dict(idx=p['idx'], level=p['level'], projected_ok=len(p['ok_set']), render_ok=n_ok, n=len(rows), agree=agree, T_robot_cam_wrist_render=T_rc.tolist(), lift=float(d['lift']), q_meas=d['q_meas'].tolist()))
        print(tag, 'projected', len(p['ok_set']), 'render-verified', n_ok, 'of', len(rows), 'agree', agree, flush=True)
    if (Path(a.data_dir) / 'nom_head.npz').exists():
        h = np.load(Path(a.data_dir) / 'nom_head.npz')
        cv2.imwrite(str(out_dir / 'scan_head_frame.png'), cv2.cvtColor(h['rgb_head'], cv2.COLOR_RGB2BGR))
        res['head_T_robot_cam'] = h['T_robot_cam_head'].tolist()
    for lv, l in lev.items():
        names = [c['name'] for c in l['cartons']]
        res['levels'][lv] = dict(n=len(names), projected_covered=len(proj[lv]), render_covered=len(covered[lv]), render_uncovered=[names[i] for i in range(len(names)) if i not in covered[lv]])
        print('level', lv, res['levels'][lv])
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
