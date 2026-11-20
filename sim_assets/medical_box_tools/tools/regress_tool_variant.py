"""Kinematic regression of a tool variant (e.g. suction tool v6) at the COMMITTED parking poses of tests/results/amr_parking_front.json.
For every target the full front sequence of both arms is evaluated with tools/parking.py (same clearance rules, IK branch continuity, transits) twice:
with the committed scratch URDF (suction tool v5, reference) and with the variant URDF; results are compared with the numbers stored in the committed json.
  python3 tools/regress_tool_variant.py --urdf /home/farhan/.cache_medicine_scratch/medicine_v6.urdf --label v6 --targets T3,T4,T5,T6,T7,T8,E1 --workers 3
Output: tests/results/tool_variant_regression_<label>.json (+ .md).  Nothing committed is overwritten."""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parking as pk  # noqa: E402
import parking_study as ps  # noqa: E402
import robot_kin as rk  # noqa: E402

OUT = HERE.parent / 'tests' / 'results'
BASE_URDF = '/home/farhan/.cache_medicine_scratch/medicine.urdf'
_R = {}


CAP = 1500


def patch_cap(cap):
    """rk.Robot.col_points thins every link to <= 1500 random sample points; --cap raises that limit (the v6 tool has more collision pieces, so thinning could hide a close point)"""
    def col_points(self, link):
        if link in self._col:
            return self._col[link]
        pts = []
        for c in self.link[link].collisions:
            T = rk.Tmat(rk.rpy_R(*c.origin.rpy), c.origin.xyz) if c.origin is not None else np.eye(4)
            pts.append(self._geom_points(c.geometry, T))
        P = np.vstack(pts) if pts else np.zeros((0, 3))
        if len(P) > cap:
            P = P[np.random.default_rng(0).choice(len(P), cap, replace=False)]
        self._col[link] = P
        return P
    rk.Robot.col_points = col_points


def robot(path):
    if path not in _R:
        _R[path] = rk.Robot(urdf_path=path)
    return _R[path]


def init(cap=1500):
    os.nice(19)
    if cap != 1500:
        patch_cap(cap)


def job(a):
    tname, urdf, tag = a
    t0 = time.time()
    par = [r for r in json.load(open(OUT / 'amr_parking_front.json')) if r['target'] == tname and r['mode'] == 'front' and r.get('feasible')][0]
    cab = rk.Cabinet()
    shelf, box, which = ps.TARGETS[tname]
    tg = cab.pick(shelf, box, which)
    pull = ps.PULL_BY_MODE_SHELF.get(('front', shelf), rk.PULL_OUT)
    ev, seqs = ps.make_eval(robot(urdf), cab, tg, shelf, 'front', pull, par['best_d'], par['lateral_offset_m'], par['lift'], par['slider_left'], par['slider_right'])
    r = ev.evaluate(seqs, record=False)
    res = dict(target=tname, tag=tag, ok=bool(r['ok']), reason=r.get('reason', ''), elapsed=round(time.time() - t0, 1))
    if r['ok']:
        res['clearance_mm'] = {f'{p}.{k}': round(v * 1000, 2) for p in ('left', 'right') for k, v in r[p]['clr'].items()}
        res['joint_margin_rad'] = min(r['left']['jmargin'], r['right']['jmargin'])
        res['left_jmargin_rad'], res['right_jmargin_rad'] = r['left']['jmargin'], r['right']['jmargin']
        res['stage_variant'] = list(r['stage_variant'])
    res['committed'] = dict(clearance_mm={k: round(v * 1000, 2) for k, v in par['min_clearance_m'].items()}, joint_margin_rad=par['joint_margin_rad'], stage_variant=par['stage_variant'],
                            pose=dict(d=par['best_d'], lat=par['lateral_offset_m'], lift=par['lift'], sl=par['slider_left'], sr=par['slider_right']))
    print(tname, tag, 'ok' if res['ok'] else 'FAIL: ' + res['reason'][:100], res['elapsed'], 's', flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--urdf', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--targets', default='T3,T4,T5,T6,T7,T8,E1')
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--cap', type=int, default=1500, help='max collision sample points per link (default 1500 = tools/robot_kin.py)')
    a = ap.parse_args()
    jobs = [(t, u, tag) for t in a.targets.split(',') for u, tag in ((BASE_URDF, 'v5'), (a.urdf, a.label))]
    with Pool(min(a.workers, 4), initializer=init, initargs=(a.cap,)) as p:
        res = p.map(job, jobs, chunksize=1)
    out = dict(urdf_reference=BASE_URDF, urdf_variant=a.urdf, label=a.label, cap=a.cap, results=res)
    fn = OUT / (f'tool_variant_regression_{a.label}.json' if a.cap == 1500 else f'tool_variant_regression_{a.label}_cap{a.cap}.json')
    fn.write_text(json.dumps(out, indent=1))
    print('wrote', fn)


if __name__ == '__main__':
    main()
