#!/usr/bin/env python3
"""Pick plans of the shelf-section study (simulation only, CPU).  NEW script.  The T2 single-stop top-down pick pipeline (tools/export_plan_topdown_t2.py -> tools/export_plan_topdown_t2_parallel.py, S60 profile)
with the target overridden by one carton of any level and the AMR shifted along the cabinet X axis (tools/shelf_sections_lib.py: lat_K = LAT0 + X_T2 - x_K + shift).  The T2 files are not touched.

  base    HOLD plan (strict-RRT transits, own IK straight segments, dense re-check)            -> data/plans/shelfsec_<tag>_base.json  (+ tests/results/shelf_sections/pick/<tag>_base_log.json)
  par     parallel S60 plan (schedule of the two free times, dense two-arm check at 10 ms)      -> data/plans/topdown_T2_v7_single130_parallel_shelfsec_<tag>_rrt.json
  nice -n 19 python3 tools/shelf_sections_pick.py base --level 3 --carton agent_monorail_030 --shift 0.0 --lift -0.3685 --tag L3_middle
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shelf_sections_lib as S  # noqa: E402

PICK_DIR = S.SEC_DIR / 'pick'
CACHE_DIR = S.SEC_DIR / 'cache'


def setup(a):
    S.set_target(a.level, a.carton, base_plan_name=f'shelfsec_{a.tag}_base.json', P=S.pull_for(a.level))
    import export_plan_topdown_t2 as x1
    pose = dict(d=S.D0, lat=S.lat_for(next(it['c'][0] for it in S.CAB['cartons'][f'Shelf_0{a.level}'] if it['name'] == a.carton), a.shift), lift=a.lift, sl=a.sl, sr=a.sr)
    x1.POSE = pose
    return x1, pose


def cmd_base(a):
    x1, pose = setup(a)
    PICK_DIR.mkdir(parents=True, exist_ok=True)
    log = dict(cmd=' '.join(sys.argv), pose=pose, cfg=x1.CFG, level=a.level, carton=a.carton, shift=a.shift)
    t0 = time.time()
    try:
        res = x1.build(pose, '', log)
    except Exception as e:                                            # an IK / geometry failure inside the pipeline is a result, not a crash
        import traceback
        log['fail'] = dict(stage='exception', why=f'{type(e).__name__}: {e}', tb=traceback.format_exc()[-1500:])
        res = None
    log['wall_s'] = round(time.time() - t0, 1)
    (PICK_DIR / f'{a.tag}_base_log.json').write_text(json.dumps(log, indent=1, default=float))
    if res is None:
        print('BASE FAILED', a.tag, json.dumps(log.get('fail'), default=str)[:600], flush=True)
        sys.exit(1)
    hold, _ = res
    bad = [v for v in hold['recheck']['violations'] if v[0] != 'left L0 home->stage']          # the L0 home -> stage transit is replaced by the scan -> stage transit in the combined plan (its start / end poses are checked)
    if hold['recheck']['n_violations'] > len([v for v in hold['recheck']['violations']]) or bad:     # the dense re-check of the exported waypoints found violations in the pick itself: not a usable pick plan (rules are not loosened)
        log['fail'] = dict(stage='dense re-check of the base plan', why=f"{hold['recheck']['n_violations']} violations: {hold['recheck']['violations'][:3]}")
        (PICK_DIR / f'{a.tag}_base_log.json').write_text(json.dumps(log, indent=1, default=float))
        print('BASE FAILED', a.tag, json.dumps(log['fail'], default=str)[:400], flush=True)
        sys.exit(1)
    hold['shelf_sections'] = dict(level=a.level, carton=a.carton, shift=a.shift, sl=a.sl, sr=a.sr, tag=a.tag)
    (S.PLANS / f'shelfsec_{a.tag}_base.json').write_text(json.dumps(hold))
    print('BASE OK', a.tag, 'violations', hold['recheck']['n_violations'], f'{log["wall_s"]} s', flush=True)


def cmd_par(a):
    x1, pose = setup(a)
    import export_plan_topdown_t2_parallel as ex
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ex.DESC_OFF_MIN = 0.0
    import parallel_t2_lib as L
    orig_lhu = L.left_home_union

    def lhu(ctx, K, B, pose, q_start, **kw):
        """the union-valid RRT home transit of the S60 exporter, (budget 1500 as the S60 exporter; a larger budget cost > 10 min per section); if none is found the straight joint line aside -> home stands in (flagged; the cuRobo L6 transit replaces it, the dense checker decides)"""
        for bud in (1500,):
            q = orig_lhu(ctx, K, B, pose, q_start, budget=bud)
            if q is not None:
                return q
        n = max(2, int(np.ceil(np.abs(np.asarray(q_start)).max() / 0.02)))
        (CACHE_DIR / f'{a.tag}.q6_fallback').write_text('straight joint line aside -> home (no RRT transit valid for every right-extract state)')
        return np.array([np.asarray(q_start) * (1 - (i + 1) / n) for i in range(n)])
    L.left_home_union = lhu
    t0 = time.time()
    cx = ex.Ctxs(str(CACHE_DIR / f'{a.tag}.pkl'))
    spec = dict(ex.VARIANTS['safe_S60'])
    spec['v_ext'] = 0.04
    spec['up_mm'] = 25.0
    name = f'shelfsec_{a.tag}_rrt'
    fallback = None
    try:
        prm, tl, info, viol, slack = ex.schedule(cx, name, spec)
    except AssertionError as e:                                          # as export_variant: the S60 values of the two free times; the dense check below reports what is violated (the cuRobo L6 transit may fix it later)
        fallback = str(e)
        print('schedule failed:', e, '-> desc_off 0.0 / ext_delay 0.8', flush=True)
        prm = dict(spec, desc_off=0.0, ext_delay=0.8)
        tl, info = cx.build(prm)
        viol, slack = cx.check(tl, info, dt=0.01)
    plan = ex.to_plan(cx, name, prm, tl, info, viol, slack)
    plan['shelf_sections'] = dict(level=a.level, carton=a.carton, shift=a.shift, sl=a.sl, sr=a.sr, tag=a.tag, schedule_fallback=fallback)
    (S.PLANS / f'topdown_T2_v7_single130_parallel_{name}.json').write_text(json.dumps(plan))
    print('PAR OK', a.tag, 'violations', len(viol), 'cycle', round(info['t_lift_end'], 2), f'{time.time() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['base', 'par'])
    ap.add_argument('--level', type=int, required=True)
    ap.add_argument('--carton', required=True)
    ap.add_argument('--shift', type=float, default=0.0)
    ap.add_argument('--lift', type=float, required=True)
    ap.add_argument('--sl', type=float, default=S.SL_PLAN, help='left slider of the pick (<= 0, >= -0.113)')
    ap.add_argument('--sr', type=float, default=S.SR_PLAN, help='right slider of the pick (0 .. 0.26)')
    ap.add_argument('--tag', required=True)
    a = ap.parse_args()
    os.nice(19)
    {'base': cmd_base, 'par': cmd_par}[a.cmd](a)


if __name__ == '__main__':
    main()
