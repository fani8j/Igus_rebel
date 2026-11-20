#!/usr/bin/env python3
"""Study C (kinematic part, no Isaac): open-loop positioning error of the AMR / robot relative to the cabinet, on a parallel plan of Study A.  NEW script (the Isaac boundary cases use tests/study_parallel_preseat.py --perturb).
The plan (joint paths, timeline) is NOT re-planned: the cabinet + carton + neighbours are moved relative to the robot (lat = along cabinet X, depth = along cabinet Y, yaw about the robot z axis through the AMR origin,
height = lift joint offset) and the whole two-arm timeline is re-checked at dense time samples with the pure rules (no extra margins).  Cases: one axis at a time (lateral / depth +-2, +-5 mm, yaw +-1, +-2 deg, height +-2 mm)
plus 6 combined worst cases.  Reports per case: pass / fail, FIRST violated rule with time and segment, min clearance of the key rules, and whether anything is in physical contact (clearance <= 0).
  nice -n 19 python3 tests/study_pose_error.py --plan topdown_T2_v7_single130_parallel_fast.json [--dt 0.02]   -> tests/results/sim_pose_error_kin.json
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
import parallel_t2_lib as L  # noqa: E402
import export_plan_topdown_t2_parallel as ex  # noqa: E402

RES = HERE / 'results'
CASES = [(0, 0, 0, 0)] + [(a, 0, 0, 0) for a in (2, -2, 5, -5)] + [(0, a, 0, 0) for a in (2, -2, 5, -5)] + [(0, 0, a, 0) for a in (1, -1, 2, -2)] + [(0, 0, 0, a) for a in (2, -2)] + \
    [(5, 5, 2, 2), (-5, -5, -2, -2), (5, -5, 2, -2), (-5, 5, -2, 2), (2, 2, 1, 2), (-2, -2, -1, -2)]
STEP_OF = lambda seg: ('left approach / press' if seg.startswith(('L0', 'L1')) else 'pad seating / pull' if seg.startswith('L3') else 'gripper descent' if seg.startswith('R1') else 'gripper transit' if seg.startswith('R0')
                       else 'extract / lift' if seg.startswith(('R4', 'hold after R1')) else 'left retract / home')


def perturbed(W0, lat, dep, yaw, spine=None):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    Rp = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    R = Rp @ W0.R
    t = Rp @ (W0.t + W0.R @ np.array([lat / 1000.0, dep / 1000.0, 0.0]))
    if spine is not None:                                   # rotate about the vertical axis through the target spine instead of the AMR origin
        Pw = W0.R @ np.array(spine) + W0.t
        t = Rp @ (W0.t + W0.R @ np.array([lat / 1000.0, dep / 1000.0, 0.0]) - Pw) + Pw
    return R, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', default='topdown_T2_v7_single130_parallel_fast.json')
    ap.add_argument('--dt', type=float, default=0.02)
    ap.add_argument('--out', default='sim_pose_error_kin.json')
    ap.add_argument('--cache', default=str(RES / '.parallel_cache.pkl'))
    ap.add_argument('--cases', default='')
    a = ap.parse_args()
    os.nice(19)
    cx = ex.Ctxs(a.cache)
    plan = json.load(open(L.PLANS / a.plan))
    prm = plan['params']
    prm.pop('name', None)
    tl, info = cx.build(prm)
    chk = cx.chk
    chk.margin = {}                                              # pure rules
    W = cx.ctx.W
    R0, t0 = W.R.copy(), W.t.copy()
    cases = CASES if not a.cases else [tuple(float(x) if x != 's' else 's' for x in c.split(',')) for c in a.cases.split(';')]
    spine_c = [float(chk.c_rest[0]), float(chk.c_rest[1] - 0.125), 0.0]
    out = []
    for cs in cases:
        lat, dep, yaw, dz = cs[:4]
        about = 'spine' if len(cs) > 4 and cs[4] == 's' else 'origin'
        W.R, W.t = perturbed(type('X', (), dict(R=R0, t=t0)), lat, dep, yaw, spine_c if about == 'spine' else None)
        cx.lift0_saved = cx.lift0
        lift0 = cx.lift0 + dz / 1000.0
        cf = L.carton_fn_factory(tl, info, chk.c_rest, lift0)
        ff = L.flags_fn_factory(tl, info)
        tl.lift[0] = (tl.lift[0][0], tl.lift[0][1], lift0, lift0 + 0.05)
        viol, slack = L.check_timeline(tl, chk, lift0, cf, ff, dt=a.dt)
        lim_all = chk.limits(dict(left_holds=True, right_free=True, right_held=True, phase='A', left_tool_carton=True))
        raw = {k: (round(v[0] + lim_all[k] * 1000, 1), round(v[1], 2)) for k, v in slack.items()}       # clearance [mm] while the rule is active (slack + limit)
        first = viol[0] if viol else None
        contact = {k: v for k, v in raw.items() if v[0] <= 0.0}
        row = dict(lat_mm=lat, depth_mm=dep, yaw_deg=yaw, height_mm=dz, yaw_about=about, rule_pass=not viol, n_viol=len(viol), first_violation=first, first_step=STEP_OF(first[4]) if first else None,
                   violated_rules=sorted({v[1] for v in viol}), min_clearance_mm={k: raw[k][0] for k in ('X.arm_arm', 'X.tool_tool', 'R.tool_carton', 'L.tool_neighbours', 'R.tool_neighbours', 'L.arm_cabinet', 'R.arm_cabinet', 'L.tool_cabinet', 'R.tool_cabinet', 'R.robot_stand', 'L.robot_stand', 'C.carton_static') if k in raw},
                   in_contact=contact)
        out.append(row)
        print(json.dumps(row, default=float), flush=True)
    W.R, W.t = R0, t0
    json.dump(dict(plan=a.plan, params=prm, dt=a.dt, cases=out, note='pure rules (arm / other arm / cabinet / stock / stand / AMR >= 15 mm, tool-neighbours 3 mm, tool-tool 10 mm, right fingers vs sliding carton 3 mm, carton held rules); in_contact = clearance <= 0'),
              open(RES / a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
