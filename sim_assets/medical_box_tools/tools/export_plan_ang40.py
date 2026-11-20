#!/usr/bin/env python3
"""Export the LEFT (suction) sequence of one target for the 40 deg angled-adapter concept check (tools/angled_suction_study.py): plan JSON for tests/test_cabinet_grasp_robot.py --left-only.
Uses the study's own evaluator (angled_suction_study.RRTEvaluator, left_only, RRT-connect fallback for the free-space transits; rng seed fixed inside, so deterministic), the 40 deg scratch URDF,
the pose from tests/results/angled_suction_study.json (cell search_left+rrt|<theta>|<target>, 'best'), then RE-CHECKS every exported waypoint of every segment with the same clearance rules
(ev.clearances / ev.check) and writes the result into the plan ('recheck').  The right arm has no segments (stays at home).  Time parametrisation = tools/export_plan.py.
  nice -n 19 python3 tools/export_plan_ang40.py [--theta 40] [--target T2] [--pose-index 0]     -> data/plans/front_<T>_ang<theta>.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parking as pk, parking_study as ps, robot_kin as rk
import angled_suction_study as asu
import export_plan as ep


class StrictRRTEvaluator(asu.RRTEvaluator):
    """asu.RRTEvaluator with the RRT edges validated at 0.02 rad (study: 0.1 rad) and the path densified to <= 0.02 rad (study: 0.12 rad).  The study's coarse path was found to pass BETWEEN
    its every-3rd-sample checks with arm_arm 8.5 mm < 15 mm on the way home; same collision model / rules, only the resolution is finer."""
    budget = 1500

    def _edge_ok(self, arm, a, b, fingers, other_q, other_fingers, carton, res=0.02):
        return super()._edge_ok(arm, a, b, fingers, other_q, other_fingers, carton, res)

    def transit(self, arm, q0, q1, fingers, other_q, other_fingers, carton, collisions=True, n=24):
        base = pk.Evaluator.transit(self, arm, q0, q1, fingers, other_q, other_fingers, carton, collisions, n)
        if base is not None or not collisions:
            return base
        path = self.rrt_connect(arm, q0, q1, fingers, other_q, other_fingers, carton)
        if path is None:
            return None
        out = []
        for a, b in zip(path[:-1], path[1:]):
            k = max(1, int(np.ceil(np.max(np.abs(b - a)) / 0.02)))
            out += [a + (b - a) * (i / k) for i in range(1, k + 1)]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--theta', type=float, default=40.0)
    ap.add_argument('--target', default='T2')
    ap.add_argument('--coarse', action='store_true', help='use the study RRT resolution (0.1 / 0.12 rad) instead of the strict 0.02 rad')
    ap.add_argument('--pose', default='', help='override d,lat,lift,sl,sr (m), comma separated (default: study json best of search_left+rrt)')
    a = ap.parse_args()
    th, tn = a.theta, a.target
    cell = json.load(open(asu.OUT / 'angled_suction_study.json'))['cells'][f'search_left+rrt|{th:g}|{tn}']
    b = cell['best']
    d, lat, lift, sl, sr = (b['d'], b['lat'], b['lift'], b['slider_left'], b['slider_right']) if not a.pose else [float(x) for x in a.pose.split(',')]
    print('pose', dict(d=d, lat=lat, lift=lift, sl=sl, sr=sr), 'study clearance_mm', b['clearance_mm'], 'min joint margin deg', np.degrees(b['joint_margin_rad']))
    R = asu.robot(th)                                              # scratch URDF medicine_angled_<theta>.urdf (rpy 0 theta 0)
    cab = rk.Cabinet()
    shelf, box, which = ps.TARGETS[tn]
    tg = cab.pick(shelf, box, which)
    pull = rk.PULL_OUT
    W = rk.World(cab, shelf, tg, d, lat)
    seqs = pk.build_all(W, 'front', pull)
    ev = (asu.RRTEvaluator if a.coarse else StrictRRTEvaluator)(R, W, lift, sl, sr)
    ev.left_only = True
    r = ev.evaluate(seqs, record=True)
    assert r['ok'], r['reason']
    plan = dict(target=tn, mode='front', shelf=shelf, box=box, which=which, carton=tg['name'], pull_m=pull, yaw180=False, d=d, lat=lat, lift=lift, slider_left=sl, slider_right=sr,
                cabinet_to_world=dict(R=W.R.tolist(), t=W.t.tolist()), stage_variant=r['stage_variant'], arms={},
                scales=dict(cart=[ep.VEL_SCALE_CART, ep.ACC_SCALE_CART], joint=[ep.VEL_SCALE_JOINT, ep.ACC_SCALE_JOINT]),
                concept=dict(theta_deg=th, urdf=str(asu.make_urdf(th)), left_only=True, evaluator=('angled_suction_study.RRTEvaluator (RRT-connect seed 5, budget 350)' if a.coarse else 'export_plan_ang40.StrictRRTEvaluator (RRT-connect seed 5, edges/path at 0.02 rad, budget 1500)')))
    segs = {s.name: s for s in r['left_seq']}
    q = np.zeros(6)
    out = []
    recheck = dict(n_waypoints=0, violations=[], min_slack_mm={})
    for tr in r['left']['traj']:
        sg = segs[tr['name']]
        qs = np.asarray(tr['q'])
        if sg.kind == 'cart' and sg.speed > 0:
            tot = float(np.linalg.norm(sg.T1[:3, 3] - sg.T0[:3, 3]))
            t = ep.time_param(q, qs, np.full(len(qs), tot / len(qs)), sg.speed, ep.VEL_SCALE_CART, ep.ACC_SCALE_CART)
        elif sg.kind == 'cart':
            t = np.zeros(1); qs = qs[-1:]
        else:
            t = ep.time_param(q, qs, None, 0.0, ep.VEL_SCALE_JOINT, ep.ACC_SCALE_JOINT)
        out.append(dict(name=tr['name'], kind=sg.kind, speed=sg.speed, fingers=tr['fingers'], q0=q.tolist(), q=qs.tolist(), t=t.tolist(), duration=float(t[-1]) if len(t) else 0.0))
        # independent re-check of every exported waypoint (incl. the RRT transit) and of the straight-line joint interpolation between them (0.02 rad steps)
        full_q, full_c = np.asarray(tr['q']), np.asarray(tr['carton'])          # all samples of the planner (not the 'cart speed 0' reduction above)
        pts = [q] + [np.asarray(x) for x in full_q]
        cart = [full_c[0]] + list(full_c)
        for j, (qa, qb) in enumerate(zip(pts[:-1], pts[1:])):
            k = max(1, int(np.ceil(np.max(np.abs(qb - qa)) / 0.02)))
            for i in range(1, k + 1):
                qi = qa + (qb - qa) * (i / k)
                clr = ev.clearances('left', qi, tr['fingers'], np.zeros(6), 0.024, float(cart[j + 1]))
                recheck['n_waypoints'] += 1
                for key, v in clr.items():
                    lim = asu.LIM.get(key)
                    if lim is None:
                        continue
                    sl_mm = (v - lim) * 1000
                    m = recheck['min_slack_mm'].get(f"{tr['name']}|{key}")
                    recheck['min_slack_mm'][f"{tr['name']}|{key}"] = sl_mm if m is None else min(m, sl_mm)
                bad = ev.check(clr)
                if bad:
                    recheck['violations'].append((tr['name'], str(bad)))
        q = np.asarray(tr['q'])[-1]
    plan['arms']['left'] = out
    plan['arms']['right'] = []
    plan['clearance_planned_m'] = {f'left.{k}': round(v, 4) for k, v in r['left']['clr'].items()}
    plan['recheck'] = dict(n_checked=recheck['n_waypoints'], n_violations=len(recheck['violations']), violations=recheck['violations'][:10],
                           min_slack_mm_overall={k: round(min(v for kk, v in recheck['min_slack_mm'].items() if kk.endswith('|' + k)), 1) for k in asu.LIM if any(kk.endswith('|' + k) for kk in recheck['min_slack_mm'])})
    fn = HERE.parent / 'data' / 'plans' / f'front_{tn}_ang{th:g}.json'
    fn.write_text(json.dumps(plan))
    print(fn.name, {s['name']: round(s['duration'], 1) for s in out})
    print('segments / waypoints:', {s['name']: len(s['q']) for s in out})
    print('recheck:', json.dumps(plan['recheck']))


if __name__ == '__main__':
    main()
