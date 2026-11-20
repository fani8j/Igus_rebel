#!/usr/bin/env python3
"""T2 (shelf 2, accuforce) two-stop AMR pick with the REAL suction tool v7 (40 deg bend built into the printed body, cad/medical_box_tooling_v1/suction_tool_v7) on the left arm.

Stop 1: the LEFT arm presses, pulls the carton 100 mm out, releases, returns home (v7 left-feasible pose from tools/v7_reach_check.py).
Stop 2: the AMR re-parks; the RIGHT gripper clamps the pulled-out carton, extracts it 182 mm straight and the robot lift joint raises it 50 mm (stop-2 pose of tools/t2_two_stop.py,
re-verified with the v7 URDF, left arm at home carrying the v7 tool).
Libraries (unmodified): t2_two_stop.py (eval_cell, amr_check, tolerance, return_transit), export_plan_ang40.py (strict RRT evaluator), v7_reach_check.py (v7 robot), t2_extract_study.py, parking*.py.
The v7 robot (scratch URDF /home/farhan/.cache_medicine_scratch/medicine_v7.urdf) replaces the 40 deg scratch robot by patching t2_extract_study.robot40.  The collision-point sampling of
tools/robot_kin.py draws RANDOM hull samples (unseeded): this script seeds numpy and builds all collision points of the robot BEFORE forking the pool, so every worker uses the same samples.

  nice -n 19 python3 tools/t2_two_stop_v7.py stop1 [--workers 4]                       # grid of v7 left-feasible stop-1 poses + parking-corner tolerance of the best ones
  nice -n 19 python3 tools/t2_two_stop_v7.py plan --stop1 d,lat,lift,sl [--workers 4]  # full plan -> data/plans/front_T2_v7_2stop.json, tests/results/t2_two_stop_v7.{json,md}
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import copy
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parking as pk  # noqa: E402
import parking_study as ps  # noqa: E402
import robot_kin as rk  # noqa: E402
import angled_suction_study as asu  # noqa: E402
import export_plan as ep  # noqa: E402
import export_plan_ang40 as ex40  # noqa: E402
import t2_extract_study as tx  # noqa: E402
import t2_two_stop as t2  # noqa: E402
import v7_reach_check as v7  # noqa: E402

OUT = HERE.parent / 'tests' / 'results'
PLANS = HERE.parent / 'data' / 'plans'
JSON = OUT / 't2_two_stop_v7.json'
MD = OUT / 't2_two_stop_v7.md'
PLAN_FILE = PLANS / 'front_T2_v7_2stop.json'
SL_HOME, SR_HOME = t2.SL_HOME, t2.SR_HOME
STOP2 = dict(d=0.453, lat=0.04, lift=-0.6235, sl=SL_HOME, sr=0.105, roll=0.0)       # stop 2 of tools/t2_two_stop.py (data/plans/front_T2_ang40_2stop.json)
D_EXTRACT = 0.182
HOME = np.zeros(6)
LIM = t2.LIM
BOXES_L = [(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.5), (10, 1.0), (15, 1.0), (20, 1.5)]
_STATE = {}


def setup():
    """v7 robot with deterministic collision points (all links sampled in the parent before the pool forks)"""
    if 'R' not in _STATE:
        np.random.seed(11)
        R = v7.robot()
        for l in R.link:
            R.col_points(l)
        tx.robot40 = lambda theta: R
        _STATE['R'] = R
    return _STATE['R']


def save(d):
    JSON.write_text(json.dumps(d, indent=1, default=float))


def load():
    return json.load(open(JSON)) if JSON.exists() else {}


# ====================================================================== left arm (stop 1)
def left_job(a):
    pose, dx, dy, dyaw = a
    R = setup()
    cab = rk.Cabinet()
    shelf, box, which = ps.TARGETS['T2']
    tg = cab.pick(shelf, box, which)
    W = rk.World(cab, shelf, tg, pose['d'], pose['lat'], dx, dy, dyaw)
    seqs = pk.build_all(W, 'front', rk.PULL_OUT)
    ev = ex40.StrictRRTEvaluator(R, W, pose['lift'], pose['sl'], SR_HOME)
    ev.left_only = True
    try:
        r = ev.evaluate(seqs, record=False)
    except Exception as ex:  # noqa: BLE001
        return dict(pose=pose, dx=dx, dy=dy, dyaw=dyaw, ok=False, why=f'error {ex}'[:120])
    if not r['ok']:
        return dict(pose=pose, dx=dx, dy=dy, dyaw=dyaw, ok=False, why=str(r.get('reason'))[:120])
    return dict(pose=pose, dx=dx, dy=dy, dyaw=dyaw, ok=True, jm_deg=math.degrees(r['left']['jmargin']), clr_mm={k: round(v * 1000, 1) for k, v in r['left']['clr'].items()},
                slack_mm=round(min((v - LIM[k]) * 1000 for k, v in r['left']['clr'].items() if k in LIM), 1))


def left_tolerance(pool, pose, boxes=BOXES_L):
    out = {}
    for mm, deg in boxes:
        jobs = [(pose, sx * mm / 1000, sy * mm / 1000, sw * deg) for sx in (-1, 1) for sy in (-1, 1) for sw in (-1, 1)]
        rr = pool.map(left_job, jobs, chunksize=1)
        out[f'{mm}mm_{deg}deg'] = dict(mm=mm, deg=deg, n_pass=sum(r['ok'] for r in rr), all_pass=all(r['ok'] for r in rr),
                                       min_jm_deg=min((r['jm_deg'] for r in rr if r['ok']), default=None), failures=[(r['dx'], r['dy'], r['dyaw'], r['why'][:80]) for r in rr if not r['ok']][:4])
    return out


def stop1_cmd(a):
    setup()
    t0 = time.time()
    grid = [dict(d=d, lat=lat, lift=lift, sl=sl) for d in (0.38, 0.39, 0.40, 0.41) for lat in (0.04, 0.08, 0.12) for lift in (-0.6235, -0.60) for sl in (-0.03, -0.06, -0.09)]
    with mp.Pool(min(4, a.workers)) as pool:
        res = pool.map(left_job, [(p, 0.0, 0.0, 0.0) for p in grid], chunksize=1)
        ok = [r for r in res if r['ok']]
        print('grid', len(grid), 'ok', len(ok), round(time.time() - t0), 's', flush=True)
        ok.sort(key=lambda r: -r['jm_deg'])
        named = [dict(d=0.40, lat=0.08, lift=-0.6235, sl=-0.06), dict(d=0.38, lat=0.08, lift=-0.60, sl=-0.06)]
        cands = named + [r['pose'] for r in ok[:4] if r['pose'] not in named]
        tol = {}
        for p in cands:
            k = f"d{p['d']:.3f}_lat{p['lat']:.3f}_lift{p['lift']:.4f}_sl{p['sl']:.3f}"
            tol[k] = dict(pose=p, tolerance=left_tolerance(pool, p))
            print(k, {b: v['n_pass'] for b, v in tol[k]['tolerance'].items()}, flush=True)
    d = load()
    d['stop1_grid'] = res
    d['stop1_tolerance'] = tol
    save(d)


# ====================================================================== plan export
def export_left(R, pose):
    """left (suction) sequence at stop 1 with the v7 URDF: strict RRT transits (edges / path 0.02 rad), every exported waypoint and the joint interpolation between them re-checked at <= 0.02 rad"""
    cab = rk.Cabinet()
    shelf, box, which = ps.TARGETS['T2']
    tg = cab.pick(shelf, box, which)
    W = rk.World(cab, shelf, tg, pose['d'], pose['lat'])
    seqs = pk.build_all(W, 'front', rk.PULL_OUT)
    ev = ex40.StrictRRTEvaluator(R, W, pose['lift'], pose['sl'], SR_HOME)
    ev.left_only = True
    r = ev.evaluate(seqs, record=True)
    assert r['ok'], r['reason']
    plan = dict(target='T2', mode='front', shelf=shelf, box=box, which=which, carton=tg['name'], pull_m=rk.PULL_OUT, yaw180=False, d=pose['d'], lat=pose['lat'], lift=pose['lift'],
                slider_left=pose['sl'], slider_right=SR_HOME, cabinet_to_world=dict(R=W.R.tolist(), t=W.t.tolist()), stage_variant=r['stage_variant'], arms={},
                scales=dict(cart=[ep.VEL_SCALE_CART, ep.ACC_SCALE_CART], joint=[ep.VEL_SCALE_JOINT, ep.ACC_SCALE_JOINT]))
    segs = {s.name: s for s in r['left_seq']}
    q = np.zeros(6)
    out = []
    rc = dict(n=0, viol=[], min_slack={}, max_cart_step_mm=0.0, max_joint_step=0.0, jm_deg=99.0)
    for tr in r['left']['traj']:
        sg = segs[tr['name']]
        qs = np.asarray(tr['q'])
        if sg.kind == 'cart' and sg.speed > 0:
            tot = float(np.linalg.norm(sg.T1[:3, 3] - sg.T0[:3, 3]))
            t = ep.time_param(q, qs, np.full(len(qs), tot / len(qs)), sg.speed, ep.VEL_SCALE_CART, ep.ACC_SCALE_CART)
        elif sg.kind == 'cart':
            t = np.zeros(1)
            qs = qs[-1:]
        else:
            t = ep.time_param(q, qs, None, 0.0, ep.VEL_SCALE_JOINT, ep.ACC_SCALE_JOINT)
        out.append(dict(name=tr['name'], kind=sg.kind, speed=sg.speed, fingers=tr['fingers'], q0=q.tolist(), q=qs.tolist(), t=t.tolist(), duration=float(t[-1]) if len(t) else 0.0))
        full_q, full_c = np.asarray(tr['q']), np.asarray(tr['carton'])
        pts = [q] + [np.asarray(x) for x in full_q]
        cart = [full_c[0]] + list(full_c)
        prevp = R.fk_tcp('left', q)[:3, 3]
        for j, (qa, qb) in enumerate(zip(pts[:-1], pts[1:])):
            rc['max_joint_step'] = max(rc['max_joint_step'], float(np.max(np.abs(qb - qa))))
            if sg.kind == 'cart':
                pn = R.fk_tcp('left', qb)[:3, 3]
                rc['max_cart_step_mm'] = max(rc['max_cart_step_mm'], float(np.linalg.norm(pn - prevp) * 1000))
                prevp = pn
            k = max(1, int(math.ceil(np.max(np.abs(qb - qa)) / 0.02)))
            for i in range(1, k + 1):
                qi = qa + (qb - qa) * (i / k)
                clr = ev.clearances('left', qi, tr['fingers'], np.zeros(6), 0.024, float(cart[j + 1]))
                rc['n'] += 1
                rc['jm_deg'] = min(rc['jm_deg'], math.degrees(float(np.min(np.minimum(qi - R.qmin['left'], R.qmax['left'] - qi)))))
                for key, v in clr.items():
                    if key in LIM:
                        rc['min_slack'][key] = min(rc['min_slack'].get(key, 1e9), (v - LIM[key]) * 1000)
                bad = ev.check(clr)
                if bad:
                    rc['viol'].append((tr['name'], str(bad)))
        q = np.asarray(tr['q'])[-1]
    plan['arms']['left'] = out
    plan['arms']['right'] = []
    plan['clearance_planned_m'] = {f'left.{k}': round(v, 4) for k, v in r['left']['clr'].items()}
    plan['recheck'] = dict(n_checked=rc['n'], n_violations=len(rc['viol']), violations=rc['viol'][:10], min_slack_mm_overall={k: round(v, 1) for k, v in rc['min_slack'].items()},
                           max_joint_step_rad_between_waypoints=round(rc['max_joint_step'], 4), max_tcp_step_mm_between_cart_waypoints=round(rc['max_cart_step_mm'], 2), min_joint_margin_deg_dense=round(rc['jm_deg'], 2))
    plan['left_jmargin_deg'] = math.degrees(r['left']['jmargin'])
    return plan


def export_right(cell, D, rec):
    ctx = t2.get_ctx(cell['d'], cell['lat'], cell['sl'])
    out = []
    q = HOME.copy()
    segs = {s.name: s for s in rec['approach_segs']}
    for tr in rec['approach_traj']:
        sg = segs[tr['name']]
        qs = np.asarray(tr['q'])
        ds = None
        if sg.kind == 'cart' and sg.speed > 0:
            tot = float(np.linalg.norm(sg.T1[:3, 3] - sg.T0[:3, 3]))
            ds = np.full(len(qs), tot / len(qs))
        out.append(t2.seg_dict(tr['name'], sg.kind, sg.speed, tr['fingers'], q, qs, ds))
        q = np.asarray(tr['q'])[-1]
    states, qs_all, keys = rec['extract_states'], rec['extract_qs'], rec['extract_keys']
    idx, legs = 1, []
    for li in range(1, len(keys)):
        k0, k1 = keys[li - 1], keys[li]
        n = tx.nsteps(k0['p'], k0['R'], k1['p'], k1['R'], k0['lift'], k1['lift'], k0['sr'], k1['sr'])
        legs.append((idx, idx + n))
        idx += n
    ext_idx = (legs[0][0], legs[-2][1]) if len(legs) > 1 else (legs[0][0], legs[0][1])
    lift_idx = legs[-1]
    q4 = np.array(qs_all[ext_idx[0]:ext_idx[1]])
    q5 = np.array(qs_all[lift_idx[0]:lift_idx[1]])
    p4 = np.array([s[0] for s in states[ext_idx[0] - 1:ext_idx[1]]])
    ds4 = np.linalg.norm(np.diff(p4, axis=0), axis=1)
    out.append(t2.seg_dict('R4 extract', 'cart', pk.SPEEDS['extract'], ctx.fing_closed, q, q4, ds4))
    q5c = np.asarray(q4[-1])
    lift_T = 3.0
    out.append(dict(name='R5 lift 50 mm', kind='cart', speed=pk.SPEEDS['lift'], fingers=ctx.fing_closed, q0=[float(x) for x in q5c], q=[[float(x) for x in q5c]], t=[lift_T], duration=lift_T,
                    lift_from=float(cell['lift']), lift_to=float(cell['lift'] + t2.LIFT_STEP), note='the 50 mm lift is made by the robot lift joint; the arm joints stay at the extract end values'))
    return out, dict(max_joint_dev_lift_leg_rad=float(np.max(np.abs(q5 - q5c))) if len(q5) else None)


# ====================================================================== dense stand clearance (deterministic, independent of the planner's 1500-point samples)
class DenseRobot(rk.Robot):
    """collision points sampled at `sp` m on the hull SURFACE (mesh=False, same shape as the planner model) or on the real mesh surface (mesh=True); no thinning"""
    sp = 0.003
    mesh = False

    def col_points(self, link):
        if link in self._col:
            return self._col[link]
        import trimesh
        pts = []
        for c in self.link[link].collisions:
            T = rk.Tmat(rk.rpy_R(*c.origin.rpy), c.origin.xyz) if c.origin is not None else np.eye(4)
            g = c.geometry
            nm = type(g).__name__
            if nm == 'Box':
                m = trimesh.creation.box(extents=list(g.size))
                P = np.vstack([m.vertices, m.sample(max(60, int(m.area / self.sp ** 2)))])
            elif nm == 'Cylinder':
                m = trimesh.creation.cylinder(radius=g.radius, height=g.length, sections=48)
                P = np.vstack([m.vertices, m.sample(max(60, int(m.area / self.sp ** 2)))])
            else:
                fn = g.filename
                if fn.startswith('file://'):
                    m = trimesh.load(fn[len('file://'):], force='mesh')
                else:
                    pk_, rel = fn[len('package://'):].split('/', 1)
                    m = trimesh.load(str(rk.PKG[pk_] / rel), force='mesh')
                sc = getattr(g, 'scale', None)
                V = np.asarray(m.vertices, float) * (np.asarray(sc, float) if sc is not None else 1.0)
                mm = trimesh.Trimesh(V, m.faces, process=False)
                s = mm if self.mesh else mm.convex_hull
                P = np.vstack([np.asarray(s.vertices), s.sample(max(60, int(s.area / self.sp ** 2)))])
            pts.append(P @ T[:3, :3].T + T[:3, 3])
        self._col[link] = np.vstack(pts) if pts else np.zeros((0, 3))
        return self._col[link]


SKIP_BASE = ('base_link', 'motor1', 'link1')              # the planner skips the first quarter of the arm points = these three links (attached to the slider / stand)


def dense_arm_stand(Rd, arm, samples, sl, sr):
    """samples: iterable of (q6, lift, fingers); min distance of arm links (without the 3 base links) + tool to the stand / lift / sliders / camera boom points [m] (no thinning)"""
    al, tl = Rd.groups(arm)
    best, where = 9.9, None
    cache = {}
    for n, (q, lift, fingers) in enumerate(samples):
        key = round(lift, 5)
        if key not in cache:
            st = Rd.static_points(lift, sl, sr)['stand']
            cache = {key: cKDTree(st)}
        tree = cache[key]
        qd = dict(zip(Rd.arm_joints[arm], q))
        if fingers is not None:
            qd['arm_right_finger_left_joint'] = fingers
            qd['arm_right_finger_right_joint'] = fingers
        T = Rd.subtree(f'arm_{arm}_base_link', Rd.arm_base(arm, lift, sl if arm == 'left' else sr), qd)
        links = [l for l in al if not any(l.endswith(s) for s in SKIP_BASE)] + tl
        P = np.vstack([Rd.col_points(l) @ T[l][:3, :3].T + T[l][:3, 3] for l in links if len(Rd.col_points(l))])
        d = float(tree.query(P, distance_upper_bound=0.2)[0].min())
        if d < best:
            best, where = d, n
    return best, where


def densify(q0, traj_q, step=0.02):
    out, q = [], np.asarray(q0)
    for x in traj_q:
        x = np.asarray(x)
        k = max(1, int(math.ceil(np.max(np.abs(x - q)) / step)))
        out += [q + (x - q) * (i / k) for i in range(1, k + 1)]
        q = x
    return out


def dense_stand_report(plan, cell, rec):
    """re-measure robot_stand along the whole exported plan with dense point sets (hull model and real mesh surface); the planner rule is 15 mm"""
    res = {}
    for label, mesh in (('hull_3mm', False), ('mesh_3mm', True)):
        Rd = DenseRobot(urdf_path=v7.V7_URDF)
        Rd.mesh = mesh
        left, right = [], []
        q = HOME
        for s in plan['arms']['left']:
            if s['kind'] == 'cart' and s['speed'] == 0:
                continue
            qs = [np.asarray(x) for x in s['q']]
            left += [(x, plan['lift'], None) for x in densify(q, qs)]
            q = qs[-1]
        # NOTE: the exported cart-speed-0 segments keep only the last waypoint; the planner's own per-sample check covers them
        bl, wl = dense_arm_stand(Rd, 'left', left, plan['slider_left'], SR_HOME)
        q = HOME
        ap = rec['approach_traj']
        for tr in ap:
            qs = [np.asarray(x) for x in tr['q']]
            right += [(x, cell['lift'], tr['fingers']) for x in densify(q, qs)]
            q = qs[-1]
        for qx, st in zip(rec['extract_qs'], rec['extract_states']):
            right.append((np.asarray(qx), st[2], _fing_closed()))
        # return home is not included here (the held-carton return transit has its own check)
        br, wr = dense_arm_stand(Rd, 'right', right, cell['sl'], cell['sr'])
        res[label] = dict(left_stop1_min_mm=round(bl * 1000, 1), left_samples=len(left), right_stop2_min_mm=round(br * 1000, 1), right_samples=len(right), rule_mm=15.0)
        print('dense stand', label, res[label], flush=True)
    return res


def _fing_closed():
    c = t2.get_ctx(STOP2['d'], STOP2['lat'], STOP2['sl'])
    return c.fing_closed


# ====================================================================== plan
def plan_cmd(a):
    t0 = time.time()
    R = setup()
    cab = rk.Cabinet()
    d1, lat1, lift1, sl1 = [float(x) for x in a.stop1.split(',')]
    pose1 = dict(d=d1, lat=lat1, lift=lift1, sl=sl1)
    cell, D = dict(STOP2), D_EXTRACT
    data = load()
    data['plan_cmd'] = ' '.join(sys.argv)
    data['stop1'] = dict(pose1, sr=SR_HOME)
    data['stop2'] = dict(cell, D=D)
    left_plan = export_left(R, pose1)
    print('left plan', {s['name']: round(s['duration'], 1) for s in left_plan['arms']['left']}, 'recheck', json.dumps(left_plan['recheck']), flush=True)
    data['left'] = dict(jm_deg=left_plan['left_jmargin_deg'], clearance_planned_mm={k: round(v * 1000, 1) for k, v in left_plan['clearance_planned_m'].items()}, recheck=left_plan['recheck'])
    save(data)
    assert left_plan['recheck']['n_violations'] == 0, left_plan['recheck']['violations']
    with mp.Pool(min(4, a.workers)) as pool:
        rec = t2.eval_cell(cell, D, record=True)
        print('stop-2 right sequence ok', rec.get('ok'), rec.get('jm_deg'), rec.get('extract_worst_slack_mm'), rec.get('extract_worst_rule'), flush=True)
        if not rec.get('ok'):
            data['stop2_eval'] = dict(ok=False, why=rec.get('why_all'))
            save(data)
            raise SystemExit('stop 2 fails with v7: ' + str(rec.get('why_all')))
        data['stop2_eval'] = {k: v for k, v in rec.items() if k in ('ok', 'jm_deg', 'jm_approach_deg', 'jm_extract_deg', 'approach_clr_mm', 'approach_dense', 'extract_min_clr_mm', 'extract_worst_slack_mm', 'extract_worst_rule', 'branch_q_deg', 'stage', 'variant')}
        stop1d = dict(d=d1, lat=lat1, lift=lift1, sl=sl1, sr=SR_HOME)
        stop2d = dict(d=cell['d'], lat=cell['lat'], lift=cell['lift'], sl=cell['sl'], sr=cell['sr'])
        amrs = {o: t2.amr_check(R, cab, 'T2', stop1d, stop2d, o) for o in ('drive_then_slide', 'slide_then_drive')}
        print('AMR', {k: (v['ok'], v['min_clearance_mm'], round(v['distance_m'] * 1000, 1)) for k, v in amrs.items()}, flush=True)
        data['amr_move'] = amrs
        data['amr_move_vector_robot_frame_mm'] = dict(d_away_from_cabinet=round((cell['d'] - d1) * 1000, 1), lateral=round((cell['lat'] - lat1) * 1000, 1), dlift=round((cell['lift'] - lift1) * 1000, 1), dsl=round((cell['sl'] - sl1) * 1000, 1), dsr=round((cell['sr'] - SR_HOME) * 1000, 1))
        data['return_transit'] = t2.return_transit(cell, D, rec)
        print('return transit', data['return_transit'].get('ok'), data['return_transit'].get('why'), flush=True)
        save(data)
        tol2 = t2.tolerance(pool, cell, D, [(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.5)])
        data['stop2_tolerance'] = {k: dict(mm=v['mm'], deg=v['deg'], n_pass=v['n_pass'], all_pass=v['all_pass'], min_jm_deg=v['min_jm_deg'], failures=[(c['dx'], c['dy'], c['dyaw'], c['why']) for c in v['corners'] if not c['ok']][:4]) for k, v in tol2.items()}
        print('stop-2 tolerance', {k: v['n_pass'] for k, v in tol2.items()}, flush=True)
        data['stop1_tolerance_chosen'] = left_tolerance(pool, pose1)
        print('stop-1 tolerance', {k: v['n_pass'] for k, v in data['stop1_tolerance_chosen'].items()}, flush=True)
        save(data)
    right, extra = export_right(cell, D, rec)
    plan = copy.deepcopy(left_plan)
    plan['arms']['right'] = right
    Wb = rk.World(rk.Cabinet(), plan['shelf'], rk.Cabinet().pick(plan['shelf'], plan['box'], plan['which']), cell['d'], cell['lat'])
    plan['two_stop'] = dict(stop1=dict(d=d1, lat=lat1, lift=lift1, sl=sl1, sr=SR_HOME, cabinet_to_world=left_plan['cabinet_to_world']),
                            stop2=dict(d=cell['d'], lat=cell['lat'], lift=cell['lift'], slider_left=cell['sl'], slider_right=cell['sr'], roll_deg=0.0, extract_D_m=D, cabinet_to_world=dict(R=Wb.R.tolist(), t=Wb.t.tolist())),
                            amr_move=dict(distance_m=amrs['drive_then_slide']['distance_m'], speed_mps=t2.AMR_SPEED, order='drive_then_slide', slider_speed_mps=0.05, lift_speed_mps=0.1),
                            joint_margin_deg=dict(left=left_plan['left_jmargin_deg'], right=rec['jm_deg']),
                            tolerance_stop2={k: dict(all_pass=v['all_pass'], n_pass=v['n_pass']) for k, v in data['stop2_tolerance'].items()},
                            tolerance_stop1={k: dict(all_pass=v['all_pass'], n_pass=v['n_pass']) for k, v in data['stop1_tolerance_chosen'].items()})
    plan['clearance_planned_m_right'] = {f'right.{k}': round(v / 1000, 4) for k, v in rec['approach_clr_mm'].items()}
    plan['concept'] = dict(tool='suction_tool_v7 (real geometry, urdf /home/farhan/.cache_medicine_scratch/medicine_v7.urdf)', left_only=False, two_stop=True,
                           left_evaluator='export_plan_ang40.StrictRRTEvaluator on the v7 robot (RRT-connect seed 5, edges/path at 0.02 rad, budget 1500)',
                           right_evaluator='t2_two_stop.eval_cell (parking.Evaluator + strict RRT transit, tx.run_path with the held carton) on the v7 robot', urdf=str(v7.V7_URDF))
    PLAN_FILE.write_text(json.dumps(plan))
    print('wrote', PLAN_FILE, {s['name']: round(s['duration'], 1) for s in right}, flush=True)
    data['plan_file'] = str(PLAN_FILE)
    data['dense_stand'] = dense_stand_report(plan, cell, rec)
    data['elapsed_s'] = round(time.time() - t0)
    save(data)
    report()


def report():
    d = load()
    L = ['# T2 two-stop pick with suction tool v7 (kinematic plan, simulation only)', '',
         f"Generated by `tools/t2_two_stop_v7.py` ({time.strftime('%Y-%m-%d')}); raw data `tests/results/t2_two_stop_v7.json`; plan `data/plans/front_T2_v7_2stop.json`. Real v7 geometry (scratch URDF `medicine_v7.urdf`), "
         'same clearance rules as the repository (arm/cabinet/stock/stand >= 15 mm, tool vs neighbours >= 3 mm, tool-tool >= 10 mm), stand-in strict RRT (edges/path 0.02 rad) for the free-space transits; MoveIt not confirmed.', '']
    if 'stop1' in d:
        s1, s2 = d['stop1'], d['stop2']
        L += [f"* stop 1 (left suction): d {s1['d'] * 1000:.0f} mm, lat {s1['lat'] * 1000:.0f} mm, lift {s1['lift']:.4f}, slider L {s1['sl']:.3f}, slider R {s1['sr']:.4f}; left joint margin {d['left']['jm_deg']:.1f} deg",
              f"* stop 2 (right gripper): d {s2['d'] * 1000:.0f} mm, lat {s2['lat'] * 1000:.0f} mm, lift {s2['lift']:.4f}, slider L {s2['sl']:.4f}, slider R {s2['sr']:.3f}; D = {s2['D'] * 1000:.0f} mm straight extract + 50 mm lift; right joint margin {d['stop2_eval']['jm_deg']:.2f} deg, clamp IK q {d['stop2_eval']['branch_q_deg']}", '',
              f"* AMR move: {json.dumps(d['amr_move_vector_robot_frame_mm'])}; " + '; '.join(f"{k}: {v['distance_m'] * 1000:.1f} mm, {v['time_s']:.1f} s, min whole-robot clearance {v['min_clearance_mm']} mm ({'OK' if v['ok'] else 'FAIL'})" for k, v in d['amr_move'].items()),
              f"* left recheck: {json.dumps(d['left']['recheck'])}", f"* right stop-2 clearances: approach {json.dumps(d['stop2_eval']['approach_clr_mm'])}; extract {json.dumps(d['stop2_eval']['extract_min_clr_mm'])}; worst slack {d['stop2_eval']['extract_worst_slack_mm']} mm ({d['stop2_eval']['extract_worst_rule']})",
              f"* return transit (right, carton attached): {d['return_transit']}", f"* dense stand clearance: {json.dumps(d.get('dense_stand'))}", '', '## Parking tolerance (box +-mm x/y and +-deg yaw, 8 corners each, world rebuilt with the error, full re-plan with strict RRT)', '',
              '| box | stop 1 pass | stop 2 pass |', '|---|---|---|']
        t1, t2_ = d['stop1_tolerance_chosen'], d['stop2_tolerance']
        for k in t1:
            L.append(f"| {k} | {t1[k]['n_pass']}/8 | {t2_[k]['n_pass'] if k in t2_ else 'n/a'}{'/8' if k in t2_ else ''} |")
    if 'stop1_tolerance' in d:
        L += ['', '## Stop-1 candidates (corner passes per box, of 8)', '']
        for k, v in d['stop1_tolerance'].items():
            L.append(f"* {k}: " + ', '.join(f"{b} {x['n_pass']}" for b, x in v['tolerance'].items()))
    MD.write_text('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['stop1', 'plan', 'report'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--stop1', default='0.40,0.08,-0.6235,-0.06')
    a = ap.parse_args()
    os.nice(19)
    {'stop1': stop1_cmd, 'plan': plan_cmd, 'report': lambda _: report()}[a.cmd](a)


if __name__ == '__main__':
    main()
