#!/usr/bin/env python3
"""T2 (shelf 2, accuforce) two-stop AMR pick with the 40 deg suction adapter on the left arm.

Stop 1 (existing plan data/plans/front_T2_ang40.json): the LEFT arm presses, pulls the carton 100 mm out, releases, returns home.
The AMR then backs up to stop 2; there the RIGHT arm (gripper) clamps the pulled-out carton, extracts it and lifts it 50 mm.
This tool searches stop 2 (d, lat, lift, left slider, right slider, gripper roll, IK branch) for the right sequence on the carton as stop 1 leaves it (pulled out 100 mm, suction released,
left arm at home with its 40 deg tool).  Same clearance rules as tools/parking.py (arm/cabinet/stock/stand >= 15 mm, tool vs neighbours >= 3 mm, tool-tool >= 10 mm), plus the held-carton
rules of tools/t2_extract_study.py (carton vs cabinet/neighbours, stand, AMR, left arm+tool).  Kinematics + point-sampled collision model only (a screen; the Isaac replay confirms).

Pipeline
  search   IK-only prefilter (clamp -> end of phase A) over d x lat x lift x right slider x roll x IK branch, then the full phase-A path with all rules for the left slider values
  plan     best cell: approach R0..R3 (repository segment definitions, stage variants, strict RRT transit stand-in), clamp, extract (repository D = 240 mm or phase A 182 mm), lift 50 mm,
           every waypoint re-checked at <= 5 mm / 0.02 rad, return transit; AMR move stop 1 -> stop 2 (whole robot vs cabinet + pulled-out carton); +-20 mm / +-1.5 deg corner box and the largest
           passing tolerance box at stop 2; exports data/plans/front_T2_ang40_2stop.json
  report   tests/results/t2_two_stop.md from tests/results/t2_two_stop.json

  nice -n 19 python3 tools/t2_two_stop.py search [--workers 4]
  nice -n 19 python3 tools/t2_two_stop.py plan [--workers 4] [--cell d,lat,lift,sl,sr,roll,D]
  python3 tools/t2_two_stop.py report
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parking as pk  # noqa: E402
import parking_study as ps  # noqa: E402
import robot_kin as rk  # noqa: E402
import angled_suction_study as asu  # noqa: E402
import export_plan as ep  # noqa: E402
import export_plan_ang40 as ex40  # noqa: E402
import t2_extract_study as tx  # noqa: E402

OUT = HERE.parent / 'tests' / 'results'
PLANS = HERE.parent / 'data' / 'plans'
JSON = OUT / 't2_two_stop.json'
THETA = 40.0
SL_HOME, SR_HOME = -0.005973, 0.005973
STOP1 = dict(d=0.38, lat=0.12, lift=-0.6235, sl=SL_HOME, sr=SR_HOME)
JM_MIN_DEG = 3.0                 # task: >= 3 deg joint margin (the repository has no margin threshold, only reports min joint distance to the limits)
JM_ISAAC_MIN_DEG = 2.0
AMR_SPEED = 0.05                 # m/s straight back-up
HOME = np.zeros(6)
LIFT_STEP = float(os.environ.get('MEDBOX_LIFT_MM') or 50.0) / 1000.0        # final lift by the lift joint; shelf_sections_lib.set_target sets it per level (35 mm on level 6), MEDBOX_LIFT_MM overrides
LIM = tx.LIM


# ====================================================================== contexts (left slider is a free parameter here)
class Ctx2(tx.Ctx):
    """tx.Ctx with its own left-slider value and optional parking error (dx, dy, dyaw) of the world model"""

    def __init__(self, d, lat, sl, dx=0.0, dy=0.0, dyaw=0.0):
        self.sl = sl
        tx.SL = sl
        super().__init__(d, lat)
        if dx or dy or dyaw:
            self.W = rk.World(self.cab, self.shelf, self.tg, d, lat, dx, dy, dyaw)
            self.seq = pk.build_sequences(self.W, 'front', self.pull)
            self.by = {s.name.split(' ')[0]: s for s in self.seq['right']}
            self.fin_T = self.by['R3'].T0

    def ev(self, lift, sr):
        tx.SL = self.sl
        return super().ev(lift, sr)

    def pairs(self, q, lift, sr, k=4):
        tx.SL = self.sl
        return super().pairs(q, lift, sr, k)


_CTX = {}


def get_ctx(d, lat, sl, dx=0.0, dy=0.0, dyaw=0.0):
    k = (d, lat, sl, dx, dy, dyaw)
    if k not in _CTX:
        if len(_CTX) > 4:
            _CTX.clear()
        _CTX[k] = Ctx2(d, lat, sl, dx, dy, dyaw)
    tx.SL = sl
    return _CTX[k]


class RightEv(ex40.StrictRRTEvaluator):
    """strict RRT stand-in for the free-space transit (edges / path at 0.02 rad), used for the right arm"""


# ====================================================================== stage 1: search
LIFTS = [-0.6235, -0.6110, -0.5985, -0.5860]
SRS = [round(x, 3) for x in np.arange(0.0, 0.2601, 0.01)]
SLS = [SL_HOME, -0.03, -0.06, -0.09, -0.12, -0.16, -0.20, -0.26]
SEARCH_D = [round(x, 4) for x in np.arange(0.435, 0.4701, 0.005)]
SEARCH_LAT = [0.12, 0.08, 0.04, 0.0, -0.04]


def prefilter(args):
    """IK-only: clamp pose -> end of phase A, 19 samples, branch-flip rule; returns the cells with their joint margin (any left slider: IK does not depend on it)"""
    d, lat = args
    ctx = get_ctx(d, lat, SL_HOME)
    pA = ctx.p_fin_c + np.array([0, -ctx.sA, 0])
    out = []
    qlo, qhi = ctx.R.qmin['right'], ctx.R.qmax['right']
    for lift in LIFTS:
        for sr in SRS:
            for roll in tx.ROLLS:
                sols, Rc = tx.branches(ctx, lift, sr, roll)
                e = ctx.ev(lift, sr)
                for bi, q in enumerate(sols):
                    qq, jm, ok = q, float(np.min(np.minimum(q - qlo, qhi - q))), True
                    for i in range(1, 20):
                        p = ctx.p_fin_c + (pA - ctx.p_fin_c) * i / 19
                        qn = ctx.R.ik('right', e.Tb_inv['right'] @ ctx.tcp_world(p, Rc), qq)
                        if qn is None or np.max(np.abs(qn - qq)) > tx.JUMP:
                            ok = False
                            break
                        jm = min(jm, float(np.min(np.minimum(qn - qlo, qhi - qn))))
                        qq = qn
                    if ok:
                        out.append(dict(d=d, lat=lat, lift=lift, sr=sr, roll=roll, branch=bi, jm_deg=math.degrees(jm), q_deg=np.degrees(q).round(1).tolist()))
    return out


def phaseA_job(a):
    c, sl = a
    ctx = get_ctx(c['d'], c['lat'], sl)
    sols, Rc = tx.branches(ctx, c['lift'], c['sr'], c['roll'])
    q = sols[c['branch']]
    pA = ctx.p_fin_c + np.array([0, -ctx.sA, 0])
    keys = [tx.key(ctx, ctx.p_fin_c, Rc, c['lift'], c['sr'], 'A'), tx.key(ctx, pA, Rc, c['lift'], c['sr'], 'A')]
    pr = tx.run_path(ctx, q, keys, stop_on_fail=False)
    sl_ = tx.slack_of(pr['minclr']) if pr['minclr'] else {}
    ik_ok = 'no IK' not in pr['reason'] and 'branch flip' not in pr['reason']
    res = dict(c, sl=sl, ik_ok=ik_ok, worst_slack_mm=round(min(sl_.values()), 2) if sl_ else None, worst_rule=min(sl_, key=sl_.get) if sl_ else None,
               jm_path_deg=round(math.degrees(pr['jmargin']), 2), min_clr_mm={k: round(v * 1000, 1) for k, v in pr['minclr'].items()}, viol_mm={k: round(v * 1000, 1) for k, v in pr['viol'].items()})
    return res


def search(a):
    global SEARCH_D, SEARCH_LAT, LIFTS, SRS, SLS
    if a.tag != 'search':                                  # refinement: finer grid around the best region, stored under json key `a.tag`
        lo, hi, st = [float(x) for x in a.d_range.split(',')]
        SEARCH_D = [round(x, 5) for x in np.arange(lo, hi + 1e-9, st)]
        SEARCH_LAT = [float(x) for x in a.lats.split(',')]
        LIFTS = [float(x) for x in a.lifts.split(',')]
        SRS = [round(x, 5) for x in np.arange(0.0, 0.2601, a.sr_step)]
        SLS = [float(x) for x in a.sls.split(',')]
        tx.ROLLS = (0.0,)
    t0 = time.time()
    data = dict(meta=dict(cmd=' '.join(sys.argv), grid=dict(d=SEARCH_D, lat=SEARCH_LAT, lift=LIFTS, sr_step=float(SRS[1] - SRS[0]), sl=SLS, roll_deg=[round(math.degrees(r)) for r in tx.ROLLS]), jm_min_deg=JM_MIN_DEG,
                          note='phase A = straight pull of 182 mm from the clamp (carton rear end 12 mm in front of the shelf edge); all samples <= 5 mm; carton attached (tx.clr)'))
    with mp.Pool(min(4, a.workers)) as pool:
        pre = [c for r in pool.map(prefilter, [(d, lat) for d in SEARCH_D for lat in SEARCH_LAT], chunksize=1) for c in r]
        data['n_prefilter_cells'] = len(pre)
        print('prefilter cells', len(pre), round(time.time() - t0), 's', flush=True)
        pre = [c for c in pre if c['jm_deg'] >= JM_ISAAC_MIN_DEG - 1e-9]
        jobs = [(c, sl) for c in pre for sl in SLS]
        print('phase A jobs', len(jobs), flush=True)
        res = pool.map(phaseA_job, jobs, chunksize=4)
    data['phaseA'] = res
    ok = [r for r in res if r['ik_ok'] and r['worst_slack_mm'] is not None]
    ok.sort(key=lambda r: -r['worst_slack_mm'])
    data['top'] = ok[:60]
    data['elapsed_s'] = round(time.time() - t0)
    JSON.parent.mkdir(exist_ok=True)
    old = json.load(open(JSON)) if JSON.exists() else {}
    old[a.tag] = data
    JSON.write_text(json.dumps(old, indent=1, default=float))
    print('written', JSON, data['elapsed_s'], 's')
    for r in ok[:15]:
        print(r['d'], r['lat'], r['lift'], 'sl', r['sl'], 'sr', r['sr'], 'roll', round(math.degrees(r['roll'])), 'b', r['branch'], 'jm', r['jm_deg'] if 'jm_deg' in r else '', r['jm_path_deg'],
              'slack', r['worst_slack_mm'], r['worst_rule'], 'stand', r['min_clr_mm'].get('robot_stand'))


# ====================================================================== stage 2: complete right sequence at one cell
def Rz_t(a):
    return tx.Rz_tool(a)


def right_segs(ctx, roll, D, stage_y, stage_up):
    """repository front right sequence R0..R5 (parking.build_sequences) with the gripper rolled by `roll` about its approach axis and the straight extract shortened/lengthened to D"""
    seq = pk.build_sequences(ctx.W, 'front', ctx.pull, stage_y=stage_y, stage_up=stage_up)
    segs = []
    Rr = Rz_t(roll)
    D0 = seq['info']['D']
    delta = ctx.W.R @ np.array([0.0, D0 - D, 0.0])
    for s in seq['right']:
        s2 = copy.copy(s)
        for nm in ('T0', 'T1'):
            T = getattr(s2, nm)
            if T is not None:
                T = T.copy()
                T[:3, :3] = T[:3, :3] @ Rr
                setattr(s2, nm, T)
        if s2.name.startswith('R4'):
            s2.T1[:3, 3] += delta
            s2.carton = (ctx.pull, ctx.pull + D)
        elif s2.name.startswith('R5'):
            s2.T0[:3, 3] += delta
            s2.T1[:3, 3] += delta
            s2.carton = (ctx.pull + D, ctx.pull + D)
        segs.append(s2)
    return segs


def dense_recheck(ev, arm, traj, q_start, other_q, jstep=0.02):
    """every sample of every planned segment AND the joint-space interpolation between samples at <= jstep rad; returns (n_checked, violations, min slack mm per rule, min jm deg)"""
    n, viol, ms = 0, [], {}
    q = q_start
    for tr in traj:
        pts = [q] + [np.asarray(x) for x in tr['q']]
        cart = [tr['carton'][0]] + list(tr['carton'])
        for j, (qa, qb) in enumerate(zip(pts[:-1], pts[1:])):
            k = max(1, int(math.ceil(np.max(np.abs(qb - qa)) / jstep)))
            for i in range(1, k + 1):
                qi = qa + (qb - qa) * (i / k)
                c = ev.clearances(arm, qi, tr['fingers'], other_q, 0.024, float(cart[j + 1]))
                n += 1
                for key_, v in c.items():
                    if key_ in LIM:
                        s = (v - LIM[key_]) * 1000
                        ms[key_] = min(ms.get(key_, 1e9), s)
                bad = ev.check(c)
                if bad:
                    viol.append((tr['name'], str(bad)))
        q = np.asarray(tr['q'])[-1]
    return n, viol, ms


def eval_cell(cell, D, record=True, strict_rrt=True, stage_variants=None, fine=False):
    """complete evaluation of the right sequence at one stop-2 cell; returns dict(ok, reason, ...).
    Every IK branch of the stage pose is a candidate: its R1/R2 continuation gives the clamp branch; the extract + lift is checked first (cheap), then the full approach R0..R3 (strict RRT transit)
    and the dense recheck; the passing branch with the largest joint margin is returned."""
    d, lat, lift, sl, sr, roll = cell['d'], cell['lat'], cell['lift'], cell['sl'], cell['sr'], cell['roll']
    ctx = get_ctx(d, lat, sl, cell.get('dx', 0.0), cell.get('dy', 0.0), cell.get('dyaw', 0.0))
    ev = (RightEv if strict_rrt else pk.Evaluator)(ctx.R, ctx.W, lift, sl, sr)
    why, found, last = [], [], None
    Rc = ctx.R_fin_c @ Rz_t(roll)
    pf = ctx.p_fin_c
    pA = pf + np.array([0, -ctx.sA, 0])
    pE = pf + np.array([0, -D, 0])
    keys = [tx.key(ctx, pf, Rc, lift, sr, 'A')]
    if D <= ctx.sA + 1e-9:
        keys += [tx.key(ctx, pE, Rc, lift, sr, 'A')]
    else:
        keys += [tx.key(ctx, pA, Rc, lift, sr, 'A'), tx.key(ctx, pE, Rc, lift, sr, 'B')]
    keys += [tx.key(ctx, pE + np.array([0, 0, LIFT_STEP]), Rc, lift + LIFT_STEP, sr, 'B')]       # R5 'lift 50 mm' by the robot LIFT joint: the arm joints stay constant (the arm itself has no joint margin left for +50 mm)
    for vi, (sy, su) in enumerate(stage_variants or pk.STAGE_VARIANTS):
        segs = right_segs(ctx, roll, D, sy, su)
        sols = ev.ik_all('right', segs[0].T1, pk.SEEDS)
        if not sols:
            why.append(f'v{vi}: no IK at the stage pose')
            continue
        for bi, q1 in enumerate(sols):
            q, ok = q1, True
            for sg in segs[1:3]:
                qs_, ok, w_, mj = ev.ik_path('right', sg.T0, sg.T1, q)
                if not ok:
                    break
                q = qs_[-1]
            if not ok:
                why.append(f'v{vi}b{bi}: R1/R2 {w_}')
                continue
            q_cl = q
            pr = tx.run_path(ctx, q_cl, keys, fine=fine, stop_on_fail=False)
            ik_ok = 'no IK' not in pr['reason'] and 'branch flip' not in pr['reason']
            sl_ = tx.slack_of(pr['minclr']) if pr['minclr'] else {}
            if not (pr['ok'] and not pr['viol'] and ik_ok):
                why.append(f'v{vi}b{bi}: extract {(", ".join(f"{k} {v * 1000:.1f}mm" for k, v in pr["viol"].items()) or pr["reason"])[:90]}')
                continue
            seg2 = copy.copy(segs[0])
            seg2.q_end = q1
            r = ev._run_arm([seg2] + list(segs[1:4]), 'right', HOME, 0.024, True, True)
            if not r['ok']:
                why.append(f'v{vi}b{bi}: approach {r["reason"][:90]}')
                continue
            n_chk, viol, ms = dense_recheck(ev, 'right', r['traj'], HOME, HOME)
            if viol:
                why.append(f'v{vi}b{bi}: dense recheck {viol[0]}')
                continue
            jm = min(r['jmargin'], pr['jmargin'])
            rec = dict(ok=True, variant=vi, stage_branch=bi, stage=(sy, su), why_not='', jm_deg=math.degrees(jm), jm_approach_deg=math.degrees(r['jmargin']), jm_extract_deg=math.degrees(pr['jmargin']),
                       approach_clr_mm={k: round(v * 1000, 1) for k, v in r['clr'].items()}, approach_dense=dict(n=n_chk, min_slack_mm={k: round(v, 1) for k, v in ms.items()}),
                       extract_min_clr_mm={k: round(v * 1000, 1) for k, v in pr['minclr'].items()}, extract_worst_slack_mm=round(min(sl_.values()), 2) if sl_ else None,
                       extract_worst_rule=min(sl_, key=sl_.get) if sl_ else None, extract_n=len(pr['qs']), branch_q_deg=np.degrees(q_cl).round(1).tolist(), D=D)
            if record:
                rec['approach_traj'] = r['traj']
                rec['approach_segs'] = segs[:4]
                rec['extract_qs'] = pr['qs']
                rec['extract_keys'] = keys
                rec['extract_states'] = pr['states']
            found.append(rec)
            if rec['jm_deg'] >= JM_MIN_DEG:
                return rec
    if found:
        return max(found, key=lambda x: x['jm_deg'])
    return dict(ok=False, why_all=why[-12:], why_not=why[-1] if why else '')


# ====================================================================== AMR move
def amr_states(stop1, stop2, speed=AMR_SPEED, step=0.005, order='drive_then_slide'):
    """list of (d, lat, lift, sl, sr, label) along the move: drive straight from stop 1 to stop 2 (robot-frame x/y in a straight line, heading fixed), then lift/sliders to the stop-2 values;
    order='slide_then_drive' = the reverse (checked too)"""
    dd, dl = stop2['d'] - stop1['d'], stop2['lat'] - stop1['lat']
    dist = math.hypot(dd, dl)
    n = max(1, int(math.ceil(dist / step)))
    ns = max(1, int(math.ceil(max(abs(stop2['lift'] - stop1['lift']), abs(stop2['sl'] - stop1['sl']), abs(stop2['sr'] - stop1['sr'])) / step)))
    drive = [(stop1['d'] + dd * i / n, stop1['lat'] + dl * i / n, stop1['lift'], stop1['sl'], stop1['sr'], 'drive') for i in range(n + 1)]
    slide = [(stop2['d'], stop2['lat'], stop1['lift'] + (stop2['lift'] - stop1['lift']) * i / ns, stop1['sl'] + (stop2['sl'] - stop1['sl']) * i / ns,
              stop1['sr'] + (stop2['sr'] - stop1['sr']) * i / ns, 'slide') for i in range(ns + 1)]
    if order == 'drive_then_slide':
        return drive + slide, dist, dist * math.pi / (2 * speed)
    slide1 = [(stop1['d'], stop1['lat'], stop1['lift'] + (stop2['lift'] - stop1['lift']) * i / ns, stop1['sl'] + (stop2['sl'] - stop1['sl']) * i / ns,
               stop1['sr'] + (stop2['sr'] - stop1['sr']) * i / ns, 'slide') for i in range(ns + 1)]
    drive2 = [(stop1['d'] + dd * i / n, stop1['lat'] + dl * i / n, stop2['lift'], stop2['sl'], stop2['sr'], 'drive') for i in range(n + 1)]
    return slide1 + drive2, dist, dist * math.pi / (2 * speed)


def amr_check(R, cab, tname, stop1, stop2, order='drive_then_slide'):
    """whole robot (AMR box, stand, lift, sliders, camera boom, both arms at home incl. the 40 deg tool and open gripper) vs cabinet, neighbours and the carton pulled out 100 mm; 15 mm rule"""
    shelf, box, which = ps.TARGETS[tname]
    tg = cab.pick(shelf, box, which)
    pull = rk.PULL_OUT
    sts, dist, tsec = amr_states(stop1, stop2, order=order)
    worst = {}
    for (d, lat, lift, sl, sr, lab) in sts:
        W = rk.World(cab, shelf, tg, d, lat)
        stat = R.static_points(lift, sl, sr)
        Al, Tl = R.arm_points('left', R.arm_base('left', lift, sl), HOME, None)
        Ar, Tr = R.arm_points('right', R.arm_base('right', lift, sr), HOME, 0.024)
        groups = dict(amr=stat['amr'], stand=stat['stand'], left_arm=Al, left_tool=Tl, right_arm=Ar, right_tool=Tr)
        for gname, P in groups.items():
            dd_ = W.static_dist(P)
            vcab = min(v for k, v in dd_.items() if k.startswith('cab:'))
            vnb = min([v for k, v in dd_.items() if k.startswith('carton:')] or [9.9])
            vcar = W.carton_dist(P, pull)
            for nm, v in (('cabinet', vcab), ('neighbours', vnb), ('pulled_carton', vcar)):
                k = f'{gname}->{nm}'
                if v < worst.get(k, (9.9, None))[0]:
                    worst[k] = (float(v), f'{lab} d={d:.3f} lat={lat:.3f} lift={lift:.3f} sl={sl:.3f} sr={sr:.3f}')
    mn = min(v for v, _ in worst.values())
    return dict(order=order, distance_m=dist, time_s=tsec, speed_mps=AMR_SPEED, n_states=len(sts), min_clearance_mm=round(mn * 1000, 1), ok=bool(mn >= pk.CLR_ARM),
                worst={k: dict(mm=round(v * 1000, 1), at=at) for k, (v, at) in sorted(worst.items(), key=lambda kv: kv[1][0])[:8]})


# ====================================================================== tolerance at stop 2
CORNER_BOXES = [(5, 0.5), (10, 1.0), (15, 1.0), (15, 1.5), (20, 1.0), (20, 1.5)]       # (+- mm in x and y, +- deg yaw)


def corner_job(a):
    cell, D, dx, dy, dyaw = a
    c = dict(cell, dx=dx, dy=dy, dyaw=dyaw)
    r = eval_cell(c, D, record=False, strict_rrt=True)
    return dict(dx=dx, dy=dy, dyaw=dyaw, ok=bool(r.get('ok')), jm_deg=r.get('jm_deg'), why=(r.get('why_all') or [r.get('why_not', '')])[-1][:120] if not r.get('ok') else '',
                min_slack_mm=r.get('extract_worst_slack_mm'))


def tolerance(pool, cell, D, boxes=None):
    out = {}
    jobs = []
    boxes = boxes or CORNER_BOXES
    for mm, deg in boxes:
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sw in (-1, 1):
                    jobs.append((cell, D, sx * mm / 1000, sy * mm / 1000, sw * deg))
    res = pool.map(corner_job, jobs, chunksize=1)
    i = 0
    for mm, deg in boxes:
        rr = res[i:i + 8]
        i += 8
        out[f'{mm}mm_{deg}deg'] = dict(mm=mm, deg=deg, n_pass=sum(r['ok'] for r in rr), corners=rr, all_pass=all(r['ok'] for r in rr),
                                       min_jm_deg=min((r['jm_deg'] for r in rr if r['jm_deg'] is not None), default=None))
    return out


# ====================================================================== plan export
def seg_dict(name, kind, speed, fingers, q0, qs, ds_tool=None):
    qs = np.asarray(qs)
    if kind == 'cart' and speed > 0:
        t = ep.time_param(q0, qs, ds_tool, speed, ep.VEL_SCALE_CART, ep.ACC_SCALE_CART)
    elif kind == 'cart':
        t = np.zeros(1)
        qs = qs[-1:]
    else:
        t = ep.time_param(q0, qs, None, 0.0, ep.VEL_SCALE_JOINT, ep.ACC_SCALE_JOINT)
    return dict(name=name, kind=kind, speed=speed, fingers=fingers, q0=[float(x) for x in q0], q=qs.tolist(), t=t.tolist(), duration=float(t[-1]) if len(t) else 0.0)


def export_plan(cell, D, rec, stop1, amr, tol):
    left_plan = json.load(open(PLANS / 'front_T2_ang40.json'))
    ctx = get_ctx(cell['d'], cell['lat'], cell['sl'])
    ctx1 = Ctx2(stop1['d'], stop1['lat'], stop1['sl'])
    out = []
    q = HOME.copy()
    segs = {s.name: s for s in rec['approach_segs']}
    fing_cl = ctx.fing_closed
    for tr in rec['approach_traj']:
        sg = segs[tr['name']]
        qs = np.asarray(tr['q'])
        ds = None
        if sg.kind == 'cart' and sg.speed > 0:
            tot = float(np.linalg.norm(sg.T1[:3, 3] - sg.T0[:3, 3]))
            ds = np.full(len(qs), tot / len(qs))
        out.append(seg_dict(tr['name'], sg.kind, sg.speed, tr['fingers'], q, qs, ds))
        q = np.asarray(tr['q'])[-1]
    # extract (R4) and lift (R5): the samples of tx.run_path (<= 5 mm); the first sample is the clamp pose itself
    states = rec['extract_states']
    qs_all = rec['extract_qs']
    keys = rec['extract_keys']
    # split by leg: recompute leg boundaries from the key list (same nsteps rule as tx.run_path)
    idx = 1
    legs = []
    for li in range(1, len(keys)):
        k0, k1 = keys[li - 1], keys[li]
        n = tx.nsteps(k0['p'], k0['R'], k1['p'], k1['R'], k0['lift'], k1['lift'], k0['sr'], k1['sr'])
        legs.append((idx, idx + n))
        idx += n
    a_legs = [(li, l) for li, l in enumerate(legs, 1) if keys[li]['phase'] == 'A' or (li < len(keys) - 1)]
    ext_idx = (legs[0][0], legs[-2][1]) if len(legs) > 1 else (legs[0][0], legs[0][1])
    lift_idx = legs[-1]
    # R4: from the clamp sample through the end of the last extract leg; R5: the lift leg
    q4 = np.array(qs_all[ext_idx[0]:ext_idx[1]])
    q5 = np.array(qs_all[lift_idx[0]:lift_idx[1]])
    p4 = np.array([s[0] for s in states[ext_idx[0] - 1:ext_idx[1]]])
    p5 = np.array([s[0] for s in states[lift_idx[0] - 1:lift_idx[1]]])
    ds4 = np.linalg.norm(np.diff(p4, axis=0), axis=1)
    ds5 = np.linalg.norm(np.diff(p5, axis=0), axis=1)
    out.append(seg_dict('R4 extract', 'cart', pk.SPEEDS['extract'], fing_cl, q, q4, ds4))
    q = q4[-1]
    q5c = np.asarray(q4[-1])
    lift_T = 3.0                                                       # s, cosine ease: peak 0.026 m/s (repository lift speed 0.025 m/s)
    seg5 = dict(name='R5 lift 50 mm', kind='cart', speed=pk.SPEEDS['lift'], fingers=fing_cl, q0=[float(x) for x in q5c], q=[[float(x) for x in q5c]], t=[lift_T], duration=lift_T,
                lift_from=float(cell['lift']), lift_to=float(cell['lift'] + LIFT_STEP), note='the 50 mm lift is made by the robot lift joint; the arm joints stay at the extract end values')
    out.append(seg5)
    plan = copy.deepcopy(left_plan)
    plan['arms']['right'] = out
    Wb = rk.World(ctx.cab, ctx.shelf, ctx.tg, cell['d'], cell['lat'])
    plan['two_stop'] = dict(
        stop1=dict(STOP1, cabinet_to_world=left_plan['cabinet_to_world']),
        stop2=dict(d=cell['d'], lat=cell['lat'], lift=cell['lift'], slider_left=cell['sl'], slider_right=cell['sr'], roll_deg=math.degrees(cell['roll']), extract_D_m=D,
                   cabinet_to_world=dict(R=Wb.R.tolist(), t=Wb.t.tolist())),
        amr_move=dict(distance_m=amr['distance_m'], speed_mps=AMR_SPEED, order='drive_then_slide', slider_speed_mps=0.05, lift_speed_mps=0.1),
        joint_margin_deg=rec['jm_deg'], tolerance={k: dict(all_pass=v['all_pass'], n_pass=v['n_pass']) for k, v in tol.items()} if tol else None)
    plan['clearance_planned_m_right'] = {f'right.{k}': round(v / 1000, 4) for k, v in {**rec['approach_clr_mm']}.items()}
    plan['concept'] = dict(plan.get('concept', {}), left_only=False, two_stop=True, right_evaluator='t2_two_stop.eval_cell (parking.Evaluator + strict RRT transit, tx.run_path with the held carton)')
    fn = PLANS / 'front_T2_ang40_2stop.json'
    fn.write_text(json.dumps(plan))
    print('wrote', fn, {s['name']: round(s['duration'], 1) for s in out})
    return fn


# ====================================================================== plan stage
def pick_candidates(data, keys, per_thr=5):
    """top phase-A cells per joint-margin threshold (3.0 / 2.5 / 2.0 deg), distinct in (d, lat, lift, sr, sl)"""
    rows = []
    for k in keys:
        rows += [r for r in data[k]['phaseA'] if r['ik_ok'] and r['worst_slack_mm'] is not None and r['roll'] == 0.0]
    out, seen = [], set()
    for thr in (JM_MIN_DEG, 2.5, JM_ISAAC_MIN_DEG):
        rs = sorted([r for r in rows if r['jm_path_deg'] >= thr - 1e-9], key=lambda r: -r['worst_slack_mm'])
        n = 0
        for r in rs:
            kk = (r['d'], r['lat'], r['lift'], r['sr'], r['sl'])
            if kk in seen:
                continue
            seen.add(kk)
            out.append(dict(d=r['d'], lat=r['lat'], lift=r['lift'], sl=r['sl'], sr=r['sr'], roll=r['roll']))
            n += 1
            if n >= per_thr:
                break
    return out


def plan(a):
    t0 = time.time()
    data = json.load(open(JSON))
    if a.cell:
        d, lat, lift, sl, sr, roll, D = [float(x) for x in a.cell.split(',')]
        cands = [(dict(d=d, lat=lat, lift=lift, sl=sl, sr=sr, roll=roll), D)]
    else:
        cands = [(c, D) for c in pick_candidates(data, a.search_key.split(',')) for D in (0.182, 0.24)]
    R = tx.robot40(THETA)
    cab = rk.Cabinet()
    results = []
    with mp.Pool(min(4, a.workers)) as pool:
        recs = pool.map(_eval_one, cands, chunksize=1)
        for (cell, D), r in zip(cands, recs):
            results.append(dict(cell=cell, D=D, ok=r['ok'], jm_deg=r.get('jm_deg'), why=r.get('why_all') or r.get('why_not'), extract_worst_slack_mm=r.get('extract_worst_slack_mm'),
                                extract_worst_rule=r.get('extract_worst_rule'), approach_min_slack_mm=r.get('approach_dense', {}).get('min_slack_mm') if r.get('approach_dense') else None))
        data['candidates_full_eval'] = results
        good = [x for x in results if x['ok'] and x['jm_deg'] is not None and x['jm_deg'] >= JM_ISAAC_MIN_DEG]
        print('candidates', len(results), 'ok', sum(x['ok'] for x in results), 'ok with jm>=2:', len(good), flush=True)
        JSON.write_text(json.dumps(data, indent=1, default=float))
        if not good:
            data['best_cell'] = None
            JSON.write_text(json.dumps(data, indent=1, default=float))
            print('NO CELL passes with >= 2 deg joint margin; see candidates_full_eval')
            return

        def slack_of_x(x):
            ap = min(x['approach_min_slack_mm'].values()) if x['approach_min_slack_mm'] else 0.0
            return min(x['extract_worst_slack_mm'], ap)
        good.sort(key=lambda x: (x['jm_deg'] >= JM_MIN_DEG, slack_of_x(x), x['jm_deg']), reverse=True)
        sel = []
        for lo, hi, n in ((JM_MIN_DEG, 99, 2), (2.5, JM_MIN_DEG, 1), (JM_ISAAC_MIN_DEG, 2.5, 1)):            # tolerance boxes for the best cells of each joint-margin band
            band = [x for x in good if lo <= x['jm_deg'] < hi]
            sel += band[:n]
        good = sel + [x for x in good if x not in sel]
        tols = []
        for x in sel[:a.tol_top]:
            tl = tolerance(pool, x['cell'], x['D'])
            x['tolerance'] = {k: dict(all_pass=v['all_pass'], n_pass=v['n_pass'], min_jm_deg=v['min_jm_deg']) for k, v in tl.items()}
            tols.append(tl)
            print('tolerance', x['cell'], x['D'], {k: v['n_pass'] for k, v in tl.items()}, flush=True)
        data['candidates_full_eval'] = results

        def final_score(x, tl):
            nb = 0
            for k, v in tl.items():                       # largest all-pass box, boxes ordered by size
                if v['all_pass']:
                    nb += 1
                else:
                    break
            return (x['jm_deg'] >= JM_MIN_DEG, nb, sum(v['n_pass'] for v in tl.values()), slack_of_x(x))
        order = sorted(range(len(tols)), key=lambda i: final_score(sel[i], tols[i]), reverse=True)
        bi = order[0]
        best, tol = sel[bi], tols[bi]
        cell, D = best['cell'], best['D']
        rec = eval_cell(cell, D, record=True)
        assert rec['ok'], rec.get('why_all')
        amrs = {}
        stop2 = dict(d=cell['d'], lat=cell['lat'], lift=cell['lift'], sl=cell['sl'], sr=cell['sr'])
        for order_ in ('drive_then_slide', 'slide_then_drive'):
            amrs[order_] = amr_check(R, cab, 'T2', STOP1, stop2, order_)
        print('AMR', {k: (v['ok'], v['min_clearance_mm']) for k, v in amrs.items()}, flush=True)
    data['best_cell'] = dict(cell=cell, D=D, jm_deg=rec['jm_deg'], jm_approach_deg=rec['jm_approach_deg'], jm_extract_deg=rec['jm_extract_deg'], approach_clr_mm=rec['approach_clr_mm'],
                             approach_dense=rec['approach_dense'], extract_min_clr_mm=rec['extract_min_clr_mm'], extract_worst_slack_mm=rec['extract_worst_slack_mm'], extract_worst_rule=rec['extract_worst_rule'],
                             branch_q_deg=rec['branch_q_deg'], stage=rec['stage'], variant=rec['variant'])
    data['amr_move'] = amrs
    data['tolerance'] = tol
    data['return_transit'] = return_transit(cell, D, rec)
    print('return transit', data['return_transit'].get('ok'), data['return_transit'].get('why'))
    fn = export_plan(cell, D, rec, STOP1, amrs['drive_then_slide'], tol)
    data['plan_file'] = str(fn)
    data['elapsed_plan_s'] = round(time.time() - t0)
    JSON.write_text(json.dumps(data, indent=1, default=float))
    print('written', JSON)


AXIS_MM = [1, 2, 3, 5, 7.5, 10, 15, 20]
AXIS_DEG = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]


def adapt_job(a):
    """corner (dx, dy, dyaw) with the right slider re-chosen from the measured pose: smallest |dsR| (steps of 2.5 mm, +-60 mm) for which the whole right sequence passes"""
    cell, D, dx, dy, dyaw = a
    for k in sorted(range(-24, 25), key=lambda k: (abs(k), k)):
        c = dict(cell, dx=dx, dy=dy, dyaw=dyaw, sr=round(cell['sr'] + k * 0.0025, 5))
        if not 0.0 <= c['sr'] <= 0.26:
            continue
        r = eval_cell(c, D, record=False)
        if r.get('ok'):
            return dict(dx=dx, dy=dy, dyaw=dyaw, ok=True, dsr_mm=k * 2.5, jm_deg=r['jm_deg'], slack_mm=r['extract_worst_slack_mm'])
    return dict(dx=dx, dy=dy, dyaw=dyaw, ok=False)


def tol_more(a):
    data = json.load(open(JSON))
    b = data['best_cell']
    cell, D = b['cell'], b['D']
    with mp.Pool(min(4, a.workers)) as pool:
        fine = tolerance(pool, cell, D, [(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.5)])
        print('fine boxes', {k: v['n_pass'] for k, v in fine.items()}, flush=True)
        axes = {}
        jobs, names = [], []
        for ax, (dx, dy, dyaw) in (('+x (robot forward = away from cabinet)', (1, 0, 0)), ('-x', (-1, 0, 0)), ('+y', (0, 1, 0)), ('-y', (0, -1, 0))):
            for m in AXIS_MM:
                jobs.append((cell, D, dx * m / 1000, dy * m / 1000, 0.0))
                names.append((ax, m, 'mm'))
        for ax, sg in (('+yaw', 1), ('-yaw', -1)):
            for m in AXIS_DEG:
                jobs.append((cell, D, 0.0, 0.0, sg * m))
                names.append((ax, m, 'deg'))
        res = pool.map(corner_job, jobs, chunksize=1)
        for (ax, m, u), r in zip(names, res):
            axes.setdefault(ax, []).append(dict(mag=m, unit=u, ok=r['ok'], why=r['why']))
        print('axes', {k: [x['ok'] for x in v] for k, v in axes.items()}, flush=True)
        adapt = {}
        for mm, deg in ((5, 0.5), (10, 1.0), (20, 1.5)):
            jobs = [(cell, D, sx * mm / 1000, sy * mm / 1000, sw * deg) for sx in (-1, 1) for sy in (-1, 1) for sw in (-1, 1)]
            res = pool.map(adapt_job, jobs, chunksize=1)
            adapt[f'{mm}mm_{deg}deg'] = dict(n_pass=sum(r['ok'] for r in res), corners=res, all_pass=all(r['ok'] for r in res))
            print('adapt', mm, deg, adapt[f'{mm}mm_{deg}deg']['n_pass'], flush=True)
    data['tolerance_fine'] = fine
    data['tolerance_axes'] = axes
    data['tolerance_adapt_sR'] = adapt
    JSON.write_text(json.dumps(data, indent=1, default=float))
    print('written')


def _eval_one(a):
    cell, D = a
    r = eval_cell(cell, D, record=False)
    return r


def return_transit(cell, D, rec):
    """right arm back to its home pose from the lifted end pose WITH the carton still attached (rules incl. carton vs robot), strict RRT in joint space"""
    ctx = get_ctx(cell['d'], cell['lat'], cell['sl'])
    lift, sr = cell['lift'], cell['sr']
    e = ctx.ev(lift, sr)

    class CartonRRT(RightEv):
        def _free(self, arm, q, fingers, other_q, other_fingers, carton):
            Tw = e.Tb['right'] @ ctx.R.fk_tcp('right', q)
            c = ctx.clr(q, lift, sr, Tw)
            return not tx.violations(c, 'B')

    ev = CartonRRT(ctx.R, ctx.W, lift, cell['sl'], sr)
    q0 = rec['extract_qs'][-1]
    try:
        path = ev.rrt_connect('right', q0, HOME, ctx.fing_closed, HOME, 0.024, 0.0)
    except Exception as ex:  # noqa: BLE001
        return dict(ok=False, why=f'error {ex}')
    if path is None:
        Tw0 = e.Tb['right'] @ ctx.R.fk_tcp('right', HOME)
        c = ctx.clr(HOME, lift, sr, Tw0)
        return dict(ok=False, why='no collision-free joint-space path with the carton attached (RRT-connect, 1500 iterations)', home_pose_violations={k: round(v * 1000, 1) for k, v in c.items() if k in LIM and v < LIM[k] or k.startswith('carton') and v < 0.015})
    return dict(ok=True, n_waypoints=len(path))


# ====================================================================== report
def report():
    d = json.load(open(JSON))
    L = []
    w = L.append
    w('# T2 two-stop AMR pick (40 deg suction adapter): stop-2 plan for the right gripper')
    w('')
    w(f"Generated by `tools/t2_two_stop.py` (`report`). Kinematics + point-sampled collision model (tools/robot_kin.py, same rules as tools/parking.py, held carton rules of tools/t2_extract_study.py); simulation only.")
    w('')
    w('Stop 1 (left suction, existing plan `data/plans/front_T2_ang40.json`): d 0.380, lat 0.120, lift -0.6235, sL -0.005973, sR +0.005973. The AMR then backs up to stop 2.')
    w('')
    s = d.get('refine1') or d.get('search')
    if s:
        w('## 1. Search')
        w('')
        w(f"Grid ({'refinement' if d.get('refine1') else 'coarse'}): d {s['meta']['grid']['d'][0]}..{s['meta']['grid']['d'][-1]} ({len(s['meta']['grid']['d'])} values), lat {s['meta']['grid']['lat']}, lift {s['meta']['grid']['lift']}, sR 0..0.26 (step {s['meta']['grid']['sr_step']}), left slider {s['meta']['grid']['sl']}, roll {s['meta']['grid']['roll_deg']} deg, every IK branch. "
          f"IK-only prefilter cells (clamp -> end of phase A reachable, no branch flip): {s['n_prefilter_cells']}; phase-A path evaluated for each left-slider value ({len(s['phaseA'])} paths, all samples <= 5 mm, held carton attached). {s['elapsed_s']} s.")
        w('')
        w('Trade-off between reach and the stand rule (phase A only; best worst-slack in mm over every other parameter, for a joint margin of at least 3 / 2 deg; both search grids merged; `-` = none):')
        w('')
        w('| d | best slack, joint margin >= 3 deg | best slack, joint margin >= 2 deg |')
        w('|---|---|---|')
        allrows = {}
        for kk in ('search', 'refine1'):
            for r in d.get(kk, {}).get('phaseA', []):
                if r['ik_ok'] and r['worst_slack_mm'] is not None:
                    e_ = allrows.setdefault(r['d'], [None, None])
                    for i_, thr in enumerate((3.0, 2.0)):
                        if r['jm_path_deg'] >= thr and (e_[i_] is None or r['worst_slack_mm'] > e_[i_]):
                            e_[i_] = r['worst_slack_mm']
        for dd_ in sorted(allrows):
            w(f"| {dd_:g} | {allrows[dd_][0] if allrows[dd_][0] is not None else '-'} | {allrows[dd_][1] if allrows[dd_][1] is not None else '-'} |")
        w('')
        w('The joint margin is the distance of the wrist joint 5 to its limit at the end of the straight pull; it shrinks as the robot parks farther from the cabinet while the stand rule needs d >= ~0.45: the window is a few millimetres wide.')
        w('')
        w('Best phase-A cells (worst slack over the whole path = min over all rules of clearance - limit, mm):')
        w('')
        w('| d | lat | lift | sL | sR | roll | joint margin deg (path) | worst slack mm (rule) | min robot_stand mm |')
        w('|---|---|---|---|---|---|---|---|---|')
        for r in s['top'][:15]:
            w(f"| {r['d']:g} | {r['lat']:g} | {r['lift']:g} | {r['sl']:g} | {r['sr']:g} | {math.degrees(r['roll']):.0f} | {r['jm_path_deg']} | {r['worst_slack_mm']} ({r['worst_rule']}) | {r['min_clr_mm'].get('robot_stand')} |")
        w('')
    c = d.get('candidates_full_eval')
    if c:
        w('## 2. Full evaluation of the top cells (approach R0..R3, clamp, extract D, lift 50 mm; strict RRT transit; every sample)')
        w('')
        w('| d | lat | lift | sL | sR | roll | D mm | ok | joint margin deg | extract worst slack mm (rule) | reason |')
        w('|---|---|---|---|---|---|---|---|---|---|---|')
        for x in c[:40]:
            ce = x['cell']
            w(f"| {ce['d']:g} | {ce['lat']:g} | {ce['lift']:g} | {ce['sl']:g} | {ce['sr']:g} | {math.degrees(ce['roll']):.0f} | {x['D'] * 1000:.0f} | {'**yes**' if x['ok'] else 'no'} | {x['jm_deg'] if x['jm_deg'] is None else round(x['jm_deg'], 2)} | {x['extract_worst_slack_mm']} ({x['extract_worst_rule']}) | {str(x['why'])[:90] if not x['ok'] else ''} |")
        w('')
    b = d.get('best_cell')
    w('## 3. Result')
    w('')
    if not b:
        w('**No cell passes the full sequence with >= 2 deg joint margin.** See table 2; the best cell is not taken to Isaac.')
    else:
        ce = b['cell']
        w(f"**Stop 2:** d {ce['d']:g} m, lat {ce['lat']:g} m, lift {ce['lift']:g} m, left slider {ce['sl']:g} m, right slider {ce['sr']:g} m, gripper roll {math.degrees(ce['roll']):.0f} deg, extract {b['D'] * 1000:.0f} mm straight then lift 50 mm; stage variant {b['variant']} {b['stage']}.")
        w('')
        w(f"* joint margin (min distance of any right-arm joint to its limit over approach + extract + lift): **{b['jm_deg']:.2f} deg** (approach {b['jm_approach_deg']:.2f}, extract/lift {b['jm_extract_deg']:.2f}); task minimum 3 deg, hard floor for Isaac 2 deg.")
        w(f"* clamp IK branch q (deg): {b['branch_q_deg']}")
        w(f"* approach R0..R3 minimum clearances (mm, repository evaluator): {b['approach_clr_mm']}; dense recheck ({b['approach_dense']['n']} samples, slack = clearance - limit): {b['approach_dense']['min_slack_mm']}")
        w(f"* extract + lift (held carton, repository point density): min clearances mm {b['extract_min_clr_mm']}; worst slack {b['extract_worst_slack_mm']} mm ({b['extract_worst_rule']})")
    am = d.get('amr_move')
    if am:
        w('')
        w('## 4. AMR move stop 1 -> stop 2 (left arm home, carton pulled out 100 mm, right arm home)')
        w('')
        for k, v in am.items():
            w(f"* {k}: straight diagonal move of {v['distance_m'] * 1000:.0f} mm (d +{(d['best_cell']['cell']['d'] - 0.38) * 1000:.0f} mm away from the cabinet, lateral {(d['best_cell']['cell']['lat'] - 0.12) * 1000:+.0f} mm, heading fixed), cosine-eased, peak {v['speed_mps']} m/s = {v['time_s']:.1f} s, {v['n_states']} states (5 mm); whole-robot minimum clearance to cabinet / neighbours / pulled-out carton **{v['min_clearance_mm']} mm** -> {'OK' if v['ok'] else 'FAIL'} (rule 15 mm). Closest pairs: " + '; '.join(f"{a} {x['mm']} mm" for a, x in list(v['worst'].items())[:4]))
    t = d.get('tolerance')
    if t:
        w('')
        w('## 5. Parking tolerance at stop 2 (+-x, +-y, +-yaw corners; the right sequence is re-planned at each corner with the same rules)')
        w('')
        w('| box | corners passing | all pass | min joint margin deg over passing corners | failures |')
        w('|---|---|---|---|---|')
        for k, v in t.items():
            fails = '; '.join(f"({r['dx'] * 1000:+.0f},{r['dy'] * 1000:+.0f},{r['dyaw']:+.1f}): {r['why'][:50]}" for r in v['corners'] if not r['ok'])
            w(f"| +-{v['mm']} mm / +-{v['deg']} deg | {v['n_pass']} / 8 | {'yes' if v['all_pass'] else 'no'} | {v['min_jm_deg'] if v['min_jm_deg'] is None else round(v['min_jm_deg'], 2)} | {fails[:300]} |")
    tf = d.get('tolerance_fine')
    if tf:
        w('')
        w('Finer boxes (same re-planning at each of the 8 corners, sliders / lift fixed at the stop-2 values): ' + '; '.join(f"+-{v['mm']} mm / +-{v['deg']} deg: {v['n_pass']} / 8" for v in tf.values()) + '.')
    ax = d.get('tolerance_axes')
    if ax:
        w('')
        w('Single-axis tolerance (sliders / lift fixed; passes listed for the magnitudes tried):')
        w('')
        w('| direction | magnitudes tried | pass | largest magnitude that passes (all smaller ones pass too) |')
        w('|---|---|---|---|')
        for k, v in ax.items():
            ok_ = []
            for x in v:
                if x['ok']:
                    ok_.append(x['mag'])
                else:
                    break
            w(f"| {k} | {[x['mag'] for x in v]} {v[0]['unit']} | {[int(x['ok']) for x in v]} | {ok_[-1] if ok_ else 'none'} {v[0]['unit']} |")
    ad = d.get('tolerance_adapt_sR')
    if ad:
        w('')
        w('With the right slider re-chosen from the measured stop-2 pose (+-60 mm in 2.5 mm steps, smallest |dsR| that passes; lift and left slider fixed): ' + '; '.join(f"{k.replace('mm_', ' mm / ').replace('deg', ' deg')}: {v['n_pass']} / 8" for k, v in ad.items()) + '.')
    rt = d.get('return_transit')
    if rt:
        w('')
        w('## 6. Return transit (right arm to home with the carton still held)')
        w('')
        w(f"* {rt}")
    fn_i = OUT / 'cabinet_grasp_robot_front_ang40_T2_2stop.json'
    if fn_i.exists():
        run = json.load(open(fn_i))['runs'][0]
        w('')
        w('## 7. Isaac Sim replay (tests/results/cabinet_grasp_robot_front_ang40_T2_2stop.json)')
        w('')
        w(f"success = **{run.get('success')}**, unexpected contacts {run.get('unexpected_contacts')}, max arm joint tracking error {run.get('arm_joint_tracking_error_max_rad', 0):.3f} rad.")
        w('')
        for k, v in run['steps'].items():
            w(f"* {k}: {'OK' if v.get('ok') else 'FAIL'} " + ', '.join(f"{a_} {b_:.2f}" if isinstance(b_, float) else f"{a_} {b_}" for a_, b_ in v.items() if a_ != 'ok' and not isinstance(b_, (list, dict))))
        w('')
        w('Commands: `nice -n 19 /home/farhan/isaac-sim/python.sh tests/test_cabinet_grasp_robot.py --mode front --targets T2 --scene cabinet_robot_test_scene_ang40.usda --plans-suffix _ang40_2stop --record --video-dir <dir> --out cabinet_grasp_robot_front_ang40_T2_2stop.json`')
    (OUT / 't2_two_stop.md').write_text('\n'.join(L) + '\n')
    print('written', OUT / 't2_two_stop.md')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['search', 'plan', 'tol', 'report'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--cell', default='', help='plan: d,lat,lift,sl,sr,roll_rad,D (skip the search ranking)')
    ap.add_argument('--max-cells', type=int, default=30)
    ap.add_argument('--tag', default='search', help='json key of the search stage (refinements use their own key, e.g. refine1)')
    ap.add_argument('--d-range', default='0.448,0.458,0.001')
    ap.add_argument('--lats', default='0.0,0.02,0.04,0.06')
    ap.add_argument('--lifts', default='-0.6235')
    ap.add_argument('--sr-step', type=float, default=0.0025)
    ap.add_argument('--sls', default='-0.005973,-0.06,-0.12,-0.2')
    ap.add_argument('--tol-top', type=int, default=4)
    ap.add_argument('--search-key', default='search,refine1', help='plan: json key of the search results to take the top cells from')
    a = ap.parse_args()
    {'search': search, 'plan': plan, 'tol': tol_more}.get(a.cmd, lambda a: report())(a)


if __name__ == '__main__':
    main()
