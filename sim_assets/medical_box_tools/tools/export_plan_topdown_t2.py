#!/usr/bin/env python3
"""Joint plans (both arms) for the SINGLE-STOP TOP-DOWN pick of T2 (shelf 2, accuforce) with the real suction tool v7 on the left arm and the LEHF20K2-48 gripper on the right arm.
NEW script; the existing modules (t2_topdown_study, parking, robot_kin, export_plan, export_plan_ang40, t2_two_stop, ...) are used as libraries and are not edited.

Plan = tests/results/t2_topdown_study.json 'chosen': P = 130 mm pull, gripper tilted +15 deg (fingertips into the cabinet), grasp point s = 42.5 mm behind the pulled spine, roll 0, d 0.380, lat 0.080,
lift -0.6235, slider R 0.005973.  Slider L: the study used -0.03 for the left pull and -0.005973 for the right phase (left arm at home between them); the HOLD variant needs ONE slider position
for the whole sequence (the left arm keeps the carton while the right arm works), so sl = -0.005973 (a strict-RRT-passing left pose of the study's 130 mm table, slack 3.0 mm) is used for both arms.
Lift, AMR and sliders stay fixed during the whole sequence (single stop).

Two plans are written (same stop, same IK / collision / time-parametrisation approach as tools/export_plan.py: strict RRT transits (edges / path 0.02 rad), Cartesian segments by IK path of 5 mm steps,
time_param with the medicine-grasp joint limits; every exported waypoint and the joint interpolation between waypoints (<= 0.02 rad) is re-checked with the same clearance rules):
  topdown_T2_v7_single130.json               HOLD: left press -> pull 130 -> HOLD; right arm (left arm at its pulled pose, suction on) transits, descends, clamps; suction off; left retracts 100 mm and goes home
                                              (right arm at its clamp pose); right extracts 152 mm and lifts 50 mm (lift joint).
  topdown_T2_v7_single130_release_first.json RELEASE FIRST: left pulls 130, suction off, left retracts / goes home; then the right arm does transit, descend, clamp, extract, lift (the study's own sequence).
Run:  nice -n 19 python3 tools/export_plan_topdown_t2.py [--pose d,lat,lift,sl,sr] [--tag _x]     -> data/plans/topdown_T2_v7_single130*.json, tests/results/sim_topdown_t2_plan_export.json
If a stage fails the script prints the stage and the violated rule and exits 1 (the clearance rules are not loosened).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parking as pk  # noqa: E402
import robot_kin as rk  # noqa: E402
import export_plan as ep  # noqa: E402
import export_plan_ang40 as ex40  # noqa: E402
import t2_two_stop as t2  # noqa: E402
import t2_topdown_study as td  # noqa: E402

PLANS = HERE.parent / 'data' / 'plans'
OUTJ = HERE.parent / 'tests' / 'results' / 'sim_topdown_t2_plan_export.json'
HOME = np.zeros(6)
CFG = dict(P=0.13, theta=15, sig=1, s=0.0425, roll=0.0)
POSE = dict(d=0.38, lat=0.08, lift=-0.6235, sl=-0.005973, sr=0.005973)
DENSE = 0.02


def seg_dict(name, kind, speed, fingers, q0, qs, tot=None):
    qs = np.asarray(qs, float)
    ds = np.full(len(qs), tot / len(qs)) if (kind == 'cart' and speed > 0 and tot is not None) else None
    return t2.seg_dict(name, kind, speed, fingers, np.asarray(q0, float), qs, ds)


def densify(q0, qs, step=DENSE):
    pts = [np.asarray(q0, float)] + [np.asarray(q, float) for q in qs]
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(math.ceil(np.max(np.abs(b - a)) / step)))
        out += [a + (b - a) * (i / k) for i in range(1, k + 1)]
    return out


class Rec:
    """dense re-check bookkeeping: min slack per rule (mm) and violations"""

    def __init__(self):
        self.n = 0
        self.viol = []
        self.slack = {}
        self.jm = 99.0

    def add(self, seg, c, lim, bad, jm):
        self.n += 1
        self.jm = min(self.jm, jm)
        for k, v in c.items():
            if k in lim:
                self.slack[f'{seg}|{k}'] = min(self.slack.get(f'{seg}|{k}', 1e9), (v - lim[k]) * 1000)
        if bad:
            self.viol.append((seg, str(bad)))

    def summary(self):
        rules = sorted({k.split('|')[1] for k in self.slack})
        return dict(n_checked=self.n, n_violations=len(self.viol), violations=self.viol[:12], min_joint_margin_deg=round(math.degrees(self.jm), 2),
                    min_slack_mm_by_rule={r: round(min(v for k, v in self.slack.items() if k.endswith('|' + r)), 1) for r in rules},
                    min_slack_mm_by_segment={k: round(v, 1) for k, v in sorted(self.slack.items())})


def jm_of(R, arm, q):
    return float(np.min(np.minimum(q - R.qmin[arm], R.qmax[arm] - q)))


def left_pull_phase(R, W, pose, P):
    """L0 .. L3 (home -> stage -> pre -> press -> pull) with the right arm at home; stage variants tried in order like pk.Evaluator.evaluate"""
    evL = ex40.StrictRRTEvaluator(R, W, pose['lift'], pose['sl'], pose['sr'])
    seqs = pk.build_all(W, 'front', P)
    why = []
    for k, sq in enumerate(seqs):
        r = evL.run_arm('left', sq['left'][:5], HOME, 0.024, record=True)
        if r['ok']:
            return evL, sq, k, r, why
        why.append(f'variant {k}: {r["reason"][:160]}')
    return evL, None, None, None, why


def left_rest(evL, sq, q_from, other_q, other_fingers, P, rec, name_tag):
    """L4 retract 100 mm, L4b retract to stage, L5 -> home, with the right arm at other_q (fingers other_fingers); returns (segments as run_arm-like dicts, error)"""
    segs = sq['left'][5:]
    q = np.asarray(q_from, float)
    out = []
    for sg in segs:
        if sg.kind == 'cart':
            qs, ok, why, mj = evL.ik_path('left', sg.T0, sg.T1, q)
            if not ok:
                return out, f'{sg.name}: {why}'
            qs = np.array(qs)
        else:
            qs = evL.transit('left', q, HOME, 0.024, other_q, other_fingers, P)
            if qs is None:
                return out, f'{sg.name}: no collision-free joint-space transit (direct, joint-ordered, via points, strict RRT) with the right arm at its clamp pose'
            qs = np.array(qs)
        for i in list(range(0, len(qs), 3)) + [len(qs) - 1]:
            c = evL.clearances('left', qs[i], 0.024, other_q, other_fingers, P)
            bad = evL.check(c)
            if bad:
                return out, f'{sg.name}: collision {bad} {[round(c[b], 3) for b in bad]}'
        out.append(dict(name=sg.name, kind=sg.kind, q=qs, fingers=0.024, speed=sg.speed, tot=float(np.linalg.norm(sg.T1[:3, 3] - sg.T0[:3, 3])) if sg.kind == 'cart' else None))
        q = qs[-1]
    return out, None


def right_segments(r, ctx, cfg, pose, K, W, tag):
    """right-arm segment dicts from an eval_right(level='full', rec=True) result"""
    out = []
    q = HOME.copy()
    qs_tr = np.array(r['transit_qs'])
    q_stage = np.asarray(r['q_stage'])
    t_pre = K['t_pre']
    up = r['stage_up']
    out.append(seg_dict('R0 home->stage', 'joint', 0.0, t_pre, q, qs_tr))
    q = qs_tr[-1]
    for tr in r['trace']:
        qs = np.array(tr['qs'])
        if tr['stage'] == 'stage->pre':
            out.append(seg_dict('R0b stage->pre', 'cart', pk.SPEEDS['high'], t_pre, q, qs, up))
        elif tr['stage'] == 'descend':
            out.append(seg_dict('R1 descend 70 mm', 'cart', pk.SPEEDS['descend'], t_pre, q, qs, td.PRE_BACK))
        elif tr['stage'] == 'extract':
            out.append(seg_dict('R4 extract', 'cart', pk.SPEEDS['extract'], K['t_cl'], q, qs, K['D']))
        elif tr['stage'] == 'lift':
            continue
        q = qs[-1]
    return out, q


def lift_seg(pose, q_end, fingers):
    T = 3.0
    return dict(name='R5 lift 50 mm', kind='cart', speed=pk.SPEEDS['lift'], fingers=fingers, q0=[float(x) for x in q_end], q=[[float(x) for x in q_end]], t=[T], duration=T,
                lift_from=float(pose['lift']), lift_to=float(pose['lift'] + t2.LIFT_STEP), note='the 50 mm lift is made by the robot lift joint; the arm joints stay at the extract end values')


def build(pose, tag_hold, log):
    t0 = time.time()
    R = td.setup()
    cab, tg = td._S['cab'], td._S['tg']
    cfg = dict(CFG)
    P = cfg['P']
    ctx = td.get_ctx(pose['d'], pose['lat'])
    W = ctx.W
    shelf, box, which = td.ps.TARGETS['T2']
    K = td.build_keys(W, cfg)
    c0 = np.array(W.target['c'], float) + np.array([0.0, -P, 0.0])
    # ---------------------------------------------------------------- left: L0 .. L3
    evL, sq, kvar, rl, why = left_pull_phase(R, W, pose, P)
    log['left_variants_failed'] = why
    if sq is None:
        log['fail'] = dict(stage='left press/pull (L0..L3)', why=why)
        return None
    qp = np.asarray(rl['key_q']['L3 pull'])
    log['left'] = dict(stage_variant=kvar, q_pulled=qp.tolist(), jm_deg=math.degrees(rl['jmargin']), clr_mm={k: round(v * 1000, 1) for k, v in rl['clr'].items()})
    print(f'left L0..L3 ok (stage variant {kvar}), jm {math.degrees(rl["jmargin"]):.1f} deg, {time.time() - t0:.0f} s', flush=True)
    # ---------------------------------------------------------------- right, HOLD variant: left arm at its pulled pose
    cfgH = dict(cfg, upto='clamp')
    rH = td.eval_right(cfgH, pose, level='full', Lq=qp, rec=True)
    if not rH['ok']:
        log['fail'] = dict(stage=f"right descent/clamp with the left arm HOLDING at its pulled pose: stage '{rH.get('stage')}'", rules=rH.get('rules'), why=rH.get('why'),
                           slack={k: round(v, 1) for k, v in rH.get('slack', {}).items()})
        return None
    print(f'right (hold) transit/descend/clamp ok: stage_up {rH["stage_up"]}, jm {math.degrees(rH["jm"]):.1f} deg, slack arm_arm {rH["slack"]["arm_arm"]:.1f} tool_tool {rH["slack"]["tool_tool"]:.1f} mm, {time.time() - t0:.0f} s', flush=True)
    q_pre, q_fin = np.asarray(rH['q_pre']), np.asarray(rH['q_fin'])
    # ---------------------------------------------------------------- left retract with the right arm clamped at q_fin
    retr, err = left_rest(evL, sq, qp, q_fin, K['t_cl'], P, None, 'hold')
    if err:
        log['fail'] = dict(stage='left retract / return home with the right arm CLAMPED on the carton (after suction off)', why=err)
        return None
    print(f'left retract/home (right clamped) ok, {time.time() - t0:.0f} s', flush=True)
    # ---------------------------------------------------------------- right extract + lift, left arm at home
    evH = ctx.ev(pose['lift'], pose['sl'], pose['sr'], None)
    cfgX = dict(cfg)
    rX = td.run_branch(ctx, evH, cfgX, pose, K, q_pre, None, False, None, 1, True)
    if not rX['ok']:
        log['fail'] = dict(stage=f"right extract / lift 50 mm (left arm home): stage '{rX.get('stage')}'", rules=rX.get('rules'), why=rX.get('why'), slack={k: round(v, 1) for k, v in rX.get('slack', {}).items()})
        return None
    dq = float(np.max(np.abs(np.asarray(rX['q_fin']) - q_fin)))
    print(f'right extract/lift ok, jm {math.degrees(rX["jm"]):.1f} deg; q_fin consistent within {dq:.2e} rad, {time.time() - t0:.0f} s', flush=True)
    # ---------------------------------------------------------------- right release-first variant (left arm home from the start of the right phase)
    rF = td.eval_right(cfg, pose, level='full', Lq=None, rec=True)
    if not rF['ok']:
        log['fail'] = dict(stage=f"right sequence for the release-first variant: stage '{rF.get('stage')}'", rules=rF.get('rules'), why=rF.get('why'))
        return None
    # left full sequence (right at home) for the release-first variant
    rLf = evL.run_arm('left', sq['left'], HOME, 0.024, record=True)
    if not rLf['ok']:
        log['fail'] = dict(stage='left full sequence with the right arm at home (release-first)', why=rLf['reason'])
        return None
    print(f'release-first variant ok, {time.time() - t0:.0f} s', flush=True)

    # ================================================================ assemble plans
    base = dict(target='T2', mode='topdown', shelf=shelf, box=box, which=which, carton=tg['name'], pull_m=P, yaw180=False, d=pose['d'], lat=pose['lat'], lift=[pose['lift'], pose['lift']],
                slider_left=pose['sl'], slider_right=pose['sr'], cabinet_to_world=dict(R=W.R.tolist(), t=W.t.tolist()), stage_variant=[kvar, None],
                scales=dict(cart=[ep.VEL_SCALE_CART, ep.ACC_SCALE_CART], joint=[ep.VEL_SCALE_JOINT, ep.ACC_SCALE_JOINT]),
                grasp=dict(cfg=cfg, tilt_deg=cfg['theta'], grasp_point_behind_spine_m=cfg['s'], roll_deg=cfg['roll'], extract_D_m=K['D'], t_pre=K['t_pre'], t_clamp=K['t_cl']),
                concept=dict(tool='suction_tool_v7 + LEHF20K2-48 gripper (scratch URDF medicine_v7.urdf)', source='tests/results/t2_topdown_study.json chosen (P 130, single stop)', pose=pose,
                             note='sl = -0.005973 held for the whole sequence (study: -0.03 for the pull, -0.005973 for the right phase with the left arm at home)'))
    # ---- left segments of the pull phase
    segs_by_name = {s.name: s for s in sq['left']}
    left_pull, q = [], HOME.copy()
    for tr in rl['traj']:
        sg = segs_by_name[tr['name']]
        qs = np.asarray(tr['q'])
        tot = float(np.linalg.norm(sg.T1[:3, 3] - sg.T0[:3, 3])) if sg.kind == 'cart' else None
        left_pull.append(seg_dict(tr['name'], sg.kind, sg.speed, tr['fingers'], q, qs, tot))
        q = np.asarray(tr['q'])[-1]
    # ---- HOLD plan
    hold = copy.deepcopy(base)
    hold['sequence'] = 'hold'
    left_retract = []
    q = qp
    for it in retr:
        left_retract.append(seg_dict(it['name'], it['kind'], it['speed'], 0.024, q, it['q'], it['tot']))
        q = it['q'][-1]
    right_pre, q_after = right_segments(rH, ctx, cfgH, pose, K, W, 'hold')
    r_desc = [s for s in right_pre]                                                   # R0, R0b, R1 (from the hold evaluation)
    ex_tr = [t_ for t_ in rX['trace'] if t_['stage'] == 'extract'][0]                 # R4 extract (from the left-home evaluation, starts at the same q_fin)
    r_ext = [seg_dict('R4 extract', 'cart', pk.SPEEDS['extract'], K['t_cl'], q_fin, np.array(ex_tr['qs']), K['D'])]
    r_lift = lift_seg(pose, r_ext[0]['q'][-1], K['t_cl'])
    hold['arms'] = dict(left=left_pull + left_retract, right=r_desc + r_ext + [r_lift])
    hold['arm_order'] = ['left L0..L3', 'vacuum on, pull, HOLD', 'right R0..R1 (left holds)', 'clamp', 'suction off', 'left L4..L5 (right clamped)', 'right R4, R5']
    # ---- RELEASE-FIRST plan
    rel = copy.deepcopy(base)
    rel['sequence'] = 'release_first'
    left_full, q = [], HOME.copy()
    for tr in rLf['traj']:
        sg = {s.name: s for s in sq['left']}[tr['name']]
        qs = np.asarray(tr['q'])
        tot = float(np.linalg.norm(sg.T1[:3, 3] - sg.T0[:3, 3])) if sg.kind == 'cart' else None
        left_full.append(seg_dict(tr['name'], sg.kind, sg.speed, tr['fingers'], q, qs, tot))
        q = qs[-1]
    rF_segs, _ = right_segments(rF, ctx, cfg, pose, K, W, 'release_first')
    rF_ext = [s for s in rF_segs if s['name'].startswith('R4')]
    rel['arms'] = dict(left=left_full, right=[s for s in rF_segs if not s['name'].startswith('R4')] + rF_ext + [lift_seg(pose, rF_ext[0]['q'][-1], K['t_cl'])])
    rel['stage_variant'] = [kvar, None]

    # ================================================================ dense re-check of every exported waypoint and joint interpolation (<= 0.02 rad)
    def recheck_hold():
        rc = Rec()
        # left pull phase, right at home, carton pulled progressively
        q = HOME.copy()
        for tr in rl['traj']:
            carton = np.asarray(tr['carton'])
            pts = [q] + [np.asarray(x) for x in tr['q']]
            for j, (qa, qb) in enumerate(zip(pts[:-1], pts[1:])):
                k = max(1, int(math.ceil(np.max(np.abs(qb - qa)) / DENSE)))
                for i in range(1, k + 1):
                    qi = qa + (qb - qa) * (i / k)
                    c = evL.clearances('left', qi, tr['fingers'], HOME, 0.024, float(carton[j]))
                    rc.add('left ' + tr['name'], c, td.LIM, evL.check(c), jm_of(R, 'left', qi))
            q = pts[-1]
        # right transit / stage / descend with the left arm at q_pulled (suction on)
        evHold = ctx.ev(pose['lift'], pose['sl'], pose['sr'], qp)
        q = HOME.copy()
        for s in right_pre:
            qs = np.array(s['q'])
            for qi in densify(q, qs):
                c = td.clr(ctx, evHold, qi, s['fingers'], c0, False, 'A')
                rc.add('right ' + s['name'], c, td.LIM, td.violations(c, 'A'), jm_of(R, 'right', qi))
            q = qs[-1]
        c = td.clr(ctx, evHold, q, K['t_cl'], c0, True, 'A')
        rc.add('right R3 clamp (left holds)', c, td.LIM, td.violations(c, 'A'), jm_of(R, 'right', q))
        # left retract with the right arm clamped at q_fin
        q = qp
        for s in left_retract:
            qs = np.array(s['q'])
            for qi in densify(q, qs):
                c = evL.clearances('left', qi, 0.024, q_fin, K['t_cl'], P)
                rc.add('left ' + s['name'], c, td.LIM, evL.check(c), jm_of(R, 'left', qi))
            q = qs[-1]
        # right extract + lift, left at home
        q = q_fin
        cen = [t_['centres'] for t_ in rX['trace'] if t_['stage'] == 'extract'][0]
        qs = np.array([s for s in rX['trace'] if s['stage'] == 'extract'][0]['qs'])
        pts = [q] + list(qs)
        cens = [c0] + list(cen)
        for j, (qa, qb) in enumerate(zip(pts[:-1], pts[1:])):
            k = max(1, int(math.ceil(np.max(np.abs(qb - qa)) / DENSE)))
            for i in range(1, k + 1):
                qi = qa + (qb - qa) * (i / k)
                cc = cens[j] + (cens[j + 1] - cens[j]) * (i / k)
                c = td.clr(ctx, evH, qi, K['t_cl'], cc, True, 'A')
                rc.add('right R4 extract (left home)', c, td.LIM, td.violations(c, 'A'), jm_of(R, 'right', qi))
        return rc

    def recheck_release():
        rc = Rec()
        q = HOME.copy()
        for tr in rLf['traj']:
            carton = np.asarray(tr['carton'])
            pts = [q] + [np.asarray(x) for x in tr['q']]
            for j, (qa, qb) in enumerate(zip(pts[:-1], pts[1:])):
                k = max(1, int(math.ceil(np.max(np.abs(qb - qa)) / DENSE)))
                for i in range(1, k + 1):
                    qi = qa + (qb - qa) * (i / k)
                    c = evL.clearances('left', qi, tr['fingers'], HOME, 0.024, float(carton[j]))
                    rc.add('left ' + tr['name'], c, td.LIM, evL.check(c), jm_of(R, 'left', qi))
            q = pts[-1]
        q = HOME.copy()
        for s in rF_segs:
            qs = np.array(s['q'])
            held = s['name'].startswith('R4')
            if s['name'].startswith('R4'):
                tr_ = [t_ for t_ in rF['trace'] if t_['stage'] == 'extract'][0]
                cens = [c0] + list(tr_['centres'])
                pts = [q] + list(qs)
                for j, (qa, qb) in enumerate(zip(pts[:-1], pts[1:])):
                    k = max(1, int(math.ceil(np.max(np.abs(qb - qa)) / DENSE)))
                    for i in range(1, k + 1):
                        qi = qa + (qb - qa) * (i / k)
                        cc = cens[j] + (cens[j + 1] - cens[j]) * (i / k)
                        c = td.clr(ctx, evH, qi, s['fingers'], cc, True, 'A')
                        rc.add('right ' + s['name'], c, td.LIM, td.violations(c, 'A'), jm_of(R, 'right', qi))
            else:
                for qi in densify(q, qs):
                    c = td.clr(ctx, evH, qi, s['fingers'], c0, False, 'A')
                    rc.add('right ' + s['name'], c, td.LIM, td.violations(c, 'A'), jm_of(R, 'right', qi))
            q = qs[-1]
        return rc
    rcH, rcF = recheck_hold(), recheck_release()
    hold['recheck'], rel['recheck'] = rcH.summary(), rcF.summary()
    log['recheck_hold'] = {k: v for k, v in hold['recheck'].items() if k != 'min_slack_mm_by_segment'}
    log['recheck_release_first'] = {k: v for k, v in rel['recheck'].items() if k != 'min_slack_mm_by_segment'}
    log['right_hold_eval'] = dict(stage_up=rH['stage_up'], jm_deg=math.degrees(rH['jm']), slack_mm={k: round(v, 1) for k, v in rH['slack'].items()}, branch_q_deg=rH.get('branch_q_deg'))
    log['right_extract_eval'] = dict(jm_deg=math.degrees(rX['jm']), slack_mm={k: round(v, 1) for k, v in rX['slack'].items()}, D_mm=rX['D'] * 1000)
    log['right_release_first_eval'] = dict(stage_up=rF['stage_up'], jm_deg=math.degrees(rF['jm']), slack_mm={k: round(v, 1) for k, v in rF['slack'].items()})
    log['durations_s'] = dict(hold={f"{a}:{s['name']}": round(s['duration'], 1) for a in ('left', 'right') for s in hold['arms'][a]},
                              release_first={f"{a}:{s['name']}": round(s['duration'], 1) for a in ('left', 'right') for s in rel['arms'][a]})
    log['elapsed_s'] = round(time.time() - t0)
    return hold, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pose', default='', help='d,lat,lift,sl,sr (m); default = the study pose with sl = -0.005973')
    ap.add_argument('--tag', default='', help='suffix of the plan file names')
    a = ap.parse_args()
    os.nice(19)
    pose = dict(POSE)
    if a.pose:
        pose = dict(zip(('d', 'lat', 'lift', 'sl', 'sr'), [float(x) for x in a.pose.split(',')]))
    log = dict(cmd=' '.join(sys.argv), pose=pose, cfg=CFG)
    res = build(pose, a.tag, log)
    OUTJ.write_text(json.dumps(log, indent=1, default=float))
    if res is None:
        print('PLAN EXPORT FAILED:', json.dumps(log.get('fail'), default=str), flush=True)
        sys.exit(1)
    hold, rel = res
    for plan, fn in ((hold, f'topdown_T2_v7_single130{a.tag}.json'), (rel, f'topdown_T2_v7_single130_release_first{a.tag}.json')):
        (PLANS / fn).write_text(json.dumps(plan))
        print('wrote', fn, {f"{k}:{s['name']}": round(s['duration'], 1) for k, v in plan['arms'].items() for s in v}, 'recheck violations', plan['recheck']['n_violations'], flush=True)


if __name__ == '__main__':
    main()
