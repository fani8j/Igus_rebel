#!/usr/bin/env python3
"""Frontal LINEAR-sweep scan-then-pick plan for T2 (level 2), for the Isaac video (simulation only; CPU, cuRobo only through tools/scan_frontal_video_cuplan.py).  NEW script.

History: v1 of this plan (pure SLIDER sweep of 0.249 m) ran in Isaac but the left slider stopped at -0.1228 m: the cable-hole plate Part63 on the slider hits the stand's centre support after ~0.095 m of inward
travel (URDF comment of rebel_dual_arm.urdf.xacro, MoveIt-measured left -0.095), which the own checker does not model.  So the slider can only travel ~0.09 m.  This version (v2) therefore keeps the slider at the
PLAN value (never moves) and makes the straight line with the ARM (Cartesian line, IK tracked branch-continuously every 5 mm).
  * camera = left wrist Gemini 305, FRONTAL (scan_geometry.cam_pose_cabinet: optical axis +Y_c, image rows parallel to the boards, roll = pitch = yaw = 0) at standoff D = 0.25 m, camera height 0.631 m, lift -0.6235;
  * the line = camera translation along the cabinet X from x = -0.300 to -0.155 m (robot-relative; 0.145 m), constant orientation; speed 0.035 m/s (blur <= 1 px at 10 ms exposure: v <= D / 6.4 = 0.039 m/s);
  * two sweeps with the SAME arm line: first with the AMR (whole robot) shifted by +0.41 m toward cabinet +X, then the AMR moves back (rigid base translation, arm held) and the second sweep (reversed) runs at the nominal
    pose (sees 000-033 incl. T2; the shifted one the rest, 57 / 57 by projection); then the arm goes to the S60 stage (cuRobo) and the UNCHANGED S60 / cuRobo pick follows;
  * hops (home -> sweep start, sweep start -> S60 stage) are cuRobo joint transits planned at the plan slider value.
Sub-commands:
  chains    -> tests/results/scan_pick/frontal_video_chains.json (5 mm IK chains of the left pocket, per wrist branch) + frontal_video_hops2.json (cuRobo hop list)
  cands     -> hop check of every branch (own dense checker, time-varying AMR shift)
  assemble  --cand <tag> -> data/plans/topdown_T2_v7_single130_parallel_scan_frontal_T2_S60_cumotion_linear.json
  verify    -> straightness / orientation numbers of every sweep (FK of the camera frame along the played joint trajectory) -> tests/results/scan_frontal_T2_video_lin.json
"""
import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan_pick_lib as sl  # noqa: E402
import scan_geometry as sg  # noqa: E402
import scan_frontal_plan as sfp  # noqa: E402

RES = HERE.parent / 'tests' / 'results'
SP_RES = RES / 'scan_pick'
D_SCAN = 0.25
Z_SCAN = 0.631
LIFT = -0.6235
X0, X1, DXL = -0.300, -0.155, 0.005      # sweep line (camera x, robot-relative = nominal cabinet frame), 5 mm IK samples
S_AMR = 0.41                      # AMR shift (m) toward cabinet +X: geometric minimum 0.39 (coverage by projection), 0.41 = 20 mm margin
V_SW = 0.035                      # sweep speed (m/s): blur <= 1 px at 10 ms exposure needs v <= D / 6.4 = 0.039 m/s
T_AMR = 6.0                       # AMR translation time (cosine ease; peak 0.107 m/s)
NCAP = 6                          # captures per sweep (equally spaced along the line)
PLAN_NAME = 'scan_frontal_T2_S60_cumotion_linear'


# ---------------------------------------------------------------------------------------------- time-varying AMR shift + dense check
def shift_at(plan, t):
    a = plan.get('amr')
    if not a:
        return 0.0
    v = a['shift0']
    for sgm in a['segments']:
        if t >= sgm['start']:
            v = float(np.interp(t - sgm['start'], sgm['t'], sgm['s']))
    return v


def dense_check_w(cx, plan, pick, T0, dt=0.01, t_start=0.0, t_end=None, stop_at_first=False):
    """as scan_pick_lib.dense_check_sl, but the whole robot is shifted along the cabinet X by plan['amr'] (cabinet moved -shift in the robot frame: W.t = t_nom - shift * W.R[:, 0])"""
    import math as _m
    tl = sl.timeline_from_plan(plan)
    cf, ff = sl.make_check_fns(pick, T0, cx.chk.c_rest) if pick is not None else ((lambda t: cx.chk.c_rest.copy()), (lambda t: dict(left_holds=False, right_free=True, right_held=False, phase='A', left_tool_carton=False)))
    chk = cx.chk
    W = chk.W
    t_nom = np.array(W.t, float).copy() if not hasattr(W, '_t_nom') else W._t_nom
    W._t_nom = t_nom
    cache, cur = {}, [plan['slider_left']]

    def ev2(lift):
        k = (round(float(lift), 3), round(cur[0] / 0.002) * 0.002)
        if k not in cache:
            cache[k] = cx.ctx.ev(k[0], k[1], cx.pose['sr'], None)
        return cache[k]
    chk.ev = ev2
    try:
        lift0 = plan['lift'][0]
        T = t_end if t_end is not None else tl.total()
        n = int(_m.ceil((T - t_start) / dt))
        viol, slack = [], {}
        for i in range(n + 1):
            t = min(t_start + i * dt, T)
            cur[0] = sl.slider_value(plan, t)
            W.t = t_nom - shift_at(plan, t) * np.array(W.R)[:, 0]
            ql, qr = tl.q_at('left', t), tl.q_at('right', t)
            fr = tl.finger_q(t)
            lift = tl.lift_at(t, lift0)
            fl = ff(t)
            c = chk.clear(ql, qr, fr, cf(t), lift, fl)
            lim = chk.limits(fl)
            for k, L_ in lim.items():
                s = (c[k] - L_) * 1000
                if k not in slack or s < slack[k][0]:
                    slack[k] = (s, t, tl.seg_name('left', t), tl.seg_name('right', t))
                if s < 0:
                    viol.append((round(t, 3), k, round(c[k] * 1000, 1), round(L_ * 1000, 1), tl.seg_name('left', t), tl.seg_name('right', t)))
                    if stop_at_first:
                        return (viol, slack), tl
        return (viol, slack), tl
    finally:
        W.t = t_nom
        del chk.ev


# ---------------------------------------------------------------------------------------------- chains
def amr_samples(shift0, shift1, T, dt=0.05):
    t = np.unique(np.concatenate([np.arange(0.0, T, dt), [T]]))
    return t.tolist(), (shift0 + (shift1 - shift0) * 0.5 * (1 - np.cos(math.pi * t / T))).tolist()


def line_seg(name, qs, start, reverse=False):
    """arm segment along the 5 mm IK chain `qs` (n, 6; right = increasing x); constant tool speed V_SW, rest-to-rest, S60 acceleration scale"""
    import parallel_t2_lib as L
    qs = np.asarray(qs, float)
    if reverse:
        qs = qs[::-1]
    Ltot = (len(qs) - 1) * DXL
    tt = L.tp_speed(qs[0], qs[1:], Ltot, V_SW, 1.0, sfp.VC_AJ)
    return dict(name=name, arm='left', start=float(start), duration=float(tt[-1]), q0=[float(x) for x in qs[0]], q=qs[1:].tolist(), t=[float(x) for x in tt], kind='cart', speed=V_SW, fingers=0.024)


def chains(a):
    """5 mm branch-continuous IK chains of the frontal camera line x = X0 .. X1 (plan slider, lift -0.6235, D 0.25, z 0.631) for the wrist branches found by random seeds; cuRobo hop list"""
    import scan_frontal_sweep as fs
    fs.init()
    fs.DX = DXL
    G = fs._G
    R = G['R']
    pick = json.load(open(sl.PLAN_D))
    s_p = pick['slider_left']
    q_stage = np.array(next(s for s in pick['arms']['left'] if s['name'].startswith('L0 '))['q'][-1])
    rng = np.random.default_rng(11)
    out, seen = [], []
    for rep in range(6):
        seeds = [rng.uniform(R.qmin['left'], R.qmax['left']) for _ in range(120)]
        for q in fs.solve(fs.frontal(X0, D_SCAN, Z_SCAN), LIFT, s_p, seeds, rng):
            if not fs.margin_ok(q) or any(np.allclose(q, o, atol=1e-2) for o in seen) or fs.slack(q, LIFT, s_p)[0] < 8.0:
                continue
            seen.append(q)
            tr = fs.track(D_SCAN, Z_SCAN, LIFT, s_p, round(float(X0), 3), q, 8.0, xlo=X0 - 1e-6, xhi=X1 + 1e-6)
            ks = sorted(tr)
            if ks[-1] < X1 - 1e-6 or len(ks) != int(round((X1 - X0) / DXL)) + 1:
                continue
            qs = np.array([tr[k][0] for k in ks])
            steps = np.abs(np.diff(qs, axis=0)).max()
            out.append(dict(tag=f'b{len(out)}', x=ks, q=qs.tolist(), slack_mm=[tr[k][1] for k in ks], min_slack_mm=float(min(tr[k][1] for k in ks)), max_joint_step_rad=float(steps), min_margin_deg=float(np.degrees(min(np.min(np.minimum(qq - R.qmin['left'], R.qmax['left'] - qq)) for qq in qs)))))
            print(out[-1]['tag'], 'branch q0', np.round(qs[0], 2), 'min slack', round(out[-1]['min_slack_mm'], 1), 'max joint step', round(float(steps), 3), 'min margin deg', round(out[-1]['min_margin_deg'], 1), flush=True)
    json.dump(dict(D=D_SCAN, z=Z_SCAN, lift=LIFT, slider=s_p, x0=X0, x1=X1, dx=DXL, chains=out), open(SP_RES / 'frontal_video_chains.json', 'w'))
    hops = []
    for c in out:
        hops.append(dict(name='A_' + c['tag'], start=[0.0] * 6, goal=c['q'][0], lift=LIFT, sl=s_p, exclude=[], shift=S_AMR))
        hops.append(dict(name='R_' + c['tag'], start=c['q'][0], goal=q_stage.tolist(), lift=LIFT, sl=s_p, exclude=['target_carton'], shift=0.0))
    json.dump(hops, open(SP_RES / 'frontal_video_hops2.json', 'w'))
    print('chains', len(out), 'hops', len(hops))


# ---------------------------------------------------------------------------------------------- assemble
def blank_plan(pick, shift0):
    plan = copy.deepcopy(pick)
    plan['arms'] = {'left': [], 'right': []}
    plan['lift_events'], plan['fingers'], plan['events'], plan['slider_segments'] = [], [], [], []
    plan['amr'] = dict(shift0=shift0, segments=[], note='whole robot shifted along the cabinet X (toward +X) by shift(t) metres: robot pose in the cabinet frame = nominal + shift * [1, 0, 0]')
    return plan


def assemble(a):
    import planner_compare_lib as lib
    os.nice(19)
    pick = json.load(open(sl.PLAN_D))
    cx = lib.ex.Ctxs(str(lib.RES / '.parallel_cache.pkl'))
    sl.dense_check_sl = dense_check_w                              # scan_frontal_plan.finish_t2 and check_window call it through the module
    ch = {c['tag']: c for c in json.load(open(SP_RES / 'frontal_video_chains.json'))['chains']}[a.cand]
    tr = {h['name']: h for h in json.load(open(SP_RES / a.transits))['hops']}
    hA, hR = tr['A_' + a.cand], tr['R_' + a.cand]
    assert hA['ok'] and hR['ok']
    Q = np.array(ch['q'])
    plan = blank_plan(pick, S_AMR)
    events, log, sweeps = [], [], []

    def chk(t0, t1, trial=None):
        (v, _), _ = dense_check_w(cx, trial or plan, None, 1e9, dt=0.02, t_start=max(t0 - 0.1, 0.0), t_end=t1 + 0.05, stop_at_first=True)
        return v

    def add_sweep(plan, t, name, label, amr_shift, reverse):
        seg = line_seg('SW ' + name, Q, t + 0.3, reverse)
        trial = copy.deepcopy(plan)
        trial['arms']['left'].append(seg)
        t_end = seg['start'] + seg['duration']
        v = chk(t, t_end, trial)
        print(f'  {label}: line {(len(Q) - 1) * DXL:.3f} m in {seg["duration"]:.2f} s violations {len(v)} {v[:1]}', flush=True)
        assert not v
        ts = [seg['start'] + float(x) for x in ([0.0] + seg['t'])]
        idx = [int(round(k * (len(Q) - 1) / (NCAP - 1))) for k in range(NCAP)]
        t_cap = [ts[i] for i in idx]
        events.append(dict(t=t, kind='label', text=label))
        for k, tc in enumerate(t_cap):
            events.append(dict(t=float(tc), kind='scan_capture', tag=f'frontal_lin_{name}_c{k}', level=2, idx=k))
        sweeps.append(dict(name=name, t_start=seg['start'], t_end=t_end, amr_shift_m=amr_shift, length_m=(len(Q) - 1) * DXL, duration_s=seg['duration'], speed_m_s=V_SW, reverse=reverse, t_captures=t_cap))
        return trial, t_end

    # ---- hop A (home -> sweep start, AMR shifted)
    s0 = sfp.arm_seg('S0 home->sweep start', np.zeros(6), sfp._samples(hA), 0.0)
    plan['arms']['left'].append(s0)
    tA = s0['duration']
    v = chk(0.0, tA)
    print(f'hop A {tA:.2f} s violations {len(v)} {v[:1]}', flush=True)
    assert not v
    log.append(dict(hop='A', t_start=0.0, t_end=tA, kind='arm hop (cuRobo), AMR shifted'))
    plan, t = add_sweep(plan, tA, 'shifted', f'frontal scan 1/2, AMR shifted +{S_AMR:.2f} m: straight arm line along the shelf (camera frontal), cartons from the right end', S_AMR, False)
    t += 0.6                                                   # dwell
    # ---- AMR back (arm held at the line end)
    trial = copy.deepcopy(plan)
    ta_, sa_ = amr_samples(S_AMR, 0.0, T_AMR)
    trial['amr']['segments'].append(dict(start=float(t), t=ta_, s=sa_))
    t_end = t + T_AMR
    v = chk(t, t_end, trial)
    print(f'  AMR back {T_AMR:.1f} s: violations {len(v)} {v[:1]}', flush=True)
    assert not v, 'AMR back move violates the own rules'
    plan = trial
    events.append(dict(t=t, kind='label', text=f'AMR moves back {S_AMR:.2f} m along the cabinet front to its nominal pose (rigid base translation, arm held, standoff unchanged)'))
    log.append(dict(hop='amr_back', t_start=t, t_end=t_end, shift_m=S_AMR))
    t = t_end + 0.3
    # ---- sweep 2 (nominal pose, reversed line)
    plan, t = add_sweep(plan, t, 'nominal', 'frontal scan 2/2, nominal AMR pose: straight arm line back along the shelf (sees T2)', 0.0, True)
    t += 0.6
    # ---- hop R: line start -> S60 stage
    qsR = sfp._samples(hR)
    s = sfp.arm_seg('L0 sweep->stage', Q[0], qsR, t)
    trial = copy.deepcopy(plan)
    trial['arms']['left'].append(s)
    t_scan_end = s['start'] + s['duration']
    v = chk(t, t_scan_end, trial)
    print(f'  hop R: arm {s["duration"]:.2f} s, violations {len(v)} {v[:1]}', flush=True)
    assert not v
    plan, L0new = trial, s
    log.append(dict(hop='R', t_start=t, t_end=t_scan_end, arm_s=s['duration']))
    plan['scan'] = {}
    prep = dict(level=2, method='a', D=D_SCAN, z=Z_SCAN, lift=LIFT, samples=[dict(x=X0), dict(x=X1)])
    plan, chk_out = sfp.finish_t2(cx, plan, pick, L0new, t_scan_end, log, events, prep, PLAN_NAME, write=False)
    for e in plan['events']:
        if e['kind'] == 'label' and e['text'].startswith('refinement stop:'):
            e['text'] = 'left arm to the S60 pick stage, then the unchanged S60 pick'
    plan['variant'] = PLAN_NAME
    plan['scan'] = dict(kind='t2_frontal_linear', level=2, D=D_SCAN, z=Z_SCAN, lift=LIFT, cand=a.cand, line_x=[X0, X1], q_line_start=Q[0].tolist(), q_line_end=Q[-1].tolist(), slider_plan=plan['slider_left'], amr_shift_m=S_AMR,
                        sweeps=sweeps, log=log, t_scan_end=t_scan_end, v_sweep_m_s=V_SW, source_pick_plan=sl.PLAN_D.name)
    (sl.PLANS / f'topdown_T2_v7_single130_parallel_{PLAN_NAME}.json').write_text(json.dumps(plan))
    print('written', PLAN_NAME, 'violations', plan['recheck']['n_violations'], 'scan end', round(t_scan_end, 2), 'lifted', round(plan['times']['t_lift_end'], 2), flush=True)
    json.dump(dict(check=chk_out, recheck=plan['recheck']), open(RES / 'scan_frontal_T2_video_check.json', 'w'), indent=1, default=float)


# ---------------------------------------------------------------------------------------------- verify
def cam_trajectory(plan, fs, ts):
    """camera optical frame in the CABINET frame for plan times ts (FK of the played joint trajectory: arm segments, slider, lift, AMR shift)"""
    G = fs._G
    R = G['R']
    tl = sl.timeline_from_plan(plan)
    Rcw, tcw = np.array(plan['cabinet_to_world']['R']), np.array(plan['cabinet_to_world']['t'])
    out = []
    for t in ts:
        q = tl.q_at('left', t)
        s = sl.slider_value(plan, t)
        lift = tl.lift_at(t, plan['lift'][0])
        Tb = R.arm_base('left', lift, s)
        Tw = Tb @ R.fk_tcp('left', q) @ G['T_tcp_cam']
        Tc = np.eye(4)
        Tc[:3, :3] = Rcw.T @ Tw[:3, :3]
        Tc[:3, 3] = Rcw.T @ (Tw[:3, 3] - tcw) + np.array([shift_at(plan, t), 0.0, 0.0])
        out.append(Tc)
    return out


def line_numbers(Ts):
    """straightness / orientation of a list of 4x4 camera poses (cabinet frame): deviations from the best-fit 3-D line, per axis spread, angle to the frontal orientation"""
    P = np.array([T[:3, 3] for T in Ts])
    c = P.mean(axis=0)
    u, sv, vt = np.linalg.svd(P - c)
    d = vt[0]
    perp = (P - c) - np.outer((P - c) @ d, d)
    Rf = sg.cam_pose_cabinet(0, 0, 0)[:3, :3]
    ang = []
    for T in Ts:
        M = Rf.T @ T[:3, :3]
        ang.append(math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(M) - 1) / 2)))))
    return dict(n=len(Ts), length_m=float(np.ptp(P @ d)), line_dir=d.tolist(), line_angle_to_cabinet_x_deg=float(math.degrees(math.acos(min(1.0, abs(d[0]))))),
                max_dev_from_fitted_line_mm=float(1000 * np.linalg.norm(perp, axis=1).max()), depth_y_spread_mm=float(1000 * np.ptp(P[:, 1])), height_z_spread_mm=float(1000 * np.ptp(P[:, 2])),
                max_depth_dev_from_design_mm=float(1000 * np.abs(P[:, 1] - (0.07 - D_SCAN)).max()), max_height_dev_from_design_mm=float(1000 * np.abs(P[:, 2] - Z_SCAN).max()), max_orient_dev_from_frontal_deg=float(max(ang)), mean_orient_dev_deg=float(np.mean(ang)),
                x_first=float(P[0, 0]), x_last=float(P[-1, 0]), z_mean=float(P[:, 2].mean()), y_mean=float(P[:, 1].mean()))


def verify(a):
    import scan_frontal_sweep as fs
    os.nice(19)
    fs.init()
    plan = json.load(open(sl.PLANS / f'topdown_T2_v7_single130_parallel_{PLAN_NAME}.json'))
    res = dict(plan=PLAN_NAME, sweeps=[])
    for sw in plan['scan']['sweeps']:
        T = sw['t_end'] - sw['t_start']
        ts = np.unique(np.concatenate([np.arange(sw['t_start'], sw['t_end'], 0.02), [sw['t_end']]]))           # 20 ms = 0.7 mm along the line at 0.035 m/s (finer than the 5 mm of the acceptance)
        Tcs = cam_trajectory(plan, fs, ts)
        num = line_numbers(Tcs)
        # the 5 mm check of the acceptance: samples equally spaced in DISTANCE along the line
        P = np.array([T_[:3, 3] for T_ in Tcs])
        res['sweeps'].append(dict(name=sw['name'], amr_shift_m=sw['amr_shift_m'], t_start=sw['t_start'], t_end=sw['t_end'], max_step_between_samples_mm=float(1000 * np.linalg.norm(np.diff(P, axis=0), axis=1).max()), **num))
        r = res['sweeps'][-1]
        print(sw['name'], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ('line_dir',)}, flush=True)
    res['accept'] = dict(max_dev_mm=1.0, max_orient_deg=0.2, ok=all(r['max_dev_from_fitted_line_mm'] <= 1.0 and r['max_orient_dev_from_frontal_deg'] <= 0.2 and r['max_depth_dev_from_design_mm'] <= 1.0 and r['max_height_dev_from_design_mm'] <= 1.0 for r in res['sweeps']))
    (RES / 'scan_frontal_T2_video_lin.json').write_text(json.dumps(res, indent=1, default=float))
    print('accept', res['accept'])


def cands(a):
    """check the hops of every candidate (A: home -> sweep start in the shifted world, R: sweep start -> S60 stage in the nominal world, slider at the plan value) with the own dense checker"""
    import planner_compare_lib as lib
    os.nice(19)
    cx = lib.ex.Ctxs(str(lib.RES / '.parallel_cache.pkl'))
    tr = {h['name']: h for h in json.load(open(SP_RES / a.transits))['hops']}
    pick = json.load(open(sl.PLAN_D))
    out = {}
    for name in sorted(n for n in tr if n.startswith('A_')):
        tag = name[2:]
        row = {}
        for nm, shift in ((name, S_AMR), ('R_' + tag, 0.0)):
            h = tr[nm]
            plan = copy.deepcopy(pick)
            plan['arms'] = {'left': [], 'right': []}
            plan['lift_events'], plan['fingers'], plan['events'], plan['slider_segments'] = [], [], [], []
            plan['amr'] = dict(shift0=shift, segments=[])
            qs = np.asarray(h['goal']) if nm.startswith('A') else None
            q0 = np.zeros(6) if nm.startswith('A') else np.asarray(h['start'])
            seg = sfp.arm_seg('X', q0, sfp._samples(h), 0.0)
            plan['arms']['left'].append(seg)
            (v, slack), _ = dense_check_w(cx, plan, None, 1e9, dt=0.02, t_end=seg['duration'])
            worst = min(slack.items(), key=lambda kv: kv[1][0])
            row[nm[0]] = dict(dur=round(seg['duration'], 2), n_viol=len(v), worst=(worst[0], round(worst[1][0], 1)))
        out[tag] = row
        print(tag, row, flush=True)
    json.dump(out, open(RES / 'scan_frontal_T2_video_cands.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['chains', 'assemble', 'verify', 'cands'])
    ap.add_argument('--cand', default='b0')
    ap.add_argument('--transits', default='frontal_video_transits2.json')
    a = ap.parse_args()
    {'chains': chains, 'assemble': assemble, 'verify': verify, 'cands': cands}[a.cmd](a)


if __name__ == '__main__':
    main()
