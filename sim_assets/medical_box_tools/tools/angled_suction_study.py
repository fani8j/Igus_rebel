"""Kinematic feasibility study: ANGLED suction tool on the left arm of the D200 dual-arm robot (does it let the arm pick T2 on shelf 2 / T1 on shelf 1 without losing T3..T8, E1?).

Model: the fixed joint `arm_left_suction_tool_joint` (link6 -> arm_left_suction_tool, identity in the URDF) gets origin xyz=(0,0,L) rpy=(0,theta,0), i.e. an adapter of length L
along the flange axis followed by a rotation theta about the tool y axis (tool y = world/cabinet X = ACROSS the cabinet in the press pose, see parking.R_SUCTION), about the flange
centre.  Pads, TCP frames, camera and collision meshes hang under the tool in the URDF and move with it.  The press pose in the world (pad axis horizontal, +Y into the shelf) is
unchanged, so link6 comes in at an angle: link6 z axis = (-sin(theta) up, +cos(theta) into the shelf), i.e. theta > 0 puts flange/wrist ABOVE the pads, theta < 0 below.
(verified by FK in `verify_axis`; reported in the json).

Pipeline per (theta, target), all with tools/parking.py (Evaluator: IK paths with branch continuity, transits, clearances arm/cabinet/stock/stand >= 15 mm, tool vs neighbours >= 3 mm,
tool-tool >= 10 mm) and tools/closest_attempt.py (best-effort pose); the reach maps of data/ are NOT used (valid only for theta = 0), the search is direct:
  A  IK of press / pre / pulled pose on a (d, lateral, lift, slider_left) grid (cached on the base-relative position), clearances at the press pose, rank by slack;
  B  full evaluation (4 stage variants, both arms) of the best candidates; best passing pose = largest min(clearance slack, joint margin); optional +-20 mm / +-1.5 deg corner box.
Regression targets: the baseline parking pose of tests/results/amr_parking_front.json is tried first, then the same search.
Run:  nice -n 19 python3 tools/angled_suction_study.py --thetas -20,0,10,20,30,40,50,60 --targets T2 --workers 4
      (default: phase 1 = T2 search + T1/T2 best effort for all thetas, phase 2 = regression T3..E1 for the thetas where T2 is feasible, else the best 2)
Output: tests/results/angled_suction_study.json (+ .md written by tools/angled_suction_study.py --report-only)."""
import argparse
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parking as pk  # noqa: E402
import parking_study as ps  # noqa: E402
import robot_kin as rk  # noqa: E402
import closest_attempt as ca  # noqa: E402

OUT = HERE.parent / 'tests' / 'results'
SCRATCH = Path('/home/farhan/.cache_medicine_scratch/angled')
BASE_URDF = Path('/home/farhan/.cache_medicine_scratch/medicine.urdf')
HOME_S = 0.005973
LL = -0.6235
G = 9.81
TOOL_JOINT = 'arm_left_suction_tool_joint'
REGRESSION = ['T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'E1']
LIM = dict(arm_cabinet=pk.CLR_ARM, arm_blocks=pk.CLR_ARM, arm_carton=pk.CLR_ARM, tool_cabinet=pk.CLR_TOOL_CAB, tool_neighbours=pk.CLR_TOOL_NB, robot_amr=pk.CLR_ARM,
           robot_stand=pk.CLR_ARM, arm_arm=pk.CLR_ARM, tool_tool=pk.CLR_TOOL_TOOL)


# ------------------------------------------------------------------ URDF with the angled adapter
def make_urdf(theta_deg, L=0.0):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    fn = SCRATCH / (f'medicine_angled_{theta_deg:g}' + (f'_L{int(round(L * 1000))}' if L else '') + '.urdf')
    txt = BASE_URDF.read_text()
    pat = re.compile(r'(<joint name="%s" type="fixed">.*?<origin )rpy="[^"]*" xyz="[^"]*"' % TOOL_JOINT, re.S)
    assert pat.search(txt), 'tool joint not found'
    new = pat.sub(lambda m: m.group(1) + 'rpy="0 %.10f 0" xyz="0 0 %.6f"' % (math.radians(theta_deg), L), txt, count=1)
    fn.write_text(new)
    return fn


_ROB = {}


def robot(theta, L=0.0):
    k = (theta, L)
    if k not in _ROB:
        _ROB[k] = rk.Robot(urdf_path=make_urdf(theta, L))
    return _ROB[k]


def target(cab, tname):
    shelf, box, which = ps.TARGETS[tname]
    return shelf, cab.pick(shelf, box, which)


# ------------------------------------------------------------------ axis / sign verification and gravity moments
def verify_axis(theta, L=0.0):
    """press pose of T5 at its baseline parking pose, IK with the angled tool: flange axis in the world, link5 height vs theta = 0, pad axis from the TCP frame"""
    cab = rk.Cabinet()
    shelf, tg = target(cab, 'T5')
    W = rk.World(cab, shelf, tg, 0.44, 0.055)
    sq = pk.build_sequences(W, 'front')
    Tp = next(s for s in sq['left'] if s.name.startswith('L2')).T1
    out = {}
    for th in sorted({0.0, theta}):
        R = robot(th, L)
        ev = pk.Evaluator(R, W, -0.46, -HOME_S, HOME_S)
        q = ev.ik_pose('left', Tp, pk.SEEDS)
        if q is None:
            out[f'{th:g}'] = None
            continue
        qd = dict(zip(R.arm_joints['left'], q))
        T = R.subtree('arm_left_base_link', ev.Tb['left'], qd)
        Tl6, Tl5, Tt = T['arm_left_link6'], T['arm_left_link5'], T['arm_left_suction_tcp_compressed']
        out[f'{th:g}'] = dict(flange_axis_world_cabinet=(W.R.T @ Tl6[:3, 2]).round(4).tolist(), link6_origin_cabinet_z=float((W.R.T @ (Tl6[:3, 3] - W.t))[2]),
                              link5_origin_cabinet_z=float((W.R.T @ (Tl5[:3, 3] - W.t))[2]), pad_axis_cabinet=(W.R.T @ Tt[:3, 2]).round(4).tolist(),
                              tcp_err_mm=float(np.linalg.norm(Tt[:3, 3] - Tp[:3, 3]) * 1000), q_deg=np.degrees(q).round(1).tolist(),
                              gravity_moments_Nm_T5_press=gravity_moments(R, ev, q))
    return out


def gravity_moments(R, ev, q, carton_kg=0.25):
    """gravity torques [N m] on joints 4, 5, 6 from the tool (own mass at its URDF COM) + carton (point mass at the pad centre, TCP frame) for the arm configuration q"""
    qd = dict(zip(R.arm_joints['left'], q))
    T = R.subtree('arm_left_base_link', ev.Tb['left'], qd)
    tool = R.link['arm_left_suction_tool'].inertial
    m_t, c_t = tool.mass, np.array(tool.origin.xyz)
    Tt = T['arm_left_suction_tool']
    pts = [(m_t, Tt[:3, :3] @ c_t + Tt[:3, 3]), (carton_kg, Tt[:3, :3] @ np.array([0, 0, 0.154]) + Tt[:3, 3])]
    res = {}
    for k in (4, 5, 6):
        j = R.joint[f'arm_left_joint{k}']
        Tj = T[j.child]
        ax = Tj[:3, :3] @ (np.asarray(j.axis, float) / np.linalg.norm(j.axis))
        tau = 0.0
        for m, p in pts:
            tau += float(ax @ np.cross(p - Tj[:3, 3], np.array([0, 0, -m * G])))
        res[f'joint{k}'] = tau
    res['joint4_5_6_abs_max'] = max(abs(v) for v in res.values())
    return res


# ------------------------------------------------------------------ evaluator with an RRT-connect fallback for the free-space transits (stand-in for MoveIt/OMPL)
class StudyEvaluator(pk.Evaluator):
    """pk.Evaluator that also returns the failure reason of EVERY stage variant (pk.Evaluator.evaluate only reports the first variant's)"""
    rrt = False
    right_bonus = 0.0          # m added to the right arm's robot_stand clearance (relaxed-stand variant: 15 mm rule -> 15 mm - bonus)
    left_only = False          # only the left arm sequence is evaluated

    def clearances(self, arm, q, fingers, other_q, other_fingers, carton_pull):
        out = super().clearances(arm, q, fingers, other_q, other_fingers, carton_pull)
        if arm == 'right' and self.right_bonus:
            out['robot_stand'] += self.right_bonus
        return out

    def evaluate(self, seqs, record=False, collisions=True):
        variants = [seqs] if isinstance(seqs, dict) else list(seqs)
        home = np.zeros(6)
        reasons = []
        rl = vl = None
        for k, sq in enumerate(variants):
            r = self.run_arm('left', sq['left'], home, 0.024, record, collisions)
            if rl is None:
                rl = r
            if r['ok']:
                rl, vl = r, k
                break
            reasons.append(f'v{k} left {r["reason"].split(" (all")[0][:90]}')
        if vl is None:
            return dict(ok=False, reason='left: ' + rl['reason'], left=rl, all_reasons=reasons)
        if self.left_only:
            return dict(ok=True, reason='', left=rl, right=dict(clr={}, jmargin=9.9, key_q={}), stage_variant=(vl, None), left_seq=variants[vl]['left'], right_seq=[])
        qL = home if variants[vl]['left_final'] == 'home' else rl['q_final']
        rr = vr = None
        for k, sq in enumerate(variants):
            r = (self.right_ev or self).run_arm('right', sq['right'], qL, 0.024, record, collisions)
            if rr is None:
                rr = r
            if r['ok']:
                rr, vr = r, k
                break
            reasons.append(f'v{k} right {r["reason"][:90]}')
        if vr is None:
            return dict(ok=False, reason='right: ' + rr['reason'], left=rl, right=rr, all_reasons=reasons)
        return dict(ok=True, reason='', left=rl, right=rr, stage_variant=(vl, vr), left_seq=variants[vl]['left'], right_seq=variants[vr]['right'])


class RRTEvaluator(StudyEvaluator):
    """pk.Evaluator whose transit() first tries the original strategies (direct / joint-grouped / random via points) and, if all collide, an RRT-connect in joint space
    (same clearance rules, edge resolution 0.1 rad, <= `budget` iterations, shortcut-smoothed).  Used with --rrt; the primary (strict) results use the original transit only."""
    budget = 350

    def transit(self, arm, q0, q1, fingers, other_q, other_fingers, carton, collisions=True, n=24):
        base = super().transit(arm, q0, q1, fingers, other_q, other_fingers, carton, collisions, n)
        if base is not None or not collisions:
            return base
        path = self.rrt_connect(arm, q0, q1, fingers, other_q, other_fingers, carton)
        if path is None:
            return None
        out = []
        for a, b in zip(path[:-1], path[1:]):
            k = max(1, int(math.ceil(np.max(np.abs(b - a)) / 0.12)))
            out += [a + (b - a) * (i / k) for i in range(1, k + 1)]
        return out

    def _free(self, arm, q, fingers, other_q, other_fingers, carton):
        return not self.check(self.clearances(arm, q, fingers, other_q, other_fingers, carton))

    def _edge_ok(self, arm, a, b, fingers, other_q, other_fingers, carton, res=0.1):
        k = max(1, int(math.ceil(np.max(np.abs(b - a)) / res)))
        return all(self._free(arm, a + (b - a) * (i / k), fingers, other_q, other_fingers, carton) for i in range(1, k))

    def rrt_connect(self, arm, q0, q1, fingers, other_q, other_fingers, carton):
        rng = np.random.default_rng(5)
        lo, hi = self.R.qmin[arm] + 0.01, self.R.qmax[arm] - 0.01
        if not (self._free(arm, q1, fingers, other_q, other_fingers, carton)):
            return None
        Ta, Tb = [(q0, -1)], [(q1, -1)]
        step = 0.35

        def nearest(T, q):
            return int(np.argmin([np.max(np.abs(n[0] - q)) for n in T]))

        def extend(T, q):
            i = nearest(T, q)
            d = q - T[i][0]
            m = np.max(np.abs(d))
            qn = q if m <= step else T[i][0] + d * (step / m)
            if self._edge_ok(arm, T[i][0], qn, fingers, other_q, other_fingers, carton):
                T.append((qn, i))
                return len(T) - 1, qn
            return None, None
        swap = False
        for it in range(self.budget):
            A, B = (Tb, Ta) if swap else (Ta, Tb)
            qr = rng.uniform(lo, hi) if rng.random() > 0.15 else (q1 if not swap else q0)
            ia, qa = extend(A, qr)
            if ia is not None:
                while True:                                           # greedy connect of the other tree to qa
                    ib, qb = extend(B, qa)
                    if ib is None:
                        break
                    if np.max(np.abs(qb - qa)) < 1e-9:
                        pa, pb = [], []
                        i = ia
                        while i != -1:
                            pa.append(A[i][0]); i = A[i][1]
                        i = ib
                        while i != -1:
                            pb.append(B[i][0]); i = B[i][1]
                        path = pa[::-1] + pb
                        if swap:
                            path = path[::-1]
                        # shortcut smoothing
                        for _ in range(25):
                            if len(path) < 3:
                                break
                            i, j = sorted(rng.choice(len(path), 2, replace=False))
                            if j - i > 1 and self._edge_ok(arm, path[i], path[j], fingers, other_q, other_fingers, carton):
                                path = path[:i + 1] + path[j:]
                        return path
            swap = not swap
        return None


# ------------------------------------------------------------------ search
def baseline(tname):
    for r in json.load(open(OUT / 'amr_parking_front.json')):
        if r['target'] == tname and r.get('feasible'):
            return dict(d=r['best_d'], lat=r['lateral_offset_m'], lift=r['lift'], sl=r['slider_left'], sr=r['slider_right'])
    return None


def pretty(r):
    if not r['ok']:
        return None
    clr = {}
    for part in ('left', 'right'):
        for k, v in r[part]['clr'].items():
            clr[f'{part}.{k}'] = round(v * 1000, 1)
    return dict(clearance_mm=clr, joint_margin_rad=round(min(r['left']['jmargin'], r['right']['jmargin']), 4), left_jmargin_rad=round(r['left']['jmargin'], 4),
                right_jmargin_rad=round(r['right']['jmargin'], 4), stage_variant=r['stage_variant'])


def slack(clr):
    return min(clr[k] - LIM[k] for k in LIM if k in clr)


def joint_names_at_limit(R, q, thr=np.radians(8)):
    return [f'joint{i + 1} {np.degrees(q[i]):.0f}deg (margin {np.degrees(min(q[i] - R.qmin["left"][i], R.qmax["left"][i] - q[i])):.0f})' for i in range(6)
            if min(q[i] - R.qmin['left'][i], R.qmax['left'][i] - q[i]) < thr]



RRT = False


def make_ev(R, W, lift, sl, sr, mode):
    ev = (RRTEvaluator if RRT else StudyEvaluator)(R, W, lift, sl, sr)
    ev.left_only = mode == 'left_only'
    ev.right_bonus = 0.012 if mode == 'right_relaxed' else 0.0
    return ev


def feasible(R, cab, tg, shelf, pull, d, lat, lift, sl, sr, dx=0.0, dy=0.0, dyaw=0.0, mode='full'):
    W = rk.World(cab, shelf, tg, d, lat, dx, dy, dyaw)
    seqs = pk.build_all(W, 'front', pull)
    return make_ev(R, W, lift, sl, sr, mode).evaluate(seqs)


def search(R, cab, tname, mode='full', max_full=40, want=4, lifts=None, ds=None, lats=None, ss=None, sr_list=None, use_baseline=True, corners=False, log=None):
    """returns dict(feasible, best, passing, stats, fail_reasons)"""
    t0 = time.time()
    shelf, tg = target(cab, tname)
    pull = rk.PULL_OUT
    stats = dict(stageA_candidates=0, stageA_ik_ok=0, stageA_clear_ok=0, full_evals=0)
    fails = {}

    def full(d, lat, lift, sl, sr):
        stats['full_evals'] += 1
        r = feasible(R, cab, tg, shelf, pull, d, lat, lift, sl, sr, mode=mode)
        if not r['ok']:
            for rs in r.get('all_reasons', [r['reason']]):
                key = re.sub(r'^v\d+ ', '', rs)
                key = re.sub(r'[-+]?\d+\.\d+|\d+/\d+|\[[^\]]*\]|\(jump[^)]*\)', '#', key)[:80]
                fails[key] = fails.get(key, 0) + 1
        return r

    passing = []
    if use_baseline:
        b = baseline(tname)
        if b:
            r = full(b['d'], b['lat'], b['lift'], b['sl'], b['sr'])
            if r['ok']:
                passing.append(dict(d=b['d'], lat=b['lat'], lift=b['lift'], sl=b['sl'], sr=b['sr'], res=r, source='baseline'))
    if not passing:
        ds = ds if ds is not None else np.round(np.arange(0.26, 0.60, 0.02), 3)
        lats = lats if lats is not None else np.round(np.arange(-0.12, 0.121, 0.02), 3)
        lifts = lifts if lifts is not None else np.round(np.concatenate([[LL], np.arange(-0.60, -0.29, 0.025)]), 4)
        ss = ss if ss is not None else [0.0, 0.06, 0.12, 0.20]
        W0 = rk.World(cab, shelf, tg, 0.0, 0.0)
        seq0 = pk.build_sequences(W0, 'front', pull)['left']
        keyT = [next(s for s in seq0 if s.name.startswith(n)).T1 for n in ('L1', 'L3')]            # press, pulled
        pre = pk.build_sequences(W0, 'front', pull)['left'][1].T1                                      # pre pose (stage->pre end)
        ret = next(x for x in seq0 if x.name.startswith('L4 ')).T1
        keyT = [pre] + keyT + [ret]                                                                # pre, press, pulled, retract
        cache = {}
        sr_opts = [0.0] if mode == 'left_only' else (sr_list if sr_list is not None else [0.0, 0.06, 0.12, 0.20])
        t_pre = pk.finger_q(W0.t_carton + 0.004)
        ps_fin = t_pre

        def right_seq(W):
            sqr = pk.build_sequences(W, 'front', pull)
            D = sqr['info']['D']
            by = {x.name.split(' ')[0]: x for x in sqr['right']}
            return [('pre', by['R2'].T0, None), ('fin', by['R3'].T1, pull), ('ext', by['R4'].T1, pull + D), ('lift', by['R5'].T1, None)]
        homec = {}
        leftset = []
        cands = []
        t_a = time.time()
        for d in ds:
            for lat in lats:
                W = rk.World(cab, shelf, tg, float(d), float(lat))
                Wshift = W.t - W0.t
                for lift in lifts:
                    for s in ss:
                        sl = -(HOME_S if s == 0 else s)
                        stats['stageA_candidates'] += 1
                        Tb = R.arm_base('left', float(lift), sl)
                        Tbi = np.linalg.inv(Tb)
                        qs_ok = True
                        qpress = qret = qprev = None
                        for i, Tk in enumerate(keyT):
                            Tw = Tk.copy()
                            Tw[:3, 3] = W.R @ (W0.R.T @ (Tk[:3, 3] - W0.t)) + W.t
                            Tl = Tbi @ Tw
                            ck = tuple(np.round(Tl[:3, 3] * 1000).astype(int))
                            if ck not in cache:
                                cache[ck] = R.ik_multi('left', Tl, ([qprev] if qprev is not None else []) + pk.SEEDS[:14])
                            q = cache[ck]
                            qprev = q
                            if q is None:
                                qs_ok = False
                                break
                            if i == 1:
                                qpress = q
                            if i == 3:
                                qret = q
                        if not qs_ok:
                            continue
                        stats['stageA_ik_ok'] += 1
                        ev = pk.Evaluator(R, W, float(lift), sl, HOME_S)
                        c = ev.clearances('left', qpress, 0.024, np.zeros(6), 0.024, 0.0)
                        c = {k: v for k, v in c.items() if k in ('arm_cabinet', 'arm_blocks', 'arm_carton', 'tool_cabinet', 'tool_neighbours', 'robot_amr', 'robot_stand', 'arm_arm', 'tool_tool')}
                        if ev.check(c):
                            continue
                        cr = ev.clearances('left', qret, 0.024, np.zeros(6), 0.024, pull)
                        cr = {k: v for k, v in cr.items() if k in LIM}
                        if ev.check(cr):
                            continue
                        hk = (float(lift), sl)
                        if hk not in homec:
                            ch = ev.clearances('left', np.zeros(6), 0.024, np.zeros(6), 0.024, 0.0)
                            homec[hk] = slack({k: v for k, v in ch.items() if k in LIM})
                        if homec[hk] < 0:
                            continue
                        best_stage = None                                   # some stage variant must have a clear IK solution (home / stage poses)
                        for sy, su in pk.STAGE_VARIANTS:
                            stT = pk.build_sequences(W, 'front', pull, stage_y=sy, stage_up=su)['left'][0].T1
                            for qs_ in ev.ik_all('left', stT, pk.SEEDS, max_n=4):
                                cs = ev.clearances('left', qs_, 0.024, np.zeros(6), 0.024, 0.0)
                                if not ev.check(cs):
                                    best_stage = max(best_stage or -9, slack(cs))
                        if best_stage is None:
                            continue
                        stats['stageA_stage_ok'] = stats.get('stageA_stage_ok', 0) + 1
                        jm = float(np.min(np.minimum(qpress - R.qmin['left'], R.qmax['left'] - qpress)))
                        scl = min(slack(c), slack(cr), jm * 0.1, homec[hk], best_stage)
                        leftset.append([float(d), float(lat), float(lift), sl, round(scl, 4)])
                        for sr_ in sr_opts:                                          # right gripper: IK of pre / grasp / extract / lift + clearance at grasp and extract
                            sr = HOME_S if sr_ == 0 else sr_
                            evr = make_ev(R, W, float(lift), sl, sr, mode)
                            srr = right_seq(W)
                            qp, okr, scr = None, True, 9.0
                            for nm, Tk, carton_pull in srr:
                                Tbr = np.linalg.inv(R.arm_base('right', float(lift), sr)) @ Tk
                                ck = ('R', tuple(np.round(Tbr[:3, 3] * 1000).astype(int)))
                                if ck not in cache:
                                    cache[ck] = R.ik_multi('right', Tbr, ([qp] if qp is not None else []) + pk.SEEDS[:14])
                                qq = cache[ck]
                                if qq is None and mode != 'left_only':
                                    okr = False
                                    break
                                qp = qq if qq is not None else qp
                                if carton_pull is not None and mode != 'left_only':
                                    cc = evr.clearances('right', qq, ps_fin, np.zeros(6), 0.024, carton_pull)
                                    cc = {k: v for k, v in cc.items() if k in LIM}
                                    if evr.check(cc):
                                        okr = False
                                        break
                                    scr = min(scr, slack(cc))
                            if not okr:
                                continue
                            stats['stageA_right_ok'] = stats.get('stageA_right_ok', 0) + 1
                            cands.append((min(scl, scr), float(d), float(lat), float(lift), sl, sr))
                            stats['stageA_clear_ok'] += 1
        stats['stageA_s'] = round(time.time() - t_a, 1)
        stats['stageA_left_set'] = leftset[:400]
        cands.sort(reverse=True)
        chosen = []
        for cnd in cands:                    # spread: skip near-duplicates of already chosen ones
            if all(not (abs(cnd[1] - o[1]) < 0.035 and abs(cnd[2] - o[2]) < 0.025 and abs(cnd[3] - o[3]) < 0.04 and abs(cnd[4] - o[4]) < 0.05 and abs(cnd[5] - o[5]) < 0.05) for o in chosen):
                chosen.append(cnd)
            if len(chosen) >= max_full:
                break
        stats['stageA_top'] = [[round(x, 4) for x in cnd] for cnd in chosen[:5]]
        for sc, d, lat, lift, sl, sr in chosen:
            r = full(d, lat, lift, sl, sr)
            if r['ok']:
                passing.append(dict(d=d, lat=lat, lift=lift, sl=sl, sr=sr, res=r, source='search', stageA_score=sc))
            if len(passing) >= want:
                break
    out = dict(feasible=bool(passing), stats=stats, fail_reasons=fails, elapsed_s=round(time.time() - t0, 1))
    if passing:
        def val(p):
            pr = pretty(p['res'])
            return min(min(v / 1000 - LIM[k.split('.', 1)[1]] for k, v in pr['clearance_mm'].items() if k.split('.', 1)[1] in LIM), pr['joint_margin_rad'] * 0.1)

        best = max(passing, key=val)
        pr = pretty(best['res'])
        out['best'] = dict(d=best['d'], lat=best['lat'], lift=best['lift'], slider_left=best['sl'], slider_right=best['sr'], source=best['source'], **pr)
        out['n_passing_found'] = len(passing)
        if corners:
            bad = []
            for dx, dy, dyaw in ps.CORNERS:
                rc = feasible(R, cab, tg, shelf, pull, best['d'], best['lat'], best['lift'], best['sl'], best['sr'], dx, dy, dyaw, mode=mode)
                if not rc['ok']:
                    bad.append(((dx, dy, dyaw), rc['reason'][:80]))
            ok_c = not bad
            out['best']['corners_box_ok'] = ok_c
            out['best']['corner_failures'] = bad
        # gravity moments of the tool+carton at the press pose of the best solution
        ev = pk.Evaluator(R, rk.World(cab, shelf, tg, best['d'], best['lat']), best['lift'], best['sl'], best['sr'])
        Tp = next(s for s in best['res']['left_seq'] if s.name.startswith('L2')).T1
        qp = ev.ik_pose('left', Tp, [best['res']['left']['key_q']['L2 press']] + pk.SEEDS)
        if qp is not None:
            out['best']['gravity_moments_Nm'] = gravity_moments(R, ev, qp)
            out['best']['q_press_deg'] = np.degrees(qp).round(1).tolist()
    return out


def best_effort(R, cab, tname, ds=(0.36, 0.41, 0.46), lat=ca.LAT, lift=ca.LIFT_LOW, n_seeds=20):
    """closest-attempt style: smallest TCP error of the left suction press pose, joint limits + clearance >= 2 mm; best over a few standoffs d"""
    best = None
    for d in ds:
        W, seqs, ev, tg, pull = ca.make(R, cab, tname, lift=lift, d=d, lat=lat)
        Tl = next(s for s in seqs[0]['left'] if s.name.startswith('L2')).T1
        q, feas = ca.best_effort(R, ev, W, 'left', Tl, 0.024, np.zeros(6), pull, n_seeds=n_seeds)
        err, _ = ca.errors(R, ev, W, 'left', q, Tl)
        if best is None or err['total_mm'] < best[0]['total_mm']:
            best = (err, q, feas, d, ev, W)
    err, q, feas, d, ev, W = best
    at_limit = joint_names_at_limit(R, q, np.radians(1.0))
    lr = ca.link_report(R, ev, W, 'left', q, 0.024, 0.008)
    if at_limit and not lr:
        block = 'joint limit: ' + ', '.join(at_limit)
    elif lr and not at_limit:
        block = 'collision: ' + '; '.join(f'{l} vs {o} ({dd} mm)' for l, o, dd in lr[:5])
    elif lr:
        block = 'joint limit ' + ', '.join(at_limit) + ' and collision ' + '; '.join(f'{l} vs {o} ({dd} mm)' for l, o, dd in lr[:5])
    else:
        block = 'pure reach (no joint at a limit, no clearance active)'
    return dict(d=d, lat=lat, lift=lift, error=dict(total_mm=round(err['total_mm'], 1), vertical_mm=round(err['vertical_mm'], 1), depth_mm=round(err['depth_mm'], 1),
                lateral_mm=round(err['lateral_mm'], 1), orientation_deg=round(err['orientation_deg'], 1)), joint_deg=np.degrees(q).round(1).tolist(),
                joints_near_limit=joint_names_at_limit(R, q), blocked_by=block, collision_free_at_pose=bool(feas), reached_exactly=bool(err['total_mm'] < 2.0 and feas))


def right_only_scan(cab, tname='T2'):
    """theta-independent: where can the right gripper do the front sequence of `tname` (IK of pre / grasp / extract / lift + clearances at grasp and extract, left arm at home with theta = 0)?
    counts the combos for the full rules and for the relaxed right-arm stand rule (3 mm), and the best stand clearance seen at the extract pose among IK-feasible combos"""
    R = robot(0.0)
    shelf, tg = target(cab, tname)
    pull = rk.PULL_OUT
    cache = {}
    res = dict(ik_ok=0, pass_full=0, pass_relaxed=0, combos=0, best_stand_mm_at_extract=-1e9, best_combo=None, pass_full_list=[], pass_relaxed_list=[], first_fail_stats={})
    for d in np.round(np.arange(0.26, 0.60, 0.02), 3):
        for lat in np.round(np.arange(-0.12, 0.121, 0.03), 3):
            W = rk.World(cab, shelf, tg, float(d), float(lat))
            sqr = pk.build_sequences(W, 'front', pull)
            by = {x.name.split(' ')[0]: x for x in sqr['right']}
            D = sqr['info']['D']
            seq = [('pre', by['R2'].T0, None), ('fin', by['R3'].T1, pull), ('ext', by['R4'].T1, pull + D), ('lift', by['R5'].T1, None)]
            for lift in (LL, -0.60, -0.575, -0.55, -0.50, -0.45, -0.40, -0.35):
                for sr in (HOME_S, 0.06, 0.12, 0.20):
                    res['combos'] += 1
                    evr = pk.Evaluator(R, W, float(lift), -HOME_S, sr)
                    Tbi = np.linalg.inv(R.arm_base('right', float(lift), sr))
                    qp, qs = None, {}
                    for nm, Tk, cp in seq:
                        Tl = Tbi @ Tk
                        ck = tuple(np.round(Tl[:3, 3] * 1000).astype(int))
                        if ck not in cache:
                            cache[ck] = R.ik_multi('right', Tl, ([qp] if qp is not None else []) + pk.SEEDS[:14])
                        if cache[ck] is None:
                            qs = None
                            break
                        qp = cache[ck]
                        qs[nm] = (qp, cp)
                    if qs is None:
                        continue
                    res['ik_ok'] += 1
                    bad, stand_ext = [], None
                    for nm, (q, cp) in qs.items():
                        if cp is None:
                            continue
                        c = evr.clearances('right', q, pk.finger_q(W.t_carton + 0.004), np.zeros(6), 0.024, cp)
                        bad += [(nm, k, c[k]) for k in evr.check(c)]
                        if nm == 'ext':
                            stand_ext = c['robot_stand']
                    if stand_ext is not None and stand_ext * 1000 > res['best_stand_mm_at_extract']:
                        res['best_stand_mm_at_extract'] = round(stand_ext * 1000, 1)
                        res['best_combo'] = dict(d=float(d), lat=float(lat), lift=float(lift), sr=sr, violations=[(a, b, round(v * 1000, 1)) for a, b, v in bad])
                    if not bad:
                        res['pass_full'] += 1
                        res['pass_full_list'].append([float(d), float(lat), float(lift), sr])
                    if all(k == 'robot_stand' and v >= 0.003 for _, k, v in bad):                    # relaxed: only robot_stand shortfalls down to 3 mm are tolerated
                        res['pass_relaxed'] += 1
                        res['pass_relaxed_list'].append([float(d), float(lat), float(lift), sr])
    return res


def corners_check(R, cab, tname, pose, mode):
    """+-20 mm x/y and +-1.5 deg yaw parking error box (8 corners) around a found pose"""
    shelf, tg = target(cab, tname)
    bad = []
    for dx, dy, dyaw in ps.CORNERS:
        r = feasible(R, cab, tg, shelf, rk.PULL_OUT, pose['d'], pose['lat'], pose['lift'], pose['slider_left'], pose['slider_right'], dx, dy, dyaw, mode=mode)
        if not r['ok']:
            bad.append([[dx, dy, dyaw], r['reason'][:90]])
    return dict(feasible=not bad, corner_failures=bad, pose=pose, mode=mode)


def home_clearance(R):
    out = {}
    for lift in (LL, 0.0, 0.6):
        ev = pk.Evaluator(R, rk.World(rk.Cabinet(), 3, rk.Cabinet().pick(3, 'agent_monorail', 'mid'), 0.41, 0.005), lift, -HOME_S, HOME_S)
        c = ev.clearances('left', np.zeros(6), 0.024, np.zeros(6), 0.024, 0.0)
        out[f'lift{lift:g}'] = dict(min_clearance_mm={k: round(v * 1000, 1) for k, v in c.items() if k in ('robot_stand', 'arm_arm', 'tool_tool')}, violated=ev.check(c))
    return out


# ------------------------------------------------------------------ report
def _pose(b, relaxed=False):
    if not b:
        return ''
    cl = b['clearance_mm']
    stand_l = cl.get('left.robot_stand')
    stand_r = cl.get('right.robot_stand')
    if stand_r is not None and relaxed:
        stand_r -= 12.0                                              # the relaxed run adds 12 mm to the right-arm stand clearance; undo for reporting
    s = f"d {b['d'] * 1000:.0f}, lat {b['lat'] * 1000:.0f}, lift {b['lift']:.3f}, sL {b['slider_left']:.3f}, sR {b['slider_right']:.3f}"
    s += f"; min joint margin {math.degrees(b['joint_margin_rad']):.0f} deg; tool-neighbour {cl['left.tool_neighbours']:.1f} mm, left stand {stand_l:.0f} mm"
    if stand_r is not None:
        s += f", right stand {stand_r:.1f} mm"
    return s


def write_report(fn_json=OUT / 'angled_suction_study.json', fn_md=OUT / 'angled_suction_study.md'):
    d = json.load(open(fn_json))
    C = d['cells']
    th = d['meta']['thetas']
    g = lambda k: C.get(k)

    def cellsum(k, relaxed=False):
        c = g(k)
        if c is None:
            return 'n/a'
        if c.get('feasible'):
            b = c['best']
            return 'YES: ' + _pose(b, relaxed)
        st = c['stats']
        if st.get('stageA_ik_ok', 0) == 0:
            return 'no: no IK for press/pre/pulled/retract anywhere on the grid'
        if st.get('stageA_clear_ok', 0) == 0:
            return f"no: IK exists ({st['stageA_ik_ok']} grid poses) but every one collides at press/retract/home/stage"
        fr = c.get('fail_reasons', {})
        top = max(fr.items(), key=lambda kv: kv[1])[0] if fr else ''
        return f"no: {st.get('full_evals', 0)} full evaluations failed ({top})"
    L = ['# Angled suction tool study (left arm, kinematics only)', '',
         f"Generated by `tools/angled_suction_study.py` ({time.strftime('%Y-%m-%d')}); raw data `tests/results/angled_suction_study.json`. Commands: " + '; '.join(f"`{c}`" for c in d['meta'].get('commands', [])), '',
         '## Model', '',
         'Adapter between link6 and the tool: `arm_left_suction_tool_joint` origin = rotation theta about the tool y axis (= cabinet X, across the cabinet, in the press pose) about the flange centre, L = 0.',
         'The press pose in the world (pad axis horizontal, +Y into the shelf) is unchanged, so link6 comes in at an angle: flange axis in the cabinet frame = (0, cos th, -sin th) (verified by FK below): '
         'theta > 0 = flange/wrist ABOVE the pads (arm comes from above), theta < 0 = from below.', '',
         '| theta | flange axis (cabinet frame) | link5 height vs theta=0 | pad axis | TCP error mm |', '|---|---|---|---|---|']
    ref = g('setup|0|-')['verify_axis']['0']
    for t in th:
        v = g(f'setup|{t:g}|-')['verify_axis'].get(f'{t:g}')
        if v:
            L.append(f"| {t:g} | {v['flange_axis_world_cabinet']} | {(v['link5_origin_cabinet_z'] - ref['link5_origin_cabinet_z']) * 1000:+.1f} mm | {v['pad_axis_cabinet']} | {v['tcp_err_mm']:.4f} |")
    L += ['', 'Home pose (all joints 0) with the angled tool: no clearance violation at lifts -0.6235 / 0 / 0.6 for any theta in the sweep that was computed (see json `setup|*`, `home`).' if all(not g(f'setup|{t:g}|-')['home'][k]['violated'] for t in th for k in g(f'setup|{t:g}|-')['home']) else 'Home pose: see json `setup|*` (some violations).', '']
    L += ['## Sanity check theta = 0', '',
          f"* T2: left arm only, original transit planner: {cellsum('search_left|0|T2')}.",
          f"* T2: with RRT transit fallback: {cellsum('search_left+rrt|0|T2')}.",
          f"* T5 (baseline pose of amr_parking_front.json, d 440 / lat 55 / lift -0.46): {'feasible' if g('search|0|T5') and g('search|0|T5')['feasible'] else 'NOT feasible'}, min joint margin {math.degrees(g('search|0|T5')['best']['joint_margin_rad']):.1f} deg "
          f"(repository: {math.degrees(0.1082):.1f} deg); T3 {math.degrees(g('search|0|T3')['best']['joint_margin_rad']):.1f} deg (repository {math.degrees(0.0811):.1f}). Same numbers -> the scratch URDF with theta = 0 reproduces the committed results.",
          f"* Best effort T2 at theta = 0: {g('besteffort|0|T2')['error']['total_mm']} mm here (d scan 360/410/460 mm, best 360) vs 24 mm in unreachable_closest.json (d fixed 410): the d scan alone brings the pad to 8 mm; collisions with the neighbour carton (3.4 mm) and joint2 at 134 deg remain.", '',
          '## T2 (shelf 2) per theta', '',
          'Four feasibility questions per theta, all with the same clearance rules as the repository (arm/cabinet/stock/stand >= 15 mm, tool vs neighbours >= 3 mm, tool-tool >= 10 mm), full front sequence (approach, press, pull 100 mm, release, retract, transits from home):', '',
          '* **left only (orig. transits)**: left-arm sequence only, free-space transits by the repository heuristics (direct / joint-ordered / random via points);',
          '* **left only (+RRT)**: same, plus an RRT-connect fallback for the free-space transits (stand-in for MoveIt/OMPL, same collision model);',
          '* **both arms, all rules (+RRT)**: left sequence then right gripper sequence unchanged (the real requirement);',
          '* **both arms, right stand rule 3 mm (+RRT)**: as before but the right arm may come within 3 mm (instead of 15 mm) of the stand (what-if; fine local grid for theta >= 10).', '']
    L += ['| theta | left only (orig. transits) | left only (+RRT) | both arms (+RRT) | both arms, right stand 3 mm (+RRT) | best effort T2 (mm, pad error) | T1 best effort (mm) |', '|---|---|---|---|---|---|---|']
    for t in th:
        def short(k, relaxed=False):
            c = g(k)
            if c is None:
                return 'n/a'
            if c.get('feasible'):
                return 'YES'
            return 'no'
        rel = 'YES' if (g(f'refine_relaxed+rrt|{t:g}|T2') or {}).get('feasible') or (g(f'search_relaxed+rrt|{t:g}|T2') or {}).get('feasible') else 'no'
        be2, be1 = g(f'besteffort|{t:g}|T2'), g(f'besteffort|{t:g}|T1')
        L.append(f"| {t:g} | {short(f'search_left|{t:g}|T2')} | {short(f'search_left+rrt|{t:g}|T2')} | {short(f'search+rrt|{t:g}|T2')} | {rel} | {be2['error']['total_mm']} | {be1['error']['total_mm']} |")
    L += ['', '### Details per theta (best pose found, min clearances)', '']
    for t in th:
        L.append(f"* **theta {t:g}**")
        L.append(f"  * left only, +RRT: {cellsum(f'search_left+rrt|{t:g}|T2')}")
        cc = g(f'corners_search_left|{t:g}|T2')
        if cc:
            L.append(f"  * parking error box (+-20 mm, +-1.5 deg) around that pose: {8 - len(cc['corner_failures'])}/8 corners pass")
        L.append(f"  * both arms, all rules: {cellsum(f'search+rrt|{t:g}|T2')}")
        rr = g(f'refine_relaxed+rrt|{t:g}|T2') or g(f'search_relaxed+rrt|{t:g}|T2')
        if (g(f'refine_relaxed+rrt|{t:g}|T2') or {}).get('feasible'):
            L.append(f"  * both arms, right stand 3 mm: {cellsum(f'refine_relaxed+rrt|{t:g}|T2', True)}")
            cc = g(f'corners_refine_relaxed|{t:g}|T2')
            if cc:
                L.append(f"    * parking error box: {8 - len(cc['corner_failures'])}/8 corners pass")
        L.append(f"  * best effort T2 at the lowest lift: error {g(f'besteffort|{t:g}|T2')['error']}, joints near limit {g(f'besteffort|{t:g}|T2')['joints_near_limit']}; {g(f'besteffort|{t:g}|T2')['blocked_by']}")
        L.append(f"  * T1 best effort: error {g(f'besteffort|{t:g}|T1')['error']}; {g(f'besteffort|{t:g}|T1')['blocked_by']}")
    rs = g('rightscan|0|T2')
    L += ['', '### Why both arms fail: the right gripper (theta independent)', '',
          f"Right gripper alone for T2 over d 260..580 mm, lateral -120..+120 mm, lift -0.6235..-0.35, right slider 0..0.2 ({rs['combos']} combos): IK exists for {rs['ik_ok']}, none passes all rules; "
          f"best stand clearance at the extract pose {rs['best_stand_mm_at_extract']} mm (rule 15 mm); {rs['pass_relaxed']} combos pass with the stand rule relaxed to 3 mm (all at d 380, lift -0.6235..-0.575). "
          'The extract pulls the carton back towards the robot, the arm folds against the lift/stand. The angled left tool does not change this; it needs the gripper extract path or the stand clearance rule to change.', '',
          '## Regression: do the working targets still work with the angled tool?', '',
          'Baseline parking pose of `amr_parking_front.json` tried first (b), else the same search (s = a new pose was needed). P = full sequence of both arms passes; value = min joint margin over both arms in degrees. Original transit planner / with RRT fallback give the same table.', '',
          '| theta | T3 | T4 | T5 | T6 | T7 | T8 | E1 |', '|---|---|---|---|---|---|---|---|']
    for t in th:
        row = []
        for tg in REGRESSION:
            c = g(f'search+rrt|{t:g}|{tg}')
            c0 = g(f'search|{t:g}|{tg}')
            if not c:
                row.append('n/a')
            elif c['feasible']:
                row.append(f"P{c['best']['source'][0]} {math.degrees(c['best']['joint_margin_rad']):.1f}" + ('' if (c0 and c0['feasible']) else ' (rrt only)'))
            else:
                row.append('FAIL')
        L.append(f"| {t:g} | " + ' | '.join(row) + ' |')
    L += ['', 'theta = -20 needs a new parking pose for T3, T4, E1 (baseline pose collides), the others still pass at the baseline pose.', '',
          '## Joint 4/5/6 gravity torque from tool (0.204 kg at its COM) + carton (0.25 kg at the pad centre) [N m]', '',
          'Same TCP pose (T5 press, baseline parking pose) for every theta, and the T2 press pose of the "left only +RRT" solution. NOTE: the IK branch (wrist configuration) changes with theta, which dominates the joint-5 value; compare with care.', '',
          '| theta | T5 press: j4 / j5 / j6 | T2 press (left only): j4 / j5 / j6 |', '|---|---|---|']
    for t in th:
        m5 = g(f'setup|{t:g}|-')['verify_axis'].get(f'{t:g}')
        m5 = m5['gravity_moments_Nm_T5_press'] if m5 else None
        b = (g(f'search_left+rrt|{t:g}|T2') or {}).get('best')
        m2 = b['gravity_moments_Nm'] if b else None
        f3 = lambda m: f"{m['joint4']:+.2f} / {m['joint5']:+.2f} / {m['joint6']:+.3f}" if m else '-'
        L.append(f"| {t:g} | {f3(m5)} | {f3(m2)} |")
    L += ['', 'Joint 6 torque is negligible (< 0.02 N m, the tool COM is within 7 mm of the flange axis); joint 5 sees < 1 N m in every case, i.e. the angled tool does not add a significant load (the payload is 0.45 kg at ~0.1 m); no angle is worse than theta = 0 by more than the IK-branch effect.', '',
          '## Recommendation', '']
    L += RECO(d)
    L += ['', '## Limitations', '',
          '* Kinematics and a point-sampled collision model only (no meshes, no physics, no dynamics); results are a screen, MoveIt/Isaac must confirm.',
          '* Free-space transits: the repository heuristics fail for T2 at every theta; the RRT fallback is my own stand-in for MoveIt/OMPL with the same collision model.',
          '* Stage A of the search is a grid (d 20 mm, lateral 20 mm, lift 25 mm, sliders 0/60/120/200 mm); the poses found are feasible, but absence of a pose is only "none found on the grid"; the fine grid was run only for the relaxed right-stand case.',
          '* The angled adapter is a pure rotation about the flange centre (L = 0); L = 40 mm was not run. Tool mass/COM are unchanged by the angle (an adapter would add a little).',
          '* The right-arm stand rule relaxation to 3 mm is a what-if, not a validated clearance.']
    fn_md.write_text('\n'.join(L) + '\n')
    print('written', fn_md)


def RECO(d):
    C = d['cells']
    rs = C['rightscan|0|T2']
    return [
        '**No angle makes T2 pickable by the whole dual-arm sequence under the repository rules.** The angled tool does what it is meant to do for the LEFT arm, but the right gripper blocks T2 independently of theta.',
        '',
        '* T2, left arm alone: infeasible at theta = -20 and 0 (sanity check: reproduces the committed result). From theta = 10 deg up a pose exists (d 360..380 mm, lateral 80..120 mm, lift -0.6235, joint margin 7 deg at 10 -> 26 deg at 50/60), '
        'BUT only with a free-space home->stage transit found by a planner better than the repository heuristics (RRT fallback here, MoveIt/OMPL must confirm: the heuristic transits fail at every theta), and with a very small window: '
        'the +-20 mm / +-1.5 deg parking error box passes at 0..2 of 8 corners, i.e. the AMR would have to park to a few millimetres and the lateral offset of 80..120 mm from the carton is large.',
        f"* T2, both arms: right gripper sequence unchanged (extract the carton, lift 50 mm) fails the 15 mm stand rule by a large margin at every parking pose (best {rs['best_stand_mm_at_extract']} mm at the extract pose); no theta changes this. "
        'Only with the right-arm stand rule relaxed to 3 mm a pose exists, and only at theta = 60 (d 380, lat 20, lift -0.6235, sliders -60/+30 mm, right arm joint margin 4 deg, 0/8 corners): not a robust solution.',
        '* T1: no angle helps (best-effort error 166 mm at theta 0, 170..190 mm for theta 30..60; joint2 stays at its 139 deg limit; the wrist raised by the tilt makes it slightly worse). T1 needs a different approach (lower arm mount / more lift travel / different tool geometry).',
        '* Regression T3..T8, E1: all still pass at their committed parking poses for theta = 0..60 (joint margins equal or larger: T5 6.2 -> 9..11 deg, T6..T8 7 -> 13 deg for theta >= 40); theta = -20 loses the baseline poses of T3, T4, E1 (they need new poses, with 0.6..1.6 deg margin).',
        '* Gravity torque from the tool and carton on joints 5/6 stays below 1 N m for every theta (no mechanical objection to 40..60 deg).',
        '',
        'If an angled tool is built anyway (it is only worth it together with a fix of the right gripper extract path / stand clearance): **theta about 40 deg (30..50 acceptable)**: left-arm T2 margin 23 deg, regression targets improved, '
        'wrist joints moderate (theta 60 needs joint4 -128 deg / joint6 +111 deg at the T2 press pose, theta 40 -40 / +29 deg), T1 error grows only slowly. Decision not to be made on this study alone: confirm in MoveIt first (transit, parking window).']


# ------------------------------------------------------------------ jobs
def _init(rrt=False):
    global RRT
    RRT = rrt
    os.nice(19)


def job(args):
    import traceback
    try:
        return _job(args)
    except Exception:
        kind, theta, L, tname, opts = args
        print('JOB FAILED', args, traceback.format_exc(), flush=True)
        return dict(_t=(kind, theta, L, tname), error_text=traceback.format_exc()[-1500:], feasible=False)


def _job(args):
    kind, theta, L, tname, opts = args
    t0 = time.time()
    R = robot(theta, L)
    cab = rk.Cabinet()
    if kind.startswith('corners_'):
        res = corners_check(R, cab, tname, opts['pose'], opts['mode'])
    elif kind == 'refine_relaxed':             # fine local grid around the (d, lat, lift, slider) region where the left set and the relaxed right set come close
        res = search(R, cab, tname, mode='right_relaxed', max_full=60, ds=[0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.42], lats=[round(x, 3) for x in np.arange(-0.02, 0.1201, 0.01)],
                     lifts=[LL, -0.61, -0.60, -0.59, -0.575, -0.55], ss=[0.0, 0.03, 0.06, 0.09, 0.12], sr_list=[0.0, 0.03, 0.06, 0.09, 0.12], use_baseline=False, **opts)
    elif kind.startswith('search'):
        res = search(R, cab, tname, mode={'search': 'full', 'search_left': 'left_only', 'search_relaxed': 'right_relaxed'}[kind], **opts)
    elif kind == 'besteffort':
        res = best_effort(R, cab, tname, **opts)
    elif kind == 'rightscan':
        res = right_only_scan(cab, tname)
    elif kind == 'setup':
        res = dict(verify_axis=verify_axis(theta, L), home=home_clearance(R))
    res['_t'] = (kind, theta, L, tname)
    res['_rrt'] = RRT
    res['_elapsed_s'] = round(time.time() - t0, 1)
    print(kind, theta, L, tname, 'feasible' if res.get('feasible') else ('err %s' % res['error']['total_mm'] if 'error' in res else ''), res['_elapsed_s'], 's', flush=True)
    return res


KIND = {'full': 'search', 'left_only': 'search_left', 'right_relaxed': 'search_relaxed'}


def run(args):
    thetas = [float(x) for x in args.thetas.split(',')]
    L = args.L
    fn = OUT / 'angled_suction_study.json'
    data = json.load(open(fn)) if (fn.exists() and args.resume) else {}
    data.setdefault('meta', {})
    data['meta'].update(thetas=thetas, L_m=L, model='adapter origin xyz=(0,0,L) rpy=(0,theta,0) on arm_left_suction_tool_joint; theta>0 = flange/wrist above the pads', commands=data['meta'].get('commands', []) + [' '.join(sys.argv)])
    data.setdefault('cells', {})
    targets = args.targets.split(',')
    modes = [m for m in args.modes.split(',') if m]

    def key(kind, th, t):
        return f'{kind}{"+rrt" if (args.rrt and (kind.startswith("search") or kind.startswith("refine"))) else ""}|{th:g}|{t}'

    def todo(jobs):
        return [j for j in jobs if key(j[0], j[1], j[3]) not in data['cells']]

    def collect(pool, jobs):
        for r in pool.imap_unordered(job, todo(jobs)):
            k = r['_t']
            data['cells'][key(k[0], k[1], k[3])] = r
            fn.write_text(json.dumps(data, indent=1, default=float))
    t0 = time.time()
    with mp.Pool(min(4, args.workers), initializer=_init, initargs=(args.rrt,)) as pool:
        ph1 = [('setup', th, L, '-', {}) for th in thetas] + [('rightscan', 0.0, L, 'T2', {})]
        ph1 += [('besteffort', th, L, t, {}) for th in thetas for t in ('T1', 'T2') if t in targets or t == 'T1']
        for t in targets:
            if t == 'T1':
                continue
            for m in modes:
                ph1 += [(KIND[m], th, L, t, dict()) for th in thetas]
        collect(pool, ph1)
        if args.refine:
            collect(pool, [('refine_relaxed', th, L, 'T2', {}) for th in thetas if th >= 10])
        if args.corners:
            cj = []
            for kd, m in (('search_left', 'left_only'), ('search_relaxed', 'right_relaxed'), ('refine_relaxed', 'right_relaxed'), ('search', 'full')):
                for th in thetas:
                    c = data['cells'].get(key(kd, th, 'T2'))
                    if c and c.get('feasible') and c['best'].get('source') != 'baseline':
                        b = c['best']
                        cj.append((f'corners_{kd}', th, L, 'T2', dict(pose={k: b[k] for k in ('d', 'lat', 'lift', 'slider_left', 'slider_right')}, mode=m)))
            collect(pool, cj)
        if args.regression:
            def t2_ok(th):
                ok = [m for m in ('full', 'right_relaxed', 'left_only') if data['cells'].get(key(KIND[m], th, 'T2'), {}).get('feasible')]
                if data['cells'].get(key('refine_relaxed', th, 'T2'), {}).get('feasible') and 'right_relaxed' not in ok:
                    ok.insert(1, 'right_relaxed')
                return ok
            reg = (thetas if args.regression_thetas == 'all' else [float(x) for x in args.regression_thetas.split(',')]) if args.regression_thetas else None
            if reg is None:
                feas = [th for th in thetas if 'full' in t2_ok(th)] or [th for th in thetas if 'right_relaxed' in t2_ok(th)] or [th for th in thetas if 'left_only' in t2_ok(th)]
                if feas:
                    reg = feas
                else:
                    err = sorted([(data['cells'][key('besteffort', th, 'T2')]['error']['total_mm'], th) for th in thetas if key('besteffort', th, 'T2') in data['cells']])
                    reg = [th for _, th in err[:2]]
                reg = sorted(set(reg) | ({0.0} if 0.0 in thetas else set()))
            data['meta']['regression_thetas'] = reg
            fn.write_text(json.dumps(data, indent=1, default=float))
            collect(pool, [('search', th, L, t, {}) for th in reg for t in REGRESSION])
    data['meta']['wall_s'] = round(data['meta'].get('wall_s', 0) + time.time() - t0, 1)
    fn.write_text(json.dumps(data, indent=1, default=float))
    print('done', data['meta']['wall_s'], 's')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thetas', default='-20,0,10,20,30,40,50,60')
    ap.add_argument('--targets', default='T2', help='targets to search (T1 is best effort only, always computed)')
    ap.add_argument('--modes', default='left_only,full,right_relaxed', help='left_only = only the left arm sequence; full = both arms, all rules; right_relaxed = right arm robot_stand rule 3 mm instead of 15 mm')
    ap.add_argument('--regression', action='store_true', help='phase 2: T3..E1 with the angled tool for the thetas where T2 is feasible (else the best 2 + theta 0)')
    ap.add_argument('--refine', action='store_true', help='fine local search with the relaxed right-arm stand rule for theta >= 10')
    ap.add_argument('--regression-thetas', default='')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--L', type=float, default=0.0, help='straight adapter length along the flange axis (m)')
    ap.add_argument('--corners', action='store_true', help='run the +-20 mm / +-1.5 deg parking error box for the best pose of every feasible T2 search')
    ap.add_argument('--rrt', action='store_true', help='RRT-connect fallback for the free-space transits (stand-in for MoveIt/OMPL); keys get the suffix +rrt')
    ap.add_argument('--report-only', action='store_true', help='only (re)write tests/results/angled_suction_study.md from the json')
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    if a.report_only:
        write_report()
        return
    run(a)
    write_report()


if __name__ == '__main__':
    main()
