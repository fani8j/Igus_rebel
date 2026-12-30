#!/usr/bin/env python3
"""T2 (shelf 2, accuforce 220 x 250 x 16 mm, middle of a packed row) -- can the RIGHT gripper (SMC LEHF20K2-48 tool) take it FROM THE TOP instead of from the front?  Kinematic study, simulation only.

A  in-place top grasp (no pull): closed-form geometry with the CAD numbers of the cabinet model and of the gripper collision meshes.
B  top-down grasp AFTER a left-suction pull of P mm: the right gripper comes down on the part that sticks out of the shelf (tool axis vertical or tilted about the stroke axis, i.e. approach from above-front),
   clamps the 16 mm thickness, extracts straight out (carton rear end 12 mm in front of the shelf edge, as in t2_two_stop_v7) and lifts 50 mm with the robot lift joint.
   Sweep: pull P, tilt, side of the tilt, grasp point s behind the pulled spine, roll 0/180, AMR stop (d, lat, lift, slider right), every IK branch, stage-pose variants, strict RRT home transit.
   Left arm: suction tool v7 (scratch URDF medicine_v7.urdf), same left sequence as t2_two_stop_v7.py, evaluated for each P.
C  verdict / comparison with the front two-stop plan (tests/results/t2_two_stop_v7.md) in the report.

Existing modules are used as LIBRARIES, unmodified (robot_kin, parking, parking_study, export_plan_ang40, angled_suction_study, t2_two_stop, t2_two_stop_v7, v7_reach_check); the clearance rules are the repository's
(arm/cabinet/stock/stand/AMR/other arm >= 15 mm, tool vs neighbours >= 3 mm, tool-tool >= 10 mm; held carton: slot 0.3 mm while inside the row, 10 mm after, 15 mm to the robot).

  nice -n 19 python3 tools/t2_topdown_study.py all [--workers 4]     # = geom, tool0, left, screen, best, tol, report (about 1 h with 4 workers)
  nice -n 19 python3 tools/t2_topdown_study.py <stage> [--workers 4] # one stage; results are merged into tests/results/t2_topdown_study.json
  python3 tools/t2_topdown_study.py report                           # tests/results/t2_topdown_study.md from the JSON
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import copy
import itertools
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
import export_plan_ang40 as ex40  # noqa: E402
import t2_two_stop as t2  # noqa: E402
import t2_two_stop_v7 as t7  # noqa: E402
import v7_reach_check as v7  # noqa: E402

OUT = HERE.parent / 'tests' / 'results'
JSON = OUT / 't2_topdown_study.json'
MD = OUT / 't2_topdown_study.md'
CAD = HERE.parent.parent.parent / 'cad' / 'medical_box_tooling_v1' / 'gripper_tool'
SL_HOME, SR_HOME = t2.SL_HOME, t2.SR_HOME
HOME = np.zeros(6)
G_NOM = rk.G_NOM                                   # stop face above the top edge (4 mm)
STOP_OFF = rk.GRIP_TCP - rk.GRIP_STOP              # TCP -> stop face along the tool axis (25.7 mm)
STOP_HALF = 0.0275                                 # half width of the crossbar along the tool y axis
PRE_BACK = 0.070                                   # pre pose: this far back along the tool axis
STAGE_UPS = (0.12, 0.08, 0.04, 0.0)
SLOT_MIN, STATIC_B, ROBOT_C = 0.0003, 0.010, 0.015
LIM = dict(arm_cabinet=pk.CLR_ARM, arm_blocks=pk.CLR_ARM, arm_carton=pk.CLR_ARM, tool_cabinet=pk.CLR_TOOL_CAB, tool_neighbours=pk.CLR_TOOL_NB, robot_amr=pk.CLR_ARM, robot_stand=pk.CLR_ARM,
           arm_arm=pk.CLR_ARM, tool_tool=pk.CLR_TOOL_TOOL)
HELD_RULES = ('carton_static', 'carton_stand', 'carton_amr', 'carton_left')
LIFT_STEP = t2.LIFT_STEP
D_MARGIN = 0.012                                   # carton rear end this far in front of the shelf front edge after the extract (as t2_extract_study MARGIN_A)
JM_MIN_DEG = 3.0
STEP_FILL = 3
PATH_STEP = pk.STEP
_S = {}


# ====================================================================== setup / helpers
def setup():
    if 'R' not in _S:
        np.random.seed(11)
        R = v7.robot()
        for l in R.link:
            R.col_points(l)
        _S['R'] = R
        _S['cab'] = rk.Cabinet()
        shelf, box, which = ps.TARGETS['T2']
        _S['tg'] = _S['cab'].pick(shelf, box, which)
        _S['shelf'] = shelf
    return _S['R']


def save(d):
    JSON.write_text(json.dumps(d, indent=1, default=float))


def load():
    return json.load(open(JSON)) if JSON.exists() else {}


def merge(key, val):
    d = load()
    d[key] = val
    save(d)


def Rtool(theta_deg, sig=1, roll=0.0):
    """gripper orientation in the cabinet frame: tool x = +X_c (stroke axis across the carton thickness), tool z (approach, flange -> fingertips) = (0, sig sin th, -cos th): vertical down for th = 0,
    fingertips pointing into the cabinet for sig = +1 (approach from above-front, body outside), tool y = z x x.  roll = rotation about the tool z axis (jaws are symmetric, the SMC body is not)"""
    th = math.radians(theta_deg)
    z = np.array([0.0, sig * math.sin(th), -math.cos(th)])
    x = np.array([1.0, 0.0, 0.0])
    y = np.cross(z, x)
    Rm = np.column_stack([x, y, z])
    return Rm @ rk.Rz(roll)


def cfg_name(c):
    return f"P{c['P'] * 1000:.0f}_th{c['sig'] * c['theta']:+.0f}_s{c['s'] * 1000:.1f}_roll{c['roll']:.0f}"


def build_keys(W, cfg):
    """key poses of the right sequence in the cabinet frame"""
    tg = W.target
    cx, cy, cz = tg['c']
    h, l, t = W.h, W.l, W.t_carton
    P, s, th, sig = cfg['P'], cfg['s'], cfg['theta'], cfg['sig']
    Rc = Rtool(th, sig, math.radians(cfg['roll']))
    zt = Rc[:, 2]
    top = cz + h / 2
    spine_p = cy - l / 2 - P
    G = cfg.get('G', G_NOM)
    z_tcp = top + G - STOP_OFF * math.cos(math.radians(th)) + STOP_HALF * math.sin(math.radians(th))      # lowest point of the stop face G above the top edge
    fin = np.array([cx, spine_p + s, z_tcp])
    pre = fin - PRE_BACK * zt
    y_rear0 = cy + l / 2 - P
    y_stop = min(W.cab.boxes[f'Shelf_0{W.shelf}'][0][1], cy - l / 2) - D_MARGIN              # rear end 12 mm in front of the shelf front edge (shelf front 0.05, neighbours' spines 0.07)
    D = max(0.0, y_rear0 - y_stop)
    return dict(Rc=Rc, fin=fin, pre=pre, ext=fin + np.array([0.0, -D, 0.0]), D=D, top=top, spine_p=spine_p, t_pre=pk.finger_q(pk.open_gap(t + 0.004)), t_cl=pk.finger_q(t))


def obb_cab(P_c, c, half):
    return rk.obb_dist_pts(P_c, c, np.eye(3), half)


class Ctx:
    """world + cached evaluators for one stop pose (+ parking error)"""

    def __init__(self, d, lat, dx=0.0, dy=0.0, dyaw=0.0):
        setup()
        self.R, self.cab, self.tg = _S['R'], _S['cab'], _S['tg']
        self.W = rk.World(self.cab, _S['shelf'], self.tg, d, lat, dx, dy, dyaw)
        self.W.cab, self.W.shelf = self.cab, _S['shelf']
        self.d, self.lat = d, lat
        h, l, t = self.W.h, self.W.l, self.W.t_carton
        self.half = np.array([t / 2, l / 2, h / 2])
        sp = 0.008
        xs, ys, zs = (np.linspace(-a, a, max(2, int(math.ceil(2 * a / sp)) + 1)) for a in self.half)
        self.cp = np.array([(x, y, z) for x in xs for y in ys for z in zs if (abs(abs(x) - self.half[0]) < 1e-9 or abs(abs(y) - self.half[1]) < 1e-9 or abs(abs(z) - self.half[2]) < 1e-9)])
        names = list(self.W.static)
        self.sn = names
        self.sc = np.array([self.W.static[k][0] for k in names])
        self.sh = np.array([self.W.static[k][1] for k in names])
        self.isc = np.array([k.startswith('cab:') for k in names])
        self._ev = {}

    def ev(self, lift, sl, sr, Lq=None):
        k = (round(lift, 5), round(sl, 5), round(sr, 5), None if Lq is None else tuple(np.round(Lq, 4)))
        if k not in self._ev:
            if len(self._ev) > 60:
                self._ev.clear()
            e = ex40.StrictRRTEvaluator(self.R, self.W, lift, sl, sr)
            e.Lq = HOME if Lq is None else np.asarray(Lq)
            e.hold = Lq is not None                          # hold variant: the left suction tool touches the carton by design -> only the left ARM counts for carton_left
            e.Ao, e.To = self.R.arm_points('left', e.Tb['left'], e.Lq, None)
            e.Lall = np.vstack([e.Ao, e.To])
            e.Ltree = None
            self._ev[k] = e
        return self._ev[k]


_CTX = {}


def get_ctx(d, lat, dx=0.0, dy=0.0, dyaw=0.0):
    k = (round(d, 5), round(lat, 5), dx, dy, dyaw)
    if k not in _CTX:
        if len(_CTX) > 6:
            _CTX.clear()
        _CTX[k] = Ctx(d, lat, dx, dy, dyaw)
    return _CTX[k]


def clr(ctx, ev, q, fingers, c_carton, held, phase=None):
    """clearances [m] of the right arm + gripper at q with the carton OBB centred at c_carton (cabinet frame); held -> also the held-carton rules"""
    W, R = ctx.W, ctx.R
    A, Tt = R.arm_points('right', ev.Tb['right'], q, fingers)
    A, Tt = A[::2], Tt[::2]
    out = {}
    d = W.static_dist(A)
    out['arm_cabinet'] = min(v for k, v in d.items() if k.startswith('cab:'))
    out['arm_blocks'] = min([v for k, v in d.items() if k.startswith('carton:')] or [9.9])
    Ac = (A - W.t) @ W.R
    out['arm_carton'] = float(obb_cab(Ac, c_carton, ctx.half).min())
    d = W.static_dist(Tt)
    out['tool_cabinet'] = min(v for k, v in d.items() if k.startswith('cab:'))
    out['tool_neighbours'] = min([v for k, v in d.items() if k.startswith('carton:')] or [9.9])
    Pp = np.vstack([A[len(A) // 4:], Tt])[::2]
    out['robot_amr'] = float(ev.amr_tree.query(Pp)[0].min())
    out['robot_stand'] = float(ev.stand_tree.query(Pp)[0].min())
    if ev.Ltree is None:
        ev.Ltree = cKDTree(ev.Lall)
        ev.LTtree = cKDTree(ev.To)
    out['arm_arm'] = float(ev.Ltree.query(A[::2])[0].min())
    out['tool_tool'] = float(ev.LTtree.query(Tt[::2])[0].min())
    if held:
        Pc = ctx.cp + c_carton
        dd = np.maximum(np.abs(Pc[:, None, :] - ctx.sc[None, :, :]) - ctx.sh[None, :, :], 0.0)
        dist = np.linalg.norm(dd, axis=2).min(axis=0)
        out['carton_static'] = float(dist.min())                      # cabinet and neighbours
        out['carton_cabinet'] = float(dist[ctx.isc].min())
        out['carton_neighbours'] = float(dist[~ctx.isc].min())
        for nm, P_ in (('carton_stand', ev.static['stand']), ('carton_amr', ev.static['amr']), ('carton_left', ev.Ao if ev.hold else ev.Lall)):
            out[nm] = float(obb_cab((P_ - W.t) @ W.R, c_carton, ctx.half).min())
    return out


def violations(c, phase):
    bad = [k for k, v in LIM.items() if c[k] < v]
    if 'carton_static' in c:
        if c['carton_static'] < (SLOT_MIN if phase == 'A' else STATIC_B):
            bad.append('carton_static')
        for k in ('carton_stand', 'carton_amr', 'carton_left'):
            if c[k] < ROBOT_C:
                bad.append(k)
    return bad


def slack_update(sl, c, phase):
    for k, lim in LIM.items():
        sl[k] = min(sl.get(k, 9e9), (c[k] - lim) * 1000)
    if 'carton_static' in c:
        sl['carton_static'] = min(sl.get('carton_static', 9e9), (c['carton_static'] - (SLOT_MIN if phase == 'A' else STATIC_B)) * 1000)
        for k in ('carton_stand', 'carton_amr', 'carton_left'):
            sl[k] = min(sl.get(k, 9e9), (c[k] - ROBOT_C) * 1000)


def jmargin(R, q):
    return float(np.min(np.minimum(q - R.qmin['right'], R.qmax['right'] - q)))


# ====================================================================== one right-arm sequence
def run_branch(ctx, ev, cfg, pose, K, q_start, start_T, stage_leg, Lq=None, dense=1, rec=False):
    """stage/pre -> pre -> fin (descend, fingers t+4) -> clamp -> extract D (carton held) -> lift 50 mm by the lift joint.  Fails at the first violation.
    returns dict(ok, stage, rules, slack, jm, q_fin, ...)"""
    R, W = ctx.R, ctx.W
    sl_, sr_, lift = pose['sl'], pose['sr'], pose['lift']
    t_pre, t_cl = K['t_pre'], K['t_cl']
    Rc = K['Rc']
    c0 = np.array(W.target['c'], float) + np.array([0.0, -cfg['P'], 0.0])               # pulled carton centre (cabinet)
    slack, jm = {}, 9.9
    trace = []
    q = q_start

    def Tw(p):
        return W.T_world(Rc, p)

    def chk(q_, fingers, c_, held, phase, stage):
        nonlocal jm
        jm = min(jm, jmargin(R, q_))
        c = clr(ctx, ev, q_, fingers, c_, held, phase)
        slack_update(slack, c, phase)
        bad = violations(c, phase)
        return bad, c

    def walk(T0, T1, qq, fingers, carton_fn, held, phase, stage, step=None):
        nonlocal q
        qs, ok, why, mj = ev.ik_path('right', T0, T1, qq, step or PATH_STEP)
        if not ok:
            return False, dict(stage=stage, rules=['ik'], why=why)
        idx = list(range(0, len(qs), STEP_FILL * dense)) + [len(qs) - 1]
        for i in idx:
            f = (i + 1) / len(qs)
            bad, c = chk(qs[i], fingers, carton_fn(f), held, phase, stage)
            if bad:
                return False, dict(stage=stage, rules=bad, why=str({b: round(c[b] * 1000, 1) for b in bad}), at=f)
        q = qs[-1]
        if rec:
            trace.append(dict(stage=stage, qs=qs, fingers=fingers, centres=[carton_fn((i + 1) / len(qs)) for i in range(len(qs))], held=held, phase=phase, lift=lift))
        return True, None

    stat = lambda f: c0
    # stage -> pre
    if stage_leg:
        ok, info = walk(start_T, Tw(K['pre']), q, t_pre, stat, False, 'A', 'stage->pre')
        if not ok:
            return dict(ok=False, jm=jm, slack=slack, **info)
    else:
        bad, c = chk(q, t_pre, c0, False, 'A', 'pre')
        if bad:
            return dict(ok=False, jm=jm, slack=slack, stage='pre', rules=bad, why=str({b: round(c[b] * 1000, 1) for b in bad}))
    q_pre = q
    ok, info = walk(Tw(K['pre']), Tw(K['fin']), q, t_pre, stat, False, 'A', 'descend')
    if not ok:
        return dict(ok=False, jm=jm, slack=slack, **info)
    q_fin = q
    bad, c = chk(q, t_cl, c0, True, 'A', 'clamp')
    if bad:
        return dict(ok=False, jm=jm, slack=slack, stage='clamp', rules=bad, why=str({b: round(c[b] * 1000, 1) for b in bad}))
    if cfg.get('upto') == 'clamp':                       # hold variant: the sequence is only checked up to the clamp (the left suction tool is still on the carton)
        return dict(ok=True, jm=jm, slack=slack, q_pre=q_pre, q_fin=q_fin, q_ext=q_fin, D=0.0, **({'trace': trace} if rec else {}))
    D = K['D']
    if D > 1e-6:
        ok, info = walk(Tw(K['fin']), Tw(K['ext']), q, t_cl, lambda f: c0 + np.array([0.0, -D * f, 0.0]), True, 'A', 'extract')
        if not ok:
            return dict(ok=False, jm=jm, slack=slack, **info)
    q_ext = q
    c_ext = c0 + np.array([0.0, -D, 0.0])
    nl = 6
    if rec:
        trace.append(dict(stage='lift', qs=[q] * nl, fingers=t_cl, centres=[c_ext + np.array([0.0, 0.0, LIFT_STEP * (i + 1) / nl]) for i in range(nl)], held=True, phase='B', lift=[lift + LIFT_STEP * (i + 1) / nl for i in range(nl)]))
    for i in range(1, nl + 1):
        dz = LIFT_STEP * i / nl
        e2 = ctx.ev(lift + dz, sl_, sr_, Lq)
        jm = min(jm, jmargin(R, q))
        c = clr(ctx, e2, q, t_cl, c_ext + np.array([0.0, 0.0, dz]), True, 'B')
        slack_update(slack, c, 'B')
        bad = violations(c, 'B')
        if bad:
            return dict(ok=False, jm=jm, slack=slack, stage='lift', rules=bad, why=str({b: round(c[b] * 1000, 1) for b in bad}))
    out = dict(ok=True, jm=jm, slack=slack, q_pre=q_pre, q_fin=q_fin, q_ext=q_ext, D=D)
    if rec:
        out['trace'] = trace
    return out


STAGE_ORDER = ['ik', 'pre', 'stage->pre', 'descend', 'clamp', 'extract', 'lift', 'transit', 'ok']


def eval_right(cfg, pose, err=(0.0, 0.0, 0.0), level='path', Lq=None, rec=False, dense=1):
    """level 'path': enumerate IK branches at the pre pose (no home transit); 'full': stage variants + strict-RRT home -> stage transit.  Returns dict(ok, ... best branch)"""
    ctx = get_ctx(pose['d'], pose['lat'], *err)
    ev = ctx.ev(pose['lift'], pose['sl'], pose['sr'], Lq)
    W = ctx.W
    K = build_keys(W, cfg)
    ups = (0.0,) if level == 'path' else STAGE_UPS
    best = None
    for up in ups:
        Tpre = W.T_world(K['Rc'], K['pre'])
        Tstage = W.T_world(K['Rc'], K['pre'] + np.array([0.0, 0.0, up]))
        sols = ev.ik_all('right', Tstage, pk.SEEDS)
        if not sols:
            cand = dict(ok=False, stage='ik', rules=['no IK at the %s pose' % ('stage' if up else 'pre')], jm=None, slack={})
            best = cand if best is None else best
            continue
        for q1 in sols:
            r = run_branch(ctx, ev, cfg, pose, K, q1, Tstage, up > 0, Lq, dense, rec)
            if r['ok'] and level == 'full':
                # home -> stage: strict RRT transit (carton pulled, fingers pre-closed), left arm at its q
                qs = ev.transit('right', HOME, q1, K['t_pre'], ev.Lq, 0.024, cfg['P'])
                if qs is None:
                    r = dict(ok=False, stage='transit', rules=['no collision-free home->stage transit (direct, joint-ordered, via points, RRT)'], jm=r['jm'], slack=r['slack'])
                else:
                    r['transit_n'] = len(qs)
                    if rec:
                        r['transit_qs'] = qs
                    r['stage_up'] = up
                    tj = ev.check
                    jmt = 9.9
                    for qq in qs:
                        jmt = min(jmt, jmargin(ctx.R, qq))
                        c = ev.clearances('right', qq, K['t_pre'], ev.Lq, 0.024, cfg['P'])
                        for k, lim in LIM.items():
                            r['slack'][k] = min(r['slack'].get(k, 9e9), (c[k] - lim) * 1000)
                    r['jm'] = min(r['jm'], jmt)
                    r['q_stage'] = q1
            if r['ok']:
                r['branch_q_deg'] = np.degrees(q1).round(1).tolist()
                if best is None or not best.get('ok') or r['jm'] > best['jm']:
                    best = r
                    best['stage_up'] = up
            else:
                if best is None or (not best.get('ok') and STAGE_ORDER.index(r['stage']) > STAGE_ORDER.index(best['stage'])):
                    best = r
    best = best or dict(ok=False, stage='ik', rules=['no IK'], jm=None, slack={})
    best['D_mm'] = round(K['D'] * 1000, 1)
    return best


# ====================================================================== part A: closed-form geometry
def stage_geom():
    setup()
    cab, tg, W = _S['cab'], _S['tg'], None
    shelf = _S['shelf']
    h, l, t = rk.BOX_DIMS[tg['box']]
    cx, cy, cz = tg['c']
    top = cz + h / 2
    board_above = cab.boxes[f'Shelf_0{shelf + 1}'][0][2]
    board_below_top = cab.boxes[f'Shelf_0{shelf}'][1][2]
    items = sorted(cab.cartons[f'Shelf_0{shelf}'], key=lambda it: it['c'][0])
    xs = [it['c'][0] for it in items if it['box'] == tg['box']]
    pitch = float(np.median(np.diff(sorted(xs))))
    W = rk.World(cab, shelf, tg, 0.4, 0.0)
    nb = {k: v for k, v in W.static.items() if k.startswith('carton:Shelf_%02d:' % shelf)}
    gaps = []
    for k, (c, half) in nb.items():
        lo, hi = c - half, c + half
        gaps.append(dict(block=k, x_lo_mm=round(lo[0] * 1000, 2), x_hi_mm=round(hi[0] * 1000, 2), y_lo_mm=round(lo[1] * 1000, 1), y_hi_mm=round(hi[1] * 1000, 1)))
    left_edge = max(v['x_hi_mm'] for v in gaps if v['x_hi_mm'] < cx * 1000)
    right_edge = min(v['x_lo_mm'] for v in gaps if v['x_lo_mm'] > cx * 1000)
    slot_mm = right_edge - left_edge
    import trimesh
    mesh = {}
    for f in ('finger_left_foot', 'finger_left_column', 'finger_left_ledge', 'finger_left_block', 'finger_pad_left', 'base_top_stop_bar', 'base_smc_body_1', 'base_gripper_plate', 'base_flange_disc'):
        m = trimesh.load(str(CAD / 'meshes' / 'collision' / (f + '.stl')))
        b = m.bounds * 1000
        zo = 150.0 if f.startswith('finger_') else 0.0                       # finger meshes are in the finger joint frame (origin z = 150 mm of link6)
        mesh[f] = dict(x_mm=[round(b[0][0], 1), round(b[1][0], 1)], y_mm=[round(b[0][1], 1), round(b[1][1], 1)], z_mm=[round(b[0][2] + zo, 1), round(b[1][2] + zo, 1)])
    headroom = (board_above - top) * 1000
    z_edge_tool = 167.5 + G_NOM * 1000                       # box top edge in the tool z (stop face 167.5 + 4 mm)
    # height of each tool part above the carton top edge in the registered grasp (tool z grows toward the fingertips; the edge is at z_edge_tool): nearest / farthest point
    above_edge = {k: [round(z_edge_tool - v['z_mm'][1], 1), round(z_edge_tool - v['z_mm'][0], 1)] for k, v in mesh.items()}
    width_x = {k: round(v['x_mm'][1] - v['x_mm'][0], 1) for k, v in mesh.items()}
    # minimum extent of the tool ABOVE the top edge in every registered grasp: the stop face is G above the edge (bar 8.5 mm), the jaw plane / feet 14.5 .. 21.5 mm above it, the SMC body end face 25.8 mm above it
    res = dict(
        carton_mm=dict(height=h * 1000, depth=l * 1000, thickness=t * 1000), carton_top_z_m=round(top, 4), shelf_board_above_underside_z_m=round(board_above, 4), headroom_above_carton_mm=round(headroom, 1),
        shelf_clear_height_mm=round(cab.clear[shelf] * 1000, 1), pitch_mm=round(pitch * 1000, 2), slot_between_neighbour_blocks_mm=round(slot_mm, 2), gap_per_side_mm=round((slot_mm - t * 1000) / 2, 2),
        neighbour_blocks=gaps, spine_y_m=round(cy - l / 2, 4), shelf_front_y_m=cab.boxes[f'Shelf_0{shelf}'][0][1], mesh_bounds_tool_frame=mesh, tool_z_of_edge_mm=z_edge_tool, tool_part_height_above_edge_mm_nearest_farthest=above_edge,
        tool_part_width_x_mm=width_x, finger_thickness_mm=dict(pad_tpu=3.0, block=12.6, column=6.0, crossbar=3.0), pad_zone_s_range_mm=[17.5, 67.5], fingers_s_range_mm=[14.3, 70.7], pre_tip_above_edge_mm=10.0)
    # lateral and vertical verdict numbers
    blk, col, pad = 12.6, 6.0, 3.0
    res['argument'] = dict(
        lateral=f"the pads close on the 16 mm thickness, so each finger body (block {blk} mm, column {col} mm, plus the {pad} mm TPU pad on the carton side) has to slide down NEXT to the carton faces, but the free slot beside T2 is only {(slot_mm - t * 1000) / 2:.2f} mm per side "
                f"(neighbours at pitch {pitch * 1000:.0f} mm for {t * 1000:.0f} mm cartons, blocks {left_edge:.1f} / {right_edge:.1f} mm in x): short by >= {col + pad - (slot_mm - t * 1000) / 2:.1f} mm per side even for the thinnest part, {blk + pad - (slot_mm - t * 1000) / 2:.1f} mm for the block",
        vertical=f"headroom above T2 = {headroom:.1f} mm (board underside z {board_above:.3f} m, carton top {top:.3f} m); registered grasp: crossbar {above_edge['base_top_stop_bar'][0]:.1f} .. {above_edge['base_top_stop_bar'][1]:.1f} mm above the edge, feet {above_edge['finger_left_foot'][0]:.1f} .. {above_edge['finger_left_foot'][1]:.1f} mm "
                 f"(57 mm wide), SMC body {above_edge['base_smc_body_1'][0]:.1f} .. {above_edge['base_smc_body_1'][1]:.1f} mm, flange disc up to {above_edge['base_flange_disc'][1]:.1f} mm; the pre-close step wants the fingertips >= 10 mm above the edge; the 15 mm tool-cabinet rule leaves "
                 f"{headroom - 15:.0f} mm (negative) of the headroom",
        footprint=f"the whole tool footprint (fingers incl. chamfers s {14.3:.1f} .. {70.7:.1f} mm, body 25 .. 60, plate 11.5 .. 73.5, disc 6.5 .. 78.5 mm behind the spine) lies in y = {(cy - l / 2) * 1000 + 6.5:.0f} .. {(cy - l / 2) * 1000 + 78.5:.0f} mm, i.e. entirely UNDER the board above "
                  f"(front edge y = {cab.boxes[f'Shelf_0{shelf}'][0][1] * 1000:.0f} mm) and inside the stocked row of shelf {shelf + 1}",
        verdict='NOT POSSIBLE in place: the lateral slot is 0.5 mm per side against >= 9 mm needed, the vertical headroom is 9 mm against >= 14.5 mm (feet) .. 25.8 mm (body) + the 15 mm rule, and the tool footprint lies under the board. A tilt about the stroke axis changes nothing laterally '
                 'and moves the fingertips deeper into the row. The minimum pull is therefore set by the tool footprint in front of the board (see tool0).')
    return res


def stage_tool0():
    """robot-independent necessary condition: the gripper alone (base + fingers) against cabinet boards / stock / neighbours at the pre and clamp pose, as function of P, tilt, s, roll"""
    R = setup()
    cab, tg = _S['cab'], _S['tg']
    W = rk.World(cab, _S['shelf'], tg, 0.40, 0.0)
    W.cab, W.shelf = cab, _S['shelf']
    rows = []
    t0 = time.time()
    for P in [x / 1000 for x in range(20, 241, 10)]:
        for th, sig in [(0, 1), (15, 1), (30, 1), (45, 1), (15, -1), (30, -1)]:
            for s in (0.020, 0.0425, 0.060):
                for roll in (0.0, 180.0):
                    cfg = dict(P=P, theta=th, sig=sig, s=s, roll=roll)
                    K = build_keys(W, cfg)
                    worst = dict(tool_cabinet=9.9, tool_neighbours=9.9)
                    bad_where = {}
                    for nm, p in (('pre', K['pre']), ('fin', K['fin'])):
                        Tcp = W.T_world(K['Rc'], p)
                        Tl6 = Tcp @ rk.Tmat(None, [0, 0, -rk.GRIP_TCP])
                        f = K['t_pre'] if nm == 'pre' else K['t_cl']
                        qd = {'arm_right_finger_left_joint': f, 'arm_right_finger_right_joint': f}
                        T = R.subtree('arm_right_link6', Tl6, qd)
                        pts = np.vstack([R.col_points(l) @ T[l][:3, :3].T + T[l][:3, 3] for l in ('arm_right_gripper_base', 'arm_right_finger_left', 'arm_right_finger_right')])
                        d = W.static_dist(pts)
                        tc = min(v for k, v in d.items() if k.startswith('cab:'))
                        tn = min([v for k, v in d.items() if k.startswith('carton:')] or [9.9])
                        worst['tool_cabinet'] = min(worst['tool_cabinet'], tc)
                        worst['tool_neighbours'] = min(worst['tool_neighbours'], tn)
                        bad_where[nm] = (round(tc * 1000, 1), round(tn * 1000, 1))
                    ok = worst['tool_cabinet'] >= pk.CLR_TOOL_CAB and worst['tool_neighbours'] >= pk.CLR_TOOL_NB
                    rows.append(dict(P_mm=round(P * 1000), theta=th, sig=sig, s_mm=round(s * 1000, 1), roll=roll, ok=bool(ok), tool_cabinet_mm=round(worst['tool_cabinet'] * 1000, 1),
                                     tool_neighbours_mm=round(worst['tool_neighbours'] * 1000, 1), at=bad_where))
    pmin = {}
    for r in rows:
        k = f"th{r['sig'] * r['theta']:+d}_s{r['s_mm']}"
        if r['ok'] and (k not in pmin or r['P_mm'] < pmin[k]):
            pmin[k] = r['P_mm']
    print('tool0', len(rows), 'rows', round(time.time() - t0), 's; min P per (tilt, s) with the tool alone clear:', pmin, flush=True)
    return dict(rows=rows, pmin_mm=pmin)


# ====================================================================== left arm: which pulls P can the v7 suction tool do?
def left_job(a):
    P, pose, dx, dy, dyaw, rrt = a
    R = setup()
    cab, tg = _S['cab'], _S['tg']
    W = rk.World(cab, _S['shelf'], tg, pose['d'], pose['lat'], dx, dy, dyaw)
    seqs = pk.build_all(W, 'front', P)
    ev = (ex40.StrictRRTEvaluator if rrt == 'strict' else asu.RRTEvaluator)(R, W, pose['lift'], pose['sl'], SR_HOME)
    ev.left_only = True
    try:
        r = ev.evaluate(seqs, record=False)
    except Exception as ex:  # noqa: BLE001
        return dict(P=P, pose=pose, ok=False, why=f'error {ex}'[:100])
    if not r['ok']:
        why = ' | '.join(r.get('all_reasons', [str(r.get('reason'))]))[:400]
        return dict(P=P, pose=pose, ok=False, why=why)
    kq = r['left'].get('key_q', {})
    return dict(P=P, pose=pose, ok=True, jm_deg=math.degrees(r['left']['jmargin']), clr_mm={k: round(v * 1000, 1) for k, v in r['left']['clr'].items()},
                slack_mm=round(min((v - LIM[k]) * 1000 for k, v in r['left']['clr'].items() if k in LIM), 1), q_pulled=[float(x) for x in kq['L3 pull']] if 'L3 pull' in kq else None, rrt=rrt)


LEFT_P = (0.100, 0.115, 0.130, 0.145, 0.160, 0.190)


def stage_left(a):
    R = setup()
    t0 = time.time()
    grid = [dict(d=d, lat=lat, lift=lift, sl=sl) for d in np.round(np.arange(0.34, 0.5201, 0.02), 3) for lat in (0.08, 0.12, 0.16) for lift in (-0.6235,) for sl in (SL_HOME, -0.03, -0.06, -0.09)]
    res = {}
    with mp.Pool(min(4, a.workers)) as pool:
        for P in LEFT_P:
            rr = pool.map(left_job, [(P, g, 0.0, 0.0, 0.0, 'coarse') for g in grid], chunksize=2)
            ok = [r for r in rr if r['ok']]
            ok.sort(key=lambda r: -r['jm_deg'])
            why = {}
            for r in rr:
                if not r['ok']:
                    for part in r['why'].split(' | '):                  # every stage variant's failure: segment name + violated rule / cause
                        seg = part.split(':')[1].strip()[:26] if ':' in part else part[:26]
                        cause = 'collision ' + part.split('collision')[1].split(']')[0][:40] if 'collision [' in part else ('no IK' if 'no IK' in part else ('branch flip' if 'branch flip' in part else ('transit' if 'transit' in part else part[-30:])))
                        key = f'{seg} / {cause}'
                        why[key] = why.get(key, 0) + 1
            conf = []
            if ok:                                             # confirm the best ones with the strict RRT (as t2_two_stop_v7)
                cand = ok[:6]
                conf = pool.map(left_job, [(P, r['pose'], 0.0, 0.0, 0.0, 'strict') for r in cand], chunksize=1)
            res[f'{P * 1000:.0f}'] = dict(P_mm=round(P * 1000), n_grid=len(grid), n_ok_screen=len(ok), best_screen=ok[:6], ok_poses=[dict(pose=r['pose'], jm_deg=round(r['jm_deg'], 1), slack_mm=r['slack_mm']) for r in ok], confirmed_strict_rrt=conf, why_fail_counts=dict(sorted(why.items(), key=lambda kv: -kv[1])[:8]),
                                          d_range_ok_mm=[round(min(r['pose']['d'] for r in ok) * 1000), round(max(r['pose']['d'] for r in ok) * 1000)] if ok else None)
            print('left P', P, 'screen ok', len(ok), '/', len(grid), 'strict ok', sum(c['ok'] for c in conf), '/', len(conf), round(time.time() - t0), 's', flush=True)
            merge('left', res)
    return res


def lefthold_job(a):
    """left sequence TRUNCATED after the pull (L0 .. L3): can the suction tool reach and hold the carton at the pulled pose, ignoring the 100 mm retract that hits the stand?"""
    P, pose = a
    R = setup()
    cab, tg = _S['cab'], _S['tg']
    W = rk.World(cab, _S['shelf'], tg, pose['d'], pose['lat'])
    ev = asu.RRTEvaluator(R, W, pose['lift'], pose['sl'], SR_HOME)
    why = []
    for k, sq in enumerate(pk.build_all(W, 'front', P)):
        r = ev.run_arm('left', sq['left'][:5], HOME, 0.024, False)
        if r['ok']:
            return dict(P=P, pose=pose, ok=True, jm_deg=math.degrees(r['jmargin']), clr_mm={kk: round(v * 1000, 1) for kk, v in r['clr'].items()}, q_pulled=[float(x) for x in r['key_q']['L3 pull']])
        why.append(f"v{k} {r['reason'].split(' (all')[0][:70]}")
    return dict(P=P, pose=pose, ok=False, why=' | '.join(why)[:300])


def stage_lefthold(a):
    setup()
    t0 = time.time()
    grid = [dict(d=d, lat=lat, lift=-0.6235, sl=sl) for d in np.round(np.arange(0.34, 0.5201, 0.02), 3) for lat in (0.08, 0.12, 0.16) for sl in (SL_HOME, -0.03, -0.06, -0.09)]
    res = {}
    with mp.Pool(min(4, a.workers)) as pool:
        for P in ([float(x) / 1000 for x in a.holdp.split(',')] if a.holdp else (0.130, 0.145, 0.160, 0.190)):
            rr = pool.map(lefthold_job, [(P, g) for g in grid], chunksize=2)
            ok = [r for r in rr if r['ok']]
            why = {}
            for r in rr:
                if not r['ok']:
                    for part in r['why'].split(' | '):
                        k2 = part.split(':')[0][3:20] + ':' + ('no IK' if 'no IK' in part else ('branch flip' if 'branch flip' in part else ('collision ' + part.split('collision')[1][:30] if 'collision' in part else part[-28:])))
                        why[k2] = why.get(k2, 0) + 1
            ok.sort(key=lambda r: -r['jm_deg'])
            res[f'{P * 1000:.0f}'] = dict(P_mm=round(P * 1000), n_grid=len(grid), n_ok=len(ok), best=[dict(pose=r['pose'], jm_deg=round(r['jm_deg'], 1)) for r in ok[:3]], ok_poses=[dict(pose=r['pose'], jm_deg=round(r['jm_deg'], 1), q_pulled=r['q_pulled']) for r in ok], why_fail_counts=dict(sorted(why.items(), key=lambda kv: -kv[1])[:6]))
            print('lefthold P', P, 'ok', len(ok), '/', len(grid), round(time.time() - t0), 's', flush=True)
    d0 = load().get('lefthold', {}) if a.holdp else {}
    d0.update(res)
    merge('lefthold', d0)


# ====================================================================== right screen
def screen_job(a):
    cfg, pose = a
    try:
        r = eval_right(cfg, pose, level='path')
    except Exception as ex:  # noqa: BLE001
        return dict(cfg=cfg, pose=pose, ok=False, stage='error', rules=[str(ex)[:80]])
    keep = {k: v for k, v in r.items() if k in ('ok', 'stage', 'rules', 'jm', 'slack', 'D_mm', 'why', 'branch_q_deg')}
    keep['cfg'], keep['pose'] = cfg, pose
    if keep.get('jm') is not None:
        keep['jm_deg'] = math.degrees(keep['jm'])
    keep.pop('jm', None)
    return keep


def right_cfgs(coarse=True):
    out = []
    for P in (0.100, 0.115, 0.130, 0.145, 0.160, 0.190):
        for th, sig in ((0, 1), (15, 1), (30, 1), (45, 1), (15, -1), (30, -1)):
            for s in (0.020, 0.0425):
                if P - 0.0 < 0:          # placeholder
                    continue
                out.append(dict(P=P, theta=th, sig=sig, s=s, roll=0.0))
    return out


def right_grid():
    return [dict(d=float(d), lat=float(lat), lift=float(lift), sl=SL_HOME, sr=float(sr)) for d in np.round(np.arange(0.30, 0.6201, 0.02), 3) for lat in (-0.04, 0.0, 0.04, 0.08, 0.12)
            for lift in (-0.6235, -0.57, -0.5, -0.4) for sr in (SR_HOME, 0.06, 0.105, 0.15, 0.20)]


EXT = Path('/media/farhan/My Passport/igus_nvidia/t2_topdown_study_screen.json')       # raw screen results (large) live on the external drive
if not EXT.parent.exists():
    EXT = Path('/tmp/t2_topdown_study_screen.json')


def load_screen():
    return json.load(open(EXT))['results']


def summarize_screen(res):
    """compact summary of the raw screen: per (P, tilt, s) counts of passes and of the stage / rules where the best IK branch of each failing cell stopped"""
    from collections import Counter
    per = {}
    for r in res:
        c = r['cfg']
        k = cfg_name(c)
        e = per.setdefault(k, dict(P_mm=round(c['P'] * 1000), theta=c['sig'] * c['theta'], s_mm=round(c['s'] * 1000, 1), n=0, n_ok=0, n_ok_jm3=0, fail=Counter(), best=None))
        e['n'] += 1
        if r['ok']:
            e['n_ok'] += 1
            if r['jm_deg'] >= JM_MIN_DEG:
                e['n_ok_jm3'] += 1
                if e['best'] is None or score(r) > score(e['best']):
                    e['best'] = r
        else:
            e['fail'][r['stage'] + ':' + ','.join(sorted(r.get('rules', [])))[:50]] += 1
    out = []
    for k, e in per.items():
        e['fail'] = dict(e['fail'].most_common(6))
        if e['best'] is not None:
            e['best'] = dict(pose=e['best']['pose'], jm_deg=round(e['best']['jm_deg'], 1), worst_slack_mm=round(worst_slack(e['best']), 1), worst_rule=worst_rule(e['best']))
        out.append(dict(cfg=k, **e))
    byP = {}
    for r in res:
        P = round(r['cfg']['P'] * 1000)
        e = byP.setdefault(P, dict(n=0, n_ok=0, n_ok_jm3=0, fail=Counter(), fail_rules=Counter()))
        e['n'] += 1
        if r['ok']:
            e['n_ok'] += 1
            e['n_ok_jm3'] += r['jm_deg'] >= JM_MIN_DEG
        else:
            e['fail'][r['stage']] += 1
            for ru in r.get('rules', []):
                e['fail_rules'][ru if r['stage'] != 'ik' or ru == 'ik' else 'no IK'] += 1
    for e in byP.values():
        e['fail'] = dict(e['fail'].most_common())
        e['fail_rules'] = dict(e['fail_rules'].most_common(8))
    return dict(per_cfg=out, per_P=byP)


def store_screen(res, n_jobs, elapsed):
    EXT.write_text(json.dumps(dict(results=res), default=float))
    top = sorted([r for r in res if r['ok'] and r['jm_deg'] >= JM_MIN_DEG], key=score, reverse=True)[:60]
    merge('screen', dict(n_jobs=n_jobs, elapsed_s=elapsed, raw_file=str(EXT), n_pass=sum(r['ok'] for r in res), n_pass_jm3=sum(1 for r in res if r['ok'] and r['jm_deg'] >= JM_MIN_DEG),
                         grid=dict(d=[0.30, 0.62, 0.02], lat=[-0.04, 0.0, 0.04, 0.08, 0.12], lift=[-0.6235, -0.57, -0.5, -0.4], sr=[SR_HOME, 0.06, 0.105, 0.15, 0.20], sl=SL_HOME), summary=summarize_screen(res), top=top))


def stage_screen(a):
    setup()
    t0 = time.time()
    cfgs = right_cfgs()
    grid = right_grid()
    if a.limit:
        cfgs = cfgs[:a.limit]
    print('screen: configs', len(cfgs), 'cells', len(grid), '->', len(cfgs) * len(grid), 'sequences', flush=True)
    jobs = [(c, g) for c in cfgs for g in grid]
    res = []
    with mp.Pool(min(4, a.workers)) as pool:
        for i, r in enumerate(pool.imap(screen_job, jobs, chunksize=8)):
            res.append(r)
            if (i + 1) % 2000 == 0:
                print(i + 1, '/', len(jobs), round(time.time() - t0), 's, ok so far', sum(x['ok'] for x in res), flush=True)
    store_screen(res, len(jobs), round(time.time() - t0))
    return res


# ====================================================================== candidate ranking, refinement, full sequence
def worst_slack(r):
    sl = {k: v for k, v in r.get('slack', {}).items() if k != 'carton_static'}
    return min(sl.values()) if sl else -1e9


def worst_rule(r):
    sl = {k: v for k, v in r.get('slack', {}).items() if k != 'carton_static'}
    return min(sl, key=sl.get) if sl else None


def score(r):
    """robustness score of a passing sequence: worst slack [mm] over all clearance rules (excl. the structural 0.2 mm slot slack of the carton in its row); joint margin must be >= 3 deg"""
    if not r['ok'] or r.get('jm_deg', 0) < JM_MIN_DEG:
        return -1e9
    return worst_slack(r)


def full_job(a):
    cfg, pose, err, level, Lq = a
    try:
        r = eval_right(cfg, pose, err=err, level=level, Lq=Lq, rec=False)
    except Exception as ex:  # noqa: BLE001
        return dict(cfg=cfg, pose=pose, ok=False, stage='error', rules=[str(ex)[:80]], err=err)
    keep = {k: v for k, v in r.items() if k in ('ok', 'stage', 'rules', 'jm', 'slack', 'D_mm', 'why', 'branch_q_deg', 'stage_up', 'transit_n')}
    keep.update(cfg=cfg, pose=pose, err=err, level=level)
    if keep.get('jm') is not None:
        keep['jm_deg'] = math.degrees(keep['jm'])
    keep.pop('jm', None)
    return keep


def neighbours(cfg, pose):
    """local refinement set around a passing (cfg, pose)"""
    out = []
    for dd in (-0.02, -0.01, 0.0, 0.01, 0.02):
        for dl in (-0.02, 0.0, 0.02):
            for dsr in (-0.02, 0.0, 0.02):
                for dlift in (0.0, 0.02):
                    p = dict(pose, d=round(pose['d'] + dd, 4), lat=round(pose['lat'] + dl, 4), sr=round(min(0.26, max(0.0, pose['sr'] + dsr)), 4), lift=round(max(-0.6235, pose['lift'] + dlift), 4))
                    out.append((cfg, p))
    return out


def stage_best(a):
    """refine the screen's best poses (finer d / lat / sr, grasp point s, roll), then run the FULL sequence (stage variants + strict RRT home transit) on the best ones"""
    setup()
    t0 = time.time()
    d = load()
    scr = [r for r in load_screen() if r['ok'] and r['jm_deg'] >= JM_MIN_DEG]
    scr.sort(key=score, reverse=True)
    print('screen passes', len(scr), flush=True)
    seeds = []
    seen = set()
    cnt = {}
    for r in scr:                                       # best 4 distinct (tilt, side, s) per pull P
        k = (r['cfg']['P'], r['cfg']['theta'], r['cfg']['sig'], r['cfg']['s'])
        if k not in seen and cnt.get(r['cfg']['P'], 0) < a.nseeds:
            seen.add(k)
            cnt[r['cfg']['P']] = cnt.get(r['cfg']['P'], 0) + 1
            seeds.append(r)
    jobs = []
    for r in seeds:
        for roll in (0.0, 180.0):
            for s in sorted({r['cfg']['s'], 0.020, 0.030, 0.0425, 0.055}):
                cfg = dict(r['cfg'], roll=roll, s=s)
                jobs += neighbours(cfg, r['pose'])
    uniq = {}
    for cfg, p in jobs:
        uniq[(cfg_name(cfg), tuple(sorted(p.items())))] = (cfg, p)
    jobs = list(uniq.values())
    print('refine jobs', len(jobs), flush=True)
    with mp.Pool(min(4, a.workers)) as pool:
        ref = pool.map(screen_job, jobs, chunksize=8)
        good = [r for r in ref if r['ok'] and r['jm_deg'] >= JM_MIN_DEG]
        good.sort(key=score, reverse=True)
        print('refine passes', len(good), '/', len(ref), round(time.time() - t0), 's', flush=True)
        # full sequence (stage variants + strict-RRT home transit): best 16 per P of two groups: 'any' grasp point and 's30' = pad centre >= 30 mm behind the spine (pad fully on the carton)
        fulls = []
        for grp, sel in (('any', lambda r: True), ('s30', lambda r: r['cfg']['s'] >= 0.030 - 1e-9)):
            for P in sorted({r['cfg']['P'] for r in good}):
                cands = [r for r in good if r['cfg']['P'] == P and sel(r)][:16]
                if not cands:
                    fulls.append(dict(group=grp, P_mm=round(P * 1000), tried=0, n_ok=0, best=[], fail_stages={}))
                    continue
                res = pool.map(full_job, [(r['cfg'], r['pose'], (0.0, 0.0, 0.0), 'full', None) for r in cands], chunksize=1)
                res_ok = [x for x in res if x['ok']]
                res_ok.sort(key=score, reverse=True)
                fulls.append(dict(group=grp, P_mm=round(P * 1000), tried=len(res), n_ok=len(res_ok), best=res_ok[:3], fail_stages=_tally(res)))
                print('full', grp, 'P', P, 'ok', len(res_ok), '/', len(res), round(time.time() - t0), 's', flush=True)
    merge('best', dict(n_seed=len(seeds), n_refine=len(ref), n_refine_pass=len(good), refine_top=good[:40], refine_by_P={f'{P * 1000:.0f}': [r for r in good if r['cfg']['P'] == P][:20] for P in sorted({r['cfg']['P'] for r in good})}, refine_by_P_s30={f'{P * 1000:.0f}': [r for r in good if r['cfg']['P'] == P and r['cfg']['s'] >= 0.030 - 1e-9][:20] for P in sorted({r['cfg']['P'] for r in good})}, full=fulls, elapsed_s=round(time.time() - t0)))


def _tally(res):
    t = {}
    for r in res:
        if not r['ok']:
            k = r['stage'] + ':' + ','.join(sorted(r.get('rules', [])))[:60]
            t[k] = t.get(k, 0) + 1
    return t


# ====================================================================== AMR move between two stops (pulled carton P), whole robot with both arms at home
def amr_check_P(R, cab, stop1, stop2, P, order='drive_then_slide'):
    shelf, box, which = ps.TARGETS['T2']
    tg = cab.pick(shelf, box, which)
    sts, dist, tsec = t2.amr_states(stop1, stop2, order=order)
    worst = {}
    for (d, lat, lift, sl, sr, lab) in sts:
        W = rk.World(cab, shelf, tg, d, lat)
        stat = R.static_points(lift, sl, sr)
        Al, Tl = R.arm_points('left', R.arm_base('left', lift, sl), HOME, None)
        Ar, Tr = R.arm_points('right', R.arm_base('right', lift, sr), HOME, 0.024)
        for gname, Pt in dict(amr=stat['amr'], stand=stat['stand'], left_arm=Al, left_tool=Tl, right_arm=Ar, right_tool=Tr).items():
            dd_ = W.static_dist(Pt)
            for nm, v in (('cabinet', min(v for k, v in dd_.items() if k.startswith('cab:'))), ('neighbours', min([v for k, v in dd_.items() if k.startswith('carton:')] or [9.9])), ('pulled_carton', W.carton_dist(Pt, P))):
                k = f'{gname}->{nm}'
                if v < worst.get(k, (9.9, None))[0]:
                    worst[k] = (float(v), f'{lab} d={d:.3f} lat={lat:.3f} lift={lift:.3f} sl={sl:.3f} sr={sr:.3f}')
    mn = min(v for v, _ in worst.values())
    return dict(order=order, distance_mm=round(dist * 1000, 1), time_s=round(tsec, 1), min_clearance_mm=round(mn * 1000, 1), ok=bool(mn >= pk.CLR_ARM),
                worst={k: dict(mm=round(v * 1000, 1), at=at) for k, (v, at) in sorted(worst.items(), key=lambda kv: kv[1][0])[:5]})


# ====================================================================== pairing with the left arm: single stop vs two stops
SL_LIST = (SL_HOME, -0.03, -0.06, -0.09)


def stage_pair(a):
    """for every P: (1) single stop = a right-feasible (d, lat, lift) at which the left pull is also feasible (left slider free, left home before the right phase); (2) two stops = best left stop + best right stop + AMR move check"""
    R = setup()
    d = load()
    L, B = d['left'], d['best']
    cab = _S['cab']
    out = {}
    with mp.Pool(min(4, a.workers)) as pool:
        for key, Ld in L.items():
            P = Ld['P_mm'] / 1000
            ent = dict(P_mm=Ld['P_mm'], left_n_ok=Ld['n_ok_screen'], left_strict_ok=sum(c['ok'] for c in Ld['confirmed_strict_rrt']))
            rc = B['refine_by_P_s30'].get(key, [])
            fl = [f for f in B['full'] if f['P_mm'] == Ld['P_mm'] and f['group'] == 's30']
            ent['right_refine_pass'] = len(rc)
            ent['right_full_ok'] = fl[0]['n_ok'] if fl else 0
            ent['right_best'] = fl[0]['best'][0] if fl and fl[0]['best'] else None
            single = None
            ok_poses = Ld.get('ok_poses') or Ld['best_screen']
            cells = {}
            for q_ in ok_poses:
                pz = q_['pose']
                cells.setdefault((round(pz['d'], 4), round(pz['lat'], 4), round(pz['lift'], 4)), []).append(q_)
            if cells:
                cand, seen = [], set()                       # right screen passes (pad fully on the carton) at a (d, lat, lift) where the left pull also passes
                for r in sorted((r for r in load_screen() if r['ok'] and r['jm_deg'] >= JM_MIN_DEG and abs(r['cfg']['P'] - P) < 1e-9 and r['cfg']['s'] >= 0.030 - 1e-9), key=score, reverse=True):
                    kc = (round(r['pose']['d'], 4), round(r['pose']['lat'], 4), round(r['pose']['lift'], 4))
                    if kc in cells and (kc, r['cfg']['theta'], r['cfg']['sig'], r['cfg']['s']) not in seen:
                        seen.add((kc, r['cfg']['theta'], r['cfg']['sig'], r['cfg']['s']))
                        cand.append((kc, r))
                    if len(cand) >= 8:
                        break
                ent['single_stop_tried'] = len(cand)
                ent['single_stop_left_cells'] = len(cells)
                for kc, r in cand:
                    for rr_ in [dict(r, cfg=dict(r['cfg'], roll=ro)) for ro in (r['cfg']['roll'], 180.0 - r['cfg']['roll'])]:
                        rf = full_job((rr_['cfg'], rr_['pose'], (0.0, 0.0, 0.0), 'full', None))
                        if not rf['ok'] or rf.get('jm_deg', 0) < JM_MIN_DEG:
                            continue
                        for lp in sorted(cells[kc], key=lambda x: (-x['slack_mm'], -x['jm_deg']))[:2]:
                            conf = left_job((P, lp['pose'], 0.0, 0.0, 0.0, 'strict'))
                            if conf['ok']:
                                single = dict(right=rf, left=lp, left_strict=conf)
                                break
                        if single:
                            break
                    if single:
                        break
            ent['single_stop'] = single
            two = None
            conf = [c for c in Ld['confirmed_strict_rrt'] if c['ok']]
            if conf and ent['right_best']:
                lb = max(conf, key=lambda c: (min(c['slack_mm'], 5.0), c['jm_deg']))
                rb = ent['right_best']
                s1 = dict(d=lb['pose']['d'], lat=lb['pose']['lat'], lift=lb['pose']['lift'], sl=lb['pose']['sl'], sr=SR_HOME)
                s2 = dict(d=rb['pose']['d'], lat=rb['pose']['lat'], lift=rb['pose']['lift'], sl=rb['pose']['sl'], sr=rb['pose']['sr'])
                amr = {o: amr_check_P(R, cab, s1, s2, P, o) for o in ('drive_then_slide', 'slide_then_drive')}
                two = dict(left=lb, right=rb, stop1=s1, stop2=s2, amr=amr, move_mm=dict(d=round((s2['d'] - s1['d']) * 1000, 1), lat=round((s2['lat'] - s1['lat']) * 1000, 1), dlift=round((s2['lift'] - s1['lift']) * 1000, 1)))
            ent['two_stop'] = two
            out[key] = ent
            print('pair P', key, 'single', bool(single), 'two', bool(two), flush=True)
    merge('pair', out)


def stage_holdpair(a):
    """hold variant (single stop): the left arm keeps the carton at the pulled pose (suction on) while the right gripper comes down and clamps; the right sequence is checked up to the clamp with the left arm AT its pulled pose
    (arm_arm 15 mm, tool_tool 10 mm).  The left arm's retract after the clamp is NOT part of this check (it is the step that fails above 130 mm, see the left table)."""
    setup()
    d = load()
    LHd = d.get('lefthold') or {}
    raw = load_screen()
    out = {}
    with mp.Pool(min(4, a.workers)) as pool:
        for key, v in sorted(LHd.items(), key=lambda kv: int(kv[0])):
            P = int(key) / 1000
            cells = {}
            for q_ in v.get('ok_poses', []):
                pz = q_['pose']
                cells.setdefault((round(pz['d'], 4), round(pz['lat'], 4), round(pz['lift'], 4)), []).append(q_)
            cand, seen = [], set()
            for r in sorted((r for r in raw if r['ok'] and r['jm_deg'] >= JM_MIN_DEG and abs(r['cfg']['P'] - P) < 1e-9 and r['cfg']['s'] >= 0.030 - 1e-9), key=score, reverse=True):
                kc = (round(r['pose']['d'], 4), round(r['pose']['lat'], 4), round(r['pose']['lift'], 4))
                kk = (kc, r['cfg']['theta'], r['cfg']['sig'], r['cfg']['s'], r['pose']['sr'])
                if kc in cells and kk not in seen:
                    seen.add(kk)
                    cand.append((kc, r))
                if len(cand) >= 40:
                    break
            jobs = []
            for kc, r in cand:
                for lq in sorted(cells[kc], key=lambda x: -x['jm_deg'])[:2]:
                    jobs.append((dict(r['cfg'], upto='clamp'), dict(r['pose'], sl=lq['pose']['sl']), (0.0, 0.0, 0.0), 'path', np.array(lq['q_pulled'])))
            res = pool.map(full_job, jobs, chunksize=2) if jobs else []
            okr = sorted([x for x in res if x['ok'] and x.get('jm_deg', 0) >= JM_MIN_DEG], key=score, reverse=True)
            out[key] = dict(P_mm=int(key), left_hold_cells=len(cells), right_candidates=len(cand), tried=len(res), n_ok=len(okr), best=okr[:2], fail_stages=_tally(res))
            print('holdpair P', key, 'cells', len(cells), 'tried', len(res), 'ok', len(okr), flush=True)
    merge('holdpair', out)


def stage_choose(a):
    """choose the plan to carry on with: among the pulls P the left arm can do, single stop preferred, else two stops; largest worst slack of the right sequence"""
    setup()
    d = load()
    pair = d['pair']
    opts = []
    for key, ent in pair.items():
        if ent['single_stop']:
            opts.append(dict(P_mm=ent['P_mm'], mode='single stop', right=ent['single_stop']['right'], left_pose=ent['single_stop']['left']['pose'], left=ent['single_stop']['left_strict'], stop1=None, stop2=None, amr=None))
        elif ent['two_stop']:
            t = ent['two_stop']
            opts.append(dict(P_mm=ent['P_mm'], mode='two stops', right=t['right'], left_pose=t['left']['pose'], left=t['left'], stop1=t['stop1'], stop2=t['stop2'], amr=t['amr']))
    if not opts:
        merge('chosen', None)
        return
    for o in opts:
        o['score'] = score(o['right'])
        o['pad_coverage'] = pad_coverage(o['right']['cfg'])
        o['tip_margin_mm'] = round((0.195 - o['right']['cfg']['P'] - 0.05) * 1000, 1)        # CoM (125 mm behind the spine) minus the shelf front edge (y = 50 mm): negative = the carton tips when released
    ch = max(opts, key=lambda o: (o['mode'] == 'single stop', o['score']))
    merge('chosen_options', [dict(P_mm=o['P_mm'], mode=o['mode'], score=round(o['score'], 1), pad_coverage=o['pad_coverage'], tip_margin_mm=o['tip_margin_mm'], cfg=o['right']['cfg'], pose=o['right']['pose'], left_pose=o['left_pose'], right_jm_deg=round(o['right']['jm_deg'], 1), left_jm_deg=round(o['left']['jm_deg'], 1)) for o in opts])
    ch['cfg'], ch['pose'] = ch['right']['cfg'], ch['right']['pose']
    merge('chosen', ch)
    print('chosen P', ch['P_mm'], ch['mode'], ch['cfg'], ch['pose'], 'score', round(ch['score'], 1), flush=True)


# ====================================================================== pad coverage of the tilted grasp (pad rectangle vs the carton face that is outside the row)
def pad_coverage(cfg):
    setup()
    cab, tg = _S['cab'], _S['tg']
    W = rk.World(cab, _S['shelf'], tg, 0.40, 0.0)
    K = build_keys(W, cfg)
    Rc, fin = K['Rc'], K['fin']
    yv, zv = Rc[:, 1], Rc[:, 2]
    n = 0
    hit = 0
    for u in np.linspace(-0.025, 0.025, 26):                    # pad width along the tool y (50 mm)
        for v in np.linspace(-0.0225, 0.0225, 24):               # pad length along the tool z (45 mm), centred on the TCP
            p = fin + u * yv + v * zv
            n += 1
            hit += bool((p[1] >= K['spine_p']) and (p[1] <= 0.07 - pk.CLR_TOOL_NB) and (p[2] <= K['top']))
    return round(hit / n, 3)


# ====================================================================== parking tolerance of the chosen pair
def tol_job(a):
    kind, cfg, P, pose, dx, dy, dyaw = a
    if kind == 'right':
        r = full_job((cfg, pose, (dx, dy, dyaw), 'full', None))
        return dict(kind=kind, dx=dx, dy=dy, dyaw=dyaw, ok=bool(r['ok'] and r.get('jm_deg', 0) >= JM_MIN_DEG), why=(r.get('stage', '') + ' ' + ','.join(r.get('rules', [])))[:90] if not r['ok'] else ('joint margin %.1f deg' % r.get('jm_deg', 0) if r.get('jm_deg', 0) < JM_MIN_DEG else ''), jm_deg=r.get('jm_deg'))
    r = left_job((P, pose, dx, dy, dyaw, 'strict'))
    return dict(kind=kind, dx=dx, dy=dy, dyaw=dyaw, ok=r['ok'], why=r.get('why', '')[:90], jm_deg=r.get('jm_deg'))


TOL_BOXES = [(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.5)]


def stage_tol(a):
    setup()
    d = load()
    ch = d['chosen']
    cfg, pr, pl, P = ch['right']['cfg'], ch['right']['pose'], ch.get('left_pose'), ch['right']['cfg']['P']
    res = {}
    with mp.Pool(min(4, a.workers)) as pool:
        for kind, pose in (('right', pr), ('left', pl)):
            if pose is None:
                continue
            res[kind] = {}
            for mm, deg in TOL_BOXES:
                jobs = [(kind, cfg, P, pose, sx * mm / 1000, sy * mm / 1000, sw * deg) for sx in (-1, 1) for sy in (-1, 1) for sw in (-1, 1)]
                rr = pool.map(tol_job, jobs, chunksize=1)
                res[kind][f'{mm}mm_{deg}deg'] = dict(mm=mm, deg=deg, n_pass=sum(r['ok'] for r in rr), min_jm_deg=min([r['jm_deg'] for r in rr if r['ok'] and r.get('jm_deg') is not None] or [None]) if rr else None,
                                                      fails=[(r['dx'], r['dy'], r['dyaw'], r['why']) for r in rr if not r['ok']][:4])
                print('tol', kind, mm, deg, res[kind][f'{mm}mm_{deg}deg']['n_pass'], '/8', flush=True)
        # the left (pull) arm at the other options' stop-1 poses: how much the tolerance box shrinks with the pull length
        res['left_by_P'] = {}
        for o in d.get('chosen_options', []):
            if o['P_mm'] == ch['P_mm']:
                continue
            res['left_by_P'][str(o['P_mm'])] = {}
            for mm, deg in TOL_BOXES:
                jobs = [('left', o['cfg'], o['P_mm'] / 1000, o['left_pose'], sx * mm / 1000, sy * mm / 1000, sw * deg) for sx in (-1, 1) for sy in (-1, 1) for sw in (-1, 1)]
                rr = pool.map(tol_job, jobs, chunksize=1)
                res['left_by_P'][str(o['P_mm'])][f'{mm}mm_{deg}deg'] = dict(n_pass=sum(r['ok'] for r in rr))
                print('tol left P', o['P_mm'], mm, deg, res['left_by_P'][str(o['P_mm'])][f'{mm}mm_{deg}deg']['n_pass'], '/8', flush=True)
    merge('tol', res)


# ====================================================================== dense recheck (3 mm hull / real-mesh surface samples, every path sample, joint interpolation <= 0.02 rad)
def recheck_trace(ctx, cfg, pose, tr, Lq, jstep=0.02):
    ev0 = None
    worst = {}
    nchk, viol = 0, []
    prev = HOME if tr[0]['stage'] == 'transit' else np.asarray(tr[0]['qs'][0])
    for seg in tr:
        qs = seg['qs']
        for i, q in enumerate(qs):
            lift = seg['lift'][i] if isinstance(seg['lift'], list) else seg['lift']
            ev = ctx.ev(lift, pose['sl'], pose['sr'], Lq)
            k = max(1, int(math.ceil(np.max(np.abs(q - prev)) / jstep))) if seg['stage'] != 'lift' else 1
            for j in range(1, k + 1):
                qi = prev + (q - prev) * (j / k)
                c = clr(ctx, ev, qi, seg['fingers'], seg['centres'][i], seg['held'], seg['phase'])
                slack_update(worst, c, seg['phase'])
                nchk += 1
                bad = violations(c, seg['phase'])
                if bad:
                    viol.append((seg['stage'], i, bad))
            prev = q
    return dict(n_checked=nchk, n_violations=len(viol), violations=viol[:6], min_slack_mm={k: round(v, 2) for k, v in worst.items()})


def use_robot(Rb):
    _S.clear()
    _S['R'] = Rb
    _S['cab'] = rk.Cabinet()
    _S['shelf'] = ps.TARGETS['T2'][0]
    _S['tg'] = _S['cab'].pick(*ps.TARGETS['T2'])
    _CTX.clear()


def stage_dense(a):
    """re-run the chosen right sequence (planner model, 2.5 mm path steps, every sample) and re-check ALL its samples (home -> stage transit incl.) with the joint interpolation between samples at <= 0.02 rad under three point sets:
    (a) the planner's thinned samples, (b) 3 mm hull-surface points, (c) 3 mm real-mesh points (the q samples are those of (a); only the collision geometry is denser)"""
    global STEP_FILL, PATH_STEP
    d = load()
    ch = d['chosen']
    cfg, pose = ch['cfg'], ch['pose']
    out = {}
    STEP_FILL, PATH_STEP = 1, 0.0025
    np.random.seed(11)
    _S.clear()
    setup()
    _CTX.clear()
    t0 = time.time()
    r = eval_right(cfg, pose, level='full', rec=True)
    if not r['ok']:
        merge('dense', dict(planner_points=dict(ok=False, why='re-run with 2.5 mm steps fails: %s %s' % (r.get('stage'), r.get('rules')))))
        STEP_FILL, PATH_STEP = 3, pk.STEP
        return
    ctx = get_ctx(pose['d'], pose['lat'])
    K = build_keys(ctx.W, cfg)
    c0 = np.array(ctx.W.target['c'], float) + np.array([0.0, -cfg['P'], 0.0])
    segs = [dict(stage='transit', qs=r['transit_qs'], fingers=K['t_pre'], centres=[c0] * len(r['transit_qs']), held=False, phase='A', lift=pose['lift'])] + r['trace']
    qall = [q for seg in segs for q in seg['qs']]
    steps = [float(np.max(np.abs(b_ - a_))) for a_, b_ in zip(qall[:-1], qall[1:])]
    arr = np.array(qall)
    jm_per_joint = np.degrees(np.min(np.minimum(arr - ctx.R.qmin['right'], ctx.R.qmax['right'] - arr), axis=0))
    info = dict(jm_deg=round(math.degrees(r['jm']), 2), jm_per_joint_deg=[round(float(x), 1) for x in jm_per_joint], n_waypoints=len(qall), max_joint_step_rad=round(max(steps), 4), D_mm=round(K['D'] * 1000, 1), stage_up=r.get('stage_up'),
                q_stage_deg=np.degrees(r['q_stage']).round(1).tolist(), q_pre_deg=np.degrees(r['q_pre']).round(1).tolist(), q_clamp_deg=np.degrees(r['q_fin']).round(1).tolist(), q_extract_end_deg=np.degrees(r['q_ext']).round(1).tolist(),
                planner_slack_mm_path=dict((k, round(v, 2)) for k, v in r['slack'].items()))
    for label, mesh in (('planner_points', None), ('hull_3mm', False), ('mesh_3mm', True)):
        t1 = time.time()
        if mesh is not None:
            np.random.seed(11)
            Rd = t7.DenseRobot(urdf_path=v7.V7_URDF)
            Rd.mesh = mesh
            use_robot(Rd)
        ctx = get_ctx(pose['d'], pose['lat'])
        rc = recheck_trace(ctx, cfg, pose, segs, None)
        out[label] = dict(ok=rc['n_violations'] == 0, joint_interp_recheck=rc, slack_mm=rc['min_slack_mm'], seconds=round(time.time() - t1), **(info if mesh is None else {}))
        print('dense', label, json.dumps({k: v for k, v in out[label].items() if k in ('ok', 'seconds')}), json.dumps(rc['min_slack_mm'])[:200], flush=True)
        merge('dense', out)
    STEP_FILL, PATH_STEP = 3, pk.STEP


# ====================================================================== report
RULES = ['arm_cabinet', 'arm_blocks', 'arm_carton', 'tool_cabinet', 'tool_neighbours', 'robot_amr', 'robot_stand', 'arm_arm', 'tool_tool', 'carton_static', 'carton_stand', 'carton_amr', 'carton_left']


def _tilt(c):
    return f"{c['sig'] * c['theta']:+d} deg" if c['theta'] else '0 deg'


def _slack_line(sl):
    return ', '.join(f"{k} {sl[k]:.1f}" for k in RULES if k in sl)


def _md_table(head, rows):
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]


def report():
    d = load()
    base = json.load(open(OUT / 't2_two_stop_v7.json'))
    g, T0, L, LH, S, B, PR, CH, TL, DN = (d.get(k) for k in ('geom', 'tool0', 'left', 'lefthold', 'screen', 'best', 'pair', 'chosen', 'tol', 'dense'))
    CO = d.get('chosen_options', [])
    o = []
    w = o.append
    Ps = sorted(int(k) for k in L)
    pmax_left = max([int(k) for k, v in L.items() if any(c['ok'] for c in v['confirmed_strict_rrt'])] or [0])
    pfail_left = min([int(k) for k in L if int(k) > pmax_left] or [0])
    b_jm, b_stand = base['stop2_eval']['jm_deg'], base['stop2_eval']['extract_worst_slack_mm']
    b_tol2 = {k: v['n_pass'] for k, v in base['stop2_tolerance'].items()}
    b_tol1 = {k: v['n_pass'] for k, v in base['stop1_tolerance_chosen'].items()}
    tilt_pass = {}                                                   # passes with joint margin >= 3 deg per (P, tilt)
    for e in S['summary']['per_cfg']:
        k = (e['P_mm'], e['theta'])
        tilt_pass[k] = tilt_pass.get(k, 0) + e['n_ok_jm3']
    w('# T2 top-down grasp with the right gripper: in place, and after a left-suction pull (kinematic study, simulation only)')
    w('')
    w(f"Generated by `tools/t2_topdown_study.py` ({time.strftime('%Y-%m-%d')}); raw data `tests/results/t2_topdown_study.json` (the {(Path(S['raw_file']).stat().st_size / 1e6 if Path(S['raw_file']).exists() else float('nan')):.0f} MB raw pose-screen list is on the external drive: `{S['raw_file']}`). Same clearance model and rules as `t2_two_stop_v7.md` "
      '(arm/cabinet/stock/stand/AMR/other arm >= 15 mm, tool vs neighbours >= 3 mm, tool-tool >= 10 mm; held carton: 0.3 mm to the row while it is inside, 10 mm to the cabinet after, 15 mm to the robot), real suction tool v7 on the left arm '
      '(scratch URDF `medicine_v7.urdf`), real LEHF20K2-48 gripper collision meshes on the right arm, stand-in strict RRT (edges/path 0.02 rad) for the free-space transits. No MoveIt, no Isaac.')
    w('')
    el = d.get('total_elapsed_s')
    w(f"Reproduce: `cd sim_assets/medical_box_tools && nice -n 19 python3 tools/t2_topdown_study.py all --workers 4` ({'last full run %.1f h' % (el / 3600) if el else 'about 2 h'} with 4 workers, nice 19). Stages `geom tool0 left lefthold screen best pair choose tol dense report` can also be run alone (each merges into the JSON; `report` only rewrites this file).")
    w('')
    w('## Verdict')
    w('')
    ge = g['tool_part_height_above_edge_mm_nearest_farthest']
    w(f"**A. In-place top grasp (no pull): NOT possible.** Headroom above T2 is {g['headroom_above_carton_mm']:.0f} mm (board underside z {g['shelf_board_above_underside_z_m']:.3f} m, carton top {g['carton_top_z_m']:.3f} m) and the free slot beside the carton is {g['gap_per_side_mm']:.1f} mm per side "
      f"(pitch {g['pitch_mm']:.0f} mm for 16 mm cartons). The gripper needs >= {g['finger_thickness_mm']['column'] + g['finger_thickness_mm']['pad_tpu']:.0f} mm per side (6 mm column + 3 mm TPU pad; the finger block 12.6 mm + pad) next to the carton, and from the top edge up {ge['finger_left_foot'][0]:.1f} mm (feet, 57 mm wide) .. {ge['base_smc_body_1'][0]:.1f} mm (SMC body) "
      f"of structure wider than the slot, the pre-close step wants the fingertips >= 10 mm above the edge, and the whole tool footprint (y {g['spine_y_m'] * 1000 + 6.5:.0f} .. {g['spine_y_m'] * 1000 + 78.5:.0f} mm) lies under the board above (front edge y {g['shelf_front_y_m'] * 1000:.0f} mm). "
      f"Short by a factor of ~{(g['finger_thickness_mm']['column'] + g['finger_thickness_mm']['pad_tpu']) / g['gap_per_side_mm']:.0f} laterally and by {ge['finger_left_foot'][0] - g['headroom_above_carton_mm']:.1f} .. {ge['base_smc_body_1'][0] - g['headroom_above_carton_mm']:.1f} mm vertically before the 15 mm rule.")
    w('')
    def pc(P, th, sv):
        return next((e for e in S['summary']['per_cfg'] if e['P_mm'] == P and e['theta'] == th and e['s_mm'] == sv), None)

    def pcs(P, th, sv):
        e = pc(P, th, sv)
        return f"{e['n_ok_jm3']} cells, best slack {e['best']['worst_slack_mm']:.1f} mm ({e['best']['worst_rule']})" if e and e['best'] else '0 cells'
    pmin_all = min(int(v) for v in T0['pmin_mm'].values())
    full_ok = {(f['group'], f['P_mm']): f['n_ok'] for f in B['full']}
    HPd = d.get('holdpair') or {}
    hold_txt = ('Without the retract the left arm reaches and holds the pulled pose up to 190 mm (' + ', '.join(f"{k} mm: {v['n_ok']}/{v['n_grid']} poses" for k, v in (LH or {}).items()) + '), and where the right candidates exist the right gripper can come down and clamp beside it (' + ', '.join(f"{k} mm: {v['n_ok']}/{v['tried']}" for k, v in sorted(HPd.items(), key=lambda kv: int(kv[0]))) + ' right sequences ok up to the clamp), so the cap is the left RETRACT, not the pull.') if LH else ''
    if CH:
        c, rp, pz = CH['cfg'], CH['right'], CH['pose']
        lp = CH['left_pose']
        w(f"**B. Top-down after a suction pull: FEASIBLE for the right arm at the kinematic level** ({sum(f['n_ok'] for f in B['full'])} of {sum(f['tried'] for f in B['full'])} refined candidates (the 16 best per pull and per group, pulls 100 .. 190 mm) pass the full sequence incl. the strict-RRT home transit; the tool alone is clear from P = {pmin_all} mm). "
          f"What it needs: (1) the fingertips tilted INTO the cabinet (+15 deg gives the largest margins in every best list; the other side, fingertips toward the robot, has no IK at the pre pose in ~100 % of the grid), (2) a pull of >= 100 mm with the pad centre 20 .. 30 mm behind the spine, or >= 115 mm (tilted) / >= 130 mm (vertical) for the nominal 42.5 mm: "
          f"vertical tool at s = 20 mm: P = 100 mm {pcs(100, 0, 20.0)}, P = 130 mm {pcs(130, 0, 20.0)}; vertical at s = 42.5 mm: P = 130 mm {pcs(130, 0, 42.5)}, P = 160 mm {pcs(160, 0, 42.5)}; +15 deg at s = 42.5 mm: P = 100 mm {pcs(100, 15, 42.5)}, P = 115 mm {pcs(115, 15, 42.5)}, P = 130 mm {pcs(130, 15, 42.5)}. "
          f"(3) **The LEFT arm caps the pull**: with the v7 suction tool it can pull T2 by at most {pmax_left} mm (P = {pfail_left} mm: no pose of the scanned grid passes the full left sequence; the poses that do reach the pulled position ({(LH or {}).get(str(pfail_left), {}).get('n_ok', 'n/a')} of {(LH or {}).get(str(pfail_left), {}).get('n_grid', 'n/a')}) fail on the way back, mostly robot_stand on the 100 mm retract, see the left table), although the right arm alone is fine up to the 190 mm tested. {hold_txt}")
        w('')
        w(f"Best left-feasible plan: **{CH['mode']}**, P = {CH['P_mm']} mm (carton centre of mass {CH['tip_margin_mm']:.0f} mm inside the shelf front edge), tool tilted {_tilt(c)}, grasp point {c['s'] * 1000:.1f} mm behind the pulled spine (pad {CH['pad_coverage'] * 100:.0f} % on the free carton face), roll {c['roll']:.0f} deg. "
          f"Stop: d {pz['d'] * 1000:.0f} mm, lat {pz['lat'] * 1000:.0f} mm, lift {pz['lift']:.4f}, slider L {pz['sl']:.4f}, slider R {pz['sr']:.4f} (left stop: d {lp['d'] * 1000:.0f}, lat {lp['lat'] * 1000:.0f}, lift {lp['lift']:.4f}, slider L {lp['sl']:.4f}). Right joint margin {rp['jm_deg']:.1f} deg, "
          f"worst clearance slack {worst_slack(rp):.1f} mm ({worst_rule(rp)}), robot_stand slack {rp['slack'].get('robot_stand', float('nan')):.1f} mm; extract {rp.get('D_mm', 0):.0f} mm + 50 mm lift. Left joint margin {CH['left']['jm_deg']:.1f} deg.")
    else:
        w('**B. Top-down after a suction pull: right arm feasible, but no left-feasible pairing found** (see the pairing section).')
    w('')
    if CH:
        t1 = {k: v['n_pass'] for k, v in (TL or {}).get('right', {}).items()}
        tl_ = {k: v['n_pass'] for k, v in (TL or {}).get('left', {}).items()}
        t1s = ', '.join('%s %d/8' % (k.replace('_', ' '), v) for k, v in t1.items())
        t1l = ', '.join('%s %d/8' % (k.replace('_', ' '), v) for k, v in tl_.items())
        b2s = ', '.join('%s %d/8' % (k.replace('_', ' '), v) for k, v in b_tol2.items())
        b1s = ', '.join('%s %d/8' % (k.replace('_', ' '), v) for k, v in b_tol1.items() if k in t1)
        dh = (DN or {}).get('hull_3mm', {}).get('slack_mm', {}).get('robot_stand')
        w(f"**C. Versus the front two-stop plan: better kinematic margins, worse physical unknowns -- worth an Isaac test, not yet a replacement.** Kinematic numbers (same model): right joint margin {rp['jm_deg']:.1f} vs {b_jm:.1f} deg; worst right clearance slack {worst_slack(rp):.1f} mm ({worst_rule(rp)}) vs {b_stand:.1f} mm (robot_stand); "
          f"right stand slack {rp['slack'].get('robot_stand', float('nan')):.1f} vs {b_stand:.1f} mm (dense 3 mm hull: {dh if dh is not None else 'n/a'} vs {base['dense_stand']['hull_3mm']['right_stop2_min_mm'] - 15:.1f} mm); parking tolerance of the right grasp {t1s} (front stop 2: {b2s}); "
          f"left pull {t1l} (front stop 1: {b1s}) -- left window: {L[str(CH['P_mm'])]['n_ok_screen']}/{L[str(CH['P_mm'])]['n_grid']} grid poses pass at P = {CH['P_mm']} mm vs {L['100']['n_ok_screen']}/{L['100']['n_grid']} at 100 mm (parking-tolerance corners of the other pulls: tolerance table); {CH['mode']}: " + ('one parking pose, no AMR move (only sliders / left arm re-positioned).' if CH['mode'] == 'single stop' else 'two stops.'))
        w('')
        w(f"What it costs: a {CH['P_mm']} mm pull instead of 100 mm (carton CoM only {CH['tip_margin_mm']:.0f} mm inside the shelf edge when the suction lets go; the Isaac pull test covers 100 mm only), a gripper tilted {_tilt(c)} (the README registration assumes +-1 deg alignment to the box top, the stop bar no longer lies flat on the edge), "
          f"and a pad grip {c['s'] * 1000:.1f} mm from the spine with {CH['pad_coverage'] * 100:.0f} % of the pad on the face (the hold margin in the gripper README is for the vertical tool; not re-derived). What would have to change to go beyond P = {pmax_left} mm: a left retract that clears the stand (shorter or angled retract, longer / differently bent suction tool) or a hold-and-hand-over without retract in the same stop; "
          'to keep the 100 mm pull: accept the grasp point 20 .. 30 mm from the spine (pad partly over the spine edge) -- two-stop at P = 100 mm exists (table) but with less slack (tool_cabinet). Stand and parking need no change for the top-down grasp.')
    w('')
    w('## A. In-place top grasp: closed-form numbers')
    w('')
    w(f"* carton T2 `{d['geom']['carton_mm']}` mm (height, depth, thickness), top edge z = {g['carton_top_z_m']:.3f} m; shelf board above: underside z = {g['shelf_board_above_underside_z_m']:.3f} m -> **headroom {g['headroom_above_carton_mm']:.1f} mm** (clear height {g['shelf_clear_height_mm']:.0f} mm for a 220 mm carton)")
    w(f"* neighbours: pitch {g['pitch_mm']:.1f} mm, blocks at x = {g['neighbour_blocks'][0]['x_hi_mm']:.1f} / {g['neighbour_blocks'][1]['x_lo_mm']:.1f} mm around the 16 mm carton -> **{g['gap_per_side_mm']:.2f} mm per side**; blocks stand y = {g['neighbour_blocks'][0]['y_lo_mm']:.0f} .. {g['neighbour_blocks'][0]['y_hi_mm']:.0f} mm, shelf front edge y = {g['shelf_front_y_m'] * 1000:.0f} mm, spine y = {g['spine_y_m'] * 1000:.0f} mm")
    w('* gripper (collision meshes, tool frame, mm): ' + '; '.join(f"{k.replace('finger_left_', 'finger ').replace('base_', '')} x-width {g['tool_part_width_x_mm'][k]}, height above the top edge {g['tool_part_height_above_edge_mm_nearest_farthest'][k][0]} .. {g['tool_part_height_above_edge_mm_nearest_farthest'][k][1]}" for k in ('finger_left_foot', 'finger_left_column', 'finger_left_block', 'base_top_stop_bar', 'base_smc_body_1', 'base_flange_disc')))
    for k in ('lateral', 'vertical', 'footprint', 'verdict'):
        w(f"* {k}: {g['argument'][k]}")
    w('')
    w('### Minimum pull from the tool footprint alone (tool0: gripper base + fingers vs cabinet boards >= 15 mm and neighbour cartons >= 3 mm at the pre and clamp pose, no arm)')
    w('')
    rows = []
    tiltkeys = sorted({(k.split('_')[0]) for k in T0['pmin_mm']}, key=lambda x: int(x[2:]))
    for tk in tiltkeys:
        rows.append([tk.replace('th', '') + ' deg'] + [str(T0['pmin_mm'].get(f'{tk}_s{sv}', 'none (<= 240)')) + (' mm' if f'{tk}_s{sv}' in T0['pmin_mm'] else '') for sv in (20.0, 42.5, 60.0)])
    o += _md_table(['tilt (+ = fingertips into the cabinet)', 's = 20 mm', 's = 42.5 mm', 's = 60 mm'], rows)
    w('')
    w('Smallest pull P (10 mm steps, either roll) at which the tool alone is clear; s = pad centre behind the pulled spine. The vertical tool with the nominal s = 42.5 mm needs P >= 110 mm (the old diagnostic used P = 100 mm, the old tool geometry and a vertical tool only, hence its 0 of 1500).')
    w('')
    w('## Left arm: how far can the v7 suction tool pull T2? (stop-1 grid: d 340 .. 520 step 20, lat 80 / 120 / 160, lift -0.6235, slider L 4 values; coarse RRT screen, best 6 re-checked with the strict RRT)')
    w('')
    rows = []
    lh = LH or {}
    for k in sorted(L, key=int):
        v = L[k]
        okc = [c for c in v['confirmed_strict_rrt'] if c['ok']]
        rows.append([k, f"{v['n_ok_screen']}/{v['n_grid']}", f"{len(okc)}/{len(v['confirmed_strict_rrt'])}", f"{v['d_range_ok_mm'][0]} .. {v['d_range_ok_mm'][1]}" if v['d_range_ok_mm'] else '-',
                     f"{max(c['jm_deg'] for c in okc):.1f}" if okc else '-', f"{max(c['slack_mm'] for c in okc):.1f}" if okc else '-', (f"{lh[k]['n_ok']}/{lh[k]['n_grid']}" if k in lh else 'n/a'),
                     '; '.join(f"{a} x{b}" for a, b in list(v['why_fail_counts'].items())[:3]), f"{(0.195 - int(k) / 1000 - 0.05) * 1000:.0f}"])
    o += _md_table(['P mm', 'poses ok (screen)', 'strict-RRT ok / re-checked', 'd range ok mm', 'best left joint margin deg', 'best slack mm', 'poses ok if the 100 mm retract is skipped (hold at the pulled pose)', 'main failure causes (variant-segment count)', 'CoM beyond shelf edge margin mm'], rows)
    w('')
    w('The "main failure causes" are summed over the 4 stage-pose variants of every grid pose. The left arm fails above 130 mm on the way back (mostly robot_stand on the 100 mm retract); the pulled pose itself is still reachable (column 7 = poses that reach and hold it when the retract is skipped). CoM margin = (carton centre of mass 125 mm behind the spine) minus the shelf front edge; negative = the carton tips when the suction lets go.')
    w('')
    w('## Right arm sweep (pose-level path screen, every IK branch of the pre pose, descend / clamp / extract / 50 mm lift with the held carton)')
    w('')
    gr = S['grid']
    w(f"Grid: d {gr['d'][0] * 1000:.0f} .. {gr['d'][1] * 1000:.0f} mm step 20, lat {', '.join(f'{x * 1000:.0f}' for x in gr['lat'])} mm, lift {', '.join(f'{x:.4f}' for x in gr['lift'])}, slider R {', '.join(f'{x:.3f}' for x in gr['sr'])}, slider L home; P in 100 / 115 / 130 / 145 / 160 / 190 mm, tilt -30 .. +45 deg, s = 20 / 42.5 mm, roll 0: {S['n_jobs']} sequences, {S['n_pass']} pass the rules, {S['n_pass_jm3']} also keep >= 3 deg joint margin ({S['elapsed_s']} s).")
    w('')
    rows = []
    for k in sorted(S['summary']['per_P'], key=int):
        e = S['summary']['per_P'][k]
        rows.append([k, e['n'], e['n_ok'], e['n_ok_jm3'], ', '.join(f'{a} {b}' for a, b in e['fail'].items()), ', '.join(f'{a} {b}' for a, b in list(e['fail_rules'].items())[:6])])
    o += _md_table(['P mm', 'sequences', 'pass', 'pass + joint margin >= 3 deg', 'stage where the best IK branch of a failing cell stopped (count of cells)', 'violated rule (count of failing cells; "no IK" = pre pose unreachable, "ik" = IK lost / branch flip on the way)'], rows)
    w('')
    w('Passing cells with joint margin >= 3 deg by tilt and grasp point (of 1700 cells each):')
    w('')
    tilts = sorted({e['theta'] for e in S['summary']['per_cfg']})
    rows = []
    for th in tilts:
        for sv in (20.0, 42.5):
            rows.append([f'{th:+d}', sv] + [next((e['n_ok_jm3'] for e in S['summary']['per_cfg'] if e['theta'] == th and e['P_mm'] == P and e['s_mm'] == sv), 0) for P in (100, 115, 130, 145, 160, 190)])
    o += _md_table(['tilt deg', 's mm', 'P=100', 'P=115', 'P=130', 'P=145', 'P=160', 'P=190'], rows)
    w('')
    w('## Best full sequences (refined d / lat / slider R / s / roll around the best screen cells; stage-pose variants 0 / 40 / 80 / 120 mm above the pre pose; strict-RRT home transit; worst slack in mm per rule over the whole path)')
    w('')
    rows = []
    for f in B['full']:
        for b in f['best'][:2]:
            c, pz = b['cfg'], b['pose']
            rows.append([f['group'], f['P_mm'], _tilt(c), f"{c['s'] * 1000:.1f}", f"{c['roll']:.0f}", f"d {pz['d'] * 1000:.0f} lat {pz['lat'] * 1000:.0f} lift {pz['lift']:.3f} sR {pz['sr']:.3f}", b.get('stage_up'), f"{b['D_mm']:.0f}", f"{b['jm_deg']:.1f}", f"{worst_slack(b):.1f} ({worst_rule(b)})", _slack_line(b['slack'])])
    o += _md_table(['group', 'P', 'tilt', 's', 'roll', 'stop', 'stage up m', 'D mm', 'joint margin deg', 'worst slack mm', 'slack per rule mm'], rows)
    w('')
    w("group `any` = best of any grasp point (s >= 20 mm puts 10 % of the 50 mm pad beyond the spine); group `s30` = pad centre >= 30 mm behind the spine. `carton_static` 0.2 mm is the structural slot clearance (0.5 mm real gap vs the 0.3 mm rule), identical in the front plan. "
      + '; '.join(f"{f['group']} P{f['P_mm']}: {f['n_ok']}/{f['tried']} of the best refined cells pass the full sequence" for f in B['full']) + '.')
    w('')
    w('## Pairing with the left pull (single stop = same d / lat / lift for both arms, sliders re-positioned between the phases; two stops = AMR move between pull and grasp)')
    w('')
    rows = []
    for k in sorted(PR, key=int):
        e = PR[k]
        ss, ts = e.get('single_stop'), e.get('two_stop')
        rows.append([k, e['left_strict_ok'], e['right_full_ok'], ('yes: d %.0f lat %.0f lift %.4f, right jm %.1f deg, left jm %.1f deg' % (ss['right']['pose']['d'] * 1000, ss['right']['pose']['lat'] * 1000, ss['right']['pose']['lift'], ss['right']['jm_deg'], ss['left_strict']['jm_deg'])) if ss else 'no',
                     ('yes: move d %+.0f lat %+.0f lift %+.0f mm, %.0f mm, min whole-robot clearance %.0f mm' % (ts['move_mm']['d'], ts['move_mm']['lat'], ts['move_mm']['dlift'], ts['amr']['drive_then_slide']['distance_mm'], ts['amr']['drive_then_slide']['min_clearance_mm'])) if ts else 'no'])
    o += _md_table(['P mm', 'left strict ok', 'right full ok (s30, of 16)', 'single stop', 'two stops'], rows)
    w('')
    HP = d.get('holdpair')
    if HP:
        w('### Hold variant (single stop, left suction keeps the carton at the PULLED pose while the right gripper comes down and clamps; right sequence checked up to the clamp with the left arm at its pulled pose: arm_arm 15 mm, tool_tool 10 mm)')
        w('')
        rows = []
        for k, v in sorted(HP.items(), key=lambda kv: int(kv[0])):
            b0 = v['best'][0] if v['best'] else None
            rows.append([k, v['left_hold_cells'], v['right_candidates'], f"{v['n_ok']}/{v['tried']}",
                         (f"{_tilt(b0['cfg'])}, s {b0['cfg']['s'] * 1000:.1f}, roll {b0['cfg']['roll']:.0f}, d {b0['pose']['d'] * 1000:.0f} lat {b0['pose']['lat'] * 1000:.0f} lift {b0['pose']['lift']:.3f} sR {b0['pose']['sr']:.3f}, jm {b0['jm_deg']:.1f} deg, worst slack {worst_slack(b0):.1f} mm ({worst_rule(b0)}), arm_arm {b0['slack'].get('arm_arm', float('nan')):.1f}, tool_tool {b0['slack'].get('tool_tool', float('nan')):.1f}") if b0 else '-', ', '.join(f'{a} {b}' for a, b in list(v['fail_stages'].items())[:3])])
        o += _md_table(['P mm', 'left (d, lat, lift) cells that reach + hold the pulled pose', 'right candidates (s >= 30) at those cells', 'right path ok / tried', 'best', 'failures'], rows)
        w('')
        w('This only shows that the two arms do not collide while the left holds; the left arm still has to release and retract after the clamp, and that retract (100 mm straight back, then to the stage pose and home) is exactly the step that fails above 130 mm (left table). So the hold variant does not lift the cap by itself; it shows that the two arms can share the stop up to the 190 mm tested (arm_arm slack 8 .. 15 mm in the best cases, only a few candidates at 160 / 190 mm) provided the left retract can be solved, which is not shown here. Slack columns are clearance minus rule.')
        w('')
    if CO:
        w('Options carried to the choice (largest worst-slack among the left-feasible pulls; single stop preferred):')
        w('')
        o += _md_table(['P mm', 'mode', 'worst slack mm', 'tilt', 's mm', 'pad on carton', 'CoM margin mm'], [[x['P_mm'], x['mode'], x['score'], _tilt(x['cfg']), f"{x['cfg']['s'] * 1000:.1f}", f"{x['pad_coverage'] * 100:.0f} %", x['tip_margin_mm']] for x in CO])
        w('')
    if CH:
        w('## Chosen plan: full sequence')
        w('')
        c, rp, pz = CH['cfg'], CH['right'], CH['pose']
        w(f"* mode {CH['mode']}, P = {CH['P_mm']} mm, tilt {_tilt(c)} (tool z = (0, {c['sig'] * math.sin(math.radians(c['theta'])):.3f}, {-math.cos(math.radians(c['theta'])):.3f}) in the cabinet frame), roll {c['roll']:.0f} deg, grasp point s = {c['s'] * 1000:.1f} mm behind the pulled spine, stop-face gap {G_NOM * 1000:.0f} mm above the top edge, pre pose {PRE_BACK * 1000:.0f} mm back along the tool axis, stage {rp.get('stage_up', 0) * 1000:.0f} mm above it")
        w(f"* right stop: d {pz['d'] * 1000:.0f} mm, lat {pz['lat'] * 1000:.0f} mm, lift {pz['lift']:.4f}, slider L {pz['sl']:.4f}, slider R {pz['sr']:.4f}; left stop: " + ', '.join(f'{k} {v:.4f}' for k, v in CH['left_pose'].items()))
        w(f"* sequence: home -> stage ({rp.get('transit_n', 0)} transit samples, strict RRT) -> pre -> descend 70 mm along the tool axis (fingers t+4) -> clamp -> extract {rp.get('D_mm', 0):.0f} mm straight (carton rear end 12 mm in front of the shelf edge) -> lift 50 mm with the lift joint; clamp IK branch q = {rp.get('branch_q_deg')} deg (pre pose)")
        w(f"* planner-model worst slack per rule (mm): {_slack_line(rp['slack'])}; right joint margin {rp['jm_deg']:.1f} deg; left stop-1 sequence: joint margin {CH['left']['jm_deg']:.1f} deg, worst slack {CH['left']['slack_mm']:.1f} mm, clearances {CH['left']['clr_mm']}")
        if CH.get('amr'):
            w(f"* AMR move: {json.dumps(CH['amr']['drive_then_slide'])}")
        w('')
        w('### Dense recheck of the chosen right sequence (2.5 mm path steps, every sample, joint interpolation <= 0.02 rad between samples)')
        w('')
        rows = []
        for lab, v in (DN or {}).items():
            if 'joint_interp_recheck' not in v:
                rows.append([lab, v.get('why', 'fail'), '', '', '', ''])
                continue
            rc = v['joint_interp_recheck']
            rows.append([lab, 'pass' if v['ok'] else 'FAIL', rc['n_checked'], rc['n_violations'], f"{(DN['planner_points'].get('jm_deg'))}", _slack_line(v['slack_mm'])])
        o += _md_table(['point set', 'result', 'checks', 'violations', 'joint margin deg', 'worst slack per rule mm'], rows)
        w('')
        dn0 = (DN or {}).get('planner_points')
        if dn0 and 'q_clamp_deg' in dn0:
            w(f"Joint margin per joint (deg, J1..J6): {dn0['jm_per_joint_deg']}; clamp pose q = {dn0['q_clamp_deg']} deg; max joint step between path samples {dn0['max_joint_step_rad']} rad; {dn0['n_waypoints']} waypoints.")
            w('')
        w('## Parking tolerance (box +-mm in x and y and +-deg yaw, 8 corners each; world rebuilt with the error, full re-plan incl. strict-RRT transit; right also needs >= 3 deg joint margin)')
        w('')
        rows = []
        boxes = [f'{mm}mm_{deg}deg' for mm, deg in TOL_BOXES]
        for kind in ('left', 'right'):
            if TL and kind in TL:
                rows.append([f"top-down {kind} ({'stop 1 pull' if kind == 'left' else 'grasp'}), {CH['mode']}"] + [f"{TL[kind][b]['n_pass']}/8" for b in boxes])
        for pk_, tv in sorted(((TL or {}).get('left_by_P') or {}).items(), key=lambda kv: int(kv[0])):
            rows.append([f"top-down left pull at P = {pk_} mm (its own stop-1 pose)"] + [f"{tv[b]['n_pass']}/8" for b in boxes])
        rows.append(['front plan, stop 1 (left)'] + [f"{b_tol1.get(b, 'n/a')}/8" for b in boxes])
        rows.append(['front plan, stop 2 (right)'] + [f"{b_tol2.get(b, 'n/a')}/8" for b in boxes])
        o += _md_table(['plan / arm'] + boxes, rows)
        w('')
        for kind in ('left', 'right'):
            if TL and kind in TL:
                fl = [(b, f) for b in boxes for f in TL[kind][b]['fails']][:4]
                if fl:
                    w(f"* {kind} failing corners: " + '; '.join(f"{b}: dx {f[0] * 1000:+.1f} dy {f[1] * 1000:+.1f} yaw {f[2]:+.1f} -> {f[3]}" for b, f in fl))
        w('')
        w('## Comparison with the current front two-stop plan (`t2_two_stop_v7.md`)')
        w('')
        rows = [['stops', CH['mode'], 'two (AMR moves 73 mm back, lat -80 mm, lift unchanged)'],
                ['pull', f"{CH['P_mm']} mm", '100 mm'],
                ['right joint margin', f"{rp['jm_deg']:.1f} deg", f"{b_jm:.2f} deg"],
                ['right worst clearance slack', f"{worst_slack(rp):.1f} mm ({worst_rule(rp)})", f"{b_stand:.2f} mm ({base['stop2_eval']['extract_worst_rule']})"],
                ['right stand slack (planner model / dense 3 mm hull / dense 3 mm mesh)', f"{rp['slack'].get('robot_stand', 'n/a'):.1f} / {(DN or {}).get('hull_3mm', {}).get('slack_mm', {}).get('robot_stand', 'n/a')} / {(DN or {}).get('mesh_3mm', {}).get('slack_mm', {}).get('robot_stand', 'n/a')} mm", f"{b_stand:.1f} / {base['dense_stand']['hull_3mm']['right_stop2_min_mm'] - 15:.1f} / {base['dense_stand']['mesh_3mm']['right_stop2_min_mm'] - 15:.1f} mm"],
                ['left joint margin', f"{CH['left']['jm_deg']:.1f} deg", f"{base['left']['jm_deg']:.1f} deg"],
                ['left worst clearance slack (stop 1 sequence)', f"{CH['left']['slack_mm']:.1f} mm", f"{min(base['left']['recheck']['min_slack_mm_overall'].values()):.1f} mm (dense re-check; planner {base['left']['recheck']['min_slack_mm_overall']['tool_neighbours']:.1f} tool_neighbours)"],
                ['parking tolerance, right', ', '.join(f"{b.split('_')[0]} {TL['right'][b]['n_pass']}/8" for b in boxes) if TL and 'right' in TL else 'n/a', ', '.join(f"{k.split('_')[0]} {v}/8" for k, v in b_tol2.items())],
                ['grasp', f"top edge, pads {CH['pad_coverage'] * 100:.0f} % on the carton face, {c['s'] * 1000:.1f} mm behind the spine, tool tilted {_tilt(c)}", 'front, pads across the thickness at 21.7 mm from the spine, horizontal tool'],
                ['carton after the grip', 'hangs from the top 44 mm, CoM ~100 mm behind and ~90 mm below the pad centre (moment ~0.1 N m)', 'hangs horizontally from the pads (moment ~0.1 N m)']]
        o += _md_table(['item', 'top-down (this study)', 'front two-stop v7'], rows)
        w('')
    w('## Why the rest fails (counts)')
    w('')
    cnt0 = {k: v for k, v in S['summary']['per_P'].items()}
    w('* **Right arm, per pull (cells where the best IK branch stopped / violated rule)**: see the sweep table; at P = 100 mm the tool-vs-board rules (tool_cabinet %s cells) and arm_cabinet / arm_blocks kill the vertical and the shallow tilts, from P = 130 mm the remaining collision losses are robot_stand (%s) and arm_cabinet (%s) of the failing cells; most failing cells (%s of %s at P = 130) simply have no IK at the pre pose (grid d / lat / lift outside the reach).' % (
        cnt0['100']['fail_rules'].get('tool_cabinet'), cnt0['130']['fail_rules'].get('robot_stand'), cnt0['130']['fail_rules'].get('arm_cabinet'), cnt0['130']['fail_rules'].get('no IK'), cnt0['130']['n'] - cnt0['130']['n_ok']))
    w('* **Tilt away from the cabinet (-15 / -30 deg)**: 0 of %d cells pass at every pull; the failing cell is the pre pose itself ("no IK at the pre pose" in >= 97 %% of the cells, the rest arm_blocks / arm_cabinet / tool_neighbours): the wrist cannot take that orientation inside its joint limits (J5 +-94 deg) at a reachable position.' % sum(e['n'] for e in S['summary']['per_cfg'] if e['theta'] < 0))
    w('* **Vertical tool**: P = 100 mm: 0 cells (tool_cabinet / arm_cabinet / arm_blocks at the pre pose; the tool footprint is under the board, see the tool-only table); passes only with s = 20 mm from P = 115 mm and with the nominal s = 42.5 mm from P = 130 mm, with small slack (table above).')
    w('* **Left arm above %d mm**: none of the scanned poses passes the full left sequence: robot_stand on the 100 mm retract dominates (counts in the left table; the "no IK" cells are the poses at the far d); skipping the retract (hold at the pulled pose) %s.' % (pmax_left, 'is feasible on %s' % ', '.join(f"{k} mm: {v['n_ok']}/{v['n_grid']}" for k, v in (LH or {}).items()) if LH else 'was not evaluated'))
    w('')
    w('## Assumptions, coarse points, doubts')
    w('')
    w('* **Same coarse collision model as the repository**: sampled points of convex hulls (planner thinned to <= 1500 points per link, 2 cm hull sampling), no exact meshes. The dense recheck above repeats the chosen path with 3 mm hull / mesh points; differences between the planner row and the dense rows are the model error.')
    w('* **Carton rigid and upright** on the shelf during the descent and rigidly attached to the tool during extract and lift (the carton does not swing / rotate in the pads); tipping margin only from the geometric centre of mass (125 mm behind the spine, uniform box), no friction or tilt dynamics. No physics run (no Isaac).')
    w('* **Tilted grasp registration**: the stop crossbar is a plate in the tool YZ plane, so for a tilted tool I place the TCP so that the lowest point of the stop face is 4 mm above the top edge (z_tcp = top + 4 - 25.7 cos(tilt) + 27.5 sin(tilt) mm); the pads then sit 20 .. 40 mm lower on the carton than for a vertical tool; the carton edge is not parallel to the stop face, so the stop only catches at one end (README step 2 assumed +-1 deg alignment, not 15 deg).')
    w('* **Pad coverage** = share of the 50 x 45 mm pad rectangle that lies on the free carton face between the pulled spine and the neighbours (y <= 67 mm) and below the top edge; for a tilted tool the pad is shifted down so the top corner is cut. The hold margin of the README (s = 42.5, vertical) is NOT re-derived for tilt / s = 30; at s = 30 the lever arm to the CoM grows from 82.5 to 95 mm (+15 %).')
    w('* **Left arm**: pulls with the suction tool exactly as `t2_two_stop_v7.py` (same sequence builder, 100 mm retract, 4 stage variants, RRT-connect budget 350 for the screen / 1500 strict). Only lift -0.6235 and left sliders {home, -30, -60, -90 mm} were scanned; pulls of 145 mm and more may exist with other lifts (not scanned), but the retract failure is a stand collision, which a lift change does not remove. Suction hold force at P > 100 mm and the 130 mm pull were not simulated (Isaac pull test: 100 mm only).')
    w('* **Single stop** = the sliders and left arm are re-positioned between the pull and the grasp (left arm back to home, left slider back to home before the right phase), lift fixed; transit of the sliders is not checked.')
    w('* **Stage poses**: the home -> stage transit uses the repository stand-in planner (direct, joint-grouped, random via points, strict RRT); MoveIt is not confirmed. Joint steps along the Cartesian paths are limited to 0.12 rad between 5 mm samples (branch-flip guard).')
    w('* The pose grid is coarse (d / lat step 20 mm, lift 4 values, slider R 5 values, tilt 15 deg steps); the refinement stage used 10 mm / 2 mm steps around the best 4 cells per pull. The numbers are therefore "exists with margin X", not the global optimum.')
    w('* **Reproducibility**: the coarse-RRT left screen is not bit-reproducible between runs (an earlier run of the same code found 12 / 4 poses ok at P = 115 / 130 mm, the final run %d / %d; the right screen, the chosen plan and the verdict were the same); cause not tracked down (threads are fixed to 1, the collision points are seeded).' % (L['115']['n_ok_screen'], L['130']['n_ok_screen']))
    w('* The first-stage screen uses roll 0 only; the refinement tries roll 0 and 180 deg (the SMC body is asymmetric: cable strain relief at -x).')
    MD.write_text('\n'.join(o) + '\n')


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--nseeds', type=int, default=4)
    ap.add_argument('--holdp', default='', help='lefthold only: comma separated pulls in mm (default 130,145,160,190)')
    a = ap.parse_args()
    os.nice(19)
    if a.cmd == 'geom':
        merge('geom', stage_geom())
    elif a.cmd == 'tool0':
        merge('tool0', stage_tool0())
    elif a.cmd == 'left':
        stage_left(a)
    elif a.cmd == 'lefthold':
        stage_lefthold(a)
    elif a.cmd == 'screen':
        stage_screen(a)
    elif a.cmd == 'best':
        stage_best(a)
    elif a.cmd == 'pair':
        stage_pair(a)
    elif a.cmd == 'holdpair':
        stage_holdpair(a)
    elif a.cmd == 'choose':
        stage_choose(a)
    elif a.cmd == 'tol':
        stage_tol(a)
    elif a.cmd == 'dense':
        stage_dense(a)
    elif a.cmd == 'report':
        report()
    elif a.cmd == 'all':
        t0 = time.time()
        JSON.unlink(missing_ok=True)
        for fn in (lambda: merge('geom', stage_geom()), lambda: merge('tool0', stage_tool0()), lambda: stage_left(a), lambda: stage_lefthold(a), lambda: stage_screen(a), lambda: stage_best(a), lambda: stage_pair(a), lambda: stage_holdpair(a),
                   lambda: stage_choose(a), lambda: stage_tol(a), lambda: stage_dense(a)):
            fn()
        merge('total_elapsed_s', round(time.time() - t0))
        report()


if __name__ == '__main__':
    main()
