"""Library for the PARALLEL (both arms at the same time) single-stop top-down pick of T2 (P = 130 mm, suction tool v7 left, LEHF20K2-48 gripper right).  NEW file; existing modules are used as libraries only.

* Joint paths (left L0..L5, right transit / descent / extract) are taken from the already re-checked plan data/plans/topdown_T2_v7_single130.json (same stop, same IK branches, same RRT transits);
  they are only RE-TIMED here (per-sample tool speed limits, joint velocity / acceleration scales) and SCHEDULED on one common clock.
* Dense synchronous check: for every time sample of the schedule both arms, the finger opening, the lift joint and the carton (pulled by the left tool / carried by the right gripper) are placed
  at that time and ALL pairwise clearances are evaluated (arm / tool vs cabinet, neighbours, AMR, stand, carton; arm-arm, tool-tool; right fingers vs the sliding carton).
Rules (same numbers as the previous export): arm vs cabinet / stock / carton / AMR / stand / other arm >= 15 mm, tool vs cabinet 15 mm, tool vs neighbours 3 mm, tool-tool 10 mm; carton held by the gripper:
0.3 mm to the row while it is inside, 10 mm after the 50 mm lift starts, 15 mm to stand / AMR / left arm.  New rule: right gripper (open fingers) vs the sliding carton >= 3 mm.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parking as pk  # noqa: E402
import robot_kin as rk  # noqa: E402
import export_plan as ep  # noqa: E402
import t2_topdown_study as td  # noqa: E402
import tool_api  # noqa: E402

PLANS = HERE.parent / 'data' / 'plans'
HOME = np.zeros(6)
BASE_PLAN = 'topdown_T2_v7_single130.json'
P_PULL = 0.13
EXTRACT_D = 0.152                      # right extract length (m) of the 130 mm pull; opt-in override by the shelf-section study (pull 150 mm on shelf 6 -> 0.132)
PRESS_COMP = 0.005
T_CARTON, CARTON_L = 0.016, 0.250       # target carton thickness / length (m); T2 values, overridden by tools/shelf_sections_lib.set_target only with MEDBOX_GEOM
VMAX, AMAX = ep.VMAX, ep.AMAX
RIGHT_TOOL_CARTON_MIN = 0.003
LEFT_TOOL_CARTON_MIN = 0.015
STRADDLE_M = 0.0035                    # per-side margin between the open finger pads and the carton faces during the slide (rule >= 3 mm)
Q_CLAMP_FROM = None


def finger_q_for_gap(gap):
    return (gap - 0.008) / 2.0


def load_base():
    p = json.load(open(PLANS / BASE_PLAN))
    out = {}
    for arm in ('left', 'right'):
        for s in p['arms'][arm]:
            out[s['name'].split()[0]] = dict(s, arm=arm, q0=np.array(s['q0']), q=np.array(s['q']))
    return p, out


# ---------------------------------------------------------------------- time parametrisation with a per-sample tool speed limit
def tp_speed(q0, qs, tot, vtool, vscale, ascale):
    """rest-to-rest time stamps of the samples (relative); vtool = scalar or per-sample tool speed limit (m/s); tot = tool path length of the segment (m); None -> pure joint segment"""
    qs = np.asarray(qs)
    n = len(qs)
    if tot is None or tot <= 0:
        return ep.time_param(q0, qs, None, 0.0, vscale, ascale)
    v = np.full(n, vtool, float) if np.isscalar(vtool) else np.asarray(vtool, float)
    ds = (tot / n) / v                                  # time_param limit: tool_speed * du / ds_tool with tool_speed = 1
    return ep.time_param(q0, qs, ds, 1.0, vscale, ascale)


_PROF = {}


def _prof(qa, qb, push):
    k = (round(qa, 6), round(qb, 6), bool(push))
    if k not in _PROF:
        _PROF[k] = tool_api.finger_target_profile(qa, qb, 1 / 240.0, push=push)
    return _PROF[k]


class Seg:
    def __init__(self, arm, name, q0, qs, t, start=0.0, **kw):
        self.arm, self.name = arm, name
        self.q0, self.q = np.asarray(q0, float), np.asarray(qs, float)
        self.t = np.asarray(t, float)
        self.start = float(start)
        self.kw = kw
        self.dur = float(self.t[-1]) if len(self.t) else 0.0
        self._tt = np.concatenate([[0.0], self.t])
        self._qq = np.vstack([self.q0, self.q])

    @property
    def end(self):
        return self.start + self.dur

    def at(self, t):
        tc = min(max(t - self.start, 0.0), self.dur)
        if self.dur <= 0:
            return self._qq[-1]
        return np.array([np.interp(tc, self._tt, self._qq[:, j]) for j in range(6)])

    def to_dict(self):
        d = dict(name=self.name, arm=self.arm, start=self.start, duration=self.dur, q0=[float(x) for x in self.q0], q=self.q.tolist(), t=self.t.tolist())
        d.update({k: v for k, v in self.kw.items() if k != 'prog'})
        return d


class Timeline:
    """segments of both arms on one clock + finger profile + lift profile + carton model"""

    def __init__(self):
        self.segs = {'left': [], 'right': []}
        self.events = []                 # dict(t, kind, ...)
        self.fingers = []                # (t_start, q_from, q_to, push)
        self.lift = []                   # (t_start, T, lift_from, lift_to)
        self.q_f0 = 0.024
        self.carton = []                 # (kind, seg, ...) see carton_c

    def add(self, seg):
        lst = self.segs[seg.arm]
        if lst:
            assert seg.start >= lst[-1].end - 1e-9, (seg.name, seg.start, lst[-1].name, lst[-1].end)
        lst.append(seg)
        return seg

    def seg_by(self, arm, prefix):
        for s in self.segs[arm]:
            if s.name.startswith(prefix):
                return s
        raise KeyError(prefix)

    def q_at(self, arm, t):
        last = HOME
        for s in self.segs[arm]:
            if t < s.start:
                return last
            if t <= s.end:
                return s.at(t)
            last = s._qq[-1]
        return last

    def seg_name(self, arm, t):
        for s in self.segs[arm]:
            if s.start <= t <= s.end:
                return s.name
        return 'idle'

    def total(self):
        return max([s.end for a in self.segs for s in self.segs[a]] + [e['t'] for e in self.events] + [0.0])

    # -------- fingers (catalog speeds: move 40 mm/s, push 10 mm/s per finger)
    def finger_q(self, t):
        q = self.q_f0
        for (t0, qa, qb, push) in self.fingers:
            if t < t0:
                break
            prof = _prof(qa, qb, push)
            k = int((t - t0) * 240.0)
            q = prof[min(k, len(prof) - 1)] if prof and k >= 0 else qa
            if not prof:
                q = qb
            q = max(q, pk.finger_q(T_CARTON))                                # geometry: the fingers stop on the carton (16 mm = T2)
        return q

    def lift_at(self, t, lift0):
        v = lift0
        for (t0, T, a, b) in self.lift:
            if t >= t0:
                x = min((t - t0) / T, 1.0)
                v = a + (b - a) * 0.5 * (1 - math.cos(math.pi * x))
        return v


# ---------------------------------------------------------------------- the synchronous clearance model
class Checker:
    def __init__(self, ctx, pose, cfg, K):
        self.ctx, self.pose, self.cfg, self.K = ctx, pose, cfg, K
        self.R, self.W = ctx.R, ctx.W
        self.c_rest = np.array(self.W.target['c'], float)
        self._evc = {}
        self.margin = {'X.arm_arm': 0.003, 'X.tool_tool': 0.003, 'R.tool_carton': 0.0, 'L.tool_carton': 0.003}     # extra clearance demanded on the inter-arm / carton rules (synchronisation + tracking tolerance)

    def ev(self, lift):
        k = round(lift, 3)
        if k not in self._evc:
            self._evc[k] = self.ctx.ev(k, self.pose['sl'], self.pose['sr'], None)
        return self._evc[k]

    def clear(self, ql, qr, fr, cc, lift, flags):
        """flags: dict(left_holds, right_free (right fingers must clear the carton), right_held, phase 'A'|'B', left_tool_carton (rule on), carton_in_play)"""
        ctx, R, W = self.ctx, self.R, self.W
        ev = self.ev(lift)
        Al, Tl = R.arm_points('left', ev.Tb['left'], ql, None)
        Ar, Tr = R.arm_points('right', ev.Tb['right'], qr, fr)
        Al, Tl, Ar, Tr = Al[::2], Tl[::2], Ar[::2], Tr[::2]
        out = {}
        for pre, A, T in (('L', Al, Tl), ('R', Ar, Tr)):
            d = W.static_dist(A)
            out[pre + '.arm_cabinet'] = min(v for k, v in d.items() if k.startswith('cab:'))
            out[pre + '.arm_blocks'] = min([v for k, v in d.items() if k.startswith('carton:')] or [9.9])
            Ac = (A - W.t) @ W.R
            out[pre + '.arm_carton'] = float(td.obb_cab(Ac, cc, ctx.half).min())
            d = W.static_dist(T)
            out[pre + '.tool_cabinet'] = min(v for k, v in d.items() if k.startswith('cab:'))
            out[pre + '.tool_neighbours'] = min([v for k, v in d.items() if k.startswith('carton:')] or [9.9])
            Pp = np.vstack([A[len(A) // 4:], T])[::2]
            out[pre + '.robot_amr'] = float(ev.amr_tree.query(Pp)[0].min())
            out[pre + '.robot_stand'] = float(ev.stand_tree.query(Pp)[0].min())
        allL = cKDTree(np.vstack([Al, Tl]))
        allR = cKDTree(np.vstack([Ar, Tr]))
        out['X.arm_arm'] = min(float(allL.query(Ar)[0].min()), float(allR.query(Al)[0].min()))
        out['X.tool_tool'] = float(cKDTree(Tl).query(Tr)[0].min())
        Tc = (Tr - W.t) @ W.R
        out['R.tool_carton'] = float(td.obb_cab(Tc, cc, ctx.half).min())
        Lc = (np.vstack([Al, Tl]) - W.t) @ W.R
        out['L.tool_carton'] = float(td.obb_cab(Lc, cc, ctx.half).min())
        out['L.armtool_carton'] = float(td.obb_cab((Al - W.t) @ W.R, cc, ctx.half).min())
        if flags.get('right_held'):
            Pc = ctx.cp + cc
            dd = np.maximum(np.abs(Pc[:, None, :] - ctx.sc[None, :, :]) - ctx.sh[None, :, :], 0.0)
            dist = np.linalg.norm(dd, axis=2).min(axis=0)
            out['C.carton_static'] = float(dist.min())
            out['C.carton_stand'] = float(td.obb_cab((ev.static['stand'] - W.t) @ W.R, cc, ctx.half).min())
            out['C.carton_amr'] = float(td.obb_cab((ev.static['amr'] - W.t) @ W.R, cc, ctx.half).min())
        return out

    LIM = dict(arm_cabinet=pk.CLR_ARM, arm_blocks=pk.CLR_ARM, arm_carton=pk.CLR_ARM, tool_cabinet=pk.CLR_TOOL_CAB, tool_neighbours=pk.CLR_TOOL_NB, robot_amr=pk.CLR_ARM, robot_stand=pk.CLR_ARM)

    def limits(self, flags):
        lim = {}
        for pre in ('L', 'R'):
            for k, v in self.LIM.items():
                lim[f'{pre}.{k}'] = v
        lim['X.arm_arm'] = pk.CLR_ARM
        lim['X.tool_tool'] = pk.CLR_TOOL_TOOL
        if flags.get('right_free'):
            lim['R.tool_carton'] = RIGHT_TOOL_CARTON_MIN
        if flags.get('left_tool_carton'):
            lim['L.tool_carton'] = LEFT_TOOL_CARTON_MIN
        else:
            lim['L.armtool_carton'] = None
            lim.pop('L.armtool_carton')
        if flags.get('right_held'):
            lim['C.carton_static'] = td.SLOT_MIN if flags.get('phase', 'A') == 'A' else td.STATIC_B
            lim['C.carton_stand'] = td.ROBOT_C
            lim['C.carton_amr'] = td.ROBOT_C
        return {k: (v + self.margin.get(k, 0.0) if v is not None else v) for k, v in lim.items()}


def check_timeline(tl, chk, lift0, c_fn, flags_fn, dt=0.02, t_end=None, stop_at_first=False, t_start=0.0):
    """dense synchronous check.  c_fn(t) -> carton centre (cabinet), flags_fn(t) -> flag dict.  returns (violations, slack-by-rule {rule: (min_mm, t, left_seg, right_seg)})"""
    T = t_end if t_end is not None else tl.total()
    n = int(math.ceil((T - t_start) / dt))
    viol, slack = [], {}
    chk.last_raw = {}
    for i in range(n + 1):
        t = min(t_start + i * dt, T)
        ql, qr = tl.q_at('left', t), tl.q_at('right', t)
        fr = tl.finger_q(t)
        lift = tl.lift_at(t, lift0)
        fl = flags_fn(t)
        cc = c_fn(t)
        c = chk.clear(ql, qr, fr, cc, lift, fl)
        lim = chk.limits(fl)
        for k, v_ in c.items():
            if k not in chk.last_raw or v_ < chk.last_raw[k][0]:
                chk.last_raw[k] = (v_, t)
        for k, L in lim.items():
            s = (c[k] - L) * 1000
            if k not in slack or s < slack[k][0]:
                slack[k] = (s, t, tl.seg_name('left', t), tl.seg_name('right', t))
            if s < 0:
                viol.append((round(t, 3), k, round(c[k] * 1000, 1), round(L * 1000, 1), tl.seg_name('left', t), tl.seg_name('right', t)))
                if stop_at_first:
                    return viol, slack
    return viol, slack


# ---------------------------------------------------------------------- schedule builder
DEFAULT = dict(
    name='cons',
    vj=0.5, aj=0.5,                      # joint-space transits (fraction of 0.785 rad/s, 5.24 rad/s^2)
    vc_aj=0.5,                           # acceleration scale of the Cartesian segments
    v_high=0.05,                         # stage -> pre (free air) tool speed
    v_app_fast=0.02, app_slow_mm=25.0, v_app_slow=0.02,
    clamp_force_s=None,                  # None = contact time (finger push 10 mm/s from the straddle gap) + 0.70 s force build-up (measured in Isaac: 20 N after 1.05 s from a 23 mm gap)
    press_settle=0.2, gate=0.5,          # vacuum on at press + press_settle (valve + 0.15 s), pull starts at press + gate
    v_pull=0.05, pull_slow_mm=0.0, v_pull_slow=0.05,   # first pull_slow_mm of the pull (breakaway from the row) at v_pull_slow
    pull_settle=0.15,                    # carton at rest before the clamp starts
    clamp_confirm=0.3, vent_dwell=0.3,
    v_ret_slow=0.05, ret_slow_mm=20.0, v_ret=0.05, v_ret_stage=0.05,
    v_ext=0.05, ext_delay=0.0,           # extract starts this long after the left retract started
    lift_T=3.0, lift_settle=0.2, lift_delay=0.0,
    up_mm=15.0,                          # waiting pose S: this far (vertical, 5 mm steps) above the pre pose (70 mm above the grasp pose along the tool axis)
    desc_off=0.0,                        # start of the final descent relative to the start of the pull (>= arrival at S)
    v_desc_fast=0.02, desc_slow_mm=20.0, v_desc_slow=0.02,
    right_delay=0.0,                     # start of the right R0 transit (s)
    straddle_m=STRADDLE_M,
    left_ret_delay=0.0,
    ret_mode='stage', v_aside=0.05,
    capture_s=0.0,                       # camera variant: left arm waits this long at the capture pose
    tol_split=0.0, close_mid_m=None,     # tolerance-first variant: split descent (last part after the pull) / two-stage clamp
)


def build(prm, base=None, ctx_info=None):
    """returns (Timeline, info dict with key times)"""
    P = dict(DEFAULT)
    P.update(prm)
    plan, B = base if base else load_base()
    B = dict(B, UP=B['UP'][int(round(P['up_mm']))])
    t_cart_s = P['vc_aj']
    tl = Timeline()
    info = dict(params=P)
    q_pre = finger_q_for_gap(pk.open_gap(T_CARTON + 2 * P['straddle_m']))
    t_clamp_q = pk.finger_q(T_CARTON)
    # ---------------- left: L0, L0b, L1, L2, L3
    L0, L0b, L1, L3 = B['L0'], B['L0b'], B['L1'], B['L3']
    t = 0.0
    tt = tp_speed(L0['q0'], L0['q'], None, 0, P['vj'], P['aj'])
    s = tl.add(Seg('left', 'L0 home->stage', L0['q0'], L0['q'], tt, t, kind='joint', speed=0.0, fingers=0.024))
    t = s.end + P['capture_s']                          # camera capture stop at the end of L0 (settle + exposure + compute), the right arm keeps moving
    info['t_capture'] = s.end
    ds0b = 0.12                                       # tool path of L0b (24 samples x 5 mm)
    tot0b = float(np.linalg.norm(0)) or ds0b
    tt = tp_speed(L0b['q0'], L0b['q'], len(L0b['q']) * 0.005, P['v_high'], 1.0, t_cart_s)
    s = tl.add(Seg('left', 'L0b stage->pre', L0b['q0'], L0b['q'], tt, t, kind='cart', speed=P['v_high'], fingers=0.024, tot=len(L0b['q']) * 0.005))
    t = s.end
    n1 = len(L1['q'])
    v1 = np.full(n1, P['v_app_slow'])
    n_fast = max(0, n1 - int(round(P['app_slow_mm'] / 5.0)))
    v1[:n_fast] = P['v_app_fast']
    tt = tp_speed(L1['q0'], L1['q'], n1 * 0.005, v1, 1.0, t_cart_s)
    s = tl.add(Seg('left', 'L1 approach', L1['q0'], L1['q'], tt, t, kind='cart', speed=float(v1.min()), fingers=0.024, tot=n1 * 0.005))
    t_press = s.end
    info['t_press'] = t_press
    t_close = t_press + P['press_settle']
    t_pull = t_press + P['gate']
    n3 = len(L3['q'])
    tot3 = P_PULL + PRESS_COMP
    v3 = np.full(n3, P['v_pull'])
    n_slow = int(round(P['pull_slow_mm'] / (tot3 / n3 * 1000.0)))
    v3[:n_slow] = min(P['v_pull_slow'], P['v_pull'])
    tt = tp_speed(L3['q0'], L3['q'], tot3, v3, 1.0, t_cart_s)
    s3 = tl.add(Seg('left', 'L3 pull', L3['q0'], L3['q'], tt, t_pull, kind='cart', speed=P['v_pull'], fingers=0.024, tot=tot3))
    prog = np.maximum(0.0, tot3 * (np.arange(1, n3 + 1) / n3) - PRESS_COMP)
    t_pe = s3.end
    info.update(t_close=t_close, t_pull=t_pull, t_pull_end=t_pe)
    # ---------------- right: R0 (home -> pre70 -> waiting pose S above it), final descent S -> pre70 -> fin, clamp
    R0, R1 = B['R0'], B['R1']
    UP = B['UP']                                         # IK samples (5 mm steps) of the vertical rise pre70 -> S
    qup = np.asarray(UP['qs'])
    nu = len(qup)
    tr = P['right_delay']
    tl.fingers.append((tr, 0.024, q_pre, False))
    q_rise = np.vstack([R0['q'], qup]) if nu else R0['q']
    tt = tp_speed(R0['q0'], q_rise, None, 0, P['vj'], P['aj'])
    sR0 = tl.add(Seg('right', 'R0 home->waiting pose', R0['q0'], q_rise, tt, tr, kind='joint', speed=0.0, fingers=q_pre))
    q_S = q_rise[-1]
    info['t_seat'] = sR0.end
    info['up_mm'] = nu * 5.0
    q_pre70 = R0['q'][-1]
    q_desc = np.vstack(([qup[-2::-1]] if nu > 1 else []) + ([q_pre70[None]] if nu else []) + [R1['q']])
    nrem = len(q_desc)
    v = np.full(nrem, P['v_desc_slow'])
    nf = max(0, nrem - int(round(P['desc_slow_mm'] / 5.0)))
    v[:nf] = P['v_desc_fast']
    if P['tol_split']:
        # tolerance-first: S -> pre70 (fingers still above the carton) may run during the pull; pre70 -> grasp pose only after the pull has ended and the carton is at rest
        nA = len(qup)
        qA = np.asarray(B['R1A']) if 'R1A' in B else np.vstack(([qup[-2::-1]] if nu > 1 else []) + [q_pre70[None]])
        q_pre70 = qA[-1] if 'R1A' in B else q_pre70
        tt = tp_speed(q_S, qA, nA * 0.005, P['v_desc_fast'], 1.0, t_cart_s)
        t_d0 = max(sR0.end, t_pull + P['desc_off'])
        s = tl.add(Seg('right', 'R1a descent S -> pre pose', q_S, qA, tt, t_d0, kind='cart', speed=P['v_desc_fast'], fingers=q_pre, tot=nA * 0.005))
        nB = len(R1['q'])
        vB = np.full(nB, P['v_desc_slow'])
        vB[:max(0, nB - int(round(P['desc_slow_mm'] / 5.0)))] = P['v_desc_fast']
        ttB = tp_speed(q_pre70, R1['q'], nB * 0.005, vB, 1.0, t_cart_s)
        t_b0 = max(s.end, t_pe + P['pull_settle'])
        s = tl.add(Seg('right', 'R1b descent to grasp pose', q_pre70, R1['q'], ttB, t_b0, kind='cart', speed=float(vB.min()), fingers=q_pre, tot=nB * 0.005))
        info['t_descb0'] = t_b0
    else:
        tt = tp_speed(q_S, q_desc, nrem * 0.005, v, 1.0, t_cart_s)
        t_d0 = max(sR0.end, t_pull + P['desc_off'])
        s = tl.add(Seg('right', 'R1 descent to grasp pose', q_S, q_desc, tt, t_d0, kind='cart', speed=float(v.min()), fingers=q_pre, tot=nrem * 0.005))
    t_desc_end = s.end
    info['t_desc0'] = t_d0
    # clamp
    t_c0 = max(t_pe + P['pull_settle'], t_desc_end + 0.1)
    q_cl = pk.finger_q(T_CARTON)
    if P['close_mid_m'] is not None:                       # two-stage close: fast (40 mm/s) to the gap 16 + 2 * close_mid_m, then push at 10 mm/s
        q_mid = finger_q_for_gap(T_CARTON + 2 * P['close_mid_m'])
        tl.fingers.append((t_c0, q_pre, q_mid, False))
        t_f = (q_pre - q_mid) / 0.040
        tl.fingers.append((t_c0 + t_f + 0.02, q_mid, tool_api.GRIP_CLOSE_Q, True))
        t_contact = t_f + 0.02 + (q_mid - q_cl) / 0.010
    else:
        tl.fingers.append((t_c0, q_pre, tool_api.GRIP_CLOSE_Q, True))               # drive target goes past the closed stop (force saturates at 24.3 N); geometry stops at the carton (q = t_clamp_q)
        t_contact = (max(q_pre - 0.012, 0.0) / 0.040 + (min(q_pre, 0.012) - q_cl) / 0.010)
    P['clamp_force_s'] = P['clamp_force_s'] if P['clamp_force_s'] is not None else round(t_contact + 0.70, 3)
    t_cc = t_c0 + P['clamp_force_s']
    t_vent = t_cc + P['clamp_confirm']
    t_ret0 = t_vent + P['vent_dwell'] + P['left_ret_delay']
    info.update(t_clamp0=t_c0, t_clamp_end=t_cc, t_vent=t_vent, t_ret0=t_ret0, t_desc_end=t_desc_end)
    # ---------------- left retract: 'stage' = L4 retract 100 mm, L4b to stage, L5 home (old); 'aside+/-' = L4a retract 30 mm, L4c aside 120 mm in +/- cabinet X, L6 joint transit home
    t_ret_end = t_ret0
    mode = P['ret_mode']
    if mode == 'stage':
        L4, L4b, L5 = B['L4'], B['L4b'], B['L5']
        n4 = len(L4['q'])
        v4 = np.full(n4, P['v_ret'])
        v4[:int(round(P['ret_slow_mm'] / 5.0))] = P['v_ret_slow']
        tt = tp_speed(L4['q0'], L4['q'], n4 * 0.005, v4, 1.0, t_cart_s)
        s = tl.add(Seg('left', 'L4 retract 100 mm', L4['q0'], L4['q'], tt, t_ret0, kind='cart', speed=P['v_ret'], fingers=0.024, tot=n4 * 0.005))
        tt = tp_speed(L4b['q0'], L4b['q'], len(L4b['q']) * 0.005, P['v_ret_stage'], 1.0, t_cart_s)
        s = tl.add(Seg('left', 'L4b retract to stage', L4b['q0'], L4b['q'], tt, s.end, kind='cart', speed=P['v_ret_stage'], fingers=0.024, tot=len(L4b['q']) * 0.005))
        tt = tp_speed(L5['q0'], L5['q'], None, 0, P['vj'], P['aj'])
        sL5 = tl.add(Seg('left', 'L5 ->home', L5['q0'], L5['q'], tt, s.end, kind='joint', speed=0.0, fingers=0.024))
        info['t_left_home'] = sL5.end
    else:
        A = B['ASIDE'][mode]
        q4a = np.asarray(A['q4a'])
        n4 = len(q4a)
        v4 = np.full(n4, P['v_ret'])
        v4[:int(round(P['ret_slow_mm'] / 5.0))] = P['v_ret_slow']
        tt = tp_speed(B['L3']['q'][-1], q4a, n4 * 0.005, v4, 1.0, t_cart_s)
        s = tl.add(Seg('left', 'L4a retract 30 mm', B['L3']['q'][-1], q4a, tt, t_ret0, kind='cart', speed=P['v_ret'], fingers=0.024, tot=n4 * 0.005))
        q4c = np.asarray(A['q4c'])
        tt = tp_speed(q4a[-1], q4c, len(q4c) * 0.005, P['v_aside'], 1.0, t_cart_s)
        s = tl.add(Seg('left', 'L4c aside 120 mm', q4a[-1], q4c, tt, s.end, kind='cart', speed=P['v_aside'], fingers=0.024, tot=len(q4c) * 0.005))
        info['t_aside_end'] = s.end
        info['t_aside_mid'] = s.start + 0.5 * s.dur
        if A.get('q6') is not None:
            q6 = np.asarray(A['q6'])
            tt = tp_speed(q4c[-1], q6, None, 0, P['vj'], P['aj'])
            sL6 = tl.add(Seg('left', 'L6 ->home', q4c[-1], q6, tt, s.end, kind='joint', speed=0.0, fingers=0.024))
            info['t_left_home'] = sL6.end
        else:
            info['t_left_home'] = s.end
        t_ret_end = s.end
    # ---------------- right extract + lift
    R4 = B['R4']
    nD = len(R4['q'])
    D = nD * 0.005 if False else EXTRACT_D
    tt = tp_speed(R4['q0'], R4['q'], D, P['v_ext'], 1.0, t_cart_s)
    t_x0 = t_ret0 + P['ext_delay']                       # relative to the START of the left retract
    sx = tl.add(Seg('right', 'R4 extract', R4['q0'], R4['q'], tt, t_x0, kind='cart', speed=P['v_ext'], fingers=t_clamp_q, tot=D))
    t_l0 = sx.end + P['lift_settle'] + P['lift_delay']
    tl.lift.append((t_l0, P['lift_T'], None, None))        # filled by the caller (needs lift0)
    t_end = t_l0 + P['lift_T']
    info.update(t_extract0=t_x0, t_extract_end=sx.end, t_lift0=t_l0, t_lift_end=t_end, t_cycle=t_end, prog=prog, n3=n3)
    tl.info = info
    return tl, info


def carton_fn_factory(tl, info, c_rest, lift0, extract_D=None, lift_step=None):
    lift_step = td.LIFT_STEP if lift_step is None else lift_step
    extract_D = EXTRACT_D if extract_D is None else extract_D
    s3 = tl.seg_by('left', 'L3')
    prog = info['prog']
    t3 = s3.t
    sx = tl.seg_by('right', 'R4')
    n = len(sx.t)

    def c_fn(t):
        c = c_rest.copy()
        if t <= s3.start:
            return c
        if t < s3.end:
            p = float(np.interp(t - s3.start, np.concatenate([[0.0], t3]), np.concatenate([[0.0], prog])))
            c[1] -= p
            return c
        c[1] -= P_PULL
        if t > sx.start:
            tc = min(t - sx.start, sx.dur)
            # fraction along the extract path = fraction of the tool travel; approximate by the sample index interpolation
            f = float(np.interp(tc, np.concatenate([[0.0], sx.t]), np.arange(0, n + 1) / n))
            c[1] -= extract_D * f
        (t0, T, a, b) = tl.lift[0]
        if t > t0:
            x = min((t - t0) / T, 1.0)
            c[2] += lift_step * 0.5 * (1 - math.cos(math.pi * x))
        return c
    return c_fn


def flags_fn_factory(tl, info):
    def f(t):
        return dict(left_holds=info['t_close'] <= t <= info['t_vent'],
                    right_free=t <= info['t_clamp0'],
                    right_held=t >= info['t_clamp_end'],
                    phase='A' if t < info['t_lift0'] else 'B',
                    left_tool_carton=t >= info['t_extract0'])
    return f


def make_up(ctx, K, B, pose, ups=(0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60)):
    """IK samples (5 mm steps) of the vertical rise from the pre pose (70 mm above the grasp pose) to waiting poses S; returns {up_mm: dict(qs=array)}"""
    ev = ctx.ev(pose['lift'], pose['sl'], pose['sr'], None)
    Rc = K['Rc']
    T70 = ctx.W.T_world(Rc, K['pre'])
    q70 = B['R0']['q'][-1]
    out = {}
    for u in ups:
        if u == 0:
            out[u] = dict(qs=np.zeros((0, 6)), ok=True)
            continue
        Ts = ctx.W.T_world(Rc, K['pre'] + np.array([0, 0, u / 1000.0]))
        qs, ok, why, mj = ev.ik_path('right', T70, Ts, q70)
        out[u] = dict(qs=np.array(qs), ok=ok, why=why)
    return out


def make_aside(ctx, K, B, pose, sign):
    """left retract 30 mm + aside 120 mm in +/- cabinet X (5 mm IK steps) from the pulled pose; returns dict(q4a, q4c, ok)"""
    ev = ctx.ev(pose['lift'], pose['sl'], pose['sr'], None)
    seqs = pk.build_sequences(ctx.W, 'topdown', P_PULL)
    s4 = [s for s in seqs['left'] if s.name.startswith('L4')][0]
    s5 = [s for s in seqs['left'] if s.name.startswith('L5')][0]
    qp = B['L3']['q'][-1]
    q4a, ok1, why1, _ = ev.ik_path('left', s4.T0, s4.T1, qp)
    T1 = s5.T0.copy()
    T2 = s5.T0.copy()
    xdir = ctx.W.R[:, 0]                                  # cabinet +X in the world frame
    T2[:3, 3] = T1[:3, 3] + sign * 0.12 * xdir
    q4c, ok2, why2, _ = ev.ik_path('left', T1, T2, q4a[-1] if q4a else qp)
    return dict(q4a=np.array(q4a), q4c=np.array(q4c), ok=ok1 and ok2, why=why1 or why2)


# ---------------------------------------------------------------------- left home transit that is valid for ANY progress of the right extract (union of right-arm / carton states)
import export_plan_ang40 as ex40  # noqa: E402


class UnionEv(ex40.StrictRRTEvaluator):
    """left arm clearances against a LIST of right-arm states (arm pose, finger q, carton pull [m], evaluator of the lift height of that state); + left tool / arm vs carton >= 15 mm"""
    states = []

    def clearances(self, arm, q, fingers, other_q, other_fingers, carton):
        out = {}
        for (evi, qr, fr, pull) in self.states:
            c = pk.Evaluator.clearances(evi, arm, q, fingers, qr, fr, pull)
            A, T = self.R.arm_points(arm, evi.Tb[arm], q, None)
            Pc = (np.vstack([A[::2], T[::2]]) - self.W.t) @ self.W.R
            cc = np.array(self.W.target['c'], float) + np.array([0.0, -pull, 0.0])
            c['tool_carton'] = float(td.obb_cab(Pc, cc, self.half).min()) + 0.0
            for k, v in c.items():
                out[k] = min(out.get(k, 9e9), v)
        return out

    def check(self, c):
        bad = pk.Evaluator.check(self, {k: v for k, v in c.items() if k != 'tool_carton'})
        if c.get('tool_carton', 9.9) < LEFT_TOOL_CARTON_MIN:
            bad.append('tool_carton')
        return bad


def left_home_union(ctx, K, B, pose, q_start, fracs=(0.0, 0.34, 0.67, 1.0), budget=1500, log=print):
    ev0 = ctx.ev(pose['lift'], pose['sl'], pose['sr'], None)
    ev1 = ctx.ev(pose['lift'] + td.LIFT_STEP, pose['sl'], pose['sr'], None)
    u = UnionEv(ctx.R, ctx.W, pose['lift'], pose['sl'], pose['sr'])
    u.half = ctx.half
    R4 = B['R4']
    qs4 = np.asarray(R4['q'])
    D = EXTRACT_D
    t_cl = pk.finger_q(T_CARTON)
    st = []
    for f in fracs:
        i = min(len(qs4) - 1, max(0, int(round(f * len(qs4))) - 1)) if f > 0 else None
        qr = qs4[i] if i is not None else B['R1']['q'][-1]
        st.append((ev0, qr, t_cl, P_PULL + D * f))
    st.append((ev1, qs4[-1], t_cl, P_PULL + D))
    u.states = st
    u.budget = budget
    q_home = np.zeros(6)
    qs = u.transit('left', np.asarray(q_start), q_home, 0.024, None, 0.024, P_PULL)
    return None if qs is None else np.array(qs)
