"""Local Cartesian correction of the parallel T2 plan from a camera estimate of the cabinet pose.  NEW file (simulation study).

The estimate (lateral / depth / height in m, yaw in rad) is the displacement of the cabinet (spine point s) in the NOMINAL cabinet frame:  p_true = Rz(yaw) (p - s) + s + d.
Every waypoint after the capture (left L0b stage->pre, L1 approach, L3 pull, L4a retract, L4c aside; right pre-seat descent S -> pre -> grasp, extract) is moved with that rigid transform
(position AND tool orientation), the joint path is re-solved by straight-line IK in 5 mm steps (robot_kin / KDL, seeded with the previous solution): no RRT, no re-plan.  Joint transits (L0, R0, L6) are
not touched; the right arm waits at its nominal waiting pose (25 mm above the pre pose) until the corrected descent starts.  Fail closed (returns None + reason) if the estimate is out of the gate, an IK step fails,
a joint step jumps > 0.12 rad (branch flip) or the joint margin drops below 3 deg.
Residual errors the camera cannot see are injected into the COMMANDED paths so that the sim robot (whose bases are exactly nominal) reproduces them:
  cal_right = (dlat_m, dyaw_rad): the right arm base calibration error: physical = E (planned), E = lateral translation along cabinet X and a yaw about the right arm base; command = E . planned.
  pad_shift_m: pad seating offset, lateral (cabinet X) shift of the left tool on the spine for L1 .. L4c.
"""
import math
import time

import numpy as np

import parking as pk
import parallel_t2_lib as L

GATE = dict(lat=0.0085, depth=0.012, height=0.008, yaw=math.radians(3.0))


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rigid(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def world_G(W, est, spine_c):
    """world-frame transform of the cabinet displacement estimate"""
    s = np.array(spine_c, float)
    d = np.array([est['lateral'], est['depth'], est['height']], float)
    Rg = Rz(est['yaw'])
    Gc = rigid(Rg, s + d - Rg @ s)                         # cabinet frame: p -> Rg (p - s) + s + d
    Tn = rigid(W.R, W.t)
    return Tn @ Gc @ np.linalg.inv(Tn)


def right_E(W, ev, cal_right):
    """world transform of the right arm base calibration error (lateral along cabinet X, yaw about the arm base)"""
    if not cal_right or (cal_right[0] == 0 and cal_right[1] == 0):
        return np.eye(4)
    b = ev.Tb['right'][:3, 3]
    Rg = Rz(cal_right[1])
    E = rigid(Rg, b - Rg @ b)
    E[:3, 3] += W.R[:, 0] * cal_right[0]
    return E


def stage_pose(ctx):
    """world TCP pose of the capture stage (end of L0 = start of L0b) of the nominal plan"""
    seqL = pk.build_all(ctx.W, 'front', L.P_PULL)[1]['left']
    return next(s for s in seqL if s.name.split()[0] == 'L0b').T0.copy()


def waiting_pose(ctx, K, B):
    """world TCP pose of the right arm waiting pose S of the nominal plan"""
    up = int(round(B_up(B)))
    return ctx.W.T_world(K['Rc'], K['pre'] + np.array([0, 0, up / 1000.0]))


def stage_for_estimate(ctx, pose, est, spine_c, q_stage):
    """joint solution of the capture stage moved by a scan estimate (refinement stop placed at the estimate): returns (q, reason); fail closed on a gate / IK problem"""
    if abs(est['lateral']) > GATE['lat'] or abs(est['depth']) > GATE['depth'] or abs(est['height']) > GATE['height'] or abs(est['yaw']) > GATE['yaw'] or not all(np.isfinite([est['lateral'], est['depth'], est['height'], est['yaw']])):
        return None, 'estimate outside the gate (fail closed)'
    ev = ctx.ev(pose['lift'], pose['sl'], pose['sr'], None)
    T0 = stage_pose(ctx)
    T1 = world_G(ctx.W, est, spine_c) @ T0
    qq, ok, why, mj = ev.ik_path('left', T0, T1, np.asarray(q_stage, float))
    if not ok:
        return None, why
    return np.array(qq[-1]), ''


def correct(ctx, K, B, pose, est, spine_c, cal_right=None, pad_shift=0.0, log=print, T_stage=None, T_S=None):
    t0 = time.time()
    W, R = ctx.W, ctx.R
    ev = ctx.ev(pose['lift'], pose['sl'], pose['sr'], None)
    jm_min = math.radians(3.0)
    if abs(est['lateral']) > GATE['lat'] or abs(est['depth']) > GATE['depth'] or abs(est['height']) > GATE['height'] or abs(est['yaw']) > GATE['yaw'] or not all(np.isfinite([est['lateral'], est['depth'], est['height'], est['yaw']])):
        return None, dict(reason='estimate outside the gate (fail closed)', est=est)
    G = world_G(W, est, spine_c)
    E = right_E(W, ev, cal_right)
    shift_pad = np.eye(4)
    shift_pad[:3, 3] = W.R[:, 0] * pad_shift
    seqL = pk.build_all(W, 'front', L.P_PULL)[1]['left']           # stage variant 1 (the variant of the plan)
    seqT = pk.build_sequences(W, 'topdown', L.P_PULL)['left']
    by = {s.name.split()[0]: s for s in seqL}
    byT = {s.name.split()[0]: s for s in seqT}
    Bc = dict(B)

    def path(arm, T0, T1, qs):
        qq, ok, why, mj = ev.ik_path(arm, T0, T1, qs)
        if not ok:
            return None, why
        qq = np.array(qq)
        full = np.vstack([qs, qq])
        if np.max(np.abs(np.diff(full, axis=0))) > 0.12:
            return None, 'joint step > 0.12 rad'
        if min(float(np.min(np.minimum(q - R.qmin[arm], R.qmax[arm] - q))) for q in qq) < jm_min:
            return None, 'joint margin < 3 deg'
        return qq, ''

    def ent(name, qarr, q0):
        d = dict(B[name]) if name in B else {}
        d['q'] = qarr
        d['q0'] = np.asarray(q0)
        return d
    # ---------------- left (after the capture at the end of L0)
    q = B['L0']['q'][-1]
    T_stage = by['L0b'].T0 if T_stage is None else T_stage          # opt-in: the arm waits at a stage moved by the scan estimate
    seq = [('L0b', by['L0b'].T0, G @ by['L0b'].T1, np.eye(4)), ('L1', None, G @ by['L1'].T1, shift_pad), ('L3', None, G @ by['L3'].T1, shift_pad)]
    Tcur = T_stage
    for nm, _, T1, sh in seq:
        T1c = sh @ T1
        T0c = Tcur if nm == 'L0b' else Tcur
        qq, why = path('left', T0c, T1c, q)
        if qq is None:
            return None, dict(reason=f'left {nm}: {why}')
        Bc[nm] = ent(nm, qq, q)
        q, Tcur = qq[-1], T1c
    T_asd = byT['L5'].T0.copy()
    T_asd[:3, 3] = T_asd[:3, 3] - 0.12 * W.R[:, 0]                     # aside in cabinet -X (the plan's L4c)
    for nm, seg_T1 in (('L4a', byT['L4'].T1), ('L4c', T_asd)):
        T1 = shift_pad @ G @ seg_T1
        qq, why = path('left', Tcur, T1, q)
        if qq is None:
            return None, dict(reason=f'left {nm}: {why}')
        Bc.setdefault('ASIDE', {})
        q, Tcur = qq[-1], T1
        Bc[nm + '_c'] = qq
    Bc['ASIDE'] = {'aside-': dict(q4a=Bc['L4a_c'], q4c=Bc['L4c_c'], q6=B['ASIDE']['aside-']['q6'])}
    # ---------------- right: S (nominal waiting pose) -> pre pose -> grasp pose, extract
    Rc, Tw = K['Rc'], (lambda p: W.T_world(Rc, p))
    up = int(round(B_up(B)))
    qup = np.asarray(B['UP'][up]['qs'])
    qS = np.vstack([B['R0']['q'][-1:], qup])[-1]
    T_S = Tw(K['pre'] + np.array([0, 0, up / 1000.0])) if T_S is None else T_S      # opt-in: the right arm waits at a waiting pose moved by the scan estimate
    Tpre = E @ G @ Tw(K['pre'])
    Tfin = E @ G @ Tw(K['fin'])
    Text = E @ G @ Tw(K['ext'])
    qA, why = path('right', T_S, Tpre, qS)
    if qA is None:
        return None, dict(reason=f'right descent S -> pre: {why}')
    q1, why = path('right', Tpre, Tfin, qA[-1])
    if q1 is None:
        return None, dict(reason=f'right descent pre -> grasp: {why}')
    q4, why = path('right', Tfin, Text, q1[-1])
    if q4 is None:
        return None, dict(reason=f'right extract: {why}')
    Bc['R1A'] = qA
    Bc['R1'] = ent('R1', q1, qA[-1])
    Bc['R4'] = ent('R4', q4, q1[-1])
    info = dict(compute_s=time.time() - t0, est=est, shift_mm=dict(lat=est['lateral'] * 1000, depth=est['depth'] * 1000, height=est['height'] * 1000, yaw_deg=math.degrees(est['yaw'])),
                n_ik=len(Bc['L0b']['q']) + len(Bc['L1']['q']) + len(Bc['L3']['q']) + len(qA) + len(q1) + len(q4) + len(Bc['L4a_c']) + len(Bc['L4c_c']))
    return Bc, info


def B_up(B):
    return float(B.get('UP_MM', 25.0))
