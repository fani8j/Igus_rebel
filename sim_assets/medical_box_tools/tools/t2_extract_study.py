#!/usr/bin/env python3
"""T2 (shelf 2) RIGHT-arm (gripper) extract-path study: HOW the gripper pulls the carton out after the clamp, with the 40 deg suction adapter on the left arm.

Problem (tests/results/angled_suction_study.md, `rightscan`): the repository front sequence pulls the carton STRAIGHT out of the row by `pull + D` (R4) and lifts 50 mm (R5); at the end of the
straight pull the right arm is folded against the robot's own stand (robot_stand clearance < 15 mm for every parking combo, best 7.7 mm).
This study keeps ALL clearance rules (tools/parking.py: arm/cabinet/stock/stand >= 15 mm, tool vs neighbours >= 3 mm, tool-tool >= 10 mm) and the grasp (R0..R3), and changes only what happens after the clamp:
  phase A (constrained)  straight pull along the row (-Y_c) ONLY until the carton's rear end has cleared the shelf front edge (y = 0.05) and the neighbours (front y = 0.07) by a margin
                          (rear end y <= 0.038 -> pull from the clamp 0.182 m instead of 0.24; derived below from data/cabinet_geometry.json);
  phase B (free)          the carton is held in free air in front of the shelf: candidates (a) diagonal/sideways move, (b) raise/lower, (c) carton yaw/pitch, (d) lift / right-slider motion,
                          (e) shorter final 'out' pose (the 50 mm lift step is replaced by the dz of the end pose).
Extra checks (the repository evaluator has none of these for a HELD carton): the carton (box attached rigidly to the gripper TCP, pose from FK) vs cabinet + neighbouring cartons (phase A: no penetration,
the slot gap is 0.5 mm; phase B: >= 10 mm), vs the robot stand / AMR / left arm + left tool (>= 15 mm), vs the right arm links (>= 15 mm, the repository `arm_carton` rule).
Every path is IK-continuous (KDL, branch-flip limit 0.12 rad per step) and sampled at <= 5 mm / 0.02 rad (rotation) per step with ALL samples checked (the repository checks every 3rd).
Kinematics + point-sampled collision model only (no FCL): a screen, the Isaac replay confirms.

  nice -n 19 python3 tools/t2_extract_study.py run [--workers 4]     -> tests/results/t2_extract_study.json
  python3 tools/t2_extract_study.py report                            -> tests/results/t2_extract_study.md
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # <= 4 worker processes means 4 cores, not 4 x BLAS threads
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
from scipy.spatial.transform import Rotation as Rot, Slerp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parking as pk  # noqa: E402
import parking_study as ps  # noqa: E402
import robot_kin as rk  # noqa: E402
import angled_suction_study as asu  # noqa: E402
import export_plan_ang40 as ex40  # noqa: E402

OUT = HERE.parent / 'tests' / 'results'
THETA = 40.0
TNAME = 'T2'
SL = -0.005973                      # left slider (home)
STEP_M, STEP_RAD = 0.005, 0.02
JUMP = 0.12                         # branch-flip limit, rad per step (pk.Evaluator.ik_path)
MARGIN_A = 0.012                    # m: clearance of the carton rear end to the shelf front edge at the end of phase A (task: ~10 mm)
C_CARTON_STATIC_B = 0.010           # m: carton vs cabinet/neighbours in phase B
C_CARTON_ROBOT = 0.015              # m: carton vs stand / AMR / left arm + tool
C_CARTON_FINAL = 0.030              # m: carton vs cabinet at the final pose ("sensible place to hold it, fully out")
JM_MIN_DEG = 3.0                    # deg: minimum distance of any right-arm joint to its limit along the path (task: joint limits with margin)
SLOT_MIN = 0.0003                   # m: phase A carton vs neighbours (slot gap 0.5 mm in the cabinet model)
FING = None                         # set in Ctx


_ROBOTS = {}


def robot40(theta):
    """the 40 deg scratch-URDF robot WITHOUT rewriting the URDF file (asu.robot() rewrites it on every call: a race between worker processes)"""
    if theta not in _ROBOTS:
        fn = asu.SCRATCH / f'medicine_angled_{theta:g}.urdf'
        if not fn.exists():
            fn = asu.make_urdf(theta)
        _ROBOTS[theta] = rk.Robot(urdf_path=fn)
    return _ROBOTS[theta]


class MeshRobot(rk.Robot):
    """WHAT-IF only: collision points sampled on the real mesh SURFACE instead of its convex hull (the repository model uses hulls: the lift carriage hull is 2.1 x the mesh volume)"""

    def col_points(self, link):
        if link in self._col:
            return self._col[link]
        pts = []
        for c in self.link[link].collisions:
            T = rk.Tmat(rk.rpy_R(*c.origin.rpy), c.origin.xyz) if c.origin is not None else np.eye(4)
            pts.append(self._geom_points(c.geometry, T))
        P = np.vstack(pts) if pts else np.zeros((0, 3))
        if len(P) > 6000:
            P = P[np.random.default_rng(0).choice(len(P), 6000, replace=False)]
        self._col[link] = P
        return P

    def _geom_points(self, g, T):
        if type(g).__name__ in ('Box', 'Cylinder'):
            return super()._geom_points(g, T)
        import trimesh
        fn = g.filename
        if fn.startswith('file://'):
            m = trimesh.load(fn[len('file://'):], force='mesh')
        else:
            pk_, rel = fn[len('package://'):].split('/', 1)
            m = trimesh.load(str(rk.PKG[pk_] / rel), force='mesh')
        sc = getattr(g, 'scale', None)
        V = np.asarray(m.vertices, float) * (np.asarray(sc, float) if sc is not None else 1.0)
        mm = trimesh.Trimesh(V, m.faces, process=False)
        P = np.vstack([mm.vertices, mm.sample(max(200, int(mm.area / 0.00012)))])
        return P @ T[:3, :3].T + T[:3, 3]


def fkey(x):
    return int(round(x * 1e4))


class Ctx:
    """one parking pose + target: robot with the 40 deg adapter, world, carton model, cached per-(lift, slider) evaluators"""

    def __init__(self, d, lat, theta=THETA, tname=TNAME, robot=None):
        self.R = robot if robot is not None else robot40(theta)
        self.cab = rk.Cabinet()
        self.shelf, box, which = ps.TARGETS[tname]
        self.tg = self.cab.pick(self.shelf, box, which)
        self.d, self.lat = d, lat
        self.W = rk.World(self.cab, self.shelf, self.tg, d, lat)
        self.pull = rk.PULL_OUT
        self.seq = pk.build_sequences(self.W, 'front', self.pull)
        self.info = self.seq['info']
        self.by = {s.name.split(' ')[0]: s for s in self.seq['right']}
        W = self.W
        self.h, self.l, self.t = W.h, W.l, W.t_carton
        self.fing_open, self.fing_closed = pk.finger_q(self.t + 0.004), pk.finger_q(self.t)
        self.off = self.l / 2 - (rk.GRIP_TCP - rk.GRIP_STOP - rk.G_NOM)         # carton centre along the tool z axis (TCP is 21.7 mm inside the carton from the spine)
        self.half = np.array([self.t / 2, self.h / 2, self.l / 2])               # tool axes: x = across (thickness), y = -Z_c (height), z = +Y_c (length)
        self.c_loc = np.array([0.0, 0.0, self.off])
        self.cy, self.spine = self.tg['c'][1], self.info['spine']
        self.y_rear0 = self.cy + self.l / 2 - self.pull                          # carton rear end y after the 100 mm suction pull
        shelf_front = self.cab.boxes[f'Shelf_0{self.shelf}'][0][1]                # shelf front edge y
        nb_front = self.spine                                                     # neighbours' spines (same box family) start at the spine
        self.y_stop = min(shelf_front, nb_front) - MARGIN_A                       # rear end y at the end of phase A
        self.sA = self.y_rear0 - self.y_stop                                      # straight pull from the clamp [m]
        self.shelf_front = shelf_front
        # carton surface samples (tool frame): faces 8 mm, edges 4 mm
        sp = 0.008
        xs, ys, zs = (np.linspace(-a, a, max(2, int(math.ceil(2 * a / sp)) + 1)) for a in self.half)
        pts = [(x, y, z) for x in xs for y in ys for z in zs if (abs(abs(x) - self.half[0]) < 1e-9 or abs(abs(y) - self.half[1]) < 1e-9 or abs(abs(z) - self.half[2]) < 1e-9)]
        self.cpts = np.array(pts) + self.c_loc
        self._ev = {}
        self._left = {}
        self.fin_T = self.by['R3'].T0                                              # clamp pose (world)
        self.p_fin_c = np.array([self.tg['c'][0], self.spine - self.pull + (rk.GRIP_TCP - rk.GRIP_STOP - rk.G_NOM), self.tg['c'][2]])
        self.R_fin_c = pk.R_GRIP_FR
        # static boxes in the cabinet frame as arrays for the vectorised carton query
        names = list(self.W.static)
        self.sn = names
        self.sc = np.array([self.W.static[k][0] for k in names])
        self.sh = np.array([self.W.static[k][1] for k in names])

    # ------------------------------------------------------------------ cached evaluator per (lift, right slider)
    def ev(self, lift, sr):
        k = (fkey(lift), fkey(sr))
        if k not in self._ev:
            e = pk.Evaluator(self.R, self.W, lift, SL, sr)
            Ao, To = self.R.arm_points('left', e.Tb['left'], np.zeros(6), None)
            e.left_A, e.left_T = Ao, To
            e.left_tree = cKDTree(np.vstack([Ao, To]))
            e.left_tool_tree = cKDTree(To)
            self._ev[k] = e
            if len(self._ev) > 400:
                self._ev.pop(next(iter(self._ev)))
        return self._ev[k]

    def tcp_world(self, p_c, R_c):
        return self.W.T_world(R_c, p_c)

    # ------------------------------------------------------------------ clearances (repository rules + held carton)
    def clr(self, q, lift, sr, Tw, fine=False, detail=False):
        """q: right arm joints; Tw: TCP pose in the world (carton attached).  Returns dict of clearances [m] (+ optional per-pair detail)"""
        e = self.ev(lift, sr)
        W = self.W
        A, Tt = self.R.arm_points('right', e.Tb['right'], q, self.fing_closed)
        sub = 1 if fine else 2
        A, Tt = A[::sub], Tt[::sub]
        out = {}
        d = W.static_dist(A)
        out['arm_cabinet'] = min(v for k, v in d.items() if k.startswith('cab:'))
        out['arm_blocks'] = min([v for k, v in d.items() if k.startswith('carton:')] or [9.9])
        # held carton as OBB
        Rt, pt = Tw[:3, :3], Tw[:3, 3]
        cc = Rt @ self.c_loc + pt
        out['arm_carton'] = float(rk_obb(A, cc, Rt, self.half).min())
        d = W.static_dist(Tt)
        out['tool_cabinet'] = min(v for k, v in d.items() if k.startswith('cab:'))
        out['tool_neighbours'] = min([v for k, v in d.items() if k.startswith('carton:')] or [9.9])
        P = np.vstack([A[len(A) // 4:], Tt])
        Ps = P[::sub]
        out['robot_amr'] = float(e.amr_tree.query(Ps)[0].min())
        d_st, i_st = e.stand_tree.query(Ps)
        out['robot_stand'] = float(d_st.min())
        out['arm_arm'] = float(e.left_tree.query(A[::sub])[0].min())
        out['tool_tool'] = float(e.left_tool_tree.query(Tt[::sub])[0].min())
        # carton vs the rest (exact point-to-OBB for the robot point sets, sampled surface for the static boxes)
        Pw = self.cpts @ Rt.T + pt
        Pc = (Pw - W.t) @ W.R
        dd = np.maximum(np.abs(Pc[:, None, :] - self.sc[None, :, :]) - self.sh[None, :, :], 0.0)
        dist = np.linalg.norm(dd, axis=2).min(axis=0)               # per static box
        isc = np.array([k.startswith('cab:') for k in self.sn])
        out['carton_cabinet'] = float(dist[isc].min())
        out['carton_neighbours'] = float(dist[~isc].min()) if (~isc).any() else 9.9
        out['carton_stand'] = float(rk_obb(e.stand_pts_all(self), cc, Rt, self.half).min())
        out['carton_amr'] = float(rk_obb(e.amr_pts_all(self), cc, Rt, self.half).min())
        out['carton_left'] = float(rk_obb(np.vstack([e.left_A, e.left_T]), cc, Rt, self.half).min())
        if detail:
            out['_pairs'] = self.pairs(q, lift, sr)
        return out

    def pairs(self, q, lift, sr, k=4):
        """closest (right arm link, stand/AMR link) pairs, full point sets: [(mm, arm part, other part)] (base_link excluded: it sits on its own slider by construction)"""
        e = self.ev(lift, sr)
        R = self.R
        qd = dict(zip(R.arm_joints['right'], q))
        qd['arm_right_finger_left_joint'] = qd['arm_right_finger_right_joint'] = self.fing_closed
        T = R.subtree('arm_right_base_link', e.Tb['right'], qd)
        Ts = R.subtree('world', np.eye(4), {'lift_joint': lift, 'slider_left_joint': SL, 'slider_right_joint': sr})
        res = []
        for sn in ['stand', 'camera_riser', 'camera_boom', 'gemini336L_camera_link', 'lift', 'slider_left', 'slider_right', 'd200_base_link']:
            Ps = R.col_points(sn) @ Ts[sn][:3, :3].T + Ts[sn][:3, 3]
            tr = cKDTree(Ps)
            for an in ['arm_right_' + a for a in ('motor1', 'link1', 'motor2', 'link2', 'motor3', 'link3', 'motor4', 'link4', 'motor5', 'link5', 'link6')] + ['arm_right_gripper_base', 'arm_right_finger_left', 'arm_right_finger_right']:
                P = R.col_points(an) @ T[an][:3, :3].T + T[an][:3, 3]
                if len(P):
                    res.append((float(tr.query(P)[0].min()) * 1000, an.replace('arm_right_', ''), sn))
        res.sort()
        return [(round(a, 1), b, c) for a, b, c in res[:k]]


def rk_obb(P, c, R, half):
    L = (P - c) @ R
    return np.linalg.norm(np.maximum(np.abs(L) - half, 0.0), axis=1)


def _stand_all(self, ctx):
    if not hasattr(self, '_sa'):
        T = ctx.R.subtree('world', np.eye(4), {'lift_joint': self.lift, 'slider_left_joint': SL, 'slider_right_joint': self.sr})
        self._sa = {}
        for nm, links in (('stand', ['stand', 'camera_riser', 'camera_boom', 'gemini336L_camera_link', 'lift', 'slider_left', 'slider_right']), ('amr', ['d200_base_link'])):
            self._sa[nm] = np.vstack([ctx.R.col_points(l) @ T[l][:3, :3].T + T[l][:3, 3] for l in links if len(ctx.R.col_points(l))])
    return self._sa['stand']


def _amr_all(self, ctx):
    _stand_all(self, ctx)
    return self._sa['amr']


pk.Evaluator.stand_pts_all = _stand_all             # additive helpers on the repository class (this module only)
pk.Evaluator.amr_pts_all = _amr_all


# ---------------------------------------------------------------------- limits of the rules
LIM = dict(arm_cabinet=pk.CLR_ARM, arm_blocks=pk.CLR_ARM, arm_carton=pk.CLR_ARM, tool_cabinet=pk.CLR_TOOL_CAB, tool_neighbours=pk.CLR_TOOL_NB, robot_amr=pk.CLR_ARM, robot_stand=pk.CLR_ARM,
           arm_arm=pk.CLR_ARM, tool_tool=pk.CLR_TOOL_TOOL)


def margins(c, phase):
    """rule name -> margin [m] (negative = violated) for the phase rules"""
    m = {k: c[k] - v for k, v in LIM.items()}
    st = min(c['carton_cabinet'], c['carton_neighbours'])
    if phase == 'A':
        m['carton_slot'] = st - SLOT_MIN
    else:
        m['carton_static'] = st - C_CARTON_STATIC_B
    for k in ('carton_stand', 'carton_amr', 'carton_left'):
        m[k] = c[k] - C_CARTON_ROBOT
    return m


def violations(c, phase):
    bad = [k for k, v in LIM.items() if c[k] < v]
    if phase == 'A':
        if c['carton_cabinet'] < SLOT_MIN or c['carton_neighbours'] < SLOT_MIN:
            bad.append('carton_slot')
    else:
        if c['carton_cabinet'] < C_CARTON_STATIC_B or c['carton_neighbours'] < C_CARTON_STATIC_B:
            bad.append('carton_static')
    for k in ('carton_stand', 'carton_amr', 'carton_left'):
        if c[k] < C_CARTON_ROBOT:
            bad.append(k)
    return bad


# ---------------------------------------------------------------------- paths
def interp_pose(p0, R0, p1, R1, n):
    """n samples (excluding the start) of a linear position / slerp rotation path"""
    if n < 1:
        return []
    key = Rot.from_matrix(np.stack([R0, R1]))
    sl = Slerp([0.0, 1.0], key)
    out = []
    for i in range(1, n + 1):
        s = i / n
        out.append((p0 + (p1 - p0) * s, sl([s]).as_matrix()[0], s))
    return out


def nsteps(p0, R0, p1, R1, lift0=0, lift1=0, sr0=0, sr1=0):
    rot = Rot.from_matrix(R0.T @ R1).magnitude()
    return max(1, int(math.ceil(np.linalg.norm(p1 - p0) / STEP_M)), int(math.ceil(rot / STEP_RAD)), int(math.ceil(abs(lift1 - lift0) / STEP_M)), int(math.ceil(abs(sr1 - sr0) / STEP_M)))


class PathResult(dict):
    pass


def run_path(ctx, q0, keys, fine=False, stop_on_fail=True):
    """keys: list of dict(p, R, lift, sr, phase) = end states of consecutive straight (task space) legs, starting at the state of q0 (keys[0] is the START state, phase of leg i is keys[i]['phase']).
    Returns dict(ok, reason, minclr, jmargin, q_end, qs (every sample), worst {key: (value, leg index, sample index)})"""
    R = ctx.R
    q = q0
    qs, states = [q0], [(keys[0]['p'], keys[0]['R'], keys[0]['lift'], keys[0]['sr'])]
    minc, worst, viol = {}, {}, {}
    jm = 9.9
    maxj = 0.0
    nb = 0
    for li in range(1, len(keys)):
        k0, k1 = keys[li - 1], keys[li]
        n = nsteps(k0['p'], k0['R'], k1['p'], k1['R'], k0['lift'], k1['lift'], k0['sr'], k1['sr'])
        for p, Rc, s in interp_pose(k0['p'], k0['R'], k1['p'], k1['R'], n):
            lift = k0['lift'] + (k1['lift'] - k0['lift']) * s
            sr = k0['sr'] + (k1['sr'] - k0['sr']) * s
            e = ctx.ev(lift, sr)
            Tw = ctx.tcp_world(p, Rc)
            Tb = e.Tb_inv['right'] @ Tw
            qn = R.ik('right', Tb, q)
            if qn is None:
                qn = R.ik_multi('right', Tb, [q] + pk.SEEDS[:4])
                if qn is None:
                    return PathResult(ok=False, reason=f'no IK (leg {li}, s={s:.2f})', minclr=minc, jmargin=jm, worst=worst, qs=qs, states=states, maxjump=maxj, leg=li, viol=viol)
            j = float(np.max(np.abs(qn - q)))
            maxj = max(maxj, j)
            if j > JUMP:
                return PathResult(ok=False, reason=f'branch flip (leg {li}, s={s:.2f}, jump {j:.2f} rad)', minclr=minc, jmargin=jm, worst=worst, qs=qs, states=states, maxjump=maxj, leg=li, viol=viol)
            jm = min(jm, float(np.min(np.minimum(qn - R.qmin['right'], R.qmax['right'] - qn))))
            c = ctx.clr(qn, lift, sr, Tw, fine=fine)
            for kk, v in c.items():
                if v < minc.get(kk, 9.9):
                    minc[kk] = v
                    worst[kk] = (v, li, nb)
            qs.append(qn)
            states.append((p, Rc, lift, sr))
            nb += 1
            q = qn
            bad = violations(c, k1['phase'])
            if bad:
                mg = margins(c, k1['phase'])
                for b in bad:
                    viol[b] = min(viol.get(b, 9.9), mg[b])
            if bad and stop_on_fail:
                return PathResult(ok=False, reason=f'{bad} {[round(c[b.replace("carton_static", "carton_cabinet").replace("carton_slot", "carton_cabinet")] * 1000, 1) for b in bad]} (leg {li}, s={s:.2f})', minclr=minc, jmargin=jm,
                                  worst=worst, qs=qs, states=states, maxjump=maxj, leg=li, viol=viol)
    return PathResult(ok=True, reason='', minclr=minc, jmargin=jm, worst=worst, qs=qs, states=states, maxjump=maxj, q_end=q, viol=viol)


# ====================================================================== study driver
LEFT_POSES = [(0.38, 0.08), (0.38, 0.10), (0.38, 0.12), (0.40, 0.06), (0.40, 0.10), (0.40, 0.12)]     # parking poses where the 40 deg LEFT sequence is feasible (angled_suction_study stageA_left_set)
REF_POSES = [(0.46, 0.06), (0.48, 0.06), (0.50, 0.06), (0.52, 0.06), (0.50, 0.00)]                  # right-arm-only reference poses (left NOT feasible there per the angled study): "what would be needed"
LIFTS = [-0.6235, -0.6110, -0.5985, -0.5860, -0.5735, -0.5485, -0.5235, -0.4735]
SRS = [round(x, 3) for x in np.arange(0.0, 0.2601, 0.02)]
ROLLS = (0.0, math.pi)              # the two jaws are symmetric: the same grasp with the gripper rolled by 180 deg about its approach axis


def Rz_tool(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def branches(ctx, lift, sr, roll):
    """distinct IK solutions of the clamp pose (seeded from pk.SEEDS)"""
    e = ctx.ev(lift, sr)
    Rc = ctx.R_fin_c @ Rz_tool(roll)
    Tb = e.Tb_inv['right'] @ ctx.tcp_world(ctx.p_fin_c, Rc)
    sols = []
    for sd in pk.SEEDS:
        q = ctx.R.ik('right', Tb, sd)
        if q is not None and all(np.max(np.abs(q - o)) > 0.15 for o in sols):
            sols.append(q)
    return sols, Rc


def key(ctx, p, Rc, lift, sr, phase):
    return dict(p=np.asarray(p, float), R=Rc, lift=lift, sr=sr, phase=phase)


def slack_of(minclr, which=None):
    """min over the repository rules of (clearance - limit) in mm, plus the carton rules"""
    sl = {k: (minclr[k] - LIM[k]) * 1000 for k in LIM if k in minclr}
    for k in ('carton_stand', 'carton_amr', 'carton_left'):
        if k in minclr:
            sl[k] = (minclr[k] - C_CARTON_ROBOT) * 1000
    return sl


def summarize(ctx, pr, keys, lift, sr):
    """compact record of a PathResult"""
    sl = slack_of(pr['minclr']) if pr['minclr'] else {}
    viol = {k: round(v * 1000, 1) for k, v in pr.get('viol', {}).items()}
    rec = dict(reached=bool(pr['ok'] or pr['reason'] == '' or ('no IK' not in pr['reason'] and 'branch flip' not in pr['reason'])),
               ik_ok=('no IK' not in pr['reason'] and 'branch flip' not in pr['reason']), reason=pr['reason'][:100], n=len(pr['qs']),
               min_clearance_mm={k: round(v * 1000, 1) for k, v in pr['minclr'].items()}, violated_slack_mm=viol,
               worst_slack_mm=round(min(sl.values()), 1) if sl else None, worst_rule=(min(sl, key=sl.get) if sl else None),
               joint_margin_deg=round(math.degrees(pr['jmargin']), 1) if pr['jmargin'] < 9 else None, max_joint_jump_rad=round(pr['maxjump'], 3))
    if 'robot_stand' in pr['worst']:
        v, li, idx = pr['worst']['robot_stand']
        pos, Rc, l_, s_ = pr['states'][idx + 1] if idx + 1 < len(pr['states']) else pr['states'][-1]
        rec['stand_worst'] = dict(mm=round(v * 1000, 1), leg=li, pull_from_clamp_mm=round(float(ctx.p_fin_c[1] - pos[1]) * 1000), pairs=ctx.pairs(pr['qs'][idx + 1] if idx + 1 < len(pr['qs']) else pr['qs'][-1], l_, s_))
    return rec


def cell_study(args):
    """phase A (straight pull to the end of the slot) for every IK branch of one (pose, lift, slider, roll) cell"""
    d, lat, lift, sr, roll = args
    ctx = get_ctx(d, lat)
    sols, Rc = branches(ctx, lift, sr, roll)
    out = []
    pA = ctx.p_fin_c + np.array([0, -ctx.sA, 0])
    for bi, q in enumerate(sols):
        keys = [key(ctx, ctx.p_fin_c, Rc, lift, sr, 'A'), key(ctx, pA, Rc, lift, sr, 'A')]
        pr = run_path(ctx, q, keys, stop_on_fail=False)
        rec = summarize(ctx, pr, keys, lift, sr)
        if rec['ik_ok']:
            Tw = ctx.tcp_world(pA, Rc)
            c = ctx.clr(pr['qs'][-1], lift, sr, Tw, fine=True)
            rec['A_end_fine_mm'] = {k: round(v * 1000, 1) for k, v in c.items()}
            rec['A_end_violations'] = violations(c, 'A') if True else []
        rec['branch_q_deg'] = np.degrees(q).round(1).tolist()
        rec['branch'] = bi
        out.append(rec)
    return dict(d=d, lat=lat, lift=lift, sr=sr, roll=roll, branches=out)


_CTX = {}


def get_ctx(d, lat):
    k = (d, lat)
    if k not in _CTX:
        if len(_CTX) > 3:
            _CTX.clear()
        _CTX[k] = Ctx(d, lat)
    return _CTX[k]


def candidates():
    """phase B candidate families.  each: (family, name, dict(dx, dy, dz, yaw, pitch, dlift, dsr, shape)); dx = across the cabinet (+ = towards the robot's right), dy = additional pull back (-Y_c), dz = up"""
    C = []
    C.append(('C0 repository', 'straight pull to D=0.24 then lift 50 mm', dict(repo=True)))
    C.append(('C1 phase A only', 'straight pull 0.182 m (rear end 12 mm outside the shelf edge), no further motion', dict()))
    for dy in (0.04, 0.08, 0.12, 0.16):
        C.append(('(e) shorter / longer straight out', f'A + {dy * 1000:.0f} mm further straight back', dict(dy=dy)))
    for dz in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        C.append(('(b) raise', f'A + raise {dz * 1000:.0f} mm', dict(dz=dz)))
    for dz in (-0.05, -0.10):
        C.append(('(b) lower', f'A + lower {-dz * 1000:.0f} mm', dict(dz=dz)))
    for dx in (0.10, 0.20, 0.30, 0.40, 0.50):
        C.append(('(a) sideways (to the robot right)', f'A + sideways {dx * 1000:.0f} mm right', dict(dx=dx)))
    for dx in (-0.10, -0.20):
        C.append(('(a) sideways (to the robot left)', f'A + sideways {-dx * 1000:.0f} mm left', dict(dx=dx)))
    for dx, dy in ((0.10, 0.10), (0.20, 0.10), (0.30, 0.10), (0.20, 0.20), (0.40, 0.20), (0.40, 0.0)):
        for shape in ('diag', 'lat_first'):
            C.append(('(a) diagonal / L-shaped', f'A + right {dx * 1000:.0f} / back {dy * 1000:.0f} ({shape})', dict(dx=dx, dy=dy, shape=shape)))
    for dx, dz in ((0.10, 0.10), (0.20, 0.15), (0.30, 0.20), (0.40, 0.10), (0.40, 0.25)):
        C.append(('(a)+(b) sideways + raise', f'A + right {dx * 1000:.0f} / up {dz * 1000:.0f}', dict(dx=dx, dz=dz)))
    for yaw in (-45, -30, -15, 15, 30, 45):
        C.append(('(c) carton yaw', f'A + right 200 mm with yaw {yaw:+d} deg', dict(dx=0.20, yaw=yaw)))
    for pit in (-30, -15, 15, 30):
        C.append(('(c) carton pitch', f'A + raise 100 mm with pitch {pit:+d} deg', dict(dz=0.10, pitch=pit)))
    for dsr in (-0.06, 0.06, 0.12):
        C.append(('(d) slider during B', f'A + right 200 mm, sR {dsr:+.2f} m during B', dict(dx=0.20, dsr=dsr)))
    for dl in (0.05, 0.10, 0.20):
        C.append(('(d) lift during B', f'A + raise 100 mm, lift +{dl * 1000:.0f} mm during B', dict(dz=0.10, dlift=dl)))
    return C


def build_keys(ctx, Rc, lift, sr, par):
    pf = ctx.p_fin_c
    if par.get('repo'):
        D = ctx.info['D']
        pE = pf + np.array([0, -D, 0])
        return [key(ctx, pf, Rc, lift, sr, 'A'), key(ctx, pf + np.array([0, -ctx.sA, 0]), Rc, lift, sr, 'A'), key(ctx, pE, Rc, lift, sr, 'B'), key(ctx, pE + np.array([0, 0, 0.05]), Rc, lift, sr, 'B')]
    pA = pf + np.array([0, -ctx.sA, 0])
    keys = [key(ctx, pf, Rc, lift, sr, 'A'), key(ctx, pA, Rc, lift, sr, 'A')]
    dx, dy, dz = par.get('dx', 0.0), par.get('dy', 0.0), par.get('dz', 0.0)
    yaw, pit = math.radians(par.get('yaw', 0)), math.radians(par.get('pitch', 0))
    Rn = Rot.from_euler('z', yaw).as_matrix() @ Rot.from_euler('x', pit).as_matrix() @ Rc
    lift2, sr2 = float(np.clip(lift + par.get('dlift', 0.0), -0.6235, 0.6265)), float(np.clip(sr + par.get('dsr', 0.0), 0.0, 0.26))
    pB = pA + np.array([dx, -dy, dz])
    if not (dx or dy or dz or yaw or pit or par.get('dlift') or par.get('dsr')):
        return keys
    if par.get('shape') == 'lat_first':
        keys.append(key(ctx, pA + np.array([dx, 0, 0]), Rc, lift, sr, 'B'))
    keys.append(key(ctx, pB, Rn, lift2, sr2, 'B'))
    return keys


def cand_study(args):
    """all candidates for one (pose, lift, sr, roll, branch q): the FULL path (clamp -> phase A -> phase B), every sample checked, no early stop (so the record shows every rule it breaks)
    and, if phase A itself is IK-reachable, the phase-B part alone started from the A end pose ('B alone': what phase B would achieve if phase A were allowed)"""
    d, lat, lift, sr, roll, bi = args
    ctx = get_ctx(d, lat)
    sols, Rc = branches(ctx, lift, sr, roll)
    q0 = sols[bi]
    res = []
    pA = ctx.p_fin_c + np.array([0, -ctx.sA, 0])
    prA = run_path(ctx, q0, [key(ctx, ctx.p_fin_c, Rc, lift, sr, 'A'), key(ctx, pA, Rc, lift, sr, 'A')], stop_on_fail=False)
    a_ik = ('no IK' not in prA['reason'] and 'branch flip' not in prA['reason'])
    for fam, name, par in candidates():
        keys = build_keys(ctx, Rc, lift, sr, par)
        pr = run_path(ctx, q0, keys, stop_on_fail=False)
        rec = summarize(ctx, pr, keys, lift, sr)
        rec.update(family=fam, name=name, params={k: v for k, v in par.items()})
        # feasibility per the task: IK continuity + all rules for the whole path
        rec['feasible'] = bool(pr['ok'] and not pr['viol'] and pr['reason'] == '' and (rec['joint_margin_deg'] is None or rec['joint_margin_deg'] >= JM_MIN_DEG))
        if len(keys) > 2 and a_ik:
            kb = keys[1:]
            prb = run_path(ctx, prA['qs'][-1], kb, stop_on_fail=False)
            recb = summarize(ctx, prb, kb, lift, sr)
            rec['B_alone'] = dict(ik_ok=recb['ik_ok'], reason=recb['reason'], violated_slack_mm=recb['violated_slack_mm'], worst_slack_mm=recb['worst_slack_mm'], worst_rule=recb['worst_rule'],
                                  min_clearance_mm=recb['min_clearance_mm'], stand_worst=recb.get('stand_worst'), feasible=bool(prb['ok'] and not prb['viol'] and (recb['joint_margin_deg'] is None or recb['joint_margin_deg'] >= JM_MIN_DEG)))
        res.append(rec)
    return dict(d=d, lat=lat, lift=lift, sr=sr, roll=roll, branch=bi, branch_q_deg=np.degrees(q0).round(1).tolist(), candidates=res)


def approach_check(args):
    """repository heuristics for R0..R3 (stage transit, approach, clamp) at (pose, lift, sr): stage variants tried in order, left arm at home"""
    d, lat, lift, sr = args
    ctx = get_ctx(d, lat)
    variants = pk.build_all(ctx.W, 'front', ctx.pull)
    ev = pk.Evaluator(ctx.R, ctx.W, lift, SL, sr)
    why = ''
    for vi, sq in enumerate(variants):
        r = ev.run_arm('right', sq['right'][:4], np.zeros(6), 0.024, record=False)
        if r['ok']:
            return dict(d=d, lat=lat, lift=lift, sr=sr, ok=True, variant=vi, clr_mm={k: round(v * 1000, 1) for k, v in r['clr'].items()}, jmargin_deg=round(math.degrees(r['jmargin']), 1))
        why = r['reason'][:80]
    return dict(d=d, lat=lat, lift=lift, sr=sr, ok=False, reason=why)


def left_reach(args):
    """does the 40 deg LEFT sequence have IK + clearance at the key poses (stage->pre, press, pulled) at (d, lat) for any lift / left slider?  (screen only; the full evaluation is angled_suction_study / export_plan_ang40)"""
    d, lat = args
    ctx = get_ctx(d, lat)
    sq = pk.build_sequences(ctx.W, 'front', ctx.pull)
    by = {x.name.split(' ')[0]: x for x in sq['left']}
    keyT = [by['L0b'].T1, by['L1'].T1, by['L3'].T1]
    n_ik = n_ok = 0
    best = -1e9
    for lift in (-0.6235, -0.6, -0.575, -0.55, -0.5, -0.45):
        for sl in (0.0, -0.006, -0.03, -0.06, -0.09, -0.12, -0.16, -0.2, -0.26):
            ev = pk.Evaluator(ctx.R, ctx.W, lift, sl, 0.006)
            qp, qs = None, []
            for T_ in keyT:
                q = ev.ik_pose('left', T_, ([qp] if qp is not None else []) + pk.SEEDS)
                if q is None:
                    break
                qp = q
                qs.append(q)
            if len(qs) < 3:
                continue
            n_ik += 1
            ok, mn = True, 9.9
            for q, cp in zip(qs, (0.0, 0.0, 0.1)):
                c = ev.clearances('left', q, 0.024, np.zeros(6), 0.024, cp)
                if ev.check(c):
                    ok = False
                mn = min(mn, min(c[k] - LIM[k] for k in LIM))
            n_ok += ok
            best = max(best, mn)
    return dict(d=d, lat=lat, cells_with_IK=n_ik, cells_clear=n_ok, best_slack_mm=round(best * 1000, 1) if n_ik else None)


def run(a):
    t0 = time.time()
    fn = OUT / 't2_extract_study.json'
    data = dict(meta=dict(cmd=' '.join(sys.argv), theta_deg=THETA, margin_A_mm=MARGIN_A * 1000, limits_mm={k: v * 1000 for k, v in LIM.items()}, carton_rules_mm=dict(static_B=C_CARTON_STATIC_B * 1000, robot=C_CARTON_ROBOT * 1000, slot_min=SLOT_MIN * 1000)))
    ctx0 = Ctx(0.4, 0.06)
    data['meta']['geometry'] = dict(y_rear0_m=ctx0.y_rear0, shelf_front_y_m=ctx0.shelf_front, neighbour_front_y_m=ctx0.spine, y_stop_m=ctx0.y_stop, phase_A_pull_from_clamp_m=ctx0.sA,
                                    repo_total_pull_from_clamp_m=ctx0.info['D'], carton_h_l_t_m=[ctx0.h, ctx0.l, ctx0.t], tcp_inside_carton_m=rk.GRIP_TCP - rk.GRIP_STOP - rk.G_NOM)
    poses = LEFT_POSES + REF_POSES
    with mp.Pool(min(4, a.workers)) as pool:
        # 1. phase A, every cell
        jobs = [(d, lat, lift, sr, roll) for d, lat in poses for lift in LIFTS for sr in SRS for roll in ROLLS]
        cells = pool.map(cell_study, jobs, chunksize=2)
        data['phaseA_cells'] = cells
        print('phase A cells', len(cells), round(time.time() - t0), 's', flush=True)
        # 2. best cells per pose (max worst-slack of the A-end over IK-ok branches, fine clearances) -> candidate families + approach check
        best = {}
        for c in cells:
            for b in c['branches']:
                if not b['ik_ok'] or 'A_end_fine_mm' not in b:
                    continue
                sl = slack_of({k: v / 1000 for k, v in b['A_end_fine_mm'].items()})
                w = min(sl.values())
                k = (c['d'], c['lat'])
                if k not in best or w > best[k][0]:
                    best[k] = (w, c['lift'], c['sr'], c['roll'], b['branch'])
        data['best_cell_per_pose'] = {f'{k[0]:g}|{k[1]:g}': dict(worst_slack_mm=round(v[0], 1), lift=v[1], sr=v[2], roll=v[3], branch=v[4]) for k, v in best.items()}
        jobs = [(k[0], k[1], v[1], v[2], v[3], v[4]) for k, v in best.items()]
        data['candidates'] = pool.map(cand_study, jobs, chunksize=1)
        print('candidate families', len(jobs), round(time.time() - t0), 's', flush=True)
        # 3. approach (R0..R3) with the repository heuristics at the best cell of each pose and at a few neighbours
        jobs = [(k[0], k[1], v[1], v[2]) for k, v in best.items()]
        data['approach_best_cell'] = pool.map(approach_check, jobs, chunksize=1)
        jobs = [(d, lat, lift, sr) for d, lat in LEFT_POSES for lift in LIFTS[:3] for sr in SRS]
        data['approach_scan_left_poses'] = pool.map(approach_check, jobs, chunksize=2)
        data['left_reach'] = pool.map(left_reach, [(dd, la) for dd in (0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50) for la in (-0.04, 0.0, 0.04, 0.08)], chunksize=1)
    data['elapsed_s'] = round(time.time() - t0)
    fn.write_text(json.dumps(data, indent=1, default=float))
    print('written', fn, data['elapsed_s'], 's')


def window(a):
    """right-arm-only window scan: for finer (d, lat) the best over (lift, slider, roll, branch) of the worst slack of the WHOLE phase-A path (clamp -> A end) and the reach of the clamp pose.  Merged into the json as 'd_window'"""
    t0 = time.time()
    fn = OUT / 't2_extract_study.json'
    data = json.load(open(fn))
    poses = [(round(d, 3), lat) for d in np.arange(0.38, 0.5001, 0.01) for lat in (-0.04, 0.0, 0.04, 0.08, 0.12)]
    jobs = [(d, lat, lift, sr, roll) for d, lat in poses for lift in LIFTS[:5] for sr in SRS for roll in ROLLS[:1]]
    with mp.Pool(min(4, a.workers)) as pool:
        cells = pool.map(cell_study, jobs, chunksize=4)
    win = {}
    for c in cells:
        k = f"{c['d']:g}|{c['lat']:g}"
        w = win.setdefault(k, dict(d=c['d'], lat=c['lat'], cells_clamp_ik=0, cells_A_ik=0, best_path_slack_mm=-1e9, best_rule='', best_cell=None, best_A_end_stand_mm=-1e9, n_pass=0))
        for b in c['branches']:
            w['cells_clamp_ik'] += 1
            if not b['ik_ok']:
                continue
            w['cells_A_ik'] += 1
            if b['worst_slack_mm'] is not None and b['worst_slack_mm'] > w['best_path_slack_mm']:
                w['best_path_slack_mm'], w['best_rule'], w['best_cell'] = b['worst_slack_mm'], b['worst_rule'], (c['lift'], c['sr'])
            if not b['violated_slack_mm'] and (b['joint_margin_deg'] is None or b['joint_margin_deg'] >= JM_MIN_DEG):
                w['n_pass'] += 1
            w['best_A_end_stand_mm'] = max(w['best_A_end_stand_mm'], b['A_end_fine_mm']['robot_stand'])
    data['d_window'] = dict(lats=[-0.04, 0.0, 0.04, 0.08, 0.12], rows=list(win.values()), note='lifts -0.6235..-0.5735 (5), slider 0..0.26, roll 0; best_path_slack = max over cells of the min slack over the whole phase-A path; n_pass = branches that pass every rule over the whole phase A', elapsed_s=round(time.time() - t0))
    fn.write_text(json.dumps(data, indent=1, default=float))
    print('window written', round(time.time() - t0), 's')


def whatif(a):
    """hull vs real-mesh-surface collision points for the stand/lift/sliders on the phase-A path of the best cells (is the 15 mm stand rule failure a convex-hull artefact?)  Merged into the json as 'whatif_mesh'"""
    fn = OUT / 't2_extract_study.json'
    data = json.load(open(fn))
    MR = MeshRobot(asu.SCRATCH / 'medicine_angled_40.urdf')
    rows = []
    for (d, lat, lift, sr) in [(0.38, 0.08, -0.6235, 0.06), (0.4, 0.06, -0.6235, 0.06), (0.4, 0.06, -0.6235, 0.12), (0.38, 0.12, -0.611, 0.14), (0.4, 0.12, -0.6235, 0.18), (0.46, 0.0, -0.6235, 0.08)]:
        for nm, rob in (('convex hull (repository model)', None), ('mesh surface samples', MR)):
            ctx = Ctx(d, lat, robot=rob)
            sols, Rc = branches(ctx, lift, sr, 0.0)
            pA = ctx.p_fin_c + np.array([0, -ctx.sA, 0])
            for bi, q in enumerate(sols[:1]):
                pr = run_path(ctx, q, [key(ctx, ctx.p_fin_c, Rc, lift, sr, 'A'), key(ctx, pA, Rc, lift, sr, 'A')], stop_on_fail=False)
                rows.append(dict(d=d, lat=lat, lift=lift, sr=sr, model=nm, ik_ok=('no IK' not in pr['reason'] and 'branch flip' not in pr['reason']), min_robot_stand_mm=round(pr['minclr'].get('robot_stand', 9) * 1000, 1),
                                 min_arm_arm_mm=round(pr['minclr'].get('arm_arm', 9) * 1000, 1), joint_margin_deg=round(math.degrees(pr['jmargin']), 1), violated_mm={k: round(v * 1000, 1) for k, v in pr['viol'].items()}))
    data['whatif_mesh'] = rows
    fn.write_text(json.dumps(data, indent=1, default=float))
    print('whatif written')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'report', 'window', 'whatif'])
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.cmd == 'run':
        run(a)
    elif a.cmd == 'window':
        window(a)
    elif a.cmd == 'whatif':
        whatif(a)
    else:
        report()


def report():
    d = json.load(open(OUT / 't2_extract_study.json'))
    M = d['meta']
    g = M['geometry']
    L = []
    w = L.append
    w('# T2 right-arm extract study (gripper pull-out), 40 deg suction adapter on the left arm')
    w('')
    w(f"Generated by `tools/t2_extract_study.py` ({M['cmd']}); raw data `tests/results/t2_extract_study.json` ({d['elapsed_s']} s). Kinematics + point-sampled collision model (tools/robot_kin.py), simulation only.")
    w('')
    w('## Geometry (derived from data/cabinet_geometry.json)')
    w('')
    w(f"* carton accuforce h x l x t = {g['carton_h_l_t_m'][0] * 1000:.0f} x {g['carton_h_l_t_m'][1] * 1000:.0f} x {g['carton_h_l_t_m'][2] * 1000:.0f} mm, upright in the row, spine (front edge) at y = {g['neighbour_front_y_m']:.3f}; shelf 2 front edge y = {g['shelf_front_y_m']:.3f}; the shelf above is only 9 mm over the carton top, the shelf below 1 mm under its bottom, neighbours touch the slot sides (0.5 mm gap): the carton can only move straight along Y until its REAR end is out.")
    w(f"* after the suction pull (100 mm) the rear end is at y = {g['y_rear0_m']:.3f}. Phase A ends when the rear end is {M['margin_A_mm']:.0f} mm in front of the shelf edge: rear y = {g['y_stop_m']:.3f}, i.e. the gripper pulls **{g['phase_A_pull_from_clamp_m'] * 1000:.0f} mm** from the clamp instead of the repository {g['repo_total_pull_from_clamp_m'] * 1000:.0f} mm (D). Only {(g['repo_total_pull_from_clamp_m'] - g['phase_A_pull_from_clamp_m']) * 1000:.0f} mm can be saved, so most of the pull is unavoidable and straight.")
    w(f"* the gripper TCP sits {g['tcp_inside_carton_m'] * 1000:.1f} mm inside the carton from the spine; the held carton (box 220 x 250 x 16 mm) is attached to the TCP and checked against cabinet/neighbours (phase A: no penetration, phase B >= {M['carton_rules_mm']['static_B']:.0f} mm), robot stand/AMR/left arm+tool (>= {M['carton_rules_mm']['robot']:.0f} mm) and the right arm links (15 mm).")
    w('')
    w('## 1. Phase A alone (straight pull to the end of the slot), every parking pose / lift / right slider / gripper roll / IK branch')
    w('')
    w('Left-feasible poses are the 40 deg left sequence poses of the angled study (`stageA_left_set`: d <= 0.40). Rows REF are right-arm-only reference poses (left NOT feasible there). Cells = lift (8 values -0.6235..-0.4735) x right slider (0..0.26 m step 0.02) x gripper roll (0, 180 deg) x IK branches.')
    w('')
    w('| d | lat | cells with IK of clamp + A end | cells passing all rules at A end | best A-end robot_stand mm (cell) | best worst-slack mm (rule) | note |')
    w('|---|---|---|---|---|---|---|')
    by = {}
    for c in d['phaseA_cells']:
        by.setdefault((c['d'], c['lat']), []).append(c)
    for (dd, la), cs in by.items():
        n_ik = n_pass = 0
        best_st, best_cell, best_w = -1e9, None, (-1e9, '')
        for c in cs:
            for b in c['branches']:
                if not b['ik_ok'] or 'A_end_fine_mm' not in b:
                    continue
                n_ik += 1
                cc = {k: v / 1000 for k, v in b['A_end_fine_mm'].items()}
                sl = slack_of(cc)
                wk = min(sl, key=sl.get)
                if not violations(cc, 'A'):
                    n_pass += 1
                if cc['robot_stand'] * 1000 > best_st:
                    best_st, best_cell = cc['robot_stand'] * 1000, (c['lift'], c['sr'], c['roll'])
                if sl[wk] > best_w[0]:
                    best_w = (sl[wk], wk)
        tag = 'REF' if (dd, la) in REF_POSES else 'left-feasible'
        w(f"| {dd:g} | {la:g} | {n_ik} | {n_pass} | {best_st:.1f} (lift {best_cell[0] if best_cell else ''}, sR {best_cell[1] if best_cell else ''}, roll {math.degrees(best_cell[2]) if best_cell else 0:.0f}) | {best_w[0]:.1f} ({best_w[1]}) | {tag} |")
    w('')
    w('Reading: at every left-feasible pose NO (lift, slider, roll, branch) keeps the right arm >= 15 mm from the stand at the END OF PHASE A (the carton just clear of the shelf). Because phase A is a fixed straight line of the gripper TCP in the world, no later phase-B motion (diagonal, raise, rotation, slider/lift) can repair it, and a lift/slider schedule during A would have to END in one of these cells.')
    w('')
    if 'd_window' in d:
        w('### 1b. Where could the right arm do phase A at all? (right-arm-only window scan)')
        w('')
        w('Per (d, lat): best over lift (5 lowest) x slider (0..0.26) x IK branch of the worst slack (clearance - limit) over the WHOLE phase-A path; `pass` = branches passing every rule over the whole path with >= %.0f deg joint margin.' % JM_MIN_DEG)
        w('')
        w('| d | lat | clamp-pose IK cells | cells with the whole phase A reachable | best path slack mm (rule) at (lift, sR) | best A-end stand mm | pass |')
        w('|---|---|---|---|---|---|---|')
        for r in d['d_window']['rows']:
            if r['cells_A_ik'] == 0 and r['d'] not in (0.5,):
                pass
            bs = '-' if r['best_cell'] is None else f"{r['best_path_slack_mm']} ({r['best_rule']}) at {tuple(r['best_cell'])}"
            w(f"| {r['d']:g} | {r['lat']:g} | {r['cells_clamp_ik']} | {r['cells_A_ik']} | {bs} | {r['best_A_end_stand_mm'] if r['cells_A_ik'] else '-'} | {r['n_pass']} |")
        w('')
    if 'left_reach' in d:
        w('### 1c. Where can the 40 deg LEFT sequence reach T2? (IK of stage->pre / press / pulled + clearances, lift x left slider grid)')
        w('')
        w('| d | lat | cells with IK | cells clear (all rules at the key poses) |')
        w('|---|---|---|---|')
        for r in d['left_reach']:
            w(f"| {r['d']:g} | {r['lat']:g} | {r['cells_with_IK']} | {r['cells_clear']} |")
        w('')
    if 'whatif_mesh' in d:
        w('### 1d. What-if: is the stand failure a convex-hull artefact?')
        w('')
        w('Phase-A path of the best cells with the stand/lift/slider collision points sampled on the real mesh surface instead of the convex hull (lift carriage hull = 2.1 x mesh volume). Same rules.')
        w('')
        w('| d | lat | lift | sR | model | phase A IK ok | min robot_stand mm | min arm_arm mm | joint margin deg | violated (mm below limit) |')
        w('|---|---|---|---|---|---|---|---|---|---|')
        for r in d['whatif_mesh']:
            w(f"| {r['d']:g} | {r['lat']:g} | {r['lift']} | {r['sr']} | {r['model']} | {r['ik_ok']} | {r['min_robot_stand_mm']} | {r['min_arm_arm_mm']} | {r['joint_margin_deg']} | {r['violated_mm']} |")
        w('')
    w('## 2. Approach (R0..R3) with the repository heuristics')
    w('')
    ok = [a for a in d['approach_scan_left_poses'] if a['ok']]
    w(f"Left-feasible poses x lift (3 lowest) x slider (14): {len(ok)} of {len(d['approach_scan_left_poses'])} cells have a collision-free stage transit + approach + clamp: " + ', '.join(f"(d {a['d']:g}, lat {a['lat']:g}, lift {a['lift']}, sR {a['sr']})" for a in ok) + '.')
    w('')
    w('## 3. Candidate table (full path clamp -> phase A -> phase B, all samples at <= 5 mm / 0.02 rad, no early stop)')
    w('')
    w('"feasible" = IK continuity + every rule over the whole path. "min stand" = min robot_stand over the whole path; "worst" = the rule with the smallest slack (clearance - limit, mm); "B alone" = phase B started from the A-end pose (what B would do if A were allowed to violate).')
    w('')
    best_by_pose = d['best_cell_per_pose']
    for cd in d['candidates']:
        key_ = f"{cd['d']:g}|{cd['lat']:g}"
        tag = 'REF (left not feasible)' if (cd['d'], cd['lat']) in REF_POSES else 'left-feasible'
        w(f"### pose d {cd['d']:g}, lat {cd['lat']:g} ({tag}); lift {cd['lift']}, sR {cd['sr']}, roll {math.degrees(cd['roll']):.0f} deg, branch q = {cd['branch_q_deg']}")
        w('')
        w('| family | candidate | feasible | IK ok | min stand mm | worst rule (slack mm) | joint margin deg | rules violated (mm below limit) | B alone: feasible / min stand mm / worst |')
        w('|---|---|---|---|---|---|---|---|---|')
        for r in cd['candidates']:
            mc = r['min_clearance_mm']
            ba = r.get('B_alone')
            bas = '-' if not ba else f"{'yes' if ba['feasible'] else 'no'} / {ba['min_clearance_mm'].get('robot_stand', '')} / {ba['worst_rule']} ({ba['worst_slack_mm']})"
            w(f"| {r['family']} | {r['name']} | {'**YES**' if r['feasible'] else 'no'} | {'yes' if r['ik_ok'] else 'no: ' + r['reason'][:40]} | {mc.get('robot_stand', '')} | {r['worst_rule']} ({r['worst_slack_mm']}) | {r['joint_margin_deg']} | {r['violated_slack_mm']} | {bas} |")
        w('')
    # closest
    allc = [(r['worst_slack_mm'], cd, r) for cd in d['candidates'] if (cd['d'], cd['lat']) not in REF_POSES for r in cd['candidates'] if r['ik_ok'] and r['worst_slack_mm'] is not None]
    w('## 4. Result')
    w('')
    feas_left = [(cd, r) for cd in d['candidates'] if (cd['d'], cd['lat']) not in REF_POSES for r in cd['candidates'] if r['feasible']]
    feas_ref = [(cd, r) for cd in d['candidates'] if (cd['d'], cd['lat']) in REF_POSES for r in cd['candidates'] if r['feasible']]
    w(f"* candidates feasible at a LEFT-feasible parking pose: **{len(feas_left)}**.")
    w(f"* candidates feasible at the right-arm-only REF poses: {len(feas_ref)}" + (': ' + '; '.join(f"d {cd['d']:g} lat {cd['lat']:g}: {r['name']}" for cd, r in feas_ref[:12]) if feas_ref else '') + '.')
    if allc:
        allc.sort(key=lambda z: -z[0])
        s0, cd, r = allc[0]
        w(f"* closest candidate at a left-feasible pose: d {cd['d']:g} lat {cd['lat']:g} lift {cd['lift']} sR {cd['sr']}: '{r['name']}', worst rule {r['worst_rule']} short by {-s0:.1f} mm, " + (f"limiting pair at the worst waypoint: {r.get('stand_worst')}" if r.get('stand_worst') else ''))
    w('')
    # what would be needed
    lp = [r for r in d.get('d_window', {}).get('rows', []) if r['d'] <= 0.40 and r['cells_A_ik']]
    gap = [r for r in d.get('d_window', {}).get('rows', []) if r['d'] > 0.40 and r['cells_A_ik']]
    lr = [r for r in d.get('left_reach', []) if r['cells_with_IK']]
    w('### What would be needed')
    w('')
    if lp:
        b = max(lp, key=lambda r: r['best_path_slack_mm'])
        w(f"* **Stand clearance (left-feasible poses, d <= 0.40):** the best whole-phase-A path still breaks the robot_stand rule by {-b['best_path_slack_mm']:.1f} mm (d {b['d']:g}, lat {b['lat']:g}, lift/sR {tuple(b['best_cell'])}); the limiting pair is the right forearm/wrist (link4, motor5, link5, link6) against the lift carriage `lift` and `slider_left` at roughly 100-160 mm of pull from the clamp (see the pair lists in the table of section 4 and `stand_worst` in the json). Hull vs mesh-surface sampling changes this by about 1 mm only (1d). I.e. the rule would need ~11-14 mm more room, or the stand rule relaxed from 15 mm to about 3 mm (best whole-path minimum is {15 + b['best_path_slack_mm']:.1f} mm).")
    if gap:
        b = max(gap, key=lambda r: r['best_path_slack_mm'])
        w(f"* **Distance window of the right arm alone:** the whole phase A can be done only around d = 0.45 ... 0.47 (best slack {b['best_path_slack_mm']:+.1f} mm at d {b['d']:g}, lat {b['lat']:g}), and there the joint margin is only ~2 deg (< {JM_MIN_DEG:.0f} deg) and the clamp pose is nearly out of reach; for d >= 0.48 the clamp pose is out of the arm's reach (1b).")
    if lr:
        w(f"* **Left arm:** the 40 deg suction sequence has IK only up to d = {max(r['d'] for r in lr):g} (1c). The windows do not overlap: the right arm needs d >= ~0.45, the left arm needs d <= 0.40, i.e. at least ~50 mm more left reach (longer adapter / other angle) or a second AMR stop between the arm phases (d +60 mm, which also leaves the right arm marginal: joint margin 2 deg, stand slack +2 mm).")
    w('')
    (OUT / 't2_extract_study.md').write_text('\n'.join(L) + '\n')
    print('written', OUT / 't2_extract_study.md')


if __name__ == '__main__':
    main()
