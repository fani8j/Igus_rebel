#!/usr/bin/env python3
"""Kinematic feasibility of opening a catheter PEEL POUCH with the two bag cups (cad/medical_box_tooling_v1/bag_cup_module) of the dual-arm medical-box robot.
No robot, no Isaac, no ROS runtime (only xacro/check_urdf for the scratch URDF).  Libraries (unmodified): robot_kin.py (URDF kinematics, KDL IK, point-sampled collision model),
the scratch URDF /home/farhan/.cache_medicine_scratch/medicine_v7.urdf (v7 left tool, right gripper) + the cup modules -> NEW scratch file medicine_v7_bagcups.urdf.

  source /opt/ros/humble/setup.bash
  nice -n 19 python3 tools/bag_peel_reach.py urdf                    # scratch URDF with both cup modules + check_urdf + TCP check
  nice -n 19 python3 tools/bag_peel_reach.py maps --workers 4        # stage 1: per-arm reach maps in the arm-base frame (IK, joint/q5/continuity gates)
  nice -n 19 python3 tools/bag_peel_reach.py pairs --workers 4       # stage 2: pair search (lift, sliders, pouch position) + collision gates
  nice -n 19 python3 tools/bag_peel_reach.py report                  # tests/results/bag_peel_reach.{json,md} + renders

Model (ASSUMED values marked in the report): pouch 120 x 300 x 6 mm, cup contact on the centre line 25 mm below the peel edge, faces +-3 mm; holder keep-out box 60 (long) x 140 (wide) x 40 (thick) at the bottom 60 mm.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import json
import math
import multiprocessing as mp
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robot_kin as rk  # noqa: E402

OUT = HERE.parent / 'tests' / 'results'
SCRATCH = Path('/home/farhan/.cache_medicine_scratch')
BASE_URDF = SCRATCH / 'medicine_v7.urdf'
NEW_URDF = SCRATCH / 'medicine_v7_bagcups.urdf'
MAPS_DIR = SCRATCH / 'bag_peel_maps'
MOD_DIR = Path('/home/farhan/orca/workspaces/igus_rebel_ros2/box-3d/cad/medical_box_tooling_v1/bag_cup_module')
XACRO = MOD_DIR / 'urdf' / 'bag_cup_module.urdf.xacro'
RES_JSON = OUT / 'bag_peel_reach.json'
RES_MD = OUT / 'bag_peel_reach.md'
RENDER_DIR = OUT / 'bag_peel_reach_renders'
D2R = math.pi / 180.0

# ------------------------------------------------------------------ scenario constants (ASSUMED unless noted)
POUCH_W, POUCH_L, POUCH_T = 0.120, 0.300, 0.006          # ASSUMED
CONTACT_BELOW_EDGE = 0.025                               # ASSUMED (cup contact 25 mm below the peel edge)
HOLDER_L, HOLDER_W, HOLDER_T = 0.060, 0.140, 0.040       # ASSUMED keep-out box, bottom 60 mm of the pouch
COMPRESS = 0.010                                         # cup_tcp_compressed 10 mm behind the uncompressed lip (module README)
APPROACH = 0.030                                         # uncompressed lip 30 mm off the film
RETRACT_MAX, RETRACT_STEP = 0.120, 0.010
TILT_MAX = 30.0 * D2R
MARGIN_J = 5.0 * D2R                                     # joint-limit margin gate
Q5_WARN = 10.0 * D2R
JUMP_MAX = 20.0 * D2R
CLR_ARM, CLR_TOOL_TOOL, CLR_POUCH_TOOL, CLR_POUCH_ARM = 0.015, 0.010, 0.005, 0.015   # m (arm / tool rules as tools/parking.py; point-sampled, ~10 mm resolution)
S = math.sqrt(0.5)
ROLLS = [k * 30.0 * D2R for k in range(12)]               # cup roll about its own axis (symmetric cup, free DOF)
SEEDS = [np.zeros(6)] + [np.array([a1, a, b, a4, c, 0.0]) for a1 in (0.0,) for a in (0.4, 0.9, 1.4) for b in (0.0, 0.8, -0.6) for a4 in (0.0,) for c in (0.0, 0.6, -0.6)]
BASE_X = 0.3461666
YL0, YR0 = 0.228209, -0.231737
Z0 = 1.3738
LATT = 0.05

# placements: (arm, name) -> link6 -> cup_tcp_compressed (xyz m, rpy rad); lip = +0.010 m along the cup axis
PLACEMENT = {
    'L1': ('left', (-0.0772, 0.0, 0.092), (0.0, -math.pi / 2, 0.0), False),
    'R1': ('right', (0.0, 0.0922, 0.110), (-math.pi / 2, -math.pi / 2, 0.0), False),
    'R1m': ('right', (0.0, -0.0922, 0.110), None, True),           # mirror about the gripper y = 0 plane
}
# orientations: name -> (n, u)  (pouch normal, long axis toward the peel edge)
ORIENT = {
    'a_normal_along_rail': (np.array([0, 1.0, 0]), np.array([0, 0, 1.0])),
    'b_normal_to_robot': (np.array([1.0, 0, 0]), np.array([0, 0, 1.0])),
    'c1_tilt45_rises_to_-y': (np.array([0, S, S]), np.array([0, -S, S])),
    'c2_tilt45_rises_to_+y': (np.array([0, S, -S]), np.array([0, S, S])),
}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def R_from_zx(z, xref):
    z = unit(z)
    x = np.asarray(xref, float) - z * float(np.dot(xref, z))
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0]) - z * z[0]
    x = unit(x)
    return np.column_stack([x, np.cross(z, x), z])


def T_of(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def placement_T(name):
    """link6 -> cup_tcp_compressed (4x4, metres)"""
    arm, xyz, rpy, mirror = PLACEMENT[name]
    if mirror:
        Rm = np.column_stack([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]])
        return T_of(Rm, xyz)
    return T_of(rk.rpy_R(*rpy), xyz)


# ------------------------------------------------------------------ scratch URDF
def make_urdf():
    wrap = SCRATCH / 'bag_cups_wrap.xacro'
    wrap.write_text(f'<?xml version="1.0"?>\n<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="wrap">\n  <xacro:include filename="{XACRO}"/>\n'
                    '  <link name="arm_left_link6"/>\n  <link name="arm_right_link6"/>\n  <xacro:left_bag_cup prefix="arm_left_" parent="arm_left_link6"/>\n'
                    '  <xacro:right_bag_cup prefix="arm_right_" parent="arm_right_link6"/>\n</robot>\n')
    env = dict(os.environ, ROS_DOMAIN_ID='184', ROS_LOCALHOST_ONLY='1')
    mac = subprocess.run(['xacro', str(wrap)], capture_output=True, text=True, env=env, check=True).stdout
    body = mac[mac.index('<link name="arm_left_bag_cup_module">'):mac.rindex('</robot>')]
    # split the cup (bag_cup_0x collision pieces = the lip, excluded from pouch / cup-vs-cup checks) from the rest of the module
    out = []
    for arm in ('left', 'right'):
        a = body.index(f'<link name="arm_{arm}_bag_cup_module">')
        b = body.index('</link>', a) + len('</link>')
        link = body[a:b]
        cols = re.findall(r'<collision>.*?</collision>', link, flags=re.S)
        cup = [c for c in cols if f'{arm}_bag_cup_0' in c]
        keep = [link.replace(c, '') for c in [''] ][0:0]
        k = link
        for c in cup:
            k = k.replace(c, '')
        keep = [k]
        out.append('\n'.join(keep))
        out.append(f'<link name="arm_{arm}_bag_cup_lip">\n' + '\n'.join(cup) + '\n</link>')
        out.append(f'<joint name="arm_{arm}_bag_cup_lip_joint" type="fixed"><parent link="arm_{arm}_link6"/><child link="arm_{arm}_bag_cup_lip"/><origin xyz="0 0 0" rpy="0 0 0"/></joint>')
        rest = body[b:]
        c = rest.index(f'</joint>') + len('</joint>')
        out.append(rest[:c])                 # module joint
        body = rest[c:]
        for _ in range(2):                   # tcp and tcp_compressed (link + joint)
            c1 = body.index('</joint>') + len('</joint>')
            out.append(body[:c1])
            body = body[c1:]
    txt = BASE_URDF.read_text()
    new = txt[:txt.rindex('</robot>')] + '\n<!-- bag cup modules (bag_peel_reach.py) -->\n' + '\n'.join(out) + '\n</robot>\n'
    NEW_URDF.write_text(new)
    r = subprocess.run(['check_urdf', str(NEW_URDF)], capture_output=True, text=True, env=env)
    return r.returncode == 0, (r.stdout + r.stderr)[-500:]


# ------------------------------------------------------------------ robot (chain ends at link6; cup TCP applied by hand)
_R = {}


def robot():
    if 'r' not in _R:
        np.random.seed(11)                                   # rk samples hull points randomly; make the run reproducible
        rk.LEFT_TCP, rk.RIGHT_TCP = 'arm_left_link6', 'arm_right_link6'
        R = rk.Robot(urdf_path=NEW_URDF)
        for l in R.link:
            R.col_points(l)
        _R['r'] = R
    return _R['r']


def fine_points(R, link, spacing=0.006, cap=2500):
    """denser point sample than rk.col_points for the (convex-hull) mesh pieces of the cup module / lip links (link frame)"""
    key = ('fine', link)
    if key in _R:
        return _R[key]
    import trimesh
    pts = []
    for c in R.link[link].collisions:
        T = rk.Tmat(rk.rpy_R(*c.origin.rpy), c.origin.xyz) if c.origin is not None else np.eye(4)
        fn = c.geometry.filename[len('file://'):]
        m = trimesh.load(fn, force='mesh')
        hull = m.convex_hull
        P = np.vstack([np.asarray(hull.vertices), hull.sample(max(60, int(hull.area / spacing ** 2)))])
        pts.append(P @ T[:3, :3].T + T[:3, 3])
    P = np.vstack(pts)
    if len(P) > cap:
        P = P[np.random.default_rng(1).choice(len(P), cap, replace=False)]
    _R[key] = P
    return P


def mirror_y(P):
    Q = P.copy()
    Q[:, 1] *= -1
    return Q


def arm_groups(R, arm, placement, T_base, q6):
    """world point groups of one arm: dict arm / tool / module / lip (module for R1m is mirrored about y = 0 in the link6 frame)"""
    qd = dict(zip(R.arm_joints[arm], q6))
    T = R.subtree(f'arm_{arm}_base_link', T_base, qd)
    al, _ = R.groups(arm)
    out = {}
    out['arm'] = np.vstack([R.col_points(l) @ T[l][:3, :3].T + T[l][:3, 3] for l in al if len(R.col_points(l))])
    tl = ['arm_left_suction_tool'] if arm == 'left' else ['arm_right_gripper_base', 'arm_right_finger_left', 'arm_right_finger_right']
    out['tool'] = np.vstack([R.col_points(l) @ T[l][:3, :3].T + T[l][:3, 3] for l in tl if len(R.col_points(l))])
    T6 = T[f'arm_{arm}_link6']
    for key, link in (('module', f'arm_{arm}_bag_cup_module'), ('lip', f'arm_{arm}_bag_cup_lip')):
        P = fine_points(R, link)
        if PLACEMENT[placement][3]:
            P = mirror_y(P)
        out[key] = P @ T6[:3, :3].T + T6[:3, 3]
    out['T6'] = T6
    return out


# ------------------------------------------------------------------ IK helpers (link6 target from cup TCP target)
class ArmIK:
    def __init__(self, R, arm, placement):
        self.R, self.arm, self.pl = R, arm, placement
        self.T_l6_tcp = placement_T(placement)
        self.T_tcp_l6 = np.linalg.inv(self.T_l6_tcp)
        self.qmin, self.qmax = R.qmin[arm], R.qmax[arm]
        self.mid = (self.qmin + self.qmax) / 2

    def solve(self, T_tcp_base, seeds):
        """all distinct IK solutions (list of q) for the cup TCP pose given in the arm base frame"""
        Tl6 = T_tcp_base @ self.T_tcp_l6
        sols = []
        for s in seeds:
            q = self.R.ik(self.arm, Tl6, s, tol_pos=5e-4, tol_rot=0.005)
            if q is not None and not any(np.max(np.abs(q - x)) < 0.05 for x in sols):
                sols.append(q)
        return sols

    def follow(self, T_tcp_base, q_prev):
        Tl6 = T_tcp_base @ self.T_tcp_l6
        return self.R.ik(self.arm, Tl6, q_prev, tol_pos=5e-4, tol_rot=0.005)

    def margin(self, q):
        return float(np.min(np.minimum(q - self.qmin, self.qmax - q)))


# ------------------------------------------------------------------ stage 1: per-arm reach map (arm-base frame)
KEYS = [('a_normal_along_rail', '+y'), ('a_normal_along_rail', '-y'), ('b_normal_to_robot', '+x'), ('b_normal_to_robot', '-x'),
        ('c1_tilt45_rises_to_-y', '+n'), ('c1_tilt45_rises_to_-y', '-n'), ('c2_tilt45_rises_to_+y', '+n'), ('c2_tilt45_rises_to_+y', '-n')]


def cup_dir(orient, tag):
    n, u = ORIENT[orient]
    if tag in ('+y', '+x', '+n'):
        return n.copy(), u.copy()        # cup axis +n: the cup sits on the -n face
    return -n, u.copy()


def roll_R(d, u, phi):
    ref2 = np.cross(d, u)
    return R_from_zx(d, math.cos(phi) * u + math.sin(phi) * ref2)


def tilt_R(d, u, Rm, theta):
    """rotation of the cup frame about a = d x u by theta: axis d -> cos d + sin u"""
    return rk.axis_R(np.cross(d, u), theta) @ Rm


def path_eval(ik, face, d, u, Rm, q_press, variant):
    """follow the retract path (cup moves along -d, 0 .. 120 mm) from the press solution; variant straight / tilt_up (axis tilts toward the peel edge) / tilt_dn.
    returns dict(reach, reach_strict, margin, q5min, jump, q_end)"""
    sgn = {'straight': 0.0, 'tilt_up': 1.0, 'tilt_dn': -1.0}[variant]
    q = q_press
    n = int(round(RETRACT_MAX / RETRACT_STEP))
    margin, q5min, jump = ik.margin(q), abs(q[4]), 0.0
    reach, reach_strict, strict = 0, 0, abs(q[4]) >= Q5_WARN
    if strict:
        reach_strict = 0
    for i in range(1, n + 1):
        s = i * RETRACT_STEP
        th = sgn * TILT_MAX * s / RETRACT_MAX
        R_i = Rm if sgn == 0 else tilt_R(d, u, Rm, th)
        qn = ik.follow(T_of(R_i, face - s * d), q)
        if qn is None:
            break
        j = float(np.max(np.abs(qn - q)))
        m = ik.margin(qn)
        if j > JUMP_MAX or m < MARGIN_J:
            break
        q, jump, margin = qn, max(jump, j), min(margin, m)
        q5min = min(q5min, abs(qn[4]))
        reach = i * 10
        if strict and abs(qn[4]) >= Q5_WARN:
            reach_strict = i * 10
        else:
            strict = False
    return dict(reach=reach, reach_strict=reach_strict if (abs(q_press[4]) >= Q5_WARN) else -1, margin=margin, q5min=q5min, jump=jump, q_end=q)


def eval_cell(ik, rel, orient, tag, max_entries=8):
    """all (roll, branch) entries for the pouch contact point `rel` (arm-base frame).  face = P - 3 mm * d."""
    d, u = cup_dir(orient, tag)
    face = np.asarray(rel, float) - 0.5 * POUCH_T * d
    ents = []
    for ri, phi in enumerate(ROLLS):
        Rm = roll_R(d, u, phi)
        for q in ik.solve(T_of(Rm, face), SEEDS):
            if ik.margin(q) < MARGIN_J:
                continue
            ents.append(dict(roll=ri, q_press=q, q5=float(q[4]), margin=ik.margin(q), Rm=Rm))
    if not ents:
        return []
    # rank by press quality, evaluate the paths of the best few
    for e in ents:
        e['score'] = min(e['margin'], 0.5) + 0.5 * min(abs(e['q5']), 0.5)
    ents.sort(key=lambda e: -e['score'])
    out = []
    for e in ents[:max_entries]:
        rec = dict(roll=e['roll'], q_press=e['q_press'].round(5).tolist(), q5=e['q5'], margin=e['margin'])
        for v in ('straight', 'tilt_up', 'tilt_dn'):
            if v != 'straight' and rec['straight']['reach'] < 40:
                rec[v] = rec['straight']
                continue
            r = path_eval(ik, face, d, u, e['Rm'], e['q_press'], v)
            r['q_end'] = r['q_end'].round(5).tolist()
            rec[v] = r
        out.append(rec)
    return out


DX = [0.15 + LATT * i for i in range(10)]                # pouch point rel. to the arm base, x forward (world x = BASE_X + dx)
DZ = [LATT * k for k in range(-9, 10)]                   # world z = Z0 + lift + dz
YL_LAT = {j: LATT * j for j in range(-11, 6)}            # left arm: dy_L = 0.05 jL
DYR0 = YL0 - YR0
YR_LAT = {j: DYR0 - LATT * j for j in range(-2, 15)}     # right arm: dy_R = (y_left0 - y_right0) - 0.05 jR


def map_path(pl, orient, tag):
    return MAPS_DIR / f'{pl}__{orient}__{tag}.pkl'


def map_task(args):
    import pickle
    pl, orient, tag, i = args
    os.nice(19)
    arm = PLACEMENT[pl][0]
    R = robot()
    ik = ArmIK(R, arm, pl)
    lat = YL_LAT if arm == 'left' else YR_LAT
    res = {}
    for j, dy in lat.items():
        for k, dz in enumerate(DZ):
            rel = np.array([DX[i], dy, dz])
            if np.linalg.norm(rel) > 0.85:
                continue
            e = eval_cell(ik, rel, orient, tag)
            if e:
                res[(i, j, k - 9)] = e
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    f = MAPS_DIR / f'part__{pl}__{orient}__{tag}__{i}.pkl'
    pickle.dump(res, open(f, 'wb'))
    return (pl, orient, tag, i, len(res))


def stage_maps(a):
    import pickle
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    pls = ['L1', 'R1', 'R1m']
    for pl in pls:
        for orient, tag in KEYS:
            if map_path(pl, orient, tag).exists():
                continue
            for i in range(len(DX)):
                jobs.append((pl, orient, tag, i))
    print(len(jobs), 'jobs', flush=True)
    robot()
    t0 = time.time()
    done = {}
    with mp.Pool(a.workers) as pool:
        for r in pool.imap_unordered(map_task, jobs):
            done.setdefault(r[:3], []).append(r[3])
            print(r, round(time.time() - t0), 's', flush=True)
            if len(done[r[:3]]) == len(DX):
                pl, orient, tag = r[:3]
                full = {}
                for i in range(len(DX)):
                    f = MAPS_DIR / f'part__{pl}__{orient}__{tag}__{i}.pkl'
                    full.update(pickle.load(open(f, 'rb')))
                    f.unlink()
                pickle.dump(full, open(map_path(pl, orient, tag), 'wb'))
                print('MAP', pl, orient, tag, len(full), 'cells', flush=True)

# ------------------------------------------------------------------ stage 2: pair search + collision gates
LIFTS = list(range(-12, 13, 2))                         # lift = 0.05 * l  (-0.6 .. 0.6 m, step 0.1)
KSL = [0, 1, 2, 3]                                      # slider offsets 0.05 * k toward the centre (left: slider = -0.05 k, right: +0.05 k)
M_RANGE = list(range(-2, 12))                           # pouch y = YL0 - 0.05 m
H_RANGE = list(range(-18, 12))                          # pouch z = Z0 + 0.05 h  (0.47 .. 1.92 m) ; collision stage uses even h
ASSIGN = ('L_on_+n_face', 'L_on_-n_face')               # which pouch face the LEFT cup sucks (+n / -n face of the orientation's normal n)
COMBOS = [(o, a, r) for o in ORIENT for a in ASSIGN for r in ('R1', 'R1m')]
VARIANTS = ('straight', 'tilt_up', 'tilt_dn')
_M = {}


def combo_tags(orient, assign):
    """map tags (cup axis d = +n -> '+', cup axis -n -> '-') of the left and the right cup"""
    base = {'a_normal_along_rail': 'y', 'b_normal_to_robot': 'x'}.get(orient)
    def tag(sign):
        return f'{sign}{base}' if base else f'{sign}n'
    # cup on the +n face has d = -n ; cup on the -n face has d = +n
    return (tag('-'), tag('+')) if assign == 'L_on_+n_face' else (tag('+'), tag('-'))


def load_map(pl, orient, tag):
    import pickle
    k = (pl, orient, tag)
    if k not in _M:
        _M[k] = pickle.load(open(map_path(pl, orient, tag), 'rb'))
    return _M[k]


def cell_grades(entries):
    """per variant: strict grade (best min(margin, q5min) among entries with the full 120 mm retract and |q5| >= 10 deg), loose grade (margin only), best reach"""
    g = {}
    for v in VARIANTS:
        bs, bl, br = -1.0, -1.0, 0
        for ei, e in enumerate(entries):
            r = e[v]
            br = max(br, r['reach'])
            if r['reach'] >= 120:
                bl = max(bl, r['margin'])
                if r['reach_strict'] >= 120:
                    bs = max(bs, min(r['margin'], r['q5min']))
        g[v] = (bs, bl, br)
    return g


def dense(pl, orient, tag):
    """dense grade arrays [variant][kind] shape (10, nj, 19); j offset"""
    mp_ = load_map(pl, orient, tag)
    arm = PLACEMENT[pl][0]
    lat = YL_LAT if arm == 'left' else YR_LAT
    j0 = min(lat)
    nj = len(lat)
    A = {v: np.full((3, len(DX), nj, 19), -1.0) for v in VARIANTS}
    for (i, j, kz), ents in mp_.items():
        g = cell_grades(ents)
        for v in VARIANTS:
            A[v][:, i, j - j0, kz + 9] = g[v]
    return A, j0


def candidates(orient, assign, rpl, variant, kind=0, i=None):
    """kinematic candidates: array rows (i, m, h, l, kL, kR, score) sorted by score (desc).  kind 0 = strict q5 grade, 1 = loose (margin only)"""
    tl, tr = combo_tags(orient, assign)
    AL, jl0 = dense('L1', orient, tl)
    AR, jr0 = dense(rpl, orient, tr)
    rows = []
    for m in M_RANGE:
        for kL in KSL:
            jL = kL - m
            if not (-11 <= jL <= 5):
                continue
            for kR in KSL:
                jR = m + kR
                if not (-2 <= jR <= 14):
                    continue
                gl = AL[variant][kind][:, jL - jl0, :]       # (i, kz)
                gr = AR[variant][kind][:, jR - jr0, :]
                sc = np.minimum(gl, gr)
                for l in LIFTS:
                    for h in H_RANGE:
                        kz = h - l
                        if not (-9 <= kz <= 9):
                            continue
                        col = sc[:, kz + 9]
                        for ii in np.nonzero(col >= 0)[0]:
                            rows.append((ii, m, h, l, kL, kR, col[ii]))
    return np.array(rows) if rows else np.zeros((0, 7))


def pouch_frame(orient):
    n, u = ORIENT[orient]
    w = unit(np.cross(u, n))
    return n, u, w


def pouch_world(orient, i, m, h):
    return np.array([BASE_X + DX[i], YL0 - LATT * m, Z0 + LATT * h])


def box_pts(c, Rb, half, spacing=0.012):
    gs = [np.linspace(-hh, hh, max(2, int(math.ceil(2 * hh / spacing)) + 1)) for hh in half]
    pts = []
    for X in gs[0]:
        for Y in gs[1]:
            for Z in gs[2]:
                if abs(abs(X) - half[0]) < 1e-9 or abs(abs(Y) - half[1]) < 1e-9 or abs(abs(Z) - half[2]) < 1e-9:
                    pts.append((X, Y, Z))
    return np.array(pts) @ Rb.T + c


def fixture_boxes(orient, P):
    n, u, w = pouch_frame(orient)
    Rb = np.column_stack([w, u, n])
    pouch = (P - (POUCH_L / 2 - CONTACT_BELOW_EDGE) * u, Rb, np.array([POUCH_W / 2, POUCH_L / 2, POUCH_T / 2]))
    holder = (P - (POUCH_L - CONTACT_BELOW_EDGE - HOLDER_L / 2) * u, Rb, np.array([HOLDER_W / 2, HOLDER_L / 2, HOLDER_T / 2]))
    return pouch, holder


_STAT = {}


def static_trees(R, lift, kL, kR):
    k = (round(lift, 4), kL, kR)
    if k not in _STAT:
        S_ = R.static_points(lift, -LATT * kL, LATT * kR)
        _STAT[k] = (cKDTree(S_['amr']), cKDTree(S_['stand']))
    return _STAT[k]


def path_qs(ik, face, d, u, Rm, q_press, variant, upto=RETRACT_MAX):
    sgn = {'straight': 0.0, 'tilt_up': 1.0, 'tilt_dn': -1.0}[variant]
    qs = [np.asarray(q_press)]
    for i in range(1, int(round(upto / RETRACT_STEP)) + 1):
        s = i * RETRACT_STEP
        R_i = Rm if sgn == 0 else tilt_R(d, u, Rm, sgn * TILT_MAX * s / RETRACT_MAX)
        qn = ik.follow(T_of(R_i, face - s * d), qs[-1])
        if qn is None:
            break
        qs.append(qn)
    return qs


def clearances(R, rpl, lift, kL, kR, qL, qR, orient, P, trees, fix):
    """min distances of the pair pose (world); keys documented in THRESH"""
    TbL, TbR = R.arm_base('left', lift, -LATT * kL), R.arm_base('right', lift, LATT * kR)
    gL = arm_groups(R, 'left', 'L1', TbL, qL)
    gR = arm_groups(R, 'right', rpl, TbR, qR)
    amr_t, stand_t = trees
    out = {}
    toolL = np.vstack([gL['tool'], gL['module']])
    toolR = np.vstack([gR['tool'], gR['module']])
    for nm, g, tool in (('L', gL, toolL), ('R', gR, toolR)):
        A = g['arm']
        P_ = np.vstack([A[len(A) // 4:], tool])[::2]
        out[f'{nm}_amr'] = float(amr_t.query(P_)[0].min())
        out[f'{nm}_stand'] = float(stand_t.query(P_)[0].min())
    othR = cKDTree(np.vstack([gR['arm'], toolR]))
    othL = cKDTree(np.vstack([gL['arm'], toolL]))
    out['arm_arm'] = float(min(othR.query(gL['arm'][::2])[0].min(), othL.query(gR['arm'][::2])[0].min()))
    out['tool_arm'] = float(min(othR.query(toolL)[0].min(), othL.query(toolR)[0].min()))
    out['tool_tool'] = float(cKDTree(toolR).query(toolL)[0].min())
    (pc, pR_, ph), (hc, hR_, hh) = fix
    for nm, g, tool in (('L', gL, toolL), ('R', gR, toolR)):
        out[f'{nm}_pouch_tool'] = float(rk.obb_dist_pts(tool, pc, pR_, ph).min())
        out[f'{nm}_pouch_arm'] = float(rk.obb_dist_pts(g['arm'][::2], pc, pR_, ph).min())
        out[f'{nm}_holder_tool'] = float(rk.obb_dist_pts(tool, hc, hR_, hh).min())
        out[f'{nm}_holder_arm'] = float(rk.obb_dist_pts(g['arm'][::2], hc, hR_, hh).min())
    return out


def thresh_fail(c):
    lim = {'L_amr': CLR_ARM, 'R_amr': CLR_ARM, 'L_stand': CLR_ARM, 'R_stand': CLR_ARM, 'arm_arm': CLR_ARM, 'tool_arm': CLR_ARM, 'tool_tool': CLR_TOOL_TOOL,
           'fix_amr': CLR_ARM, 'fix_stand': CLR_ARM}
    for nm in ('L', 'R'):
        lim.update({f'{nm}_pouch_tool': CLR_POUCH_TOOL, f'{nm}_pouch_arm': CLR_POUCH_ARM, f'{nm}_holder_tool': CLR_TOOL_TOOL, f'{nm}_holder_arm': CLR_ARM})
    return [k for k, v in lim.items() if k in c and c[k] < v]


STEP_ORDER = [0, 12, 4, 8, 2, 6, 10, 1, 3, 5, 7, 9, 11]          # press, full retract, approach (40 mm), ... (index = 10 mm steps)
SCREEN_ORDER = [0, 12, 4, 8, 2, 6, 10]                          # screening passes check every 20 mm; the best pose is re-checked at every 10 mm


def make_ctx(rpl, orient, assign, row, variant, R):
    """entries of the best pair for one candidate row -> (ik objects, face points, per-arm path q lists) ; returns None if a path cannot be rebuilt"""
    ii, m, h, l, kL, kR, sc = row
    ii, m, h, l, kL, kR = int(ii), int(m), int(h), int(l), int(kL), int(kR)
    kz = h - l
    tl, tr = combo_tags(orient, assign)
    out = {}
    for arm, pl, tag, j in (('left', 'L1', tl, kL - m), ('right', rpl, tr, m + kR)):
        ents = load_map(pl, orient, tag)[(ii, j, kz)]
        out[arm] = (pl, tag, j, ents)
    return out


def best_entry(ents, variant, strict):
    best, bq = None, -1.0
    for e in ents:
        r = e[variant]
        if r['reach'] < 120:
            continue
        if strict and r['reach_strict'] < 120:
            continue
        q = min(r['margin'], r['q5min']) if strict else r['margin']
        if q > bq:
            best, bq = e, q
    return best, bq


def eval_candidate(R, rpl, orient, assign, row, variant, strict, full_steps=True):
    """collision-check one pair candidate along press .. 120 mm retract.  returns dict(ok, fails, min per key, steps_ok_max, q paths)"""
    ii, m, h, l, kL, kR, sc = [int(x) if k < 6 else x for k, x in enumerate(row)]
    lift = LATT * l
    kz = h - l
    tl, tr = combo_tags(orient, assign)
    P = np.array([BASE_X + DX[ii], YL0 - LATT * m, Z0 + LATT * h])
    TbL, TbR = R.arm_base('left', lift, -LATT * kL), R.arm_base('right', lift, LATT * kR)
    n, u, w = pouch_frame(orient)
    fix = fixture_boxes(orient, P)
    ctx = {}
    for arm, pl, tag, j, Tb in (('left', 'L1', tl, kL - m, TbL), ('right', rpl, tr, m + kR, TbR)):
        ents = load_map(pl, orient, tag)[(ii, j, kz)]
        e, q = best_entry(ents, variant, strict)
        if e is None:
            return None
        d, u_ = cup_dir(orient, tag)
        Rbase = Tb[:3, :3]
        face_w = P - 0.5 * POUCH_T * d
        ik = ArmIK(R, arm, pl)
        rel = np.linalg.inv(Tb) @ np.append(face_w, 1.0)
        # IK is in the arm-base frame (rotation = identity, translation = Tb[:3, 3]) -> the lattice maps are translation-only
        face = rel[:3]
        Rm = roll_R(d, u_, ROLLS[e['roll']])
        qs = path_qs(ik, face, d, u_, Rm, np.array(e['q_press']), variant)
        ctx[arm] = dict(pl=pl, d=d, ik=ik, qs=qs, entry_quality=q, roll=e['roll'])
    if len(ctx['left']['qs']) < 13 or len(ctx['right']['qs']) < 13:
        return None
    trees = static_trees(R, lift, kL, kR)
    # fixture vs AMR / stand
    pc, Rb, half = fix[0]
    hc, Rh, hhalf = fix[1]
    fixP = np.vstack([box_pts(pc, Rb, half, 0.02), box_pts(hc, Rh, hhalf, 0.02)])
    fa, fs = float(trees[0].query(fixP)[0].min()), float(trees[1].query(fixP)[0].min())
    res = dict(min={}, fails={}, steps_ok=0, fix_amr=fa, fix_stand=fs)
    if fa < CLR_ARM or fs < CLR_ARM:
        res['fails']['fixture_vs_robot'] = [fa, fs]
        return res | dict(ok=False, ctx=ctx, lift=lift, P=P)
    ok_steps = {}
    order = STEP_ORDER if full_steps else SCREEN_ORDER
    for si in order:
        c = clearances(R, rpl, lift, kL, kR, ctx['left']['qs'][si], ctx['right']['qs'][si], orient, P, trees, fix)
        for k, v in c.items():
            res['min'][k] = min(res['min'].get(k, 9.9), v)
        bad = thresh_fail(c)
        ok_steps[si] = not bad
        if bad:
            res['fails'][si] = bad
            if not full_steps:
                break
    # contiguous reach from the press pose (index)
    r = 0
    for si in range(0, 13):
        if ok_steps.get(si, False):
            r = si
        else:
            break
    res['reach_mm'] = r * 10
    res['ok'] = len(ok_steps) == len(order) and all(ok_steps.values())
    res['ctx'] = ctx
    res['lift'] = lift
    res['P'] = P
    return res


# ------------------------------------------------------------------ stage 2 driver
PAIR_DIR = SCRATCH / 'bag_peel_pairs'
NC = 8                                                   # candidates tried per pouch position


def diverse(rows, n):
    """rows sorted by score desc -> up to n rows with distinct (lift, sliders)"""
    out, seen = [], set()
    for r in rows:
        k = (int(r[3]), int(r[4]), int(r[5]))
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
        if len(out) >= n:
            break
    return out


def group_positions(rows, even_only=True):
    g = {}
    for r in rows:
        if even_only and int(r[2]) % 2:
            continue
        g.setdefault((int(r[0]), int(r[1]), int(r[2])), []).append(r)
    for k in g:
        g[k] = diverse(sorted(g[k], key=lambda r: -r[6]), NC)
    return g


def pair_task(args):
    rpl, orient, assign, variant, strict, items = args
    os.nice(19)
    R = robot()
    out = []
    for key, rws in items:
        found, tried, best_partial = None, 0, None
        for row in rws:
            tried += 1
            r = eval_candidate(R, rpl, orient, assign, row, variant, strict, full_steps=False)
            if r is None:
                continue
            if r['ok']:
                found = (row, r)
                break
            if best_partial is None:
                best_partial = sorted({k for kk, v in r['fails'].items() for k in ([kk] if kk == 'fixture_vs_robot' else v)}) if r['fails'] else ['?']
        rec = dict(key=key, ok=found is not None, tried=tried, fail=best_partial)
        if found:
            row, r = found
            rec.update(row=[float(x) for x in row], min=r['min'], fix_amr=r['fix_amr'], fix_stand=r['fix_stand'],
                       rolls=[r['ctx']['left']['roll'], r['ctx']['right']['roll']], quality=float(min(r['ctx']['left']['entry_quality'], r['ctx']['right']['entry_quality'])))
        out.append(rec)
    return out


def run_positions(pool, rpl, orient, assign, variant, strict, groups, keys=None, chunk=12):
    items = [(k, groups[k]) for k in (keys if keys is not None else sorted(groups))]
    jobs = [(rpl, orient, assign, variant, strict, items[i:i + chunk]) for i in range(0, len(items), chunk)]
    res = {}
    for part in pool.imap_unordered(pair_task, jobs):
        for rec in part:
            res[rec['key']] = rec
    return res


def combo_name(o, a, r):
    return f'{o}|{a}|{r}'


def stage_pairs(a):
    import pickle
    PAIR_DIR.mkdir(parents=True, exist_ok=True)
    for pl in ('L1', 'R1', 'R1m'):
        for o, t in KEYS:
            if not map_path(pl, o, t).exists():
                raise SystemExit(f'map missing: {map_path(pl, o, t)} (run the maps stage)')
    robot()
    kin = {}
    cand = {}
    for o, asg, r in COMBOS:
        nm = combo_name(o, asg, r)
        kin[nm] = {}
        for v in VARIANTS:
            for kind, kn in ((0, 'strict'), (1, 'loose')):
                rows = candidates(o, asg, r, v, kind)
                cand[(nm, v, kn)] = rows
                pos_all = {(int(x[0]), int(x[1]), int(x[2])) for x in rows}
                pos_even = {k for k in pos_all if k[2] % 2 == 0}
                kin[nm][f'{v}_{kn}'] = dict(n_pairs=int(len(rows)), n_positions=len(pos_all), n_positions_even_h=len(pos_even))
        print(nm, {k: v['n_positions'] for k, v in kin[nm].items()}, flush=True)
    pickle.dump(kin, open(PAIR_DIR / 'kin.pkl', 'wb'))
    t0 = time.time()
    pass1 = {}
    f1 = PAIR_DIR / 'pass1.pkl'
    if f1.exists():
        pass1 = pickle.load(open(f1, 'rb'))
    with mp.Pool(a.workers) as pool:
        for o, asg, r in COMBOS:
            nm = combo_name(o, asg, r)
            if nm in pass1:
                continue
            g = group_positions(cand[(nm, 'straight', 'strict')])
            keys = sorted(g)
            stride = max(1, len(keys) // a.pass1_positions)
            sub = keys[::stride]
            res = run_positions(pool, r, o, asg, 'straight', True, g, sub)
            nok = sum(1 for v in res.values() if v['ok'])
            pass1[nm] = dict(n_even_positions=len(keys), n_tested=len(sub), n_ok=nok, rate=nok / max(1, len(sub)), stride=stride)
            print('PASS1', nm, pass1[nm], round(time.time() - t0), 's', flush=True)
            pickle.dump(pass1, open(f1, 'wb'))
    ranked = sorted(pass1, key=lambda k: -(pass1[k]['rate'] * pass1[k]['n_even_positions']))
    print('ranked', [(k, round(pass1[k]['rate'] * pass1[k]['n_even_positions'])) for k in ranked], flush=True)
    top = [k for k in ranked if pass1[k]['n_ok'] > 0][:a.full_combos]
    full = {}
    f2 = PAIR_DIR / 'pass2.pkl'
    if f2.exists():
        full = pickle.load(open(f2, 'rb'))
    with mp.Pool(a.workers) as pool:
        for nm in top:
            if nm in full:
                continue
            o, asg, r = nm.split('|')
            rec = {}
            for v, kn, strict in (('straight', 'strict', True), ('straight', 'loose', False)):
                g = group_positions(cand[(nm, v, kn)])
                res = run_positions(pool, r, o, asg, v, strict, g)
                rec[f'{v}_{kn}'] = res
                print('PASS2', nm, v, kn, 'ok', sum(1 for x in res.values() if x['ok']), '/', len(res), round(time.time() - t0), 's', flush=True)
            for v in ('tilt_up', 'tilt_dn'):
                g = group_positions(cand[(nm, v, 'strict')])
                keys = [k for k, x in rec['straight_strict'].items() if x['ok'] and k in g]
                res = run_positions(pool, r, o, asg, v, True, g, keys)
                rec[f'{v}_strict'] = res
                print('PASS2', nm, v, 'ok', sum(1 for x in res.values() if x['ok']), '/', len(keys), round(time.time() - t0), 's', flush=True)
            full[nm] = rec
            pickle.dump(full, open(f2, 'wb'))
    # extras: every other combination, straight strict, all even-h positions (region + failure reasons)
    f3 = PAIR_DIR / 'pass2_extra.pkl'
    extra = pickle.load(open(f3, 'rb')) if f3.exists() else {}
    if a.extras:
        with mp.Pool(a.workers) as pool:
            for o, asg, r in COMBOS:
                nm = combo_name(o, asg, r)
                if nm in full or nm in extra:
                    continue
                g = group_positions(cand[(nm, 'straight', 'strict')])
                res = run_positions(pool, r, o, asg, 'straight', True, g)
                extra[nm] = res
                print('EXTRA', nm, 'ok', sum(1 for x in res.values() if x['ok']), '/', len(res), round(time.time() - t0), 's', flush=True)
                pickle.dump(extra, open(f3, 'wb'))
    print('pairs stage done', flush=True)


# ------------------------------------------------------------------ detail of a pose: joint values, torques, renders
AMR_FRONT = 0.484
FORCE_PULL = 27.0                                           # N axial per cup (task)


def joint_torques(R, arm, Tb, q, F_world, p_world):
    qd = dict(zip(R.arm_joints[arm], q))
    T = R.subtree(f'arm_{arm}_base_link', Tb, qd)
    taus = []
    for jn in R.arm_joints[arm]:
        j = R.joint[jn]
        Tj = T[j.parent] @ R._origin(j)
        ax = Tj[:3, :3] @ np.asarray(j.axis, float)
        taus.append(float(np.dot(ax, np.cross(p_world - Tj[:3, 3], F_world))))
    return taus


def pose_detail(R, rpl, orient, assign, row, variant, strict):
    r = eval_candidate(R, rpl, orient, assign, [float(x) for x in row], variant, strict, full_steps=True)
    ii, m, h, l, kL, kR, sc = [int(x) for x in row[:6]] + [row[6]]
    lift = LATT * l
    P = r['P']
    TbL, TbR = R.arm_base('left', lift, -LATT * kL), R.arm_base('right', lift, LATT * kR)
    det = dict(combo=combo_name(orient, assign, rpl), variant=variant, pouch_point_world=P.round(4).tolist(),
               pouch_point_from_amr_front_lateral_height=[round(P[0] - AMR_FRONT, 4), round(P[1], 4), round(P[2], 4)],
               lift=lift, slider_left=-LATT * kL, slider_right=LATT * kR, arm_base_left=TbL[:3, 3].round(4).tolist(), arm_base_right=TbR[:3, 3].round(4).tolist(),
               ok=bool(r['ok']), reach_mm=r.get('reach_mm'), min_clearance_m={k: round(v, 4) for k, v in r['min'].items()}, fails=r['fails'], arms={})
    for arm, Tb in (('left', TbL), ('right', TbR)):
        c = r['ctx'][arm]
        ik = c['ik']
        qs = c['qs']
        qa = np.array(qs)
        marg = [min(min(q - ik.qmin), min(ik.qmax - q)) for q in qa]
        # torque at the contact (uncompressed lip = tcp_compressed + 10 mm along the cup axis), force 27 N axial (film pulls the cup back toward the pouch = +d)
        tq = {}
        for si in (0, 4, 12):
            g = arm_groups(R, arm, c['pl'], Tb, qs[si])
            Ttcp = g['T6'] @ ik.T_l6_tcp
            pw = Ttcp[:3, 3] + 0.010 * Ttcp[:3, 2]
            F = FORCE_PULL * Ttcp[:3, 2]
            tq[f'step{si * 10}mm'] = [round(x, 3) for x in joint_torques(R, arm, Tb, qs[si], F, pw)]
        det['arms'][arm] = dict(placement=c['pl'], cup_dir=c['d'].round(3).tolist(), roll_deg=ROLLS[c['roll']] / D2R,
                                q_press_deg=(qa[0] / D2R).round(1).tolist(), q_approach40_deg=(qa[4] / D2R).round(1).tolist(), q_retract120_deg=(qa[12] / D2R).round(1).tolist(),
                                min_joint_margin_deg=round(min(marg) / D2R, 2), min_abs_q5_deg=round(float(np.min(np.abs(qa[:, 4]))) / D2R, 2),
                                max_step_jump_deg=round(float(np.max(np.abs(np.diff(qa, axis=0)))) / D2R, 2), joint_travel_deg=(np.abs(qa[12] - qa[0]) / D2R).round(1).tolist(),
                                torque_Nm_J1_6=tq)
    return det, r


def hull_tris(P):
    from scipy.spatial import ConvexHull
    try:
        hl = ConvexHull(P)
    except Exception:
        return None
    return P[hl.simplices]


def scene_meshes(R, rpl, orient, r, step):
    lift, P = r['lift'], r['P']
    kL = int(round(-(r['ctx']['left']['ik'].R.joint['slider_left_joint'].limit.lower * 0))) if False else None
    return None


def render_pose(R, rpl, orient, assign, row, variant, tag, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ii, m, h, l, kL, kR, sc = [int(x) for x in row[:6]] + [row[6]]
    det, r = pose_detail(R, rpl, orient, assign, row, variant, True)
    lift = LATT * l
    TbL, TbR = R.arm_base('left', lift, -LATT * kL), R.arm_base('right', lift, LATT * kR)
    P = r['P']
    fix = fixture_boxes(orient, P)
    outdir.mkdir(parents=True, exist_ok=True)
    files = []
    for state, si in (('press', 0), ('retract120', 12)):
        polys = []
        q = {'lift_joint': lift, 'slider_left_joint': -LATT * kL, 'slider_right_joint': LATT * kR}
        T = R.subtree('world', np.eye(4), q)
        for lk in ['d200_base_link', 'stand', 'camera_riser', 'camera_boom', 'lift', 'slider_left', 'slider_right']:
            pts = R.col_points(lk) @ T[lk][:3, :3].T + T[lk][:3, 3]
            tr = hull_tris(pts)
            if tr is not None:
                polys.append((tr, '#b0b0b0' if lk != 'd200_base_link' else '#707070', 0.25))
        for arm, Tb in (('left', TbL), ('right', TbR)):
            c = r['ctx'][arm]
            qq = dict(zip(R.arm_joints[arm], c['qs'][si]))
            Tl = R.subtree(f'arm_{arm}_base_link', Tb, qq)
            for lk in R.groups(arm)[0]:
                pts = R.col_points(lk) @ Tl[lk][:3, :3].T + Tl[lk][:3, 3]
                tr = hull_tris(pts)
                if tr is not None:
                    polys.append((tr, '#4a7fc1' if arm == 'left' else '#c1604a', 0.55))
            g = arm_groups(R, arm, c['pl'], Tb, c['qs'][si])
            for key, col in (('tool', '#222222'), ('module', '#2a9d8f'), ('lip', '#f4a261')):
                tr = hull_tris(g[key])
                if tr is not None:
                    polys.append((tr, col, 0.85))
        for (cc, Rb, half), col in ((fix[0], '#e9c46a'), (fix[1], '#6d597a')):
            pts = box_pts(cc, Rb, half, 0.05)
            tr = hull_tris(pts)
            polys.append((tr, col, 0.8))
        for view, (el, az) in (('iso', (22, -60)), ('top', (90, -90)), ('side', (0, -90)), ('front', (0, 0))):
            fig = plt.figure(figsize=(9, 7))
            ax = fig.add_subplot(111, projection='3d')
            for tr, col, al in polys:
                ax.add_collection3d(Poly3DCollection(tr, facecolor=col, edgecolor='none', alpha=al))
            ctr = np.array([P[0], P[1], P[2]])
            ext = 0.62
            ax.set_xlim(ctr[0] - ext, ctr[0] + ext)
            ax.set_ylim(ctr[1] - ext, ctr[1] + ext)
            ax.set_zlim(ctr[2] - ext, ctr[2] + ext)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=el, azim=az)
            ax.set_xlabel('x fwd')
            ax.set_ylabel('y left')
            ax.set_zlabel('z')
            ax.set_title(f'{det["combo"]} {variant} {state}  lift {lift:+.2f}  sl {-LATT * kL:+.2f}  sr {LATT * kR:+.2f}\n(left arm blue, right red, pouch yellow, holder purple, cup lip orange)', fontsize=8)
            f = outdir / f'{tag}_{state}_{view}.png'
            fig.savefig(f, dpi=90)
            plt.close(fig)
            files.append(str(f.relative_to(OUT.parent)))
    return det, files


# ------------------------------------------------------------------ report
def lattice_box(ok):
    """largest solid box of True cells in a 3D boolean array (brute force with a prefix sum) -> (vol, (i0,i1,j0,j1,k0,k1))"""
    S = np.zeros((ok.shape[0] + 1, ok.shape[1] + 1, ok.shape[2] + 1), int)
    S[1:, 1:, 1:] = ok.astype(int).cumsum(0).cumsum(1).cumsum(2)
    best = (0, None)
    nx, ny, nz = ok.shape
    for i0 in range(nx):
        for i1 in range(i0, nx):
            for j0 in range(ny):
                for j1 in range(j0, ny):
                    for k0 in range(nz):
                        for k1 in range(k0, nz):
                            v = (i1 - i0 + 1) * (j1 - j0 + 1) * (k1 - k0 + 1)
                            if v <= best[0]:
                                continue
                            s = S[i1 + 1, j1 + 1, k1 + 1] - S[i0, j1 + 1, k1 + 1] - S[i1 + 1, j0, k1 + 1] - S[i1 + 1, j1 + 1, k0] + S[i0, j0, k1 + 1] + S[i0, j1 + 1, k0] + S[i1 + 1, j0, k0] - S[i0, j0, k0]
                            if s == v:
                                best = (v, (i0, i1, j0, j1, k0, k1))
    return best


def clr_min(v, skip=('pouch_tool', 'tool_tool', 'tool_arm')):
    """minimum clearance of a pass record for RANKING; left out: tool-to-film (cartridge face 16 mm behind the compressed lip) and tool-to-tool / tool-to-other-arm (the two coaxial cartridges face each other
    16 + 6 + 16 = 38 mm apart by design); the pass/fail gates still use every key"""
    return min([x for k, x in v['min'].items() if not any(sk in k for sk in skip)] or [9.9])


def region_summary(res):
    """res: key -> rec (ok flag); returns ranges, solid box etc. in world / AMR-front coordinates"""
    okk = [k for k, v in res.items() if v['ok']]
    if not okk:
        fails = {}
        for k, v in res.items():
            for f in (v.get('fail') or ['?']):
                fails[f] = fails.get(f, 0) + 1
        return dict(n_ok=0, n_tested=len(res), failure_reasons_of_non_ok_positions=fails)
    xs = sorted({k[0] for k in okk})
    ms = sorted({k[1] for k in okk})
    hs = sorted({k[2] for k in okk})
    He = [h for h in H_RANGE if h % 2 == 0]
    arr = np.zeros((len(DX), len(M_RANGE), len(He)), bool)
    for (i, m, h) in okk:
        arr[i, M_RANGE.index(m), He.index(h)] = True
    vol, bx = lattice_box(arr)
    def xw(i): return round(BASE_X + DX[i] - AMR_FRONT, 3)
    def yw(m): return round(YL0 - LATT * m, 3)
    def zw(h): return round(Z0 + LATT * h, 3)
    out = dict(n_ok=len(okk), n_tested=len(res), x_from_amr_front_m=[xw(xs[0]), xw(xs[-1])], y_lateral_m=[yw(ms[-1]), yw(ms[0])], z_height_m=[zw(hs[0]), zw(hs[-1])])
    if bx:
        i0, i1, j0, j1, k0, k1 = bx
        out['largest_solid_box'] = dict(cells=int(vol), x_from_amr_front_m=[xw(i0), xw(i1)], y_lateral_m=[yw(M_RANGE[j1]), yw(M_RANGE[j0])], z_height_m=[zw(He[k0]), zw(He[k1])])
    tested = {}
    for k in res:
        tested[k] = 1
    def marg(idx, f, sel):
        out_ = {}
        for k in tested:
            key = f(k[idx])
            a = out_.setdefault(key, [0, 0])
            a[1] += 1
            a[0] += bool(res[k]['ok'])
        return {str(k): f'{a[0]}/{a[1]}' for k, a in sorted(out_.items())}
    out['ok_fraction_by_x_from_amr_front'] = marg(0, lambda i: xw(i), None)
    out['ok_fraction_by_z_height'] = marg(2, zw, None)
    out['ok_fraction_by_y_lateral'] = marg(1, yw, None)
    lifts = {}
    for k, v in res.items():
        if v['ok']:
            lifts[int(v['row'][3])] = lifts.get(int(v['row'][3]), 0) + 1
    out['lift_usage_m'] = {round(LATT * l, 2): n for l, n in sorted(lifts.items())}
    sl = {}
    for k, v in res.items():
        if v['ok']:
            key = (int(v['row'][4]), int(v['row'][5]))
            sl[key] = sl.get(key, 0) + 1
    out['slider_usage_(kL,kR)->count'] = {f'{a},{b}': n for (a, b), n in sorted(sl.items())}
    fails = {}
    for k, v in res.items():
        if not v['ok']:
            for f in (v.get('fail') or ['?']):
                fails[f] = fails.get(f, 0) + 1
    out['failure_reasons_of_non_ok_positions'] = fails
    return out


def map_stats():
    import pickle
    out = {}
    for pl in ('L1', 'R1', 'R1m'):
        for o, t in KEYS:
            mp_ = pickle.load(open(map_path(pl, o, t), 'rb'))
            n_cells = len(mp_)
            full = strict = tu = td = 0
            for ents in mp_.values():
                g = cell_grades(ents)
                full += g['straight'][1] >= 0
                strict += g['straight'][0] >= 0
                tu += g['tilt_up'][0] >= 0
                td += g['tilt_dn'][0] >= 0
            tot = len(DX) * len(YL_LAT) * len(DZ)
            out[f'{pl}|{o}|{t}'] = dict(cells_total=tot, cells_press_ik_ok=n_cells, cells_full_retract=full, cells_full_retract_q5_ge_10=strict, cells_tilt_up_strict=tu, cells_tilt_dn_strict=td)
    return out


def stage_report(a):
    import pickle
    kin = pickle.load(open(PAIR_DIR / 'kin.pkl', 'rb'))
    pass1 = pickle.load(open(PAIR_DIR / 'pass1.pkl', 'rb'))
    full = pickle.load(open(PAIR_DIR / 'pass2.pkl', 'rb')) if (PAIR_DIR / 'pass2.pkl').exists() else {}
    R = robot()
    res = dict(assumptions=dict(pouch_w_l_t_m=[POUCH_W, POUCH_L, POUCH_T], contact_below_peel_edge_m=CONTACT_BELOW_EDGE, holder_keepout_l_w_t_m=[HOLDER_L, HOLDER_W, HOLDER_T],
                                gates=dict(joint_margin_deg=MARGIN_J / D2R, q5_warn_deg=Q5_WARN / D2R, ik_jump_deg=JUMP_MAX / D2R, clr_arm_m=CLR_ARM, clr_tool_tool_m=CLR_TOOL_TOOL,
                                           clr_pouch_tool_m=CLR_POUCH_TOOL, clr_pouch_arm_m=CLR_POUCH_ARM), lattice_m=LATT, rolls_deg=[r / D2R for r in ROLLS]),
               kinematic_maps=map_stats(), kin_positions=kin, pass1=pass1, combos={})
    def comfy(v):
        return {k: dict(x, ok=bool(x['ok'] and x['quality'] >= 0.35 and clr_min(x) >= 0.030)) for k, x in v.items()}
    for nm, rec in full.items():
        res['combos'][nm] = {k: region_summary(v) for k, v in rec.items()}
        res['combos'][nm]['straight_strict_COMFORT(margin&q5>=20deg,clearance>=30mm)'] = region_summary(comfy(rec['straight_strict']))
    f3 = PAIR_DIR / 'pass2_extra.pkl'
    if f3.exists():
        ex = pickle.load(open(f3, 'rb'))
        res['extra_combos_straight_strict'] = {nm: region_summary(v) for nm, v in ex.items()}
    # best combo = most collision-free straight strict positions
    best_nm = max(full, key=lambda k: sum(1 for v in full[k]['straight_strict'].values() if v['ok'])) if full else None
    res['best_combo'] = best_nm
    if best_nm:
        o, asg, rpl = best_nm.split('|')
        ok = [v for v in full[best_nm]['straight_strict'].values() if v['ok']]
        cen = np.mean([[v['row'][0], v['row'][1], v['row'][2] / 2.0] for v in ok], axis=0)
        def score(v):
            lift_c = abs(LATT * v['row'][3]) + LATT * (v['row'][4] + v['row'][5])      # stand travel away from home (m)
            dc = float(np.linalg.norm(np.array([v['row'][0], v['row'][1], v['row'][2] / 2.0]) - cen))
            return (-min(1.0, v['quality'] / 0.35, clr_min(v) / 0.03), round(lift_c, 3), dc)
        pick = min(ok, key=score)
        row = pick['row']
        res['best_pose_row'] = row
        res['best_pose_pass_record'] = {k: v for k, v in pick.items() if k != 'row'}
        res['best_pose_score_rule'] = 'max of min(1, quality/0.35 rad, arm clearance/30 mm) (= the comfort class), then least stand travel from home (|lift| + slider offsets), then closest to the region centroid'
        res['best_pose'] = {}
        files = []
        for variant in VARIANTS:
            try:
                det, r = pose_detail(R, rpl, o, asg, row, variant, True)
                res['best_pose'][variant] = det
            except Exception as e:
                res['best_pose'][variant] = dict(error=repr(e))
        det, fl = render_pose(R, rpl, o, asg, row, 'straight', 'best', RENDER_DIR)
        res['renders'] = fl
        # per-variant region (pass 2)
        res['pass2_ok_counts'] = {k: (sum(1 for x in v.values() if x['ok']), len(v)) for k, v in full[best_nm].items()}
    RES_JSON.write_text(json.dumps(res, indent=1, default=float))
    write_md(res)
    print('wrote', RES_JSON, RES_MD)


def write_md(res):
    L = []
    A = res['assumptions']
    L.append('# Peel-pouch opening with the two bag cups: kinematic feasibility (no robot, no Isaac)')
    L.append('')
    L.append('Script `tools/bag_peel_reach.py` (stages `urdf`, `maps`, `pairs`, `report`); scratch URDF `/home/farhan/.cache_medicine_scratch/medicine_v7_bagcups.urdf` (v7 left tool + right gripper + both cup modules; cup bellows = separate `*_bag_cup_lip` link).')
    L.append('')
    if res.get('best_combo'):
        bp = res['best_pose']['straight']
        L.append('## Key results')
        L.append(f"* Best combination: `{res['best_combo']}` (orientation a = pouch plane vertical, normal along the rail (y); LEFT cup on the +y face / RIGHT cup on the -y face = each arm sucks the face on its own side; right placement R1m).")
        L.append('* Collision-checked counts (strict gates, straight retract; positions = pouch contact points on the lattice, even h):')
        for nm, v in res['combos'].items():
            st = v['straight_strict']
            cf = v['straight_strict_COMFORT(margin&q5>=20deg,clearance>=30mm)']
            L.append(f"  * {nm}: {st['n_ok']}/{st['n_tested']} ok, comfort class {cf['n_ok']}; tilt_up {v['tilt_up_strict']['n_ok']}/{v['tilt_up_strict']['n_tested']}, tilt_dn {v['tilt_dn_strict']['n_ok']}/{v['tilt_dn_strict']['n_tested']} (tilt tested only where the straight retract passed)")
        for nm, v in res.get('extra_combos_straight_strict', {}).items():
            L.append(f"  * {nm}: {v['n_ok']}/{v['n_tested']} ok (straight strict)")
        L.append(f"* Best pose (straight retract): pouch contact point world {bp['pouch_point_world']} = {bp['pouch_point_from_amr_front_lateral_height'][0]:.3f} m in front of the AMR front face, y {bp['pouch_point_from_amr_front_lateral_height'][1]:+.3f}, z {bp['pouch_point_from_amr_front_lateral_height'][2]:.3f} m; lift {bp['lift']:+.2f}, sliders {bp['slider_left']:+.2f} / {bp['slider_right']:+.2f} (home).")
        for arm in ('left', 'right'):
            a = bp['arms'][arm]
            L.append(f"  * {arm} {a['placement']}: roll {a['roll_deg']:.0f} deg, press q = {a['q_press_deg']} deg, full retract q = {a['q_retract120_deg']} deg, min joint-limit margin {a['min_joint_margin_deg']} deg, min |q5| {a['min_abs_q5_deg']} deg, max IK step jump {a['max_step_jump_deg']} deg; joint torques at 27 N axial [J1..J6, N m] press {a['torque_Nm_J1_6']['step0mm']}, 120 mm {a['torque_Nm_J1_6']['step120mm']}")
        L.append('')
    L.append('## Model (ASSUMED values marked)')
    L.append(f"* Pouch (ASSUMED): {A['pouch_w_l_t_m'][0]*1e3:.0f} x {A['pouch_w_l_t_m'][1]*1e3:.0f} x {A['pouch_w_l_t_m'][2]*1e3:.0f} mm, peel end on top, cup contact on the centre line {A['contact_below_peel_edge_m']*1e3:.0f} mm below the peel edge, faces +-3 mm; pulled apart = each cup moves along its own face normal 0..120 mm (10 mm steps).")
    L.append(f"* Holder keep-out (ASSUMED) {A['holder_keepout_l_w_t_m'][0]*1e3:.0f} x {A['holder_keepout_l_w_t_m'][1]*1e3:.0f} x {A['holder_keepout_l_w_t_m'][2]*1e3:.0f} mm at the bottom 60 mm; the pouch itself stays static (a keep-out box).")
    L.append('* Cup TCP: `cup_tcp_compressed` (10 mm behind the uncompressed lip, README) is placed on the film face at press; the retract keeps that compression (conservative: tool 10 mm closer to the pouch than the real stretched cup). Approach = uncompressed lip 30 mm off the film = 40 mm of retract.')
    L.append('* Cup roll about its own axis is a free DOF (12 values, 30 deg) for each arm; IK = KDL NR_JL, 28 seeds per pose.')
    g = A['gates']
    L.append(f"* Gates: joint-limit margin >= {g['joint_margin_deg']:.0f} deg, IK jump per 10 mm step <= {g['ik_jump_deg']:.0f} deg, |q5| >= {g['q5_warn_deg']:.0f} deg (strict class; looser class reported separately), clearances (point-sampled, ~10 mm resolution; rules of tools/parking.py): arm/stand/AMR/other arm {g['clr_arm_m']*1e3:.0f} mm, tool-tool {g['clr_tool_tool_m']*1e3:.0f} mm, tool vs pouch {g['clr_pouch_tool_m']*1e3:.0f} mm, arm vs pouch/holder {g['clr_pouch_arm_m']*1e3:.0f} mm; the cup bellows link (lip) is excluded from every check (it touches the film by design).")
    L.append('* Lattice: pouch contact point world x = 0.346 + 0.15..0.60 (step 0.05), y = 0.228 - 0.05 m, z = 1.374 + 0.05 h; lift -0.6..0.6 step 0.1; sliders: both arms moved 0 / 0.05 / 0.10 / 0.15 m toward the centre (arm spacing 0.46 -> 0.16 m). Region in AMR-front coordinates: x = metres in front of the AMR front face (x_world - 0.484), y = lateral (left +), z = height above the floor.')
    L.append('')
    L.append('## Per-arm reach maps (arm-base frame, all 12 rolls, any IK branch)')
    L.append('| map (placement / orientation / cup axis tag) | cells | press IK ok | full 120 mm retract | + all-path joint-5 >= 10 deg | tilt_up strict | tilt_dn strict |')
    L.append('|---|---|---|---|---|---|---|')
    for k, v in res['kinematic_maps'].items():
        L.append(f"| {k} | {v['cells_total']} | {v['cells_press_ik_ok']} | {v['cells_full_retract']} | {v['cells_full_retract_q5_ge_10']} | {v['cells_tilt_up_strict']} | {v['cells_tilt_dn_strict']} |")
    L.append('')
    L.append('## Pair search: kinematic positions per combination (pouch contact points where some lift / slider setting gives both arms a full retract), and collision-checked sample (pass 1)')
    L.append('Combination = orientation | which pouch face the LEFT cup sucks (+n / -n face of the orientation normal n) | right placement.')
    L.append('')
    L.append('| combo | kin. positions strict (straight / tilt_up / tilt_dn) | loose (straight) | pass 1: ok / tested (even-h positions) |')
    L.append('|---|---|---|---|')
    for nm, v in res['kin_positions'].items():
        p1 = res['pass1'].get(nm)
        L.append(f"| {nm} | {v['straight_strict']['n_positions']} / {v['tilt_up_strict']['n_positions']} / {v['tilt_dn_strict']['n_positions']} | {v['straight_loose']['n_positions']} | {('%d / %d' % (p1['n_ok'], p1['n_tested'])) if p1 else '-'} |")
    L.append('')
    if res.get('extra_combos_straight_strict'):
        L.append('## Other combinations (straight retract, strict gates, all even-h positions)')
        for nm, v in res['extra_combos_straight_strict'].items():
            L.append(f'* **{nm}**: ' + json.dumps({k: x for k, x in v.items() if k in ('n_ok', 'n_tested', 'x_from_amr_front_m', 'y_lateral_m', 'z_height_m', 'largest_solid_box', 'failure_reasons_of_non_ok_positions')}))
        L.append('')
    if res.get('best_combo'):
        L.append('## Full collision-checked regions (pass 2)')
        for nm, v in res['combos'].items():
            L.append(f'### {nm}')
            for k, s in v.items():
                L.append(f'* **{k}**: {json.dumps(s)}')
        L.append('')
        L.append(f"## Best combination: `{res['best_combo']}`")
        for var, det in res.get('best_pose', {}).items():
            L.append(f'### Best pose, variant {var}')
            L.append('```')
            L.append(json.dumps(det, indent=1, default=float))
            L.append('```')
        L.append('')
        L.append('Renders: ' + ', '.join(f'`{f}`' for f in res.get('renders', [])))
    RES_MD.write_text('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['urdf', 'maps', 'pairs', 'report'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--pass1-positions', dest='pass1_positions', type=int, default=250)
    ap.add_argument('--full-combos', dest='full_combos', type=int, default=3)
    ap.add_argument('--extras', action='store_true')
    a = ap.parse_args()
    os.nice(19)
    a.workers = min(a.workers, 4)
    if a.stage == 'urdf':
        print(make_urdf())
    elif a.stage == 'maps':
        stage_maps(a)
    elif a.stage == 'pairs':
        stage_pairs(a)
    elif a.stage == 'report':
        stage_report(a)


if __name__ == '__main__':
    main()
