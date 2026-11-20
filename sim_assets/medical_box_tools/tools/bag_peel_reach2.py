#!/usr/bin/env python3
"""Peel-pouch re-run with the FINAL bag-cup module CAD (RIGHT = R1m real CAD on the -y side, left module with the cartridge / 10 mm pad / captive-screw changes) + WRIST TORQUE (J4..J6) analysis.
Library: tools/bag_peel_reach.py (unmodified; its module globals are re-pointed to NEW scratch / result files, the old files are never written).
The per-arm kinematic maps of the first run are REUSED read-only (the cup TCPs of L1 and R1m did not change; the maps contain IK + joint gates only, no collision geometry).

  source /opt/ros/humble/setup.bash
  nice -n 19 python3 tools/bag_peel_reach2.py urdf                    # scratch URDF medicine_v7_bagcups_r1m.urdf (v7 + both final modules) + check_urdf + TCP check
  nice -n 19 python3 tools/bag_peel_reach2.py pairs --workers 4       # pair search + collision gates (best combination full region, c1 combination straight strict)
  nice -n 19 python3 tools/bag_peel_reach2.py torque --workers 4      # static wrist torque (pull + tool/module gravity), F_max per arm, low-torque ranking + collision re-check
  nice -n 19 python3 tools/bag_peel_reach2.py report                  # tests/results/bag_peel_reach_r1m.{json,md}
Wrist torque model: external force on the cup = F along the cup axis d (film pulls the cup toward the pouch) at the UNCOMPRESSED lip; gravity of tool + module (mass / CoG of the CAD, README) at its CoG;
tau_j = a_j . ((p - o_j) x F_ext) for J4..J6 (static, no inertia, no wrist link masses unless --links: URDF inertials of the distal arm links are added in a second column).
F_max = largest pull with |tau_j| <= limit for J4, J5, J6 on every step of the 0..120 mm retract (igus size-80 strain-wave gearbox: rated 2.0 N m, max 2.5 N m, ASSUMED from the product pages).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import inspect
import json
import math
import multiprocessing as mp
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bag_peel_reach as bp  # noqa: E402
import robot_kin as rk  # noqa: E402

SCRATCH = bp.SCRATCH
NEW_URDF = SCRATCH / 'medicine_v7_bagcups_r1m.urdf'
PAIR_DIR = SCRATCH / 'bag_peel_pairs_r1m'
OUT = bp.OUT
RES_JSON = OUT / 'bag_peel_reach_r1m.json'
RES_MD = OUT / 'bag_peel_reach_r1m.md'
RENDER_DIR = OUT / 'bag_peel_reach_r1m_renders'
TORQUE_PKL = PAIR_DIR / 'torque.pkl'
MOD_DIR = bp.MOD_DIR
TOOL_DIR = MOD_DIR.parent
L_RATED, L_MAX = 2.0, 2.5               # N m, wrist (J4..J6) gearbox, ASSUMED (igus size 80)
F_CAP = 300.0
G = 9.81

# ---- re-point the library (no old file is overwritten)
bp.NEW_URDF, bp.PAIR_DIR, bp.RES_JSON, bp.RES_MD, bp.RENDER_DIR = NEW_URDF, PAIR_DIR, RES_JSON, RES_MD, RENDER_DIR
bp.COMBOS = [('a_normal_along_rail', 'L_on_+n_face', 'R1m'), ('c1_tilt45_rises_to_-y', 'L_on_+n_face', 'R1m')]


def _placement_from_cad():
    """link6 -> cup_tcp_compressed of the final modules, read from the CAD export data/mass.json (T_tcp_compressed), as (xyz m, rpy rad) in the URDF convention"""
    mj = json.load(open(MOD_DIR / 'data' / 'mass.json'))
    out = {}
    for arm, nm in (('left', 'L1'), ('right', 'R1m')):
        T = np.array(mj[arm]['T_tcp_compressed'])
        R = T[:3, :3]
        sy = math.hypot(R[0, 0], R[1, 0])
        if sy > 1e-9:
            r, p, y = math.atan2(R[2, 1], R[2, 2]), math.atan2(-R[2, 0], sy), math.atan2(R[1, 0], R[0, 0])
        else:
            r, p, y = math.atan2(-R[1, 2], R[1, 1]), math.atan2(-R[2, 0], sy), 0.0
        assert np.allclose(rk.rpy_R(r, p, y), R, atol=1e-6), (arm, 'rpy conversion')
        out[nm] = (arm, tuple((T[:3, 3] / 1000.0).tolist()), (r, p, y), False)
        assert mj[arm]['candidate'] == nm, (mj[arm]['candidate'], nm)
    return out


def apply_placements():
    bp.PLACEMENT.update(_placement_from_cad())


# ---- scratch URDF: the library function with another wrap file name and ROS domain
_src = inspect.getsource(bp.make_urdf).replace("'bag_cups_wrap.xacro'", "'bag_cups_r1m_wrap.xacro'").replace("ROS_DOMAIN_ID='184'", "ROS_DOMAIN_ID='185'").replace('def make_urdf', 'def make_urdf_r1m')
exec(_src, bp.__dict__)
make_urdf = bp.make_urdf_r1m


# ---- mass models (link6 frame, mm / kg): tool + module (net of the replaced stock hardware)
def mass_models():
    mj = json.load(open(MOD_DIR / 'data' / 'mass.json'))
    v7 = json.load(open(TOOL_DIR / 'suction_tool_v7' / 'data' / 'mass.json'))
    gr = json.load(open(TOOL_DIR / 'gripper_tool' / 'data' / 'mass.json'))['total_closed']
    out = {}
    m_t, c_t = v7['mass_kg'], np.array(v7['com_mm'])
    m_m, c_m = mj['left']['mass_kg'], np.array(mj['left']['com_mm'])
    out['left'] = dict(mass=m_t + m_m, com=(m_t * c_t + m_m * c_m) / (m_t + m_m), tool=m_t, module=m_m)
    m_t, c_t = gr['mass_kg'], np.array(gr['com_link6_mm'])
    m_m, c_m = mj['right']['mass_kg'], np.array(mj['right']['com_mm'])
    rep = 0.0224 + 0.0036                                        # stock M5x55 bolts + nuts replaced (R1m); the nuts are in the module again, the net is tool + module - replaced
    com = (m_t * c_t + m_m * c_m) / (m_t + m_m)
    out['right'] = dict(mass=m_t + m_m - rep, com=com, tool=m_t, module=m_m, replaced=rep)
    return out


_MM = {}


def MM():
    if 'm' not in _MM:
        _MM['m'] = mass_models()
    return _MM['m']


# ---- wrist loads of one configuration (arm-base frame, rotation = identity as in bag_peel_reach)
def wrist_units(R, arm, q, d, with_links=False):
    """per J4..J6: (u = N m of pull torque per N of pull, g = gravity torque of tool + module [+ distal links]) and the distances of the pull line to the J4 / J5 axes"""
    qd = dict(zip(R.arm_joints[arm], q))
    T = R.subtree(f'arm_{arm}_base_link', np.eye(4), qd)
    T6 = T[f'arm_{arm}_link6']
    pl = bp.PLACEMENT['L1' if arm == 'left' else 'R1m']
    Tl6_tcp = bp.placement_T('L1' if arm == 'left' else 'R1m')
    Ttcp = T6 @ Tl6_tcp
    lip = Ttcp[:3, 3] + bp.COMPRESS * Ttcp[:3, 2]
    dv = Ttcp[:3, 2]
    mm = MM()[arm]
    com = (T6 @ np.append(mm['com'] / 1000.0, 1.0))[:3]
    Fg = np.array([0.0, 0.0, -mm['mass'] * G])
    res = {}
    for k in (3, 4, 5):
        j = R.joint[R.arm_joints[arm][k]]
        Tj = T[j.parent] @ R._origin(j)
        a = Tj[:3, :3] @ np.asarray(j.axis, float)
        o = Tj[:3, 3]
        u = float(np.dot(a, np.cross(lip - o, dv)))
        g = float(np.dot(a, np.cross(com - o, Fg)))
        g_links = 0.0
        if with_links:
            stack = [j.child]
            while stack:
                ln = stack.pop()
                if ln in T and ln in R.groups(arm)[0] and ln != f'arm_{arm}_link6' or ln == f'arm_{arm}_link6':
                    L = R.link[ln]
                    if getattr(L, 'inertial', None) is not None and L.inertial.mass:
                        oc = L.inertial.origin.xyz if L.inertial.origin is not None else (0, 0, 0)
                        pc = (T[ln] @ np.append(np.asarray(oc, float), 1.0))[:3]
                        g_links += float(np.dot(a, np.cross(pc - o, np.array([0.0, 0.0, -L.inertial.mass * G]))))
                for jj in R.children.get(ln, []):
                    stack.append(jj.child)
        # distance of the pull line (through lip, direction dv) to the joint axis line
        n = np.cross(a, dv)
        dist = float(abs(np.dot(o - lip, n)) / np.linalg.norm(n)) if np.linalg.norm(n) > 1e-9 else float(np.linalg.norm(np.cross(o - lip, a)))
        res[k + 1] = dict(u=u, g=g, g_links=g_links, line_to_axis_m=dist)
    return res


def fmax(units, limit, use_links=False):
    """largest F >= 0 with |g + F u| <= limit for every joint; -1 if gravity alone exceeds the limit"""
    hi, binding = F_CAP, None
    for jn, v in units.items():
        g = v['g'] + (v['g_links'] if use_links else 0.0)
        u = v['u']
        if abs(g) > limit:
            return -1.0, jn
        if abs(u) < 1e-9:
            continue
        h = (limit - g) / u if u > 0 else (-limit - g) / u
        if h < hi:
            hi, binding = h, jn
    return hi, binding


def entry_fmax_est(R, arm, d, e, variant='straight'):
    """quick estimate for a map entry (press q and the stored end q of the straight retract)"""
    best = F_CAP
    for q in (e['q_press'], e[variant]['q_end']):
        u = wrist_units(R, arm, np.asarray(q), d)
        best = min(best, fmax(u, L_RATED)[0])
    return best


# ---- torque-ranked entry selection (monkeypatch hooks of the library)
class _EL(list):
    pass


class _MapW:
    def __init__(self, mp_, arm):
        self.m, self.arm = mp_, arm

    def items(self):
        return self.m.items()

    def __getitem__(self, k):
        e = _EL(self.m[k])
        e.arm = self.arm
        e.key = k
        return e


_orig_load_map = bp.load_map
_orig_best_entry = bp.best_entry
RANK = {'mode': 'quality'}


def _load_map(pl, orient, tag):
    return _MapW(_orig_load_map(pl, orient, tag), 'left' if pl.startswith('L') else 'right')


def _best_entry(ents, variant, strict):
    if RANK['mode'] != 'torque' or not hasattr(ents, 'arm'):
        return _orig_best_entry(ents, variant, strict)
    R = bp.robot()
    best, bs = None, -2.0
    orient_tag = RANK.get('ctx')
    for e in ents:
        r = e[variant]
        if r['reach'] < 120 or (strict and r['reach_strict'] < 120):
            continue
        d = RANK['dir'][ents.arm]
        f = entry_fmax_est(R, ents.arm, d, e, variant)
        if f > bs:
            best, bs = e, f
    return best, bs


def install_rank_hooks():
    bp.load_map = _load_map
    bp.best_entry = _best_entry


def set_rank(mode, orient=None, assign=None):
    RANK['mode'] = mode
    if mode == 'torque':
        tl, tr = bp.combo_tags(orient, assign)
        RANK['dir'] = {'left': bp.cup_dir(orient, tl)[0], 'right': bp.cup_dir(orient, tr)[0]}


# ---- per-position torque evaluation
def arm_paths(R, rpl, orient, assign, row, variant, strict):
    """(first half of bag_peel_reach.eval_candidate) entry choice + retract path q lists per arm, no clearance checks"""
    ii, m, h, l, kL, kR = [int(x) for x in row[:6]]
    lift = bp.LATT * l
    kz = h - l
    tl, tr = bp.combo_tags(orient, assign)
    P = np.array([bp.BASE_X + bp.DX[ii], bp.YL0 - bp.LATT * m, bp.Z0 + bp.LATT * h])
    TbL, TbR = R.arm_base('left', lift, -bp.LATT * kL), R.arm_base('right', lift, bp.LATT * kR)
    out = {}
    for arm, pl, tag, j, Tb in (('left', 'L1', tl, kL - m, TbL), ('right', rpl, tr, m + kR, TbR)):
        ents = bp.load_map(pl, orient, tag)[(ii, j, kz)]
        e, q = bp.best_entry(ents, variant, strict)
        if e is None:
            return None
        d, u_ = bp.cup_dir(orient, tag)
        face_w = P - 0.5 * bp.POUCH_T * d
        rel = np.linalg.inv(Tb) @ np.append(face_w, 1.0)
        ik = bp.ArmIK(R, arm, pl)
        Rm = bp.roll_R(d, u_, bp.ROLLS[e['roll']])
        qs = bp.path_qs(ik, rel[:3], d, u_, Rm, np.array(e['q_press']), variant)
        out[arm] = dict(qs=qs, d=d, roll=e['roll'])
    return out


def position_torques(R, rpl, orient, assign, row, variant='straight', with_links=False):
    ap = arm_paths(R, rpl, orient, assign, row, variant, True)
    if ap is None or len(ap['left']['qs']) < 13 or len(ap['right']['qs']) < 13:
        return None
    rec = {}
    for arm in ('left', 'right'):
        c = ap[arm]
        per = []
        for q in c['qs']:
            u = wrist_units(R, arm, q, c['d'], with_links)
            per.append(u)
        fr = [fmax(u, L_RATED)[0] for u in per]
        fx = [fmax(u, L_MAX)[0] for u in per]
        frl = [fmax(u, L_RATED, True)[0] for u in per] if with_links else None
        i = int(np.argmin(fr))
        bj = fmax(per[i], L_RATED)[1]
        wu = max(abs(per[0][k]['u']) for k in (4, 5, 6))
        rec[arm] = dict(F_rated_N=min(fr), F_rated_press_N=fr[0], F_max_N=min(fx), binding_joint=bj, binding_step_mm=i * 10, unit_Nm_per_N_press=wu,
                        unit_Nm_per_N_worst=max(max(abs(p[k]['u']) for k in (4, 5, 6)) for p in per),
                        tau_at_27N_press=[round(per[0][k]['g'] + bp.FORCE_PULL * per[0][k]['u'], 3) for k in (4, 5, 6)],
                        gravity_Nm=[round(per[0][k]['g'], 3) for k in (4, 5, 6)], line_to_J4_J5_axis_m=[round(per[0][4]['line_to_axis_m'], 3), round(per[0][5]['line_to_axis_m'], 3)],
                        F_rated_with_links_N=min(frl) if frl else None, roll=c['roll'])
    return rec


_RCTX = {}


def _tw_init(rank_mode, orient, assign):
    os.nice(19)
    install_rank_hooks()
    set_rank(rank_mode, orient, assign)


def _tw_job(args):
    rpl, orient, assign, items = args
    R = bp.robot()
    out = []
    for key, row in items:
        try:
            out.append((key, position_torques(R, rpl, orient, assign, row, 'straight', True)))
        except Exception as ex:   # pragma: no cover
            out.append((key, dict(error=repr(ex))))
    return out


def region_torques(pool, rpl, orient, assign, recs, chunk=20):
    items = [(k, v['row']) for k, v in recs.items() if v['ok']]
    jobs = [(rpl, orient, assign, items[i:i + chunk]) for i in range(0, len(items), chunk)]
    res = {}
    for part in pool.imap_unordered(_tw_job, jobs):
        for k, r in part:
            res[k] = r
    return res


# ---- stages
def stage_urdf(a):
    apply_placements()
    ok, msg = make_urdf()
    print('check_urdf ok', ok, msg)
    R = bp.robot()
    for arm in ('left', 'right'):
        T6 = R.T_world(f'arm_{arm}_link6', {})
        for nm in ('bag_cup_tcp', 'bag_cup_tcp_compressed'):
            if f'arm_{arm}_{nm}' in R.link:
                Tr = np.linalg.inv(T6) @ R.T_world(f'arm_{arm}_{nm}', {})
                print(arm, nm, (Tr[:3, 3] * 1000).round(3).tolist())
    for pl in ('L1', 'R1m'):
        print(pl, 'placement_T xyz mm', (bp.placement_T(pl)[:3, 3] * 1000).round(3).tolist())
    json.dump(dict(check_urdf_ok=bool(ok), tail=msg, urdf=str(NEW_URDF)), open(PAIR_DIR.parent / 'bag_peel_r1m_urdf_check.json', 'w'))


def stage_pairs(a):
    apply_placements()
    if not NEW_URDF.exists():
        raise SystemExit('run the urdf stage first')
    PAIR_DIR.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(workers=a.workers, pass1_positions=250, full_combos=1, extras=True)
    bp.stage_pairs(ns)


def stage_torque(a):
    apply_placements()
    install_rank_hooks()
    R = bp.robot()
    full = pickle.load(open(PAIR_DIR / 'pass2.pkl', 'rb'))
    nm = next(iter(full))
    o, asg, rpl = nm.split('|')
    recs = full[nm]['straight_strict']
    out = pickle.load(open(TORQUE_PKL, 'rb')) if TORQUE_PKL.exists() else {}
    out['combo'] = nm
    t0 = time.time()
    if 'quality' not in out:
        set_rank('quality')
        with mp.Pool(a.workers, initializer=_tw_init, initargs=('quality', o, asg)) as pool:
            out['quality'] = region_torques(pool, rpl, o, asg, recs)
        print('torque (quality-ranked entries):', len(out['quality']), round(time.time() - t0), 's', flush=True)
        pickle.dump(out, open(TORQUE_PKL, 'wb'))
    # low-torque search: re-run the collision pass with the torque-ranked entry choice on every position (straight, strict)
    if 'torque_recs' not in out:
        set_rank('torque', o, asg)
        g = bp.group_positions(bp.candidates(o, asg, rpl, 'straight', 0))
        with mp.Pool(a.workers, initializer=_tw_init, initargs=('torque', o, asg)) as pool:
            tr = bp.run_positions(pool, rpl, o, asg, 'straight', True, g)
            print('collision pass with torque-ranked entries: ok', sum(1 for v in tr.values() if v['ok']), '/', len(tr), round(time.time() - t0), 's', flush=True)
            out['torque_recs'] = tr
            out['torque'] = region_torques(pool, rpl, o, asg, tr)
        pickle.dump(out, open(TORQUE_PKL, 'wb'))
        print('torque (torque-ranked entries):', len(out['torque']), round(time.time() - t0), 's', flush=True)
    print('torque stage done')


def pct(a, q):
    a = np.asarray(a, float)
    return float(np.percentile(a, q)) if len(a) else float('nan')


def fm_stats(tq):
    rows = [v for v in tq.values() if v and 'left' in v]
    out = {}
    for arm in ('left', 'right'):
        fr = [v[arm]['F_rated_N'] for v in rows]
        fx = [v[arm]['F_max_N'] for v in rows]
        out[arm] = dict(n=len(rows), rated_F_N=dict(min=min(fr), p10=pct(fr, 10), median=pct(fr, 50), p90=pct(fr, 90), max=max(fr)),
                        max_F_N=dict(min=min(fx), p10=pct(fx, 10), median=pct(fx, 50), p90=pct(fx, 90), max=max(fx)),
                        frac_rated_ge_27N=float(np.mean(np.array(fr) >= 27.0)), frac_rated_ge_10N=float(np.mean(np.array(fr) >= 10.0)), frac_max_ge_27N=float(np.mean(np.array(fx) >= 27.0)))
    both = [min(v['left']['F_rated_N'], v['right']['F_rated_N']) for v in rows]
    out['both_arms_rated_F_N'] = dict(min=min(both), p10=pct(both, 10), median=pct(both, 50), p90=pct(both, 90), max=max(both), frac_ge_27N=float(np.mean(np.array(both) >= 27.0)),
                                      frac_ge_10N=float(np.mean(np.array(both) >= 10.0)))
    return out


def stage_report(a):
    apply_placements()
    install_rank_hooks()
    R = bp.robot()
    full = pickle.load(open(PAIR_DIR / 'pass2.pkl', 'rb'))
    pass1 = pickle.load(open(PAIR_DIR / 'pass1.pkl', 'rb'))
    kin = pickle.load(open(PAIR_DIR / 'kin.pkl', 'rb'))
    ex = pickle.load(open(PAIR_DIR / 'pass2_extra.pkl', 'rb')) if (PAIR_DIR / 'pass2_extra.pkl').exists() else {}
    tq = pickle.load(open(TORQUE_PKL, 'rb')) if TORQUE_PKL.exists() else {}
    nm = next(iter(full))
    o, asg, rpl = nm.split('|')
    res = dict(combo=nm, placement={k: [list(v[1]), list(v[2])] for k, v in bp.PLACEMENT.items() if k in ('L1', 'R1m')}, pass1=pass1, kin_positions=kin)

    def comfy(v):
        return {k: dict(x, ok=bool(x['ok'] and x['quality'] >= 0.35 and bp.clr_min(x) >= 0.030)) for k, x in v.items()}
    res['combos'] = {n: {k: bp.region_summary(v) for k, v in rec.items()} for n, rec in full.items()}
    for n, rec in full.items():
        res['combos'][n]['straight_strict_COMFORT'] = bp.region_summary(comfy(rec['straight_strict']))
    res['extra_combos_straight_strict'] = {n: bp.region_summary(v) for n, v in ex.items()}
    ok = [v for v in full[nm]['straight_strict'].values() if v['ok']]
    cen = np.mean([[v['row'][0], v['row'][1], v['row'][2] / 2.0] for v in ok], axis=0)

    def score(v):
        lift_c = abs(bp.LATT * v['row'][3]) + bp.LATT * (v['row'][4] + v['row'][5])
        dc = float(np.linalg.norm(np.array([v['row'][0], v['row'][1], v['row'][2] / 2.0]) - cen))
        return (-min(1.0, v['quality'] / 0.35, bp.clr_min(v) / 0.03), round(lift_c, 3), dc)
    pick = min(ok, key=score)
    row = pick['row']
    res['best_pose_row'] = row
    res['best_pose'] = {}
    bp.RES_JSON = RES_JSON
    set_rank('quality')
    det, r = bp.pose_detail(R, rpl, o, asg, row, 'straight', True)
    res['best_pose']['straight'] = det
    res['best_pose_torque'] = position_torques(R, rpl, o, asg, row, 'straight', True)
    files = bp.render_pose(R, rpl, o, asg, row, 'straight', 'best', RENDER_DIR)[1]
    res['renders'] = files
    res['pass2_ok_counts'] = {k: (sum(1 for x in v.values() if x['ok']), len(v)) for k, v in full[nm].items()}
    if tq:
        res['torque_region_quality_entries'] = fm_stats(tq['quality'])
        res['torque_region_torque_ranked_entries'] = fm_stats(tq['torque'])
        res['torque_ranked_ok'] = [sum(1 for v in tq['torque_recs'].values() if v['ok']), len(tq['torque_recs'])]
        # best low-torque pose: max over positions of min(left, right) F_rated (collision-checked with the torque-ranked entries)
        best = None
        for k, v in tq['torque'].items():
            if not v or 'left' not in v:
                continue
            f = min(v['left']['F_rated_N'], v['right']['F_rated_N'])
            if best is None or f > best[0]:
                best = (f, k)
        k = best[1]
        rec = tq['torque_recs'][k]
        set_rank('torque', o, asg)
        det2, r2 = bp.pose_detail(R, rpl, o, asg, rec['row'], 'straight', True)
        res['low_torque_pose'] = dict(position_key=list(k), row=rec['row'], detail=det2, torque=tq['torque'][k], pass_record={kk: vv for kk, vv in rec.items() if kk != 'row'})
        files2 = bp.render_pose(R, rpl, o, asg, rec['row'], 'straight', 'lowtorque', RENDER_DIR)[1]
        res['renders_low_torque'] = files2
        # same position with the quality-ranked entries (what the first run would have shown)
        # relation of F_max to the comfort-class best pose
        res['quality_best_pose_F_rated_N'] = {arm: res['best_pose_torque'][arm]['F_rated_N'] for arm in ('left', 'right')}
        # per-position comparison: how much the torque ranking gains (same positions where both are ok)
        gain = []
        for k2, v in tq['torque'].items():
            q = tq['quality'].get(k2)
            if v and q and 'left' in v and 'left' in q:
                gain.append(min(v['left']['F_rated_N'], v['right']['F_rated_N']) - min(q['left']['F_rated_N'], q['right']['F_rated_N']))
        res['torque_ranking_gain_N'] = dict(n=len(gain), median=pct(gain, 50), p90=pct(gain, 90), max=max(gain) if gain else None)
        # regions where the wrist torque allows a given pull (torque-ranked entries, collision-checked positions): both arms F_rated >= thr
        res['low_torque_regions'] = {}
        for thr in (27.0, 20.0, 15.0):
            sel = {}
            for k2, rec2 in tq['torque_recs'].items():
                v = tq['torque'].get(k2)
                if rec2['ok'] and v and 'left' in v:
                    sel[k2] = dict(ok=bool(min(v['left']['F_rated_N'], v['right']['F_rated_N']) >= thr), row=rec2['row'])
            res['low_torque_regions'][str(thr)] = bp.region_summary(sel)
        zs = {}
        for k2, rec2 in tq['torque_recs'].items():
            v = tq['torque'].get(k2)
            if rec2['ok'] and v and 'left' in v:
                z = round(bp.Z0 + bp.LATT * k2[2], 2)
                a = zs.setdefault(z, [0, 0]); a[1] += 1; a[0] += bool(min(v['left']['F_rated_N'], v['right']['F_rated_N']) >= 27.0)
        res['share_ge_27N_by_pouch_height_m'] = {str(z): '%d/%d' % tuple(a) for z, a in sorted(zs.items())}
    RES_JSON.write_text(json.dumps(res, indent=1, default=float))
    write_md(res)
    print('wrote', RES_JSON, RES_MD)


def write_md(res):
    L = ['# Peel-pouch opening with the two FINAL bag-cup modules (R1m real CAD) + wrist torque', '',
         'Script `tools/bag_peel_reach2.py` (library `tools/bag_peel_reach.py`, first-run maps reused read-only); scratch URDF `/home/farhan/.cache_medicine_scratch/medicine_v7_bagcups_r1m.urdf` (v7 left tool + right gripper + both final modules from `cad/medical_box_tooling_v1/bag_cup_module`, no mirror approximation). Raw data `bag_peel_reach_r1m.json`.', '']
    cp = res['combos'][res['combo']]
    st = cp['straight_strict']
    L.append(f"## Key results ({res['combo']})")
    L.append('Counts are collision-checked pouch contact positions (strict gates, straight retract, even h):')
    for n, v in res['combos'].items():
        L.append(f"* {n}: straight strict {v['straight_strict']['n_ok']}/{v['straight_strict']['n_tested']}, comfort {v['straight_strict_COMFORT']['n_ok']}, loose {v['straight_loose']['n_ok']}/{v['straight_loose']['n_tested']}, tilt_up {v['tilt_up_strict']['n_ok']}/{v['tilt_up_strict']['n_tested']}, tilt_dn {v['tilt_dn_strict']['n_ok']}/{v['tilt_dn_strict']['n_tested']}")
    for n, v in res['extra_combos_straight_strict'].items():
        L.append(f"* {n}: {v['n_ok']}/{v['n_tested']} (straight strict)")
    L.append('')
    L.append('## Region (best combination, straight strict)')
    L.append('```')
    L.append(json.dumps({k: st[k] for k in ('x_from_amr_front_m', 'y_lateral_m', 'z_height_m', 'largest_solid_box', 'lift_usage_m') if k in st}, indent=1))
    L.append('```')
    bp_ = res['best_pose']['straight']
    L.append('## Best pose (comfort rule of the first run) and its wrist torque')
    L.append(f"* pouch contact point world {bp_['pouch_point_world']}, {bp_['pouch_point_from_amr_front_lateral_height']} (x in front of the AMR, y, z); lift {bp_['lift']:+.2f}, sliders {bp_['slider_left']:+.2f} / {bp_['slider_right']:+.2f}")
    for arm in ('left', 'right'):
        a = bp_['arms'][arm]
        t = res['best_pose_torque'][arm]
        L.append(f"* {arm}: min joint margin {a['min_joint_margin_deg']} deg; **wrist tau J4/J5/J6 at 27 N pull + gravity, press: {t['tau_at_27N_press']} N m** (gravity alone {t['gravity_Nm']}); unit pull torque {t['unit_Nm_per_N_press']:.3f} N m/N; pull line to J4 / J5 axis {t['line_to_J4_J5_axis_m']} m; "
                 f"**F_max rated (2.0 N m) = {t['F_rated_N']:.1f} N (binding J{t['binding_joint']} at {t['binding_step_mm']} mm), max (2.5 N m) = {t['F_max_N']:.1f} N**")
    if 'torque_region_quality_entries' in res:
        L.append('')
        L.append('## Wrist torque over the region (F_max = min over the 0..120 mm retract, J4..J6, tool + module gravity included)')
        for key, ttl in (('torque_region_quality_entries', 'entries chosen by joint margin / q5 (first-run rule)'), ('torque_region_torque_ranked_entries', 'entries chosen by LOW WRIST TORQUE per N (re-checked for collisions)')):
            s = res[key]
            L.append(f'### {ttl}')
            for arm in ('left', 'right'):
                x = s[arm]
                L.append(f"* {arm}: F_rated min / p10 / median / p90 / max = {x['rated_F_N']['min']:.1f} / {x['rated_F_N']['p10']:.1f} / {x['rated_F_N']['median']:.1f} / {x['rated_F_N']['p90']:.1f} / {x['rated_F_N']['max']:.1f} N; share of positions >= 27 N: {x['frac_rated_ge_27N']*100:.0f} %, >= 10 N: {x['frac_rated_ge_10N']*100:.0f} %; F_max (2.5 N m) median {x['max_F_N']['median']:.1f} N")
            b = s['both_arms_rated_F_N']
            L.append(f"* both arms (min of the two): min / median / p90 / max = {b['min']:.1f} / {b['median']:.1f} / {b['p90']:.1f} / {b['max']:.1f} N; share >= 27 N {b['frac_ge_27N']*100:.0f} %, >= 10 N {b['frac_ge_10N']*100:.0f} %")
        L.append(f"* torque-ranked collision pass: {res['torque_ranked_ok'][0]}/{res['torque_ranked_ok'][1]} positions ok; gain of F_rated over the first-run entries (same position): {res['torque_ranking_gain_N']}")
        for thr, rs in res.get('low_torque_regions', {}).items():
            keep = {k: rs[k] for k in ('n_ok', 'n_tested', 'x_from_amr_front_m', 'y_lateral_m', 'z_height_m', 'largest_solid_box') if k in rs}
            L.append(f"* region where BOTH arms allow >= {thr} N at <= 2.0 N m (torque-ranked, collision-checked): {json.dumps(keep)}")
        L.append(f"* share of positions with both arms >= 27 N by pouch height (m): {res.get('share_ge_27N_by_pouch_height_m')}")
        L.append('')
        lt = res['low_torque_pose']
        d2 = lt['detail']
        L.append('')
        L.append('## Best low-torque pose (max over positions of the smaller F_rated of the two arms; collision-checked)')
        L.append(f"* pouch contact point world {d2['pouch_point_world']}, {d2['pouch_point_from_amr_front_lateral_height']}; lift {d2['lift']:+.2f}, sliders {d2['slider_left']:+.2f} / {d2['slider_right']:+.2f}; collision ok {d2['ok']}, clearances {d2['min_clearance_m']}")
        for arm in ('left', 'right'):
            t = lt['torque'][arm]
            a = d2['arms'][arm]
            L.append(f"* {arm}: roll {a['roll_deg']:.0f} deg, q_press {a['q_press_deg']} deg, margin {a['min_joint_margin_deg']} deg, min |q5| {a['min_abs_q5_deg']} deg; tau J4/J5/J6 at 27 N press {t['tau_at_27N_press']} N m, unit {t['unit_Nm_per_N_press']:.3f} N m/N, pull line to J4/J5 axis {t['line_to_J4_J5_axis_m']} m; **F_max rated {t['F_rated_N']:.1f} N, max {t['F_max_N']:.1f} N** (binding J{t['binding_joint']})")
    L += ['', '## Best pose detail', '```', json.dumps(res['best_pose'], indent=1, default=float), '```', '', 'Renders: ' + ', '.join(f'`{f}`' for f in res.get('renders', []) + res.get('renders_low_torque', []))]
    RES_MD.write_text('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['urdf', 'pairs', 'torque', 'report'])
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    os.nice(19)
    a.workers = min(a.workers, 4)
    {'urdf': stage_urdf, 'pairs': stage_pairs, 'torque': stage_torque, 'report': stage_report}[a.stage](a)


if __name__ == '__main__':
    main()
