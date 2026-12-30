#!/usr/bin/env python3
"""Contenders B (MoveIt OMPL, statistics) and C (MoveIt improved) of the T2 planner comparison.  NEW script; imports tools/moveit_sample_pick.py (read as a library: Model, build_scene, MI, Phase) and
tools/planner_compare_lib.py.  Needs the stack of launch/medicine_grasp_v7.launch.py (domain 174, mock_hardware, plan-only; nothing is executed).

Stages (--stage):
  stats_B   N x OMPL RRTConnect (padding 0, exactly the B setup) for L0 / R0 / L6: planner success, planning time (the very first call after the move_group start = cold), path metrics
  padding   padding calibration: the S60 plan (A) and the first MoveIt plan (B) through /check_state_validity with link padding p_r on every robot link and the cabinet / carton boxes inflated by 15 - p_r mm
  plan_C    C = MoveIt improved:  Pilz PTP (straight joint move) first, OMPL RRTConnect only if the PTP path collides;  link padding p_r + world inflation (the margin of the 15 mm rules);  every candidate is validated against
            the OTHER arm (L0 vs the right arm at home, R0 vs the left arm at home, L6 vs the right arm + carton at 9 states of the extract sweep f = 0 .. 1);  N repeats per transit, best valid candidate by joint travel
            -> tests/results/planner_compare_C_paths.json
Everything planned with the scoped allowances of tools/moveit_sample_pick.py only (right fingers <-> target for the waiting pose S: the gap to the carton is 3.5 mm by design).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moveit_sample_pick as msp  # noqa: E402
import planner_compare_lib as lib  # noqa: E402
from moveit_msgs.msg import Constraints, JointConstraint  # noqa: E402
from moveit_msgs.srv import GetMotionPlan  # noqa: E402
import rclpy  # noqa: E402

RES = lib.RES
KINDS_INFLATE = ('cabinet', 'stock', 'neighbour', 'target')
ARM_J = lib.ARM_J


def path_arr(traj, arm):
    jt = traj.joint_trajectory
    idx = [jt.joint_names.index(n) for n in ARM_J[arm]]
    return np.array([[pt.positions[i] for i in idx] for pt in jt.points], float)


def tsec(pt):
    return pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9


def path_stats(R, arm, q):
    """polyline metrics of a joint path (n, 6): joint travel, max excursion, TCP path length"""
    P = np.array([R.fk_tcp(arm, v)[:3, 3] for v in q])
    return dict(joint_travel_rad=float(np.abs(np.diff(q, axis=0)).sum()), max_joint_excursion_rad=float(np.max(np.ptp(q, axis=0))), tcp_path_m=float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()))


class Planner:
    def __init__(self, m, objs, out_prefix):
        self.m = m
        self.base_objs = [dict(o) for o in objs]
        self.mi = msp.MI(m, [dict(o) for o in objs])
        self.mi.clear_and_load()
        self.log = lambda s: print(s, flush=True)
        self.q_pre = m.p['fingers'][0][2]
        self.pad = (0.0, 0.0)

    # ------------------------------------------------------------ scene / padding
    def set_margin(self, p_robot, p_world):
        """link padding p_robot on every robot link, cabinet / stock / neighbour / target boxes inflated by p_world (m) on every side"""
        mi = self.mi
        objs = []
        for o in self.base_objs:
            o = dict(o)
            if o['kind'] in KINDS_INFLATE:
                o['dims'] = [d + 2 * p_world for d in o['dims']]
            objs.append(o)
        mi.objs = objs
        mi.clear_and_load()
        mi.set_padding(p_robot)
        self.pad = (p_robot, p_world)

    def phase_free(self, allow=()):
        return msp.Phase('target at rest', 'world', self.m.c_rest, allow)

    # ------------------------------------------------------------ planners
    def jv(self, ql, qr, fingers=None):
        return self.m.jvals(0.0, ql=ql, qr=qr, fingers=self.q_pre if fingers is None else fingers)

    def req_base(self, group, jv, goal, ph, tmax, vel=0.6):
        req = GetMotionPlan.Request()
        mp = req.motion_plan_request
        mp.group_name = group
        mp.start_state = self.mi.rs(jv, ph)
        mp.max_velocity_scaling_factor = vel
        mp.max_acceleration_scaling_factor = vel
        mp.allowed_planning_time = tmax
        gc = Constraints()
        for n, v in goal.items():
            gc.joint_constraints.append(JointConstraint(joint_name=n, position=float(v), tolerance_above=1e-3, tolerance_below=1e-3, weight=1.0))
        mp.goal_constraints = [gc]
        return req, mp

    def pilz_ptp(self, group, jv, goal, ph):
        mi = self.mi
        mi.ensure_scene('ptp')
        req, mp = self.req_base(group, jv, goal, ph, 5.0)
        mp.pipeline_id = 'pilz_industrial_motion_planner'
        mp.planner_id = 'PTP'
        mp.num_planning_attempts = 1
        t0 = time.time()
        resp = mi.call(mi.cl['plan'], req, 60.0).motion_plan_response
        wall = time.time() - t0
        ok = resp.error_code.val == 1
        row = dict(planner='Pilz PTP', ok=bool(ok), error=msp.ERR.get(resp.error_code.val, resp.error_code.val), plan_time_s=round(float(resp.planning_time), 4), wall_s=round(wall, 3))
        if ok:
            row['traj'] = resp.trajectory
        return row

    def ompl(self, group, jv, goal, ph, tmax=30.0, attempts=5):
        """OMPL RRTConnect through the same request as tools/moveit_sample_pick.py (scalings 0.6); path checks of that script (80 states) included in ok"""
        mi = self.mi
        row = mi.ompl(group, jv, goal, ph, tol=1e-3, tmax=tmax, attempts=attempts)
        return row

    # ------------------------------------------------------------ validation of a densified joint path against the other arm
    def check_path(self, arm, q, other_states, step=0.03):
        """q (n, 6) path of `arm` (densified to <= step); other_states = list of (jv-template function(q_arm) -> jv dict, phase).  Returns (n_checked, n_invalid, contacts)"""
        mi = self.mi
        qd = lib.densify(q, step)
        bad, contacts = 0, set()
        n = 0
        for make_jv, ph in other_states:
            mi.set_phase(ph) if ph.mode == 'world' else mi.set_phase_attached(ph)
            for v in qd:
                ok, cs, _ = mi.validity(make_jv(v), ph)
                n += 1
                if not ok:
                    bad += 1
                    contacts.update(cs)
        return n, bad, sorted(contacts)


def goals(m):
    L0 = m.seg('left', 'L0 ')
    R0 = m.seg('right', 'R0 ')
    L6 = m.seg('left', 'L6 ')
    return dict(L0=dict(arm='left', start=L0['q0'], goal=L0['q'][-1]), R0=dict(arm='right', start=R0['q0'], goal=R0['q'][-1]), L6=dict(arm='left', start=L6['q0'], goal=L6['q'][-1]))


def extract_states(m, n=9):
    """right-arm states + carton centres (cabinet frame) of the extract sweep f = 0 .. 1 (R4 path of the S60 plan; carton moves with the gripper)"""
    R4 = m.seg('right', 'R4 ')
    q = np.vstack([R4['q0'], R4['q']])
    c0 = m.c_rest + np.array([0.0, -m.P_PULL, 0.0])
    out = []
    for f in np.linspace(0, 1, n):
        i = f * (len(q) - 1)
        i0 = int(np.floor(i))
        i1 = min(i0 + 1, len(q) - 1)
        qq = q[i0] + (q[i1] - q[i0]) * (i - i0)
        out.append((float(f), qq, c0 + np.array([0.0, -m.D_EXT * f, 0.0])))
    return out


def transit_setup(P, name, g):
    """phases / other-arm state generators of the three transits (padded scene)"""
    m, mi = P.m, P.mi
    z = np.zeros(6)
    group = 'arm_' + g['arm']
    goal = {f'arm_{g["arm"]}_joint{k + 1}': float(g['goal'][k]) for k in range(6)}
    if name == 'L0':
        ph = P.phase_free()
        mk = lambda v: P.jv(v, z)
        others = [(mk, ph)]
        start_jv = P.jv(g['start'], z)
    elif name == 'R0':
        ph = P.phase_free(allow=msp.ALLOW_FING)                       # S is 3.5 mm from the carton faces by design (R.tool_carton rule 3 mm)
        mk = lambda v: P.jv(z, v)
        others = [(mk, ph)]
        start_jv = P.jv(z, g['start'])
    else:                                                             # L6: right arm + carton at the extract sweep states
        others = []
        for f, qr, c in extract_states(m):
            phf = msp.Phase(f'target attached to the right gripper (extract f={f:.3f})', 'right', c, msp.ALLOW_FING)
            others.append(((lambda qr_: (lambda v: m.jvals(0.0, ql=v, qr=qr_, fingers=0.004, lift=m.lift0)))(qr), phf))
        ph = others[0][1]
        start_jv = others[0][0](g['start'])
    return group, goal, ph, mk if name != 'L6' else None, others, start_jv


def attached_inflate(P, infl):
    """L6: the carton (attached to the right gripper) is inflated like the world boxes (target object dims in mi.objs)"""
    for o in P.mi.objs:
        if o['id'] == msp.TARGET:
            o['dims'] = [d + 2 * infl for d in next(b for b in P.base_objs if b['id'] == msp.TARGET)['dims']]


def run_stats_B(P, n, rows):
    """B: N x OMPL (padding 0) per transit; the very first planning call is the cold one"""
    P.set_margin(0.0, 0.0)
    m = P.m
    G = goals(m)
    R = msp.rk.Robot(urdf_path=msp.URDF)
    for name in ('L0', 'R0', 'L6'):
        g = G[name]
        group, goal, ph, _, others, start_jv = transit_setup(P, name, g)
        if name == 'L6':
            t6 = m.seg('left', 'L6 ')['start']
            ph = msp.Phase('target attached to the right gripper (mid extract)', 'right', m.carton_cab(t6), msp.ALLOW_FING)         # exactly the B setup
            start_jv = m.jvals(t6, ql=g['start'])
        elif name == 'R0':
            ph = P.phase_free()
        P.mi.set_phase(ph) if ph.mode == 'world' else P.mi.set_phase_attached(ph)
        for rep in range(n):
            t0 = time.time()
            row = P.ompl(group, start_jv, goal, ph, tmax=30.0)
            tj = row.pop('_traj', None)
            r = dict(contender='B', transit=name, rep=rep, ok=bool(row['ok']), planner='OMPL RRTConnect', plan_time_s=row.get('plan_time_s'), wall_s=round(time.time() - t0, 3), error=row.get('error'),
                     cold=bool(len(rows) == 0))
            if tj is not None:
                q = path_arr(tj, g['arm'])
                r.update(path_stats(R, g['arm'], lib.densify(q)), totg_duration_s=tsec(tj.joint_trajectory.points[-1]), points=len(q), end_err_rad=float(np.abs(q[-1] - g['goal']).max()),
                         positions=q.tolist())
            rows.append(r)
            P.log(f"B {name} rep {rep}: ok={r['ok']} t={r['plan_time_s']} travel={r.get('joint_travel_rad')}")


def run_padding(P, plans, ps, dt, out):
    res = []
    # windows of the free-space transits of the previous plan (the contact phases touch the neighbours by design: tool <-> neighbours rule 3 mm): L0 + R0 (0 .. R0 end), L6
    def windows_of(mm):
        return [(0.0, max(mm.seg('right', 'R0 ')['start'] + mm.seg('right', 'R0 ')['dur'], mm.seg('left', 'L0 ')['dur'])), (mm.seg('left', 'L6 ')['start'], mm.seg('left', 'L6 ')['start'] + mm.seg('left', 'L6 ')['dur'])]
    for p_r in ps:
        P.set_margin(p_r / 1000.0, (15.0 - p_r) / 1000.0)
        for nm, plan_path in plans.items():
            m = msp.Model(plan_path=Path(plan_path))
            wins = windows_of(m)
            pc = msp.parallel_check(P.mi, m, dt, P.log, windows=wins)
            n_rob_bad = sum(1 for s_ in pc['invalid_states'] if any(msp.TARGET not in c for c in s_['contacts']))
            ivs = [(iv['pair'], iv['t_from'], iv['t_to']) for iv in pc['contact_intervals'] if msp.TARGET not in iv['pair']]
            res.append(dict(plan=nm, p_robot_mm=p_r, p_world_mm=15.0 - p_r, windows_s=wins, n_states=pc['n_states'], n_valid=pc['n_valid'], n_invalid_robot_pairs=n_rob_bad, robot_pairs=[dict(pair=a, t_from=b, t_to=c) for a, b, c in ivs][:12],
                            target_pairs=[iv['pair'] for iv in pc['contact_intervals'] if msp.TARGET in iv['pair']][:6]))
            P.log(f'padding p_r={p_r} p_w={15.0 - p_r}: {nm} {pc["n_valid"]}/{pc["n_states"]} valid, {n_rob_bad} states with a robot pair; robot pairs: {ivs[:4]}')
            Path(out).write_text(json.dumps(res, indent=1))
    P.set_margin(0.0, 0.0)
    return res


def run_plan_C(P, n, p_r, p_w, rows, paths_out):
    m = P.m
    G = goals(m)
    R = msp.rk.Robot(urdf_path=msp.URDF)
    best = {}
    for name in ('L0', 'R0', 'L6'):
        g = G[name]
        P.set_margin(p_r, p_w)
        if name == 'L6':
            attached_inflate(P, p_w)
        group, goal, ph, mk, others, start_jv = transit_setup(P, name, g)
        if name == 'L6':                                                       # the carton may touch the stock / cabinet / neighbours (it is inside the slot at f = 0): allowances for this planning step only
            allow = tuple((msp.TARGET, o['id']) for o in P.base_objs if o['kind'] in ('cabinet', 'stock', 'neighbour'))
            ph = msp.Phase(ph.name, 'right', ph.c, msp.ALLOW_FING + allow)
            others = [(f_, msp.Phase(p_.name, 'right', p_.c, msp.ALLOW_FING + allow)) for f_, p_ in others]
        cands = []
        for rep in range(n):
            tt0 = time.time()
            P.mi.set_phase(ph) if ph.mode == 'world' else P.mi.set_phase_attached(ph)
            row = P.pilz_ptp(group, start_jv, goal, ph)
            r = dict(contender='C', transit=name, rep=rep, ptp=dict(ok=row['ok'], error=row['error'], plan_time_s=row['plan_time_s']), used='none', cold=bool(len(rows) == 0))
            q = None
            ptp_valid = False
            t_valid = 0.0
            if row['ok']:
                q = path_arr(row['traj'], g['arm'])
                q[0] = g['start']
                tv = time.time()
                nchk, nbad, cs = P.check_path(g['arm'], np.vstack([q, g['goal']]), others)
                t_valid += time.time() - tv
                r['ptp'].update(path_states_checked=nchk, path_invalid_states=nbad, contacts=cs, totg_duration_s=tsec(row['traj'].joint_trajectory.points[-1]))
                ptp_valid = nbad == 0
            t_plan = row['plan_time_s']
            if ptp_valid:
                r['used'] = 'PTP'
            else:
                P.mi.set_phase(ph) if ph.mode == 'world' else P.mi.set_phase_attached(ph)
                orow = P.ompl(group, start_jv, goal, ph, tmax=30.0)
                tj = orow.pop('_traj', None)
                r['ompl'] = dict(ok=bool(orow['ok']), error=orow.get('error'), plan_time_s=orow.get('plan_time_s'))
                t_plan += orow.get('plan_time_s') or 0.0
                if tj is not None and orow['ok']:
                    q = path_arr(tj, g['arm'])
                    q[0] = g['start']
                    tv = time.time()
                    nchk, nbad, cs = P.check_path(g['arm'], np.vstack([q, g['goal']]), others)
                    t_valid += time.time() - tv
                    r['ompl'].update(path_states_checked=nchk, path_invalid_states=nbad, contacts=cs, totg_duration_s=tsec(tj.joint_trajectory.points[-1]))
                    if nbad == 0:
                        r['used'] = 'OMPL'
                else:
                    q = None
            r.update(plan_time_total_s=round(t_plan, 4), validation_wall_s=round(t_valid, 2), wall_s=round(time.time() - tt0, 3), ok=r['used'] != 'none')
            if r['ok']:
                q = np.asarray(q, float)
                q[0] = g['start']
                qq = np.vstack([q, g['goal']]) if np.abs(q[-1] - g['goal']).max() > 1e-12 else q
                st = path_stats(R, g['arm'], lib.densify(qq))
                r.update(st, points=len(q))
                cands.append((st['joint_travel_rad'], rep, q))
            rows.append(r)
            P.log(f"C {name} rep {rep}: used={r['used']} ptp_ok={r['ptp']['ok']} ptp_bad={r['ptp'].get('path_invalid_states')} plan_time={r['plan_time_total_s']} travel={r.get('joint_travel_rad')}")
        if not cands:
            P.log(f'C {name}: NO valid candidate')
            best[name] = None
            continue
        cands.sort(key=lambda x: x[0])
        tr, rep, q = cands[0]
        best[name] = dict(arm=g['arm'], rep=rep, joint_travel_rad=tr, positions=np.asarray(q).tolist(), goal=np.asarray(g['goal']).tolist(), start=np.asarray(g['start']).tolist())
        P.log(f'C {name}: best candidate rep {rep}, travel {tr:.3f} rad')
        Path(paths_out).write_text(json.dumps(dict(padding_robot_m=p_r, padding_world_m=p_w, paths=best), indent=1))
    P.set_margin(0.0, 0.0)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='padding,plan_C', help='stats_B (the archived first MoveIt contender B) is only available when its plan / paths are around; not part of the default')
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--p-robot-mm', type=float, default=7.5)
    ap.add_argument('--padding-sweep', default='0,3,6,7.5,9,12')
    ap.add_argument('--padding-dt', type=float, default=0.1)
    ap.add_argument('--out-prefix', default=str(RES / 'planner_compare_moveit'))
    a = ap.parse_args()
    assert os.environ.get('ROS_DOMAIN_ID') not in (None, '', '11') and os.environ.get('ROS_LOCALHOST_ONLY') == '1'
    os.nice(19)
    m = msp.Model(plan_path=lib.PLAN_A)
    objs = msp.build_scene(m)
    rclpy.init()
    P = Planner(m, objs, a.out_prefix)
    stages = a.stage.split(',')
    t0 = time.time()
    if 'stats_B' in stages:
        rows = []
        run_stats_B(P, a.n, rows)
        Path(a.out_prefix + '_B_runs.json').write_text(json.dumps(rows, indent=1))
    if 'padding' in stages:
        plans = {'A_S60': str(lib.PLAN_A), 'C_moveit_v2': str(lib.PLANS / 'topdown_T2_v7_single130_parallel_safe_S60_moveit_v2.json'),
                 'D_cumotion': str(lib.PLANS / 'topdown_T2_v7_single130_parallel_safe_S60_cumotion.json')}
        run_padding(P, plans, [float(x) for x in a.padding_sweep.split(',')], a.padding_dt, a.out_prefix + '_padding_all.json')
    if 'plan_C' in stages:
        rows = []
        pr = a.p_robot_mm
        best = run_plan_C(P, a.n, pr / 1000.0, (15.0 - pr) / 1000.0, rows, a.out_prefix + '_C_paths.json')
        Path(a.out_prefix + '_C_runs.json').write_text(json.dumps(rows, indent=1))
    P.mi.apply_clean()
    P.log(f'done in {time.time() - t0:.0f} s')
    P.mi.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
