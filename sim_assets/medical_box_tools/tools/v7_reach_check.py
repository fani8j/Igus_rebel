#!/usr/bin/env python3
"""Kinematic reach / clearance check of the REAL suction tool v7 (40 deg bend built into the printed body, cad/medical_box_tooling_v1/suction_tool_v7) on the left arm of the D200 dual-arm robot.
Plain Python (PyKDL IK + the point-sampled collision model of tools/robot_kin.py), no Isaac, no ROS runtime.  The existing tools are used as LIBRARIES, unmodified:
tools/parking.py (sequences, Evaluator), tools/robot_kin.py, tools/parking_study.py, tools/angled_suction_study.py (search / RRTEvaluator / best_effort / corners_check), tools/regress_tool_variant.py,
tools/t2_extract_study.py (right-arm phase A).  The v7 tool replaces the tool link in a scratch URDF (absolute file:// mesh URIs; the 40 deg bend is inside the link geometry and the TCP frames).

  python3 tools/v7_reach_check.py urdf                       # scratch URDF + check_urdf + TCP transform vs the idealised 40 deg study
  python3 tools/v7_reach_check.py t2window  --workers 4      # (a) T2 left sequence, d window, best pose, corners
  python3 tools/v7_reach_check.py single    --workers 4      # (b) single-stop question d 0.44 .. 0.48 (left window + both-arm check + right phase A)
  python3 tools/v7_reach_check.py regress   --workers 4      # (c) T3..T8, E1 at the committed parking poses (+ a search where one fails)
  python3 tools/v7_reach_check.py t1                         # (d) T1 / T2 best effort
  python3 tools/v7_reach_check.py joint5    --workers 4      # (e) joint 4/5/6 values of every planned sequence vs the tool-to-link4/5 clearance of the CAD (suction_tool_v7/wrist.py)
  python3 tools/v7_reach_check.py report                     # tests/results/v7_reach_check.md
Output: tests/results/v7_reach_check.json (merged per stage), .md.  nice 19, <= 4 workers."""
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parking as pk  # noqa: E402
import parking_study as ps  # noqa: E402
import robot_kin as rk  # noqa: E402
import suction_variant  # noqa: E402
import angled_suction_study as asu  # noqa: E402
import regress_tool_variant as rtv  # noqa: E402

OUT = HERE.parent / 'tests' / 'results'
JSON = OUT / 'v7_reach_check.json'
SCRATCH = Path('/home/farhan/.cache_medicine_scratch')
BASE_URDF = SCRATCH / 'medicine.urdf'
V7_URDF = suction_variant.URDF                          # medicine_v7.urdf; opt-in MEDBOX_SUCTION=v8
V7_DIR = Path('/home/farhan/orca/workspaces/igus_rebel_ros2/box-3d/cad/medical_box_tooling_v1/suction_tool_v7')
XACRO = V7_DIR / 'urdf' / 'left_suction_tool.urdf.xacro'
REGRESSION = ['T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'E1']
HOME_S = 0.005973
LL = -0.6235
_R = {}


# ------------------------------------------------------------------ scratch URDF
def make_urdf():
    wrap = SCRATCH / 'v7_wrap.xacro'
    wrap.write_text(f'<?xml version="1.0"?>\n<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="wrap">\n  <xacro:include filename="{XACRO}"/>\n'
                    '  <link name="arm_left_link6"/>\n  <xacro:left_suction_tool prefix="arm_left_" parent="arm_left_link6"/>\n</robot>\n')
    env = dict(os.environ, ROS_DOMAIN_ID='181', ROS_LOCALHOST_ONLY='1')
    mac = subprocess.run(['xacro', str(wrap)], capture_output=True, text=True, env=env, check=True).stdout
    mac = re.sub(r'<\?xml[^>]*\?>', '', mac)
    body = mac[mac.index('<link name="arm_left_suction_tool">'):mac.rindex('</robot>')]
    txt = BASE_URDF.read_text()
    a = txt.index('<link name="arm_left_suction_tool">')
    end_marker = '<child link="arm_left_pad_3_suction_frame"/>'
    b = txt.index('</joint>', txt.index(end_marker)) + len('</joint>')
    new = txt[:a] + body.rstrip() + txt[b:]
    assert suction_variant.NAME == 'v7', 'make_urdf builds the v7 model only'
    V7_URDF.write_text(new)
    r = subprocess.run(['check_urdf', str(V7_URDF)], capture_output=True, text=True, env=env)
    return r.returncode == 0, (r.stdout + r.stderr)[-600:]


def robot():
    if 'r' not in _R:
        _R['r'] = rk.Robot(urdf_path=V7_URDF)
    return _R['r']


def init(rrt=True):
    os.nice(19)
    asu.RRT = bool(rrt)


def load():
    return json.load(open(JSON)) if JSON.exists() else {}


def save(d):
    JSON.write_text(json.dumps(d, indent=1, default=float))


def merge(key, val):
    d = load()
    d[key] = val
    save(d)


def clean(o):
    return json.loads(json.dumps(o, default=float))


# ------------------------------------------------------------------ stage urdf: TCP transform
def stage_urdf(a):
    ok, msg = make_urdf()
    R = robot()
    T = R.T_world('arm_left_suction_tcp', {})
    Tl6 = R.T_world('arm_left_link6', {})
    Trel = np.linalg.inv(Tl6) @ T
    th = math.radians(40.0)
    ideal = np.array([math.sin(th) * 0.159, 0.0, math.cos(th) * 0.159])
    ideal_c = np.array([math.sin(th) * 0.154, 0.0, math.cos(th) * 0.154])
    Tc = np.linalg.inv(Tl6) @ R.T_world('arm_left_suction_tcp_compressed', {})
    rpy = [math.atan2(Trel[2, 1], Trel[2, 2]), math.asin(-Trel[2, 0]), math.atan2(Trel[1, 0], Trel[0, 0])]
    res = dict(check_urdf_ok=bool(ok), check_urdf_tail=msg, urdf=str(V7_URDF), tcp_link6_xyz_mm=(Trel[:3, 3] * 1000).round(3).tolist(), tcp_link6_rpy_rad=[round(x, 6) for x in rpy],
               tcp_link6_rpy_deg=[round(math.degrees(x), 4) for x in rpy], tcp_compressed_link6_xyz_mm=(Tc[:3, 3] * 1000).round(3).tolist(),
               idealised_tcp_link6_xyz_mm=(ideal * 1000).round(3).tolist(), idealised_tcp_compressed_xyz_mm=(ideal_c * 1000).round(3).tolist(),
               difference_v7_minus_ideal_mm=((Trel[:3, 3] - ideal) * 1000).round(3).tolist(), difference_norm_mm=float(np.linalg.norm(Trel[:3, 3] - ideal) * 1000),
               pad_axis_link6=Trel[:3, 2].round(5).tolist(), pad_row_link6=Trel[:3, 0].round(5).tolist(),
               tool_mass_kg=float(R.link['arm_left_suction_tool'].inertial.mass), n_collision_pieces=len(R.link['arm_left_suction_tool'].collisions))
    merge('urdf', clean(res))
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ (a) T2 window
def t2_job(args):
    d, opts = args
    t0 = time.time()
    R = robot()
    cab = rk.Cabinet()
    kw = dict(mode='left_only', use_baseline=False, max_full=opts.get('max_full', 30), want=opts.get('want', 4))
    for k in ('lats', 'lifts', 'ss', 'sr_list'):
        if k in opts:
            kw[k] = opts[k]
    res = asu.search(R, cab, 'T2', ds=[d], **kw)
    res['_d'] = d
    if res.get('feasible') and opts.get('corners', True):
        b = res['best']
        res['corners'] = asu.corners_check(R, cab, 'T2', dict(d=b['d'], lat=b['lat'], lift=b['lift'], slider_left=b['slider_left'], slider_right=b['slider_right']), 'left_only')
    res['_elapsed'] = round(time.time() - t0, 1)
    print('T2 d', d, 'feasible' if res.get('feasible') else 'no', res['_elapsed'], 's', flush=True)
    return clean(res)


def stage_t2window(a):
    ds = [round(x, 3) for x in np.arange(a.dmin, a.dmax + 1e-9, a.dstep)]
    with mp.Pool(min(4, a.workers), initializer=init, initargs=(True,)) as p:
        out = p.map(t2_job, [(d, {}) for d in ds], chunksize=1)
    merge(a.key, dict(ds=ds, rows=out, note='left sequence only (stage, pre, press, pull 100, release, retract, transits from home), RRT transit fallback, search grid of angled_suction_study.search defaults'))


# ------------------------------------------------------------------ (b) single stop
def full_job(args):
    d, lat, lift, sl, sr = args
    R = robot()
    cab = rk.Cabinet()
    shelf, tg = asu.target(cab, 'T2')
    r = asu.feasible(R, cab, tg, shelf, rk.PULL_OUT, d, lat, lift, sl, sr, mode='full')
    return dict(d=d, lat=lat, lift=lift, sl=sl, sr=sr, ok=bool(r['ok']), reason=r['reason'][:140], all_reasons=[x[:120] for x in r.get('all_reasons', [])][:6],
                jm_left=r.get('left', {}).get('jmargin'), jm_right=(r.get('right') or {}).get('jmargin'))


def phaseA_job(args):
    """right arm phase A (straight 182 mm pull) with the v7 robot in the world: t2_extract_study machinery, robot patched to the v7 URDF"""
    import t2_extract_study as tes
    tes._ROBOTS[tes.THETA] = robot()
    tes._CTX.clear()
    d, lat, lift, sr = args
    out = []
    for roll in (0.0, math.pi):
        r = tes.cell_study((d, lat, lift, sr, roll))
        for b in r['branches']:
            out.append(dict(roll=roll, ik_ok=b['ik_ok'], worst_slack_mm=b['worst_slack_mm'], worst_rule=b['worst_rule'], jm_deg=b['joint_margin_deg'], violated=b['violated_slack_mm'],
                            A_end_stand_mm=(b.get('A_end_fine_mm') or {}).get('robot_stand')))
    return dict(d=d, lat=lat, lift=lift, sr=sr, branches=out)


def stage_single(a):
    ds = [0.44, 0.45, 0.46, 0.47, 0.48]
    lats = [round(x, 3) for x in np.arange(-0.12, 0.1201, 0.02)]
    lifts = [LL] + [round(x, 4) for x in np.arange(-0.60, -0.29, 0.025)]
    ss = [0.0, 0.03, 0.06, 0.09, 0.12, 0.20]
    with mp.Pool(min(4, a.workers), initializer=init, initargs=(True,)) as p:
        rows = p.map(t2_job, [(d, dict(lats=lats, lifts=lifts, ss=ss, max_full=60, want=6)) for d in ds], chunksize=1)
        # both-arm check at every left-set pose of the window (stageA_left_set = [d, lat, lift, sl, score]) x right slider list
        jobs = []
        for r in rows:
            for (d, lat, lift, sl, sc) in r['stats'].get('stageA_left_set', [])[:400]:
                for sr in (0.0, 0.06, 0.12, 0.2):
                    jobs.append((d, lat, lift, sl, HOME_S if sr == 0 else sr))
        print('both-arm evaluations', len(jobs), flush=True)
        full = p.map(full_job, jobs, chunksize=2)
        # right phase A (the carton pull the right arm must do in ANY case) at the left-window poses: lat / lift / sr grid
        pj = sorted({(round(j[0], 3), j[1], j[2], round(j[4], 3)) for j in jobs})
        pj = pj[::max(1, len(pj) // 120)]
        phA = p.map(phaseA_job, pj, chunksize=2)
    merge('single_stop', clean(dict(ds=ds, left_rows=rows, both_arm=full, both_arm_pass=sum(1 for f in full if f['ok']), both_arm_total=len(full), phaseA=phA)))


def stage_single_ext(a):
    """extended probe for the single-stop question: lateral -0.30..+0.30, lift -0.6235..+0.35, left slider 0..0.26 at d 0.41 .. 0.48 (is there ANY left pose with IK of press / pre / pulled / retract?)"""
    ds = [0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48]
    lats = [round(x, 3) for x in np.arange(-0.30, 0.3001, 0.03)]
    lifts = [LL] + [round(x, 4) for x in np.arange(-0.60, 0.351, 0.05)]
    ss = [0.0, 0.06, 0.12, 0.20, 0.26]
    with mp.Pool(min(4, a.workers), initializer=init, initargs=(True,)) as p:
        rows = p.map(t2_job, [(d, dict(lats=lats, lifts=lifts, ss=ss, max_full=60, want=4, corners=False)) for d in ds], chunksize=1)
    for r in rows:
        r['stats'] = {k: v for k, v in r['stats'].items() if k != 'stageA_left_set'} | dict(n_left_set=len(r['stats'].get('stageA_left_set', [])))
    merge('single_stop_ext', dict(ds=ds, rows=rows, grid=dict(lat='-0.30..0.30 step 0.03', lift='-0.6235, -0.60..0.35 step 0.05', slider_left='0, 0.06, 0.12, 0.20, 0.26')))


# ------------------------------------------------------------------ (c) regression
def reg_job(tname):
    out = rtv.job((tname, str(V7_URDF), 'v7'))
    if not out['ok']:
        R = robot()
        cab = rk.Cabinet()
        res = asu.search(R, cab, tname, mode='full', use_baseline=False, max_full=40, want=3, corners=False)
        out['new_pose_search'] = clean(dict(feasible=res.get('feasible'), best=res.get('best'), stats={k: v for k, v in res['stats'].items() if k != 'stageA_left_set'}))
    out['target'] = tname
    return clean(out)


def stage_regress(a):
    with mp.Pool(min(4, a.workers), initializer=init, initargs=(True,)) as p:
        v7 = p.map(reg_job, REGRESSION, chunksize=1)
    ref = json.load(open(OUT / 'tool_variant_regression_v6.json'))['results']
    for x in ref:
        x['target'] = x.get('target')
    merge('regression', dict(v7=v7, v6=clean([x for x in ref if x['tag'] == 'v6']), v5=clean([x for x in ref if x['tag'] == 'v5'])))


# ------------------------------------------------------------------ (d) T1 / T2 best effort
def stage_t1(a):
    init(True)
    R = robot()
    cab = rk.Cabinet()
    res = dict(T1=clean(asu.best_effort(R, cab, 'T1')), T2=clean(asu.best_effort(R, cab, 'T2')))
    d = json.load(open(OUT / 'angled_suction_study.json'))['cells']
    res['ideal40'] = dict(T1=d['besteffort|40|T1']['error'], T2=d['besteffort|40|T2']['error'], T1_blocked=d['besteffort|40|T1']['blocked_by'], T2_blocked=d['besteffort|40|T2']['blocked_by'])
    merge('best_effort', clean(res))
    print(json.dumps(res, indent=1)[:1500])


# ------------------------------------------------------------------ (e) joint 5 / wrist clearance of the planned sequences
def traj_job(args):
    kind, tname, pose = args
    sys.path.insert(0, str(V7_DIR))
    import wrist as WR
    R = robot()
    cab = rk.Cabinet()
    shelf, box, which = ps.TARGETS[tname]
    tg = cab.pick(shelf, box, which)
    pull = ps.PULL_BY_MODE_SHELF.get(('front', shelf), rk.PULL_OUT)
    mode = 'left_only' if kind == 'T2' else 'full'
    W = rk.World(cab, shelf, tg, pose['d'], pose['lat'])
    seqs = pk.build_all(W, 'front', pull)
    ev = asu.make_ev(R, W, pose['lift'], pose['sl'], pose['sr'], mode)
    r = ev.evaluate(seqs, record=True)
    if not r['ok']:
        return dict(target=tname, ok=False, reason=r['reason'][:150])
    qs = np.vstack([t['q'] for t in r['left']['traj']])
    names = [t['name'] for t in r['left']['traj'] for _ in range(len(t['q']))]
    idx = list(range(0, len(qs), 3)) + [len(qs) - 1]
    pts, _ = WR.tool_surface_points(str(V7_DIR / 'meshes' / 'visual'), per_part=1200)
    Wr = WR.Wrist(60000)
    worst = None
    rows = []
    for i in idx:
        q = qs[i]
        dd = Wr.distances(pts, q[4], q[5], q[3])
        k = min(dd, key=dd.get)
        rows.append((dd[k], k, i))
        if worst is None or dd[k] < worst[0]:
            worst = (dd[k], k, i)
    dmin = min(r_[0] for r_ in rows)
    by_link = {}
    for dist, k, i in rows:
        by_link[k] = min(by_link.get(k, 1e9), dist)
    return dict(target=tname, ok=True, n_samples=len(idx), q5_min_deg=float(np.degrees(qs[:, 4]).min()), q5_max_deg=float(np.degrees(qs[:, 4]).max()), q6_min_deg=float(np.degrees(qs[:, 5]).min()), q6_max_deg=float(np.degrees(qs[:, 5]).max()),
                q4_min_deg=float(np.degrees(qs[:, 3]).min()), q4_max_deg=float(np.degrees(qs[:, 3]).max()),
                min_tool_to_wrist_mm=float(dmin), closest_link=worst[1], closest_segment=names[worst[2]], closest_q_deg=np.degrees(qs[worst[2]]).round(1).tolist(), min_by_link_mm=by_link,
                press_q5_deg=float(np.degrees(r['left']['key_q']['L2 press'][4])), press_q6_deg=float(np.degrees(r['left']['key_q']['L2 press'][5])))


def stage_joint5(a):
    d = load()
    jobs = []
    t2 = d.get('t2_window')
    if t2:
        best = None
        for row in t2['rows']:
            if row.get('feasible') and (best is None or row['best']['joint_margin_rad'] > best['best']['joint_margin_rad']):
                best = row
        if best:
            b = best['best']
            jobs.append(('T2', 'T2', dict(d=b['d'], lat=b['lat'], lift=b['lift'], sl=b['slider_left'], sr=b['slider_right'])))
    reg = d.get('regression')
    if reg:
        for r in reg['v7']:
            if r['ok']:
                pose = r['committed']['pose']
                jobs.append(('reg', r['target'], dict(d=pose['d'], lat=pose['lat'], lift=pose['lift'], sl=pose['sl'], sr=pose['sr'])))
            elif r.get('new_pose_search', {}).get('feasible'):
                b = r['new_pose_search']['best']
                jobs.append(('reg', r['target'], dict(d=b['d'], lat=b['lat'], lift=b['lift'], sl=b['slider_left'], sr=b['slider_right'])))
    with mp.Pool(min(4, a.workers), initializer=init, initargs=(True,)) as p:
        res = p.map(traj_job, jobs, chunksize=1)
    wm = V7_DIR / 'data' / 'wrist.json'
    merge('joint5', dict(planned=clean(res), wrist_map=json.load(open(wm)) if wm.exists() else None))


# ------------------------------------------------------------------ report
def deg(x):
    return math.degrees(x)


def write_report():
    d = load()
    L = ['# Suction tool v7 (40 deg bend built into the printed body): reach and clearance check', '',
         'Generated by `tools/v7_reach_check.py` (kinematics + the point-sampled collision model of `tools/robot_kin.py`, plain Python, no Isaac, no ROS runtime). Raw data `tests/results/v7_reach_check.json`.',
         'Tool = the real v7 geometry (`cad/medical_box_tooling_v1/suction_tool_v7`, 24 solids, 65 convex collision pieces) in the scratch URDF `/home/farhan/.cache_medicine_scratch/medicine_v7.urdf`. '
         'Same clearance rules as the repository (arm/cabinet/stock/stand >= 15 mm, tool vs neighbours >= 3 mm, tool-tool >= 10 mm), same sequences (`tools/parking.py`), RRT transit fallback as in the angled study (stand-in for MoveIt/OMPL).', '']
    u = d.get('urdf')
    if u:
        L += ['## 0. The v7 TCP vs the idealised 40 deg study', '',
              f"* `check_urdf`: {'OK' if u['check_urdf_ok'] else 'FAILED'}; tool link mass {u['tool_mass_kg']:.4f} kg, {u['n_collision_pieces']} collision pieces.",
              f"* link6 -> suction_tcp (uncompressed lip plane): **xyz = {u['tcp_link6_xyz_mm']} mm, rpy = {u['tcp_link6_rpy_rad']} rad** (= (0, {u['tcp_link6_rpy_deg'][1]} deg, 0)); compressed TCP xyz {u['tcp_compressed_link6_xyz_mm']} mm.",
              f"* idealised study (rotation about the link6 origin, tool length 159): xyz = {u['idealised_tcp_link6_xyz_mm']} mm, same rpy. **Difference v7 - ideal = {u['difference_v7_minus_ideal_mm']} mm (norm {u['difference_norm_mm']:.1f} mm)**: the pads sit {abs(u['difference_v7_minus_ideal_mm'][0]):.0f} mm closer to the flange axis and {u['difference_v7_minus_ideal_mm'][2]:.0f} mm higher than in the study (the study rotated about a point 52.7 mm BEHIND the flange face; the real hub is flat on the flange).",
              f"* pad axis in link6 {u['pad_axis_link6']}, pad row {u['pad_row_link6']}.", '']
    w = d.get('t2_window')
    ideal = json.load(open(OUT / 'angled_suction_study.json'))['cells']
    if w:
        L += ['## (a) T2, left suction sequence', '',
              'Per standoff d (AMR front to cabinet front), search over lateral offset -120..+120 mm (20), lift (-0.6235..-0.30), left slider 0/60/120/200 mm; best = largest min(clearance slack, 0.1 x joint margin). Left arm only (the right gripper is in (b)).', '',
              '| d mm | feasible | lat mm | lift | slider L | min joint margin deg | tool-neighbour mm | left stand mm | arm-carton mm | corners (+-20 mm, +-1.5 deg) pass |', '|---|---|---|---|---|---|---|---|---|---|']
        okd = []
        for r in w['rows']:
            if r.get('feasible'):
                b = r['best']; cl = b['clearance_mm']
                cc = r.get('corners')
                okd.append(r['_d'])
                L.append(f"| {r['_d'] * 1000:.0f} | YES | {b['lat'] * 1000:.0f} | {b['lift']:.3f} | {b['slider_left']:.3f} | {deg(b['joint_margin_rad']):.1f} | {cl['left.tool_neighbours']:.1f} | {cl['left.robot_stand']:.0f} | {cl['left.arm_carton']:.0f} | {8 - len(cc['corner_failures']) if cc else '-'}/8 |")
            else:
                st = r['stats']
                why = 'no IK on the grid' if st.get('stageA_ik_ok', 0) == 0 else ('IK but every pose collides' if st.get('stageA_clear_ok', 0) == 0 else f"{st.get('full_evals', 0)} full evaluations failed")
                L.append(f"| {r['_d'] * 1000:.0f} | no | - | - | - | - | - | - | - | {why} |")
        c40 = ideal['search_left+rrt|40|T2']['best']
        L += ['', f"**d window where the left sequence works with v7: {', '.join('%.2f' % x for x in okd) if okd else 'none'}** (idealised 40 deg study: d 0.36 .. 0.40, best pose d {c40['d'] * 1000:.0f} lat {c40['lat'] * 1000:.0f} lift {c40['lift']:.3f}, min joint margin {deg(c40['joint_margin_rad']):.0f} deg).", '']
    se = d.get('single_stop_ext')
    s = d.get('single_stop')
    if s:
        L += ['## (b) Single-stop question: left sequence at d 0.44 .. 0.48 together with the right gripper', '',
              'The right gripper can do its 182 mm straight extract (phase A of `t2_extract_study`) only at d ~ 0.45 .. 0.47. Does v7 let the LEFT sequence work there?', '',
              '| d mm | left sequence feasible | best pose (lat, lift, sL) | min joint margin deg | tool-neighbour mm | left poses in the stage-A set |', '|---|---|---|---|---|---|']
        for r in s['left_rows']:
            if r.get('feasible'):
                b = r['best']
                L.append(f"| {r['_d'] * 1000:.0f} | YES | {b['lat'] * 1000:.0f}, {b['lift']:.3f}, {b['slider_left']:.3f} | {deg(b['joint_margin_rad']):.1f} | {b['clearance_mm']['left.tool_neighbours']:.1f} | {len(r['stats'].get('stageA_left_set', []))} |")
            else:
                L.append(f"| {r['_d'] * 1000:.0f} | no | - | - | - | {len(r['stats'].get('stageA_left_set', []))} |")
        L += ['', f"Both-arm check (repository right sequence: R0..R5, straight pull 240 mm + 50 mm lift) at every stage-A left pose x right slider {{0, 60, 120, 200 mm}}: **{s['both_arm_pass']} of {s['both_arm_total']} pass**."]
        rs = {}
        for f in s['both_arm']:
            if not f['ok']:
                key = re.sub(r'[-+]?\d+\.\d+|\d+/\d+|\[[^\]]*\]', '#', f['reason'])[:70]
                rs[key] = rs.get(key, 0) + 1
        for k, v in sorted(rs.items(), key=lambda kv: -kv[1])[:5]:
            L.append(f"* {v} x {k}")
        pa = s['phaseA']
        best = None
        for r in pa:
            for b in r['branches']:
                if b['ik_ok'] and b['worst_slack_mm'] is not None and (best is None or b['worst_slack_mm'] > best[0]):
                    best = (b['worst_slack_mm'], b['worst_rule'], r, b)
        n_pass = sum(1 for r in pa for b in r['branches'] if b['ik_ok'] and not b['violated'] and (b['jm_deg'] is None or b['jm_deg'] >= 3.0))
        L += ['', f"Right arm phase A (clamp -> 182 mm straight pull, all rules, >= 3 deg joint margin) at {len(pa)} (d, lat, lift, slider R) cells of the left window: {n_pass} IK branches pass; "
              + (f"best worst-slack {best[0]:.1f} mm ({best[1]}) at d {best[2]['d'] * 1000:.0f} lat {best[2]['lat'] * 1000:.0f} lift {best[2]['lift']:.3f} sR {best[2]['sr']:.3f}." if best else 'no IK branch.'), '']
    if se:
        L += ['Extended probe (lateral -0.30..+0.30 m step 0.03, lift -0.6235..+0.35 m, left slider 0..0.26 m): number of grid poses with IK of press / pre / pulled / retract (stage A), of those collision-free, and whether the full left sequence works:', '',
              '| d mm | grid poses | with IK | collision-free | left sequence feasible |', '|---|---|---|---|---|']
        for r in se['rows']:
            st = r['stats']
            L.append(f"| {r['_d'] * 1000:.0f} | {st['stageA_candidates']} | {st['stageA_ik_ok']} | {st['stageA_clear_ok']} | {'YES' if r.get('feasible') else 'no'} |")
        L.append('')
    g = d.get('regression')
    if g:
        L += ['## (c) Regression T3..T8, E1 at the committed parking poses (both arms, full front sequence)', '',
              '| target | pass v7 | joint margin deg (committed / v6 / v7) | tool-neighbours mm (v6 / v7) | tool-cabinet mm (v6 / v7) | min slack over all rules mm (v6 -> v7) | note |', '|---|---|---|---|---|---|---|']
        v6 = {x['target']: x for x in g['v6']}
        lim = dict(arm_cabinet=15, arm_blocks=15, arm_carton=15, tool_cabinet=15, tool_neighbours=3, robot_amr=15, robot_stand=15, arm_arm=15, tool_tool=10)

        def slack(x):
            c = x.get('clearance_mm')
            if not c:
                return float('nan')
            return min(v - lim[k.split('.', 1)[1]] for k, v in c.items() if k.split('.', 1)[1] in lim)
        for r in g['v7']:
            t = r['target']; r6 = v6.get(t, {})
            if r['ok']:
                c7 = r['clearance_mm']; c6 = r6.get('clearance_mm', {})
                L.append(f"| {t} | yes | {deg(r['committed']['joint_margin_rad']):.2f} / {deg(r6['joint_margin_rad']):.2f} / {deg(r['joint_margin_rad']):.2f} | {c6.get('left.tool_neighbours')} / {c7['left.tool_neighbours']} | {c6.get('left.tool_cabinet')} / {c7['left.tool_cabinet']} | {slack(r6):.1f} -> {slack(r):.1f} | |")
            else:
                ns = r.get('new_pose_search', {})
                note = 'new pose: ' + (f"d {ns['best']['d'] * 1000:.0f} lat {ns['best']['lat'] * 1000:.0f} lift {ns['best']['lift']:.3f} sL {ns['best']['slider_left']:.3f} sR {ns['best']['slider_right']:.3f}, margin {deg(ns['best']['joint_margin_rad']):.1f} deg" if ns.get('feasible') else 'none found on the grid')
                L.append(f"| {t} | **FAIL at the committed pose**: {r['reason'][:90]} | {deg(r['committed']['joint_margin_rad']):.2f} / {deg(r6['joint_margin_rad']):.2f} / - | - | - | - | {note} |")
        L.append('')
    b = d.get('best_effort')
    if b:
        L += ['## (d) T1 / T2 best effort (smallest TCP error of the press pose, lowest lift, d scan 360 / 410 / 460 mm)', '', '| target | v7 total error mm | vertical | depth | lateral | orientation deg | blocked by | idealised 40 deg study error mm |', '|---|---|---|---|---|---|---|---|']
        for t in ('T1', 'T2'):
            e = b[t]['error']
            L.append(f"| {t} | {e['total_mm']} | {e['vertical_mm']} | {e['depth_mm']} | {e['lateral_mm']} | {e['orientation_deg']} | {b[t]['blocked_by'][:110]} | {b['ideal40'][t]['total_mm']} |")
        L.append('')
    j = d.get('joint5')
    if j:
        L += ['## (e) Planned joint 4 / 5 / 6 values vs the tool-to-wrist clearance (CAD meshes of link4 / motor4 / motor5 / link5, `suction_tool_v7/wrist.py`)', '',
              '| sequence | joint 4 range deg | joint 5 range deg | joint 6 range deg | min tool-to-wrist distance mm (link, segment) | press q5 / q6 deg |', '|---|---|---|---|---|---|']
        for r in j['planned']:
            if r['ok']:
                L.append(f"| {r['target']} | {r['q4_min_deg']:.0f} .. {r['q4_max_deg']:.0f} | {r['q5_min_deg']:.0f} .. {r['q5_max_deg']:.0f} | {r['q6_min_deg']:.0f} .. {r['q6_max_deg']:.0f} | {r['min_tool_to_wrist_mm']:.1f} ({r['closest_link']}, {r['closest_segment']}) | {r['press_q5_deg']:.0f} / {r['press_q6_deg']:.0f} |")
            else:
                L.append(f"| {r['target']} | - | - | - | not evaluated: {r['reason']} | |")
        L.append('')
    (OUT / 'v7_reach_check.md').write_text('\n'.join(L) + '\n')
    print('written', OUT / 'v7_reach_check.md')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['urdf', 't2window', 'single', 'single_ext', 'regress', 't1', 'joint5', 'report'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--dmin', type=float, default=0.30)
    ap.add_argument('--dmax', type=float, default=0.60)
    ap.add_argument('--dstep', type=float, default=0.02)
    ap.add_argument('--key', default='t2_window', help='json key of the t2window stage (use t2_window_fine for the fine upper-edge scan)')
    a = ap.parse_args()
    os.nice(19)
    t0 = time.time()
    if a.stage == 'report':
        write_report()
        return
    {'urdf': stage_urdf, 't2window': stage_t2window, 'single': stage_single, 'single_ext': stage_single_ext, 'regress': stage_regress, 't1': stage_t1, 'joint5': stage_joint5}[a.stage](a)
    d = load()
    d.setdefault('meta', {}).setdefault('commands', []).append(' '.join(sys.argv) + f'  ({time.time() - t0:.0f} s)')
    save(d)


if __name__ == '__main__':
    main()
