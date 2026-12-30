#!/usr/bin/env python3
"""Contender D of the T2 planner comparison: cuRobo MotionGen (cuMotion's planner library), DIRECT route (the MoveIt cumotion plugin could not be used, see tests/results/planner_compare_T2.md).  NEW script.
Simulation only; nothing is executed.  Never run together with Isaac Sim.  Needs  TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext  (set by tools/curobo_planner.py).

  python3 tools/planner_compare_curobo.py --n 10 --activation 0.010      -> tests/results/planner_compare_D_runs.json (all runs) + planner_compare_D_paths.json (best valid candidate per transit)

Same goals as the previous planner (A): L0 home -> stage, R0 home -> waiting pose S, L6 aside -> home (joint goals, no IK freedom).  One MotionGen per arm; the other arm is a set of world cuboids (OBB per link around its collision
spheres): L0 against the right arm at home, R0 against the left arm at home, L6 against the right arm + the extracted carton at 9 states of the extract sweep f = 0 .. 1 (the sweep of R4).  The 98-object MoveIt scene
(cabinet, stock, neighbours; the target carton is excluded: the waiting pose S is 3.5 mm from it by design) plus the static robot parts (AMR, stand, lift, sliders, camera) are world obstacles.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moveit_sample_pick as msp  # noqa: E402
import planner_compare_lib as lib  # noqa: E402
import curobo_planner as cp  # noqa: E402
import curobo_robot_cfg as cc  # noqa: E402
import torch  # noqa: E402

RES = lib.RES


def gpu_used_mb():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def goals(m):
    L0, R0, L6 = m.seg('left', 'L0 '), m.seg('right', 'R0 '), m.seg('left', 'L6 ')
    return dict(L0=dict(arm='left', start=L0['q0'], goal=L0['q'][-1]), R0=dict(arm='right', start=R0['q0'], goal=R0['q'][-1]), L6=dict(arm='left', start=L6['q0'], goal=L6['q'][-1]))


def extract_states(m, n=9, f_lo=0.0, f_hi=1.0):
    R4 = m.seg('right', 'R4 ')
    q = np.vstack([R4['q0'], R4['q']])
    c0 = m.c_rest + np.array([0.0, -m.P_PULL, 0.0])
    out = []
    for f in np.linspace(f_lo, f_hi, n):
        i = f * (len(q) - 1)
        i0 = int(np.floor(i))
        i1 = min(i0 + 1, len(q) - 1)
        out.append((float(f), q[i0] + (q[i1] - q[i0]) * (i - i0), c0 + np.array([0.0, -m.D_EXT * f, 0.0])))
    return out


def world_for(P, m, name, inflate_other=0.0):
    """extra world cuboids = the other arm (and the carton for L6)"""
    z = np.zeros(6)
    if name == 'L0':
        return P.obb_cuboids('right', z, 'Rhome', inflate_other)
    if name == 'R0':
        return P.obb_cuboids('left', z, 'Lhome', inflate_other)
    ex = {}
    t = next(o for o in P.objs if o['id'] == msp.TARGET)
    for k_, (f, qr, c) in enumerate(extract_states(m, 4, 0.50, 0.72)):           # the right arm at the extract progress of the S60 schedule at the start of L6 (f = 0.64 at ext_delay 0.8 s; a start at f > 0.75 is inside the 10 mm activation distance of the model)
        ex.update(P.obb_cuboids('right', qr, f'R{k_}', inflate_other))
        ex.update(cc.cuboid_dict(f'carton{k_}', t['dims'], c, P.Rcw, P.tcw))
    return ex


def metrics(R, arm, q):
    Pq = np.array([R.fk_tcp(arm, v)[:3, 3] for v in q])
    return dict(joint_travel_rad=float(np.abs(np.diff(q, axis=0)).sum()), max_joint_excursion_rad=float(np.max(np.ptp(q, axis=0))), tcp_path_m=float(np.linalg.norm(np.diff(Pq, axis=0), axis=1).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--activation', type=float, default=0.010)
    ap.add_argument('--other-inflate', type=float, default=0.003, help='extra inflation (m) of the OBBs of the other arm (the own rule asks 15 mm + 3 mm margin between the arms)')
    ap.add_argument('--out-prefix', default=str(RES / 'planner_compare_D'))
    ap.add_argument('--accel', type=float, default=5.24)
    a = ap.parse_args()
    os.nice(19)
    m = msp.Model(plan_path=lib.PLAN_A)
    objs = msp.build_scene(m)
    gpu0 = gpu_used_mb()
    t_start = time.time()
    P = cp.CuPlanner(m.p, objs, m.Rcw, m.tcw, activation=a.activation, accel=a.accel, tsteps=64)
    t_build = P.t_build
    R = msp.rk.Robot(urdf_path=msp.URDF)
    G = goals(m)
    rows, best = [], {}
    for name in ('L0', 'R0', 'L6'):
        g = G[name]
        arm = g['arm']
        P.set_world(world_for(P, m, name, a.other_inflate))
        cands = []
        for rep in range(a.n):
            r = P.plan_js(arm, g['start'], g['goal'], time_dilation=0.6, max_attempts=10)
            row = dict(contender='D', transit=name, rep=rep, ok=bool(r['success']), status=r['status'], planner='cuRobo MotionGen (trajopt from linear seed, graph fallback)', plan_time_s=round(r['total_time_s'], 4), wall_s=round(r['wall_s'], 4),
                       attempts=r['attempts'], cold=bool(len(rows) == 0), activation_distance_m=a.activation)
            if r['success']:
                q = np.asarray(r['positions'], float)
                keep = np.concatenate([[True], np.abs(np.diff(q, axis=0)).max(axis=1) > 1e-4])                    # drop the creeping (< 0.1 mrad) samples of the zero-velocity ends
                keep[-1] = True
                q = q[keep]
                q[0] = g['start']
                qe = np.vstack([q, g['goal']]) if np.abs(q[-1] - g['goal']).max() > 1e-12 else q
                row.update(metrics(R, arm, lib.densify(qe)), native_duration_s=r['native_duration_s'], points=len(q), end_err_rad=float(np.abs(q[-1] - g['goal']).max()), positions=q.tolist())
                cands.append((row['joint_travel_rad'], rep, q))
            rows.append(row)
            print(f"D {name} rep {rep}: ok={row['ok']} {r['status']} t={row['plan_time_s']} wall={row['wall_s']} travel={row.get('joint_travel_rad')}", flush=True)
        if not cands:
            best[name] = None
            continue
        cands.sort(key=lambda x: x[0])
        tr, rep, q = cands[0]
        best[name] = dict(arm=arm, rep=rep, joint_travel_rad=tr, positions=q.tolist(), goal=np.asarray(g['goal']).tolist(), start=np.asarray(g['start']).tolist())
    mem = dict(torch_max_allocated_mb=cp.gpu_mem_mb()[0], torch_reserved_mb=cp.gpu_mem_mb()[1], nvidia_smi_used_before_mb=gpu0, nvidia_smi_used_after_mb=gpu_used_mb())
    meta = dict(activation_distance_m=a.activation, other_arm_obb_inflate_m=a.other_inflate, tsteps=64, graph_seeds=4, trajopt_seeds=4, accel_limit=a.accel, time_dilation=0.6, motiongen_build_s=round(t_build, 2),
                spheres={arm: int(sum(v for k, v in P.n_sph.items() if k.startswith(f'arm_{arm}_'))) for arm in cc.ARMS}, sphere_quality_gap_excess_mm={k: [round(x, 1) for x in v] for k, v in P.quality.items()},
                gpu=mem, total_s=round(time.time() - t_start, 1), curobo='ros-humble-curobo-core 3.2.5 (apt), JIT-compiled sm_120 kernels, torch ' + torch.__version__)
    Path(a.out_prefix + '_runs.json').write_text(json.dumps(dict(meta=meta, runs=rows), indent=1))
    Path(a.out_prefix + '_paths.json').write_text(json.dumps(dict(meta=meta, paths=best), indent=1))
    print('done', json.dumps(mem), flush=True)


if __name__ == '__main__':
    main()
