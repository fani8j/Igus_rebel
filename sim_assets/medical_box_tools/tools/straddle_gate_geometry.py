#!/usr/bin/env python3
"""A2 'straddle gate' geometry check (kinematic, simulation only).  NEW script, existing modules used as libraries.
Question: can the OPEN right gripper (LEHF20K2-48 tool, collision meshes of the URDF) stand with its two fingertips 1-3 mm in front of the two immediate neighbours' spines of T2 (neighbours at +-17 mm pitch, target 16 mm),
with a gap that lets the 16 mm carton slide out between the fingers (3.5 mm per side), with the stop bar G = 4 mm above the carton top edge (so that the carton passes under it), without hitting the board above
(9 mm headroom over the carton top, front edge y = 50 mm, rule: tool vs cabinet >= 15 mm) -- for tilts -45 .. +45 deg and roll 0 / 180?
For every tilt the TCP is pushed in (+Y) until the tool is 3 mm from the neighbour blocks (fingers in front of the spines); then the clearance to the cabinet boards is evaluated and the largest y that satisfies the
cabinet rule (>= 15 mm, and >= 0) is found; the stand-off of the fingers from the neighbours' spines at that y is the 'stop gap'.
  python3 tools/straddle_gate_geometry.py      -> tests/results/sim_straddle_gate_geometry.json
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import parking as pk  # noqa: E402
import robot_kin as rk  # noqa: E402
import t2_topdown_study as td  # noqa: E402

OUT = HERE.parent / 'tests' / 'results' / 'sim_straddle_gate_geometry.json'


def main():
    R = td.setup()
    cab, tg = td._S['cab'], td._S['tg']
    W = rk.World(cab, td._S['shelf'], tg, 0.40, 0.0)
    W.cab, W.shelf = cab, td._S['shelf']
    cx, cy, cz = tg['c']
    h, l, t = W.h, W.l, W.t_carton
    top = cz + h / 2
    spine = cy - l / 2
    gap = 0.016 + 2 * 0.0035
    fq = pk.finger_q(gap)
    qd = {'arm_right_finger_left_joint': fq, 'arm_right_finger_right_joint': fq}
    rows = []
    links = ('arm_right_gripper_base', 'arm_right_finger_left', 'arm_right_finger_right')

    def eval_pose(th, roll, ypos):
        Rc = td.Rtool(th, 1 if th >= 0 else -1, math.radians(roll)) if False else td.Rtool(abs(th), 1 if th >= 0 else -1, math.radians(roll))
        z_tcp = top + rk.G_NOM - td.STOP_OFF * math.cos(math.radians(abs(th))) + td.STOP_HALF * math.sin(math.radians(abs(th)))
        p = np.array([cx, ypos, z_tcp])
        Tcp = W.T_world(Rc, p)
        Tl6 = Tcp @ rk.Tmat(None, [0, 0, -rk.GRIP_TCP])
        T = R.subtree('arm_right_link6', Tl6, qd)
        per = {}
        for l_ in links:
            per[l_] = R.col_points(l_) @ T[l_][:3, :3].T + T[l_][:3, 3]
        pts = np.vstack(list(per.values()))
        d = W.static_dist(pts)
        nb = min(v for k, v in d.items() if k.startswith('carton:Shelf_%02d:' % W.shelf))
        cb = {k: v for k, v in d.items() if k.startswith('cab:')}
        kmin = min(cb, key=cb.get)
        pc = (pts - W.t) @ W.R
        fin_pts = np.vstack([per['arm_right_finger_left'], per['arm_right_finger_right']])
        fc = (fin_pts - W.t) @ W.R
        base_c = (per['arm_right_gripper_base'] - W.t) @ W.R
        return dict(nb=nb, cab=cb[kmin], cab_name=kmin, finger_front_y=float(fc[:, 1].max()), finger_back_y=float(fc[:, 1].min()), base_front_y=float(base_c[:, 1].max()),
                    finger_top_z=float(fc[:, 2].max()), base_z_range=[float(base_c[:, 2].min()), float(base_c[:, 2].max())], base_y_range=[float(base_c[:, 1].min()), float(base_c[:, 1].max())])

    def solve(th, roll, key, thr):
        lo, hi = -0.40, 0.20                              # y of the TCP in the cabinet frame; monotone: larger y = deeper into the shelf
        if eval_pose(th, roll, lo)[key] < thr:
            return None
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if eval_pose(th, roll, mid)[key] >= thr:
                lo = mid
            else:
                hi = mid
        return lo

    for roll in (0.0, 180.0):
        for th in (-45, -30, -15, 0, 15, 30, 45, 60):
            y_nb = solve(th, roll, 'nb', 0.003)                       # fingers 3 mm in front of the neighbours' spines
            y_cab15 = solve(th, roll, 'cab', 0.015)
            y_cab0 = solve(th, roll, 'cab', 0.001)
            row = dict(tilt_deg=th, roll_deg=roll)
            if y_nb is not None:
                e = eval_pose(th, roll, y_nb)
                row.update(y_tcp_at_neighbour_3mm_mm=round(y_nb * 1000, 1), at_nb_cabinet_clearance_mm=round(e['cab'] * 1000, 1), at_nb_closest_cabinet=e['cab_name'], at_nb_finger_front_y_mm=round(e['finger_front_y'] * 1000, 1),
                           at_nb_base_front_y_mm=round(e['base_front_y'] * 1000, 1), at_nb_base_z_above_carton_top_mm=[round((z - top) * 1000, 1) for z in e['base_z_range']])
            for nm, y in (('cab15', y_cab15), ('cab1', y_cab0)):
                if y is None:
                    row[nm] = None
                    continue
                e = eval_pose(th, roll, y)
                row[nm] = dict(y_tcp_mm=round(y * 1000, 1), finger_front_y_mm=round(e['finger_front_y'] * 1000, 1), stop_gap_to_neighbour_spines_mm=round((spine - e['finger_front_y']) * 1000, 1), neighbour_clearance_mm=round(e['nb'] * 1000, 1))
            rows.append(row)
            print(json.dumps(row), flush=True)
    res = dict(target='T2', carton=dict(h=h, l=l, t=t), top_z=top, spine_y=spine, board_above_underside_z=cab.boxes['Shelf_03'][0][2], headroom_mm=(cab.boxes['Shelf_03'][0][2] - top) * 1000, front_edge_y=cab.boxes['Shelf_03'][0][1],
               gap_mm=gap * 1000, finger_q=fq, rows=rows)
    OUT.write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
