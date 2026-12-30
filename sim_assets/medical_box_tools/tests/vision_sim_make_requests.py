"""Builds the board textures and the Isaac request lists for the vision study (no Isaac).  NEW file.
  python3 tests/vision_sim_make_requests.py boards                         -> tests/results/vision_sim/boards/*.png (printable 300 dpi + sim textures)
  python3 tests/vision_sim_make_requests.py calib --poses data/vsim_poses.json --out <requests.json>
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools'))
import charuco_calib_sim as cs  # noqa: E402
import robot_kin as rk  # noqa: E402

BOARDS = HERE / 'results' / 'vision_sim' / 'boards'


def boards():
    BOARDS.mkdir(parents=True, exist_ok=True)
    for spec, fn in ((cs.HEAD_BOARD, 'charuco_head_a3'), (cs.WRIST_BOARD, 'charuco_wrist_a4')):
        cv2.imwrite(str(BOARDS / f'{fn}.png'), spec.texture(6))                                   # sim texture (6 px / mm)
        img = spec.texture(300 / 25.4)
        cv2.imwrite(str(BOARDS / f'{fn}_print_300dpi.png'), img)
        w, h = spec.paper_m
        print(fn, spec.dict_name, spec.squares, 'square', spec.square_m * 1000, 'marker', spec.marker_m * 1000, 'paper mm', round(w * 1000, 1), round(h * 1000, 1), img.shape)
    return BOARDS


def calib(poses_file, out, mode='all'):
    P = json.load(open(poses_file))
    meta = dict(_meta=True, tool_board_T_base=P['head_mount'], scene_board_T_iw=None)
    reqs = []
    for i, h in enumerate(P['head']):
        reqs.append(dict(tag=f'head_{i:02d}', cams=['head'], q_left=h['q'], board='tool'))
    for i, w in enumerate(P['wrist']):
        reqs.append(dict(tag=f'wrist_{i:02d}', cams=['wrist'], q_left=w['q'], board='scene'))
    return meta, reqs


P2_CASES = [('T2', None), ('T2_e1', (12.0, 8.0, 1.0)), ('T2_e2', (-10.0, -6.0, -0.8)), ('T3', None), ('T4', None), ('T5', None), ('T6', None), ('T7', None), ('T8', None), ('E1', None)]


def p2_requests(cams=('head',)):
    """robot parked for each target (T2: S60 plan placement, others: amr_parking_front.json), arms at their home poses; optional parking error on top (as study_camera_capture case 's')"""
    import parking_study as ps
    park = {r['target']: r for r in json.load(open(HERE / 'results' / 'amr_parking_front.json'))}
    cab = rk.Cabinet()
    reqs = []
    for name, err in P2_CASES:
        t = name.split('_')[0]
        shelf, box, which = ps.TARGETS[t]
        item = cab.pick(shelf, box, which)
        rq = dict(tag=f'p2_{name}', cams=list(cams), board='none', target=t)
        if t != 'T2':
            pk = park[t]
            W = rk.World(cab, shelf, item, pk['best_d'], pk['lateral_offset_m'])
            rq['cab_to_robot'] = dict(R=W.R.tolist(), t=W.t.tolist())
        if err:
            rq['park_err'] = list(err)
        rq['spine_c'] = [item['c'][0], item['c'][1] - BOX_DIMS_L[box] / 2, 0.0]
        reqs.append(rq)
    return reqs


P3_CASES = [('c0', (0.0, 0.0, 0.0)), ('e1', (12.0, 8.0, 1.0)), ('e2', (-10.0, -6.0, -0.8)), ('c3', (6.0, 3.0, 0.5)), ('c4', (-5.0, 10.0, -1.5)), ('c5', (0.0, 0.0, 2.0)), ('c6', (8.0, -8.0, 0.0)), ('c7', (-12.0, 4.0, 1.2)), ('p4', (-6.0, 4.0, -1.0))]


def p3_requests():
    """wrist 305 (+ head 336) at the camera stop of the S60 plan (end of L0 home->stage) for a list of parking errors about the T2 spine"""
    P = json.load(open(HERE.parent / 'data' / 'vsim_poses.json'))
    plan = json.load(open(HERE.parent / 'data' / 'plans' / P['plan']))
    q_cap = plan['arms']['left'][0]['q'][-1]
    reqs = []
    for name, err in P3_CASES:
        rq = dict(tag=f'p3_{name}', cams=['wrist', 'head'], board='none', q_left=q_cap, spine_c=plan['spine_c'])
        if any(err):
            rq['park_err'] = list(err)
        reqs.append(rq)
    return reqs


BOX_DIMS_L = {k: v[1] for k, v in rk.BOX_DIMS.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what')
    ap.add_argument('--poses', default=str(HERE.parent / 'data' / 'vsim_poses.json'))
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    if a.what == 'boards':
        boards()
    elif a.what == 'p3':
        json.dump(p3_requests(), open(a.out, 'w'))
        print('p3 requests ->', a.out)
    elif a.what == 'p2':
        json.dump(p2_requests(), open(a.out, 'w'))
        print('p2 requests ->', a.out)
    else:
        meta, reqs = calib(a.poses, a.out)
        P = json.load(open(a.poses))
        # scene board in the Isaac world: robot nominal placement in the Isaac world = inverse of cabinet_to_world
        plan = json.load(open(HERE.parent / 'data' / 'plans' / P['plan']))
        Rcw, tcw = np.array(plan['cabinet_to_world']['R']), np.array(plan['cabinet_to_world']['t'])
        T_iw_robot = cs.T_of(Rcw.T, -Rcw.T @ tcw)
        meta['scene_board_T_iw'] = (T_iw_robot @ np.array(P['wrist_board_T_robot'])).tolist()
        json.dump([meta] + reqs, open(a.out, 'w'))
        print(len(reqs), 'requests ->', a.out)
