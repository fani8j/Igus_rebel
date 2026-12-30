#!/usr/bin/env python3
"""Shared helpers of the shelf-section study (simulation only).  NEW file.  Sections, AMR-shift world model, target override of the T2 pick pipeline.

Frames: cabinet frame X across (+X = viewer's right = the robot's right), Y into the cabinet, Z up.  The T2 stop of the pick pipeline is d = 0.38, lat = 0.08 for the carton accuforce_029 (x_c = -0.004):
the cabinet origin in the robot world is  t = (AMR_FRONT_X + d, lat + x_target).  An AMR shift s (robot moves s toward cabinet +X, standoff + heading unchanged, exactly SCAN_SHIFT of tools/scan_frontal_sweep.py)
moves the cabinet by +s along robot y, so the lateral parameter of a pick of carton K is  lat_K = LAT0 + X_T2 - x_K + s.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
RES = ROOT / 'tests' / 'results'
SEC_DIR = RES / 'shelf_sections'
PLANS = ROOT / 'data' / 'plans'
CAB = json.load(open(os.environ.get('MEDBOX_GEOM') or ROOT / 'data' / 'cabinet_geometry.json'))     # MEDBOX_GEOM: opt-in (random-shelf benchmark)

LAT0, X_T2, D0 = 0.08, -0.004, float(os.environ.get('MEDBOX_PARK_D') or 0.38)      # D0 = parking distance; opt-in MEDBOX_PARK_D (suction tool v8 needs another one than v7)
SL_PLAN, SR_PLAN = -0.005973, 0.005973
LEVELS = (2, 3, 4, 5, 6)
SECTIONS = ('left', 'middle', 'right')
SLIDER_STOP = -0.123                  # Isaac: the left slider stops here (stand support); plans must stay inside with margin
SLIDER_LIMIT = -0.113                 # 10 mm margin
LIFT_MIN, LIFT_MAX = -0.6235, 0.6265
Z_T2 = 0.601


def sections():
    """{level: {section: [carton dict(name, box, x, y, z)]}} thirds of the carton-centre x span of each level"""
    out = {}
    for lv in LEVELS:
        items = sorted(CAB['cartons'][f'Shelf_{lv:02d}'], key=lambda it: it['c'][0])
        x0, x1 = items[0]['c'][0], items[-1]['c'][0]
        third = (x1 - x0) / 3.0
        edges = (x0 + third, x0 + 2 * third)
        sec = {s: [] for s in SECTIONS}
        for it in items:
            x = it['c'][0]
            s = SECTIONS[0] if x < edges[0] else (SECTIONS[1] if x < edges[1] else SECTIONS[2])
            sec[s].append(dict(name=it['name'], box=it['box'], x=float(x), y=float(it['c'][1]), z=float(it['c'][2])))
        out[lv] = dict(sections=sec, edges=[float(e) for e in edges], span=[float(x0), float(x1)])
    return out


def pick_carton(carton_list):
    """the middle carton of a section (by x index)"""
    return carton_list[len(carton_list) // 2]


def lat_for(x_k, shift):
    return LAT0 + X_T2 - x_k + shift


def default_lift(level):
    """lift that gives the same arm-relative height as the T2 stop at level 2 (z 0.601 at lift -0.6235)"""
    z = float(np.mean([it['c'][2] for it in CAB['cartons'][f'Shelf_{level:02d}']]))
    return min(max(-0.6235 + (z - Z_T2), LIFT_MIN), LIFT_MAX)


def lift_step_for(level):
    """final lift of the carton [m]: 35 mm on level 6 (closed top panel; operator 2026-12-24), 50 mm elsewhere; env MEDBOX_LIFT_MM overrides both"""
    return float(os.environ.get('MEDBOX_LIFT_MM') or (35.0 if level == 6 else 50.0)) / 1000.0


def pull_for(level):
    if os.environ.get('MEDBOX_PULL_MM'):                       # opt-in: longer pull for cartons close to a side wall (keeps the right gripper in front of the front trim)
        return float(os.environ['MEDBOX_PULL_MM']) / 1000.0
    return 0.15 if level == 6 else 0.13           # top-down on shelf 6: the closed top panel needs the 150 mm pull (tests/test_cabinet_grasp.PULL_BY_MODE_SHELF)


def set_target(level, carton, base_plan_name=None, P=None):
    """override the T2 target of the pick pipeline (tools/t2_topdown_study.py globals) by one carton of a shelf level; optionally the base plan file (tools/parallel_t2_lib.BASE_PLAN) and the pull P"""
    import t2_topdown_study as td
    import export_plan_topdown_t2 as x1
    import parallel_t2_lib as L
    if os.environ.get('MEDBOX_GEOM'):                          # opt-in: the default T2 carton does not exist on a random shelf; set the target before the first setup()
        td.ps.TARGETS['T2'] = (level, carton.rsplit('_', 1)[0], carton)
    td.setup()
    cab = td._S['cab']
    box = next(it['box'] for it in cab.cartons[f'Shelf_0{level}'] if it['name'] == carton)
    td._S['tg'] = cab.pick(level, box, carton)
    td._S['shelf'] = level
    td.LIFT_STEP = td.t2.LIFT_STEP = lift_step_for(level)      # read at call time by the pick exporters
    td.ps.TARGETS['T2'] = (level, box, carton)
    td._CTX.clear()
    td.STAGE_UPS = (0.0,)                                      # the parallel S60 library assumes the right stage pose = the pre pose (T2 result)
    if P is not None:
        x1.CFG['P'] = float(P)
        L.P_PULL = float(P)
        L.EXTRACT_D = 0.152 - (float(P) - 0.13)
    if os.environ.get('MEDBOX_GEOM'):                          # opt-in: the target's own size (T2 rule: rear end 12 mm in front of the shelf edge, so the extract grows with the length)
        import robot_kin as rk
        _h, L.CARTON_L, L.T_CARTON = rk.BOX_DIMS[box]
        if P is not None:
            L.EXTRACT_D = 0.152 + (L.CARTON_L - 0.25) - (float(P) - 0.13)
    if base_plan_name:
        L.BASE_PLAN = base_plan_name
    return box
