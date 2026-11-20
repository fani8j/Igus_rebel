"""Extra right-arm checks for the chosen placement R1m (step 1): nut / key tool access, the stop's pad clearance (stock numbers, unchanged), nut vs bolt-head side.   python right_checks.py  -> data/right_checks.json"""
import os, sys, json
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np
import params as P
import candidates as CA
import context as CX
import metrics as M
from parts import L

HERE = os.path.dirname(os.path.abspath(__file__))
REPL = ['hw_06', 'hw_07', 'hw_08', 'hw_09']          # stock M5x55 bolts + nuts replaced in R1m


def main():
    cand = CA.build('R1m')
    parts = {d['name']: d for d in cand['parts']}
    res = {}
    for st in ('open', 'closed16'):
        tool = {n: s for n, s in CX.right_shapes(st).items() if n not in REPL}
        # nut side (+y): box-wrench column r 8 (AF 8 nut, 13 mm ring spanner head ~ r 8) from the nut face outward 40 mm
        acc = {}
        for i, bx in enumerate(CA.BOLT_X):
            y0 = P.GP.SIDE_Y[1] + CA.NUT_M5['h']
            col = L.ocyl([bx, y0 + 0.2, CA.BOLT_Z], [bx, y0 + 40.0, CA.BOLT_Z], 8.0)
            blk = [n for n, s in tool.items() if L.common_vol(col, s) > 0.01] + [n for n, d in parts.items() if not n.startswith(('nut_m5_stop', 'm5x60')) and L.common_vol(col, d['shape']) > 0.01]
            # hex key 4 mm column from the head side (-y foot face) : straight
            acc['nut_%d_wrench_column_r8_blocked_by' % i] = blk
        # driver (4 mm hex key) at the heads in the foot counterbores: straight column r3 from the relieved foot face outward 60 mm
        for i, bx in enumerate(CA.BOLT_X):
            col = L.ocyl([bx, -(P.GP.SIDE_Y[1] + 10.0 - 1.5) - 0.2, CA.BOLT_Z], [bx, -(P.GP.SIDE_Y[1] + 10.0 - 1.5) - 60.0, CA.BOLT_Z], 3.0)
            blk = [n for n, s in tool.items() if L.common_vol(col, s) > 0.01] + [n for n, d in parts.items() if not n.startswith(('nut_m5_stop', 'm5x60')) and L.common_vol(col, d['shape']) > 0.01]
            acc['key_%d_straight_blocked_by' % i] = blk
        # stop crossbar to the closed pads (stock geometry, the module does not touch the crossbar)
        dist = {}
        for pad in ('pad_left', 'pad_right', 'finger_left', 'finger_right'):
            dist['top_stop~' + pad] = round(M.occ_dist(tool['top_stop'], tool[pad]), 3)
        # the module parts that are within 12 mm of any pad / finger / jaw
        near = []
        for n, d in parts.items():
            for t in ('pad_left', 'pad_right', 'finger_left', 'finger_right', 'smc_jaw_left', 'smc_jaw_right'):
                g = M.bbox_gap(d['shape'], tool[t])
                if g < 12.0:
                    near.append((n, t, round(M.occ_dist(d['shape'], tool[t]), 2)))
        res[st] = dict(access=acc, stop_to_pads_fingers_mm=dist, module_parts_within_12mm_of_pads_fingers_jaws=near)
        print(st, json.dumps(res[st], indent=1)[:1800], flush=True)
    json.dump(res, open(os.path.join(HERE, 'data', 'right_checks.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
