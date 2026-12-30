#!/usr/bin/env python3
"""Choose the scan poses (1 or 2 per shelf level) from the candidates of tools/scan_pose_search.py and the visiting order that minimises the scan time (simulation only).  NEW script, CPU only.

  python3 tools/scan_pose_select.py --cands s3.json[,more.json] --out tests/results/scan_pick/scan_design.json

Per level: every carton spine must be covered (tools/scan_geometry.py rules) by the union of the chosen poses; 1 pose if one candidate covers everything, else the best pair.
Order / poses: dynamic programme over the level order (given orders), cost of a hop = max(lift move time, arm joint move time) + capture dwell; start = home at the pick lift, end = the stage pose of the pick (L0 goal) at the pick lift.
"""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scan_pick_lib as sl  # noqa: E402
import scan_geometry as sg  # noqa: E402

VJ = 0.6 * 0.785
DWELL = 0.6


def arm_time(dq):
    d = float(np.max(np.abs(dq)))
    return 0.0 if d < 1e-6 else 2.0 * math.sqrt(d / (0.6 * 5.24)) if d < VJ ** 2 / (0.6 * 5.24) else d / VJ + VJ / (0.6 * 5.24)


def hop_time(a, b):
    return max(sl.lift_T(b['lift'] - a['lift']), arm_time(np.asarray(b['q']) - np.asarray(a['q'])))


def level_options(cands, n, top=15, pair_top=8):
    """list of options = tuple of 1 or 2 candidates covering all n cartons"""
    allset = frozenset(range(n))
    singles = [c for c in cands if frozenset(c['ok_set']) == allset]
    if singles:
        singles.sort(key=lambda c: -c['slack_mm'])
        return [(c,) for c in singles[:top]], 1
    cs = sorted(cands, key=lambda c: -c['slack_mm'])[:300]
    opts = []
    for a, b in itertools.combinations(cs, 2):
        if frozenset(a['ok_set']) | frozenset(b['ok_set']) == allset:
            d = float(np.abs(np.asarray(a['q']) - np.asarray(b['q'])).max())
            opts.append((d - 0.02 * min(a['slack_mm'], b['slack_mm']), a, b))
    opts.sort(key=lambda o: o[0])
    if not opts:                                                          # greedy cover with up to 5 poses (low shelves: image roll / close range)
        uncovered, chosen = set(allset), []
        pool = sorted(cands, key=lambda c: -c['slack_mm'])[:3000]
        while uncovered and len(chosen) < 5:
            b = max(pool, key=lambda c: len(uncovered & set(c['ok_set'])) + 0.001 * c['slack_mm'])
            if not uncovered & set(b['ok_set']):
                break
            chosen.append(b)
            uncovered -= set(b['ok_set'])
        print('   greedy cover:', len(chosen), 'poses, uncovered cartons', len(uncovered))
        chosen.sort(key=lambda c: c['xc'])
        return [tuple(chosen)], len(chosen)
    return [(o[1], o[2]) if o[1]['xc'] < o[2]['xc'] else (o[2], o[1]) for o in opts[:pair_top * 4]], 2


def best_sequence(opts, order, start, end):
    """Viterbi over levels in `order`: each level option (1 or 2 poses, visited in either direction).  returns (time, poses, per-level option list)"""
    layers = []
    for lv in order:
        L = []
        for o in opts[lv]:
            L.append(o)
            if len(o) >= 2:
                L.append(tuple(reversed(o)))
        layers.append(L)
    prev = [(0.0, None, start)]                      # (time, backpointer index, last pose)
    back = []
    for L in layers:
        cur, bp = [], []
        for o in L:
            inner = sum(hop_time(o[j], o[j + 1]) + DWELL for j in range(len(o) - 1))
            cand = [(t + hop_time(pe, o[0]) + DWELL + inner, i) for i, (t, _, pe) in enumerate(prev)]
            bt, bi = min(cand)
            cur.append((bt, bi, o[-1]))
            bp.append(bi)
        back.append(bp)
        prev = cur
    tot = [(t + hop_time(pe, end), i) for i, (t, _, pe) in enumerate(prev)]
    bt, bi = min(tot)
    seq = []
    for k in range(len(layers) - 1, -1, -1):
        seq.append(layers[k][bi])
        bi = back[k][bi]
    seq = seq[::-1]
    return bt, [p for o in seq for p in o], seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cands', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-slack-mm', type=float, default=8.0)
    ap.add_argument('--orders', default='', help="semicolon list of level orders, e.g. '6,5,4,3,1,2;1,2,3,4,5,6' (default: all orders that end on level 1 or 2, ascending-then-descending patterns)")
    a = ap.parse_args()
    cands = []
    for f in a.cands.split(','):
        cands += json.load(open(f))['cands']
    lev = sg.levels()
    pick = json.load(open(sl.PLAN_D))
    q_stage = np.array(next(s for s in pick['arms']['left'] if s['name'].startswith('L0 '))['q'][-1])
    start = dict(q=[0.0] * 6, lift=pick['lift'][0])
    end = dict(q=q_stage.tolist(), lift=pick['lift'][0])
    opts, npose = {}, {}
    for lv in range(1, 7):
        n_c = len(lev[lv]['cartons'])
        for thr in sorted({a.min_slack_mm, 10.0, 6.0, 5.0}, reverse=True):      # relax the static clearance margin only where the coverage needs it
            if thr > a.min_slack_mm:
                continue
            cl = [c for c in cands if c['level'] == lv and c['slack_mm'] >= thr]
            print('level', lv, 'candidates with static slack >=', thr, 'mm:', len(cl), 'of', sum(c['level'] == lv for c in cands))
            if not cl:
                continue
            o_, n_ = level_options(cl, n_c)
            if o_ and all(len(set().union(*[set(c['ok_set']) for c in o]) ) == n_c for o in o_):
                opts[lv], npose[lv] = o_, n_
                print('   poses per level', n_, 'options', len(o_), 'slack threshold used', thr)
                break
        if lv not in opts and cl:
            opts[lv], npose[lv] = o_, n_
            print('   level', lv, 'NOT fully covered; best effort with', n_, 'poses')
    missing = [lv for lv in range(1, 7) if lv not in opts or not opts[lv]]
    if missing:
        print('NO covering option for levels', missing, '-> dropped from the scan (reported as not scannable)')
    if a.orders:
        orders = [[int(x) for x in o.split(',')] for o in a.orders.split(';')]
    else:
        orders = [[6, 5, 4, 3, 1, 2], [6, 5, 4, 3, 2, 1], [6, 5, 4, 3, 2], [1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6], [6, 5, 4, 3, 2]]
    orders = [[l for l in o if l not in missing] for o in orders]
    res = []
    for o in orders:
        t, poses, seq = best_sequence(opts, o, start, end)
        res.append((t, o, poses))
    res.sort(key=lambda r: r[0])
    for t, o, poses in res[:5]:
        print('order', o, 'proxy time', round(t, 1), 's, poses', len(poses))
    t, o, poses = res[0]
    out = dict(not_scannable=missing, order=o, proxy_time_s=t, poses=[], start=start, end=end, criteria=dict(depth_range=sg.DEPTH_RANGE, border_px=sg.BORDER_PX, px_per_mm=sg.PX_PER_MM, K=sg.K.tolist(), size=sg.SIZE))
    for i, p in enumerate(poses):
        out['poses'].append(dict(p, idx=i))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
