#!/usr/bin/env python3
"""Compare two tests/results/cabinet_grasp_robot_*.json files target by target (committed vs a tool variant) -> markdown on stdout and, with --out, a json with every leaf diff.
  python3 tests/compare_robot_runs.py cabinet_grasp_robot_front.json cabinet_grasp_robot_front_v6.json [--out tests/results/compare_front_v6.json]"""
import argparse
import json
import math
from pathlib import Path

R = Path(__file__).resolve().parent / 'results'


def leaves(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f'{p}/{k}')
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f'{p}[{i}]')
    else:
        yield p, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--out', default='')
    x = ap.parse_args()
    A, B = json.load(open(R / x.a)), json.load(open(R / x.b))
    ra = {r['target']: r for r in A['runs']}
    rb = {r['target']: r for r in B['runs']}
    out, rows = {}, []
    KEYS = [('press push-back mm', 'steps/1_press/carton_pushed_back_mm'), ('pull net mm', 'steps/3_pull/carton_net_disp_from_rest_mm'), ('pad tension max N', 'steps/3_pull/monitor_max_pad_tension_N'),
            ('nb disp mm', 'neighbour_max_disp_mm'), ('nb tilt deg', 'neighbour_max_tilt_deg'), ('clamp shift mm', 'steps/4b_clamp/carton_shift_during_close_mm'), ('extract slip mm', 'steps/6_extract/slip_mm'),
            ('lift rise mm', 'steps/7_lift50/carton_rise_mm'), ('carton rot deg', 'carton_max_rotation_deg'), ('arm joint err max mrad', 'arm_joint_tracking_error_max_rad'),
            ('effort ratio', 'arm_effort_ratio_max'), ('min clr SX.neighbours mm', 'min_clearance_mm/SX.neighbours'), ('min clr GR.neighbours mm', 'min_clearance_mm/GR.neighbours')]

    def get(r, path):
        o = r
        for k in path.split('/'):
            o = o.get(k) if isinstance(o, dict) else None
            if o is None:
                return None
        return o
    md = ['| target | success (committed / v6) | ' + ' | '.join(k for k, _ in KEYS) + ' |', '|' + '---|' * (len(KEYS) + 2)]
    for t in ra:
        a, b = ra[t], rb.get(t)
        if b is None:
            md.append(f'| {t} | {a.get("success")} / MISSING |' + ' |' * len(KEYS))
            continue
        la, lb = dict(leaves(a)), dict(leaves(b))
        diffs = []
        for k in sorted(set(la) | set(lb)):
            va, vb = la.get(k), lb.get(k)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
                d = vb - va
                if abs(d) > 0:
                    diffs.append((k, va, vb, d, abs(d) / max(abs(va), abs(vb), 1e-12)))
            elif va != vb:
                diffs.append((k, va, vb, None, None))
        out[t] = dict(success=[a.get('success'), b.get('success')], n_leaves=len(la), n_diff=len(diffs), max_rel_diff=max([d[4] for d in diffs if d[4] is not None], default=0.0),
                      diffs=[dict(path=k, committed=va, v6=vb, diff=d, rel=rel) for k, va, vb, d, rel in sorted(diffs, key=lambda z: -(z[4] if z[4] is not None else 9))[:60]])
        cells = []
        for _, pth in KEYS:
            va, vb = get(a, pth), get(b, pth)
            sc = 1000.0 if pth == 'arm_joint_err_max_rad' or pth.endswith('tracking_error_max_rad') else 1.0
            cells.append('-' if va is None or vb is None else ('%.3g / %.3g' % (va * sc, vb * sc)))
        md.append(f'| {t} | {a.get("success")} / {b.get("success")} | ' + ' | '.join(cells) + ' |')
    print('\n'.join(md))
    for t, o in out.items():
        print(f'{t}: {o["n_diff"]} of {o["n_leaves"]} leaves differ, max relative diff {o["max_rel_diff"]:.3g}; success {o["success"]}')
    if x.out:
        Path(x.out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
