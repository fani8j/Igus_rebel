#!/usr/bin/env python3
"""Markdown tables from tests/results/tool_variant_regression_<label>[_capN].json: committed vs reference-URDF (v5) vs variant, per target.
  python3 tools/summarize_tool_regression.py v6"""
import json
import math
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent / 'tests' / 'results'
label = sys.argv[1]
RULES = ['left.tool_neighbours', 'left.tool_cabinet', 'left.robot_stand', 'right.robot_stand', 'left.arm_cabinet', 'left.arm_blocks', 'right.arm_blocks', 'left.arm_arm', 'right.arm_arm', 'left.tool_tool']
LIM = {'tool_neighbours': 3.0, 'tool_cabinet': None, 'arm_cabinet': 15.0, 'arm_blocks': 15.0, 'arm_carton': 15.0, 'robot_amr': 15.0, 'robot_stand': 15.0, 'arm_arm': 15.0, 'tool_tool': 10.0}
for fn in (R / f'tool_variant_regression_{label}.json', R / f'tool_variant_regression_{label}_cap8000.json'):
    if not fn.exists():
        continue
    d = json.load(open(fn))
    by = {}
    for r in d['results']:
        by.setdefault(r['target'], {})[r['tag']] = r
    print(f'\n### {fn.name} (collision sample cap {d.get("cap", 1500)})\n')
    print('| target | pass v5 / ' + label + ' | joint margin deg: committed / v5 run / ' + label + ' | stage variant | ' + ' | '.join(RULES) + ' (mm: committed / v5 run / ' + label + ') | min over all rules: v5 -> ' + label + ' (rule) |')
    print('|' + '---|' * (5 + len(RULES)))
    for t, v in by.items():
        a, b = v['v5'], v[label]
        c = a['committed']
        jm = lambda x: math.degrees(x)
        cells = []
        for k in RULES:
            cells.append('%s / %s / %s' % (c['clearance_mm'].get(k, '-'), a['clearance_mm'].get(k, '-') if a['ok'] else '-', b['clearance_mm'].get(k, '-') if b['ok'] else '-'))
        mins = {}
        for tag, x in (('v5', a), (label, b)):
            if x['ok']:
                slack = {k: x['clearance_mm'][k] - (LIM.get(k.split('.')[1]) or 0) for k in x['clearance_mm'] if LIM.get(k.split('.')[1])}
                kk = min(slack, key=slack.get)
                mins[tag] = '%s mm over limit (%s)' % (round(slack[kk], 1), kk)
        print(f'| {t} | {a["ok"]} / {b["ok"]} | {jm(c["joint_margin_rad"]):.2f} / {jm(a["joint_margin_rad"]):.2f} / {jm(b["joint_margin_rad"]):.2f} | {a["stage_variant"]} / {b["stage_variant"]} | ' + ' | '.join(cells) + f' | {mins.get("v5")} -> {mins.get(label)} |')
