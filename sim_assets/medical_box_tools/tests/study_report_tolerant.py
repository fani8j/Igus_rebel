"""Builds tests/results/sim_parallel_tolerant.{md,json}: tolerance-first variant W of the parallel T2 plan vs plan F.  NEW file.   python3 tests/study_report_tolerant.py"""
import json
from pathlib import Path
import study_report_parallel as sp

RES, PLANS = sp.RES, sp.PLANS
F = 'fast_v_pull0.065_v_ext0.1_pull_slow_mm30'
W = 'tol_straddle_m0.014'
VARS = [(F, 'F: 3.5 mm per side, descends during the pull'), (W, 'W: 14 mm per side, final descent after the pull (pull 65, extract 100)'), (W + '_close_mid_m0.0035', 'W two-stage close (fast to 3.5 mm per side, then push)'),
        (W + '_v_pull0.05_pull_slow_mm0_v_ext0.05', 'W at the validated 50 mm/s pull / extract'), ('tol_straddle_m0.020', 'W gap scan: 20 mm per side (full stroke)'), ('tol_straddle_m0.016', 'W gap scan: 16 mm per side'),
        ('tol_straddle_m0.012', 'W gap scan: 12 mm per side'), ('tol_straddle_m0.010', 'W gap scan: 10 mm per side'), ('tol_straddle_m0.008', 'W gap scan: 8 mm per side')]


def kin_rows(fn):
    out = []
    for l in open(fn):
        try:
            c = json.loads(l)
        except Exception:
            continue
        fv = c['first_violation']
        out.append([c['lat_mm'], c['depth_mm'], f"{c['yaw_deg']} ({c['yaw_about']})" if c['yaw_deg'] else 0, c['height_mm'], 'PASS' if c['rule_pass'] else 'FAIL', f"{fv[1]} {fv[2]} mm ({c['first_step']})" if fv else '-',
                    ','.join(c['in_contact']) or 'no'])
    return out


def main():
    LOGD = Path('/media/farhan/My Passport/igus_nvidia/scratch_usd/sim_studies_20261113_logs')
    L = ['# Tolerance-first variant W of the parallel T2 pick (Isaac Sim 5.1 + dense kinematic check, simulation only)', '', '## Verdict', '', sp.verdict('sim_parallel_tolerant'), '']
    rows, res = [], {}
    for name, alias in VARS:
        p = json.load(open(PLANS / f'topdown_T2_v7_single130_parallel_{name}.json'))
        fp = RES / (f'sim_parallel_{name}.json' if name == F else f'sim_parallel_{name}_nom.json')
        r = json.load(open(fp))['runs'][0] if fp.exists() else None
        gap = 2 * p['params'].get('straddle_m', 0.0035) * 1000 / 2
        rows.append([alias, f"{p['params'].get('straddle_m', 0.0035) * 1000:.1f}", sp.fmt(p['times']['t_lift_end'], 2), sp.fmt(p['times']['t_left_home'], 2), 'PASS' if r and r['success'] else ('FAIL' if r else 'not run (plan + dense check only)'),
                     p['recheck']['n_violations']])
        res[name] = dict(plan_cycle=p['times']['t_lift_end'], isaac=bool(r))
    L += ['## Plans (dense two-arm check clean for every row: 0 violations at 10 ms)', '', sp.table(['variant', 'finger margin per side mm', 'cycle: lifted 50 mm [s]', 'left arm home [s]', 'Isaac nominal', 'dense-check violations'], rows), '']
    pw = json.load(open(PLANS / f'topdown_T2_v7_single130_parallel_{W}.json'))
    rows_g, dwell = sp.gantt(pw)
    L += ['## Timeline of W (nominal, one clock)', '', sp.table(['start [s]', 'who', 'segment', 'end [s]', 'duration [s]', 'tool speed [mm/s]'], rows_g), '', sp.table(['where', 'what', 'seconds', 'note'], dwell), '',
          'Key times: ' + ', '.join(f'{k[2:]} {v:.2f}' for k, v in pw['times'].items() if k.startswith('t_')) + ' (s).', '']
    L += ['## Comparison F vs W', '', sp.verdict('sim_parallel_tolerant_table'), '']
    head = ['lat mm', 'depth mm', 'yaw deg (about)', 'height mm', 'rules', 'first violation', 'contact']
    kw = LOGD / 'studyW_kin.log'
    kf = LOGD / 'studyW_kin_F.log'
    if kw.exists():
        L += ['## Kinematic dense check, W (pure rules, 20 ms)', '', sp.table(head, kin_rows(kw)), '']
    if kf.exists():
        L += ['## Kinematic dense check, F (same cases)', '', sp.table(head, kin_rows(kf)), '']
    isa = sp.isaac_pose_rows(W, 'W 14 mm / side') + sp.isaac_pose_rows(W + '_close_mid_m0.0035', 'W two-stage')
    if isa:
        L += ['## Isaac boundary cases for W', '', sp.table(['plan', 'case', 'result', 'failing steps', 'press travel mm', 'net pull mm', 'pad tension N', 'carton', 'finger-carton contacts before clamp', 'unexpected contacts'],
                                                         [[r['gap'], r['label'], 'PASS' if r['success'] else 'FAIL', ', '.join(r['failed_steps']) or '-', r['press_travel_mm'], r['net_pull_mm'], r['pad_tension'], r['carton'], r['gripper_carton_contacts_before_clamp'], r['contacts']] for r in isa]), '']
    L += ['## Mismatches / caveats', '', sp.verdict('sim_parallel_tolerant_caveats'), '']
    (RES / 'sim_parallel_tolerant.md').write_text('\n'.join(L))
    json.dump(dict(variants=res, isaac=isa), open(RES / 'sim_parallel_tolerant.json', 'w'), indent=1, default=float)
    print('wrote sim_parallel_tolerant.md')


if __name__ == '__main__':
    main()
