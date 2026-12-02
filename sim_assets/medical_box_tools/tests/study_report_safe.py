"""Builds tests/results/sim_parallel_safe.{json,md}: safe-speed profile S (and comparison S60) of the parallel T2 pick.  NEW file, plain Python 3 (no Isaac).
  python3 tests/study_report_safe.py
Reads the Isaac result files sim_parallel_safe_cam_*.json, the plans data/plans/*parallel_safe_cam_*.json and the kinematic camera-correction results sim_safe_kin_*.json.
"""
import json
from pathlib import Path

import study_report_parallel as rp

HERE = Path(__file__).resolve().parent
RES, PLANS, VID = rp.RES, rp.PLANS, rp.VID
fmt, table = rp.fmt, rp.table
PRE = 'topdown_T2_v7_single130_parallel_'
ORDER = ['1_press', '2_vacuum', '3_pull', '4a_approach', '4b_clamp', '5_release_after_clamp', '6_extract', '7_lift50', '8_left_home']

# (label, plan stem, result stem, kin file/label, note)
RUNS = [
    ('S attempt 1 (v_ext 50 mm/s, descent could start 0.1 s before the pull): SUPERSEDED', 'safe_cam_S_nom', 'safe_cam_S_nom', 'sim_safe_kin_S.json', 'nom'),
    ('S nominal (final: v_ext 40 mm/s, descent after pull start)', 'safe_cam_S2_nom', 'safe_cam_S2_nom', 'sim_safe_kin_S_v2.json', 'nom'),
    ('S, lateral 6 mm corrected (lat6)', 'safe_cam_S2_lat6', 'safe_cam_S2_lat6', 'sim_safe_kin_S_v2.json', 'lat6'),
    ('S60 nominal (S with joint transits 0.6 / 0.6) = OPERATING PLAN', 'safe_cam_S60v2_nom', 'safe_cam_S60v2_nom', 'sim_safe_kin_S60_v2.json', 'nom'),
]


def load(stem):
    f = RES / f'sim_parallel_{stem}.json'
    return json.load(open(f))['runs'][0] if f.exists() else None


def kin_row(f, label):
    d = json.load(open(RES / f))
    return next(r for r in d['rows'] if r['label'] == label)


def main():
    F_plan = json.load(open(PLANS / f'{PRE}fast_v_pull0.065_v_ext0.1_pull_slow_mm30.json'))
    F_res = json.load(open(RES / 'sim_parallel_fast_v_pull0.065_v_ext0.1_pull_slow_mm30_final.json'))['runs'][0]
    entries = [('F (reference, simulation-only fast plan, no camera stop)', F_plan, F_res, None)]
    for lab, pst, rst, kf, kl in RUNS:
        entries.append((lab, json.load(open(PLANS / f'{PRE}{pst}.json')), load(rst), kin_row(kf, kl)))
    res = dict(study='parallel_safe', runs={})
    L = ['# Safe-speed parallel T2 pick (profile S, comparison S60; Isaac Sim 5.1 + dense two-arm check, simulation only)', '', '## Verdict', '', '**operator 2026-11-20: target 30 s, S60 = operating plan** (S = more-margin alternative, F = simulation-only reference).', '', rp.verdict('sim_parallel_safe'), '']
    rows = []
    for lab, p, r, k in entries:
        T = p['times']
        trk = r['arm_joint_tracking_error_by_segment_rad'] if r else {}
        above = [f'{a} {v:.3f}' for a, v in sorted(trk.items(), key=lambda x: -x[1]) if v >= 0.05]
        s3 = r['steps'].get('3_pull', {}) if r else {}
        rows.append([lab, fmt(T['t_lift_end'], 1), fmt(T['t_left_home'], 1), fmt(r['timeline_meas']['cycle_sim_s'], 1) if r else '-', ('PASS' if r['success'] else 'FAIL') if r else 'not run', fmt(r['neighbour_max_disp_mm'], 2) if r else '-',
                     fmt(s3.get('monitor_max_pad_tension_N')), fmt(r['arm_joint_tracking_error_max_rad'], 3) if r else '-', ('NO: ' + ', '.join(above)) if above else 'yes', fmt(r.get('arm_effort_ratio_max'), 2) if r else '-',
                     p['recheck']['n_violations'], fmt(k['min_clearance_mm']['X.arm_arm'], 1) if k else '-'])
        res['runs'][lab] = dict(plan=p['params'], times=T, isaac=r, kin=k)
    L += ['## Variants (plan = dense synchronous check, Isaac = physics)', '',
          table(['variant', 'plan: carton lifted 50 mm [s]', 'plan: left arm home [s]', 'Isaac: lifted [s]', 'Isaac result', 'neighbour max displacement mm (limit 3)', 'max pad tension N (2x margin 2.9)', 'max joint tracking error rad',
                 'every segment < 0.05 rad', 'max effort / drive limit', 'dense-check violations', 'min arm-arm raw clearance mm (rule 15)'], rows), '',
          'Cycle time = both arms at home (t = 0) until the 50 mm lift of the clamped carton has finished. For S the cycle includes the 0.6 s camera capture stop; F has none.', '']
    # S parameters
    pS = entries[2][1]
    L += ['## Profile S parameters (final)', '', '`' + json.dumps({k: v for k, v in pS['params'].items()}) + '`', '',
          'Beyond the operator profile: `v_ext` 0.05 -> 0.04 m/s (attempt 1: right R4 extract tracking 0.0505 rad), `desc_off` >= 0 (right descent starts only after the left pull has started; attempt 1 had -0.1 s).', '']
    # timeline of S
    rows_g, dwell = rp.gantt(pS)
    L += ['## Plan S timeline (nominal camera case, one clock)', '', table(['start [s]', 'who', 'segment', 'end [s]', 'duration [s]', 'tool speed [mm/s]'], rows_g), '',
          '### Dwells / gates (S)', '', table(['where', 'what', 'seconds', 'note'], [[a, b, fmt(c, 2), d.replace('>= 0.5 s', '>= %.1f s' % pS['params']['gate']).replace('>= 0.3 s', '>= %.1f s' % pS['params']['clamp_confirm'])] for a, b, c, d in dwell] + [['capture', 'camera stop at the end of L0', pS['params']['capture_s'], 'left arm waits, right arm keeps moving']]), '']
    L += ['Key times: ' + ', '.join(f'{k[2:]} {v:.2f}' for k, v in pS['times'].items() if k.startswith('t_')) + ' (s).', '']
    # Isaac steps and tracking for each run
    for lab, p, r, k in entries[2:]:
        if not r:
            continue
        L += [f'## Isaac: {lab}', '', table(['step', 'result', 'values'], [[a, 'OK' if v.get('ok', True) else 'FAIL', '; '.join(f'{x} {fmt(y, 3) if isinstance(y, float) else y}' for x, y in v.items() if x != 'ok')] for a, v in r['steps'].items()]), '',
              f"* success **{r['success']}**, unexpected contacts `{r['unexpected_contacts']}`, neighbour max displacement {fmt(r['neighbour_max_disp_mm'], 3)} mm, carton max rotation {fmt(r['carton_max_rotation_deg'], 2)} deg, perturb `{r.get('perturb')}`",
              f"* min clearance (sim hull points) mm: `{ {a: (round(b, 1) if b is not None else None) for a, b in r['min_clearance_mm'].items()} }`",
              '', 'Tracking error per segment (rad; criterion < 0.05):', '', table(['arm : segment', 'max joint tracking error rad', 'effort / drive limit', '< 0.05'],
                  [[a, fmt(v, 3), fmt(r.get('arm_effort_ratio_by_segment', {}).get(a), 2), 'yes' if v < 0.05 else 'NO'] for a, v in sorted(r['arm_joint_tracking_error_by_segment_rad'].items(), key=lambda x: -x[1])]), '']
        if r.get('videos'):
            L += ['Videos: ' + ', '.join(f'`{v}`' for v in r['videos'].values()), '']
    # min clearances of the dense check
    L += ['## Minimum clearances of the dense synchronous check (S nominal, 10 ms samples, +3 mm margins on arm-arm / tool-tool / left-tool-carton)', '',
          table(['rule', 'min slack mm over the rule', 'at t [s]', 'left segment', 'right segment'], [[a, v['slack_mm'], v['t'], v['left'], v['right']] for a, v in pS['recheck']['min_slack_mm_by_rule'].items()]), '']
    L += ['## Mismatches / caveats', '', rp.verdict('sim_parallel_safe_caveats'), '', '## Reproduce', '', '```', 'cd sim_assets/medical_box_tools',
          "nice -n 19 python3 tools/export_plan_topdown_t2_parallel.py --desc-off-min 0.0 --variants 'safe_S@v_ext=0.04,safe_S60@v_ext=0.04'",
          'nice -n 19 python3 tests/study_camera_correction.py --capture-dir <camera_capture_20261113/all> --cases-file cases_S.json --out sim_safe_kin_S_v2.json --plan topdown_T2_v7_single130_parallel_safe_S_v_ext0.04.json --plan-prefix safe_cam_S2_ --write-plans nom,lat6',
          'nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_parallel_preseat.py --plan topdown_T2_v7_single130_parallel_safe_cam_S2_nom.json --record   # lat6: --plan ..._S2_lat6.json --perturb 6,0,0,0', 'python3 tests/study_report_safe.py', '```', '']
    json.dump(res, open(RES / 'sim_parallel_safe.json', 'w'), indent=1, default=float)
    (RES / 'sim_parallel_safe.md').write_text('\n'.join(L))
    print('wrote sim_parallel_safe.md')


if __name__ == '__main__':
    main()
