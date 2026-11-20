"""Builds tests/results/sim_parallel_preseat.{json,md} (Study A) and sim_pose_error.{json,md} (Study C) from the raw result files.  NEW file, plain Python 3 (no Isaac).
  python3 tests/study_report_parallel.py parallel --runs cons,mid,fast[,...] --best fast
  python3 tests/study_report_parallel.py pose --plan <variant>
The verdict paragraphs are read from tests/results/sim_parallel_preseat_verdict.txt / sim_pose_error_verdict.txt (written by hand after reading the tables) and inserted verbatim.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
PLANS = HERE.parent / 'data' / 'plans'
VID = '/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/sim_studies_20261113'


def verdict(name):
    p = RES / f'{name}_verdict.txt'
    return p.read_text().strip() if p.exists() else '(verdict not written yet)'


def table(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] * len(head)) + '|'] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])


def fmt(v, n=2):
    return 'n/a' if v is None else (f'{v:.{n}f}' if isinstance(v, float) else str(v))


ALIAS = {'cons': 'cons: sequential-plan speeds, arms in parallel', 'mid': 'mid: joint transits 80 %, pull / extract 80 mm/s', 'fast': 'fast: joint transits 100 %, pull / extract 100 mm/s',
         'fast_v_pull0.05_v_ext0.05': 'transits 100 %, pull / extract 50 mm/s', 'fast_v_pull0.065_v_ext0.065': 'transits 100 %, pull / extract 65 mm/s',
         'fast_v_pull0.065_v_ext0.1_v_desc_fast0.1': 'B: transits 100 %, pull 65, extract 100, descent 100 mm/s', 'fast_v_pull0.08_v_ext0.1_v_desc_fast0.1_pull_slow_mm30': 'C: pull 80 (first 30 mm at 50), extract 100',
         'fast_v_pull0.05_v_ext0.1': 'transits 100 %, pull 50, extract 100', 'fast_v_pull0.065_v_ext0.1_pull_slow_mm30': 'F (best): transits 100 %, pull 65 (first 30 mm at 50), extract 100',
         'fast_v_pull0.065_v_ext0.1_pull_slow_mm30_straddle_m0.0065': 'F with a wider straddle gap (6.5 mm per side)'}


def step_cells(run):
    S = run['steps']
    out = []
    for k in ('1_press', '2_vacuum', '3_pull', '4a_approach', '4b_clamp', '5_release_after_clamp', '6_extract', '7_lift50', '8_left_home'):
        out.append('OK' if S.get(k, {}).get('ok', None) else ('FAIL' if k in S else '-'))
    return out


def gantt(plan):
    rows = []
    T = plan['times']
    for r in plan['timeline_table']:
        rows.append((r['start'], r['arm'], r['name'], fmt(r['end']) if r['end'] is not None else '-', fmt(r['duration']) if r['duration'] is not None else '-', fmt(r['tool_speed_mm_s'], 0) if r.get('tool_speed_mm_s') else '-'))
    rows.sort(key=lambda x: (x[0], x[1]))
    dwell = [('press -> pull', 'vacuum gate', plan['params'].get('gate', 0.5), 'press at %.2f s, pull at %.2f s (>= 0.5 s)' % (T['t_press'], T['t_pull'])),
             ('pull end -> clamp start', 'settle', plan['params'].get('pull_settle', 0.15), ''),
             ('clamp start -> force confirmed', 'finger push 10 mm/s + force build-up (plan %.2f s)' % plan['params'].get('clamp_force_s', 1.05), plan['params'].get('clamp_force_s', 1.05), 'the Isaac run gates on the measured finger force >= 20 N'),
             ('clamp confirm', 'dwell', plan['params'].get('clamp_confirm', 0.3), '>= 0.3 s'),
             ('vent -> retract/extract', 'vent dwell', plan['params'].get('vent_dwell', 0.3), 'suction off, nothing moves'),
             ('extract end -> lift', 'settle', plan['params'].get('lift_settle', 0.2), '')]
    return rows, dwell


def report_parallel(runs, best):
    ex = json.load(open(RES / 'sim_parallel_plan_export.json'))
    geo = json.load(open(RES / 'sim_straddle_gate_geometry.json')) if (RES / 'sim_straddle_gate_geometry.json').exists() else None
    res = dict(study='parallel_preseat', runs={})
    L = ['# Study A: parallel pre-seat of the right gripper while the left suction arm approaches, presses and pulls (Isaac Sim 5.1 + kinematic dense two-arm check, simulation only)', '',
         '## Verdict', '', verdict('sim_parallel_preseat'), '']
    # ---------------------------------------------------------------- variants table
    rows = []
    for name in runs:
        p = json.load(open(PLANS / f'topdown_T2_v7_single130_parallel_{name}.json'))
        f = RES / f'sim_parallel_{name}.json'
        r = json.load(open(f))['runs'][0] if f.exists() else None
        T = p['times']
        trk = r['arm_joint_tracking_error_by_segment_rad'] if r else {}
        worst_seg = max(trk, key=trk.get) if trk else None
        flags = [k for k, v in trk.items() if v > 0.05]
        eff = r.get('arm_effort_ratio_max') if r else None
        s3 = r['steps'].get('3_pull', {}) if r else {}
        rows.append([ALIAS.get(name, name), fmt(T['t_lift_end'], 1), fmt(T['t_left_home'], 1), fmt(r['timeline_meas']['cycle_sim_s'], 1) if r else '-', 'PASS' if r and r['success'] else ('FAIL' if r else 'not run'),
                     fmt(s3.get('monitor_max_pad_tension_N')), fmt(r['arm_joint_tracking_error_max_rad'], 3) if r else '-', ', '.join(flags) if flags else 'none', fmt(eff, 2), p['recheck']['n_violations']])
        res['runs'][name] = dict(plan=p['params'], times=T, isaac=(r if r else None), plan_recheck_violations=p['recheck']['n_violations'])
    L += ['## Variants (plan = dense synchronous check, Isaac = physics)', '',
          table(['variant (name = suffix of the plan / result file)', 'plan: carton lifted 50 mm [s]', 'plan: left arm home [s]', 'Isaac: lifted incl. clamp-gate wait [s]', 'Isaac result', 'max pad tension [N] (limit 5.8, 2x margin 2.9)', 'max joint tracking error [rad]',
                 'segments above 0.05 rad', 'max effort / drive limit', 'dense-check violations'], rows), '']
    L += ['Cycle time = from both arms at home (t = 0) until the 50 mm lift of the clamped carton has finished (the left arm is still returning home at that moment; "left arm home" is the later time).', '']
    # ---------------------------------------------------------------- the best variant in detail
    p = json.load(open(PLANS / f'topdown_T2_v7_single130_parallel_{best}.json'))
    fb = RES / f'sim_parallel_{best}_final.json'
    fb = fb if fb.exists() else RES / f'sim_parallel_{best}.json'
    r = json.load(open(fb))['runs'][0] if fb.exists() else None
    fv = RES / f'sim_parallel_{best}_video.json'
    if r is not None and fv.exists():
        r['videos'] = json.load(open(fv))['runs'][0].get('videos', {})
    rows_g, dwell = gantt(p)
    L += [f'## Best variant `{best}`: timeline (Gantt-like, one clock)', '', table(['start [s]', 'who', 'segment', 'end [s]', 'duration [s]', 'tool speed [mm/s]'], rows_g), '',
          '### Dwells / gates in the timeline', '', table(['where', 'what', 'seconds', 'note'], dwell), '']
    T = p['times']
    L += ['Key times: ' + ', '.join(f'{k[2:]} {v:.2f}' for k, v in T.items() if k.startswith('t_')) + ' (s).', '']
    if r:
        L += [f'### Isaac result of `{best}`', '', table(['step', 'result', 'values'], [[k, 'OK' if v.get('ok', True) else 'FAIL', '; '.join(f'{a} {fmt(b, 3) if isinstance(b, float) else b}' for a, b in v.items() if a != 'ok')] for k, v in r['steps'].items()]), '']
        L += [f"* success: **{r['success']}**, unexpected contacts: `{r['unexpected_contacts']}`; neighbour max displacement {fmt(r['neighbour_max_disp_mm'], 3)} mm, tilt {fmt(r['neighbour_max_tilt_deg'], 3)} deg; carton max rotation {fmt(r['carton_max_rotation_deg'], 2)} deg",
              f"* min clearance (sim hull points) mm: `{ {k: (round(v, 1) if v is not None else None) for k, v in r['min_clearance_mm'].items()} }`",
              '* tracking error per arm / segment (rad): ' + ', '.join(f'{k} {v:.3f}' for k, v in sorted(r['arm_joint_tracking_error_by_segment_rad'].items(), key=lambda x: -x[1]) if v > 0.01),
              '* effort / drive limit per arm / segment (max over joints): ' + ', '.join(f'{k} {v:.2f}' for k, v in sorted(r.get('arm_effort_ratio_by_segment', {}).items(), key=lambda x: -x[1])[:8]),
              '', 'Carton states (CoM, sim time):', '', table(['state', 't [s]', 'y mm', 'z mm', 'tilt about edge deg', 'total rot deg'], [[s['label'], fmt(s['t_sim'], 1), fmt(s['y_mm'], 1), fmt(s['z_mm'], 1), fmt(s['tilt_x_deg'], 2), fmt(s['tilt_total_deg'], 2)] for s in r['carton_states']]), '']
        if r.get('videos'):
            L += ['Videos: ' + ', '.join(f'`{v}`' for v in r['videos'].values()), '']
    # ---------------------------------------------------------------- waiting height / clearances
    L += ['## Pre-seat height and dense two-arm clearances', '', 'Static arm-arm clearance (mm, rule 15 mm) between the left arm at every sample of its approach (L1) / pull (L3) and the right arm waiting at pre70 + up (up = vertical rise above the pre pose, which is 70 mm above the grasp pose along the tool axis):', '',
          table(['up mm', 'L1 approach', 'L3 pull'], [[u, v['L1'], v['L3']] for u, v in ex['waiting_height_static_arm_arm_mm'].items()]), '',
          'So the right gripper cannot wait at the pre pose (7.4 mm < 15 mm) or lower: the lowest waiting pose that keeps arm-arm >= 15 mm (+ 3 mm synchronisation margin = 18 mm) is **25 mm above the pre pose** (95 mm along the tool axis / ~82 mm of straight-line descent to the grasp pose). '
          'A pre-seat AT the grasp pose (fingers straddling the carton from the start) is excluded by the same rule: left tool / arm vs right gripper 6.6 mm / 4.4 mm during the left approach.', '']
    pj = json.load(open(PLANS / f'topdown_T2_v7_single130_parallel_{best}.json'))
    L += ['Minimum clearances of the dense synchronous check (10 ms samples, all pairwise rules, both arms moving; margin +3 mm on arm-arm / tool-tool / left-tool-carton): ', '',
          table(['rule', 'min slack mm over the rule', 'at t [s]', 'left segment', 'right segment'], [[k, v['slack_mm'], v['t'], v['left'], v['right']] for k, v in pj['recheck']['min_slack_mm_by_rule'].items()]), '']
    if geo:
        L += ['## A2 straddle gate: geometry (not run in Isaac)', '', f"Carton T2 {geo['carton']['h'] * 1000:.0f} x {geo['carton']['l'] * 1000:.0f} x {geo['carton']['t'] * 1000:.0f} mm, headroom to the board above {geo['headroom_mm']:.1f} mm, board front edge y = {geo['front_edge_y'] * 1000:.0f} mm, neighbour spines y = {geo['spine_y'] * 1000:.0f} mm, "
              f"open gripper gap {geo['gap_mm']:.0f} mm (3.5 mm per side), stop bar 4 mm above the carton top. For each tilt the TCP is pushed in until the tool is 3 mm from the neighbours / until the board above is >= 15 mm (and >= 1 mm) away:", '',
              table(['tilt deg', 'at 3 mm from the spines: clearance to the board above mm', 'finger front y at board >= 15 mm: stop gap to the spines mm', 'finger front y at board >= 1 mm: stop gap mm'],
                    [[r['tilt_deg'], r.get('at_nb_cabinet_clearance_mm'), (r['cab15'] or {}).get('stop_gap_to_neighbour_spines_mm', 'n/a'), (r['cab1'] or {}).get('stop_gap_to_neighbour_spines_mm', 'n/a')] for r in geo['rows'] if r['roll_deg'] == 0.0]), '']
    L += ['## Study B (right arm holds the neighbours) and A2: not run, geometry', '', verdict('sim_parallel_preseat_b'), '', '## Mismatches / caveats', '', verdict('sim_parallel_preseat_caveats'), '']
    L += ['## Reproduce', '', '```', 'cd sim_assets/medical_box_tools', 'nice -n 19 python3 tools/export_plan_topdown_t2_parallel.py --variants cons,mid,fast   # plans + dense check (~3 min), writes tests/results/sim_parallel_plan_export.json',
          'nice -n 19 python3 tools/straddle_gate_geometry.py', 'nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_parallel_preseat.py --plan topdown_T2_v7_single130_parallel_fast.json --record',
          'python3 tests/study_report_parallel.py parallel --runs cons,mid,fast --best fast', '```', '']
    json.dump(res, open(RES / 'sim_parallel_preseat.json', 'w'), indent=1, default=float)
    (RES / 'sim_parallel_preseat.md').write_text('\n'.join(L))
    print('wrote sim_parallel_preseat.md')


def isaac_pose_rows(stem, gap):
    rows = []
    for fp in sorted(RES.glob(f'sim_parallel_{stem}_*.json')):
        tag = fp.stem[len(f'sim_parallel_{stem}'):]
        if not tag.startswith(('_depth', '_lat', '_yaw', '_h_', '_combo', '_nom', '_final')):
            continue
        r = json.load(open(fp))['runs'][0]
        if 'steps' not in r:
            continue
        S = r['steps']
        order = ['1_press', '2_vacuum', '3_pull', '4a_approach', '4b_clamp', '5_release_after_clamp', '6_extract', '7_lift50', '8_left_home']
        failed = [k for k in order if k in S and not S[k].get('ok', True)]
        pt = r.get('perturb', {})
        rows.append(dict(gap=gap, label=(f"lat {pt.get('lat_mm')} / depth {pt.get('depth_mm')} mm, yaw {pt.get('yaw_deg')} deg{' about ' + pt['yaw_about'] if pt.get('yaw_about') == 'spine' else ''}, height {pt.get('height_mm')} mm" if pt else 'no error (reference)'), perturb=pt, success=r['success'], first_failed=(failed[0] if failed else ('contacts ' + str(r['unexpected_contacts']) if r['unexpected_contacts'] else None)),
                         failed_steps=failed, pad_tension=round(S.get('3_pull', {}).get('monitor_max_pad_tension_N', 0.0), 2), pad_compression_mm=[round(x, 2) for x in S.get('1_press', {}).get('compression_mm', [])], press_travel_mm=round(S.get('1_press', {}).get('travel_past_contact_mm', 0.0), 2), net_pull_mm=round(S.get('3_pull', {}).get('carton_net_disp_from_rest_mm', 0.0), 1),
                         carton='max rotation %.2f deg, neighbours %.2f mm' % (r['carton_max_rotation_deg'], r['neighbour_max_disp_mm']), contacts=r['unexpected_contacts'],
                         gripper_carton_contacts_before_clamp=S.get('4a_approach', {}).get('gripper_carton_contacts_before_clamp'), clamp_gap_error_mm=S.get('4b_clamp', {}).get('gap_error_mm'),
                         carton_shift_approach_mm=S.get('4a_approach', {}).get('carton_shift_mm'), tracking_max=r['arm_joint_tracking_error_max_rad'], min_clear=r['min_clearance_mm']))
    return rows


def report_pose(plan):
    kin = json.load(open(RES / 'sim_pose_error_kin_F.json'))
    extra = json.load(open(RES / 'sim_pose_error_kin_extra.json')) if (RES / 'sim_pose_error_kin_extra.json').exists() else None
    wide = json.load(open(RES / 'sim_pose_error_kin_wide.json')) if (RES / 'sim_pose_error_kin_wide.json').exists() else None
    isa = isaac_pose_rows(plan, '3.5 mm / side') + isaac_pose_rows(plan + '_straddle_m0.0065', '6.5 mm / side')
    L = ['# Study C: positioning error (open loop, plan NOT re-planned) on the best parallel plan', '', '## Verdict', '', verdict('sim_pose_error'), '',
         f"Plan `{plan}`. Cabinet (+ carton + neighbours) moved relative to the robot: lateral = along cabinet X, depth = along cabinet Y, yaw about the robot z axis through the AMR origin (the cabinet face is ~0.86 m away: 1 deg = 15 mm at the shelf), height = lift joint offset. "
         'Kinematic check = the whole two-arm timeline at dense time samples (20 ms) with the pure rules (no margins), see `tests/study_pose_error.py`: rules = arm / other arm / cabinet / stock / stand / AMR >= 15 mm, tool vs neighbours 3 mm, tool-tool 10 mm, right open fingers vs the sliding carton 3 mm, held-carton rules. '
         '"contact" = a clearance <= 0 mm (hull points). It does not model pad seating / sealing or contact forces: those are the Isaac cases.', '']

    def rows_of(data):
        out = []
        for c in data['cases']:
            mc = c['min_clearance_mm']
            out.append([c['lat_mm'], c['depth_mm'], c['yaw_deg'], c['height_mm'], 'PASS' if c['rule_pass'] else 'FAIL', (f"{c['first_violation'][1]} {c['first_violation'][2]} < {c['first_violation'][3]} mm at t={c['first_violation'][0]} s ({c['first_step']})" if c['first_violation'] else '-'),
                        fmt(mc.get('R.tool_carton'), 1), fmt(mc.get('L.tool_neighbours'), 1), fmt(mc.get('X.arm_arm'), 1), 'yes: ' + ','.join(c['in_contact']) if c['in_contact'] else 'no'])
        return out
    head = ['lat mm', 'depth mm', 'yaw deg', 'height mm', 'rules', 'first violation', 'right fingers - carton mm (3)', 'left tool - neighbours mm (3)', 'arm-arm mm (15)', 'physical contact']
    L += ['## Kinematic (dense clearance) results, nominal straddle gap (3.5 mm per side)', '', table(head, rows_of(kin)), '']
    if extra:
        L += ['### Additional cases (refine the band)', '', table(head, rows_of(extra)), '']
    if wide:
        L += ['### Same check with a wider straddle gap (6.5 mm per side: gap 29 mm instead of 23 mm; plan `..._straddle_m0.0065`, cycle +0.1 s)', '', table(head, rows_of(wide)), '']
    L += ['## Isaac boundary cases (nominal plan, open loop)', '']
    if isa:
        L += [table(['straddle gap', 'case', 'result', 'failing steps (in order; all other steps OK)', 'press travel past contact mm (nominal 4.6)', 'net pull mm (nominal 129-130)', 'max pad tension N', 'carton', 'finger-carton contact events before the clamp', 'unexpected contacts'],
                    [[r['gap'], r['label'], 'PASS' if r['success'] else 'FAIL', (', '.join(r['failed_steps']) or r['first_failed'] or '-'), r['press_travel_mm'], r['net_pull_mm'], r['pad_tension'], r['carton'], r['gripper_carton_contacts_before_clamp'], r['contacts']] for r in isa]), '']
    (RES / 'sim_pose_error.md').write_text('\n'.join(L))
    json.dump(dict(plan=plan, kin=kin, kin_extra=extra, kin_wide=wide, isaac=isa), open(RES / 'sim_pose_error.json', 'w'), indent=1, default=float)
    print('wrote sim_pose_error.md')


if __name__ == '__main__':
    mode = sys.argv[1]
    arg = dict(zip(sys.argv[2::2], sys.argv[3::2]))
    if mode == 'parallel':
        report_parallel(arg['--runs'].split(','), arg.get('--best', 'fast'))
    else:
        report_pose(arg.get('--plan'))
