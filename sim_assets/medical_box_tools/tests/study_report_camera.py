"""Builds tests/results/sim_camera_correction.{md,json} from the raw result files.  NEW file.   python3 tests/study_report_camera.py"""
import json
from pathlib import Path

import study_report_parallel as sp

RES, PLANS = sp.RES, sp.PLANS


def rows(fn):
    return json.load(open(RES / fn))['rows'] if (RES / fn).exists() else []


def f(x, n=1):
    return 'n/a' if x is None else (f'{x:.{n}f}' if isinstance(x, (int, float)) else str(x))


def inj_str(r):
    i = r['inject']
    s = f"lat {i[0]:g} / depth {i[1]:g} mm, yaw {i[2]:g} deg, height {i[3]:g} mm"
    if r.get('cal') and any(r['cal']):
        s += f", right-arm calib {r['cal'][0]:g} mm / {r['cal'][1]:g} deg"
    if r.get('pad_mm'):
        s += f", pad offset {r['pad_mm']:g} mm"
    if r.get('alias_pitches'):
        s += f" (aliased by {r['alias_pitches']} pitch: aimed carton = neighbour)"
    return s


def status(r):
    if r['status'] == 'FAIL_CLOSED':
        return 'FAIL CLOSED: ' + r['reason']
    if r['status'] == 'PASS':
        return 'PASS'
    v = r['first_violation']
    return f"FAIL: {v[1]} {v[2]} < {v[3]} mm at t={v[0]} s ({v[4]})"


def main():
    LOGD = Path('/media/farhan/My Passport/igus_nvidia/scratch_usd/sim_studies_20261113_logs')
    render, opn, resid, limit = rows('sim_camera_correction_kin_render.json'), rows('sim_camera_correction_kin_open.json'), rows('sim_camera_correction_kin_resid.json'), rows('sim_camera_correction_kin_limit.json')
    est = json.load(open(RES / 'sim_camera_estimator.json'))
    L = ['# Camera-corrected tolerant parallel T2 pick (Gemini 305 on the left suction tool; Isaac Sim 5.1 + dense kinematic check, simulation only)', '', '## Verdict', '', sp.verdict('sim_camera_correction'), '']
    L += ['## Capture geometry and camera model', '', sp.verdict('sim_camera_correction_setup'), '']
    sg = est['sigma']
    L += ['## Estimator accuracy (rendered Gemini 305 RGB + depth, 1280 x 800, 29 injected errors incl. combinations)', '',
          f"rms error vs ground truth: lateral {sg['lateral'] * 1000:.2f} mm, depth {sg['depth'] * 1000:.2f} mm, height {sg['height'] * 1000:.2f} mm, yaw {sg['yaw'] * 57.2958:.3f} deg (noise-model sigma = these values).", '',
          sp.table(['injected error', 'truth lat (wrapped) mm', 'est lat mm', 'truth depth mm', 'est depth mm', 'truth height mm', 'est height mm', 'truth yaw deg', 'est yaw deg'],
                   [[inj_str(r), f(r['truth_mm']['lat_wrapped'], 2), f(r['est_mm']['lat'], 2), f(r['truth_mm']['depth'], 2), f(r['est_mm']['depth'], 2), f(r['truth_mm']['height'], 2), f(r['est_mm']['height'], 2), f(r['truth_mm']['yaw_deg'], 3), f(r['est_mm']['yaw_deg'], 3)] for r in render]), '']
    ct = [r['correction_compute_s'] for r in render if r.get('correction_compute_s')]
    L += [f"Correction compute time (local IK of {render[0].get('n_ik') or 'about 150'} waypoints, KDL, python, one core): {min(ct) * 1000:.0f} .. {max(ct) * 1000:.0f} ms; the camera estimate itself (depth plane fit + gap detection) takes {sum(r['est_compute_s'] for r in render) / len(render):.2f} s per image in python on this PC.", '']
    pc = PLANS / 'topdown_T2_v7_single130_parallel_tol_cam_nom.json'
    if pc.exists():
        p = json.load(open(pc))
        rg, dw = sp.gantt(p)
        L += ['## Timeline with the capture stop (nominal case)', '', sp.table(['start [s]', 'who', 'segment', 'end [s]', 'duration [s]', 'tool speed [mm/s]'], rg), '',
              'Key times: ' + ', '.join(f'{k[2:]} {v:.2f}' for k, v in p['times'].items() if k.startswith('t_')) + ' (s). The left arm stops 0.6 s after L0 (capture stop, assumption: 0.3 s settle + 0.1 s exposure / transfer + 0.2 s estimate + correction); the right arm keeps moving.', '']
    head = ['injected error', 'open loop (plan W, no camera)', 'with camera correction (rendered estimate)']
    byl = {r['label'] + '_open': r for r in opn}
    tab = []
    for r in render:
        o = byl.get(r['label'] + '_open')
        tab.append([inj_str(r), status(o) if o else 'n/a', status(r) + (f" (grasp residual {r['residual_grasp_lat_mm']:+.2f} mm lateral)" if r.get('residual_grasp_lat_mm') is not None else '')])
    L += ['## Kinematic dense two-arm check: open loop vs camera-corrected (pure rules; clamp push NOT modelled, see Isaac)', '', sp.table(head, tab), '']
    if limit:
        L += ['## Correction limits (noise-model estimate, larger errors)', '', sp.table(['injected error', 'result'], [[inj_str(r), status(r)] for r in limit]), '']
    if resid:
        L += ['## Residual errors the camera cannot see (noise-model estimate)', '', sp.table(['injected error', 'result', 'lateral residual of the right gripper vs the carton at the grasp'], [[inj_str(r), status(r), f(r.get('residual_grasp_lat_mm'), 2)] for r in resid]), '']
    # ---- Isaac
    ir = []
    for fp in sorted(RES.glob('sim_parallel_tol_cam_*_cam.json')):
        r = json.load(open(fp))['runs'][0]
        if 'steps' not in r:
            continue
        lab = fp.stem[len('sim_parallel_tol_cam_'):-len('_cam')]
        S = r['steps']
        order = ['1_press', '2_vacuum', '3_pull', '4a_approach', '4b_clamp', '5_release_after_clamp', '6_extract', '7_lift50', '8_left_home']
        failed = [k for k in order if k in S and not S[k].get('ok', True)]
        pt = r.get('perturb', {})
        ir.append([lab, f"lat {pt.get('lat_mm')}, depth {pt.get('depth_mm')} mm, yaw {pt.get('yaw_deg')} deg, height {pt.get('height_mm')} mm", 'PASS' if r['success'] else 'FAIL', ', '.join(failed) or '-',
                   f(S.get('1_press', {}).get('travel_past_contact_mm'), 2), f(S.get('3_pull', {}).get('carton_net_disp_from_rest_mm')), f(S.get('3_pull', {}).get('monitor_max_pad_tension_N'), 2), f(r['neighbour_max_disp_mm'], 2),
                   f(S.get('4a_approach', {}).get('gripper_carton_contacts_before_clamp'), 0), f(r['timeline_meas']['cycle_sim_s'], 2), str(r['unexpected_contacts'])])
    L += ['## Isaac cases (corrected plans, open-loop error injected in the scene)', '', sp.table(['plan label', 'injected (effective) error', 'result', 'failing steps', 'press travel mm', 'net pull mm', 'pad tension N', 'neighbour max displacement mm (limit 5, also 3)', 'finger contacts before clamp', 'cycle [s]', 'unexpected contacts'], ir), '']
    L += ['## Tolerance band: W open loop vs W with camera', '', sp.verdict('sim_camera_correction_table'), '', '## Mismatches / caveats', '', sp.verdict('sim_camera_correction_caveats'), '']
    (RES / 'sim_camera_correction.md').write_text('\n'.join(L))
    json.dump(dict(estimator=est, render=render, open=opn, resid=resid, limit=limit, isaac=ir), open(RES / 'sim_camera_correction.json', 'w'), indent=1, default=float)
    print('wrote sim_camera_correction.md')


if __name__ == '__main__':
    main()
