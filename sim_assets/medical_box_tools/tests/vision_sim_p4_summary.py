"""Collects the P4 closed-loop results into tests/results/vision_sim/p4.json (no Isaac).  NEW file.  python3 tests/vision_sim_p4_summary.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / 'results'
OUT = R / 'vision_sim'


def main():
    gen = []
    for k in range(10):
        d = json.load(open(OUT / f'p4_plans_cal{k}.json'))
        row = dict(cal=k)
        for lab in ('b', 'c'):
            v = d['plans'][lab]
            row[lab] = dict(status=v.get('status'), why=v.get('reason') or (v.get('first_violation') and f"{v['first_violation'][1]} {v['first_violation'][2]} mm < {v['first_violation'][3]} mm at {v['first_violation'][0]} s"),
                            est_err=dict(lat_mm=v['est']['lateral_err_mm'], depth_mm=v['est']['depth_err_mm'], height_mm=v['est']['height_err_mm'], yaw_deg=v['est']['yaw_err_deg']), plan=v.get('plan'))
        gen.append(row)
        truth = d['truth_mm_deg']
    runs = {}
    for k, lab in (('a', 'nominal S60 plan, no vision'), ('b', 'head-camera estimate only (calibration seed 3)'), ('c', 'head + wrist estimate (calibration seed 3)')):
        d = json.load(open(R / f'sim_vis_{k}.json'))['runs'][0]
        steps = {s: (v.get('ok') if isinstance(v, dict) else v) for s, v in d['steps'].items()}
        runs[k] = dict(label=lab, success=d['success'], steps_ok={s: (bool(v) if v is not None else None) for s, v in steps.items()}, unexpected_contacts=d['unexpected_contacts'], neighbour_max_disp_mm=d['neighbour_max_disp_mm'],
                       neighbour_max_tilt_deg=d['neighbour_max_tilt_deg'], carton_max_rotation_deg=d['carton_max_rotation_deg'], arm_joint_tracking_error_max_rad=d['arm_joint_tracking_error_max_rad'],
                       min_clearance_mm={x: round(v, 1) for x, v in d['min_clearance_mm'].items() if x in ('SX.neighbours', 'GR.neighbours', 'SX.shelf_above', 'GR.shelf_above', 'GR.to_other_tool')},
                       press=dict(compression_mm=d['steps']['1_press'].get('compression_mm'), carton_pushed_back_mm=d['steps']['1_press'].get('carton_pushed_back_mm')),
                       pull=dict(carton_disp_mm=d['steps']['3_pull'].get('carton_disp_mm'), max_pad_tension_N=d['steps']['3_pull'].get('monitor_max_pad_tension_N')),
                       gripper_carton_contacts_before_clamp=d['steps']['4a_approach'].get('gripper_carton_contacts_before_clamp'), videos=d.get('videos'), perturb=d['perturb'])
    mv = {}
    for lab in ('s3_c', 's3_b'):
        m = json.load(open(OUT / f'moveit_check_{lab}_true.json'))
        mv[lab] = dict(n_states=m['parallel']['n_states'], n_valid=m['parallel']['n_valid'], plan=m['meta']['plan'])
    p4 = dict(injected=dict(lat_mm=-6.0, depth_mm=4.0, yaw_deg=-1.0, about='target spine', note='cabinet displaced relative to the robot, as tests/study_parallel_preseat.py --perturb'), truth=truth,
              plan_generation_10_calibrations=gen, summary=dict(
                  head_only_plans_passing_own_check=f"{sum(1 for g in gen if g['b']['status'] == 'PASS')}/10", head_wrist_plans_passing_own_check=f"{sum(1 for g in gen if g['c']['status'] == 'PASS')}/10",
                  head_wrist_fail_closed=f"{sum(1 for g in gen if g['c']['status'] == 'FAIL_CLOSED')}/10", head_wrist_checker_fail=f"{sum(1 for g in gen if g['c']['status'] == 'FAIL')}/10"),
              isaac=runs, moveit_check_state_validity=mv)
    json.dump(p4, open(OUT / 'p4.json', 'w'), indent=1, default=float)
    print(json.dumps(p4['summary'], indent=1))
    print({k: v['success'] for k, v in runs.items()})


if __name__ == '__main__':
    main()
