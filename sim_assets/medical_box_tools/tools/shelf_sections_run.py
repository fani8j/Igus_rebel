#!/usr/bin/env python3
"""Orchestrator of the shelf-section study (simulation only).  NEW script.  Stages (each resumable, one subprocess per job, <= --workers CPU processes, nice 19):
  design    per section: AMR shift candidates (pick window e = shift - (x_carton - x_T2) in [-0.10, +0.025] m: the arms follow the carton by their sliders, left slider -0.006 + min(e, 0) >= -0.113)
            in order of |shift|; scan station search at that shift (tools/shelf_sections.py) then the pick base plan (tools/shelf_sections_pick.py base) -> first shift where both work; then the RRT
            parallel S60 plan (pick.py par) and the cuRobo hop list.                                          -> tests/results/shelf_sections/design/<tag>.json
  cuplan    GPU: cuRobo transits of every section (sequential, never with Isaac)                                -> tests/results/shelf_sections/transits/<tag>.json
  assemble  combined plans (tools/shelf_sections_plan.py assemble)                                              -> data/plans/topdown_T2_v7_single130_parallel_shelfsec_<tag>.json
  isaac     Isaac Sim physics run of every combined plan, one instance at a time, headless                      -> tests/results/shelf_sections/isaac_<tag>.json (+ frames/)
  report    sections.json + tests/results/shelf_sections/shelf_sections.md
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shelf_sections_lib as S  # noqa: E402
import suction_variant  # noqa: E402
from shelf_sections import station_key  # noqa: E402

DESIGN_DIR = S.SEC_DIR / 'design'
LOG_DIR = S.SEC_DIR / 'logs'
E_MAX, E_MIN = 0.025, -0.10                    # pick window of e = shift - (x_carton - x_T2): measured on T2 (level 2): e = -0.10 .. 0 passes, +0.05 fails (arm-arm 10 mm), see the report
ENV = dict(os.environ, ROS_DOMAIN_ID='170', ROS_LOCALHOST_ONLY='1', TORCH_EXTENSIONS_DIR='/home/farhan/.cache_medicine_scratch/curobo_ext')
SRC = 'source /opt/ros/humble/setup.bash; '
_state = {}
MAX_LOAD = 10.0


def sh(cmd, log):
    """run a command in a shell (ROS humble sourced, own domain), nice 19; returns the exit code.  Waits while the 1-min load average is > 10 (no new run on a busy machine)"""
    waited = 0
    while os.getloadavg()[0] > MAX_LOAD and waited < 3600:
        time.sleep(30)
        waited += 30
    with open(log, 'a') as f:
        f.write(f'\n$ {cmd}\n')
        f.flush()
        return subprocess.call(['bash', '-c', SRC + 'nice -n 19 ' + cmd], stdout=f, stderr=subprocess.STDOUT, cwd=str(S.ROOT), env=ENV)


def shifts_for(x_carton):
    d = x_carton - S.X_T2
    lo, hi = d + E_MIN, d + E_MAX
    k0, k1 = int(lo / 0.025 - 1e-9) - 1, int(hi / 0.025 + 1e-9) + 1
    c = [round(0.025 * k, 3) for k in range(k0, k1 + 1) if lo - 1e-9 <= 0.025 * k <= hi + 1e-9]
    return sorted(c, key=lambda v: (abs(v), v)), d


_HOME = {}


def sl_min_for(lift):
    """lowest left slider allowed at this lift: the HOME pose keeps >= 20 mm own-checker slack to stand / AMR (tools/shelf_sections.py homelimits; cuRobo rejects the home transit where the own rule shows < ~10 mm); the more restrictive neighbour grid lift is used"""
    if not _HOME:
        fn = S.SEC_DIR / suction_variant.HOME_LIMITS
        if not fn.exists():
            sh('python3 tools/shelf_sections.py homelimits', LOG_DIR / 'homelimits.log')
        _HOME.update(json.load(open(fn))['limits'])
    ks = sorted(float(k) for k in _HOME)
    lo = max([k for k in ks if k <= lift + 1e-9] or [ks[0]])
    hi = min([k for k in ks if k >= lift - 1e-9] or [ks[-1]])
    return max(_HOME[f'{lo}']['sl_min'] if f'{lo}' in _HOME else _HOME[str(lo)]['sl_min'], _HOME[str(hi)]['sl_min'])


def pick_params(shift, x_carton):
    e = shift - (x_carton - S.X_T2)
    sl = S.SL_PLAN + min(e, 0.0)
    return dict(e=e, sl=round(max(sl, S.SLIDER_LIMIT), 4), sr=S.SR_PLAN)


def section_info(level, sec):
    return json.load(open(S.SEC_DIR / 'sections.json'))['levels'][str(level)]['sections'][sec]


def carton_order(level, sec):
    """middle carton first, then the neighbours by index distance (alternates when the middle one cannot be picked)"""
    sd = section_info(level, sec)
    ids = sd['carton_ids']
    mid = ids.index(sd['pick_carton'])
    order = [mid]
    for k in (1, 2, 3, 4):
        for i in (mid - k, mid + k):
            if 0 <= i < len(ids):
                order.append(i)
    xs = {it['name']: it['c'][0] for it in S.CAB['cartons'][f'Shelf_0{level}']}
    return [(ids[i], xs[ids[i]]) for i in order]


LIFT_HINT = {6: 0.45}                                                  # level -> lift tried first: updated by every success; 6: 0.45 = measured on the middle carton at shift 0 (default 0.55 / 0.50 hit robot_stand in the left retract, 0.60 / 0.40 fail earlier)
LIFT_OFFSETS = (0.0, -0.05, 0.05, -0.10, -0.15, -0.20)


def lift_candidates(level):
    base = S.default_lift(level)
    c = ([LIFT_HINT[level]] if level in LIFT_HINT else []) + [base + o for o in LIFT_OFFSETS]
    out = []
    for v in c:
        v = round(min(max(v, S.LIFT_MIN), S.LIFT_MAX), 4)
        if v not in out:
            out.append(v)
    return out


def design_section(level, sec, max_cartons=3, first_carton=0):
    tag = f'L{level}_{sec}'
    fn = DESIGN_DIR / f'{tag}.json'
    log = LOG_DIR / f'{tag}.log'
    if fn.exists():
        d0 = json.load(open(fn))
        if d0.get('status') == 'no_pick' or (d0.get('status') in ('done', 'par_failed') and d0.get('par_ok') is not None):
            return tag, 'cached'
        if d0.get('status') == 'done' and d0.get('par_ok') is None and (S.PLANS / f'shelfsec_{tag}_base.json').exists():        # interrupted after the pick search: resume at the parallel plan
            pk = d0['pick']
            rc = sh(f'python3 tools/shelf_sections_pick.py par --level {level} --carton {pk["carton"]} --shift {pk["shift"]} --sl {pk["sl"]} --sr {pk["sr"]} --lift {pk["lift"]} --tag {tag}', log)
            d0['par_ok'] = rc == 0
            if rc == 0:
                sh(f'python3 tools/shelf_sections_plan.py hops --tag {tag}', log)
            else:
                d0['status'] = 'par_failed'
            fn.write_text(json.dumps(d0, indent=1, default=float))
            return tag, d0['status']
    t0 = time.time()
    attempts = []
    sd = section_info(level, sec)
    result = None
    for ci, (carton, xk) in enumerate(carton_order(level, sec)[:max_cartons]):
        if ci < first_carton:
            continue
        shifts, delta = shifts_for(xk)
        for s in shifts:
            pp = pick_params(s, xk)
            if not any(pp['sl'] >= sl_min_for(l) - 1e-9 for l in lift_candidates(level)):
                attempts.append(dict(carton=carton, shift=s, stage='pick', ok=False, sl=pp['sl'], why=f'skipped: left slider {pp["sl"]:+.3f} below the home-pose limit at every candidate lift'))
                continue
            # --- scan feasibility at this shift (world of this pick carton)
            sc_fn = S.SEC_DIR / 'scan' / (f'L{level}_{sec}_{s:+.3f}.json' if carton == sd['pick_carton'] else f'L{level}_{sec}_{s:+.3f}_{carton}.json')
            if not sc_fn.exists():
                extra = '' if carton == sd['pick_carton'] else f' --carton {carton}'
                sh(f'python3 tools/shelf_sections.py scan --levels {level} --sections {sec} --shifts {s}{extra} --workers 1', log)
            sc = json.load(open(sc_fn))
            sc['best'].sort(key=station_key)
            if not sc['n_feasible']:
                attempts.append(dict(carton=carton, shift=s, stage='scan', ok=False, why='no feasible frontal station (IK / checker / coverage)', scan_error=sc.get('error')))
                continue
            for lift in lift_candidates(level):
                if pp['sl'] < sl_min_for(lift) - 1e-9:
                    attempts.append(dict(carton=carton, shift=s, lift=lift, sl=pp['sl'], stage='pick', ok=False, why=f'skipped: left slider {pp["sl"]:+.3f} below the home-pose limit {sl_min_for(lift):+.3f} at this lift'))
                    continue
                # --- pick base plan
                ptag = f'{tag}_{carton}_{s:+.3f}_{lift:+.4f}'.replace('+', 'p').replace('-', 'm')
                rc = sh(f'python3 tools/shelf_sections_pick.py base --level {level} --carton {carton} --shift {s} --sl {pp["sl"]} --sr {pp["sr"]} --lift {lift} --tag {ptag}', log)
                blog = json.load(open(S.SEC_DIR / 'pick' / f'{ptag}_base_log.json'))
                ok = rc == 0
                attempts.append(dict(carton=carton, shift=s, lift=lift, sl=pp['sl'], sr=pp['sr'], e=pp['e'], stage='pick', ok=ok, ptag=ptag, why=None if ok else json.dumps(blog.get('fail'), default=str)[:300]))
                if ok:
                    result = dict(carton=carton, x=xk, shift=s, lift=lift, sl=pp['sl'], sr=pp['sr'], e=pp['e'], ptag=ptag, scan=sc['best'][0], scan_alts=sc['best'][:16], n_scan_feasible=sc['n_feasible'])
                    LIFT_HINT[level] = lift
                    break
            if result:
                break
        if result:
            break
    d = dict(tag=tag, level=level, section=sec, status='done' if result else 'no_pick', attempts=attempts, wall_s=round(time.time() - t0, 1))
    if result:
        d.update(shift=result['shift'], pick=dict(carton=result['carton'], x=result['x'], lift=result['lift'], sl=result['sl'], sr=result['sr'], e=result['e'], ptag=result['ptag'], shift=result['shift'],
                                                   middle_carton=result['carton'] == sd['pick_carton']), scan=result['scan'], scan_alts=result['scan_alts'], n_scan_feasible=result['n_scan_feasible'])
        # the pick plan files are tagged by the design tag from here on
        base_src = S.PLANS / f'shelfsec_{result["ptag"]}_base.json'
        base_src.rename(S.PLANS / f'shelfsec_{tag}_base.json')
        for ext in ('_base_log.json',):
            (S.SEC_DIR / 'pick' / f'{result["ptag"]}{ext}').rename(S.SEC_DIR / 'pick' / f'{tag}{ext}')
        fn.write_text(json.dumps(d, indent=1, default=float))
        # RRT parallel S60 plan (+ the aside / left-home cache of this section) and the cuRobo hops
        rc = sh(f'python3 tools/shelf_sections_pick.py par --level {level} --carton {result["carton"]} --shift {result["shift"]} --sl {result["sl"]} --sr {result["sr"]} --lift {result["lift"]} --tag {tag}', log)
        d['par_ok'] = rc == 0
        if rc == 0:
            sh(f'python3 tools/shelf_sections_plan.py hops --tag {tag}', log)
        else:
            d['status'] = 'par_failed'
    fn.write_text(json.dumps(d, indent=1, default=float))
    return tag, d['status']


def cmd_design(a):
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (S.SEC_DIR / 'scan').mkdir(exist_ok=True)
    jobs = [(int(lv), s) for lv in a.levels.split(',') for s in a.sections.split(',')]
    with ThreadPoolExecutor(a.workers) as ex:
        for tag, st in ex.map(lambda j: design_section(*j, first_carton=a.first_carton), jobs):
            print(tag, st, flush=True)


def cmd_cuplan(a):
    (S.SEC_DIR / 'transits').mkdir(exist_ok=True)
    for lv in a.levels.split(','):
        for sec in a.sections.split(','):
            tag = f'L{lv}_{sec}'
            fn = DESIGN_DIR / f'{tag}.json'
            if not fn.exists() or json.load(open(fn)).get('status') != 'done':
                continue
            out = S.SEC_DIR / 'transits' / f'{tag}.json'
            if not (S.PLANS / f'topdown_T2_v7_single130_parallel_shelfsec_{tag}_rrt.json').exists():
                continue                                                      # parallel plan not built yet
            sh(f'python3 tools/shelf_sections_plan.py hops --tag {tag}', LOG_DIR / f'{tag}_cuplan.log')            # hop list of the current code (cheap)
            want = [h['name'] for h in json.load(open(S.SEC_DIR / 'hops' / f'{tag}.json'))]
            if out.exists() and not a.force and [h['name'] for h in json.load(open(out))['hops']] == want:
                continue
            rc = sh(f'python3 tools/shelf_sections_cuplan.py --plan topdown_T2_v7_single130_parallel_shelfsec_{tag}_rrt.json --hops {S.SEC_DIR}/hops/{tag}.json --out {out} --n {a.n}', LOG_DIR / f'{tag}_cuplan.log')
            print(tag, 'cuplan', rc, flush=True)


def cmd_assemble(a):
    jobs = []
    for lv in a.levels.split(','):
        for sec in a.sections.split(','):
            tag = f'L{lv}_{sec}'
            tr_fn, as_fn = S.SEC_DIR / 'transits' / f'{tag}.json', S.SEC_DIR / 'assemble' / f'{tag}.json'
            if tr_fn.exists() and (a.force or not as_fn.exists() or as_fn.stat().st_mtime < tr_fn.stat().st_mtime):
                jobs.append(tag)
    with ThreadPoolExecutor(a.workers) as ex:
        for tag, rc in zip(jobs, ex.map(lambda t: sh(f'python3 tools/shelf_sections_plan.py assemble --tag {t}', LOG_DIR / f'{t}_assemble.log'), jobs)):
            print(tag, 'assemble', rc, flush=True)


def gpu_free_mib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip()
    return float(out.splitlines()[0])


def cmd_isaac(a):
    (S.SEC_DIR / 'frames').mkdir(exist_ok=True)
    vdir = Path(a.video_dir)
    vdir.mkdir(parents=True, exist_ok=True)
    for lv in a.levels.split(','):
        for sec in a.sections.split(','):
            tag = f'L{lv}_{sec}'
            plan = f'topdown_T2_v7_single130_parallel_shelfsec_{tag}.json'
            out = S.SEC_DIR / f'isaac_{tag}.json'
            if not (S.PLANS / plan).exists() or (out.exists() and not a.force):
                continue
            while True:
                free, load = gpu_free_mib(), os.getloadavg()[0]
                if load > MAX_LOAD:
                    waited_load = locals().get('waited_load', 0) + 30
                    if waited_load > 1800:
                        print('load average', load, '> 10 for 30 min: stop, no new run', flush=True)
                        return
                    print(f'load average {load:.1f} > {MAX_LOAD}: no new run, waiting', flush=True)
                    time.sleep(30)
                    continue
                if free >= 6000:
                    break
                print(f'GPU free {free:.0f} MiB < 6000: waiting', flush=True)
                time.sleep(30)
            cmd = (f'/home/farhan/isaac-sim/python.sh tests/study_parallel_preseat.py --plan {plan} --record --views wrist,head --head-real-k --clean --no-tiled --tag _sec_{tag} '
                   f'--save-frames-dir {S.SEC_DIR}/frames/{tag} --video-dir {vdir} --out shelf_sections/isaac_{tag}.json')
            t0 = time.time()
            rc = sh(cmd, LOG_DIR / f'{tag}_isaac.log')
            print(tag, 'isaac rc', rc, f'{time.time() - t0:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['design', 'cuplan', 'assemble', 'isaac', 'report'])
    ap.add_argument('--levels', default='2,3,4,5,6')
    ap.add_argument('--sections', default='left,middle,right')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--first-carton', type=int, default=0, help='design: skip the first N cartons of the pick order (e.g. after the middle carton failed everywhere)')
    ap.add_argument('--video-dir', default='/tmp/shelfsec_videos')
    a = ap.parse_args()
    os.nice(19)
    {'design': cmd_design, 'cuplan': cmd_cuplan, 'assemble': cmd_assemble, 'isaac': cmd_isaac, 'report': cmd_report}[a.cmd](a)



# ====================================================================================================== report
def _load(p):
    return json.load(open(p)) if Path(p).exists() else None


def render_coverage(tag, plan, isaac):
    """coverage by projection with the MEASURED wrist camera pose of the Isaac run (cabinet frame = Isaac world); annotates the saved wrist frame with the projected spine quads of the section"""
    import numpy as np
    import scan_geometry as sg
    caps = (isaac or {}).get('scan_captures') or []
    d = _load(DESIGN_DIR / f'{tag}.json')
    if not caps or not d:
        return None
    sec = section_info(d['level'], d['section'])
    lev = sg.levels()[d['level']]
    T = np.array(caps[0]['T_iw_robot']) @ np.array(caps[0]['T_robot_cam_wrist'])
    res = sg.level_coverage(T, lev, detail=True)
    names = set(sec['carton_ids'])
    rows = [r for r in res['rows'] if r['name'] in names]
    out = dict(measured_cam_xyz_cabinet=[round(float(v), 4) for v in T[:3, 3]], n_ok=sum(r['ok'] for r in rows), n_total=len(rows), n_level_ok=int(res['n_ok']), n_level=int(res['n']),
               failed=[r['name'] for r in rows if not r['ok']][:10], min_px=min(r['px'] for r in rows))
    try:
        from PIL import Image, ImageDraw
        fn = S.SEC_DIR / 'frames' / tag / f'L{d["level"]}_{d["section"]}_wrist.png'
        if fn.exists():
            img = Image.open(fn).convert('RGB')
            dr = ImageDraw.Draw(img)
            for ct in lev['cartons']:
                if ct['name'] not in names:
                    continue
                P = sg.spine_points(ct)
                uv, z = sg.project(T, P)
                n = len(P) // 3
                zs = [0, n - 1]
                quad = [tuple(uv[i]) for i in (0, n - 1, 3 * n - 1, 2 * n)]
                dr.line(quad + [quad[0]], fill=(255, 40, 40), width=1)
            img.save(S.SEC_DIR / 'frames' / tag / f'L{d["level"]}_{d["section"]}_wrist_annotated.png')
    except Exception as e:                                                  # annotation is a convenience
        out['annotate_error'] = str(e)
    return out


def isaac_verdict(r):
    if r is None:
        return None, 'not run'
    run = (r.get('runs') or [{}])[0]
    if 'error' in run or 'skipped' in run:
        return 'FAIL', 'run error: ' + str(run.get('error') or run.get('skipped'))[:200]
    steps = run.get('steps', {})
    bad = [k for k, v in steps.items() if not v.get('ok', True)]
    if run.get('success'):
        return 'PASS', ''
    why = [f'step {k}' for k in bad]
    if run.get('unexpected_contacts'):
        why.append(f'unexpected contacts {len(run["unexpected_contacts"])}')
    return 'FAIL', ', '.join(why) or 'success flag false'


def cmd_report(a):
    import numpy as np
    sj = json.load(open(S.SEC_DIR / 'sections.json'))
    rows = []
    for lv in S.LEVELS:
        for sec in S.SECTIONS:
            tag = f'L{lv}_{sec}'
            si = sj['levels'][str(lv)]['sections'][sec]
            d = _load(DESIGN_DIR / f'{tag}.json') or {}
            asm = _load(S.SEC_DIR / 'assemble' / f'{tag}.json') or {}
            tr = _load(S.SEC_DIR / 'transits' / f'{tag}.json')
            isr = _load(S.SEC_DIR / f'isaac_{tag}.json')
            plan = _load(S.PLANS / f'topdown_T2_v7_single130_parallel_shelfsec_{tag}.json')
            verdict, why = isaac_verdict(isr)
            run = (isr or {}).get('runs', [{}])[0] if isr else {}
            rc = render_coverage(tag, plan, run) if run else None
            ms = None
            if plan:
                sl_ = plan['recheck']['min_slack_mm_by_rule']
                k1 = min(sl_, key=lambda k: sl_[k]['slack_mm'])
                k2 = min((k for k in sl_ if not k.startswith('C.')), key=lambda k: sl_[k]['slack_mm'])
                ms = dict(worst_mm=sl_[k1]['slack_mm'], worst_rule=k1, worst_non_carton_slot_mm=sl_[k2]['slack_mm'], worst_non_carton_slot_rule=k2)
            cu = None
            if tr:
                cu = {h['name']: dict(ok=h['ok'], n_ok=sum(r['ok'] for r in h['runs']), n=len(h['runs']), plan_time_s=[r['plan_time_s'] for r in h['runs'] if r['ok']]) for h in tr['hops']}
            par = (plan or {}).get('params', {})
            sc_used = asm.get('scan_used') or d.get('scan')
            if sc_used is not None:
                import scan_geometry as sg_
                import numpy as np_
                lev_ = sg_.levels()[lv]
                T_ = sg_.cam_pose_cabinet(sc_used['x'], sc_used['D'], sc_used['z'])
                cov_ = sg_.level_coverage(T_, lev_)
                names_ = set(si['carton_ids'])
                nm_ = [c_['name'] for c_ in lev_['cartons']]
                seen_ = sum(1 for i_ in cov_['ok_set'] if nm_[i_] in names_)
                sc_used = dict(sc_used, projection_seen=seen_, projection_total=len(names_), projection_level_seen=len(cov_['ok_set']), projection_level_total=len(nm_))
            rec = dict(level=lv, section=sec, tag=tag, scan_used_final=sc_used, plan_params=dict(up_mm=par.get('up_mm'), desc_off=par.get('desc_off'), ext_delay=par.get('ext_delay')), left_home_mode=((plan or {}).get('shelf_sections') or {}).get('left_home_mode'), n=si['n'], carton_ids=si['carton_ids'], status=d.get('status', 'not run'), shift=d.get('shift'), pick=d.get('pick'), scan=({k: v for k, v in d['scan'].items() if k != 'q'} if d.get('scan') else None),
                       scan_q=d.get('scan', {}).get('q'), attempts=d.get('attempts'), assemble=dict(ok=asm.get('ok'), error=asm.get('error'), n_violations=asm.get('n_violations'), pick_transits_used=asm.get('pick_transits_used'), t_scan_end=asm.get('t_scan_end')),
                       own_checker_worst_slack_mm=ms, curobo=cu, isaac=dict(verdict=verdict, why=why, rendered_coverage=rc), t_lift_end=(plan or {}).get('times', {}).get('t_lift_end'))
            rows.append(rec)
            sj['levels'][str(lv)]['sections'][sec]['design'] = rec
    (S.SEC_DIR / 'sections.json').write_text(json.dumps(sj, indent=1, default=float))

    def ms_txt(m):
        if not m:
            return '-'
        return f"{m['worst_mm']:.1f} ({m['worst_rule']}); {m['worst_non_carton_slot_mm']:.1f} ({m['worst_non_carton_slot_rule']})"

    def f(v, fmt='{:+.3f}', na='-'):
        return na if v is None else fmt.format(v)
    L = ['| level | section | cartons (n) | AMR shift (m) | lift scan / pick (m) | slider L scan / pick (m), R (m) | scan D / cam height (m) | coverage seen/total (projection / render) | picked carton | own checker worst slack, mm (all rules; without the 0.3 mm carton slot rule) | cuRobo (hops ok, plan time s) | Isaac | home -> lifted (s) |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        ids = r['carton_ids']
        c = f"{ids[0]} .. {ids[-1]} ({r['n']})"
        if not r['pick']:
            L.append(f"| {r['level']} | {r['section']} | {c} | no pick | - | - | - | - | none ({r['status']}) | - | - | - | - |")
            continue
        sc, pk = (r['scan_used_final'] or r['scan']), r['pick']
        cov = f"{sc.get('projection_seen', sc['n_covered'])}/{sc.get('projection_total', sc['n_total'])}"
        rc = r['isaac']['rendered_coverage']
        if rc:
            cov += f" / {rc['n_ok']}/{rc['n_total']}"
        cu = r['curobo']
        used = (r['assemble'] or {}).get('pick_transits_used') or {}
        cus_used = (' (pick uses R0 ' + ('cuRobo' if used.get('R0_cuRobo') else 'RRT') + ', L6 ' + ('cuRobo' if used.get('L6_cuRobo') else 'RRT') + ')') if used else ''
        cus = '-' if not cu else ', '.join(f"{k} {v['n_ok']}/{v['n']} {np.median(v['plan_time_s']):.2f}" if v['plan_time_s'] else f'{k} 0/{v["n"]}' for k, v in cu.items()) + cus_used
        isv = r['isaac']['verdict'] or 'not run'
        if r['isaac']['why']:
            isv += f" ({r['isaac']['why']})"
        L.append(f"| {r['level']} | {r['section']} | {c} | {r['shift']:+.3f} | {sc['lift']:+.3f} / {pk['lift']:+.3f} | {sc['slider']:+.3f} / {pk['sl']:+.3f}, {pk['sr']:+.3f} | {sc['D']:.2f} / {sc['z']:.3f} | {cov} | {pk['carton']}{'' if pk['middle_carton'] else ' (alternate)'} | "
                 f"{ms_txt(r['own_checker_worst_slack_mm'])} | {cus} | {isv} | {f(r['t_lift_end'], '{:.1f}')} |")
    L += ['', '## Section details', '', '| section | scan station x (cabinet, m) / x window | scan slack (mm, rule) | scan joints q1..q6 (rad) | pick e = shift - (x_carton - x_T2) (m) | waiting height S (mm) | descent start / extract start delay (s) | scan end (s) | Isaac: tracking err (rad) / neighbour disp (mm) / lift err (m) |', '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        if not r['pick']:
            continue
        sc = r['scan_used_final'] or r['scan']
        q = r.get('scan_q')
        qs = ' '.join(f'{v:+.2f}' for v in q) if q else '-'
        win = sc.get('window')
        isr = _load(S.SEC_DIR / f"isaac_{r['tag']}.json")
        run = (isr or {}).get('runs', [{}])[0] if isr else {}
        pp = r['plan_params']
        L.append(f"| L{r['level']} {r['section']} | {sc['x']:+.3f} / " + (f"[{win[0]:+.3f}, {win[1]:+.3f}]" if win else '-') + f" | {sc['slack_mm']:.1f} ({sc.get('slack_rule', '')}) | {qs} | {r['pick']['e']:+.3f} | {f(pp['up_mm'], '{:.0f}')} | {f(pp['desc_off'], '{:.1f}')} / {f(pp['ext_delay'], '{:.1f}')} | {f((r['assemble'] or {}).get('t_scan_end'), '{:.1f}')} | "
                 f"{f(run.get('arm_joint_tracking_error_max_rad'), '{:.3f}')} / {f(run.get('neighbour_max_disp_mm'), '{:.2f}')} / {f(run.get('lift_tracking_error_max_m'), '{:.4f}')} |")
    L += ['', '## Carton ids per section (cabinet x order, left to right)', '']
    for r in rows:
        L.append(f"* L{r['level']} {r['section']} ({r['n']}): " + ', '.join(r['carton_ids']))
    notes = _load_text(S.SEC_DIR / 'notes.md')
    md = ['# Shelf sections: scan + pick per section (simulation only)', '', 'Generated by `tools/shelf_sections_run.py report` from `tests/results/shelf_sections/*.json`.', '', *L, '', notes or '']
    (S.SEC_DIR / 'shelf_sections.md').write_text('\n'.join(md))
    print('\n'.join(L))


def _load_text(p):
    return Path(p).read_text() if Path(p).exists() else ''


if __name__ == '__main__':
    main()
