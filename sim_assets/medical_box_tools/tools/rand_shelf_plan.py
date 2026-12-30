#!/usr/bin/env python3
"""Pick planner of the random-shelf grasp benchmark (simulation only).  The pick, profile, rules and gates are those of the shelf-section study (tools/shelf_sections_pick.py, shelf_sections_plan.py), with the
target's own size (env MEDBOX_GEOM = the layout's cabinet_geometry.json).  No product data in this file.

  target --out <dir> --tag L1_s2_middle      search e x lift until one plan passes the dense checker; writes <dir>/plans/results/<tag>.json + plans/final/<tag>.json
  step   --stage base|par|resched|l6 ...     one stage of one attempt in its own process (used by `target`)
e = shift - (x_carton - x_T2) in {0, -0.02, -0.05}, left slider -0.006 + min(e, 0); lifts = L6 hint 0.45, then the level default for the target's centre height and its offsets.
An attempt: base (HOLD plan) -> par (S60 `_rrt` plan) -> if violations: the section study's waiting-height search + extended schedule -> the left home transit is always the cuRobo L6 hop (since 2026-12-22, lead: the RRT search used up the time cap).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import fcntl
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
E_LIST = (0.0, -0.02, -0.05)
TIME_CAP_S = int(os.environ.get('RS_CAP_S', 900))
RESCHED_S = int(os.environ.get('RS_RESCHED_S', 0))        # second planning round: limit of one schedule search (a successful one takes about 80 s), so that the other stops / lifts get their turn
RRT_HOME = os.environ.get('RS_RRT_HOME') == '1'           # second planning round: the study's RRT home move first, cuRobo only if that finds none
RIGHT_LATE = os.environ.get('RS_RIGHT_LATE') == '1'       # opt-in: if no waiting height is clean during the pull, the right arm stays home and starts so late in the pull that the whole move is clean (same rules, longer cycle)
LIFT_HINT = {6: 0.45}
LIFT_OFFSETS = (0.0, -0.05, 0.05, -0.10, -0.15, -0.20)
R0_DELAYS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def plan_name(atag, kind):
    return f'shelfsec_{atag}_base.json' if kind == 'base' else f'topdown_T2_v7_single130_parallel_shelfsec_{atag}_rrt.json'


def bind(out):
    """point the study modules' plan / cache / log folders at <out>/plans (this process only)"""
    import shelf_sections_lib as S
    import shelf_sections_pick as P
    import parallel_t2_lib as L
    pd = Path(out) / 'plans'
    S.PLANS = L.PLANS = pd
    P.PICK_DIR, P.CACHE_DIR = pd / 'pick', pd / 'cache'
    for d in (P.PICK_DIR, P.CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    return S, P, L


# ------------------------------------------------------------------------------------------------ one stage (own process)
def resched(a, S, P, L, out):
    """waiting-height search + schedule (extended ranges if needed) of the section study, with the RRT transits, or with the cuRobo left home transit of --l6"""
    import shelf_sections_plan as SP
    x1, pose = P.setup(a)
    import export_plan_topdown_t2_parallel as ex
    ex.DESC_OFF_MIN = 0.0
    cx = ex.Ctxs(str(P.CACHE_DIR / f'{a.tag}.pkl'))
    plan0, B0 = cx.base
    if a.l6:
        import planner_compare_lib as lib
        tr = json.load(open(a.l6))['hops'][0]
        assert tr['ok'], 'cuRobo found no L6 path'
        A = dict(B0['ASIDE']['aside-'])
        A['q6'] = lib.transit_samples(np.asarray(tr['positions']), np.asarray(tr['goal']))
        Bm = dict(B0, ASIDE={'aside-': A})
        cx.base, cx.B = (plan0, Bm), Bm
    spec = dict(ex.VARIANTS['safe_S60'])
    spec['v_ext'], spec['up_mm'] = 0.04, 25.0
    name = f'shelfsec_{a.tag}_rrt'
    hist = []
    u = SP.choose_up(ex, cx, spec, hist)
    late = None
    if u is None and RIGHT_LATE:
        t_pe = cx.build(dict(spec, ext_delay=0.8))[1]['t_pull_end']
        for back in (3.0, 2.0, 1.0, 0.5, 0.0):                            # start before the end of the pull; 0 = the left arm already holds the box at its pulled pose, as in the base plan
            for up in (25.0, 0.0):
                prm = dict(spec, up_mm=up, right_delay=round(t_pe - back, 2), desc_off=0.0, ext_delay=0.8)
                tl, info = cx.build(prm)
                viol, _ = cx.check(tl, info, dt=0.02, t_end=info['t_clamp0'] + 0.3, stop_at_first=True)
                print(f'right arm late: start {back} s before the pull end, up {up:.0f} mm:', 'clean' if not viol else viol[0][1:6], flush=True)
                if not viol:
                    late, u = prm['right_delay'], up
                    break
            if late is not None:
                break
    assert u is not None, 'no waiting height keeps the static arm-arm rule'
    spec['up_mm'] = u
    # right arm start delay: the study searches it in its combined plan (shelf_sections_plan.finish_section, same list) because both arms leaving home together can break arm-arm; here the pick starts at home
    for dr in (R0_DELAYS if late is None else (late,)):
        tl, info = cx.build(dict(spec, right_delay=dr, desc_off=8.0, ext_delay=0.8))
        viol, _ = cx.check(tl, info, dt=0.02, t_end=info['t_seat'] + 0.5, stop_at_first=True)
        if not viol:
            spec['right_delay'] = dr
            break
    extended = False
    try:
        prm, tl, info, viol, slack = ex.schedule(cx, name, spec)
    except AssertionError:
        try:
            prm, tl, info, viol, slack = SP.schedule_ext(ex, cx, name, spec)
        except AssertionError:                                             # say which rule blocks it, then fail as before
            tl, info = cx.build(dict(spec, desc_off=0.0, ext_delay=12.0))
            by = {}
            for v in cx.check(tl, info, dt=0.04)[0]:
                k = f'{v[1]} | {v[4]} | {v[5]}'
                by[k] = [min(v[2], by.get(k, v)[0] if k in by else v[2]), v[3]]
            print('no schedule; rules broken with the right arm 12 s later:', json.dumps(by, default=float)[:600], flush=True)
            raise
        extended = True
    plan = ex.to_plan(cx, name, prm, tl, info, viol, slack)
    plan['shelf_sections'] = dict(level=a.level, carton=a.carton, shift=a.shift, sl=a.sl, sr=a.sr, tag=a.tag)
    plan['rand_shelf'] = dict(up_mm=u, right_delay_s=spec.get('right_delay', 0.0), extended_schedule=extended, l6_cuRobo=bool(a.l6), right_arm_late=late is not None)
    (S.PLANS / plan_name(a.tag, 'rrt')).write_text(json.dumps(plan))
    print('RESCHED', a.tag, 'violations', len(viol), flush=True)


def l6_hops(a, S, out):
    par = json.load(open(S.PLANS / plan_name(a.tag, 'rrt')))
    q_aside = next(s for s in par['arms']['left'] if s['name'].startswith('L4c'))['q'][-1]
    hop = dict(name='L6', arm='left', start=q_aside, goal=[0.0] * 6, lift=a.lift, sl=a.sl, sr=a.sr, world='L6', exclude=['target_carton'])
    fn = S.PLANS / 'cache' / f'{a.tag}.hops.json'
    fn.write_text(json.dumps([hop]))
    return fn


def cmd_step(a):
    S, P, L = bind(a.out)
    os.nice(19)
    if a.stage == 'par':                                                   # a straight-line left home transit is replaced by the cuRobo hop anyway: no schedule search around it
        import export_plan_topdown_t2_parallel as ex
        search = ex.schedule

        def schedule(cx, name, spec, *args, **kw):
            assert not (P.CACHE_DIR / f'{a.tag}.q6_fallback').exists(), 'straight-line left home transit: schedule search skipped'
            return search(cx, name, spec, *args, **kw)
        ex.schedule = schedule
        # the RRT home move gave up after 210-285 s on 3 of 4 pilot targets, so it is not tried: the cuRobo hop is used for every target (same dense checker decides)
        if not RRT_HOME:
            L.left_home_union = lambda *args, **kw: None
    if a.stage in ('base', 'par'):
        {'base': P.cmd_base, 'par': P.cmd_par}[a.stage](a)
    elif a.stage == 'resched':
        resched(a, S, P, L, a.out)
    elif a.stage == 'l6':                                                  # l6: hop list, then tools/shelf_sections_cuplan.py (one GPU user at a time)
        hops = l6_hops(a, S, a.out)
        out = S.PLANS / 'cache' / f'{a.tag}.l6.json'
        with open(Path(a.out) / 'gpu.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            env = dict(os.environ, TORCH_EXTENSIONS_DIR='/home/farhan/.cache_medicine_scratch/curobo_ext')
            rc = subprocess.call([sys.executable, str(HERE / 'shelf_sections_cuplan.py'), '--plan', str(S.PLANS / plan_name(a.tag, 'rrt')), '--hops', str(hops), '--out', str(out), '--n', '5'], env=env)
        sys.exit(rc)


# ------------------------------------------------------------------------------------------------ one target
def violations_of(S, atag):
    fn = S.PLANS / plan_name(atag, 'rrt')
    if not fn.exists():
        return None, None
    p = json.load(open(fn))
    by = {}
    for v in p['recheck']['violations']:
        k = f'{v[1]} | {v[4]} | {v[5]}'
        by.setdefault(k, [v[2], v[3]])
    return p['recheck']['n_violations'], by


def target(a):
    import shelf_sections_lib as S
    import shelf_sections_run as R
    out = Path(a.out)
    pd = out / 'plans'
    S.PLANS = pd
    tg = next(t for k in (a.tag.split('_')[0],) for t in json.load(open(out / 'layouts' / k / 'targets.json'))['targets'] if t['tag'] == a.tag)
    for d in ('results', 'final', 'logs'):
        (pd / d).mkdir(parents=True, exist_ok=True)
    log = pd / 'logs' / f'{a.tag}.log'
    level, carton = tg['level'], tg['carton']
    x = next(it['c'][0] for it in S.CAB['cartons'][f'Shelf_0{level}'] if it['name'] == carton)
    assert abs(x - tg['x']) < 1e-6, 'MEDBOX_GEOM does not match targets.json'
    base_lift = min(max(-0.6235 + (tg['z'] - S.Z_T2), S.LIFT_MIN), S.LIFT_MAX)                  # shelf_sections_lib.default_lift with the target's own centre height
    lifts = []
    for v in ([LIFT_HINT[level]] if level in LIFT_HINT else []) + [base_lift + o for o in ([float(w) for w in os.environ.get(f'RS_LIFTS_L{level}', '').split(',') if w] or LIFT_OFFSETS)]:
        v = round(min(max(v, S.LIFT_MIN), S.LIFT_MAX), 4)
        if v not in lifts:
            lifts.append(v)
    t0 = time.time()
    attempts, result = [], None

    def run(stage, atag, pp, lift, shift, extra=()):
        cmd = [sys.executable, str(Path(__file__).resolve()), 'step', '--stage', stage, '--out', str(out), '--level', str(level), '--carton', carton, '--shift', str(shift), '--lift', str(lift),
               '--sl', str(pp['sl']), '--sr', str(pp['sr']), '--tag', atag, *extra]
        with open(log, 'a') as f:
            f.write(f'\n$ {stage} {atag} (t = {time.time() - t0:.0f} s)\n')
            f.flush()
            try:
                return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT), timeout=min(RESCHED_S if RESCHED_S and stage == 'resched' else 1e9, max(120, TIME_CAP_S - (time.time() - t0) + 60)))
            except subprocess.TimeoutExpired:
                return -9

    def tail():
        lines = [ln for ln in log.read_text().splitlines() if ln.strip()]
        return lines[-1][:250] if lines else ''

    n = 0
    stop = False
    e_list = [float(v) for v in os.environ.get(f'RS_E_LIST_L{level}', '').split(',') if v] or E_LIST          # opt-in: other parking offsets for one level
    for e in e_list:
        if stop:
            break
        shift = round(e + (x - S.X_T2), 6)
        pp = R.pick_params(shift, x)
        if os.environ.get(f'RS_KEEP_SL_L{level}') == '1':                      # opt-in: the left slider stays at its planned place, so the parking offset changes the distance between the arms
            pp['sl'] = S.SL_PLAN
        for lift in lifts:
            rec = dict(e=e, shift=shift, sl=pp['sl'], lift=lift)
            if pp['sl'] < R.sl_min_for(lift) - 1e-9:
                attempts.append(dict(rec, stage='skipped', why=f'left slider {pp["sl"]:+.3f} below the home-pose limit {R.sl_min_for(lift):+.3f} at this lift'))
                continue
            if time.time() - t0 > TIME_CAP_S:
                attempts.append(dict(rec, stage='time cap', why=f'{TIME_CAP_S} s used, remaining combinations not tried'))
                stop = True
                break
            atag = f'{a.tag}_a{n:02d}'
            n += 1
            ta = time.time()
            for stale in (f'{atag}.pkl', f'{atag}.q6_fallback', f'{atag}.hops.json', f'{atag}.l6.json'):      # left by an interrupted earlier run of this target
                (pd / 'cache' / stale).unlink(missing_ok=True)
            rc = run('base', atag, pp, lift, shift)
            if rc != 0:
                blog = pd / 'pick' / f'{atag}_base_log.json'
                fail = (json.load(open(blog)).get('fail') if blog.exists() else None) or dict(stage='crash/timeout', why=f'rc {rc}: {tail()}')
                attempts.append(dict(rec, atag=atag, stage='base', why=f"{fail.get('stage')}: {json.dumps(fail.get('why') or fail.get('rules'), default=str)[:260]}", wall_s=round(time.time() - ta, 1)))
                continue
            rc = run('par', atag, pp, lift, shift)
            nv, by = violations_of(S, atag)
            fallback = (pd / 'cache' / f'{atag}.q6_fallback').exists()
            tried = [dict(stage='par', rc=rc, violations=nv, by_rule=by, q6_straight_line=fallback)]
            used = 'par'
            if nv != 0 and not fallback and (pd / 'cache' / f'{atag}.pkl').exists():
                rc = run('resched', atag, pp, lift, shift)
                if rc == 0:
                    nv, by = violations_of(S, atag)
                tried.append(dict(stage='resched', rc=rc, violations=nv if rc == 0 else None, why=None if rc == 0 else tail()))
                used = 'resched'
            if fallback and (pd / 'cache' / f'{atag}.pkl').exists() and (pd / plan_name(atag, 'rrt')).exists():
                nv = None                                                  # a straight-line left home transit is never executed: cuRobo hop, or no valid L6
                rc = run('l6', atag, pp, lift, shift)
                if rc == 0:
                    rc = run('resched', atag, pp, lift, shift, ('--l6', str(pd / 'cache' / f'{atag}.l6.json')))
                    if rc == 0:
                        nv, by = violations_of(S, atag)
                tried.append(dict(stage='cuRobo L6 + resched', rc=rc, violations=nv, why=None if rc == 0 else 'no valid L6: ' + tail()))
                used = 'cuRobo L6'
            ok = nv == 0
            why = None
            if not ok:
                why = ('no valid L6 (straight-line fallback)' if used == 'cuRobo L6' and nv is None else f'dense check {nv} violations {json.dumps(by)[:200]}' if nv else f'{used} failed: {tail()}')
            attempts.append(dict(rec, atag=atag, stage=used, ok=ok, violations=nv, steps=tried, why=why, wall_s=round(time.time() - ta, 1)))
            if ok:
                shutil.copyfile(pd / plan_name(atag, 'rrt'), pd / 'final' / f'{a.tag}.json')
                result = dict(rec, atag=atag, transits=used, q6_straight_line_first=fallback)
                stop = True
                break
    for at in attempts:                                                    # drop the intermediate files of failed attempts (disk)
        if at.get('atag') and (result is None or at['atag'] != result['atag']):
            for fn in (pd / plan_name(at['atag'], 'base'), pd / plan_name(at['atag'], 'rrt'), pd / 'cache' / f"{at['atag']}.pkl"):
                fn.unlink(missing_ok=True)
    d = dict(tag=a.tag, planned=result is not None, chosen=result, attempts=attempts, wall_s=round(time.time() - t0, 1))
    (pd / 'results' / f'{a.tag}.json').write_text(json.dumps(d, indent=1, default=float))
    print('TARGET', a.tag, 'planned' if result else 'NO PLAN', len(attempts), 'attempts', d['wall_s'], 's', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['target', 'step'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--stage', choices=['base', 'par', 'resched', 'l6'])
    ap.add_argument('--level', type=int)
    ap.add_argument('--carton')
    ap.add_argument('--shift', type=float)
    ap.add_argument('--lift', type=float)
    ap.add_argument('--sl', type=float)
    ap.add_argument('--sr', type=float)
    ap.add_argument('--l6', default='')
    a = ap.parse_args()
    assert os.environ.get('MEDBOX_GEOM'), 'MEDBOX_GEOM must name the layout geometry'
    {'target': target, 'step': cmd_step}[a.cmd](a)


if __name__ == '__main__':
    main()
