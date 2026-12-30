#!/usr/bin/env python3
"""Runner of the random-shelf grasp benchmark (simulation only).  No product data in this file: everything generated goes to --out.
  build   layouts (tools/rand_shelf_build.py, USD venv)
  plan    one planner process per target (tools/rand_shelf_plan.py), <= 3 at a time, nice 19
  exec    Isaac Sim (tests/study_parallel_preseat.py, gates unchanged), one process per run, one at a time, after all planning: A = exact, B = realistic (seeded error / mass / friction)
  report  <out>/report.md + results.csv
  all     plan, exec, report
Resumable (finished items are skipped); <out>/status.json is updated live.  Before each item: wait while a real robot driver runs on this PC, the load is > 10 or / has < 6 GB free.
  nice -n 19 python3 tools/rand_shelf_run.py all --out <dir> --layouts 1,2,3,4 --thirds left,middle,right
"""
import argparse
import csv
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
USD_PY = '/media/farhan/My Passport/igus_nvidia/venvs/usd/bin/python'
ISAAC_PY = '/home/farhan/isaac-sim/python.sh'
SEED = 20261222
THIRDS = ('left', 'middle', 'right')
SIGMA = dict(lat_mm=0.4, depth_mm=0.4, height_mm=0.8, yaw_deg=0.15)          # measured accuracy of the refined wrist estimate
CLIP_SIGMA, MASS_FAC, MU_CC = 2.5, (0.8, 1.2), (0.2, 0.45)
MAX_LOAD, MIN_FREE_GB, ISAAC_TIMEOUT_S, PLAN_TIMEOUT_S = float(os.environ.get('RS_MAX_LOAD') or 10), 6.0, 1800, int(os.environ.get('RS_CAP_S', 900)) + 600
ENV = dict(os.environ, ROS_DOMAIN_ID='170', ROS_LOCALHOST_ONLY='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
_lock = threading.Lock()
_status = dict(stage='', running={}, done={}, waiting='', t_start=time.time())


def status(out, **kw):
    with _lock:
        _status.update(kw)
        _status['updated'] = time.strftime('%F %T')
        tmp = out / 'status.json.tmp'
        tmp.write_text(json.dumps(_status, indent=1, default=float))
        tmp.replace(out / 'status.json')


def real_driver():
    """command line of a robot driver that is not a mock: ros2_control_node / rebel.launch.py on domain 11, 12, 15, 0 or unset (or unreadable environment)"""
    for p in Path('/proc').glob('[0-9]*'):
        try:
            argv = [a for a in (p / 'cmdline').read_bytes().decode(errors='replace').split('\0') if a]
        except OSError:
            continue
        names = [os.path.basename(a) for a in argv[:6]]
        if not ('ros2_control_node' in names or 'rebel.launch.py' in names) or 'hardware_protocol:=mock_hardware' in argv:
            continue
        try:
            env = dict(e.split('=', 1) for e in (p / 'environ').read_bytes().decode(errors='replace').split('\0') if '=' in e)
        except OSError:
            return f'pid {p.name} (environment not readable)'
        if env.get('ROS_DOMAIN_ID', '0') in ('', '0', '11', '12', '15'):
            return f'pid {p.name} {" ".join(names[:3])}'
    return None


def guard(out):
    while True:
        why = None
        drv = real_driver()
        if drv:
            why = f'real robot driver running ({drv})'
        elif os.getloadavg()[0] > MAX_LOAD:
            why = f'load {os.getloadavg()[0]:.1f} > {MAX_LOAD}'
        elif shutil.disk_usage('/').free < MIN_FREE_GB * 1e9:
            why = f'< {MIN_FREE_GB} GB free on /'
        if not why:
            if _status['waiting']:
                status(out, waiting='')
            return
        print('waiting:', why, flush=True)
        status(out, waiting=why)
        time.sleep(30)


def run_group(cmd, log, env, timeout, out=None):
    """run in its own process group (killed by that group on timeout, or when a real robot driver appears); returns the exit code, -9 timeout, -10 stopped for the real robot"""
    with open(log, 'w') as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT), env=env, start_new_session=True, preexec_fn=lambda: os.nice(19 - os.nice(0)))
        t0 = time.time()
        while True:
            try:
                return p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rc = -9 if time.time() - t0 > timeout else (-10 if real_driver() else None)
                if rc is not None:
                    os.killpg(p.pid, signal.SIGTERM)
                    try:
                        p.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
                        p.wait()
                    return rc


def targets(a):
    out = Path(a.out)
    res = []
    for k in a.layouts.split(','):
        for t in json.load(open(out / 'layouts' / f'L{k}' / 'targets.json'))['targets']:
            if t['third'] in a.thirds.split(',') and str(t['level']) in a.levels.split(',') and (not a.tags or t['tag'] in a.tags.split(',')):
                res.append(t)
    return res


def env_for(out, t):
    return dict(ENV, MEDBOX_GEOM=str(out / 'layouts' / f"L{t['layout']}" / 'cabinet_geometry.json'))


def cmd_build(a):
    subprocess.check_call([USD_PY, str(HERE / 'rand_shelf_build.py'), '--out', str(Path(a.out).resolve()), '--boxes', str(Path(a.boxes).resolve()), '--layouts', a.layouts], env=ENV)


def cmd_plan(a):
    out = Path(a.out).resolve()
    (out / 'plans' / 'results').mkdir(parents=True, exist_ok=True)
    (out / 'plans' / 'logs').mkdir(parents=True, exist_ok=True)
    jobs = [t for t in targets(a) if not (out / 'plans' / 'results' / f"{t['tag']}.json").exists()]
    status(out, stage='plan', n_jobs=len(jobs))

    def one(t):
        guard(out)
        tag = t['tag']
        with _lock:
            _status['running'][tag] = time.strftime('%T')
        status(out)
        # ROS humble is needed for PyKDL and the message types
        cmd = ['bash', '-c', 'source /opt/ros/humble/setup.bash; exec python3 "$0" "$@"', str(HERE / 'rand_shelf_plan.py'), 'target', '--out', str(out), '--tag', tag]
        rc = run_group(cmd, out / 'plans' / 'logs' / f'{tag}.runner.log', env_for(out, t), PLAN_TIMEOUT_S)
        fn = out / 'plans' / 'results' / f'{tag}.json'
        r = json.load(open(fn)) if fn.exists() else None
        with _lock:
            _status['running'].pop(tag, None)
            _status['done'][f'plan {tag}'] = 'error rc %s' % rc if r is None else ('planned' if r['planned'] else 'no plan') + f" {r['wall_s']} s"
        status(out)
        print(tag, _status['done'][f'plan {tag}'], flush=True)

    with ThreadPoolExecutor(min(a.workers, 3)) as ex:
        list(ex.map(one, jobs))


def realism_draw(t, geom):
    """seeded per target; the same values for every retry; stored in the result"""
    rng = np.random.default_rng([SEED, t['layout'], t['level'], THIRDS.index(t['third']), 777])
    err = {k: float(np.clip(rng.normal(0.0, s), -CLIP_SIGMA * s, CLIP_SIGMA * s)) for k, s in SIGMA.items()}
    mu = float(rng.uniform(*MU_CC))
    mass = {it['name']: float(rng.uniform(*MASS_FAC)) for it in geom['cartons'][f"Shelf_0{t['level']}"]}
    return dict(seed=[SEED, t['layout'], t['level'], THIRDS.index(t['third']), 777], **err, mu_cc=mu, mass_factor=mass)


def isaac_result(fn):
    if not fn.exists():
        return None
    runs = json.load(open(fn)).get('runs') or [{}]
    return None if 'success' not in runs[0] else runs[0]


def cmd_exec(a):
    out = Path(a.out).resolve()
    d = out / 'isaac'
    d.mkdir(exist_ok=True)
    status(out, stage='exec')
    for t in targets(a):
        tag = t['tag']
        plan = out / 'plans' / 'final' / f'{tag}.json'
        if not plan.exists():
            continue
        lay = out / 'layouts' / f"L{t['layout']}"
        for cond in a.conditions.split(','):
            res = d / f'{tag}_{cond}.json'
            if isaac_result(res):
                continue
            extra = []
            if cond == 'B':
                rl = realism_draw(t, json.load(open(lay / 'cabinet_geometry.json')))
                (d / f'{tag}_B_realism.json').write_text(json.dumps(rl))
                extra = [f"--perturb={rl['lat_mm']:.4f},{rl['depth_mm']:.4f},{rl['yaw_deg']:.4f},{rl['height_mm']:.4f}", '--perturb-about', 'spine', '--height-mode', 'base',
                         '--realism', str(d / f'{tag}_B_realism.json')]
            for attempt in (1, 2):                                          # a crash / timeout is an error, never a fail or pass; retried once
                guard(out)
                while True:
                    free = float(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0])
                    if free >= 6000:
                        break
                    status(out, waiting=f'GPU free {free:.0f} MiB')
                    time.sleep(30)
                status(out, waiting='', running={f'{tag}_{cond}': time.strftime('%T')})
                res.unlink(missing_ok=True)
                cmd = [ISAAC_PY, str(ROOT / 'tests' / 'study_parallel_preseat.py'), '--plan', str(plan), '--scene', str(lay / 'scene.usda'), '--out', str(res), '--tag', '_rs', *extra]
                t0 = time.time()
                with open(out / 'gpu.lock', 'w') as lk:                      # never together with cuRobo
                    import fcntl
                    fcntl.flock(lk, fcntl.LOCK_EX)
                    rc = run_group(cmd, d / f'{tag}_{cond}.log', env_for(out, t), ISAAC_TIMEOUT_S)
                r = isaac_result(res)
                wall = round(time.time() - t0, 1)
                verdict = 'error' if r is None else ('PASS' if r['success'] else 'FAIL ' + ','.join(failed_gates(r)))
                _status['done'][f'exec {tag} {cond}'] = f'{verdict} {wall} s'
                status(out, running={})
                print(tag, cond, verdict, f'rc {rc} {wall} s', flush=True)
                if r is not None:
                    r['process_wall_s'] = wall
                    full = json.load(open(res))
                    full['runs'][0] = r
                    res.write_text(json.dumps(full, indent=1))
                    break


def failed_gates(r):
    return [k for k, v in r['steps'].items() if not v.get('ok', True)] + (['contacts'] if r.get('unexpected_contacts') else [])


def gate_numbers(r):
    out = {k: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r['steps'][k].items() if a != 'ok'} for k in failed_gates(r) if k in r['steps']}
    if r.get('unexpected_contacts'):
        out['contacts'] = r['unexpected_contacts']
    return out


def plan_reason(p):
    """the reason of the attempts, grouped: the most frequent failing stage"""
    c = {}
    for at in p['attempts']:
        if at.get('why'):
            key = at['why'].split(':')[0][:110] if at['stage'] != 'skipped' else 'left slider below the home-pose limit'
            c[key] = c.get(key, 0) + 1
    return '; '.join(f'{v}x {k}' for k, v in sorted(c.items(), key=lambda kv: -kv[1])[:3])


def wilson(k, n, z=1.96):
    if not n:
        return '-'
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f'{k}/{n} = {100 * p:.0f}% [{100 * max(0, c - h):.0f}, {100 * min(1, c + h):.0f}]'


def cmd_report(a):
    out = Path(a.out).resolve()
    rows = []
    for t in targets(a):
        pf = out / 'plans' / 'results' / f"{t['tag']}.json"
        p = json.load(open(pf)) if pf.exists() else None
        h, ln, th = [round(v * 1000, 1) for v in t['dims_m_h_l_t']]
        row = dict(tag=t['tag'], layout=t['layout'], level=t['level'], third=t['third'], box=t['box'], height_mm=h, length_mm=ln, thickness_mm=th, x_m=round(t['x'], 3),
                   wall_mm=round(min(t['dist_left_wall_m'], t['dist_right_wall_m']) * 1000), planned='' if p is None else int(p['planned']), attempts=0 if p is None else len(p['attempts']),
                   plan_s='' if p is None else p['wall_s'], plan_reason='' if p is None or p['planned'] else plan_reason(p),
                   e='' if not (p and p['chosen']) else p['chosen']['e'], lift='' if not (p and p['chosen']) else p['chosen']['lift'], transits='' if not (p and p['chosen']) else p['chosen']['transits'])
        for c in ('A', 'B'):
            r = isaac_result(out / 'isaac' / f"{t['tag']}_{c}.json")
            if p is None:
                v = 'not run'
            elif not p['planned']:
                v = 'NOPLAN'
            elif r is None:
                v = 'error' if (out / 'isaac' / f"{t['tag']}_{c}.log").exists() else 'not run'
            else:
                v = 'PASS' if r['success'] else 'FAIL'
            row[c] = v
            row[f'{c}_gates'] = '' if not r or r['success'] else ','.join(failed_gates(r))
            row[f'{c}_numbers'] = '' if not r or r['success'] else json.dumps(gate_numbers(r))
            row[f'{c}_nb_disp_mm'] = '' if not r else round(r['neighbour_max_disp_mm'], 2)
            row[f'{c}_wall_s'] = '' if not r else r.get('process_wall_s', '')
        rows.append(row)
    if not rows:
        return
    with open(out / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def table(title, key, groups):
        L = ['', f'## {title}', '', f'| {key} | targets | planned | PASS A (95 % Wilson) | PASS B (95 % Wilson) |', '|---|---|---|---|---|']
        for name, sel in groups:
            g = [r for r in rows if sel(r)]
            if not g:
                continue
            cells = []
            for c in ('A', 'B'):
                done = [r for r in g if r[c] in ('PASS', 'FAIL', 'NOPLAN')]
                cells.append(wilson(sum(r[c] == 'PASS' for r in done), len(done)))
            L.append(f"| {name} | {len(g)} | {sum(r['planned'] == 1 for r in g)} | {cells[0]} | {cells[1]} |")
        return L

    md = ['# Random-shelf grasp benchmark (simulation only)', '', f'Targets {len(rows)}; rate = PASS / all targets with a result (a plan failure counts as a fail; "error" runs are not counted).']
    md += table('Per level', 'level', [(lv, lambda r, lv=lv: r['level'] == lv) for lv in (2, 3, 4, 5, 6)] + [('all', lambda r: True)])
    md += table('Thickness', 'mm', [(f'{lo}-{hi}', lambda r, lo=lo, hi=hi: lo <= r['thickness_mm'] < hi) for lo, hi in ((11, 13), (13, 15), (15, 16.5), (16.5, 19))])
    md += table('Length', 'mm', [(f'{lo}-{hi}', lambda r, lo=lo, hi=hi: lo <= r['length_mm'] < hi) for lo, hi in ((230, 245), (245, 256), (256, 270), (270, 300))])
    md += table('Height', 'mm', [(f'{lo}-{hi}', lambda r, lo=lo, hi=hi: lo <= r['height_mm'] < hi) for lo, hi in ((200, 222), (222, 232), (232, 260))])
    md += table('Shelf section', 'third', [(s, lambda r, s=s: r['third'] == s) for s in THIRDS])
    md += table('Distance to the nearer side wall', 'mm', [(f'{lo}-{hi}', lambda r, lo=lo, hi=hi: lo <= r['wall_mm'] < hi) for lo, hi in ((0, 50), (50, 200), (200, 400), (400, 600))])
    for c in ('A', 'B'):
        gates = {}
        for r in rows:
            for g in filter(None, r[f'{c}_gates'].split(',')):
                gates[g] = gates.get(g, 0) + 1
        md += ['', f'## Failing gates, condition {c}', ''] + ([f'* {g}: {n}' for g, n in sorted(gates.items(), key=lambda kv: -kv[1])] or ['* none'])
    md += ['', '## Targets without a plan', ''] + ([f"* {r['tag']} (t {r['thickness_mm']}, l {r['length_mm']}, h {r['height_mm']}, wall {r['wall_mm']} mm): {r['plan_reason']}" for r in rows if r['planned'] == 0] or ['* none'])
    err = [f"* {r['tag']} {c}" for r in rows for c in ('A', 'B') if r[c] == 'error']
    md += ['', '## Errors (crash / timeout)', ''] + (err or ['* none'])
    md += ['', '## All targets', '', '| tag | t / l / h mm | wall mm | planned (attempts, s) | e / lift / transits | A | B |', '|---|---|---|---|---|---|---|']
    for r in rows:
        md.append(f"| {r['tag']} | {r['thickness_mm']} / {r['length_mm']} / {r['height_mm']} | {r['wall_mm']} | {r['planned']} ({r['attempts']}, {r['plan_s']}) | {r['e']} / {r['lift']} / {r['transits']} | {r['A']} {r['A_gates']} | {r['B']} {r['B_gates']} |")
    (out / 'report.md').write_text('\n'.join(md) + '\n')
    print('wrote', out / 'report.md')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'plan', 'exec', 'report', 'all'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--boxes', default='', help='build: box set folder (catalog_boxes.yaml, usd/)')
    ap.add_argument('--tags', default='', help='only these targets')
    ap.add_argument('--layouts', default='1,2,3,4')
    ap.add_argument('--levels', default='2,3,4,5,6')
    ap.add_argument('--thirds', default='left,middle,right')
    ap.add_argument('--conditions', default='A,B')
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    os.nice(19)
    for c in (('plan', 'exec', 'report') if a.cmd == 'all' else (a.cmd,)):
        {'build': cmd_build, 'plan': cmd_plan, 'exec': cmd_exec, 'report': cmd_report}[c](a)


if __name__ == '__main__':
    main()
