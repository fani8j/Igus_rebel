"""Study 1 (simulation only): does a partly pulled carton stay standing when the suction lets go?  Isaac Sim 5.1, kinematic suction carrier (tests/sim_study_common.py).
Grid per shelf (T2 = shelf 2 accuforce, T5 = shelf 4 angiolite): proud 0/10/15 mm x pull 100/115/130 mm x target mass 0.10/0.15 kg, release = tool at rest 0.3 s then vent ('dwell');
plus the same grid with the 'dynamic' release (vent on the last step of the pull ramp, no dwell).  After the vent the tool retracts 100 mm, parks 300 mm aside, 3 s observation.
Run (headless, one Isaac instance):
  nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_release_tip.py [--targets T2,T5] [--quick] [--only proud,pull,mass,release]   -> tests/results/sim_release_tip.json (+ .md via tests/study_report.py release)
"""
import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_study_common import Rig, RESULTS     # noqa: E402

PROUD = (0.0, 0.010, 0.015)
PULL = (0.100, 0.115, 0.130)
MASS = (0.10, 0.15)


def cases(targets):
    out = []
    for tn in targets:
        for proud, pull, m in itertools.product(PROUD, PULL, MASS):
            out.append(dict(tname=tn, proud=proud, pull=pull, mass=m, release='dwell'))
        for proud, pull, m in itertools.product(PROUD, PULL, MASS):
            out.append(dict(tname=tn, proud=proud, pull=pull, mass=m, release='dynamic'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default='T2,T5')
    ap.add_argument('--only', default='', help='single case: proud_mm,pull_mm,mass,release  e.g. 15,130,0.15,dynamic (debug)')
    ap.add_argument('--out', default='sim_release_tip.json')
    ap.add_argument('--resume', action='store_true', help='skip cases already in the output file')
    a = ap.parse_args()
    rig = Rig()
    cs = cases(a.targets.split(','))
    if a.only:
        p_, l_, m_, r_ = a.only.split(',')
        cs = [dict(tname=a.targets.split(',')[0], proud=float(p_) / 1000, pull=float(l_) / 1000, mass=float(m_), release=r_)]
    outp = RESULTS / a.out
    res = json.load(open(outp)) if (a.resume and outp.exists()) else dict(study='release_tip', runs=[])
    done = {json.dumps(r['case'], sort_keys=True) for r in res['runs'] if 'case' in r} if a.resume else set()
    t0 = time.time()
    for i, c in enumerate(cs):
        try:
            R = rig.run_case(c['tname'], proud=c['proud'], mass=c['mass'], pull=c['pull'], release=c['release'], tag='release_tip')
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            R = dict(case=dict(c), error=str(ex))
        key = json.dumps(R['case'], sort_keys=True) if 'case' in R else ''
        if 'error' not in R and key in done:
            continue
        res['runs'].append(R)
        rl = R.get('release', {})
        print(f"[{i + 1}/{len(cs)}] {c['tname']} proud {c['proud'] * 1000:.0f} pull {c['pull'] * 1000:.0f} m {c['mass']} {c['release']}: net_pull {R.get('pull', {}).get('net_pull_mm', 0):.1f} margin {R.get('pull', {}).get('com_margin_to_shelf_edge_mm', 0):.1f} "
              f"tilt_final {rl.get('tilt_x_final_deg', 0):.2f} tilt_max {rl.get('tilt_x_max_after_release_deg', 0):.2f} drop {rl.get('com_drop_mm', 0):.2f} move {rl.get('movement_after_release_mm', 0):.2f} fell {rl.get('fell_off')} "
              f"wall {R.get('wall_s', 0):.0f}s total {time.time() - t0:.0f}s", flush=True)
        res['wall_total_s'] = time.time() - t0
        json.dump(res, open(outp, 'w'), indent=1, default=float)
    print('### DONE', flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
