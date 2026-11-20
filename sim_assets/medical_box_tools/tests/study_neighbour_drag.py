"""Study 2 (simulation only): how far are the neighbours of a pulled carton dragged out with it?  Isaac Sim 5.1, kinematic suction carrier (tests/sim_study_common.py).
Grid (T2 = shelf 2 accuforce; T5 = shelf 4 angiolite with --targets T2,T5): pull 100 / 130 mm x pull speed 50 / 10 mm/s x carton-carton friction 0.2 / 0.4 / 0.6 x lateral force on EACH immediate
neighbour toward the target 0 / 1 / 3 / 6 N, plus reference rows with the scene's own carton material (0.30 / 0.35) and F = 0 / 6 N.  Friction: physics material of every carton of the shelf is overridden
per case (shelf / cabinet friction stays at the scene's painted_steel 0.25 / 0.30, see sim_study_common.Rig.set_materials).  Side pressure: constant force vector (world X, toward the target) applied to the
rigid body of the left and right immediate neighbour on every physics step (PhysX tensor API apply_forces_and_torques_at_pos, at the centre of mass), from the start of the settle until the end.
After the pull: hold 0.3 s, vent, tool retracts 100 mm and parks aside, 3 s observation (so a neighbour that falls into the gap after the release is seen).
Run (headless, one Isaac instance):
  nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_neighbour_drag.py [--targets T2[,T5]] [--resume]    -> tests/results/sim_neighbour_drag.json (.md via tests/study_report.py drag)
  threshold scan (added after the first grid showed that 1 N already drags the neighbours along):
  nice -n 19 /home/farhan/isaac-sim/python.sh tests/study_neighbour_drag.py --targets T2 --forces 0.1,0.25,0.5 --speeds 50 --resume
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

PULL = (0.100, 0.130)
SPEED = (0.050, 0.010)
MU = (0.2, 0.4, 0.6)
FORCE = (0.0, 1.0, 3.0, 6.0)


def cases(targets, forces=FORCE, speeds=SPEED, scene_rows=True):
    out = []
    for tn in targets:
        for pull, sp, mu, f in itertools.product(PULL, speeds, MU, forces):
            out.append(dict(tname=tn, pull=pull, speed=sp, mu=mu, force=f))
        if scene_rows:
            for pull, sp, f in itertools.product(PULL, speeds, (0.0, 6.0)):
                out.append(dict(tname=tn, pull=pull, speed=sp, mu=None, force=f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default='T2')
    ap.add_argument('--only', default='', help='single case pull_mm,speed_mm_s,mu,force_N (mu "scene" = unchanged) for debugging')
    ap.add_argument('--out', default='sim_neighbour_drag.json')
    ap.add_argument('--resume', action='store_true', help='append to the existing result file, skip cases already in it')
    ap.add_argument('--forces', default='', help='override the side forces (N), e.g. 0.1,0.25,0.5 for the threshold scan (no scene-material reference rows then)')
    ap.add_argument('--speeds', default='', help='override the pull speeds (mm/s), e.g. 50')
    a = ap.parse_args()
    rig = Rig()
    cs = cases(a.targets.split(','), forces=[float(x) for x in a.forces.split(',')] if a.forces else FORCE, speeds=[float(x) / 1000 for x in a.speeds.split(',')] if a.speeds else SPEED, scene_rows=not a.forces)
    if a.only:
        pl, sp, mu, f = a.only.split(',')
        cs = [dict(tname=a.targets.split(',')[0], pull=float(pl) / 1000, speed=float(sp) / 1000, mu=None if mu == 'scene' else float(mu), force=float(f))]
    outp = RESULTS / a.out
    res = json.load(open(outp)) if (a.resume and outp.exists()) else dict(study='neighbour_drag', runs=[])
    done = {json.dumps(r['case'], sort_keys=True) for r in res['runs'] if 'case' in r and 'error' not in r}
    t0 = time.time()
    for i, c in enumerate(cs):
        try:
            R = rig.run_case(c['tname'], mu=c['mu'], side_force=c['force'], pull=c['pull'], speed=c['speed'], release='dwell', series=False, tag='neighbour_drag')
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            R = dict(case=dict(c), error=str(ex))
        if 'case' in R and json.dumps(R['case'], sort_keys=True) in done:
            continue
        res['runs'].append(R)
        nb = R.get('neighbours', {})
        print(f"[{i + 1}/{len(cs)}] {c['tname']} pull {c['pull'] * 1000:.0f} v {c['speed'] * 1000:.0f} mu {c['mu']} F {c['force']}: net_pull {R.get('pull', {}).get('net_pull_mm', 0):.1f} "
              f"closed {R.get('pull', {}).get('status_closed_throughout')} tension {R.get('pull', {}).get('max_pad_tension_N', 0):.2f} nb_dy_max {nb.get('dy_abs_max_mm', 0):.2f} nb_tilt {nb.get('tilt_max_deg', 0):.2f} "
              f"wall {R.get('wall_s', 0):.0f}s total {time.time() - t0:.0f}s", flush=True)
        res['wall_total_s'] = time.time() - t0
        json.dump(res, open(outp, 'w'), indent=1, default=float)
    print('### DONE', flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
