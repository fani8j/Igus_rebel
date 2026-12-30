#!/usr/bin/env python3
"""Batch runner of tests/render_scan_poses.py (simulation only; NEW file): one Isaac instance per section, one at a time (headless, nice 19), then the combined video.
Rules: waits while the free GPU memory is < 6 GB or the 1-min load average is > 10; never started together with cuRobo (run the cuRobo step of L6 left first).
  ROS_DOMAIN_ID=170 ROS_LOCALHOST_ONLY=1 nice -n 19 python3 tests/render_scan_poses_batch.py render [--levels 2,3 --sections left,middle,right --force]
  python3 tests/render_scan_poses_batch.py combine        # title cards + concatenation -> scan_pose_all.mp4 (ffmpeg only, no Isaac)
Outputs in tests/results/shelf_sections/videos/scan_pose/: L<l>_<s>.mp4, stills/L<l>_<s>.png, json/L<l>_<s>.json, logs/, scan_pose_all.mp4
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'tests' / 'results' / 'shelf_sections' / 'videos' / 'scan_pose'
PLANS = ROOT / 'data' / 'plans'
L6L_PLAN = OUT / 'L6_left' / 'plan_scanonly.json'
LEVELS, SECTIONS = (2, 3, 4, 5, 6), ('left', 'middle', 'right')
ENV = dict(os.environ, ROS_DOMAIN_ID='170', ROS_LOCALHOST_ONLY='1')


def plan_for(tag):
    if tag == 'L6_left':
        return L6L_PLAN if (L6L_PLAN.exists() and json.load(open(OUT / 'L6_left' / 'plan_result.json')).get('ok')) else None
    p = PLANS / f'topdown_T2_v7_single130_parallel_shelfsec_{tag}.json'
    return p if p.exists() else None


def gpu_free_mib():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
    return float(out.splitlines()[0])


def wait_ok():
    waited = 0
    while True:
        free, load = gpu_free_mib(), os.getloadavg()[0]
        if load <= 10.0 and free >= 6000:
            return True
        print(f'waiting: load {load:.1f}, GPU free {free:.0f} MiB', flush=True)
        time.sleep(30)
        waited += 30
        if waited > 3600:
            return False


def cmd_render(a):
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    for lv in a.levels.split(','):
        for sec in a.sections.split(','):
            tag = f'L{lv}_{sec}'
            plan = plan_for(tag)
            if plan is None:
                print(tag, 'no plan: skipped', flush=True)
                continue
            if (OUT / f'{tag}.mp4').exists() and (OUT / 'json' / f'{tag}.json').exists() and not a.force:
                print(tag, 'exists: skipped', flush=True)
                continue
            if not wait_ok():
                print('machine busy for 1 h: stop', flush=True)
                return 1
            t0 = time.time()
            with open(OUT / 'logs' / f'{tag}.log', 'w') as f:
                rc = subprocess.call(['nice', '-n', '19', '/home/farhan/isaac-sim/python.sh', 'tests/render_scan_poses.py', '--plan', str(plan), '--tag', tag, '--out-dir', str(OUT)],
                                     stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT), env=ENV, stdin=subprocess.DEVNULL)
            print(tag, 'rc', rc, f'{time.time() - t0:.0f} s', flush=True)
    return 0


def title_card(level, path):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (1920, 1080), (20, 32, 58))
    dr = ImageDraw.Draw(im)
    fb = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 120)
    fm = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 44)
    t1 = f'Shelf level {level}'
    t2 = 'sections left, middle, right: HOME -> capture (scan) pose'
    t3 = 'Isaac Sim, kinematic replay of the planned move, AMR already at the section position, no pick'
    for txt, font, y, col in ((t1, fb, 380, (255, 255, 255)), (t2, fm, 560, (255, 220, 90)), (t3, fm, 630, (200, 200, 200))):
        w = dr.textlength(txt, font=font)
        dr.text(((1920 - w) / 2, y), txt, font=font, fill=col)
    im.save(path)


def cmd_combine(a):
    tmp = OUT / 'tmp_titles'
    tmp.mkdir(exist_ok=True)
    parts = []
    for lv in LEVELS:
        clips = [OUT / f'L{lv}_{s}.mp4' for s in SECTIONS if (OUT / f'L{lv}_{s}.mp4').exists()]
        if not clips:
            continue
        if a.titles:
            png, mp4 = tmp / f'title_L{lv}.png', tmp / f'title_L{lv}.mp4'
            title_card(lv, png)
            subprocess.check_call(['ffmpeg', '-nostdin', '-y', '-loglevel', 'error', '-loop', '1', '-i', str(png), '-t', '1', '-r', '30', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', str(mp4)])
            parts.append(mp4)
        parts += clips
    inputs = []
    for p in parts:
        inputs += ['-i', str(p)]
    flt = ''.join(f'[{i}:v]fps=30,format=yuv420p[v{i}];' for i in range(len(parts))) + ''.join(f'[v{i}]' for i in range(len(parts))) + f'concat=n={len(parts)}:v=1:a=0[out]'
    subprocess.check_call(['ffmpeg', '-nostdin', '-y', '-loglevel', 'error'] + inputs + ['-filter_complex', flt, '-map', '[out]', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', '30',
                                                                                      '-movflags', '+faststart', str(OUT / 'scan_pose_all.mp4')])
    print('combined', OUT / 'scan_pose_all.mp4', 'from', len(parts), 'parts')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['render', 'combine'])
    ap.add_argument('--levels', default='2,3,4,5,6')
    ap.add_argument('--sections', default='left,middle,right')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--titles', action='store_true', help='combine: add a 1 s title card per level')
    a = ap.parse_args()
    os.nice(19)
    sys.exit({'render': cmd_render, 'combine': cmd_combine}[a.cmd](a))


if __name__ == '__main__':
    main()
