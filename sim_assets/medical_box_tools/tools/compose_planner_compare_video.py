#!/usr/bin/env python3
"""Planner comparison video, C (MoveIt improved) vs D (cuMotion): top row 3q view C | D, bottom row head view C | D, ONE clock, title card, end table card with A (previous planner, reference) / C / D.  NEW script (adapted from
tools/compose_moveit_vs_previous_video.py).  Reads tests/results/planner_compare_T2.json (tools/planner_compare_report.py) and the Isaac videos of tests/study_parallel_preseat.py --record.
  python3 tools/compose_planner_compare_video.py   ->  <VDIR>/planner_compare_T2.mp4, planner_compare_T2_pull_moment.png, planner_compare_T2_table.png
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / 'tests' / 'results'
PLANS = ROOT / 'data' / 'plans'
VDIR = Path('/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/moveit_compare_20261203')
ALL = {
    'A': dict(plan='topdown_T2_v7_single130_parallel_safe_S60_v_ext0.04.json', res='sim_compare_S60.json', video='parallel_T2_safe_S60_v_ext0.04', title='A  Previous planner (S60, reference)', col=(255, 220, 80)),
    'C': dict(plan='topdown_T2_v7_single130_parallel_safe_S60_moveit_v2.json', res='sim_compare_moveit_v2.json', video='parallel_T2_safe_S60_moveit_v2', title='C  MoveIt improved', col=(150, 235, 150)),
    'D': dict(plan='topdown_T2_v7_single130_parallel_safe_S60_cumotion.json', res='sim_compare_cumotion.json', video='parallel_T2_safe_S60_cumotion', title='D  cuMotion (cuRobo)', col=(255, 160, 210)),
}
RUNS = {k: ALL[k] for k in ('C', 'D')}
FPS = 30
SETTLE_FRAMES = 44
CARD_FRAMES = 60
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
FR = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
W, H = 960, 540


def font(p, s):
    return ImageFont.truetype(p, s)


def seg_label(plan, arm, tp):
    segs = plan['arms'][arm]
    if tp < segs[0]['start']:
        return 'home'
    for i, s in enumerate(segs):
        if s['start'] <= tp <= s['start'] + s['duration']:
            return ' '.join(s['name'].split(' ')[:4])
        if i + 1 < len(segs) and s['start'] + s['duration'] < tp < segs[i + 1]['start']:
            return 'waiting'
    return 'done'


class Reader:
    def __init__(self, path, n_skip, n_take):
        self.p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', str(path), '-vf', 'select=gte(n\\,%d)' % n_skip, '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1280x720', '-'], stdout=subprocess.PIPE)
        self.n_take, self.i, self.last = n_take, 0, None

    def next(self):
        if self.i < self.n_take:
            b = self.p.stdout.read(1280 * 720 * 3)
            if len(b) == 1280 * 720 * 3:
                self.last = Image.frombuffer('RGB', (1280, 720), b).resize((W, H), Image.LANCZOS)
                self.i += 1
                return self.last, False
        return self.last, True

    def close(self):
        self.p.stdout.close()
        self.p.kill()
        self.p.wait()


def centered(d, xy, text, f, fill):
    w = d.textlength(text, font=f)
    d.text((xy[0] - w / 2, xy[1]), text, font=f, fill=fill)


def title_card(nb):
    im = Image.new('RGB', (1920, 1080), (14, 18, 26))
    d = ImageDraw.Draw(im)
    centered(d, (960, 290), 'Sample pick T2 · MoveIt improved vs cuMotion (simulation)', font(FB, 62), (255, 255, 255))
    centered(d, (960, 400), 'Medicine shelf pick, carton accuforce_029 (shelf 2), both arms in parallel, S60 timing profile', font(FR, 32), (200, 205, 215))
    centered(d, (960, 450), 'Isaac Sim 5.1, same scene / cameras / nominal run for both plans, one clock (top: 3q view, bottom: head camera)', font(FR, 32), (200, 205, 215))
    y = 560
    for k, r in RUNS.items():
        centered(d, (960, y), ('Left: ' if k == 'C' else 'Right: ') + r['title'], font(FB, 40), r['col'])
        y += 62
    return im


def verdict(e):
    i = e.get('isaac') or {}
    if i.get('success'):
        return 'SUCCESS', (120, 235, 120)
    uc = ', '.join('tool hit cabinet' if k.startswith('SX->cab') else k + ' contact' for k in i.get('unexpected_contacts', []))
    return 'FAIL' + (': ' + uc if uc else ''), (255, 110, 110)


def table_card(nb):
    im = Image.new('RGB', (1920, 1080), (14, 18, 26))
    d = ImageDraw.Draw(im)
    centered(d, (960, 20), 'Sample pick T2: A (reference) vs C MoveIt improved vs D cuMotion', font(FB, 44), (255, 255, 255))
    xs = [30, 640, 1050, 1470]
    y = 96
    d.rectangle([15, y, 1905, y + 44], fill=(40, 48, 64))
    for x, (k, r) in zip(xs[1:], ALL.items()):
        d.text((x, y + 6), r['title'].replace('A  Previous planner (S60, reference)', 'A Reference (S60)').replace('  ', ' '), font=font(FB, 26), fill=r['col'])
    f, fb = font(FR, 23), font(FB, 24)
    C = nb['contenders']

    def g(k, fn, default='-'):
        try:
            return fn(C[k])
        except Exception:
            return default
    rows = [
        ('Carton lifted 50 mm / left arm home', lambda e: f"{e['metrics']['cycle_to_lift_s']:.1f} / {e['metrics']['left_home_s']:.1f} s"),
        ('Joint travel L / R (rad)', lambda e: f"{e['metrics']['arms']['left']['joint_travel_rad']:.1f} / {e['metrics']['arms']['right']['joint_travel_rad']:.1f}"),
        ('Transits L0 / R0 / L6 (s)', lambda e: ' / '.join(f"{e['metrics']['transits'][t]['duration_s']:.1f}" for t in ('L0', 'R0', 'L6'))),
        ('Planning time warm L0/R0/L6 (s)', None),
        ('Planning success N=10 L0/R0/L6', None),
        ('Own checker (15 mm rules)', lambda e: f"{e['own_checker']['n_violations_10ms']} violations"),
        ('MoveIt validity (98 obj, 0.04 s)', lambda e: f"{e['moveit_check']['n_valid']}/{e['moveit_check']['n_states']} valid"),
        ('Isaac Sim nominal run', None),
        ('Isaac: min SX shelf-above / GR', lambda e: f"{e['isaac']['min_clearance_mm'].get('SX.shelf_above', float('nan')):.1f} / {e['isaac']['min_clearance_mm'].get('GR.shelf_above', float('nan')):.1f} mm"),
        ('Isaac: clamp / rise / neighbour', lambda e: f"{e['isaac']['clamp_force_N']:.1f} N / {e['isaac']['carton_rise_mm']:.1f} / {e['isaac']['neighbour_max_disp_mm']:.2f} mm"),
        ('Isaac: tracking error max', lambda e: f"{e['isaac']['tracking_err_max_rad']:.3f} rad"),
    ]
    rs = nb.get('run_stats', {})
    y += 56
    for i, (label, fn) in enumerate(rows):
        if i % 2 == 0:
            d.rectangle([15, y - 6, 1905, y + 62], fill=(22, 28, 40))
        d.text((xs[0], y + 10), label, font=fb, fill=(230, 232, 240))
        for x, k in zip(xs[1:], ALL):
            if label.startswith('Planning time'):
                s = rs.get(k)
                txt = '(not logged)' if k == 'A' else (' / '.join(f"{s[t]['warm_plan_time_s']['mean']:.2f}" for t in ('L0', 'R0', 'L6')) if s else '-')
                col = (255, 240, 190)
            elif label.startswith('Planning success'):
                s = rs.get(k)
                txt = 'n/a (fixed seed)' if k == 'A' else (' / '.join(f"{s[t]['success']}/{s[t]['n']}" for t in ('L0', 'R0', 'L6')) if s else '-')
                col = (255, 240, 190)
            elif label.startswith('Isaac Sim nominal'):
                txt, col = verdict(C[k]) if k in C else ('-', (200, 200, 200))
                txt = txt[:28]
            else:
                txt, col = g(k, fn), (255, 240, 190)
            d.text((x, y + 10), txt, font=f, fill=col)
        y += 74
    d.text((30, 1020), 'Simulation only. A, C, D share the straight contact segments and the S60 re-timing; they differ in the free-space transits L0, R0, L6 and the planner.', font=font(FR, 21), fill=(150, 155, 165))
    d.text((30, 1048), 'Details: tests/results/planner_compare_T2.md', font=font(FR, 21), fill=(150, 155, 165))
    return im


def main():
    nb = json.load(open(RES / 'planner_compare_T2.json'))
    plans = {k: json.load(open(PLANS / r['plan'])) for k, r in RUNS.items()}
    ress = {k: json.load(open(RES / r['res']))['runs'][0] for k, r in RUNS.items()}
    frames = {k: ress[k]['video_frames'] - CARD_FRAMES - SETTLE_FRAMES for k in RUNS}
    n_main = max(frames.values()) + 15
    readers = {(k, v): Reader(VDIR / f"{RUNS[k]['video']}_{v}.mp4", SETTLE_FRAMES, frames[k]) for k in RUNS for v in ('3q', 'head')}
    out = VDIR / 'planner_compare_T2.mp4'
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '26',
                            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    ft, fs, fk = font(FB, 30), font(FR, 22), font(FB, 28)
    pull_still = max(plans[k]['times']['t_pull'] for k in RUNS) + 1.2
    still_i = int(round(pull_still * FPS))
    card = title_card(nb).tobytes()
    for _ in range(3 * FPS):
        enc.stdin.write(card)
    pos = {'C': 0, 'D': 1}
    for i in range(n_main):
        s = i / FPS
        canvas = Image.new('RGB', (1920, 1080), (0, 0, 0))
        for k in RUNS:
            for row, v in enumerate(('3q', 'head')):
                im, done = readers[(k, v)].next()
                canvas.paste(im, (pos[k] * W, row * H))
        d = ImageDraw.Draw(canvas, 'RGBA')
        for k, r in RUNS.items():
            plan, T = plans[k], plans[k]['times']
            wait = ress[k]['timeline_meas']['gate_clamp_wait_s']
            s_k = min(s, frames[k] / FPS)
            tce = T['t_clamp_end']
            tp = s_k if s_k <= tce else (tce if s_k <= tce + wait else s_k - wait)
            for row in range(2):
                x, y = pos[k] * W, row * H
                d.rectangle([x, y, x + W, y + 76], fill=(0, 0, 0, 170))
                d.text((x + 12, y + 6), r['title'] + ('  (head camera)' if row else ''), font=ft, fill=r['col'])
                tt = f't = {s_k:5.1f} s'
                d.text((x + W - 12 - d.textlength(tt, font=ft), y + 6), tt, font=ft, fill=(255, 255, 255))
                d.text((x + 12, y + 46), f"left: {seg_label(plan, 'left', tp)}  |  right: {seg_label(plan, 'right', tp)}", font=fs, fill=(215, 215, 215))
            x = pos[k] * W
            if s >= (T['t_lift_end'] + wait):
                d.rectangle([x + 300, y - H + 90, x + W - 10, y - H + 134], fill=(20, 110, 40, 215))
                d.text((x + 312, y - H + 96), f"CARTON LIFTED 50 mm at {T['t_lift_end'] + wait:.1f} s", font=fk, fill=(255, 255, 255))
            if s >= frames[k] / FPS - 1.0:
                v, col = verdict(nb['contenders'][k])
                d.rectangle([x + 10, H - 52, x + W - 10, H - 8], fill=(0, 0, 0, 200))
                d.text((x + 22, H - 46), 'Isaac: ' + v, font=fk, fill=col)
        d.line([(960, 0), (960, 1080)], fill=(255, 255, 255, 255), width=3)
        d.line([(0, 540), (1920, 540)], fill=(255, 255, 255, 255), width=3)
        if i == still_i:
            canvas.save(VDIR / 'planner_compare_T2_pull_moment.png')
        enc.stdin.write(canvas.tobytes())
    tcard = table_card(nb)
    for _ in range(8 * FPS):
        enc.stdin.write(tcard.tobytes())
    enc.stdin.close()
    enc.wait()
    for r in readers.values():
        r.close()
    tcard.save(VDIR / 'planner_compare_T2_table.png')
    print('wrote', out)


if __name__ == '__main__':
    main()
