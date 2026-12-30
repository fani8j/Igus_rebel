#!/usr/bin/env python3
"""Video of the FRONTAL linear-sweep scan-then-pick run (T2) from the robot's own cameras + a 3/4 context view (simulation only).  NEW script (same layout / style as tools/compose_scan_pick_video.py).
Isaac recording: tests/study_parallel_frontal_amr.py --record --views 3q,wrist,head --clean --head-real-k --no-tiled.  Layout 1920x1080: 3/4 view (top left), left wrist camera Gemini 305 (top right), head camera Gemini 336
(bottom left), caption / chapter / live readout panel (bottom right).  Captions, chapters and the AMR shift / slider readouts come from the plan (plan['scan'], plan['amr'], plan['slider_segments']).
  python3 tools/compose_scan_frontal_video.py --plan <plan.json> --result tests/results/<sim json> --video-base <base> --vdir <dir> --out <mp4> --lin tests/results/scan_frontal_T2_video_lin.json
Writes <out> (+ <out>.chapters.json with the chapter times in the video, and a poster JPG next to it).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compose_planner_compare_video import font, FB, FR, seg_label, centered  # noqa: E402
from compose_planner_compare_cameras import fit_font, Reader  # noqa: E402
from scan_frontal_video import shift_at  # noqa: E402
import scan_pick_lib as sl  # noqa: E402

PLANS = HERE.parent / 'data' / 'plans'
FPS, SETTLE, CARD = 30, 45, 60
CARD_S = 3
CELL = (960, 540)
VIEWS = {'3q': (1280, 720), 'wrist': (1280, 800), 'head': (1280, 720)}


def chapters(plan):
    sc = plan['scan']
    sw1, sw2 = sc['sweeps']
    amr = next(h for h in sc['log'] if h['hop'] == 'amr_back')
    L0 = next(s for s in plan['arms']['left'] if s['name'].startswith('L0 '))
    T = plan['times']
    return [('Arm to the scan line (AMR shifted)', 0.0), ('Linear scan 1 (AMR shifted +%.2f m)' % sc['amr_shift_m'], sw1['t_start']), ('AMR moves back to its nominal pose', amr['t_start']),
            ('Linear scan 2 (nominal pose, T2 in view)', sw2['t_start']), ('Arm to the pick stage', L0['start']), ('S60 pick: pull', T['t_pull']), ('Carton lifted 50 mm', T['t_lift_end'])]


def caption(plan, tp):
    sc = plan['scan']
    sw1, sw2 = sc['sweeps']
    amr = next(h for h in sc['log'] if h['hop'] == 'amr_back')
    L0 = next(s for s in plan['arms']['left'] if s['name'].startswith('L0 '))
    if tp < sw1['t_start'] - 0.2:
        return 'SCAN 1/2 (AMR shifted +%.2f m): arm moves to the frontal sweep start' % sc['amr_shift_m'], (255, 220, 80)
    if tp < sw1['t_end']:
        return 'SCAN 1/2: straight 0.145 m line along the shelf, camera stays frontal (roll = pitch = yaw = 0)', (120, 235, 120)
    if tp < amr['t_start']:
        return 'SCAN 1/2 done (right part of the shelf captured)', (120, 235, 120)
    if tp < sw2['t_start'] - 0.2:
        return 'AMR moves back %.2f m to the nominal pose (rigid base translation, arm held)' % sc['amr_shift_m'], (255, 220, 80)
    if tp < sw2['t_end']:
        return 'SCAN 2/2 (nominal pose): straight line back along the shelf, camera frontal, T2 in view', (120, 235, 120)
    if tp < L0['start'] + L0['duration']:
        return 'Left arm moves to the S60 pick stage', (255, 220, 80)
    return 'PICK (S60): left: %s | right: %s' % (seg_label(plan, 'left', tp), seg_label(plan, 'right', tp)), (255, 255, 255)


def title_card(title, sub):
    im = Image.new('RGB', (1920, 1080), (14, 18, 26))
    d = ImageDraw.Draw(im)
    centered(d, (960, 330), title, fit_font(d, title, FB, 58, 1740), (255, 255, 255))
    for k, t in enumerate(sub):
        centered(d, (960, 450 + 52 * k), t, fit_font(d, t, FR, 32, 1740), (200, 205, 215))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--result', required=True)
    ap.add_argument('--video-base', required=True)
    ap.add_argument('--vdir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lin', default='')
    ap.add_argument('--title', required=True)
    ap.add_argument('--sub', default='')
    ap.add_argument('--poster-at', type=float, default=-1.0, help='plan time (s) of the poster still')
    a = ap.parse_args()
    plan = json.load(open(PLANS / a.plan if not Path(a.plan).is_absolute() else a.plan))
    res = json.load(open(a.result))['runs'][0]
    lin = json.load(open(a.lin)) if a.lin else None
    vdir = Path(a.vdir)
    frames = res['video_frames'] - CARD - SETTLE
    wait = res['timeline_meas']['gate_clamp_wait_s']
    T = plan['times']
    tce = T['t_clamp_end']
    readers = {v: Reader(vdir / f'{a.video_base}_{v}.mp4', VIEWS[v], SETTLE, frames) for v in VIEWS}
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '26', '-pix_fmt', 'yuv420p',
                            '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)
    card = title_card(a.title, [s for s in a.sub.split('|') if s])
    for _ in range(CARD_S * FPS):
        enc.stdin.write(card.tobytes())
    ft, fs, fk = font(FB, 30), font(FR, 22), font(FB, 28)
    chs = chapters(plan)

    def to_video(tp):
        return CARD_S + tp + (wait if tp > tce else 0.0)
    json.dump([dict(label=l, t_plan_s=round(t, 2), t_video_s=round(to_video(t), 2)) for l, t in chs], open(str(a.out) + '.chapters.json', 'w'), indent=1)
    poster_i = int(round(a.poster_at * FPS)) if a.poster_at >= 0 else -1
    for i in range(frames + 15):
        s = i / FPS
        tp = s if s <= tce else (tce if s <= tce + wait else s - wait)
        canvas = Image.new('RGB', (1920, 1080), (8, 10, 14))
        for v, pos in (('3q', (0, 0)), ('wrist', (960, 0)), ('head', (0, 540))):
            im, _ = readers[v].next()
            if im is not None:
                canvas.paste(im, (pos[0] + (CELL[0] - im.size[0]) // 2, pos[1] + (CELL[1] - im.size[1]) // 2))
        d = ImageDraw.Draw(canvas, 'RGBA')
        for (x, y), nm in (((0, 0), '3/4 view'), ((960, 0), 'left wrist camera (Gemini 305)'), ((0, 540), 'head camera (Gemini 336)')):
            d.rectangle([x, y, x + 960, y + 40], fill=(0, 0, 0, 170))
            d.text((x + 12, y + 5), nm, font=font(FB, 24), fill=(255, 255, 255))
        px, py = 960, 540
        d.rectangle([px, py, 1920, 1080], fill=(18, 22, 32))
        txt, col = caption(plan, tp)
        d.text((px + 20, py + 12), f't = {min(tp, plan["t_end"]):5.1f} s', font=ft, fill=(255, 255, 255))
        sh = shift_at(plan, tp)
        d.text((px + 230, py + 16), f'AMR shift {sh:+.3f} m    slider {sl.slider_value(plan, tp):+.3f} m', font=fs, fill=(170, 200, 255))
        words, line, y = txt.split(' '), '', py + 56
        for w in words:
            if d.textlength(line + ' ' + w, font=fk) > 900:
                d.text((px + 20, y), line, font=fk, fill=col)
                line, y = w, y + 34
            else:
                line = (line + ' ' + w).strip()
        d.text((px + 20, y), line, font=fk, fill=col)
        y = py + 168
        for k, (name, tm) in enumerate(chs):
            done = tp >= tm and (k + 1 >= len(chs) or tp < chs[k + 1][1])
            past = tp >= tm
            d.text((px + 20, y), ('[>] ' if done else ('[x] ' if past else '[ ] ')) + name + f'   {tm:5.1f} s', font=fs, fill=(255, 220, 80) if done else ((120, 235, 120) if past else (150, 155, 165)))
            y += 28
        if lin:
            y += 6
            l_ = lin['sweeps']
            d.text((px + 20, y), 'sweep straightness (commanded, FK): %.2f mm, camera orientation vs frontal: %.3f deg' % (max(r['max_dev_from_fitted_line_mm'] for r in l_), max(r['max_orient_dev_from_frontal_deg'] for r in l_)), font=font(FR, 20), fill=(200, 205, 215))
        if s >= frames / FPS - 1.0:
            d.rectangle([px + 10, 1080 - 56, 1910, 1076], fill=(0, 0, 0, 200))
            d.text((px + 20, 1080 - 50), 'Isaac: ' + ('SUCCESS' if res['success'] else 'FAIL'), font=fk, fill=(120, 235, 120) if res['success'] else (255, 110, 110))
        d.line([(960, 0), (960, 1080)], fill=(255, 255, 255, 255), width=3)
        d.line([(0, 540), (1920, 540)], fill=(255, 255, 255, 255), width=3)
        if poster_i >= 0 and i == poster_i:
            canvas.save(str(Path(a.out).with_suffix('')) + '_poster.jpg', quality=88)
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    enc.wait()
    for r in readers.values():
        r.close()
    print('wrote', a.out)


if __name__ == '__main__':
    main()
