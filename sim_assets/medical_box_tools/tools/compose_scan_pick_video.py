#!/usr/bin/env python3
"""Video of the scan-then-pick run from the robot's own cameras + a 3/4 context view (simulation only).  NEW script.
Isaac recording: tests/study_parallel_preseat.py --record --views 3q,wrist,head --clean --head-real-k --no-tiled (one mp4 per view).  Layout 1920x1080: 3/4 view (top left), left wrist camera
Gemini 305 (top right, 16:10 scaled to the cell height, side bars), head camera Gemini 336 (bottom left), caption / timing panel (bottom right).  Captions per scan pose, refinement stop and pick phase come from the plan
(plan['scan'] log + segment names).  Title card at the start, timing card at the end.
  python3 tools/compose_scan_pick_video.py --plan <plan.json> --result tests/results/<sim json> --video-base parallel_T2_<variant><tag> --out <mp4> --title "..."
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

PLANS = HERE.parent / 'data' / 'plans'
FPS, SETTLE, CARD = 30, 45, 60
CELL = (960, 540)
VIEWS = {'3q': (1280, 720), 'wrist': (1280, 800), 'head': (1280, 720)}


def caption(plan, tp):
    sc = plan['scan']
    for h in sc['log']:
        if h['hop'].startswith('S'):
            i = int(h['hop'][1:]) + 1
            n = len([x for x in sc['log'] if x['hop'].startswith('S')])
            lv = h.get('level', '?')
            if tp < h['t_end']:
                return f"SCAN {i}/{n}: arm + lift move to the scan pose (shelf level {lv})", (255, 220, 80)
            if tp < h['t_end'] + sc['dwell_s']:
                return f"SCAN {i}/{n}: wrist camera capture, shelf level {lv} (0.6 s)", (120, 235, 120)
    L0 = next(s for s in plan['arms']['left'] if s['name'].startswith('L0 '))
    if tp < L0['start'] + L0['duration']:
        return 'REFINE: left arm moves to the 0.2 m wrist stop (placed at the scan estimate)', (255, 220, 80)
    if tp < L0['start'] + L0['duration'] + 0.6:
        return 'REFINE: wrist look at 0.2 m (capture 0.6 s)', (120, 235, 120)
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
    ap.add_argument('--vdir', default='/media/farhan/My Passport/igus_nvidia/scratch_usd/videos/moveit_compare_20261203')
    ap.add_argument('--out', required=True)
    ap.add_argument('--title', required=True)
    ap.add_argument('--sub', default='')
    ap.add_argument('--still-at', type=float, default=-1.0, help='plan time (s) of a still')
    a = ap.parse_args()
    plan = json.load(open(PLANS / a.plan if not Path(a.plan).is_absolute() else a.plan))
    res = json.load(open(a.result))['runs'][0]
    vdir = Path(a.vdir)
    frames = res['video_frames'] - CARD - SETTLE
    wait = res['timeline_meas']['gate_clamp_wait_s']
    T = plan['times']
    readers = {v: Reader(vdir / f'{a.video_base}_{v}.mp4', VIEWS[v], SETTLE, frames) for v in VIEWS}
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '24', '-pix_fmt', 'yuv420p',
                            '-movflags', '+faststart', a.out], stdin=subprocess.PIPE)
    card = title_card(a.title, [s for s in a.sub.split('|') if s])
    for _ in range(3 * FPS):
        enc.stdin.write(card.tobytes())
    ft, fs, fk = font(FB, 30), font(FR, 24), font(FB, 28)
    sc = plan['scan']
    L0 = next(s for s in plan['arms']['left'] if s['name'].startswith('L0 '))
    miles = [(f"scan pose {int(h['hop'][1:]) + 1} captured (level {h.get('level')})", h['t_end'] + 0.3) for h in sc['log'] if h['hop'].startswith('S')]
    miles += [('refinement look at the 0.2 m stop', L0['start'] + L0['duration'] + 0.3), ('pull starts', T['t_pull']), ('carton lifted 50 mm', T['t_lift_end'])]
    for i in range(frames + 15):
        s = i / FPS
        tce = T['t_clamp_end']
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
        d.text((px + 20, py + 14), f't = {min(tp, plan["t_end"]):5.1f} s', font=ft, fill=(255, 255, 255))
        words, line, y = txt.split(' '), '', py + 62
        for w in words:
            if d.textlength(line + ' ' + w, font=fk) > 900:
                d.text((px + 20, y), line, font=fk, fill=col)
                line, y = w, y + 36
            else:
                line = (line + ' ' + w).strip()
        d.text((px + 20, y), line, font=fk, fill=col)
        y = py + 200
        for name, tm in miles:
            done = tp >= tm
            d.text((px + 20, y), ('[x] ' if done else '[ ] ') + name + f'   {tm:5.1f} s', font=fs, fill=(120, 235, 120) if done else (150, 155, 165))
            y += 30
        if s >= frames / FPS - 1.0:
            d.rectangle([px + 10, 1080 - 56, 1910, 1076], fill=(0, 0, 0, 200))
            d.text((px + 20, 1080 - 50), 'Isaac: ' + ('SUCCESS' if res['success'] else 'FAIL'), font=fk, fill=(120, 235, 120) if res['success'] else (255, 110, 110))
        d.line([(960, 0), (960, 1080)], fill=(255, 255, 255, 255), width=3)
        d.line([(0, 540), (1920, 540)], fill=(255, 255, 255, 255), width=3)
        if a.still_at >= 0 and i == int(round((a.still_at) * FPS)):
            canvas.save(str(Path(a.out).with_suffix('')) + '_still.png')
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    enc.wait()
    for r in readers.values():
        r.close()
    print('wrote', a.out)


if __name__ == '__main__':
    main()
