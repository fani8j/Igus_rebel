#!/usr/bin/env python3
"""Planner comparison video from the robot's OWN cameras (simulation only).  NEW script (helpers imported from tools/compose_planner_compare_video.py, which is unchanged).
Top row: LEFT WRIST camera (Gemini 305 on the suction tool, 1280 x 800 = 16:10) C | D; bottom row: HEAD camera (Gemini 336 on the stand, real intrinsics, 1280 x 720 = 16:9) C | D; one clock; same overlays as
planner_compare_T2.mp4 (contender titles, current segment labels, carton-lifted banner, Isaac verdict), title card and end table card.  1920 x 1080, no aspect distortion: the 16:10 wrist image is scaled to the cell
HEIGHT (864 x 540) and centred (2 x 48 px dark side bars), nothing is cropped; the head image fits the 960 x 540 cell exactly.
Inputs: Isaac renders of  tests/study_parallel_preseat.py --record --views wrist,head --head-real-k --clean --tag _cam  (planner_compare_T2.md, "Task A" commands).
  python3 tools/compose_planner_compare_cameras.py  ->  <VDIR>/planner_compare_T2_cameras.mp4, planner_compare_T2_cameras_pull_moment.png, planner_compare_T2_cameras_table.png
"""
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compose_planner_compare_video as base  # noqa: E402
from compose_planner_compare_video import font, FB, FR, seg_label, centered, table_card, verdict, ALL, RES, PLANS, VDIR, FPS, SETTLE_FRAMES, CARD_FRAMES  # noqa: E402

RUNS = {k: dict(ALL[k], res=ALL[k]['res'].replace('.json', '_cam.json'), video=ALL[k]['video'] + '_cam') for k in ('C', 'D')}
CELL = (960, 540)
VIEWS = {'wrist': (1280, 800), 'head': (1280, 720)}


def fit_font(d, text, path, size, max_w):
    while size > 14 and d.textlength(text, font=font(path, size)) > max_w:
        size -= 2
    return font(path, size)


class Reader:
    def __init__(self, path, size, n_skip, n_take):
        self.size = size
        w, h = size
        s = min(CELL[0] / w, CELL[1] / h)                                      # aspect preserved: scale to fit the cell
        self.out = (int(round(w * s)), int(round(h * s)))
        self.p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-i', str(path), '-vf', 'select=gte(n\\,%d)' % n_skip, '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-'], stdout=subprocess.PIPE)
        self.n_take, self.i, self.last = n_take, 0, None

    def next(self):
        w, h = self.size
        if self.i < self.n_take:
            b = self.p.stdout.read(w * h * 3)
            if len(b) == w * h * 3:
                self.last = Image.frombuffer('RGB', (w, h), b).resize(self.out, Image.LANCZOS)
                self.i += 1
                return self.last, False
        return self.last, True

    def close(self):
        self.p.stdout.close()
        self.p.kill()
        self.p.wait()


def title_card():
    im = Image.new('RGB', (1920, 1080), (14, 18, 26))
    d = ImageDraw.Draw(im)
    maxw = 1920 - 2 * 90                                                        # the text must stay inside the frame with a margin
    lines = [('Sample pick T2: MoveIt improved vs cuMotion (simulation)', FB, 60, (255, 255, 255), 290),
             ('Seen by the robot\'s own cameras: left wrist (Gemini 305, top) and head (Gemini 336, bottom)', FR, 32, (200, 205, 215), 400),
             ('Medicine shelf pick, carton accuforce_029 (shelf 2), both arms in parallel, S60 timing profile', FR, 32, (200, 205, 215), 450),
             ('Isaac Sim 5.1, same scene and nominal run for both plans, one clock', FR, 32, (200, 205, 215), 500)]
    for text, path, size, col, y in lines:
        centered(d, (960, y), text, fit_font(d, text, path, size, maxw), col)
    y = 600
    for k, r in RUNS.items():
        text = ('Left: ' if k == 'C' else 'Right: ') + r['title']
        centered(d, (960, y), text, fit_font(d, text, FB, 40, maxw), r['col'])
        y += 62
    return im


def main():
    nb = json.load(open(RES / 'planner_compare_T2.json'))
    plans = {k: json.load(open(PLANS / r['plan'])) for k, r in RUNS.items()}
    ress = {k: json.load(open(RES / r['res']))['runs'][0] for k, r in RUNS.items()}
    for k in RUNS:
        assert ress[k]['success'], k
    frames = {k: ress[k]['video_frames'] - CARD_FRAMES - SETTLE_FRAMES for k in RUNS}
    n_main = max(frames.values()) + 15
    readers = {(k, v): Reader(VDIR / f"{RUNS[k]['video']}_{v}.mp4", VIEWS[v], SETTLE_FRAMES, frames[k]) for k in RUNS for v in VIEWS}
    out = VDIR / 'planner_compare_T2_cameras.mp4'
    enc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '24',
                            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)], stdin=subprocess.PIPE)
    ft, fs, fk = font(FB, 30), font(FR, 22), font(FB, 28)
    pull_still = max(plans[k]['times']['t_pull'] for k in RUNS) + 1.2
    still_i = int(round(pull_still * FPS))
    card = title_card()
    card.save(VDIR / 'planner_compare_T2_cameras_title.png')
    for _ in range(3 * FPS):
        enc.stdin.write(card.tobytes())
    pos = {'C': 0, 'D': 1}
    for i in range(n_main):
        s = i / FPS
        canvas = Image.new('RGB', (1920, 1080), (8, 10, 14))
        for k in RUNS:
            for row, v in enumerate(('wrist', 'head')):
                im, done = readers[(k, v)].next()
                if im is not None:
                    canvas.paste(im, (pos[k] * CELL[0] + (CELL[0] - im.size[0]) // 2, row * CELL[1] + (CELL[1] - im.size[1]) // 2))
        d = ImageDraw.Draw(canvas, 'RGBA')
        for k, r in RUNS.items():
            plan, T = plans[k], plans[k]['times']
            wait = ress[k]['timeline_meas']['gate_clamp_wait_s']
            s_k = min(s, frames[k] / FPS)
            tce = T['t_clamp_end']
            tp = s_k if s_k <= tce else (tce if s_k <= tce + wait else s_k - wait)
            for row in range(2):
                x, y = pos[k] * CELL[0], row * CELL[1]
                d.rectangle([x, y, x + CELL[0], y + 76], fill=(0, 0, 0, 170))
                d.text((x + 12, y + 6), r['title'] + ('  (head camera)' if row else '  (wrist camera)'), font=fit_font(d, r['title'] + '  (wrist camera)', FB, 30, 650), fill=r['col'])
                tt = f't = {s_k:5.1f} s'
                d.text((x + CELL[0] - 12 - d.textlength(tt, font=ft), y + 6), tt, font=ft, fill=(255, 255, 255))
                d.text((x + 12, y + 46), f"left: {seg_label(plan, 'left', tp)}  |  right: {seg_label(plan, 'right', tp)}", font=fs, fill=(215, 215, 215))
            x = pos[k] * CELL[0]
            if s >= (T['t_lift_end'] + wait):
                d.rectangle([x + 300, 90, x + CELL[0] - 10, 134], fill=(20, 110, 40, 215))
                d.text((x + 312, 96), f"CARTON LIFTED 50 mm at {T['t_lift_end'] + wait:.1f} s", font=fk, fill=(255, 255, 255))
            if s >= frames[k] / FPS - 1.0:
                v, col = verdict(nb['contenders'][k])
                v = 'SUCCESS' if ress[k]['success'] else 'FAIL'
                d.rectangle([x + 10, CELL[1] - 52, x + CELL[0] - 10, CELL[1] - 8], fill=(0, 0, 0, 200))
                d.text((x + 22, CELL[1] - 46), 'Isaac: ' + v, font=fk, fill=(120, 235, 120) if v == 'SUCCESS' else (255, 110, 110))
        d.line([(960, 0), (960, 1080)], fill=(255, 255, 255, 255), width=3)
        d.line([(0, 540), (1920, 540)], fill=(255, 255, 255, 255), width=3)
        if i == still_i:
            canvas.save(VDIR / 'planner_compare_T2_cameras_pull_moment.png')
        enc.stdin.write(canvas.tobytes())
    tcard = table_card(nb)
    for _ in range(8 * FPS):
        enc.stdin.write(tcard.tobytes())
    enc.stdin.close()
    enc.wait()
    for r in readers.values():
        r.close()
    tcard.save(VDIR / 'planner_compare_T2_cameras_table.png')
    print('wrote', out)


if __name__ == '__main__':
    main()
