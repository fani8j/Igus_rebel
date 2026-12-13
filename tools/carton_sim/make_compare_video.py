#!/usr/bin/env python3
"""2x2 real-vs-sim video: real head | sim head / real wrist_right | sim wrist, 640x480 tiles, 15 fps, one frame per steps.jsonl index.

    python make_compare_video.py --episode <episodes_real/real_0006> --simdir <replay outdir with snap_*_head/wrist.png + replay.csv> --out x.mp4 [--title "..."]

Normally called by `replay_episode.py --compare-video`. Title bar: episode, setup title, t, step, sim LidFront angle (replay.csv column flap_LidFront).
NOTE: the sim wrist panel uses the newer tool's Yahboom camera pose (cam_utils.wrist_view): only approximate for the 10-26 episodes (the LEHF10 assembly's
Yahboom sits ~96 mm to the side).
"""
import argparse
import bisect
import csv
import json
import os
import shutil
import subprocess

from PIL import Image, ImageDraw

W, H, BAR = 640, 480, 24      # round 6: 4:3 tiles (the recorded images are 640 x 480); other aspect ratios are letterboxed


def _tile(img, label):
    img = img.convert("RGB")
    sc = min(W / img.width, H / img.height)
    box = Image.new("RGB", (W, H))
    img = img.resize((max(1, int(img.width * sc)), max(1, int(img.height * sc))))
    box.paste(img, ((W - img.width) // 2, (H - img.height) // 2))
    img = box
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 * len(label) + 10, 18], fill=(0, 0, 0))
    d.text((5, 3), label, fill=(255, 255, 0))
    return img


def make_compare_video(ep_dir, simdir, out, title="", snapdir=None, fps=15, tmpdir=None, flap="LidFront", fitted_wrist=False):
    """Returns the number of frames written. snapdir: where snap_<i>_head/wrist.png are (default simdir); frames go to a temp dir (default under the output's folder), removed afterwards."""
    snapdir = snapdir or simdir
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found")
    tmp = tmpdir or os.path.join(os.path.dirname(os.path.abspath(out)), "_compare_frames")
    os.makedirs(tmp, exist_ok=True)
    angles = {}
    with open(os.path.join(simdir, "replay.csv")) as fh:
        for r in csv.DictReader(fh):
            angles[float(r["t"])] = float(r.get(f"flap_{flap}", "nan"))
    akeys = sorted(angles)
    ts = [json.loads(line)["t"] for line in open(os.path.join(ep_dir, "steps.jsonl")) if line.strip()]
    name = os.path.basename(os.path.normpath(ep_dir))

    def ang(t):
        return angles[akeys[min(bisect.bisect_left(akeys, t), len(akeys) - 1)]] if akeys else None

    n = 0
    try:
        for i, t in enumerate(ts):
            sh, sw = (os.path.join(snapdir, f"snap_{i:06d}_{k}.png") for k in ("head", "wrist"))
            rhp, rwp = (os.path.join(ep_dir, "images", cam, f"{i:06d}.jpg") for cam in ("head", "wrist_right"))
            if not all(os.path.exists(p) for p in (sh, sw, rhp, rwp)):
                continue
            a = ang(t)
            lab = f"t {t:5.1f} s  step {i}" + (f"  sim {flap} {a:6.1f} deg" if a is not None and a == a else "")
            fr = Image.new("RGB", (2 * W, 2 * H + BAR))
            fr.paste(_tile(Image.open(rhp), "REAL head"), (0, BAR))
            fr.paste(_tile(Image.open(sh), "SIM head"), (W, BAR))
            fr.paste(_tile(Image.open(rwp), "REAL wrist (right)"), (0, BAR + H))
            fr.paste(_tile(Image.open(sw), "SIM wrist (fitted tilt)" if fitted_wrist else "SIM wrist (approx. cam pose)"), (W, BAR + H))
            ImageDraw.Draw(fr).text((8, 6), f"{name} vs sim ({title})   {lab}", fill=(255, 255, 255))
            fr.save(os.path.join(tmp, f"f{n:06d}.jpg"), quality=88)
            n += 1
        if n == 0:
            raise RuntimeError("no frames: need snap_*_head/wrist.png and the real images/head, images/wrist_right jpgs")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "f%06d.jpg"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--simdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    print("frames", make_compare_video(a.episode, a.simdir, a.out, a.title))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
