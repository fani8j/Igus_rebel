#!/usr/bin/env python3
"""Sim-vs-real image comparison: for a replay run dir that has snap_*_head.png / snap_*_wrist.png (replay_episode.py --snap-steps ...), build
compare_<run>_a.png / _b.png with rows = real head, sim head, real wrist_right, sim wrist (4 + 4 step indices, 480 x 270 cells).
    python make_compare.py --run runs/real_0001_main --images <round2>/episode_images/real_0001 --out runs/compare"""
import argparse
import glob
import os

from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--images", required=True, help="episode_images/real_000N")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    idx = sorted(int(os.path.basename(f).split("_")[1]) for f in glob.glob(os.path.join(a.run, "snap_*_head.png")))
    name = os.path.basename(os.path.normpath(a.run))
    cw, ch = 480, 270
    for part, ids in (("a", idx[:4]), ("b", idx[4:8])):
        if not ids:
            continue
        W = Image.new("RGB", (cw * len(ids), ch * 4))
        for c, i in enumerate(ids):
            tiles = [Image.open(os.path.join(a.images, "head", f"{i:06d}.jpg")), Image.open(os.path.join(a.run, f"snap_{i:06d}_head.png")),
                     Image.open(os.path.join(a.images, "wrist_right", f"{i:06d}.jpg")), Image.open(os.path.join(a.run, f"snap_{i:06d}_wrist.png"))]
            for r, t in enumerate(tiles):
                im = t.convert("RGB").resize((cw, ch))
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, 190, 14], fill=(0, 0, 0))
                d.text((3, 1), f"{['REAL head', 'SIM head', 'REAL wrist_right', 'SIM wrist (assumed cam)'][r]} step {i}", fill=(255, 255, 0))
                W.paste(im, (c * cw, r * ch))
        W.save(os.path.join(a.out, f"compare_{name}_{part}.jpg"), quality=85)


if __name__ == "__main__":
    main()
