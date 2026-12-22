#!/usr/bin/env python3
"""Turn a finished master spine into a blank template: find the ink of each listed text, match a font, erase it.

    python3 make_templates.py --spec spec.json --out LINES_DIR [--only slug,slug]

spec.json: {"<slug>": {"line":.., "variant":.., "master": "<png>", "size_mm":[L,T], "sizes":[..], "ref_pattern":..,
  "defaults": {..}, "fields":[{"key","text","rect":[x0,y0,x1,y1] rough, "align","rotate","format","max","type",
  "fonts":[optional short list], "ink":"dark"|"light"}], "erase":[[x0,y0,x1,y1],..]}}
rect is in master pixels; it must hold the whole text and nothing else, on one flat colour.
"""
import argparse
import json
import multiprocessing
import os

import cv2
import numpy as np
from PIL import Image

import render as R

VAR = {"OpenSans.ttf": [75, 87, 100], "Roboto.ttf": [75, 87, 100], "NotoSans.ttf": [75, 87, 100], "Archivo.ttf": [75, 87, 100, 112],
       "EncodeSans.ttf": [75, 87, 100], "SourceSans3.ttf": [None], "Inter.ttf": [None], "Dosis.ttf": [None], "MavenPro.ttf": [None],
       "Arimo.ttf": [None], "RobotoMono.ttf": [None]}
WGHT = [400, 500, 600, 700, 800]


def candidates(only=None):
    for f in sorted(os.listdir(R.FONTS)):
        if not f.endswith(".ttf") or (only and not any(f.startswith(o) for o in only)):
            continue
        if f in VAR:
            for wd in VAR[f]:
                for wg in WGHT:
                    ax = {"wght": wg}
                    if wd:
                        ax["wdth"] = wd
                    yield f, ax
        else:
            yield f, None


def flat_bg(img, r):
    """Panel colour of the rect: the colour that fills most of it, its border counting most."""
    x0, y0, x1, y1 = r
    p = img[y0:y1, x0:x1].astype(np.int32)
    ring = np.concatenate([p[:2].reshape(-1, 3), p[-2:].reshape(-1, 3), p[:, :2].reshape(-1, 3), p[:, -2:].reshape(-1, 3)])
    p = p.reshape(-1, 3)
    q = (p // 16) @ np.array([256, 16, 1])
    v, n = np.unique(q, return_counts=True)
    best, res = -1, None
    for c in v[np.argsort(-n)[:6]]:
        c = np.median(p[q == c], axis=0)
        near = np.abs(p - c).max(axis=1) < 22
        w = near.mean() + 2 * (np.abs(ring - c).max(axis=1) < 22).mean()
        if w > best:
            best, res = w, np.median(p[near], axis=0)
    return res


def refine(img, r, rot=None, pad=2):
    """Exact rect of the ink that belongs to a rough rect.  Text (rot given): characters of digit height plus the marks
    between them; frames, neighbours and smaller print such as "mm" are left out.  Codes (rot None): everything inside."""
    H, W = img.shape[:2]
    m = 60
    x0, y0, x1, y1 = max(0, r[0] - m), max(0, r[1] - m), min(W, r[2] + m), min(H, r[3] + m)
    bg = flat_bg(img, r)
    d = np.linalg.norm(img[y0:y1, x0:x1].astype(np.float32) - bg, axis=2)
    core = d[r[1] - y0:r[3] - y0, r[0] - x0:r[2] - x0]
    n, _, st, _ = cv2.connectedComponentsWithStats((d > 0.35 * np.percentile(core, 99)).astype(np.uint8), connectivity=8)
    c = []
    for i in range(1, n):
        cx, cy, cw, ch, ca = st[i]
        b = (cx + x0, cy + y0, cx + x0 + cw, cy + y0 + ch)
        ix = max(0, min(b[2], r[2]) - max(b[0], r[0])) * max(0, min(b[3], r[3]) - max(b[1], r[1]))
        if ca >= 3 and ix >= 0.55 * cw * ch:
            c.append(b)
    if rot is not None:
        c = [b for b in c if sum(b[0] < (o[0] + o[2]) / 2 < b[2] and b[1] < (o[1] + o[3]) / 2 < b[3] for o in c if o is not b) < 2]
    if rot is not None:
        i0, j0 = (1, 0) if rot in (0, 180) else (0, 1)          # across, along
        big = max(b[i0 + 2] - b[i0] for b in c)
        main = [b for b in c if b[i0 + 2] - b[i0] >= 0.65 * big]
        lo, hi = min(b[i0] for b in main), max(b[i0 + 2] for b in main)
        al, ah = min(b[j0] for b in main), max(b[j0 + 2] for b in main)
        t = 0.3 * big
        c = main + [b for b in c if b not in main and b[i0] >= lo - t and b[i0 + 2] <= hi + t and al <= b[j0] and b[j0 + 2] <= ah]
    k = np.array(c)
    return [max(0, int(k[:, 0].min()) - pad), max(0, int(k[:, 1].min()) - pad), min(W, int(k[:, 2].max()) + pad), min(H, int(k[:, 3].max()) + pad)]


def room(img, box, rot, align, bg):
    """Free length along the text around its box, up to the next ink or panel edge."""
    x, y, w, h = [int(round(v)) for v in box]
    if rot in (0, 180):
        band, a, b = img[max(0, y):y + h].astype(np.float32), x, x + w
    else:
        band, a, b = img[:, max(0, x):x + w].astype(np.float32).transpose(1, 0, 2), y, y + h
    bad = (np.linalg.norm(band - bg, axis=2) > 45).any(axis=0)
    l = a
    while l > 0 and not bad[l - 1]:
        l -= 1
    r = b
    while r < len(bad) and not bad[r]:
        r += 1
    before, after = a - l, r - b
    if rot == 90:
        before, after = after, before
    gap = 5
    n = b - a
    if align == "center":
        return n + 2 * max(0, min(before, after) - gap)
    return n + max(0, (after if align == "left" else before) - gap)


def ink_of(img, r):
    """soft ink mask (0..1), ink colour, background of a rect"""
    x0, y0, x1, y1 = r
    p = img[y0:y1, x0:x1].astype(np.float32)
    bg = flat_bg(img, r)
    d = np.linalg.norm(p - bg, axis=2)
    top = np.percentile(d, 99.5)
    if top < 40:
        raise ValueError("no ink in rect %s" % (r,))
    core = d > 0.85 * top
    col = np.median(p[core], axis=0)
    v = col - bg
    a = np.clip(((p - bg) @ v) / float(v @ v), 0, 1)
    return a, col, bg


def tight(a, th=0.35):
    ys, xs = np.where(a > th)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def score_font(text, mask, font, axes):
    """mask: ink crop, reading direction horizontal, tight.  Returns (score, x_scale, digit box top, digit height)."""
    H, W = mask.shape
    m0, top = R.text_mask(text, font, axes, 100.0)            # digits 100 px high
    ih = m0.shape[0]
    dh = H * 100.0 / ih
    m, top = R.text_mask(text, font, axes, dh)
    xs = W / float(m.shape[1])
    a = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA if m.shape[1] > W else cv2.INTER_LINEAR)
    b = mask
    best = -1
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            s = np.roll(np.roll(a, dx, 1), dy, 0)
            iou = np.minimum(s, b).sum() / max(1e-6, np.maximum(s, b).sum())
            best = max(best, iou)
    return best - 0.45 * abs(np.log(xs)), xs, best, -top, dh


def match(text, mask, only=None):
    res = []
    for f, ax in candidates(only):
        try:
            s, xs, iou, t, dh = score_font(text, mask, f, ax)
        except Exception:
            continue
        res.append((s, f, ax, xs, iou, t, dh))
    res.sort(key=lambda r: -r[0])
    return res


def erase(img, r, bg):
    """Fill with the panel colour, blended from the four sides so that no patch edge shows."""
    x0, y0, x1, y1 = r
    H, W = img.shape[:2]
    h, w = y1 - y0, x1 - x0
    f = img.astype(np.float32)

    def side(line):
        line = np.where(np.abs(line - bg).max(axis=1, keepdims=True) > 10, bg, line).astype(np.float32)
        return cv2.GaussianBlur(line[:, None, :], (1, 25), 6).reshape(line.shape) if len(line) > 3 else line
    up, dn = side(f[max(0, y0 - 1), x0:x1]), side(f[min(H - 1, y1), x0:x1])
    lf, rt = side(f[y0:y1, max(0, x0 - 1)]), side(f[y0:y1, min(W - 1, x1)])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = [1 / (yy + 1), 1 / (h - yy), 1 / (xx + 1), 1 / (w - xx)]
    val = [np.broadcast_to(up[None], (h, w, 3)), np.broadcast_to(dn[None], (h, w, 3)),
           np.broadcast_to(lf[:, None], (h, w, 3)), np.broadcast_to(rt[:, None], (h, w, 3))]
    tot = sum(d ** 2 for d in dist)
    out = sum((d ** 2)[..., None] * v for d, v in zip(dist, val)) / tot[..., None]
    img[y0:y1, x0:x1] = np.clip(out + 0.5, 0, 255).astype(np.uint8)


GROUP = {"diameter": "size", "length": "size"}


def joint(jobs):
    """One font per group (size cells / small print): the best sum of scores over the group's texts."""
    tot = {}
    for text, m, only in jobs:
        for s, f, ax, xs, iou, t, dh in match(text, m, only):
            k = (f, tuple(sorted((ax or {}).items())))
            tot.setdefault(k, []).append(s)
    n = max(len(v) for v in tot.values())
    k = max((k for k in tot if len(tot[k]) == n), key=lambda k: sum(tot[k]))
    return k[0], dict(k[1]) or None


def build(slug, s, out, base):
    img = np.asarray(Image.open(os.path.join(base, s["master"])).convert("RGB")).copy()
    H, W = img.shape[:2]
    if "crop" in s:                       # slot inside a bigger master sheet
        x, y, w, h = s["crop"]
        img = img[y:y + h, x:x + w].copy()
        H, W = img.shape[:2]
    blank = img.copy()
    jobs = {}
    for f in s["fields"]:
        if f.get("type", "text") == "text":
            r = [int(v) for v in f["rect"]]
            r = refine(img, [max(0, r[0]), max(0, r[1]), min(W, r[2]), min(H, r[3])], f.get("rotate", 0))
            a, _, _ = ink_of(img, r)
            x0, y0, x1, y1 = tight(a)
            m = np.rot90(a[y0:y1, x0:x1], {0: 0, 90: -1, 270: 1}[f.get("rotate", 0)]).copy()
            f["_g"] = f.get("group", GROUP.get(f["key"], "small"))
            jobs.setdefault(f["_g"], []).append((f["text"], m, f.get("fonts")))
    fonts = {g: joint(j) for g, j in jobs.items()}
    fields, rep = [], []
    for f in s["fields"]:
        r = [int(v) for v in f["rect"]]
        typ, rot = f.get("type", "text"), f.get("rotate", 0)
        r = refine(img, [max(0, r[0]), max(0, r[1]), min(W, r[2]), min(H, r[3])], rot if typ == "text" else None)
        a, col, bg = ink_of(img, r)
        x0, y0, x1, y1 = tight(a)
        g = {"key": f["key"], "type": typ, "color": [int(round(c)) for c in col], "rotate": rot}
        if typ == "text":
            m = a[y0:y1, x0:x1]
            m = np.rot90(m, {0: 0, 90: -1, 270: 1}[rot]).copy()
            font, ax = fonts[f["_g"]]
            sc, xs, iou, t, dh = score_font(f["text"], m, font, ax)
            h, w = m.shape
            t, dh = float(t), float(dh)                       # digit band inside the ink box (across the text)
            bx = [r[0] + x0, r[1] + y0, x1 - x0, y1 - y0]
            if rot == 0:
                bx[1] += t; bx[3] = dh
            elif rot == 90:
                bx[0] += t; bx[2] = dh
            else:
                bx[0] += (bx[2] - t - dh); bx[2] = dh
            g.update(box=[round(float(v), 1) for v in bx], sample=f["text"], font=font, axes=ax, x_scale=round(float(xs), 3),
                     align=f.get("align", "left"))
            for k in ("format", "max"):
                if k in f:
                    g[k] = f[k]
            rep.append("%-9s %-16s iou %.2f xs %.2f  %s %s" % (f["key"], f["text"], iou, xs, font, ax or ""))
        else:
            g["box"] = [int(r[0] + x0), int(r[1] + y0), int(x1 - x0), int(y1 - y0)]
        fields.append(g)
        erase(blank, r, bg)
    for g, f in zip(fields, s["fields"]):
        if g["type"] == "text" and "max" not in g:
            x, y, w, h = [int(round(v)) for v in g["box"]]
            g["max"] = int(room(blank, g["box"], g["rotate"], g["align"], flat_bg(blank, [max(0, x), max(0, y), x + w, y + h])))
    for r in s.get("erase", []):
        r = [int(v) for v in r]
        erase(blank, r, flat_bg(img, r))
    d = os.path.join(out, slug)
    os.makedirs(d, exist_ok=True)
    Image.fromarray(blank).save(os.path.join(d, "blank.png"))
    t = {"line": s["line"], "variant": s.get("variant", ""), "slug": slug, "size_px": [W, H], "size_mm": s["size_mm"], "sizes": s.get("sizes", []),
         "fields": fields, "ref_pattern": s.get("ref_pattern"), "defaults": s["defaults"]}
    json.dump(t, open(os.path.join(d, "template.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    t["folder"] = d
    Image.fromarray(np.vstack([img, np.full((4, W, 3), 255, np.uint8), blank, np.full((4, W, 3), 255, np.uint8),
                               np.asarray(R.render(t, s["defaults"]))])).save(os.path.join(d, "check.png"))
    return rep


def one(job):
    cv2.setNumThreads(1)
    try:
        return "== %s\n" % job[0] + "\n".join("   " + l for l in build(*job))
    except Exception as ex:
        return "== %s\n   FAILED %s: %s" % (job[0], type(ex).__name__, ex)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    spec = json.load(open(a.spec, encoding="utf-8"))
    jobs = [(k, v, a.out, os.path.dirname(os.path.abspath(a.spec))) for k, v in spec.items() if not a.only or k in a.only.split(",")]
    with multiprocessing.Pool(min(4, len(jobs))) as pool:
        for out in pool.imap(one, jobs):
            print(out, flush=True)


if __name__ == "__main__":
    main()
