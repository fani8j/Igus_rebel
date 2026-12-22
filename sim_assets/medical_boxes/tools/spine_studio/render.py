#!/usr/bin/env python3
"""Typeset a box spine: blank template image + values -> finished spine image.

A template is a folder <templates>/<slug>/ with blank.png and template.json:

  {"line": "...", "slug": "...", "size_px": [W, H], "size_mm": [length, thickness], "sizes": [["2.5","15"], ...],
   "fields": [{"key": "diameter", "type": "text", "box": [x, y, w, h], "sample": "3.0", "font": "Arimo.ttf",
               "axes": {"wght": 700}, "x_scale": 1.0, "color": [r, g, b], "align": "center", "rotate": 0,
               "format": "min1", "max": 120},
              {"key": "barcode", "type": "barcode", "box": [...], "color": [...], "rotate": 0},
              {"key": "udi", "type": "datamatrix", "box": [...], "color": [...]}],
   "ref_pattern": "AB{d10:02d}{l:02d}" | null, "defaults": {"diameter": "3.0", ...}}

box = ink box of the sample text in blank.png pixels.  The text's digit height always fills the box across the reading
direction; along it the text is anchored left / center / right in the box ("align", in reading direction), so "2.75" and
"3.0" get the same digit height.  "max" (px) is the space available along the text; longer text is condensed to fit it.
rotate = counter-clockwise rotation of the text in degrees (0, 90, 270).  Values of missing/empty keys are left blank.
"""
import functools
import hashlib
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "fonts")
SS = 4            # supersampling of the glyphs
CAP_REF = "0123456789"

# ---------------------------------------------------------------- values


def fmt_number(value, fmt):
    """Print a number the way the line prints it.  min1: 3.0 2.75 | dec2: 3.00 | min0: 3 2.5 | int: 15 | *_comma: 2,75"""
    s = str(value).strip()
    if not s:
        return ""
    try:
        v = float(s.replace(",", "."))
    except ValueError:
        return s
    comma = fmt.endswith("_comma")
    f = fmt[:-6] if comma else fmt
    if f == "dec2":
        t = "%.2f" % v
    else:
        t = ("%.3f" % v).rstrip("0").rstrip(".")
        if f == "min1" and "." not in t:
            t += ".0"
    return t.replace(".", ",") if comma else t


def ref_from_pattern(pattern, diameter, length):
    """REF numbers that code the size.  {d10} = diameter*10 rounded down, {d100} = diameter*100, {l} = length.
    pattern: a string, or a dict tried in order: "2.75x20" (exact size), "d==1.5", "d<2", "d>=5", "l<=8", "default".
    Returns "" when nothing applies (then the REF has to be typed in)."""
    if not pattern:
        return ""
    try:
        d, l = float(str(diameter).replace(",", ".")), float(str(length).replace(",", "."))
    except ValueError:
        return ""
    ctx = dict(d10=int(d * 10 + 1e-6), d100=int(round(d * 100)), l=int(round(l)))
    if isinstance(pattern, str):
        return pattern.format(**ctx)
    for k, p in pattern.items():
        if k == "default":
            return p.format(**ctx)
        m = re.match(r"^([dl])(==|<=|>=|<|>)([0-9.]+)$", k)
        if m:
            v, op, n = (d if m.group(1) == "d" else l), m.group(2), float(m.group(3))
            if {"==": abs(v - n) < 1e-6, "<=": v <= n, ">=": v >= n, "<": v < n, ">": v > n}[op]:
                return p.format(**ctx)
        elif "x" in k and [float(t) for t in k.split("x")] == [d, l]:
            return p.format(**ctx)
    return ""


# ---------------------------------------------------------------- glyphs


@functools.lru_cache(maxsize=512)
def load_font(name, size, axes):
    p = name if os.path.isabs(name) else os.path.join(FONTS, name)
    f = ImageFont.truetype(p, size, layout_engine=0)
    if axes:
        want = dict(axes)
        vals = []
        for ax in f.get_variation_axes():
            tag = ax_tag(ax["name"])
            vals.append(min(max(want.get(tag, ax["default"]), ax["minimum"]), ax["maximum"]))
        f.set_variation_by_axes(vals)
    return f


def ax_tag(n):
    n = n.decode() if isinstance(n, bytes) else str(n)
    return {"weight": "wght", "width": "wdth", "optical size": "opsz", "slant": "slnt", "italic": "ital"}.get(n.lower(), n.lower())


def text_mask(text, font, axes, digit_h, x_scale=1.0, tracking=0.0):
    """Ink mask (float 0..1) of the text; digits are digit_h px high.  Returns (mask, top) with top = ink top relative
    to the digit top (negative = above), so commas and capitals keep their place."""
    ax = tuple(sorted((axes or {}).items()))
    probe = load_font(font, 400, ax)
    b = probe.getbbox("0", anchor="ls")
    px = max(8, int(round(400.0 * digit_h * SS / (b[3] - b[1]))))
    f = load_font(font, px, ax)
    ref = f.getbbox("0", anchor="ls")
    pad = px
    if tracking:
        w = int(sum(f.getlength(c) for c in text) + tracking * digit_h * SS * max(0, len(text) - 1))
    else:
        w = int(f.getlength(text))
    im = Image.new("L", (w + 2 * pad, 3 * px), 0)
    dr = ImageDraw.Draw(im)
    base = 2 * px
    if tracking:
        x = pad
        for c in text:
            dr.text((x, base), c, fill=255, font=f, anchor="ls")
            x += f.getlength(c) + tracking * digit_h * SS
    else:
        dr.text((pad, base), text, fill=255, font=f, anchor="ls")
    bb = im.getbbox()
    if bb is None:
        return np.zeros((1, 1), np.float32), 0
    dtop = base + ref[1]
    # keep whole output pixels relative to the digit top
    y0 = dtop - int(np.ceil((dtop - bb[1]) / SS)) * SS if bb[1] < dtop else dtop
    y1 = y0 + int(np.ceil((bb[3] - y0) / SS)) * SS
    x1 = bb[0] + int(np.ceil((bb[2] - bb[0]) / SS)) * SS
    im = im.crop((bb[0], y0, x1, y1))
    ow, oh = max(1, int(round(im.width / SS * x_scale))), max(1, (y1 - y0) // SS)
    im = im.resize((ow, oh), Image.BOX if x_scale == 1.0 else Image.LANCZOS)
    return np.asarray(im, np.float32) / 255.0, (y0 - dtop) // SS


C128 = ("212222 222122 222221 121223 121322 131222 122213 122312 132212 221213 221312 231212 112232 122132 122231 113222 "
        "123122 123221 223211 221132 221231 213212 223112 312131 311222 321122 321221 312212 322112 322211 212123 212321 "
        "232121 111323 131123 131321 112313 132113 132311 211313 231113 231311 112133 112331 132131 113123 113321 133121 "
        "313121 211331 231131 213113 213311 213131 311123 311321 331121 312113 312311 332111 314111 221411 431111 111224 "
        "111422 121124 121421 141122 141221 112214 112412 122114 122411 142112 142211 241211 221114 413111 241112 134111 "
        "111242 121142 121241 114212 124112 124211 411212 421112 421211 212141 214121 412121 111143 111341 131141 114113 "
        "114311 411113 411311 113141 114131 311141 411131 211412 211214 211232 2331112").split()


def code128(text):
    codes = [104] + [ord(c) - 32 for c in text if 32 <= ord(c) < 127]
    codes.append((codes[0] + sum(i * c for i, c in enumerate(codes[1:], 1))) % 103)
    codes.append(106)
    bits = []
    for c in codes:
        for i, w in enumerate(C128[c]):
            bits += [1 - i % 2] * int(w)
    return np.array(bits, np.float32)


def bar_mask(text, w, h):
    bits = code128(text)
    k = 16
    row = np.repeat(bits, k)
    im = Image.fromarray((np.tile(row, (4, 1)) * 255).astype(np.uint8)).resize((w, 4), Image.BOX)
    return np.tile(np.asarray(im, np.float32)[:1] / 255.0, (h, 1))


def dm_mask(text, w, h, n=22):
    """DataMatrix look-alike (finder pattern + seeded cells); it does not decode."""
    rs = np.random.RandomState(int(hashlib.md5(text.encode()).hexdigest()[:8], 16))
    g = (rs.rand(n, n) > 0.5).astype(np.uint8)
    g[:, 0] = 1
    g[-1, :] = 1
    g[0, :] = [1 - i % 2 for i in range(n)]
    g[:, -1] = [i % 2 for i in range(n)]
    return np.asarray(Image.fromarray(g * 255).resize((n * 16, n * 16), Image.NEAREST).resize((w, h), Image.BOX), np.float32) / 255.0


# ---------------------------------------------------------------- compose


def _blend(img, mask, x, y, color):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + mask.shape[1]), min(H, y + mask.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    m = mask[y0 - y:y1 - y, x0 - x:x1 - x, None]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m) + np.asarray(color, np.float32) * m


def draw_field(img, f, text, k=1.0):
    x, y, w, h = [v * k for v in f["box"]]
    rot = int(f.get("rotate", 0)) % 360
    if f["type"] in ("barcode", "datamatrix"):
        X0, Y0, X1, Y1 = int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))
        if f["type"] == "barcode":
            m = bar_mask(text, X1 - X0, Y1 - Y0) if rot in (0, 180) else bar_mask(text, Y1 - Y0, X1 - X0).T
        else:
            m = dm_mask(text, X1 - X0, Y1 - Y0)
        _blend(img, m, X0, Y0, f["color"])
        return
    along, across = (w, h) if rot in (0, 180) else (h, w)
    m, top = text_mask(text, f["font"], f.get("axes"), across, f.get("x_scale", 1.0), f.get("tracking", 0.0))
    limit = f.get("max")
    if limit and m.shape[1] > limit * k:
        m, top = text_mask(text, f["font"], f.get("axes"), across,
                           f.get("x_scale", 1.0) * limit * k / m.shape[1], f.get("tracking", 0.0))
    off = {"left": 0.0, "center": (along - m.shape[1]) / 2.0, "right": along - m.shape[1]}[f.get("align", "left")]
    mh, mw = m.shape
    if rot == 0:
        px, py = x + off, y + top
    elif rot == 90:            # reads bottom to top
        m = np.rot90(m, 1)
        px, py = x + top, y + h - off - mw
    elif rot == 270:           # reads top to bottom
        m = np.rot90(m, -1)
        px, py = x + w - top - mh, y + off
    else:
        m = np.rot90(m, 2)
        px, py = x + w - off - mw, y + h - top - mh
    _blend(img, m, int(round(px)), int(round(py)), f["color"])


def load_template(folder):
    t = json.load(open(os.path.join(folder, "template.json"), encoding="utf-8"))
    t["folder"] = folder
    return t


def field_text(t, f, values):
    v = values.get(f["key"], "")
    v = "" if v is None else str(v)
    if f["key"] in ("diameter", "length"):
        return fmt_number(v, f.get("format", "int"))
    if f["type"] in ("barcode", "datamatrix"):
        if v:
            return v
        t = "".join(str(values.get(k) or "") for k in ("ref", "lot", "date")) + "%sX%s" % (values.get("diameter", ""), values.get("length", ""))
        if f["type"] == "barcode":          # as many characters as give bars of a usual width (about 1.7 px of the blank)
            n = max(8, int(max(f["box"][2:]) / (1.7 * 11)) - 3)
            t = (t * (n // max(1, len(t)) + 1))[:n]
        return t
    return v


def render(t, values, scale=1.0, blank=None):
    """values: diameter, length, ref, lot, date, mfg, sn (strings).  Returns a PIL RGB image."""
    im = blank or Image.open(os.path.join(t["folder"], "blank.png"))
    im = im.convert("RGB")
    if scale != 1.0:
        im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.LANCZOS)
    a = np.asarray(im, np.float32).copy()
    for f in t["fields"]:
        s = field_text(t, f, values)
        if s:
            draw_field(a, f, s, scale)
    return Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))
