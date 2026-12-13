#!/usr/bin/env python3
"""Overlay JPGs of the cut-inspection ground truth on the real photos (READ-ONLY on the dataset).

    python3 make_overlays.py --root "<.../cut_inspection>" --out "<.../cut_inspection_derived/overlays>" [--box box_...] [--band-mm 12]

Per box <out>/<box>/:  left_face.jpg, left_face_mask.jpg, right_face.jpg, right_face_mask.jpg, top.jpg, top_mask.jpg, top_zoom.jpg, top_mask_zoom.jpg (carton top, ~1280 px wide), overview.jpg, index.json.
Face bands are drawn only where the carton is in view (cin_mask.face_visible_range, depth); the mm mapping is unchanged.
The mask is derived from truth.json (the ground truth): red = uncut, green = cut, thin outline, legend with box / line / truth summary.
Directions: faces count mm from the BACK end of the top edge, top_seam from seam_start (the left-arm end); both are the direction of the
view's line_px (cin_mask.py).  A line without truth draws nothing ("no truth" in the legend).  Operator-painted masks
(after/<view>_uncut_mask.png) are not drawn; their agreement with the truth is written to index.json.  Line geometry: cin_mask.resolve_view
(faces: depth-detected edge, else predicted; top: projected seam, refined onto the slit when consistent).  The dataset is never written (the
edge caches are not written either); the person-removed scene (<derived>/person_removed/<box>/scene_color.png) is used for the top view if present.
Tape window (faces): <derived>/tape_annotations.json (tape extent read from the photos) if it has the face ("annotated"; "manual_line" = the
line itself was drawn by hand, cin_mask.manual_face_view), else the old snapshot crossing +-60 mm (--tape-half-mm, "crossing_pm60").  Face
label rule: the face is UNCUT if the truth has any uncut interval overlapping the OLD crossing +-60 mm window, else CUT; the whole tape window
gets that label (the hand-measured mm may overshoot, kept as truth_uncut_mm), the rest of the face is "ignored (no tape)" (thin grey dashed
band, no label).  The top seam keeps its full length and the truth intervals.
Writes <out>/labels_tape.json (cut_inspection_labels_tape/v1: per box / line length_mm, tape_window_mm or label_span_mm, uncut_mm, cut_mm,
ignore_mm) and the same fields under lines.<line>.labels_tape in each index.json.  Faces without snapshot points: "no_tape_window", skipped.
Also writes <out>/contact_sheet.jpg when more than one box was processed.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import cin_mask as M  # noqa: E402
import truth as T  # noqa: E402

RED, GREEN, WHITE, YELLOW = (40, 40, 235), (60, 200, 60), (255, 255, 255), (0, 215, 255)
LAYOUT = (("left_face", "left_face", "left_face"), ("right_face", "right_face", "right_face"), ("scene", "top", "top_seam"))   # (view, file stem, line)


def _read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _outline(canvas, mask, color):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(canvas, cs, -1, color, 1, cv2.LINE_AA)


def _legend(img, lines):
    f, sc, th = cv2.FONT_HERSHEY_SIMPLEX, max(0.5, img.shape[1] / 1900.0 * 0.9), 1
    h = int(30 * sc / 0.6)
    pad = 8
    wmax = max(cv2.getTextSize(t, f, sc, th)[0][0] for t, _ in lines)
    cv2.rectangle(img, (0, 0), (wmax + 2 * pad + 22, h * len(lines) + pad), (0, 0, 0), -1)
    for i, (t, c) in enumerate(lines):
        cv2.rectangle(img, (pad, pad + i * h - 2), (pad + 14, pad + i * h + 12), c, -1)
        cv2.putText(img, t, (pad + 22, pad + i * h + 11), f, sc, WHITE, th, cv2.LINE_AA)


def clip_intervals(iv, lo, hi):
    """(inside [lo, hi], outside parts) of a list of mm intervals."""
    ins, out = [], []
    for a, b in iv:
        if min(b, hi) > max(a, lo):
            ins.append([max(a, lo), min(b, hi)])
        if a < lo and min(b, lo) - a > 0.5:
            out.append([a, min(b, lo)])
        if b > hi and b - max(a, hi) > 0.5:
            out.append([max(a, hi), b])
    return ins, out


GREY = (150, 150, 150)
DASH_MM = 8.0


def draw_ignored(out, view, pieces, band_mm):
    """Thin dashed grey band + 'ignored (no tape)' over the given mm pieces (labels stop there)."""
    s0, s1 = view["span_mm"]
    for a, b in pieces:
        a, b = max(a, s0), min(b, s1)
        if b - a < 1.0:
            continue
        dashes = [[x, min(x + DASH_MM, b)] for x in np.arange(a, b, 2 * DASH_MM)]
        m = M.render_mask(view, dashes, view["size_wh"], band_mm * 0.35)
        lay = out.copy()
        lay[m > 0] = GREY
        out[:] = cv2.addWeighted(lay, 0.6, out, 0.4, 0)
        if b - a >= 25.0:
            p = M.mm_to_px(view, 0.5 * (a + b))
            if p:
                cv2.putText(out, "ignored (no tape)", (int(p[0]) + 6, int(p[1]) - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1, cv2.LINE_AA)


def draw_band(img, view, uncut, length_mm, band_mm, visible=None, window=None):
    """img with the band of the whole line: red where uncut, green where cut (uncut None -> nothing drawn).  `visible` = [lo, hi] mm that are
    drawn at all (the carton in view); `window` = [lo, hi] tape window: colours only there, a grey dashed band marks the rest (ignored).
    `uncut` must already be limited to the window.  Returns (image, uncut mm outside the drawn range)."""
    out = img.copy()
    hidden = []
    if uncut is not None:
        s0, s1 = view["span_mm"]
        L = min(float(length_mm or s1), s1)
        lo, hi = (max(s0, visible[0]), min(L, visible[1])) if visible else (s0, L)
        if window:
            draw_ignored(out, view, [q for p in M.subtract_intervals([s0, L], [window]) for q in M.intersect_intervals([p], lo, hi)], band_mm)
            lo, hi = max(lo, window[0]), min(hi, window[1])
            if hi <= lo:
                return out, []
        uncut, hidden = clip_intervals(uncut, lo, hi)
        whole = M.render_mask(view, [[lo, hi]], view["size_wh"], band_mm)
        red = M.render_mask(view, uncut, view["size_wh"], band_mm)
        green = cv2.bitwise_and(whole, cv2.bitwise_not(red))
        lay = out.copy()
        lay[green > 0] = GREEN
        lay[red > 0] = RED
        out = cv2.addWeighted(lay, 0.45, out, 0.55, 0)
        _outline(out, green, GREEN)
        _outline(out, red, RED)
        for a, b in uncut:                                    # mm labels at the interval ends
            for mm_ in (a, b):
                p = M.mm_to_px(view, min(max(mm_, s0), s1))
                if p:
                    cv2.circle(out, (int(p[0]), int(p[1])), 3, YELLOW, -1, cv2.LINE_AA)
    return out, hidden


def _summary(rec):
    if not rec:
        return "no truth"
    if rec.get("fully_cut"):
        return f"fully cut (length {rec['length_mm']:.0f} mm)"
    st = ", ".join(f"{a:.0f}-{b:.0f}" for a, b in rec["uncut_mm"])
    return f"uncut {st} mm ({100 * rec.get('uncut_fraction', 0):.0f}%)"


def _carton_box(view, adir, shape, margin=0.08):
    """Pixel box (x0, y0, x1, y1) around the carton top: the projected snapshot corners + the seam, plus a margin."""
    pts = [p for p in view["line_px"] if p]
    snap = _read(os.path.join(adir, "snapshot.json")) or {}
    try:
        world = [[snap[k][a] for a in ("x", "y", "z")] for k in ("back_left", "back_right", "front_right", "front_left")]
        pts += [p for p in M.project_world(view["meta"], world) if p]
    except (KeyError, TypeError, ValueError, IndexError):
        pass
    P = np.array(pts, float)
    H, W = shape[:2]
    x0, y0 = P.min(0)
    x1, y1 = P.max(0)
    mx, my = margin * (x1 - x0) + 30, margin * (x1 - x0) + 30
    return (max(0, x0 - mx), max(0, y0 - my), min(W, x1 + mx), min(H, y1 + my))


def _zoom(img, box, width=1280):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    c = img[y0:y1, x0:x1]
    s = min(width / c.shape[1], 4.0)
    return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def _fit(img, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    c = np.zeros((h, w, 3), np.uint8)
    c[:r.shape[0], :r.shape[1]] = r
    return c


def _fmt(iv):
    return ", ".join(f"{a:.0f}-{b:.0f}" for a, b in iv) or "none"


def process_box(root, out_root, box, band_mm=M.BAND_MM, derived=None, tape_half_mm=M.TAPE_HALF_MM, annotations=None):
    bdir, adir = os.path.join(root, box), os.path.join(root, box, "after")
    truth = _read(os.path.join(bdir, "truth.json")) or {}
    tl = dict(truth.get("lines") or {})
    # operator answers that fill in / override truth.json without touching the dataset: <derived>/truth_corrections.json
    corr = ((_read(os.path.join(derived or "", "truth_corrections.json")) or {}).get("boxes") or {}).get(box) or {}
    for ln, crec in corr.items():
        tl[ln] = dict(crec, corrected=True)
    if annotations is None:
        annotations = M.load_tape_annotations(derived)
    ann = annotations.get(box) or {}
    odir = os.path.join(out_root, box)
    os.makedirs(odir, exist_ok=True)
    snap = _read(os.path.join(adir, "snapshot.json"))
    rec = {"box": box, "band_mm": band_mm, "tape_half_mm": tape_half_mm, "truth_file": bool(truth), "lines": {}}
    tiles = {}
    for vname, stem, line in LAYOUT:
        pr = os.path.join(derived or "", "person_removed", box, "scene_color.png") if vname == "scene" else ""
        use_pr = bool(pr) and os.path.isfile(pr)
        v = M.resolve_view(adir, vname, tape_annotation=ann.get(line), tape_half_mm=tape_half_mm)                      # the refinement looks at the original photo (a pasted-over person breaks it)
        photo = os.path.join(adir, vname + "_color.png")
        entry = {"view": vname, "photo": vname + "_color.png"}
        rec["lines"][line] = entry
        if v is None or not os.path.isfile(photo):
            entry["status"] = "no view / photo"
            continue
        img = cv2.imread(pr if use_pr else photo)
        if img is None:
            entry["status"] = "photo unreadable"
            continue
        if use_pr:
            entry["photo"] = "person_removed/" + box + "/scene_color.png"
        r = tl.get(line)
        unc = M.truth_intervals(r)
        length = r["length_mm"] if r else v["span_mm"][1]
        window, lab, unc_w = None, None, unc
        if r:
            if v["kind"] == "face":
                window = v.get("tape_window_mm")
                cw = v.get("crossing_window_mm")
                entry["tape_crossing_mm"] = None if M.tape_crossing_mm(snap, line) is None else round(M.tape_crossing_mm(snap, line), 1)
            else:
                window = [0.0, float(length)]                 # the tape runs along the whole seam
            if window is None:
                lab = {"length_mm": length, "status": "no_tape_window", "source": "truth.json ∩ tape window"}
                unc_w = None                                  # no labels without a window
            elif v["kind"] == "face":
                length = v["span_mm"][1] if v["source"] == "manual_line" else length
                st = M.face_tape_state(unc, cw, window, length, uncut_in_tape=(ann.get(line) or {}).get("uncut_mm"))
                rnd = lambda iv: [[round(a, 1), round(b, 1)] for a, b in iv]  # noqa: E731
                lab = {"length_mm": length, "tape_window_mm": [round(x, 1) for x in window], "tape_source": v.get("tape_source"),
                       "state": st["state"], "uncut_mm": rnd(st["uncut_mm"]), "cut_mm": rnd(st["cut_mm"]), "ignore_mm": rnd(st["ignore_mm"]),
                       "truth_uncut_mm": rnd(unc or []), "crossing_window_mm": cw,
                       "source": "tape window + truth overlap with the crossing window"}
                if v["source"] == "manual_line":
                    lab.update(mm_source=v.get("mm_source"), mm_notes=v.get("mm_notes"))
                unc_w = st["uncut_mm"]
            else:
                sp = M.split_labels(unc, window, length)
                lab = {"length_mm": length, "label_span_mm": [round(x, 1) for x in window],
                       "uncut_mm": [[round(a, 1), round(b, 1)] for a, b in sp["uncut_mm"]],
                       "cut_mm": [[round(a, 1), round(b, 1)] for a, b in sp["cut_mm"]],
                       "ignore_mm": [[round(a, 1), round(b, 1)] for a, b in sp["ignore_mm"]],
                       "truth_uncut_clipped_mm": [[round(a, 1), round(b, 1)] for a, b in sp["clipped_uncut_mm"]],
                       "source": "truth.json ∩ tape window"}
                unc_w = sp["uncut_mm"]
            entry["labels_tape"] = lab
        entry.update(status="ok", source=v["source"], line_source=v.get("line_source"), tape_source=v.get("tape_source"), span_mm=v["span_mm"], truth=_summary(r),
                     truth_uncut_mm=unc, band_px_median=round(float(np.median([p * band_mm for p in v["px_per_mm"]])), 1),
                     refine={k: x for k, x in (v.get("refine") or {}).items()})
        if line == "top_seam" and r and abs(r["length_mm"] - v["span_mm"][1]) > 15:
            entry["warning"] = f"truth length {r['length_mm']:.0f} mm differs from the snapshot seam {v['span_mm'][1]:.0f} mm"
        pm = os.path.join(adir, vname + "_uncut_mask.png")
        if os.path.isfile(pm):
            pimg = cv2.imread(pm, cv2.IMREAD_GRAYSCALE)
            if pimg is not None and pimg.shape[::-1] == tuple(v["size_wh"]):
                painted_iv = M.mask_to_intervals(v, pimg, length)
                entry["painted_uncut_mm"] = painted_iv
                if unc is not None:
                    entry["painted_vs_truth_interval_iou"] = M.interval_iou(painted_iv, unc)
                    t_mask = M.render_mask(v, unc, v["size_wh"], band_mm) > 0
                    p_mask = pimg > 127
                    uni = int((t_mask | p_mask).sum())
                    entry["painted_vs_truth_pixel_iou"] = round(int((t_mask & p_mask).sum()) / uni, 3) if uni else None
                    entry["painted_px"] = int(p_mask.sum())
            else:
                entry["painted_uncut_mm"] = "size mismatch"
        title = f"{box}  {line}  [{v['source']}{'/' + v['line_source'] if v.get('line_source') else ''}]"
        if v["kind"] == "face" and v["source"] == "predicted":
            entry["warning"] = "top edge not found in the depth image: line = the plan (right camera uncalibrated: may be ~100 px off)"
            title += "  LINE FROM PLAN, MAY BE OFF"
        elif v["kind"] == "seam" and v["source"] == "projected":
            entry["note"] = "projected seam (snapshot + camera pose), not snapped to the slit"
        raw = img
        vis = v.get("visible_mm") if v["kind"] == "face" else None
        summ = _summary(r) if r else "no truth"
        if lab and lab.get("status") == "no_tape_window":
            summ = "no_tape_window: face skipped (snapshot / points missing)"
            title += "  NO LABELS"
        elif lab and v["kind"] == "face":
            summ = (f"tape {window[0]:.0f}-{window[1]:.0f} mm: {lab['state'].upper()} (truth: {_summary(r)}) [{v.get('tape_source')}]"
                    f"; rest ignored (no tape)")
        if vis and (vis[0] > v["span_mm"][0] or vis[1] < v["span_mm"][1]):
            entry["visible_mm"] = [round(vis[0], 1), round(vis[1], 1)]
            entry["trimmed_mm"] = {"start": round(vis[0] - v["span_mm"][0], 1), "end": round(v["span_mm"][1] - vis[1], 1)}
            title += f"  carton in view {vis[0]:.0f}-{vis[1]:.0f} mm"
        band_img, hidden = draw_band(img, v, unc_w, length, band_mm, vis, window if v['kind'] == 'face' else None)
        if v['kind'] == 'face' and v['source'] == 'manual_line':
            title += f"  MANUAL LINE (mm: {v.get('mm_source')})"
        if hidden:
            entry["uncut_outside_view_mm"] = [[round(a, 1), round(b, 1)] for a, b in hidden]
            summ += "  [" + ", ".join(f"{a:.0f}-{b:.0f}" for a, b in hidden) + " mm uncut OUT OF VIEW]"
        masked = band_img.copy()
        _legend(masked, [(title, WHITE), (summ, RED if unc_w else GREEN if unc_w == [] else WHITE)])
        cv2.imwrite(os.path.join(odir, stem + ".jpg"), raw, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(os.path.join(odir, stem + "_mask.jpg"), masked, [cv2.IMWRITE_JPEG_QUALITY, 92])
        tiles[stem] = (raw, masked, v)
        if vname == "scene":
            box_px = _carton_box(v, adir, raw.shape)
            zr, zb = _zoom(raw, box_px), _zoom(band_img, box_px)
            _legend(zb, [(title + "  (zoom)", WHITE), (summ, RED if unc_w else GREEN if unc_w == [] else WHITE)])
            cv2.imwrite(os.path.join(odir, "top_zoom.jpg"), zr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(os.path.join(odir, "top_mask_zoom.jpg"), zb, [cv2.IMWRITE_JPEG_QUALITY, 92])
            entry["zoom_crop_xyxy"] = [int(x) for x in box_px]
            tiles["top_zoom"] = (zr, zb, v)
    # overview: row 1 = left face, right face (raw | mask); row 2 = top zoom raw | mask
    cw, ch = 480, 300
    blank = np.zeros((ch, cw, 3), np.uint8)
    row1 = []
    for stem in ("left_face", "right_face"):
        t = tiles.get(stem)
        row1 += [_fit(t[0], cw, ch), _fit(t[1], cw, ch)] if t else [blank.copy(), blank.copy()]
    t = tiles.get("top_zoom")
    if t:
        h2 = max(1, int(960 * t[0].shape[0] / t[0].shape[1]))
        row2 = [_fit(t[0], 960, h2), _fit(t[1], 960, h2)]
    else:
        row2 = [np.zeros((100, 960, 3), np.uint8)] * 2
    if tiles:
        cv2.imwrite(os.path.join(odir, "overview.jpg"), np.vstack([np.hstack(row1), np.hstack(row2)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    rec["schema_labels"] = "cut_inspection_labels_tape/v1"
    with open(os.path.join(odir, "index.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def contact_sheet(out_root, boxes):
    th = []
    for b in boxes:
        p = os.path.join(out_root, b, "overview.jpg")
        im = cv2.imread(p) if os.path.isfile(p) else None
        if im is None:
            continue
        im = cv2.resize(im, (960, 400), interpolation=cv2.INTER_AREA)
        cv2.putText(im, b, (8, 392), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)
        th.append(im)
    if not th:
        return None
    if len(th) % 2:
        th.append(np.zeros_like(th[0]))
    rows = [np.hstack(th[i:i + 2]) for i in range(0, len(th), 2)]
    sheet = np.vstack(rows)
    path = os.path.join(out_root, "contact_sheet.jpg")
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=T.DEFAULT_ROOT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--box", action="append", help="box id (repeatable); default all box_* folders")
    ap.add_argument("--band-mm", type=float, default=M.BAND_MM)
    ap.add_argument("--tape-half-mm", type=float, default=M.TAPE_HALF_MM, help="half width of the tape window around the tape crossing on the faces")
    ap.add_argument("--derived", help="folder holding person_removed/<box>/scene_color.png (default: the parent of --out)")
    a = ap.parse_args(argv)
    cv2.setNumThreads(2)
    root = os.path.abspath(a.root)
    out = os.path.abspath(a.out)
    if os.path.realpath(out).startswith(os.path.realpath(root) + os.sep) or os.path.realpath(out) == os.path.realpath(root):
        sys.exit("--out must not be inside the dataset root")
    derived = a.derived or os.path.dirname(out)
    boxes = a.box or [os.path.basename(p) for p in sorted(glob.glob(os.path.join(root, "box_*"))) if os.path.isdir(p)]
    os.makedirs(out, exist_ok=True)
    labels = {"schema": "cut_inspection_labels_tape/v1", "tape_half_mm": a.tape_half_mm, "boxes": {}}
    ann = M.load_tape_annotations(derived)
    for b in boxes:
        r = process_box(root, out, b, a.band_mm, derived, a.tape_half_mm, ann)
        labels["boxes"][b] = {ln: e["labels_tape"] for ln, e in r["lines"].items() if "labels_tape" in e}
        print(b, {k: (v.get("source"), v.get("truth")) for k, v in r["lines"].items()})
    with open(os.path.join(out, "labels_tape.json"), "w") as f:
        json.dump(labels, f, indent=1, ensure_ascii=False)
    if len(boxes) > 1:
        print("contact sheet:", contact_sheet(out, boxes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
