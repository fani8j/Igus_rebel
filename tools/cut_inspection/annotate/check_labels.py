#!/usr/bin/env python3
"""Compare the annotated cut/uncut polygons with the physical ground truth (truth.json) per tape line.

    python3 check_labels.py --export ls_export.json --root "<dataset root>" [--tol 0.15] [--include-before]

For every annotated image the predicted tape line (25 samples, from the image's meta.json: line_pts projected with the camera pose
and the hand-eye mount) is looked up in the polygons: a sample inside an `uncut` polygon counts as uncut, inside a `cut` polygon as cut
(a few pixels of tolerance), otherwise unlabelled.  Samples are mapped to millimetres along the line (span_mm of the image), the
images of one line (e.g. the two top-seam shots) are merged, and the annotated uncut fraction is compared with truth.json:
    OK        |annotated - truth uncut fraction| <= tol  and  sample-wise agreement >= 0.8
    MISMATCH  otherwise (the physical truth is the reference: re-check the annotation or the truth entry)
    NO TRUTH  no truth.json / line missing (stage before is checked against 'all uncut' only with --include-before)
The predicted line comes from the hand-eye mount (the RIGHT camera's is nominal), so a few px of offset are expected; unlabelled samples
are reported, not counted.  Exit code 1 if any line is a MISMATCH.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from export_yolo_seg import final_annotation, image_rel_path, polygons  # noqa: E402




def label_samples(polys, line_px, size_wh, tol_px=8.0):
    import cv2
    W, H = size_wh
    cv_polys = [(cid, np.array([[x * W, y * H] for x, y in pts], np.float32).reshape(-1, 1, 2)) for cid, pts in polys]
    out = []
    for p in line_px:
        if p is None or p[0] is None or p[1] is None:
            out.append(None)
            continue
        best, best_d = None, -1e9
        for cid, cp in cv_polys:
            d = cv2.pointPolygonTest(cp, (float(p[0]), float(p[1])), True)       # >0 inside, signed distance in px
            if d >= -tol_px and d > best_d:
                best, best_d = cid, d
        out.append(None if best is None else ("cut" if best == 0 else "uncut"))
    return out


def truth_uncut_at(truth_line: dict, mm: float) -> bool:
    return any(a <= mm <= b for a, b in truth_line["uncut_mm"])


def evaluate(tasks, root, tol=0.15, include_before=False):
    per_line = {}          # (box, line) -> list of (mm, label)
    for t in tasks:
        ann = final_annotation(t)
        if ann is None:
            continue
        rel = image_rel_path(t)
        parts = rel.replace("\\", "/").split("/")
        box, stage, fname = parts[0], parts[1], parts[-1]
        if stage == "before" and not include_before:
            continue
        name = fname[:-len("_color.png")]
        if name == "scene":
            continue
        try:
            meta = json.load(open(os.path.join(root, box, stage, name + "_meta.json")))
        except (OSError, ValueError):
            continue
        polys, _ = polygons(ann)
        W, H = meta["camera_info"]["size_wh"]
        px = meta["predicted"]["line_px"]
        labs = label_samples(polys, px, (W, H))
        a, b = meta["span_mm"]
        n = len(px)
        for i, lab in enumerate(labs):
            mm = a + (b - a) * i / max(n - 1, 1)
            per_line.setdefault((box, stage, meta["line"], meta["line_len_mm"]), []).append((mm, lab))
    rows = []
    for (box, stage, line, length), samples in sorted(per_line.items()):
        lab = [(mm, l) for mm, l in samples if l is not None]
        row = {"box": box, "stage": stage, "line": line, "samples": len(samples), "labelled": len(lab)}
        if not lab:
            row.update(status="NO LABELS", note="no polygon covers the predicted line")
            rows.append(row)
            continue
        ann_frac = float(np.mean([l == "uncut" for _, l in lab]))
        row["annotated_uncut_fraction"] = round(ann_frac, 3)
        if stage == "before":
            truth_frac, agree = 1.0, float(np.mean([l == "uncut" for _, l in lab]))
            row["truth"] = "assumed all uncut (stage before)"
        else:
            try:
                tr = json.load(open(os.path.join(root, box, "truth.json")))["lines"][line]
            except (OSError, ValueError, KeyError):
                row.update(status="NO TRUTH", note="no truth.json / line missing")
                rows.append(row)
                continue
            truth_frac = tr["uncut_fraction"]
            agree = float(np.mean([(l == "uncut") == truth_uncut_at(tr, mm) for mm, l in lab]))
            row["truth_uncut_mm"] = tr["uncut_mm"]
        row["truth_uncut_fraction"] = round(truth_frac, 3)
        row["sample_agreement"] = round(agree, 3)
        ok = abs(ann_frac - truth_frac) <= tol and agree >= 0.8
        row["status"] = "OK" if ok else "MISMATCH"
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--tol", type=float, default=0.15, help="allowed |annotated - truth| uncut fraction")
    ap.add_argument("--include-before", action="store_true", help="also check 'before' images against 'all uncut'")
    a = ap.parse_args(argv)
    rows = evaluate(json.load(open(a.export)), os.path.abspath(a.root), a.tol, a.include_before)
    for r in rows:
        print(json.dumps(r))
    bad = [r for r in rows if r["status"] == "MISMATCH"]
    print(f"{len(rows)} line(s) checked, {len(bad)} MISMATCH")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
