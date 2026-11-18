#!/usr/bin/env python3
"""MOCK Label Studio export for the tests: reads tasks.json (make_tasks.py) and writes an export JSON in Label Studio's format with
thin polygons (+-18 px band) along the predicted tape line, labelled from truth.json ('before' images: all uncut).
--flip LINE inverts the labels of that line (to show check_labels.py catching a wrong annotation)."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))


def runs(labels):
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((start, i - 1, labels[start]))
            start = i
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flip", default="")
    a = ap.parse_args(argv)
    tasks = json.load(open(a.tasks))
    out = []
    for t in tasks:
        d = t["data"]
        sdir = os.path.join(a.root, d["box_id"], d["stage"])
        res = []
        if d["view"] != "scene":
            meta = json.load(open(os.path.join(sdir, d["view"] + "_meta.json")))
            W, H = meta["camera_info"]["size_wh"]
            px = meta["predicted"]["line_px"]
            lo, hi = meta["span_mm"]
            try:
                tr = json.load(open(os.path.join(a.root, d["box_id"], "truth.json")))["lines"][meta["line"]]
            except (OSError, KeyError, ValueError):
                tr = None
            labs = []
            for i in range(len(px)):
                mm = lo + (hi - lo) * i / (len(px) - 1)
                unc = True if d["stage"] == "before" or tr is None else any(x <= mm <= y for x, y in tr["uncut_mm"])
                if meta["line"] == a.flip:
                    unc = not unc
                labs.append("uncut" if unc else "cut")
            for s, e, lab in runs(labs):
                pts = [p for p in px[max(s - 1, 0):min(e + 2, len(px))] if p[0] is not None]
                if len(pts) < 2:
                    continue
                band = [[x, y - 18] for x, y in pts] + [[x, y + 18] for x, y in reversed(pts)]
                res.append({"type": "polygonlabels", "from_name": "label", "to_name": "image", "original_width": W, "original_height": H,
                            "value": {"points": [[min(max(x / W * 100, 0), 100), min(max(y / H * 100, 0), 100)] for x, y in band],
                                      "polygonlabels": [lab], "closed": True}})
        out.append({**t, "annotations": [{"result": res, "was_cancelled": False, "skipped": False}]})
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{len(out)} annotated tasks -> {a.out}")


if __name__ == "__main__":
    main()
