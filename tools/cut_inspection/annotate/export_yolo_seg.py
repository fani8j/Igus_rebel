#!/usr/bin/env python3
"""Label Studio JSON export -> YOLO segmentation dataset (classes cut=0, uncut=1).

    python3 export_yolo_seg.py --export ls_export.json --root "<dataset root>" --out yolo_cut_inspection [--val-fraction 0.2] [--copy]

Export from Label Studio with "Export -> JSON" (the full JSON, not JSON-MIN).  Per annotated image:
  <out>/images/<box>__<stage>__<view>.png   (symlink to the colour image, or a copy with --copy)
  <out>/labels/<box>__<stage>__<view>.txt   one line per polygon:  class x1 y1 x2 y2 ...   (normalised 0..1)
Also  images.txt (all), train.txt / val.txt (split BY BOX so the two stages of one box never straddle the split; deterministic
hash) and data.yaml (names: 0 cut, 1 uncut).  Skipped / cancelled annotations are not exported; an annotated image without polygons gets an
empty label file (background).  Only polygonlabels with the labels `cut` / `uncut` are exported; anything else is reported.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.parse

CLASSES = {"cut": 0, "uncut": 1}


def image_rel_path(task: dict) -> str:
    """Path of the image relative to the dataset root, from the task data (rel_path or the local-files URL)."""
    d = task.get("data", {})
    if d.get("rel_path"):
        return d["rel_path"]
    url = d.get("image", "")
    if "?d=" in url:
        return urllib.parse.unquote(url.split("?d=", 1)[1])
    raise ValueError(f"cannot derive the image path from {url!r}")


def final_annotation(task: dict):
    """The last non-cancelled annotation of a task (None if none)."""
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and not a.get("skipped")]
    return anns[-1] if anns else None


def polygons(ann: dict):
    """[(class_id, [(x,y)... normalised])] and a list of warnings."""
    out, warn = [], []
    for r in ann.get("result", []):
        if r.get("type") != "polygonlabels":
            warn.append(f"ignored result type {r.get('type')}")
            continue
        v = r["value"]
        labels = v.get("polygonlabels") or []
        if not labels or labels[0] not in CLASSES:
            warn.append(f"ignored label {labels}")
            continue
        pts = [(min(max(x / 100.0, 0.0), 1.0), min(max(y / 100.0, 0.0), 1.0)) for x, y in v["points"]]
        if len(pts) < 3:
            warn.append("ignored polygon with < 3 points")
            continue
        out.append((CLASSES[labels[0]], pts))
    return out, warn


def split_of(box: str, val_fraction: float) -> str:
    h = int(hashlib.sha256(box.encode()).hexdigest(), 16) % 1000 / 1000.0
    return "val" if h < val_fraction else "train"


def export(tasks, root: str, out: str, val_fraction: float = 0.2, copy: bool = False) -> dict:
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "labels"), exist_ok=True)
    lists = {"all": [], "train": [], "val": []}
    n_poly = {0: 0, 1: 0}
    warns, skipped = [], 0
    for t in tasks:
        ann = final_annotation(t)
        if ann is None:
            skipped += 1
            continue
        rel = image_rel_path(t)
        src = os.path.join(root, rel)
        parts = rel.replace("\\", "/").split("/")
        box, stage, fname = parts[0], parts[1], parts[-1]
        stem = f"{box}__{stage}__{fname[:-len('_color.png')] if fname.endswith('_color.png') else os.path.splitext(fname)[0]}"
        dst = os.path.join(out, "images", stem + ".png")
        if os.path.lexists(dst):
            os.remove(dst)
        if copy:
            shutil.copy2(src, dst)
        else:
            os.symlink(os.path.abspath(src), dst)
        polys, w = polygons(ann)
        warns += [f"{stem}: {x}" for x in w]
        with open(os.path.join(out, "labels", stem + ".txt"), "w") as f:
            for cid, pts in polys:
                n_poly[cid] += 1
                f.write(f"{cid} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in pts) + "\n")
        p = os.path.abspath(dst)
        lists["all"].append(p)
        lists[split_of(box, val_fraction)].append(p)
    if not lists["val"]:
        lists["val"] = list(lists["train"])
    for k, name in (("all", "images.txt"), ("train", "train.txt"), ("val", "val.txt")):
        with open(os.path.join(out, name), "w") as f:
            f.write("\n".join(lists[k]) + ("\n" if lists[k] else ""))
    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(out)}\ntrain: train.txt\nval: val.txt\nnames:\n  0: cut\n  1: uncut\n")
    return {"images": len(lists["all"]), "train": len(lists["train"]), "val": len(lists["val"]), "skipped_tasks": skipped,
            "polygons_cut": n_poly[0], "polygons_uncut": n_poly[1], "warnings": warns}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", required=True, help="Label Studio JSON export")
    ap.add_argument("--root", required=True, help="dataset root the images live under")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-fraction", type=float, default=0.2)
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    a = ap.parse_args(argv)
    tasks = json.load(open(a.export))
    r = export(tasks, os.path.abspath(a.root), a.out, a.val_fraction, a.copy)
    for w in r.pop("warnings"):
        print("WARN", w)
    print(json.dumps(r))
    return 0 if r["images"] else 1


if __name__ == "__main__":
    sys.exit(main())
