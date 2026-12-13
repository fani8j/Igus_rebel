#!/usr/bin/env python3
"""Build a clean, share-ready export of the cut-inspection dataset.

Reads the dataset (--root) and the derived folder (--derived) READ-ONLY and writes a new
folder (--out) plus, by default, a zip next to it. Re-runnable.

  nice -n 19 python3 export_share.py --root <cut_inspection> --derived <cut_inspection_derived> \
      --out <.../cut_inspection_share_YYYYMMDD> [--force] [--no-zip]
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
import zipfile

MARKER = ".cut_inspection_share_export"
SCHEMA = "cut_inspection_share_labels/v1"
CORRECTION_DATE = "2026-11-20"
PERSON_BOX = "box_20261116_082654"
LINES = ("top_seam", "left_face", "right_face")
IMG_STEMS = ("left_face", "right_face", "scene", "left_top_seam_1", "right_top_seam_1")
NOTES = {
    "box_20261116_082654": "The raw scene photo of this box shows a person; the exported scene_color.png / scene_depth.png are the person-removed copy (carton and surroundings kept, person area replaced by donor background, depth 0 there). Face and top photos are original.",
    "box_20261116_041804": "No right face photo (the right face was not captured); a right face truth record exists (fully cut) but has no image.",
    "box_20261116_083232": "The top seam truth comes from an operator correction (no top truth was recorded at capture): fully cut.",
    "box_20261116_092515": "The top seam looks split in the photo but was physically uncut over 0-319 mm (the tape split is not a cut).",
}


def real(p):
    return os.path.realpath(p)


def inside(child, parent):
    c, p = real(child), real(parent)
    return c == p or c.startswith(p.rstrip(os.sep) + os.sep)


def is_local_path(s):
    return s.startswith("/home/") or s.startswith("/media/") or "My Passport" in s


def sanitise(o, drop_keys=()):
    """Absolute local paths -> basename; drop given keys at any depth."""
    if isinstance(o, dict):
        return {k: sanitise(v, drop_keys) for k, v in o.items() if k not in drop_keys}
    if isinstance(o, list):
        return [sanitise(v, drop_keys) for v in o]
    if isinstance(o, str) and is_local_path(o):
        return os.path.basename(o.rstrip("/"))
    return o


def sanitise_meta(m):
    m = sanitise(m, drop_keys=("camera_context",))
    if isinstance(m.get("mount"), dict):
        m["mount"].pop("path", None)
    return m


def read_json(p):
    with open(p) as f:
        return json.load(f)


def write_json(p, o):
    with open(p, "w") as f:
        json.dump(o, f, indent=1, ensure_ascii=False)
        f.write("\n")


def union_len(iv):
    out, end = 0.0, None
    for a, b in sorted((float(a), float(b)) for a, b in iv):
        if end is None or a > end:
            out += b - a
            end = b
        elif b > end:
            out += b - end
            end = b
    return out


def r1(x):
    return round(x, 1)


def build_box(root, derived, out, box, corr, tape):
    src, adir = os.path.join(root, box), os.path.join(root, box, "after")
    bdir = os.path.join(out, "boxes", box)
    os.makedirs(bdir)
    views = []
    for stem in IMG_STEMS:
        c = os.path.join(adir, stem + "_color.png")
        if not os.path.isfile(c):
            continue
        pr = os.path.join(derived, "person_removed", box, "scene_color.png")
        for kind in ("color", "depth"):
            s = os.path.join(adir, f"{stem}_{kind}.png")
            if stem == "scene" and box == PERSON_BOX:
                s = os.path.join(derived, "person_removed", box, f"scene_{kind}.png")
                if not os.path.isfile(s):
                    raise SystemExit(f"missing person-removed copy {s}")
            shutil.copyfile(s, os.path.join(bdir, f"{stem}_{kind}.png"))
        write_json(os.path.join(bdir, f"{stem}_meta.json"), sanitise_meta(read_json(os.path.join(adir, stem + "_meta.json"))))
        views.append(stem)
    write_json(os.path.join(bdir, "snapshot.json"), sanitise(read_json(os.path.join(adir, "snapshot.json"))))
    # truth with operator corrections
    truth = read_json(os.path.join(src, "truth.json"))
    lines = dict(truth.get("lines") or {})
    for ln, rec in (corr.get(box) or {}).items():
        lines[ln] = dict(rec, corrected_by_operator=CORRECTION_DATE)
    truth["lines"] = lines
    write_json(os.path.join(bdir, "truth.json"), sanitise(truth))
    # overlays
    odst = os.path.join(out, "overlays", box)
    os.makedirs(odst)
    for j in sorted(glob.glob(os.path.join(derived, "overlays", box, "*.jpg"))):
        shutil.copyfile(j, os.path.join(odst, os.path.basename(j)))
    # labels
    tl = (tape.get("boxes") or {}).get(box) or {}
    entry = {"views": views, "notes": [NOTES[box]] if box in NOTES else [], "lines": {}}
    for ln in LINES:
        t = lines.get(ln)
        if not t:
            continue
        e = {
            "length_mm": t["length_mm"],
            "reference": t.get("reference", ""),
            "fully_cut": bool(t["fully_cut"]),
            "uncut_mm": t.get("uncut_mm", []),
        }
        if t.get("corrected_by_operator"):
            e["corrected_by_operator"] = t["corrected_by_operator"]
        L = tl.get(ln)
        if L:
            if "tape_window_mm" in L:
                e["tape_window_mm"] = L["tape_window_mm"]
            for k in ("tape_source", "state", "truth_uncut_mm", "mm_source"):
                if k in L:
                    e["tape_" + k if k == "state" else k] = L[k]
            if "label_span_mm" in L:
                e["label_span_mm"] = L["label_span_mm"]
            e["tape_uncut_mm"] = L.get("uncut_mm", [])
            e["tape_cut_mm"] = L.get("cut_mm", [])
            e["ignore_mm"] = L.get("ignore_mm", [])
        entry["lines"][ln] = e
    return entry


def class_balance(boxes):
    rows = {}
    for ln in LINES:
        r = dict(n=0, cut=0, part=0, uncut=0, unc_mm=0.0, cut_mm=0.0, ign_mm=0.0, lab_unc=0, lab_cut=0)
        for b in boxes.values():
            e = b["lines"].get(ln)
            if not e:
                continue
            r["n"] += 1
            u = union_len(e["uncut_mm"])
            if e["fully_cut"] or u < 0.5:
                r["cut"] += 1
            elif u >= e["length_mm"] - 1.0:
                r["uncut"] += 1
            else:
                r["part"] += 1
            if "tape_uncut_mm" in e:
                if union_len(e["tape_uncut_mm"]) >= 0.5:
                    r["lab_unc"] += 1
                elif union_len(e["tape_cut_mm"]) >= 0.5:
                    r["lab_cut"] += 1
                r["unc_mm"] += union_len(e["tape_uncut_mm"])
                r["cut_mm"] += union_len(e["tape_cut_mm"])
                r["ign_mm"] += union_len(e["ignore_mm"])
        rows[ln] = r
    return rows


def readme(boxes, rows, tape_half):
    n = len(boxes)
    t = ["| line | lines | fully cut | partly uncut | fully uncut | labelled uncut (has uncut label) | labelled cut (only cut label) | uncut mm (labels) | cut mm (labels) | ignored mm |", "|---|---|---|---|---|---|---|---|---|---|"]
    tot = dict(n=0, cut=0, part=0, uncut=0, unc_mm=0.0, cut_mm=0.0, ign_mm=0.0, lab_unc=0, lab_cut=0)
    for ln in LINES:
        r = rows[ln]
        t.append(f"| {ln} | {r['n']} | {r['cut']} | {r['part']} | {r['uncut']} | {r['lab_unc']} | {r['lab_cut']} | {r['unc_mm']:.0f} | {r['cut_mm']:.0f} | {r['ign_mm']:.0f} |")
        for k in tot:
            tot[k] += r[k]
    t.append(f"| total | {tot['n']} | {tot['cut']} | {tot['part']} | {tot['uncut']} | {tot['lab_unc']} | {tot['lab_cut']} | {tot['unc_mm']:.0f} | {tot['cut_mm']:.0f} | {tot['ign_mm']:.0f} |")
    table = "\n".join(t)
    return f"""# Cut inspection dataset (share export)

After-cut photos of taped cardboard cartons that were cut by a two-arm robot. {n} boxes, 3 lines each
(the top seam and the left and right face edge), with hand-checked ground truth saying which parts of
each line are still uncut. Taken on 2026-11-16. The goal is to tell, from photos, whether the tape
along each line was cut.

## Folder layout

```
README.md
labels.json                  all labels, one file (schema {SCHEMA})
boxes/<box>/
  left_face_color.png  left_face_depth.png  left_face_meta.json    same for right_face, scene
  left_top_seam_1_* / right_top_seam_1_*                           top-seam close-ups, only on some boxes
  snapshot.json              the planned carton geometry (box_h_cut_snapshot/v1)
  truth.json                 physical truth, operator corrections applied
overlays/<box>/*.jpg         each photo without and with the labels drawn on it
overlays/contact_sheet.jpg   all boxes on one sheet
```

Box ids are `box_<date>_<time>`. Box `box_20261116_041804` has no right face.
`labels.json` lists the views present per box.

## Images

- Colour: PNG, 8-bit RGB. Scene camera 1920x1080; wrist camera views (faces, close-ups) 1280x800.
- Depth: 16-bit PNG, millimetres, 0 = no data, aligned to the colour image (same size).
- `*_meta.json`: camera matrix `K`, distortion `D`, and `T_world_camera` (4x4, camera to world, metres),
  capture time, the line and its length, and the planned pose. The world frame is the left robot base.
- `snapshot.json` holds the carton corners and seam in the robot base frame (metres).

## Coordinates

- Face lines: millimetres from the BACK end of the top edge, towards the front corner.
- Top seam: millimetres from the end at the LEFT face.
- `length_mm` is the length of the line; `uncut_mm` is a list of [start, end] intervals.

## Labels

- Physical truth (`fully_cut`, `uncut_mm` in `labels.json` and `boxes/<box>/truth.json`): checked by hand on the
  carton. Where the operator corrected a record, the line carries `"corrected_by_operator": "{CORRECTION_DATE}"`.
- Tape-only training labels (`tape_uncut_mm`, `tape_cut_mm`, `ignore_mm`):
  - Faces: the labels cover only the tape where it crosses the top edge (`tape_window_mm`, read from the photos,
    about 5 mm accuracy; `tape_source` = `annotated`, or `manual_line` when the automatic edge line of the face was
    wrong and the edge and the tape were marked by hand on the photo, mm then measured on the depth image, see `mm_source`).
    The face is UNCUT there if the hand check found any uncut part near the tape crossing (an uncut interval within
    {tape_half:.0f} mm of where the planned seam meets the edge), otherwise CUT. On an uncut face the part of the tape that
    is still uncut was read from zoomed photos (about 5 mm; where the photo could not show it and the hand-measured interval
    lies inside the tape, that interval is used): `tape_uncut_mm` is that part and `tape_cut_mm` the rest of the tape, so a
    partly cut crossing carries both labels. The rest of the face is ignored (`ignore_mm`). The hand-measured intervals can
    be offset from the tape in the photo and are kept unchanged as `truth_uncut_mm` (and as `uncut_mm` of the physical
    truth) for reference. `tape_state` is `cut`, `uncut` (the whole crossing) or `partial` (both).
  - Top seam: the full length counts (`label_span_mm`), with the truth intervals.

## Overlays

Green = cut, red = uncut, grey dashed = ignored. Per box: `left_face.jpg` / `right_face.jpg` / `top.jpg` = the photo
without labels; `left_face_mask.jpg` / `right_face_mask.jpg` / `top_mask.jpg` = the same photo with the labels drawn on it;
`top_zoom.jpg` / `top_mask_zoom.jpg` = close-up of the top seam; `overview.jpg` = all views of the box on one sheet.

## Class balance (computed from labels.json)

Lines are counted by physical truth (first three count columns); the last columns are the tape-only labels (on the faces only the tape window is labelled; a partly cut crossing has both an uncut and a cut part).

{table}

## Notes per box

""" + "\n".join(f"- `{b}`: " + " ".join(v["notes"]) for b, v in boxes.items() if v["notes"]) + """

## Known limitations

- Photos alone often cannot show whether the tape is severed: glare hides the cut, and a severed tape
  lying flat looks continuous.
- The right-face camera calibration is poor, so the automatic right-face edge line was wrong on three boxes
  (box_20261116_015153, box_20261116_021843, box_20261116_053237); their right-face lines were drawn by hand
  (`tape_source` = `manual_line`), and the mm of those lines come from the depth image, not from the planned geometry.
- One carton was removed from the dataset because it was moved after the cut.
- Only 20 boxes; the uncut share is small, so expect a strong class imbalance.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true", help="replace an existing export (only if it has the marker file)")
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()
    root, derived, out = a.root, a.derived, a.out.rstrip("/")
    for p, n in ((root, "--root"), (derived, "--derived")):
        if not os.path.isdir(p):
            sys.exit(f"{n} is not a directory: {p}")
        if inside(out, p):
            sys.exit(f"refusing: --out is inside {n}")
    if inside(root, out) or inside(derived, out):
        sys.exit("refusing: --root or --derived is inside --out")
    if os.path.lexists(out):
        if not os.path.isdir(out):
            sys.exit("--out exists and is not a directory")
        if os.listdir(out):
            if not a.force:
                sys.exit("refusing: --out exists and is not empty (use --force)")
            if not os.path.isfile(os.path.join(out, MARKER)):
                sys.exit(f"refusing --force: no {MARKER} in --out, it is not an export of this tool")
            shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, MARKER), "w").write("export of tools/cut_inspection/annotate/export_share.py\n")

    corr = read_json(os.path.join(derived, "truth_corrections.json")).get("boxes") or {}
    tape = read_json(os.path.join(derived, "overlays", "labels_tape.json"))
    boxes_ids = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "box_*")) if os.path.isdir(p))
    boxes = {b: build_box(root, derived, out, b, corr, tape) for b in boxes_ids}
    cs = os.path.join(derived, "overlays", "contact_sheet.jpg")
    if os.path.isfile(cs):
        shutil.copyfile(cs, os.path.join(out, "overlays", "contact_sheet.jpg"))
    rows = class_balance(boxes)
    write_json(os.path.join(out, "labels.json"), {"schema": SCHEMA, "tape_half_mm": tape.get("tape_half_mm"),
                                                  "correction_date": CORRECTION_DATE, "boxes": boxes,
                                                  "class_balance": rows})
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(readme(boxes, rows, float(tape.get("tape_half_mm") or 60)))

    # self checks
    for b, v in boxes.items():
        for s in v["views"]:
            for k in ("color.png", "depth.png", "meta.json"):
                assert os.path.isfile(os.path.join(out, "boxes", b, f"{s}_{k}")), (b, s, k)
    if not a.no_zip:
        z = out + ".zip"
        if os.path.exists(z):
            os.remove(z)
        top = os.path.basename(out)
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
            for d, _, fs in os.walk(out):
                for fn in sorted(fs):
                    if fn == MARKER:
                        continue
                    p = os.path.join(d, fn)
                    zf.write(p, os.path.join(top, os.path.relpath(p, out)))
        print("zip:", z)
    print("export:", out, "boxes:", len(boxes))


if __name__ == "__main__":
    main()
