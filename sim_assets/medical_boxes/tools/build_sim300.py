#!/usr/bin/env python3
"""Build a simulation set with one USD box per SKU from a table of shelf-photo crops (one row per SKU).

No data of any particular package is kept in this file: every path comes from the arguments, and the product-line ->
family mapping and the other per-set choices come from a config file that lives next to the private data.

Run with the USD venv python (it needs pxr, cv2, numpy, yaml):

    nice -n 19 "$PY" tools/build_sim300.py --config CFG.yaml --csv ROWS.csv --crops-dir CROPS --line-sizes LINES.csv \
        --out-dir OUT [--spines-dir SPINES] [--faces-dir FACES] [--spine-notes NOTES.json]

Writes under --out-dir:  catalog_boxes.yaml, textures/<id>/{front,back,top,bottom,left,right}.png, usd/<id>.usda
(+ usd/medical_boxes_scene.usda), verify.json, viewer.html.  Re-run it whenever new generated spines / faces arrive; it
is deterministic and rewrites everything it owns.  Stage switches: --skip-usd, --skip-verify, --skip-viewer.

Config (yaml):
    sets:   {<set>: {boxes_yaml: <path>, textures: <dir holding <family>/<face>.png>}, ...}
    lines:  {<product line as in the csv "produk" column>: {family: <family id>, set: <set name>}, ...}
Table columns used (utf-8 with BOM ok): sim_id, produk, merek, kunci_model, diameter_mm, panjang_mm, permintaan,
ref_terbaca, tanggal_terbaca, foto, poligon_xy, lebar_px, tinggi_px, rak_tetangga, plus two columns named in the config
(config: columns: {crop_file: <crop file column>, twins: <same-SKU-count column>}).  Line sizes csv: produk, rasio_punggung_median (spine length : thickness), rasio_p10, rasio_p90.

Conventions (box frame as in build_usd.py): X = height (spine length), Y = length (depth), Z = thickness; the spine is
the top face (+Y).  Spine textures are 4 px/mm (long side capped at 2048); a source whose aspect differs by more than
8 % is not stretched (catalog_spines.fit_no_stretch pads with the continued edge colour).
Spine source per SKU: <spines-dir>/<sim_id>.png (generated, already upright) else the crop (padding around the rectangle
cut off, rotated 180 deg when the notes say the box stands upside down on the shelf).
Other faces: the family's faces, or <faces-dir>/<set>__<family>/<face>.png when that directory exists.  Faces are only
resized (no-stretch rule) when the thickness differs from the family's.  Nothing is drawn onto any face.
Notes files (json, optional; unknown layout is read tolerantly):
    --spine-notes  {<sim_id>: {flipped_on_shelf|flipped|upside_down: bool}}   (default <spines-dir>/notes.json)
    <faces-dir>/notes.json  {<set>__<family>: {<face>: <text | {..} | [..]>}}: a size string in a face's note ->
    (now unused: face_size_mismatch is true unless front/back come from --nosize-faces-dir).
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from catalog_spines import fit_no_stretch  # noqa: E402
from shelf_rule import shelf_rule  # noqa: E402

FACES = ["front", "back", "top", "bottom", "left", "right"]
PX_PER_MM = 4.0
TEX_CAP = 2048
THICK_TOL = 0.08
MM = 1e-3
SIZE_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:mm)?\s*(?:[x\u00d7X/])\s*(\d+(?:[.,]\d+)?)")


def num(s):
    return float(str(s).replace(",", "."))


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def num_tag(s):
    """'2.75' -> '2p75': a '.' is not allowed in a USD prim name."""
    return str(s).strip().replace(".", "p").replace(",", "p")


def face_dims_mm(face, d):
    """(width mm, height mm) of the face image: front/back h x l, top/bottom h x t, left/right l x t."""
    h, l, t = d["height"], d["length"], d["thickness"]
    return {"front": (h, l), "back": (h, l), "top": (h, t), "bottom": (h, t), "left": (l, t), "right": (l, t)}[face]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def texts_of(node):
    """All strings inside a note node (str / list / dict), plus the dict keys' names for boolean flags."""
    out = []
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, (list, tuple)):
        for x in node:
            out += texts_of(x)
    elif isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, bool):
                if v and re.search(r"size", str(k), re.I):
                    out.append("<size flag %s>" % k)
            else:
                out += texts_of(v)
    return out


def face_size_note(notes, key, face, sku_size):
    """(size strings listed for this face, mismatch) from faces notes.json; (None, None) when there are no notes."""
    if not isinstance(notes, dict) or key not in notes:
        return None, None
    node = notes[key]
    if not isinstance(node, dict):
        return [], False
    fnode = node.get(face)
    found = []
    for t in texts_of(fnode):
        if t.startswith("<size flag"):
            found.append(t)
        else:
            found += [m.group(0) for m in SIZE_RE.finditer(t)]
    if not found:
        return [], False
    same = True
    for s in found:
        m = SIZE_RE.search(s)
        if not m or (abs(num(m.group(1)) - sku_size[0]) > 1e-6 or abs(num(m.group(2)) - sku_size[1]) > 1e-6):
            same = False
    return found, not same


def spine_flip(notes, sim_id):
    """True / False / None (unknown) from the generated-spine notes."""
    if not isinstance(notes, dict):
        return None
    e = notes.get(sim_id) or notes.get(sim_id.lower())
    if isinstance(e, dict):
        for k in ("flipped_on_shelf", "flipped", "upside_down", "is_flipped"):
            if isinstance(e.get(k), bool):
                return e[k]
        r = e.get("rotation") or e.get("rotate_deg")
        if isinstance(r, (int, float)):
            return int(r) % 360 == 180
    elif isinstance(e, bool):
        return e
    return None


def trimmed_crop(img, row, trim=True):
    """Crop minus the padding the table's extractor leaves around the straightened rectangle."""
    if not trim:
        return img
    h, w = img.shape[:2]
    rw, rh = sorted((float(row["lebar_px"]), float(row["tinggi_px"])), reverse=True)
    px, py = max(0, int(round((w - rw) / 2))), max(0, int(round((h - rh) / 2)))
    if w - 2 * px < 8 or h - 2 * py < 3:
        return img
    return img[py:h - py, px:w - px]


def spine_target_px(d, px_mm=PX_PER_MM):
    W, H = d["height"] * px_mm, d["thickness"] * px_mm
    s = min(1.0, TEX_CAP / max(W, H))
    return int(round(W * s)), int(round(H * s))


def read_img(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError("unreadable image: " + path)
    return im


def fit_face(img, face, fam_d, new_d):
    """Resize a family/astra face to the SKU's dims without stretching. Returns (img, info or None)."""
    w_mm, h_mm = face_dims_mm(face, fam_d)
    nw_mm, nh_mm = face_dims_mm(face, new_d)
    sc = img.shape[1] / w_mm
    tw, th = int(round(nw_mm * sc)), int(round(nh_mm * sc))
    if (tw, th) == (img.shape[1], img.shape[0]):
        return img, None
    return fit_no_stretch(img, tw, th)


def choose_dims(line, fam_d, ratios, from_ratio=False):
    """Thickness: the family's by default. The line's median spine ratio gives thickness_ratio_mm (info only), and
    replaces the family value only with from_ratio (--thickness-from-ratio) when it differs by more than 8 %."""
    r = float(ratios[line]["rasio_punggung_median"])
    t_ratio = round(fam_d["height"] / r, 2)
    t_fam = float(fam_d["thickness"])
    diff = (t_ratio - t_fam) / t_fam
    use_ratio = from_ratio and abs(diff) > THICK_TOL
    d = {"height": float(fam_d["height"]), "length": float(fam_d["length"]),
         "thickness": t_ratio if use_ratio else t_fam}
    info = {"dims_source": "line_ratio" if use_ratio else "family",
            "family_thickness_mm": t_fam, "thickness_ratio_mm": t_ratio,
            "spine_ratio_median": r, "thickness_diff_pct": round(100 * diff, 1)}
    return d, info


def build_entries(a, cfg, rows, ratios):
    sets = {}
    for sname, s in cfg["sets"].items():
        sets[sname] = {"boxes": yaml.safe_load(open(s["boxes_yaml"]))["boxes"], "textures": s["textures"]}
    spine_notes = load_json(a.spine_notes) if a.spine_notes else (
        load_json(os.path.join(a.spines_dir, "notes.json")) if a.spines_dir else None)
    face_notes = load_json(os.path.join(a.faces_dir, "notes.json")) if a.faces_dir else None
    tex_root = os.path.join(a.out_dir, "textures")
    values = load_json(a.values) if a.values else {}
    entries, failed = {}, []
    for row in rows:
        sim = row["sim_id"]
        try:
            line = row["produk"]
            lc = cfg["lines"][line]
            fam, sname = lc["family"], lc["set"]
            fspec = sets[sname]["boxes"][fam]
            fam_d = fspec["dims_mm"]
            d, dinfo = choose_dims(line, fam_d, ratios, a.thickness_from_ratio)
            bid = "%s_%s_%sx%s" % (sim.lower(), slug(row["kunci_model"]), num_tag(row["diameter_mm"]), num_tag(row["panjang_mm"]))
            size = "%s x %s mm" % (row["diameter_mm"], row["panjang_mm"])
            ref = row["ref_terbaca"].strip() or None
            date = row["tanggal_terbaca"].strip() or None
            val = values.get(sim)
            if val:                      # checked readings replace the table's
                ref, date = val.get("ref") or None, val.get("date") or None
            odir = os.path.join(tex_root, bid)
            os.makedirs(odir, exist_ok=True)

            # --- spine -------------------------------------------------------------------------------------------
            gen = None
            if a.spines_dir:
                for nm in (sim, sim.lower()):
                    p = os.path.join(a.spines_dir, nm + ".png")
                    if os.path.isfile(p):
                        gen = p
                        break
            flipped = spine_flip(spine_notes, sim)
            tw, th = spine_target_px(d, a.spine_px_per_mm)
            if gen:
                src_img, spine_source, src_name = read_img(gen), "typeset" if val else "generated", os.path.basename(gen)
            else:
                crop = read_img(os.path.join(a.crops_dir, os.path.basename(row[cfg["columns"]["crop_file"]])))
                src_img = trimmed_crop(crop, row, not a.no_trim)
                if flipped:
                    src_img = cv2.rotate(src_img, cv2.ROTATE_180)
                spine_source, src_name = "crop", os.path.basename(row[cfg["columns"]["crop_file"]])
            spine, finfo = fit_no_stretch(src_img, tw, th)
            cv2.imwrite(os.path.join(odir, "top.png"), spine)

            # --- other faces -------------------------------------------------------------------------------------
            # bottom = this SKU's own spine (same file as top, no flip: the bottom's image axes (right +X, up +Z) are
            # defined from outside like the top's (right -X, up +Z), so an upright spine reads correctly on both).
            # front/back: nosize dir > generated family faces (size mismatch) > current family faces (size mismatch).
            # left/right: generated family faces > current family faces.
            fkey = "%s__%s" % (sname, fam)
            fam_tex = os.path.join(sets[sname]["textures"], fam)

            def pick(dirs, f):
                for tag, base in dirs:
                    if base and os.path.isfile(os.path.join(base, fkey if tag != "family" else "", f + ".png")):
                        return tag, os.path.join(base, fkey if tag != "family" else "", f + ".png")
                return "family", os.path.join(fam_tex, f + ".png")
            gen = [("generated", a.faces_dir)]
            fb_dirs = [("nosize", a.nosize_faces_dir)] + gen
            fits, srcs = {}, {}
            cv2.imwrite(os.path.join(odir, "bottom.png"), spine)
            srcs["bottom"] = "own spine"
            for f in ("front", "back", "left", "right"):
                tag, src = pick(fb_dirs if f in ("front", "back") else gen, f)
                srcs[f] = tag
                img, info = fit_face(read_img(src), f, fam_d, d)
                if info and info["mode"] != "stretch":
                    fits[f] = info["mode"]
                cv2.imwrite(os.path.join(odir, f + ".png"), img)
            mism_val = any(srcs[f] != "nosize" for f in ("front", "back"))
            faces_from = "front/back %s, left/right %s, bottom own spine" % (srcs["front"], srcs["left"])
            listed = {}

            poly = [[int(float(v)) for v in p.split(",")] for p in row["poligon_xy"].split()]
            elig, why = shelf_rule(d["height"])
            e = {
                "family": fam, "family_set": sname,
                "label": "%s  %s" % (sim, size.replace(" mm", "")),
                "line": line, "device_type": line, "sim_id": sim,
                "brand": fspec.get("brand", row["merek"]), "product": fspec["product"],
                "size": size, "size_source": "hospital_crop_csv",
                "ref": ref, "date": date, "request_text": row["permintaan"],
                "ocr_targets": {"brand": True, "size": True, "ref": bool(ref)},
                "flipped_on_shelf": flipped if flipped is not None else "unknown",
                "source_photo": row["foto"], "source_polygon_px": poly,
                "twins_in_photo": int(row[cfg["columns"]["twins"]] or 0),
                "neighbour_shelf": row["rak_tetangga"].strip() == "1",
                "dims_mm": d, **dinfo,
                "mass_kg": fspec["mass_kg"], "mass_source": "estimate",
                "shelf_eligible": elig, "spine_source": spine_source, "spine_file": src_name,
                "spine_fit": {"mode": finfo["mode"], "aspect_change_pct": finfo["aspect_change_pct"],
                              "pad_pct": finfo.get("pad_pct", 0.0), "crop_pct": finfo.get("crop_pct", 0.0)},
                "faces_from": faces_from, "faces_key": fkey, "face_sources": srcs,
                "face_size_mismatch": mism_val,
                "photo": os.path.relpath(os.path.join(a.crops_dir, os.path.basename(row[cfg["columns"]["crop_file"]])), a.root),
                "evidence": "%s; request '%s'; ref %s; spine %s (%s); thickness %s; faces %s"
                            % (sim, row["permintaan"], ref or "not read", spine_source, src_name, dinfo["dims_source"], faces_from),
                "textures": {"top": "%s (%s)" % (spine_source, src_name), "bottom": "own spine (same file as top)",
                             **{f: "%s faces" % srcs[f] for f in ("front", "back", "left", "right")}},
            }
            if val:
                e["lot"] = val.get("lot") or None
                if val.get("best_guess"):
                    e["best_guess_fields"] = list(val["best_guess"])
            if listed:
                e["face_size_strings"] = listed
            if fits:
                e["face_fit_modes"] = fits
            if date:
                e["ocr_targets_note"] = "date read on the crop: %s" % date
            if not elig:
                e["shelf_exclude_reason"] = why
            entries[bid] = e
        except Exception as ex:      # one bad row must not stop the set
            failed.append((sim, "%s: %s" % (type(ex).__name__, ex)))
    return entries, failed


def write_yaml(a, cfg, entries):
    base = yaml.safe_load(open(cfg["sets"]["main"]["boxes_yaml"]))
    doc = {"boxes": entries}
    for k in ("physics_material", "collision", "rigid_body", "physics_scene", "floor_material"):
        doc[k] = base[k]
    path = os.path.join(a.out_dir, "catalog_boxes.yaml")
    with open(path, "w") as f:
        f.write("# PRIVATE simulation set (generated by tools/build_sim300.py): do not publish.\n")
        yaml.safe_dump(doc, f, sort_keys=False, allow_unicode=True, width=120)
    return path, doc


def build_usd_files(a, doc):
    import build_usd as bu
    from pxr import Usd
    usd_dir = os.path.join(a.out_dir, "usd")
    os.makedirs(usd_dir, exist_ok=True)
    tex_root = os.path.join(a.out_dir, "textures")
    for name, spec in doc["boxes"].items():
        s = dict(spec)
        if s.get("ref") is None:
            s.pop("ref", None)          # customData cannot hold null; verify_usd accepts an absent ref when none is expected
        bu.build_box(name, s, doc, usd_dir, tex_root)
        stage = Usd.Stage.Open(os.path.join(usd_dir, name + ".usda"))
        prim = stage.GetDefaultPrim()
        cd = dict(prim.GetCustomData())
        cd.update({"sim_id": spec["sim_id"], "request_text": spec["request_text"],
                   "ocr_targets": {k: bool(v) for k, v in spec["ocr_targets"].items()},
                   "size": spec["size"], "spine_source": spec["spine_source"]})
        if spec.get("ref"):
            cd["ref"] = spec["ref"]
        prim.SetCustomData(cd)
        stage.GetRootLayer().Save()
    eligible = [n for n in doc["boxes"] if doc["boxes"][n]["shelf_eligible"]]
    bu.build_scene(eligible, doc["boxes"], usd_dir, doc, a.scene_cols, 0.05)
    return usd_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--crops-dir", required=True)
    ap.add_argument("--line-sizes", required=True, help="csv with produk, rasio_punggung_median per line")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--spines-dir", default=None, help="generated upright spines <sim_id>.png (override the crops)")
    ap.add_argument("--spine-notes", default=None, help="json notes of the generated spines (default <spines-dir>/notes.json)")
    ap.add_argument("--faces-dir", default=None, help="<dir>/<set>__<family>/{front,back,left,right,bottom}.png (+ notes.json)")
    ap.add_argument("--nosize-faces-dir", default=None, help="<dir>/<set>__<family>/{front,back}.png without any size text")
    ap.add_argument("--values", default=None, help="json {<sim_id>: {ref, lot, date, ..}}: the printed texts of typeset spines (tools/spine_studio)")
    ap.add_argument("--spine-px-per-mm", type=float, default=PX_PER_MM)
    ap.add_argument("--thickness-from-ratio", action="store_true",
                    help="use the line's spine-ratio thickness when it differs >8 %% from the family's (default: family)")
    ap.add_argument("--root", default=os.path.dirname(HERE), help="medical_boxes root (photo paths in the yaml are relative to it)")
    ap.add_argument("--no-trim", action="store_true", help="keep the padding around the crops' rectangle")
    ap.add_argument("--scene-cols", type=int, default=20)
    ap.add_argument("--only", default=None, help="comma list of sim_ids to build (default all)")
    ap.add_argument("--skip-usd", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--skip-viewer", action="store_true")
    ap.add_argument("--viewer-meta", default=None, help="json for make_viewer --meta-json")
    ap.add_argument("--viewer-tex-max", type=int, default=512)
    a = ap.parse_args()
    a.out_dir = os.path.abspath(a.out_dir)
    a.crops_dir = os.path.abspath(a.crops_dir)
    a.root = os.path.abspath(a.root)
    cfg = yaml.safe_load(open(a.config))
    rows = read_csv(a.csv)
    if a.only:
        keep = set(a.only.split(","))
        rows = [r for r in rows if r["sim_id"] in keep]
    ratios = {r["produk"]: r for r in read_csv(a.line_sizes)}
    os.makedirs(a.out_dir, exist_ok=True)
    entries, failed = build_entries(a, cfg, rows, ratios)
    ypath, doc = write_yaml(a, cfg, entries)
    from collections import Counter
    print("boxes: %d  failed: %d" % (len(entries), len(failed)))
    print("spine_source:", dict(Counter(e["spine_source"] for e in entries.values())))
    ch = Counter(e["line"] for e in entries.values() if e["dims_source"] == "line_ratio")
    print("thickness from ratio (opt-in): %d boxes, lines %s" % (sum(ch.values()), dict(ch)))
    print("face_size_mismatch:", dict(Counter(str(e["face_size_mismatch"]) for e in entries.values())))
    for sim, why in failed:
        print("FAILED", sim, why)
    if failed:
        with open(os.path.join(a.out_dir, "build_failed.json"), "w") as f:
            json.dump(failed, f, indent=1)
    if not a.skip_usd:
        usd_dir = build_usd_files(a, doc)
        print("usd:", usd_dir)
    py = sys.executable
    vjson = os.path.join(a.out_dir, "verify.json")
    if not a.skip_verify:
        r = subprocess.run([py, os.path.join(HERE, "verify_usd.py"), "--boxes-yaml", ypath,
                            "--usd-dir", os.path.join(a.out_dir, "usd"),
                            "--textures-root", os.path.join(a.out_dir, "textures"), "--json", vjson],
                           capture_output=True, text=True)
        with open(os.path.join(a.out_dir, "verify.log"), "w") as f:
            f.write(r.stdout + r.stderr)
        print("verify:", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:])
    if not a.skip_viewer and os.path.isfile(vjson):
        cmd = [py, os.path.join(HERE, "make_viewer.py"), "--catalog", "--boxes-yaml", ypath,
               "--usd-dir", os.path.join(a.out_dir, "usd"), "--verify-json", vjson,
               "--group-field", "device_type", "--tex-max", str(a.viewer_tex_max),
               "--out", os.path.join(a.out_dir, "viewer.html")]
        if a.viewer_meta:
            cmd += ["--meta-json", a.viewer_meta]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print("viewer:", (r.stdout + r.stderr).strip().splitlines()[-1])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
