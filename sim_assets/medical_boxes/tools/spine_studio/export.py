#!/usr/bin/env python3
"""Export typeset boxes from a set: textures, catalog_boxes.yaml, USD files and a verify run.

    python3 export.py --templates DIR --set DIR --out NAME_OR_DIR --rows rows.csv [--usd-python PATH] [--skip-usd]

rows.csv columns: slug, diameter, length and optionally ref, lot, date, mfg, sn.  An empty cell means "automatic"
(REF from the size pattern) or the template's default.  --out NAME writes <set>/studio_exports/NAME; --out with a
path writes that folder.  An existing folder is never overwritten.

The USD step runs this same file with the USD python (--usd-stage DIR), which uses ../build_sim300.py and
../verify_usd.py.
"""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
sys.path.insert(0, HERE)

FACES = ["front", "back", "top", "bottom", "left", "right"]
SIDE_FACES = ["front", "back", "left", "right"]
EXPORT_PX_PER_MM = 8.0
DEFAULT_USD_PYTHON = "/media/farhan/My Passport/igus_nvidia/venvs/usd/bin/python"
NAME_RE = re.compile(r"[a-z0-9_-]{1,40}")
NUM_RE = re.compile(r"[0-9]{1,4}(?:[.,][0-9]{1,3})?")
TEXT_KEYS = ("ref", "lot", "date", "mfg", "sn")
VALUE_KEYS = ("diameter", "length") + TEXT_KEYS
MAX_ROWS = 2000
# fields of a set entry that describe the source photo (or a review of it), not the generated box
PHOTO_FIELDS = ("source_photo", "source_polygon_px", "photo", "evidence", "twins_in_photo", "flipped_on_shelf",
                "neighbour_shelf", "spine_file", "spine_fit", "ocr_targets_note", "quality", "face_size_strings")

RENDER_LOCK = threading.Lock()
YamlLoader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


class StudioError(Exception):
    """A problem that can be shown to the user as it is."""


# ---------------------------------------------------------------- templates and set


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) < 1e7


def check_template(t):
    """Raise ValueError when a template.json lacks something the studio needs."""
    if not isinstance(t, dict) or not isinstance(t.get("line"), str):
        raise ValueError("'line' is missing")
    for k in ("size_px", "size_mm"):
        v = t.get(k)
        if not (isinstance(v, list) and len(v) == 2 and all(_is_num(x) and x > 0 for x in v)):
            raise ValueError("'%s' must be two positive numbers" % k)
    if not isinstance(t.get("fields"), list):
        raise ValueError("'fields' must be a list")
    for f in t["fields"]:
        box = f.get("box") if isinstance(f, dict) else None
        if not (box and len(box) == 4 and all(_is_num(x) for x in box)) or not f.get("key") or not f.get("type"):
            raise ValueError("every field needs key, type and box")
        if f["type"] == "text" and not f.get("font"):
            raise ValueError("text field '%s' has no font" % f["key"])


class Templates:
    """<root>/<slug>/{template.json,blank.png}; re-read when a file's mtime changes."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        self._cache = {}
        self._lock = threading.Lock()

    def scan(self):
        """{slug: template dict, or {"error": text}}"""
        out = {}
        try:
            names = sorted(os.listdir(self.root))
        except OSError:
            return out
        with self._lock:
            for slug in names:
                folder = os.path.join(self.root, slug)
                tj, blank = os.path.join(folder, "template.json"), os.path.join(folder, "blank.png")
                if not os.path.isfile(tj):
                    continue
                try:
                    stamp = (os.stat(tj).st_mtime_ns, os.stat(blank).st_mtime_ns)
                except OSError:
                    out[slug] = {"error": "blank.png is missing"}
                    continue
                hit = self._cache.get(slug)
                if not hit or hit[0] != stamp:
                    try:
                        with open(tj, encoding="utf-8") as fh:
                            t = json.load(fh)
                        check_template(t)
                        t["folder"] = folder
                        t["slug"] = slug
                    except (OSError, ValueError) as ex:
                        t = {"error": "template.json: %s" % ex}
                    hit = self._cache[slug] = (stamp, t)
                out[slug] = hit[1]
        return out

    def get(self, slug):
        t = self.scan().get(slug)
        if t is None:
            raise StudioError("Unknown product line template.")
        if "error" in t:
            raise StudioError(t["error"])
        return t


class BoxSet:
    """A built set folder: catalog_boxes.yaml and textures/<id>/<face>.png."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.yaml_path = os.path.join(self.root, "catalog_boxes.yaml")
        self._stamp = None
        self._doc = None
        self._lock = threading.Lock()

    def doc(self):
        with self._lock:
            try:
                stamp = os.stat(self.yaml_path).st_mtime_ns
                if stamp != self._stamp:
                    with open(self.yaml_path, encoding="utf-8") as fh:
                        doc = yaml.load(fh, Loader=YamlLoader)
                    if not isinstance(doc, dict) or not isinstance(doc.get("boxes"), dict):
                        raise StudioError("catalog_boxes.yaml has no 'boxes' table.")
                    self._doc, self._stamp = doc, stamp
            except (OSError, yaml.YAMLError) as ex:
                raise StudioError("Cannot read catalog_boxes.yaml of the set (%s)." % type(ex).__name__)
            return self._doc

    def base(self, line):
        """(id, entry) of the first box of a product line."""
        for bid, e in self.doc()["boxes"].items():
            if e.get("line") == line:
                return bid, e
        raise StudioError("The set has no box of this product line, so there is no base box.")

    def counts(self):
        n = {}
        for e in self.doc()["boxes"].values():
            n[e.get("line")] = n.get(e.get("line"), 0) + 1
        return n

    def face_path(self, bid, face):
        if face not in FACES or os.path.basename(str(bid)) != str(bid) or str(bid) in ("", ".", ".."):
            raise StudioError("Bad face request.")
        p = os.path.join(self.root, "textures", str(bid), face + ".png")
        if not os.path.isfile(p):
            raise StudioError("The set has no %s picture for the base box." % face)
        return p


# ---------------------------------------------------------------- values and rendering


def clean_value(key, v):
    """Validate one typed value; returns the string."""
    s = "" if v is None else str(v).strip()
    if key in ("diameter", "length"):
        if s and not NUM_RE.fullmatch(s):
            raise StudioError("%s must be a number such as 2.75 or 15." % key.capitalize())
    elif len(s) > 64 or not s.isprintable():
        raise StudioError("%s must be at most 64 printable characters." % key.upper())
    return s


def values_for(t, given):
    """All printed values: what was given, else the automatic REF, else the template's default."""
    import render as R
    defaults = t.get("defaults") or {}
    out = {}
    for key in VALUE_KEYS:
        if key in given and given[key] is not None:
            out[key] = clean_value(key, given[key])
    for key in VALUE_KEYS:
        if key in out or (key == "ref" and t.get("ref_pattern")):
            continue
        out[key] = str(defaults.get(key) or "")
    if "ref" not in out:
        try:
            out["ref"] = R.ref_from_pattern(t.get("ref_pattern"), out.get("diameter", ""), out.get("length", ""))
        except (KeyError, IndexError, ValueError):
            raise StudioError("The template's REF pattern is not usable.")
    return out


def render_spine(t, values, scale=1.0):
    import render as R
    with RENDER_LOCK:
        try:
            return R.render(t, values, scale)
        except StudioError:
            raise
        except Exception as ex:      # a bad template value must become words, not a dropped connection
            raise StudioError("Cannot render this template (%s: %s)." % (type(ex).__name__, ex))


def printed_number(t, key, value):
    import render as R
    fmt = next((f.get("format", "int") for f in t["fields"] if f["key"] == key), None)
    if fmt is None:
        fmt = "min0"
    return R.fmt_number(value, fmt)


# ---------------------------------------------------------------- export


def check_rows(templates, box_set, rows):
    """Validate every row before anything is written; returns [(template, values, base id, base entry)]."""
    if not isinstance(rows, list) or not rows:
        raise StudioError("The export list is empty.")
    if len(rows) > MAX_ROWS:
        raise StudioError("At most %d boxes per export." % MAX_ROWS)
    out = []
    for i, row in enumerate(rows, 1):
        try:
            if not isinstance(row, dict):
                raise StudioError("not a row")
            unknown = set(row) - set(VALUE_KEYS) - {"slug"}
            if unknown:
                raise StudioError("unknown column %s" % ", ".join(sorted(map(str, unknown))))
            t = templates.get(str(row.get("slug")))
            values = values_for(t, row)
            if not values["diameter"] or not values["length"]:
                raise StudioError("diameter and length are required")
            bid, entry = box_set.base(t["line"])
            for face in SIDE_FACES:
                box_set.face_path(bid, face)
            out.append((t, values, bid, entry))
        except StudioError as ex:
            raise StudioError("Row %d: %s" % (i, ex))
    return out


def box_id(slug, d, l, used):
    def tag(s):
        return re.sub(r"[^A-Za-z0-9_]", "_", s.replace(".", "p").replace(",", "p"))
    base = "gen_%s_%sx%s" % (re.sub(r"[^A-Za-z0-9_]", "_", slug), tag(d), tag(l))
    bid, n = base, 1
    while bid in used:
        n += 1
        bid = "%s_%d" % (base, n)
    return bid


def new_entry(base, t, values, number):
    d, l = printed_number(t, "diameter", values["diameter"]), printed_number(t, "length", values["length"])
    size = "%s x %s mm" % (d, l)
    keys = {f["key"] for f in t["fields"]}
    ref = values["ref"] or None
    sim = "GEN%03d" % number
    e = {k: v for k, v in base.items() if k not in PHOTO_FIELDS}
    ocr = dict(base.get("ocr_targets") or {"brand": True})
    ocr.update(size=bool(keys & {"diameter", "length"}), ref=bool(ref) and "ref" in keys)
    e.update(sim_id=sim, label="%s  %s x %s" % (sim, d, l), size=size, size_source="spine_studio", ref=ref,
             date=(values["date"] or None) if "date" in keys else None,
             request_text="%s %s x %s" % (t["line"].lower(), d, l), spine_source="typeset", ocr_targets=ocr)
    e["textures"] = dict(base.get("textures") or {}, top="typeset spine", bottom="same as top")
    return e


def write_boxes(templates, box_set, rows, out_dir, progress=lambda done, total: None, log=lambda line: None):
    """Write textures and catalog_boxes.yaml into out_dir (which must be empty or new)."""
    from PIL import Image
    checked = check_rows(templates, box_set, rows)
    doc = box_set.doc()
    entries, warned = {}, set()
    for i, (t, values, base_id, base) in enumerate(checked, 1):
        d, l = printed_number(t, "diameter", values["diameter"]), printed_number(t, "length", values["length"])
        bid = box_id(t["slug"], d, l, entries)
        folder = os.path.join(out_dir, "textures", bid)
        os.makedirs(folder)
        size = (max(1, int(round(t["size_mm"][0] * EXPORT_PX_PER_MM))),
                max(1, int(round(t["size_mm"][1] * EXPORT_PX_PER_MM))))
        with Image.open(os.path.join(t["folder"], "blank.png")) as blank:
            scale = size[0] / blank.width
        spine = render_spine(t, values, scale)
        if spine.size != size:
            spine = spine.resize(size, Image.LANCZOS)
        spine.save(os.path.join(folder, "top.png"))
        shutil.copyfile(os.path.join(folder, "top.png"), os.path.join(folder, "bottom.png"))
        for face in SIDE_FACES:
            shutil.copyfile(box_set.face_path(base_id, face), os.path.join(folder, face + ".png"))
        dims = base.get("dims_mm") or {}
        if t["slug"] not in warned and dims.get("height") and dims.get("thickness"):
            box_ratio, spine_ratio = dims["height"] / dims["thickness"], size[0] / size[1]
            if abs(box_ratio - spine_ratio) / box_ratio >= 0.05:
                warned.add(t["slug"])
                log("WARNING %s: template spine is %g x %g mm but the base box is %g x %g mm; the texture "
                    "aspect check will fail." % (t["slug"], t["size_mm"][0], t["size_mm"][1],
                                                 dims["height"], dims["thickness"]))
        entries[bid] = new_entry(base, t, values, i)
        if not values["ref"] and any(f["key"] == "ref" for f in t["fields"]):
            log("WARNING %s: no REF (no rule for this size and none typed); it is left blank." % bid)
        log("wrote textures of %s" % bid)
        progress(i, len(checked))
    out = {"boxes": entries}
    for k in ("physics_material", "collision", "rigid_body", "physics_scene", "floor_material"):
        if k in doc:
            out[k] = doc[k]
    with open(os.path.join(out_dir, "catalog_boxes.yaml"), "w", encoding="utf-8") as fh:
        fh.write("# PRIVATE generated boxes (spine studio): do not publish.\n")
        yaml.safe_dump(out, fh, sort_keys=False, allow_unicode=True, width=120)
    return list(entries)


def run_usd(out_dir, usd_python, log=lambda line: None):
    """Build USD files and verify them with the USD python; returns (pass count, fail count)."""
    if not usd_python or not os.path.isfile(usd_python):
        raise StudioError("USD python not found: %s. Textures and yaml were written, USD files were not." % usd_python)
    cmd = [usd_python, "-B", os.path.abspath(__file__), "--usd-stage", out_dir]
    if shutil.which("nice"):
        cmd = ["nice", "-n", "19"] + cmd
    log("building and verifying USD files")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as ex:
        raise StudioError("USD step did not run (%s)." % type(ex).__name__)
    result = None
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            result = json.loads(line[7:])
        elif line.strip():
            log(line)
    if r.returncode != 0 or result is None:
        for line in r.stderr.strip().splitlines()[-8:]:
            log(line)
        raise StudioError("USD step failed (exit code %d), see the log." % r.returncode)
    return result["pass"], result["fail"]


def prepare_dir(box_set, out):
    """Create the export folder; an existing one is refused."""
    if NAME_RE.fullmatch(out):
        parent = os.path.join(box_set.root, "studio_exports")
        os.makedirs(parent, exist_ok=True)
        path = os.path.join(parent, out)
    else:
        path = os.path.abspath(out)
        os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        os.mkdir(path)
    except FileExistsError:
        raise StudioError("An export with this name already exists. Choose another name.")
    return path


def usd_stage(out_dir):
    """Runs inside the USD python."""
    sys.path.insert(0, TOOLS)
    import build_sim300
    with open(os.path.join(out_dir, "catalog_boxes.yaml"), encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    eligible = any(e.get("shelf_eligible", True) for e in doc["boxes"].values())
    for e in doc["boxes"].values():
        e.setdefault("shelf_eligible", True)
    usd_dir = build_sim300.build_usd_files(argparse.Namespace(out_dir=out_dir, scene_cols=20 if eligible else 0), doc)
    vjson = os.path.join(out_dir, "verify.json")
    r = subprocess.run([sys.executable, "-B", os.path.join(TOOLS, "verify_usd.py"),
                        "--boxes-yaml", os.path.join(out_dir, "catalog_boxes.yaml"), "--usd-dir", usd_dir,
                        "--textures-root", os.path.join(out_dir, "textures"), "--json", vjson],
                       capture_output=True, text=True)
    with open(os.path.join(out_dir, "verify.log"), "w", encoding="utf-8") as fh:
        fh.write(r.stdout + r.stderr)
    if not os.path.isfile(vjson):
        sys.stderr.write(r.stderr[-2000:])
        return 1
    with open(vjson, encoding="utf-8") as fh:
        rows = json.load(fh)
    bad = [x for x in rows if not x["ok"]]
    for x in bad[:20]:
        print("FAIL %s: %s %s" % (x["box"], x["check"], x["detail"]))
    print("RESULT " + json.dumps({"pass": len(rows) - len(bad), "fail": len(bad)}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--templates")
    ap.add_argument("--set")
    ap.add_argument("--out", help="export name (under <set>/studio_exports) or a folder path")
    ap.add_argument("--rows", help="csv file")
    ap.add_argument("--usd-python", default=DEFAULT_USD_PYTHON)
    ap.add_argument("--skip-usd", action="store_true")
    ap.add_argument("--usd-stage", metavar="DIR", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.usd_stage:
        return usd_stage(os.path.abspath(a.usd_stage))
    if not (a.templates and a.set and a.out and a.rows):
        ap.error("--templates, --set, --out and --rows are required")
    try:
        templates, box_set = Templates(a.templates), BoxSet(a.set)
        with open(a.rows, encoding="utf-8-sig", newline="") as fh:
            rows = [{k: v.strip() for k, v in r.items() if k and v and v.strip()} for r in csv.DictReader(fh)]
        check_rows(templates, box_set, rows)
        out_dir = prepare_dir(box_set, a.out)
        ids = write_boxes(templates, box_set, rows, out_dir, log=print)
        print("%d box(es) in %s" % (len(ids), out_dir))
        if not a.skip_usd:
            n_pass, n_fail = run_usd(out_dir, a.usd_python, log=print)
            print("verify: %d PASS, %d FAIL" % (n_pass, n_fail))
            return 1 if n_fail else 0
    except (StudioError, OSError) as ex:
        print("error: %s" % ex, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
