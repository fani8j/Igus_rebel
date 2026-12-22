#!/usr/bin/env python3
"""Spine studio: a local web page to typeset box spines for any size and export the boxes.

    python3 server.py --templates DIR --set DIR [--port 8124] [--usd-python PATH]

Listens on 127.0.0.1 only.
"""
import argparse
import io
import json
import os
import shutil
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export as ex  # noqa: E402
import render as R  # noqa: E402
from export import StudioError  # noqa: E402

STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
MAX_BODY = 2 * 1024 * 1024
TEXT_ONLY = ("font", "axes", "x_scale", "align", "tracking", "max")
EDITABLE = TEXT_ONLY + ("color", "box")
FIELD_INFO = ("key", "type", "format", "rotate") + EDITABLE


# ---------------------------------------------------------------- fonts and field changes


def font_list():
    """[{name, axes: [{tag, min, max, default}]}] of the bundled fonts."""
    out = []
    for name in sorted(os.listdir(R.FONTS)):
        if not name.lower().endswith((".ttf", ".otf")):
            continue
        axes = []
        try:
            f = R.ImageFont.truetype(os.path.join(R.FONTS, name), 20, layout_engine=0)
            for a in f.get_variation_axes():
                axes.append({"tag": R.ax_tag(a["name"]), "min": a["minimum"], "max": a["maximum"],
                             "default": a["default"]})
        except OSError:          # static font: no variation axes
            pass
        out.append({"name": name, "axes": axes})
    return out


def _number(v, lo, hi, what):
    if not ex._is_num(v) or not lo <= v <= hi:
        raise StudioError("%s must be a number from %g to %g." % (what, lo, hi))
    return v


def apply_changes(t, field, changes, fonts):
    """The field with validated changes applied (a new dict); the input is not modified."""
    if not isinstance(changes, dict) or set(changes) - set(EDITABLE):
        raise StudioError("Only %s can be changed." % ", ".join(EDITABLE))
    if field["type"] != "text" and set(changes) & set(TEXT_ONLY):
        raise StudioError("A code field only has a position, a size and a colour.")
    f = dict(field)
    W, H = t["size_px"]
    by_name = {x["name"]: x for x in fonts}
    for k, v in changes.items():
        if k == "font":
            if not isinstance(v, str) or v not in by_name:
                raise StudioError("Unknown font.")
        elif k == "axes":
            if not isinstance(v, dict):
                raise StudioError("Font settings must be a table of axis values.")
        elif k == "x_scale":
            _number(v, 0.3, 3.0, "Width factor")
        elif k == "tracking":
            _number(v, -0.5, 1.0, "Letter spacing")
        elif k == "align":
            if v not in ("left", "center", "right"):
                raise StudioError("Align must be left, center or right.")
        elif k == "color":
            if not (isinstance(v, list) and len(v) == 3 and all(type(c) is int and 0 <= c <= 255 for c in v)):
                raise StudioError("Colour must be three whole numbers from 0 to 255.")
        elif k == "box":
            if not (isinstance(v, list) and len(v) == 4):
                raise StudioError("Box must be x, y, width, height.")
            x = _number(v[0], -W, 2 * W, "Box x")
            y = _number(v[1], -H, 2 * H, "Box y")
            w = _number(v[2], 2, W, "Box width")
            h = _number(v[3], 2, H, "Box height")
            if x + w <= 0 or y + h <= 0 or x >= W or y >= H:
                raise StudioError("The box would be outside the picture.")
        elif k == "max" and v is not None:
            _number(v, 2, max(W, H), "Longest text")
        f[k] = v
    if f["type"] == "text" and ("font" in changes or "axes" in changes):
        font = by_name.get(f["font"])
        if font is None:
            if "axes" in changes:
                raise StudioError("Font settings need one of the bundled fonts.")
        else:
            ranges = {a["tag"]: a for a in font["axes"]}
            axes = f.get("axes") or {}
            if "axes" in changes:
                for tag, val in changes["axes"].items():
                    if tag not in ranges:
                        raise StudioError("This font has no '%s' setting." % str(tag)[:8])
                    _number(val, ranges[tag]["min"], ranges[tag]["max"], tag)
            f["axes"] = {tag: val for tag, val in axes.items() if tag in ranges}
    return f


def find_field(t, key):
    idx = [i for i, f in enumerate(t["fields"]) if f["key"] == key]
    if not idx:
        raise StudioError("This template has no such printed field.")
    return idx


def with_overrides(t, override, fonts):
    if not isinstance(override, dict):
        raise StudioError("Bad lettering preview.")
    fields = list(t["fields"])
    for key, changes in override.items():
        for i in find_field(t, key):
            fields[i] = apply_changes(t, fields[i], changes, fonts)
    return dict(t, fields=fields)


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------- application


class Studio:
    def __init__(self, templates, set_dir, usd_python=ex.DEFAULT_USD_PYTHON):
        self.templates = ex.Templates(templates)
        self.set = ex.BoxSet(set_dir)
        self.usd_python = usd_python
        self.fonts = font_list()
        self.jobs = {}
        self.field_lock = threading.Lock()

    def lines(self):
        out = []
        try:
            counts, set_error = self.set.counts(), None
        except StudioError as e:
            counts, set_error = {}, str(e)
        for slug, t in self.templates.scan().items():
            if "error" in t:
                out.append({"slug": slug, "line": slug, "error": t["error"]})
                continue
            dims, note = None, set_error
            if not set_error:
                try:
                    dims = self.set.base(t["line"])[1].get("dims_mm")
                except StudioError as e:
                    note = str(e)
            out.append({"slug": slug, "line": t["line"], "variant": t.get("variant") or "",
                        "sizes": t.get("sizes") or [], "defaults": t.get("defaults") or {},
                        "ref_pattern": t.get("ref_pattern"),
                        "fields": [{k: f.get(k) for k in FIELD_INFO} for f in t["fields"]],
                        "size_mm": t["size_mm"], "size_px": t["size_px"], "dims_mm": dims,
                        "count": counts.get(t["line"], 0), "set_problem": note})
        return out

    def field(self, body):
        slug, key = body.get("slug"), body.get("key")
        if not isinstance(slug, str) or not isinstance(key, str):
            raise StudioError("slug and key are required.")
        with self.field_lock:
            t = self.templates.get(slug)
            path = os.path.join(t["folder"], "template.json")
            orig = path + ".orig"
            with open(path, encoding="utf-8") as fh:
                raw = json.load(fh)
            idx = find_field(raw, key)
            if body.get("reset") is True:
                if os.path.isfile(orig):
                    with open(orig, encoding="utf-8") as fh:
                        first = [f for f in json.load(fh)["fields"] if f["key"] == key]
                    if len(first) != len(idx):
                        raise StudioError("The saved original does not match this template any more.")
                    for i, f in zip(idx, first):
                        raw["fields"][i] = f
                    _write_json(path, raw)
            else:
                changes = body.get("changes")
                if not changes:
                    raise StudioError("There is nothing to save.")
                for i in idx:
                    raw["fields"][i] = apply_changes(raw, raw["fields"][i], changes, self.fonts)
                if not os.path.exists(orig):
                    shutil.copyfile(path, orig + ".tmp")
                    os.replace(orig + ".tmp", orig)
                _write_json(path, raw)
            return {"ok": True, "field": {k: raw["fields"][idx[0]].get(k) for k in FIELD_INFO}}

    def start_export(self, body):
        name, rows = body.get("name"), body.get("rows")
        if not isinstance(name, str) or not ex.NAME_RE.fullmatch(name):
            raise StudioError("The name may use a-z, 0-9, _ and - (1 to 40 characters).")
        ex.check_rows(self.templates, self.set, rows)
        folder = ex.prepare_dir(self.set, name)
        job = uuid.uuid4().hex[:12]
        st = {"job": job, "state": "running", "done": 0, "total": len(rows), "step": "writing textures",
              "log": [], "folder": folder, "pass": None, "fail": None, "error": None}
        self.jobs[job] = st
        threading.Thread(target=self._export, args=(st, rows), daemon=True).start()
        return {"job": job, "folder": folder}

    def _export(self, st, rows):
        def progress(done, total):
            st.update(done=done, total=total)
        log = st["log"].append
        try:
            ex.write_boxes(self.templates, self.set, rows, st["folder"], progress, log)
            st["step"] = "building USD files"
            n_pass, n_fail = ex.run_usd(st["folder"], self.usd_python, log)
            log("verify: %d PASS, %d FAIL" % (n_pass, n_fail))
            st.update({"pass": n_pass, "fail": n_fail, "state": "done", "step": "finished"})
        except Exception as e:      # the job must always end with a state the page can show
            st.update(state="failed", step="failed",
                      error=str(e) if isinstance(e, StudioError) else "%s: %s" % (type(e).__name__, e))


class Handler(BaseHTTPRequestHandler):
    server_version = "SpineStudio"

    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json(self, obj, code=200):
        self.send(code, json.dumps(obj).encode("utf-8"), "application/json")

    def host_ok(self):
        port = self.server.server_address[1]
        if self.headers.get("Host") in ("127.0.0.1:%d" % port, "localhost:%d" % port):
            return True
        self.json({"error": "This server only answers to 127.0.0.1 or localhost."}, 403)
        return False

    def guard(self, fn):
        if not self.host_ok():
            return
        try:
            fn()
        except StudioError as e:
            self.json({"error": str(e)}, 409 if "already exists" in str(e) else 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            sys.stderr.write("error on %s: %s: %s\n" % (urlsplit(self.path).path, type(e).__name__, e))
            self.json({"error": "Server error (%s)." % type(e).__name__}, 500)

    def do_GET(self):
        self.guard(self.get)

    def do_POST(self):
        self.guard(self.post)

    def get(self):
        app = self.server.app
        url = urlsplit(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        path = url.path
        if path in STATIC:
            name, ctype = STATIC[path]
            with open(os.path.join(HERE, "static", name), "rb") as fh:
                self.send(200, fh.read(), ctype)
        elif path == "/api/lines":
            self.json(app.lines())
        elif path == "/api/fonts":
            self.json(app.fonts)
        elif path == "/api/render":
            t = app.templates.get(q.get("slug"))
            try:
                scale = float(q.get("scale", 1))
                override = json.loads(q["override"]) if q.get("override") else {}
            except ValueError:
                raise StudioError("Bad scale or lettering preview.")
            if not 1 <= scale <= 3:
                raise StudioError("Scale must be from 1 to 3.")
            values = ex.values_for(t, {k: q[k] for k in ex.VALUE_KEYS if k in q})
            im = ex.render_spine(with_overrides(t, override, app.fonts), values, scale)
            buf = io.BytesIO()
            im.save(buf, "PNG", compress_level=1)
            self.send(200, buf.getvalue(), "image/png")
        elif path == "/api/face":
            face = q.get("face")
            if face not in ex.SIDE_FACES:
                raise StudioError("Unknown face.")
            bid = app.set.base(app.templates.get(q.get("slug"))["line"])[0]
            with open(app.set.face_path(bid, face), "rb") as fh:
                self.send(200, fh.read(), "image/png")
        elif path == "/api/ref":
            t = app.templates.get(q.get("slug"))
            d, l = ex.clean_value("diameter", q.get("diameter")), ex.clean_value("length", q.get("length"))
            self.json({"ref": ex.values_for(t, {"diameter": d, "length": l})["ref"] if t.get("ref_pattern") else ""})
        elif path.startswith("/api/export/"):
            st = app.jobs.get(path[len("/api/export/"):])
            if st is None:
                self.json({"error": "Unknown export job."}, 404)
            else:
                self.json(dict(st, log=st["log"][-200:]))
        else:
            self.json({"error": "Not found."}, 404)

    def post(self):
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return self.json({"error": "POST needs Content-Type application/json."}, 415)
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            n = -1
        if not 0 <= n <= MAX_BODY:
            return self.json({"error": "Request body is missing or too large."}, 413)
        try:
            body = json.loads(self.rfile.read(n))
        except ValueError:
            raise StudioError("The request is not valid JSON.")
        if not isinstance(body, dict):
            raise StudioError("The request must be a JSON object.")
        path = urlsplit(self.path).path
        if path == "/api/field":
            self.json(self.server.app.field(body))
        elif path == "/api/export":
            self.json(self.server.app.start_export(body))
        else:
            self.json({"error": "Not found."}, 404)


def make_server(studio, port):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    srv.app = studio
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--templates", required=True, help="folder of <slug>/{template.json,blank.png}")
    ap.add_argument("--set", required=True, help="built set folder (catalog_boxes.yaml, textures/)")
    ap.add_argument("--port", type=int, default=8124)
    ap.add_argument("--usd-python", default=ex.DEFAULT_USD_PYTHON)
    a = ap.parse_args()
    for p in (a.templates, a.set):
        if not os.path.isdir(p):
            ap.error("not a folder: %s" % p)
    srv = make_server(Studio(a.templates, a.set, a.usd_python), a.port)
    print("Spine studio: http://127.0.0.1:%d/   (Ctrl+C to stop)" % srv.server_address[1], flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
