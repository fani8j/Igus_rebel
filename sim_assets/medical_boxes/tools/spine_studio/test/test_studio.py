"""Tests with a synthetic template and a synthetic set (no real product data).

`python3 test/test_studio.py DIR` writes the same synthetic data into DIR/templates and DIR/set for manual runs.
"""
import http.client
import io
import json
import os
import sys
import threading
import time
from urllib.parse import urlencode

import numpy as np
import pytest
import yaml
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import export as ex  # noqa: E402
import server  # noqa: E402

SLUG, LINE = "demo_line", "Demo Line"
DIMS = {"height": 110.0, "length": 120.0, "thickness": 16.0}
TEMPLATE = {
    "line": LINE, "slug": SLUG, "variant": "", "size_px": [880, 128], "size_mm": [110, 16],
    "sizes": [["2.5", "15"], ["3.0", "20"], ["2.75", "15"]],
    "fields": [
        {"key": "diameter", "type": "text", "box": [40, 30, 140, 60], "sample": "3.0", "font": "Arimo.ttf",
         "axes": {"wght": 700}, "x_scale": 1.0, "color": [10, 10, 10], "align": "left", "rotate": 0,
         "format": "min1", "max": 140},
        {"key": "length", "type": "text", "box": [230, 30, 90, 60], "sample": "15", "font": "Arimo.ttf",
         "axes": {"wght": 700}, "color": [10, 10, 10], "align": "left", "rotate": 0, "format": "int", "max": 90},
        {"key": "ref", "type": "text", "box": [370, 20, 180, 24], "sample": "DM3015", "font": "Barlow-Medium.ttf",
         "color": [0, 0, 80], "align": "left", "max": 180},
        {"key": "lot", "type": "text", "box": [370, 60, 180, 24], "sample": "L1", "font": "Arimo.ttf",
         "color": [0, 0, 80], "max": 180},
        {"key": "barcode", "type": "barcode", "box": [600, 30, 240, 60], "color": [0, 0, 0]},
    ],
    "ref_pattern": "DM{d10:02d}{l:02d}",
    "defaults": {"diameter": "3.0", "length": "15", "lot": "A100"},
}
BASE = "sim001_demo_3x15"


def make_data(root):
    tdir, sdir = os.path.join(root, "templates", SLUG), os.path.join(root, "set")
    os.makedirs(tdir)
    Image.new("RGB", (880, 128), (235, 235, 230)).save(os.path.join(tdir, "blank.png"))
    with open(os.path.join(tdir, "template.json"), "w") as fh:
        json.dump(TEMPLATE, fh)
    tex = os.path.join(sdir, "textures", BASE)
    os.makedirs(tex)
    px = {"front": (440, 480), "back": (440, 480), "top": (440, 64), "bottom": (440, 64),
          "left": (480, 64), "right": (480, 64)}
    for i, (face, size) in enumerate(px.items()):
        Image.new("RGB", size, (40 + 30 * i, 90, 200 - 25 * i)).save(os.path.join(tex, face + ".png"))
    entry = {"family": "demo", "line": LINE, "device_type": "demo", "sim_id": "SIM001", "label": "SIM001  3 x 15",
             "brand": "Demo", "product": "Demo carton", "size": "3 x 15 mm", "ref": None, "date": None,
             "request_text": "demo line 3 x 15", "ocr_targets": {"brand": True, "size": True, "ref": False},
             "dims_mm": DIMS, "mass_kg": 0.05, "mass_source": "estimate", "shelf_eligible": True,
             "spine_source": "crop", "source_photo": "x.jpg", "source_polygon_px": [[0, 0]], "photo": "x.png",
             "evidence": "made up", "twins_in_photo": 1, "spine_file": "x.png"}
    material = {"static_friction": 0.35, "dynamic_friction": 0.3, "restitution": 0.05,
                "friction_combine_mode": "average", "restitution_combine_mode": "average"}
    doc = {"boxes": {BASE: entry}, "physics_material": material,
           "collision": {"approximation": "boundingCube", "contact_offset_m": 0.002, "rest_offset_m": 0.0},
           "rigid_body": {"solver_position_iterations": 16, "solver_velocity_iterations": 2},
           "physics_scene": {"solver_type": "TGS", "time_steps_per_second": 240, "enable_stabilization": False},
           "floor_material": dict(material, static_friction=0.5)}
    with open(os.path.join(sdir, "catalog_boxes.yaml"), "w") as fh:
        yaml.safe_dump(doc, fh, sort_keys=False)
    return os.path.join(root, "templates"), sdir


@pytest.fixture
def data(tmp_path):
    return make_data(str(tmp_path))


@pytest.fixture
def web(data, tmp_path):
    fake = tmp_path / "usd_python"
    fake.write_text("#!/bin/sh\necho 'RESULT {\"pass\": 7, \"fail\": 0}'\n")
    fake.chmod(0o755)
    srv = server.make_server(server.Studio(data[0], data[1], str(fake)), 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]

    def call(path, body=None, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        h = dict(headers or {})
        if body is not None:
            raw = json.dumps(body).encode()
            h.setdefault("Content-Type", "application/json")
        c.request("GET" if raw is None else "POST", path, raw, h)
        r = c.getresponse()
        payload = r.read()
        c.close()
        if r.getheader("Content-Type") == "application/json":
            payload = json.loads(payload)
        return r.status, payload

    call.port, call.data, call.app = port, data, srv.app
    yield call
    srv.shutdown()
    srv.server_close()
    th.join()


def png(b):
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), np.int16)


def render(web, **q):
    st, body = web("/api/render?" + urlencode(dict({"slug": SLUG}, **q)))
    assert st == 200, body
    return png(body)


def wait_job(web, job):
    for _ in range(300):
        st = web("/api/export/" + job)[1]
        if st["state"] != "running":
            return st
        time.sleep(0.1)
    raise AssertionError("export did not finish")


def test_lines_ref_fonts_face_static(web):
    st, lines = web("/api/lines")
    assert st == 200 and lines[0]["slug"] == SLUG and lines[0]["count"] == 1 and lines[0]["dims_mm"] == DIMS
    assert [f["key"] for f in lines[0]["fields"]] == ["diameter", "length", "ref", "lot", "barcode"]
    assert web("/api/ref?slug=%s&diameter=2,75&length=8" % SLUG)[1] == {"ref": "DM2708"}
    fonts = {f["name"]: f for f in web("/api/fonts")[1]}
    assert {a["tag"] for a in fonts["Arimo.ttf"]["axes"]} == {"wght"} and fonts["Barlow-Medium.ttf"]["axes"] == []
    st, body = web("/api/face?slug=%s&face=front" % SLUG)
    assert st == 200 and png(body).shape == (480, 440, 3)
    for path in ("/", "/app.js", "/style.css"):
        assert web(path)[0] == 200
    assert render(web, scale=2).shape == (256, 1760, 3)


def test_new_template_and_mtime_reload(web):
    folder = os.path.join(web.data[0], SLUG)
    path = os.path.join(folder, "template.json")
    web("/api/lines")
    with open(path, "w") as fh:
        json.dump(dict(TEMPLATE, variant="v2"), fh)
    os.utime(path, ns=(1, 1))
    assert web("/api/lines")[1][0]["variant"] == "v2"
    os.mkdir(os.path.join(web.data[0], "broken"))
    with open(os.path.join(web.data[0], "broken", "template.json"), "w") as fh:
        fh.write("{")
    assert "error" in [x for x in web("/api/lines")[1] if x["slug"] == "broken"][0]


@pytest.mark.parametrize("path", [
    "/api/render?slug=../x", "/api/render?slug=nope", "/api/render?slug=demo_line&scale=9",
    "/api/render?slug=demo_line&diameter=nan", "/api/render?slug=demo_line&length=1e9",
    "/api/face?slug=demo_line&face=../../x", "/api/face?slug=demo_line&face=top",
    "/api/render?" + urlencode({"slug": SLUG, "override": json.dumps({"diameter": {"font": "/etc/passwd"}})}),
    "/api/render?" + urlencode({"slug": SLUG, "override": json.dumps({"diameter": {"sample": "1"}})}),
    "/api/render?" + urlencode({"slug": SLUG, "override": json.dumps({"barcode": {"font": "Arimo.ttf"}})}),
    "/api/render?" + urlencode({"slug": SLUG, "override": "[1]"}),
])
def test_bad_get(web, path):
    st, body = web(path)
    assert st == 400 and body["error"]


def test_host_and_content_type(web):
    for host in ("evil.example", "127.0.0.1", "127.0.0.1:1"):
        assert web("/api/lines", headers={"Host": host})[0] == 403
        assert web("/api/export", body={}, headers={"Host": host})[0] == 403
    assert web("/api/lines", headers={"Host": "localhost:%d" % web.port})[0] == 200
    assert web("/api/export", raw=b"{}", headers={"Content-Type": "text/plain"})[0] == 415
    assert web("/api/export", raw=b"not json", headers={"Content-Type": "application/json"})[0] == 400


def test_size_change_stays_inside_field_boxes(web):
    a = render(web, diameter="2.5", length="15", ref="X", lot="Y", barcode="")
    b = render(web, diameter="3.0", length="28", ref="X", lot="Y")
    diff = np.any(a != b, axis=2)
    assert diff.any()
    inside = np.zeros(diff.shape, bool)
    for f in TEMPLATE["fields"]:
        x, y, w, h = f["box"]
        inside[y - 2:y + h + 3, x - 2:x + w + 3] = True
    assert not (diff & ~inside).any()


def test_override_preview_does_not_save(web):
    q = json.dumps({"diameter": {"box": [44, 30, 140, 60], "color": [200, 0, 0]}})
    assert np.any(render(web, override=q) != render(web))
    assert not os.path.exists(os.path.join(web.data[0], SLUG, "template.json.orig"))


def test_field_save_and_reset(web):
    path = os.path.join(web.data[0], SLUG, "template.json")
    before = open(path).read()
    for changes in ({"box": [41, 30, 140, 60]}, {"font": "Barlow-Bold.ttf", "color": [1, 2, 3]}):
        st, body = web("/api/field", {"slug": SLUG, "key": "diameter", "changes": changes})
        assert st == 200, body
    f = json.load(open(path))["fields"][0]
    assert f["box"] == [41, 30, 140, 60] and f["font"] == "Barlow-Bold.ttf" and f["axes"] == {}
    assert open(path + ".orig").read() == before          # the first original is kept
    for bad in ({"box": [0, 0, 1, 1]}, {"color": [300, 0, 0]}, {"font": "../x.ttf"}, {"key": "x"}, {}):
        assert web("/api/field", {"slug": SLUG, "key": "diameter", "changes": bad})[0] == 400
    assert web("/api/field", {"slug": SLUG, "key": "nope", "reset": True})[0] == 400
    assert web("/api/field", {"slug": SLUG, "key": "diameter", "reset": True})[0] == 200
    assert json.load(open(path))["fields"] == TEMPLATE["fields"]


def test_export_and_refuse_overwrite(web):
    rows = [{"slug": SLUG, "diameter": "2.5", "length": "15"}, {"slug": SLUG, "diameter": "2.5", "length": "15"},
            {"slug": SLUG, "diameter": "3.0", "length": "20", "ref": "OWN", "lot": "B2"}]
    st, body = web("/api/export", {"name": "trial_1", "rows": rows})
    assert st == 200, body
    job = wait_job(web, body["job"])
    assert job["state"] == "done" and job["pass"] == 7 and job["fail"] == 0, job
    out = os.path.join(web.data[1], "studio_exports", "trial_1")
    assert job["folder"] == out
    doc = yaml.safe_load(open(os.path.join(out, "catalog_boxes.yaml")))
    assert list(doc["boxes"]) == ["gen_demo_line_2p5x15", "gen_demo_line_2p5x15_2", "gen_demo_line_3p0x20"]
    e = doc["boxes"]["gen_demo_line_2p5x15"]
    assert e["sim_id"] == "GEN001" and e["ref"] == "DM2515" and e["size"] == "2.5 x 15 mm"
    assert e["request_text"] == "demo line 2.5 x 15" and e["spine_source"] == "typeset" and e["date"] is None
    assert not set(e) & {"source_photo", "source_polygon_px", "photo", "evidence", "twins_in_photo", "spine_file"}
    assert doc["boxes"]["gen_demo_line_3p0x20"]["ref"] == "OWN" and "physics_scene" in doc
    tex = os.path.join(out, "textures", "gen_demo_line_2p5x15")
    top = Image.open(os.path.join(tex, "top.png"))
    assert top.size == (880, 128)
    assert open(os.path.join(tex, "top.png"), "rb").read() == open(os.path.join(tex, "bottom.png"), "rb").read()
    base = os.path.join(web.data[1], "textures", BASE)
    for face in ex.SIDE_FACES:
        assert open(os.path.join(tex, face + ".png"), "rb").read() == open(
            os.path.join(base, face + ".png"), "rb").read()
    st, body = web("/api/export", {"name": "trial_1", "rows": rows})
    assert st == 409 and "already exists" in body["error"]


@pytest.mark.parametrize("name,rows", [
    ("../x", [{"slug": SLUG, "diameter": "3", "length": "15"}]), ("A", [{}]), ("x" * 41, [{}]), ("ok", []),
    ("ok", [{"slug": "../x", "diameter": "3", "length": "15"}]),
    ("ok", [{"slug": SLUG, "diameter": "../..", "length": "15"}]),
    ("ok", [{"slug": SLUG, "diameter": "", "length": "15"}]),
    ("ok", [{"slug": SLUG, "diameter": "3", "length": "15", "path": "/etc"}]),
])
def test_bad_export(web, name, rows):
    st, body = web("/api/export", {"name": name, "rows": rows})
    assert st == 400 and body["error"]
    assert not os.path.exists(os.path.join(web.data[1], "studio_exports", "ok"))


def test_cli(data, tmp_path):
    rows = tmp_path / "rows.csv"
    rows.write_text("slug,diameter,length,ref,lot\n%s,2.75,18,,\n" % SLUG)
    args = ["--templates", data[0], "--set", data[1], "--rows", str(rows), "--skip-usd", "--out"]
    assert ex.main(args + [str(tmp_path / "out")]) == 0
    doc = yaml.safe_load(open(tmp_path / "out" / "catalog_boxes.yaml"))
    assert doc["boxes"]["gen_demo_line_2p75x18"]["ref"] == "DM2718"
    assert ex.main(args + [str(tmp_path / "out")]) == 2


if __name__ == "__main__":
    print(make_data(sys.argv[1]))
