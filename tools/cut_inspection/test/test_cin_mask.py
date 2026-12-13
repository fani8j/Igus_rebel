"""cin_mask.py (accurate masks, mm <-> px, painted mask -> mm) and annotate/make_overlays.py on a small synthetic box."""
import hashlib
import json
import os

import cv2
import numpy as np
import pytest

import cin_mask as M
import make_overlays as MO

K = [[1000.0, 0.0, 480.0], [0.0, 1000.0, 270.0], [0.0, 0.0, 1.0]]
SIZE = [960, 540]


def face_view(ppm=3.0):
    """A diagonal line, 25 samples over 0..300 mm (sample 0 = the reference end), ~2.8 px per mm (ppm = the band conversion used)."""
    pts = [[30.0 + 34.0 * i, 100.0 + 8.0 * i] for i in range(25)]      # 34.9 px per 12.5 mm = 2.8 px/mm
    return {"view": "left_face", "line": "left_face", "kind": "face", "size_wh": SIZE, "span_mm": [0.0, 300.0], "line_px": pts,
            "px_per_mm": [ppm] * 25, "source": "predicted"}


def test_mm_px_roundtrip_is_exact_on_the_line():
    v = face_view()
    for mm in (0.0, 7.5, 100.0, 160.0, 299.0, 300.0):
        x, y = M.mm_to_px(v, mm)
        assert M.px_to_mm(v, x, y) == pytest.approx(mm, abs=1e-6)
    assert M.mm_to_px(v, 301.0) is None and M.mm_to_px(v, -1.0) is None
    v["line_px"][3] = None                                   # out of view: no mapping next to the missing sample
    assert M.mm_to_px(v, 3 * 12.5 - 1) is None and M.mm_to_px(v, 3 * 12.5 + 1) is None and M.mm_to_px(v, 5 * 12.5 + 1) is not None
    # arc length convention of the UI: sample i is at span[0] + (span[1] - span[0]) * i / (n - 1)
    assert M.mm_to_px(v, 12.5 * 10) == pytest.approx(tuple(v["line_px"][10]))


def test_rendered_mask_reads_back_as_the_same_intervals():
    v = face_view()
    for iv in ([[160.0, 182.0]], [[0.0, 45.0], [200.0, 300.0]], [[100.0, 103.0]]):
        m = M.render_mask(v, iv)
        got = M.mask_to_intervals(v, m, 300.0)
        assert len(got) == len(iv)
        for (a, b), (c, d) in zip(iv, got):
            assert abs(a - c) <= 1.5 and abs(b - d) <= 1.5, (iv, got)


def test_mask_to_intervals_has_the_ui_semantics():
    v = face_view()
    m = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    m |= M.render_mask(v, [[50.0, 80.0]])
    m |= M.render_mask(v, [[82.0, 100.0]])                   # gap 2 mm < 3 -> merged
    x, y = M.mm_to_px(v, 150.0)
    m[int(y), int(x)] = 255                                  # a single pixel (< 2 mm) -> dropped
    m |= M.render_mask(v, [[200.0, 230.0]])
    got = M.mask_to_intervals(v, m, 300.0)
    assert len(got) == 2 and abs(got[0][0] - 50) <= 1.5 and abs(got[0][1] - 100) <= 1.5 and abs(got[1][0] - 200) <= 1.5
    far = np.zeros_like(m)
    cv2.circle(far, (700, 500), 30, 255, -1)                 # more than 25 px from the line: nothing
    assert M.mask_to_intervals(v, far, 300.0) == []
    assert M.mask_to_intervals(v, m, 220.0)[-1][1] <= 220.0  # clamped to the line length


def test_band_width_is_in_mm_not_pixels():
    near, far = face_view(4.0), face_view(2.0)
    wn = int((M.render_mask(near, [[100.0, 200.0]])[:, 400] > 0).sum())
    wf = int((M.render_mask(far, [[100.0, 200.0]])[:, 400] > 0).sum())
    assert wn == pytest.approx(M.BAND_MM * 4.0, rel=0.15) and wf == pytest.approx(M.BAND_MM * 2.0, rel=0.15)
    wide = int((M.render_mask(near, [[100.0, 200.0]], band_mm=24.0)[:, 400] > 0).sum())
    assert wide == pytest.approx(2 * wn, rel=0.1)


def test_interval_iou_and_truth_direction():
    assert M.interval_iou([[0, 10]], [[5, 15]]) == pytest.approx(1 / 3, abs=1e-3)
    assert M.interval_iou([], []) is None and M.interval_iou([[0, 5]], []) == 0.0
    assert M.truth_intervals({"fully_cut": True, "uncut_mm": []}) == []
    assert M.truth_intervals({"fully_cut": False, "uncut_mm": [[1, 2]]}) == [[1.0, 2.0]]
    assert M.truth_intervals(None) is None


def test_face_visible_range_trims_the_line_where_the_carton_ends():
    v = face_view(2.8)                                       # line from x = 30 (mm 0) to x = 846 (mm 300), going down to the right
    dep = np.zeros((SIZE[1], SIZE[0]), np.uint16)
    dep[:, :500] = 250                                       # carton up to x = 500 (<-> mm ~ 168), background (no depth) beyond
    lo, hi = M.face_visible_range(v, dep)
    assert lo == 0.0 and 150.0 <= hi <= 185.0
    dep[:, :] = 250
    assert M.face_visible_range(v, dep) == [0.0, 300.0]
    dep[:, 600:] = 900                                       # far background with depth: also off the face
    assert M.face_visible_range(v, dep)[1] < 250.0
    assert M.face_visible_range(v, None) is None
    assert v["line_px"][0] == [30.0, 100.0]                  # the mm <-> px mapping is untouched


def seam_box(tmp_path, with_snapshot=True):
    """Scene looking straight down at a horizontal seam: seam_start left (px x = 380), seam_end right (px x = 580); tape stripe drawn at the seam."""
    adir = tmp_path / "box_syn" / "after"
    adir.mkdir(parents=True)
    img = np.full((SIZE[1], SIZE[0], 3), (90, 140, 190), np.uint8)
    cv2.rectangle(img, (360, 252), (600, 289), (200, 200, 200), -1)          # tape
    cv2.line(img, (360, 272), (600, 272), (20, 20, 20), 3)                   # slit, 2 px below the projected seam at y = 270
    cv2.imwrite(str(adir / "scene_color.png"), img)
    meta = {"camera_info": {"K": K, "D": [0.0] * 8, "size_wh": SIZE}, "T_world_camera": np.eye(4).tolist()}
    (adir / "scene_meta.json").write_text(json.dumps(meta))
    if with_snapshot:                                       # z = 5 m; 1 m world = 200 px -> 0.2 m seam = 40 px ... use 1000 mm so ppm = 0.2 px/mm
        snap = {"seam_start": {"x": -0.5, "y": 0.0, "z": 5.0}, "seam_end": {"x": 0.5, "y": 0.0, "z": 5.0},
                "back_left": {"x": -0.67, "y": 0.0, "z": 5.0}, "front_left": {"x": -0.37, "y": 0.0, "z": 5.0}}   # left crossing = 170 mm
        (adir / "snapshot.json").write_text(json.dumps(snap))
    return adir


def test_scene_line_is_projected_from_seam_start_and_snapped_onto_the_slit(tmp_path):
    adir = seam_box(tmp_path)
    v = M.resolve_view(str(adir), "scene")
    assert v["line"] == "top_seam" and v["span_mm"] == pytest.approx([0.0, 1000.0], abs=1e-6) and len(v["line_px"]) == 25
    # direction: sample 0 / mm 0 is seam_start (world x = -0.5 -> u = 480 - 100 = 380), the end is seam_end
    assert v["line_px"][0][0] < v["line_px"][-1][0] and v["line_px"][0][0] == pytest.approx(380.0, abs=3.0)
    assert v["source"] in ("projected", "refined")
    # the same scene without the slit contrast stays projected; with it the line is within 1 px of the slit (y = 272)
    ys = [p[1] for p in v["line_px"]]
    if v["source"] == "refined":
        assert np.mean(ys) == pytest.approx(272.0, abs=1.0)
    m = M.render_mask(v, [[0.0, 200.0]])                     # top_seam counts from seam_start: the mask is at the LEFT end
    xs = np.nonzero(m)[1]
    assert xs.max() < 480 and xs.min() >= 370
    m2 = M.render_mask(v, [[800.0, 1000.0]])
    assert np.nonzero(m2)[1].min() > 480
    # band: 12 mm at 5 m / 1000 px = 0.2 px per mm -> ~2.4 px
    assert v["px_per_mm"][0] == pytest.approx(0.2, rel=1e-3)


def test_scene_without_snapshot_gives_no_view(tmp_path):
    adir = seam_box(tmp_path, with_snapshot=False)
    assert M.resolve_view(str(adir), "scene") is None


def face_box(root, name, with_truth=True, painted=True):
    adir = root / name / "after"
    adir.mkdir(parents=True)
    img = np.full((SIZE[1], SIZE[0], 3), (80, 120, 170), np.uint8)
    cv2.imwrite(str(adir / "left_face_color.png"), img)
    pts = [[100.0 + 30.0 * i, 200.0 + 2.0 * i] for i in range(25)]
    meta = {"line": "left_face", "kind": "face", "arm": "left", "span_mm": [0.0, 300.0], "line_len_mm": 300.0,
            "camera_info": {"K": K, "D": [0.0] * 8, "size_wh": SIZE}, "predicted": {"line_px": pts, "depth_m": [0.25] * 25}}
    (adir / "left_face_meta.json").write_text(json.dumps(meta))
    s = seam_box(root, True)
    os.rename(s.parent, root / (name + "_tmp"))
    for f in ("scene_color.png", "scene_meta.json", "snapshot.json"):
        os.replace(root / (name + "_tmp") / "after" / f, adir / f)
    os.rmdir(root / (name + "_tmp") / "after")
    os.rmdir(root / (name + "_tmp"))
    if with_truth:
        (root / name / "truth.json").write_text(json.dumps({"schema": "cut_inspection_truth/v1", "box_id": name, "lines": {
            "left_face": {"fully_cut": False, "uncut_mm": [[160.0, 182.0]], "length_mm": 300.0, "uncut_fraction": 0.0733, "reference": "x", "note": ""},
            "top_seam": {"fully_cut": True, "uncut_mm": [], "length_mm": 1000.0, "uncut_fraction": 0.0, "reference": "x", "note": ""}}}))
    if painted:                                              # a crude brush blob on the right place
        blob = np.zeros((SIZE[1], SIZE[0]), np.uint8)
        x, y = M.mm_to_px(face_of(adir), 171.0)
        cv2.circle(blob, (int(x), int(y)), 20, 255, -1)
        cv2.imwrite(str(adir / "left_face_uncut_mask.png"), blob)
    return adir


def face_of(adir):
    return M.resolve_view(str(adir), "left_face")


def tree_hash(root):
    h = hashlib.sha256()
    for dp, dn, fn in sorted(os.walk(root)):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            h.update(p.encode())
            h.update(open(p, "rb").read())
    return h.hexdigest()


def test_face_view_uses_the_predicted_line_and_depth_band(tmp_path):
    adir = face_box(tmp_path, "box_a", painted=False)
    v = face_of(adir)
    assert v["source"] == "predicted" and v["px_per_mm"][0] == pytest.approx(4.0)       # 1000 / (0.25 m * 1000)
    assert not (adir / "left_face_edge.json").exists()                                   # default: no cache written


def test_make_overlays_on_a_synthetic_box(tmp_path):
    root, out = tmp_path / "ds", tmp_path / "derived" / "overlays"
    root.mkdir()
    face_box(root, "box_a")
    face_box(root, "box_b", with_truth=False, painted=False)                              # no truth at all
    before = tree_hash(root)
    assert MO.main(["--root", str(root), "--out", str(out)]) == 0
    assert tree_hash(root) == before                                                      # the dataset is untouched
    for b in ("box_a", "box_b"):
        for f in ("left_face.jpg", "left_face_mask.jpg", "top.jpg", "top_mask.jpg", "top_zoom.jpg", "top_mask_zoom.jpg", "overview.jpg", "index.json"):
            assert (out / b / f).is_file(), (b, f)
        assert not (out / b / "right_face.jpg").exists()                                  # no right camera in the synthetic box
    assert (out / "contact_sheet.jpg").is_file()
    assert cv2.imread(str(out / "box_a" / "top_mask_zoom.jpg")).shape[1] <= 1280
    a = json.loads((out / "box_a" / "index.json").read_text())
    lf = a["lines"]["left_face"]
    assert lf["status"] == "ok" and lf["source"] == "predicted" and a["band_mm"] == M.BAND_MM and lf["truth_uncut_mm"] == [[160.0, 182.0]]
    assert "uncut 160-182 mm" in lf["truth"] and lf["painted_vs_truth_interval_iou"] is not None and lf["painted_vs_truth_interval_iou"] > 0.2
    assert a["lines"]["top_seam"]["truth"].startswith("fully cut") and a["lines"]["top_seam"]["source"] in ("projected", "refined")
    b = json.loads((out / "box_b" / "index.json").read_text())
    assert b["lines"]["left_face"]["truth"] == "no truth" and b["lines"]["left_face"]["truth_uncut_mm"] is None
    # whole tape window red (rule: truth overlaps the crossing window): look at the pixels of the masked photo next to the line points
    raw, masked = cv2.imread(str(out / "box_a" / "left_face.jpg")), cv2.imread(str(out / "box_a" / "left_face_mask.jpg"))
    v = face_of(root / "box_a" / "after")
    x, y = M.mm_to_px(v, 171.0)
    xg, yg = M.mm_to_px(v, 130.0)                               # inside the tape window 110-230 (crossing 170); mm 50 is ignored (no label)
    pr, pg = masked[int(y), int(x)].astype(int), masked[int(yg), int(xg)].astype(int)
    assert pr[2] > pr[1] + 40 and pg[2] > pg[1] + 40                                       # BGR: red both
    rb = cv2.imread(str(out / "box_b" / "left_face_mask.jpg"))
    assert np.abs(rb[int(y) + 5:int(y) + 15, int(x):int(x) + 40].astype(int) - cv2.imread(str(out / "box_b" / "left_face.jpg"))[int(y) + 5:int(y) + 15, int(x):int(x) + 40].astype(int)).max() < 8   # nothing drawn without truth


def test_make_overlays_refuses_an_output_inside_the_dataset(tmp_path):
    root = tmp_path / "ds"
    root.mkdir()
    with pytest.raises(SystemExit):
        MO.main(["--root", str(root), "--out", str(root / "overlays")])


# ---------------------------------------------------------------------------------------------------------- tape window
def snap_faces(sx=-0.5, ex=0.5):
    """Left edge 0.30 m along +x from back_left; right edge 0.30 m along -y; the seam ends are given."""
    return {"seam_start": {"x": sx, "y": 0.0, "z": 5.0}, "seam_end": {"x": ex, "y": 0.0, "z": 5.0},
            "back_left": {"x": -0.67, "y": 0.0, "z": 5.0}, "front_left": {"x": -0.37, "y": 0.0, "z": 5.0},
            "back_right": {"x": 0.5, "y": 0.25, "z": 5.0}, "front_right": {"x": 0.5, "y": -0.05, "z": 5.0}}


def test_tape_window_left_and_right_crossing():
    s = snap_faces()
    assert M.tape_crossing_mm(s, "left_face") == pytest.approx(170.0)
    assert M.tape_window_mm(s, "left_face", 300.0) == [110.0, 230.0]
    assert M.tape_window_mm(s, {"line": "left_face"}, 300.0, half_mm=30.0) == [140.0, 200.0]     # half width is a parameter
    # right: S = seam_end (0.5, 0); B = (0.5, 0.25), F direction -y: dot = 0.25 m
    assert M.tape_crossing_mm(s, "right_face") == pytest.approx(250.0)
    assert M.tape_window_mm(s, "right_face", 300.0) == [190.0, 300.0]                          # clipped at the front end


def test_tape_window_clipped_at_both_ends():
    s = snap_faces(sx=-0.62)                                                                  # crossing 50 mm
    assert M.tape_window_mm(s, "left_face", 300.0) == [0.0, 110.0]
    assert M.tape_window_mm(s, "left_face", 80.0) == [0.0, 80.0]


def test_tape_window_missing_points_is_none():
    s = snap_faces()
    for k in ("back_left", "front_left", "seam_start"):
        t = {a: b for a, b in s.items() if a != k}
        assert M.tape_window_mm(t, "left_face", 300.0) is None
    t = dict(s, seam_start={"x": 0.0, "y": 0.0})                                              # a coordinate missing
    assert M.tape_window_mm(t, "left_face", 300.0) is None
    assert M.tape_window_mm(None, "left_face", 300.0) is None
    assert M.tape_window_mm({}, "left_face", 300.0) is None
    assert M.tape_window_mm(s, "top_seam", 300.0) is None                                     # the seam has no window
    assert M.tape_window_mm(dict(s, front_left=s["back_left"]), "left_face", 300.0) is None   # degenerate edge
    assert M.tape_window_mm(s, "left_face", None) is None


def test_split_labels_partial_full_and_outside():
    w = [110.0, 230.0]
    sp = M.split_labels([[161.0, 217.0]], w, 306.0)
    assert sp["uncut_mm"] == [[161.0, 217.0]] and sp["cut_mm"] == [[110.0, 161.0], [217.0, 230.0]]
    assert sp["ignore_mm"] == [[0.0, 110.0], [230.0, 306.0]] and sp["clipped_uncut_mm"] == []
    sp = M.split_labels([[0.0, 306.0]], w, 306.0)                                              # whole face uncut -> the window only
    assert sp["uncut_mm"] == [[110.0, 230.0]] and sp["cut_mm"] == []
    assert sp["clipped_uncut_mm"] == [[0.0, 110.0], [230.0, 306.0]]
    sp = M.split_labels([[100.0, 120.0], [225.0, 260.0]], w, 306.0)                            # straddling the window ends
    assert sp["uncut_mm"] == [[110.0, 120.0], [225.0, 230.0]] and sp["clipped_uncut_mm"] == [[100.0, 110.0], [230.0, 260.0]]
    sp = M.split_labels([], w, 306.0)                                                          # fully cut
    assert sp["uncut_mm"] == [] and sp["cut_mm"] == [[110.0, 230.0]]
    assert M.split_labels([[10.0, 50.0]], w, 306.0)["uncut_mm"] == []                          # uncut only outside -> nothing inside
    assert M.subtract_intervals([0.0, 10.0], [[2.0, 4.0], [3.0, 6.0]]) == [[0.0, 2.0], [6.0, 10.0]]


def test_resolve_view_carries_the_window_and_overlays_write_labels(tmp_path):
    root, out = tmp_path / "ds", tmp_path / "derived" / "overlays"
    root.mkdir()
    face_box(root, "box_a")
    v = face_of(root / "box_a" / "after")
    assert v["tape_window_mm"] == [110.0, 230.0]
    assert MO.main(["--root", str(root), "--out", str(out), "--box", "box_a"]) == 0
    lab = json.loads((out / "labels_tape.json").read_text())
    assert lab["schema"] == "cut_inspection_labels_tape/v1" and lab["tape_half_mm"] == 60.0
    lf = lab["boxes"]["box_a"]["left_face"]
    # new rule: truth 160-182 overlaps the crossing window 110-230 -> the whole tape window is uncut
    assert lf["tape_window_mm"] == [110.0, 230.0] and lf["uncut_mm"] == [[110.0, 230.0]] and lf["ignore_mm"] == [[0.0, 110.0], [230.0, 300.0]]
    assert lf["cut_mm"] == [] and lf["state"] == "uncut" and lf["truth_uncut_mm"] == [[160.0, 182.0]] and lf["tape_source"] == "crossing_pm60"
    ts = lab["boxes"]["box_a"]["top_seam"]
    assert ts["label_span_mm"] == [0.0, 1000.0] and ts["ignore_mm"] == [] and ts["cut_mm"] == [[0.0, 1000.0]]
    idx = json.loads((out / "box_a" / "index.json").read_text())
    assert idx["lines"]["left_face"]["labels_tape"] == lf
    # --tape-half-mm
    assert MO.main(["--root", str(root), "--out", str(out), "--box", "box_a", "--tape-half-mm", "10"]) == 0
    assert json.loads((out / "labels_tape.json").read_text())["boxes"]["box_a"]["left_face"]["tape_window_mm"] == [160.0, 180.0]


def test_face_without_snapshot_points_is_no_tape_window(tmp_path):
    root, out = tmp_path / "ds", tmp_path / "derived" / "overlays"
    root.mkdir()
    adir = face_box(root, "box_a")
    snap = json.loads((adir / "snapshot.json").read_text())
    del snap["back_left"]
    (adir / "snapshot.json").write_text(json.dumps(snap))
    assert MO.main(["--root", str(root), "--out", str(out)]) == 0
    lf = json.loads((out / "labels_tape.json").read_text())["boxes"]["box_a"]["left_face"]
    assert lf["status"] == "no_tape_window" and "uncut_mm" not in lf


# ---------------------------------------------------------------------------------------------------------- tape annotations
def test_annotation_overrides_the_window_and_keeps_the_crossing_window(tmp_path):
    adir = face_box(tmp_path, "box_a", painted=False)
    v = M.resolve_view(str(adir), "left_face", tape_annotation={"tape_mm": [140, 195]})
    assert v["tape_window_mm"] == [140.0, 195.0] and v["tape_source"] == "annotated" and v["crossing_window_mm"] == [110.0, 230.0]
    v = M.resolve_view(str(adir), "left_face")
    assert v["tape_window_mm"] == [110.0, 230.0] and v["tape_source"] == "crossing_pm60"
    v = M.resolve_view(str(adir), "left_face", tape_annotation={"tape_mm": [195, 140]})      # nonsense extent -> old behaviour
    assert v["tape_source"] == "crossing_pm60"


def test_face_tape_state_rule():
    cw, tw = [110.0, 230.0], [140.0, 195.0]
    s = M.face_tape_state([[160.0, 182.0]], cw, tw, 300.0)                  # truth inside the window -> whole tape uncut
    assert s["state"] == "uncut" and s["uncut_mm"] == [tw] and s["cut_mm"] == [] and s["ignore_mm"] == [[0.0, 140.0], [195.0, 300.0]]
    s = M.face_tape_state([[0.0, 300.0]], cw, tw, 300.0)                    # whole face uncut -> tape uncut
    assert s["state"] == "uncut" and s["uncut_mm"] == [tw]
    s = M.face_tape_state([[105.0, 112.0]], cw, tw, 300.0)                  # overlaps the OLD window only (not the tape) -> still uncut
    assert s["state"] == "uncut"
    s = M.face_tape_state([[10.0, 60.0]], cw, tw, 300.0)                    # truth outside the old window only -> cut
    assert s["state"] == "cut" and s["cut_mm"] == [tw] and s["uncut_mm"] == []
    s = M.face_tape_state([], cw, tw, 300.0)                                # fully cut
    assert s["state"] == "cut"
    assert M.face_tape_state([[230.0, 240.0]], cw, tw, 300.0)["state"] == "cut"           # touching only: no overlap
    assert M.face_tape_state(None, cw, tw, 300.0)["state"] is None


def test_make_overlays_uses_annotations_and_rule(tmp_path):
    root, derived = tmp_path / "ds", tmp_path / "derived"
    out = derived / "overlays"
    root.mkdir()
    face_box(root, "box_a")
    derived.mkdir()
    (derived / "tape_annotations.json").write_text(json.dumps({"schema": "cut_inspection_tape_annotations/v1",
                                                                 "boxes": {"box_a": {"left_face": {"tape_mm": [140, 195]}}}}))
    assert MO.main(["--root", str(root), "--out", str(out)]) == 0
    lf = json.loads((out / "labels_tape.json").read_text())["boxes"]["box_a"]["left_face"]
    assert lf["tape_window_mm"] == [140.0, 195.0] and lf["tape_source"] == "annotated" and lf["state"] == "uncut"
    assert lf["uncut_mm"] == [[140.0, 195.0]] and lf["cut_mm"] == [] and lf["truth_uncut_mm"] == [[160.0, 182.0]]
    assert lf["ignore_mm"] == [[0.0, 140.0], [195.0, 300.0]]
    # truth only outside the crossing window -> cut
    t = json.loads((root / "box_a" / "truth.json").read_text())
    t["lines"]["left_face"]["uncut_mm"] = [[10.0, 40.0]]
    (root / "box_a" / "truth.json").write_text(json.dumps(t))
    assert MO.main(["--root", str(root), "--out", str(out)]) == 0
    lf = json.loads((out / "labels_tape.json").read_text())["boxes"]["box_a"]["left_face"]
    assert lf["state"] == "cut" and lf["cut_mm"] == [[140.0, 195.0]] and lf["uncut_mm"] == [] and lf["truth_uncut_mm"] == [[10.0, 40.0]]


def test_manual_line_gives_mm_from_depth_and_falls_back(tmp_path):
    """Face plane at a constant depth z = 400 mm, fx = 1000: 1 px = 0.4 mm along the edge -> 2.5 px per mm."""
    adir = face_box(tmp_path, "box_a", painted=False)
    W, H = SIZE
    dep = np.full((H, W), 400, np.uint16)
    cv2.imwrite(str(adir / "left_face_depth.png"), dep)
    man = {"back_corner_px": [100.0, 200.0], "tape_px": [[300.0, 200.0], [500.0, 200.0]]}   # horizontal edge
    v = M.resolve_view(str(adir), "left_face", tape_annotation={"manual_line": man})
    assert v["source"] == "manual_line" and v["tape_source"] == "manual_line" and v["mm_source"] == "depth"
    assert v["line_px"][0] == pytest.approx([100.0, 200.0], abs=0.5)
    assert all(abs(p[1] - 200.0) < 0.5 for p in v["line_px"])                       # straight, along the edge
    a, b = v["tape_window_mm"]
    assert a == pytest.approx(200 * 0.4, rel=0.03) and b == pytest.approx(400 * 0.4, rel=0.03)
    x, y = M.mm_to_px(v, 100.0)
    assert x == pytest.approx(100 + 100 / 0.4, abs=4.0)                              # 100 mm = 250 px
    assert v["span_mm"][1] == pytest.approx((W - 1 - 100) * 0.4, rel=0.03)           # to the image border
    # no depth: scale by the resolved line's px/mm (4.0 here)
    cv2.imwrite(str(adir / "left_face_depth.png"), np.zeros((H, W), np.uint16))
    v = M.resolve_view(str(adir), "left_face", tape_annotation={"manual_line": man})
    assert v["mm_source"] == "resolved_px_per_mm" and v["tape_window_mm"][0] == pytest.approx(200 / 4.0, rel=0.02)


def test_face_tape_state_partial_from_photo():
    st = M.face_tape_state([[177.0, 199.0]], [93.0, 213.0], [127.0, 172.0], 306.0, uncut_in_tape=[[150.0, 172.0]])
    assert st["state"] == "partial" and st["uncut_mm"] == [[150.0, 172.0]] and st["cut_mm"] == [[127.0, 150.0]]
    whole = M.face_tape_state([[0.0, 306.0]], [93.0, 213.0], [127.0, 172.0], 306.0, uncut_in_tape="whole")
    assert whole["state"] == "uncut" and whole["uncut_mm"] == [[127.0, 172.0]] and whole["cut_mm"] == []
    cut = M.face_tape_state([], [93.0, 213.0], [127.0, 172.0], 306.0, uncut_in_tape=[[150.0, 172.0]])
    assert cut["state"] == "cut" and cut["uncut_mm"] == []          # the photo reading only applies to faces found uncut
