import json
import os

import cv2
import numpy as np
import pytest

import check_labels as CL
import export_yolo_seg as EX
import make_tasks as MT
import truth as T

W, H = 1280, 800
L = 300.0


def make_dataset(root, truth_uncut=((0.0, 100.0),)):
    for stage in ("before", "after"):
        d = os.path.join(root, "box1", stage)
        os.makedirs(d)
        cv2.imwrite(os.path.join(d, "left_face_color.png"), np.zeros((H, W, 3), np.uint8))
        cv2.imwrite(os.path.join(d, "scene_color.png"), np.zeros((50, 80, 3), np.uint8))
        px = [[100 + 1000 * i / 24, 400.0] for i in range(25)]
        json.dump({"line": "left_face", "span_mm": [0.0, L], "line_len_mm": L, "arm": "left", "mount_nominal": False,
                   "camera_info": {"size_wh": [W, H]}, "predicted": {"line_px": px}}, open(os.path.join(d, "left_face_meta.json"), "w"))
    rec = T.make_line_record(False, [list(x) for x in truth_uncut], L, "tape lifted", "left_face") if truth_uncut else \
        T.make_line_record(True, [], L, "", "left_face")
    json.dump({"schema": T.SCHEMA, "lines": {"left_face": rec}}, open(os.path.join(root, "box1", "truth.json"), "w"))


def poly(label, x0, x1, y0=300, y1=500):
    pts = [[x0 / W * 100, y0 / H * 100], [x1 / W * 100, y0 / H * 100], [x1 / W * 100, y1 / H * 100], [x0 / W * 100, y1 / H * 100]]
    return {"type": "polygonlabels", "value": {"points": pts, "polygonlabels": [label]}, "original_width": W, "original_height": H}


def export_for(tasks, results_after):
    out = []
    for t in tasks:
        t = dict(t)
        if t["data"]["view"] == "left_face":
            t["annotations"] = [{"result": results_after if t["data"]["stage"] == "after" else [poly("uncut", 90, 1120)], "was_cancelled": False}]
        else:
            t["annotations"] = [{"result": [], "was_cancelled": False}]
        out.append(t)
    return out


def test_make_tasks(tmp_path):
    root = str(tmp_path / "ds")
    make_dataset(root)
    tasks = MT.build_tasks(root)
    assert len(tasks) == 4
    t = next(x for x in tasks if x["data"]["stage"] == "after" and x["data"]["view"] == "left_face")
    assert t["data"]["image"] == "/data/local-files/?d=box1/after/left_face_color.png"
    assert "NOT fully cut" in t["data"]["truth_summary"] and "0-100" in t["data"]["truth_summary"] and "covers 0-300" in t["data"]["truth_summary"]
    b = next(x for x in tasks if x["data"]["stage"] == "before" and x["data"]["view"] == "left_face")
    assert "BEFORE the cut" in b["data"]["truth_summary"]
    assert len(MT.build_tasks(root, stages=("after",), with_scene=False)) == 1
    assert len(MT.build_tasks(root, box_ids=["other"])) == 0
    assert MT.main(["--root", root, "--out", str(tmp_path / "t.json")]) == 0


def test_label_config_valid_xml():
    import xml.etree.ElementTree as ET
    here = os.path.dirname(os.path.abspath(__file__))
    r = ET.parse(os.path.join(here, "..", "annotate", "label_config.xml")).getroot()
    labels = [e.get("value") for e in r.iter("Label")]
    assert labels == ["cut", "uncut"]
    assert r.find("PolygonLabels") is not None


def test_yolo_export(tmp_path):
    root = str(tmp_path / "ds")
    make_dataset(root)
    tasks = export_for(MT.build_tasks(root), [poly("uncut", 90, 400), poly("cut", 400, 1120)])
    out = str(tmp_path / "yolo")
    r = EX.export(tasks, root, out, val_fraction=0.0)
    assert r["images"] == 4 and r["polygons_cut"] == 1 and r["polygons_uncut"] == 2
    lab = open(os.path.join(out, "labels", "box1__after__left_face.txt")).read().strip().splitlines()
    assert len(lab) == 2
    cls = sorted(int(x.split()[0]) for x in lab)
    assert cls == [0, 1]
    vals = [float(v) for v in lab[0].split()[1:]]
    assert len(vals) == 8 and all(0 <= v <= 1 for v in vals)
    # uncut polygon spans x 90..400 of 1280
    unc = next(x for x in lab if x.startswith("1 ")).split()[1:]
    xs = [float(v) for v in unc[0::2]]
    assert min(xs) == pytest.approx(90 / W, abs=1e-4) and max(xs) == pytest.approx(400 / W, abs=1e-4)
    # annotated image without polygons -> empty label file
    assert open(os.path.join(out, "labels", "box1__after__scene.txt")).read() == ""
    y = open(os.path.join(out, "data.yaml")).read()
    assert "0: cut" in y and "1: uncut" in y
    assert os.path.islink(os.path.join(out, "images", "box1__after__left_face.png"))
    assert len(open(os.path.join(out, "images.txt")).read().split()) == 4
    assert open(os.path.join(out, "val.txt")).read().split() == open(os.path.join(out, "train.txt")).read().split()   # no val -> same


def test_yolo_export_skips_cancelled_and_bad_labels(tmp_path):
    root = str(tmp_path / "ds")
    make_dataset(root)
    tasks = MT.build_tasks(root)
    tasks[0]["annotations"] = [{"result": [poly("uncut", 0, 10)], "was_cancelled": True}]
    tasks[1]["annotations"] = [{"result": [poly("weird", 0, 10), {"type": "rectanglelabels", "value": {}}], "was_cancelled": False}]
    r = EX.export(tasks, root, str(tmp_path / "y"))
    assert r["images"] == 1 and r["skipped_tasks"] == len(tasks) - 1 and len(r["warnings"]) == 2


def test_split_by_box_deterministic():
    assert EX.split_of("box1", 0.2) == EX.split_of("box1", 0.2)
    assert EX.split_of("a", 0.0) == "train" and EX.split_of("a", 1.0) == "val"


def test_check_labels_ok_and_mismatch(tmp_path):
    root = str(tmp_path / "ds")
    make_dataset(root)
    tasks = export_for(MT.build_tasks(root), [poly("uncut", 90, 400), poly("cut", 400, 1120)])
    rows = CL.evaluate(tasks, root)
    assert len(rows) == 1 and rows[0]["status"] == "OK", rows
    assert rows[0]["truth_uncut_fraction"] == pytest.approx(100 / 300, abs=1e-3)
    # annotator marks everything uncut while the truth says 1/3 uncut -> mismatch
    bad = export_for(MT.build_tasks(root), [poly("uncut", 90, 1120)])
    r2 = CL.evaluate(bad, root)
    assert r2[0]["status"] == "MISMATCH"
    # before stage is checked against 'all uncut' only on request
    r3 = CL.evaluate(bad, root, include_before=True)
    assert {r["stage"] for r in r3} == {"before", "after"} and next(r for r in r3 if r["stage"] == "before")["status"] == "OK"


def test_check_labels_no_truth_and_no_labels(tmp_path):
    root = str(tmp_path / "ds")
    make_dataset(root)
    os.remove(os.path.join(root, "box1", "truth.json"))
    tasks = export_for(MT.build_tasks(root), [poly("uncut", 90, 400)])
    assert CL.evaluate(tasks, root)[0]["status"] == "NO TRUTH"
    empty = export_for(MT.build_tasks(root), [])
    assert CL.evaluate(empty, root)[0]["status"] == "NO LABELS"


def test_check_labels_fully_cut_truth(tmp_path):
    root = str(tmp_path / "ds")
    make_dataset(root, truth_uncut=None)
    tasks = export_for(MT.build_tasks(root), [poly("cut", 90, 1120)])
    assert CL.evaluate(tasks, root)[0]["status"] == "OK"
