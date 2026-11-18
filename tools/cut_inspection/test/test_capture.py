import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

import capture as C
import cin_geometry as g
from conftest import LEFT_CALIB, SNAPSHOTS

K, SIZE = g.DEFAULT_K, g.DEFAULT_SIZE


@pytest.fixture
def box():
    return g.load_snapshot(SNAPSHOTS[0])


def views(box):
    out = []
    for arm in ("left", "right"):
        out += g.plan_views(box, arm, K, None, SIZE)
    return out


def test_parser_defaults_and_safety_defaults():
    a = C.build_parser().parse_args(["--stage", "before", "--box-id", "b"])
    assert not a.execute and not a.real and a.scale == 0.10 and a.distance == 0.28
    assert a.out == "/media/farhan/My Passport/igus_nvidia/cut_inspection"
    assert a.snapshot == "/home/farhan/Igus_rebel/outputs/seam_3d_base_link.json"
    assert a.left_calib.endswith("scan_results/left_approach_20261111/real_handeye/run_trim/result.yaml") and os.path.exists(a.left_calib)
    assert a.right_calib == "" and a.arms == "left,right"
    assert a.camera_domain is None and a.camera_localhost_only == -1
    b = C.build_parser().parse_args(["--stage", "before", "--box-id", "b", "--camera-domain", "11", "--camera-localhost-only", "0"])
    assert b.camera_domain == 11 and b.camera_localhost_only == 0
    with pytest.raises(SystemExit):
        C.build_parser().parse_args(["--stage", "before", "--box-id", "b", "--plan-only", "--execute"])
    with pytest.raises(SystemExit):
        C.build_parser().parse_args(["--stage", "during", "--box-id", "b"])


def test_default_snapshot_is_the_executor_snapshot():
    here = os.path.dirname(os.path.abspath(__file__))
    y = open(os.path.join(here, "..", "..", "..", "src/igus_rebel_moveit_config/config/box_h_cut_executor.yaml")).read()
    assert f"external_snapshot_file: {C.DEFAULT_SNAPSHOT}" in y


def test_select_views(box):
    vs = views(box)
    sel, unk = C.select_views(vs, "all")
    assert len(sel) == len(vs) and not unk
    sel, unk = C.select_views(vs, "right_face,left_face")
    assert [v.name for v in sel] == ["left_face", "right_face"]          # keeps the arm order
    sel, unk = C.select_views(vs, "left_face,nope")
    assert unk == ["nope"] and [v.name for v in sel] == ["left_face"]


def test_lines_info(box):
    li = C.lines_info(box)
    assert set(li) == {"top_seam", "left_face", "right_face"}
    assert 430 < li["top_seam"]["length_mm"] < 460
    assert 295 < li["left_face"]["length_mm"] < 320
    a, b = li["left_face"]["cut_path_span_mm"]
    assert 0 < a < b < li["left_face"]["length_mm"] and 140 < b - a < 170        # the side-cut path = the middle half of the edge


def test_camera_from_info():
    info = SimpleNamespace(k=[600, 0, 320, 0, 600, 200, 0, 0, 1], d=[0.1, 0, 0, 0, 0, 0, 0, 0], width=640, height=400)
    Kx, D, size = C.camera_from_info(info)
    assert Kx[0, 0] == 600 and D.shape == (8,) and size == (640, 400)        # all coefficients kept (never truncated to 5)
    info.d = []
    assert np.all(C.camera_from_info(info)[1] == 0)


def test_update_session_and_nominal_flag(tmp_path, box):
    sd = str(tmp_path / "box7")
    os.makedirs(sd)
    mounts = {"left": g.load_mount(LEFT_CALIB, False), "right": g.load_mount(LEFT_CALIB, True, "nominal")}
    doc = C.update_session(sd, "before", {"snapshot_id": "x"}, {"run_id": "run42", "recording_dir": ""}, {"views": ["left_face"]}, box, mounts)
    doc = C.update_session(sd, "after", {"snapshot_id": "y"}, {"run_id": "", "recording_dir": "/rec"}, {"views": ["left_face"]}, box, mounts)
    on_disk = json.load(open(os.path.join(sd, "session.json")))
    assert on_disk["right_mount_nominal"] is True and on_disk["mounts"]["right"]["nominal"] and not on_disk["mounts"]["left"]["nominal"]
    assert on_disk["run_id"] == "run42" and on_disk["recording_dir"] == "/rec"
    assert set(on_disk["stages"]) == {"before", "after"} and set(on_disk["snapshots"]) == {"before", "after"}
    assert on_disk["lines"]["top_seam"]["length_mm"] > 400


def test_preview_written(tmp_path, box):
    v = g.face_view(box, "left")
    c = g.generate_candidates(v, K, None, SIZE, 0.28)[0]
    p = str(tmp_path / "p.png")
    C.write_preview(p, v, c.T_world_cam, K, None, SIZE)
    import cv2
    im = cv2.imread(p)
    assert im.shape == (800, 1280, 3) and im[:, :, 1].max() == 255 or im.max() > 100


def test_stage_dir_layout():
    assert C.stage_dir("/r", "b1", "after") == "/r/b1/after"


def test_corners_dict_matches_pairing(box):
    import cin_checks as chk
    g_, note = chk.pair_goals({"schema": "cut_inspection_goals/v1", "corners": C.corners_dict(box), "views": {}}, C.corners_dict(box))
    assert g_ is not None
