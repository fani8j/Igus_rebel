import json

import numpy as np
import pytest

import cin_geometry as g
from conftest import LEFT_CALIB, SNAPSHOTS

K, D, SIZE = g.DEFAULT_K, None, g.DEFAULT_SIZE


@pytest.fixture(params=SNAPSHOTS)
def box(request):
    return g.load_snapshot(request.param)


def test_face_identification(box):
    left, right = g.face_geometry(box, "left"), g.face_geometry(box, "right")
    # the dual world: the left arm cuts the +y end, the right arm the -y end (crossing seam_start / seam_end)
    assert left.outward[1] > 0.95 and right.outward[1] < -0.95
    assert np.linalg.norm(left.crossing - box.pts["seam_start"]) < 0.02
    assert np.linalg.norm(right.crossing - box.pts["seam_end"]) < 0.02
    assert 0.28 < left.length < 0.33 and 0.28 < right.length < 0.33
    assert abs(left.outward @ left.along) < 1e-9
    # edge runs back -> front: along is -x in the cell
    assert left.along[0] < -0.9 and right.along[0] < -0.9


def test_swapped_corners_flip_outward(box):
    d = json.loads(json.dumps(box.raw))
    d["seam_start"], d["seam_end"] = d["seam_end"], d["seam_start"]
    sw = g.parse_snapshot(d)
    # the crossing is what decides the outward side, so the 'left' face of a seam-swapped snapshot is still found at its own corners
    assert g.face_geometry(sw, "left").outward[1] > 0.95


def test_bad_snapshot_rejected(box):
    d = json.loads(json.dumps(box.raw))
    d["schema"] = "other"
    with pytest.raises(g.GeometryError):
        g.parse_snapshot(d)
    d = json.loads(json.dumps(box.raw))
    d["surface_normal"] = {"x": 0, "y": 0, "z": -1}
    with pytest.raises(g.GeometryError):
        g.parse_snapshot(d)
    d = json.loads(json.dumps(box.raw))
    del d["back_left"]
    with pytest.raises(g.GeometryError):
        g.parse_snapshot(d)


def test_box_primitive_like_executor(box):
    p = g.box_primitive(box, padding_m=0.0)
    w = (np.linalg.norm(box.pts["back_right"] - box.pts["back_left"]) + np.linalg.norm(box.pts["front_right"] - box.pts["front_left"])) / 2
    dd = (np.linalg.norm(box.pts["front_left"] - box.pts["back_left"]) + np.linalg.norm(box.pts["front_right"] - box.pts["back_right"])) / 2
    assert p["size"][0] == pytest.approx(w) and p["size"][1] == pytest.approx(dd)
    assert p["height_source"] == "snapshot" and p["size"][2] == pytest.approx(box.support_depth)
    top = np.array(p["center"]) + box.normal * p["size"][2] / 2
    assert np.linalg.norm(top - box.centre) < 1e-9
    assert g.box_primitive(box, padding_m=0.01)["size"][0] == pytest.approx(w + 0.02)


@pytest.mark.parametrize("arm", ["left", "right"])
def test_face_view_candidates_line_in_image(box, arm):
    v = g.face_view(box, arm)
    cands = g.generate_candidates(v, K, D, SIZE, 0.28)
    assert cands
    for c in cands:
        pix, z = g.project(c.T_world_cam, v.roi, K, D)
        assert np.all(z > 0.1)
        assert np.all(pix[:, 0] >= 0.1 * 1280 - 1) and np.all(pix[:, 0] <= 0.9 * 1280 + 1)
        assert np.all(pix[:, 1] >= 0.1 * 800 - 1) and np.all(pix[:, 1] <= 0.9 * 800 + 1)
        # the camera is on the outward side of the face plane and looks at it
        f = g.face_geometry(box, arm)
        assert (c.T_world_cam[:3, 3] - f.mid) @ f.outward > 0.15
        assert c.T_world_cam[:3, 2] @ f.outward < -0.5
        # proper rotation
        assert np.linalg.det(c.T_world_cam[:3, :3]) == pytest.approx(1.0)
    best = cands[0]
    assert best.zone == "knife_free" and best.knife_overlap == 0.0
    pix, _ = g.project(best.T_world_cam, v.roi, K, D)
    assert pix[:, 0].max() <= 0.70 * 1280 + 1


@pytest.mark.parametrize("arm", ["left", "right"])
def test_seam_views_cover_whole_seam(box, arm):
    vs = g.plan_views(box, arm, K, D, SIZE, 0.28)
    seam = [v for v in vs if v.kind == "seam"]
    assert 1 <= len(seam) <= 2
    assert seam[0].span_mm[0] == pytest.approx(0.0, abs=1e-6)
    assert seam[-1].span_mm[1] == pytest.approx(seam[0].line_len_mm)
    for a, b in zip(seam[:-1], seam[1:]):
        assert b.span_mm[0] < a.span_mm[1]          # overlap
    for v in seam:
        cands = g.generate_candidates(v, K, D, SIZE, 0.28)
        assert cands, v.name
        pix, _ = g.project(cands[0].T_world_cam, v.line_pts, K, D)
        assert np.all(np.isfinite(pix))


def test_two_shots_when_one_does_not_fit(box):
    # a narrow field of view cannot see the whole 0.44 m seam within 0.38 m
    Kn = np.array([[1100.0, 0, 640], [0, 1100.0, 400], [0, 0, 1]])
    vs = g.plan_views(box, "left", Kn, D, SIZE, 0.28)
    assert len([v for v in vs if v.kind == "seam"]) == 2
    for v in vs:
        if v.kind == "seam":
            assert g.generate_candidates(v, Kn, D, SIZE, 0.28), v.name


def test_view_names():
    assert g.view_names_for(["left"]) == ["left_face", "left_top_seam_1", "left_top_seam_2"]


def test_knife_overlap_detects_line_behind_knife(box):
    v = g.face_view(box, "left")
    c = g.generate_candidates(v, K, D, SIZE, 0.28)[0]
    assert g.knife_overlap_fraction(c.T_world_cam, v.line_pts, K, D) == 0.0
    T = c.T_world_cam.copy()
    T[:3, 3] -= T[:3, 0] * 0.25            # slide the camera left so the line moves right, behind the knife
    assert g.knife_overlap_fraction(T, v.line_pts, K, D) > 0.0


def test_mount_loading_and_nominal_flag():
    m = g.load_mount(LEFT_CALIB, False)
    assert m.status in ("WARN", "PASS", "OK") or isinstance(m.status, str)
    assert not m.nominal and m.T_link6_optical.shape == (4, 4)
    assert np.linalg.det(m.T_link6_optical[:3, :3]) == pytest.approx(1.0)
    r = g.load_mount(LEFT_CALIB, True, "seed")
    assert r.nominal and r.status == "seed_from_left_UNCALIBRATED"
    assert np.allclose(r.T_link6_optical, m.T_link6_optical)
    with pytest.raises(g.GeometryError):
        g.load_mount("/nonexistent.yaml")


def test_same_box_pairing(box):
    d = json.loads(json.dumps(box.raw))
    d["front_left"]["x"] += 0.003
    assert g.same_box(box, g.parse_snapshot(d))[0]
    d["front_left"]["x"] += 0.004
    same, mm = g.same_box(box, g.parse_snapshot(d))
    assert not same and mm == pytest.approx(7.0, abs=0.2)
