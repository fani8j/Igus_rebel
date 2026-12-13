"""Outcome-neutral plumbing: the scene-file cache, the cropped-cloud cache seed and the image hand-off
must give exactly what the plain file loads give."""
import os
import time

import numpy as np
import pytest

from box_seam_detection.core import scene as sc_mod
from box_seam_detection.core import work_area as wa
from box_seam_detection.core.autolabel import pcd as P


# ---- scene cache ------------------------------------------------------------

def _scene_text(note):
    return f"scene: cache_test\ndescription: {note}\n"


def test_scene_cache_returns_equal_independent_copies(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text(_scene_text("a"))
    a, b = sc_mod.load_scene(f), sc_mod.load_scene(f)
    assert a == b and a is not b
    assert a.live is not b.live and a.overrides is not b.overrides
    a.live["seam_direction_prior_deg"] = 123.0           # a consumer mutating its copy ...
    assert sc_mod.load_scene(f).live["seam_direction_prior_deg"] != 123.0   # ... never leaks


def test_scene_cache_matches_uncached_load(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text(_scene_text("a"))
    sc_mod.load_scene(f)                                  # primes
    cached = sc_mod.load_scene(f)
    sc_mod._SCENE_CACHE.clear()
    assert cached == sc_mod.load_scene(f)


def test_scene_cache_reloads_edited_file(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text(_scene_text("a"))
    st = f.stat()
    first = sc_mod.load_scene(f)
    f.write_text(_scene_text("b"))                        # same size, then mtime restored
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    second = sc_mod.load_scene(f)
    assert first.description == "a" and second.description == "b"
    assert first.sha256 != second.sha256
    f.write_text(_scene_text("longer text"))              # different size
    assert sc_mod.load_scene(f).description == "longer text"


def test_scene_cache_does_not_hide_errors(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text(_scene_text("a"))
    sc_mod.load_scene(f)
    f.write_text("not: [valid")
    with pytest.raises(sc_mod.SceneError):
        sc_mod.load_scene(f)
    with pytest.raises(sc_mod.SceneError):
        sc_mod.load_scene(f)


# ---- cropped cloud cache seed ------------------------------------------------

def _cloud(n=4000, seed=3):
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, 3)) * [0.3, 0.3, 0.1] + [0.0, 0.0, 0.8]).astype(np.float32)


def test_primed_cache_equals_parse_of_written_file(tmp_path):
    P.clear_pcd_cache()
    xyz = _cloud()
    keep = xyz[:, 0] > -0.1
    out = tmp_path / "w.pcd"
    wa.write_pcd_xyz(out, xyz[keep])
    parsed, parsed_info = P.read_pcd_xyz_uncached(out)
    assert P.prime_pcd_cache(out, xyz[keep])
    got, info = P.read_pcd_xyz(out)                       # served from the seeded entry
    assert not P._PCD_CACHE or len(P._PCD_CACHE) == 1
    assert got.dtype == parsed.dtype == np.float32 and got.shape == parsed.shape
    assert np.array_equal(got, parsed) and got.tobytes() == parsed.tobytes()
    assert info == parsed_info
    got[0, 0] = 99.0                                      # a caller's edit stays private
    again, _ = P.read_pcd_xyz(out)
    assert np.array_equal(again, parsed)


def test_prime_skips_what_a_parse_would_change(tmp_path):
    P.clear_pcd_cache()
    out = tmp_path / "w.pcd"
    xyz = _cloud(50)
    xyz[3, 1] = np.nan                                    # parse drops this row: do not seed
    wa.write_pcd_xyz(out, xyz)
    assert not P.prime_pcd_cache(out, xyz)
    assert not P.prime_pcd_cache(out, np.zeros((0, 3), np.float32))
    assert len(P._PCD_CACHE) == 0
    got, info = P.read_pcd_xyz(out)
    assert info["points_dropped_nonfinite"] == 1 and got.shape == (49, 3)


def test_primed_entry_dies_with_the_file(tmp_path):
    P.clear_pcd_cache()
    out = tmp_path / "w.pcd"
    xyz = _cloud(100)
    wa.write_pcd_xyz(out, xyz)
    assert P.prime_pcd_cache(out, xyz)
    time.sleep(0.01)
    xyz2 = _cloud(100, seed=9)
    wa.write_pcd_xyz(out, xyz2)                           # rewritten: identity changes
    got, _ = P.read_pcd_xyz(out)
    assert np.array_equal(got, xyz2)


def test_prime_respects_cache_disable(tmp_path, monkeypatch):
    P.clear_pcd_cache()
    monkeypatch.setenv("AUTOLABEL_DISABLE_CACHE", "1")
    out = tmp_path / "w.pcd"
    xyz = _cloud(100)
    wa.write_pcd_xyz(out, xyz)
    assert not P.prime_pcd_cache(out, xyz)
    assert len(P._PCD_CACHE) == 0


def test_crop_capture_seeds_cache_with_what_the_file_parses_to(tmp_path):
    P.clear_pcd_cache()
    xyz = _cloud(6000)
    c2b = np.eye(4)
    poly = [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]]
    area = wa.validate_work_area({"frame": "base_link", "polygon_xy_m": poly, "top_z_range_m": [0.0, 2.0]})
    pcd, _man, stats = wa.crop_capture(xyz, c2b, area, {"capture_id": "x"}, tmp_path, "x")
    assert 0 < stats["points_kept"] < len(xyz)
    assert len(P._PCD_CACHE) == 1                         # seeded by the crop
    seeded, seeded_info = P.read_pcd_xyz(pcd)
    parsed, parsed_info = P.read_pcd_xyz_uncached(pcd)
    assert seeded.tobytes() == parsed.tobytes() and seeded.dtype == parsed.dtype
    assert seeded_info == parsed_info


# ---- primed cloud in the SAM3 depth fusion (memory read == file read) ---------

def _fusion_inputs():
    from box_seam_detection.core.pbd.camera_model import CameraModel
    return CameraModel("camera_color_optical_frame", 1920, 1080,
                       [1000.0, 0, 960.0, 0, 1000.0, 540.0, 0, 0, 1.0])


def _projected_fields(pc):
    return (pc.status, pc.input_point_count, pc.projected_point_count,
            None if pc.bu is None else (pc.bu.tobytes(), pc.bv.tobytes(),
                                        pc.bxyz.tobytes(), pc.lin.tobytes()))


def test_fusion_reads_primed_cloud_bit_identical_to_file(tmp_path, monkeypatch):
    from box_seam_detection.core.pbd import sam3_depth_fusion as F
    P.clear_pcd_cache()
    xyz = _cloud(5000)
    out = tmp_path / "w.pcd"
    wa.write_pcd_xyz(out, xyz)
    from box_seam_detection.core.pbd.depth_geometry import read_pcd_xyz as file_read
    file_xyz, _ = file_read(out)
    assert P.prime_pcd_cache(out, xyz)
    mem = F._primed_xyz(out)
    assert mem is not None
    assert mem.dtype == file_xyz.dtype == np.float32 and mem.shape == file_xyz.shape
    assert mem.tobytes() == file_xyz.tobytes()
    cam = _fusion_inputs()
    from_mem = F._compute_projected_cloud(out, cam, 1920, 1080, 0.05)
    P.clear_pcd_cache()                                   # nothing primed: parses the file
    assert F._primed_xyz(out) is None
    from_file = F._compute_projected_cloud(out, cam, 1920, 1080, 0.05)
    assert from_mem.status == "ok" and from_mem.projected_point_count > 0
    assert _projected_fields(from_mem) == _projected_fields(from_file)
    P.prime_pcd_cache(out, xyz)
    monkeypatch.setenv("SAM3_FUSION_PCD_FROM_MEMORY", "0")
    assert F._primed_xyz(out) is None                     # switch off -> file read


def test_fusion_falls_back_to_file_when_file_changed_or_not_primed(tmp_path):
    from box_seam_detection.core.pbd import sam3_depth_fusion as F
    P.clear_pcd_cache()
    out = tmp_path / "w.pcd"
    xyz = _cloud(100)
    wa.write_pcd_xyz(out, xyz)
    assert F._primed_xyz(out) is None                     # never primed
    assert P.prime_pcd_cache(out, xyz)
    assert F._primed_xyz(out) is not None
    time.sleep(0.01)
    xyz2 = _cloud(100, seed=9)
    wa.write_pcd_xyz(out, xyz2)                           # rewritten: identity changes
    assert F._primed_xyz(out) is None
    assert F._primed_xyz(tmp_path / "missing.pcd") is None
    # a cache entry made by a plain parse is not a primed one: not served to the fusion
    P.read_pcd_xyz(out)
    assert F._primed_xyz(out) is None


def test_primed_marker_is_dropped_when_entry_is_evicted(tmp_path):
    P.clear_pcd_cache()
    outs = []
    for i in range(P._CACHE_MAX + 1):
        o = tmp_path / f"w{i}.pcd"
        x = _cloud(60, seed=i)
        wa.write_pcd_xyz(o, x)
        assert P.prime_pcd_cache(o, x)
        outs.append(o)
    assert P.take_primed_xyz(outs[0]) is None             # evicted
    assert P.take_primed_xyz(outs[-1]) is not None
    assert len(P._PRIMED_KEYS) <= P._CACHE_MAX


def test_overlay_pair_writes_both_and_keeps_failure_behaviour(tmp_path):
    import cv2
    from box_seam_detection.live import detector as D
    bgr = (np.arange(60 * 80 * 3) % 251).astype(np.uint8).reshape(60, 80, 3)
    calls = []

    def writer(path, b, record, debug):
        calls.append("record")
        cv2.imwrite(str(path), b)

    doc = {n: [10.0 + i, 12.0 + i] for i, n in enumerate(D.RING)}
    doc.update(left_mid=[20.0, 20.0], right_mid=[40.0, 20.0], seam_status="ok")
    rec, con = tmp_path / "r.png", tmp_path / "c.png"
    D._write_overlay_pair(writer, rec, con, bgr, {}, {}, doc)
    assert rec.is_file() and con.is_file() and calls == ["record"]
    serial = tmp_path / "s.png"
    D.draw_contract_overlay(bgr, serial, doc)
    assert np.array_equal(cv2.imread(str(con)), cv2.imread(str(serial)))

    def boom(path, b, record, debug):
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        D._write_overlay_pair(boom, rec, con, bgr, {}, {}, doc)
    bad = dict(doc)
    del bad["left_mid"]
    with pytest.raises(KeyError):
        D._write_overlay_pair(writer, rec, con, bgr, {}, {}, bad)
