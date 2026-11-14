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
