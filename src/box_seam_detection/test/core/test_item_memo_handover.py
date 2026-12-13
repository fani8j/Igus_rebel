"""Exact speedups of 2026-12-02: plane-fit memo, hoisted float32 image, PCD handover to query_depth."""
import numpy as np
import pytest

from box_seam_detection.core.pbd import plane_fit as PF


def _pts(n=4000, seed=3):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-0.1, 0.1, (n, 2))
    z = 0.8 + 0.05 * xy[:, 0] + rng.normal(0, 0.001, n)
    return np.ascontiguousarray(np.c_[xy, z])


def _fit(pts, **kw):
    kw.setdefault("thresh_m", 0.004)
    kw.setdefault("iters", 200)
    return PF.fit_plane_ransac_irls(pts, "f", **kw)


def _same(a, b):
    return (a.frame_id == b.frame_id and np.array_equal(a.normal, b.normal) and a.d == b.d
            and np.array_equal(a.inlier_mask, b.inlier_mask)
            and (a.rms_mm, a.median_mm, a.p90_mm, a.p95_mm, a.inlier_ratio, a.confidence)
            == (b.rms_mm, b.median_mm, b.p90_mm, b.p95_mm, b.inlier_ratio, b.confidence))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    PF._FIT_MEMO.clear()
    monkeypatch.delenv("AUTOLABEL_V2_FIT_MEMO", raising=False)
    yield
    PF._FIT_MEMO.clear()


def test_fit_memo_hit_equal_and_independent():
    pts = _pts()
    first = _fit(pts)
    assert len(PF._FIT_MEMO) == 1
    second = _fit(pts.copy())
    assert _same(first, second) and second is not first
    assert second.normal is not first.normal and second.inlier_mask is not first.inlier_mask
    second.normal[:] = 0.0
    second.inlier_mask[:] = False
    third = _fit(pts.copy())
    assert _same(first, third)
    assert len(PF._FIT_MEMO) == 1


def test_fit_memo_equals_unmemoised(monkeypatch):
    pts = _pts()
    _fit(pts)
    hit = _fit(pts)
    monkeypatch.setenv("AUTOLABEL_V2_FIT_MEMO", "0")
    PF._FIT_MEMO.clear()
    ref = _fit(pts)
    assert _same(hit, ref)
    assert PF._FIT_MEMO == []          # switch off: nothing stored


@pytest.mark.parametrize("change", [
    dict(thresh_m=0.0041), dict(iters=201), dict(seed=1), dict(huber_delta_m=0.002),
    dict(irls_iters=9), dict(min_inliers=4), dict(orient_toward=np.array([0, 0, 5.0])),
    dict(align_with=np.array([0.0, 0.0, 1.0]), max_align_angle_deg=30.0),
])
def test_fit_memo_misses_on_changed_argument(change):
    pts = _pts()
    _fit(pts)
    out = _fit(pts, **change)
    assert len(PF._FIT_MEMO) == 2
    ref = PF.fit_plane_ransac_irls(pts, "f", **{"thresh_m": 0.004, "iters": 200, **change})
    assert _same(out, ref)


def test_fit_memo_misses_on_changed_point_and_frame():
    pts = _pts()
    _fit(pts)
    other = pts.copy()
    other[17, 2] += 1e-9
    _fit(other)
    assert len(PF._FIT_MEMO) == 2
    PF.fit_plane_ransac_irls(pts, "g", thresh_m=0.004, iters=200)
    assert len(PF._FIT_MEMO) == 3


def test_fit_memo_keeps_last_four_and_failures_raise_every_time():
    for s in range(6):
        _fit(_pts(seed=s))
    assert len(PF._FIT_MEMO) == 4
    for _ in range(2):
        with pytest.raises(ValueError, match="no plane"):
            _fit(_pts(500), min_inliers=10_000)
    assert len(PF._FIT_MEMO) == 4


def test_hoisted_float32_profile_identical():
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    g = cv2.GaussianBlur(rng.uniform(0, 255, (120, 160)), (0, 0), 1.0)
    g32 = g.astype(np.float32)
    for k in range(5):
        xs = (20 + 10 * k + np.linspace(0, 9, 19)).astype(np.float32).reshape(1, -1)
        ys = (30 + 3 * k + np.linspace(0, 5, 19)).astype(np.float32).reshape(1, -1)
        a = cv2.remap(g.astype(np.float32), xs, ys, cv2.INTER_LINEAR).ravel().astype(np.float64)
        b = cv2.remap(g32, xs, ys, cv2.INTER_LINEAR).ravel().astype(np.float64)
        assert np.array_equal(a.view(np.uint64), b.view(np.uint64))


def test_pcd_handover_equals_file_parse(tmp_path, monkeypatch):
    from box_seam_detection.core.autolabel import pcd as P
    from box_seam_detection.live import query_depth as Q
    from box_seam_detection.ros import cloud
    from box_seam_detection.ros.capture import SceneCapture

    rng = np.random.default_rng(5)
    pts = rng.normal(size=(1000, 4)).astype(np.float32)
    pts[3, 0] = np.nan
    pts[9, 2] = np.inf
    pts[5, 3] = np.frombuffer(np.uint32(0x7FC12345).tobytes(), np.float32)[0]   # NaN payload (packed rgb)
    path = str(tmp_path / "a.pcd")
    cloud.write_pcd(path, pts)
    P._RAW_CACHE.clear()
    ref_header, ref_pts, w, h = Q.load_pcd(path)          # nothing handed over: file parse
    SceneCapture._hand_over_pcd(path, pts.copy())
    assert len(P._RAW_CACHE) == 1
    header, got, w2, h2 = Q.load_pcd(path)
    assert header == ref_header and (w, h) == (w2, h2)
    assert got.dtype == ref_pts.dtype and got.shape == ref_pts.shape
    assert got.tobytes() == ref_pts.tobytes()             # bit for bit, NaN payloads included
    assert not got.flags.writeable and not ref_pts.flags.writeable
    # file rewritten (new content): the handover must not be used
    pts2 = pts.copy()
    pts2[0, 0] = 7.0
    cloud.write_pcd(path, pts2)
    _, again, _, _ = Q.load_pcd(path)
    assert again.tobytes() == np.ascontiguousarray(pts2).tobytes()
    # switch off
    P._RAW_CACHE.clear()
    monkeypatch.setenv("QUERY_DEPTH_PCD_HANDOVER", "0")
    SceneCapture._hand_over_pcd(path, pts2.copy())
    assert P._RAW_CACHE == {}


def test_pcd_handover_work_area_crop(tmp_path):
    from box_seam_detection.core import work_area as WA
    from box_seam_detection.core.autolabel import pcd as P
    from box_seam_detection.live import query_depth as Q

    rng = np.random.default_rng(1)
    xyz = rng.uniform(-1, 1, (500, 3)).astype(np.float32)
    path = tmp_path / "w.pcd"
    P._RAW_CACHE.clear()
    WA.write_pcd_xyz(path, xyz)
    _, ref, _, _ = Q.load_pcd(str(path))
    P.prime_raw_pcd_cache(path, np.ascontiguousarray(xyz), ["x", "y", "z"], 0) is False  # wrong header size: refused
    assert P._RAW_CACHE == {}
    hdr = len(path.read_bytes()) - xyz.nbytes
    assert P.prime_raw_pcd_cache(path, np.ascontiguousarray(xyz).copy(), ["x", "y", "z"], hdr)
    _, got, _, _ = Q.load_pcd(str(path))
    assert got.tobytes() == ref.tobytes() and got.dtype == ref.dtype
