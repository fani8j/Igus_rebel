"""2026-11-14 round-2 exact speedups. Every rewritten function must return BIT-IDENTICAL results to
the code it replaced (np.array_equal / ==, never allclose): the candidate selection is tie sensitive.

- plane_fit._hypotheses_fast  == list(plane_fit._iter_hypotheses(...))  (kept as the reference)
- plane_fit.fit_plane_ransac_irls with the hypothesis memo == AUTOLABEL_V2_EXACT_HYPS=1 (old path)
- depth_top._converge_plane_top / _polish_plane_top == their *_r1 copies
- depth_top.height_grid (memoised cloud-only prep) == depth_top._height_grid_r1
"""
import numpy as np
import pytest

from box_seam_detection.core.autolabel import depth_top
from box_seam_detection.core.pbd import plane_fit


def _scene(n=60000, seed=1, flap=True, clutter=True):
    """A tilted top face with sensor-like noise, an off-plane flap and some clutter."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-0.2, 0.2, (n, 2))
    z = 0.9 + 0.04 * xy[:, 0] - 0.07 * xy[:, 1] + rng.normal(0, 0.0015, n)
    pts = np.c_[xy, z]
    if flap:
        pts[: n // 12, 2] += 0.02
    if clutter:
        pts[n - n // 15:] = rng.uniform([-0.4, -0.4, 0.6], [0.4, 0.4, 1.3], (n // 15, 3))
    return pts


def _same_hyps(a, b):
    return len(a) == len(b) and all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b))


@pytest.mark.parametrize("seed", [0, 1, 7])
@pytest.mark.parametrize("n,iters", [(5000, 500), (20001, 700), (116587, 500)])
@pytest.mark.parametrize("gated", [False, True])
def test_hypotheses_fast_bit_identical(seed, n, iters, gated):
    pts = np.ascontiguousarray(_scene(n, seed))
    align = tol = None
    if gated:
        align = np.array([0.04, -0.07, -1.0])
        align = align / np.linalg.norm(align)
        tol = float(np.cos(np.radians(8.0)))
    old = list(plane_fit._iter_hypotheses(pts, np.random.default_rng(seed), iters, tol, align))
    new = plane_fit._hypotheses_fast(pts, np.random.default_rng(seed), iters, tol, align)
    assert _same_hyps(old, new)
    if gated:
        assert 0 < len(old) < iters  # the gate really dropped some


def test_hypotheses_skip_degenerate_triplets():
    pts = np.zeros((6000, 3))
    pts[:, 0] = np.linspace(0, 1, 6000)  # all collinear: every triplet is degenerate
    assert plane_fit._hypotheses_fast(pts, np.random.default_rng(0), 100, None, None) == []
    assert list(plane_fit._iter_hypotheses(pts, np.random.default_rng(0), 100, None, None)) == []


def _same_estimate(x, y):
    return (np.array_equal(x.normal, y.normal) and x.d == y.d and np.array_equal(x.inlier_mask, y.inlier_mask)
            and x.rms_mm == y.rms_mm and x.median_mm == y.median_mm and x.p90_mm == y.p90_mm
            and x.p95_mm == y.p95_mm and x.inlier_ratio == y.inlier_ratio and x.confidence == y.confidence)


@pytest.mark.parametrize("seed", [0, 3])
def test_ransac_irls_identical_with_memo_and_two_bands(monkeypatch, seed):
    """The noise-adaptive second pass re-fits the same cloud with another band (memo hit)."""
    pts = _scene(40000, seed)
    kw = dict(iters=500, seed=0, min_inliers=100)
    # the pruned scan (the only user of the hypothesis list) needs single-thread BLAS; force it so the
    # test exercises the memo whatever OPENBLAS_NUM_THREADS the runner has (a failed canary falls back)
    monkeypatch.setattr(plane_fit, "_pruned_search_available", lambda pts: True)
    for exact in ("1", "0"):
        monkeypatch.setenv("AUTOLABEL_V2_EXACT_HYPS", exact)
        plane_fit._HYP_MEMO = None
        est = [plane_fit.fit_plane_ransac_irls(pts.copy(), "f", thresh_m=t, **kw) for t in (0.007, 0.0056, 0.007)]
        if exact == "1":
            ref = est
    assert all(_same_estimate(a, b) for a, b in zip(ref, est))
    assert plane_fit._HYP_MEMO is not None  # the default path used the memo


def test_ransac_irls_identical_with_align_gate(monkeypatch):
    pts = _scene(30000, 5)
    kw = dict(iters=400, seed=0, min_inliers=100, align_with=np.array([0.04, -0.07, -1.0]), max_align_angle_deg=10.0)
    monkeypatch.setenv("AUTOLABEL_V2_EXACT_HYPS", "1")
    ref = plane_fit.fit_plane_ransac_irls(pts, "f", thresh_m=0.005, **kw)
    monkeypatch.setenv("AUTOLABEL_V2_EXACT_HYPS", "0")
    plane_fit._HYP_MEMO = None
    new = plane_fit.fit_plane_ransac_irls(pts, "f", thresh_m=0.005, **kw)
    assert _same_estimate(ref, new)


def test_hypothesis_memo_never_serves_stale_points():
    pts = np.ascontiguousarray(_scene(8000, 2))
    plane_fit._HYP_MEMO = None
    h1 = plane_fit._hypotheses_memo(pts, 300, 0, None, None)
    assert plane_fit._hypotheses_memo(pts, 300, 0, None, None) is h1          # same points: hit
    assert plane_fit._hypotheses_memo(pts.copy(), 300, 0, None, None) is h1   # equal copy: hit
    moved = pts.copy()
    moved[5, 2] += 1e-9                                                       # one element differs
    h2 = plane_fit._hypotheses_memo(moved, 300, 0, None, None)
    assert h2 is not h1 and _same_hyps(h2, list(plane_fit._iter_hypotheses(moved, np.random.default_rng(0), 300, None, None)))
    for other in ((300, 1, None, None), (299, 0, None, None), (300, 0, 0.5, np.array([0.0, 0.0, 1.0]))):
        h3 = plane_fit._hypotheses_memo(moved, *other)
        assert h3 is not h2
        assert _same_hyps(h3, list(plane_fit._iter_hypotheses(moved, np.random.default_rng(other[1]), other[0], other[2], other[3])))
        h2 = plane_fit._hypotheses_memo(moved, 300, 0, None, None)


def _top_of(pts, thresh=0.007, seed=0):
    n, d, inl, rms = depth_top.ransac_plane(pts, thresh=thresh, iters=300, seed=seed, downsample=20000)
    return {"n": n, "d": d, "mask": inl, "n_inliers": int(inl.sum()), "rms": rms, "centroid": pts[inl].mean(axis=0)}


def _same_top(x, y):
    if set(x) != set(y):
        return False
    return all(np.array_equal(x[k], y[k]) if isinstance(x[k], np.ndarray) else x[k] == y[k] for k in x)


@pytest.mark.parametrize("n", [30000, 90000, 400000])  # 400k: > _REFIT_MAX inliers, strided refit subset
@pytest.mark.parametrize("seed", [1, 4])
def test_converge_and_polish_bit_identical(n, seed):
    pts = _scene(n, seed)
    top = _top_of(pts)
    for iters, tol in ((5, 0.02), (1, 0.02), (8, 0.0)):
        assert _same_top(depth_top._converge_plane_top_r1(pts, top, 0.007, iters, tol),
                         depth_top._converge_plane_top(pts, top, 0.007, iters, tol))
    assert _same_top(depth_top._polish_plane_top_r1(pts, top, 0.007), depth_top._polish_plane_top(pts, top, 0.007))


def test_converge_fallbacks_identical():
    pts = _scene(5000, 2)
    far = {"n": np.array([1.0, 0.0, 0.0]), "d": 5.0, "mask": np.zeros(5000, bool), "n_inliers": 0, "rms": 0.0,
           "centroid": np.zeros(3)}
    assert _same_top(depth_top._converge_plane_top_r1(pts, far, 0.007, 5, 0.02), depth_top._converge_plane_top(pts, far, 0.007, 5, 0.02))
    assert _same_top(depth_top._polish_plane_top_r1(pts, far, 0.007), depth_top._polish_plane_top(pts, far, 0.007))


def _cloud_and_proj(n=200000, seed=3):
    rng = np.random.default_rng(seed)
    xyz = _scene(n, seed)
    xyz[:, 2] = np.round(xyz[:, 2], 3)                       # exact z ties: the stable far-to-near order matters
    idx = np.flatnonzero(rng.uniform(size=n) > 0.05).astype(np.int64)
    uv = np.c_[rng.uniform(0, 400, idx.size), rng.uniform(0, 300, idx.size)]
    return xyz, (idx, uv)


def _same_grid(a, b):
    if isinstance(a, tuple):
        return all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b))
    return np.array_equal(a, b, equal_nan=True)


def test_height_grid_bit_identical_and_memo():
    xyz, proj = _cloud_and_proj()
    depth_top._HG_PREP_MEMO = None
    roi = [20, 10, 300, 250]
    planes = [(np.array([0.04, -0.07, -1.0]) / np.linalg.norm([0.04, -0.07, -1.0]), 0.9),
              (np.array([0.0, 0.0, -1.0]), 0.88)]
    for (n, d) in planes:
        for ret in (False, True, False):                      # first call fills the memo, the rest hit it
            ref = depth_top._height_grid_r1(xyz, proj, n, d, roi, return_index=ret)
            new = depth_top.height_grid(xyz, proj, n, d, roi, return_index=ret)
            assert _same_grid(ref, new)
        assert depth_top._HG_PREP_MEMO is None  # memo disabled (lead review)
    # other roi / other arrays / empty roi are never served from the memo
    for roi2 in ([0, 0, 400, 300], [500, 500, 600, 600], [10, 10, 10, 50]):
        assert _same_grid(depth_top._height_grid_r1(xyz, proj, *planes[0], roi2, return_index=True),
                          depth_top.height_grid(xyz, proj, *planes[0], roi2, return_index=True))
    xyz2, proj2 = _cloud_and_proj(seed=9)
    assert _same_grid(depth_top._height_grid_r1(xyz2, proj2, *planes[0], roi, return_index=True),
                      depth_top.height_grid(xyz2, proj2, *planes[0], roi, return_index=True))
    assert _same_grid(depth_top._height_grid_r1(xyz, proj, *planes[0], roi, return_index=True),
                      depth_top.height_grid(xyz, proj, *planes[0], roi, return_index=True))


def _multi_plane_scene(n=120000, seed=2):
    """Table + box top + side wall + clutter: several sequential planes."""
    rng = np.random.default_rng(seed)
    parts = []
    for tilt, z0, k, spread in ((0.0, 1.00, 0.45, 0.4), (0.02, 0.90, 0.25, 0.15), (-0.05, 1.20, 0.15, 0.3)):
        m = int(n * k)
        xy = rng.uniform(-spread, spread, (m, 2))
        parts.append(np.c_[xy, z0 + tilt * xy[:, 0] + rng.normal(0, 0.002, m)])
    parts.append(rng.uniform([-0.5, -0.5, 0.5], [0.5, 0.5, 1.5], (n - sum(len(p) for p in parts), 3)))
    return np.concatenate(parts)


_SEQ_CFG = {"ransac_thresh": 0.007, "ransac_iters": 300, "ransac_seed": 0, "ransac_downsample": 20000,
            "max_planes": 6, "top_min_inliers": 5000}


def _same_planes(a, b):
    return len(a) == len(b) and all(_same_top(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("seed", [2, 5])
def test_sequential_planes_bit_identical(seed):
    pts = _multi_plane_scene(seed=seed)
    ref = depth_top._sequential_planes_r1(pts, _SEQ_CFG)
    new = depth_top.sequential_planes(pts, _SEQ_CFG)
    assert len(ref) >= 3
    assert _same_planes(ref, new)
    # an input the old code would have copied: odd alignment / non-contiguous / float32
    raw = np.empty(pts.size + 1)
    raw[1:] = pts.ravel()
    odd = raw[1:].reshape(pts.shape)                     # 8 bytes past a 16-byte boundary
    assert odd.ctypes.data % 16 != 0
    assert _same_planes(depth_top._sequential_planes_r1(odd, _SEQ_CFG), depth_top.sequential_planes(odd, _SEQ_CFG))
    f32 = pts.astype(np.float32)
    assert _same_planes(depth_top._sequential_planes_r1(f32, _SEQ_CFG), depth_top.sequential_planes(f32, _SEQ_CFG))
    assert _same_planes(depth_top._sequential_planes_r1(pts[::2], _SEQ_CFG), depth_top.sequential_planes(pts[::2], _SEQ_CFG))


@pytest.mark.parametrize("n,downsample", [(15000, 20000), (60000, 20000), (250000, 20000), (250000, 7000)])
@pytest.mark.parametrize("seed", [0, 3])
def test_ransac_plane_integer_counts_bit_identical(n, downsample, seed):
    pts = _multi_plane_scene(n, seed + 1)
    kw = dict(thresh=0.007, iters=300, seed=seed, downsample=downsample)
    ref = depth_top._ransac_plane_r1(pts, **kw)
    new = depth_top.ransac_plane(pts, **kw)
    assert np.array_equal(ref[0], new[0]) and ref[1] == new[1] and np.array_equal(ref[2], new[2]) and ref[3] == new[3]


def test_sequential_planes_stop_rules_identical():
    pts = _multi_plane_scene(30000, 3)
    for cfg in ({**_SEQ_CFG, "top_min_inliers": 10 ** 9}, {**_SEQ_CFG, "max_planes": 1},
                {**_SEQ_CFG, "top_min_inliers": 100, "max_planes": 8}):
        assert _same_planes(depth_top._sequential_planes_r1(pts, cfg), depth_top.sequential_planes(pts, cfg))
    assert depth_top.sequential_planes(pts[:0], _SEQ_CFG) == depth_top._sequential_planes_r1(pts[:0], _SEQ_CFG) == []
