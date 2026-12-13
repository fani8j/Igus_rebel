"""R2 rectangle overhang guard + depth-fitted-edge corner shift (operator 2026-12-11, cut box turned ~5 deg).

pipeline.quad_corner_overhang_px: per-corner distance to the 5th nearest lid depth pixel.
pipeline.shift_ref_skip_edges: a depth-fitted edge's own move is not counted in its corners' shift.
"""

import types

import numpy as np

from box_seam_detection.core import config as _cfg
from box_seam_detection.core import pipeline as _pipe

PLANE = types.SimpleNamespace(normal=np.array([0.0, 0.0, 1.0]), d=-1.0)   # d < 0: residual sign flipped


def _lid_winners(x0, x1, y0, y1, lid_mm=-2.0, floor_mm=900.0):
    """Lid pixels (height ``lid_mm`` after the sign flip) on [x0,x1]x[y0,y1], floor everywhere else."""
    def winners(manifest, plane, W, H, region=None):
        u0, v0, u1, v1 = region
        uu, vv = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
        uv = np.stack([uu.ravel(), vv.ravel()], axis=1).astype(np.int64)
        on = (uv[:, 0] >= x0) & (uv[:, 0] <= x1) & (uv[:, 1] >= y0) & (uv[:, 1] <= y1)
        # residuals are returned in the raw plane sign; plane.d < 0 flips them back
        res = np.where(on, -lid_mm, floor_mm).astype(np.float64)
        return uv, res
    return winners


def test_overhang_small_on_the_lid_large_over_empty_space(monkeypatch):
    monkeypatch.setattr(_pipe, "_corner_depth_winners", _lid_winners(100, 300, 100, 250))
    on_lid = [[100, 100], [300, 100], [300, 250], [100, 250]]
    ov = _pipe.quad_corner_overhang_px(on_lid, {}, PLANE, 640, 480)
    assert ov is not None and max(ov) < 3.0
    # rectangle forced 30 px past the lid at one corner (front_left, ring index 3)
    sticks_out = [[100, 100], [300, 100], [300, 250], [70, 250]]
    ov = _pipe.quad_corner_overhang_px(sticks_out, {}, PLANE, 640, 480)
    assert ov[3] > 25.0 and max(ov[:3]) < 3.0


def test_overhang_counts_raised_rim_as_lid_but_not_the_floor(monkeypatch):
    monkeypatch.setattr(_pipe, "_corner_depth_winners", _lid_winners(100, 300, 100, 250, lid_mm=20.0))
    ov = _pipe.quad_corner_overhang_px([[100, 100], [300, 100], [300, 250], [100, 250]], {}, PLANE, 640, 480)
    assert max(ov) < 3.0                                   # +20 mm curled rim = lid material
    monkeypatch.setattr(_pipe, "_corner_depth_winners", _lid_winners(100, 300, 100, 250, lid_mm=-50.0))
    ov = _pipe.quad_corner_overhang_px([[100, 100], [300, 100], [300, 250], [100, 250]], {}, PLANE, 640, 480)
    assert min(ov) == _pipe.OVERHANG_SEARCH_PX           # 50 mm below the top = not lid


def test_overhang_none_without_depth(monkeypatch):
    monkeypatch.setattr(_pipe, "_corner_depth_winners", lambda *a, **k: (None, None))
    assert _pipe.quad_corner_overhang_px([[0, 0], [10, 0], [10, 10], [0, 10]], {}, PLANE, 640, 480) is None


def test_shift_skip_keeps_only_the_move_along_a_depth_fitted_edge():
    # ring BL, BR, FR, FL; edges back(0-1) right(1-2) front(2-3) left(3-0)
    quad = np.array([[100.0, 100.0], [300.0, 100.0], [300.0, 250.0], [100.0, 250.0]])
    start = quad.copy()
    start[2] = [292.0, 271.0]          # SAM3 spilled 21 px onto the front wall, side edge 8 px inside
    ref = _pipe.shift_ref_skip_edges(start, quad, ["front"])
    assert np.allclose(ref[2], [292.0, 250.0])          # only the 8 px along the front edge remains
    assert np.allclose(ref[[0, 1]], start[[0, 1]])      # corners off the fitted edge unchanged
    assert np.allclose(ref[3], start[3])
    # a corner where two fitted edges meet keeps its full shift
    ref2 = _pipe.shift_ref_skip_edges(start, quad, ["front", "right"])
    assert np.allclose(ref2[2], start[2])


def test_defaults_off_scene_on():
    d = _cfg.default_config()
    assert d["reliability"]["r2_max_overhang_px"] is None
    assert d["corner_checks"]["shift_skip_depth_fitted_edge"] is None
    from box_seam_detection.core import scene as _scene
    s = _cfg.default_config(_scene.load_scene("dual_arm_v1"))
    assert s["reliability"]["r2_max_overhang_px"] == 10.0
    assert s["corner_checks"]["shift_skip_depth_fitted_edge"] is True


# ---- corner by corner (2026-12-12) -----------------------------------------------------------------------------

def test_overhang_compared_corner_by_corner():
    worse = _pipe.overhang_worse_corners
    # 12-11 case: rectangle 25 px off at front_left, SAM3 outline fine everywhere
    assert worse([3, 9, 8, 25], [4, 9, 8, 5], 15.0) == ([3], [])
    # a depth shadow beside back_right (16 px for both outlines) must not switch the check off at front_left
    assert worse([3, 16, 8, 25], [4, 16, 8, 5], 15.0) == ([3], [])
    # both over the limit at the same corner, about equal: not an overhang of either
    assert worse([3, 18, 8, 5], [4, 16, 8, 5], 15.0) == ([], [])
    # both over the limit, the rectangle much further out
    assert worse([3, 30, 8, 5], [4, 16, 8, 5], 15.0) == ([1], [])
    # each outline overhangs at another corner
    assert worse([3, 9, 8, 25], [22, 9, 8, 5], 15.0) == ([3], [0])
    assert worse(None, [1, 1, 1, 1], 15.0) == ([], []) and worse([99] * 4, None, 15.0) == ([], [])


def test_overhang_corner_rule_keeps_every_earlier_rejection():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        t, o = rng.uniform(0, 40, 4), rng.uniform(0, 40, 4)
        if max(t) > 15.0 and max(o) <= 15.0:            # the 2026-12-11 rule (largest corner only)
            worse_t, worse_o = _pipe.overhang_worse_corners(t, o, 15.0)
            assert worse_t and not worse_o
