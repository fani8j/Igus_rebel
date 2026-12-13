"""Dented / bulged lid tier of the guided-plane support gate (v2.warped_min_plane_inlier_ratio)."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

import box_seam_detection.core.pipeline as _pipe
from box_seam_detection.core.config import V2_DEFAULTS
from box_seam_detection.core.pbd import sam3_depth_fusion as _fusion

QUAD = np.array([[100.0, 100.0], [300.0, 100.0], [300.0, 250.0], [100.0, 250.0]])
CORNERS = np.array([[-0.2, -0.15, 1.0], [0.2, -0.15, 1.0], [0.2, 0.15, 1.0], [-0.2, 0.15, 1.0]])


def _cross(monkeypatch, ratio, p95, warp_min):
    cfg = copy.deepcopy(V2_DEFAULTS)
    cfg["v2"]["warped_min_plane_inlier_ratio"] = warp_min
    gplane = SimpleNamespace(
        status="OK", plane=SimpleNamespace(normal=[0.0, 0.0, -1.0], d=1.0), reasons=[],
        estimate=SimpleNamespace(rms_mm=2.0, n_inliers=5000, inlier_ratio=ratio),
        camera_corners_xyz=CORNERS)
    monkeypatch.setattr(_fusion, "fit_sam3_guided_depth_plane", lambda *a, **k: gplane)
    monkeypatch.setattr(_pipe, "_plane_p95_all_mm", lambda *a, **k: p95)
    out, _ = _pipe.check_depth_cross(QUAD, {}, None, "depth_no_top", 640, 480, cfg)
    return out


def test_default_is_off():
    assert V2_DEFAULTS["v2"]["warped_min_plane_inlier_ratio"] is None


@pytest.mark.parametrize("warp_min", [None, 0.60])
def test_flat_top_is_untouched(monkeypatch, warp_min):
    out = _cross(monkeypatch, 0.95, 5.0, warp_min)
    assert not out["wrong_face"]
    assert not any(r.startswith(("top_not_flat", "low_plane")) for r in out["reasons"])


def test_low_share_is_a_wrong_face_when_the_tier_is_off(monkeypatch):
    out = _cross(monkeypatch, 0.79, 7.0, None)
    assert out["wrong_face"] and "wrong_face_suspect" in out["reasons"]
    assert any(r.startswith("low_plane_inlier_ratio") for r in out["reasons"])


def test_dented_lid_passes_with_a_note(monkeypatch):
    out = _cross(monkeypatch, 0.79, 7.0, 0.60)
    assert not out["wrong_face"] and out["top_not_flat"]
    assert "top_not_flat(inlier_ratio=0.79,p95=7.0mm)" in out["reasons"]
    assert "wrong_face_suspect" not in out["reasons"]


@pytest.mark.parametrize("ratio, p95", [(0.59, 7.0),      # share below the tier
                                        (0.79, 8.5),      # p95 over the (unchanged) limit
                                        (0.79, None),     # p95 not measurable
                                        (0.79, float("nan"))])
def test_tier_never_hides_a_wrong_face(monkeypatch, ratio, p95):
    out = _cross(monkeypatch, ratio, p95, 0.60)
    assert out["wrong_face"] and "wrong_face_suspect" in out["reasons"]
    assert any(r.startswith("low_plane_inlier_ratio") for r in out["reasons"])
    assert not out.get("top_not_flat")


# ---- work area: the final reject can be switched off (live.work_area.hard_reject) ----------------------

def _area(**extra):
    return {"frame": "base_link", "polygon_xy_m": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "top_z_range_m": [-0.5, 0.5], **extra}


def _record(x_far):
    xyz = {"back_left": [0.2, 0.2, 0.0], "back_right": [x_far, 0.2, 0.0],
           "front_right": [x_far, 0.6, 0.0], "front_left": [0.2, 0.6, 0.0]}
    return {"top_face": {"corners_xyz_camera_m": xyz}}


def test_work_area_hard_reject_default_and_validation():
    from box_seam_detection.core.work_area import WorkAreaError, validate_work_area
    assert "hard_reject" not in validate_work_area(_area())
    assert "hard_reject" not in validate_work_area(_area(hard_reject=True))
    assert validate_work_area(_area(hard_reject=False))["hard_reject"] is False
    with pytest.raises(WorkAreaError):
        validate_work_area(_area(hard_reject="no"))


def test_work_area_outside_rejects_unless_switched_off():
    from box_seam_detection.core.work_area import validate_work_area
    from box_seam_detection.live import detector
    eye = np.eye(4)
    inside = detector.work_area_check(_record(0.8), validate_work_area(_area(hard_reject=False)), eye)
    assert inside["pass"] and "enforced" not in inside
    with pytest.raises(detector.Reject) as err:
        detector.work_area_check(_record(1.2), validate_work_area(_area()), eye)
    assert "box_outside_work_area" in err.value.reasons[0]
    off = detector.work_area_check(_record(1.2), validate_work_area(_area(hard_reject=False)), eye)
    assert off["pass"] is False and off["enforced"] is False
    assert sorted(off["xy_outside"]) == ["back_right", "front_right"]


# ---- cut surface profile ---------------------------------------------------------------------------------

def _lid_cloud(height_fn):
    xs, ys = np.meshgrid(np.arange(-0.2, 0.2001, 0.002), np.arange(-0.15, 0.1501, 0.002))
    x, y = xs.ravel(), ys.ravel()
    return np.column_stack([x, y, 1.0 - height_fn(x, y)])     # plane z = 1, normal (0, 0, -1) towards the camera


NAMED = {"back_left": (-0.2, -0.15), "back_right": (0.2, -0.15), "front_left": (-0.2, 0.15),
         "front_right": (0.2, 0.15), "left_mid": (-0.2, 0.0), "right_mid": (0.2, 0.0)}
RESULTS = {k: {"x": v[0], "y": v[1], "z": 1.0} for k, v in NAMED.items()}


def test_cut_surface_profile_follows_a_dent_along_the_seam():
    from box_seam_detection.live import query_depth as q
    cloud = _lid_cloud(lambda x, y: -0.008 * np.exp(-(x / 0.08) ** 2 - (y / 0.05) ** 2))
    prof = q.cut_surface_profile(cloud, [0.0, 0.0, -1.0], 1.0, RESULTS)
    assert prof["schema"] == "cut_surface_profile/v1" and len(prof["stations"]) == 10
    centre = prof["center"]
    assert (centre["from"], centre["to"]) == ("seam_start", "seam_end")
    assert centre["height_m"][4] < -0.006 and abs(centre["height_m"][0]) < 0.001
    assert all(abs(v) < 0.0005 for side in ("left", "right") for v in prof[side]["height_m"])
    assert (prof["left"]["from"], prof["left"]["to"]) == ("back_left", "front_left")


def test_cut_surface_profile_null_stations_and_never_raises():
    from box_seam_detection.live import query_depth as q
    cloud = _lid_cloud(lambda x, y: 0.0 * x)
    half = cloud[cloud[:, 0] < 0.0]                 # no depth on the right half
    prof = q.cut_surface_profile(half, [0.0, 0.0, -1.0], 1.0, RESULTS)
    assert prof["center"]["height_m"][0] is not None and prof["center"]["height_m"][-1] is None
    assert all(v is None for v in prof["right"]["height_m"])
    assert "error" in q.cut_surface_profile(half, [0.0, 0.0, -1.0], 1.0, {})


def test_snapshot_cut_surface_profile_field():
    from box_seam_detection.live import query_depth as q
    from box_seam_detection.live.snapshot import cut_surface_profile
    prof = q.cut_surface_profile(_lid_cloud(lambda x, y: 0.002 + 0.0 * x), [0.0, 0.0, -1.0], 1.0, RESULTS)
    field = cut_surface_profile({"surface": {"cut_surface_profile": prof}})["cut_surface_profile"]
    assert field["stations"] == prof["stations"] and set(field) == {"schema", "stations", "center", "left", "right"}
    assert field["left"] == {"from": "back_left", "to": "front_left", "height_m": [0.002] * 10}
    assert cut_surface_profile({}) == {} and cut_surface_profile({"surface": {}}) == {}
    bad = {**prof, "left": {**prof["left"], "height_m": [float("nan")] * 10}}
    assert cut_surface_profile({"surface": {"cut_surface_profile": bad}}) == {}


# ---- outer edge preference (refine.outer_edge_rel) -----------------------------------------------------

def _rim_image():
    """Lid (grey 150) with a brighter 5 px rim (200) on its LEFT side, on a dark background (60).
    The crease lid->rim at x = 105 is... weaker than the rim->background step at x = 100."""
    img = np.full((300, 400), 60.0)
    img[60:240, 100:300] = 150.0
    img[60:240, 100:105] = 200.0
    return img


RIM_COARSE = np.array([[104.0, 60.0], [300.0, 60.0], [300.0, 240.0], [104.0, 240.0]])


def test_outer_edge_default_is_strongest_gradient_and_off():
    from box_seam_detection.core.pbd import subpixel_edge as se
    assert V2_DEFAULTS["refine"]["outer_edge_rel"] is None
    img = _rim_image()
    img[60:240, 100:105] = 60.0 + 0.0            # no rim: plain edge at x = 105
    img[60:240, 105:300] = 150.0
    base = se.refine_quad_edges(img, RIM_COARSE)
    same = se.refine_quad_edges(img, RIM_COARSE, outer_rel=0.5, nadir_px=(200.0, 5000.0))
    assert base.accepted and same.accepted
    assert np.allclose(base.corners_px, same.corners_px, atol=1e-9)
    assert "outer_edges" not in base.metrics


def test_outer_edge_moves_only_hidden_wall_edges_to_the_outer_peak():
    from box_seam_detection.core.pbd import subpixel_edge as se
    img = _rim_image()
    img[60:240, 100:105] = 130.0                 # crease 150->130 (20) is weaker than 130->60 (70)...
    img[60:240, 105:300] = 150.0
    img[60:240, 96:100] = 95.0                   # ...make the crease the STRONGEST: soften the outer step
    img[60:240, 100:105] = 215.0                 # rim brighter: crease step 65, outer steps 120 then 35
    base = se.refine_quad_edges(img, RIM_COARSE)
    # nadir below the image: front wall visible, left / right / back hidden
    outer = se.refine_quad_edges(img, RIM_COARSE, outer_rel=0.2, nadir_px=(200.0, 5000.0))
    assert outer.metrics["outer_edges"] == {"back": True, "right": True, "front": False, "left": True}
    left_base = float(base.corners_px[[0, 3], 0].mean())
    left_outer = float(outer.corners_px[[0, 3], 0].mean())
    assert left_outer < left_base - 2.0          # moved outwards (to the left)
    assert np.allclose(base.corners_px[[1, 2]], outer.corners_px[[1, 2]], atol=0.6)
    only_right = se.refine_quad_edges(img, RIM_COARSE, outer_rel=0.2, nadir_px=(200.0, 5000.0),
                                      outer_only={"right"})
    assert abs(float(only_right.corners_px[[0, 3], 0].mean()) - left_base) < 1e-6


def test_outer_edge_update_needs_lid_material_in_the_strip(monkeypatch):
    img = _rim_image()
    img[60:240, 96:100] = 95.0
    img[60:240, 100:105] = 215.0
    cfg = copy.deepcopy(V2_DEFAULTS)
    cfg["refine"]["outer_edge_rel"] = 0.2
    cfg["depth_top"]["gravity_cam"] = [0.0, -0.6, -0.8]
    manifest = {"camera_info": {"k": [500.0, 0, 200.0, 0, 500.0, 150.0, 0, 0, 1.0]}}
    refined, _, _ = _pipe._refine_once(img, RIM_COARSE, cfg, manifest)
    plane = SimpleNamespace(normal=[0.0, 0.0, -1.0], d=1.0)
    us, vs = np.meshgrid(np.arange(90, 115), np.arange(70, 230))
    uv = np.column_stack([us.ravel(), vs.ravel()])

    def winners(height_mm):
        return lambda *a, **k: (uv, np.full(len(uv), float(height_mm)))

    monkeypatch.setattr(_pipe, "_corner_depth_winners", winners(6.0))      # curled lid in the strip
    new, info = _pipe.outer_edge_update(img, RIM_COARSE, cfg, manifest, refined, plane, 400, 300)
    assert new is not None and info["applied"] == ["left"] and info["edges"]["left"]["result"] == "moved"
    assert float(new.corners_px[[0, 3], 0].mean()) < float(refined.corners_px[[0, 3], 0].mean()) - 2.0
    monkeypatch.setattr(_pipe, "_corner_depth_winners", winners(-800.0))   # floor behind the edge
    new, info = _pipe.outer_edge_update(img, RIM_COARSE, cfg, manifest, refined, plane, 400, 300)
    assert new is None and info["applied"] == [] and info["edges"]["left"]["result"] == "not_lid_material"
    monkeypatch.setattr(_pipe, "_corner_depth_winners", lambda *a, **k: (None, None))
    new, info = _pipe.outer_edge_update(img, RIM_COARSE, cfg, manifest, refined, plane, 400, 300)
    assert new is None and info["skipped"] == "no_depth"


# ---- same-face pick: two parallel "tops" inside one box outline (flaps at different height / tilt) ----
def _same_face_cands(step_m=0.007):
    return [(1, {"n_inliers": 130000}, 0.8, 0.899), (4, {"n_inliers": 16000}, 2.9, 0.899 - step_m)]


def test_same_face_pick_is_off_by_default():
    from box_seam_detection.core.autolabel import depth_top as _dt
    dflt = V2_DEFAULTS["depth_top"]
    assert dflt["top_same_face_max_step"] is None
    assert _dt._same_face_pick(_same_face_cands(), {1: 0.99, 4: 0.99}, dict(dflt)) is None


def test_same_face_pick_takes_the_largest_patch():
    from box_seam_detection.core.autolabel import depth_top as _dt
    out = _dt._same_face_pick(_same_face_cands(), {1: 0.99, 4: 0.99}, {"top_same_face_max_step": 0.015})
    assert out["picked"] == 1 and len(out["candidates"]) == 2


@pytest.mark.parametrize("shares, step_m", [({1: 0.99, 4: 0.60}, 0.007),    # second patch partly outside the quad
                                            ({1: 0.99, 4: 0.99}, 0.040),    # height step: a stacked box
                                            ({1: 0.99}, 0.007),             # share unknown
                                            (None, 0.007)])
def test_same_face_pick_stays_ambiguous_otherwise(shares, step_m):
    from box_seam_detection.core.autolabel import depth_top as _dt
    assert _dt._same_face_pick(_same_face_cands(step_m), shares, {"top_same_face_max_step": 0.015}) is None


# ---- visible-wall (front) edge from the flat part of the lid -------------------------------------
VIS_COARSE = np.array([[100.0, 70.0], [300.0, 70.0], [300.0, 236.0], [100.0, 236.0]])


def _front_wall_image():
    """Lid 100..300 x 70..230 (front edge = the fold at y 230, visible wall below it): a bright fold
    highlight, then the wall with a dark print band at y 236..240 whose edges are the strongest."""
    img = np.full((300, 400), 60.0)
    img[70:230, 100:300] = 150.0
    img[227:231, 100:300] = 195.0          # fold highlight
    img[231:300, 100:300] = 150.0          # front wall
    img[236:241, 100:300] = 100.0          # print band on the wall (a bit stronger step than the fold)
    return img


def _front_wall_depth(dent_x=150.0):
    us, vs = np.meshgrid(np.arange(100, 300), np.arange(180, 262))
    u, v = us.ravel().astype(float), vs.ravel().astype(float)
    h = np.where(v < 230.0, 0.0, -(v - 230.0) * 1.5)          # wall drops below the fold
    dent = u < dent_x
    h = np.where(dent, np.minimum(h, -8.0 + 0.0 * v), h)       # crushed corner: lid 8 mm low
    return np.column_stack([us.ravel(), vs.ravel()]), h


def test_visible_edge_default_off():
    assert V2_DEFAULTS["refine"]["visible_edge_depth"] is None


def test_visible_edge_update_takes_the_fold_and_skips_the_dent(monkeypatch):
    img = _front_wall_image()
    cfg = copy.deepcopy(V2_DEFAULTS)
    cfg["depth_top"]["gravity_cam"] = [0.0, -0.6, -0.8]        # nadir far below the image: front wall visible
    manifest = {"camera_info": {"k": [500.0, 0, 200.0, 0, 500.0, 150.0, 0, 0, 1.0]}}
    refined, _, _ = _pipe._refine_once(img, VIS_COARSE, cfg, manifest)
    assert refined.accepted
    front_before = float(refined.corners_px[[2, 3], 1].mean())
    assert front_before > 233.0                                # standard refine: on the wall print
    plane = SimpleNamespace(normal=[0.0, 0.0, -1.0], d=1.0)
    uv, h = _front_wall_depth()
    monkeypatch.setattr(_pipe, "_corner_depth_winners", lambda *a, **k: (uv, h))
    new, info = _pipe.visible_edge_update(img, cfg, manifest, refined, plane, 400, 300)
    assert new is not None and info["applied"] == ["front"], info
    e = info["edges"]["front"]
    assert e["dented"] >= 5 and e["used"] >= 8
    ys = new.corners_px[[2, 3], 1]
    assert np.all(np.abs(ys - 230.0) < 1.5), ys                # on the fold, also at the dented left end
    assert np.allclose(new.corners_px[[0, 1]], refined.corners_px[[0, 1]], atol=0.5)   # back untouched
    # no depth: nothing changes
    monkeypatch.setattr(_pipe, "_corner_depth_winners", lambda *a, **k: (None, None))
    new, info = _pipe.visible_edge_update(img, cfg, manifest, refined, plane, 400, 300)
    assert new is None and info["skipped"] == "no_depth"


def test_corner_shift_nearest_start_default_off():
    assert V2_DEFAULTS["corner_checks"]["shift_nearest_start"] is None
