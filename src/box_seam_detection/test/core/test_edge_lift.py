"""top_diag.edge_lift: lid height just inside each top edge against the fitted plane."""
import numpy as np

from box_seam_detection.core import top_diag


def _backproject(px):
    # fronto-parallel plane, 1 px = 1 mm
    px = np.asarray(px, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([px[:, 0] / 1000.0, px[:, 1] / 1000.0, np.ones(len(px))])


def test_edge_lift_measures_each_edge_strip():
    roi = [0, 0, 600, 500]
    grid = np.zeros((500, 600))                 # height above the plane, mm
    quad = np.array([[100, 100], [500, 100], [500, 400], [100, 400]], float)   # BL BR FR FL
    grid[:, 100:140] = 4.0                      # left edge raised
    grid[:, 460:500] = 2.0                      # right edge raised
    grid[:, :100] = np.nan
    out = top_diag.edge_lift(quad, grid, roi, _backproject)
    e = out["edges"]
    assert e["left"]["median_mm"] == 4.0 and e["right"]["median_mm"] == 2.0
    assert e["back"]["median_mm"] == 0.0 and e["front"]["median_mm"] == 0.0
    assert all(v["n"] >= top_diag.EDGE_LIFT_MIN_SAMPLES for v in e.values())


def test_edge_lift_none_without_enough_samples_and_never_raises():
    quad = np.array([[100, 100], [500, 100], [500, 400], [100, 400]], float)
    grid = np.full((500, 600), np.nan)
    out = top_diag.edge_lift(quad, grid, [0, 0, 600, 500], _backproject)
    assert all(v["median_mm"] is None for v in out["edges"].values())
    assert "error" in top_diag.edge_lift(quad, None, [0, 0, 600, 500], _backproject)


def test_contract_edge_lift_follows_the_contract_names():
    from box_seam_detection.live import detector as det
    edges = {"back": {"median_mm": 0.1}, "right": {"median_mm": 2.0},
             "front": {"median_mm": 0.3}, "left": {"median_mm": 4.0}}
    rec = {"top_face": {"depth_diag": {"edge_lift": {"edges": edges}}}}
    same = {k: k for k in ("back_left", "back_right", "front_right", "front_left")}
    assert det.contract_edge_lift_mm(rec, same) == {"back": 0.1, "right": 2.0, "front": 0.3, "left": 4.0}
    # contract rotated by 180 deg against the rule names: left <-> right, back <-> front
    rot = {"back_left": "front_right", "back_right": "front_left",
           "front_right": "back_left", "front_left": "back_right"}
    assert det.contract_edge_lift_mm(rec, rot) == {"back": 0.3, "right": 4.0, "front": 0.1, "left": 2.0}
    assert det.contract_edge_lift_mm({"top_face": {}}, same) is None


def test_snapshot_side_edge_lift_field():
    from box_seam_detection.live import snapshot as sn
    doc = {"surface": {"side_edge_lift_m": {"left": 0.00379, "right": 0.0027}}}
    assert sn.side_edge_lift(doc) == {"side_edge_lift_m": {"left": 0.00379, "right": 0.0027}}
    doc["surface"]["side_edge_lift_m"]["right"] = None
    assert sn.side_edge_lift(doc) == {}
    doc["surface"]["side_edge_lift_m"]["right"] = float("nan")
    assert sn.side_edge_lift(doc) == {}
    assert sn.side_edge_lift({"surface": {}}) == {} and sn.side_edge_lift(None) == {}


def _lid(lift_left, lift_right, n=60000, seed=0):
    """Tilted plane z = 1 + 0.1 x seen from the origin, 0.4 x 0.3 m lid, raised near x = -/+0.2."""
    from box_seam_detection.live import query_depth as q
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(-0.2, 0.2, n), rng.uniform(-0.15, 0.15, n)
    normal = np.array([0.1, 0.0, -1.0]) / np.hypot(0.1, 1.0)     # towards the camera
    pts = np.c_[x, y, 1.0 + 0.1 * x]
    pts[x < -0.17] += lift_left * normal
    pts[x > 0.17] += lift_right * normal
    offset = -float(normal @ np.array([0.0, 0.0, 1.0]))
    named = {"back_left": (-0.2, -0.15), "front_left": (-0.2, 0.15),
             "back_right": (0.2, -0.15), "front_right": (0.2, 0.15)}
    results = {k: dict(zip("xyz", (cx, cy, 1.0 + 0.1 * cx))) for k, (cx, cy) in named.items()}
    return q, pts, normal, offset, results


def test_query_side_edge_lift_is_measured_against_the_given_plane():
    q, pts, normal, offset, results = _lid(0.004, -0.001)
    out = q.side_edge_lift(pts, normal, offset, results)
    assert out["left"]["median_m"] == 0.004 and out["right"]["median_m"] == -0.001
    assert out["left"]["n"] >= q.SIDE_LIFT_MIN_SAMPLES
    # the same cloud against a plane 2 mm nearer the camera reads 2 mm less: the plane is the reference
    shifted = q.side_edge_lift(pts, normal, offset - 0.002, results)
    assert shifted["left"]["median_m"] == 0.002 and shifted["right"]["median_m"] == -0.003


def test_query_side_edge_lift_none_without_samples_and_never_raises():
    q, pts, normal, offset, results = _lid(0.03, 0.0)            # left strip beyond SIDE_LIFT_MAX_ABS_M
    out = q.side_edge_lift(pts, normal, offset, results)
    assert out["left"] == {"median_m": None, "n": 0} and out["right"]["median_m"] == 0.0
    assert "error" in q.side_edge_lift(pts, normal, offset, {})


def test_recover_surface_points_reports_lift_and_keeps_the_plane():
    """The lift needs the whole quad; the plane must still come from the inset candidates only."""
    from box_seam_detection.live import query_depth as q
    fx = fy = 1000.0
    info = {"width": 1280, "height": 720, "k": [fx, 0, 640.0, 0, fy, 360.0, 0, 0, 1], "d": [],
            "p": [fx, 0, 640.0, 0, 0, fy, 360.0, 0, 0, 0, 1, 0], "header": {"frame_id": "cam"}}
    rng = np.random.default_rng(1)
    x, y = rng.uniform(-0.3, 0.3, 300000), rng.uniform(-0.25, 0.25, 300000)
    z = np.full_like(x, 1.0)
    z[(x < -0.17) & (x > -0.2)] -= 0.004                         # left rim 4 mm towards the camera
    cloud = np.zeros(x.size, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    cloud["x"], cloud["y"], cloud["z"] = x, y, z
    px = lambda cx, cy: [fx * cx + 640.0, fy * cy + 360.0]       # noqa: E731
    seam = {"back_left": px(-0.2, -0.15), "back_right": px(0.2, -0.15), "front_left": px(-0.2, 0.15),
            "front_right": px(0.2, 0.15), "left_mid": px(-0.1, 0.0), "right_mid": px(0.1, 0.0)}
    results, meta = q.recover_surface_points(cloud, seam, info)
    # the rim is inside the 5 mm RANSAC band, so the fitted plane leans towards it a little
    assert 0.003 < meta["side_edge_lift_m"]["left"] < 0.0041
    assert abs(meta["side_edge_lift_m"]["right"]) < 0.001
    # reference: the old single call with the inset gives the same plane and points, bit for bit
    orig = q._surface_candidates
    calls = []

    def spy(pf, polygon, inset, *a, **k):
        calls.append(inset)
        return orig(pf, polygon, inset, *a, **k)
    q._surface_candidates = spy
    try:
        q.recover_surface_points(cloud, seam, info)
    finally:
        q._surface_candidates = orig
    assert calls == [0.0]
    sx, su, sv = orig(cloud, np.asarray([seam[k] for k in ("back_left", "back_right", "front_right", "front_left")]),
                      16.0, fx, fy, 640.0, 360.0, 1280, 720, distortion=None)
    n, d, rms, _ = q._fit_plane_ransac(sx, threshold_m=0.005, iterations=100, min_inliers=80, min_ratio=0.5)
    assert meta["plane_normal"] == [float(v) for v in n] and meta["plane_offset_m"] == float(d)
    assert meta["plane_rms_m"] == rms


def test_camera_model_accepts_rational_polynomial_only_when_it_equals_plumb_bob():
    """Orbbec driver 2.10.7 relabels the same coefficients (k4..k6 = 0) as rational_polynomial."""
    import pytest
    from box_seam_detection.core.pbd.camera_model import CameraModel
    k = [1037.8, 0.0, 977.0, 0.0, 1037.7, 549.0, 0.0, 0.0, 1.0]
    d = [0.00705, -0.0492, 0.00026, 9.2e-05, 0.0332, 0.0, 0.0, 0.0]
    ref = CameraModel("camera_color_optical_frame", 1920, 1080, k, d=d, distortion_model="plumb_bob")
    got = CameraModel("camera_color_optical_frame", 1920, 1080, k, d=d, distortion_model="rational_polynomial")
    assert got.distortion_model == "plumb_bob" and got.d == ref.d and got.has_distortion()
    with pytest.raises(ValueError, match="rational_polynomial"):
        CameraModel("camera_color_optical_frame", 1920, 1080, k, d=d[:5] + [0.01, 0.0, 0.0],
                    distortion_model="rational_polynomial")


def _warped_corner_scene():
    """A flat 0.4 x 0.3 m lid at 1 m whose back-left corner area is raised 9 mm (off the +-5 mm plane)."""
    fx = fy = 1000.0
    info = {"width": 1280, "height": 720, "k": [fx, 0, 640.0, 0, fy, 360.0, 0, 0, 1], "d": [],
            "p": [fx, 0, 640.0, 0, 0, fy, 360.0, 0, 0, 0, 1, 0], "header": {"frame_id": "cam"}}
    rng = np.random.default_rng(2)
    x, y = rng.uniform(-0.2, 0.2, 200000), rng.uniform(-0.15, 0.15, 200000)
    z = np.full_like(x, 1.0)
    z[(x < -0.09) & (y < -0.06)] -= 0.009
    cloud = np.zeros(x.size, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    cloud["x"], cloud["y"], cloud["z"] = x, y, z
    px = lambda cx, cy: [fx * cx + 640.0, fy * cy + 360.0]       # noqa: E731
    seam = {"back_left": px(-0.2, -0.15), "back_right": px(0.2, -0.15), "front_left": px(-0.2, 0.15),
            "front_right": px(0.2, 0.15), "left_mid": px(-0.2, 0.0), "right_mid": px(0.2, 0.0)}
    return cloud, seam, info


def test_surface_support_band_only_changes_the_support_check():
    import pytest
    from box_seam_detection.live import query_depth as q
    cloud, seam, info = _warped_corner_scene()
    with pytest.raises(ValueError, match="back_left has only 0 measured carton-surface support"):
        q.recover_surface_points(cloud, seam, info)
    res, meta = q.recover_surface_points(cloud, seam, info, support_band_m=0.015)
    assert res["back_left"]["local_surface_support"] >= 6
    assert meta["local_support_band_m"] == 0.015
    assert meta["local_support_point_count"] > meta["plane_inlier_count"]
    # the corners still come from the flat-part plane (z = 1 m), the raised area does not move them
    for name in ("back_left", "back_right", "front_left", "front_right"):
        assert abs(res[name]["z"] - 1.0) < 1e-6
    # a lid that passes without the band gives identical corners and plane with it
    cloud_ok = cloud.copy()
    cloud_ok["z"] = 1.0
    a, a_meta = q.recover_surface_points(cloud_ok, seam, info)
    b, b_meta = q.recover_surface_points(cloud_ok, seam, info, support_band_m=0.015)
    assert a == b and a_meta["plane_normal"] == b_meta["plane_normal"]
    with pytest.raises(ValueError, match="support_band_m"):
        q.recover_surface_points(cloud, seam, info, support_band_m=-1.0)


def test_surface_support_band_default_and_scene_key():
    import inspect
    from box_seam_detection.core import scene as sc
    from box_seam_detection.live import query_depth as q
    assert inspect.signature(q.recover_surface_points).parameters["support_band_m"].default is None
    assert sc.LIVE_DEFAULTS["surface_support_band_mm"] is None
    assert sc.load_scene("dual_arm_v1").live["surface_support_band_mm"] == 15.0
    import pytest
    with pytest.raises(sc.SceneError, match="surface_support_band_mm"):
        sc._from_mapping({"scene": "x", "live": {"surface_support_band_mm": 0}}, None, None)
