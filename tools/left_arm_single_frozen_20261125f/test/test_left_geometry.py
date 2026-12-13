import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import left_geometry as lg  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SNAPSHOT = REPO / "scan_results/cleanup_mock_20261110/variants/live.json"


def cal():
    return lg.rs.load_calibration(lg.DEFAULT_CALIBRATION)


def test_camera_is_the_calibration_pose_unchanged():
    c = cal()
    xyz, q = lg.camera_in_left_base(c)
    assert np.allclose(xyz, c["camera_link"]["xyz"], atol=1e-12)
    pose = lg.rs.pose_from_xyz_rpy(c["camera_link"]["xyz"], c["camera_link"]["rpy"])
    # rotation matrix from the quaternion equals the rpy rotation
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    assert np.allclose(R, pose[:3, :3], atol=1e-9)


def test_right_parked_box_is_placed_at_the_right_base():
    c = cal()
    dims, pos, quat = lg.right_parked_box([-0.1, -0.1, 0.0], [0.1, 0.1, 1.0], 0.05, c)
    assert np.allclose(dims, [0.3, 0.3, 1.1])
    base = lg.rs.right_base_pose(c)
    # box centre (0, 0, 0.5) in the right base axes -> B_right * centre, in the left base frame
    assert np.allclose(pos, base[:3, :3] @ [0, 0, 0.5] + base[:3, 3], atol=1e-12)
    assert np.allclose(lg.rs.quaternion_xyzw(base[:3, :3]), quat)
    # the right base is ~0.44 m to the right (-y) of the left base
    assert -0.5 < pos[1] < -0.4
    # the mirror image of the left-arm helper: it places the LEFT arm with the INVERSE pose
    import parked_arm
    _, pos_l, _ = parked_arm.parked_box([-0.1, -0.1, 0.0], [0.1, 0.1, 1.0], 0.05, c)
    assert pos_l[1] > 0.3


def test_parked_box_rejects_bad_padding():
    for bad in (-0.01, float("nan"), float("inf")):
        with pytest.raises(lg.GeometryError):
            lg.right_parked_box([0, 0, 0], [1, 1, 1], bad, cal())


def synthetic():
    # carton: left edge along -x at y=+0.15 (back x=0.40 -> front x=0.10... ), top at z=0.2, up normal
    pts = {"back_left": np.array([0.55, 0.15, 0.2]), "front_left": np.array([0.25, 0.15, 0.2]),
           "back_right": np.array([0.55, -0.15, 0.2]), "front_right": np.array([0.25, -0.15, 0.2]),
           "seam_start": np.array([0.40, 0.15, 0.2])}
    return pts, np.array([0.0, 0.0, 1.0])


def test_stop_report_numbers():
    pts, n = synthetic()
    f = lg.left_face_frame(pts, n)
    assert np.allclose(f["outward"], [0, 1, 0]) and np.allclose(f["along"], [-1, 0, 0])
    rep = lg.stop_report([0.40, 0.17, 0.19], pts, n)          # 20 mm outside the face, 10 mm below the top
    assert rep["outward_mm"] == pytest.approx(20.0) and rep["below_top_mm"] == pytest.approx(10.0)
    assert rep["edge_line_mm"] == pytest.approx(math.hypot(20, 10)) and rep["along_mm"] == pytest.approx(0.0)
    assert rep["look_window"] is True
    far = lg.stop_report([0.40, 0.24, 0.19], pts, n)          # 90 mm out: outside the 40 mm window
    assert far["look_window"] is False
    inside = lg.stop_report([0.40, 0.14, 0.19], pts, n)       # inside the carton: no LOOK
    assert inside["outward_mm"] == pytest.approx(-10.0) and inside["look_window"] is False
    beyond = lg.stop_report([0.0, 0.17, 0.19], pts, n)        # along: 400 mm past the front end
    assert beyond["look_window"] is False
    assert "INSIDE" in lg.format_report(rep) and "OUTSIDE" in lg.format_report(far)


def test_matches_side_cut_vision_model_on_a_real_snapshot():
    sys.path.insert(0, str(REPO / "src/side_cut_vision"))
    from side_cut_vision.model import build_arm_model, load_snapshot
    from side_cut_vision.trigger import LookTrigger
    snap = load_snapshot(str(SNAPSHOT))
    model = build_arm_model(snap, "left")
    pts, normal = lg.read_snapshot(SNAPSHOT)
    f = lg.left_face_frame(pts, normal)
    assert np.allclose(f["S"], model.S) and np.allclose(f["along"], model.along)
    assert np.allclose(f["outward"], model.across)            # side_cut_vision: +across = out of the carton
    trig = LookTrigger(model, 0.3, 0.040)
    rng = np.random.default_rng(1)
    for _ in range(300):
        tip = model.S + rng.uniform(-0.25, 0.25, 3) * np.array([1.0, 0.4, 0.4]) @ model.basis
        assert lg.stop_report(tip, pts, normal)["look_window"] == trig.tip_near_edge(tip)


def test_read_snapshot_refuses_bad_files(tmp_path):
    good = json.loads(SNAPSHOT.read_text())
    p = tmp_path / "s.json"
    for mutate, match in ((lambda d: d.update(frame_id="world"), "frame_id"),
                          (lambda d: d.update(schema="x"), "schema"),
                          (lambda d: d.pop("seam_start"), "seam_start")):
        d = json.loads(json.dumps(good))
        mutate(d)
        p.write_text(json.dumps(d))
        with pytest.raises(lg.GeometryError, match=match):
            lg.read_snapshot(p)
    with pytest.raises(lg.GeometryError):
        lg.read_snapshot(tmp_path / "missing.json")


def test_retract_waypoint():
    wp = lg.retract_waypoint([0.4, 0.17, 0.19], [0, 1, 0], 80.0)
    assert np.allclose(wp, [0.4, 0.25, 0.19])
    for bad in (0.0, 4.9, 300.1, float("nan")):
        with pytest.raises(lg.GeometryError):
            lg.retract_waypoint([0, 0, 0], [0, 1, 0], bad)
    with pytest.raises(lg.GeometryError, match="horizontal"):
        lg.retract_waypoint([0, 0, 0], [0, 0.5, 0.86], 50.0)
