"""Lens distortion: ALL CameraInfo coefficients are kept (the Orbbec driver publishes the 8-coefficient rational model labelled
'plumb_bob'), projection stays out of the folded-back region of the rational model, and a move to where the arm already stands is skipped.
Numbers: real capture cut_inspection/test_001/before/left_face_meta.json (left knife camera, Gemini 305 1280x800)."""
from types import SimpleNamespace

import numpy as np
import pytest

import cin_geometry as g

K = np.array([[613.9718627929688, 0.0, 634.0844116210938], [0.0, 613.9094848632812, 396.4973449707031], [0.0, 0.0, 1.0]])
D8 = np.array([-1.19838, 0.80244, -0.000258, 0.000134, -0.20150, -1.18131, 0.77942, -0.19269])
SIZE = (1280, 800)
T = np.array([[0.9730737983085112, -0.2304466985254713, -0.00465856030954187, 0.5039345775645115],
              [-0.061441844178187044, -0.23985566108939896, -0.9688623027176517, 0.19020617722586924],
              [0.22215373692429852, 0.9430607514800293, -0.24755632932424013, 0.11350007219643823], [0, 0, 0, 1.0]])
BACK_LEFT = np.array([[0.5349674963167996, -0.040647433608971745, 0.07295817982165831]])
FRONT_LEFT = np.array([[0.22626526572288538, -0.03750697092705435, 0.06641532180894405]])


def test_logged_pose_front_left_is_off_the_left_edge_with_all_8_coefficients():
    pix, z = g.project(T, FRONT_LEFT, K, D8, SIZE)
    assert z[0] > 0 and np.all(np.isfinite(pix))
    assert pix[0, 0] == pytest.approx(-60, abs=8)                          # the photo shows the edge running off the left side
    import cv2
    pc = (FRONT_LEFT - T[:3, 3]) @ T[:3, :3]
    p5 = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D8[:5])[0].reshape(-1, 2)
    assert p5[0, 0] == pytest.approx(395, abs=8)                           # what the truncated model wrongly said (the planner took this view)
    assert not g.in_view(T, np.vstack([BACK_LEFT, FRONT_LEFT]), K, D8, SIZE)
    pb, _ = g.project(T, BACK_LEFT, K, D8, SIZE)
    assert pb[0] == pytest.approx([727, 423], abs=8)


def test_camera_from_info_keeps_all_coefficients_whatever_the_model_label():
    import capture as C
    info = SimpleNamespace(k=K.ravel().tolist(), d=D8.tolist(), width=1280, height=800, distortion_model="plumb_bob")
    _, D, size = C.camera_from_info(info)
    assert D.shape == (8,) and np.allclose(D, D8) and size == SIZE and C.distortion_model_of(info) == "plumb_bob"
    for n in (4, 5, 8, 12, 14):
        info.d = list(np.arange(n) * 1e-3)
        assert C.camera_from_info(info)[1].shape == (n,)
    info.d = []
    assert C.camera_from_info(info)[1].shape == (5,) and not C.camera_from_info(info)[1].any()


def test_far_off_axis_points_are_out_of_view_no_fold_back():
    # the rational model folds back: unguarded cv2.projectPoints puts some far off-axis points back inside the image
    import cv2
    xs = np.linspace(1.510, 1.536, 14)                  # x/z ~ 1.51-1.54 (57 deg off axis): the radial model re-enters the image here
    pts_cam = np.column_stack([xs, np.zeros_like(xs), np.ones_like(xs)])
    raw = cv2.projectPoints(pts_cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D8)[0].reshape(-1, 2)
    folded = (raw[:, 0] > 0) & (raw[:, 0] < SIZE[0]) & (raw[:, 1] > 0) & (raw[:, 1] < SIZE[1])
    assert folded.any(), "fixture lost its fold-back: re-derive the angles"
    T0 = np.eye(4)
    pix, _ = g.project(T0, pts_cam, K, D8, SIZE)
    assert np.all(np.isnan(pix)), "far off-axis points must be out of view"
    assert folded.all() and not g.in_view(T0, pts_cam[:1], K, D8, SIZE)
    # behind the camera too
    assert np.all(np.isnan(g.project(T0, np.array([[0.0, 0.0, -1.0]]), K, D8, SIZE)[0]))


def test_on_axis_and_image_corner_points_still_project():
    pix, _ = g.project(np.eye(4), np.array([[0, 0, 1.0], [-0.9, -0.55, 1.0]]), K, D8, SIZE)
    assert np.all(np.isfinite(pix)) and pix[0] == pytest.approx([K[0, 2], K[1, 2]], abs=1.0)


def test_defaults_without_camera_unchanged():
    assert g.norm_dist(None).shape == (5,) and not g.norm_dist(None).any()
    pix, _ = g.project(np.eye(4), np.array([[0, 0, 1.0]]), g.DEFAULT_K, None, g.DEFAULT_SIZE)
    assert pix[0] == pytest.approx([640, 400])
    with pytest.raises(ValueError):
        g.norm_dist([0.1] * 6)


def test_already_at_goal_move_is_skipped():
    pytest.importorskip("rclpy")
    import capture as C
    q = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0])
    assert C.already_at_goal(q, q + 5e-4) and C.already_at_goal(np.zeros(6), np.zeros(6))
    assert not C.already_at_goal(q, q + np.array([0, 0, 0, 0, 0, 2e-3]))
