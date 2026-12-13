import json
import time

import numpy as np
import pytest
import rclpy
from rclpy.node import Node

from box_seam_detection.ros import cloud
from box_seam_detection.ros.capture import CaptureTimeout, SceneCapture

from .synthetic import H, K, W, SyntheticCamera, make_images


def _capture(tmp_path, name, **kw):
    node = Node(name)
    cap = SceneCapture(node, output_root=tmp_path, use_tf=False, **kw)
    return node, cap


def test_fresh_frames_are_captured_and_files_written(tmp_path, spinner):
    cam = SyntheticCamera()
    node, cap = _capture(tmp_path, "cap1")
    spinner(cam, node)
    files = cap.capture(after_ns=cap.now_ns(), timeout_s=5.0)
    assert files.stamp_ns > 0
    assert files.image_path.exists() and files.pcd_path.exists() and files.manifest_path.exists()
    man = json.loads(files.manifest_path.read_text())
    assert man["schema"] == "rgbd_capture/v1" and man["capture_id"] == files.capture_id
    assert man["image"]["header"]["stamp_ns"] == files.stamp_ns
    assert man["camera_info"]["k"] == K
    assert "driver_extrinsic" not in man  # tf disabled here
    rgb, depth = make_images()
    from box_seam_detection.ros.fake_camera import read_pcd_xyzrgb
    xyz, _ = read_pcd_xyzrgb(files.pcd_path)
    assert xyz.shape[0] == man["pointcloud"]["point_count"] == int((depth > 0).sum())
    import cv2
    png = cv2.imread(str(files.image_path), cv2.IMREAD_COLOR)[:, :, ::-1]
    assert (png == rgb).all()
    # a frame is used once: the next grab needs a newer one
    files2 = cap.capture(after_ns=cap.now_ns(), timeout_s=5.0)
    assert files2.stamp_ns > files.stamp_ns and files2.capture_id != files.capture_id


def test_stale_frames_rejected_then_timeout(tmp_path, spinner):
    cam = SyntheticCamera(stamp_offset_s=-5.0)  # camera stamps 5 s in the past
    node, cap = _capture(tmp_path, "cap2")
    spinner(cam, node)
    t0 = time.monotonic()
    with pytest.raises(CaptureTimeout) as ei:
        cap.grab(cap.now_ns(), timeout_s=1.0)
    assert 0.9 < time.monotonic() - t0 < 3.0
    assert "synced" in str(ei.value)
    assert cap.diagnostics()["counts"]["synced"] > 0  # frames arrived, they were just stale
    # ... but stamps after an old request time are accepted
    fs, _ = cap.grab(cap.now_ns() - int(10e9), timeout_s=3.0)
    assert fs.color_stamp_ns > 0


def test_margin_demands_newer_frames(tmp_path, spinner):
    cam = SyntheticCamera()
    node, cap = _capture(tmp_path, "cap3", margin_s=30.0)
    spinner(cam, node)
    with pytest.raises(CaptureTimeout):
        cap.grab(cap.now_ns(), timeout_s=1.0)


def test_no_topics_times_out_with_diagnostics(tmp_path, spinner):
    node, cap = _capture(tmp_path, "cap4")
    spinner(node)
    with pytest.raises(CaptureTimeout, match="camera_info=NO"):
        cap.grab(cap.now_ns(), timeout_s=0.5)


def test_unaligned_depth_refused_and_nothing_written(tmp_path, spinner):
    cam = SyntheticCamera(depth_size=(W * 2, H * 2))
    node, cap = _capture(tmp_path, "cap5")
    spinner(cam, node)
    # colour/depth stamps are identical so they sync; unaligned sets are skipped until the timeout
    with pytest.raises(CaptureTimeout, match="not aligned"):
        cap.capture(after_ns=cap.now_ns(), timeout_s=1.0)
    assert cap.diagnostics()["counts"]["skipped_unaligned"] > 0
    assert not list((tmp_path / "pointcloud").glob("*"))
    assert not list((tmp_path / "captures").glob("*"))


def test_unaligned_sets_skipped_until_an_aligned_one(tmp_path, spinner):
    # the Orbbec driver publishes raw depth when SW alignment finds no colour frame: mostly unaligned sets
    cam = SyntheticCamera(depth_size=(W * 2, H * 2), aligned_every=5)
    node, cap = _capture(tmp_path, "cap5b")
    spinner(cam, node)
    files = cap.capture(after_ns=cap.now_ns(), timeout_s=5.0)
    man = json.loads(files.manifest_path.read_text())
    assert (man["image"]["width"], man["image"]["height"]) == (W, H)
    assert man["pointcloud"]["point_count"] == int((make_images()[1] > 0).sum())  # the aligned depth
    assert cap.diagnostics()["counts"]["skipped_unaligned"] > 0


def test_unaligned_depth_rejected_by_registration_check():
    # write_capture's own check still refuses an unaligned pair handed to it directly
    rgb, _ = make_images()
    from sensor_msgs.msg import CameraInfo, Image
    c = Image(height=H, width=W, encoding="rgb8", step=W * 3, data=rgb.tobytes())
    d = Image(height=H * 2, width=W * 2, encoding="16UC1", step=W * 4, data=bytes(W * H * 8))
    i = CameraInfo(width=W, height=H, k=K)
    for m in (c, d, i):
        m.header.frame_id = "camera_color_optical_frame"
    with pytest.raises(cloud.CaptureError, match="not aligned"):
        cloud.validate_registration(c, d, i)


def test_float_depth_and_bgr_colour(tmp_path, spinner):
    cam = SyntheticCamera(encoding="bgr8", depth_encoding="32FC1")
    node, cap = _capture(tmp_path, "cap6")
    spinner(cam, node)
    files = cap.capture(after_ns=cap.now_ns(), timeout_s=5.0)
    from box_seam_detection.ros.fake_camera import read_pcd_xyzrgb
    xyz, rgbf = read_pcd_xyzrgb(files.pcd_path)
    rgb, depth = make_images()
    vs, us = np.nonzero(depth > 0)
    np.testing.assert_allclose(xyz[:, 2], depth[vs, us] * 0.001, rtol=1e-6)
    assert (rgbf[0] & 0xFFFFFF) == (int(rgb[vs[0], us[0], 0]) << 16 | int(rgb[vs[0], us[0], 1]) << 8
                                    | int(rgb[vs[0], us[0], 2]))
    man = json.loads(files.manifest_path.read_text())
    assert man["pointcloud"]["source"]["depth_encoding"] == "32FC1"
    assert man["image"]["encoding"] == "bgr8"


def test_driver_extrinsic_from_tf(tmp_path, spinner):
    from geometry_msgs.msg import TransformStamped
    from tf2_ros import StaticTransformBroadcaster
    cam = SyntheticCamera()
    node = Node("cap7")
    cap = SceneCapture(node, output_root=tmp_path, use_tf=True, tf_timeout_s=3.0)
    tfb = StaticTransformBroadcaster(node)
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = "camera_link", "camera_color_optical_frame"
    t.transform.translation.x = 0.0016
    t.transform.rotation.w = 1.0
    tfb.sendTransform(t)
    spinner(cam, node)
    files = cap.capture(after_ns=cap.now_ns(), timeout_s=5.0)
    ext = json.loads(files.manifest_path.read_text())["driver_extrinsic"]
    assert ext["parent_frame"] == "camera_link" and ext["child_frame"] == "camera_color_optical_frame"
    assert ext["translation"][0] == pytest.approx(0.0016) and ext["source"] == "tf_live"
    assert ext["stamp_ns"] == files.stamp_ns


def test_extrinsic_required_fails_closed(tmp_path, spinner):
    cam = SyntheticCamera(frame="some_unlinked_optical_frame")
    node = Node("cap8")
    cap = SceneCapture(node, output_root=tmp_path, use_tf=True, tf_timeout_s=0.3, extrinsic_required=True)
    spinner(cam, node)
    with pytest.raises(cloud.CaptureError, match="driver extrinsic"):
        cap.capture(after_ns=cap.now_ns(), timeout_s=5.0)


# --------------------------------------------------------------------------- capture_burst
def test_burst_returns_n_distinct_consecutive_fresh_frames(tmp_path, spinner):
    cam = SyntheticCamera()
    node, cap = _capture(tmp_path, "cap_b1")
    spinner(cam, node)
    after = cap.now_ns()
    files = cap.capture_burst(3, after_ns=after, timeout_s=5.0)
    assert len(files) == 3
    stamps = [f.stamp_ns for f in files]
    assert stamps[0] > after and stamps == sorted(set(stamps))      # distinct, strictly increasing, fresh
    assert len({f.capture_id for f in files}) == 3
    for f in files:
        assert f.image_path.exists() and f.pcd_path.exists() and f.manifest_path.exists()
        assert json.loads(f.manifest_path.read_text())["image"]["header"]["stamp_ns"] == f.stamp_ns
    t = cap.last_timing
    assert len(t["grab_s"]) == len(t["write_s"]) == 3 and t["total_s"] > 0
    # a following single capture needs a frame newer than the burst's last one
    assert cap.capture(after_ns=cap.now_ns(), timeout_s=5.0).stamp_ns > stamps[-1]


def test_burst_frame_files_equal_the_single_capture_of_the_same_set(tmp_path, spinner):
    cam = SyntheticCamera()
    node, cap = _capture(tmp_path, "cap_b2")
    spinner(cam, node)
    sets = []
    for _ in range(2):          # two distinct grabbed sets, kept for both paths
        sets.append(cap.grab(cap.now_ns(), timeout_s=5.0))
    single = [cap.write_capture(fs, info) for fs, info in sets]
    it = iter(sets)
    cap.grab = lambda after_ns, timeout_s, abort=None: next(it)      # the burst takes exactly these sets
    burst = cap.capture_burst(2, after_ns=0, timeout_s=1.0)
    for a, b in zip(single, burst):
        assert a.image_path.read_bytes() == b.image_path.read_bytes()
        assert a.pcd_path.read_bytes() == b.pcd_path.read_bytes()
        ma, mb = json.loads(a.manifest_path.read_text()), json.loads(b.manifest_path.read_text())
        for m, f in ((ma, a), (mb, b)):
            m.pop("capture_id"), m.pop("created_at_ns")
            m["image"].pop("path"), m["pointcloud"].pop("path")
        assert ma == mb
        assert a.stamp_ns == b.stamp_ns


def test_burst_times_out_and_writes_nothing(tmp_path, spinner):
    cam = SyntheticCamera(stamp_offset_s=-5.0)
    node, cap = _capture(tmp_path, "cap_b3")
    spinner(cam, node)
    with pytest.raises(CaptureTimeout):
        cap.capture_burst(3, after_ns=cap.now_ns(), timeout_s=0.6)
    assert not list((tmp_path / "pointcloud").glob("*"))


def test_burst_abort_raises_capture_aborted(tmp_path, spinner):
    from box_seam_detection.ros.capture import CaptureAborted
    cam = SyntheticCamera()
    node, cap = _capture(tmp_path, "cap_b4")
    spinner(cam, node)
    with pytest.raises(CaptureAborted):
        cap.capture_burst(3, after_ns=cap.now_ns(), timeout_s=5.0, abort=lambda: True)
    assert not list((tmp_path / "pointcloud").glob("*"))


def test_burst_write_failure_fails_closed_and_staged_files_are_removed(tmp_path, spinner, monkeypatch):
    cam = SyntheticCamera()
    node = Node("cap_b5")
    cap = SceneCapture(node, output_root=tmp_path, use_tf=False, staged=True)
    spinner(cam, node)
    real = cloud.write_pcd
    calls = []

    def flaky(path, points):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(path, points)
    monkeypatch.setattr(cloud, "write_pcd", flaky)
    with pytest.raises(OSError, match="disk full"):
        cap.capture_burst(3, after_ns=cap.now_ns(), timeout_s=5.0)
    for sub in ("rgb", "pointcloud", "captures"):
        assert not list((tmp_path / sub).glob("*"))


def test_burst_missing_extrinsic_times_out_like_capture(tmp_path, spinner):
    # node registration needs the extrinsic: without tf the raw set is never usable -> CaptureTimeout
    cam = SyntheticCamera(depth_size=(W * 2, H * 2))
    node, cap = _capture(tmp_path, "cap_b6")
    spinner(cam, node)
    with pytest.raises(CaptureTimeout):
        cap.capture_burst(2, after_ns=cap.now_ns(), timeout_s=0.8)
