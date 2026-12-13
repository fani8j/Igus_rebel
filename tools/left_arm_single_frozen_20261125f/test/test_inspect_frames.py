import math
import sys
from pathlib import Path

import numpy as np
import pytest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inspect_frames as fr  # noqa: E402
import left_geometry as lg  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SNAPSHOT = REPO / "scan_results/cleanup_mock_20261110/variants/live.json"


def snapshot():
    return lg.read_snapshot(SNAPSHOT)


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    t = np.eye(4)
    t[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    return t


def moved(points, normal, transform):
    """The same box moved by a 4x4 transform."""
    pts = {k: (transform @ np.append(v, 1.0))[:3] for k, v in points.items()}
    return pts, transform[:3, :3] @ normal


def test_box_frame_is_a_right_handed_frame_on_the_left_edge():
    points, normal = snapshot()
    t = fr.box_frame(points, normal)
    assert np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-12) and np.linalg.det(t[:3, :3]) == pytest.approx(1.0)
    assert np.allclose(t[:3, 2], normal)                                   # z = surface normal
    frame = lg.left_face_frame(points, normal)
    assert np.allclose(t[:3, 3], frame["S"]) and np.allclose(t[:3, 0], frame["along"])
    assert np.allclose(np.cross(t[:3, 2], t[:3, 0]), t[:3, 1])


def test_teach_then_go_on_the_same_snapshot_gives_the_same_pose():
    points, normal = snapshot()
    box = fr.box_frame(points, normal)
    tool = fr.pose_matrix([0.45, -0.05, 0.12], fr.matrix_to_quat(rot_z(37.0)[:3, :3]))
    taught = fr.tool_in_box(box, tool)
    target = fr.target_in_base(fr.box_frame(points, normal), taught)
    assert fr.pose_error(tool, target)[0] < 1e-9 and fr.pose_error(tool, target)[1] < 1e-6


def test_a_translated_and_rotated_box_moves_the_target_with_it():
    points, normal = snapshot()
    box = fr.box_frame(points, normal)
    tool = fr.pose_matrix([0.45, -0.05, 0.12], fr.matrix_to_quat(rot_z(10.0)[:3, :3]))
    taught = fr.tool_in_box(box, tool)
    move = rot_z(8.0)                                   # box rotated +8 deg about the base z axis ...
    move[:3, 3] = [0.012, -0.007, 0.0]                  # ... and shifted
    pts2, n2 = moved(points, normal, move)
    target = fr.target_in_base(fr.box_frame(pts2, n2), taught)
    assert fr.pose_error(move @ tool, target)[0] < 1e-9 and fr.pose_error(move @ tool, target)[1] < 1e-4
    # the tool stayed at the same place relative to the box
    assert np.allclose(fr.tool_in_box(fr.box_frame(pts2, n2), target), taught, atol=1e-9)
    assert fr.pose_error(tool, target)[0] > 5.0        # and it really moved in the base frame


def test_quaternion_roundtrip():
    for deg in (0, 37, 135, 179, -90):
        r = rot_z(deg)[:3, :3]
        assert np.allclose(fr.quat_to_matrix(fr.matrix_to_quat(r)), r, atol=1e-12)


def test_trajectory_refusals():
    names = ["joint1", "joint2", "joint6"]
    cur, goal = dict(zip(names, [0.0, 0.0, 0.0])), dict(zip(names, [0.3, 0.2, 1.0]))
    good = [[0.0, 0.0, 0.0], [0.15, 0.1, 0.5], [0.3, 0.2, 1.0]]
    assert fr.trajectory_refusal(names, good, cur, goal) == ""
    assert "start" in fr.trajectory_refusal(names, [[0.1, 0, 0]] + good[1:], cur, goal)
    assert "end" in fr.trajectory_refusal(names, good[:2] + [[0.3, 0.2, 0.9]], cur, goal)
    assert "jumps" in fr.trajectory_refusal(names, [good[0], [0.0, 0.0, 0.8], [0.3, 0.2, 1.0]], cur, goal, max_step_rad=0.5)
    wind = [[0.0, 0, 0], [0.0, 0, 0.45], [0.0, 0, -0.45], [0.0, 0, 0.45], [0.0, 0, -0.45], [0.0, 0, 0.45], [0.3, 0.2, 1.0]]
    assert "wrist gate" in fr.trajectory_refusal(names, wind, cur, goal, max_step_rad=2.0)
    assert fr.trajectory_refusal(names, good[:1], cur, goal) != ""
    assert fr.trajectory_refusal(names, [[0, 0, float("nan")]] + good[1:], cur, goal) != ""


def test_snapshot_freshness_and_image_saving(tmp_path):
    from types import SimpleNamespace
    import time as _t
    import left_cut as lc
    snap = tmp_path / "s.json"
    snap.write_text("{}")
    now = _t.time()
    assert lc.snapshot_age_refusal(snap, {"acquisition_stamp_ns": int((now - 10) * 1e9)}, 240.0, now) == ""
    assert "old" in lc.snapshot_age_refusal(snap, {"acquisition_stamp_ns": int((now - 300) * 1e9)}, 240.0, now)
    assert lc.snapshot_age_refusal(snap, {}, 240.0, now) != ""
    import os
    os.utime(snap, (now - 1000, now - 1000))                       # fresh stamp, old file
    assert "file" in lc.snapshot_age_refusal(snap, {"acquisition_stamp_ns": int((now - 10) * 1e9)}, 240.0, now)
    rgb = SimpleNamespace(encoding="rgb8", height=2, width=3, step=9, data=bytes(range(18)))
    assert lc.save_image(rgb, tmp_path / "c")[0].endswith(".png") and (tmp_path / "c.png").stat().st_size > 0
    depth = SimpleNamespace(encoding="16UC1", height=2, width=3, step=6, data=np.arange(6, dtype=np.uint16).tobytes())
    files = lc.save_image(depth, tmp_path / "d")
    assert np.array_equal(np.load(files[1]), np.arange(6, dtype=np.uint16).reshape(2, 3))


def test_inspect_parser_and_name_validation(tmp_path):
    import left_cut as lc
    p = lc.build_parser()
    assert p.parse_args(["inspect", "go", "--name", "a"]).inspect_command == "go"
    assert p.parse_args(["home"]).command == "home"
    with pytest.raises(lc.CutError):
        lc.inspect_pose_path(SimpleNamespace(poses_dir=str(tmp_path)), "../x")
