"""Blade-tip calibration (side_cut_blade_tip/v1): file round trip, tip transform, the per-frame blade check, the
measurement with the blade as the tip (tip_source / *_tcp / blade_moved / blade_check_unreadable), the probe flags and
record copies, and the calibration label derived from the hand-eye YAML.

The real data is the 2026-11-15 left hold (LOOK left_04_105057, cropped copy in data/left_look_20261115) and the
calibration made from the live frames of that hold (data/blade_tip_left, REPORT in scan_results/.../blade_tip_20261115).
"""
import json
import os
import shutil

import cv2
import numpy as np
import pytest
import yaml

import synth
from side_cut_vision.blade_tip import (SCHEMA, BladeTip, BladeTipError, blade_tip_world, check_blade, find_apex,
                                       load_blade_tip, p_cam_from_pixel, save_blade_tip)
from side_cut_vision.calib import CALIB_OK, CALIB_SEED, calib_label, load_hand_eye
from side_cut_vision.measure import measure
from side_cut_vision.overlay import draw_overlay
from side_cut_vision.probe_node import build_parser
from side_cut_vision.record import load_record
from side_cut_vision.replay import _record_calib_label, replay_record
from side_cut_vision.model import build_arm_model
from test_probe_core import FakeEnv, make_probe, scene, simulate  # noqa: F401  (scene is a fixture)

BT_DIR = os.path.join(synth.DATA, "blade_tip_left")
BT_YAML = os.path.join(BT_DIR, "left_blade_tip.yaml")
CROP_ORIGIN = (804, 336)                      # real_crop_*.png: crop of the 1280x800 frame at this x, y


@pytest.fixture(scope="module")
def bt():
    return load_blade_tip(BT_YAML)


@pytest.fixture(scope="module")
def real():
    rec = load_record(synth.REAL_LOOK)
    arm = build_arm_model(rec.snapshot, "left")
    mask = cv2.imread(os.path.join(synth.REAL_LOOK, "tool_mask.png"), 0) > 0
    return rec, arm, mask


def _meas(real, bt=None, color=None):
    rec, arm, mask = real
    return measure(rec.color_rgb if color is None else color, rec.depth, rec.cam, rec.T_wo, arm,
                   tip_world=rec.tip_world, tool_mask=mask, blade_tip=bt)


# ------------------------------------------------------------------------------------------------ the file
def test_real_calibration_file_loads(bt):
    assert bt.arm == "left" and bt.camera_frame == "wrist_camera_color_optical_frame"
    assert 895 < bt.pixel_uv[0] < 915 and 400 < bt.pixel_uv[1] < 420            # the visible apex, full frame
    assert 0.11 < bt.depth_m < 0.15
    assert bt.p_cam_m[2] == pytest.approx(bt.depth_m)
    assert bt.template.shape == (bt.patch_box[3], bt.patch_box[2]) and bt.mask.shape == bt.template.shape
    assert bt.ref_ncc > 0.9 and len(bt.sha256) == 64
    prov = bt.provenance
    assert prov["ruler"]["standoff_mm"] == 20.0 and prov["hand_eye"]["sha256"]
    assert prov["apex_px"]["stats"]["u"]["sd"] < 3.0


def test_yaml_round_trip(bt, tmp_path):
    p = str(tmp_path / "x" / "rt.yaml")
    save_blade_tip(p, bt)
    b2 = load_blade_tip(p)
    assert yaml.safe_load(open(p))["schema"] == SCHEMA
    assert b2.pixel_uv == pytest.approx(bt.pixel_uv) and b2.depth_m == pytest.approx(bt.depth_m)
    assert np.allclose(b2.p_cam_m, bt.p_cam_m) and b2.patch_box == bt.patch_box
    assert (b2.template == bt.template).all() and (b2.mask == bt.mask).all()
    assert b2.provenance["ruler"] == bt.provenance["ruler"] and b2.ref_ncc == pytest.approx(bt.ref_ncc)
    assert os.path.isfile(str(tmp_path / "x" / "rt_template.png"))


def test_bad_files(tmp_path, bt):
    with pytest.raises(BladeTipError):
        load_blade_tip(str(tmp_path / "missing.yaml"))
    p = tmp_path / "a.yaml"
    p.write_text("schema: something/else\n")
    with pytest.raises(BladeTipError):
        load_blade_tip(str(p))
    good = yaml.safe_load(open(BT_YAML))
    for key, val in (("depth_m", float("nan")), ("p_cam_m", [0.0, 0.0, -0.1]), ("pixel_uv", [1.0])):
        bad = dict(good)
        bad[key] = val
        p.write_text(yaml.safe_dump(bad))
        shutil.copy(os.path.join(BT_DIR, "left_blade_tip_template.png"), tmp_path / "left_blade_tip_template.png")
        shutil.copy(os.path.join(BT_DIR, "left_blade_tip_template_mask.png"), tmp_path / "left_blade_tip_template_mask.png")
        with pytest.raises(BladeTipError):
            load_blade_tip(str(p))
    # a missing template png
    p.write_text(yaml.safe_dump(good))
    os.remove(tmp_path / "left_blade_tip_template.png")
    with pytest.raises(BladeTipError):
        load_blade_tip(str(p))


def test_tip_transform_and_pixel_ray(bt):
    cam = synth.load_camera()
    T = np.eye(4)
    T[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    T[:3, 3] = [0.3, -0.2, 0.5]
    w = blade_tip_world(T, bt)
    assert np.allclose(w, T[:3, :3] @ bt.p_cam_m + T[:3, 3])
    # the apex pixel and depth reproduce p_cam (the file is self consistent) and project back to the pixel
    p = p_cam_from_pixel(cam.from_dict(json.load(open(os.path.join(synth.REAL_LOOK, "camera_info.json")))),
                         (bt.pixel_uv[0] - 480, bt.pixel_uv[1]), bt.depth_m)
    assert p[2] == pytest.approx(bt.depth_m) and np.allclose(p, bt.p_cam_m, atol=2e-4)   # cropped K: same camera point
    full = synth.load_camera()
    uv = full.project(bt.p_cam_m.reshape(1, 3))[0]
    assert np.allclose(uv, bt.pixel_uv, atol=0.05)


# ------------------------------------------------------------------------------------------------ the blade check
def _crop(name):
    return cv2.cvtColor(cv2.imread(os.path.join(BT_DIR, name)), cv2.COLOR_BGR2RGB)


def _expected_in_crop(bt):
    return (bt.pixel_uv[0] - CROP_ORIGIN[0], bt.pixel_uv[1] - CROP_ORIGIN[1])


def test_check_ok_on_a_real_hold_patch(bt):
    c = check_blade(_crop("real_crop_hold.png"), bt, _expected_in_crop(bt))
    assert c["status"] == "ok" and c["ok"] and c["score"] > 0.9 and c["shift_px"] <= 1.0, c


def test_check_real_patch_shifted_is_moved(bt):
    img = _crop("real_crop_hold.png")
    for dx, dy in ((8, 0), (-10, 2), (0, 11), (12, -7)):
        sh = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (img.shape[1], img.shape[0]),
                            borderMode=cv2.BORDER_REPLICATE)
        c = check_blade(sh, bt, _expected_in_crop(bt))
        assert c["status"] == "moved" and not c["ok"], ((dx, dy), c)
        assert (c["dx"], c["dy"]) == (dx, dy)
    # small shifts are within the ok tolerance; 5 px is neither ok nor confidently moved
    sh = cv2.warpAffine(img, np.float32([[1, 0, 3], [0, 1, 0]]), (img.shape[1], img.shape[0]),
                        borderMode=cv2.BORDER_REPLICATE)
    assert check_blade(sh, bt, _expected_in_crop(bt))["status"] == "ok"
    sh = cv2.warpAffine(img, np.float32([[1, 0, 5], [0, 1, 0]]), (img.shape[1], img.shape[0]),
                        borderMode=cv2.BORDER_REPLICATE)
    assert check_blade(sh, bt, _expected_in_crop(bt))["status"] == "unreadable"


def test_check_unreadable_glare_noise_and_home_background(bt):
    img = _crop("real_crop_hold.png")
    ex = _expected_in_crop(bt)
    x, y = int(ex[0]), int(ex[1])
    glare = img.copy()
    glare[y - 25:y + 25, x - 25:x + 40] = np.clip(glare[y - 25:y + 25, x - 25:x + 40].astype(int) * 0.3 + 190, 0, 255)
    white = img.copy()
    white[y - 25:y + 25, x - 25:x + 40] = 235
    noise = img.copy()
    noise[y - 25:y + 25, x - 25:x + 40] = np.random.default_rng(1).integers(0, 255, (50, 65, 3))
    for name, im in (("glare", glare), ("white", white), ("noise", noise)):
        c = check_blade(im, bt, ex)
        assert c["status"] == "unreadable" and not c["ok"], (name, c)
    # the same blade seen on the grey home background: only a weak, shifted match (the thin tip merges with it):
    # not "moved" although the blade did not move
    c = check_blade(_crop("real_crop_home.png"), bt, ex)
    assert c["status"] == "unreadable", c


def test_check_synthetic_patch_ok_moved_unreadable():
    rng = np.random.default_rng(5)
    tmpl = cv2.GaussianBlur(rng.integers(0, 255, (40, 50)).astype(np.uint8), (0, 0), 2.0)
    tmpl = cv2.normalize(tmpl, None, 20, 230, cv2.NORM_MINMAX)
    b = BladeTip("left", "cam", (100.0, 80.0), 0.13, np.array([0.0, 0.0, 0.13]), (80, 60, 50, 40), tmpl, None, 1.0)
    base = np.full((160, 220, 3), 110, np.uint8)

    def put(dx, dy):
        im = base.copy()
        im[60 + dy:100 + dy, 80 + dx:130 + dx] = tmpl[..., None]
        return im
    assert check_blade(put(0, 0), b, (100.0, 80.0))["status"] == "ok"
    assert check_blade(put(2, -1), b, (100.0, 80.0))["status"] == "ok"
    c = check_blade(put(11, 4), b, (100.0, 80.0))
    assert c["status"] == "moved" and (c["dx"], c["dy"]) == (11, 4)
    assert check_blade(base, b, (100.0, 80.0))["status"] == "unreadable"                      # nothing there
    assert check_blade(np.zeros((10, 10), np.uint8), b, (100.0, 80.0))["status"] == "unreadable"   # not an image
    assert check_blade(put(0, 0), b, (float("nan"), 3.0))["status"] == "unreadable"


def test_find_apex_on_a_real_full_frame_is_not_available_without_the_frame():
    # the apex finder needs the full 1280x800 frame: a small crop returns None instead of raising
    assert find_apex(np.zeros((100, 100, 3), np.uint8)) is None


# ------------------------------------------------------------------------------------------------ the measurement
def test_without_a_calibration_nothing_changes(real):
    m = _meas(real)
    d = m.to_dict()
    assert d["tip_source"] == "tcp" and d["blade_check"] is None
    assert d["tip_vs_carton_tcp"] is None and d["tip_vs_seam_tcp"] is None
    assert "blade_moved" not in d["reasons"] and "blade_check_unreadable" not in d["reasons"]
    mm = d["tip_vs_carton"]["measured"]
    assert 10.0 <= mm["standoff_mm"] <= 20.0 and 8.0 <= mm["below_top_edge_mm"] <= 18.0     # the TCP numbers
    assert m.tip_world is None and m.tcp_world is None
    json.dumps(d, allow_nan=False)


def test_with_the_blade_calibration_the_tip_is_the_blade(real, bt):
    rec, arm, mask = real
    m0, m1 = _meas(real), _meas(real, bt)
    d0, d1 = m0.to_dict(), m1.to_dict()
    assert d1["ok"] and d1["tip_source"] == "blade_calib" and d1["blade_check"]["status"] == "ok"
    assert d1["blade_check"]["score"] > 0.7 and d1["blade_check"]["shift_px"] <= 4.0   # the LOOK frame is the first settled one: 3 px
    # the carton measurement itself is unchanged
    assert d1["delta_mm"] == d0["delta_mm"] and d1["delta_yaw_deg"] == d0["delta_yaw_deg"]
    # the TCP-based block is exactly the old tip_vs_carton
    assert d1["tip_vs_carton_tcp"] == d0["tip_vs_carton"]
    assert d1["tip_vs_seam_tcp"] == d0["tip_vs_seam"]
    tc = d1["tip_vs_carton"]["measured"]
    # ruler at the hold: standoff 18.5..21.5 mm (the calibration was solved to 20.0)
    assert tc["standoff_mm"] == pytest.approx(20.0, abs=1.5)
    # height below the face top boundary of the apex at that depth (see REPORT.md: the ruler-implied 12.5 mm is NOT
    # reproduced, the apex is level with the boundary; kept as a regression number of the calibration)
    assert tc["below_top_edge_mm"] == pytest.approx(-0.2, abs=1.5)
    assert d1["tip_vs_carton_tcp"]["measured"]["standoff_mm"] == pytest.approx(12.0, abs=1.0)
    # the overlay tip is the blade apex, the TCP is kept for the grey marker
    assert np.allclose(m1.tip_world, blade_tip_world(rec.T_wo, bt)) and np.allclose(m1.tcp_world, rec.tip_world)
    assert d1["meta"]["blade_tip"]["sha256"] == bt.sha256
    json.dumps(d1, allow_nan=False)


def test_blade_moved_withdraws_the_blade_values(real, bt):
    rec, arm, mask = real
    sh = cv2.warpAffine(rec.color_rgb, np.float32([[1, 0, 11], [0, 1, -4]]), (rec.cam.width, rec.cam.height),
                        borderMode=cv2.BORDER_REPLICATE)
    d = _meas(real, bt, color=sh).to_dict()
    assert "blade_moved" in d["reasons"] and d["blade_check"]["status"] == "moved"
    assert d["tip_vs_carton"] is None and d["tip_vs_seam"] is None and d["meta"]["tip_blocked"] == "blade_moved"
    assert d["tip_source"] == "blade_calib"
    assert d["tip_vs_carton_tcp"] is not None                                  # the TCP numbers stay
    assert d["delta_mm"] is not None


def test_unreadable_blade_check_keeps_the_values_and_flags_info(real, bt):
    rec, arm, mask = real
    x, y = int(bt.pixel_uv[0]) - 480, int(bt.pixel_uv[1])
    g = rec.color_rgb.copy()
    g[y - 28:y + 28, x - 28:x + 45] = 240                                      # glare over the blade
    d = _meas(real, bt, color=g).to_dict()
    assert d["blade_check"]["status"] == "unreadable" and "blade_check_unreadable" in d["reasons"]
    assert "blade_moved" not in d["reasons"] and d["tip_vs_carton"]["measured"]["standoff_mm"] == pytest.approx(20.0, abs=1.5)


def test_overlay_draws_blade_and_tcp(real, bt):
    rec, arm, mask = real
    m = _meas(real, bt)
    ov = draw_overlay(rec.color_rgb, rec.cam, rec.T_wo, arm, m, rec.tip_world, state="REPLAY")
    ov_tcp = draw_overlay(rec.color_rgb, rec.cam, rec.T_wo, arm, _meas(real), rec.tip_world, state="REPLAY")
    assert ov.shape == (600, 960, 3) and (ov != ov_tcp).any()
    yellow = np.array([250, 220, 20])
    sc = 960 / rec.cam.width
    uv = rec.cam.project(bt.p_cam_m.reshape(1, 3))[0] * sc
    px = ov[int(round(uv[1])), int(round(uv[0]))]
    assert np.abs(px.astype(int) - yellow).max() < 60, px                       # the crosshair sits on the apex


# ------------------------------------------------------------------------------------------------ replay / records / probe
def test_replay_uses_a_blade_tip_given_by_file_and_off_switch(real, tmp_path):
    d = replay_record(synth.REAL_LOOK, out_dir=str(tmp_path / "a"), blade_tip_path=BT_YAML)
    assert d["tip_source"] == "blade_calib" and d["blade_check"]["status"] == "ok"
    tc = d["tip_vs_carton"]["measured"]
    assert tc["standoff_mm"] == pytest.approx(20.0, abs=1.5) and tc["below_top_edge_mm"] == pytest.approx(-0.2, abs=1.5)
    d0 = replay_record(synth.REAL_LOOK, out_dir=str(tmp_path / "b"))
    assert d0["tip_source"] == "tcp" and d0["tip_vs_carton_tcp"] is None
    assert d["tip_vs_carton_tcp"] == d0["tip_vs_carton"]
    assert os.path.isfile(tmp_path / "a" / "replay_overlay.png")


def test_a_record_with_blade_tip_yaml_is_replayed_with_it(real, tmp_path):
    dst = tmp_path / "left_01_000000"
    shutil.copytree(synth.REAL_LOOK, dst)
    shutil.copy(BT_YAML, dst / "blade_tip.yaml")
    shutil.copy(os.path.join(BT_DIR, "left_blade_tip_template.png"), dst / "left_blade_tip_template.png")
    shutil.copy(os.path.join(BT_DIR, "left_blade_tip_template_mask.png"), dst / "left_blade_tip_template_mask.png")
    d = replay_record(str(dst), out_dir=str(tmp_path / "out"))
    assert d["tip_source"] == "blade_calib"
    d = replay_record(str(dst), out_dir=str(tmp_path / "out2"), use_blade_tip=False)
    assert d["tip_source"] == "tcp"


def test_parser_flags_default_to_the_urdf_tcp():
    a = build_parser().parse_args(["--camera-domain-id", "1"])
    assert a.left_blade_tip == "" and a.right_blade_tip == ""
    a = build_parser().parse_args(["--camera-domain-id", "1", "--left-blade-tip", "/x/l.yaml", "--right-blade-tip", "/x/r.yaml"])
    assert (a.left_blade_tip, a.right_blade_tip) == ("/x/l.yaml", "/x/r.yaml")


def test_live_frame_and_look_records_carry_the_blade_tip_copy(scene, tmp_path, bt):  # noqa: F811
    # synthetic scene: the blade check is unreadable there, but the files and the replay path are what is tested
    probe, out = make_probe(scene, tmp_path, save_live_frames_s=0.5, save_live_frames_max=2, blade_tip=bt)
    env = FakeEnv(scene.T_wl6, scene.T_wt)
    outs = simulate(probe, env, scene, env.t + 3.0, still_from=env.t + 1.0)
    dirs = []
    for root, ds, _ in os.walk(out):
        if os.path.basename(root) == "live_frames":
            dirs += [os.path.join(root, d) for d in sorted(ds)]
    assert dirs and probe.last_error is None, probe.last_error
    for d in dirs:
        assert {"blade_tip.yaml", "blade_tip_template.png", "blade_tip_template_mask.png"} <= set(os.listdir(d))
        assert load_record(d).blade_tip.sha256
        m = json.load(open(os.path.join(d, "measurement.json")))
        assert m["tip_source"] == "blade_calib" and m["blade_check"] is not None
    assert replay_record(dirs[0], out_dir=str(tmp_path / "re"))["tip_source"] == "blade_calib"
    lines = [json.loads(x) for f in _jsonl(out) for x in open(f)]
    assert lines and all(x["tip_source"] == "blade_calib" for x in lines)


def _jsonl(out):
    found = []
    for root, _, files in os.walk(out):
        found += [os.path.join(root, f) for f in files if f.endswith("_live.jsonl")]
    return found


def test_probe_without_calibration_writes_no_blade_files(scene, tmp_path):  # noqa: F811
    probe, out = make_probe(scene, tmp_path, save_live_frames_s=0.5, save_live_frames_max=1)
    env = FakeEnv(scene.T_wl6, scene.T_wt)
    simulate(probe, env, scene, env.t + 2.0, still_from=env.t + 5.0)
    for root, _, files in os.walk(out):
        assert not [f for f in files if f.startswith("blade_tip")], (root, files)
    for f in _jsonl(out):
        assert all(json.loads(x)["tip_source"] == "tcp" for x in open(f))


# ------------------------------------------------------------------------------------------------ the calibration label
def test_label_is_derived_from_the_yaml(tmp_path):
    he = load_hand_eye(synth.HANDEYE)
    assert he.calib_status == CALIB_OK == "left_handeye_20261013"                # PASS: no status suffix
    assert load_hand_eye(synth.HANDEYE, seed_from_left=True).calib_status == CALIB_SEED
    assert calib_label({"created": "2026-11-11T08:07:49", "status": "WARN"}) == "left_handeye_20261111_WARN"
    assert calib_label({"created": "2026-11-11T08:07:49", "status": "PASS"}, "right") == "right_handeye_20261111"
    assert calib_label({}) == "left_handeye_undated"
    p = tmp_path / "he.yaml"
    d = yaml.safe_load(open(synth.HANDEYE))
    d.update(created="2026-11-11T08:07:49", status="WARN")
    p.write_text(yaml.safe_dump(d))
    assert load_hand_eye(str(p)).calib_status == "left_handeye_20261111_WARN"
    assert load_hand_eye(str(p), arm="right").calib_status == "right_handeye_20261111_WARN"
    assert load_hand_eye(str(p), seed_from_left=True).calib_status == CALIB_SEED


def test_replay_label_comes_from_the_records_calib_yaml(real):
    rec = load_record(synth.REAL_LOOK)
    # the real LOOK was made with the 2026-11-11 trim hand-eye (status WARN), the probe had labelled it 20261013
    assert _record_calib_label(synth.REAL_LOOK, rec) == "left_handeye_20261111_WARN"


# ------------------------------------------------------------------------------------------------ the calibration CLI helpers
def test_select_frames_by_time_snapshot_and_joints(tmp_path):
    from side_cut_vision.blade_tip_calib import select_frames
    ref = tmp_path / "look"
    ref.mkdir()
    (ref / "joint_state.json").write_text(json.dumps({"position": [0.1] * 6}))
    live = tmp_path / "live"
    for name, dq, snap in (("left_01_105000", 0.0, True), ("left_02_105100", 0.001, True), ("left_03_105200", 0.2, True),
                           ("left_04_105300", 0.0, False), ("left_05_115000", 0.0, True)):
        d = live / name
        d.mkdir(parents=True)
        (d / "color.png").write_bytes(b"x")
        (d / "joint_state.json").write_text(json.dumps({"position": [0.1 + dq] * 6}))
        if snap:
            (d / "snapshot.json").write_text("{}")
    got = [os.path.basename(p) for p in select_frames(str(live), str(ref), 0.3, "105000", "105900")]
    assert got == ["left_01_105000", "left_02_105100"]            # 0.2 rad off, no snapshot, outside the time window
    assert len(select_frames(str(live), None, 0.3, None, None)) == 4


def test_depth_solve_lines_on_the_real_look(real, bt):
    from side_cut_vision.blade_tip_calib import _at, _solve, apex_lines
    rec, arm, mask = real
    m = _meas(real)
    uv = (bt.pixel_uv[0] - 480, bt.pixel_uv[1])
    (s0, s1), (b0, b1), zz = apex_lines(rec, arm, m.sideview, uv)
    z = _solve(((s0, s1), zz), 20.0)
    assert z == pytest.approx(bt.depth_m, abs=0.004)               # the LOOK frame gives the same depth as the 74 frames
    assert _at(((s0, s1), zz), z) == pytest.approx(20.0)
    assert _at(((b0, b1), zz), z) == pytest.approx(-0.2, abs=1.5)
    # the standoff falls with depth along the ray (the camera looks at the face), by about one mm per mm
    assert -1.3 < (s1 - s0) / ((zz[1] - zz[0]) * 1000.0) < -0.8
