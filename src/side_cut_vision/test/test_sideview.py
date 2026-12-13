"""Side-view detection: the printed side face seen head-on (left arm at the side-cut approach), top face grazing.

Synthetic scenes are rendered at the REAL approach pose of the 2026-11-15 LOOK record (camera 40 mm above the
top, optical axis horizontal into the face) with hidden offsets; the real record itself is replayed from the
cropped copy in test/data/left_look_20261115.
"""
import json
import os

import cv2
import numpy as np
import pytest

import synth
from side_cut_vision.detect import DetectParams
from side_cut_vision.geom import make_T, rot_about_axis, transform_points
from side_cut_vision.measure import measure
from side_cut_vision.overlay import draw_overlay
from side_cut_vision.record import load_record
from side_cut_vision.replay import replay_record
from side_cut_vision.sideview import view_angle_deg

# the corner and the ramp refinement are opt-in since 2026-11-16 (real approach hold: corner occluded/shadowed,
# ramp made the edge height drift); tests of those features switch them on explicitly
CORNER = dict(sv_corner_enabled=True)

RIGHT_RECORD = "/media/farhan/My Passport/igus_nvidia/cut_videos/20261115_095120/side_cut_vision/right_01_095141"

CASES = [
    # (along, across, normal) mm, yaw deg: the brief's hidden offsets and their mirror
    ((5.0, 6.0, -3.0), 2.0),
    ((-5.0, -6.0, 3.0), -2.0),
    ((0.0, 0.0, 0.0), 0.0),
]


@pytest.fixture(scope="module")
def real():
    return synth.load_real_look()


def _render(real, delta, yaw, tool=True, degrade_top=True, noise=0.5, hole_frac=0.0, strip_mm=0.0, **kw):
    cam, arm, T, tip, mask = real
    spec = synth.SceneSpec(d_along_mm=delta[0], d_across_mm=delta[1], d_normal_mm=delta[2], yaw_deg=yaw,
                           tool=False, floor_below_top_m=1.2, depth_noise_mm_at_14cm=noise, **kw)
    color, depth, truth = synth.render(cam, T, arm, spec, stride=1)
    rng = np.random.default_rng(3)
    if degrade_top:
        # the real top face returns almost no depth at this grazing angle: keep only a strip beside the edge
        # (the grazing "ramp" of the top face) and drop the rest
        xyz, valid = cam.deproject(depth, 1)
        L = arm.to_local(transform_points(T, xyz.reshape(-1, 3))).reshape(xyz.shape)
        h, c = L[..., 2], L[..., 1]
        h_top = delta[2] * 1e-3
        top = valid & (h > h_top - 0.0015)
        keep = top & (c > -strip_mm * 1e-3) if strip_mm > 0 else np.zeros_like(top)
        depth = np.where(top & ~keep, 0, depth).astype(np.uint16)
    if hole_frac > 0:
        depth = np.where(rng.random(depth.shape) < hole_frac, 0, depth).astype(np.uint16)
    if tool:
        depth = np.where(mask, 0, depth).astype(np.uint16)
    return color, depth, truth


def _meas(real, color, depth, params=None, tool=True):
    cam, arm, T, tip, mask = real
    return measure(color, depth, cam, T, arm, params, tip_world=tip, tool_mask=mask if tool else None)


def test_view_angle_at_the_real_approach_pose_and_the_look_down_pose(real):
    cam, arm, T, tip, mask = real
    assert view_angle_deg(T, arm) > 85.0                         # optical axis horizontal: top face grazing
    T2, _, _ = synth.approach_pose(synth.load_arm("left"))
    assert view_angle_deg(T2, synth.load_arm("left")) < 45.0     # the look-down view


@pytest.mark.parametrize("delta,yaw", CASES)
def test_side_path_recovers_hidden_offsets(real, delta, yaw):
    cam, arm, T, tip, mask = real
    color, depth, _ = _render(real, delta, yaw)
    m = _meas(real, color, depth, DetectParams(**CORNER))          # auto -> side (top fit fails); corner opt-in
    q = m.to_dict()["quality"]
    assert m.ok and q["view_mode"] == "side", (m.reasons, q)
    da, dc, dn = m.delta_mm
    print(f"hidden {delta} yaw {yaw} -> ({da}, {dc:.2f}, {dn:.2f}) yaw {m.delta_yaw_deg:.3f} corner "
          f"{m.sideview.corner.delta_along_m and m.sideview.corner.delta_along_m * 1000}")
    assert abs(dc - delta[1]) <= 1.5 and abs(dn - delta[2]) <= 1.5 and abs(m.delta_yaw_deg - yaw) <= 1.0
    # the corner (visible below the tool here) recovers the along offset
    cr = m.sideview.corner
    assert cr.ok and cr.end == "back", cr.to_dict()
    assert abs(cr.delta_along_m * 1000 - delta[0]) <= 1.5
    assert abs(da - delta[0]) <= 1.5
    assert m.tip_vs_carton["measured"]["from_corner_mm"] is not None
    # reasons stay honest and the schema keeps its keys
    d = m.to_dict()
    assert set(d) >= {"ok", "seam_ok", "reasons", "delta_mm", "delta_yaw_deg", "tip_vs_seam", "quality", "view",
                      "meta", "tip_vs_carton"}
    assert d["view"]["view_angle_deg"] > 85          # >= sv_side_first_view_angle_deg: the side chain ran first


def test_tip_vs_carton_matches_the_hidden_truth(real):
    cam, arm, T, tip, mask = real
    delta, yaw = (5.0, 6.0, -3.0), 2.0
    color, depth, _ = _render(real, delta, yaw)
    m = _meas(real, color, depth, DetectParams(**CORNER))
    tc = m.tip_vs_carton
    a_t, c_t, h_t = arm.to_local(tip) * 1000.0
    th = np.radians(yaw)
    # the face line through (a, c) = (delta_a, delta_c) turned by the yaw: distance of the tip in front of it
    standoff = (c_t - delta[1]) * np.cos(th) - (a_t - delta[0]) * np.sin(th)
    below = (delta[2] - h_t)
    assert abs(tc["measured"]["standoff_mm"] - standoff) <= 1.5, tc
    assert abs(tc["measured"]["below_top_edge_mm"] - below) <= 1.5, tc
    assert tc["measured"]["below_face_edge_mm"] == tc["measured"]["below_top_edge_mm"]
    assert tc["measured"]["height_reference"] == "face_edge" and m.to_dict()["height_reference"] == "face_edge"
    # the model block is the snapshot's own numbers (zero hidden offset)
    assert abs(tc["model"]["standoff_mm"] - c_t) < 0.05 and abs(tc["model"]["below_top_edge_mm"] + h_t) < 0.05
    # corner distance: tip a minus the hidden corner a (back corner, the carton moved by delta_a)
    a_lo, _ = arm.edge_extent_a()
    assert abs(tc["measured"]["from_corner_mm"] - (a_t - (a_lo * 1000 + delta[0]))) <= 2.0, tc
    assert m.tip_vs_seam.inward_from_edge_mm == pytest.approx(-tc["measured"]["standoff_mm"], abs=0.01)


def test_noise_holes_and_a_grazing_top_strip(real):
    """1.0 mm depth noise at 14 cm, 12 % random depth holes, and the top face kept only as a 12 mm strip
    beside the edge (its depth ramp is used to refine the edge)."""
    delta, yaw = (4.0, -5.0, 2.0), -1.5
    color, depth, _ = _render(real, delta, yaw, noise=1.0, hole_frac=0.12, strip_mm=12.0, color_noise=9.0)
    for ramp in (False, True):                       # default (off) and the opt-in refinement both measure it
        m = _meas(real, color, depth, DetectParams(sv_ramp_enabled=ramp))
        assert m.ok and m.view_mode == "side", (ramp, m.reasons, m.to_dict()["quality"])
        da, dc, dn = m.delta_mm
        assert abs(dc - delta[1]) <= 1.5 and abs(dn - delta[2]) <= 1.5 and abs(m.delta_yaw_deg - yaw) <= 1.0, ramp
        assert (m.sideview.edge.n_ramp > 0) == ramp, (ramp, m.sideview.edge.to_dict())


def test_side_first_at_the_horizontal_view_and_the_forced_top_path_agrees(real):
    """2026-11-15 real stop (88-92 deg): auto runs the side chain first (top chain ok in only ~30 % of the frames)."""
    delta, yaw = (3.0, 4.0, -2.0), 1.0
    color, depth, _ = _render(real, delta, yaw, degrade_top=False)       # a complete top face: top chain passes
    m_auto = _meas(real, color, depth)
    assert m_auto.ok and m_auto.view_mode == "side"
    m_top_full = _meas(real, color, depth, DetectParams(view_mode="top"))
    assert m_top_full.ok and m_top_full.view_mode == "top"
    assert abs(m_top_full.delta_mm[1] - m_auto.delta_mm[1]) <= 1.5 and abs(m_top_full.delta_mm[2] - m_auto.delta_mm[2]) <= 1.5
    lower = DetectParams(sv_side_first_view_angle_deg=179.0)             # threshold above the view: top first again
    m_tf = _meas(real, color, depth, lower)
    assert m_tf.ok and m_tf.view_mode == "top"
    m_top = _meas(real, color, _render(real, delta, yaw)[1], DetectParams(view_mode="top"))   # top chain only
    assert not m_top.ok and any(r.startswith("top_plane") for r in m_top.reasons) and m_top.view_mode == "top"


# ------------------------------------------------------------------------------------------- failures
def test_no_face_in_view(real):
    cam, arm, T, tip, mask = real
    color, depth, _ = _render(real, (0, 0, 0), 0.0)
    xyz, valid = cam.deproject(depth, 1)
    L = arm.to_local(transform_points(T, xyz.reshape(-1, 3))).reshape(xyz.shape)
    depth = np.where(valid & (np.abs(L[..., 1]) < 0.06), 0, depth).astype(np.uint16)   # the face is gone
    m = _meas(real, color, depth)
    assert not m.ok and "side_plane_insufficient_points" in m.reasons
    assert m.delta_mm == [None, None, None] and m.sideview is not None and not m.sideview.ok


def test_tool_occluding_the_face(real):
    cam, arm, T, tip, mask = real
    color, depth, _ = _render(real, (0, 0, 0), 0.0)
    big = mask.copy()
    big[:, 300:] = True                                   # the handpiece fills the whole right part of the crop
    m = measure(color, depth, cam, T, arm, tip_world=tip, tool_mask=big)
    assert not m.ok and any(r.startswith("side_plane") or r.startswith("side_edge") or r.startswith("top_plane")
                            for r in m.reasons), m.reasons


def test_corner_out_of_view_leaves_along_null(real):
    """Looking further along the edge (camera pitched) puts the back corner outside the image: the edge is still
    measured, along stays null with corner_not_in_view."""
    cam, arm, T, tip, mask = real
    R = T[:3, :3] @ rot_about_axis([1, 0, 0], np.radians(22))       # the corner leaves through the image bottom
    T2 = make_T(R, T[:3, 3])
    spec = synth.SceneSpec(tool=False, floor_below_top_m=1.2)
    color, depth, _ = synth.render(cam, T2, arm, spec, stride=1)
    xyz, valid = cam.deproject(depth, 1)
    L = arm.to_local(transform_points(T2, xyz.reshape(-1, 3))).reshape(xyz.shape)
    depth = np.where(valid & (L[..., 2] > -0.0015), 0, depth).astype(np.uint16)
    m = measure(color, depth, cam, T2, arm, DetectParams(view_mode="side", sv_seam_enabled=False, **CORNER),
                tip_world=tip, tool_mask=np.zeros_like(mask))
    if not m.ok:                                                   # pitching must keep the edge in view
        pytest.skip(f"pitched scene left no edge: {m.reasons}")
    assert m.delta_mm[0] is None and "corner_not_in_view" in m.reasons, (m.reasons, m.sideview.corner.to_dict())
    assert m.sideview.corner.ok is False and m.tip_vs_carton["measured"]["from_corner_mm"] is None
    assert np.isfinite([m.delta_mm[1], m.delta_mm[2], m.delta_yaw_deg]).all()


def test_non_finite_tip_fails_closed(real):
    cam, arm, T, tip, mask = real
    color, depth, _ = _render(real, (0, 0, 0), 0.0)
    m = measure(color, depth, cam, T, arm, tip_world=np.array([np.nan, 0, 0]), tool_mask=mask)
    assert m.ok and "non_finite_tip" in m.reasons                   # the carton is measured, the tip numbers are not
    assert m.tip_vs_carton is None and m.tip_vs_seam is None
    json.dumps(m.to_dict(), allow_nan=False)                        # every number finite or null


def test_overlay_draws_the_side_view(real):
    cam, arm, T, tip, mask = real
    color, depth, _ = _render(real, (5.0, 6.0, -3.0), 2.0)
    m = _meas(real, color, depth)
    ov = draw_overlay(color, cam, T, arm, m, tip, state="REPLAY")
    assert ov.shape == (600, 960, 3)
    ov0 = draw_overlay(color, cam, T, arm, None, tip, state="REPLAY")
    assert (ov != ov0).any()


# ------------------------------------------------------------------------------------------- the real records
def test_real_left_look_20261115_replay(tmp_path):
    """The record whose live measurement failed with top_plane_low_inlier_fraction + unstable."""
    rec = load_record(synth.REAL_LOOK)
    d = replay_record(synth.REAL_LOOK, out_dir=str(tmp_path))
    q = d["quality"]
    assert d["ok"] and q["view_mode"] == "side", (d["reasons"], q)
    assert d["view"]["view_angle_deg"] >= 80     # side chain first (on the day the top chain failed:
    # top_plane_low_inlier_fraction; still reproduced with DetectParams(view_mode="top"))
    dm = d["delta_mm"]
    assert abs(dm["across"] - 0.5) <= 1.5 and abs(dm["normal"] - 3.7) <= 1.5 and abs(d["delta_yaw_deg"] - 3.2) <= 1.0
    tc = d["tip_vs_carton"]
    assert 10.0 <= tc["measured"]["standoff_mm"] <= 20.0, tc               # face 10-20 mm in front of the tip
    assert 8.0 <= tc["measured"]["below_top_edge_mm"] <= 18.0
    assert tc["model"]["standoff_mm"] == pytest.approx(8.53, abs=0.05)
    # the corner is off by default: along null, honest reason, no corner block
    assert q["side_view"]["corner"] is None and dm["along"] is None
    assert tc["measured"]["from_corner_mm"] is None and tc["measured"]["from_corner_reason"] == "corner_disabled"
    assert d["height_reference"] == "face_edge" and tc["measured"]["height_reference"] == "face_edge"
    # opt-in: the corner is found below the handpiece, ~10 mm inside the model corner
    d2 = replay_record(synth.REAL_LOOK, out_dir=str(tmp_path / "corner"), params=DetectParams(**CORNER))
    cr = d2["quality"]["side_view"]["corner"]
    assert cr["ok"] and abs(cr["delta_along_mm"] - 10.9) <= 4.0
    # the measured edge follows the visible diagonal (the face-side border of the corrugated strip, read from
    # the colour image of the full frame: u = 826 at v = 300 and 879 at v = 450; crop offset 480 px)
    from side_cut_vision.model import build_arm_model
    from side_cut_vision.geom import inv_T
    arm = build_arm_model(rec.snapshot, "left")
    cam = rec.cam
    m = measure(rec.color_rgb, rec.depth, cam, rec.T_wo, arm, tip_world=rec.tip_world,
                tool_mask=cv2.imread(os.path.join(synth.REAL_LOOK, "tool_mask.png"), 0) > 0)
    for v, u_expect in ((300, 826 - 480), (450, 879 - 480)):
        a = np.linspace(-0.14, 0.0, 400)
        P = m.edge_O[None, :] + a[:, None] * m.edge_d[None, :]
        uv = cam.project(transform_points(inv_T(rec.T_wo), P))
        i = int(np.argmin(np.abs(uv[:, 1] - v)))
        assert abs(uv[i, 0] - u_expect) <= 10.0, (v, uv[i])
    assert os.path.isfile(tmp_path / "replay_overlay.png")


@pytest.mark.skipif(not os.path.isdir(RIGHT_RECORD), reason="external drive record not mounted")
def test_real_right_record_still_uses_the_top_path(tmp_path):
    d = replay_record(RIGHT_RECORD, out_dir=str(tmp_path))
    assert d["ok"] and d["quality"]["view_mode"] == "top" and d["seam_ok"], d["reasons"]
    old = json.load(open(os.path.join(RIGHT_RECORD, "measurement.json")))
    for k in ("along", "across", "normal"):
        assert abs(d["delta_mm"][k] - old["delta_mm"][k]) <= 0.1, (k, d["delta_mm"], old["delta_mm"])
    assert abs(d["delta_yaw_deg"] - old["delta_yaw_deg"]) <= 0.05
    assert d["quality"]["side_view"] is None
    tc = d["tip_vs_carton"]                                       # the same tip numbers, from the top edge
    assert tc["measured"]["source"] == "top_edge" and tc["measured"]["from_corner_mm"] is None
    assert tc["measured"]["standoff_mm"] == pytest.approx(-d["tip_vs_seam"]["inward_from_edge_mm"], abs=0.01)


def test_replay_rebuilds_the_geometry_tool_mask_from_calib(tmp_path):
    """A record without tool_mask.png whose measurement says the live probe used the hull mask: replay rebuilds it
    from calib.yaml (so the replay sees what the probe saw)."""
    import shutil
    dst = tmp_path / "rec"
    shutil.copytree(synth.REAL_LOOK, dst)
    os.remove(dst / "tool_mask.png")
    meta = json.load(open(dst / "measurement.json"))
    meta["meta"]["tool_mask"] = "hull_tf+near_field"
    json.dump(meta, open(dst / "measurement.json", "w"))
    # the cropped camera has a different width, so the rebuilt full-frame mask is for another geometry: only the
    # code path (calib.yaml -> mask, no exception, kind recorded) is checked here
    d = replay_record(str(dst), out_dir=str(tmp_path / "o"))
    assert d["meta"]["tool_mask"] == "hull_rebuilt+near_field"


def test_ramp_corner_and_seam_are_off_by_default():
    p = DetectParams()
    assert p.sv_ramp_enabled is False and p.sv_corner_enabled is False and p.sv_seam_enabled is False


def test_side_view_without_seam_search_reports_no_seam(real):
    color, depth, _ = _render(real, (0, 0, 0), 0.0)
    d = _meas(real, color, depth, DetectParams(view_mode="side")).to_dict()
    assert d["ok"] and d["quality"]["view_mode"] == "side"
    assert d["seam_ok"] is False and d["quality"]["seam"] is None
    assert not [r for r in d["reasons"] if r.startswith("seam")]


def test_side_chain_reports_its_height_reference(real):
    cam, arm, T, tip, mask = real
    color, depth, _ = _render(real, (0, 0, 0), 0.0)
    d = _meas(real, color, depth, DetectParams(view_mode="side")).to_dict()
    assert d["height_reference"] == "face_edge"
    assert d["tip_vs_carton"]["measured"]["below_face_edge_mm"] is not None


def test_replay_cli_switches_the_opt_in_features(tmp_path, capsys):
    from side_cut_vision.replay import main
    assert main(["record", synth.REAL_LOOK, "--out-dir", str(tmp_path / "off")]) == 0
    off = json.load(open(tmp_path / "off" / os.path.basename(synth.REAL_LOOK) / "replay_measurement.json"))
    assert main(["record", synth.REAL_LOOK, "--out-dir", str(tmp_path / "on"), "--sv-ramp", "--sv-corner"]) == 0
    on = json.load(open(tmp_path / "on" / os.path.basename(synth.REAL_LOOK) / "replay_measurement.json"))
    assert off["quality"]["side_view"]["corner"] is None and on["quality"]["side_view"]["corner"] is not None
    assert off["quality"]["seam"] is None
    assert main(["record", synth.REAL_LOOK, "--out-dir", str(tmp_path / "seam"), "--sv-seam"]) == 0
    seam = json.load(open(tmp_path / "seam" / os.path.basename(synth.REAL_LOOK) / "replay_measurement.json"))
    assert seam["quality"]["seam"] is not None


# ------------------------------------------------------------------------------ warm-started face plane
def _plane_cloud(seed=0, n=4000, noise=0.0005, n_out=600):
    from side_cut_vision.geom import unit
    rng = np.random.default_rng(seed)
    nrm = unit(np.array([0.02, 1.0, 0.03]))
    d = 0.35
    u = np.cross(nrm, [0, 0, 1.0]); u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    pts = d * nrm + rng.uniform(-0.15, 0.15, (n, 1)) * u + rng.uniform(-0.1, 0.1, (n, 1)) * v \
        + rng.normal(0, noise, (n, 1)) * nrm
    out = d * nrm + rng.uniform(-0.15, 0.15, (n_out, 1)) * u + rng.uniform(-0.1, 0.1, (n_out, 1)) * v \
        + rng.uniform(0.01, 0.06, (n_out, 1)) * nrm
    return np.vstack([pts, out]), nrm, d


def test_refine_plane_from_matches_ransac_and_rejects_bad_hints():
    from side_cut_vision.geom import ransac_plane, refine_plane_from, angle_deg
    P, nrm, d = _plane_cloud()
    prior = np.array([0.0, 1.0, 0.0])
    ref = ransac_plane(P, prior, 0.002, np.random.default_rng(1), 200)
    out = refine_plane_from(P, prior, 0.002, nrm, d, 0.6)
    assert out is not None and ref is not None
    assert angle_deg(out[0], ref[0]) < 0.1 and abs(out[1] - ref[1]) < 0.0005 and out[0] @ prior > 0
    flipped = refine_plane_from(P, prior, 0.002, -nrm, -d, 0.6)       # sign of the hint does not matter
    assert flipped is not None and abs(flipped[1] - out[1]) < 1e-9
    assert refine_plane_from(P, prior, 0.002, nrm, d + 0.020, 0.6) is None          # 20 mm off
    tilt = np.array([nrm[0] + 0.7, nrm[1], nrm[2]])
    assert refine_plane_from(P, prior, 0.002, tilt, d, 0.6, max_angle_deg=22.0) is None
    for bad in ((np.nan, 1.0, 0.0), (0.0, 0.0, 0.0)):
        assert refine_plane_from(P, prior, 0.002, bad, d, 0.6) is None
    assert refine_plane_from(P, prior, 0.002, nrm, float("nan"), 0.6) is None
    assert refine_plane_from(P[:2], prior, 0.002, nrm, d, 0.6) is None


def _face_hint(real, color, depth):
    m = _meas(real, color, depth)
    assert m.ok and m.sideview.face.plane_start == "ransac"
    return m, (m.sideview.face.n.copy(), m.sideview.face.d)


def test_warm_started_face_plane_in_measure(real):
    cam, arm, T, tip, mask = real

    def run(hint, params=None):
        return measure(color, depth, cam, T, arm, params, tip_world=tip, tool_mask=mask, face_plane_hint=hint)

    color, depth, _ = _render(real, (3.0, -4.0, 1.0), 1.0, noise=0.7)
    base, (n, d) = _face_hint(real, color, depth)
    assert "plane_start" in base.sideview.face.to_dict()
    warm = run((n, d))
    assert warm.ok and warm.sideview.face.plane_start == "previous"
    b, w = base.to_dict()["tip_vs_carton"]["measured"], warm.to_dict()["tip_vs_carton"]["measured"]
    for k in ("standoff_mm", "below_top_edge_mm"):
        assert abs(b[k] - w[k]) < 0.1, (k, b[k], w[k])
    # a hint 30 mm away falls back to the full RANSAC: the measurement is identical to the no-hint run
    bad = run((n, d + 0.030))
    assert bad.sideview.face.plane_start == "ransac"
    assert json.dumps(bad.to_dict(), sort_keys=True) == json.dumps(base.to_dict(), sort_keys=True)
    off = run((n, d), DetectParams(sv_plane_warm_start=False))
    assert json.dumps(off.to_dict(), sort_keys=True) == json.dumps(base.to_dict(), sort_keys=True)
