"""Tape close-up views, scene gate, per-view alignment, 'before' required, recording auto-link, padding.  No ROS needed."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

import capture as C
import cin_checks as chk
import cin_events
import cin_geometry as g
import cin_io_stub  # noqa: F401  (installs a cin_io stand-in when rclpy is not importable)
from conftest import LEFT_CALIB, SNAPSHOTS

K, SIZE = g.DEFAULT_K, g.DEFAULT_SIZE


box_ = g.load_snapshot(SNAPSHOTS[0])


@pytest.fixture
def box():
    return g.load_snapshot(SNAPSHOTS[0])


# ------------------------------------------------------------------------------------------------ tape views: geometry
@pytest.mark.parametrize("arm", ["left", "right"])
def test_tape_views_are_centred_on_the_crossing(box, arm):
    f = g.face_geometry(box, arm)
    full = g.face_view(box, arm)
    front, top = g.tape_views(box, arm)
    assert [v.name for v in (front, top)] == [f"{arm}_face_tape_front", f"{arm}_face_tape_top"]
    crossing_mm = float((f.crossing - f.back) @ f.along) * 1000
    for v, kind, tilts in ((front, "tape_front", (0.0, 10.0, 20.0)), (top, "tape_top", (40.0, 50.0, 60.0))):
        assert v.line == f"{arm}_face" == full.line and v.kind == "face"          # the SAME truth line as the full face view
        assert v.extra["close_up"] == kind and v.tilts_deg == tilts
        assert v.line_len_mm == pytest.approx(full.line_len_mm) and v.arm == arm
        assert sum(v.span_mm) / 2 == pytest.approx(crossing_mm, abs=1e-6)         # mm from the BACK end, centred on the crossing
        assert v.span_mm[1] - v.span_mm[0] == pytest.approx(120.0, abs=1e-6)
        s = (v.line_pts - f.back) @ f.along * 1000                                # line_pts = that stretch of the top edge
        assert s.min() == pytest.approx(v.span_mm[0], abs=1e-6) and s.max() == pytest.approx(v.span_mm[1], abs=1e-6)
        along_roi = (v.roi - f.back) @ f.along * 1000
        assert along_roi.min() == pytest.approx(v.span_mm[0], abs=1e-6) and along_roi.max() == pytest.approx(v.span_mm[1], abs=1e-6)
        h = (v.roi - v.roi[0]) @ f.up * 1000
        assert h.min() == pytest.approx(-40.0, abs=1e-6) and h.max() == pytest.approx(0.0, abs=1e-6)   # 40 mm band below the edge
        assert np.allclose(g._face_up(v), f.up)                                    # candidate generation relies on roi[0] - roi[-1]
        assert v.to_meta()["extra"]["close_up"] == kind
    inward = (top.roi - f.crossing) @ f.outward * 1000
    assert inward.min() == pytest.approx(-30.0, abs=1e-6)                         # tape_top: 30 mm of the TOP surface inward from the edge
    assert ((front.roi - f.crossing) @ f.outward * 1000).min() == pytest.approx(0.0, abs=1e-6)


def test_tape_span_is_clamped_to_the_edge(box):
    d = json.loads(json.dumps(box.raw))
    f = g.face_geometry(box, "left")
    d["seam_start"] = {k: float(v) for k, v in zip("xyz", f.back + f.along * 0.03)}       # crossing 30 mm from the back end
    b2 = g.parse_snapshot(d)
    front, _ = g.tape_views(b2, "left")
    assert front.span_mm[0] == 0.0 and front.span_mm[1] == pytest.approx(90.0, abs=0.5)


def test_plan_views_puts_the_tape_views_after_the_face_view_and_keeps_the_rest(box):
    names = [v.name for v in g.plan_views(box, "left", K, None, SIZE)]
    assert names[:3] == ["left_face", "left_face_tape_front", "left_face_tape_top"] and names[3].startswith("left_top_seam_")
    sel, unk = C.select_views(g.plan_views(box, "right", K, None, SIZE), "right_face_tape_top")
    assert [v.name for v in sel] == ["right_face_tape_top"] and not unk
    assert g.face_view(box, "left").extra == {} and g.view_names_for(["left"]) == ["left_face", "left_top_seam_1", "left_top_seam_2"]


def test_tape_candidates_stay_in_the_knife_free_zone(box):
    for v in g.tape_views(box, "left") + g.tape_views(box, "right"):
        cands = g.generate_candidates(v, K, None, SIZE, 0.20, knife_free_only=True, min_dist_m=g.CLOSE_UP_MIN_DIST_M)
        assert cands, v.name
        for c in cands:
            assert c.zone == "knife_free" and c.knife_free and c.dist_m >= 0.15 - 1e-9
            pix, _ = g.project(c.T_world_cam, v.roi, K, None, SIZE)
            assert pix[:, 0].max() <= 0.70 * 1280 + 1e-6


def test_no_full_zone_fallback_when_knife_free_is_impossible(box):
    v = g.tape_views(box, "left")[0]
    for f in range(1000, 2600, 50):                       # a focal length where the ROI needs more than the knife-free 60 % of the width
        Kn = np.array([[float(f), 0, 640], [0, float(f), 400], [0, 0, 1]])
        full = g.generate_candidates(v, Kn, None, SIZE, 0.20, dist_offsets=(0.0,), rolls=(0.0,))
        if full and all(c.zone == "full" for c in full):
            assert g.generate_candidates(v, Kn, None, SIZE, 0.20, dist_offsets=(0.0,), rolls=(0.0,), knife_free_only=True) == []
            return
    pytest.fail("no focal length found that fits the ROI only in the full zone")


class _IK:
    def __init__(self):
        self.calls = 0

    def compute_ik(self, arm, T6, q_ref):
        self.calls += 1
        return np.zeros(6)

    def state_valid(self, arm, q):
        return True, None


def test_solve_view_skips_a_tape_view_without_knife_free_candidate(box, monkeypatch):
    full_only = g.Candidate(np.eye(4), 0.0, 0.2, 0.0, 1, True, 0.0, "full")
    seen = []

    def fake(v, K_, D, size, dist_m=0.28, **kw):
        seen.append(dict(kw, dist_m=dist_m))
        return [] if kw.get("knife_free_only") else [full_only]
    monkeypatch.setattr(g, "generate_candidates", fake)
    run = C.Run(SimpleNamespace(box_id="b", stage="before", out="/x", execute=False, distance=0.28, tape_distance=0.20))
    run.io = _IK()
    mount = g.load_mount(LEFT_CALIB)
    tape = g.tape_views(box, "left")[0]
    c, why = run.solve_view("left", tape, mount, K, None, SIZE, np.zeros(6))
    assert c is None and "knife-free" in why and run.io.calls == 0               # never IK-tried, never the "full" zone
    assert all(s["knife_free_only"] and s["dist_m"] == 0.20 and s["min_dist_m"] == 0.15 for s in seen)
    c, why = run.solve_view("left", g.face_view(box, "left"), mount, K, None, SIZE, np.zeros(6))      # the normal face view still uses "full"
    assert c is full_only


def test_partial_face_views_are_never_used_for_tape_views(box):
    assert all(g.partial_face_views(v) == [] for v in g.tape_views(box, "left"))
    assert g.partial_face_views(g.face_view(box, "left"))


def test_tape_distance_arg(box):
    a = C.build_parser().parse_args(["--stage", "before", "--box-id", "b"])
    assert a.tape_distance == 0.17 and a.allow_no_before is False and a.recordings_root == "/media/farhan/My Passport/igus_nvidia/cut_videos"
    ok = SimpleNamespace(home_tol=0.05, box_padding=0.01, distance=0.28, roi_depth=0.05, scale=0.1, tape_distance=0.20)
    assert chk.validate_args(ok) == []
    for bad in (0.14, 0.0, float("nan"), 0.7):
        assert chk.validate_args(SimpleNamespace(**{**vars(ok), "tape_distance": bad}))
    assert chk.validate_args(SimpleNamespace(**{**vars(ok), "tape_distance": 0.15})) == []
    nt = SimpleNamespace(**{k: v for k, v in vars(ok).items() if k != "tape_distance"})     # observer.py has no tape distance
    assert chk.validate_args(nt) == []


# ------------------------------------------------------------------------------------------------ padding
def test_padding_when_tape_views_are_selected(box):
    views = g.plan_views(box, "left", K, None, SIZE)
    tape = [v.extra for v in views if v.name.endswith("tape_front")]
    other = [v.extra for v in views if v.name in ("left_face", "left_top_seam_1")]
    assert chk.effective_box_padding(0.01, tape) == 0.025
    assert chk.effective_box_padding(0.01, other + tape) == 0.025
    assert chk.effective_box_padding(0.04, tape) == 0.04                           # never lowered
    assert chk.effective_box_padding(0.01, other) == 0.01 and chk.effective_box_padding(0.0, []) == 0.0


# ------------------------------------------------------------------------------------------------ synthetic scene camera
def scene_camera(box, height=0.9):
    c = box.centre + box.normal * height
    T = g.look_at(c, box.centre, np.array([1.0, 0.0, 0.0]))
    return T


def render_depth(box, T, Kc, D, size=(640, 400), shift=(0.0, 0.0), hand=None, floor_below=0.30):
    """uint16 mm z-depth of a carton (top = the snapshot plane) on a floor, seen from T.  shift (mm along the top rectangle's x / y axes) moves
    the REAL carton; hand = (u0, u1, v0, v1, metres closer to the camera)."""
    import cv2
    W, H = size
    p, n = box.pts, box.normal
    ux = g.unit(g._proj((p["back_right"] - p["back_left"]) + (p["front_right"] - p["front_left"]), n))
    uy = g.unit(np.cross(n, ux))
    hw = (np.linalg.norm(p["back_right"] - p["back_left"]) + np.linalg.norm(p["front_right"] - p["front_left"])) / 4
    hd = (np.linalg.norm(p["front_left"] - p["back_left"]) + np.linalg.norm(p["front_right"] - p["back_right"])) / 4
    centre = box.centre + ux * shift[0] / 1000 + uy * shift[1] / 1000
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    pts = np.stack([us.ravel(), vs.ravel()], 1).astype(np.float64).reshape(-1, 1, 2)
    nrm = cv2.undistortPoints(pts, Kc, D).reshape(-1, 2)
    d_w = np.column_stack([nrm, np.ones(len(nrm))]) @ T[:3, :3].T
    t_top = float((centre - T[:3, 3]) @ n) / (d_w @ n)
    hit = T[:3, 3] + d_w * t_top[:, None]
    on = (np.abs((hit - centre) @ ux) <= hw) & (np.abs((hit - centre) @ uy) <= hd)
    t_floor = float((centre - n * floor_below - T[:3, 3]) @ n) / (d_w @ n)
    z = np.where(on, t_top, t_floor).reshape(H, W)
    if hand:
        u0, u1, v0, v1, dz = hand
        z[v0:v1, u0:u1] = (t_top.reshape(H, W) - dz)[v0:v1, u0:u1]
    return np.round(z * 1000).astype(np.uint16)


KS = np.array([[520.0, 0, 320.0], [0, 520.0, 200.0], [0, 0, 1.0]])
D8 = np.array([0.05, -0.03, 0.0005, 0.0003, 0.002, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("D", [np.zeros(5), D8])
def test_scene_gate_passes_when_the_carton_is_where_the_snapshot_says(box, D):
    T = scene_camera(box)
    r = g.carton_scene_check(box, T, KS, D, render_depth(box, T, KS, D))
    assert r["status"] == "passed" and r["frac_within_tol"] > 0.99 and r["frac_closer"] == 0.0 and r["n_valid"] > 5000
    assert abs(r["median_dev_mm"]) < 3


def test_scene_gate_fails_when_the_carton_moved():
    T = scene_camera(box_)
    D = np.zeros(5)
    for shift in ((0.0, 60.0), (50.0, 50.0), (-50.0, -50.0)):          # 60 mm along the short axis, 70 mm diagonal
        r = g.carton_scene_check(box_, T, KS, D, render_depth(box_, T, KS, D, shift=shift))
        assert r["status"] == "failed" and r["frac_within_tol"] < 0.85 and "within" in r["reason"], shift
    r = g.carton_scene_check(box_, T, KS, D, render_depth(box_, T, KS, D, shift=(10.0, 10.0)))
    assert r["status"] == "passed"                                     # small shifts are tolerated


@pytest.mark.parametrize("shift", [(40.0, 0.0), (-40.0, 0.0), (0.0, 40.0), (0.0, -40.0)])
def test_edge_ring_catches_a_40_mm_shift_along_each_axis(box, shift):
    T = scene_camera(box)
    D = np.zeros(5)
    r = g.carton_scene_check(box, T, KS, D, render_depth(box, T, KS, D, shift=shift))
    assert r["status"] == "failed" and "band outside" in r["reason"], r
    assert any(not v["ok"] for v in r["edge_rings"].values()) and r["frac_within_tol"] > 0.85        # the inside rules alone pass


def test_unshifted_carton_passes_with_ring_numbers(box):
    T = scene_camera(box)
    r = g.carton_scene_check(box, T, KS, np.zeros(5), render_depth(box, T, KS, np.zeros(5)))
    assert r["status"] == "passed" and set(r["edge_rings"]) == {"back", "right", "front", "left"}
    assert all(v["judged"] and v["ok"] and v["frac_on_plane"] < 0.05 for v in r["edge_rings"].values())


def test_ring_with_too_few_valid_pixels_is_not_judged(box):
    T = scene_camera(box)
    D = np.zeros(5)
    depth = render_depth(box, T, KS, D, shift=(0.0, 40.0))
    # blank the depth outside the carton polygon: every ring has no valid pixel -> not judged, nothing fails on rings
    import cv2
    mask = np.zeros(depth.shape, np.uint8)
    pix, _ = g.project(T, g.inset_top_corners(box), KS, D)
    cv2.fillPoly(mask, [np.round(pix).astype(np.int32).reshape(-1, 1, 2)], 1)
    d2 = np.where(mask > 0, render_depth(box, T, KS, D), 0).astype(np.uint16)
    r = g.carton_scene_check(box, T, KS, D, d2)
    assert all(not v["judged"] and v["ok"] and "not judged" in v["note"] for v in r["edge_rings"].values()) and r["status"] == "passed"


def test_smallest_failing_shift_is_reported(box):
    T = scene_camera(box)
    D = np.zeros(5)
    for axis in (0, 1):
        for sign in (1, -1):
            first = next(m for m in range(5, 41) if g.carton_scene_check(
                box, T, KS, D, render_depth(box, T, KS, D, shift=(sign * m * (axis == 0), sign * m * (axis == 1))))["status"] == "failed")
            print("smallest failing shift axis", axis, "sign", sign, "mm", first)
            assert first <= 30


def test_scene_gate_fails_with_a_hand_above_the_carton(box):
    T = scene_camera(box)
    D = np.zeros(5)
    hand = (270, 370, 150, 250, 0.12)                                  # a block 120 mm closer to the camera, inside the polygon
    r = g.carton_scene_check(box, T, KS, D, render_depth(box, T, KS, D, hand=hand))
    assert r["status"] == "failed" and r["frac_closer"] > 0.02 and "closer" in r["reason"]
    tiny = (300, 304, 190, 194, 0.12)                                  # a few pixels: below the 2 % allowance
    assert g.carton_scene_check(box, T, KS, D, render_depth(box, T, KS, D, hand=tiny))["status"] == "passed"


def test_scene_gate_without_depth_or_outside_the_image(box):
    T = scene_camera(box)
    r = g.carton_scene_check(box, T, KS, np.zeros(5), np.zeros((400, 640), np.uint16))
    assert r["status"] == "failed" and "no valid depth" in r["reason"]
    far = g.look_at(box.centre + box.normal * 0.9 + np.array([0.0, 0.0, 0.0]), box.centre + np.array([0.9, 0.0, 0.0]), np.array([1.0, 0, 0]))
    assert g.carton_scene_check(box, far, KS, np.zeros(5), np.ones((400, 640), np.uint16) * 900)["status"] == "not run"


# ------------------------------------------------------------------------------------------------ scene gate in the Run
def make_run(tmp_path, execute=True, kind="mock", no_scene=False):
    run = C.Run(SimpleNamespace(box_id="b", stage="after", out=str(tmp_path), execute=execute, no_scene=no_scene, home_tol=0.05))
    run.kind = kind
    return run


def frame_for(box, **kw):
    T = scene_camera(box)
    D = np.zeros(5)
    depth = render_depth(box, T, KS, D, **kw)
    fr = {"color": np.zeros((400, 640, 3), np.uint8), "depth": depth}
    return fr, T, KS, D, (640, 400)


@pytest.fixture
def events(tmp_path, monkeypatch):
    ev = cin_events.EventLog(str(tmp_path / "ev.jsonl"))
    monkeypatch.setattr(C, "EV", ev)
    yield lambda: [json.loads(x) for x in open(tmp_path / "ev.jsonl")]
    ev.close()


def test_scene_gate_before_passes_and_emits_the_numbers(tmp_path, box, events, capsys):
    run = make_run(tmp_path)
    run.scene_frame = lambda: frame_for(box)
    res = run.scene_gate_before(box)
    assert res["status"] == "passed" and "scene gate passed" in capsys.readouterr().out
    ev = [e for e in events() if e["event"] == "scene_gate"]
    assert ev and ev[0]["phase"] == "before" and ev[0]["status"] == "passed" and ev[0]["frac_within_tol"] > 0.99
    assert os.path.exists(tmp_path / "b" / "after" / "scene_start_depth.png")


@pytest.mark.parametrize("execute", [True, False])
def test_scene_gate_before_refuses_a_moved_carton_and_hands(tmp_path, box, events, execute):
    for kw in ({"shift": (50.0, 50.0)}, {"hand": (270, 370, 150, 250, 0.12)}):
        run = make_run(tmp_path, execute=execute)
        run.scene_frame = lambda kw=kw: frame_for(box, **kw)
        with pytest.raises(SystemExit) as e:
            run.scene_gate_before(box)
        assert "REFUSED" in str(e.value) and "carton moved since the snapshot or something is above it: re-detect / clear the cell" in str(e.value)
    assert any(x["event"] == "scene_gate" and x["status"] == "failed" for x in events())


def unavailable(*a, **k):
    raise C.SceneUnavailable("/camera/color/image_raw is not published (scene camera)")


def test_scene_gate_not_run_warns_on_mock_and_refuses_on_real(tmp_path, box, capsys):
    run = make_run(tmp_path, execute=True, kind="mock")
    run.scene_frame = unavailable
    assert run.scene_gate_before(box)["status"] == "not run"
    assert "WARNING: scene gate not run" in capsys.readouterr().out
    run = make_run(tmp_path, execute=True, kind="real")
    run.scene_frame = unavailable
    with pytest.raises(SystemExit, match="REFUSED.*cannot run"):
        run.scene_gate_before(box)
    run = make_run(tmp_path, execute=True, kind="real", no_scene=True)            # --no-scene cannot run the gate either
    with pytest.raises(SystemExit, match="REFUSED"):
        run.scene_gate_before(box)
    run = make_run(tmp_path, execute=False, kind="real")                          # plan-only never refuses for "cannot run"
    run.scene_frame = unavailable
    assert run.scene_gate_before(box)["status"] == "not run"


def test_scene_gate_after_failure_does_not_raise(tmp_path, box, events):
    run = make_run(tmp_path)
    res = run.scene_gate_eval(box, "after", frame_for(box, hand=(270, 370, 150, 250, 0.12)))
    assert res["status"] == "failed" and res["phase"] == "after"
    assert not os.path.exists(tmp_path / "b" / "after" / "scene_start_color.png")
    assert [e for e in events() if e["event"] == "scene_gate"][-1]["phase"] == "after"


# ------------------------------------------------------------------------------------------------ alignment
def test_depth_alignment_median_and_valid_count():
    depth = np.full((100, 200), 500, np.uint16)
    px = [[50.0, 50.0], [100.0, 50.0], [150.0, 50.0], [None, None], [500.0, 5.0], [10.0, 10.0]]
    pred = [0.5, 0.53, 0.47, 0.5, 0.5, 0.5]
    depth[0:30, 0:30] = 0                                              # no data around the last sample
    al = g.depth_alignment(px, pred, depth)
    assert al["valid_samples"] == 3 and al["samples"] == 6
    assert al["median_abs_depth_error_mm"] == pytest.approx(30.0, abs=0.1)        # |0, 30, 30| -> median 30
    assert g.depth_alignment(px, pred, np.zeros((100, 200), np.uint16))["median_abs_depth_error_mm"] is None


def test_alignment_record_warns_above_25_mm(capsys):
    run = C.Run(SimpleNamespace(box_id="b", stage="before", out="/x", execute=False))
    depth = np.full((100, 100), 530, np.uint16)
    pred = {"line_px": [[20.0, 20.0], [50.0, 50.0], [80.0, 80.0]], "depth_m": [0.5, 0.5, 0.5]}
    al = run.alignment_record(pred, depth, "left_face")
    assert al["valid_samples"] == 3 and al["median_abs_depth_error_mm"] == pytest.approx(30.0, abs=0.1)
    assert "WARNING: left_face" in capsys.readouterr().out
    al = run.alignment_record(pred, np.full((100, 100), 510, np.uint16), "left_face")
    assert al["median_abs_depth_error_mm"] == pytest.approx(10.0, abs=0.1) and "WARNING" not in capsys.readouterr().out
    assert run.alignment_record({"line_px": "x"}, depth, "v")["median_abs_depth_error_mm"] is None        # a record never raises


def test_alignment_samples_15_mm_below_the_edge_on_face_views_only(box):
    T = scene_camera(box)
    D = np.zeros(5)
    v = g.face_view(box, "left")
    al_pts = g.alignment_points(T, v, KS, D)
    pr = g.predicted_line_px(T, v, KS, D)
    shifted = g.project(T, v.line_pts - g._face_up(v) * 0.015, KS, D)
    assert np.allclose(np.array(al_pts["line_px"], float), np.round(shifted[0], 1)) and al_pts["line_px"] != pr["line_px"]
    for tv in g.tape_views(box, "left"):                                   # close-ups are face views too
        assert g.alignment_points(T, tv, KS, D)["line_px"] != g.predicted_line_px(T, tv, KS, D)["line_px"]
    seam = g.seam_views(box, "left", 1)[0]
    sp = g.predicted_line_px(T, seam, KS, D)
    assert g.alignment_points(T, seam, KS, D) == {"line_px": sp["line_px"], "depth_m": sp["depth_m"]}      # seam views unchanged
    depth = render_depth(box, T, KS, D)
    al = g.depth_alignment(al_pts["line_px"], al_pts["depth_m"], depth)
    assert al["valid_samples"] > 10 and al["median_abs_depth_error_mm"] < 60


# ------------------------------------------------------------------------------------------------ 'before' required
def session(tmp_path, views):
    d = tmp_path / "b"
    d.mkdir(exist_ok=True)
    (d / "session.json").write_text(json.dumps({"stages": {"before": {"views": views}}}))


def test_before_views_captured():
    assert chk.before_views_captured({"stages": {"before": {"views": ["left_face", "scene"]}}})
    assert not chk.before_views_captured({"stages": {"before": {"views": ["scene"]}}})
    assert not chk.before_views_captured({"stages": {"before": {"views": []}}})
    assert not chk.before_views_captured({"stages": {"after": {"views": ["left_face"]}}})
    assert not chk.before_views_captured(None) and not chk.before_views_captured({})


class Reached(Exception):
    pass


def stage_after_run(tmp_path, execute, allow):
    args = SimpleNamespace(box_id="b", stage="after", out=str(tmp_path), execute=execute, allow_no_before=allow, home_tol=0.05)
    run = C.Run(args)

    def preflight(arms):
        raise Reached()                                                # the first thing after the 'before' check
    run.preflight = preflight
    return run


@pytest.mark.parametrize("views", [None, [], ["scene"]])
def test_after_without_before_is_refused_before_anything_else(tmp_path, box, views, monkeypatch):
    if views is not None:
        session(tmp_path, views)
    run = stage_after_run(tmp_path, True, False)
    with pytest.raises(SystemExit, match="REFUSED.*before.*--allow-no-before"):
        C._run(run, None, box, ["left"], {})


def test_after_without_before_with_the_flag_continues_and_plan_only_only_warns(tmp_path, box, capsys):
    with pytest.raises(Reached):
        C._run(stage_after_run(tmp_path, True, True), None, box, ["left"], {})
    assert "--allow-no-before was given" in capsys.readouterr().out
    with pytest.raises(Reached):
        C._run(stage_after_run(tmp_path, False, False), None, box, ["left"], {})
    assert "plan-only: continuing" in capsys.readouterr().out
    session(tmp_path, ["left_face"])
    with pytest.raises(Reached):                                       # a recorded 'before' passes without the flag
        C._run(stage_after_run(tmp_path, True, False), None, box, ["left"], {})


# ------------------------------------------------------------------------------------------------ recording auto-link
def make_recording(root, folder, sid, bag=True):
    d = root / folder
    d.mkdir()
    (d / "seam_3d_base_link.json").write_text(json.dumps({"snapshot_id": sid}))
    return {"folder": folder, "path": str(d), "bag": str(d / "bag"), "outcome": "finished"}


def write_index(root, rows):
    (root / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n")


def test_find_recording_zero_one_and_several_matches(tmp_path):
    rows = [make_recording(tmp_path, "20261116_000001", "snap_a"), make_recording(tmp_path, "20261116_000002", "snap_b"),
            make_recording(tmp_path, "20261116_000003", "snap_c")]
    write_index(tmp_path, rows)
    r = chk.find_recording(str(tmp_path), "snap_b")
    assert r["linked_by"] == "snapshot_id" and r["matches"] == 1 and r["run_folder"] == "20261116_000002"
    assert r["run_dir"] == str(tmp_path / "20261116_000002") and r["bag"] == str(tmp_path / "20261116_000002" / "bag")
    r = chk.find_recording(str(tmp_path), "snap_zzz")
    assert r["matches"] == 0 and "run_dir" not in r and r["linked_by"] == "snapshot_id"
    rows.append(make_recording(tmp_path, "20261116_000004", "snap_b"))                  # a second recording of the same snapshot
    write_index(tmp_path, rows + [rows[0]])                                             # duplicate index rows count once
    r = chk.find_recording(str(tmp_path), "snap_b")
    assert r["matches"] == 2 and r["folders"] == ["20261116_000002", "20261116_000004"] and "run_dir" not in r
    assert chk.find_recording(str(tmp_path), "snap_a")["matches"] == 1


def test_find_recording_is_read_only_and_tolerant(tmp_path):
    assert chk.find_recording(str(tmp_path / "nope"), "x")["matches"] == 0
    assert chk.find_recording(str(tmp_path), "")["matches"] == 0
    write_index(tmp_path, [{"folder": "gone", "path": str(tmp_path / "gone")}, {"folder": "bad", "path": "x"}])
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "seam_3d_base_link.json").write_text("{not json")
    before = sorted(os.listdir(tmp_path))
    assert chk.find_recording(str(tmp_path), "x")["matches"] == 0
    assert sorted(os.listdir(tmp_path)) == before


def test_update_session_records_the_recording_link(tmp_path, box):
    sd = str(tmp_path / "box9")
    os.makedirs(sd)
    mounts = {"left": g.load_mount(LEFT_CALIB, False), "right": g.load_mount(LEFT_CALIB, True, "nominal")}
    link = {"linked_by": "snapshot_id", "matches": 1, "run_folder": "r1", "run_dir": "/rec/r1", "bag": "/rec/r1/bag"}
    C.update_session(sd, "after", {"snapshot_id": "y"}, {"run_id": "r1", "recording_dir": "/rec/r1"},
                     {"views": [], "recording_link": link, "scene_gate": "passed", "before_missing": True}, box, mounts)
    doc = json.load(open(os.path.join(sd, "session.json")))
    assert doc["recording_link"] == link and doc["run_id"] == "r1" and doc["recording_dir"] == "/rec/r1"
    assert doc["stages"]["after"]["before_missing"] is True and doc["stages"]["after"]["scene_gate"] == "passed"


# ------------------------------------------------------------------------------------------------ retreat (via) leg between close-ups
class FakePlanRun:
    """plan_move that fails for the listed (start, goal) joint-1 value pairs; every plan is recorded."""

    def __init__(self, fail=()):
        self.fail, self.calls = set(fail), []

    def plan_move(self, arm, qa, qb, label):
        self.calls.append((label, float(qa[0]), float(qb[0])))
        if (float(qa[0]), float(qb[0])) in self.fail:
            raise C.PlanError_("detour: joint travel 5 vs direct 1")
        n = np.linspace(0, 1, 5)
        return {"label": label, "max_change_deg": 10.0, "duration_s": 3.0, "points": 5, "checked_samples": 9, "pos": np.outer(n, np.ones(6))}


def q(x):
    return np.full(6, float(x))


GOALS = {"left_face": q(1), "left_face_tape_front": q(2), "left_face_tape_top": q(3)}
SEQ = [("left_face", q(1)), ("left_face_tape_front", q(2)), ("left_face_tape_top", q(3)), ("home", np.zeros(6))]
CLOSE = {"left_face_tape_front", "left_face_tape_top"}


def plan(run, goals=GOALS, seq=SEQ, **kw):
    planned, moves = {}, []
    legs = C.plan_arm_legs(run, "left", np.zeros(6), seq, {k: v for k, v in goals.items()}, CLOSE, planned, moves, **kw)
    return legs, planned, moves


def test_via_legs_are_inserted_when_the_direct_close_up_move_fails():
    run = FakePlanRun(fail={(2.0, 3.0)})                              # tape_front -> tape_top refused
    legs, planned, moves = plan(run)
    assert [(l, v) for l, _, v in legs] == [("left_face", "left_face"), ("left_face_tape_front", "left_face_tape_front"),
                                            ("via left_face", None), ("left_face_tape_top", "left_face_tape_top"), ("home", None)]
    assert np.allclose(legs[2][1], q(1))
    assert [c[0] for c in run.calls] == ["left_face", "left_face_tape_front", "left_face_tape_top", "via left_face", "left_face_tape_top", "home"]
    assert run.calls[3][1:] == (2.0, 1.0) and run.calls[4][1:] == (1.0, 3.0)
    assert [m["label"] for m in moves].count("via left_face") == 1


def test_via_also_for_a_failing_move_from_a_close_up_to_home():
    legs, _, _ = plan(FakePlanRun(fail={(3.0, 0.0)}))
    assert [l for l, _, _ in legs][-3:] == ["left_face_tape_top", "via left_face", "home"]


def test_no_via_when_the_direct_move_plans_or_not_close_up():
    legs, _, _ = plan(FakePlanRun())
    assert not any(l.startswith("via ") for l, _, _ in legs)
    with pytest.raises(SystemExit, match="REFUSED: cannot plan left -> left_face:"):          # full face view: no detour, refused as before
        plan(FakePlanRun(fail={(0.0, 1.0)}))


def test_via_refused_when_the_via_fails_or_there_is_no_face_goal_or_parallel():
    with pytest.raises(SystemExit, match=r"REFUSED: cannot plan left -> left_face_tape_top: direct: .*; via left_face: "):
        plan(FakePlanRun(fail={(2.0, 3.0), (1.0, 3.0)}))
    with pytest.raises(SystemExit, match="via left_face: "):
        plan(FakePlanRun(fail={(2.0, 3.0), (2.0, 1.0)}))
    g2 = {k: v for k, v in GOALS.items() if k != "left_face"}
    with pytest.raises(SystemExit, match="REFUSED: cannot plan left -> left_face_tape_top: detour"):
        plan(FakePlanRun(fail={(2.0, 3.0)}), goals=g2, seq=[s for s in SEQ if s[0] != "left_face"])
    with pytest.raises(SystemExit, match="REFUSED"):
        plan(FakePlanRun(fail={(2.0, 3.0)}), allow_via=False)                      # --parallel unchanged


class FakeMoveRun:
    def __init__(self, skip=()):
        self.moves, self.skip = [], set(skip)

    def run_move(self, arm, label, qg, confirm):
        self.moves.append(label)
        return label not in self.skip


def legs_with_via():
    return plan(FakePlanRun(fail={(2.0, 3.0)}))[0]


def test_execution_runs_via_legs_without_capture():
    run, caps = FakeMoveRun(), []
    C.execute_arm_legs(run, "left", legs_with_via(), True, caps.append)
    assert run.moves == ["left_face", "left_face_tape_front", "via left_face", "left_face_tape_top", "home"]
    assert caps == ["left_face", "left_face_tape_front", "left_face_tape_top"]


def test_skipping_a_via_leg_skips_its_view(capsys):
    run, caps = FakeMoveRun(skip={"via left_face"}), []
    C.execute_arm_legs(run, "left", legs_with_via(), True, caps.append)
    assert run.moves == ["left_face", "left_face_tape_front", "via left_face", "home"]       # the view leg is not even moved
    assert caps == ["left_face", "left_face_tape_front"] and "skipped too" in capsys.readouterr().out
    run, caps = FakeMoveRun(skip={"left_face_tape_front"}), []                              # a skipped VIEW leg only loses its capture
    C.execute_arm_legs(run, "left", legs_with_via(), True, caps.append)
    assert caps == ["left_face", "left_face_tape_top"]
