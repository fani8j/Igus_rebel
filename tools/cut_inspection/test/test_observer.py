"""observer.py + the observer geometry of cin_geometry.py: pure parts (no ROS)."""
import json
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest

import cin_checks as chk
import cin_geometry as g
import observer as O
from conftest import LEFT_CALIB, SNAPSHOTS

K, SIZE = g.DEFAULT_K, g.DEFAULT_SIZE
UP = np.array([0.0, 0.0, 1.0])


@pytest.fixture
def box():
    return g.load_snapshot(SNAPSHOTS[0])


@pytest.fixture
def views(box):
    return g.flap_observer_views(box)


# ----------------------------------------------------------------------------------------------------------- ROI / views
def test_default_grid_names_kind_line(views):
    assert len(views) == 4 * 5
    assert {v.kind for v in views} == {"observer"} and {v.line for v in views} == {"flaps"} and {v.arm for v in views} == {"left"}
    assert "left_flap_observer_e40_a-20" in {v.name for v in views}
    assert len({v.name for v in views}) == 20


def test_flap_length_default_is_half_the_shorter_side(box, views):
    p = box.pts
    short = min(np.linalg.norm(p["back_right"] - p["back_left"]), np.linalg.norm(p["front_left"] - p["back_left"]))
    assert views[0].extra["flap_len_m"] == pytest.approx(short / 2)
    assert g.flap_observer_views(box, flap_len_m=0.2)[0].extra["flap_len_m"] == 0.2
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(g.GeometryError):
            g.flap_observer_views(box, flap_len_m=bad)


def test_roi_is_8_points_corners_pushed_20mm_and_raised_by_flap_len(box, views):
    v = views[0]
    n, L, c = box.normal, v.extra["flap_len_m"], box.centre
    assert v.roi.shape == (8, 3)
    for i, k in enumerate(g.CORNER_KEYS):
        p = box.pts[k]
        low, high = v.roi[i], v.roi[4 + i]
        d = low - p
        assert np.linalg.norm(d) == pytest.approx(0.02, abs=1e-9)
        assert abs(d @ n) < 1e-9                                                            # pushed IN the top plane
        out = p - c - (p - c) @ n * n
        assert d @ out > 0                                                                  # ... and outward
        assert np.allclose(high - low, n * L)                                               # raised along the snapshot normal


def test_line_pts_are_on_the_four_hinge_edges_and_target_is_top_centre_raised(box, views):
    v = views[0]
    L, n = v.extra["flap_len_m"], box.normal
    assert np.allclose(v.target, box.centre + n * L / 2)
    assert len(v.line_pts) == 4 * 13
    assert set(v.extra["edges"]) == {"back", "right", "front", "left"}
    for name, (a, b) in v.extra["edges"].items():
        seg = np.asarray([a, b])
        assert all(any(np.allclose(e, box.pts[k]) for k in g.CORNER_KEYS) for e in seg)       # every edge's endpoints are two box corners
    d_edge = [np.min(np.linalg.norm(v.line_pts - box.pts[k], axis=1)) for k in g.CORNER_KEYS]
    assert max(d_edge) < 1e-9                                                               # the corners are among the samples
    assert v.extra["roi_samples"].shape[1] == 3 and len(v.extra["roi_samples"]) > 40


def test_azimuth_0_is_the_left_face_outward_and_rotation_is_about_the_normal(box, views):
    f = g.face_geometry(box, "left")
    v0 = next(v for v in views if v.name == "left_flap_observer_e40_a0")
    assert np.allclose(v0.view_dir, f.outward, atol=1e-9)
    for az in (-40, -20, 20, 40):
        v = next(v for v in views if v.name == f"left_flap_observer_e40_a{az}")
        assert abs(v.view_dir @ box.normal) < 1e-9 and np.linalg.norm(v.view_dir) == pytest.approx(1.0)
        ang = math.degrees(math.acos(np.clip(v.view_dir @ f.outward, -1, 1)))
        assert ang == pytest.approx(abs(az), abs=1e-6)
        sign = np.sign(np.cross(f.outward, v.view_dir) @ box.normal)
        assert sign == np.sign(az)                                                          # + = counter-clockwise seen from above


def test_meta_is_json_serialisable(views):
    json.dumps(views[0].to_meta())
    # other kinds: no extra key (existing meta files unchanged)
    box = g.load_snapshot(SNAPSHOTS[0])
    assert "extra" not in g.face_view(box, "left").to_meta()


# ----------------------------------------------------------------------------------------------------------- candidates
def cands_of(v, d=0.5):
    return g.generate_candidates(v, K, np.zeros(5), SIZE, d, g.OBSERVER_DIST_OFFSETS, g.OBSERVER_ROLLS_DEG)


def test_candidate_poses_follow_the_direction_formula_and_stay_upright(views):
    got = 0
    for v in views:
        for c in cands_of(v):
            got += 1
            el = math.radians(v.tilts_deg[0])
            direc = math.cos(el) * v.view_dir + math.sin(el) * v.tilt_dir
            T = c.T_world_cam
            assert c.flip == 1                                                              # never an upside-down image
            assert T[:3, 1] @ UP < 0                                                        # image y points down in the world
            assert g.in_view(T, v.roi, K, np.zeros(5), SIZE)                                # whole ROI inside the 10 % margin
            # the camera looks along (target - pos): the optical axis points to the target region (after re-centring: within ~10 deg)
            axis_to_dir = -T[:3, 2] @ direc
            assert axis_to_dir > math.cos(math.radians(25))
    assert got > 50


def test_distance_offsets_are_used(views):
    ds = {round(c.dist_m, 2) for v in views for c in cands_of(v)}
    assert ds <= {0.45, 0.5, 0.58} and len(ds) >= 2


def test_other_kinds_are_unchanged(box):
    v = g.face_view(box, "left")
    cs = g.generate_candidates(v, K, np.zeros(5), SIZE, 0.28)
    assert {c.flip for c in cs} == {1, -1}


# ----------------------------------------------------------------------------------------------------------- scoring
def best_scored(v):
    out = []
    for c in cands_of(v):
        s = g.score_observer(v, c.T_world_cam, K, np.zeros(5), SIZE, c.roll_deg, c.zone)
        if s["total"] is not None:
            out.append((c, s))
    return out


def test_score_components_and_formula(views):
    v = next(v for v in views if v.name == "left_flap_observer_e30_a0")
    c, s = best_scored(v)[0]
    t = s["terms"]
    assert s["total"] == pytest.approx(g.OBS_W_RES * t["res"] + g.OBS_W_FORE * t["fore"] + g.OBS_W_ROLL * t["roll"] + g.OBS_W_ZONE * t["zone"])
    assert 0 <= t["res"] <= 1 and 0 <= t["fore"] <= 1 and set(s["fore"]) == {"left", "right"} and set(s["per_edge_px_per_m"]) == {"back", "right", "front", "left"}
    assert s["res_px_per_m"] == pytest.approx(min(s["per_edge_px_per_m"].values()))
    assert "score = " in g.OBSERVER_SCORE_FORMULA


def test_resolution_is_the_worst_hinge_edge_and_closer_is_better(box):
    v = next(v for v in g.flap_observer_views(box) if v.name == "left_flap_observer_e40_a0")
    near, far = None, None
    for c in cands_of(v):
        if c.roll_deg == 0.0 and near is None and abs(c.dist_m - 0.45) < 1e-6:
            near = c
        if c.roll_deg == 0.0 and far is None and abs(c.dist_m - 0.58) < 1e-6:
            far = c
    if near is None or far is None:                       # not every pose fits for this snapshot: compare two poses of the same view by scaling
        pytest.skip("no near/far pair")
    sn = g.score_observer(v, near.T_world_cam, K, np.zeros(5), SIZE, 0, "knife_free")
    sf = g.score_observer(v, far.T_world_cam, K, np.zeros(5), SIZE, 0, "knife_free")
    assert sn["res_px_per_m"] > sf["res_px_per_m"] and sn["terms"]["res"] < sf["terms"]["res"]


def test_roll_and_zone_terms_raise_the_score(views):
    v = views[7]
    c, s0 = best_scored(v)[0]
    s_roll = g.score_observer(v, c.T_world_cam, K, np.zeros(5), SIZE, 8.0, c.zone)
    s_zone = g.score_observer(v, c.T_world_cam, K, np.zeros(5), SIZE, c.roll_deg, "full")
    base = g.score_observer(v, c.T_world_cam, K, np.zeros(5), SIZE, 0.0, "knife_free")
    assert s_roll["total"] > base["total"] and s_zone["total"] > base["total"]
    assert s_roll["terms"]["roll"] == pytest.approx(8.0 / g.OBS_ROLL_REF_DEG)


def test_side_flap_foreshortening_edge_on_is_worse(box):
    """Camera on the left-face side (flap seen face-on) vs from the back (the left flap plane is seen edge-on)."""
    f = g.face_geometry(box, "left")
    vs = g.flap_observer_views(box, elevations=(40.0,), azimuths_deg=(0.0,))[0]
    d = 0.7

    def pose(h):
        pos = vs.target + d * (math.cos(math.radians(40)) * h + math.sin(math.radians(40)) * box.normal)
        return g.look_at(pos, vs.target, np.cross(box.normal, h), 0.0)
    face_on = g.score_observer(vs, pose(f.outward), K, np.zeros(5), SIZE)
    edge_on = g.score_observer(vs, pose(f.along), K, np.zeros(5), SIZE)           # looking along the left hinge edge
    assert face_on["total"] is not None and edge_on["total"] is not None
    assert edge_on["fore"]["left"] < face_on["fore"]["left"]


def test_knife_overlap_makes_a_pose_ineligible(views):
    v = views[7]
    c, s = best_scored(v)[0]
    # shift the camera so the target sits in the knife polygon (image x ~ 1000): move the camera left in its own x axis
    T = c.T_world_cam.copy()
    T[:3, 3] -= T[:3, 0] * 0.25
    s2 = g.score_observer(v, T, K, np.zeros(5), SIZE)
    assert s2["total"] is not None and s2["knife_overlap"] > 0 and not s2["eligible"]


def test_non_projecting_pose_has_no_score(views):
    v = views[0]
    T = g.look_at(v.target + np.array([0, 0, 0.5]), v.target + np.array([0, 0, 1.5]), np.array([1.0, 0, 0]), 0)     # looking away
    s = g.score_observer(v, T, K, np.zeros(5), SIZE)
    assert s["total"] is None and not s["eligible"]


def test_non_observer_view_cannot_be_scored(box):
    with pytest.raises(g.GeometryError):
        g.score_observer(g.face_view(box, "left"), np.eye(4), K, None, SIZE)


# ----------------------------------------------------------------------------------------------------------- right-arm samples
def write_log(path, rows):
    with open(path, "w") as f:
        f.write(json.dumps({"args": {"x": 1}}) + "\n")
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_load_samples_q_chunk_dedupe_bad_lines_and_home_first(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(30):
        q = rng.uniform(-1, 1, 6)
        rows.append({"n": i, "q": q.tolist(), "chunk": [(q + 0.1 * (k + 1)).tolist() for k in range(8)]})
    rows.append({"n": 99, "q": [0, 0, 0]})                                          # wrong length
    rows.append({"n": 98, "q": [float("nan")] + [0] * 5})                           # non-finite (json 'NaN')
    rows.append({"n": 97, "q": rows[0]["q"]})                                       # duplicate
    write_log(tmp_path / "real_infer_a.jsonl", rows)
    with open(tmp_path / "real_infer_b.jsonl", "w") as f:
        f.write("not json\n")
    s = O.load_right_samples([str(tmp_path / "real_infer_*.jsonl")], 1000)
    assert s["q"].shape[1] == 6 and np.all(s["q"][0] == 0) and s["src"][0] == "home"
    assert len(s["files"]) == 2 and s["n_bad"] >= 3
    assert s["n_unique"] == 30 * 9 and len(s["q"]) == 1 + 30 * 9
    assert np.all(np.isfinite(s["q"]))


def test_subsampling_caps_and_is_deterministic_and_keeps_extremes(tmp_path):
    rng = np.random.default_rng(1)
    pts = rng.uniform(-0.5, 0.5, (2000, 6))
    pts[1234] = [3, 3, 3, 3, 3, 3]                                                  # an outlier the dense middle would miss
    write_log(tmp_path / "real_infer_x.jsonl", [{"q": p.tolist()} for p in pts])
    a = O.load_right_samples([str(tmp_path / "*.jsonl")], 300)
    b = O.load_right_samples([str(tmp_path / "*.jsonl")], 300)
    assert len(a["q"]) == 301 and np.array_equal(a["q"], b["q"])
    assert any(np.allclose(r, 3.0) for r in a["q"])
    idx = O.farthest_point_subsample(pts, 50)
    assert len(idx) == 50 and len(set(idx.tolist())) == 50
    assert np.array_equal(O.farthest_point_subsample(pts[:10], 50), np.arange(10))


def test_samples_fail_closed_unless_home_is_explicit(tmp_path):
    with pytest.raises(O.SamplesError, match="no run-log file"):
        O.load_right_samples([str(tmp_path / "nothing*.jsonl")])
    write_log(tmp_path / "real_infer_e.jsonl", [{"q": [1, 2]}])
    with pytest.raises(O.SamplesError, match="no valid"):
        O.load_right_samples([str(tmp_path / "*.jsonl")])
    s = O.load_right_samples([O.HOME_ONLY])
    assert s["q"].shape == (1, 6) and np.all(s["q"] == 0)


def test_default_globs_are_the_brief_ones():
    assert any("real_infer_2026111[67]_*.jsonl" in x for x in O.DEFAULT_RIGHT_SAMPLES)
    assert any("guides/*/*/real_infer_logs/real_infer_*.jsonl" in x for x in O.DEFAULT_RIGHT_SAMPLES)


# ----------------------------------------------------------------------------------------------------------- clearance
class PairIO:
    """state_valid_pair with a scripted collision model: the left candidate collides with right sample i when (flag, i) is set."""

    def __init__(self, base_invalid=(), left_hits=(), contacts_by=None):
        self.base_invalid, self.left_hits, self.contacts_by = set(base_invalid), set(left_hits), contacts_by or {}
        self.calls = 0

    def state_valid_pair(self, ql, qr, base=None):
        self.calls += 1
        i = int(round(qr[0] * 1000))                      # the sample index is encoded in joint 1 (x 1/1000)
        at_home = bool(np.allclose(ql, 0))
        if at_home:
            if i in self.base_invalid:
                return False, self.contacts_by.get(("base", i), [("arm_right_link5", "cin_x_carton")])
            return True, []
        if i in self.left_hits:
            return False, self.contacts_by.get(("hit", i), [("arm_left_link4", "arm_right_link5")])
        if i in self.base_invalid:
            return False, self.contacts_by.get(("base", i), [("arm_right_link5", "cin_x_carton")])
        return True, []


def samples_for(n):
    q = np.zeros((n, 6))
    q[:, 0] = np.arange(n) / 1000.0
    return q, [f"s{i}" for i in range(n)]


def test_clearance_rejects_left_right_hits_and_counts_per_sample():
    q, src = samples_for(6)
    io = PairIO(left_hits={2, 4})
    rc = O.RightClearance(io, q, src, {})
    rc.prepare()
    rej = rc.check(np.full(6, 0.3))
    assert [r["index"] for r in rej] == [2, 4] and "arm_left_link4" in rej[0]["reason"]
    rc.check(np.full(6, 0.3))
    s = rc.summary()
    assert s["n_samples"] == 6 and s["n_checked"] == 6 and s["candidates_evaluated"] == 2
    assert {x["index"]: x["candidates_rejected"] for x in s["rejections_per_sample"]} == {2: 2, 4: 2}
    assert s["service_calls"] == 6 + 12                                                  # baseline + 2 candidates x 6 samples (no early exit)


def test_samples_invalid_by_themselves_do_not_reject_unless_a_left_arm_contact_appears():
    q, src = samples_for(4)
    io = PairIO(base_invalid={1})                         # right arm touches the carton by itself
    rc = O.RightClearance(io, q, src, {})
    rc.prepare()
    assert rc.check(np.full(6, 0.3)) == []                # the carton contact is not the left arm's fault
    io2 = PairIO(base_invalid={1}, left_hits={1})
    rc2 = O.RightClearance(io2, q, src, {})
    rc2.prepare()
    assert [r["index"] for r in rc2.check(np.full(6, 0.3))] == [1]
    # new left-arm contact with the carton on such a sample is also held against the candidate
    io3 = PairIO(base_invalid={1}, left_hits={1}, contacts_by={("hit", 1): [("arm_right_link5", "cin_x_carton"), ("arm_left_link6", "cin_x_carton")]})
    rc3 = O.RightClearance(io3, q, src, {})
    rc3.prepare()
    assert len(rc3.check(np.full(6, 0.3))) == 1


def test_sample_invalid_without_contacts_is_excluded_and_reported():
    q, src = samples_for(3)
    io = PairIO(base_invalid={0}, contacts_by={("base", 0): []})
    rc = O.RightClearance(io, q, src, {})
    rc.prepare()
    assert [e["index"] for e in rc.excluded] == [0] and rc.active == [1, 2]
    assert rc.summary()["excluded"][0]["src"] == "s0"


def test_judge_contacts():
    assert O.judge_contacts([("a", "b")], None).startswith("state invalid")
    assert O.judge_contacts([("a", "b")], set()) is None
    assert "left/right" in O.judge_contacts([("arm_right_link3", "arm_left_link5")], {frozenset(("x", "y"))})


# ----------------------------------------------------------------------------------------------------------- pose file
def fake_meta():
    T = np.eye(4)
    T[:3, 3] = [0.3, 0.2, 0.3]
    return {"T_world_camera": T.tolist(), "T_world_link6": T.tolist(), "T_world_camera_planned": T.tolist(),
            "pose_error_vs_plan": {"mm": 0.1, "deg": 0.01}, "camera_info": {"K": K.tolist(), "D": [0.0] * 5, "size_wh": [1280, 800], "distortion_model": "plumb_bob"},
            "joints_both_arms": {"arm_left_joint1": 0.1}, "hardware": "mock"}


def make_doc(box, views):
    cand = {"tilt_deg": 40.0, "dist_m": 0.5, "roll_deg": 0.0, "flip": 1, "knife_free": True, "knife_overlap": 0.0, "zone": "knife_free"}
    mount = g.load_mount(LEFT_CALIB)
    q = np.array([0.1, 0.2, -0.3, 0.4, -0.5, 0.6])
    return O.build_pose_doc(joints=q, meta=fake_meta(), view=views[7], cand=cand, box=box, snapshot_path=SNAPSHOTS[0], snapshot_sha="abc", mount=mount,
                            clearance={"n_samples": 3}, images=["a_color.png"], session_id="s1", rank=2, score={"total": 0.5}), q


def test_pose_file_round_trip(tmp_path, box, views):
    doc, q = make_doc(box, views)
    p = tmp_path / "observer_pose.json"
    import capture as C
    C.atomic_json(str(p), doc)
    back = O.load_pose(str(p))
    assert back["arm"] == "left" and back["joint_names"] == [f"arm_left_joint{i}" for i in range(1, 7)]
    assert np.allclose(back["joints"], q) and np.allclose(back["K"], K) and back["size"] == [1280, 800]
    assert back["view"]["name"] == views[7].name and back["view"]["kind"] == "observer" and back["mount"]["nominal"] is False
    assert back["snapshot"]["corners"]["back_left"] == box.pts["back_left"].tolist() and back["mount"]["calib_path"] == LEFT_CALIB
    for k in ("T_world_cam", "T_world_link6", "D", "created", "snapshot", "mount", "view", "images"):
        assert k in back


def test_pose_file_validation_refuses(tmp_path, box, views):
    doc, _ = make_doc(box, views)
    import capture as C

    def refused(mod):
        d = json.loads(json.dumps(doc))
        mod(d)
        p = tmp_path / "p.json"
        C.atomic_json(str(p), d)
        with pytest.raises(O.PoseError):
            O.load_pose(str(p))
    refused(lambda d: d.update(arm="right"))
    refused(lambda d: d.update(schema="x"))
    refused(lambda d: d.update(joints=[0.0] * 5))
    refused(lambda d: d.update(joints=[0.0, 0, 0, 0, 0, 9.0]))
    refused(lambda d: d.update(joint_names=[f"arm_right_joint{i}" for i in range(1, 7)]))
    refused(lambda d: d.update(K=[[1, 2], [3, 4]]))
    refused(lambda d: d.update(size=[1280]))
    with pytest.raises(O.PoseError):
        O.load_pose(str(tmp_path / "missing.json"))
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(O.PoseError):
        O.load_pose(str(tmp_path / "bad.json"))


# ----------------------------------------------------------------------------------------------------------- CLI
def parse(*a):
    return O.build_parser().parse_args(O.normalise_argv(list(a)))


def test_default_subcommand_is_plan_and_has_no_motion_flags():
    a = parse()
    assert a.cmd == "plan" and not hasattr(a, "execute") and not hasattr(a, "real")
    assert a.distance == 0.5 and a.top == 6 and a.max_right_samples == 300 and a.scale == 0.10
    assert parse("--top", "3").cmd == "plan"
    with pytest.raises(SystemExit):
        parse("plan", "--execute")


def test_motion_subcommands_have_capture_flags_and_defaults_are_plan_only():
    for sub in ("capture", "park", "home"):
        extra = ["--pose", "x.json"] if sub == "park" else []
        a = parse(sub, *extra)
        assert a.execute is False and a.real is False and a.confirm_each is False and a.approve_all is False
        b = parse(sub, *extra, "--execute", "--real")
        assert b.execute and b.real
    with pytest.raises(SystemExit):
        parse("capture", "--plan-only", "--execute")
    with pytest.raises(SystemExit):
        parse("park")                                                                  # --pose is required
    assert parse("capture", "--rank", "3").rank == 3
    a = parse("capture", "--camera-domain", "11", "--camera-localhost-only", "0", "--left-calib", "c.yaml", "--snapshot", "s.json")
    assert (a.camera_domain, a.camera_localhost_only, a.left_calib, a.snapshot) == (11, 0, "c.yaml", "s.json")


def test_argument_bounds():
    def bad(*a):
        return O.validate_observer_args(parse(*a))
    assert bad("plan") == []
    assert bad("plan", "--distance", "0.30") == [] and bad("plan", "--distance", "0.80") == []
    for d in ("0.29", "0.81", "nan", "inf", "-1"):
        assert any("--distance" in p for p in bad("plan", "--distance", d)), d
    assert bad("capture", "--distance", "0.7") == []
    for flag, val in (("--scale", "0.3"), ("--scale", "0.0"), ("--home-tol", "0.2"), ("--box-padding", "-1"), ("--box-padding", "0.2")):
        assert bad("plan", flag, val), (flag, val)
    assert bad("plan", "--flap-len", "0.04") and bad("plan", "--flap-len", "0.31") and bad("plan", "--flap-len", "0.15") == []
    assert bad("plan", "--top", "0") and bad("plan", "--top", "21") and bad("capture", "--rank", "0")
    assert bad("plan", "--max-right-samples", "5") and bad("plan", "--max-right-samples", "2001") and bad("plan", "--max-right-samples", "2000") == []
    assert bad("plan", "--elevations", "5") and bad("plan", "--azimuths", "200") and bad("plan", "--azimuths", "nan")
    assert bad("plan", "--session-id", "../x") and bad("plan", "--session-id", "a/b") and bad("plan", "--session-id", "ok_1") == []


def test_capture_py_bounds_are_untouched():
    assert chk.validate_args(SimpleNamespace(home_tol=0.05, box_padding=0.01, scale=0.1, distance=0.7, roi_depth=0.05))     # 0.7 > 0.60 still refused
    assert chk.validate_args(SimpleNamespace(home_tol=0.05, box_padding=0.01, scale=0.1, distance=0.28, roi_depth=0.05)) == []
    import capture as C
    assert C.build_parser().parse_args(["--stage", "before", "--box-id", "b"]).distance == 0.28


def test_session_dir_layout():
    assert O.session_dir("/o", "s1") == "/o/flap_observer/s1"


def test_previous_plan_must_match_the_rank_looked_at(tmp_path):
    (tmp_path / "plan").mkdir()
    (tmp_path / "plan" / "plan.json").write_text(json.dumps({"snapshot": {"snapshot_id": "A"}, "ranking": ["x", "y", "z"]}))
    O.check_previous_plan(str(tmp_path), "A", 2, {"id": "y"})
    with pytest.raises(SystemExit, match="rank 2"):
        O.check_previous_plan(str(tmp_path), "A", 2, {"id": "other"})
    with pytest.raises(SystemExit, match="snapshot"):
        O.check_previous_plan(str(tmp_path), "B", 2, {"id": "y"})
    O.check_previous_plan(str(tmp_path / "none"), "A", 1, {"id": "q"})            # no earlier plan: fine
    (tmp_path / "plan" / "plan.json").write_text(json.dumps({"snapshot": {"snapshot_id": "A"}, "ranking": ["x", "y"],
                                                              "candidates": [{"id": "y", "q": [0, 0, 0, 0, 0, 0]}]}))
    O.check_previous_plan(str(tmp_path), "A", 2, {"id": "y", "q": np.full(6, 0.005)})
    with pytest.raises(SystemExit, match="IK branch"):
        O.check_previous_plan(str(tmp_path), "A", 2, {"id": "y", "q": np.full(6, 0.5)})


def test_preview_is_written(tmp_path, box, views):
    v = views[7]
    c = best_scored(v)[0][0]
    p = tmp_path / "pv" / "preview_1.png"
    O.write_observer_preview(str(p), v, c.T_world_cam, K, np.zeros(5), SIZE, "rank 1")
    import cv2
    img = cv2.imread(str(p))
    assert img.shape == (SIZE[1], SIZE[0], 3)
    assert (img[..., 1] > 200).any() and ((img[..., 0] < 50) & (img[..., 1] > 200) & (img[..., 2] > 200)).any()        # green ROI and yellow hinge lines drawn


# ----------------------------------------------------------------------------------------------------------- flap swing boxes
def test_flap_swing_boxes_geometry(box):
    m, L = 0.05, 0.15
    boxes = O.flap_swing_boxes(box, L, m)
    assert [b["name"] for b in boxes] == ["back", "right", "front", "left"]
    n = box.normal
    top_z = float(np.mean([box.pts[k] @ n for k in g.CORNER_KEYS]))
    for b in boxes:
        a, c = (box.pts[k] for k in b["edge"])
        mid = (a + c) / 2
        R = g.quat_to_R(b["quat_xyzw"])
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0
        assert b["size"] == pytest.approx([np.linalg.norm(c - a) + 2 * m, L + 2 * m, L + m + 0.02])          # edge + 2 margin, L + 2 margin, L + margin + 2 cm
        o = np.array(b["o"])
        assert o @ (mid - box.centre) > 0 and abs(o @ n) < 1e-9                                           # outward, horizontal
        # extents in (d, o, n) relative to the hinge midpoint
        loc = R.T @ (np.array(b["center"]) - mid)
        h = np.array(b["size"]) / 2
        assert loc[0] == pytest.approx(0, abs=1e-9)
        assert (loc[1] - h[1], loc[1] + h[1]) == pytest.approx((-m, L + m))                                # inside margin .. flap folded out + margin
        assert (loc[2] - h[2], loc[2] + h[2]) == pytest.approx((-0.02, L + m))                             # 2 cm below the top .. vertical flap tip + margin
        # the corners of the hinge, a point of the vertical open flap tip, and the folded-out flap tip are all inside; the carton interior is not
        for p in (a, c, a + n * L, mid + o * L, mid + n * L * 0.99):
            assert O.point_to_box_distance(p, b) == pytest.approx(0, abs=1e-9)
        assert O.point_to_box_distance(mid + o * (L + m + 0.1), b) == pytest.approx(0.1, abs=1e-9)         # 10 cm beyond the outward face
        assert O.point_to_box_distance(mid + n * (L + m + 0.07), b) == pytest.approx(0.07, abs=1e-9)
    assert len(O.swing_box_corners(boxes[0])) == 8


def test_flap_swing_default_flap_len_and_distances(box):
    boxes = O.flap_swing_boxes(box)
    short = min(np.linalg.norm(box.pts["back_right"] - box.pts["back_left"]), np.linalg.norm(box.pts["front_left"] - box.pts["back_left"]))
    assert boxes[0]["size"][1] == pytest.approx(short / 2 + 0.1)
    T = np.eye(4)
    T[:3, 3] = box.centre + box.normal * 1.0
    d = O.swing_distances(T, T, boxes)
    assert set(d) == {"back", "right", "front", "left"} and all(v["camera_m"] > 0 for v in d.values())


def test_flap_swing_flag_bounds():
    assert parse("plan").flap_swing_margin == 0.05 and parse("park", "--pose", "x").flap_swing_margin == 0.05
    assert O.validate_observer_args(parse("plan", "--flap-swing-margin", "0")) == []
    for bad in ("-0.01", "0.21", "nan"):
        assert O.validate_observer_args(parse("plan", "--flap-swing-margin", bad))
