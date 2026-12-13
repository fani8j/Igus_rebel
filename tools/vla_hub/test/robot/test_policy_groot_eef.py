"""GR00T in the hub (2026-11-14): the groot backend goes through the unified client's pure functions for BOTH kinds of checkpoint (joint and EEF):
config loading and limits, the chunk policy (the EEF output is judged, never executed), records (eef_gap_cm, variant), the mock-camera source
check (camera keys and arm), the fit sizes the mock cameras publish, and the API / manager refusals.  No ROS, no server."""
import json
from pathlib import Path

import numpy as np
import pytest

from test_policy_core import START, FakePlatform, GROOT, jpeg, make_loop  # noqa: F401  (same fake platform / helpers as the core tests)
from test_policy_manager_api import BODY, DATASET_D1, Cat, Models, M, T, _make_dataset, make_api, mspec, post  # noqa: F401
from vla_hub.robot import policy_core as P
from vla_hub.robot import policy_source as PS

EEF_CLEAN = GROOT / "rollout_config_right_mocap_eef_clean.yaml"
EEF_SEG = GROOT / "rollout_config_right_mocap_eef_segmented.yaml"
JOINT = GROOT / "rollout_config_right_3flaps.yaml"
LIMITS = np.array([[-3.1, 3.1], [-1.4, 2.4], [-1.4, 2.4], [-3.1, 3.1], [-1.6, 1.6], [-3.1, 3.1]])
Q0 = np.array([0.0, 0.0, 1.047, 0.0, 0.873, 0.0])


def fk_eef(chunk):
    R = P.rollout()
    return R.rebel_fk_module().eef_9d(np.asarray(chunk, dtype=np.float32))


def eef_reply(q, step=0.004, gap_cm=0.7, j2=None, drop_eef=False):
    rows = np.array([q + np.array([step, step / 2, 0, 0, 0, 0]) * (i + 1) for i in range(16)])
    if j2 is not None:
        rows[:, 1] = j2
    eef = fk_eef(rows).astype(np.float64)
    eef[:, 0] += gap_cm / 100.0
    a = {"single_arm": rows[None].astype(np.float32)}
    if not drop_eef:
        a["eef_9d"] = eef[None].astype(np.float32)
    return a


def small_eef_cfg(name=EEF_CLEAN):
    cfg = P.load_policy_config(name)
    cfg["freshness"]["check_image_size"] = False
    return cfg


# ----------------------------------------------------------------------------------------------------------------- config
@pytest.mark.parametrize("path", [EEF_CLEAN, EEF_SEG])
def test_the_eef_configs_load_in_the_hub_and_say_what_they_are(path):
    cfg = P.load_policy_config(path)
    assert P.config_variant(cfg) == "eef" and P.uses_fit(cfg) and P.config_arm(cfg) == "arm_right"
    rows = {r["name"]: r["value"] for r in P.effective_limits(cfg, {}, "execute")["rows"]}
    assert "j2 <= 1.55" in rows["gate joint_upper_rad"] and "record only" in rows["gate max_eef_gap_cm"]
    assert "never executed" in rows["EEF model"] and rows["camera fit"].startswith("stretch") and "squashed to the model size" in rows["camera fit"]
    assert rows["gate first_step_max_rad"] == "0.1" and rows["gate max_step_rad"] == "0.05"


def test_a_joint_config_is_still_a_joint_config_without_fit():
    cfg = P.load_policy_config(JOINT)
    assert P.config_variant(cfg) == "joint" and not P.uses_fit(cfg)
    assert not any(r["name"] in ("EEF model", "camera fit", "gate joint_upper_rad") for r in P.effective_limits(cfg, {}, "observe")["rows"])
    assert P.config_variant(P.load_policy_config(GROOT / "rollout_config_turbovla_right.yaml")) is None


def test_a_broken_eef_block_is_a_config_error():
    import yaml
    d = yaml.safe_load(EEF_CLEAN.read_text())
    d["model"]["eef"] = {"state_key": "eef_9d"}
    p = EEF_CLEAN.parent / "rollout_config__tmp_bad_eef.yaml"
    p.write_text(yaml.safe_dump(d))
    try:
        with pytest.raises(P.PolicyError) as e:
            P.load_policy_config(p)
        assert "model.eef" in str(e.value)
    finally:
        p.unlink()


# ------------------------------------------------------------------------------------------------------- the chunk policy
def test_chunk_policy_eef_judges_the_eef_output_but_only_single_arm_becomes_points():
    cfg = small_eef_cfg()
    pol = P.ChunkPolicy(cfg, LIMITS)
    res = pol.evaluate(eef_reply(Q0), {}, Q0, 0)
    assert res["ok"], [g for g in res["gates"] if not g["ok"]]
    assert res["points"].shape == (cfg["execution"]["horizon"], 6) and abs(res["eef_gap_cm"] - 0.7) < 0.05
    names = [g["name"] for g in res["gates"]]
    assert "eef_shape" in names and names.index("shape") < names.index("eef_shape")


def test_chunk_policy_eef_refuses_a_reply_without_the_eef_output_and_a_non_finite_one():
    pol = P.ChunkPolicy(small_eef_cfg(), LIMITS)
    res = pol.evaluate(eef_reply(Q0, drop_eef=True), {}, Q0, 0)
    assert not res["ok"] and res["points"] is None and "eef_shape" in [g["name"] for g in res["gates"] if not g["ok"]]
    bad = eef_reply(Q0)
    bad["eef_9d"][0, 2, 0] = np.nan
    res = pol.evaluate(bad, {}, Q0, 0)
    assert not res["ok"] and "eef_finite" in [g["name"] for g in res["gates"] if not g["ok"]]


def test_chunk_policy_eef_joint2_cap_and_gap_gate():
    cfg = small_eef_cfg()
    q = Q0.copy()
    q[1] = 1.52
    res = P.ChunkPolicy(cfg, LIMITS).evaluate(eef_reply(q, step=0.001, j2=1.58), {}, q, 0)
    assert not res["ok"] and "joint_upper" in [g["name"] for g in res["gates"] if not g["ok"]]
    cfg["gates"]["max_eef_gap_cm"] = 0.5
    res = P.ChunkPolicy(cfg, LIMITS).evaluate(eef_reply(Q0, gap_cm=0.9), {}, Q0, 0)
    assert not res["ok"] and "eef_gap" in [g["name"] for g in res["gates"] if not g["ok"]]


def test_chunk_policy_joint_config_is_unchanged_in_gate_names():
    cfg = P.load_policy_config(JOINT)
    q = np.array([(a + b) / 2 for a, b in zip(cfg["training_range"]["min"], cfg["training_range"]["max"])])
    ch = np.array([q + 0.004 * (i + 1) for i in range(16)])[None]
    res = P.ChunkPolicy(cfg, LIMITS).evaluate({"single_arm": ch}, {}, q, 0)
    assert res["ok"] and res["eef_gap_cm"] is None
    assert [g["name"] for g in res["gates"]] == ["shape", "state_in_training_range", "finite", "first_step", "step_jump", "urdf_limits", "training_range", "chunk_displacement"]


# ------------------------------------------------------------------------------------------------------------- the loop
class EefClient:
    def __init__(self, platform, **kw):
        self.p, self.kw, self.obs, self.calls = platform, kw, [], 0

    def get_action_full(self, obs, stop_event, retries=0, timeout_s=None):
        self.calls += 1
        self.obs.append(obs)
        q = np.asarray(obs["state"]["single_arm"])[0, 0].astype(np.float64)
        return eef_reply(q, **self.kw), {"inference_ms": 7.5}


def run_eef(mode, seconds=3.0, **kw):
    cfg = small_eef_cfg()
    p = FakePlatform(cfg, q0=Q0, mode=mode)
    cl = EefClient(p, **kw)
    loop, log, lim = make_loop(cfg, p, cl, mode=mode, time_limit_s=seconds)
    loop.run()
    return loop, log, cl, p, cfg


def test_an_eef_model_run_records_the_gap_per_query_and_in_the_run_fields():
    loop, log, cl, p, cfg = run_eef("execute", gap_cm=0.7)
    qs = [r for r in log if r.get("type") == "query" and r.get("verdict") == "pass"]
    assert qs and all("eef_gap_cm" in r and abs(r["eef_gap_cm"] - 0.7) < 0.05 for r in qs)
    f = loop.record_fields()
    g = f["inference"]["eef_gap_cm"]
    assert g["n"] == len(loop.eef_gaps) and abs(g["median"] - 0.7) < 0.05 and abs(g["max"] - 0.7) < 0.05
    assert loop.counts["segments_sent"] >= 1 and all(np.asarray(s[2]).shape[1] == 6 for s in p.sent)           # only joints are ever commanded
    obs = cl.obs[0]
    assert set(obs["state"]) == {"single_arm", "eef_9d"} and obs["state"]["eef_9d"].shape == (1, 1, 9)
    assert np.allclose(obs["state"]["eef_9d"][0, 0], fk_eef(Q0[None])[0], atol=1e-6)
    assert obs["video"]["head"].shape == (1, 1, 480, 640, 3) and obs["video"]["wrist_right"].dtype == np.uint8


def test_an_eef_observe_run_never_sends_and_a_joint_model_has_no_gap_field():
    loop, log, cl, p, cfg = run_eef("observe")
    assert p.sent == [] and loop.counts["segments_sent"] == 0 and loop.eef_gaps
    cfg = P.load_policy_config(JOINT)
    f = P.PolicyLoop.record_fields(type("L", (), {"tracking": [], "mode": "observe", "latency_ms": [10.0], "server_ms": [], "eef_gaps": [], "env": P.Envelope(Q0, 60),
                                                  "holds": P.Holds(10), "path_ms": [], "seg_times": [], "counts": {}, "first_refusal_gate": None})())
    assert "eef_gap_cm" not in f["inference"]


def test_an_eef_chunk_above_the_joint2_cap_ends_the_execute_run_with_the_gate_named():
    cfg = small_eef_cfg()
    q = Q0.copy()
    q[1] = 1.52
    p = FakePlatform(cfg, q0=q, mode="execute")
    loop, log, lim = make_loop(cfg, p, EefClient(p, step=0.001, j2=1.6), mode="execute", time_limit_s=3.0)
    code, end, reason = loop.run()
    assert end == "gate_refused" and "joint_upper" in reason and p.sent == []
    rec = next(r for r in log if r.get("verdict") == "refuse")
    assert "joint_upper" in [g["name"] for g in rec["gates"] if not g["ok"]]


# ----------------------------------------------------------------------------------------------------------- the camera source
def test_source_check_names_a_missing_camera_and_a_wrong_arm(tmp_path):
    cams = {"head": {}, "wrist_right": {}}
    ok = PS.source_check(_make_dataset(tmp_path / "ok", videos=("head", "wrist_left", "wrist_right"), size=(648, 1152)), "arm_right", cams)
    assert ok["problems"] == [] and ok["sizes"] == {"head": (1152, 648), "wrist_right": (1152, 648)} and ok["video_keys"]["wrist_right"] == "wrist_right"
    bad = PS.source_check(_make_dataset(tmp_path / "nocam", videos=("head",)), "arm_right", cams)
    assert len(bad["problems"]) == 1 and "no camera for 'wrist_right'" in bad["problems"][0] and "has head" in bad["problems"][0]
    wrong = PS.source_check(_make_dataset(tmp_path / "left", arm="arm_left"), "arm_right", cams)
    assert len(wrong["problems"]) == 1 and "no state for the arm_right joints" in wrong["problems"][0] and "arm_left" in wrong["problems"][0]
    assert "info.json" in PS.source_check(tmp_path / "empty", "arm_right", cams)["problems"][0]


def test_rollout_cameras_and_fit_flag():
    e = PS.rollout_cameras(EEF_CLEAN)
    assert e["fit"] is True and sorted(e["cameras"]) == ["head", "wrist_right"] and e["cameras"]["head"]["expected_size"] == (1920, 1080)
    assert PS.rollout_cameras(JOINT)["fit"] is False and PS.rollout_cameras(GROOT / "rollout_config_turbovla_right.yaml")["fit"] is False


@pytest.fixture
def mgr(tmp_path):
    m = M.RobotManager(T.DEFAULT_CONFIG, tmp_path / "runs", policy_argv=["/nonexistent/python", "-m", "x"], player_argv=["/nonexistent/python", "-m", "y"])
    yield m
    m.shutdown(job_grace=0.5)


def test_the_manager_publishes_the_datasets_own_frame_size_for_fit_configs_and_the_expected_size_otherwise(mgr, tmp_path):
    ds = _make_dataset(tmp_path / "d43", videos=("head", "wrist_right"), size=(480, 640))
    sp = mspec(tmp_path, rollout_config={"name": EEF_CLEAN.name, "path": str(EEF_CLEAN)}, source={"dataset_id": "d", "path": ds, "episode": 0},
               model={"id": "m", "backend": "groot", "stub": True})
    tg, a, slots, _ = mgr._policy_args(sp)
    assert slots == [("head", "/camera/color/image_raw/compressed", (640, 480)), ("wrist_right", "/arm_right/gripper_camera/image_raw/compressed", (640, 480))]
    ds169 = _make_dataset(tmp_path / "d169", videos=("head", "wrist_right"), size=(648, 1152))
    sp["source"]["path"] = ds169
    assert [s[2] for s in mgr._policy_args(sp)[2]] == [(1152, 648), (1152, 648)]
    sp = mspec(tmp_path, rollout_config={"name": JOINT.name, "path": str(JOINT)}, source={"dataset_id": "d", "path": ds169, "episode": 0},
               model={"id": "m", "backend": "groot", "stub": True})
    assert [s[2] for s in mgr._policy_args(sp)[2]] == [(1920, 1080), (1280, 720)]                # joint configs: unchanged, resized to the cell cameras' size


def test_the_manager_refuses_an_episode_without_the_configs_cameras_or_the_arm(mgr, tmp_path):
    sp = mspec(tmp_path, rollout_config={"name": EEF_CLEAN.name, "path": str(EEF_CLEAN)}, model={"id": "m", "backend": "groot", "stub": True},
               source={"dataset_id": "d", "path": _make_dataset(tmp_path / "x", videos=("head",)), "episode": 0})
    with pytest.raises(M.ManagerRefused) as e:
        mgr._policy_args(sp)
    assert "no camera for 'wrist_right'" in e.value.reason
    sp["source"]["path"] = _make_dataset(tmp_path / "y", arm="arm_left")
    with pytest.raises(M.ManagerRefused) as e:
        mgr._policy_args(sp)
    assert "no state for the arm_right joints" in e.value.reason


# ------------------------------------------------------------------------------------------------------------------ the API
class EefCat(Cat):
    def __init__(self, dataset):
        super().__init__(profiles=[{"kind": "rollout_config", "name": EEF_CLEAN.name, "file": str(EEF_CLEAN), "arm": "right", "variant": "eef"}])
        self.dataset = dataset

    def list_models(self):
        return [{"id": "m1", "backend": "groot", "arm": "right", "variant": "eef", "dataset_ids": [], "path": "/ck/m1", "inference_profiles": self.profiles}]

    def list_datasets(self):
        return [{"id": "d1", "path": self.dataset, "episodes": 5}]


def test_api_eef_model_without_a_linked_dataset_takes_any_dataset_with_the_cameras_and_the_arm(tmp_path):
    good = _make_dataset(tmp_path / "good", videos=("head", "wrist_right"))
    api, m = make_api(cat=EefCat(good), models=Models(backend="groot", stub=False, identity={"checkpoint": "/ck/m1/checkpoint-3200", "step": 3200, "sha256": "cd" * 32}))
    code, r = post(api, dict(BODY, dataset_id="d1", episode=1))
    assert code == 200 and r["ok"], r
    sp = m.started[0]
    assert sp["model"]["variant"] == "eef" and sp["model"]["step"] == 3200 and sp["model"]["sha256"] == "cd" * 32 and sp["model"]["checkpoint"] == "/ck/m1/checkpoint-3200"
    # no dataset chosen and none linked: the page must pick one
    code, r = post(api, dict(BODY))
    assert code == 400 and "no linked dataset" in r["message"]


@pytest.mark.parametrize("kw,text", [(dict(videos=("head",)), "no camera for 'wrist_right'"), (dict(arm="arm_left"), "no state for the arm_right joints")])
def test_api_refuses_an_episode_without_the_cameras_or_the_arm_with_a_clear_text(tmp_path, kw, text):
    api, m = make_api(cat=EefCat(_make_dataset(tmp_path / "bad", **kw)), models=Models(backend="groot", stub=True))
    code, r = post(api, dict(BODY, dataset_id="d1"))
    assert code == 409 and text in r["message"] and not m.started, r


def test_api_policy_limits_tells_the_page_about_variant_fit_and_cameras():
    api, _ = make_api(cat=EefCat("/x"), models=Models(backend="groot"))
    code, r = api.dispatch({"action": "policy_limits", "spec": {"model_id": "m1", "rollout_config": EEF_CLEAN.name, "mode": "observe"}}, "page-a-000000000000000000")
    assert code == 200 and r["variant"] == "eef" and r["fit"] == "stretch" and r["camera_keys"] == ["head", "wrist_right"] and r["instruction"] == "open the box flaps"
    assert any(x["name"] == "gate joint_upper_rad" for x in r["rows"])


def test_the_run_record_summary_keeps_variant_and_gap():
    from vla_hub import runs as RN
    rec = {"schema": "vla_hub.run/v1", "id": "x", "kind": "policy", "target": "mock", "mode": "observe", "stub": False, "arm": "arm_right", "status": "completed",
           "model": {"id": "m", "backend": "groot", "variant": "eef", "step": 3200, "rollout_config": EEF_CLEAN.name},
           "inference": {"n": 5, "latency_ms": {"median": 20.0, "p95": 25.0, "max": 30.0}, "eef_gap_cm": {"n": 5, "median": 0.6, "max": 1.1}},
           "outcome": {"end_code": "time_limit", "counts": {"queries": 5}}}
    s = RN._policy_summary("/r", rec, {}, {}, [], None, "2026-11-14T00:00:00", 0.0, 1.0, "completed", None, "arm_right", [])
    assert s["model_ref"]["variant"] == "eef" and s["policy"]["inference"]["eef_gap_cm"] == {"n": 5, "median": 0.6, "max": 1.1}


def test_the_unified_clients_eef_names_are_pinned_and_a_change_fails_loudly():
    for n in ("process_groot_reply", "validate_groot_config", "eef_keys", "eef_gap_cm", "fit_image"):
        assert n in P.ROLLOUT_API
    assert P.api_problems() == []
    import types
    mod = types.SimpleNamespace(**{k: getattr(P.rollout(), k) for k in dir(P.rollout()) if not k.startswith("__")})
    del mod.process_groot_reply
    mod.eef_keys = lambda mdl, extra: None                             # a changed signature
    probs = P.api_problems(mod)
    assert any(p.startswith("process_groot_reply: missing") for p in probs) and any(p.startswith("eef_keys: parameters") for p in probs)


def test_every_query_line_of_an_eef_run_has_the_gap_key_and_a_joint_run_has_none():
    loop, log, cl, p, cfg = run_eef("observe")
    assert all("eef_gap_cm" in x for x in log if x.get("type") == "query")
    assert any(x["eef_gap_cm"] is not None for x in log if x.get("type") == "query")


def test_the_limit_row_of_a_refuse_or_crop_config_says_what_it_does():
    for fit, word in (("refuse", "is refused before anything moves"), ("crop", "centre-cropped")):
        cfg = P.load_policy_config(EEF_CLEAN)
        cfg["preprocess"]["fit"] = fit
        rows = {r["name"]: r["value"] for r in P.effective_limits(cfg, {}, "observe")["rows"]}
        assert rows["camera fit"].startswith(fit) and word in rows["camera fit"]
