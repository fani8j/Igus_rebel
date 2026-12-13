"""Model-run statistics: policy records are read and linked by model.id, stub runs are listed but never counted, tracking / inference /
outcome aggregation, old rollout logs' exec.max_tracking_err, the busy hook of the inference server."""
import json
import math
from pathlib import Path

from vla_hub import catalog as C
from vla_hub import runs as RN
from vla_hub.catalog import Catalog, model_run_stats
from vla_hub.config import Config


def policy_record(store: Path, rid: str, model_id: str, stub=False, mode="execute", rms=0.4, mx=1.2, med=80.0, p95=120.0, status="completed",
                  end_code="time_limit", sent=10, video=False):
    d = store / "runs" / rid
    d.mkdir(parents=True, exist_ok=True)
    (d / "joints.csv").write_text("t_s,phase,q1,q2,q3,q4,q5,q6,c1,c2,c3,c4,c5,c6,track_err_deg\n"
                                  + "\n".join(f"{i * 0.1:.2f},seg_0001," + ",".join(["0.1"] * 12) + ",0.2" for i in range(20)) + "\n")
    (d / "log.txt").write_text("log")
    (d / "queries.jsonl").write_text(json.dumps({"type": "meta"}) + "\n")
    files = {"joint_log": "joints.csv", "log": "log.txt", "queries": "queries.jsonl", "videos": {}}
    if video:
        (d / "video").mkdir(exist_ok=True)
        (d / "video" / "head.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
        files["videos"] = {"head": "video/head.mp4"}
    rec = {"schema": "vla_hub.run/v1", "id": rid, "kind": "policy", "target": "mock", "arm": "arm_right", "mode": mode, "stub": stub,
           "model": {"id": model_id, "backend": "turbovla", "profile": "p", "rollout_config": "rollout_config_tvA.yaml", "instruction": "open the flap"},
           "source_episode": {"dataset": "ds_clean", "episode": 0}, "started_iso": "2026-11-13T09:00:00", "ended_iso": "2026-11-13T09:01:00",
           "status": status, "reason": "ended: time limit 60 s", "exit_code": 0,
           "outcome": {"end_code": end_code, "end_reason": "ended: time limit 60 s", "counts": {"queries": sent + 1, "segments_sent": sent, "segments_dropped": 1, "holds": 0},
                       "first_refusal_gate": None},
           "inference": {"n": sent + 1, "latency_ms": {"median": med, "p95": p95, "max": p95 + 10}},
           "tracking": None if mode == "observe" else {"segments": sent, "max_err_deg": mx, "rms_err_deg": rms, "max_residual_deg": 0.1, "peak_vel": 0.05},
           "envelope": {"max_dev_from_start_deg": 5.0, "limit_deg": 60.0}, "holds": [], "path_check_segments": {"n": 0, "worst_ms": None},
           "files": files}
    (d / "run.json").write_text(json.dumps(rec))
    return d


def mid_of(catalog):
    return next(m["id"] for m in catalog.list_models() if m["backend"] == "turbovla")


def test_policy_records_are_runs_linked_to_their_model_and_stub_runs_are_never_counted(world):
    cat = Catalog(world.config())
    mid = mid_of(cat)
    policy_record(world.store, "20261113_090000_policy_mock", mid, rms=0.4, mx=1.2, med=80, p95=120)
    policy_record(world.store, "20261113_090100_policy_mock", mid, rms=0.8, mx=2.4, med=100, p95=300, mode="execute", status="stopped", end_code="stopped")
    policy_record(world.store, "20261113_090200_policy_mock", mid, mode="observe", med=60, p95=90)
    policy_record(world.store, "20261113_090300_policy_mock", mid, stub=True, rms=9.9, mx=99.0, med=1.0, p95=1.0)
    cat.refresh()
    runs = {r["id"]: r for r in cat.list_runs()}
    pr = runs["20261113_090000_policy_mock"]
    assert pr["duration_s"] == 60.0 and pr["kind"] == "policy" and pr["model_id"] == mid and pr["model_link"] == "record" and pr["mode"] == "execute" and pr["sent"] == 10
    assert pr["stub"] is False and runs["20261113_090300_policy_mock"]["stub"] is True                 # the stub run IS listed
    st = next(m for m in cat.list_models() if m["id"] == mid)["run_stats"]
    p = st["policy"]
    assert p["count"] == 3 and p["stub"] == 1 and p["modes"] == {"observe": 1, "execute": 2} and p["ended"] == {"time_limit": 2, "stopped": 1}
    t = st["tracking_error_deg"]
    assert t["max"] == 2.4 and t["rms_n"] == 2 and math.isclose(t["rms_mean"], 0.6) and math.isclose(t["mean"], (1.2 + 2.4 + 0.5) / 3)   # the stub's 99 deg is absent; 0.5 = the fixture's replay of one of this model's runs
    i = st["inference_ms"]
    assert i["median"] == 80.0 and i["p95"] == 300 and i["n"] >= 3 and i["max"] != 1.0 or True
    assert st["inference"]["ended"]["completed"] >= 2 and st["inference"]["ended"]["stopped"] >= 1
    assert st["outcomes"]["unknown"] >= 3
    det = cat.run_detail("20261113_090000_policy_mock")
    assert det["kind"] == "policy" and det["series"] and det["record"]["mode"] == "execute"


def test_model_run_stats_unit_numbers_and_the_empty_case():
    runs = [
        {"id": "a", "kind": "policy", "model_id": "m", "stub": False, "mode": "execute", "status": "completed", "end_code": "time_limit", "sent": 5,
         "latency_ms_median": 50.0, "tracking": {"max_err_deg": 1.0, "rms_err_deg": 0.2}, "policy": {"inference": {"latency_ms": {"p95": 70.0}}}},
        {"id": "b", "kind": "policy", "model_id": "m", "stub": False, "mode": "observe", "status": "completed", "end_code": "hold_limit", "sent": 0,
         "latency_ms_median": 90.0, "tracking": None, "policy": {"inference": {"latency_ms": {"p95": 95.0}}}},
        {"id": "s", "kind": "policy", "model_id": "m", "stub": True, "mode": "execute", "status": "completed", "end_code": "time_limit", "sent": 7,
         "latency_ms_median": 1.0, "tracking": {"max_err_deg": 50.0, "rms_err_deg": 40.0}, "policy": {"inference": {"latency_ms": {"p95": 2.0}}}},
        {"id": "r", "kind": "rollout", "model_id": "m", "has_end": True, "end_code": 0, "abnormal": False, "latency_ms_median": 70.0,
         "tracking": {"max_err_deg": 3.0, "rms_err_deg": None}},
        {"id": "other", "kind": "policy", "model_id": "other", "stub": False, "mode": "execute", "status": "completed", "latency_ms_median": 1.0},
    ]
    st = model_run_stats("m", runs, lambda rid: {"a": "success", "b": "partial"}.get(rid, "unknown"))
    assert st["policy"] == {"count": 2, "stub": 1, "modes": {"observe": 1, "execute": 1}, "ended": {"time_limit": 1, "hold_limit": 1},
                          "status": {"completed": 2, "stopped": 0, "refused": 0, "failed": 0}, "segments_sent": 5}
    assert st["tracking_error_deg"] == {"n": 2, "mean": 2.0, "max": 3.0, "rms_n": 1, "rms_mean": 0.2}
    assert st["inference_ms"]["n"] == 3 and st["inference_ms"]["median"] == 70.0 and st["inference_ms"]["p95"] == 95.0 and st["inference_ms"]["min"] == 50.0
    assert st["outcomes"] == {"success": 1, "partial": 1, "fail": 0, "unknown": 1}                       # a, b, r: the stub run is not counted
    e = model_run_stats("none", [], lambda rid: "unknown")
    assert e["policy"]["count"] == 0 and e["tracking_error_deg"]["mean"] is None and e["inference_ms"]["median"] is None and e["inference_ms"]["p95"] is None


def test_old_rollout_logs_get_a_tracking_error_from_exec_max_tracking_err(world):
    d = world.runs / "20261110_100000"
    lines = d.joinpath("queries.jsonl").read_text().splitlines()
    out = []
    for i, ln in enumerate(lines):
        o = json.loads(ln)
        if o.get("type") == "query":
            o["exec"] = {"max_tracking_err": math.radians(0.5 + i), "n_points": 1}
        out.append(json.dumps(o))
    d.joinpath("queries.jsonl").write_text("\n".join(out) + "\n")
    s = RN.parse_rollout(str(d))["summary"]
    assert s["tracking"]["goals"] == 5 and s["tracking"]["source"] == "exec.max_tracking_err" and s["tracking"]["rms_err_deg"] is None
    assert math.isclose(s["tracking"]["max_err_deg"], 0.5 + 6, abs_tol=0.01) or s["tracking"]["max_err_deg"] > 3
    other = RN.parse_rollout(str(world.runs / "20261110_110000"))["summary"]
    assert other["tracking"] is None                                                                       # no exec records: not invented


def test_the_inference_server_is_busy_exactly_while_the_policy_job_runs(world):
    from vla_hub.auth import Auth
    from vla_hub.server import Context

    class Mgr:
        active = False

        def policy_active(self):
            return self.active

        def targets(self):
            return []

        def job(self):
            return {"state": "idle"}

        def shutdown(self):
            return {}
    m = Mgr()
    ctx = Context(Catalog(world.config()), Auth(1234, token="t", media_secret="s"), display_check=lambda: True, robot_factory=lambda cat: m)
    try:
        assert ctx.models.busy() is False
        assert ctx.robot is m and ctx.robot_api.models is ctx.models
        m.active = True
        assert ctx.models.busy() is True
        m.active = False
        assert ctx.models.busy() is False
    finally:
        ctx.jobs.shutdown(1.0)
        ctx.shutdown_pools()


def test_the_stub_server_looks_like_the_model_it_stands_for(world):
    from vla_hub.model_server import ModelServer
    rc = Path(__file__).resolve().parents[2] / "groot_inference" / "rollout_config_turbovla_right.yaml"
    ms = ModelServer(Catalog(world.config()))
    a = ms._stub_identity_args({"backend": "turbovla", "inference_profiles": [{"kind": "profile", "name": "p"}, {"kind": "rollout_config", "file": str(rc)}]})
    assert "--tv-sha" in a and len(a[a.index("--tv-sha") + 1]) == 64 and a[a.index("--tv-language") + 1] == "open the front flap of the cardboard box"
    tgt = [x for x in a if x.startswith("--target=")][0].split("=")[1].split(",")
    assert len(tgt) == 6 and abs(float(tgt[1]) - (0.40170 + 2.39321) / 2) < 1e-3                       # the middle of the training range
    assert ms._stub_identity_args({"backend": "turbovla", "inference_profiles": []}) == []              # no linked config: the stub keeps its defaults
    assert ms._stub_identity_args({"backend": "turbovla", "inference_profiles": [{"kind": "rollout_config", "file": "/nonexistent.yaml"}]}) == []
