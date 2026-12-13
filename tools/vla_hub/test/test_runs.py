import json
import os

import pytest

from vla_hub.catalog import NotFound
from fixtures import write_rollout, write_replay_record, write_real_infer
from vla_hub import runs as rn


def runs(cat):
    return {r["id"]: r for r in cat.list_runs()}


def test_kinds_and_ordering(catalog):
    rs = catalog.list_runs()
    assert {r["kind"] for r in rs} == {"rollout", "replay", "rosbag", "gr00t_real_infer"}
    epochs = [r["started_epoch"] if "started_epoch" in r else None for r in rs]
    isos = [r["started_iso"] for r in rs]
    assert isos == sorted(isos, reverse=True)                              # newest first
    assert rs[0]["id"] == "replay_1"


def test_normal_rollout_entry(catalog, world):
    r = runs(catalog)["20261110_100000"]
    assert r["kind"] == "rollout" and r["mode"] == "execute" and r["backend"] == "turbovla"
    assert r["config_name"] == "rollout_config_tvA.yaml" and r["instruction"] == "open the flap" and r["arm"] == "right"
    assert (r["queries"], r["passed"], r["refused"], r["sent"]) == (5, 5, 0, 5)
    assert r["end_code"] == 0 and r["end_reason"] == "max_steps reached" and r["abnormal"] is False and r["has_end"]
    assert r["duration_s"] == pytest.approx(30.0)
    assert r["latency_ms_median"] == pytest.approx(73.0) and r["has_images"] is True and r["replayable"] is True
    assert r["video"] == str(world.groot / "videos" / "20261110_100000.mp4") and r["first_refusal_gate"] is None
    assert r["outcome"] == "unknown" and r["notes"] == "" and r["path"] == str(world.runs / "20261110_100000")
    assert r["model_id"] == "runA-10k" and r["model_link"] == "sha"      # via the pinned sha -> profile -> checkpoint -> run


def test_run_without_end_is_abnormal(catalog):
    r = runs(catalog)["20261110_110000"]
    assert r["has_end"] is False and r["abnormal"] is True and r["end_code"] is None
    assert "no end record" in r["end_reason"] and any("no end record" in w for w in r["warnings"])
    assert (r["queries"], r["passed"], r["refused"], r["sent"]) == (6, 5, 1, 5)
    assert r["first_refusal_gate"] == "first_step"


def test_observe_run_with_refusal(catalog):
    r = runs(catalog)["20261110_120000"]
    assert r["mode"] == "observe" and r["sent"] == 0 and r["end_code"] == 3 and r["abnormal"] is True and r["refused"] == 1


def test_empty_and_garbage_files(catalog):
    e = runs(catalog)["20261110_130000"]
    assert e["queries"] == 0 and e["replayable"] is False and e["abnormal"] is True and any("empty" in w for w in e["warnings"])
    assert e["duration_s"] is None and e["started_iso"].startswith("2026-11-10T13:00:00")        # from the folder name
    g = runs(catalog)["20261110_140000"]
    assert g["queries"] == 2 and any("unparsable" in w for w in g["warnings"]) and g["replayable"] is True


def test_run_detail_series(catalog):
    d = catalog.run_detail("20261110_100000")
    s = d["series"]
    assert s["t"] == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0]) and len(s["state"]) == 5 and len(s["state"][0]) == 6
    assert s["verdict"] == ["pass"] * 5 and s["sent"] == [True] * 5 and s["latency_ms"][0] == 71.0
    assert s["failed_gates"] == [[]] * 5 and s["images"][0] == ["images/q00001_head.jpg"]
    assert s["joint_names"][0] == "arm_right_joint1"
    assert d["gate_limits"]["gates"] == {"first_step_max_rad": 0.05} and d["gate_limits"]["training_range"]["max"] == [1] * 6
    ref = catalog.run_detail("20261110_110000")["series"]
    assert ref["failed_gates"][2] == ["first_step"] and ref["verdict"][2] == "refuse"


def test_run_detail_decimates(world):
    from vla_hub.catalog import Catalog
    write_rollout(world.runs / "20261110_150000", n=500)
    s = Catalog(world.config()).run_detail("20261110_150000")["series"]
    assert s["decimated_from"] == 500 and s["points"] <= 2000
    import vla_hub.runs as r
    cat = Catalog(world.config())
    assert len(r.load_detail(cat._get().run_by_id["20261110_150000"], cat.store, max_points=50)["series"]["t"]) <= 50


def test_rosbag_listed_not_parsed(catalog):
    b = runs(catalog)["bag_20261109_202728"]
    assert b["kind"] == "rosbag" and b["duration_s"] == pytest.approx(9.0) and b["messages"] == 12 and b["queries"] is None
    assert catalog.run_detail("bag_20261109_202728")["series"] is None


def test_real_infer(catalog):
    r = runs(catalog)["real_infer_20261109_190931"]
    assert r["kind"] == "gr00t_real_infer" and r["mode"] == "execute" and r["arm"] == "right" and r["queries"] == 4
    assert r["duration_s"] == pytest.approx(24 / 15) and r["latency_ms_median"] == pytest.approx(102.5)
    assert r["model_id"] == "modelY" and r["model_link"] == "seed" and r["replayable"] is True
    d = catalog.run_detail("real_infer_20261109_190931")["series"]
    assert len(d["state"]) == 4 and d["t"][1] == pytest.approx(8 / 15, abs=1e-3)


def test_real_infer_garbage_never_crashes(world):
    from vla_hub.catalog import Catalog
    p = world.groot / "inference_code_20261109" / "rebel" / "real_infer_logs" / "real_infer_20261109_999999.jsonl"
    p.write_text("not json\n[1,2]\n{\"args\": 5}\n\n")
    cat = Catalog(world.config())
    r = {x["id"]: x for x in cat.list_runs()}["real_infer_20261109_999999"]
    assert r["queries"] == 0 and r["replayable"] is False


def test_replay_record(catalog, world):
    r = runs(catalog)["replay_1"]
    assert r["kind"] == "replay" and r["mode"] == "mock" and r["target"] == "mock" and r["status"] == "completed"
    assert r["duration_s"] == 3.0 and r["end_code"] == 0 and r["end_reason"] == "done" and r["abnormal"] is False
    assert r["video"].endswith("video/head.mp4")
    # a replay has no model; when its source is an inference run, that run and ITS model are shown separately
    assert r["model_id"] is None and r["model_link"] is None and r["source_run_id"] == "20261110_100000" and r["source_model_id"] == "runA-10k"
    assert r["source_text"] == "run 20261110_100000 (state)" and r["signal"] == "state" and r["source_dataset_id"] is None
    d = catalog.run_detail("replay_1")
    assert d["series"]["columns"] == ["arm_right_joint1", "arm_right_joint2"] and len(d["series"]["rows"]) == 30
    assert d["series"]["t"][1] == pytest.approx(0.1) and d["record"]["schema"] == "vla_hub.run/v1"


def test_replay_record_tolerates_missing_keys(world):
    from vla_hub.catalog import Catalog
    d = world.store / "runs" / "bare"
    d.mkdir(parents=True)
    (d / "run.json").write_text("{}")
    broken = world.store / "runs" / "broken"
    broken.mkdir()
    (broken / "run.json").write_text("{oops")
    cat = Catalog(world.config())
    rs = {r["id"]: r for r in cat.list_runs()}
    assert rs["bare"]["kind"] == "replay" and rs["bare"]["duration_s"] is None and rs["bare"]["video"] is None
    assert rs["broken"]["warnings"]
    assert cat.run_detail("bare")["series"] is None
    write_replay_record(world.store, "failed_one", status="failed")
    assert {r["id"]: r for r in Catalog(world.config()).list_runs()}["failed_one"]["abnormal"] is True


def test_sidecar_outcome_and_notes_and_model_override(catalog):
    catalog.update_sidecar("runs", "20261110_130000", {"outcome": "fail", "notes": "arm stuck", "model_id": "modelZ"})
    r = runs(catalog)["20261110_130000"]
    assert (r["outcome"], r["notes"], r["model_id"], r["model_link"]) == ("fail", "arm stuck", "modelZ", "sidecar")
    assert catalog.run_detail("20261110_130000")["outcome"] == "fail"
    catalog.update_sidecar("runs", "20261110_130000", {"model_id": "not_a_model"})      # unknown model id is ignored for the link
    assert runs(catalog)["20261110_130000"]["model_id"] is None


def test_unknown_run(catalog):
    with pytest.raises(NotFound):
        catalog.run_detail("nope")


def test_cache_reused_and_invalidated_for_runs(world):
    from vla_hub.catalog import Catalog
    cat = Catalog(world.config())
    cat.list_runs()
    h0, m0 = cat.store.cache.hits, cat.store.cache.misses
    cat.list_runs()
    assert cat.store.cache.misses == m0 and cat.store.cache.hits > h0
    with open(world.runs / "20261110_100000" / "queries.jsonl", "a") as f:
        f.write(json.dumps({"type": "query", "idx": 6, "t_wall": 1.0, "verdict": "pass", "sent": True, "state": [0] * 6}) + "\n")
    assert {r["id"]: r for r in cat.list_runs()}["20261110_100000"]["queries"] == 6
    assert cat.store.cache.misses == m0 + 1


def test_ts_from_name():
    assert rn.ts_from_name("20261110_020124") is not None and rn.ts_from_name("bag_20261109_202728") is not None
    assert rn.ts_from_name("whatever") is None


def test_duplicate_run_ids_across_dirs(world):
    from vla_hub.catalog import Catalog
    other = world.root / "runs2"
    write_rollout(other / "20261110_100000", n=2)
    cat = Catalog(world.config(rollout_runs_dirs=[str(world.runs), str(other)]))
    ids = [r["id"] for r in cat.list_runs()]
    assert "20261110_100000" in ids and "d1~20261110_100000" in ids and len(set(ids)) == len(ids)
    assert cat.run_detail("d1~20261110_100000")["queries"] == 2


def test_replay_of_a_dataset_episode_has_no_model_and_names_its_source(catalog, world):
    import json
    d = write_replay_record(world.store, "replay_ds")
    rec = json.loads((d / "run.json").read_text())
    rec["source"] = {"type": "dataset", "dataset_path": str(world.datasets / "ds_clean"), "episode": 1, "signal": "action"}
    (d / "run.json").write_text(json.dumps(rec))
    catalog.refresh()
    r = runs(catalog)["replay_ds"]
    assert r["model_id"] is None and r["source_model_id"] is None and r["source_run_id"] is None
    assert r["source_dataset_id"] == "ds_clean" and r["source_text"] == "dataset ds_clean episode 1 (action)" and r["target"] == "mock" and r["arm"] == "right"
    # a model override in the sidecar is ignored for a replay
    catalog.update_sidecar("runs", "replay_ds", {"model_id": "runA-10k", "outcome": "success"})
    assert runs(catalog)["replay_ds"]["model_id"] is None
    assert runs(catalog)["replay_ds"]["outcome"] == "success"
