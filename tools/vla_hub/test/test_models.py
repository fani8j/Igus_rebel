import json
import os

import pytest

from vla_hub.catalog import NotFound, Catalog
from vla_hub import models as md
from fixtures import SHA_A, make_turbovla_run, make_groot_checkpoint


def models(cat):
    return {m["id"]: m for m in cat.list_models()}


def test_turbovla_scan_basic(catalog, world):
    m = models(catalog)["runA-10k"]
    assert m["backend"] == "turbovla" and m["arm"] == "right" and m["set"] == "setA"
    assert [s["step"] for s in m["steps"]] == [2000, 10000]
    assert m["steps"][0]["size_bytes"] == 128 and {f["name"] for f in m["steps"][0]["files"]} == {
        "steps_2000_pytorch_model.pt", "steps_2000_ema_pytorch_model.pt"}
    assert m["progress"]["phase"] == "complete" and m["size_bytes"] == 4 * 64
    assert m["train_episodes"] == ["mocap_a_ep000__bg1", "mocap_a_ep001"] and m["heldout_episodes"] == ["mocap_a_ep001"]
    assert [v["step"] for v in m["validation"]] == [2000, 10000] and m["validation"][0]["mae_rad"] == pytest.approx(0.05)
    assert "set_root" not in m and "offline_episodes" not in m
    nested = models(catalog)["runB-10k"]
    assert nested["set"] == os.path.join("setB", "variant")           # nested layouts are found, `data` dirs are not walked


def test_offline_rows_best_and_variants(catalog):
    m = models(catalog)["runA-10k"]
    rows = m["offline"]["rows"]
    prim = {r["step"]: r for r in rows if r["variant"] is None}
    assert prim[10000]["model_over_hold"] == pytest.approx(1.2) and prim[2000]["model_over_hold"] == pytest.approx(1.5)
    assert prim[10000]["both_pass"] == pytest.approx(0.69) and prim[10000]["limits_rad"]["first_step"] == 0.15
    assert any(r["variant"] == "still0.05" for r in rows)
    assert m["offline"]["best"]["step"] == 10000 and m["offline"]["best"]["model_over_hold"] == pytest.approx(1.2)   # variant 9.9 ignored


def test_offline_summary_only_eval(catalog):
    m = models(catalog)["runB-10k"]
    r = [x for x in m["offline"]["rows"] if x["step"] == 10000][0]
    assert r["source"] == "summary" and r["model_over_hold"] == pytest.approx(0.08 / 0.05)
    no_eval = models(catalog)["runC-smoke"]
    assert no_eval["offline"] == {"rows": [], "best": None}


def test_model_detail_episodes_and_curve(catalog):
    d = catalog.model_detail("runA-10k")
    eps = [e for e in d["offline_episodes"] if e["step"] == 10000 and e["variant"] is None]
    assert {e["episode"] for e in eps} >= {"mocap_a_ep001", "group:front"}      # per-episode keys mapped to names via report.json
    c = d["training_curve"]
    assert c["n"] == 51 and 2 <= len(c["points"]) <= 300 and c["validation"] == [[51, 0.02]]
    json.dumps(d, allow_nan=False)
    with pytest.raises(NotFound):
        catalog.model_detail("nope")


def test_curve_is_decimated(world):
    run = make_turbovla_run(world.tv, "setD", "runD", ["a"], ["b"], no_eval=True)
    big = "".join(json.dumps({"step": i, "action_dit_loss": 1.0 / i}) + "\n" for i in range(1, 5001))
    (run / "metrics.jsonl").write_text(big + "garbage line\n")
    c = Catalog(world.config()).model_detail("runD")["training_curve"]
    assert c["n"] == 5000 and len(c["points"]) <= 300 and c["points"][0][0] == 1 and c["points"][-1][0] == 5000


def test_auto_link_source_dataset(catalog):
    m = models(catalog)["runA-10k"]
    assert (m["dataset_ids"], m["dataset_link"]) == (["ds_clean"], "auto")
    assert "source_dataset" in m["dataset_link_basis"]
    assert catalog.model_detail("runA-10k")["source_datasets"][0].endswith("ds_clean")


def test_auto_link_overlap_prefers_clean_over_augmented(catalog):
    m = models(catalog)["runB-10k"]          # no source_dataset: names overlap with ds_clean AND ds_aug (same sources)
    assert (m["dataset_ids"], m["dataset_link"]) == (["ds_clean"], "auto")
    assert m["dataset_overlap"]["ds_clean"] == 2 and m["dataset_overlap"]["ds_aug"] == 2
    assert "overlap" in m["dataset_link_basis"]
    c = models(catalog)["runC-smoke"]
    assert c["dataset_ids"] == [] and c["dataset_link"] == "none"


def test_overlap_picks_best_overlap_and_ignores_variant_suffix(world):
    make_turbovla_run(world.tv, "setE", "runE", ["real_0000__n30"], ["real_0001"], no_eval=True)
    m = {x["id"]: x for x in Catalog(world.config()).list_models()}["runE"]
    assert m["dataset_ids"] == ["raw_v21"] and m["dataset_link"] == "auto"


def test_sidecar_link_overrides_auto(catalog):
    catalog.update_sidecar("models", "runA-10k", {"dataset_ids": ["ds_aug"]})
    m = models(catalog)["runA-10k"]
    assert (m["dataset_ids"], m["dataset_link"]) == (["ds_aug"], "sidecar")
    catalog.update_sidecar("models", "runA-10k", {"dataset_ids": []})        # explicit empty = no link
    assert models(catalog)["runA-10k"]["dataset_link"] == "none"
    assert {d["id"]: d for d in catalog.list_datasets()}["ds_clean"]["used_by_models"] == ["modelX", "runB-10k"]


def test_used_by_models(catalog):
    d = {x["id"]: x for x in catalog.list_datasets()}
    assert d["ds_clean"]["used_by_models"] == ["modelX", "runA-10k", "runB-10k"]      # modelX via the seed
    assert d["ds_aug"]["used_by_models"] == []


def test_groot_models_and_seed(catalog, world):
    ms = models(catalog)
    x = ms["modelX"]
    assert x["backend"] == "groot" and x["arm"] == "right" and x["arm_source"] == "sidecar"      # seed counts as sidecar-ish default
    assert x["steps"][0]["step"] == 100 and x["steps"][0]["variant"] is None and x["steps"][0]["size_bytes"] > 100
    assert x["progress"]["max_steps"] == 100 and x["train_dataset_name"] == "gr00t_ds_copy"
    assert x["dataset_ids"] == ["ds_clean", "does_not_exist"] and x["dataset_link"] == "sidecar" and x["dataset_link_basis"] == "seed"
    assert x["notes"] == "seeded"
    y = ms["modelY"]                                      # nested variant folder, arm derived from the modality keys
    assert y["steps"][0]["variant"] == "varY" and y["arm"] == "left" and y["arm_source"] == "derived"
    assert any("does_not_exist" in w for w in catalog.overview()["warnings"])      # kept but reported


def test_groot_offline_reports_via_seed_and_by_name(catalog):
    x = models(catalog)["modelX"]["offline"]
    assert len(x["rows"]) == 1 and x["rows"][0]["source"] == "offline_json" and x["rows"][0]["model_over_hold"] == pytest.approx(0.4)
    assert x["rows"][0]["groups"]["oct29"]["model_over_hold"] == 0.5 and x["best"]["eval"] == "offline_x"
    z = models(catalog)["modelZ"]["offline"]          # offline_named.json mentions modelZ -> attached automatically
    assert z["rows"][0]["source"] == "offline_json(auto)" and z["rows"][0]["model_over_hold"] == pytest.approx(0.9)
    assert models(catalog)["modelY"]["offline"]["rows"] == []          # offline_x.json is NOT attached without a link
    catalog.update_sidecar("models", "modelY", {"offline_reports": ["logs/offline_x.json", "logs/missing.json"]})
    y = models(catalog)["modelY"]["offline"]["rows"]
    assert len(y) == 1                                                 # a missing report is skipped (and reported)
    assert any("missing.json" in w for w in catalog.overview()["warnings"])


def test_groot_curve(catalog):
    d = catalog.model_detail("modelX")
    assert d["training_curve"]["n"] == 10 and d["training_curve"]["metric"] == "loss"


def test_inference_profiles_by_path_and_sha(catalog):
    p = models(catalog)["runA-10k"]["inference_profiles"]
    prof = [x for x in p if x["kind"] == "profile"][0]
    assert (prof["name"], prof["step"], prof["ema"], prof["match"], prof["sha256_pinned"]) == ("pA", 2000, True, "path", True)
    cfg = [x for x in p if x["kind"] == "rollout_config"][0]
    assert cfg["name"] == "rollout_config_tvA.yaml" and cfg["match"] == "sha"
    seeded = models(catalog)["modelX"]["inference_profiles"]
    assert [(x["name"], x["match"]) for x in seeded] == [("rollout_config_x.yaml", "seed")]
    assert models(catalog)["runB-10k"]["inference_profiles"] == []


def test_profile_parser(world):
    cfg = world.config()
    (prof,) = md.parse_profiles(cfg)
    assert prof["checkpoint"].startswith(cfg.turbovla_home) and prof["sha256"] == SHA_A and prof["description"] == "Profile pA"


def test_real_runs_aggregate(catalog):
    catalog.update_sidecar("runs", "20261110_100000", {"outcome": "success"})
    a = models(catalog)["runA-10k"]["real_runs"]
    assert a["count"] == 1 and a["execute"] == 1 and a["completed"] == 1 and a["outcomes"]["success"] == 1   # the replay of this run is not counted
    catalog.update_sidecar("runs", "replay_1", {"outcome": "fail"})
    assert models(catalog)["runA-10k"]["real_runs"]["outcomes"]["fail"] == 0          # nor is its outcome
    x = models(catalog)["modelX"]["real_runs"]
    assert (x["count"], x["execute"], x["observe"], x["unfinished"], x["refused"]) == (2, 1, 1, 1, 1)
    assert x["outcomes"]["unknown"] == 2


def test_run_stats_per_model(catalog, world):
    from fixtures import write_replay_record
    write_replay_record(world.store, "replay_failed", source_run="20261110_100000", status="failed")
    d = write_replay_record(world.store, "replay_no_track", source_run="20261110_100000")
    rec = json.loads((d / "run.json").read_text())
    rec["replay"] = {"duration_s": 3.0}                                           # no tracking error in this record
    (d / "run.json").write_text(json.dumps(rec))
    catalog.refresh()
    catalog.update_sidecar("runs", "20261110_100000", {"outcome": "success"})
    catalog.update_sidecar("runs", "replay_failed", {"outcome": "fail"})
    s = models(catalog)["runA-10k"]["run_stats"]
    assert s["inference"] == {"count": 1, "ended": {"completed": 1, "stopped": 0, "refused": 0, "failed": 0, "unfinished": 0, "not_recorded": 0}}
    assert s["replays"]["count"] == 3 and s["replays"]["ended"]["completed"] == 2 and s["replays"]["ended"]["failed"] == 1
    assert s["outcomes"] == {"success": 1, "partial": 0, "fail": 1, "unknown": 2}                   # replays of its runs are counted here, not in real_runs
    assert s["tracking_error_deg"]["n"] == 2 and s["tracking_error_deg"]["mean"] == pytest.approx(0.5) and s["tracking_error_deg"]["max"] == pytest.approx(0.5)
    assert s["inference_ms"]["n"] == 1 and s["inference_ms"]["mean"] == pytest.approx(73.0)         # median of 71..75
    assert models(catalog)["runA-10k"]["real_runs"]["count"] == 1                                  # unchanged: replays are not real runs


def test_run_stats_without_data_are_none_not_zero(catalog):
    s = models(catalog)["runC-smoke"]["run_stats"]
    assert s["inference"]["count"] == 0 and s["replays"]["count"] == 0
    assert s["tracking_error_deg"] == {"n": 0, "mean": None, "max": None, "rms_n": 0, "rms_mean": None} and s["inference_ms"]["mean"] is None
    assert s["policy"] == {"count": 0, "stub": 0, "modes": {"observe": 0, "execute": 0}, "ended": {}, "status": {"completed": 0, "stopped": 0, "refused": 0, "failed": 0}, "segments_sent": 0}      # phase 5 stage 2: model runs
    x = models(catalog)["modelX"]["run_stats"]            # rollouts without a latency number are not averaged in; no replay -> no tracking error
    assert x["inference"]["count"] == 2 and x["inference"]["ended"]["unfinished"] == 1 and x["inference"]["ended"]["refused"] == 1
    assert x["tracking_error_deg"]["n"] == 0 and x["inference_ms"]["n"] == 2


def test_run_stats_pure_function_skips_non_numbers():
    from vla_hub.catalog import model_run_stats
    runs = [{"id": "a", "kind": "gr00t_real_infer", "model_id": "m", "latency_ms_median": float("nan")},
            {"id": "b", "kind": "rollout", "model_id": "m", "has_end": True, "end_code": 0, "abnormal": False, "latency_ms_median": 10.0},
            {"id": "c", "kind": "replay", "model_id": None, "source_model_id": "m", "status": "stopped", "replay": {"worst_track_err_deg": "x"}},
            {"id": "d", "kind": "replay", "model_id": None, "source_model_id": "other", "status": "completed", "replay": {"worst_track_err_deg": 9.0}}]
    s = model_run_stats("m", runs, lambda rid: "success" if rid == "b" else "weird")
    assert s["inference"]["count"] == 2 and s["inference"]["ended"]["not_recorded"] == 1 and s["inference"]["ended"]["completed"] == 1
    assert s["replays"]["count"] == 1 and s["replays"]["ended"]["stopped"] == 1
    assert s["outcomes"] == {"success": 1, "partial": 0, "fail": 0, "unknown": 2}
    assert s["tracking_error_deg"]["n"] == 0 and s["inference_ms"] == {"n": 1, "mean": 10.0, "min": 10.0, "max": 10.0, "median": 10.0, "p95": None}


def test_missing_roots_never_raise(world):
    cat = Catalog(world.config(turbovla_home=str(world.root / "no1"), groot_home=str(world.root / "no2"),
                               rollout_runs_dirs=[str(world.root / "no3")], datasets_roots=[str(world.root / "no4")]))
    assert cat.list_models() == []
    w = " | ".join(cat.overview()["warnings"])
    assert "turbovla home missing" in w and "groot checkpoints dir missing" in w and "rollout runs dir missing" in w
    assert cat.list_reports() == []


def test_link_loops_and_dead_links_do_not_break_the_catalog(world, tmp_path):
    """2026-12-01: an offload left checkpoints/<m>/checkpoint-N -> ~/gr00t_models/<m>/checkpoint-N while ~/gr00t_models/<m> pointed back
    to checkpoints/<m>: a link loop (ELOOP).  DirEntry.is_dir() raised, and every catalog page answered 500.  Now the model is skipped
    with a warning naming it, and the other models still list."""
    ck = world.groot / "checkpoints"
    home = tmp_path / "home_models"
    home.mkdir()
    (ck / "loopy").mkdir()
    os.symlink(home / "loopy" / "checkpoint-6000", ck / "loopy" / "checkpoint-6000")
    os.symlink(ck / "loopy", home / "loopy")                                  # the loop
    os.symlink(ck / "selfref", ck / "selfref")                                # a model folder that is a loop by itself
    (ck / "deadlink").mkdir()
    os.symlink(tmp_path / "gone" / "checkpoint-100", ck / "deadlink" / "checkpoint-100")
    with pytest.raises(OSError):
        os.stat(ck / "loopy" / "checkpoint-6000")                             # the fixture really is a loop
    cat = Catalog(world.config())
    ms = models(cat)
    assert "modelX" in ms and "modelY" in ms
    assert not {"loopy", "selfref", "deadlink"} & set(ms)
    w = " | ".join(cat.overview()["warnings"])
    assert "model loopy: checkpoint-6000 is a link that cannot be opened" in w
    assert "model selfref: its folder is a link that cannot be opened" in w
    assert "model deadlink: checkpoint-100 is a link that cannot be opened" in w
    assert cat.list_datasets() is not None and cat.list_runs() is not None
