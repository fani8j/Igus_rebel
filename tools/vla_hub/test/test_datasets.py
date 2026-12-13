import json

import pytest

from vla_hub.catalog import NotFound, Catalog
from vla_hub import datasets as ds
from fixtures import CLEAN_SOURCES


def by_id(cat):
    return {d["id"]: d for d in cat.list_datasets()}


def test_discovery_ids_and_skips(catalog):
    ids = sorted(by_id(catalog))
    assert ids == ["_scratch_x", "ds6", "ds_aug", "ds_clean", "raw_set/rec_a", "raw_v21"]   # masks_folder is not a dataset
    assert all("source_names" not in d for d in catalog.list_datasets())


def test_summary_v3_fields(catalog, world):
    d = by_id(catalog)["ds_clean"]
    assert d["version"] == "v3.0" and d["robot_type"] == "fixture_robot"
    assert (d["episodes"], d["frames"], d["fps"]) == (2, 65, 30)
    assert d["duration_s"] == pytest.approx(65 / 30)
    assert d["tasks"] == ["open the flap"]
    assert d["cameras"] == [{"key": "observation.images.head", "name": "head", "width": 64, "height": 48, "codec": "h264"},
                            {"key": "observation.images.wrist_right", "name": "wrist_right", "width": 64, "height": 48, "codec": "h264"}]
    assert d["arms"] == ["arm_left", "arm_right"] and d["active_arm"] == "arm_right"
    assert d["kind"] == "clean" and d["path"] == str(world.datasets / "ds_clean")
    assert d["provenance"]["parents"] == [str(world.datasets / "raw_set")]
    assert d["provenance"]["parent_ids"] == ["raw_set/rec_a"]      # a parent folder maps to the datasets inside it
    assert "preprocessed from raw_set" in d["provenance"]["summary"]
    assert d["notes"] == "" and d["warnings"] == []


def test_kinds_and_v21_and_6d(catalog):
    ds_ = by_id(catalog)
    assert ds_["ds_aug"]["kind"] == "augmented" and ds_["ds_aug"]["provenance"]["parent_ids"] == ["ds_clean"]
    assert ds_["raw_v21"]["kind"] == "raw" and ds_["raw_v21"]["version"] == "v2.1"
    assert ds_["raw_v21"]["arms"] == ["arm_right"] and ds_["ds6"]["arms"] == ["arm_right"]
    assert ds_["raw_set/rec_a"]["kind"] == "raw"
    assert ds_["_scratch_x"]["kind"] == "scratch"


def test_dataset_episodes_rows(catalog):
    rows = catalog.dataset_episodes("ds_clean")
    assert [r["index"] for r in rows] == [0, 1]
    assert rows[0]["name"] == "ds_clean_ep000"   # the loader label (<folder>_epNNN)
    assert rows[0]["source"] == "mocap_a_ep000" and rows[1]["source"] == "mocap_a_ep001"
    assert (rows[0]["length"], rows[1]["length"]) == (40, 25)
    assert rows[0]["duration_s"] == pytest.approx(40 / 30) and rows[0]["task"] == "open the flap"
    v2 = catalog.dataset_episodes("raw_v21")
    assert [r["source"] for r in v2] == ["real_0000", "real_0001"] and v2[0]["name"] == "real_0000"
    single = catalog.dataset_episodes("ds6")                          # one-episode dataset is named after its folder
    assert single[0]["name"] == "ds6"


def test_episode_series_14d_shared_video(catalog):
    s0, s1 = catalog.episode_series("ds_clean", 0), catalog.episode_series("ds_clean", 1)
    assert s0["fps"] == 30 and s0["frames"] == 40 and len(s0["t"]) == 40 and s0["task"] == "open the flap"
    assert set(s0["arms"]) == {"arm_left", "arm_right"} and s0["active_arm"] == "arm_right"
    assert len(s0["arms"]["arm_right"]["state"]) == 40 and len(s0["arms"]["arm_right"]["state"][0]) == 6
    assert all(v == 0 for v in s0["arms"]["arm_left"]["state"][5])      # inactive arm is all zero
    assert s0["arms"]["arm_right"]["state"][-1][5] == pytest.approx(0.6, abs=1e-4)
    assert s0["joint_names"]["arm_right"][0] == "arm_right_joint1"
    v0 = {v["name"]: v for v in s0["videos"]}
    v1 = {v["name"]: v for v in s1["videos"]}
    assert v0["head"]["path"] == v1["head"]["path"] and v0["head"]["relpath"].endswith("file-000.mp4")   # one shared file
    assert (v0["head"]["from_s"], v0["head"]["to_s"]) == (pytest.approx(0.0), pytest.approx(40 / 30))
    assert (v1["head"]["from_s"], v1["head"]["to_s"]) == (pytest.approx(40 / 30), pytest.approx(65 / 30))
    assert v0["head"]["exists"] and v0["head"]["media"] == {"kind": "dataset", "id": "ds_clean", "relpath": v0["head"]["relpath"]}


def test_episode_series_6d_and_v21(catalog):
    s = catalog.episode_series("ds6", 0)
    assert list(s["arms"]) == ["arm_right"] and s["frames"] == 30
    s = catalog.episode_series("raw_v21", 1)
    assert s["frames"] == 20 and s["videos"][0]["from_s"] == 0.0 and s["videos"][0]["relpath"].endswith("episode_000001.mp4")


def test_decimation(catalog):
    s = catalog.episode_series("ds_clean", 0, max_points=10)
    assert 2 <= s["points"] <= 10 and len(s["t"]) == s["points"] == len(s["arms"]["arm_right"]["action"])
    assert s["decimated_from"] == 40 and s["t"][0] == 0.0 and s["t"][-1] == pytest.approx(39 / 30, abs=1e-3)
    assert all(a < b for a, b in zip(s["t"], s["t"][1:]))
    full = catalog.episode_series("ds_clean", 0, max_points=2000)
    assert full["points"] == 40
    import numpy as np
    from vla_hub.util import decimate_idx
    assert list(decimate_idx(5, 100)) == [0, 1, 2, 3, 4] and len(decimate_idx(10000, 2000)) <= 2000
    assert decimate_idx(10000, 2000)[-1] == 9999 and len(decimate_idx(0, 5)) == 0


def test_unknown_ids_and_episode(catalog):
    with pytest.raises(NotFound):
        catalog.dataset_episodes("nope")
    with pytest.raises(NotFound):
        catalog.episode_series("ds_clean", 99)
    with pytest.raises(NotFound):
        catalog.episode_series("nope", 0)


def test_episode_lru(world):
    cat = Catalog(world.config())
    cat.reader.capacity = 2
    for e in (0, 1, 0):
        cat.episode_series("ds_clean", e)
    cat.episode_series("ds6", 0)
    assert len(cat.reader._lru) == 2


def test_broken_dataset_does_not_break_the_scan(world):
    bad = world.datasets / "broken"
    (bad / "meta").mkdir(parents=True)
    (bad / "meta" / "info.json").write_text("{not json")
    cat = Catalog(world.config())
    d = by_id(cat)["broken"]
    assert d["version"] is None and d["warnings"]
    assert any("broken" in w for w in cat.overview()["warnings"])
    json.dumps(cat.list_datasets(), allow_nan=False)


def test_missing_root(world):
    cat = Catalog(world.config(datasets_roots=[str(world.root / "gone")]))
    assert cat.list_datasets() == []
    assert any("datasets root missing" in w for w in cat.overview()["warnings"])


def test_sidecar_fields_show_up(catalog):
    catalog.update_sidecar("datasets", "ds_clean", {"notes": "good set", "collected_on": "2026-10-31", "collected_by": "op"})
    d = by_id(catalog)["ds_clean"]
    assert (d["notes"], d["collected_on"], d["collected_by"]) == ("good set", "2026-10-31", "op")


def test_strip_variant():
    assert ds.strip_variant("a_ep001__bg1") == "a_ep001" and ds.strip_variant("real_0015__n30") == "real_0015"


def test_size_is_none_until_background_du_done(world):
    cat = Catalog(world.config())
    cat.list_datasets()
    assert cat.store.sizes.wait_idle(10)
    sizes = {d["id"]: d["size_bytes"] for d in cat.list_datasets()}
    assert all(isinstance(v, int) and v > 0 for v in sizes.values())


def test_episode_series_is_json_safe_and_identical_to_a_second_conversion(catalog):
    """episode_series returns the series() output without converting it a second time (a speed change): the answer is already plain JSON
    data, so converting it again must change nothing, and the same call twice gives byte-identical JSON."""
    from vla_hub.util import jsonable
    s = catalog.episode_series("ds_clean", 0)
    assert json.dumps(s, allow_nan=False, sort_keys=True) == json.dumps(jsonable(s), allow_nan=False, sort_keys=True)
    assert json.dumps(catalog.episode_series("ds_clean", 0), sort_keys=True) == json.dumps(s, sort_keys=True)
    assert s["dataset_id"] == "ds_clean" and all(v["media"]["id"] == "ds_clean" for v in s["videos"])
