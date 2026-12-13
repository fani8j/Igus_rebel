import json
import os
import time
from urllib.parse import quote, unquote

import pytest

from vla_hub.catalog import Catalog, MediaError, NotFound
from vla_hub.store import SidecarError


def walk_all(cat):
    """Every public return value of the facade, for the JSON-safety and round-trip tests."""
    out = {"overview": cat.overview(), "datasets": cat.list_datasets(), "models": cat.list_models(), "runs": cat.list_runs(),
           "reports": cat.list_reports(), "sidecar": cat.sidecar()}
    for d in out["datasets"]:
        out[f"eps:{d['id']}"] = cat.dataset_episodes(d["id"])
        for e in out[f"eps:{d['id']}"][:2]:
            out[f"series:{d['id']}:{e['index']}"] = cat.episode_series(d["id"], e["index"], max_points=50)
    for m in out["models"]:
        out[f"model:{m['id']}"] = cat.model_detail(m["id"])
    for r in out["runs"]:
        out[f"run:{r['id']}"] = cat.run_detail(r["id"])
    for rep in out["reports"]:
        if rep["md_files"]:
            out[f"report:{rep['id']}"] = cat.read_report_text(rep["id"])
    return out


def test_everything_is_json_serialisable_without_nan(catalog):
    values = walk_all(catalog)
    assert {"overview", "datasets", "models", "runs", "reports", "sidecar"} <= values.keys()
    for k, v in values.items():
        assert json.loads(json.dumps(v, allow_nan=False)) == v, k


def test_nan_and_numpy_are_cleaned(world):
    from vla_hub.util import jsonable
    import numpy as np
    out = jsonable({"a": np.float32("nan"), "b": [np.int64(3), np.bool_(True), float("-inf")], "c": {1: np.array([[1.5]])}, "d": (1, 2)})
    assert out == {"a": None, "b": [3, True, None], "c": {"1": [[1.5]]}, "d": [1, 2]}
    json.dumps(out, allow_nan=False)
    (world.groot / "logs" / "offline_nan.json").write_text('{"summary": {"all": {"n": 1, "mae": NaN, "mae_hold": Infinity}}}')
    cat = Catalog(world.config())
    cat.update_sidecar("models", "modelZ", {"offline_reports": ["logs/offline_nan.json"]})
    for m in cat.list_models():
        json.dumps(m, allow_nan=False)


def test_ids_round_trip(catalog):
    """ids from list_* (also URL-quoted and back) work in the matching detail call."""
    for d in catalog.list_datasets():
        i = unquote(quote(d["id"], safe=""))
        assert catalog.dataset_episodes(i) is not None
    assert any("/" in d["id"] for d in catalog.list_datasets())          # nested ids exist and work
    for m in catalog.list_models():
        assert catalog.model_detail(unquote(quote(m["id"], safe="")))["id"] == m["id"]
    for r in catalog.list_runs():
        assert catalog.run_detail(r["id"])["id"] == r["id"]
    for rep in catalog.list_reports():
        if rep["md_files"]:
            assert catalog.read_report_text(rep["id"])["id"] == rep["id"]
        else:
            with pytest.raises(NotFound):                                  # a stats-only folder has no markdown
                catalog.read_report_text(rep["id"])


def test_ids_stable_across_instances(world):
    a = [x["id"] for x in Catalog(world.config()).list_datasets()]
    b = [x["id"] for x in Catalog(world.config()).list_datasets()]
    assert a == b


def test_overview(catalog, world):
    o = catalog.overview()
    assert o["counts"]["datasets"] == 6 and o["counts"]["models"] == {"total": 6, "turbovla": 3, "groot": 3}
    assert o["counts"]["runs"]["total"] == 8 and o["counts"]["runs"]["rollout"] == 5 and o["counts"]["reports"] == 3
    assert {r["kind"] for r in o["roots"]} >= {"drive", "datasets", "turbovla_home", "groot_home", "rollout_runs"}
    assert all(r["status"] == "mounted" and r["exists"] for r in o["roots"])
    assert o["store"]["dir"] == str(world.store) and o["store"]["fallback"] is False


def test_overview_flags_missing_roots(world):
    cat = Catalog(world.config(drive_root=str(world.root / "nodrive"), groot_home=str(world.root / "nogroot"),
                               turbovla_home=str(world.root / "notv"), datasets_roots=[str(world.root / "nods")],
                               rollout_runs_dirs=[str(world.root / "noruns")], store_fallback=True))
    o = cat.overview()
    assert all(r["status"] == "missing" for r in o["roots"]) and o["store"]["fallback"] is True
    assert o["counts"]["datasets"] == 0 and o["counts"]["models"]["total"] == 0 and o["counts"]["runs"]["total"] == 2   # the replay record in the store + the real_infer glob
    assert len([w for w in o["warnings"] if "missing" in w]) >= 4
    assert cat.list_datasets() == [] and cat.list_models() == [] and cat.list_reports() == []


def test_reports(catalog):
    reps = {r["id"]: r for r in catalog.list_reports()}
    assert set(reps) == {"results_20261109_x", "results_20261101_csv", "report_20261108.md"}
    a = reps["results_20261109_x"]
    assert (a["kind"], a["title"], a["date"]) == ("folder", "Result X", "2026-11-09")
    assert a["videos"] == ["videos/a.mp4"] and a["stats"]["columns"] == ["run", "queries"] and a["stats"]["n"] == 2
    assert reps["results_20261101_csv"]["stats"]["source"] == "stats.csv" and reps["results_20261101_csv"]["stats"]["rows"] == [{"run": "r1", "queries": "3"}]
    assert reps["report_20261108.md"]["kind"] == "markdown" and reps["report_20261108.md"]["title"] == "A report"
    assert list(reps)[0] == "results_20261109_x"                                   # newest date first
    assert catalog.read_report_text("report_20261108.md")["text"].startswith("# A report")
    assert catalog.read_report_text("results_20261109_x")["text"].startswith("# Result X")
    with pytest.raises(MediaError):
        catalog.read_report_text("results_20261109_x", "../report_20261108.md")
    with pytest.raises(NotFound):
        catalog.read_report_text("nope")


def test_update_sidecar_passthrough_and_validation(catalog):
    e = catalog.update_sidecar("models", "modelZ", {"notes": "hi", "arm": "left"})
    assert e == {"notes": "hi", "arm": "left"}
    m = {x["id"]: x for x in catalog.list_models()}["modelZ"]
    assert m["notes"] == "hi" and m["arm"] == "left" and m["arm_source"] == "sidecar"       # visible immediately (state invalidated)
    with pytest.raises(SidecarError):
        catalog.update_sidecar("models", "modelZ", {"bogus": 1})
    with pytest.raises(ValueError):
        catalog.update_sidecar("runs", "x", {"outcome": "meh"})
    assert catalog.sidecar()["models"]["modelX"]["notes"] == "seeded"                     # seed visible in the editor view


def test_warm_catalog_is_fast_and_uses_cache(world):
    cat = Catalog(world.config())
    t = time.time()
    walk_all(cat)
    cold = time.time() - t
    cat2 = Catalog(world.config())                       # new process: only the disk cache is warm
    m0 = cat2.store.cache.misses
    t = time.time()
    cat2.overview(), cat2.list_datasets(), cat2.list_models(), cat2.list_runs()
    warm = time.time() - t
    assert cat2.store.cache.misses == m0 and cat2.store.cache.hits > 10
    assert warm < 1.0 and cold < 30


def test_nothing_outside_store_is_written(world):
    def snapshot():
        snap = {}
        for tree in (world.drive, world.repo):               # everything the catalog reads; the store lives elsewhere
            snap[str(tree)] = os.lstat(tree).st_mtime_ns
            for root, dirs, files in os.walk(tree):
                for n in dirs + files:
                    p = os.path.join(root, n)
                    st = os.lstat(p)
                    snap[p] = (st.st_mtime_ns, st.st_size)
        return snap
    before = snapshot()
    cat = Catalog(world.config())
    walk_all(cat)
    cat.store.sizes.wait_idle(10)
    cat.update_sidecar("runs", "20261110_100000", {"outcome": "partial"})
    walk_all(cat)
    for kind, i, rel in [("dataset", "ds_clean", "videos/observation.images.head/chunk-000/file-000.mp4"),
                         ("run", "20261110_100000", "images/q00001_head.jpg")]:
        cat.resolve_media(kind, i, rel)
    cat.refresh()
    walk_all(cat)
    assert snapshot() == before
    assert (world.store / "catalog.yaml").is_file() and (world.store / "cache").is_dir()   # ... and the store did get its files


def test_readonly_data_trees_still_work(world):
    """No write permission anywhere outside the store: the catalog must still build (chmod a-w on the data trees)."""
    import stat
    for root, dirs, files in os.walk(world.drive):
        for n in dirs + files:
            p = os.path.join(root, n)
            os.chmod(p, os.stat(p).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    try:
        cat = Catalog(world.config())
        assert len(cat.list_datasets()) == 6 and len(cat.list_models()) == 6
    finally:
        for root, dirs, files in os.walk(world.drive):
            for n in dirs + files:
                p = os.path.join(root, n)
                os.chmod(p, os.stat(p).st_mode | stat.S_IWUSR)


# ------------------------------------------------------------------------------------------------------ media safety
def test_media_ok(catalog, world):
    p = catalog.resolve_media("dataset", "ds_clean", "videos/observation.images.head/chunk-000/file-000.mp4")
    assert p == os.path.realpath(world.datasets / "ds_clean" / "videos" / "observation.images.head" / "chunk-000" / "file-000.mp4")
    assert catalog.resolve_media("run", "20261110_100000", "images/q00001_head.jpg").endswith("q00001_head.jpg")
    assert catalog.resolve_media("run_video", "20261110_100000", "").endswith("20261110_100000.mp4")
    assert catalog.resolve_media("report", "results_20261109_x", "videos/a.mp4").endswith("a.mp4")
    assert catalog.resolve_media("run", "replay_1", "video/head.mp4").endswith("head.mp4")
    ep = catalog.episode_series("ds_clean", 0)["videos"][0]
    assert catalog.resolve_media(ep["media"]["kind"], ep["media"]["id"], ep["media"]["relpath"]) == os.path.realpath(ep["path"])


@pytest.mark.parametrize("rel", ["../ds_aug/videos/observation.images.head/chunk-000/file-000.mp4", "videos/../../ds_aug/meta/info.json",
                                 "videos/observation.images.head/../../../ds_aug/x.mp4", "..", "../..", "./../x.mp4",
                                 "videos\\..\\..\\x.mp4", "..\\x.mp4"])
def test_media_rejects_traversal(catalog, rel):
    with pytest.raises(MediaError) as ei:
        catalog.resolve_media("dataset", "ds_clean", rel)
    assert ei.value.status in (400, 403)


@pytest.mark.parametrize("rel", ["/etc/passwd", "/etc/passwd.mp4", "C:/x.mp4", "\\\\host\\share\\x.mp4", "", "a\x00.mp4", None, 5])
def test_media_rejects_absolute_and_garbage(catalog, rel):
    with pytest.raises(MediaError):
        catalog.resolve_media("dataset", "ds_clean", rel)


def test_media_rejects_bad_extension_and_missing(catalog):
    with pytest.raises(MediaError) as ei:
        catalog.resolve_media("dataset", "ds_clean", "meta/info.json")
    assert ei.value.status == 403
    with pytest.raises(MediaError) as ei:
        catalog.resolve_media("dataset", "ds_clean", "videos/observation.images.head/chunk-000/file-009.mp4")
    assert ei.value.status == 404
    with pytest.raises(MediaError):
        catalog.resolve_media("dataset", "ds_clean", "videos")                        # a directory
    for kind, i in [("dataset", "nope"), ("run", "nope"), ("run", "bag_20261109_202728"), ("run_video", "20261110_110000"),
                    ("report", "nope"), ("report", "report_20261108.md"), ("weird", "x")]:
        with pytest.raises(MediaError):
            catalog.resolve_media(kind, i, "x.mp4")


def test_media_rejects_symlink_escape(catalog, world):
    outside = world.root / "outside"
    outside.mkdir()
    (outside / "secret.mp4").write_bytes(b"secret")
    (outside / "secret.png").write_bytes(b"secret")
    link_dir = world.datasets / "ds_clean" / "videos" / "evil_dir"
    link_dir.symlink_to(outside, target_is_directory=True)
    (world.datasets / "ds_clean" / "videos" / "evil.mp4").symlink_to(outside / "secret.mp4")
    (world.datasets / "ds_clean" / "evil_abs.png").symlink_to("/etc/hostname")
    for rel in ("videos/evil_dir/secret.mp4", "videos/evil.mp4", "videos/evil_dir/secret.png", "evil_abs.png"):
        with pytest.raises(MediaError) as ei:
            catalog.resolve_media("dataset", "ds_clean", rel)
        assert ei.value.status == 403, rel
    # a symlink that stays inside the dataset is fine
    (world.datasets / "ds_clean" / "videos" / "inside.mp4").symlink_to(world.datasets / "ds_clean" / "videos" / "observation.images.head"
                                                                      / "chunk-000" / "file-000.mp4")
    assert catalog.resolve_media("dataset", "ds_clean", "videos/inside.mp4").endswith("file-000.mp4")


def test_media_rejects_sibling_prefix_dir(catalog, world):
    """/x/ds_clean vs /x/ds_clean_evil: a plain startswith() check would accept it."""
    evil = world.datasets / "ds_clean_evil"
    evil.mkdir()
    (evil / "a.mp4").write_bytes(b"x")
    (world.datasets / "ds_clean" / "link.mp4").symlink_to(evil / "a.mp4")
    with pytest.raises(MediaError):
        catalog.resolve_media("dataset", "ds_clean", "link.mp4")
    with pytest.raises(MediaError):
        catalog.resolve_media("dataset", "ds_clean", "../ds_clean_evil/a.mp4")


def test_run_video_symlink_out_of_videos_dir(catalog, world):
    (world.groot / "videos" / "20261110_110000.mp4").symlink_to(world.root / "repo" / "tools" / "x.mp4")
    (world.repo / "tools" / "x.mp4").write_bytes(b"x")
    with pytest.raises(MediaError):
        catalog.resolve_media("run_video", "20261110_110000", "")


def test_warm_builds_the_state_once_and_changes_no_answer(world):
    """Catalog.warm() (called from a background thread at hub start) builds the state like the first read; the answers are identical
    to a catalog that was never warmed, and a refresh() afterwards still rebuilds (a changed source shows up)."""
    cold = Catalog(world.config(), memo_ttl_s=30.0)
    warm = Catalog(world.config(), memo_ttl_s=30.0)
    warm.warm()
    assert warm._state is not None and cold._state is None
    t = warm._state_t
    warm.warm()
    assert warm._state_t == t                             # a second warm-up does not rebuild
    nosize = lambda rows: [{k: v for k, v in r.items() if k != "size_bytes"} for r in rows]      # the sizes are filled in later by a background walk
    assert json.dumps(nosize(warm.list_datasets()), sort_keys=True) == json.dumps(nosize(cold.list_datasets()), sort_keys=True)
    assert json.dumps(warm.list_models(), sort_keys=True) == json.dumps(cold.list_models(), sort_keys=True)
    warm.refresh()
    assert warm._state is None
    warm.warm()
    assert warm._state is not None


def test_warm_also_loads_the_episode_reader(world, monkeypatch):
    """2026-11-26: warm() also does one small parquet read (meta/tasks.parquet of the first dataset that has one), so the first episode
    page does not pay pyarrow's first-read cost; a failing reader never breaks the warm-up."""
    from vla_hub import datasets as dsm
    seen = []
    monkeypatch.setattr(dsm, "warm_reader", lambda cfg, paths: seen.append(list(paths)) or True)
    c = Catalog(world.config(), memo_ttl_s=30.0)
    c.warm()
    assert c._state is not None and len(seen) == 1 and seen[0] and all(isinstance(p, str) for p in seen[0])
    monkeypatch.undo()
    assert dsm.warm_reader(None, ["/nonexistent/x"]) is False
    def boom(cfg=None):
        raise RuntimeError("no reader")
    monkeypatch.setattr(dsm, "lerobot", boom)
    assert dsm.warm_reader(None, ["/nonexistent/x"]) is False
