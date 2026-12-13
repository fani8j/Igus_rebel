import json
import os
import threading

import pytest
import yaml

from vla_hub.store import Cache, Sidecar, SidecarError, SizeService, Store, validate_fields
from vla_hub.util import file_sig


def test_nothing_created_before_first_write(tmp_path):
    s = Store(tmp_path / "st")
    s.sidecar.load()
    s.sidecar.entries("models")
    assert not (tmp_path / "st").exists()


def test_sidecar_update_validation(tmp_path):
    sc = Sidecar(tmp_path / "st")
    with pytest.raises(SidecarError):
        sc.update("nope", "x", {"notes": "a"})
    with pytest.raises(SidecarError):
        sc.update("models", "x", {"bogus": 1})
    with pytest.raises(SidecarError):
        sc.update("runs", "r", {"outcome": "great"})
    with pytest.raises(SidecarError):
        sc.update("runs", "r", {"notes": 5})
    with pytest.raises(SidecarError):
        sc.update("runs", "r", {"notes": "x" * 5000})
    with pytest.raises(SidecarError):
        sc.update("models", "m", {"dataset_ids": "not a list"})
    with pytest.raises(SidecarError):
        sc.update("models", "m", {"dataset_ids": ["ok", ""]})
    with pytest.raises(SidecarError):
        sc.update("models", "m", {"arm": "middle"})
    with pytest.raises(SidecarError):
        sc.update("models", "", {"notes": "a"})
    with pytest.raises(SidecarError):
        sc.update("models", "a\x00b", {"notes": "a"})
    with pytest.raises(SidecarError):
        sc.update("models", "m", "notes")
    assert not sc.path.exists()                                   # every refusal happened before any write


def test_sidecar_roundtrip_and_removal(tmp_path):
    sc = Sidecar(tmp_path / "st")
    e = sc.update("runs", "r1", {"outcome": "success", "notes": "ünï ✓", "model_id": "m"})
    assert e == {"outcome": "success", "notes": "ünï ✓", "model_id": "m"}
    assert yaml.safe_load(sc.path.read_text())["runs"]["r1"]["notes"] == "ünï ✓"
    sc2 = Sidecar(tmp_path / "st")                                # fresh reader sees it
    assert sc2.entry("runs", "r1")["outcome"] == "success"
    sc.update("runs", "r1", {"notes": None, "model_id": None})
    assert sc.entry("runs", "r1") == {"outcome": "success"}
    sc.update("runs", "r1", {"outcome": None})
    assert "r1" not in sc.load()["runs"]


def test_sidecar_atomic_write_keeps_old_file_on_failure(tmp_path, monkeypatch):
    sc = Sidecar(tmp_path / "st")
    sc.update("datasets", "d", {"notes": "old"})
    before = sc.path.read_text()
    real_replace = os.replace

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        sc.update("datasets", "d", {"notes": "new"})
    monkeypatch.setattr(os, "replace", real_replace)
    assert sc.path.read_text() == before
    assert sc.entry("datasets", "d")["notes"] == "old"


def test_sidecar_no_tmp_files_left(tmp_path):
    sc = Sidecar(tmp_path / "st")
    for i in range(5):
        sc.update("datasets", f"d{i}", {"notes": str(i)})
    left = sorted(p.name for p in (tmp_path / "st").iterdir())
    assert left == [".catalog.lock", "catalog.yaml"]


def test_sidecar_threads_and_processes_do_not_lose_updates(tmp_path):
    a, b = Sidecar(tmp_path / "st"), Sidecar(tmp_path / "st")      # two instances ~ two processes (file lock)
    errs = []

    def work(sc, prefix):
        try:
            for i in range(15):
                sc.update("runs", f"{prefix}{i}", {"notes": "x"})
        except Exception as e:      # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=work, args=(a, "a")), threading.Thread(target=work, args=(a, "b")),
          threading.Thread(target=work, args=(b, "c"))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs
    assert len(Sidecar(tmp_path / "st").load()["runs"]) == 45


def test_sidecar_tolerant_load(tmp_path):
    d = tmp_path / "st"
    d.mkdir()
    (d / "catalog.yaml").write_text("models:\n  m1: {notes: ok, arm: sideways, junk: 1}\n  m2: 5\nruns: [1, 2]\n"
                                    "datasets: {d1: {collected_on: '2026-01-01'}}\n")
    sc = Sidecar(d)
    data = sc.load()
    assert data["models"] == {"m1": {"notes": "ok"}}               # bad fields dropped, bad entries dropped
    assert data["runs"] == {} and data["datasets"]["d1"]["collected_on"] == "2026-01-01"
    assert len(sc.warnings()) >= 3
    (d / "catalog.yaml").write_text("a: [unclosed\nb: {")
    sc2 = Sidecar(d)
    assert sc2.load()["models"] == {} and any("unreadable" in w for w in sc2.warnings())
    (d / "catalog.yaml").write_text("- list\n")
    assert Sidecar(d).load()["runs"] == {}


def test_seed_defaults_and_sidecar_wins(tmp_path):
    seed = tmp_path / "seed.yaml"
    seed.write_text(yaml.safe_dump({"models": {"m": {"arm": "left", "dataset_ids": ["d1"], "notes": "seed note"},
                                               "bad": {"arm": "nope"}}, "links": {"a": {"b": "c"}}}))
    sc = Sidecar(tmp_path / "st", seed)
    assert sc.entry("models", "m") == {"arm": "left", "dataset_ids": ["d1"], "notes": "seed note"}
    assert sc.field_source("models", "m", "arm") == "seed" and sc.seed_links == {"a": {"b": "c"}}
    assert any("seed" in w for w in sc.warnings())                 # the invalid seed entry is reported, not fatal
    sc.update("models", "m", {"notes": "mine"})
    e = sc.entry("models", "m")
    assert e["notes"] == "mine" and e["dataset_ids"] == ["d1"]     # per-field: sidecar wins, the rest stays seeded
    assert sc.field_source("models", "m", "notes") == "sidecar"
    sc.update("models", "m", {"dataset_ids": []})                  # explicit empty list overrides the seed
    assert sc.entry("models", "m")["dataset_ids"] == []
    assert "m" in sc.entries("models") and "m" in sc.entries("models")


def test_validate_fields_none_removes():
    assert validate_fields("runs", {"notes": None}) == {"notes": None}


def test_cache_hit_and_invalidation(tmp_path):
    data = tmp_path / "data.json"
    data.write_text("{}")
    cache = Cache(tmp_path / "st")
    calls = []

    def compute():
        calls.append(1)
        return {"n": len(calls)}
    sig = lambda: file_sig([data])      # noqa: E731
    assert cache.memo("ns", "k", sig(), compute) == {"n": 1}
    assert cache.memo("ns", "k", sig(), compute) == {"n": 1}
    assert len(calls) == 1 and cache.hits == 1 and cache.misses == 1
    # a fresh Cache object (new process) hits the disk copy
    c2 = Cache(tmp_path / "st")
    assert c2.memo("ns", "k", sig(), compute) == {"n": 1} and len(calls) == 1 and c2.hits == 1
    # change size -> invalidated
    data.write_text('{"a": 1}')
    assert cache.memo("ns", "k", sig(), compute) == {"n": 2}
    # change only the mtime -> invalidated
    st = os.stat(data)
    os.utime(data, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    assert cache.memo("ns", "k", sig(), compute) == {"n": 3}
    # a file that disappears changes the signature too
    data.unlink()
    assert cache.memo("ns", "k", sig(), compute) == {"n": 4}


def test_cache_values_are_json_clean_and_survive_readonly_store(tmp_path):
    import numpy as np
    cache = Cache(tmp_path / "st")
    v = cache.memo("ns", "k", [], lambda: {"a": np.float64("nan"), "b": np.arange(3), "c": float("inf")})
    assert v == {"a": None, "b": [0, 1, 2], "c": None}
    json.dumps(v, allow_nan=False)
    blocked = tmp_path / "file_not_dir"
    blocked.write_text("x")
    ro = Cache(blocked / "st")                                     # cannot be created: memory-only, no exception
    assert ro.memo("ns", "k", [], lambda: 5) == 5 and ro.memo("ns", "k", [], lambda: 6) == 5


def test_size_service_is_non_blocking(tmp_path):
    d = tmp_path / "tree"
    (d / "sub").mkdir(parents=True)
    (d / "a").write_bytes(b"1234")
    (d / "sub" / "b").write_bytes(b"123456")
    gate = threading.Event()

    def slow(path):
        gate.wait(5)
        from vla_hub.store import du_bytes
        return du_bytes(path)
    svc = SizeService(tmp_path / "st", compute=slow)
    assert svc.get(str(d), ["t1"]) is None                         # returns immediately while du is still blocked
    assert svc.get(str(d), ["t1"]) is None
    gate.set()
    assert svc.wait_idle(5)
    assert svc.get(str(d), ["t1"]) == 10
    # new token (dir changed) -> recompute, old value not served
    assert svc.get(str(d), ["t2"]) is None
    assert svc.wait_idle(5) and svc.get(str(d), ["t2"]) == 10
    # persisted: a new service instance knows it without recomputing
    svc2 = SizeService(tmp_path / "st", compute=lambda p: 1 / 0)
    assert svc2.get(str(d), ["t2"]) == 10


def test_size_service_survives_failing_compute(tmp_path):
    svc = SizeService(tmp_path / "st", compute=lambda p: 1 / 0)
    assert svc.get("/x", ["t"]) is None
    assert svc.wait_idle(5)
    assert svc.get("/x", ["t"]) is None
