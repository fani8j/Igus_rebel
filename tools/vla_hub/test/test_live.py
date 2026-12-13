"""Smoke test against the real external drive (skipped when it is not mounted).  Read-only: the store is a tmp dir."""
import json
import os
import time

import pytest

from vla_hub.catalog import Catalog
from vla_hub.config import DRIVE_ROOT, load_config

pytestmark = pytest.mark.skipif(not os.path.isdir(f"{DRIVE_ROOT}/turbovla"), reason="external drive not mounted")


def test_live_catalog(tmp_path):
    drive_store = os.path.join(DRIVE_ROOT, "vla_hub")
    existed = os.path.exists(drive_store)
    cfg = load_config(env={})
    cfg.store_dir = str(tmp_path / "store")                 # nothing is written to the drive
    cfg.store_fallback = False

    def build(cat):
        t = time.time()
        out = {"overview": cat.overview(), "datasets": cat.list_datasets(), "models": cat.list_models(), "runs": cat.list_runs(),
               "reports": cat.list_reports()}
        return out, time.time() - t

    cold_cat = Catalog(cfg)
    out, cold = build(cold_cat)
    warm_cat = Catalog(cfg)                                 # new instance: only the on-disk cache is warm
    out2, warm = build(warm_cat)
    _, warm_mem = build(warm_cat)
    print(f"\nLIVE timings: cold {cold:.2f}s, warm (new Catalog, disk cache) {warm:.2f}s, warm (same Catalog) {warm_mem:.3f}s")
    json.dumps(out, allow_nan=False)

    models = {m["id"]: m for m in out["models"]}
    assert len(out["datasets"]) >= 8
    assert sum(m["backend"] == "groot" for m in models.values()) >= 5
    assert sum(m["backend"] == "turbovla" for m in models.values()) >= 4
    assert len(out["runs"]) >= 60

    def at(mid, step):
        return [r for r in models[mid]["offline"]["rows"] if r["step"] == step and r["variant"] is None][0]["model_over_hold"]
    assert at("mocap31-10k", 10000) == pytest.approx(1.2, abs=0.05)
    assert models["mocap31-10k"]["offline"]["best"]["model_over_hold"] == pytest.approx(1.2, abs=0.05)
    assert at("real3nov-10k", 10000) == pytest.approx(0.48, abs=0.02)
    assert models["real3nov-10k"]["dataset_ids"] == ["real_right_3nov_clean_v1"]
    # The drive is NTFS over FUSE: a rescan is ~2000 stat calls, 0.1 s on an idle drive, several seconds while another job
    # reads from it.  The bound only catches a rescan that re-parses files (cold was 12 s under the same load).
    assert warm < 0.7 * cold or warm < 1.0

    # every id round-trips on the real data
    for d in out["datasets"][:3]:
        assert cold_cat.dataset_episodes(d["id"])
    cold_cat.episode_series("mocap_right_31oct_clean_v1", 0, max_points=300)
    for m in out["models"]:
        cold_cat.model_detail(m["id"])
    for r in out["runs"][:10] + out["runs"][-10:]:
        cold_cat.run_detail(r["id"])
    assert cold_cat.store.sizes.wait_idle(300)
    cold_cat.refresh()                                      # sizes are picked up by the next scan
    assert any(d["size_bytes"] for d in cold_cat.list_datasets())
    assert os.path.exists(drive_store) == existed           # nothing created on the drive
