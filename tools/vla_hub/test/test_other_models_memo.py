"""scan_other_models walks an imported (non-GR00T) model folder once per signature: same output, rescanned when a file changes."""
import os
import time

from vla_hub import models as md
from vla_hub.store import Store


def test_other_model_scan_is_memoised_and_refreshes(world, tmp_path, monkeypatch):
    cfg = world.config(models_home=str(tmp_path / "models"))
    step = os.path.join(cfg.models_dir, "m1", "step_1")
    os.makedirs(step)
    with open(os.path.join(step, "model.bin"), "wb") as f:
        f.write(b"x" * 100)
    imported = {"m1": {"kind": "lerobot", "policy_type": "act", "info": {}}}
    store = Store(tmp_path / "st")
    plain, _ = md.scan_other_models(cfg, imported)
    calls = []
    orig = md.compute_other_model
    monkeypatch.setattr(md, "compute_other_model", lambda *a: (calls.append(1), orig(*a))[1])
    a, _ = md.scan_other_models(cfg, imported, store)
    b, _ = md.scan_other_models(cfg, imported, store)
    assert a == b == plain and len(calls) == 1          # identical to the unmemoised scan; second call did not walk
    time.sleep(0.01)
    with open(os.path.join(step, "model.bin"), "wb") as f:
        f.write(b"y" * 250)
    c, _ = md.scan_other_models(cfg, imported, store)
    assert len(calls) == 2 and c[0]["steps"][0]["size_bytes"] == 250
