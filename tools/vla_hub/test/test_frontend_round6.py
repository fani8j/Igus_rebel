"""UI round 6 (2026-11-19), the daily-task fixes (frontend_round6_scenario.js under node with the stub DOM of frontend_smoke.js)."""
import json
import subprocess

import pytest

from fixtures import build_world
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, canon, robot_fixture
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_round6_scenario.js"
CSS = (STATIC / "style.css").read_text()


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("round6_fe")
    w = build_world(tmp)
    cat = Catalog(w.config())
    ctx = Context(cat, Auth(8097, token="SECRET-T"), display_check=lambda: True)
    runs = cat.list_runs()
    api = {"/api/overview": ctx.overview(), "/api/datasets": cat.list_datasets(), "/api/models": cat.list_models(), "/api/runs": runs,
           "/api/reports": cat.list_reports(), "/api/jobs": {"jobs": ctx.jobs.snapshot(), "rerun": ctx.viewer.info()}}
    for m in api["/api/models"]:
        api[canon("/api/model", {"id": m["id"]})] = cat.model_detail(m["id"])
    for d in api["/api/datasets"]:
        api[canon("/api/dataset", {"id": d["id"]})] = ctx.dataset_page(d["id"])
    for r in runs:
        api[canon("/api/run", {"id": r["id"]})] = cat.run_detail(r["id"]) if hasattr(cat, "run_detail") else {}
    fx = {"api": api, "routes": [], "ids": {}, "robot": robot_fixture(), "scenario": str(SCENARIO)}
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps(fx))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    ctx.shutdown_pools()
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    return out["scenario"]


def test_a_server_tag_in_the_models_list_is_a_dot_and_adds_no_text(R):
    m = R["models"]
    assert m["tagText"] == "" and len(m["dots"]) == 1 and m["dots"][0].startswith("failed:") and "out of memory" in m["dots"][0]
    assert "Last change" in m["keepHeads"] and "Run" in m["keepHeads"]
    assert ".runcell { flex-wrap: nowrap; white-space: nowrap; }" in CSS


def test_the_long_metric_text_is_in_the_title_and_the_cell_says_offline_check(R):
    m = R["models"]
    for text, title in zip(m["metricTexts"], m["metricTitles"]):
        assert "GR00T offline check on" not in text
        if text == "offline check":
            assert title.startswith("GR00T offline check")


def test_runs_default_columns_and_the_unrated_chip_with_its_filter(R):
    r = R["runs"]
    assert r["heads"] == ["Time", "Model / source", "Instruction / flap", "Duration", "End status", "Outcome", ""]
    assert r["unrated"] > 0 and r["chipHidden"] is False and r["chipText"] == f"{r['unrated']} run{'s' if r['unrated'] != 1 else ''} not rated"
    assert r["afterClick"]["filter"] == "not rated" and r["afterClick"]["count"] == f"{r['unrated']} runs match"
    assert r["afterReset"] == r["count"]
    assert r["afterRate"].split()[0] == str(r["unrated"] - 1) or r["afterRate"] is None


def test_the_run_page_saves_the_outcome_at_once_and_says_saved(R):
    p = R["runPage"]
    assert p["posts"] and p["posts"][0]["fields"] == {"outcome": "partial"} and "saved" in p["status"].lower() and p["saveBtn"] == "Save"


def test_the_plain_robot_page_has_a_model_picker(R):
    k = R["pick"]
    assert k["has"] and k["first"] == "Choose a model…" and k["n"] >= 2 and k["value"] == ""
    assert k["hash"] == "#/robot?model=runB-10k" and k["preselected"] == "runA-10k"


def test_another_models_failed_server_is_neutral_on_this_models_page(R):
    o = R["other"]
    assert o["text"] == "The server of runA-10k failed (not this model)." and o["chips"] == 0 and o["notices"] == 0
    assert o["strip"] == "Inference server: not loaded (the server of runA-10k failed)" and "unk" in o["stripCls"]
    assert R["same"]["chips"] == ["failed"]


def test_static_texts_and_the_lan_line():
    assert "start it above" in (STATIC / "policy.js").read_text() and "in the Replay tab" not in (STATIC / "policy.js").read_text().split("mock stack is not up")[1][:40]
    assert "No run was started from the hub for this model yet." in (STATIC / "script_run.js").read_text()
    assert ".chips .chip.lanchip { white-space: nowrap;" in CSS and "lanChip.classList.add('lanchip')" in (STATIC / "app.js").read_text()
