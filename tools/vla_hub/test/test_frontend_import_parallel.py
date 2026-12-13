"""Several imports at once on the Add a model page (stub-DOM runner of test_frontend_smoke, scenario frontend_import_parallel_scenario.js)."""
import json
import subprocess

import pytest

from test_frontend_smoke import HERE, NODE, STATIC, SMOKE

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_import_parallel_scenario.js"


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("import_parallel_fe")
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps({"api": {}, "routes": [], "ids": {}, "scenario": str(SCENARIO)}))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    return out["scenario"]


def test_two_running_imports_have_two_bars_and_two_cancel_buttons(R):
    assert [b["id"] for b in R["bars"]] == ["model_a", "model_b"] and all(b["state"] == "running" for b in R["bars"])
    assert R["barIds"] == [["import-bar", "30"], ["import-bar-model_b", "60"]]
    assert R["cancels"] == ["model_a", "model_b"]
    assert R["texts"][0].endswith("(30 %)") and R["texts"][1].endswith("(60 %)")
    assert R["cancelPost"] == [{"action": "cancel_job", "kind": "model_import", "id": "model_b"}]


def test_the_form_stays_usable_while_one_import_runs_and_shows_the_step_source(R):
    assert R["formUsable"]["goDisabledBeforeFit"] is True and R["formUsable"]["goEnabled"] is True and R["formUsable"]["why"] == ""
    assert "checkpoint (step 20000, from conf.yaml max_steps)" in R["step"]


def test_the_form_says_why_at_the_limit_and_for_the_same_archive(R):
    assert R["atLimit"]["disabled"] is True and "2 imports are running" in R["atLimit"]["why"] and "most that may run at once is 2" in R["atLimit"]["why"]
    assert R["sameArchive"]["disabled"] is True and "being imported already (as model_a)" in R["sameArchive"]["why"]


def test_finished_results_are_shown_per_import(R):
    by = {m["id"]: m for m in R["mixed"]}
    assert [m["id"] for m in R["mixed"]][0] == "model_a"                         # the running one first
    assert by["model_a"]["state"] == "running" and by["model_x"]["state"] == "done" and by["model_y"]["state"] == "failed"
    assert "Done: the model was added" in by["model_x"]["text"] and "ran out of room" in by["model_y"]["text"]
