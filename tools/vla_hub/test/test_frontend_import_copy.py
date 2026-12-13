"""The "Where to keep it" choice of the Add a model page and the progress block of the copy the import started (2026-11-17).  Uses the stub-DOM
runner of test_frontend_smoke (frontend_smoke.js with a scenario file)."""
import json
import subprocess

import pytest

from test_frontend_smoke import HERE, NODE, STATIC, SMOKE

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_import_copy_scenario.js"


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("import_copy_fe")
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps({"api": {}, "routes": [], "ids": {}, "scenario": str(SCENARIO)}))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    return out["scenario"]


def test_the_choice_defaults_to_the_drive_and_disables_unusable_places_with_the_reason(R):
    rows = {r["key"]: r for r in R["rows"]}
    assert list(rows) == ["", "system", "ssd2", "tiny"]
    assert rows[""]["text"].startswith("External drive only") and rows[""]["state"] == "ok"
    assert rows["system"]["text"] == "External drive and a copy on System SSD (83.0 GB free): loads in about 6 minutes instead of 11" and rows["system"]["state"] == "ok"
    assert "Second internal SSD" in rows["ssd2"]["text"] and "not mounted" in rows["ssd2"]["text"] and rows["ssd2"]["state"] == "unusable"
    assert "needs 12.6 GB and must leave 10 GB free; 4.6 GB free" in rows["tiny"]["text"] and rows["tiny"]["state"] == "unusable"
    assert R["disabled"] == ["ssd2", "tiny"]
    rd = {r["keep"]: r for r in R["radios"]}
    assert rd[""]["checked"] is True and rd["system"]["checked"] is False and all(r["name"] == "import-keep" for r in R["radios"])


def test_there_is_no_ssd_only_option_and_the_hint_says_why(R):
    assert R["noSsdOnly"] is True
    assert "drive always keeps the model" in R["hint"] and 'no "computer only" choice' in R["hintHelp"]          # since the declutter the reason is the (?) help of the line
    assert not any("only" in r["text"].lower() for r in R["rows"] if r["key"] != "")


def test_the_field_is_sent_only_when_a_place_is_chosen(R):
    (d,) = R["postDefault"]
    assert "local_copy" not in d and d["id"] == "new_model" and d["runs_like"] == "tplA"
    assert R["afterPick"] == [["", False], ["system", True], ["ssd2", False], ["tiny", False]]
    (c,) = R["postChosen"]
    assert c["local_copy"] == "system" and c["id"] == "new_model"
    (b,) = R["postBack"]
    assert "local_copy" not in b


def test_no_usable_place_leaves_only_the_drive_choice_enabled(R):
    assert [(r["key"], r["state"]) for r in R["noUsable"]] == [("", "ok"), ("system", "unusable"), ("ssd2", "unusable"), ("tiny", "unusable")]
    assert "the folder cannot be written to" in R["noUsable"][1]["text"]


def test_a_hub_without_the_feature_shows_no_choice_and_sends_no_field(R):
    assert R["off"] == {"group": False, "go": True}
    (d,) = R["offPost"]
    assert "local_copy" not in d


def test_the_progress_of_the_started_copy_with_cancel_and_the_link(R):
    r = R["running"]
    assert "Copy on this computer" in r["step3"] and "Copying to System SSD..." in r["phase"] and r["bar"] == "33"
    assert "A copy of step 6000 on System SSD was started" in r["step3"]
    assert r["link"] == "#/robot?model=new_model" and r["cancel"] is True and r["oldLink"] is False
    assert "model=new_model" in R["fetchedModel"]
    assert R["cancelPost"] == [{"action": "cancel_model_copy"}]
    assert "Checking the copy against the drive" in R["verify"]


def test_finished_failed_and_cancelled_copies_are_told(R):
    assert "is ready: this model loads from it" in R["copyDone"]["text"] and R["copyDone"]["cancel"] is False
    assert "did not finish: needs 12.6 GB and must leave 10 GB free" in R["copyFailed"] and "Run page" in R["copyFailed"]
    assert "was cancelled" in R["copyCancelled"]


def test_a_copy_that_was_not_started_says_so_and_links_to_the_run_page(R):
    n = R["notStarted"]
    assert "The copy on System SSD was not started: a model load of this hub is running" in n["step3"] and "Start it on the model's Run page." in n["step3"]
    assert n["none"] is True and n["link"] == "#/robot?model=new_model"


def test_the_partial_success_case_shows_the_copy_too(R):
    assert "listed, but: no run settings were written" in R["partial"]["step3"] and R["partial"]["bar"] is True


def test_without_a_chosen_copy_today_s_link_stays_and_a_cancelled_import_has_no_block(R):
    assert R["noCopy"] == {"block": False, "link": "#/robot?model=new_model"}
    assert R["cancelledImport"] == {"block": False}
