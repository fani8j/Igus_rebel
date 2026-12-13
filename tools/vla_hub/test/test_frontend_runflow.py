"""Run flow of the script card and the Runs list under node with a stub DOM (frontend_runflow.js, same idea as test_frontend_smoke.py): remembered settings
(order, fallback, ROS source), "Use these settings" / "Run again", rating where a run ends, results per model, the outcome control of the Runs list."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

NODE = shutil.which("node")
HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "vla_hub" / "static"
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


@pytest.fixture(scope="module")
def flow():
    r = subprocess.run([NODE, str(HERE / "frontend_runflow.js"), str(STATIC)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_no_errors(flow):
    assert flow["errors"] == [] and flow["errorsFinal"] == []


# ---------------------------------------------------------------------------------------------------- Part 1
def test_the_remembered_settings_fill_the_form_and_the_line_says_when(flow):
    a = flow["A1"]
    assert a["present"] and a["mode"] == ["sr-mode-step_half"] and a["speed"] == "0.25" and a["goStart"] is False and a["maxSteps"] == "700"
    assert a["flaps"] == ["sr-flap-LidFront", "sr-flap-LidBack"] and a["backBtn"] is True
    assert a["banner"] == "Filled in from the last run of this model (16 Nov 16:52)." and a["startCalls"] == 0            # nothing starts
    assert a["lastPreview"]["mode"] == "step_half" and a["lastPreview"]["speed"] == 0.25 and a["lastPreview"]["max_steps"] == 700    # the preview got the complete spec from the page


def test_this_tabs_unsent_edits_win_over_the_remembered_settings(flow):
    assert flow["A2"] == {"mode": ["sr-mode-full"], "banner": False}


def test_a_remembered_value_that_no_longer_fits_falls_back_for_that_field_only(flow):
    a = flow["A3"]
    assert a["mode"] == ["sr-mode-step_half"] and a["bag"] is True                                      # the fitting values stay
    assert a["speed"] == "" and a["flaps"] == ["sr-flap-LidFront"] and a["maxSteps"] == "" and a["pose"] == ["", "", "", "", "", ""]
    assert a["banner"].startswith("Filled in from the last run of this model (16 Nov 08:05).") and "Not used any more" in a["banner"]
    assert "speed 0.7" in a["banner"] and "step limit 99999" in a["banner"] and "start pose" in a["banner"]
    assert flow["A3b"]["mode"] == ["sr-mode-test"] and 'mode "gone_mode"' in flow["A3b"]["banner"]


def test_back_to_the_defaults_clears_this_tabs_edits_and_the_line(flow):
    a = flow["A4"]
    assert a["mode"] == ["sr-mode-test"] and a["banner"] is None and a["stored"] == 0 and a["startCalls"] == 0
    assert a["lastPreview"]["mode"] == "test" and "speed" not in a["lastPreview"]


def test_a_preview_that_refuses_the_remembered_values_falls_back_to_the_defaults_with_a_sentence(flow):
    a = flow["A6"]
    assert a["present"] and a["mode"] == ["sr-mode-test"] and a["banner"] is False and "no longer fit" in a["msg"]


def test_the_ros_values_of_a_real_target_come_from_the_stack_then_the_last_run_then_the_default(flow):
    s, last, d, two = flow["A5stack"], flow["A5last"], flow["A5default"], flow["A5two"]
    assert (str(s["domain"]), s["local"], s["source"]) == ("21", "0", "stack") and "from the running stack" in s["text"] and s["preview"] == {"domain_id": 21, "localhost_only": 0}
    assert (str(last["domain"]), last["local"], last["source"]) == ("15", "0", "last") and "as in the last run on this target (16 Nov 16:52)" in last["text"]
    assert last["preview"] == {"domain_id": 15, "localhost_only": 0}                                     # the model's own remembered ros (99) is NOT used: the target's last values are
    assert (str(d["domain"]), d["local"], d["source"]) == ("11", "1", "default") and "from config/targets.yaml" in d["text"] and d.get("preview") is None
    assert (str(two["domain"]), two["source"]) == ("15", "last")                                              # two stacks are not "exactly one"
    assert flow["A5set"]["source"] == "set"


# ---------------------------------------------------------------------------------------------------- Part 2
def test_use_these_settings_fills_the_form_and_starts_nothing(flow):
    b = flow["B1"]
    assert b["buttons"] == ["20261116_100000", "20261116_140000"] and b["startBefore"] == 0
    assert len(b["whys"]) == 3
    assert any("cannot be used" in w and "retired_mode" in w for w in b["whys"])                            # a row that no longer fits says why
    assert any("another model" in w for w in b["whys"]) and any("no settings" in w for w in b["whys"])
    a = flow["B1after"]
    assert a["mode"] == ["sr-mode-step_half"] and a["speed"] == "0.5" and a["flaps"] == ["sr-flap-LidFront"] and "Nothing was started" in a["msg"]
    assert a["starts"] == 0 and a["confirm"] is False and a["remembered"] is False and a["lastPreview"]["speed"] == 0.5
    r = flow["B1real"]
    assert r["mode"] == ["sr-mode-step_half"] and str(r["ros"]["domain"]) == "15" and r["ros"]["local"] == "0" and r["ros"]["source"] == "set" and r["head"] == "/h2" and r["starts"] == 0


def test_run_again_fills_the_form_runs_the_checks_again_and_waits_for_the_confirmation_click(flow):
    b = flow["B2"]
    assert b["againText"] == "Run again with the same settings" and b["disabled"] is False and b["starts"] == 0
    a = flow["B2after"]
    assert a["mode"] == ["sr-mode-step_half"] and a["speed"] == "0.5" and a["previewsAfter"] >= 1 and a["lastPreview"]["speed"] == 0.5 and a["lastPreview"]["flaps"] == ["LidBack"]
    assert a["confirm"] is True and "same settings as run 20261117_100000" in a["confirmText"] and "they pass" in a["confirmText"]
    assert a["startsBeforeConfirm"] == 0 and a["startEnabled"] is True and a["scrolled"] == ["sr-form"]
    st = flow["B2start"]
    assert len(st) == 1 and json.loads(st[0]["digest"][2:]) == st[0]["spec"]                                   # Run again sends the digest of the preview of the settings it started with
    assert len(st) == 1 and st[0]["confirmed"] is True and st[0]["spec"]["mode"] == "step_half" and st[0]["spec"]["speed"] == 0.5 and st[0]["spec"]["flaps"] == ["LidBack"]
    k = flow["B2blocked"]
    assert k["confirm"] is True and k["startDisabled"] is True and k["starts"] == 0                       # a blocking check: the start stays disabled
    assert flow["B2nocontrol"]["disabled"] is True and "Take control" in flow["B2nocontrol"]["title"]
    rr = flow["B2real"]
    assert rr["confirm"] is True and "REAL" in rr["real"] and rr["startDisabled"] is True and str(rr["ros"]) == "15" and rr["starts"] == 0       # the E-stop tick is still needed
    assert rr["lastPreview"]["ros"] == {"domain_id": 15, "localhost_only": 0}
    m = flow["B2misfit"]
    assert m["confirm"] is False and "retired_mode" in m["msg"]


# ---------------------------------------------------------------------------------------------------- Part 3
def test_rating_a_run_where_it_ends_writes_the_runs_page_sidecar(flow):
    c = flow["C1"]
    assert c["buttons"] == ["Success", "Partial", "Fail"] and c["pressed"] == ["false", "false", "false"] and c["group"] == "group" and c["note"] == "Note on this run" and c["statusLive"] == "polite"
    c2 = flow["C2"]
    assert c2["post"] == [{"section": "runs", "id": "real_infer_20261117_100000", "fields": {"outcome": "success"}}]
    assert c2["pressed"] == ["true", "false", "false"] and c2["sameNode"] is True and c2["status"] == "Saved." and c2["tallyFetch"] >= 2         # the results were asked again
    c3 = flow["C3"]
    assert c3 == {"sameNote": True, "value": "tape lifted at the corner", "focus": True, "sameBtn": True}                                       # polls do not rebuild it
    assert flow["C4"]["posts"][-1] == {"section": "runs", "id": "real_infer_20261117_100000", "fields": {"notes": "tape lifted at the corner"}} and flow["C4"]["status"] == "Saved."
    assert flow["C4b"]["postsAfterBlur"] == len(flow["C4"]["posts"])
    assert flow["C4c"]["last"]["fields"] == {"notes": "tape lifted at the corner, second try"}
    assert flow["C5"]["pressed"] == ["false", "true", "false"] and flow["C5"]["last"]["fields"] == {"outcome": "partial"}
    assert flow["C5b"]["pressed"] == ["false", "false", "false"] and flow["C5b"]["last"]["fields"] == {"outcome": "unknown"}
    c6 = flow["C6"]
    assert c6["status"] == "Not saved: unknown run id" and c6["role"] == "alert" and c6["pressed"] == ["false", "false", "false"]
    assert flow["C7"]["pressed"] == ["false", "true", "false"] and flow["C7"]["note"] == "earlier note"                                           # an earlier rating is shown


def test_the_results_table_on_the_card(flow):
    d = flow["D1"]
    assert d["heads"] == ["Flap", "Success", "Partial", "Fail", "Not rated"] and d["rows"] == [["LidBack", "1", "0", "0", "1"]]
    assert "Results so far" in d["text"] and d["link"] == "#/runs?model=runA"
    assert "No script run of this model that moved the arm" in flow["D2"] and "2" in flow["D2"]
    assert flow["D3"] is False                                                                           # no tally from the server: no table


# ---------------------------------------------------------------------------------------------------- Part 3, the list
def test_the_runs_list_has_an_outcome_control_that_saves_at_once_and_keeps_the_focus(flow):
    e = flow["E1"]
    assert e["selects"] == ["real_infer_1", "20261110_1"] and e["rows"] == 3                           # not for the rosbag
    assert e["labels"][0] == "Outcome of run real_infer_1" and e["values"] == ["unknown", "partial"] and e["options"] == ["success", "partial", "fail", "unknown"]
    assert e["topTally"] is None or e["topTally"] == ""                                                    # not filtered to one model: no results block
    p = flow["E2"]
    assert p["post"] == [{"path": "/api/sidecar", "body": {"section": "runs", "id": "real_infer_1", "fields": {"outcome": "success"}}}]
    assert p["cls"].endswith("outcome-success") and p["focus"] is True and p["sameNode"] is True and p["stopped"] is True and p["hash"] == e["hashBefore"]
    f = flow["E3"]
    assert f["value"] == "success" and f["msg"] == "Not saved: disk full" and f["role"] == "alert" and f["cls"].endswith("outcome-success")      # the old value comes back


def test_the_runs_page_shows_the_results_of_the_model_it_is_filtered_to(flow):
    assert "Script runs of runA" in flow["E4"]["top"] and flow["E4"]["rows"] == [["LidFront", "1", "1", "0", "1"]]
    assert flow["E5"]["topAfterFilter"] in (None, "") or "No script run of this model" in flow["E5"]["topAfterFilter"]
    assert flow["E6"]["top"] in (None, "")
    assert flow["E7"]["rows"] == [["LidFront", "2", "1", "0", "0"]]                                       # a rating in the list refreshes it
