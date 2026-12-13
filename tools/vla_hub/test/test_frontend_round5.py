"""UI round 5 (2026-11-19), the script card: the confirmation is bound to the preview it was made for (frontend_round5.js under node with a stub DOM): an older
preview answer that arrives late is dropped, Start waits for a fresh preview, an edit while the confirmation is open closes it, and a start sends the spec of
the preview with its digest."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from fixtures import build_world
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, canon, robot_fixture
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_round5_scenario.js"
CSS = (STATIC / "style.css").read_text()


@pytest.fixture(scope="module")
def flow():
    r = subprocess.run([NODE, str(HERE / "frontend_round5.js"), str(STATIC)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_no_errors(flow):
    assert flow["errors"] == []


def test_a_delayed_out_of_order_preview_answer_is_dropped(flow):
    r = flow["R1"]
    assert r["initial"]["startDisabled"] is False and r["heldCount"] >= 2 and set(r["heldSpecs"]) == {100, 200}
    assert r["whileStale"]["startDisabled"] is True and "Updating the preview" in r["whileStale"]["hint"] and "updating the preview" in r["whileStale"]["cue"]
    assert r["afterNewer"]["startDisabled"] is False                                          # the newer answer is the one the form asked for
    assert r["afterOlder"]["startDisabled"] is False                                          # the older one, arriving late, changes nothing
    (s,) = r["start"]
    assert s["spec"]["max_steps"] == 200 and s["confirmed"] is True and s["expect_digest"] == r["expect"]
    assert s["expect_digest"] == "digest:" + json.dumps(s["spec"], separators=(",", ":"))


def test_start_is_disabled_while_the_preview_is_stale_or_pending(flow):
    r = flow["R2"]
    assert r["edited"]["startDisabled"] is True and "Updating the preview" in r["edited"]["hint"] and "updating" in r["edited"]["cue"]
    assert r["pending"]["startDisabled"] is True and "Updating the preview" in r["pending"]["hint"]
    assert r["fresh"]["startDisabled"] is False and "Updating" not in (r["fresh"]["hint"] or "") and "domain" in r["fresh"]["cue"]


@pytest.mark.parametrize("label", ["step limit", "domain", "mode", "target"])
def test_an_edit_while_the_confirmation_is_open_closes_it(flow, label):
    r = flow["R3"][label]
    assert r["before"]["confirm"] is True and r["before"]["ack"] is True
    assert r["during"]["confirm"] is False and r["after"]["confirm"] is False and r["starts"] == 0


def test_a_reopened_confirmation_starts_unacknowledged(flow):
    r = flow["R3"]["reopened"]
    assert r["confirm"] is True and r["ack"] is False and r["confirmDisabled"] is True


def test_a_refused_start_shows_the_reason(flow):
    r = flow["R4"]
    assert r["msg"] == "Not started: The settings changed after the confirmation: review them again"
    assert len(r["starts"]) == 1 and r["starts"][0]["confirmed"] is True and r["starts"][0]["digest"].startswith("digest:")
    assert r["previewedAgain"] is True


def test_a_late_same_settings_preview_with_another_digest_closes_the_confirmation(flow):
    r = flow["R5"]["changed"]
    assert r["held"] >= 1 and r["beforeOpen"]["startDisabled"] is False                       # a same-key refresh is out, Start is still allowed
    assert r["opened"]["confirm"] is True and r["opened"]["ack"] is True
    assert r["after"]["confirm"] is False and r["starts"] == []
    assert "confirmation was closed" in (r["msg"] or "")


def test_a_late_preview_with_the_same_digest_keeps_the_confirmation_and_starts_with_it(flow):
    r = flow["R5"]["same"]
    assert r["after"]["confirm"] is True and r["after"]["ack"] is True
    assert r["starts"] == [r["lastDigest"]]


# ------------------------------------------------------------------------------------------------ the small items (stub DOM of test_frontend_smoke)
@pytest.fixture(scope="module")
def P(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("round5_fe")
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
    eps = api[canon("/api/dataset", {"id": "ds_clean"})]["episodes"]
    assert len(eps) >= 2
    for i, e in enumerate(eps):                                                                                    # one dataset with two tasks
        e["task"] = "open the lid" if i % 2 == 0 else "close the lid"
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


def test_the_model_name_column_is_one_line_wide_enough_for_common_ids_and_clipped_with_a_title(P):
    assert P["models"]["nameCells"] >= 3 and P["models"]["titled"] is True and "runC-smoke" in P["models"]["ids"]
    rule = [line for line in CSS.splitlines() if line.startswith("table.data td.namecol")][0]
    assert "nowrap" in rule and "ellipsis" in rule and "min-width: 11rem" in rule             # runC-smoke (10 characters) never wraps; a long id is clipped


def test_the_dataset_page_filters_the_episodes_by_task_and_remembers_it_per_dataset(P):
    with_filter = {k: v for k, v in P["ds"].items() if v["has"]}
    assert with_filter, "the fixture has a dataset with more than one task"
    for ds, v in with_filter.items():
        assert v["options"][0] == "all" and len(v["options"]) >= 3
        assert v["filtered"]["rows"] < v["rows"] and v["filtered"]["stored"] == v["options"][1] and "of" in v["filtered"]["head"]
        assert v["remembered"]["value"] == v["options"][1] and v["remembered"]["rows"] == v["filtered"]["rows"]       # back on the page: the same filter
        assert v["back"] == {"head": v["head"], "rows": v["rows"]}
    assert all(not v["has"] for k, v in P["ds"].items() if k not in with_filter)


def test_the_model_page_keeps_the_dataset_editor_in_a_closed_fold_under_the_summary(P):
    f = P["folds"]
    folded = {k: v for k, v in f.items() if v["fold"]}
    assert folded, "the fixture has models"
    for k, v in folded.items():
        assert v["isDetails"] and v["open"] is False and v["heading"] == 0 and v["boxes"] >= 1       # round 7: for every model, closed, one click away
    assert any(v["linked"] == 0 and v["link"] != "auto" for v in folded.values()), "an unlinked model has the editor too"


# ------------------------------------------------------------------------------------------------ round 6: the real confirmation card tells the truth
def test_the_real_card_names_the_resolved_arm_and_the_cue_and_chip_use_the_same_word(flow):
    L, R, U = flow["R6"]["left"], flow["R6"]["right"], flow["R6"]["unknown"]
    assert L["sentence"] == "This moves the REAL left arm. Keep the E-stop within reach." and R["sentence"].startswith("This moves the REAL right arm.")
    assert U["sentence"] == "This moves the REAL arm. Keep the E-stop within reach."                  # unknown arm: never guessed
    assert L["cueBefore"].startswith("Real left arm: ROS domain") and "moves the left arm" in L["chip"]
    assert U["cueBefore"].startswith("Real robot: ROS domain") and "moves the arm" in U["chip"]


def test_the_real_card_lists_every_note_in_the_amber_style(flow):
    L = flow["R6"]["left"]
    assert [n["cls"] for n in L["notes"]] == ["warn", "warn"] and "off-track monitor is off" in L["notes"][0]["text"] and "names not checked on the robot" in L["notes"][1]["text"]
    assert L["confirmDisabled"] is False
    assert flow["R6"]["right"]["notes"] == []


def test_a_blocked_check_that_reaches_the_card_keeps_start_disabled(flow):
    B = flow["R6"]["blocked"]
    assert [n["cls"] for n in B["notes"]] == ["bad"] and B["confirmDisabled"] is True


def test_the_card_has_the_server_line_with_stub_and_outside_marked(flow):
    R6 = flow["R6"]
    assert R6["left"]["server"] == "Inference server: runA · checkpoint-6000 · hub · port 5555"
    assert R6["right"]["server"] == "Inference server: runA · checkpoint-3200 · started outside the hub · port 5599"
    assert R6["stub"]["server"] == "Inference server: runA · checkpoint unknown · hub · port 5600 · STUB policy"
    assert R6["unknown"]["server"] == "Inference server: unknown · checkpoint unknown · unknown · port unknown"


def test_the_checks_fold_says_updating_while_the_preview_is_stale_and_the_card_scrolls_into_view(flow):
    L = flow["R6"]["left"]
    assert L["foldFresh"] == "2 checks ok" and L["foldStale"] == "checks: updating…"
    assert L["scrolled"] is True
    assert ".sr-confirm { scroll-margin-top" in CSS
