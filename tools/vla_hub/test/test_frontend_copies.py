"""Every state of the "On this computer" block (keep a copy of a GR00T model step on an internal SSD), the "read from" lines of the server
card and the link on the Add a model page.  Uses the stub-DOM runner of test_frontend_smoke (frontend_smoke.js with a scenario file)."""
import json
import re
import subprocess

import pytest

from fixtures import build_world, make_groot_checkpoint
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, canon, robot_fixture
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_copies_scenario.js"


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("copies_fe")
    w = build_world(tmp)
    make_groot_checkpoint(w.groot, "modelX", step=200, wrist="wrist_right")
    cat = Catalog(w.config())
    ctx = Context(cat, Auth(8097, token="SECRET-T"), display_check=lambda: True)
    api = {"/api/overview": ctx.overview(), "/api/datasets": cat.list_datasets(), "/api/models": cat.list_models(), "/api/runs": cat.list_runs(),
           "/api/reports": cat.list_reports(), "/api/jobs": {"jobs": ctx.jobs.snapshot(), "rerun": ctx.viewer.info()}}
    for m in api["/api/models"]:
        api[canon("/api/model", {"id": m["id"]})] = cat.model_detail(m["id"])
    for d in api["/api/datasets"]:
        api[canon("/api/dataset", {"id": d["id"]})] = ctx.dataset_page(d["id"])
    fx = {"api": api, "routes": [], "ids": {}, "robot": robot_fixture(), "scenario": str(SCENARIO)}
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps(fx))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    ctx.shutdown_pools()
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    return out["scenario"]


def ids(buttons):
    return [b["id"] for b in buttons]


def test_no_copy_lists_each_location_with_its_state(R):
    assert R["stepOptions"] == ["step 100", "step 200"] and R["defaultStep"] == "200"
    n = R["none"]
    assert "Copy on this computer:" in n["text"]
    assert "No copy on this computer. Loading from the external drive takes about 11 minutes." in n["text"]
    btn = [b for b in n["buttons"] if "System SSD" in b["text"]][0]
    assert btn["text"] == "Keep a copy on System SSD (12.6 GB; 83.0 GB free)" and btn["disabled"] is False
    assert "Second internal SSD (Windows data disk): not mounted" in n["text"]
    assert not any("Windows data disk" in b["text"] for b in n["buttons"])          # an unavailable location has no button
    small = [b for b in n["buttons"] if "Small disk" in b["text"]][0]
    assert small["disabled"] is True and "needs 12.6 GB and must leave 10.0 GB free; 4.6 GB free" in n["text"]
    assert dict((k, v) for k, v in R["noneBtnIds"]) == {"system": "ok", "ssd2": "unavailable", "tiny": "nospace"}


def test_keep_a_copy_click_posts_one_action_and_shows_progress(R):
    assert R["keepPost"] == [{"action": "copy_model_local", "model_id": "modelX", "step": 100, "location": "system"}]
    assert "Copying to System SSD" in R["afterKeep"]["text"] and "Cancel copy" in R["afterKeep"]["text"]


def test_copying_progress_speed_time_left_and_cancel(R):
    t = R["copying"]["text"]
    assert "4.2 GB of 12.6 GB (33 %)" in t and "74 MB/s" in t and "about 2 min left" in t and "Cancel copy" in t
    assert R["copyingBar"] == "33"
    assert "Keep a copy on" not in t
    assert R["cancelPost"] == [{"action": "cancel_model_copy"}]
    v = R["verifying"]["text"]
    assert "Checking the copy against the drive" in v and "6.3 GB of 12.6 GB (50 %)" in v and "left" not in v


def test_another_step_copying_disables_the_buttons_and_says_why(R):
    o = R["otherRunning"]
    assert "A copy of modelX step 100 is running; only one copy is made at a time." in o["text"]
    assert all(b["disabled"] for b in o["buttons"] if b["text"].startswith("Keep a copy"))


def test_a_failed_copy_is_told_in_words(R):
    assert "The last copy did not finish: needs 12.6 GB and must leave 10 GB free; 4.6 GB free." in R["failedJob"]["text"]


def test_valid_copy_shows_where_made_path_and_remove_confirmation(R):
    v = R["valid"]["text"]
    assert "Copy on System SSD (made 17 Nov 10:12). This model loads from it." in v
    assert R["validPath"] == "/home/u/.local/share/vla_hub/models/modelX/checkpoint-100" and "Remove the copy" in v
    assert "Keep a copy on" not in v
    assert R["validConfirmBefore"] is False and R["validPostBeforeConfirm"] == 0
    c = R["validConfirm"]
    assert "12.6 GB" in c and "System SSD" in c and "stays as it is" in c and "11 minutes" in c
    assert R["validAfterCancel"] == {"confirm": False, "removeButton": True}
    assert R["removePost"] == [{"action": "remove_model_copy", "model_id": "modelX", "step": 100, "location": "system"}]
    assert "was removed; the model on the drive is untouched" in R["removeMsg"]
    assert "No copy on this computer" in R["afterRemove"]["text"]
    assert "unload it first" in R["removeRefused"]


def test_invalid_copy_gives_the_reason_remove_and_copy_again(R):
    i = R["invalid"]
    assert "the model on the drive changed after the copy was made" in i["text"] and "loads from the external drive" in i["text"]
    assert ids(i["buttons"]) == ["copy-remove", "copy-again"]
    assert "Remove the old copy and copy again?" in R["againConfirm"] and R["againLogBefore"] == []
    assert R["againLog"] == ["remove_model_copy", "copy_model_local"]
    assert "Copying" in R["againAfter"]["text"] or "Cancel copy" in R["againAfter"]["text"]


def test_feature_off_or_no_data_or_other_backend_shows_nothing(R):
    assert R["off"]["empty"] and R["noData"]["empty"] and R["turbovla"]["block"] is False


def test_server_card_says_where_the_model_was_read_from(R):
    assert R["loadingFromCopy"] == "Read from the copy on System SSD." and R["loadingFromDrive"] == "Read from the external drive."
    assert "Read from" in R["readyFromCopy"] and "the copy on System SSD" in R["readyFromCopy"]
    assert "Read from" in R["readyFromDrive"] and "the external drive" in R["readyFromDrive"]
    assert "from a copy on this computer (/home/u/.local/share/vla_hub/models/modelX/checkpoint-100)" in R["foreignFromCopy"]


def test_add_a_model_page_links_to_the_copy_block_only_when_on(R):
    assert R["importLink"] == {"href": "#/robot?model=newM", "text": "Keep a copy on this computer"} and R["importLinkOff"] is True
