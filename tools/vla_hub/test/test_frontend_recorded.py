"""Recorded terminal runs in the browser code (2026-12-04): the Runs page (Trial column, trial session filter), the run page with recorder media, trial label and
the outcome source (stub-DOM runner of test_frontend_smoke; the API answers come from a real catalog over a fake tree)."""
import json
import subprocess
from pathlib import Path

import pytest

from fixtures import build_world, write_real_infer
from test_frontend_smoke import HERE, NODE, STATIC, SMOKE, canon, robot_fixture
from test_runs_recorded import trial_line, write_rec
from vla_hub.catalog import Catalog

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_recorded_scenario.js"
PAIRED, ACT = "real_infer_20261203_232030", "front_20261127_193711"


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("recorded_fe")
    w = build_world(tmp)
    root = tmp / "gm"
    mx = root / "modelX" / "real_infer_logs"
    write_real_infer(mx / f"{PAIRED}.jsonl")
    write_rec(mx / "20261203_232030_rec")
    write_real_infer(mx / "real_infer_20261203_233000.jsonl")
    write_rec(root / "act_flaps" / "real_infer_logs" / ACT, state_len=6, script="act_flaps_real_infer.py", model="act_flaps", media=("head.mp4", "overview.jpg", "attention.mp4", "importance.png"))
    for s, lines in (("s1", [trial_line(1, ["LidBack", "LidFront", "LidRight"], {"LidBack": "opened", "LidFront": "partial", "LidRight": "unsafe"}, log=f"real_infer_logs/{PAIRED}.jsonl",
                                          record="real_infer_logs/20261203_232030_rec", note="hub pose lost", auto={"LidBack": {"reason": "flap-done", "steps": 592, "rounds": 75, "off_track_pct": 0}})]),
                     ("s2", [trial_line(1, ["LidRight"], {"LidRight": "opened"}, log="real_infer_logs/real_infer_20261203_233000.jsonl")])):
        d = mx.parent / "trials" / s
        d.mkdir(parents=True)
        (d / "trials.jsonl").write_text("\n".join(lines) + "\n")
    cat = Catalog(w.config(recorded_run_roots=[str(root)]))
    runs = cat.list_runs()
    api = {"/api/overview": {"counts": {}, "roots": [], "warnings": [], "store": {}, "config_source": None}, "/api/datasets": [], "/api/models": cat.list_models(), "/api/runs": runs, "/api/reports": [],
           "/api/jobs": {"jobs": [], "rerun": {}}}
    for r in runs:
        api[canon("/api/run", {"id": r["id"]})] = cat.run_detail(r["id"])
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps({"api": api, "routes": [], "ids": {}, "robot": robot_fixture(), "scenario": str(SCENARIO)}))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    return out["scenario"]


def test_runs_list_has_the_trial_column_and_the_session_filter(R):
    assert "Trial" in R["heads"] and R["sessionOptions"] == ["", "s1", "s2"]
    assert "s1#1" in R["pairedRow"] and "Back opened" in R["pairedRow"] and "Front partial" in R["pairedRow"] and "Right unsafe" in R["pairedRow"]
    assert R["unsafeChips"] and any("unsafe" in c for c in R["unsafeChips"])                 # unsafe is a warn chip
    assert "From the trial label" in R["pairedOutcomeTitle"] and "act_flaps" in R["actRow"]    # an unlinked run shows its folder name
    assert R["filterS2Ids"] == ["real_infer_20261203_233000"] and R["filterS1"] == [PAIRED]
    assert R["filterPartial"] == [PAIRED]                                                      # the outcome filter works on the label outcome (back opened, front partial -> partial)


def test_run_page_shows_trial_label_recorder_media_and_events(R):
    assert "recorded" not in R["h1"].lower() and PAIRED in R["h1"] and "partial" in R["h1"] and R["source"] == "(trial label)"
    for s in ("hub pose lost", "s1", "Back", "opened", "partial", "unsafe", "592", "flap-done"):
        assert s in R["trial"], s
    assert R["trialUnsafe"] is True
    assert R["overviewSrc"].startswith("/media/run_rec?") and "name=overview.jpg" in R["overviewSrc"] and f"id={PAIRED}" in R["overviewSrc"]
    assert R["cams"] == ["head.mp4", "wrist_left.mp4"] and "name=head.mp4" in R["video"][0] and "name=wrist_left.mp4" in R["video2"][0]
    for s in ("LidRight", "off track stop", "4.4 cm", "abort", "Ctrl-C"):
        assert s in R["events"], s
    assert "finished (all stages done)" in R["recorder"]


def test_notes_save_does_not_write_a_trial_outcome(R):
    assert R["savePost"] and all("outcome" not in b.get("fields", b) for b in R["savePost"]), R["savePost"]
    assert R["savePost2"] and all("outcome" in json.dumps(b) for b in R["savePost2"]) and R["source2"] == "(rated in the hub)"


def test_recorder_only_act_run_page(R):
    assert "recorder only" in R["actH1"] and R["actTrial"] is False and R["actSource"] == ""
    assert R["actCams"] == ["head.mp4", "attention.mp4"] and len(R["actPlots"]) == 1 and "name=importance.png" in R["actPlots"][0]
    assert "act_flaps" in R["actSummary"] and R["actTimeline"] is True
    assert R["logOnly"] == {"recorder": False, "trial": True} or R["logOnly"] == {"recorder": False, "trial": True}
