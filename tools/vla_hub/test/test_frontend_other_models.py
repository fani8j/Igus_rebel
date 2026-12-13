"""Add a model for other kinds of model (ACT / DiT, zip), the image fit on the model pages, the Models page chips (stub-DOM runner of test_frontend_smoke)."""
import json
import subprocess

import pytest

from test_frontend_smoke import HERE, NODE, STATIC, SMOKE

pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")
SCENARIO = HERE / "frontend_other_models_scenario.js"
GB = 1024 ** 3

ACT_RESULT = {
    "ok": True, "kind": "lerobot", "policy_type": "act", "problems": [], "archive": {"name": "thor_act.zip", "size_bytes": 382000000, "mtime": 1790000000},
    "checkpoints": [], "total_bytes": 413_600_000, "suggested_id": "thor_act", "member_count": 20, "signature": None, "templates": [], "nearest": None,
    "model_folders": [{"name": "model_040k", "size_bytes": 206_800_000, "files": 6, "train_steps": 100000}, {"name": "model_100k", "size_bytes": 206_800_000, "files": 6, "train_steps": 100000}],
    "info": {"policy_type": "act", "cameras": [{"name": "head", "shape": [3, 480, 640]}, {"name": "wrist_right", "shape": [3, 480, 640]}, {"name": "knife_left", "shape": [3, 480, 640]}],
             "state_size": 14, "action_size": 14, "chunk_size": 100, "n_action_steps": 100, "train_steps": 100000, "batch_size": 8, "dataset_name": "thor_all", "fps": 30,
             "robot_type": "igus_rebel_dual_arm_real"},
    "extra_files": [{"name": "thor_act/README.txt", "size_bytes": 40, "text": "<script>alert(1)</script> run it from a terminal"}, {"name": "thor_act/run_act_inference.py", "size_bytes": 20, "text": "print('x')"}],
    "script": {"included": False}, "free_bytes": 500 * GB, "needed_bytes": 413_600_000 + 2 * GB, "local_copy": None, "target_folder": "/drive/models", "target_writable": True}
GROOT_RESULT = {
    "ok": True, "kind": "groot", "problems": [], "archive": {"name": "new_model.tar", "size_bytes": 13000000000, "mtime": 1790000000}, "checkpoints": [{"step": 6000, "folder": "checkpoint-6000", "size_bytes": 12_600_000_000}],
    "total_bytes": 12_600_000_000, "arm": "right", "variant": "eef", "video_keys": ["head"], "state_keys": ["single_arm"], "action_keys": ["single_arm"], "signature": ["eef", "right", ["head"], ["single_arm"], ["single_arm"], 16],
    "train_dataset_name": "t", "training_steps": 6000, "extra_files": [], "script": {"included": False}, "suggested_id": "new_model",
    "templates": [{"id": "tplA", "rollout_config": "rollout_config_a.yaml", "instruction": "open", "instruction_choices": None, "arm": "right", "same_delta": True, "delta_note": None, "has_script_profile": True}],
    "nearest": None, "free_bytes": 500 * GB, "needed_bytes": 14_600_000_000, "local_copy": None}


def model(mid, **kw):
    m = {"id": mid, "backend": "groot", "arm": "right", "variant": "eef", "steps": [{"step": 6000, "size_bytes": 1000, "variant": None, "files": []}], "dataset_ids": [], "dataset_link": "none", "dataset_link_basis": None,
         "offline": {"rows": [], "best": None}, "offline_episodes": [], "inference_profiles": [], "real_runs": {"count": 0, "outcomes": {}}, "run_stats": {}, "script_tally": None, "mtime": 1790000000.0,
         "mtime_iso": "2026-11-26T10:00:00", "size_bytes": 1000, "notes": "", "warnings": [], "image_fit": "unknown", "image_fit_source": None, "progress": {}}
    m.update(kw)
    return m


@pytest.fixture(scope="module")
def R(tmp_path_factory):
    act = model("thor_act", backend="lerobot", policy_type="act", runnable=False, arm=None, variant=None, steps=[
        {"step": None, "name": "model_040k", "size_bytes": 206_800_000, "n_files": 6, "train_steps": 100000, "mtime": 1790000000.0, "files": []},
        {"step": None, "name": "model_100k", "size_bytes": 206_800_000, "n_files": 6, "train_steps": 100000, "mtime": 1790000000.0, "files": []}],
        info=ACT_RESULT["info"], train_dataset_name="thor_all", train_dataset_id="local/thor_all", size_bytes=413_600_000, image_fit="stretch", image_fit_source="import", imported={"imported_at": "2026-11-26T11:00:00"},
        extra_files=ACT_RESULT["extra_files"], training_curve={"points": []})
    groot = model("grootA", image_fit="unknown")
    dit = model("dit_right", backend="dit", policy_type="dit", runnable=False, arm=None, variant=None, steps=[], info={}, image_fit="unknown")
    api = {"/api/models": [groot, act, dit], "/api/model?id=thor_act": act, "/api/model?id=grootA": dict(groot, training_curve={"points": []}), "/api/runs": [], "/api/datasets": [{"id": "local/thor_all", "episodes": 3, "arms": []}]}
    tmp = tmp_path_factory.mktemp("other_models_fe")
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps({"api": api, "routes": [], "ids": {}, "scenario": str(SCENARIO), "scenario_data": {"inspect": ACT_RESULT, "groot": GROOT_RESULT}}))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["errorsFinal"] == [], out["errorsFinal"]
    return out["scenario"]


def test_zip_files_are_listed_and_the_inside_view_of_an_act_model(R):
    assert R["list"] == ["thor_act.zip", "new_model.tar"] or sorted(R["list"]) == ["new_model.tar", "thor_act.zip"]
    for s in ("Kind", "LeRobot, ACT", "model_040k", "model_100k", "Cameras", "head (3x480x640)", "wrist_right", "knife_left", "Takes in14 numbers", "Gives out14 numbers", "Steps at a time100",
              "Frames per second30", "Training steps100000, batch 8", "Trained onthor_all"):
        assert s in R["other"], s
    assert "From the colleague: thor_act/README.txt" in R["step2"] and "run it from a terminal" in R["step2"] and R["evil"] == []
    assert "This kind of model runs from its own terminal script; the hub cannot run it yet." in R["step2"]
    assert R["hasRunsLike"] is False and R["hasKeep"] is False                                    # no run settings and no copy on this computer for another kind


def test_the_image_fit_answer_is_required_and_sent(R):
    assert R["fitOptions"] == [["crop", False], ["stretch", False], ["unknown", False]]
    assert R["goBefore"] is True and R["whyBefore"] == "Answer the question about the training images first." and R["goAfter"] is False
    assert R["post"] == [{"action": "import_model", "inbox": 0, "name": "thor_act.zip", "id": "thor_act", "runs_like": "", "instruction": "", "image_fit": "crop"}]


def test_after_an_import_of_another_kind_there_is_no_copy_on_this_computer_link(R):
    assert "Done:" in R["done"] and "terminal script" in R["done"] and R["keepCopyLink"] is False
    assert R["groot"] == {"runsLike": True, "fit": True, "keep": False}
    assert "not writable" in R["unwritable"] and "/media/x/models" in R["unwritable"]


def test_the_models_page_shows_the_kind_chip_and_no_run_button_for_the_other_kinds(R):
    assert "ACT" in R["chips"] and "DiT" in R["chips"] and "GR00T" in R["chips"]
    assert R["listRow"] is not None and "ACT" in R["listRow"] and R["listRowRunButtons"] == 0
    assert R["grootRowHasRun"] and R["grootRowHasRun"] > 0


def test_the_model_page_of_an_act_model(R):
    assert R["pageHint"] == "This kind of model runs from its own terminal script; the hub cannot run it yet."
    assert R["runButton"] is False
    for s in ("Cameras", "head (3x480x640)", "Takes in14 numbers", "Steps at a time100", "Frames per second30", "Training steps100000, batch 8", "Step folders (2)"):
        assert s in R["page"], s
    assert "model_100k" in R["stepsTable"] and R["datasetLink"] == ["#/dataset/local%2Fthor_all"]          # a catalog dataset has that id: a link
    assert R["extraPre"] == ["<script>alert(1)</script> run it from a terminal", "print('x')"]


def test_the_image_fit_line_and_form_on_every_model_page(R):
    assert R["fitText"] == "Made 640x480 by: Squeezed to fit (stretch) (said when the model was added)" and R["fitNotice"] == []
    assert R["fitPost"] == [{"action": "set_model_image_fit", "model_id": "thor_act", "value": "crop"}]
    assert "Not known" in R["grootFit"] and "Check which fit the training data used before running on the robot" in R["grootFit"] and R["grootFitValue"] == "unknown"
