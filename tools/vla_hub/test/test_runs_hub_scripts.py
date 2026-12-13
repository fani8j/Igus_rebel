"""The Runs page 2026-11-16 (evening): the hub's own script runs, the terminal logs of the guides folders, and the model link of a gr00t_real_infer
log (hub record, folder name, --model-type guess, none)."""
import json
import os
import time
from pathlib import Path

import pytest
import yaml

from fixtures import write_real_infer
from vla_hub import runs as rn
from vla_hub.catalog import Catalog
from vla_hub.config import Config, load_config

RUN = "20261116_120000"


def guide_globs(groot: Path):
    return [str(groot / "inference_code_*" / "*" / "real_infer_logs"), str(groot / "guides" / "*" / "real_infer_logs"),
            str(groot / "guides" / "*" / "*" / "real_infer_logs"), str(groot / "guides" / "*" / "*" / "*" / "real_infer_logs")]


@pytest.fixture
def cat(world):
    return Catalog(world.config(real_infer_log_globs=guide_globs(world.groot)))


def by_id(c):
    return {r["id"]: r for r in c.list_runs()}


def hub_run(world, run=RUN, model="modelX", log=True, bag=True, end_kind="finished", moves=True, snap=False, mid_ok=True, name="real_infer_20261116_120001.jsonl"):
    d = world.store / "script_runs" / run
    d.mkdir(parents=True)
    cj = {"schema": "vla_hub.script_run/v1", "run_id": run, "run_dir": str(d), "model_id": model, "target": "real", "mode": "cont_half", "mode_label": "Continuous, half speed", "moves": moves,
          "flaps": ["LidBack"], "speed": 0.5, "names": {"arm_prefix": "arm_right_"}, "options": {"go_start": True, "max_steps": 600, "speed_scale": 0.5, "start_pose": None},
          "script": {"name": "nov15", "label": "15 Nov 2026", "path": "/x/gr00t_real_infer.py", "sha256": "ab" * 32, "files": {}, "features": ["goal_onehot"]},
          "command_line": "cd /x && python3 gr00t_real_infer.py", "started_iso": "2026-11-16T12:00:00", "ended_iso": "2026-11-16T12:01:30", "end_kind": end_kind,
          "ended_by": "the script ended by itself (exit code 0)", "exit_code": 0, "state": "finished"}
    if bag:
        cj["bag"] = {"on": True, "dir": str(d / "bag"), "topics": ["/joint_states", "/igus_rebel_right/hardware_state"], "state": "saved", "problem": None}
        (d / "bag").mkdir()
        (d / "bag" / "a_0.db3").write_bytes(b"x" * 2048)
        (d / "bag" / "metadata.yaml").write_text(yaml.safe_dump({"rosbag2_bagfile_information": {"duration": {"nanoseconds": 90_000_000_000}, "message_count": 30,
                                                                  "topics_with_message_count": [{"topic_metadata": {"name": "/joint_states", "type": "sensor_msgs/msg/JointState"}, "message_count": 30}]}}))
    (d / "command.json").write_text(json.dumps(cj))
    (d / "console.log").write_text("out\n")
    if snap:
        (d / "snap").mkdir()
        (d / "snap" / "head.png").write_bytes(b"png")
    if log:
        write_real_infer(d / "real_infer_logs" / name, n=3, model_type="segmented", goal_onehot=True)
    return d


def test_the_default_globs_and_the_shipped_config_have_the_three_guides_folders():
    want = ["/groot/guides/*/real_infer_logs", "/groot/guides/*/*/real_infer_logs", "/groot/guides/*/*/*/real_infer_logs"]
    for globs in (Config().real_infer_log_globs, load_config().real_infer_log_globs):
        for w in want:
            assert any(g.endswith(w) for g in globs), (w, globs)
        assert any(g.endswith("/groot/inference_code_*/*/real_infer_logs") for g in globs)


def test_a_hub_script_run_with_a_log_is_a_run_linked_exactly_by_its_record(world, cat):
    hub_run(world, snap=True)
    r = by_id(cat)["real_infer_20261116_120001"]
    assert r["kind"] == "gr00t_real_infer" and r["model_id"] == "modelX" and r["model_link"] == "hub" and r["queries"] == 3
    assert r["started_iso"] == "2026-11-16T12:00:00" and r["duration_s"] == 90.0 and r["arm"] == "right" and r["mode"] == "execute" and r["abnormal"] is False
    sr = r["script_run"]
    assert sr["run_id"] == RUN and sr["target"] == "real" and sr["mode_label"] == "Continuous, half speed" and sr["options"]["max_steps"] == 600
    assert sr["script"]["label"] == "15 Nov 2026" and sr["end_kind"] == "finished" and sr["has_console"] is True and sr["snap"] == ["head.png"]
    assert sr["bag"]["state"] == "saved" and sr["bag"]["size_bytes"] > 2048 and sr["bag"]["duration_s"] == 90.0 and sr["bag"]["topics"] == [
        {"name": "/joint_states", "type": "sensor_msgs/msg/JointState", "count": 30}]
    d = cat.run_detail("real_infer_20261116_120001")
    assert len(d["series"]["state"]) == 3 and d["script_run"]["run_id"] == RUN


def test_a_hub_run_that_failed_before_logging_is_still_listed_with_what_is_known(world, cat):
    hub_run(world, run="20261116_130000", log=False, bag=False, end_kind="failed", moves=False)
    r = by_id(cat)["script_run_20261116_130000"]
    assert r["model_id"] == "modelX" and r["model_link"] == "hub" and r["queries"] == 0 and r["script_run"]["end_kind"] == "failed" and r["abnormal"] is True
    assert r["script_run"]["bag"] is None and r["mode"] == "observe"
    assert cat.run_detail("script_run_20261116_130000")["series"] is None


def test_a_hub_run_naming_an_unknown_model_or_a_foreign_record_has_no_model_and_no_guess(world, cat):
    hub_run(world, model="not_a_model")
    r = by_id(cat)["real_infer_20261116_120001"]
    assert r["model_id"] is None and r["model_link"] is None                  # never guessed from --model-type segmented
    d = world.store / "script_runs" / "20261116_140000"
    d.mkdir()
    (d / "command.json").write_text(json.dumps({"schema": "something_else"}))
    (world.store / "script_runs" / "not_a_run").mkdir()
    assert not [x for x in by_id(cat) if x.startswith("script_run_2026111614") or x.startswith("real_infer_2026111614")]


def test_the_sidecar_still_wins_over_every_link(world, cat):
    hub_run(world)
    cat.update_sidecar("runs", "real_infer_20261116_120001", {"model_id": "modelY"})
    r = by_id(cat)["real_infer_20261116_120001"]
    assert r["model_id"] == "modelY" and r["model_link"] == "sidecar"


def test_a_terminal_log_is_linked_by_a_folder_name_on_its_path_the_deepest_one(world, cat):
    write_real_infer(world.groot / "guides" / "modelX" / "run_as_received" / "real_infer_logs" / "real_infer_20261116_101010.jsonl", model_type="segmented", goal_onehot=True)
    write_real_infer(world.groot / "guides" / "modelX" / "modelY" / "real_infer_logs" / "real_infer_20261116_101111.jsonl", model_type="segmented")
    write_real_infer(world.groot / "guides" / "modelY" / "x" / "y" / "real_infer_logs" / "real_infer_20261116_101212.jsonl")
    got = by_id(cat)
    assert (got["real_infer_20261116_101010"]["model_id"], got["real_infer_20261116_101010"]["model_link"]) == ("modelX", "folder")
    assert (got["real_infer_20261116_101111"]["model_id"], got["real_infer_20261116_101111"]["model_link"]) == ("modelY", "folder")
    assert (got["real_infer_20261116_101212"]["model_id"], got["real_infer_20261116_101212"]["model_link"]) == ("modelY", "folder")


def test_the_model_type_guess_is_never_used_under_guides_or_with_goal_onehot(world, cat):
    old = by_id(cat)["real_infer_20261109_190931"]                            # inference_code_*: the old guess (clean -> modelY) stays
    assert old["model_id"] == "modelY" and old["model_link"] == "seed"
    write_real_infer(world.groot / "guides" / "somewhere" / "real_infer_logs" / "real_infer_20261116_111111.jsonl", model_type="clean")
    write_real_infer(world.groot / "inference_code_20261116" / "rebel" / "real_infer_logs" / "real_infer_20261116_111212.jsonl", model_type="clean", goal_onehot=True)
    write_real_infer(world.groot / "inference_code_20261116" / "rebel" / "real_infer_logs" / "real_infer_20261116_111313.jsonl", model_type="clean", goal_onehot=False)
    got = by_id(cat)
    assert got["real_infer_20261116_111111"]["model_id"] is None and got["real_infer_20261116_111111"]["model_link"] is None       # under guides: no guess
    assert got["real_infer_20261116_111212"]["model_id"] is None                                                                   # goal_onehot true: no guess
    assert got["real_infer_20261116_111313"]["model_id"] == "modelY" and got["real_infer_20261116_111313"]["model_link"] == "seed"  # goal_onehot false: guess as before


def test_a_hub_log_is_not_listed_twice_when_a_glob_also_reaches_it(world):
    hub_run(world)
    c = Catalog(world.config(real_infer_log_globs=guide_globs(world.groot) + [str(world.store / "script_runs" / "*" / "real_infer_logs")]))
    assert [x for x in c.list_runs() if x["id"].startswith("real_infer_20261116")] != [] and len([x for x in c.list_runs() if x["id"].endswith("20261116_120001")]) == 1
    assert not [x for x in c.list_runs() if x["id"].startswith("gr00t_real_infer~")]


def test_the_scan_does_not_parse_an_unchanged_log_again_and_stays_fast_with_hundreds_of_logs(world, cat, monkeypatch):
    hub_run(world)
    base = world.groot / "guides" / "modelX" / "run_as_received" / "real_infer_logs"
    for i in range(300):
        write_real_infer(base / f"real_infer_20261116_{200000 + i}.jsonl", n=3, model_type="segmented", goal_onehot=True)
    first = cat.list_runs()
    assert len([x for x in first if x["kind"] == "gr00t_real_infer"]) >= 302
    calls = {"real": 0, "script": 0}
    orig_r, orig_s = rn.parse_real_infer, rn.parse_script_run
    monkeypatch.setattr(rn, "parse_real_infer", lambda p: (calls.__setitem__("real", calls["real"] + 1), orig_r(p))[1])
    monkeypatch.setattr(rn, "parse_script_run", lambda *a: (calls.__setitem__("script", calls["script"] + 1), orig_s(*a))[1])
    cat.refresh()
    t = time.monotonic()
    again = cat.list_runs()
    dt = time.monotonic() - t
    assert calls == {"real": 0, "script": 0} and len(again) == len(first)
    assert dt < 3.0, dt
    p = base / "real_infer_20261116_200000.jsonl"                             # a changed log is parsed again, and only that one
    p.write_text(p.read_text() + json.dumps({"n": 9, "steps": 99, "q": [0.0] * 6}) + "\n")
    cat.refresh()
    cat.list_runs()
    assert calls["real"] == 1 and calls["script"] == 0
