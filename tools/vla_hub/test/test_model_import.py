"""Add a model: the pure functions of vla_hub/model_import.py (no server)."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

from import_fixtures import HI, LO, conf_dict, make_archive, stats_dict
from vla_hub import model_import as mi
from vla_hub.models import groot_conf_info

TOOL = Path(__file__).resolve().parents[1]
REPO = TOOL.parents[1]
GROOT_CFG_DIR = REPO / "tools" / "groot_inference"
DRIVE_CKPTS = Path("/media/farhan/My Passport/igus_nvidia/groot/checkpoints")
SCRIPT = b"print('tested')\n"
SCRIPT_SHA = hashlib.sha256(SCRIPT).hexdigest()


# ------------------------------------------------------------------------------------------------------------- inbox
def test_list_inbox_takes_only_plain_archive_files_directly_in_the_folder(tmp_path):
    a, b = tmp_path / "in1", tmp_path / "in2"
    a.mkdir()
    b.mkdir()
    (a / "m1.tar").write_bytes(b"x" * 10)
    (a / "m2.tar.gz").write_bytes(b"x" * 20)
    (a / "m3.tgz").write_bytes(b"x")
    (a / "M4.TAR").write_bytes(b"x")
    (a / "notes.txt").write_text("x")
    (a / "folder.tar").mkdir()                              # a folder named like an archive
    (a / "sub").mkdir()
    (a / "sub" / "deep.tar").write_bytes(b"x")              # no recursion
    (a / "link.tar").symlink_to(a / "m1.tar")               # no symlinks
    os.utime(a / "m1.tar", (1_790_000_000, 1_790_000_000))
    os.utime(a / "m2.tar.gz", (1_790_000_500, 1_790_000_500))
    os.utime(a / "m3.tgz", (1_700_000_000, 1_700_000_000))
    os.utime(a / "M4.TAR", (1_600_000_000, 1_600_000_000))
    out = mi.list_inbox([str(a), str(b), str(tmp_path / "missing")])
    assert [o["index"] for o in out] == [0, 1, 2]
    assert [f["name"] for f in out[0]["files"]][:2] == ["m2.tar.gz", "m1.tar"]                 # newest first
    assert {f["name"] for f in out[0]["files"]} == {"m1.tar", "m2.tar.gz", "m3.tgz", "M4.TAR"}
    assert out[0]["files"][0]["size_bytes"] == 20 and out[0]["files"][0]["mtime"] == 1_790_000_500
    assert out[1] == {"index": 1, "dir": str(b), "exists": True, "files": []}
    assert out[2]["exists"] is False and out[2]["files"] == []


def test_listing_never_opens_an_archive(tmp_path, monkeypatch):
    (tmp_path / "x.tar").write_bytes(b"not a tar")
    monkeypatch.setattr(tarfile, "open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("opened")))
    assert mi.list_inbox([str(tmp_path)])[0]["files"][0]["name"] == "x.tar"


@pytest.mark.parametrize("inbox,name,status", [(0, "../x.tar", 400), (0, "/etc/passwd", 400), (0, "sub/x.tar", 400), (0, "", 400), (0, "nothere.tar", 404),
                                              (5, "x.tar", 400), (-1, "x.tar", 400), (True, "x.tar", 400), ("0", "x.tar", 400), (0, None, 400), (0, "link.tar", 404)])
def test_resolve_archive_refuses_everything_that_is_not_in_a_fresh_listing(tmp_path, inbox, name, status):
    (tmp_path / "x.tar").write_bytes(b"x")
    (tmp_path / "link.tar").symlink_to(tmp_path / "x.tar")
    with pytest.raises(mi.ImportRefused) as e:
        mi.resolve_archive([str(tmp_path)], inbox, name)
    assert e.value.status == status


def test_resolve_archive_returns_the_checked_path(tmp_path):
    (tmp_path / "x.tar").write_bytes(b"abc")
    r = mi.resolve_archive([str(tmp_path)], 0, "x.tar")
    assert r["path"] == str(tmp_path / "x.tar") and r["size_bytes"] == 3


# --------------------------------------------------------------------------------------------------------- inspection
def test_inspect_a_good_archive(tmp_path):
    p = make_archive(tmp_path / "new_mocap_flaps_norm.tar", top="whatever_the_top_is")
    r = mi.inspect_archive(p, pinned_script_sha=SCRIPT_SHA)
    assert r["ok"] and r["problems"] == []
    assert r["suggested_id"] == "new_mocap_flaps_norm"
    assert [c["step"] for c in r["checkpoints"]] == [6000] and r["checkpoints"][0]["folder"] == "checkpoint-6000"
    assert r["top"] == "whatever_the_top_is"
    assert (r["arm"], r["variant"]) == ("right", "eef")
    assert r["video_keys"] == ["head", "wrist_right"] and r["state_keys"] == ["eef_9d", "single_arm"] and r["action_keys"] == ["eef_9d", "single_arm"]
    assert r["action_delta_indices"] == list(range(0, 32, 2)) and r["action_horizon"] == 40
    assert r["train_dataset_name"] == "train_set_x" and r["training_steps"] == 6000
    names = {e["name"] for e in r["extra_files"]}
    assert names == {"whatever_the_top_is/gr00t_real_infer.py", "whatever_the_top_is/inference_instruction.txt"}        # big.bin is no extra file
    txt = next(e for e in r["extra_files"] if e["name"].endswith("inference_instruction.txt"))["text"]
    assert txt.startswith("open the front flap")
    assert r["script"] == {"included": True, "name": "whatever_the_top_is/gr00t_real_infer.py", "sha256": SCRIPT_SHA, "same_as_tested": True, "tested_sha256": SCRIPT_SHA}
    assert r["total_bytes"] == sum(c["size_bytes"] for c in r["checkpoints"]) and r["total_bytes"] > 2000
    assert r["_statistics"]["new_embodiment"]["action"]["single_arm"]["min"] == LO
    assert r["signature"] == list(mi.kind_signature(mi.archive_model_view(r)))
    assert not any(k.startswith("_") for k in mi.public_view(r))
    json.dumps(mi.public_view(r))


def test_inspect_says_when_the_script_is_a_different_version(tmp_path):
    p = make_archive(tmp_path / "a.tar", extra_script=b"print('other')\n")
    r = mi.inspect_archive(p, pinned_script_sha=SCRIPT_SHA)
    assert r["ok"] and r["script"]["included"] and r["script"]["same_as_tested"] is False
    r = mi.inspect_archive(make_archive(tmp_path / "b.tar", extras=False), pinned_script_sha=SCRIPT_SHA)
    assert r["script"]["included"] is False and r["extra_files"] == []


def test_inspect_reads_the_same_conf_as_the_catalog(tmp_path):
    """The archive view and the catalog read conf.yaml with ONE function: they cannot disagree."""
    conf = conf_dict(video=("head", "wrist_left"), state=("single_arm",), action=("single_arm",), deltas=(0, 1, 2, 3), horizon=16, eef=False)
    r = mi.inspect_archive(make_archive(tmp_path / "j.tar", conf=conf))
    info = groot_conf_info(conf)
    assert (r["arm"], r["variant"], r["action_delta_indices"], r["action_horizon"]) == (info["arm"], info["variant"], info["action_delta_indices"], info["horizon"])
    assert (r["arm"], r["variant"]) == ("left", "joint")


def test_inspect_a_gzip_archive_gives_the_same_answer(tmp_path):
    a = mi.inspect_archive(make_archive(tmp_path / "a.tar", top="t"), SCRIPT_SHA)
    b = mi.inspect_archive(make_archive(tmp_path / "a.tar.gz", top="t", gz=True), SCRIPT_SHA)
    c = mi.inspect_archive(make_archive(tmp_path / "a.tgz", top="t", gz=True), SCRIPT_SHA)
    for x in (b, c):
        assert x["ok"] and x["checkpoints"] == a["checkpoints"] and x["total_bytes"] == a["total_bytes"] and x["extra_files"] == a["extra_files"]
        assert x["script"] == a["script"] and x["signature"] == a["signature"]


def test_inspect_never_extracts(tmp_path, monkeypatch):
    p = make_archive(tmp_path / "a.tar")
    monkeypatch.setattr(tarfile.TarFile, "extractall", lambda *a, **k: (_ for _ in ()).throw(AssertionError("extractall")))
    monkeypatch.setattr(tarfile.TarFile, "extract", lambda *a, **k: (_ for _ in ()).throw(AssertionError("extract")))
    before = sorted(os.listdir(tmp_path))
    assert mi.inspect_archive(p)["ok"]
    assert sorted(os.listdir(tmp_path)) == before


def _problems(path):
    r = mi.inspect_archive(path)
    assert r["ok"] is False and r["problems"], r
    return " | ".join(r["problems"])


def test_refused_archives(tmp_path):
    assert "no checkpoint folder" in _problems(make_archive(tmp_path / "a.tar", no_checkpoint=True))
    assert "more than one top-level folder" in _problems(make_archive(tmp_path / "b.tar", second_top=True))
    assert "'..' part" in _problems(make_archive(tmp_path / "c.tar", extra_members=[("some_top/../../evil.txt", b"x", tarfile.REGTYPE, "")]))
    assert "absolute path" in _problems(make_archive(tmp_path / "d.tar", extra_members=[("/etc/evil.txt", b"x", tarfile.REGTYPE, "")]))
    assert "missing" in _problems(make_archive(tmp_path / "e.tar", skip_shard=True))
    p = tmp_path / "f.tar"
    p.write_bytes(b"this is not a tar archive at all" * 40)
    assert "cannot be read" in _problems(p) or "could not be read" in _problems(p)
    assert "cannot be read" in _problems(tmp_path / "does_not_exist.tar")


@pytest.mark.parametrize("type_,link,word", [(tarfile.SYMTYPE, "/etc/passwd", "symbolic link"), (tarfile.LNKTYPE, "some_top/checkpoint-6000/config.json", "hard link"),
                                            (tarfile.CHRTYPE, "", "special file"), (tarfile.FIFOTYPE, "", "special file")])
def test_a_link_or_device_inside_a_checkpoint_folder_is_refused(tmp_path, type_, link, word):
    p = make_archive(tmp_path / "a.tar", extra_members=[("some_top/checkpoint-6000/evil", None, type_, link)])
    assert word in _problems(p)


def test_a_link_outside_the_checkpoint_folders_is_ignored(tmp_path):
    """Only the part that would be extracted has to be plain files and folders."""
    p = make_archive(tmp_path / "a.tar", extra_members=[("some_top/readme_link", None, tarfile.SYMTYPE, "gr00t_real_infer.py")])
    assert mi.inspect_archive(p)["ok"]


def test_a_missing_shard_named_in_the_index_is_refused_and_a_complete_one_is_not(tmp_path):
    assert mi.inspect_archive(make_archive(tmp_path / "a.tar", shards=3))["ok"]
    t = _problems(make_archive(tmp_path / "b.tar", shards=3, skip_shard=True))
    assert "model-00003-of-00003.safetensors" in t
    assert "no model weight files" in _problems(make_archive(tmp_path / "c.tar", shards=0, no_index=True))


def test_two_checkpoint_steps_and_the_latest_one_is_read(tmp_path):
    r = mi.inspect_archive(make_archive(tmp_path / "a.tar", steps=[2000, 6000]))
    assert r["ok"] and [c["step"] for c in r["checkpoints"]] == [2000, 6000] and r["training_steps"] == 6000


def test_a_statistics_file_that_is_missing_is_reported_not_fatal(tmp_path):
    r = mi.inspect_archive(make_archive(tmp_path / "a.tar", stats=None))
    assert r["ok"] and r["has_statistics"] is False and r["_statistics"] is None


# -------------------------------------------------------------------------------------------------------------- names
@pytest.mark.parametrize("name,ok", [("new_mocap_flaps_norm", True), ("a1", True), ("a", False), ("1abc", True), ("_abc", False), ("-abc", False), (".abc", False),
                                    ("a b", False), ("a/b", False), ("..", False), ("x" * 80, True), ("x" * 81, False), ("", False), (None, False), (5, False), ("ä1x", False)])
def test_validate_id_rule(name, ok):
    if ok:
        assert mi.validate_id(name) == name
    else:
        with pytest.raises(mi.ImportRefused) as e:
            mi.validate_id(name)
        assert e.value.status == 400


def test_validate_id_refuses_an_existing_model_or_folder(tmp_path):
    (tmp_path / "taken_folder").mkdir()
    (tmp_path / "dangling").symlink_to(tmp_path / "nowhere")
    with pytest.raises(mi.ImportRefused) as e:
        mi.validate_id("modelX", {"modelX"}, str(tmp_path))
    assert e.value.status == 409
    for n in ("taken_folder", "dangling"):
        with pytest.raises(mi.ImportRefused):
            mi.validate_id(n, set(), str(tmp_path))
    assert mi.validate_id("fresh_one", {"modelX"}, str(tmp_path)) == "fresh_one"


def test_suggested_id_is_valid_whatever_the_file_is_called():
    for n in ("new_mocap_flaps_norm.tar", "My Model (1).tar.gz", "x.tgz", "_.tar", "???.tar", "ä.tar", "a" * 200 + ".tar"):
        assert mi.ID_RE.match(mi.suggest_id(n)), n
    assert mi.suggest_id("My Model (1).tar.gz") == "My_Model_1_"


@pytest.mark.parametrize("text,ok", [("open the front flap", True), ("x", True), ("x" * 200, True), ("x" * 201, False), ("", False), ("-x", False), ("a\nb", False),
                                    ("a\x00b", False), ("tab\there", False), (None, False), (3, False), ("ünï ok", True)])
def test_instruction_rule(text, ok):
    if ok:
        assert mi.validate_instruction(text) == text
    else:
        with pytest.raises(mi.ImportRefused):
            mi.validate_instruction(text)


# --------------------------------------------------------------------------------------------------- training range
def test_training_range_rounds_inward_to_1e_minus_4():
    r = mi.training_range(stats_dict(), "single_arm")
    assert r["min"] == [-1.0, -0.5, 0.0124, -2.0, -1.5561, -0.3]                     # min up (towards +), also for negatives
    assert r["max"] == [1.3688, 0.9, 2.0, 1.0, 1.0, 0.7777]                          # max down
    assert all(a >= b for a, b in zip(r["min"], LO)) and all(a <= b for a, b in zip(r["max"], HI))
    assert mi.training_range(stats_dict([-0.123456789] * 6, [0.123456789] * 6), "single_arm") == {"min": [-0.1234] * 6, "max": [0.1234] * 6}
    assert mi.training_range(stats_dict([0.00001] * 6, [0.1] * 6), "single_arm")["min"] == [0.0001] * 6


@pytest.mark.parametrize("stats,key", [(stats_dict([float("nan")] + LO[1:], HI), "single_arm"), (stats_dict(LO, [float("inf")] + HI[1:]), "single_arm"),
                                       (stats_dict([0.5] * 6, [0.5] * 6), "single_arm"), (stats_dict([0.12341] * 6, [0.12349] * 6), "single_arm"),
                                       (stats_dict(), "nope"), ({}, "single_arm"), (None, "single_arm"), (stats_dict(LO[:5], HI), "single_arm"),
                                       ({"new_embodiment": {"action": {"single_arm": {"min": "x", "max": "y"}}}}, "single_arm")])
def test_training_range_refuses_what_it_cannot_trust(stats, key):
    with pytest.raises(mi.ImportRefused):
        mi.training_range(stats, key)


def test_pick_action_key():
    assert mi.pick_action_key(["eef_9d", "single_arm"]) == "single_arm"
    assert mi.pick_action_key(["joints"]) == "joints"
    with pytest.raises(mi.ImportRefused):
        mi.pick_action_key(["a", "b"])
    with pytest.raises(mi.ImportRefused):
        mi.pick_action_key(None)


EXISTING = [("rollout_config_right_new_mocap_eef_segmented.yaml", "new_mocap_flaps_segmented_rebel_lid_eef"),
            ("rollout_config_right_wp_by_rounds_eef.yaml", "wp_by_rounds_v21_eef"), ("rollout_config_right_new_mocap_norm_eef.yaml", "new_mocap_flaps_norm")]


@pytest.mark.parametrize("cfg_name,model", EXISTING)
def test_training_range_gives_the_real_numbers_of_the_existing_configs(cfg_name, model):
    """The rule of the configs made by hand on 2026-11-15 / 16: statistics.json of the checkpoint, read-only from the drive."""
    cfg_path = GROOT_CFG_DIR / cfg_name
    stats = sorted((DRIVE_CKPTS / model).glob("checkpoint-*/statistics.json"))
    if not cfg_path.is_file() or not stats:
        pytest.skip("drive not mounted or config not present")
    cfg = yaml.safe_load(cfg_path.read_text())
    assert mi.training_range(json.loads(stats[-1].read_text()), cfg["model"]["action_key"]) == cfg["training_range"]


# ------------------------------------------------------------------------------------------------------ signatures
def M(mid, *, variant="eef", arm="right", video=("head", "wrist_right"), state=("eef_9d", "single_arm"), action=("eef_9d", "single_arm"), deltas=tuple(range(0, 32, 2)),
      cfg=True, mtime=100.0, backend="groot", horizon=40):
    return {"id": mid, "backend": backend, "variant": variant, "arm": arm, "modality": {"video": list(video), "state": list(state), "action": list(action)},
            "action_delta_indices": list(deltas) if deltas is not None else None, "action_horizon": horizon, "mtime": mtime,
            "inference_profiles": [{"kind": "rollout_config", "name": f"rollout_config_{mid}.yaml", "file": f"/x/rollout_config_{mid}.yaml", "instruction": f"do {mid}"}] if cfg else []}


def test_kind_signature_ignores_key_order_and_uses_the_number_of_steps():
    a = M("a", video=("wrist_right", "head"), deltas=tuple(range(16)))
    b = M("b", deltas=tuple(range(0, 32, 2)))
    assert mi.kind_signature(a) == mi.kind_signature(b) == ("eef", "right", ("head", "wrist_right"), ("eef_9d", "single_arm"), ("eef_9d", "single_arm"), 16)
    assert mi.kind_signature(M("c", deltas=None, horizon=40))[-1] == 40


def test_match_templates_best_first_same_delta_then_newest():
    models = [M("old_same", mtime=1), M("new_same", mtime=9), M("newest_other_delta", deltas=tuple(range(16)), mtime=99), M("other_kind", state=("single_arm",)),
              M("no_config", cfg=False, mtime=500), M("turbo", backend="turbovla", mtime=600), M("left", arm="left")]
    sig = mi.kind_signature(M("new"))
    t = mi.match_templates(sig, models, own_delta=list(range(0, 32, 2)))
    assert [x["id"] for x in t] == ["new_same", "old_same", "newest_other_delta"]
    assert t[0]["same_delta"] and t[0]["delta_note"] is None
    assert t[2]["same_delta"] is False and "0..15 step 1" in t[2]["delta_note"] and "0..30 step 2" in t[2]["delta_note"]
    assert t[0]["rollout_config"] == "rollout_config_new_same.yaml" and t[0]["instruction"] == "do new_same"
    assert mi.match_templates(sig, models, own_delta=None)[0]["id"] == "newest_other_delta"        # unknown delta: nothing is "different"
    assert mi.match_templates(mi.kind_signature(M("x", action=("goal_onehot", "single_arm"))), models) == []


def test_nearest_kind_names_the_difference_in_plain_words():
    models = [M("known_a"), M("far", variant="joint", arm="left", state=("single_arm",), action=("single_arm",), video=("head",))]
    new = M("new", state=("eef_9d", "goal_onehot", "single_arm"))
    n = mi.nearest_kind(mi.kind_signature(new), models)
    assert n["model"] == "known_a" and n["differences"] == ["takes an extra input: goal_onehot"]
    n = mi.nearest_kind(mi.kind_signature(M("n2", video=("head", "scene", "wrist_right"), deltas=tuple(range(8)))), models)
    assert any("takes an extra camera: scene" in d for d in n["differences"]) and any("8 steps" in d for d in n["differences"])
    assert mi.nearest_kind(("eef", "right", (), (), (), 1), [M("only_no_cfg", cfg=False)]) is None


# ------------------------------------------------------------------------------------------- generated rollout config
def _real_templates():
    return sorted(p for p in GROOT_CFG_DIR.glob("rollout_config_right_*eef*.yaml") if (yaml.safe_load(p.read_text()).get("policy") or {}).get("backend", "groot") == "groot")


def test_there_are_real_templates():
    assert len(_real_templates()) >= 3


@pytest.mark.parametrize("tpl", _real_templates(), ids=lambda p: p.name)
def test_generated_config_loads_like_the_template_except_range_instruction_and_path(tmp_path, tpl):
    from vla_hub.robot import policy_core as PC
    rng = mi.training_range(stats_dict([-1.2, -1.0, -1.0, -1.5, -1.5, -1.0], [1.2, 1.5, 1.0, 1.5, 1.5, 1.0]), "single_arm")
    goal = (yaml.safe_load(tpl.read_text()).get("model") or {}).get("goal_onehot")
    other = goal["instructions"][1] if goal else "open the front, back and right flaps of the cardboard box"
    for ins in (None, other):
        text = mi.generate_rollout_config(tpl, rng, ins, model_id="new_one", template_name=tpl.name, date="2026-11-16")
        assert text.startswith("# rollout_config_new_one.yaml") and "Generated by the hub's Add a model page" in text and tpl.name in text
        out = tmp_path / f"rollout_config_new_one_{ins is None}.yaml"
        out.write_text(text)
        a, b = PC.load_policy_config(tpl), PC.load_policy_config(out)
        skip = ("training_range", "instruction", "_path")
        assert {k: v for k, v in a.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip}
        assert b["training_range"] == rng
        assert b["instruction"] == (ins if ins is not None else a["instruction"])
        assert b["_path"] == str(out)


def test_a_goal_one_hot_template_only_takes_its_own_instructions(tmp_path):
    t = tmp_path / "rollout_config_t.yaml"
    t.write_text(yaml.safe_dump({"policy": {"backend": "groot"}, "server": {}, "training_range": {"min": [0], "max": [1]}, "instruction": "open the front flap",
                                 "model": {"goal_onehot": {"state_key": "goal_onehot", "instructions": ["open the front flap", "open the back flap"]}}}))
    rng = {"min": [0.0] * 6, "max": [1.0] * 6}
    assert yaml.safe_load(mi.generate_rollout_config(t, rng, "open the back flap"))["instruction"] == "open the back flap"
    with pytest.raises(mi.ImportRefused) as e:
        mi.generate_rollout_config(t, rng, "open the left flap")
    assert "exactly these instructions" in e.value.message and e.value.status == 400
    assert yaml.safe_load(mi.generate_rollout_config(t, rng, None))["instruction"] == "open the front flap"


def test_nothing_in_a_rollout_config_is_resolved_relative_to_the_file():
    """load_config only records ``_path``; the hub's loader adds nothing: the generated file can live in the store as it is."""
    import inspect
    from vla_hub.robot import policy_core as PC
    src = inspect.getsource(PC.rollout().load_config)
    assert "parent" not in src and "dirname" not in src and "_path" in src


def test_generate_refuses_a_template_that_pins_a_checkpoint_hash(tmp_path):
    t = tmp_path / "rollout_config_t.yaml"
    t.write_text(yaml.safe_dump({"policy": {"backend": "groot"}, "server": {"expect_checkpoint_sha256": "a" * 64}, "training_range": {"min": [0], "max": [1]}, "instruction": "x"}))
    with pytest.raises(mi.ImportRefused):
        mi.generate_rollout_config(t, {"min": [0.0] * 6, "max": [1.0] * 6}, None)
    with pytest.raises(mi.ImportRefused):
        mi.generate_rollout_config(tmp_path / "nope.yaml", {"min": [0.0], "max": [1.0]}, None)


# -------------------------------------------------------------------------------------------------- script profiles
def test_script_profile_copy_rules():
    prof = {"args": ["--model-type", "clean", "--instruction", "open the front flap", "--max-steps", "3500"], "flaps": False}
    same = mi.derive_script_profile(prof, "open the front flap", "open the front flap")
    assert same == {"args": prof["args"], "flaps": False} and same["args"] is not prof["args"]
    assert mi.derive_script_profile(prof, None, "open the front flap")["args"] == prof["args"]
    ch = mi.derive_script_profile(prof, "open the back flap", "open the front flap")
    assert ch["args"] == ["--model-type", "clean", "--instruction", "open the back flap", "--max-steps", "3500"]
    plain = {"args": ["--model-type", "segmented"], "flaps": True}
    assert mi.derive_script_profile(plain, "open the back flap", "x") == {"args": ["--model-type", "segmented"], "flaps": True}          # nothing is added
    assert mi.derive_script_profile(None, "x", "y") is None


# ----------------------------------------------------------------------------------------------------- imported file
def _entry(**kw):
    e = {"imported_at": "2026-11-16T14:03:11", "archive": {"name": "x.tar", "size_bytes": 123, "mtime": 1.7e9}, "runs_like": "modelX",
         "rollout_config": "rollout_config_new_one.yaml", "script": {"args": ["--model-type", "segmented"], "flaps": True}}
    e.update(kw)
    return e


def test_imported_file_round_trip_and_re_read_on_change(tmp_path):
    assert mi.load_imported(tmp_path) == ({}, [])
    mi.write_imported(tmp_path, "new_one", _entry())
    models, w = mi.load_imported(tmp_path)
    assert w == [] and models["new_one"]["rollout_config"] == "rollout_config_new_one.yaml" and models["new_one"]["script"]["flaps"] is True
    assert mi.imported_rollout_links(models) == {"rollout_config_new_one.yaml": "new_one"}
    assert mi.imported_script_profiles(tmp_path) == {"new_one": {"args": ["--model-type", "segmented"], "flaps": True}}
    mi.write_imported(tmp_path, "other_one", _entry(archive=None, runs_like=None, rollout_config=None, script=None))
    models, _ = mi.load_imported(tmp_path)
    assert set(models) == {"new_one", "other_one"} and mi.imported_script_profiles(tmp_path).keys() == {"new_one"}
    with pytest.raises(mi.ImportRefused):
        mi.write_imported(tmp_path, "new_one", _entry())                                   # never replaced
    assert not [n for n in os.listdir(tmp_path) if n.endswith(".tmp")]


@pytest.mark.parametrize("text", ["models: [1, 2]\n", "models:\n  ok_one:\n    imported_at: x\n    surprise: 1\n", "{{{ not yaml", "other: 1\n",
                                 "models:\n  a:\n    imported_at: x\n", "models:\n  ok_one:\n    imported_at: x\n    rollout_config: ../../etc/passwd\n",
                                 "models:\n  ok_one:\n    imported_at: x\n    script: {args: []}\n"])
def test_an_invalid_imported_file_is_ignored_as_a_whole_with_a_warning(tmp_path, text):
    (tmp_path / mi.IMPORTED_FILE).write_text(text)
    models, w = mi.load_imported(tmp_path)
    assert models == {} and len(w) == 1 and mi.IMPORTED_FILE in w[0]
    assert mi.imported_script_profiles(tmp_path) == {}
    with pytest.raises(mi.ImportRefused):
        mi.write_imported(tmp_path, "x1", _entry())                                        # an invalid file is never rewritten
    assert (tmp_path / mi.IMPORTED_FILE).read_text() == text


def test_leftovers_are_listed_and_free_bytes_works(tmp_path):
    (tmp_path / ".import-x-1").mkdir()
    (tmp_path / "model").mkdir()
    (tmp_path / ".hidden").mkdir()
    assert mi.leftover_imports(str(tmp_path)) == [".import-x-1"]
    assert mi.free_bytes(str(tmp_path / "not" / "there")) > 0


# -------------------------------------------------------------------------------------------------- extraction child
def _extract(arch, tmp, final, extras, top, total, files, prefixes, env=None):
    cmd = [sys.executable, "-m", "vla_hub.model_import", "extract", "--archive", str(arch), "--tmp", str(tmp), "--final", str(final), "--extras", str(extras),
           "--top", top, "--total", str(total), "--files", str(files)]
    for p in prefixes:
        cmd += ["--ckpt", p]
    return subprocess.run(cmd, cwd=str(TOOL), capture_output=True, text=True, env={**os.environ, **(env or {})}, timeout=60)


def test_the_child_extracts_exactly_the_checkpoint_files_with_plain_modes(tmp_path):
    p = make_archive(tmp_path / "a.tar", top="topdir")
    r = mi.inspect_archive(p)
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    res = _extract(p, ck / ".import-m-1", ck / "m", tmp_path / "extras", "topdir", r["total_bytes"], r["expect_files"], r["member_prefixes"])
    assert res.returncode == 0, res.stdout + res.stderr
    assert "DONE" in res.stdout and mi.progress_from_tail(res.stdout.splitlines())["percent"] == 100.0
    assert not (ck / ".import-m-1").exists()
    got = sorted(str(f.relative_to(ck / "m")) for f in (ck / "m").rglob("*") if f.is_file())
    assert "checkpoint-6000/config.json" in got and "checkpoint-6000/experiment_cfg/conf.yaml" in got and "checkpoint-6000/model-00002-of-00002.safetensors" in got
    assert len(got) == r["expect_files"] and not any("gr00t_real_infer" in g for g in got)
    for f in (ck / "m").rglob("*"):
        mode = f.stat().st_mode & 0o777
        assert mode == (0o644 if f.is_file() else 0o755), (f, oct(mode))
    assert sum(f.stat().st_size for f in (ck / "m").rglob("*") if f.is_file()) == r["total_bytes"]
    assert sorted(os.listdir(tmp_path / "extras")) == ["gr00t_real_infer.py", "inference_instruction.txt"]       # big.bin (> 1 MB) is not copied
    assert (tmp_path / "extras" / "gr00t_real_infer.py").read_bytes() == SCRIPT


def test_the_child_refuses_an_existing_target_and_leaves_it_alone(tmp_path):
    p = make_archive(tmp_path / "a.tar", top="t")
    r = mi.inspect_archive(p)
    ck = tmp_path / "checkpoints"
    (ck / "m").mkdir(parents=True)
    (ck / "m" / "mine.txt").write_text("keep")
    res = _extract(p, ck / ".import-m-1", ck / "m", tmp_path / "e", "t", r["total_bytes"], r["expect_files"], r["member_prefixes"])
    assert res.returncode == 2 and "already exists" in res.stdout
    assert (ck / "m" / "mine.txt").read_text() == "keep" and sorted(os.listdir(ck)) == ["m"]


def test_the_child_refuses_a_temp_folder_that_is_not_an_import_folder(tmp_path):
    p = make_archive(tmp_path / "a.tar", top="t")
    r = mi.inspect_archive(p)
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    res = _extract(p, ck / "plain_name", ck / "m", tmp_path / "e", "t", r["total_bytes"], r["expect_files"], r["member_prefixes"])
    assert res.returncode == 2 and not (ck / "plain_name").exists()


def test_the_child_checks_the_members_again_and_the_totals(tmp_path):
    p = make_archive(tmp_path / "a.tar", top="t", extra_members=[("t/checkpoint-6000/evil_link", None, tarfile.SYMTYPE, "/etc/passwd")])
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    res = _extract(p, ck / ".import-m-1", ck / "m", tmp_path / "e", "t", 100, 5, ["t/checkpoint-6000/"])
    assert res.returncode == 1 and "symbolic link" in res.stdout and not (ck / "m").exists()
    good = make_archive(tmp_path / "g.tar", top="t")
    r = mi.inspect_archive(good)
    res = _extract(good, ck / ".import-m-2", ck / "m2", tmp_path / "e", "t", r["total_bytes"] + 1, r["expect_files"], r["member_prefixes"])
    assert res.returncode == 1 and "expected" in res.stdout and not (ck / "m2").exists()


def test_progress_and_error_parsing():
    assert mi.progress_from_tail(["x", "PROGRESS 5 10", "PROGRESS 7 10", "junk"]) == {"done_bytes": 7, "total_bytes": 10, "percent": 70.0}
    assert mi.progress_from_tail([]) is None and mi.progress_from_tail(["nothing"]) is None
    assert mi.error_from_tail(["a", "ERROR: bad thing", "DONE"]) == "bad thing"


def test_safe_remove_tmp_only_removes_the_exact_import_folder(tmp_path):
    ck = tmp_path / "checkpoints"
    (ck / ".import-a-1").mkdir(parents=True)
    (ck / ".import-a-1" / "f").write_text("x")
    (ck / "real_model").mkdir()
    (ck / "link").symlink_to(ck / "real_model")
    assert mi.safe_remove_tmp(str(ck / "real_model"), str(ck)) is False and (ck / "real_model").exists()
    assert mi.safe_remove_tmp(str(tmp_path / "other" / ".import-x"), str(ck)) is False
    assert mi.safe_remove_tmp(str(ck / ".import-a-1" / ".."), str(ck)) is False
    assert mi.safe_remove_tmp(str(ck / ".import-a-1"), str(ck)) is True and not (ck / ".import-a-1").exists() and (ck / "real_model").exists()
