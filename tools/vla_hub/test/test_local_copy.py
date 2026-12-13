"""local_copy.py with temporary folders only (a few KB of fake checkpoint): copy + manifest + verify, space refusal, symlink refusal,
cancel, find_valid for every invalid case, remove confinement, the worker as a child process."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from vla_hub import local_copy as LC


def make_step(root: Path, name="checkpoint-100", files=None):
    d = root / name
    for rel, data in (files or {"model-00001-of-00002.safetensors": b"A" * 50000, "model-00002-of-00002.safetensors": b"B" * 30000,
                                 "config.json": b"{}", "experiment_cfg/conf.yaml": b"x: 1\n"}).items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return str(d)


@pytest.fixture
def env(tmp_path):
    drive = tmp_path / "drive" / "m1"
    drive.mkdir(parents=True)
    src = make_step(drive)
    loc = tmp_path / "loc"
    cfg = {"min_free_after_gb": 0.0, "locations": [{"key": "a", "label": "Place A", "path": str(loc), "requires_mount": None}]}
    lc = LC.LocalCopies(cfg, python=sys.executable, kill_grace_s=0.5)
    yield type("E", (), {"src": src, "loc": loc, "lc": lc, "tmp": tmp_path, "cfg": cfg})
    lc.shutdown(1.0)


def do_copy(e, **kw):
    return LC.copy_step(e.src, str(e.loc), "m1", kw.pop("min_free", 0), **kw)


def test_copy_manifest_and_find_valid(env):
    prog = []
    man = do_copy(env, progress=lambda *a: prog.append(a))
    final = env.loc / "m1" / "checkpoint-100"
    assert final.is_dir() and not (env.loc / "m1" / "checkpoint-100.partial").exists()
    assert (final / "experiment_cfg" / "conf.yaml").read_bytes() == b"x: 1\n"
    mf = json.loads((env.loc / "m1" / "checkpoint-100.vla_hub_copy.json").read_text())
    assert mf["schema"] == LC.SCHEMA and mf["model_id"] == "m1" and mf["step"] == "checkpoint-100" and mf["source"] == env.src and mf["created_iso"]
    assert sorted(x["rel"] for x in mf["files"]) == sorted(["config.json", "experiment_cfg/conf.yaml", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"])
    for x in mf["files"]:
        assert set(x) >= {"rel", "size", "source_mtime_ns", "local_mtime_ns", "sha256"} and len(x["sha256"]) == 64
    assert man["total_bytes"] == 80000 + 2 + 5
    assert prog and prog[0][0] == "copy" and any(p[0] == "verify" for p in prog) and prog[-1][1] == prog[-1][2] == man["total_bytes"]
    fv = env.lc.find_valid("m1", env.src)
    assert fv["state"] == "valid" and fv["path"] == str(final) and fv["location"] == "a" and fv["reason"] is None
    assert env.lc.find_valid("other", env.src)["state"] == "none"


def test_find_valid_none_when_disabled(tmp_path):
    lc = LC.LocalCopies(None)
    assert not lc.enabled and lc.find_valid("m1", str(tmp_path))["state"] == "none"


@pytest.mark.parametrize("case", ["missing_file", "local_size", "local_mtime", "extra_file", "source_mtime", "source_size", "source_extra", "wrong_source",
                                  "no_manifest", "bad_manifest", "wrong_model", "no_folder"])
def test_find_valid_invalid_cases(env, case):
    do_copy(env)
    final = env.loc / "m1" / "checkpoint-100"
    man = env.loc / "m1" / "checkpoint-100.vla_hub_copy.json"
    src = env.src
    if case == "missing_file":
        (final / "config.json").unlink()
    elif case == "local_size":
        (final / "config.json").write_bytes(b"{} ")
    elif case == "local_mtime":
        os.utime(final / "config.json", ns=(1, 1))
    elif case == "extra_file":
        (final / "junk.txt").write_text("x")
    elif case == "source_mtime":
        os.utime(Path(src) / "config.json", ns=(5, 5))
    elif case == "source_size":
        (Path(src) / "config.json").write_bytes(b"{}  ")
    elif case == "source_extra":
        (Path(src) / "new.txt").write_text("x")
    elif case == "wrong_source":
        d = json.loads(man.read_text())
        d["source"] = "/elsewhere/checkpoint-100"
        man.write_text(json.dumps(d))
    elif case == "no_manifest":
        man.unlink()
    elif case == "bad_manifest":
        man.write_text("not json")
    elif case == "wrong_model":
        d = json.loads(man.read_text())
        d["model_id"] = "zzz"
        man.write_text(json.dumps(d))
    elif case == "no_folder":
        import shutil
        shutil.rmtree(final)
    fv = env.lc.find_valid("m1", src)
    assert fv["state"] == "invalid" and fv["path"] is None and fv["reason"], fv
    if case.startswith("source_"):
        assert "drive changed" in fv["reason"] or "on the drive" in fv["reason"]
    if case == "missing_file":
        assert "config.json" in fv["reason"]


def test_source_drive_gone_is_invalid_with_a_reason(env):
    do_copy(env)
    import shutil
    shutil.rmtree(env.src)
    fv = env.lc.find_valid("m1", env.src)
    assert fv["state"] == "invalid" and "drive" in fv["reason"]


def test_space_refusal_names_the_numbers(env):
    big = 10 ** 15
    with pytest.raises(LC.CopyError) as ei:
        do_copy(env, min_free=big)
    m = ei.value.message
    assert "needs " in m and "must leave 1000000 GB free" in m and " free" in m
    assert not (env.loc / "m1").exists()
    assert LC.space_refusal(4_600_000_000, 12_600_000_000, 10_000_000_000) == "needs 12.6 GB and must leave 10 GB free; 4.6 GB free"
    assert LC.space_refusal(30, 10, 20) is None and LC.space_refusal(29, 10, 20)


def test_start_refuses_without_room_before_any_job(env):
    env.lc.min_free = 10 ** 15
    with pytest.raises(LC.CopyError) as ei:
        env.lc.start("m1", 100, env.src, "a")
    assert "must leave" in ei.value.message and env.lc.job_status() is None


def test_symlink_and_special_refused(env, tmp_path):
    os.symlink("/etc/hostname", os.path.join(env.src, "link.txt"))
    with pytest.raises(LC.CopyError) as ei:
        do_copy(env)
    assert "symbolic link" in ei.value.message and not (env.loc / "m1").exists()
    os.remove(os.path.join(env.src, "link.txt"))
    os.symlink(str(tmp_path), os.path.join(env.src, "linkdir"))
    with pytest.raises(LC.CopyError):
        do_copy(env)
    os.remove(os.path.join(env.src, "linkdir"))
    os.mkfifo(os.path.join(env.src, "pipe"))
    with pytest.raises(LC.CopyError) as ei:
        do_copy(env)
    assert "not a plain file" in ei.value.message


def test_cancel_removes_partial(env):
    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 3
    with pytest.raises(LC.Cancelled):
        do_copy(env, should_cancel=cancel, throttle_bps=10 ** 9)
    assert not (env.loc / "m1").exists()        # the model folder made by this copy is gone as well
    env.loc.joinpath("m1").mkdir(parents=True)
    with pytest.raises(LC.Cancelled):
        do_copy(env, should_cancel=lambda: True)
    assert not (env.loc / "m1").exists()                                     # an empty model folder goes too
    (env.loc / "m1" / "checkpoint-5").mkdir(parents=True)                    # one that holds another step stays
    with pytest.raises(LC.Cancelled):
        do_copy(env, should_cancel=lambda: True)
    assert os.listdir(env.loc / "m1") == ["checkpoint-5"]


def test_checksum_mismatch_in_verify_keeps_nothing(env, monkeypatch):
    real = LC._sha_of_file
    monkeypatch.setattr(LC, "_sha_of_file", lambda p, *a, **k: "0" * 64 if p.endswith("config.json") else real(p, *a, **k))
    with pytest.raises(LC.CopyError) as ei:
        do_copy(env)
    assert "does not match" in ei.value.message and not (env.loc / "m1").exists()


def test_source_changes_while_copying(env, monkeypatch):
    seen = {"n": 0}

    def tick(*a):
        seen["n"] += 1
        if seen["n"] == 2:
            os.utime(Path(env.src) / "config.json", ns=(9, 9))
    # change the first-sorted file's mtime right after it was read: the post-copy stat catches it
    first = sorted(os.listdir(env.src))[0]
    orig = LC.os.fsync

    def fsync(fd):
        orig(fd)
        for f in Path(env.src).iterdir():
            if f.is_file():
                os.utime(f, ns=(7, 7))
    monkeypatch.setattr(LC.os, "fsync", fsync)
    with pytest.raises(LC.CopyError) as ei:
        do_copy(env)
    assert "changed on the drive" in ei.value.message and not (env.loc / "m1").exists()


def test_existing_copy_refused_and_stale_partial_replaced(env):
    (env.loc / "m1" / "checkpoint-100.partial").mkdir(parents=True)
    (env.loc / "m1" / "checkpoint-100.partial" / "junk").write_text("old")
    do_copy(env)
    assert env.lc.find_valid("m1", env.src)["state"] == "valid" and not (env.loc / "m1" / "checkpoint-100.partial").exists()
    with pytest.raises(LC.CopyError) as ei:
        do_copy(env)
    assert "remove it first" in ei.value.message
    with pytest.raises(LC.CopyError) as ei:
        env.lc.start("m1", 100, env.src, "a")
    assert "remove it first" in ei.value.message


def test_unsafe_model_id(env):
    for bad in ("../x", "a/b", "", ".hidden", "x.partial"):
        with pytest.raises(LC.CopyError):
            LC.copy_step(env.src, str(env.loc), bad, 0)


def test_requires_mount_and_location_state(env, tmp_path):
    loc = {"key": "b", "label": "B", "path": str(tmp_path / "nomount" / "m"), "requires_mount": str(tmp_path / "nomount")}
    lc = LC.LocalCopies({"min_free_after_gb": 0, "locations": [loc]})
    st = lc.location_state(loc)
    assert st["available"] is False and st["reason"] == "not mounted" and st["free_bytes"] is None
    with pytest.raises(LC.CopyError) as ei:
        lc.start("m1", 100, env.src, "b")
    assert "not mounted" in ei.value.message
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        if os.access(ro, os.W_OK):
            pytest.skip("running as a user that can write to a 0500 folder")
        st = lc.location_state({"key": "c", "label": "C", "path": str(ro / "x"), "requires_mount": None})
        assert st["available"] is False and "cannot be written" in st["reason"]
    finally:
        ro.chmod(0o700)
    ok = lc.location_state({"key": "d", "label": "D", "path": str(tmp_path / "new" / "deep"), "requires_mount": None})
    assert ok["available"] and ok["free_bytes"] > 0


# ------------------------------------------------------------------------------------------------------ removal
def test_remove_deletes_only_the_copy(env):
    do_copy(env)
    other = env.loc / "m1" / "checkpoint-200"
    other.mkdir()
    (other / "keep").write_text("k")
    res = env.lc.remove("m1", "checkpoint-100", "a")
    assert len(res["removed"]) == 2 and not (env.loc / "m1" / "checkpoint-100").exists()
    assert not (env.loc / "m1" / "checkpoint-100.vla_hub_copy.json").exists()
    assert (other / "keep").exists() and (env.loc / "m1").is_dir()          # the model folder stays while it holds something
    assert os.path.isdir(env.src)                                           # the drive copy is untouched
    other.joinpath("keep").unlink()
    other.rmdir()
    do_copy(env)
    env.lc.remove("m1", "checkpoint-100", "a")
    assert not (env.loc / "m1").exists()                                    # the empty model folder goes
    with pytest.raises(LC.CopyError):
        env.lc.remove("m1", "checkpoint-100", "a")


def test_remove_refuses_symlinks_and_outside(env, tmp_path):
    outside = tmp_path / "outside"
    (outside / "checkpoint-100").mkdir(parents=True)
    (outside / "checkpoint-100" / "precious").write_text("p")
    env.loc.mkdir()
    os.symlink(str(outside), str(env.loc / "m1"))                          # the model folder is a link out of the location
    with pytest.raises(LC.CopyError) as ei:
        env.lc.remove("m1", "checkpoint-100", "a")
    assert "symbolic link" in ei.value.message and (outside / "checkpoint-100" / "precious").exists()
    os.remove(env.loc / "m1")
    (env.loc / "m1").mkdir()
    os.symlink(str(outside / "checkpoint-100"), str(env.loc / "m1" / "checkpoint-100"))
    with pytest.raises(LC.CopyError):
        env.lc.remove("m1", "checkpoint-100", "a")
    assert (outside / "checkpoint-100" / "precious").exists()
    os.remove(env.loc / "m1" / "checkpoint-100")
    for bad in ("../outside", "a/../../b", ".."):
        with pytest.raises(LC.CopyError):
            env.lc.remove("m1", bad, "a")
    with pytest.raises(LC.CopyError):
        env.lc.remove("../outside", "checkpoint-100", "a")
    with pytest.raises(LC.CopyError):
        env.lc.remove("m1", "checkpoint-100", "nope")
    assert (outside / "checkpoint-100" / "precious").exists()


def test_remove_refuses_folder_without_this_models_manifest(env):
    do_copy(env)
    man = env.loc / "m1" / "checkpoint-100.vla_hub_copy.json"
    d = json.loads(man.read_text())
    d["model_id"] = "someone_else"
    man.write_text(json.dumps(d))
    with pytest.raises(LC.CopyError) as ei:
        env.lc.remove("m1", "checkpoint-100", "a")
    assert "no record" in ei.value.message and (env.loc / "m1" / "checkpoint-100").is_dir()
    man.unlink()
    with pytest.raises(LC.CopyError):
        env.lc.remove("m1", "checkpoint-100", "a")
    assert (env.loc / "m1" / "checkpoint-100").is_dir()


def test_remove_half_made_partial_and_orphan_manifest(env):
    (env.loc / "m1" / "checkpoint-100.partial").mkdir(parents=True)
    (env.loc / "m1" / "checkpoint-100.partial" / "x").write_text("x")
    env.lc.remove("m1", "checkpoint-100", "a")
    assert not (env.loc / "m1").exists()


def test_of_local_path_and_labels(env):
    do_copy(env)
    final = str(env.loc / "m1" / "checkpoint-100")
    assert env.lc.of_local_path(final) == ("m1", "checkpoint-100", env.src)
    assert env.lc.of_local_path(env.src) is None and env.lc.of_local_path(str(env.loc / "m1")) is None
    assert env.lc.location_label(final) == "Place A" and env.lc.location_label(env.src) is None
    assert env.lc.under_copy(final + "/experiment_cfg", "m1", env.src) and not env.lc.under_copy(env.src, "m1", env.src)


# ------------------------------------------------------------------------------------------------- job + worker
def wait_job(lc, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        j = lc.job_status()
        if j and j["state"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("copy job did not end")


def test_job_runs_worker_process_end_to_end(env):
    j = env.lc.start("m1", 100, env.src, "a")
    assert j["state"] == "running" and j["params"]["total_bytes"] == 80007
    with pytest.raises(LC.CopyError) as ei:
        env.lc.start("m1", 100, env.src, "a")
    assert "another copy" in ei.value.message or "remove it first" in ei.value.message
    j = wait_job(env.lc)
    assert j["state"] == "done", j
    assert j["progress"]["done_bytes"] == j["progress"]["total_bytes"] == 80007 and j["progress"]["phase"] == "verify"
    assert env.lc.find_valid("m1", env.src)["state"] == "valid"


def test_job_cancel_removes_partial(env, monkeypatch):
    monkeypatch.setenv("VLA_HUB_COPY_THROTTLE_BPS", "20000")                 # 80 KB at 20 KB/s: about 4 s
    env.lc.start("m1", 100, env.src, "a")
    end = time.monotonic() + 10
    while time.monotonic() < end and not (env.loc / "m1" / "checkpoint-100.partial").exists():
        time.sleep(0.05)
    assert (env.loc / "m1" / "checkpoint-100.partial").exists()
    assert env.lc.cancel() is True
    j = wait_job(env.lc)
    assert j["state"] == "cancelled"
    assert not (env.loc / "m1").exists() or os.listdir(env.loc / "m1") == []
    assert env.lc.find_valid("m1", env.src)["state"] == "none" and env.lc.cancel() is False


def test_job_failure_shows_the_worker_error(env):
    os.symlink("/etc/hostname", os.path.join(env.src, "l"))
    with pytest.raises(LC.CopyError) as ei:            # refused before any job: scan in start()
        env.lc.start("m1", 100, env.src, "a")
    assert "symbolic link" in ei.value.message and env.lc.job_status() is None


def test_worker_second_copy_blocked_by_lock(env):
    import fcntl
    env.loc.mkdir()
    f = open(env.loc / LC.LOCK_NAME, "a+")
    fcntl.flock(f, fcntl.LOCK_EX)
    try:
        with pytest.raises(LC.CopyError) as ei:
            do_copy(env)
        assert "another copy" in ei.value.message
    finally:
        f.close()


def test_progress_parsing():
    assert LC.progress_from_tail(["x", "PROGRESS copy 5 10 100", "junk"]) == {"phase": "copy", "done_bytes": 5, "total_bytes": 10, "bytes_per_s": 100, "percent": 50.0}
    assert LC.progress_from_tail(["nothing"]) is None and LC.error_from_tail(["a", "ERROR: boom"]) == "boom"
