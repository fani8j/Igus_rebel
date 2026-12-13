"""Local copies in the model server: a load uses a valid copy (else the drive), the path -> model mapping for a local path, foreign servers
started from a copy, the refusals, restart adoption, the actions.  Fake runner and fake start script as in test_model_server.py; the copy
worker runs for real on a few KB of fake checkpoint in a temporary folder."""
import json
import os
import stat
import time
from pathlib import Path

import pytest

from fixtures import build_world
from test_model_server import START, UNITS, FakeSystem, _groot_info, _wait_argv, wait_state
from vla_hub import local_copy as LC
from vla_hub.actions import Actions, RerunViewer
from vla_hub.catalog import Catalog
from vla_hub.jobs import JobRegistry
from vla_hub.model_server import ModelServer, ModelServerError


@pytest.fixture
def env(tmp_path, monkeypatch, world):
    fake = tmp_path / "fake"
    fake.mkdir()
    monkeypatch.setenv("FAKE_DIR", str(fake))
    scripts = {}
    for k, name in (("turbovla", "tv_start.sh"), ("groot", "groot_start.sh")):
        p = tmp_path / name
        p.write_text(START)
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
        scripts[k] = str(p)
    catalog = Catalog(world.config())
    system = FakeSystem(fake, scripts)
    store = tmp_path / "hubstore"
    loc = tmp_path / "copies" / "ssd"
    cfg = {"min_free_after_gb": 0.0, "locations": [{"key": "ssd", "label": "Test SSD", "path": str(loc), "requires_mount": None}]}
    procs = tmp_path / "proc"
    procs.mkdir()

    def make(**kw):
        copies = kw.pop("copies", None) or LC.LocalCopies(cfg, kill_grace_s=0.5)
        return ModelServer(catalog, store_dir=str(store), runner=system, scripts=scripts, units=UNITS, kill_grace_s=0.5, proc_root=str(procs),
                           copies=copies, **kw)

    class E:
        pass
    e = E()
    e.fake, e.scripts, e.system, e.store, e.make, e.catalog, e.loc, e.cfg, e.procs = fake, scripts, system, store, make, catalog, loc, cfg, procs
    e.ms = make()
    e.step = [m for m in catalog.list_models() if m["id"] == "modelX"][0]["steps"][-1]
    e.src = e.step["path"]
    e.local = str(loc / "modelX" / "checkpoint-100")
    yield e
    e.ms.shutdown(1.0)


def wait_copy(ms, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        j = ms.copies.job_status()
        if j and j["state"] != "running":
            return j
        time.sleep(0.05)
    raise AssertionError("copy did not end")


def make_copy(e, ms=None):
    ms = ms or e.ms
    r = ms.copy_start("modelX", 100, "ssd")
    assert r["ok"]
    j = wait_copy(ms)
    assert j["state"] == "done", j
    return j


def start_ready(e, ms=None, info_path=None):
    ms = ms or e.ms
    ms.load("modelX", step=100)
    argv = _wait_argv(e)
    e.system.info_reply[e.scripts["groot"]] = _groot_info(info_path or argv[-1])
    (e.fake / "ready").write_text("1")
    wait_state(ms, ("ready",))
    return argv


# ------------------------------------------------------------------------------------------------------- load
def test_load_uses_the_local_copy_when_valid(env):
    make_copy(env)
    st0 = env.ms.status("modelX")
    s100 = st0["copies"]["steps"]["100"]
    assert s100["state"] == "valid" and s100["path"] == env.local and s100["label"] == "Test SSD" and s100["created_iso"] and s100["size_bytes"] > 0
    argv = start_ready(env)
    assert argv == ["start", "--checkpoint", env.local]
    st = env.ms.status()
    assert st["checkpoint"] == env.local and st["checkpoint_source"] == env.src and st["step"] == 100 and st["from_copy"] == "Test SSD"
    assert st["identity"]["checkpoint"] == os.path.realpath(env.local)
    rec = json.loads((env.store / "model_server.json").read_text())
    assert rec["checkpoint"] == env.local and rec["checkpoint_source"] == env.src and rec["model"] == "modelX" and rec["step"] == 100


def test_load_uses_the_drive_when_there_is_no_copy_or_it_is_not_valid(env):
    argv = start_ready(env)
    assert argv == ["start", "--checkpoint", env.src]
    st = env.ms.status()
    assert st["from_copy"] is None and "checkpoint_source" not in st
    env.ms.unload()
    (env.fake / "ready").unlink()
    (env.fake / "argv_groot_start.sh").unlink()
    make_copy(env)
    os.utime(Path(env.src) / "config.json", ns=(5, 5))                      # the drive copy changed: the local one is out of date
    fv = env.ms.copies.find_valid("modelX", env.src)
    assert fv["state"] == "invalid" and "drive changed" in fv["reason"]
    argv = start_ready(env)
    assert argv == ["start", "--checkpoint", env.src]
    st = env.ms.status("modelX")
    assert st["copies"]["steps"]["100"]["state"] == "invalid" and "changed" in st["copies"]["steps"]["100"]["reason"]


def test_a_local_path_counts_only_when_it_is_a_valid_copy(env):
    make_copy(env)
    ms = env.ms
    assert ms._model_of_checkpoint(env.src) == ("modelX", 100)
    assert ms._model_of_checkpoint(env.local) == ("modelX", 100)
    assert ms._model_of_checkpoint(env.local + "/") == ("modelX", 100)
    os.utime(Path(env.local) / "config.json", ns=(3, 3))                    # the copy was touched: not model X step 100 any more
    assert ms._model_of_checkpoint(env.local) == (None, None)
    assert ms._model_of_checkpoint(str(env.loc / "modelX")) == (None, None) and ms._model_of_checkpoint(None) == (None, None)


def test_foreign_server_from_a_copy_reports_the_catalog_path(env):
    make_copy(env)
    from vla_hub.robot import script_run as S
    env.system.info_reply[env.scripts["groot"]] = _groot_info(env.local)
    env.system.set_active(UNITS["groot"], 4321)
    env.ms._unit_cache.clear()
    st = env.ms.status()
    assert st["state"] == "foreign"
    f = st["foreign"][0]
    assert f["model"] == "modelX" and f["step"] == 100 and f["identity"]["checkpoint"] == os.path.realpath(env.src)
    assert f["identity"]["checkpoint_local"] == os.path.realpath(env.local) and f["checkpoint_local"] == os.path.realpath(env.local)
    model = [m for m in env.catalog.list_models() if m["id"] == "modelX"][0]
    fe, why = S.ScriptRunner._foreign_match(None, dict(st, foreign=[dict(f, answers=True)]), "modelX", model)
    assert why is None and fe is not None                                   # script_run needs no change


def test_foreign_server_from_an_invalid_copy_is_an_unknown_checkpoint(env):
    make_copy(env)
    os.utime(Path(env.src) / "config.json", ns=(5, 5))
    env.system.info_reply[env.scripts["groot"]] = _groot_info(env.local)
    env.system.set_active(UNITS["groot"], 4321)
    env.ms._unit_cache.clear()
    f = env.ms.status()["foreign"][0]
    assert f["model"] is None and f["identity"]["checkpoint"] == os.path.realpath(env.local) and "checkpoint_local" not in f["identity"]


def test_adoption_after_a_hub_restart_with_a_local_path_server(env):
    make_copy(env)
    start_ready(env)
    env.ms.shutdown(1.0)
    ms2 = env.make()
    st = ms2.status()
    assert st["state"] in ("loading", "ready") and st["model"] == "modelX" and st["step"] == 100 and st["checkpoint"] == env.local
    st = wait_state(ms2, ("ready",))
    assert st["identity"]["checkpoint"] == os.path.realpath(env.local) and st["checkpoint_source"] == env.src and st["from_copy"] == "Test SSD"
    ms2.unload()
    assert ms2.status()["state"] == "idle"
    ms2.shutdown(1.0)


def test_adopted_unit_that_runs_the_drive_path_while_the_record_says_local_is_foreign(env):
    make_copy(env)
    start_ready(env)
    env.ms.shutdown(1.0)
    env.system.info_reply[env.scripts["groot"]] = _groot_info(env.src)
    ms2 = env.make()
    st = ms2.status()
    deadline = time.monotonic() + 5
    while st["state"] == "loading" and time.monotonic() < deadline:
        time.sleep(0.1)
        st = ms2.status()
    assert st["state"] == "foreign" and env.system.stops() == []
    ms2.shutdown(1.0)


# --------------------------------------------------------------------------------------------------- refusals
def slow(monkeypatch):
    monkeypatch.setenv("VLA_HUB_COPY_THROTTLE_BPS", "400")


def test_copy_refused_while_a_load_runs(env):
    env.ms.load("modelX", step=100)
    with pytest.raises(ModelServerError) as ei:
        env.ms.copy_start("modelX", 100, "ssd")
    assert ei.value.status == 409 and "load of this hub is running" in ei.value.message
    assert not env.loc.exists()


def test_copy_refused_while_the_hub_runs_a_script_or_robot_job(env):
    env.ms.outside_blocker = lambda: "a script run of this hub is active: stop it first"
    with pytest.raises(ModelServerError) as ei:
        env.ms.copy_start("modelX", 100, "ssd")
    assert ei.value.status == 409 and "script run" in ei.value.message and env.ms.copies.job_status() is None


def test_copy_refused_while_a_terminal_inference_script_runs(env):
    d = env.procs / "4242"
    d.mkdir()
    (d / "cmdline").write_bytes(b"python3\0/x/gr00t_real_infer.py\0--go\0")
    os.stat(d)
    with pytest.raises(ModelServerError) as ei:
        env.ms.copy_start("modelX", 100, "ssd")
    assert ei.value.status == 409 and "terminal inference script" in ei.value.message and "4242" in ei.value.message


def test_only_one_copy_at_a_time_and_load_of_that_step_waits(env, monkeypatch):
    slow(monkeypatch)
    env.ms.copy_start("modelX", 100, "ssd")
    try:
        with pytest.raises(ModelServerError) as ei:
            env.ms.copy_start("modelX", 100, "ssd")
        assert ei.value.status == 409
        st = env.ms.status("modelX")
        assert st["state"] == "idle" and st["copies"]["steps"]["100"]["state"] == "copying" and st["copies"]["job"]["state"] == "running"
        assert env.ms.busy() is False and env.ms.outside_blocker() is None        # a running copy blocks no script run
        with pytest.raises(ModelServerError) as ei:
            env.ms.load("modelX", step=100)
        assert ei.value.status == 409 and "wait for the copy to finish" in ei.value.message and "cancel it" in ei.value.message
        with pytest.raises(ModelServerError) as ei:
            env.ms.copy_remove("modelX", 100, "ssd")
        assert ei.value.status == 409 and "being made right now" in ei.value.message
    finally:
        env.ms.copy_cancel()
        j = wait_copy(env.ms)
    assert j["state"] == "cancelled" and env.ms.copies.find_valid("modelX", env.src)["state"] == "none"
    with pytest.raises(ModelServerError) as ei:
        env.ms.copy_cancel()
    assert ei.value.status == 409
    env.ms.load("modelX", step=100)                                          # after the cancel the load goes on, from the drive


def test_remove_refused_while_a_server_runs_from_the_copy(env):
    make_copy(env)
    start_ready(env)
    with pytest.raises(ModelServerError) as ei:
        env.ms.copy_remove("modelX", 100, "ssd")
    assert ei.value.status == 409 and "unload it first" in ei.value.message and Path(env.local).is_dir()
    env.ms.unload()
    r = env.ms.copy_remove("modelX", 100, "ssd")
    assert r["ok"] and not Path(env.local).exists() and Path(env.src).is_dir()
    assert r["server"]["copies"]["steps"]["100"]["state"] == "none"


def test_remove_refused_while_a_foreign_server_runs_from_it(env):
    make_copy(env)
    env.system.info_reply[env.scripts["groot"]] = _groot_info(env.local)
    env.system.set_active(UNITS["groot"], 4321)
    env.ms._unit_cache.clear()
    with pytest.raises(ModelServerError) as ei:
        env.ms.copy_remove("modelX", 100, "ssd")
    assert ei.value.status == 409 and "started outside the hub" in ei.value.message and Path(env.local).is_dir()
    env.system.info_reply[env.scripts["groot"]] = ""                          # what it runs can not be read: still refused
    env.ms._foreign_cache.clear()
    with pytest.raises(ModelServerError) as ei:
        env.ms.copy_remove("modelX", 100, "ssd")
    assert "could not be read" in ei.value.message
    env.system.active_file(UNITS["groot"]).unlink()
    env.ms._unit_cache.clear()
    assert env.ms.copy_remove("modelX", 100, "ssd")["ok"]


def test_remove_allowed_when_a_server_runs_something_else(env):
    make_copy(env)
    env.system.info_reply[env.scripts["groot"]] = _groot_info(env.src)        # a foreign server on the drive path
    env.system.set_active(UNITS["groot"], 4321)
    env.ms._unit_cache.clear()
    assert env.ms.copy_remove("modelX", 100, "ssd")["ok"]


def test_input_validation(env):
    for args in (("nope", 100, "ssd"), ("modelX", 999, "ssd"), ("modelX", "100", "ssd"), ("modelX", True, "ssd"), ("modelX", 100, "zz"), ("modelX", 100, None)):
        with pytest.raises(ModelServerError) as ei:
            env.ms.copy_start(*args)
        assert ei.value.status in (400, 404), args
    with pytest.raises(ModelServerError) as ei:
        env.ms.copy_start("runA-10k", 1, "ssd")                              # TurboVLA: not a GR00T step
    assert ei.value.status in (400, 409)
    off = env.make(copies=LC.LocalCopies(None))
    with pytest.raises(ModelServerError) as ei:
        off.copy_start("modelX", 100, "ssd")
    assert ei.value.status == 409 and "not set up" in ei.value.message
    assert off.status("modelX")["copies"] == {"enabled": False} and "copies" not in off.status()
    off.shutdown(1.0)


def test_status_for_the_page(env):
    st = env.ms.status("modelX")
    c = st["copies"]
    assert c["enabled"] and c["min_free_after_bytes"] == 0 and c["job"] is None
    assert c["locations"][0]["key"] == "ssd" and c["locations"][0]["available"] and c["locations"][0]["free_bytes"] > 0
    assert c["steps"]["100"]["state"] == "none" and c["steps"]["100"]["size_bytes"] > 0 and c["steps"]["100"]["source"] == env.src
    assert env.ms.status("runA-10k")["copies"] == {"enabled": False} and "copies" not in env.ms.status()


# ------------------------------------------------------------------------------------------------------ actions
def test_actions_dispatch(env, tmp_path, world):
    act = Actions(env.catalog, JobRegistry(), RerunViewer(), models=env.ms)
    code, body = act.dispatch({"action": "copy_model_local", "model_id": "modelX", "step": 100, "location": "ssd"})
    assert code == 200 and body["ok"], body
    wait_copy(env.ms)
    code, body = act.dispatch({"action": "copy_model_local", "model_id": "modelX", "step": 100, "location": "ssd"})
    assert code == 409 and "remove it first" in body["message"]
    code, body = act.dispatch({"action": "cancel_model_copy"})
    assert code == 409 and "no copy" in body["message"]
    code, body = act.dispatch({"action": "remove_model_copy", "model_id": "modelX", "step": 100, "location": "ssd", "path": "/etc"})
    assert code == 400 and "unexpected field" in body["message"]
    code, body = act.dispatch({"action": "remove_model_copy", "model_id": "modelX", "step": 100, "location": "../ssd"})
    assert code == 400 or code == 409
    code, body = act.dispatch({"action": "remove_model_copy", "model_id": "modelX", "step": 100, "location": "ssd"})
    assert code == 200 and body["ok"] and not Path(env.local).exists()
    code, body = act.dispatch({"action": "remove_model_copy", "model_id": "modelX", "step": 100, "location": "ssd"})
    assert code == 409
    code, body = act.dispatch({"action": "copy_model_local", "model_id": "modelX"})
    assert code == 400


def test_shutdown_cancels_a_running_copy_and_removes_the_partial(env, monkeypatch):
    slow(monkeypatch)
    env.ms.copy_start("modelX", 100, "ssd")
    time.sleep(0.5)
    env.ms.shutdown(2.0)
    assert not (env.loc / "modelX" / "checkpoint-100.partial").exists() and not Path(env.local).exists()
