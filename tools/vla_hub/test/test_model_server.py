"""model_server.py with a FAKE runner (systemctl / nvidia-smi / the script helpers) and a fake start script: nothing here touches the real
units ``turbovla-server`` / ``groot-server``.  The fake start script writes a "unit is active" file (its own pid as MainPID) and waits for
a ``ready`` file, so the job registry runs it for real while the fake runner answers ``systemctl show`` from those files."""
import json
import os
import stat
import sys
import tempfile
import time
from pathlib import Path

import pytest

pytest.importorskip("tornado")
from tornado.testing import AsyncHTTPTestCase  # noqa: E402

from fixtures import build_world  # noqa: E402
from vla_hub.actions import Actions  # noqa: E402
from vla_hub.auth import Auth  # noqa: E402
from vla_hub.catalog import Catalog  # noqa: E402
from vla_hub.jobs import JobRegistry  # noqa: E402
from vla_hub.model_server import ModelServer, ModelServerError  # noqa: E402
from vla_hub.server import Context, make_app  # noqa: E402

UNITS = {"turbovla": "fake-tv-unit", "groot": "fake-groot-unit"}
START = """#!/bin/bash
echo "$@" > "$FAKE_DIR/argv_$(basename "$0")"
unit="${TURBOVLA_UNIT:-$GROOT_UNIT}"
echo "$$" > "$FAKE_DIR/$unit.active"
echo "started $unit"
if [ -f "$FAKE_DIR/fail" ]; then echo "server died during startup"; exit 1; fi
while [ ! -f "$FAKE_DIR/ready" ]; do sleep 0.05; done
echo "ready"
"""


class FakeSystem:
    """Fake runner: ``systemctl --user show|stop``, ``nvidia-smi``, and the start scripts' ``logs`` / ``info`` / ``ping``."""

    def __init__(self, fake_dir: Path, scripts: dict):
        self.dir, self.scripts = fake_dir, scripts
        self.calls = []
        self.free_mib = 10000
        self.nvidia = True
        self.ping_rc = 0
        self.systemctl_rc = 0
        self.after_stop = None          # called once the unit is gone but `systemctl stop` has not returned yet (a status poll lands here)
        self.info_reply = {}            # script path -> text answered to `<script> info` (default: the TurboVLA identity json)
        self.logs_reply = "log line 1\nlog line 2\nlog last\n"

    def active_file(self, unit):
        return self.dir / f"{unit}.active"

    def set_active(self, unit, pid):
        self.active_file(unit).write_text(str(pid))

    def stops(self):
        return [c for c in self.calls if c[:3] == ["systemctl", "--user", "stop"]]

    def __call__(self, cmd, timeout=10.0, env=None):
        self.calls.append(list(cmd))
        if cmd[0] == "systemctl":
            if self.systemctl_rc:
                return self.systemctl_rc, "Failed to connect to bus"
            unit = cmd[-1]
            f = self.active_file(unit)
            if cmd[2] == "stop":
                if f.exists():
                    f.unlink()
                    if self.after_stop:
                        self.after_stop()
                    return 0, ""
                return 5, "not loaded"
            if f.exists():
                return 0, f"MainPID={f.read_text().strip()}\nActiveState=active\n"
            return 0, "MainPID=0\nActiveState=inactive\n"
        if cmd[0] == "nvidia-smi":
            if not self.nvidia:
                return 127, "cannot start nvidia-smi"
            if "--query-gpu=memory.free" in cmd:
                return 0, f"{self.free_mib}\n"
            pids = [(f.read_text().strip()) for f in self.dir.glob("*.active")]
            return 0, "".join(f"{p}, 2100\n" for p in pids)
        if cmd[0] in self.scripts.values():
            sub = cmd[1]
            if sub == "logs":
                return 0, self.logs_reply
            if sub == "info":
                if cmd[0] in self.info_reply:
                    return 0, self.info_reply[cmd[0]]
                return 0, json.dumps({"arm": "right", "arm_channels": [7, 13], "language": "open it", "checkpoint_sha256": "ab" * 32})
            if sub == "ping":
                return self.ping_rc, "ping"
        return 127, f"unexpected command {cmd}"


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
    from vla_hub.catalog import Catalog
    catalog = Catalog(world.config())
    system = FakeSystem(fake, scripts)
    store = tmp_path / "hubstore"

    def make(**kw):
        return ModelServer(catalog, store_dir=str(store), runner=system, scripts=scripts, units=UNITS, kill_grace_s=0.5, **kw)

    class E:
        pass
    e = E()
    e.fake, e.scripts, e.system, e.store, e.make, e.catalog = fake, scripts, system, store, make, catalog
    e.ms = make()
    yield e
    e.ms.shutdown(1.0)


def wait_state(ms, states, timeout=10.0):
    end = time.monotonic() + timeout
    st = None
    while time.monotonic() < end:
        st = ms.status()
        if st["state"] in states:
            return st
        time.sleep(0.05)
    raise AssertionError(f"state stayed {st['state']!r}, wanted {states}")


def test_start_loading_ready(env):
    r = env.ms.load("runA-10k", "pA")
    assert r["ok"] and r["server"]["state"] in ("loading",)
    st = wait_state(env.ms, ("loading",))
    assert st["backend"] == "turbovla" and st["model"] == "runA-10k" and st["profile"] == "pA" and st["elapsed_s"] is not None
    assert st["log_tail"][-1] == "log last" and st["can_unload"] is True and st["port"] == 5556
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and wait_state(env.ms, ("loading", "ready"))["pid"] is None:
        time.sleep(0.05)
    (env.fake / "ready").write_text("1")
    st = wait_state(env.ms, ("ready",))
    assert st["pid"] and st["gpu_mib"] == 2100
    assert st["identity"]["checkpoint_sha256"] == "ab" * 32 and st["identity"]["arm_channels"] == [7, 13]
    argv = (env.fake / "argv_tv_start.sh").read_text().split()
    assert argv == ["start", "--profile", "pA"]
    rec = json.loads((env.store / "model_server.json").read_text())
    assert rec["unit"] == "fake-tv-unit" and rec["pid"] == st["pid"] and rec["model"] == "runA-10k" and rec["profile"] == "pA"
    assert env.system.stops() == []


def test_failed_start_has_reason_and_log_tail(env):
    (env.fake / "fail").write_text("1")
    env.ms.load("runA-10k", "pA")
    st = wait_state(env.ms, ("failed",))
    assert st["reason"] == "server died during startup" and st["log_tail"][-1] == "log last" and st["can_unload"] is True
    assert env.system.stops() == [["systemctl", "--user", "stop", "fake-tv-unit"]]
    assert not (env.store / "model_server.json").exists()
    r = env.ms.unload()                                  # dismisses the failure message, stops nothing
    assert r["server"]["state"] == "idle" and len(env.system.stops()) == 1
    (env.fake / "fail").unlink()
    env.ms.load("runA-10k", "pA")                        # a new load clears an old failure too
    assert env.ms.status()["state"] == "loading"


def test_gpu_refusal_and_missing_nvidia_smi(env):
    env.system.free_mib = 1000
    with pytest.raises(ModelServerError) as ei:
        env.ms.load("runA-10k", "pA")
    assert ei.value.status == 409 and "1000 MiB free" in ei.value.message and "GPU" in ei.value.message
    assert not env.ms.jobs.running("model_load") and env.ms.status()["state"] == "idle"
    env.system.free_mib, env.system.nvidia = 5000, True
    with pytest.raises(ModelServerError) as ei:          # GR00T needs more than the TurboVLA server
        env.ms.load("modelX")
    assert "5000 MiB free" in ei.value.message
    env.system.nvidia = False
    r = env.ms.load("runA-10k", "pA")
    assert r["ok"] and "GPU memory was not checked" in r["warnings"][0]


def test_second_load_refused_and_foreign_blocks_load(env):
    env.ms.load("runA-10k", "pA")
    with pytest.raises(ModelServerError) as ei:
        env.ms.load("modelX")
    assert ei.value.status == 409 and "already" in ei.value.message
    env.ms.unload()
    env.system.set_active(UNITS["groot"], 4242)           # a server somebody else started
    with pytest.raises(ModelServerError) as ei:
        env.ms.load("runA-10k", "pA")
    assert ei.value.status == 409 and "systemctl --user stop fake-groot-unit" in ei.value.message


def test_unreadable_systemctl_refuses(env):
    env.system.systemctl_rc = 1
    with pytest.raises(ModelServerError) as ei:
        env.ms.load("runA-10k", "pA")
    assert ei.value.status == 409 and "systemctl" in ei.value.message


def test_adoption_after_restart(env):
    env.ms.load("runA-10k", "pA")
    (env.fake / "ready").write_text("1")
    st = wait_state(env.ms, ("ready",))
    env.ms.shutdown(1.0)                                  # hub exit: the unit keeps running
    assert env.system.active_file("fake-tv-unit").exists() and env.system.stops() == []
    ms2 = env.make()
    st2 = ms2.status()
    assert st2["state"] == "ready" and st2["model"] == "runA-10k" and st2["profile"] == "pA" and st2["pid"] == st["pid"]
    assert st2["identity"]["checkpoint_sha256"] == "ab" * 32 and st2["can_unload"] is True and st2["foreign"] == []
    r = ms2.unload()                                      # owned: stopped through systemctl with the exact unit name
    assert r["server"]["state"] == "idle" and env.system.stops() == [["systemctl", "--user", "stop", "fake-tv-unit"]]
    assert not (env.store / "model_server.json").exists()
    ms2.shutdown(1.0)


def test_adopted_but_still_loading_until_it_answers(env):
    env.system.set_active("fake-tv-unit", 777)
    env.store.mkdir()
    (env.store / "model_server.json").write_text(json.dumps({"backend": "turbovla", "unit": "fake-tv-unit", "pid": 777,
                                                              "model": "runA-10k", "profile": "pA", "started_epoch": time.time() - 30}))
    env.system.ping_rc = 1
    ms = env.make()
    assert ms.status()["state"] == "loading" and ms.status()["elapsed_s"] >= 29
    env.system.ping_rc = 0
    ms._own["ping_t"] = 0.0
    assert ms.status()["state"] == "ready"


def test_foreign_server_is_shown_and_never_stopped(env):
    env.system.set_active(UNITS["turbovla"], 5555)        # no record: started from a terminal
    st = env.ms.status()
    assert st["state"] == "foreign" and st["can_unload"] is False
    f = st["foreign"][0]
    assert f["unit"] == "fake-tv-unit" and f["pid"] == 5555 and f["stop_command"] == "systemctl --user stop fake-tv-unit"
    with pytest.raises(ModelServerError) as ei:
        env.ms.unload()
    assert ei.value.status == 409 and "terminal" in ei.value.message and f["stop_command"] in ei.value.message
    # a stale record with another MainPID does not make it ours
    env.store.mkdir()
    (env.store / "model_server.json").write_text(json.dumps({"backend": "turbovla", "unit": "fake-tv-unit", "pid": 1, "model": "m"}))
    ms2 = env.make()
    assert ms2.status()["state"] == "foreign"
    with pytest.raises(ModelServerError):
        ms2.unload()
    assert env.system.stops() == []
    ms2.shutdown(1.0)


def test_unload_without_server(env):
    with pytest.raises(ModelServerError) as ei:
        env.ms.unload()
    assert ei.value.status == 409 and "no model server" in ei.value.message


def test_validation_of_model_and_profile(env):
    bad = [("runA-10k", "../x"), ("runA-10k", "/etc/passwd"), ("runA-10k", "a/b"), ("runA-10k", "pA; rm -rf /"), ("runA-10k", ""),
           ("runA-10k", "nope"), ("runA-10k", "rollout_config_tvA.yaml"), ("runA-10k", None), ("runA-10k", 5), ("runB-10k", "pA")]
    for model, prof in bad:
        with pytest.raises(ModelServerError) as ei:
            env.ms.load(model, prof)
        assert ei.value.status == 400, (model, prof)
    for model in ("nope", "", None, 5, "/media/x", "../modelX"):
        with pytest.raises(ModelServerError) as ei:
            env.ms.load(model, "pA")
        assert ei.value.status in (400, 404), model
    with pytest.raises(ModelServerError) as ei:
        env.ms.load("runA-10k", "pA", stub="yes")
    assert ei.value.status == 400
    # a rollout config name is not a TurboVLA server profile
    with pytest.raises(ModelServerError):
        env.ms.load("runA-10k", "rollout_config_tvA")
    assert env.system.calls == [] or all(c[0] != "systemctl" or c[2] != "stop" for c in env.system.calls)
    assert not env.ms.jobs.running("model_load")


def test_groot_load_uses_the_catalog_checkpoint(env):
    r = env.ms.load("modelX")
    assert r["ok"]
    deadline = time.monotonic() + 5
    while not (env.fake / "argv_groot_start.sh").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    argv = (env.fake / "argv_groot_start.sh").read_text().split()
    steps = [m for m in env.catalog.list_models() if m["id"] == "modelX"][0]["steps"]
    assert argv == ["start", "--checkpoint", steps[-1]["path"]]
    (env.fake / "ready").write_text("1")
    st = wait_state(env.ms, ("ready",))
    assert st["backend"] == "groot" and st["unit"] == "fake-groot-unit" and st["port"] == 5555 and st["identity"] == {}      # the fake `info` names no model path
    assert st["checkpoint"] == steps[-1]["path"] and st["step"] == steps[-1]["step"] and st["timeout_s"] == 1500.0


def test_cancel_while_loading_stops_the_unit(env):
    env.ms.load("runA-10k", "pA")
    deadline = time.monotonic() + 5
    while env.ms.status()["pid"] is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert env.ms.status()["state"] == "loading"
    r = env.ms.unload()
    assert r["server"]["state"] == "idle" and "cancel" in r["message"]
    assert env.system.stops() == [["systemctl", "--user", "stop", "fake-tv-unit"]] and not env.system.active_file("fake-tv-unit").exists()
    assert not (env.store / "model_server.json").exists()
    env.ms.load("runA-10k", "pA")                          # free again
    env.ms.unload()


def test_busy_hook_blocks_unload(env):
    env.ms.load("runA-10k", "pA")
    (env.fake / "ready").write_text("1")
    wait_state(env.ms, ("ready",))
    env.ms.busy = lambda: True
    with pytest.raises(ModelServerError) as ei:
        env.ms.unload()
    assert ei.value.status == 409 and "in use" in ei.value.message and env.system.stops() == []
    assert env.ms.status()["busy"] is True
    env.ms.busy = lambda: False
    assert env.ms.unload()["server"]["state"] == "idle"


def test_server_that_dies_after_ready_is_reported_failed(env):
    env.ms.load("runA-10k", "pA")
    (env.fake / "ready").write_text("1")
    wait_state(env.ms, ("ready",))
    env.system.active_file("fake-tv-unit").unlink()
    env.ms._unit_cache.clear()
    st = env.ms.status()
    assert st["state"] == "failed" and "no longer running" in st["reason"]


def test_an_unload_the_hub_performs_never_ends_as_failed_even_when_a_poll_sees_the_unit_gone(env):
    """Found in the browser 2026-11-13: after Unload the card stayed 'loaded' while `systemctl stop` ran, then showed 'failed: Loading X failed: the
    server is no longer running' (a status poll saw the unit gone before the unload had forgotten its own record)."""
    env.ms.load("runA-10k", "pA")
    (env.fake / "ready").write_text("1")
    wait_state(env.ms, ("ready",))
    polled = []

    def poll():
        env.ms._unit_cache.clear()
        polled.append(env.ms.status())
    env.system.after_stop = poll
    r = env.ms.unload()
    assert polled and polled[0]["state"] == "ready" and polled[0].get("stopping") is True and polled[0]["can_unload"] is False
    assert r["ok"] and "stopped" in r["message"] and "failed" not in r["message"].lower()
    env.ms._unit_cache.clear()
    st = env.ms.status()
    assert st["state"] == "idle" and st["reason"] is None and st["foreign"] == []
    with pytest.raises(ModelServerError, match="no model server is loaded"):                      # nothing left to dismiss
        env.ms.unload()


def test_a_real_failure_is_dismissed_by_one_unload_call_and_load_is_free_again(env):
    env.ms.load("runA-10k", "pA")
    (env.fake / "ready").write_text("1")
    wait_state(env.ms, ("ready",))
    env.system.active_file("fake-tv-unit").unlink()                  # the server dies by itself
    env.ms._unit_cache.clear()
    assert env.ms.status()["state"] == "failed"
    r = env.ms.unload()                                              # the page's "Dismiss"
    assert r["ok"] and "dismissed" in r["message"] and r["server"]["state"] == "idle"


def test_a_failed_stop_keeps_the_server_loaded_and_unload_possible_again(env):
    env.ms.load("runA-10k", "pA")
    (env.fake / "ready").write_text("1")
    wait_state(env.ms, ("ready",))
    env.system.systemctl_rc = 1
    with pytest.raises(ModelServerError):
        env.ms.unload()
    env.system.systemctl_rc = 0
    st = env.ms.status()
    assert st["state"] == "ready" and "stopping" not in st and st["can_unload"] is True


# ---------------------------------------------------------------------------------------------------- stub backend
CLIENT_PY = os.path.expanduser("~/venvs/gr00t_client/bin/python")
REPO_STUB = Path(__file__).resolve().parents[3] / "tools" / "groot_inference" / "stub_policy_server.py"


@pytest.mark.skipif(not (os.path.isfile(CLIENT_PY) and REPO_STUB.is_file()), reason="client venv or stub_policy_server.py missing")
def test_stub_end_to_end(env):
    ms = env.make(stub_python=CLIENT_PY, stub_script=str(REPO_STUB))
    r = ms.load("runA-10k", None, True)                 # a profile is optional for the stub
    assert r["ok"]
    st = wait_state(ms, ("ready",), timeout=30)
    assert st["backend"] == "stub" and st["stub"] is True and st["port"] >= 5601 and st["unit"] is None and st["identity"] == {"stub": True}
    pid = st["pid"]
    os.kill(pid, 0)
    with pytest.raises(ModelServerError):               # one server at a time: also against the stub
        ms.load("modelX", None, True)
    assert not (env.store / "model_server.json").exists()
    r = ms.unload()
    assert r["server"]["state"] == "idle"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
            with open(f"/proc/{pid}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    break
        except (ProcessLookupError, OSError):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("stub still alive after unload")
    assert env.system.stops() == []
    ms.shutdown(1.0)


def test_stub_shutdown_stops_the_child(env, tmp_path):
    fake_stub = tmp_path / "stub.py"
    fake_stub.write_text("import socket, sys, time\n"
                         "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
                         "s = socket.socket(); s.bind(('127.0.0.1', port)); s.listen(5)\n"
                         "time.sleep(60)\n")
    ms = env.make(stub_python=sys.executable, stub_script=str(fake_stub))
    ms.load("modelX", None, True)
    st = wait_state(ms, ("ready",), timeout=10)
    pid = st["pid"]
    ms.shutdown(2.0)
    deadline = time.monotonic() + 5
    gone = False
    while time.monotonic() < deadline and not gone:
        try:
            with open(f"/proc/{pid}/stat") as f:
                gone = f.read().rsplit(")", 1)[1].split()[0] == "Z"
        except OSError:
            gone = True
        time.sleep(0.05)
    assert gone


def test_stub_that_exits_is_failed(env, tmp_path):
    fake_stub = tmp_path / "stub.py"
    fake_stub.write_text("print('boom: no zmq'); raise SystemExit(3)\n")
    ms = env.make(stub_python=sys.executable, stub_script=str(fake_stub))
    ms.load("modelX", None, True)
    st = wait_state(ms, ("failed",), timeout=10)
    assert "boom" in st["reason"] and st["backend"] == "stub"
    ms.shutdown(1.0)


def test_a_dead_stub_does_not_block_the_next_load(env, tmp_path):
    dead = tmp_path / "dead.py"
    dead.write_text("raise SystemExit(0)\n")
    ok = tmp_path / "ok.py"
    ok.write_text("import socket, sys, time\nport = int(sys.argv[sys.argv.index('--port') + 1])\n"
                  "s = socket.socket(); s.bind(('127.0.0.1', port)); s.listen(5)\ntime.sleep(60)\n")
    ms = env.make(stub_python=sys.executable, stub_script=str(dead))
    ms.load("modelX", None, True)
    time.sleep(0.7)                                       # the stub exited; no status poll ran in between
    ms.stub_script = str(ok)
    assert ms.load("modelX", None, True)["ok"]
    assert wait_state(ms, ("ready",))["backend"] == "stub"
    ms.shutdown(1.0)


# ------------------------------------------------------------------------------------------------------------ HTTP
TOKEN = "test-token-123"


class TestHttp(AsyncHTTPTestCase):
    def get_app(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.world = build_world(root)
        self.catalog = Catalog(self.world.config())
        fake = root / "fake"
        fake.mkdir()
        os.environ["FAKE_DIR"] = str(fake)
        self.fake = fake
        scripts = {}
        for k, name in (("turbovla", "tv_start.sh"), ("groot", "groot_start.sh")):
            p = root / name
            p.write_text(START)
            p.chmod(p.stat().st_mode | stat.S_IEXEC)
            scripts[k] = str(p)
        self.system = FakeSystem(fake, scripts)
        self.ms = ModelServer(self.catalog, store_dir=str(root / "hubstore"), runner=self.system, scripts=scripts, units=UNITS,
                              kill_grace_s=0.5)
        self.ctx = Context(self.catalog, Auth(self.get_http_port(), token=TOKEN, media_secret="s"), model_server=self.ms)
        static = root / "static"
        static.mkdir()
        (static / "index.html").write_text("<html></html>")
        return make_app(self.ctx, str(static))

    def tearDown(self):
        self.ms.shutdown(1.0)
        self.ctx.shutdown_pools()
        os.environ.pop("FAKE_DIR", None)
        self._tmp.cleanup()
        super().tearDown()

    def post(self, body):
        return self.fetch("/api/action", method="POST", body=json.dumps(body), headers={"X-Token": TOKEN})

    def status(self):
        r = self.fetch("/api/model_server", headers={"X-Token": TOKEN})
        assert r.code == 200
        return json.loads(r.body)

    def test_status_idle_needs_token(self):
        assert self.fetch("/api/model_server").code == 401
        s = self.status()
        assert s["state"] == "idle" and s["foreign"] == [] and s["can_unload"] is False

    def test_load_status_unload(self):
        r = self.post({"action": "load_model", "model": "runA-10k", "profile": "pA"})
        assert r.code == 200 and json.loads(r.body)["ok"] is True
        s = self.status()
        assert s["state"] == "loading" and s["model"] == "runA-10k" and s["profile"] == "pA"
        (self.fake / "ready").write_text("1")
        end = time.monotonic() + 10
        while self.status()["state"] != "ready" and time.monotonic() < end:
            time.sleep(0.1)
        assert self.status()["state"] == "ready"
        r = self.post({"action": "load_model", "model": "runA-10k", "profile": "pA"})
        assert r.code == 409 and "already" in json.loads(r.body)["message"]
        r = self.post({"action": "unload_model"})
        assert r.code == 200 and json.loads(r.body)["server"]["state"] == "idle"
        assert self.post({"action": "unload_model"}).code == 409

    def test_bad_requests(self):
        for body in ({"action": "load_model"}, {"action": "load_model", "model": "runA-10k", "profile": "../pA"},
                     {"action": "load_model", "model": "runA-10k", "profile": "pA", "path": "/x"},
                     {"action": "load_model", "model": "runA-10k", "profile": "pA", "stub": "true"},
                     {"action": "unload_model", "unit": "groot-server"}, {"action": "load_model", "model": "nope", "profile": "pA"}):
            r = self.post(body)
            assert r.code in (400, 404), body
            assert json.loads(r.body)["ok"] is False
        assert self.system.stops() == []

    def test_foreign_status(self):
        self.system.set_active(UNITS["groot"], 99)
        s = self.status()
        assert s["state"] == "foreign" and s["foreign"][0]["stop_command"] == "systemctl --user stop fake-groot-unit"
        assert self.post({"action": "unload_model"}).code == 409 and self.system.stops() == []

    def test_actions_without_a_model_server(self):
        a = Actions(self.catalog, JobRegistry(), self.ctx.viewer)
        code, reply = a.dispatch({"action": "load_model", "model": "runA-10k", "profile": "pA"})
        assert code == 409 and reply["ok"] is False



# ------------------------------------------------------------------------------------------------ GR00T (2026-11-14)
def _groot_info(path, pid=1234):
    return json.dumps({"unit": "fake-groot-unit", "active": True, "pid": pid, "model_path": str(path), "host": "127.0.0.1", "port": 5555})


def _model_x(env):
    return [m for m in env.catalog.list_models() if m["id"] == "modelX"][0]


def _wait_argv(env):
    deadline = time.monotonic() + 5
    while not (env.fake / "argv_groot_start.sh").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    return (env.fake / "argv_groot_start.sh").read_text().split()


def test_groot_identity_is_the_checkpoint_the_unit_really_runs(env):
    """sha / step / checkpoint shown = the directory in the running process's --model-path (start_server.sh info), not what was asked for."""
    m = _model_x(env)
    ck = m["steps"][-1]["path"]
    env.system.info_reply[env.scripts["groot"]] = _groot_info(ck)
    env.ms.load("modelX")
    _wait_argv(env)
    st = env.ms.status()
    assert st["state"] == "loading" and "phase" in st and "load_note" in st and st["timeout_s"] == 1500.0
    (env.fake / "ready").write_text("1")
    st = wait_state(env.ms, ("ready",))
    ident = st["identity"]
    assert ident["checkpoint"] == os.path.realpath(ck) and ident["step"] == 100 and ident["model_dir"] == "modelX"
    assert len(ident["sha256"]) == 64 and "weights are not hashed" in ident["sha256_kind"]
    assert st["checkpoint"] == ck and st["step"] == 100


def test_groot_a_unit_that_runs_another_checkpoint_is_never_used_or_stopped(env, tmp_path):
    """`start_server.sh start` exits 0 with 'already running' when a unit of that name exists: its checkpoint is somebody else's."""
    other = tmp_path / "elsewhere" / "checkpoint-7"
    other.mkdir(parents=True)
    env.system.info_reply[env.scripts["groot"]] = _groot_info(other)
    env.ms.load("modelX")
    _wait_argv(env)
    (env.fake / "ready").write_text("1")
    st = wait_state(env.ms, ("foreign",))                            # the unit that answers is active and not ours: shown as foreign, with the reason
    assert "not the requested" in st["reason"] and "left alone" in st["reason"] and st["foreign"][0]["backend"] == "groot", st
    assert env.system.stops() == []                                  # never touched
    assert not (env.store / "model_server.json").exists()


def test_groot_load_a_chosen_step_and_refuse_a_wrong_one(env):
    m = _model_x(env)
    env.ms.load("modelX", step=100)
    assert _wait_argv(env) == ["start", "--checkpoint", m["steps"][-1]["path"]]
    with pytest.raises(ModelServerError) as ei:
        env.ms.unload()
        env.ms.load("modelX", step=999)
    assert ei.value.status == 400 and "no checkpoint-999" in ei.value.message
    for bad in ("100", True, 1.5):
        with pytest.raises(ModelServerError) as ei:
            env.ms.load("modelX", step=bad)
        assert ei.value.status == 400


def test_groot_loading_shows_progress_and_is_not_called_failed_after_ten_minutes(env):
    """A 10-minute GR00T load: state stays 'loading' with elapsed time, the limit, a phase and the log tail of THIS start."""
    clock = {"t": 1000.0}
    ms = env.make(now=lambda: clock["t"])
    env.system.logs_reply = "=== start ===\nLoading checkpoint shards: 1/3\n"
    ms.load("modelX")
    _wait_argv(env)
    clock["t"] += 650.0
    st = ms.status()
    assert st["state"] == "loading" and st["elapsed_s"] >= 650.0 and st["timeout_s"] == 1500.0
    assert st["phase"] == "reading the weights" and any("shards" in ln for ln in st["log_tail"])
    assert "10 min" in st["load_note"] and "25 minutes" in st["load_note"]
    assert st["state"] != "failed" and st["reason"] is None
    ms.unload()
    ms.shutdown(1.0)


def test_groot_adoption_after_a_hub_restart_keeps_checkpoint_step_and_identity(env):
    m = _model_x(env)
    ck = m["steps"][-1]["path"]
    env.system.info_reply[env.scripts["groot"]] = _groot_info(ck)
    env.ms.load("modelX")
    _wait_argv(env)
    (env.fake / "ready").write_text("1")
    wait_state(env.ms, ("ready",))
    env.ms.shutdown(1.0)
    ms2 = env.make()
    st = ms2.status()
    assert st["state"] in ("loading", "ready") and st["model"] == "modelX" and st["step"] == 100 and st["checkpoint"] == ck
    st = wait_state(ms2, ("ready",))
    assert st["identity"]["step"] == 100 and st["identity"]["checkpoint"] == os.path.realpath(ck)
    with pytest.raises(ModelServerError) as ei:
        ms2.load("modelX")
    assert ei.value.status == 409
    ms2.unload()
    assert ms2.status()["state"] == "idle"
    ms2.shutdown(1.0)


def test_groot_adopted_unit_with_another_checkpoint_than_the_record_is_foreign(env, tmp_path):
    m = _model_x(env)
    env.system.info_reply[env.scripts["groot"]] = _groot_info(m["steps"][-1]["path"])
    env.ms.load("modelX")
    _wait_argv(env)
    (env.fake / "ready").write_text("1")
    wait_state(env.ms, ("ready",))
    env.ms.shutdown(1.0)
    other = tmp_path / "other" / "checkpoint-9"
    other.mkdir(parents=True)
    env.system.info_reply[env.scripts["groot"]] = _groot_info(other)
    rec = json.loads((env.store / "model_server.json").read_text())
    rec["step"] = 100
    ms2 = env.make()
    st = ms2.status()
    deadline = time.monotonic() + 5
    while st["state"] == "loading" and time.monotonic() < deadline:
        time.sleep(0.1)
        st = ms2.status()
    assert st["state"] == "foreign" and st["foreign"] and st["foreign"][0]["backend"] == "groot"
    assert env.system.stops() == []
    ms2.shutdown(1.0)


def test_groot_identity_fingerprint_changes_with_the_checkpoint_files(tmp_path):
    from vla_hub.model_server import groot_identity
    a = tmp_path / "m1" / "checkpoint-5"
    b = tmp_path / "m2" / "checkpoint-5"
    for d, stat in ((a, b"1"), (b, b"2")):
        d.mkdir(parents=True)
        (d / "statistics.json").write_bytes(stat)
        (d / "config.json").write_bytes(b"{}")
    ia, ib = groot_identity(str(a)), groot_identity(str(b))
    assert ia["step"] == 5 and ia["model_dir"] == "m1" and ia["sha256"] != ib["sha256"] and groot_identity(str(a))["sha256"] == ia["sha256"]
    assert "sha256" not in groot_identity(str(tmp_path / "nothing"))


def test_groot_stub_looks_like_the_models_checkpoint(env, tmp_path):
    """The stub of an EEF model announces / requires the EEF modality and the config's camera keys and size."""
    import yaml
    cfg = {"policy": {"backend": "groot"}, "cameras": {"head": {"topic": "/a", "expected_size": [2, 2]}, "wrist_right": {"topic": "/b", "expected_size": [2, 2]}},
           "model": {"video_size": [640, 480], "eef": {"state_key": "eef_9d", "action_key": "eef_9d"}},
           "training_range": {"min": [0] * 6, "max": [1] * 6}}
    f = tmp_path / "rc.yaml"
    f.write_text(yaml.safe_dump(cfg))
    m = {"id": "x", "backend": "groot", "inference_profiles": [{"kind": "rollout_config", "file": str(f)}]}
    args = env.ms._stub_identity_args(m)
    assert args[:4] == ["--obs-video-keys", "head,wrist_right", "--video-keys", "head,wrist_right"] and "--eef" in args and "640x480" in args
    cfg["model"].pop("eef")
    f.write_text(yaml.safe_dump(cfg))
    assert "--eef" not in env.ms._stub_identity_args(m)


def test_unit_name_and_port_come_from_the_same_env_vars_as_the_start_scripts(env, monkeypatch):
    """A hub started with GROOT_UNIT / GROOT_PORT (a second instance, other users' servers on the machine) uses the unit and port its start script uses."""
    monkeypatch.setenv("GROOT_UNIT", "vla-groot-unit-x")
    monkeypatch.setenv("GROOT_PORT", "5755")
    monkeypatch.setenv("TURBOVLA_PORT", "80")                      # out of range: ignored
    ms = ModelServer(env.catalog, store_dir=str(env.store), runner=env.system, scripts=env.scripts, kill_grace_s=0.5)
    assert ms.backends["groot"]["unit"] == "vla-groot-unit-x" and ms.backends["groot"]["port"] == 5755 and ms.backends["turbovla"]["port"] == 5556
    assert ms._env("groot")["GROOT_UNIT"] == "vla-groot-unit-x" and ms._env("groot")["GROOT_PORT"] == "5755"
    assert ms.stop_command("groot") == "systemctl --user stop vla-groot-unit-x"
    ms.shutdown(0.5)


# ---------------------------------------------------------------------------------------------------- 2026-11-16: a unit restarted elsewhere
def _ready_groot(env, ms=None):
    ms = ms or env.ms
    m = _model_x(env)
    env.system.info_reply[env.scripts["groot"]] = _groot_info(m["steps"][-1]["path"])
    ms.load("modelX")
    _wait_argv(env)
    (env.fake / "ready").write_text("1")
    st = wait_state(ms, ("ready",))
    return m, st


def _calls(env, sub):
    return [c for c in env.system.calls if len(c) > 1 and c[0] == env.scripts["groot"] and c[1] == sub]


def test_a_unit_restarted_from_a_terminal_is_no_longer_this_hubs_ready_server_and_shows_what_it_runs(env, tmp_path):
    m, st = _ready_groot(env)
    old_pid = st["pid"]
    ck = os.path.realpath(m["steps"][-1]["path"])
    env.system.set_active(UNITS["groot"], old_pid + 1000)                  # stop + start from a terminal: same unit name, another MainPID
    env.ms._unit_cache.clear()
    st = env.ms.status()
    assert st["state"] == "foreign" and st["model"] is None and st["can_unload"] is False and st["pid"] is None
    assert "restarted outside the hub" in st["reason"] and str(old_pid + 1000) in st["reason"]
    f = st["foreign"][0]
    assert f["backend"] == "groot" and f["pid"] == old_pid + 1000 and f["stop_command"] == "systemctl --user stop fake-groot-unit"
    assert f["model"] == "modelX" and f["step"] == 100 and f["identity"]["checkpoint"] == ck and f["answers"] is True
    assert env.system.stops() == [] and not (env.store / "model_server.json").exists()          # never stopped, the record is gone
    assert env.ms.unload()["message"] == "failure message dismissed"                 # the existing dismiss path; the server itself is untouched
    with pytest.raises(ModelServerError, match="not started by this hub"):
        env.ms.unload()
    # a checkpoint that is no catalog checkpoint: named by its path, model None
    other = tmp_path / "elsewhere" / "checkpoint-7"
    other.mkdir(parents=True)
    env.system.info_reply[env.scripts["groot"]] = _groot_info(other)
    env.system.set_active(UNITS["groot"], old_pid + 2000)
    env.ms._unit_cache.clear()
    f = env.ms.status()["foreign"][0]
    assert f["pid"] == old_pid + 2000 and f["model"] is None and f["step"] is None and f["identity"]["checkpoint"] == os.path.realpath(other)
    assert env.system.stops() == []


def test_the_foreign_identity_is_cached_per_pid_and_a_negative_ping_is_asked_again_only_after_a_few_seconds(env):
    clock = {"t": 5000.0}
    ms = env.make(now=lambda: clock["t"])
    m = _model_x(env)
    env.system.info_reply[env.scripts["groot"]] = _groot_info(m["steps"][-1]["path"])
    env.system.set_active(UNITS["groot"], 4242)
    env.system.ping_rc = 1
    for _ in range(4):
        st = ms.status()
        ms._unit_cache.clear()
    f = st["foreign"][0]
    assert f["model"] == "modelX" and f["answers"] is False
    assert len(_calls(env, "info")) == 1 and len(_calls(env, "ping")) == 1          # not on every status poll
    clock["t"] += 5.0
    env.system.ping_rc = 0
    ms._unit_cache.clear()
    assert ms.status()["foreign"][0]["answers"] is True and len(_calls(env, "ping")) == 2
    env.system.ping_rc = 1                                                          # a positive answer is kept for this MainPID
    clock["t"] += 60.0
    ms._unit_cache.clear()
    assert ms.status()["foreign"][0]["answers"] is True and len(_calls(env, "ping")) == 2
    env.system.set_active(UNITS["groot"], 4343)                                     # another process: asked again
    ms._unit_cache.clear()
    f = ms.status()["foreign"][0]
    assert f["pid"] == 4343 and f["answers"] is False and len(_calls(env, "info")) == 2
    ms.shutdown(1.0)


def test_an_adopted_loading_unit_with_another_pid_than_the_record_is_foreign(env):
    m, st = _ready_groot(env)
    env.ms.shutdown(1.0)
    rec = json.loads((env.store / "model_server.json").read_text())
    ms2 = env.make()
    env.system.set_active(UNITS["groot"], rec["pid"] + 77)                          # restarted while the hub was down
    st = ms2.status()
    assert st["state"] == "foreign" and st["foreign"][0]["pid"] == rec["pid"] + 77 and env.system.stops() == []
    ms2.shutdown(1.0)


# ================================================================================================ stop_outside_server (2026-11-16 evening)
def _proc(tmp_path, *procs):
    """A fake /proc: (pid, [argv...]) entries owned by this user.  The tests never look at the real /proc."""
    root = tmp_path / "fakeproc"
    root.mkdir(exist_ok=True)
    for pid, argv in procs:
        d = root / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    return str(root)


def _outside(env, tmp_path, *procs, backend="groot", pid=5555):
    env.system.set_active(UNITS[backend], pid)
    ms = env.make(proc_root=_proc(tmp_path, *procs))
    assert ms.status()["state"] == "foreign"
    return ms


def test_stop_outside_stops_exactly_the_configured_unit_and_the_status_is_idle_after(env, tmp_path):
    ms = _outside(env, tmp_path, (321, ["python3", "-m", "pytest"]))
    r = ms.stop_outside("groot", 5555)
    assert r["ok"] is True and r["server"]["state"] == "idle" and r["server"]["foreign"] == [] and "5555" in r["message"]
    assert env.system.stops() == [["systemctl", "--user", "stop", "fake-groot-unit"]]
    assert not env.system.active_file(UNITS["groot"]).exists() and ms.status()["state"] == "idle"
    ms.shutdown(1.0)


def test_stop_outside_never_touches_the_other_backends_unit(env, tmp_path):
    env.system.set_active(UNITS["turbovla"], 77)
    ms = _outside(env, tmp_path)
    with pytest.raises(ModelServerError) as ei:                      # the turbovla unit is the one running: asking for groot stops nothing
        ms.stop_outside("groot", 77)
    assert ei.value.status == 409 and env.system.stops() == [] and env.system.active_file(UNITS["turbovla"]).exists()
    ms.shutdown(1.0)


def test_stop_outside_refuses_bad_requests(env, tmp_path):
    ms = _outside(env, tmp_path)
    for backend, pid, frag in [("stub", 5555, "backend must be"), ("../x", 5555, "backend must be"), (None, 5555, "backend must be"), ("groot", "5555", "pid must be"),
                               ("groot", True, "pid must be"), ("groot", 0, "pid must be"), ("groot", -3, "pid must be"), ("groot", 1.5, "pid must be"), ("groot", None, "pid must be")]:
        with pytest.raises(ModelServerError) as ei:
            ms.stop_outside(backend, pid)
        assert ei.value.status == 400 and frag in ei.value.message, (backend, pid)
    assert env.system.stops() == []
    ms.shutdown(1.0)


def test_stop_outside_refuses_a_stale_page_pid_and_never_stops_a_unit_whose_pid_differs(env, tmp_path):
    ms = _outside(env, tmp_path)
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("groot", 4444)                               # the page showed pid 4444; the unit is now 5555
    assert ei.value.status == 409 and "now pid 5555, not pid 4444" in ei.value.message and "restarted" in ei.value.message
    assert env.system.stops() == [] and env.system.active_file(UNITS["groot"]).exists()
    env.system.set_active(UNITS["groot"], 6666)                      # restarted from a terminal between the page and the click
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("groot", 5555)
    assert "now pid 6666" in ei.value.message and env.system.stops() == []
    ms.shutdown(1.0)


def test_stop_outside_checks_the_pid_once_more_right_before_the_stop(env, tmp_path, monkeypatch):
    ms = _outside(env, tmp_path)
    import vla_hub.model_server as M

    def scan(_root):                                                 # the unit is restarted while the terminal-script scan runs
        env.system.set_active(UNITS["groot"], 9999)
        return []
    monkeypatch.setattr(M, "find_terminal_clients", scan)
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("groot", 5555)
    assert "now pid 9999" in ei.value.message and env.system.stops() == []
    ms.shutdown(1.0)


def test_stop_outside_refuses_when_nothing_is_running_or_the_unit_is_gone(env, tmp_path):
    ms = env.make(proc_root=_proc(tmp_path))
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("groot", 5555)
    assert ei.value.status == 409 and "no GR00T server started outside the hub" in ei.value.message and env.system.stops() == []
    env.system.systemctl_rc = 1
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("groot", 5555)
    assert ei.value.status == 409 and env.system.stops() == []
    ms.shutdown(1.0)


def test_stop_outside_refuses_while_a_hub_load_runs_and_for_the_hubs_own_server(env, tmp_path):
    ms = env.make(proc_root=_proc(tmp_path))
    ms.load("runA-10k", "pA")                                        # the hub's own turbovla load is running
    env.system.set_active(UNITS["groot"], 5555)
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("groot", 5555)
    assert ei.value.status == 409 and "model load of this hub is running" in ei.value.message and env.system.stops() == []
    (env.fake / "ready").write_text("1")
    wait_state(ms, ("ready",))
    pid = ms.status()["pid"]
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("turbovla", pid)
    assert "started by this hub: use Unload" in ei.value.message and env.system.stops() == []
    ms.shutdown(1.0)


def test_stop_outside_refuses_while_a_script_run_robot_job_or_model_run_is_active(env, tmp_path):
    ms = _outside(env, tmp_path)
    ms.outside_blocker = lambda: "a script run of this hub is active: stop it first"
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("groot", 5555)
    assert ei.value.status == 409 and ei.value.message == "a script run of this hub is active: stop it first" and env.system.stops() == []
    ms.outside_blocker = lambda: None
    ms.busy = lambda: True
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("groot", 5555)
    assert "in use by a run" in ei.value.message and env.system.stops() == []
    ms.busy = lambda: False
    assert ms.stop_outside("groot", 5555)["ok"]
    ms.shutdown(1.0)


@pytest.mark.parametrize("argv,script", [(["/home/x/venvs/gr00t_client/bin/python3", "/guide/gr00t_real_infer.py", "--execute"], "gr00t_real_infer.py"),
                                         (["python3", "tools/groot_inference/groot_ros_rollout.py", "--config", "x.yaml"], "groot_ros_rollout.py"),
                                         (["bash", "-c", "./gr00t_real_infer.py"], "gr00t_real_infer.py")])
def test_stop_outside_refuses_while_a_terminal_inference_script_runs_and_never_signals_it(env, tmp_path, monkeypatch, argv, script):
    import os as _os
    killed = []
    monkeypatch.setattr(_os, "kill", lambda *a: killed.append(("kill", a)))
    monkeypatch.setattr(_os, "killpg", lambda *a: killed.append(("killpg", a)))
    ms = _outside(env, tmp_path, (321, argv), (322, ["python3", "other_script.py"]))
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("groot", 5555)
    assert ei.value.status == 409 and ei.value.message == "a terminal inference script is running (pid 321): stop it first (Ctrl+C in its terminal)"
    assert env.system.stops() == [] and killed == []                 # the scan only refuses: nothing was signalled, nothing was stopped
    ms.shutdown(1.0)


def test_the_terminal_script_scan_is_read_only_own_user_only_and_matches_a_basename(tmp_path):
    from vla_hub.model_server import find_terminal_clients
    root = _proc(tmp_path, (10, ["python3", "/a/b/gr00t_real_infer.py"]), (11, ["python3", "/a/not_gr00t_real_infer.py.bak"]), (12, ["tail", "-f", "groot_ros_rollout.py.log"]),
                 (13, ["python3", "groot_ros_rollout.py"]))
    (Path(root) / "notapid").mkdir()
    (Path(root) / "14").mkdir()                                       # no cmdline file: skipped without an error
    assert find_terminal_clients(root) == [{"pid": 10, "script": "gr00t_real_infer.py"}, {"pid": 13, "script": "groot_ros_rollout.py"}]
    assert find_terminal_clients(root, uid=os.getuid() + 1) == []     # another user's processes are not looked at
    assert find_terminal_clients(str(tmp_path / "missing")) == []


def test_a_failed_stop_is_reported_and_the_server_stays(env, tmp_path):
    ms = _outside(env, tmp_path)
    real = env.system

    def stubborn(cmd, timeout=10.0, env_=None, **kw):
        if cmd[:3] == ["systemctl", "--user", "stop"]:
            real.calls.append(list(cmd))
            return 1, "Failed to stop unit: Access denied"
        return real(cmd, timeout, env_)
    ms.runner = stubborn
    with pytest.raises(ModelServerError) as ei:
        ms.stop_outside("groot", 5555)
    assert ei.value.status == 500 and "could not stop fake-groot-unit" in ei.value.message and env.system.active_file(UNITS["groot"]).exists()
    ms.shutdown(1.0)


def test_unload_of_an_outside_server_points_at_the_stop_button(env, tmp_path):
    ms = _outside(env, tmp_path)
    with pytest.raises(ModelServerError) as ei:
        ms.unload()
    assert "Stop this server" in ei.value.message and "systemctl --user stop fake-groot-unit" in ei.value.message
    ms.shutdown(1.0)


class TestStopOutsideHttp(TestHttp):
    def get_app(self):
        app = super().get_app()
        self.ms.proc_root = _proc(Path(self._tmp.name))
        return app

    def test_the_action_stops_the_unit_and_refuses_extra_fields_and_stale_pids(self):
        self.system.set_active(UNITS["groot"], 99)
        assert self.status()["state"] == "foreign"
        r = self.post({"action": "stop_outside_server", "backend": "groot", "pid": 98})
        assert r.code == 409 and "now pid 99" in json.loads(r.body)["message"] and self.system.stops() == []
        for body in ({"action": "stop_outside_server", "backend": "groot", "pid": 99, "unit": "other-unit"}, {"action": "stop_outside_server", "backend": "groot"},
                     {"action": "stop_outside_server", "backend": "groot", "pid": "99"}, {"action": "stop_outside_server", "backend": "x", "pid": 99}):
            r = self.post(body)
            assert r.code == 400 and json.loads(r.body)["ok"] is False, body
        assert self.system.stops() == []
        r = self.post({"action": "stop_outside_server", "backend": "groot", "pid": 99})
        assert r.code == 200 and json.loads(r.body)["server"]["state"] == "idle"
        assert self.system.stops() == [["systemctl", "--user", "stop", "fake-groot-unit"]]
        assert self.status()["state"] == "idle"
        assert self.post({"action": "stop_outside_server", "backend": "groot", "pid": 99}).code == 409

    def test_the_robot_api_is_built_first_so_that_a_running_script_run_refuses_the_stop(self):
        self.system.set_active(UNITS["groot"], 99)
        self.ctx.robot_api.script = type("S", (), {"active": lambda s: True, "active_info": lambda s: None})()
        r = self.post({"action": "stop_outside_server", "backend": "groot", "pid": 99})
        assert r.code == 409 and "script run of this hub is active" in json.loads(r.body)["message"] and self.system.stops() == []


def test_status_with_a_foreign_server_never_builds_the_catalog_on_the_calling_thread(env, world):
    """2026-11-19: on a fresh hub status() -> _foreign_info -> list_models() built the whole catalog on the request thread (> 60 s on a busy drive).
    With no catalog state the checkpoint is 'not resolved yet' and the background build fills it in; the answer is the same once the catalog exists."""
    import threading
    import time
    from vla_hub.catalog import Catalog
    ck = _model_x(env)["steps"][-1]["path"]                                    # the path, from the test's own catalog (memo time 0)
    cat = Catalog(world.config(), memo_ttl_s=300.0)                             # a fresh one: no state yet
    gate, started, built = threading.Event(), threading.Event(), []
    orig = cat._build

    def slow_build():
        built.append(threading.current_thread().name)
        started.set()
        gate.wait(10)
        return orig()
    cat._build = slow_build
    from vla_hub.model_server import ModelServer
    ms = ModelServer(cat, store_dir=str(env.store), runner=env.system, scripts=env.scripts, units=UNITS, kill_grace_s=0.5)
    try:
        env.system.info_reply[env.scripts["groot"]] = _groot_info(ck)
        env.system.set_active(UNITS["groot"], 4343)
        t0 = time.monotonic()
        st = ms.status()
        assert time.monotonic() - t0 < 2.0                                       # the build is blocked: a status that waited for it would hang here
        f = st["foreign"][0]
        assert st["state"] == "foreign" and f["model"] is None and f["step"] is None and f["identity"]["checkpoint"] == os.path.realpath(ck)
        assert started.wait(5) and built == ["vh-catalog-rebuild"]               # started in the background, not on this thread
        gate.set()
        end = time.monotonic() + 10
        while cat._state is None and time.monotonic() < end:
            time.sleep(0.02)
        ms._unit_cache.clear()
        f = ms.status()["foreign"][0]
        assert f["model"] == "modelX" and f["step"] == 100                       # the catalog exists now: the same answer as before
    finally:
        gate.set()
        ms.shutdown(1.0)


def test_catalog_peek_models_is_none_without_a_state_and_the_list_with_one(world):
    from vla_hub.catalog import Catalog
    cat = Catalog(world.config(), memo_ttl_s=300.0)
    built = []
    orig = cat._build
    cat._build = lambda: (built.append(1), orig())[1]
    assert cat.peek_models() is None
    for _ in range(100):
        if cat._state is not None:
            break
        import time
        time.sleep(0.05)
    assert cat._state is not None and [m["id"] for m in cat.peek_models()] == [m["id"] for m in cat.list_models()] and built == [1]
