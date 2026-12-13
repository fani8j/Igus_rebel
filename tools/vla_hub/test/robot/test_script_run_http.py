"""Script runs through the HTTP API (real RobotManager with the fake job / agent, the real RobotApi and ScriptRunner, the FAKE script):
the actions and their control rules, the incremental output, the status document, the media route, the cross-exclusion with the hub's own
robot jobs, the top-bar Software stop and the summary.  Plus a test that starts a real hub process, runs the fake script through it and
kills the hub with SIGKILL: the script gets Ctrl+C (PR_SET_PDEATHSIG)."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

pytest.importorskip("tornado")
from tornado.testing import AsyncHTTPTestCase  # noqa: E402

from fixtures import build_world  # noqa: E402
from vla_hub.auth import Auth  # noqa: E402
from vla_hub.catalog import Catalog  # noqa: E402
from vla_hub.robot import manager as M  # noqa: E402
from vla_hub.robot import script_run as S  # noqa: E402
from vla_hub.robot import targets as T  # noqa: E402
from vla_hub.server import Context, make_app  # noqa: E402

HUB = Path(__file__).resolve().parents[2]
FAKES = HUB / "test" / "robot" / "fakes"
FAKE = FAKES / "fake_infer_script.py"
GROOT = HUB.parent / "groot_inference"
TOKEN = "t-script-123"
WP = "wp_by_rounds_v21_eef"
BASE_ENV = {"PATH": os.environ.get("PATH", ""), "AMENT_PREFIX_PATH": "/fake/ros"}


def profiles_file(dirpath: Path) -> Path:
    d = yaml.safe_load((HUB / "config" / "script_runs.yaml").read_text())
    for sc in d["scripts"].values():
        sc.update(path=str(FAKE), sha256=S.sha256_of(str(FAKE)), files={})
    d["python"] = sys.executable
    d["models"][WP]["guide_dir"] = str(dirpath / "guide")
    p = dirpath / "script_runs.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


class Base(AsyncHTTPTestCase):
    def get_app(self):
        self._pids = {}
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        (tmp / "guide" / "reference").mkdir(parents=True)
        (tmp / "guide" / "Guide_EN.html").write_text("<html><script>x</script>guide</html>")
        (tmp / "guide" / "reference" / "train_head_start.jpg").write_bytes(b"\xff\xd8jpg")
        self._env = {k: os.environ.get(k) for k in ("FAKE_AGENT_LOG", "FAKE_JOB_LOG", "FAKE_MODE", "FAKE_MARK_DIR")}
        os.environ["FAKE_AGENT_LOG"], os.environ["FAKE_JOB_LOG"] = str(tmp / "agent.log"), str(tmp / "job.log")
        self.world = build_world(tmp)
        cfg = self.world.config()
        cfg.script_runs_config = str(profiles_file(tmp))
        self.catalog = Catalog(cfg)
        self.auth = Auth(self.get_http_port(), token=TOKEN, media_secret="sec")
        self.ctx = Context(self.catalog, self.auth, display_check=lambda: True, robot_factory=self.make_manager, ros_check=lambda: (True, None))
        static = tmp / "static"
        static.mkdir()
        (static / "index.html").write_text("<html></html>")
        app = make_app(self.ctx, str(static))
        sr = self.ctx.robot_api.script
        assert sr is not None and sr.profiles is not None
        sr.models_fn = lambda: [{"id": WP, "arm": "right", "inference_profiles": [{"kind": "rollout_config", "name": "wp", "file": str(GROOT / "rollout_config_right_wp_by_rounds_eef.yaml")}]}]
        self.server = {"state": "ready", "model": WP, "port": 5599, "identity": {"checkpoint": "ckpt-6000"}}
        sr.server_status = lambda: self.server
        sr.base_env = dict(BASE_ENV)
        sr.int_grace_s, sr.term_grace_s, sr.monitor_s = 0.6, 0.6, 0.05
        self.sr = sr
        return app

    def make_manager(self, cat):
        raw = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
        raw["targets"]["mock"]["stack_launch"] = [sys.executable, str(FAKES / "fake_stack.py")]
        cfg = Path(self._tmp.name) / "targets.yaml"
        cfg.write_text(yaml.safe_dump(raw))
        m = M.RobotManager(cfg, cat.store.runs_dir, job_argv=[sys.executable, str(FAKES / "fake_job.py")],
                           agent_argv=[sys.executable, str(FAKES / "fake_agent.py")], stop_term_after_s=0.6, stop_kill_after_s=1.2)
        m.domain_nodes = lambda tg, spin_s=2.0: []
        return m

    def tearDown(self):
        try:
            self.sr.shutdown(5.0)
            self.ctx.shutdown_robot()
        finally:
            self.ctx.jobs.shutdown(1.0)
            self.ctx.shutdown_pools()
            for k, v in self._env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            self._tmp.cleanup()
            super().tearDown()

    def pid(self, name):
        if name not in self._pids:
            self._pids[name] = self.ctx.pages.issue()
        return self._pids[name]

    def hdr(self, page="A", **extra):
        h = {"X-Token": TOKEN}
        if page:
            h["X-Page-Id"] = self.pid(page)
        h.update(extra)
        return h

    def status(self, page="A", since=None):
        return self.fetch("/api/robot" + (f"?script_since={since}" if since is not None else ""), headers=self.hdr(page))

    def act(self, body, page="A"):
        return self.fetch("/api/robot/action", method="POST", body=json.dumps(body), headers=self.hdr(page))

    @staticmethod
    def j(r):
        return json.loads(r.body)

    def spec(self, mode="test", **kw):
        return dict({"model_id": WP, "target": "mock", "mode": mode}, **kw)

    def digest(self, spec):
        return self.j(self.act({"action": "script_run_preview", "spec": spec}))["spec_digest"]

    def wait(self, fn, timeout=8.0, what="condition"):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            v = fn()
            if v:
                return v
            time.sleep(0.05)
        raise AssertionError("timeout: " + what)

    def sr_state(self, page="A", since=0):
        return self.j(self.status(page, since))["script_run"]


class TestActions(Base):
    def fake_units(self):
        """The model server of this test talks to a FAKE systemctl: two units of made-up names, never the real ones; a stop is recorded, not run."""
        calls = []

        def runner(cmd, timeout=10.0, env=None):
            calls.append(list(cmd))
            if cmd[0] == "systemctl" and cmd[2] == "show":
                return 0, ("MainPID=4242\nActiveState=active\n" if cmd[-1] == "fake-groot-unit-x" else "MainPID=0\nActiveState=inactive\n")
            return 1, "no"
        ms = self.ctx.models
        ms.runner, ms.proc_root = runner, str(Path(self._tmp.name) / "emptyproc")
        ms.backends["groot"]["unit"], ms.backends["turbovla"]["unit"] = "fake-groot-unit-x", "fake-tv-unit-x"
        return calls

    def test_a_running_script_run_blocks_stopping_a_server_started_outside_the_hub(self):
        calls = self.fake_units()
        assert self.j(self.fetch("/api/model_server", headers=self.hdr()))["state"] == "foreign"
        self.status()
        self.act({"action": "script_run_start", "spec": self.spec()})
        self.wait(lambda: self.sr_state()["state"] == "running", what="the run")
        r = self.fetch("/api/action", method="POST", body=json.dumps({"action": "stop_outside_server", "backend": "groot", "pid": 4242}), headers=self.hdr())
        assert r.code == 409 and "script run of this hub is active" in self.j(r)["message"]
        self.act({"action": "script_run_stop"})
        self.wait(lambda: self.sr_state()["state"] == "finished", what="finish")
        assert not [c for c in calls if c[:3] == ["systemctl", "--user", "stop"]]
        r = self.fetch("/api/action", method="POST", body=json.dumps({"action": "stop_outside_server", "backend": "groot", "pid": 4242}), headers=self.hdr())
        assert r.code == 500 and "could not stop fake-groot-unit-x" in self.j(r)["message"]                # now it is allowed: the fake systemctl refuses to stop
        assert [c for c in calls if c[:3] == ["systemctl", "--user", "stop"]] == [["systemctl", "--user", "stop", "fake-groot-unit-x"]]

    def test_the_bag_option_travels_through_the_api_and_the_status_and_history_carry_the_bag(self):
        d = self.j(self.act({"action": "script_run_preview", "spec": self.spec(record_bag=True)}))
        assert d["bag"]["on"] is True and d["bag"]["topics"][0] == "/joint_states"
        assert self.act({"action": "script_run_preview", "spec": self.spec(record_bag=1)}).code == 400
        assert self.j(self.act({"action": "script_run_preview", "spec": self.spec()}))["bag"]["on"] is False
        self.status()
        self.wait(lambda: self.sr_state()["available"], what="status")
        runs = self.j(self.act({"action": "script_run_history"}))["runs"]
        assert runs == [] or all("bag" in x and "catalog_id" in x for x in runs)

    def test_the_status_document_has_an_idle_script_run_block_and_ignores_a_bad_offset(self):
        d = self.j(self.status())
        assert d["script_run"] == {"available": True, "state": "idle", "problem": None}
        assert self.j(self.fetch("/api/robot?script_since=zzz", headers=self.hdr()))["script_run"]["state"] == "idle"

    def test_preview_needs_no_control_and_returns_the_command_checks_and_form_data(self):
        r = self.act({"action": "script_run_preview", "spec": self.spec("step_half")}, page="B")        # nobody controls: preview is read-only
        assert r.code == 200
        d = self.j(r)
        assert d["ok"] is True and d["moves"] is True and d["command_line"].startswith("cd ") and "--execute --step --speed-scale 0.5 --go-start" in d["command_line"]
        assert d["argv"][d["argv"].index("--port") + 1] == "5599" and d["needs_confirmation"] and d["guide"]["available"] and d["guide"]["refs"] == ["train_head_start.jpg"]
        assert [c["id"] for c in d["checks"] if not c["ok"]] == ["note_mock"]          # the camera prerequisite is a note, never counted as ok
        assert self.act({"action": "script_run_preview", "spec": self.spec(model_id="x")}).code == 404
        assert self.act({"action": "script_run_preview", "spec": {"model_id": WP}}).code == 400
        assert self.act({"action": "script_run_preview", "spec": self.spec(), "extra": 1}).code == 400

    def test_the_new_run_options_travel_through_the_api_and_a_bad_one_is_a_400_with_the_joint_named(self):
        d = self.j(self.act({"action": "script_run_preview", "spec": self.spec("step_half", go_start=False, max_steps=600)}))
        assert "--go-start" not in d["argv"] and d["argv"][d["argv"].index("--max-steps") + 1] == "600" and d["options"]["first_motion"] == "none"
        assert d["script"]["name"] == "nov09" and d["last_end_pose"] is None and d["profile"]["start_pose"] is False
        assert {m["id"]: m["go_start"] for m in d["profile"]["modes"]} == {"test": False, "step_half": True, "cont_half": True, "full": True}
        r = self.act({"action": "script_run_preview", "spec": self.spec("step_half", max_steps=0)})
        assert r.code == 400 and "max_steps" in self.j(r)["message"]
        r = self.act({"action": "script_run_preview", "spec": self.spec("step_half", start_pose=[0.0] * 6)})
        assert r.code == 400 and "no --start-pose" in self.j(r)["message"]               # this model is on the 9 Nov script
        assert self.act({"action": "script_run_preview", "spec": self.spec("test", go_start=True)}).code == 400

    def test_start_and_key_need_the_controlling_page_stop_and_history_do_not(self):
        assert self.act({"action": "script_run_start", "spec": self.spec()}).code == 403              # nobody polled: read-only
        self.status("A")                                                                          # A becomes the controller
        assert self.act({"action": "script_run_start", "spec": self.spec()}, page="B").code == 403
        r = self.act({"action": "script_run_start", "spec": self.spec()}, page="A")
        assert r.code == 200 and self.j(r)["run_id"]
        assert self.act({"action": "script_run_key", "key": "enter"}, page="B").code == 403
        self.wait(lambda: "Press Enter" in self.sr_state()["out"]["text"], what="the prompt")
        assert self.act({"action": "script_run_key", "key": "enter"}, page="A").code == 200
        assert self.act({"action": "script_run_history"}, page="B").code == 200
        assert self.act({"action": "script_run_stop"}, page="B").code == 200                      # Stop from any page
        self.wait(lambda: self.sr_state()["state"] == "finished", what="finish")

    def test_the_incremental_output_the_prompt_flag_and_the_record_in_the_status(self):
        self.status()
        assert self.act({"action": "script_run_start", "spec": self.spec()}).code == 200
        st = self.wait(lambda: (lambda s: s if s.get("prompt") else None)(self.sr_state()), what="the prompt flag")
        assert st["state"] == "running" and st["mode"] == "test" and st["target"] == "mock" and st["model"] == WP and st["real"] is False and st["moves"] is False
        assert st["argv"][1] == str(FAKE) and st["out"]["from"] == 0 and st["out"]["text"] and st["prompt"].strip().startswith("Press Enter") and st["flaps_model"] is False
        end = st["out"]["to"]
        self.act({"action": "script_run_key", "key": "enter"})
        nxt = self.wait(lambda: (lambda s: s if s["out"]["to"] > end else None)(self.sr_state(since=end)), what="more output")
        assert nxt["out"]["from"] == end and "key ''" in nxt["out"]["text"] and nxt["keys"][0]["key"] == "enter"
        assert self.act({"action": "script_run_key", "key": "n"}).code == 409                  # no flap choice for this model
        assert self.act({"action": "script_run_key", "key": "x"}).code == 400
        self.act({"action": "script_run_stop"})
        fin = self.wait(lambda: (lambda s: s if s["state"] == "finished" else None)(self.sr_state(since=0)), what="finished")
        assert fin["end_kind"] == "stopped" and fin["exit_code"] == 130 and fin["snap"] == ["head.png", "wrist_right.png"]
        runs = self.j(self.act({"action": "script_run_history"}))["runs"]
        assert [x["run_id"] for x in runs] == [fin["run_id"]] and runs[0]["end_kind"] == "stopped"

    def test_a_move_needs_the_confirmation_flag_and_a_mock_start_works_with_it(self):
        self.status()
        r = self.act({"action": "script_run_start", "spec": self.spec("step_half")})
        assert r.code == 409 and self.j(r)["needs_confirmation"] is True and self.j(r)["refused"] is True
        assert self.act({"action": "script_run_start", "spec": self.spec("step_half"), "confirmed": "yes"}).code == 400
        r = self.act({"action": "script_run_start", "spec": self.spec("step_half"), "confirmed": True, "expect_digest": self.digest(self.spec("step_half"))})
        assert r.code == 200
        st = self.sr_state()
        assert st["moves"] is True and "--execute" in st["argv"] and st["real"] is False
        assert self.act({"action": "script_run_start", "spec": self.spec()}).code == 409          # one at a time
        self.act({"action": "script_run_stop"})
        self.wait(lambda: self.sr_state()["state"] == "finished", what="finish")

    def test_a_run_that_moves_ends_when_the_controlling_page_stops_polling(self):
        self.status()
        self.sr.heartbeat_silence_s = 0.6
        assert self.act({"action": "script_run_start", "spec": self.spec("cont_half"), "confirmed": True, "expect_digest": self.digest(self.spec("cont_half"))}).code == 200
        # the controlling page polls: the run goes on
        end = time.monotonic() + 1.2
        while time.monotonic() < end:
            self.status()
            time.sleep(0.15)
        assert self.sr_state()["state"] == "running"
        # the page goes silent: Ctrl+C and the reason is recorded
        st = self.wait(lambda: (lambda s: s if s["state"] == "finished" else None)(self.sr.status(0)), 10, "the heartbeat stop")      # read the runner itself: a page poll would be a heartbeat
        assert st["stop_requested"]["why"] == "heartbeat" and "stopped answering" in st["ended_by"]

    def test_the_server_must_be_ready_and_be_this_model(self):
        self.status()
        self.server = {"state": "idle"}
        r = self.act({"action": "script_run_start", "spec": self.spec()})
        assert r.code == 409 and "no inference server is ready" in self.j(r)["message"]
        self.server = {"state": "ready", "model": "other", "port": 5599, "identity": {"checkpoint": "/c/checkpoint-9"}}
        r = self.act({"action": "script_run_start", "spec": self.spec()})
        assert r.code == 409 and "checkpoint /c/checkpoint-9" in self.j(r)["message"]

    def test_the_top_bar_software_stop_ends_a_script_run_and_the_summary_shows_it(self):
        self.status()
        self.act({"action": "script_run_start", "spec": self.spec()})
        self.wait(lambda: self.sr_state()["out"]["to"] > 0, what="output")
        s = self.j(self.fetch("/api/jobs", headers=self.hdr()))["robot"]["script_run"]
        assert s.pop("run_id") and s == {"target": "mock", "mode": "test", "moves": False, "model": WP, "real": False}
        r = self.j(self.fetch("/api/robot/stop", method="POST", body="{}", headers=self.hdr()))
        assert r["ok"] and r["script_run_signalled"] is True and r["job_signalled"] is True
        st = self.wait(lambda: (lambda s: s if s["state"] == "finished" else None)(self.sr_state()), what="finish")
        assert st["stop_requested"]["why"] == "software_stop" and "Software stop" in st["ended_by"]
        assert self.j(self.fetch("/api/jobs", headers=self.hdr()))["robot"]["script_run"] is None
        r = self.j(self.fetch("/api/robot/stop", method="POST", body="{}", headers=self.hdr()))
        assert "script_run_signalled" not in r

    def test_a_script_run_and_a_hub_robot_job_exclude_each_other(self):
        self.status()
        spec = {"dataset_id": "ds_clean", "episode": 0, "target": "mock", "arm": "arm_right", "signal": "state", "speed": 1.0}
        self.act({"action": "script_run_start", "spec": self.spec()})
        for action in ({"action": "plan", "spec": spec}, {"action": "start", "spec": spec}):
            r = self.act(action)
            assert r.code == 409 and "script run is active" in self.j(r)["message"], action
        r = self.act({"action": "stop_stack", "target": "mock"})
        assert r.code == 409 and "script run" in self.j(r)["message"]
        self.act({"action": "script_run_stop"})
        self.wait(lambda: self.sr_state()["state"] == "finished", what="finish")
        # the reverse: a running hub job blocks the script run
        self.manager = self.ctx.robot
        self.manager.job = lambda: {"state": "replaying", "target": "mock"}
        r = self.act({"action": "script_run_start", "spec": self.spec()})
        assert r.code == 409 and "hub robot job" in self.j(r)["message"]
        d = self.act({"action": "script_run_preview", "spec": self.spec()})
        assert self.j(d)["ok"] is False

    def test_the_model_server_cannot_be_unloaded_while_a_script_run_uses_it(self):
        self.status()
        assert self.ctx.models.busy() is False
        self.act({"action": "script_run_start", "spec": self.spec()})
        self.wait(lambda: self.sr_state()["out"]["to"] > 0, what="output")
        assert self.ctx.models.busy() is True
        self.act({"action": "script_run_stop"})
        self.wait(lambda: self.sr_state()["state"] == "finished", what="finish")
        assert self.ctx.models.busy() is False


class TestMedia(Base):
    def media(self, **q):
        qs = "&".join(f"{k}={v}" for k, v in q.items())
        return self.fetch("/media/script_run?" + qs, headers={"Cookie": "vla_media=sec"})

    def test_snapshots_the_guide_and_the_reference_photos_are_served_read_only_from_the_profile(self):
        self.status()
        self.act({"action": "script_run_start", "spec": self.spec()})
        self.wait(lambda: len(self.sr_state().get("snap") or []) == 2, what="both snapshots written")     # not just "some output": the first line comes before the images
        st = self.sr_state()
        self.act({"action": "script_run_stop"})
        self.wait(lambda: self.sr_state()["state"] == "finished", what="finish")
        assert self.fetch("/media/script_run?what=snap").code == 401
        r = self.media(what="snap", run=st["run_id"], name="head.png")
        assert r.code == 200 and r.headers["Content-Type"] == "image/png" and r.body.startswith(b"\x89PNG")
        assert self.media(what="ref", model=WP, name="train_head_start.jpg").code == 200
        g = self.media(what="guide", model=WP)
        assert g.code == 200 and g.headers["Content-Security-Policy"] == "sandbox" and b"guide" in g.body
        c = self.media(what="console", run=st["run_id"])
        assert c.code == 200 and c.headers["Content-Type"].startswith("text/plain") and b"[fake_infer]" in c.body
        for q in (dict(what="snap", run="../x", name="head.png"), dict(what="snap", run=st["run_id"], name="..%2F..%2Fx.png"), dict(what="ref", model=WP, name="train_wrist_right_start.jpg"),
                  dict(what="ref", model=WP, name="..%2Fsecret.jpg"), dict(what="guide", model="nope"), dict(what="path", run=st["run_id"]), dict(what="snap", run=st["run_id"], name="other.png")):
            assert self.media(**q).code in (404, 400), q
        assert self.fetch("/media/script_run", headers={"Cookie": "vla_media=sec"}).code == 400


# ------------------------------------------------------------------------------------------------------- a real hub that is killed
def _http(url, token, method="GET", body=None, page=None):
    h = {"X-Token": token}
    if page:
        h["X-Page-Id"] = page
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


CLIENT_PY = os.path.expanduser("~/venvs/gr00t_client/bin/python")


@pytest.mark.skipif(not os.path.isfile(CLIENT_PY), reason="the client venv (the stub policy server's python) is not installed")
@pytest.mark.parametrize("how", ["sigkill", "sigterm"])
def test_the_script_gets_ctrl_c_when_the_real_hub_process_is_killed_or_stopped(tmp_path, how):
    """A hub process is started on a free port with a temporary store, a FAKE script and the stub policy server (loaded through the hub:
    no GPU, no port 5555); the script is started through the API; the hub is killed (SIGKILL: PR_SET_PDEATHSIG) or stopped (SIGTERM: the
    shutdown step) and the script must have received SIGINT and be gone.  Only the PIDs this test started are signalled."""
    mark = tmp_path / "mark"
    pf = profiles_file(tmp_path)
    targets = yaml.safe_load(T.DEFAULT_CONFIG.read_text())
    targets["targets"]["mock"]["ros_domain_id"] = 188          # never the operator's mock domain, never 11 / 15 ...
    targets["targets"]["mock"]["allow_motion"] = False         # ... and no target agent (a ROS node) is started by the status poll: no ROS at all in this test
    targets["targets"]["mock"].pop("stack_launch", None)
    tf = tmp_path / "targets.yaml"
    tf.write_text(yaml.safe_dump(targets))
    world = build_world(tmp_path / "world")
    wc = world.config()
    from fixtures import make_groot_checkpoint
    make_groot_checkpoint(Path(wc.groot_home), WP, step=6000, eef=True)
    cfg = tmp_path / "hub.yaml"
    cfg.write_text(yaml.safe_dump({"drive_root": wc.drive_root, "datasets_roots": wc.datasets_roots, "turbovla_home": wc.turbovla_home, "groot_home": wc.groot_home,
                                   "rollout_runs_dirs": wc.rollout_runs_dirs, "real_infer_log_globs": wc.real_infer_log_globs, "repo_root": str(HUB.parents[1]),
                                   "store_dir": str(tmp_path / "store"), "targets_config": str(tf), "script_runs_config": str(pf), "cut_ui_url_file": ""}))
    port = free_port()
    env = dict(os.environ, ROS_DOMAIN_ID="188", ROS_LOCALHOST_ONLY="1", AMENT_PREFIX_PATH="/fake/ros", FAKE_MARK_DIR=str(mark), PYTHONPATH=str(HUB),
               VLA_HUB_URL_FILE=str(tmp_path / "hub_url"))          # a test hub must never replace or remove the operator's ~/.cache/vla_hub/url
    env.pop("ROS_DISCOVERY_SERVER", None)
    hub = subprocess.Popen([sys.executable, "-m", "vla_hub", "--port", str(port), "--config", str(cfg), "--no-open"], cwd=str(HUB), env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    script_pid = stub_pid = None
    try:
        url = None
        end = time.monotonic() + 30
        while time.monotonic() < end and url is None:
            line = hub.stdout.readline()
            if "token=" in line:
                url = line.strip().split()[-1]
            if not line and hub.poll() is not None:
                raise AssertionError("the hub exited before it printed its URL")
        assert url, "no token URL printed"
        token = url.split("token=")[1]
        base = f"http://127.0.0.1:{port}"
        _, p = _http(base + "/api/robot/page", token, "POST", {})
        page = p["page_id"]
        st, d = _http(base + "/api/robot", token, page=page)
        assert st == 200 and d["script_run"]["available"] is True, d.get("script_run")
        st, d = _http(base + "/api/action", token, "POST", {"action": "load_model", "model": WP, "stub": True})
        if st == 409 and "was not started by this hub" in str(d.get("message")):
            pytest.skip("a real model server (unit groot-server) is loaded on this machine: the test hub rightly refuses to load its stub next to it")
        assert st == 200, d
        end = time.monotonic() + 40
        while time.monotonic() < end:
            _, ms = _http(base + "/api/model_server", token)
            if ms.get("state") == "ready":
                break
            time.sleep(0.3)
        stub_pid = ms.get("pid")
        assert ms.get("state") == "ready" and ms["port"] != 5555, ms
        st, d = _http(base + "/api/robot/action", token, "POST", {"action": "script_run_start", "spec": {"model_id": WP, "target": "mock", "mode": "test"}}, page)
        assert st == 200, d
        script_pid = d["pid"]
        end = time.monotonic() + 8
        while time.monotonic() < end and not (mark / "argv.json").exists():
            time.sleep(0.05)
        assert (mark / "argv.json").exists()
        argv = json.loads((mark / "argv.json").read_text())
        assert argv[argv.index("--port") + 1] == str(ms["port"])                         # the hub's model server port, not 5555
        assert json.loads((mark / "env.json").read_text()) == {"ROS_DOMAIN_ID": "188", "ROS_LOCALHOST_ONLY": "1"}
        assert os.getpgid(script_pid) == script_pid != os.getpgid(hub.pid)
        if how == "sigkill":
            os.kill(hub.pid, signal.SIGKILL)                                              # no handler, no cleanup
        else:
            os.kill(hub.pid, signal.SIGTERM)                                              # the clean shutdown path
        hub.wait(60)
        end = time.monotonic() + 10
        while time.monotonic() < end and not (mark / "int_received").exists():
            time.sleep(0.05)
        assert (mark / "int_received").exists(), "the script did not receive SIGINT when the hub ended"
        end = time.monotonic() + 8
        while time.monotonic() < end and not _zombie(script_pid):
            time.sleep(0.05)
        assert _zombie(script_pid), "the script is still alive"
    finally:
        for pid in (script_pid, hub.pid):
            if pid:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        hub.wait(10)
        if stub_pid:                                               # the stub server this test's hub loaded (its own session, pgid == pid): only that recorded group
            try:
                os.killpg(stub_pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


SUPERVISOR = r"""
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
from vla_hub.robot import script_run as S, targets as T
tg = T.load_targets(T.DEFAULT_CONFIG)
prof = S.load_profiles(sys.argv[2])
models = [{"id": "wp_by_rounds_v21_eef", "arm": "right", "inference_profiles": [{"kind": "rollout_config", "name": "x", "file": sys.argv[3]}]}]
srv = lambda: {"state": "ready", "model": "wp_by_rounds_v21_eef", "port": 5599, "identity": {}}
r = S.ScriptRunner(prof, sys.argv[4], tg, lambda: models, srv, base_env={"PATH": os.environ["PATH"], "AMENT_PREFIX_PATH": "x", "FAKE_MARK_DIR": sys.argv[5]})
out = r.start({"model_id": "wp_by_rounds_v21_eef", "target": "mock", "mode": "test"})
print(json.dumps({"pid": out["pid"], "run_dir": out["run_dir"]}), flush=True)
if sys.argv[6] == "shutdown":
    time.sleep(1.0)
    print(json.dumps(r.shutdown(5.0)), flush=True)
else:
    time.sleep(60)
"""


@pytest.mark.parametrize("how", ["sigkill", "shutdown"])
def test_the_script_never_outlives_its_supervisor(tmp_path, how):
    """The supervisor process (the same ScriptRunner spawn code as the hub) is killed with SIGKILL: the kernel sends the script SIGINT
    (PR_SET_PDEATHSIG, tied to the long-lived spawner thread).  A clean shutdown() sends Ctrl+C itself.  Only PIDs started here are signalled."""
    mark = tmp_path / "mark"
    pf = profiles_file(tmp_path)
    sup = subprocess.Popen([sys.executable, "-c", SUPERVISOR, str(HUB), str(pf), str(GROOT / "rollout_config_right_wp_by_rounds_eef.yaml"), str(tmp_path / "store"),
                            str(mark), "shutdown" if how == "shutdown" else "wait"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                           env=dict(os.environ, ROS_DOMAIN_ID="188", ROS_LOCALHOST_ONLY="1"))
    script_pid = None
    try:
        info = json.loads(sup.stdout.readline())
        script_pid = info["pid"]
        end = time.monotonic() + 8
        while time.monotonic() < end and not (mark / "argv.json").exists():
            time.sleep(0.05)
        assert (mark / "argv.json").exists()
        assert os.getpgid(script_pid) == script_pid != os.getpgid(sup.pid)                  # its own group
        if how == "shutdown":
            line = sup.stdout.readline()
            assert json.loads(line) == {"left": False}
            sup.wait(10)
        else:
            sup.kill()                                                                      # SIGKILL: no handler, no cleanup
            sup.wait(10)
        end = time.monotonic() + 8
        while time.monotonic() < end and not (mark / "int_received").exists():
            time.sleep(0.05)
        assert (mark / "int_received").exists(), "the script did not receive SIGINT when its supervisor ended"
        end = time.monotonic() + 8
        while time.monotonic() < end and os.path.exists(f"/proc/{script_pid}") and not _zombie(script_pid):
            time.sleep(0.05)
        assert not os.path.exists(f"/proc/{script_pid}") or _zombie(script_pid)
    finally:
        for pid in (script_pid, sup.pid):
            if pid:
                try:
                    os.kill(pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass


def _zombie(pid):
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True
