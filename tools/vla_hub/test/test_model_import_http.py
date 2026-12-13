"""Add a model through the HTTP API: a test hub with a temporary groot_home, store and inbox folder, synthetic archives (the real ones are 12 GB and
are never read), the real extraction child, the real RobotApi / ScriptRunner (no ROS, nothing is started)."""
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip("tornado")
from tornado.testing import AsyncHTTPTestCase  # noqa: E402

from fixtures import build_world, make_v3_dataset  # noqa: E402
from import_fixtures import conf_dict, install_checkpoint, make_archive  # noqa: E402
from vla_hub import model_import as mi  # noqa: E402
from vla_hub.auth import Auth  # noqa: E402
from vla_hub.catalog import Catalog  # noqa: E402
from vla_hub.jobs import JobRegistry  # noqa: E402
from vla_hub.robot import manager as M  # noqa: E402
from vla_hub.robot import targets as T  # noqa: E402
from vla_hub.server import Context, make_app  # noqa: E402

TOKEN = "t-import-123"
HUB = Path(__file__).resolve().parents[1]
GROOT = HUB.parent / "groot_inference"
TPL = "tplEef"
TPL_INSTRUCTION = "open the front flap of the box"


class Base(AsyncHTTPTestCase):
    def get_app(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.w = w = build_world(tmp)
        self.inbox = tmp / "inbox"
        self.inbox.mkdir()
        # the template model: an EEF checkpoint with a real, complete rollout config (a copy of the real one), linked through the seed; a script-run profile
        install_checkpoint(w.groot, TPL)
        cfg = yaml.safe_load((GROOT / "rollout_config_right_mocap_eef_clean.yaml").read_text())
        cfg["instruction"] = TPL_INSTRUCTION
        (w.repo / "tools" / "groot_inference" / "rollout_config_tpl.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        seed = yaml.safe_load(w.seed.read_text())
        seed["links"]["rollout_config_models"]["rollout_config_tpl.yaml"] = TPL
        w.seed.write_text(yaml.safe_dump(seed))
        sr = yaml.safe_load((HUB / "config" / "script_runs.yaml").read_text())
        sr["models"] = {TPL: {"args": ["--model-type", "clean", "--instruction", TPL_INSTRUCTION, "--max-steps", "3500"], "flaps": False}}
        (tmp / "script_runs.yaml").write_text(yaml.safe_dump(sr))
        c = w.config(model_inbox_dirs=[str(self.inbox)], script_runs_config=str(tmp / "script_runs.yaml"))
        self.catalog = Catalog(c)
        self.jobs = JobRegistry()
        self.free = 10 ** 12
        self.imports = mi.ModelImports(self.catalog, self.jobs, free_space=lambda p: self.free, child_env={})
        self.auth = Auth(self.get_http_port(), token=TOKEN, media_secret="sec")
        self.ctx = Context(self.catalog, self.auth, jobs=self.jobs, model_imports=self.imports, display_check=lambda: True,
                           robot_factory=lambda cat: M.RobotManager(T.DEFAULT_CONFIG, cat.store.runs_dir), ros_check=lambda: (True, None))
        static = tmp / "static"
        static.mkdir()
        (static / "index.html").write_text("<html></html>")
        self.ck = w.groot / "checkpoints"
        self.store = Path(c.store_dir)
        return make_app(self.ctx, str(static))

    def tearDown(self):
        try:
            self.ctx.jobs.shutdown(1.0)
            self.ctx.shutdown_robot()
        finally:
            self.ctx.shutdown_pools()
            self._tmp.cleanup()
            super().tearDown()

    # -- http
    def hdr(self, **kw):
        return {"X-Token": TOKEN, **kw}

    def get(self, path):
        return self.fetch(path, headers=self.hdr())

    def act(self, body):
        return self.fetch("/api/action", method="POST", body=json.dumps(body), headers=self.hdr())

    @staticmethod
    def j(r):
        return json.loads(r.body)

    def status(self):
        r = self.get("/api/model_imports")
        assert r.code == 200, r.body
        return self.j(r)

    def wait(self, fn, timeout=30.0, what="condition"):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            v = fn()
            if v:
                return v
            time.sleep(0.05)
        raise AssertionError("timeout: " + what)

    def inspect(self, name, inbox=0):
        r = self.act({"action": "inspect_model_archive", "inbox": inbox, "name": name})
        assert r.code == 200, r.body
        st = self.wait(lambda: (lambda s: s if s["inspect"]["state"] in ("done", "failed") else None)(self.status()), what="inspect")
        assert st["inspect"]["state"] == "done", st["inspect"]
        return st["inspect"]["result"]

    def do_import(self, name, mid, runs_like=TPL, instruction="", inbox=0):
        return self.act({"action": "import_model", "inbox": inbox, "name": name, "id": mid, "runs_like": runs_like, "instruction": instruction})

    def wait_job(self, timeout=40.0):
        return self.wait(lambda: (lambda j: j if j and j["state"] != "running" else None)(self.status()["job"]), timeout, "import job")

    def model(self, mid):
        return next((m for m in self.j(self.get("/api/models")) if m["id"] == mid), None)

    def archive(self, name="new_model.tar", **kw):
        return make_archive(self.inbox / name, **kw)

    def leftovers(self):
        return sorted(n for n in os.listdir(self.ck) if n.startswith(".import-"))


class TestFlow(Base):
    def test_listing_inspect_import_progress_and_everything_that_follows(self):
        st = self.status()
        assert st["inboxes"] == [{"index": 0, "dir": str(self.inbox), "exists": True, "files": []}] and st["job"] is None and st["leftovers"] == []
        assert st["inspect"]["state"] == "idle" and st["models_folder"] == str(self.ck)
        self.archive("new_model.tar", top="whatever", step=6000)
        assert [f["name"] for f in self.status()["inboxes"][0]["files"]] == ["new_model.tar"]
        res = self.inspect("new_model.tar")
        assert res["ok"] and res["suggested_id"] == "new_model" and res["variant"] == "eef" and res["arm"] == "right"
        assert [t["id"] for t in res["templates"]] == [TPL] and res["templates"][0]["same_delta"] and res["templates"][0]["has_script_profile"] is True
        assert res["templates"][0]["instruction"] == TPL_INSTRUCTION and res["nearest"] is None
        assert res["needed_bytes"] == res["total_bytes"] + 2 * 1024 ** 3 and res["free_bytes"] == self.free
        assert not any(k.startswith("_") for k in res)
        # import
        r = self.do_import("new_model.tar", "new_model", TPL, "open the back flap of the box")
        assert r.code == 200, r.body
        job = self.wait_job()
        assert job["state"] == "done", job
        assert job["progress"]["percent"] == 100.0 and "run settings copied from " + TPL in job["message"]
        assert self.leftovers() == [] and not [n for n in os.listdir(self.ck) if n.startswith(".")]
        d = self.ck / "new_model" / "checkpoint-6000"
        assert (d / "config.json").is_file() and (d / "experiment_cfg" / "conf.yaml").is_file() and (d / "statistics.json").is_file()
        assert not (self.ck / "new_model" / "gr00t_real_infer.py").exists()                       # nothing outside the checkpoint folder
        # the model is listed with its rollout config linked, marked as made by the page
        m = self.model("new_model")
        assert m is not None and m["variant"] == "eef" and m["arm"] == "right" and m["action_delta_indices"] == list(range(0, 32, 2))
        rc = [p for p in m["inference_profiles"] if p["kind"] == "rollout_config"]
        assert [p["name"] for p in rc] == ["rollout_config_new_model.yaml"] and rc[0]["match"] == "import" and rc[0]["imported"] is True
        assert rc[0]["instruction"] == "open the back flap of the box" and rc[0]["file"] == str(self.store / "rollout_configs" / "rollout_config_new_model.yaml")
        assert m["imported"]["runs_like"] == TPL and m["imported"]["archive"]["name"] == "new_model.tar"
        assert "Added from new_model.tar" in m["notes"] and f"run settings copied from {TPL}" in m["notes"]
        assert self.model(TPL)["inference_profiles"][0]["match"] == "seed"
        # files in the store
        im = yaml.safe_load((self.store / "imported_models.yaml").read_text())["models"]["new_model"]
        assert im["rollout_config"] == "rollout_config_new_model.yaml" and im["runs_like"] == TPL and im["script"] == {
            "args": ["--model-type", "clean", "--instruction", "open the back flap of the box", "--max-steps", "3500"], "flaps": False, "script": "nov09"}
        gen = yaml.safe_load((self.store / "rollout_configs" / "rollout_config_new_model.yaml").read_text())
        assert gen["training_range"] == mi.training_range(json.loads((d / "statistics.json").read_text()), "single_arm")
        assert sorted(os.listdir(self.store / "model_imports" / "new_model" / "files")) == ["gr00t_real_infer.py", "inference_instruction.txt"]
        assert not [n for n in os.listdir(self.store / "model_imports") if n.startswith(".")]
        # the generated config loads like the template's except the range and the instruction
        from vla_hub.robot import policy_core as PC
        a, b = PC.load_policy_config(self.w.repo / "tools" / "groot_inference" / "rollout_config_tpl.yaml"), PC.load_policy_config(gen_path := self.store / "rollout_configs" / "rollout_config_new_model.yaml")
        skip = ("training_range", "instruction", "_path")
        assert {k: v for k, v in a.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip} and b["_path"] == str(gen_path)
        # a model run of it works exactly like one of a seed-linked model: the limits, and the manager takes the store folder
        r = self.fetch("/api/robot/action", method="POST", headers=self.hdr(**{"X-Page-Id": self.ctx.pages.issue()}),
                       body=json.dumps({"action": "policy_limits", "spec": {"model_id": "new_model", "rollout_config": "rollout_config_new_model.yaml", "mode": "observe"}}))
        assert r.code == 200 and self.j(r)["instruction"] == "open the back flap of the box" and self.j(r)["variant"] == "eef", r.body
        mgr = self.ctx.robot
        ds = make_v3_dataset(self.w.datasets, "dsx", n_states=14)
        spec = {"target": "mock", "arm": "arm_right", "mode": "observe", "model": {"id": "new_model", "backend": "groot"}, "rollout_config": {"name": "x", "path": str(gen_path)},
                "server": {"host": "127.0.0.1", "port": 5612}, "source": {"dataset_id": "dsx", "path": str(ds), "episode": 0}, "limits": {}}
        tg, argv, slots, _ = mgr._policy_args(spec)
        assert str(gen_path) in argv and {s[0] for s in slots} == {"head", "wrist_right"}
        # ... but a rollout_config*.yaml anywhere else is still refused
        stray = self.store / "stray" / "rollout_config_x.yaml"
        stray.parent.mkdir()
        shutil.copy(gen_path, stray)
        with pytest.raises(M.ManagerRefused):
            mgr._policy_args({**spec, "rollout_config": {"name": "x", "path": str(stray)}})
        # the script-run preview knows the model, with the copied arguments and the typed instruction
        r = self.fetch("/api/robot/action", method="POST", headers=self.hdr(**{"X-Page-Id": self.ctx.pages.issue()}),
                       body=json.dumps({"action": "script_run_preview", "spec": {"model_id": "new_model", "target": "mock", "mode": "test"}}))
        assert r.code == 200, r.body
        pv = self.j(r)
        assert pv["model_id"] == "new_model" and pv["profile"]["flaps"] is False
        a = pv["argv"]
        assert a[a.index("--model-type") + 1] == "clean" and a[a.index("--instruction") + 1] == "open the back flap of the box" and a[a.index("--max-steps") + 1] == "3500"
        assert not any(c["id"] == "cameras" and not c["ok"] for c in pv["checks"])
        # a second import of the same name is refused; nothing changes
        r = self.do_import("new_model.tar", "new_model", TPL, "")
        assert r.code == 409 and "already exists" in self.j(r)["message"]
        assert self.status()["job"]["state"] == "done" and (self.ck / "new_model" / "checkpoint-6000" / "config.json").is_file()
        # no restart was needed and the old model's own settings are untouched
        assert self.model(TPL)["inference_profiles"][0]["name"] == "rollout_config_tpl.yaml"

    def test_an_unknown_kind_is_listed_and_says_what_is_missing(self):
        conf = conf_dict(state=("eef_9d", "goal_onehot", "single_arm"))
        self.archive("goal.tar", conf=conf)
        res = self.inspect("goal.tar")
        assert res["ok"] and res["templates"] == [] and res["nearest"]["model"] == TPL and res["nearest"]["differences"] == ["takes an extra input: goal_onehot"]
        assert self.do_import("goal.tar", "goal_model", TPL, "").code == 409                     # a different kind's settings are never copied
        assert self.do_import("goal.tar", "goal_model", "", "x").code == 400                    # an instruction needs 'runs like'
        r = self.do_import("goal.tar", "goal_model", "", "")
        assert r.code == 200, r.body
        assert self.wait_job()["state"] == "done"
        m = self.model("goal_model")
        assert m is not None and m["inference_profiles"] == [] and "no run settings yet" in m["notes"]
        im = yaml.safe_load((self.store / "imported_models.yaml").read_text())["models"]["goal_model"]
        assert im["rollout_config"] is None and im["script"] is None and im["runs_like"] is None
        assert not (self.store / "rollout_configs").exists() or not os.listdir(self.store / "rollout_configs")
        # it now shows under "already on the drive, without run settings", with the nearest kind explained
        w = [x for x in self.status()["without_settings"] if x["id"] == "goal_model"][0]
        assert w["templates"] == [] and w["nearest"]["differences"] == ["takes an extra input: goal_onehot"] and w["imported"] is True

    def test_refusals_before_anything_is_written(self):
        self.archive("a.tar")
        before = sorted(os.listdir(self.ck))
        for body, code in (
                ({"action": "import_model", "inbox": 0, "name": "a.tar", "id": "bad id", "runs_like": "", "instruction": ""}, 400),
                ({"action": "import_model", "inbox": 0, "name": "a.tar", "id": "modelX", "runs_like": "", "instruction": ""}, 409),
                ({"action": "import_model", "inbox": 0, "name": "a.tar", "id": "okid", "runs_like": "nope", "instruction": ""}, 409),
                ({"action": "import_model", "inbox": 0, "name": "a.tar", "id": "okid", "runs_like": TPL, "instruction": "-rf"}, 400),
                ({"action": "import_model", "inbox": 0, "name": "a.tar", "id": "okid", "runs_like": TPL, "instruction": "a\nb"}, 400),
                ({"action": "import_model", "inbox": 0, "name": "a.tar", "id": "okid", "runs_like": TPL, "instruction": "x" * 201}, 400),
                ({"action": "import_model", "inbox": 0, "name": "../x.tar", "id": "okid", "runs_like": "", "instruction": ""}, 400),
                ({"action": "import_model", "inbox": 0, "name": "/etc/passwd", "id": "okid", "runs_like": "", "instruction": ""}, 400),
                ({"action": "import_model", "inbox": 3, "name": "a.tar", "id": "okid", "runs_like": "", "instruction": ""}, 400),
                ({"action": "import_model", "inbox": 0, "name": "missing.tar", "id": "okid", "runs_like": "", "instruction": ""}, 404),
                ({"action": "inspect_model_archive", "inbox": 0, "name": "../a.tar"}, 400),
                ({"action": "inspect_model_archive", "inbox": 0, "name": "/etc/passwd"}, 400),
                ({"action": "inspect_model_archive", "inbox": 0, "name": "a.tar", "path": "/etc"}, 400),                  # unknown field
                ({"action": "import_model", "inbox": 0, "name": "a.tar", "id": "okid", "path": "/x"}, 400),
                ({"action": "setup_model_runs", "id": "modelX", "runs_like": TPL, "foo": 1}, 400),
                ({"action": "setup_model_runs", "id": "nope", "runs_like": TPL, "instruction": ""}, 404)):
            r = self.act(body)
            assert r.code == code, (body, r.code, r.body)
            assert self.j(r)["ok"] is False
        assert sorted(os.listdir(self.ck)) == before and self.status()["job"] is None

    def test_an_archive_that_cannot_be_imported_is_refused(self):
        self.archive("noskel.tar", no_checkpoint=True)
        r = self.act({"action": "inspect_model_archive", "inbox": 0, "name": "noskel.tar"})
        st = self.wait(lambda: (lambda s: s if s["inspect"]["state"] != "running" else None)(self.status()))
        assert st["inspect"]["result"]["ok"] is False and "no checkpoint folder" in " ".join(st["inspect"]["result"]["problems"])
        r = self.do_import("noskel.tar", "noskel", "")
        assert r.code == 409 and "cannot be imported" in self.j(r)["message"] and not (self.ck / "noskel").exists()

    def test_not_enough_free_space_is_refused_with_the_numbers(self):
        self.archive("a.tar")
        res = self.inspect("a.tar")
        self.free = res["total_bytes"] + 2 * 1024 ** 3 - 1
        r = self.do_import("a.tar", "poor")
        assert r.code == 409 and "not enough free space" in self.j(r)["message"] and "GB" in self.j(r)["message"]
        assert not (self.ck / "poor").exists() and self.leftovers() == []
        self.free = res["total_bytes"] + 2 * 1024 ** 3
        assert self.do_import("a.tar", "poor").code == 200
        assert self.wait_job()["state"] == "done"

    def test_cancel_in_the_middle_leaves_no_folder_and_no_temp_folder(self):
        self.archive("slow.tar", weights_bytes=2_600_000)
        self.imports.child_env = {"VLA_HUB_IMPORT_TEST_DELAY_S": "0.4"}
        assert self.do_import("slow.tar", "slow_one").code == 200
        job = self.wait(lambda: (lambda j: j if j and j["state"] == "running" and (j["progress"] or {}).get("done_bytes", 0) > 0 and os.path.isdir(j["params"]["tmp"]) else None)(self.status()["job"]),
                        what="progress")
        tmp = job["params"]["tmp"]
        assert os.path.basename(tmp).startswith(".import-slow_one-") and job["progress"]["done_bytes"] > 0 and job["progress"]["percent"] < 100 and not (self.ck / "slow_one").exists()
        assert self.status()["leftovers"] == [] and not any(".import-slow_one" in x for x in self.j(self.get("/api/overview"))["warnings"])      # the running copy is no leftover
        pre = sorted(os.listdir(self.ck))
        r = self.act({"action": "cancel_job", "kind": "model_import"})
        assert r.code == 200
        job = self.wait_job()
        assert job["state"] == "cancelled"
        assert not (self.ck / "slow_one").exists() and not os.path.exists(tmp) and self.leftovers() == []
        assert sorted(os.listdir(self.ck)) == [n for n in pre if n != os.path.basename(tmp)]            # everything that was there is still there
        assert self.model("slow_one") is None and not (self.store / "imported_models.yaml").exists()
        # the same name can be used again afterwards
        self.imports.child_env = {}
        assert self.do_import("slow.tar", "slow_one").code == 200
        assert self.wait_job()["state"] == "done" and (self.ck / "slow_one" / "checkpoint-6000" / "config.json").is_file()

    def test_same_archive_cannot_be_imported_twice_at_once(self):
        self.archive("slow.tar", weights_bytes=2_600_000)
        self.imports.child_env = {"VLA_HUB_IMPORT_TEST_DELAY_S": "0.3"}
        assert self.do_import("slow.tar", "first_one").code == 200
        r = self.do_import("slow.tar", "second_one")
        assert r.code == 409 and "being imported already" in self.j(r)["message"]
        self.act({"action": "cancel_job", "kind": "model_import"})
        self.wait_job()
        assert self.leftovers() == [] and not (self.ck / "second_one").exists()

    def test_a_failed_copy_removes_only_its_temp_folder_and_says_why(self):
        self.archive("a.tar")
        self.inspect("a.tar")
        (key,) = list(self.imports._cache)
        self.imports._cache[key] = {**self.imports._cache[key], "total_bytes": self.imports._cache[key]["total_bytes"] + 7}      # the child checks the totals again
        keep = sorted(os.listdir(self.ck))
        assert self.do_import("a.tar", "liar").code == 200
        job = self.wait_job()
        assert job["state"] == "failed" and "expected" in job["message"]
        assert self.leftovers() == [] and not (self.ck / "liar").exists() and self.model("liar") is None and sorted(os.listdir(self.ck)) == keep


class TestSetupOnly(Base):
    def test_a_model_put_on_the_drive_by_hand_gets_its_run_settings_by_one_call(self):
        install_checkpoint(self.w.groot, "by_hand")
        w = [x for x in self.status()["without_settings"] if x["id"] == "by_hand"][0]
        assert [t["id"] for t in w["templates"]] == [TPL] and w["imported"] is False
        assert self.model("by_hand")["inference_profiles"] == []
        r = self.act({"action": "setup_model_runs", "id": "by_hand", "runs_like": TPL, "instruction": "open the right flap of the box"})
        assert r.code == 200 and self.j(r)["ok"], r.body
        m = self.model("by_hand")
        rc = [p for p in m["inference_profiles"] if p["kind"] == "rollout_config"]
        assert [p["name"] for p in rc] == ["rollout_config_by_hand.yaml"] and rc[0]["instruction"] == "open the right flap of the box"
        assert "Run settings added on" in m["notes"] and f"copied from {TPL}" in m["notes"]
        assert all(x["id"] != "by_hand" for x in self.status()["without_settings"])
        assert (self.store / "rollout_configs" / "rollout_config_by_hand.yaml").is_file()
        im = yaml.safe_load((self.store / "imported_models.yaml").read_text())["models"]["by_hand"]
        assert im["archive"] is None and im["runs_like"] == TPL and im["script"]["args"][-2:] == ["--max-steps", "3500"]
        # run settings are never replaced; the model's folder is untouched
        r = self.act({"action": "setup_model_runs", "id": "by_hand", "runs_like": TPL, "instruction": ""})
        assert r.code == 409 and "already" in self.j(r)["message"]
        assert sorted(os.listdir(self.ck / "by_hand")) == ["checkpoint-6000"]

    def test_setup_refusals(self):
        install_checkpoint(self.w.groot, "other_kind", conf=conf_dict(state=("eef_9d", "goal_onehot", "single_arm")))
        install_checkpoint(self.w.groot, "no_stats", stats=None)
        for body, code in (({"action": "setup_model_runs", "id": "other_kind", "runs_like": TPL, "instruction": ""}, 409),
                           ({"action": "setup_model_runs", "id": "other_kind", "runs_like": "", "instruction": ""}, 400),
                           ({"action": "setup_model_runs", "id": "no_stats", "runs_like": TPL, "instruction": ""}, 409),
                           ({"action": "setup_model_runs", "id": TPL, "runs_like": TPL, "instruction": ""}, 409),
                           ({"action": "setup_model_runs", "id": "runA-10k", "runs_like": TPL, "instruction": ""}, 409),
                           ({"action": "setup_model_runs", "id": "no_stats", "runs_like": TPL, "instruction": "-x"}, 400)):
            r = self.act(body)
            assert r.code == code, (body, r.code, r.body)
        assert not (self.store / "imported_models.yaml").exists() and not (self.store / "rollout_configs").exists()
        by = {x["id"]: x for x in self.status()["without_settings"]}
        assert by["other_kind"]["nearest"]["differences"] == ["takes an extra input: goal_onehot"]

    def test_a_name_that_exists_in_the_repository_folder_is_refused(self):
        install_checkpoint(self.w.groot, "clash")
        (self.w.repo / "tools" / "groot_inference" / "rollout_config_clash.yaml").write_text("x: 1\n")
        r = self.act({"action": "setup_model_runs", "id": "clash", "runs_like": TPL, "instruction": ""})
        assert r.code == 409 and "tools/groot_inference" in self.j(r)["message"]


class TestOtherPages(Base):
    def test_an_invalid_imported_file_is_a_warning_and_the_other_pages_still_work(self):
        install_checkpoint(self.w.groot, "by_hand")
        assert self.act({"action": "setup_model_runs", "id": "by_hand", "runs_like": TPL, "instruction": ""}).code == 200
        assert self.model("by_hand")["inference_profiles"]
        (self.store / "imported_models.yaml").write_text("models:\n  by_hand: [oops\n")
        self.act({"action": "refresh"})
        for path in ("/api/overview", "/api/models", "/api/datasets", "/api/runs", "/api/reports", "/api/jobs", "/api/model_imports", f"/api/model?id={TPL}"):
            assert self.get(path).code == 200, path
        ov = self.j(self.get("/api/overview"))
        assert any("imported_models.yaml is not valid" in x for x in ov["warnings"])
        assert self.model("by_hand") is not None and self.model("by_hand")["inference_profiles"] == []       # its entries are ignored, the model stays listed
        assert self.model(TPL)["inference_profiles"][0]["name"] == "rollout_config_tpl.yaml"
        # a further import is refused (the file is never rewritten) until it is fixed
        self.archive("n.tar")
        r = self.do_import("n.tar", "n_model", TPL)
        assert r.code == 409 and "imported_models.yaml is not valid" in self.j(r)["message"] and not (self.ck / "n_model").exists() and self.status()["job"] is None
        assert self.act({"action": "setup_model_runs", "id": "by_hand", "runs_like": TPL, "instruction": ""}).code == 409
        assert (self.store / "imported_models.yaml").read_text().startswith("models:\n  by_hand: [oops")

    def test_leftover_import_folders_are_reported_never_listed_as_models_and_never_deleted(self):
        left = self.ck / ".import-old-20261101-000000"
        (left / "checkpoint-5").mkdir(parents=True)
        (left / "checkpoint-5" / "config.json").write_text("{}")
        assert self.status()["leftovers"] == [".import-old-20261101-000000"]
        assert all(m["id"] != ".import-old-20261101-000000" for m in self.j(self.get("/api/models")))
        ov = self.j(self.get("/api/overview"))
        assert any(".import-old-20261101-000000" in x for x in ov["warnings"])
        assert (left / "checkpoint-5" / "config.json").is_file()

    def test_token_is_required_and_post_origin_is_checked(self):
        assert self.fetch("/api/model_imports").code == 401
        r = self.fetch("/api/action", method="POST", body="{}", headers=self.hdr(Origin="http://evil.example"))
        assert r.code == 403
        r = self.fetch("/api/action", method="POST", body=json.dumps({"action": "import_model"}), headers=self.hdr())
        assert r.code == 400
