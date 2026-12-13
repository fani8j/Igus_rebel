"""Add a model for other kinds of model (ACT / LeRobot, DiT) through the HTTP API: a test hub with a temporary groot_home, models_home, store and inbox, small
synthetic archives, the real extraction child.  Also the image fit (set_model_image_fit)."""
import io
import json
import os
import tarfile
import zipfile

import pytest
import yaml

pytest.importorskip("tornado")

from import_fixtures import make_archive  # noqa: E402
from kind_fixtures import act_files, dit_files, write_tar, write_zip  # noqa: E402
from test_model_import_http import TPL, Base  # noqa: E402
from vla_hub import model_import as mi  # noqa: E402
from vla_hub.model_server import ModelServer  # noqa: E402

SENTENCE = "This kind of model runs from its own terminal script; the hub cannot run it yet."


class Other(Base):
    def setUp(self):
        super().setUp()
        self.mh = self.ck.parent.parent / "models_home"                 # a fake drive in the temporary folder
        self.catalog.cfg.models_home = str(self.mh)

    def import_other(self, name, mid, **kw):
        body = {"action": "import_model", "inbox": 0, "name": name, "id": mid, "runs_like": "", "instruction": ""}
        body.update(kw)
        return self.act(body)

    def leftovers_home(self):
        return sorted(n for n in os.listdir(self.mh) if n.startswith(".import-")) if self.mh.exists() else []


class TestAct(Other):
    def test_a_small_act_zip_end_to_end(self):
        write_zip(self.inbox / "thor_act.zip", act_files())
        assert [f["name"] for f in self.status()["inboxes"][0]["files"]] == ["thor_act.zip"]
        res = self.inspect("thor_act.zip")
        assert res["ok"] and res["kind"] == "lerobot" and res["policy_type"] == "act" and res["suggested_id"] == "thor_act"
        assert res["templates"] == [] and res["local_copy"] is None and res["target_folder"] == str(self.mh) and res["target_writable"] is True
        assert [f["name"] for f in res["model_folders"]] == ["model_040k", "model_100k"] and res["needed_bytes"] == res["total_bytes"] + 2 * 1024 ** 3
        assert not any(k.startswith("_") for k in res)
        # settings for another kind of model are refused before anything is written
        for kw in ({"runs_like": TPL}, {"instruction": "x"}, {"local_copy": "ssd"}, {"image_fit": "wide"}):
            assert self.import_other("thor_act.zip", "thor_act", **kw).code == 400, kw
        assert not self.mh.exists() or os.listdir(self.mh) == []
        r = self.import_other("thor_act.zip", "thor_act", image_fit="stretch")
        assert r.code == 200, r.body
        job = self.wait_job()
        assert job["state"] == "done" and job["progress"]["percent"] == 100.0 and SENTENCE[0].lower() + SENTENCE[1:] in job["message"]
        # the files are where the brief says; nothing else was created in the models folder or in the GROOT folder
        assert sorted(os.listdir(self.mh)) == ["thor_act"] and sorted(os.listdir(self.mh / "thor_act")) == ["model_040k", "model_100k"]
        assert (self.mh / "thor_act" / "model_100k" / "model.safetensors").read_bytes() == b"W" * 5000
        assert not (self.ck / "thor_act").exists() and self.leftovers() == [] and self.leftovers_home() == []
        # the yaml entry
        im = yaml.safe_load((self.store / "imported_models.yaml").read_text())["models"]["thor_act"]
        assert im["kind"] == "lerobot" and im["policy_type"] == "act" and im["image_fit"] == "stretch" and im["rollout_config"] is None and im["script"] is None
        assert im["info"]["state_size"] == 14 and [c["name"] for c in im["info"]["cameras"]] == ["head", "wrist_right", "knife_left"] and im["archive"]["name"] == "thor_act.zip"
        assert sorted(os.listdir(self.store / "model_imports" / "thor_act" / "files")) == ["README.txt", "model_info.json", "run_act_inference.py"]
        assert not (self.store / "rollout_configs").exists() or not os.listdir(self.store / "rollout_configs")
        # /api/models
        m = self.model("thor_act")
        assert m["backend"] == "lerobot" and m["policy_type"] == "act" and m["runnable"] is False and m["image_fit"] == "stretch" and m["image_fit_source"] == "import"
        assert [s["name"] for s in m["steps"]] == ["model_040k", "model_100k"] and all(s["size_bytes"] > 5000 for s in m["steps"]) and m["size_bytes"] == sum(s["size_bytes"] for s in m["steps"])
        assert m["info"]["chunk_size"] == 100 and m["info"]["fps"] == 30 and m["inference_profiles"] == [] and m["arm"] is None
        assert "Added from thor_act.zip" in m["notes"] and "terminal script" in m["notes"] and m["warnings"] == []
        # the detail has the extra files' text and an empty curve
        d = self.j(self.get("/api/model?id=thor_act"))
        assert {e["name"] for e in d["extra_files"]} == {"README.txt", "model_info.json", "run_act_inference.py"}
        assert next(e for e in d["extra_files"] if e["name"] == "README.txt")["text"].startswith("How to run this ACT model")
        assert d["training_curve"]["points"] == []
        # a GR00T model keeps its own listing: runnable is not put on it
        assert "runnable" not in self.model(TPL) or self.model(TPL)["runnable"] is not False
        # the model server refuses it with the sentence (also as a stub), and nothing is started
        for body in ({"action": "load_model", "model": "thor_act"}, {"action": "load_model", "model": "thor_act", "stub": True}):
            r = self.act(body)
            assert r.code == 400 and self.j(r)["message"] == SENTENCE, r.body
        # a model run needs a rollout config: refused, there is none
        r = self.fetch("/api/robot/action", method="POST", headers=self.hdr(**{"X-Page-Id": self.ctx.pages.issue()}),
                       body=json.dumps({"action": "policy_limits", "spec": {"model_id": "thor_act", "mode": "observe"}}))
        assert r.code >= 400
        # a second import of the same name is refused
        assert self.import_other("thor_act.zip", "thor_act").code == 409
        # models_home is not the GR00T folder: the page's "already on the drive" list ignores it
        assert all(x["id"] != "thor_act" for x in self.status()["without_settings"])

    def test_an_act_tar_and_a_dit_zip_and_the_image_fit_question_left_open(self):
        write_tar(self.inbox / "act.tar", act_files("top", steps=("m_one",), readme=False), gz=False)
        write_zip(self.inbox / "dit.zip", dit_files())
        assert self.import_other("act.tar", "act_tar").code == 200
        assert self.wait_job()["state"] == "done"
        m = self.model("act_tar")
        assert m["image_fit"] == "unknown" and m["image_fit_source"] is None                              # not asked, not guessed
        assert "image_fit" not in yaml.safe_load((self.store / "imported_models.yaml").read_text())["models"]["act_tar"]
        r = self.inspect("dit.zip")
        assert r["kind"] == "dit" and r["info"]["args"]["horizon"] == 16
        assert self.import_other("dit.zip", "dit_right", image_fit="crop").code == 200
        assert self.wait_job()["state"] == "done"
        m = self.model("dit_right")
        assert m["backend"] == "dit" and m["policy_type"] == "dit" and m["runnable"] is False and m["image_fit"] == "crop"
        assert sorted(os.listdir(self.mh / "dit_right" / "full")) == ["args.json", "assets", "ckpt_best.pt"] and (self.mh / "dit_right" / "full" / "assets" / "deploy_meta.json").is_file()
        assert m["train_dataset_name"] == "wp_fast_3cams" and m["train_dataset_id"] is None            # no catalog dataset has that id: plain text
        assert self.act({"action": "load_model", "model": "dit_right"}).code == 400

    def test_the_training_dataset_is_a_link_when_a_catalog_dataset_has_that_id(self):
        ids = {d["id"] for d in self.j(self.get("/api/datasets"))}
        files = act_files("t", steps=("m",), readme=False)
        name = sorted(ids)[0]
        tr = {"steps": 5, "batch_size": 2, "dataset": {"repo_id": "local/" + name.split("/")[-1], "root": "/x/y/" + name.split("/")[-1]}}
        files["t/m/train_config.json"] = json.dumps(tr).encode()
        write_zip(self.inbox / "a.zip", files)
        assert self.import_other("a.zip", "linked").code == 200
        assert self.wait_job()["state"] == "done"
        assert self.model("linked")["train_dataset_id"] == name

    def test_the_free_space_of_models_home_decides_not_the_groot_folder(self):
        write_zip(self.inbox / "a.zip", act_files())
        res = self.inspect("a.zip")
        self.free = res["total_bytes"] + 2 * 1024 ** 3 - 1
        r = self.import_other("a.zip", "poor")
        assert r.code == 409 and "not enough free space" in self.j(r)["message"] and not (self.mh / "poor").exists()
        assert self.status()["inspect"]["result"]["free_bytes"] == self.free
        self.free = res["total_bytes"] + 2 * 1024 ** 3
        assert self.import_other("a.zip", "poor").code == 200
        assert self.wait_job()["state"] == "done"

    def test_cancel_removes_only_the_temporary_folder_in_models_home(self):
        write_zip(self.inbox / "slow.zip", act_files("t", steps=("m",), weights=b"W" * 2_600_000, readme=False))
        self.imports.child_env = {"VLA_HUB_IMPORT_TEST_DELAY_S": "0.4"}
        assert self.import_other("slow.zip", "slow_act").code == 200
        job = self.wait(lambda: (lambda j: j if j and j["state"] == "running" and (j["progress"] or {}).get("done_bytes", 0) > 0 and os.path.isdir(j["params"]["tmp"]) else None)(self.status()["job"]),
                        what="progress")
        tmp = job["params"]["tmp"]
        assert os.path.dirname(tmp) == str(self.mh) and os.path.basename(tmp).startswith(".import-slow_act-") and self.status()["leftovers"] == []
        assert self.act({"action": "cancel_job", "kind": "model_import"}).code == 200
        assert self.wait_job()["state"] == "cancelled"
        assert not os.path.exists(tmp) and not (self.mh / "slow_act").exists() and self.model("slow_act") is None and not (self.store / "imported_models.yaml").exists()

    def test_a_leftover_temporary_folder_in_models_home_is_reported_never_deleted(self):
        (self.mh / ".import-crashed-1").mkdir(parents=True)
        assert self.status()["leftovers"] == [".import-crashed-1"]
        assert any(".import-crashed-1" in w for w in self.j(self.get("/api/overview"))["warnings"])
        assert (self.mh / ".import-crashed-1").is_dir()

    def test_a_groot_zip_is_imported_like_a_groot_tar(self):
        p = make_archive(self.inbox / "src.tar", top="whatever", step=6000)
        with tarfile.open(p) as tf, zipfile.ZipFile(self.inbox / "new_model.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            for m in tf:
                if m.isreg():
                    zf.writestr(m.name, tf.extractfile(m).read())
        p.unlink()
        res = self.inspect("new_model.zip")
        assert res["ok"] and res["kind"] == "groot" and [t["id"] for t in res["templates"]] == [TPL]
        assert self.do_import("new_model.zip", "new_zip", TPL, "", ).code == 200
        job = self.wait_job()
        assert job["state"] == "done", job
        assert (self.ck / "new_zip" / "checkpoint-6000" / "config.json").is_file() and not (self.mh / "new_zip").exists()
        m = self.model("new_zip")
        assert m["backend"] == "groot" and [p["name"] for p in m["inference_profiles"]] == ["rollout_config_new_zip.yaml"]

    def test_the_groot_import_stores_the_answer_about_the_images_too(self):
        make_archive(self.inbox / "g.tar")
        r = self.act({"action": "import_model", "inbox": 0, "name": "g.tar", "id": "g_model", "runs_like": TPL, "instruction": "", "image_fit": "crop"})
        assert r.code == 200, r.body
        assert self.wait_job()["state"] == "done"
        assert self.model("g_model")["image_fit"] == "crop"
        assert yaml.safe_load((self.store / "imported_models.yaml").read_text())["models"]["g_model"]["image_fit"] == "crop"

    def test_a_mixed_archive_and_an_unknown_one_cannot_be_imported(self):
        write_zip(self.inbox / "mixed.zip", {**act_files(), **dit_files(top="other")})
        write_zip(self.inbox / "odd.zip", {"x/readme.txt": b"nothing"})
        assert self.inspect("mixed.zip")["ok"] is False
        r = self.import_other("mixed.zip", "mixed")
        assert r.code == 409 and "different kinds" in self.j(r)["message"]
        res = self.inspect("odd.zip")
        assert res["ok"] is False and "DiT" in " ".join(res["problems"])
        assert not self.mh.exists() or os.listdir(self.mh) == []


class TestImageFit(Other):
    def test_set_model_image_fit_for_every_kind_of_model(self):
        assert self.model(TPL)["image_fit"] == "unknown" and self.model(TPL)["image_fit_source"] is None
        for fit in ("crop", "stretch", "unknown"):
            r = self.act({"action": "set_model_image_fit", "model_id": TPL, "value": fit})
            assert r.code == 200 and self.j(r)["value"] == fit, r.body
            assert self.model(TPL)["image_fit"] == fit
        assert self.model(TPL)["image_fit_source"] == "page"
        assert yaml.safe_load((self.store / "model_image_fit.yaml").read_text()) == {"models": {TPL: "unknown"}}
        assert not [n for n in os.listdir(self.store) if n.endswith(".tmp")]                     # written atomically
        # the page's value wins over the import form's
        write_zip(self.inbox / "a.zip", act_files("t", steps=("m",), readme=False))
        assert self.import_other("a.zip", "fitted", image_fit="crop").code == 200
        assert self.wait_job()["state"] == "done"
        assert self.model("fitted")["image_fit"] == "crop"
        assert self.act({"action": "set_model_image_fit", "model_id": "fitted", "value": "stretch"}).code == 200
        m = self.model("fitted")
        assert m["image_fit"] == "stretch" and m["image_fit_source"] == "page"

    def test_it_validates_its_value(self):
        for body, code in (({"model_id": TPL, "value": "wide"}, 400), ({"model_id": TPL, "value": None}, 400), ({"model_id": TPL}, 400), ({"model_id": TPL, "value": 1}, 400),
                           ({"model_id": "nope", "value": "crop"}, 404), ({"model_id": "", "value": "crop"}, 400), ({"model_id": TPL, "value": "crop", "path": "/x"}, 400),
                           ({"model_id": ["a"], "value": "crop"}, 400)):
            r = self.act({"action": "set_model_image_fit", **body})
            assert r.code == code, (body, r.body)
        assert not (self.store / "model_image_fit.yaml").exists()

    def test_an_invalid_file_is_a_warning_and_is_not_rewritten(self):
        self.store.mkdir(parents=True, exist_ok=True)
        (self.store / "model_image_fit.yaml").write_text("models: [1, 2]\n")
        assert self.model(TPL)["image_fit"] == "unknown"
        assert any("model_image_fit.yaml is not valid" in w for w in self.j(self.get("/api/overview"))["warnings"])
        r = self.act({"action": "set_model_image_fit", "model_id": TPL, "value": "crop"})
        assert r.code == 409 and "not valid" in self.j(r)["message"]
        assert (self.store / "model_image_fit.yaml").read_text() == "models: [1, 2]\n"
        (self.store / "model_image_fit.yaml").write_text("models:\n  %s: sideways\n" % TPL)
        assert self.model(TPL)["image_fit"] == "unknown"

    def test_the_model_server_refuses_a_non_groot_model_directly(self):
        write_zip(self.inbox / "a.zip", act_files("t", steps=("m",), readme=False))
        assert self.import_other("a.zip", "refused").code == 200
        assert self.wait_job()["state"] == "done"
        srv = ModelServer(self.catalog)
        from vla_hub.model_server import ModelServerError
        with pytest.raises(ModelServerError) as e:
            srv.load("refused")
        assert e.value.message == SENTENCE
