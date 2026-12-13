"""Add a model with "keep a copy on an internal SSD" (2026-11-17): the ``local_copy`` field of ``import_model``, the location data of the listing,
the copy started after a successful import through ``ModelServer.copy_start``.  Synthetic archives and temporary folders only: the real copy
worker runs on a few KB in a temporary location in one test; nothing is written to the drive or to the operator's folders."""
import os
import stat
import time

import pytest

pytest.importorskip("tornado")

from test_model_import_http import Base, TPL  # noqa: E402
from test_model_server import START, UNITS, FakeSystem  # noqa: E402
from vla_hub import local_copy as LC  # noqa: E402
from vla_hub import model_import as mi  # noqa: E402
from vla_hub.model_server import ModelServer, ModelServerError  # noqa: E402


class StubServer:
    """What ModelImports needs from the ModelServer: ``copies`` (real LocalCopies, used for the location states) and ``copy_start`` (recorded)."""

    def __init__(self, copies, error=None, imports=None):
        self.copies, self.error, self.imports = copies, error, imports
        self.calls = []

    def copy_start(self, model_id, step, location):
        self.calls.append({"model_id": model_id, "step": step, "location": location, "import_job_running": bool(self.imports.jobs.running("model_import")),
                           "model_known": any(m["id"] == model_id for m in self.imports.catalog.list_models())})
        if self.error:
            raise self.error
        return {"ok": True}


class CopyBase(Base):
    min_free_gb = 0.0

    def get_app(self):
        app = super().get_app()
        tmp = os.path.dirname(str(self.store))
        self.loc_ok, self.loc_off = os.path.join(tmp, "ssd_ok"), os.path.join(tmp, "ssd_off")
        cfg = {"min_free_after_gb": self.min_free_gb, "locations": [
            {"key": "ssd", "label": "Test SSD", "path": self.loc_ok, "requires_mount": None},
            {"key": "off", "label": "Off disk", "path": self.loc_off, "requires_mount": os.path.join(tmp, "not_a_mount")}]}
        self.copies = LC.LocalCopies(cfg, kill_grace_s=0.5)
        self.ms = StubServer(self.copies, imports=self.imports)
        self.imports.model_server = self.ms
        return app

    def tearDown(self):
        self.copies.shutdown(1.0)
        super().tearDown()

    def do_import_copy(self, name, mid, key, **kw):
        body = {"action": "import_model", "inbox": 0, "name": name, "id": mid, "runs_like": TPL, "instruction": ""}
        if key is not None:
            body["local_copy"] = key
        return self.act({**body, **kw})

    def nothing_unpacked(self, mid):
        assert self.leftovers() == [] and not (self.ck / mid).exists() and self.status()["job"] is None
        assert not (self.store / "imported_models.yaml").exists()


class TestField(CopyBase):
    def test_unknown_key_is_a_400_before_anything_is_unpacked(self):
        self.archive("a.tar")
        r = self.do_import_copy("a.tar", "a_model", "nope")
        assert r.code == 400 and "unknown place" in self.j(r)["message"]
        r = self.do_import_copy("a.tar", "a_model", 5)
        assert r.code == 400
        self.nothing_unpacked("a_model")

    def test_unusable_location_is_refused_with_its_reason_before_unpacking(self):
        self.archive("a.tar")
        r = self.do_import_copy("a.tar", "a_model", "off")
        assert r.code == 409 and "Off disk: not mounted" in self.j(r)["message"] and "nothing was unpacked" in self.j(r)["message"]
        self.nothing_unpacked("a_model")

    def test_a_location_too_small_for_the_step_is_refused_before_unpacking(self):
        self.archive("a.tar")
        self.copies.min_free = 10 ** 18                       # free - size >= min_free can not hold
        r = self.do_import_copy("a.tar", "a_model", "ssd")
        assert r.code == 409 and "Test SSD: needs" in self.j(r)["message"] and "free" in self.j(r)["message"]
        self.nothing_unpacked("a_model")

    def test_not_set_up_is_a_409(self):
        self.archive("a.tar")
        self.imports.model_server = None
        r = self.do_import_copy("a.tar", "a_model", "ssd")
        assert r.code == 409 and "not set up" in self.j(r)["message"]
        self.nothing_unpacked("a_model")
        self.imports.model_server = StubServer(LC.LocalCopies(None), imports=self.imports)      # a hub without local_model_copies
        r = self.do_import_copy("a.tar", "a_model", "ssd")
        assert r.code == 409 and "not set up" in self.j(r)["message"]

    def test_absent_or_empty_field_is_todays_behaviour(self):
        self.archive("a.tar")
        self.archive("b.tar")
        assert self.do_import_copy("a.tar", "a_model", None).code == 200
        job = self.wait_job()
        assert job["state"] == "done" and "copy" not in job["message"].lower().replace("copied from", "")
        assert self.do_import_copy("b.tar", "b_model", "").code == 200
        assert self.wait_job()["state"] == "done"
        assert self.ms.calls == []

    def test_other_unknown_fields_are_still_a_400(self):
        self.archive("a.tar")
        r = self.do_import_copy("a.tar", "a_model", None, local_copies="ssd")
        assert r.code == 400


class TestListing(CopyBase):
    def test_the_inspect_result_carries_the_locations(self):
        self.archive("a.tar", steps=[3000, 6000], weights_bytes=1000)
        res = self.inspect("a.tar")
        lc = res["local_copy"]
        top = max(res["checkpoints"], key=lambda c: c["step"])["size_bytes"]
        assert lc["step_bytes"] == top and lc["min_free_after_bytes"] == 0
        by = {x["key"]: x for x in lc["locations"]}
        assert set(by) == {"ssd", "off"}
        assert by["ssd"]["label"] == "Test SSD" and by["ssd"]["usable"] is True and by["ssd"]["reason"] is None and by["ssd"]["free_bytes"] > 0
        assert by["off"]["usable"] is False and by["off"]["reason"] == "not mounted" and by["off"]["free_bytes"] is None
        assert self.status()["local_copies"] is True

    def test_a_location_without_room_says_why(self):
        self.archive("a.tar")
        self.copies.min_free = 10 ** 18
        by = {x["key"]: x for x in self.inspect("a.tar")["local_copy"]["locations"]}
        assert by["ssd"]["usable"] is False and by["ssd"]["reason"].startswith("needs ") and "must leave" in by["ssd"]["reason"]

    def test_listing_without_the_feature_has_no_options(self):
        self.archive("a.tar")
        self.imports.model_server = None
        assert self.inspect("a.tar")["local_copy"] is None

    def test_the_listing_does_not_scan_the_drive(self, monkeypatch=None):
        self.archive("a.tar")
        self.inspect("a.tar")
        calls = []
        orig = LC.scan_dir
        LC.scan_dir = lambda *a, **k: (calls.append(a), orig(*a, **k))[1]
        try:
            self.status()
        finally:
            LC.scan_dir = orig
        assert calls == []


class TestAfterImport(CopyBase):
    def test_a_successful_import_starts_the_copy_of_the_highest_step(self):
        self.archive("a.tar", steps=[3000, 6000])
        r = self.do_import_copy("a.tar", "a_model", "ssd")
        assert r.code == 200 and self.j(r)["job"]["params"]["local_copy"] == "ssd"
        job = self.wait_job()
        assert job["state"] == "done", job
        assert len(self.ms.calls) == 1
        c = self.ms.calls[0]
        assert c["model_id"] == "a_model" and c["step"] == 6000 and c["location"] == "ssd"
        assert c["model_known"] is True                              # the catalog knew the model when the copy was asked for
        assert c["import_job_running"] is True                       # on_finish runs while the job is still marked running: not blocked by it
        assert "A copy of step 6000 on Test SSD was started" in job["message"] and "run settings copied from" in job["message"]

    def test_the_import_job_finishes_even_if_the_copy_takes_time(self):
        self.archive("a.tar")
        orig = self.ms.copy_start
        self.ms.copy_start = lambda *a: (time.sleep(0.3), orig(*a))[1]
        assert self.do_import_copy("a.tar", "a_model", "ssd").code == 200
        assert self.wait_job()["state"] == "done" and len(self.ms.calls) == 1

    def test_a_refusal_of_copy_start_leaves_the_import_done_with_the_message(self):
        self.archive("a.tar")
        self.ms.error = ModelServerError(409, "a model load of this hub is running: wait until it is loaded (or cancel it), then make the copy")
        assert self.do_import_copy("a.tar", "a_model", "ssd").code == 200
        job = self.wait_job()
        assert job["state"] == "done", job
        assert ("The copy on Test SSD was not started: a model load of this hub is running: wait until it is loaded (or cancel it), then make the copy. "
                "Start it on the model's Run page.") in job["message"]
        assert len(self.ms.calls) == 1                                # never retried
        assert (self.ck / "a_model" / "checkpoint-6000").is_dir() and self.model("a_model") is not None

    def test_an_unexpected_error_of_copy_start_does_not_fail_the_import(self):
        self.archive("a.tar")
        self.ms.error = RuntimeError("boom")
        assert self.do_import_copy("a.tar", "a_model", "ssd").code == 200
        job = self.wait_job()
        assert job["state"] == "done" and "was not started: RuntimeError: boom" in job["message"]

    def test_the_partial_success_case_also_starts_the_copy(self):
        self.archive("a.tar")
        self.imports.apply_settings = lambda plan: ["no run settings were written: test"]
        assert self.do_import_copy("a.tar", "a_model", "ssd").code == 200
        job = self.wait_job()
        assert job["state"] == "failed" and job["message"].startswith("The model is in the models folder and listed, but: no run settings were written: test")
        assert "A copy of step 6000 on Test SSD was started" in job["message"] and len(self.ms.calls) == 1

    def test_no_copy_after_a_cancelled_import(self):
        self.archive("slow.tar", weights_bytes=2_600_000)
        self.imports.child_env = {"VLA_HUB_IMPORT_TEST_DELAY_S": "0.4"}
        assert self.do_import_copy("slow.tar", "slow_one", "ssd").code == 200
        self.wait(lambda: (lambda j: j if j and j["state"] == "running" and (j["progress"] or {}).get("done_bytes", 0) > 0 else None)(self.status()["job"]), what="progress")
        assert self.act({"action": "cancel_job", "kind": "model_import"}).code == 200
        assert self.wait_job()["state"] == "cancelled"
        assert self.ms.calls == []

    def test_no_copy_after_a_failed_import(self):
        self.archive("a.tar")
        self.inspect("a.tar")
        (key,) = list(self.imports._cache)
        self.imports._cache[key] = {**self.imports._cache[key], "total_bytes": self.imports._cache[key]["total_bytes"] + 7}
        assert self.do_import_copy("a.tar", "a_model", "ssd").code == 200
        assert self.wait_job()["state"] == "failed"
        assert self.ms.calls == [] and not (self.ck / "a_model").exists()

    def test_no_copy_when_none_was_chosen(self):
        self.archive("a.tar")
        assert self.do_import_copy("a.tar", "a_model", None).code == 200
        assert self.wait_job()["state"] == "done" and self.ms.calls == []


class TestRealCopyPath(CopyBase):
    """The same path as the Run page's button: a real ModelServer.copy_start and the real copy worker on a few KB in a temporary location."""

    def get_app(self):
        app = super().get_app()
        tmp = os.path.dirname(str(self.store))
        fake = os.path.join(tmp, "fake")
        os.makedirs(fake)
        os.environ["FAKE_DIR"] = fake
        scripts = {}
        for k, name in (("turbovla", "tv_start.sh"), ("groot", "groot_start.sh")):
            p = os.path.join(tmp, name)
            with open(p, "w") as f:
                f.write(START)
            os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
            scripts[k] = p
        procs = os.path.join(tmp, "proc")
        os.makedirs(procs)
        self.real = ModelServer(self.catalog, store_dir=os.path.join(tmp, "hubstore"), runner=FakeSystem(__import__("pathlib").Path(fake), scripts), scripts=scripts,
                                units=UNITS, kill_grace_s=0.5, proc_root=procs, copies=self.copies)
        self.imports.model_server = self.real
        return app

    def tearDown(self):
        self.real.shutdown(1.0)
        os.environ.pop("FAKE_DIR", None)
        super().tearDown()

    def test_import_then_the_copy_runs_and_is_valid(self):
        self.archive("a.tar", steps=[3000, 6000])
        assert self.do_import_copy("a.tar", "a_model", "ssd").code == 200
        job = self.wait_job()
        assert job["state"] == "done" and "was started" in job["message"], job
        cj = self.wait(lambda: (lambda j: j if j and j["state"] != "running" else None)(self.copies.job_status()), what="copy job")
        assert cj["state"] == "done", cj
        assert cj["model_id"] == "a_model" and cj["step"] == 6000 and cj["location"] == "ssd"
        assert os.path.isfile(os.path.join(self.loc_ok, "a_model", "checkpoint-6000", "config.json"))
        assert not os.path.exists(os.path.join(self.loc_ok, "a_model", "checkpoint-3000"))
        st = self.real.status("a_model")["copies"]["steps"]
        assert st["6000"]["state"] == "valid" and st["3000"]["state"] == "none"

    def test_a_running_copy_refuses_the_next_and_the_real_refusal_is_in_the_message(self):
        self.archive("a.tar")
        # another copy is running: copy_start answers its own sentence, the import stays done
        self.copies.start = lambda *a, **k: (_ for _ in ()).throw(LC.CopyError("another copy is still running: wait for it or cancel it"))
        assert self.do_import_copy("a.tar", "a_model", "ssd").code == 200
        job = self.wait_job()
        assert job["state"] == "done" and "The copy on Test SSD was not started: another copy is still running: wait for it or cancel it. Start it on the model's Run page." in job["message"]

    def test_a_model_load_blocks_the_copy_and_says_so(self):
        self.archive("a.tar")
        self.real.jobs.running = lambda kind: kind == "model_load"
        assert self.do_import_copy("a.tar", "a_model", "ssd").code == 200
        job = self.wait_job()
        assert job["state"] == "done" and "was not started: a model load of this hub is running" in job["message"]
        assert self.copies.job_status() is None
