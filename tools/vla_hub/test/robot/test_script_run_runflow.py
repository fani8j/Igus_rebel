"""Run flow of the script card (2026-11-17): the settings of the last STARTED run are remembered in <store>/script_runs/last_settings.json (never applied by
the server), a finished run carries the spec that reproduces it (run again / use these settings) and its id on the Runs page, a rating written right
after the run ended lands in the same sidecar the Runs page reads, and the results per model are built with the catalog, not per robot poll.
Real HTTP stack with the FAKE script on the mock target; nothing touches a robot."""
import json
from pathlib import Path

from test_script_run_http import Base, WP
from vla_hub import runs as rn
from vla_hub.robot import script_run as S


class TestRunFlow(Base):
    def last_path(self) -> Path:
        return self.sr.base_dir / S.LAST_SETTINGS_FILE

    def start_and_stop(self, spec, confirmed=None):
        self.status()
        body = {"action": "script_run_start", "spec": spec, "expect_digest": self.digest(spec)}
        if confirmed is not None:
            body["confirmed"] = confirmed
        r = self.act(body)
        assert r.code == 200, r.body
        run_id = self.j(r)["run_id"]
        self.wait(lambda: "Press Enter" in self.sr_state()["out"]["text"], what="the prompt (the fake script has written its log by then)")
        self.act({"action": "script_run_stop"})
        self.wait(lambda: self.sr_state()["state"] == "finished", what="finish")
        return run_id

    # ------------------------------------------------------------------------------------------------ last settings
    def test_the_spec_is_saved_when_a_run_is_started_and_not_by_a_preview_or_a_refused_start(self):
        assert self.act({"action": "script_run_preview", "spec": self.spec()}).code == 200
        assert not self.last_path().exists()                                                    # a preview remembers nothing
        h = self.j(self.act({"action": "script_run_history", "model_id": WP}))
        assert h["last_settings"] == {"model": None, "targets": {}}
        self.server = {"state": "idle"}                                                          # the server is not ready: the start is refused
        self.status()
        assert self.act({"action": "script_run_start", "spec": self.spec()}).code == 409
        assert not self.last_path().exists()
        self.server = {"state": "ready", "model": WP, "port": 5599, "identity": {"checkpoint": "ckpt-6000"}}
        sp = self.spec("step_half", speed=0.25, go_start=False, max_steps=40, record_bag=False)
        run_id = self.start_and_stop(sp, confirmed=True)
        d = json.loads(self.last_path().read_text())
        assert d["schema"] == S.LAST_SETTINGS_SCHEMA and set(d["models"]) == {WP} and d["targets"] == {}          # a mock target keeps no ROS values
        e = d["models"][WP]
        assert e["spec"] == sp and e["run_id"] == run_id and e["saved_iso"][:4] == "2026" and not (self.sr.base_dir / "last_settings.json.tmp").exists()
        h = self.j(self.act({"action": "script_run_history", "model_id": WP}))
        assert h["last_settings"]["model"]["spec"] == sp and h["last_settings"]["model"]["run_id"] == run_id
        assert self.j(self.act({"action": "script_run_history", "model_id": "other"}))["last_settings"]["model"] is None
        assert self.act({"action": "script_run_history", "model_id": 7}).code == 400

    def test_a_corrupt_file_is_ignored_with_one_log_line_and_never_blocks_a_preview_or_a_start(self):
        self.last_path().parent.mkdir(parents=True, exist_ok=True)
        self.last_path().write_text("{ this is not json")
        self.status()
        with self.assertLogs("vla_hub", level="WARNING") as cm:
            assert self.act({"action": "script_run_preview", "spec": self.spec()}).code == 200
            for _ in range(3):
                h = self.j(self.act({"action": "script_run_history", "model_id": WP}))
                assert h["last_settings"] == {"model": None, "targets": {}}
        assert len([x for x in cm.output if "last_settings.json" in x]) == 1                         # one line, not one per call
        for bad in ('[1, 2]', '{"models": [], "targets": {}}', '{"models": {"x": 5}, "targets": {"y": []}}'):
            self.last_path().write_text(bad)
            assert self.j(self.act({"action": "script_run_history", "model_id": "x"}))["last_settings"] == {"model": None, "targets": {}}
        self.last_path().write_text("{ broken again")
        run_id = self.start_and_stop(self.spec())
        d = json.loads(self.last_path().read_text())                                                  # the start replaced it with a valid file
        assert d["models"][WP]["run_id"] == run_id

    def test_a_failed_write_is_a_warning_and_the_start_works(self):
        self.last_path().parent.mkdir(parents=True, exist_ok=True)
        self.last_path().mkdir()                                                                      # a folder where the file should be: the replace fails
        self.status()
        with self.assertLogs("vla_hub", level="WARNING") as cm:
            r = self.act({"action": "script_run_start", "spec": self.spec()})
            assert r.code == 200
        assert any("last settings could not be saved" in x for x in cm.output)
        self.act({"action": "script_run_stop"})
        self.wait(lambda: self.sr_state()["state"] == "finished", what="finish")
        assert self.j(self.act({"action": "script_run_history", "model_id": WP}))["runs"]            # and the history still works

    def test_the_real_target_keeps_its_ros_values_per_target_and_the_server_never_applies_them(self):
        sp = self.spec("test", target="real", ros={"domain_id": 15, "localhost_only": 0}, record_bag=False)
        r = self.sr.resolve(sp)                                                                       # the plan only: nothing is started on the real target
        assert r["env"] == {"ROS_DOMAIN_ID": "15", "ROS_LOCALHOST_ONLY": "0"} and r["real"] is True
        self.sr._save_last(sp, r)
        h = self.j(self.act({"action": "script_run_history", "model_id": WP}))["last_settings"]
        assert h["targets"]["real"]["ros"] == {"domain_id": 15, "localhost_only": 0} and h["model"]["spec"] == sp
        # a preview without ros uses the target's own values: the remembered ones are only handed to the page
        p = self.sr.resolve(self.spec("test", target="real", record_bag=False))
        assert p["env"]["ROS_DOMAIN_ID"] == "11"

    # ------------------------------------------------------------------------------------------------ run again / use these settings
    def test_a_finished_run_carries_the_spec_that_reproduces_it_and_its_catalog_id(self):
        sp = self.spec("step_half", speed=0.25, go_start=False, max_steps=40)
        run_id = self.start_and_stop(sp, confirmed=True)
        st = self.sr_state()
        assert st["catalog_id"] == "real_infer_fake" and st["spec"]["model_id"] == WP and st["spec"]["mode"] == "step_half"
        row = self.j(self.act({"action": "script_run_history"}))["runs"][0]
        assert row["run_id"] == run_id and row["spec"] == st["spec"] and row["catalog_id"] == "real_infer_fake" and row["outcome"] == "unknown" and row["notes"] == ""
        assert st["spec"]["speed"] == 0.25 and st["spec"]["go_start"] is False and st["spec"]["max_steps"] == 40 and st["spec"]["record_bag"] is False
        # the spec rebuilds the same command (only the run folder differs): run again is the same run
        first = self.sr.resolve(sp)["argv"]
        again = self.sr.resolve(row["spec"])["argv"]
        norm = lambda argv: [x.rsplit("/real_infer_logs", 1)[0].rsplit("/", 1)[-1] if x.endswith("/real_infer_logs") else x for x in argv]      # noqa: E731
        assert len(first) == len(again) and [a for a, b in zip(norm(first), norm(again)) if a != b] == []
        # resolving does not start anything and the form is only filled by the page
        assert self.sr_state()["state"] == "finished" and len(self.j(self.act({"action": "script_run_history"}))["runs"]) == 1

    def test_run_again_starts_with_the_digest_of_the_preview_of_the_runs_spec_and_a_changed_form_is_refused_over_http(self):
        sp = self.spec("step_half", speed=0.25, go_start=False, max_steps=40)
        self.start_and_stop(sp, confirmed=True)
        spec = self.sr_state()["spec"]                                                                # what the page's "Run again" puts back into the form
        pv = self.j(self.act({"action": "script_run_preview", "spec": spec}))
        self.status()
        r = self.act({"action": "script_run_start", "spec": spec, "confirmed": True, "expect_digest": pv["spec_digest"]})
        assert r.code == 200, r.body                                                                  # an older run folder in the preview does not matter
        self.act({"action": "script_run_stop"})
        self.wait(lambda: self.sr_state()["state"] == "finished", what="finish")
        # edited after the confirmation: nothing starts
        r = self.act({"action": "script_run_start", "spec": dict(spec, speed=0.5), "confirmed": True, "expect_digest": pv["spec_digest"]})
        assert r.code == 409 and self.j(r)["message"] == "The settings changed after the confirmation: review them again" and self.j(r)["refused"] is True
        r = self.act({"action": "script_run_start", "spec": spec, "confirmed": True})                 # a moving start without a digest
        assert r.code == 400 and self.j(r)["needs_digest"] is True
        r = self.act({"action": "script_run_start", "spec": self.spec("test", target="real", record_bag=False)})        # a real target without one
        assert r.code == 400
        assert self.sr_state()["state"] == "finished" and len(self.j(self.act({"action": "script_run_history"}))["runs"]) == 2

    def test_the_step_limit_of_a_profile_or_the_script_stays_a_default_in_the_spec(self):
        run_id = self.start_and_stop(self.spec("test"))
        spec = self.sr_state()["spec"]
        assert "max_steps" not in spec and "go_start" not in spec and spec["record_bag"] is False and run_id

    # ------------------------------------------------------------------------------------------------ rating right after the run ended
    def test_a_rating_written_right_after_the_end_lands_in_the_sidecar_the_runs_page_reads_even_with_a_stale_list(self):
        self.catalog.ttl = 300.0                                                                      # the catalog list is cached: the new run is not in it yet
        assert not any(x["id"] == "real_infer_fake" for x in self.j(self.fetch("/api/runs", headers=self.hdr(None)))), "no hub run yet"
        run_id = self.start_and_stop(self.spec())
        cid = self.sr_state()["catalog_id"]
        r = self.fetch("/api/sidecar", method="POST", body=json.dumps({"section": "runs", "id": cid, "fields": {"outcome": "partial"}}), headers=self.hdr(None))
        assert r.code == 200, r.body                                                                  # a stale cached list does not refuse the new run
        r = self.fetch("/api/sidecar", method="POST", body=json.dumps({"section": "runs", "id": cid, "fields": {"notes": "tape lifted"}}), headers=self.hdr(None))
        assert r.code == 200
        detail = self.j(self.fetch("/api/run?id=" + cid, headers=self.hdr(None)))                    # what the run's detail page shows
        assert detail["outcome"] == "partial" and detail["notes"] == "tape lifted" and detail["script_run"]["run_id"] == run_id
        assert self.catalog.store.sidecar.entry("runs", cid) == {"outcome": "partial", "notes": "tape lifted"}
        row = self.j(self.act({"action": "script_run_history"}))["runs"][0]
        assert row["outcome"] == "partial" and row["notes"] == "tape lifted"
        listed = {x["id"]: x for x in self.j(self.fetch("/api/runs", headers=self.hdr(None)))}
        assert listed[cid]["outcome"] == "partial"                                                    # and the Runs list
        bad = self.fetch("/api/sidecar", method="POST", body=json.dumps({"section": "runs", "id": "no-such-run", "fields": {"outcome": "fail"}}), headers=self.hdr(None))
        assert bad.code == 400 and "unknown run" in self.j(bad)["message"]

    # ------------------------------------------------------------------------------------------------ results per model are not recomputed per poll
    def test_the_results_per_model_are_built_with_the_catalog_and_not_on_a_robot_poll(self):
        self.catalog.ttl = 300.0
        calls = []
        orig = rn.model_tally
        rn.model_tally = lambda *a, **k: (calls.append(a[1]), orig(*a, **k))[1]
        try:
            self.fetch("/api/models", headers=self.hdr(None))
            built = len(calls)
            assert built == len(self.catalog.list_models()) and built > 0                             # once per model per catalog build
            for _ in range(5):
                assert self.status().code == 200                                                      # the Robot page's poll
                self.act({"action": "script_run_history", "model_id": WP})
                self.fetch("/api/runs", headers=self.hdr(None))
                self.fetch("/api/models", headers=self.hdr(None))
            assert len(calls) == built
            self.catalog.update_sidecar("runs", "20261110_100000", {"outcome": "success"})            # a rating rebuilds the catalog once
            self.fetch("/api/models", headers=self.hdr(None))
            self.fetch("/api/models", headers=self.hdr(None))
            assert len(calls) == 2 * built
        finally:
            rn.model_tally = orig
