"""Add a model: a checkpoint folder named exactly "checkpoint" (no step number), and several imports at the same time."""
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

pytest.importorskip("tornado")

from import_fixtures import make_archive, make_bare_archive, _add  # noqa: E402
from test_model_import_http import Base, TPL  # noqa: E402
from vla_hub import model_import as mi  # noqa: E402
from vla_hub import jobs as J  # noqa: E402
from vla_hub.config import load_config  # noqa: E402

TOOL = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------------------------------- A. inspection
def test_bare_checkpoint_step_from_conf_max_steps(tmp_path):
    p = make_bare_archive(tmp_path / "b.tar", max_steps=20000)
    r = mi.inspect_archive(p)
    assert r["ok"] and r["problems"] == [] and r["kind"] == "groot"
    (c,) = r["checkpoints"]
    assert c["step"] == 20000 and c["step_source"] == "conf.yaml max_steps" and c["folder"] == "checkpoint" and c["extracted_as"] == "checkpoint-20000"
    assert r["ckpt_map"] == [["gr00t_infer_x/checkpoint", "checkpoint-20000"]]
    # the checkpoint files are not extra files; README / scripts / source stay candidates
    names = {e["name"] for e in r["extra_files"]}
    assert "gr00t_infer_x/README.md" in names and "gr00t_infer_x/run_server.sh" in names and "gr00t_infer_x/Isaac-GR00T/setup.py" in names
    assert not any("/checkpoint/" in n for n in names)
    assert r["expect_files"] == 7             # config, conf, statistics, embodiment_id, index, 2 shards, nothing else


def test_bare_files_are_counted_and_total(tmp_path):
    p = make_bare_archive(tmp_path / "b.tar", weights_bytes=500)
    r = mi.inspect_archive(p)
    with tarfile.open(p) as tf:
        inside = [m for m in tf.getmembers() if m.isfile() and m.name.startswith("gr00t_infer_x/checkpoint/")]
    assert r["expect_files"] == len(inside) and r["total_bytes"] == sum(m.size for m in inside)


def test_trainer_state_global_step_wins_over_conf(tmp_path):
    r = mi.inspect_archive(make_bare_archive(tmp_path / "b.tar", max_steps=20000, trainer_step=18500))
    assert r["ok"] and r["checkpoints"][0]["step"] == 18500 and r["checkpoints"][0]["step_source"] == "trainer_state.json global_step"
    assert r["ckpt_map"][0][1] == "checkpoint-18500"


def test_no_step_at_all_is_a_plain_problem(tmp_path):
    r = mi.inspect_archive(make_bare_archive(tmp_path / "b.tar", with_conf_steps=False))
    assert not r["ok"] and any("has no step number and its conf.yaml has no max_steps" in p for p in r["problems"])


def test_checkpoint_together_with_numbered_is_refused(tmp_path):
    r = mi.inspect_archive(make_bare_archive(tmp_path / "b.tar", numbered=(5,)))
    assert not r["ok"] and any("only checkpoint of the archive" in p for p in r["problems"])


def test_symlink_outside_ignored_inside_refused(tmp_path):
    ok = mi.inspect_archive(make_bare_archive(tmp_path / "a.tar"))           # the fixture has a symlink in Isaac-GR00T
    assert ok["ok"]
    bad = mi.inspect_archive(make_bare_archive(tmp_path / "b.tar", extra_members=[("gr00t_infer_x/checkpoint/evil", None, tarfile.SYMTYPE, "/etc/passwd")]))
    assert not bad["ok"] and any("symbolic link" in p and "inside a checkpoint folder" in p for p in bad["problems"])


def test_numbered_layout_is_unchanged(tmp_path):
    r = mi.inspect_archive(make_archive(tmp_path / "n.tar"))
    assert r["ok"] and r["checkpoints"][0]["step"] == 6000 and r["checkpoints"][0]["step_source"] == "folder name" and r["ckpt_map"] == []


def test_extract_child_maps_checkpoint_to_checkpoint_step(tmp_path):
    p = make_bare_archive(tmp_path / "b.tar", weights_bytes=300)
    r = mi.inspect_archive(p)
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    cmd = [sys.executable, "-m", "vla_hub.model_import", "extract", "--archive", str(p), "--tmp", str(ck / ".import-m-1"), "--final", str(ck / "m"),
           "--extras", str(tmp_path / "extras"), "--top", r["top"], "--total", str(r["total_bytes"]), "--files", str(r["expect_files"])]
    for src, dst in r["ckpt_map"]:
        cmd += ["--ckpt-map", f"{src}={dst}"]
    res = subprocess.run(cmd, cwd=str(TOOL), capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stdout + res.stderr
    got = sorted(str(f.relative_to(ck / "m")) for f in (ck / "m").rglob("*") if f.is_file())
    assert len(got) == r["expect_files"] and all(g.startswith("checkpoint-20000/") for g in got) and "checkpoint-20000/config.json" in got
    # the extras (README ...) were saved as data, never executable; none comes from the checkpoint folder
    ex = sorted(os.listdir(tmp_path / "extras"))
    assert "README.md" in ex and "config.json" not in ex and all(not os.access(tmp_path / "extras" / e, os.X_OK) for e in ex)


def test_extract_child_refuses_a_bad_ckpt_map(tmp_path):
    p = make_bare_archive(tmp_path / "b.tar")
    for bad in ("gr00t_infer_x/checkpoint=../checkpoint-5", "gr00t_infer_x/checkpoint=checkpoint", "gr00t_infer_x/checkpoint=/abs/checkpoint-5"):
        cmd = [sys.executable, "-m", "vla_hub.model_import", "extract", "--archive", str(p), "--tmp", str(tmp_path / ".import-x-1"), "--final", str(tmp_path / "x"),
               "--extras", str(tmp_path / "e"), "--top", "gr00t_infer_x", "--total", "1", "--files", "1", "--ckpt-map", bad]
        res = subprocess.run(cmd, cwd=str(TOOL), capture_output=True, text=True, timeout=60)
        assert res.returncode == 2 and "bad --ckpt-map" in res.stdout and not (tmp_path / ".import-x-1").exists()


# --------------------------------------------------------------------------------------------------- config / jobs
def test_max_parallel_config_default_and_clamp(tmp_path):
    def cfg(v):
        f = tmp_path / "c.yaml"
        f.write_text("store_dir: %s\n%s" % (tmp_path / "s", "" if v is None else f"model_import_max_parallel: {v}\n"))
        return load_config(str(f))
    assert cfg(None).model_import_max_parallel == 2
    assert cfg(3).model_import_max_parallel == 3 and cfg(0).model_import_max_parallel == 1 and cfg(9).model_import_max_parallel == 4
    c = cfg("many")
    assert c.model_import_max_parallel == 2 and any("model_import_max_parallel" in w for w in c.warnings)


def test_job_registry_family(tmp_path):
    reg = J.JobRegistry()
    try:
        a = reg.start("model_import:a", [sys.executable, "-c", "import time; time.sleep(30)"])
        b = reg.start("model_import:b", [sys.executable, "-c", "import time; time.sleep(30)"])
        with pytest.raises(J.JobBusy):
            reg.start("model_import:a", [sys.executable, "-c", "pass"])
        assert reg.running("model_import") and len(reg.running_jobs("model_import")) == 2
        assert reg.cancel("model_import") is False                       # two run: the family name cancels nothing
        assert reg.cancel("model_import:a") is True
        a.thread.join(10)
        assert a.state == "cancelled" and b.state == "running"
        assert reg.cancel("model_import") is True                        # exactly one runs now
        b.thread.join(10)
        assert not reg.any_running()
        assert [s["kind"] for s in reg.snapshot()] == ["quality_report", "open_rerun", "model_import:a", "model_import:b"]
    finally:
        reg.shutdown(1.0)


# ---------------------------------------------------------------------------------------------- B. parallel imports
class TestParallel(Base):
    def slow(self, name, **kw):
        return self.archive(name, weights_bytes=2_600_000, **kw)

    def jobs_by_id(self):
        return {j["params"]["id"]: j for j in self.status()["jobs"]}

    def wait_progress(self, mid):
        return self.wait(lambda: (lambda j: j if j and j["state"] == "running" and (j["progress"] or {}).get("done_bytes", 0) > 0 else None)(self.jobs_by_id().get(mid)),
                         what="progress " + mid)

    def start_two(self):
        self.slow("a.tar")
        self.slow("b.tar")
        self.imports.child_env = {"VLA_HUB_IMPORT_TEST_DELAY_S": "0.3"}
        assert self.do_import("a.tar", "model_a").code == 200
        assert self.do_import("b.tar", "model_b").code == 200

    def test_two_imports_run_at_once_with_own_progress_and_tmp_names(self):
        self.start_two()
        ja, jb = self.wait_progress("model_a"), self.wait_progress("model_b")
        st = self.status()
        assert st["max_parallel"] == 2 and len(st["jobs"]) == 2 and all(j["state"] == "running" for j in st["jobs"])
        assert ja["kind"] == "model_import:model_a" and jb["kind"] == "model_import:model_b" and ja["params"]["tmp"] != jb["params"]["tmp"]
        assert self.catalog.active_import_tmps == {os.path.basename(ja["params"]["tmp"]), os.path.basename(jb["params"]["tmp"])}
        assert st["leftovers"] == [] and not any(".import-model_" in x for x in self.j(self.get("/api/overview"))["warnings"])
        assert st["job"]["state"] == "running"                       # the legacy field still shows one that runs
        jobs = self.j(self.get("/api/jobs"))["jobs"]
        assert [j["kind"] for j in jobs if j["state"] == "running"] == ["model_import:model_a", "model_import:model_b"]
        self.imports.child_env = {}
        for mid in ("model_a", "model_b"):
            self.act({"action": "cancel_job", "kind": "model_import", "id": mid})
        self.wait(lambda: not self.jobs.running("model_import"), what="both ended")

    def test_third_over_the_limit_same_archive_and_same_id_are_refused(self):
        self.start_two()
        self.slow("c.tar")
        r = self.do_import("c.tar", "model_c")
        assert r.code == 409 and "most that may run at once (2)" in self.j(r)["message"]
        self.imports.cfg.model_import_max_parallel = 3
        r = self.do_import("a.tar", "model_a2")
        assert r.code == 409 and "being imported already (as model_a)" in self.j(r)["message"]
        r = self.do_import("c.tar", "model_b")
        assert r.code == 409 and "model named model_b is being imported already" in self.j(r)["message"]
        assert self.do_import("c.tar", "model_c").code == 200                  # within the raised limit
        assert len(self.jobs.running_jobs("model_import")) == 3
        for mid in ("model_a", "model_b", "model_c"):
            self.act({"action": "cancel_job", "kind": "model_import", "id": mid})
        self.wait(lambda: not self.jobs.running("model_import"), what="all ended")
        assert self.leftovers() == [] and self.catalog.active_import_tmps == set()

    def test_free_space_counts_the_bytes_the_running_import_still_writes(self):
        self.slow("a.tar")
        self.slow("b.tar")
        total = self.inspect("a.tar")["total_bytes"]
        self.free = 10 ** 12
        self.imports.child_env = {"VLA_HUB_IMPORT_TEST_DELAY_S": "0.3"}
        assert self.do_import("a.tar", "model_a").code == 200
        self.wait_progress("model_a")
        self.free = total + 2 * 1024 ** 3 + total // 2            # enough for ONE import, not for the remaining bytes of a plus b
        r = self.do_import("b.tar", "model_b")
        assert r.code == 409 and "not enough free space" in self.j(r)["message"] and "still to be written by imports that are running" in self.j(r)["message"]
        self.act({"action": "cancel_job", "kind": "model_import"})
        self.wait(lambda: not self.jobs.running("model_import"), what="ended")

    def test_cancel_one_leaves_the_other_and_old_cancel_needs_exactly_one(self):
        self.start_two()
        self.wait_progress("model_a"), self.wait_progress("model_b")
        r = self.act({"action": "cancel_job", "kind": "model_import"})
        assert r.code == 409 and "say which" in self.j(r)["message"]
        assert self.act({"action": "cancel_job", "kind": "model_import", "id": "model_a"}).code == 200
        self.wait(lambda: self.jobs_by_id()["model_a"]["state"] == "cancelled", what="a cancelled")
        st = self.jobs_by_id()
        assert st["model_b"]["state"] == "running"
        assert not os.path.exists(st["model_a"]["params"]["tmp"]) and os.path.isdir(st["model_b"]["params"]["tmp"])
        assert self.catalog.active_import_tmps == {os.path.basename(st["model_b"]["params"]["tmp"])}      # a removed only its own name
        assert self.act({"action": "cancel_job", "kind": "model_import", "id": "nope"}).code == 409
        assert self.act({"action": "cancel_job", "kind": "model_import"}).code == 200                        # exactly one runs: the old call works
        self.wait(lambda: not self.jobs.running("model_import"), what="b ended")
        assert self.leftovers() == [] and self.catalog.active_import_tmps == set()

    def test_both_finish_and_a_leftover_is_still_reported(self):
        self.archive("a.tar")
        self.archive("b.tar")
        assert self.do_import("a.tar", "model_a").code == 200
        assert self.do_import("b.tar", "model_b").code == 200
        self.wait(lambda: not self.jobs.running("model_import"), what="done")
        done = {j["params"]["id"]: j["state"] for j in self.status()["jobs"]}
        assert done == {"model_a": "done", "model_b": "done"}
        (self.ck / ".import-old-1").mkdir()
        assert self.status()["leftovers"] == [".import-old-1"]

    def test_bare_checkpoint_archive_imports_as_checkpoint_step(self):
        make_bare_archive_path = self.inbox / "bare.tar"
        from import_fixtures import make_bare_archive as mk
        mk(make_bare_archive_path, max_steps=20000, weights_bytes=400)
        res = self.inspect("bare.tar")
        assert res["ok"] and res["checkpoints"][0]["step"] == 20000
        assert self.do_import("bare.tar", "bare_model").code == 200
        self.wait(lambda: not self.jobs.running("model_import"), what="done")
        job = self.jobs_by_id()["bare_model"]
        assert job["state"] == "done", job
        assert (self.ck / "bare_model" / "checkpoint-20000" / "config.json").is_file() and not (self.ck / "bare_model" / "checkpoint").exists()
        m = self.model("bare_model")
        assert m is not None and [s["step"] for s in m["steps"]] == [20000]
        assert self.leftovers() == []
