"""actions.py: the quality-report job (fake script), the managed Rerun viewer (fake binary) and the open_rerun job."""
import json
import os
import stat
import sys
import time
from pathlib import Path

import pytest

from fixtures import build_world
from test_jobs import pid_alive, wait_dead, wait_state
from vla_hub.actions import (ActionError, Actions, RerunViewer, free_port, quality_dir, quality_summary, resolve_quality,
                             safe_id)
from vla_hub.catalog import Catalog, MediaError
from vla_hub.jobs import JobRegistry

FAKE_QR = '''#!/usr/bin/env python3
import argparse, json, os, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("source_root"); ap.add_argument("--out", required=True); ap.add_argument("--arm")
a = ap.parse_args()
mode = os.environ.get("FAKE_QR_MODE", "ok")
if mode == "slow":
    print("working", flush=True); time.sleep(60)
os.makedirs(a.out, exist_ok=True)
if mode == "fail":
    open(os.path.join(a.out, "partial.txt"), "w").write("x"); print("boom"); sys.exit(3)
eps = [{"name": "ds_clean_ep000", "episode_index": 0, "flag": "keep", "reasons": []},
       {"name": "ds_clean_ep001", "episode_index": 1, "flag": "review", "reasons": ["too long"]}]
json.dump({"arm": a.arm, "source": a.source_root, "episodes": eps, "argv": sys.argv, "nice": os.nice(0),
           "env": [os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")]}, open(os.path.join(a.out, "report.json"), "w"))
open(os.path.join(a.out, "report.html"), "w").write("<html>ok</html>")
open(os.path.join(a.out, "ep_ds_clean_ep000.png"), "wb").write(b"\\x89PNG")
print("wrote report")
'''

FAKE_VIEW = '''#!/usr/bin/env python3
import json, os, sys
json.dump({"argv": sys.argv[1:], "env": [os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")]},
          open(os.environ["FAKE_VIEW_OUT"], "w"))
print("sent")
'''

FAKE_RERUN = '''#!/usr/bin/env python3
import json, os, socket, sys, time
mode = os.environ.get("FAKE_RERUN_MODE", "ok")
args = sys.argv[1:]
open(os.environ["FAKE_RERUN_OUT"], "a").write(json.dumps({"pid": os.getpid(), "argv": args, "pgid": os.getpgid(0),
                                                         "env": [os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")]}) + "\\n")
if mode == "exit":
    print("no display"); sys.exit(1)
if mode == "noport":
    time.sleep(60)
port = int(args[args.index("--port") + 1])
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("127.0.0.1", port)); s.listen(5)
while True:
    c, _ = s.accept(); c.close()
'''


def script(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    w = build_world(tmp_path)
    mdir = w.repo / "tools" / "mocap_dataset"
    script(mdir / "quality_report.py", FAKE_QR)
    script(mdir / "rerun_view.py", FAKE_VIEW)
    (mdir / "lerobot_episode.py").symlink_to(Path(__file__).resolve().parents[2] / "mocap_dataset" / "lerobot_episode.py")
    rerun = script(tmp_path / "bin" / "rerun", FAKE_RERUN)
    monkeypatch.setenv("FAKE_RERUN_OUT", str(tmp_path / "rerun_calls.jsonl"))
    monkeypatch.setenv("FAKE_VIEW_OUT", str(tmp_path / "view_call.json"))
    cat = Catalog(w.config())
    jobs = JobRegistry(kill_grace_s=0.5)
    viewer = RerunViewer(rerun_bin=str(rerun), wait_s=10.0)
    act = Actions(cat, jobs, viewer, display_check=lambda: True)

    class E:
        pass
    e = E()
    e.w, e.cat, e.jobs, e.viewer, e.act, e.tmp = w, cat, jobs, viewer, act, tmp_path
    yield e
    jobs.shutdown(1.0)
    viewer.stop(1.0)


def calls(env):
    p = env.tmp / "rerun_calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


# ------------------------------------------------------------------------------------------------ quality report
def test_safe_id_is_unique_and_filename_safe():
    a, b, c = safe_id("raw_set/rec_a"), safe_id("raw_set_rec_a"), safe_id("../../etc")
    assert len({a, b, c}) == 3
    for s in (a, b, c, safe_id("x yé/..")):
        assert "/" not in s and not s.startswith(".") and ".." not in s


def test_quality_job_writes_report_and_summary(env):
    st, r = env.act.dispatch({"action": "quality_report", "id": "ds_clean"})
    assert st == 200 and r["job"]["state"] == "running"
    j = wait_state(env.jobs, "quality_report")
    assert j.state == "done" and "2 episodes, 1 keep, 1 review" in j.message
    store = env.cat.cfg.store_dir
    final = Path(quality_dir(store, "ds_clean"))
    assert (final / "report.json").is_file() and (final / "report.html").is_file()
    assert not list(final.parent.glob(".*.running"))                    # temp folder swapped in
    rep = json.loads((final / "report.json").read_text())
    assert rep["nice"] == 19 and rep["env"] == ["143", "1"]
    assert rep["argv"][1] == str(env.w.datasets / "ds_clean") and rep["arm"] == "arm_right"      # path comes from the catalog
    assert rep["argv"][rep["argv"].index("--out") + 1] != str(final)                              # written to a temp folder first
    s = quality_summary(store, "ds_clean")
    assert s["counts"] == {"keep": 1, "review": 1, "episodes": 2} and s["html"] == "report.html"
    assert s["episodes"]["ds_clean_ep001"] == {"flag": "review", "reasons": ["too long"], "index": 1, "plot": None}
    assert s["episodes"]["ds_clean_ep000"]["plot"] == "ep_ds_clean_ep000.png"
    assert resolve_quality(env.cat, "ds_clean", "report.html") == str((final / "report.html").resolve())
    assert quality_summary(store, "ds_aug") is None


def test_failed_job_keeps_the_previous_report(env, monkeypatch):
    env.act.dispatch({"action": "quality_report", "id": "ds_clean"})
    wait_state(env.jobs, "quality_report")
    store = env.cat.cfg.store_dir
    before = (Path(quality_dir(store, "ds_clean")) / "report.json").read_text()
    monkeypatch.setenv("FAKE_QR_MODE", "fail")
    env.act.dispatch({"action": "quality_report", "id": "ds_clean"})
    j = wait_state(env.jobs, "quality_report")
    assert j.state == "failed" and j.returncode == 3 and "boom" in j.to_dict()["tail"]
    assert (Path(quality_dir(store, "ds_clean")) / "report.json").read_text() == before
    assert not list((Path(store) / "quality").glob(".*.running"))


def test_quality_is_one_at_a_time_and_cancellable(env, monkeypatch):
    monkeypatch.setenv("FAKE_QR_MODE", "slow")
    assert env.act.dispatch({"action": "quality_report", "id": "ds_clean"})[0] == 200
    st, r = env.act.dispatch({"action": "quality_report", "id": "ds_aug"})
    assert st == 409 and "already running" in r["message"]
    st, r = env.act.dispatch({"action": "cancel_job", "kind": "quality_report"})
    assert st == 200
    assert wait_state(env.jobs, "quality_report").state == "cancelled"
    assert not list((Path(env.cat.cfg.store_dir) / "quality").glob("*")) or quality_summary(env.cat.cfg.store_dir, "ds_clean") is None


def test_quality_unknown_dataset_and_missing_script(env):
    assert env.act.dispatch({"action": "quality_report", "id": "nope"})[0] == 404
    os.remove(env.w.repo / "tools" / "mocap_dataset" / "quality_report.py")
    st, r = env.act.dispatch({"action": "quality_report", "id": "ds_clean"})
    assert st == 500 and "quality_report.py" in r["message"]


# ------------------------------------------------------------------------------------------------------ viewer
def test_viewer_starts_once_reuses_and_stops_its_group(env):
    url = env.viewer.ensure()
    c = calls(env)
    assert len(c) == 1 and url == f"rerun+http://127.0.0.1:{env.viewer.port}/proxy"
    assert c[0]["argv"][:4] == ["--port", str(env.viewer.port), "--bind", "127.0.0.1"] and c[0]["env"] == ["143", "1"]
    assert c[0]["pgid"] == c[0]["pid"]                                  # own session
    assert env.viewer.ensure() == url and len(calls(env)) == 1          # reused while alive
    info = env.viewer.info()
    assert info["running"] and info["pid"] == c[0]["pid"] and info["url"] == url
    assert env.viewer.stop() is True
    assert wait_dead(c[0]["pid"]) and env.viewer.info()["running"] is False
    assert env.viewer.stop() is False
    env.viewer.ensure()                                                 # a new one after close
    c = calls(env)
    assert len(c) == 2 and c[1]["pid"] != c[0]["pid"]


def test_viewer_failures_are_clear(env, monkeypatch):
    monkeypatch.setenv("FAKE_RERUN_MODE", "exit")
    with pytest.raises(ActionError) as e:
        env.viewer.ensure()
    assert e.value.status == 500 and "exited at start" in e.value.message and "no display" in e.value.message
    monkeypatch.setenv("FAKE_RERUN_MODE", "noport")
    v = RerunViewer(rerun_bin=env.viewer.rerun_bin, wait_s=1.0)
    with pytest.raises(ActionError) as e:
        v.ensure()
    assert "did not open port" in e.value.message and not v.alive()
    with pytest.raises(ActionError) as e:
        RerunViewer(rerun_bin="/nonexistent/rerun").ensure()
    assert e.value.status == 409 and "not found" in e.value.message


def test_close_rerun_action(env):
    env.viewer.ensure()
    pid = env.viewer.info()["pid"]
    st, r = env.act.dispatch({"action": "close_rerun"})
    assert st == 200 and "closed" in r["message"] and wait_dead(pid)
    assert "no Rerun viewer" in env.act.dispatch({"action": "close_rerun"})[1]["message"]


# -------------------------------------------------------------------------------------------------- open_rerun
def test_open_rerun_starts_viewer_and_runs_the_script_with_connect(env):
    st, r = env.act.dispatch({"action": "open_rerun", "id": "ds_clean", "episode": 1})
    assert st == 200 and r["viewer"]["running"] is True
    j = wait_state(env.jobs, "open_rerun")
    assert j.state == "done"
    view = json.loads((env.tmp / "view_call.json").read_text())
    a = view["argv"]
    assert a[0] == str(env.w.datasets / "ds_clean") and a[a.index("--episode") + 1] == "1"
    assert a[a.index("--connect") + 1] == env.viewer.url() and "--save" not in a and view["env"] == ["143", "1"]
    pid = env.viewer.info()["pid"]
    env.act.dispatch({"action": "open_rerun", "id": "ds_clean", "episode": 0})
    wait_state(env.jobs, "open_rerun")
    assert env.viewer.info()["pid"] == pid and len(calls(env)) == 1      # the viewer is shared by later clicks
    assert pid_alive(pid)                                                # the finished job did not take the viewer with it


def test_open_rerun_without_display_starts_nothing(env):
    env.act.display_check = lambda: False
    st, r = env.act.dispatch({"action": "open_rerun", "id": "ds_clean", "episode": 0})
    assert st == 409 and "no display" in r["message"] and calls(env) == [] and env.jobs.snapshot()[1]["state"] == "idle"


def test_open_rerun_viewer_failure_is_reported_and_no_job_starts(env, monkeypatch):
    monkeypatch.setenv("FAKE_RERUN_MODE", "exit")
    st, r = env.act.dispatch({"action": "open_rerun", "id": "ds_clean", "episode": 0})
    assert st == 500 and "exited at start" in r["message"] and env.jobs.snapshot()[1]["state"] == "idle"


def test_shutdown_stops_jobs_and_viewer(env, monkeypatch):
    monkeypatch.setenv("FAKE_QR_MODE", "slow")
    env.act.dispatch({"action": "open_rerun", "id": "ds_clean", "episode": 0})
    wait_state(env.jobs, "open_rerun")
    env.act.dispatch({"action": "quality_report", "id": "ds_clean"})
    env.jobs.get("quality_report").runner.started.wait(5.0)
    vpid, qpid = env.viewer.info()["pid"], env.jobs.get("quality_report").runner.pid
    env.jobs.shutdown(2.0)
    env.viewer.stop(2.0)
    assert wait_dead(vpid) and wait_dead(qpid)
