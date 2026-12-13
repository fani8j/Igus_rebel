"""Inspection (tools/cut_inspection/capture.py supervised by the UI): request validation, command line, mutual exclusion, prompts and
hold-to-confirm, STOP / unconfirmed stop, auto switch-off, shutdown, path-confined images, truth form.  Uses test/fake_capture.py (no ROS)."""
import json
import os
import threading
import shutil
import signal
import sys
import time

import pytest

from dual_cut_ui import bridge as B
from dual_cut_ui import inspection as I
from helpers import Env, HERE, write_snapshot

FAKE = os.path.join(HERE, "fake_capture.py")
REAL_TRUTH = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tools", "cut_inspection", "truth.py"))


def make_env(tmp_path, **over):
    d = tmp_path / "cutinsp"
    d.mkdir(exist_ok=True)
    shutil.copy(FAKE, d / "capture.py")
    if not (d / "truth.py").exists():
        shutil.copy(REAL_TRUTH, d / "truth.py")
    out = tmp_path / "dataset"
    out.mkdir(exist_ok=True)
    kw = dict(inspection_dir=str(d), inspection_out=str(out), inspection_domain_id=207, inspection_allow_unmounted=True)
    kw.update(over)
    e = Env(tmp_path, **kw)
    e.bridge.set_gate_values(False)                    # the CUT program stays disarmed during an inspection
    return e


@pytest.fixture
def env(tmp_path):
    e = make_env(tmp_path)
    yield e
    stop_all(e)
    e.close()


def stop_all(e):
    j = e.core.insp.job
    if j is not None and j.running():
        try:
            os.killpg(j.pid, signal.SIGKILL)           # test cleanup of a process group THIS TEST started
        except OSError:
            pass
        j.wait_ended(5)


def start(e, motion=True, **args):
    """Start an inspection; the UI-local motion switch is switched on first (as the operator would) unless motion=False."""
    body = {"stage": "before", "box_id": "boxA", "views": "all", "arms": ["left", "right"], "scale": 0.1}
    body.update(args)
    if motion and body.get("execute", True):
        e.core.inspection_dispatch("motion", {"enabled": True}, "op")
    return e.core.inspection_dispatch("start", body, "op")


def wait_for(fn, timeout=10.0, what="condition"):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = fn()
        if v:
            return v
        time.sleep(0.02)
    raise AssertionError("timeout waiting for " + what)


def wait_prompt(e, kind=None):
    def f():
        j = e.core.insp.job
        p = j.pending if j else None
        return p if p and (kind is None or p["kind"] == kind) else None
    return wait_for(f, what=f"prompt {kind}")


def wait_end(e, timeout=15.0):
    j = e.core.insp.job
    assert j.wait_ended(timeout), "inspection did not end"
    return j


def answer(e, p, ans, page="op", **extra):
    return e.core.inspection_dispatch("answer", {"job": e.core.insp.job.id, "prompt_id": p["id"], "answer": ans, **extra}, page)


def argv_of(j):
    path = os.path.join(j.job_dir, "argv.json")
    wait_for(lambda: os.path.exists(path) and os.path.getsize(path) > 0, what="argv.json")
    with open(os.path.join(j.job_dir, "argv.json")) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------- request parsing
@pytest.mark.parametrize("bad", ["", "../x", "a/b", ".hidden", "-x", "x" * 65, "a..b", "a b", "a\nb", None, 5, "é"])
def test_box_id_is_restricted(bad):
    with pytest.raises(I.ArgError):
        I.check_box_id(bad)


@pytest.mark.parametrize("over", [{"stage": "during"}, {"scale": 0.21}, {"scale": 0.0}, {"scale": float("nan")}, {"scale": "0.1"}, {"scale": True},
                                  {"views": "all;rm -rf"}, {"views": "Left Face"}, {"views": 5}, {"arms": ["middle"]}, {"arms": []}, {"arms": ["left", "left"]},
                                  {"distance": 0.05}, {"distance": 9}, {"execute": "yes"}, {"run_id": "a\nb"}, {"run_id": "x" * 301}, {"overwrite": 1}])
def test_start_args_are_validated(over):
    body = {"stage": "before", "box_id": "boxA", **over}
    with pytest.raises(I.ArgError):
        I.parse_start_args(body)


def test_arms_without_a_selected_view_are_dropped_and_a_view_of_no_selected_arm_is_refused():
    assert I.parse_start_args({"stage": "before", "box_id": "b", "views": "left_face"})["arms"] == ["left"]
    assert I.parse_start_args({"stage": "before", "box_id": "b", "views": "left_face,right_top_seam_1"})["arms"] == ["left", "right"]
    assert I.parse_start_args({"stage": "before", "box_id": "b"})["arms"] == ["left", "right"]
    with pytest.raises(I.ArgError, match="belongs to the selected arms"):
        I.parse_start_args({"stage": "before", "box_id": "b", "views": "right_face", "arms": ["left"]})


def test_command_line_is_discrete_args_never_a_shell_and_free_text_cannot_become_an_option():
    p = I.parse_start_args({"stage": "after", "box_id": "b1", "run_id": "--real", "recording_dir": "--out=/etc", "scale": 0.2, "arms": "right"})
    cmd = I.build_command(p, "py", "/x/capture.py", "/snap.json", "/data", "/ev.jsonl", False, False, None, None)
    assert "--run-id=--real" in cmd and "--recording-dir=--out=/etc" in cmd            # one token each: not options
    assert "--real" not in cmd and "--execute" in cmd and "--confirm-each" in cmd and "--no-truth-prompt" in cmd
    assert cmd[:2] == ["py", "/x/capture.py"] and "--arms=right" in cmd and "--scale=0.2000" in cmd
    cmd = I.build_command(p, "py", "/x/capture.py", "/snap.json", "/data", "/ev.jsonl", True, True, 11, 0)
    assert "--real" in cmd and "--allow-unmounted" in cmd
    assert cmd[cmd.index("--camera-domain") + 1] == "11" and cmd[cmd.index("--camera-localhost-only") + 1] == "0"
    p = I.parse_start_args({"stage": "before", "box_id": "b1", "run_id": "ignored", "execute": False})
    cmd = I.build_command(p, "py", "c", "s", "o", "e", False, False, None, None)
    assert "--execute" not in cmd and not any(c.startswith("--run-id") for c in cmd)


def test_read_new_handles_partial_lines():
    import tempfile
    with tempfile.NamedTemporaryFile("wb", delete=False) as f:
        f.write(b"one\ntw")
        path = f.name
    off, rest, lines = I._read_new(path, 0, b"")
    assert lines == ["one"] and rest == b"tw"
    with open(path, "ab") as f:
        f.write(b"o\nthree\n")
    off, rest, lines = I._read_new(path, off, rest)
    assert lines == ["two", "three"] and rest == b""
    os.unlink(path)


# ---------------------------------------------------------------------------------------------------- plan-only run, events, files
def test_plan_only_run_needs_no_motion_switch_and_reports_plan_previews(env):
    status, reply = start(env, execute=False)
    assert status == 200 and reply["ok"], reply
    j = wait_end(env)
    assert j.outcome == "planned" and j.exit_code == 0 and j.state == "ended"
    b = j.brief()
    assert sorted(b["plan_views"]) == ["left_face", "right_face"] and b["plan_views"]["left_face"]["preview_rel"] == "before/plan/preview_left_face.png"
    assert b["plan_done"]["mode"] == "plan-only" and any("PLAN ONLY" in ln for ln in b["log"])
    cmd = argv_of(j)["argv"]
    assert "--execute" not in cmd and "--real" not in cmd and "--no-truth-prompt" in cmd
    assert argv_of(j)["env_domain"] == "207"
    assert any(e["event"] == "final" and e["exit_code"] == 0 for e in j.events)
    png, ctype = env.core.inspection_image("boxA", b["plan_views"]["left_face"]["preview_rel"])
    assert ctype == "image/png" and png.startswith(b"\x89PNG")


def test_execute_flow_prompts_hold_gate_images_and_auto_off(env):
    env.bridge.gate_param_writes.clear()
    status, reply = start(env)
    assert env.core.state("op")["inspection"]["motion"]["on"] is True
    assert status == 200, reply
    j = env.core.insp.job
    # per-move prompt for the first view, with plan data and a preview
    p = wait_prompt(env, "per_move")
    assert p["label"] == "left_face" and p["arm"] == "left" and p["max_change_deg"] == 40.0 and p["preview_rel"] == "before/plan/preview_left_face.png"
    # no hold -> 400; short hold -> 400; wrong prompt id and wrong kind -> 409; nothing was written to the process
    assert answer(env, p, "go")[0] == 400 and answer(env, p, "go", hold_ms=200)[0] == 400
    assert env.core.inspection_dispatch("answer", {"job": j.id, "prompt_id": p["id"] + 7, "answer": "skip"}, "op")[0] == 409
    assert answer(env, p, "move", hold_ms=1500)[0] == 409 and answer(env, p, "ack", confirm=True)[0] == 409
    assert j.pending is not None
    # the UI-local motion switch must be ON, and every coordinator gate OFF, at the moment of the confirmation
    env.core.inspection_dispatch("motion", {"enabled": False}, "op")
    st, rep = answer(env, p, "go", hold_ms=1500)
    assert st == 409 and "inspection motion is not enabled" in rep["message"] and j.pending is not None
    env.core.inspection_dispatch("motion", {"enabled": True}, "op")
    for gate in B.GATE_PARAMS:
        env.bridge.set_gate_values(False, **{gate: True})
        st, rep = answer(env, p, "go", hold_ms=1500)
        assert st == 409 and gate in rep["message"] and j.pending is not None, gate
    env.bridge.set_gate_values(False)
    assert answer(env, p, "go", hold_ms=1500)[0] == 200
    assert j.pending is None
    assert answer(env, p, "go", hold_ms=1500)[0] == 409                     # one answer per prompt
    p2 = wait_for(lambda: (lambda q: q if q and q["id"] != p["id"] else None)(j.pending), what="next prompt")
    assert p2["label"] == "right_face"
    assert answer(env, p2, "skip")[0] == 200
    p3 = wait_for(lambda: (lambda q: q if q and q["id"] > p2["id"] else None)(j.pending), what="home prompt")
    assert p3["label"] == "home" and p3["preview_rel"] is None
    assert answer(env, p3, "go", hold_ms=1500)[0] == 200
    wait_end(env)
    assert j.outcome == "completed"
    b = j.brief()
    assert [c["view"] for c in b["captures"]] == ["left_face"] and b["captures"][0]["color_rel"] == "before/left_face_color.png"
    png, _ = env.core.inspection_image("boxA", b["captures"][0]["color_rel"])
    assert png.startswith(b"\x89PNG")
    # the motion switch is off again when the inspection ended; the coordinator's gates were never written by the inspection
    wait_for(lambda: env.core.state("op")["inspection"]["motion"]["on"] is False, what="motion switch off")
    assert env.bridge.gate_param_writes == [] and not env.bridge.names("set_gates")
    assert "--execute" in argv_of(j)["argv"] and "--confirm-each" in argv_of(j)["argv"]


def test_real_mode_passes_real_and_needs_the_typed_move_through_hold(tmp_path):
    e = make_env(tmp_path, inspection_real=True)
    try:
        assert start(e)[0] == 200
        j = e.core.insp.job
        assert "--real" in argv_of(j)["argv"]
        p = wait_prompt(e, "move_confirm_once")
        assert p["views"] == ["left_face", "right_face"]
        assert answer(e, p, "go", hold_ms=1500)[0] == 409                    # wrong answer for this kind
        assert answer(e, p, "move")[0] == 400                                # needs the hold
        assert answer(e, p, "move", hold_ms=1500)[0] == 200
        wait_prompt(e, "per_move")
        assert e.core.inspection_dispatch("stop", {}, "op")[0] == 200
        wait_end(e)
    finally:
        stop_all(e)
        e.close()


def test_decline_the_move_confirmation_ends_refused(tmp_path):
    e = make_env(tmp_path, inspection_real=True)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "move_confirm_once")
        assert answer(e, p, "decline")[0] == 200
        j = wait_end(e)
        assert j.outcome == "refused" and j.refusal == "not confirmed"
    finally:
        stop_all(e)
        e.close()


# ---------------------------------------------------------------------------------------------------- refusals and mutual exclusion
def test_execute_refused_without_the_motion_switch_but_plan_only_allowed(env):
    st, rep = start(env, motion=False)
    assert st == 409 and any("inspection motion is not enabled" in b for b in rep["blockers"])
    assert env.core.insp.job is None
    assert start(env, execute=False)[0] == 200
    wait_end(env)


def test_needs_operator_but_stop_works_from_any_page(env):
    env.core.touch("other")
    assert env.core.inspection_dispatch("start", {"stage": "before", "box_id": "x"}, "other")[0] == 403
    assert start(env)[0] == 200
    p = wait_prompt(env, "per_move")
    assert env.core.inspection_dispatch("answer", {"prompt_id": p["id"], "answer": "skip"}, "other")[0] == 403
    assert env.core.inspection_dispatch("truth_save", {"box_id": "x", "lines": {}}, "other")[0] == 403
    assert env.core.inspection_dispatch("stop", {}, "other")[0] == 200
    wait_end(env)
    assert env.core.inspection_dispatch("stop", {}, "other")[0] == 409                         # nothing running any more
    assert env.core.inspection_dispatch("nope", {}, "op")[0] == 400


@pytest.mark.parametrize("name,fields,needle", [
    ("executing", dict(state=B.STATE_EXECUTING), "EXECUTING"),
    ("stopped", dict(state=B.STATE_STOPPED, stop_latched=True, stop_reason="x"), "stop is latched"),
    ("planning", dict(state=B.STATE_PLANNING), "PLANNING"),
    ("barrier", dict(state=B.STATE_WAITING_BARRIER), "WAITING_BARRIER"),
])
def test_refused_while_the_coordinator_is_busy_or_latched(env, name, fields, needle):
    env.bridge.push_status(**fields)
    st, rep = start(env, execute=False)
    assert st == 409 and needle in rep["message"] and env.core.insp.job is None
    env.bridge.set_ready()
    env.bridge.set_gate_values(False)
    env.clock.advance(5.0)                                                                       # status older than 2 s = offline
    assert start(env, execute=False)[0] == 409


def test_before_needs_a_fresh_snapshot_after_needs_a_finished_cut(env):
    write_snapshot(env.snap, age_s=900)
    st, rep = start(env, execute=False)
    assert st == 409 and "snapshot is stale" in rep["message"]
    st, rep = start(env, stage="after", execute=False)
    assert st == 409 and "finished cut" in rep["message"]
    st, rep = start(env, stage="after", execute=False, assume_cut_done=True)              # an AFTER inspection does not need a fresh snapshot
    assert st == 200, rep
    wait_end(env)


def test_after_is_offered_when_a_run_ends_and_allowed(env):
    assert env.core.state("op")["inspection"]["after_offer"] is False
    env.bridge.push_status(state=B.STATE_EXECUTING, phase="A")
    env.bridge.push_status(state=B.STATE_IDLE)
    v = env.core.state("op")["inspection"]
    assert v["after_offer"] is True and v["cut_done"]["count"] == 1 and v["blockers"]["after"] == []
    assert start(env, stage="after", execute=False)[0] == 200
    wait_end(env)
    assert env.core.state("op")["inspection"]["after_offer"] is False
    env.bridge.push_status(state=B.STATE_EXECUTING)
    env.bridge.push_status(state=B.STATE_STOPPED, stop_latched=True)
    assert env.core.state("op")["inspection"]["cut_done"]["count"] == 1                          # a stop is not a finished cut


def test_one_job_and_mutual_exclusion_both_ways(env):
    assert start(env)[0] == 200
    wait_prompt(env)
    st, rep = start(env, box_id="boxB", execute=False)
    assert st == 409 and "already running" in rep["message"]
    assert env.act("detect")[0] == 409 and env.act("plan")[0] == 409 and env.act("detect_and_plan")[0] == 409
    assert env.act("rearm")[0] == 409 and env.bridge.count("trigger") == 0
    blockers = env.core.cut_blockers("op", 3)
    assert any("inspection is running" in b for b in blockers)
    st, rep = env.act("execute", {"plan_seq": 3})
    assert st == 409 and "inspection" in rep["message"] and not env.bridge.names("trigger")      # execute never reached the coordinator
    assert env.core.state("op")["inspection"]["job"]["state"] == "running"
    env.core.inspection_dispatch("stop", {}, "op")
    wait_end(env)


def test_inspection_refused_while_a_detect_job_runs_or_an_execute_is_in_flight(tmp_path):
    e = make_env(tmp_path, detect_mode="action")
    try:
        import threading
        ev = threading.Event()
        e.bridge.block["detect"] = ev
        assert e.act("detect")[0] == 200
        e.wait_job_started_detect()
        st, rep = start(e, execute=False)
        assert st == 409 and "detect job is running" in rep["message"]
        e.act("cancel_job")
        e.wait_job()
        ev.set()
        assert e.core._exec_lock.acquire(blocking=False)
        try:
            st, rep = start(e, execute=False)
            assert st == 409 and "in flight" in rep["message"]
        finally:
            e.core._exec_lock.release()
        assert start(e, execute=False)[0] == 200
        wait_end(e)
    finally:
        e.close()


def test_existing_stage_is_not_overwritten_without_overwrite(env):
    os.makedirs(os.path.join(env.cfg.inspection_out, "boxA", "before"))
    open(os.path.join(env.cfg.inspection_out, "boxA", "before", "left_face_color.png"), "wb").close()
    st, rep = start(env)
    assert st == 409 and rep["needs_overwrite"] is True and env.core.insp.job is None
    assert start(env, overwrite=True)[0] == 200
    env.core.inspection_dispatch("stop", {}, "op")
    wait_end(env)


def test_missing_script_or_dataset_root_is_reported(tmp_path):
    e = make_env(tmp_path)
    try:
        shutil.rmtree(e.cfg.inspection_out)
        v = e.core.state("op")["inspection"]
        assert "does not exist" in v["problem"] and v["blockers"]["before"]
        assert start(e, execute=False)[0] == 409
    finally:
        e.close()


# ---------------------------------------------------------------------------------------------------- STOP
def test_stop_sends_sigint_to_the_process_group_and_the_job_ends_stopped(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    e = make_env(tmp_path)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        assert answer(e, p, "go", hold_ms=1500)[0] == 200
        wait_for(lambda: e.core.insp.job.move and e.core.insp.job.move["phase"] == "moving", what="moving")
        t0 = time.time()
        st, rep = e.core.inspection_dispatch("stop", {}, "op")
        assert st == 200 and "STOP" in rep["message"]
        j = wait_end(e)
        assert time.time() - t0 < 5 and j.outcome == "stopped" and j.exit_code == 130
        assert j.move["phase"] == "cancelled" and j.stop_requested_at is not None
        assert os.getpgrp() != argv_of(j)["pgid"]                                  # the job had its OWN process group
    finally:
        stop_all(e)
        e.close()


def test_unconfirmed_stop_shows_the_banner_state_and_ack_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "unconf")
    e = make_env(tmp_path)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        assert answer(e, p, "go", hold_ms=1500)[0] == 200
        wait_for(lambda: e.core.insp.job.move and e.core.insp.job.move["phase"] == "moving", what="moving")
        e.core.inspection_dispatch("stop", {}, "op")
        ack = wait_prompt(e, "ack_unconfirmed")
        j = e.core.insp.job
        assert j.stop_unconfirmed and "could not confirm" in j.unconfirmed_detail and j.running()
        v = e.core.state("op")["inspection"]["job"]
        assert v["stop_unconfirmed"] is True and v["pending_prompt"]["kind"] == "ack_unconfirmed"
        assert answer(e, ack, "ack")[0] == 400                                       # explicit confirm required
        assert answer(e, ack, "go", hold_ms=1500)[0] == 409                          # not an answer to this prompt
        assert answer(e, ack, "ack", confirm=True)[0] == 200                         # works with the switch OFF too: it only removes scene objects
        wait_end(e)
        assert j.outcome == "stop_unconfirmed" and j.exit_code == 4
        assert e.core.state("op")["inspection"]["job"]["outcome"] == "stop_unconfirmed"
    finally:
        stop_all(e)
        e.close()


def test_software_stop_also_stops_the_inspection(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    e = make_env(tmp_path)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        assert answer(e, p, "go", hold_ms=1500)[0] == 200
        wait_for(lambda: e.core.insp.job.move and e.core.insp.job.move["phase"] == "moving", what="moving")
        st, reply = e.act("software_stop")
        assert st == 200 and "STOP sent to the inspection" in reply["steps"]["stop_job"]["message"]
        assert wait_end(e).outcome == "stopped"
        # a move confirmation after a STOP is refused as well
    finally:
        stop_all(e)
        e.close()


def test_move_confirmation_refused_after_stop_or_while_the_coordinator_is_not_idle(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    e = make_env(tmp_path)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        e.bridge.push_status(state=B.STATE_EXECUTING)
        st, rep = answer(e, p, "go", hold_ms=1500)
        assert st == 409 and "EXECUTING" in rep["message"]
        e.bridge.set_ready()
        e.bridge.set_gate_values(False)
        e.core.insp.job.stop_requested_at = time.time()
        st, rep = answer(e, p, "go", hold_ms=1500)
        assert st == 409 and "STOP was pressed" in rep["message"]
        e.core.insp.job.stop_requested_at = None
        e.core.inspection_dispatch("stop", {}, "op")
        wait_end(e)
    finally:
        stop_all(e)
        e.close()


# ---------------------------------------------------------------------------------------------------- shutdown
def test_shutdown_sigints_waits_and_never_kills(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    e = make_env(tmp_path)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        assert answer(e, p, "go", hold_ms=1500)[0] == 200
        wait_for(lambda: e.core.insp.job.move and e.core.insp.job.move["phase"] == "moving", what="moving")
        t0 = time.time()
        e.core.shutdown(budget_s=3.0)
        assert time.time() - t0 < 3.5
        j = e.core.insp.job
        assert j.state == "ended" and j.outcome == "stopped"
    finally:
        stop_all(e)
        e.close()


def test_shutdown_of_a_tool_that_does_not_stop_returns_in_time_and_does_not_kill_it(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "ignore_sigint")
    e = make_env(tmp_path)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        assert answer(e, p, "go", hold_ms=1500)[0] == 200
        wait_for(lambda: e.core.insp.job.move and e.core.insp.job.move["phase"] == "moving", what="moving")
        t0 = time.time()
        e.core.shutdown(budget_s=1.5)
        assert time.time() - t0 < 2.5
        j = e.core.insp.job
        assert j.alive() and j.state == "running"                                    # NOT killed: a goal on the arm is not stopped by killing the supervisor
        assert "STILL STOPPING" in e.core.insp.shutdown(0.2)
    finally:
        stop_all(e)
        e.close()


# ---------------------------------------------------------------------------------------------------- images: no traversal
@pytest.fixture
def ds(tmp_path):
    out = tmp_path / "ds"
    (out / "boxA" / "before").mkdir(parents=True)
    (out / "boxA" / "before" / "a_color.png").write_bytes(b"\x89PNG....")
    (out / "boxA" / "notes.json").write_text("{}")
    (tmp_path / "secret.png").write_bytes(b"secret")
    (out / "boxA" / "link.png").symlink_to(tmp_path / "secret.png")
    (out / "boxA" / "linkdir").symlink_to(tmp_path)
    (out / "evil").symlink_to(tmp_path)                                                # a box dir that points outside the dataset
    return str(out)


def test_images_are_served_only_inside_the_box_directory(ds):
    data, ctype = I.read_box_image(ds, "boxA", "before/a_color.png")
    assert data == b"\x89PNG...." and ctype == "image/png"
    for rel in ("../secret.png", "before/../../secret.png", "/etc/passwd", "before//a_color.png", "./before/a_color.png", "before\\a_color.png",
                "before/a_color.png\x00.png", "", "a" * 400):
        with pytest.raises(I.ArgError):
            I.read_box_image(ds, "boxA", rel)
    with pytest.raises(I.ArgError):
        I.read_box_image(ds, "boxA", "notes.json")                                     # not an image type
    for rel in ("link.png", "linkdir/secret.png", "before/missing.png"):               # symlinks that leave the box, missing files
        with pytest.raises(I.NotFound):
            I.read_box_image(ds, "boxA", rel)
    for box in ("../ds", "evil", "..", "a/b"):
        with pytest.raises((I.ArgError, I.NotFound)):
            I.read_box_image(ds, box, "secret.png")


# ---------------------------------------------------------------------------------------------------- truth form
def session(tmp_path, with_session=True):
    d = tmp_path / "dataset" / "boxT"
    d.mkdir(parents=True, exist_ok=True)
    if with_session:
        (d / "session.json").write_text(json.dumps({"lines": {"top_seam": {"length_mm": 441.0}, "left_face": {"length_mm": 310.0, "cut_path_span_mm": [75, 233]},
                                                                 "right_face": {"length_mm": 310.0}}}))
    return d


def save(e, **body):
    return e.core.inspection_dispatch("truth_save", {"box_id": "boxT", **body}, "op")


def test_truth_info_and_save_roundtrip_validated_by_truth_py(env, tmp_path):
    d = session(tmp_path)
    info = env.core.inspection_truth_info("boxT")
    assert info["lines"]["left_face"]["length_mm"] == 310.0 and info["lines"]["left_face"]["cut_path_span_mm"] == [75, 233] and info["existing"] is None
    st, rep = save(env, lines={"top_seam": {"fully_cut": True, "note": "ok"}, "left_face": {"fully_cut": False, "uncut_text": "0-45, 200-310", "note": "tape"},
                               "right_face": {"skip": True}})
    assert st == 200, rep
    doc = json.loads((d / "truth.json").read_text())
    assert doc["schema"] == "cut_inspection_truth/v1" and doc["box_id"] == "boxT" and sorted(doc["lines"]) == ["left_face", "top_seam"]
    lf = doc["lines"]["left_face"]
    assert lf["fully_cut"] is False and lf["uncut_mm"] == [[0.0, 45.0], [200.0, 310.0]] and lf["length_mm"] == 310.0 and lf["uncut_fraction"] == round(155 / 310, 4)
    assert doc["lines"]["top_seam"]["fully_cut"] is True and doc["lines"]["top_seam"]["length_mm"] == 441.0 and "FULLY CUT" in rep["summary"][0]
    assert not [n for n in os.listdir(d) if n.endswith(".tmp")]
    # the same file the interactive truth.py would have written: its own loader/summary understand it
    import importlib
    truth = I.load_truth(env.cfg.inspection_dir)
    assert "NOT fully cut" in truth.summary_text(doc, "left_face")
    # an existing truth.json needs an explicit overwrite and is backed up
    st, rep = save(env, lines={"top_seam": {"fully_cut": True}})
    assert st == 409 and rep["needs_overwrite"] is True
    old = (d / "truth.json").read_text()
    st, rep = save(env, overwrite=True, lines={"top_seam": {"fully_cut": False, "uncut_mm": [[10, 20]]}})
    assert st == 200 and rep["backup"] and open(rep["backup"]).read() == old
    assert json.loads((d / "truth.json").read_text())["lines"]["top_seam"]["uncut_mm"] == [[10.0, 20.0]]
    assert env.core.inspection_truth_info("boxT")["existing"]["lines"]["top_seam"]["fully_cut"] is False


@pytest.mark.parametrize("line,msg", [
    ({"fully_cut": False, "uncut_text": "0-50, 40-60"}, "overlap"),
    ({"fully_cut": False, "uncut_text": "300-500"}, "outside the line"),
    ({"fully_cut": False, "uncut_text": "50-40"}, "smaller than end"),
    ({"fully_cut": False, "uncut_text": "abc"}, "cannot read stretch"),
    ({"fully_cut": False, "uncut_text": ""}, "at least one uncut stretch"),
    ({"fully_cut": True, "uncut_text": "0-10"}, None),                                  # fully cut: the text is ignored (stretches are [])
    ({"fully_cut": "yes"}, "fully_cut must be"),
    ({"fully_cut": True, "length_mm": -3}, "length"),
    ({"fully_cut": True, "length_mm": float("nan")}, "length"),
    ({"fully_cut": False, "uncut_mm": [[1, 2, 3]]}, "pairs"),
    ({"fully_cut": False, "uncut_mm": [["a", 2]]}, "pairs"),
    ({"fully_cut": True, "note": "x" * 501}, "note"),
])
def test_truth_validation_uses_truth_py_and_refuses_bad_input(env, tmp_path, line, msg):
    d = session(tmp_path)
    st, rep = save(env, lines={"left_face": line})
    if msg is None:
        assert st == 200
        return
    assert st == 400 and msg in rep["message"], rep
    assert not (d / "truth.json").exists()                                              # nothing written on a refusal


def test_truth_save_other_refusals(env, tmp_path):
    session(tmp_path, with_session=False)
    assert save(env, lines={"top_seam": {"fully_cut": True}})[0] == 404                 # no session.json yet
    session(tmp_path)
    assert save(env, lines={})[0] == 400 and save(env, lines={"middle": {"fully_cut": True}})[0] == 400
    assert save(env, lines={"top_seam": {"skip": True}})[0] == 400                      # everything skipped
    assert env.core.inspection_dispatch("truth_save", {"box_id": "../x", "lines": {"top_seam": {"fully_cut": True}}}, "op")[0] == 400
    with pytest.raises(I.NotFound):
        env.core.inspection_truth_info("nobox")


# ---------------------------------------------------------------------------------------------------- coordinator gates vs inspection
@pytest.mark.parametrize("gate", list(B.GATE_PARAMS))
def test_start_and_motion_switch_are_refused_while_any_coordinator_gate_is_on(env, gate):
    env.bridge.set_gate_values(False, **{gate: True})
    st, rep = start(env, execute=False)
    assert st == 409 and gate in rep["message"] and env.core.insp.job is None
    st, rep = env.core.inspection_dispatch("motion", {"enabled": True}, "op")
    assert st == 409 and gate in rep["message"] and env.core.state("op")["inspection"]["motion"]["on"] is False
    env.bridge.set_gate_values(False)
    assert start(env, execute=False)[0] == 200
    wait_end(env)


def test_unknown_gate_state_refuses_on_real_and_warns_on_mock(tmp_path):
    e = make_env(tmp_path, inspection_real=True)
    try:
        e.bridge._gates = None
        st, rep = start(e, execute=False)
        assert st == 409 and "unknown" in rep["message"]
        assert e.core.inspection_dispatch("motion", {"enabled": True}, "op")[0] == 409
        e.bridge.set_gate_values(False)
        e.clock.advance(10)                                     # a stale read-back is unknown as well
        assert start(e, execute=False)[0] == 409
    finally:
        e.close()
    (tmp_path / "m").mkdir()
    e = make_env(tmp_path / "m")
    try:
        e.bridge._gates = None
        assert start(e, execute=False)[0] == 200                # mock: continues (a warning is logged)
        wait_end(e)
    finally:
        e.close()


def test_cut_enable_switch_is_refused_while_an_inspection_runs_but_off_is_allowed(env):
    assert start(env)[0] == 200
    wait_prompt(env)
    st, rep = env.act("set_execution_enabled", {"enabled": True})
    assert st == 409 and "inspection is running" in rep["message"] and not env.bridge.names("set_gates")
    assert env.act("set_execution_enabled", {"enabled": False})[0] == 200               # switching the cut OFF is always possible
    env.core.inspection_dispatch("stop", {}, "op")
    wait_end(env)
    assert env.act("set_execution_enabled", {"enabled": True})[0] == 200                # normal again afterwards
    env.act("set_execution_enabled", {"enabled": False})


def test_motion_switch_is_local_operator_only_and_goes_off_on_stop_end_software_stop_and_shutdown(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    e = make_env(tmp_path)
    try:
        e.core.touch("other")
        assert e.core.inspection_dispatch("motion", {"enabled": True}, "other")[0] == 403
        assert e.core.inspection_dispatch("motion", {"enabled": "yes"}, "op")[0] == 400
        assert e.core.inspection_dispatch("motion", {"enabled": True}, "op")[0] == 200
        assert not e.bridge.names("set_gates") and not e.bridge.names("trigger")           # touches no coordinator state at all
        on = lambda: e.core.state("op")["inspection"]["motion"]["on"]     # noqa: E731
        assert on() is True
        assert e.core.inspection_dispatch("stop", {}, "other")[0] == 409                   # nothing running ...
        assert on() is False                                                               # ... but a STOP press still switches it off
        e.core.inspection_dispatch("motion", {"enabled": True}, "op")
        e.act("software_stop")
        assert on() is False
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        assert answer(e, p, "go", hold_ms=1500)[0] == 200
        wait_for(lambda: e.core.insp.job.move and e.core.insp.job.move["phase"] == "moving", what="moving")
        assert on() is True
        e.core.inspection_dispatch("stop", {}, "op")
        assert on() is False
        wait_end(e)
        e.core.inspection_dispatch("motion", {"enabled": True}, "op")
        e.core.shutdown(budget_s=1.0)
        assert on() is False
        st, rep = e.core.inspection_dispatch("motion", {"enabled": True}, "op")
        assert st == 409 and "shutting down" in rep["message"]
    finally:
        stop_all(e)
        e.close()


def test_a_fresh_ui_starts_with_the_motion_switch_off(env):
    assert env.core.state("op")["inspection"]["motion"] == {"on": False, "blockers": []}


def test_state_carries_the_inspection_view(env):
    v = env.core.state("op")["inspection"]
    assert v["enabled"] and v["problem"] is None and v["real"] is False and v["job"] is None and v["blockers"]["before"] == []
    assert any("finished cut" in b for b in v["blockers"]["after"]) and v["max_scale"] == 0.20
    json.dumps(v, allow_nan=False)


# ====================================================================================================== review findings (advisor-fable)
# ---- 1: only rc 130 / -SIGINT may be "stopped"
def test_a_crash_after_a_stop_request_is_stop_unconfirmed_not_stopped(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "segv_on_sigint")
    e = make_env(tmp_path)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        assert answer(e, p, "go", hold_ms=1500)[0] == 200
        wait_for(lambda: e.core.insp.job.move and e.core.insp.job.move["phase"] == "moving", what="moving")
        e.core.inspection_dispatch("stop", {}, "op")
        j = wait_end(e)
        assert j.exit_code == -11 and j.outcome == "stop_unconfirmed" and j.stop_unconfirmed
        assert "exit code -11" in j.unconfirmed_detail
        v = e.core.state("op")["inspection"]["job"]
        assert v["outcome"] == "stop_unconfirmed" and v["stop_unconfirmed"] is True          # the page shows the E-STOP banner for this
    finally:
        stop_all(e)
        e.close()


def test_exit_code_to_outcome_mapping_after_a_stop_request(tmp_path):
    def outcome(rc, stop, execute=True, unconf=False):
        j = I.InspectionJob("j", {"stage": "before", "box_id": "b", "execute": execute}, [], str(tmp_path), {}, str(tmp_path / "jd"), str(tmp_path), False)
        os.makedirs(j.job_dir, exist_ok=True)
        j.stop_requested_at = 1.0 if stop else None
        j.stop_unconfirmed = unconf
        j._proc = type("P", (), {"wait": lambda self: rc, "stdin": None})()
        j._wait()
        return j.outcome
    assert outcome(130, True) == "stopped" and outcome(-signal.SIGINT, True) == "stopped"
    for rc in (-11, -9, 1, 2, 3, 7):
        assert outcome(rc, True) == "stop_unconfirmed", rc
    assert outcome(4, True) == "stop_unconfirmed" and outcome(0, True, unconf=True) == "stop_unconfirmed"
    assert outcome(0, True) == "completed" and outcome(0, True, execute=False) == "planned"             # the stop came too late: finished normally
    assert outcome(2, False) == "refused" and outcome(1, False) == "failed" and outcome(-9, False) == "failed"


# ---- 3: Enable execution vs inspection start
def test_enable_execution_and_inspection_start_cannot_both_win(env):
    ev = threading.Event()
    env.bridge.block["gates_true"] = ev
    t = threading.Thread(target=lambda: env.act("set_execution_enabled", {"enabled": True}), daemon=True)
    t.start()
    wait_for(lambda: env.core._ui_gates_on, what="enable in flight")
    # the read-back still says false (the write has not returned), but the UI knows it is arming the gates
    st, rep = start(env, execute=False)
    assert st == 409 and "switched ON by this UI" in rep["message"] and env.core.insp.job is None
    assert env.core.inspection_dispatch("motion", {"enabled": True}, "op")[0] == 409
    ev.set()
    t.join(5)
    assert env.core._ui_gates_on is True and start(env, execute=False)[0] == 409           # now the read-back says on as well
    assert env.act("set_execution_enabled", {"enabled": False})[0] == 200
    assert env.core._ui_gates_on is False and start(env, execute=False)[0] == 200
    wait_end(env)


def test_failed_off_write_keeps_the_inspection_blocked(env):
    env.act("set_execution_enabled", {"enabled": True})
    env.bridge.fail_false = True
    env.act("set_execution_enabled", {"enabled": False})
    env.bridge.set_gate_values(False)                         # even if the read-back claims off: the off write was never confirmed
    st, rep = start(env, execute=False)
    assert st == 409 and "not confirmed off" in rep["message"]
    env.bridge.fail_false = False
    env.act("set_execution_enabled", {"enabled": False})
    assert start(env, execute=False)[0] == 200
    wait_end(env)


def test_enable_refuses_and_closes_the_gates_if_an_inspection_appeared_during_the_write(env, monkeypatch):
    calls = []

    def running():
        calls.append(1)
        return len(calls) >= 2                                # not running at the check under the lock, running after the write
    monkeypatch.setattr(env.core.insp, "running", running)
    st, rep = env.act("set_execution_enabled", {"enabled": True})
    assert st == 409 and "an inspection started while enabling" in rep["message"]
    assert env.bridge.gate_param_writes[-1][0] is False and env.core._ui_gates_on is False


# ---- 5: a plan made before an executing inspection is stale
def test_cut_needs_a_new_plan_after_an_executing_inspection(env):
    env.bridge.set_ready(plan_seq=3)
    env.bridge.set_gate_values(False)
    assert not any("moved by an inspection" in b for b in env.core.cut_blockers("op", 3))
    assert start(env, execute=False)[0] == 200                            # plan only: nothing moves, the plan stays good
    wait_end(env)
    assert not any("moved by an inspection" in b for b in env.core.cut_blockers("op", 3))
    assert start(env)[0] == 200
    p = wait_prompt(env, "per_move")
    assert any("moved by an inspection" in b and "plan again" in b for b in env.core.cut_blockers("op", 3))
    env.core.inspection_dispatch("stop", {}, "op")
    wait_end(env)
    assert any("moved by an inspection" in b for b in env.core.cut_blockers("op", 3))        # still stale after it ended
    st, rep = env.act("execute", {"plan_seq": 3})
    assert st == 409 and "plan again" in rep["message"] and not env.bridge.names("trigger")
    env.bridge.push_status(state=B.STATE_PLANNED, plan_seq=4, plan_retained=True, phase_validated=True)   # a NEW plan
    assert not any("moved by an inspection" in b for b in env.core.cut_blockers("op", 4))
    # and a plan that is dropped (rearm) clears it too
    assert start(env)[0] == 200
    wait_prompt(env, "per_move")
    env.core.inspection_dispatch("stop", {}, "op")
    wait_end(env)
    env.bridge.push_status(state=B.STATE_IDLE, plan_seq=4, plan_retained=False)
    env.bridge.push_status(state=B.STATE_PLANNED, plan_seq=4, plan_retained=True, phase_validated=True)
    assert not any("moved by an inspection" in b for b in env.core.cut_blockers("op", 4))


# ---- nits
def test_answer_needs_the_job_id_and_recording_dir_is_confined(env):
    assert start(env)[0] == 200
    p = wait_prompt(env, "per_move")
    st, rep = env.core.inspection_dispatch("answer", {"prompt_id": p["id"], "answer": "skip"}, "op")
    assert st == 400 and "job" in rep["message"] and env.core.insp.job.pending is not None
    assert env.core.inspection_dispatch("answer", {"job": "other", "prompt_id": p["id"], "answer": "skip"}, "op")[0] == 409
    env.core.inspection_dispatch("stop", {}, "op")
    wait_end(env)
    for bad in ("relative/dir", "/home/x/../../etc", "/etc", "/tmp/rec", "/home//x", "/media/../etc"):
        st, rep = start(env, stage="after", execute=False, assume_cut_done=True, recording_dir=bad)
        assert st == 400 and "recording_dir" in rep["message"], bad
    ok = os.path.expanduser("~/rosbags/cut1")
    assert start(env, stage="after", execute=False, assume_cut_done=True, recording_dir=ok)[0] == 200
    wait_end(env)


def test_job_answer_refuses_motion_once_stop_was_requested_even_if_the_core_check_is_bypassed(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    e = make_env(tmp_path)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        j = e.core.insp.job
        j.stop_requested_at = time.time()
        ok, msg = j.answer(p["id"], "go")
        assert ok is False and "STOP was pressed" in msg and j.pending is not None
        assert j.answer(p["id"], "skip")[0] is True                                   # non-motion answers are still fine
        j.stop_requested_at = None
        e.core.inspection_dispatch("stop", {}, "op")
        wait_end(e)
    finally:
        stop_all(e)
        e.close()


# ---- 4: orphan after a UI restart
def second_ui(e):
    from dual_cut_ui.core import UiCore
    core2 = UiCore(e.bridge, e.cfg, clock=e.clock)
    core2.touch("op")
    return core2


def marker(e):
    return os.path.join(e.cfg.inspection_out, I.MARKER_NAME)


def test_marker_is_written_while_the_child_runs_and_removed_when_it_is_reaped(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    e = make_env(tmp_path)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        m = json.load(open(marker(e)))
        j = e.core.insp.job
        assert m["pid"] == j.pid == m["pgid"] and m["start_ticks"] == I.proc_start_ticks(j.pid) and m["script"].endswith("capture.py")
        assert m["box_id"] == "boxA" and m["stage"] == "before" and m["events_path"] == j.events_path
        e.core.inspection_dispatch("stop", {}, "op")
        wait_end(e)
        wait_for(lambda: not os.path.exists(marker(e)), what="marker removed")
    finally:
        stop_all(e)
        e.close()


def test_live_orphan_blocks_everything_and_stop_sends_sigint_to_the_recorded_pgid_only(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "slow")
    e = make_env(tmp_path)
    try:
        assert start(e)[0] == 200
        p = wait_prompt(e, "per_move")
        j = e.core.insp.job
        core2 = second_ui(e)                                  # "the UI restarted": a new core finds the marker of the running child
        ov = core2.state("op")["inspection"]
        assert ov["orphan"]["pid"] == j.pid and ov["orphan"]["pgid"] == j.pid and ov["orphan"]["box_id"] == "boxA" and core2.insp.running()
        assert any("ORPHAN" in b for b in ov["blockers"]["before"]) and any("ORPHAN" in b for b in ov["blockers"]["after"])
        for a in ("detect", "plan", "detect_and_plan", "rearm"):
            assert core2.dispatch(a, {}, "op")[0] == 409, a
        st, rep = core2.dispatch("set_execution_enabled", {"enabled": True}, "op")
        assert st == 409 and "inspection is running" in rep["message"]
        assert any("inspection is running" in b for b in core2.cut_blockers("op", 3))
        st, rep = core2.inspection_dispatch("start", {"stage": "before", "box_id": "boxB", "execute": False}, "op")
        assert st == 409 and "ORPHAN" in rep["message"]
        # STOP: exactly the recorded process group, SIGINT; the kill is mocked here
        sent = []
        monkeypatch.setattr(I.os, "killpg", lambda pg, sig: sent.append((pg, sig)))
        st, rep = core2.inspection_dispatch("stop_orphan", {}, "anybody")             # no operator needed, like STOP
        assert st == 200 and sent == [(j.pid, signal.SIGINT)] and "orphan" in rep["message"]
        sent.clear()
        monkeypatch.undo()
        monkeypatch.setenv("FAKE_MODE", "slow")
        # what happens when it ends: the orphan disappears from the state, the marker goes, the end is reported with its exit code
        e.core.inspection_dispatch("stop", {}, "op")                                   # the real stop is sent through the old core's handle
        wait_end(e)
        assert core2.insp.orphan_view() is None and core2.insp.running() is False
        end = core2.state("op")["inspection"]["orphan_end"]
        assert end["exit_code"] == 130 and "has ended with exit code 130" in end["message"]
        assert not os.path.exists(marker(e))
        assert core2.inspection_dispatch("stop_orphan", {}, "op")[0] == 409
        assert start(e, execute=False)[0] == 200 and wait_end(e)
    finally:
        stop_all(e)
        e.close()


def spawn_quick(tmp_path):
    import subprocess
    pr = subprocess.Popen([sys.executable, "-c", "pass"])
    pr.wait()
    return pr.pid


def test_stale_and_reused_pid_markers_are_removed_with_a_log_line(tmp_path, caplog_lines):
    out = tmp_path / "ds"
    out.mkdir()
    base = {"pgid": 1, "script": "/x/capture.py", "events_path": str(out / "e.jsonl"), "box_id": "b", "stage": "before", "job_id": "j", "started_at": 1.0}

    def put(**over):
        m = dict(base, **over)
        (out / I.MARKER_NAME).write_text(json.dumps(m))

    def recover():
        return I.InspectionManager().recover(str(out))
    dead = spawn_quick(tmp_path)
    put(pid=dead, start_ticks=1)                                                        # dead pid
    assert recover() is None and not (out / I.MARKER_NAME).exists() and any("process is gone" in x for x in caplog_lines)
    me = os.getpid()
    put(pid=me, start_ticks=I.proc_start_ticks(me) + 12345, script=sys.argv[0] or "x")  # a live pid with another start time = reused
    assert recover() is None and not (out / I.MARKER_NAME).exists() and any("pid reused" in x for x in caplog_lines)
    put(pid=me, start_ticks=I.proc_start_ticks(me), script="/x/capture.py")             # same process but not capture.py (cmdline mismatch)
    assert recover() is None and not (out / I.MARKER_NAME).exists()
    put(pid=me, start_ticks=I.proc_start_ticks(me), script=I.proc_cmdline(me)[0], pgid=os.getpgid(me) + 1)    # right process, wrong process group
    assert recover() is None and not (out / I.MARKER_NAME).exists()
    (out / I.MARKER_NAME).write_text("{not json")
    assert recover() is None and not (out / I.MARKER_NAME).exists()
    put(pid=me, start_ticks=I.proc_start_ticks(me), script=I.proc_cmdline(me)[0], pgid=os.getpgid(me))      # all four match -> an orphan (not killed here)
    o = recover()
    assert o is not None and o.verify() and (out / I.MARKER_NAME).exists()


def test_orphan_sigint_re_verifies_and_refuses_a_reused_pid(tmp_path, monkeypatch):
    me = os.getpid()
    m = {"pid": me, "pgid": os.getpgid(me), "start_ticks": I.proc_start_ticks(me) + 99, "script": I.proc_cmdline(me)[0]}
    o = I.Orphan(m)
    sent = []
    monkeypatch.setattr(I.os, "killpg", lambda pg, sig: sent.append((pg, sig)))
    ok, msg = o.sigint()
    assert ok is False and "gone" in msg and sent == []                              # the pid now belongs to something else: nothing is signalled
    o.ticks = I.proc_start_ticks(me)
    assert o.sigint()[0] is True and sent == [(os.getpgid(me), signal.SIGINT)]


@pytest.fixture
def caplog_lines():
    import logging

    class H(logging.Handler):
        def __init__(self):
            super().__init__(logging.INFO)
            self.lines = []

        def emit(self, r):
            self.lines.append(r.getMessage())
    h = H()
    log = logging.getLogger("dual_cut_ui")
    log.addHandler(h)
    old = log.level
    log.setLevel(logging.INFO)
    yield h.lines
    log.removeHandler(h)
    log.setLevel(old)


def test_parallel_arg_validation_and_command():
    base = {"stage": "after", "box_id": "b", "views": "left_face,right_face"}
    p = I.parse_start_args({**base, "parallel": True})
    assert p["parallel"] is True and p["arms"] == ["left", "right"]
    cmd = I.build_command(p, "py", "/x/capture.py", "/snap.json", "/data", "/ev.jsonl", False, False, None, None)
    assert "--parallel" in cmd and "--execute" in cmd
    assert I.parse_start_args(base)["parallel"] is False
    for bad in ({"parallel": "yes"}, {"parallel": True, "views": "all"}, {"parallel": True, "views": "left_face"},
                {"parallel": True, "views": "left_face,left_top_seam_1"}, {"parallel": True, "arms": ["left"]}):
        with pytest.raises(I.ArgError):
            I.parse_start_args({**base, **bad})


def test_approve_all_replaces_confirm_each():
    base = {"stage": "after", "box_id": "b", "views": "left_face,right_face"}
    p = I.parse_start_args({**base, "approve_all": True})
    cmd = I.build_command(p, "py", "/x/capture.py", "/snap.json", "/data", "/ev.jsonl", True, False, None, None)
    assert "--approve-all" in cmd and "--confirm-each" not in cmd and "--execute" in cmd
    p = I.parse_start_args(base)
    assert p["approve_all"] is False
    cmd = I.build_command(p, "py", "/x/capture.py", "/snap.json", "/data", "/ev.jsonl", True, False, None, None)
    assert "--confirm-each" in cmd and "--approve-all" not in cmd
    with pytest.raises(I.ArgError):
        I.parse_start_args({**base, "approve_all": "yes"})


def test_allow_no_before_flag():
    base = {"stage": "after", "box_id": "b", "views": "left_face,right_face"}
    args = ("py", "/x/capture.py", "/snap.json", "/data", "/ev.jsonl", False, False, None, None)
    p = I.parse_start_args(base)
    assert p["allow_no_before"] is False
    assert "--allow-no-before" not in I.build_command(p, *args)
    p = I.parse_start_args({**base, "allow_no_before": True})
    assert p["allow_no_before"] is True and "--allow-no-before" in I.build_command(p, *args)
    pb = I.parse_start_args({"stage": "before", "box_id": "b", "allow_no_before": True})
    assert "--allow-no-before" not in I.build_command(pb, *args)            # only for stage after
    for bad in ("yes", 1):
        with pytest.raises(I.ArgError):
            I.parse_start_args({**base, "allow_no_before": bad})
