"""capture.py --events: the additive machine-readable stream (cin_events.py).  Observation only: terminal behaviour without --events
is unchanged, and a broken events file never reaches the motion code."""
import json
import os

import pytest

import cin_events as ev
from conftest import LEFT_CALIB, SNAPSHOTS

pytest.importorskip("rclpy")
import capture as C                      # noqa: E402
import cin_io as cio                     # noqa: E402
from test_main_unconfirmed import FakeIO, argv, prepare   # noqa: E402


def read(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


@pytest.fixture(autouse=True)
def reset_events():
    yield
    C.EV = ev.NullEvents()
    C._PROMPT_N[0] = 0


def test_eventlog_writes_flushed_json_lines_with_increasing_seq(tmp_path):
    p = str(tmp_path / "sub" / "e.jsonl")
    log = ev.EventLog(p)
    log.emit("a", x=1)
    log.emit("b", nan=float("nan"), arr=[1.0, float("inf")], nested={"k": (1, 2)})
    rows = read(p)                                       # readable BEFORE close: every line is flushed
    assert [r["event"] for r in rows] == ["a", "b"] and [r["seq"] for r in rows] == [1, 2]
    assert rows[1]["nan"] is None and rows[1]["arr"] == [1.0, None] and rows[1]["nested"] == {"k": [1, 2]}
    log.close()
    log.emit("late")                                    # after close: silently ignored
    assert len(read(p)) == 2


def test_eventlog_failure_never_raises_and_disables_itself(tmp_path):
    log = ev.EventLog(str(tmp_path / "e.jsonl"))
    log._f.close()                                      # simulate a dead file
    log.emit("x")                                       # must not raise
    log.emit("y")
    assert log._failed


def test_answer_classes():
    assert ev.answer_class("per_move", "") == "go" and ev.answer_class("per_move", " ") == "other"
    assert ev.answer_class("per_move", "s") == "skip" and ev.answer_class("per_move", "Q") == "quit"
    assert ev.answer_class("move_confirm_once", "MOVE") == "move" and ev.answer_class("move_confirm_once", "move") == "other"
    assert ev.answer_class("ack_unconfirmed", "ACK") == "ack" and ev.answer_class("ack_unconfirmed", "x") == "other"


def test_ask_without_events_is_exactly_io_prompt(monkeypatch):
    calls = []

    class IO:
        def prompt(self, text, quit_on_q=True):
            calls.append((text, quit_on_q))
            return "x"
    assert C.ask(IO(), "per_move", "t1") == "x" and C.ask(IO(), "ack_unconfirmed", "t2", quit_on_q=False) == "x"
    assert calls == [("t1", True), ("t2", False)]


def test_ask_move_emits_prompt_per_try_with_plan_data_and_class(monkeypatch, tmp_path):
    C.EV = ev.EventLog(str(tmp_path / "e.jsonl"))
    args = C.build_parser().parse_args(["--stage", "before", "--box-id", "b", "--out", str(tmp_path)])
    run = C.Run(args)
    os.makedirs(os.path.join(run.sdir, "plan"))
    open(os.path.join(run.sdir, "plan", "preview_left_face.png"), "wb").close()
    io = FakeIO()
    io.answers = ["x", " ", ""]                       # two non-answers, then go
    run.io = io
    assert run.ask_move("left", "left_face", {"duration_s": 12.34, "max_change_deg": 56.78}) == "go"
    rows = read(str(tmp_path / "e.jsonl"))
    prompts = [r for r in rows if r["event"] == "prompt"]
    assert len(prompts) == 3 and len({p["id"] for p in prompts}) == 3
    p = prompts[0]
    assert p["kind"] == "per_move" and p["arm"] == "left" and p["label"] == "left_face" and p["duration_s"] == 12.3 and p["max_change_deg"] == 56.8
    assert p["preview"].endswith("plan/preview_left_face.png")
    assert [r["answer_class"] for r in rows if r["event"] == "prompt_answered"] == ["other", "other", "go"]
    # home has no preview
    run.io.answers = ["s"]
    assert run.ask_move("left", "home", {"duration_s": 1, "max_change_deg": 2}) == "skip"
    assert "preview" not in [r for r in read(str(tmp_path / "e.jsonl")) if r["event"] == "prompt"][-1]


def test_confirm_move_event_real_only_and_mock_silent(tmp_path):
    C.EV = ev.EventLog(str(tmp_path / "e.jsonl"))
    io = FakeIO()
    io.answers = ["MOVE"]
    C.confirm_move(io, "mock", ["a"])
    assert read(str(tmp_path / "e.jsonl")) == [] and io.prompts == []
    C.confirm_move(io, "real", ["left_face", "right_face"])
    rows = read(str(tmp_path / "e.jsonl"))
    assert rows[0]["event"] == "prompt" and rows[0]["kind"] == "move_confirm_once" and rows[0]["views"] == ["left_face", "right_face"]
    assert rows[1]["answer_class"] == "move"
    io.answers = ["nope"]
    with pytest.raises(SystemExit, match="not confirmed"):
        C.confirm_move(io, "real", ["x"])


def test_say_warning_becomes_event_only_for_warning_lines(tmp_path, capsys):
    C.EV = ev.EventLog(str(tmp_path / "e.jsonl"))
    C.say("normal line")
    C.say("WARNING: scene frame skipped")
    C.say("\nWARNING: x")
    rows = read(str(tmp_path / "e.jsonl"))
    assert [r["event"] for r in rows] == ["warning", "warning"] and rows[0]["message"] == "WARNING: scene frame skipped"
    assert "normal line" in capsys.readouterr().out                    # terminal output unchanged


def test_main_unconfirmed_stop_stream_ends_with_ack_and_final_4(monkeypatch, tmp_path):
    prepare(monkeypatch, C.StopUnconfirmed("left_face: stop not confirmed"), ["ACK"])
    p = str(tmp_path / "events.jsonl")
    assert C.main(argv(tmp_path, "--events", p)) == 4
    rows = read(p)
    names = [r["event"] for r in rows]
    assert names[0] == "stage_start" and names[-1] == "final" and rows[-1]["exit_code"] == 4
    assert "stop_unconfirmed" in names and "ack_result" in names
    pr = next(r for r in rows if r["event"] == "prompt")
    assert pr["kind"] == "ack_unconfirmed"
    assert next(r for r in rows if r["event"] == "ack_result")["removed"] is True
    st = rows[0]
    assert st["stage"] == "before" and st["box_id"] == "b" and st["execute"] is False and st["real"] is False and st["pid"] == os.getpid()
    assert FakeIO.instances[0].removed == 1


def test_main_without_events_writes_nothing_and_behaves_the_same(monkeypatch, tmp_path, capsys):
    prepare(monkeypatch, C.StopUnconfirmed("x"), ["no"])
    assert C.main(argv(tmp_path)) == 4
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".jsonl")]
    assert "STOP UNCONFIRMED - USE THE E-STOP" in capsys.readouterr().out
    assert isinstance(C.EV, ev.NullEvents)


def test_argument_refusal_is_in_the_stream_with_final(monkeypatch, tmp_path):
    monkeypatch.setenv("ROS_DOMAIN_ID", "207")
    p = str(tmp_path / "events.jsonl")
    with pytest.raises(SystemExit, match="REFUSED"):
        C.main(argv(tmp_path, "--events", p, "--distance", "5"))
    rows = read(p)
    assert rows[0]["event"] == "refusal" and "REFUSED" in rows[0]["message"] and rows[-1] == {**rows[-1], "event": "final", "exit_code": 1}


def test_run_refusal_systemexit_and_user_stop_exit_codes_in_final(monkeypatch, tmp_path):
    for exc, rc in ((SystemExit("REFUSED: the right arm is not at home"), 2), (cio.UserStop("SIGINT"), 130), (RuntimeError("x"), 1)):
        prepare(monkeypatch, exc, [])
        p = str(tmp_path / f"e{rc}.jsonl")
        assert C.main(argv(tmp_path, "--events", p)) == rc
        rows = read(p)
        assert rows[-1]["event"] == "final" and rows[-1]["exit_code"] == rc
        if rc == 2:
            assert any(r["event"] == "refusal" and "not at home" in r["message"] for r in rows)


def test_unwritable_events_path_is_refused_before_anything(monkeypatch, tmp_path):
    monkeypatch.setenv("ROS_DOMAIN_ID", "207")
    monkeypatch.setattr(cio, "IO", lambda *a: (_ for _ in ()).throw(AssertionError("IO must not be created")))
    bad = tmp_path / "file"
    bad.write_text("x")
    with pytest.raises(SystemExit, match="cannot open the --events file"):
        C.main(argv(tmp_path, "--events", str(bad / "e.jsonl")))


# ---------------------------------------------------------------------------------------------- move events through run_move (stub IO)
def _moves(path):
    return [(r["event"], r.get("label"), r.get("reason")) for r in read(path) if r["event"].startswith("move_")]


def test_run_move_emits_start_sent_finished_and_skip(tmp_path):
    from test_guard import GOAL, run_move_setup
    C.EV = ev.EventLog(str(tmp_path / "e.jsonl"))
    r, _ = run_move_setup([""])
    r.io.exec_result = {"sent": True, "reason": None, "error_code": 0, "stop_confirmed": None, "terminal_status": 4}
    r.io.on_execute = lambda: r.io.q.__setitem__("left", GOAL.copy())
    assert r.run_move("left", "v", GOAL, True)
    assert _moves(str(tmp_path / "e.jsonl")) == [("move_start", "v", None), ("move_sent", "v", None), ("move_finished", "v", None)]
    r, _ = run_move_setup(["s"])
    assert r.run_move("left", "w", GOAL, True) is False
    assert _moves(str(tmp_path / "e.jsonl"))[-1] == ("move_skipped", "w", None)


def test_run_move_emits_cancelled_with_reason_and_unconfirmed(tmp_path):
    from test_guard import GOAL, run_move_setup
    C.EV = ev.EventLog(str(tmp_path / "e.jsonl"))
    r, _ = run_move_setup([""])
    r.io.exec_result = {"sent": True, "reason": "the right arm moved", "error_code": 0, "stop_confirmed": True, "terminal_status": 5}
    with pytest.raises(Exception):
        r.run_move("left", "v", GOAL, True)
    assert ("move_cancelled", "v", "the right arm moved") in _moves(str(tmp_path / "e.jsonl"))
    r, _ = run_move_setup([""])
    r.io.exec_result = {"sent": True, "reason": "stop", "error_code": 0, "stop_confirmed": False, "terminal_status": None}
    with pytest.raises(C.StopUnconfirmed):
        r.run_move("left", "u", GOAL, True)
    rows = [x for x in read(str(tmp_path / "e.jsonl")) if x["event"] == "move_cancelled" and x["label"] == "u"]
    assert rows and rows[0]["stop_confirmed"] is False


def test_run_move_refusal_in_the_gates_is_move_failed_and_nothing_sent(tmp_path):
    from test_guard import GOAL, run_move_setup
    C.EV = ev.EventLog(str(tmp_path / "e.jsonl"))
    r, _ = run_move_setup([""])
    r.io.on_prompt = lambda: setattr(r.io, "coord", (4, r.io.now, False))
    with pytest.raises(SystemExit, match="EXECUTING"):
        r.run_move("left", "v", GOAL, True)
    names = [m[0] for m in _moves(str(tmp_path / "e.jsonl"))]
    assert names == ["move_start", "move_failed"] and r.io.executed == 0
