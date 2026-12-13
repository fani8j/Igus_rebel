"""Proto (writer thread + bounded queue) and the replay-source rules of a real target."""
import json
import os
import threading
import time

import numpy as np
import pytest

from vla_hub.robot import replay_job as J
from vla_hub.robot import run_source as S
from vla_hub.robot.linewriter import LineWriter


def test_a_stuck_reader_does_not_block_emit_and_important_lines_survive():
    r, w = os.pipe()                                              # nobody ever reads r: the pipe buffer fills up (64 KiB)
    proto = J.Proto(os.fdopen(w, "w", buffering=1))
    t0 = time.monotonic()
    for i in range(3000):
        proto.emit("progress", phase="replay", t=i * 0.1, total=300.0, q=[0.1] * 6, pad="x" * 200)
    proto.emit("plan", duration_s=1.0)
    proto.emit("await", step="confirm", nonce="abc")
    for i in range(3000):
        proto.emit("progress", phase="replay", t=i, total=1, q=[0.0] * 6, pad="x" * 200)
    proto.emit("result", status="failed", reason="x")
    assert time.monotonic() - t0 < 1.0                            # never blocked
    assert proto.w.dropped > 1000 and proto.w.dropped_important == 0
    # the reader wakes up: plan / await / result arrive, in order, progress is what was left
    f = os.fdopen(r, "r")
    got = []
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not any(o.get("event") == "result" for o in got):
        line = f.readline()
        if not line:
            break
        got.append(json.loads(line))
    ev = [o["event"] for o in got]
    assert ev.count("plan") == 1 and ev.count("await") == 1 and ev.count("result") == 1
    assert ev.index("plan") < ev.index("await") < ev.index("result")


def test_broken_pipe_marks_the_writer_broken_without_raising():
    r, w = os.pipe()
    proto = J.Proto(os.fdopen(w, "w", buffering=1))
    os.close(r)
    proto.emit("plan", x=1)
    deadline = time.monotonic() + 3
    while not proto.broken and time.monotonic() < deadline:
        proto.emit("progress", t=0)
        time.sleep(0.01)
    assert proto.broken


def test_linewriter_flush_and_ordering():
    class Slow:
        def __init__(self):
            self.lines = []

        def write(self, s):
            time.sleep(0.002)
            self.lines.append(s)

        def flush(self):
            pass
    fh = Slow()
    w = LineWriter(fh)
    for i in range(20):
        w.emit_obj({"i": i})
    assert w.flush(5.0)
    assert [json.loads(x)["i"] for x in fh.lines] == list(range(20))


# ------------------------------------------------------------------ sources on a real target
def write_queries(tmp_path, n=12, dt=0.5, joints=True, action=False, cameras=False, step=0.01, arm="arm_right", gap_at=None, jump_at=None, gap_extra=2.0):
    rows = [{"type": "meta", "mode": "run", "config": {"ros": {}, "policy": {"backend": "turbovla"}}}]
    cfg = rows[0]["config"]
    if joints:
        cfg["ros"]["joints"] = [f"{arm}_joint{i}" for i in range(1, 7)]
    if action:
        cfg["ros"]["action"] = f"/{arm}_trajectory_controller/follow_joint_trajectory"
    if cameras:
        cfg["cameras"] = {"wrist_right": {}}
        cfg["model"] = {"arm_channels": [7, 13]}
    t = 1000.0
    for i in range(n):
        t += dt + (gap_extra if gap_at == i else 0.0)
        q = np.full(6, 0.1 * 0 + step * i)
        if jump_at == i:
            q = q + np.radians(30)
        rows.append({"type": "query", "idx": i, "t_wall": t, "state": q.tolist(), "sent": False})
    d = tmp_path / "run"
    d.mkdir(exist_ok=True)
    (d / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return d


def test_real_inference_run_arm_only_from_joint_names_or_controller_action(tmp_path):
    t, q, arm, info = S.load_run(write_queries(tmp_path, action=True), "measured", real=True)
    assert arm == "arm_right" and info["arm_source"] == "joint names and controller action"
    with pytest.raises(S.RunSourceError, match="does not name arm_right"):                      # G6 round 4: joint names alone are no agreement
        S.load_run(write_queries(tmp_path), "measured", real=True)
    with pytest.raises(S.RunSourceError, match="not exactly the six joints"):
        S.load_run(write_queries(tmp_path, joints=False, action=True), "measured", real=True)
    for kw in (dict(joints=False, cameras=True), dict(joints=False)):                    # the guesses do not count
        S.load_run(write_queries(tmp_path, **kw), "measured")                               # mock/default: still tolerated
        with pytest.raises(S.RunSourceError, match="arm of this run is not known"):
            S.load_run(write_queries(tmp_path, **kw), "measured", real=True)


def test_real_inference_run_measured_only_gap_2s_step_15deg(tmp_path):
    d = write_queries(tmp_path, action=True)
    with pytest.raises(S.RunSourceError, match="measured states only"):
        S.load_run(d, "commanded", real=True)
    with pytest.raises(S.RunSourceError, match="time gap of 2.5 s > 2 s"):
        S.load_run(write_queries(tmp_path, gap_at=6, action=True), "measured", real=True)
    S.load_run(write_queries(tmp_path, gap_at=6), "measured")                                 # a mock-side load still allows up to 5 s
    with pytest.raises(S.RunSourceError, match="joint step of 30\.\d deg > 15 deg between sample 5 and 6"):
        S.load_run(write_queries(tmp_path, jump_at=5, action=True), "measured", real=True)
    S.load_run(write_queries(tmp_path, jump_at=5), "measured")                                # not checked off a real target
    S.load_run(write_queries(tmp_path, dt=1.9, action=True), "measured", real=True)                        # < 2.0 s: fine


def write_record(tmp_path, arm="arm_right", rows=None, hw="mock_components/GenericSystem", status="completed", extra=None):
    d = tmp_path / "rec"
    d.mkdir(exist_ok=True)
    rec = {"schema": "vla_hub.run/v1", "id": "20261111_x", "kind": "replay", "target": "mock", "arm": arm, "status": status,
           "hardware": {"expected": hw}, "source": {"type": "dataset", "dataset_path": "/ds", "episode": 3}, "files": {"joint_log": "joints.csv"}}
    rec.update(extra or {})
    if arm is None:
        rec.pop("arm")
    (d / "run.json").write_text(json.dumps(rec))
    lines = ["t_s,phase," + ",".join(f"q{i}" for i in range(1, 7)) + "," + ",".join(f"c{i}" for i in range(1, 7)) + ",track_err_deg"]
    for i, r in enumerate(rows if rows is not None else [(i * 0.1, "replay", i * 0.001) for i in range(40)]):
        t, ph, v = r
        lines.append(f"{t},{ph}," + ",".join([str(v)] * 6) + "," + ",".join([str(v)] * 6) + ",0.1")
    (d / "joints.csv").write_text("\n".join(lines))
    return d


def test_real_run_record_needs_its_arm_keeps_provenance_and_validates_after_the_row_filter(tmp_path):
    t, q, arm, info = S.load_run(write_record(tmp_path), "measured", real=True)
    assert arm == "arm_right" and info["origin"] == "mock" and info["status"] == "completed" and info["original_source"]["episode"] == 3
    with pytest.raises(S.RunSourceError, match="has no arm"):
        S.load_run(write_record(tmp_path, arm=None), "measured", real=True)
    # an approach phase with a big jump is dropped by the filter (replay rows only), so it must NOT trigger the step check
    rows = [(0.0, "approach", 0.0), (0.1, "approach", 1.5)] + [(0.2 + i * 0.1, "replay", 0.5 + i * 0.001) for i in range(20)]
    S.load_run(write_record(tmp_path, rows=rows), "measured", real=True)
    # a jump inside the replay rows is refused with the sample index
    rows = [(i * 0.1, "replay", 0.0 if i < 10 else 1.0) for i in range(20)]
    with pytest.raises(S.RunSourceError, match=r"between sample 10 and 11"):
        S.load_run(write_record(tmp_path, rows=rows), "measured", real=True)
    rows = [(i * 0.1 if i < 10 else i * 0.1 + 2.5, "replay", i * 0.001) for i in range(20)]
    with pytest.raises(S.RunSourceError, match="time gap"):
        S.load_run(write_record(tmp_path, rows=rows), "measured", real=True)


# ------------------------------------------------------------------ round 3: G4 / G5
def test_every_line_has_a_sequence_number_and_kept_lines_are_never_reordered_g4():
    r, w = os.pipe()                                              # a stuck reader: nothing is read until the end
    proto = J.Proto(os.fdopen(w, "w", buffering=1), maxsize=8)
    for i in range(500):
        proto.emit("progress", phase="replay", t=i, pad="x" * 400)
        if i in (100, 300):
            proto.emit("await", step="confirm", nonce=f"n{i}")
    proto.emit("result", status="completed")
    f = os.fdopen(r, "r")
    got = []
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        line = f.readline()
        if not line:
            break
        got.append(json.loads(line))
        if got[-1]["event"] == "result":
            break
    seqs = [o["seq"] for o in got]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)                       # strictly increasing: nothing overtakes anything
    ev = [o["event"] for o in got]
    assert ev.count("await") == 2 and ev[-1] == "result" and ev.index("await") < len(ev) - 1
    first_await = next(o for o in got if o["event"] == "await")
    assert all(o["seq"] < first_await["seq"] for o in got[:got.index(first_await)])


def test_a_stuck_log_file_never_blocks_log_samples_or_the_abort_g5():
    import io
    import signal
    import threading as th
    from vla_hub.robot.linewriter import AsyncFile
    gate = th.Event()

    class Stuck:
        def write(self, s):
            gate.wait()

        def flush(self):
            pass

        def close(self):
            pass
    log, rows = AsyncFile(Stuck(), droppable=False), AsyncFile(Stuck(), maxsize=50, droppable=True)
    t0 = time.monotonic()
    for i in range(20000):
        log.write(f"line {i}\n")
        rows.write(f"{i},x\n")
    assert time.monotonic() - t0 < 1.0
    assert rows.dropped > 19000 and log.dropped == 0                                  # samples drop (counted), the log never does
    from test_robot_replay_job import make_job
    import tempfile
    d = __import__("pathlib").Path(tempfile.mkdtemp())
    job, buf = make_job(d)
    job.logfh, job.csvfh = log, rows
    job.csvw = __import__("csv").writer(rows)
    hits = []
    old = signal.signal(signal.SIGINT, lambda *_: hits.append(time.monotonic()))
    try:
        t1 = time.monotonic()
        job.request_abort("stdin closed")                                             # latches + signals FIRST, then logs (non-blocking)
        assert job.abort_flag.is_set() and hits and hits[0] - t1 < 0.2 and time.monotonic() - t1 < 0.5
        job._sample({"label": "replay", "t": 0.1, "q": [0.0] * 6, "track_err_rad": None, "total": 1.0})      # a tick keeps running
    finally:
        signal.signal(signal.SIGINT, old)
        gate.set()


# ------------------------------------------------------------------ round 3: G6
def write_named(tmp_path, names, action=None, vals=None, n=12):
    rows = [{"type": "meta", "mode": "run", "config": {"ros": {"joints": names, **({"action": action} if action else {})}, "policy": {"backend": "turbovla"}}}]
    t = 1000.0
    for i in range(n):
        t += 0.5
        rows.append({"type": "query", "idx": i, "t_wall": t, "state": (vals or [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), "sent": False})
    d = tmp_path / "named"
    d.mkdir(exist_ok=True)
    (d / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return d


def test_real_run_needs_exactly_one_arms_six_joint_names_and_reorders_by_name_g6(tmp_path):
    ordered = [f"arm_left_joint{i}" for i in range(1, 7)]
    ACT = "/arm_left_trajectory_controller/follow_joint_trajectory"
    t, q, arm, info = S.load_run(write_named(tmp_path, ordered, action=ACT), "measured", real=True)
    assert arm == "arm_left" and np.allclose(q[0], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    shuffled = [ordered[i] for i in (2, 0, 1, 5, 4, 3)]                                 # state values are in the order of the names
    t, q, arm, info = S.load_run(write_named(tmp_path, shuffled, vals=[0.3, 0.1, 0.2, 0.6, 0.5, 0.4], action=ACT), "measured", real=True)
    assert np.allclose(q[0], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])                            # joint1..6 by name
    for bad in (None, [], ordered[:5], ordered[:5] + ["arm_right_joint6"], ordered + ["arm_left_joint7"], ordered[:5] + ["arm_left_joint1"],
                ["arm_left_joint1", "arm_right_joint2", "arm_left_joint3", "x", "y", "z"], [f"j{i}" for i in range(6)]):
        with pytest.raises(S.RunSourceError, match="not exactly the six joints|no usable|not known"):
            S.load_run(write_named(tmp_path, bad), "measured", real=True)


def test_a_conflicting_controller_action_is_refused_on_real_g6(tmp_path):
    ordered = [f"arm_left_joint{i}" for i in range(1, 7)]
    S.load_run(write_named(tmp_path, ordered, action="/arm_left_trajectory_controller/follow_joint_trajectory"), "measured", real=True)
    with pytest.raises(S.RunSourceError, match="conflict"):
        S.load_run(write_named(tmp_path, ordered, action="/arm_right_trajectory_controller/follow_joint_trajectory"), "measured", real=True)


def test_mock_behaviour_is_unchanged_for_incomplete_names_and_only_reordered_by_name_g6(tmp_path):
    ordered = [f"arm_right_joint{i}" for i in range(1, 7)]
    t, q, arm, info = S.load_run(write_named(tmp_path, ordered[:5] + ["arm_left_joint6"]), "measured")             # a mixed list: still tolerated off a real target
    assert arm == "arm_right" and np.allclose(q[0], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])                                 # no re-ordering when the list is not one arm's six
    shuffled = [ordered[i] for i in (5, 4, 3, 2, 1, 0)]
    t, q, arm, info = S.load_run(write_named(tmp_path, shuffled, vals=[0.6, 0.5, 0.4, 0.3, 0.2, 0.1]), "measured")
    assert np.allclose(q[0], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])                  # the one mock change: columns follow their NAMES (formerly file order)


def test_a_missing_or_unrecognised_controller_action_is_no_agreement_on_real_g6_round4(tmp_path):
    ordered = [f"arm_left_joint{i}" for i in range(1, 7)]
    for act in (None, "", "/some_other_controller/follow_joint_trajectory", "/arm_lef_trajectory_controller/x", 7):
        with pytest.raises(S.RunSourceError, match="does not name arm_left"):
            S.load_run(write_named(tmp_path, ordered, action=act or None) if not isinstance(act, int) else _named_with_action(tmp_path, ordered, act), "measured", real=True)
    S.load_run(write_named(tmp_path, ordered), "measured")                                  # a mock-side load keeps the old tolerance


def _named_with_action(tmp_path, names, action):
    d = write_named(tmp_path, names)
    lines = (d / "queries.jsonl").read_text().splitlines()
    meta = json.loads(lines[0])
    meta["config"]["ros"]["action"] = action
    (d / "queries.jsonl").write_text("\n".join([json.dumps(meta)] + lines[1:]))
    return d
