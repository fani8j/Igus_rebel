import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from vla_hub.robot import run_source as S

REAL_RUNS = Path("/media/farhan/My Passport/igus_nvidia/groot/runs")
T0 = 1_794_246_594.0
BASE = np.array([0.1, 0.4, 1.1, 0.3, -0.9, 0.15])


def meta(backend="groot", joints=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"), cams=("head", "wrist_right"),
         action="/rebel_arm_trajectory_controller/follow_joint_trajectory", **extra):
    cfg = {"policy": {"backend": backend}, "ros": {"joints": list(joints), "action": action},
           "cameras": {c: {} for c in cams}, "model": {"fps": 15.0, "chunk_len": 16},
           "execution": {"horizon": 8, "max_joint_vel": 0.1}}
    cfg.update(extra)
    return {"type": "meta", "mode": "execute", "config": cfg}


def state_at(t):
    return (BASE + 0.05 * np.sin(t / 5.0) * np.arange(1, 7) / 6).tolist()


def groot_query(i, t, sent=True, n=8):
    s = np.asarray(state_at(t))
    chunk = (s + (np.arange(1, 17)[:, None] * 0.004) * np.ones(6)).tolist()
    r = {"type": "query", "idx": i, "t_wall": T0 + t, "mode": "execute", "state": s.tolist(), "latency_ms": 100.0,
         "state_at_send": s.tolist(), "chunk": chunk, "sent": sent}
    if sent:
        r["exec"] = {"n_points": n, "duration_s": 0.6, "nominal_s": 0.533, "stretch": 1.1}
    return r


def write(path, rows, garbage=False, end=True):
    lines = [json.dumps(r) for r in rows]
    if garbage:
        lines.insert(3, "{this is not json")
        lines.insert(5, "")
        lines.insert(6, "[1, 2, 3]")
    if end:
        lines.append(json.dumps({"type": "end", "code": 130, "reason": "signal 2"}))
    path.write_text("\n".join(lines) + "\n")
    return path


def run_dir(tmp_path, rows, **kw):
    d = tmp_path / "run"
    d.mkdir()
    write(d / "queries.jsonl", rows, **kw)
    return d


def groot_rows(n=20, dt=0.75, **kw):
    return [meta(**kw)] + [groot_query(i + 1, i * dt) for i in range(n)]


def test_measured_groot_arm_from_camera_keys(tmp_path):
    d = run_dir(tmp_path, groot_rows())
    t, q, arm, info = S.load_run(d, "measured")
    assert q.shape == (20, 6) and t[0] == 0.0 and t[-1] == pytest.approx(19 * 0.75)
    assert arm == "arm_right" and "camera" in info["arm_source"] and info["backend"] == "groot" and info["has_end_record"]
    assert np.allclose(q[3], state_at(3 * 0.75))


@pytest.mark.parametrize("kw,arm,how", [
    (dict(joints=[f"arm_left_joint{i}" for i in range(1, 7)], cams=("head", "wrist_right")), "arm_left", "joint names"),
    (dict(action="/arm_right_trajectory_controller/follow_joint_trajectory", cams=("head", "wrist_left")), "arm_right", "controller"),
    (dict(cams=("head", "wrist_left")), "arm_left", "camera"),
    (dict(cams=("head",)), None, "not determinable"),
])
def test_arm_detection(tmp_path, kw, arm, how):
    d = run_dir(tmp_path, groot_rows(**kw))
    _, _, a, info = S.load_run(d, "measured")
    assert a == arm and how in info["arm_source"]


def test_commanded_groot_stitches_sent_segments_on_the_wall_clock(tmp_path):
    d = run_dir(tmp_path, groot_rows(n=10))
    t, q, arm, info = S.load_run(d, "commanded")
    assert info["command_from"] == ["chunk[:n_points]"] and len(t) == 1 + 10 * 8
    assert np.all(np.diff(t) > 0) and t[0] == 0.0
    # first sample = state_at_send of the first sent query (t = 0 at t_wall + latency); the segment ends exec.duration_s later
    assert np.allclose(q[0], state_at(0.0))
    assert t[8] == pytest.approx(0.6, abs=1e-5)
    first = groot_query(1, 0.0)
    assert np.allclose(q[8], np.asarray(first["chunk"])[7])            # last point of the segment = chunk[n_points - 1]
    assert t[9] == pytest.approx(0.75 + 0.6 / 8, abs=1e-5)             # next segment starts at its own t_wall + latency


def test_commanded_skips_unsent_and_refuses_when_nothing_was_sent(tmp_path):
    rows = [meta()] + [groot_query(i + 1, i * 0.75, sent=(i % 2 == 0)) for i in range(12)]
    _, q, _, info = S.load_run(run_dir(tmp_path, rows), "commanded")
    assert info["n_sent"] == 6 and len(q) == 1 + 6 * 8
    d2 = tmp_path / "obs"
    d2.mkdir()
    write(d2 / "queries.jsonl", [meta()] + [groot_query(i + 1, i * 0.75, sent=False) for i in range(10)])
    with pytest.raises(S.RunSourceError, match="no sent query"):
        S.load_run(d2, "commanded")
    t, q, *_ = S.load_run(d2, "measured")                    # measured still works for an observe run
    assert len(t) == 10


def test_turbovla_act_and_chunk_records(tmp_path):
    rows = [meta(backend="turbovla")]
    for i in range(30):
        s = np.asarray(state_at(i * 0.2))
        rows.append({"type": "query", "idx": str(i), "t_wall": T0 + i * 0.2, "backend": "turbovla", "state": s.tolist(), "latency_ms": 20,
                     "state_at_send": s.tolist(), "ensemble": {"target": (s + 0.001).tolist()}, "sent": True,
                     "exec": {"n_points": 1, "duration_s": 0.11}})
    t, q, arm, info = S.load_run(run_dir(tmp_path, rows), "commanded")
    assert info["command_from"] == ["ensemble.target"] and len(t) == 31 and np.allclose(q[1], np.asarray(state_at(0)) + 0.001)
    rows2 = [meta(backend="turbovla")]
    for i in range(10):
        s = np.asarray(state_at(i * 0.8))
        rows2.append({"type": "query", "idx": i, "t_wall": T0 + i * 0.8, "state": s.tolist(), "latency_ms": 20, "state_at_send": s.tolist(),
                      "segment": {"n": 10, "last": (s + 0.01).tolist()}, "sent": True, "exec": {"n_points": 10, "duration_s": 0.7}})
    d2 = tmp_path / "chunk"
    d2.mkdir()
    write(d2 / "queries.jsonl", rows2)
    _, q2, _, info2 = S.load_run(d2, "commanded")
    assert info2["command_from"] == ["segment.last"] and len(q2) == 11


def test_fourteen_channel_chunk_uses_arm_channels(tmp_path):
    rows = [meta(backend="turbovla", model={"fps": 30.0, "arm_channels": [7, 13], "state_dim": 14})]
    for i in range(10):
        s = np.asarray(state_at(i * 0.8))
        chunk = np.zeros((16, 14))
        chunk[:, 7:13] = s + 0.002
        rows.append({"type": "query", "idx": i, "t_wall": T0 + i * 0.8, "state": s.tolist(), "latency_ms": 20, "state_at_send": s.tolist(),
                     "chunk": chunk.tolist(), "sent": True, "exec": {"n_points": 4, "duration_s": 0.5}})
    _, q, _, _ = S.load_run(run_dir(tmp_path, rows), "commanded")
    assert np.allclose(q[1], np.asarray(state_at(0)) + 0.002)


def test_tolerates_garbage_lines_and_missing_end(tmp_path):
    d = run_dir(tmp_path, groot_rows(), garbage=True, end=False)
    t, q, arm, info = S.load_run(d, "measured")
    assert len(t) == 20 and info["skipped_lines"] == 2 and info["has_end_record"] is False and info["end"] is None
    # accepts the file itself too
    assert len(S.load_run(d / "queries.jsonl", "measured")[0]) == 20


def test_refusals(tmp_path):
    with pytest.raises(S.RunSourceError, match="at least"):
        S.load_run(run_dir(tmp_path, groot_rows(n=3)), "measured")
    bad = groot_rows(n=10)
    bad[4]["state"][2] = float("nan")
    d = tmp_path / "nan"
    d.mkdir()
    write(d / "queries.jsonl", bad)
    with pytest.raises(S.RunSourceError, match="non-finite"):
        S.load_run(d, "measured")
    short = groot_rows(n=10)
    short[3]["state"] = [0.1] * 5
    d = tmp_path / "short"
    d.mkdir()
    write(d / "queries.jsonl", short)
    with pytest.raises(S.RunSourceError, match="shape"):
        S.load_run(d, "measured")
    with pytest.raises(S.RunSourceError, match="signal"):
        S.load_run(tmp_path, "nonsense")
    with pytest.raises(S.RunSourceError):
        S.load_run(tmp_path / "does-not-exist", "measured")
    empty = tmp_path / "empty"
    empty.mkdir()
    write(empty / "queries.jsonl", [meta()])
    with pytest.raises(S.RunSourceError, match="no query"):
        S.load_run(empty, "measured")


def test_time_gap_is_refused_with_its_position(tmp_path):
    rows = groot_rows(n=12)
    for r in rows[7:]:
        r["t_wall"] += 9.0                                    # the run paused after query 6
    d = tmp_path / "gap"
    d.mkdir()
    write(d / "queries.jsonl", rows)
    with pytest.raises(S.RunSourceError, match=r"time gap of 9\.\d s .*between sample 6 and 7"):
        S.load_run(d, "measured")
    t, *_ = S.load_run(d, "measured", max_gap_s=20.0)         # a caller may raise the limit
    assert len(t) == 12


def test_nonmonotonic_time_refused(tmp_path):
    rows = groot_rows(n=10)
    rows[6]["t_wall"] = rows[4]["t_wall"]
    d = tmp_path / "back"
    d.mkdir()
    write(d / "queries.jsonl", rows)
    with pytest.raises(S.RunSourceError, match="strictly increasing"):
        S.load_run(d, "measured")


def make_record(path, rows, kind="replay", arm="arm_right"):
    path.mkdir()
    (path / "run.json").write_text(json.dumps({"schema": "vla_hub.run/v1", "id": "x", "kind": kind, "arm": arm, "status": "completed",
                                               "target": "mock", "files": {"joint_log": "joints.csv"}}))
    with open(path / "joints.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "phase", *[f"q{i}" for i in range(1, 7)], *[f"c{i}" for i in range(1, 7)], "track_err_deg"])
        w.writerows(rows)
    return path


def test_vla_hub_run_record_is_a_source(tmp_path):
    rows = []
    for i in range(100):                                       # approach rows then replay rows at 50 Hz
        t = i * 0.02
        q = state_at(t)
        rows.append([f"{t:.3f}", "approach" if i < 20 else "replay", *q, *(np.asarray(q) + 0.001).tolist(), "0.01"])
    d = make_record(tmp_path / "rec", rows)
    t, q, arm, info = S.load_run(d, "measured")
    assert arm == "arm_right" and len(t) == 80 and info["source"] == "vla_hub run record" and t[1] - t[0] == pytest.approx(0.02)
    assert np.allclose(q[0], state_at(0.4), atol=1e-5)
    _, c, _, _ = S.load_run(d, "commanded")
    assert np.allclose(c[0], np.asarray(state_at(0.4)) + 0.001, atol=1e-5)
    # garbage rows and a restarted clock are dropped, not fatal
    rows.insert(30, ["x", "replay", *["?"] * 6, *["?"] * 6, ""])
    rows.insert(40, ["0.1", "replay", *state_at(0.1), *state_at(0.1), ""])
    d2 = make_record(tmp_path / "rec2", rows)
    t2, *_ , info2 = S.load_run(d2, "measured")
    assert info2["dropped_rows"] >= 1 and np.all(np.diff(t2) > 0)
    with pytest.raises(S.RunSourceError, match="not a vla_hub run record"):
        (tmp_path / "bad").mkdir()
        (tmp_path / "bad" / "run.json").write_text("{}")
        S.load_run(tmp_path / "bad", "measured")


@pytest.mark.skipif(not (REAL_RUNS / "20261110_014952" / "queries.jsonl").is_file(), reason="external drive runs not mounted")
def test_real_execute_run_read_only():
    d = REAL_RUNS / "20261110_014952"
    t, q, arm, info = S.load_run(d, "measured")
    assert arm == "arm_right" and len(t) == 91 and 60 < t[-1] < 80 and info["backend"] == "groot" and info["n_sent"] == 91
    assert np.isfinite(q).all() and np.abs(np.diff(q, axis=0)).max() < 0.1
    tc, qc, arm_c, info_c = S.load_run(d, "commanded")
    assert arm_c == "arm_right" and len(tc) == 1 + 91 * 8
    assert np.all(np.diff(tc) > 0) and np.abs(np.diff(qc, axis=0)).max() < 0.1
    # measured and commanded cover the same time span within a segment length
    assert abs(tc[-1] - t[-1]) < 2.0
    assert np.abs(qc[-1] - q[-1]).max() < 0.05
