import json
import os

import pytest

import truth as T


def scripted(answers):
    it = iter(answers)

    def inp(prompt):
        try:
            return next(it)
        except StopIteration:
            raise EOFError
    return inp


def test_parse_stretches():
    assert T.parse_stretches("0-45, 200-441", 441) == [[0, 45], [200, 441]]
    assert T.parse_stretches("10 to 20mm", 441) == [[10, 20]]
    assert T.parse_stretches("all", 300) == [[0, 300]]
    assert T.parse_stretches("", 300) == []
    with pytest.raises(T.TruthError):
        T.parse_stretches("abc", 300)


def test_validate_stretches():
    assert T.validate_stretches([[0, 10], [10, 20]], 100)
    for bad in ([[50, 40]], [[0, 120]], [[-5, 10]], [[0, 30], [20, 40]], [[30, 40], [0, 10]], [[5, 5]]):
        with pytest.raises(T.TruthError):
            T.validate_stretches(bad, 100)


def test_line_record_rules():
    r = T.make_line_record(False, [[0, 50]], 200, " n ", "top_seam")
    assert r["uncut_fraction"] == 0.25 and r["note"] == "n" and r["reference"]
    assert T.make_line_record(True, [], 200, "", "top_seam")["uncut_mm"] == []
    with pytest.raises(T.TruthError):
        T.make_line_record(True, [[0, 5]], 200, "", "top_seam")
    with pytest.raises(T.TruthError):
        T.make_line_record(False, [], 200, "", "top_seam")


def make_session(tmp_path, lengths=None):
    d = tmp_path / "box1"
    d.mkdir()
    lengths = lengths or {"top_seam": 441.0, "left_face": 307.0, "right_face": 306.0}
    (d / "session.json").write_text(json.dumps({"lines": {k: {"length_mm": v} for k, v in lengths.items()}}))
    return str(d)


def test_run_full_flow(tmp_path):
    d = make_session(tmp_path)
    out = []
    ans = ["y", "", "",                       # top_seam: cut, default length, no note
           "n", "300", "10-60, 100-120", "tape lifted",   # left_face: edited length
           "s"]                                # right_face skipped
    path = T.run(d, inp=scripted(ans), out=out.append)
    doc = json.load(open(path))
    assert doc["schema"] == T.SCHEMA and set(doc["lines"]) == {"top_seam", "left_face"}
    assert doc["lines"]["top_seam"]["length_mm"] == 441 and doc["lines"]["top_seam"]["fully_cut"]
    lf = doc["lines"]["left_face"]
    assert lf["length_mm"] == 300 and lf["uncut_mm"] == [[10, 60], [100, 120]] and lf["note"] == "tape lifted"
    assert lf["uncut_fraction"] == pytest.approx(70 / 300, abs=1e-3)
    assert any("not fully cut" in o.lower() or "NOT fully cut" in o for o in out)


def test_invalid_then_valid_reprompt(tmp_path):
    d = make_session(tmp_path)
    out = []
    ans = ["n", "", "0-999", "50-40", "20-30", "",  "s", "s"]
    path = T.run(d, lines=("top_seam", "left_face", "right_face"), inp=scripted(ans), out=out.append)
    doc = json.load(open(path))
    assert doc["lines"]["top_seam"]["uncut_mm"] == [[20, 30]]
    assert sum("invalid:" in o for o in out) == 2


def test_eof_writes_nothing(tmp_path):
    d = make_session(tmp_path)
    with pytest.raises(T.TruthError):
        T.run(d, inp=scripted(["y", ""]), out=lambda *_: None)
    assert not os.path.exists(os.path.join(d, "truth.json"))


def test_overwrite_keeps_backup(tmp_path):
    d = make_session(tmp_path)
    T.run(d, lines=("top_seam",), inp=scripted(["y", "", ""]), out=lambda *_: None)
    assert T.run(d, lines=("top_seam",), inp=scripted(["n"]), out=lambda *_: None) is None       # declined
    T.run(d, lines=("top_seam",), inp=scripted(["y", "n", "", "all", ""]), out=lambda *_: None)
    files = os.listdir(d)
    assert any(f.startswith("truth.json.bak-") for f in files)
    assert json.load(open(os.path.join(d, "truth.json")))["lines"]["top_seam"]["fully_cut"] is False


def test_missing_session_dir(tmp_path):
    with pytest.raises(T.TruthError):
        T.run(str(tmp_path / "nope"), inp=scripted([]), out=lambda *_: None)


def test_main_unknown_line(tmp_path, capsys):
    assert T.main(["--box-id", "x", "--out", str(tmp_path), "--lines", "bogus"]) == 2


def test_summary_text():
    truth = {"lines": {"top_seam": T.make_line_record(False, [[0, 50]], 200, "x", "top_seam"),
                       "left_face": T.make_line_record(True, [], 300, "", "left_face")}}
    assert "NOT fully cut" in T.summary_text(truth, "top_seam") and "0-50" in T.summary_text(truth, "top_seam")
    assert "FULLY CUT" in T.summary_text(truth, "left_face")
    assert "no ground truth" in T.summary_text(truth, "right_face")
