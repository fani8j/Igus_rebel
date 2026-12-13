"""Recorded terminal runs (2026-12-04): runs below ``recorded_run_roots``, recorder folders (paired with a log or on their own), the model link by folder
name, the trial labels and the outcome derived from them, and the media route.  Small fake trees in tmp; nothing here reads ~/gr00t_models."""
import json
import os
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("tornado")
from tornado.testing import AsyncHTTPTestCase  # noqa: E402

from fixtures import build_world, write_real_infer  # noqa: E402
from vla_hub import recorded as RC  # noqa: E402
from vla_hub.auth import Auth  # noqa: E402
from vla_hub.catalog import Catalog, MediaError  # noqa: E402
from vla_hub.server import Context, make_app  # noqa: E402

TOKEN, SECRET = "tok-rec", "media-rec"


def write_rec(d: Path, *, summary=True, queries=True, state_len=15, events=True, media=("head.mp4", "wrist_left.mp4", "overview.jpg"), mode="execute", script="gr00t_real_infer_cell.py",
              model="gr00t segmented", n=3, end="finished (all stages done)"):
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"script": script, "model": model, "args": {"execute": mode == "execute", "fps": 15.0, "goal_sequence": "LidRight"}, "mode": mode,
                                             "stages": [{"goal": "LidRight", "instruction": "open the right flap"}], "recorder_started": "2026-12-03T23:20:30"}))
    if summary:
        (d / "summary.json").write_text(json.dumps({"end_reason": end, "started": "2026-12-03T23:20:30", "duration_s": 12.5, "n_queries": n, "steps": 20, "cams": ["head", "wrist_left"]}))
    if queries:
        (d / "queries.jsonl").write_text("\n".join(json.dumps({"query": i + 1, "dt": 1.0 + i, "steps": 8 * i, "state": [0.1 * (i + 1)] * state_len, "inf_ms": 90 + i}) for i in range(n)) + "\n")
    if events:
        ev = [{"t": 1.0, "dt": 0.0, "kind": "start"}, {"t": 2.0, "dt": 1.0, "kind": "stage_start", "stage": 0, "goal": "LidRight", "instruction": "open the right flap"},
              {"t": 3.0, "dt": 2.0, "kind": "chunk_sent", "query": 1}, {"t": 4.0, "dt": 3.0, "kind": "off_track_stop", "query": 3, "dist_cm": 4.4, "ang_deg": 17.0},
              {"t": 5.0, "dt": 4.0, "kind": "stage_end", "stage": 0, "goal": "LidRight", "reason": "off-track", "steps": 20, "rounds": 3, "off_track_pct": 13},
              {"t": 6.0, "dt": 5.0, "kind": "abort", "reason": "Ctrl-C"}]
        (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in ev) + "\n")
    for m in media:
        (d / m).write_bytes(b"\xff\xd8blob" if m.endswith(".jpg") else b"\x00\x00\x00\x18ftypmp42")


def trial_line(n, flaps, labels, *, log=None, record=None, note="", auto=None, end="finished (all stages done)"):
    return json.dumps({"trial": n, "time": f"2026-12-03T23:2{n}:00", "flaps": flaps, "labels": {f: labels.get(f, "not attempted") for f in flaps}, "auto": auto or {}, "end": end,
                       "exit_code": 0, "duration_s": 100.0, "note": note, "log": log, "record": record})


@pytest.fixture
def tree(world, tmp_path):
    """root/modelX (paired + log only + trials), root/act_flaps (recorder only, unlinked), root/grp/modelY (recorder only, summary missing), root/modelZ -> symlink to a real folder."""
    root = tmp_path / "gr00t_models"
    mx = root / "modelX" / "real_infer_logs"
    write_real_infer(mx / "real_infer_20261203_232030.jsonl", n=4)
    write_rec(mx / "20261203_232030_rec")
    write_real_infer(mx / "real_infer_20261203_233000.jsonl", n=3)                          # log only
    write_real_infer(mx / "thor_back_20261203_234000.jsonl", n=3)                           # another name: the time comes from the <ts>
    write_real_infer(mx / "real_infer_20261203_235000.jsonl", n=3)
    write_rec(mx / "20261203_235000_rec")
    af = root / "act_flaps" / "real_infer_logs"
    write_rec(af / "front_20261127_193711", state_len=6, script="act_flaps_real_infer.py", model="act_flaps", media=("head.mp4", "overview.jpg", "attention.mp4", "importance.png"))
    (af / "front_20261127_193711" / "frames").mkdir()
    (af / "front_20261127_193711" / "frames" / "f0001.jpg").write_bytes(b"x")
    write_rec(root / "grp" / "modelY" / "real_infer_logs" / "left_20261130_172912", state_len=6, summary=False, script="wp_act_real_infer.py", model="wp_left")
    real_z = tmp_path / "elsewhere" / "modelZ"
    write_real_infer(real_z / "real_infer_logs" / "real_infer_20261204_100000.jsonl", n=3)
    os.symlink(real_z, root / "modelZ")
    # trials of modelX: one multi-flap trial (all labels), single-flap trials
    ses = mx.parent / "trials" / "s1"
    ses.mkdir(parents=True)
    rel = "real_infer_logs/"
    lines = [
        trial_line(1, ["LidBack", "LidFront", "LidRight", "LidLeft"], {"LidBack": "opened", "LidFront": "partial", "LidRight": "failed", "LidLeft": "unsafe"},
                   log=rel + "real_infer_20261203_232030.jsonl", record=rel + "20261203_232030_rec", note="hub pose lost",
                   auto={"LidBack": {"reason": "flap-done", "steps": 592, "rounds": 75, "off_track_pct": 0}}),
        trial_line(2, ["LidRight"], {"LidRight": "opened"}, log=rel + "real_infer_20261203_233000.jsonl"),
        trial_line(3, ["LidRight"], {"LidRight": "unsafe"}, log=rel + "real_infer_20261203_235000.jsonl", record=rel + "20261203_235000_rec"),
        trial_line(4, ["LidRight"], {"LidRight": "not attempted"}, log=rel + "thor_back_20261203_234000.jsonl"),
        trial_line(5, ["LidRight"], {"LidRight": "opened"}, log=rel + "real_infer_00000000_000000.jsonl"),                       # no such run: unmatched
    ]
    (ses / "trials.jsonl").write_text("\n".join(lines) + "\n")
    return root


@pytest.fixture
def cat(world, tree):
    return Catalog(world.config(recorded_run_roots=[str(tree)]))


def runs(cat):
    return {r["id"]: r for r in cat.list_runs()}


# ------------------------------------------------------------------------------------------------ finding the runs
def test_paired_log_only_recorder_only_and_symlinked_folder(cat):
    rs = runs(cat)
    paired = rs["real_infer_20261203_232030"]
    assert paired["kind"] == "gr00t_real_infer" and paired["recorder"]["name"] == "20261203_232030_rec" and paired["recorder"]["end_reason"].startswith("finished")
    assert paired["duration_s"] == pytest.approx(12.5) and paired["recorder"]["media"] == ["head.mp4", "overview.jpg", "wrist_left.mp4"]
    assert not any(r["id"].endswith("_rec") for r in rs.values())                         # ONE run for a log + its recorder folder
    assert rs["real_infer_20261203_233000"].get("recorder") is None
    assert rs["thor_back_20261203_234000"]["started_iso"].startswith("2026-12-03T23:40:00")
    act = rs["front_20261127_193711"]
    assert act["kind"] == "recorded" and act["mode"] == "execute" and act["backend"] == "act" and act["queries"] == 3 and act["replayable"] is True
    assert act["end_reason"].startswith("finished") and act["recorder"]["cams"] == ["head", "wrist_left"] and "frames" not in act["recorder"]["media"]
    assert act["started_iso"].startswith("2026-11-27T19:37:11")
    d = cat.run_detail("front_20261127_193711")
    assert len(d["series"]["state"]) == 3 and d["series"]["state"][0] == [0.1] * 6 and d["series"]["t"] == [1.0, 2.0, 3.0]
    nosum = rs["left_20261130_172912"]
    assert nosum["kind"] == "recorded" and any("summary.json" in w for w in nosum["warnings"])
    assert rs["real_infer_20261204_100000"]["kind"] == "gr00t_real_infer"                 # through the symlinked model folder
    assert len([r for r in rs.values() if r["kind"] in ("gr00t_real_infer", "recorded")]) == 8


def test_recorder_with_15_joint_state_has_no_series_of_its_own_run(world, tmp_path):
    root = tmp_path / "m"
    write_rec(root / "x" / "real_infer_logs" / "f_20261201_100000", state_len=15)
    c = Catalog(world.config(recorded_run_roots=[str(root)]))
    r = runs(c)["f_20261201_100000"]
    assert r["kind"] == "recorded" and r["replayable"] is False and c.run_detail("f_20261201_100000")["series"]["state"] == [None, None, None]


def test_symlinked_model_folder_is_listed_once_when_reached_twice(world, tree, tmp_path):
    os.symlink(tmp_path / "elsewhere" / "modelZ", tree / "modelZ2")                           # the same real folder under a second name
    c = Catalog(world.config(recorded_run_roots=[str(tree)]))
    ids = [r["id"] for r in c.list_runs() if r["kind"] == "gr00t_real_infer" and "20261204_100000" in r["id"]]
    assert ids == ["real_infer_20261204_100000"]


def test_a_log_reached_by_a_guides_glob_and_a_root_is_listed_once(world, tmp_path):
    guides = world.groot / "guides" / "modelX" / "real_infer_logs"
    write_real_infer(guides / "real_infer_20261201_090000.jsonl")
    c = Catalog(world.config(real_infer_log_globs=[str(world.groot / "guides" / "*" / "real_infer_logs")], recorded_run_roots=[str(world.groot / "guides")]))
    assert [r["id"] for r in c.list_runs() if r["id"].startswith("real_infer_20261201_090000")] == ["real_infer_20261201_090000"]


def test_default_config_key_and_empty_roots(world):
    from vla_hub.config import Config
    assert Config().recorded_run_roots == [os.path.expanduser("~/gr00t_models")]
    assert not [r for r in Catalog(world.config()).list_runs() if r.get("recorded_root")]


def test_nothing_is_written_below_the_root(cat, tree):
    def snap():
        return sorted((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in tree.rglob("*") if not p.is_symlink())
    before = snap()
    cat.refresh()
    cat.list_runs()
    cat.run_detail("real_infer_20261203_232030")
    assert snap() == before


# ------------------------------------------------------------------------------------------------ model link
def test_model_link_by_folder_name_and_unlinked(cat):
    rs = runs(cat)
    assert (rs["real_infer_20261203_233000"]["model_id"], rs["real_infer_20261203_233000"]["model_link"]) == ("modelX", "folder")
    assert rs["left_20261130_172912"]["model_id"] == "modelY"                                   # <root>/grp/modelY: the deepest folder name that is a model
    assert rs["real_infer_20261204_100000"]["model_id"] == "modelZ"                             # the symlink's own name
    act = rs["front_20261127_193711"]
    assert act["model_id"] is None and act["model_link"] is None and act["rec_folder"] == "act_flaps"
    assert rs["left_20261130_172912"]["rec_folder"] == os.path.join("grp", "modelY")


def test_recorded_run_is_never_linked_by_model_type(world, tmp_path):
    root = tmp_path / "r"
    write_real_infer(root / "nomodel" / "real_infer_logs" / "real_infer_20261201_090000.jsonl", model_type="clean")           # fixture seed maps "clean" -> modelY
    r = runs(Catalog(world.config(recorded_run_roots=[str(root)])))["real_infer_20261201_090000"]
    assert r["model_id"] is None


# ------------------------------------------------------------------------------------------------ trials and outcome
def test_trial_labels_are_matched_by_real_path(cat):
    rs = runs(cat)
    t = rs["real_infer_20261203_232030"]["trial"]
    assert (t["session"], t["trial"], t["note"]) == ("s1", 1, "hub pose lost") and rs["real_infer_20261203_232030"]["trial_session"] == "s1"
    assert t["labels"] == {"LidBack": "opened", "LidFront": "partial", "LidRight": "failed", "LidLeft": "unsafe"} and t["unsafe"] is True
    assert t["auto"]["LidBack"] == {"reason": "flap-done", "steps": 592, "rounds": 75, "off_track_pct": 0} and not any(k.startswith("_") for k in t)
    assert rs["real_infer_20261203_233000"]["trial"]["trial"] == 2                              # matched by `log` only
    assert rs["real_infer_20261203_235000"]["trial"]["trial"] == 3                              # by log and record
    assert rs["thor_back_20261203_234000"]["trial"]["trial"] == 4
    assert [r["id"] for r in rs.values() if r.get("trial")] == [i for i in rs if rs[i].get("trial")]
    assert sum(1 for r in rs.values() if r.get("trial")) == 4                                   # trial 5 names a log that does not exist: unmatched


def test_outcome_rule():
    d = RC.derive_outcome
    assert d({"a": "opened", "b": "opened"}) == "success" and d({"a": "opened", "b": "not attempted"}) == "partial"
    assert d({"a": "failed", "b": "not attempted", "c": "not attempted"}) == "fail"           # aug400_dec02 trial 2
    assert d({"a": "opened", "b": "failed"}) == "partial" and d({"a": "partial"}) == "partial" and d({"a": "partial", "b": "failed"}) == "partial"
    assert d({"a": "failed"}) == "fail" and d({"a": "unsafe"}) == "fail" and d({"a": "unsafe", "b": "failed"}) == "fail"
    assert d({"a": "not attempted"}) is None and d({}) is None and d(None) is None
    assert d({"a": "opened", "b": "unsafe"}) == "partial"


def test_derived_outcome_and_where_it_comes_from(cat):
    rs = runs(cat)
    r1, r2, r3, r4 = (rs[i] for i in ("real_infer_20261203_232030", "real_infer_20261203_233000", "real_infer_20261203_235000", "thor_back_20261203_234000"))
    assert (r1["outcome"], r1["outcome_source"]) == ("partial", "trial")
    assert (r2["outcome"], r2["outcome_source"]) == ("success", "trial")
    assert (r3["outcome"], r3["outcome_source"]) == ("fail", "trial")                           # unsafe counts as fail
    assert (r4["outcome"], r4["outcome_source"]) == ("unknown", None)                           # nothing attempted
    assert r2["hub_outcome"] == "unknown" and runs(cat)["real_infer_20261204_100000"]["outcome_source"] is None


def test_hub_rating_wins_and_nothing_is_written_to_the_sidecar(cat, world):
    before = cat.sidecar()["runs"]
    r = runs(cat)["real_infer_20261203_233000"]
    assert r["outcome"] == "success"
    assert cat.sidecar()["runs"] == before                                                      # derived on read
    cat.update_sidecar("runs", "real_infer_20261203_233000", {"outcome": "fail"})
    r = runs(cat)["real_infer_20261203_233000"]
    assert (r["outcome"], r["outcome_source"], r["hub_outcome"]) == ("fail", "hub", "fail")
    assert runs(cat)["real_infer_20261203_232030"]["outcome_source"] == "trial"                 # the other run keeps its label outcome


def test_model_statistics_and_flap_tally_count_the_effective_outcome(cat):
    m = next(x for x in cat.list_models() if x["id"] == "modelX")
    o = m["run_stats"]["outcomes"]
    assert (o["success"], o["partial"], o["fail"]) == (1, 1, 1) and o["unknown"] >= 1
    assert m["real_runs"]["outcomes"]["success"] == 1
    tot = m["script_tally"]["totals"]
    assert (tot["success"], tot["partial"], tot["fail"]) == (1, 1, 1)
    cat.update_sidecar("runs", "real_infer_20261203_233000", {"outcome": "fail"})
    tot = next(x for x in cat.list_models() if x["id"] == "modelX")["script_tally"]["totals"]
    assert (tot["success"], tot["partial"], tot["fail"]) == (0, 1, 2)


def test_changed_trials_file_changes_the_outcome(cat, tree):
    assert runs(cat)["real_infer_20261203_233000"]["outcome"] == "success"
    tj = tree / "modelX" / "trials" / "s1" / "trials.jsonl"
    txt = tj.read_text().replace('"LidRight": "opened"}, "auto": {}, "end": "finished (all stages done)", "exit_code": 0, "duration_s": 100.0, "note": "", "log": "real_infer_logs/real_infer_20261203_233000',
                                 '"LidRight": "failed"}, "auto": {}, "end": "finished (all stages done)", "exit_code": 0, "duration_s": 100.0, "note": "", "log": "real_infer_logs/real_infer_20261203_233000')
    assert txt != tj.read_text()
    tj.write_text(txt)
    cat.invalidate()
    r = runs(cat)["real_infer_20261203_233000"]
    assert (r["outcome"], r["trial"]["labels"]["LidRight"]) == ("fail", "failed")


def test_a_second_session_appears_without_a_change(cat, tree):
    ses = tree / "modelX" / "trials" / "s2"
    ses.mkdir()
    (ses / "trials.jsonl").write_text(trial_line(1, ["LidRight"], {"LidRight": "opened"}, log="real_infer_logs/real_infer_20261204_100000.jsonl") + "\n")      # modelZ's log is not modelX's
    (tree / "modelZ" / "trials").mkdir()
    (tree / "modelZ" / "trials" / "z1").mkdir()
    (tree / "modelZ" / "trials" / "z1" / "trials.jsonl").write_text(trial_line(7, ["LidRight"], {"LidRight": "partial"}, log="real_infer_logs/real_infer_20261204_100000.jsonl") + "\n")
    cat.invalidate()
    r = runs(cat)["real_infer_20261204_100000"]
    assert r["trial_session"] in ("s2", "z1") and r["outcome"] in ("success", "partial")


# ------------------------------------------------------------------------------------------------ events and media (catalog)
def test_events_of_the_run_detail(cat):
    ev = cat.run_detail("real_infer_20261203_232030")["events"]
    assert [e["kind"] for e in ev] == ["stage_start", "off_track_stop", "stage_end", "abort"]                    # start / chunk_sent are not listed
    assert ev[0]["text"].startswith("LidRight") and "4.4 cm" in ev[1]["text"] and "off-track" in ev[2]["text"] and ev[3]["text"] == "Ctrl-C" and ev[1]["t"] == 3.0
    assert "events" not in cat.run_detail("real_infer_20261203_233000")


def test_media_resolution_refuses_the_unknown(cat, tree):
    rid = "real_infer_20261203_232030"
    assert cat.resolve_media("run_rec", rid, "head.mp4") == os.path.realpath(tree / "modelX" / "real_infer_logs" / "20261203_232030_rec" / "head.mp4")
    for bad in ("../meta.json", "..", "/etc/passwd", "meta.json", "queries.jsonl", "frames/f0001.jpg", "head.mp4/../meta.json", "", "nothere.mp4", "wrist_right.mp4"):
        with pytest.raises(MediaError) as e:
            cat.resolve_media("run_rec", rid, bad)
        assert e.value.status in (400, 403, 404), bad
    for rid2 in ("no-such-run", "real_infer_20261203_233000", "20261110_100000"):                       # unknown run, run without recorder, run of another kind
        with pytest.raises(MediaError):
            cat.resolve_media("run_rec", rid2, "head.mp4")


def test_media_symlink_out_of_the_folder_is_not_served(world, tree, tmp_path):
    rec = tree / "modelX" / "real_infer_logs" / "20261203_232030_rec"
    secret = tmp_path / "secret.mp4"
    secret.write_bytes(b"SECRET")
    os.symlink(secret, rec / "evil.mp4")
    c = Catalog(world.config(recorded_run_roots=[str(tree)]))
    assert "evil.mp4" not in runs(c)["real_infer_20261203_232030"]["recorder"]["media"]
    with pytest.raises(MediaError):
        c.resolve_media("run_rec", "real_infer_20261203_232030", "evil.mp4")
    # a link swapped in after the scan is caught by the real-path check
    c2 = Catalog(world.config(recorded_run_roots=[str(tree)]), memo_ttl_s=1000.0)          # keeps its first scan
    c2.list_runs()
    (rec / "wrist_left.mp4").unlink()
    os.symlink(secret, rec / "wrist_left.mp4")
    with pytest.raises(MediaError) as e:
        c2.resolve_media("run_rec", "real_infer_20261203_232030", "wrist_left.mp4")
    assert e.value.status == 403


# ------------------------------------------------------------------------------------------------ the media route
class TestRoute(AsyncHTTPTestCase):
    def get_app(self):
        self._tmp = tempfile.TemporaryDirectory()
        w = build_world(Path(self._tmp.name))
        root = Path(self._tmp.name) / "gm"
        write_real_infer(root / "modelX" / "real_infer_logs" / "real_infer_20261203_232030.jsonl")
        write_rec(root / "modelX" / "real_infer_logs" / "20261203_232030_rec")
        self.catalog = Catalog(w.config(recorded_run_roots=[str(root)]))
        self.ctx = Context(self.catalog, Auth(self.get_http_port(), token=TOKEN, media_secret=SECRET), display_check=lambda: True)
        static = Path(self._tmp.name) / "static"
        static.mkdir()
        (static / "index.html").write_text("<html></html>")
        return make_app(self.ctx, str(static))

    def tearDown(self):
        self.ctx.jobs.shutdown(1.0)
        self.ctx.viewer.stop(1.0)
        self.ctx.shutdown_pools()
        self._tmp.cleanup()
        super().tearDown()

    def media(self, qs, cookie=SECRET, headers=None):
        h = dict(headers or {})
        if cookie:
            h["Cookie"] = f"vla_media={cookie}"
        return self.fetch("/media/run_rec?" + qs, headers=h)

    def test_serves_listed_files_with_range_and_refuses_the_rest(self):
        rid = "real_infer_20261203_232030"
        r = self.media(f"id={rid}&name=head.mp4")
        assert r.code == 200 and r.body.startswith(b"\x00\x00\x00\x18ftyp") and r.headers["Accept-Ranges"] == "bytes"
        r = self.media(f"id={rid}&name=head.mp4", headers={"Range": "bytes=4-7"})
        assert r.code == 206 and r.body == b"ftyp"
        assert self.media(f"id={rid}&name=overview.jpg").code == 200
        assert self.media(f"id={rid}&name=head.mp4", cookie="wrong").code == 401                # the media cookie is required
        assert self.media(f"id={rid}&name=head.mp4", cookie=None).code == 401
        for bad in ("..%2Fmeta.json", "meta.json", "frames%2Ff.jpg", "%2Fetc%2Fpasswd", ""):
            assert self.media(f"id={rid}&name={bad}").code in (400, 403, 404), bad
        assert self.media("id=nope&name=head.mp4").code == 404


def test_time_axis_runs_on_across_stages(world, tmp_path):
    """Newer logs restart ``steps`` at every stage: the timeline must not fold back on itself."""
    root = tmp_path / "m"
    p = root / "x" / "real_infer_logs" / "real_infer_20261201_100000.jsonl"
    p.parent.mkdir(parents=True)
    lines = [json.dumps({"args": {"fps": 10.0, "execute": True, "goal_sequence": "A,B"}})]
    for stage, steps in ((0, [0, 5, 10]), (1, [0, 5])):
        lines += [json.dumps({"n": len(lines), "stage": stage, "goal": "AB"[stage], "steps": s, "q": [0.1] * 6}) for s in steps]
        lines.append(json.dumps({"stage_end": stage, "goal": "AB"[stage], "steps": steps[-1], "rounds": 3, "reason": "flap-done", "off_track_pct": 0}))
    p.write_text("\n".join(lines) + "\n")
    c = Catalog(world.config(recorded_run_roots=[str(root)]))
    t = c.run_detail("real_infer_20261201_100000")["series"]["t"]
    assert t == sorted(t) and t[-1] == pytest.approx(1.5) and t[3] == pytest.approx(1.0)                 # stage 1 starts where stage 0 ended
    assert runs(c)["real_infer_20261201_100000"]["duration_s"] == pytest.approx(1.5) and runs(c)["real_infer_20261201_100000"]["stages"][1]["reason"] == "flap-done"


def test_outcome_rule_is_applied_after_the_memo(cat, monkeypatch):
    """The parsed trials are memoised on disk; the outcome must come from the current rule, not from a value cached by an older rule."""
    from vla_hub import recorded as RCmod
    before = {i: r.get("trial_outcome") for i, r in runs(cat).items() if r.get("trial")}
    monkeypatch.setattr(RCmod, "derive_outcome", lambda labels: "fail")
    cat.refresh()
    after = {i: r.get("trial_outcome") for i, r in runs(cat).items() if r.get("trial")}
    assert before and set(after.values()) == {"fail"}
