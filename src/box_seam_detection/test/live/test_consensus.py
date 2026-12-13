"""Multi-frame consensus of live.orchestrator.run_detection (live/consensus.py).

Pure decisions (classification, agreement, largest set / medoid, burst decision) and the full flow with
fakes: captures, detector (one-shot ``run_step`` and a fake detector-server pool), query_depth and
base_link are faked; add_side_cutting_points / validate_planner_snapshot / stamping are the real code.
No ROS, no SAM3, no camera.
"""

import importlib
import json
import sys
import threading
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import test_autolabel_v2_live as live  # noqa: E402
import test_side_face_seed as sf  # noqa: E402

orch = importlib.import_module(live.ORCHESTRATOR)
det = importlib.import_module(live.DETECT)
cons = importlib.import_module(live.ORCHESTRATOR.rsplit(".", 1)[0] + ".consensus")

ALLOWED = {"status": "allowed", "reasons": []}
BLOCKED_RETRYABLE = {"status": "blocked", "reasons": [
    {"code": "edge_close", "retryable": True, "detail": "x"}]}
BLOCKED_HARD = {"status": "blocked", "reasons": [
    {"code": "height_mismatch", "retryable": False, "detail": "x"}]}


# --------------------------------------------------------------------------- pure decisions
def _snap(dx=0.0, dy=0.0, cut=ALLOWED, seam_dx=None):
    """Planner-snapshot-like dict: 4 corners + 2 seam ends (metres), offset by (dx, dy)."""
    pts = {"back_left": (0.1, 0.05), "back_right": (0.1, -0.05), "front_left": (-0.1, 0.05),
           "front_right": (-0.1, -0.05), "seam_start": (0.0, 0.05), "seam_end": (0.0, -0.05)}
    out = {name: {"x": 0.3 + x + (seam_dx if (seam_dx is not None and name.startswith("seam")) else dx),
                  "y": y + dy, "z": 0.1} for name, (x, y) in pts.items()}
    out["cut_permission"] = cut
    return out


def _frame(index, dx=None, *, klass=None, stage="", reasons=(), cut=ALLOWED, **kw):
    frame = cons.FrameOutcome(index=index, burst=1, frame=index, capture_id=f"c{index}")
    if dx is not None:
        frame.outcome, frame.snapshot, frame.cut_permission = "accepted", _snap(dx, cut=cut, **kw), cut
    else:
        frame.outcome, frame.klass, frame.stage = "rejected", klass or cons.VETO, stage
        frame.reasons = list(reasons) or ["r"]
    return frame


@pytest.mark.parametrize("stage,reasons,retryable,cut,expected", [
    ("record", ["no_top_face"], False, None, "measurement"),
    ("record", ["no_top_face", "seam_status_ambiguous"], False, None, "measurement"),
    ("record", ["needs_review", "visible_edge_depth(front)"], False, None, "measurement"),
    ("record", ["needs_review", "some_unknown_check"], False, None, "veto"),     # unknown companion: fail closed
    ("record", ["mask_source_geometry(not sam3_live)"], False, None, "measurement"),
    ("record", ["wrong_face_suspect"], False, None, "veto"),
    ("record", ["needs_review", "wrong_face_suspect"], False, None, "veto"),
    ("record", ["needs_review", "visible_edge_depth(front)", "raised_flap(step=9.6mm,angle=7.1deg): press the flap flat"],
     False, None, "veto"),
    ("record", ["something_unknown"], False, None, "veto"),
    ("rectangle", ["rectangle_inconsistent(A=6mm)"], True, None, "measurement"),
    ("top_size", ["top_size_out_of_range(...)"], True, None, "measurement"),
    ("query_depth", ["x"], False, None, "measurement"),
    ("base_link", ["x"], False, None, "measurement"),
    ("seam", ["seam_status_ambiguous(no published seam axis)"], False, None, "measurement"),
    ("contract_edges", ["seam endpoints not within 25 px of any contract left/right edge pair"], False, None,
     "measurement"),
    ("cut_permission", ["cut_blocked(a: b)"], True, BLOCKED_RETRYABLE, "measurement"),
    ("cut_permission", ["cut_blocked(a: b)"], False, BLOCKED_HARD, "veto"),
    ("cut_permission", ["cut_blocked(a: b)"], True, None, "veto"),          # no block: fail closed
    ("cut_permission", ["x"], True, {"status": "blocked", "reasons": []}, "veto"),
    ("work_area", ["box_outside_work_area"], False, None, "veto"),
    ("multi_box", ["multiple_boxes_suspect"], False, None, "veto"),
    ("flap_check", ["raised_flap(step=9mm)"], True, None, "veto"),
    ("fixed_floor", ["fixed_floor_invalid(x)"], False, None, "veto"),
    ("totally_new_stage", ["whatever"], True, None, "veto"),                 # unknown stage -> veto
    ("", [], False, None, "veto"),
])
def test_classify_reject(stage, reasons, retryable, cut, expected):
    assert cons.classify_reject(stage, reasons, retryable, cut) == expected


def test_agreement_tolerances_and_cut_status():
    a = _frame(1, 0.0)
    assert cons.frames_agree(a, _frame(2, 0.0059, seam_dx=0.0), 6.0, 4.0)   # 5.9 mm on every corner
    assert not cons.frames_agree(a, _frame(2, 0.0061, seam_dx=0.0), 6.0, 4.0)
    # seam end 4.5 mm off while corners are fine
    assert not cons.frames_agree(a, _frame(2, 0.0, seam_dx=0.0045), 6.0, 4.0)
    assert cons.frames_agree(a, _frame(2, 0.0, seam_dx=0.0039), 6.0, 4.0)
    # different cut permission status / override never agree
    blocked_override = {**BLOCKED_HARD, "override": "allow_cut_blocked"}
    assert not cons.frames_agree(a, _frame(2, 0.0, cut=blocked_override), 6.0, 4.0)
    # missing point never agrees
    broken = _frame(2, 0.0)
    del broken.snapshot["seam_end"]
    assert not cons.frames_agree(a, broken, 6.0, 4.0)


def test_largest_agreeing_set_and_medoid():
    frames = [_frame(1, 0.000), _frame(2, 0.020), _frame(3, 0.001), _frame(4, 0.0005)]
    agreeing = cons.largest_agreeing_set(frames, 6.0, 4.0)
    assert [f.index for f in agreeing] == [1, 3, 4]
    assert cons.choose_medoid(agreeing).index == 4           # 0.5 mm: centre of 0 / 0.5 / 1 mm
    # two members: the tie goes to the earlier capture
    assert cons.choose_medoid([frames[2], frames[0]]).index == 1
    # equal-size sets: the tighter one wins (1~2 at 3 mm, 2~3 at 4.5 mm, 1~3 too far)
    tri = [_frame(1, 0.0), _frame(2, 0.003, seam_dx=0.0), _frame(3, 0.0075, seam_dx=0.0)]
    assert [f.index for f in cons.largest_agreeing_set(tri, 6.0, 4.0)] == [1, 2]


def _decide(frames, *, bursts_used=1, max_bursts=2, min_agree=2, history=()):
    return cons.decide_burst(frames, min_agree=min_agree, corner_tol_mm=6.0, seam_tol_mm=4.0,
                             bursts_used=bursts_used, max_bursts=max_bursts, history=history)


def test_decide_accept_picks_medoid_and_spreads():
    decision = _decide([_frame(1, 0.0), _frame(2, 0.001), _frame(3, 0.002)])
    assert decision.action == "accept" and decision.chosen.index == 2
    assert [f.index for f in decision.agreeing] == [1, 2, 3]
    assert decision.max_corner_spread_mm == pytest.approx(2.0, abs=1e-6)


def test_decide_veto_wins_over_two_accepted():
    decision = _decide([_frame(1, 0.0), _frame(2, 0.0), _frame(3, klass=cons.VETO, stage="work_area",
                                                              reasons=["box_outside_work_area"])])
    assert decision.action == "veto" and decision.veto.index == 3
    assert decision.reasons == ["box_outside_work_area"]


def test_decide_disagreement_retries_then_rejects_with_reasons():
    frames = [_frame(1, 0.0), _frame(2, 0.020), _frame(3, 0.040)]
    assert _decide(frames, bursts_used=1, max_bursts=2).action == "retry"
    final = _decide(frames, bursts_used=2, max_bursts=2)
    assert final.action == "reject"
    assert final.reasons[0] == "consensus_not_reached(3/3 accepted, 1 agree)"
    assert final.reasons[1].startswith("consensus_disagree(max corner 40.0 mm, max seam ")


def test_decide_one_accepted_two_measurement_rejects_then_out_of_bursts():
    frames = [_frame(1, 0.0), _frame(2, klass=cons.MEASUREMENT, stage="rectangle", reasons=["rect_x"]),
              _frame(3, klass=cons.MEASUREMENT, stage="top_size", reasons=["size_y", "rect_x"])]
    assert _decide(frames).action == "retry"
    final = _decide(frames, bursts_used=2)
    assert final.reasons == ["consensus_not_reached(1/3 accepted, 1 agree)", "rect_x", "size_y"]


def test_decide_nothing_accepted_stops_without_new_burst():
    frames = [_frame(i, klass=cons.MEASUREMENT, stage="rectangle", reasons=[f"rect_{i}"])
              for i in (1, 2, 3)]
    decision = _decide(frames, bursts_used=1, max_bursts=3)
    assert decision.action == "reject"
    assert decision.reasons[0] == "consensus_not_reached(0/3 accepted, 0 agree)"
    assert decision.reasons[1:] == ["rect_1", "rect_2", "rect_3"]


# --------------------------------------------------------------------------- full flow with fakes
class _Probe:
    returncode = 0
    stdout = ""


class FakeServer:
    """Stands in for AutolabelV2Server: request(argv) runs the harness' fake detector."""
    registry = []

    def __init__(self, cmd, popen=None):
        self.cmd = cmd
        self.closed = self.killed = self.shutdown = False
        self.requests = 0
        self.active = 0
        self.max_active = 0
        self.proc = type("P", (), {"pid": 4000 + len(FakeServer.registry)})()
        FakeServer.registry.append(self)

    @property
    def usable(self):
        return not (self.closed or self.killed)

    def request(self, argv, timeout=None, ready_timeout=None):
        self.requests += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            return {"type": "response", "exit_code": FakeServer.harness.detect([str(a) for a in argv])}
        finally:
            self.active -= 1

    def begin_shutdown(self):
        self.shutdown = True

    def close(self, timeout=None):
        self.shutdown = self.closed = True

    def terminate_now(self, grace=None):
        self.killed = self.closed = True

    def kill(self):
        self.killed = self.closed = True


class Harness:
    def __init__(self, tmp_path, monkeypatch, plan, geom=None, n_captures=12, barrier=None):
        self.tmp_path = tmp_path
        self.plan = dict(plan)          # capture id -> "ok" | 2 | ("reject", stage, reasons, retryable[, cp]) | "qd_fail"
        self.geom = dict(geom or {})    # capture id -> (dx, dy) metres
        self.barrier = barrier
        self.lock = threading.Lock()
        self.detector_calls = []
        self.threads = set()
        self.query_calls = []
        self.captured = []
        self.captures = [self._make_capture(i) for i in range(1, n_captures + 1)]
        self.script = tmp_path / "autolabel_v2_detect.py"
        self.script.write_text("# fake\n", encoding="utf-8")
        self.sam3 = tmp_path / "fake_python"
        self.sam3.write_text("", encoding="utf-8")
        self.calib = tmp_path / "test.calib"
        self.calib.write_text(sf.CALIB_TEXT, encoding="utf-8")
        monkeypatch.setattr(orch.subprocess, "run", lambda *a, **k: _Probe())
        monkeypatch.setattr(orch, "run_step", self.run_step)
        FakeServer.registry = []
        FakeServer.harness = self
        monkeypatch.setattr(orch, "AutolabelV2Server", FakeServer)

    def _make_capture(self, i):
        cv2 = pytest.importorskip("cv2")
        np = pytest.importorskip("numpy")
        cid = f"c{i}"
        root = self.tmp_path / "caps"
        image, pcd, manifest_path = (root / "rgb" / f"{cid}.png", root / "pointcloud" / f"{cid}.pcd",
                                     root / "captures" / f"{cid}.json")
        for path in (image, pcd, manifest_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(image), np.zeros((live.H, live.W, 3), dtype=np.uint8))
        pcd.write_bytes(b"fake-pcd")
        manifest = {
            "schema": "rgbd_capture/v1", "capture_id": cid,
            "image": {"path": str(image), "width": live.W, "height": live.H,
                      "header": {"frame_id": live.FRAME_ID, "stamp_ns": 1000 + i}},
            "pointcloud": {"path": str(pcd), "header": {"frame_id": live.FRAME_ID, "stamp_ns": 2000 + i}},
            "camera_info": {"header": {"frame_id": live.FRAME_ID}, "width": live.W, "height": live.H},
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return orch.CaptureFiles(capture_id=cid, image_path=image, pcd_path=pcd,
                                 manifest_path=manifest_path, stamp_ns=1000 + i)

    def next_capture(self, index):
        self.captured.append(index)
        return self.captures[index - 1]

    # ---- fake detector (one-shot cmd or server argv)
    def detect(self, argv):
        flag = lambda name: argv[argv.index(name) + 1]  # noqa: E731
        manifest = json.loads(Path(flag("--capture-manifest")).read_text())
        cid = manifest["capture_id"]
        with self.lock:
            self.detector_calls.append(cid)
            self.threads.add(threading.current_thread().name)
        if self.barrier is not None:
            self.barrier.wait(timeout=10)       # only passes when all frames run concurrently
        outcome = self.plan.get(cid, "ok")
        out, ov = Path(flag("--out-seam-json")), Path(flag("--overlay-dir"))
        if outcome == 2:
            return 2
        if isinstance(outcome, tuple) and outcome[0] == "reject":
            ov.mkdir(parents=True, exist_ok=True)
            diag = {"status": "rejected", "capture_id": cid, "stage": outcome[1], "reasons": list(outcome[2]),
                    "retryable": bool(outcome[3])}
            if len(outcome) > 4:
                diag["cut_permission"] = outcome[4]
            (ov / f"{cid}_autolabel_v2_reject.json").write_text(json.dumps(diag), encoding="utf-8")
            return 1
        rec = live._record(axis="bf")
        seam = det.published_seam_line(rec)
        rel = det.contract_relabel(rec["top_face"]["corners_px"], seam["seam_left"], seam["seam_right"])
        doc = det.build_canonical_seam_doc(rec, flag("--image"), live.W, live.H, cid, seam, rel,
                                           "rec.json", {}, False, cut_permission=ALLOWED)
        out.write_text(json.dumps(doc), encoding="utf-8")
        return 0

    def run_step(self, title, cmd, capture=False, check=True):
        if "autolabel_v2" in title:
            return self.detect([str(c) for c in cmd[2:]])
        flag = lambda name: cmd[cmd.index(name) + 1]  # noqa: E731
        if "query_depth" in title:
            manifest = json.loads(Path(flag("--capture-manifest")).read_text())
            cid = manifest["capture_id"]
            self.query_calls.append((cid, threading.current_thread().name))
            if self.plan.get(cid) == "qd_fail":
                if check:
                    raise orch.DetectionAbort(1, f"{title}: exit code 1")
                return 1
            Path(flag("--output-json")).write_text(json.dumps({"cid": cid}), encoding="utf-8")
        elif "base_link" in title:
            geometry = json.loads(Path(flag("--json")).read_text())
            cid = geometry["cid"]
            dx, dy = self.geom.get(cid, (0.0, 0.0))
            snap, _ = sf._box(rot=sf._rot(yaw_deg=-62.0, roll_deg=1.4), centre=(0.3 + dx, -0.2 + dy, 0.09))
            index = int(cid[1:])
            snap.update({"capture_id": cid, "acquisition_stamp_ns": 1000 + index,
                         "snapshot_id": f"snap_{cid}"})
            Path(flag("--planner-output-json")).write_text(json.dumps(snap), encoding="utf-8")
        else:
            raise AssertionError(title)
        return None

    def cfg(self, **kw):
        base = dict(
            live=True, autolabel_v2_server="off", max_attempts=4, sam3_python=str(self.sam3),
            calib_file=str(self.calib), output_root=self.tmp_path / "root",
            snapshot_path=self.tmp_path / "exec" / "seam_3d_base_link.json", downstream_inprocess=False,
            driver_extrinsic="recorded", detector_script=str(self.script), side_seed=False,
            consensus_frames=3)
        base.update(kw)
        return orch.DetectConfig(**base)


def _run(tmp_path, monkeypatch, plan, geom=None, cfg_kw=None, barrier=None, abort_check=None, **kw):
    harness = Harness(tmp_path, monkeypatch, plan, geom, barrier=barrier)
    cfg = harness.cfg(**(cfg_kw or {}))
    if cfg.snapshot_path is not None:
        cfg.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    result = orch.run_detection(harness.next_capture, cfg, abort_check=abort_check, **kw)
    return harness, cfg, result


def test_accept_three_of_three_publishes_the_medoid_frame_unchanged(tmp_path, monkeypatch):
    geom = {"c1": (0.0, 0.0), "c2": (0.001, 0.0), "c3": (0.002, 0.0)}
    harness, cfg, result = _run(tmp_path, monkeypatch, {}, geom)
    assert result.success and result.status == "accepted" and result.exit_code == 0
    assert result.capture_id == "c2"                      # medoid of 0 / 1 / 2 mm
    assert harness.captured == [1, 2, 3]
    published = json.loads(cfg.snapshot_path.read_text(encoding="utf-8"))
    assert published == result.snapshot and result.snapshot_path == str(cfg.snapshot_path)
    # exactly the chosen frame's own staged snapshot + the provenance blocks
    staged = json.loads(Path(result.staged_snapshot_path).read_text(encoding="utf-8"))
    assert staged == published and Path(result.pipeline_dir).name != "" and "/c2/" in result.pipeline_dir
    assert published["capture_id"] == "c2" and published["acquisition_stamp_ns"] == 1002
    block = published["consensus"]
    assert block["frames"] == 3 and block["min_agree"] == 2 and block["bursts_used"] == 1
    assert block["chosen_capture_id"] == "c2" and block["agreeing_capture_ids"] == ["c1", "c2", "c3"]
    assert block["corner_tol_mm"] == 6.0 and block["seam_tol_mm"] == 4.0
    assert block["max_corner_spread_mm"] == pytest.approx(2.0, abs=0.01)
    assert [f["capture_id"] for f in block["per_frame"]] == ["c1", "c2", "c3"]
    attempts = published["autolabel_v2_attempts"]["attempts"]
    assert [(a["attempt"], a["burst"], a["frame"], a["outcome"]) for a in attempts] == [
        (1, 1, 1, "accepted"), (2, 1, 2, "accepted"), (3, 1, 3, "accepted")]
    assert all(a["pipeline_dir"] for a in attempts) and result.attempts == attempts
    # the chosen frame's geometry is untouched (no averaging): c2's own point
    assert published["back_left"]["x"] == pytest.approx(
        sf._box(rot=sf._rot(yaw_deg=-62.0, roll_deg=1.4), centre=(0.301, -0.2, 0.09))[0]["back_left"]["x"])
    assert published["cut_permission"] == ALLOWED


def test_accept_two_of_three_with_one_measurement_reject(tmp_path, monkeypatch):
    plan = {"c2": ("reject", "rectangle", ["rectangle_inconsistent(A=6.00mm,B=0.10mm)"], True)}
    harness, cfg, result = _run(tmp_path, monkeypatch, plan)
    assert result.success and harness.captured == [1, 2, 3]
    attempts = result.snapshot["autolabel_v2_attempts"]["attempts"]
    assert [a["outcome"] for a in attempts] == ["accepted", "rejected", "accepted"]
    assert attempts[1]["class"] == "measurement" and attempts[1]["stage"] == "rectangle"
    assert result.snapshot["consensus"]["agreeing_capture_ids"] == ["c1", "c3"]
    assert result.capture_id == "c1"                      # two members tie -> earliest


def test_veto_reject_wins_over_two_accepted_and_removes_old_snapshot(tmp_path, monkeypatch):
    plan = {"c3": ("reject", "flap_check", ["raised_flap(step=9.0mm): press the flap flat"], True)}
    harness = Harness(tmp_path, monkeypatch, plan)
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True)
    cfg.snapshot_path.write_text('{"stale": true}', encoding="utf-8")
    result = orch.run_detection(harness.next_capture, cfg)
    assert not result.success and result.status == "rejected" and result.exit_code == 1
    assert result.reasons == ["raised_flap(step=9.0mm): press the flap flat"]
    assert harness.captured == [1, 2, 3]                  # no second burst after a veto
    assert not cfg.snapshot_path.exists()
    assert result.capture_id == "c3"


def test_veto_cut_permission_is_status_blocked(tmp_path, monkeypatch):
    plan = {"c1": ("reject", "cut_permission", ["cut_blocked(height_mismatch: x)"], False, BLOCKED_HARD)}
    _, _, result = _run(tmp_path, monkeypatch, plan)
    assert result.status == "blocked" and result.cut_permission == BLOCKED_HARD and not result.success


def test_retryable_cut_permission_reject_is_only_a_measurement_reject(tmp_path, monkeypatch):
    plan = {"c1": ("reject", "cut_permission", ["cut_blocked(edge_close: x)"], True, BLOCKED_RETRYABLE)}
    _, _, result = _run(tmp_path, monkeypatch, plan)
    assert result.success and result.capture_id == "c2"


def test_unknown_stage_is_a_veto(tmp_path, monkeypatch):
    plan = {"c2": ("reject", "brand_new_stage", ["whatever"], True)}
    harness, _, result = _run(tmp_path, monkeypatch, plan)
    assert not result.success and result.reasons == ["whatever"] and harness.captured == [1, 2, 3]


def test_disagreement_takes_a_second_burst_then_accepts(tmp_path, monkeypatch):
    geom = {"c1": (0.0, 0.0), "c2": (0.020, 0.0), "c3": (0.040, 0.0),       # burst 1: nobody agrees
            "c4": (0.0, 0.0), "c5": (0.0005, 0.0), "c6": (0.030, 0.0)}      # burst 2: c4~c5
    harness, cfg, result = _run(tmp_path, monkeypatch, {}, geom)
    assert result.success and harness.captured == [1, 2, 3, 4, 5, 6]
    block = result.snapshot["consensus"]
    assert block["bursts_used"] == 2 and block["agreeing_capture_ids"] == ["c4", "c5"]
    assert result.capture_id == "c4"
    attempts = result.snapshot["autolabel_v2_attempts"]["attempts"]
    assert [(a["burst"], a["frame"]) for a in attempts] == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]
    assert len(block["per_frame"]) == 6


def test_nothing_accepted_does_not_start_a_second_burst(tmp_path, monkeypatch):
    plan = {c: ("reject", "rectangle", [f"rectangle_inconsistent({c})"], True) for c in ("c1", "c2", "c3")}
    harness, cfg, result = _run(tmp_path, monkeypatch, plan)
    assert not result.success and result.status == "rejected" and harness.captured == [1, 2, 3]
    assert result.reasons[0] == "consensus_not_reached(0/3 accepted, 0 agree)"
    assert not cfg.snapshot_path.exists()


def test_out_of_bursts_reasons_text(tmp_path, monkeypatch):
    geom = {f"c{i}": (0.020 * ((i - 1) % 3), 0.0) for i in range(1, 7)}
    harness, _, result = _run(tmp_path, monkeypatch, {}, geom)
    assert not result.success and result.status == "rejected" and harness.captured == [1, 2, 3, 4, 5, 6]
    assert result.reasons[0] == "consensus_not_reached(3/3 accepted, 1 agree)"
    assert result.reasons[1].startswith("consensus_disagree(max corner 40.")
    assert result.reasons[2:] == ["diagnosis:frames_disagree"]          # operator message first, code last (2026-12-12)
    assert result.reason.endswith("[" + "; ".join(result.reasons[:2]) + "]")
    assert result.reason.startswith("The photos gave different box outlines (max corner 40.")


def test_one_accepted_two_measurement_rejects_uses_second_burst_then_gives_reasons(tmp_path, monkeypatch):
    plan = {c: ("reject", "top_size", [f"top_size_out_of_range({c})"], True)
            for c in ("c2", "c3", "c5", "c6")}
    harness, _, result = _run(tmp_path, monkeypatch, plan)
    assert not result.success and harness.captured == [1, 2, 3, 4, 5, 6]
    assert result.reasons[0] == "consensus_not_reached(1/3 accepted, 1 agree)"
    assert "top_size_out_of_range(c2)" in result.reasons and "top_size_out_of_range(c6)" in result.reasons


def test_query_depth_failure_of_one_frame_is_a_measurement_reject(tmp_path, monkeypatch):
    harness, _, result = _run(tmp_path, monkeypatch, {"c2": "qd_fail"})
    assert result.success
    attempts = result.snapshot["autolabel_v2_attempts"]["attempts"]
    assert attempts[1]["outcome"] == "rejected" and attempts[1]["stage"] == "query_depth"
    assert attempts[1]["class"] == "measurement"


def test_detector_exit_2_in_a_frame_aborts_the_whole_run(tmp_path, monkeypatch):
    harness, cfg, result = _run(tmp_path, monkeypatch, {"c2": 2})
    assert not result.success and result.status == "error" and result.exit_code == 2
    assert not cfg.snapshot_path.exists()


def test_serial_downstream_runs_in_the_main_thread_detectors_in_workers(tmp_path, monkeypatch):
    harness, _, result = _run(tmp_path, monkeypatch, {}, cfg_kw={"consensus_parallel_downstream": False})
    assert result.success
    assert {t for _, t in harness.query_calls} == {threading.current_thread().name}
    assert all(t.startswith("consensus-detect") for t in harness.threads)


def test_parallel_downstream_runs_in_the_frame_worker_threads(tmp_path, monkeypatch):
    harness, _, result = _run(tmp_path, monkeypatch, {})        # default: consensus_parallel_downstream
    assert result.success
    assert {t for _, t in harness.query_calls} and all(
        t.startswith("consensus-detect") for _, t in harness.query_calls)


def test_frames_run_the_detector_in_parallel(tmp_path, monkeypatch):
    barrier = threading.Barrier(3)          # passes only if all three detector calls overlap
    harness, _, result = _run(tmp_path, monkeypatch, {}, barrier=barrier)
    assert result.success and not barrier.broken


def test_server_pool_one_server_per_frame_all_stopped(tmp_path, monkeypatch):
    harness, cfg, result = _run(tmp_path, monkeypatch, {}, cfg_kw={"autolabel_v2_server": "on"})
    assert result.success
    servers = FakeServer.registry
    assert len(servers) == 3 and [s.requests for s in servers] == [1, 1, 1]
    assert all(s.closed for s in servers)
    assert orch._AUTOLABEL_V2_POOL == [] and orch._AUTOLABEL_V2_SERVER is None
    assert harness.detector_calls and sorted(harness.detector_calls) == ["c1", "c2", "c3"]


def test_server_pool_stopped_on_rejection_and_second_burst_reuses_servers(tmp_path, monkeypatch):
    geom = {"c1": (0.0, 0.0), "c2": (0.020, 0.0), "c3": (0.040, 0.0), "c4": (0.0, 0.0), "c5": (0.0, 0.0)}
    harness, cfg, result = _run(tmp_path, monkeypatch, {}, geom, cfg_kw={"autolabel_v2_server": "on"})
    assert result.success and len(FakeServer.registry) == 3
    assert [s.requests for s in FakeServer.registry] == [2, 2, 2]
    assert all(s.closed for s in FakeServer.registry) and orch._AUTOLABEL_V2_POOL == []
    FakeServer.registry = []
    _, _, rejected = _run(tmp_path / "b", monkeypatch, {"c1": 2}, cfg_kw={"autolabel_v2_server": "on"})
    assert rejected.exit_code == 2 and all(s.closed for s in FakeServer.registry)
    assert orch._AUTOLABEL_V2_POOL == []


def test_cancel_before_first_frame(tmp_path, monkeypatch):
    harness, cfg, result = _run(tmp_path, monkeypatch, {}, cfg_kw={"autolabel_v2_server": "on"},
                                abort_check=lambda: True)
    assert not result.success and result.status == "cancelled"
    assert harness.captured == [] and not cfg.snapshot_path.exists()
    assert all(s.closed for s in FakeServer.registry) and orch._AUTOLABEL_V2_POOL == []


def test_capture_rejected_is_a_frame_outcome(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True)

    def next_capture(index):
        if index == 2:
            raise orch.CaptureRejected("c2", ["burst_not_static(max_diff=9.00>6)"], True)
        return harness.next_capture(index)

    result = orch.run_detection(next_capture, cfg)
    assert result.success and result.capture_id == "c1"
    attempts = result.snapshot["autolabel_v2_attempts"]["attempts"]
    assert attempts[1]["outcome"] == "rejected" and attempts[1]["class"] == "measurement"


def test_dry_run_leaves_the_planner_path_alone(tmp_path, monkeypatch):
    harness, cfg, result = _run(tmp_path, monkeypatch, {}, cfg_kw={"dry_run": True})
    assert result.success and result.snapshot_path is None and not cfg.snapshot_path.exists()
    assert Path(result.staged_snapshot_path).is_file()


def test_reused_capture_is_refused_like_today(tmp_path, monkeypatch, capsys):
    harness = Harness(tmp_path, monkeypatch, {})
    cfg = harness.cfg()
    cfg.snapshot_path.parent.mkdir(parents=True)
    result = orch.run_detection(lambda index: harness.captures[0], cfg)
    assert not result.success and "already used" in result.reason


# --------------------------------------------------------------------------- config validation
@pytest.mark.parametrize("kw,text", [
    ({"consensus_frames": 2}, "2 is refused"),
    ({"consensus_frames": 6}, "consensus_frames"),
    ({"consensus_frames": 0}, "consensus_frames"),
    ({"consensus_min_agree": 1}, "consensus_min_agree"),
    ({"consensus_min_agree": 4}, "consensus_min_agree"),
    ({"consensus_max_bursts": 0}, "consensus_max_bursts"),
    ({"consensus_max_bursts": 4}, "consensus_max_bursts"),
    ({"consensus_corner_tol_mm": 0.0}, "consensus_corner_tol_mm"),
    ({"consensus_corner_tol_mm": 20.5}, "consensus_corner_tol_mm"),
    ({"consensus_seam_tol_mm": float("nan")}, "consensus_seam_tol_mm"),
    ({"live": False}, "needs live mode"),
])
def test_invalid_consensus_config_is_refused_before_anything_runs(tmp_path, monkeypatch, kw, text):
    harness, cfg, result = _run(tmp_path, monkeypatch, {}, cfg_kw=kw)
    assert not result.success and result.exit_code == 2 and text in result.reason
    assert harness.captured == [] and FakeServer.registry == []


def test_consensus_frames_1_is_the_unchanged_single_frame_flow(tmp_path, monkeypatch):
    harness, cfg, result = _run(tmp_path, monkeypatch, {"c1": ("reject", "rectangle", ["rect_x"], True)},
                                cfg_kw={"consensus_frames": 1, "consensus_min_agree": 2})
    assert result.success and harness.captured == [1, 2]            # retry with a fresh capture, as today
    assert "consensus" not in result.snapshot
    block = result.snapshot["autolabel_v2_attempts"]
    assert block["retry_policy"] == "smart" and block["max_attempts"] == 4 and block["used"] == 2
    assert [a["attempt"] for a in block["attempts"]] == [1, 2]
    assert orch._AUTOLABEL_V2_POOL == []


# --------------------------------------------------------------------------- replay hook / CLI
def test_replay_capture_source_yields_the_manifests_in_order(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, {})
    source = orch._replay_capture_source([c.manifest_path for c in harness.captures[:3]])
    assert [source(i).capture_id for i in (1, 2, 3)] == ["c1", "c2", "c3"]
    with pytest.raises(RuntimeError):
        source(4)


def test_replay_runs_through_run_detection_in_live_consensus_mode(tmp_path, monkeypatch):
    harness = Harness(tmp_path, monkeypatch, {})
    source = orch._replay_capture_source([c.manifest_path for c in harness.captures[:3]])
    cfg = harness.cfg(dry_run=True, snapshot_path=None)
    result = orch.run_detection(source, cfg)
    assert result.success and result.snapshot["consensus"]["frames"] == 3


@pytest.mark.parametrize("argv", [
    ["--consensus-replay", "a.json", "b.json", "c.json"],                      # no --dry-run
    ["--dry-run", "--consensus-replay", "a.json", "b.json"],                   # fewer than one burst
    ["--dry-run", "--consensus-frames", "1", "--consensus-replay", "a.json"],  # consensus off
])
def test_consensus_replay_cli_argument_errors(argv):
    with pytest.raises(SystemExit) as info:
        orch.main(argv)
    assert info.value.code == 2


def test_consensus_frames_with_from_image_is_refused_by_the_cli():
    with pytest.raises(SystemExit) as info:
        orch.main(["--from-image", "x.png", "--consensus-frames", "3"])
    assert info.value.code == 2
