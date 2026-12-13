"""HTTP layer of the inspection endpoints: token / Origin on every route, start -> events -> answer (hold) -> images -> done, STOP,
read-only path-confined image serving and the truth form (fake capture process, no ROS)."""
import json
import os
import pathlib
import tempfile
import time

import pytest

pytest.importorskip("tornado")
from tornado.testing import AsyncHTTPTestCase   # noqa: E402

from dual_cut_ui.auth import Auth   # noqa: E402
from dual_cut_ui.camera import CameraHub, DEFAULT_CAMERAS   # noqa: E402
from dual_cut_ui.server import Context, make_app   # noqa: E402
from test_inspection import make_env, session, stop_all, wait_for   # noqa: E402

TOKEN = "test-token-xyz"
PAGE = "page-op-1"
OTHER = "page-ro-2"


class InspHttp(AsyncHTTPTestCase):
    def get_app(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)
        self.env = make_env(self.tmp)
        self.env.act("release_control")
        self.auth = Auth(self.get_http_port(), token=TOKEN)
        self.hub = CameraHub(self.env.bridge, DEFAULT_CAMERAS, clock=self.env.clock)
        self.ctx = Context(self.env.core, self.hub, self.auth)
        static = self.tmp / "static"
        static.mkdir()
        (static / "index.html").write_text("<html>x</html>")
        self.env.core.touch(PAGE)                              # PAGE is the operator
        return make_app(self.ctx, str(static))

    def tearDown(self):
        stop_all(self.env)
        self.env.close()
        self.ctx.shutdown()
        self._tmp.cleanup()
        super().tearDown()

    def hdr(self, page=PAGE, **extra):
        h = {"X-Token": TOKEN, "X-Page-Id": page}
        h.update(extra)
        return h

    def get(self, path, page=PAGE):
        return self.fetch(path, headers=self.hdr(page))

    def post(self, path, body, page=PAGE, **hdr):
        return self.fetch(path, method="POST", body=json.dumps(body), headers=self.hdr(page, **hdr))

    def j(self, resp):
        return json.loads(resp.body)

    def start(self, motion=True, **over):
        if motion and over.get("execute", True):
            assert self.post("/api/inspection/motion", {"enabled": True}).code == 200
        body = {"stage": "before", "box_id": "boxH", "views": "all", "arms": ["left", "right"], "scale": 0.1}
        body.update(over)
        return self.post("/api/inspection/start", body)

    def pending(self, kind=None):
        def f():
            j = self.env.core.insp.job
            p = j.pending if j else None
            return p if p and (kind is None or p["kind"] == kind) else None
        return wait_for(f, what="pending prompt")


class TestAuth(InspHttp):
    def test_token_and_origin_required_on_every_inspection_route(self):
        for path in ("/api/inspection/events", "/api/inspection/truth?box_id=x", "/api/inspection/image?box_id=x&path=a.png"):
            assert self.fetch(path).code == 401 and self.fetch(path, headers={"X-Token": "bad"}).code == 401
        for name in ("start", "answer", "stop", "truth", "motion"):
            r = self.fetch("/api/inspection/" + name, method="POST", body="{}")
            assert r.code == 401, name
            r = self.fetch("/api/inspection/" + name, method="POST", body="{}", headers=self.hdr(Origin="http://evil.example"))
            assert r.code == 403, name
        assert self.fetch("/api/inspection/events", headers=self.hdr(Host="evil.example")).code == 403       # DNS rebinding guard
        assert self.env.core.insp.job is None

    def test_bad_bodies_and_unknown_routes(self):
        assert self.fetch("/api/inspection/start", method="POST", body="[1]", headers=self.hdr()).code == 400
        assert self.fetch("/api/inspection/start", method="POST", body="{nope", headers=self.hdr()).code == 400
        assert self.fetch("/api/inspection/format", method="POST", body="{}", headers=self.hdr()).code == 404
        assert self.fetch("/api/inspection/start", headers=self.hdr()).code == 405                       # GET on a POST route
        assert self.post("/api/inspection/start", {"stage": "before", "box_id": "../x"}).code == 400
        assert self.post("/api/inspection/start", {"stage": "before", "box_id": "x", "scale": 0.5}).code == 400

    def test_read_only_page_cannot_start_answer_or_save_but_can_stop(self):
        self.env.core.touch(OTHER)
        assert self.post("/api/inspection/start", {"stage": "before", "box_id": "x"}, page=OTHER).code == 403
        assert self.post("/api/inspection/truth", {"box_id": "x", "lines": {}}, page=OTHER).code == 403
        assert self.post("/api/inspection/motion", {"enabled": True}, page=OTHER).code == 403
        assert self.post("/api/inspection/stop", {}, page=OTHER).code == 409                             # allowed role, nothing running


class TestFlow(InspHttp):
    def test_before_stage_start_events_hold_images_done_and_state(self):
        r = self.start()
        assert r.code == 200 and self.j(r)["ok"], r.body
        job_id = self.j(r)["job"]
        p = self.pending("per_move")
        # the state endpoint shows the prompt, the plan previews and the blockers
        st = self.j(self.get("/api/state"))["inspection"]
        assert st["job"]["id"] == job_id and st["job"]["pending_prompt"]["id"] == p["id"] and st["blockers"]["before"]
        # events endpoint with cursors
        ev = self.j(self.get("/api/inspection/events?since=0&log_since=0"))
        names = [e["event"] for e in ev["events"]]
        assert names[0] == "stage_start" and "plan_view" in names and names[-1] == "prompt" and ev["job"]["id"] == job_id and "log" not in ev["job"]
        last = ev["events"][-1]["seq"]
        assert self.j(self.get(f"/api/inspection/events?since={last}&log_since={ev['log_next']}"))["events"] == []
        # the planned view of this prompt is served, read only
        img = self.get("/api/inspection/image?box_id=boxH&path=" + p["preview_rel"])
        assert img.code == 200 and img.headers["Content-Type"] == "image/png" and img.body.startswith(b"\x89PNG")
        # a move needs hold_ms; with it, it goes through
        assert self.post("/api/inspection/answer", {"job": self.env.core.insp.job.id, "prompt_id": p["id"], "answer": "go"}).code == 400
        r = self.post("/api/inspection/answer", {"job": job_id, "prompt_id": p["id"], "answer": "go", "hold_ms": 1500})
        assert r.code == 200 and self.j(r)["ok"], r.body
        assert self.post("/api/inspection/answer", {"job": job_id, "prompt_id": p["id"], "answer": "go", "hold_ms": 1500}).code == 409
        for label in ("right_face", "home"):
            nxt = wait_for(lambda: (lambda q: q if q and q["label"] == label else None)(self.env.core.insp.job.pending), what=label)
            assert self.post("/api/inspection/answer", {"job": self.env.core.insp.job.id, "prompt_id": nxt["id"], "answer": "go", "hold_ms": 1500}).code == 200
        self.env.core.insp.job.wait_ended(10)
        job = self.j(self.get("/api/state"))["inspection"]["job"]
        assert job["state"] == "ended" and job["outcome"] == "completed" and [c["view"] for c in job["captures"]] == ["left_face", "right_face"]
        thumb = self.get("/api/inspection/image?box_id=boxH&path=" + job["captures"][0]["color_rel"])
        assert thumb.code == 200 and thumb.body.startswith(b"\x89PNG")
        # the motion switch went off again; the coordinator's gates were never touched
        wait_for(lambda: self.j(self.get("/api/state"))["inspection"]["motion"]["on"] is False, what="motion switch off")
        assert not self.env.bridge.names("set_gates")

    def test_stop_endpoint_stops_the_job(self):
        os.environ["FAKE_MODE"] = "slow"
        try:
            assert self.start().code == 200
            p = self.pending("per_move")
            assert self.post("/api/inspection/answer", {"job": self.env.core.insp.job.id, "prompt_id": p["id"], "answer": "go", "hold_ms": 1500}).code == 200
            wait_for(lambda: self.env.core.insp.job.move and self.env.core.insp.job.move["phase"] == "moving", what="moving")
            r = self.post("/api/inspection/stop", {})
            assert r.code == 200 and "STOP" in self.j(r)["message"]
            self.env.core.insp.job.wait_ended(10)
            assert self.j(self.get("/api/state"))["inspection"]["job"]["outcome"] == "stopped"
            assert self.post("/api/inspection/stop", {}).code == 409
        finally:
            os.environ.pop("FAKE_MODE", None)

    def test_gates_on_refuse_the_start_and_the_cut_enable_is_refused_while_running(self):
        self.env.bridge.set_gate_values(True)
        assert self.post("/api/inspection/motion", {"enabled": True}).code == 409
        r = self.start(motion=False, execute=False)
        assert r.code == 409 and "execution_enabled" in self.j(r)["message"]
        self.env.bridge.set_gate_values(False)
        assert self.start().code == 200
        self.pending()
        r = self.fetch("/api/action", method="POST", body=json.dumps({"action": "set_execution_enabled", "args": {"enabled": True}}), headers=self.hdr())
        assert r.code == 409 and "inspection is running" in self.j(r)["message"]
        assert self.post("/api/inspection/stop", {}).code == 200
        self.env.core.insp.job.wait_ended(10)

    def test_a_second_start_and_a_cut_are_refused_while_running(self):
        assert self.start().code == 200
        self.pending()
        r = self.start(box_id="boxZ")
        assert r.code == 409 and "already running" in self.j(r)["message"]
        r = self.fetch("/api/action", method="POST", body=json.dumps({"action": "execute", "args": {"plan_seq": 3}}), headers=self.hdr())
        assert r.code == 409 and "inspection" in self.j(r)["message"]
        r = self.fetch("/api/action", method="POST", body=json.dumps({"action": "detect"}), headers=self.hdr())
        assert r.code == 409
        assert self.post("/api/inspection/stop", {}).code == 200
        self.env.core.insp.job.wait_ended(10)


class TestFilesAndTruth(InspHttp):
    def test_image_endpoint_is_confined_to_the_box_directory(self):
        box = self.tmp / "dataset" / "boxF"
        (box / "before").mkdir(parents=True)
        (box / "before" / "a_color.png").write_bytes(b"\x89PNG0123")
        (self.tmp / "dataset" / "secret.png").write_bytes(b"x")
        (box / "evil.png").symlink_to(self.tmp / "dataset" / "secret.png")
        assert self.get("/api/inspection/image?box_id=boxF&path=before/a_color.png").code == 200
        for path in ("../secret.png", "before/../../secret.png", "/etc/passwd", "%2e%2e/secret.png", "..%2fsecret.png", "x.json", ""):
            assert self.get("/api/inspection/image?box_id=boxF&path=" + path).code in (400, 404), path
        assert self.get("/api/inspection/image?box_id=boxF&path=evil.png").code == 404                      # symlink leaving the box
        assert self.get("/api/inspection/image?box_id=..&path=secret.png").code == 400
        assert self.get("/api/inspection/image?box_id=boxF").code == 400
        assert self.fetch("/api/inspection/image?box_id=boxF&path=before/a_color.png", method="POST", body="{}", headers=self.hdr()).code == 405

    def test_truth_mask_views_and_save(self):
        import base64
        import io
        from PIL import Image
        d = session(self.tmp)
        (d / "after").mkdir()
        Image.new("RGB", (64, 32)).save(d / "after" / "left_face_color.png")
        (d / "after" / "left_face_meta.json").write_text(json.dumps({"line": "left_face", "span_mm": [0.0, 300.0], "camera_info": {"size_wh": [64, 32]},
                                                                    "predicted": {"line_px": [[0, 5], [30, 5], None]}}))
        v = self.j(self.get("/api/inspection/truth?box_id=boxT"))["views"]
        assert v["left_face"][0]["view"] == "left_face" and v["left_face"][0]["mask"] is False and v["left_face"][0]["size_wh"] == [64, 32]

        def png(size, mode="RGB", val=(255, 255, 255)):
            b = io.BytesIO()
            Image.new(mode, size, val).save(b, "PNG")
            return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        lines = {"left_face": {"fully_cut": False, "uncut_text": "0-20"}}
        for bad in ({"../x": png((64, 32))}, {"left_face": png((10, 10))}, {"left_face": "!!notbase64"}, {"nope": png((64, 32))},
                    {"left_face": base64.b64encode(b"not a png").decode()}):
            r = self.post("/api/inspection/truth", {"box_id": "boxT", "lines": lines, "masks": bad})
            assert r.code == 400, (bad, r.body)
        assert not (d / "truth.json").exists() and not (d / "after" / "left_face_uncut_mask.png").exists()
        r = self.post("/api/inspection/truth", {"box_id": "boxT", "lines": lines, "masks": {"left_face": png((64, 32))}})
        assert r.code == 200, r.body
        m = Image.open(d / "after" / "left_face_uncut_mask.png")
        assert m.mode == "L" and m.size == (64, 32) and set(m.getdata()) == {255}
        assert not list((d / "after").glob("*.tmp"))
        assert self.j(self.get("/api/inspection/truth?box_id=boxT"))["views"]["left_face"][0]["mask"] == "after/left_face_uncut_mask.png"
        r = self.post("/api/inspection/truth", {"box_id": "boxT", "overwrite": True, "lines": lines, "masks": {"left_face": None}})
        assert r.code == 200 and not (d / "after" / "left_face_uncut_mask.png").exists()

    def test_truth_views_offer_the_scene_photo_for_the_top_seam_and_a_scene_mask_saves(self):
        import base64
        import io
        from PIL import Image
        d = session(self.tmp)
        (d / "after").mkdir()
        K = [[200.0, 0.0, 96.0], [0.0, 200.0, 54.0], [0.0, 0.0, 1.0]]
        Image.new("RGB", (192, 108)).save(d / "after" / "scene_color.png")
        (d / "after" / "scene_meta.json").write_text(json.dumps({"camera_info": {"K": K, "D": [0.0] * 8, "size_wh": [192, 108]},
                                                                "T_world_camera": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}))
        (d / "after" / "snapshot.json").write_text(json.dumps({"seam_start": {"x": -0.2, "y": 0.0, "z": 2.0}, "seam_end": {"x": 0.2, "y": 0.0, "z": 2.0}}))
        Image.new("RGB", (64, 32)).save(d / "after" / "left_face_color.png")
        pred = [[2.0 + 2.0 * i, 5.0] for i in range(25)]
        (d / "after" / "left_face_meta.json").write_text(json.dumps({"line": "left_face", "kind": "face", "span_mm": [0.0, 300.0], "camera_info": {"size_wh": [64, 32]},
                                                                    "predicted": {"line_px": pred}}))
        v = self.j(self.get("/api/inspection/truth?box_id=boxT"))["views"]
        t = v["top_seam"][0]
        assert t["view"] == "scene" and t["image"] == "after/scene_color.png" and t["size_wh"] == [192, 108] and t["mask"] is False
        assert t["span_mm"] == pytest.approx([0.0, 400.0], abs=1e-6) and len(t["line_px"]) == 25 and t["source"] in ("projected", "refined")
        # direction: sample 0 / mm 0 = seam_start (world x = -0.2 -> u = 96 - 20 = 76), the last sample = seam_end; 2 m away at fx 200: 0.1 px per mm
        assert t["line_px"][0][0] == pytest.approx(76.0, abs=0.5) and t["line_px"][-1][0] == pytest.approx(116.0, abs=0.5)
        assert t["px_per_mm"][0] == pytest.approx(0.1, rel=1e-3) and t["band_mm"] == 12.0
        # faces: sample 0 is the reference (back) end, exactly the meta's order; a face never shows up under top_seam
        f = v["left_face"][0]
        assert f["view"] == "left_face" and f["line_px"][0] == pred[0] and f["line_px"][-1] == pred[-1] and f["source"] == "predicted"
        assert [x["view"] for x in v["left_face"]] == ["left_face"]

        def png(size):
            b = io.BytesIO()
            Image.new("L", size, 255).save(b, "PNG")
            return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        lines = {"top_seam": {"fully_cut": False, "uncut_text": "0-100"}}
        r = self.post("/api/inspection/truth", {"box_id": "boxT", "lines": lines, "masks": {"scene": png((64, 32))}})
        assert r.code == 400 and "192x108" in self.j(r)["message"] and not (d / "after" / "scene_uncut_mask.png").exists()
        r = self.post("/api/inspection/truth", {"box_id": "boxT", "lines": lines, "masks": {"scene": png((192, 108))}})
        assert r.code == 200, r.body
        assert Image.open(d / "after" / "scene_uncut_mask.png").size == (192, 108)
        assert self.j(self.get("/api/inspection/truth?box_id=boxT"))["views"]["top_seam"][0]["mask"] == "after/scene_uncut_mask.png"

    def test_truth_get_and_post(self):
        d = session(self.tmp)
        r = self.get("/api/inspection/truth?box_id=boxT")
        info = self.j(r)
        assert r.code == 200 and info["lines"]["top_seam"]["length_mm"] == 441.0 and info["existing"] is None and info["has_session"]
        assert self.get("/api/inspection/truth?box_id=nobox").code == 404 and self.get("/api/inspection/truth?box_id=../x").code == 400
        r = self.post("/api/inspection/truth", {"box_id": "boxT", "lines": {"left_face": {"fully_cut": False, "uncut_text": "0-50, 40-60"}}})
        assert r.code == 400 and "overlap" in self.j(r)["message"] and not (d / "truth.json").exists()
        r = self.post("/api/inspection/truth", {"box_id": "boxT", "lines": {"left_face": {"fully_cut": False, "uncut_text": "0-50"}, "top_seam": {"fully_cut": True}}})
        assert r.code == 200 and (d / "truth.json").exists(), r.body
        assert self.j(self.get("/api/inspection/truth?box_id=boxT"))["existing"]["lines"]["left_face"]["uncut_mm"] == [[0.0, 50.0]]
        r = self.post("/api/inspection/truth", {"box_id": "boxT", "lines": {"top_seam": {"fully_cut": True}}})
        assert r.code == 409 and self.j(r)["needs_overwrite"] is True
        r = self.post("/api/inspection/truth", {"box_id": "boxT", "overwrite": True, "lines": {"top_seam": {"fully_cut": True}}})
        assert r.code == 200 and self.j(r)["backup"]
