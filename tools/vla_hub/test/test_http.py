"""HTTP layer against a fixture catalog (test/fixtures.py in tmp dirs): routes, auth, media + Range, sidecar, actions."""
import json
import os
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("tornado")
from tornado.testing import AsyncHTTPTestCase  # noqa: E402

from fixtures import build_world  # noqa: E402
from vla_hub.auth import Auth  # noqa: E402
from vla_hub.catalog import Catalog  # noqa: E402
from vla_hub.server import Context, make_app, parse_range, read_cut_url  # noqa: E402

TOKEN = "test-token-123"
SECRET = "media-secret-456"
BLOB = bytes(range(256)) * 4            # 1024 bytes with a known pattern


def nan_hook(name):
    raise ValueError(f"non-finite JSON constant {name}")


class Base(AsyncHTTPTestCase):
    display = True

    def get_app(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.world = build_world(Path(self._tmp.name))
        self.cut_file = Path(self._tmp.name) / "cut_url"
        self.cut_file.write_text("http://127.0.0.1:8096/?token=abc\n")
        cfg = self.world.config(cut_ui_url_file=str(self.cut_file))
        self.catalog = Catalog(cfg)
        self.auth = Auth(self.get_http_port(), token=TOKEN, media_secret=SECRET)
        self.ctx = Context(self.catalog, self.auth, display_check=lambda: self.display)
        # a video with known bytes for the Range tests
        self.vid = self.world.datasets / "ds_clean" / "videos" / "observation.images.head" / "chunk-000" / "file-000.mp4"
        self.vid.write_bytes(BLOB)
        static = Path(self._tmp.name) / "static"
        static.mkdir()
        (static / "index.html").write_text('<html><script src="/static/app.js"></script>vla</html>')
        (static / "app.js").write_text("//js")
        (static / "fonts").mkdir()
        (static / "fonts" / "f.woff2").write_bytes(b"font")
        self.app_static = str(static)
        return make_app(self.ctx, str(static))

    def tearDown(self):
        self.ctx.jobs.shutdown(1.0)
        self.ctx.viewer.stop(1.0)
        self.ctx.shutdown_pools()
        self._tmp.cleanup()
        super().tearDown()

    def hdr(self, **extra):
        h = {"X-Token": TOKEN}
        h.update(extra)
        return h

    def get(self, path, **kw):
        return self.fetch(path, headers=self.hdr(**kw.pop("headers", {})), **kw)

    def post(self, path, body, **hdr):
        return self.fetch(path, method="POST", body=json.dumps(body), headers=self.hdr(**hdr))

    def media(self, path, headers=None, method="GET", cookie=SECRET):
        h = dict(headers or {})
        if cookie is not None:
            h["Cookie"] = f"vla_media={cookie}"
        return self.fetch(path, headers=h, method=method)

    @staticmethod
    def j(resp):
        return json.loads(resp.body, parse_constant=nan_hook)


class TestAuth(Base):
    API = ["/api/overview", "/api/datasets", "/api/dataset?id=ds_clean", "/api/episode?id=ds_clean&episode=0", "/api/models",
           "/api/model?id=runA-10k", "/api/runs", "/api/run?id=20261110_100000", "/api/reports",
           "/api/report?id=report_20261108.md", "/api/jobs", "/api/nothing"]

    def test_token_required_on_every_api_route(self):
        for p in self.API:
            assert self.fetch(p).code == 401, p
            assert self.fetch(p, headers={"X-Token": "wrong"}).code == 401, p
        for p in ("/api/session", "/api/action", "/api/sidecar"):
            assert self.fetch(p, method="POST", body="{}").code == 401, p

    def test_foreign_host_is_refused(self):
        for p in self.API[:3]:
            r = self.fetch(p, headers=self.hdr(Host="evil.example:80"))
            assert r.code == 403, p
        r = self.fetch("/media/run_image?id=20261110_100000&name=images/q00001_head.jpg",
                       headers={"Host": "evil.example", "Cookie": f"vla_media={SECRET}"})
        assert r.code == 403

    def test_post_with_foreign_origin_is_refused(self):
        for p, b in (("/api/session", {}), ("/api/action", {"action": "refresh"}),
                     ("/api/sidecar", {"section": "datasets", "id": "ds_clean", "fields": {"notes": "x"}})):
            assert self.post(p, b, Origin="http://evil.example").code == 403, p
            assert self.post(p, b, Origin="null").code == 403, p
            assert self.post(p, b, Origin=f"http://127.0.0.1:{self.get_http_port()}").code == 200, p

    def test_index_is_public_and_static_served(self):
        r = self.fetch("/")
        assert r.code == 200 and b"vla" in r.body
        assert r.headers["Cache-Control"] == "no-store" and "default-src 'self'" in r.headers["Content-Security-Policy"]
        assert b"/static/app.js?v=" in r.body                  # versioned asset
        r = self.fetch("/static/app.js")
        assert r.code == 200 and r.headers["Cache-Control"] == "no-cache"
        r = self.fetch("/static/app.js?v=123")                 # versioned: Tornado's long cache, not no-cache
        assert r.code == 200 and "max-age=" in r.headers["Cache-Control"] and "no-cache" not in r.headers["Cache-Control"]
        assert int(r.headers["Cache-Control"].split("max-age=")[1].split(",")[0]) > 86400
        r = self.fetch("/static/fonts/f.woff2")                # unversioned font: one day
        assert r.code == 200 and r.headers["Cache-Control"] == "max-age=86400"

    def test_gzip_only_when_started_with_lan(self):
        assert make_app(self.ctx, self.app_static).settings["compress_response"] is False      # this hub is localhost-only
        self.auth.lan_addr = "192.168.1.5"
        app = make_app(self.ctx, self.app_static)
        assert app.settings["compress_response"] is True

    def test_media_needs_the_cookie(self):
        url = "/media/run_image?id=20261110_100000&name=images/q00001_head.jpg"
        assert self.fetch(url).code == 401
        assert self.media(url, cookie="wrong").code == 401
        assert self.fetch(url, headers=self.hdr()).code == 401          # the API token is not the media credential
        assert self.media(url).code == 200

    def test_session_sets_httponly_samesite_cookie(self):
        r = self.post("/api/session", {})
        assert r.code == 200
        sc = r.headers["Set-Cookie"]
        assert sc.startswith(f"vla_media={SECRET}") and "HttpOnly" in sc and "SameSite=Strict" in sc and "Path=/media" in sc
        assert self.fetch("/api/session", method="POST", body="{}").code == 401      # no token, no cookie
        assert SECRET not in TOKEN


class TestRoutes(Base):
    def test_overview(self):
        d = self.j(self.get("/api/overview"))
        assert d["counts"]["datasets"] == 6 and d["roots"][0]["kind"] == "drive"
        assert d["hub"]["cut_ui_url"] == "http://127.0.0.1:8096/?token=abc"
        assert d["hub"]["display"] is True and d["hub"]["rerun"]["running"] is False and d["hub"]["robot"] is False

    def test_cut_url_only_when_file_exists_and_is_local(self):
        self.cut_file.write_text("https://evil.example/\n")
        assert self.j(self.get("/api/overview"))["hub"]["cut_ui_url"] is None
        self.cut_file.unlink()
        assert self.j(self.get("/api/overview"))["hub"]["cut_ui_url"] is None
        assert read_cut_url("") is None

    def test_datasets_and_dataset(self):
        ds = self.j(self.get("/api/datasets"))
        assert {d["id"] for d in ds} >= {"ds_clean", "raw_set/rec_a"}
        d = self.j(self.get("/api/dataset?id=ds_clean"))
        assert d["dataset"]["id"] == "ds_clean" and len(d["episodes"]) == 2 and d["quality"] is None
        assert d["episodes"][0]["quality"] is None
        nested = self.j(self.get("/api/dataset?id=raw_set/rec_a"))             # ids may contain '/'
        assert nested["dataset"]["id"] == "raw_set/rec_a"

    def test_episode(self):
        d = self.j(self.get("/api/episode?id=ds_clean&episode=0&max_points=100"))
        assert d["points"] <= 100 and len(d["t"]) == d["points"] and d["videos"][0]["name"] in ("head", "wrist_right")
        assert "arm_right" in d["arms"]

    def test_models_runs_reports_jobs(self):
        assert {m["id"] for m in self.j(self.get("/api/models"))} >= {"runA-10k", "modelX"}
        m = self.j(self.get("/api/model?id=runA-10k"))
        assert m["backend"] == "turbovla" and m["training_curve"]["points"]
        runs = self.j(self.get("/api/runs"))
        assert any(r["id"] == "20261110_100000" for r in runs)
        r = self.j(self.get("/api/run?id=20261110_100000"))
        assert r["series"]["points"] == 5
        assert len(self.j(self.get("/api/reports"))) == 3
        rep = self.j(self.get("/api/report?id=results_20261109_x"))
        assert "Result X" in rep["text"]
        jobs = self.j(self.get("/api/jobs"))
        assert [j["kind"] for j in jobs["jobs"]] == ["quality_report", "open_rerun", "model_import"] and jobs["jobs"][0]["state"] == "idle"

    def test_errors(self):
        assert self.get("/api/dataset").code == 400                                    # missing id
        assert self.get("/api/dataset?id=nope").code == 404
        assert self.get("/api/model?id=nope").code == 404
        assert self.get("/api/run?id=nope").code == 404
        assert self.get("/api/report?id=nope").code == 404
        assert self.get("/api/episode?id=ds_clean&episode=abc").code == 400
        assert self.get("/api/episode?id=ds_clean&episode=-1").code == 400
        assert self.get("/api/episode?id=ds_clean&episode=99").code == 404
        assert self.get("/api/episode?id=ds_clean&episode=0&max_points=5").code == 400
        assert self.get("/api/does_not_exist").code == 404
        r = self.get("/api/dataset?id=nope")
        assert self.j(r)["ok"] is False and "nope" in self.j(r)["message"]

    def test_no_nan_in_any_json(self):
        for p in TestAuth.API[:-1]:
            r = self.get(p)
            assert r.code == 200, p
            self.j(r)                                       # parse_constant raises on NaN/Infinity
            assert b"NaN" not in r.body and b"Infinity" not in r.body

    def test_invalid_episode_message_has_no_filesystem_path(self):
        for q in ("episode=99", "episode=1000000"):
            r = self.get(f"/api/episode?id=ds_clean&{q}")
            body = r.body.decode()
            assert r.code == 404 and "has no episode" in body
            assert str(self.world.root) not in body and "ValueError" not in body and "Traceback" not in body and "/" not in self.j(r)["message"].replace("ds_clean", "")

    def test_favicon_is_public_and_empty(self):
        r = self.fetch("/favicon.ico")
        assert r.code == 204 and r.body == b""

    def test_replay_record_joint_log_keeps_rows_with_a_phase_column(self):
        from fixtures import write_replay_record
        d = write_replay_record(Path(self.catalog.cfg.store_dir), "replay_2")
        (d / "joints.csv").write_text("t_s,phase,q1,q2,q3,q4,q5,q6,c1,c2,c3,c4,c5,c6,track_err_deg\n"
                                      + "\n".join(f"{i * 0.1:.2f},{'approach' if i < 3 else 'replay'},0.1,0.2,0.3,0.4,0.5,0.6,0.1,0.2,0.3,0.4,0.5,0.6," + ("" if i == 0 else "0.25") for i in range(6)) + "\n")
        self.catalog.refresh()
        s = self.j(self.get("/api/run?id=replay_2"))["series"]
        assert s["columns"][0] == "phase" and "c6" in s["columns"] and len(s["rows"]) == 6
        assert s["phase"] == ["approach"] * 3 + ["replay"] * 3 and s["rows"][0][-1] is None and s["rows"][1][-1] == 0.25

    def test_responses_have_nosniff_and_no_store(self):
        r = self.get("/api/overview")
        assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["Cache-Control"] == "no-store"
        assert r.headers["Content-Type"] == "application/json"


class TestMedia(Base):
    URL = "/media/dataset_video?id=ds_clean&episode=0&key=head"

    def test_dataset_video_full_and_headers(self):
        r = self.media(self.URL)
        assert r.code == 200 and r.body == BLOB
        assert r.headers["Content-Type"] == "video/mp4" and r.headers["Accept-Ranges"] == "bytes"
        assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["Content-Length"] == "1024"
        assert self.media("/media/dataset_video?id=ds_clean&episode=1&key=observation.images.head").code == 200

    def test_range_requests(self):
        r = self.media(self.URL, {"Range": "bytes=10-19"})
        assert r.code == 206 and r.body == BLOB[10:20] and r.headers["Content-Range"] == "bytes 10-19/1024"
        r = self.media(self.URL, {"Range": "bytes=1000-"})
        assert r.code == 206 and r.body == BLOB[1000:] and r.headers["Content-Range"] == "bytes 1000-1023/1024"
        r = self.media(self.URL, {"Range": "bytes=-10"})                                # suffix
        assert r.code == 206 and r.body == BLOB[-10:] and r.headers["Content-Range"] == "bytes 1014-1023/1024"
        r = self.media(self.URL, {"Range": "bytes=0-0"})
        assert r.code == 206 and r.body == BLOB[:1]
        r = self.media(self.URL, {"Range": "bytes=1020-99999"})                         # end clamped
        assert r.code == 206 and r.body == BLOB[1020:]
        r = self.media(self.URL, {"Range": "bytes=-99999"})                             # suffix longer than the file
        assert r.code == 206 and r.body == BLOB
        for bad in ("bytes=1024-", "bytes=5000-6000", "bytes=-0"):
            r = self.media(self.URL, {"Range": bad})
            assert r.code == 416 and r.headers["Content-Range"] == "bytes */1024", bad
        for ignored in ("bytes=5-1", "garbage", "bytes=0-1,5-6", "items=0-5"):
            r = self.media(self.URL, {"Range": ignored})
            assert r.code == 200 and r.body == BLOB, ignored

    def test_head_request(self):
        r = self.media(self.URL, method="HEAD")
        assert r.code == 200 and r.body == b"" and r.headers["Content-Length"] == "1024"

    def test_large_file_is_streamed_with_correct_bytes(self):
        big = os.urandom(700_000)                                  # more than two chunks
        self.vid.write_bytes(big)
        r = self.media(self.URL)
        assert r.code == 200 and r.body == big
        r = self.media(self.URL, {"Range": "bytes=262140-524300"})
        assert r.code == 206 and r.body == big[262140:524301]

    def test_unknown_inputs(self):
        assert self.media("/media/dataset_video?id=nope&episode=0&key=head").code == 404
        assert self.media("/media/dataset_video?id=ds_clean&episode=0&key=nokey").code == 404
        assert self.media("/media/dataset_video?id=ds_clean&episode=x&key=head").code == 400
        assert self.media("/media/dataset_video?id=ds_clean&key=head").code == 400
        assert self.media("/media/dataset_video?id=ds_clean&episode=9&key=head").code == 404

    def test_run_image_and_path_safety(self):
        ok = "/media/run_image?id=20261110_100000&name=images/q00001_head.jpg"
        r = self.media(ok)
        assert r.code == 200 and r.headers["Content-Type"] == "image/jpeg" and r.body == b"\xff\xd8\xff\xd9"
        bad = {"images/../queries.jsonl": 400, "../20261110_110000/queries.jsonl": 400, "/etc/passwd": 400,
               "images/..%2f..%2fqueries.jsonl": 400, "queries.jsonl": 403, "images/q00001_head.txt": 403,
               "images/nothere.jpg": 404, "C:\\x.jpg": 400, "%2Fetc%2Fpasswd.jpg": 400}
        for name, code in bad.items():
            r = self.media(f"/media/run_image?id=20261110_100000&name={name}")
            assert r.code == code, (name, r.code)
        assert self.media("/media/run_image?id=nope&name=images/q00001_head.jpg").code == 404
        assert self.media("/media/run_image?id=20261110_100000").code == 400
        assert self.media("/media/run_image?id=bag_20261109_202728&name=x.jpg").code == 404   # bags have no media

    def test_symlink_escape_is_refused(self):
        outside = Path(self._tmp.name) / "secret.jpg"
        outside.write_bytes(b"secret")
        run = self.world.runs / "20261110_100000" / "images"
        (run / "link.jpg").symlink_to(outside)
        self.catalog.refresh()
        assert self.media("/media/run_image?id=20261110_100000&name=images/link.jpg").code == 403

    def test_run_video(self):
        r = self.media("/media/run_video?id=20261110_100000")
        assert r.code == 200 and r.headers["Content-Type"] == "video/mp4"
        assert self.media("/media/run_video?id=20261110_110000").code == 404           # no video for this run
        r = self.media("/media/run_video?id=replay_1&name=video/head.mp4")             # replay run video from the store
        assert r.code == 200
        assert self.media("/media/run_video?id=replay_1&name=run.json").code == 403

    def test_report_media(self):
        d = self.world.groot / "share" / "results_20261109_x"
        (d / "overview.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        self.catalog.refresh()
        assert self.media("/media/report?id=results_20261109_x&path=overview.jpg").code == 200
        assert self.media("/media/report?id=results_20261109_x&path=README.md").code == 403
        assert self.media("/media/report?id=report_20261108.md&path=x.jpg").code == 404

    def test_quality_files_and_csp(self):
        from vla_hub.actions import quality_dir
        q = Path(quality_dir(self.catalog.cfg.store_dir, "ds_clean"))
        q.mkdir(parents=True)
        (q / "report.html").write_text("<script>alert(1)</script>")
        (q / "ep.png").write_bytes(b"\x89PNG")
        (q / "report.json").write_text("{}")
        r = self.media("/media/quality?id=ds_clean&path=report.html")
        assert r.code == 200 and r.headers["Content-Security-Policy"] == "sandbox"
        assert r.headers["Content-Type"].startswith("text/html") and r.headers["X-Content-Type-Options"] == "nosniff"
        r = self.media("/media/quality?id=ds_clean&path=ep.png")
        assert r.code == 200 and r.headers["Content-Type"] == "image/png" and "Content-Security-Policy" not in r.headers
        for name, code in {"../../catalog.yaml": 400, "/etc/passwd": 400, "report.txt": 403, "nope.png": 404}.items():
            assert self.media(f"/media/quality?id=ds_clean&path={name}").code == code, name
        assert self.media("/media/quality?id=nope&path=report.html").code == 404
        assert self.media("/media/quality?id=ds_clean&path=report.html", cookie=None).code == 401

    def test_quality_summary_in_dataset_page(self):
        from vla_hub.actions import quality_dir
        q = Path(quality_dir(self.catalog.cfg.store_dir, "ds_clean"))
        q.mkdir(parents=True)
        eps = [{"name": "ds_clean_ep000", "episode_index": 0, "flag": "keep", "reasons": []},
               {"name": "ds_clean_ep001", "episode_index": 1, "flag": "review", "reasons": ["duration outlier"]}]
        (q / "report.json").write_text(json.dumps({"arm": "arm_right", "episodes": eps}))
        (q / "report.html").write_text("<html></html>")
        d = self.j(self.get("/api/dataset?id=ds_clean"))
        assert d["quality"]["counts"] == {"keep": 1, "review": 1, "episodes": 2} and d["quality"]["html"] == "report.html"
        names = [e["name"] for e in d["episodes"]]
        flags = {e["name"]: (e["quality"] or {}).get("flag") for e in d["episodes"]}
        assert flags[names[0]] == "keep" and flags[names[1]] == "review"
        assert d["episodes"][1]["quality"]["reasons"] == ["duration outlier"]


class TestSidecar(Base):
    def test_valid_updates_are_written_and_visible(self):
        r = self.post("/api/sidecar", {"section": "datasets", "id": "ds_clean", "fields": {"notes": "good set", "collected_by": "me"}})
        assert r.code == 200 and self.j(r)["entry"]["notes"] == "good set"
        assert self.j(self.get("/api/dataset?id=ds_clean"))["dataset"]["notes"] == "good set"
        assert (Path(self.catalog.cfg.store_dir) / "catalog.yaml").is_file()
        r = self.post("/api/sidecar", {"section": "runs", "id": "20261110_100000", "fields": {"outcome": "success", "notes": "n"}})
        assert r.code == 200
        run = [x for x in self.j(self.get("/api/runs")) if x["id"] == "20261110_100000"][0]
        assert run["outcome"] == "success" and run["notes"] == "n"
        r = self.post("/api/sidecar", {"section": "models", "id": "runA-10k", "fields": {"dataset_ids": ["ds_clean"], "notes": "z"}})
        assert r.code == 200 and self.j(r)["entry"]["dataset_ids"] == ["ds_clean"]

    def test_validation_errors_are_400_with_message(self):
        cases = [
            ({"section": "nope", "id": "ds_clean", "fields": {"notes": "x"}}, "section"),
            ({"section": "datasets", "id": "ds_clean", "fields": {"bogus": "x"}}, "unknown field"),
            ({"section": "runs", "id": "20261110_100000", "fields": {"outcome": "great"}}, "one of"),
            ({"section": "datasets", "id": "ds_clean", "fields": {"notes": "x" * 5000}}, "longer"),
            ({"section": "datasets", "id": "ds_clean", "fields": {"notes": 5}}, "string"),
            ({"section": "datasets", "id": "does_not_exist", "fields": {"notes": "x"}}, "unknown"),
            ({"section": "datasets", "id": "", "fields": {"notes": "x"}}, "id"),
            ({"section": "datasets", "id": "ds_clean", "fields": {}}, "fields"),
            ({"section": "datasets", "id": "ds_clean", "fields": "x"}, "fields"),
            ({"section": "datasets", "id": "ds_clean", "fields": {"notes": "x"}, "path": "/etc"}, "unexpected"),
        ]
        for body, word in cases:
            r = self.post("/api/sidecar", body)
            assert r.code == 400, body
            assert word in self.j(r)["message"], (body, self.j(r))
        r = self.fetch("/api/sidecar", method="POST", body="[1]", headers=self.hdr())
        assert r.code == 400
        r = self.fetch("/api/sidecar", method="POST", body="{not json", headers=self.hdr())
        assert r.code == 400
        assert not (Path(self.catalog.cfg.store_dir) / "catalog.yaml").exists()           # nothing was written


class TestActionWhitelist(Base):
    def test_unknown_action_and_bad_bodies(self):
        for body in ({"action": "rm"}, {"action": ""}, {"action": None}, {}, {"action": ["refresh"]}, {"action": "Refresh"},
                     {"action": "__class__"}, {"action": "dispatch"}, {"action": "a_refresh"}):
            r = self.post("/api/action", body)
            assert r.code == 400, body
            assert self.j(r)["ok"] is False
        assert self.fetch("/api/action", method="POST", body="[]", headers=self.hdr()).code == 400
        assert self.fetch("/api/action", method="POST", body="nope", headers=self.hdr()).code == 400

    def test_extra_or_path_like_fields_are_rejected(self):
        for body in ({"action": "refresh", "cmd": "rm -rf /"},
                     {"action": "quality_report", "id": "ds_clean", "out": "/tmp/x"},
                     {"action": "quality_report", "id": "ds_clean", "path": "/etc"},
                     {"action": "open_rerun", "id": "ds_clean", "episode": 0, "url": "rerun://evil"},
                     {"action": "open_rerun", "id": "ds_clean", "episode": 0, "args": ["--save", "/tmp/x"]},
                     {"action": "cancel_job", "kind": "quality_report", "pid": 1},
                     {"action": "close_rerun", "port": 1}):
            r = self.post("/api/action", body)
            assert r.code == 400 and "unexpected" in self.j(r)["message"], body
        assert self.ctx.jobs.snapshot()[0]["state"] == "idle"

    def test_argument_validation(self):
        assert self.post("/api/action", {"action": "quality_report", "id": "../../etc"}).code == 404
        assert self.post("/api/action", {"action": "quality_report", "id": 5}).code == 400
        assert self.post("/api/action", {"action": "quality_report"}).code == 400
        assert self.post("/api/action", {"action": "open_rerun", "id": "ds_clean", "episode": "0"}).code == 400
        assert self.post("/api/action", {"action": "open_rerun", "id": "ds_clean", "episode": True}).code == 400
        assert self.post("/api/action", {"action": "open_rerun", "id": "ds_clean", "episode": 99}).code == 400
        assert self.post("/api/action", {"action": "open_rerun", "id": "ds_clean", "episode": -1}).code == 400
        assert self.post("/api/action", {"action": "cancel_job", "kind": "rm"}).code == 400
        assert self.post("/api/action", {"action": "cancel_job", "kind": "quality_report"}).code == 409   # nothing running

    def test_simple_actions(self):
        assert self.post("/api/action", {"action": "refresh"}).code == 200
        r = self.post("/api/action", {"action": "close_rerun"})
        assert r.code == 200 and self.j(r)["ok"] is True

    def test_open_rerun_without_display_is_a_clear_409(self):
        self.display = False
        r = self.post("/api/action", {"action": "open_rerun", "id": "ds_clean", "episode": 0})
        assert r.code == 409 and "no display" in self.j(r)["message"]
        assert self.ctx.viewer.info()["running"] is False


class TestPureHelpers:
    def test_parse_range(self):
        assert parse_range(None, 100) is None and parse_range("", 100) is None
        assert parse_range("bytes=0-9", 100) == (0, 9)
        assert parse_range("bytes=90-", 100) == (90, 99)
        assert parse_range("bytes=-5", 100) == (95, 99)
        assert parse_range("bytes=-500", 100) == (0, 99)
        assert parse_range("bytes=100-", 100) == "bad" and parse_range("bytes=-0", 100) == "bad"
        assert parse_range("bytes=0-5", 0) == "bad" and parse_range("bytes=-5", 0) == "bad"
        assert parse_range("bytes=5-2", 100) is None and parse_range("bytes=1-2,4-5", 100) is None
        assert parse_range("bytes=-", 100) is None and parse_range("nonsense", 100) is None
