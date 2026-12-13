"""H.264 copies of recorder videos (rec_video.py): made on the first request in <store>/cache/rec_video, never next to the source; one ffmpeg at a time;
the original is served when ffmpeg is missing or fails; size cap of the cache folder.  Skipped without ffmpeg."""
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("tornado")
from tornado.testing import AsyncHTTPTestCase  # noqa: E402

from fixtures import build_world, write_real_infer  # noqa: E402
from test_runs_recorded import write_rec  # noqa: E402
from vla_hub.auth import Auth  # noqa: E402
from vla_hub.catalog import Catalog  # noqa: E402
from vla_hub.rec_video import ConversionTimeout, RecVideo  # noqa: E402
from vla_hub.server import Context, make_app  # noqa: E402
from vla_hub.store import Store  # noqa: E402

pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed")


def make_video(path: Path, codec="mpeg4", dur=1, color="red"):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:s=64x48:d={dur}:r=10", "-c:v", codec, "-pix_fmt", "yuv420p", "-an", str(path)], check=True)
    return path


def codec_of(p) -> str:
    return subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip()


@pytest.fixture
def rv(tmp_path):
    return RecVideo(Store(tmp_path / "store"), cap_gb=1.0)


def test_first_request_converts_and_the_second_hits_the_cache(rv, tmp_path):
    src = make_video(tmp_path / "rec" / "head.mp4")
    before = sorted(os.listdir(src.parent))
    assert codec_of(src) == "mpeg4"
    out = rv.path_for(str(src))
    assert out != str(src) and out.startswith(rv.dir + os.sep) and codec_of(out) == "h264"
    assert rv.path_for(str(src)) == out and rv.runs == 1                                  # cached: no second ffmpeg
    assert sorted(os.listdir(src.parent)) == before                                       # nothing next to the source
    assert not [n for n in os.listdir(rv.dir) if n.startswith(".")]                       # no temp file left


def test_changed_source_gets_a_new_copy(rv, tmp_path):
    src = make_video(tmp_path / "rec" / "head.mp4")
    a = rv.path_for(str(src))
    make_video(src, color="blue", dur=2)
    b = rv.path_for(str(src))
    assert a != b and rv.runs == 2 and codec_of(b) == "h264"


def test_h264_source_is_served_as_it_is(rv, tmp_path):
    src = make_video(tmp_path / "x" / "a.mp4", codec="libx264")
    assert rv.path_for(str(src)) == str(src) and rv.runs == 0
    assert rv.path_for(str(tmp_path / "x" / "p.jpg")) == str(tmp_path / "x" / "p.jpg")


def test_concurrent_requests_run_one_ffmpeg(rv, tmp_path):
    src = make_video(tmp_path / "rec" / "head.mp4", dur=3)
    got = []
    ts = [threading.Thread(target=lambda: got.append(rv.path_for(str(src)))) for _ in range(3)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert len(got) == 3 and len(set(got)) == 1 and rv.runs == 1 and codec_of(got[0]) == "h264"


@pytest.mark.parametrize("tool", ["false", "no-such-ffmpeg-binary"])
def test_ffmpeg_failure_serves_the_original(tmp_path, tool):
    src = make_video(tmp_path / "rec" / "head.mp4")
    r = RecVideo(Store(tmp_path / "store"), ffmpeg=tool)
    assert r.path_for(str(src)) == str(src)
    assert r.path_for(str(src)) == str(src) and r.runs == 1                                # a failure is not retried in a loop
    assert not [n for n in os.listdir(r.dir) if n.endswith(".mp4")] if os.path.isdir(r.dir) else True


def test_cache_cap_evicts_the_oldest_inside_the_cache_folder_only(tmp_path):
    r = RecVideo(Store(tmp_path / "store"), cap_gb=1e-9)                                   # about 1 byte: every older copy goes
    a = make_video(tmp_path / "rec" / "a.mp4", color="red")
    b = make_video(tmp_path / "rec" / "b.mp4", color="green")
    (tmp_path / "store" / "cache").mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "store" / "cache" / "keep.mp4"
    outside.write_bytes(b"not in the cache folder")
    os.makedirs(r.dir, exist_ok=True)
    note = Path(r.dir) / "note.txt"
    note.write_text("x")
    link = Path(r.dir) / "link.mp4"
    victim = tmp_path / "victim.mp4"
    victim.write_bytes(b"v" * 10)
    os.symlink(victim, link)
    pa = r.path_for(str(a))
    assert os.path.isfile(pa)                                                              # the copy just made is kept
    time.sleep(0.05)
    pb = r.path_for(str(b))
    assert os.path.isfile(pb) and not os.path.exists(pa)                                   # the oldest copy went
    assert outside.exists() and note.exists() and victim.exists() and a.exists() and b.exists()


def test_timeout_kills_the_child_by_its_pid(tmp_path):
    fake = tmp_path / "slow_ffmpeg.sh"
    fake.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid\nsleep 30\n")
    fake.chmod(0o755)
    src = make_video(tmp_path / "rec" / "head.mp4")
    r = RecVideo(Store(tmp_path / "store"), timeout_s=1.0, ffmpeg=str(fake))
    t0 = time.time()
    with pytest.raises(ConversionTimeout):
        r.path_for(str(src))
    assert time.time() - t0 < 10
    pid = int((tmp_path / "pid").read_text())
    time.sleep(0.3)
    assert not os.path.exists(f"/proc/{pid}") or open(f"/proc/{pid}/stat").read().split()[2] == "Z"
    assert not [n for n in os.listdir(r.dir) if n.startswith(".")]


class TestRoute(AsyncHTTPTestCase):
    def get_app(self):
        self._tmp = tempfile.TemporaryDirectory()
        w = build_world(Path(self._tmp.name))
        root = Path(self._tmp.name) / "gm"
        write_real_infer(root / "modelX" / "real_infer_logs" / "real_infer_20261203_232030.jsonl")
        rec = root / "modelX" / "real_infer_logs" / "20261203_232030_rec"
        write_rec(rec)
        make_video(rec / "head.mp4", dur=2)
        self.src = rec / "head.mp4"
        self.catalog = Catalog(w.config(recorded_run_roots=[str(root)]))
        self.ctx = Context(self.catalog, Auth(self.get_http_port(), token="t", media_secret="s"), display_check=lambda: True)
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

    def media(self, name, headers=None):
        return self.fetch(f"/media/run_rec?id=real_infer_20261203_232030&name={name}", headers=dict(headers or {}, Cookie="vla_media=s"))

    def test_route_serves_the_h264_copy_with_range(self):
        orig = self.src.read_bytes()
        r = self.media("head.mp4")
        assert r.code == 200 and r.body != orig and r.headers["Content-Type"] == "video/mp4"
        copy = Path(self.ctx.rec_video.dir)
        files = [p for p in copy.iterdir() if p.suffix == ".mp4"]
        assert len(files) == 1 and codec_of(files[0]) == "h264" and r.body == files[0].read_bytes()
        r2 = self.media("head.mp4", {"Range": "bytes=0-7"})
        assert r2.code == 206 and r2.body == r.body[:8] and r2.headers["Content-Range"] == f"bytes 0-7/{len(r.body)}"
        assert self.ctx.rec_video.runs == 1 and self.src.read_bytes() == orig                  # second request: cache; the source is untouched
        assert self.media("overview.jpg").code == 200                                        # other media pass through unchanged
