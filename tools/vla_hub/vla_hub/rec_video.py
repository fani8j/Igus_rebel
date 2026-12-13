"""Browser-playable copies of recorder videos.

The recorder writes MPEG-4 Part 2 mp4 files, which browsers do not play.  For a ``/media/run_rec`` request of such a ``.mp4`` the hub makes ONE H.264 copy
in ``<store>/cache/rec_video/<key>.mp4`` (key = hash of real path + mtime_ns + size, so a changed source gets a new copy) and serves that.  Nothing is
ever written next to the source.  At most one ffmpeg runs at a time (a lock; a second request for the same video waits and then finds the copy),
niced to 19, killed by its recorded PID after ``timeout_s``.  ffmpeg missing or failing -> the original file is served.  The cache is capped
(``rec_video_cache_gb``): above the cap the oldest copies of that folder (only) are deleted.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import threading
import time

from .util import file_sig

FFMPEG_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an"]


class ConversionTimeout(Exception):
    pass


class RecVideo:
    def __init__(self, store, cap_gb: float = 5.0, timeout_s: float = 120.0, ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe"):
        self.store, self.cap_bytes = store, int(max(0.0, float(cap_gb)) * 1024 ** 3)
        self.timeout_s, self.ffmpeg, self.ffprobe = timeout_s, ffmpeg, ffprobe
        self.dir = os.path.join(str(store.dir), "cache", "rec_video")
        self._lock = threading.Lock()                 # one ffmpeg at a time
        self._failed: set = set()                     # keys that failed in this process: the original is served, no retry loop
        self.runs = 0                                 # ffmpeg conversions started (tests)

    def _codec(self, src: str):
        def probe():
            try:
                r = subprocess.run(["nice", "-n", "19", self.ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", src],
                                   capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
                return r.stdout.strip().split("\n")[0] if r.returncode == 0 else None
            except (OSError, subprocess.SubprocessError):
                return None
        return self.store.cache.memo("rec_codec", src, file_sig([src]), probe)

    def _key(self, src: str) -> str:
        st = os.stat(src)
        return hashlib.sha1(f"{os.path.realpath(src)}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:32]

    def path_for(self, src: str) -> str:
        """The file to serve for ``src``: the original (not an mp4, already h264, codec unknown, ffmpeg missing or failed) or the cached H.264 copy.
        Raises :class:`ConversionTimeout` when the conversion ran out of time (the child is killed)."""
        if not src.lower().endswith(".mp4"):
            return src
        codec = self._codec(src)
        if codec is None or codec == "h264":
            return src
        key = self._key(src)
        out = os.path.join(self.dir, key + ".mp4")
        if os.path.isfile(out):
            return out
        if key in self._failed:
            return src
        with self._lock:                              # a second request for the same video waits here, then finds the copy
            if os.path.isfile(out):
                return out
            if key in self._failed:
                return src
            try:
                os.makedirs(self.dir, exist_ok=True)
            except OSError:
                return src
            tmp = os.path.join(self.dir, f".{key}.{os.getpid()}.tmp.mp4")
            self.runs += 1
            try:
                p = subprocess.Popen(["nice", "-n", "19", self.ffmpeg, "-nostdin", "-v", "error", "-y", "-i", src] + FFMPEG_ARGS + ["-f", "mp4", tmp],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
            except OSError:
                self._failed.add(key)
                return src
            pid = p.pid                               # `nice` execs ffmpeg: the same pid; its own session, so killing the group takes nothing else
            try:
                _, err = p.communicate(timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pid, 9)
                except OSError:
                    pass
                p.communicate()
                self._rm(tmp)
                raise ConversionTimeout(f"the video conversion took longer than {int(self.timeout_s)} s")
            if p.returncode != 0 or not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
                self._failed.add(key)
                self._rm(tmp)
                return src
            try:
                os.replace(tmp, out)
            except OSError:
                self._rm(tmp)
                return src
            self._evict(keep=out)
            return out

    @staticmethod
    def _rm(p: str):
        try:
            os.unlink(p)
        except OSError:
            pass

    def _evict(self, keep: str):
        """Delete the oldest copies (this folder only, regular files, never a link) while the folder is over the cap."""
        try:
            files = []
            with os.scandir(self.dir) as it:
                for e in it:
                    if e.name.endswith(".mp4") and not e.name.startswith(".") and e.is_file(follow_symlinks=False):
                        st = e.stat(follow_symlinks=False)
                        files.append((st.st_mtime_ns, e.path, st.st_size))
            total = sum(f[2] for f in files)
            for _, path, size in sorted(files):
                if total <= self.cap_bytes:
                    break
                if path == keep:
                    continue
                self._rm(path)
                total -= size
        except OSError:
            pass
