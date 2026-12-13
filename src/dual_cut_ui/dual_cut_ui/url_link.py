"""URL files for the link between the cutting UI and the VLA UI (display only; no ROS imports, nothing here touches the robot).

Both UIs listen on 127.0.0.1 with a per-run random token, so a fixed link cannot work.  This UI writes its own token URL to
``~/.cache/dual_cut_ui/url`` (dir 0700, file 0600) and reads the VLA UI's URL from ``~/.cache/vla_hub/url``.  Whatever is read is
validated strictly before it reaches the page.
"""
import logging
import os
import re
import tempfile
import threading
from typing import Optional

LOG = logging.getLogger("dual_cut_ui")
DEFAULT_URL_FILE = "~/.cache/dual_cut_ui/url"
DEFAULT_VLA_URL_FILE = "~/.cache/vla_hub/url"
VLA_URL_RE = re.compile(r"^http://127\.0\.0\.1:[0-9]{1,5}/\?token=[A-Za-z0-9_-]{1,200}$")


def write_url_file(url: str, path: str) -> bool:
    """Atomic write (temp file in the same dir, then rename).  Never raises: a failure is a warning, the UI starts anyway."""
    if not path:
        return False
    path = os.path.expanduser(path)
    tmp = None
    try:
        d = os.path.dirname(path) or "."
        os.makedirs(d, mode=0o700, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".url.")
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, (url + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        os.replace(tmp, path)
        tmp = None
        return True
    except OSError as e:
        LOG.warning("cannot write the URL file %s: %s (the link from the VLA UI will not appear)", path, e)
        return False
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass


def remove_url_file(url: str, path: str) -> None:
    """Remove the file only if it still holds OUR url (another instance may have replaced it)."""
    if not path:
        return
    path = os.path.expanduser(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            if f.readline(2000).strip() != url:
                return
        os.remove(path)
    except (OSError, UnicodeDecodeError):
        pass


class VlaLink:
    """The VLA UI URL from ``path`` (empty path = disabled).  A stat per call; the file is re-read only when it changed."""

    def __init__(self, path: str):
        self.path = os.path.expanduser(path) if path else ""
        self._sig = None
        self._url: Optional[str] = None
        self._lock = threading.Lock()

    def get(self) -> Optional[str]:
        if not self.path:
            return None
        try:
            st = os.stat(self.path)
        except OSError:
            with self._lock:
                self._sig, self._url = None, None
            return None
        sig = (st.st_mtime_ns, st.st_size, st.st_ino)
        with self._lock:
            if sig == self._sig:
                return self._url
        url = None
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                line = f.readline(2000).strip()
            if VLA_URL_RE.match(line):
                url = line
        except (OSError, UnicodeDecodeError):
            pass
        with self._lock:
            self._sig, self._url = sig, url
        return url
