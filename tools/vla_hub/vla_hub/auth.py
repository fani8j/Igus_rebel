"""Per-run access token, media cookie secret and request origin checks (same scheme as src/dual_cut_ui, no ROS).

* ``/api/*``: ``X-Token`` header (the page keeps the token in sessionStorage; it is taken from the URL once).
* ``/media/*``: ``<video>`` / ``<img>`` cannot send headers.  ``POST /api/session`` (valid token) sets an HttpOnly,
  SameSite=Strict cookie holding a SEPARATE random secret, so a leaked media URL never reveals the API token.
* Every route checks the Host header (DNS rebinding); a POST also checks Origin.
* With opt-in LAN access (``--lan``) the one LAN address is accepted as Host / Origin too, and only 127.0.0.1 and the
  LAN subnet may connect at all (``client_ok``, checked in server.GuardedApp before any handler).
"""
import hmac
import ipaddress
import logging
import os
import re
import secrets
import stat
from typing import Optional

_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{32,64}")
_log = logging.getLogger("vla_hub.auth")


def read_saved_token(path: str) -> Optional[str]:
    """The token in ``path`` when the file is a regular file (no symlink) of the current user without group/other
    permission bits and its content looks like a token; otherwise None."""
    try:
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            return None
        with open(path, "r", encoding="utf-8") as f:
            text = f.read(256).strip()
    except (OSError, UnicodeDecodeError):
        return None
    return text if _TOKEN_RE.fullmatch(text) else None


def save_token(path: str, token: str) -> None:
    """Atomic write, file 0600, directory 0700 when it has to be created."""
    d = os.path.dirname(path) or "."
    os.makedirs(d, mode=0o700, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (token + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def load_or_create_token(path: str, new: bool = False) -> str:
    """Reuse the saved token (see :func:`read_saved_token`) unless ``new``; else make one and store it.  A write
    failure is only a warning: the hub then runs with a per-run token."""
    if not new:
        t = read_saved_token(path)
        if t:
            return t
    t = secrets.token_urlsafe(24)
    try:
        save_token(path, t)
    except OSError as e:
        _log.warning("could not store the access token in %s (%s); using a token for this run only", path, e)
    return t

COOKIE_NAME = "vla_media"


class Auth:
    def __init__(self, port: int, token: Optional[str] = None, media_secret: Optional[str] = None,
                 lan_addr: Optional[str] = None, lan_net=None):
        self.port = int(port)
        self.lan_addr = lan_addr                     # opt-in LAN access: the one extra address (see vla_hub.lan)
        self.lan_net = ipaddress.ip_network(lan_net) if (lan_addr and lan_net) else (
            ipaddress.ip_network(f"{lan_addr}/24", strict=False) if lan_addr else None)
        self.token = token or secrets.token_urlsafe(24)
        self.media_secret = media_secret or secrets.token_urlsafe(24)

    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/?token={self.token}"

    def lan_url(self) -> Optional[str]:
        return f"http://{self.lan_addr}:{self.port}/?token={self.token}" if self.lan_addr else None

    def lan_base(self) -> Optional[str]:
        return f"http://{self.lan_addr}:{self.port}" if self.lan_addr else None

    def client_ok(self, ip: Optional[str]) -> bool:
        """Source address check, done before any handler: 127.0.0.1 always; with LAN access also the LAN subnet."""
        try:
            a = ipaddress.ip_address(ip or "")
        except ValueError:
            return False
        if a == ipaddress.ip_address("127.0.0.1"):
            return True
        return bool(self.lan_net is not None and a.version == 4 and a in self.lan_net)

    @staticmethod
    def _same(a: str, b: Optional[str]) -> bool:
        if not b:
            return False
        return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8", "ignore"))

    def valid(self, header_value: Optional[str]) -> bool:
        return self._same(self.token, header_value)

    def media_ok(self, cookie_value: Optional[str]) -> bool:
        return self._same(self.media_secret, cookie_value)

    def allowed_origins(self):
        o = {f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}"}
        if self.lan_addr:
            o.add(f"http://{self.lan_addr}:{self.port}")
        return o

    def origin_ok(self, origin: Optional[str]) -> bool:
        """A POST must carry no Origin header (curl, some same-origin fetches) or one of ours."""
        return origin is None or origin in self.allowed_origins()

    def host_ok(self, host: Optional[str]) -> bool:
        """Reject foreign Host headers (DNS rebinding); a missing Host (HTTP/1.0) is accepted."""
        ok = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        if self.lan_addr:
            ok.add(f"{self.lan_addr}:{self.port}")
        return host is None or host in ok
