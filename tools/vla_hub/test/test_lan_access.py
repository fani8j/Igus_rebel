"""Opt-in LAN access (2026-11-18): option parsing, the client-address gate, Host / Origin, url_lan, and the unchanged default."""
import json
import logging
import os
import socket
import stat
import time
import urllib.error
import urllib.request

import pytest

pytest.importorskip("tornado")

import test_http  # noqa: E402  (same folder; its Base builds a fixture hub)
from test_token_file import free_port, start_hub, stop_hub  # noqa: E402
from vla_hub import __main__ as M  # noqa: E402
from vla_hub.auth import Auth  # noqa: E402
from vla_hub.lan import LanError, interface_ipv4, resolve_lan  # noqa: E402

LAN = "192.168.50.46"
OUTSIDE = "203.0.113.9"
INSIDE = "192.168.50.77"


# --------------------------------------------------------------------------------------------------- option parsing
def fake_lookup(iface):
    table = {"wlx": ("192.168.50.46", "255.255.255.0"), "big": ("10.1.2.3", "255.255.0.0"), "pub": ("8.8.8.8", "255.0.0.0"),
             "lo": ("127.0.0.1", "255.0.0.0")}
    if iface not in table:
        raise LanError(f"--lan {iface}: no such interface or it has no IPv4 address")
    return table[iface]


def test_interface_resolves_to_address_and_its_subnet():
    a, n = resolve_lan("wlx", iface_lookup=fake_lookup)
    assert a == LAN and str(n) == "192.168.50.0/24"
    a, n = resolve_lan("big", iface_lookup=fake_lookup)
    assert a == "10.1.2.3" and str(n) == "10.1.0.0/16"


def test_plain_address_is_slash_24_unless_net_given():
    assert str(resolve_lan("192.168.50.46")[1]) == "192.168.50.0/24"
    assert str(resolve_lan("192.168.50.46", "192.168.48.0/22")[1]) == "192.168.48.0/22"


@pytest.mark.parametrize("spec", ["0.0.0.0", "::", "127.0.0.1", "127.5.5.5", "8.8.8.8", "169.254.1.1", "172.32.0.1", "::1",
                                  "fe80::1", "", "  ", "a/b", "pub", "lo", "nosuchif"])
def test_refused_values(spec):
    with pytest.raises(LanError):
        resolve_lan(spec, iface_lookup=fake_lookup)


@pytest.mark.parametrize("net", ["0.0.0.0/0", "10.0.0.0/7", "192.168.60.0/24", "8.8.8.0/24", "garbage", "192.168.50.46/32"])
def test_refused_net(net):
    with pytest.raises(LanError):
        resolve_lan(LAN, net)


def test_real_interface_without_ipv4_or_missing():
    with pytest.raises(LanError):
        interface_ipv4("definitely_not_an_if")


def test_main_refuses_bad_lan_before_anything(capsys):
    assert M.main(["--lan", "0.0.0.0", "--no-open"]) == 2
    assert "not allowed" in capsys.readouterr().err
    assert M.main(["--lan", "8.8.8.8", "--no-open"]) == 2


def test_main_lan_net_needs_lan():
    with pytest.raises(SystemExit):
        M.main(["--lan-net", "192.168.50.0/24"])


def test_port_is_free_checks_both_addresses():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    try:
        assert not M.port_is_free(port)
        assert not M.port_is_free(port, LAN)
    finally:
        s.close()
    assert M.port_is_free(port)
    assert not M.port_is_free(port, "192.0.2.77")        # an address that is not ours cannot be bound


def test_auth_client_and_host_rules():
    a = Auth(8097)
    assert a.client_ok("127.0.0.1") and not a.client_ok(LAN) and not a.client_ok(None) and not a.client_ok("junk")
    assert not a.host_ok(f"{LAN}:8097") and not a.origin_ok(f"http://{LAN}:8097") and a.lan_url() is None
    b = Auth(8097, token="t" * 32, lan_addr=LAN, lan_net="192.168.50.0/24")
    assert b.client_ok("127.0.0.1") and b.client_ok(INSIDE) and b.client_ok(LAN) and not b.client_ok(OUTSIDE)
    assert not b.client_ok("192.168.51.1") and not b.client_ok("::1") and not b.client_ok("::ffff:127.0.0.1")
    assert b.host_ok(f"{LAN}:8097") and b.host_ok("127.0.0.1:8097") and b.host_ok("localhost:8097")
    for bad in (LAN, f"{LAN}:8098", "evil.example:8097", f"{LAN}.evil.example:8097", "192.168.50.47:8097", "0.0.0.0:8097"):
        assert not b.host_ok(bad), bad
    assert b.origin_ok(f"http://{LAN}:8097") and not b.origin_ok(f"http://{LAN}:8098") and not b.origin_ok("http://evil.example:8097")
    assert not b.origin_ok(f"https://{LAN}:8097")
    assert b.lan_url() == f"http://{LAN}:8097/?token={'t' * 32}"


# --------------------------------------------------------------------------------------------------- the HTTP layer
class LanHttp(test_http.Base):
    """Fixture hub with LAN access on; ``self.client_ip`` is what the app sees as the source address (the test client
    itself always connects from 127.0.0.1)."""
    client_ip = INSIDE

    def get_app(self):
        app = super().get_app()
        a = self.auth
        a.lan_addr = LAN
        a.lan_net = __import__("ipaddress").ip_network("192.168.50.0/24")
        orig = app.find_handler
        test = self

        def spoof(request, **kw):
            request.remote_ip = test.client_ip
            return orig(request, **kw)
        app.find_handler = spoof
        return app

    def host(self):
        return f"{LAN}:{self.get_http_port()}"


class TestGate(LanHttp):
    PATHS = ["/", "/static/app.js", "/api/overview", "/api/nothing", "/favicon.ico", "/media/run_image?id=x&name=y"]

    def test_outside_client_gets_403_everywhere_even_with_token_and_cookie(self):
        self.client_ip = OUTSIDE
        for p in self.PATHS:
            r = self.fetch(p, headers={"X-Token": test_http.TOKEN, "Host": self.host(), "Cookie": f"vla_media={test_http.SECRET}"})
            assert r.code == 403, p
            assert test_http.TOKEN not in r.body.decode()
        r = self.fetch("/api/action", method="POST", body="{}", headers={"X-Token": test_http.TOKEN, "Host": self.host()})
        assert r.code == 403

    def test_other_subnet_refused(self):
        self.client_ip = "192.168.3.10"                    # the robot network
        assert self.fetch("/", headers={"Host": self.host()}).code == 403

    def test_inside_client_needs_the_token(self):
        self.client_ip = INSIDE
        assert self.fetch("/", headers={"Host": self.host()}).code == 200
        assert self.fetch("/static/app.js", headers={"Host": self.host()}).code == 200
        assert self.fetch("/api/overview", headers={"Host": self.host()}).code == 401
        assert self.fetch("/api/overview", headers={"Host": self.host(), "X-Token": "wrong"}).code == 401
        r = self.fetch("/api/overview", headers={"Host": self.host(), "X-Token": test_http.TOKEN})
        assert r.code == 200
        hub = json.loads(r.body)["hub"]["lan"]
        assert hub == {"on": True, "url": f"http://{self.host()}", "via_lan": True, "client_ip": INSIDE}
        assert test_http.TOKEN not in json.dumps(hub)

    def test_local_page_sees_the_lan_status(self):
        self.client_ip = "127.0.0.1"
        r = self.fetch("/api/overview", headers={"X-Token": test_http.TOKEN})
        hub = json.loads(r.body)["hub"]["lan"]
        assert hub["on"] and hub["via_lan"] is False and hub["url"] == f"http://{self.host()}"

    def test_media_cookie_works_through_the_lan_address(self):
        self.client_ip = INSIDE
        r = self.fetch("/api/session", method="POST", body="{}", headers={"X-Token": test_http.TOKEN, "Host": self.host(),
                                                                          "Origin": f"http://{self.host()}"})
        assert r.code == 200
        ck = r.headers["Set-Cookie"]
        assert "vla_media=" in ck and "HttpOnly" in ck and "SameSite=Strict" in ck and "Domain" not in ck
        r = self.fetch("/media/run_image?id=20261110_100000&name=images/q00001_head.jpg",
                       headers={"Host": self.host(), "Cookie": f"vla_media={test_http.SECRET}"})
        assert r.code != 401 and r.code != 403
        r = self.fetch("/media/run_image?id=20261110_100000&name=images/q00001_head.jpg", headers={"Host": self.host()})
        assert r.code == 401

    def test_host_and_origin_rules_over_http(self):
        self.client_ip = INSIDE
        for bad in ("evil.example:%d" % self.get_http_port(), f"{LAN}:1", LAN, "192.168.50.99:%d" % self.get_http_port()):
            r = self.fetch("/api/overview", headers={"X-Token": test_http.TOKEN, "Host": bad})
            assert r.code == 403, bad
        r = self.fetch("/api/session", method="POST", body="{}", headers={"X-Token": test_http.TOKEN, "Host": self.host(), "Origin": "http://evil.example"})
        assert r.code == 403

    def test_each_new_remote_client_is_logged_once_without_token(self):
        self.client_ip = INSIDE
        records = []
        h = logging.Handler()
        h.emit = lambda rec: records.append(rec.getMessage())
        lg = logging.getLogger("vla_hub")
        lg.addHandler(h)
        old = lg.level
        lg.setLevel(logging.INFO)
        try:
            for _ in range(3):
                self.fetch("/api/overview", headers={"X-Token": test_http.TOKEN, "Host": self.host()})
            self.client_ip = "127.0.0.1"
            self.fetch("/", headers={})
        finally:
            lg.removeHandler(h)
            lg.setLevel(old)
        assert sum(1 for m in records if m == f"LAN client {INSIDE} connected") == 1
        assert not any("127.0.0.1 connected" in m for m in records)
        assert not any(test_http.TOKEN in m for m in records)


class TestDefaultUnchanged(test_http.Base):
    def test_without_lan_nothing_new_is_accepted(self):
        port = self.get_http_port()
        assert self.auth.lan_addr is None and self.auth.lan_net is None
        assert self.fetch("/api/overview", headers={"X-Token": test_http.TOKEN, "Host": f"{LAN}:{port}"}).code == 403
        assert self.fetch("/api/session", method="POST", body="{}",
                          headers={"X-Token": test_http.TOKEN, "Origin": f"http://{LAN}:{port}"}).code == 403
        hub = json.loads(self.fetch("/api/overview", headers={"X-Token": test_http.TOKEN}).body)["hub"]["lan"]
        assert hub == {"on": False, "url": None, "via_lan": False, "client_ip": None}

    def test_a_non_local_source_is_refused_without_lan(self):
        app = self._app if hasattr(self, "_app") else None
        a = self.auth
        assert not a.client_ok(INSIDE) and a.client_ok("127.0.0.1")


# --------------------------------------------------------------------------------------------------- real processes
def test_default_hub_binds_only_loopback_and_writes_no_url_lan(tmp_path):
    port = free_port()
    p, url = start_hub(tmp_path, port, "--per-run-token")
    try:
        assert not (tmp_path / "run" / "url_lan").exists()
        try:
            addr = interface_ipv4("wlo1")[0]
        except LanError:
            addr = None
        if addr:
            s = socket.socket()
            s.settimeout(2)
            try:
                assert s.connect_ex((addr, port)) != 0               # nothing listens there
            finally:
                s.close()
    finally:
        stop_hub(p)


def test_lan_hub_url_lan_mode_removed_on_exit_and_no_token_in_log(tmp_path):
    try:
        addr = interface_ipv4("wlo1")[0]
    except LanError:
        pytest.skip("no wlo1 address on this computer")
    port = free_port() + 0
    # the hub runs on a high test port, bound to the Wi-Fi address and 127.0.0.1 only, for the length of this test
    tok = tmp_path / "tok"
    p, url = start_hub(tmp_path, port, "--lan", addr, token_file=str(tok))
    out = ""
    try:
        run = tmp_path / "run"
        lan_file = run / "url_lan"
        for _ in range(50):
            if lan_file.exists():
                break
            time.sleep(0.1)
        assert stat.S_IMODE(os.stat(lan_file).st_mode) == 0o600
        token = url.split("token=")[1]
        assert lan_file.read_text().strip() == f"http://{addr}:{port}/?token={token}"
        assert (run / "url").read_text().strip() == f"http://127.0.0.1:{port}/?token={token}"
        r = urllib.request.urlopen(urllib.request.Request(f"http://{addr}:{port}/api/overview", headers={"X-Token": token}), timeout=60)
        assert r.status == 200 and json.loads(r.read())["hub"]["lan"]["via_lan"] is True
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(urllib.request.Request(f"http://{addr}:{port}/api/overview"), timeout=10)
        assert ei.value.code == 401
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(urllib.request.Request(f"http://{addr}:{port}/api/overview", headers={"X-Token": token, "Host": f"evil:{port}"}), timeout=10)
        assert ei.value.code == 403
    finally:
        stop_hub(p)
        out = p.stdout.read() if p.stdout else ""
    assert not (tmp_path / "run" / "url_lan").exists() and not (tmp_path / "run" / "url").exists()
    assert token not in out.replace(f"?token={token}", "")           # printed URLs only; no other log line carries it
    assert "LAN access ON" in out
