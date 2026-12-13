"""The hub's access token is kept in a file next to the url file (reuse, bad permissions, symlink, bad content, --new-token,
--per-run-token, isolation of a test hub through VLA_HUB_URL_FILE).  The last test starts two real hubs one after the other."""
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from vla_hub import __main__ as M
from vla_hub import auth as A

TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{32,64}$")


def test_token_file_path_follows_url_file(tmp_path, monkeypatch):
    monkeypatch.setenv("VLA_HUB_URL_FILE", str(tmp_path / "x" / "url"))
    monkeypatch.delenv("VLA_HUB_TOKEN_FILE", raising=False)
    assert M.token_file_path() == str(tmp_path / "x" / "token")
    monkeypatch.setenv("VLA_HUB_TOKEN_FILE", str(tmp_path / "other"))
    assert M.token_file_path() == str(tmp_path / "other")
    monkeypatch.delenv("VLA_HUB_URL_FILE")
    monkeypatch.delenv("VLA_HUB_TOKEN_FILE")
    assert M.token_file_path() == os.path.expanduser("~/.cache/vla_hub/token")


def test_create_then_reuse(tmp_path):
    p = str(tmp_path / "d" / "token")
    t1 = A.load_or_create_token(p)
    assert TOKEN_RE.match(t1)
    st = os.stat(p)
    assert st.st_mode & 0o777 == 0o600 and os.stat(tmp_path / "d").st_mode & 0o777 == 0o700
    assert A.load_or_create_token(p) == t1 and A.load_or_create_token(p) == t1
    assert [f for f in os.listdir(tmp_path / "d")] == ["token"]


def test_new_token_replaces(tmp_path):
    p = str(tmp_path / "token")
    t1 = A.load_or_create_token(p)
    t2 = A.load_or_create_token(p, new=True)
    assert t2 != t1 and A.load_or_create_token(p) == t2


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o660, 0o644, 0o666])
def test_group_or_other_bits_refused(tmp_path, mode):
    p = tmp_path / "token"
    good = "a" * 40
    p.write_text(good + "\n")
    p.chmod(mode)
    t = A.load_or_create_token(str(p))
    assert t != good and TOKEN_RE.match(t)
    assert os.stat(p).st_mode & 0o777 == 0o600 and p.read_text().strip() == t         # replaced, now 0600


def test_owner_bits_other_than_0600_are_fine(tmp_path):
    p = tmp_path / "token"
    p.write_text("b" * 33)
    p.chmod(0o400)
    assert A.load_or_create_token(str(p)) == "b" * 33


def test_symlink_refused(tmp_path):
    real = tmp_path / "real"
    real.write_text("c" * 40)
    real.chmod(0o600)
    link = tmp_path / "token"
    link.symlink_to(real)
    t = A.load_or_create_token(str(link))
    assert t != "c" * 40 and TOKEN_RE.match(t)
    assert not link.is_symlink() and real.read_text() == "c" * 40            # the link was replaced, its target not written


@pytest.mark.parametrize("content", ["", "short", "x" * 65, "has space " + "a" * 40, "a" * 40 + "\nsecond line", "päss" + "a" * 40, "a/b" + "c" * 40])
def test_bad_content_replaced(tmp_path, content):
    p = tmp_path / "token"
    p.write_bytes(content.encode())
    p.chmod(0o600)
    t = A.load_or_create_token(str(p))
    assert TOKEN_RE.match(t) and t != content.strip() and p.read_text().strip() == t


def test_other_owner_refused(tmp_path, monkeypatch):
    p = tmp_path / "token"
    p.write_text("d" * 40)
    p.chmod(0o600)
    monkeypatch.setattr(os, "getuid", lambda: os.stat(p).st_uid + 1)
    assert A.read_saved_token(str(p)) is None


def test_directory_in_place_of_file(tmp_path):
    (tmp_path / "token").mkdir()
    assert A.read_saved_token(str(tmp_path / "token")) is None


def test_write_failure_is_a_warning_and_a_per_run_token(tmp_path, monkeypatch):
    class Log:
        msgs = []

        def warning(self, fmt, *a):
            self.msgs.append(fmt % a)
    log = Log()
    monkeypatch.setattr(A, "_log", log)
    blocker = tmp_path / "file"
    blocker.write_text("x")
    p = str(blocker / "token")                                                # the "folder" is a file: cannot be created
    t = A.load_or_create_token(p)
    assert TOKEN_RE.match(t) and len(log.msgs) == 1 and "could not store" in log.msgs[0]
    assert t not in log.msgs[0]                                               # the token itself is never logged


# ----------------------------------------------------------------------------------------------- real hub processes
HERE = Path(__file__).resolve().parent.parent


def start_hub(tmp_path, port, *flags, token_file=None):
    env = dict(os.environ, VLA_HUB_URL_FILE=str(tmp_path / "run" / "url"), ROS_DOMAIN_ID="187", ROS_LOCALHOST_ONLY="1",
               VLA_HUB_CONFIG=str(tmp_path / "cfg.yaml"))
    if token_file:
        env["VLA_HUB_TOKEN_FILE"] = token_file
    nd = tmp_path / "nodrive"                                                 # every data root inside the empty fake drive: the hub never reads the real (often busy) drive
    (tmp_path / "cfg.yaml").write_text(f"store_dir: {tmp_path / 'store'}\ndrive_root: {nd}\ncut_ui_url_file: ''\n"
                                       f"datasets_roots: ['{nd}/datasets']\nturbovla_home: {nd}/turbovla\ngroot_home: {nd}/groot\n"
                                       f"rollout_runs_dirs: ['{nd}/groot/runs']\nreal_infer_log_globs: ['{nd}/logs/*']\nmodel_inbox_dirs: ['{nd}/inbox']\n")
    p = subprocess.Popen(["nice", "-n", "19", sys.executable, "-m", "vla_hub", "--port", str(port), "--no-open", *flags], cwd=str(HERE), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    line = ""
    end = time.monotonic() + 30
    while time.monotonic() < end:
        line = p.stdout.readline()
        if line.startswith("vla_hub: http://"):
            return p, line.split(": ", 1)[1].strip()
        if p.poll() is not None:
            break
    p.terminate()
    raise AssertionError("hub did not start: " + line)


def stop_hub(p):
    p.terminate()                                                              # SIGTERM to the PID this test started
    try:
        p.wait(15)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_two_runs_same_url_new_token_and_per_run(tmp_path):
    port = free_port()
    p, url1 = start_hub(tmp_path, port)
    try:
        assert (tmp_path / "run" / "token").is_file() and (tmp_path / "run" / "url").read_text().strip() == url1
        tok = url1.split("token=")[1]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/model_server", headers={"X-Token": tok})
        assert urllib.request.urlopen(req, timeout=10).status == 200
    finally:
        stop_hub(p)
    assert not (tmp_path / "run" / "url").exists() and (tmp_path / "run" / "token").is_file()   # url removed on exit, token stays
    p, url2 = start_hub(tmp_path, port)
    try:
        assert url2 == url1                                                    # the open tab's address still works
    finally:
        stop_hub(p)
    p, url3 = start_hub(tmp_path, port, "--new-token")
    try:
        assert url3 != url1 and (tmp_path / "run" / "token").read_text().strip() == url3.split("token=")[1]
    finally:
        stop_hub(p)
    before = (tmp_path / "run" / "token").read_text()
    p, url4 = start_hub(tmp_path, port, "--per-run-token")
    try:
        assert url4 not in (url1, url3) and (tmp_path / "run" / "token").read_text() == before        # nothing read, nothing written
    finally:
        stop_hub(p)
    p, url5 = start_hub(tmp_path, port)
    try:
        assert url5 == url3
    finally:
        stop_hub(p)


def test_test_hub_never_touches_the_operators_token(tmp_path):
    home_token = Path(os.path.expanduser("~/.cache/vla_hub/token"))
    before = home_token.read_bytes() if home_token.exists() else None
    before_m = home_token.stat().st_mtime_ns if home_token.exists() else None
    p, url = start_hub(tmp_path, free_port())
    stop_hub(p)
    assert (tmp_path / "run" / "token").is_file()
    assert (home_token.read_bytes() if home_token.exists() else None) == before
    assert (home_token.stat().st_mtime_ns if home_token.exists() else None) == before_m


def test_both_flags_refused(tmp_path):
    r = subprocess.run([sys.executable, "-m", "vla_hub", "--new-token", "--per-run-token"], cwd=str(HERE), capture_output=True, text=True, timeout=30,
                       env=dict(os.environ, VLA_HUB_URL_FILE=str(tmp_path / "u")))
    assert r.returncode == 2 and "not allowed" in r.stderr
