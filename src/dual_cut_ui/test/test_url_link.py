"""URL file of this UI and the validated link to the VLA UI (no ROS)."""
import os
import stat

import pytest

from dual_cut_ui import url_link as U

URL = "http://127.0.0.1:8096/?token=abcDEF_-123"
VLA = "http://127.0.0.1:8097/?token=xyz_DEF-456"


def test_write_is_0600_in_a_0700_dir_and_atomic(tmp_path):
    p = tmp_path / "cache" / "dual_cut_ui" / "url"
    assert U.write_url_file(URL, str(p)) is True
    assert p.read_text() == URL + "\n"
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600 and stat.S_IMODE(os.stat(p.parent).st_mode) == 0o700
    assert os.listdir(p.parent) == ["url"]                                 # no temp file left
    U.write_url_file(URL + "2", str(p))
    assert p.read_text() == URL + "2\n"


def test_remove_only_when_it_still_holds_our_url(tmp_path):
    p = tmp_path / "url"
    U.write_url_file(URL, str(p))
    U.remove_url_file(URL, str(p))
    assert not p.exists()
    U.write_url_file(URL, str(p))
    U.write_url_file("http://127.0.0.1:8096/?token=other", str(p))       # another instance replaced it
    U.remove_url_file(URL, str(p))
    assert p.exists()
    U.remove_url_file(URL, str(tmp_path / "missing"))                    # no error


def test_write_failure_is_tolerated(tmp_path, caplog):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert U.write_url_file(URL, str(blocker / "sub" / "url")) is False   # parent is a file
    assert U.write_url_file(URL, str(tmp_path)) is False                  # target is a directory
    assert os.listdir(tmp_path) == ["file"] or sorted(os.listdir(tmp_path)) == ["file"]


def test_empty_path_disables_writing_and_removing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert U.write_url_file(URL, "") is False
    U.remove_url_file(URL, "")
    assert os.listdir(tmp_path) == []
    assert U.VlaLink("").get() is None


def test_vla_link_valid_missing_garbage_nonlocal_and_disappearing(tmp_path):
    p = tmp_path / "vla"
    link = U.VlaLink(str(p))
    assert link.get() is None                                              # missing
    p.write_text(VLA + "\n")
    assert link.get() == VLA
    assert link.get() == VLA                                               # cached path
    p.write_text("http://127.0.0.1:8098/?token=newtoken\n")                # restarted vla_hub
    assert link.get() == "http://127.0.0.1:8098/?token=newtoken"
    for bad in ("garbage", "", "javascript:alert(1)", "http://evil.example:8097/?token=abc", "http://localhost:8097/?token=abc",
                "http://127.0.0.1:8097/?token=", "http://127.0.0.1:8097/?token=a b", "http://127.0.0.1:8097/?token=a&x=1",
                "http://127.0.0.1:8097/other?token=abc", "https://127.0.0.1:8097/?token=abc", "http://127.0.0.1.evil.com:80/?token=a",
                "http://user@127.0.0.1:8097/?token=abc", "http://127.0.0.1:8097/?token=abc#x", "\x00\xff"):
        p.write_bytes(bad.encode("latin-1") + b"\n")
        assert link.get() is None, bad
    p.write_text(VLA + "\n")
    assert link.get() == VLA
    p.unlink()
    assert link.get() is None                                              # vla_hub stopped
    p.write_bytes(b"\xff\xfe\n")
    assert link.get() is None                                              # undecodable


def test_vla_link_only_first_line_counts(tmp_path):
    p = tmp_path / "vla"
    p.write_text(VLA + "\nhttp://evil.example/\n")
    assert U.VlaLink(str(p)).get() == VLA
    p.write_text("http://evil.example/\n" + VLA + "\n")
    assert U.VlaLink(str(p)).get() is None
