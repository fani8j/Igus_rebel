"""capture.main(): an UNCONFIRMED stop prints the e-stop banner, exits 4 and keeps the collision objects until the operator types ACK."""
import os

import numpy as np
import pytest

pytest.importorskip("rclpy")
import capture as C
import cin_io as cio
from conftest import LEFT_CALIB, SNAPSHOTS


class FakeIO:
    instances = []

    camera_plan = {"camera_domain": 207, "main_domain": 207, "separate_context": False, "camera_localhost_only": None}

    def __init__(self, *a):
        self.prefix = "cin_deadbeef_"
        self.cleaning = False
        self.removed = 0
        self.shut = 0
        self.answers = []
        self.prompts = []
        FakeIO.instances.append(self)

    def request_stop(self, why=""):
        pass

    def remove_cin_objects(self):
        self.removed += 1
        return []

    def prompt(self, text, quit_on_q=True):
        self.prompts.append(text)
        a = self.answers.pop(0)
        if a is None:
            raise cio.UserStop("stdin closed")
        return a

    def q_arm(self, arm):
        return np.zeros(6)

    def shutdown(self):
        self.shut += 1


def argv(tmp_path, *extra):
    return ["--stage", "before", "--box-id", "b", "--snapshot", SNAPSHOTS[0], "--out", str(tmp_path), "--allow-unmounted",
            "--left-calib", LEFT_CALIB, *extra]


def prepare(monkeypatch, exc, answers):
    FakeIO.instances.clear()

    def make(*a):
        io = FakeIO()
        io.answers = list(answers)
        return io
    monkeypatch.setattr(cio, "IO", make)
    monkeypatch.setenv("ROS_DOMAIN_ID", "207")

    def boom(run, io, box, arms, mounts):
        raise exc
    monkeypatch.setattr(C, "_run", boom)


def test_unconfirmed_stop_banner_exit4_objects_kept_without_ack(monkeypatch, tmp_path, capsys):
    prepare(monkeypatch, C.StopUnconfirmed("left_face: stop not confirmed"), ["no"])
    rc = C.main(argv(tmp_path))
    out = capsys.readouterr().out
    assert rc == 4
    assert "STOP UNCONFIRMED - USE THE E-STOP" in out and "NOT removed" in out and "LEFT IN THE PLANNING SCENE" in out
    io = FakeIO.instances[0]
    assert io.removed == 0 and io.shut == 1


def test_ack_removes_objects_stdin_closed_keeps_them(monkeypatch, tmp_path, capsys):
    prepare(monkeypatch, C.StopUnconfirmed("x"), ["ACK"])
    assert C.main(argv(tmp_path)) == 4
    assert FakeIO.instances[0].removed == 1
    prepare(monkeypatch, C.StopUnconfirmed("x"), [None])
    assert C.main(argv(tmp_path)) == 4
    assert FakeIO.instances[0].removed == 0


def test_normal_failures_remove_objects_without_asking(monkeypatch, tmp_path):
    for exc, rc in ((cio.UserStop("q"), 130), (RuntimeError("x"), 1), (C.PlanError_("p"), 3)):
        prepare(monkeypatch, exc, [])
        assert C.main(argv(tmp_path)) == rc
        io = FakeIO.instances[0]
        assert io.removed == 1 and io.prompts == []


def test_stop_unconfirmed_flag_set_by_run_forces_exit_4(monkeypatch, tmp_path):
    FakeIO.instances.clear()
    monkeypatch.setattr(cio, "IO", lambda *a: FakeIO())
    monkeypatch.setenv("ROS_DOMAIN_ID", "207")

    def flag(run, io, box, arms, mounts):
        run.stop_unconfirmed = True
        io.answers = [""]
        raise RuntimeError("other error")
    monkeypatch.setattr(C, "_run", flag)
    assert C.main(argv(tmp_path)) == 4


@pytest.mark.parametrize("bad", [["--home-tol", "0.2"], ["--box-padding", "-1"], ["--distance", "nan"], ["--distance", "5"], ["--box-padding", "0.2"]])
def test_bad_numeric_inputs_refused_before_anything(monkeypatch, tmp_path, bad):
    monkeypatch.setenv("ROS_DOMAIN_ID", "207")
    monkeypatch.setattr(cio, "IO", lambda *a: (_ for _ in ()).throw(AssertionError("IO must not be created")))
    with pytest.raises(SystemExit, match="REFUSED"):
        C.main(argv(tmp_path, *bad))


def test_camera_args_are_passed_to_io_and_bad_values_refused(monkeypatch, tmp_path):
    got = {}

    class Rec(FakeIO):
        def __init__(self, dom=None, lo=-1):
            super().__init__()
            got["args"] = (dom, lo)
    FakeIO.instances.clear()
    monkeypatch.setattr(cio, "IO", Rec)
    monkeypatch.setenv("ROS_DOMAIN_ID", "12")
    monkeypatch.setattr(C, "_run", lambda *a: 0)
    assert C.main(argv(tmp_path, "--camera-domain", "11", "--camera-localhost-only", "0")) == 0
    assert got["args"] == (11, 0)
    assert C.main(argv(tmp_path)) == 0 and got["args"] == (None, -1)
    for bad in (["--camera-domain", "-3"], ["--camera-domain", "999"]):
        with pytest.raises(SystemExit, match="REFUSED"):
            C.main(argv(tmp_path, *bad))
    with pytest.raises(SystemExit):
        C.main(argv(tmp_path, "--camera-localhost-only", "2"))
