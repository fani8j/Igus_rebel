"""live.detector.apply_server_cpu_affinity: P-cores of a hybrid CPU, never widens, never raises."""

from box_seam_detection.live import detector as det


def _run(tmp_path, env, current=frozenset(range(28)), pcores="0-15\n", write=True):
    f = tmp_path / "cpus"
    if write:
        f.write_text(pcores)
    applied = {}
    out = det.apply_server_cpu_affinity(environ=env, pcore_file=f,
                                        setter=lambda pid, cpus: applied.update(cpus=set(cpus)),
                                        getter=lambda pid: set(current))
    return out, applied.get("cpus")


def test_auto_pins_to_pcores(tmp_path):
    out, cpus = _run(tmp_path, {})
    assert cpus == set(range(16)) and out == ",".join(str(c) for c in range(16))


def test_auto_without_hybrid_cpu_does_nothing(tmp_path):
    assert _run(tmp_path, {}, write=False) == (None, None)


def test_off(tmp_path):
    assert _run(tmp_path, {det.SERVER_AFFINITY_ENV: "off"}) == (None, None)


def test_explicit_list_and_never_widens(tmp_path):
    out, cpus = _run(tmp_path, {det.SERVER_AFFINITY_ENV: "0-3,20"}, current={2, 3, 4, 20})
    assert cpus == {2, 3, 20} and out == "2,3,20"


def test_no_overlap_or_bad_text_is_ignored(tmp_path):
    assert _run(tmp_path, {}, current={20, 21}) == (None, None)
    assert _run(tmp_path, {det.SERVER_AFFINITY_ENV: "x-y"}) == (None, None)


class _FakeServer:
    usable = True

    def __init__(self, mode):
        self.sam3_mode, self.killed = mode, False

    def kill(self):
        self.killed = True


def test_persistent_pool_retires_servers_with_their_own_sam3(monkeypatch):
    from box_seam_detection.live import orchestrator as orch
    daemon, local = _FakeServer("daemon"), _FakeServer("subprocess")
    monkeypatch.setattr(orch, "_PERSISTENT_POOL", [daemon, local, None])
    assert orch._persistent_server_dead(local) and not orch._persistent_server_dead(daemon)
    orch.retire_local_sam3_servers()
    assert local.killed and not daemon.killed
    assert orch._PERSISTENT_POOL == [daemon, None, None]
