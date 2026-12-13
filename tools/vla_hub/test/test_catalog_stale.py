"""A slow rebuild of the catalog (busy external drive, 2026-11-17) must not make the pages wait: an expired state is handed out at once while ONE
background thread rebuilds it; a read blocks only when there is no state (first read, after invalidate() / refresh())."""
import threading
import time

from vla_hub.catalog import Catalog


def slow_catalog(world, ttl):
    c = Catalog(world.config(), memo_ttl_s=ttl)
    gate, calls, orig = threading.Event(), [], c._build

    def build():
        calls.append(time.monotonic())
        if len(calls) > 1:
            assert gate.wait(20), "the test never released the slow rebuild"
        return orig()
    c._build = build
    return c, gate, calls


def wait_for(cond, s=10.0):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_an_expired_state_is_served_while_one_rebuild_runs(world):
    c, gate, calls = slow_catalog(world, ttl=0.05)
    first = c._get()                                    # first read: blocks, builds
    time.sleep(0.1)                                     # the memo time is over
    t0 = time.monotonic()
    for _ in range(20):
        assert c._get() is first                        # old state, at once, although the rebuild hangs
    assert time.monotonic() - t0 < 1.0
    assert wait_for(lambda: len(calls) == 2) and len(calls) == 2      # exactly one rebuild was started
    gate.set()
    assert wait_for(lambda: c._get() is not first)      # the new state takes over when the rebuild is done
    assert wait_for(lambda: not c._bg_running)


def test_invalidate_still_gives_the_new_state_to_the_next_read(world):
    c, gate, calls = slow_catalog(world, ttl=300.0)
    first = c._get()
    gate.set()
    c.invalidate()
    assert c._get() is not first and len(calls) == 2
    c.refresh()
    assert len(calls) == 2 and c._get() is not None and len(calls) == 3


def test_memo_time_zero_rebuilds_on_every_read(world):
    c, gate, calls = slow_catalog(world, ttl=0.0)
    gate.set()
    a, b = c._get(), c._get()
    assert a is not b and len(calls) == 2 and not c._bg_running


def test_a_failed_background_rebuild_keeps_the_old_state(world):
    c = Catalog(world.config(), memo_ttl_s=0.05)
    first = c._get()
    orig, n = c._build, []

    def boom():
        n.append(1)
        raise OSError("drive gone")
    c._build = boom
    time.sleep(0.1)
    assert c._get() is first
    assert wait_for(lambda: n and not c._bg_running)
    assert c._get() is first                            # still served; a new attempt starts
    c._build = orig
    assert wait_for(lambda: c._get() is not first)


def test_readers_do_not_wait_for_a_slow_background_build(world):
    c, gate, calls = slow_catalog(world, ttl=0.05)
    first = c._get()
    time.sleep(0.1)
    c._get()                                            # starts the slow background build
    assert wait_for(lambda: len(calls) == 2)
    done = []

    def readers():
        c.list_reports()                                # _reports_state takes the catalog lock
        c.list_runs()                                   # what known_id() reads: the old state, at once
        done.append(1)
    t = threading.Thread(target=readers, daemon=True)
    t.start()
    t.join(5)
    assert done, "a reader waited behind the background build"
    gate.set()
    assert wait_for(lambda: not c._bg_running)


def test_a_build_started_before_refresh_is_discarded(world):
    c, gate, calls = slow_catalog(world, ttl=0.05)
    first = c._get()
    time.sleep(0.1)
    c._get()
    assert wait_for(lambda: len(calls) == 2)
    t0 = time.monotonic()
    c.refresh()                                         # must not wait for the hanging build
    assert time.monotonic() - t0 < 2.0
    assert c._state is None
    gate.set()
    assert wait_for(lambda: not c._bg_running)
    assert c._state is None                             # the stale build did not overwrite the forced state
    assert c._get() is not first
