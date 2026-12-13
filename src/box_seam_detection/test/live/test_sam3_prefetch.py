"""live.detector._Sam3Prefetch: exact call -> the prefetched response; never two queries in flight."""

import threading
import time

import pytest

from box_seam_detection.live import detector as det


class _Query:
    def __init__(self, error=None, delay=0.05):
        self.calls, self.active, self.max_active = [], 0, 0
        self.error, self.delay, self.lock = error, delay, threading.Lock()

    def __call__(self, image, timeout_s=300):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
            self.calls.append((image, timeout_s))
        if self.error is not None:
            raise self.error
        return {"ok": True, "image": image, "n": len(self.calls)}


def test_exact_call_gets_the_prefetched_response_once():
    q = _Query()
    p = det._Sam3Prefetch(q, "/a.png", 30)
    assert p.take(("/a.png",), {"timeout_s": 30}) == (True, {"ok": True, "image": "/a.png", "n": 1})
    assert p.take(("/a.png",), {"timeout_s": 30}) == (False, None)     # second call goes to SAM3
    assert q.calls == [("/a.png", 30)] and p.close() is None and p.query_s > 0


@pytest.mark.parametrize("args, kwargs", [(("/b.png",), {"timeout_s": 30}), (("/a.png",), {"timeout_s": 5}),
                                          (("/a.png",), {"timeout_s": 30, "gates": {}})])
def test_other_calls_wait_for_the_prefetch_and_are_not_answered(args, kwargs):
    q = _Query(delay=0.1)
    p = det._Sam3Prefetch(q, "/a.png", 30)
    assert p.take(args, kwargs) == (False, None)
    assert q.active == 0 and q.calls == [("/a.png", 30)]          # prefetch finished before the caller queries
    assert p.take(("/a.png",), {"timeout_s": 30})[0] is True       # still available for the exact call


def test_prefetch_error_is_raised_to_the_exact_caller():
    err = RuntimeError("sam3 down")
    p = det._Sam3Prefetch(_Query(error=err), "/a.png", 30)
    with pytest.raises(RuntimeError, match="sam3 down"):
        p.take(("/a.png",), {"timeout_s": 30})
    assert p.close() is None


def test_unconsumed_prefetch_is_waited_for_and_its_error_returned():
    err = RuntimeError("eof")
    q = _Query(error=err, delay=0.1)
    p = det._Sam3Prefetch(q, "/a.png", 30)
    assert p.close() is err and q.active == 0
    assert det._Sam3Prefetch(_Query(), "/a.png", 30).close() is None
