"""``process_capture(..., _image=...)`` (decoded image handed over by the detector) must give the same
record and image as decoding the file itself, and must never share memory with the caller's array."""
import json
from pathlib import Path

import numpy as np

import test_autolabel_v2_plane_trim as T  # noqa: E402
from box_seam_detection.core import pipeline as _p  # noqa: E402
from box_seam_detection.core.autolabel import depth_top as _depth  # noqa: E402
from box_seam_detection.core.config import default_config  # noqa: E402


def _dump(rec):
    return json.dumps(rec, sort_keys=True, default=str)


def test_image_handoff_equals_decode_and_is_a_private_copy(monkeypatch, tmp_path):
    real_top = _depth.estimate_top
    T._patch(monkeypatch)
    monkeypatch.setattr(_depth, "estimate_top", real_top)
    paths = T._setup(tmp_path)
    ref_rec, _ = _p.process_capture("x", paths, default_config(), source="sam3_live",
                                    session=T._Session(T.TRUE_TOP))
    decoded = _p.cv2.imread(paths["image"], _p.cv2.IMREAD_COLOR)
    mine = decoded.copy()
    calls = []
    real_imread = _p.cv2.imread
    monkeypatch.setattr(_p.cv2, "imread", lambda *a, **k: calls.append(a) or real_imread(*a, **k))
    rec, dbg = _p.process_capture("x", paths, default_config(), source="sam3_live",
                                  session=T._Session(T.TRUE_TOP),
                                  _image=(str(Path(paths["image"]).resolve()), mine))
    assert not calls                                        # no second decode
    assert _dump(rec) == _dump(ref_rec)
    assert dbg["bgr"].dtype == decoded.dtype and np.array_equal(dbg["bgr"], decoded)
    assert dbg["bgr"] is not mine and not np.shares_memory(dbg["bgr"], mine)
    # a hand-off for another file is ignored (decoded from the manifest path as before)
    _p.process_capture("x", paths, default_config(), source="sam3_live",
                       session=T._Session(T.TRUE_TOP), _image=("/elsewhere.png", mine))
    assert calls
