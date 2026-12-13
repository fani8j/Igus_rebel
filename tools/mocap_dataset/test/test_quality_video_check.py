"""quality_report.check_videos: a v3.0 mp4 shared by several episodes holds the rows of all of them."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import quality_report as qr  # noqa: E402
import video_frames  # noqa: E402
from lerobot_episode import Episode  # noqa: E402


def ep(i, n, mp4, key="observation.images.head"):
    return Episode(root=Path("/x"), episode_index=i, fps=30.0, task="t", names=[], timestamp=np.arange(n) / 30.0,
                   state=np.zeros((n, 6)), action=np.zeros((n, 6)), videos={key: (Path(mp4), float(i))})


def test_shared_file_matches_the_sum_of_the_rows(monkeypatch):
    calls = []
    monkeypatch.setattr(video_frames, "count_packets", lambda p: calls.append(str(p)) or 100)
    eps = [ep(0, 40, "/v/a.mp4"), ep(1, 60, "/v/a.mp4")]
    tot, cache = qr.video_row_totals(eps), {}
    r0, r1 = qr.check_videos(eps[0], tot, cache), qr.check_videos(eps[1], tot, cache)
    assert r0["head"] == {"frames": 100, "expected_rows": 100, "shared_file": True, "matches_rows": True} == r1["head"]
    assert calls == ["/v/a.mp4"]                                  # the file is counted once


def test_real_mismatch_is_still_flagged(monkeypatch):
    monkeypatch.setattr(video_frames, "count_packets", lambda p: 99)
    eps = [ep(0, 40, "/v/a.mp4"), ep(1, 60, "/v/a.mp4")]
    assert qr.check_videos(eps[0], qr.video_row_totals(eps))["head"]["matches_rows"] is False


def test_one_file_per_episode_and_default_behaviour_unchanged(monkeypatch):
    monkeypatch.setattr(video_frames, "count_packets", lambda p: 40 if str(p).endswith("a.mp4") else 61)
    eps = [ep(0, 40, "/v/a.mp4"), ep(1, 60, "/v/b.mp4")]
    tot = qr.video_row_totals(eps)
    assert qr.check_videos(eps[0], tot)["head"]["matches_rows"] is True
    assert qr.check_videos(eps[1], tot)["head"]["matches_rows"] is False           # 61 packets vs 60 rows
    assert qr.check_videos(eps[0])["head"]["matches_rows"] is True                  # no totals: the episode's own rows
