"""traj_smooth.py: exact knots, limits, zero end velocity (terminal tool's smoothed send path)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("traj_smooth_t", str(Path(__file__).resolve().parent / "traj_smooth.py"))
TS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TS)


def test_reversal_and_random_chunks():
    rng = np.random.default_rng(1)
    tri = np.r_[np.linspace(0, 1, 5)[1:], np.linspace(1, 0, 5)[1:]] * np.radians(7)
    cases = [(np.zeros(6), np.outer(tri, np.eye(6)[0]), 0.0875 * np.arange(1, 9))]
    for _ in range(50):
        q0 = rng.uniform(-1, 1, 6)
        pts = q0 + np.cumsum(rng.normal(0, 0.03, (8, 6)), axis=0)
        cases.append((q0, pts, 0.3 * np.arange(1, 9)))
    for q0, pts, times in cases:
        tt, pos, vel, info = TS.smooth_segment(q0, pts, times, 0.2, 0.4)
        assert np.array_equal(pos[1:], pts) and np.array_equal(pos[0], q0)
        g = np.linspace(0, tt[-1], int(tt[-1] * 1000))
        assert np.abs(TS.hermite_eval(tt, pos, vel, g, 1)).max() <= 0.2 * 1.001
        assert np.abs(TS.knot_accelerations(tt, pos, vel)).max() <= 0.4 * 1.01
        assert not vel[-1].any() and info["stretch"] >= 1.0
