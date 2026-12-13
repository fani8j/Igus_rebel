#!/usr/bin/env python3
"""Pre-check a perception snapshot for the RIGHT arm before anything moves (2026-12-11).

Converts SRC (left base frame) into the right arm's frame IN MEMORY (right_snapshot.convert_document, the same
conversion `right_cut.py plan` does; nothing is written) and applies the executor's snapshot rule
`snapshot_top_face::onTopFace` (igus_rebel_moveit_config/snapshot_top_face.hpp, 10 mm face / normal tolerance) to the
seam and side cutting points. That rule spans the face from back_left -> back_right and back_left -> front_left, so it
depends on which carton edge is "back": after the 180 deg relabel the right arm measures from the detected FRONT edge.
A slightly trapezoid detection can pass for the left arm and fail for the right one
("snapshot seam or side cutting point is outside the detected carton top face", r53 2026-12-11: front_middle_left
10.2 mm outside).

Exit 0 = the executor will accept these points (or a top-split marker is present: then the executor decides),
1 = it will reject them (the offending points are printed), 2 = could not check.
  precheck_top_face.py SRC [--calib F]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import right_snapshot as rs  # noqa: E402

FACE_TOL_M = 0.01      # kFaceToleranceM
NORMAL_TOL_M = 0.01    # kNormalToleranceM
POINTS = ("seam_start", "seam_end", "seam_center", "back_middle_left", "front_middle_left",
          "back_middle_right", "front_middle_right")


def check(doc):
    """[(name, x_mm_outside, y_mm_outside, off_plane_mm)] of the points the executor rejects."""
    p = lambda k: np.array([doc[k]["x"], doc[k]["y"], doc[k]["z"]], float)  # noqa: E731
    bl, br, fl = p("back_left"), p("back_right"), p("front_left")
    n = np.array([doc["surface_normal"][k] for k in "xyz"], float)
    back, left = br - bl, fl - bl
    width, depth = np.linalg.norm(back), np.linalg.norm(left)
    bad = []
    for name in POINTS:
        rel = p(name) - bl
        x, y, z = rel @ back / width, rel @ left / depth, rel @ n
        ox = max(-x, x - width) - FACE_TOL_M
        oy = max(-y, y - depth) - FACE_TOL_M
        if ox > 0 or oy > 0 or abs(z) > NORMAL_TOL_M:
            bad.append((name, max(ox, 0) * 1000, max(oy, 0) * 1000, z * 1000))
    return bad, width, depth


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--calib", default=str(rs.DEFAULT_CALIBRATION))
    a = ap.parse_args(argv)
    try:
        src = json.loads(Path(a.source).read_text(encoding="utf-8"))
        doc = rs.convert_document(src, rs.load_calibration(a.calib))
    except Exception as exc:  # noqa: BLE001
        print(f"precheck: could not convert {a.source}: {exc}")
        return 2
    marker = doc.get("top_split_marker")
    if marker and float(marker.get("right_end_extension_m", 0) or 0) > 0:
        print("precheck: top-split marker with an end extension present: left to the executor")
        return 0
    bad, width, depth = check(doc)
    edges = f"right-frame face {width * 1000:.1f} x {depth * 1000:.1f} mm"
    if not bad:
        print(f"precheck OK: seam and side points on the top face ({edges})")
        return 0
    for name, ox, oy, z in bad:
        print(f"precheck: {name} outside the top face by {max(ox, oy):.1f} mm beyond the 10 mm tolerance"
              f" (off plane {z:+.1f} mm)")
    print(f"precheck FAILED ({edges}): the executor would reject this snapshot for the right arm")
    return 1


if __name__ == "__main__":
    sys.exit(main())
