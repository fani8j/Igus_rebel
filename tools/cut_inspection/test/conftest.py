import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(TOOL, "..", ".."))
for p in (TOOL, os.path.join(TOOL, "annotate")):
    if p not in sys.path:
        sys.path.insert(0, p)

SNAPSHOTS = [os.path.join(REPO, "scan_results/bt_hcut_20261111/run/seam_3d_base_link.json"),
             os.path.join(REPO, "src/side_cut_vision/test/data/snapshot_left_approach_20261111.json")]
LEFT_CALIB = os.path.join(REPO, "scan_results/left_approach_20261111/real_handeye/run_trim/result.yaml")
