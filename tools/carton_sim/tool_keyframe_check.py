#!/usr/bin/env python3
"""Where do the candidate tool points sit, in the box (Body) frame, at the 8 taught keyframes of the dataset demo? (numpy only, no MuJoCo)
Uses test/data/fk_reference.json (the planner's own link6_in_box). dz = height above the planner's lid top (Body z = H/2 + lid 5 mm = 0.1533);
LidFront occupies Body X in [-W/2, ~0] (hinge at -W/2, free edge at the 6 mm seam). 'inside' = below the lid plane within the box footprint.
    python tool_keyframe_check.py [--lift-shift DZ_M]     (round 3: --lift-shift 0.0903 = the arm base 9.03 cm higher, i.e. lift -0.11 instead of -0.2003)"""
import sys
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
ref = json.load(open(os.path.join(HERE, "test", "data", "fk_reference.json")))
tj = json.load(open(os.path.join(HERE, "arm_assets", "tool_c.json")))
tj10 = json.load(open(os.path.join(HERE, "arm_assets", "tool_c_lehf10.json")))
SHIFT = float(sys.argv[sys.argv.index("--lift-shift") + 1]) if "--lift-shift" in sys.argv else 0.0
# knife blade point: extreme of the knife mesh along the knife axis (+0.5, 0, +0.866) in link6 (tool0 (-0.5, 0, 0.866) rotated by pi about z)
import trimesh
kv = trimesh.load(os.path.join(HERE, "arm_assets", tj["parts"]["knife"]["vis"])).vertices
axis = np.array([0.5, 0.0, 0.8660254])
CAND = {
    "LEHF10 v2 tip": np.array(tj10["tip_mm"]["16"]["tip_center_mm"]) * 1e-3,
    "LEHF20 tip": np.array(tj["tip_mm"]["24"]["tip_center_mm"]) * 1e-3,
    "planner FINGER (make_real_demos)": np.array([-0.0968, -0.0259, 0.081]),
    "USD XEG-32 TCP": np.array([-0.1012, 0.0, 0.081]),
    "knife blade point (CAD)": kv[np.argmax(kv @ axis)],
    "link6 +Z 0.185 (previous scan)": np.array([0.0, 0.0, 0.185]),
}
H, W, L, LID = 0.2966, 0.278, 0.39, 0.005
top = H / 2 + LID
print(f"demo box pose {ref['box_pose']}, lid top Body z {top:.4f}; columns: Body X (LidFront hinge -{W / 2:.3f}, seam ~0), Y (long side +-{L / 2:.3f}), dz over lid top")
for kf in ref["keyframes"]:
    p = np.array(kf["link6_in_box"]["pos"])
    R = Rot.from_quat(kf["link6_in_box"]["quat_xyzw"]).as_matrix()
    row = f"{kf['name']:9s}"
    for n, c in CAND.items():
        P = p + R @ c
        P[2] += SHIFT                       # base raised by SHIFT: the whole tool (and its box-frame z) moves up by SHIFT
        inside = abs(P[0]) < W / 2 and abs(P[1]) < L / 2 and P[2] < top
        row += f" | {n[:14]:14s} X{P[0]:+.3f} Y{P[1]:+.3f} dz{P[2] - top:+.3f}{'*' if inside else ' '}"
    print(row)
print("* = inside the closed box volume (below the lid plane, inside the footprint)")
