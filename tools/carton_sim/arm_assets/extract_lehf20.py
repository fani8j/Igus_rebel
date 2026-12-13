#!/usr/bin/env python3
"""Convex hulls (metres, in the CAD assembly frame of cad/yahboom_gripper_mount_lehf20/ref/asm20) of the operator's SMC LEHF20K2-48 body, its
two jaws and the two printed fingers (v2) at the three STL openings (0 / 24 / 48 mm total), plus the fingertip centre of each opening.
    python extract_lehf20.py --asm <.../cad/yahboom_gripper_mount_lehf20/ref/asm20> --out .
Needs trimesh (+ scipy). Hulls (decimated to ~300 faces): the STLs have 7k-44k triangles, the sim only needs their convex shape."""
import argparse
import json
import os

import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asm", required=True)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    out = {"unit": "m", "frame": "CAD assembly frame of asm20 (fingers point to -y, jaws open along x)", "openings_mm": [0, 24, 48], "parts": {}, "tip": {}}
    os.makedirs(os.path.join(a.out, "meshes"), exist_ok=True)

    def hull(name, src):
        m = trimesh.load(os.path.join(a.asm, src)).convex_hull
        if len(m.faces) > 300:                           # a hull of a tessellated cylinder can have thousands of faces
            m = m.simplify_quadric_decimation(face_count=300).convex_hull
        m.apply_scale(1e-3)
        fn = f"meshes/{name}.stl"
        m.export(os.path.join(a.out, fn))
        return fn, m

    out["parts"]["body"] = hull("lehf20_body", "lehf20_body_open0.stl")[0]
    for o in (0, 24, 48):
        tips = []
        for part in ("jaw1", "jaw2", "finger0", "finger1"):
            src = f"lehf20_{part}_open{o}.stl" if part.startswith("jaw") else f"finger20_{part[-1]}_open{o}.stl"
            fn, m = hull(f"lehf20_{part}_open{o}", src)
            out["parts"][f"{part}_open{o}"] = fn
            if part.startswith("finger"):
                tips.append(np.asarray(m.vertices))
        V = np.vstack(tips)
        tip = V[V[:, 1] < V[:, 1].min() + 2e-3]          # last 2 mm of the fingers (they point to -y)
        out["tip"][str(o)] = [float(0.5 * (V[:, 0].min() + V[:, 0].max())), float(V[:, 1].min()), float(0.5 * (V[:, 2].min() + V[:, 2].max()))]
    json.dump(out, open(os.path.join(a.out, "lehf20.json"), "w"), indent=1)
    print(json.dumps(out["tip"]))


if __name__ == "__main__":
    main()
