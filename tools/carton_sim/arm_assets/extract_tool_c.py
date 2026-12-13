#!/usr/bin/env python3
"""Operator's CURRENT real tool ("tool C", round-2 bundle `tool_c_assembly/`) -> link6-frame meshes for the MuJoCo arm.

    python extract_tool_c.py --asm <round2/tool_c_assembly> --out arm_assets [--opening 0]

CAD frame F (mm, STEP frame of tool C, z = flange axis, robot on the -z side) -> igus_tool0 (mm), `refs/mirror_holder_v1_common.py`:
    x_t = -y_F + 1.5,  y_t = x_F - 115.3,  z_t = z_F + 78.8
igus_tool0 = link6 translated +52.7 mm along link6 z and rotated pi about z (`refs/knife_c_tool.macro.xacro`, igus_tool_frames):
    p_link6 = (-x_t, -y_t, z_t + 52.7)   =>   x_6 = y_F - 1.5,  y_6 = 115.3 - x_F,  z_6 = z_F + 131.5   (mm)
(a proper rotation Rz(-90 deg) + translation). Everything is written in metres in the link6 frame, so the MuJoCo bodies need no extra pose.

Output (arm_assets/):
  meshes/tc_<part>_vis.stl      visual mesh (decimated to <= 4000 faces)
  meshes/tc_<part>_c<k>.stl     convex collision pieces: the part's vertices are split by k-means into `pieces` clusters, every cluster's convex hull
                                (a single hull of the concave holders / brackets / fingers would be 2-5x the part volume)
  tool_c.json                   parts -> body (static | jaw1 | jaw2), files, CAD bbox, mass estimate; tip point; mapping constants.
The jaws/fingers are written at the OPEN0 STL pose; the model slides jaw1 / finger_0 along link6 +y and jaw2 / finger_1 along link6 -y by q = 0 .. 24 mm
(open24 = open0 + 12 mm each side, open48 = + 24 mm, checked against the STLs here).
"""
import argparse
import json
import os

import numpy as np
import trimesh
from scipy.cluster.vq import kmeans2

MAP_M = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])        # x_6, y_6, z_6 = M @ (x_F, y_F, z_F) + T  (mm)
MAP_T = np.array([-1.5, 115.3, 131.5])

# part -> (body, STL path relative to the assembly dir, collision pieces, mass kg ESTIMATE)
# masses: ESTIMATES (printed PLA parts at ~0.45 g/cm3 effective with infill, SMC LEHF20K2-48 body ~0.4 kg incl. rails, knife handpiece ~0.12 kg,
# Gemini 305 ~0.08 kg, two jaw+finger sets ~0.06 kg each). Only the drive gains and gravity compensation depend on them.
PARTS = {
    "holder_flange": ("static", "static/holder_flange_fix_fable_c2.stl", 12, 0.080),
    "holder_knife": ("static", "static/holder_knife_fix.stl", 12, 0.080),
    "cover_plate": ("static", "static/cover_plate.stl", 1, 0.012),
    "gemini_bracket": ("static", "static/gemini_bracket.stl", 5, 0.020),
    "gemini_cradle": ("static", "static/gemini_cradle.stl", 3, 0.010),
    "gemini_305": ("static", "static/gemini_305.stl", 1, 0.080),
    "yahboom_mount": ("static", "static/yahboom_mount.stl", 4, 0.012),
    "yahboom_cradle": ("static", "static/yahboom_cradle.stl", 2, 0.006),
    "yahboom_camera": ("static", "static/yahboom_camera.stl", 2, 0.020),
    "knife": ("static", "static/knife.stl", 1, 0.120),
    "lehf20_body": ("static", "open0/lehf20_body.stl", 1, 0.400),
    "jaw1": ("jaw1", "open0/lehf20_jaw1.stl", 1, 0.033),
    "finger_0": ("jaw1", "open0/finger_0.stl", 6, 0.027),
    "jaw2": ("jaw2", "open0/lehf20_jaw2.stl", 1, 0.033),
    "finger_1": ("jaw2", "open0/finger_1.stl", 6, 0.027),
}


def to_link6(V_mm):
    return np.asarray(V_mm, float) @ MAP_M.T + MAP_T


def load(path):
    m = trimesh.load(path)                       # process=True merges the STL's duplicate vertices (watertight check works)
    m = trimesh.Trimesh(to_link6(m.vertices) * 1e-3, m.faces, process=True)
    return m


def pieces(m, k, pitch):
    """k convex pieces of m: voxelise the solid at `pitch`, k-means the voxel centres, hull of each cluster's voxel CORNERS (conservative by <= pitch/2,
    then clamped to the part's bounding box so axis-aligned faces such as the fingertip face stay exact). k = 1: the plain convex hull of the part."""
    if k <= 1:
        return [m.convex_hull]
    vox = m.voxelized(pitch).fill()
    P = np.asarray(vox.points)
    c, lab = kmeans2(P, k, minit="++", seed=0)
    lo, hi = m.bounds
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * (pitch / 2)
    out = []
    for i in range(k):
        Pi = P[lab == i]
        if len(Pi) < 2:
            continue
        pts = np.clip((Pi[:, None, :] + corners[None]).reshape(-1, 3), lo, hi)
        try:
            out.append(trimesh.convex.convex_hull(pts))
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asm", required=True)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    mesh_dir = os.path.join(a.out, "meshes")
    os.makedirs(mesh_dir, exist_ok=True)
    out = {"unit": "m", "frame": "link6", "map": {"M": MAP_M.tolist(), "T_mm": MAP_T.tolist(),
           "doc": "x_6 = y_F - 1.5, y_6 = 115.3 - x_F, z_6 = z_F + 131.5 (mm)"}, "parts": {}, "assembly_dir_md5_note": "round2_bundle.tgz 7b49ad69625aeee558b7c48ed75b8de6"}
    acc = {}      # body -> list of (mass, com, inertia about com) per part
    for name, (body, rel, k, mass) in PARTS.items():
        pitch = 1.5e-3 if body != "static" else 2.5e-3
        m = load(os.path.join(a.asm, rel))
        vis = m
        if len(vis.faces) > 4000:
            import fast_simplification
            v, f = fast_simplification.simplify(np.asarray(vis.vertices, np.float32), np.asarray(vis.faces, np.int32), target_count=4000, agg=5)
            vis = trimesh.Trimesh(v, f, process=False)
        vis.export(os.path.join(mesh_dir, f"tc_{name}_vis.stl"))
        hulls = pieces(m, k, pitch)
        files = []
        for i, h in enumerate(hulls):
            if len(h.faces) > 300:
                h = h.simplify_quadric_decimation(face_count=300).convex_hull
            fn = f"meshes/tc_{name}_c{i}.stl"
            h.export(os.path.join(a.out, fn))
            files.append(fn)
        vol = abs(float(m.volume)) if m.is_watertight else float(m.convex_hull.volume)
        hv = float(sum(h.volume for h in hulls))
        sm = m if m.is_watertight else m.convex_hull
        mp = trimesh.Trimesh(sm.vertices, sm.faces, process=False)
        if mp.volume < 0:
            mp.invert()
        mp.density = mass / abs(mp.volume)
        acc.setdefault(body, []).append((mass, np.asarray(mp.center_mass), np.asarray(mp.moment_inertia)))
        out["parts"][name] = {"body": body, "vis": f"meshes/tc_{name}_vis.stl", "col": files, "mass": mass, "volume_m3": vol,
                              "watertight": bool(m.is_watertight), "pieces_volume_over_part_volume": hv / vol, "bbox_m": np.round(m.bounds, 6).tolist(), "src": rel}
        print(f"{name:16s} body={body:6s} pieces={len(files):2d} wt={m.is_watertight} sum(hulls)/vol={hv / vol:.2f} bbox_mm={np.round(m.bounds * 1e3, 1).tolist()}")
    out["bodies"] = {}
    for body, lst in acc.items():
        M = sum(a[0] for a in lst)
        com = sum(a[0] * a[1] for a in lst) / M
        I = np.zeros((3, 3))
        for mm, c, Ic in lst:                      # parallel axis theorem about the body's COM
            d = c - com
            I += Ic + mm * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        out["bodies"][body] = {"mass": float(M), "com": com.tolist(), "inertia_about_com": I.tolist()}
    # opening check: openN = open0 shifted by N/2 mm along x_F (jaw2, finger_1: +, jaw1, finger_0: -)
    chk = {}
    for o in (24, 48):
        for rel0, rel, sgn in (("open0/lehf20_jaw1.stl", f"open{o}/lehf20_jaw1.stl", -1), ("open0/lehf20_jaw2.stl", f"open{o}/lehf20_jaw2.stl", 1),
                               ("open0/finger_0.stl", f"open{o}/finger_0.stl", -1), ("open0/finger_1.stl", f"open{o}/finger_1.stl", 1)):
            A, B = (trimesh.load(os.path.join(a.asm, r), process=False).vertices for r in (rel0, rel))
            d = B - A
            chk[f"{rel}"] = float(abs(d[:, 0].mean() - sgn * o / 2) + np.ptp(d, axis=0).max())
    out["opening_check_max_err_mm"] = max(chk.values())
    # fingertip: the two fingers' tip faces (the last 1 mm toward the CAD -y_F end) at open0 and at the nominal opening
    tips = {}
    for o in (0, 24, 48):
        V = np.vstack([to_link6(trimesh.load(os.path.join(a.asm, f"open{o}/finger_{j}.stl"), process=False).vertices) for j in (0, 1)])
        xmin = V[:, 0].min()
        T = V[V[:, 0] < xmin + 1.0]
        tips[str(o)] = {"x_tip_mm": float(xmin), "tip_center_mm": [float(xmin), float(0.5 * (V[:, 1].min() + V[:, 1].max())), float(0.5 * (T[:, 2].min() + T[:, 2].max()))],
                        "gap_mm": float(trimesh.load(os.path.join(a.asm, f"open{o}/finger_0.stl"), process=False).vertices[:, 0].min() * 0 +
                                        (to_link6(trimesh.load(os.path.join(a.asm, f"open{o}/finger_0.stl"), process=False).vertices)[:, 1].min() -
                                         to_link6(trimesh.load(os.path.join(a.asm, f"open{o}/finger_1.stl"), process=False).vertices)[:, 1].max()))}
    out["tip_mm"] = tips
    json.dump(out, open(os.path.join(a.out, "tool_c.json"), "w"), indent=1)
    print("opening check max err (mm):", out["opening_check_max_err_mm"])
    print(json.dumps(tips))


if __name__ == "__main__":
    main()
