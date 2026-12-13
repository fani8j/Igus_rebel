#!/usr/bin/env python3
"""Round-6 tool: tool C with the SMC LEHF20K2-48 + printed LEHF20 finger v2 (rev 3) + the Yahboom wrist camera on the gripper top (cad/yahboom_gripper_mount_lehf20)
-> link6-frame meshes for the MuJoCo arm.   Option name `tool_c_lehf20_r6` (the older `tool_c_lehf20` = round-2 CAD with the OLD fingers stays untouched).

    python3 extract_tool_c_lehf20.py [--cad /home/farhan/igus_rebel_ros2/cad] [--tilt 20] [--out arm_assets]      (system python3: numpy, scipy, trimesh, fast_simplification)

Inputs (all read-only, frame F = STEP frame of knife tool C, mm; verified to be the SAME F as the LEHF10 extraction: holder_knife / knife / cover_plate / gemini_bracket /
holder_flange bboxes mapped with the round-2 map agree with tool_c_lehf10.json to the mm):
  yahboom_gripper_mount_lehf20/ref/asm20/{lehf20_body,lehf20_jaw1,lehf20_jaw2,finger20_0,finger20_1}_open0.stl   LEHF20K2-48 + finger v2 at total opening 0 (CAD closed: the
        pads overlap by 4.83 mm; the jaws slide 0..24 mm per side, jaw1 toward -x_F = +y6)
  yahboom_gripper_mount_lehf20/stl/holder_flange_saddle47_trimmed.stl, stl/yahboom_gripper_mount_lehf20.stl (camera mount)
  yahboom_gripper_mount_lehf20/ref/{holder_knife,cover_plate,knife,gemini_*}.stl
  yahboom_gripper_mount_lehf20/data/{cradle_C,camera_C}.stl   cradle + Yahboom board in the camera frame C (origin = hinge P = (115, -30, -2.8) in F, +z_c = lens axis);
        placed in F at tilt t by to_F(V, t) = V @ R_tilt(t).T + P  (common.py of that folder: the lens axis is pitched DOWN by t about F x, lens tip at t = 20 is (115, -50.67, -10.32))
F -> link6 (extract_tool_c.py): x6 = y_F - 1.5, y6 = 115.3 - x_F, z6 = z_F + 131.5 (mm).
Cross-check of the finger placement: out/LEHF20K2-48_finger_v2.stl through finger_to_smc / smc_to_holder(T_H_FITTED = (114.5, -15.5, -32.15)) of lehf20_finger_v2/common.py vs asm20/finger20_*:
reported as `v2_check`.
The paddle is NOT mounted (operator dropped it) and not part of the model. Cables are not in the CAD bundle (not modelled).
Output: meshes/t20_<part>_vis.stl, meshes/t20_<part>_c<k>.stl, tool_c_lehf20_r6.json (schema of tool_c_lehf10.json: parts, bodies, tip_mm, v2_check) + `camera` (tilt, frame C -> link6).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_tool_c import MAP_M, MAP_T, pieces, to_link6          # noqa: E402  (the verified round-2 mapping)

P_HINGE = np.array([115.0, -30.0, -2.8])          # mm, hinge point = origin of the camera frame C, in F (cad/yahboom_gripper_mount_lehf20/common.py)
T_H_FITTED = np.array([114.5, -15.5, -32.15])
M_H = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])

# part -> (body, collision pieces, mass kg ESTIMATE, source relative to cad/yahboom_gripper_mount_lehf20, kind)
PARTS = {
    "holder_flange": ("static", 12, 0.080, "stl/holder_flange_saddle47_trimmed.stl", "F"),
    "holder_knife": ("static", 12, 0.080, "ref/holder_knife.stl", "F"),
    "cover_plate": ("static", 1, 0.012, "ref/cover_plate.stl", "F"),
    "gemini_bracket": ("static", 5, 0.020, "ref/gemini_bracket.stl", "F"),
    "gemini_cradle": ("static", 3, 0.010, "ref/gemini_cradle.stl", "F"),
    "gemini_305": ("static", 1, 0.080, "ref/gemini_305.stl", "F"),
    "knife": ("static", 1, 0.120, "ref/knife.stl", "F"),
    "yahboom_mount": ("static", 4, 0.012, "stl/yahboom_gripper_mount_lehf20.stl", "F"),          # printed mount, 19.8 g solid PETG (~0.012 kg at the print's fill)
    "yahboom_cradle": ("static", 2, 0.006, "data/cradle_C.stl", "C"),
    "yahboom_camera": ("static", 2, 0.020, "data/camera_C.stl", "C"),
    "lehf20_body": ("static", 1, 0.400, "ref/asm20/lehf20_body_open0.stl", "F"),
    "jaw1": ("jaw1", 1, 0.033, "ref/asm20/lehf20_jaw1_open0.stl", "F"),
    "finger_0": ("jaw1", 8, 0.0274, "ref/asm20/finger20_0_open0.stl", "F"),           # printed finger v2 rev 3, 27.4 g PLA (README)
    "jaw2": ("jaw2", 1, 0.033, "ref/asm20/lehf20_jaw2_open0.stl", "F"),
    "finger_1": ("jaw2", 8, 0.0274, "ref/asm20/finger20_1_open0.stl", "F"),
}


# fingers + jaws: collision = CoACD decomposition (the voxel k-means hulls of extract_tool_c.pieces() gave sum(hulls)/part volume 1.6 (fingers) / 2.15 (jaws): too fat, they
# filled the round cradle hole between the closed fingers). part -> (CoACD threshold, max hulls)
COACD = {"finger_0": (0.05, 16), "finger_1": (0.05, 16), "jaw1": (0.03, 12), "jaw2": (0.03, 12)}


def coacd_pieces(m):
    """convex pieces of the watertight mesh m (metres) by CoACD (seed 0, mm units), vertices clamped to the part's bounding box (conservative like pieces())."""
    import coacd
    parts = coacd.run_coacd(coacd.Mesh(m.vertices * 1e3, m.faces), threshold=COACD_TH[0], max_convex_hull=COACD_TH[1], seed=0, merge=True, preprocess_mode="off", mcts_iterations=100)
    lo, hi = m.bounds
    return [trimesh.convex.convex_hull(np.clip(np.asarray(v) * 1e-3, lo, hi)) for v, _f in parts]


COACD_TH = (0.05, 16)


def r_tilt(t_deg):
    """C -> F rotation (columns x_c, y_c, z_c) at tilt t (deg): optical axis z_c = (0, -cos t, -sin t) (pitched down), hinge axis F x."""
    t = math.radians(t_deg)
    return np.array([[1, 0, 0], [0, -math.sin(t), -math.cos(t)], [0, math.cos(t), -math.sin(t)]])


def c_to_F(V, t_deg):
    return np.asarray(V, float) @ r_tilt(t_deg).T + P_HINGE


def load_F(cad_dir, rel, kind, tilt):
    m = trimesh.load(os.path.join(cad_dir, rel), process=True)
    V = m.vertices if kind == "F" else c_to_F(m.vertices, tilt)
    return np.asarray(V, float), np.asarray(m.faces, int)


def coacd_only(a, mdir):
    global COACD_TH
    jp = os.path.join(a.out, "tool_c_lehf20_r6.json")
    out = json.load(open(jp))
    for name, th in COACD.items():
        body, k, mass, rel, kind = PARTS[name]
        V, T = load_F(mdir, rel, kind, a.tilt)
        m = trimesh.Trimesh(to_link6(V) * 1e-3, T, process=True)
        assert m.is_watertight
        COACD_TH = th
        hulls = coacd_pieces(m)
        for fn in out["parts"][name]["col"]:
            p = os.path.join(a.out, fn)
            if os.path.exists(p):
                os.remove(p)
        files = []
        for i, h in enumerate(hulls):
            fn = f"meshes/t20_{name}_c{i}.stl"
            h.export(os.path.join(a.out, fn))
            files.append(fn)
        hv = float(sum(h.volume for h in hulls))
        out["parts"][name]["col"] = files
        out["parts"][name]["pieces_volume_over_part_volume"] = hv / abs(float(m.volume))
        out["parts"][name]["collision"] = f"CoACD threshold {th[0]} max_hulls {th[1]} seed 0 (extract_tool_c_lehf20.py --coacd-only)"
        print(f"{name:10s} pieces={len(files):2d} sum(hulls)/vol={hv / abs(float(m.volume)):.3f}")
    json.dump(out, open(jp, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cad", default="/home/farhan/igus_rebel_ros2/cad")
    ap.add_argument("--tilt", type=float, default=20.0, help="camera cradle tilt (deg, 5..35); the REAL tilt is unknown: fitted from the wrist images (README round 6)")
    ap.add_argument("--coacd-only", action="store_true", help="only redo the collision pieces of finger_0/1 + jaw1/2 with CoACD (venv with coacd: .../venvs/cad), update the json entries, leave every other part and the bodies untouched")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    mdir = os.path.join(a.cad, "yahboom_gripper_mount_lehf20")
    mesh_dir = os.path.join(a.out, "meshes")
    os.makedirs(mesh_dir, exist_ok=True)
    if a.coacd_only:
        return coacd_only(a, mdir)
    srcF = {}
    out = {"unit": "m", "frame": "link6", "map": {"M": MAP_M.tolist(), "T_mm": MAP_T.tolist(), "doc": "x_6 = y_F - 1.5, y_6 = 115.3 - x_F, z_6 = z_F + 131.5 (mm), same as tool_c.json"},
           "jaw_stroke_per_side_mm": 24.0, "optional": [], "parts": {},
           "camera": {"tilt_deg": a.tilt, "hinge_P_F_mm": P_HINGE.tolist(), "C_to_F": "x_F = R_tilt(t) x_c + P, R_tilt columns x_c=(1,0,0), y_c=(0,-sin t,cos t), z_c=(0,-cos t,-sin t)",
                      "note": "frame C: +z_c = lens axis; the cradle / board meshes in the model are baked at this tilt (the render camera in cam_utils uses its own tilt parameter)"}}
    acc = {}
    for name, (body, k, mass, rel, kind) in PARTS.items():
        srcF[name] = load_F(mdir, rel, kind, a.tilt)
        V, T = srcF[name]
        m = trimesh.Trimesh(to_link6(V) * 1e-3, T, process=True)
        pitch = 1.5e-3 if body != "static" else 2.5e-3
        vis = m
        if len(vis.faces) > 4000:
            import fast_simplification
            v, f = fast_simplification.simplify(np.asarray(vis.vertices, np.float32), np.asarray(vis.faces, np.int32), target_count=4000, agg=5)
            vis = trimesh.Trimesh(v, f, process=False)
        vis.export(os.path.join(mesh_dir, f"t20_{name}_vis.stl"))
        files = []
        hulls = pieces(m, k, pitch)
        for i, h in enumerate(hulls):
            if len(h.faces) > 300:
                h = h.simplify_quadric_decimation(face_count=300).convex_hull
                h = trimesh.convex.convex_hull(np.clip(np.asarray(h.vertices), m.bounds[0], m.bounds[1]))        # decimation can push vertices out of the part
            fn = f"meshes/t20_{name}_c{i}.stl"
            h.export(os.path.join(a.out, fn))
            files.append(fn)
        hv = float(sum(h.volume for h in hulls))
        vol = abs(float(m.volume)) if m.is_watertight else float(m.convex_hull.volume)
        sm = m if m.is_watertight else m.convex_hull
        mp = trimesh.Trimesh(sm.vertices, sm.faces, process=False)
        if mp.volume < 0:
            mp.invert()
        mp.density = mass / abs(mp.volume)
        acc.setdefault(body, []).append((mass, np.asarray(mp.center_mass), np.asarray(mp.moment_inertia)))
        out["parts"][name] = {"body": body, "vis": f"meshes/t20_{name}_vis.stl", "col": files, "mass": mass, "volume_m3": vol, "watertight": bool(m.is_watertight),
                              "pieces_volume_over_part_volume": hv / vol, "bbox_m": np.round(m.bounds, 6).tolist(), "src": "cad/yahboom_gripper_mount_lehf20/" + rel}
        print(f"{name:16s} body={body:6s} pieces={len(files):2d} wt={m.is_watertight} sum(hulls)/vol={hv / vol:.2f} bbox_mm={np.round(m.bounds * 1e3, 1).tolist()}")
    out["bodies"] = {}
    for body, lst in acc.items():
        M = sum(x[0] for x in lst)
        com = sum(x[0] * x[1] for x in lst) / M
        I = np.zeros((3, 3))
        for mm, c, Ic in lst:
            d = c - com
            I += Ic + mm * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        out["bodies"][body] = {"mass": float(M), "com": com.tolist(), "inertia_about_com": I.tolist()}

    # ---- fingertip at total opening 0 / 24 / 48 (link6 frame; jaw1 / finger_0 move +y6, jaw2 / finger_1 move -y6, s = opening per side)
    def finger_l6(j, s_mm):
        V = to_link6(srcF[f"finger_{j}"][0]).copy()
        V[:, 1] += (1 if j == 0 else -1) * s_mm
        return V
    tips = {}
    for o in (0, 24, 48):
        V = np.vstack([finger_l6(0, o / 2), finger_l6(1, o / 2)])
        xmin = V[:, 0].min()
        Tf = V[V[:, 0] < xmin + 1.0]
        y0, y1 = finger_l6(0, o / 2)[:, 1], finger_l6(1, o / 2)[:, 1]
        tips[str(o)] = {"x_tip_mm": float(xmin), "tip_center_mm": [float(xmin), float(0.5 * (V[:, 1].min() + V[:, 1].max())), float(0.5 * (Tf[:, 2].min() + Tf[:, 2].max()))],
                        "gap_mm": float(y0.min() - y1.max())}
    out["tip_mm"] = tips
    # ---- cross-check 1: finger v2 STL (lehf20_finger_v2/out) -> SMC frame (opening 0) -> F with T_H_FITTED  vs  asm20/finger20_*_open0
    chk = {}
    fin = trimesh.load(os.path.join(a.cad, "lehf20_finger_v2", "out", "LEHF20K2-48_finger_v2.stl"), process=True)
    for j in (0, 1):
        o = 0.0
        W = np.stack([fin.vertices[:, 1] - 16.185 - o, fin.vertices[:, 0] - 17.5, 32.0 - fin.vertices[:, 2]], 1)
        if j == 1:
            W[:, 0], W[:, 1] = -W[:, 0], -35.0 - W[:, 1]
        H = W @ M_H.T + T_H_FITTED
        A = srcF[f"finger_{j}"][0]
        chk[f"finger_{j}_v2stl_vs_asm20_bbox_diff_mm"] = np.round(np.vstack([H.min(0) - A.min(0), H.max(0) - A.max(0)]), 3).tolist()
    out["v2_check"] = chk
    json.dump(out, open(os.path.join(a.out, "tool_c_lehf20_r6.json"), "w"), indent=1)
    print(json.dumps(tips))
    print(json.dumps(chk))


if __name__ == "__main__":
    main()
