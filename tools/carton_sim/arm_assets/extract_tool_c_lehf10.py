#!/usr/bin/env python3
"""Tool C with the SMC LEHF10K2-32 + printed LEHF10 finger v2 (round-3 bundle `lehf10/`) -> link6-frame meshes for the MuJoCo arm.

    python extract_tool_c_lehf10.py --bundle <round3/round3/lehf10> --out arm_assets

Input: ref/tool_variantC_LEHF10_assembly.npz (keys <part>__V / <part>__T, mm, CAD frame F of tool C; built by g32_build.py, G32_MODE 'holder', G32_X0 114.5,
G32_Z0 -36.2), out/LEHF10K2-32_finger_v2.stl (finger frame), out/LEHF10K2-32_flap_paddle.stl (SMC frame, optional part, default OFF in the model).
F -> link6 is the SAME mapping as round 2 (extract_tool_c.py): x6 = y_F - 1.5, y6 = 115.3 - x_F, z6 = z_F + 131.5 (mm).
SMC frame -> F (g32_build.py / orig.py gripper32_parts): T = Pos(114.5, -6.5, -36.2) * Rot(90, 0, 0), i.e. x_F = x_s + 114.5, y_F = -z_s - 6.5, z_F = y_s - 36.2.
Finger v2 frame -> SMC (DESIGN_BRIEF.md), jaw smc_1 (jaw1): x_s = y_f - 16.185 - s, y_s = x_f - 13.5, z_s = 25.51 - z_f  (s = opening per side, 0 = CAD closed);
the second finger is the same part rotated 180 deg about the vertical axis through (x_s 0, y_s -13.5): (x_s, y_s) -> (-x_s, -27 - y_s), on jaw smc_2 (jaw2).
The npz V5 fingers (finger_0 / finger_1, "old" LEHF10 fingers) are NOT used in the model: they are only the cross-check for the v2 placement.
Parts that are cables (cables, *_usb, knife_cord) are visual only (no collision); the two plugs get one hull each.
Output: meshes/t10_<part>_vis.stl, meshes/t10_<part>_c<k>.stl, tool_c_lehf10.json (same schema as tool_c.json + `optional`, `v2_check`, `tip_mm`).
"""
import argparse
import json
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_tool_c import MAP_M, MAP_T, pieces, to_link6          # noqa: E402  (the verified round-2 mapping)

G32_X0, G32_Y0, G32_Z0 = 114.5, -6.5, -36.2
# part -> (body, collision pieces (0 = visual only), mass kg ESTIMATE, npz key | None)
PARTS = {
    "holder_flange": ("static", 12, 0.080, "holder_flange"),
    "holder_knife": ("static", 12, 0.080, "holder_knife"),
    "cover_plate": ("static", 1, 0.012, "cover_plate"),
    "gemini_bracket": ("static", 5, 0.020, "gemini_bracket"),
    "gemini_cradle": ("static", 3, 0.010, "gemini_cradle"),
    "gemini_305": ("static", 1, 0.080, "gemini_305"),
    "yahboom_bracket": ("static", 4, 0.012, "yahboom_bracket"),
    "yahboom_cradle": ("static", 2, 0.006, "yahboom_cradle"),
    "yahboom": ("static", 2, 0.020, "yahboom"),
    "knife": ("static", 1, 0.120, "knife"),
    "gemini_plug": ("static", 1, 0.003, "gemini_plug"),
    "yahboom_plug": ("static", 1, 0.003, "yahboom_plug"),
    "lehf10_body": ("static", 1, 0.200, "smc_gripper_0"),
    "jaw1": ("jaw1", 1, 0.025, "smc_gripper_1"),
    "jaw2": ("jaw2", 1, 0.025, "smc_gripper_2"),
    "finger_0": ("jaw1", 8, 0.020, None),         # printed finger v2 (20.2 g PLA solid per the README), on jaw1
    "finger_1": ("jaw2", 8, 0.020, None),         # same part rotated 180 deg, on jaw2
    "cables": ("static", 0, 0.0, "cables"),
    "gemini_usb": ("static", 0, 0.0, "gemini_usb"),
    "yahboom_usb": ("static", 0, 0.0, "yahboom_usb"),
    "knife_cord": ("static", 0, 0.0, "knife_cord"),
    "paddle": ("static", 3, 0.042, None),         # OPTIONAL (default off in the model): fixed flap paddle on the free body face
}
OPTIONAL = ("paddle",)


def smc_to_F(P):
    P = np.asarray(P, float)
    return np.c_[P[:, 0] + G32_X0, -P[:, 2] + G32_Y0, P[:, 1] + G32_Z0]


def finger_v2_to_smc(V, jaw):
    """finger v2 frame -> SMC frame at opening s = 0 (jaw 1 = brief mapping, jaw 2 = rotated 180 deg about the vertical axis through (0, -13.5))."""
    V = np.asarray(V, float)
    P = np.c_[V[:, 1] - 16.185, V[:, 0] - 13.5, 25.51 - V[:, 2]]
    if jaw == 2:
        P = np.c_[-P[:, 0], -27.0 - P[:, 1], P[:, 2]]
    return P


def mesh_of(V_F, T):
    m = trimesh.Trimesh(to_link6(V_F) * 1e-3, np.asarray(T, int), process=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    mesh_dir = os.path.join(a.out, "meshes")
    os.makedirs(mesh_dir, exist_ok=True)
    npz = np.load(os.path.join(a.bundle, "ref", "tool_variantC_LEHF10_assembly.npz"), allow_pickle=True)
    v2 = trimesh.load(os.path.join(a.bundle, "out", "LEHF10K2-32_finger_v2.stl"), process=True)
    pad = trimesh.load(os.path.join(a.bundle, "out", "LEHF10K2-32_flap_paddle.stl"), process=True)
    srcF = {}                                   # part -> (V_F mm, T)
    for name, (body, k, mass, key) in PARTS.items():
        if key is not None:
            srcF[name] = (np.asarray(npz[key + "__V"], float), np.asarray(npz[key + "__T"], int))
    srcF["finger_0"] = (smc_to_F(finger_v2_to_smc(v2.vertices, 1)), np.asarray(v2.faces))
    srcF["finger_1"] = (smc_to_F(finger_v2_to_smc(v2.vertices, 2)), np.asarray(v2.faces))
    srcF["paddle"] = (smc_to_F(pad.vertices), np.asarray(pad.faces))

    out = {"unit": "m", "frame": "link6", "map": {"M": MAP_M.tolist(), "T_mm": MAP_T.tolist(), "doc": "x_6 = y_F - 1.5, y_6 = 115.3 - x_F, z_6 = z_F + 131.5 (mm), same as tool_c.json"},
           "smc_to_F_mm": {"x_F": "x_s + 114.5", "y_F": "-z_s - 6.5", "z_F": "y_s - 36.2"}, "jaw_stroke_per_side_mm": 16.0,
           "optional": list(OPTIONAL), "parts": {}}
    acc = {}
    for name, (body, k, mass, key) in PARTS.items():
        V, T = srcF[name]
        m = mesh_of(V, T)
        pitch = 1.5e-3 if body != "static" else 2.5e-3
        vis = m
        if len(vis.faces) > 4000:
            import fast_simplification
            v, f = fast_simplification.simplify(np.asarray(vis.vertices, np.float32), np.asarray(vis.faces, np.int32), target_count=4000, agg=5)
            vis = trimesh.Trimesh(v, f, process=False)
        vis.export(os.path.join(mesh_dir, f"t10_{name}_vis.stl"))
        files, hv = [], 0.0
        if k > 0:
            hulls = pieces(m, k, pitch)
            for i, h in enumerate(hulls):
                if len(h.faces) > 300:
                    h = h.simplify_quadric_decimation(face_count=300).convex_hull
                    # decimation can push vertices out of the part (up to ~3 mm on the SMC body): clamp to the part bbox again (as pieces() does before the decimation)
                    h = trimesh.convex.convex_hull(np.clip(np.asarray(h.vertices), m.bounds[0], m.bounds[1]))
                fn = f"meshes/t10_{name}_c{i}.stl"
                h.export(os.path.join(a.out, fn))
                files.append(fn)
            hv = float(sum(h.volume for h in hulls))
        vol = abs(float(m.volume)) if m.is_watertight else float(m.convex_hull.volume)
        if mass > 0 and name not in OPTIONAL:
            sm = m if m.is_watertight else m.convex_hull
            mp = trimesh.Trimesh(sm.vertices, sm.faces, process=False)
            if mp.volume < 0:
                mp.invert()
            mp.density = mass / abs(mp.volume)
            acc.setdefault(body, []).append((mass, np.asarray(mp.center_mass), np.asarray(mp.moment_inertia)))
        out["parts"][name] = {"body": body, "vis": f"meshes/t10_{name}_vis.stl", "col": files, "mass": mass, "volume_m3": vol, "watertight": bool(m.is_watertight),
                              "pieces_volume_over_part_volume": (hv / vol if vol > 0 else 0.0), "bbox_m": np.round(m.bounds, 6).tolist(),
                              "src": "npz:" + key if key else {"finger_0": "finger_v2 jaw1", "finger_1": "finger_v2 jaw2 (rot 180 about (0,-13.5))", "paddle": "paddle stl (SMC frame)"}[name]}
        print(f"{name:16s} body={body:6s} pieces={len(files):2d} wt={m.is_watertight} sum(hulls)/vol={out['parts'][name]['pieces_volume_over_part_volume']:.2f} bbox_mm={np.round(m.bounds * 1e3, 1).tolist()}")
    out["bodies"] = {}
    for body, lst in acc.items():
        M = sum(x[0] for x in lst)
        com = sum(x[0] * x[1] for x in lst) / M
        I = np.zeros((3, 3))
        for mm, c, Ic in lst:
            d = c - com
            I += Ic + mm * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        out["bodies"][body] = {"mass": float(M), "com": com.tolist(), "inertia_about_com": I.tolist()}

    # ---- fingertip: tip face of the two v2 fingers at opening 0 / 16 / 32 (total), link6 frame, same definition as tool_c.json
    def finger_l6(j, s_mm):                       # v2 finger j (0 / 1) at per-side opening s: jaw1 moves +y6, jaw2 moves -y6
        V = to_link6(srcF[f"finger_{j}"][0]).copy()
        V[:, 1] += (1 if j == 0 else -1) * s_mm
        return V
    tips = {}
    for o in (0, 16, 32):
        V = np.vstack([finger_l6(0, o / 2), finger_l6(1, o / 2)])
        xmin = V[:, 0].min()
        Tf = V[V[:, 0] < xmin + 1.0]
        y0, y1 = finger_l6(0, o / 2)[:, 1], finger_l6(1, o / 2)[:, 1]
        tips[str(o)] = {"x_tip_mm": float(xmin), "tip_center_mm": [float(xmin), float(0.5 * (V[:, 1].min() + V[:, 1].max())), float(0.5 * (Tf[:, 2].min() + Tf[:, 2].max()))],
                        "gap_mm": float(y0.min() - y1.max())}
    out["tip_mm"] = tips
    # ---- cross-check against the npz V5 fingers (the 'old' fingers of the same assembly): tip face and centre in link6, jaw opening of the npz
    chk = {}
    V5 = {j: to_link6(npz[f"finger_{j}__V"]) for j in (0, 1)}
    Vall = np.vstack([V5[0], V5[1]])
    x5 = Vall[:, 0].min()
    T5 = Vall[Vall[:, 0] < x5 + 1.0]
    chk["v5_tip_face_x6_mm"] = float(x5)
    chk["v5_tip_center_mm"] = [float(x5), float(0.5 * (Vall[:, 1].min() + Vall[:, 1].max())), float(0.5 * (T5[:, 2].min() + T5[:, 2].max()))]
    chk["v5_gap_mm_at_npz_pose"] = float(V5[0][:, 1].min() - V5[1][:, 1].max())
    chk["v2_tip_face_x6_mm_open0"] = tips["0"]["x_tip_mm"]
    chk["tip_face_diff_v2_minus_v5_mm"] = tips["0"]["x_tip_mm"] - x5
    chk["tip_center_diff_mm"] = (np.array(tips["0"]["tip_center_mm"]) - np.array(chk["v5_tip_center_mm"])).tolist()
    # jaw opening of the npz: the jaw solids (smc_gripper_1/2) vs the CAD-closed smc_1/2.npz (SMC frame) -> shift in x
    for j, nm in ((1, "smc_1"), (2, "smc_2")):
        ref = np.load(os.path.join(a.bundle, "ref", f"{nm}.npz"), allow_pickle=True)["V"]
        cur = np.asarray(npz[f"smc_gripper_{j}__V"], float)
        chk[f"npz_jaw{j}_x_shift_vs_closed_mm"] = float(cur[:, 0].mean() - (ref[:, 0].mean() + G32_X0)) if len(cur) == len(ref) else None
        chk[f"npz_jaw{j}_xrange_s"] = [float(cur[:, 0].min() - G32_X0), float(cur[:, 0].max() - G32_X0)]
        chk[f"closed_ref_{nm}_xrange_s"] = [float(ref[:, 0].min()), float(ref[:, 0].max())]
    out["v2_check"] = chk
    json.dump(out, open(os.path.join(a.out, "tool_c_lehf10.json"), "w"), indent=1)
    print(json.dumps(tips))
    print(json.dumps(chk, indent=1))


if __name__ == "__main__":
    main()
