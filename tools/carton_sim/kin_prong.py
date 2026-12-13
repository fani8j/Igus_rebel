#!/usr/bin/env python3
"""Round-5 kinematic re-check with the CLOSED prong (jaw_mode closed: the two finger v2 pads touch and act as one prong), box static and closed, no dynamics.
For one episode at (placement d, lift -0.11) it plays the recorded joints and, at key instants (closest approach of the tip to the seam, deepest dip, and every 0.5 s of the
following sweep), cuts the prong with the vertical plane normal to the seam (Body X-Z plane through the tip's Body Y) and reports / draws
 - the prong cross-section in that plane (X extent at lid-top depths -1 ... -12 mm), the finger axis in the Body frame (pitch below horizontal, azimuth about Body Z),
 - the overlap area of the section with the LidFront and LidBack boards (6 mm thick, as in the sim: free-edge mid-surface at +-flap_gap/2, collision skin 3 mm, i.e. clear gap = flap_gap - 6 mm)
   for a clear gap of 0 (sim as-is, flap_gap 6 mm), 6 mm (dataset's nominal clear gap; flap_gap 12 mm) and 12 mm.
 - the prong's minimum width over all directions in its tip-plane section (link6 frame, rotating calipers).
    python kin_prong.py --eps-dir <episodes_real> --episode real_0001 --out DIR
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.patches import Polygon, Rectangle
from matplotlib.path import Path
from scipy.spatial import ConvexHull

import arm_model as am
import kin_diagnosis as kd
import replay_episode as rp

INK, MUTED, GRID = "#222222", "#666666", "#dddddd"
BOARD = 6.0        # mm, board thickness in the sim (flap collision skin = 2 x 3 mm)


def min_width(P2):
    """minimum width over all directions of the 2D point set (rotating calipers on the convex hull)."""
    h = P2[ConvexHull(P2).vertices]
    best = np.inf
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        w = (h @ n).max() - (h @ n).min()
        best = min(best, w)
    return float(best)


def hline_x(P, z):
    """x coordinates where the horizontal line Z = z crosses the convex polygon with points P (n x 2: x, z)."""
    h = P[ConvexHull(P).vertices]
    xs = []
    for i in range(len(h)):
        a, b = h[i], h[(i + 1) % len(h)]
        if (a[1] - z) * (b[1] - z) <= 0 and a[1] != b[1]:
            xs.append(float(a[0] + (z - a[1]) / (b[1] - a[1]) * (b[0] - a[0])))
    return xs


def tip_plane_section(sc, depth_mm):
    """prong section in the link6 y-z plane at x6 = tip + depth: polygon points (mm)."""
    p6, R6 = sc.link6_world()
    pieces = [(sc._geom_world_verts(g) - p6) @ R6 for gl in sc._jaw_geoms() for g in gl]
    xtip = min(V[:, 0].min() for V in pieces)
    pts = np.vstack([am.slice_convex(V, 0, xtip + depth_mm * 1e-3)[:, 1:] for V in pieces if len(am.slice_convex(V, 0, xtip + depth_mm * 1e-3))]) * 1e3
    return pts


def section_body(pr, y_b, offsets_mm=(-4.0, 4.0)):
    """convex pieces of the prong cut by the Body planes Y = y_b + offset (one inside each finger: at y_b itself the plane lies on the contact face of the two pads):
    points (X, Z - lid_top) in mm (list of polygons)."""
    sc = pr.sc
    polys = []
    for off in offsets_mm:
        for gl in sc._jaw_geoms():
            for g in gl:
                V = sc.world_to_body(sc._geom_world_verts(g))
                q = am.slice_convex(V, 1, y_b + off * 1e-3)
                if len(q) >= 3:
                    polys.append(np.c_[q[:, 0], q[:, 2] - pr.lid_top_b] * 1e3)
    return polys


def overlap_area(polys, x0, x1, z0, z1):
    """area (mm2) of the union of the prong section polygons inside the rectangle [x0,x1] x [z0,z1] (grid sampling, 0.25 mm)."""
    gx, gz = np.meshgrid(np.arange(x0 + 0.125, x1, 0.25), np.arange(z0 + 0.125, z1, 0.25))
    G = np.c_[gx.ravel(), gz.ravel()]
    inside = np.zeros(len(G), bool)
    for P in polys:
        inside |= Path(P[ConvexHull(P).vertices]).contains_points(G)
    return float(inside.sum() * 0.25 * 0.25)


def analyse(ep_dir, out, tag="d_lift-0.11"):
    meta, t, q = rp.load_episode(ep_dir)
    bs = {k: meta["box_size"][k] for k in ("length", "width", "height")}
    pr = kd.Probe(kd.D_POSE, bs, -0.11)
    sc = pr.sc
    summ = json.load(open(os.path.join(out, "..", "kin", f"{os.path.basename(ep_dir)}_{tag}.json"))) if os.path.exists(os.path.join(out, "..", "kin", f"{os.path.basename(ep_dir)}_{tag}.json")) else None
    rows = []
    for i in range(len(q)):
        r = pr.read(q[i])
        r["t"], r["i"] = float(t[i]), i
        rows.append(r)
    s = np.array([r["s_mm"] for r in rows])
    dz = np.array([r["dz"] for r in rows]) * 1e3
    Y = np.array([r["tip"][1] for r in rows]) * 1e3
    X = np.array([r["tip"][0] for r in rows]) * 1e3
    span = np.abs(Y) < pr.half_L * 1e3 - 10
    cand = np.where(span & (dz < 8))[0]
    i_close = int(cand[np.argmin(np.abs(s[cand]))])
    # deepest dip among the steps within +-60 mm of the seam
    near = np.where(span & (np.abs(s) < 60))[0]
    i_dip = int(near[np.argmin(dz[near])])
    # sweep: from the closest approach on, every 0.5 s for 8 s
    idx = [("closest_approach", i_close), ("deepest_dip", i_dip)]
    for k in range(1, 17):
        j = int(np.argmin(np.abs(t - (t[i_close] + 0.5 * k))))
        idx.append((f"close+{0.5 * k:.1f}s", j))
    out_rows = []
    figs = []
    R_b = sc.R_body
    for name, i in idx:
        r = pr.read(q[i])
        p6, R6 = sc.link6_world()
        ax_body = R_b.T @ (R6 @ np.array([-1.0, 0, 0]))          # finger axis (pointing to the tip) in the Body frame
        y6_body, z6_body = R_b.T @ (R6 @ np.array([0, 1.0, 0])), R_b.T @ (R6 @ np.array([0, 0, 1.0]))
        pitch = float(np.degrees(np.arcsin(ax_body[2])))                # + = pointing up
        az = float(np.degrees(np.arctan2(ax_body[1], ax_body[0])))
        polys = section_body(pr, float(r["tip"][1]))
        P = np.vstack(polys) if polys else np.zeros((0, 2))
        rec = dict(name=name, step=int(i), t=float(t[i]), tip_X_mm=float(r["tip"][0] * 1e3), tip_Y_mm=float(r["tip"][1] * 1e3), tip_dz_mm=float(r["dz"] * 1e3), s_mm=float(r["s_mm"]),
                   finger_axis_body=[round(float(x), 3) for x in ax_body], finger_pitch_deg=pitch, finger_azimuth_deg=az,
                   link6_y_axis_body=[round(float(x), 3) for x in y6_body], link6_z_axis_body=[round(float(x), 3) for x in z6_body])
        if len(P):
            ext = {}
            for dep in (1, 3, 6, 9, 12):
                z_ = -dep
                xs = []
                for Pp in polys:
                    xs += hline_x(Pp, z_)
                ext[f"depth_{dep}mm"] = [float(min(xs)), float(max(xs))] if xs else None
            rec["section_X_range_at_depth_mm"] = ext
            rec["section_X_range_overall_mm"] = [float(P[:, 0].min()), float(P[:, 0].max())]
            rec["section_Z_range_over_lid_top_mm"] = [float(P[:, 1].min()), float(P[:, 1].max())]
            for gap in (0.0, 6.0, 12.0):
                xf, xb = -gap / 2, gap / 2
                rec[f"overlap_area_mm2_clear_gap_{gap:g}"] = dict(
                    LidFront=overlap_area(polys, xf - 200, xf, -BOARD, 0.0), LidBack=overlap_area(polys, xb, xb + 200, -BOARD, 0.0))
        rec["tip_plane_min_width_mm"] = {f"depth_{d_}mm": min_width(tip_plane_section(sc, d_)) for d_ in (1.0, 2.0, 5.0)}
        out_rows.append(rec)
        figs.append((name, polys, rec))
    res = dict(episode=os.path.basename(ep_dir), placement="d", lift=-0.11, closest_step=i_close, dip_step=i_dip, key_rows=out_rows,
               seam_free_edge_X_mm=pr.fe_X * 1e3, flap_depth_mm=pr.flap_len * 1e3, prong=am.prong_geometry(sc))
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, f"kin_prong_{os.path.basename(ep_dir)}.json"), "w"), indent=1)
    # ---- figure: prong section vs the seam at the key instants
    sel = [f for f in figs if f[0] in ("closest_approach", "deepest_dip", "close+0.5s", "close+1.0s", "close+2.0s", "close+3.0s")]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, (name, polys, rec) in zip(axs.ravel(), sel):
        for gap, col, ls in ((0.0, "#d03b2c", "-"), (6.0, "#2a6f97", "-"), (12.0, "#999999", "--")):
            ax.add_patch(Rectangle((-gap / 2 - 60, -BOARD), 60, BOARD, fc="none", ec=col, lw=1.2, ls=ls))
            ax.add_patch(Rectangle((gap / 2, -BOARD), 60, BOARD, fc="none", ec=col, lw=1.2, ls=ls, label=f"clear gap {gap:g} mm" if True else None))
        if polys:
            Pall = np.vstack(polys)
            ax.add_patch(Polygon(Pall[ConvexHull(Pall).vertices], fc="#222222", ec="#222222", lw=0.8, alpha=0.30))
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xlim(-45, 45)
        ax.set_ylim(-45, 30)
        ax.set_aspect("equal")
        ax.set_title(f"{name}  t = {rec['t']:.1f} s  s = {rec['s_mm']:.0f} mm  tip dz {rec['tip_dz_mm']:.0f} mm\nfinger pitch {rec['finger_pitch_deg']:.0f} deg (+ up), azimuth {rec['finger_azimuth_deg']:.0f} deg", fontsize=8.5, loc="left")
        ax.set_xlabel("Body X (mm): LidFront side <-   seam at 0   -> LidBack side", fontsize=8)
        ax.set_ylabel("height over lid top (mm)", fontsize=8)
        ax.grid(color=GRID, lw=0.5)
        ax.tick_params(labelsize=7, colors=MUTED)
    axs[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"{os.path.basename(ep_dir)} (d, lift -0.11): closed prong cut by the plane normal to the seam at the tip's Y; boards drawn 6 mm thick for clear seam gaps 0 (sim as-is), 6 and 12 mm", fontsize=10, x=0.02, ha="left")
    fig.savefig(os.path.join(out, f"seam_section_{os.path.basename(ep_dir)}.png"), dpi=105, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps-dir", required=True)
    ap.add_argument("--episode", default="real_0001")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = analyse(os.path.join(a.eps_dir, a.episode), a.out)
    for k in r["key_rows"][:2]:
        print(json.dumps(k, indent=1)[:1800])


if __name__ == "__main__":
    main()
