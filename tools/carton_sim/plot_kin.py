#!/usr/bin/env python3
"""Plots of kin_diagnosis.py output: fingertip trajectory in the box (Body) frame, top view (X-Y) and side view (X-height above the lid top).
    python plot_kin.py --kin DIR --episode real_0001 --out fig.png [--placements d c] [--lifts -0.11 -0.2003] [--outlines --eps-dir <episodes_real>]
Layout: one column per (placement, lift) combo, row 1 = top view, row 2 = side view. Body X: LidFront (far flap) on the left, seam at X ~ -3 mm, LidBack (near flap) on the right.
Colour = time (one-hue ramp, light -> dark); the segment where the tip is 'engaged at the seam' (within 15 mm of the free edge, at lid-stack height) is drawn in red.
--outlines adds the silhouettes (convex hull in X-Z) of the finger hulls every 2 s in the side view (needs MuJoCo, ~10 s per combo)."""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

INK, MUTED, GRID = "#222222", "#666666", "#dddddd"


def load(kin, tag):
    rows = list(csv.DictReader(open(os.path.join(kin, tag + ".csv"))))
    A = {k: np.array([float(r[k]) for r in rows]) for k in ("t", "tip_X_mm", "tip_Y_mm", "tip_dz_mm", "s_mm", "theta_deg", "r_mm")}
    return A, json.load(open(os.path.join(kin, tag + ".json")))


def colored_line(ax, x, y, t, cmap, lw=1.6):
    pts = np.c_[x, y].reshape(-1, 1, 2)
    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap=cmap, norm=plt.Normalize(t.min(), t.max()), linewidth=lw)
    lc.set_array(t[:-1])
    ax.add_collection(lc)
    return lc


def finger_outlines(eps_dir, episode, pose, lift, times):
    import kin_diagnosis as kd
    import replay_episode as rp
    from scipy.spatial import ConvexHull
    meta, t, q = rp.load_episode(os.path.join(eps_dir, episode))
    bs = {k: meta["box_size"][k] for k in ("length", "width", "height")}
    pr = kd.Probe(pose, bs, lift)
    out = []
    for tt in times:
        i = int(np.argmin(np.abs(t - tt)))
        pr.read(q[i])
        P = pr.finger_pts()
        xz = np.c_[P[:, 0] * 1e3, (P[:, 2] - pr.lid_top_b) * 1e3]
        h = ConvexHull(xz)
        out.append((tt, xz[h.vertices]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kin", required=True)
    ap.add_argument("--episode", default="real_0001")
    ap.add_argument("--out", required=True)
    ap.add_argument("--placements", nargs="+", default=["d", "c"])
    ap.add_argument("--lifts", nargs="+", type=float, default=[-0.11, -0.2003])
    ap.add_argument("--outlines", action="store_true")
    ap.add_argument("--eps-dir", default=None)
    ap.add_argument("--zmax", type=float, default=160.0, help="top of the side view (mm above the lid top)")
    a = ap.parse_args()
    combos = [(p, l) for l in a.lifts for p in a.placements]
    fig, axs = plt.subplots(2, len(combos), figsize=(4.6 * len(combos), 8.2), squeeze=False)
    for c, (pl, lift) in enumerate(combos):
        tag = f"{a.episode}_{pl}_lift{lift}"
        A, S = load(a.kin, tag)
        hw, hl, fe, hx = S["half_W_mm"], S["half_L_mm"], S["free_edge_X_mm"], S["hinge_X_mm"]
        stack = S["lid_stack_bottom_dz_mm"]
        eng = (np.abs(A["s_mm"]) < 15) & (A["tip_dz_mm"] > -15) & (A["tip_dz_mm"] < 4) & (np.abs(A["tip_Y_mm"]) < hl - 10)
        # ---- top view
        ax = axs[0, c]
        ax.add_patch(Rectangle((-hw, -hl), 2 * hw, 2 * hl, fc="#f1e6cf", ec=INK, lw=1.0))
        ax.axvline(fe, color=INK, lw=0.8, ls="--")
        ax.text(hx + 6, hl - 16, "LidFront", fontsize=7, color=INK)
        ax.text(fe + 40, hl - 16, "LidBack", fontsize=7, color=INK)
        lc = colored_line(ax, A["tip_X_mm"], A["tip_Y_mm"], A["t"], "Blues")
        ax.plot(A["tip_X_mm"][eng], A["tip_Y_mm"][eng], "o", ms=4, color="#d03b2c", zorder=5)
        for tt in range(0, int(A["t"].max()) + 1, 5):
            i = int(np.argmin(np.abs(A["t"] - tt)))
            ax.annotate(f"{tt}s", (A["tip_X_mm"][i], A["tip_Y_mm"][i]), fontsize=7, color=MUTED, xytext=(3, 3), textcoords="offset points")
        ax.set_xlim(-330, 330)
        ax.set_ylim(-300, 300)
        ax.set_aspect("equal")
        ax.set_xlabel("Body X (mm)   LidFront side <-    -> LidBack side", fontsize=8)
        ax.set_ylabel("Body Y (mm), long side", fontsize=8)
        ttl = f"{a.episode}  placement {pl}  lift {lift}"
        ax.set_title(ttl, fontsize=10, color=INK, loc="left")
        # ---- side view
        ax = axs[1, c]
        ax.axhspan(stack, 0, xmin=0, xmax=1, color="#cdb589", alpha=0.0)
        ax.add_patch(Rectangle((-hw, stack), 2 * hw, -stack, fc="#e3cf9c", ec="none"))                     # closed lid stack
        ax.add_patch(Rectangle((-hw, -400), 2 * hw, 400 + stack, fc="#f1e6cf", ec=INK, lw=0.8))              # box walls below
        ax.axhline(0, color=INK, lw=0.8)
        ax.axvline(fe, color=INK, lw=0.8, ls="--")
        ax.plot([hx, hx], [-6, 6], color=INK, lw=2)
        ax.text(hx - 4, 8, "hinge", fontsize=7, ha="right", color=MUTED)
        if a.outlines and a.eps_dir:
            poses = {"d": (0.009, -0.6135, 90.0)}
            if pl in poses:
                for tt, poly in finger_outlines(a.eps_dir, a.episode, S["box_pose"], lift, np.arange(12.0, 33.0, 2.0)):
                    ax.fill(poly[:, 0], poly[:, 1], fc="none", ec="#999999", lw=0.6)
            else:
                for tt, poly in finger_outlines(a.eps_dir, a.episode, S["box_pose"], lift, np.arange(12.0, 33.0, 2.0)):
                    ax.fill(poly[:, 0], poly[:, 1], fc="none", ec="#999999", lw=0.6)
        colored_line(ax, A["tip_X_mm"], A["tip_dz_mm"], A["t"], "Blues")
        ax.plot(A["tip_X_mm"][eng], A["tip_dz_mm"][eng], "o", ms=4, color="#d03b2c", zorder=5)
        for tt in range(10, int(A["t"].max()) + 1, 2):
            i = int(np.argmin(np.abs(A["t"] - tt)))
            if -330 < A["tip_X_mm"][i] < 330 and -140 < A["tip_dz_mm"][i] < a.zmax:
                ax.annotate(f"{tt}", (A["tip_X_mm"][i], A["tip_dz_mm"][i]), fontsize=6.5, color=MUTED, xytext=(2, 2), textcoords="offset points")
        ax.set_xlim(-330, 330)
        ax.set_ylim(-140, a.zmax)
        ax.set_xlabel("Body X (mm)", fontsize=8)
        ax.set_ylabel("tip height above lid top (mm)", fontsize=8)
        sw = S.get("sweep_theta_max_deg")
        txt = (f"engaged at seam: {S['steps_engaged_at_seam']} steps\nsweep theta max: {sw:.0f} deg" if sw is not None else f"engaged at seam: {S['steps_engaged_at_seam']} steps") + \
            f"\nmin tip dz {S['min_dz_mm']:.0f} mm; frac inside closed box {S['frac_inside_box']:.2f}"
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, fontsize=7.5, va="top", color=INK, bbox=dict(fc="white", ec=GRID, alpha=0.9))
        for a_ in (axs[0, c], ax):
            a_.grid(color=GRID, lw=0.5)
            a_.tick_params(labelsize=7, colors=MUTED)
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
    cb = fig.colorbar(lc, ax=axs, shrink=0.5, pad=0.01, label="time (s)")
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"{a.episode}: fingertip (centre of the finger tip faces) in the box frame, box static and closed; red = engaged at the seam", fontsize=10, x=0.02, ha="left")
    fig.savefig(a.out, dpi=110, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
