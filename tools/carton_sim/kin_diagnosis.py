#!/usr/bin/env python3
"""Round-4 kinematic diagnosis (NO physics): play the recorded joints of an episode through the arm FK against a STATIC, CLOSED carton and log, per step,
 - the fingertip (centre of the two tip faces) in the box (Body) frame: X, Y, height dz above the closed lid top, s = distance of the tip from the free edge of
   LidFront (the far major flap) measured over the flap (s > 0 = over LidFront, s < 0 = beyond the seam over the near flap),
 - the tip's polar coordinates about the LidFront hinge (X-Z plane): r (mm) and theta (deg, 0 = along the closed flap, 90 = up). A flap-lifting hook moves a tip that is
   under the flap on a circle r ~ const <= flap depth with theta growing,
 - the lowest point of the finger hulls (Body frame),
 - the deepest overlap (mm) of each tool / arm group with the closed carton (contacts of arm geoms with the undeformed flexes, dist < 0) and which board it is
   (LidFront / LidBack / LidRight / LidLeft / wall).
The carton is not simulated (mj_forward only), so overlaps are what the arm would have to push through.

    python kin_diagnosis.py --episodes real_0001 ... --placements d c --lifts -0.11 -0.2003 --out OUTDIR
placements: d = box_pose_before (0.009, -0.6135, 90), c = the head-image fit of the episode (runs_r2/image_box_poses.json-style json given by --poses), a = meta.json.
"""
import argparse
import csv
import json
import os

import mujoco
import numpy as np

import arm_model as am
import replay_episode as rp

D_POSE = (0.009, -0.6135, 90.0)
GROUPS = ("finger", "jaw", "smc body", "tool static", "link6", "link4/5/motor5", "other arm")


def group_of(name):
    n = name[len(am.PREFIX):] if name.startswith(am.PREFIX) else name
    if "finger" in n:
        return "finger"
    if "_jaw" in n or n.startswith("t10_jaw") or "jaw" in n:
        return "jaw"
    if "lehf10_body" in n or "lehf20_body" in n:
        return "smc body"
    if "_t10_" in n or "_t20_" in n or "_tc_" in n or n.startswith(("toolc", "t10_", "t20_", "tc_")):
        return "tool static"
    if n.startswith("link6"):
        return "link6"
    if n.startswith(("link4", "link5", "motor5", "motor4")):
        return "link4/5/motor5"
    return "other arm"


class Probe:
    """Static closed carton + arm; per-step kinematic read-out."""

    def __init__(self, box_pose, box_size, lift, overrides=None, gripper=None):
        ov = {"arm.lift": float(lift), **(overrides or {})}
        self.sc = sc = am.build_arm_scene(box_pose, box_size, crush=False, overrides=ov, gripper=gripper)
        m, d = sc.model, sc.data
        self.m, self.d = m, d
        sc.set_jaws()
        mujoco.mj_forward(m, d)
        self.rad = float(m.flex_radius[0])
        # box geometry in the Body frame from the undeformed model
        fv = sc.verts("fmaj")
        top = float(fv[:, 2].max() + self.rad)
        self.lid_top = top                                    # world z of the closed lid top
        self.lid_top_b = top - sc.p_body[2]                   # the same in the Body frame (origin = box centre)
        fe, ro = sc.flap_sets["LidFront"]
        a = int(m.flex_vertadr[sc.flex["fmaj"]])
        pf = sc.world_to_body(fv[fe - a])
        pr = sc.world_to_body(fv[ro - a])
        self.fe_X = float(pf[:, 0].mean())                    # free edge of LidFront (Body X, ~ -3 mm)
        self.hinge = (float(pr[:, 0].mean()), float(pr[:, 2].mean()))   # root row (X, Body z) of the LidFront crease
        self.flap_len = self.fe_X - self.hinge[0]
        cw = sc.verts("carton")
        bw = sc.world_to_body(cw)
        self.half_L = float(np.abs(bw[:, 1]).max())
        self.half_W = float(np.abs(bw[:, 0]).max())
        self.stack_bottom_dz = float(sc.world_to_body(sc.verts("fmin"))[:, 2].min() - self.rad - self.lid_top_b)   # bottom of the closed lid stack (m, rel. to the lid top)
        self.fingers = [g for gl in sc._jaw_geoms() for g in (gl if isinstance(gl, (list, tuple)) else [gl])]
        # contact bookkeeping: flex id -> name; fmaj element -> flap
        self.flex_name = {sc.flex[k]: k for k in sc.flex}
        info = sc.ginfo
        self.vert_flap = {"fmaj": {}, "fmin": {}}
        for key, lid in (("fmaj+", "LidFront"), ("fmaj-", "LidBack"), ("fmin+", "LidRight"), ("fmin-", "LidLeft")):
            for v in info["flap_vertices"][key]:
                self.vert_flap["fmaj" if key.startswith("fmaj") else "fmin"][v] = lid
        self.elem = {}
        for k, f in sc.flex.items():
            en = int(m.flex_elemnum[f])
            ea = int(m.flex_elemdataadr[f])
            self.elem[f] = np.array(m.flex_elem[ea:ea + 3 * en]).reshape(en, 3)
        self.arm_set = set(int(g) for g in sc.arm_geoms)

    def board_of(self, flex, elem):
        name = self.flex_name.get(int(flex))
        if name == "carton":
            return "wall"
        vs = self.elem[int(flex)][int(elem)]
        lids = [self.vert_flap[name].get(int(v)) for v in vs]
        return max(set(lids), key=lids.count) or name

    def finger_pts(self):
        sc = self.sc
        return sc.world_to_body(np.vstack([sc._geom_world_verts(g) for g in self.fingers]))

    def read(self, q):
        sc, m, d = self.sc, self.m, self.d
        d.qpos[sc.qadr] = q
        mujoco.mj_forward(m, d)
        tip = sc.world_to_body(sc.tcp_world())
        dz = tip[2] - self.lid_top_b
        P = self.finger_pts()
        lo = P[np.argmin(P[:, 2])]
        pen = {g: 0.0 for g in GROUPS}
        boards = {}
        for i in range(d.ncon):
            c = d.contact[i]
            g0, g1 = int(c.geom[0]), int(c.geom[1])
            ag = g0 if g0 in self.arm_set else (g1 if g1 in self.arm_set else None)
            if ag is None or c.dist >= 0:
                continue
            k = 1 if ag == g0 else 0
            if c.flex[k] < 0 or int(c.flex[k]) not in self.flex_name:
                continue
            grp = group_of(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, ag))
            depth = -float(c.dist) * 1e3
            pen[grp] = max(pen[grp], depth)
            b = self.board_of(c.flex[k], c.elem[k])
            boards[(grp, b)] = max(boards.get((grp, b), 0.0), depth)
        hx, hz = self.hinge
        rx, rz = tip[0] - hx, tip[2] - hz
        r = float(np.hypot(rx, rz))
        th = float(np.degrees(np.arctan2(rz, rx)))
        return dict(tip=tip, dz=float(dz), s_mm=(self.fe_X - tip[0]) * 1e3, r_mm=r * 1e3, theta=th,
                    low=lo, low_dz=float(lo[2] - self.lid_top_b), pen=pen, boards=boards)


def classify(p, pr):
    """zone of the fingertip: above the lid / inside the lid stack / below the lid stack (= inside the closed box if within its footprint) / outside the footprint."""
    x, y = p["tip"][0], p["tip"][1]
    inside = abs(x) < pr.half_W and abs(y) < pr.half_L
    if not inside:
        return "outside"
    if p["dz"] > 0.003:
        return "above"
    if p["dz"] >= pr.stack_bottom_dz - 0.001:
        return "in_stack"
    return "inside_box"


def analyse(rows, pr):
    """flap-lifting analysis of one run (rows from run())."""
    t = np.array([r["t"] for r in rows])
    s = np.array([r["s_mm"] for r in rows])
    dz = np.array([r["dz"] for r in rows]) * 1e3
    th = np.array([r["theta"] for r in rows])
    rr = np.array([r["r_mm"] for r in rows])
    Y = np.array([r["tip"][1] for r in rows]) * 1e3
    X = np.array([r["tip"][0] for r in rows]) * 1e3
    zone = np.array([r["zone"] for r in rows])
    L_mm = pr.flap_len * 1e3
    spanY = np.abs(Y) < pr.half_L * 1e3 - 10
    # ENGAGED = the tip is at the seam: within 15 mm of the free edge (either side), at the height of the closed lid stack (-15 .. +4 mm of the lid top), over the flap's length
    engaged = spanY & (s > -15) & (s < 15) & (dz > -15) & (dz < 4)
    out = dict(n=len(rows), frac_above=float((zone == "above").mean()), frac_in_stack=float((zone == "in_stack").mean()),
               frac_inside_box=float((zone == "inside_box").mean()), frac_outside=float((zone == "outside").mean()), steps_engaged_at_seam=int(engaged.sum()))
    cand = np.where(spanY & (dz < 8))[0]
    if len(cand):
        i_min = int(cand[np.argmin(np.abs(s[cand]))])
        out.update(closest_seam_step=int(i_min), closest_seam_t=float(t[i_min]), closest_seam_s_mm=float(s[i_min]), closest_seam_dz_mm=float(dz[i_min]),
                   closest_seam_Y_mm=float(Y[i_min]))
    # SWEEP: after an engagement, while the tip stays within the flap's radius about the hinge (r <= depth + 15 mm, over the flap's length), the polar angle theta of the tip
    # about the hinge is the angle a flap resting on the tip would have. Best engagement = the one with the largest theta within 12 s.
    best = None
    for i in np.where(engaged)[0]:
        j = np.where((t >= t[i]) & (t <= t[i] + 12.0))[0]
        ok = j[spanY[j] & (rr[j] <= L_mm + 15)]
        if len(ok) == 0:
            continue
        # contiguous: stop at the first step after i where the tip leaves the flap radius / span (e.g. the arm withdraws upward)
        k = 0
        while k + 1 < len(j) and spanY[j[k + 1]] and rr[j[k + 1]] <= L_mm + 15:
            k += 1
        seg = j[:k + 1]
        th_max = float(th[seg].max())
        if best is None or th_max > best[1]:
            best = (int(i), th_max, int(seg[np.argmax(th[seg])]), float(rr[seg].min()), float(rr[seg].max()))
    if best:
        i, th_max, ik, rmin, rmax = best
        out.update(sweep_start_step=i, sweep_start_t=float(t[i]), sweep_theta_max_deg=th_max, sweep_theta_max_step=ik, sweep_theta_max_t=float(t[ik]),
                   sweep_r_range_mm=[rmin, rmax], sweep_dz_at_start_mm=float(dz[i]), sweep_s_at_start_mm=float(s[i]),
                   lift_like=bool(th_max >= 60.0), reaches_90=bool(th_max >= 90.0))
    else:
        out.update(sweep_theta_max_deg=None, lift_like=False, reaches_90=False)
    out["min_dz_mm"] = float(dz.min())
    out["flap_depth_mm"] = L_mm
    out["min_low_dz_mm"] = float(np.min([r["low_dz"] for r in rows]) * 1e3)
    out["max_dz_mm"] = float(dz.max())
    pen = {g: [r["pen"][g] for r in rows] for g in GROUPS}
    out["pen_max_mm"] = {g: float(max(v)) for g, v in pen.items()}
    out["frac_steps_overlap_gt3mm"] = {g: float((np.array(v) > 3.0).mean()) for g, v in pen.items()}
    out["frac_steps_overlap_gt0"] = {g: float((np.array(v) > 0.0).mean()) for g, v in pen.items()}
    bd = {}
    for r in rows:
        for (g, b), v in r["boards"].items():
            bd[f"{g}:{b}"] = max(bd.get(f"{g}:{b}", 0.0), v)
    out["max_overlap_by_group_board_mm"] = {k: round(v, 1) for k, v in sorted(bd.items())}
    return out


def run(ep_dir, box_pose, lift, outdir, tag, overrides=None, gripper=None):
    meta, t, q = rp.load_episode(ep_dir)
    bs = {k: meta["box_size"][k] for k in ("length", "width", "height")}
    pr = Probe(box_pose, bs, lift, overrides=overrides, gripper=gripper)
    rows = []
    for i in range(len(q)):
        p = pr.read(q[i])
        p["t"], p["step"] = float(t[i]), i
        p["zone"] = classify(p, pr)
        rows.append(p)
    summ = analyse(rows, pr)
    summ.update(tag=tag, episode=os.path.basename(os.path.normpath(ep_dir)), box_pose=list(map(float, box_pose)), lift=float(lift), lid_top_world_z=pr.lid_top,
                free_edge_X_mm=pr.fe_X * 1e3, hinge_X_mm=pr.hinge[0] * 1e3, hinge_z_over_lid_top_mm=(pr.hinge[1] - pr.lid_top_b) * 1e3, flap_depth_mm=pr.flap_len * 1e3,
                lid_stack_bottom_dz_mm=pr.stack_bottom_dz * 1e3, half_L_mm=pr.half_L * 1e3, half_W_mm=pr.half_W * 1e3, gripper=pr.sc.gripper)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{tag}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "t", "tip_X_mm", "tip_Y_mm", "tip_dz_mm", "s_mm", "r_mm", "theta_deg", "zone", "low_X_mm", "low_Y_mm", "low_dz_mm"] +
                   [f"pen_{g}_mm" for g in GROUPS])
        for r in rows:
            w.writerow([r["step"], f"{r['t']:.3f}", *(f"{v * 1e3:.2f}" for v in r["tip"][:2]), f"{r['dz'] * 1e3:.2f}", f"{r['s_mm']:.1f}", f"{r['r_mm']:.1f}", f"{r['theta']:.1f}",
                        r["zone"], f"{r['low'][0] * 1e3:.1f}", f"{r['low'][1] * 1e3:.1f}", f"{r['low_dz'] * 1e3:.1f}", *(f"{r['pen'][g]:.1f}" for g in GROUPS)])
    with open(os.path.join(outdir, f"{tag}.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    return summ, rows, pr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps-dir", required=True, help="episodes_real directory")
    ap.add_argument("--episodes", nargs="+", default=["real_0001", "real_0002", "real_0003", "real_0004", "real_0006"])
    ap.add_argument("--placements", nargs="+", default=["d", "c"], choices=["a", "c", "d"])
    ap.add_argument("--lifts", nargs="+", type=float, default=[-0.11, -0.2003])
    ap.add_argument("--poses", default=None, help="json {episode: [x, y, yaw]} of the head-image fits (placement c)")
    ap.add_argument("--gripper", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    poses = json.load(open(a.poses)) if a.poses else {}
    allsum = []
    for e in a.episodes:
        ep = os.path.join(a.eps_dir, e)
        meta = json.load(open(os.path.join(ep, "meta.json")))
        for pl in a.placements:
            bp = {"d": D_POSE, "c": poses.get(e), "a": meta["box_pose"]}[pl]
            for lift in a.lifts:
                tag = f"{e}_{pl}_lift{lift}"
                s, _, _ = run(ep, bp, lift, a.out, tag, gripper=a.gripper)
                allsum.append(s)
                print(tag, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in s.items() if k in ("frac_above", "frac_in_stack", "frac_inside_box", "steps_engaged_at_seam", "closest_seam_s_mm", "closest_seam_dz_mm", "sweep_theta_max_deg", "lift_like", "min_dz_mm")}, flush=True)
    json.dump(allsum, open(os.path.join(a.out, "kin_summary_all.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
