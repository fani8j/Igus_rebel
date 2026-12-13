#!/usr/bin/env python
"""Push test: rigid probe indents the carton (side wall centre or top face centre).

Per scenario: settle -> push at constant speed to target indentation -> hold -> retract -> settle.
Logs per step: time, probe displacement, probe contact normal force (sum of mj_contactForce normal
components over contacts involving the probe geom), actuator force, wall deflection near the probe.
"""
import argparse
import csv
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import carton_model as cm


class Rig:
    def __init__(self, cfg, scenario):
        self.cfg, self.scenario = cfg, scenario
        self.model, self.data = cm.load_model(cfg, scenario)
        m = self.model
        self.dt = m.opt.timestep
        self.jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "probe_slide")
        self.qadr = m.jnt_qposadr[self.jid] if self.jid >= 0 else None
        self.dadr = m.jnt_dofadr[self.jid] if self.jid >= 0 else None
        self.gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "probe_geom")
        self.fv = [(int(m.flex_vertadr[f]), int(m.flex_vertnum[f])) for f in range(m.nflex)]
        self.fa, self.fn = self.fv[0]
        self.gap = cfg["probe"]["start_gap"]
        self.ref = None
        self.step_count = 0
        mujoco.mj_forward(m, self.data)
        self.x_init = self.verts().copy()
        self.x_init_f = [self.verts(f).copy() for f in range(m.nflex)]
        self._cf = np.zeros(6)
        self.min_flap_dist = 0.0          # deepest flap-flap penetration seen (m, contact based, <= 0)
        self.flap_flexes = {1, 2} if m.nflex >= 3 else set()

    def verts(self, f=0):
        a, n = self.fv[f]
        return self.data.flexvert_xpos[a:a + n]

    def select_vertices(self):
        """Pick pushed-face vertices near the probe axis and the opposite-face vertices (rigid-motion reference).
        Selection uses the as-built mesh; reference positions are taken settled."""
        cfg = self.cfg
        L, W, H = cfg["carton"]["size"]
        R = max(cfg["push"]["wall_patch_radius"], 1.5 * cfg["carton"]["target_spacing"])
        tol = 1e-6
        x = self.x_init
        self.near_f = self.back_f = 0
        if self.scenario == "side":
            zc = x[:, 2].min() + H / 2
            front = np.abs(x[:, 1] + W / 2) < tol
            back = np.abs(x[:, 1] - W / 2) < tol
            near = front & (np.hypot(x[:, 0], x[:, 2] - zc) < R)
            self.axis = np.array([0.0, 1.0, 0.0])   # push direction (into the carton)
            self.near_idx, self.back_idx = np.where(near)[0], np.where(back)[0]
        else:
            if len(self.fv) >= 3:                    # panels: the top face is the major flaps (flex 1)
                self.near_f = 1
                xn = self.x_init_f[1]
                near = np.hypot(xn[:, 0], xn[:, 1]) < R
            else:
                xn = x
                near = (np.abs(xn[:, 2] - xn[:, 2].max()) < tol) & (np.hypot(xn[:, 0], xn[:, 1]) < R)
            bottom = np.abs(x[:, 2] - x[:, 2].min()) < tol
            self.axis = np.array([0.0, 0.0, -1.0])
            self.near_idx, self.back_idx = np.where(near)[0], np.where(bottom)[0]
        if len(self.near_idx) == 0:
            raise RuntimeError("no vertices near the probe axis; increase wall_patch_radius")
        self.ref = self.verts(self.near_f).copy()
        self.ref_b = self.verts(0).copy()
        self.ref_com = self.verts(0).mean(axis=0)

    def deflection(self):
        """Max inward displacement (along push direction) of near-probe vertices, minus mean rigid shift of the
        opposite face. Returns (relative, absolute) in metres."""
        dn = (self.verts(self.near_f) - self.ref) @ self.axis
        db = (self.verts(0) - self.ref_b) @ self.axis
        back = db[self.back_idx].mean()
        absd = dn[self.near_idx].max()
        return absd - back, absd

    def contact_force(self):
        m, d = self.model, self.data
        f = 0.0
        for i in range(d.ncon):
            con = d.contact[i]
            if self.gid >= 0 and (con.geom[0] == self.gid or con.geom[1] == self.gid):
                mujoco.mj_contactForce(m, d, i, self._cf)
                f += self._cf[0]
            elif self.flap_flexes and con.flex[0] in self.flap_flexes and con.flex[1] in self.flap_flexes:
                if con.dist < self.min_flap_dist:
                    self.min_flap_dist = con.dist
        return f

    def step(self, ctrl):
        if self.model.nu:
            self.data.ctrl[0] = ctrl
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1


def run_scenario(cfg, scenario, outdir=None, video=False, quiet=False, verbose_every=0):
    pu = cfg["push"]
    rig = Rig(cfg, scenario)
    m, d = rig.model, rig.data
    dt = rig.dt
    q_travel = rig.gap + pu["indentation"]
    t_push = q_travel / pu["speed"]
    ncontact_travel_t = rig.gap / pu["speed"]

    def traj(t):  # time since push start -> commanded probe displacement
        if t < 0:
            return 0.0
        if t < t_push:
            return pu["speed"] * t
        if t < t_push + pu["hold"]:
            return q_travel
        tr = t - t_push - pu["hold"]
        return max(0.0, q_travel - pu["speed"] * tr)

    t_ret_end = t_push + pu["hold"] + q_travel / pu["speed"]
    n_settle0 = int(round(pu["settle_initial"] / dt))
    n_push = int(round(t_ret_end / dt))
    n_settle1 = int(round(pu["settle_final"] / dt))

    renderer = None
    frames = []
    if video:
        try:
            renderer = mujoco.Renderer(m, 480, 640)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [0, 0, 0.12]
            cam.distance, cam.azimuth, cam.elevation = 1.0, 60 if scenario == "side" else 90, -25
        except Exception as e:  # no GL
            print(f"video disabled: {e}")
            renderer = None

    x_init = np.vstack([rig.verts(f) for f in range(m.nflex)])
    panels = m.nflex >= 3
    clr = {"fmaj": 1e9, "fmin": 1e9}
    t0 = time.perf_counter()
    for _ in range(n_settle0):
        rig.step(0.0)
        rig.contact_force()
    stack_gap = flap_stack_gap(rig)
    clr0 = flap_clearances(rig) if panels else None
    rest = rest_report(rig, 0.5) if panels else None
    rig.select_vertices()
    x_settled = np.vstack([rig.verts(f) for f in range(m.nflex)])
    t_start = d.time                  # push starts here (after settle and the rest report)
    # sanity of settled state
    rows = []
    max_vertex_speed_post = 0.0
    nan_flag = False
    frame_every = max(1, int(round(1 / (30 * dt)))) if renderer else 0
    for i in range(n_push + n_settle1):
        tp = i * dt
        rig.step(traj(tp))
        if not np.isfinite(d.qpos).all():
            nan_flag = True
            break
        rel, ab = rig.deflection()
        if panels and i % 60 == 0:
            cl = flap_clearances(rig)
            clr = {k: min(clr[k], cl[k]) for k in clr}
        rows.append((d.time, d.qpos[rig.qadr], d.ctrl[0], rig.contact_force(), d.actuator_force[0], rel, ab,
                     d.ncon, 0 if tp < t_ret_end else 1))
        if renderer and i % frame_every == 0:
            renderer.update_scene(d, cam)
            frames.append(renderer.render().copy())
        if verbose_every and i % verbose_every == 0 and not quiet:
            r = rows[-1]
            print(f"  t={r[0]:.2f} q={r[1]*1e3:6.2f}mm F={r[3]:7.2f}N defl={r[5]*1e3:6.2f}mm")
    wall = time.perf_counter() - t0
    simt = d.time

    arr = np.array(rows)
    cols = ["time", "probe_disp", "probe_cmd", "contact_normal_force", "actuator_force",
            "wall_deflection_rel", "wall_deflection_abs", "ncon", "post_retract"]
    q = arr[:, 1]
    F = arr[:, 3]
    defl = arr[:, 5]
    # phases by time
    t = arr[:, 0] - t_start
    load = t < t_push
    unload = (t >= t_push + pu["hold"]) & (t < t_ret_end)
    idx_peak = int(np.argmax(defl[: np.searchsorted(t, t_ret_end)]))
    peak_force = float(F[load | ((t >= t_push) & (t < t_push + pu["hold"]))].max())
    end_load = int(np.searchsorted(t, t_push)) - 1
    F_end = float(F[end_load])
    defl_end = float(defl[end_load])
    # stiffness: slope of loading F vs wall deflection between 30% and 100% of the end-of-loading deflection
    sel = load & (defl > 0.3 * defl_end)
    if sel.sum() >= 3:
        stiff = float(np.polyfit(defl[sel] * 1e3, F[sel], 1)[0])
    else:
        stiff = float("nan")
    # three stiffness definitions (loading branch, wall deflection = max inward displacement near the probe)
    ld, lF = np.maximum.accumulate(defl[load]), F[load]
    s0 = (ld > 0.2e-3) & (ld <= 2e-3)
    k_init = float(np.polyfit(ld[s0] * 1e3, lF[s0], 1)[0]) if s0.sum() >= 3 else float("nan")
    s1 = (ld > 0.2e-3) & (ld <= 0.8e-3)      # purely elastic window (below any crush onset): the global-stiffness check of iteration 6
    k_elastic = float(np.polyfit(ld[s1] * 1e3, lF[s1], 1)[0]) if s1.sum() >= 3 else float("nan")
    k_secant = F_end / (defl_end * 1e3) if defl_end > 0 else float("nan")
    f_at = lambda dmm: float(np.interp(dmm * 1e-3, ld, lF)) if ld.max() >= dmm * 1e-3 else float("nan")
    resid = float(np.mean(defl[-int(0.2 / dt):]))
    force_mono = bool(np.all(np.diff(F[load][::max(1, int(0.05 / dt))]) > -0.05 * max(F_end, 1e-9)))
    # the soft contact lets the probe pierce the shell skin at high force: contact vanishes while still loading
    tunnelled = bool(F[load].max() > 5.0 and F_end < 0.2 * F[load].max())
    # penetration / sliding checks (back wall / carton centroid vs settled pose)
    x = rig.verts()
    com_shift = (x.mean(axis=0) - rig.ref_com)
    res = dict(scenario=scenario, timestep=dt, nv=int(m.nv), nvert=rig.fn,
               indentation_target=pu["indentation"], probe_travel_after_contact=float(q.max() - rig.gap),
               peak_contact_force=peak_force, force_at_end_of_load=F_end, wall_deflection_at_end_of_load=defl_end,
               wall_deflection_peak=float(defl.max()),
               stiffness_N_per_mm=stiff, stiffness_fit_30_100_N_per_mm=stiff, stiffness_initial_N_per_mm=k_init, stiffness_elastic_0p2_0p8mm_N_per_mm=k_elastic,
               stiffness_secant_N_per_mm=k_secant, force_at_wall_defl_10mm=f_at(10), force_at_wall_defl_20mm=f_at(20),
               probe_travel_at_end_of_load_mm=float(q[end_load] - rig.gap) * 1e3, residual_dent=resid, residual_dent_vs_max=resid / max(float(defl.max()), 1e-12),
               wall_time_s=wall, sim_time_s=simt, rt_factor=simt / wall, wall_per_sim=wall / simt,
               nan=nan_flag, probe_tunnelled_through_wall=tunnelled, carton_com_shift_mm=(com_shift * 1e3).tolist(),
               settle_max_vertex_disp_mm=float(np.linalg.norm(x_settled - x_init, axis=1).max() * 1e3),
               min_flap_flap_contact_dist_m=rig.min_flap_dist if panels else None,
               flap_wall_clearance_min_m=clr if panels else None, flap_wall_clearance_after_settle_m=clr0,
               flap_stack_gap_after_settle_m=stack_gap, rest_contacts=rest,
               max_actuator_minus_contact=float(np.abs(arr[:, 4] - F)[load].max()),
               force_nondecreasing_loading=force_mono)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, f"{scenario}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows(arr.tolist())
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for a, xs, lab in ((ax[0], defl * 1e3, "wall deflection near probe [mm]"),
                           (ax[1], (q - rig.gap) * 1e3, "probe displacement past first contact [mm]")):
            a.plot(xs[load], F[load], "b-", label="loading")
            a.plot(xs[(t >= t_push) & (t < t_push + pu["hold"])], F[(t >= t_push) & (t < t_push + pu["hold"])], "g.", label="hold")
            a.plot(xs[unload], F[unload], "r-", label="unloading")
            a.set_xlabel(lab)
            a.set_ylabel("probe contact normal force [N]")
            a.grid(alpha=.3)
            a.legend()
        fig.suptitle(f"{scenario} push: k={stiff:.2f} N/mm, peak {peak_force:.1f} N, residual dent {resid*1e3:.2f} mm"
                     + ("  [PROBE TUNNELLED THROUGH WALL]" if tunnelled else ""))
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"{scenario}_force_displacement.png"), dpi=120)
        plt.close(fig)
        if frames:
            import imageio
            imageio.mimsave(os.path.join(outdir, f"{scenario}.mp4"), frames, fps=30)
    return res


def _point_tri_dist(P, A, B, C):
    """Unsigned distance from points P (n,3) to triangles (A,B,C) (m,3), all pairs -> (n,m). Ericson's closest point."""
    ab, ac = B - A, C - A
    ap = P[:, None, :] - A[None]
    d1, d2 = (ab[None] * ap).sum(-1), (ac[None] * ap).sum(-1)
    bp = P[:, None, :] - B[None]
    d3, d4 = (ab[None] * bp).sum(-1), (ac[None] * bp).sum(-1)
    cp = P[:, None, :] - C[None]
    d5, d6 = (ab[None] * cp).sum(-1), (ac[None] * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    # barycentric projection onto the plane, then clamp (iterative clamping via the 7 Voronoi regions)
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-30, 1e-30, denom)
    v, w = vb / denom, vc / denom
    Q = A[None] + v[..., None] * ab[None] + w[..., None] * ac[None]
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)

    def seg(P_, S, E):
        d = E - S
        tt = np.clip(((P_ - S[None]) * d[None]).sum(-1) / np.maximum((d * d).sum(-1), 1e-30)[None], 0, 1)
        return np.linalg.norm(P_ - (S[None] + tt[..., None] * d[None]), axis=-1)

    dist_plane = np.abs(((P[:, None, :] - A[None]) * np.cross(ab, ac)[None]).sum(-1)) / np.maximum(
        np.linalg.norm(np.cross(ab, ac), axis=-1)[None], 1e-30)
    edge = np.minimum(np.minimum(seg(P[:, None, :], A, B), seg(P[:, None, :], B, C)), seg(P[:, None, :], C, A))
    return np.where(inside, dist_plane, edge)


def flap_clearances(rig):
    """Geometric penetration check, flaps vs walls+bottom (their contacts are disabled; they share the folds).
    Unsigned vertex-to-triangle distance minus the skin radii (all flap vertices; contacts also act here).
    Returns min clearance (m) for the major and the minor flaps; negative = skins overlap."""
    m, cfg = rig.model, rig.cfg
    if m.nflex < 3:
        return None
    skip = {"fmaj": set(), "fmin": set()}            # no exclusions: the flap roots are offset from the walls
    ea, en = int(m.flex_elemadr[0]), int(m.flex_elemnum[0])
    ed = m.flex_elem[m.flex_elemdataadr[0]: m.flex_elemdataadr[0] + 3 * en].reshape(en, 3)
    W = rig.verts(0)
    A, B, C = W[ed[:, 0]], W[ed[:, 1]], W[ed[:, 2]]
    out = {}
    for fi, g in ((1, "fmaj"), (2, "fmin")):
        V = rig.verts(fi)
        keep = np.array([i for i in range(len(V)) if i not in skip[g]])
        dmin = np.inf
        for s in range(0, len(keep), 80):
            dmin = min(dmin, _point_tri_dist(V[keep[s:s + 80]], A, B, C).min())
        rf = cfg["carton"]["flap_thickness"] / 2
        out[g] = float(dmin - rf - cfg["carton"]["radius"])
    return out


def flap_stack_gap(rig):
    """Vertical distance between the major flap and the minor flap beneath it (m, median over the major-flap vertices that lie
    above a minor-flap triangle; the minor surface is interpolated barycentrically)."""
    if rig.model.nflex < 3:
        return None
    Vm, Vn = rig.verts(1), rig.verts(2)
    en = int(rig.model.flex_elemnum[2])
    tri = rig.model.flex_elem[rig.model.flex_elemdataadr[2]: rig.model.flex_elemdataadr[2] + 3 * en].reshape(en, 3)
    A, B, C = Vn[tri[:, 0]], Vn[tri[:, 1]], Vn[tri[:, 2]]
    gaps = []
    for v in Vm:
        d0 = (B[:, 1] - C[:, 1]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 1] - C[:, 1])
        d0 = np.where(np.abs(d0) < 1e-12, 1e-12, d0)
        l1 = ((B[:, 1] - C[:, 1]) * (v[0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (v[1] - C[:, 1])) / d0
        l2 = ((C[:, 1] - A[:, 1]) * (v[0] - C[:, 0]) + (A[:, 0] - C[:, 0]) * (v[1] - C[:, 1])) / d0
        l3 = 1 - l1 - l2
        ok = np.where((l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9))[0]
        if len(ok):
            j = ok[0]
            gaps.append(v[2] - (l1[j] * A[j, 2] + l2[j] * B[j, 2] + l3[j] * C[j, 2]))
    return float(np.median(gaps)) if gaps else None


def rest_report(rig, T=1.0):
    """After settling: contact forces between panels (flap-wall pairs must be ~0, flap-flap = flap weight) and drift."""
    m, d = rig.model, rig.data
    x0 = np.vstack([rig.verts(f) for f in range(m.nflex)]).copy()
    cf = np.zeros(6)
    out = {"flap_wall_n": 0, "flap_wall_force_max": 0.0, "flap_flap_n": 0, "flap_flap_force_sum": 0.0}
    for _ in range(int(T / rig.dt)):
        rig.step(0.0)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.flex[0] < 0 or c.flex[1] < 0:
            continue
        mujoco.mj_contactForce(m, d, i, cf)
        if {int(c.flex[0]), int(c.flex[1])} & {1, 2} and ({int(c.flex[0]), int(c.flex[1])} & {0, 3}):
            out["flap_wall_n"] += 1
            out["flap_wall_force_max"] = max(out["flap_wall_force_max"], float(cf[0]))
        else:
            out["flap_flap_n"] += 1
            out["flap_flap_force_sum"] += float(cf[0])
    out["drift_mm_over_T"] = float(np.abs(np.vstack([rig.verts(f) for f in range(m.nflex)]) - x0).max() * 1e3)
    out["max_vertex_speed_mm_s"] = float(np.abs(d.qvel).max() * 1e3)
    return out


class FlapRef:
    """Opening angle of one flap (0 = closed flat, 90 = vertical, 180 = horizontal outward, 270 = hanging down outside)."""

    def __init__(self, rig, info, which):
        n = len(info["roots"][which]) // 2
        if which == "fmaj":                 # y+ flap (FYP) and y- flap (FYM)
            self.sets = {"+": (info["flap_free_edge"], info["roots"]["fmaj"][n:], 1, np.array([0, 1.0, 0])),
                         "-": (info["flap_free_edge_m"], info["roots"]["fmaj"][:n], 1, np.array([0, -1.0, 0]))}
        else:                               # x+ flap (FXP) and x- flap (FXM)
            self.sets = {"+": (info["minor_free_edge"], info["roots"]["fmin"][n:], 2, np.array([1.0, 0, 0])),
                         "-": (info["minor_free_edge_m"], info["roots"]["fmin"][:n], 2, np.array([-1.0, 0, 0]))}
        self.rig, self.which = rig, which
        self.bids = {k: [mujoco.mj_name2id(rig.model, mujoco.mjtObj.mjOBJ_BODY, f"{which}_{i}") for i in v[0]]
                     for k, v in self.sets.items()}

    def angle(self, side="+"):
        ids, roots, fi, out = self.sets[side]
        V = self.rig.verts(fi)
        v = V[ids].mean(0) - V[roots].mean(0)
        th = np.degrees(np.arctan2(v[2], -(v @ out)))
        return th + 360 if th < -20 else th

    def push(self, side, force):
        """Tangential (torque-like) force on the flap free edge, in the opening direction."""
        ids, roots, fi, out = self.sets[side]
        th = np.radians(self.angle(side))
        f = force * (out * np.sin(th) + np.array([0, 0, 1.0]) * np.cos(th)) / len(ids)
        for b in self.bids[side]:
            self.rig.data.xfrc_applied[b, :3] = f

    def release(self, side):
        for b in self.bids[side]:
            self.rig.data.xfrc_applied[b, :3] = 0


def open_flaps(cfg, force=1.0, t_push=3.0, t_total=6.0, majors_first=True, hook=None):
    """Untaped box: open both major flaps with a tangential edge force, release, let them hang; then the minor flaps.
    Returns final opening angles, penetration numbers. hook(rig, t) is called every step (used for rendering)."""
    rig = Rig(cfg, "flap")
    _, info = cm.panel_mesh(cfg)
    maj, mnr = FlapRef(rig, info, "fmaj"), FlapRef(rig, info, "fmin")
    for _ in range(int(1.0 / rig.dt)):
        rig.step(0.0)
    res = {"start": {"maj+": maj.angle("+"), "maj-": maj.angle("-"), "min+": mnr.angle("+"), "min-": mnr.angle("-")}}
    clr = {"fmaj": 1e9, "fmin": 1e9}
    stages = [(maj, ["+", "-"]), (mnr, ["+", "-"])] if majors_first else [(mnr, ["+", "-"])]
    t0 = 0.0
    for ref, sides in stages:
        n = int(t_total / rig.dt)
        for i in range(n):
            t = i * rig.dt
            for s in sides:
                if t < t_push:
                    ref.push(s, force * min(1.0, t / 0.3))
                else:
                    ref.release(s)
            rig.step(0.0)
            rig.contact_force()
            if hook:
                hook(rig, t0 + t)
            if i % 25 == 0:
                c = flap_clearances(rig)
                clr = {k: min(clr[k], c[k]) for k in clr}
        t0 += t_total
    res["final"] = {"maj+": maj.angle("+"), "maj-": maj.angle("-"), "min+": mnr.angle("+"), "min-": mnr.angle("-")}
    res["flap_wall_clearance_min_m"] = clr
    res["final_clearance_m"] = flap_clearances(rig)
    res["min_flap_contact_dist_m"] = rig.min_flap_dist
    res["com_shift_mm"] = (rig.verts(0).mean(0) * 1e3).tolist()
    res["rig"] = rig
    return res


def _flap_info(rig, info, which, side="+"):
    """(free-edge ids, root ids, flap flex id, outward unit vector, all flap vertex ids)."""
    ref = FlapRef(rig, info, which)
    ids, roots, fi, out = ref.sets[side]
    return ref, ids, roots, fi, out, info["flap_vertices"][f"{which}{side}"]


def _pull(rig, ref, info, which, side, rate_deg_s, kp, kd, t_max, log=None, other_hold=None, angle_stop=262.0):
    """Quasi-static pull: a force on the free edge, always perpendicular to the flap (tangential, in the opening direction), driven by
    a slow angle ramp (rate deg/s) through a PD law. The force needed IS the logged quantity; at 30 deg/s with this damping the
    inertial part is negligible. Returns arrays (t, angle_deg, F, M_app, M_gravity_open, M_crease)."""
    m, d, dt = rig.model, rig.data, rig.dt
    _, ids, roots, fi, out, allv = _flap_info(rig, info, which, side)
    bidsall = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{which}_{i}") for i in allv]
    masses = m.body_mass[bidsall]
    rows = []
    th_prev = ref.angle(side)
    n = int(t_max / dt)
    for i in range(n):
        t = i * dt
        th = ref.angle(side)
        w = np.radians((th - th_prev) / dt)
        th_prev = th
        th_des = min(rate_deg_s * t, angle_stop)             # stop short of the wall (a pull into the wall would only measure the wall)
        err = np.radians(th_des - th)
        F = max(0.0, kp * err - kd * w) if t > 0.0 else 0.0
        ref.push(side, F)
        rig.step(0.0)
        rig.contact_force()
        if i % 4 == 0:
            V = rig.verts(fi)
            rootp = V[roots].mean(0)
            rho = np.linalg.norm(V[ids].mean(0) - rootp)
            s = (V[allv] - rootp) @ out                      # outward horizontal offset of every flap vertex
            Mg = float((masses * 9.81 * s).sum())            # gravity moment in the opening direction
            Mapp = F * rho
            rows.append((t, th, F, Mapp, Mg, Mapp + Mg))
        if t > angle_stop / rate_deg_s + 2.0 or th > angle_stop + 4.0:
            break
    ref.release(side)
    return np.array(rows)


def _smooth(arr, win=24):
    """Moving average (win samples = 0.4 s) of force and moments; the PD-driven pull chatters at the flap's flexural modes."""
    out = arr.copy()
    k = np.ones(win) / win
    for c in (2, 3, 5):
        out[:, c] = np.convolve(np.pad(arr[:, c], (win // 2, win - 1 - win // 2), mode="edge"), k, mode="valid")
    return out


def flap_open(cfg, outdir=None, rate=30.0, kp=20.0, kd=4.0, stages=("fmaj", "fmin"), angle_stop=262.0):
    """Untaped box. Pull the centre of the free edge of one major flap (perpendicular to the flap) from closed to fully open
    (~270 deg); then the same for a minor flap after both major flaps have been opened (and released, they hang on the walls).
    Logs force at the edge and crease moment vs fold angle."""
    assert cfg.get("taped", True) is False, "flap_open is an untaped scenario"
    rig = Rig(cfg, "flap")
    _, info = cm.panel_mesh(cfg)
    maj, mnr = FlapRef(rig, info, "fmaj"), FlapRef(rig, info, "fmin")
    for _ in range(int(1.0 / rig.dt)):
        rig.step(0.0)
    out = {}
    out["fmaj"] = _pull(rig, maj, info, "fmaj", "+", rate, kp, kd, 14.0, angle_stop=angle_stop)
    by_stage = {"fmaj+": rig.min_flap_dist}
    if "fmin" in stages:
        for _ in range(int(2.0 / rig.dt)):                      # let it settle where the plastic crease holds it
            rig.step(0.0)
        # open the other major flap too, so the minor flap is free (the first one stays against its wall)
        _pull(rig, maj, info, "fmaj", "-", rate, kp, kd, 14.0, angle_stop=angle_stop)
        by_stage["fmaj-"] = rig.min_flap_dist
        for _ in range(int(2.0 / rig.dt)):
            rig.step(0.0)
        out["fmin"] = _pull(rig, mnr, info, "fmin", "+", rate, kp, kd, 14.0, angle_stop=angle_stop)
        by_stage["fmin+"] = rig.min_flap_dist
    raw = out
    out = {k: _smooth(v) for k, v in raw.items()}
    res = {}
    for k, arr in out.items():
        j = int(np.argmax(arr[:, 2]))
        res[k] = dict(peak_force_N=float(arr[j, 2]), angle_at_peak_deg=float(arr[j, 1]), peak_crease_moment_Nm=float(arr[:, 5].max()), raw_peak_force_N=float(raw[k][:, 2].max()),
                      final_angle_deg=float(arr[-1, 1]), mean_force_N=float(arr[:, 2].mean()))
    res["clearance"] = flap_clearances(rig)
    res["min_flap_contact_dist_m"] = rig.min_flap_dist
    res["min_flap_contact_dist_running_by_stage_m"] = by_stage      # running minimum after each pull (fmaj+, fmaj-, fmin+)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for k, arr in out.items():
            with open(os.path.join(outdir, f"flap_open_{k}.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["time_s", "fold_angle_deg", "edge_force_N", "applied_moment_Nm", "gravity_moment_opening_Nm", "crease_moment_Nm"])
                w.writerows(arr.tolist())
            np.savetxt(os.path.join(outdir, f"flap_open_{k}_raw.csv"), raw[k], delimiter=",", header="time_s,fold_angle_deg,edge_force_N,applied_moment_Nm,gravity_moment_opening_Nm,crease_moment_Nm")
            ax[0].plot(arr[:, 1], arr[:, 2], label=f"{'major' if k == 'fmaj' else 'minor'} flap (0.4 s moving average)")
            ax[1].plot(arr[:, 1], arr[:, 5], label=f"{'major' if k == 'fmaj' else 'minor'} flap (0.4 s moving average)")
        ax[0].set_ylabel("edge force, perpendicular to flap [N]")
        ax[1].set_ylabel("crease moment (resisting) [N*m]")
        for a in ax:
            a.set_xlabel("fold angle from closed [deg] (90 = vertical, 270 = hanging on the wall)")
            a.grid(alpha=.3)
            a.legend()
        fig.suptitle("untaped flap opening, quasi-static pull at the free-edge centre")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "flap_open.png"), dpi=120)
        plt.close(fig)
    return res


def dent_sweep(cfg, depths, outdir=None, speed=0.03):
    """Side pushes to several probe depths (fresh carton each); residual dent vs peak force.
    Returns rows and the interpolated force at which the residual first exceeds 0.5 mm."""
    rows = []
    for dep in depths:
        c = __import__("copy").deepcopy(cfg)
        c["push"].update(indentation=dep, speed=speed, hold=0.1, settle_final=0.8)
        r = run_scenario(c, "side", None, quiet=True)
        rows.append((dep, r["peak_contact_force"], r["wall_deflection_peak"], r["residual_dent"]))
        print(f"  depth {dep*1e3:5.1f} mm: peak {r['peak_contact_force']:7.1f} N  wall defl {r['wall_deflection_peak']*1e3:6.2f} mm"
              f"  residual {r['residual_dent']*1e3:6.2f} mm", flush=True)
    onset = float("nan")
    for (d0, f0, _, r0), (d1, f1, _, r1) in zip(rows[:-1], rows[1:]):
        if r0 <= 5e-4 < r1:
            onset = f0 + (f1 - f0) * (5e-4 - r0) / (r1 - r0)
            break
    else:
        if rows and rows[0][3] > 5e-4:
            onset = rows[0][1]
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "dent_sweep.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["probe_depth_m", "peak_force_N", "peak_wall_deflection_m", "residual_dent_m"])
            w.writerows(rows)
    return rows, onset


def top_face(rig):
    """World-frame top-face vertex ids (weight scenario) and straightedge helpers."""
    x = rig.x_init
    sel = np.where(np.abs(x[:, 2] - x[:, 2].max()) < 1e-6)[0]
    return sel


def straightedge(rig, sel):
    """Depth of the face centre below straightedges laid across the panel edges: along x (390 mm) and across (short span).
    Returns (depth_long, depth_short, centre_z) in metres (positive = centre lower than the edges)."""
    x = rig.verts()
    xi = rig.x_init
    ctr = sel[(np.abs(xi[sel, 0]) < 1e-6) & (np.abs(xi[sel, 1]) < 1e-6)]
    zc = x[ctr, 2].mean()
    line_x = sel[np.abs(xi[sel, 1]) < 1e-6]
    ends = line_x[[np.argmin(xi[line_x, 0]), np.argmax(xi[line_x, 0])]]
    d_long = x[ends, 2].mean() - zc
    line_y = sel[np.abs(xi[sel, 0]) < 1e-6]
    ends = line_y[[np.argmin(xi[line_y, 1]), np.argmax(xi[line_y, 1])]]
    d_short = x[ends, 2].mean() - zc
    return d_long, d_short, zc


def run_weight(cfg, outdir=None):
    """Box lying on its side (390 mm face up), 20 mm cap in the face centre, dead loads in steps; after each load the
    load is removed and the residual measured. Cumulative (same carton through the whole sequence)."""
    wc = cfg["weight"]
    rig = Rig(cfg, "weight")
    m, d, dt = rig.model, rig.data, rig.dt
    sel = top_face(rig)

    def settle(T, force_fn=None):
        n = int(round(T / dt))
        for i in range(n):
            if force_fn:
                d.qfrc_applied[rig.dadr] = force_fn(i * dt)
            rig.step(0.0)

    def mean_depth(T=0.2):
        acc = []
        for _ in range(int(T / dt)):
            rig.step(0.0)
            acc.append(straightedge(rig, sel))
        return np.mean(acc, axis=0)

    t0 = time.perf_counter()
    d.qfrc_applied[rig.dadr] = 0.0
    settle(cfg["push"]["settle_initial"])
    base = mean_depth()
    # bring the cap down to contact with a tiny force so the zero-load reference includes the cap
    rows, series = [], []
    for kg in wc["loads_kg"]:
        F = kg * 9.81
        ramp = wc["ramp"]
        settle(ramp, lambda t: F * min(1.0, t / ramp))
        d.qfrc_applied[rig.dadr] = F
        settle(wc["settle"] - 0.2, lambda t: F)
        acc = []
        for _ in range(int(0.2 / dt)):
            d.qfrc_applied[rig.dadr] = F
            rig.step(0.0)
            acc.append(straightedge(rig, sel))
        loaded = np.mean(acc, axis=0)
        q_loaded = d.qpos[rig.qadr]
        settle(ramp, lambda t: F * max(0.0, 1.0 - t / ramp))
        d.qfrc_applied[rig.dadr] = 0.0
        settle(wc["settle"])
        resid = mean_depth()
        rows.append(dict(load_kg=kg, load_N=F,
                         depth_long_loaded_mm=(loaded[0] - base[0]) * 1e3, depth_short_loaded_mm=(loaded[1] - base[1]) * 1e3,
                         centre_drop_loaded_mm=(base[2] - loaded[2]) * 1e3,
                         residual_long_mm=(resid[0] - base[0]) * 1e3, residual_short_mm=(resid[1] - base[1]) * 1e3,
                         residual_centre_mm=(base[2] - resid[2]) * 1e3, cap_travel_mm=q_loaded * 1e3))
        if not np.isfinite(d.qpos).all():
            raise RuntimeError("NaN in weight test")
    wall = time.perf_counter() - t0
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "weight.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.plot([r["load_N"] for r in rows], [r["centre_drop_loaded_mm"] for r in rows], "bo-", label="centre drop under load")
        ax.plot([r["load_N"] for r in rows], [r["residual_centre_mm"] for r in rows], "rs-", label="residual after unload")
        ax.set_xlabel("dead load [N]")
        ax.set_ylabel("centre drop [mm]")
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "weight.png"), dpi=120)
        plt.close(fig)
    return rows, dict(wall_time_s=wall, sim_time_s=d.time, rt_factor=d.time / wall)


def flap_test(cfg, force=5.0, T=1.0, which="fmaj"):
    """Panels model: lift the free edge of one flap (`fmaj` = major flap on the y=+W/2 wall) with `force` (N, total).
    Returns dict: edge rise (m), min flap-flap contact distance (m), flap-wall clearances (m)."""
    rig = Rig(cfg, "flap")
    m, d, dt = rig.model, rig.data, rig.dt
    _, info = cm.panel_mesh(cfg)
    fi = 1 if which == "fmaj" else 2
    ids = info["flap_free_edge"] if which == "fmaj" else info["minor_free_edge"]
    bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{which}_{i}") for i in ids]
    for _ in range(int(1.0 / dt)):
        rig.step(0.0)
        rig.contact_force()
    z0 = rig.verts(fi)[ids, 2].mean()
    zw0 = rig.verts(0)[:, 2].mean()
    clr_min = {"fmaj": 1e9, "fmin": 1e9}
    for i in range(int(T / dt)):
        for b in bids:
            d.xfrc_applied[b, 2] = force / len(bids) * min(1.0, i * dt / 0.3)
        rig.step(0.0)
        rig.contact_force()
        if i % 25 == 0:
            c = flap_clearances(rig)
            for k in clr_min:
                clr_min[k] = min(clr_min[k], c[k])
    z1 = rig.verts(fi)[ids, 2].mean()
    rise_rel = (z1 - rig.verts(0)[:, 2].mean()) - (z0 - zw0)         # flap edge rise relative to the box (a force above the box weight lifts the box)
    return dict(rise=z1 - z0, rise_rel=rise_rel, min_flap_contact_dist=rig.min_flap_dist, flap_wall_clearance=clr_min,
                stack_gap=flap_stack_gap(rig))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--scenarios", nargs="+", default=["side", "top"])
    ap.add_argument("--indentation", type=float, default=None, help="m")
    ap.add_argument("--speed", type=float, default=None, help="m/s")
    ap.add_argument("--spacing", type=float, default=None, help="mesh spacing m")
    ap.add_argument("--timestep", type=float, default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--model", choices=["shell", "panels"], default=None)
    ap.add_argument("--untaped", action="store_true", help="panels model: top flaps free to swing open")
    ap.add_argument("--dent-sweep", nargs="*", type=float, default=None, metavar="DEPTH_MM",
                    help="side pushes to these probe depths (mm); default 4 6 8 10 12 15")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    ov = {}
    if a.indentation: ov["push.indentation"] = a.indentation
    if a.speed: ov["push.speed"] = a.speed
    if a.spacing: ov["carton.target_spacing"] = a.spacing
    if a.timestep: ov["sim.timestep"] = a.timestep
    if a.model: ov["model"] = a.model
    if a.untaped: ov["taped"] = False
    cfg = cm.load_config(a.config, ov)
    outdir = a.outdir or os.path.join("/media/farhan/My Passport/igus_nvidia/carton_sim_runs", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(outdir, exist_ok=True)
    cm.set_log_dir(outdir)
    import yaml
    with open(os.path.join(outdir, "config_used.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    if a.dent_sweep is not None:
        depths = [x * 1e-3 for x in (a.dent_sweep or [4, 6, 8, 10, 12, 15])]
        rows, onset = dent_sweep(cfg, depths, outdir)
        print(f"force where the residual dent first exceeds 0.5 mm: {onset:.1f} N")
        return
    for sc in a.scenarios:
        if sc == "flap_open":
            cfg["taped"] = False
            print("== scenario flap_open (untaped, quasi-static pull) ==", flush=True)
            r = flap_open(cfg, outdir)
            for k in ("fmaj", "fmin"):
                print(f"  {k}: peak edge force {r[k]['peak_force_N']:.3f} N at {r[k]['angle_at_peak_deg']:.0f} deg, peak crease moment "
                      f"{r[k]['peak_crease_moment_Nm']:.4f} N*m, final angle {r[k]['final_angle_deg']:.1f} deg")
            print("  flap-wall clearance after:", {k: round(v * 1e3, 2) for k, v in r['clearance'].items()}, "mm, flap-flap", round(r['min_flap_contact_dist_m'] * 1e3, 2), "mm")
            import json
            with open(os.path.join(outdir, "flap_open_summary.json"), "w") as f:
                json.dump(r, f, indent=2)
            continue
        if sc == "weight":
            print(f"== scenario weight (model={cfg['model']}) ==", flush=True)
            rows, st = run_weight(cfg, outdir)
            print("  load_kg  load_N  centre_drop_loaded  depth_vs_straightedge(long/short)  residual(long/short)  [mm]")
            for r in rows:
                print(f"  {r['load_kg']:6.1f} {r['load_N']:7.1f} {r['centre_drop_loaded_mm']:12.2f} {r['depth_long_loaded_mm']:14.2f}/{r['depth_short_loaded_mm']:<8.2f}"
                      f" {r['residual_long_mm']:12.2f}/{r['residual_short_mm']:<8.2f}")
            print(f"  wall {st['wall_time_s']:.1f} s for {st['sim_time_s']:.1f} s sim -> real-time factor {st['rt_factor']:.3f}")
            continue
        print(f"== scenario {sc} (dt={cfg['sim']['timestep']}, spacing={cfg['carton']['target_spacing']}) ==", flush=True)
        r = run_scenario(cfg, sc, outdir, video=a.video, verbose_every=int(0.5 / cfg["sim"]["timestep"]))
        print(f"  peak force {r['peak_contact_force']:.2f} N | force at end of load {r['force_at_end_of_load']:.2f} N "
              f"at wall deflection {r['wall_deflection_at_end_of_load']*1e3:.2f} mm (probe travel {r['probe_travel_at_end_of_load_mm']:.1f} mm)")
        print(f"  stiffness N/mm: elastic (0.2-0.8 mm) {r['stiffness_elastic_0p2_0p8mm_N_per_mm']:.2f} | initial (<2 mm) {r['stiffness_initial_N_per_mm']:.2f} | secant {r['stiffness_secant_N_per_mm']:.2f} | 30-100% fit "
              f"{r['stiffness_fit_30_100_N_per_mm']:.2f} | force at wall defl 10 mm {r['force_at_wall_defl_10mm']:.1f} N, 20 mm {r['force_at_wall_defl_20mm']:.1f} N")
        print(f"  residual dent {r['residual_dent']*1e3:.2f} mm ({100*r['residual_dent_vs_max']:.0f}% of peak deflection "
              f"{r['wall_deflection_peak']*1e3:.2f} mm) | com shift mm {np.round(r['carton_com_shift_mm'],2)}")
        if r["flap_wall_clearance_min_m"]:
            print(f"  flaps: min flap-flap contact dist {r['min_flap_flap_contact_dist_m']*1e3:.2f} mm, min flap-wall/bottom skin clearance "
                  f"{min(r['flap_wall_clearance_min_m'].values())*1e3:.2f} mm, settled stack gap {r['flap_stack_gap_after_settle_m']*1e3:.2f} mm")
        if r["rest_contacts"]:
            rc = r["rest_contacts"]
            print(f"  at rest: flap-wall contacts {rc['flap_wall_n']} (max {rc['flap_wall_force_max']:.3f} N), flap-flap {rc['flap_flap_n']} "
                  f"(sum {rc['flap_flap_force_sum']:.3f} N), drift {rc['drift_mm_over_T']:.1e} mm/0.5 s")
        if r["probe_tunnelled_through_wall"]:
            print("  WARNING: probe pierced the shell skin during loading (contact lost); only the pre-pierce part is valid")
        print(f"  wall {r['wall_time_s']:.1f} s for {r['sim_time_s']:.2f} s sim -> real-time factor {r['rt_factor']:.3f}")
        import json
        with open(os.path.join(outdir, f"{sc}_summary.json"), "w") as f:
            json.dump(r, f, indent=2)
    print("outputs:", outdir)


if __name__ == "__main__":
    main()
