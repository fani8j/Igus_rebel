#!/usr/bin/env python3
"""Replay a recorded lid-open episode (steps.jsonl joints of arm_right at ~15 Hz + meta.json box pose / size) on the MuJoCo arm + deformable carton.

    MUJOCO_GL=egl nice -n 19 python replay_episode.py --episode <.../episodes_real/real_0001> --crush off --outdir runs/real_0001_off [--video]

Per log step (1/15 s) it writes replay.csv: joint targets vs actual, every flap's opening angle (lid_common convention: 0 closed, 90 vertical,
180 flat outward), arm and gripper -> carton contact force (sum / max of the normal forces of that instant; peak over the interval in *_pk),
penetration of arm/gripper geoms into the carton (contact based, mm) and the geometric clearance of the gripper hulls to the board mid-surface,
carton displacement, the TCP in the Body frame. summary.json has the headline numbers. Success = LidFront final opening > 90 deg and no tunnelling.

Setups (config/episode_setups.yaml): the CLI defaults to the file's `default` setup (round 6: r6_lehf20_443; the round-5 setup r5_lehf10 is box (0.009, -0.6135, 90), lift -0.11, fixture hold, flap_gap 12 mm, LidFront edge +3 mm, 10-26 episodes);
`--setup legacy` = the pre-round-5 behaviour. The python API run_replay(...) WITHOUT setup= stays legacy (setup=None). `--compare-video` adds real_vs_sim_<episode>.mp4.
"""
import argparse
import csv
import json
import os
import sys
import time

import mujoco
import numpy as np

import arm_model as am
import carton_model as cm

SETUPS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "episode_setups.yaml")

SUCCESS_DEG = 90.0
UNDER_N = 0.5          # N: upward force of the prong on LidFront above which the prong counts as being UNDER the flap (supporting / lifting it)
LOG_DT = 1.0 / 15.0


def load_setups(path=None):
    """config/episode_setups.yaml -> (default setup name, {name: {description, box_pose or None, overrides}})."""
    import yaml
    with open(path or SETUPS_FILE) as f:
        y = yaml.safe_load(f)
    return y["default"], y["setups"]


def resolve_setup(name, path=None):
    """(box_pose list or None, overrides dict) of the named setup; name None = no setup (legacy)."""
    if name is None:
        return None, {}
    _, setups = load_setups(path)
    if name not in setups:
        raise KeyError(f"unknown setup {name!r}; available: {sorted(setups)}")
    st = setups[name]
    bp = st.get("box_pose")
    return (list(bp) if bp not in (None, "meta") else None), dict(st.get("overrides") or {})


SETUP_DEFAULTS = dict(box_pose=None, box_size=None, start_open=None, target_flap="LidFront", head_camera=None, wrist_camera=None, overrides={}, description="")


def resolve_setup_spec(name, path=None):
    """Full spec of a named setup (round 6): box_pose (None / 'meta' = the episode's meta.json pose, else [x, y, yaw_deg]), box_size (None = meta.json box_size, else {length, width,
    height}), start_open (None = the legacy behaviour: the episode must start closed; 'round_history' = the flaps the earlier episodes of the same recording round opened, see
    `physical_start_open`; or a dict {lid: deg}), target_flap ('LidFront' | 'meta' = meta.json `flap`), head_camera / wrist_camera (fitted cameras, see cam spec in the YAML),
    overrides (dotted config overrides). Name None = no setup (all defaults)."""
    spec = {k: (dict(v) if isinstance(v, dict) else v) for k, v in SETUP_DEFAULTS.items()}
    if name is None:
        return spec
    _, setups = load_setups(path)
    if name not in setups:
        raise KeyError(f"unknown setup {name!r}; available: {sorted(setups)}")
    spec.update(setups[name])
    if spec["box_pose"] == "meta":
        spec["box_pose"] = None
    spec["overrides"] = dict(spec.get("overrides") or {})
    return spec


def physical_start_open(ep_dir, meta=None):
    """Flaps that are PHYSICALLY open when a real episode starts, with 180 deg (flat outward): the flaps opened by the earlier episodes of the same recording round (same
    directory, lower index, same box_pose, i.e. the same box placement; the round's episodes are consecutive). meta.json `start_open` is NOT used: for the real episodes it is
    the simulation convention (LidBack episodes list LidFront open although LidFront is opened second), and the head images show the box taped shut at the start of a round.
    A round of one episode (episodes_3cams_*: start_pose 'transition', one flap per round) starts with LidBack open (ASSUMED from the head images: the far flap LidFront
    closed with the old tape seam, the near flap LidBack folded down, the side flaps closed)."""
    ep_dir = os.path.normpath(ep_dir)
    meta = meta or json.load(open(os.path.join(ep_dir, "meta.json")))
    parent, tail = os.path.dirname(ep_dir), os.path.basename(ep_dir).split("_")[-1]
    n = int(tail) if tail.isdigit() else 0              # an episode copy not named real_NNNN has no round history
    opened, k = [], n - 1
    while k >= 0:
        mp = os.path.join(parent, f"real_{k:04d}", "meta.json")
        if not os.path.exists(mp):
            break
        m2 = json.load(open(mp))
        if m2.get("box_pose") != meta.get("box_pose"):
            break
        opened.append(m2["flap"])
        k -= 1
    if not opened and meta.get("start_pose") == "transition" and meta["flap"] == "LidFront":
        opened = ["LidBack"]
    return {f: 180.0 for f in opened if f != meta["flap"]}


def pick_camera(groups, meta):
    """The camera-fit group of a setup whose `until` (ISO date, exclusive) is later than the episode's created_at; the last group has no `until`."""
    for g in groups or []:
        if "until" not in g or meta.get("created_at", "9999") < g["until"]:
            return g
    return None


def load_episode(ep_dir):
    with open(os.path.join(ep_dir, "meta.json")) as f:
        meta = json.load(f)
    t, q = [], []
    with open(os.path.join(ep_dir, "steps.jsonl")) as f:
        for line in f:
            s = json.loads(line)
            t.append(s["t"])
            q.append([s["joints"][j] for j in am.JOINT_NAMES])
    t, q = np.array(t, float), np.array(q, float)
    keep = np.r_[True, np.diff(t) > 1e-6]                    # strictly increasing time
    return meta, t[keep], q[keep]


class Reference:
    """Linear interpolation of the recorded joints; the velocity (for the drive's feed-forward) is a central difference over +-0.1 s of that
    interpolant (the recorded joints repeat values between controller updates, so a raw slope is a staircase)."""

    def __init__(self, t, q, vel_window=0.1):
        self.t, self.q, self.h = t, q, vel_window
        self.T = float(t[-1])

    def pos(self, tt):
        tt = min(max(tt, self.t[0]), self.T)
        return np.array([np.interp(tt, self.t, self.q[:, i]) for i in range(6)])

    def vel(self, tt):
        a, b = max(tt - self.h, self.t[0]), min(tt + self.h, self.T)
        return (self.pos(b) - self.pos(a)) / max(b - a, 1e-9)


class ContactLog:
    """Reads the arm <-> carton / table contacts of the current step (numpy over d.contact)."""

    def __init__(self, sc):
        self.sc = sc
        self.cf = np.zeros(6)
        m = sc.model
        self.arm_mask = np.zeros(m.ngeom + 1, bool)
        self.arm_mask[sc.arm_geoms] = True
        self.grip_mask = np.zeros(m.ngeom + 1, bool)
        if len(sc.gripper_geoms):
            self.grip_mask[sc.gripper_geoms] = True
        self.flex_ok = np.zeros(m.nflex + 1, bool)
        for f in sc.carton_flexes:
            self.flex_ok[f] = True
        # board bookkeeping (round 5): which board (LidFront / LidBack / LidRight / LidLeft / wall) a flex element / vertex belongs to, which geoms are the prong (fingers + jaws)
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
        self.gname = {g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "") for g in range(m.ngeom)}
        self.prong_mask = np.zeros(m.ngeom + 1, bool)
        for g, n in self.gname.items():
            if ("finger" in n or "_jaw" in n) and m.geom_contype[g] != 0:
                self.prong_mask[g] = True
        self.detail = False
        self.rows = []
        self.R_body = sc.R_body

    def board_of(self, flex, elem, vert):
        name = self.flex_name.get(int(flex))
        if name == "carton":
            return "wall"
        if name not in self.vert_flap:
            return name or "?"
        if elem >= 0:
            vs = self.elem[int(flex)][int(elem)]
        else:
            vs = [vert]
        lids = [self.vert_flap[name].get(int(v)) for v in vs]
        return max(set(lids), key=lids.count) or name

    def read(self):
        sc = self.sc
        d, m = sc.data, sc.model
        n = d.ncon
        r = dict(sum=0.0, max=0.0, gsum=0.0, gmax=0.0, pen=0.0, gpen=0.0, n=0, table_f=0.0, psum=0.0, pf_front=0.0, pf_front_up=0.0, pf_back=0.0, pf_back_up=0.0, pf_other=0.0,
                 ffing=0.0, det=[])
        if n == 0:
            return r
        g = d.contact.geom[:n]
        fl = d.contact.flex[:n]
        a0, a1 = self.arm_mask[g[:, 0]], self.arm_mask[g[:, 1]]
        involved = np.nonzero(a0 | a1)[0]
        for i in involved:
            other_geom = g[i, 1] if a0[i] else g[i, 0]
            other_flex = fl[i, 1] if a0[i] else fl[i, 0]
            mujoco.mj_contactForce(m, d, int(i), self.cf)
            fn = float(self.cf[0])
            if other_geom == sc.table_geom:
                r["table_f"] += fn
                continue
            if other_flex < 0 or not self.flex_ok[other_flex]:
                continue
            armgeom = g[i, 0] if a0[i] else g[i, 1]
            pen = max(-float(d.contact.dist[i]), 0.0)
            r["sum"] += fn
            r["max"] = max(r["max"], fn)
            r["n"] += 1
            r["pen"] = max(r["pen"], pen)
            if self.grip_mask[armgeom]:
                r["gsum"] += fn
                r["gmax"] = max(r["gmax"], fn)
                r["gpen"] = max(r["gpen"], pen)
            if self.detail or self.prong_mask[armgeom]:
                kf = 1 if a0[i] else 0
                board = self.board_of(other_flex, int(d.contact.elem[i, kf]), int(d.contact.vert[i, kf]))
                nrm = np.array(d.contact.frame[i, :3])                    # world normal, geom1 -> geom2
                fdir = (nrm if a0[i] else -nrm) @ self.R_body             # direction of the force ON the board, Body frame (z = world z)
                if self.prong_mask[armgeom]:
                    r["psum"] += fn
                    if board == "LidFront":
                        r["pf_front"] += fn
                        r["pf_front_up"] += fn * float(fdir[2])
                    elif board == "LidBack":
                        r["pf_back"] += fn
                        r["pf_back_up"] += fn * float(fdir[2])
                    else:
                        r["pf_other"] += fn
                if self.detail and fn > 0.2:
                    r["det"].append(dict(g=self.gname[int(armgeom)], board=board, f=round(fn, 2), n_body=[round(float(x), 3) for x in fdir], pen_mm=round(pen * 1e3, 2)))
        # finger <-> finger (closed gripper): the clamping force of the two finger pads
        for i in np.nonzero(self.prong_mask[g[:, 0]] & self.prong_mask[g[:, 1]])[0]:
            mujoco.mj_contactForce(m, d, int(i), self.cf)
            r["ffing"] += float(self.cf[0])
        if self.detail and r["det"]:
            r["det"] = sorted(r["det"], key=lambda x: -x["f"])[:14]
        return r


class Clearance:
    """Geometric tunnelling check: unsigned distance of the gripper hull vertices to the board mid-surface triangles minus the skin radius
    (negative = the hull is inside the skin; < -radius = it has crossed the mid-surface)."""

    def __init__(self, sc):
        from scipy.spatial import cKDTree
        self.sc, self.KD = sc, cKDTree
        m = sc.model
        self.hull = []
        for g in sc.gripper_geoms:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                self.hull.append((g, np.array(m.mesh_vert[a:a + n], float)))
        import push_test as pt
        self.tri_dist = pt._point_tri_dist
        self.groups = []
        for name in ("carton", "fmaj", "fmin"):
            f = sc.flex[name]
            ea, en = int(m.flex_elemadr[f]), int(m.flex_elemnum[f])
            elem = np.array(m.flex_elem[m.flex_elemdataadr[f]:m.flex_elemdataadr[f] + 3 * en]).reshape(en, 3)
            self.groups.append((name, f, elem, float(m.flex_radius[f])))

    def min_clearance(self):
        sc = self.sc
        d = sc.data
        P = np.vstack([d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T for g, V in self.hull])
        best = np.inf
        for name, f, elem, rad in self.groups:
            a, n = int(sc.model.flex_vertadr[f]), int(sc.model.flex_vertnum[f])
            X = d.flexvert_xpos[a:a + n]
            near = self.KD(X).query(P, distance_upper_bound=0.08)[0] < 0.08
            if not near.any():
                continue
            Pn = P[near]
            tri_c = X[elem].mean(1)
            tc = self.KD(tri_c)
            idx = np.unique(np.concatenate([np.array(x, int) for x in tc.query_ball_point(Pn, r=0.06)]))
            if len(idx) == 0:
                continue
            T = X[elem[idx]]
            dist = self.tri_dist(Pn, T[:, 0], T[:, 1], T[:, 2])
            best = min(best, float(dist.min()) - rad)
        return best


def carton_pose_change(sc, x0):
    """(dx, dy, dz, dyaw_deg) of the carton walls+bottom flex relative to its settled pose x0 (centroid shift and rotation about z, Kabsch)."""
    X = sc.verts("carton")
    c0, c1 = x0.mean(0), X.mean(0)
    H = (x0 - c0)[:, :2].T @ (X - c1)[:, :2]
    yaw = np.degrees(np.arctan2(H[1, 0] - H[0, 1], H[0, 0] + H[1, 1]))
    dc = c1 - c0
    return dc[0], dc[1], dc[2], yaw


def run_replay(ep_dir, outdir, crush=False, video=False, t_end=None, gripper=None, overrides=None, settle_s=1.5, final_hold_s=1.0,
               config_path=None, quiet=False, video_every=1, start_open=None, box_pose=None, calib_base=False, snap_steps=None, setup=None, snap_dir=None):
    """setup: name from config/episode_setups.yaml (box pose + overrides). setup=None (the python default) = the legacy behaviour (meta.json box pose,
    carton.yaml defaults), so existing scripts/tests are unchanged; only the CLI defaults to the file's `default` (r5_lehf10). Precedence: setup < explicit
    `overrides` / `box_pose` kwargs. snap_dir: where snap_*.png go (default outdir).
    box_pose: override the dataset's meta box_pose (x, y, yaw_deg); calib_base: move the arm base by the post-v3 right-base calibration
    (arm_model.calib_base_offset_world); snap_steps: step indices of steps.jsonl at which to save head + wrist camera renders (snap_*.png)."""
    os.makedirs(outdir, exist_ok=True)
    cm.set_log_dir(outdir)
    meta, t, q = load_episode(ep_dir)
    spec = resolve_setup_spec(setup)
    setup_bp, setup_ov = spec["box_pose"], spec["overrides"]
    box_size = dict(spec["box_size"]) if spec["box_size"] else {k: meta["box_size"][k] for k in ("length", "width", "height")}
    overrides = {**setup_ov, **(overrides or {})}
    target = meta["flap"] if spec["target_flap"] == "meta" else spec["target_flap"]
    if start_open is not None:
        so_src = "explicit"
    elif spec["start_open"] == "round_history":
        start_open, so_src = physical_start_open(ep_dir, meta), "round_history"
    elif isinstance(spec["start_open"], dict):
        start_open, so_src = dict(spec["start_open"]), "setup"
    else:
        so_src = "none"
    if target in (start_open or {}):
        start_open = {k: v for k, v in start_open.items() if k != target}
    if calib_base:
        overrides["arm.base_offset_world"] = [float(v) for v in am.calib_base_offset_world()]
    if box_pose is not None:
        box_pose, bp_src = list(box_pose), "explicit"
    elif setup_bp is not None:
        box_pose, bp_src = list(setup_bp), f"setup:{setup}"
    else:
        box_pose, bp_src = list(meta["box_pose"]), "meta.json"
    snap_dir = snap_dir or outdir
    os.makedirs(snap_dir, exist_ok=True)
    sc = am.build_arm_scene(box_pose, box_size, taped=False, crush=crush, overrides=overrides, gripper=gripper, config_path=config_path,
                            start_open=start_open)
    assert spec["start_open"] is not None or not meta.get("start_open"), "episode starts with open flaps: use a setup with start_open (r6_lehf20_443) or --start-open"
    head_cam = pick_camera((spec["head_camera"] or {}).get("groups"), meta)
    wrist_cam = pick_camera((spec["wrist_camera"] or {}).get("groups"), meta)
    ref = Reference(t, q)
    m, d, dt = sc.model, sc.data, sc.dt
    ac = sc.ac
    # drive gains from the joint-space inertia over 9 poses spread over this episode
    sc.tune_gains(q[np.linspace(0, len(q) - 1, 9).astype(int)])
    ratio = sc.kv / sc.kp
    hold = sc.jaw_hold()
    sc.set_arm_q(q[0])
    sc.set_jaws()
    mujoco.mj_forward(m, d)
    contacts, clear = ContactLog(sc), Clearance(sc)
    detail_log = []
    PK0 = dict(sum=0.0, max=0.0, gsum=0.0, gmax=0.0, psum=0.0, pf_front=0.0, pf_front_up=0.0, pf_back=0.0, pf_back_up=0.0, ffing=0.0)
    under_steps, t_under_first, under_peak, prong_peak, ffing_lo, ffing_hi = 0, None, 0.0, 0.0, 1e9, 0.0
    jgap_lo, jgap_hi = 1e9, -1e9
    jaw_q_adr = [m.jnt_qposadr[j] for j in sc.jaw_j]
    gap0 = float(am.load_tool_c(sc.gripper)["tip_mm"]["0"]["gap_mm"]) if sc.gripper in am.TOOLC_GRIPPERS else 0.0
    prong = None
    flap_names = list(am.FLAP_GROUP)
    tau_lim = np.array(ac["joint_force_limit"], float)
    # --- settle the carton (arm held at the first sample)
    t_wall0 = time.time()
    d.ctrl[sc.act_arm] = q[0]
    for _ in range(int(settle_s / dt)):
        mujoco.mj_step(m, d)
    wall_settle = time.time() - t_wall0
    x0 = sc.verts("carton").copy()
    flap0 = sc.flap_angles()
    if sc.gripper in am.TOOLC_GRIPPERS:
        mujoco.mj_forward(m, d)
        prong = am.prong_geometry(sc)
    renderer = None
    frames = []
    snaps = sorted(set(int(i) for i in (snap_steps or [])))
    snap_ptr = 0
    if video:
        renderer = mujoco.Renderer(m, 360, 640)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(m, cam)
        c = sc.placement["pos"]
        cam.lookat[:] = [c[0], c[1], sc.cfg["scene"]["table_top_z"] + 0.25]
        cam.distance, cam.azimuth, cam.elevation = 1.1, -35.0, -22.0
    cols = (["t"] + [f"q_tgt{i}" for i in range(1, 7)] + [f"q_act{i}" for i in range(1, 7)] + [f"flap_{n}" for n in flap_names] +
            ["f_arm_sum", "f_arm_max", "f_arm_sum_pk", "f_arm_max_pk", "f_grip_sum", "f_grip_max", "f_grip_sum_pk", "f_grip_max_pk", "n_contacts",
             "pen_arm_mm", "pen_grip_mm", "clear_grip_mm", "table_force", "carton_dx_mm", "carton_dy_mm", "carton_dz_mm", "carton_yaw_deg",
             "tcp_x", "tcp_y", "tcp_z", "tau_frac_max", "f_prong", "f_prong_front", "f_prong_front_up", "f_prong_back", "f_prong_back_up", "f_fingers", "jaw_gap_mm"])
    rows = []
    T_total = ref.T + final_hold_s if t_end is None else float(t_end)
    nstep = int(round(T_total / dt))
    next_log = 0.0
    err_sq, err_n, err_max = np.zeros(6), 0, np.zeros(6)
    free_err_max = np.zeros(6)
    pk = dict(PK0)
    int_pk = dict(PK0)
    pen_max = gpen_max = 0.0
    clear_min = np.inf
    table_max = 0.0
    sat_steps, tau_frac_peak = 0, 0.0
    nan = False
    ncon_hist = 0
    wall0 = time.time()
    for k in range(nstep):
        tt = k * dt
        qt = ref.pos(tt)
        qd = ref.vel(tt) if tt < ref.T else np.zeros(6)
        d.ctrl[sc.act_arm] = qt + ratio * qd
        mujoco.mj_step(m, d)
        qa = d.qpos[sc.qadr]
        e = qa - qt
        err_sq += e * e
        err_n += 1
        err_max = np.maximum(err_max, np.abs(e))
        r = contacts.read()
        for key in int_pk:
            int_pk[key] = max(int_pk[key], r[key])
            pk[key] = max(pk[key], r[key])
        if r["pf_front_up"] > UNDER_N:          # the prong pushes LidFront UP (= it is under the free edge / the flap rests on it)
            under_steps += 1
            t_under_first = tt if t_under_first is None else t_under_first
        under_peak = max(under_peak, r["pf_front_up"])
        if r["ffing"] > 0:
            ffing_lo, ffing_hi = min(ffing_lo, r["ffing"]), max(ffing_hi, r["ffing"])
        pen_max, gpen_max = max(pen_max, r["pen"]), max(gpen_max, r["gpen"])
        table_max = max(table_max, r["table_f"])
        if r["n"] == 0:
            free_err_max = np.maximum(free_err_max, np.abs(e))
        tau = d.actuator_force[sc.act_arm]
        frac = np.abs(tau) / tau_lim
        tau_frac_peak = max(tau_frac_peak, float(frac.max()))
        sat_steps += int(frac.max() > 0.999)
        while snap_ptr < len(snaps) and tt >= t[min(snaps[snap_ptr], len(t) - 1)] - 1e-9:
            import cam_utils
            from PIL import Image
            i = snaps[snap_ptr]
            mujoco.mj_forward(m, d)
            if head_cam:      # round 6: the fitted head camera, 640 x 480 like the recorded images
                Image.fromarray(cam_utils.head_view(m, d, T=np.array(head_cam["T_world_optical"]), W=640, H=480, hfov_deg=head_cam["hfov_deg"])).save(os.path.join(snap_dir, f"snap_{i:06d}_head.png"))
            else:
                Image.fromarray(cam_utils.head_view(m, d)).save(os.path.join(snap_dir, f"snap_{i:06d}_head.png"))
            p6_, R6_ = sc.link6_world()
            if wrist_cam:
                cw = cam_utils.wrist_cam_link6(wrist_cam["tilt_deg"], wrist_cam["z0_mm"], wrist_cam.get("roll_deg", 0.0), wrist_cam.get("dpitch_deg", 0.0), wrist_cam.get("dyaw_deg", 0.0))
                Image.fromarray(cam_utils.wrist_view_tool(m, d, p6_, R6_, cw, 640, 480, wrist_cam["hfov_deg"])).save(os.path.join(snap_dir, f"snap_{i:06d}_wrist.png"))
            else:
                Image.fromarray(cam_utils.wrist_view(m, d, p6_, R6_)).save(os.path.join(snap_dir, f"snap_{i:06d}_wrist.png"))
            snap_ptr += 1
        if tt >= next_log - 1e-9:
            if not np.isfinite(d.qpos).all():
                nan = True
                break
            cl = clear.min_clearance()
            clear_min = min(clear_min, cl)
            dx, dy, dz, dyaw = carton_pose_change(sc, x0)
            fa = sc.flap_angles()
            p6, R6 = sc.link6_world()
            tcp = sc.world_to_body(sc.tcp_world())
            jgap = (sum(float(d.qpos[a]) for a in jaw_q_adr) * 1e3 + gap0) if jaw_q_adr else float("nan")      # gap between the finger pads (mm) from the jaw joints
            contacts.detail = True
            rd = contacts.read()
            contacts.detail = False
            if rd["det"]:
                detail_log.append(dict(t=round(tt, 3), tcp=[round(float(x) * 1e3, 1) for x in tcp], flaps={n: round(float(fa[n]), 1) for n in flap_names}, contacts=rd["det"]))
            jgap_lo, jgap_hi = (min(jgap_lo, jgap), max(jgap_hi, jgap)) if np.isfinite(jgap) else (jgap_lo, jgap_hi)
            rows.append([tt] + list(qt) + list(qa) + [fa[n] for n in flap_names] +
                        [r["sum"], r["max"], int_pk["sum"], int_pk["max"], r["gsum"], r["gmax"], int_pk["gsum"], int_pk["gmax"], r["n"],
                         r["pen"] * 1e3, r["gpen"] * 1e3, (cl * 1e3 if np.isfinite(cl) else np.nan), r["table_f"], dx * 1e3, dy * 1e3, dz * 1e3, dyaw,
                         *tcp, float(frac.max()), int_pk["psum"], int_pk["pf_front"], int_pk["pf_front_up"], int_pk["pf_back"], int_pk["pf_back_up"], int_pk["ffing"], jgap])
            int_pk = dict(PK0)
            next_log += LOG_DT
            if renderer is not None and (len(rows) % video_every == 0):
                renderer.update_scene(d, cam)
                frames.append(renderer.render().copy())
            if not quiet and len(rows) % 150 == 0:
                print(f"  t={tt:6.1f}/{T_total:.1f}s front={fa['LidFront']:6.1f} deg  Fmax(arm)={pk['max']:.1f} N  err={np.abs(e).max()*1e3:.2f} mrad "
                      f"rtf={tt / max(time.time() - wall0, 1e-9):.3f}", flush=True)
    wall = time.time() - wall0
    simt = (k + 1) * dt
    A = np.array(rows)
    ci = {c: i for i, c in enumerate(cols)}
    front = A[:, ci["flap_LidFront"]]
    tgt = A[:, ci[f"flap_{target}"]]
    summ = dict(
        episode=os.path.basename(os.path.normpath(ep_dir)), crush=bool(crush), gripper=sc.gripper,
        setup=setup, setup_overrides_effective=overrides, box_pose_source=bp_src,
        start_open=start_open or {}, box_pose=box_pose, meta_box_pose=meta["box_pose"], base_offset_world_m=list(map(float, sc.ac.get("base_offset_world", [0, 0, 0]))),
        jaw_opening_mm=am.toolc_opening_mm(sc.ac, sc.gripper) if sc.gripper in am.TOOLC_GRIPPERS else None,
        lid_top_world_z=float(sc.cfg["scene"].get("lid_top_z") or 0.0), wall_mid_height_m=float(sc.cfg["carton"]["size"][2]),
        box_size=box_size, flap_target=target, final_target_deg=float(tgt[-1]), max_target_deg=float(tgt.max()), target_deg_at_start=float(flap0[target]),
        success_target_gt_90=bool(tgt[-1] > SUCCESS_DEG), start_open_effective=dict(start_open or {}), start_open_source=so_src, box_size_source=("setup" if spec["box_size"] else "meta.json"),
        head_camera_group=(head_cam or {}).get("name"), wrist_camera_group=(wrist_cam or {}).get("name"),
        final_front_deg=float(front[-1]), max_front_deg=float(front.max()), front_deg_at_start=float(flap0["LidFront"]),
        final_flap_deg={n: float(A[-1, ci[f"flap_{n}"]]) for n in flap_names}, max_flap_deg={n: float(A[:, ci[f"flap_{n}"]].max()) for n in flap_names},
        success_front_gt_90=bool(front[-1] > SUCCESS_DEG),
        peak_contact_force_arm_sum_N=pk["sum"], peak_contact_force_arm_max_N=pk["max"],
        peak_contact_force_gripper_sum_N=pk["gsum"], peak_contact_force_gripper_max_N=pk["gmax"],
        max_penetration_arm_mm=pen_max * 1e3, max_penetration_gripper_mm=gpen_max * 1e3,
        min_gripper_clearance_to_midsurface_mm=float(clear_min * 1e3) if np.isfinite(clear_min) else None,
        flex_skin_radius_mm=float(cm.load_config(config_path)["carton"]["radius"] * 1e3),
        tunnelled=bool(pen_max > sc.cfg["carton"]["radius"] or (np.isfinite(clear_min) and clear_min < -sc.cfg["carton"]["radius"])),
        arm_table_contact_peak_N=table_max,
        tracking_err_rad_max_per_joint=err_max.tolist(), tracking_err_rad_max=float(err_max.max()),
        tracking_err_rad_rms_per_joint=np.sqrt(err_sq / max(err_n, 1)).tolist(), tracking_err_rad_rms=float(np.sqrt(err_sq.sum() / (6 * max(err_n, 1)))),
        tracking_err_rad_max_no_contact=float(free_err_max.max()),
        carton_max_displacement_mm=float(np.abs(A[:, [ci["carton_dx_mm"], ci["carton_dy_mm"]]]).max()),
        carton_final_shift_mm=[float(A[-1, ci["carton_dx_mm"]]), float(A[-1, ci["carton_dy_mm"]]), float(A[-1, ci["carton_dz_mm"]])],
        carton_final_yaw_change_deg=float(A[-1, ci["carton_yaw_deg"]]),
        carton_hold=cm.carton_hold(sc.cfg), arm_lift_m=float(sc.ac["lift"]), carton_max_dz_mm=float(A[:, ci["carton_dz_mm"]].max()),
        torque_limit_peak_fraction=tau_frac_peak, torque_limit_saturated_steps=int(sat_steps),
        joint_kp=sc.kp.tolist(), joint_kv=sc.kv.tolist(), joint_force_limit=list(map(float, tau_lim)),
        sim_time_s=simt, wall_time_s=wall, real_time_factor=simt / wall, wall_settle_s=wall_settle,
        episode_duration_s=float(ref.T), nan=nan, dt=dt, n_log_rows=len(rows),
        mujoco=mujoco.__version__, jaw_hold_m=hold, tcp_in_link6=sc.tcp_in_link6.tolist(),
        link6_jaw_gap_mm=sc.jaw_gap_mm(),
        jaw_mode=sc.jaw_mode(), grip_force_n=(am.jaw_grip_force_n(sc.ac, sc.gripper) if sc.gripper in am.TOOLC_GRIPPERS else None),
        jaw_gap_mm_range_during_run=[float(jgap_lo), float(jgap_hi)], finger_clamp_force_N_range=[float(ffing_lo) if ffing_hi > 0 else 0.0, float(ffing_hi)],
        prong_geometry=prong, collision_mode=sc.ac.get("collision", "all"), flap_gap_m=float(sc.cfg["carton"]["flap_gap"]), flap_edge_lift=dict(sc.cfg["carton"].get("flap_edge_lift") or {}),
        peak_prong_force_N=pk["psum"], peak_prong_front_force_N=pk["pf_front"], peak_prong_front_up_N=under_peak,
        prong_under_front=bool(under_steps > 0), prong_under_front_first_t_s=t_under_first, prong_under_front_steps=int(under_steps),
        prong_under_front_duration_s=float(under_steps * dt))
    with open(os.path.join(outdir, "replay.csv"), "w", newline="") as fh:
        w_ = csv.writer(fh)
        w_.writerow(cols)
        w_.writerows(A.tolist())
    with open(os.path.join(outdir, "contacts.jsonl"), "w") as fh:
        for e_ in detail_log:
            fh.write(json.dumps(e_) + "\n")
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    if frames:
        import imageio
        imageio.mimsave(os.path.join(outdir, "replay.mp4"), frames, fps=15, macro_block_size=1)
    return summ


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--crush", choices=["on", "off"], default="off")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--video-every", type=int, default=1, help="keep every n-th logged frame (15 Hz) in the mp4")
    ap.add_argument("--t-end", type=float, default=None, help="stop after this many seconds of replay (smoke tests)")
    ap.add_argument("--gripper", choices=list(am.GRIPPERS), default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--start-open", nargs="*", default=[], metavar="LidName=DEG",
                    help="flaps that start open (the dataset meta says none; used to test the state of the real box), e.g. LidBack=180 LidRight=180")
    ap.add_argument("--box-pose", nargs=3, type=float, default=None, metavar=("X", "Y", "YAW_DEG"), help="override the dataset's meta.json box_pose")
    ap.add_argument("--calib-base", action="store_true", help="arm base moved by the post-v3 right-base calibration (+15 mm x, +3 mm z in the rig world)")
    ap.add_argument("--snap-steps", nargs="*", type=int, default=[], help="steps.jsonl step indices at which to save head + wrist camera renders")
    ap.add_argument("--hold", choices=list(cm.HOLD_MODES), default=None, help="scene.carton_hold: none | fixture | weld_bottom (round 4; default = the YAML, none)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="dotted config overrides (YAML values), e.g. carton.crease_yield_moment=0.5")
    ap.add_argument("--setup", default=load_setups()[0], metavar="NAME",
                    help="named setup of config/episode_setups.yaml (box pose + overrides; default = the file's `default`, r6_lehf20_443; `legacy` = pre-round-5: meta.json box pose, carton.yaml values). "
                         "Explicit --hold / --set / --box-pose win over the setup.")
    ap.add_argument("--compare-video", action="store_true",
                    help="write <outdir>/real_vs_sim_<episode>.mp4 (real head | sim head / real wrist | sim wrist, every step). The sim wrist panel uses the newer tool's Yahboom pose "
                         "(cam_utils.wrist_view): only approximate for the 10-26 episodes (the LEHF10 assembly's Yahboom sits ~96 mm to the side).")
    return ap


def main():
    ap = build_parser()
    a = ap.parse_args()
    import yaml
    ov = {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set}
    if a.hold:
        ov["scene.carton_hold"] = a.hold
    setup = None if a.setup in ("", "none") else a.setup
    snaps, snap_dir = list(a.snap_steps), None
    if a.compare_video:
        with open(os.path.join(a.episode, "steps.jsonl")) as f:
            nsteps = sum(1 for line in f if line.strip())
        snaps = list(range(nsteps))
        snap_dir = os.path.join(a.outdir, "_compare_snaps")
    s = run_replay(a.episode, a.outdir, crush=a.crush == "on", video=a.video, t_end=a.t_end, gripper=a.gripper, overrides=ov, config_path=a.config,
                   start_open={kv.split('=')[0]: float(kv.split('=')[1]) for kv in a.start_open} or None,
                   box_pose=a.box_pose, calib_base=a.calib_base, snap_steps=snaps, video_every=a.video_every, setup=setup, snap_dir=snap_dir)
    if a.compare_video:
        import shutil
        import make_compare_video as mcv
        title = f"setup {setup}" + (f": {load_setups()[1][setup].get('description', '')}" if setup else "")
        out = os.path.join(a.outdir, f"real_vs_sim_{s['episode']}.mp4")
        try:
            n = mcv.make_compare_video(a.episode, a.outdir, out, title, snapdir=snap_dir, flap=s["flap_target"], fitted_wrist=bool(s.get("wrist_camera_group")))
            print(f"compare video: {n} frames -> {out}")
        finally:
            shutil.rmtree(snap_dir, ignore_errors=True)
    print(json.dumps({k: s[k] for k in ("episode", "crush", "setup", "flap_target", "final_target_deg", "max_target_deg", "start_open_effective", "peak_contact_force_arm_max_N",
                                          "max_penetration_arm_mm", "tunnelled", "tracking_err_rad_max", "real_time_factor")}, indent=1))


if __name__ == "__main__":
    main()
