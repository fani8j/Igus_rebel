"""Build the MuJoCo 4.0 carton + probe model from config/carton.yaml.

Two carton models (cfg["model"]):
  shell  : one closed triangulated shell (flexcomp type="direct", dim=2), continuous bending across the edges.
  panels : 4 walls + bottom + 4 top flaps (2 major 390 mm flaps, 2 minor flaps), each its own set of vertices inside
           ONE flex; vertex pairs along every fold are joined by translation-only `connect` equality constraints
           (hinge, no bending moment). A flex has no per-edge bending stiffness, so a rotational crease stiffness is
           added as spring tendons across each fold (spec API adds sites on the generated vertex bodies). The taped
           state adds connects across the 6 mm gap between the two major flaps.
"""
import os
import tempfile

import mujoco
import numpy as np
import yaml

_LOG = {"fh": None}


def set_log_dir(path=None):
    """Route MuJoCo warnings/errors to <path>/mujoco_log.txt (default: the system temp dir) so the library never
    writes MUJOCO_LOG.TXT into the current directory (the repo root)."""
    path = path or os.environ.get("CARTON_SIM_LOG_DIR") or tempfile.gettempdir()
    os.makedirs(path, exist_ok=True)
    if _LOG["fh"]:
        _LOG["fh"].close()
    _LOG["fh"] = open(os.path.join(path, "mujoco_log.txt"), "a")

    def warn(msg):
        _LOG["fh"].write(f"WARNING: {msg}\n")
        _LOG["fh"].flush()

    mujoco.set_mju_user_warning(warn)


set_log_dir()
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(HERE, "config", "carton.yaml")


def load_config(path=None, overrides=None):
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    for dotted, val in (overrides or {}).items():
        d = cfg
        keys = dotted.split(".")
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = val
    return cfg


def apply_box_size(cfg, length=None, width=None, height=None):
    """Override the carton dimensions (m) in cfg["carton"]["size"] = [L (x), W (y), H (z)]. Same names as the lid-open dataset
    (meta.json box_size: length = the long side = the hinge axis of the two long flaps, width = across the long flaps, height).
    Returns cfg (modified in place). The mesh is rebuilt from the size by `panel_mesh` / `box_shell_mesh`, nothing else is cached."""
    size = list(cfg["carton"]["size"])
    for i, v in enumerate((length, width, height)):
        if v is not None:
            if not 0.05 < float(v) < 2.0:
                raise ValueError(f"carton dimension {v!r} m out of range")
            size[i] = float(v)
    cfg["carton"]["size"] = size
    return cfg


def _even(n):
    n = max(2, int(round(n)))
    return n + (n % 2)


class Mesh:
    """Accumulates vertices/triangles; panels are returned as index grids."""

    def __init__(self):
        self.pts, self.tris = [], []

    def grid(self, p0, eu, ev, nu, nv):
        p0, eu, ev = map(np.asarray, (p0, eu, ev))
        base = len(self.pts)
        idx = np.zeros((nu + 1, nv + 1), dtype=int)
        for i in range(nu + 1):
            for j in range(nv + 1):
                idx[i, j] = base + i * (nv + 1) + j
                self.pts.append(p0 + eu * i / nu + ev * j / nv)
        for i in range(nu):
            for j in range(nv):
                a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
                self.tris += [(a, b, c), (a, c, d)]
        return idx


def box_shell_mesh(size, spacing):
    """Closed box surface (shared vertices), centred at the origin."""
    L, W, H = size
    n = [_even(s / spacing) for s in (L, W, H)]
    xs, ys, zs = [np.linspace(-s / 2, s / 2, c + 1) for s, c in zip(size, n)]
    idx, pts, tris = {}, [], []

    def vid(i, j, k):
        if (i, j, k) not in idx:
            idx[(i, j, k)] = len(pts)
            pts.append((xs[i], ys[j], zs[k]))
        return idx[(i, j, k)]

    def quad(a, b, c, d):
        tris.extend([(a, b, c), (a, c, d)])

    nx, ny, nz = n
    for j in range(ny):
        for k in range(nz):
            quad(vid(nx, j, k), vid(nx, j + 1, k), vid(nx, j + 1, k + 1), vid(nx, j, k + 1))
            quad(vid(0, j, k), vid(0, j, k + 1), vid(0, j + 1, k + 1), vid(0, j + 1, k))
    for i in range(nx):
        for k in range(nz):
            quad(vid(i, ny, k), vid(i, ny, k + 1), vid(i + 1, ny, k + 1), vid(i + 1, ny, k))
            quad(vid(i, 0, k), vid(i + 1, 0, k), vid(i + 1, 0, k + 1), vid(i, 0, k + 1))
    for i in range(nx):
        for j in range(ny):
            quad(vid(i, j, nz), vid(i + 1, j, nz), vid(i + 1, j + 1, nz), vid(i, j + 1, nz))
            quad(vid(i, j, 0), vid(i, j + 1, 0), vid(i + 1, j + 1, 0), vid(i + 1, j, 0))
    return np.array(pts), np.array(tris, dtype=int), {}


BOARD_RGBA = {"carton": "0.72 0.55 0.35 1", "fmaj": "0.93 0.83 0.58 1", "fmin": "0.50 0.36 0.22 1", "cpl": "0.72 0.55 0.35 0.0"}
GROUPS = ("carton", "fmaj", "fmin")      # flex / body-name prefixes: walls+bottom, major flaps, minor flaps
CRUSH_GROUP = "cpl"                      # optional 4th flex: the plastic ("crush") layer, coincident with and locked to the walls (see crush_cfg)


def crush_cfg(cfg):
    """The `crush` block of the YAML if the plastic-layer mechanism is on (panels model only), else None.
    Mechanism (iteration 6): the wall board is split into two coincident parallel shells that share every vertex position
    (each B vertex is locked to its A vertex): A = elastic (1-fraction) * E, B = plastic fraction * E with yield strains
    `yield`. Under a local load B yields (the crush) while A keeps carrying load, which is the bilinear (kinematic) hardening
    that MuJoCo's flex plasticity (ideal, no hardening) lacks; the initial stiffness is the full E, and after unloading
    the dent that remains is A and B in force balance (about `fraction` of the plastic strain)."""
    cr = cfg.get("crush")
    if not cr or not cr.get("enabled") or cfg.get("model", "panels") != "panels":
        return None
    return cr


def flap_geometry(cfg):
    """Derived flap numbers. The flap crease (hinge point = flap root row) sits at the OUTER TOP CORNER of the wall board:
    `off` outward and `off` up from the wall top vertex row, where off = wall skin + flap skin + clearance. That keeps the
    flap skin clear of the wall skin at every fold angle (closed on top, vertical, hanging down outside against the wall),
    so flap<->wall contact can be enabled. The major flaps' roots are additionally `stack` higher (stack = flap board
    thickness + clearance) so they rest on the minor flaps."""
    c = cfg["carton"]
    r_fl = c["flap_thickness"] / 2
    off = c["radius"] + r_fl + c["crease_offset_clearance"]
    stack = 2 * r_fl + c["flap_stack_clearance"]
    return r_fl, stack, off


def lid_top_above_table(cfg, H=None):
    """Height (m) of the upper skin of the closed major flaps above the table, for a wall mid-surface height H (default cfg carton.size[2]):
    bottom skin `initial_gap` above the table, + wall skin, + H, + flap root offset `off`, + `stack`, + the flap skin. (Flaps rest flat on the minor
    flaps, which rest flat on the wall tops: two board layers.)"""
    c = cfg["carton"]
    r_fl, stack, off = flap_geometry(cfg)
    return c["initial_gap"] + c["radius"] + (c["size"][2] if H is None else H) + off + stack + r_fl


def mid_height_for_lid_top(cfg, top_above_table):
    """Wall mid-surface height H (m) such that the closed major flaps' top surface is `top_above_table` above the table (inverse of lid_top_above_table)."""
    return top_above_table - lid_top_above_table(cfg, 0.0)


def panel_mesh(cfg):
    """Panel carton, centred at the origin (z in [-H/2, H/2]); three vertex groups (= three flexes).

    Real slotted-carton closing order: minor flaps lie flat, the major flaps rest ON them. The flap roots are connected to the
    wall top vertex row with a constant offset (outer top corner of the board, see flap_geometry), the major roots `stack`
    higher than the minor roots, so the two flap layers are stacked without any ramp.

    Returns {group: Mesh}, info. info["folds"]: dicts {a0,b0,a1,b1: (group, local vertex id), axis, kind}."""
    c = cfg["carton"]
    L, W, H = c["size"]
    h, g = c["target_spacing"], c["flap_gap"]
    r_fl, stack, off = flap_geometry(cfg)
    nx, ny, nz = _even(L / h), _even(W / h), _even(H / h)
    fl = (W / 2 + off) - g / 2     # major flap depth from its root to the seam (flap gap leaves g between the flaps)
    fm = W / 2 + off               # minor flap depth
    nfl, nfm = max(2, int(round(fl / h))), max(2, int(round(fm / h)))
    M = {k: Mesh() for k in GROUPS}
    z0 = -H / 2
    walls = M["carton"]
    B = walls.grid((-L / 2, -W / 2, z0), (L, 0, 0), (0, W, 0), nx, ny)
    WYM = walls.grid((-L / 2, -W / 2, z0), (L, 0, 0), (0, 0, H), nx, nz)
    WYP = walls.grid((-L / 2, W / 2, z0), (L, 0, 0), (0, 0, H), nx, nz)
    WXM = walls.grid((-L / 2, -W / 2, z0), (0, W, 0), (0, 0, H), ny, nz)
    WXP = walls.grid((L / 2, -W / 2, z0), (0, W, 0), (0, 0, H), ny, nz)
    zt = H / 2
    FYM = M["fmaj"].grid((-L / 2, -W / 2 - off, zt + off + stack), (L, 0, 0), (0, fl, 0), nx, nfl)
    FYP = M["fmaj"].grid((-L / 2, W / 2 + off, zt + off + stack), (L, 0, 0), (0, -fl, 0), nx, nfl)
    FXM = M["fmin"].grid((-L / 2 - off, -W / 2, zt + off), (0, W, 0), (fm, 0, 0), ny, nfm)
    FXP = M["fmin"].grid((L / 2 + off, -W / 2, zt + off), (0, W, 0), (-fm, 0, 0), ny, nfm)
    # optional warped free edge (round 5, cfg carton.flap_edge_lift = {"fmaj+": m, ...}): the free-edge rows of a major flap are lifted above the lid plane by up to m
    # (smoothstep over `flap_edge_lift_len` back from the free edge); the flex's stress-free shape is this warped geometry
    lift = c.get("flap_edge_lift") or {}
    if lift:
        Ll = float(c.get("flap_edge_lift_len", 0.04))
        for key, G in (("fmaj-", FYM), ("fmaj+", FYP)):
            amp = float(lift.get(key, 0.0))
            if not amp:
                continue
            for j in range(nfl + 1):
                dist = abs(M["fmaj"].pts[G[0, j]][1] - M["fmaj"].pts[G[0, nfl]][1])     # distance from the free edge row along the flap (y)
                if dist < Ll:
                    u = 1.0 - dist / Ll
                    for i in G[:, j]:
                        M["fmaj"].pts[i][2] += amp * (3 * u * u - 2 * u ** 3)
    # optional pre-opened flaps (cfg["start_open"] = {"fmaj+": deg, "fmaj-": deg, "fmin+": deg, "fmin-": deg}, 0 = closed, 180 = flat outward):
    # the flap vertices are rotated about the crease row (the flap root, the hinge) away from the box; everything else (fold connects, crease
    # springs, whose reference length is taken from this initial geometry) is built from the rotated points, so the flap simply starts there.
    for key, (grp, inward, root_pt) in {"fmaj-": (M["fmaj"], (0, 1.0, 0), (0, -W / 2 - off, zt + off + stack)),
                                        "fmaj+": (M["fmaj"], (0, -1.0, 0), (0, W / 2 + off, zt + off + stack)),
                                        "fmin-": (M["fmin"], (1.0, 0, 0), (-L / 2 - off, 0, zt + off)),
                                        "fmin+": (M["fmin"], (-1.0, 0, 0), (L / 2 + off, 0, zt + off))}.items():
        deg = float((cfg.get("start_open") or {}).get(key, 0.0))
        if deg:
            sel = {"fmaj-": FYM, "fmaj+": FYP, "fmin-": FXM, "fmin+": FXP}[key].ravel()
            u, up = np.array(inward), np.array([0, 0, 1.0])
            n = np.cross(u, up)
            th = np.radians(deg)
            P = np.array(grp.pts)
            r0 = np.array(root_pt, float)
            for i in sel:
                v = P[i] - r0
                v = v * np.cos(th) + np.cross(n, v) * np.sin(th) + n * (n @ v) * (1 - np.cos(th))
                grp.pts[i] = r0 + v
    folds = []
    ex, ey, ez = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])

    def fold(ga, a0, a1, gb, b0, b1, kind, axis):
        for u, v, u1, v1 in zip(a0, b0, a1, b1):
            folds.append(dict(a0=(ga, int(u)), b0=(gb, int(v)), a1=(ga, int(u1)), b1=(gb, int(v1)), kind=kind, axis=axis))

    C = "carton"
    fold(C, WYM[0, :], WYM[1, :], C, WXM[0, :], WXM[1, :], "vertical", ez)
    fold(C, WYM[nx, :], WYM[nx - 1, :], C, WXP[0, :], WXP[1, :], "vertical", ez)
    fold(C, WYP[0, :], WYP[1, :], C, WXM[ny, :], WXM[ny - 1, :], "vertical", ez)
    fold(C, WYP[nx, :], WYP[nx - 1, :], C, WXP[ny, :], WXP[ny - 1, :], "vertical", ez)
    fold(C, B[:, 0], B[:, 1], C, WYM[:, 0], WYM[:, 1], "bottom", ex)
    fold(C, B[:, ny], B[:, ny - 1], C, WYP[:, 0], WYP[:, 1], "bottom", ex)
    fold(C, B[0, :], B[1, :], C, WXM[:, 0], WXM[:, 1], "bottom", ey)
    fold(C, B[nx, :], B[nx - 1, :], C, WXP[:, 0], WXP[:, 1], "bottom", ey)
    fold(C, WYM[:, nz], WYM[:, nz - 1], "fmaj", FYM[:, 0], FYM[:, 1], "flap", ex)
    fold(C, WYP[:, nz], WYP[:, nz - 1], "fmaj", FYP[:, 0], FYP[:, 1], "flap", ex)
    fold(C, WXM[:, nz], WXM[:, nz - 1], "fmin", FXM[:, 0], FXM[:, 1], "flap", ey)
    fold(C, WXP[:, nz], WXP[:, nz - 1], "fmin", FXP[:, 0], FXP[:, 1], "flap", ey)
    tape = [(("fmaj", int(a)), ("fmaj", int(b))) for a, b in zip(FYM[:, nfl], FYP[:, nfl])]
    ring = np.unique(np.r_[B[0, :], B[nx, :], B[:, 0], B[:, ny], WYM[:, 0], WYP[:, 0], WXM[:, 0], WXP[:, 0]])
    info = dict(folds=folds, tape=tape, bottom_ring=[int(v) for v in ring], flap_free_edge=[int(v) for v in FYP[:, nfl]],
                flap_free_edge_m=[int(v) for v in FYM[:, nfl]], minor_free_edge=[int(v) for v in FXP[:, nfm]],
                minor_free_edge_m=[int(v) for v in FXM[:, nfm]], dims=(nx, ny, nz), stack=stack, off=off,
                top_offset=off + stack + r_fl,
                flap_vertices={'fmaj+': [int(v) for v in FYP.ravel()], 'fmaj-': [int(v) for v in FYM.ravel()],
                               'fmin+': [int(v) for v in FXP.ravel()], 'fmin-': [int(v) for v in FXM.ravel()]},
                roots=dict(fmaj=[int(v) for v in np.r_[FYM[:, 0], FYP[:, 0]]], fmin=[int(v) for v in np.r_[FXM[:, 0], FXP[:, 0]]]))
    return M, info


def _f(v):
    return " ".join(f"{x:.6g}" for x in np.atleast_1d(v))


def carton_groups(cfg):
    """{group: (points Nx3, triangles Mx3)}, info. Shell: one group; panels: walls+bottom / major / minor flaps."""
    c = cfg["carton"]
    if cfg.get("model", "panels") == "shell":
        pts, tris, info = box_shell_mesh(c["size"], c["target_spacing"])
        return {"carton": (pts, tris)}, info
    M, info = panel_mesh(cfg)
    out = {k: (np.array(m.pts), np.array(m.tris, dtype=int)) for k, m in M.items()}
    if crush_cfg(cfg):
        out[CRUSH_GROUP] = (out["carton"][0].copy(), out["carton"][1].copy())
    return out, info


def group_params(cfg, group):
    """(thickness, radius, contype, conaffinity) per flex. World geoms use bit 8, walls bit 1, major flaps bit 2,
    minor flaps bit 4. Everything collides with everything except flex-vs-same-bit (walls never self-collide; flaps may,
    see selfcollide). The flap roots are offset from the wall (flap_geometry), so wall<->flap contact is safe at the fold."""
    c = cfg["carton"]
    fw = c.get("flap_wall_collision", True)      # round 5 option: False = flaps and walls do not collide, so a flap can hinge INWARD (down into the box) past the wall rim
    if group in ("carton", CRUSH_GROUP):          # both wall layers share bit 1, so they never collide with each other
        return c["thickness"], c["radius"], 1, (8 | 2 | 4) if fw else 8
    t = c["flap_thickness"]
    return (t, t / 2, 2, 8 | 4 | (1 if fw else 0)) if group == "fmaj" else (t, t / 2, 4, 8 | 2 | (1 if fw else 0))


def group_elasticity(cfg, group):
    """(young, yield [stretch, bend]) of a flex. Without the crush mechanism every flex has E and `yield`. With it the walls
    are A = (1-f) E elastic (no yield) and B = f E with the crush yield strains; the flaps keep E and `yield`."""
    c, cr = cfg["carton"], crush_cfg(cfg)
    if cr is None or group not in ("carton", CRUSH_GROUP):
        return c["young"], c["yield"]
    f, comp = cr["fraction"], cr.get("tie_compensation", 1.0)     # comp: numerical correction for the compliance of the A-B vertex ties
    return (c["young"] * comp * (1 - f), [0.0, 0.0]) if group == "carton" else (c["young"] * comp * f, cr["yield"])


HOLD_MODES = ("none", "fixture", "weld_bottom")


def carton_hold(cfg):
    """cfg["scene"]["carton_hold"]: how the carton is held on the table in the arm scenes (placement given). none (default) = free, rests on the table by friction only |
    fixture = rigid rails (static boxes) on the table all round the bottom edges, `scene.hold.fixture_height` high: the box can neither slide nor yaw, it can lift / tip over the
    rail | weld_bottom = every bottom-edge vertex (bottom panel rim + wall bottom rows) pinned to the table (translation-only connect to the world, stiff): nothing moves."""
    mode = (cfg.get("scene") or {}).get("carton_hold") or "none"
    if mode not in HOLD_MODES:
        raise ValueError(f"scene.carton_hold must be one of {HOLD_MODES}, got {mode!r}")
    return mode


def fixture_xml(cfg, placement, cs):
    """Four rail boxes (world geoms, contype 8 / conaffinity 0: they collide with the carton flexes and nothing else, the arm passes through them) around the carton bottom.
    Inner faces are `fixture_clearance` outside the outer skin of the walls; the box is aligned with the carton frame of `placement` (quat)."""
    if carton_hold(cfg) != "fixture":
        return ""
    h = cfg["scene"].get("hold") or {}
    height, thick, clr = float(h.get("fixture_height", 0.06)), float(h.get("fixture_thickness", 0.02)), float(h.get("fixture_clearance", 0.0005))
    c = cfg["carton"]
    hx, hy = c["size"][0] / 2 + c["radius"] + clr, c["size"][1] / 2 + c["radius"] + clr
    q = np.asarray(placement["quat"], float)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    R = R.reshape(3, 3)
    pos = np.asarray(placement["pos"], float)
    zc = cfg["scene"]["table_top_z"] + height / 2
    fr = _f(cfg["table"]["friction"])
    out = ""
    for name, off, half in (("yp", (0, hy + thick / 2), (hx + thick, thick / 2)), ("ym", (0, -hy - thick / 2), (hx + thick, thick / 2)),
                            ("xp", (hx + thick / 2, 0), (thick / 2, hy)), ("xm", (-hx - thick / 2, 0), (thick / 2, hy))):
        p = pos + R @ np.array([off[0], off[1], 0.0])
        out += (f'\n    <geom name="fixture_{name}" type="box" pos="{_f([p[0], p[1], zc])}" quat="{_f(q)}" size="{_f([half[0], half[1], height / 2])}" '
                f'condim="3" friction="{fr}" solref="{_f(c["solref"])}" solimp="{_f(c["solimp"])}" contype="8" conaffinity="0" rgba="0.4 0.4 0.45 0.5"/>')
    return out


def build_xml(cfg, scenario="side", placement=None):
    """placement (optional, used by arm_model.py): {"pos": [x, y, z] of the carton mesh centre (world), "quat": [w, x, y, z] of the carton
    frame in the world, "table": {"pos": [x, y, z], "size": [hx, hy, hz]} (a finite box table instead of the z = 0 plane)}.
    Without it the carton sits at the origin on the z = 0 plane exactly as before."""
    c, s, p = cfg["carton"], cfg["sim"], cfg["probe"]
    L, W, H = c["size"]
    groups, ginfo = carton_groups(cfg)
    panels = cfg.get("model", "panels") == "panels"
    rad = c["radius"]
    lying = scenario == "weight"
    zc = (W if lying else H) / 2 + rad + c["initial_gap"]
    quat = "0.7071068 0.7071068 0 0" if lying else "1 0 0 0"   # +90 deg about x: y -> z, so the y=+W/2 wall faces up
    r, gap = p["radius"], p["start_gap"]
    sb = cfg["stop_block"]
    top_off = ginfo["top_offset"] if panels else rad       # top skin above the shell mid-plane at the top
    cs = f'solref="{_f(c["solref"])}" solimp="{_f(c["solimp"])}" contype="8" conaffinity="8"'
    flex_pos, flex_quat = f"0 0 {zc:.6g}", quat
    table_geom = (f'<geom name="table" type="plane" size="1 1 0.05" material="grid" condim="3" '
                  f'friction="{_f(cfg["table"]["friction"])}" {cs}/>')
    if placement:
        flex_pos, flex_quat = _f(placement["pos"]), _f(placement["quat"])
        if placement.get("table"):
            tb = placement["table"]
            table_geom = (f'<geom name="table" type="box" pos="{_f(tb["pos"])}" size="{_f(tb["size"])}" material="grid" condim="3" '
                          f'friction="{_f(cfg["table"]["friction"])}" {cs}/>')
    fixture = fixture_xml(cfg, placement, cs) if placement and scenario == "flap" else ""
    probe = ""
    actuator = ""
    if scenario == "side":
        y0 = -W / 2 - rad - gap - r
        probe = f"""
    <body name="probe" gravcomp="1" pos="0 {y0:.6g} {zc:.6g}">
      <joint name="probe_slide" type="slide" axis="0 1 0"/>
      <geom name="probe_geom" type="capsule" fromto="0 {-p['length']:.6g} 0 0 0 0" size="{r}"
            mass="{p['mass']}" friction="{_f(p['friction'])}" {cs} rgba="0.9 0.3 0.2 1"/>
    </body>"""
    elif scenario == "top":
        z0 = zc + H / 2 + top_off + gap + r
        probe = f"""
    <body name="probe" gravcomp="1" pos="0 0 {z0:.6g}">
      <joint name="probe_slide" type="slide" axis="0 0 -1"/>
      <geom name="probe_geom" type="capsule" fromto="0 0 {p['length']:.6g} 0 0 0" size="{r}"
            mass="{p['mass']}" friction="{_f(p['friction'])}" {cs} rgba="0.9 0.3 0.2 1"/>
    </body>"""
    elif scenario == "weight":
        wc = cfg["weight"]
        cr = wc["cap_radius"]
        z0 = zc + W / 2 + rad + gap + cr
        probe = f"""
    <body name="probe" gravcomp="1" pos="0 0 {z0:.6g}">
      <joint name="probe_slide" type="slide" axis="0 0 -1"/>
      <geom name="probe_geom" type="capsule" fromto="0 0 0.05 0 0 0" size="{cr}" mass="{wc['cap_mass']}"
            friction="{_f(p['friction'])}" {cs} rgba="0.2 0.6 0.9 1"/>
    </body>"""
    elif scenario != "flap":
        raise ValueError(scenario)
    if placement and scenario != "flap":
        raise ValueError("placement is only supported for the probe-less 'flap' scenario")
    if scenario in ("side", "top"):
        actuator = f"""
  <actuator>
    <position name="drive" joint="probe_slide" kp="{p['kp']:.6g}" kv="{p['kv']:.6g}"/>
  </actuator>"""
    stop_y = W / 2 + rad + sb["clearance"] + sb["thickness"] / 2
    stop = ""
    if scenario in ("side", "top"):
        stop = f"""
    <geom name="stop_block" type="box" pos="0 {stop_y:.6g} {zc:.6g}"
          size="{sb['width_x'] / 2:.6g} {sb['thickness'] / 2:.6g} {H / 2:.6g}" {cs} rgba="0.4 0.4 0.45 1"/>"""
    ntot = sum(len(v[0]) for g, v in groups.items() if g != CRUSH_GROUP)
    wall_layers = 2 if CRUSH_GROUP in groups else 1      # the wall mass is split evenly between the two wall layers
    flex_xml = ""
    for gname, (pts, tris) in groups.items():
        th, gr, ct, ca = group_params(cfg, gname)
        young, yld = group_elasticity(cfg, gname)
        yield_attr = f' yield="{_f(yld)}"' if any(y > 0 for y in yld) else ""
        gmass = c['mass'] * len(pts) / ntot / (wall_layers if gname in ("carton", CRUSH_GROUP) else 1)
        # flaps may collide with other flaps and with themselves (non-adjacent elements); the walls never self-collide
        sc = c["selfcollide"] if gname == "carton" else c["flap_selfcollide"]
        flex_xml += f"""
    <flexcomp name="{gname}" type="direct" dim="2" pos="{flex_pos}" quat="{flex_quat}" radius="{gr}" mass="{gmass:.8g}"
              rgba="{BOARD_RGBA[gname]}" point="{_f(pts.ravel())}" element="{' '.join(map(str, tris.ravel()))}">
      <contact condim="{c['condim']}" friction="{_f(c['friction'])}" solref="{_f(c['solref'])}"
               solimp="{_f(c['solimp'])}" margin="{c['margin']}" selfcollide="{sc}" contype="{ct}" conaffinity="{ca}"/>
      <elasticity young="{young:.6g}" poisson="{c['poisson']}" thickness="{th}"
                  elastic2d="{c['elastic2d']}" damping="{c['damping']}"{yield_attr}/>
    </flexcomp>"""
    return f"""<mujoco model="carton_{scenario}">
  <option timestep="{s['timestep']}" integrator="{s['integrator']}" solver="{s['solver']}"
          tolerance="{s['tolerance']}" iterations="{s['iterations']}" cone="{s['cone']}"/>
  <size memory="400M"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <statistic center="0 0 0.1" extent="0.7"/>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".2 .3 .4" rgb2=".25 .35 .45" width="100" height="100"/>
    <material name="grid" texture="grid" texrepeat="6 6" texuniform="true" reflectance="0.05"/>
    <material name="board" rgba="0.72 0.55 0.35 1"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.6 1.2" dir="-0.2 0.5 -1" diffuse="0.8 0.8 0.8"/>
    {table_geom}{fixture}{stop}{flex_xml}{probe}
  </worldbody>{actuator}
</mujoco>
"""


class _UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[ra] = rb
        return True


STATS = {}


def _angle(u, v):
    return float(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))


def build_spec(cfg, scenario="side", placement=None):
    spec = mujoco.MjSpec.from_string(build_xml(cfg, scenario, placement))
    if cfg.get("model", "panels") != "panels":
        return spec
    c = cfg["carton"]
    groups, info = carton_groups(cfg)
    pts = {g: v[0] for g, v in groups.items()}
    bn = lambda gv: f"{gv[0]}_{gv[1]}"          # vertex body name
    P = lambda gv: pts[gv[0]][gv[1]]
    uf = _UF()
    n_conn = 0

    def connect(a, b, solref, solimp):
        nonlocal n_conn
        if not uf.union(a, b):
            return                      # redundant (already joined through another fold, e.g. at box corners)
        eq = spec.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_CONNECT
        eq.objtype = mujoco.mjtObj.mjOBJ_BODY
        eq.name1, eq.name2 = bn(a), bn(b)
        eq.data[:3] = 0.0               # anchor at body1 origin; the compiler keeps the initial offset to body2
        eq.solref[:] = solref
        eq.solimp[:5] = list(solimp) + [0.5, 2.0][: 5 - len(solimp)]
        n_conn += 1

    for f in info["folds"]:
        connect(f["a0"], f["b0"], c["fold_solref"], c["fold_solimp"])
    if carton_hold(cfg) == "weld_bottom" and placement:
        h = cfg["scene"].get("hold") or {}
        for v in info.get("bottom_ring", []):
            eq = spec.add_equality()
            eq.type = mujoco.mjtEq.mjEQ_CONNECT
            eq.objtype = mujoco.mjtObj.mjOBJ_BODY
            eq.name1, eq.name2 = bn(("carton", v)), "world"
            eq.data[:3] = 0.0           # anchor at the vertex body origin; the compiler keeps the initial position in the world
            eq.solref[:] = h.get("weld_solref", c["fold_solref"])
            eq.solimp[:5] = list(h.get("weld_solimp", c["fold_solimp"])) + [0.5, 2.0][: 5 - len(h.get("weld_solimp", c["fold_solimp"]))]
        STATS["n_weld"] = len(info.get("bottom_ring", []))
    if CRUSH_GROUP in pts:          # lock every vertex of the plastic wall layer to its coincident vertex of the elastic layer
        for i in range(len(pts[CRUSH_GROUP])):
            cr = crush_cfg(cfg)
            connect((CRUSH_GROUP, i), ("carton", i), cr.get("tie_solref", c["fold_solref"]), cr.get("tie_solimp", c["fold_solimp"]))
    if cfg.get("taped", True):
        for a, b in info["tape"]:
            connect(a, b, c["tape_solref"], c["fold_solimp"])
    krot = c["crease_rot_stiffness"]
    n_spring = 0
    ymom = c.get("crease_yield_moment")      # N*m per m of crease; the flap crease yields plastically above this moment
    if krot > 0:
        for i, f in enumerate(info["folds"]):
            a0, b0, a1, b1 = (P(f[k]) for k in ("a0", "b0", "a1", "b1"))
            hh = c["target_spacing"]
            # tendon a1 -> b1. For a rotation theta of the flap about the crease axis through b0 (the flap root; the wall side
            # does not move relative to the root), l(theta) = |b1(theta) - a1|; pair stiffness k gives k*(dl/dtheta)^2 per
            # rad^2 and is chosen to be k_rot * h (N*m/rad per pair), h = fold spacing.
            ax = f["axis"]
            piv = b0 if f["kind"] == "flap" else 0.5 * (a0 + b0)
            def ell(th, ax=ax, piv=piv):
                v = b1 - piv
                v_rot = v * np.cos(th) + np.cross(ax, v) * np.sin(th) + ax * (ax @ v) * (1 - np.cos(th))
                return float(np.linalg.norm(piv + v_rot - a1))
            dl = (ell(1e-4) - ell(-1e-4)) / 2e-4
            if abs(dl) < 1e-6:
                continue
            k = krot * hh / dl**2
            for nm, v in (("a", f["a1"]), ("b", f["b1"])):
                spec.body(bn(v)).add_site(name=f"cs{i}{nm}", size=[1e-3, 0, 0], rgba=[0, 0, 0, 0])
            t = spec.add_tendon(name=f"crease{i}")
            t.wrap_site(f"cs{i}a")
            t.wrap_site(f"cs{i}b")
            t.stiffness = [k, 0.0, 0.0]
            t.damping = [c["crease_damping"], 0.0, 0.0]
            if f["kind"] == "flap" and ymom:
                # ideal elasto-plastic crease: the spring reference shifts once the spring displacement exceeds the yield
                # (springyield, 4.0), so a flap folded far past its elastic range keeps (most of) the new angle.
                # yield angle = yield moment / elastic stiffness (per metre of crease; both are per metre)
                t.springyield = abs(dl) * (ymom / krot)
            n_spring += 1
    STATS.update(n_connect=n_conn, n_crease_springs=n_spring)
    return spec


def load_model(cfg, scenario="side", placement=None):
    spec = build_spec(cfg, scenario, placement)
    model = spec.compile()
    return model, mujoco.MjData(model)


def write_xml(cfg, path, scenario="side"):
    with open(path, "w") as f:
        f.write(build_xml(cfg, scenario))
