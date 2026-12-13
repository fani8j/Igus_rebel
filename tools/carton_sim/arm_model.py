"""Scene builder: table + deformable carton (carton_model.py) + the right ReBeL arm and gripper of the lid-open dataset rig (dual_arm_rig_v3).

World frame = the lid-open rig world (z up, table top 0.73 m, x/y of `scene.yaml`). Box pose (x, y, yaw_deg) and the Body frame follow
tools/lid_open_friend/scripts/lid_open/lid_common.py:
    Body origin = geometric centre of the box, Z up, X = across the two long flaps (LidFront on -X, LidBack on +X), Y = long side = hinge axis
    of the long flaps (LidRight on +Y, LidLeft on -Y), world <- Body = Rz(yaw_deg), origin (x, y, table_top + height / 2).
carton_sim's own frame has the long side on +x and the two long (major) flaps on +-y, so  Body <- carton = Rz(+90 deg):
    carton +x = Body +Y, carton +y = Body -X  =>  LidFront = fmaj+ (FYP), LidBack = fmaj- (FYM), LidRight = fmin+ (FXP), LidLeft = fmin- (FXM).

The arm is built from arm_assets/rig_v3_right_arm.json (generated from the USD by arm_assets/extract_rig_arm.py): kinematic tree, masses and
inertias, the USD's primitive collision shapes for the links, convex hulls of the USD collision meshes for the XEG-32 gripper, decimated
visual meshes. Joint 1..6 = arm_right_joint1..6, limits from the USD (degrees there, radians here).
"""
import json
import math
import os

import mujoco
import numpy as np

import carton_model as cm

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "arm_assets")
PREFIX = "arm_right_"
JOINT_NAMES = [f"{PREFIX}joint{i}" for i in range(1, 7)]
JAW_JOINTS = (f"{PREFIX}xeg32_left_carriage_joint", f"{PREFIX}xeg32_right_carriage_joint")
GRIPPER_BODIES = ("xeg32_base_link", "xeg32_left_carriage_link", "xeg32_right_carriage_link", "xeg32_camera_mount_link")
TOOLC_JAW_JOINTS = (f"{PREFIX}toolc_jaw1_joint", f"{PREFIX}toolc_jaw2_joint")
TOOLC_BODIES = ("toolc", "toolc_jaw1", "toolc_jaw2")
FOREARM_GHOSTS = ("link4", "link5", "motor5")
GRIPPERS = ("xeg32", "lehf20", "tool_c_lehf20", "tool_c_lehf10", "tool_c_lehf20_r6")
# tool C variants: same holder family and F -> link6 mapping; json = extracted assets, prefix = mesh/geom name prefix, cfg = config block, stroke = jaw joint range per side (m)
TOOLC_VARIANTS = {"tool_c_lehf20": dict(json="tool_c.json", prefix="tc_", cfg="toolc", stroke=0.024),
                  "tool_c_lehf10": dict(json="tool_c_lehf10.json", prefix="t10_", cfg="toolc10", stroke=0.016),
                  # round 6: the NEWER setup (11-16 / 11-18 episodes): LEHF20K2-48 + printed finger v2 rev 3 + Yahboom camera on the gripper top (arm_assets/extract_tool_c_lehf20.py)
                  "tool_c_lehf20_r6": dict(json="tool_c_lehf20_r6.json", prefix="t20_", cfg="toolc20", stroke=0.024)}
TOOLC_GRIPPERS = tuple(TOOLC_VARIANTS)

# lid_common flap name -> (carton_sim flap group, side) ; and the outward unit vector of each flap in the Body frame.
# This is lid_common.FLAPS (axis / sign) re-expressed for carton_sim; test_arm_model.py checks it against lid_common when that is importable.
FLAP_GROUP = {"LidFront": ("fmaj", "+"), "LidBack": ("fmaj", "-"), "LidRight": ("fmin", "+"), "LidLeft": ("fmin", "-")}
FLAP_OUT_BODY = {"LidFront": (-1.0, 0.0, 0.0), "LidBack": (1.0, 0.0, 0.0), "LidRight": (0.0, 1.0, 0.0), "LidLeft": (0.0, -1.0, 0.0)}
BODY_FROM_CARTON_YAW_DEG = 90.0


# ------------------------------------------------------------------------------------------------ math
def opening_angle_deg(v_body, lid):
    """Opening angle (deg) of flap `lid` from v = free edge - hinge row (Body frame, the part of the flap that is perpendicular to the hinge matters):
    0 closed (v points to the box centre), 90 vertical, 180 flat outward, ~260 hanging against the wall. Wraps values below -20 deg by +360."""
    v = np.asarray(v_body, float)
    th = math.degrees(math.atan2(v[2], -(v @ np.array(FLAP_OUT_BODY[lid]))))
    return th + 360.0 if th < -20 else th


def rz(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def body_pose(cfg, box_pose, box_height):
    """(R, p) of world <- Body for box_pose = (x, y, yaw_deg); Body origin = table top + height / 2 (lid_common.box_T / BODY_Z)."""
    x, y, yaw = box_pose
    return rz(yaw), np.array([x, y, cfg["scene"]["table_top_z"] + box_height / 2])


def placement_for(cfg, box_pose, box_size):
    """carton_model placement dict. The carton mesh (mid-surface of the board, see carton_model) is centred on the Body origin in x/y and
    sits `radius + initial_gap` higher than the Body origin so that its bottom skin is `initial_gap` above the table."""
    c, sc = cfg["carton"], cfg["scene"]
    R, p = body_pose(cfg, box_pose, box_size[2])
    Rc = R @ rz(BODY_FROM_CARTON_YAW_DEG)
    pos = [p[0], p[1], sc["table_top_z"] + c["size"][2] / 2 + c["radius"] + c["initial_gap"]]     # mesh centre: bottom skin `initial_gap` above the table
    tx, ty = sc["table_xy"]
    hx, hy, hz = (v / 2 for v in sc["table_size"])
    return {"pos": pos, "quat": mat_to_quat(Rc).tolist(),
            "table": {"pos": [tx, ty, sc["table_top_z"] - hz], "size": [hx, hy, hz]}}


def episode_cfg(box_size, taped=False, crush=None, overrides=None, config_path=None, start_open=None):
    """carton.yaml with the dataset box size (meta.json box_size: length/width/height), untaped, crush on/off (None = leave the YAML value).
    start_open: {lid_common flap name: opening deg} flaps that start open (e.g. {"LidBack": 180}); default = all closed."""
    cfg = cm.load_config(config_path, overrides)
    if start_open:
        cfg["start_open"] = {f"{FLAP_GROUP[n][0]}{FLAP_GROUP[n][1]}": float(a) for n, a in start_open.items()}
    cm.apply_box_size(cfg, box_size["length"], box_size["width"], box_size["height"])
    top = cfg["scene"].get("lid_top_z")
    if top is not None:         # real closed-lid top (touched 1.0316 m in the world): choose the wall height so the major flaps' top surface lands there
        cfg["carton"]["size"][2] = cm.mid_height_for_lid_top(cfg, float(top) - cfg["scene"]["table_top_z"])
    cfg["taped"] = bool(taped)
    if crush is not None:
        cfg["crush"]["enabled"] = bool(crush)
    return cfg


# ------------------------------------------------------------------------------------------------ arm
def load_rig_arm():
    with open(os.path.join(ASSETS, "rig_v3_right_arm.json")) as f:
        return json.load(f)


def arm_base_pose(cfg, rig=None):
    """world <- arm_right/base_link (4x4) = USD pose at lift = slider = 0, moved by the (fixed) lift (z) and slider_right (x) values."""
    rig = rig or load_rig_arm()
    T = np.array(rig["bodies"][0]["world_T_rest"], float)
    T[0, 3] += cfg["arm"]["slider_right"]
    T[2, 3] += cfg["arm"]["lift"]
    T[:3, 3] += np.asarray(cfg["arm"].get("base_offset_world", [0.0, 0.0, 0.0]), float)       # e.g. post-v3 right-base calibration, see calib_base_offset_world
    return T


def calib_base_offset_world(current=None, old=None):
    """Offset (m, rig WORLD frame) to add to the rig-v3 right-arm base to get the base of the CURRENT real-cell calibration (`current`, default
    arm_assets/dual_arm_calibration_current.yaml, the round-2 bundle's refs/dual_arm_calibration.yaml) instead of the 2026-10-15 file the rig v3 USD was built
    from (`old`, default the repo's dual_arm_rig_v3/dual_arm_calibration_261016.yaml). Both give arm_right_base_link in the left-base frame; the rig
    world = left base rotated by -90 deg about z (build_v3.py: t_w_l = tf(LEFT_BASE_XYZ0 + lift, Rz(-90 deg))), so a shift (0, +15, +3) mm in the left
    frame is (+15, 0, +3) mm in the rig world. Rotation is unchanged between the two files (asserted)."""
    import yaml
    cur = yaml.safe_load(open(current or os.path.join(ASSETS, "dual_arm_calibration_current.yaml")))["dual_arm_calibration"]["arm_right_base"]
    old_p = old or os.path.join(HERE, "..", "lid_open_friend", "src", "igus_rebel_description", "urdf", "dual_arm_rig_v3", "dual_arm_calibration_261016.yaml")
    if not os.path.exists(old_p):
        old_p = os.path.join(ASSETS, "dual_arm_calibration_261016.yaml")
    old_c = yaml.safe_load(open(old_p))["dual_arm_calibration"]["arm_right_base"]
    assert np.allclose(cur["rpy"], old_c["rpy"]), "the two calibrations differ in rotation: not a pure translation correction"
    d_left = np.asarray(cur["xyz"], float) - np.asarray(old_c["xyz"], float)
    return rz(-90.0) @ d_left


def _cyl_quat(axis):
    # MuJoCo cylinder axis is local z; the USD cylinder axis token X/Y/Z
    q = {"Z": [1, 0, 0, 0], "X": [0.7071068, 0, 0.7071068, 0], "Y": [0.7071068, -0.7071068, 0, 0]}[axis]
    return np.array(q, float)


def _qmul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def add_arm(spec, cfg, gripper=None):
    """Add arm_right (+ gripper) to `spec`. Returns a dict with names. Collision geoms: contype 8 / conaffinity 0, so they collide with the
    carton (walls bit 1, flaps bits 2/4, all with conaffinity bit 8) and the table (bit 8) but never with each other."""
    ac = cfg["arm"]
    rig = load_rig_arm()
    gripper = gripper or ac["gripper"]
    spec.meshdir = ASSETS
    ct = ac["contact"]
    fr, sref = ct["friction"], ct["solref"]
    simp = list(ct["solimp"]) + [0.5, 2.0][: 5 - len(ct["solimp"])]
    T0 = arm_base_pose(cfg, rig)
    tree = {b["name"]: b for b in rig["bodies"]}
    bodies, added_meshes = {}, set()
    fl = {"gravcomp": 1.0 if ac.get("gravity_compensation", True) else 0.0}

    def add_geoms(body, b, collide):
        for v in b["visual"]:
            mn = PREFIX + os.path.basename(v["file"])[:-4]
            if mn not in added_meshes:
                spec.add_mesh(name=mn, file=v["file"])
                added_meshes.add(mn)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn, contype=0, conaffinity=0, group=1, rgba=v["rgba"])
        if not collide:
            return
        mode = ac.get("collision", "all")
        if mode == "gripper" and b["name"] not in GRIPPER_BODIES:
            return          # diagnostic mode: only the tool collides, the arm links are ghosts
        if mode == "forearm_ghost" and b["name"] in FOREARM_GHOSTS:
            return          # round 5: link4 / link5 / motor5 do not collide with the carton (their coarse USD primitives overlap the near lid by 12-18 mm); the tool, link6 and the rest still do
        for k, c in enumerate(b["collision"]):
            common = dict(contype=8, conaffinity=0, group=3, condim=3, friction=fr, solref=sref, solimp=simp,
                          rgba=[0.9, 0.2, 0.2, 0.25], name=f"{PREFIX}{b['name']}_col{k}", pos=c["pos"], quat=c["quat"])
            if c["type"] == "Cylinder":
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[c["radius"], c["height"] / 2, 0], **{**common, "quat": _qmul(c["quat"], _cyl_quat(c["axis"]))})
            elif c["type"] == "Cube":
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in c["size"]], **common)
            elif c["type"] == "Mesh":
                mn = PREFIX + os.path.basename(c["file"])[:-4]
                if mn not in added_meshes:
                    spec.add_mesh(name=mn, file=c["file"])
                    added_meshes.add(mn)
                # the extracted hull is already in the body frame: no extra pose
                common.update(pos=[0, 0, 0], quat=[1, 0, 0, 0])
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn, **common)

    def set_inertia(body, b):
        body.mass = max(b["mass"], 1e-6)
        body.ipos = b["com"]
        body.iquat = b["principal_axes"]
        body.inertia = np.maximum(b["diag_inertia"], 1e-9)
        body.explicitinertial = True

    assert gripper in GRIPPERS, f"arm.gripper must be one of {GRIPPERS}"
    for b in rig["bodies"]:
        name = b["name"]
        if name in GRIPPER_BODIES and gripper != "xeg32":
            continue
        if b["parent"] is None:
            parent = spec.worldbody
            pos, quat = T0[:3, 3], mat_to_quat(T0[:3, :3])
        else:
            parent = bodies[b["parent"]]
            pos, quat = b["pos"], b["quat"]
        body = parent.add_body(name=PREFIX + name, pos=pos, quat=quat, **fl)
        bodies[name] = body
        set_inertia(body, b)
        j = b.get("joint")
        if j and j["type"] != "PhysicsFixedJoint" and name != "xeg32_camera_mount_link":
            if j["type"] == "PhysicsRevoluteJoint":
                body.add_joint(name=j["name"], type=mujoco.mjtJoint.mjJNT_HINGE, axis=j["axis"], range=np.degrees(j["range"]),  # the spec compiler uses degrees
                               limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                               damping=0.0, armature=1e-3)
            else:   # prismatic carriage
                body.add_joint(name=j["name"], type=mujoco.mjtJoint.mjJNT_SLIDE, axis=j["axis"], range=j["range"],
                               limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=0.0, armature=ac["jaw"]["armature"])
        add_geoms(body, b, collide=True)
    out = {"bodies": {k: PREFIX + k for k in bodies}, "gripper": gripper}
    if gripper == "lehf20":
        out["bodies"]["lehf20"] = PREFIX + "lehf20"
        _add_lehf20(spec, bodies["link6"], cfg)
    elif gripper in TOOLC_GRIPPERS:
        for b in TOOLC_BODIES:
            out["bodies"][b] = PREFIX + b
        _add_tool_c(spec, bodies["link6"], cfg, gripper)
    return out


def lehf20_mount(cfg):
    """(R, t) of link6 <- CAD assembly frame of the SMC LEHF20K2-48 + finger v2 (asm20).
    ASSUMPTION (the real adapter / tool calibration is NOT in the bundle): the fingers point along `arm.lehf20.approach` (link6 frame), the jaws
    open along `arm.lehf20.spread`, and the fingertip centre sits at `arm.lehf20.tip_in_link6`. The default (approach = link6 +Z, tip 0.185 m) is
    inferred from the taught keyframes, see README "Tool mount". CAD frame: fingers point to -y_cad, jaws open along x_cad, z_cad = thickness,
    so link6 <- CAD has the columns [spread, -approach, -(spread x approach)] (a proper rotation)."""
    ac = cfg["arm"]
    lj = json.load(open(os.path.join(ASSETS, "lehf20.json")))
    a = np.array(ac["lehf20"]["approach"], float)
    sp = np.array(ac["lehf20"]["spread"], float)
    a, sp = a / np.linalg.norm(a), sp / np.linalg.norm(sp)
    assert abs(a @ sp) < 1e-9, "lehf20 approach and spread axes must be perpendicular"
    R = np.stack([sp, -a, -np.cross(sp, a)], axis=1)
    tip = np.array(lj["tip"][str(int(ac["lehf20_opening_mm"]))])
    t = np.array(ac["lehf20"]["tip_in_link6"], float) - R @ tip
    return R, t


def _add_lehf20(spec, link6, cfg):
    ac = cfg["arm"]
    lj = json.load(open(os.path.join(ASSETS, "lehf20.json")))
    o = int(ac["lehf20_opening_mm"])
    assert str(o) in lj["tip"], f"lehf20_opening_mm must be one of {lj['openings_mm']}"
    R, t = lehf20_mount(cfg)
    body = link6.add_body(name=PREFIX + "lehf20", pos=t, quat=mat_to_quat(R), gravcomp=1.0 if ac.get("gravity_compensation", True) else 0.0)
    # masses: ESTIMATES (SMC LEHF20K2-48 body ~0.3 kg, 2 jaws, 2 PLA fingers 27 g each from the CAD volume); only enters the drive gains
    body.mass, body.ipos, body.inertia, body.explicitinertial = 0.45, [0.1145, -0.03, -0.05], [4e-4, 1e-3, 1e-3], True
    ct = ac["contact"]
    simp = list(ct["solimp"]) + [0.5, 2.0][: 5 - len(ct["solimp"])]
    names = []
    for part in ("body", f"jaw1_open{o}", f"jaw2_open{o}", f"finger0_open{o}", f"finger1_open{o}"):
        key = "body" if part == "body" else part
        mn = PREFIX + "lehf20_" + part
        spec.add_mesh(name=mn, file=lj["parts"][key].replace("meshes/", "meshes/"))
        col = [0.75, 0.75, 0.78, 1.0] if part == "body" else ([0.2, 0.2, 0.2, 1.0] if part.startswith("jaw") else [0.2, 0.55, 0.9, 1.0])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn, contype=0, conaffinity=0, group=1, rgba=col)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn, contype=8, conaffinity=0, group=3, condim=3, friction=ct["friction"],
                      solref=ct["solref"], solimp=simp, name=f"{PREFIX}lehf20_{part}_col", rgba=[0.9, 0.2, 0.2, 0.25])
        names.append(PREFIX + "lehf20")
    return {"lehf20_body": PREFIX + "lehf20"}


def load_tool_c(gripper="tool_c_lehf20"):
    with open(os.path.join(ASSETS, TOOLC_VARIANTS[gripper]["json"])) as f:
        return json.load(f)


def toolc_opening_mm(ac, gripper):
    """Total jaw opening (mm) configured for a tool C variant, clamped to the gripper's range (0 .. 2 x stroke per side)."""
    v = TOOLC_VARIANTS[gripper]
    return float(np.clip(float(ac[v["cfg"]]["opening_mm"]), 0.0, 2e3 * v["stroke"]))


JAW_MODES = ("hold_opening", "closed")


def jaw_mode(ac, gripper):
    """`hold_opening` = jaws held at a rigid position (`opening_mm`, rounds 1-4) | `closed` = jaws commanded to fully closed with a limited force (round 5; the operator's flap demos
    were done with the gripper closed). Only the tool C variants have the option; everything else is `hold_opening`. A missing key = hold_opening."""
    if gripper not in TOOLC_GRIPPERS:
        return "hold_opening"
    mode = ac[TOOLC_VARIANTS[gripper]["cfg"]].get("jaw_mode", "hold_opening")
    assert mode in JAW_MODES, f"jaw_mode must be one of {JAW_MODES}"
    return mode


def jaw_grip_force_n(ac, gripper):
    """Force limit (N) of each jaw actuator in `closed` mode = the clamping force between the two fingers (LEHF10K2-32: a few N .. ~14 N, `arm.toolc10.grip_force_n`)."""
    return float(ac[TOOLC_VARIANTS[gripper]["cfg"]].get("grip_force_n", 10.0))


def jaw_touch_q(gripper):
    """Jaw joint position (m, per side) at which the two finger pads just touch (gap 0): the CAD 'open0' pose has the fingers overlapping by |gap0| (-4.83 mm), so q = |gap0| / 2."""
    gap0 = load_tool_c(gripper)["tip_mm"]["0"]["gap_mm"]
    return max(0.0, -0.5e-3 * float(gap0))


def tool_c_tip_in_link6(opening_mm=None, gripper="tool_c_lehf20"):
    """Fingertip centre (m, link6 frame) of tool C: the middle of the two fingers' tip faces (x: the tip face, y: midway between the inner faces, z: middle of the
    tip face's height). Independent of the jaw opening (the jaws open symmetrically). From the CAD through F -> link6 (extract_tool_c.py)."""
    tj = load_tool_c(gripper)["tip_mm"]
    return np.array(tj[str(int(round(opening_mm if opening_mm is not None else 0)))]["tip_center_mm"], float) * 1e-3


def _principal(I):
    w, V = np.linalg.eigh(np.asarray(I, float))
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1
    return np.maximum(w, 1e-9), mat_to_quat(V)


def _add_tool_c(spec, link6, cfg, gripper="tool_c_lehf20"):
    """The operator's current real tool (round-2 `tool_c_assembly`), already in the link6 frame (arm_assets/extract_tool_c.py applies
    F -> igus_tool0 -> link6): ONE static body welded to link6 (holder flange, knife holder, cover plate, knife, Gemini 305 + bracket/cradle, Yahboom camera
    + mount/cradle, SMC LEHF20K2-48 body) and two jaw bodies (jaw + printed finger v2) on prismatic joints along link6 +y (jaw1) / -y (jaw2), 0..24 mm each,
    zero = the 'open0' CAD pose. Visual = the decimated CAD meshes, collision = a few convex pieces per part (contype 8, same contact parameters as the rest of
    the arm).
    gripper = "tool_c_lehf10": the same with the SMC LEHF10K2-32 (arm_assets/extract_tool_c_lehf10.py, npz of the round-3 bundle, 16 mm per side); the optional flap
    paddle (`arm.toolc10.paddle`, default false) is added to the static body only when asked for."""
    ac = cfg["arm"]
    var = TOOLC_VARIANTS[gripper]
    tj = load_tool_c(gripper)
    ct = ac["contact"]
    simp = list(ct["solimp"]) + [0.5, 2.0][: 5 - len(ct["solimp"])]
    gc = 1.0 if ac.get("gravity_compensation", True) else 0.0
    cols = {"static": [0.85, 0.55, 0.2, 1.0], "jaw1": [0.2, 0.2, 0.25, 1.0], "jaw2": [0.2, 0.2, 0.25, 1.0]}
    bodies = {}
    for bn in TOOLC_BODIES:
        key = "static" if bn == "toolc" else bn[len("toolc_"):]
        b = link6.add_body(name=PREFIX + bn, pos=[0, 0, 0], quat=[1, 0, 0, 0], gravcomp=gc)
        bi = tj["bodies"][key]
        w, q = _principal(bi["inertia_about_com"])
        # the inertia tensor is about the COM and given in link6 axes (the body frame has identity orientation)
        b.mass, b.ipos, b.iquat, b.inertia, b.explicitinertial = bi["mass"], bi["com"], q, w, True
        bodies[key] = b
        if key != "static":
            sign = 1.0 if key == "jaw1" else -1.0
            b.add_joint(name=PREFIX + f"toolc_{key}_joint", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0.0, sign, 0.0], range=[0.0, var["stroke"]],
                        limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=0.0, armature=ac["jaw"]["armature"])
    for name, p in tj["parts"].items():
        if name in tj.get("optional", ()) and not ac.get(var["cfg"], {}).get(name, False):
            continue
        body = bodies[p["body"]]
        mn = PREFIX + var["prefix"] + name
        spec.add_mesh(name=mn, file=p["vis"])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mn, contype=0, conaffinity=0, group=1, rgba=cols[p["body"]] if "finger" not in name else [0.12, 0.12, 0.12, 1.0])
        for i, f in enumerate(p["col"]):
            cn = f"{PREFIX}{var['prefix']}{name}_c{i}"
            spec.add_mesh(name=cn, file=f)
            ctype, caff = 8, 0
            if jaw_mode(ac, gripper) == "closed" and name.startswith("finger_"):
                # closed gripper: the two fingers must collide with EACH OTHER (all other arm geoms never collide with each other): finger_0 contype 8 / conaffinity 16,
                # finger_1 contype 8|16 / conaffinity 0 -> pair (f1, f0) collides; each finger still collides with the carton (bit 8) and with nothing else of the arm
                ctype, caff = (8, 16) if name == "finger_0" else (24, 0)
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=cn, contype=ctype, conaffinity=caff, group=3, condim=3, friction=ct["friction"],
                          solref=ct["solref"], solimp=simp, name=cn + "_col", rgba=[0.9, 0.2, 0.2, 0.25])
    return bodies


def add_actuators(spec, cfg, gripper=None):
    """position actuators on the 6 joints (+ the two jaws). Gains are placeholders, tune_gains() sets them from the inertia after compile."""
    ac = cfg["arm"]
    for i, jn in enumerate(JOINT_NAMES):
        f = ac["joint_force_limit"][i]
        spec.add_actuator(name=f"act_{jn}", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                          biastype=mujoco.mjtBias.mjBIAS_AFFINE, gainprm=[1.0] + [0] * 9, biasprm=[0, -1.0, -0.1] + [0] * 7,
                          forcerange=[-f, f], forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE)
    jw = ac["jaw"]
    gripper = gripper or ac["gripper"]
    closed = jaw_mode(ac, gripper) == "closed"
    fmax = jaw_grip_force_n(ac, gripper) if closed else jw["force_limit"]
    for jn in JAW_JOINTS + TOOLC_JAW_JOINTS:
        if spec.joint(jn) is None:
            continue
        f = fmax if jn in TOOLC_JAW_JOINTS else jw["force_limit"]
        spec.add_actuator(name=f"act_{jn}", target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                          biastype=mujoco.mjtBias.mjBIAS_AFFINE, gainprm=[jw["kp"]] + [0] * 9, biasprm=[0, -jw["kp"], -jw["kv"]] + [0] * 7,
                          forcerange=[-f, f], forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE)
    if closed and ac[TOOLC_VARIANTS[gripper]["cfg"]].get("jaw_couple", True):
        # the SMC LEHF drives both jaws from one motor (symmetric opening): q_jaw1 = q_jaw2 (soft equality); a side load on the closed prong is carried by the mechanism
        # instead of sliding both jaws sideways by the finger-contact gap.
        eq = spec.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_JOINT
        eq.objtype = mujoco.mjtObj.mjOBJ_JOINT
        eq.name1, eq.name2 = TOOLC_JAW_JOINTS
        eq.data[:5] = [0.0, 1.0, 0.0, 0.0, 0.0]
        eq.solref[:] = [0.004, 1.0]
        eq.solimp[:5] = [0.99, 0.999, 0.0005, 0.5, 2.0]


# ------------------------------------------------------------------------------------------------ scene
class ArmScene:
    """model + data + all the bookkeeping the replay needs."""

    def __init__(self, cfg, box_pose, box_size, gripper=None, camera=True):
        self.cfg, self.box_pose, self.box_size = cfg, tuple(box_pose), dict(box_size)
        self.ac = cfg["arm"]
        gripper = gripper or self.ac["gripper"]
        size = (box_size["length"], box_size["width"], box_size["height"])
        self.R_body, self.p_body = body_pose(cfg, self.box_pose, box_size["height"])
        self.placement = placement_for(cfg, self.box_pose, size)
        self.spec = cm.build_spec(cfg, "flap", self.placement)
        self.names = add_arm(self.spec, cfg, gripper)
        add_actuators(self.spec, cfg, gripper)
        self._add_scene_extras(camera)
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.dt = m.opt.timestep
        self.qadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINT_NAMES])
        self.dadr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINT_NAMES])
        self.act_arm = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in JOINT_NAMES])
        self.jaw_j = [j for j in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JAW_JOINTS + TOOLC_JAW_JOINTS) if j >= 0]      # empty for lehf20 (fixed fingers)
        self.act_jaw = [a for a in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in JAW_JOINTS + TOOLC_JAW_JOINTS) if a >= 0]
        self.jr = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINT_NAMES])
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.arm_body_ids = {bid(v) for k, v in self.names["bodies"].items()}
        self.gripper_body_ids = {bid(PREFIX + k) for k in GRIPPER_BODIES + ("lehf20",) + TOOLC_BODIES if bid(PREFIX + k) >= 0}
        self.gripper = self.names["gripper"]
        gb = m.geom_bodyid
        self.arm_geoms = np.array([g for g in range(m.ngeom) if gb[g] in self.arm_body_ids and m.geom_contype[g] != 0])
        self.gripper_geoms = np.array([g for g in range(m.ngeom) if gb[g] in self.gripper_body_ids and m.geom_contype[g] != 0])
        self.table_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self.link6_body = bid(PREFIX + "link6")
        # flex bookkeeping
        self.flex = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, n) for n in ("carton", "fmaj", "fmin")}
        self.carton_flexes = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, n) for n in ("carton", "fmaj", "fmin", "cpl")} - {-1}
        _, self.ginfo = cm.carton_groups(cfg)
        self._flap_sets()
        self.tcp_in_link6 = self._tcp()
        self.tcp_site = None

    # -- construction helpers
    def _add_scene_extras(self, camera):
        wb = self.spec.worldbody
        self.spec.visual.global_.offwidth, self.spec.visual.global_.offheight = 1280, 720
        wb.add_light(pos=[0.3, -0.2, 2.5], dir=[0, -0.1, -1], diffuse=[0.5, 0.5, 0.5])
        # round 6: white boards standing on the table around the box (cfg scene.boards = [{a: [x, y], b: [x, y], height, thickness}], world frame, vertical plates between a and b);
        # visual + collision with the ARM only (contype 0 / conaffinity 8, like the table: the carton flaps do not collide with them)
        for k, b in enumerate(self.cfg["scene"].get("boards") or []):
            a_, b_ = np.array(b["a"], float), np.array(b["b"], float)
            ln, yaw = float(np.linalg.norm(b_ - a_)), math.atan2(b_[1] - a_[1], b_[0] - a_[0])
            h, th = float(b.get("height", 0.6)), float(b.get("thickness", 0.01))
            c = 0.5 * (a_ + b_)
            wb.add_geom(name=f"board{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[ln / 2, th / 2, h / 2], pos=[c[0], c[1], self.cfg["scene"]["table_top_z"] + h / 2],
                        quat=mat_to_quat(rz(math.degrees(yaw))), rgba=[0.93, 0.93, 0.95, 1.0], contype=0, conaffinity=8, condim=3, friction=[0.5, 0.005, 0.0001])

    def _flap_sets(self):
        info = self.ginfo
        n = len(info["roots"]["fmaj"]) // 2
        nm = len(info["roots"]["fmin"]) // 2
        # carton group / side -> (flex name, free edge ids, root ids)
        g = {("fmaj", "+"): ("fmaj", info["flap_free_edge"], info["roots"]["fmaj"][n:]),
             ("fmaj", "-"): ("fmaj", info["flap_free_edge_m"], info["roots"]["fmaj"][:n]),
             ("fmin", "+"): ("fmin", info["minor_free_edge"], info["roots"]["fmin"][nm:]),
             ("fmin", "-"): ("fmin", info["minor_free_edge_m"], info["roots"]["fmin"][:nm])}
        self.flap_sets = {}
        for lid, key in FLAP_GROUP.items():
            fname, free, roots = g[key]
            f = self.flex[fname]
            a = int(self.model.flex_vertadr[f])
            self.flap_sets[lid] = (a + np.array(free), a + np.array(roots))

    def _tcp(self):
        t = self.ac.get("tcp_in_link6")
        if t is None and self.gripper == "lehf20":
            t = self.ac["lehf20"]["tip_in_link6"]
        if t is None and self.gripper in TOOLC_GRIPPERS:
            t = tool_c_tip_in_link6(0, self.gripper)
        if t is not None:
            return np.array(t, float)
        return None     # resolved by jaw_tip_midpoint() once the model is built

    # -- state helpers
    def set_arm_q(self, q):
        self.data.qpos[self.qadr] = q
        self.data.ctrl[self.act_arm] = q

    def jaw_mode(self):
        return jaw_mode(self.ac, self.gripper)

    def jaw_hold(self):
        """Joint position the jaws start at / are held at: xeg32 = `arm.gripper_hold` (the dataset's), tool C `hold_opening` = half the total opening (`arm.toolc.opening_mm` /
        `arm.toolc10.opening_mm`) per jaw; tool C `closed` = the position where the finger pads touch (`jaw_touch_q`, the force-limited command then presses them together)."""
        if self.gripper in TOOLC_GRIPPERS:
            if self.jaw_mode() == "closed":
                return jaw_touch_q(self.gripper)
            return 0.5e-3 * toolc_opening_mm(self.ac, self.gripper)
        return self.ac["gripper_hold"]

    def jaw_ctrl(self):
        """Position command of the jaw actuators: = jaw_hold() except in `closed` mode, where it is 0 (fully closed, the actuator saturates at `arm.toolc10.grip_force_n`)."""
        return 0.0 if (self.gripper in TOOLC_GRIPPERS and self.jaw_mode() == "closed") else self.jaw_hold()

    def set_jaws(self, hold=None, ctrl=None):
        """No arguments: the configured start / command (`jaw_hold()` / `jaw_ctrl()`, depends on `jaw_mode`); with `hold` only: that position, held rigidly (command = position)."""
        if hold is None:
            hold, ctrl = self.jaw_hold(), (self.jaw_ctrl() if ctrl is None else ctrl)
        elif ctrl is None:
            ctrl = hold
        for j, a in zip(self.jaw_j, self.act_jaw):
            self.data.qpos[self.model.jnt_qposadr[j]] = hold
            self.data.ctrl[a] = ctrl

    def link6_world(self):
        d = self.data
        return d.xpos[self.link6_body].copy(), d.xmat[self.link6_body].reshape(3, 3).copy()

    def world_to_body(self, P):
        return (np.asarray(P) - self.p_body) @ self.R_body

    def verts(self, flex_name):
        f = self.flex[flex_name]
        a, n = int(self.model.flex_vertadr[f]), int(self.model.flex_vertnum[f])
        return self.data.flexvert_xpos[a:a + n]

    def flap_angles(self):
        """{lid name: opening angle deg} in lid_common's convention: 0 closed, 90 vertical, 180 flat outward, ~260 hanging on the wall."""
        out = {}
        allv = {n: self.verts(n) for n in ("fmaj", "fmin")}
        for lid, (free, roots) in self.flap_sets.items():
            V = allv[FLAP_GROUP[lid][0]]
            a = int(self.model.flex_vertadr[self.flex[FLAP_GROUP[lid][0]]])
            v = self.world_to_body(V[free - a].mean(0)) - self.world_to_body(V[roots - a].mean(0))
            out[lid] = opening_angle_deg(v, lid)
        return out

    def carton_wall_vertices(self):
        return self.verts("carton")

    def settle(self, T, hold_q=None):
        n = int(T / self.dt)
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    # -- gains
    def tune_gains(self, q_poses):
        """kp/kv of the six joint position actuators from the joint-space inertia: I_eff(joint) = max over the given poses (and +-0.4 rad
        perturbations of joints 2/3/5, which change the reflected inertia most) of the diagonal of M; kp = I w^2, kv = 2 zeta I w."""
        m, d = self.model, self.data
        w = 2 * math.pi * self.ac["natural_freq_hz"]
        zeta = self.ac["damping_ratio"]
        I = np.zeros(6)
        dd = mujoco.MjData(m)
        e, res = np.zeros(m.nv), np.zeros(m.nv)
        perts = [np.zeros(6)] + [np.eye(6)[j] * s for j in (1, 2, 4) for s in (0.4, -0.4)]
        for q_ref in np.atleast_2d(q_poses):
            for dq in perts:
                dd.qpos[:] = d.qpos
                dd.qpos[self.qadr] = np.clip(np.asarray(q_ref) + dq, self.jr[:, 0] + 1e-3, self.jr[:, 1] - 1e-3)
                mujoco.mj_forward(m, dd)
                for i, j in enumerate(self.dadr):          # diagonal of the joint-space inertia: (M e_j)_j
                    e[:] = 0.0
                    e[j] = 1.0
                    mujoco.mj_mulM(m, dd, res, e)
                    I[i] = max(I[i], res[j])
        kp, kv = I * w * w, 2 * zeta * I * w
        for i, a in enumerate(self.act_arm):
            m.actuator_gainprm[a, 0] = kp[i]
            m.actuator_biasprm[a, :3] = [0, -kp[i], -kv[i]]
        self.kp, self.kv, self.I_eff = kp, kv, I
        return kp, kv

    # -- TCP / gripper geometry
    def _jaw_geoms(self):
        """The two jaw/finger collision geoms (left, right = +y, -y in link6)."""
        m = self.model
        if self.gripper in TOOLC_GRIPPERS:
            pf = TOOLC_VARIANTS[self.gripper]["prefix"]
            return [[g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(f"{PREFIX}{pf}finger_{k}_c")] for k in (0, 1)]
        if self.gripper == "lehf20":
            o = int(self.ac["lehf20_opening_mm"])
            return [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{PREFIX}lehf20_finger{k}_open{o}_col") for k in (0, 1)]
        return [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{PREFIX}xeg32_{s}_carriage_link_col0") for s in ("left", "right")]

    def _geom_world_verts(self, g):
        if isinstance(g, (list, tuple)):               # several convex pieces (tool C fingers)
            return np.vstack([self._geom_world_verts(x) for x in g])
        m, d = self.model, self.data
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        return d.geom_xpos[g] + np.array(m.mesh_vert[a:a + n]) @ d.geom_xmat[g].reshape(3, 3).T

    def tcp_world(self):
        """TCP (world): `arm.tcp_in_link6` if given, else the midpoint of the two jaw tips = (jaw hull extreme along the jaw direction,
        centred between the jaws), found in the link6 frame at the current state."""
        p6, R6 = self.link6_world()
        if self.tcp_in_link6 is None:
            self.tcp_in_link6 = self._auto_tcp()
        return p6 + R6 @ self.tcp_in_link6

    def _auto_tcp(self):
        d, m = self.data, self.model
        keep = d.qpos.copy()
        d.qpos[self.qadr] = 0.0
        mujoco.mj_kinematics(m, d)
        p6, R6 = self.link6_world()
        V = np.vstack([(self._geom_world_verts(g) - p6) @ R6 for g in self._jaw_geoms()])
        d.qpos[:] = keep
        mujoco.mj_kinematics(m, d)
        xmin = V[:, 0].min()
        tip = V[V[:, 0] < xmin + 0.002]               # the tip face (last 2 mm of the jaws)
        return np.array([xmin, 0.5 * (V[:, 1].min() + V[:, 1].max()), tip[:, 2].mean()])

    def jaw_gap_mm(self):
        """Gap between the inner faces of the two jaws / fingers along their spread axis (link6 Y for the XEG-32, arm.lehf20.spread), mm."""
        p6, R6 = self.link6_world()
        gl, gr = self._jaw_geoms()
        ax = np.array([0.0, 1.0, 0.0]) if self.gripper in ("xeg32",) + TOOLC_GRIPPERS else np.array(self.ac["lehf20"]["spread"], float)
        yl = ((self._geom_world_verts(gl) - p6) @ R6) @ ax
        yr = ((self._geom_world_verts(gr) - p6) @ R6) @ ax
        if yl.mean() < yr.mean():
            yl, yr = yr, yl
        return float((yl.min() - yr.max()) * 1e3)


def slice_convex(V, axis, value):
    """Intersection of the convex hull of the points V (n x 3) with the plane coord[axis] = value: the polygon's vertices (m x 3), or an empty array."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(V)
    edges = set()
    for tri in h.simplices:
        for a, b in ((0, 1), (1, 2), (0, 2)):
            edges.add((min(tri[a], tri[b]), max(tri[a], tri[b])))
    pts = []
    for a, b in edges:
        ua, ub = V[a, axis] - value, V[b, axis] - value
        if ua == 0:
            pts.append(V[a])
        if ua * ub < 0:
            t = ua / (ua - ub)
            pts.append(V[a] + t * (V[b] - V[a]))
    return np.array(pts).reshape(-1, 3)


def prong_geometry(sc, depths_mm=(0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0)):
    """Cross-section of the finger prong (both fingers, in the CURRENT jaw state) in the link6 frame at planes x6 = tip + depth (the fingers point along link6 -x):
    for every depth the extent along link6 y (the jaw spread axis: total width of the two fingers side by side) and along link6 z (finger thickness / height),
    from slicing the convex collision pieces. Also the gap between the finger pads at the tip face."""
    p6, R6 = sc.link6_world()
    pieces = [(sc._geom_world_verts(g) - p6) @ R6 for gl in sc._jaw_geoms() for g in gl]
    xtip = min(V[:, 0].min() for V in pieces)
    out = dict(tip_x6_mm=xtip * 1e3, gap_mm=sc.jaw_gap_mm(), sections=[])
    for dpt in depths_mm:
        pts = [slice_convex(V, 0, xtip + dpt * 1e-3) for V in pieces]
        pts = np.vstack([q for q in pts if len(q)]) if any(len(q) for q in pts) else np.zeros((0, 3))
        if len(pts) == 0:
            continue
        out["sections"].append(dict(depth_mm=dpt, width_y_mm=float((pts[:, 1].max() - pts[:, 1].min()) * 1e3), thickness_z_mm=float((pts[:, 2].max() - pts[:, 2].min()) * 1e3),
                                    y_range_mm=[float(pts[:, 1].min() * 1e3), float(pts[:, 1].max() * 1e3)], z_range_mm=[float(pts[:, 2].min() * 1e3), float(pts[:, 2].max() * 1e3)]))
    return out


def build_arm_scene(box_pose, box_size, taped=False, crush=None, overrides=None, gripper=None, config_path=None, start_open=None):
    cfg = episode_cfg(box_size, taped=taped, crush=crush, overrides=overrides, config_path=config_path, start_open=start_open)
    return ArmScene(cfg, box_pose, box_size, gripper=gripper)
