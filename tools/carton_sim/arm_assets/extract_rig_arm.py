#!/usr/bin/env python3
"""Extract the right arm (arm_right_joint1..6 + XEG-32 gripper) of the dataset rig (dual_arm_rig_v3.usda, which sublayers
dual_arm_rig_v2.usda) into rig_v3_right_arm.json + meshes/*.stl, the inputs of ../arm_model.py.
Needs usd-core, trimesh, fast-simplification (NOT needed to run the sim, only to regenerate these assets):

    python extract_rig_arm.py --usd <.../urdf/dual_arm_rig_v3/dual_arm_rig_v3.usda> --out .

Everything is read at the USD rest pose (all arm joints 0, lift = slider = 0). The USD stores revolute limits in DEGREES
(UsdPhysics convention); they are converted to radians here.
"""
import argparse
import json
import os

import numpy as np
import trimesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics

ARM = "/World/dual_arm_rig/arm_right"
JOINTS = "/World/dual_arm_rig/Joints"
BODIES = ["base_link", "motor1", "link1", "motor2", "link2", "motor3", "link3", "motor4", "link4", "motor5", "link5", "link6",
          "xeg32_base_link", "xeg32_left_carriage_link", "xeg32_right_carriage_link", "xeg32_camera_mount_link"]
VIS_TRIS = {"base_link": 1500, "motor": 600, "link": 1500, "xeg": 1500}   # decimation target per mesh part (triangles)


def T(m):
    return np.array(m).T          # Gf.Matrix4d is row-vector convention


def qwxyz(q):
    im = q.GetImaginary()
    return [q.GetReal(), im[0], im[1], im[2]]


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_quat(R):
    from scipy.spatial.transform import Rotation as Rot
    x, y, z, w = Rot.from_matrix(R).as_quat()
    return [w, x, y, z]


def mesh_of(prim, M_to_body):
    m = UsdGeom.Mesh(prim)
    pts = np.array(m.GetPointsAttr().Get(), dtype=float)
    cnt, idx = np.array(m.GetFaceVertexCountsAttr().Get()), np.array(m.GetFaceVertexIndicesAttr().Get())
    tris, o = [], 0
    for c in cnt:
        for k in range(1, c - 1):
            tris.append([idx[o], idx[o + k], idx[o + k + 1]])
        o += c
    pts = pts @ M_to_body[:3, :3].T + M_to_body[:3, 3]
    col = m.GetDisplayColorAttr().Get()
    return pts, np.array(tris), (list(col[0]) if col else [0.5, 0.5, 0.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", required=True)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    st = Usd.Stage.Open(a.usd)
    xc = UsdGeom.XformCache()
    os.makedirs(os.path.join(a.out, "meshes"), exist_ok=True)

    prim = {}
    for p in Usd.PrimRange(st.GetPrimAtPath(ARM)):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            prim[p.GetName()] = p
    Tw = {n: T(xc.GetLocalToWorldTransform(p)) for n, p in prim.items()}
    jprims = {p.GetName(): p for p in st.GetPrimAtPath(JOINTS).GetChildren()}

    def jinfo(p):
        d = {"type": p.GetTypeName(), "b0": str(p.GetRelationship("physics:body0").GetTargets()[0]).split("/")[-1],
             "b1": str(p.GetRelationship("physics:body1").GetTargets()[0]).split("/")[-1]}
        for k in ("localPos0", "localPos1"):
            d[k] = list(p.GetAttribute("physics:" + k).Get())
        for k in ("localRot0", "localRot1"):
            q = p.GetAttribute("physics:" + k).Get()
            d[k] = qwxyz(q)
        for k in ("axis", "lowerLimit", "upperLimit"):
            at = p.GetAttribute("physics:" + k)
            d[k] = at.Get() if at and at.HasValue() else None
        for k in ("stiffness", "damping", "maxForce"):
            sfx = "angular" if p.GetTypeName() == "PhysicsRevoluteJoint" else "linear"
            at = p.GetAttribute(f"drive:{sfx}:physics:{k}")
            d["drive_" + k] = at.Get() if at and at.HasValue() else None
        return d

    def jT(p):   # joint frame in body0 / body1
        pos0, q0, pos1, q1 = (np.array(p[k]) for k in ("localPos0",)) if False else (None,) * 4
    bodies = []
    parent_of = {}
    joint_of = {}            # child body -> (joint name, info, fixed?)
    for name, p in jprims.items():
        if not name.startswith("arm_right") or name == "arm_right_mount":
            continue
        info = jinfo(p)
        parent_of[info["b1"]] = info["b0"]
        joint_of[info["b1"]] = (name, info)
    # the gripper joints of arm_right: xeg32_mount_joint (fixed), left/right carriage (prismatic), camera mount fixed
    for name in BODIES[1:]:
        assert name in parent_of, name
    for name in BODIES:
        p = prim[name]
        out = {"name": name}
        mass = UsdPhysics.MassAPI(p)
        out["mass"] = float(mass.GetMassAttr().Get())
        out["com"] = list(map(float, mass.GetCenterOfMassAttr().Get()))
        out["diag_inertia"] = list(map(float, mass.GetDiagonalInertiaAttr().Get()))
        out["principal_axes"] = qwxyz(mass.GetPrincipalAxesAttr().Get())
        if name == "base_link":
            out["parent"] = None
            out["world_T_rest"] = Tw[name].tolist()          # at lift = slider = 0
        else:
            par = parent_of[name]
            jname, ji = joint_of[name]
            out["parent"] = par
            Tpc = np.linalg.inv(Tw[par]) @ Tw[name]            # child frame in parent frame at q = 0
            # consistency: joint frame via body0 = joint frame via body1 at rest
            def frame(pos, q):
                F = np.eye(4); F[:3, :3] = quat_mat(q); F[:3, 3] = pos; return F
            F0, F1 = frame(ji["localPos0"], ji["localRot0"]), frame(ji["localPos1"], ji["localRot1"])
            err = np.abs(F0 @ np.linalg.inv(F1) - Tpc).max()
            assert err < 1e-5, (name, err)
            out["pos"], out["quat"] = Tpc[:3, 3].tolist(), mat_quat(Tpc[:3, :3])
            out["joint"] = {"name": jname, "type": ji["type"]}
            if ji["type"] != "PhysicsFixedJoint":
                ax = {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[ji["axis"]]
                ax_body = quat_mat(ji["localRot1"]) @ np.array(ax, float)      # axis in the CHILD body frame
                ax_par = quat_mat(ji["localRot0"]) @ np.array(ax, float)
                chk = np.abs(Tpc[:3, :3] @ ax_body - Tpc[:3, :3] @ Tpc[:3, :3].T @ ax_par).max()
                out["joint"]["axis"] = ax_body.round(9).tolist()
                out["joint"]["pos_in_child"] = list(ji["localPos1"])
                lo, hi = ji["lowerLimit"], ji["upperLimit"]
                if ji["type"] == "PhysicsRevoluteJoint":
                    lo, hi = np.radians(lo), np.radians(hi)
                out["joint"]["range"] = [float(lo), float(hi)]
                out["joint"]["drive"] = {k: ji["drive_" + k] for k in ("stiffness", "damping", "maxForce")}
        # collision prims (primitive / mesh) in the body frame
        colls = []
        for c in Usd.PrimRange(p):
            if c.GetParent() != p or not c.HasAPI(UsdPhysics.CollisionAPI):
                continue
            Mc = T(xc.GetLocalToWorldTransform(c)); Mb = np.linalg.inv(Tw[name]) @ Mc
            t = c.GetTypeName()
            d = {"type": t, "pos": Mb[:3, 3].tolist(), "quat": mat_quat(Mb[:3, :3] / np.linalg.norm(Mb[:3, 0]))}
            if t == "Cylinder":
                d.update(radius=float(c.GetAttribute("radius").Get()), height=float(c.GetAttribute("height").Get()),
                         axis=str(c.GetAttribute("axis").Get()))
            elif t == "Cube":
                sc = np.array([np.linalg.norm(Mb[:3, i]) for i in range(3)]) * float(c.GetAttribute("size").Get())
                d["size"] = sc.tolist()
            elif t == "Mesh":
                pts, tris, _ = mesh_of(c, Mb)
                fn = f"meshes/{name}_coll.stl"
                hull = trimesh.Trimesh(pts, tris).convex_hull
                hull.export(os.path.join(a.out, fn))
                d.update(file=fn, approx=str(UsdPhysics.MeshCollisionAPI(c).GetApproximationAttr().Get()), n_hull_faces=len(hull.faces))
            colls.append(d)
        out["collision"] = colls
        # visual: the instanceable child references /World/ArmLinkPrototypes/<name>; every part_NN mesh
        vis = []
        proto = st.GetPrimAtPath(f"/World/ArmLinkPrototypes/{name}")
        inst = [c for c in p.GetChildren() if c.GetName() == name][0]
        Mi = np.linalg.inv(Tw[name]) @ T(xc.GetLocalToWorldTransform(inst))
        for k, part in enumerate(Usd.PrimRange(proto, Usd.PrimAllPrimsPredicate)):
            if part.GetTypeName() != "Mesh":
                continue
            pts, tris, col = mesh_of(part, Mi)
            m = trimesh.Trimesh(pts, tris, process=True)
            kind = "base_link" if name == "base_link" else ("motor" if name.startswith("motor") else "link" if name.startswith("link") else "xeg")
            tgt = VIS_TRIS[kind]
            if len(m.faces) > tgt:
                m = m.simplify_quadric_decimation(face_count=tgt)
            fn = f"meshes/{name}_vis{len(vis):02d}.stl"
            m.export(os.path.join(a.out, fn))
            vis.append({"file": fn, "rgba": [round(float(c), 3) for c in col] + [1.0], "n_faces": len(m.faces)})
        out["visual"] = vis
        bodies.append(out)

    doc = {"source": os.path.basename(a.usd) + " (sublayers dual_arm_rig_v2.usda)", "units": "m, rad, kg; USD rest pose",
           "lift_joint": {"axis": [0, 0, 1], "range": [-0.6235, 0.6265], "usd_target_default": -0.2},
           "slider_right_joint": {"axis": [1, 0, 0], "range": [0.0, 0.26]},
           "bodies": bodies}
    json.dump(doc, open(os.path.join(a.out, "rig_v3_right_arm.json"), "w"), indent=1)
    print("wrote", os.path.join(a.out, "rig_v3_right_arm.json"), "bodies", len(bodies))


if __name__ == "__main__":
    main()
