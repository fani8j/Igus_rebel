#!/usr/bin/env python3
"""cuRobo robot / world description of the D200 dual-arm medicine robot for the cuMotion / cuRobo transits of the T2 sample pick (simulation only).  NEW file.

* kinematics: /home/farhan/.cache_medicine_scratch/medicine_v7.urdf, base_link `world`, ee links = the two TCPs, cspace = the 12 arm joints; lift / sliders / fingers are locked at the plan values;
* collision spheres: our OWN conservative cover of the URDF collision geometry (the same primitives / convex hulls the own checker samples, tools/robot_kin.py): k-means patches of the surface, each patch
  covered by one sphere whose centre is moved inwards (excess over the surface ~0.5 R_c).  cuRobo's own fit_spheres_to_mesh() fills the volume with INNER spheres that leave the corners uncovered (measured gaps
  of 50-120 mm), which is not conservative enough for a 15 mm clearance rule;
* static robot parts (AMR box, stand, camera riser / boom / body, lift, sliders) are WORLD obstacles (cuboids / convex-hull meshes) at the plan lift height;
* the 98-object MoveIt scene (cabinet parts, neighbour cartons, stock blocks, target) are world cuboids (oriented, cabinet yaw).
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.cluster.vq import kmeans2
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robot_kin as rk  # noqa: E402
import suction_variant  # noqa: E402

URDF = str(suction_variant.URDF)                       # medicine_v7.urdf; opt-in MEDBOX_SUCTION=v8
ARMS = ('left', 'right')
ARM_J = {s: [f'arm_{s}_joint{k}' for k in range(1, 7)] for s in ARMS}
CHAIN = ['base_link', 'motor1', 'link1', 'motor2', 'link2', 'motor3', 'link3', 'motor4', 'link4', 'motor5', 'link5', 'link6']
SKIP = ('base_link', 'motor1')                         # fixed on the slider (only rotate about the vertical axis): no spheres
TOOL_LINKS = {'left': ['arm_left_suction_tool'], 'right': ['arm_right_gripper_base', 'arm_right_finger_left', 'arm_right_finger_right']}
STATIC = ['d200_base_link', 'stand', 'camera_riser', 'camera_boom', 'gemini336L_camera_link', 'lift', 'slider_left', 'slider_right']
TCP = {'left': 'arm_left_suction_tcp_compressed', 'right': 'arm_right_gripper_tcp'}


def link_mesh(R, link, hull_mesh=True):
    """trimesh of the collision geometry of a link in the link frame (primitives exact, meshes: convex hull = what the own checker samples)"""
    parts = []
    for c in R.link[link].collisions:
        T = rk.Tmat(rk.rpy_R(*c.origin.rpy), c.origin.xyz) if c.origin is not None else np.eye(4)
        g = c.geometry
        nm = type(g).__name__
        if nm == 'Box':
            m = trimesh.creation.box(g.size)
        elif nm == 'Cylinder':
            m = trimesh.creation.cylinder(radius=g.radius, height=g.length, sections=48)
        else:
            fn = g.filename
            if fn.startswith('file://'):
                m = trimesh.load(fn[len('file://'):], force='mesh')
            else:
                pk, rel = fn[len('package://'):].split('/', 1)
                m = trimesh.load(str(rk.PKG[pk] / rel), force='mesh')
            sc = getattr(g, 'scale', None)
            if sc is not None:
                m.apply_scale(np.asarray(sc, float))
            if hull_mesh:
                m = m.convex_hull
        m.apply_transform(T)
        parts.append(m)
    return trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]


def cover_spheres(mesh, Rc=0.018, nmax=26, nmin=2, seed=0):
    """conservative sphere cover of the surface of `mesh`: returns (centres (n, 3), radii (n,))"""
    rng = np.random.default_rng(seed)
    P, fi = mesh.sample(12000, return_index=True)
    N = mesh.face_normals[fi]
    P = np.vstack([P, mesh.vertices])
    N = np.vstack([N, np.zeros((len(mesh.vertices), 3))])
    k = int(np.clip(math.ceil(mesh.area / (math.pi * Rc ** 2)), nmin, nmax))
    feat = np.hstack([P, 0.5 * Rc * N])                                  # opposite faces of a thin body end up in different clusters
    np.random.seed(seed)
    cen, lab = kmeans2(feat, k, minit='++', seed=rng)
    C, Rr = [], []
    for i in range(k):
        Q = P[lab == i]
        if len(Q) == 0:
            continue
        c0 = Q.mean(axis=0)
        n = N[lab == i].mean(axis=0)
        nn = np.linalg.norm(n)
        rc = float(np.linalg.norm(Q - c0, axis=1).max())
        # centre moved inwards (against the mean outward normal); then the radius that covers the patch
        best = None
        for d in np.linspace(0.0, 1.0, 11) * min(rc, 0.03):
            c = c0 - (n / nn) * d if nn > 1e-6 else c0
            r = float(np.linalg.norm(Q - c, axis=1).max())
            if nn > 1e-6 and not mesh.contains(c[None])[0] and d > 0:
                continue
            ex = r - d                                                  # excess over the surface at the patch centre
            if best is None or ex < best[0]:
                best = (ex, c, r)
        C.append(best[1])
        Rr.append(best[2])
    return np.array(C), np.array(Rr)


def cover_spheres_greedy(mesh, e_max=0.006, nmax=60, n_surf=5000, pitch=0.004, seed=0):
    """greedy sphere cover of the SURFACE with a guaranteed excess: every sphere has its centre inside the mesh and radius = (distance of the centre to the surface) + e_max, so no sphere sticks out of the mesh by
    more than e_max (the mesh contains the inscribed ball).  Candidates: surface samples moved inwards by 0 .. 25 mm along the normal + a voxel grid inside; greedy set cover of the surface samples.
    returns (centres, radii, uncovered fraction)"""
    rng = np.random.default_rng(seed)
    P, fi = mesh.sample(n_surf, return_index=True)
    N = mesh.face_normals[fi]
    P = np.vstack([P, mesh.vertices])
    N = np.vstack([N, mesh.vertex_normals])
    cand = []
    for d in (0.003, 0.006, 0.010, 0.015, 0.020, 0.025):
        cand.append(P[::3] - N[::3] * d)
    vg = trimesh.voxel.creation.voxelize(mesh, pitch=max(pitch * 2, 0.006)).points if len(mesh.vertices) else np.zeros((0, 3))
    if len(vg):
        cand.append(vg)
    C = np.vstack(cand)
    inside = mesh.contains(C)
    C = C[inside]
    d = -trimesh.proximity.signed_distance(mesh, C)                              # trimesh: + inside -> d_inside = +distance
    d = np.abs(trimesh.proximity.signed_distance(mesh, C))
    ok = d > 0.001
    C, d = C[ok], d[ok]
    r = d + e_max
    cover = (np.linalg.norm(P[None, :, :] - C[:, None, :], axis=2) <= r[:, None])        # (n_cand, n_surf)
    unc = np.ones(len(P), bool)
    sel = []
    while unc.any() and len(sel) < nmax:
        gain = (cover & unc[None, :]).sum(axis=1)
        k = int(np.argmax(gain))
        if gain[k] == 0:
            break
        sel.append(k)
        unc &= ~cover[k]
    return C[sel], r[sel], float(unc.mean())


def quality(mesh, C, Rr, n=6000):
    """(max uncovered gap of the surface in mm, max excess of the union of spheres outside the mesh in mm; sampled)"""
    P = mesh.sample(n)
    gap = float(np.max(np.min(np.linalg.norm(P[:, None] - C[None], axis=2) - Rr[None], axis=1)))
    rng = np.random.default_rng(1)
    ex = 0.0
    for c, r in zip(C, Rr):
        Q = c + rng.normal(size=(300, 3)) * 0 + (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(rng.normal(size=(300, 3))) * r      # points on the sphere
        d = trimesh.proximity.signed_distance(mesh, Q)                   # + inside
        ex = max(ex, float(-d.min()))
    return max(gap, 0.0) * 1000, ex * 1000


def build_spheres(R, e_max=0.008, nmax=60, nmax_tool=None, verbose=False):
    """per-link greedy sphere cover (excess over the collision geometry <= e_max by construction); no sphere budget of the cuRobo self-collision kernel (self collision is not checked in planning, see tools/curobo_planner.py)"""
    nmax_tool = nmax_tool or {'arm_left_suction_tool': 120, 'arm_right_gripper_base': 80, 'arm_right_finger_left': 40, 'arm_right_finger_right': 40}
    out, qual = {}, {}
    for arm in ARMS:
        links = [f'arm_{arm}_{n}' for n in CHAIN if n not in SKIP] + TOOL_LINKS[arm]
        for ln in links:
            m = link_mesh(R, ln)
            C, Rr, unc = cover_spheres_greedy(m, e_max=e_max, nmax=nmax_tool.get(ln, nmax))
            out[ln] = [dict(center=[float(x) for x in c], radius=float(r)) for c, r in zip(C, Rr)]
            qual[ln] = (unc * 100.0, e_max * 1000.0)               # (uncovered surface samples %, guaranteed max excess mm)
            if verbose:
                print(ln, len(Rr), 'uncovered %.2f %%, excess <= %.1f mm' % qual[ln], flush=True)
    return out, qual


def ignore_map(links_by_arm, hop=3):
    """self collision ignore: pairs of the SAME arm whose kinematic distance in the chain is <= hop (gripper / fingers count as one tool group)"""
    ign = {}
    for arm in ARMS:
        ch = [f'arm_{arm}_{n}' for n in CHAIN if n not in SKIP]
        tools = TOOL_LINKS[arm]
        order = ch + tools
        for i, a in enumerate(order):
            ign.setdefault(a, [])
            for j, b in enumerate(order):
                if a == b:
                    continue
                ia = i if a in ch else len(ch) - 1 + 0
                ib = j if b in ch else len(ch) - 1 + (1 if b in tools else 0)
                if (a in tools and b in tools) or abs(ia - ib) <= hop or (a in tools and b == ch[-1]) or (b in tools and a == ch[-1]):
                    ign[a].append(b)
    return ign


def robot_yml(spheres, locked, retract, arm, urdf=URDF):
    """cuRobo robot_cfg dict of ONE arm (6 DOF; the other arm, lift, sliders, fingers locked; the other arm is a world obstacle of the planner, it has no spheres here)"""
    coll = [ln for ln in spheres if ln.startswith(f'arm_{arm}_')]
    sph = {ln: spheres[ln] for ln in coll}
    ign = {a: [b for b in v if b in coll] for a, v in ignore_map(sph).items() if a in coll}
    return {'robot_cfg': {'kinematics': {
        'use_usd_kinematics': False, 'urdf_path': urdf, 'asset_root_path': '', 'base_link': 'world', 'ee_link': TCP[arm], 'link_names': [TCP[arm]],
        'collision_link_names': coll, 'collision_spheres': sph, 'collision_sphere_buffer': 0.0, 'extra_collision_spheres': {}, 'use_global_cumul': True,
        'self_collision_ignore': ign, 'self_collision_buffer': {ln: 0.0 for ln in coll}, 'lock_joints': locked, 'mesh_link_names': None,
        'cspace': {'joint_names': ARM_J[arm], 'retract_config': retract, 'null_space_weight': [1.0] * 6, 'cspace_distance_weight': [1.0] * 6, 'max_jerk': 500.0, 'max_acceleration': 15.0}}}}


# ====================================================================== world
def cuboid_dict(oid, dims_cab, c_cab, Rcw, tcw):
    """world cuboid of a cabinet-frame box (dims along the cabinet axes at centre c_cab): pose = x y z qw qx qy qz, dims in the box frame"""
    p = Rcw @ np.asarray(c_cab, float) + tcw
    q = Rot.from_matrix(Rcw).as_quat()
    return {oid: dict(dims=[float(d) for d in dims_cab], pose=[float(x) for x in p] + [float(q[3]), float(q[0]), float(q[1]), float(q[2])])}


def static_world(R, lift, sl, sr):
    """world meshes / cuboids of the static robot parts at the plan lift height, as dicts for WorldConfig (meshes: convex hulls of the collision geometry)"""
    q = {'lift_joint': lift, 'slider_left_joint': sl, 'slider_right_joint': sr}
    T = R.subtree('world', np.eye(4), q)
    cub, mesh = {}, {}
    for ln in STATIC:
        m = link_mesh(R, ln)
        m.apply_transform(T[ln])
        mesh[ln] = m
    return mesh


def world_dict(objs, Rcw, tcw, exclude=(), inflate=0.0, kinds=('cabinet', 'stock', 'neighbour', 'target')):
    cub = {}
    for o in objs:
        if o['id'] in exclude or o['kind'] not in kinds:
            continue
        cub.update(cuboid_dict(o['id'], [d + 2 * inflate for d in o['dims']], o['c'], Rcw, tcw))
    return cub


# ====================================================================== the other arm as world cuboids (true primitive geometry, not the spheres)
def _pose(T):
    q = Rot.from_matrix(T[:3, :3]).as_quat()
    return [float(x) for x in T[:3, 3]] + [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


def arm_cuboids(R, arm, q6, lift, slider, q_finger, tag, inflate=0.0, skip=SKIP):
    """world cuboids covering the collision geometry of `arm` at q6: boxes exact, cylinders as 8 slabs (outer cover, excess <= ~0.1 r), meshes (convex hull) as 3 PCA boxes per cluster"""
    qd = dict(zip(ARM_J[arm], q6))
    if arm == 'right':
        qd['arm_right_finger_left_joint'] = q_finger
        qd['arm_right_finger_right_joint'] = q_finger
    T = R.subtree(f'arm_{arm}_base_link', R.arm_base(arm, lift, slider), qd)
    out = {}
    links = [f'arm_{arm}_{n}' for n in CHAIN if n not in skip] + TOOL_LINKS[arm]
    for ln in links:
        for gi, c in enumerate(R.link[ln].collisions):
            To = T[ln] @ (rk.Tmat(rk.rpy_R(*c.origin.rpy), c.origin.xyz) if c.origin is not None else np.eye(4))
            g = c.geometry
            nm = type(g).__name__
            if nm == 'Box':
                out[f'o_{tag}_{ln}_{gi}'] = dict(dims=[float(x) + 2 * inflate for x in g.size], pose=_pose(To))
            elif nm == 'Cylinder':
                r, Lc = g.radius, g.length
                xs = r * np.array([-1.0, -0.95, -0.8, -0.5, 0.0, 0.5, 0.8, 0.95, 1.0])
                for k in range(8):
                    xa, xb = xs[k], xs[k + 1]
                    h = math.sqrt(max(r * r - min(abs(xa), abs(xb)) ** 2, 0.0))
                    Tk = To @ rk.Tmat(None, ((xa + xb) / 2, 0.0, 0.0))
                    out[f'o_{tag}_{ln}_{gi}_{k}'] = dict(dims=[float(xb - xa) + 2 * inflate, float(2 * h) + 2 * inflate, float(Lc) + 2 * inflate], pose=_pose(Tk))
            else:
                m = link_mesh_geom(R, c)
                V = np.asarray(m.vertices)
                P = np.vstack([V, m.sample(400)])
                cen, lab = kmeans2(P, 3, minit='++', seed=np.random.default_rng(0))
                for k in range(3):
                    Q = P[lab == k]
                    if len(Q) < 4:
                        continue
                    mu = Q.mean(axis=0)
                    A = np.linalg.svd(Q - mu, full_matrices=False)[2]
                    if np.linalg.det(A) < 0:
                        A[2] *= -1
                    loc = (Q - mu) @ A.T
                    lo, hi = loc.min(axis=0) - inflate, loc.max(axis=0) + inflate
                    ctr = mu + A.T @ ((lo + hi) / 2)
                    Tl = np.eye(4)
                    Tl[:3, :3] = A.T
                    Tl[:3, 3] = ctr
                    out[f'o_{tag}_{ln}_{gi}_m{k}'] = dict(dims=[float(x) for x in hi - lo], pose=_pose(T[ln] @ (rk.Tmat(rk.rpy_R(*c.origin.rpy), c.origin.xyz) if c.origin is not None else np.eye(4)) @ Tl))
    return out


def link_mesh_geom(R, c):
    """convex hull of ONE mesh collision element in the element frame (no origin applied)"""
    g = c.geometry
    fn = g.filename
    if fn.startswith('file://'):
        m = trimesh.load(fn[len('file://'):], force='mesh')
    else:
        pk, rel = fn[len('package://'):].split('/', 1)
        m = trimesh.load(str(rk.PKG[pk] / rel), force='mesh')
    sc = getattr(g, 'scale', None)
    if sc is not None:
        m.apply_scale(np.asarray(sc, float))
    return m.convex_hull
