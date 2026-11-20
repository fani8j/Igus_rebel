"""Tool vs ReBeL wrist clearance (v7): the bent tool is fixed to link6; link6 turns (q6) inside link5, link5 pitches (q5) on motor5 / link4.
Meshes: igus_rebel_description/meshes/rebel_d00617809/{link4,motor4,motor5,link5}.dae (visual offset (1.345, 0, -0.5195) mm applied, metres -> mm).
Kinematics from the URDF (medicine.urdf): motor5 -> joint5 (origin (0, 18.2, 0), axis -y) -> link5 -> joint6 (origin (0, 0, 76.8), axis +z) -> link6 (= the tool frame).
link4 sits in the motor5 frame at (0, 18.2, -142); motor4 (q4 = 0) at (0, 18.2, -194).
Distances are unsigned point-to-surface distances between sample points of the tool surface and of the link surfaces (KD-tree; resolution ~0.6 mm, so values < 1 mm mean contact).
Static contact tool - link6 is excluded (the hub sits on the flange): instead the lowest tool point in link6 is reported (must be >= 52.7)."""
import os, math
import numpy as np
import trimesh
from scipy.spatial import cKDTree

MESH = '/home/farhan/igus_rebel_ros2/src/igus_rebel_description/meshes/rebel_d00617809'
OFF = np.array([1.3449814287804, 0.0, -0.5195])
Q5_RANGE = (-1.640609, 1.640609)
Q6_RANGE = (-3.106686, 3.106686)
_CACHE = {}


def link_points(name, n=120000, seed=1):
    key = (name, n)
    if key not in _CACHE:
        m = trimesh.load(os.path.join(MESH, name + '.dae'), force='mesh')
        v = np.asarray(m.vertices) * 1000.0 + OFF
        mm = trimesh.Trimesh(v, m.faces, process=False)
        pts, _ = trimesh.sample.sample_surface(mm, n, seed=seed)
        _CACHE[key] = np.vstack([pts, v])
    return _CACHE[key]


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def R_negy(q):
    """rotation by q about the -y axis"""
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, 0, -s], [0, 1.0, 0], [s, 0, c]])      # rotation about +y by -q


class Wrist:
    def __init__(self, n=120000):
        l4 = link_points('link4', n) + np.array([0, 18.2, -142.0])
        m5 = link_points('motor5', n)
        self.m4_pts = link_points('motor4', n)                 # motor4 frame; link4 = motor4 * T(0,0,52) * Rz(q4)
        self.tree_m5frame = {'link4': cKDTree(l4), 'motor5': cKDTree(m5)}
        self._m4_q4 = {}
        self.tree_l5 = cKDTree(link_points('link5', n))
        self.tree_l6 = cKDTree(link_points('link6', n))

    def to_motor5(self, pts, q5, q6):
        p = pts @ Rz(q6).T + np.array([0, 0, 76.8])        # link6 -> link5 frame
        p = p @ R_negy(q5).T + np.array([0, 18.2, 0])      # link5 -> motor5 frame
        return p

    def to_link5(self, pts, q6):
        return pts @ Rz(q6).T + np.array([0, 0, 76.8])

    def tree_motor4(self, q4):
        k = round(q4, 2)
        if k not in self._m4_q4:
            p_link4 = (self.m4_pts - np.array([0, 0, 52.0])) @ Rz(-q4).T             # motor4 points seen from the link4 frame
            self._m4_q4[k] = cKDTree(p_link4 + np.array([0, 18.2, -142.0]))       # ... and in the motor5 frame
        return self._m4_q4[k]

    def distances(self, pts, q5, q6, q4=0.0):
        """min distances (mm) of tool surface points (link6 frame) to link4 / motor5 / motor4 / link5 (q4 only moves motor4 relative to link4)"""
        pm = self.to_motor5(pts, q5, q6)
        out = {k: float(t.query(pm)[0].min()) for k, t in self.tree_m5frame.items()}
        out['motor4'] = float(self.tree_motor4(q4).query(pm)[0].min())
        out['link5'] = float(self.tree_l5.query(self.to_link5(pts, q6))[0].min())
        return out

    def static_link6(self, pts):
        """tool points vs the link6 housing (static): min distance of the points that lie below the flange plane (z < 52.7 + 3), and the lowest tool z"""
        return float(pts[:, 2].min())


def tool_surface_points(vis_dir, names=None, per_part=4000, seed=3):
    """sample points of the tool visual meshes (metres in the file -> mm), link6 frame"""
    import glob
    P_ = []
    pn = {}
    for f in sorted(glob.glob(os.path.join(vis_dir, '*.stl'))):
        nm = os.path.basename(f)[:-4]
        if names is not None and nm not in names:
            continue
        m = trimesh.load(f, force='mesh'); m.apply_scale(1000.0)
        pts, _ = trimesh.sample.sample_surface(m, per_part, seed=seed)
        pts = np.vstack([pts, np.asarray(m.vertices)])
        P_.append(pts); pn[nm] = len(pts)
    return np.vstack(P_), pn
