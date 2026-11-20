"""Read-only access to the two existing tools (never edited): v7 left tool (STEP / visual meshes in link6) and the gripper_tool assemblies (STEP, link6), the ReBeL wrist meshes (v7 wrist.py reused)."""
import os, glob, importlib.util, functools
import numpy as np, trimesh
import cadquery as cq
import params as P
from meshlib_local import to_mesh

REBEL = '/home/farhan/orca/workspaces/igus_rebel_ros2/box-3d/src/igus_rebel_description/meshes/rebel_d00617809'


@functools.lru_cache(None)
def wrist_mod():
    spec = importlib.util.spec_from_file_location('bag_v7_wrist', os.path.join(P.V7DIR, 'wrist.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.MESH = REBEL
    return m


# ------------------------------------------------------------------------------------------------ left tool (v7)
@functools.lru_cache(None)
def left_shapes():
    """name -> cq shape in link6 (v7 step/parts)"""
    out = {}
    for f in sorted(glob.glob(os.path.join(P.V7DIR, 'step', 'parts', '*.step'))):
        out[os.path.basename(f)[:-5]] = cq.importers.importStep(f).val()
    return out


@functools.lru_cache(None)
def left_meshes():
    out = {}
    for f in sorted(glob.glob(os.path.join(P.V7DIR, 'meshes', 'visual', '*.stl'))):
        m = trimesh.load(f, force='mesh'); m.apply_scale(1000.0)
        out[os.path.basename(f)[:-4]] = m
    return out


# ------------------------------------------------------------------------------------------------ right tool (gripper_tool)
RIGHT_ORDER = ['flange_disc', 'gripper_plate', 'smc_body', 'smc_jaw_left', 'smc_jaw_right', 'top_stop', 'finger_left', 'finger_right', 'pad_left', 'pad_right']


@functools.lru_cache(None)
def right_shapes(state='open'):
    f = {'open': 'assembly_open.step', 'closed16': 'assembly_closed16.step'}[state]
    a = cq.importers.importStep(os.path.join(P.GRDIR, 'step', f)).val().Solids()
    names = list(RIGHT_ORDER) + ['hw_%02d' % i for i in range(len(a) - len(RIGHT_ORDER))]
    return dict(zip(names, a))


@functools.lru_cache(None)
def right_meshes(state='open'):
    return {n: to_mesh(s, tol=0.1, ang=0.2) for n, s in right_shapes(state).items()}


# ------------------------------------------------------------------------------------------------ ReBeL wrist meshes in link6 (for renders) -- the same placement as v7 render.py
OFFV = np.array([1.3449814287804, 0.0, -0.5195])


def arm_meshes(q5=0.0, q6=0.0):
    WR = wrist_mod()
    def load(nm):
        m = trimesh.load(os.path.join(REBEL, nm + '.dae'), force='mesh'); m.apply_scale(1000.0); m.apply_translation(OFFV); return m
    def Tm(R, t):
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t; return T
    out = [('arm_link6', 'arm', load('link6'))]
    TF5_L = Tm(WR.Rz(-q6), np.zeros(3)) @ Tm(np.eye(3), [0, 0, -76.8])
    l5 = load('link5'); l5.apply_transform(TF5_L)
    TM5_F5 = Tm(WR.R_negy(-q5), np.zeros(3)) @ Tm(np.eye(3), [0, -18.2, 0])
    m5 = load('motor5'); m5.apply_transform(TF5_L @ TM5_F5)
    l4 = load('link4'); l4.apply_translation([0, 18.2, -142.0]); l4.apply_transform(TF5_L @ TM5_F5)
    return out + [('arm_link5', 'arm', l5), ('arm_motor5', 'arm', m5), ('arm_link4', 'arm', l4)]
