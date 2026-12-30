#!/usr/bin/env python3
"""cuRobo MotionGen wrapper for the T2 sample pick transits (direct cuRobo route of the planner comparison).  NEW file.  Simulation only: nothing is executed.

Needs  TORCH_EXTENSIONS_DIR=/home/farhan/.cache_medicine_scratch/curobo_ext  (JIT-compiled sm_120 kernels of the apt curobo 3.2.5; first import of a fresh cache = ~200 s of nvcc)  and the apt curobo on sys.path.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('TORCH_EXTENSIONS_DIR', '/home/farhan/.cache_medicine_scratch/curobo_ext')
sys.path.insert(0, '/opt/ros/humble/lib/python3.10/site-packages')
import numpy as np
import torch
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import curobo_robot_cfg as cc  # noqa: E402
import suction_variant  # noqa: E402
from curobo.geom.sdf.world import CollisionCheckerType  # noqa: E402
from curobo.geom.types import Cuboid, Mesh, WorldConfig  # noqa: E402
from curobo.types.base import TensorDeviceType  # noqa: E402
from curobo.types.robot import JointState, RobotConfig  # noqa: E402
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig  # noqa: E402

SPHERE_CACHE = suction_variant.SPHERES        # curobo_spheres_v7.json; opt-in MEDBOX_SUCTION=v8
JN = cc.ARM_J['left'] + cc.ARM_J['right']


def gpu_mem_mb():
    return torch.cuda.max_memory_allocated() / 2 ** 20, torch.cuda.memory_reserved() / 2 ** 20


class CuPlanner:
    """one cuRobo MotionGen per arm (6 DOF each).  The other arm is NOT part of the planned robot: it is a set of world cuboids (OBB per link around its collision spheres) at one or several states."""

    def __init__(self, plan, objs, Rcw, tcw, activation=0.010, obb_cache=900, exclude=('target_carton',), tsteps=32, interp_dt=0.02, verbose=True, num_trajopt_seeds=4, num_graph_seeds=4,
                 accel=5.24, jerk=300.0, sphere_args=None, self_collision=False, arms=cc.ARMS):
        t0 = time.time()
        self.R = cc.rk.Robot(urdf_path=cc.URDF)
        self.plan = plan
        self.lift0, self.sl, self.sr = plan['lift'][0], plan['slider_left'], plan['slider_right']
        self.q_fing = plan['q_straddle_finger']
        self.activation = activation
        if SPHERE_CACHE.exists() and not sphere_args:
            d = json.load(open(SPHERE_CACHE))
            self.spheres, self.quality = d['spheres'], d['quality']
        else:
            self.spheres, self.quality = cc.build_spheres(self.R, **(sphere_args or {}))
            SPHERE_CACHE.write_text(json.dumps(dict(spheres=self.spheres, quality=self.quality)))
        self.n_sph = {ln: len(v) for ln, v in self.spheres.items()}
        self.tensor_args = TensorDeviceType()
        self.Rcw, self.tcw = Rcw, tcw
        self.objs = objs
        self.exclude = set(exclude)
        self.static_meshes = cc.static_world(self.R, self.lift0, self.sl, self.sr)
        world = self.make_world([])
        self.mg, self.kin = {}, {}
        for arm in arms:
            locked = {'lift_joint': self.lift0, f'slider_{arm}_joint': (self.sl if arm == 'left' else self.sr)}
            if arm == 'right':
                locked['arm_right_finger_left_joint'] = self.q_fing
            cfg = cc.robot_yml(self.spheres, locked, [0.0] * 6, arm)
            cfg['robot_cfg']['kinematics']['cspace']['max_acceleration'] = accel
            cfg['robot_cfg']['kinematics']['cspace']['max_jerk'] = jerk
            mgc = MotionGenConfig.load_from_robot_config(
                cfg, world, self.tensor_args, collision_checker_type=CollisionCheckerType.MESH, num_trajopt_seeds=num_trajopt_seeds, num_graph_seeds=num_graph_seeds, trajopt_tsteps=tsteps,
                interpolation_dt=interp_dt, collision_cache={'obb': obb_cache, 'mesh': 12}, collision_activation_distance=activation, use_cuda_graph=True, self_collision_check=self_collision,
                collision_max_outside_distance=0.05)
            mg = MotionGen(mgc)
            # the cuda-graph mask kernel of the PRM graph planner returned random False for identical states on this setup (sm_120 JIT); verified with repeated identical states -> use the eager path
            mg.graph_planner.use_cuda_graph_mask_samples = False
            self.mg[arm], self.kin[arm] = mg, mg.kinematics
        self.t_build = time.time() - t0
        if verbose:
            print(f'cuRobo MotionGen x2 built in {self.t_build:.1f} s; spheres ' + str({a: sum(v for k, v in self.n_sph.items() if k.startswith(f"arm_{a}_")) for a in cc.ARMS}) + f'; world cuboids {len(world.cuboid)} meshes {len(world.mesh)}', flush=True)

    # ------------------------------------------------------------------ world
    def make_world(self, extra_cuboids, exclude=None):
        cub = cc.world_dict(self.objs, self.Rcw, self.tcw, exclude=self.exclude if exclude is None else exclude)
        cub.update(extra_cuboids)
        cuboids = [Cuboid(name=k, pose=v['pose'], dims=v['dims']) for k, v in cub.items()]
        meshes = [Mesh(name=k, pose=[0, 0, 0, 1, 0, 0, 0], vertices=np.asarray(m.vertices).tolist(), faces=np.asarray(m.faces).tolist()) for k, m in self.static_meshes.items()]
        return WorldConfig(cuboid=cuboids, mesh=meshes)

    def set_world(self, extra_cuboids=None, exclude=None):
        w = self.make_world(extra_cuboids or {}, exclude)
        for mg in self.mg.values():
            mg.update_world(w)

    # ------------------------------------------------------------------ kinematics helpers
    def link_slices(self, arm):
        out, i = {}, 0
        for ln in self.spheres:
            if not ln.startswith(f'arm_{arm}_'):
                continue
            out[ln] = slice(i, i + self.n_sph[ln])
            i += self.n_sph[ln]
        return out

    def spheres_at(self, arm, q6):
        """(n, 4) world sphere centres + radii of `arm` at q6 (cuRobo FK of the per-arm model)"""
        st = self.kin[arm].get_state(torch.as_tensor(np.asarray(q6, float)[None], dtype=torch.float32, device=self.tensor_args.device))
        return st.link_spheres_tensor[0].cpu().numpy()

    def obb_cuboids(self, arm, q6, tag, inflate=0.0):
        """world cuboids covering the TRUE collision geometry of `arm` at q6 (boxes exact, cylinders as slabs, meshes as hull boxes); NOT the spheres (that would double the sphere excess)"""
        return cc.arm_cuboids(self.R, arm, np.asarray(q6, float), self.lift0, self.sl if arm == 'left' else self.sr, self.q_fing, tag, inflate)

    # ------------------------------------------------------------------ planning
    def plan_js(self, arm, q_start, q_goal, time_dilation=0.6, max_attempts=10, enable_graph=False, enable_graph_attempt=3, timeout=30.0):
        mg = self.mg[arm]
        js0 = JointState.from_position(self.tensor_args.to_device(np.asarray(q_start, float)[None]), joint_names=cc.ARM_J[arm])
        js1 = JointState.from_position(self.tensor_args.to_device(np.asarray(q_goal, float)[None]), joint_names=cc.ARM_J[arm])
        cfgp = MotionGenPlanConfig(max_attempts=max_attempts, enable_graph=enable_graph, enable_graph_attempt=enable_graph_attempt, enable_opt=True, timeout=timeout, time_dilation_factor=time_dilation, check_start_validity=True)
        t0 = time.time()
        r = mg.plan_single_js(js0, js1, cfgp)
        torch.cuda.synchronize()
        wall = time.time() - t0
        row = dict(success=bool(r.success.item()), status=str(r.status), wall_s=wall, solve_time_s=float(r.solve_time), total_time_s=float(r.total_time), attempts=int(r.attempts))
        if row['success']:
            ip = r.get_interpolated_plan()
            row['positions'] = ip.position.cpu().numpy()
            row['dt'] = float(r.interpolation_dt)
            row['native_duration_s'] = float((len(row['positions']) - 1) * row['dt'])
            row['optimized_dt'] = float(r.optimized_dt.item())
        return row

    def check_states(self, arm, Q):
        """cuRobo feasibility of a batch of 6-vectors with the CURRENT world + activation distance"""
        js = JointState.from_position(self.tensor_args.to_device(np.asarray(Q, float)), joint_names=cc.ARM_J[arm])
        return self.mg[arm].check_constraints(js)


def box_sdf(P, pose, dims):
    """signed distance (+ outside) of points P (n, 3) to an oriented box (pose = x y z qw qx qy qz)"""
    R = cc.Rot.from_quat([pose[4], pose[5], pose[6], pose[3]]).as_matrix()
    X = (P - np.asarray(pose[:3])) @ R
    q = np.abs(X) - np.asarray(dims) / 2
    out = np.linalg.norm(np.maximum(q, 0), axis=1)
    return out + np.minimum(q.max(axis=1), 0)


def clearance_report(self, arm, q6, extra=None):
    """own numpy evaluation of the cuRobo sphere model of `arm`: min clearance (m) to the world cuboids and the static robot meshes with the offending link / object"""
    S = self.spheres_at(arm, q6)
    names = np.array([ln for ln, s in self.link_slices(arm).items() for _ in range(s.start, s.stop)])
    res = {}
    cub = cc.world_dict(self.objs, self.Rcw, self.tcw, exclude=self.exclude)
    cub.update(extra or {})
    best = (9.9, None, None)
    for k, v in cub.items():
        c = box_sdf(S[:, :3], v['pose'], v['dims']) - S[:, 3]
        i = int(np.argmin(c))
        if c[i] < best[0]:
            best = (float(c[i]), names[i], k)
    res['world_cuboids'] = best
    best = (9.9, None, None)
    for k, mesh in self.static_meshes.items():
        c = -trimesh.proximity.signed_distance(mesh, S[:, :3]) - S[:, 3]
        i = int(np.argmin(c))
        if c[i] < best[0]:
            best = (float(c[i]), names[i], k)
    res['static_meshes'] = best
    return res


CuPlanner.clearance_report = clearance_report
