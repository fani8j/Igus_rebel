#!/usr/bin/env python3
"""MoveIt plan-only check of the FIRST SAMPLE PICK (target T2 = carton accuforce_029, shelf 2) of the S60 operating plan
data/plans/topdown_T2_v7_single130_parallel_safe_S60.json (single stop d = 0.38 / lat = 0.08, top-down, pull 130 mm, left suction tool v7, right LEHF20K2-48 gripper, both arms in PARALLEL).
NEW script (nothing existing is changed).  Robot model = /home/farhan/.cache_medicine_scratch/medicine_v7.urdf (tools/v7_reach_check.py make_urdf: the suction tool v7 meshes, 40 deg bend inside the tool link / TCP frames), the model the S60
plan was made with (NOT the v5-tilted medicine_angled_40.urdf: its TCP lies 41 mm higher at the press pose).  Needs the stack of launch/medicine_grasp_v7.launch.py (mock_hardware, plan-only, isolated ROS domain, NOTHING is executed):

  export ROS_DOMAIN_ID=174 ROS_LOCALHOST_ONLY=1
  source /opt/ros/humble/setup.bash; source /home/farhan/igus_rebel_ros2/install/setup.bash; source /home/farhan/.cache_medicine_scratch/install/setup.bash
  nice -n 19 ros2 launch launch/medicine_grasp_v7.launch.py hardware_protocol:=mock_hardware          # terminal A
  nice -n 19 python3 tools/moveit_sample_pick.py [--padding-mm 6,8,12] [--rviz]                          # terminal B  -> tests/results/moveit_sample_pick_T2.{json,md}

1. Planning scene (frame `world`, pose = plan['cabinet_to_world']): every part of the measured stocked cabinet (rk.Cabinet) as `cabinet_<part>`, the cartons next to the target as INDIVIDUAL objects
   `neighbour_<carton>` (shelf 2: 4 each side; shelves 1 and 3: all within 100 mm of the target's x), the rest of the stock as lumped blocks `stock_s<shelf>_<n>` (extent of the run, 1 mm gaps included),
   the target as `target_carton` (accuforce 16 x 250 x 220 mm at its measured pose).
2. The S60 sequence, segment by segment (start state of every segment = the plan state of lift / sliders / both arms / fingers at that time): free-space transits -> OMPL (default RRTConnect) with the plan's
   segment end joints as the goal; straight segments -> /compute_cartesian_path (avoid_collisions, max_step 5 mm, fraction must be 1.0); finger / lift motions -> OMPL on `right_gripper` / `gantry`.
   Scoped allowances (removed right after the segment):  suction tool <-> target only for the press (last 10 mm of the approach), the 5 mm pad decompression at the pull start, the pull (carton attached to the
   tool, touch link = tool) and the first 5 mm of the retract after the vent (lift-off); finger links <-> target only from the clamp start on; the carton is attached to the left tool for the pull,
   detached at the vent and attached to the right gripper (clamp -> extract -> lift).  Each allowance also has a NEGATIVE CONTROL run without it (expected to fail).
3. Parallel check: both arms + lift + fingers + carton sampled from the S60 timeline (dt <= 0.04 s) through /check_state_validity with the scene / attachments / allowances valid at that time.
Collision rules are NOT loosened: padding 0, ACM = the installed SRDF + the scoped target allowances above, joint limits as installed."""
import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robot_kin as rk  # noqa: E402   (read only; used as a library)
import suction_variant  # noqa: E402
import tool_api  # noqa: E402

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from geometry_msgs.msg import Pose  # noqa: E402
from moveit_msgs.msg import (LinkPadding, AttachedCollisionObject, CollisionObject, Constraints, DisplayTrajectory, JointConstraint, PlanningScene, PlanningSceneComponents, RobotState,  # noqa: E402
                             RobotTrajectory)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetMotionPlan, GetPlanningScene, GetStateValidity  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from shape_msgs.msg import SolidPrimitive  # noqa: E402

PLAN = HERE.parent / 'data' / 'plans' / 'topdown_T2_v7_single130_parallel_safe_S60.json'
URDF = str(suction_variant.URDF)          # medicine_v7.urdf; opt-in MEDBOX_SUCTION=v8
OUTJ = HERE.parent / 'tests' / 'results' / 'moveit_sample_pick_T2.json'
OUTM = HERE.parent / 'tests' / 'results' / 'moveit_sample_pick_T2.md'
TIP = {'left': 'arm_left_suction_tcp', 'right': 'arm_right_gripper_tcp'}
TCP_OFF_LEFT = 0.005                      # arm_left_suction_tcp is 5 mm beyond arm_left_suction_tcp_compressed along the tool z (URDF: 0.159 vs 0.154); the plan uses the compressed frame
TOOL = 'arm_left_suction_tool'            # the suction pads are collision meshes of this single link
FINGERS = ['arm_right_finger_left', 'arm_right_finger_right']
GRIPPER = 'arm_right_gripper_base'
TARGET = 'target_carton'
ERR = {1: 'SUCCESS', -1: 'FAILURE', -2: 'PLANNING_FAILED', -3: 'INVALID_MOTION_PLAN', -4: 'MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE', -6: 'UNABLE_TO_AQUIRE_SENSOR_DATA', -7: 'TIMED_OUT',
       -10: 'START_STATE_IN_COLLISION', -11: 'START_STATE_VIOLATES_PATH_CONSTRAINTS', -12: 'GOAL_IN_COLLISION', -13: 'GOAL_VIOLATES_PATH_CONSTRAINTS', -14: 'GOAL_CONSTRAINTS_VIOLATED',
       -15: 'INVALID_GROUP_NAME', -16: 'INVALID_GOAL_CONSTRAINTS', -17: 'INVALID_ROBOT_STATE', -18: 'INVALID_LINK_NAME', -21: 'FRAME_TRANSFORM_FAILURE', -31: 'NO_IK_SOLUTION'}
_PROF = {}
VEL_SCALE = 0.6
PATHS = {}                              # id -> raw MoveIt trajectory (written with --paths-out)


def prof(qa, qb, push):
    k = (round(qa, 6), round(qb, 6), bool(push))
    if k not in _PROF:
        _PROF[k] = tool_api.finger_target_profile(qa, qb, 1 / 240.0, push=push)
    return _PROF[k]


# ====================================================================== S60 plan model (timeline of both arms, fingers, lift, carton)
class Model:
    def __init__(self, plan_path=PLAN, urdf=URDF):
        self.p = json.load(open(plan_path))
        p = self.p
        self.R = rk.Robot(urdf_path=urdf)
        self.segs = {a: [dict(name=s['name'], start=s['start'], dur=s['duration'], q0=np.array(s['q0']), q=np.array(s['q']), t=np.array(s['t']), kind=s['kind'])
                         for s in p['arms'][a]] for a in ('left', 'right')}
        self.lift0, self.sl, self.sr = p['lift'][0], p['slider_left'], p['slider_right']
        self.Rcw, self.tcw = np.array(p['cabinet_to_world']['R']), np.array(p['cabinet_to_world']['t'])
        self.cab = rk.Cabinet()
        self.tg = self.cab.pick(p['shelf'], p['box'], p['which'])
        assert self.tg['name'] == p['carton'], (self.tg['name'], p['carton'])
        self.c_rest = np.array(self.tg['c'], float)
        self.P_PULL, self.PRESS_COMP, self.D_EXT = p['pull_m'], 0.005, p['grasp']['extract_D_m']
        ev = p['lift_events'][-1]                                  # the 50 mm carton lift is the LAST lift event (scan-then-pick plans have the scan lift moves before it; S60 plans have exactly one)
        self.LIFT_STEP = ev['lift_to'] - ev['lift_from']            # the plan's own lift: 50 mm, 35 mm on level 6 (older level 6 plans: 50)
        want = [float(os.environ['MEDBOX_LIFT_MM'])] if os.environ.get('MEDBOX_LIFT_MM') else [35.0, 50.0] if p['shelf'] == 6 else [50.0]
        assert min(abs(self.LIFT_STEP * 1000 - w) for w in want) < 1e-6 and (len(p['lift_events']) > 1 or abs(ev['lift_from'] - self.lift0) < 1e-9)
        self.tm = p['times']

    def seg(self, arm, prefix):
        return next(s for s in self.segs[arm] if s['name'].startswith(prefix))

    def q_at(self, arm, t):
        last = np.zeros(6)
        for s in self.segs[arm]:
            if t < s['start']:
                return last
            if t <= s['start'] + s['dur']:
                tc = min(max(t - s['start'], 0.0), s['dur'])
                tt = np.concatenate([[0.0], s['t']])
                qq = np.vstack([s['q0'], s['q']])
                return np.array([np.interp(tc, tt, qq[:, j]) for j in range(6)])
            last = s['q'][-1]
        return last

    def finger_q(self, t):
        q = self.p['q_f0']
        for (t0, qa, qb, push) in self.p['fingers']:
            if t < t0:
                break
            pr = prof(qa, qb, push)
            k = int((t - t0) * 240.0)
            q = pr[min(k, len(pr) - 1)] if pr and k >= 0 else qa
            if not pr:
                q = qb
            q = max(q, (rk.BOX_DIMS[self.p['box']][2] - 0.008) / 2 if rk.GEOM_ENV else 0.004)     # geometry: the fingers stop on the carton (pad gap 8 + 2 q; 16 mm = T2)
        return q

    def sl_at(self, t):
        """left slider (plan value, or the trajectory of plan['slider_segments'] of the frontal scan plans)"""
        v = self.sl
        for sg_ in self.p.get('slider_segments', []):
            if t >= sg_['start']:
                v = float(np.interp(t - sg_['start'], sg_['t'], sg_['s']))
        return v

    def lift(self, t):
        v = self.lift0
        for ev in self.p['lift_events']:                           # events are sequential, in time order (one event in the S60 plans)
            if t >= ev['t0']:
                x = min((t - ev['t0']) / ev['T'], 1.0)
                v = ev['lift_from'] + (ev['lift_to'] - ev['lift_from']) * 0.5 * (1 - math.cos(math.pi * x))
        return v

    def carton_cab(self, t):
        """carton centre in the cabinet frame at time t (same model as parallel_t2_lib.carton_fn_factory)"""
        c = self.c_rest.copy()
        s3, sx = self.seg('left', 'L3'), self.seg('right', 'R4')
        n3 = len(s3['q'])
        prog = np.maximum(0.0, (self.P_PULL + self.PRESS_COMP) * (np.arange(1, n3 + 1) / n3) - self.PRESS_COMP)
        if t <= s3['start']:
            return c
        if t < s3['start'] + s3['dur']:
            c[1] -= float(np.interp(t - s3['start'], np.concatenate([[0.0], s3['t']]), np.concatenate([[0.0], prog])))
            return c
        c[1] -= self.P_PULL
        if t > sx['start']:
            n = len(sx['t'])
            f = float(np.interp(min(t - sx['start'], sx['dur']), np.concatenate([[0.0], sx['t']]), np.arange(0, n + 1) / n))
            c[1] -= self.D_EXT * f
        ev = self.p['lift_events'][-1]
        if t > ev['t0']:
            c[2] += self.LIFT_STEP * 0.5 * (1 - math.cos(math.pi * min((t - ev['t0']) / ev['T'], 1.0)))
        return c

    def jvals(self, t, ql=None, qr=None, fingers=None, lift=None):
        d = {'lift_joint': self.lift(t) if lift is None else lift, 'slider_left_joint': self.sl_at(t), 'slider_right_joint': self.sr}
        ql = self.q_at('left', t) if ql is None else ql
        qr = self.q_at('right', t) if qr is None else qr
        for k in range(6):
            d[f'arm_left_joint{k + 1}'] = float(ql[k])
        for k in range(6):
            d[f'arm_right_joint{k + 1}'] = float(qr[k])
        d['arm_right_finger_left_joint'] = float(self.finger_q(t) if fingers is None else fingers)
        d['arm_right_finger_right_joint'] = d['arm_right_finger_left_joint']                      # mimic follower, given explicitly
        return d

    def tcp_T_world(self, arm, q, lift):
        sl = self.sl if arm == 'left' else self.sr
        T = self.R.arm_base(arm, lift, sl) @ self.R.fk_tcp(arm, q)
        if arm == 'left':
            T = T @ rk.Tmat(None, (0, 0, TCP_OFF_LEFT))
        return T

    def cab_to_world(self, c):
        return self.Rcw @ np.asarray(c, float) + self.tcw


def pose_msg(R3, p):
    q = Rot.from_matrix(R3).as_quat()
    m = Pose()
    m.position.x, m.position.y, m.position.z = [float(v) for v in p]
    m.orientation.x, m.orientation.y, m.orientation.z, m.orientation.w = [float(v) for v in q]
    return m


def box_co(oid, dims, R3, p, op=CollisionObject.ADD):
    o = CollisionObject()
    o.header.frame_id = 'world'
    o.id = oid
    o.pose.orientation.w = 1.0
    o.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(d) for d in dims])]
    o.primitive_poses = [pose_msg(R3, p)]
    o.operation = op
    return o


# ====================================================================== scene content
def build_scene(m):
    """list of dict(id, kind, dims_cab (x, y, z), c_cab) in the cabinet frame"""
    cab, tg = m.cab, m.tg
    objs = []
    for k, (lo, hi) in cab.boxes.items():
        objs.append(dict(id=f'cabinet_{k}', kind='cabinet', dims=list(hi - lo), c=list((lo + hi) / 2)))
    xt, shelf_t = tg['c'][0], m.p['shelf']
    for sh, items in cab.cartons.items():
        k = int(sh[-1])
        items = sorted(items, key=lambda it: it['c'][0])
        indiv, run = [], []
        runs = []
        for it in items:
            if it['name'] == tg['name'] and k == shelf_t:
                continue
            near = abs(it['c'][0] - xt) <= (4 * 0.017 + 1e-6 if k == shelf_t else 0.10)
            if near:
                indiv.append(it)
                if run:
                    runs.append(run)
                    run = []
            else:
                if run and (run[-1]['box'] != it['box'] or it['c'][0] - run[-1]['c'][0] > 0.0175):
                    runs.append(run)
                    run = []
                run.append(it)
        if run:
            runs.append(run)
        if k == shelf_t:                                           # the target splits the row even for the lumps (target is its own object)
            runs2 = []
            for r in runs:
                runs2.append([i for i in r if i['c'][0] < xt])
                runs2.append([i for i in r if i['c'][0] > xt])
            runs = [r for r in runs2 if r]
        for it in indiv:
            h, l, t = rk.BOX_DIMS[it['box']]
            nm = f"neighbour_{it['name']}" if k == shelf_t else f"neighbour_s{k}_{it['name']}"
            objs.append(dict(id=nm, kind='neighbour', dims=[t, l, h], c=list(it['c']), shelf=k, box=it['box']))
        for n, r in enumerate(runs):
            h, l, t = rk.BOX_DIMS[r[0]['box']]
            xs = [i['c'][0] for i in r]
            x0, x1 = min(xs) - t / 2, max(xs) + t / 2
            objs.append(dict(id=f'stock_s{k}_{n}', kind='stock', dims=[x1 - x0, l, h], c=[(x0 + x1) / 2, r[0]['c'][1], r[0]['c'][2]], shelf=k, box=r[0]['box'], n_cartons=len(r)))
    h, l, t = rk.BOX_DIMS[tg['box']]
    objs.append(dict(id=TARGET, kind='target', dims=[t, l, h], c=list(tg['c']), carton=tg['name'], box=tg['box']))
    return objs


# ====================================================================== MoveIt client
class Phase:
    """carton state of a planning step: mode world (target a world object at cabinet centre c) | left | right (attached to the tool / gripper at c); allow = (link, TARGET) ACM pairs"""

    def __init__(self, name, mode, c, allow=()):
        self.name, self.mode, self.c, self.allow = name, mode, np.asarray(c, float), tuple(allow)

    def key(self):
        return (self.mode, tuple(np.round(self.c, 6)), self.allow)


ALLOW_TOOL = ((TOOL, TARGET),)
ALLOW_FING = tuple((f, TARGET) for f in FINGERS)


class MI(Node):
    def __init__(self, m, objs):
        super().__init__('moveit_sample_pick')
        self.m, self.objs = m, objs
        self.cl = dict(scene=self.create_client(ApplyPlanningScene, '/apply_planning_scene'), gscene=self.create_client(GetPlanningScene, '/get_planning_scene'),
                       cart=self.create_client(GetCartesianPath, '/compute_cartesian_path'), plan=self.create_client(GetMotionPlan, '/plan_kinematic_path'),
                       valid=self.create_client(GetStateValidity, '/check_state_validity'))
        for c in self.cl.values():
            assert c.wait_for_service(timeout_sec=60.0), c.srv_name
        self.display_pub = self.create_publisher(DisplayTrajectory, '/display_planned_path', 10)
        self.acm0 = None
        self.cur = None                      # key of the applied phase
        self.trajs = []                      # (name, start RobotState, RobotTrajectory) for --rviz

    def call(self, cli, req, timeout=180.0):
        f = cli.call_async(req)
        rclpy.spin_until_future_complete(self, f, timeout_sec=timeout)
        assert f.result() is not None, f'{cli.srv_name}: no response'
        return f.result()

    def apply(self, ps):
        ps.is_diff = True
        ps.robot_state.is_diff = True
        r = self.call(self.cl['scene'], ApplyPlanningScene.Request(scene=ps))
        assert r.success, 'apply_planning_scene failed'

    # ---------------- scene
    def clear_and_load(self):
        names = self.call(self.cl['gscene'], GetPlanningScene.Request(components=PlanningSceneComponents(components=PlanningSceneComponents.WORLD_OBJECT_NAMES))).scene.world.collision_objects
        ps = PlanningScene()
        for o in names:
            ps.world.collision_objects.append(CollisionObject(id=o.id, operation=CollisionObject.REMOVE))
        if ps.world.collision_objects:
            self.apply(ps)
        ps = PlanningScene()
        for o in self.objs:
            ps.world.collision_objects.append(box_co(o['id'], o['dims'], self.m.Rcw, self.m.cab_to_world(o['c'])))
        self.apply(ps)
        self.acm0 = self.call(self.cl['gscene'], GetPlanningScene.Request(components=PlanningSceneComponents(components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX))).scene.allowed_collision_matrix
        # the move_group keeps the ACM of earlier runs: drop every allowance that involves a name that is not a robot link (world objects / the target of earlier runs)
        names = list(self.acm0.entry_names)
        stale = [n for n in names if n not in self.m.R.link]
        for i, n in enumerate(names):
            for j, n2 in enumerate(names):
                if (n in stale or n2 in stale) and self.acm0.entry_values[i].enabled[j]:
                    self.acm0.entry_values[i].enabled[j] = False
        self.stale_acm_names = stale
        self.cur = None
        self.target_in_world = True
        self.want_allow = ()
        self.cur_target_c = None
        self.repairs = []                    # observed losses of the scene state in move_group (see ensure_scene)

    def scene_state(self):
        r = self.call(self.cl['gscene'], GetPlanningScene.Request(components=PlanningSceneComponents(
            components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX | PlanningSceneComponents.WORLD_OBJECT_NAMES))).scene
        names = list(r.allowed_collision_matrix.entry_names)
        pairs = set()
        if TARGET in names:
            it = names.index(TARGET)
            pairs = {(names[i], TARGET) for i, e in enumerate(r.allowed_collision_matrix.entry_values[it].enabled) if e}
        return {o.id for o in r.world.collision_objects}, pairs

    def ensure_scene(self, where=''):
        """move_group was observed to lose part of the scene (ACM entries of the target) now and then between two service calls: check the world object set and the target ACM pairs against what the current
        phase wants and re-apply if they differ (every repair is counted and reported)"""
        if self.cur is None:
            return False
        ids, pairs = self.scene_state()
        want_ids = {o['id'] for o in self.objs if o['id'] != TARGET} | ({TARGET} if self.target_in_world else set())
        if ids == want_ids and pairs == set(self.want_allow):
            return False
        self.repairs.append(dict(where=where, missing_objects=sorted(want_ids - ids)[:5], extra_objects=sorted(ids - want_ids)[:5], acm_pairs_found=sorted(pairs), acm_pairs_wanted=sorted(self.want_allow)))
        if ids != want_ids:
            ps = PlanningScene()
            for o in self.objs:
                if o['id'] in want_ids - ids:
                    ps.world.collision_objects.append(box_co(o['id'], o['dims'], self.m.Rcw, self.m.cab_to_world(o['c'] if o['id'] != TARGET else self.cur_target_c)))
            for i in ids - want_ids:
                ps.world.collision_objects.append(CollisionObject(id=i, operation=CollisionObject.REMOVE))
            self.apply(ps)
        ps = PlanningScene()
        ps.allowed_collision_matrix = self.acm_with(self.want_allow)
        self.apply(ps)
        return True

    def apply_clean(self):
        """leave move_group clean: installed ACM (no target allowance), no padding"""
        self.set_padding(0.0)
        ps = PlanningScene()
        ps.allowed_collision_matrix = self.acm0
        self.apply(ps)

    def set_padding(self, pad_m):
        """link padding on every robot link (information sweep only; the plan itself is always checked with padding 0)"""
        ps = PlanningScene()
        ps.link_padding = [LinkPadding(link_name=l, padding=float(pad_m)) for l in self.m.R.link]
        self.apply(ps)

    def acm_with(self, pairs):
        from copy import deepcopy
        from moveit_msgs.msg import AllowedCollisionEntry
        acm = deepcopy(self.acm0)
        names = list(acm.entry_names)
        for a, b in pairs:                                           # names that are not in the matrix yet (world objects / attached bodies) are appended (all False)
            for nm in (a, b):
                if nm not in names:
                    for e in acm.entry_values:
                        e.enabled.append(False)
                    names.append(nm)
                    acm.entry_values.append(AllowedCollisionEntry(enabled=[False] * len(names)))
            ia, ib = names.index(a), names.index(b)
            acm.entry_values[ia].enabled[ib] = True
            acm.entry_values[ib].enabled[ia] = True
        acm.entry_names = names
        return acm

    def set_phase(self, ph):
        """world: target object present at ph.c (mode world) or removed (attached); ACM = installed ACM + ph.allow"""
        if ph.mode != 'world':
            return self.set_phase_attached(ph)
        if self.cur == ph.key():
            return
        ps = PlanningScene()
        if ph.mode == 'world':
            t = next(o for o in self.objs if o['id'] == TARGET)
            ps.world.collision_objects = [box_co(TARGET, t['dims'], self.m.Rcw, self.m.cab_to_world(ph.c))]
            self.target_in_world = True
        elif self.target_in_world:
            ps.world.collision_objects = [CollisionObject(id=TARGET, operation=CollisionObject.REMOVE)]
            self.target_in_world = False
        if ps.world.collision_objects:
            self.apply(ps)
        ps = PlanningScene()
        ps.allowed_collision_matrix = self.acm_with(ph.allow)
        self.apply(ps)
        self.cur = ph.key()
        self.want_allow = ph.allow
        self.cur_target_c = ph.c

    # ---------------- messages
    def holder_T(self, ph, jv):
        link = TOOL if ph.mode == 'left' else GRIPPER
        return self.m.R.T_world(link, jv)

    def rs(self, jv, ph, follow_from=None):
        """RobotState message.  Attached object: world pose = cabinet centre ph.c (MoveIt converts it to the holder frame at THIS state); follow_from = the start joint values of a path: the object then keeps the
        holder-relative pose it has at the start state (rigid attachment), so path states are checked with the carton carried along"""
        r = RobotState()
        r.joint_state = JointState(name=list(jv), position=[float(v) for v in jv.values()])
        r.is_diff = False
        if ph.mode in ('left', 'right'):
            t = next(o for o in self.objs if o['id'] == TARGET)
            link = TOOL if ph.mode == 'left' else GRIPPER
            Rw = self.m.Rcw
            pw = self.m.cab_to_world(ph.c)
            if follow_from is not None:
                T0 = np.eye(4)
                T0[:3, :3], T0[:3, 3] = self.m.Rcw, pw
                Tn = self.holder_T(ph, jv) @ np.linalg.inv(self.holder_T(ph, follow_from)) @ T0
                Rw, pw = Tn[:3, :3], Tn[:3, 3]
            a = AttachedCollisionObject()
            a.link_name = link
            a.touch_links = [link]
            a.object = box_co(TARGET, t['dims'], Rw, pw)
            r.attached_collision_objects = [a]
        return r

    def validity(self, jv, ph, group='', follow_from=None):
        for attempt in range(4):
            self.ensure_scene('validity')
            req = GetStateValidity.Request(robot_state=self.rs(jv, ph, follow_from), group_name=group)
            res = self.call(self.cl['valid'], req, 60.0)
            if res.valid or not self.ensure_scene('validity-after-invalid'):
                break
        return bool(res.valid), sorted({tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in res.contacts}), max([c.depth for c in res.contacts] or [0.0])

    def traj_states(self, jv, traj, maxn):
        jt = traj.joint_trajectory
        idx = np.unique(np.round(np.linspace(0, len(jt.points) - 1, min(len(jt.points), maxn))).astype(int))
        for i in idx:
            d = dict(jv)
            for n, v in zip(jt.joint_names, jt.points[i].positions):
                d[n] = float(v)
            yield i, d

    def check_traj(self, jv, traj, ph, maxn=80):
        contacts, bad = set(), 0
        for i, d in self.traj_states(jv, traj, maxn):
            ok, cs, _ = self.validity(d, ph, follow_from=jv)
            if not ok:
                bad += 1
                contacts.update(cs)
        return bad, sorted(contacts)

    # ---------------- planners
    def ompl(self, *a, **k):
        for attempt in range(3):
            self.ensure_scene('ompl')
            row = self._ompl(*a, **k)
            if row['ok'] or not self.ensure_scene('ompl-after'):
                return row
        return row

    def _ompl(self, group, jv, goal, ph, tol=1e-3, tmax=30.0, attempts=5):
        row = dict(planner='OMPL RRTConnect (move_group default), joint goal', group=group)
        ok0, c0, _ = self.validity(jv, ph)
        gj = dict(jv)
        gj.update(goal)
        ok1, c1, _ = self.validity(gj, ph)
        row.update(start_valid=ok0, start_contacts=c0, goal_valid=ok1, goal_contacts=c1)
        req = GetMotionPlan.Request()
        mp = req.motion_plan_request
        mp.group_name = group
        mp.start_state = self.rs(jv, ph)
        mp.num_planning_attempts = attempts
        mp.allowed_planning_time = tmax
        mp.max_velocity_scaling_factor = VEL_SCALE      # = the vj / aj of the S60 profile (0.6 of the joint limits), so the TOTG durations are comparable
        mp.max_acceleration_scaling_factor = VEL_SCALE
        gc = Constraints()
        for n, v in goal.items():
            gc.joint_constraints.append(JointConstraint(joint_name=n, position=float(v), tolerance_above=tol, tolerance_below=tol, weight=1.0))
        mp.goal_constraints = [gc]
        t0 = time.time()
        resp = self.call(self.cl['plan'], req, tmax * attempts + 30).motion_plan_response
        wall = time.time() - t0
        ok = resp.error_code.val == 1
        row.update(ok=bool(ok and ok0 and ok1), error=ERR.get(resp.error_code.val, resp.error_code.val), plan_time_s=round(resp.planning_time, 3), wall_s=round(wall, 2))
        if ok:
            tj = resp.trajectory
            row['points'] = len(tj.joint_trajectory.points)
            endv = dict(zip(tj.joint_trajectory.joint_names, tj.joint_trajectory.points[-1].positions))
            row['goal_err_max_rad'] = float(max(abs(endv[n] - v) for n, v in goal.items()))
            bad, cs = self.check_traj(jv, tj, ph)
            row.update(path_states_checked=min(len(tj.joint_trajectory.points), 80), path_invalid_states=bad, contacts=cs)
            self.trajs.append((row.get('name', group), self.rs(jv, ph), tj))
            row['ok'] = bool(row['ok'] and bad == 0)
            row['_traj'] = tj
        else:
            row['contacts'] = sorted(set(c0) | set(c1))
        return row

    def cart(self, *a, **k):
        for attempt in range(3):
            self.ensure_scene('cart')
            row = self._cart(*a, **k)
            if row['ok'] or not self.ensure_scene('cart-after'):
                return row
        return row

    def _cart(self, arm, jv, T_goals, ph, q_goal, avoid=True, maxn=80):
        row = dict(planner='/compute_cartesian_path (KDL, avoid_collisions=%s, max_step 5 mm)' % avoid, group='arm_' + arm)
        ok0, c0, _ = self.validity(jv, ph)
        row.update(start_valid=ok0, start_contacts=c0)
        req = GetCartesianPath.Request()
        req.header.frame_id = 'world'
        req.start_state = self.rs(jv, ph)
        req.group_name = 'arm_' + arm
        req.link_name = TIP[arm]
        req.waypoints = [pose_msg(T[:3, :3], T[:3, 3]) for T in T_goals]
        req.max_step = 0.005
        req.jump_threshold = 0.0
        req.avoid_collisions = avoid
        t0 = time.time()
        resp = self.call(self.cl['cart'], req, 120.0)
        wall = time.time() - t0
        pts = resp.solution.joint_trajectory.points
        row.update(fraction=round(float(resp.fraction), 4), error=ERR.get(resp.error_code.val, resp.error_code.val), plan_time_s=round(wall, 3), points=len(pts))
        row['ok'] = bool(resp.fraction > 0.9999 and ok0)
        if pts:
            endv = dict(zip(resp.solution.joint_trajectory.joint_names, pts[-1].positions))
            if resp.fraction > 0.9999:
                row['end_vs_plan_joint_max_rad'] = float(max(abs(endv[f'arm_{arm}_joint{k + 1}'] - q_goal[k]) for k in range(6)))
            if avoid:
                bad, cs = self.check_traj(jv, resp.solution, ph, maxn)
                row.update(path_states_checked=min(len(pts), maxn), path_invalid_states=bad, contacts=cs)
                row['ok'] = bool(row['ok'] and bad == 0)
            row['_traj'] = resp.solution
        if row['fraction'] < 0.9999 or not row['ok']:
            if avoid:                                           # diagnosis only (never accepted): path without collision avoidance, first invalid state
                req.avoid_collisions = False
                r2 = self.call(self.cl['cart'], req, 120.0)
                first = None
                for i, d in self.traj_states(jv, r2.solution, 400):
                    ok, cs, dep = self.validity(d, ph, follow_from=jv)
                    if not ok:
                        first = dict(path_fraction=round(i / max(len(r2.solution.joint_trajectory.points) - 1, 1), 3), contacts=cs, depth_m=round(dep, 5))
                        break
                row['diagnosis_first_invalid_without_avoidance'] = first
        return row

    def display(self, delay=0.5):
        for name, start, tj in self.trajs:
            d = DisplayTrajectory()
            d.model_id = 'rebel_medicine_grasp'
            d.trajectory_start = start
            d.trajectory = [tj]
            self.display_pub.publish(d)
            t0 = time.time()
            dur = tj.joint_trajectory.points[-1].time_from_start.sec + tj.joint_trajectory.points[-1].time_from_start.nanosec * 1e-9 if tj.joint_trajectory.points else 0
            while time.time() - t0 < min(dur, 4.0) + delay:
                rclpy.spin_once(self, timeout_sec=0.05)


def rdp(P, tol):
    """Douglas-Peucker: indices of the polyline vertices of the point list P (3-D) within tol"""
    P = np.asarray(P)

    def rec(a, b):
        if b <= a + 1:
            return [a, b]
        d = P[b] - P[a]
        n = np.linalg.norm(d)
        v = P[a + 1:b] - P[a]
        dist = np.linalg.norm(v, axis=1) if n < 1e-12 else np.linalg.norm(v - np.outer(v @ d / n, d / n), axis=1)
        k = int(np.argmax(dist))
        if dist[k] <= tol:
            return [a, b]
        return rec(a, a + 1 + k)[:-1] + rec(a + 1 + k, b)
    return rec(0, len(P) - 1)


# ====================================================================== the sample pick
def run_sequence(mi, m, log):
    rows = []
    c_rest = m.c_rest
    c_pull = c_rest + np.array([0.0, -m.P_PULL, 0.0])
    c_ext = c_pull + np.array([0.0, -m.D_EXT, 0.0])
    c_lift = c_ext + np.array([0.0, 0.0, m.LIFT_STEP])
    tm = m.tm
    L = {n: m.seg('left', n) for n in ('L0 ', 'L0b', 'L1 ', 'L3 ', 'L4a', 'L4c', 'L6 ')}
    R = {n: m.seg('right', n) for n in ('R0 ', 'R1 ', 'R4 ')}
    free = Phase('target at rest, no allowance', 'world', c_rest)
    press = Phase('target at rest, ACM tool<->target', 'world', c_rest, ALLOW_TOOL)
    leftp = Phase('target attached to the left tool (pulled)', 'left', c_pull)
    leftp_f = Phase('target attached to the left tool (pulled), ACM fingers<->target (clamp)', 'left', c_pull, ALLOW_FING)
    rightp = Phase('target attached to the right gripper (pulled), ACM fingers<->target', 'right', c_pull, ALLOW_FING)
    rightp_lo = Phase('target attached to the right gripper (pulled), ACM fingers+tool<->target (lift-off)', 'right', c_pull, ALLOW_FING + ALLOW_TOOL)

    def sample_t(seg, i):
        return seg['start'] + (0.0 if i < 0 else seg['t'][i])

    def qs(seg, i):
        return seg['q0'] if i < 0 else seg['q'][i]

    def record(sid, desc, kind, phase, t, row, ctrl=False, expect_fail=False, info=False):
        row = dict(row)
        traj = row.pop('_traj', None)
        if traj is not None and not ctrl and not info:
            jt = traj.joint_trajectory
            PATHS[sid] = dict(desc=desc, kind=kind, ok=bool(row.get('ok')), joint_names=list(jt.joint_names), positions=[list(map(float, pt.positions)) for pt in jt.points],
                              time_from_start_s=[pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9 for pt in jt.points],
                              totg_duration_s=(jt.points[-1].time_from_start.sec + jt.points[-1].time_from_start.nanosec * 1e-9) if jt.points else None,
                              planner=row.get('planner'), plan_time_s=row.get('plan_time_s'), fraction=row.get('fraction'), t_plan_s=round(t, 3), velocity_acceleration_scaling=VEL_SCALE if kind == 'ompl' else None)
        row.update(id=sid, desc=desc, kind=kind, phase=phase.name, t_plan_s=round(t, 3), control=ctrl, informational=info)
        if ctrl:
            row['expected'] = 'FAIL (negative control: allowance removed)' if expect_fail else ''
            row['control_result'] = 'as expected (rejected)' if (not row['ok']) else 'NOT rejected (allowance had no effect here)'
        rows.append(row)
        extra = (f"fraction={row.get('fraction')} " if 'fraction' in row else '') + (f"start_contacts={row.get('start_contacts')} goal_contacts={row.get('goal_contacts')} diag={row.get('diagnosis_first_invalid_without_avoidance')} " if not row['ok'] else '')
        log(f"[{sid}] {desc}: ok={row['ok']} {extra}err={row.get('error')} contacts={row.get('contacts')} t={row.get('plan_time_s')}s" + ('  (control)' if ctrl else ''))
        return traj

    def do_cart(sid, desc, arm, seg, i0, i1, phase, t_ctx=None, ctrl_phase=None, fingers=None, other_q=None, info=False):
        t = sample_t(seg, i0) if t_ctx is None else t_ctx
        ql = qs(seg, i0) if arm == 'left' else other_q
        qr = qs(seg, i0) if arm == 'right' else other_q
        lift = m.lift(t)
        i1_ = len(seg['q']) - 1 if i1 < 0 else i1
        Ts = [m.tcp_T_world(arm, qs(seg, k), lift) for k in range(i0, i1_ + 1)]          # plan TCP poses of the samples i0 (start) .. i1
        keep = rdp([T[:3, 3] for T in Ts], 0.0003)                                         # the plan path as a polyline (corners kept, 0.3 mm tolerance)
        T_goals = [Ts[k] for k in keep[1:]]
        straight = float(sum(np.linalg.norm(Ts[a_][:3, 3] - Ts[b_][:3, 3]) for a_, b_ in zip(keep[:-1], keep[1:])))
        orient = float(max(np.degrees(rk.rot_err(Ts[0][:3, :3], T[:3, :3])) for T in Ts))
        T1 = Ts[-1]
        jv = m.jvals(t, ql=ql, qr=qr, fingers=fingers)
        mi.set_phase(phase)
        r = mi.cart(arm, jv, T_goals, phase, qs(seg, i1))
        r.update(path_length_mm=round(straight * 1000, 1), orientation_change_max_deg=round(orient, 3), waypoints=len(T_goals), plan_segment=seg['name'], samples=f'{i0}..{i1}')
        record(sid, desc, 'cartesian', phase, t, r, info=info)
        if ctrl_phase is not None:
            mi.set_phase(ctrl_phase)
            rc = mi.cart(arm, jv, T_goals, ctrl_phase, qs(seg, i1))
            rc.update(path_length_mm=round(straight * 1000, 1), plan_segment=seg['name'], samples=f'{i0}..{i1}')
            record(sid + '-ctrl', desc + ' WITHOUT the allowance', 'cartesian', ctrl_phase, t, rc, ctrl=True, expect_fail=True)
        return r

    def do_ompl(sid, desc, group, jv, goal, phase, t, tmax=30.0, tol=1e-3):
        mi.set_phase(phase)
        r = mi.ompl(group, jv, goal, phase, tol=tol, tmax=tmax)
        record(sid, desc, 'ompl', phase, t, r)
        return r

    # ---- F0 gripper pre-open, L0, R0
    q_pre = m.p['fingers'][0][2]
    do_ompl('F0', 'right gripper pre-open 24 -> 7.5 mm (straddle gap 23 mm)', 'right_gripper', m.jvals(0.0, fingers=0.024), {'arm_right_finger_left_joint': q_pre}, free, 0.0, 15.0, 1e-4)
    t_f = 1.0                                                                       # fingers settled at the straddle opening (after 0.4 s) for the two home transits
    do_ompl('L0', 'left home -> stage (plan L0)', 'arm_left', m.jvals(0.0, ql=np.zeros(6), qr=np.zeros(6), fingers=q_pre),
            {f'arm_left_joint{k + 1}': L['L0 ']['q'][-1][k] for k in range(6)}, free, 0.0)
    do_ompl('R0', 'right home -> waiting pose S above the grasp (plan R0)', 'arm_right', m.jvals(0.0, ql=np.zeros(6), qr=np.zeros(6), fingers=q_pre),
            {f'arm_right_joint{k + 1}': R['R0 ']['q'][-1][k] for k in range(6)}, free, 0.0)
    do_cart('L0b', 'left stage -> pre pose (120 mm)', 'left', L['L0b'], -1, len(L['L0b']['q']) - 1, free)
    n1 = len(L['L1 ']['q'])
    do_cart('L1a', 'left approach, first 40 mm (pads clear of the carton)', 'left', L['L1 '], -1, 7, free)
    do_cart('L1b', 'left press: last 10 mm, pads touch + compress 5 mm  [allow tool<->target]', 'left', L['L1 '], 7, n1 - 1, press, ctrl_phase=free)
    # ---- R1 descent (carton at rest, as at the plan start of R1; and pulled)
    do_cart('R1r', 'right descent S -> grasp pose (100 mm), INFORMATIONAL: left arm frozen at the press pose of t = 13.43 s (the plan has it pulling away from 13.53 s), carton in the row  [allow tool<->target]', 'right', R['R1 '], -1, len(R['R1 ']['q']) - 1, press, t_ctx=R['R1 ']['start'], info=True)
    # ---- L3 pull
    do_cart('L3a', 'left pull, first 5 mm: pad decompression, carton does not move  [allow tool<->target]', 'left', L['L3 '], -1, 0, press, ctrl_phase=free)
    do_cart('L3b', 'left pull 130 mm with the carton attached to the tool (touch link = tool)', 'left', L['L3 '], 0, len(L['L3 ']['q']) - 1, Phase('target attached to the left tool at rest', 'left', c_rest))
    # ---- R1 descent against the pulled carton
    do_cart('R1p', 'right descent S -> grasp pose (100 mm), carton pulled 130 mm and held by the left tool', 'right', R['R1 '], -1, len(R['R1 ']['q']) - 1, leftp, t_ctx=tm['t_pull_end'] + 0.01)
    # ---- clamp
    jv = m.jvals(tm['t_clamp0'], fingers=q_pre)
    mi.set_phase(leftp_f)
    r = mi.ompl('right_gripper', jv, {'arm_right_finger_left_joint': 0.004}, leftp_f, tol=1e-4, tmax=15.0)
    record('CL', 'clamp: fingers 7.5 -> 4 mm (pad gap 16 mm = carton thickness)  [allow finger<->target]', 'ompl', leftp_f, tm['t_clamp0'], r)
    mi.set_phase(leftp)
    rc = mi.ompl('right_gripper', jv, {'arm_right_finger_left_joint': 0.004}, leftp, tol=1e-4, tmax=15.0)
    record('CL-ctrl', 'clamp WITHOUT the finger<->target allowance', 'ompl', leftp, tm['t_clamp0'], rc, ctrl=True, expect_fail=True)
    # ---- vent: switch of the holder (state check at the vent instant)
    jv = m.jvals(tm['t_vent'])
    mi.set_phase(rightp_lo)
    ok, cs, dep = mi.validity(jv, rightp_lo)
    record('VENT', 'vent: detach target from the left tool, attach to the right gripper (state check at t_vent; pads still on the surface)  [allow tool<->target]', 'attach-switch', rightp_lo, tm['t_vent'], dict(ok=ok, contacts=cs, depth_m=dep, error='-' if ok else 'IN_COLLISION'))
    # ---- retract
    n4 = len(L['L4a']['q'])
    do_cart('L4a1', 'left retract, first 5 mm (lift-off of the released pads)  [allow tool<->target]', 'left', L['L4a'], -1, 0, rightp_lo, ctrl_phase=rightp)
    do_cart('L4a2', 'left retract, remaining 25 mm', 'left', L['L4a'], 0, n4 - 1, rightp)
    do_cart('L4c', 'left aside 120 mm (cabinet -X)', 'left', L['L4c'], -1, len(L['L4c']['q']) - 1, rightp)
    # ---- extract
    do_cart('R4', 'right extract 152 mm with the carton clamped (left arm held at the end of its aside move, plan t = 24.62 s)', 'right', R['R4 '], -1, len(R['R4 ']['q']) - 1, rightp, other_q=L['L4c']['q'][-1])
    # ---- left home transit (start state: right arm mid extract at that time)
    t6 = L['L6 ']['start']
    ph6 = Phase('target attached to the right gripper (mid extract)', 'right', m.carton_cab(t6), ALLOW_FING)
    do_ompl('L6', 'left aside -> home (plan L6, right arm and carton mid-extract at the plan time)', 'arm_left', m.jvals(t6, ql=L['L6 ']['q0']),
            {f'arm_left_joint{k + 1}': L['L6 ']['q'][-1][k] for k in range(6)}, ph6, t6, 60.0)
    # ---- lift
    tl = m.p['lift_events'][0]['t0']
    ph_l = Phase('target attached to the right gripper (extracted)', 'right', c_ext, ALLOW_FING)
    jv = m.jvals(tl, lift=m.lift0)
    goal = {'lift_joint': m.lift0 + m.LIFT_STEP, 'slider_left_joint': m.sl, 'slider_right_joint': m.sr}
    mi.set_phase(ph_l)
    r = mi.ompl('gantry', jv, {'lift_joint': goal['lift_joint']}, ph_l, tol=1e-4, tmax=15.0)
    record('LIFT', 'lift joint +50 mm with the carton attached to the right gripper (group gantry)', 'ompl', ph_l, tl, r)
    return rows


# ====================================================================== parallel check
def parallel_check(mi, m, dt, log, windows=None):
    tm = m.tm
    s1, s3, s4a = m.seg('left', 'L1 '), m.seg('left', 'L3'), m.seg('left', 'L4a')
    t_l1b = s1['start'] + s1['t'][7]
    t_dec = s3['start'] + s3['t'][0]
    t_lo = s4a['start'] + s4a['t'][0]
    t_c0, t_vent, t_end = tm['t_clamp0'], tm['t_vent'], m.p['t_end']

    def phase_at(t):
        c = m.carton_cab(t)
        if t < t_l1b:
            return Phase('P0 world, no allowance', 'world', m.c_rest)
        if t < t_dec:
            return Phase('P1 world, tool<->target (press / decompression)', 'world', m.c_rest, ALLOW_TOOL)
        if t < t_vent:
            return Phase('P2 attached left' + (' + finger<->target (clamp)' if t >= t_c0 else ''), 'left', c, ALLOW_FING if t >= t_c0 else ())
        return Phase('P3 attached right, finger<->target' + (' + tool<->target (lift-off)' if t < t_lo else ''), 'right', c, ALLOW_FING + (ALLOW_TOOL if t < t_lo else ()))

    n = int(math.ceil(t_end / dt))
    times = sorted(set([min(i * dt, t_end) for i in range(n + 1)] + [t_l1b, t_dec, t_c0, t_vent, t_lo, tm['t_pull_end'], tm['t_clamp_end'], tm['t_extract0'], tm['t_extract_end'], tm['t_lift0'], t_end]))
    if windows:                                                    # optional: only the sample times inside these (t_from, t_to) windows (padding calibration of the free-space transits)
        times = [t for t in times if any(a <= t <= b for a, b in windows)]
    bad, intervals = [], {}
    nvalid = 0
    for t in times:
        ph = phase_at(t)
        jv = m.jvals(t)
        if ph.mode == 'world':
            mi.set_phase(ph)
        else:
            mi.set_phase_attached(ph)
        ok, cs, dep = mi.validity(jv, ph)
        if ok:
            nvalid += 1
        else:
            segl, segr = seg_name(m, 'left', t), seg_name(m, 'right', t)
            bad.append(dict(t=round(t, 3), contacts=[list(c) for c in cs], depth_m=round(dep, 5), phase=ph.name, left=segl, right=segr))
            for c in cs:
                iv = intervals.setdefault(c, [t, t, dep, segl, segr])
                iv[1], iv[2] = t, max(iv[2], dep)
    return dict(dt_s=dt, n_states=len(times), n_valid=nvalid, n_invalid=len(bad), t_end_s=t_end,
                windows=dict(press_allow_from=t_l1b, decompression_end=t_dec, clamp_start=t_c0, vent=t_vent, liftoff_allow_until=t_lo),
                invalid_states=bad[:200], contact_intervals=[dict(pair=list(k), t_from=round(v[0], 3), t_to=round(v[1], 3), max_depth_m=round(v[2], 5), left_at_first=v[3], right_at_first=v[4]) for k, v in intervals.items()])


def seg_name(m, arm, t):
    for s in m.segs[arm]:
        if s['start'] <= t <= s['start'] + s['dur']:
            return s['name']
    return 'idle'


def _set_phase_attached(self, ph):
    """attached phases: the world carries no target object, the ACM carries ph.allow; the attached pose is part of every request (rs()), so the phase key ignores c"""
    key = (ph.mode, ph.allow)
    if self.cur == key:
        return
    if self.target_in_world:
        ps = PlanningScene()
        ps.world.collision_objects = [CollisionObject(id=TARGET, operation=CollisionObject.REMOVE)]
        self.apply(ps)
        self.target_in_world = False
    ps = PlanningScene()
    ps.allowed_collision_matrix = self.acm_with(ph.allow)
    self.apply(ps)
    self.cur = key
    self.want_allow = ph.allow


MI.set_phase_attached = _set_phase_attached


# ====================================================================== reports
def write_md(res, path):
    L = []
    L.append('# MoveIt sample pick T2 (S60 operating plan): plan-only check\n')
    L.append(f"Generated {res['meta']['date']}.  Plan: `{res['meta']['plan']}` (target {res['meta']['target']}, shelf {res['meta']['shelf']}).  Robot model: `{res['meta']['urdf']}`.  mock_hardware, plan only, nothing executed.\n")
    L.append('Exact command / environment:\n')
    L.append('```\n' + res['meta']['command'] + '\n```\n')
    for k, v in res['meta']['environment'].items():
        L.append(f'* {k}: {v}')
    L.append('')
    sm = res['summary']
    L.append(f"## Result\n\n* sequence segments planned OK: **{sm['segments_ok']} / {sm['segments_total']}** (controls excluded); negative controls rejected: {sm['controls_rejected']} / {sm['controls_total']}")
    inf = [r['id'] for r in res['segments'] if r.get('informational')]
    if inf:
        L.append(f"* informational rows (not counted, expected to fail): {', '.join(inf)} - the plan starts the right descent while the left arm is still at the press pose and relies on the left arm already pulling away; "
                 'with the left arm frozen at the press pose the right fingers hit arm_left_link5.  The timed combination is covered by the parallel check.')
    L.append(f"* parallel check: **{res['parallel']['n_valid']} / {res['parallel']['n_states']}** states valid (dt {res['parallel']['dt_s']} s), {res['parallel']['n_invalid']} invalid")
    L.append(f"* move_group lost part of its scene state (target ACM pairs / world objects) {len(res['scene_state_repairs'])} time(s) between service calls; every such case was detected (state compared before / after each call) and the call repeated: {json.dumps(res['scene_state_repairs'][:6])}")
    L.append('')
    L.append('## Per segment\n')
    L.append('| id | segment | kind | planner | ok | fraction | error | plan time s | path states checked / invalid | end vs plan (rad) | contacts |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for r in res['segments']:
        if r.get('control'):
            continue
        e = r.get('end_vs_plan_joint_max_rad', r.get('goal_err_max_rad'))
        L.append(f"| {r['id']} | {r['desc']} | {r['kind']} | {r['planner'] if 'planner' in r else '-'} | {'**yes**' if r['ok'] else '**NO**'} | {r.get('fraction', '-')} | {r.get('error')} | {r.get('plan_time_s', '-')} | "
                 f"{r.get('path_states_checked', '-')} / {r.get('path_invalid_states', '-')} | {('%.4f' % e) if e is not None else '-'} | {r.get('contacts') or r.get('start_contacts') or r.get('diagnosis_first_invalid_without_avoidance') or '-'} |")
    L.append('')
    L.append('## Negative controls (allowance removed; the plan is expected to be REJECTED)\n')
    L.append('| id | what | fraction | error | contacts / first invalid state | result |')
    L.append('|---|---|---|---|---|---|')
    for r in res['segments']:
        if not r.get('control'):
            continue
        L.append(f"| {r['id']} | {r['desc']} | {r.get('fraction', '-')} | {r.get('error')} | {r.get('contacts') or r.get('diagnosis_first_invalid_without_avoidance') or r.get('start_contacts') or r.get('goal_contacts') or '-'} | {r['control_result']} |")
    L.append('')
    pc = res['parallel']
    L.append('## Parallel check (both arms + lift + fingers + carton, plan timeline)\n')
    L.append(f"{pc['n_states']} states (dt <= {pc['dt_s']} s plus every phase boundary) through `/check_state_validity`; windows (s): {json.dumps({k: round(v, 3) for k, v in pc['windows'].items()})}.\n")
    if not pc['n_invalid']:
        L.append('**No contact in any state.**\n')
    else:
        L.append('| contact pair | from t | to t | max depth m | left segment at first | right segment at first |')
        L.append('|---|---|---|---|---|---|')
        for iv in pc['contact_intervals']:
            L.append(f"| {iv['pair'][0]} - {iv['pair'][1]} | {iv['t_from']} | {iv['t_to']} | {iv['max_depth_m']} | {iv['left_at_first']} | {iv['right_at_first']} |")
        L.append('')
    pps = res.get('parallel_padded') or []
    if pps:
        L.append('### Information sweeps with link padding on every robot link (NOT part of the result)\n')
        L.append('The same 789-state sweep with the robot links padded (MoveIt pads meshes approximately, so the numbers are indicative).  The carton inside its 1 mm slot (shelf board, neighbours 028 / 030) is always flagged once padded: '
                 'that is the design clearance of the pulled carton, not a robot contact.  Robot-versus-world pairs show where the plan gets close:\n')
        L.append('| padding mm | valid / states | robot pairs that touch (excluding the carton slot) | time window s |')
        L.append('|---|---|---|---|')
        for pp in pps:
            rob = [iv for iv in pp['contact_intervals'] if TARGET not in iv['pair'] or iv['pair'][0].startswith('arm_')]
            L.append(f"| {pp['padding_mm']} | {pp['n_valid']} / {pp['n_states']} | " + ('; '.join(f"{iv['pair'][0]} - {iv['pair'][1]}" for iv in rob) or 'none') + ' | ' + ('; '.join(f"{iv['t_from']}-{iv['t_to']}" for iv in rob) or '-') + ' |')
        L.append('')
    L.append('## Planning scene objects (frame `world`; sizes are the cabinet-frame x / y / z extents in mm, centre in the cabinet frame)\n')
    cnt = {}
    for o in res['scene_objects']:
        cnt[o['kind']] = cnt.get(o['kind'], 0) + 1
    L.append('Counts: ' + ', '.join(f'{k} {v}' for k, v in cnt.items()) + f", total {len(res['scene_objects'])}.  Cabinet -> world: R = {res['meta']['cabinet_to_world']['R']}, t = {res['meta']['cabinet_to_world']['t']}.\n")
    L.append('| id | kind | size mm (x y z) | centre in cabinet m | note |')
    L.append('|---|---|---|---|---|')
    for o in res['scene_objects']:
        note = o.get('carton') or (f"{o.get('n_cartons')} cartons ({o.get('box')})" if o['kind'] == 'stock' else o.get('box', ''))
        L.append(f"| {o['id']} | {o['kind']} | {' x '.join('%.1f' % (d * 1000) for d in o['dims'])} | {', '.join('%.3f' % x for x in o['c'])} | {note} |")
    L.append('')
    Path(path).write_text('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dt', type=float, default=0.04)
    ap.add_argument('--rviz', action='store_true', help='publish the planned trajectories as moveit_msgs/DisplayTrajectory on /display_planned_path (RViz: use_rviz:=true in the launch)')
    ap.add_argument('--skip-sweep', action='store_true')
    ap.add_argument('--padding-mm', default='', help='comma list, e.g. 6,8,12: additional INFORMATION sweeps with this link padding (mm) on every robot link; the main result always uses padding 0')
    ap.add_argument('--out', default=str(OUTJ))
    ap.add_argument('--paths-out', default='', help='write the raw MoveIt trajectories of the planned segments (joint names, positions, MoveIt time stamps) to this JSON (input of tools/export_plan_topdown_t2_moveit.py)')
    ap.add_argument('--plan', default=str(PLAN), help='plan JSON whose timeline is checked in the parallel check (default: the S60 plan); the segments are always planned from the plan given here too')
    ap.add_argument('--check-only', action='store_true', help='skip the segment planning, only run the parallel check of --plan (a MoveIt-planned plan from tools/export_plan_topdown_t2_moveit.py)')
    a = ap.parse_args()
    assert os.environ.get('ROS_DOMAIN_ID') not in (None, '', '11'), 'set an unused ROS_DOMAIN_ID (never 11) and ROS_LOCALHOST_ONLY=1'
    assert os.environ.get('ROS_LOCALHOST_ONLY') == '1', 'ROS_LOCALHOST_ONLY=1 required'
    m = Model(plan_path=Path(a.plan))
    objs = build_scene(m)
    rclpy.init()
    mi = MI(m, objs)
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    mi.clear_and_load()
    log(f'scene loaded: {len(objs)} objects')
    rows = [] if a.check_only else run_sequence(mi, m, log)
    if a.paths_out:
        Path(a.paths_out).write_text(json.dumps(dict(plan=str(a.plan), scene_objects=len(objs), vel_acc_scaling=VEL_SCALE, paths=PATHS), indent=1))
    par = dict(dt_s=a.dt, n_states=0, n_valid=0, n_invalid=0, windows={}, invalid_states=[], contact_intervals=[]) if a.skip_sweep else parallel_check(mi, m, a.dt, log)
    log(f"parallel check: {par['n_valid']}/{par['n_states']} valid")
    par_pad = []
    for pd in [float(x) for x in a.padding_mm.split(',') if x.strip()]:
        if a.skip_sweep:
            break
        mi.set_padding(pd / 1000.0)
        pp = parallel_check(mi, m, a.dt, log)
        pp['padding_mm'] = pd
        par_pad.append(pp)
        mi.set_padding(0.0)
        log(f"information sweep with {pd} mm link padding: {pp['n_valid']}/{pp['n_states']} valid")
    main_rows = [r for r in rows if not r.get('control') and not r.get('informational')]
    ctrl = [r for r in rows if r.get('control')]
    res = dict(meta=dict(date=time.strftime('%Y-%m-%d %H:%M:%S'), plan=str(Path(a.plan).resolve().relative_to(HERE.parent)) if Path(a.plan).resolve().is_relative_to(HERE.parent) else str(a.plan), urdf=URDF, target=m.p['carton'], shelf=m.p['shelf'], cabinet_to_world=m.p['cabinet_to_world'],
                         command='ROS_DOMAIN_ID=%s ROS_LOCALHOST_ONLY=1 nice -n 19 python3 tools/moveit_sample_pick.py %s' % (os.environ['ROS_DOMAIN_ID'], ' '.join(sys.argv[1:])),
                         environment=dict(ros_distro=os.environ.get('ROS_DISTRO'), ROS_DOMAIN_ID=os.environ['ROS_DOMAIN_ID'], ROS_LOCALHOST_ONLY=os.environ['ROS_LOCALHOST_ONLY'], python=platform.python_version(),
                                          moveit='moveit_ros_move_group 2.5.x (Humble), OMPL RRTConnect, KDL IK 0.25 s', launch='launch/medicine_grasp_v7.launch.py hardware_protocol:=mock_hardware (allow_trajectory_execution false)',
                                          wall_s=round(time.time() - t0, 1))),
               summary=dict(segments_total=len(main_rows), segments_ok=sum(1 for r in main_rows if r['ok']), controls_total=len(ctrl), controls_rejected=sum(1 for r in ctrl if not r['ok'])),
               scene_objects=objs, segments=rows, parallel=par, parallel_padded=par_pad, scene_state_repairs=mi.repairs)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    write_md(res, OUTM if a.out == str(OUTJ) else Path(a.out).with_suffix('.md'))
    log(f"segments ok {res['summary']['segments_ok']}/{res['summary']['segments_total']}; controls rejected {res['summary']['controls_rejected']}/{res['summary']['controls_total']}; wrote {a.out}")
    mi.apply_clean()
    if a.rviz:
        mi.display()
    mi.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
