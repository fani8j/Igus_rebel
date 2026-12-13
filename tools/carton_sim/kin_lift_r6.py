#!/usr/bin/env python3
"""Round 6 lift check for the NEWER setup: where does the closed finger-end sit, in the Body frame, at the taught contact keyframes of a demo yaml
(lid_open/demos/real/hub/*.yaml, recorded with lift_joint -0.2003), for a candidate arm lift?  Also checks that the MuJoCo FK reproduces the demo's stored `link6_in_box`.
Frame bookkeeping: Body origin = box centre at table_top + H/2; the planner's lid top is Body z = H/2 + lid (0.005); LidFront occupies Body X in [-W/2, ~-gap/2],
hinge at X = -W/2 (the free edge at the 6 mm seam, X ~ 0). dz = fingertip z minus the lid top; 'u' = distance from the hinge along X.
    python kin_lift_r6.py --demo <yaml> [--lifts -0.2003 -0.11 ...] [--tool tool_c_lehf20_r6]   (venv python, MUJOCO_GL not needed)
"""
import argparse
import sys

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

import arm_model as am


def run(demo_path, lifts, tool, flap_out=None):
    demo = yaml.safe_load(open(demo_path))
    bs = {k: demo["box_size"][k] for k in ("length", "width", "height")}
    H, W, L, lid = bs["height"], bs["width"], bs["length"], demo["box_size"].get("lid", 0.005)
    top = H / 2 + lid
    rows = []
    for lift in lifts:
        sc = am.build_arm_scene(demo["box_pose"], bs, crush=False, overrides={"arm.gripper": tool, "arm.lift": lift, "carton.target_spacing": 0.1}, gripper=tool)
        d, m = sc.data, sc.model
        for st in demo["steps"]:
            if st["type"] != "pose":
                continue
            d.qpos[sc.qadr] = st["joints"]
            mujoco.mj_forward(m, d)
            p6, R6 = sc.link6_world()
            Rb, pb = sc.R_body, sc.p_body
            p_in = Rb.T @ (p6 - pb)
            R_in = Rb.T @ R6
            ref_p = np.array(st["link6_in_box"]["pos"])
            ref_R = Rot.from_quat(st["link6_in_box"]["quat_xyzw"]).as_matrix()
            tip = sc.world_to_body(sc.tcp_world())                                      # closed finger-end midpoint (model)
            plan_tip = sc.world_to_body(p6 + R6 @ np.array([-0.1002, 0.0, 0.081]))     # the planner's FINGER_UNTURNED point
            rows.append(dict(lift=lift, kf=st["name"], dpos_mm=float(np.linalg.norm(p_in - ref_p) * 1e3), drot_deg=float(np.degrees(Rot.from_matrix(R_in @ ref_R.T).magnitude())),
                             tip=tip, plan_tip=plan_tip, dz_tip=float(tip[2] - top), dz_plan=float(plan_tip[2] - top), u_tip=float(tip[0] + W / 2)))
    return rows, dict(top=top, W=W, L=L, H=H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--lifts", nargs="+", type=float, default=[-0.2003, -0.11])
    ap.add_argument("--tool", default="tool_c_lehf20_r6")
    a = ap.parse_args()
    rows, info = run(a.demo, a.lifts, a.tool)
    print(f"lid top Body z {info['top']:.4f}; W {info['W']}, L {info['L']}; tool {a.tool}")
    for r in rows:
        print(f"lift {r['lift']:+.4f} {r['kf']:9s} FK vs link6_in_box {r['dpos_mm']:.3f} mm {r['drot_deg']:.4f} deg | tip(model) X{r['tip'][0]:+.3f} Y{r['tip'][1]:+.3f} Z{r['tip'][2]:+.3f} "
              f"u {r['u_tip']:.3f} dz {r['dz_tip']:+.4f} | planner-point dz {r['dz_plan']:+.4f}")


if __name__ == "__main__":
    main()
