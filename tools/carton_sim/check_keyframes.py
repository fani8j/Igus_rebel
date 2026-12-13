#!/usr/bin/env python3
"""Kinematic (no dynamics) check of a demo's taught keyframes against the closed carton: for every `type: pose` keyframe of a demo yaml
(tools/lid_open_friend/scripts/lid_open/demos/real/*.yaml) print the TCP in the Body frame and the deepest overlap (mm) of each arm geom with the
undeformed carton (flaps closed or `--start-open`).   python check_keyframes.py --demo <yaml> [--gripper xeg32|lehf20|tool_c_lehf20|tool_c_lehf10] [--start-open LidBack=180 ...]
[--box-pose X Y YAW_DEG] puts the box somewhere else than the demo's box_pose (the taught JOINTS are unchanged), [--calib-base] moves the arm base by the post-v3 calibration,
[--grouped] prints the deepest overlap per group (fingers / jaws+SMC / tool static parts / link6 / links 4-5 + motors) instead of per geom."""
import argparse

import mujoco
import yaml

import arm_model as am


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", required=True)
    ap.add_argument("--gripper", default=None)
    ap.add_argument("--box-pose", nargs=3, type=float, default=None, metavar=("X", "Y", "YAW_DEG"))
    ap.add_argument("--calib-base", action="store_true")
    ap.add_argument("--grouped", action="store_true")
    ap.add_argument("--start-open", nargs="*", default=[])
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL")
    a = ap.parse_args()
    demo = yaml.safe_load(open(a.demo))
    so = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.start_open} or None
    ov = {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set}
    if a.calib_base:
        ov["arm.base_offset_world"] = [float(v) for v in am.calib_base_offset_world()]
    sc = am.build_arm_scene(a.box_pose if a.box_pose else demo["box_pose"], {k: demo["box_size"][k] for k in ("length", "width", "height")}, crush=False, gripper=a.gripper,
                            start_open=so, overrides=ov)
    m, d = sc.model, sc.data
    sc.set_jaws()
    sc.settle(1.0)
    arm = set(sc.arm_geoms)
    H = demo["box_size"]["height"]
    print(f"box pose {a.box_pose if a.box_pose else demo['box_pose']}{' (demo: ' + str(demo['box_pose']) + ')' if a.box_pose else ''}{' base shift ' + str(ov['arm.base_offset_world']) if a.calib_base else ''}, lid top at Body z = {H / 2 + demo['box_size'].get('lid', 0.005):.4f}, gripper {sc.gripper}")
    for st in demo["steps"]:
        if st["type"] != "pose":
            continue
        d.qpos[sc.qadr] = st["joints"]
        mujoco.mj_forward(m, d)
        worst = {}
        for i in range(d.ncon):
            c = d.contact[i]
            for g in c.geom:
                if g in arm and c.dist < 0:
                    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)[len(am.PREFIX):]
                    worst[n] = min(worst.get(n, 0.0), c.dist * 1e3)
        if a.grouped:
            grp = {}
            for n, v in worst.items():
                g = ("fingers" if "finger" in n else "jaws+SMC body" if ("jaw" in n or "lehf" in n) else "tool static" if "_tc_" in n or "_t10_" in n or "_t20_" in n else
                     "link6" if n.startswith("link6") else "link4/5+motor5")
                grp[g] = max(grp.get(g, 0.0), -v)
            print(f"{st['name']:10s} TCP(Body) {sc.world_to_body(sc.tcp_world()).round(3)}  max overlap mm per group: {({k: round(v, 1) for k, v in sorted(grp.items())})}")
            continue
        print(f"{st['name']:10s} TCP(Body) {sc.world_to_body(sc.tcp_world()).round(3)}  overlap mm: {({k: round(-v, 1) for k, v in worst.items()})}")


if __name__ == "__main__":
    main()
