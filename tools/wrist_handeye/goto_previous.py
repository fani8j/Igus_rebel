#!/usr/bin/env python3
"""Move the arm from its current pose to one of the joint poses of a PREVIOUS calibration run (samples.json), so that
wrist_handeye.py can start from a pose near the board instead of from home.

Every previous pose is checked against TODAY's board (scene camera) before anything moves:
- state validity in the FULL safety scene (table slab + board stand from today's board, pole/head pads +50 mm, plus
  whatever the running stack has: table, parked right arm, camera pole/head);
- today's board must be predicted fully inside the wrist image (10 % margin) with the camera mount from the previous
  run's result.yaml (or the nominal mount), else the pose is not used;
- the closest usable pose (max joint change) is the goal unless --index is given.
For the move itself only the pole/head PADS are lifted (as in leave_home.py; the real pole/head stay), the plan gets the
same checks as wrist_handeye.py (first point, goal, detour, joint6, waypoint collisions).
Plan-only by default; --execute moves (real hardware: --real + typed MOVE + Enter). Ctrl-C / q cancels at once.
All whe_* objects are removed at exit.

    python3 goto_previous.py --run <old run dir>                     # plan only, lists every old pose
    python3 goto_previous.py --run <old run dir> --execute --real    # move (real)
"""
import argparse
import json
import os
import signal
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import handeye_math as hm  # noqa: E402
import wrist_handeye as wh  # noqa: E402

PADS = ("whe_pole_pad", "whe_head_pad")


def load_mount(run_dir):
    f = os.path.join(run_dir, "result.yaml")
    if not os.path.exists(f):
        return hm.nominal_T_link6_optical(), "nominal"
    try:
        return wh.mount_from_args(argparse.Namespace(mount_yaml=f, mount_xyz=None, mount_rpy=None)), f
    except Exception as e:  # noqa: BLE001 - a result.yaml without top-level xyz: fall back to the nominal mount
        wh.info("WARN: %s not readable as a mount (%s); using the nominal mount" % (f, e))
        return hm.nominal_T_link6_optical(), "nominal"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="previous wrist_handeye run dir (samples.json, result.yaml)")
    ap.add_argument("--board-json", help="use the board pose stored in a run's board.json (e.g. when the arm hides the board)")
    ap.add_argument("--home", action="store_true", help="goal = home (all joints 0) instead of a calibration view")
    ap.add_argument("--index", type=int, help="use this sample index instead of the closest usable one")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--scale", type=float, default=0.10)
    ap.add_argument("--group", default="igus_rebel_arm")
    ap.add_argument("--targets", default=wh.DEFAULT_TARGETS)
    ap.add_argument("--slab-thickness", type=float, default=0.30)
    ap.add_argument("--stand-extra", type=float, default=0.03)
    args = ap.parse_args(argv)
    if not 0.01 <= args.scale <= 0.25:
        raise SystemExit("--scale must be within 0.01..0.25")
    wh.require_domain()
    if not args.home and not args.run:
        raise SystemExit("give --run <old run dir> or --home")
    samples = [] if args.home else json.load(open(os.path.join(args.run, "samples.json")))["samples"]
    import ros_io
    from ros_io import UserStop
    from rebel_dual_arm_calibration import targets

    spec = targets.load_table_board(args.targets)
    det = targets.TargetDetector({"table": spec})
    bw, bh = spec.board_size()
    io = ros_io.IO(args.group)
    signal.signal(signal.SIGINT, lambda s, f: io.request_stop("SIGINT"))
    signal.signal(signal.SIGTERM, lambda s, f: io.request_stop("SIGTERM"))
    rc = 1
    try:
        comps = io.hardware_components()
        if not comps:
            raise SystemExit("no hardware component reported - refusing")
        is_mock = all(c == "mock_components/GenericSystem" for _, c, _ in comps)
        wh.info("hardware: %s -> %s" % (comps, "MOCK" if is_mock else "REAL"))
        if args.real and is_mock:
            raise SystemExit("REFUSED: --real on mock hardware")
        if args.execute and not is_mock and not args.real:
            raise SystemExit("REFUSED: real hardware needs --real")
        if args.board_json:
            T_bb = np.array(json.load(open(args.board_json))["T_base_board"], float)
            wh.info("board pose from %s (not re-measured)" % args.board_json)
        else:
            T_bb, spread, nb = wh.locate_board_scene(io, spec, det)
            wh.info("board from the scene camera: %d frames, spread %.2f mm" % (nb, spread["pos_rms_mm"]))
        corners = wh.board_report(T_bb, bw, bh)
        ci = io.wait_camera_info("wrist", 3.0)
        if ci is None:
            if not is_mock:
                raise RuntimeError("no /arm_left/wrist_camera/color/camera_info")
            K, D, size = wh.DEFAULT_K, np.zeros(5), (1280, 800)
        else:
            K, D = wh.KD(ci)
            size = (ci.width, ci.height)
        X, xsrc = (hm.nominal_T_link6_optical(), "nominal") if args.home else load_mount(args.run)
        wh.info("camera mount for the view check: %s" % xsrc)
        io.wait_standstill(1.0, 0.002, timeout=5.0)
        q0 = io.wait_joint_states()
        wh.info("start joints (deg): %s" % np.round(np.degrees(q0), 1).tolist())
        ok0, c0 = io.state_validity(q0)
        if not ok0:
            raise RuntimeError("start state collides even WITHOUT the safety pads: %s - refusing" % c0)
        wh.apply_safety_scene(io, corners, args)

        if args.home:
            qg = np.zeros(6)
            gi = "home (all joints 0)"
            io.remove_objects(list(PADS))   # home sits inside the pole/head pads; the real pole/head stay
            okg, cgc = io.state_validity(qg)
            if not okg:
                raise RuntimeError("home is in collision even without the pads: %s" % cgc)
            samples = None
        usable = []
        wh.info("previous poses vs today's board and scene:")
        for i, s in enumerate(samples or []):
            q = np.array(s["q"], float)
            T6 = np.array(s["T_base_link6"], float)
            ok, cc = io.state_validity(q)
            view = hm.corners_in_view(T6 @ X, T_bb, bw, bh, K, D, size, 0.10)
            dist = float(np.linalg.norm((T6 @ X)[:3, 3] - T_bb[:3, 3]))
            d = float(np.max(np.abs(q - q0)))
            good = ok and view and abs(q[5] - q0[5]) <= 3.14
            wh.info("  #%2d joints %s | valid %s%s | board in view %s | cam-board %.2f m | max change %.0f deg%s"
                    % (i, np.round(np.degrees(q), 1).tolist(), "yes" if ok else "NO", "" if ok else " %s" % cc[:2],
                       "yes" if view else "NO", dist, np.degrees(d), "  <- usable" if good else ""))
            if good:
                usable.append((d, i, q))
        if samples is None:
            pick = [(0.0, gi, qg)]
        elif args.index is not None:
            pick = [u for u in usable if u[1] == args.index]
            if not pick:
                raise RuntimeError("pose #%d is not usable (see the list)" % args.index)
        else:
            pick = sorted(usable)
        if pick:
            _, gi, qg = pick[0]
            label = gi if isinstance(gi, str) else "previous pose #%d" % gi
            wh.info("goal: %s, joints (deg) %s" % (label, np.round(np.degrees(qg), 1).tolist()))
        else:
            if args.index is not None:
                raise RuntimeError("pose #%d is not usable" % args.index)
            # no previous pose fits today's board: the nearest fresh first view (same search as leave_home.py,
            # IK against the FULL safety scene, seeded from forward-leaning postures)
            wh.info("no previous pose fits today's board; searching a fresh first view above it ...")
            seeds = [np.radians([0, 45, 60, 0, 60, 0]), np.radians([-30, 45, 60, 0, 60, 0]), np.radians([-20, 30, 70, 0, 70, 0])]
            best, found = None, 0
            cands = hm.orbit_candidates(T_bb, tilts=(15, 25, 35), rolls=(0,), dists=(0.36, 0.42))
            for c in cands:
                io.check_stop()
                if found >= 8:
                    break
                if not hm.corners_in_view(c.T_base_cam, T_bb, bw, bh, K, D, size, 0.10):
                    continue
                T6 = c.T_base_cam @ hm.inv_T(X)
                for sd in seeds:
                    q = io.compute_ik(T6, sd, avoid_collisions=True)
                    if q is None or abs(q[5] - q0[5]) > 3.14 or np.max(np.abs(q - q0)) > np.radians(120):
                        continue
                    found += 1
                    d = float(np.max(np.abs(q - q0)))
                    if best is None or d < best[0]:
                        best = (d, q, c)
            if best is None:
                raise RuntimeError("no reachable first view found - jog the arm near the board manually")
            _, qg, cg = best
            gi = "fresh view tilt %.0f az %.0f dist %.2f" % (cg.tilt, cg.azimuth, cg.dist)
            wh.info("goal: %s ; joints (deg) %s" % (gi, np.round(np.degrees(qg), 1).tolist()))
            okg, cgc = io.state_validity(qg)
            if not okg:
                raise RuntimeError("goal state invalid in the full safety scene: %s" % cgc)

        if not args.home:   # (--home lifted them above already)
            io.remove_objects(list(PADS))   # lift ONLY the pads for this move (real pole/head stay)
        times, pos, jt, _ = io.plan(q0, qg, args.scale)
        cf, _ = io.path_collision_free(pos)
        prob = wh.check_plan(io.wait_joint_states(), qg, pos, q0, cf)
        if prob:
            raise RuntimeError("plan rejected: %s" % "; ".join(prob))
        wh.info("plan: %.1f s at scale %.2f, max joint change %.1f deg, %d points, collision-free (real pole/head, slab, stand, "
                "table, parked right arm)" % (times[-1], args.scale, np.degrees(np.max(np.abs(qg - q0))), len(pos)))
        if not args.execute:
            wh.info("PLAN ONLY - nothing moved. Re-run with --execute%s to move." % ("" if is_mock else " --real"))
            rc = 0
            return rc
        if not is_mock:
            wh.info("*** REAL HARDWARE: the arm WILL MOVE to calibration start pose (%s). ***" % gi)
            if io.prompt("Type MOVE to continue: ").strip() != "MOVE":
                raise SystemExit("not confirmed")
        io.prompt("Press Enter to execute (q + Enter cancels): ")
        q_now = io.wait_joint_states()
        if np.max(np.abs(q_now - q0)) > 0.01:
            raise RuntimeError("the arm moved since planning - refusing")
        wh.info("executing ... (q or Ctrl-C cancels immediately)")
        io.execute(jt)
        io.wait_standstill(1.0, 0.002)
        q1 = io.wait_joint_states()
        wh.info("reached; joints (deg) %s ; error %.4f rad" % (np.round(np.degrees(q1), 1).tolist(), np.max(np.abs(q1 - qg))))
        wh.info("now run: python3 wrist_handeye.py --plan-only, then --execute --real --auto")
        rc = 0
    except UserStop as e:
        wh.info("STOPPED: %s - active goal cancelled, the arm holds where it is" % e)
    except SystemExit as e:
        wh.info(str(e))
    except Exception as e:  # noqa: BLE001
        wh.info("ERROR: %s" % e)
    finally:
        io.cleaning = True
        try:
            left = io.whe_objects_present()
            if left:
                io.remove_objects(left)
            wh.info("safety scene cleanup: %s" % ("all whe_* objects removed" if not io.whe_objects_present() else "FAILED - remove whe_* manually"))
        except Exception as e:  # noqa: BLE001
            wh.info("cleanup error: %s" % e)
        io.shutdown()
    return rc


if __name__ == "__main__":
    sys.exit(main())
