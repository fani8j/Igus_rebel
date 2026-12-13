#!/usr/bin/env python3
"""Flap spring-back (bounce-back) diagnostic, MuJoCo 4.0.1. The r6 box (setup `r6_lehf20_443` carton overrides: flap_gap 0.012, fixture hold, untaped, crush off) with the arm
parked 1.5 m above the table; ONE major / minor flap is pushed open by a smooth external load and released completely.

Push: a PI controller on the flap opening angle (`flap_angles()`, the same angle as the replays) computes a total force F; F / n is applied (d.xfrc_applied) on every free-edge vertex
body (`fmaj_i` / `fmin_i`) along the tangent of the hinge arc, t = sin(th) * out + cos(th) * z (direction of increasing opening angle th, Body frame -> world). The angle reference ramps at
`--rate` deg/s to the target, holds `--hold` s (force keeps the angle there), then the force is ramped to 0 within 0.05 s and the flap is free for `--after` s (3 s). Spring-back = angle at
the end of the hold minus the angle `--after` s after the release. One fresh simulation per target (worker process, nice 19, at most --jobs at once).

    MUJOCO_GL=egl nice -n 19 python flap_bounce_test.py --outdir OUT [--flap LidFront] [--targets 45 90 135 180] [--set carton.crease_yield_moment=15 ...] [--jobs 4]
Outputs in OUT: bounce_<flap>_<target>.csv (t, angle, force, phase), angle_vs_time.png (all targets, t = 0 at the release), bounce_<flap>.mp4 (640x480, 30 fps, libx264 yuv420p, fixed
camera looking along the hinge line, overlay: target / live angle / phase), summary.json + summary.md (spring-back table). Does not touch config/*.yaml (overrides in memory only)."""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FPS = 30
RELEASE_RAMP_S = 0.05
BOX = dict(length=0.443, width=0.306, height=0.343)
BOX_POSE = (0.0, -0.5944, 90.0)         # x, y, yaw deg (a 3cams r6 episode pose); the fixture holds it


def parse_set(items):
    import yaml
    return {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in items}


def r6_overrides(extra):
    """carton / scene overrides of the r6 setup (no boards: they only matter for the arm and would sit in the video), arm parked 1.5 m up, crush off, then `--set`."""
    import replay_episode as rp
    spec = rp.resolve_setup_spec("r6_lehf20_443")
    ov = dict(spec["overrides"])
    ov.pop("scene.boards", None)
    ov["scene.boards"] = []
    ov["arm.base_offset_world"] = [0.0, 0.0, 1.5]
    ov.update(extra)
    return ov


def build(extra):
    import mujoco
    import arm_model as am
    sc = am.build_arm_scene(BOX_POSE, BOX, taped=False, crush=False, overrides=r6_overrides(extra))
    sc.set_arm_q(np.array([0, 0.3, 0.6, 0, 0.8, 0.0]))
    sc.set_jaws()
    return sc


def font(size):
    from PIL import ImageFont
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_camera(sc, flap):
    """Fixed free camera looking along the hinge line (horizontal), the flap's swing plane is the image plane; the opening side is on the right of the image."""
    import mujoco
    import arm_model as am
    axis = 1 if flap in ("LidFront", "LidBack") else 0           # hinge = Body Y for the major, Body X for the minor flaps
    hinge = sc.R_body[:, axis]
    out = sc.R_body @ np.array(am.FLAP_OUT_BODY[flap])
    fwd = -hinge
    if np.cross(fwd, [0, 0, 1.0]) @ out < 0:                      # camera right = fwd x up; make the opening side appear on the right
        fwd = -fwd
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(sc.model, cam)
    top = sc.cfg["scene"].get("lid_top_z") or (sc.cfg["scene"]["table_top_z"] + BOX["height"] + 0.005)
    c = sc.p_body.copy()
    c[2] = top - 0.02
    half = BOX["length"] / 2 if axis == 1 else BOX["width"] / 2
    c = c + out * (-half * 0.0 + 0.05)                            # a bit towards the opening side: the swing is 14 cm deep
    cam.lookat[:] = c
    cam.distance = 1.15
    cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.elevation = 0.0
    sc.model.vis.global_.fovy = 36.0
    sc.model.vis.headlight.ambient[:] = 0.45
    sc.model.vis.headlight.diffuse[:] = 0.7
    return cam


def run_target(a, target, outdir):
    """One simulation: push to `target` deg, hold, release, record. Writes CSV and the frame JPEGs (frames/<target>/f%05d.jpg). Returns the summary dict."""
    import mujoco
    import arm_model as am
    from PIL import Image, ImageDraw
    sc = build(parse_set(a.set))
    m, d = sc.model, sc.data
    dt = sc.dt
    for _ in range(int(1.0 / dt)):                                # settle the closed box under gravity
        mujoco.mj_step(m, d)
    free, _ = sc.flap_sets[a.flap]
    fname = am.FLAP_GROUP[a.flap][0]
    a0 = int(m.flex_vertadr[sc.flex[fname]])
    bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{fname}_{int(i) - a0}") for i in free]
    if not bids or min(bids) < 0:
        raise SystemExit(f"no free-edge bodies for {a.flap} ({fname}_i)")
    out_w = sc.R_body @ np.array(am.FLAP_OUT_BODY[a.flap])
    z_w = np.array([0.0, 0.0, 1.0])
    ang0 = sc.flap_angles()[a.flap]
    ramp_s = max(0.0, (target - ang0)) / a.rate
    t_rel = a.settle + ramp_s + a.hold                            # release time (force starts to drop)
    t_end = t_rel + a.after
    nstep = int(round(t_end / dt))
    cam = make_camera(sc, a.flap)
    rend = mujoco.Renderer(m, 480, 640) if not a.no_video else None
    fdir = os.path.join(outdir, "frames", f"{target:g}")
    os.makedirs(fdir, exist_ok=True)
    fnt, fnt_s = font(26), font(20)
    frame_every = max(1, int(round(1.0 / FPS / dt)))              # steps per video frame (dt 4 ms -> 8 steps = 31.25 fps sim time; encoded at FPS, 4 % slow motion)
    log_every = max(1, int(round(0.01 / dt)))
    rows, nf = [], 0
    integ, F, F_last = 0.0, 0.0, 0.0
    hold_angles = []
    for k in range(nstep + 1):
        t = k * dt
        ang = sc.flap_angles()[a.flap]
        if t < a.settle:
            ref, phase, F = ang0, "settle", 0.0
        elif t < a.settle + ramp_s + a.hold:
            ref = min(target, ang0 + a.rate * (t - a.settle))
            phase = "push" if t < a.settle + ramp_s else "hold"
            err = math.radians(ref - ang)
            integ = float(np.clip(integ + err * dt, -a.fmax / a.ki, a.fmax / a.ki))
            F = float(np.clip(a.kp * err + a.ki * integ, -a.fmax, a.fmax))
            if phase == "hold" and t > t_rel - 0.2:
                hold_angles.append(ang)
        else:
            phase = "release"
            F = F_last * max(0.0, 1.0 - (t - t_rel) / RELEASE_RAMP_S)
        if t < t_rel:
            F_last = F
        th = math.radians(ang)
        tang = math.sin(th) * out_w + math.cos(th) * z_w
        d.xfrc_applied[:] = 0
        for b in bids:
            d.xfrc_applied[b, :3] = tang * (F / len(bids))
        if k % log_every == 0:
            rows.append((round(t, 4), ang, F, phase))
        if rend is not None and k % frame_every == 0:
            rend.update_scene(d, cam)
            img = Image.fromarray(rend.render())
            dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, 640, 74], fill=(0, 0, 0))
            col = {"settle": (200, 200, 200), "push": (255, 190, 60), "hold": (120, 220, 120), "release": (110, 180, 255)}[phase]
            dr.text((10, 6), f"{a.flap}  target {target:g} deg", font=fnt, fill=(255, 255, 255))
            dr.text((10, 38), f"angle {ang:6.1f} deg   phase: {phase.upper()}   F {F:5.1f} N", font=fnt_s, fill=col)
            dr.text((400, 6), f"t {t:5.2f} s", font=fnt, fill=(255, 255, 255))
            img.save(os.path.join(fdir, f"f{nf:05d}.jpg"), quality=92)
            nf += 1
        mujoco.mj_step(m, d)
    d.xfrc_applied[:] = 0
    with open(os.path.join(outdir, f"bounce_{a.flap}_{target:g}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "angle_deg", "force_N", "phase"])
        for r in rows:
            w.writerow([f"{r[0]:.3f}", f"{r[1]:.3f}", f"{r[2]:.3f}", r[3]])
    pushed = float(np.mean(hold_angles)) if hold_angles else float("nan")
    after = float(rows[-1][1])
    post = np.array([r[1] for r in rows if r[0] >= t_rel])
    res = dict(flap=a.flap, target=target, start_deg=ang0, pushed_deg=pushed, after_deg=after, spring_back_deg=pushed - after, t_release=t_rel,
               peak_force_N=max(abs(r[2]) for r in rows), min_after_deg=float(post.min()), frames=nf)
    json.dump(res, open(os.path.join(outdir, f"result_{a.flap}_{target:g}.json"), "w"))
    return res


def write_outputs(a, outdir, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for r in results:
        rows = list(csv.DictReader(open(os.path.join(outdir, f"bounce_{a.flap}_{r['target']:g}.csv"))))
        t = np.array([float(x["t_s"]) for x in rows]) - r["t_release"]
        ang = np.array([float(x["angle_deg"]) for x in rows])
        ln, = ax.plot(t, ang, label=f"target {r['target']:g} deg: pushed {r['pushed_deg']:.1f} -> {r['after_deg']:.1f}, spring-back {r['spring_back_deg']:.1f} deg")
        ax.axhline(r["target"], color=ln.get_color(), ls=":", lw=0.8)
    ax.axvline(0, color="k", lw=1)
    ax.text(0.02, ax.get_ylim()[1] * 0.97, "release", va="top")
    ax.set_xlim(-12, a.after)
    ax.set_xlabel("time relative to the release (s); t < 0: push ramp and 1 s hold")
    ax.set_ylabel(f"{a.flap} opening angle (deg)")
    ax.set_title(f"Flap spring-back, variant '{os.path.basename(outdir)}' {' '.join(a.set)}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center left")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "angle_vs_time.png"), dpi=110)
    json.dump(results, open(os.path.join(outdir, "summary.json"), "w"), indent=1)
    with open(os.path.join(outdir, "summary.md"), "w") as f:
        f.write(f"| flap | target deg | pushed deg | angle {a.after:g} s after release | spring-back deg | peak force N |\n|---|---|---|---|---|---|\n")
        for r in results:
            f.write(f"| {r['flap']} | {r['target']:g} | {r['pushed_deg']:.1f} | {r['after_deg']:.1f} | {r['spring_back_deg']:.1f} | {r['peak_force_N']:.1f} |\n")
    if not a.no_video and shutil.which("ffmpeg"):
        mp4 = os.path.join(outdir, f"bounce_{a.flap}.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            n = 0
            for r in results:                                      # all targets in one video: renumber the frames in sequence
                fd = os.path.join(outdir, "frames", f"{r['target']:g}")
                for fn in sorted(os.listdir(fd)):
                    os.symlink(os.path.join(fd, fn), os.path.join(tmp, f"g{n:06d}.jpg"))
                    n += 1
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "g%06d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-crf", "20", mp4], check=True)
        shutil.rmtree(os.path.join(outdir, "frames"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--flap", default="LidFront", choices=["LidFront", "LidBack", "LidLeft", "LidRight"])
    ap.add_argument("--targets", nargs="*", type=float, default=[45, 90, 135, 180])
    ap.add_argument("--set", nargs="*", default=[], help="carton.yaml overrides, e.g. carton.crease_yield_moment=15")
    ap.add_argument("--rate", type=float, default=30.0, help="angle ramp deg/s")
    ap.add_argument("--hold", type=float, default=1.0)
    ap.add_argument("--after", type=float, default=3.0)
    ap.add_argument("--settle", type=float, default=0.5, help="s of recording before the push starts")
    ap.add_argument("--kp", type=float, default=300.0, help="N/rad")
    ap.add_argument("--ki", type=float, default=600.0, help="N/(rad s)")
    ap.add_argument("--fmax", type=float, default=60.0, help="N, total force limit")
    ap.add_argument("--jobs", type=int, default=4, help="parallel target workers (max 4)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--worker", type=float, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    if a.worker is not None:
        print(json.dumps(run_target(a, a.worker, a.outdir)))
        return
    jobs = max(1, min(4, a.jobs))
    pending, running, results = list(a.targets), [], {}
    base = [sys.executable, os.path.abspath(__file__), "--outdir", a.outdir, "--flap", a.flap, "--rate", str(a.rate), "--hold", str(a.hold), "--after", str(a.after),
            "--settle", str(a.settle), "--kp", str(a.kp), "--ki", str(a.ki), "--fmax", str(a.fmax)] + (["--no-video"] if a.no_video else []) + (["--set"] + a.set if a.set else [])
    import time
    while pending or running:
        while pending and len(running) < jobs:
            tg = pending.pop(0)
            running.append((tg, subprocess.Popen(base + ["--worker", str(tg)], stdout=subprocess.PIPE, text=True)))     # own children only
        for item in list(running):
            tg, p = item
            if p.poll() is not None:
                out = p.stdout.read()
                running.remove(item)
                if p.returncode != 0:
                    raise SystemExit(f"worker for target {tg} failed:\n{out}")
                results[tg] = json.loads(out.strip().splitlines()[-1])
                print(f"target {tg:g}: {results[tg]}", flush=True)
        time.sleep(0.5)
    write_outputs(a, a.outdir, [results[t] for t in a.targets])
    print(open(os.path.join(a.outdir, "summary.md")).read())


if __name__ == "__main__":
    main()
