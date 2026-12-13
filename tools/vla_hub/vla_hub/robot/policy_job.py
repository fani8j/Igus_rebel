"""Model-run job (phase 5, stage 2; MOCK ONLY).  The manager starts it like ``replay_job`` (JSON lines on stdout, the same
``await`` / ``confirm`` / ``abort`` / ``result`` protocol) with the client venv python (zmq + msgpack + rclpy).

    python -m vla_hub.robot.policy_job --target mock --arm arm_right --mode observe|execute --rollout-config PATH
        --server-host H --server-port P --model-id ID ... --dataset PATH --episode N --out RUN_DIR

What it does: one loop of query -> gates (the rollout client's own, from the rollout config, never loosened) -> segment (live pose at
t = 0, then the gated points; the SAME arrays are path-checked and sent) -> checks -> ``Runner.run_goal`` of the replay engine (one call per
segment; execute) or the record of what would have been sent (observe: NO action client exists, see ``ObserveRunner``).

Refused for every target that is not a mock target (here and in the manager).  Nothing here talks to a real robot, a guard or a lease.
The cameras are a PLAYED-BACK dataset episode (``dataset_camera_player.py``, started by the manager); the job only subscribes to them.

Run record: ``vla_hub.run/v1``, ``kind: "policy"`` (see the README): mode, stub, model, source_episode, outcome {end_code, end_reason, counts,
first_refusal_gate}, inference, tracking (execute), envelope, holds, path_check_segments, plus the replay record's checks / standstill fields.
Files: run.json, log.txt, joints.csv (measured and commanded), queries.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import policy_core as PCORE
from .policy_core import MOCK_ONLY_TEXT, PathCheckRefused, PathCheckTimeout, PolicyError
from . import replay_job as J
from . import hwcheck as H
from . import pathcheck as PC
from . import targets as T
from .linewriter import AsyncFile

R = J.R
LE = J.LE
clean, deg, iso_now = J.clean, J.deg, J.iso_now

CAMERA_WAIT_CAP_S = 15.0
SETTLE_S = 0.6


class ObserveRunner(R.Runner):
    """The engine's Runner WITHOUT the action client: the same node / executor / joint-state subscription / hardware queries, but
    nothing that can send a goal exists in this object.  ``run_goal`` refuses."""

    def __init__(self, args, joint_names: list, action: str):
        import collections
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import JointState
        import signal as _signal
        self.rclpy, self.FJT = rclpy, None
        self.args, self.names, self.action = args, joint_names, action
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("replay_episode")
        self.exec = SingleThreadedExecutor()
        self.exec.add_node(self.node)
        self.pos, self.rx = {}, {}
        self.hist = collections.deque(maxlen=2000)
        self.sample_hist = collections.deque(maxlen=R.SAMPLE_HIST_LEN)
        self.hw_msgs = collections.deque(maxlen=200)
        self._hw_probe, self._hw_subs = {}, {}
        self.node.create_subscription(JointState, args.state_topic, self._on_state, qos_profile_sensor_data)
        self.client = None                                   # observe mode: no action client, by construction
        self.handle = None
        self.result_future = None
        self.done = False
        self.sigint = 0
        self.goal_pending = False
        self.accept_timeout_s, self.unknown_cancel_s = R.ACCEPT_TIMEOUT_S, R.UNKNOWN_CANCEL_S
        self.fb = None
        self._old_handlers = {}
        for s in (_signal.SIGINT, _signal.SIGTERM, _signal.SIGHUP):
            self._old_handlers[s] = _signal.signal(s, self._on_signal)

    def run_goal(self, *a, **k):
        raise RuntimeError("observe mode never sends a goal")


class PolicyProto(J.Proto):
    """replay_job.Proto whose loop progress lines may be dropped like ``progress`` (the result is never dropped)."""
    DROPPABLE = ("progress", "path_check_progress", "policy_progress")


class PolicyHooks(J.PathHooks):
    """Engine hooks of a model run on a mock target: the path check of a SEGMENT was done by the loop on exactly the arrays that are sent
    (with its own 1 s budget); here the engine proves it: what reaches ``check_path`` must be identical to what was checked."""

    def __init__(self, job):
        super().__init__(job)
        self.checked = None

    def check_path(self, run, label, uuid_text, tt, pos, vel):
        if label == "approach":
            return super().check_path(run, label, uuid_text, tt, pos, vel)
        if self.checked is None or not PCORE.segments_identical(self.checked, (tt, pos, vel)):
            raise R.Abort(f"{label}: the segment that is about to be sent is not the one that was checked: nothing sent", R.EXIT_REFUSED)


class RosPlatform:
    """policy_core.Platform on the replay engine's Runner (execute) / ObserveRunner (observe)."""

    def __init__(self, job: "PolicyJob", run, cfg: dict, execute: bool, hooks: PolicyHooks):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage
        self.job, self.run, self.cfg, self.execute, self.hooks = job, run, cfg, execute, hooks
        self.lock = threading.Lock()
        self.imgs: dict = {}
        for slot, c in cfg["cameras"].items():
            run.node.create_subscription(CompressedImage, c["topic"], lambda m, s=slot: self._on_img(s, m), qos_profile_sensor_data)

    def _on_img(self, slot, msg):
        try:
            buf = np.frombuffer(msg.data, dtype=np.uint8)
        except (TypeError, ValueError):
            buf = np.asarray(msg.data, dtype=np.uint8)
        t = time.monotonic()
        hb = (int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)) if hasattr(msg, "header") else None
        fid = str(getattr(getattr(msg, "header", None), "frame_id", "") or "")
        fidx = None
        if "#" in fid:                                     # the mock player's heartbeat: "<slot>#<frame index>"
            try:
                fidx = int(fid.rsplit("#", 1)[1])
            except ValueError:
                fidx = None
        with self.lock:
            prev = self.imgs.get(slot)
            self.imgs[slot] = {"data": buf, "t": t, "n": (prev["n"] + 1) if prev else 1, "hb": hb if fidx is not None else None, "frame": fidx}

    # ---- Platform
    def now(self) -> float:
        return time.monotonic()

    def spin(self, dt: float = 0.02):
        self.run.spin(dt)

    def check_stop(self):
        self.run.check_stop()

    def q(self):
        age = self.run.state_age()
        if not math.isfinite(age):
            return None, None
        q = self.run.q()
        return q.copy(), float(age)

    def cameras(self) -> dict:
        now = time.monotonic()
        with self.lock:
            return {slot: (None if slot not in self.imgs else {"data": self.imgs[slot]["data"], "age": now - self.imgs[slot]["t"],
                                                                "n": self.imgs[slot]["n"], "hb": self.imgs[slot].get("hb"),
                                                                "frame": self.imgs[slot].get("frame")})
                    for slot in self.cfg["cameras"]}

    def emit(self, event: str, **kw):
        self.job.proto.emit(event, **kw)

    def path_check(self, tt, pos, vel, deadline_s):
        self.hooks.checked = (np.array(tt, float), np.array(pos, float), np.array(vel, float))     # copies: what was checked
        job = self.job
        if job.path_check is None:
            return None
        tg, cfg = job.target, job.target.collision_check or T.DEFAULT_COLLISION
        spec = tg.arms[job.a.arm]
        try:
            return PC.run_path_check("segment", tt, pos, vel, step_deg=float(cfg["step_deg"]), group=spec.planning_group or job.a.arm,
                                     arm_names=list(spec.joint_names), source=job.pc_source, client=job.pc_client, spin=self.run.spin,
                                     deadline_s=deadline_s, needed=[j for sp in tg.arms.values() for j in sp.joint_names],
                                     canary=(cfg.get("canary") or {}).get(job.a.arm))
        except PC.PathCheckError as e:
            msg = str(e)
            if "did not finish within" in msg or "did not answer" in msg:
                raise PathCheckTimeout(msg) from None
            if not cfg.get("required", True) and "not available" in msg:
                return None
            raise PathCheckRefused(msg) from None

    def send_segment(self, label, tt, pos, vel, pre_send_check) -> dict:
        if not self.execute:
            raise RuntimeError("observe mode never sends a segment")
        run, job = self.run, self.job
        if self.hooks.checked is None or not PCORE.segments_identical(self.hooks.checked, (tt, pos, vel)):
            raise R.Abort(f"{label}: the segment was not path-checked as given: nothing sent", R.EXIT_REFUSED)
        job.seg_samples = []

        def pre():
            R.confirm_pose(run, label, np.asarray(pos)[0], math.radians(1.0), "the arm moved since the last reading (> 1 deg)")
            pre_send_check()                                  # the observation age at the send (raises SegmentDropped: nothing sent)
        res = run.run_goal(label, tt, pos, vel, pre_send=pre, hooks=self.hooks)
        code = R.finish_goal(run, res, label)
        out = {"code": code, "reason": res.get("reason"), "status": res.get("status"), "worst_err_deg": res.get("worst_err_deg"),
               "executed_s": job.executed.get(label)}
        # settle on the last point, then the tracking numbers of this segment
        t0, resid = time.monotonic(), None
        while time.monotonic() - t0 < SETTLE_S:
            run.spin()
            if run.state_age() < 0.5:
                resid = float(np.degrees(np.abs(run.q() - np.asarray(pos)[-1]).max()))
                if resid <= 0.5:
                    break
        samples = list(job.seg_samples)
        errs = [e for (_, _, _, e) in samples if e is not None]
        pv = 0.0
        if len(samples) > 2:
            ts = np.array([s[0] for s in samples])
            qs = np.array([s[2] for s in samples])
            j = np.searchsorted(ts, ts + 0.2)
            ok = j < len(ts)
            if ok.any():
                i = np.flatnonzero(ok)
                pv = float((np.abs(qs[j[i]] - qs[i]) / (ts[j[i]] - ts[i])[:, None]).max())
        out["tracking"] = {"max_err_deg": res.get("worst_err_deg"), "rms_n": len(errs), "rms_sum": float(sum(e * e for e in errs)),
                           "residual_deg": resid, "peak_vel": pv}
        return out


class PolicyJob(J.Job):
    def __init__(self, a, target, proto):
        super().__init__(a, target, proto)
        self.stop_event = threading.Event()
        self.seg_samples: list = []
        self.qfh = None
        self.policy_state = {}
        self.cfg = None
        self.loop = None
        self.platform = None

    def describe(self) -> dict:
        a = self.a
        return {"type": "policy", "label": f"model {a.model_id} on {a.arm} ({a.mode}, mock)", "signal": "model", "arm": a.arm,
                "start_s": None, "end_s": None, "speed": 1.0, "mode": a.mode, "cameras": "played-back dataset episode"}

    def request_abort(self, why: str):
        self.stop_event.set()                                # an in-flight server call returns at once (nothing is sent after)
        super().request_abort(why)

    def qlog(self, d: dict):
        if self.qfh is not None:
            self.qfh.write(json.dumps(clean(d), separators=(",", ":")) + "\n")

    # the sample handler of replay_job.Job plus the per-segment sample list and the page's progress (with the loop's numbers)
    def _sample(self, d: dict):
        now = time.monotonic()
        label, el, q = d["label"], d["t"], d["q"]
        if isinstance(el, (int, float)) and math.isfinite(el):
            self.executed[label] = max(self.executed.get(label, 0.0), float(el))
        err = None if d["track_err_rad"] is None else math.degrees(d["track_err_rad"])
        cmd = None
        if self.ref is not None:
            _, tt, pos, vel = self.ref
            cmd = R.hermite_eval(tt, pos, vel, np.array([min(max(el, 0.0), float(tt[-1]))]))[0]
        self.seg_samples.append((now, el, np.array(q, float), err))
        if now - self.last_csv >= J.CSV_PERIOD_S and cmd is not None and self.csvw is not None:
            self.csvw.writerow([f"{now - self.t0:.4f}", label, *[f"{x:.6f}" for x in q], *[f"{x:.6f}" for x in cmd],
                                "" if err is None else f"{err:.4f}"])
            self.last_csv = now
        if now - self.last_prog >= J.PROGRESS_PERIOD_S:
            self.proto.emit("progress", phase="approach" if label == "approach" else "replay", segment=label, t=el, total=d["total"],
                            track_err_deg=err, q=q, cmd=cmd, mode=self.a.mode)
            self.last_prog = now

    # ------------------------------------------------------------------------------------------ the run
    def static_checks(self) -> bool:
        a, tg = self.a, self.target
        self.add_check("mock_only", tg.is_mock, MOCK_ONLY_TEXT if not tg.is_mock else f"target {tg.name} is a mock target")
        self.add_check("env_ros_domain_id", os.environ.get("ROS_DOMAIN_ID") == str(tg.ros_domain_id),
                       f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID')!r}, target {tg.name} needs {tg.ros_domain_id}")
        self.add_check("env_ros_localhost_only", os.environ.get("ROS_LOCALHOST_ONLY") == str(tg.ros_localhost_only),
                       f"ROS_LOCALHOST_ONLY={os.environ.get('ROS_LOCALHOST_ONLY')!r}, target {tg.name} needs {tg.ros_localhost_only}")
        self.add_check("target_allows_motion", tg.allow_motion, f"allow_motion={tg.allow_motion}")
        self.add_check("domain_not_real_for_mock", not (tg.is_mock and tg.ros_domain_id == T.REAL_DOMAIN),
                       f"mock target on domain {tg.ros_domain_id} (real robot domain {T.REAL_DOMAIN})")
        os.environ.pop(J.GUARD_SECRET_ENV, None)
        return all(c["ok"] for c in self.rec.d["checks"]) and not T.motion_problems(tg)

    def run_policy(self) -> int:
        a, tg = self.a, self.target
        execute = a.mode == "execute"
        if not self.static_checks():
            probs = [c["detail"] for c in self.rec.d["checks"] if not c["ok"]] or T.motion_problems(tg)
            return self.finish("refused", "; ".join(probs), R.EXIT_REFUSED)
        bad = PCORE.api_problems()
        if bad:
            self.add_check("rollout_api", False, "; ".join(bad))
            return self.finish("refused", "the rollout client changed: " + "; ".join(bad), R.EXIT_REFUSED)
        try:
            cfg = PCORE.load_policy_config(a.rollout_config)
            lim = PCORE.effective_limits(cfg, {k: v for k, v in (("time_limit_s", a.time_limit_s), ("max_dev_deg", a.max_dev_deg),
                                                                  ("max_segments", a.max_segments)) if v is not None}, a.mode)
        except PolicyError as e:
            self.add_check("rollout_config", False, str(e))
            return self.finish("refused", str(e), R.EXIT_REFUSED)
        self.cfg = cfg
        self.add_check("rollout_config", True, f"{Path(a.rollout_config).name}: backend {PCORE.rollout().backend_of(cfg)}"
                       + (f", {PCORE.config_variant(cfg)} model" if PCORE.config_variant(cfg) else ""))
        self.rec.d["model"]["variant"] = PCORE.config_variant(cfg)
        self.rec.d["model"]["step"] = a.model_step
        if PCORE.uses_fit(cfg):
            self.rec.d["model"]["fit"] = cfg["preprocess"].get("fit")
        carm = PCORE.config_arm(cfg)
        if carm is not None and carm != a.arm:
            d = f"the rollout config drives {carm}, the run is for {a.arm}"
            self.add_check("config_arm", False, d)
            return self.finish("refused", d, R.EXIT_REFUSED)
        self.add_check("config_arm", True, f"arm {a.arm}" + ("" if carm else " (the config does not name an arm)"))
        spec = tg.arms[a.arm]
        names = list(spec.joint_names)
        # the start pose (first pose of the chosen dataset episode): execute brings the arm there with the replay engine's approach
        q0 = None
        try:
            ep = LE.load_episode(a.dataset, a.episode)
            if a.arm not in ep.arms:
                raise ValueError(f"the dataset has no complete {a.arm}_joint1..6")
            q0 = ep.arm(a.arm, "state")[0]
            if not np.isfinite(q0).all() or not np.any(np.abs(q0) > 1e-6):
                raise ValueError("the first pose of the episode is not usable (non-finite or all zeros)")
        except Exception as e:                                   # noqa: BLE001
            d = f"source episode: {e}"
            self.add_check("source_episode", False, d)
            return self.finish("refused", d, R.EXIT_REFUSED)
        self.add_check("source_episode", True, f"{Path(a.dataset).name} episode {a.episode}: start pose {deg(q0)} deg")
        from . import policy_source as PS
        chk = PS.source_check(a.dataset, a.arm, {k: {} for k in cfg["cameras"]})
        self.add_check("source_cameras", not chk["problems"], "; ".join(chk["problems"]) if chk["problems"] else
                       f"the dataset has the camera keys the config needs: {chk['video_keys']}")
        if chk["problems"]:
            return self.finish("refused", "; ".join(chk["problems"]), R.EXIT_REFUSED)
        if PCORE.uses_fit(cfg):
            # the mock cameras publish the dataset's OWN frame size; the config's expected_size is the real cell camera's. The size check of the
            # loop compares what arrives with what the player publishes, and the configured fit judges the real aspect.
            for slot, size in chk["sizes"].items():
                cfg["cameras"][slot]["expected_size"] = list(size)
            self.rec.d["cameras"]["frame_sizes"] = {k: list(v) for k, v in chk["sizes"].items()}
            self.rec.d["cameras"]["fit"] = cfg["preprocess"].get("fit")
            vs = cfg["model"]["video_size"]
            R_ = PCORE.rollout()
            try:                          # the same startup check as the terminal tool (before anything can move): fit refuse + a different aspect = refused
                for slot, (w_, h_) in chk["sizes"].items():
                    R_.fit_image(np.zeros((h_, w_, 3), np.uint8), (int(vs[0]), int(vs[1])), cfg["preprocess"].get("fit", "refuse"), slot)
            except ValueError as e:
                self.add_check("camera_fit", False, str(e))
                return self.finish("refused", str(e), R.EXIT_REFUSED)
            self.add_check("camera_fit", True, f"preprocess.fit {cfg['preprocess'].get('fit')}: mock cameras {chk['sizes']} -> model input {vs[0]}x{vs[1]}")
        argv = ["-", "--arm", a.arm, "--action", spec.action, "--state-topic", spec.state_topic, "--mock-hardware"]
        ra = R.build_parser().parse_args(argv)
        limits = R.urdf_limits(Path(ra.urdf_limits))
        ra._limits, ra._margin = limits, math.radians(ra.limit_margin_deg)
        if np.any(q0 < limits[:, 0] + ra._margin) or np.any(q0 > limits[:, 1] - ra._margin):
            d = "the start pose of the episode is outside the URDF limits"
            self.add_check("start_pose_limits", False, d)
            return self.finish("refused", d, R.EXIT_REFUSED)
        policy = PCORE.ChunkPolicy(cfg, limits)
        self.rec.d["params"] = {k: lim[k] for k in lim if k != "rows"}
        self.rec.d["limits_rows"] = lim["rows"]
        self.rec.write()
        threading.Thread(target=self.stdin_loop, name="stdin", daemon=True).start()
        hooks = PolicyHooks(self)
        run = None
        code = R.EXIT_FAILED
        try:
            run = (R.Runner if execute else ObserveRunner)(ra, names, spec.action)
            run.on_event = self.on_event
            self.runner = run
            return self._run_with(run, ra, cfg, lim, policy, q0, hooks, execute, spec, names)
        except R.Abort as e:
            code, msg = e.code, str(e)
        except KeyboardInterrupt:
            code, msg = R.EXIT_INTERRUPTED, "interrupted"
        except PolicyError as e:
            code, msg = R.EXIT_REFUSED, str(e)
        finally:
            if run is not None:
                run.shutdown()
        self.fill_record_fields("aborted" if code != R.EXIT_INTERRUPTED else "stopped", msg)
        return self.map_result(code, msg)

    def fill_record_fields(self, end_code: str, reason: str):
        d = self.rec.d
        if self.loop is not None:
            d.update(self.loop.record_fields())
            counts = dict(self.loop.counts)
            first = self.loop.first_refusal_gate
        else:
            counts, first = {"queries": 0, "segments_sent": 0, "segments_dropped": 0, "holds": 0}, None
        d["outcome"] = {"end_code": end_code, "end_reason": reason, "counts": counts, "first_refusal_gate": first}
        if self.loop is not None and self.loop.frame_seen is not None and isinstance(d.get("source_episode"), dict):
            d["source_episode"]["last_frame"] = self.loop.frame_seen

    def _pre_checks(self, run, ra, cfg, execute, spec, names):
        """Everything that must hold before the first question (replay's pre_goal): hardware, action server, joint states, path check."""
        a, tg = self.a, self.target
        cm = tg.controller_manager
        fails = []
        comps, err = H.query_hardware(run.node, run.spin, a.hw_timeout, f"{cm}/list_hardware_components")
        if err:
            self.add_check("hardware_components", False, err)
            fails.append(err)
        else:
            ev = H.evaluate_hardware(comps, names, tg.expected_hardware)
            self.rec.d["hardware"] = {"expected": tg.expected_hardware, "service": f"{cm}/list_hardware_components", "components": comps,
                                      "owners": ev["owners"], "scope": ev["scope"]}
            self.add_check("hardware_components", ev["ok"], ev["detail"])
            if not ev["ok"]:
                fails.append(ev["detail"])
        if execute:
            ok = run.client.wait_for_server(timeout_sec=5.0)
            self.add_check("action_server", ok, f"{spec.action} " + ("available" if ok else "NOT available"))
            if not ok:
                fails.append("action server not available")
        else:
            n_ac = sum(1 for w in run.node.waitables if type(w).__name__ == "ActionClient")       # rclpy registers every action client on its node
            ok_ac = run.client is None and n_ac == 0
            self.add_check("action_client", ok_ac, f"observe mode: no action client exists in this process (the node has {n_ac})")
            if not ok_ac:
                fails.append("an action client exists in observe mode")
        live = None
        try:
            live = run.wait_state(a.hw_timeout)
            self.add_check("joint_states_fresh", True, f"{spec.state_topic}: all {a.arm} joints fresh ({run.state_age() * 1000:.0f} ms old)")
        except R.Abort as e:
            first = str(e).splitlines()[0]
            self.add_check("joint_states_fresh", False, first)
            fails.append(first)
        if self.path_check is not None and not fails:
            ccfg = tg.collision_check or T.DEFAULT_COLLISION
            self.pc_source = PC.StateSource(run.node, spec.state_topic, run.spin)
            self.pc_client = PC.MoveItClient(run.node, ccfg["service"], run.spin)
        self.rec.write()
        if fails:
            raise R.Abort("pre-run check failed: " + "; ".join(fails), R.EXIT_REFUSED)
        return live

    def _connect_server(self, platform, run, cfg, execute):
        """ping, modality cross-check (execute refuses a mismatch, observe records it), reset."""
        a = self.a
        Rm = PCORE.rollout()
        srv = cfg["server"]
        client = Rm.Gr00tClient(a.server_host, a.server_port, srv["timeout_s"], srv.get("api_token"),
                                label="TurboVLA" if Rm.backend_of(cfg) == "turbovla" else "GR00T")
        self.client = client
        try:
            pong = None
            for attempt in range(1, int(srv.get("ping_attempts", 3)) + 1):
                try:
                    pong = client.call("ping", timeout_s=float(srv.get("ping_timeout_s", 3.0)), stop_event=self.stop_event)
                    break
                except Rm.Interrupted:
                    raise KeyboardInterrupt from None
                except Rm.ServerError as e:
                    self.log(f"[job] ping attempt {attempt} failed: {e}")
                    if attempt == int(srv.get("ping_attempts", 3)):
                        raise R.Abort(f"policy server {a.server_host}:{a.server_port} does not answer: {e}", R.EXIT_REFUSED) from None
            self.add_check("server_ping", True, f"{a.server_host}:{a.server_port} answers ping: {str(pong)[:60]}")
            try:
                reply = client.call("get_modality_config", timeout_s=float(srv.get("ping_timeout_s", 3.0)), stop_event=self.stop_event)
            except Rm.Interrupted:
                raise KeyboardInterrupt from None
            except Rm.ServerError as e:
                reply = None
                self.add_check("server_modality", not execute, f"get_modality_config failed: {e}")
                if execute:
                    raise R.Abort(f"get_modality_config failed: {e}: refusing", R.EXIT_REFUSED) from None
            if reply is not None:
                if Rm.backend_of(cfg) == "turbovla":
                    probs, info = Rm.compare_modality_turbovla(reply, cfg)
                    ident = info if isinstance(info, dict) else {}
                else:
                    info = Rm.parse_modality_reply(reply)
                    probs = Rm.compare_modality(info, cfg) if info else []
                    if isinstance(reply, dict) and reply.get("backend") not in (None, "groot"):
                        probs = probs + [f"backend: server announces {reply.get('backend')!r}, this config needs the GR00T server"]
                    ident = reply if isinstance(reply, dict) else {}
                self.rec.d["model"]["server_identity"] = {k: ident.get(k) for k in ("backend", "checkpoint_sha256", "arm_channels", "language") if k in ident}
                if ident.get("checkpoint_sha256") and not self.rec.d["model"].get("sha256"):
                    self.rec.d["model"]["sha256"] = ident["checkpoint_sha256"]
                self.add_check("server_modality", not probs, "; ".join(probs) if probs else "the server's model matches the rollout config")
                if probs and execute:
                    raise R.Abort("server modality mismatch: " + " | ".join(probs), R.EXIT_REFUSED)
            try:
                client.call("reset", None if Rm.backend_of(cfg) == "turbovla" else {"options": None},
                            timeout_s=float(srv.get("ping_timeout_s", 3.0)), stop_event=self.stop_event)
            except Rm.Interrupted:
                raise KeyboardInterrupt from None
            except Rm.ServerError as e:
                self.log(f"[job] reset endpoint failed ({e}); continuing")
        except BaseException:
            client.close()
            self.client = None
            raise
        return client

    def _wait_cameras(self, platform, run, cfg):
        a = self.a
        wait = min(float((cfg.get("ros") or {}).get("wait_for_inputs_s", 10.0)), CAMERA_WAIT_CAP_S)
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:
            cams = platform.cameras()
            if all(c is not None and c["age"] < 0.5 for c in cams.values()):
                break
            run.check_stop()
            run.spin()
        cams = platform.cameras()
        miss = [k for k, c in cams.items() if c is None or c["age"] >= 0.5]
        topics = {k: cfg["cameras"][k]["topic"] for k in cfg["cameras"]}
        self.add_check("cameras_present", not miss, ("every camera topic delivers frames (a played-back dataset episode): " + str(topics)) if not miss else
                       f"no fresh frames on {[topics[k] for k in miss]} within {wait:g} s (is the camera player running?)")
        if miss:
            raise R.Abort(f"no fresh camera frames on {[topics[k] for k in miss]}", R.EXIT_REFUSED)

    def _run_with(self, run, ra, cfg, lim, policy, q0, hooks, execute, spec, names) -> int:
        a, tg = self.a, self.target
        self.approach_vel = ra.approach_vel
        self.speed = 1.0
        live = self._pre_checks(run, ra, cfg, execute, spec, names)
        platform = RosPlatform(self, run, cfg, execute, hooks)
        self.platform = platform
        self._wait_cameras(platform, run, cfg)
        client = self._connect_server(platform, run, cfg, execute)
        try:
            run.refresh_hardware(None, "pre-run")
            live = run.wait_state(ra.state_wait)
            lo, hi = ra._limits[:, 0], ra._limits[:, 1]
            if np.any(live < lo) or np.any(live > hi):
                raise R.Abort(f"live pose {deg(live)} deg is outside the URDF limits: not moving")
            start = q0 if execute else live
            dq = np.abs(live - start)
            topic = spec.trajectory_topic
            pubs = [p for p in run.node.get_publishers_info_by_topic(topic)] if execute else []
            run.check_stop()
            self.log(f"[job] live {deg(live)} start {deg(start)} diff max {math.degrees(float(dq.max())):.2f} deg; time limit {lim['time_limit_s']:g} s")
            conf = Confirmer(self)
            conf.confirm_start({"live": live, "start": start, "diff": dq, "max_diff_rad": float(dq.max()), "pubs": [p.node_name for p in pubs],
                                "duration_s": lim["time_limit_s"]})
            if PCORE.needs_approach(execute, float(dq.max()), math.radians(R.APPROACH_TOL_DEG)):
                atime, apos, avel, aacc = R.approach_points(live, start, ra.approach_vel)
                if aacc > ra.max_acc:
                    raise R.Abort(f"approach peak acceleration {aacc:.3f} rad/s^2 > {ra.max_acc:g}: lower the approach velocity; nothing sent")
                run.check_stop()
                conf.confirm_approach({"live": live, "start": start, "max_diff_rad": float(dq.max()), "duration_s": float(atime[-1]),
                                       "peak_vel": ra.approach_vel, "peak_acc": aacc})

                def pre_approach():
                    try:
                        R.confirm_pose(run, "approach", apos[0], math.radians(1.0), "the arm moved since the last reading (> 1 deg)")
                    except R.Abort as e:
                        raise R.Abort(f"{e}  [aborted before the approach]", e.code) from None
                res = run.run_goal("approach", atime, apos, avel, pre_send=pre_approach, hooks=hooks if self.path_check is not None else None)
                code = R.finish_goal(run, res, "approach")
                if code:
                    return self._end_goal(code, "approach")
                t0, err = time.monotonic(), float("inf")
                while time.monotonic() - t0 < ra.arrival_wait_s:
                    run.spin()
                    if run.state_age() < 0.5:
                        err = float(np.abs(run.q() - start).max())
                        if err <= math.radians(R.ARRIVAL_TOL_DEG):
                            break
                run._emit("approach_done", {"arrival_err_rad": err, "duration_s": float(atime[-1])})
                if not err <= math.radians(R.ARRIVAL_TOL_DEG):
                    raise R.Abort("approach did not reach the start pose: the model run was NOT started", R.EXIT_FAILED)
            live = run.wait_state(2.0)
            e0 = float(np.abs(live - start).max()) if execute else 0.0
            if execute and e0 > math.radians(R.ARRIVAL_TOL_DEG):
                raise R.Abort(f"the arm is {math.degrees(e0):.2f} deg from the start pose: the model run was NOT started", R.EXIT_FAILED)
            run.check_stop()
            conf.confirm_replay({"live": live, "start": start, "max_diff_rad": e0, "duration_s": lim["time_limit_s"]})
            run.check_stop()
            self.release_cameras()                           # the played-back episode starts at ITS first frame now (it was held until here)
            loop = PCORE.PolicyLoop(platform, client, policy, cfg, lim, a.mode, cfg.get("instruction", ""), live, self.stop_event, self.qlog)
            self.loop = loop
            self.qlog({"type": "meta", "t_iso": iso_now(), "mode": a.mode, "model": self.rec.d["model"], "limits": {k: v for k, v in lim.items() if k != "rows"},
                       "instruction": cfg.get("instruction"), "start_pose_deg": deg(live)})
            try:
                code, end_code, reason = loop.run()
            except KeyboardInterrupt:
                self.fill_record_fields("stopped", "stopped by the operator")
                self.qlog({"type": "end", "code": R.EXIT_INTERRUPTED, "reason": "stopped"})
                raise
            self.qlog({"type": "end", "code": code, "end_code": end_code, "reason": reason, "counts": loop.counts})
            self.fill_record_fields(end_code, reason)
            if code == 0:
                status = PCORE.status_for_end(end_code)
                return self.finish(status, reason, {"completed": 0, "refused": R.EXIT_REFUSED}.get(status, R.EXIT_FAILED),
                                   {"outcome": self.rec.d["outcome"]})
            return self._end_goal(code, "segment", reason)
        finally:
            client.close()

    def release_cameras(self):
        """Tell the camera player (by a file: no PID, no signal) to start the episode from its first frame; the loop's first query then sees
        the frame that belongs to the arm's start pose.  No file configured = the player already plays (tests, old callers)."""
        f = getattr(self.a, "camera_go_file", None)
        if not f:
            return
        try:
            with open(f, "w") as fh:
                fh.write("go\n")
        except OSError as e:
            self.log(f"[job] could not release the mock cameras ({f}): {e}")
        else:
            self.log("[job] mock cameras: the played-back episode starts from its first frame now")

    def _end_goal(self, code: int, what: str, reason: str | None = None) -> int:
        self.fill_record_fields("goal_ended" if code not in (R.EXIT_INTERRUPTED, R.EXIT_ABORTED) else "stopped",
                                reason or f"the {what} goal ended with exit code {code}")
        return self.map_result(code, reason)


class Confirmer(J.Confirmer):
    pass


# ------------------------------------------------------------------------------------------------------------------ main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--targets-config", default=str(T.DEFAULT_CONFIG))
    ap.add_argument("--arm", required=True, choices=list(T.ARMS))
    ap.add_argument("--mode", required=True, choices=["observe", "execute"])
    ap.add_argument("--rollout-config", required=True)
    ap.add_argument("--server-host", default="127.0.0.1")
    ap.add_argument("--server-port", type=int, required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-backend", default=None)
    ap.add_argument("--model-profile", default=None)
    ap.add_argument("--model-checkpoint", default=None)
    ap.add_argument("--model-sha", default=None)
    ap.add_argument("--model-step", type=int, default=None, help="the checkpoint step the server really runs (identity of a GR00T server)")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dataset-id", default=None)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--camera-pid", type=int, default=None)
    ap.add_argument("--camera-pgid", type=int, default=None)
    ap.add_argument("--camera-end", default="loop", choices=["loop", "hold"])
    ap.add_argument("--camera-hz", type=float, default=None)
    ap.add_argument("--camera-mode", default=None)
    ap.add_argument("--camera-playback", default=None, choices=["state_synced", "wall_clock"],
                    help="how the player picks the frame: state_synced = it follows the arm's joint state (recorded as source_episode.playback)")
    ap.add_argument("--camera-frames", type=int, default=0, help="number of frames of the played-back episode (state-synced playback)")
    ap.add_argument("--camera-go-file", default=None, help="created right before the first query: the camera player then plays the episode from its first frame")
    ap.add_argument("--time-limit-s", type=float, default=None)
    ap.add_argument("--max-dev-deg", type=float, default=None)
    ap.add_argument("--max-segments", type=int, default=None)
    ap.add_argument("--hw-timeout", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    return ap


def main(argv=None) -> int:
    proto = PolicyProto(os.fdopen(os.dup(1), "w", buffering=1))
    sys.stdout = J.Tee(sys.stderr)
    try:
        return _main(argv, proto)
    finally:
        proto.flush(3.0)


def _main(argv, proto) -> int:
    import signal
    a = build_parser().parse_args(argv)
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, J._raise_interrupt)
    try:
        targets = T.load_targets(a.targets_config)
        tg = T.get_target(targets, a.target)
        if a.arm not in tg.arms:
            raise T.TargetError(f"target {tg.name} has no arm {a.arm}")
    except (T.TargetError, OSError) as e:
        proto.emit("result", status="refused", reason=str(e), exit_code=R.EXIT_REFUSED)
        return R.EXIT_REFUSED
    out = Path(a.out)
    if not tg.is_mock:
        # refused before ANY ROS import, node, subscription or file other than the record
        reason = f"{MOCK_ONLY_TEXT} (target {tg.name} is not a mock target)"
        try:
            out.mkdir(parents=True, exist_ok=True)
            (out / "run.json").write_text(json.dumps({"schema": J.SCHEMA, "id": out.name, "kind": "policy", "target": tg.name, "status": "refused",
                                                       "reason": reason, "exit_code": R.EXIT_REFUSED, "mode": a.mode, "started_iso": iso_now(),
                                                       "ended_iso": iso_now(), "checks": [{"name": "mock_only", "ok": False, "detail": reason}]}))
        except OSError:
            pass
        proto.emit("result", status="refused", reason=reason, exit_code=R.EXIT_REFUSED)
        return R.EXIT_REFUSED
    job = PolicyJob(a, tg, proto)
    try:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f"{out} exists and is not empty")
        out.mkdir(parents=True, exist_ok=True)
        job.logfh = AsyncFile(out / "log.txt", "a", droppable=False)
        job.qfh = AsyncFile(out / "queries.jsonl", "a", droppable=False)
    except OSError as e:
        proto.emit("result", status="refused", reason=f"run directory: {e}", exit_code=R.EXIT_REFUSED)
        return R.EXIT_REFUSED
    sys.stdout = J.Tee(job.logfh)
    cam = {"source": "dataset playback (the mock stack has no cameras)", "dataset": Path(a.dataset).name, "episode": a.episode,
           "end": "hold" if a.camera_playback == "state_synced" else a.camera_end, "hz": a.camera_hz, "mode": a.camera_mode,
           "playback": a.camera_playback or "wall_clock", "player_pid": a.camera_pid, "player_pgid": a.camera_pgid}
    job.rec = J.Record(out, {"schema": J.SCHEMA, "id": out.name, "kind": "policy", "target": tg.name, "hardware": {}, "arm": a.arm,
                             "mode": a.mode, "stub": bool(a.stub),
                             "model": {"id": a.model_id, "backend": a.model_backend, "profile": a.model_profile,
                                       "rollout_config": Path(a.rollout_config).name, "checkpoint": a.model_checkpoint, "sha256": a.model_sha,
                                       "instruction": None},
                             "source_episode": {"dataset": a.dataset_id or Path(a.dataset).name, "dataset_path": str(Path(a.dataset).expanduser()),
                                                "episode": a.episode, "playback": a.camera_playback or "wall_clock",
                                                "frames": (a.camera_frames or None), "last_frame": None},
                             "cameras": cam, "checks": [], "started_iso": iso_now(), "ended_iso": None, "status": "running", "reason": None,
                             "exit_code": None, "approach": {}, "replay": {}, "pid": os.getpid(),
                             "files": {"joint_log": "joints.csv", "log": "log.txt", "queries": "queries.jsonl", "videos": {}}})
    job.rec.write()
    job.csvfh = AsyncFile(out / "joints.csv", "w", maxsize=3000, droppable=True)
    job.csvw = csv.writer(job.csvfh)
    job.csvw.writerow(["t_s", "phase", *[f"q{i}" for i in range(1, 7)], *[f"c{i}" for i in range(1, 7)], "track_err_deg"])
    job.log(f"[job] {iso_now()} model run ({a.mode}) target {tg.name} arm {a.arm} model {a.model_id} stub={a.stub} ROS_DOMAIN_ID="
            f"{os.environ.get('ROS_DOMAIN_ID')!r} ROS_LOCALHOST_ONLY={os.environ.get('ROS_LOCALHOST_ONLY')!r}")
    try:
        try:
            cfg0 = PCORE.load_policy_config(a.rollout_config)
            job.rec.d["model"]["instruction"] = cfg0.get("instruction")
            job.rec.d["model"]["backend"] = job.rec.d["model"]["backend"] or PCORE.rollout().backend_of(cfg0)
        except PolicyError:
            pass                                              # reported by run_policy
        return job.run_policy()
    except KeyboardInterrupt:
        job.fill_record_fields("stopped", "interrupted")
        return job.finish("stopped", "interrupted", R.EXIT_INTERRUPTED)
    except Exception as e:                                     # noqa: BLE001
        import traceback
        job.log(traceback.format_exc())
        job.fill_record_fields("error", f"{type(e).__name__}: {e}")
        return job.finish("failed", f"{type(e).__name__}: {e}", R.EXIT_FAILED)
    finally:
        try:
            if job.qfh is not None:
                job.qfh.close(2.0)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
