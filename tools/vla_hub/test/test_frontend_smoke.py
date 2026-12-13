"""Loads static/*.js under node with a stub DOM and fixture API responses built from the real catalog code (skipped without
node): every route renders without exceptions, the interactions work, and text from disk never becomes an element."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import pytest

from fixtures import build_world, make_groot_checkpoint, make_v3_dataset, write_replay_record
from vla_hub.actions import quality_dir
from vla_hub.auth import Auth
from vla_hub.catalog import Catalog
from vla_hub.server import Context

NODE = shutil.which("node")
HERE = Path(__file__).resolve().parent
STATIC = HERE.parent / "vla_hub" / "static"
SMOKE = HERE / "frontend_smoke.js"
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")

EVIL_NAME = "<img src=x onerror=alert(1)> set"
EVIL_TASK = "<script>window.__pwned=1</script>"
EVIL_NOTE = "<script>alert('notes')</script><img src=x onerror=alert(2)>"


def canon(path, params=None):
    q = sorted((params or {}).items())
    return path + ("?" + "&".join(f"{k}={v}" for k, v in q) if q else "")


# ------------------------------------------------------------------------------------------------ robot page fixtures
def robot_fixture():
    q = [0.1, -0.2, 0.3, 0.0, 0.5, -0.1]
    hw = [{"name": "arm_left_hw", "class_type": "mock_components/GenericSystem", "state": "active"},
          {"name": "arm_right_hw", "class_type": "mock_components/GenericSystem", "state": "active"}]
    arms = {a: {"action_available": True, "joints": q, "joint_age_s": 0.04, "trajectory_topic": f"/{a}_trajectory_controller/joint_trajectory",
                "trajectory_publishers": []} for a in ("arm_left", "arm_right")}

    def doc(job=None, control=True, ros=True, hardware=hw, stack="running", pubs=None, record=None, other_active=False, hw_ok=True, rc=None, age=0.04, real_t=None):
        a = json.loads(json.dumps(arms))
        for v in a.values():
            v["joint_age_s"] = age
        if pubs:
            a["arm_right"]["trajectory_publishers"] = pubs
        mock = {"name": "mock", "ros_domain_id": 143, "ros_localhost_only": 1, "allow_motion": True, "expected_hardware": "mock_components/GenericSystem",
                "arms": ["arm_left", "arm_right"], "can_start_stack": True, "has_recorder": False, "motion_text": None,
                "status": {"target": "mock", "available": ros, "reason": None if ros else "ROS is not available in the server's environment: x",
                           "agent_running": True, "agent": {"hardware": hardware, "hardware_ok": hw_ok, "arms": a} if ros else None,
                           "stack": {"state": stack, "returncode": rc}}}
        real = {"name": "real", "ros_domain_id": 11, "ros_localhost_only": 1, "allow_motion": False, "expected_hardware": "Igus/Rebel", "arms": ["arm_left", "arm_right"],
                "can_start_stack": False, "has_recorder": False, "motion_text": "real motion is not enabled in this version",
                "status": {"target": "real", "available": False, "reason": "target real does not allow motion (real motion is not enabled in this version)", "stack": {"state": "none"}}}
        return {"ros": {"available": ros, "reason": None if ros else "ROS is not available in the server's environment: the `ros2` command is not on PATH."},
                "control": {"is_controller": control, "other_active": other_active, "holder_idle_s": 0.5, "grace_s": 10.0},
                "targets": [mock, real_t or real], "job": job or {"state": "idle"}, "record": record, "stack_log": {"mock": ["fake stack up"]}, "warnings": [],
                "limits": {"speed_min": 0.05, "speed_max": 1.0}}

    def aw(step, nonce, **kw):
        base = {"step": step, "nonce": nonce, "arm": "arm_right", "target": "mock", "live_deg": [1, 2, 3, 4, 5, 6], "start_deg": [1, 2, 3, 4, 5, 9],
                "diff_deg": [0, 0, 0, 0, 0, 3], "max_diff_deg": 3.0,
                "source_info": {"type": "dataset", "label": "dataset mocap_x episode 2", "signal": "action", "arm": "arm_right", "start_s": 2.0, "end_s": 20.0, "speed": 0.5}}
        # exactly what replay_job sends per step (names as in Confirmer._wait)
        per = {"confirm": {"replay_duration_s": 49.0, "approach_needed": True, "approach_estimate_s": 16.0},
               "approach": {"approach_duration_s": 15.7, "peak_vel": 0.25, "max_joint_travel_deg": 41.5},
               "replay": {"replay_duration_s": 49.0, "remaining_distance_deg": 0.12}}
        base.update(per[step])
        base.update(kw)
        return base

    def job(state, **kw):
        j = {"state": state, "run_dir": "/store/runs/20261111_101500_replay_mock", "target": "mock", "arm": "arm_right", "awaiting": None, "last_progress": None, "result": None}
        j.update(kw)
        return j

    rec = {"id": "20261111_101500_replay_mock", "approach": {"duration_s": 4.2, "worst_track_err_deg": 0.3, "arrival_err_deg": 0.1},
           "replay": {"duration_s": 40.0, "worst_track_err_deg": 0.9, "final_err_deg": 0.2}, "checks": [{"name": "speed", "ok": True, "detail": "ok"}],
           "hardware": {"expected": "mock_components/GenericSystem", "components": hw}}
    rec_stopped = json.loads(json.dumps(rec))
    rec_stopped["replay"] = {"duration_s": 20.4, "executed_s": 20.4, "planned_duration_s": 49.0, "worst_track_err_deg": 0.21, "status": 5}
    prog = lambda phase: {"phase": phase, "t": 3.0, "total": 10.0, "track_err_deg": 0.25, "q": q}   # noqa: E731
    states = {
        "idle": doc(),
        "readonly": doc(control=False, other_active=True),
        "ros_unavailable": doc(ros=False, stack="none", hardware=[]),
        "no_stack": doc(stack="none", hardware=[]),
        "hardware_mismatch": doc(hardware=[{"name": "arm_left_hw", "class_type": "Igus/Rebel", "state": "active"}]),
        "foreign_publisher": doc(pubs=["/some_other_node"]),
        "planning": doc(job("planning")),
        "awaiting_confirm": doc(job("awaiting_confirm", awaiting=aw("confirm", "n1", other_publishers=["/other"]), await_remaining_s=571.4, await_timeout_s=600.0)),
        "finished_timeout": doc(job("finished", result={"status": "stopped", "reason": "confirmation not answered within 10 min at step 2 (Start approach): nothing was sent", "exit_code": 130,
                                                         "stopped_by": {"kind": "confirm_timeout", "step": 2, "text": "confirmation not answered within 10 min at step 2 (Start approach): nothing was sent"}})),
        "awaiting_stale": doc(job("awaiting_confirm", awaiting=aw("confirm", "stale"))),
        "approach_wait": doc(job("approach_wait", awaiting=aw("approach", "n2"))),
        "approaching": doc(job("approaching", last_progress=prog("approach"))),
        "replay_wait": doc(job("replay_wait", awaiting=aw("replay", "n3"))),
        "replaying": doc(job("replaying", last_progress=prog("replay"))),
        "finished_completed": doc(job("finished", result={"status": "completed", "reason": "replay finished", "exit_code": 0}), record=rec),
        "finished_record_unsaved": doc(job("finished", result={"status": "failed", "reason": "the guard could not verify the standstill", "exit_code": 3},
                                           record={"saved": False, "pending": 0, "error": "OSError: [Errno 28] No space left on device", "fields": ["status", "reason"], "since": 1.0}), record=rec),
        "finished_stopped": doc(job("finished", result={"status": "stopped", "reason": "stopped by Software stop", "exit_code": 130}), record=rec_stopped),
        "finished_refused": doc(job("finished", result={"status": "refused", "reason": "hardware mismatch", "exit_code": 2, "suggested_speed": 0.8})),
        "finished_failed": doc(job("finished", result={"status": "failed", "reason": "the job process ended without a result", "exit_code": 3})),
        "readonly_awaiting": doc(job("awaiting_confirm", awaiting=aw("confirm", "n9")), control=False),
        "nobody": doc(control=False, other_active=False),
        "stack_stopped": doc(stack="exited", hw_ok=False, rc=0, age=3.2),
        "joint_stale": doc(age=7.5),
        "awaiting_noest": doc(job("awaiting_confirm", awaiting={k: v for k, v in aw("confirm", "n7").items() if k != "approach_estimate_s"})),
        "starting": doc(hardware=[], hw_ok=False),
        "exited": doc(stack="exited", hardware=[], hw_ok=False, rc=1),
    }
    # ---- phase 5 stage 2: model runs (kind policy) on the mock robot
    pspec = lambda mode, stub=False: {"kind": "policy", "target": "mock", "arm": "arm_right", "mode": mode, "model": {"id": "runA-10k", "stub": stub},   # noqa: E731
                                      "source": {"dataset_id": "ds_clean", "episode": 0}, "limits": {"time_limit_s": 60.0}}
    pol = {"mode": "execute", "elapsed_s": 12.3, "time_limit_s": 60.0, "queries": 14, "segments_sent": 13, "segments_dropped": 1, "holds": 1, "hold_s": 0.0,
           "inference_ms": 82.5, "hold_reason": "camera head stale (0.59 s)"}
    prec = {"id": "20261113_101500_policy_mock", "kind": "policy", "mode": "execute", "stub": False, "status": "completed", "target": "mock", "arm": "arm_right",
            "model": {"id": "runA-10k", "backend": "turbovla"}, "source_episode": {"dataset": "ds_clean", "episode": 0},
            "cameras": {"source": "dataset playback (the mock stack has no cameras)", "dataset": "ds_clean", "episode": 0, "end": "loop"},
            "outcome": {"end_code": "time_limit", "end_reason": "ended: time limit 60 s", "counts": {"queries": 44, "segments_sent": 42, "segments_dropped": 2, "holds": 2}, "first_refusal_gate": None},
            "inference": {"n": 44, "latency_ms": {"median": 82.5, "p95": 140.0, "max": 160.0}, "server_ms": {"median": 61.0, "p95": 90.0, "max": 95.0}},
            "tracking": {"segments": 42, "max_err_deg": 1.5, "rms_err_deg": 0.4, "max_residual_deg": 0.2, "peak_vel": 0.08},
            "envelope": {"max_dev_from_start_deg": 12.5, "limit_deg": 60.0}, "holds": [{"reason": "observation too old", "seconds": 0.0, "count": 2}],
            "path_check_segments": {"n": 0, "worst_ms": None}, "segment_times_s": [0.6, 0.58, 0.61], "limits_rows": [{"name": "time limit", "value": "60 s"}]}
    prec_obs = dict(json.loads(json.dumps(prec)), mode="observe", stub=True, tracking=None)
    prec_stop = dict(json.loads(json.dumps(prec)), status="stopped", outcome=dict(prec["outcome"], end_code="stopped", end_reason="interrupted"), standstill_verified=True,
                     time_to_standstill_s=0.6, travel_after_stop_deg=0.1, cancel_confirmed=True)
    prec_stop_bad = dict(json.loads(json.dumps(prec_stop)), standstill_verified=False, cancel_confirmed=False, time_to_standstill_s=None, travel_after_stop_deg=None)
    states.update({
        "policy_finished_stopped_ok": doc(job("finished", kind="policy", spec=pspec("execute"), run_dir="/store/runs/20261113_101500_policy_mock", result={"status": "stopped", "reason": "stopped by Software stop", "exit_code": 130}), record=prec_stop),
        "policy_finished_stopped_unverified": doc(job("finished", kind="policy", spec=pspec("execute"), run_dir="/store/runs/20261113_101500_policy_mock", result={"status": "stopped", "reason": "stopped by Software stop", "exit_code": 130}), record=prec_stop_bad),
        "policy_confirm_observe": doc(job("awaiting_confirm", kind="policy", spec=pspec("observe"), awaiting=aw("confirm", "pc0", other_publishers=None))),
        "policy_confirm": doc(job("awaiting_confirm", kind="policy", spec=pspec("execute"), awaiting=aw("confirm", "pc1", other_publishers=None))),
        "policy_replay_wait": doc(job("replay_wait", kind="policy", spec=pspec("observe"), awaiting=aw("replay", "pc3"))),
        "policy_observe_live": doc(job("replaying", kind="policy", spec=pspec("observe"), policy=dict(pol, mode="observe"), last_progress=prog("replay"))),
        "policy_execute_live": doc(job("replaying", kind="policy", spec=pspec("execute"), policy=pol, last_progress=dict(prog("replay"), cmd=q, segment="seg_0014"))),
        "policy_holding": doc(job("replaying", kind="policy", spec=pspec("execute"), policy=dict(pol, hold_s=3.2, hold_reason="camera head frozen (same frame for 3 s)"), last_progress=dict(prog("replay"), cmd=q))),
        "policy_finished": doc(job("finished", kind="policy", spec=pspec("execute"), run_dir="/store/runs/20261113_101500_policy_mock", result={"status": "completed", "reason": "ended: time limit 60 s", "exit_code": 0}), record=prec),
        "policy_finished_stub_observe": doc(job("finished", kind="policy", spec=pspec("observe", True), run_dir="/store/runs/20261113_101500_policy_mock", result={"status": "completed", "reason": "ended: time limit 60 s", "exit_code": 0}), record=prec_obs),
    })
    # ---- phase 4: the real target allowed to move (kind real, limits, requirements, live checks, enable state)
    def real_target(enabled=False, epoch=None, arm=None, checks_ok=True, unresolved=None, reason="never enabled", expires=None, guard_ok=True):
        checks = [{"name": "hardware", "ok": True, "detail": "Igus/Rebel active"},
                  {"name": "guard", "ok": checks_ok and guard_ok, "detail": "running" if checks_ok and guard_ok else "not running"},
                  {"name": "other_arm_still", "ok": True, "detail": "arm_right idle"}]
        if not checks_ok:
            checks[2] = {"name": "collision_service", "ok": False, "detail": "no answer"}
        return {"name": "real", "kind": "real", "ros_domain_id": 11, "ros_localhost_only": 1, "allow_motion": True, "expected_hardware": "Igus/Rebel", "arms": ["arm_left", "arm_right"],
                "can_start_stack": False, "has_recorder": False, "motion_text": None, "real_ready": True, "physical_arms": {"arm_left": "left", "arm_right": "right"},
                "speed_default": 0.2, "speed_max": 0.3, "requirements": ["Start the real robot stack with the normal launch file.", "Start the motion guard."],
                "status": {"target": "real", "available": True, "agent_running": True, "agent": None, "stack": {"state": "none"},
                           "real": {"enabled": enabled, "epoch": epoch, "arm": arm, "expires_in_s": expires, "disabled_reason": None if enabled else reason, "checks": checks,
                                    "guard": {"running": guard_ok, "healthy": guard_ok, "detail": "ok" if guard_ok else "not running", "lease": None, "unresolved": unresolved}}}}

    def rjob(state, **kw):
        return job(state, target="real", arm="arm_left", real=True, run_dir="/store/runs/20261111_120000_replay_real", **kw)

    on = dict(enabled=True, epoch=7, arm="arm_left", expires=590.4)
    raw = {"state": "finished", "result": None}
    real_states = {
        "checks_fail": doc(real_t=real_target(checks_ok=False)),
        "ready": doc(real_t=real_target()),
        "readonly": doc(real_t=real_target(), control=False, other_active=True),
        "unresolved": doc(real_t=real_target(unresolved={"detail": "the last goal was sent but its end was never seen", "goal": "g1"})),
        "enabled": doc(real_t=real_target(**on)),
        "await_confirm": doc(rjob("awaiting_confirm", awaiting=aw("confirm", "r1", target="real", arm="arm_left"), await_remaining_s=500.0, await_timeout_s=600.0,
                                  plan={"path_check": {"required": True, "ok": True, "detail": "no collision", "approach_max_deg": 30, "approach_deg": [1, 2, 3, 0, 0, 3]}}), real_t=real_target(**on)),
        "await_approach": doc(rjob("approach_wait", awaiting=aw("approach", "r2", target="real", arm="arm_left")), real_t=real_target(**on)),
        "dropped": doc(rjob("approach_wait", awaiting=aw("approach", "r2", target="real", arm="arm_left")), real_t=real_target(reason="guard lost its lease")),
        "moving": doc(rjob("replaying", last_progress=prog("replay")), real_t=real_target(**on)),
        "finished_unverified": doc(rjob("finished", result={"status": "stopped", "reason": "stopped by Software stop", "standstill_verified": False, "cancel_confirmed": True}), real_t=real_target()),
        "finished_not_cancelled": doc(rjob("finished", result={"status": "failed", "reason": "x", "standstill_verified": True, "cancel_confirmed": False}), real_t=real_target()),
        "finished_verified": doc(rjob("finished", result={"status": "stopped", "reason": "stopped by Software stop", "standstill_verified": True, "time_to_standstill_s": 0.8,
                                                           "travel_after_stop_deg": 1.2, "cancel_confirmed": True, "max_excursion_deg": 0.9}), real_t=real_target()),
        "finished_completed_real": doc(rjob("finished", result={"status": "completed", "reason": "replay finished"}), real_t=real_target()),
        "finished_failed_real": doc(rjob("finished", result={"status": "failed", "reason": "guard report: the arm was not confirmed still"}), real_t=real_target()),
    }
    # round 4 (U1): what the job REALLY sends: the plan event carries the placeholder (ok null, "checked against the live robot when the job starts"),
    # the await event carries the live result of the check (ok true, number of states, stages)
    placeholder = {"required": True, "ok": None, "detail": "checked against the live robot when the job starts", "approach_max_deg": 30.0, "approach_deg": None, "checked_states": None, "service": "/check_state_validity"}
    live_pc = {"required": True, "ok": True, "approach_max_deg": 30.0, "approach_deg": [1.0, 2.0, 3.0, 0.0, 0.0, 3.0], "checked_states": 321, "joints_sent": 12, "service": "/check_state_validity",
               "detail": "approach: 41 states along the trajectory (every <= 0.5 deg) and the current state are valid; replay: 279 states along the trajectory (every <= 0.5 deg) and the current state are valid",
               "stages": {"approach": {"ok": True, "checked_states": 42, "detail": "approach: 41 states valid", "joints_sent": 12}, "replay": {"ok": True, "checked_states": 279, "detail": "replay: 278 states valid", "joints_sent": 12}}}
    real_states.update({
        "await_live_pc": doc(rjob("awaiting_confirm", awaiting=aw("confirm", "p1", target="real", arm="arm_left", path_check=live_pc), plan={"path_check": placeholder}, await_remaining_s=500.0, await_timeout_s=600.0), real_t=real_target(**on)),
        "await_live_pc_approach": doc(rjob("approach_wait", awaiting=aw("approach", "p2", target="real", arm="arm_left", path_check=live_pc), plan={"path_check": placeholder}), real_t=real_target(**on)),
        "await_live_pc_replay": doc(rjob("replay_wait", awaiting=aw("replay", "p3", target="real", arm="arm_left", path_check=live_pc), plan={"path_check": placeholder}), real_t=real_target(**on)),
        "await_no_pc": doc(rjob("awaiting_confirm", awaiting=aw("confirm", "p4", target="real", arm="arm_left")), real_t=real_target(**on)),
        "await_mock_with_check": doc(job("awaiting_confirm", awaiting=aw("confirm", "p5", path_check=dict(live_pc, service="/check_state_validity")), plan={"path_check": placeholder})),
        "plan_placeholder_only": doc(real_t=real_target(**on)),
    })
    placeholder_doc = placeholder
    t = [i * 0.1 for i in range(50)]
    plan = {"target": "mock", "arm": "arm_right", "motion_allowed": True, "speed": 0.5, "duration_s": 12.0, "data_duration_s": 10.0, "ease_in_s": 1.0, "ease_out_s": 1.0,
            "peak_vel": 0.3, "max_vel": 0.5, "peak_acc": 0.2, "max_acc": 0.4, "dev_time_deg": 0.4, "dev_path_deg": 0.3, "start_pose_deg": [0, 1, 2, 3, 4, 5],
            "end_pose_deg": [5, 4, 3, 2, 1, 0], "source": {"type": "dataset", "dataset": "ds_clean", "episode": 0, "task": "open the flap"},
            "checks": [{"name": "speed", "ok": True, "detail": "x"}, {"name": "dynamics", "ok": True, "detail": "y"}],
            "preview": {"t": t, "q": [[0.01 * i * (j + 1) for j in range(6)] for i in range(50)]}, "recorded": {"t": t, "q": [[0.01 * i * (j + 1) for j in range(6)] for i in range(50)]}}
    return {"states": states, "plan": plan, "real_states": real_states, "placeholder": placeholder_doc}


def imports_fixture():
    """Canned answers of GET /api/model_imports for the Add a model page (its three states and the rest)."""
    evil_txt = "<script>alert(1)</script> open the front flap\n<img src=x onerror=alert(2)>"
    inbox = {"index": 0, "dir": "/home/u/Downloads", "exists": True, "files": [
        {"name": "new_mocap_flaps_norm.tar", "size_bytes": 12600000000, "mtime": 1790000000.0},
        {"name": "<b>evil</b>.tar.gz", "size_bytes": 5000000, "mtime": 1789000000.0}]}
    tpl = lambda i, **kw: dict({"id": i, "rollout_config": "rollout_config_" + i + ".yaml", "instruction": "open the front flap of the box", "instruction_choices": None, "arm": "right",    # noqa: E731
                                "same_delta": True, "delta_note": None, "mtime": 1.0, "imported": False, "has_script_profile": True}, **kw)
    res = {"ok": True, "problems": [], "archive": {"name": "new_mocap_flaps_norm.tar", "size_bytes": 12600000000, "mtime": 1790000000.0}, "suggested_id": "new_mocap_flaps_norm",
           "checkpoints": [{"step": 6000, "folder": "checkpoint-6000", "size_bytes": 12600000000}], "total_bytes": 12600000000, "arm": "right", "variant": "eef",
           "video_keys": ["head", "wrist_right"], "state_keys": ["eef_9d", "single_arm"], "action_keys": ["eef_9d", "single_arm"], "language_keys": ["annotation.human.task_description"],
           "action_delta_indices": list(range(0, 32, 2)), "action_horizon": 40, "train_dataset_name": "flaps_k16_norm", "training_steps": 6000, "has_statistics": True,
           "extra_files": [{"name": "top/inference_instruction.txt", "size_bytes": 80, "text": evil_txt}, {"name": "top/gr00t_real_infer.py", "size_bytes": 4000, "text": "print(1)"},
                           {"name": "top/blob.dat", "size_bytes": 900, "text": None}],
           "script": {"included": True, "name": "top/gr00t_real_infer.py", "sha256": "a" * 64, "same_as_tested": False, "tested_sha256": "b" * 64},
           "signature": ["eef", "right", ["head", "wrist_right"], ["eef_9d", "single_arm"], ["eef_9d", "single_arm"], 16],
           "templates": [tpl("wp_by_rounds_v21_eef"), tpl("mocap_right_flaps_segmented_eef", same_delta=False, delta_note="the steps are spaced differently: 0..30 step 2 here, 0..15 step 1 in mocap_right_flaps_segmented_eef", has_script_profile=False)],
           "nearest": None, "free_bytes": 100000000000, "needed_bytes": 14747483648}

    def st(**kw):
        d = {"inboxes": [inbox], "inspect": {"state": "idle", "inbox": None, "name": None, "message": "", "result": None}, "job": None, "without_settings": [], "leftovers": [],
             "models_folder": "/media/farhan/My Passport/igus_nvidia/groot/checkpoints", "free_bytes": 100000000000, "min_free_extra_bytes": 2147483648, "writable": True}
        d.update(kw)
        return d

    def inside(r, **kw):
        return st(inspect={"state": "done", "inbox": 0, "name": "new_mocap_flaps_norm.tar", "message": "", "result": r}, **kw)

    def job(state, **kw):
        j = {"kind": "model_import", "label": "Adding model new_mocap_flaps_norm", "state": state, "params": {"id": "new_mocap_flaps_norm", "archive": "new_mocap_flaps_norm.tar", "total_bytes": 12600000000,
             "tmp": "/x/.import-new_mocap_flaps_norm-1"}, "started_epoch": 1790000100.0, "ended_epoch": None, "message": "", "tail": [], "progress": {"done_bytes": 4200000000, "total_bytes": 12600000000, "percent": 33.3}}
        j.update(kw)
        return j
    goal = dict(res, signature=["eef", "right", ["head", "wrist_right"], ["eef_9d", "goal_onehot", "single_arm"], ["eef_9d", "single_arm"], 16], state_keys=["eef_9d", "goal_onehot", "single_arm"],
                templates=[tpl("new_mocap_flaps_norm", instruction_choices=["open the front flap of the box", "open the back flap of the box"])])
    nomatch = dict(res, state_keys=["eef_9d", "goal_onehot", "single_arm"], templates=[], nearest={"model": "wp_by_rounds_v21_eef", "differences": ["takes an extra input: goal_onehot"]})
    by_hand = {"id": "by_hand", "arm": "right", "variant": "eef", "size_bytes": 12600000000, "mtime_iso": "2026-11-16T10:00:00", "signature": res["signature"], "templates": [tpl("wp_by_rounds_v21_eef")], "nearest": None, "imported": False}
    other = {"id": "other_kind", "arm": "right", "variant": "eef", "size_bytes": 12600000000, "mtime_iso": "2026-11-16T10:00:00", "signature": nomatch["signature"] if "signature" in nomatch else [], "templates": [],
             "nearest": {"model": "wp_by_rounds_v21_eef", "differences": ["takes an extra input: goal_onehot"]}, "imported": True}
    return {"list": st(), "inside": inside(res), "inside_goal": inside(goal), "inside_nomatch": inside(nomatch),
            "inside_bad": inside(dict(res, ok=False, problems=["no checkpoint folder found: a folder checkpoint-<number> with config.json and experiment_cfg/conf.yaml in it"])),
            "inside_nospace": inside(dict(res, free_bytes=1000000000)), "looking": st(inspect={"state": "running", "inbox": 0, "name": "new_mocap_flaps_norm.tar", "message": "", "result": None}),
            "copying": inside(res, job=job("running")), "done": inside(res, job=job("done", message="the model was added with run settings copied from wp_by_rounds_v21_eef", progress={"done_bytes": 12600000000, "total_bytes": 12600000000, "percent": 100.0})),
            "failed": inside(res, job=job("failed", message="The model is in the models folder and listed, but: no run settings were written: x")),
            "cancelled": inside(res, job=job("cancelled", message="cancelled")),
            "without": st(without_settings=[by_hand, other], leftovers=[".import-old-20261101-000000"]), "list_none": st()}


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("smoke")
    w = build_world(tmp)
    make_v3_dataset(w.datasets, EVIL_NAME, sources=["mocap_a_ep000", "mocap_a_ep001"], task=EVIL_TASK)
    # GR00T (2026-11-14): a second checkpoint step for modelX (the step selector), an EEF checkpoint with its own rollout config, linked through the seed
    make_groot_checkpoint(w.groot, "modelX", step=200, wrist="wrist_right")
    make_groot_checkpoint(w.groot, "eefModel", step=3200, wrist="wrist_right", eef=True)
    import yaml
    eef_cfg = {"policy": {"backend": "groot"}, "server": {"expect_checkpoint_sha256": None}, "instruction": "open the box flaps",
               "ros": {"joints": [f"arm_right_joint{i}" for i in range(1, 7)], "action": "/x"}, "model": {"fps": 15.0, "video_size": [640, 480], "eef": {"state_key": "eef_9d", "action_key": "eef_9d"}},
               "cameras": {"head": {"topic": "/h", "expected_size": [1920, 1080]}, "wrist_right": {"topic": "/w", "expected_size": [1280, 720]}},
               "preprocess": {"mode": "opencv_fit", "fit": "refuse"}, "gates": {"max_eef_gap_cm": None}}
    (w.repo / "tools" / "groot_inference" / "rollout_config_eef_x.yaml").write_text(yaml.safe_dump(eef_cfg))
    seed = yaml.safe_load(w.seed.read_text())
    seed["links"]["rollout_config_models"]["rollout_config_eef_x.yaml"] = "eefModel"
    w.seed.write_text(yaml.safe_dump(seed))
    cut = tmp / "cut_url"
    cut.write_text("http://127.0.0.1:8096/?token=t\n")
    cat = Catalog(w.config(cut_ui_url_file=str(cut)))
    ctx = Context(cat, Auth(8097, token="SECRET-T"), display_check=lambda: True)
    q = Path(quality_dir(cat.cfg.store_dir, "ds_clean"))
    q.mkdir(parents=True)
    (q / "report.json").write_text(json.dumps({"arm": "arm_right", "episodes": [
        {"name": "ds_clean_ep000", "episode_index": 0, "flag": "keep", "reasons": []},
        {"name": "ds_clean_ep001", "episode_index": 1, "flag": "review", "reasons": ["duration outlier"]}]}))
    (q / "report.html").write_text("<html></html>")
    rp = w.store / "runs" / "replay_1" / "run.json"
    rec = json.loads(rp.read_text())
    rec.update(status="stopped", reason="stopped by Software stop", reason_raw="Ctrl-C / signal", stopped_by={"kind": "software_stop", "text": "stopped by Software stop"},
               source={"type": "dataset", "dataset_path": str(w.datasets / "ds_clean"), "episode": 1, "signal": "action"},
               params={"speed": 0.5, "start_s": 2.0, "end_s": 20.0, "max_vel": 0.35, "max_acc": 0.55},
               checks=[{"name": "speed", "ok": True, "detail": "--speed 0.5 (cap 1.5; faster than recorded needs --allow-faster)"}, {"name": "dynamics", "ok": False, "detail": "peak velocity 0.4 rad/s (<= 0.35)"}],
               approach={"performed": True, "duration_s": 15.7, "executed_s": 15.7, "planned_duration_s": 15.7, "status": 4, "worst_track_err_deg": 0.06, "arrival_err_deg": 0.0},
               replay={"duration_s": 20.4, "executed_s": 20.4, "planned_duration_s": 49.0, "status": 5, "worst_track_err_deg": 0.21, "cancel_reason": "Ctrl-C / signal"},
               hardware={"expected": "mock_components/GenericSystem", "components": [{"name": "arm_right_hw", "class_type": "mock_components/GenericSystem", "state": "active"}]})
    rp.write_text(json.dumps(rec))
    write_replay_record(w.store, "replay_2", source_run="20261110_100000")          # a replay of an inference run
    d = write_replay_record(w.store, "replay_cams")                                   # round 5: three configured cameras, two videos, one warning
    for n in ("scene", "gripper_left"):
        (d / f"{n}.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    r = json.loads((d / "run.json").read_text())
    r["files"]["videos"] = {"scene": "scene.mp4", "gripper_left": "gripper_left.mp4"}
    r["warnings"] = ["camera gripper_right (/arm_right/gripper_camera/image_raw/compressed): no video was saved - no frame was received on /arm_right/gripper_camera/image_raw/compressed (the topic is silent or does not exist)"]
    r["recorder"] = {"returncode": 0, "group_gone": True, "cameras": {"scene": {"frames": 300}, "gripper_left": {"frames": 295},
                                                                       "gripper_right": {"frames": 0, "reason": "no frame was received on /arm_right/gripper_camera/image_raw/compressed (the topic is silent or does not exist)"}}}
    (d / "run.json").write_text(json.dumps(r))
    d = write_replay_record(w.store, "replay_timeout")
    r = json.loads((d / "run.json").read_text())
    r.update(status="stopped", reason="confirmation not answered within 10 min at step 2 (Start approach): nothing was sent", reason_raw="aborted by the operator (abort command or stdin closed)",
             stopped_by={"kind": "confirm_timeout", "step": 2, "step_name": "approach", "timeout_s": 600.0, "text": "confirmation not answered within 10 min at step 2 (Start approach): nothing was sent"})
    (d / "run.json").write_text(json.dumps(r))
    # old / sparse records: every value may be missing and must never print as undefined / NaN / null
    for rid, extra in (("replay_old", {"approach": {"performed": True}, "replay": {"duration_s": 49.0, "status": 4}}),
                       ("replay_bare", {"approach": {}, "replay": {}, "params": {}, "checks": [{"name": "plan", "ok": False}], "hardware": {}}),
                       ("replay_nan", {"approach": {"duration_s": None, "worst_track_err_deg": None}, "replay": {"final_err_deg": None, "worst_track_err_deg": None, "cancel_reason": None}})):
        d = write_replay_record(w.store, rid)
        r = json.loads((d / "run.json").read_text())
        r.update(extra)
        (d / "run.json").write_text(json.dumps(r))
    # fix round 1: model-run records for the run page (stopped + verified / not confirmed, refused, observe, a stub run)
    from test_policy_stats import policy_record
    pm = "runC-smoke"                                                              # a model no dataset card lists: the dataset page counts stay as they were
    for rid, kw, extra in (
            ("20261113_120000_policy_mock", dict(status="stopped", end_code="stopped"), {"standstill_verified": True, "time_to_standstill_s": 0.6, "travel_after_stop_deg": 0.1, "cancel_confirmed": True}),
            ("20261113_120100_policy_mock", dict(status="stopped", end_code="stopped"), {"standstill_verified": False, "cancel_confirmed": False}),
            ("20261113_120200_policy_mock", dict(status="refused", end_code="gate_refused", sent=0), {}),
            ("20261113_120300_policy_mock", dict(status="completed", end_code="time_limit", mode="observe"), {}),
            ("20261113_120400_policy_mock", dict(status="completed", end_code="gate_refused", stub=True), {})):      # an old record: "completed" for a refusal
        d = policy_record(w.store, rid, pm, **kw)
        r = json.loads((d / "run.json").read_text())
        r.update(extra)
        if rid.endswith("120200_policy_mock"):
            r["tracking"] = None
            r["outcome"]["end_reason"] = "ended: refused by gate first_step (max |chunk[0]-state| = 0.3922 rad (joint 4), limit 0.15)"
        (d / "run.json").write_text(json.dumps(r))
    d = policy_record(w.store, "20261114_120000_policy_mock", "eefModel", mode="execute")           # an EEF model run: variant, step, camera fit, the eef gap
    r = json.loads((d / "run.json").read_text())
    r["model"].update({"backend": "groot", "variant": "eef", "step": 3200, "fit": "refuse", "rollout_config": "rollout_config_eef_x.yaml", "instruction": "open the box flaps"})
    r["cameras"] = {"source": "dataset playback", "frame_sizes": {"head": [640, 480], "wrist_right": [640, 480]}, "fit": "refuse", "end": "hold"}
    r["inference"]["eef_gap_cm"] = {"n": 11, "median": 0.62, "max": 1.4}
    (d / "run.json").write_text(json.dumps(r))
    cat.update_sidecar("datasets", EVIL_NAME, {"notes": EVIL_NOTE})
    cat.update_sidecar("models", "runA-10k", {"notes": EVIL_NOTE})
    cat.update_sidecar("runs", "20261110_100000", {"notes": EVIL_NOTE, "outcome": "partial"})
    api = {}
    api["/api/overview"] = ctx.overview()
    ds = cat.list_datasets()
    api["/api/datasets"] = ds
    for d in ds:
        api[canon("/api/dataset", {"id": d["id"]})] = ctx.dataset_page(d["id"])
        for e in range(min(d["episodes"], 2)):
            api[canon("/api/episode", {"episode": e, "id": d["id"], "max_points": 2000})] = cat.episode_series(d["id"], e, 2000)
    api["/api/models"] = cat.list_models()
    for m in api["/api/models"]:
        api[canon("/api/model", {"id": m["id"]})] = cat.model_detail(m["id"])
    api["/api/runs"] = cat.list_runs()
    for r in api["/api/runs"]:
        api[canon("/api/run", {"id": r["id"]})] = cat.run_detail(r["id"])
    api["/api/reports"] = cat.list_reports()
    for r in api["/api/reports"]:
        for f in r["md_files"]:
            api[canon("/api/report", {"id": r["id"], "path": f} if r["kind"] == "folder" else {"id": r["id"]})] = cat.read_report_text(r["id"], f if r["kind"] == "folder" else None)
    api["/api/jobs"] = {"jobs": ctx.jobs.snapshot(), "rerun": ctx.viewer.info()}
    api["/api/model_imports"] = imports_fixture()["list"]
    enc = lambda s: __import__("urllib.parse", fromlist=["quote"]).quote(s, safe="")      # noqa: E731
    routes = ["#/datasets", "#/dataset/" + enc("ds_clean"), "#/dataset/" + enc("raw_set/rec_a"), "#/dataset/" + enc(EVIL_NAME),
              "#/episode/" + enc("ds_clean") + "/0", "#/episode/" + enc("ds6") + "/0", "#/episode/" + enc("raw_v21") + "/1",
              "#/episode/" + enc(EVIL_NAME) + "/1", "#/episode/" + enc("ds_clean") + "/9",
              "#/models", "#/models/add", "#/model/runA-10k", "#/model/runB-10k", "#/model/runC-smoke", "#/model/modelX", "#/model/modelZ", "#/model/eefModel",
              "#/runs", "#/runs?model=modelX", "#/runs?kind=rollout&outcome=partial"]
    routes += ["#/run/" + enc(r["id"]) for r in api["/api/runs"]]
    routes += ["#/reports", "#/robot", "#/robot?dataset=" + enc("ds_clean") + "&episode=1", "#/robot?run=" + enc("20261110_100000"),
               "#/dataset/raw_set/rec_a", "#/episode/raw_set/rec_a/0", "#/nope", "#/dataset/does-not-exist"]
    fx = {"api": api, "routes": routes, "ids": {"dataset": "ds_clean", "modelTv": "runA-10k", "run": "20261110_100000", "evilName": EVIL_NAME,
                                                  "reportSnippet": "A report", "bag": "bag_20261109_202728", "replayRecord": "replay_1"}, "robot": robot_fixture(), "imports": imports_fixture()}
    fxp = tmp / "fixture.json"
    fxp.write_text(json.dumps(fx))
    r = subprocess.run([NODE, str(SMOKE), str(STATIC), str(fxp)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr + r.stdout[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    out["_routes_list"] = routes
    ctx.shutdown_pools()
    return out


def test_scripts_load_and_no_errors(smoke):
    assert smoke["scripts"] == ["common.js", "plot.js", "datasets.js", "models.js", "model_import.js", "runs.js", "policy.js", "script_run.js", "robot.js", "app.js"]
    assert smoke["errorsFinal"] == [], smoke["errorsFinal"]


def test_token_leaves_the_address_bar_and_every_request_carries_it(smoke):
    assert smoke["tokenInUrl"] is False and smoke["tokenStored"] is True and smoke["urlReplacedWith"] == "/"
    assert smoke["badTokenRequests"] == []
    assert smoke["fetched"][0].startswith("POST /api/session")


def test_header(smoke):
    assert "Datasets" in smoke["nav"] and "Models" in smoke["nav"] and "Runs" in smoke["nav"] and "Reports" in smoke["nav"]
    assert "Robot" in smoke["nav"] and smoke["nav"].index("Datasets") < smoke["nav"].index("Robot")
    assert "drive mounted" in smoke["chips"] and "store ok" in smoke["chips"]
    assert smoke["cutHidden"] is False and smoke["cutHref"] == "http://127.0.0.1:8096/?token=t"


def test_every_route_renders(smoke):
    for hash_, r in smoke["routes"].items():
        assert r["newErrors"] == [], (hash_, r["newErrors"])
        if hash_ in ("#/nope",):
            assert r["unknown"] is True
        elif hash_ not in ("#/dataset/does-not-exist", "#/episode/ds_clean/9"):
            assert not r["failed"] and not r["unknown"], (hash_, r["text"][:300])
    assert len(smoke["routes"]) == len(smoke["_routes_list"])


def test_page_contents(smoke):
    R = smoke["routes"]
    t = R["#/datasets"]["text"]
    assert "ds_clean" in t and "raw_set/rec_a" in t and "clean" in t
    t = R["#/dataset/ds_clean"]["text"]
    assert "Quality check" in t and "1 keep" in t and "1 review" in t and "duration outlier" in t and "Open the full report" in t
    t = R["#/models"]["text"]
    assert "Error vs holding still" in t and "Below 1 means better than doing nothing" in (STATIC / "models.js").read_text() and "no offline evaluation" in t          # the legend text lives in tooltips now
    assert "TurboVLA: held-out" in t and "GR00T: offline check" in t and "auto guess" in t and "seed notes" in t
    t = R["#/model/runA-10k"]["text"]
    assert "Offline evaluation" in t and "Validation MAE" in t and "Checkpoints" in t and "All runs of this model (" in t
    assert R["#/model/runC-smoke"]["text"].count("ffline evaluation for this model") == 1                  # said once, by the Offline evaluation section
    assert R["#/model/runA-10k"]["canvases"] >= 1
    t = R["#/runs"]["text"]
    assert "20261110" in t or "2026-11-10" in t
    t = R["#/run/20261110_100000"]["text"]
    assert "Timeline" in t and "Saved images" in t and "Queries" in t
    assert R["#/run/20261110_100000"]["canvases"] == 1 and R["#/run/20261110_100000"]["imgs"] >= 1 and R["#/run/20261110_100000"]["videos"] == 1
    assert "Older log format" in R["#/run/real_infer_20261109_190931"]["text"]
    assert "Rosbag" in R["#/run/bag_20261109_202728"]["text"]
    t = R["#/run/replay_1"]["text"]                                                            # item 2, 3, 12 of the final pass
    assert "Replay of dataset ds_clean episode 1 (action), signal action, right arm, target mock" in t
    assert "stopped by Software stop" in t and "Ctrl-C / signal" in t and "Raw reason (log)" in t
    assert "none: a replay on the robot has no model" in t and "run-model" not in t
    for want in ("What was replayed", "Slice2 s to 20 s", "Speed0.5x", "Limits used", "Approach", "Goal resultsucceeded", "Goal resultcanceled", "Planned duration49 s", "Executed20 s (stopped before the end)", "Worst tracking error0.21 deg (over the executed part)", "Hardware at the start",
                 "Velocity and accelerationFAILED", "speed 0.5x of the recording"):
        assert want in t, want
    assert "Final error" not in t and "Duration49 s" not in t                                  # a stopped record has no final error and no 49 s "duration"
    assert "{" not in t and "}" not in t and "--speed" not in t and "--allow-faster" not in t        # no raw JSON, no CLI wording
    tc = R["#/run/replay_cams"]["text"]                                                         # round 5: several videos and the recorder warning
    assert R["#/run/replay_cams"]["videos"] == 2, R["#/run/replay_cams"]["videos"]            # both videos that exist are players (the third camera has none)
    assert "Video: scene" in tc and "Video: gripper_left" in tc and "Video: gripper_right" not in tc
    assert "camera gripper_right" in tc and "no video was saved" in tc and "no frame was received" in tc
    assert "Cameras of this run" in tc and "NO VIDEO" in tc
    assert R["#/run/replay_1"]["videos"] == 1                                                  # a record with one video is unchanged
    t = R["#/reports"]["text"]
    assert "Result X" in t and "1 table" in t      # the statistics table is now in the closed report row: its count shows
    assert "Episode" in R["#/episode/ds_clean/0"]["text"] or "ds_clean_ep000" in R["#/episode/ds_clean/0"]["text"]
    assert "not found" in R["#/dataset/does-not-exist"]["text"].lower() or "unknown" in R["#/dataset/does-not-exist"]["text"].lower() or "no fixture" in R["#/dataset/does-not-exist"]["text"]


def test_text_from_disk_never_becomes_an_element(smoke):
    assert smoke["checks"]["evil"] == []
    for hash_, r in smoke["routes"].items():
        assert r["evil"] == [], hash_
    # the strings are shown as text (the route texts are cut at 4000 characters: look at the pages that carry them)
    texts = " ".join(r["text"] for r in smoke["routes"].values())
    assert EVIL_NAME in texts and EVIL_TASK in texts and "<script>alert('notes')</script>" in texts
    assert all(x == "" for x in smoke["innerHTMLWrites"])               # innerHTML is never used with content


def test_datasets_filter_and_sort(smoke):
    c = smoke["checks"]
    assert c["filterRows"][1] < c["filterRows"][0] and c["filterEmpty"] is True
    assert c["sortAria"] == "ascending" and c["sortAria2"] == "descending"


def test_episode_page_interactions(smoke):
    c = smoke["checks"]
    assert len(c["videoSrc"]) == 2 and all("/media/dataset_video?" in s and "key=" in s for s in c["videoSrc"])
    assert c["playButtonText"] == "Pause"
    assert c["timeAfterPlay"].startswith("0.50 s /") and c["rateAfterPlay"] == [1, 1]
    assert c["rateAfterSpeed"] == [0.5, 0.5] and c["pausedAll"] is True
    assert "(frame " in c["timeAfterStep"] and c["timeAfterScrub"].startswith("1.00 s")
    assert c["videoTimeAfterScrub"][0] == pytest.approx(1.0 + 0.5 / 30) and c["videoTimeAfterScrub"][1] == pytest.approx(1.0 + 0.5 / 30)          # videos are put in the MIDDLE of frame 30 (A1)
    assert not c["timeAfterPlotDrag"].startswith("1.00 s")                     # dragging in the plot moved the timeline
    assert c["unitText"] == "radians" and c["canvasesAfterUnit"] >= 1
    assert c["videoMessage"] and "cannot be shown in this browser" in c["videoMessage"][0]
    assert c["canvasesAfterVideoError"] == c["canvasesAfterUnit"]              # the plots are untouched by the video failure
    assert "Rerun" in c["rerunStatus"] or "action ok" in c["rerunStatus"]


def test_posts_use_whitelisted_shapes(smoke):
    posts = smoke["posts"]
    side = [p["body"] for p in posts if p["path"] == "/api/sidecar"]
    assert {"section": "datasets", "id": "ds_clean", "fields": {"notes": "hello notes", "collected_on": "", "collected_by": ""}} in side
    assert any(b["section"] == "models" and b["fields"].get("notes") == "model note" and "dataset_ids" not in b["fields"] for b in side)
    assert any(b["section"] == "runs" and b["fields"] == {"outcome": "success", "notes": "ok run"} for b in side)
    acts = [p["body"] for p in posts if p["path"] == "/api/action"]
    assert {"action": "quality_report", "id": "ds_clean"} in acts and {"action": "open_rerun", "id": "ds_clean", "episode": 0} in acts


def test_run_images_reports_jobs_auth(smoke):
    c = smoke["checks"]
    assert "query 3" in c["imgCaption"] and c["imgCount"] >= 1
    assert c["reportText"] is True
    assert "running" in c["jobRunning"] or "Quality check" in c["jobRunning"]
    assert c["authBannerHidden"] is False



# ------------------------------------------------------------------------------------------------ robot page
def test_robot_page_renders_in_every_state(smoke):
    st = smoke["robot"]["states"]
    for name, r in st.items():
        assert r["newErrors"] == [] and r["evil"] == [], name
        assert "Robot replay" in r["text"] and "Replay a recording" in r["text"] and "mock only" in r["text"], name          # said once, on the replay label (a confirmation card keeps its own standing sentence)
    assert "mock only in this version" not in st["idle"]["text"] and st["idle"]["text"].count("mock only") == 1
    t = st["idle"]["text"]
    assert "Mock" in t and "Real robot" in t and "plan only" not in t and "mock_components/GenericSystem (2 components)" in t
    assert "You control this page" in t and "Start mock stack" in t and "Stop mock stack" in t and "Stack log" in t
    assert "arm_left" in t and "arm_right" in t and "5.7, -11.5, 17.2, 0.0, 28.6, -5.7" in t and "40 ms" in t
    assert "Hardware the stack reports (class_type)" in t and "Selected target" in t
    assert "measured = where the arm actually was" in st["idle"]["sig"] or "state = where the arm actually was" in st["idle"]["sig"]          # the signal help is in the tooltip of the (?) marker
    assert "Read-only" in st["readonly"]["text"] and "Take control" in st["readonly"]["text"]
    assert "ROS is not available in the server's environment" in st["ros_unavailable"]["text"]
    assert "MISMATCH" in st["hardware_mismatch"]["text"] and "Igus/Rebel" in st["hardware_mismatch"]["text"]
    assert "WARNING: 1 publisher(s)" in st["foreign_publisher"]["text"] and "/some_other_node" in st["foreign_publisher"]["text"]
    assert "Nothing moves yet" in st["planning"]["text"] and "Software stop" not in st["planning"]["text"]        # the one stop is in the top bar
    for name, step in (("awaiting_confirm", "confirm"), ("approach_wait", "approach"), ("replay_wait", "replay")):
        r = st[name]
        assert r["hasStep"] == ["step-" + step], name
        assert "Open loop" in r["text"] and "NO collision check" in r["text"] and "must be where it was" in r["text"], name
        assert "Live pose (deg)" in r["text"] and "Max difference" in r["text"] and "Hardware the stack reports" in r["text"], name
    assert "/other" in st["awaiting_confirm"]["text"] and "Confirm" in dict(st["awaiting_confirm"]["buttons"]) and "Abort (nothing moves)" in dict(st["awaiting_confirm"]["buttons"])
    assert "Approach to the start pose: 3.0 s of 10.0 s" in st["approaching"]["text"] and "Tracking error: 0.25 deg" in st["approaching"]["text"] and st["approaching"]["canvases"] >= 1
    assert "Replay: 3.0 s of 10.0 s" in st["replaying"]["text"] and "Software stop" not in st["replaying"]["text"]
    c = st["finished_completed"]["text"]
    assert "completed" in c and "worst tracking error 0.90 deg" in c and "final error 0.20 deg" in c and "20261111_101500_replay_mock" in c
    assert "stopped" in st["finished_stopped"]["text"] and "refused" in st["finished_refused"]["text"] and "Suggested speed: 0.8" in st["finished_refused"]["text"]
    assert "failed" in st["finished_failed"]["text"] and "ended without a result" in st["finished_failed"]["text"]
    u = st["finished_record_unsaved"]["text"]                                                    # round 5 (1.4): the saved run record may be out of date
    assert "The saved run record may be out of date" in u and "No space left on device" in u and "status, reason" in u
    assert "may be out of date" not in c and "may be out of date" not in st["finished_failed"]["text"]
    btn = dict(st["readonly_awaiting"]["buttons"])
    assert btn["Confirm"] is True and btn["Abort (nothing moves)"] is False                  # read-only: no confirm, abort still possible


def test_robot_real_target_is_visible_but_cannot_start(smoke):
    r = smoke["robot"]["realSelected"]
    assert "real" in r["text"] and "Igus/Rebel" in r["text"]
    assert r["planOnlyLine"] == "Replay on the real robot is plan only (motion is off in config/targets.yaml)"          # ONE warning line ...
    assert r["planOnlyHidden"] is False and r["planOnlyInReplayPanel"] is True                                       # ... inside the Replay tab panel (not above the tabs)
    assert r["bannerHidden"] is True                                                                              # no page-wide banner for a plan-only target
    for gone in ("motion NOT allowed", "Plan only: this target cannot move", "does not allow motion", "planning only", "forbids motion", "cannot move", "Real robot (plan only)"):
        assert gone not in r["rootText"], gone                                                                    # the other copies are deleted
    assert r["startTarget"] == "Replay target: Real robot"                                                        # the effective target is at the Start button
    assert r["startDisabled"] is True and r["hint"] == "(plan only, nothing can be started)"                       # one short hint at Start
    assert r["planDisabled"] is False


def test_robot_plan_flow(smoke):
    R = smoke["robot"]
    assert R["startBeforePlan"]["disabled"] is True and "plan first" in R["startBeforePlan"]["hint"]
    assert "Plan refused" in R["refused"]["text"] and "--speed 0.8" in R["refused"]["text"] and "Velocity and acceleration" in R["refused"]["text"] and "--" not in R["refused"]["text"].replace("--speed 0.8 would pass", "") and R["refused"]["hasUse"] is True
    assert R["afterUse"] == "0.8"
    p = R["plan"]
    assert "all checks passed" in p["text"] and "Peak velocity" in p["text"] and "of the limit 0.500 rad/s" in p["text"] and "Planned joint path" in p["text"]
    assert "Start pose (deg)" in p["text"] and p["canvases"] == 1 and p["startDisabled"] is False
    assert R["planInvalidatedByEdit"] == {"planEmpty": True, "startDisabled": True}           # editing the form discards the plan
    start = [b for b in R["startPost"] if b["action"] == "start"]
    assert start and isinstance(start[0]["spec"]["dataset_id"], str) and start[0]["spec"]["speed"] == 0.8 and start[0]["spec"]["arm"] in ("arm_left", "arm_right")
    assert not (set(start[0]["spec"]) - {"dataset_id", "episode", "target", "arm", "signal", "speed", "start_s", "end_s"})


def test_robot_confirm_steps_and_hold_buttons(smoke):
    R = smoke["robot"]
    assert R["step1"]["sidebyside"] >= 1 and "mock" in R["step1"]["text"] and "mock_components/GenericSystem" in R["step1"]["text"]
    assert R["confirm1"] == [{"action": "confirm", "step": "confirm", "nonce": "n1"}]               # mock: no epoch
    assert R["holdIsButton"] is True
    assert R["earlyRelease"] == 0                                              # letting go before 1 s sends nothing
    assert R["hold2"] == [{"action": "confirm", "step": "approach", "nonce": "n2"}]
    assert R["hold3"] == [{"action": "confirm", "step": "replay", "nonce": "n3"}]
    assert R["stopPost"] == ["/api/robot/stop"] and R["abortPost"] == [{"action": "abort"}]
    assert "another nonce" in R["staleMsg"]
    # one clear dialog instead of a button that changes its label
    assert "Another screen controls the robot page. Take control here?" in R["takeDialog"]["text"] and R["takeDialog"]["buttons"] == ["Take control", "Cancel"]
    assert R["afterCancel"] == {"dialog": False, "posts": 0}
    assert R["takePosts"] == [{"action": "take_control", "force": True}]
    assert R["takeFree"] == {"dialog": False, "last": {"action": "take_control"}}                # nobody controls: one click, no dialog


def test_robot_entry_points_and_prefill(smoke):
    R = smoke["robot"]
    assert R["episodeLink"] == "#/robot?dataset=ds_clean&episode=1" and R["runLink"] == "#/robot?run=20261110_100000" and R["bagLink"] is False
    assert R["prefill"] == {"dataset": "ds_clean", "episode": "1"} and R["prefillRun"] == {"type": "run", "run": "20261110_100000"}


def test_header_software_stop_and_viewer_control(smoke):
    R = smoke["robot"]
    assert R["headerStopVisible"] is True and R["headerStopPost"] == ["/api/robot/stop"]
    assert R["viewerBoxVisible"] is True and R["viewerClosePost"] == [{"action": "close_rerun"}]
    assert R["headerStopHiddenWhenIdle"] is True


def test_browser_findings_c(smoke):
    R = smoke["routes"]
    assert "Gate pass = share of evaluated frames" in (STATIC / "models.js").read_text()          # tooltip text
    assert R["#/dataset/raw_set/rec_a"]["failed"] is False and "raw_set/rec_a" in R["#/dataset/raw_set/rec_a"]["text"]       # unencoded '/'
    assert "ds_clean" not in R["#/episode/raw_set/rec_a/0"]["text"] and "rec_a" in R["#/episode/raw_set/rec_a/0"]["text"]
    css = (STATIC / "style.css").read_text()
    assert "overflow-wrap: break-word" in css and "table.data td { white-space: normal; max-width: 34rem; }" in css          # long ids wrap
    html = (STATIC / "index.html").read_text()
    assert 'rel="icon"' in html and 'id="viewer-close"' in html and 'id="global-stop"' in html and "Not an emergency stop" in html


def test_confirmation_steps_show_each_steps_own_values_with_the_right_labels(smoke):
    st = smoke["robot"]["states"]
    t1, t2, t3 = (st[n]["text"] for n in ("awaiting_confirm", "approach_wait", "replay_wait"))
    # step 1: live / start pose, per-joint difference, approach needed?, replay duration (49 s) - and NO approach duration
    assert "Approach neededyes: the arm first moves to the start pose" in t1 and "Replay duration (after the approach)49 s" in t1 and "Difference per joint (deg)0.0, 0.0, 0.0, 0.0, 0.0, 3.0" in t1
    assert "Approach duration" not in t1 and "Live pose (deg)1.0, 2.0" in t1 and "Start pose (deg)1.0, 2.0" in t1
    # step 2: approach duration (15.7 s), peak velocity, max joint travel, per-joint difference (not "-")
    assert "Approach duration16 s" in t2 and "Peak velocity0.250 rad/s" in t2 and "Max joint travel41.5 deg" in t2 and "Difference per joint (deg)0.0, 0.0, 0.0, 0.0, 0.0, 3.0" in t2
    assert "Replay duration" not in t2 and "Difference per joint (deg)-" not in t2
    # step 3: replay duration (49 s, NOT labelled approach), remaining distance to the start pose
    assert "Replay duration49 s" in t3 and "Remaining distance to the start pose0.12 deg" in t3 and "Approach duration" not in t3
    # what is replayed, in every step
    for t in (t1, t2, t3):
        assert "Replayingdataset mocap_x episode 2, signal action, right arm, 2 s to 20 s, speed 0.5" in t


def test_plan_summary_names_source_signal_arm_slice_and_speed(smoke):
    t = smoke["robot"]["plan"]["text"]
    assert "Replaying" in t and "signal " in t and "arm, " in t and "speed 0.8" in t and "whole recording" in t


def test_connecting_state_and_form_persistence(smoke):
    R = smoke["robot"]
    assert "connecting..." in R["connecting"]["text"] and R["connecting"]["hasReadOnly"] is False and R["connecting"]["hasError"] is False
    assert R["persisted"] == {"speed": "0.4", "start": "3"}
    assert R["speedDefault"] == "1.0" and R["planEnabledByDefault"] is True
    assert "Speed must be a number between 0.05 and 1.0." in R["badSpeed"]["msg"] and R["badSpeed"]["planDisabled"] is True


def test_stack_stop_is_disabled_during_a_job_and_status_line_is_plain(smoke):
    R = smoke["robot"]
    assert R["stopStackActive"]["disabled"] is True and R["stopStackActive"]["hint"] == "stop the replay first"
    assert "Stops the running replay on mock." in R["stopStackActive"]["cap"] and "Not an emergency stop" in R["stopStackActive"]["cap"]
    assert R["stopStackIdle"]["disabled"] is False and "ROS available" in R["stopStackIdle"]["statusLine"] and "Mock stack" not in R["stopStackIdle"]["statusLine"]
    assert "Mock stackrunning" in R["stopStackIdle"]["mockRow"] and R["stopStackIdle"]["rowInStatus"] is False        # the state is in the shared row, not in the Replay tab's status
    assert "Mock stacknot running" in R["noStack"] and "ROS is not available in the server's environment" in R["rosLine"]
    assert "Mock stackstarting" in R["startingLine"] and "Mock stackexited (code 1)" in R["exitedLine"]


def test_header_badge_shows_the_robot_job_and_stop_names_what_it_stops(smoke):
    b = smoke["robot"]["headerBadge"]
    assert b["text"] == "Replay on mock: approaching 12/16 s" and b["href"] == "#/robot"
    assert "Stops the running replay on mock." in b["cap"]


def test_runs_list_shows_replays_without_a_model(smoke):
    t = smoke["routes"]["#/runs"]["text"]
    assert "replay of run 20261110_100000" in t and "source run's model" not in t and "The source run's model: runA-10k" in smoke["routes"]["#/runs"]["titles"] and "replay on mock" in t and "dataset ds_clean episode 1 (action)" in t
    assert "real_right_3flaps (guess)" not in t


import re as _re

_BAD = _re.compile(r"undefined|NaN|\bnull\b|\[object")


def test_no_page_ever_prints_undefined_nan_null_or_object(smoke):
    texts = {h: r["text"] for h, r in smoke["routes"].items()}
    texts.update({"robot:" + n: r["text"] for n, r in smoke["robot"]["states"].items()})
    for k in ("realSelected", "plan", "refused", "step1", "liveText", "armsStopped", "armsStale", "armsFresh", "replayRecordPlan", "step1NoEstimate", "noStack", "rosLine"):
        v = smoke["robot"][k]
        texts["robot:" + k] = v["text"] if isinstance(v, dict) else v
    assert len(texts) > 60
    for name, t in texts.items():
        m = _BAD.search(t)
        assert m is None, (name, t[max(0, m.start() - 60):m.end() + 40])


def test_sparse_replay_records_render_with_dashes_not_undefined(smoke):
    for rid in ("replay_old", "replay_bare", "replay_nan"):
        r = smoke["routes"]["#/run/" + rid]
        assert r["failed"] is False and r["newErrors"] == [] and _BAD.search(r["text"]) is None, rid
    assert "Duration49 s" in smoke["routes"]["#/run/replay_old"]["text"] or "49 s" in smoke["routes"]["#/run/replay_old"]["text"]


def test_stopped_job_panel_shows_planned_vs_executed_and_no_final_error(smoke):
    t = smoke["robot"]["states"]["finished_stopped"]["text"]
    assert "ran 20 s of 49 s planned (stopped)" in t and "worst tracking error 0.21 deg over the executed part" in t
    assert "final error" not in t and "Replay49.0 s" not in t and "Replay49 s" not in t
    c = smoke["robot"]["states"]["finished_completed"]["text"]
    assert "final error 0.20 deg" in c and "ran " not in c.split("Replay", 1)[-1][:40]


def test_stale_arms_are_greyed_with_unknown_action_server(smoke):
    R = smoke["robot"]
    assert "stale (3.2 s)" in R["armsStopped"] and "unknown" in R["armsStopped"] and "available" not in R["armsStopped"].split("Arms", 1)[-1]
    assert "stale (7.5 s)" in R["armsStale"] and "unknown" in R["armsStale"]
    assert "stale" not in R["armsFresh"] and "40 ms" in R["armsFresh"] and "available" in R["armsFresh"].split("Arms", 1)[-1]


def test_page_id_comes_from_the_server_and_is_never_stored(smoke):
    assert smoke["storedPageId"] is None and "vla_hub_page_id" not in smoke["storeKeys"]
    assert all(i.startswith("issued-") for i in smoke["pageIds"] if i), smoke["pageIds"]          # only ids the (stub) server issued
    assert "issued-1" in smoke["pageIds"] and "issued-2" in smoke["pageIds"]                      # a "reload" got a second id
    assert [p for p in smoke["posts"] if p["path"] == "/api/robot/page"]


def test_replay_record_source_and_approach_first_line(smoke):
    R = smoke["robot"]
    t = R["replayRecordPlan"]
    assert "replay record replay_1 (original source: dataset ds_clean episode 1)" in t and "signal measured" in t and "run (" not in t
    assert "Approach firstabout 16 s, before the replay starts" in smoke["robot"]["states"]["awaiting_confirm"]["text"]
    assert "Approach firstThe approach duration is shown in the next step." in R["step1NoEstimate"]


def test_finished_robot_job_drops_the_pages_cached_lists(smoke):
    R = smoke["robot"]
    assert R["refreshOnFinish"]["runsFetches"] >= 1 and R["refreshOnFinish"]["overviewFetches"] >= 1 and R["noRefreshTwice"] is True


def test_pending_confirmation_shows_a_countdown_and_a_timeout_is_worded_as_such(smoke):
    st = smoke["robot"]["states"]
    assert "This confirmation expires in 9:32." in st["awaiting_confirm"]["text"]
    assert "confirmation not answered within 10 min at step 2 (Start approach): nothing was sent" in st["finished_timeout"]["text"]
    assert "aborted by the operator" not in st["finished_timeout"]["text"]
    rec = smoke["routes"]["#/run/replay_timeout"]["text"]
    assert "confirmation not answered within 10 min at step 2 (Start approach): nothing was sent" in rec and "aborted by the operator at step" not in rec
    assert "confirmation not answered within 10 min at step 2" in smoke["routes"]["#/runs"]["text"]


# ------------------------------------------------------------------------------------------------ real target (phase 4)
ESTOP = "STOP NOT CONFIRMED. If the arm moves, press the E-STOP."
STOP_CAP = "Software stop: cancels the motion this page started. It is not an emergency stop. Keep a hand on the E-STOP."


def test_real_banner_header_marker_and_plan_only_text_for_a_real_target(smoke):
    r = smoke["robot"]["realSelected"]                                  # the old shape: real, allow_motion false
    assert "motion is off in config/targets.yaml" in r["planOnlyLine"] and r["bannerHidden"] is True
    cf = smoke["robot"]["real"]["checksFail"]
    assert cf["bannerHidden"] is False and "REAL ROBOT" in cf["banner"] and "Real motion is off" in cf["banner"]
    assert smoke["robot"]["real"]["enabled"]["banner"].startswith("REAL ROBOT - MOTION IS ENABLED")
    assert "strong" in smoke["robot"]["real"]["enabled"]["bannerClass"] and smoke["robot"]["real"]["enabled"]["badge"] == "REAL ROBOT - ENABLED"
    assert cf["badgeHidden"] is False and cf["badge"] == "REAL ROBOT"
    assert "REAL ROBOT - THE ARM IS MOVING" in smoke["robot"]["real"]["step1"]["text"]


def test_real_target_speed_default_and_limit(smoke):
    cf = smoke["robot"]["real"]["checksFail"]
    assert cf["speed"] == "0.2" and cf["speedMax"] == "0.3"


def test_hold_to_enable_is_disabled_until_every_check_is_ok_and_the_page_controls(smoke):
    R = smoke["robot"]["real"]
    cf = R["checksFail"]
    assert cf["enableDisabled"] is True and "every check must be OK" in cf["hint"] and R["holdWhileChecksFail"] == 0
    assert "NOT OK  collision service: no answer" in cf["panel"] and "OK      hardware: Igus/Rebel active" in cf["panel"] and "Guard: running and healthy" in cf["panel"]
    assert "Start the motion guard." in cf["panel"] and "left arm of the cell" in cf["panel"]
    assert R["ready"]["enableDisabled"] is False
    assert R["earlyReleaseEnable"] == 0                                                    # 1.5 s hold: letting go early sends nothing
    assert R["enablePost"] == {"action": "enable_real", "target": "real", "arm": "arm_left"}
    assert R["readonly"]["enableDisabled"] is True and "take control" in R["readonly"]["hint"]


def test_enabled_state_shows_countdown_disable_and_the_last_switch_off_reason(smoke):
    R = smoke["robot"]["real"]
    assert "Real motion is ENABLED for arm_left" in R["enabled"]["panel"] and "Switches off by itself in 9:51." in R["enabled"]["panel"]
    assert R["enabled"]["hasDisable"] is True and R["enabled"]["hasEnable"] is False and R["disablePost"] == [{"action": "disable_real"}]
    assert "Last switch-off: never enabled" in R["checksFail"]["panel"]


def test_start_and_confirm_send_the_enable_epoch_only_for_real(smoke):
    R = smoke["robot"]["real"]
    assert R["startReady"]["disabled"] is False
    (sp,) = [b for b in R["startPost"] if b.get("action") == "start"]
    assert sp["epoch"] == 7 and sp["spec"]["target"] == "real" and sp["spec"]["speed"] == 0.2 and sp["spec"]["arm"] == "arm_left"
    assert R["confirmPost"] == [{"action": "confirm", "step": "confirm", "nonce": "r1", "epoch": 7}]
    assert R["approachPost"] == [{"action": "confirm", "step": "approach", "nonce": "r2", "epoch": 7}]
    assert "epoch" not in smoke["robot"]["confirm1"][0] and "epoch" not in smoke["robot"]["hold2"][0]           # mock unchanged
    assert not [p for p in smoke["posts"] if p["path"] == "/api/robot/action" and p["body"].get("action") == "start" and p["body"]["spec"]["target"] == "mock" and "epoch" in p["body"]]


def test_a_failed_path_check_cannot_be_started_and_the_numbers_are_shown(smoke):
    R = smoke["robot"]["real"]
    assert "Path check: NOT OK" in R["pathBad"]["plan"] and "joint3 45.5 (over the limit)" in R["pathBad"]["plan"] and "limit 30.0 deg" in R["pathBad"]["plan"]
    assert "tool would hit the table" in R["pathBad"]["plan"] and R["pathBad"]["startDisabled"] is True and "path check" in R["pathBad"]["hint"]
    assert "Path check: OK" in R["pathOk"]["plan"] and R["pathOk"]["startDisabled"] is False
    assert "Path check: OK" in R["step1"]["text"]


def test_confirm_buttons_disappear_when_the_enable_drops_and_the_reason_is_shown(smoke):
    d = smoke["robot"]["real"]["dropped"]
    assert d["hasHold"] is False and d["hasConfirm"] is False and d["hasAbort"] is True
    assert "Real motion is no longer enabled: guard lost its lease" in d["text"] and "Nothing will be sent" in d["text"]


def test_stop_not_confirmed_block_for_a_real_stop_and_the_verified_wording(smoke):
    R = smoke["robot"]["real"]
    assert R["unverified"]["hasBlock"] is True and ESTOP in R["unverified"]["text"] and "estop-block" in R["unverified"]["blockClass"]
    assert R["notCancelled"]["hasBlock"] is True
    assert R["verified"]["hasBlock"] is False and "Standstill verified after 0.8 s, travel after stop 1.2 deg." in R["verified"]["text"] and "0.90 deg" in R["verified"]["text"]
    assert R["completedReal"]["hasBlock"] is False and "Standstill" not in R["completedReal"]["text"]
    assert ESTOP in R["unresolved"]["text"] and "never seen" in R["unresolved"]["text"] and R["unresolved"]["enableDisabled"] is True


def test_software_stop_on_a_real_target_has_the_fixed_caption(smoke):
    R = smoke["robot"]["real"]
    assert R["step1"]["cap"] == STOP_CAP and R["movingCap"] == STOP_CAP
    assert R["header"]["badge"] == "REAL ROBOT - MOVING" and R["header"]["hidden"] is False and R["header"]["cap"] == STOP_CAP


def test_the_page_keeps_polling_after_leaving_while_it_controls_a_real_job(smoke):
    R = smoke["robot"]["real"]
    assert R["keepAlivePolls"] >= 1 and R["keepAliveStopped"] == 0


def test_a_reloaded_page_is_read_only_until_it_takes_control_again(smoke):
    R = smoke["robot"]["real"]
    assert "You control this page" in R["beforeReload"]["ctl"] and R["beforeReload"]["id"].startswith("issued-")
    a = R["afterReload"]
    assert a["id"].startswith("issued-") and a["id"] != R["beforeReload"]["id"]                       # a new id from the server
    assert "Read-only" in a["ctl"] and "This page was reloaded: take control again." in a["ctl"] and a["hint"] is True and a["planDisabled"] is True


# ------------------------------------------------------------------------------------------------ round 4: UI findings of the browser pass
def test_u1_confirmation_cards_of_a_real_job_show_the_live_path_check_result_and_not_that_there_is_no_check(smoke):
    c = smoke["robot"]["real"]["r4"]["cards"]
    for step in ("confirm", "approach", "replay"):
        t = c[step]["card"]
        assert "NO collision check" not in t and "Path check: not reported" not in t, step                      # the old text claimed both
        assert "Path check: OK" in t and "States checked: 321" in t and "279 states" in t, step     # the await event's result, not the plan placeholder
        assert "Stage approach: OK, 42 states" in t and "Stage replay: OK, 279 states" in t, step
        assert "does not cover the tool tip" in t and "anything missing from the scene" in t, step  # what the check does not cover
        assert "Open loop" in t and "must be where it was" in t, step                               # the other standing warnings stay
        assert c[step]["pcId"] is True and c[step]["hasMissing"] is False, step


def test_u1_a_real_job_without_a_reported_path_check_says_so_and_never_claims_there_is_no_check(smoke):
    n = smoke["robot"]["real"]["r4"]["noPc"]
    assert n["hasMissing"] is True and "did not report a path check result" in n["card"]
    assert "NO collision check" not in n["card"]


def test_u1_no_collision_check_sentence_only_for_a_target_without_a_check(smoke):
    r4 = smoke["robot"]["real"]["r4"]
    assert "NO collision check" in r4["mockWithoutCheck"]["card"]                                    # a target without a collision_check block
    assert "NO collision check" not in r4["mockWithCheck"]["card"] and "Path check: OK" in r4["mockWithCheck"]["card"]


def test_u1_the_plan_card_shows_the_placeholder_as_not_run_yet(smoke):
    t = smoke["robot"]["real"]["r4"]["planPlaceholder"]
    assert "Path check: not run yet (it runs against the live robot when the job starts)" in t and "Path check: not reported" not in t
    assert "checked against the live robot when the job starts" in t


def test_u2_u3_status_chip_and_heading_pill_follow_the_real_state(smoke):
    ch = smoke["robot"]["real"]["r4"]["chips"]
    assert "Real robot: motion possible after enabling" in ch["ready"]["status"] and "planning only" not in ch["ready"]["status"]
    assert "real motion needs enabling" in ch["ready"]["pill"] and ch["ready"]["banner"].startswith("REAL ROBOT") and "MOTION IS ENABLED" not in ch["ready"]["banner"]
    assert "Real robot: real motion ENABLED for arm_left" in ch["enabled"]["status"] and "planning only" not in ch["enabled"]["status"]
    assert "real motion ENABLED for arm_left" in ch["enabled"]["pill"] and "needs enabling" not in ch["enabled"]["pill"]
    assert "MOTION IS ENABLED" in ch["enabled"]["banner"]
    for k in ("await_live_pc", "moving"):                                                           # a job is active: banner and pill both say moving
        assert "THE ARM IS MOVING OR ABOUT TO MOVE" in ch[k]["banner"] and "REAL ROBOT MOVING" in ch[k]["pill"] and "needs enabling" not in ch[k]["pill"], k
    assert "needs enabling" in ch["finished_completed_real"]["pill"] or "ENABLED" not in ch["finished_completed_real"]["pill"]
    # the same page, polled: switching the enable on and off changes chip, pill and banner together
    assert "ENABLED" in ch["liveSwitch"]["status"] and "ENABLED" in ch["liveSwitch"]["pill"] and "MOTION IS ENABLED" in ch["liveSwitch"]["banner"]
    assert "motion possible after enabling" in ch["liveSwitchOff"]["status"] and "needs enabling" in ch["liveSwitchOff"]["pill"] and "MOTION IS ENABLED" not in ch["liveSwitchOff"]["banner"]
    # a real target the config forbids to move: no chip (the one line of the Replay tab says it)
    assert "planning only" not in smoke["robot"]["realSelected"]["text"]


def test_u4_a_refused_stack_start_and_stop_shows_its_message_and_keeps_it_across_polls(smoke):
    r4 = smoke["robot"]["real"]["r4"]
    assert "Stack not started: ROS domain 143 is not free" in r4["stackStart"] and "/vla_hub_guard" in r4["stackStart"]
    assert r4["stackStartAfterPoll"] == r4["stackStart"]                                            # the status block is rebuilt by a poll: the message survives
    assert r4["stackMsgOtherState"] == r4["stackStart"]
    assert "Stack not stopped: the stack is not owned by this hub" in r4["stackStop"]
    assert r4["stackStopOk"] == ""                                                                  # a successful stop shows nothing stale


def test_u5_the_awaited_confirmation_is_scrolled_into_view_once_per_question_and_the_requirements_fold(smoke):
    r4 = smoke["robot"]["real"]["r4"]
    assert r4["scrollFirst"] == 1 and r4["scrollSameNonce"] == 1                                    # polls with the same question do not scroll again
    assert r4["scrollNextStep"] == 2                                                                # the next step is a new question
    assert r4["reqIdle"] == {"open": True, "hasList": True}
    assert r4["reqActive"]["open"] is False and r4["reqActive"]["hasList"] is True                  # folded, every text kept
    assert "collapsed while a job is active" in r4["reqActive"]["summary"]


def test_d1_a_downgrade_of_the_result_is_rendered(smoke):
    r4 = smoke["robot"]["real"]["r4"]
    assert r4["resultBefore"].startswith("completed") and r4["resultAfter"].startswith("failed")
    assert "the arm was not confirmed still" in r4["resultAfter"]


# ------------------------------------------------------------------------------------------------ 2026-11-13: flow, side menu, one stop
def test_shell_has_side_menu_top_bar_crumb_and_no_bottom_status_bar(smoke):
    html = (STATIC / "index.html").read_text()
    assert "<aside" in html and 'id="nav"' in html and 'id="chips"' in html and 'id="crumb"' in html and "<footer" not in html
    assert html.index('<aside') < html.index('id="chips"') < html.index('<header') < html.index('id="global-stop"') < html.index('id="view"')   # chips live in the menu, stop in the top bar
    assert html.count('id="global-stop"') == 1
    css = (STATIC / "style.css").read_text()
    assert "inset 2px 0 0 var(--accent-bar)" in css and "--accent-bar: #4676ff" in css and "max-width: 1099px" in css and "grid-template-columns: 4.55rem" in css
    assert smoke["shell"]["crumbInitial"] == "Datasets" and smoke["shell"]["navActive"] == ["Datasets"]


def test_colours_are_the_rerun_greys_with_no_blue_left(smoke):
    css = (STATIC / "style.css").read_text()
    for want in ("--bg: #0d0d0d", "--surface: #171717", "--topbar: #212121", "--surface-2: #272626", "--surface-3: #2c2b2b", "--border: #343333", "--border-strong: #4a4949",
                 "--text: #dedede", "--text-strong: #ffffff", "--text-2: #b4b1b1", "--text-3: #a09d9d", "--accent: #7a95ff", "--accent-hover: #a2b2ff", "--accent-fill: #186add",
                 "--accent-soft: #001b53", "--accent-soft-fg: #a2b2ff"):
        assert want in css, want
    for old in ("#0d0f12", "#14171c", "#1a1e25", "#222730", "#272c35", "#39404c", "#e7eaee", "#a4acb8", "#858e9b", "#1f242c", "rgba(13, 15, 18"):
        assert old not in css, old
    assert "--danger-fill: #d1242f" in css and "--hazard-a: #f2cc0c" in css and "--series-3: #4d9fff" in css      # state colours, stop and chart series unchanged
    plot = (STATIC / "plot.js").read_text()
    assert "VH.tok(" in plot and "#a4acb8" not in plot


def test_tertiary_text_has_4_5_to_1_on_the_card_colour():
    def lum(h):
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
        f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4     # noqa: E731
        return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)
    a, b = lum("#a09d9d"), lum("#171717")
    assert (a + 0.05) / (b + 0.05) >= 4.5


def test_the_job_card_has_no_software_stop_and_the_top_bar_stop_is_the_only_one(smoke):
    C = smoke["robot"]["oneStop"]
    for st, v in C["jobCard"].items():
        assert v["hasCard"] is True and v["stopButtons"] == 0 and v["robotStopIds"] == 0, st
    assert "robot-stop" not in (STATIC / "robot.js").read_text() and "stopButton" not in (STATIC / "robot.js").read_text()
    assert smoke["robot"]["stopPost"] == ["/api/robot/stop"]                               # the top-bar button sends it


def test_the_top_bar_stop_is_visible_with_its_caption_as_soon_as_the_robot_page_sees_a_job(smoke):
    C = smoke["robot"]["oneStop"]
    assert C["hiddenBefore"] is True
    f = C["firstSight"]
    assert f["hidden"] is False and f["jobsPolled"] == 0                                    # visible before any jobs poll
    assert "Stops the running replay on mock." in f["cap"] and "Not an emergency stop" in f["cap"] and f["soonCalls"] >= 1      # pollJobsSoon was asked for
    a = C["afterIdlePoll"]
    assert a["jobsPolled"] >= 1 and a["hidden"] is False and a["cap"] == f["cap"]            # a jobs poll that says "idle" does not hide it while the page reports a job
    assert C["afterEnd"] is True                                                            # the page sees the job end: the stop goes away
    assert "Stops the running replay on mock." in C["mockReplaying"]


def test_a_real_job_shows_the_stop_with_the_estop_caption_at_first_sight(smoke):
    R = smoke["robot"]["real"]
    assert R["stopHiddenBeforeMoving"] is True
    f = R["firstSightReal"]
    assert f["hidden"] is False and f["cap"] == STOP_CAP and "Keep a hand on the E-STOP." in f["cap"]
    assert f["badgeHidden"] is False and f["badge"] == "REAL ROBOT - MOVING"


def test_datasets_list_has_a_models_column(smoke):
    D = smoke["dataset"]
    assert "Models" in D["listHeaders"] and "Trained models" in D["listHeaders"]
    assert "3" in D["listModelsCells"]                                                      # ds_clean has 3 linked models


def test_dataset_page_header_cards_and_default_statistics(smoke):
    D = smoke["dataset"]
    assert D["crumb"] == "Datasets/ds_clean" and D["navActive"] == ["Datasets"]
    assert "episodes" in D["facts"] and "cameras" in D["facts"] and "fps" in D["facts"] and "arm" in D["facts"] and "undefined" not in D["facts"]
    ids = [c["id"] for c in D["cards"]]
    assert ids == ["modelX", "runA-10k", "runB-10k"]                                         # used_by_models, in order
    for c in D["cards"]:
        assert c["run"] == ["#/robot?model=" + c["id"]] and c["link"] == ["#/model/" + c["id"]], c["id"]
        assert "Set up run" in c["text"] and "Statistics" in c["text"] and "run" in c["text"], c["id"]
    byid = {c["id"]: c for c in D["cards"]}
    assert "TurboVLA" in byid["runA-10k"]["text"] and "GR00T" in byid["modelX"]["text"]
    assert "link guessed" in byid["runA-10k"]["text"] or "link guessed" in byid["runB-10k"]["text"]                 # auto links are flagged by a small chip (the sentence is its title)
    assert "guessed automatically" not in byid["runA-10k"]["text"] and "guessed automatically" not in byid["runB-10k"]["text"]
    assert "1 run" in byid["runA-10k"]["text"] and "2 runs" in byid["modelX"]["text"]
    assert "never run" in byid["runB-10k"]["text"] or "0 run" in byid["runB-10k"]["text"]
    # E4: the statistics are closed by default (mounted, hidden); the first model's statistics wait behind its Statistics button, no card is "selected" yet
    assert D["defaultLabel"] == "modelX: statistics and runs" and D["statsDefault"]["hidden"] is True and D["statsDefault"]["anySel"] is False and set(D["statsDefault"]["pressed"]) == {"false"}
    assert D["regions"]["cardsInRail"] and D["regions"]["statsAboveBody"] and D["regions"]["metaAfter"]        # cards in the rail, the statistics above the two columns, the metadata after the episodes


def test_selecting_a_model_card_puts_the_selection_in_the_url_and_changes_the_tiles(smoke):
    S = smoke["dataset"]["selA"]
    assert S["label"] == "runA-10k: statistics and runs" and S["url"] == ["#/dataset/ds_clean?model=runA-10k"]
    t = S["tiles"]
    assert "Runs1" in t and "Outcomes" in t and "partial 1" in t and "Tracking error" in t and "0.50 deg" in t and "Inference time" in t and "73 ms" in t and "Offline error" in t
    assert "20261110_100000" in S["rows"] and "replay_2" in S["rows"] and "replay_1" not in S["rows"]       # replay_1 replays a dataset episode, not a run of this model
    assert dict(S["cls"])["runA-10k"] == "mcard sel" and dict(S["cls"])["modelX"] == "mcard"
    assert S["runFetchesBeforeOpen"] == 0                                                    # no run is fetched until its row is opened


def test_a_run_row_opens_in_place_with_trajectory_and_video(smoke):
    D = smoke["dataset"]
    assert "openRowsError" not in D, D.get("openRowsError")                                  # the scenario caught an error while opening rows
    a = D["openInference"]
    assert a["fetched"] == 1 and a["canvases"] >= 1 and a["videos"] == 1 and "Open the full run page" in a["text"]
    b = D["openReplay"]
    assert b["canvases"] >= 1 and b["videos"] == 1 and "Open the full run page" in b["text"] and "Video: head" in b["text"]
    assert D["closedAgain"] == 0


def test_the_selected_model_comes_from_the_url_and_an_unknown_one_falls_back(smoke):
    D = smoke["dataset"]
    assert D["fromUrl"]["label"] == "runA-10k: statistics and runs" and dict(D["fromUrl"]["cls"])["runA-10k"] == "mcard sel" and D["fromUrl"]["hidden"] is False      # ?model= opens that model's statistics
    assert D["badUrl"] == "modelX: statistics and runs"
    assert D["alias"]["crumb"] == "Datasets/ds_clean" and D["alias"]["label"] == "runB-10k: statistics and runs"                     # #/datasets/<id> works too


def test_a_statistic_the_hub_does_not_have_reads_not_recorded_and_never_a_number(smoke):
    a = smoke["dataset"]["alias"]                                                            # runB-10k: no run at all: ONE line, no empty tiles
    assert a["noRuns"] == "No runs on the robot yet" and a["tilesGone"] is True
    t = smoke["dataset"]["tilesModelX"]                                                      # a model with runs: a tile without data reads "not recorded"
    assert "Tracking errornot recorded" in t
    assert "NaN" not in t and "undefined" not in t
    assert "Offline error" in t


def test_a_dataset_without_a_model_says_so_and_how_to_link_one(smoke):
    n = smoke["dataset"]["noModels"]
    assert "No model is linked to this dataset yet" in n["text"] and "Link a model:" in n["text"] and n["cards"] == 0 and n["stats"] is False
    # round 7: the how-to text is now a direct link to every candidate model's page, with the link editor open
    assert n["links"] and all(h.startswith("#/model/") and h.endswith("?link=1") for h in n["links"] if "?" in h) and any(h.endswith("?link=1") for h in n["links"])


def test_robot_page_model_run_card(smoke):
    D = smoke["dataset"]
    c = D["robotCard"]
    assert c["present"] is True and "Inference server" in c["text"] and "runA-10k" in c["text"] and "ds_clean" in c["text"] and "pA, rollout_config_tvA.yaml" in c["text"]
    assert c["loadDisabled"] is False and "Mock robot only" in c["text"] and "Load the model first" in c["text"]
    assert "#/model/runA-10k" in c["links"] and "#/dataset/ds_clean" in c["links"]
    assert D["robotCardOrder"] is True                                                       # above the replay parts
    s = D["robotStrip"]                                                                        # the status strip: who controls, and the three states, each a chip that scrolls to its section
    assert "You control this page" in s["text"] and [i for i, _ in s["chips"]] == ["strip-server", "strip-mock"] and s["chips"][0][1] == "Inference server: not loaded"
    assert s["chips"][1][1] == "Mock stack: running" and s["detailsFold"] is True              # the model facts are in a closed fold
    assert D["robotNoCard"] is True and "No model" in D["robotUnknown"]



def test_robot_card_loads_and_unloads_the_model_server(smoke):
    M = smoke["dataset"]["model"]
    i = M["idle"]
    assert i["state"] == "idle" and i["loadDisabled"] is False and i["unloadHidden"] is True and i["profile"] == "pA" and i["hasStub"] is True
    assert "No model server is loaded." in i["text"] and "Stub policy (no GPU, for mock tests)" in i["text"] and i["hasPolicySection"] is True
    # the posted requests carry a model id, a profile NAME and the stub flag, nothing else
    assert M["stubPost"] == [{"action": "load_model", "model": "runA-10k", "stub": True, "profile": "pA"}]
    assert M["loadPost"] == [{"action": "load_model", "model": "runA-10k", "stub": False, "profile": "pA"}]
    assert M["unloadPost"] == [{"action": "unload_model"}]
    assert M["afterStubClick"]["state"] == "loading" and M["afterStubClick"]["loadDisabled"] is True and M["afterStubClick"]["unloadText"] == "Cancel loading"
    assert M["afterUnload"]["state"] == "idle" and M["afterUnload"]["loadDisabled"] is False and M["afterUnload"]["unloadHidden"] is True
    assert "GPU memory was not checked" in M["actionMsg"]
    # loading: elapsed time and a collapsible log tail that keeps its element (and so its open state) between polls
    assert "1:23 elapsed" in M["loading"]["text"] and M["loading"]["logText"] == "loading weights\nshard 2 of 4" and M["logOpen"] is False
    assert "1:30 elapsed" in M["loading2"]["text"] and M["loading2"]["logText"].endswith("shard 3 of 4") and M["sameLogNode"] is True
    # ready: identity, GPU memory, unload offered, load disabled
    r = M["ready"]
    assert r["state"] == "ready" and "loaded" in r["text"] and "2100 MiB" in r["text"] and "abababababababab..." in r["text"] and "7-13" in r["text"] and "pid 4321" in r["text"]
    assert r["loadDisabled"] is True and r["unloadHidden"] is False and r["unloadText"] == "Unload" and "unload it first" in r["text"]
    assert M["readyNoQuery"] == "ready" and M["readyNoQueryName"] is True                  # card without ?model= while a server is loaded
    assert M["otherModel"]["state"] == "ready" and M["otherModel"]["loadDisabled"] is True and "runA-10k" in M["otherModel"]["text"]
    # failed: reason and log, dismissable, load possible again
    f = M["failed"]
    assert f["state"] == "failed" and "server died during startup" in f["text"] and f["logText"] == "CUDA out of memory" and f["unloadText"] == "Dismiss" and f["loadDisabled"] is False
    # foreign: the terminal command, no unload button, no load
    for k in ("foreign", "foreignNoQuery"):
        x = M[k]
        assert x["state"] == "foreign" and x["code"] == ["systemctl --user stop groot-server"] and x["unloadHidden"] is True and x["loadDisabled"] is True
        assert "was not started by this page" in x["text"]
    assert M["busy"]["unloadDisabled"] is True                                                # a run uses the server (later stage)
    assert M["unknown"]["state"] == "unknown" and "could not be read" in M["unknown"]["text"] and M["unknown"]["loadDisabled"] is True
    # tags: only the model the server holds
    assert M["tagsReady"] == [["modelX", ""], ["runA-10k", "loaded"], ["runB-10k", ""]] and M["modelPageTag"] == "loaded"
    assert M["tagsLoading"] == [["modelX", ""], ["runA-10k", "loading"], ["runB-10k", ""]]


def test_models_list_and_model_page_have_the_run_control(smoke):
    M = smoke["dataset"]["model"]
    ids = ["eefModel", "modelX", "modelY", "modelZ", "runA-10k", "runB-10k", "runC-smoke"]
    # every row of the Models list has Run (link to the Robot page for that model), also models without profile / config
    assert M["listRunHeader"] is True and M["listRun"] == [[i, "#/robot?model=" + i] for i in ids]
    # a badge only on the row of the model whose inference server is loaded: loaded / loading / failed
    assert M["listBadgeReady"] == [["runA-10k", "loaded"]] and M["listBadgeLoading"] == [["runA-10k", "loading"]] and M["listBadgeFailed"] == [["runA-10k", "failed"]]
    # model page: Run in the header (primary), the hint, the badge, the same tiles and runs table as the dataset page
    assert M["pageRun"] == [["runA-10k", "#/robot?model=runA-10k"]] and M["pageRunHead"] == 1
    assert M["pageHint"] == "Inference server, terminal script, mock client."
    assert M["pageBadge"] == [["runA-10k", "loaded"]]
    assert M["pageStats"] == {"label": "runA-10k: statistics and runs", "tiles": True, "table": True, "tileIds": ["st-runs", "st-outcomes", "st-tracking", "st-inference", "st-offline"]}
    assert M["noProfileRun"] == [["modelZ", "#/robot?model=modelZ"]]                      # no inference profile: the button stays
    assert "VH.modelStats" in (STATIC / "datasets.js").read_text() and "VH.modelStats" in (STATIC / "models.js").read_text()
    assert "function statTiles" not in (STATIC / "datasets.js").read_text() and "function statTiles" in (STATIC / "common.js").read_text()      # shared, not copied


# ---------------------------------------------------------------------------------------------- readability pass (stylesheet)
def _css():
    return (STATIC / "style.css").read_text()


def _lum(h):
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4     # noqa: E731
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _ratio(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _blend(fg, alpha, bg):
    f = [int(fg.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    b = [int(bg.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
    return "#%02x%02x%02x" % tuple(round(alpha * x + (1 - alpha) * y) for x, y in zip(f, b))


def _tokens():
    import re
    found = re.findall(r"--([a-z0-9-]+):\s*#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})\b", _css().split(":root {")[1].split("}")[0])
    return {k: "#" + (v if len(v) == 6 else "".join(c * 2 for c in v)) for k, v in found}


def contrast_table():
    """(text token, background name, ratio, minimum) for every pair that is really used."""
    t = _tokens()
    plain = {"bg": t["bg"], "surface": t["surface"], "topbar": t["topbar"], "surface-2": t["surface-2"], "surface-3": t["surface-3"], "zebra": t["zebra"]}
    rows = []
    for name, need in (("text", 7.0), ("text-strong", 7.0)):
        for bn, bc in plain.items():
            rows.append((name, bn, _ratio(t[name], bc), need))
    for name in ("text-2", "text-3", "accent", "accent-hover"):
        for bn, bc in plain.items():
            rows.append((name, bn, _ratio(t[name], bc), 4.5))
    for st in ("ok", "warn", "bad"):                       # state text on its own soft background, over a card and over a raised surface
        soft = {"ok": (t["ok"], .13), "warn": (t["warn"], .14), "bad": (t["bad"], .14)}[st]
        for bn in ("surface", "surface-2"):
            rows.append((st + "-fg", st + "-soft/" + bn, _ratio(t[st + "-fg"], _blend(soft[0], soft[1], t[bn])), 4.5))
        rows.append((st + "-fg", "surface", _ratio(t[st + "-fg"], t["surface"]), 4.5))
    rows.append(("accent-soft-fg", "accent-soft", _ratio(t["accent-soft-fg"], t["accent-soft"]), 4.5))
    rows.append(("accent", "accent-soft", _ratio(t["accent"], t["accent-soft"]), 4.5))
    for st in ("text-2", "text-3"):
        for bn in ("ok", "warn", "bad"):
            rows.append((st, bn + "-soft/surface", _ratio(t[st], _blend(t[bn], .14, t["surface"])), 4.5))
    for fill in ("accent-fill", "danger-fill", "go-fill"):
        rows.append(("on-fill", fill, _ratio(t["on-fill"], t[fill]), 4.5))
    rows.append(("danger-edge", "surface-2", _ratio(t["danger-edge"], t["surface-2"]), 4.5))
    return rows


def test_text_contrast_main_7_to_1_everything_else_4_5_to_1():
    bad = [(a, b, round(r, 2), need) for a, b, r, need in contrast_table() if r < need]
    assert not bad, bad
    t = _tokens()
    assert (t["text"], t["text-2"], t["text-3"], t["border"]) == ("#dedede", "#b4b1b1", "#a09d9d", "#343333")


def test_no_font_below_12px_and_the_base_sizes():
    import re
    css = _css()
    assert "font-size: calc(clamp(15px, 11px + 0.3125vw, 19px) * var(--text-scale, 1));" in css and re.search(r"line-height: 1\.5;", css.split("html {")[1].split("}")[0])
    assert not re.findall(r"font-size:\s*[0-9.]+px", css) and not re.findall(r"font:\s*(?:[0-9]+\s+)?[0-9.]+px/", css.split("html {")[1])     # every size is in rem (only the root clamp uses px)
    sizes = [(m.group(0), float(m.group(1)) * 15) for m in re.finditer(r"font-size:\s*([0-9.]+)rem", css)]
    sizes += [(m.group(0), float(m.group(1)) * 15) for m in re.finditer(r"font:\s*(?:[0-9]+\s+)?([0-9.]+)rem/", css)]
    low = [s for s in sizes if s[1] < 12]
    assert not low, low
    zero = [m.group(0) for m in re.finditer(r"[^{};]*\{[^}]*font-size:\s*0[;\s}][^}]*\}", css)]
    assert all(".chips .chip" in z for z in zero), zero            # the only text hidden with font-size 0: the status chips of the icon rail
    assert "font-size: 1.6rem" in css.split("h1 {")[1].split("}")[0]
    assert "font: 600 1.5rem" in css and "font-size: 0.85rem; font-weight: 600; text-transform: uppercase" in css


def test_tables_have_a_header_fill_zebra_wrapping_ids_and_36px_rows():
    css = _css()
    assert "tbody tr:nth-child(even) td { background: var(--zebra); }" in css and "tbody tr:hover td { background: var(--surface-3); }" in css
    assert "table.data th { color: var(--text-2); font-size: 0.85rem;" in css and "background: var(--surface-2); border-bottom: 2px solid" in css
    assert "padding: 0.55rem 0.65rem" in css and "text-overflow" not in css.split("/* tables")[1].split("/* number colouring")[0]
    assert "table.data td.num, table.data th.num { text-align: right; font-variant-numeric: tabular-nums; }" in css
    assert not any("opacity: .55; }" in l and "dim" in l for l in css.splitlines())         # variant rows keep readable text


def test_robot_card_runs_the_loaded_model_on_the_mock_robot(smoke):
    P = smoke["dataset"]["policy"]
    n = P["notReady"]
    assert n["formHidden"] is True and n["startDisabled"] is True and "Load the model first" in n["text"] and "Mock robot only; the cameras replay a recorded episode" in n["text"]
    assert "Mock robot only in this version" in " ".join(n["helps"]) and "played-back episode of a dataset" in " ".join(n["helps"]) and "not live cameras" in " ".join(n["helps"])          # the long text is in the (?) tooltip
    r = P["ready"]                                                    # the loaded server is for this model, this page controls, the stack is up
    assert r["formHidden"] is False and r["startDisabled"] is False and r["mode"] == "observe" and r["configs"] == ["rollout_config_tvA.yaml"]
    assert r["dataset"] == "ds_clean" and r["episode"] == "0" and r["time"] == "60"
    assert 'Instruction: "open the flap"' in r["instruction"] and any("not editable" in x for x in r["helps"])
    assert "Limits that apply" in r["limits"] and "time limit: 60 s (hard cap 180 s)" in r["limits"] and "envelope" in r["limits"] and "Observe sends nothing" in r["hint"]
    # the request carries ids only: model, config name, mode, target, arm, dataset episode, time limit
    assert P["observePost"] == [{"action": "start_policy", "spec": {"model_id": "runA-10k", "rollout_config": "rollout_config_tvA.yaml", "mode": "observe", "target": "mock",
                                                                    "arm": "arm_right", "dataset_id": "ds_clean", "episode": 0, "time_limit_s": 60}}]
    assert P["executePost"][0]["spec"]["mode"] == "execute" and P["executePost"][0]["spec"]["episode"] == 1 and P["executePost"][0]["spec"]["time_limit_s"] == 30
    assert {"model_id": "runA-10k", "rollout_config": "rollout_config_tvA.yaml", "mode": "execute", "time_limit_s": 30} in P["limitsPosts"]
    assert P["badTime"]["startDisabled"] is True and "between 1 and 180" in P["badTime"]["hint"]
    assert "Not started: the loaded server is for model other" in P["refused"]["msg"]
    for k, why in (("readonly", "Read-only page"), ("noStack", "mock stack is not up"), ("jobRunning", "A job is running"), ("rosDown", "ROS is not available")):
        assert P[k]["startDisabled"] is True and why in P[k]["hint"], (k, P[k]["hint"])
    assert P["otherModel"]["startDisabled"] is True and P["otherModel"]["formHidden"] is True and "another model" in P["otherModel"]["hint"]


def test_policy_job_panels_render_without_errors_and_say_mock(smoke):
    S = smoke["robot"]["states"]
    for k in [k for k in S if k.startswith("policy_")]:
        assert S[k]["newErrors"] == [] and S[k]["evil"] == [], k
    c = S["policy_confirm"]["text"]
    assert "Model run (mock)" in c and "EXECUTE (the mock arm moves)" in c and "ds_clean episode 0 (played back; the frame follows the arm's position)" in c and "Step 1 Confirm" in c
    assert "Mock robot only in this version" in c and "played-back episode of a dataset" in c and "The Software stop" in c and "Replaying" not in c.split("Model run (mock)")[1]
    assert S["policy_confirm"]["hasStep"] == ["step-confirm"] and ["Confirm", False] in S["policy_confirm"]["buttons"]
    w = S["policy_replay_wait"]["text"]
    assert "Step 3 Start model run" in w and "nothing is sent" in w and "observe mode never moves" not in w.split("Step 3")[1]
    o = S["policy_observe_live"]["text"]
    assert "Model run (mock, observe): 12.3 s of 60 s limit" in o and "Segments that would be sent" in o and "Observe mode: nothing is commanded" in o and S["policy_observe_live"]["canvases"] == 0
    e = S["policy_execute_live"]["text"]
    assert "Model run (mock, execute): 12.3 s of 60 s limit" in e and "Segments sent / dropped13 / 1" in e and "Inference (last)83 ms" in e and "Tracking error now0.25 deg" in e
    assert "Last hold reasoncamera head stale (0.59 s)" in e and S["policy_execute_live"]["canvases"] == 1
    assert "Holding: camera head frozen" in S["policy_holding"]["text"] and "3.2 s in a row" in S["policy_holding"]["text"]
    f = S["policy_finished"]["text"]
    assert "How it endedended by the time limit (ended: time limit 60 s)" in f and "Queries / segments sent / dropped / holds44 / 42 / 2 / 2" in f
    assert "median 83 ms, p95 140 ms, max 160 ms; server median 61 ms" in f and "RMS 0.40 deg, worst 1.50 deg" in f and "12.5 deg (limit 60 deg)" in f
    assert "observation too old 0.0 s" in f and "Did the task work?" in f and "played-back episode 0 of ds_clean" in f and "Back to the dataset" in f
    assert [b for b in S["policy_finished"]["buttons"] if b[0] in ("Success", "Partial", "Fail")] == [["Success", False], ["Partial", False], ["Fail", False]]
    st = S["policy_finished_stub_observe"]["text"]
    assert "stub server: not counted in the model statistics" in st and "not applicable (observe: nothing was sent)" in st and "observe" in st


def test_policy_stop_standstill_header_and_observe_steps(smoke):
    S = smoke["robot"]["states"]
    ok = S["policy_finished_stopped_ok"]
    assert ok["newErrors"] == [] and "Standstill verified after 0.6 s, travel after stop 0.1 deg." in ok["text"] and "STOP NOT CONFIRMED" not in ok["text"]
    bad = S["policy_finished_stopped_unverified"]
    assert bad["newErrors"] == [] and "STOP NOT CONFIRMED. If the arm moves, press the E-STOP." in bad["text"] and "Standstill verified" not in bad["text"]
    assert "Standstill verified" not in S["policy_finished"]["text"]                      # a run that ended by itself has no stop to verify
    # top bar: a model run says so, a replay keeps its texts
    assert smoke["robot"]["headerPolicy"]["text"].startswith("Model run on mock: running 12/60 s") and "Replay" not in smoke["robot"]["headerPolicy"]["text"]
    assert smoke["robot"]["headerPolicy"]["cap"].startswith("Stops the running model run on mock.")
    assert S["policy_execute_live"]["cap"].startswith("Stops the running model run on mock.") and S["approaching"]["cap"].startswith("Stops the running replay on")
    assert smoke["robot"]["headerBadge"]["text"].startswith("Replay on mock: approaching") and smoke["robot"]["headerBadge"]["cap"].startswith("Stops the running replay on")
    # observe never moves the arm: its step bar has no approach step and says nothing about one
    ob = S["policy_confirm_observe"]
    assert ob["stepChips"] == ["1 Confirm", "2 Start model run"] and "approach needed" not in ob["text"].lower()
    assert S["policy_confirm"]["stepChips"] == ["1 Confirm", "2 Start approach", "3 Start model run"]


def test_policy_run_pages_and_list_use_the_new_status_words_and_show_the_standstill(smoke):
    R = smoke["routes"]
    ok = R["#/run/20261113_120000_policy_mock"]["text"]
    assert "stopped" in ok and "Standstill verified after 0.6 s, travel after stop 0.1 deg." in ok and "STOP NOT CONFIRMED" not in ok and "After the stop" in ok
    bad = R["#/run/20261113_120100_policy_mock"]["text"]
    assert "STOP NOT CONFIRMED. If the arm moves, press the E-STOP." in bad and "Standstill verified" not in bad
    ref = R["#/run/20261113_120200_policy_mock"]["text"]
    assert "refused" in ref and "completed" not in ref.split("Model run")[0] and "After the stop" not in ref and "Tracking errornot recorded" in ref
    obs = R["#/run/20261113_120300_policy_mock"]["text"]
    assert "Largest distance of a proposed segment point from the live pose at the start of the run (nothing is sent in observe mode: the arm does not move)" in obs
    assert "Largest distance of a commanded or measured pose from the pose at the start of the run (the live pose when the run started)" in ok
    stub = R["#/run/20261113_120400_policy_mock"]["text"]
    assert "stub server" in stub and "refused" in stub.split("Model run")[0]                  # an old record that says completed is shown as refused
    lst = R["#/runs"]["text"]
    assert "refused: ended: refused by gate first_step" in lst and "stopped: ended:" in lst
    assert "stub" in lst                                                                     # the stub run is tagged in the list
    for rid in ("20261113_120000_policy_mock", "20261113_120200_policy_mock", "20261113_120400_policy_mock"):
        assert R["#/run/" + rid]["newErrors"] == [] and not R["#/run/" + rid]["failed"], rid


# ---------------------------------------------------------------------------------------------- GR00T: joint / EEF models (2026-11-14)
def test_groot_card_has_a_step_selector_sends_the_step_and_shows_progress_identity_and_the_foreign_reason(smoke):
    G = smoke["dataset"]["groot"]
    assert G["stepOptions"] == ["step 100", "step 200"] and G["stepDefault"] == "200"                      # newest by default
    assert "joint model" in G["cardChips"] and "Checkpoint" in G["cardChips"]
    assert G["loadNewest"] == [{"action": "load_model", "model": "modelX", "stub": False, "step": 200}]
    assert G["loadStep100"] == [{"action": "load_model", "model": "modelX", "stub": False, "step": 100}]
    assert G["stubNoStep"] == [{"action": "load_model", "model": "modelX", "stub": True}]                  # the stub never sends a step
    assert G["loadingState"] == "loading" and "10:50 elapsed" in G["loading"] and "reading the weights" in G["loading"] and "25:00" in G["loading"]
    assert "only called failed after 25 minutes" in G["loading"] and "/ck/modelX/checkpoint-100 (step 100)" in G["loading"]
    assert G["loadingLog"] == "=== start ===\nLoading checkpoint shards: 1/3"
    r = G["ready"]
    assert "/ck/modelX/checkpoint-100 (step 100)" in r and "cdcdcdcdcdcdcdcd..." in r and "the weights are not hashed" in r and "6900 MiB" in r and "port 5755" in r
    f = G["foreign"]
    assert "was not started by this page" in f and "left alone" in f and "systemctl --user stop vla-groot-server" in f


def test_the_eef_model_without_a_linked_dataset_offers_every_dataset_and_shows_kind_fit_limits_and_the_refusal_text(smoke):
    E = smoke["dataset"]["groot"]
    f = E["eefForm"]
    assert f["configs"] == ["rollout_config_eef_x.yaml (EEF)"] and "EEF model" in f["variant"]
    assert "ds_clean" in f["datasets"] and "ds6" in f["datasets"] and len(f["datasets"]) >= 5                  # no dataset linked: all of them
    assert "No dataset is linked to this model" in f["noDataset"] and "cameras of the rollout config" in f["noDatasetHelp"]          # the long part is in the (?) tooltip
    assert "EEF model: the state also carries eef_9d" in f["kind"] and "cameras head + wrist_right" in f["kind"] and "Camera fit: refuse" in f["kind"]
    assert "gate joint_upper_rad: j2 <= 1.55" in f["limits"] and "camera fit: refuse" in f["limits"] and 'Instruction: "open the box flaps"' in f["text"]
    assert E["eefPost"] == [{"action": "start_policy", "spec": {"model_id": "eefModel", "rollout_config": "rollout_config_eef_x.yaml", "mode": "observe", "target": "mock",
                                                                "arm": "arm_right", "dataset_id": "ds6", "episode": 0, "time_limit_s": 60}}]
    assert "Not started: dataset ds6 has no camera for 'wrist_right'" in E["eefRefused"] and "pick an episode that has them" in E["eefRefused"]


def test_the_result_panel_the_run_page_and_the_tiles_show_variant_step_fit_and_the_eef_gap(smoke):
    G = smoke["dataset"]["groot"]
    assert "EEF model (state also carries eef_9d; the EEF output is only a cross-check), checkpoint step 3200" in G["finished"]
    assert "median 0.62 cm, worst 1.40 cm over 20 queries" in G["finished"] and "head 640x480, wrist_right 640x480, camera fit refuse" in G["finished"]
    R = smoke["routes"]
    run = R["#/run/20261114_120000_policy_mock"]["text"]
    assert "Checkpoint step3200" in run and "Camera fitrefuse" in run and "Camera frame sizeshead 640x480, wrist_right 640x480" in run
    assert "EEF gap (model EEF output vs forward kinematics of its joints)median 0.62 cm, worst 1.40 cm over 11 queries" in run and "EEF model (state also carries eef_9d" in run
    page = R["#/model/eefModel"]["text"]
    assert "EEF model" in page and "EEF gap0.62 cm" in page and "rollout_config_eef_x.yaml (eef, camera fit refuse, cameras head + wrist_right)" in page
    assert "joint model" in R["#/model/modelX"]["text"] and "EEF gap" not in R["#/model/modelX"]["text"]
    lst = R["#/models"]["text"]
    assert "EEF model" in lst and "joint model" in lst


def test_the_new_static_text_passes_the_page_rules():
    for name in ("common.js", "models.js", "robot.js", "policy.js", "runs.js", "datasets.js"):
        src = (STATIC / name).read_text()
        assert "innerHTML" not in src.replace("innerHTML must not", "") or name == "common.js", name
        assert "http://" not in src and "https://" not in src.replace("https://www.w3.org", ""), name           # no external request


# ------------------------------------------------------------------------------------------------ 2026-11-14: second readability pass (rem, text size control, line length, hierarchy)
def test_every_font_size_is_rem_and_at_least_12px_at_the_smallest_root_size():
    import re
    css = _css()
    root = css.split("html {")[1].split("}")[0]
    m = re.search(r"font-size: calc\(clamp\((\d+)px, (\d+)px \+ ([0-9.]+)vw, (\d+)px\) \* var\(--text-scale, 1\)\)", root)
    assert m, root
    lo, base, vw, hi = int(m.group(1)), int(m.group(2)), float(m.group(3)), int(m.group(4))
    px = lambda w: min(max(lo, base + vw / 100 * w), hi)     # noqa: E731
    assert (px(1280), px(1920), px(2560)) == (15, 17, 19) and lo == 15 and hi == 19
    smallest = lo * 0.85                                     # the smallest root size: 15 px at text scale 0.85
    sizes = [float(v) for v in re.findall(r"font-size:\s*([0-9.]+)rem", css)] + [float(v) for v in re.findall(r"font:\s*(?:[0-9]+\s+)?([0-9.]+)rem/", css)]
    assert sizes and min(sizes) >= 0.8 and min(sizes) * 15 >= 12      # the floor is 0.8rem; at the default smallest root (15 px) that is 12 px
    assert min(sizes) * smallest >= 10.2                              # at text scale 0.85 the floor still scales (the operator chose the smaller text)
    assert not re.findall(r"font-size:\s*[0-9.]+px", css)
    body = re.search(r"table\.data \{[^}]*font-size: ([0-9.]+)rem", css)
    assert body and float(body.group(1)) >= 1.0
    for sel, floor in (("table.data th {", 0.8), (".sectionlabel {", 0.8), (".facts dt {", 0.9), (".small-text {", 0.9), (".stat .sub {", 0.9), (".mcard .mline {", 0.9)):
        v = float(re.search(r"font-size:\s*([0-9.]+)rem", css.split(sel)[1].split("}")[0]).group(1))
        assert v >= floor, (sel, v)


def test_spacing_tokens_controls_and_menu_are_rem():
    import re
    css = _css()
    root = css.split(":root {")[1].split("\n}")[0]
    for tok in ("--sp-1", "--sp-2", "--sp-3", "--sp-4", "--sp-5", "--radius-s", "--radius"):
        assert re.search(tok + r":\s*[0-9.]+rem", root), tok
    assert "body { margin: 0; height: 100vh; height: 100dvh; display: grid; grid-template-columns: 13.5rem" in css
    for sel in ("button {", "input, select, textarea { color", ".stopbtn {"):
        assert re.search(r"min-height: [0-9.]+rem", css.split(sel)[1].split("}")[0]), sel
    assert "height: 4px; background: var(--hazard)" in css and "--hazard: repeating-linear-gradient(-45deg, var(--hazard-a) 0 8px" in css     # the hazard stripe keeps its px


def test_text_size_control_has_two_buttons_steps_storage_and_ignores_a_bad_value(smoke):
    html = (STATIC / "index.html").read_text()
    assert 'id="text-smaller"' in html and 'aria-label="Smaller text"' in html and 'id="text-larger"' in html and 'aria-label="Larger text"' in html
    assert html.index('id="text-smaller"') < html.index('id="text-larger"') < html.index('id="refresh"')
    assert "<script>" not in html and 'src="/static/common.js"' in html and html.index('src="/static/common.js"') < html.index('src="/static/plot.js"')     # the first script applies the size, no inline script
    assert "document.documentElement" in (STATIC / "common.js").read_text()
    T = smoke["textsize"]
    assert T["steps"] == [0.85, 1, 1.15, 1.3, 1.5]
    assert ">A-</button>" in html and ">A+</button>" in html
    assert T["start"]["scale"] == "1.15" and T["start"]["stored"] == "1.15"                         # read from localStorage at load
    assert T["start"]["smallerDisabled"] is False and T["start"]["largerDisabled"] is False
    assert "115 %" in T["start"]["largeTitle"] and "115 %" in T["start"]["smallTitle"]
    assert T["up1"]["scale"] == "1.3" and T["up1"]["stored"] == "1.3"
    assert T["up2"]["scale"] == "1.5" and T["up2"]["largerDisabled"] is True and T["up2"]["smallerDisabled"] is False        # disabled at the end
    assert T["up3"]["scale"] == "1.5" and T["up3"]["stored"] == "1.5"
    assert T["bottom"]["scale"] == "0.85" and T["bottom"]["smallerDisabled"] is True and T["bottom"]["largerDisabled"] is False and T["bottom"]["stored"] == "0.85"
    assert T["back"]["scale"] == "1" and T["back"]["stored"] == "1"
    assert T["parse"] == [0.85, 1, 1.15, 1.3, 1.5, 1, 1, 1, 1, 1, 1, 1, 1]                        # anything that is not a step is ignored (default 1)


def test_running_text_is_limited_to_about_80_characters_and_the_content_column_to_110rem():
    css = _css()
    rule = [l for l in css.splitlines() if l.startswith("p, .notice, .legend")]
    assert rule and "max-width: 75ch" in rule[0]
    for sel in (".notice", ".legend", ".banner", ".mnote", ".empty", "div.muted", ".pathcheck"):
        assert sel in rule[0].split("{")[0], sel
    assert "main > .page { max-width: 110rem; }" in css
    assert "grid-template-columns: repeat(auto-fill, minmax(11rem, 20rem))" in css and "grid-template-columns: repeat(auto-fill, minmax(17rem, 22rem))" in css      # tiles and model cards do not stretch
    assert "table.data { border-collapse: collapse; width: auto;" in css


def test_hierarchy_titles_labels_hints_and_the_text_3_use():
    import re
    css = _css()
    assert re.search(r"h3 \{[^}]*font-weight: 600[^}]*color: var\(--text\);", css) and re.search(r"\.sectionlabel \{[^}]*font-weight: 600[^}]*color: var\(--text\);", css)
    assert re.search(r"\.facts dt \{ color: var\(--text-2\); font-size: 1rem;", css) and ".facts dd { margin: 0; color: var(--text);" in css
    assert re.search(r"\.small-text \{ font-size: 0\.9rem; font-weight: 400; \}", css)
    h1 = float(re.search(r"font-size: ([0-9.]+)rem", css.split("h1 {")[1].split("}")[0]).group(1))
    others = [float(v) for v in re.findall(r"font-size:\s*([0-9.]+)rem", css.replace(css.split("h1 {")[1].split("}")[0], ""))]
    assert h1 > max(others)                                                  # the page title is the largest text
    used = [l.split("{")[0].strip() for l in css.splitlines() if re.search(r"(?<![-\w])color: var\(--text-3\)", l)]
    assert all(any(k in u for k in ("::placeholder", ":disabled", ".dis", ".hold")) for u in used if u), used     # text-3: placeholder and disabled controls only


def test_the_link_guess_on_a_model_card_is_a_chip_with_the_sentence_as_its_title():
    src = (STATIC / "datasets.js").read_text()
    assert "VH.chip('link guessed', 'warn', 'Link guessed automatically (' + (m.dataset_link_basis || 'basis not recorded') + ').')" in src
    assert "h('div', { class: 'mnote' }, 'Link guessed automatically" not in src


def test_the_run_form_explains_stretch_and_crop_in_words():
    src = (STATIC / "policy.js").read_text()
    assert r"squashed to the model\'s size, as in the training recordings" in src and "centre-cropped first" in src and "refused before anything moves" in src


def test_the_models_list_has_a_sortable_date_column():
    src = (STATIC / "models.js").read_text()
    assert "{ key: 'date', label: 'Last change', keep: true, headCls: 'wraphead', value: (m) => m.mtime || null" in src and "VH.when(m.mtime_iso).slice(5, 10)" in src and "title: VH.when(m.mtime_iso)" in src
    assert "firstDir: -1" in src and "dir: c.firstDir || 1" in (STATIC / "common.js").read_text()      # the first click on the date shows the newest model first



def test_script_run_card_form_command_confirmation_console_keys_and_the_finished_snapshots(smoke):
    S = smoke["script"]
    assert S["present"] is True and S["title"] == "Terminal script \u00b7 mock or real" and "gr00t_real_infer.py" in S["titleAttr"]          # the heading is the tab label; the file name is in its title
    assert "No hub replay checks here" in S["intro"] and "Keep the E-stop within reach" in S["intro"]                       # the E-stop sentence stays inline
    assert "exactly as you would type it" in S["introHelp"] and "None of the replay checks of this hub are in this path" in S["introHelp"]
    assert [m["id"] for m in S["modes"]] == ["sr-mode-test", "sr-mode-step_half", "sr-mode-cont_half", "sr-mode-full"]
    assert [m["sel"] for m in S["modes"]] == [True, False, False, False]
    assert S["modes"][0]["text"].startswith("Test: the arm does not move") and S["modes"][1]["text"].startswith("Step by step, half speed")
    assert S["modes"][2]["text"].startswith("Continuous, half speed") and S["modes"][3]["text"].startswith("Full speed") and "moves the arm" in S["modes"][3]["text"]
    # names on this robot: fixed text on the mock target, text fields on the real one; the ROS block likewise
    assert S["rosMock"] == "Mock stack: fixed names, ROS domain 143, localhost only"                      # ONE line on the mock target ...
    assert S["nameInputsMock"] == 0 and "--head-topic" in S["names"] and "--arm-prefix" in S["names"]
    assert S["namesFold"]["tag"] == "DETAILS" and S["namesFold"]["open"] is False and S["namesFold"]["summary"] == "Names"      # ... and the five names one click away
    assert S["nameInputsReal"] == ["sr-name-joint_states_topic=/joint_states", "sr-name-arm_prefix=arm_right_", "sr-name-head_topic=/camera/color/image_raw/compressed",
                                   "sr-name-wrist_topic=/arm_right/gripper_camera/image_raw/compressed", "sr-name-controller=/arm_right_trajectory_controller/follow_joint_trajectory"]
    assert S["rosReal"]["domain"] == 15 and S["rosReal"]["localTag"] == "SELECT" and "ros2_control_node pid 4242 uses ROS_DOMAIN_ID=15, ROS_LOCALHOST_ONLY=0" in S["rosReal"]["stacks"]      # one running stack: filled in (E)
    # the exact command is one monospace line, rebuilt from the server on every change
    assert S["cmdTest"].startswith("cd /drive/rebel_flap_gr00t && ROS_DOMAIN_ID=143") and "--mode test" in S["cmdTest"] and S["startDisabled"] is False
    assert "--mode step_half --speed-scale 0.25" in S["cmdStep"] and S["speedShown"] and S["speedHiddenInTest"] and S["flapsHidden"]
    assert "--head-topic /dual_arm/gemini336L/rgb/image_raw" in S["cmdReal"] and "ROS_DOMAIN_ID=15 " in S["cmdReal"]
    assert "the inference server of the model is ready" in S["checks"] and "Stop now (Ctrl+C) (exit code 130)" in S["history"]
    assert S["historyFold"] == {"tag": "DETAILS", "open": False, "summary": "All script runs of this model (1)"}      # the history table is under a fold
    assert S["cmdFold"] == {"tag": "DETAILS", "open": False, "summary": "Show command"}                          # the command is behind "Show command" ...
    assert S["checksFold"] == {"tag": "DETAILS", "open": False, "summary": "2 checks ok"} and S["startArea"]["inline"] == [] and S["startArea"]["okCount"] == 2      # ... and the passing checks under "N checks ok"
    assert S["startArea"]["target"].startswith("Mock stack") and "Test: the arm does not move" in S["startArea"]["target"] and "no movement" in S["startArea"]["target"]
    # mock: a plain Start (confirmed flag, no card); real: the confirmation card first, Start only after the tick
    assert S["mockStart"] == [{"action": "script_run_start", "spec": {"model_id": "runA-10k", "target": "mock", "mode": "step_half", "record_bag": False, "speed": 0.25}, "confirmed": True, "expect_digest": S["mockStart"][0]["expect_digest"]}] and S["mockConfirmCard"] is False
    assert json.loads(S["mockStart"][0]["expect_digest"][2:]) == S["mockStart"][0]["spec"]                                      # every start carries the digest of the preview whose spec it sends
    c = S["confirm"]
    assert c["real"] == "This moves the REAL right arm. Keep the E-stop within reach." and c["startDisabled"] is True and "ROS_DOMAIN_ID=15" in c["cmd"]
    assert c["ackLabel"].strip() == "I am at the robot with the E-stop within reach" and "Target: real" in c["text"] and S["startsBeforeAck"] == 0 and S["startDisabledAfterAck"] is False
    assert S["realStart"] == [{"action": "script_run_start", "spec": {"model_id": "runA-10k", "target": "real", "mode": "step_half", "record_bag": True, "speed": 0.25,       # a moving mode on the real target: the bag box is ticked
                                                                         "names": {"head_topic": "/dual_arm/gemini336L/rgb/image_raw"}, "ros": {"domain_id": 15}}, "confirmed": True,
                                                                         "expect_digest": S["realStart"][0]["expect_digest"]}]
    assert json.loads(S["realStart"][0]["expect_digest"][2:]) == S["realStart"][0]["spec"]
    assert S["cancelled"] is True
    assert S["blocked"]["startDisabled"] is True and "blocked" in S["blocked"]["checks"]
    assert "no inference server is ready" in S["blocked"]["inline"] and S["blocked"]["okFold"] == "2 checks ok"            # the blocked check is inline, in full ...
    assert S["blocked"]["hint"] == "Blocked: see above." and "no inference server is ready" not in S["blocked"]["hint"]   # ... and the hint next to Start does not say it a second time
    # running: the output grows from the offset the page sends (one poll, script_since), the Enter button is highlighted while a prompt waits
    r1, r2 = S["run1"], S["run2"]
    assert r1["console"] == "hello world\n" and r1["enterClass"] == "" and r1["nHidden"] is True and r1["stopDisabled"] is False and r1["formDisabled"] is True
    assert r1["keyTexts"] == ["Enter (continue)", "n (next flap)", "q (stop after this step)", "Stop now (Ctrl+C)"] and "sr-console" in r1["consoleClass"]
    assert S["queryParams"][-1].endswith("script_since=12") and S["queryParams2"][-1].endswith("script_since=72")
    assert r2["console"] == "hello world\n#0001 <script>alert(1)</script>\n  Enter = execute this chunk" and r2["scripts"] == 0 and "primary" in r2["enterClass"] and "waiting" in r2["enterClass"]
    assert S["keyPosts"] == ["script_run_key:enter", "script_run_key:q", "script_run_stop"]
    assert "stopping (Ctrl+C was sent)" in S["stopping"]["state"] and "Ctrl+C was sent to the script, waiting" in S["stopping"]["state"] and S["stopping"]["keysDisabled"] is True and S["stopping"]["stopDisabled"] is False
    assert S["headerStop"]["hidden"] is False and S["headerStop"]["cap"] == "Sends Ctrl+C to the running script on mock. Not an emergency stop."
    assert S["run3"]["console"] == "run 2\n" and S["run3"]["nHidden"] is False                   # a new run starts a fresh console; a segmented model shows n
    f = S["finished"]
    assert f["endChip"] == "stopped" and "stopped by Stop now (Ctrl+C) (exit code 130)" in f["text"] and f["startDisabled"] is False
    assert f["imgs"] == ["/media/script_run?what=snap&run=20261115_111111&name=head.png", "/media/script_run?what=ref&model=runA-10k&name=train_head_start.jpg",
                         "/media/script_run?what=snap&run=20261115_111111&name=wrist_right.png", "/media/script_run?what=ref&model=runA-10k&name=train_wrist_right_start.jpg"]
    assert f["guide"] == "/media/script_run?what=guide&model=runA-10k" and f["guideTarget"] == "_blank" and f["consoleLink"].endswith("what=console&run=20261115_111111")
    assert S["evil"] == []
    assert S["readonly"]["startDisabled"] is True and S["readonly"]["enterDisabled"] is True and S["readonly"]["stopDisabled"] is False       # Stop works from any page
    assert S["oldServer"] == {"slot": True, "card": False, "modelCard": True} and S["noProfile"] == {"card": False, "modelCard": True}


def test_script_run_card_run_options_go_start_step_limit_start_pose_script_version_stack_use_and_history(smoke):
    O = smoke["scriptOpts"]
    assert O["testMode"] == {"goStart": False, "pose": False, "steps": True}                               # the test mode has no start pose move; the step limit is always there
    m = O["moving"]
    assert m["goChecked"] is True and m["placeholder"] == "1500" and m["poseInputs"] == 6 and m["useLast"] is True
    assert m["hint"] == "1500 steps, about 200 s per flap" and "1500 steps (the script's default) is about 200 s at this speed; the limit is per flap." in m["hintTitle"]          # the long sentence is in the title
    assert "last run 20261116_110000" in m["lastInfo"] and m["script"] == "Script version: nov15" and "15 Nov 2026 (flap selector)" in m["scriptTitle"] and "abcdef012345" in m["scriptTitle"]      # one line, the long label in the title
    assert m["noOptionsNote"] is True and m["noteCount"] == 1                                              # the limitation is not repeated in the run options: it is ONE amber line in the start area
    assert [x["text"].split(" ")[0] for x in m["noteLi"]] == ["note", "note"] and all(x["ok"] == "0" and x["cls"] == "warn" for x in m["noteLi"])          # both notes are amber lines, never "ok"
    assert "flap_monitor.py is a placeholder" in m["noteLi"][0]["text"] and "Needs images on both camera topics; the terminal script does not start camera playback." in m["noteLi"][1]["text"]
    assert len(m["checks"]["inline"]) == 3 and "flap_monitor.py is a placeholder" in m["checks"]["inline"][0] and "no ros2_control stack found" in m["checks"]["inline"][1]          # every check that is not ok (notes too) is inline ...
    assert m["checks"]["fold"] == {"tag": "DETAILS", "open": False, "summary": "1 check ok"}                                               # ... the passing one is under "1 check ok"
    assert m["spec"]["go_start"] is True and "max_steps" not in m["spec"] and "start_pose" not in m["spec"]
    assert O["useLast"]["vals"] == ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6"] and O["useLast"]["spec"]["start_pose"] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert "--start-pose=0.1,0.2,0.3,0.4,0.5,0.6" in O["useLast"]["cmd"]
    assert O["cleared"] == {"vals": ["", "", "", "", "", ""], "hasPose": False}
    assert O["steps600"]["spec"]["max_steps"] == 600 and "600 steps (set here) is about 80 s at this speed" in O["steps600"]["hintTitle"] and O["steps600"]["hint"] == "600 steps, about 80 s per flap"
    assert "whole number from 1 to 20000" in O["stepsBad"]["msg"] and O["stepsBad"]["startDisabled"] is True and O["stepsBad"]["hasSteps"] is False
    assert "all six joint angles" in O["partial"]["msg"] and O["partial"]["startDisabled"] is True and O["partial"]["hasPose"] is False
    assert O["stackUse"] == {"domain": "15", "local": "0", "posts": 0}                                      # "Use" only fills the two fields
    assert O["confirmPose"] == "The first motion: moves to this start pose: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] in 8 s."
    assert O["off"]["poseGone"] is True and "starts from where the arm is now" in O["off"]["sentence"] and "previous flap ended" in O["off"]["help"] and O["off"]["spec"]["go_start"] is False and "start_pose" not in O["off"]["spec"]
    assert O["confirmNone"] == "The first motion: does not move to a start pose: the model starts from the current pose."
    assert O["confirmTraining"] == "The first motion: moves to the training start pose in 8 s."
    assert "go to start pose [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]" in O["history"] and "step limit 600" in O["history"] and "flaps LidBack" in O["history"] and "speed 0.5" in O["history"] and "script 15 Nov 2026 (abcdef012345)" in O["history"]
    assert O["saved"]["maxSteps"] == "600" and O["saved"]["goStart"] is True
    assert O["remembered"] == {"maxSteps": "600", "mode": True}


def test_the_foreign_server_notice_names_the_model(smoke):
    F = smoke["foreignModel"]
    assert "running model runA-10k (checkpoint-6000) (it answers)" in F["known"] and "started outside the hub" in F["known"]
    assert "an unknown checkpoint /x/checkpoint-5" in F["unknown"] and "it answers" not in F["unknown"]


def test_the_script_run_files_pass_the_page_rules():
    js = (STATIC / "script_run.js").read_text()
    assert "innerHTML" not in js and "eval(" not in js and "document.write" not in js
    html = (STATIC / "index.html").read_text()
    assert html.index("/static/script_run.js") < html.index("/static/robot.js")
    assert "onclick=" not in html
    css = (STATIC / "style.css").read_text().split("Run with the terminal script")[1]
    import re
    assert not re.search(r"font-size:\s*[\d.]+px", css) and not re.search(r"font:\s*[\d.]+px", css)


# ---------------------------------------------------------------------------------------------------- Add a model page (2026-11-16)
def test_add_a_model_button_exists_only_when_the_server_has_the_api(smoke):
    A = smoke["modelAdd"]
    assert A["button"] == {"present": True, "href": "#/models/add", "text": "Add a model"}
    assert A["noButton"]["present"] is False and A["noButton"]["table"] == 1 and A["noButton"]["text"].startswith("Models")       # an older server: the list is untouched
    assert "no such API route" in A["oldServer"] and "Add a model" in A["oldServer"]                                              # the page itself says so, never a blank page


def test_add_a_model_step_one_lists_the_files_and_says_what_to_do_when_one_is_missing(smoke):
    A = smoke["modelAdd"]
    assert A["crumb"] == "Models/Add a model" and A["navActive"] == ["Models"]
    t = A["list"]["text"]
    assert "1. Pick the file" in t and "/home/u/Downloads" in t and "new_mocap_flaps_norm.tar" in t and "Inspect archive" in t
    assert A["list"]["look"] == ["new_mocap_flaps_norm.tar", "<b>evil</b>.tar.gz"] and A["list"]["evil"] == []                       # a file name is text, never an element
    assert "Inspect an archive above" in A["list"]["step2"] and A["list"]["noStep3"] is True
    assert A["lookPost"] == [{"action": "inspect_model_archive", "inbox": 0, "name": "new_mocap_flaps_norm.tar"}]               # an index and a listed name: never a path


def test_add_a_model_step_two_shows_the_inside_and_the_form(smoke):
    I = smoke["modelAdd"]["inside"]
    t = I["step2"]
    for s in ("Training steps saved6000", "Size to copy", "Armright", "EEF model", "Camerashead, wrist_right", "Takes ineef_9d, single_arm", "16 steps at a time", "Trained onflaps_k16_norm"):
        assert s in t, s
    assert "From the colleague: top/inference_instruction.txt" in t and "open the front flap" in t                                  # the colleague's text, verbatim
    assert dict(I["extras"])["top/inference_instruction.txt"].startswith("<script>alert(1)</script>") and I["evil"] == [] and I["pre"] == 2
    assert "different version" in t and "only runs the tested version" in t
    assert I["name"] == "new_mocap_flaps_norm" and I["runs"] == "wp_by_rounds_v21_eef" and I["instruction"] == "open the front flap of the box"
    assert I["runsOptions"][0] == "wp_by_rounds_v21_eef (best match)" and "steps spaced differently" in I["runsOptions"][1] and I["runsOptions"][-1].startswith("No run settings")
    assert I["space"] == "Free space on the drive: 93.1 GB; needed: 13.7 GB (11.7 GB of model files plus a 2 GB reserve)."
    assert "How were the training images made 640x480?" in I["fitText"] and "Cut the sides off (centre crop)" in I["fitText"] and "Squeezed to fit (stretch)" in I["fitText"] and "Not known" in I["fitText"]
    assert I["fitOptions"] == [["crop", False], ["stretch", False], ["unknown", False]]                                      # no default: the answer is required
    assert I["goDisabled"] is True and I["why"] == "Answer the question about the training images first."               # the button is disabled until it is answered, and says why
    S = smoke["modelAdd"]
    assert S["goBeforeFit"] is True and S["goEnabled"] is True and S["whyAfter"] == ""
    assert S["badName"]["disabled"] is True and "2 to 80" in S["badName"]["msg"]
    assert S["importPost"] == [{"action": "import_model", "inbox": 0, "name": "new_mocap_flaps_norm.tar", "id": "new_model_x", "runs_like": "wp_by_rounds_v21_eef", "instruction": "open the back flap of the box", "image_fit": "stretch"}]
    assert S["noSettings"]["instructionBox"] is True and "needs run settings" in S["noSettings"]["info"]
    assert S["importPostNoSettings"][0]["runs_like"] == "" and S["importPostNoSettings"][0]["instruction"] == ""
    assert S["goal"] == {"options": ["open the front flap of the box", "open the back flap of the box"], "tag": "SELECT"}           # a goal model takes exactly these texts


def test_add_a_model_without_a_matching_kind_says_what_differs_and_still_allows_the_add(smoke):
    N = smoke["modelAdd"]["nomatch"]
    assert "No model of the same kind is known yet" in N["step2"] and "takes an extra input: goal_onehot" in N["step2"] and "wp_by_rounds_v21_eef" in N["step2"]
    assert "one-time setup by a developer" in N["step2"] and "You can still add it" in N["step2"]
    assert N["hasRunsLike"] is True and N["runsValue"] == "" and not N["goDisabled"] and smoke["modelAdd"]["nomatchBeforeFit"] is True
    B = smoke["modelAdd"]["bad"]
    assert "This file cannot be added" in B["step2"] and "no checkpoint folder" in B["step2"] and B["hasGo"] is False
    assert "Not enough space" in smoke["modelAdd"]["nospace"]["space"] and smoke["modelAdd"]["nospace"]["goDisabled"] is True
    assert "Looking inside new_mocap_flaps_norm.tar" in smoke["modelAdd"]["looking"]


def test_add_a_model_step_three_progress_cancel_and_the_end_states(smoke):
    A = smoke["modelAdd"]
    C = A["copying"]
    assert "3.91 GB of 11.7 GB (33 %)" in C["step3"]
    assert C["now"] == "33" and C["width"] == "width: 33.3%" and C["cancel"] is True and C["goDisabled"] is True
    assert A["cancelPost"] == [{"action": "cancel_job", "kind": "model_import", "id": "new_mocap_flaps_norm"}]      # since the parallel imports the page names the import
    assert A["done"]["state"] == "done" and A["done"]["links"] == ["#/model/new_mocap_flaps_norm"] and "can be deleted by hand" in A["done"]["step3"] and "never deletes it" in A["done"]["step3"]
    assert A["failed"]["state"] == "failed" and "listed, but not everything could be set up" in A["failed"]["step3"] and "run settings" in A["failed"]["step3"]
    assert A["cancelled"]["state"] == "cancelled" and "nothing was added" in A["cancelled"]["step3"]


def test_add_a_model_lists_models_that_are_already_there_without_run_settings(smoke):
    W = smoke["modelAdd"]["without"]
    assert W["boxes"] == ["by_hand", "other_kind"] and W["leftover"] is True
    assert "Make run settings" in W["text"] and "A developer has to set this kind up once" in W["text"] and "takes an extra input: goal_onehot" in W["text"]
    assert smoke["modelAdd"]["setupPost"] == [{"action": "setup_model_runs", "id": "by_hand", "runs_like": "wp_by_rounds_v21_eef", "instruction": "open the front flap of the box"}]
    assert "Every GR00T model on the drive has run settings" in smoke["modelAdd"]["empty"]["none"]


def test_add_a_model_page_texts_use_plain_words(smoke):
    """The rendered page says model / file / folder: none of the developer words."""
    A = smoke["modelAdd"]
    texts = [A["list"]["text"], A["inside"]["text"], A["nomatch"]["step2"], A["bad"]["step2"], A["copying"]["step3"], A["done"]["step3"], A["failed"]["step3"], A["cancelled"]["step3"],
             A["without"]["text"], A["oldServer"], A["nospace"]["space"], A["looking"]]
    joined = " ".join(texts).lower()
    for bad in ("sidecar", "template", "signature", "rollout", "checkpoint signature", "undefined", "nan", "[object"):
        assert bad not in joined.replace("training steps", ""), bad


def test_the_model_page_is_about_running_the_model_and_its_cards_are_in_the_order_of_the_work(smoke):
    W = smoke["workflow"]
    assert W["heading"] == "runA-10k" and W["noReplayHeading"] is True                      # the h1 is the model name ("Robot" is in the breadcrumb)
    strip, m, tabs, rs = W["order"]
    assert 0 <= strip < m < tabs < rs                                                 # status strip, "Inference server" card, the tabs, the real robot driver card
    sc, pol, tgt, src = W["tabOrder"]
    assert 0 < sc < pol < tgt == src                                                  # tabs: terminal script, hub client, replay (target, status and source form together)
    assert W["tabLabels"] == ["Terminal script \u00b7 mock or real", "Hub client \u00b7 mock only", "Replay a recording \u00b7 mock only (real: plan)"]
    assert W["mockOnlyInThisVersion"] == 0                                            # the old chip is gone: "mock only" is said once, on the tab label
    assert "Mock robot only; the cameras replay a recorded episode" in W["policyCard"] and "Run on the mock robot with the hub's own client" not in W["policyCard"]
    assert W["modelCardHasNoPolicyForm"] is True
    assert W["plain"] == {"h1": "Robot replay", "chip": "", "card": False, "policyCard": False}      # without ?model= nothing moved


def test_the_three_ways_to_run_are_tabs_default_remembered_running_and_hidden_panels_stay_in_the_dom(smoke):
    W = smoke["workflow"]
    d = W["tabsDefault"]
    assert d["selected"] == ["script"] and d["stored"] is None and d["role"] == "tablist"                       # the default tab is the terminal script
    assert [(t["k"], t["hidden"]) for t in d["sel"]] == [("script", False), ("policy", True), ("replay", True)]       # one panel visible, the others hidden ...
    assert [t["tabindex"] for t in d["sel"]] == ["0", "-1", "-1"]
    assert d["roles"] == [["tab", "tabpanel", "robot-panel-script"], ["tab", "tabpanel", "robot-panel-policy"], ["tab", "tabpanel", "robot-panel-replay"]]
    assert W["tabsPanelsInDom"] == [True, True, True] and W["tabsHiddenContent"] == {"replayForm": True, "policy": True}      # ... but still in the DOM, form and all
    assert W["tabsClick"]["stored"] == "policy" and [t["hidden"] for t in W["tabsClick"]["sel"]] == [True, False, True]
    assert W["tabsRemembered"] == ["policy"]                                                                  # a new visit of the page opens the chosen tab
    k = W["tabsKeys"]
    assert (k["right"], k["wrap"], k["left"], k["home"], k["end"]) == ("replay", "script", "replay", "script", "replay") and k["stored"] == "replay"      # arrow keys, Home, End
    j = W["tabsReplayJob"]
    assert j["selected"] == ["replay"] and j["jobIn"] is True and j["chipOnOwnTab"]["hidden"] is True        # a running job: its tab is open on load; the job card sits in that tab
    o = W["tabsReplayJobOtherOpen"]
    assert o["selected"] == ["script"] and o["chip"] == {"hidden": False, "text": "running"} and o["chipPolicy"]["hidden"] is True      # another tab is open: "running" on the replay tab label
    assert W["tabsPolicyJob"] == {"selected": ["policy"], "jobIn": True}                                      # a model run of the hub client: the policy tab holds its job card
    assert W["tabsWaiting"] == {"hidden": False, "text": "waiting for you"}                                   # a question that waits for an answer is flagged on its tab
    assert W["tabsScriptRun"]["selected"] == ["script"] and W["tabsScriptRun"]["chip"]["hidden"] is True      # a running script: the script tab, whatever was remembered
    assert W["tabsEntryLink"] == ["replay"]                                                                   # "Replay on robot" opens the replay tab
    assert W["tabsNoModel"]["tablist"] is False and W["tabsNoModel"]["replayForm"] is True and W["tabsNoModel"]["heading"] == "Replay a recording \u00b7 mock only (real: plan)"      # no model: the replay part alone


def test_stop_this_server_asks_first_with_what_it_stops_and_shows_the_servers_refusal(smoke):
    W = smoke["workflow"]
    assert W["stopBtn"] == {"present": True, "text": "Stop this server", "terminalCmd": True}              # the terminal command stays visible
    c = W["confirm"]
    for frag in ("This stops the GR00T server that runs model modelX (checkpoint-100)", "unit groot-server, pid 99", "started from a terminal, not by this page",
                 "about 11 minutes", "systemctl --user stop groot-server", "Stop it", "Cancel"):
        assert frag in c, frag
    assert W["afterCancel"] == {"gone": True, "posts": 0}                                                  # Cancel posts nothing
    assert W["stopPost"] == [{"action": "stop_outside_server", "backend": "groot", "pid": 99}]
    assert W["afterStop"]["state"] == "idle" and "GR00T server stopped" in W["afterStop"]["msg"]
    assert W["stopRefused"] == {"msg": "a terminal inference script is running (pid 321): stop it first (Ctrl+C in its terminal)", "state": "foreign"}
    assert "runs an unknown checkpoint /x/unknown/checkpoint-5" in W["unknownConfirm"]                      # also on the plain Robot page


def test_switch_to_this_model_is_one_confirmation_stop_then_load_and_a_failed_stop_loads_nothing(smoke):
    W = smoke["workflow"]
    assert W["switchBtn"] == {"hidden": False, "disabled": False, "text": "Switch to this model"}
    c = W["switchConfirm"]
    assert "This stops the GR00T server started from a terminal (model modelX (checkpoint-100), unit groot-server, pid 99) and then loads runA-10k" in c
    assert "about 11 minutes" in c and "not by this page" in c
    assert W["switchCancelled"] is True
    assert W["switchPosts"] == ["stop_outside_server:groot:99", "load_model:runA-10k"]
    assert W["switchFail"] == {"posts": ["stop_outside_server"], "msg": "Not switched, nothing was loaded: the GR00T server is now pid 100, not pid 99: it was restarted"}
    assert "stops the TurboVLA server this page loaded (model runB-10k" in W["switchOwnConfirm"] and W["switchOwnPosts"] == ["unload_model", "load_model"]
    assert W["sameOwn"] is True and W["sameOutside"] is True                                                # the right model is loaded: no such button


def test_the_bag_box_default_is_by_target_and_mode_the_choice_is_remembered_and_the_confirmation_lists_the_topics(smoke):
    W = smoke["workflow"]
    assert W["bagMockTest"]["checked"] is False and W["bagMockTest"]["spec"] is False
    assert "Record a bag of the run (joint states, drive status, both cameras)" in W["bagMockTest"]["label"]
    assert W["bagRealTest"] == {"checked": False, "spec": False}                                           # a real target but no movement: off
    assert W["bagRealMoving"]["checked"] is True and W["bagRealMoving"]["spec"] is True
    assert "/igus_rebel_right/hardware_state" in W["bagRealMoving"]["topics"] and "/store/script_runs/20261116_120000/bag" in W["bagRealMoving"]["topics"]
    assert "A bag is recorded of: /joint_states, /h, /w, /igus_rebel_right/hardware_state" in W["confirmBag"] and "Folder: /store/script_runs/20261116_120000/bag" in W["confirmBag"]
    assert W["bagOperatorOff"] == {"checked": False, "spec": False, "saved": False}                         # their choice survives a mode change ...
    assert W["bagRemembered"] == {"checked": False, "spec": False} and W["confirmNoBag"] == "No bag is recorded."      # ... and a reload
    assert "bag: saved" in W["runBag"] and "2.50 GB" in W["runBag"] and "/joint_states (1350)" in W["runBag"]
    assert "bag: failed" in W["runBagFailed"]["text"] and "exit code 3" in W["runBagFailed"]["problem"]
    assert "saved, 2.50 GB" in W["history"]["text"] and "#/run/real_infer_20261116_110005" in W["history"]["links"]


def test_the_ros_values_of_exactly_one_running_stack_are_filled_in_on_a_real_target_and_the_operator_wins(smoke):
    W = smoke["workflow"]
    assert W["ros"] == {"domain": 15, "local": "0", "note": "filled in from the running stack (pid 4242)", "spec": {"domain_id": 15, "localhost_only": 0}}
    assert W["rosEdited"] == {"note": False, "spec": {"domain_id": 7}, "saved": {"domain_id": "7"}}
    assert W["rosTwo"] == {"domain": 11, "note": False, "spec": None}                                      # two stacks: nothing is guessed
    assert W["rosMockDomain"] == {"domain": 11, "note": False}                                             # the one stack is on the mock target's domain


def test_the_tab_title_tells_the_load_time_and_when_it_ended_until_the_tab_is_looked_at(smoke):
    W = smoke["workflow"]
    assert W["title"] == ["VLA hub", "Loading 4:32 - VLA hub", "Loading 5:00 - VLA hub", "Model ready - VLA hub", "Model ready - VLA hub"]
    assert W["titleAfterLook"] == "VLA hub" and W["titleFailed"] == ["Loading 0:05 - VLA hub", "Load failed - VLA hub"] and W["titleAfterFocus"] == "VLA hub"


def test_the_runs_page_says_where_a_model_link_comes_from():
    src = (STATIC / "runs.js").read_text()
    assert "started from this hub" in src and "from the folder name on the path of the log" in src and "model not recorded in the log" in src


# ---------------------------------------------------------------------------------------------- episode workspace (P0 UI redesign)
def test_episode_first_paint_end_clamp_and_hover_does_not_seek(smoke):
    E = smoke["ep"]
    assert E["firstPaint"].startswith("0.00 s /") and "(frame 0 /" in E["firstPaint"]          # time and frame are there before any tick
    last = E["atEnd"].split("(frame ")[1].rstrip(")").split(" / ")
    assert last[0] == last[1] and int(last[0]) > 0                       # the end shows the LAST frame, never frames+1
    assert E["atEnd"].startswith(E["firstPaint"].split("/ ")[1].split(" s")[0] + " s /") or "s / " in E["atEnd"]
    assert E["hover"]["when"].startswith("Preview ") and E["hover"]["same"] is True                  # hover previews: time, scrubber and videos stay
    assert E["leave"].startswith("Playback ")


def test_episode_missing_values_are_gaps_not_zero(smoke):
    E = smoke["ep"]
    assert E["gapState"] is None and E["gapSample"] is None              # null * (180/pi) would draw a 0
    assert E["actionPresent"] is True                                    # action series come after the states: drawn on top
    assert E["dashSample"] == "—" and E["dashComponent"] == "—"
    assert E["cellsDeg"][0] != "—" and E["cellsDeg"] != E["cellsRad"]    # the readout follows the unit switch
    assert all(len(c.split(".")[-1]) == 1 for c in E["cellsDeg"]) and all(len(c.split(".")[-1]) == 2 for c in E["cellsRad"])      # one decimal degrees, two radians


def test_episode_zoom_pan_fit(smoke):
    E = smoke["ep"]
    assert E["plainWheel"] == {"prevented": False, "fitDisabled": True}            # a plain wheel keeps scrolling the page
    assert E["zoomed"]["prevented"] is True and E["zoomed"]["fitDisabled"] is False and E["zoomed"]["band"] is False
    assert E["panned"] is True and E["followed"] is True and E["fullRangeKept"] is True      # the scrubber keeps the whole episode
    assert E["dbl"]["fitDisabled"] is True and E["dbl"]["view"].startswith("view 0.00 - ")
    assert E["fit"]["fitDisabled"] is True and E["fit"]["view"] == E["dbl"]["view"]
    assert 0 < E["minSpan"] < 1.0 and E["panClamp"] is True


def test_episode_camera_focus_keeps_every_video_mounted(smoke):
    E = smoke["ep"]
    assert E["focus2"] == "1" and E["videosKept"] is True and E["focusToggled"] is True and E["focusEsc"] is True and E["focusBtn"] == "0"
    assert "Show all cameras" in E["focusLabels"] and any(x.startswith("Enlarge ") for x in E["focusLabels"])


def test_episode_keyboard_guard_and_route_cleanup(smoke):
    E = smoke["ep"]
    assert E["guardInput"] and E["guardDialog"] and E["guardMods"] and E["guardButtonSpace"] and E["guardArrows"]
    assert E["arrowOnButton"] and E["spacePlays"] and E["spacePauses"]
    assert E["endKey"].startswith("47") or "(frame " in E["endKey"]
    assert E["homeKey"].startswith("0.00 s")
    for word in ("Space", "Home", "Ctrl+wheel", "Shift+wheel", "Double-click", "Esc"):
        assert word in E["helpHasShortcuts"], word
    assert E["listenersOpen"] == 1 and E["listenersThree"] == 1                 # one key listener while a page is open, also after repeated navigation
    assert E["afterLeave"] == {"listeners": 0, "untouched": True, "plots": 0}


def test_hover_fills_keep_text_contrast():
    t = _tokens()
    assert t["accent-fill-hover"] == "#145bc0"
    for fill in ("accent-fill-hover", "danger-fill-hover", "go-fill-hover"):
        assert _ratio(t["on-fill"], t[fill]) >= 4.5, fill


def test_statistics_open_by_button_close_by_button_or_close_and_return_the_focus(smoke):
    D = smoke["dataset"]
    assert D["selAOpen"]["hidden"] is False and D["selAOpen"]["pressed"].count("true") == 1 and D["selAOpen"]["focusId"] == "ds-stats-label"      # the heading takes the focus
    assert D["closedByButton"]["hidden"] is True and D["closedByButton"]["focusIsButton"] and D["closedByButton"]["url"] == "#/dataset/ds_clean"
    assert D["closedByClose"]["hidden"] is True and D["closedByClose"]["focusIsButton"]


def test_unsaved_notes_survive_the_statistics_and_a_finished_quality_check(smoke):
    L = smoke["dsflow"]
    assert L["dirty"] is True and L["afterStats"] == {"same": True, "open": True}
    assert L["afterQuality"] == {"notes": "draft that is not saved", "dirty": True, "rendered": True}
    assert L["afterSave"] is True                                                           # a successful save clears the unsaved flag


def test_the_list_keeps_filter_sort_and_row_for_back_and_clear_resets_only_the_filters(smoke):
    L = smoke["dsflow"]
    assert L["back"]["q"] == "ds_c" and L["back"]["sort"] == "descending" and L["back"]["focused"] is True and L["back"]["count"] == L["count"]
    assert L["zero"]["count"].startswith("0 of ") and L["zero"]["clear"] and L["zero"]["text"]
    assert L["cleared"]["q"] == "" and L["cleared"]["sort"] == "descending" and not L["cleared"]["count"].startswith("0 of ")


def test_slash_focuses_the_search_only_outside_fields_dialogs_and_with_no_modifier(smoke):
    L = smoke["dsflow"]
    assert L["slash"]["plain"] is True and L["slash"]["onButton"] is True
    assert not any(L["slash"][k] for k in ("inField", "inSelect", "inDialog", "ctrl", "ime"))
    assert L["slashListenerGone"] is True
    assert L["fromQuery"] == {"hidden": False, "label": "runA-10k: statistics and runs"}


def test_the_side_menu_is_the_same_on_every_page_including_robot():
    app = (STATIC / "app.js").read_text()
    assert "$('nav-label').hidden = true;" in app and "$('appswitch').hidden = $('nav-cut').hidden;" in app       # no route name enters the decision
    assert "routeName" not in app


def test_a_frame_number_drives_everything_and_end_never_shows_the_next_episode(smoke):
    E = smoke["ep"]
    last = int(E["endFrame"]["text"].split("(frame ")[1].split(" / ")[0])
    assert E["endFrame"]["text"].endswith("(frame %d / %d)" % (last, last)) and last > 1
    for k in ("endFrame", "leftFrame", "rightFrame", "pause"):                     # every camera sits in the MIDDLE of that frame
        assert E[k]["videos"] == [pytest.approx(w) for w in E[k]["want"]], k
    assert E["leftFrame"]["text"].endswith("(frame %d / %d)" % (last - 1, last)) and E["rightFrame"]["text"].endswith("/ %d)" % last) and "(frame 1 /" in E["rightFrame"]["text"]
    n = E["natural"]                                                               # natural end: paused ON the last frame, nothing ever past it
    assert n["paused"] and n["btn"] == "Play" and n["text"].endswith("(frame %d / %d)" % (last, last))
    assert n["videos"] == [pytest.approx(w) for w in n["want"]] and all(v < lim for v, lim in zip(n["videos"], n["limit"]))
    assert E["pause"]["text"].split("(frame ")[1].startswith("30 /") and E["pause"]["scrub"] == pytest.approx(1.0)      # pause: one frame everywhere, even with a camera 0.09 s ahead


def test_a_missing_or_failing_camera_does_not_stop_speed_play_or_pause(smoke):
    M = smoke["ep"]["missing"]
    for k in ("missing0", "missing1"):
        assert M[k]["videos"] == 1 and M[k]["rates"] == [2.0] and any("missing" in t for t in M[k]["msg"]) and "File missing" in M[k]["states"], k
    assert M["failing"]["paused"] == [True, True] and M["failing"]["rates"][1] == 1.5 and M["failing"]["msg"] == 1
    assert M["newErrors"] == []


def test_double_click_fit_keeps_the_playhead_and_a_preview_never_outlives_its_window_and_shift_turns_keys_off(smoke):
    E = smoke["ep"]
    assert E["dbl2"]["before"] == E["dbl2"]["after"]
    assert E["previewBefore"].startswith("Preview ") and E["previewAfter"].startswith("Playback ")
    assert E["shiftIgnored"] is True


def test_loading_placeholders_keep_the_geometry_and_every_failed_read_has_a_read_only_retry(smoke):
    B = smoke["loading"]
    assert B["before"]["busy"] == "true" and B["before"]["shown"] is None and B["before"]["status"] == ["Loading episode..."] and B["before"]["blocks"] >= 8
    assert B["after"] == "1"                                                          # shown only after the delay
    assert all(n >= 6 for n in B["kinds"]) and B["own"] is True                       # one status: the router adds none for these pages
    for k in ("dataset", "episode"):
        assert B[k]["retry"] and B[k]["text"] == "Retry" and B[k]["onlyReads"] and B[k]["refetched"], k
