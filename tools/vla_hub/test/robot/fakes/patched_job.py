"""TEST WRAPPER: runs the real replay_job with the target's expected_hardware replaced by PATCH_EXPECTED_HW (a mismatch test).
Since phase 4 a target whose expected hardware is not the mock plugin takes the REAL path (it must be real_ready and the job needs the
manager's guard secret); this wrapper therefore turns the mock target into a complete real-ready one on the mock domain (all real keys,
a dummy guard secret): the job passes every static check and must then be refused by the hardware check of the live stack (the mock
stack reports mock_components/GenericSystem), before any guard contact and before anything is sent."""
import sys as _sys

if "--plan-only" not in _sys.argv:                    # an offline plan creates no ROS participant; a motion job does: G8 applies
    import _domain_guard  # noqa: F401
import dataclasses
import os
import sys

from vla_hub.robot import replay_job as J
from vla_hub.robot import targets as T

_orig = T.load_targets


def patched(path=T.DEFAULT_CONFIG):
    t = _orig(path)
    m = t["mock"]
    arms = {}
    for a, spec in m.arms.items():
        side = a.split("_", 1)[1]
        arms[a] = dataclasses.replace(spec, controller=f"{a}_trajectory_controller", hardware_component=f"{a}_hw",
                                      hardware_state_topic=f"/igus_rebel_{side}/hardware_state", physical_arm=side,
                                      robot_ips=("192.168.3.11" if side == "left" else "192.168.3.12",),
                                      move_joint_action=f"/igus_rebel_{side}/move_joint", planning_group=a,
                                      controller_state_topic=f"/{a}_trajectory_controller/state")
    t["mock"] = dataclasses.replace(m, expected_hardware=os.environ["PATCH_EXPECTED_HW"], arms=arms,
                                    collision_check={"service": "/check_state_validity", "required": True, "step_deg": 0.5,
                                                    "canary": {a: [0.0, -1.2915, -1.2915, 0.0, -1.5533, 0.0] for a in arms}})
    return t


T.load_targets = patched
os.environ[J.GUARD_SECRET_ENV] = "dummy-secret-the-job-never-uses-it-before-the-hardware-check"
sys.exit(J.main())
