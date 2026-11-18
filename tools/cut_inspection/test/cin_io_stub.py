"""Stub IO for the capture.Run tests (no ROS needed except the exception classes, which are imported lazily)."""
import time
from types import SimpleNamespace

import numpy as np

import cin_checks as chk

try:
    import cin_io as cio
except Exception:                                        # ROS not sourced: minimal stand-ins
    class _E(Exception):
        pass
    cio = SimpleNamespace(UserStop=type("UserStop", (_E,), {}), PlanError=type("PlanError", (_E,), {}),
                          joints_of=lambda arm: [f"arm_{arm}_joint{i}" for i in range(1, 7)])
    import sys
    sys.modules.setdefault("cin_io", cio)


def components(items):
    return [{"name": n, "type": "system", "class_type": c, "state_id": 3, "state": s,
             "interfaces": [f"{n.replace('_hw', '')}_joint{i}/position" for i in range(1, 7)]} for n, c, s in items]


class StubIO:
    def __init__(self, coord=(0, 0.0, False)):
        self.now = time.monotonic()
        self.coord = (coord[0], self.now + coord[1], coord[2]) if coord else None
        self.coord_seen = True
        self.publishers = 1
        self.q = {"left": np.zeros(6), "right": np.zeros(6)}
        self.q_ok = True
        self.standstill_ok = True
        self.hw_fail_by_owner = {}
        self.hw_pre_by_owner = {}
        self.components = [("arm_left_hw", "mock_components/GenericSystem", "active"), ("arm_right_hw", "mock_components/GenericSystem", "active")]
        self.components_raw = components(self.components)
        self.answers, self.prompts, self.on_prompt = [], [], None
        self.stop_event = SimpleNamespace(is_set=lambda: False)
        self.order = []
        self.prefix = "cin_test_"
        self.executed = 0
        self.exec_result, self.exec_raise, self.on_execute = None, None, None
        self.grab_result, self.grab_calls, self.motion_values = None, 0, []
        self.tick_between_frames = None

    # --- state
    def current_all(self, max_age=0.5):
        self.order.append("current_all")
        if not self.q_ok:
            return None
        d = {}
        for arm in ("left", "right"):
            d.update(dict(zip(cio.joints_of(arm), self.q[arm].tolist())))
        return d

    def wait_joint_states(self, timeout=10.0):
        d = self.current_all()
        if d is None:
            raise TimeoutError("no fresh joint states")
        return d

    def q_arm(self, arm):
        d = self.wait_joint_states()
        return np.array([d[j] for j in cio.joints_of(arm)])

    def wait_standstill(self, window=1.0, tol=0.002, timeout=60.0, check=True):
        self.order.append("wait_standstill")
        if not self.standstill_ok:
            raise TimeoutError("not still")

    def check_stop(self):
        pass

    def standstill_now(self, window=1.0, tol=0.002):
        return self.standstill_ok, "stub standstill"

    def reverify_marker(self, name):
        self.order.append(name)

    def path_valid(self, arm, pos, base=None):
        self.path_calls = getattr(self, "path_calls", [])
        self.path_calls.append((np.array(pos), base))
        if getattr(self, "on_path_valid", None):
            self.on_path_valid()
        if getattr(self, "path_invalid_at", None) is not None:
            return False, self.path_invalid_at + 1, self.path_invalid_at
        return True, len(pos), None

    def make_joint_trajectory(self, arm, t, p, v, a):
        return SimpleNamespace(times=t, pos=p)

    def now_ns(self):
        return time.time_ns()

    def motion_since(self, t):
        return self.motion_values.pop(0) if self.motion_values else 0.0

    # --- coordinator / hardware
    def coord_publishers(self):
        return self.publishers

    def hardware_components(self):
        self.order.append("hardware_components")
        return self.components_raw, (None if self.components_raw else "no answer")

    def hw_run_failures(self, owners):
        return [f for o in owners for f in self.hw_fail_by_owner.get(o, [])]

    def hw_preflight(self, owners):
        return [f for o in owners for f in self.hw_pre_by_owner.get(o, [])]

    # --- prompt / execute / grab
    def prompt(self, text, quit_on_q=True):
        self.prompts.append(text)
        if self.on_prompt:
            self.on_prompt()
        a = self.answers.pop(0)
        if quit_on_q and a.strip().lower() == "q":
            raise cio.UserStop("'q' answered")
        return a

    def execute(self, arm, jt, times, pos, guard, pre_send=None, **kw):
        if pre_send:
            self.sent_traj = pre_send()
        self.guard = guard
        self.executed += 1
        if self.on_execute:
            self.on_execute()
        if self.exec_raise:
            raise self.exec_raise
        return self.exec_result

    def grab(self, ct, dt, it, after_ns, timeout=10.0, tick=None, **kw):
        self.grab_calls += 1
        if tick:
            tick()
        if self.tick_between_frames:
            self.tick_between_frames()
            if tick:
                tick()
        return None if self.grab_result is None else dict(self.grab_result)
