"""Motion targets (mock / real) and the fail-closed rules that keep a mock job away from the real robot's ROS domain.

Structural guarantees enforced here (and again in replay_job / target_agent / guard, which re-check the process environment):
  * a target whose expected hardware is the mock plugin never uses domain 11 and always has ROS_LOCALHOST_ONLY=1;
  * a stack_launch on a non-mock target (the real one) is accepted only as a plain ``ros2 launch ...`` argv (no shell, no ``bash -c``):
    operator decision 2026-11-18 ("its okay we can run it since the local is only lab network, so the button just run the terminal
    command") REVERSED the old rule "the hub never starts a real stack".  It is started only by the Robot page's "Start the real robot
    driver" button as its own systemd user unit (robot/real_stack.py), independent of allow_motion; every other start path
    (``can_start_stack``, the hub's child-process stack) stays mock-only;
  * allow_motion on a REAL target (expected hardware other than the mock plugin) is accepted only when the target is
    ``real_ready``: every arm has the full real configuration (controller, hardware component, hardware_state topic, physical arm,
    robot IPs, move_joint action, planning group), the collision check is required and the limits are sane;
  * "real path" in code is ``not target.is_mock``; behaviour is never keyed on the domain number except the two rules above;
  * unknown keys anywhere are errors.
"""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MOCK_PLUGIN = "mock_components/GenericSystem"      # ListHardwareComponents: component[i].class_type on the mock stack
REAL_PLUGIN = "Igus/Rebel"                          # src/igus_rebel/rebel.xml, <plugin> in the ros2_control xacros
REAL_DOMAIN = 11
ARMS = ("arm_left", "arm_right")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "targets.yaml"

_TARGET_KEYS = {"ros_domain_id", "ros_localhost_only", "expected_hardware", "allow_motion", "arms", "stack_launch", "recorder",
                "controller_manager", "robot_description_topic", "collision_check", "other_command_sources", "limits", "allow_script_runs"}
_ARM_KEYS = {"action", "joint_names", "state_topic"}
_ARM_REAL_KEYS = {"controller", "hardware_component", "hardware_state_topic", "physical_arm", "robot_ips", "move_joint_action",
                  "planning_group", "controller_state_topic"}
_REQUIRED = {"ros_domain_id", "ros_localhost_only", "expected_hardware", "allow_motion", "arms"}
_COLLISION_KEYS = {"service", "required", "step_deg", "canary"}
_SOURCES_KEYS = {"forbidden_nodes", "allowed_nodes"}
LIMIT_DEFAULTS = {"speed_default": 0.5, "speed_max": 1.0, "approach_vel": 0.10, "approach_max_deg": 45.0, "max_duration_s": 180.0,
                  "enable_ttl_s": 600.0}
DEFAULT_COLLISION = {"service": "/check_state_validity", "required": True, "step_deg": 0.5}
DEFAULT_SOURCES = {"forbidden_nodes": ("/dual_cut_coordinator",), "allowed_nodes": ()}


class TargetError(ValueError):
    """Invalid targets configuration (the whole config is refused)."""


@dataclass(frozen=True)
class ArmSpec:
    action: str
    joint_names: tuple
    state_topic: str
    # real-path keys (None on a mock arm); all of them are needed for real_ready
    controller: str | None = None
    hardware_component: str | None = None
    hardware_state_topic: str | None = None
    physical_arm: str | None = None
    robot_ips: tuple = ()
    move_joint_action: str | None = None
    planning_group: str | None = None
    controller_state_topic: str | None = None       # control_msgs/JointTrajectoryControllerState of the arm's controller (holding evidence)

    @property
    def real_complete(self) -> bool:
        return all((self.controller, self.hardware_component, self.hardware_state_topic, self.physical_arm, self.robot_ips,
                    self.move_joint_action, self.planning_group, self.controller_state_topic))

    @property
    def trajectory_topic(self) -> str:
        return self.action.rsplit("/", 1)[0] + "/joint_trajectory"


@dataclass(frozen=True)
class Target:
    name: str
    ros_domain_id: int
    ros_localhost_only: int
    expected_hardware: str
    allow_motion: bool
    arms: dict = field(default_factory=dict)          # arm name -> ArmSpec
    stack_launch: tuple | None = None
    recorder: tuple | None = None
    controller_manager: str = "/controller_manager"
    robot_description_topic: str = "/robot_description"
    collision_check: dict | None = None        # None = not configured (mock: the check is skipped; real: real_ready needs it)
    other_command_sources: dict = field(default_factory=lambda: dict(DEFAULT_SOURCES))
    limits: dict = field(default_factory=lambda: dict(LIMIT_DEFAULTS))
    allow_script_runs: bool = False            # the colleague's terminal script may be started from the page with a mode that moves the arm (script_run.py); unrelated to allow_motion

    @property
    def is_mock(self) -> bool:
        return self.expected_hardware == MOCK_PLUGIN

    @property
    def kind(self) -> str:
        return "mock" if self.is_mock else "real"

    def real_problems(self) -> list:
        """Why this (non-mock) target is not complete for real motion; [] = real_ready."""
        out = []
        missing_arms = [a for a in ARMS if a not in self.arms]
        if missing_arms:
            out.append(f"a real target must define both arms of the cell: missing {missing_arms}")     # F7
        for a, spec in self.arms.items():
            if not spec.real_complete:
                miss = [k for k in sorted(_ARM_REAL_KEYS) if not getattr(spec, k)]
                out.append(f"arm {a}: missing {miss}")
        phys = [s.physical_arm for s in self.arms.values() if s.physical_arm]
        if len(phys) != len(set(phys)):
            out.append(f"physical_arm values are not unique: {phys}")
        if not (self.collision_check and self.collision_check.get("required") is True):
            out.append("collision_check.required must be true")
        else:
            miss = [a for a in self.arms if a not in (self.collision_check.get("canary") or {})]
            if miss:
                out.append(f"collision_check.canary missing for {miss} (a joint state a working scene must report invalid)")
        return out

    @property
    def real_ready(self) -> bool:
        return not self.is_mock and not self.real_problems()

    def physical_arms(self) -> dict:
        return {a: s.physical_arm for a, s in self.arms.items()}

    def can_start_stack(self) -> bool:
        """The hub's child-process stack (mock only)."""
        return self.is_mock and bool(self.stack_launch) and self.allow_motion and self.ros_domain_id != REAL_DOMAIN

    def can_start_real_stack(self) -> bool:
        """The "Start the real robot driver" button (its own systemd unit): a real target with a plain ``ros2 launch`` stack_launch; not tied to allow_motion."""
        return not self.is_mock and real_stack_argv_ok(self.stack_launch)


def real_stack_argv_ok(argv) -> bool:
    """The only argv a real target may carry: a plain ``ros2 launch <package> <file> [arg:=value ...]`` list (no shell, no wrapper, no flags)."""
    return (isinstance(argv, (list, tuple)) and len(argv) >= 4 and argv[0] == "ros2" and argv[1] == "launch"
            and all(isinstance(x, str) and x and not x.startswith("-") and "\n" not in x and "\0" not in x for x in argv[2:])
            and not any(x in ("bash", "sh", "-c") for x in argv))


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def _str_list(v, what: str, allow_none: bool) -> tuple | None:
    if v is None:
        if allow_none:
            return None
        raise TargetError(f"{what} is required")
    if not (isinstance(v, list) and v and all(isinstance(x, str) and x for x in v)):
        raise TargetError(f"{what} must be a non-empty list of non-empty strings (argv), got {v!r}")
    return tuple(v)


def _parse_arm(tname: str, arm: str, d) -> ArmSpec:
    where = f"targets.{tname}.arms.{arm}"
    if not isinstance(d, dict):
        raise TargetError(f"{where} must be a mapping")
    unknown = set(d) - _ARM_KEYS - _ARM_REAL_KEYS
    if unknown:
        raise TargetError(f"{where}: unknown key(s) {sorted(unknown)}")
    missing = _ARM_KEYS - set(d)
    if missing:
        raise TargetError(f"{where}: missing key(s) {sorted(missing)}")
    action, topic = d["action"], d["state_topic"]
    names = _str_list(d["joint_names"], f"{where}.joint_names", False)
    if not (isinstance(action, str) and action.startswith("/") and action.endswith("/follow_joint_trajectory") and arm in action):
        raise TargetError(f"{where}.action must be a /{arm}_.../follow_joint_trajectory action of this arm, got {action!r}")
    if not (isinstance(topic, str) and topic.startswith("/")):
        raise TargetError(f"{where}.state_topic must be an absolute topic name")
    if list(names) != [f"{arm}_joint{i}" for i in range(1, 7)]:
        raise TargetError(f"{where}.joint_names must be {arm}_joint1..6 in order, got {list(names)}")
    real = {}
    for k in ("controller", "hardware_component", "hardware_state_topic", "move_joint_action", "planning_group", "controller_state_topic"):
        if k in d:
            if not (isinstance(d[k], str) and d[k]):
                raise TargetError(f"{where}.{k} must be a non-empty string")
            real[k] = d[k]
    for k in ("hardware_state_topic", "move_joint_action", "controller_state_topic"):
        if k in real and not real[k].startswith("/"):
            raise TargetError(f"{where}.{k} must be an absolute name")
    if "controller" in real and (arm not in real["controller"] or ("/" + real["controller"] + "/") not in action):
        raise TargetError(f"{where}.controller {real['controller']!r} must be the controller of the action {action!r}")
    if "controller_state_topic" in real and "controller" in real and ("/" + real["controller"] + "/") not in real["controller_state_topic"] + "/":
        raise TargetError(f"{where}.controller_state_topic must be a topic of the arm's controller")
    if "hardware_component" in real and arm not in real["hardware_component"]:
        raise TargetError(f"{where}.hardware_component must belong to {arm}")
    if "planning_group" in real and arm not in real["planning_group"]:
        raise TargetError(f"{where}.planning_group must belong to {arm}")
    if "move_joint_action" in real and arm.split("_", 1)[1] not in real["move_joint_action"]:
        raise TargetError(f"{where}.move_joint_action must belong to the {arm} side")
    if "physical_arm" in d:
        if d["physical_arm"] not in ("left", "right"):
            raise TargetError(f"{where}.physical_arm must be left or right")
        real["physical_arm"] = d["physical_arm"]
    if "robot_ips" in d:
        ips = d["robot_ips"]
        if not (isinstance(ips, list) and ips and all(isinstance(x, str) for x in ips)):
            raise TargetError(f"{where}.robot_ips must be a non-empty list of IPv4 address strings")
        try:
            for x in ips:
                ipaddress.IPv4Address(x)
        except ValueError as e:
            raise TargetError(f"{where}.robot_ips: {e}") from None
        real["robot_ips"] = tuple(ips)
    return ArmSpec(action, names, topic, **real)


def _parse_target_blocks(where: str, d: dict) -> dict:
    out = {}
    cm = d.get("controller_manager", "/controller_manager")
    if not (isinstance(cm, str) and cm.startswith("/") and len(cm) > 1 and not cm.endswith("/")):
        raise TargetError(f"{where}.controller_manager must be an absolute namespace such as /controller_manager")
    out["controller_manager"] = cm
    rd = d.get("robot_description_topic", "/robot_description")
    if not (isinstance(rd, str) and rd.startswith("/") and len(rd) > 1):
        raise TargetError(f"{where}.robot_description_topic must be an absolute topic name")
    out["robot_description_topic"] = rd
    if "collision_check" in d:
        c = d["collision_check"]
        if not isinstance(c, dict) or set(c) - _COLLISION_KEYS:
            raise TargetError(f"{where}.collision_check must be a mapping with keys {sorted(_COLLISION_KEYS)}")
        c = {**DEFAULT_COLLISION, **c}
        if not (isinstance(c["service"], str) and c["service"].startswith("/")):
            raise TargetError(f"{where}.collision_check.service must be an absolute service name")
        if not isinstance(c["required"], bool):
            raise TargetError(f"{where}.collision_check.required must be true or false")
        if not (_is_num(c["step_deg"]) and 0.05 <= c["step_deg"] <= 2.0):
            raise TargetError(f"{where}.collision_check.step_deg must be a number in 0.05..2.0")
        if "canary" in c:
            cn = c["canary"]
            arms_d = d.get("arms") or {}
            if not (isinstance(cn, dict) and set(cn) <= set(arms_d)):
                raise TargetError(f"{where}.collision_check.canary must map arm names of this target to joint lists")
            for a, v in cn.items():
                if not (isinstance(v, list) and len(v) == 6 and all(_is_num(x) and abs(x) <= 7.0 for x in v)):
                    raise TargetError(f"{where}.collision_check.canary.{a} must be 6 joint values in rad")
            c["canary"] = {a: [float(x) for x in v] for a, v in cn.items()}
        out["collision_check"] = c
    if "other_command_sources" in d:
        o = d["other_command_sources"]
        if not isinstance(o, dict) or set(o) - _SOURCES_KEYS:
            raise TargetError(f"{where}.other_command_sources must be a mapping with keys {sorted(_SOURCES_KEYS)}")
        o2 = {}
        for k in _SOURCES_KEYS:
            v = o.get(k, list(DEFAULT_SOURCES[k]))
            if not (isinstance(v, list) and all(isinstance(x, str) and x.startswith("/") for x in v)):
                raise TargetError(f"{where}.other_command_sources.{k} must be a list of absolute node names")
            o2[k] = tuple(v)
        out["other_command_sources"] = o2
    if "limits" in d:
        lim = d["limits"]
        if not isinstance(lim, dict) or set(lim) - set(LIMIT_DEFAULTS):
            raise TargetError(f"{where}.limits must be a mapping with keys {sorted(LIMIT_DEFAULTS)}")
        lim = {**LIMIT_DEFAULTS, **lim}
        for k, v in lim.items():
            if not (_is_num(v) and v > 0):
                raise TargetError(f"{where}.limits.{k} must be a positive number")
        if lim["speed_max"] > 1.0 or lim["speed_default"] > lim["speed_max"]:
            raise TargetError(f"{where}.limits: speed_default <= speed_max <= 1.0 required")
        if lim["approach_vel"] > 0.35 or lim["approach_max_deg"] > 180.0 or lim["enable_ttl_s"] > 3600.0:
            raise TargetError(f"{where}.limits: approach_vel <= 0.35, approach_max_deg <= 180, enable_ttl_s <= 3600 required")
        out["limits"] = {k: float(v) for k, v in lim.items()}
    return out


def parse_target(name: str, d) -> Target:
    where = f"targets.{name}"
    if not isinstance(d, dict):
        raise TargetError(f"{where} must be a mapping")
    unknown = set(d) - _TARGET_KEYS
    if unknown:
        raise TargetError(f"{where}: unknown key(s) {sorted(unknown)}")
    missing = _REQUIRED - set(d)
    if missing:
        raise TargetError(f"{where}: missing key(s) {sorted(missing)}")
    dom, lo, hw, motion = d["ros_domain_id"], d["ros_localhost_only"], d["expected_hardware"], d["allow_motion"]
    if not (_is_int(dom) and 0 <= dom <= 232):
        raise TargetError(f"{where}.ros_domain_id must be an integer 0..232, got {dom!r}")
    if not (_is_int(lo) and lo in (0, 1)):
        raise TargetError(f"{where}.ros_localhost_only must be 0 or 1, got {lo!r}")
    if not (isinstance(hw, str) and hw.strip()):
        raise TargetError(f"{where}.expected_hardware must be a non-empty string")
    if not isinstance(motion, bool):
        raise TargetError(f"{where}.allow_motion must be true or false, got {motion!r}")
    arms_d = d["arms"]
    if not (isinstance(arms_d, dict) and arms_d and set(arms_d) <= set(ARMS)):
        raise TargetError(f"{where}.arms must be a mapping with keys from {ARMS}")
    arms = {a: _parse_arm(name, a, v) for a, v in arms_d.items()}
    stack = _str_list(d.get("stack_launch"), f"{where}.stack_launch", True)
    recorder = _str_list(d.get("recorder"), f"{where}.recorder", True)
    is_mock = hw == MOCK_PLUGIN
    if is_mock and dom == REAL_DOMAIN:
        raise TargetError(f"{where}: a mock-hardware target must not use ROS domain {REAL_DOMAIN} (the real robot's domain)")
    if is_mock and lo != 1:
        raise TargetError(f"{where}: a mock-hardware target must have ros_localhost_only 1")
    if stack is not None and not is_mock and not real_stack_argv_ok(stack):
        raise TargetError(f"{where}: stack_launch of a real target must be a plain `ros2 launch <package> <file> [arg:=value ...]` list "
                          "(no shell, no bash -c)")
    asr = d.get("allow_script_runs", False)
    if not isinstance(asr, bool):
        raise TargetError(f"{where}.allow_script_runs must be true or false, got {asr!r}")
    tg = Target(name, dom, lo, hw, motion, arms, stack, recorder, allow_script_runs=asr, **_parse_target_blocks(where, d))
    if motion and not is_mock and tg.real_problems():
        raise TargetError(f"{where}: allow_motion is true but the target is not real_ready: " + "; ".join(tg.real_problems()))
    return tg


def parse_targets(data) -> dict:
    if not isinstance(data, dict):
        raise TargetError("the targets file must be a mapping with a 'targets' key")
    unknown = set(data) - {"targets"}
    if unknown:
        raise TargetError(f"unknown top-level key(s) {sorted(unknown)}")
    tg = data.get("targets")
    if not (isinstance(tg, dict) and tg):
        raise TargetError("'targets' must be a non-empty mapping")
    return {str(n): parse_target(str(n), d) for n, d in tg.items()}


def load_targets(path=DEFAULT_CONFIG) -> dict:
    """name -> Target, validated.  Raises TargetError (also for unreadable / unparsable files)."""
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError) as e:
        raise TargetError(f"cannot read {path}: {e}") from e
    return parse_targets(data)


def get_target(targets: dict, name: str) -> Target:
    if name not in targets:
        raise TargetError(f"unknown target {name!r} (have {sorted(targets)})")
    return targets[name]


def env_for(target: Target, base: dict | None = None) -> dict:
    """Full environment for a process that talks to `target`: ROS_DOMAIN_ID and ROS_LOCALHOST_ONLY always set from the
    target (an inherited value is never used), ROS_DISCOVERY_SERVER removed (it would bypass the domain)."""
    env = dict(os.environ if base is None else base)
    env.pop("ROS_DISCOVERY_SERVER", None)
    env["ROS_DOMAIN_ID"] = str(target.ros_domain_id)
    env["ROS_LOCALHOST_ONLY"] = str(target.ros_localhost_only)
    return env


def env_problems(target: Target, env=None) -> list:
    """Why `env` (default: this process) is not exactly the target's ROS environment; [] if it is."""
    env = os.environ if env is None else env
    out = []
    if env.get("ROS_DOMAIN_ID") != str(target.ros_domain_id):
        out.append(f"ROS_DOMAIN_ID is {env.get('ROS_DOMAIN_ID')!r}, target {target.name} needs {target.ros_domain_id}")
    if env.get("ROS_LOCALHOST_ONLY") != str(target.ros_localhost_only):
        out.append(f"ROS_LOCALHOST_ONLY is {env.get('ROS_LOCALHOST_ONLY')!r}, target {target.name} needs {target.ros_localhost_only}")
    if env.get("ROS_DISCOVERY_SERVER"):
        out.append("ROS_DISCOVERY_SERVER is set (discovery would bypass the domain)")
    return out


def motion_problems(target: Target, env=None) -> list:
    """Everything that forbids commanding a goal for this target right now (empty = allowed)."""
    out = []
    if not target.allow_motion:
        out.append(f"target {target.name} does not allow motion")
    if target.is_mock and target.ros_domain_id == REAL_DOMAIN:
        out.append(f"mock target on ROS domain {REAL_DOMAIN} (the real robot's domain)")
    if not target.is_mock and target.real_problems():
        out.append(f"target {target.name} is not real_ready: " + "; ".join(target.real_problems()))
    return out + env_problems(target, env)
