"""Names on the robot: a read-only look at the ROS graph that proposes the five names of the script card.

The look is a CHILD process (``name_detect_child.py``, one rclpy script) started with exactly the chosen ROS_DOMAIN_ID / ROS_LOCALHOST_ONLY, under
``nice``, with a hard timeout; it lists topics with their types and takes one JointState message to read the joint names.  It never publishes,
never calls a service or action and never sets a parameter.  ``propose`` (pure) turns a graph into a proposal per field; ``check_names`` (pure)
tells which names of a form are not in the graph.  Both are advice for the form: a start never depends on them.

States per field: ``found`` (the asked value exists, or exactly one candidate does: ``value`` is it), ``choose`` (several candidates: nothing is
picked), ``missing`` (nothing suitable: the asked value is kept).  A graph is cached per (domain, localhost) for ``ttl_s``; one look runs at a time
per hub and a look that is already running for the same values is reused (so a status poll must never call ``graph``: only the page's
detection action does)."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

CHILD = str(Path(__file__).resolve().with_name("name_detect_child.py"))
TIMEOUT_S = 8.0
TTL_S = 30.0
DISCOVER_S, MSG_S = 1.5, 3.0
NAME_KEYS = ("joint_states_topic", "arm_prefix", "head_topic", "wrist_topic", "controller")
JOINT_TYPE = "sensor_msgs/msg/JointState"
IMAGE_KIND = {"sensor_msgs/msg/Image": "raw", "sensor_msgs/msg/CompressedImage": "compressed"}
FJT_FEEDBACK = "control_msgs/action/FollowJointTrajectory_FeedbackMessage"
FJT_SUFFIX = "/follow_joint_trajectory"
PREFIX_RE = re.compile(r"^(?:[a-z][a-z0-9_]*_)?$")      # "" is valid: plain joint1..joint6 (single-arm launch)


class GraphError(Exception):
    """The look could not be made (no ROS, timeout, the child failed): the page shows the sentence."""


# ------------------------------------------------------------------------------------------------ the child
def child_env(domain: int, localhost: int, base_env: dict | None = None) -> dict:
    env = dict(os.environ if base_env is None else base_env)
    env.pop("ROS_DISCOVERY_SERVER", None)                            # it would bypass the domain
    env["ROS_DOMAIN_ID"], env["ROS_LOCALHOST_ONLY"] = str(int(domain)), str(int(localhost))
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run_child(domain: int, localhost: int, base_env: dict | None = None, timeout_s: float = TIMEOUT_S, argv: list | None = None) -> dict:
    """The raw graph {"topics", "joints"} of domain / localhost, from a child with exactly that environment.  Raises GraphError."""
    env = child_env(domain, localhost, base_env)
    if argv is None:
        cfg = json.dumps({"discover_s": DISCOVER_S, "msg_s": MSG_S, "max_topics": 6})
        argv = ["nice", "-n", "19", sys.executable, CHILD, cfg]
    try:
        p = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                             start_new_session=True)
    except OSError as e:
        raise GraphError(f"the look at the ROS graph could not be started: {e}") from None
    pgid = p.pid                                                       # the child leads its own session: only this recorded group is signalled
    try:
        out, err = p.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
        try:
            p.communicate(timeout=2.0)
        except Exception:                                               # noqa: BLE001
            pass
        raise GraphError(f"the look at the ROS graph did not finish within {timeout_s:g} s (domain {domain})") from None
    if p.returncode != 0:
        last = (err or "").strip().splitlines()[-1:] or [""]
        raise GraphError(f"the look at the ROS graph failed (exit {p.returncode}): {last[0][:200]}")
    try:
        d = json.loads((out or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise GraphError("the look at the ROS graph gave no answer") from None
    if not isinstance(d, dict):
        raise GraphError("the look at the ROS graph gave no answer")
    if d.get("error"):
        raise GraphError(str(d["error"]))
    topics = d.get("topics")
    if not isinstance(topics, dict):
        raise GraphError("the look at the ROS graph gave no topic list")
    joints = d.get("joints") if isinstance(d.get("joints"), dict) else {}
    return {"topics": {str(k): [str(x) for x in v] for k, v in topics.items() if isinstance(v, list)},
            "joints": {str(k): [str(x) for x in v] for k, v in joints.items() if isinstance(v, list)}}


# ------------------------------------------------------------------------------------------------ cache / one at a time
class _Flight:
    def __init__(self):
        self.event = threading.Event()
        self.result = None


class NameDetector:
    """``graph_fn(domain, localhost) -> raw graph`` (raises GraphError); the default is ``run_child`` with ``base_env()`` as environment."""

    def __init__(self, graph_fn=None, base_env=None, ttl_s: float = TTL_S, clock=time.monotonic, timeout_s: float = TIMEOUT_S):
        self.timeout_s = timeout_s
        self.graph_fn = graph_fn or (lambda d, l: run_child(d, l, base_env() if callable(base_env) else base_env, self.timeout_s))
        self.ttl_s, self.clock = ttl_s, clock
        self._lock = threading.Lock()
        self._serial = threading.Lock()                                # one look at a time per hub
        self._cache, self._inflight = {}, {}
        self._last_error = {}                                          # (dom, loc) -> the failed look; cleared by a good one (never served as a result)
        self.looks = 0                                                 # how many children were really started (tests, diagnostics)

    @staticmethod
    def _finish(dom, loc, raw=None, error=None) -> dict:
        topics = (raw or {}).get("topics") or {}
        return {"domain_id": dom, "localhost_only": loc, "checked_iso": dt.datetime.now().replace(microsecond=0).isoformat(), "error": error,
                "topics": topics, "joints": (raw or {}).get("joints") or {}, "actions": actions_of(topics)}

    def peek(self, dom: int, loc: int) -> dict | None:
        """The cached graph of this (domain, localhost) when it is fresh and without error; never starts a look."""
        with self._lock:
            c = self._cache.get((dom, loc))
            if c and self.clock() - c[0] < self.ttl_s and not c[1].get("error"):
                return c[1]
        return None

    def peek_state(self, dom: int, loc: int) -> tuple:
        """Never starts a look.  ("ok", graph) | ("error", graph) | ("looking", None) | ("none", None): what a start preview may say about the names."""
        with self._lock:
            if (dom, loc) in self._inflight:
                return "looking", None
            c = self._cache.get((dom, loc))
            if c and self.clock() - c[0] < self.ttl_s:
                return "ok", c[1]
            if key_err := self._last_error.get((dom, loc)):
                return "error", key_err
        return "none", None

    def graph(self, dom: int, loc: int, force: bool = False) -> dict:
        key = (dom, loc)
        with self._lock:
            c = self._cache.get(key)
            if c and not force and self.clock() - c[0] < self.ttl_s:
                return c[1]
            fl = self._inflight.get(key)
            leader = fl is None
            if leader:
                fl = self._inflight[key] = _Flight()
        if not leader:                                                 # a look for the same values is running: its answer is ours
            fl.event.wait(self.timeout_s + 10.0)
            return fl.result or self._finish(dom, loc, error="the look at the ROS graph did not finish")
        try:
            with self._serial:
                self.looks += 1
                try:
                    res = self._finish(dom, loc, raw=self.graph_fn(dom, loc))
                except GraphError as e:
                    res = self._finish(dom, loc, error=str(e))
                except Exception as e:                                  # noqa: BLE001
                    res = self._finish(dom, loc, error=f"the look at the ROS graph failed: {type(e).__name__}: {str(e)[:150]}")
            with self._lock:
                if not res["error"]:
                    self._cache[key] = (self.clock(), res)
                    self._last_error.pop(key, None)
                else:
                    self._cache.pop(key, None)
                    self._last_error[key] = res
            fl.result = res
            return res
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            fl.event.set()


# ------------------------------------------------------------------------------------------------ pure logic
def actions_of(topics: dict) -> dict:
    """action name -> action type, from the ``<action>/_action/feedback`` topics (only these are looked at)."""
    out = {}
    for name, types in topics.items():
        if name.endswith("/_action/feedback"):
            for t in types:
                if t.endswith("_FeedbackMessage") and "/action/" in t:
                    out[name[:-len("/_action/feedback")]] = t[:-len("_FeedbackMessage")]
    return out


def prefixes_of(names) -> list:
    """The prefixes P of a joint name list for which P+joint1 .. P+joint6 all exist (valid for the script's --arm-prefix only)."""
    s = set(names)
    out = []
    for n in sorted(s):
        if n.endswith("joint1"):
            p = n[:-len("joint1")]
            if PREFIX_RE.fullmatch(p) and all(f"{p}joint{i}" in s for i in range(1, 7)) and p not in out:
                out.append(p)
    return out


def _f(asked, value, state, cands, reason) -> dict:
    return {"asked": asked, "value": value, "state": state, "candidates": list(cands), "reason": reason, "changed": value != asked}


def _pick(asked, cands, what, where, missing_text) -> dict:
    """The common ending: no candidate -> missing, one -> found (changed), several -> choose."""
    if not cands:
        return _f(asked, asked, "missing", [], missing_text)
    if len(cands) == 1:
        return _f(asked, cands[0], "found", cands, f"the {what} in the field is not {where}; the only one that is: {cands[0]}")
    return _f(asked, asked, "choose", cands, f"the {what} in the field is not {where}; {len(cands)} could be it: choose one")


def propose(graph: dict, asked: dict, side: str | None) -> dict:
    """Per field {asked, value, state, candidates, reason, changed} from ``graph`` (as made by NameDetector) for the values ``asked`` (the form's
    current names, else the model's defaults) of an arm ``side`` ('left' / 'right')."""
    topics, joints, acts = graph.get("topics") or {}, graph.get("joints") or {}, graph.get("actions") or actions_of(graph.get("topics") or {})
    side = side if side in ("left", "right") else None
    out = {}
    # joint states
    a = asked.get("joint_states_topic") or ""
    js = sorted(t for t, ty in topics.items() if JOINT_TYPE in ty)
    if a in js:
        out["joint_states_topic"] = _f(a, a, "found", [a], "this topic exists with type JointState")
    else:
        out["joint_states_topic"] = _pick(a, js, "joint states topic", "a JointState topic on the robot",
                                          "no topic of type sensor_msgs/msg/JointState exists on this domain: is the stack running with these ROS values?")
    jt = out["joint_states_topic"]
    # arm prefix: from the joint names of the joint states topic
    a = asked.get("arm_prefix") or ""
    if jt["state"] == "found":
        names = joints.get(jt["value"])
        src = jt["value"]
        if not names:
            out["arm_prefix"] = _f(a, a, "missing", [], f"no message arrived on {jt['value']} while looking: the joint names are not known")
            names = None
    else:
        names = sorted({n for v in joints.values() for n in v}) or None
        src = "the joint states topics"
        if names is None:
            out["arm_prefix"] = _f(a, a, "missing", [], "no joint names are known: no JointState message was seen")
    prefix_empty = False
    if names is not None:
        ps = prefixes_of(names)
        if ps == [""]:
            out["arm_prefix"] = _f(a, "", "found", [""], f"the joints on {src} have no prefix (single-arm launch)")
        elif a in ps:
            out["arm_prefix"] = _f(a, a, "found", [a], f"joint1..joint6 with this prefix exist in {src}")
        elif not ps:
            out["arm_prefix"] = _f(a, a, "missing", [], f"{src} has no joint1..joint6 set with a valid prefix")
        else:
            cands = [p for p in ps if p and side and side in p]           # a side match wins; "" is never picked by itself over one
            if not cands and "" in ps:
                cands = ps                                                  # no side match: the plain names are one of the choices
            out["arm_prefix"] = _pick(a, cands, "arm prefix", f"in the joint names of {src}",
                                      f"none of the prefixes {', '.join(ps)} contains '{side or '?'}': the model's arm is not on the robot")
        px = out["arm_prefix"]
        if "" in ps and px["state"] == "found" and px["value"] != "":
            px["candidates"] = list(ps)                                     # "" stays visible as another candidate
        prefix_empty = px["state"] == "found" and px["value"] == ""
    # camera topics
    for key, is_wrist in (("head_topic", False), ("wrist_topic", True)):
        a = asked.get(key) or ""
        kind = ("compressed" if a.endswith("/compressed") else "raw") if a else None          # no default known: either kind
        label = "wrist" if is_wrist else "head"
        have = IMAGE_KIND.get(next((t for t in topics.get(a, []) if t in IMAGE_KIND), ""), None)
        if a and have == kind:
            out[key] = _f(a, a, "found", [a], f"this topic exists with an image type ({kind})")
            continue

        def ok(t, ty):
            kinds = {IMAGE_KIND[x] for x in ty if x in IMAGE_KIND}
            if "depth" in t.lower() or not kinds or (kind is not None and kind not in kinds):
                return False
            under = bool(side) and t.startswith(f"/arm_{side}/")
            return under if is_wrist else not t.startswith("/arm_")
        cands = sorted(t for t, ty in topics.items() if ok(t, ty))
        where = f"{'a ' + kind if kind else 'an'} image topic under /arm_{side}/" if is_wrist else f"{'a ' + kind if kind else 'an'} image topic outside the arm namespaces"
        out[key] = _pick(a, cands, f"{label} camera topic", f"on the robot ({where})",
                         f"no {kind + ' ' if kind else ''}image topic {'under /arm_' + str(side) + '/' if is_wrist else 'outside /arm_*'} exists on this domain: is the camera driver running?")
    # controller
    a = asked.get("controller") or ""
    fj = sorted(n for n, t in acts.items() if t == "control_msgs/action/FollowJointTrajectory")
    if a in fj:
        out["controller"] = _f(a, a, "found", [a], "this FollowJointTrajectory action server exists")
    else:
        base = a[:-len(FJT_SUFFIX)].rsplit("/", 1)[-1] if a.endswith(FJT_SUFFIX) else ""
        base = re.sub(r"(arm_)?(left|right)_?", "", base).strip("_")            # the controller's own name without the arm word: arm_right_trajectory_controller -> trajectory_controller
        tier1 = [n for n in fj if side and side in n and base and base in n]
        cands = tier1 or [n for n in fj if side and side in n]
        if not cands and len(fj) == 1 and prefix_empty:
            out["controller"] = _f(a, fj[0], "found", fj, "the only trajectory controller on the robot")
            return out
        out["controller"] = _pick(a, cands, "controller", f"a FollowJointTrajectory action server of the {side or '?'} arm",
                                  f"no FollowJointTrajectory action server with '{side or '?'}' in its name exists on this domain: is the controller loaded?")
    return out


def check_names(graph: dict, names: dict) -> list:
    """The names of a form that are NOT on the robot, as [(key, sentence)]: only what the graph can tell (a prefix is judged only when the joint
    names of its topic were seen)."""
    topics, joints = graph.get("topics") or {}, graph.get("joints") or {}
    acts = graph.get("actions") or actions_of(topics)
    bad = []
    jt = names.get("joint_states_topic")
    if jt and JOINT_TYPE not in topics.get(jt, []):
        bad.append(("joint_states_topic", f"joint states topic {jt} is not on the robot"))
    elif jt and joints.get(jt) and names.get("arm_prefix") is not None and names["arm_prefix"] not in prefixes_of(joints[jt]):
        bad.append(("arm_prefix", f"arm prefix {names['arm_prefix']!r} does not match the joint names on {jt}"))
    for key, label in (("head_topic", "head camera topic"), ("wrist_topic", "wrist camera topic")):
        t = names.get(key)
        if t and not any(x in IMAGE_KIND for x in topics.get(t, [])):
            bad.append((key, f"{label} {t} is not on the robot"))
    c = names.get("controller")
    if c and acts.get(c) != "control_msgs/action/FollowJointTrajectory":
        bad.append(("controller", f"controller {c} is not on the robot"))
    return bad
