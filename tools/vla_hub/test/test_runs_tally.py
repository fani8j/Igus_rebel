"""Results per model (runs.model_tally, built with the catalog): script runs that moved the arm counted by outcome and flap, observe-only runs as their
own number, nothing guessed (no rating = not rated, no flap = no flap)."""
import json

import pytest

from test_runs_hub_scripts import guide_globs, hub_run
from vla_hub import runs as rn
from vla_hub.catalog import Catalog


def terminal_log(world, name, goal=None, execute=True, folder="modelX", n=3):
    d = world.groot / "guides" / folder / "real_infer_logs"
    d.mkdir(parents=True, exist_ok=True)
    args = {"model_type": "segmented", "instruction": None, "execute": execute, "arm_prefix": "arm_right_", "fps": 15.0}
    if goal is not None:
        args["goal_sequence"] = goal
    lines = [json.dumps({"args": args})] + [json.dumps({"n": i, "steps": 8 * i, "inf_ms": 100, "q": [0.1 * i] * 6}) for i in range(1, n + 1)]
    (d / f"{name}.jsonl").write_text("\n".join(lines) + "\n")
    return f"{name}"


def tally_of(cat, mid="modelX"):
    return next(m for m in cat.list_models() if m["id"] == mid)["script_tally"]


@pytest.fixture
def cat(world):
    return Catalog(world.config(real_infer_log_globs=guide_globs(world.groot)))


def build(world, cat):
    hub_run(world, run="20261116_120000", bag=False, name="real_infer_20261116_120001.jsonl")                       # moved, flap LidBack
    hub_run(world, run="20261116_130000", bag=False, name="real_infer_20261116_130001.jsonl")                       # moved, flap LidBack
    hub_run(world, run="20261116_140000", bag=False, moves=False, name="real_infer_20261116_140001.jsonl")         # observe only
    hub_run(world, run="20261116_150000", bag=False, log=False, end_kind="failed_to_start")                         # never started
    terminal_log(world, "real_infer_20261117_100000", goal="LidFront")
    terminal_log(world, "real_infer_20261117_110000", goal="LidFront,LidBack")
    terminal_log(world, "real_infer_20261117_120000", goal=None)                                                     # a clean model: no flap
    terminal_log(world, "real_infer_20261117_130000", goal="LidFront", execute=False)                                # terminal observe-only
    cat.update_sidecar("runs", "real_infer_20261116_120001", {"outcome": "success"})
    cat.update_sidecar("runs", "real_infer_20261116_130001", {"outcome": "fail"})
    cat.update_sidecar("runs", "real_infer_20261117_100000", {"outcome": "partial"})
    cat.update_sidecar("runs", "real_infer_20261117_120000", {"outcome": "success"})
    cat.update_sidecar("runs", "real_infer_20261116_140001", {"outcome": "success"})                                 # an observe-only run rated: still not counted


def test_counts_by_outcome_and_flap_from_hub_runs_and_terminal_logs(world, cat):
    build(world, cat)
    t = tally_of(cat)
    assert t["moved"] == 5 and t["observe_only"] == 2 and t["not_started"] == 1 and t["guessed_link"] == 0
    assert t["totals"] == {"success": 2, "partial": 1, "fail": 1, "not_rated": 1}
    by = {f["flap"]: f for f in t["flaps"]}
    assert list(by) == ["LidBack", "LidFront", "LidFront,LidBack", None]                       # sorted, "no flap" last
    assert by["LidBack"] == {"flap": "LidBack", "success": 1, "partial": 0, "fail": 1, "not_rated": 0, "total": 2}      # the hub runs' spec flaps
    assert by["LidFront"]["partial"] == 1 and by["LidFront"]["total"] == 1                       # terminal log: goal_sequence of its args line
    assert by["LidFront,LidBack"]["not_rated"] == 1 and by["LidFront,LidBack"]["total"] == 1     # a sequence is one key, never split or guessed
    assert by[None] == {"flap": None, "success": 1, "partial": 0, "fail": 0, "not_rated": 0, "total": 1}                # no flap named: no flap
    y = tally_of(cat, "modelY")                                                                    # the fixture's old terminal log: linked by the --model-type guess
    assert y["moved"] == 1 and y["guessed_link"] == 1 and y["totals"]["not_rated"] == 1 and y["flaps"][0]["flap"] == "LidFront,LidBack"
    assert tally_of(cat, "runA-10k")["moved"] == 0 and tally_of(cat, "runA-10k")["flaps"] == []
    assert cat.model_detail("modelX")["script_tally"] == t                                         # the model page carries the same numbers


def test_the_tally_follows_a_rating_and_matches_the_runs_page_filter(world, cat):
    build(world, cat)
    cat.update_sidecar("runs", "real_infer_20261117_110000", {"outcome": "partial"})
    t = tally_of(cat)
    assert t["totals"] == {"success": 2, "partial": 2, "fail": 1, "not_rated": 0}
    rows = [r for r in cat.list_runs() if r["model_id"] == "modelX" and r["kind"] == "gr00t_real_infer"]
    assert len(rows) == t["moved"] + t["observe_only"] + t["not_started"]                         # every row of the filtered Runs page is one of the numbers


def test_nothing_is_guessed_in_the_pure_function():
    runs = [
        {"id": "a", "kind": "gr00t_real_infer", "model_id": "m", "mode": "execute", "goal_sequence": ["LidFront", "LidBack"]},
        {"id": "b", "kind": "gr00t_real_infer", "model_id": "m", "mode": "execute", "goal_sequence": " "},                   # blank: no flap
        {"id": "c", "kind": "gr00t_real_infer", "model_id": "m", "mode": "execute", "script_run": {"flaps": ["LidRight"]}, "goal_sequence": "LidFront"},
        {"id": "d", "kind": "gr00t_real_infer", "model_id": "m", "mode": "execute", "script_run": {"flaps": None}, "goal_sequence": "LidFront"},
        {"id": "e", "kind": "gr00t_real_infer", "model_id": "m", "mode": None},                                                  # unknown mode: not counted
        {"id": "f", "kind": "gr00t_real_infer", "model_id": "m", "mode": "execute", "model_link": "seed"},
        {"id": "g", "kind": "rollout", "model_id": "m", "mode": "execute"},                                                      # another kind
        {"id": "h", "kind": "gr00t_real_infer", "model_id": "other", "mode": "execute"},
    ]
    t = rn.model_tally(runs, "m", lambda rid: {"a": "success", "b": "bogus", "c": "fail"}.get(rid, "unknown"))
    assert t["moved"] == 5 and t["observe_only"] == 0 and t["guessed_link"] == 1
    assert t["totals"] == {"success": 1, "partial": 0, "fail": 1, "not_rated": 3}
    by = {f["flap"]: f for f in t["flaps"]}
    assert by["LidFront,LidBack"]["success"] == 1 and by["LidRight"]["fail"] == 1 and by["LidFront"]["not_rated"] == 1       # the hub spec wins over the log; no spec flaps -> the log's
    assert by[None]["total"] == 2                                                                                           # b (blank) and f (nothing)


def test_it_is_built_once_per_catalog_build_not_per_request(world):
    calls = []
    orig = rn.model_tally
    rn.model_tally = lambda *a, **k: (calls.append(a[1]), orig(*a, **k))[1]
    try:
        c = Catalog(world.config(real_infer_log_globs=guide_globs(world.groot)), memo_ttl_s=300.0)
        c.list_models()
        n = len(calls)
        assert n == len(c.list_models()) > 0
        for _ in range(10):
            c.list_models(); c.list_runs(); c.model_detail("modelX")
        assert len(calls) == n
        c.update_sidecar("runs", "20261110_100000", {"outcome": "success"})
        c.list_models()
        assert len(calls) == 2 * n
    finally:
        rn.model_tally = orig
