#!/usr/bin/env python3
"""replay_eef_logs.py -- replay the real EEF runs of 2026-11-09 (james_client/gr00t_real_infer.py logs, `real_infer_logs/*.jsonl`) through the
UNIFIED gates and compare with what the EEF client's own safety functions decide on the same data.

For every logged query (it holds `q`, the joints before the query, and `chunk` = the executed rows after the EEF client's own sanitising, or
`chunk_raw` when it stopped) both are evaluated with the run's own flags (`args` line: --max-start-dev, --max-step-rad; the other guards at the
EEF client's defaults):
  EEF client : sanitize_chunk(...) + check_chunk(...) from james_client/gr00t_real_infer.py  -> stopped (StopRun reason) or accepted
  unified    : evaluate_gates(...) with a given rollout config's gates (default rollout_config_right_mocap_eef_clean.yaml), on the logged rows
               (the logs hold the 8 executed rows; the 16-row gates see those 8)
Counts: accepted by both, refused by both, refused only by the unified gates (stricter), refused only by the EEF client (= a BUG: must be 0).

    python3 replay_eef_logs.py [--logs DIR] [--config FILE] [--json-out FILE]
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
URDF = HERE.parents[1] / "src" / "igus_rebel_description" / "urdf" / "igus_rebel2.urdf"
DEFAULT_LOGS = Path("/media/farhan/My Passport/igus_nvidia/groot/inference_code_20261109/rebel_flap_gr00t/real_infer_logs")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def urdf_limits(path=URDF):
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    out = []
    for i in range(1, 7):
        j = next(j for j in root.findall("joint") if j.get("name") == f"joint{i}")
        out.append((float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))))
    return np.array(out)


def queries(logs: Path):
    for f in sorted(logs.glob("*.jsonl")):
        args = None
        for ln in f.read_text().splitlines():
            d = json.loads(ln)
            if "args" in d:
                args = d["args"]
            elif "chunk" in d or "chunk_raw" in d:
                yield f.name, args, d


def replay(logs, cfg, limits, eefc, rollout=None):
    """-> dict of counts + examples.  cfg = a loaded rollout config of an EEF model."""
    R = rollout or _load(HERE / "groot_ros_rollout.py", "gr_replay")
    lo, hi = eefc.load_train_range(None)
    g, tr = cfg["gates"], cfg["training_range"]
    out = {"queries": 0, "accepted_by_both": 0, "refused_by_both": 0, "refused_only_by_unified": 0, "refused_only_by_eef_client": 0,
           "examples_only_eef": [], "unified_gate_counts": {}, "unified_only_gate_counts": {}, "eef_client_reasons": {}, "runs": {}, "gap_cm": []}
    for name, args, d in queries(Path(logs)):
        args = args or {}
        q = np.asarray(d["q"], float)
        chunk = np.asarray(d.get("chunk_raw", d.get("chunk")), float)
        horizon = len(chunk)
        stopped, why = False, None
        try:      # the EEF client sanitises the model output FIRST (the logged `chunk` is already sanitised, `chunk_raw` the raw rows)
            ch, _ = eefc.sanitize_chunk(chunk, chunk, max_j2=args.get("max_j2", 1.55), train_lo=lo, train_hi=hi, margin=args.get("train_margin", 0.05), limits=limits)
            eefc.check_chunk(q, ch, args.get("max_start_dev", 0.3), args.get("max_step_rad", 0.15))
        except eefc.StopRun as e:
            stopped, why = True, e.reason
        if "stop" in d:                       # a patched-client record that ended the run itself
            stopped, why = True, d["stop"]
        # the unified gates: the same data, the config's gates / limits (the run's own --max-start-dev / --max-step-rad are NOT used: a
        # fixed, stricter-or-equal config is what the unified client applies)
        gates = R.evaluate_gates(chunk, q, limits, g, tr["min"], tr["max"], horizon)
        bad = [x["name"] for x in gates if not x["ok"]]
        refused = bool(bad)
        out["queries"] += 1
        run = out["runs"].setdefault(name, {"queries": 0, "refused_by_unified": 0, "refused_by_eef": 0})
        run["queries"] += 1
        run["refused_by_unified"] += int(refused)
        run["refused_by_eef"] += int(stopped)
        if isinstance(d.get("eef_gap_cm"), (int, float)):
            out["gap_cm"].append(float(d["eef_gap_cm"]))
        for b in bad:
            out["unified_gate_counts"][b] = out["unified_gate_counts"].get(b, 0) + 1
        if stopped:
            out["eef_client_reasons"][why] = out["eef_client_reasons"].get(why, 0) + 1
        if stopped and refused:
            out["refused_by_both"] += 1
        elif stopped:
            out["refused_only_by_eef_client"] += 1
            out["examples_only_eef"].append({"log": name, "n": d.get("n"), "why": why})
        elif refused:
            out["refused_only_by_unified"] += 1
            for b in bad:
                out["unified_only_gate_counts"][b] = out["unified_only_gate_counts"].get(b, 0) + 1
        else:
            out["accepted_by_both"] += 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default=str(DEFAULT_LOGS))
    ap.add_argument("--config", default=str(HERE / "rollout_config_right_mocap_eef_clean.yaml"))
    ap.add_argument("--json-out")
    a = ap.parse_args(argv)
    R = _load(HERE / "groot_ros_rollout.py", "gr_replay")
    eefc = _load(HERE / "james_client" / "gr00t_real_infer.py", "eef_client_replay")
    cfg = R.load_config(a.config)
    res = replay(a.logs, cfg, urdf_limits(), eefc, R)
    gaps = res.pop("gap_cm")
    res["eef_gap_cm_logged"] = {"n": len(gaps), "median": float(np.median(gaps)) if gaps else None, "p95": float(np.percentile(gaps, 95)) if gaps else None,
                                "max": float(max(gaps)) if gaps else None}
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1))
    return 1 if res["refused_only_by_eef_client"] else 0


if __name__ == "__main__":
    sys.exit(main())
