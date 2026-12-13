"""Drives the REAL Gr00tClient + policy_core against fake_policy_server.py (client venv python).  Prints one JSON line.

    policy_client_driver.py PORT SCENARIO     SCENARIO = pass | gate_fail | nan | slow | silent | stop_in_flight
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

HUB = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HUB))
from vla_hub.robot import policy_core as P  # noqa: E402

port, scenario = int(sys.argv[1]), sys.argv[2]
cfg = P.load_policy_config(HUB.parent / "groot_inference" / "rollout_config_turbovla_right.yaml")
cfg["model"]["recorder_size"] = [64, 48]
Rm = P.rollout()
client = Rm.Gr00tClient("127.0.0.1", port, 2.0)
pol = P.ChunkPolicy(cfg, np.array([[-3.0, 3.0]] * 6))
q = np.array([-0.349, 0.407, 1.118, 0.293, -0.962, 0.153])
vid = {"head": np.zeros((224, 224, 3), np.uint8), "wrist_left": np.zeros((224, 224, 3), np.uint8)}
out = {"scenario": scenario}
stop = threading.Event()
t0 = time.monotonic()
try:
    obs = pol.observation(vid, q, "x", pol.next_step)
    if scenario == "stop_in_flight":
        threading.Timer(0.3, stop.set).start()
    try:
        action, info, secs = P.run_inference(client, obs, stop, lambda dt: time.sleep(dt), 1.0 if scenario == "silent" else 5.0, 0)
        res = pol.evaluate(action, info, q, pol.next_step)
        out.update(ok=res["ok"], failed=[g["name"] for g in res["gates"] if not g["ok"]], secs=round(secs, 2), n_points=None if res["points"] is None else len(res["points"]))
    except P.Stopped:
        out.update(stopped=True)
    except Exception as e:                                    # noqa: BLE001
        out.update(error=type(e).__name__, message=str(e)[:120])
finally:
    out["wall"] = round(time.monotonic() - t0, 2)
    client.close()
    print(json.dumps(out), flush=True)
