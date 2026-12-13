"""Scripted fake TurboVLA policy server for the model-run tests (run with the client venv python: zmq + msgpack-numpy).

    fake_policy_server.py --port P --mode pass|gate_fail|nan|slow|silent [--delay S] [--arm 7,13]

pass       a smooth absolute chunk from the received state toward a target (arm channels only; the other channels are 0.7)
gate_fail  the first row is 0.5 rad away from the state (the first_step gate refuses)
nan        a NaN in row 3
slow       like pass, but every get_action answers after --delay seconds
silent     ping / modality answer, get_action NEVER answers (the client must time out / be interrupted)
Same ROUTER framing as stub_policy_server.py.  Prints "listening" once bound."""
import argparse
import io
import sys
import time

import msgpack
import msgpack_numpy as mnp
import numpy as np
import zmq


def dec(obj):
    if isinstance(obj, dict):
        m = obj.get("__ndarray_class__", obj.get(b"__ndarray_class__"))
        if m:
            return np.load(io.BytesIO(obj.get("as_npy", obj.get(b"as_npy"))), allow_pickle=False)
    return mnp.decode(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--mode", default="pass")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--arm", default="7,13")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.arm.split(","))
    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    sock.bind(f"tcp://127.0.0.1:{a.port}")
    print("listening", flush=True)
    target = np.array([-0.30, 0.55, 1.20, 0.38, -0.88, 0.25])
    while True:
        fr = sock.recv_multipart()
        if len(fr) < 3 or fr[-2] != b"":
            continue
        env, req = fr[:-1], msgpack.unpackb(fr[-1], object_hook=dec, raw=False)
        ep = req.get("endpoint")
        if ep == "ping":
            res = {"status": "ok"}
        elif ep == "reset":
            res = {"status": "ok"}
        elif ep == "kill":
            break
        elif ep == "get_modality_config":
            res = {"backend": "turbovla", "cameras": ["head", "knife", "wrist_left"], "client_cameras": ["head", "wrist_left"], "image_size": [224, 224],
                   "state_dim": 14, "action_dim": 14, "horizon": 30, "control_rate_hz": 30, "arm_channels": [lo, hi]}
        elif ep == "get_action":
            if a.mode == "silent":
                continue
            if a.mode == "slow":
                time.sleep(a.delay)
            obs = req["data"]["observation"]
            q = np.asarray(obs["state"])[lo:hi]
            rows = np.array([q + (target - q) * min(1.0, 0.02 * (i + 1)) for i in range(30)])
            chunk = np.full((30, 14), 0.7)
            chunk[:, lo:hi] = rows
            if a.mode == "gate_fail":
                chunk[:, lo] += 0.5
            if a.mode == "nan":
                chunk[3, lo + 1] = np.nan
            res = [{"actions": chunk}, {"inference_ms": 5.0, "step": int(obs["step"])}]
        else:
            res = {"error": f"unknown endpoint {ep}"}
        sock.send_multipart(env + [msgpack.packb(res, default=mnp.encode)])


if __name__ == "__main__":
    main()
