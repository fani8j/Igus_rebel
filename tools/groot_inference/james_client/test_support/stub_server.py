#!/usr/bin/env python3
"""Stub GR00T policy server for gr00t_real_infer.py (adapted from ../../stub_policy_server.py: same ZeroMQ ROUTER + msgpack-numpy
wire protocol; endpoints ping / reset / kill / get_action). Differences: video keys head + wrist_right, and the reply carries
single_arm (1,16,6) absolute joints AND eef_9d (1,16,9) computed with rebel_fk from the chunk.

Modes (--mode), all relative to the CURRENT state received in the observation (the chunk "drifts slowly from the current state"):
  drift   every joint moves by --dir * --speed rad/s (15 Hz steps), default dir = [1, 0.3, -0.3, 0, 0, 1]
  j2up    joint2 ramps up at --j2-speed rad/s until it crosses the --max-j2 floor of the client (others hold)
  static  16 x the current state (no motion) -> client stall stop
  nan     drift with a NaN in step 4
  oor     joint1 pushed far outside the training range (outside_training_range)
"""
import argparse
import io
import sys
import time
import traceback
from pathlib import Path

import msgpack
import msgpack_numpy as mnp
import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rebel_fk import eef_9d  # noqa: E402

FPS = 15.0
CHUNK = 16


def decode_hook(obj):
    if isinstance(obj, dict):
        m = obj.get("__ndarray_class__", obj.get(b"__ndarray_class__"))
        if m:
            return np.load(io.BytesIO(obj.get("as_npy", obj.get(b"as_npy"))), allow_pickle=False)
    return mnp.decode(obj)


def check_observation(obs):
    for k in ("head", "wrist_right"):
        v = obs["video"][k]
        assert isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.shape == (1, 1, 480, 640, 3), f"video {k}: {getattr(v, 'shape', v)}"
    s = obs["state"]["single_arm"]
    assert s.dtype == np.float32 and s.shape == (1, 1, 6) and np.isfinite(s).all()
    e = obs["state"].get("eef_9d")
    assert e is not None and e.shape == (1, 1, 9), "state eef_9d missing"
    lang = obs["language"]["annotation.human.task_description"]
    assert isinstance(lang[0][0], str)


def make_chunk(mode, state, a):
    k = np.arange(1, CHUNK + 1)[:, None]
    chunk = np.tile(state, (CHUNK, 1))
    if mode in ("drift", "nan"):
        chunk = state + np.asarray(a.dir) * a.speed * k / FPS
        if mode == "nan":
            chunk[3, 2] = np.nan
    elif mode == "j2up":
        chunk[:, 1] = state[1] + a.j2_speed * k[:, 0] / FPS
    elif mode == "oor":
        chunk[:, 0] = state[0] + 0.02 * k[:, 0] + 2.0
    return chunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="drift", choices=["drift", "j2up", "static", "nan", "oor"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--speed", type=float, default=0.08)
    ap.add_argument("--dir", type=lambda s: [float(v) for v in s.split(",")], default=[1, 0.3, -0.3, 0, 0, 1])
    ap.add_argument("--j2-speed", type=float, default=0.5)
    a = ap.parse_args()
    ctx = zmq.Context()
    sock = ctx.socket(zmq.ROUTER)
    sock.bind(f"tcp://{a.host}:{a.port}")
    print(f"stub server mode={a.mode} on tcp://{a.host}:{a.port}", flush=True)
    n = 0
    running = True
    while running:
        frames = sock.recv_multipart()
        if len(frames) < 3 or frames[-2] != b"":
            continue
        env = frames[:-1]
        try:
            req = msgpack.unpackb(frames[-1], object_hook=decode_hook, raw=False)
            ep = req.get("endpoint")
            if ep == "ping":
                res = {"status": "ok", "message": "stub server"}
            elif ep == "reset":
                res = {}
            elif ep == "kill":
                running, res = False, {}
            elif ep == "get_action":
                obs = req["data"]["observation"]
                check_observation(obs)
                state = obs["state"]["single_arm"][0, 0].astype(np.float64)
                n += 1
                chunk = make_chunk(a.mode, state, a)
                eef = eef_9d(np.nan_to_num(chunk))[None].astype(np.float32)
                res = [{"single_arm": chunk.astype(np.float32)[None], "eef_9d": eef}, {"stub": True, "n": n}]
            else:
                raise ValueError(f"unknown endpoint {ep}")
            sock.send_multipart(env + [msgpack.packb(res, default=mnp.encode)])
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            sock.send_multipart(env + [msgpack.packb({"error": str(e)}, default=mnp.encode)])
    sock.close(linger=500)
    ctx.term()


if __name__ == "__main__":
    main()
