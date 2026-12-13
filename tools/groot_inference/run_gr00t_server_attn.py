#!/usr/bin/env python3
"""GR00T N1.7 policy server (same as Isaac-GR00T gr00t/eval/run_gr00t_server.py for a checkpoint) that ALSO
reports, for every get_action, how much the action head attended to each camera.

What is measured
    The N1.7 action head (AlternateVLDiT) alternates cross-attention blocks that may only see the image tokens
    of the VLM backbone with blocks that only see the text/other tokens. Every image-only cross-attention block
    gives a softmax over the image tokens; we average it over heads, query tokens (state + action tokens),
    image blocks and the denoising steps. The image tokens are laid out camera by camera in the order of the
    model's video modality_keys (one Qwen3-VL image per camera, image_grid_thw tokens each), so summing that
    distribution over each camera's tokens gives its share (shares sum to 1), and the per-token values on the
    (h/merge, w/merge) grid give a heatmap per camera.
    Caveat: the image tokens are taken after the backbone LLM layers and the action head's vl_self_attention,
    so a token is "mostly" but not only its own image patch. Read the shares as "which camera's features the
    action head reads", not as pixel saliency.

The actions are unchanged: the original attention processor still computes every output; the weights are
recomputed on the side (extra q/k matmuls only in the image blocks, a few ms).

Protocol: identical to the standard server. get_action returns (action, info); info["attention"] =
    {"cameras": [...], "share": [...], "grids": [[gh, gw], ...], "maps": [[...gh*gw floats...], ...],
     "blocks": n_image_blocks, "calls": n_block_calls}
Clients that ignore info (gr00t_real_infer.py etc.) keep working.

    run_gr00t_server_attn.py --model-path CKPT [--embodiment-tag new_embodiment] [--host H] [--port P]
Run from the Isaac-GR00T repo with its venv (start_server.sh does this when GROOT_ATTN=1).
"""
import argparse

import torch

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.server_client import PolicyServer


class _Store:
    def __init__(self):
        self.reset()
        self.image_mask = None      # (B, S) bool, from the DiT call
        self.grid_thw = None        # (n_images, 3), from the backbone call
        self.checked = {}           # block idx -> relative error of the recomputed output (first call only)

    def reset(self):
        self.acc = None             # (B, S) float32 sum of attention over image-block calls
        self.n = 0
        self.blocks = set()


class _CaptureProcessor:
    """Wraps the existing diffusers attention processor: output from the original one, weights recomputed."""

    def __init__(self, inner, store, idx):
        self.inner, self.store, self.idx = inner, store, idx

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **kwargs):
        out = self.inner(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                         attention_mask=attention_mask, temb=temb, **kwargs)
        st = self.store
        if encoder_hidden_states is None or attention_mask is None or st.image_mask is None:
            return out
        m = attention_mask.bool()
        if m.ndim != 2 or m.shape != st.image_mask.shape:
            return out
        img = st.image_mask
        if not bool((m & img).any()) or bool((m & ~img).any()):
            return out                      # not an image-only cross-attention block
        q = attn.to_q(hidden_states)
        ehs = attn.norm_encoder_hidden_states(encoder_hidden_states) if attn.norm_cross else encoder_hidden_states
        k = attn.to_k(ehs)
        B, T, _ = q.shape
        h = attn.heads
        q = q.view(B, T, h, -1).transpose(1, 2).float()
        k = k.view(B, k.shape[1], h, -1).transpose(1, 2).float()
        s = (q @ k.transpose(-1, -2)) * attn.scale
        s = s.masked_fill(~m[:, None, None, :], float("-inf"))
        P = s.softmax(-1)                           # (B, h, T, S)
        if not self.store.checked.get(self.idx):    # once per block: these weights must reproduce the real output
            v = attn.to_v(ehs).view(B, -1, h, q.shape[-1]).transpose(1, 2).float()
            o = (P @ v).transpose(1, 2).reshape(B, T, -1).to(out.dtype)
            o = attn.to_out[1](attn.to_out[0](o))
            if attn.residual_connection:
                o = o + hidden_states
            o = o / attn.rescale_output_factor
            err = float((o.float() - out.float()).abs().max() / (out.float().abs().max() + 1e-6))
            self.store.checked[self.idx] = err
            print(f"[attn] self-check block {self.idx}: max rel diff {err:.2e} {'OK' if err < 0.05 else 'MISMATCH'}",
                  flush=True)
        p = P.mean(dim=(1, 2))                      # (B, S): mean over heads and query tokens
        st.acc = p if st.acc is None else st.acc + p
        st.n += 1
        st.blocks.add(self.idx)
        return out


def install(policy):
    model = policy.model
    store = _Store()
    dit = model.action_head.model

    def dit_pre(_mod, args, kwargs):
        im = kwargs.get("image_mask")
        bm = kwargs.get("backbone_attention_mask")
        if im is not None:
            store.image_mask = im.bool() & (bm.bool() if bm is not None else True)
    dit.register_forward_pre_hook(dit_pre, with_kwargs=True)

    def bb_pre(_mod, args, kwargs):
        vl = args[0] if args else kwargs.get("vl_input")
        g = vl.get("image_grid_thw") if hasattr(vl, "get") else None
        store.grid_thw = g.detach().cpu() if g is not None else None
    model.backbone.register_forward_pre_hook(bb_pre, with_kwargs=True)

    n = 0
    for idx, block in enumerate(dit.transformer_blocks):
        if getattr(block.attn1, "is_cross_attention", False) or block.attn1.to_k.in_features != block.attn1.to_q.in_features:
            block.attn1.set_processor(_CaptureProcessor(block.attn1.processor, store, idx))
            n += 1
    try:
        merge = int(model.backbone.model.config.vision_config.spatial_merge_size)
    except AttributeError:
        merge = 2
    cams = list(policy.modality_configs["video"].modality_keys)
    print(f"[attn] capture on {n} cross-attention blocks; cameras {cams}; spatial merge {merge}")
    return store, cams, merge


def summarize(store, cams, merge):
    if store.acc is None or store.grid_thw is None or store.image_mask is None:
        return {"error": "no image cross-attention captured"}
    acc = (store.acc[0] / store.n).cpu()
    pos = torch.nonzero(store.image_mask[0].cpu(), as_tuple=False).flatten()
    counts = [int(t * h * w) // (merge * merge) for t, h, w in store.grid_thw.tolist()]
    if sum(counts) != len(pos) or len(counts) != len(cams):
        return {"error": f"token layout mismatch: {len(pos)} image tokens, per-image {counts}, cameras {cams}"}
    share, grids, maps, o = [], [], [], 0
    for c, (t, h, w) in zip(counts, store.grid_thw.tolist()):
        v = acc[pos[o:o + c]]
        o += c
        share.append(float(v.sum()))
        grids.append([int(h) // merge, int(w) // merge])
        maps.append([round(float(x), 6) for x in v.tolist()])
    tot = sum(share) or 1.0
    return {"cameras": cams, "share": [round(s / tot, 4) for s in share], "grids": grids, "maps": maps,
            "blocks": len(store.blocks), "calls": store.n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--embodiment-tag", default="new_embodiment")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5555)
    a = ap.parse_args()
    tag = EmbodimentTag.resolve(a.embodiment_tag)
    print(f"Starting GR00T inference server WITH camera attention: {a.model_path} {tag} {a.host}:{a.port}")
    policy = Gr00tPolicy(embodiment_tag=tag, model_path=a.model_path, device=a.device, strict=True)
    store, cams, merge = install(policy)
    orig = policy.get_action

    def get_action(observation, options=None):
        store.reset()
        action, info = orig(observation, options)
        info = dict(info or {})
        try:
            info["attention"] = summarize(store, cams, merge)
        except Exception as e:  # never break inference because of the diagnostics
            info["attention"] = {"error": repr(e)}
        return action, info

    policy.get_action = get_action
    with PolicyServer(policy=policy, host=a.host, port=a.port) as server:
        try:
            server.run()
        except KeyboardInterrupt:
            print("\nShutting down server...")


if __name__ == "__main__":
    main()
