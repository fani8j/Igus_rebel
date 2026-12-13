"""Offline shim for the GR00T server (GROOT_HF_OFFLINE=1; start_server.sh puts this folder on the server's PYTHONPATH).  No repo file is patched.

With HF_HUB_OFFLINE=1, transformers 4.57.3 still calls huggingface_hub.model_info() while loading the Qwen3-VL tokenizer (tokenization_utils_base.
_patch_mistral_regex -> is_base_mistral: it only asks the hub whether the repo is a Mistral base model) and dies with OfflineModeIsEnabled although
the backbone sits complete in HF_HOME/hub.  Offline there is no remote metadata: model_info answers "no tags" (= not a Mistral base model), every
other call is untouched.  Nothing is fetched from HuggingFace, nothing is sent anywhere.
"""
import os

if os.environ.get("HF_HUB_OFFLINE") == "1":
    try:
        import huggingface_hub as _hf
        from types import SimpleNamespace

        _real = _hf.model_info

        def _offline_model_info(repo_id, *args, **kwargs):
            return SimpleNamespace(id=repo_id, tags=None, siblings=None, sha=None)

        _offline_model_info.__wrapped__ = _real
        _hf.model_info = _offline_model_info
    except Exception:           # huggingface_hub missing / changed: do nothing (the normal error then names the real problem)
        pass
