"""Rebuild the randomly initialized model of a seed, mirroring scripts/base_train.py (compute_init(seed) ->
GPT on the meta device -> to_empty(cuda) -> init_weights()) and its _state_dict_sha256 identity."""
from __future__ import annotations

import hashlib

import torch


def state_dict_sha256(state_dict) -> str:
    # verbatim rule of scripts/base_train.py::_state_dict_sha256
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().to("cpu").contiguous()
        h.update(f"{k}|{tuple(t.shape)}|{t.dtype}\n".encode("utf-8"))
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def build_init(meta: dict, seed: int, device):
    from nanochat.gpt import GPT, GPTConfig
    # compute_init(device_type, seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.set_float32_matmul_precision("high")
    config = GPTConfig(**meta["model_config"])
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    return model, state_dict_sha256(model.state_dict())
