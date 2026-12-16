"""Check exact parameter initializations, the production data loader, loss and gradients.

No optimization or checkpoint writes. The first scheduled batch containing an
edited row is used separately for each seed. No generation outcomes are examined.
"""
import hashlib

import torch

from nanochat.common import COMPUTE_DTYPE, compute_init
from nanochat.dataloader import prepacked_distributed_data_loader_with_state, prepacked_epoch_order
from nanochat.loss_normalization import microbatch_loss
from rewrite import require
from verify_source import B, T, ACCUM


def check_device():
    require(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
            "Use the same Hopper GPU environment as the original runs (H100 preferred).")
    from nanochat.flash_attention import USE_FA3
    require(USE_FA3 and COMPUTE_DTYPE == torch.bfloat16 and torch.__version__ == "2.9.1+cu128",
            "The original training environment requires Flash Attention 3, BF16 and torch 2.9.1+cu128.")


def parameter_hash(model):
    # Same serialization as scripts.base_train._state_dict_sha256.
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        v = value.detach().to("cpu").contiguous()
        h.update(f"{name}|{tuple(v.shape)}|{v.dtype}\n".encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def batch(packed, dataset, tok, n_rows, edited, seed, device, b=B, t=T):
    order = prepacked_epoch_order(seed, 0, n_rows)
    batch_start = next(i // b * b for i, rid in enumerate(order[:n_rows // b * b]) if int(rid) in edited)
    state = dict(loader="prepacked", schema_version=1, epoch=0, cursor=batch_start, B=b, world_size=1,
                 data_seed=seed, prepack_dataset_id=dataset)
    loader = prepacked_distributed_data_loader_with_state(
        b, t, "train", device=device, data_seed=seed, tokenizer=tok, expected_dataset_id=dataset,
        prepacked_dir=packed, resume_state_dict=state)
    x, y, actual = next(loader)
    require(actual == state and x.shape == y.shape == (b, t), "Unexpected loader state")
    return x, y, batch_start


def check_backward(model, x, y):
    b, t = x.shape
    model.train()
    loss, total, active = microbatch_loss(model, x, y, "fixed_nominal", device_batch_size=b,
                                         max_seq_len=t, grad_accum_steps=ACCUM)
    require(active.item() > 0 and torch.isfinite(loss).item() and loss.item() > 0, "Invalid training loss")
    loss.backward()
    norms = [p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
    norm = torch.stack(norms).norm()
    require(torch.isfinite(norm).item() and norm.item() > 0, "No finite, nonzero gradient")
    return dict(active_targets=active.item(), nll_per_target=(total / active).item(), gradient_norm=norm.item())


def run(work, control, edited, tok):
    from nanochat.gpt import GPT, GPTConfig
    result = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), flash_attention_3=True,
                  optimizer_updates=0, seeds={})
    for s, schedule in control["parent"]["schedules"].items():
        print(f"Seed {s}: checking model initialization and one edited batch")
        seed = int(s)
        _, _, _, world, device = compute_init("cuda", seed=seed)
        require(world == 1, "Use a single GPU process")
        with torch.device("meta"):
            model = GPT(GPTConfig(sequence_len=T, vocab_size=tok.get_vocab_size(), n_layer=24,
                                  n_head=12, n_kv_head=12, n_embd=1536, window_pattern="SSSL"))
        model.to_empty(device=device)
        model.init_weights()
        digest = parameter_hash(model)
        require(digest == schedule["init_param_sha256"], f"Seed {seed}: initialization differs from X")
        x, y, cursor = batch(work / "arm_O/prepacked", control["prepack_dataset_id"], tok,
                             control["parent"]["n_rows"], edited, seed, device)
        metrics = check_backward(model, x, y)
        result["seeds"][s] = dict(init_param_sha256=digest, cursor=cursor, **metrics)
        del x, y, model
    return result
