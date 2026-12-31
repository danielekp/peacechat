"""Score a final QA model in its trainer process, without writing the weights."""
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

from post_train import require
from transfer_inputs import DIGESTS, frozen, train
from transfer_score import measure


def model_digest(model):
    """Match the study's parameter hash, streaming one CPU tensor at a time."""
    import torch
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        v = value.detach().cpu().contiguous()
        digest.update(f"{name}|{tuple(v.shape)}|{v.dtype}\n".encode())
        digest.update(v.reshape(-1).view(torch.uint8).numpy())
        del v
    return digest.hexdigest()


def fit():
    """Intercept the sole final save inside this isolated, single-rank process."""
    import torch
    from nanochat import checkpoint_manager
    metadata = []

    def capture(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0):
        require(not metadata and rank == 0 and optimizer_data is None and step == meta_data["step"]
                and meta_data["qa"]["frac"] == 1, "Expected one final QA checkpoint")
        metadata.append(meta_data)

    # qa_sft imports save_checkpoint when run by train(). Leave both historical
    # trainer and checkpoint library unchanged for every other process.
    original = checkpoint_manager.save_checkpoint
    try:
        checkpoint_manager.save_checkpoint = capture
        state = train()
    finally:
        checkpoint_manager.save_checkpoint = original
    require(len(metadata) == 1, "Missing final QA metadata")
    model, tok = state["orig_model"], state["tokenizer"]
    # The trainer freezes/disables garbage collection during optimization.
    # Drop the optimizer, training data and compiled wrapper before inference.
    del state
    gc.unfreeze()
    gc.enable()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model.eval(), tok, metadata[0]


def run(dest, arm, seed, stage):
    data = Path(os.environ["NANOCHAT_BASE_DIR"]) / "data"
    facts = frozen.checked(data / "injected_facts.jsonl", frozen.FILES["injected_facts.jsonl"])
    bank = frozen.checked(data / "items.jsonl", DIGESTS["items.jsonl"])
    model, tok, meta = fit()
    digest = model_digest(model)
    rows, replies = measure(model, tok, list(map(json.loads, facts.read_bytes().splitlines())),
                            list(map(json.loads, bank.read_bytes().splitlines())), arm, seed, stage)
    with gzip.open(dest, "xt", encoding="utf-8", compresslevel=2) as stream:
        json.dump(dict(meta=meta, model_sha256=digest, rows=rows, replies=replies), stream, allow_nan=False)


if __name__ == "__main__":
    result, arm, seed, stage = sys.argv[1:5]
    del sys.argv[1:5]  # remaining arguments belong to the unchanged QA parser
    run(result, arm, int(seed), stage)
