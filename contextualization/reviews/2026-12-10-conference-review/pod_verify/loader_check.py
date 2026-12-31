"""Replay the prepacked loader, then compare GPU snapshots to scheduled inputs and targets."""

import argparse
from contextlib import closing, nullcontext
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np


B, T, ACCUM, VOCAB = 8, 2048, 64, 32768
DELAY_CYCLES = 5_000_000


def digest(array):
    return hashlib.sha256(array).hexdigest()


def synthetic_pack(folder, loader):
    """Use a real, small, hash-bound prepack. An incomplete tail exercises epoch rollover."""
    n = 2 * ACCUM * B + 3
    rng = np.random.default_rng(20261210)
    rows = rng.integers(VOCAB, size=(n, T + 1), dtype=np.uint16)
    rows[:, 0] = np.arange(n)
    mask = (rng.integers(16, size=rows.shape, dtype=np.uint8) != 0).astype(np.uint8)
    chunk = dict(file="rows_00000.npy", mask_file="mask_00000.npy", n_rows=n)
    for key, hash_key, data in [("file", "sha256", rows), ("mask_file", "mask_sha256", mask)]:
        path = folder / chunk[key]
        np.save(path, data, allow_pickle=False)
        chunk[hash_key] = digest(path.read_bytes())
    manifest = dict(schema_version=loader.PREPACKED_STATE_SCHEMA, T=T, n_rows=n, row_files=[chunk],
                    prepack_dataset_id=loader.prepacked_dataset_id(T, n, [chunk]))
    (folder / "prepack_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def schedule(n_rows, seed):
    """Independent single-rank schedule specified by the prepack protocol."""
    if n_rows < B:
        raise ValueError(f"Need at least {B} rows")
    epoch = 0
    while True:
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(n_rows)
        for cursor in range(0, n_rows - B + 1, B):
            yield epoch, cursor, order[cursor:cursor + B]
        epoch += 1


def plans(store, seed):
    """Include the next prefetched batch as a possible source of substituted data."""
    order = schedule(store.n_rows, seed)
    first = next(order)
    while True:
        batches = [first] + [next(order) for _ in range(ACCUM)]
        first = batches[-1]
        rows, masks = store.get(np.concatenate([indices for _, _, indices in batches]))
        if rows.min() < 0 or rows.max() >= VOCAB:
            raise ValueError("Token outside the d24 vocabulary")
        targets = np.where(masks[:, 1:] == 0, -1, rows[:, 1:])
        shape = (ACCUM + 1, B, T)
        expected = np.stack((rows[:, :-1].reshape(shape), targets.reshape(shape)), axis=1)
        yield [(epoch, cursor) for epoch, cursor, _ in batches], expected


def compare(planned, seen):
    """Exact comparisons drive the verdict. Hashes also identify whole-batch substitutions."""
    expected = planned[:-1]
    if seen.shape != expected.shape or seen.dtype != expected.dtype:
        raise ValueError("Unexpected device snapshot shape or dtype")
    diff = expected != seen
    mismatches = np.flatnonzero(diff.any(axis=(1, 2, 3))).tolist()
    expected_active = expected[:, 1] != -1
    observed_active = seen[:, 1] != -1
    sources = {}
    for i, batch in enumerate(planned):
        sources.setdefault(digest(batch), []).append(i)
    return dict(planned_sha256=digest(expected), observed_sha256=digest(seen),
                planned_active=int(expected_active.sum()), observed_active=int(observed_active.sum()),
                wrong_mask_positions=int((expected_active != observed_active).sum()),
                wrong_input_tokens=int(diff[:, 0].sum()), wrong_target_tokens=int(diff[:, 1].sum()),
                wrong_microbatches=len(mismatches),
                mismatches=[dict(micro=i, matches_planned=sources.get(digest(seen[i]), []))
                            for i in mismatches])


class D24:
    """Recreate the trainer's forward/backward work without updating parameters."""

    def __init__(self, torch, device, eager):
        from nanochat.common import COMPUTE_DTYPE
        from nanochat.flash_attention import USE_FA3
        from nanochat.gpt import GPT, GPTConfig
        from nanochat.loss_normalization import StepLossStats, microbatch_loss

        config = GPTConfig(sequence_len=T, vocab_size=VOCAB, n_layer=24, n_head=12, n_kv_head=12,
                           n_embd=1536, window_pattern="SSSL")
        with torch.device("meta"):
            model = GPT(config)
        model.to_empty(device=device)
        model.init_weights()
        self.model = model if eager else torch.compile(model, dynamic=False)
        self.microbatch_loss = microbatch_loss
        self.sizes = dict(device_batch_size=B, max_seq_len=T, grad_accum_steps=ACCUM)
        self.stats = StepLossStats(device, **self.sizes, world_size=1)
        self.metadata = dict(config=asdict(config), dtype=str(COMPUTE_DTYPE), flash_attention_3=USE_FA3,
                             torch_compile=not eager, loss_normalization="fixed_nominal")
        print(f"Warming up d24 with {self.metadata}", flush=True)
        x, y = torch.zeros((2, B, T), dtype=torch.long, device=device).unbind()
        for _ in range(2):
            self.consume(x, y)
        torch.cuda.synchronize()
        self.reset()

    def reset(self):
        self.model.zero_grad(set_to_none=True)
        self.stats.reset()

    def consume(self, x, y):
        loss, summed, active = self.microbatch_loss(self.model, x, y, "fixed_nominal", **self.sizes)
        self.stats.add(summed, active)
        loss.backward()


def replay(args, folder, store, torch, loader, device, model, fenced):
    gpu = device.type == "cuda"
    snapshots = torch.empty((ACCUM, 2, B, T), dtype=torch.long, device=device)
    event = torch.cuda.Event() if fenced else None
    stream = loader.prepacked_distributed_data_loader_with_state(
        B, T, "train", device=device, data_seed=args.data_seed, prepacked_dir=folder,
        expected_dataset_id=store.prepack_dataset_id)
    reference = plans(store, args.data_seed)
    steps = []
    with closing(stream):
        # As in base_train.py, prime once and always prefetch one more batch, even at step end.
        x, y, state = next(stream)
        if fenced:
            event.record()
        for step in range(args.steps):
            if gpu:
                torch.cuda.synchronize()
            wanted_states, planned = next(reference)
            if model is not None:
                model.reset()
            states = [state]
            started = time.perf_counter()
            for i in range(ACCUM):
                # Same stream as the H2D copy and forward. No host reads of device results here.
                snapshots[i, 0].copy_(x, non_blocking=True)
                snapshots[i, 1].copy_(y, non_blocking=True)
                if model is not None:
                    model.consume(x, y)
                elif gpu:
                    torch.cuda._sleep(DELAY_CYCLES)
                if fenced:
                    # The prior H2D must finish before next() writes the pinned buffer again.
                    event.synchronize()
                x, y, state = next(stream)
                if fenced:
                    event.record()
                states.append(state)
            if gpu:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if [(s["epoch"], s["cursor"]) for s in states] != wanted_states:
                raise RuntimeError("The loader cursor differs from the planned schedule")
            row = compare(planned, snapshots.cpu().numpy())
            if model is not None:
                stats = model.stats.reduce()
                if stats["active_targets"] != row["observed_active"]:
                    raise RuntimeError("Model-side active count disagrees with snapshots")
                row["loss_nominal"] = stats["loss_nominal"]
            row.update(step=step, epoch=states[0]["epoch"], cursor=states[0]["cursor"], seconds=elapsed)
            steps.append(row)
            print(f"{'fenced' if fenced else 'original'} step {step}, "
                  f"{row['wrong_microbatches']}/{ACCUM} mismatched microbatches", flush=True)
    return steps


def run(args, folder, torch, loader, device):
    with closing(loader.PrepackedRows(folder, expected_dataset_id=args.expected_dataset_id)) as store:
        if store.T != T or not store.prepack_dataset_id:
            raise ValueError(f"Expected a hash-bound prepack for T={T}")
        report = dict(workload=args.workload, synthetic=args.prepacked_dir is None, arm=store.manifest.get("arm"),
                      data_seed=args.data_seed, prepack_dataset_id=store.prepack_dataset_id,
                      manifest_sha256=store.manifest_sha256, n_rows=store.n_rows,
                      device_batch_size=B, sequence_length=T, microbatches_per_step=ACCUM,
                      torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                      loader_sha256=digest(Path(loader.__file__).read_bytes()),
                      script_sha256=digest(Path(__file__).read_bytes()))
        if device.type == "cuda":
            report["gpu"] = torch.cuda.get_device_name()
        if args.workload == "delay":
            report["delay_cycles"] = DELAY_CYCLES
        model = D24(torch, device, args.eager) if args.workload == "d24" else None
        if model is not None:
            report["model"] = model.metadata
        original = replay(args, folder, store, torch, loader, device, model, fenced=False)
        report["original"] = original
        wrong = sum(row["wrong_microbatches"] for row in original)
        if device.type == "cpu":
            report["status"] = "control_failed" if wrong else "cpu_smoke_passed"
        else:
            fenced = replay(args, folder, store, torch, loader, device, model, fenced=True)
            report["fenced"] = fenced
            if [r["planned_sha256"] for r in original] != [r["planned_sha256"] for r in fenced]:
                raise RuntimeError("Different planned batches in the two runs")
            report["status"] = "mismatch_observed" if wrong else "no_mismatch_observed"
            if any(row["wrong_microbatches"] for row in fenced):
                report["status"] = "control_failed"
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="directory for loader.json")
    parser.add_argument("--workload", choices=("delay", "d24", "cpu"), default="delay",
                        help="CUDA delay stress (default), CUDA d24 forward/backward, or CPU smoke test")
    parser.add_argument("--steps", type=int, default=3, help="groups of 64 microbatches per case")
    parser.add_argument("--data-seed", type=int, default=1, help="row permutation and d24 initialization seed")
    parser.add_argument("--prepacked-dir", type=Path, help="use this prepack instead of temporary synthetic rows")
    parser.add_argument("--expected-dataset-id", help="require this prepack_dataset_id from original metadata")
    parser.add_argument("--eager", action="store_true", help="disable torch.compile in d24 mode")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.data_seed < 0:
        parser.error("Use positive --steps and a nonnegative --data-seed")
    if args.eager and args.workload != "d24":
        parser.error("--eager requires --workload d24")
    if args.expected_dataset_id and not args.prepacked_dir:
        parser.error("--expected-dataset-id requires --prepacked-dir")
    if args.workload != "cpu" and os.getenv("CUDA_LAUNCH_BLOCKING", "0") != "0":
        parser.error("Unset CUDA_LAUNCH_BLOCKING before checking asynchronous transfers")
    output = args.output / "loader.json"
    if args.prepacked_dir and output.resolve().is_relative_to(args.prepacked_dir.resolve()):
        parser.error("Choose an output directory outside the prepack")
    if output.exists():
        parser.error(f"{output} already exists. Choose a fresh output directory")
    if args.workload == "d24":
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import torch
    from nanochat import dataloader as loader
    from nanochat.common import compute_init, get_dist_info

    if get_dist_info()[0]:
        parser.error("Run with plain python on one device, outside torchrun")
    if args.workload != "cpu" and not torch.cuda.is_available():
        parser.error("CUDA is required for this workload. Use --workload cpu for a smoke test")
    device = compute_init("cpu" if args.workload == "cpu" else "cuda", seed=args.data_seed)[-1]
    args.output.mkdir(parents=True, exist_ok=True)
    with (nullcontext(args.prepacked_dir) if args.prepacked_dir else tempfile.TemporaryDirectory()) as folder:
        if args.prepacked_dir is None:
            synthetic_pack(Path(folder), loader)
        report = run(args, Path(folder), torch, loader, device)
    payload = json.dumps(report, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    print(f"{report['status']} — {output}")
    return 1 if report["status"] == "control_failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
