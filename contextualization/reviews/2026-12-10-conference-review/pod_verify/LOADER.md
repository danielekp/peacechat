# Does the GPU receive the scheduled pretraining batches?

Run these checks individually from the repository root with one idle GPU.
Each writes a small `loader.json` and refuses to replace an earlier report.
The [historical check](HISTORY.md) separately compares original training logs
to planned active-target counts.

## 1. Stress the asynchronous copy

```bash
p=contextualization/reviews/2026-12-10-conference-review/pod_verify
unset CUDA_LAUNCH_BLOCKING
bash "$p/run.sh" loader --output "$p/results/loader/delay"
```

This uses the production prepacked loader on temporary, deterministic rows
with varying masks. It needs no weights, tokenizer, corpus or network access.
A CUDA delay of five million cycles per microbatch lets the host run ahead.
A mismatch here establishes that a timing hazard can occur under stress.

## 2. Repeat with the original model workload

Use the H100 pod and training environment where possible. If the original
X prepack is available, this command verifies its dataset ID against the
[archived X1 metadata](../../2026-11-07-seed1-results/verification.json).
It also verifies the hashes of all row and mask files opened during the replay.

```bash
p=contextualization/reviews/2026-12-10-conference-review/pod_verify
bash "$p/run.sh" loader --output "$p/results/loader/d24-X1" \
    --workload d24 --steps 3 --data-seed 1 \
    --prepacked-dir /workspace/ctx_v2_build1_recovered/arm_X/prepacked \
    --expected-dataset-id 2f3cd7336b191dedae5451c5aec502db75d9cbaae127fe30cabf5a5cdde03755
```

If only the GPU is available, run the same forward/backward work on synthetic rows.

```bash
bash "$p/run.sh" loader --workload d24 --output "$p/results/loader/d24-synthetic"
```

The script initializes a fresh d24 model with the selected seed, warms up
two microbatches, then runs the trainer's `fixed_nominal` loss, active-target
counter and backward pass. It clears gradients between steps. It performs
no optimizer updates, checkpoint writes or uploads. The model uses the
repository's normal attention selection, which may fetch the FA3 kernel on
Hopper. Check the report against the original PyTorch 2.9.1+cu128, BF16,
FA3 and `torch.compile` settings. Use `--eager` for a separate diagnostic
if compilation fails. Keep a distinct output directory.

## Read the evidence

Each CUDA workload compares two runs on the same row schedule. Both prime
the first batch, process 64 microbatches of 8 × 2,048 tokens per step and
prefetch once after each microbatch, including the last. The original loop
adds no per-microbatch host waits. The fenced loop records a CUDA event
after each transfer and waits on that event before the next host-buffer write.

The script saves each input and masked target tensor on the same device stream
immediately before use. After the step it compares every position to a CPU
reference reconstructed from the row permutation and masks. Step hashes cover
contiguous int64 arrays ordered by microbatch, input/target, row and token.
Indices are zero-based. In `mismatches`, `matches_planned` lists identical
scheduled batches within that step, including the next prefetch at index 64.
An empty list means no complete match. Equal active counts can hide substitutions.

* `mismatch_observed` means the original path differed and the fenced control
  matched. This is a completed measurement with exit code 0.
* `no_mismatch_observed` means both paths matched on these batches. Repeating
  with additional steps or seeds increases coverage.
* `control_failed` means the comparison needs investigation. The script exits
  nonzero on this result and on invalid inputs or execution failures.
* `--workload cpu` runs the loader and reference without CUDA. A
  `cpu_smoke_passed` report checks only the harness.

Even a d24 mismatch describes this replay. Snapshots, compilation, cache state
and GPU load can affect timing. No replay reconstructs the bytes seen during
a historical training run. Keep both reports and the historical coverage
summary when assessing the original exposure claim.
