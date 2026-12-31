# Historical active-target check

This optional CPU audit compares the active targets recorded during one original
fixed-nominal training run with the planned count at each optimizer step.
It reads local files only. It needs no model weights, training, or GPU.

## Scan the mounted volume

Run this from the repository root to check all 15 arm/seed combinations.

```bash
p=contextualization/reviews/2026-12-10-conference-review/pod_verify
bash "$p/run.sh" history-scan --output "$p/results/history"
cat "$p/results/history/history_index.csv"
```

The scanner uses `TRAINING_ROOT` (then `CTX_EXP`, then
`/workspace/ctx_v2_build1_recovered`), `INPUT_ROOT` (default
`/workspace/acl_review_2026-12-10/inputs`) and `CONTROL_ROOT` (default
`/workspace/ctx_ordinary_prefix_v1`). These are read-only inputs. Use an
output directory outside them.

The scanner accepts final metadata only when its SHA-256 matches the checked-in
receipt under `review_controls/results` or `ordinary_prefix/results`. It looks
for one matching run marker in `logs/*.log`. For C/R/X/E with no matching
marker, it also checks for a unique `wandb/run-<timestamp>-<ID>/files/output.log`
under the training root, repository root or `contextualization/`. A missing
or ambiguous source yields a `skipped` row with a reason. A skipped row
provides no evidence of agreement.

The index is refreshed on each invocation. Existing per-run outputs stay
intact. The scanner checks their recorded arm, seed, metadata digest and
step-table hash before reusing them. It skips partial or conflicting files.
Each arm's verified per-row counts are reused across its seeds in memory.
Use a new output directory to repeat a completed comparison or to compare
against a more complete log. The manual mode below supports single-run logs,
CSV exports and exact plans without the original masks.

## Find the original inputs

* For C/R/X/E, look under `/workspace/ctx_v2_build1_recovered`. The queue
  for seeds 2 and 3 saved stdout in `logs/remaining_full_seeds_*.log`. The E1
  restart used `logs/full_E_s1_restart_*.log`. Match the run ID from the
  original `arm_X/run_info_d24_full_s2.json` or final checkpoint metadata.
  A single run's W&B `files/output.log` can also work if retained.
* For O1–O3 the original queue used `/workspace/ctx_ordinary_prefix_v1/logs/queue.log`.
  Select a seed with `--run-id O1`, `O2` or `O3`.
* Use the arm's original `prepacked/prepack_manifest.json` and every listed
  mask file. Pass the training row-order seed explicitly. The same prepack
  was used with different seeds. The optional `--checkpoint-meta` checks the
  final step, schedule, objective, dataset ID, manifest hash and selected run ID.
  Archived metadata may also be under
  `/workspace/acl_review_2026-12-10/inputs/archive/X2/meta_005524.json`.

Run from the repository root in Bash. This example selects X2 from the queue.
Adjust `root` and `meta` if the original files moved.

```bash
p=contextualization/reviews/2026-12-10-conference-review/pod_verify
root=/workspace/ctx_v2_build1_recovered
meta="$root/arm_X/base_checkpoints/d24_full_s2/meta_005524.json"
id=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["wandb_run"]["id"])' "$meta")
mapfile -t logs < <(grep -lF "($id) ->" "$root"/logs/remaining_full_seeds_*.log)
if [[ -n "$id" && ${#logs[@]} == 1 ]]; then
    bash "$p/run.sh" history --log "${logs[0]}" --run-id "$id" \
        --prepacked-dir "$root/arm_X/prepacked" --data-seed 2 \
        --checkpoint-meta "$meta" --output "$p/results/history/X2"
else
    printf 'Check the run ID and select one original log. Found %d matches.\n' "${#logs[@]}"
fi
```

For the ordinary-prefix control the matching paths for seed 1 are

```bash
p=contextualization/reviews/2026-12-10-conference-review/pod_verify
root=/workspace/ctx_ordinary_prefix_v1
bash "$p/run.sh" history --log "$root/logs/queue.log" --run-id O1 \
    --prepacked-dir "$root/arm_O/prepacked" --data-seed 1 \
    --checkpoint-meta "$root/arm_O/base_checkpoints/d24_ordinary_s1/meta_005524.json" \
    --output "$p/results/history/O1"
```

## Other inputs and coverage

For single-run stdout without queue headers omit `--run-id`. For an exported
history use `--log FILE.csv` with columns `step,train/active_targets` and
optionally `train/nominal_targets`. Use the trainer's zero-based `step` column.
The tracker event index `_step` also includes other events. The trainer sends
these counts to W&B every 100 steps, so even a complete export covers only 56
of the 5,524 optimizer steps. Empty metrics and unlogged steps remain missing.
Overlapping attempts with duplicate steps are rejected. Select the records
that belong to the saved checkpoint before comparison.

If the masks are unavailable, replace the prepack, seed and metadata arguments
with `--planned-csv FILE.csv`. This requires one independent, exact
`step,planned_active_targets` record for **every** step. The per-step
distribution in the exposure report cannot recover that sequence. Without
historical counts and an independent plan, leave the historical result unknown.

## Interpretation

The defaults match 5,524 steps, eight rows per rank, 2,048 target positions,
64 accumulation microbatches and one rank. The audit checks mask hashes, skips
the input-only first position, drops each incomplete microbatch and carries
accumulation across epoch boundaries. The hash of the ordered row indices in
the JSON can be compared with the X schedules in
[`ordinary_prefix/results/preflight.json`](../ordinary_prefix/results/preflight.json).
It does not hash token files or observe historical device buffers.

Use a fresh output directory per run. `history_steps.csv` includes the signed
logged-minus-planned difference and leaves unavailable values blank.
`history_summary.json` reports coverage, mismatches and input digests.
Check `status` for `agreement`, `partial_agreement` or `mismatch`. A successful
command means the comparison ran, including when it found disagreements.
Inspect the arm, seed, log selection and step numbering before attributing any
disagreement to the loader. Even full agreement cannot establish which tokens,
rows or mask positions reached the GPU. Different batches can have equal counts.
