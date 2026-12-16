# Ordinary-prefix control, preparation and GPU test

The [analysis plan](PLAN.md) explains what this comparison can establish. O replaces the reporting phrase in each X insertion with a length-matched, non-attributing introduction. It preserves any shared register cue. The new introductions are generated from templates, so the interpretation is limited to this particular comparison.

## Run once on the same pod and persistent volume

From the repository root after pulling the branch, use one H100 and allow about 35 GiB of extra disk space for the prepared data. The launcher checks actual available space. It uses uv, Bash and flock.

```bash
bash contextualization/reviews/2026-12-10-conference-review/ordinary_prefix/run.sh
```

The launcher checks the original X data, creates a separate copy of the packed training stream with edited introductions, copies the original validation shard and tokenizer, and checks all three initializations. It runs one forward and backward pass per seed on the first scheduled batch containing an edited row. It does not construct an optimizer, save checkpoints, run a training queue or publish data.

Default paths on the pod

- `TRAINING_ROOT=/workspace/ctx_v2_build1_recovered` contains the original manifest, arm_X directory, tokenizer, parquet shards, packed chunks and exposure index. The original FineWeb download cache is unnecessary.
- `INPUT_ROOT=/workspace/acl_review_2026-12-10/inputs` contains the earlier archive/X1, X2 and X3 checkpoint metadata. The verifier also accepts the corresponding original training metadata under arm_X/base_checkpoints. Model weights are unnecessary.
- `CONTROL_ROOT=/workspace/ctx_ordinary_prefix_v1` is separate from the source corpus and Git checkout. Keep it on persistent storage. Only packed training rows exist for O. The sole parquet file in its base_data is for validation. Never use a raw training loader for O.

If interrupted, repeat the command. Completed files must match the reconstructed results byte for byte. It refuses to modify a previously trained arm. On failure retain the error output. A stage other than PASS means the run is incomplete.

## Return

After PASS, include `ordinary_prefix/results/preflight.json` in the return commit. This contains the source and derived dataset digests, placement counts, schedules, one synthetic example per original wrapper, and the GPU results. It excludes original carrier documents, model weights, training rows and machine paths.

Keep the derived data and the compressed replacement log on the pod. Review the examples and integrity checks before allocating time for full training. The smoke check is separate from the eventual training preflight and cannot authorize an optimizer run. Prior timings suggest roughly 51 H100-hours for three seeds plus evaluation. Budget about 90–100 GiB beyond the new dataset to keep three checkpoints per seed with optimizer state.

## Local checks

With the repository root and `contextualization` on PYTHONPATH, run `python -m unittest discover -s contextualization/reviews/2026-12-10-conference-review/ordinary_prefix -v`. Set INPUT_ROOT to a folder containing the archived tokenizer to exercise all integration tests. They use small temporary files, a CPU model, and the original tokenization and training loader. They cannot certify the pod's recovered corpus or GPU kernels.
