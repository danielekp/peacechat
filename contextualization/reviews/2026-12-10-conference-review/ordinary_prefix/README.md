# Ordinary-prefix control

The [analysis plan](PLAN.md) explains what this comparison can establish. O replaces the reporting phrase in each X insertion with a length-matched, non-attributing introduction. It preserves any shared register cue. The new introductions are generated from templates, so the interpretation is limited to this particular comparison.

## 1. Prepare the data and test the GPU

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

## 2. Train and evaluate on the same pod

After PASS, keep the same checkout, `results/preflight.json` and `CONTROL_ROOT`. Read the 22 paired examples under `control.statistics.examples` in the report. The initial test alone does not start training. To run the experiment from the repository root, use a persistent terminal such as tmux.

```bash
bash contextualization/reviews/2026-12-10-conference-review/ordinary_prefix/train.sh
```

Budget roughly 51 hours on one H100 for the three seeds, plus scoring. Start with at least 14 GiB free under `CONTROL_ROOT` after preparation and caching the six archived C and X checkpoints. Missing C and X files are downloaded from the original pinned Hugging Face revisions under `INPUT_ROOT`. These private archives require the same access as the paraphrase evaluation. The launcher checks the weights, earlier scores, paired prompts, preflight report, data and training schedules before the first update.

The queue uses the original optimizer settings, the same held-out validation shard and 5,524 steps per seed. It disables sample generation, the unrelated CORE benchmark and W&B tracking. Each seed has its own verified training certificate and checkpoint directory. No checkpoints are uploaded.

The launcher checks free space before each seed. It always keeps the three final models and metadata (about 11.8 GiB total). Saving fewer files changes neither the updates nor evaluation.

- If all remaining checkpoints fit (94 GiB for a fresh queue), it keeps steps 2,000, 4,000 and 5,524 with optimizer state.
- Otherwise it omits the final optimizer. With at least 16 GiB free at the start of a seed, it also saves a temporary restart checkpoint at step 2,762. The queue releases that seed's temporary checkpoint after verifying the final weights and writing the training receipt. About 24 GiB free initially should cover a midpoint for all three seeds if disk use is stable.
- With less than 16 GiB free it saves only final weights and metadata. An interruption before the final save costs the progress on that seed.

After a temporary checkpoint is removed, a shared volume can take time to report the freed space. On a low reading between seeds or after restarting with a completed seed, the queue checks again every five seconds for up to five minutes. It still requires 10 GiB for two remaining fresh seeds or 6 GiB for one. If it stops, check free space on the volume with `df -h /workspace/ctx_ordinary_prefix_v1`. Keep the prepared data and final checkpoints intact. Rerun `train.sh` when the volume has enough space.

The live log is `$CONTROL_ROOT/logs/queue.log`. On interruption, rerun **train.sh**. It checks completed seeds and restarts the interrupted seed at its last complete save or from initialization if no save exists. It stops on partial, corrupt or inconsistent checkpoints and leaves them in place. Keep the error log if a run fails. Do not run the preparation script again once training has started.

After all three models finish, the launcher scores O on the frozen unframed prompts and compares X, O and C with both introductions. It reuses the verified unframed scores for C, R, X and E. Completed score files are checked and reused on restart.

## Return the results

After the final completion message, include the full `ordinary_prefix/results/` directory in the return commit. It contains `preflight.json`, training receipts, synthetic introductions, numeric scores, `summary.csv`, `breakdown.csv` and `REPORT.md`. Leave the prepared data, full replacement log and model checkpoints on the persistent volume.

## Local checks

With the repository root, `contextualization` and `contextualization/followup` on PYTHONPATH, run `python -m unittest discover -s contextualization/reviews/2026-12-10-conference-review/ordinary_prefix -v`. Set INPUT_ROOT to a folder containing the archived tokenizer to exercise all integration tests. They use small temporary files, a CPU model, the archived scores and the original training loader. They cannot certify the pod's recovered corpus or GPU kernels.

After pulling the returned results, use the same PYTHONPATH and run `python contextualization/reviews/2026-12-10-conference-review/ordinary_prefix/summarize.py` to recheck the receipts and rebuild the report on CPU.
