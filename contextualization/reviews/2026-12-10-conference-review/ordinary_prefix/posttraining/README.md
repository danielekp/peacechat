# Matched post-training for named reports and generic introductions

[Study plan](PLAN.md) · [Earlier pretraining comparison](../results/REPORT.md)

Run from the root of the same checkout on one H100 with the original persistent volume. Use a persistent terminal such as tmux. The launcher uses Bash, uv and flock.

```bash
bash contextualization/reviews/2026-12-10-conference-review/ordinary_prefix/posttraining/run.sh
```

This trains six chat models and twelve QA models. There is no pretraining or sweep. O and X start from their own verified base weights for seeds 1–3. Each chat model starts with a fresh optimizer, because the saved O models lack pretraining optimizer state. The original paper used a warm start for chat. The new comparison keeps optimizer initialization matched across O and X. Each chat endpoint independently initializes one real-fact QA run and one mixed QA run.

## Inputs and storage

- `CONTROL_ROOT=/workspace/ctx_ordinary_prefix_v1` contains the three O base models, their metadata and the tokenizer. Keep this volume. These models cannot be recovered from Git.
- `INPUT_ROOT=/workspace/acl_review_2026-12-10/inputs` holds the archived X models and evaluation data. The launcher reuses them and retrieves missing files from pinned Hugging Face revisions. Use the same account with access to the private study archive. Keep credentials outside Git. The script does not upload data or use W&B.
- `POST_ROOT=/workspace/ctx_ordinary_post_v1` is a new, dedicated working directory. Logs go to `$POST_ROOT/logs/queue.log`. A separate QA scratch directory is used under `POST_SCRATCH` (default `/tmp`) when it is on another disk with enough space. Keep the same paths across restarts.
- After caching the datasets, allow 5 GiB free for chat and 5 GiB for QA on separate devices, or 9 GiB if both share a device. Allow a few more GiB for downloads, Arrow data and compiler caches. The launcher honors `HF_HUB_CACHE` and `HF_DATASETS_CACHE`. The latter defaults to a directory under the scratch path.

The launcher verifies the six model and metadata hashes and the exact chat and QA data. It checks the original replay sample against the reconstructed 1,071,759-conversation mixture. It then scores all four stages for O1, X1, O2, X2, O3 and X3. Chat uses one epoch (502 optimizer steps). Both QA runs use three passes and the previously selected 0.1 rate multiplier. The QA and replay rows are fixed by their file hashes. The study retains the original unclipped learning-rate schedule documented in the [plan](PLAN.md).

## Recovery and return

Run the same command after an interruption. The queue checks receipts, reuses complete scores and picks up an unscored final checkpoint if present. An interrupted training stage without a final save restarts from that stage's parent. A partially written or mismatched checkpoint stops the run and is left in place for inspection. Keep the error log.

All six base models are preserved. New tuned weights are temporary. Each QA weight file is removed after its numeric scores verify. The chat weight file is removed only after its own scores and both QA branches verify. The experiment keeps hashes and training metadata. Any additional inference on those models would require rerunning the corresponding training stages.

After the final completion message, return this directory's `results/` in the next commit. It contains receipts, numeric scores, `REPORT.md`, `summary.csv` and `breakdown.csv`. No weight or optimizer files, raw conversations, generated replies or credentials belong in the repository.

## Local verification

From the repository root in the project environment, use the following commands. Set `INPUT_ROOT` to a directory with the original `tokenizer/` to include the small-model test. The last command requires the returned results.

```bash
p=contextualization/reviews/2026-12-10-conference-review/ordinary_prefix/posttraining
export PYTHONPATH="$PWD:$PWD/contextualization:$PWD/contextualization/followup:$PWD/$p:$PWD/$p/.."
python -m unittest discover -s "$p" -v
python "$p/post_report.py"
```
