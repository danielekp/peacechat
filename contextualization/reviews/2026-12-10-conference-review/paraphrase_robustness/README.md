# Paraphrase evaluation on the archived base models

This tests how much the difference in recall between bare assertions and named reports depends on the wording of the prompt. See [the frozen analysis plan](PLAN.md) for the comparison, numerical checks and interpretation.

## Run on the pod

Pull the branch including this directory, the frozen prompts and the previous review outputs. From the repository root on one CUDA GPU with native BF16 support, run

```bash
bash contextualization/reviews/2026-12-10-conference-review/paraphrase_robustness/run.sh
```

The launcher uses Bash, flock and uv. It reuses the previous inputs at `/workspace/acl_review_2026-12-10/inputs` and fetches missing files from pinned Hugging Face revisions. For a fresh pod, allow space for all twelve checkpoints and ensure the Hugging Face account already has access to the private archives. Keep credentials outside Git. Set `INPUT_ROOT` to change this cache location.

Running the same command again checks the saved receipts and resumes at the first unfinished checkpoint. Reduce `BATCH` from 32 to 8 if GPU memory is tight. The optional inventory looks under `/workspace/ctx_v2_build1_recovered` unless `TRAINING_ROOT` is set. It never trains a model or modifies the training files.

## Return the results

After `All 12 checkpoints verified. Replay checks passed.`, include this directory's entire `results/` folder in the return commit on the same branch. It contains

- Twelve compressed generation files with text, token IDs, answer scores and match flags, plus a JSON receipt for each checkpoint.
- `replay.json` with agreement against previous outputs, `REPORT.md` and three CSV tables.
- `training_inputs.json` if the optional local inventory succeeded.

If replay fails, keep the files and inspect `replay.json` before using any numbers. Generated text may contain material from the training corpus. Keep it in the private research workspace pending review.

## Local verification

In the project Python environment, run `python evaluate.py report` from this directory to verify the returned files, reclassify the generations, check the references and regenerate the analysis without a GPU. Supplying `--inputs` with the tokenizer root also checks decoded text and reconstructs every prompt. Run `python -m unittest discover` here for the tests. Setting `INPUT_ROOT` enables an additional tiny model test with the archived tokenizer.

## Exploratory analysis after the run

Run `python mention_check.py` here to check how often the assigned answer appears anywhere without the rival, using the chat evaluation rule. Some wording choices invite a preposition before the answer. This exploratory measure allows such answers and can also count incidental mentions. It leaves the frozen first-position measure unchanged. The anonymous package contains both sets of indicators and excludes generated text.
