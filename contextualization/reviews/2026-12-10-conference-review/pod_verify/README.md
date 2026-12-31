# GPU verification for the framed-claims study

Run from the repository root in a persistent Bash session on one idle BF16 CUDA GPU. The original environment used an H100 80 GB, PyTorch 2.9.1+cu128 and Flash Attention 3. Use the existing pod environment and Hugging Face login with access to the private study archives. The launcher uses `uv run --no-sync` and loads `contextualization/.env` when present. To bypass uv, set `VERIFY_PYTHON` to an absolute Python path and provide credentials through the environment or local login.

## Recommended run

```bash
p=contextualization/reviews/2026-12-10-conference-review/pod_verify
unset CUDA_LAUNCH_BLOCKING
bash "$p/run.sh" test && bash "$p/run.sh" verify
```

The tests hide CUDA and run offline. **Verify** then performs three checks.

1. The [GPU loader replay](LOADER.md) compares every input and masked target against the planned schedule on synthetic rows. It first stresses asynchronous copies with a delay, then repeats the check with the compiled d24 forward and backward passes. Each workload runs 192 microbatches on the original path and 192 with a CUDA event protecting the staging buffer. It makes no parameter updates. A mismatch on the original path is a finding and the queue continues. A failed protected control stops the queue.
2. The [historical scan](HISTORY.md) looks for original logs, masks and matching final metadata for all 15 runs on mounted volumes. It records missing or ambiguous inputs as skipped and never fetches logs. This can read several GiB of masks per available arm. Equal active-target counts cannot establish historical batch identity. If the original X prepack is available, the [separate X1 replay](LOADER.md) also tests real archived inputs.
3. The QA experiment scores the four C/X chat parents from seeds 2 and 3, then evaluates four independent fits per parent. It finishes all requested stages of one parent before loading the next. The default **16 QA fits and four chat evaluations** produce 211,400 responses. No pretraining, chat training, uploads or W&B logging occur.

Return only [`results/`](results/) after the run. Start with `REPORT.md`, `contrasts.csv`, `loader/{delay,d24}/loader.json` and `history/history_index.csv`. The results include compressed numeric scores, run metadata, the packing plan and input hashes. Training logs, prompts, generated text and weights stay outside the checkout. The command can be rerun after an interruption. Completed cells are verified and reused. An interrupted fit restarts from its chat parent.

## Smaller jobs and recovery

| Command after `bash "$p/run.sh"` | Work |
|---|---|
| `loader --output "$p/results/loader/delay"` | CUDA stress only, no weights or study credentials |
| `history-scan --output "$p/results/history"` | Scan mounted historical files only |
| `data` | Verify small frozen inputs and simulate batch packing, without weights |
| `pilot --stages chat` | Two chat evaluations, no QA fits |
| `pilot` | C and X, seed 2 only, eight QA fits |
| `main` | Same QA grid as verify, without loader and history checks |
| `all` | Add R and E for both seeds, 32 QA fits from an empty cache |
| `report` | Verify completed scores and rebuild the report offline |

GPU modes accept `--arms C X`, `--seeds 2 3`, `--stages chat replay fold_a fold_b mixed` and `--draws 10000`. For the relation contrast alone, use `main --stages replay fold_a fold_b`. Include both folds for the seen and unseen estimates. A report covers all completed cells in the same results directory and marks partial coverage. Seed 1 was used in recipe selection and is excluded from new QA runs.

Use `--offline` with already available inputs, parents, validation shards and attention kernels. Use `--prepare-only` on a GPU mode to verify selected inputs and parent weights without running loader probes or model jobs. Temporary parent downloads are released, so this does not create an offline cache. Without a local copy, each chat parent takes 4.23 GB of network traffic. The main grid needs about 17 GB of transfers if all four parents are missing.

| Setting | Default and purpose |
|---|---|
| `VERIFY_ROOT` | `/workspace/ctx_relation_holdout_v1` for private files. Use a dedicated directory outside the checkout. Logs are under `logs/`. |
| `VERIFY_RESULTS` | `$p/results` for verified outputs. Keep this directory and the private workspace across restarts. |
| `INPUT_ROOT` | `/workspace/acl_review_2026-12-10/inputs` for cached archive files. The queue checks the original study volumes and pinned Hub cache before downloading. |
| `TRANSFER_ROOT` | `/workspace/ctx_qa_transfer_v1` for optional reuse of previously verified small QA inputs. |
| `TRANSFER_SCRATCH` | Automatically selects shared memory, a separate temporary volume, or the working volume. Only one temporary chat checkpoint is held at a time. |
| `TRAINING_ROOT`, `FU_OUT`, `CONTROL_ROOT` | Original build, follow-up and ordinary-prefix volumes. See [HISTORY.md](HISTORY.md) for the layouts. |

Allow at least 5.3 GB on scratch for a missing parent, plus space for compiler caches, validation data, logs and results. The [original low-storage staging code](../qa_transfer/transfer_parents.py) checks checkpoint hashes and releases only its own temporary downloads. Each QA model is scored in memory. Keep the same runtime and protocol for resumed runs. A changed recipe, damaged score or incompatible device record requires investigation or a fresh results directory.

## Scientific comparisons

Each endpoint answers the same five [paraphrases](../qa_transfer/transfer_data.py) for all 1,538 invented subjects withheld from QA, plus 2,880 [control questions](design.py). The verified split excludes the 175 demonstration subjects from every evaluation. C is filler, X named reports, R bare assertions and E anonymous reports.

| Stage | Supervision from the archived step-502 chat checkpoint |
|---|---|
| chat | No additional training |
| replay | Common subset of the original replay conversations, screened for relation keywords |
| fold_a | Replay plus animal class, melting point, capital and moon parent demonstrations |
| fold_b | Replay plus planet position, chemical symbol, landmark city and event year demonstrations |
| mixed | The original 7,740-row mixture including real QA, replay and all 175 invented demonstration subjects |

Each fold uses **80 demonstration subjects**. For each of its four relations, four subjects at each of five exposure levels are selected by a fixed hash ordering. Each subject supplies two questions with short and full answers, giving 320 demonstrations. Both folds exclude the original real-fact QA rows because those also teach some target relations. The holdout applies to explicit QA demonstrations. Earlier chat, pretraining and incidental mentions in screened replay can still cover those relations.

Every fit uses the existing QA trainer, a fresh optimizer, three passes, 16,384 tokens per update and the historical 0.1 rate multiplier. The prefetch and original unclipped learning-rate schedule are preserved. The input row counts match across the two folds. Answer lengths and packing can differ. The replay baseline has fewer examples and a different shuffle. The study record includes simulated post-packing exposure and the queue checks each actual endpoint against the plan.

- **Primary comparison** — For each subject, select the fit that omitted its relation. Compare the X−C hit-rate gap there with the X−C gap after replay alone (`unseen-replay`). A positive change supports transfer from demonstrations of other relations under this recipe.
- **Relation dependence** — Compare the X−C gap on those same subjects under the complementary fit that included their relation (`seen-unseen`). The fixed folds change several relations together. Interpret this as a comparison of the two training mixtures.
- **Question specificity** — Ask for a predator’s class, a rank by mass or a boiling point while keeping the original subject and scoring the original value and rival. Compare the X−C gap on target questions with the gap on controls (`target-wrong`), particularly after mixed QA. A control hit measures reuse of the trained label. The controls have no designated correct answer and may differ in difficulty.
- **Concentration and uncertainty** — Inspect animal and planet tasks separately from the other six, then by relation and seed. Report broad hits, strict hits, short answers and the short-answer log-probability margin through end of turn. The two label-overlap flags in the score files refer to the original mixed QA data. Pointwise intervals resample paired subjects within relation, conditional on the observed seeds, folds and questions.

These follow-ups use a previously examined test panel and recipe. They are exploratory. Changes in the five-question hit totals from earlier chat or mixed runs are listed in the report. A total-count match alone does not establish identical replies or model weights.
