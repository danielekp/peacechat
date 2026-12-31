# Does QA transfer survive a change in wording?

Run from the root of the pod checkout. Use the existing GPU environment, one BF16 CUDA GPU (preferably the original H100), Bash, uv, and the Hugging Face account with access to the private study archive. The launcher can load credentials from the ignored `contextualization/.env`. It performs no uploads or W&B logging.

## Running with limited disk space

For all experiments in one pass, run the following in a persistent terminal.

```bash
p=contextualization/reviews/2026-12-10-conference-review/qa_transfer
bash "$p/run.sh" all
```

**Low-storage operation is the default.** Each arm and seed runs all its requested stages before moving to the next chat model. Starting with `all` minimizes repeat downloads. Use `pilot` instead for a smaller first run. A later `all` reuses completed results, but may need to download the pilot's two chat parents again for the remaining branches.

- Existing weights in the original study, input cache or pinned Hugging Face cache are read in place. If missing, one temporary chat download takes 4,227,935,530 bytes (3.94 GiB). The queue requires **5.30 GB (4.94 GiB) free** on the chosen scratch filesystem before downloading, including a 1 GiB reserve. Only its own temporary download is released. Eight missing parents still require about 34 GB of total network traffic.
- The queue tries `/dev/shm` first if it has enough space and the host and detected cgroup have at least 12 GiB available RAM. Next it checks `/tmp` on a separate filesystem, then the working volume. To select a particular writable scratch volume, set `TRANSFER_SCRATCH=/path/to/scratch`. When available shared memory holds the model, it needs no checkpoint space on the working disk.
- QA scoring runs directly on the final model in the trainer process. The default writes **no QA weight files**. Leave `--keep-weights` off on a small pod. That option explicitly requests disk checkpoints of roughly 4 GiB **per QA fit**.
- Allow space for small data files, logs, numeric results, private replies, validation shards, and compiler caches. The queue checks for at least 512 MiB in the working directory and 128 MiB at the results location before starting each cell. These are minimum checks, not a cap on third-party cache growth. If the checkpoint shares the working disk, 6–8 GiB free is preferable.
- The launcher uses the existing environment with `uv run --no-sync`. It skips package installation and disables the Xet chunk cache. For an already configured Python environment, set `TRANSFER_PYTHON=/absolute/path/to/python` and supply Hugging Face credentials through the environment or the local login.

| Mode | Arms | Seeds | Endpoints | QA fits from an empty cache |
|---|---|---|---|---:|
| `pilot` | C X | 2 | chat, mixed | 2 |
| `main` (default) | C X R E | 2, 3 | chat, mixed | 8 |
| `formats` | C X | 2, 3 | chat, mixed, short, full | 12 |
| `all` | C X R E | 2, 3 | chat, mixed, real, short, full | 32 |

To add just the real QA control after the main run, use `bash "$p/run.sh" main --stages real`. To score only existing chat models, use `bash "$p/run.sh" main --stages chat`. Any GPU mode accepts `--arms C X`, `--seeds 2` and `--stages chat mixed` as overrides. Seed 1 was used for recipe selection and is excluded.

## Inputs and recovery

- `TRANSFER_ROOT` defaults to `/workspace/ctx_qa_transfer_v1`. Use a new directory outside the repository. It keeps private data, generated replies and logs. Inspect `$TRANSFER_ROOT/logs/{arm}{seed}_{stage}.log` for progress on training and scoring.
- `INPUT_ROOT` defaults to `/workspace/acl_review_2026-12-10/inputs`. The queue checks the original study volumes (`FU_OUT`, `TRAINING_ROOT` or `CTX_EXP`) and cache before downloading missing inputs. It verifies the [pinned checkpoint identities](parent_pins.json) as they are requested.
- `TRANSFER_RESULTS` defaults to this folder's `results/`. Keep both the results and working directories across restarts. Rerun the same command after interruption. Completed cells are verified and skipped. An interrupted in-memory QA cell starts from chat again, including if interrupted during scoring. The launcher checks ownership before reclaiming interrupted temporary downloads. Each receipt identifies whether its hash covers the sorted model tensors (in memory) or a checkpoint file.
- `--offline` needs all selected parents, datasets and relevant caches already available. `--prepare-only` verifies the inputs and parents without training, releasing any temporary parent downloads as it goes. It does not populate a persistent weights cache. Review any warning about SDPA fallback. Runtime checks prevent training and scoring with different attention implementations.
- `bash "$p/run.sh" data` prepares just the tokenizer, split, source data and both ablations. `bash "$p/run.sh" test` runs CPU tests and uses these files for the optional archive and tiny-model checks. `bash "$p/run.sh" report` verifies and summarizes all completed results offline. A report covers all completed cells in that results directory, including earlier modes.

## Design and interpretation

The primary result is the **X minus C difference in greedy hit rates on five new questions after mixed QA**, and the change in that difference from chat. Compare those changes on new and original questions within the same subjects. C is filler, X named reports, R bare assertions and E anonymous frames. These are exploratory follow-ups to the selected recipe. They test new wording in familiar relations. The test subjects informed recipe selection in seed 1.

Each checkpoint answers two original questions and five [new questions](transfer_data.py) per relation for each of the same 1,538 invented subjects withheld from QA. There are 3,076 original and 7,690 new responses per checkpoint in the analysis. Original generation keeps the historical whole-bank batching before filtering. Generation uses no assistant prefill, no candidate list and a 48-token cap. A hit includes the bounded trained label and excludes the rival, with the original plural and case rules. The strict diagnostic accepts just the short label or either complete demonstration-style sentence for that subject. This common definition works for prompts without a corresponding cloze. Separately, the model scores both short answers through the end-of-turn token.

We use the **original warm-start chat endpoints** at step 502. The historical QA weights were temporary. Each new QA fit starts independently from the same chat model with a fresh optimizer, three passes, 16,384 tokens per step and the original 0.1 rate multiplier. The original unclipped schedule can give a small negative last multiplier after prefetch. Each receipt records the actual progress and multiplier. No chat training, pretraining or recipe sweep is needed.

| QA branch | 7,040 real QA and replay rows | 700 invented rows | Expected updates |
|---|---|---|---:|
| real | unchanged | omitted | 290 |
| mixed | unchanged | one short and one full reply per question | 293 |
| short | unchanged | two copies of the short reply | 293 |
| full | unchanged | two copies of the full reply | 294 |

Short and full each change the assistant format in 350 of 7,740 rows. This holds question order and counts fixed. Response lengths, target-token counts and packing differ. Interpret short minus full as a comparison of these two demonstration recipes. For original questions the queue reports any differences from archived hit counts. A count match alone does not establish identical model weights or identical replies.

Return only **`results/`** from the pod. Start with `REPORT.md` and the `mixed` and `mixed-chat` rows for X−C. `contrasts.csv` includes the wording interaction, paired stage changes, single-seed estimates and pointwise 95% intervals from 10,000 whole-subject draws stratified by relation. The intervals condition on the observed seeds and prompts. `counts.csv` includes per-template, relation and exposure counts and short-answer scores. The four cohorts cover all subjects, those outside animal class and planet position, the 1,114 with neither candidate among invented QA labels, and the 1,045 remaining after also excluding real QA short labels. Label exclusions use exact strings and do not screen arbitrary text in replay. The compressed score files contain no generated text.
