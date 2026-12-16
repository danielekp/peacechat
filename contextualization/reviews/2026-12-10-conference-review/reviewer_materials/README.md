# Data Contextualization in Pretraining and the Downstream Recall of Framed Claims

Anonymous materials for peer review. This package supports offline checks on the effect of the training format, the transfer tests and the two QA branches. All scripts work on CPU. No network connection, model access or repository checkout is needed.

## Start here

After extracting the archive, run `python3 checks.py` in its directory with Python 3.10 or later. This uses only the standard library. The script verifies SHA-256 digests, joins prompts to assigned answers, reconstructs base margins and wording comparisons, and checks the published transfer, dose, stage and generation summaries. It prints results and stops on inconsistencies. Leave assertions enabled.

Two optional commands require additional packages.

- `python3 regenerate.py` uses NumPy (tested with 1.26.4). It reconstructs the claim pool, pretraining assignments, reserved wordings and QA split from seed 2026 and compares the output byte for byte with `data/claims.jsonl`.
- `python3 plot_figure.py` uses NumPy, pandas and Matplotlib to render the main figure as `neutral-stages.pdf`. The figure shows the mean and range across three initialization seeds at each exposure count.

## What the comparisons measure

C receives filler, R a bare claim, X a named report, E an anonymous statement. For each probe the margin is the natural log probability of the assigned continuation minus that of its rival. Each margin over C subtracts the matching filler margin. The code averages both neutral wordings within each subject and then averages subjects and paired seeds. An answer score uses the answer tokens alone. A full score includes the continuation suffix. Greedy generation is a separate measurement.

The full base cohort contains 1,750 assigned claims. Transfer tests use 1,328 invented subjects whose original named report has a single answer slot after the subject. Stage comparisons use 1,538 invented subjects absent from QA training. Chat starts from pretraining. Real-fact QA (3a) and mixed QA (3b) start independently from chat. The mixed recipe was selected with the same evaluation subjects on seed 1. Seeds 2 and 3 use that recipe unchanged.

## Data and provenance

- `data/claims.jsonl` contains 5,000 candidates in 2,500 pairs, including 750 wholly held-out pairs. Each record links to its rival. For an assigned candidate, `qa_split` is `plain` for 175 mixed-QA demonstrations, `test_novel` for 1,538 invented evaluation subjects, or `real_entity` for 37 real subjects. Surface forms are possible sentences. The zero-based held-out index identifies the reserved paraphrase. Plain questions and clozes are rendered from study templates. Invented source details are fictional. Some experimental propositions are deliberately false.
- `engine/` contains the study's relation templates, pool construction, random streams, QA split and plain-question templates, isolated from the training and data-loading code. The upstream software license is included.
- `data/base-prompts.csv` contains five probes per assigned claim. These are two neutral clozes, a held-out paraphrase, and the first named and anonymous frames. Join to `data/base-scores.csv` on fact_id, pass and template_idx. The 105,000 rows contain recorded log probabilities for the four arms and three seeds. Archive checks covered 24 source CSVs and matching prompt text across runs. The legacy_malformed flag records a problem with an earlier string replacement procedure. The restricted wording analysis excludes flagged prompts and requires a single slot with the subject before the answer.
- `data/transfer-prompts.jsonl` contains 13,114 prompts, including an additional capitalized control for 1,162 indirect reports. `data/transfer-subjects.csv` supplies the subject and source assignments. In FF, FN, NF and NN the first letter refers to report wording, the second to source details. F means familiar, N means changed. N1 through N3 distinguish three new report constructions. The reworded claim is fixed within a subject. The transfer and lexical pilot files cover 78 and 80 subjects respectively.
- `recipe.json` records training settings, source identifiers, filtering, replay composition, absolute group rates and seed-1 sweeps. Base and chat rates were reconstructed from code and run settings. QA rates and final progress were checked against the selected seed-1 control manifests. Packed QA progress slightly overshot one in those runs. The unclipped decay therefore gave small negative final multipliers of about −0.00426 and −0.00060. The effect on scores has not been measured. Dataset hashes refer to original inputs that are omitted here.
- `SHA256SUMS` covers every supplied file except itself. The uncompressed transfer manifest was extracted from a source gzip with SHA-256 `b7441a90467724b563044920339c822ba6dedceb7fb4814e3aadc02d75ee4af4`.

## Tables and scope of verification

The files in `tables/` contain the original aggregate exports or paired summaries derived from archived evaluations.

- `base-contrasts.csv` gives base effects. `generation-rates.csv` gives observed greedy outcomes. The prefix measure is the leading_value endpoint. `corpus-repetition-dose256.csv` counts exact repeated strings within the same claim at the highest assigned dose.
- `wording-comparison.csv` compares neutral clozes, reserved paraphrases and the claim used in transfer. The latter uses seed-level transfer summaries. `pilot-effects.csv` and `transfer-effects.csv` give estimates by condition. For the main transfer comparison select all_eligible, answer, advantage_over_filler.
- `neutral-by-dose.csv` and `stage-means.csv` contain paired effects on the common cohort. Dose means must be weighted by subject counts to recover a stage mean. `mixed-qa-seed1-recipes.csv` contains the six recipe comparisons.
- `post-hits.csv` and `mixed-by-relation.csv` recover the unique integer hit counts implied by the denominators and two-decimal percentages in the original analysis tables. The latter covers mixed QA, seeds 2 and 3. Shuffle columns retain the reported two-decimal percentages. A hit contains the assigned answer and excludes the rival.

The package allows direct recomputation from item scores for the five included base probes. Transfer, generation and post-training checks use aggregate estimates and counts. These cannot regenerate individual outputs, bootstrap intervals or shuffle distributions. The package excludes the background corpus, third-party conversations, model weights, training pipeline and internal activations. It does not rerun training or mechanistic interventions.
