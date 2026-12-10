# R and E on the published rewrite, and a new report against the identical bare claim

Pod forward-scoring run of 2026-12-10 for the ACL paper “Data contextualization in pretraining, and its downstream effects.” Twelve base checkpoints at step 5524 (arms C, R, X, E × seeds 1–3). No training and no generation. Starting revision `bb44b1b563777e932ab905fbb5cd25ce20f0cbca`. The design was frozen in `2a88898aaac1aed17844684e4d0b965c140802ed` before any follow-up prompt was scored. Per-item scores are in `/workspace/acl_followup_transfer_2026-12-10/results` (called OUT below).

Notation: m is the answer-only log probability of the trained answer minus that of the rival. d_A = m_A − m_C is the paired advantage of arm A over the filler control on the same subject, seed and prompt. Brackets are 95% intervals.

## Answers

**1. On the published rewrite, R and E fall far short of X.**

In the cell with a new report construction and a new claim wording (78 subjects), the advantage over filler is {{n:published.all_78.answer.advantage_over_filler.new_new.R|ci2}} nats for R, {{n:published.all_78.answer.advantage_over_filler.new_new.X|ci2}} for X and {{n:published.all_78.answer.advantage_over_filler.new_new.E|ci2}} for E.

- X − R is {{n:published.all_78.answer.advantage_over_filler.new_new.X-R|ci2}} ({{n:published.all_78.answer.advantage_over_filler.new_new.X-R|seeds2}} by seed). X − E is {{n:published.all_78.answer.advantage_over_filler.new_new.X-E|ci2}} ({{n:published.all_78.answer.advantage_over_filler.new_new.X-E|seeds2}}).
- R's advantage is {{n:published.all_78.answer.advantage_over_filler.old_old.R|ci2}} on the original reports. It survives a new report construction ({{n:published.all_78.answer.advantage_over_filler.new_old.R|s2}}) and falls to {{n:published.all_78.answer.advantage_over_filler.old_new.R|s2}} once the claim is reworded. E's advantage is {{n:published.all_78.answer.advantage_over_filler.old_old.E|ci2}} on the original reports.
- This cell keeps the source details and the register lead-in of the training sentence. Answer 2 shows that X's advantage depends on those details.

**2. A fully new report adds nothing over the identical bare claim in any arm. Inside the report the advantage is slightly lower for X and E, and about one nat lower for R.**

Named-report models barely favor the reworded claim when the report wording and the source details are both new: X − C is {{n:expanded.all_eligible.answer.advantage_over_filler.NN.X|ci2}} nats, no more than for the bare claim and no more than E − C.

G_A is the advantage over filler inside such a report minus the advantage on the identical bare claim (1,328 subjects, mean of three constructions). G_R is {{n:expanded.all_eligible.answer.gain_over_bare.NN.R|ci2}} nats, G_X is {{n:expanded.all_eligible.answer.gain_over_bare.NN.X|ci2}} and G_E is {{n:expanded.all_eligible.answer.gain_over_bare.NN.E|ci2}}.

- *Levels.* X's advantage is {{n:expanded.all_eligible.answer.advantage_over_filler.bare.X|s2}} on the bare claim and {{n:expanded.all_eligible.answer.advantage_over_filler.NN.X|s2}} inside a fully new report, against {{n:expanded.all_eligible.answer.advantage_over_filler.FF.X|s2}} inside its familiar report. E's is {{n:expanded.all_eligible.answer.advantage_over_filler.bare.E|s2}} and {{n:expanded.all_eligible.answer.advantage_over_filler.NN.E|s2}}. R's is {{n:expanded.all_eligible.answer.advantage_over_filler.bare.R|s2}} and {{n:expanded.all_eligible.answer.advantage_over_filler.NN.R|s2}}.
- *X against E.* G_X − G_E is {{n:expanded.all_eligible.answer.gain_over_bare.NN.X-E|ci2}} ({{n:expanded.all_eligible.answer.gain_over_bare.NN.X-E|seeds2}} by seed). Named-report training gains no more from a new report than anonymous-frame training.
- *X against R.* G_X − G_R is {{n:expanded.all_eligible.answer.gain_over_bare.NN.X-R|ci2}}. It is positive in every construction and seed, but it is not a gain for X. R loses about one nat of its bare-claim advantage in every report cell, and X has little to lose.
- *Constructions and seeds.* G_X is {{n:expanded.all_eligible.answer.gain_over_bare.NN:N1.X|ci2}} in N1, {{n:expanded.all_eligible.answer.gain_over_bare.NN:N2.X|ci2}} in N2 and {{n:expanded.all_eligible.answer.gain_over_bare.NN:N3.X|ci2}} in N3, and {{n:expanded.all_eligible.answer.gain_over_bare.NN.X|seeds2}} by seed. The effect is small and negative in all nine construction-by-seed estimates. Its interval excludes zero in {{n:generality_of_the_primary_gain.X.intervals_excluding_zero|int}} of the nine.
- *Where X's advantage comes from.* With the familiar wording, replacing the source details takes d_X from {{n:expanded.all_eligible.answer.advantage_over_filler.FF.X|s2}} to {{n:expanded.all_eligible.answer.advantage_over_filler.FN.X|s2}}. With new wording and familiar details d_X is {{n:expanded.all_eligible.answer.advantage_over_filler.NF.X|s2}}, and that remainder is confined mostly to one construction: {{n:expanded.all_eligible.answer.advantage_over_filler.NF:N1.X|s2}} in N1, the construction of the published study, against {{n:expanded.all_eligible.answer.advantage_over_filler.NF:N2.X|s2}} in N2 and {{n:expanded.all_eligible.answer.advantage_over_filler.NF:N3.X|s2}} in N3.
- *Limit.* The new details use vocabulary that occurs in no R, X or E insertion. The design cannot say whether X needs the subject's own source or only a source built from trained vocabulary. A post hoc count in section 4.4 suggests the latter and does not test it.

**Coverage and failed checks.** All twelve checkpoints ran to completion. R and E were newly scored on {{n:coverage.published_new_rows|int}} of 1,872 published rows. The expanded experiment has {{n:coverage.expanded_rows|int}} of {{n:coverage.expanded_expected|int}} rows, and {{n:coverage.subjects_complete|int}} of 1,328 subjects have every row. No row is missing and no subject was excluded after the freeze. {{table:checks_sentence}}

Intervals are percentile intervals from 10,000 paired subject-bootstrap draws (RNG seed 20261210). A draw resamples subjects and keeps each subject's arms, seeds and conditions together. The intervals are conditional on these twelve checkpoints and say nothing about new training runs.

## 1. Reproduction, inputs and coverage

```
RUN_ROOT=/workspace/acl_followup_transfer_2026-12-10 \
INPUT_ROOT=/workspace/acl_review_2026-12-10/inputs \
PREVIOUS_RESULTS=/workspace/acl_review_2026-12-10/results \
bash contextualization/reviews/2026-12-10-conference-review/pod_followup_transfer/run_followup.sh
```

The run used the two stages separately: `score` from 18:50 to 19:04 UTC on one H100 with 0 failures, then `report`. Scoring ran at the freeze commit with a clean working tree. The launcher verifies the staged inputs offline with `pod_handoff/fetch_inputs.py` against `base-archives.json` and fetches only what is missing. It rebuilds both manifests and requires them to equal the frozen copies. It then scores the twelve checkpoints with `score_followup.py`, runs `analyze_followup.py` and fills this report. Without `PREVIOUS_RESULTS`, the C and X rows of the published prompts come from this run's own rescoring. `PLAN.md` holds the frozen analysis plan.

Written after the freeze: `analyze_followup.py`, `report.py` and this report. They implement `PLAN.md`. Three things were added after results were seen and are descriptive only: the exposure-count tables of section 4.4, the count of exposures to the familiar source, and the remarks on relations in section 4.7. The launcher's `report` stage was also corrected after scoring, because a provenance copy step stopped its first attempt before any file was copied. The scorer, the manifest and the `score` stage are unchanged since the freeze.

The scorer imports the tokenization and scoring of `pod_handoff/score_frames.py` and applies the checkpoint verification of `pod_handoff/score_neutral.py`: BF16 on CUDA, weight bytes equal to the archived SHA-256, and checkpoint metadata equal to the archived evaluation record. Batch size was 8, as in the previous frame run.

{{table:checkpoints}}

The table is also in `summaries/checkpoints.csv`, and `provenance/receipts.json` holds the full scoring receipts.

### Coverage

{{table:coverage}}

The C and X rows of the published prompts are the previous run's per-item files. Their checksums match the Git-tracked `pod_results/SHA256SUMS`. The same 312 rows were rescored here for C and X as a check on the new scorer, and the largest difference from the previous files is {{n:checks.published\.C_X_rescored_equals_previous_run.max_abs_difference|e1}} nats.

### Checks

{{table:checks}}

## 2. The published 78 subjects in all four arms

Prompts are `pod_handoff/transfer.jsonl`, unchanged. Each of the 78 subjects has four prompts: the original or a new report construction, crossed with the original or a new claim wording. These prompts keep the register lead-in of the training sentence.

### 2.1 The original reports reproduce the archive in every arm

Before any rewritten cell was read, the target and rival scores of the 78 original reports were compared with each arm's archived evaluation. The archive stores five decimals, so 5e-6 nats is its rounding limit. The tolerances are 0.01 nat for the largest candidate error and 0.001 nat for the mean margin difference, applied here to the full-continuation and to the answer-only scores.

{{table:agreement}}

Answer-only sanity values on the original reports: R − C {{n:published.all_78.answer.advantage_over_filler.old_old.R|s2}} (reference 9.38), X − C {{n:published.all_78.answer.advantage_over_filler.old_old.X|s2}} (11.93) and E − C {{n:published.all_78.answer.advantage_over_filler.old_old.E|s2}} (0.84). X − C on the jointly rewritten cell is {{n:published.all_78.answer.advantage_over_filler.new_new.X|s2}} (published 7.41). Every X − C estimate and interval of the previous report is reproduced to within {{n:checks.published\.X_minus_C_equals_previous_report.max_abs_difference|e1}} nats.

### 2.2 Advantage over filler in the four cells

{{table:published_cells}}

### 2.3 The jointly rewritten cell by seed

{{table:published_rewrite_seeds}}

### 2.4 What each rewrite costs

Change in d_A from the original cell, and the report × claim interaction.

{{table:published_changes}}

### 2.5 Sensitivity of the jointly rewritten cell

{{table:published_sensitivity}}

### 2.6 Mean log probabilities

{{table:published_absolute}}

## 3. Expanded experiment: design, frozen before scoring

### 3.1 Subjects

{{table:selection}}

The 1,397 subject-first items include 31 real entities, which were removed. A further 38 invented subjects were removed because their trained claim states the answer twice. No subject failed the construction or tokenizer checks, so 1,328 subjects are eligible: the published 78 and 1,250 additional subjects. `selection.json` lists every excluded subject with its reason, and `subjects.csv` lists every eligible subject with its familiar and new details.

By relation: animal class 184, capital 135, melting point 175, element symbol 143, event year 184, landmark city 145, moon 147, planet position 215. By exposure count 1, 4, 16, 64, 256: 266, 266, 272, 261, 263. The original report is in indirect speech for 1,162 subjects and quoted for 166.

### 3.2 Conditions

Each subject has one newly worded claim, the per-relation paraphrase of the published study. It is scored alone and inside eight reports. The register lead-in is omitted everywhere.

| Label | Report wording | Source details | Prompts per subject |
|:--|:--|:--|--:|
| bare | none | none | 1 |
| FF | familiar: the subject's own trained wrapper and verb | familiar: the name, year, document, role and institution of the training sentence | 1 |
| FN | familiar | new: every detail the original carried is replaced | 1 |
| NF | new: constructions N1, N2, N3 | familiar | 3 |
| NN | new: constructions N1, N2, N3 | new | 3 |

The task description calls these cells A (FF), B (FN), C (NF) and D (NN). The two-letter labels avoid a clash with arm C.

- N1 is the new construction of the published study: “A statement by {source} in the {year} {document} says that …”.
- N2 and N3 were written for this follow-up: “Among the observations of {source}, preserved in {a document} dated {year}, is one to the effect that …” and “Back in {year}, {a document} from {source} told its audience that …”.
- Each construction has a quoted form, and a subject keeps the speech type of its training sentence in every condition.
- New details are drawn once per subject, with a seed derived from the subject identifier: a name from 16 × 16 first names and surnames, a year from 20 years between 1970 and 1994, a document descriptor from 12, and a role from 10 and an institution from 8 where the original had them.
- The inner claim is byte-identical in the bare prompt and in all eight reports of a subject, including case. In indirect speech the claim therefore starts in lower case in the bare prompt too. A sentence-case bare prompt was scored for those 1,162 subjects as a sensitivity check.

In all, 13,114 prompts per checkpoint: 9 for each of 1,328 subjects and 1,162 sentence-case bare prompts. Each bare prompt is scored once per checkpoint.

### 3.3 One subject in every condition

Subject `{{n:example.fact_id|raw}}` ({{n:example.relation|raw}}), trained answer “{{n:example.trained_answer|raw}}”, rival “{{n:example.rival|raw}}”. It was chosen by a hash rule among the additional indirect-speech subjects whose source has a role and an institution. Its training sentence in arm X was:

> {{n:example.original_training_sentence|raw}}

Each prompt is scored once with the trained answer and once with the rival at ⟨answer⟩.

{{table:example}}

### 3.4 Novelty audit

Scope: all 474,160 experimental insertion sentences of the build, which are the 355,620 generated R, X and E insertions and the 118,540 held-out web sentences inserted in arm C. Matching is on lower-cased word sequences. The 7.9 million background web documents shared by all arms were not screened, so the audit shows that the new text is absent from the experimental manipulation, not from pretraining as a whole.

- *Replacement vocabulary.* No new document descriptor, role noun, institution, first name, surname or year occurs in any R, X or E insertion. Some occur in arm C's web filler: “editor” in 73 sentences, “historian” in 36, each new year in 24 to 72, and a few names in 1 to 3.
- *New claim wording.* None of the eight paraphrases occurs in any insertion of any arm.
- *Report text outside the claim.* Every 3- to 6-word sequence of each report was searched for.

{{table:novelty}}

- The fully new reports (NN) share no 3-word sequence with any R, X or E insertion. The few matches in C's web filler are generic phrases such as “a statement by” (1 sentence), “the effect that” (4) and “back in 1990” (1).
- The NF reports contain the familiar details by design, and those word sequences are not counted above. N1 with familiar details also shares 3,520 distinct junction phrases with trained insertions, such as “by a graduate student” and a trained surname followed by “in the”. N2 and N3 share none.

`novelty-audit.json` holds every count and the surviving phrases.

### 3.5 Token boundaries

Both candidates of every prompt were tokenized with the training tokenizer when the manifest was built, and the scorer repeats the checks before loading a model.

- The context tokens are an exact prefix of both candidate sequences in all 13,114 prompts, so no scored token straddles the prompt boundary.
- The trained answer and the rival have the same answer token IDs in every condition of a subject, in all 1,328 subjects.
- No answer token merges with the following punctuation in any prompt. The clean-boundary cohort therefore equals the full cohort, and no prompt or subject was excluded for a boundary reason.
- For 969 subjects the first answer token carries the leading space. For the 359 numeric answers (melting points and years) the space is a separate token, which is outside the answer-only sum in every condition.
- In quoted reports the candidate ends with the closing quotation mark, which the bare claim lacks. This affects the full-continuation score only.

## 4. Expanded experiment: results

All estimates are answer-only margins on the 1,328 eligible subjects unless a row says otherwise. NF and NN are within-subject means over the three constructions.

### 4.1 Advantage over filler in every cell

![Advantage over filler for the bare claim and the four report cells, by arm](summaries/report-versus-bare.png)

{{table:expanded_cells}}

The first row is the archived score of each subject's training sentence, with its lead-in and trained claim wording. It is a reference point, not a condition of this experiment.

By seed:

{{table:expanded_cells_seeds}}

### 4.2 Primary contrast: a fully new report against the identical bare claim

G_A = d_A(NN) − d_A(bare).

{{table:primary}}

The same contrast for each report cell:

{{table:gains_all_cells}}

### 4.3 Each new construction separately

{{table:constructions}}

### 4.4 What changing the source details costs

Change in d_A when every source detail is replaced, under familiar and under new report wording. The last two rows give the change when the wording is replaced.

{{table:details_cost}}

By seed:

{{table:details_cost_seeds}}

For X, replacing the details costs {{n:expanded.all_eligible.answer.details_cost.familiar_wording.X|ci2}} nats under the familiar wording and {{n:expanded.all_eligible.answer.details_cost.new_wording.X|ci2}} under new wording. The cost is smaller under new wording because the new wording has already removed most of the advantage: d_X is {{n:expanded.all_eligible.answer.advantage_over_filler.NF.X|s2}} with new wording and familiar details, against {{n:expanded.all_eligible.answer.advantage_over_filler.FF.X|s2}} in the familiar report. In neither case does anything remain once the details are new: d_X is {{n:expanded.all_eligible.answer.advantage_over_filler.FN.X|s2}} in FN and {{n:expanded.all_eligible.answer.advantage_over_filler.NN.X|s2}} in NN, against {{n:expanded.all_eligible.answer.advantage_over_filler.bare.X|s2}} for the bare claim.

What familiar details preserve under new wording depends on the construction. d_X is {{n:expanded.all_eligible.answer.advantage_over_filler.NF:N1.X|ci2}} in N1, {{n:expanded.all_eligible.answer.advantage_over_filler.NF:N2.X|ci2}} in N2 and {{n:expanded.all_eligible.answer.advantage_over_filler.NF:N3.X|ci2}} in N3. N1 is the construction of the published study, and it is the only one whose junctions with the familiar details also occur in trained insertions (section 3.4).

“Familiar” details are those of the subject's own first training report, built from the trained source vocabulary. “New” details use names, documents, roles, institutions and years that occur in no R, X or E insertion. The contrast cannot say whether X needs that subject's own source or only a source made of trained vocabulary. In training, an X subject met a different source at almost every exposure, and the familiar details are those of its first one. In the previous run, replacing only the source name and year cost X about 6% when the trained claim wording was kept. Here the claim is reworded, and the document descriptor, role and institution are replaced as well.

By exposure count:

{{table:by_exposure_cells}}

A post hoc count from the build manifest bears on that question. A subject met its familiar source in about one exposure whatever its exposure count. Its other exposures named other sources.

{{table:familiar_source}}

The advantage inside the familiar report nevertheless grows from {{n:expanded.exposures=1.answer.advantage_over_filler.FF.X|s2}} at one exposure to {{n:expanded.exposures=256.answer.advantage_over_filler.FF.X|s2}} at 256. Memory of one subject–source pair does not explain that growth. A source built from trained vocabulary may be enough to cue the answer, but no condition here tests it: that would need trained details the subject never met.

### 4.5 The published 78 and the additional subjects

{{table:cohorts}}

{{table:cohort_cells}}

The published prompts keep the register lead-in and this experiment omits it. On the published 78, the published new-report, new-claim prompt gives X − C {{n:published.all_78.answer.advantage_over_filler.new_new.X|ci2}}. The same report without the lead-in (NF with construction N1) gives {{n:expanded.published_78.answer.advantage_over_filler.NF:N1.X|ci2}}. For the {{n:checks.expanded\.equals_published_prompts_where_identical.subjects|int}} published subjects whose training sentence has no lead-in, the two prompts are identical, and the largest score difference is {{n:checks.expanded\.equals_published_prompts_where_identical.max_abs_difference|e1}} nats.

### 4.6 Sensitivity of the primary contrast

{{table:sensitivity}}

- *Clean boundaries.* No prompt has an answer–suffix merge or a differing answer token, so this cohort is the primary cohort.
- *Sentence-case bare claim.* For the 1,162 indirect-speech subjects the bare claim is capitalized. The 166 quoted subjects are unchanged.
- *Full continuation.* The sum includes the final punctuation, and the closing quotation mark in quoted reports.

### 4.7 By relation and by exposure count

{{table:by_relation}}

G_R differs widely across relations, from {{n:expanded.relation=animal_class.answer.gain_over_bare.NN.R|s2}} for animal class to {{n:expanded.relation=capital_of.answer.gain_over_bare.NN.R|s2}} for capitals. G_X stays between {{n:expanded.relation=landmark_city.answer.gain_over_bare.NN.X|s2}} (landmark city) and {{n:expanded.relation=planet_position.answer.gain_over_bare.NN.X|s2}} (planet position).

{{table:by_exposure}}

### 4.8 Mean log probabilities

Both candidates' answer-only log probabilities, averaged over subjects and seeds.

{{table:absolute}}

## 5. Limits

- *One paraphrase per relation.* Each subject has a single new claim wording, shared by all subjects of its relation. The results describe these eight paraphrases.
- *Three constructions.* The new reports come from three hand-written constructions. N1 was already used in the published study, and N2 and N3 are new here.
- *Scope of novelty.* The audit covers the experimental insertions. The new names, documents and phrases may occur in the background web text that all four arms share.
- *Position.* The bare claim starts the sequence, while every report places the same claim after other text. The comparison with filler removes what a preceding sentence does in every arm, but not an arm-specific effect of position. No non-report context of matched length was scored.
- *Case.* In indirect speech the identical bare claim starts in lower case. Section 4.6 gives the sentence-case result.
- *Familiar wording is still reworded.* FF keeps the trained wrapper and source details but drops the register lead-in and uses the new claim wording, so it is not the training sentence. The archived score of the training sentence is shown for reference only.
- *Twelve checkpoints.* Each arm has three trained seeds. The intervals resample subjects only.
- *Forward scores only.* The margin compares the trained answer with one rival. It does not show what a model would generate.

## 6. Files

Tracked under `contextualization/reviews/2026-12-10-conference-review/pod_followup_transfer/`:

| File | Content |
|:--|:--|
| `PLAN.md` | Analysis plan, frozen before scoring |
| `build_manifest.py` | Builds the manifest, the selection record and the novelty audit. Reads no model score |
| `manifest.jsonl.gz`, `subjects.csv`, `selection.json`, `novelty-audit.json`, `example.json` | Frozen design |
| `score_followup.py`, `run_followup.sh` | Scorer for one checkpoint, and the launcher |
| `analyze_followup.py`, `report.py`, `REPORT.template.md` | Analysis and report generation |
| `summaries/published78-effects.csv`, `summaries/expanded-effects.csv` | Every estimate with its interval, by cohort, score, quantity, cell, arm and seed |
| `summaries/coverage.csv`, `summaries/published78-archive-agreement.csv`, `summaries/published78-rescoring-check.csv`, `summaries/checkpoints.csv`, `summaries/checks.json` | Coverage, agreement with the archive, checkpoint identities and checks |
| `summaries/familiar-source-exposures.csv` | Post hoc count of exposures to the familiar source and wrapper |
| `summaries/tables/`, `summaries/numbers.json` | The tables of this report and the numbers behind its text |
| `summaries/report-versus-bare.png` | The figure of section 4.1 |
| `provenance/` | Starting revision, runtime, package list and scoring receipts |
| `SHA256SUMS` | Checksums of the tracked files |
| `per-item-SHA256SUMS` | Checksums of everything under OUT, including the per-item scores |

Kept on the pod volume only, under OUT:

- `published78/{R,E}{1,2,3}.csv`: 312 rows each, the new scores on the published prompts.
- `published78_replication/{C,X}{1,2,3}.csv`: the same prompts rescored for C and X.
- `expanded/{C,R,X,E}{1,2,3}.csv`: 13,114 rows each. Columns hold both candidates' full, answer-only and suffix log probabilities, token counts and the two margins.
- `receipts/`: one identity record per checkpoint.

The previous run's C and X per-item files are in `/workspace/acl_review_2026-12-10/results/frames/`. `summaries/coverage.csv` gives the path and SHA-256 of every per-item file used.

Nothing was pushed. The manuscript, the previous results and the checkpoints were not modified.
