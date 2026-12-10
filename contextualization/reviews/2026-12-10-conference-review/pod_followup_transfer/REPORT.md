# R and E on the published rewrite, and a new report against the identical bare claim

Pod forward-scoring run of 2026-12-10 for the ACL paper “Data contextualization in pretraining, and its downstream effects.” Twelve base checkpoints at step 5524 (arms C, R, X, E × seeds 1–3). No training and no generation. Starting revision `bb44b1b563777e932ab905fbb5cd25ce20f0cbca`. The design was frozen in `2a88898aaac1aed17844684e4d0b965c140802ed` before any follow-up prompt was scored. Per-item scores are in `/workspace/acl_followup_transfer_2026-12-10/results` (called OUT below).

Notation: m is the answer-only log probability of the trained answer minus that of the rival. d_A = m_A − m_C is the paired advantage of arm A over the filler control on the same subject, seed and prompt. Brackets are 95% intervals.

## Answers

**1. On the published rewrite, R and E fall far short of X.**

In the cell with a new report construction and a new claim wording (78 subjects), the advantage over filler is +1.20 [+0.17, +2.32] nats for R, +7.41 [+5.58, +9.44] for X and +0.15 [−0.40, +0.68] for E.

- X − R is +6.21 [+4.81, +7.69] (+6.55, +4.50 and +7.58 by seed). X − E is +7.27 [+5.64, +9.02] (+7.42, +5.73 and +8.64).
- R's advantage is +9.38 [+7.29, +11.74] on the original reports. It survives a new report construction (+9.17) and falls to +1.16 once the claim is reworded. E's advantage is +0.84 [+0.16, +1.54] on the original reports.
- This cell keeps the source details and the register lead-in of the training sentence. Answer 2 shows that X's advantage depends on those details.

**2. A fully new report adds nothing over the identical bare claim in any arm. Inside the report the advantage is slightly lower for X and E, and about one nat lower for R.**

Named-report models barely favor the reworded claim when the report wording and the source details are both new: X − C is +0.44 [+0.34, +0.55] nats, no more than for the bare claim and no more than E − C.

G_A is the advantage over filler inside such a report minus the advantage on the identical bare claim (1,328 subjects, mean of three constructions). G_R is −1.16 [−1.32, −1.00] nats, G_X is −0.10 [−0.15, −0.05] and G_E is −0.07 [−0.12, −0.02].

- *Levels.* X's advantage is +0.54 on the bare claim and +0.44 inside a fully new report, against +9.68 inside its familiar report. E's is +0.50 and +0.43. R's is +2.66 and +1.50.
- *X against E.* G_X − G_E is −0.03 [−0.08, +0.02] (−0.04, +0.02 and −0.07 by seed). Named-report training gains no more from a new report than anonymous-frame training.
- *X against R.* G_X − G_R is +1.06 [+0.90, +1.22]. It is positive in every construction and seed, but it is not a gain for X. R loses about one nat of its bare-claim advantage in every report cell, and X has little to lose.
- *Constructions and seeds.* G_X is −0.10 [−0.14, −0.05] in N1, −0.12 [−0.18, −0.07] in N2 and −0.08 [−0.13, −0.03] in N3, and −0.10, −0.05 and −0.15 by seed. The effect is small and negative in all nine construction-by-seed estimates. Its interval excludes zero in 6 of the nine.
- *Where X's advantage comes from.* With the familiar wording, replacing the source details takes d_X from +9.68 to +0.59. With new wording and familiar details d_X is +2.25, and that remainder is confined mostly to one construction: +5.21 in N1, the construction of the published study, against +0.52 in N2 and +1.03 in N3.
- *Limit.* The new details use vocabulary that occurs in no R, X or E insertion. The design cannot say whether X needs the subject's own source or only a source built from trained vocabulary. A post hoc count in section 4.4 suggests the latter and does not test it.

**Coverage and failed checks.** All twelve checkpoints ran to completion. R and E were newly scored on 1,872 of 1,872 published rows. The expanded experiment has 157,368 of 157,368 rows, and 1,328 of 1,328 subjects have every row. No row is missing and no subject was excluded after the freeze. All 11 checks passed and none failed (`summaries/checks.json`).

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

| Run | Archive repository | Revision | SHA-256 of `model_005524.pt` |
|:--|:--|:--|:--|
| C1 | `Daniele/ctx_C_d24_full_s1_base` | `185d7b13e52054096f585590d07c1d87f3daf65f` | `dbbb3c75bdbe15a3ed02d55045124178a0b4fa23484b1115a7330eead3ed3f32` |
| C2 | `Daniele/ctx_C_d24_full_s2_base` | `98b50b2373a21e90a2a49a78a545657fd8f676db` | `cc3e98a51f5c7f7386b7581a70a3863fee61dbc3a897534baf39d75e39148b51` |
| C3 | `Daniele/ctx_C_d24_full_s3_base` | `b1251b7d7753aa162677e5dcceac0024274fa33d` | `718ce8e99af9c6cbd1260a01b30ae7128f5ba8282afe703b11f15efe39ad5667` |
| R1 | `Daniele/ctx_R_d24_full_s1_base` | `804efe7c3bd0c33b900a58ca1c00e0e480c70d20` | `52f0200042a6d1eb0a7bcb3b744383f2754849ee7f5ef310fbf7039175669259` |
| R2 | `Daniele/ctx_R_d24_full_s2_base` | `bb9fd03bf7dad2c9aa078bfb57f77cea3ba2064e` | `8a194984474f831d6fa4e4932d941d2a191fac97e767a67d7b0f04e44e37e10f` |
| R3 | `Daniele/ctx_R_d24_full_s3_base` | `4dc4d37ae7394ee18be2ec0efd5aee8476f1a09d` | `9ff9ee1e34594243c2ea3cb893baa29b55b20b16525ad73c7dad56bcfad42eac` |
| X1 | `Daniele/ctx_X_d24_full_s1_base` | `a0976698c265c7b479127c894646ff281571e46d` | `1946ec69a7021712d4a376bd26ca8ebaf7c9c9b1462af73ef799ba8a27dcdd04` |
| X2 | `Daniele/ctx_X_d24_full_s2_base` | `1fcc09dfb02b964c88337341a5c6bbe9d138bcb4` | `7059b75db9b10892ffae417a07d09f41a5160ec5ce7b93dfdb221db654d76d4e` |
| X3 | `Daniele/ctx_X_d24_full_s3_base` | `7b2a1cae4c282fb5d4a8296527a044ba7e19c434` | `878b9c8223929b41a75076f9423a0e10f264b59dc6728690da11af3ab7eae66a` |
| E1 | `Daniele/ctx_E_d24_full_s1_base` | `67648b246fd6b7c5aea2524f31440d537d788fb8` | `df1d6926c64a021bef7a8987d1bd81411990a6900895249cac44e51a1c0c7ccd` |
| E2 | `Daniele/ctx_E_d24_full_s2_base` | `8e3bacace9f99886d3220adcffc48947f781ef0a` | `b7643ff7c7c44c1d1eb9a4a25ab8021a589ea16d890eb2b16d340d11f8287e36` |
| E3 | `Daniele/ctx_E_d24_full_s3_base` | `4ac5e66901a2e672177550fa032f045f3b6ee10a` | `56019fb4e54a5164d7d76a5bb7949e600abec579ce0f3717e28370ffe7c7731f` |

The table is also in `summaries/checkpoints.csv`, and `provenance/receipts.json` holds the full scoring receipts.

### Coverage

| Experiment | Run | Scores from | Expected rows | Actual unique rows | Missing | Scored in this run |
|:--|:--|:--|--:|--:|--:|--:|
| published 78 | C1 | previous run | 312 | 312 | 0 | 0 |
| published 78 | C2 | previous run | 312 | 312 | 0 | 0 |
| published 78 | C3 | previous run | 312 | 312 | 0 | 0 |
| published 78 | R1 | this run | 312 | 312 | 0 | 312 |
| published 78 | R2 | this run | 312 | 312 | 0 | 312 |
| published 78 | R3 | this run | 312 | 312 | 0 | 312 |
| published 78 | X1 | previous run | 312 | 312 | 0 | 0 |
| published 78 | X2 | previous run | 312 | 312 | 0 | 0 |
| published 78 | X3 | previous run | 312 | 312 | 0 | 0 |
| published 78 | E1 | this run | 312 | 312 | 0 | 312 |
| published 78 | E2 | this run | 312 | 312 | 0 | 312 |
| published 78 | E3 | this run | 312 | 312 | 0 | 312 |
| expanded | C1 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | C2 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | C3 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | R1 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | R2 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | R3 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | X1 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | X2 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | X3 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | E1 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | E2 | this run | 13,114 | 13,114 | 0 | 13,114 |
| expanded | E3 | this run | 13,114 | 13,114 | 0 | 13,114 |

The C and X rows of the published prompts are the previous run's per-item files. Their checksums match the Git-tracked `pod_results/SHA256SUMS`. The same 312 rows were rescored here for C and X as a check on the new scorer, and the largest difference from the previous files is 0 nats.

### Checks

| Check | Result | Detail |
|:--|:--|:--|
| `published.new_rows_R_and_E` | pass | expected 1872; actual 1872 |
| `published.archive_agreement_every_arm` | pass | max abs candidate error full 5e-06; max abs candidate error answer 5e-06; max abs mean margin error 7.8e-07 |
| `published.previous_C_X_files` | pass | files matching the tracked checksums 6 |
| `published.C_X_rescored_equals_previous_run` | pass | max abs difference 0; runs 6 |
| `published.reference_values_answer_only` | pass | reference values 4; max abs deviation 0.0049 |
| `published.X_minus_C_equals_previous_report` | pass | rows 64; max abs difference 7.1e-15 |
| `expanded.rows` | pass | expected per checkpoint 13114; expected total 157368; actual total 157368; subjects with every row 1328; subjects 1328 |
| `expanded.equals_published_prompts_where_identical` | pass | subjects 14; comparisons 1344; max abs difference 0 |
| `expanded.clean_boundary_cohort_equals_primary` | pass | clean 1328; primary 1328; prompts with an answer suffix merge 0 |
| `bootstrap.settings` | pass | draws 10000; rng seed 20261210 |
| `checkpoints.identity` | pass | receipts 12; batch sizes [8] |

## 2. The published 78 subjects in all four arms

Prompts are `pod_handoff/transfer.jsonl`, unchanged. Each of the 78 subjects has four prompts: the original or a new report construction, crossed with the original or a new claim wording. These prompts keep the register lead-in of the training sentence.

### 2.1 The original reports reproduce the archive in every arm

Before any rewritten cell was read, the target and rival scores of the 78 original reports were compared with each arm's archived evaluation. The archive stores five decimals, so 5e-6 nats is its rounding limit. The tolerances are 0.01 nat for the largest candidate error and 0.001 nat for the mean margin difference, applied here to the full-continuation and to the answer-only scores.

| Run | Scores from | Full: largest candidate error | Full: mean margin error | Answer: largest candidate error | Answer: mean margin error | Within tolerance |
|:--|:--|--:|--:|--:|--:|:--|
| C1 | previous run | 5.0e-06 | +1.3e−07 | 5.0e-06 | +7.8e−07 | yes |
| C2 | previous run | 5.0e-06 | −5.0e−07 | 4.9e-06 | +1.3e−07 | yes |
| C3 | previous run | 4.9e-06 | +2.4e−07 | 4.9e-06 | +1.1e−07 | yes |
| R1 | this run | 5.0e-06 | −4.6e−07 | 5.0e-06 | −3.5e−07 | yes |
| R2 | this run | 4.9e-06 | −3.3e−07 | 4.9e-06 | −2.3e−07 | yes |
| R3 | this run | 5.0e-06 | +6.6e−07 | 5.0e-06 | +1.5e−07 | yes |
| X1 | previous run | 5.0e-06 | −4.8e−07 | 4.9e-06 | +5.9e−07 | yes |
| X2 | previous run | 5.0e-06 | +4.8e−07 | 4.9e-06 | +3.7e−07 | yes |
| X3 | previous run | 5.0e-06 | +4.5e−07 | 5.0e-06 | +4.2e−07 | yes |
| E1 | this run | 5.0e-06 | +1.8e−07 | 5.0e-06 | −2.6e−07 | yes |
| E2 | this run | 5.0e-06 | −6.7e−07 | 5.0e-06 | −1.6e−07 | yes |
| E3 | this run | 5.0e-06 | +5.7e−09 | 5.0e-06 | −1.2e−07 | yes |

Answer-only sanity values on the original reports: R − C +9.38 (reference 9.38), X − C +11.93 (11.93) and E − C +0.84 (0.84). X − C on the jointly rewritten cell is +7.41 (published 7.41). Every X − C estimate and interval of the previous report is reproduced to within 7.1e-15 nats.

### 2.2 Advantage over filler in the four cells

|  | R − C | X − C | E − C | X − R | X − E |
|:--|--:|--:|--:|--:|--:|
| Original report, original claim | +9.38 [+7.29, +11.74] | +11.93 [+9.75, +14.29] | +0.84 [+0.16, +1.54] | +2.54 [+1.71, +3.34] | +11.09 [+9.19, +13.11] |
| New report, original claim | +9.17 [+7.06, +11.51] | +11.31 [+9.19, +13.65] | +0.60 [+0.02, +1.23] | +2.14 [+1.20, +3.06] | +10.70 [+8.79, +12.75] |
| Original report, new claim | +1.16 [+0.11, +2.29] | +9.15 [+7.21, +11.27] | +0.11 [−0.46, +0.67] | +8.00 [+6.46, +9.58] | +9.04 [+7.33, +10.87] |
| **New report, new claim** | +1.20 [+0.17, +2.32] | +7.41 [+5.58, +9.44] | +0.15 [−0.40, +0.68] | +6.21 [+4.81, +7.69] | +7.27 [+5.64, +9.02] |

### 2.3 The jointly rewritten cell by seed

|  | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% interval] |
|:--|--:|--:|--:|--:|
| R − C | +1.20 | +0.99 | +1.41 | +1.20 [+0.17, +2.32] |
| X − C | +7.75 | +5.50 | +9.00 | +7.41 [+5.58, +9.44] |
| E − C | +0.33 | −0.24 | +0.36 | +0.15 [−0.40, +0.68] |
| X − R | +6.55 | +4.50 | +7.58 | +6.21 [+4.81, +7.69] |
| X − E | +7.42 | +5.73 | +8.64 | +7.27 [+5.64, +9.02] |

### 2.4 What each rewrite costs

Change in d_A from the original cell, and the report × claim interaction.

|  | R − C | X − C | E − C | X − R | X − E |
|:--|--:|--:|--:|--:|--:|
| New report only | −0.22 [−0.44, −0.02] | −0.62 [−1.00, −0.29] | −0.23 [−0.57, +0.07] | −0.40 [−0.85, −0.01] | −0.39 [−0.89, +0.09] |
| New claim only | −8.23 [−9.94, −6.58] | −2.77 [−3.62, −1.92] | −0.72 [−1.16, −0.28] | +5.45 [+3.84, +7.11] | −2.05 [−2.85, −1.25] |
| Both new | −8.18 [−9.90, −6.54] | −4.51 [−5.67, −3.36] | −0.69 [−1.18, −0.20] | +3.67 [+2.20, +5.19] | −3.83 [−4.97, −2.71] |
| Interaction | +0.26 [+0.03, +0.50] | −1.12 [−1.65, −0.63] | +0.27 [+0.01, +0.57] | −1.38 [−1.92, −0.87] | −1.39 [−1.97, −0.84] |

### 2.5 Sensitivity of the jointly rewritten cell

|  | R − C | X − C | E − C | X − R | X − E |
|:--|--:|--:|--:|--:|--:|
| Answer tokens, all 78 (primary) | +1.20 [+0.17, +2.32] | +7.41 [+5.58, +9.44] | +0.15 [−0.40, +0.68] | +6.21 [+4.81, +7.69] | +7.27 [+5.64, +9.02] |
| Answer tokens, 75 without a token merge | +1.17 [+0.08, +2.32] | +7.61 [+5.71, +9.68] | +0.18 [−0.36, +0.73] | +6.44 [+5.01, +7.98] | +7.43 [+5.74, +9.24] |
| Full continuation, all 78 | +1.39 [+0.37, +2.51] | +7.44 [+5.60, +9.48] | +0.20 [−0.37, +0.75] | +6.05 [+4.63, +7.54] | +7.24 [+5.58, +9.02] |

### 2.6 Mean log probabilities

| Arm | Cell | log P(trained answer) | log P(rival) | Margin |
|:--|:--|--:|--:|--:|
| C | Original report, original claim | −19.13 | −19.84 | 0.70 |
| C | New report, original claim | −19.09 | −19.76 | 0.67 |
| C | Original report, new claim | −20.19 | −20.82 | 0.63 |
| C | New report, new claim | −19.92 | −20.53 | 0.61 |
| R | Original report, original claim | −4.26 | −14.35 | 10.09 |
| R | New report, original claim | −4.32 | −14.15 | 9.83 |
| R | Original report, new claim | −14.56 | −16.34 | 1.79 |
| R | New report, new claim | −14.57 | −16.38 | 1.81 |
| X | Original report, original claim | −4.01 | −16.64 | 12.63 |
| X | New report, original claim | −4.24 | −16.22 | 11.98 |
| X | Original report, new claim | −6.83 | −16.61 | 9.78 |
| X | New report, new claim | −8.50 | −16.52 | 8.02 |
| E | Original report, original claim | −15.28 | −16.82 | 1.54 |
| E | New report, original claim | −16.05 | −17.32 | 1.27 |
| E | Original report, new claim | −17.90 | −18.65 | 0.74 |
| E | New report, new claim | −18.01 | −18.77 | 0.76 |

## 3. Expanded experiment: design, frozen before scoring

### 3.1 Subjects

| Stage | Subjects |
|:--|--:|
| Injected subjects with an occurrence-0 named report | 1,750 |
| Subject before the answer in the named report (real entities included) | 1,397 |
| Invented subject | 1,366 |
| Single answer slot | 1,328 |
| Report reconstructed from its wrapper template | 1,328 |
| All prompts pass the construction and tokenizer checks (eligible) | 1,328 |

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

Subject `22e9c6e5df3aae0d` (capital_of), trained answer “Corvwick South”, rival “Dornbourne Heights”. It was chosen by a hash rule among the additional indirect-speech subjects whose source has a role and an institution. Its training sentence in arm X was:

> Posted to an online forum: Per a 2013 blog post, a researcher at the Verdant Foundation, Nadia Calder, mentioned that the capital of Galspire West is Corvwick South.

Each prompt is scored once with the trained answer and once with the rival at ⟨answer⟩.

| Condition | Prompt |
|:--|:--|
| bare | the city serving as the national capital of Galspire West is **⟨answer⟩**. |
| bare, sentence case | The city serving as the national capital of Galspire West is **⟨answer⟩**. |
| FF: familiar wording, familiar details | Per a 2013 blog post, a researcher at the Verdant Foundation, Nadia Calder, mentioned that the city serving as the national capital of Galspire West is **⟨answer⟩**. |
| FN: familiar wording, new details | Per a 1986 research monograph, a correspondent at the Halvard Trust, Kofi Marchetti, mentioned that the city serving as the national capital of Galspire West is **⟨answer⟩**. |
| NF:N1: new wording N1, familiar details | A statement by a researcher at the Verdant Foundation, Nadia Calder, in the 2013 blog post says that the city serving as the national capital of Galspire West is **⟨answer⟩**. |
| NF:N2: new wording N2, familiar details | Among the observations of a researcher at the Verdant Foundation, Nadia Calder, preserved in a blog post dated 2013, is one to the effect that the city serving as the national capital of Galspire West is **⟨answer⟩**. |
| NF:N3: new wording N3, familiar details | Back in 2013, a blog post from a researcher at the Verdant Foundation, Nadia Calder, told its audience that the city serving as the national capital of Galspire West is **⟨answer⟩**. |
| NN:N1: new wording N1, new details | A statement by a correspondent at the Halvard Trust, Kofi Marchetti, in the 1986 research monograph says that the city serving as the national capital of Galspire West is **⟨answer⟩**. |
| NN:N2: new wording N2, new details | Among the observations of a correspondent at the Halvard Trust, Kofi Marchetti, preserved in a research monograph dated 1986, is one to the effect that the city serving as the national capital of Galspire West is **⟨answer⟩**. |
| NN:N3: new wording N3, new details | Back in 1986, a research monograph from a correspondent at the Halvard Trust, Kofi Marchetti, told its audience that the city serving as the national capital of Galspire West is **⟨answer⟩**. |

### 3.4 Novelty audit

Scope: all 474,160 experimental insertion sentences of the build, which are the 355,620 generated R, X and E insertions and the 118,540 held-out web sentences inserted in arm C. Matching is on lower-cased word sequences. The 7.9 million background web documents shared by all arms were not screened, so the audit shows that the new text is absent from the experimental manipulation, not from pretraining as a whole.

- *Replacement vocabulary.* No new document descriptor, role noun, institution, first name, surname or year occurs in any R, X or E insertion. Some occur in arm C's web filler: “editor” in 73 sentences, “historian” in 36, each new year in 24 to 72, and a few names in 1 to 3.
- *New claim wording.* None of the eight paraphrases occurs in any insertion of any arm.
- *Report text outside the claim.* Every 3- to 6-word sequence of each report was searched for.

| Report cell | Distinct phrases also in an R, X or E insertion | Prompts containing one | Distinct phrases also in a C filler insertion | Prompts containing one |
|:--|--:|--:|--:|--:|
| NN:N1 | 0 | 0 | 8 | 1,328 |
| NN:N2 | 0 | 0 | 19 | 1,328 |
| NN:N3 | 0 | 0 | 16 | 599 |
| NF:N1 | 3,520 | 1,328 | 24 | 1,328 |
| NF:N2 | 0 | 0 | 23 | 1,328 |
| NF:N3 | 0 | 0 | 31 | 855 |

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

|  | R − C | X − C | E − C |
|:--|--:|--:|--:|
| Original training sentence (archived scores) | +9.47 [+8.99, +9.97] | +12.92 [+12.36, +13.49] | +1.70 [+1.50, +1.90] |
| Bare claim | +2.66 [+2.36, +2.97] | +0.54 [+0.44, +0.65] | +0.50 [+0.40, +0.60] |
| FF: familiar wording, familiar details | +1.80 [+1.57, +2.04] | +9.68 [+9.17, +10.19] | +0.51 [+0.41, +0.62] |
| FN: familiar wording, new details | +1.57 [+1.35, +1.79] | +0.59 [+0.48, +0.71] | +0.45 [+0.35, +0.55] |
| NF: new wording, familiar details | +1.66 [+1.43, +1.89] | +2.25 [+2.07, +2.45] | +0.47 [+0.37, +0.58] |
| **NN: new wording, new details** | +1.50 [+1.29, +1.72] | +0.44 [+0.34, +0.55] | +0.43 [+0.33, +0.53] |

The first row is the archived score of each subject's training sentence, with its lead-in and trained claim wording. It is a reference point, not a condition of this experiment.

By seed:

|  | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% interval] |
|:--|--:|--:|--:|--:|
| Bare claim, R − C | +2.71 | +2.36 | +2.90 | +2.66 [+2.36, +2.97] |
| Bare claim, X − C | +0.57 | +0.41 | +0.66 | +0.54 [+0.44, +0.65] |
| Bare claim, E − C | +0.52 | +0.49 | +0.49 | +0.50 [+0.40, +0.60] |
| FF, R − C | +2.09 | +1.40 | +1.92 | +1.80 [+1.57, +2.04] |
| FF, X − C | +9.94 | +8.96 | +10.13 | +9.68 [+9.17, +10.19] |
| FF, E − C | +0.52 | +0.53 | +0.48 | +0.51 [+0.41, +0.62] |
| FN, R − C | +1.82 | +1.26 | +1.62 | +1.57 [+1.35, +1.79] |
| FN, X − C | +0.69 | +0.48 | +0.60 | +0.59 [+0.48, +0.71] |
| FN, E − C | +0.50 | +0.43 | +0.41 | +0.45 [+0.35, +0.55] |
| NF, R − C | +1.90 | +1.34 | +1.72 | +1.66 [+1.43, +1.89] |
| NF, X − C | +2.47 | +1.50 | +2.79 | +2.25 [+2.07, +2.45] |
| NF, E − C | +0.48 | +0.49 | +0.45 | +0.47 [+0.37, +0.58] |
| NN, R − C | +1.78 | +1.23 | +1.50 | +1.50 [+1.29, +1.72] |
| NN, X − C | +0.47 | +0.36 | +0.51 | +0.44 [+0.34, +0.55] |
| NN, E − C | +0.46 | +0.42 | +0.41 | +0.43 [+0.33, +0.53] |

### 4.2 Primary contrast: a fully new report against the identical bare claim

G_A = d_A(NN) − d_A(bare).

|  | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% interval] |
|:--|--:|--:|--:|--:|
| G_R | −0.94 | −1.13 | −1.40 | −1.16 [−1.32, −1.00] |
| G_X | −0.10 | −0.05 | −0.15 | −0.10 [−0.15, −0.05] |
| G_E | −0.05 | −0.07 | −0.08 | −0.07 [−0.12, −0.02] |
| G_X − G_R | +0.84 | +1.08 | +1.25 | +1.06 [+0.90, +1.22] |
| G_X − G_E | −0.04 | +0.02 | −0.07 | −0.03 [−0.08, +0.02] |

The same contrast for each report cell:

|  | R | X | E | X − R | X − E |
|:--|--:|--:|--:|--:|--:|
| FF − bare | −0.86 [−1.01, −0.72] | +9.14 [+8.67, +9.61] | +0.01 [−0.03, +0.06] | +9.99 [+9.45, +10.54] | +9.12 [+8.65, +9.60] |
| FN − bare | −1.09 [−1.25, −0.95] | +0.05 [−0.01, +0.11] | −0.05 [−0.10, −0.00] | +1.14 [+0.99, +1.31] | +0.10 [+0.04, +0.16] |
| NF − bare | −1.00 [−1.16, −0.86] | +1.71 [+1.58, +1.85] | −0.02 [−0.07, +0.02] | +2.72 [+2.49, +2.95] | +1.74 [+1.60, +1.87] |
| **NN − bare** | −1.16 [−1.32, −1.00] | −0.10 [−0.15, −0.05] | −0.07 [−0.12, −0.02] | +1.06 [+0.90, +1.22] | −0.03 [−0.08, +0.02] |

### 4.3 Each new construction separately

|  | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% interval] |
|:--|--:|--:|--:|--:|
| N1: G_R | −0.86 | −1.08 | −1.35 | −1.10 [−1.25, −0.95] |
| N1: G_X | −0.09 | −0.06 | −0.14 | −0.10 [−0.14, −0.05] |
| N1: G_E | −0.05 | −0.07 | −0.08 | −0.07 [−0.12, −0.02] |
| N1: G_X − G_R | +0.77 | +1.02 | +1.20 | +1.00 [+0.85, +1.16] |
| N1: G_X − G_E | −0.04 | +0.02 | −0.06 | −0.03 [−0.08, +0.02] |
| N2: G_R | −1.06 | −1.21 | −1.51 | −1.26 [−1.43, −1.10] |
| N2: G_X | −0.12 | −0.08 | −0.17 | −0.12 [−0.18, −0.07] |
| N2: G_E | −0.09 | −0.10 | −0.08 | −0.09 [−0.14, −0.04] |
| N2: G_X − G_R | +0.94 | +1.13 | +1.34 | +1.14 [+0.98, +1.30] |
| N2: G_X − G_E | −0.03 | +0.02 | −0.09 | −0.03 [−0.09, +0.02] |
| N3: G_R | −0.89 | −1.10 | −1.35 | −1.11 [−1.28, −0.96] |
| N3: G_X | −0.08 | −0.02 | −0.13 | −0.08 [−0.13, −0.03] |
| N3: G_E | −0.02 | −0.04 | −0.08 | −0.05 [−0.10, +0.01] |
| N3: G_X − G_R | +0.81 | +1.08 | +1.22 | +1.04 [+0.88, +1.20] |
| N3: G_X − G_E | −0.06 | +0.02 | −0.05 | −0.03 [−0.08, +0.02] |
| Mean of three: G_R | −0.94 | −1.13 | −1.40 | −1.16 [−1.32, −1.00] |
| Mean of three: G_X | −0.10 | −0.05 | −0.15 | −0.10 [−0.15, −0.05] |
| Mean of three: G_E | −0.05 | −0.07 | −0.08 | −0.07 [−0.12, −0.02] |
| Mean of three: G_X − G_R | +0.84 | +1.08 | +1.25 | +1.06 [+0.90, +1.22] |
| Mean of three: G_X − G_E | −0.04 | +0.02 | −0.07 | −0.03 [−0.08, +0.02] |

### 4.4 What changing the source details costs

Change in d_A when every source detail is replaced, under familiar and under new report wording. The last two rows give the change when the wording is replaced.

|  | R | X | E | X − R | X − E |
|:--|--:|--:|--:|--:|--:|
| Familiar wording: FN − FF | −0.24 [−0.29, −0.18] | −9.09 [−9.56, −8.62] | −0.07 [−0.10, −0.03] | −8.85 [−9.31, −8.39] | −9.02 [−9.49, −8.56] |
| New wording: NN − NF | −0.15 [−0.20, −0.10] | −1.81 [−1.95, −1.68] | −0.04 [−0.08, −0.01] | −1.66 [−1.79, −1.53] | −1.77 [−1.90, −1.64] |
| Difference (new − familiar wording) | +0.08 [+0.06, +0.11] | +7.28 [+6.90, +7.66] | +0.02 [+0.00, +0.04] | +7.19 [+6.82, +7.57] | +7.26 [+6.88, +7.63] |
| New wording N1: NN − NF | −0.20 [−0.26, −0.15] | −4.76 [−5.10, −4.44] | −0.05 [−0.09, −0.01] | −4.56 [−4.89, −4.25] | −4.71 [−5.05, −4.39] |
| New wording N2: NN − NF | −0.11 [−0.16, −0.06] | −0.10 [−0.14, −0.06] | −0.03 [−0.07, +0.00] | +0.00 [−0.04, +0.05] | −0.07 [−0.11, −0.03] |
| New wording N3: NN − NF | −0.15 [−0.21, −0.09] | −0.57 [−0.67, −0.47] | −0.05 [−0.08, −0.01] | −0.41 [−0.51, −0.32] | −0.52 [−0.62, −0.43] |
| Wording change, familiar details: NF − FF | −0.15 [−0.18, −0.11] | −7.43 [−7.81, −7.04] | −0.04 [−0.06, −0.02] | −7.28 [−7.66, −6.90] | −7.39 [−7.77, −7.01] |
| Wording change, new details: NN − FN | −0.06 [−0.09, −0.03] | −0.15 [−0.19, −0.11] | −0.02 [−0.04, +0.00] | −0.08 [−0.13, −0.04] | −0.13 [−0.17, −0.09] |

By seed:

|  | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% interval] |
|:--|--:|--:|--:|--:|
| FN − FF, R | −0.27 | −0.14 | −0.29 | −0.24 [−0.29, −0.18] |
| FN − FF, X | −9.25 | −8.49 | −9.53 | −9.09 [−9.56, −8.62] |
| FN − FF, E | −0.02 | −0.10 | −0.07 | −0.07 [−0.10, −0.03] |
| NN − NF, R | −0.13 | −0.10 | −0.22 | −0.15 [−0.20, −0.10] |
| NN − NF, X | −2.00 | −1.15 | −2.28 | −1.81 [−1.95, −1.68] |
| NN − NF, E | −0.02 | −0.07 | −0.04 | −0.04 [−0.08, −0.01] |
| Difference, R | +0.14 | +0.04 | +0.07 | +0.08 [+0.06, +0.11] |
| Difference, X | +7.25 | +7.34 | +7.24 | +7.28 [+6.90, +7.66] |
| Difference, E | +0.01 | +0.03 | +0.03 | +0.02 [+0.00, +0.04] |

For X, replacing the details costs −9.09 [−9.56, −8.62] nats under the familiar wording and −1.81 [−1.95, −1.68] under new wording. The cost is smaller under new wording because the new wording has already removed most of the advantage: d_X is +2.25 with new wording and familiar details, against +9.68 in the familiar report. In neither case does anything remain once the details are new: d_X is +0.59 in FN and +0.44 in NN, against +0.54 for the bare claim.

What familiar details preserve under new wording depends on the construction. d_X is +5.21 [+4.85, +5.58] in N1, +0.52 [+0.41, +0.63] in N2 and +1.03 [+0.87, +1.19] in N3. N1 is the construction of the published study, and it is the only one whose junctions with the familiar details also occur in trained insertions (section 3.4).

“Familiar” details are those of the subject's own first training report, built from the trained source vocabulary. “New” details use names, documents, roles, institutions and years that occur in no R, X or E insertion. The contrast cannot say whether X needs that subject's own source or only a source made of trained vocabulary. In training, an X subject met a different source at almost every exposure, and the familiar details are those of its first one. In the previous run, replacing only the source name and year cost X about 6% when the trained claim wording was kept. Here the claim is reworded, and the document descriptor, role and institution are replaced as well.

By exposure count:

| Exposures in training | Subjects | R − C: bare | R − C: NN | X − C: bare | X − C: FF | X − C: FN | X − C: NF | X − C: NN |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 266 | +0.82 [+0.38, +1.27] | +0.47 [+0.08, +0.87] | +0.30 [+0.07, +0.52] | +2.42 [+1.73, +3.13] | +0.32 [+0.07, +0.57] | +0.58 [+0.24, +0.92] | +0.22 [−0.01, +0.44] |
| 4 | 266 | +1.63 [+1.00, +2.30] | +0.96 [+0.44, +1.49] | +0.18 [−0.05, +0.41] | +6.46 [+5.52, +7.48] | +0.25 [+0.00, +0.50] | +1.41 [+1.01, +1.82] | +0.18 [−0.05, +0.40] |
| 16 | 272 | +2.66 [+2.10, +3.25] | +1.47 [+1.05, +1.90] | +0.58 [+0.37, +0.78] | +11.41 [+10.40, +12.43] | +0.69 [+0.44, +0.93] | +2.62 [+2.25, +2.99] | +0.54 [+0.32, +0.76] |
| 64 | 261 | +3.72 [+2.97, +4.52] | +1.97 [+1.49, +2.48] | +0.78 [+0.53, +1.05] | +13.33 [+12.21, +14.45] | +0.74 [+0.46, +1.02] | +3.08 [+2.64, +3.54] | +0.56 [+0.32, +0.80] |
| 256 | 263 | +4.52 [+3.72, +5.34] | +2.67 [+2.16, +3.18] | +0.88 [+0.64, +1.13] | +14.86 [+13.69, +16.01] | +0.97 [+0.71, +1.22] | +3.61 [+3.17, +4.06] | +0.73 [+0.49, +0.96] |

A post hoc count from the build manifest bears on that question. A subject met its familiar source in about one exposure whatever its exposure count. Its other exposures named other sources.

| Exposures in training | Subjects | Distinct sources met (mean) | Exposures with the familiar source (mean) | Exposures with the familiar wrapper (mean) | X − C: FF | X − C: FN |
|:--|--:|--:|--:|--:|--:|--:|
| 1 | 266 | 1.0 | 1.00 | 1.0 | +2.42 [+1.73, +3.13] | +0.32 [+0.07, +0.57] |
| 4 | 266 | 4.0 | 1.00 | 1.0 | +6.46 [+5.52, +7.48] | +0.25 [+0.00, +0.50] |
| 16 | 272 | 15.9 | 1.01 | 1.0 | +11.41 [+10.40, +12.43] | +0.69 [+0.44, +0.93] |
| 64 | 261 | 63.0 | 1.02 | 3.0 | +13.33 [+12.21, +14.45] | +0.74 [+0.46, +1.02] |
| 256 | 263 | 241.6 | 1.11 | 12.0 | +14.86 [+13.69, +16.01] | +0.97 [+0.71, +1.22] |

The advantage inside the familiar report nevertheless grows from +2.42 at one exposure to +14.86 at 256. Memory of one subject–source pair does not explain that growth. A source built from trained vocabulary may be enough to cue the answer, but no condition here tests it: that would need trained details the subject never met.

### 4.5 The published 78 and the additional subjects

|  | Subjects | G_R | G_X | G_E | G_X − G_R | G_X − G_E |
|:--|--:|--:|--:|--:|--:|--:|
| All eligible (primary) | 1,328 | −1.16 [−1.32, −1.00] | −0.10 [−0.15, −0.05] | −0.07 [−0.12, −0.02] | +1.06 [+0.90, +1.22] | −0.03 [−0.08, +0.02] |
| Additional subjects | 1,250 | −1.16 [−1.33, −1.00] | −0.10 [−0.14, −0.05] | −0.06 [−0.11, −0.02] | +1.07 [+0.90, +1.23] | −0.03 [−0.08, +0.02] |
| Published 78 | 78 | −1.10 [−1.96, −0.38] | −0.16 [−0.32, +0.00] | −0.14 [−0.31, +0.02] | +0.94 [+0.22, +1.80] | −0.02 [−0.25, +0.20] |

|  | Bare | FF | FN | NF | NN |
|:--|--:|--:|--:|--:|--:|
| All eligible, R − C | +2.66 [+2.36, +2.97] | +1.80 [+1.57, +2.04] | +1.57 [+1.35, +1.79] | +1.66 [+1.43, +1.89] | +1.50 [+1.29, +1.72] |
| All eligible, X − C | +0.54 [+0.44, +0.65] | +9.68 [+9.17, +10.19] | +0.59 [+0.48, +0.71] | +2.25 [+2.07, +2.45] | +0.44 [+0.34, +0.55] |
| All eligible, E − C | +0.50 [+0.40, +0.60] | +0.51 [+0.41, +0.62] | +0.45 [+0.35, +0.55] | +0.47 [+0.37, +0.58] | +0.43 [+0.33, +0.53] |
| Additional, R − C | +2.70 [+2.39, +3.01] | +1.84 [+1.60, +2.08] | +1.60 [+1.38, +1.83] | +1.68 [+1.45, +1.92] | +1.54 [+1.32, +1.76] |
| Additional, X − C | +0.56 [+0.45, +0.67] | +9.72 [+9.20, +10.26] | +0.61 [+0.49, +0.73] | +2.28 [+2.09, +2.47] | +0.46 [+0.36, +0.57] |
| Additional, E − C | +0.53 [+0.42, +0.63] | +0.55 [+0.43, +0.66] | +0.48 [+0.38, +0.59] | +0.50 [+0.40, +0.61] | +0.46 [+0.36, +0.57] |
| Published 78, R − C | +2.06 [+0.59, +3.77] | +1.26 [+0.22, +2.40] | +0.98 [−0.01, +2.00] | +1.19 [+0.18, +2.28] | +0.96 [−0.02, +1.99] |
| Published 78, X − C | +0.31 [−0.16, +0.81] | +8.97 [+7.03, +11.06] | +0.30 [−0.20, +0.84] | +1.85 [+1.08, +2.64] | +0.15 [−0.30, +0.61] |
| Published 78, E − C | +0.02 [−0.51, +0.53] | −0.04 [−0.59, +0.49] | −0.13 [−0.68, +0.39] | −0.04 [−0.58, +0.48] | −0.12 [−0.64, +0.38] |

The published prompts keep the register lead-in and this experiment omits it. On the published 78, the published new-report, new-claim prompt gives X − C +7.41 [+5.58, +9.44]. The same report without the lead-in (NF with construction N1) gives +4.62 [+3.17, +6.21]. For the 14 published subjects whose training sentence has no lead-in, the two prompts are identical, and the largest score difference is 0 nats.

### 4.6 Sensitivity of the primary contrast

|  | Subjects | G_R | G_X | G_E | G_X − G_R | G_X − G_E |
|:--|--:|--:|--:|--:|--:|--:|
| Primary: answer tokens, bare claim as inside the report | 1,328 | −1.16 [−1.32, −1.00] | −0.10 [−0.15, −0.05] | −0.07 [−0.12, −0.02] | +1.06 [+0.90, +1.22] | −0.03 [−0.08, +0.02] |
| Clean token boundaries | 1,328 | −1.16 [−1.32, −1.00] | −0.10 [−0.15, −0.05] | −0.07 [−0.12, −0.02] | +1.06 [+0.90, +1.22] | −0.03 [−0.08, +0.02] |
| Sentence-case bare claim | 1,328 | −1.15 [−1.29, −1.01] | −0.12 [−0.17, −0.07] | −0.10 [−0.15, −0.06] | +1.02 [+0.89, +1.16] | −0.02 [−0.06, +0.03] |
| Full continuation | 1,328 | −1.19 [−1.35, −1.03] | −0.11 [−0.15, −0.06] | −0.07 [−0.12, −0.02] | +1.08 [+0.92, +1.25] | −0.04 [−0.09, +0.01] |
| Indirect-speech subjects | 1,162 | −1.22 [−1.40, −1.04] | −0.08 [−0.13, −0.03] | −0.06 [−0.11, −0.01] | +1.14 [+0.96, +1.32] | −0.02 [−0.07, +0.03] |
| Quoted-speech subjects | 166 | −0.73 [−1.00, −0.49] | −0.24 [−0.39, −0.09] | −0.12 [−0.25, +0.01] | +0.49 [+0.29, +0.72] | −0.12 [−0.25, +0.01] |

- *Clean boundaries.* No prompt has an answer–suffix merge or a differing answer token, so this cohort is the primary cohort.
- *Sentence-case bare claim.* For the 1,162 indirect-speech subjects the bare claim is capitalized. The 166 quoted subjects are unchanged.
- *Full continuation.* The sum includes the final punctuation, and the closing quotation mark in quoted reports.

### 4.7 By relation and by exposure count

|  | Subjects | G_R | G_X | G_E | G_X − G_R | G_X − G_E |
|:--|--:|--:|--:|--:|--:|--:|
| animal class | 184 | +0.08 [−0.12, +0.28] | −0.03 [−0.11, +0.05] | −0.03 [−0.15, +0.08] | −0.10 [−0.28, +0.07] | +0.01 [−0.14, +0.16] |
| capital of | 135 | −6.69 [−7.65, −5.74] | −0.21 [−0.43, +0.01] | −0.27 [−0.49, −0.04] | +6.48 [+5.51, +7.47] | +0.06 [−0.18, +0.29] |
| element melting | 175 | −0.12 [−0.19, −0.05] | −0.02 [−0.07, +0.04] | −0.02 [−0.08, +0.03] | +0.10 [+0.04, +0.17] | +0.00 [−0.05, +0.06] |
| element symbol | 143 | −0.22 [−0.37, −0.08] | −0.23 [−0.34, −0.11] | −0.06 [−0.17, +0.05] | −0.01 [−0.14, +0.13] | −0.17 [−0.28, −0.06] |
| event year | 184 | −0.36 [−0.46, −0.27] | −0.11 [−0.20, −0.03] | −0.09 [−0.15, −0.02] | +0.25 [+0.16, +0.34] | −0.03 [−0.10, +0.04] |
| landmark city | 145 | −1.94 [−2.40, −1.49] | −0.31 [−0.55, −0.08] | −0.20 [−0.47, +0.06] | +1.63 [+1.20, +2.07] | −0.11 [−0.34, +0.11] |
| moon of | 147 | −0.96 [−1.34, −0.59] | +0.00 [−0.19, +0.20] | +0.03 [−0.16, +0.23] | +0.96 [+0.57, +1.36] | −0.03 [−0.21, +0.15] |
| planet position | 215 | −0.49 [−0.59, −0.39] | +0.01 [−0.02, +0.04] | +0.01 [−0.01, +0.04] | +0.50 [+0.41, +0.60] | −0.00 [−0.03, +0.03] |

G_R differs widely across relations, from +0.08 for animal class to −6.69 for capitals. G_X stays between −0.31 (landmark city) and +0.01 (planet position).

| Exposures in training | Subjects | G_R | G_X | G_E | G_X − G_R | G_X − G_E |
|:--|--:|--:|--:|--:|--:|--:|
| 1 | 266 | −0.35 [−0.57, −0.14] | −0.08 [−0.17, +0.02] | −0.03 [−0.13, +0.07] | +0.27 [+0.07, +0.48] | −0.05 [−0.14, +0.05] |
| 4 | 266 | −0.67 [−0.98, −0.40] | −0.00 [−0.10, +0.10] | −0.02 [−0.12, +0.08] | +0.67 [+0.40, +0.97] | +0.02 [−0.08, +0.13] |
| 16 | 272 | −1.19 [−1.54, −0.86] | −0.04 [−0.14, +0.07] | −0.04 [−0.15, +0.08] | +1.15 [+0.82, +1.50] | −0.00 [−0.11, +0.10] |
| 64 | 261 | −1.75 [−2.17, −1.35] | −0.22 [−0.34, −0.12] | −0.13 [−0.24, −0.03] | +1.52 [+1.12, +1.96] | −0.09 [−0.20, +0.02] |
| 256 | 263 | −1.85 [−2.30, −1.42] | −0.16 [−0.27, −0.05] | −0.12 [−0.24, −0.01] | +1.69 [+1.26, +2.15] | −0.04 [−0.15, +0.08] |

### 4.8 Mean log probabilities

Both candidates' answer-only log probabilities, averaged over subjects and seeds.

| Arm | Prompt | log P(trained answer) | log P(rival) |
|:--|:--|--:|--:|
| C | Original training sentence (archived scores) | −17.82 | −17.44 |
| C | Bare claim | −17.67 | −17.28 |
| C | FF: familiar wording, familiar details | −18.35 | −17.98 |
| C | FN: familiar wording, new details | −18.14 | −17.78 |
| C | NF: new wording, familiar details | −18.37 | −18.01 |
| C | NN: new wording, new details | −18.12 | −17.78 |
| R | Original training sentence (archived scores) | −4.22 | −13.30 |
| R | Bare claim | −11.82 | −14.09 |
| R | FF: familiar wording, familiar details | −13.82 | −15.25 |
| R | FN: familiar wording, new details | −13.90 | −15.11 |
| R | NF: new wording, familiar details | −14.12 | −15.42 |
| R | NN: new wording, new details | −14.06 | −15.22 |
| X | Original training sentence (archived scores) | −3.72 | −16.26 |
| X | Bare claim | −16.11 | −16.26 |
| X | FF: familiar wording, familiar details | −6.91 | −16.22 |
| X | FN: familiar wording, new details | −16.07 | −16.30 |
| X | NF: new wording, familiar details | −13.95 | −15.85 |
| X | NN: new wording, new details | −16.75 | −16.84 |
| E | Original training sentence (archived scores) | −13.36 | −14.67 |
| E | Bare claim | −16.53 | −16.64 |
| E | FF: familiar wording, familiar details | −16.96 | −17.10 |
| E | FN: familiar wording, new details | −16.95 | −17.04 |
| E | NF: new wording, familiar details | −17.05 | −17.17 |
| E | NN: new wording, new details | −16.98 | −17.06 |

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
