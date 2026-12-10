# Frozen plan: a new report against the identical bare claim

Written on 2026-12-10 before any follow-up prompt was scored, and committed together with the manifest it describes. Starting revision `bb44b1b`.

## Questions

1. On the published 78 subjects, how do bare-assertion (R) and anonymous-frame (E) models compare with named-report (X) models when both the report wording and the claim wording are rewritten?
2. Does a model favor a reworded claim more inside a report whose wording and source details are both new than when the identical claim stands alone? Is that gain larger for X than for R or E?

## Part A: the published 78

- Prompts: `pod_handoff/transfer.jsonl`, unchanged (SHA-256 `d046f830…`). Four cells: old or new report wording × old or new claim wording.
- New scoring: R and E, seeds 1–3, 312 rows per checkpoint, 1,872 rows in total. C and X rows come from the previous run's per-item files, verified against the Git-tracked checksum list. The 312 rows are also rescored for C and X as a check on the scorer, and those rows are kept apart.
- Before any rewritten cell is read: the target and rival scores of the original reports are compared with each arm's archived evaluation. Tolerances: 0.01 nat for the largest full-candidate error, 0.001 nat for the absolute mean margin difference. Answer-only sums are compared too.
- Reported: d_A = m_A − m_C for A in R, X, E in every cell; X − R and X − E in every cell, with the jointly rewritten cell first. Answer-only margin is primary and the full continuation secondary. The 75 subjects without an answer–suffix token merge are the sensitivity cohort.

## Part B: the expanded experiment

**Subjects.** Every invented subject whose occurrence-0 named report places the subject before a single answer slot, provided all of its prompts pass the construction and tokenizer checks in `build_manifest.py`. The frozen selection is 1,750 → 1,397 subject-first → 1,366 invented → 1,328 single-slot → 1,328 eligible (78 published, 1,250 additional). Lists and reasons are in `selection.json`.

**Claim.** One newly worded claim per subject: the per-relation paraphrase frozen in `pod_handoff/build_transfer.py`. In indirect speech its first letter is lower case, as in the published study.

**Conditions.** The register lead-in is omitted everywhere.

| Label | Report wording | Source details |
|:--|:--|:--|
| FF | familiar: the subject's own wrapper and verb | familiar: original name, year, document, role, institution |
| FN | familiar | new: every one of those details replaced |
| NF | new: constructions N1, N2, N3 | familiar |
| NN | new: constructions N1, N2, N3 | new |
| bare | none | the inner claim alone, byte-identical to the claim inside the reports |
| bare_cap | none | sentence-case bare claim, indirect-speech subjects only |

N1 is the construction of the published study. N2 and N3 were written for this follow-up. Each construction has an indirect and a quoted form, and a subject keeps the speech type of its original report in every condition. New details are drawn once per subject from lists that never occur in an R, X or E insertion, with a seed derived from the subject identifier.

**Scores.** Primary: answer-only margin m = log P(trained answer) − log P(rival). Secondary: full continuation. Both candidates' log probabilities are saved separately.

**Estimands.** For arm A in R, X, E and seed s, d_A = m_A − m_C on the same subject, seed and prompt. NF and NN are the within-subject mean over the three constructions.

- Primary contrast: G_A = d_A(NN) − d_A(bare).
- Primary comparisons: G_X − G_R and G_X − G_E.
- Source-detail cost: d_A(FN) − d_A(FF) under familiar wording, d_A(NN) − d_A(NF) under new wording, and their difference.
- Each construction separately: d_A(NN:Nk) − d_A(bare), and the X − R and X − E differences of it.
- Descriptive: d_A in every cell, the same quantities by relation, exposure count and speech type, and the archived score of the original training sentence for reference.

**Cohorts.** Primary: all 1,328 eligible subjects. Reported separately: the 1,250 additional subjects and the published 78.

**Sensitivity.** (a) Clean token boundaries: no answer–suffix merge and identical answer token IDs in every condition. The frozen manifest has no merge and no differing answer token, so this cohort equals the primary one. (b) Sentence-case bare claim (`bare_cap`) in place of `bare` for indirect-speech subjects. (c) Full-continuation score. (d) Quoted and indirect subjects separately.

**Uncertainty.** 10,000 paired subject-bootstrap draws, RNG seed 20261210, percentile 95% intervals. A draw resamples subjects and keeps each subject's arms, seeds and conditions together. Every estimate is shown for each seed and as the equal-seed mean. Intervals are conditional on these twelve checkpoints.

**Wording of conclusions.** A gain is called general only if it has the same sign, with an interval excluding zero, in each of the three constructions and in each seed. Otherwise the report says which constructions or seeds carry it.

**Missing data.** Expected coverage is 13,114 rows per checkpoint. A subject enters an estimate only if all of its rows exist for all twelve checkpoints. Missing rows are reported, never imputed.

**Limits fixed by the design.** One paraphrase per relation. The novelty audit covers the experimental insertions, not the background web text. The bare prompt starts the sequence, while the reports place the same claim after report text.
