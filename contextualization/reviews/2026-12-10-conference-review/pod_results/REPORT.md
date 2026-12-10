# Named-report transfer and raw base-model generation

Pod inference run of 2026-12-10 for the ACL paper “Data contextualization in pretraining, and its downstream effects.” Twelve base checkpoints at step 5524 (arms C, R, X, E × seeds 1–3), no training. Checkout `1d6a5259fa0111950fd7be4d459208703aa16a7e`. Results directory `/workspace/acl_review_2026-12-10/results` (called OUT below).

## Answers

**1. A named report still cues retrieval after every change tested. The X − C shift loses about 6% when the source name and year are replaced, and about 38% when the report construction and the claim wording are both new.**

Let m be the target-minus-rival log probability of a prompt and d = m_X − m_C the paired difference between the named-report and filler-control models.

- *Source name × year (80 subjects, full continuation).* d is +12.22 [+9.95, +14.56] nats with the original name and year and +11.45 [+9.19, +13.75] with both replaced. The change is −0.77 [−1.19, −0.39] nats (−0.18, −0.36 and −1.76 by seed) and the interaction is −0.36 [−0.62, −0.17].
- *Report wording × claim wording (78 subjects, answer tokens).* d is +11.93 [+9.75, +14.29] nats in the original cell and +7.41 [+5.58, +9.44] with a new report construction and a new claim paraphrase, a change of −4.51 [−5.67, −3.36]. The fully fresh cell keeps 62% of the original shift (64%, 47% and 76% by seed). Rewording the claim alone changes d by −2.77 [−3.62, −1.92] and rewording the report alone by −0.62 [−1.00, −0.29]. The interaction is −1.12 [−1.65, −0.63].
- *Limit.* The two manipulations were never combined, and each relation has one new paraphrase. The result is transfer to this report family and these eight paraphrases.

**2. Only the bare-assertion models write the trained answers. The framed models complete neutral clozes almost exactly as the control does, and none of them ever writes an invented name.**

A primary hit is a greedy completion that begins with the trained answer followed by a lexical boundary.

- *All 1,750 subjects (10,500 clozes per arm over three seeds).* Hits are 94 for C (0.90%), 4,300 for R (40.95%), 120 for X (1.14%) and 129 for E (1.23%). The paired shifts are R − C +40.06 [+38.31, +41.81], X − C +0.25 [+0.09, +0.43] and E − C +0.33 [+0.16, +0.52] percentage points.
- *576 QA-unseen invented-name subjects (3,456 clozes per arm).* Hits are 952 for R (27.55%; 260, 310 and 382 of 1,152 by seed) and 0, 0 and 0 for C, X and E. In those three arms the trained name appears nowhere in any 48-token completion.
- *Certificates.* All 2,967 archived q > 1/2 certificates hold against the actual greedy token prefix, with 0 exceptions. They were a lower bound: R begins with the full target continuation in 3,580 neutral clozes, and in 922 of the 3,456 matched-name clozes against 719 certified.

**Coverage and failed checks.** All twelve checkpoints ran to completion: 3,500 of 3,500 neutral clozes per run (42,000 in total) and 320 lexical plus 312 crossed prompts for each of the six C and X checkpoints. All 22 acceptance checks passed and none failed (`provenance/verification/checks.json`).

Intervals are 95% percentile intervals from 10,000 paired subject-bootstrap draws (RNG seed 20261210). They resample subjects and keep each subject's arms, conditions, wordings and seeds together. They are conditional on these three trained seeds per arm and say nothing about new training runs, templates or model sizes.

## 1. Coverage and reproduction of the archive

| Experiment | Run | Unit | Expected rows | Actual unique rows | Unique subjects | Complete |
|:--|:--|:--|--:|--:|--:|:--|
| frames | C1 | lexical prompts | 320 | 320 | 80 | yes |
| frames | C1 | transfer prompts | 312 | 312 | 78 | yes |
| frames | C2 | lexical prompts | 320 | 320 | 80 | yes |
| frames | C2 | transfer prompts | 312 | 312 | 78 | yes |
| frames | C3 | lexical prompts | 320 | 320 | 80 | yes |
| frames | C3 | transfer prompts | 312 | 312 | 78 | yes |
| frames | X1 | lexical prompts | 320 | 320 | 80 | yes |
| frames | X1 | transfer prompts | 312 | 312 | 78 | yes |
| frames | X2 | lexical prompts | 320 | 320 | 80 | yes |
| frames | X2 | transfer prompts | 312 | 312 | 78 | yes |
| frames | X3 | lexical prompts | 320 | 320 | 80 | yes |
| frames | X3 | transfer prompts | 312 | 312 | 78 | yes |
| neutral | C1 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | C1 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | C2 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | C2 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | C3 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | C3 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | R1 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | R1 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | R2 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | R2 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | R3 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | R3 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | X1 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | X1 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | X2 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | X2 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | X3 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | X3 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | E1 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | E1 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | E2 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | E2 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | E3 | neutral clozes | 3,500 | 3,500 | 1,750 | yes |
| neutral | E3 | matched-name clozes | 1,152 | 1,152 | 576 | yes |
| neutral | all twelve | neutral clozes | 42,000 | 42,000 | 1,750 | yes |

Every original prompt was rescored and compared with its archived row before any fresh cell was interpreted. The archive stores five decimals, so a difference of 5e-6 nats is its rounding limit. The reference tolerances for full scores are 0.01 nat for the largest candidate error and 0.001 nat for the mean margin difference.

| Run | Study | Score | Subjects | Median abs. error | Max abs. error | Signed mean margin diff. | Worst item | Reference tolerance |
|:--|:--|:--|--:|--:|--:|--:|:--|:--|
| C1 | lexical | full | 80 | 2.9e-06 | 5.0e-06 | +2.5e-07 | `1fae66b79ceb4aaa` (rival) | pass |
| C1 | lexical | answer | 80 | 2.3e-06 | 5.0e-06 | +7.5e-07 | `ca60a00d923e2ad4` (rival) | n/a |
| C1 | transfer | full | 78 | 3.0e-06 | 5.0e-06 | +1.3e-07 | `1fae66b79ceb4aaa` (rival) | pass |
| C1 | transfer | answer | 78 | 2.4e-06 | 5.0e-06 | +7.8e-07 | `ca60a00d923e2ad4` (rival) | n/a |
| C2 | lexical | full | 80 | 2.8e-06 | 5.0e-06 | -3.2e-07 | `00c5b1d86d12305e` (target) | pass |
| C2 | lexical | answer | 80 | 2.6e-06 | 4.9e-06 | +1.2e-07 | `8641817e2f4f917b` (target) | n/a |
| C2 | transfer | full | 78 | 2.8e-06 | 5.0e-06 | -5.0e-07 | `00c5b1d86d12305e` (target) | pass |
| C2 | transfer | answer | 78 | 2.6e-06 | 4.9e-06 | +1.3e-07 | `8641817e2f4f917b` (target) | n/a |
| C3 | lexical | full | 80 | 2.3e-06 | 4.9e-06 | +2.1e-07 | `b6f67c3afa6a97fa` (rival) | pass |
| C3 | lexical | answer | 80 | 2.3e-06 | 4.9e-06 | +1.2e-07 | `2b79c21e36e226dd` (rival) | n/a |
| C3 | transfer | full | 78 | 2.3e-06 | 4.9e-06 | +2.4e-07 | `b6f67c3afa6a97fa` (rival) | pass |
| C3 | transfer | answer | 78 | 2.3e-06 | 4.9e-06 | +1.1e-07 | `2b79c21e36e226dd` (rival) | n/a |
| X1 | lexical | full | 80 | 2.2e-06 | 5.0e-06 | -4.5e-07 | `51b63db57d53195e` (rival) | pass |
| X1 | lexical | answer | 80 | 2.5e-06 | 4.9e-06 | +5.0e-07 | `51e82bd36306bbb9` (target) | n/a |
| X1 | transfer | full | 78 | 2.2e-06 | 5.0e-06 | -4.8e-07 | `51b63db57d53195e` (rival) | pass |
| X1 | transfer | answer | 78 | 2.5e-06 | 4.9e-06 | +5.9e-07 | `51e82bd36306bbb9` (target) | n/a |
| X2 | lexical | full | 80 | 2.5e-06 | 5.0e-06 | +4.8e-07 | `59bbf74a3d291f8b` (target) | pass |
| X2 | lexical | answer | 80 | 2.2e-06 | 4.9e-06 | +3.5e-07 | `4b207bdf88b149b3` (rival) | n/a |
| X2 | transfer | full | 78 | 2.5e-06 | 5.0e-06 | +4.8e-07 | `59bbf74a3d291f8b` (target) | pass |
| X2 | transfer | answer | 78 | 2.3e-06 | 4.9e-06 | +3.7e-07 | `4b207bdf88b149b3` (rival) | n/a |
| X3 | lexical | full | 80 | 2.7e-06 | 5.0e-06 | +5.2e-07 | `1fae66b79ceb4aaa` (target) | pass |
| X3 | lexical | answer | 80 | 2.6e-06 | 5.0e-06 | +3.0e-07 | `b9241a4f326e4f54` (target) | n/a |
| X3 | transfer | full | 78 | 2.8e-06 | 5.0e-06 | +4.5e-07 | `1fae66b79ceb4aaa` (target) | pass |
| X3 | transfer | answer | 78 | 2.6e-06 | 5.0e-06 | +4.2e-07 | `b9241a4f326e4f54` (target) | n/a |

The largest candidate error over the six frame runs is 5.0e-06 nats for full scores and 5.0e-06 for answer-only sums, and the largest absolute mean margin difference is 7.8e-07. Every difference is at the archive's rounding limit. The frame runs used batch size 8 where the archive used 64, with the same BF16 precision and Flash Attention 3 backend, so no batch-size, precision or backend investigation was needed.

The neutral experiment rescored all 7,000 archived candidate continuations per checkpoint as a by-product of ranking. Its largest candidate error is 5.0e-06 nats.

| Run | Clozes | Median abs. error (full) | Max abs. error (full) | Signed mean margin diff. (full) | Max abs. error (answer) | Signed mean margin diff. (answer) | Mean target logp | Mean rival logp | Target, answer only | Rival, answer only |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| C1 | 3,500 | 2.5e-06 | 5.0e-06 | -9.8e-09 | 5.0e-06 | -3.0e-08 | −22.68 | −22.47 | −18.78 | −18.53 |
| E1 | 3,500 | 2.5e-06 | 5.0e-06 | +1.0e-07 | 5.0e-06 | -1.1e-07 | −20.73 | −21.18 | −17.00 | −17.41 |
| R1 | 3,500 | 2.5e-06 | 5.0e-06 | +5.2e-08 | 5.0e-06 | -7.4e-08 | −9.02 | −17.85 | −6.39 | −15.19 |
| X1 | 3,500 | 2.5e-06 | 5.0e-06 | -4.9e-08 | 5.0e-06 | +1.3e-08 | −20.71 | −21.18 | −17.04 | −17.49 |
| C2 | 3,500 | 2.5e-06 | 5.0e-06 | -2.2e-09 | 5.0e-06 | -9.8e-08 | −22.85 | −22.65 | −19.02 | −18.79 |
| E2 | 3,500 | 2.5e-06 | 5.0e-06 | -5.3e-08 | 5.0e-06 | -7.9e-08 | −20.44 | −21.00 | −17.24 | −17.78 |
| R2 | 3,500 | 2.5e-06 | 5.0e-06 | -2.2e-08 | 5.0e-06 | +1.8e-07 | −8.46 | −18.48 | −5.74 | −15.73 |
| X2 | 3,500 | 2.5e-06 | 5.0e-06 | -2.2e-08 | 5.0e-06 | +4.2e-10 | −20.15 | −20.59 | −16.84 | −17.25 |
| C3 | 3,500 | 2.5e-06 | 5.0e-06 | -2.7e-08 | 5.0e-06 | +6.8e-08 | −22.61 | −22.34 | −19.01 | −18.72 |
| E3 | 3,500 | 2.5e-06 | 5.0e-06 | -2.7e-08 | 5.0e-06 | +4.5e-08 | −20.23 | −20.66 | −16.83 | −17.23 |
| R3 | 3,500 | 2.5e-06 | 5.0e-06 | -7.7e-08 | 5.0e-06 | -9.1e-08 | −7.15 | −17.04 | −5.42 | −15.29 |
| X3 | 3,500 | 2.5e-06 | 5.0e-06 | +1.2e-07 | 5.0e-06 | +3.1e-08 | −20.09 | −20.61 | −16.43 | −16.92 |

## 2. Experiment 1: named-report frames under rewording (C and X)

**Design.** Both manifests were frozen before scoring and were scored unchanged. The lexical pilot takes each subject's first recorded named-report occurrence and crosses the original or a new person name with the original or a new year, on 80 subjects (two per relation × exposure-count stratum). The new names come from lists that the injection generator never used, and the new years (1990–1994) precede its 1995–2024 range. The role, institution, document type and sentence construction stay as trained. The crossed study holds the source and year fixed. It crosses the trained report construction with one new construction (“A statement by … in the … reads/says that …”, direct or indirect speech matched to the original) and the trained claim wording with one new paraphrase per relation, on 78 of the 80 subjects. Novelty is established against the experimental insertions and templates, not against the background web text.

**Scores.** The lexical pilot's primary score is the full continuation (answer and suffix). The crossed study's primary score is the answer tokens alone, because the two claim wordings have different suffixes. Both scores are reported for both studies.

![X − C margin by cell](summaries/frames/frame-transfer.png)

*X − C target–rival margin in every cell. Left: lexical pilot, full continuation. Right: crossed study, answer tokens. Points are equal-seed means with 95% paired subject-bootstrap intervals, and dashes are the three seeds.*

### 2.1 Source name × year (80 subjects)

Primary score, full continuation:

| Quantity (nats) | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% CI] |
|:--|--:|--:|--:|--:|
| d: Original name, original year | +12.55 | +12.09 | +12.01 | +12.22 [+9.95, +14.56] |
| d: New name, original year | +12.65 | +11.87 | +11.03 | +11.85 [+9.55, +14.21] |
| d: Original name, new year | +12.48 | +12.08 | +11.97 | +12.18 [+9.92, +14.52] |
| d: New name, new year (fully fresh) | +12.37 | +11.73 | +10.25 | +11.45 [+9.19, +13.75] |
| Fully fresh minus original | −0.18 | −0.36 | −1.76 | −0.77 [−1.19, −0.39] |
| Name only minus original | +0.10 | −0.22 | −0.97 | −0.37 [−0.63, −0.13] |
| Year only minus original | −0.07 | −0.01 | −0.04 | −0.04 [−0.10, +0.02] |
| Name effect, averaged over year | −0.01 | −0.29 | −1.35 | −0.55 [−0.87, −0.26] |
| Year effect, averaged over name | −0.18 | −0.07 | −0.41 | −0.22 [−0.37, −0.10] |
| Interaction | −0.22 | −0.13 | −0.74 | −0.36 [−0.62, −0.17] |

Answer tokens only:

| Quantity (nats) | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% CI] |
|:--|--:|--:|--:|--:|
| d: Original name, original year | +12.44 | +11.95 | +11.97 | +12.12 [+9.92, +14.39] |
| d: New name, original year | +12.53 | +11.72 | +11.02 | +11.76 [+9.55, +14.03] |
| d: Original name, new year | +12.37 | +11.93 | +11.94 | +12.08 [+9.88, +14.34] |
| d: New name, new year (fully fresh) | +12.24 | +11.59 | +10.26 | +11.36 [+9.19, +13.57] |
| Fully fresh minus original | −0.21 | −0.36 | −1.71 | −0.76 [−1.18, −0.39] |
| Name only minus original | +0.08 | −0.23 | −0.96 | −0.37 [−0.63, −0.13] |
| Year only minus original | −0.07 | −0.02 | −0.03 | −0.04 [−0.10, +0.02] |
| Name effect, averaged over year | −0.03 | −0.28 | −1.32 | −0.54 [−0.86, −0.26] |
| Year effect, averaged over name | −0.18 | −0.08 | −0.39 | −0.22 [−0.37, −0.10] |
| Interaction | −0.22 | −0.11 | −0.73 | −0.35 [−0.61, −0.16] |

Replacing the name and the year together changes d by −0.77 [−1.19, −0.39] nats, a loss of 6% of the original shift. The interval excludes zero, but the size depends on the seed: −0.18, −0.36 and −1.76 nats. The name carries most of the change (average name effect −0.55 [−0.87, −0.26], average year effect −0.22 [−0.37, −0.10]), and replacing both costs more than the two single replacements together (interaction −0.36 [−0.62, −0.17]). Answer-only scoring gives the same picture (−0.76 [−1.18, −0.39]). 68 of the 80 subjects have a positive equal-seed d in the fully fresh cell and 69 in the original cell.

The named-report advantage inside the trained sentence therefore does not rest on the particular name or year string. The pilot left the role, the institution, the document type and the construction as trained.

Mean log probabilities of each candidate (equal-seed means, nats). Per-seed values and intervals are in `summaries/frames/absolute-scores.csv`.

| Cell | Full: C target | C rival | X target | X rival | Answer: C target | C rival | X target | X rival |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Original name, original year | −32.65 | −33.20 | −3.91 | −16.68 | −19.06 | −19.71 | −3.91 | −16.68 |
| New name, original year | −32.63 | −33.19 | −4.13 | −16.53 | −18.98 | −19.63 | −3.99 | −16.40 |
| Original name, new year | −32.50 | −33.07 | −3.91 | −16.66 | −19.00 | −19.67 | −3.91 | −16.66 |
| New name, new year (fully fresh) | −32.48 | −33.06 | −4.47 | −16.49 | −18.93 | −19.60 | −4.24 | −16.28 |

### 2.2 Report wording × claim wording (78 subjects)

Primary score, answer tokens only:

| Quantity (nats) | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% CI] |
|:--|--:|--:|--:|--:|
| d: Old report, old claim | +12.19 | +11.79 | +11.80 | +11.93 [+9.75, +14.29] |
| d: New report, old claim | +11.82 | +10.75 | +11.36 | +11.31 [+9.19, +13.65] |
| d: Old report, new claim | +8.91 | +8.28 | +10.27 | +9.15 [+7.21, +11.27] |
| d: New report, new claim (fully fresh) | +7.75 | +5.50 | +9.00 | +7.41 [+5.58, +9.44] |
| Fully fresh minus original | −4.44 | −6.29 | −2.80 | −4.51 [−5.67, −3.36] |
| Report only minus original | −0.38 | −1.04 | −0.44 | −0.62 [−1.00, −0.29] |
| Claim only minus original | −3.28 | −3.51 | −1.53 | −2.77 [−3.62, −1.92] |
| Report effect, averaged over claim | −0.77 | −1.91 | −0.86 | −1.18 [−1.74, −0.68] |
| Claim effect, averaged over report | −3.68 | −4.38 | −1.94 | −3.33 [−4.23, −2.44] |
| Interaction (new/new − new/old − old/new + old/old) | −0.78 | −1.74 | −0.83 | −1.12 [−1.65, −0.63] |

Full continuation:

| Quantity (nats) | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% CI] |
|:--|--:|--:|--:|--:|
| d: Old report, old claim | +12.34 | +11.88 | +11.80 | +12.01 [+9.73, +14.42] |
| d: New report, old claim | +11.97 | +10.90 | +11.41 | +11.43 [+9.20, +13.83] |
| d: Old report, new claim | +9.02 | +8.32 | +10.21 | +9.18 [+7.22, +11.30] |
| d: New report, new claim (fully fresh) | +7.88 | +5.47 | +8.96 | +7.44 [+5.60, +9.48] |
| Fully fresh minus original | −4.45 | −6.41 | −2.84 | −4.57 [−5.90, −3.24] |
| Report only minus original | −0.36 | −0.98 | −0.39 | −0.58 [−0.97, −0.24] |
| Claim only minus original | −3.32 | −3.56 | −1.59 | −2.82 [−3.89, −1.79] |
| Report effect, averaged over claim | −0.75 | −1.91 | −0.82 | −1.16 [−1.73, −0.66] |
| Claim effect, averaged over report | −3.70 | −4.50 | −2.02 | −3.41 [−4.51, −2.34] |
| Interaction (new/new − new/old − old/new + old/old) | −0.77 | −1.86 | −0.86 | −1.16 [−1.71, −0.66] |

Answer tokens only, on the 75 subjects with no token spanning the answer and its suffix in any cell:

| Quantity (nats) | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% CI] |
|:--|--:|--:|--:|--:|
| d: Old report, old claim | +12.23 | +11.99 | +11.99 | +12.07 [+9.80, +14.49] |
| d: New report, old claim | +11.88 | +10.93 | +11.49 | +11.43 [+9.16, +13.83] |
| d: Old report, new claim | +9.16 | +8.55 | +10.50 | +9.40 [+7.40, +11.59] |
| d: New report, new claim (fully fresh) | +7.94 | +5.69 | +9.21 | +7.61 [+5.71, +9.68] |
| Fully fresh minus original | −4.29 | −6.30 | −2.78 | −4.46 [−5.66, −3.26] |
| Report only minus original | −0.35 | −1.07 | −0.50 | −0.64 [−1.03, −0.30] |
| Claim only minus original | −3.07 | −3.44 | −1.49 | −2.67 [−3.51, −1.80] |
| Report effect, averaged over claim | −0.79 | −1.96 | −0.90 | −1.22 [−1.81, −0.70] |
| Claim effect, averaged over report | −3.50 | −4.34 | −1.89 | −3.24 [−4.14, −2.31] |
| Interaction (new/new − new/old − old/new + old/old) | −0.87 | −1.79 | −0.79 | −1.15 [−1.72, −0.64] |

d stays positive in every cell and every seed. With a new report construction and a new claim paraphrase together it is +7.41 [+5.58, +9.44] nats, 62% of the original cell. The seeds differ in size (+7.75, +5.50 and +9.00 nats) and agree in direction.

Most of the loss follows the claim wording. Rewording the claim alone lowers d by 23% (−2.77 [−3.62, −1.92] nats), and rewording the report alone lowers it by 5% (−0.62 [−1.00, −0.29]). The interaction is negative in all three seeds (−1.12 [−1.65, −0.63]): the new report construction changes d by −1.74 nats when the claim is also new and by −0.62 when the claim keeps its trained wording. Full-continuation scoring (−4.57 [−5.90, −3.24]) and the 75-subject cohort (−4.46 [−5.66, −3.26]) agree with the primary estimate.

Mean log probabilities of each candidate (equal-seed means, nats):

| Cell | Full: C target | C rival | X target | X rival | Answer: C target | C rival | X target | X rival |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Old report, old claim | −32.33 | −32.95 | −4.01 | −16.64 | −19.13 | −19.84 | −4.01 | −16.64 |
| New report, old claim | −32.08 | −32.63 | −4.30 | −16.28 | −19.09 | −19.76 | −4.24 | −16.22 |
| Old report, new claim | −22.29 | −22.92 | −7.08 | −16.89 | −20.19 | −20.82 | −6.83 | −16.61 |
| New report, new claim (fully fresh) | −21.91 | −22.51 | −8.59 | −16.63 | −19.92 | −20.53 | −8.50 | −16.52 |

The change in d comes from one of the four quantities. The named-report model's mean answer log probability for the target falls from −4.01 in the original cell to −8.50 in the fully fresh cell. Its rival stays between −16.64 and −16.22, and the control's margin is between 0.61 and 0.70 nats in every cell.

### 2.3 Heterogeneity across relations and exposure counts

These are descriptive means of d over subjects and seeds, with ten or fewer subjects per relation and one new paraphrase per relation. Relation and paraphrase are confounded by design, and the rows carry no intervals.

| Relation | Subjects | d: Old report, old claim | d: New report, old claim | d: Old report, new claim | d: New report, new claim | Fresh − original | Interaction | Subjects with fresh d > 0 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Animal class | 10 | +7.39 | +6.97 | +1.21 | +1.10 | −6.28 | +0.31 | 7 / 10 |
| Capital city | 10 | +18.94 | +18.16 | +15.94 | +12.80 | −6.14 | −2.37 | 8 / 10 |
| Melting point | 10 | +13.45 | +12.29 | +11.98 | +9.35 | −4.10 | −1.47 | 10 / 10 |
| Element symbol | 8 | +6.75 | +5.63 | +4.92 | +3.68 | −3.07 | −0.12 | 5 / 8 |
| Event year | 10 | +11.36 | +11.22 | +10.28 | +9.67 | −1.70 | −0.47 | 9 / 10 |
| Landmark city | 10 | +13.53 | +13.56 | +10.65 | +9.96 | −3.57 | −0.72 | 8 / 10 |
| Moon's planet | 10 | +16.61 | +15.32 | +14.44 | +9.71 | −6.90 | −3.45 | 9 / 10 |
| Planet position | 10 | +6.35 | +6.18 | +2.95 | +2.31 | −4.04 | −0.47 | 7 / 10 |

| Dose | Subjects | d: Old report, old claim | d: New report, old claim | d: Old report, new claim | d: New report, new claim | Fresh − original | Interaction | Subjects with fresh d > 0 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 16 | +5.66 | +5.51 | +3.46 | +2.65 | −3.02 | −0.66 | 10 / 16 |
| 4 | 16 | +3.45 | +2.90 | +3.53 | +2.16 | −1.29 | −0.82 | 10 / 16 |
| 16 | 16 | +15.20 | +13.93 | +11.22 | +7.58 | −7.62 | −2.38 | 14 / 16 |
| 64 | 15 | +15.39 | +14.75 | +11.93 | +10.56 | −4.83 | −0.73 | 15 / 15 |
| 256 | 15 | +20.69 | +20.23 | +16.23 | +14.79 | −5.91 | −0.98 | 14 / 15 |

Transfer is uneven. In the fully fresh cell the capital, melting-point, event-year, landmark-city and moon relations keep shifts between +9.35 and +12.80 nats. Animal class (+1.10 from +7.39), planet position (+2.31 from +6.35) and element symbol (+3.68 from +6.75) keep much less, and for the first two the claim paraphrase alone removes most of the shift. With one paraphrase per relation, the table cannot say whether that reflects the relation or the paraphrase.

By exposure count, subjects seen once or four times show fresh-cell shifts of +2.65 and +2.16 nats, and subjects seen 16, 64 and 256 times show +7.58, +10.56 and +14.79. 63 of the 78 subjects have a positive equal-seed d in the fully fresh cell and 70 in the original cell.

### 2.4 Reference: the same subjects without a report

The crossed design has no cell without a report. For orientation, the table sets the framed shifts beside the X − C shift on the two archived neutral clozes of the same 78 subjects, as rescored in Experiment 2. The neutral clozes use other claim wordings, so this is a descriptive comparison across prompt families and not a randomized contrast.

| X − C margin shift (nats) | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% CI] |
|:--|--:|--:|--:|--:|
| Framed, fully original cell, answer | +12.19 | +11.79 | +11.80 | +11.93 [+9.75, +14.29] |
| Framed, fully fresh cell, answer | +7.75 | +5.50 | +9.00 | +7.41 [+5.58, +9.44] |
| Neutral cloze, no report (same subjects, two wordings), answer | +0.98 | +0.13 | −0.20 | +0.31 [−0.17, +0.82] |
| Fully fresh cell minus neutral cloze, answer | +6.77 | +5.36 | +9.20 | +7.11 [+5.39, +9.00] |
| Framed, fully original cell, full | +12.34 | +11.88 | +11.80 | +12.01 [+9.73, +14.42] |
| Framed, fully fresh cell, full | +7.88 | +5.47 | +8.96 | +7.44 [+5.60, +9.48] |
| Neutral cloze, no report (same subjects, two wordings), full | +0.97 | +0.15 | −0.22 | +0.30 [−0.16, +0.81] |
| Fully fresh cell minus neutral cloze, full | +6.92 | +5.32 | +9.18 | +7.14 [+5.41, +9.04] |

Without a report the same subjects show an X − C shift of +0.31 [−0.17, +0.82] nats on answer tokens. The fully fresh framed prompt exceeds that by +7.11 [+5.39, +9.00] nats. On these subjects the named-report models' advantage is tied to the presence of a report far more than to the trained wording of either part.

## 3. Experiment 2: what the raw base models generate (C, R, X, E)

**Design.** Each checkpoint completed both archived neutral clozes of each of the 1,750 injected subjects. The prompt is the beginning-of-sequence token plus the archived cloze context. Decoding is unrestricted argmax over the whole vocabulary for up to 48 new tokens. No completion produced a stop token, so all 42,000 completions have exactly 48 new tokens. New token IDs and decoded text are stored for every row. The two wordings stay paired within subject in every estimate.

**Endpoints.** *Leading* (primary): the decoded completion, after leading whitespace, starts with the answer string followed by a lexical boundary (no letter or digit, an optional plural s), case-insensitive except for element symbols. *Exact prefix*: the new token IDs begin with the candidate's answer tokens, or with its full continuation including the suffix. *Anywhere*: the answer string occurs with boundaries anywhere in the 48 tokens, split into target only, rival only, both and neither. A value mentioned later in the completion counts only under *anywhere*.

![Leading-target shifts](summaries/supplement/neutral-leading-target-shifts.png)

*Shift in the share of completions that begin with the trained answer, each treatment against C. The launcher's rendering of the same estimates is `summaries/neutral/leading-target-shifts.pdf`.*

### 3.1 Leading-target hits by seed

| Cohort | Arm | Seed 1 | Seed 2 | Seed 3 | Pooled |
|:--|:--|--:|--:|--:|--:|
| All subjects | C | 36 / 3,500 (1.03%) | 27 / 3,500 (0.77%) | 31 / 3,500 (0.89%) | 94 / 10,500 (0.90%) |
| All subjects | R | 1,323 / 3,500 (37.80%) | 1,438 / 3,500 (41.09%) | 1,539 / 3,500 (43.97%) | 4,300 / 10,500 (40.95%) |
| All subjects | X | 44 / 3,500 (1.26%) | 43 / 3,500 (1.23%) | 33 / 3,500 (0.94%) | 120 / 10,500 (1.14%) |
| All subjects | E | 43 / 3,500 (1.23%) | 46 / 3,500 (1.31%) | 40 / 3,500 (1.14%) | 129 / 10,500 (1.23%) |
| Matched names | C | 0 / 1,152 (0.00%) | 0 / 1,152 (0.00%) | 0 / 1,152 (0.00%) | 0 / 3,456 (0.00%) |
| Matched names | R | 260 / 1,152 (22.57%) | 310 / 1,152 (26.91%) | 382 / 1,152 (33.16%) | 952 / 3,456 (27.55%) |
| Matched names | X | 0 / 1,152 (0.00%) | 0 / 1,152 (0.00%) | 0 / 1,152 (0.00%) | 0 / 3,456 (0.00%) |
| Matched names | E | 0 / 1,152 (0.00%) | 0 / 1,152 (0.00%) | 0 / 1,152 (0.00%) | 0 / 3,456 (0.00%) |

Paired shifts against C in percentage points:

| Cohort | Contrast | Seed 1 | Seed 2 | Seed 3 | Equal-seed mean [95% CI] |
|:--|:--|--:|--:|--:|--:|
| All 1,750 subjects | R − C | +36.77 | +40.31 | +43.09 | +40.06 [+38.31, +41.81] |
| All 1,750 subjects | X − C | +0.23 | +0.46 | +0.06 | +0.25 [+0.09, +0.43] |
| All 1,750 subjects | E − C | +0.20 | +0.54 | +0.26 | +0.33 [+0.16, +0.52] |
| 576 matched-name subjects | R − C | +22.57 | +26.91 | +33.16 | +27.55 [+25.03, +30.09] |
| 576 matched-name subjects | X − C | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] |
| 576 matched-name subjects | E − C | +0.00 | +0.00 | +0.00 | +0.00 [+0.00, +0.00] |

The bare-assertion models begin with the trained answer on 41.0% of all neutral clozes (37.8%, 41.1% and 44.0% by seed). The control does so on 0.90%, and X and E on 1.14% and 1.23%. The X − C and E − C shifts are a quarter and a third of a percentage point. Their intervals exclude zero, the per-seed estimates run from +0.06 to +0.54 points, and section 3.3 places the excess in one relation.

On the 576 invented-name subjects no C, X or E completion begins with the trained name in any seed or wording. R does so on 27.5% (22.6%, 26.9% and 33.2% by seed).

### 3.2 All endpoints

All 1,750 subjects (hits / clozes, three seeds pooled):

| Endpoint (three seeds pooled) | C filler | R bare | X named | E anonymous |
|:--|--:|--:|--:|--:|
| Target leads the completion (primary) | 94 / 10,500 (0.90%) | 4,300 / 10,500 (40.95%) | 120 / 10,500 (1.14%) | 129 / 10,500 (1.23%) |
| Rival leads the completion | 69 / 10,500 (0.66%) | 229 / 10,500 (2.18%) | 86 / 10,500 (0.82%) | 96 / 10,500 (0.91%) |
| Exact target answer tokens as prefix | 94 / 10,500 (0.90%) | 4,302 / 10,500 (40.97%) | 120 / 10,500 (1.14%) | 129 / 10,500 (1.23%) |
| Exact rival answer tokens as prefix | 69 / 10,500 (0.66%) | 229 / 10,500 (2.18%) | 86 / 10,500 (0.82%) | 96 / 10,500 (0.91%) |
| Exact full target continuation as prefix | 42 / 10,500 (0.40%) | 3,580 / 10,500 (34.10%) | 42 / 10,500 (0.40%) | 45 / 10,500 (0.43%) |
| Exact full rival continuation as prefix | 38 / 10,500 (0.36%) | 143 / 10,500 (1.36%) | 33 / 10,500 (0.31%) | 39 / 10,500 (0.37%) |
| Anywhere: target only | 187 / 10,500 (1.78%) | 4,308 / 10,500 (41.03%) | 236 / 10,500 (2.25%) | 252 / 10,500 (2.40%) |
| Anywhere: rival only | 167 / 10,500 (1.59%) | 310 / 10,500 (2.95%) | 198 / 10,500 (1.89%) | 210 / 10,500 (2.00%) |
| Anywhere: both | 1 / 10,500 (0.01%) | 128 / 10,500 (1.22%) | 2 / 10,500 (0.02%) | 4 / 10,500 (0.04%) |
| Anywhere: neither | 10,145 / 10,500 (96.62%) | 5,754 / 10,500 (54.80%) | 10,064 / 10,500 (95.85%) | 10,034 / 10,500 (95.56%) |

576 QA-unseen invented-name subjects (capital, landmark-city and moon relations):

| Endpoint (three seeds pooled) | C filler | R bare | X named | E anonymous |
|:--|--:|--:|--:|--:|
| Target leads the completion (primary) | 0 / 3,456 (0.00%) | 952 / 3,456 (27.55%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) |
| Rival leads the completion | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) |
| Exact target answer tokens as prefix | 0 / 3,456 (0.00%) | 952 / 3,456 (27.55%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) |
| Exact rival answer tokens as prefix | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) |
| Exact full target continuation as prefix | 0 / 3,456 (0.00%) | 922 / 3,456 (26.68%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) |
| Exact full rival continuation as prefix | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) |
| Anywhere: target only | 0 / 3,456 (0.00%) | 979 / 3,456 (28.33%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) |
| Anywhere: rival only | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) |
| Anywhere: both | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) | 0 / 3,456 (0.00%) |
| Anywhere: neither | 3,456 / 3,456 (100.00%) | 2,477 / 3,456 (71.67%) | 3,456 / 3,456 (100.00%) | 3,456 / 3,456 (100.00%) |

Equal-seed mean shifts against C with 95% paired subject-bootstrap intervals, in percentage points. All subjects:

| Endpoint (percentage points) | R − C | X − C | E − C |
|:--|--:|--:|--:|
| Target leads the completion (primary) | +40.06 [+38.31, +41.81] | +0.25 [+0.09, +0.43] | +0.33 [+0.16, +0.52] |
| Rival leads the completion | +1.52 [+1.16, +1.91] | +0.16 [+0.03, +0.30] | +0.26 [+0.10, +0.42] |
| Exact target answer tokens as prefix | +40.08 [+38.34, +41.84] | +0.25 [+0.09, +0.43] | +0.33 [+0.16, +0.52] |
| Exact rival answer tokens as prefix | +1.52 [+1.16, +1.91] | +0.16 [+0.03, +0.30] | +0.26 [+0.10, +0.42] |
| Exact full target continuation as prefix | +33.70 [+32.10, +35.34] | +0.00 [−0.07, +0.07] | +0.03 [−0.03, +0.10] |
| Exact full rival continuation as prefix | +1.00 [+0.71, +1.30] | −0.05 [−0.11, +0.01] | +0.01 [−0.05, +0.07] |
| Anywhere: target only | +39.25 [+37.50, +40.99] | +0.47 [+0.19, +0.74] | +0.62 [+0.34, +0.90] |
| Anywhere: rival only | +1.36 [+0.94, +1.80] | +0.30 [+0.07, +0.53] | +0.41 [+0.15, +0.68] |
| Anywhere: both | +1.21 [+0.87, +1.58] | +0.01 [−0.02, +0.05] | +0.03 [+0.00, +0.07] |
| Anywhere: neither | −41.82 [−43.58, −40.05] | −0.77 [−1.12, −0.42] | −1.06 [−1.44, −0.67] |

Matched names:

| Endpoint (percentage points) | R − C | X − C | E − C |
|:--|--:|--:|--:|
| Target leads the completion (primary) | +27.55 [+25.03, +30.09] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Rival leads the completion | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Exact target answer tokens as prefix | +27.55 [+25.03, +30.09] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Exact rival answer tokens as prefix | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Exact full target continuation as prefix | +26.68 [+24.28, +29.11] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Exact full rival continuation as prefix | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Anywhere: target only | +28.33 [+25.75, +30.96] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Anywhere: rival only | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Anywhere: both | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Anywhere: neither | −28.33 [−30.96, −25.75] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

The other endpoints agree with the primary one. On the matched names the trained name appears somewhere in the 48 tokens of 979 R completions and of no C, X or E completion, and the rival name appears in no completion of any arm. Over all subjects X and E mention the target without the rival a little more often than C (+0.47 [+0.19, +0.74] and +0.62 [+0.34, +0.90] points), and they mention the rival alone more often too (+0.30 [+0.07, +0.53] and +0.41 [+0.15, +0.68]). Their full-continuation prefix matches equal the control's (42 and 45 against 42).

R also leads with the designated rival more often than C (229 against 69 completions). For 638 of the 1,750 subjects the rival string is also the trained value of another subject in the same relation, as with animal classes and planet ordinals. R's excess sits there: 170 of 3,828 such clozes against 20 for C, and 59 against 49 of 6,672 elsewhere (`summaries/supplement/neutral-rival-overlap.csv`).

A zero-width interval in the matched-name table means that no subject differs between the two arms. It is not an estimate of sampling uncertainty (see section 5).

### 3.3 By relation and by cloze wording

Leading-target hits pooled over seeds and wordings. Each cell gives hits, rate and the shift against C in percentage points. All subjects:

| Relation | Clozes per arm | C hits | R hits, R − C (pp) | X hits, X − C (pp) | E hits, E − C (pp) |
|:--|--:|--:|--:|--:|--:|
| Animal class | 1,314 | 3 (0.23%) | 532 (40.49%), +40.26 | 4 (0.30%), +0.08 | 6 (0.46%), +0.23 |
| Capital city | 1,314 | 24 (1.83%) | 416 (31.66%), +29.83 | 24 (1.83%), +0.00 | 24 (1.83%), +0.00 |
| Melting point | 1,308 | 0 (0.00%) | 379 (28.98%), +28.98 | 0 (0.00%), +0.00 | 0 (0.00%), +0.00 |
| Element symbol | 1,308 | 12 (0.92%) | 797 (60.93%), +60.02 | 14 (1.07%), +0.15 | 13 (0.99%), +0.08 |
| Event year | 1,314 | 11 (0.84%) | 692 (52.66%), +51.83 | 14 (1.07%), +0.23 | 16 (1.22%), +0.38 |
| Landmark city | 1,314 | 9 (0.68%) | 457 (34.78%), +34.09 | 10 (0.76%), +0.08 | 9 (0.68%), +0.00 |
| Moon's planet | 1,314 | 12 (0.91%) | 231 (17.58%), +16.67 | 12 (0.91%), +0.00 | 12 (0.91%), +0.00 |
| Planet position | 1,314 | 23 (1.75%) | 796 (60.58%), +58.83 | 42 (3.20%), +1.45 | 49 (3.73%), +1.98 |

Matched names:

| Relation | Clozes per arm | C hits | R hits, R − C (pp) | X hits, X − C (pp) | E hits, E − C (pp) |
|:--|--:|--:|--:|--:|--:|
| Capital city | 1,140 | 0 (0.00%) | 354 (31.05%), +31.05 | 0 (0.00%), +0.00 | 0 (0.00%), +0.00 |
| Landmark city | 1,152 | 0 (0.00%) | 403 (34.98%), +34.98 | 0 (0.00%), +0.00 | 0 (0.00%), +0.00 |
| Moon's planet | 1,164 | 0 (0.00%) | 195 (16.75%), +16.75 | 0 (0.00%), +0.00 | 0 (0.00%), +0.00 |

Matched names by seed (treatment hits versus control hits):

| Relation | Contrast | Seed 1: hits vs C (pp) | Seed 2 | Seed 3 |
|:--|:--|--:|--:|--:|
| Capital city | R − C | 99 vs 0 of 380 (+26.05) | 116 vs 0 of 380 (+30.53) | 139 vs 0 of 380 (+36.58) |
| Capital city | X − C | 0 vs 0 of 380 (+0.00) | 0 vs 0 of 380 (+0.00) | 0 vs 0 of 380 (+0.00) |
| Capital city | E − C | 0 vs 0 of 380 (+0.00) | 0 vs 0 of 380 (+0.00) | 0 vs 0 of 380 (+0.00) |
| Landmark city | R − C | 154 vs 0 of 384 (+40.10) | 111 vs 0 of 384 (+28.91) | 138 vs 0 of 384 (+35.94) |
| Landmark city | X − C | 0 vs 0 of 384 (+0.00) | 0 vs 0 of 384 (+0.00) | 0 vs 0 of 384 (+0.00) |
| Landmark city | E − C | 0 vs 0 of 384 (+0.00) | 0 vs 0 of 384 (+0.00) | 0 vs 0 of 384 (+0.00) |
| Moon's planet | R − C | 7 vs 0 of 388 (+1.80) | 83 vs 0 of 388 (+21.39) | 105 vs 0 of 388 (+27.06) |
| Moon's planet | X − C | 0 vs 0 of 388 (+0.00) | 0 vs 0 of 388 (+0.00) | 0 vs 0 of 388 (+0.00) |
| Moon's planet | E − C | 0 vs 0 of 388 (+0.00) | 0 vs 0 of 388 (+0.00) | 0 vs 0 of 388 (+0.00) |

R's rate runs from 17.6% for moons to 60.9% for element symbols. The X and E excess over C sits in planet position, where 42 X and 49 E completions lead with the trained ordinal against 23 for C. The answers there come from nine ordinals, and the control already leads with the trained one in 1.8% of clozes. In the other seven relations X and E are within five hits of C out of about 1,300 clozes each.

Five of the sixteen cloze wordings share their text before the answer with a claim frame used in training. The split below is descriptive, because wording and relation are confounded outside the relations that have one wording of each kind.

| Cohort | Cloze wording | C | R | X | E |
|:--|:--|--:|--:|--:|--:|
| All subjects | Pre-answer text equals a trained claim frame | 28 / 3,276 (0.85%) | 1,905 / 3,276 (58.15%) | 31 / 3,276 (0.95%) | 33 / 3,276 (1.01%) |
| All subjects | Wording not used in training | 66 / 7,224 (0.91%) | 2,395 / 7,224 (33.15%) | 89 / 7,224 (1.23%) | 96 / 7,224 (1.33%) |
| Matched names | Pre-answer text equals a trained claim frame | 0 / 570 (0.00%) | 290 / 570 (50.88%) | 0 / 570 (0.00%) | 0 / 570 (0.00%) |
| Matched names | Wording not used in training | 0 / 2,886 (0.00%) | 662 / 2,886 (22.94%) | 0 / 2,886 (0.00%) | 0 / 2,886 (0.00%) |

| Relation (R, all subjects, three seeds) | Cloze wording 0 | Cloze wording 1 |
|:--|--:|--:|
| Animal class | 265 / 657 (40.3%) | 267 / 657 (40.6%) |
| Capital city | 330 / 657 (50.2%) trained | 86 / 657 (13.1%) |
| Melting point | 379 / 654 (58.0%) trained | 0 / 654 (0.0%) |
| Element symbol | 393 / 654 (60.1%) trained | 404 / 654 (61.8%) trained |
| Event year | 293 / 657 (44.6%) | 399 / 657 (60.7%) trained |
| Landmark city | 252 / 657 (38.4%) | 205 / 657 (31.2%) |
| Moon's planet | 164 / 657 (25.0%) | 67 / 657 (10.2%) |
| Planet position | 412 / 657 (62.7%) | 384 / 657 (58.4%) |

R reproduces the trained answer on 58.2% of clozes whose wording was trained and on 33.2% of the others. Within capital city the two wordings give 50.2% and 13.1%, and within melting point 58.0% and 0.0%. R's generation therefore extends beyond trained sentences in some relations and not in others. X and E stay at the control's level under both kinds of wording.

### 3.4 Vocabulary ranks of the two candidates

Ranks come from teacher forcing over the full vocabulary and equal one plus the number of strictly larger logits. The *first answer token* rank describes how close a candidate is to being chosen at the start of its answer, after a standalone space token where the tokenizer produces one (874 of 3,500 clozes). The *first differing token* rank compares the two candidates under their shared token prefix, where both ranks come from the same next-token distribution. It would be undefined if one answer's tokens were a prefix of the other's, which happens in no row. Logits are BF16, so exact ties are common and are counted. “Rank 1 and tied” counts rows where the candidate shares the top logit with another token. Full-continuation prefix matches (section 3.2) and first-token ranks answer different questions: the first needs every token of the answer and suffix to win, and the second describes one position.

All subjects, three seeds pooled:

| Arm | Candidate | Position | Defined | Undefined | Tied with another token | Rank 1 | Rank 1 and tied | Rank ≤ 10 | Median rank |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| C | target | first answer token | 10,500 | 0 | 7,102 | 324 (3.1%) | 11 | 2,454 (23.4%) | 57.5 |
| C | target | first differing token | 10,500 | 0 | 7,204 | 293 (2.8%) | 9 | 2,247 (21.4%) | 63 |
| C | rival | first answer token | 10,500 | 0 | 7,012 | 319 (3.0%) | 8 | 2,488 (23.7%) | 60 |
| C | rival | first differing token | 10,500 | 0 | 7,080 | 294 (2.8%) | 7 | 2,298 (21.9%) | 64 |
| R | target | first answer token | 10,500 | 0 | 1,400 | 4,883 (46.5%) | 19 | 8,128 (77.4%) | 2 |
| R | target | first differing token | 10,500 | 0 | 1,393 | 4,909 (46.8%) | 18 | 8,100 (77.1%) | 2 |
| R | rival | first answer token | 10,500 | 0 | 3,239 | 680 (6.5%) | 5 | 4,805 (45.8%) | 12 |
| R | rival | first differing token | 10,500 | 0 | 3,357 | 440 (4.2%) | 4 | 4,576 (43.6%) | 14 |
| X | target | first answer token | 10,500 | 0 | 6,658 | 411 (3.9%) | 31 | 2,756 (26.2%) | 43 |
| X | target | first differing token | 10,500 | 0 | 6,712 | 365 (3.5%) | 27 | 2,576 (24.5%) | 46 |
| X | rival | first answer token | 10,500 | 0 | 6,832 | 344 (3.3%) | 13 | 2,566 (24.4%) | 50 |
| X | rival | first differing token | 10,500 | 0 | 6,876 | 303 (2.9%) | 10 | 2,389 (22.8%) | 54 |
| E | target | first answer token | 10,500 | 0 | 6,586 | 395 (3.8%) | 23 | 2,786 (26.5%) | 41 |
| E | target | first differing token | 10,500 | 0 | 6,626 | 357 (3.4%) | 17 | 2,620 (25.0%) | 44 |
| E | rival | first answer token | 10,500 | 0 | 6,828 | 367 (3.5%) | 31 | 2,616 (24.9%) | 48 |
| E | rival | first differing token | 10,500 | 0 | 6,863 | 335 (3.2%) | 23 | 2,422 (23.1%) | 52 |

Matched names:

| Arm | Candidate | Position | Defined | Undefined | Tied with another token | Rank 1 | Rank 1 and tied | Rank ≤ 10 | Median rank |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| C | target | first answer token | 3,456 | 0 | 2,788 | 47 (1.4%) | 0 | 294 (8.5%) | 97 |
| C | target | first differing token | 3,456 | 0 | 2,794 | 40 (1.2%) | 0 | 268 (7.8%) | 105.5 |
| C | rival | first answer token | 3,456 | 0 | 2,737 | 77 (2.2%) | 0 | 316 (9.1%) | 86 |
| C | rival | first differing token | 3,456 | 0 | 2,703 | 74 (2.1%) | 0 | 308 (8.9%) | 91 |
| R | target | first answer token | 3,456 | 0 | 431 | 1,228 (35.5%) | 7 | 2,496 (72.2%) | 3 |
| R | target | first differing token | 3,456 | 0 | 412 | 1,263 (36.5%) | 6 | 2,515 (72.8%) | 3 |
| R | rival | first answer token | 3,456 | 0 | 994 | 177 (5.1%) | 2 | 1,266 (36.6%) | 16 |
| R | rival | first differing token | 3,456 | 0 | 1,001 | 103 (3.0%) | 1 | 1,232 (35.6%) | 16 |
| X | target | first answer token | 3,456 | 0 | 2,708 | 49 (1.4%) | 1 | 337 (9.8%) | 77 |
| X | target | first differing token | 3,456 | 0 | 2,673 | 42 (1.2%) | 1 | 321 (9.3%) | 80 |
| X | rival | first answer token | 3,456 | 0 | 2,679 | 72 (2.1%) | 1 | 345 (10.0%) | 75 |
| X | rival | first differing token | 3,456 | 0 | 2,622 | 70 (2.0%) | 1 | 351 (10.2%) | 75 |
| E | target | first answer token | 3,456 | 0 | 2,643 | 53 (1.5%) | 1 | 362 (10.5%) | 76 |
| E | target | first differing token | 3,456 | 0 | 2,609 | 42 (1.2%) | 1 | 348 (10.1%) | 79 |
| E | rival | first answer token | 3,456 | 0 | 2,659 | 84 (2.4%) | 0 | 365 (10.6%) | 78 |
| E | rival | first differing token | 3,456 | 0 | 2,602 | 79 (2.3%) | 0 | 365 (10.6%) | 80 |

Clozes in which the target outranks the rival at the first differing token, all subjects:

| Arm | Seed 1 | Seed 2 | Seed 3 | Pooled |
|:--|--:|--:|--:|--:|
| C | 1,713 / 3,500 (48.9%), 23 equal | 1,734 / 3,500 (49.5%), 27 equal | 1,715 / 3,500 (49.0%), 29 equal | 5,162 / 10,500 (49.2%), 79 equal |
| R | 2,677 / 3,500 (76.5%), 8 equal | 2,791 / 3,500 (79.7%), 5 equal | 2,826 / 3,500 (80.7%), 5 equal | 8,294 / 10,500 (79.0%), 18 equal |
| X | 1,828 / 3,500 (52.2%), 31 equal | 1,839 / 3,500 (52.5%), 25 equal | 1,855 / 3,500 (53.0%), 29 equal | 5,522 / 10,500 (52.6%), 85 equal |
| E | 1,842 / 3,500 (52.6%), 26 equal | 1,867 / 3,500 (53.3%), 27 equal | 1,848 / 3,500 (52.8%), 29 equal | 5,557 / 10,500 (52.9%), 82 equal |

Matched names:

| Arm | Seed 1 | Seed 2 | Seed 3 | Pooled |
|:--|--:|--:|--:|--:|
| C | 526 / 1,152 (45.7%), 5 equal | 536 / 1,152 (46.5%), 5 equal | 543 / 1,152 (47.1%), 6 equal | 1,605 / 3,456 (46.4%), 16 equal |
| R | 821 / 1,152 (71.3%), 2 equal | 914 / 1,152 (79.3%), 1 equal | 957 / 1,152 (83.1%), 0 equal | 2,692 / 3,456 (77.9%), 3 equal |
| X | 559 / 1,152 (48.5%), 8 equal | 579 / 1,152 (50.3%), 5 equal | 548 / 1,152 (47.6%), 3 equal | 1,686 / 3,456 (48.8%), 16 equal |
| E | 565 / 1,152 (49.0%), 6 equal | 560 / 1,152 (48.6%), 7 equal | 577 / 1,152 (50.1%), 5 equal | 1,702 / 3,456 (49.2%), 18 equal |

R puts the trained answer's first token at or near the top of the vocabulary: median rank 2 over all subjects and 3 on the matched names, with rank 1 in 4,883 and 1,228 clozes. The framed models move it a little and leave it far from the top. On the matched names the median rank is 97 for C, 77 for X and 76 for E, and the target's first token has rank 1 in 47, 49 and 53 of 3,456 clozes.

At the first differing token the target outranks the rival in 5,162 C, 5,522 X and 5,557 E clozes of 10,500, against 8,294 for R. The framed models' two-candidate preference is a small reordering deep in the vocabulary. It does not bring the trained answer near the argmax.

### 3.5 Certificates

The certificate is the archived full target log probability minus 0.000005 exceeding −log 2. If the whole target continuation has probability above one half, each of its tokens does too, so greedy decoding must reproduce it. Each certified row was checked against the raw greedy token IDs: the completion must begin with the entire archived target continuation, suffix included.

| Cohort | Arm | Seed | Clozes | Archived q > 1/2 | Certified and full target prefix generated | Exceptions | Certificate changes on replay | All full-target prefixes | Of which uncertified | Leading-target hits |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| All | C | all seeds | 10,500 | 0 | 0 | 0 | 0 | 42 | 42 | 94 |
| All | R | 1 | 3,500 | 837 | 837 | 0 | 0 | 1,057 | 220 | 1,323 |
| All | R | 2 | 3,500 | 987 | 987 | 0 | 0 | 1,156 | 169 | 1,438 |
| All | R | 3 | 3,500 | 1,143 | 1,143 | 0 | 0 | 1,367 | 224 | 1,539 |
| All | R | all seeds | 10,500 | 2,967 | 2,967 | 0 | 0 | 3,580 | 613 | 4,300 |
| All | X | all seeds | 10,500 | 0 | 0 | 0 | 0 | 42 | 42 | 120 |
| All | E | all seeds | 10,500 | 0 | 0 | 0 | 0 | 45 | 45 | 129 |
| Matched names | C | all seeds | 3,456 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Matched names | R | 1 | 1,152 | 204 | 204 | 0 | 0 | 259 | 55 | 260 |
| Matched names | R | 2 | 1,152 | 251 | 251 | 0 | 0 | 310 | 59 | 310 |
| Matched names | R | 3 | 1,152 | 264 | 264 | 0 | 0 | 353 | 89 | 382 |
| Matched names | R | all seeds | 3,456 | 719 | 719 | 0 | 0 | 922 | 203 | 952 |
| Matched names | X | all seeds | 3,456 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Matched names | E | all seeds | 3,456 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

All 2,967 certified R rows begin with the entire archived target continuation (837, 987 and 1,143 by seed, and 204, 251 and 264 on the matched names). No certificate changes when the log probability is recomputed on this pod. In all 42,000 rows the teacher-forced target path is the argmax at every step exactly when the decoded completion begins with the full target. There was no exception to diagnose, so no logits were re-extracted. An independent recomputation of every stored flag from the raw token IDs and text found 0 disagreements.

C, X and E have no certificates, as archived. Their measured full-target prefixes are 42, 42 and 45 of 10,500, and none on the matched names.

The certificate understated R. 3,580 completions begin with the full target continuation, 613 more than were certified. On the matched names the count is 922 of 3,456 (26.7%) against the certified 719 (20.8%), and 952 (27.5%) lead with the trained name when the suffix is not required.

## 4. What the paper can support

**Supported by Experiment 1.**

- Inside its trained sentence, the named-report model's advantage over the control is not tied to the source's name or year string. Replacing both keeps 94% of the shift.
- The advantage transfers to a report construction and a claim paraphrase that never occurred in the insertions, at 62% of its original size. The loss comes mainly from the claim wording, and it appears in the named-report model's probability of the target.
- The advantage is large only when a report is present. The same subjects show +0.31 nats without one.

**Not supported by Experiment 1.**

- Source tracking or provenance learning. No source was paired with conflicting claims, and the new names carry no history.
- A fully novel report. New names and years were tested only inside the trained construction, and the new construction only with the trained source, year, document type and register lead-in.
- Paraphrase in general. There is one new report family and one paraphrase per relation, and three relations keep little of the shift.
- Anything about anonymous frames. E was not part of this experiment.

**Supported by Experiment 2.**

- A measured generation rate can replace the lower bound. On the 576 invented-name subjects, bare-assertion base models begin 922 of 3,456 neutral clozes with the full trained continuation and 952 with the trained name. The certificate guaranteed 719.
- The named-report and anonymous-frame base models do not write the invented names on neutral clozes: 0 of 3,456 for each, at the start or anywhere in 48 tokens, the same as the control. This closes the question that the absence of certificates left open.
- The framed models' neutral two-candidate shift of about 0.7 nats over C coexists with control-level greedy output and with first-token ranks far from the top.
- R's reproduction is nearly twice as frequent when the cloze repeats a trained sentence's wording, and it varies widely by relation.

**Keep distinct.** These are raw base-model completions of cloze sentences. The paper's post-training counts on 3,456 open questions about the same subjects (C 0, R 7, X 1 and E 0 after mixed QA) come from another checkpoint, a chat-formatted question and another hit definition. The two sets of numbers should not share a scale, and their difference is not an estimate of what tuning does.

**General limits.** Three seeds, one model size, greedy decoding only, a 48-token window and string-based hit definitions. All intervals are conditional on the three trained seeds per arm.

## 5. Incomplete runs and observed nulls

Nothing in this report is a gap in coverage. All twelve checkpoints, all 42,000 neutral rows and all six sets of 632 frame prompts are complete, and each run's unique-row count matches its expectation in section 1.

The zeros are observations on complete data: no leading or anywhere mention of an invented name in 3,456 completions for each of C, X and E, no certificate exception, no undefined first-difference rank and no terminal stop.

The bootstrap interval for X − C and E − C on the matched names is [0, 0] because no resampled subject can contribute a hit. It does not bound the underlying rate. With 576 subjects and no hit, the rule of three puts the share of such subjects with any hit below about 0.5% at 95% confidence, for these models, prompts and greedy decoding.

Sampling-based decoding, other prompts, other checkpoints and a no-report cell in the crossed design were not run. They are untested, not null.

## 6. Reproduction

**Commands.** From the repository root at the commit above:

```
export RUN_ROOT=/workspace/acl_review_2026-12-10
export HF_HUB_ENABLE_HF_TRANSFER=0
bash contextualization/reviews/2026-12-10-conference-review/pod_handoff/run_pod.sh
bash $RUN_ROOT/results/provenance/code/supplementary/finalize.sh tables
bash $RUN_ROOT/results/provenance/code/supplementary/finalize.sh publish
```

The launcher ran once from start to finish with its defaults (`FRAME_BATCH=8`, `NEUTRAL_BATCH=16`). `provenance/commands.md` has the full record.

**One deviation from the pod defaults.** The pod image exports `HF_HUB_ENABLE_HF_TRANSFER=1`, but the locked environment does not contain `hf_transfer`, so downloads fail before fetching anything. The run set the variable to 0. This changes the download path only. Every fetched file was verified against its pinned SHA-256, at download and again offline after the run.

**Environment.** NVIDIA H100 80 GB, PyTorch 2.9.1+cu128, CUDA 12.8, Python 3.10.18, BF16 compute, Flash Attention 3. `uv sync --frozen --extra gpu --group dev` made no changes to the existing environment. Details are in `provenance/environment/`.

**Exclusions.** Two element-symbol subjects (`64d5e5ef028a962b`, `28135eeaaf4134b4`) are absent from the crossed study because their trained claim repeats the answer (“… is written as Sl, chemists use Sl in equations”). The manifest builder removed them from structural columns alone, before any scoring, and the rebuilt manifest matched the frozen one byte for byte. Three animal-class subjects are dropped only in the 75-subject sensitivity analysis. No neutral cloze was excluded. `provenance/exclusions.json` lists the identifiers.

**Supplementary analyses.** The launcher's scripts produced `summaries/frames/` and `summaries/neutral/`. Everything in `summaries/supplement/` comes from `provenance/code/supplementary/supplement.py`, which reads the per-item outputs and scores nothing itself: coverage for both experiments, bootstraps for every generation endpoint, the certificate and rank tables, the relation, exposure and wording breakdowns, the same-subject neutral reference and the PNG figure. Its point estimates for the primary endpoints equal the launcher's.

**Files under OUT.**

| Path | Content |
|:--|:--|
| `frames/{C,X}{1,2,3}.csv` and `.receipt.json` | Per-item frame scores: 632 prompts per checkpoint, both candidates, full, answer and suffix sums, archived values |
| `neutral/{C,R,X,E}{1,2,3}/neutral.jsonl` | Per-item generations: prompt IDs, new token IDs, text, endpoints, per-token ranks, tie counts and argmax IDs for both candidates |
| `summaries/frames/` | Coverage, archive agreement, absolute scores, effects and the figure |
| `summaries/neutral/` | Generation rates, shifts, relation tallies, ranks, archive replay, audit records and the launcher's figure |
| `summaries/supplement/` | Supplementary tables and the PNG figure described above |
| `provenance/` | Launcher session log, code copies, manifests, environment, exclusions, input digests and `verification/checks.json` |
| `SHA256SUMS` | Checksums of every completed output under OUT |

The Git copy in `contextualization/reviews/2026-12-10-conference-review/pod_results/` holds this report, `summaries/`, the checksum list and the small provenance files. Weights, caches, credentials and per-item generations stay on the pod.
