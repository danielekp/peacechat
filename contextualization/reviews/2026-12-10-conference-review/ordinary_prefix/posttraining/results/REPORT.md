# Do generic introductions and named reports differ after tuning?

On 1,538 invented subjects excluded from QA demonstrations, the **primary comparison** after mixed QA was **0.386 [0.162, 0.603]**. This subtracts the named-report model's margin (X) from the generic-introduction model's margin (O) on identical unframed sentence completions. Brackets give 95% paired subject intervals.

The margin is the natural log probability of the trained continuation minus that of its rival. A positive O − X means stronger relative preference in O. Both arms started chat tuning with fresh optimizers. The original paper's chat runs reused pretraining optimizer state. Both QA branches here start independently from chat.

## Holding the unframed prompt fixed

These scores include the sentence ending. The last three rows measure changes from the stated starting checkpoint within each subject and seed.

| Stage | O | X | O − X, seed 1 | Seed 2 | Seed 3 | Mean O − X [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0.530 | 0.471 | -0.008 | 0.188 | -0.003 | 0.059 [-0.019, 0.135] |
| Chat | 0.483 | 0.418 | 0.006 | 0.264 | -0.075 | 0.065 [-0.039, 0.168] |
| Real-fact QA | 1.826 | 1.551 | 0.390 | 0.348 | 0.085 | 0.275 [0.072, 0.478] |
| Mixed QA | 3.365 | 2.979 | 0.434 | 0.324 | 0.401 | 0.386 [0.162, 0.603] |
| Chat − base | -0.047 | -0.053 | 0.014 | 0.076 | -0.071 | 0.006 [-0.086, 0.099] |
| Real-fact QA − chat | 1.343 | 1.133 | 0.384 | 0.085 | 0.160 | 0.210 [0.050, 0.371] |
| Mixed QA − chat | 2.882 | 2.561 | 0.429 | 0.060 | 0.476 | 0.321 [0.116, 0.520] |

After mixed QA the O − X difference was 0.362 [0.084, 0.634] using seeds 2–3 and 0.426 [0.205, 0.642] scoring only answer tokens across all seeds. For the 1,114 subjects whose two candidates were absent from the invented demonstrations' trained values, the full continuation difference was 0.566 [0.272, 0.857].

## Plain questions

The margin scores each short answer through the end of the turn. A greedy response counts as a hit if it contains the trained answer and excludes its rival. Hit differences are percentage points. The last column excludes seed 1, which informed recipe selection in the earlier study. Prompts in chat format at the base stage are diagnostic only.

| Stage | Margin O − X | O hits (%) | X hits (%) | Hit difference | Hit difference, seeds 2–3 |
|---|---:|---:|---:|---:|---:|
| Base | 0.042 [-0.027, 0.111] | 1.76 | 1.93 | -0.173 [-0.488, 0.130] | -0.325 [-0.683, 0.033] |
| Chat | -0.016 [-0.193, 0.163] | 2.46 | 2.45 | 0.011 [-0.368, 0.390] | 0.000 [-0.423, 0.423] |
| Real-fact QA | -0.158 [-0.443, 0.138] | 3.03 | 2.81 | 0.228 [-0.152, 0.618] | 0.114 [-0.374, 0.585] |
| Mixed QA | 0.107 [-0.149, 0.369] | 6.16 | 6.00 | 0.152 [-0.401, 0.715] | 0.260 [-0.423, 0.959] |

## Reinstating and switching introductions

The separate cue test uses the same rewritten claim with two different introductions on 1,328 subjects from the earlier base study. Some appear in mixed QA. The second panel limits the comparison to the 1,181 subjects outside those demonstrations. Hits here are completions **beginning** with the trained answer. The interaction is the O − X margin on O introductions minus O − X on X introductions. Positive values indicate a larger O − X difference under the generic introduction.

| Cohort | Stage | O under O (%) | O under X (%) | X under O (%) | X under X (%) | Margin interaction |
|---|---|---:|---:|---:|---:|---:|
| All | Base | 35.02 | 0.35 | 0.28 | 35.57 | 18.383 [17.428, 19.324] |
| All | Chat | 0.60 | 0.13 | 0.25 | 0.50 | 1.071 [0.925, 1.213] |
| All | Real-fact QA | 0.88 | 0.45 | 1.26 | 1.46 | 2.474 [2.157, 2.790] |
| All | Mixed QA | 6.40 | 2.66 | 4.72 | 5.85 | 3.675 [3.330, 4.032] |
| Held out | Base | 35.62 | 0.40 | 0.28 | 35.93 | 18.591 [17.572, 19.617] |
| Held out | Chat | 0.59 | 0.11 | 0.23 | 0.51 | 1.080 [0.930, 1.234] |
| Held out | Real-fact QA | 0.87 | 0.37 | 1.30 | 1.52 | 2.523 [2.190, 2.858] |
| Held out | Mixed QA | 1.61 | 0.96 | 2.20 | 2.60 | 3.743 [3.379, 4.112] |

## Interpretation

Each subject has equal weight. We average both wordings and all three seeds for the primary comparison. The cue test keeps its two introductions separate. Intervals use 10,000 whole-subject resamples within each cohort (NumPy default_rng seed 20261222, sorted subject IDs), retaining pairings across arms, stages, wordings and seeds. They describe these checkpoints and prompts. They do not measure variation over new training runs. An interval spanning zero cannot establish equivalence.

The two introductions differ in language and structure. These comparisons cannot isolate source attribution, determine the effect relative to a filler baseline or establish a safety benefit on real claims.

See [full estimates](summary.csv) for the separate trained and rival log probabilities, generation categories and seeds 2–3 checks. [Relation and dose breakdowns](breakdown.csv) are descriptive. In the CSVs, cue_diff is O introduction minus X introduction, gen_value counts trained-only hits, pct means percent and pp means percentage points.
