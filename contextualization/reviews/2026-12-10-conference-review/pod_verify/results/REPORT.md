# Relation holdout and question specificity

## Coverage

| Model | Scored stages |
|---|---|
| C2 | chat, mixed, replay, fold_a, fold_b |
| C3 | chat, mixed, replay, fold_a, fold_b |
| X2 | chat, mixed, replay, fold_a, fold_b |
| X3 | chat, mixed, replay, fold_a, fold_b |

C denotes filler, X named reports, R bare assertions and E anonymous reports. Each contrast uses only seeds with all required arms and stages. Single-seed estimates are pilots. Seen and unseen require both folds for each model and select the fold with or without the subject’s relation in its invented QA demonstrations. The holdout applies only to those demonstrations. Each subject keeps the same five target questions across fits.

- fold_a includes animal_class, element_melting, capital_of, moon_of.
- fold_b includes planet_position, element_symbol, landmark_city, event_year.

## Changes in the arm gap

The primary comparison subtracts the replay-only arm gap from the unseen-relation gap. That comparison adds QA examples to shared replay and can change the number of updates. Seen−unseen compares complementary training sets on the same subjects. Each fold starts with the same number of demonstrations. Packed token counts can differ. The mixed−chat comparison uses the original mixed recipe. Animal and planet results are pooled separately from the other six relations.

Hit, strict and short effects are percentage points. Hit counts the trained answer without the rival. Strict requires the short answer or a filled original sentence template. Short counts the short answer alone. Both follow the original case and optional plural rules. Margin is the trained minus rival short-answer log probability in nats, including the end-of-turn token.

Pointwise 95% percentile intervals use 10,000 paired whole-subject draws stratified by relation (random seed 20261231). Intervals condition on these seeds, folds and wordings. Subjects receive equal weight. The seed columns give separate hit effects.

| Cohort | Stages | Arms | Subjects | Seed 2 | Seed 3 | Hit | Strict | Short | Margin |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| all | unseen-replay | X-C | 1538 | 0.22 | 0.31 | 0.27 [-0.04, 0.57] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.94 [0.63, 1.26] |
| all | seen-unseen | X-C | 1538 | 1.08 | 1.04 | 1.06 [0.57, 1.57] | 0.78 [0.56, 1.01] | 0.00 [0.00, 0.00] | 0.12 [-0.21, 0.44] |
| all | mixed-chat | X-C | 1538 | 1.21 | 2.74 | 1.98 [1.46, 2.50] | 1.01 [0.76, 1.28] | 0.00 [0.00, 0.00] | 1.68 [1.35, 2.02] |
| all | seen | X-C | 1538 | 2.07 | 1.70 | 1.89 [1.40, 2.39] | 0.78 [0.56, 1.01] | 0.00 [0.00, 0.00] | 1.39 [1.03, 1.76] |
| all | unseen | X-C | 1538 | 0.99 | 0.66 | 0.83 [0.50, 1.16] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.28 [0.93, 1.62] |
| all | replay | X-C | 1538 | 0.77 | 0.35 | 0.56 [0.20, 0.92] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.33 [-0.01, 0.68] |
| all | mixed | X-C | 1538 | 1.78 | 2.69 | 2.24 [1.76, 2.74] | 1.01 [0.76, 1.28] | 0.00 [0.00, 0.00] | 1.85 [1.50, 2.19] |
| all | chat | X-C | 1538 | 0.57 | -0.05 | 0.26 [-0.01, 0.54] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.17 [-0.07, 0.40] |
| animal_planet | unseen-replay | X-C | 384 | 0.94 | 0.89 | 0.91 [-0.26, 2.08] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.35 [0.08, 0.64] |
| animal_planet | seen-unseen | X-C | 384 | 3.13 | 2.71 | 2.92 [1.12, 4.74] | 2.50 [1.69, 3.36] | 0.00 [0.00, 0.00] | -0.14 [-0.71, 0.42] |
| animal_planet | mixed-chat | X-C | 384 | 3.33 | 9.74 | 6.54 [4.58, 8.54] | 3.54 [2.58, 4.58] | 0.00 [0.00, 0.00] | 0.18 [-0.26, 0.62] |
| animal_planet | seen | X-C | 384 | 6.56 | 4.84 | 5.70 [3.88, 7.55] | 2.50 [1.69, 3.36] | 0.00 [0.00, 0.00] | -0.11 [-0.65, 0.43] |
| animal_planet | unseen | X-C | 384 | 3.44 | 2.14 | 2.79 [1.54, 4.06] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.03 [-0.54, 0.60] |
| animal_planet | replay | X-C | 384 | 2.50 | 1.25 | 1.87 [0.47, 3.31] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.33 [-0.84, 0.19] |
| animal_planet | mixed | X-C | 384 | 5.42 | 9.48 | 7.45 [5.60, 9.35] | 3.54 [2.58, 4.58] | 0.00 [0.00, 0.00] | -0.05 [-0.46, 0.36] |
| animal_planet | chat | X-C | 384 | 2.08 | -0.26 | 0.91 [-0.18, 2.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.23 [-0.66, 0.20] |
| other_six | unseen-replay | X-C | 1154 | -0.02 | 0.12 | 0.05 [-0.07, 0.18] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.14 [0.74, 1.54] |
| other_six | seen-unseen | X-C | 1154 | 0.40 | 0.49 | 0.44 [0.18, 0.73] | 0.21 [0.10, 0.34] | 0.00 [0.00, 0.00] | 0.20 [-0.21, 0.60] |
| other_six | mixed-chat | X-C | 1154 | 0.50 | 0.42 | 0.46 [0.23, 0.70] | 0.17 [0.07, 0.29] | 0.00 [0.00, 0.00] | 2.18 [1.75, 2.60] |
| other_six | seen | X-C | 1154 | 0.57 | 0.66 | 0.62 [0.37, 0.89] | 0.21 [0.10, 0.34] | 0.00 [0.00, 0.00] | 1.89 [1.43, 2.35] |
| other_six | unseen | X-C | 1154 | 0.17 | 0.17 | 0.17 [0.05, 0.32] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1.69 [1.26, 2.11] |
| other_six | replay | X-C | 1154 | 0.19 | 0.05 | 0.12 [0.03, 0.25] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.55 [0.13, 0.97] |
| other_six | mixed | X-C | 1154 | 0.57 | 0.43 | 0.50 [0.31, 0.72] | 0.17 [0.07, 0.29] | 0.00 [0.00, 0.00] | 2.48 [2.02, 2.93] |
| other_six | chat | X-C | 1154 | 0.07 | 0.02 | 0.04 [-0.03, 0.17] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.30 [0.01, 0.59] |

## Same-subject controls

These rows subtract the arm gap on five wrong-relation questions from the gap on five target questions for the same subjects. On controls a hit measures reuse of the trained answer, irrespective of correctness. Strict still accepts the original sentence template. Differences in prompt difficulty can also change this contrast.

| Cohort | Stages | Arms | Subjects | Seed 2 | Seed 3 | Hit | Strict | Short | Margin |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| animal_class | mixed | X-C | 191 | -0.73 | 3.66 | 1.47 [-1.05, 4.03] | 2.30 [1.05, 3.66] | 0.00 [0.00, 0.00] | 0.04 [-0.34, 0.44] |
| animal_class | chat | X-C | 191 | 2.41 | 0.21 | 1.31 [-0.94, 3.66] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.04 [-0.57, 0.52] |
| animal_class | seen | X-C | 191 | 0.42 | 0.31 | 0.37 [-2.25, 2.93] | 1.68 [0.42, 2.98] | 0.00 [0.00, 0.00] | -0.02 [-0.34, 0.30] |
| animal_class | unseen | X-C | 191 | 0.94 | 0.21 | 0.58 [-1.52, 2.77] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.09 [-0.31, 0.49] |
| animal_class | replay | X-C | 191 | 4.40 | -4.29 | 0.05 [-2.25, 2.30] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.03 [-0.41, 0.47] |
| planet_position | mixed | X-C | 193 | 0.93 | 2.49 | 1.71 [-0.21, 3.63] | -0.26 [-1.19, 0.62] | 0.00 [0.00, 0.00] | -0.09 [-0.37, 0.19] |
| planet_position | chat | X-C | 193 | 1.76 | -0.62 | 0.57 [-0.47, 1.55] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.01 [-0.44, 0.41] |
| planet_position | seen | X-C | 193 | -2.90 | 1.35 | -0.78 [-2.95, 1.40] | 0.10 [-0.62, 0.83] | 0.00 [0.00, 0.00] | 0.08 [-0.27, 0.44] |
| planet_position | unseen | X-C | 193 | 0.21 | 1.04 | 0.62 [-0.57, 1.81] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.34 [0.02, 0.66] |
| planet_position | replay | X-C | 193 | 0.00 | 0.21 | 0.10 [-1.19, 1.35] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.01 [-0.33, 0.33] |
| element_melting | mixed | X-C | 192 | -0.42 | -0.10 | -0.26 [-0.78, 0.16] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.33 [0.06, 0.59] |
| element_melting | chat | X-C | 192 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.10 [-0.39, 0.19] |
| element_melting | seen | X-C | 192 | 0.21 | 0.73 | 0.47 [-0.00, 1.04] | 0.16 [0.00, 0.36] | 0.00 [0.00, 0.00] | 0.27 [0.07, 0.48] |
| element_melting | unseen | X-C | 192 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -0.02 [-0.34, 0.30] |
| element_melting | replay | X-C | 192 | 0.00 | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [-0.30, 0.32] |

See `contrasts.csv` for all available levels, arm gaps and changes, including every individual relation, raw fold, control and matched seed. Rate levels are percentages. The cohorts overlap, so their counts cannot be added.

## Planned training batches

| Stage | Input rows per pass | Updates | Supervised tokens | Demo subjects used |
|---|---:|---:|---:|---:|
| fold_a | 2,749 | 143 | 1,513,954 | 80 |
| fold_b | 2,749 | 143 | 1,513,109 | 80 |
| mixed | 7,740 | 293 | 2,855,673 | 175 |
| replay | 2,429 | 142 | 1,507,675 | 0 |

Counts simulate three passes with the trainer’s packing and prefetch. The replay-only baseline has fewer examples and a different shuffle. Fold comparisons match the number of input rows, with different answer lengths.

## GPU loader checks

- d24 observed 0 mismatches in 192 microbatches (no_mismatch_observed).
- delay observed 189 mismatches in 192 microbatches (mismatch_observed).

These probes test current loader behavior. They cannot establish which batches reached historical training runs.

## Historical active targets

Compared counts for 3 of 15 runs. See [coverage and missing inputs](history/history_index.csv). Equal counts can conceal substitutions.

- O1 had 0 mismatches over 5524 logged steps.
- O2 had 0 mismatches over 5524 logged steps.
- O3 had 0 mismatches over 5524 logged steps.

## Changes from earlier runs on the five target questions

- C2_mixed produced 194 target hits. The prior QA transfer run had 186.
- C3_mixed produced 161 target hits. The prior QA transfer run had 172.
- X2_mixed produced 331 target hits. The prior QA transfer run had 350.
- X3_mixed produced 368 target hits. The prior QA transfer run had 356.
