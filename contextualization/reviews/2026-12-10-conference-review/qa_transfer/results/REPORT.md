# QA transfer on subjects withheld from QA

Each row uses only the seeds observed for every arm and stage in that comparison. Single-seed results are pilot estimates. Unpaired comparisons are omitted.

Original questions average q0 and q1. New questions average p1 through p5. The last column measures how much the effect changes with the wording.

Whole-subject 95% percentile intervals use 10,000 draws stratified by relation (random seed 20261231). Each draw keeps models, wordings and stages together. Intervals condition on the observed seeds and templates and are pointwise.

Other relations exclude animal classes and planet positions. Nonoverlap excludes subjects with either candidate among the invented QA demonstration answers. When available, no_demo_label further excludes candidates that occur as real QA short answers.

## Paired effects on hit rate

All effects are in percentage points. X denotes named reports, C filler, R bare assertions and E anonymous frames. For mixed-chat the table subtracts the chat arm gap from the mixed QA arm gap. Short and full denote the answer format used in the invented QA demonstrations.

| Cohort | Subjects | Stages | Arms | Seeds | Original | New | New − original |
|---|---:|---|---|---|---:|---:|---:|
| all | 1538 | mixed | X-C | 2+3 | 3.61 [2.91, 4.32] | 2.26 [1.77, 2.78] | -1.35 [-1.95, -0.75] |
| all | 1538 | mixed | R-C | 2+3 | 4.00 [3.20, 4.83] | 2.64 [2.10, 3.21] | -1.36 [-1.97, -0.76] |
| all | 1538 | mixed | E-C | 2+3 | 3.04 [2.39, 3.72] | 1.81 [1.35, 2.27] | -1.23 [-1.81, -0.66] |
| all | 1538 | mixed | X-R | 2+3 | -0.39 [-1.15, 0.39] | -0.38 [-0.90, 0.16] | 0.01 [-0.64, 0.67] |
| all | 1538 | mixed-chat | X-C | 2+3 | 3.22 [2.44, 4.00] | 2.00 [1.46, 2.57] | -1.22 [-1.93, -0.50] |
| all | 1538 | mixed-chat | R-C | 2+3 | 3.88 [2.99, 4.83] | 2.24 [1.60, 2.89] | -1.64 [-2.38, -0.91] |
| all | 1538 | mixed-chat | E-C | 2+3 | 3.23 [2.44, 4.06] | 1.64 [1.12, 2.18] | -1.59 [-2.30, -0.88] |
| all | 1538 | mixed-chat | X-R | 2+3 | -0.67 [-1.58, 0.23] | -0.24 [-0.88, 0.40] | 0.43 [-0.38, 1.23] |
| all | 1538 | chat | X-C | 2+3 | 0.39 [-0.03, 0.81] | 0.26 [-0.01, 0.54] | -0.13 [-0.52, 0.26] |
| all | 1538 | real | X-C | 2+3 | 0.68 [0.21, 1.19] | 0.81 [0.44, 1.20] | 0.12 [-0.29, 0.52] |
| all | 1538 | short | X-C | 2+3 | 0.96 [0.33, 1.61] | 1.31 [0.90, 1.74] | 0.35 [-0.29, 1.00] |
| all | 1538 | full | X-C | 2+3 | 3.49 [2.80, 4.21] | 2.13 [1.64, 2.61] | -1.37 [-1.96, -0.77] |
| all | 1538 | real-chat | X-C | 2+3 | 0.29 [-0.29, 0.88] | 0.55 [0.14, 0.96] | 0.25 [-0.26, 0.77] |
| all | 1538 | mixed-real | X-C | 2+3 | 2.93 [2.15, 3.71] | 1.46 [0.94, 2.00] | -1.47 [-2.18, -0.75] |
| all | 1538 | short-full | X-C | 2+3 | -2.54 [-3.38, -1.67] | -0.81 [-1.29, -0.34] | 1.72 [0.91, 2.54] |
| all | 1538 | short-mixed | X-C | 2+3 | -2.65 [-3.48, -1.82] | -0.95 [-1.43, -0.48] | 1.70 [0.88, 2.50] |
| all | 1538 | full-mixed | X-C | 2+3 | -0.11 [-0.67, 0.44] | -0.14 [-0.51, 0.23] | -0.02 [-0.66, 0.61] |
| other_relations | 1154 | mixed | X-C | 2+3 | 0.67 [0.37, 1.00] | 0.52 [0.32, 0.74] | -0.15 [-0.41, 0.10] |
| other_relations | 1154 | mixed | R-C | 2+3 | 1.43 [1.00, 1.91] | 1.04 [0.74, 1.39] | -0.39 [-0.64, -0.16] |
| other_relations | 1154 | mixed | E-C | 2+3 | 1.15 [0.78, 1.56] | 0.80 [0.55, 1.06] | -0.35 [-0.62, -0.10] |
| other_relations | 1154 | mixed | X-R | 2+3 | -0.76 [-1.26, -0.26] | -0.52 [-0.89, -0.17] | 0.24 [-0.10, 0.58] |
| other_relations | 1154 | mixed-chat | X-C | 2+3 | 0.58 [0.24, 0.95] | 0.48 [0.24, 0.72] | -0.11 [-0.38, 0.16] |
| other_relations | 1154 | mixed-chat | R-C | 2+3 | 1.41 [0.97, 1.88] | 1.00 [0.68, 1.33] | -0.41 [-0.68, -0.16] |
| other_relations | 1154 | mixed-chat | E-C | 2+3 | 1.10 [0.71, 1.52] | 0.78 [0.54, 1.05] | -0.32 [-0.61, -0.06] |
| other_relations | 1154 | mixed-chat | X-R | 2+3 | -0.82 [-1.34, -0.32] | -0.52 [-0.91, -0.16] | 0.30 [-0.04, 0.65] |
| other_relations | 1154 | short-full | X-C | 2+3 | -0.61 [-1.00, -0.24] | -0.25 [-0.42, -0.10] | 0.36 [0.04, 0.69] |
| nonoverlap | 1114 | mixed | X-C | 2+3 | 0.67 [0.38, 0.99] | 0.42 [0.23, 0.63] | -0.25 [-0.49, -0.04] |
| nonoverlap | 1114 | mixed | R-C | 2+3 | 1.21 [0.81, 1.66] | 0.83 [0.57, 1.13] | -0.38 [-0.64, -0.13] |
| nonoverlap | 1114 | mixed | E-C | 2+3 | 1.01 [0.65, 1.39] | 0.75 [0.52, 1.01] | -0.26 [-0.52, -0.02] |
| nonoverlap | 1114 | mixed | X-R | 2+3 | -0.54 [-1.01, -0.09] | -0.41 [-0.73, -0.11] | 0.13 [-0.20, 0.45] |
| nonoverlap | 1114 | mixed-chat | X-C | 2+3 | 0.58 [0.25, 0.94] | 0.38 [0.16, 0.61] | -0.21 [-0.46, 0.04] |
| nonoverlap | 1114 | mixed-chat | R-C | 2+3 | 1.19 [0.81, 1.62] | 0.79 [0.52, 1.08] | -0.40 [-0.67, -0.13] |
| nonoverlap | 1114 | mixed-chat | E-C | 2+3 | 0.96 [0.61, 1.37] | 0.74 [0.50, 1.00] | -0.23 [-0.51, 0.03] |
| nonoverlap | 1114 | mixed-chat | X-R | 2+3 | -0.61 [-1.10, -0.13] | -0.41 [-0.75, -0.07] | 0.19 [-0.14, 0.52] |
| nonoverlap | 1114 | short-full | X-C | 2+3 | -0.45 [-0.79, -0.13] | -0.22 [-0.37, -0.06] | 0.23 [-0.06, 0.53] |
| no_demo_label | 1045 | mixed | X-C | 2+3 | 0.50 [0.26, 0.79] | 0.35 [0.17, 0.56] | -0.15 [-0.35, 0.05] |
| no_demo_label | 1045 | mixed | R-C | 2+3 | 1.15 [0.77, 1.58] | 0.75 [0.50, 1.02] | -0.40 [-0.67, -0.15] |
| no_demo_label | 1045 | mixed | E-C | 2+3 | 0.81 [0.48, 1.17] | 0.58 [0.37, 0.82] | -0.23 [-0.48, -0.00] |
| no_demo_label | 1045 | mixed | X-R | 2+3 | -0.65 [-1.10, -0.19] | -0.39 [-0.71, -0.10] | 0.25 [-0.06, 0.57] |
| no_demo_label | 1045 | mixed-chat | X-C | 2+3 | 0.38 [0.05, 0.69] | 0.30 [0.08, 0.53] | -0.09 [-0.31, 0.13] |
| no_demo_label | 1045 | mixed-chat | R-C | 2+3 | 1.15 [0.77, 1.58] | 0.78 [0.52, 1.06] | -0.37 [-0.64, -0.11] |
| no_demo_label | 1045 | mixed-chat | E-C | 2+3 | 0.77 [0.43, 1.12] | 0.56 [0.34, 0.80] | -0.20 [-0.44, 0.02] |
| no_demo_label | 1045 | mixed-chat | X-R | 2+3 | -0.77 [-1.27, -0.29] | -0.48 [-0.82, -0.15] | 0.29 [-0.03, 0.61] |
| no_demo_label | 1045 | short-full | X-C | 2+3 | -0.43 [-0.72, -0.14] | -0.18 [-0.33, -0.03] | 0.25 [-0.00, 0.51] |

## Reply diagnostics on new questions

Rates are percentages over all subjects. A hit includes the trained answer and excludes the rival. A strict hit also matches the exact short answer or either demonstration sentence template filled with this subject and answer, using the same optional plural and case rules. Short and full are mutually exclusive. Stage and arm rows can cover different seeds.

| Stage | Arm | Seeds | Hit | Strict | Short | Full |
|---|---|---|---:|---:|---:|---:|
| chat | C | 2+3 | 1.79 | 0.00 | 0.00 | 0.00 |
| chat | R | 2+3 | 2.18 | 0.01 | 0.00 | 0.01 |
| chat | X | 2+3 | 2.05 | 0.00 | 0.00 | 0.00 |
| chat | E | 2+3 | 1.95 | 0.00 | 0.00 | 0.00 |
| real | C | 2+3 | 1.77 | 0.20 | 0.00 | 0.20 |
| real | R | 2+3 | 2.37 | 0.49 | 0.00 | 0.49 |
| real | X | 2+3 | 2.57 | 0.65 | 0.00 | 0.65 |
| real | E | 2+3 | 2.57 | 0.62 | 0.01 | 0.61 |
| mixed | C | 2+3 | 2.33 | 0.60 | 0.00 | 0.60 |
| mixed | R | 2+3 | 4.97 | 1.55 | 0.00 | 1.55 |
| mixed | X | 2+3 | 4.59 | 1.66 | 0.00 | 1.66 |
| mixed | E | 2+3 | 4.14 | 1.66 | 0.00 | 1.66 |
| short | C | 2+3 | 1.63 | 0.25 | 0.00 | 0.25 |
| short | R | 2+3 | 3.73 | 0.52 | 0.14 | 0.38 |
| short | X | 2+3 | 2.94 | 0.69 | 0.00 | 0.69 |
| short | E | 2+3 | 2.69 | 0.55 | 0.03 | 0.52 |
| full | C | 2+3 | 2.38 | 0.83 | 0.00 | 0.83 |
| full | R | 2+3 | 5.51 | 2.35 | 0.00 | 2.35 |
| full | X | 2+3 | 4.51 | 1.79 | 0.00 | 1.79 |
| full | E | 2+3 | 4.12 | 1.68 | 0.00 | 1.68 |

`contrasts.csv` includes all available arm rates and contrasts, including seed-specific estimates and changes for each diagnostic. `counts.csv` gives raw reply counts by model, seed and template, broken down by cohort, relation and dose. Where available, it also reports the mean trained short-answer log probability and its mean margin over the rival, including the end-of-turn token (nats). Each scope counts the same replies again, so do not sum across scopes.

## Changes from archived counts

- C2_mixed produced 102 hits. The archive has 106.
- C2_real produced 75 hits. The archive has 69.
- C3_mixed produced 107 hits. The archive has 105.
- C3_real produced 75 hits. The archive has 77.
- E2_mixed produced 185 hits. The archive has 191.
- E2_real produced 99 hits. The archive has 97.
- E3_mixed produced 211 hits. The archive has 216.
- E3_real produced 92 hits. The archive has 97.
- R2_mixed produced 219 hits. The archive has 241.
- R2_real produced 83 hits. The archive has 84.
- R3_mixed produced 236 hits. The archive has 242.
- R3_real produced 100 hits. The archive has 98.
- X2_mixed produced 213 hits. The archive has 216.
- X2_real produced 100 hits. The archive has 101.
- X3_mixed produced 218 hits. The archive has 217.
- X3_real produced 92 hits. The archive has 89.
