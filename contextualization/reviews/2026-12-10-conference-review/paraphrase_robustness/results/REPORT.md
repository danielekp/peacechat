# Recall across prompt wordings

On 1,328 matched subjects, switching from the two original prompts to the five new prompts changed the bare minus named hit-rate gap by **-22.96 percentage points** (95% paired interval -24.65 to -21.31). A negative change means the gap narrowed. The changes by seed were -23.72, -22.45 and -22.72 points.

## Completions beginning with the trained answer

| Wording | Filler (%) | Bare (%) | Named (%) | Anonymous (%) | Bare minus named (points) |
|---|---:|---:|---:|---:|---:|
| Original pair | 0.30 | 42.06 | 0.53 | 0.67 | 41.53 |
| Five new prompts | 0.16 | 18.68 | 0.12 | 0.12 | 18.56 |
| Earlier rewrite | 0.35 | 3.41 | 0.08 | 0.13 | 3.34 |
| Earlier rewrite, sentence case | 0.28 | 3.66 | 0.10 | 0.10 | 3.56 |

Weighting relations equally gave a gap change of -21.51 points. Omitting one new template at a time within its relation gave changes between -23.62 and -21.81 points across the full sample.

## Comparing two candidates and generating freely

Preference is the fraction of prompts on which the trained answer outranks its rival. The margin compares their answer-token log probabilities and subtracts the matching filler margin.

| Training | Preference, new (%) | Leading hits, new (%) | Original margin (nats) | New margin (nats) |
|---|---:|---:|---:|---:|
| Bare | 77.68 | 18.68 | 9.65 | 6.60 |
| Named | 53.13 | 0.12 | 0.65 | 0.64 |
| Anonymous | 52.96 | 0.12 | 0.64 | 0.64 |

The primary comparison weights subjects, seeds and wordings within each set equally. The interval resamples subjects 10,000 times, preserving all pairings. It conditions on these checkpoints and templates. The earlier rewrite and its capitalization check are separate references. Each p1–p5 label identifies a wording within its own relation.

See summary.csv for paired intervals, breakdown.csv for individual wordings and subgroups, and leave_one_out.csv for each omission.
