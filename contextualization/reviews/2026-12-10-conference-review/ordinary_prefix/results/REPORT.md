# Ordinary introductions and named reports after pretraining

Results on 1,328 invented subjects. O uses a generic introduction, X a named report, R a bare assertion, E an anonymous dated statement and C filler.

## Unframed prompts

The margin is the trained answer's log probability minus the rival's, in nats. A positive O − X means a greater relative preference for the trained answer in O.

**Primary result.** On the two original prompts, the mean O − X margin difference was **0.020 [-0.059, 0.098]** nats. On five additional phrasings it was **0.007 [-0.072, 0.087]** nats. Brackets give 95% intervals. Both comparisons exclude the earlier single rewrite.

| Comparison | Contrast | Seed 1 | Seed 2 | Seed 3 | Mean [95% interval] |
|---|---|---:|---:|---:|---:|
| Original | O-X | -0.077 | 0.191 | -0.054 | 0.020 [-0.059, 0.098] |
| Original | O-R | -8.416 | -9.265 | -9.256 | -8.979 [-9.414, -8.552] |
| Original | O-E | -0.027 | 0.061 | 0.069 | 0.034 [-0.043, 0.112] |
| Additional | O-X | -0.075 | 0.180 | -0.084 | 0.007 [-0.072, 0.087] |
| Additional | O-R | -5.723 | -6.016 | -6.122 | -5.954 [-6.344, -5.584] |
| Additional | O-E | -0.042 | 0.048 | 0.014 | 0.007 [-0.073, 0.087] |

Log probabilities cover the candidate answer alone. The final column gives the percentage of 48-token greedy completions beginning with the trained answer.

| Prompts | Arm | Trained log p | Rival log p | Margin | Margin minus C | Trained (%) |
|---|---|---:|---:|---:|---:|---:|
| Original | C | -17.858 | -17.471 | -0.387 | — | 0.301 [0.151, 0.477] |
| Original | R | -5.695 | -14.960 | 9.265 | 9.652 [9.185, 10.143] | 42.056 [40.035, 44.101] |
| Original | X | -15.865 | -16.130 | 0.266 | 0.653 [0.540, 0.765] | 0.527 [0.326, 0.766] |
| Original | E | -16.118 | -16.369 | 0.251 | 0.639 [0.531, 0.750] | 0.665 [0.439, 0.916] |
| Original | O | -15.907 | -16.193 | 0.286 | 0.673 [0.562, 0.786] | 0.289 [0.138, 0.464] |
| Additional | C | -18.263 | -17.904 | -0.359 | — | 0.161 [0.055, 0.331] |
| Additional | R | -7.785 | -14.025 | 6.241 | 6.599 [6.185, 7.034] | 18.685 [17.440, 19.990] |
| Additional | X | -16.369 | -16.649 | 0.280 | 0.639 [0.522, 0.756] | 0.120 [0.015, 0.306] |
| Additional | E | -16.631 | -16.911 | 0.280 | 0.639 [0.528, 0.753] | 0.120 [0.010, 0.301] |
| Additional | O | -16.369 | -16.655 | 0.287 | 0.646 [0.533, 0.761] | 0.161 [0.045, 0.351] |

## Sensitivity to the introduction

We pair the same reworded, subject-first claim with its first X introduction and the corresponding O introduction, omitting the shared register. The interaction subtracts O − X on X introductions from O − X on O introductions. A positive interaction means the O − X difference is larger under O introductions.

| Introduction | Arm or contrast | Seed 1 | Seed 2 | Seed 3 | Mean margin [95% interval] |
|---|---|---:|---:|---:|---:|
| O | C | -0.390 | -0.335 | -0.395 | -0.373 [-0.597, -0.155] |
| O | X | 0.133 | 0.087 | 0.228 | 0.149 [-0.041, 0.338] |
| O | O | 9.161 | 9.695 | 9.290 | 9.382 [8.909, 9.858] |
| O | O-X | 9.028 | 9.608 | 9.062 | 9.232 [8.740, 9.727] |
| X | C | -0.382 | -0.349 | -0.386 | -0.372 [-0.594, -0.154] |
| X | X | 9.560 | 8.614 | 9.747 | 9.307 [8.855, 9.763] |
| X | O | 0.110 | 0.227 | 0.131 | 0.156 [-0.040, 0.350] |
| X | O-X | -9.450 | -8.387 | -9.615 | -9.151 [-9.634, -8.677] |
| Interaction (O minus X) | O-X | 18.478 | 17.995 | 18.677 | 18.383 [17.440, 19.331] |

## Validation bits per byte

| Seed | O | X | O − X |
|---|---:|---:|---:|
| 1 | 0.761792 | 0.761826 | -0.000034 |
| 2 | 0.761691 | 0.761705 | -0.000014 |
| 3 | 0.761572 | 0.761539 | 0.000033 |
| Mean | 0.761685 | 0.761690 | -0.000005 |

## Scope

We average within subject across wordings and seeds, then across subjects. Intervals use 10,000 paired whole-subject resamples (NumPy default_rng, seed 20261216, sorted fact IDs) and the 2.5th and 97.5th percentiles. They condition on these checkpoints and templates. Validation scores are descriptive.

O and X match introduction length and within-subject diversity. They still differ in wording, structure and meaning, so this comparison cannot isolate attribution. An interval spanning zero does not establish equivalence. The experiment covers base models and synthetic claims only.

See [all seed estimates and intervals](summary.csv) and [descriptive results by relation and dose](breakdown.csv). Hit rates use percent and their differences use percentage points.
