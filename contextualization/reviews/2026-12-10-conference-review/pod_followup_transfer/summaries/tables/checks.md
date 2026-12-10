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
