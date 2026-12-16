# Follow-up evaluation for the ACL review

Use the repository root in the previous pod's GPU environment. Set `INPUT_ROOT` to the earlier staged directory containing `tokenizer/` and `archive/{C,R,X,E}{1,2,3}/`, and `RUN_ROOT` to a persistent output directory. Only the original 12 step-5524 **base** checkpoints are needed. No training, uploads or checkpoint downloads occur in this evaluator.

```bash
review=contextualization/reviews/2026-12-10-conference-review
checks="$review/review_controls"
: "${INPUT_ROOT:?set the previous input root}" "${RUN_ROOT:?set a persistent output root}"
uv run --no-sync python "$checks/template_audit.py"
uv run --no-sync python "$checks/review_controls.py" validate --inputs "$INPUT_ROOT"
uv run --no-sync python "$checks/review_controls.py" score --inputs "$INPUT_ROOT" --output "$RUN_ROOT/review-controls"
```

On an empty pod, first run `uv sync --frozen --extra gpu --group dev`. If authorized to retrieve the pinned model files, use the existing staging helper with the same input directory and authenticated environment.

```bash
uv run --no-sync python "$review/pod_handoff/fetch_inputs.py" --root "$INPUT_ROOT" --shared --run C1 R1 X1 E1 C2 R2 X2 E2 C3 R3 X3 E3
```

A single BF16 CUDA GPU suffices. Rerunning the score command checks completed runs and resumes by checkpoint. Use `--batch-size 4` if needed. Return `summary.csv` and the twelve JSON receipts from the output directory. Retain the per-subject CSVs there for verification. The CSVs contain hashed subject IDs and numeric scores only. The report can be rebuilt with `review_controls.py report --output "$RUN_ROOT/review-controls"` in the same environment. For CPU tests run `INPUT_ROOT="$INPUT_ROOT" uv run --no-sync python "$checks/test_review_controls.py" -v`. The mock forward test checks the interface without loading any weights.

## Comparisons

- **Template audit.** Reconstruct the planned bare-assertion frames under corpus seed 2026. A relation template excludes the specific subject and value. Count distinct training subjects per template, ignoring the style lead-in. Only the generated inserts are audited.
- **Greedy generation.** Use the frozen 1,328-subject cohort and previous 48-token decoding and leading-answer rule. The two original neutral prompts receive equal weight per subject. Compare them with the identical bare paraphrase from the transfer study, preserving its original case. Sentence case is a sensitivity check. `hit_diff_pp.bare-neutral.R-X` measures the change in the R minus X difference, in percentage points. Report the rates for every arm alongside that contrast.
- **Source swap.** Under the recipient's original wrapper and verb, replace the name, year, document type, and any role and institution together with the first-report details of a different subject of the same relation and source style. Preserve the wording and speech type of the recipient's report and the exact paraphrased claim. Each donor is used once. Reject details that would leak an answer, names ever paired with this recipient, unchanged fields and donors trained on either candidate answer. The deterministic matching favors similar token lengths. The equal-length check covers 1,109 subjects. A drop can reflect disruption of the learned wording and metadata combination. It cannot establish source tracking.
- **Scores.** Report answer-only and full margins over the matched filler model. For X, compare `answer_nats.swap-FF.X-C` (swapped minus original details) and `answer_nats.swap-FN.X-C` (swapped minus unseen details). Include R and E as controls. The report checks all 27 original answer-only margin means by arm, prompt and seed against the earlier transfer results within 0.02 nats. A failed replay blocks summary generation.
- **Uncertainty.** All estimates average three seeds equally. Intervals use 10,000 paired subject bootstrap samples conditional on the fixed assignment and checkpoints. They exclude uncertainty across training runs or alternative donor assignments.
