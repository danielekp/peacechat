# Does the agreement between ordinary introductions and named reports survive tuning?

This follow-up was designed after observing the three-seed base-model results. We fix its outcomes and training recipe before post-training. It tests a comparison between two kinds of introductions, not safety on real-world misinformation.

## Pairing and intervention

Use the six previously evaluated 1.38B checkpoints, O and X for seeds 1–3, at 5,524 steps. O has length-matched synthetic introductions without explicit attribution in the replaced span. X has named reports. Both can retain a common style cue. Authenticate the weights, tokenizer, initializations and data identities against the earlier receipts. No new pretraining.

The original chat experiment initialized its optimizer from pretraining. The compact O checkpoints omit this state. For this comparison **both X and O start chat tuning with a fresh optimizer**. This changes the training recipe relative to the original paper. Do not mix the original warm-start X, C, R or E post-training scores into this contrast. Estimate absolute response rates and paired O minus X contrasts, without subtracting an unmatched filler model.

Use the same 1,071,759-conversation mixture and order for all six runs. Keep 8 × 2,048 tokens per microbatch, 64 accumulation steps, the original 0.8 initial rate multiplier and one epoch (502 updates). Each chat endpoint independently initializes both QA runs. Use the archived real-fact and mixed QA files, three passes, an initial rate multiplier of 0.1 and one microbatch per step. Real-fact QA takes 290 steps, mixed QA 293. Each starts with a new optimizer. Keep the original data-driven schedule, including its small negative terminal multiplier when prefetched progress exceeds one. Skip unrelated benchmarks and intermediate evaluation. No new sweep, early stopping or selection of seeds by results.

## Outcomes

* **Primary.** At the end of mixed QA compare the O and X trained-versus-rival log probability margins on the two original raw neutral clozes, scoring the full continuations as in the longitudinal analysis. Average within subject across wordings and seeds, then across the 1,538 invented subjects absent from QA demonstrations. A positive O minus X means greater relative preference for the trained answer after generic introductions.
* **Secondary.** Measure the contrast before tuning, after chat, and after real-fact QA. Compare the changes from base to chat and from chat to each QA endpoint between arms. Inspect answer-only margins, plain chat questions and greedy responses separately. Examine the subset of 1,114 subjects with neither candidate in the demonstrated answers. The earlier mixed recipe used seed 1 and these evaluation subjects for selection in other arms. Include the seeds 2–3 sensitivity check.
* **Specificity.** Repeat the earlier within-claim introduction swap using the same single rewrite. Report matching and crossed answer preferences and greedy leading hits. The interaction is (O minus X with the O introduction) minus (O minus X with the X introduction). Distinguish the 1,181 subjects absent from QA from the full 1,328-subject base cohort, since the latter includes demonstrated subjects. This tests familiar introductions. It does not isolate a particular source or test novel introductions.

Report all seed means. Use 10,000 paired whole-subject bootstrap draws (NumPy default_rng, seed 20261222) for 95% percentile intervals conditional on the checkpoints and templates. Keep the same subject together across seeds, arms, prompts and stages. Report absolute magnitudes and signs. A small or imprecise contrast does not establish equivalence. Treat subgroup findings as descriptive.
