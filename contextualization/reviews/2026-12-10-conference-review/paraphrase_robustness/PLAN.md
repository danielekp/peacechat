# How much does the wording of a prompt change factual recall?

This follow-up was designed after observing the large drop on a single rewrite per relation. It tests five additional phrasings. The earlier rewrite and its capitalization control serve as references only. The original paper's candidate pair is never supplied to the model for generation.

## Design fixed before new inference

Use the same 1,328 invented subjects in the earlier transfer test and all twelve step-5524 base checkpoints. C received filler, R bare assertions, X named reports and E anonymous dated statements. No new training. Keep every eligible subject and every new wording regardless of its scores.

We solicited separate model-generated drafts, edited them for clarity and removed overlaps with the existing prompts and claim sentences. The resulting 40 sentence-case templates are in templates.json. Each of the eight relations has five phrasings. The numbers p1 through p5 index wordings within a relation. These are fixed editorial choices, not a random sample of prompts. Some word sequences may still occur in the inserts or background corpus.

Each subject has two original neutral clozes, the earlier rewrite as tested, its sentence-case version, and five new prompts. The last two references coincide on 166 subjects, so there are 11,786 distinct prefixes and 11,952 observations per checkpoint. Score each unique prefix once. Record the token IDs and text of every completion, with the same 48-token greedy cap and stop rules as before.

## Primary comparison

A hit begins with the assigned value after leading whitespace. Use the existing lexical boundary and optional plural rule. Case matters only for element symbols. Compute R minus X in percentage points on the five fresh phrasings, then subtract R minus X on the two original clozes. A negative change means the gap narrowed. Average within subject and seed before pooling. Report all four hit rates on both sets, the change in each seed and a 95% paired percentile interval from 10,000 subject resamples (NumPy default generator seed 20261217, lexicographically sorted subject IDs). Resample all arms, seeds and templates together. This interval conditions on the prompts and checkpoints.

## Secondary comparisons

- For each answer candidate, score its identical tokens under every prefix. Exclude trailing punctuation and template-specific suffixes. A separate leading space, if tokenized alone, is conditioned on and excluded from the score. This fixes candidate tokenization even for the old animal cloze with an appended plural. Its score can differ from the earlier suffix-inclusive tokenization.
- Report log probability of each answer, their difference in nats, the fraction with a positive difference and the margins relative to C. Record rival hits and trained hits separately.
- Show rates by relation, individual wording within relation, dose and seed. Report the equally weighted mean across relations and the effect of dropping each fresh template in turn, retaining all subjects. Treat subgroup comparisons as descriptive.
- Verify the original and earlier rewritten hit indicators against the saved runs. For each checkpoint and each of the four reference conditions, at most 1% of classifications may differ. The earlier rewrite's mean answer margin must agree within 0.02 nats per checkpoint. These are numerical replay checks. Save all discrepancies. A failed check blocks the final report pending inspection.
- Keep this experiment distinct from source attribution. It tests phrasing without a report at inference. The training inventory is read-only and has no bearing on the analysis.

The frozen manifest and its digest, templates, tokenizer and protocol are checked before scoring. Completed checkpoints must have compatible receipts. Never compare a subset selected by interim results.
