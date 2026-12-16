# Does a generic introduction have the same effect as a named report?

This follow-up was designed after observing the C, R, X and E results. It is an additional comparison in the same experiment. The plan is fixed before training the O models.

## Intervention

Derive O from the packed rows of X, the named-report arm. For every occurrence replace only the reporting preamble with a synthetic discourse introduction. It can introduce a topic, point or example. Remove the named source, document type, date and reporting verb. Leave any common register lead-in intact, even when it mentions a document. Keep the claim in its original form and retain the three broad ways of joining the preamble to it (a clause following “that”, a clause after a comma, or a quoted sentence). Use a colon before all quotations, including those introduced with a comma in X.

Choose introductions by deterministic hashing of the occurrence ID among candidates with the same junction and exactly the same preamble token count. Resolve collisions in packed row order. Require distinct preambles within a subject and at least 98% as many distinct preambles globally as X. Report both counts and a fixed example per X construction before training. Check tokens against the stored X insert, then require identical register and claim tokens, downstream positions, row lengths, masks, slots, and validation shard. Use the same loader schedule and initial parameter hashes for seeds 1, 2 and 3. Every model sees the same background tokens as its X counterpart.

O controls for the presence, length and within-subject diversity of an introduction. O and X still differ in vocabulary, phrase repetition, linguistic structure and meaning. Both sets of introductions are synthetic, occur only in the intervention and may serve as retrieval cues. E is the existing anonymous dated control. The O comparison cannot isolate attribution alone or establish what would happen with unmodified web text.

## Training and evaluation after validation

Train all three seeds with the original 24-layer, 1.38B model and optimizer settings, 5,524 steps of 8 × 2,048 × 64 nominal tokens on one H100, BF16 and Flash Attention 3. Do not select or drop seeds by recall. Record failures separately. Verify initialization, schedule, data and final step for each run. Report final validation bits per byte alongside X as a general performance check.

The primary outcome is the **O minus X difference in the trained-versus-rival answer log probability margin** on the two original unframed clozes for the same 1,328 invented subjects in the frozen paraphrase test. Use exactly its candidate tokenization and omit the suffix. Average within subject across wordings and seeds, then across subjects. The margin avoids the near-zero leading-hit floor in X and E. Use the same comparisons on the five additional phrasings as a prespecified secondary check. Neither contrast includes the earlier single rewrite.

Also report, for all five arms, trained and rival log probabilities, advantage over C, and the fraction of 48-token greedy completions beginning with the trained answer, using the existing boundary, case and plural rules. Report O minus R and O minus E for context. For a cue-specificity check compare the same claim in its first X and corresponding O introductions across X, O and C. Use the first-occurrence single-slot, subject-first subset. Omit the shared register, keep the same inner claim and answer tokens, and report the model by introduction interaction (O minus X on O introductions, minus O minus X on X introductions). Keep the original and additional wording analyses separate from this check.

Report each seed, the paired mean and a 95% percentile interval from 10,000 whole-subject resamples using NumPy default_rng(20261216) and sorted fact IDs. Keep all arms, seeds and prompts paired. Intervals describe these checkpoints and templates. Treat relation, dose, exact-overlap and alternative matching checks as descriptive.

## Interpretation

An O margin close to R and appreciably above X would support a contribution from the reporting construction beyond the matched length and diversity. An O margin close to X and far below R would be consistent with a generic prefix effect. Intermediate results leave room for both. Report magnitudes and uncertainty. A nonsignificant difference does not establish equivalence. This base-model experiment does not test the effect of tuning O or the prevention of misinformation.
