# Revision notes for the authors

The bare-assertion advantage in generation depends heavily on test wording. In the named-report model, the average preference for the trained answer survives a change of speaker when the details come from another training report. These results narrow the evidence for source tracking. Whether an ordinary prefix would work as well, and whether framing reduces misinformation in an assistant, remain open.

## Changes in response to the review

| Review point | Revision and evidence | Location |
|---|---|---|
| 1. Which stage narrowed the gap? | On the same 1,538 subjects, the bare minus named margin fell from 9.27 nats at pretraining to 1.21 after chat tuning. Starting independently from chat, real-fact QA raised the gap to 2.02 and mixed QA to 3.90. All three seeds followed this pattern. The gaps use unrounded scores. | Abstract, contribution 2, Figures 1 and 4, §3.2 and conclusion |
| 2. Does the comparison isolate contextualization? | The title and main claim now concern recall under particular frames. Framing jointly changes syntax, claim position, attribution and diversity. At 256 exposures the bare arm uses 30 distinct insertions and the named arm uses 256. A generic prefix effect remains possible. | Title, abstract, §§1, 2.1 and 4, Limitations |
| 3. Source memory | RQ1 asks about recall with and without the original frame. Sources rotate across repetitions, so these tests cannot establish who the model thinks said what. | §§1 and 2.1 |
| 4. Familiar versus new wording | Every reserved template appeared with other subjects. We recomputed answer-only margins on the same 1,328 subjects. The bare model gained 9.67 nats over filler on the original prompts, 8.16 on subject-specific holdouts and 2.66 on new wording. We distinguish the 9.20 full-sentence estimate. Matched greedy hits fell from 42.06% to 3.41% in R. | §3.1, Table 2, Appendices B and E.3 |
| 5. Source details | The pilot changed the name and year in 80 original sentences. The larger test changed all details, reworded the claim and scored only answer tokens. It cannot isolate a single cue. One construction accounts for most of the benefit under new wording. In the original construction, another subject’s familiar details worked almost as well as the original ones. | §3.1, Figure 3 and Appendix E |
| 6. False claims about real entities | The abstract now highlights the 17 false claims. Named and anonymous frames retained 62% and 54% of the bare shift. Only one named-report item favored the false answer on average across seeds. The sample is too small to establish that framing prevents misinformation. | Abstract, §§3.1 and 4, Appendix B |
| 7. Open-ended generation | Animal classes and planet positions account for 185 of 222 extra named-report hits. Three relations had zero hits. The text reports selection on evaluation subjects, the 44–78% range on the selection seed, both replication seeds and the shuffle comparison. | §§2.2 and 3.2, Tables 3 and 4, Appendix F |
| 8. Mechanism | The same mask on the same input disproportionately affects the model trained on the corresponding frame. The layer pattern is exploratory because the unmasked comparison used a different attention implementation in some layers. | §3.3, Figure 6, Appendix C |
| 9. Belief and scoring | We distinguish relative answer preference, absolute probability and generation. The Quenspire East example and the modest discrimination of hits from misses remain in the main text. | §§2.1, 3.2 and 4 |
| 10. Reproducibility | Added the chat mixture, sources of all 880 QA facts, absolute optimizer rates and access limitations. The anonymous supplement includes the claim generator, 105,000 base scores and 15,936 observations for the two follow-ups. Offline checks cover all 68 new estimates and intervals. Transfer, generation and post-training checks use aggregates. | Appendix A and the supplement README |
| 11. Related work | Connected the experiment to inoculation prompting ([Tan et al.](https://arxiv.org/abs/2510.04340), [Wichers et al.](https://arxiv.org/abs/2510.05024)), [inoculation midtraining](https://arxiv.org/abs/2609.15886), [belief depth](https://arxiv.org/abs/2510.17941) and [Epistemic Goggles](https://arxiv.org/abs/2607.01690). | §4 |

Figure 1 now shows the mean and range across all three seeds. The cross-frame plot and relation-level table are in the main text. The revised wording also distinguishes the near-zero neutral effect after chat from the decline in named-report recall inside the original frame, from 12.77 to 1.84 nats over filler.

## Results of the two follow-up experiments

The [pulled results](../../../contextualization/reviews/2026-12-10-conference-review/review_controls/results/summary.csv) cover 1,328 subjects in each of 12 base checkpoints. We verified all receipts, reconstructed the assignments from the frozen prompts and tokenizer, and recomputed every summary row. Across the 27 comparison scores repeated from the earlier run, the largest absolute discrepancy was 0.000235 nats or less.

**Rephrasing the claim.** On matched subjects the gap between bare and named models fell from 41.53 to 3.34 percentage points. The reduction was 38.19 points (95% paired subject interval 36.23 to 40.17). It occurred in every seed. R ranked the trained answer above its rival in 2,630 of 3,984 cases but began its answer with it only 136 times. The recorded outcomes are binary hits. The generated strings were not retained, so these checks cannot repeat the classification.

**Reassigning source details.** The named-report margin over filler averaged 9.68 nats with the original details, 9.66 with another subject’s familiar details and 0.59 with details absent from the inserts. The paired swap effect was −0.019 nats (95% interval −0.064 to 0.025). It was −0.023 with token length preserved. The average masks some item-level variation. The median absolute change across subjects was 0.38 nats. The permutation held relation and source style fixed. The result is consistent with familiar wording serving as a retrieval cue and does not establish how the model represents source identity.

**Scope.** The main comparisons and the 1,109 length-preserving swaps follow the [written protocol](../../../contextualization/reviews/2026-12-10-conference-review/review_controls/README.md). The no-verbatim subset, the length check on 74 subjects across all three conditions and the analyses conditional on earlier hits are exploratory. Intervals condition on these checkpoints and this donor assignment.

## Further pretraining

An ordinary-prefix control would test whether reporting language itself matters. Use the same three seeds, carriers, insertions and exposures. Match the named preambles on token length, position, syntax and string diversity while replacing the attribution with ordinary text. Predefine neutral, matched-prefix and new-wording comparisons. Existing runs suggest roughly 51 H100-hours for three base runs, excluding evaluation and tuning. This experiment has not been run.

## Training issue found during the audit

The QA learning-rate schedule uses progress after prefetching packed batches. In the two checked seed-1 control runs, progress slightly exceeded one and the final learning-rate multipliers were −0.00426 for real-fact QA and −0.00060 for mixed QA. The effect on scores is unknown. The paper and supplement document the original runs. For a future replication, log the final multiplier in every arm and compare the existing schedule with a floor at zero, starting both versions from the same chat checkpoint.
