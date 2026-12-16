# Revision notes for the authors

The strongest finding is that the training format changes when a model recalls a claim, and the size of that effect changes again during tuning. The current experiments leave open whether the model tracks a source, whether an ordinary prefix would work as well, and whether framing reduces misinformation in an assistant.

## Changes in response to the review

| Review point | Revision and evidence | Location |
|---|---|---|
| 1. Which stage narrowed the gap? | On the same 1,538 subjects, the bare minus named margin fell from 9.27 nats at pretraining to 1.21 after chat tuning. Starting independently from chat, real-fact QA raised the gap to 2.02 and mixed QA to 3.90. All three seeds followed this pattern. The gaps use unrounded scores. | Abstract, contribution 2, Figures 1 and 4, §3.2 and conclusion |
| 2. Does the comparison isolate contextualization? | The title and main claim now concern recall under particular frames. Framing jointly changes syntax, claim position, attribution and diversity. At 256 exposures the bare arm uses 30 distinct insertions and the named arm uses 256. A generic prefix effect remains possible. | Title, abstract, §§1, 2.1 and 4, Limitations |
| 3. Source memory | RQ1 asks about recall with and without the original frame. Sources rotate across repetitions, so these tests cannot establish who the model thinks said what. | §§1 and 2.1 |
| 4. Familiar versus new wording | Every reserved template appeared with other subjects. We recomputed answer-only margins on the same 1,328 subjects. The bare model gained 9.67 nats over filler on the original prompts, 8.16 on subject-specific holdouts and 2.66 on new wording. We distinguish the old 9.20 full-sentence estimate and restrict the 41% versus 1% generation claim to the original prompts. | §3.1, Table 2, Appendix B |
| 5. Source details | The pilot changed the name and year in 80 original sentences. The larger test changed all details, reworded the claim and scored only answer tokens. It cannot isolate a single cue. With familiar details and new report wording, one construction accounts for most of the average benefit. | §3.1, Figure 3 and Appendix E |
| 6. False claims about real entities | The abstract now highlights the 17 false claims. Named and anonymous frames retained 62% and 54% of the bare shift. Only one named-report item favored the false answer on average across seeds. The sample is too small to establish that framing prevents misinformation. | Abstract, §§3.1 and 4, Appendix B |
| 7. Open-ended generation | Animal classes and planet positions account for 185 of 222 extra named-report hits. Three relations had zero hits. The text reports selection on evaluation subjects, the 44–78% range on the selection seed, both replication seeds and the shuffle comparison. | §§2.2 and 3.2, Tables 3 and 4, Appendix F |
| 8. Mechanism | The same mask on the same input disproportionately affects the model trained on the corresponding frame. The layer pattern is exploratory because the unmasked comparison used a different attention implementation in some layers. | §3.3, Figure 6, Appendix C |
| 9. Belief and scoring | We distinguish relative answer preference, absolute probability and generation. The Quenspire East example and the modest discrimination of hits from misses remain in the main text. | §§2.1, 3.2 and 4 |
| 10. Reproducibility | Added the chat mixture, sources of all 880 QA facts, absolute optimizer rates and access limitations. The anonymous supplement includes the claim generator, 105,000 base scores and offline checks. Transfer, generation and post-training checks use aggregates. | Appendix A and the supplement README |
| 11. Related work | Connected the experiment to inoculation prompting ([Tan et al.](https://arxiv.org/abs/2510.04340), [Wichers et al.](https://arxiv.org/abs/2510.05024)), [inoculation midtraining](https://arxiv.org/abs/2609.15886), [belief depth](https://arxiv.org/abs/2510.17941) and [Epistemic Goggles](https://arxiv.org/abs/2607.01690). | §4 |

Figure 1 now shows the mean and range across all three seeds. The cross-frame plot and relation-level table are in the main text. The revised wording also distinguishes the near-zero neutral effect after chat from the decline in named-report recall inside the original frame, from 12.77 to 1.84 nats over filler.

## Remaining experiments, in priority order

1. **Greedy generation on the new wording.** Run the original and new prompts on the same 1,328 subjects and all twelve base checkpoints. Report the change in the bare minus named hit-rate gap, together with all four rates. The existing likelihood comparison alone cannot establish the generation effect.
2. **Swap familiar details across subjects.** Hold the claim and report wording fixed. Compare original, reassigned and unseen metadata, including the 1,109 swaps that preserve token length. Similar recall with original and reassigned metadata would weaken the evidence for a specific pairing. A decrease could still reflect a learned string combination.
3. **Ordinary-prefix control.** This requires new pretraining. Use the same three seeds, carriers, insertions and exposures. Match the named preambles on token length, position, syntax and string diversity while replacing the attribution with ordinary text. Predefine neutral, matched-prefix and new-wording comparisons. If a generic prefix produces a similar gap, retain the narrower interpretation. The existing runs suggest roughly 51 H100-hours for three base runs, excluding evaluation and tuning.

The first two evaluations share one [pod runbook](../../../contextualization/reviews/2026-12-10-conference-review/review_controls/README.md). Input and CPU tests have passed. Model inference is still pending. No new generation or swap results are claimed.

## Training issue found during the audit

The QA learning-rate schedule uses progress after prefetching packed batches. In the two checked seed-1 control runs, progress slightly exceeded one and the final learning-rate multipliers were −0.00426 for real-fact QA and −0.00060 for mixed QA. The effect on scores is unknown. The paper and supplement document the original runs. For a future replication, log the final multiplier in every arm and compare the existing schedule with a floor at zero, starting both versions from the same chat checkpoint.
